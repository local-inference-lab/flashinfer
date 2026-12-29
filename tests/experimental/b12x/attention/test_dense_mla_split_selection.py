"""Selected dense MLA splits determine scratch and launch geometry."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import dense_mla
from b12x.attention.dense_mla._scratch import plan_dense_mla_scratch
from b12x.attention.dense_mla.planner import choose_num_splits


def _caps(**kwargs):
    return dense_mla.Caps(
        device="cpu",
        mode="decode",
        kv_dtype=torch.bfloat16,
        num_q_heads=64,
        page_size=64,
        max_total_q=1,
        max_batch=1,
        max_cache_tokens=4096,
        max_page_table_width=64,
        num_cache_pages=64,
        **kwargs,
    )


def test_selected_splits_bypass_occupancy_default():
    heuristic = choose_num_splits(
        max_cache_tokens=4096,
        max_total_q=1,
        num_q_heads=64,
        query_tile=1,
        sm_count=148,
        budget=None,
    )
    assert heuristic == 16
    caps = _caps()
    assert plan_dense_mla_scratch(caps).num_splits == 1
    selected = plan_dense_mla_scratch(caps, num_splits=64)
    assert selected.num_splits == 64
    assert selected.chunks_per_split == 1


@pytest.mark.parametrize("window_size", [None, 128])
def test_selected_splits_match_preparation_memory_and_materialization(window_size):
    caps = _caps(window_size=window_size)
    declaration = dense_mla.plan(caps)
    config = dense_mla.DenseMlaConfig(max_splits=64)
    expected = plan_dense_mla_scratch(caps, num_splits=64)
    memory = declaration._memory_requirements(config, None)
    state = declaration._materialize(SimpleNamespace(config=config), None)
    assert state.layout.num_splits == 64
    assert state.layout.scratch_specs() == expected.scratch_specs()
    assert memory.scratch == expected.scratch_specs()


@pytest.mark.parametrize("splits", [0, 65, True, 1.5])
def test_selected_splits_reject_invalid_capacity(splits):
    with pytest.raises(ValueError, match="cache chunk count"):
        plan_dense_mla_scratch(_caps(), num_splits=splits)


@pytest.mark.parametrize(
    "budget,match",
    [
        (dense_mla.Budget(max_splits=16), "split budget"),
        (dense_mla.Budget(max_partial_rows=16), "partial rows"),
    ],
)
def test_selected_splits_respect_caller_budgets(budget, match):
    caps = _caps(budget=budget)
    with pytest.raises(ValueError, match=match):
        plan_dense_mla_scratch(caps, num_splits=64)
    declaration = dense_mla.plan(caps)
    config = dense_mla.DenseMlaConfig(max_splits=64)
    with pytest.raises(ValueError, match=match):
        declaration._memory_requirements(config, None)
    assert (
        plan_dense_mla_scratch(replace(caps, budget=None), num_splits=1).num_splits == 1
    )


@pytest.mark.parametrize(
    "budget,limit",
    [
        (dense_mla.Budget(max_splits=7), 7),
        (dense_mla.Budget(max_partial_rows=56), 2),
        (dense_mla.Budget(max_partial_rows=0), 1),
        (dense_mla.Budget(max_partial_rows=27), 1),
        (dense_mla.Budget(max_splits=7, max_partial_rows=84), 3),
    ],
)
def test_autotuning_enumerates_only_candidates_within_caller_budgets(budget, limit):
    caps = replace(
        _caps(budget=budget),
        max_total_q=28,
        max_batch=28,
        max_cache_tokens=65536,
        max_page_table_width=1024,
    )
    declaration = dense_mla.plan(caps)
    contract = declaration.contract
    configuration = contract.configure(
        declaration.query, device=None, override=None, search=True
    )
    candidates = [
        configuration.default,
        *(config for _, config in contract.iterate(configuration)),
    ]
    assert len(candidates) > 1
    assert max(config.max_splits for config in candidates) == limit
    for config in candidates:
        memory = declaration._memory_requirements(config, None)
        state = declaration._materialize(SimpleNamespace(config=config), None)
        assert memory.scratch == state.layout.scratch_specs()
    payload = declaration.query.to_dict()
    assert dense_mla.DenseMlaQuery.from_dict(payload) == declaration.query
    assert declaration.query != dense_mla.plan(replace(caps, budget=None)).query
    with pytest.raises(ValueError, match="scratch budget"):
        contract.configure(
            declaration.query,
            device=None,
            override=dense_mla.DenseMlaConfig(max_splits=limit + 1),
            search=True,
        )


@torch.inference_mode()
def test_budgeted_long_context_graph_matches_attention_reference():
    from .test_dense_mla import _bind, _prepared_scope
    from ..conftest import require_b12x

    device = require_b12x()
    rows, heads, tokens = 28, 96, 65536
    budget = dense_mla.Budget(max_partial_rows=(64 << 20) // (heads * 513 * 4))
    caps = dense_mla.Caps(
        device=device,
        mode="decode",
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=heads,
        page_size=128,
        max_total_q=rows,
        max_batch=rows,
        max_cache_tokens=tokens,
        max_page_table_width=tokens // 128,
        num_cache_pages=tokens // 128,
        partial_dtype=torch.float32,
        use_cuda_graph=True,
        budget=budget,
    )
    # Exercise the largest legal partial allocation, including the final reduction.
    plan = dense_mla.plan(
        caps,
        override=dense_mla.DenseMlaConfig(max_splits=budget.max_partial_rows // rows),
    )
    torch.manual_seed(31)
    query = (torch.randn(rows, heads, 576, device=device) * 0.1).to(torch.float8_e4m3fn)
    cache = (torch.randn(tokens // 128, 128, 576, device=device) * 0.1).to(query.dtype)
    pages = torch.arange(tokens // 128, device=device, dtype=torch.int32).repeat(
        rows, 1
    )
    lengths = torch.full((rows,), tokens, device=device, dtype=torch.int32)
    starts = torch.arange(rows + 1, device=device, dtype=torch.int32)
    output = torch.empty(rows, heads, 512, dtype=torch.bfloat16, device=device)
    unit = torch.ones(1, device=device)
    with _prepared_scope():
        binding = _bind(
            plan,
            q=query,
            kv_cache=cache,
            output=output,
            page_table=pages,
            cache_seqlens=lengths,
            cu_seqlens_q=starts,
            sm_scale=192**-0.5,
            kv_scale=unit,
            q_scale=unit,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual, lse = dense_mla.run(binding=binding)
        for context in (65536, 8192):
            lengths.fill_(context)
            expected, expected_lse = dense_mla.reference(
                query,
                cache,
                pages,
                lengths,
                starts,
                sm_scale=192**-0.5,
                kv_scale=unit,
                q_scale=unit,
            )
            allocated = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated
            torch.testing.assert_close(
                actual.float(), expected.float(), rtol=0.02, atol=5e-4
            )
            torch.testing.assert_close(lse, expected_lse, rtol=2e-5, atol=2e-5)
        graph.reset()


@pytest.mark.parametrize(
    (
        "mode",
        "kv_dtype",
        "heads",
        "batch",
        "total_q",
        "kv_tokens",
        "num_pages",
        "expected",
    ),
    [
        # Batched decode with independent_tiles >= 2 * sm_count -> ceil(active_kv / 12 MiB) above 16 MiB.
        ("decode", torch.bfloat16, 128, 8, 8, 4096, 8 * 64, 3),
        ("decode", torch.bfloat16, 128, 16, 16, 4096, 16 * 64, 6),
        ("decode", torch.bfloat16, 128, 32, 32, 4096, 32 * 64, 12),
        ("decode", torch.bfloat16, 128, 32, 32, 8192, 32 * 128, 24),
        ("decode", torch.bfloat16, 128, 32, 32, 512, 32 * 8, 2),
        ("decode", torch.float8_e4m3fn, 128, 16, 16, 2048, 16 * 32, 2),
        ("decode", torch.float8_e4m3fn, 128, 16, 16, 4096, 16 * 64, 3),
        ("decode", torch.float8_e4m3fn, 128, 32, 32, 1024, 32 * 16, 2),
        ("decode", torch.float8_e4m3fn, 128, 32, 32, 4096, 32 * 64, 6),
        ("decode", torch.float8_e4m3fn, 128, 32, 32, 8192, 32 * 128, 12),
        # Unaligned small/medium batched decode grids (T in {32, 64, 128}) amortize wave overlap.
        ("decode", torch.float8_e4m3fn, 128, 4, 4, 8192, 4 * 128, 6),
        ("decode", torch.bfloat16, 128, 4, 4, 8192, 4 * 128, 12),
        ("decode", torch.float8_e4m3fn, 64, 4, 4, 8192, 4 * 128, 12),
        ("decode", torch.float8_e4m3fn, 64, 4, 4, 32768, 4 * 512, 24),
        ("decode", torch.float8_e4m3fn, 128, 2, 2, 8192, 2 * 128, 12),
        ("decode", torch.float8_e4m3fn, 128, 8, 8, 4096, 8 * 64, 3),
        ("decode", torch.bfloat16, 64, 8, 8, 16384, 8 * 256, 12),
        # Wave-aligned decode grids (T divides or is a multiple of 48) keep occupancy / 20 MiB defaults.
        ("decode", torch.float8_e4m3fn, 64, 2, 2, 16384, 2 * 256, 3),
        ("decode", torch.float8_e4m3fn, 128, 3, 3, 8192, 3 * 128, 1),
        ("decode", torch.float8_e4m3fn, 128, 6, 6, 8192, 6 * 128, 3),
        # Verify: batched L2 splits, borderline merge-cost guard, and B=1 unaligned bf16 T=32.
        ("verify", torch.bfloat16, 128, 8, 32, 4096, 8 * 64, 3),
        ("verify", torch.bfloat16, 128, 16, 64, 16384, 16 * 256, 24),
        ("verify", torch.float8_e4m3fn, 128, 16, 64, 2048, 16 * 32, 1),
        ("verify", torch.bfloat16, 128, 1, 4, 8192, 128, 12),
        ("verify", torch.float8_e4m3fn, 128, 1, 4, 8192, 128, 3),
        # Batched extend (B >= 2, avg_q <= 64): > 16 MiB targets <= 9 MiB/split, capped by 512 MiB scratch.
        ("extend", torch.float8_e4m3fn, 128, 8, 512, 8192, 8 * 128, 4),
        ("extend", torch.float8_e4m3fn, 64, 8, 512, 8192, 8 * 128, 4),
        ("extend", torch.bfloat16, 128, 8, 512, 8192, 8 * 128, 7),
        ("extend", torch.bfloat16, 64, 8, 512, 8192, 8 * 128, 8),
        ("extend", torch.float8_e4m3fn, 128, 4, 64, 16384, 4 * 256, 4),
        ("extend", torch.float8_e4m3fn, 128, 8, 512, 2048, 8 * 32, 1),
        # Large-Q and single-request extend split only when per-request KV > 16 MiB (with query_tile <= 2 or avg_q <= 64).
        ("extend", torch.bfloat16, 128, 4, 1024, 4096, 4 * 64, 1),
        ("extend", torch.float8_e4m3fn, 128, 8, 1024, 8192, 8 * 128, 1),
        ("extend", torch.bfloat16, 128, 8, 1024, 16384, 8 * 256, 2),
        ("extend", torch.bfloat16, 128, 1, 128, 16384, 256, 2),
        ("extend", torch.float8_e4m3fn, 128, 1, 128, 32768, 512, 1),
        ("extend", torch.float8_e4m3fn, 128, 1, 64, 32768, 512, 2),
        # Below-threshold KV, shared prefix pages, and single-request decode stay on occupancy defaults.
        ("decode", torch.bfloat16, 128, 32, 32, 256, 32 * 4, 1),
        ("decode", torch.float8_e4m3fn, 128, 32, 32, 512, 32 * 8, 1),
        ("decode", torch.bfloat16, 128, 32, 32, 4096, 64, 1),
        ("decode", torch.bfloat16, 128, 1, 1, 65536, 1024, 3),
    ],
)
def test_sm121_l2_bounded_split_defaults_and_non_sm121_preservation(
    mode, kv_dtype, heads, batch, total_q, kv_tokens, num_pages, expected
):
    from b12x.attention.dense_mla._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "SM121")
    sm120 = DeviceIdentity("nvidia", (12, 0), 170, "SM120")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")

    caps = dense_mla.Caps(
        device="cpu",
        mode=mode,
        kv_dtype=kv_dtype,
        q_dtype=kv_dtype,
        num_q_heads=heads,
        page_size=64,
        max_total_q=total_q,
        max_batch=batch,
        max_cache_tokens=kv_tokens,
        max_page_table_width=kv_tokens // 64,
        num_cache_pages=num_pages,
    )
    declaration = dense_mla.plan(caps)
    q = declaration.query

    default_121 = TUNING.default_config(q, sm121)
    assert default_121.max_splits == expected
    TUNING.validate_config(q, default_121, sm121)
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        space = TUNING.parameter_space(active, sm121)
        assert default_121.max_splits in {
            cfg["max_splits"] for cfg in space.configurations()
        }
        choices = {cfg for _, cfg in TUNING.choices(active, sm121)}
        assert default_121 in choices
        if effort == "off":
            assert choices == {default_121}

    # Non-SM121 devices and device=None keep exact choose_num_splits defaults and parameter spaces.
    expected_query_tile = (
        1
        if (mode == "decode" or batch != 1)
        else (4 if kv_dtype == torch.float8_e4m3fn and total_q >= 3 else 2)
    )
    for other_device in (sm120, sm103, None):
        expected_other = choose_num_splits(
            max_cache_tokens=kv_tokens,
            max_total_q=total_q,
            num_q_heads=heads,
            query_tile=expected_query_tile,
            sm_count=1 if other_device is None else other_device.sm_count,
            budget=None,
        )
        other_cfg = TUNING.default_config(q, other_device)
        assert other_cfg.max_splits == expected_other
        TUNING.validate_config(q, other_cfg, other_device)
        assert expected_other in {
            cfg["max_splits"]
            for cfg in TUNING.parameter_space(q, other_device).configurations()
        }

    assert TUNING.candidate_contract_version == 6


def test_sm121_l2_splits_respect_caller_budgets_scratch_cap_and_windows():
    from b12x.attention.dense_mla._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "SM121")
    # Budget max_splits cap on decode
    caps_cap = dense_mla.Caps(
        device="cpu",
        mode="decode",
        kv_dtype=torch.bfloat16,
        num_q_heads=128,
        page_size=64,
        max_total_q=32,
        max_batch=32,
        max_cache_tokens=4096,
        max_page_table_width=64,
        num_cache_pages=32 * 64,
        budget=dense_mla.Budget(max_splits=4),
    )
    assert TUNING.default_config(dense_mla.plan(caps_cap).query, sm121).max_splits == 4

    # Budget max_partial_rows == 0 preserves single-split direct output on decode and extend
    caps_zero = replace(caps_cap, budget=dense_mla.Budget(max_partial_rows=0))
    assert TUNING.default_config(dense_mla.plan(caps_zero).query, sm121).max_splits == 1

    caps_ext = dense_mla.Caps(
        device="cpu",
        mode="extend",
        kv_dtype=torch.float8_e4m3fn,
        q_dtype=torch.float8_e4m3fn,
        num_q_heads=128,
        page_size=64,
        max_total_q=512,
        max_batch=8,
        max_cache_tokens=8192,
        max_page_table_width=128,
        num_cache_pages=8 * 128,
        budget=dense_mla.Budget(max_splits=2),
    )
    assert TUNING.default_config(dense_mla.plan(caps_ext).query, sm121).max_splits == 2
    caps_ext_zero = replace(caps_ext, budget=dense_mla.Budget(max_partial_rows=0))
    assert (
        TUNING.default_config(dense_mla.plan(caps_ext_zero).query, sm121).max_splits
        == 1
    )

    # Sliding window bounds effective attended tokens below the 16 MiB L2 overflow threshold
    caps_ext_win = replace(caps_ext, budget=None, window_size=1024)
    assert (
        TUNING.default_config(dense_mla.plan(caps_ext_win).query, sm121).max_splits == 1
    )

    # 512 MiB scratch cap bounds extreme fp32 partial allocations (512 MiB / (128 * 128 * 513 * 4) = 15)
    caps_fp32 = replace(
        caps_cap,
        max_total_q=128,
        max_batch=128,
        max_cache_tokens=8192,
        max_page_table_width=128,
        num_cache_pages=128 * 128,
        partial_dtype=torch.float32,
        budget=None,
    )
    assert (
        TUNING.default_config(dense_mla.plan(caps_fp32).query, sm121).max_splits == 15
    )

    # 512 MiB scratch cap blocks splitting when one split alone exceeds 256 MiB
    caps_huge_ext = dense_mla.Caps(
        device="cpu",
        mode="extend",
        kv_dtype=torch.bfloat16,
        q_dtype=torch.bfloat16,
        num_q_heads=128,
        page_size=64,
        max_total_q=2048,
        max_batch=8,
        max_cache_tokens=16384,
        max_page_table_width=256,
        num_cache_pages=8 * 256,
    )
    assert (
        TUNING.default_config(dense_mla.plan(caps_huge_ext).query, sm121).max_splits
        == 1
    )


def test_sm121_default_config_contract_invariants_across_modes_and_efforts():
    from b12x.attention.dense_mla._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "SM121")
    for mode, q_per_req in (
        ("decode", 1),
        ("verify", 4),
        ("extend", 16),
        ("extend", 64),
        ("extend", 128),
    ):
        for kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
            for heads in (64, 128):
                for batch in (1, 2, 4, 8):
                    for kv_tokens in (512, 2048, 8192, 16384):
                        total_q = batch * q_per_req
                        pages_per_req = kv_tokens // 64
                        for budget in (
                            None,
                            dense_mla.Budget(max_splits=3),
                            dense_mla.Budget(max_partial_rows=total_q * 2),
                        ):
                            caps = dense_mla.Caps(
                                device="cpu",
                                mode=mode,
                                kv_dtype=kv_dtype,
                                q_dtype=kv_dtype,
                                num_q_heads=heads,
                                page_size=64,
                                max_total_q=total_q,
                                max_batch=batch,
                                max_cache_tokens=kv_tokens,
                                max_page_table_width=pages_per_req,
                                num_cache_pages=batch * pages_per_req,
                                budget=budget,
                            )
                            q = dense_mla.plan(caps).query
                            cfg = TUNING.default_config(q, sm121)
                            TUNING.validate_config(q, cfg, sm121)
                            for effort in ("off", "default", "audit"):
                                active = replace(q, autotune_effort=effort)
                                choices = {c for _, c in TUNING.choices(active, sm121)}
                                assert cfg in choices
                                if effort == "off":
                                    assert choices == {cfg}


@torch.inference_mode()
@pytest.mark.parametrize(
    ("mode", "kv_dtype", "heads", "batch", "q_per_req", "kv_tokens", "expected_splits"),
    [
        ("decode", torch.bfloat16, 64, 16, 1, 4096, 6),
        ("decode", torch.float8_e4m3fn, 64, 32, 1, 4096, 6),
        ("decode", torch.float8_e4m3fn, 128, 4, 1, 8192, 6),
        ("decode", torch.bfloat16, 128, 4, 1, 8192, 12),
        ("extend", torch.float8_e4m3fn, 128, 8, 64, 8192, 4),
        ("extend", torch.bfloat16, 64, 8, 64, 8192, 8),
        ("extend", torch.bfloat16, 64, 1, 128, 16384, 2),
    ],
)
def test_sm121_default_l2_splits_match_reference_under_graph_replay(
    mode, kv_dtype, heads, batch, q_per_req, kv_tokens, expected_splits
):
    from b12x.attention.dense_mla._tuning import DenseMlaConfig, TUNING
    from b12x.preparation import DeviceIdentity
    from .test_dense_mla import _bind, _prepared_scope
    from ..conftest import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path verification requires an SM121 GPU")

    total_q = batch * q_per_req
    page_size = 64
    pages_per_req = kv_tokens // page_size
    num_pages = batch * pages_per_req
    caps = dense_mla.Caps(
        device=device,
        mode=mode,
        kv_dtype=kv_dtype,
        q_dtype=kv_dtype,
        num_q_heads=heads,
        page_size=page_size,
        max_total_q=total_q,
        max_batch=batch,
        max_cache_tokens=kv_tokens,
        max_page_table_width=pages_per_req,
        num_cache_pages=num_pages,
        use_cuda_graph=True,
    )
    plan = dense_mla.plan(caps)
    single_split_plan = dense_mla.plan(caps, override=DenseMlaConfig(max_splits=1))
    props = torch.cuda.get_device_properties(device)
    sm121 = DeviceIdentity("nvidia", (12, 1), props.multi_processor_count, "SM121")
    assert TUNING.default_config(plan.query, sm121).max_splits == expected_splits

    torch.manual_seed(42 + batch + q_per_req)
    q = (torch.randn(total_q, heads, 576, device=device) * 0.1).to(kv_dtype)
    kv = (torch.randn(num_pages, page_size, 576, device=device) * 0.1).to(kv_dtype)
    pages = torch.arange(num_pages, device=device, dtype=torch.int32).view(
        batch, pages_per_req
    )
    lengths = torch.full((batch,), kv_tokens, device=device, dtype=torch.int32)
    starts = torch.arange(0, total_q + 1, q_per_req, device=device, dtype=torch.int32)
    output = torch.full(
        (total_q, heads, 512), float("nan"), dtype=torch.bfloat16, device=device
    )
    lse_out = torch.full(
        (total_q, heads), float("nan"), dtype=torch.float32, device=device
    )
    single_output = torch.full_like(output, float("nan"))
    single_lse_out = torch.full_like(lse_out, float("nan"))
    extra = {}
    if kv_dtype == torch.float8_e4m3fn:
        unit = torch.ones(1, device=device)
        extra["kv_scale"] = unit
        extra["q_scale"] = unit

    with _prepared_scope():
        binding = _bind(
            plan,
            q=q,
            kv_cache=kv,
            output=output,
            lse_output=lse_out,
            page_table=pages,
            cache_seqlens=lengths,
            cu_seqlens_q=starts,
            sm_scale=192**-0.5,
            **extra,
        )
        single_binding = _bind(
            single_split_plan,
            q=q,
            kv_cache=kv,
            output=single_output,
            lse_output=single_lse_out,
            page_table=pages,
            cache_seqlens=lengths,
            cu_seqlens_q=starts,
            sm_scale=192**-0.5,
            **extra,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual, lse = dense_mla.run(binding=binding)
        output.fill_(float("nan"))
        lse_out.fill_(float("nan"))
        graph.replay()
        single_actual, single_lse = dense_mla.run(binding=single_binding)
        torch.cuda.synchronize(device)
        expected, expected_lse = dense_mla.reference(
            q,
            kv,
            pages,
            lengths,
            starts,
            sm_scale=192**-0.5,
            **extra,
        )
        assert torch.isfinite(actual).all()
        assert torch.isfinite(lse).all()
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=0.02, atol=1e-2
        )
        torch.testing.assert_close(lse, expected_lse, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(
            actual.float(), single_actual.float(), rtol=0.02, atol=1e-2
        )
        torch.testing.assert_close(lse, single_lse, rtol=1e-3, atol=1e-3)
        graph.reset()


@pytest.mark.parametrize("mode", ("extend", "verify"))
def test_sm121_l2_scratch_cap_counts_fp32_lse_and_alignment(mode: str) -> None:
    from b12x.attention.dense_mla._scratch import Caps, _dense_mla_scratch_layout
    from b12x.attention.dense_mla._tuning import (
        DenseMlaQuery,
        TUNING,
        _SM121_L2_SCRATCH_CAP_BYTES,
    )
    from b12x.preparation import DeviceIdentity, FrozenMapping

    gb10 = DeviceIdentity(
        vendor="nvidia",
        product_name="NVIDIA GB10",
        compute_capability=(12, 1),
        sm_count=48,
    )

    def _make_query(query_rows: int) -> DenseMlaQuery:
        return DenseMlaQuery(
            mode=mode,
            q_dtype="bfloat16",
            kv_dtype="bfloat16",
            num_q_heads=128,
            qk_head_dim=576,
            v_head_dim=512,
            page_size=64,
            query_rows=query_rows,
            max_batch=32,
            cache_tokens=4096,
            physical_record_width=576,
            window_size=None,
            use_cuda_graph=False,
            max_page_table_width=64,
            num_cache_pages=2048,
            abi=FrozenMapping({"version": 1}),
        )

    def _partial_bytes(query_rows: int, num_splits: int) -> int:
        caps = Caps(
            device=torch.device("cpu"),
            mode=mode,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            num_q_heads=128,
            page_size=64,
            max_total_q=query_rows,
            max_batch=32,
            max_cache_tokens=4096,
            max_page_table_width=64,
            num_cache_pages=2048,
            physical_record_width=576,
            head_dim=576,
            v_head_dim=512,
        )
        return (
            _dense_mla_scratch_layout(caps, num_splits=num_splits).nbytes
            - _dense_mla_scratch_layout(caps, num_splits=1).nbytes
        )

    # At 2044 rows, 2 splits require 537,915,392 bytes with FP32 partial LSE (> 512 MiB cap).
    assert _partial_bytes(2044, 2) == 537_915_392
    q_over = _make_query(2044)
    cfg_over = TUNING.default_config(q_over, gb10)
    assert cfg_over.max_splits == 1
    assert _partial_bytes(2044, cfg_over.max_splits) <= _SM121_L2_SCRATCH_CAP_BYTES

    # At 2040 rows, 2 splits fit within the 512 MiB partial scratch cap.
    q_fit = _make_query(2040)
    cfg_fit = TUNING.default_config(q_fit, gb10)
    assert cfg_fit.max_splits == 2
    assert _partial_bytes(2040, cfg_fit.max_splits) <= _SM121_L2_SCRATCH_CAP_BYTES
