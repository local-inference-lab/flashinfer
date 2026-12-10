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
    ("mode", "kv_dtype", "heads", "batch", "total_q", "kv_tokens", "num_pages", "expected"),
    [
        # Batched decode exceeding SM121 20 MiB L2 threshold -> ceil(active_kv_bytes / 12 MiB).
        ("decode", torch.bfloat16, 128, 8, 8, 4096, 8 * 64, 3),
        ("decode", torch.bfloat16, 128, 16, 16, 4096, 16 * 64, 6),
        ("decode", torch.bfloat16, 128, 32, 32, 4096, 32 * 64, 12),
        ("decode", torch.bfloat16, 128, 32, 32, 8192, 32 * 128, 24),
        ("decode", torch.float8_e4m3fn, 128, 16, 16, 4096, 16 * 64, 3),
        ("decode", torch.float8_e4m3fn, 128, 32, 32, 4096, 32 * 64, 6),
        ("decode", torch.float8_e4m3fn, 128, 32, 32, 8192, 32 * 128, 12),
        ("verify", torch.bfloat16, 128, 8, 32, 4096, 8 * 64, 3),
        # <= 20 MiB active KV (short KV or shared prefix pages) stays on occupancy default.
        ("decode", torch.bfloat16, 128, 32, 32, 512, 32 * 8, 1),
        ("decode", torch.float8_e4m3fn, 128, 32, 32, 1024, 32 * 16, 1),
        ("decode", torch.bfloat16, 128, 32, 32, 4096, 64, 1),
        # Single-request decode and extend mode are unchanged.
        ("decode", torch.bfloat16, 128, 1, 1, 65536, 1024, 3),
        ("extend", torch.bfloat16, 128, 4, 1024, 4096, 4 * 64, 1),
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
        choices = {cfg for _, cfg in TUNING.choices(active, sm121)}
        assert default_121 in choices
        if effort == "off":
            assert choices == {default_121}

    # Non-SM121 devices and device=None keep exact choose_num_splits defaults.
    for other_device in (sm120, sm103, None):
        expected_other = choose_num_splits(
            max_cache_tokens=kv_tokens,
            max_total_q=total_q,
            num_q_heads=heads,
            query_tile=1,
            sm_count=1 if other_device is None else other_device.sm_count,
            budget=None,
        )
        assert TUNING.default_config(q, other_device).max_splits == expected_other

    assert TUNING.candidate_contract_version == 5


def test_sm121_l2_splits_respect_caller_budgets_and_scratch_cap():
    from b12x.attention.dense_mla._tuning import TUNING
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "SM121")
    # Budget max_splits cap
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

    # Budget max_partial_rows == 0 preserves single-split direct output
    caps_zero = replace(caps_cap, budget=dense_mla.Budget(max_partial_rows=0))
    assert TUNING.default_config(dense_mla.plan(caps_zero).query, sm121).max_splits == 1

    # Scratch cap bounds extreme fp32 partial allocations (128 MiB / (32 * 128 * 513 * 4) = 15)
    caps_fp32 = replace(
        caps_cap,
        max_cache_tokens=8192,
        max_page_table_width=128,
        num_cache_pages=32 * 128,
        partial_dtype=torch.float32,
        budget=None,
    )
    assert TUNING.default_config(dense_mla.plan(caps_fp32).query, sm121).max_splits == 15


@torch.inference_mode()
@pytest.mark.parametrize(
    ("kv_dtype", "batch", "kv_tokens", "expected_splits"),
    [
        (torch.bfloat16, 16, 4096, 6),
        (torch.float8_e4m3fn, 32, 4096, 6),
    ],
)
def test_sm121_default_l2_splits_match_reference_under_graph_replay(
    kv_dtype, batch, kv_tokens, expected_splits
):
    from b12x.attention.dense_mla._tuning import TUNING
    from b12x.preparation import DeviceIdentity
    from .test_dense_mla import _bind, _prepared_scope
    from ..conftest import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path verification requires an SM121 GPU")

    heads = 64
    page_size = 64
    pages_per_req = kv_tokens // page_size
    num_pages = batch * pages_per_req
    caps = dense_mla.Caps(
        device=device,
        mode="decode",
        kv_dtype=kv_dtype,
        q_dtype=kv_dtype,
        num_q_heads=heads,
        page_size=page_size,
        max_total_q=batch,
        max_batch=batch,
        max_cache_tokens=kv_tokens,
        max_page_table_width=pages_per_req,
        num_cache_pages=num_pages,
        use_cuda_graph=True,
    )
    plan = dense_mla.plan(caps)
    props = torch.cuda.get_device_properties(device)
    sm121 = DeviceIdentity("nvidia", (12, 1), props.multi_processor_count, "SM121")
    assert TUNING.default_config(plan.query, sm121).max_splits == expected_splits

    torch.manual_seed(42 + batch)
    q = (torch.randn(batch, heads, 576, device=device) * 0.1).to(kv_dtype)
    kv = (torch.randn(num_pages, page_size, 576, device=device) * 0.1).to(kv_dtype)
    pages = torch.arange(num_pages, device=device, dtype=torch.int32).view(
        batch, pages_per_req
    )
    lengths = torch.full((batch,), kv_tokens, device=device, dtype=torch.int32)
    starts = torch.arange(batch + 1, device=device, dtype=torch.int32)
    output = torch.full((batch, heads, 512), float("nan"), dtype=torch.bfloat16, device=device)
    lse_out = torch.full((batch, heads), float("nan"), dtype=torch.float32, device=device)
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
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual, lse = dense_mla.run(binding=binding)
        output.fill_(float("nan"))
        lse_out.fill_(float("nan"))
        graph.replay()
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
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=1e-2)
        torch.testing.assert_close(lse, expected_lse, rtol=1e-3, atol=1e-3)
        graph.reset()
