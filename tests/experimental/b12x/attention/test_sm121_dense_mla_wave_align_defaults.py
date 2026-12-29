"""SM121 dense MLA wave-alignment, verify L2 split defaults, and graph parity."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import dense_mla
from b12x.attention.dense_mla._tuning import DenseMlaConfig, TUNING
from b12x.attention.dense_mla.planner import choose_num_splits
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.preparation._efficiency import AutotuneEffort

from ..conftest import require_b12x

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
_SM120_48SM = DeviceIdentity("nvidia", (12, 0), 48, "Synthetic SM120-48SM")
_SM103 = DeviceIdentity("nvidia", (10, 3), 160, "Synthetic SM103")
_SM89 = DeviceIdentity("nvidia", (8, 9), 128, "Synthetic SM89")


def _caps(
    *,
    mode: str,
    kv_dtype: torch.dtype,
    heads: int,
    batch: int,
    q_per_req: int,
    kv_tokens: int,
    num_pages: int | None = None,
    window_size: int | None = None,
    budget: dense_mla.Budget | None = None,
    device: str | torch.device = "cpu",
    use_cuda_graph: bool = False,
) -> dense_mla.Caps:
    page_size = 64
    pages_per_req = kv_tokens // page_size
    return dense_mla.Caps(
        device=device,
        mode=mode,
        kv_dtype=kv_dtype,
        q_dtype=kv_dtype,
        num_q_heads=heads,
        page_size=page_size,
        max_total_q=batch * q_per_req,
        max_batch=batch,
        max_cache_tokens=kv_tokens,
        max_page_table_width=pages_per_req,
        num_cache_pages=batch * pages_per_req if num_pages is None else num_pages,
        window_size=window_size,
        budget=budget,
        use_cuda_graph=use_cuda_graph,
    )


@pytest.mark.parametrize(
    (
        "mode",
        "kv_dtype",
        "heads",
        "batch",
        "q_per_req",
        "kv_tokens",
        "expected_sm121",
        "expected_sm120",
        "expected_sm120_48sm",
        "expected_sm103",
        "expected_sm89",
    ),
    [
        # Admitted unaligned verify shapes <= 16 MiB active KV (tier 1: 1..2 MiB/req -> wave_align;
        # tier 2: >= 2 MiB/req with independent_tiles <= 3 * sm_count -> 2 * wave_align).
        ("verify", torch.float8_e4m3fn, 128, 2, 4, 2048, 3, 4, 1, 1, 1),
        ("verify", torch.float8_e4m3fn, 128, 2, 4, 4096, 6, 4, 1, 1, 1),
        ("verify", torch.float8_e4m3fn, 128, 2, 4, 8192, 6, 4, 1, 1, 1),
        ("verify", torch.float8_e4m3fn, 128, 4, 2, 4096, 6, 4, 1, 1, 1),
        ("verify", torch.float8_e4m3fn, 128, 2, 2, 4096, 6, 8, 2, 5, 2),
        ("verify", torch.float8_e4m3fn, 64, 2, 4, 2048, 3, 8, 2, 5, 2),
        ("verify", torch.float8_e4m3fn, 64, 2, 4, 4096, 6, 8, 2, 5, 2),
        ("verify", torch.float8_e4m3fn, 64, 4, 4, 2048, 3, 4, 1, 1, 1),
        ("verify", torch.float8_e4m3fn, 64, 4, 4, 4096, 6, 4, 1, 1, 1),
        ("verify", torch.bfloat16, 128, 2, 4, 1024, 3, 4, 1, 1, 1),
        ("verify", torch.bfloat16, 128, 2, 4, 2048, 6, 4, 1, 1, 1),
        ("verify", torch.bfloat16, 128, 2, 4, 4096, 6, 4, 1, 1, 1),
        ("verify", torch.bfloat16, 64, 2, 4, 1024, 3, 8, 2, 2, 2),
        ("verify", torch.bfloat16, 64, 4, 4, 1024, 3, 4, 1, 1, 1),
        ("verify", torch.bfloat16, 128, 1, 8, 1024, 3, 8, 2, 2, 2),
        ("verify", torch.bfloat16, 128, 1, 8, 2048, 6, 8, 2, 5, 2),
        ("verify", torch.bfloat16, 128, 1, 8, 4096, 6, 8, 2, 5, 2),
        ("verify", torch.bfloat16, 64, 1, 8, 2048, 6, 11, 3, 5, 4),
        ("verify", torch.bfloat16, 64, 1, 8, 4096, 6, 11, 3, 5, 4),
        ("verify", torch.bfloat16, 128, 1, 4, 2048, 6, 11, 3, 5, 4),
        ("verify", torch.bfloat16, 128, 1, 4, 4096, 6, 11, 3, 5, 4),
        # Large unaligned verify grids (independent_tiles = 256 > 3 * 48) passing merge-cost guard.
        ("verify", torch.float8_e4m3fn, 128, 4, 4, 4096, 3, 2, 1, 1, 1),
        ("verify", torch.bfloat16, 128, 4, 4, 2048, 3, 2, 1, 1, 1),
        ("verify", torch.bfloat16, 64, 8, 4, 1024, 3, 2, 1, 1, 1),
        # Unaligned verify shapes > 16 MiB active KV with independent_tiles <= 3 * sm_count (6 MiB/split).
        ("verify", torch.float8_e4m3fn, 64, 4, 4, 16384, 6, 4, 1, 1, 1),
        ("verify", torch.bfloat16, 128, 2, 4, 16384, 6, 4, 1, 1, 1),
        ("verify", torch.bfloat16, 64, 4, 4, 16384, 12, 4, 1, 1, 1),
        # Single-request FP8 verify (query_tile=4) <= 16 MiB active KV: wave-align without over-splitting.
        ("verify", torch.float8_e4m3fn, 128, 1, 8, 16384, 3, 11, 3, 5, 4),
        ("verify", torch.float8_e4m3fn, 128, 1, 16, 4096, 3, 8, 2, 5, 2),
        ("verify", torch.float8_e4m3fn, 128, 1, 16, 16384, 3, 8, 2, 5, 2),
        # Single-request FP8 verify > 16 MiB active KV preserves L2-overflow splitting (including wave_align > 6).
        ("verify", torch.float8_e4m3fn, 128, 1, 8, 32768, 12, 17, 3, 5, 4),
        ("verify", torch.float8_e4m3fn, 128, 1, 8, 131072, 24, 17, 3, 5, 4),
        ("verify", torch.float8_e4m3fn, 128, 1, 16, 131072, 12, 8, 2, 5, 2),
        ("verify", torch.float8_e4m3fn, 32, 1, 20, 131072, 24, 28, 7, 8, 19),
        ("verify", torch.float8_e4m3fn, 32, 1, 100, 65536, 6, 5, 1, 3, 1),
        # Admitted unaligned decode shapes <= 16 MiB active KV (including odd batches).
        ("decode", torch.float8_e4m3fn, 128, 4, 1, 2048, 3, 8, 2, 5, 2),
        ("decode", torch.float8_e4m3fn, 128, 8, 1, 2048, 3, 4, 1, 1, 1),
        ("decode", torch.float8_e4m3fn, 128, 5, 1, 2048, 3, 7, 1, 2, 3),
        ("decode", torch.float8_e4m3fn, 64, 5, 1, 2048, 6, 4, 1, 4, 3),
        ("decode", torch.bfloat16, 128, 2, 1, 2048, 6, 11, 3, 5, 4),
        ("decode", torch.bfloat16, 128, 4, 1, 1024, 3, 8, 2, 2, 2),
        ("decode", torch.bfloat16, 128, 8, 1, 1024, 3, 4, 1, 1, 1),
    ],
)
def test_sm121_wave_align_and_verify_defaults_and_non_sm121_invariance(
    mode: str,
    kv_dtype: torch.dtype,
    heads: int,
    batch: int,
    q_per_req: int,
    kv_tokens: int,
    expected_sm121: int,
    expected_sm120: int,
    expected_sm120_48sm: int,
    expected_sm103: int,
    expected_sm89: int,
) -> None:
    q = dense_mla.plan(
        _caps(
            mode=mode,
            kv_dtype=kv_dtype,
            heads=heads,
            batch=batch,
            q_per_req=q_per_req,
            kv_tokens=kv_tokens,
        )
    ).query

    cfg_121 = TUNING.default_config(q, _SM121)
    assert cfg_121 == DenseMlaConfig(max_splits=expected_sm121)
    TUNING.validate_config(q, cfg_121, _SM121)

    for effort in (AutotuneEffort.OFF, AutotuneEffort.DEFAULT, AutotuneEffort.AUDIT):
        active = replace(q, autotune_effort=effort.value)
        eligible = {cfg for _, cfg in TUNING.eligible_plan(active, _SM121).candidates}
        assert cfg_121 in eligible
        if effort is AutotuneEffort.OFF:
            assert eligible == {cfg_121}

    for dev, expected in (
        (_SM120, expected_sm120),
        (_SM120_48SM, expected_sm120_48sm),
        (_SM103, expected_sm103),
        (_SM89, expected_sm89),
        (None, 1),
    ):
        assert TUNING.default_config(q, dev) == DenseMlaConfig(max_splits=expected)
        TUNING.validate_config(q, DenseMlaConfig(max_splits=expected), dev)

    assert TUNING.candidate_contract_version == 6


@pytest.mark.parametrize(
    (
        "mode",
        "kv_dtype",
        "heads",
        "batch",
        "q_per_req",
        "kv_tokens",
        "num_pages",
        "window_size",
        "expected_sm121",
    ),
    [
        # Below 1 MiB per-request KV threshold stays on occupancy defaults.
        ("decode", torch.float8_e4m3fn, 128, 8, 1, 512, None, None, 1),
        ("decode", torch.float8_e4m3fn, 128, 8, 1, 1024, None, None, 1),
        ("decode", torch.float8_e4m3fn, 64, 16, 1, 1024, None, None, 1),
        ("decode", torch.bfloat16, 128, 8, 1, 512, None, None, 1),
        ("verify", torch.float8_e4m3fn, 128, 2, 4, 1024, None, None, 1),
        ("verify", torch.float8_e4m3fn, 64, 4, 4, 1024, None, None, 1),
        # Large unaligned grid (ind=256) blocked by merge-cost guard (bps * 3 = 6 MiB > 4.5 MiB).
        ("verify", torch.float8_e4m3fn, 128, 4, 4, 2048, None, None, 1),
        # Shared-prefix large unaligned grid (ind=512, 4.5 MiB pool) blocked by merge-cost guard.
        ("decode", torch.bfloat16, 128, 32, 1, 4096, 64, None, 1),
        # Unaligned verify > 16 MiB at 18 MiB (ceil(18 / 6) == 3, unchanged) and ind=512 (unchanged).
        ("verify", torch.float8_e4m3fn, 32, 8, 4, 4096, None, None, 3),
        ("verify", torch.float8_e4m3fn, 128, 8, 4, 4096, None, None, 2),
        # Unaligned decode > 16 MiB keeps 12 MiB/split default unchanged.
        ("decode", torch.float8_e4m3fn, 128, 8, 1, 4096, None, None, 3),
        ("decode", torch.float8_e4m3fn, 128, 8, 1, 8192, None, None, 3),
        ("decode", torch.bfloat16, 64, 16, 1, 2048, None, None, 3),
        # Wave-aligned grids and B=1 decode remain unchanged.
        ("decode", torch.float8_e4m3fn, 128, 3, 1, 2048, None, None, 1),
        ("decode", torch.float8_e4m3fn, 128, 6, 1, 2048, None, None, 1),
        ("decode", torch.bfloat16, 128, 1, 1, 32768, None, None, 3),
        ("verify", torch.float8_e4m3fn, 128, 1, 4, 16384, None, None, 3),
        # Sliding window clamps per-request KV below 1 MiB.
        ("verify", torch.float8_e4m3fn, 128, 2, 4, 8192, None, 512, 1),
        # Extend remains untouched.
        ("extend", torch.float8_e4m3fn, 128, 8, 64, 2048, None, None, 1),
        ("extend", torch.float8_e4m3fn, 128, 8, 64, 8192, None, None, 4),
    ],
)
def test_sm121_boundaries_and_unchanged_controls(
    mode: str,
    kv_dtype: torch.dtype,
    heads: int,
    batch: int,
    q_per_req: int,
    kv_tokens: int,
    num_pages: int | None,
    window_size: int | None,
    expected_sm121: int,
) -> None:
    q = dense_mla.plan(
        _caps(
            mode=mode,
            kv_dtype=kv_dtype,
            heads=heads,
            batch=batch,
            q_per_req=q_per_req,
            kv_tokens=kv_tokens,
            num_pages=num_pages,
            window_size=window_size,
        )
    ).query
    cfg = TUNING.default_config(q, _SM121)
    assert cfg == DenseMlaConfig(max_splits=expected_sm121)
    TUNING.validate_config(q, cfg, _SM121)


def test_sm121_defensive_sm_count_and_budget_clamping() -> None:
    q = dense_mla.plan(
        _caps(
            mode="verify",
            kv_dtype=torch.bfloat16,
            heads=128,
            batch=2,
            q_per_req=4,
            kv_tokens=4096,
        )
    ).query
    assert TUNING.default_config(q, _SM121) == DenseMlaConfig(max_splits=6)

    for bad_device in (
        SimpleNamespace(compute_capability=(12, 1), sm_count=0),
        SimpleNamespace(compute_capability=(12, 1), sm_count=-4),
        SimpleNamespace(compute_capability=(12, 1), sm_count=True),
        SimpleNamespace(compute_capability=(12, 1), sm_count=None),
    ):
        # _default_config passes sm_count directly to choose_num_splits; verify
        # _sm121_l2_min_splits defensively returns 1 on invalid sm_count.
        from b12x.attention.dense_mla._tuning import _sm121_l2_min_splits

        assert _sm121_l2_min_splits(q, max_attended_tokens=4096, device=bad_device) == 1

    q_cap = dense_mla.plan(
        _caps(
            mode="verify",
            kv_dtype=torch.bfloat16,
            heads=128,
            batch=2,
            q_per_req=4,
            kv_tokens=4096,
            budget=dense_mla.Budget(max_splits=2),
        )
    ).query
    assert TUNING.default_config(q_cap, _SM121) == DenseMlaConfig(max_splits=2)

    q_zero = dense_mla.plan(
        _caps(
            mode="verify",
            kv_dtype=torch.bfloat16,
            heads=128,
            batch=2,
            q_per_req=4,
            kv_tokens=4096,
            budget=dense_mla.Budget(max_partial_rows=0),
        )
    ).query
    assert TUNING.default_config(q_zero, _SM121) == DenseMlaConfig(max_splits=1)


def test_sm121_cpu_fuzz_sweep_contract_and_non_sm121_invariance() -> None:
    for mode, q_vals in (
        ("decode", (1,)),
        ("verify", (2, 4, 8, 16)),
        ("extend", (32, 64)),
    ):
        for kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
            for heads in (32, 64, 128):
                for batch in (1, 2, 3, 4, 5, 8):
                    for q_per_req in q_vals:
                        if mode == "verify" and q_per_req == 16 and batch > 1:
                            continue
                        if mode == "extend" and batch not in (1, 4):
                            continue
                        for kv_tokens in (512, 1024, 2048, 4096, 16384):
                            for window_size in (None, 1024):
                                if window_size is not None and kv_tokens != 4096:
                                    continue
                                q = dense_mla.plan(
                                    _caps(
                                        mode=mode,
                                        kv_dtype=kv_dtype,
                                        heads=heads,
                                        batch=batch,
                                        q_per_req=q_per_req,
                                        kv_tokens=kv_tokens,
                                        window_size=window_size,
                                    )
                                ).query
                                cfg_121 = TUNING.default_config(q, _SM121)
                                TUNING.validate_config(q, cfg_121, _SM121)

                                off_cands = {
                                    c
                                    for _, c in TUNING.eligible_plan(
                                        replace(
                                            q, autotune_effort=AutotuneEffort.OFF.value
                                        ),
                                        _SM121,
                                    ).candidates
                                }
                                assert off_cands == {cfg_121}

                                def_cands = {
                                    c
                                    for _, c in TUNING.eligible_plan(
                                        replace(
                                            q,
                                            autotune_effort=AutotuneEffort.DEFAULT.value,
                                        ),
                                        _SM121,
                                    ).candidates
                                }
                                assert cfg_121 in def_cands

                                audit_cands = {
                                    c
                                    for _, c in TUNING.eligible_plan(
                                        replace(
                                            q,
                                            autotune_effort=AutotuneEffort.AUDIT.value,
                                        ),
                                        _SM121,
                                    ).candidates
                                }
                                assert cfg_121 in audit_cands
                                assert def_cands <= audit_cands

                                # Non-SM121 devices stay strictly on choose_num_splits.
                                max_att = kv_tokens
                                if window_size is not None:
                                    max_att = min(kv_tokens, window_size + 63)
                                q_tile = (
                                    1
                                    if (
                                        mode == "decode"
                                        or batch != 1
                                        or window_size is not None
                                    )
                                    else (
                                        4
                                        if (
                                            kv_dtype == torch.float8_e4m3fn
                                            and q_per_req >= 3
                                        )
                                        else 2
                                    )
                                )
                                for other in (_SM120, _SM103, _SM89, None):
                                    exp = choose_num_splits(
                                        max_cache_tokens=max_att,
                                        max_total_q=batch * q_per_req,
                                        num_q_heads=heads,
                                        query_tile=q_tile,
                                        sm_count=1 if other is None else other.sm_count,
                                        budget=None,
                                    )
                                    assert TUNING.default_config(
                                        q, other
                                    ) == DenseMlaConfig(max_splits=exp)


@torch.inference_mode()
@pytest.mark.parametrize(
    (
        "mode",
        "kv_dtype",
        "heads",
        "batch",
        "q_per_req",
        "kv_tokens",
        "expected_splits",
        "legacy_splits",
    ),
    [
        ("verify", torch.float8_e4m3fn, 128, 2, 4, 4096, 6, 1),
        ("verify", torch.bfloat16, 128, 2, 4, 4096, 6, 1),
        ("verify", torch.float8_e4m3fn, 128, 4, 2, 4096, 6, 1),
        ("verify", torch.bfloat16, 128, 1, 8, 4096, 6, 2),
        ("verify", torch.float8_e4m3fn, 128, 1, 8, 16384, 3, 12),
        ("verify", torch.float8_e4m3fn, 128, 1, 16, 4096, 3, 2),
        ("verify", torch.float8_e4m3fn, 64, 4, 4, 16384, 6, 3),
        ("decode", torch.float8_e4m3fn, 128, 8, 1, 2048, 3, 1),
        ("decode", torch.float8_e4m3fn, 64, 5, 1, 2048, 6, 1),
        ("decode", torch.bfloat16, 128, 4, 1, 1024, 3, 2),
    ],
)
def test_sm121_live_plan_parity_and_frozen_graph_replay(
    mode: str,
    kv_dtype: torch.dtype,
    heads: int,
    batch: int,
    q_per_req: int,
    kv_tokens: int,
    expected_splits: int,
    legacy_splits: int,
) -> None:
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path verification requires an SM121 GPU")

    total_q = batch * q_per_req
    page_size = 64
    pages_per_req = kv_tokens // page_size
    num_pages = batch * pages_per_req
    caps = _caps(
        mode=mode,
        kv_dtype=kv_dtype,
        heads=heads,
        batch=batch,
        q_per_req=q_per_req,
        kv_tokens=kv_tokens,
        device=device,
        use_cuda_graph=True,
    )
    default_plan = dense_mla.plan(caps)
    legacy_plan = dense_mla.plan(
        caps, override=DenseMlaConfig(max_splits=legacy_splits)
    )

    torch.manual_seed(121 + heads + batch + q_per_req)
    q = (torch.randn(total_q, heads, 576, device=device) * 0.1).to(kv_dtype)
    kv = (torch.randn(num_pages, page_size, 576, device=device) * 0.1).to(kv_dtype)
    pages = (
        torch.arange(num_pages, device=device, dtype=torch.int32)
        .view(batch, pages_per_req)
        .contiguous()
    )
    lengths = torch.full((batch,), kv_tokens, device=device, dtype=torch.int32)
    starts = torch.arange(0, total_q + 1, q_per_req, device=device, dtype=torch.int32)
    extra: dict[str, torch.Tensor] = {}
    if kv_dtype == torch.float8_e4m3fn:
        unit = torch.ones(1, device=device, dtype=torch.float32)
        extra["kv_scale"] = unit
        extra["q_scale"] = unit

    out_default = torch.full(
        (total_q, heads, 512), float("nan"), dtype=torch.bfloat16, device=device
    )
    lse_default = torch.full(
        (total_q, heads), float("nan"), dtype=torch.float32, device=device
    )
    out_legacy = torch.full_like(out_default, float("nan"))
    lse_legacy = torch.full_like(lse_default, float("nan"))
    scratches: dict[str, torch.Tensor] = {}

    def _make_prep(tag: str, out_t: torch.Tensor, lse_t: torch.Tensor):
        def _prep(state):
            (spec,) = state.scratch_specs()
            sc = torch.full((spec.nbytes,), 0xA5, dtype=torch.uint8, device=device)
            scratches[tag] = sc
            b = state.bind(
                q=q,
                kv_cache=kv,
                output=out_t,
                lse_output=lse_t,
                page_table=pages,
                cache_seqlens=lengths,
                cu_seqlens_q=starts,
                sm_scale=192**-0.5,
                scratch=sc,
                **extra,
            )
            state.prime(b)
            return PreparedCall(run=lambda: state.run(b), output=out_t, owners=(sc, b))

        return _prep

    with PreparationSession(
        device=device, autotune=False, compile_workers=4
    ) as session:
        session.prepare(
            (
                default_plan.request(
                    name="default",
                    prepare_call=_make_prep("default", out_default, lse_default),
                ),
                legacy_plan.request(
                    name="legacy",
                    prepare_call=_make_prep("legacy", out_legacy, lse_legacy),
                ),
            )
        )
        session.freeze()

        assert default_plan.selection.config == DenseMlaConfig(
            max_splits=expected_splits
        )
        assert legacy_plan.selection.config == DenseMlaConfig(max_splits=legacy_splits)

        default_binding = dense_mla.bind(
            default_plan,
            q=q,
            kv_cache=kv,
            output=out_default,
            lse_output=lse_default,
            page_table=pages,
            cache_seqlens=lengths,
            cu_seqlens_q=starts,
            sm_scale=192**-0.5,
            scratch=scratches["default"],
            **extra,
        )
        legacy_binding = dense_mla.bind(
            legacy_plan,
            q=q,
            kv_cache=kv,
            output=out_legacy,
            lse_output=lse_legacy,
            page_table=pages,
            cache_seqlens=lengths,
            cu_seqlens_q=starts,
            sm_scale=192**-0.5,
            scratch=scratches["legacy"],
            **extra,
        )

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                actual, lse = dense_mla.run(binding=default_binding)

            # First replay on NaN-initialized output and 0xA5-poisoned scratch.
            scratches["default"].fill_(0xA5)
            out_default.fill_(float("nan"))
            lse_default.fill_(float("nan"))
            allocated = torch.cuda.memory_allocated(device)
            graph.replay()
            scratches["legacy"].fill_(0xA5)
            out_legacy.fill_(float("nan"))
            lse_legacy.fill_(float("nan"))
            legacy_actual, legacy_lse = dense_mla.run(binding=legacy_binding)
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated

            ref_out, ref_lse = dense_mla.reference(
                q, kv, pages, lengths, starts, sm_scale=192**-0.5, **extra
            )
            assert torch.isfinite(actual).all()
            assert torch.isfinite(lse).all()
            torch.testing.assert_close(
                actual.float(), ref_out.float(), rtol=2e-2, atol=1e-2
            )
            torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(
                actual.float(), legacy_actual.float(), rtol=2e-2, atol=1e-2
            )
            torch.testing.assert_close(lse, legacy_lse, rtol=1e-3, atol=1e-3)

            # Live input mutation under frozen CUDAGraph replay.
            q.copy_((-q.float()).to(kv_dtype))
            scratches["default"].fill_(0xA5)
            out_default.fill_(float("nan"))
            lse_default.fill_(float("nan"))
            allocated_mut = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated_mut

            ref_neg, ref_lse_neg = dense_mla.reference(
                q, kv, pages, lengths, starts, sm_scale=192**-0.5, **extra
            )
            assert torch.isfinite(actual).all()
            assert torch.isfinite(lse).all()
            torch.testing.assert_close(
                actual.float(), ref_neg.float(), rtol=2e-2, atol=1e-2
            )
            torch.testing.assert_close(lse, ref_lse_neg, rtol=1e-3, atol=1e-3)
        finally:
            graph.reset()
