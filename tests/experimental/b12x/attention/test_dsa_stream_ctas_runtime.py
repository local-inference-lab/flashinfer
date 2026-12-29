"""CPU contract, zero-extra-compile, and CUDA parity tests for runtime fp8_stream_ctas."""

from __future__ import annotations

from dataclasses import replace

from types import SimpleNamespace

import pytest
import torch

from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer._preparation import (
    _compile_indexer_context_key,
    plan as plan_dsa,
)
from b12x.attention.dsa_indexer.scratch import (
    B12XIndexerPagedScratchCaps,
    plan_indexer_paged_scratch,
)
from b12x.attention.dsa_indexer._tuning import (
    FP8_ROUTE_AUTO,
    FP8_ROUTE_PAGED_FUSED,
    FP8_ROUTE_PAGED_TILED,
    TUNING,
    DsaIndexerConfig,
    _fp8_default_stream_ctas,
    _resolve_fp8_effective_route,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation.tuning import ParameterBinding
from tests.experimental.b12x.attention.test_dsa_indexer_fp8_search_levels import (
    SM103_148,
    SM120_188,
    SM121_40,
    SM121_44,
    SM121_48,
    _make_fp8_query,
)
from tests.experimental.b12x.conftest import require_b12x


def test_fp8_stream_ctas_knob_is_runtime_and_backward_compatible() -> None:
    knobs_by_name = {k.name: k for k in TUNING.knobs}
    assert knobs_by_name["fp8_stream_ctas"].binding is ParameterBinding.RUNTIME

    legacy = DsaIndexerConfig.from_config(
        FrozenMapping({"backend": "native", "fused_merge": "auto", "mxfp4": None})
    )
    assert legacy.fp8_stream_ctas is None

    explicit = DsaIndexerConfig(
        backend="native",
        fp8_route=FP8_ROUTE_PAGED_TILED,
        fp8_stream_ctas=3,
    )
    assert DsaIndexerConfig.from_config(FrozenMapping(explicit.to_dict())) == explicit


@pytest.mark.parametrize("device", (SM121_48, SM121_44, SM121_40, SM120_188))
@pytest.mark.parametrize("rows", (1, 8, 16, 32, 64))
@pytest.mark.parametrize("heads,topk", ((32, 2048), (64, 512), (4, 2048)))
def test_fp8_stream_ctas_effort_hierarchy(
    monkeypatch,
    device: DeviceIdentity,
    rows: int,
    heads: int,
    topk: int,
) -> None:
    monkeypatch.delenv("B12X_FUSED_INDEXER", raising=False)
    monkeypatch.delenv("B12X_INDEXER_STREAM_SCORER", raising=False)
    q_off = _make_fp8_query(
        mode="decode",
        rows=rows,
        heads=heads,
        topk=topk,
        max_pages=256,
        effort="off",
    )
    default_cfg = TUNING.default_config(q_off, device)
    assert default_cfg.fp8_stream_ctas is None
    off_cfgs = [c for _, c in TUNING.eligible_plan(q_off, device).candidates]
    assert off_cfgs == [default_cfg]

    def_cfgs = [
        c
        for _, c in TUNING.eligible_plan(
            replace(q_off, autotune_effort="default"), device
        ).candidates
    ]
    aud_cfgs = [
        c
        for _, c in TUNING.eligible_plan(
            replace(q_off, autotune_effort="audit"), device
        ).candidates
    ]
    assert default_cfg in def_cfgs
    assert set(def_cfgs) <= set(aud_cfgs)

    tiled_def = [
        c
        for c in def_cfgs
        if _resolve_fp8_effective_route(q_off, c, device) == FP8_ROUTE_PAGED_TILED
    ]
    assert len(tiled_def) >= 2
    default_sc = _fp8_default_stream_ctas(q_off, device)
    effective_rungs = {
        default_sc if c.fp8_stream_ctas is None else c.fp8_stream_ctas
        for c in tiled_def
    }
    assert default_sc in effective_rungs
    assert 1 in effective_rungs
    for c in aud_cfgs:
        TUNING.validate_config(q_off, c, device)


@pytest.mark.parametrize(
    ("query_route", "cfg_route"),
    (
        (FP8_ROUTE_PAGED_TILED, FP8_ROUTE_AUTO),
        (FP8_ROUTE_AUTO, FP8_ROUTE_PAGED_TILED),
    ),
)
def test_fp8_stream_ctas_compile_jobs_deduplicate_across_rungs(
    query_route: str, cfg_route: str
) -> None:
    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=16,
        max_page_table_width=128,
        topk=2048,
        mode="decode",
        route=query_route,
    )
    q_fp8 = torch.empty((16, 32, 128), dtype=torch.float8_e4m3fn)
    weights = torch.empty((16, 32), dtype=torch.float32)
    index_k_cache = torch.empty((128, 64 * 132), dtype=torch.uint8)
    page_table = torch.empty((16, 128), dtype=torch.int32)
    cache_lengths = torch.empty((16,), dtype=torch.int32)
    out_indices = torch.empty((16, 2048), dtype=torch.int32)
    out_scores = torch.empty((16, 2048), dtype=torch.float32)
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=index_k_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        output_indices=out_indices,
        output_scores=out_scores,
    )
    p = plan_dsa(caps, invocation=inv)
    jobs_by_rung = [
        p._compile_jobs(
            DsaIndexerConfig(
                backend="native",
                fp8_route=cfg_route,
                fp8_stream_ctas=sc,
            ),
            SM121_48,
        )
        for sc in (None, 1, 2, 3, 4, 6)
    ]
    assert all(j == jobs_by_rung[0] for j in jobs_by_rung)


def test_compile_indexer_context_key_tracks_stream_scorer_env(monkeypatch) -> None:
    query_payload = {"cache_format": "fp8"}
    monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
    monkeypatch.delenv("B12X_FUSED_INDEXER", raising=False)
    monkeypatch.delenv("B12X_INDEXER_STREAM_SCORER", raising=False)

    assert (
        _compile_indexer_context_key(query_payload, {"fp8_route": FP8_ROUTE_AUTO}, 0)
        == ()
    )
    assert (
        _compile_indexer_context_key(
            query_payload, {"fp8_route": FP8_ROUTE_PAGED_TILED}, 0
        )
        == ()
    )

    monkeypatch.setenv("B12X_INDEXER_STREAM_SCORER", "0")
    assert _compile_indexer_context_key(
        query_payload, {"fp8_route": FP8_ROUTE_AUTO}, 0
    ) == (("B12X_INDEXER_STREAM_SCORER", "0"),)
    assert _compile_indexer_context_key(
        query_payload, {"fp8_route": FP8_ROUTE_PAGED_TILED}, 0
    ) == (("B12X_INDEXER_STREAM_SCORER", "0"),)
    assert (
        _compile_indexer_context_key(
            query_payload, {"fp8_route": FP8_ROUTE_PAGED_FUSED}, 0
        )
        == ()
    )


def test_scratch_planner_stream_scorer_ctas_validation(monkeypatch) -> None:
    monkeypatch.delenv("B12X_INDEXER_STREAM_SCORER", raising=False)
    base = dict(
        device="cpu",
        num_q_heads=32,
        max_q_rows=16,
        max_page_table_width=64,
        topk=2048,
        mode="decode",
        route=FP8_ROUTE_PAGED_TILED,
        stream_scorer_ctas=3,
    )
    # Valid CPU geometry succeeds (compute_capability is None on CPU).
    plan_cpu = plan_indexer_paged_scratch(B12XIndexerPagedScratchCaps(**base))
    assert plan_cpu.layout.stream_scorer_ctas == 3

    # Unsupported geometry/config combinations are rejected at scratch-plan time.
    for overrides in (
        {"score_mode": "msa"},
        {"page_size": 128},
        {"num_q_heads": 48},
        {"num_q_heads": 96},
        {"mode": "prefill"},
        {"shared_page_table": True},
    ):
        with pytest.raises(ValueError, match="stream_scorer_ctas"):
            plan_indexer_paged_scratch(
                B12XIndexerPagedScratchCaps(**(base | overrides))
            )
    with pytest.raises(ValueError, match="request_ids"):
        plan_indexer_paged_scratch(
            B12XIndexerPagedScratchCaps(**(base | {"has_request_ids": True}))
        )

    # Disabling the streamed scorer via env rejects explicit stream_scorer_ctas.
    monkeypatch.setenv("B12X_INDEXER_STREAM_SCORER", "0")
    with pytest.raises(ValueError, match="stream_scorer_ctas"):
        plan_indexer_paged_scratch(B12XIndexerPagedScratchCaps(**base))
    monkeypatch.delenv("B12X_INDEXER_STREAM_SCORER", raising=False)

    # Non-SM12x CUDA devices (e.g., SM103) reject explicit stream_scorer_ctas.
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(major=10, minor=3, multi_processor_count=148),
    )
    monkeypatch.setattr(
        "b12x.attention.dsa_indexer.scratch.effective_cooperative_sms",
        lambda *_args, **_kwargs: 148,
    )
    with pytest.raises(ValueError, match="SM120 or SM121"):
        plan_indexer_paged_scratch(
            B12XIndexerPagedScratchCaps(**(base | {"device": "cuda:0"}))
        )


def test_fp8_stream_ctas_validation_and_arch_isolation() -> None:
    q_tiled = _make_fp8_query(
        mode="decode",
        rows=16,
        heads=32,
        topk=2048,
        max_pages=64,
        route=FP8_ROUTE_PAGED_TILED,
    )
    for bad in (0, -1, True, 1.5, 65536, 65):
        with pytest.raises(ValueError, match="fp8_stream_ctas"):
            TUNING.validate_config(
                q_tiled,
                DsaIndexerConfig(
                    backend="native",
                    fp8_route=FP8_ROUTE_PAGED_TILED,
                    fp8_stream_ctas=bad,  # type: ignore[arg-type]
                ),
                SM121_48,
            )

    # Non-SM12x rejects fp8_stream_ctas and produces singleton off/default.
    with pytest.raises(ValueError, match="SM120 or SM121"):
        TUNING.validate_config(
            q_tiled,
            DsaIndexerConfig(
                backend="native",
                fp8_route=FP8_ROUTE_PAGED_TILED,
                fp8_stream_ctas=2,
            ),
            SM103_148,
        )
    assert [c for _, c in TUNING.eligible_plan(q_tiled, SM103_148).candidates] == [
        TUNING.default_config(q_tiled, SM103_148)
    ]
    assert [c for _, c in TUNING.eligible_plan(q_tiled, None).candidates] == [
        TUNING.default_config(q_tiled, None)
    ]

    # Rejects fp8_stream_ctas when route is paged_fused.
    q_auto = _make_fp8_query(mode="decode", rows=8, heads=64, topk=512, max_pages=128)
    with pytest.raises(ValueError, match="paged_tiled"):
        TUNING.validate_config(
            q_auto,
            DsaIndexerConfig(
                backend="native",
                fp8_route=FP8_ROUTE_PAGED_FUSED,
                fp8_ctas_per_group=6,
                fp8_stream_ctas=3,
            ),
            SM121_48,
        )


@pytest.mark.parametrize("stream_ctas", (1, 2, 3, 4, 6))
def test_fp8_stream_ctas_cuda_exact_parity_across_rungs(stream_ctas: int) -> None:
    require_b12x()
    device = torch.device("cuda", 0)
    torch.manual_seed(42)
    rows, heads, page_size, max_pages, topk = 16, 32, 64, 128, 2048
    k_q = (
        torch.randn((max_pages, page_size, 128), device=device)
        .clamp(-2, 2)
        .to(torch.float8_e4m3fn)
    )
    k_s = (
        torch.rand((max_pages, page_size), device=device, dtype=torch.float32) * 0.5
        + 0.1
    )
    index_k_cache = torch.empty(
        (max_pages, page_size * 132), dtype=torch.uint8, device=device
    )
    index_k_cache[:, : page_size * 128].copy_(
        k_q.view(torch.uint8).reshape(max_pages, -1)
    )
    index_k_cache[:, page_size * 128 :].copy_(
        k_s.view(torch.uint8).reshape(max_pages, -1)
    )

    q_fp8 = (
        torch.randn((rows, heads, 128), device=device)
        .clamp(-2, 2)
        .to(torch.float8_e4m3fn)
    )
    weights = torch.randn((rows, heads), device=device, dtype=torch.float32)
    page_table = (
        torch.arange(max_pages, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    cache_lengths = torch.full(
        (rows,), max_pages * page_size, device=device, dtype=torch.int32
    )
    out_ref_i = torch.empty((rows, topk), device=device, dtype=torch.int32)
    out_ref_s = torch.empty((rows, topk), device=device, dtype=torch.float32)
    out_i = torch.empty((rows, topk), device=device, dtype=torch.int32)
    out_s = torch.empty((rows, topk), device=device, dtype=torch.float32)

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=max_pages,
        topk=topk,
        mode="decode",
        route=FP8_ROUTE_PAGED_TILED,
    )
    inputs_ref = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=index_k_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=None,
        output_indices=out_ref_i,
        output_scores=out_ref_s,
    )
    inputs_test = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=index_k_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=None,
        output_indices=out_i,
        output_scores=out_s,
    )
    plan_ref = dsa_indexer.plan(
        caps,
        invocation=dsa_indexer.invocation_from_tensors(caps, **inputs_ref),
        override=DsaIndexerConfig(
            backend="native", fp8_route=FP8_ROUTE_PAGED_TILED, fp8_stream_ctas=None
        ),
    )
    plan_test = dsa_indexer.plan(
        caps,
        invocation=dsa_indexer.invocation_from_tensors(caps, **inputs_test),
        override=DsaIndexerConfig(
            backend="native",
            fp8_route=FP8_ROUTE_PAGED_TILED,
            fp8_stream_ctas=stream_ctas,
        ),
    )
    scratch_ref = None
    scratch_test = None
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def _prep_ref(state):
            nonlocal scratch_ref
            (spec,) = state.layout.scratch_specs()
            scratch_ref = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            runtime = state.bind(
                scratch=scratch_ref,
                real_page_table=page_table,
                cache_seqlens_int32=cache_lengths,
                expected_num_q_heads=heads,
                shared_page_table=False,
            )
            return PreparedCall(
                run=lambda: state.run(
                    runtime,
                    q_fp8=q_fp8,
                    query_weights=weights,
                    index_k_cache=index_k_cache,
                    output_indices=out_ref_i,
                    output_scores=out_ref_s,
                ),
                owners=(scratch_ref, runtime),
            )

        def _prep_test(state):
            nonlocal scratch_test
            (spec,) = state.layout.scratch_specs()
            scratch_test = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            runtime = state.bind(
                scratch=scratch_test,
                real_page_table=page_table,
                cache_seqlens_int32=cache_lengths,
                expected_num_q_heads=heads,
                shared_page_table=False,
            )
            return PreparedCall(
                run=lambda: state.run(
                    runtime,
                    q_fp8=q_fp8,
                    query_weights=weights,
                    index_k_cache=index_k_cache,
                    output_indices=out_i,
                    output_scores=out_s,
                ),
                owners=(scratch_test, runtime),
            )

        session.prepare(
            (
                plan_ref.request(name="ref", prepare_call=_prep_ref),
                plan_test.request(name="test", prepare_call=_prep_test),
            )
        )
        binding_ref = dsa_indexer.bind(plan_ref, scratch=scratch_ref, **inputs_ref)
        binding_test = dsa_indexer.bind(plan_test, scratch=scratch_test, **inputs_test)
        assert binding_test.runtime.scratch.stream_scorer_ctas == stream_ctas

        out_ref_i.fill_(-1)
        out_ref_s.fill_(float("nan"))
        out_i.fill_(-1)
        out_s.fill_(float("nan"))
        dsa_indexer.run(binding_ref)
        dsa_indexer.run(binding_test)
        torch.cuda.synchronize(device)

    order_ref = torch.argsort(out_ref_i, dim=-1)
    order_test = torch.argsort(out_i, dim=-1)
    torch.testing.assert_close(
        torch.gather(out_i, -1, order_test),
        torch.gather(out_ref_i, -1, order_ref),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.gather(out_s, -1, order_test),
        torch.gather(out_ref_s, -1, order_ref),
        rtol=0,
        atol=0,
    )
