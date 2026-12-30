"""CPU CompileJob dedup and SM12x CUDA parity tests for relative_decode, relative_prefill, fused_router_topk, and bf12_csr_gemv."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import relative_decode, relative_prefill
from b12x.attention.relative_decode import _preparation as rd_prep
from b12x.attention.relative_decode._tuning import (
    RelativeDecodeConfig,
    RelativeDecodeQuery,
    TUNING as RD_TUNING,
)
from b12x.attention.relative_prefill import _preparation as rp_prep
from b12x.attention.relative_prefill._tuning import (
    RelativePrefillConfig,
    RelativePrefillQuery,
    TUNING as RP_TUNING,
)
from b12x.gemm import bf12_csr_gemv
from b12x.gemm.bf12_csr_gemv import _preparation as bf12_prep
from b12x.gemm.bf12_csr_gemv._tuning import (
    BF12CSRGemvConfig,
    BF12CSRGemvQuery,
    TUNING as BF12_TUNING,
)
from b12x.moe import _fused_router_topk as router_mod
from b12x.moe._fused_router_topk_tuning import (
    FusedRouterTopKConfig,
    FusedRouterTopKQuery,
    TUNING as ROUTER_TUNING,
)
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall


def _sm121_device() -> SimpleNamespace:
    return SimpleNamespace(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
    )


def _rd_caps(
    *,
    is_window: bool = False,
    commit_ring: bool = False,
    page_or_window: int = 64,
    window_left: int = -1,
    rel_extent: int = 256,
    max_batch: int = 4,
    max_q_per_req: int = 1,
    max_total_q: int = 4,
) -> relative_decode.Caps:
    return relative_decode.Caps(
        device="cuda:0",
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        is_window=is_window,
        commit_ring=commit_ring,
        page_or_window=page_or_window,
        window_left=window_left,
        rel_extent=rel_extent,
        max_batch=max_batch,
        max_q_per_req=max_q_per_req,
        max_total_q=max_total_q,
    )


def _rp_caps(
    *,
    page_size: int = 64,
    rel_extent: int = 256,
    window_left: int = -1,
    max_batch: int = 4,
    max_total_q: int = 256,
) -> relative_prefill.Caps:
    return relative_prefill.Caps(
        device="cuda:0",
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        page_size=page_size,
        rel_extent=rel_extent,
        max_batch=max_batch,
        max_total_q=max_total_q,
        window_left=window_left,
    )


def test_relative_decode_compile_jobs_dedup_across_capacities_and_sm_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = _sm121_device()
    active_sm_count = [48]
    monkeypatch.setattr(rd_prep, "get_active_sm_count", lambda _dev: active_sm_count[0])

    # 1. Paged full-attention split-KV: distinct (max_batch, max_total_q, sm_count, max_splits, min_tiles_per_split) collapse to 1 CompileJob.
    split_jobs = []
    for b, t, sms, ms, mt in (
        (1, 1, 48, 2, 2),
        (4, 4, 48, 8, 4),
        (16, 16, 170, 16, 1),
        (64, 64, 188, 32, 8),
    ):
        active_sm_count[0] = sms
        split_jobs.append(
            relative_decode.plan(_rd_caps(max_batch=b, max_total_q=t))._compile_jobs(
                RelativeDecodeConfig(
                    split_kv=True,
                    max_splits=ms,
                    stage_rows=16,
                    num_stages=4,
                    num_consumer_warps=2,
                    min_tiles_per_split=mt,
                ),
                dev,
            )
        )
    assert len(set(split_jobs)) == 1
    q_payload, c_payload, _ = split_jobs[0][0].args
    assert q_payload["max_batch"] == 1
    assert q_payload["max_total_q"] == 1
    assert q_payload["sm_count"] == 1
    assert c_payload["max_splits"] == 2
    assert c_payload["min_tiles_per_split"] == 2
    q_canon = RelativeDecodeQuery(**dict(q_payload))
    c_canon = RelativeDecodeConfig.from_config(c_payload)
    RD_TUNING.validate_query(q_canon, None)
    RD_TUNING.validate_config(q_canon, c_canon, None)

    # 2. Windowed ring-commit non-split also deduplicates across capacities and SM counts.
    win_cfg = RelativeDecodeConfig(
        split_kv=False,
        max_splits=1,
        stage_rows=16,
        num_stages=4,
        num_consumer_warps=2,
        min_tiles_per_split=2,
    )
    win_jobs = []
    for b, sms in ((1, 48), (8, 128), (32, 170)):
        active_sm_count[0] = sms
        win_jobs.append(
            relative_decode.plan(
                _rd_caps(
                    is_window=True,
                    commit_ring=True,
                    page_or_window=512,
                    window_left=256,
                    max_batch=b,
                    max_q_per_req=2,
                    max_total_q=2 * b,
                )
            )._compile_jobs(win_cfg, dev)
        )
    assert len(set(win_jobs)) == 1
    wq = RelativeDecodeQuery(**dict(win_jobs[0][0].args[0]))
    wc = RelativeDecodeConfig.from_config(win_jobs[0][0].args[1])
    RD_TUNING.validate_query(wq, None)
    RD_TUNING.validate_config(wq, wc, None)

    # 3. Genuine compile-specializing coordinates stay distinct.
    active_sm_count[0] = 48
    base_job = split_jobs[0]
    assert (
        relative_decode.plan(_rd_caps(max_q_per_req=2, max_total_q=8))._compile_jobs(
            RelativeDecodeConfig(
                split_kv=True,
                max_splits=4,
                stage_rows=16,
                num_stages=4,
                num_consumer_warps=2,
                min_tiles_per_split=2,
            ),
            dev,
        )
        != base_job
    )
    assert (
        relative_decode.plan(_rd_caps(rel_extent=512))._compile_jobs(
            RelativeDecodeConfig(
                split_kv=True,
                max_splits=4,
                stage_rows=16,
                num_stages=4,
                num_consumer_warps=2,
                min_tiles_per_split=2,
            ),
            dev,
        )
        != base_job
    )
    assert relative_decode.plan(_rd_caps())._compile_jobs(win_cfg, dev) != base_job

    # 4. Materialize passes canonical query/config while preserving exact query on state.
    seen: list[tuple[dict[str, object], dict[str, object]]] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(
        rd_prep,
        "compile_relative_decode",
        lambda qp, cp, ordinal: seen.append((dict(qp), dict(cp)))
        or {"forward": object()},
    )
    monkeypatch.setattr(rd_prep, "load_programs", lambda _p: None)
    monkeypatch.setattr(rd_prep, "attach_programs", lambda state, *_deps: state)
    monkeypatch.setattr(rd_prep, "make_dummy_part", lambda *a: None)
    monkeypatch.setattr(
        rd_prep,
        "allocate_constant",
        lambda *a, **kw: SimpleNamespace(zero_=lambda: None),
    )
    active_sm_count[0] = 170
    p = relative_decode.plan(_rd_caps(max_batch=12, max_total_q=24))
    st = p._materialize(SimpleNamespace(config=win_cfg), dev)
    assert len(seen) == 1
    assert seen[0][0]["max_batch"] == 1
    assert seen[0][0]["max_total_q"] == 1
    assert seen[0][0]["sm_count"] == 1
    assert st.query.max_batch == 12
    assert st.query.max_total_q == 24
    assert st.query.sm_count == 170


def test_relative_prefill_compile_jobs_dedup_across_capacities_and_sm_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = _sm121_device()
    active_sm_count = [48]
    monkeypatch.setattr(rp_prep, "get_active_sm_count", lambda _dev: active_sm_count[0])

    # 1. Paged split-KV collapses across (max_batch, max_total_q, sm_count, max_splits, min_stages_per_split).
    split_jobs = []
    for b, t, sms, ms, msp in (
        (1, 64, 48, 2, 4),
        (4, 512, 48, 4, 16),
        (16, 4096, 170, 8, 8),
    ):
        active_sm_count[0] = sms
        split_jobs.append(
            relative_prefill.plan(_rp_caps(max_batch=b, max_total_q=t))._compile_jobs(
                RelativePrefillConfig(
                    q_tile_tokens=64,
                    grouped=False,
                    stage_rows=64,
                    bn_sub=64,
                    num_stages=3,
                    split_kv=True,
                    max_splits=ms,
                    min_stages_per_split=msp,
                    q_in_smem=False,
                ),
                dev,
            )
        )
    assert len(set(split_jobs)) == 1
    q_payload, c_payload, _ = split_jobs[0][0].args
    assert q_payload["max_batch"] == 1
    assert q_payload["max_total_q"] == 1
    assert q_payload["sm_count"] == 1
    assert c_payload["max_splits"] == 2
    assert c_payload["min_stages_per_split"] == 4
    q_canon = RelativePrefillQuery(**dict(q_payload))
    c_canon = RelativePrefillConfig.from_config(c_payload)
    RP_TUNING.validate_query(q_canon, None)
    RP_TUNING.validate_config(q_canon, c_canon, None)

    # 2. Staged-window non-split also collapses across (max_batch, max_total_q, sm_count).
    win_cfg = RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=False,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=False,
        max_splits=1,
        min_stages_per_split=16,
        q_in_smem=False,
    )
    win_jobs = []
    for b, t, sms in ((1, 64, 48), (4, 1024, 128), (16, 4096, 170)):
        active_sm_count[0] = sms
        win_jobs.append(
            relative_prefill.plan(
                _rp_caps(window_left=256, max_batch=b, max_total_q=t)
            )._compile_jobs(win_cfg, dev)
        )
    assert len(set(win_jobs)) == 1
    wq = RelativePrefillQuery(**dict(win_jobs[0][0].args[0]))
    wc = RelativePrefillConfig.from_config(win_jobs[0][0].args[1])
    RP_TUNING.validate_query(wq, None)
    RP_TUNING.validate_config(wq, wc, None)

    # 3. Genuine compile-specializing coordinates stay distinct.
    active_sm_count[0] = 48
    assert win_jobs[0] != split_jobs[0]
    assert relative_prefill.plan(_rp_caps(rel_extent=512))._compile_jobs(
        win_cfg, dev
    ) != relative_prefill.plan(_rp_caps(rel_extent=256))._compile_jobs(win_cfg, dev)
    assert relative_prefill.plan(_rp_caps())._compile_jobs(
        RelativePrefillConfig(
            q_tile_tokens=32,
            grouped=False,
            stage_rows=64,
            bn_sub=64,
            num_stages=3,
            split_kv=False,
            max_splits=1,
            min_stages_per_split=4,
            q_in_smem=False,
        ),
        dev,
    ) != relative_prefill.plan(_rp_caps())._compile_jobs(win_cfg, dev)

    # 4. Materialize passes canonical query/config while retaining full query on state.
    seen: list[tuple[dict[str, object], dict[str, object]]] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(
        rp_prep,
        "compile_relative_prefill",
        lambda qp, cp, ordinal: seen.append((dict(qp), dict(cp)))
        or {"forward": object()},
    )
    monkeypatch.setattr(rp_prep, "load_programs", lambda _p: None)
    monkeypatch.setattr(rp_prep, "attach_programs", lambda state, *_deps: state)
    monkeypatch.setattr(rp_prep, "make_dummy_part", lambda *a: None)
    active_sm_count[0] = 170
    p = relative_prefill.plan(_rp_caps(max_batch=8, max_total_q=2048))
    st = p._materialize(SimpleNamespace(config=win_cfg), dev)
    assert len(seen) == 1
    assert seen[0][0]["max_batch"] == 1
    assert seen[0][0]["max_total_q"] == 1
    assert seen[0][0]["sm_count"] == 1
    assert st.query.max_batch == 8
    assert st.query.max_total_q == 2048
    assert st.query.sm_count == 170


def test_fused_router_topk_compile_jobs_dedup_by_tile_bucket_and_preserves_dsmem() -> (
    None
):
    dev = _sm121_device()
    cfg_nodsmem = FusedRouterTopKConfig(split_k=1, use_dsmem=False, warps=4)
    cfg_dsmem = FusedRouterTopKConfig(split_k=2, use_dsmem=True, warps=4)

    # 1. Non-DSMEM buckets max_rows into 8-row tile ceilings: 1..8 -> 8, 9..16 -> 16.
    bucket1 = [
        router_mod.plan_fused_router_topk(
            FusedRouterTopKQuery(hidden=1024, experts=64, top_k=8, max_rows=r)
        )._compile_jobs(cfg_nodsmem, dev)
        for r in (1, 2, 4, 7, 8)
    ]
    bucket2 = [
        router_mod.plan_fused_router_topk(
            FusedRouterTopKQuery(hidden=1024, experts=64, top_k=8, max_rows=r)
        )._compile_jobs(cfg_nodsmem, dev)
        for r in (9, 12, 16)
    ]
    assert len(set(bucket1)) == 1
    assert bucket1[0][0].args[0]["max_rows"] == 8
    assert len(set(bucket2)) == 1
    assert bucket2[0][0].args[0]["max_rows"] == 16
    assert bucket1[0] != bucket2[0]

    for b_job in (bucket1[0], bucket2[0]):
        q_c = FusedRouterTopKQuery(**dict(b_job[0].args[0]))
        c_c = FusedRouterTopKConfig.from_config(b_job[0].args[1])
        ROUTER_TUNING.validate_query(q_c, None)
        ROUTER_TUNING.validate_config(q_c, c_c, None)

    # 2. DSMEM preserves exact max_rows because reduced[max_rows * 16] and multi_cta_final depend on it.
    dsmem_4 = router_mod.plan_fused_router_topk(
        FusedRouterTopKQuery(hidden=1024, experts=64, top_k=8, max_rows=4)
    )._compile_jobs(cfg_dsmem, dev)
    dsmem_8 = router_mod.plan_fused_router_topk(
        FusedRouterTopKQuery(hidden=1024, experts=64, top_k=8, max_rows=8)
    )._compile_jobs(cfg_dsmem, dev)
    assert dsmem_4[0].args[0]["max_rows"] == 4
    assert dsmem_8[0].args[0]["max_rows"] == 8
    assert dsmem_4 != dsmem_8

    # 3. Runtime capacity check on PreparedFusedRouterTopK still rejects rows > query.max_rows.
    state = router_mod.PreparedFusedRouterTopK(
        query=FusedRouterTopKQuery(hidden=1024, experts=64, top_k=8, max_rows=4),
        config=cfg_nodsmem,
        device=torch.device("cuda", 0),
        runner=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not run")),
    )
    with pytest.raises(ValueError, match="prepared for max_rows=4, got 6"):
        state.run(
            torch.zeros((6, 1024), dtype=torch.bfloat16),
            torch.zeros((64, 1024), dtype=torch.bfloat16),
            torch.zeros((0,), dtype=torch.float32),
            torch.zeros((5,), dtype=torch.int32),
            torch.zeros((6, 8), dtype=torch.float32),
            torch.zeros((6, 8), dtype=torch.int32),
            torch.zeros((6, 8), dtype=torch.float32),
        )


def test_bf12_csr_gemv_compile_jobs_dedup_by_tile_bucket_and_effective_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = _sm121_device()

    # 1. max_rows 1..8 and redundant smem_m_tiles (1, 2, 4) collapse to 1 CompileJob (max_rows=8, smem_m_tiles=1).
    small_jobs = [
        bf12_csr_gemv.plan(
            BF12CSRGemvQuery(max_rows=r, in_features=1024, out_features=256)
        )._compile_jobs(
            BF12CSRGemvConfig(warps_per_n=4, n_groups=2, smem_m_tiles=smt), dev
        )
        for r, smt in ((1, 1), (2, 2), (4, 4), (7, 1), (8, 4))
    ]
    assert len(set(small_jobs)) == 1
    q_p, c_p, _ = small_jobs[0][0].args
    assert q_p["max_rows"] == 8
    assert c_p["smem_m_tiles"] == 1
    BF12_TUNING.validate_query(BF12CSRGemvQuery(**dict(q_p)), None)
    BF12_TUNING.validate_config(
        BF12CSRGemvQuery(**dict(q_p)), BF12CSRGemvConfig.from_config(c_p), None
    )

    # 2. Next 8-row tile bucket (9..16) maps to max_rows=16 and stays distinct.
    mid_jobs = [
        bf12_csr_gemv.plan(
            BF12CSRGemvQuery(max_rows=r, in_features=1024, out_features=256)
        )._compile_jobs(
            BF12CSRGemvConfig(warps_per_n=4, n_groups=2, smem_m_tiles=2), dev
        )
        for r in (9, 12, 16)
    ]
    assert len(set(mid_jobs)) == 1
    assert mid_jobs[0][0].args[0]["max_rows"] == 16
    assert mid_jobs[0][0].args[1]["smem_m_tiles"] == 2
    assert mid_jobs[0] != small_jobs[0]

    # 3. Rows >= MAX_SINGLE_LAUNCH_M (128) all collapse to max_rows=128 (distinct from 64).
    job_64 = bf12_csr_gemv.plan(
        BF12CSRGemvQuery(max_rows=64, in_features=1024, out_features=256)
    )._compile_jobs(BF12CSRGemvConfig(warps_per_n=4, n_groups=2, smem_m_tiles=4), dev)
    large_jobs = [
        bf12_csr_gemv.plan(
            BF12CSRGemvQuery(max_rows=r, in_features=1024, out_features=256)
        )._compile_jobs(
            BF12CSRGemvConfig(warps_per_n=4, n_groups=2, smem_m_tiles=4), dev
        )
        for r in (128, 256, 512, 1024)
    ]
    assert len(set(large_jobs)) == 1
    assert large_jobs[0][0].args[0]["max_rows"] == 128
    assert job_64[0].args[0]["max_rows"] == 64
    assert job_64 != large_jobs[0]

    # 4. Legal dtype / exp_lut variants remain distinct and valid.
    fp32_job = bf12_csr_gemv.plan(
        BF12CSRGemvQuery(
            max_rows=4,
            in_features=1024,
            out_features=256,
            output_dtype="float32",
            exp_lut=tuple(range(120, 135)) + (0,),
        )
    )._compile_jobs(BF12CSRGemvConfig(warps_per_n=4, n_groups=2, smem_m_tiles=2), dev)
    assert fp32_job != small_jobs[0]
    BF12_TUNING.validate_query(BF12CSRGemvQuery(**dict(fp32_job[0].args[0])), None)
    BF12_TUNING.validate_config(
        BF12CSRGemvQuery(**dict(fp32_job[0].args[0])),
        BF12CSRGemvConfig.from_config(fp32_job[0].args[1]),
        None,
    )

    # 5. Materialize forwards canonical payloads while retaining full query.max_rows on state.
    seen: list[tuple[dict[str, object], dict[str, object]]] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(
        bf12_prep,
        "compile_gemv",
        lambda qp, cp, ordinal: seen.append((dict(qp), dict(cp))) or {"gemv": object()},
    )
    monkeypatch.setattr(bf12_prep, "load_programs", lambda _p: None)
    monkeypatch.setattr(bf12_prep, "attach_programs", lambda state, *_deps: state)
    p = bf12_csr_gemv.plan(
        BF12CSRGemvQuery(max_rows=5, in_features=1024, out_features=256)
    )
    st = p._materialize(
        SimpleNamespace(
            config=BF12CSRGemvConfig(warps_per_n=4, n_groups=2, smem_m_tiles=4)
        ),
        dev,
    )
    assert len(seen) == 1
    assert seen[0][0]["max_rows"] == 8
    assert seen[0][1]["smem_m_tiles"] == 1
    assert st.query.max_rows == 5


@pytest.mark.parametrize(("split_k", "warps"), [(1, 4), (2, 2)])
@torch.inference_mode()
def test_fused_router_topk_shared_runner_cuda_parity(
    tmp_path, split_k: int, warps: int
) -> None:
    from b12x._lib.compiler import clear_compile_cache
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    torch.manual_seed(2301 + split_k)

    clear_compile_cache()
    router_mod._compile_prepared_fused_router_topk.cache_clear()
    router_mod.compile_fused_router_topk.cache_clear()
    try:
        cfg = FusedRouterTopKConfig(split_k=split_k, use_dsmem=False, warps=warps)
        row_buckets = (2, 8)
        plans = [
            router_mod.plan_fused_router_topk(
                FusedRouterTopKQuery(
                    hidden=512,
                    experts=64,
                    top_k=8,
                    max_rows=r,
                    has_correction_bias=True,
                ),
                override=cfg,
            )
            for r in row_buckets
        ]
        states: list[object] = []
        session = PreparationSession(
            autotune=False,
            prime=False,
            cache_dir=str(tmp_path),
            compile_workers=1,
        )
        result = session.prepare(
            tuple(
                p.request(
                    name=f"router_dedup_{split_k}_{r}",
                    prepare_call=lambda st: (
                        states.append(st)
                        or PreparedCall(run=lambda: None, produce=lambda: None)
                    ),
                )
                for p, r in zip(plans, row_buckets)
            )
        )
        try:
            session.freeze()
            assert states[0].runner is states[1].runner

            weight = (
                torch.randn((64, 512), device=device, dtype=torch.float32) * 0.05
            ).to(torch.bfloat16)
            bias = torch.randn((64,), device=device, dtype=torch.float32) * 0.1

            for st, r in zip(states, row_buckets):
                x = (
                    torch.randn((r, 512), device=device, dtype=torch.float32) * 0.25
                ).to(torch.bfloat16)
                partials = torch.empty(
                    st.partials_shape, device=device, dtype=torch.float32
                )
                counter = torch.zeros(
                    st.counter_shape, device=device, dtype=torch.int32
                )
                router_logits = torch.full(
                    (r, 64), float("nan"), device=device, dtype=torch.float32
                )
                topk_logits = torch.full(
                    (r, 8), float("nan"), device=device, dtype=torch.float32
                )
                topk_ids = torch.full((r, 8), -1, device=device, dtype=torch.int32)
                topk_weights = torch.full(
                    (r, 8), float("nan"), device=device, dtype=torch.float32
                )
                st.run(
                    x,
                    weight,
                    partials,
                    counter,
                    topk_logits,
                    topk_ids,
                    topk_weights,
                    router_logits=router_logits,
                    correction_bias=bias,
                )
                torch.cuda.synchronize(device)
                ref_logits = x.float() @ weight.float().T
                torch.testing.assert_close(
                    router_logits, ref_logits, atol=2e-2, rtol=2e-2
                )
                ref_scores = torch.sigmoid(ref_logits)
                ref_top_idx = torch.topk(ref_scores + bias, 8, dim=-1).indices
                ref_vals = ref_scores.gather(-1, ref_top_idx)
                ref_w = ref_vals / ref_vals.sum(dim=-1, keepdim=True)
                torch.testing.assert_close(
                    torch.sort(topk_weights, dim=-1).values,
                    torch.sort(ref_w, dim=-1).values,
                    atol=2e-2,
                    rtol=2e-2,
                )

            # Plan for max_rows=2 must still reject rows=4 despite sharing the max_rows=8 runner.
            with pytest.raises(ValueError, match="prepared for max_rows=2, got 4"):
                states[0].run(
                    torch.zeros((4, 512), device=device, dtype=torch.bfloat16),
                    weight,
                    torch.empty(
                        states[0].partials_shape, device=device, dtype=torch.float32
                    ),
                    torch.zeros(
                        states[0].counter_shape, device=device, dtype=torch.int32
                    ),
                    torch.empty((4, 8), device=device, dtype=torch.float32),
                    torch.empty((4, 8), device=device, dtype=torch.int32),
                    torch.empty((4, 8), device=device, dtype=torch.float32),
                    router_logits=torch.empty(
                        (4, 64), device=device, dtype=torch.float32
                    ),
                    correction_bias=bias,
                )
        finally:
            result.close()
            session.close()
    finally:
        router_mod._compile_prepared_fused_router_topk.cache_clear()
        router_mod.compile_fused_router_topk.cache_clear()
        clear_compile_cache()


@torch.inference_mode()
def test_bf12_csr_gemv_shared_launcher_cuda_parity(tmp_path) -> None:
    from b12x._lib.compiler import clear_compile_cache
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    torch.manual_seed(2302)

    clear_compile_cache()
    bf12_prep.compile_gemv.cache_clear()
    bf12_csr_gemv.compile_bf12_csr_gemv.cache_clear()
    try:
        n, k = 256, 1024
        weight_bf16 = (
            torch.randn((n, k), device=device, dtype=torch.float32) * 0.05
        ).to(torch.bfloat16)
        packed = bf12_csr_gemv.pack_bf12_csr_weight(weight_bf16)
        row_buckets = (2, 6, 8)
        cfg = BF12CSRGemvConfig(warps_per_n=4, n_groups=2, smem_m_tiles=2)
        plans = [
            bf12_csr_gemv.plan(
                BF12CSRGemvQuery(max_rows=r, in_features=k, out_features=n),
                override=cfg,
            )
            for r in row_buckets
        ]
        states: list[object] = []
        session = PreparationSession(
            autotune=False,
            prime=False,
            cache_dir=str(tmp_path),
            compile_workers=1,
        )
        result = session.prepare(
            tuple(
                p.request(
                    name=f"bf12_dedup_{r}",
                    prepare_call=lambda st: (
                        states.append(st)
                        or PreparedCall(run=lambda: None, produce=lambda: None)
                    ),
                )
                for p, r in zip(plans, row_buckets)
            )
        )
        try:
            session.freeze()
            assert len({st.launcher for st in states}) == 1

            for st, r in zip(states, row_buckets):
                x = (torch.randn((r, k), device=device, dtype=torch.float32) * 0.25).to(
                    torch.bfloat16
                )
                out = torch.full(
                    (r, n), float("nan"), device=device, dtype=torch.bfloat16
                )
                st.run(x, packed, out=out)
                torch.cuda.synchronize(device)
                ref = (x.float() @ weight_bf16.float().T).to(torch.bfloat16)
                torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

            # Plan for max_rows=2 still rejects rows=4 despite sharing the max_rows=8 launcher.
            with pytest.raises(
                ValueError, match="exceeds its declared preparation geometry"
            ):
                states[0].run(
                    torch.zeros((4, k), device=device, dtype=torch.bfloat16),
                    packed,
                )
        finally:
            result.close()
            session.close()
    finally:
        bf12_prep.compile_gemv.cache_clear()
        bf12_csr_gemv.compile_bf12_csr_gemv.cache_clear()
        clear_compile_cache()
