"""Compile-job deduplication and capacity-enforcement tests for capacity-canonicalized preparers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.attention.fused_rope_fp8_kv import (
    Caps as FusedRopeCaps,
    plan as plan_fused_rope,
    run as run_fused_rope,
)
from b12x.attention.fused_rope_fp8_kv._preparation import PreparedFusedRopeFp8Kv
from b12x.norm.mhc import (
    FusedMhcCombineNormMxfp8Caps,
    plan_combine_norm_mxfp8,
    run_combine_norm_mxfp8,
)
from b12x.norm.mhc._combine_norm_prep import PreparedMhcCombineNormMxfp8
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.quantization.mla_norm_mxfp8 import (
    Config as MlaNormConfig,
    Query as MlaNormQuery,
    plan as plan_mla_norm,
    run as run_mla_norm,
)
from b12x.sequence.embedding import (
    EmbeddingQuery,
    plan as plan_embedding,
    run as run_embedding,
)
from b12x.sequence.embedding._preparation import _EmbeddingState

from ..conftest import require_b12x

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def test_mla_norm_mxfp8_compile_jobs_deduplicate_across_rows() -> None:
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    jobs_pdl_off = set()
    jobs_pdl_on = set()
    plans = []
    for rows in (1, 4, 16, 64, 256, 1024):
        for prefetch in (False, True):
            q = MlaNormQuery(
                rows=rows,
                query_weight_dtype="bfloat16",
                kv_weight_dtype="bfloat16",
                affine_prefetch_ready=prefetch,
            )
            p = plan_mla_norm(q)
            plans.append((rows, p))
            jobs_pdl_off.add(
                p._compile_jobs(
                    MlaNormConfig(programmatic_serialization=False), detected
                )
            )
            if prefetch:
                jobs_pdl_on.add(
                    p._compile_jobs(
                        MlaNormConfig(programmatic_serialization=True), detected
                    )
                )

    assert len(jobs_pdl_off) == 1
    assert len(jobs_pdl_on) == 1
    assert jobs_pdl_off != jobs_pdl_on
    for rows, p in plans:
        assert p.query.rows == rows


def test_embedding_compile_jobs_deduplicate_across_capacities(monkeypatch) -> None:
    import b12x.sequence.embedding.api as embedding_api

    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    jobs = set()
    plans = []
    for max_rows, table_rows, row_stride, device_count in (
        (1, 1024, 1024, False),
        (16, 4096, 1024, False),
        (64, 32768, 2048, True),
        (256, 65536, 1024, False),
        (1024, 131072, 1024, True),
    ):
        q = EmbeddingQuery(
            max_rows=max_rows,
            table_rows=table_rows,
            width=1024,
            row_stride=row_stride,
            weight_dtype="bfloat16",
            id_dtype="int32",
            device_count=device_count,
        )
        p = plan_embedding(q, device="cuda:0")
        plans.append((q, p))
        jobs.add(p._compile_jobs(p.contract.default_config(q, SM121_48), detected))

    assert len(jobs) == 1
    for q, p in plans:
        assert p.query == q

    # Distinct dtype still creates a distinct CompileJob.
    q_i64 = EmbeddingQuery(
        max_rows=16,
        table_rows=4096,
        width=1024,
        row_stride=1024,
        weight_dtype="bfloat16",
        id_dtype="int64",
        device_count=False,
    )
    p_i64 = plan_embedding(q_i64, device="cuda:0")
    assert (
        p_i64._compile_jobs(p_i64.contract.default_config(q_i64, SM121_48), detected)
        not in jobs
    )

    # Q8_0 (weight_dtype="uint8") canonicalizes row_stride to (width // 32) * 34
    # so EmbeddingQuery.__post_init__ accepts the canonical compile payload.
    q8_jobs = set()
    for max_rows, table_rows, row_stride, device_count in (
        (1, 512, 1024 // 32 * 34, False),
        (16, 4096, 1024 // 32 * 34, True),
        (64, 8192, 1024 // 32 * 34 + 64, False),
    ):
        q_q8 = EmbeddingQuery(
            max_rows=max_rows,
            table_rows=table_rows,
            width=1024,
            row_stride=row_stride,
            weight_dtype="uint8",
            id_dtype="int32",
            device_count=device_count,
        )
        p_q8 = plan_embedding(q_q8, device="cuda:0")
        q8_jobs.add(
            p_q8._compile_jobs(p_q8.contract.default_config(q_q8, SM121_48), detected)
        )
        # Ensure canonical payload round-trips through EmbeddingQuery validation.
        EmbeddingQuery(**dict(q8_jobs.__iter__().__next__()[0].args[0]))
    assert len(q8_jobs) == 1
    assert q8_jobs.isdisjoint(jobs)

    # _EmbeddingState still enforces exact declared max_rows on run.
    monkeypatch.setattr(embedding_api, "_check_tensors", lambda *a, **k: None)
    state = _EmbeddingState(
        query=plans[0][0],
        device=torch.device("cpu"),
        program=None,
        types=(),
    )
    weight = torch.zeros((1024, 1024), dtype=torch.bfloat16)
    ids = torch.zeros((4,), dtype=torch.int32)
    out = torch.zeros((4, 1024), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="differ from prepared query"):
        state.run(weight, ids, out=out)


def test_mhc_combine_norm_mxfp8_compile_jobs_deduplicate_across_max_tokens() -> None:
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    jobs_pdl_on = set()
    jobs_pdl_off = set()
    plans = []
    for max_tokens in (1, 4, 16, 64, 512):
        caps_on = FusedMhcCombineNormMxfp8Caps(
            device="cuda:0", max_tokens=max_tokens, hidden_size=1024, use_pdl=True
        )
        p_on = plan_combine_norm_mxfp8(caps_on)
        plans.append((max_tokens, p_on))
        jobs_pdl_on.add(
            p_on._compile_jobs(
                p_on.contract.default_config(p_on.query, SM121_48), detected
            )
        )
        caps_off = FusedMhcCombineNormMxfp8Caps(
            device="cuda:0", max_tokens=max_tokens, hidden_size=1024, use_pdl=False
        )
        p_off = plan_combine_norm_mxfp8(caps_off)
        jobs_pdl_off.add(
            p_off._compile_jobs(
                p_off.contract.default_config(p_off.query, SM121_48), detected
            )
        )

    assert len(jobs_pdl_on) == 1
    assert len(jobs_pdl_off) == 1
    assert jobs_pdl_on != jobs_pdl_off
    for max_tokens, p in plans:
        assert p.query.max_tokens == max_tokens

    # PreparedMhcCombineNormMxfp8.run still enforces declared max_tokens.
    prepared = PreparedMhcCombineNormMxfp8(
        query=plans[1][1].query,  # max_tokens=4
        device=torch.device("cpu"),
        bundle=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="max_tokens=4"):
        prepared.run(
            torch.zeros((8, 4, 1024), dtype=torch.bfloat16),
            torch.ones((1024,), dtype=torch.bfloat16),
            torch.zeros((8, 1024), dtype=torch.float8_e4m3fn),
            torch.zeros((128, 32), dtype=torch.uint8),
        )


def test_fused_rope_fp8_kv_compile_jobs_deduplicate_across_max_tokens(
    monkeypatch,
) -> None:
    import b12x._lib.utils.pdl as pdl_utils

    monkeypatch.setattr(pdl_utils, "get_sm_version", lambda _dev=None: 121)
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    jobs_pdl_on = set()
    jobs_pdl_off = set()
    plans = []
    for max_tokens in (1, 4, 16, 64, 512):
        caps_on = FusedRopeCaps(
            device="cuda:0",
            max_tokens=max_tokens,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim_k=128,
            page_size=16,
            use_pdl=True,
        )
        p_on = plan_fused_rope(caps_on)
        plans.append((max_tokens, p_on))
        jobs_pdl_on.add(
            p_on._compile_jobs(
                p_on.contract.default_config(p_on.query, SM121_48), detected
            )
        )
        caps_off = FusedRopeCaps(
            device="cuda:0",
            max_tokens=max_tokens,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim_k=128,
            page_size=16,
            use_pdl=False,
        )
        p_off = plan_fused_rope(caps_off)
        jobs_pdl_off.add(
            p_off._compile_jobs(
                p_off.contract.default_config(p_off.query, SM121_48), detected
            )
        )

    assert len(jobs_pdl_on) == 1
    assert len(jobs_pdl_off) == 1
    assert jobs_pdl_on != jobs_pdl_off
    for max_tokens, p in plans:
        assert p.query.max_tokens == max_tokens

    # PreparedFusedRopeFp8Kv.run still enforces declared max_tokens.
    prepared = PreparedFusedRopeFp8Kv(
        query=plans[1][1].query,  # max_tokens=4
        device=torch.device("cpu"),
        bundle=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="max_tokens=4"):
        prepared.run(
            q=torch.zeros((8, 8, 128), dtype=torch.bfloat16),
            k=torch.zeros((8, 2, 128), dtype=torch.bfloat16),
            v=torch.zeros((8, 2, 128), dtype=torch.bfloat16),
            k_cache=torch.zeros((2, 16, 2, 128), dtype=torch.float8_e4m3fn),
            v_cache=torch.zeros((2, 16, 2, 128), dtype=torch.float8_e4m3fn),
            slot_mapping=torch.arange(8, dtype=torch.int64),
        )
    # Malformed 2D q must still fall through to the launcher's 3D validation.
    prepared_no_bundle = PreparedFusedRopeFp8Kv(
        query=plans[1][1].query,  # max_tokens=4
        device=torch.device("cpu"),
        bundle=None,
    )
    with pytest.raises(ValueError, match="3D"):
        prepared_no_bundle.run(
            q=torch.zeros((8, 128), dtype=torch.bfloat16),
            k=torch.zeros((8, 2, 128), dtype=torch.bfloat16),
            v=torch.zeros((8, 2, 128), dtype=torch.bfloat16),
            k_cache=torch.zeros((2, 16, 2, 128), dtype=torch.float8_e4m3fn),
            v_cache=torch.zeros((2, 16, 2, 128), dtype=torch.float8_e4m3fn),
            slot_mapping=torch.arange(8, dtype=torch.int64),
        )


def test_shared_programs_multi_bucket_cuda_parity() -> None:
    from b12x.quantization import mxfp8

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(42)

    # 1. mla_norm_mxfp8 across rows=4 and rows=16
    q_mla_4 = MlaNormQuery(
        rows=4, query_weight_dtype="bfloat16", kv_weight_dtype="bfloat16"
    )
    q_mla_16 = MlaNormQuery(
        rows=16, query_weight_dtype="bfloat16", kv_weight_dtype="bfloat16"
    )
    p_mla_4 = plan_mla_norm(q_mla_4)
    p_mla_16 = plan_mla_norm(q_mla_16)

    # 2. embedding across max_rows=4 and max_rows=16
    q_emb_4 = EmbeddingQuery(
        max_rows=4,
        table_rows=64,
        width=256,
        row_stride=256,
        weight_dtype="bfloat16",
        id_dtype="int32",
        device_count=False,
    )
    q_emb_16 = EmbeddingQuery(
        max_rows=16,
        table_rows=128,
        width=256,
        row_stride=256,
        weight_dtype="bfloat16",
        id_dtype="int32",
        device_count=False,
    )
    p_emb_4 = plan_embedding(q_emb_4, device=device)
    p_emb_16 = plan_embedding(q_emb_16, device=device)
    q_q8_4 = EmbeddingQuery(
        max_rows=4,
        table_rows=64,
        width=256,
        row_stride=256 // 32 * 34,
        weight_dtype="uint8",
        id_dtype="int32",
        device_count=False,
    )
    q_q8_16 = EmbeddingQuery(
        max_rows=16,
        table_rows=128,
        width=256,
        row_stride=256 // 32 * 34,
        weight_dtype="uint8",
        id_dtype="int32",
        device_count=False,
    )
    p_q8_4 = plan_embedding(q_q8_4, device=device)
    p_q8_16 = plan_embedding(q_q8_16, device=device)

    # 3. mhc_combine_norm_mxfp8 across max_tokens=4 and max_tokens=16
    p_mhc_4 = plan_combine_norm_mxfp8(
        FusedMhcCombineNormMxfp8Caps(
            device=device, max_tokens=4, hidden_size=512, has_pre_mix=False
        )
    )
    p_mhc_16 = plan_combine_norm_mxfp8(
        FusedMhcCombineNormMxfp8Caps(
            device=device, max_tokens=16, hidden_size=512, has_pre_mix=False
        )
    )

    # 4. fused_rope_fp8_kv across max_tokens=4 and max_tokens=16
    p_rope_4 = plan_fused_rope(
        FusedRopeCaps(
            device=device,
            max_tokens=4,
            num_q_heads=4,
            num_kv_heads=2,
            head_dim_k=128,
            page_size=16,
            rotary_dim=0,
            has_q_norm=False,
            has_k_norm=False,
            has_v_norm=False,
        )
    )
    p_rope_16 = plan_fused_rope(
        FusedRopeCaps(
            device=device,
            max_tokens=16,
            num_q_heads=4,
            num_kv_heads=2,
            head_dim_k=128,
            page_size=16,
            rotary_dim=0,
            has_q_norm=False,
            has_k_norm=False,
            has_v_norm=False,
        )
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                p_mla_4.request(
                    name="mla_4", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_mla_16.request(
                    name="mla_16", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_emb_4.request(
                    name="emb_4", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_emb_16.request(
                    name="emb_16", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_q8_4.request(
                    name="emb_q8_4",
                    prepare_call=lambda s: PreparedCall(run=lambda: None),
                ),
                p_q8_16.request(
                    name="emb_q8_16",
                    prepare_call=lambda s: PreparedCall(run=lambda: None),
                ),
                p_mhc_4.request(
                    name="mhc_4", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_mhc_16.request(
                    name="mhc_16", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_rope_4.request(
                    name="rope_4", prepare_call=lambda s: PreparedCall(run=lambda: None)
                ),
                p_rope_16.request(
                    name="rope_16",
                    prepare_call=lambda s: PreparedCall(run=lambda: None),
                ),
            )
        )

        # Verify embedding execution on both buckets + capacity check on p_emb_4
        weight = torch.randn((128, 256), device=device, dtype=torch.bfloat16)
        ids_16 = torch.arange(16, device=device, dtype=torch.int32)
        out_4 = torch.full((4, 256), float("nan"), device=device, dtype=torch.bfloat16)
        out_16 = torch.full(
            (16, 256), float("nan"), device=device, dtype=torch.bfloat16
        )
        run_embedding(weight[:64], ids_16[:4], out=out_4, plan=p_emb_4)
        run_embedding(weight, ids_16, out=out_16, plan=p_emb_16)
        torch.cuda.synchronize()
        assert torch.equal(out_4, weight[:4])
        assert torch.equal(out_16, weight[:16])
        with pytest.raises(ValueError):
            run_embedding(weight[:64], ids_16[:8], out=out_16[:8], plan=p_emb_4)

        # Verify Q8_0 (uint8) embedding execution on both buckets + capacity check on p_q8_4
        q8_weight = torch.zeros((128, 256 // 32, 34), device=device, dtype=torch.uint8)
        q8_weight[:, :, 0] = 0x00
        q8_weight[:, :, 1] = 0x3C  # fp16 1.0 scale per 32-element block
        q8_weight[:, :, 2] = 1
        q8_out_4 = torch.full(
            (4, 256), float("nan"), device=device, dtype=torch.bfloat16
        )
        q8_out_16 = torch.full(
            (16, 256), float("nan"), device=device, dtype=torch.bfloat16
        )
        run_embedding(q8_weight[:64], ids_16[:4], out=q8_out_4, plan=p_q8_4)
        run_embedding(q8_weight, ids_16, out=q8_out_16, plan=p_q8_16)
        torch.cuda.synchronize()
        assert torch.isfinite(q8_out_4).all()
        assert torch.equal(q8_out_4, q8_out_16[:4])
        with pytest.raises(ValueError):
            run_embedding(q8_weight[:64], ids_16[:8], out=q8_out_16[:8], plan=p_q8_4)

        # Verify mla_norm_mxfp8 execution on both buckets
        qw = torch.ones((1280,), device=device, dtype=torch.bfloat16)
        kw = torch.ones((512,), device=device, dtype=torch.bfloat16)
        proj_16 = torch.randn((16, 1792), device=device, dtype=torch.bfloat16)
        q_out_4 = torch.full(
            (4, 1280), float("nan"), device=device, dtype=torch.bfloat16
        )
        kv_out_4 = torch.full(
            (4, 512), float("nan"), device=device, dtype=torch.bfloat16
        )
        vs4, rs4, ms4 = mxfp8.dense_rows_storage_shapes(4, 1280)
        run_mla_norm(
            proj_16[:4].contiguous(),
            qw,
            kw,
            q_out_4,
            kv_out_4,
            torch.full(vs4, 0xA5, device=device, dtype=torch.uint8).view(
                torch.float8_e4m3fn
            ),
            torch.full(rs4, 0xA5, device=device, dtype=torch.uint8),
            torch.full(ms4, 0xA5, device=device, dtype=torch.uint8),
            plan=p_mla_4,
        )
        q_out_16 = torch.full(
            (16, 1280), float("nan"), device=device, dtype=torch.bfloat16
        )
        kv_out_16 = torch.full(
            (16, 512), float("nan"), device=device, dtype=torch.bfloat16
        )
        vs16, rs16, ms16 = mxfp8.dense_rows_storage_shapes(16, 1280)
        run_mla_norm(
            proj_16,
            qw,
            kw,
            q_out_16,
            kv_out_16,
            torch.full(vs16, 0xA5, device=device, dtype=torch.uint8).view(
                torch.float8_e4m3fn
            ),
            torch.full(rs16, 0xA5, device=device, dtype=torch.uint8),
            torch.full(ms16, 0xA5, device=device, dtype=torch.uint8),
            plan=p_mla_16,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(q_out_4).all() and torch.isfinite(kv_out_4).all()
        assert torch.equal(q_out_4, q_out_16[:4])
        assert torch.equal(kv_out_4, kv_out_16[:4])

        # Verify mhc_combine_norm_mxfp8 on both buckets + capacity enforcement on p_mhc_4
        st_16 = torch.randn((16, 4, 512), device=device, dtype=torch.bfloat16)
        nw = torch.ones((512,), device=device, dtype=torch.bfloat16)
        fp8_4 = torch.full((4, 512), 0xA5, device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        fp8_16 = torch.full((16, 512), 0x5A, device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        sc_4 = torch.full((128, 16), 0xA5, device=device, dtype=torch.uint8)
        sc_16 = torch.full((128, 16), 0x5A, device=device, dtype=torch.uint8)
        run_combine_norm_mxfp8(
            plan=p_mhc_4,
            state=st_16[:4].contiguous(),
            norm_weight=nw,
            fp8_out=fp8_4,
            scale_out=sc_4,
        )
        run_combine_norm_mxfp8(
            plan=p_mhc_16,
            state=st_16,
            norm_weight=nw,
            fp8_out=fp8_16,
            scale_out=sc_16,
        )
        torch.cuda.synchronize()
        assert torch.equal(fp8_4.view(torch.uint8), fp8_16[:4].view(torch.uint8))
        with pytest.raises(ValueError, match="max_tokens=4"):
            run_combine_norm_mxfp8(
                plan=p_mhc_4,
                state=st_16[:8].contiguous(),
                norm_weight=nw,
                fp8_out=fp8_16[:8],
                scale_out=sc_16,
            )

        # Verify fused_rope_fp8_kv on both buckets + capacity enforcement on p_rope_4
        q_t = torch.randn((16, 4, 128), device=device, dtype=torch.bfloat16)
        k_t = torch.randn((16, 2, 128), device=device, dtype=torch.bfloat16)
        v_t = torch.randn((16, 2, 128), device=device, dtype=torch.bfloat16)
        kc4 = torch.full((2, 16, 2, 128), 0xA5, device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        vc4 = torch.full((2, 16, 2, 128), 0xA5, device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        kc16 = torch.full((2, 16, 2, 128), 0x5A, device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        vc16 = torch.full((2, 16, 2, 128), 0x5A, device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        qo4 = torch.full((4, 4, 128), float("nan"), device=device, dtype=torch.bfloat16)
        qo16 = torch.full(
            (16, 4, 128), float("nan"), device=device, dtype=torch.bfloat16
        )
        slots = torch.arange(16, device=device, dtype=torch.int64)
        k_sc = torch.ones((1,), device=device, dtype=torch.float32)
        v_sc = torch.ones((1,), device=device, dtype=torch.float32)
        run_fused_rope(
            p_rope_4,
            q=q_t[:4].contiguous(),
            k=k_t[:4].contiguous(),
            v=v_t[:4].contiguous(),
            k_cache=kc4,
            v_cache=vc4,
            slot_mapping=slots[:4].contiguous(),
            q_out=qo4,
            k_scale=k_sc,
            v_scale=v_sc,
        )
        run_fused_rope(
            p_rope_16,
            q=q_t,
            k=k_t,
            v=v_t,
            k_cache=kc16,
            v_cache=vc16,
            slot_mapping=slots,
            q_out=qo16,
            k_scale=k_sc,
            v_scale=v_sc,
        )
        torch.cuda.synchronize()
        assert torch.equal(qo4, qo16[:4])
        assert torch.equal(kc4[0, :4].view(torch.uint8), kc16[0, :4].view(torch.uint8))
        with pytest.raises(ValueError, match="max_tokens=4"):
            run_fused_rope(
                p_rope_4,
                q=q_t[:8].contiguous(),
                k=k_t[:8].contiguous(),
                v=v_t[:8].contiguous(),
                k_cache=kc16,
                v_cache=vc16,
                slot_mapping=slots[:8].contiguous(),
                q_out=qo16[:8],
                k_scale=k_sc,
                v_scale=v_sc,
            )
