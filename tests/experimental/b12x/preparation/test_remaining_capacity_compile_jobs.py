"""CPU CompileJob dedup and SM12x CUDA parity tests for mxfp8, isoindex, row_topk, and paged_nvfp4."""

from __future__ import annotations

from contextlib import nullcontext
import math
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import isoindex, paged_nvfp4, row_topk
from b12x.attention.isoindex import _preparation as isoindex_prep
from b12x.attention.isoindex._tuning import IsoIndexConfig
from b12x.attention.paged_nvfp4 import _preparation as paged_nvfp4_prep
from b12x.attention.paged_nvfp4._tuning import PagedNVFP4Config
from b12x.attention.row_topk import _preparation as row_topk_prep
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.quantization import mxfp8
from b12x.quantization.mxfp8 import _preparation as mxfp8_prep


def _sm121_device() -> SimpleNamespace:
    return SimpleNamespace(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
    )


def test_mxfp8_compile_jobs_dedup_by_launch_regime(monkeypatch):
    dev = _sm121_device()

    # Linear order has 2 discrete launch regimes: rows <= 8 (canonical 1) and rows > 8 (canonical 9).
    small_jobs = [
        mxfp8.plan(
            mxfp8.Mxfp8Query(
                rows=r,
                columns=1024,
                dtype="bfloat16",
                value_order="linear",
                scale_rows_layout="row_major",
                scale_rows_storage="uint8",
                scale_mma_layout="linear_storage",
                scale_mma_storage="uint8",
            )
        )._compile_jobs(None, dev)
        for r in (1, 2, 4, 8)
    ]
    large_jobs = [
        mxfp8.plan(
            mxfp8.Mxfp8Query(
                rows=r,
                columns=1024,
                dtype="bfloat16",
                value_order="linear",
                scale_rows_layout="row_major",
                scale_rows_storage="uint8",
                scale_mma_layout="linear_storage",
                scale_mma_storage="uint8",
            )
        )._compile_jobs(None, dev)
        for r in (9, 16, 64, 256)
    ]
    assert len(set(small_jobs)) == 1
    assert small_jobs[0][0].args[0]["rows"] == 1
    assert len(set(large_jobs)) == 1
    assert large_jobs[0][0].args[0]["rows"] == 9
    assert small_jobs[0] != large_jobs[0]

    # trellis_native_mma has 1 single regime across all row counts.
    trellis_jobs = [
        mxfp8.plan(
            mxfp8.Mxfp8Query(
                rows=r,
                columns=1024,
                dtype="bfloat16",
                value_order="trellis_native_mma",
                scale_rows_layout="row_major",
                scale_rows_storage="uint8",
                scale_mma_layout="linear_storage",
                scale_mma_storage="uint8",
            )
        )._compile_jobs(None, dev)
        for r in (1, 8, 9, 128)
    ]
    assert len(set(trellis_jobs)) == 1
    assert trellis_jobs[0][0].args[0]["rows"] == 1

    # materialize preserves exact query.rows for runtime capacity enforcement.
    compiled_rows = []
    monkeypatch.setattr(torch.cuda, "device", lambda _t: nullcontext())
    monkeypatch.setattr(
        mxfp8_prep,
        "compile_mxfp8_rows",
        lambda qp, ordinal, sm_count: compiled_rows.append(qp["rows"]) or object(),
    )
    monkeypatch.setattr(mxfp8_prep, "load_programs", lambda _p: None)
    p6 = mxfp8.plan(
        mxfp8.Mxfp8Query(
            rows=6,
            columns=1024,
            dtype="bfloat16",
            value_order="linear",
            scale_rows_layout="row_major",
            scale_rows_storage="uint8",
            scale_mma_layout="linear_storage",
            scale_mma_storage="uint8",
        )
    )
    st6 = p6._materialize(None, dev)
    assert compiled_rows == [1]
    assert st6.query.rows == 6


def test_isoindex_row_topk_and_paged_nvfp4_compile_jobs_dedup():
    dev = _sm121_device()

    # 1. isoindex: max_batch, max_groups, include_pack collapse to 1 select CompileJob
    # for both pass1_quad=False and pass1_quad=True (canonical max_batch=4 satisfies validate_config).
    from b12x.attention.isoindex._tuning import (
        IsoIndexQuery,
        validate_config as validate_isoindex_config,
    )

    iso_cfg = IsoIndexConfig()
    iso_jobs = [
        isoindex.plan(
            isoindex.Caps(
                device="cuda:0",
                variant="qsa",
                num_index_heads=4,
                group_size=4,
                budget_groups=512,
                lsb_bits=4,
                max_batch=b,
                max_groups=g,
                include_pack=False,
            )
        )._compile_jobs(iso_cfg, dev)
        for b, g in ((1, 1024), (4, 4096), (16, 16384), (32, 32768))
    ]
    assert len(set(iso_jobs)) == 1
    assert iso_jobs[0][0].args[0]["max_batch"] == 4
    assert iso_jobs[0][0].args[0]["max_groups"] == 1
    validate_isoindex_config(
        IsoIndexQuery(**dict(iso_jobs[0][0].args[0])),
        IsoIndexConfig.from_config(iso_jobs[0][0].args[1]),
    )

    iso_quad_cfg = IsoIndexConfig(pass1_quad=True)
    iso_quad_jobs = [
        isoindex.plan(
            isoindex.Caps(
                device="cuda:0",
                variant="qsa",
                num_index_heads=4,
                group_size=4,
                budget_groups=512,
                lsb_bits=4,
                max_batch=b,
                max_groups=g,
                include_pack=False,
            )
        )._compile_jobs(iso_quad_cfg, dev)
        for b, g in ((4, 4096), (16, 16384), (32, 32768))
    ]
    assert len(set(iso_quad_jobs)) == 1
    assert iso_quad_jobs[0][0].args[0]["max_batch"] == 4
    validate_isoindex_config(
        IsoIndexQuery(**dict(iso_quad_jobs[0][0].args[0])),
        IsoIndexConfig.from_config(iso_quad_jobs[0][0].args[1]),
    )

    # 2. row_topk: distinct rows collapse to 1 CompileJob targeting compile_row_topk_program.
    rt_jobs = [
        row_topk.plan(
            row_topk.RowTopKQuery(rows=r, width=2048, topk=512),
            device="cuda:0",
        )._compile_jobs(None, dev)
        for r in (1, 4, 16, 64, 256)
    ]
    assert len(set(rt_jobs)) == 1
    assert rt_jobs[0][0].args[0]["rows"] == 1

    # 3. paged_nvfp4: non-split and split-KV (including windowed split-KV) dedup across (max_batch, max_q_per_req).
    nosplit_cfg = PagedNVFP4Config(stage_rows=32, num_stages=3, split_kv=False)
    nosplit_jobs = [
        paged_nvfp4.plan(
            paged_nvfp4.Caps(
                device="cuda:0",
                kv_format="nvfp4_4o6k",
                num_q_heads=16,
                num_kv_heads=2,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=64,
                max_batch=b,
                max_q_per_req=q,
                window_left=-1,
                causal=True,
                has_sinks=False,
            )
        )._compile_jobs(nosplit_cfg, dev)
        for b, q in ((1, 1), (4, 8), (16, 32), (32, 64))
    ]
    assert len(set(nosplit_jobs)) == 1
    assert nosplit_jobs[0][0].args[0]["max_batch"] == 1
    assert nosplit_jobs[0][0].args[0]["max_q_per_req"] == 1

    # Windowed split-KV (window_left=60, page_size=64) preserves (window_left + max_q_per_req > page_size).
    win_split_cfg = PagedNVFP4Config(
        stage_rows=32,
        num_stages=3,
        split_kv=True,
        work_slots=32,
        partial_rows_capacity=256,
        min_tiles_per_split=2,
    )
    win_split_jobs = [
        paged_nvfp4.plan(
            paged_nvfp4.Caps(
                device="cuda:0",
                kv_format="nvfp4_4o6k",
                num_q_heads=16,
                num_kv_heads=2,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=64,
                max_batch=b,
                max_q_per_req=q,
                window_left=60,
                causal=True,
                has_sinks=False,
            )
        )._compile_jobs(win_split_cfg, dev)
        for b, q in ((1, 8), (2, 16), (4, 32))
    ]
    assert len(set(win_split_jobs)) == 1
    assert win_split_jobs[0][0].args[0]["max_batch"] == 1
    assert win_split_jobs[0][0].args[0]["max_q_per_req"] == 5
    from b12x.attention.paged_nvfp4._tuning import (
        PagedNVFP4Query,
        validate_config as validate_paged_nvfp4_config,
    )

    validate_paged_nvfp4_config(
        PagedNVFP4Query(**dict(win_split_jobs[0][0].args[0])),
        PagedNVFP4Config.from_config(win_split_jobs[0][0].args[1]),
    )


def test_mxfp8_and_row_topk_shared_programs_cuda_parity():
    from b12x._lib.compiler import clear_compile_cache
    from b12x.testing.reference.helpers import require_b12x

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1504)

    clear_compile_cache()
    mxfp8_prep.compile_mxfp8_rows.cache_clear()
    row_topk_prep.compile_row_topk_program.cache_clear()
    try:
        # 1. MXFP8 linear: rows in (1, 4, 8) share 1 quantizer; rows in (16, 32) share 1 quantizer.
        mxfp8_rows = (1, 4, 8, 16, 32)
        mxfp8_plans = [
            mxfp8.plan(
                mxfp8.Mxfp8Query(
                    rows=r,
                    columns=256,
                    dtype="bfloat16",
                    value_order="linear",
                    scale_rows_layout="grouped",
                    scale_rows_storage="uint8",
                    scale_mma_layout="linear_storage",
                    scale_mma_storage="uint8",
                )
            )
            for r in mxfp8_rows
        ]
        mxfp8_states = []

        # 2. row_topk: rows in (1, 4, 16) share 1 launcher.
        rt_rows = (1, 4, 16)
        rt_plans = [
            row_topk.plan(
                row_topk.RowTopKQuery(rows=r, width=1024, topk=512),
                device=device,
            )
            for r in rt_rows
        ]
        rt_states = []

        session = PreparationSession(autotune=False, prime=False, compile_workers=1)
        result = session.prepare(
            tuple(
                p.request(
                    name=f"mxfp8_dedup_{r}",
                    prepare_call=lambda st: (
                        mxfp8_states.append(st)
                        or PreparedCall(run=lambda: None, produce=lambda: None)
                    ),
                )
                for p, r in zip(mxfp8_plans, mxfp8_rows)
            )
            + tuple(
                p.request(
                    name=f"rt_dedup_{r}",
                    prepare_call=lambda st: (
                        rt_states.append(st)
                        or PreparedCall(run=lambda: None, produce=lambda: None)
                    ),
                )
                for p, r in zip(rt_plans, rt_rows)
            )
        )
        try:
            session.freeze()
            assert len({st.quantizer for st in mxfp8_states[:3]}) == 1
            assert len({st.quantizer for st in mxfp8_states[3:]}) == 1
            assert mxfp8_states[0].quantizer is not mxfp8_states[3].quantizer
            assert len({st.launcher for st in rt_states}) == 1

            # Verify live MXFP8 execution, dequant parity, & capacity enforcement on shared quantizers.
            for p, r in zip(mxfp8_plans, mxfp8_rows):
                src = torch.randn((r, 256), device=device, dtype=torch.bfloat16)
                v_shape, sr_shape, sm_shape = mxfp8.dense_rows_storage_shapes(r, 256)
                vals = torch.empty(v_shape, device=device, dtype=torch.float8_e4m3fn)
                vals.view(torch.uint8).fill_(0x7F)
                sr = torch.full(sr_shape, 0xAA, device=device, dtype=torch.uint8)
                sm = torch.full(
                    (math.prod(sm_shape),), 0xAA, device=device, dtype=torch.uint8
                )
                mxfp8.quantize_rows(src, vals, sr, sm, plan=p)
                torch.cuda.synchronize(device)
                scales = torch.ldexp(
                    torch.ones((r, 8), device=device, dtype=torch.float32),
                    sr.squeeze(0).to(torch.int32) - 127,
                )
                dequant = (vals.float().view(r, 8, 32) * scales.unsqueeze(-1)).view(
                    r, 256
                )
                torch.testing.assert_close(dequant, src.float(), rtol=0.15, atol=0.15)

            # Plan for rows=4 must still reject rows=6 despite sharing rows<=8 quantizer.
            src_bad = torch.randn((6, 256), device=device, dtype=torch.bfloat16)
            v_shape, sr_shape, sm_shape = mxfp8.dense_rows_storage_shapes(6, 256)
            with pytest.raises(ValueError, match="exceeds prepared invocation"):
                mxfp8.quantize_rows(
                    src_bad,
                    torch.empty(v_shape, device=device, dtype=torch.float8_e4m3fn),
                    torch.empty(sr_shape, device=device, dtype=torch.uint8),
                    torch.empty(
                        (math.prod(sm_shape),), device=device, dtype=torch.uint8
                    ),
                    plan=mxfp8_plans[1],
                )

            # Verify live row_topk execution & parity on shared launcher.
            for p, r in zip(rt_plans, rt_rows):
                scores = torch.randn((r, 1024), device=device, dtype=torch.float32)
                lengths = torch.full((r,), 1024, device=device, dtype=torch.int32)
                gather_table = (
                    torch.arange(1024, device=device, dtype=torch.int32)
                    .unsqueeze(0)
                    .expand(r, 1024)
                    .contiguous()
                )
                out_v = torch.full(
                    (r, 512), float("nan"), device=device, dtype=torch.float32
                )
                out_i = torch.full((r, 512), -1, device=device, dtype=torch.int32)
                row_topk.topk(p, scores, lengths, gather_table, out_v, out_i)
                torch.cuda.synchronize(device)
                ref_v = torch.topk(scores, 512, dim=-1).values
                torch.testing.assert_close(
                    torch.sort(out_v, dim=-1, descending=True).values,
                    ref_v,
                    rtol=0,
                    atol=0,
                )
        finally:
            result.close()
            session.close()
    finally:
        mxfp8_prep.compile_mxfp8_rows.cache_clear()
        row_topk_prep.compile_row_topk_program.cache_clear()
        isoindex_prep.compile_isoindex_select.cache_clear()
        paged_nvfp4_prep.compile_paged_nvfp4.cache_clear()
        clear_compile_cache()
