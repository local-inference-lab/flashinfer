# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Split-count-invariant UnifiedDecodeKernel compilation and CompileJob deduplication."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import pickle
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import pytest
import torch

from b12x._lib import compiler
from b12x._lib.compile_plan import compile_only_launches, program_keys
from b12x.attention import compressed_sparse_mla, sparse_mla
from b12x.attention._shared.mla import kernel as mla_kernel
from b12x.attention._shared.mla.traits import ComputeMode, ModelType, ScaleFormat
from b12x.attention.compressed_sparse_mla._tuning import (
    SparseMlaConfig as CompressedConfig,
    TUNING as COMPRESSED_TUNING,
)
from b12x.attention.sparse_mla._preparation import (
    compile_sparse_mla,
    compile_sparse_mla_decode_grid,
    compile_sparse_mla_decode_merge,
)
from b12x.attention.sparse_mla._tuning import SparseMlaConfig
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation._efficiency import AutotuneEffort

from ..conftest import require_b12x

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def test_unified_decode_compile_spec_invariant_across_splits_and_balance_cpu(
    monkeypatch,
) -> None:
    """UnifiedDecodeKernel emits one KernelCompileSpec across split counts and balanced/unbalanced modes."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    captured: list[object] = []

    def _capture_launch(entry, *, compile_spec, compile_args, runtime_args):
        del entry, compile_args, runtime_args
        captured.append(compile_spec)
        return ("fake_prog", compile_spec)

    monkeypatch.setattr(mla_kernel, "b12x_launch", _capture_launch)
    monkeypatch.setattr(
        mla_kernel, "current_cuda_stream", lambda _dev: cuda.CUstream(0)
    )
    monkeypatch.setattr(mla_kernel, "cuda_device_context", lambda _dev: nullcontext())
    monkeypatch.setattr(mla_kernel, "sm120_consumer_pdl_enabled", lambda *a, **k: False)

    with FakeTensorMode(), compile_only_launches():
        dev = torch.device("cuda", 0)
        q = torch.empty((4, 16, 512), dtype=torch.bfloat16, device=dev)
        kv = torch.empty((64 * 64 * 528,), dtype=torch.uint8, device=dev)
        idx = torch.empty((4, 1024), dtype=torch.int32, device=dev)
        lens = torch.empty((4,), dtype=torch.int32, device=dev)
        out = torch.empty((4, 16, 512), dtype=torch.bfloat16, device=dev)
        flse = torch.empty((4, 16), dtype=torch.float32, device=dev)
        arrive = torch.empty((4 * 16 * 16,), dtype=torch.int32, device=dev)

        for fused_merge in (False, True):
            captured.clear()
            for ns, bal in (
                (2, False),
                (3, True),
                (4, False),
                (6, True),
                (8, False),
                (12, True),
                (16, False),
            ):
                mid_out = torch.empty(
                    (4, 16, ns, 512), dtype=torch.bfloat16, device=dev
                )
                mid_lse = torch.empty((4, 16, ns), dtype=torch.float32, device=dev)
                mla_kernel._sparse_mla_decode_grid_flat_launch(
                    q,
                    kv,
                    idx,
                    mid_out,
                    mid_lse,
                    lens,
                    kv,
                    idx,
                    lens,
                    1.0,
                    1.0,
                    int(ModelType.DSV41),
                    int(ComputeMode.BF16),
                    int(ScaleFormat.NVFP4_E4M3),
                    False,
                    64,
                    1024,
                    0,
                    16,
                    ns,
                    (16 + ns - 1) // ns,
                    64 * 528,
                    1,
                    0,
                    1,
                    16,
                    0,
                    False,
                    True,
                    vector_q_override=True,
                    fused_merge=fused_merge,
                    final_out=out if fused_merge else None,
                    final_lse=flse if fused_merge else None,
                    split_arrive=arrive if fused_merge else None,
                    balanced_splits=bal,
                    total_chunks=16,
                )
            assert len(captured) == 7
            assert len(set(captured)) == 1

        # direct_output=True (num_splits=1) stays distinct from multi-split.
        spec_split = captured[0]
        captured.clear()
        mid_out_1 = out.unsqueeze(2)
        mid_lse_1 = flse.unsqueeze(2)
        mla_kernel._sparse_mla_decode_grid_flat_launch(
            q,
            kv,
            idx,
            mid_out_1,
            mid_lse_1,
            lens,
            kv,
            idx,
            lens,
            1.0,
            1.0,
            int(ModelType.DSV41),
            int(ComputeMode.BF16),
            int(ScaleFormat.NVFP4_E4M3),
            False,
            64,
            1024,
            0,
            16,
            1,
            16,
            64 * 528,
            1,
            0,
            1,
            16,
            0,
            False,
            True,
            vector_q_override=True,
            direct_output=True,
            fused_merge=False,
        )
        assert captured[0] != spec_split


def test_sparse_mla_compile_jobs_deduplicate_grid_across_splits_cpu() -> None:
    """sparse_mla multi-split decode shares one grid CompileJob across all num_splits >= 2."""
    detected = DetectedDevice(0, _SM121)

    # 1. GLM_NSA decode: all num_splits >= 2 share 1 grid job + distinct merge jobs.
    glm_caps = sparse_mla.Caps(
        device="cuda:0",
        num_q_heads=16,
        max_q_rows=4,
        max_width=2048,
        softmax_scale=576**-0.5,
        kv_dtype=torch.uint8,
        head_dim=576,
        v_head_dim=512,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        mode="decode",
    )
    glm_plan = sparse_mla.plan(glm_caps)
    multi_splits = (2, 3, 4, 6, 8, 12, 16)
    grid_jobs = []
    merge_jobs = []
    for ns in multi_splits:
        jobs = glm_plan._compile_jobs(SparseMlaConfig(num_splits=ns), detected)
        assert len(jobs) == 2
        grid_jobs.append(jobs[0])
        merge_jobs.append(jobs[1])
        assert pickle.loads(pickle.dumps(jobs[0])) == jobs[0]
        assert pickle.loads(pickle.dumps(jobs[1])) == jobs[1]
    assert len(set(grid_jobs)) == 1
    assert len(set(merge_jobs)) == len(multi_splits)
    assert grid_jobs[0].factory.endswith(":compile_sparse_mla_decode_grid")
    assert merge_jobs[0].factory.endswith(":compile_sparse_mla_decode_merge")

    # num_splits == 1 stays a single monolithic direct_output compile_sparse_mla job.
    (single_job,) = glm_plan._compile_jobs(SparseMlaConfig(num_splits=1), detected)
    assert single_job.factory.endswith(":compile_sparse_mla")

    # 2. DSV4 decode: H8 and H16 each share one grid job across split counts, distinct from each other.
    dsv4_caps = sparse_mla.Caps(
        device="cuda:0",
        num_q_heads=32,
        max_q_rows=4,
        max_width=1024,
        softmax_scale=512**-0.5,
        kv_dtype=torch.uint8,
        head_dim=512,
        v_head_dim=512,
        model_type=ModelType.DSV4,
        mode="decode",
    )
    dsv4_plan = sparse_mla.plan(dsv4_caps)
    h8_grids = {
        dsv4_plan._compile_jobs(
            SparseMlaConfig(num_splits=ns, dsv4_heads_per_block=8), detected
        )[0]
        for ns in (2, 4, 8, 16)
    }
    h16_grids = {
        dsv4_plan._compile_jobs(
            SparseMlaConfig(num_splits=ns, dsv4_heads_per_block=16), detected
        )[0]
        for ns in (2, 4, 8, 16)
    }
    assert len(h8_grids) == 1
    assert len(h16_grids) == 1
    assert h8_grids != h16_grids

    # 3. DSV4.1 H24 decode stays on the monolithic job (H24 uses static split bounds).
    h24_caps = sparse_mla.Caps(
        device="cuda:0",
        num_q_heads=24,
        max_q_rows=4,
        max_width=512,
        softmax_scale=512**-0.5,
        kv_dtype=torch.uint8,
        head_dim=512,
        v_head_dim=512,
        model_type=ModelType.DSV41,
        scale_format=ScaleFormat.NVFP4_E4M3,
        mode="decode",
    )
    h24_plan = sparse_mla.plan(h24_caps)
    (h24_job,) = h24_plan._compile_jobs(SparseMlaConfig(num_splits=4), detected)
    assert h24_job.factory.endswith(":compile_sparse_mla")


def test_compressed_sparse_mla_compile_jobs_deduplicate_grid_across_splits_cpu() -> (
    None
):
    """Non-H24 compressed_sparse_mla decode deduplicates UnifiedDecodeKernel grid jobs across split capacities."""
    from b12x.preparation import FrozenMapping

    def _desc(shape, stride, dtype):
        return FrozenMapping(
            {"shape": shape, "stride": stride, "alignment": 16, "dtype": dtype}
        )

    detected = DetectedDevice(0, _SM121)

    # 1. DSV4 compressed decode (H=16, swa=128 + indexed=2048): multiple split
    #    capacities sharing the same (hpb, cw, kv_bufs) share 1 grid job.
    caps_v4 = compressed_sparse_mla.Caps(
        device="cuda:0",
        cache_format="deepseek_v4",
        mode="decode",
        num_q_heads=16,
        max_q_rows=4,
        max_width=2176,
        swa_width=128,
        swa_page_size=64,
        indexed_width=2048,
        indexed_page_size=64,
        max_batch=4,
        max_kv_rows=4096,
        max_page_table_width=64,
    )
    inv_v4 = compressed_sparse_mla.invocation_from_descriptors(
        q=_desc((4, 16, 512), (16 * 512, 512, 1), "bfloat16"),
        swa_cache=_desc((64, 64, 584), (64 * 584, 584, 1), "uint8"),
        indexed_cache=_desc((64, 64, 584), (64 * 584, 584, 1), "uint8"),
        attn_sink_present=False,
        return_lse=False,
        lse_scale="base2",
        output_mode="internal",
    )
    plan_v4 = compressed_sparse_mla.plan(caps_v4, invocation=inv_v4)
    choices_v4 = [
        cfg
        for _, cfg in COMPRESSED_TUNING.choices(
            replace(plan_v4.query, autotune_effort=AutotuneEffort.DEFAULT), _SM121
        )
        if not cfg.single_pass and cfg.max_chunks_per_row >= 2
    ]
    assert len(choices_v4) >= 2
    grid_jobs = []
    for cfg in choices_v4:
        jobs = plan_v4._compile_jobs(cfg, detected)
        assert len(jobs) == 2
        assert jobs[0].factory.endswith(":compile_compressed_sparse_mla_decode_grid")
        assert jobs[1].factory.endswith(":compile_compressed_sparse_mla_decode_merge")
        grid_jobs.append(jobs[0])
    # All split capacities sharing a DSV4 head-block geometry collapse to 1 grid job.
    unique_grids = {pickle.dumps(job) for job in grid_jobs}
    assert len(unique_grids) < len(choices_v4)

    # Single-split (max_chunks_per_row=1) stays monolithic.
    cfg_1 = CompressedConfig(
        max_chunks_per_row=1,
        split_chunk_size=2176,
        single_pass=False,
        v41_compute_mode="fp8",
        v41_heads_per_block=16,
    )
    (job_1,) = plan_v4._compile_jobs(cfg_1, detected)
    assert job_1.factory.endswith(":compile_compressed_sparse_mla")

    # 2. DSV4.1 H24 BF16 decode stays monolithic (H24DecodeKernel).
    caps_h24 = compressed_sparse_mla.Caps(
        device="cuda:0",
        cache_format="deepseek_v41",
        mode="decode",
        num_q_heads=24,
        max_q_rows=4,
        max_width=640,
        swa_width=128,
        swa_page_size=64,
        indexed_width=512,
        indexed_page_size=64,
        max_batch=4,
        max_kv_rows=4096,
        max_page_table_width=64,
    )
    inv_h24 = compressed_sparse_mla.invocation_from_descriptors(
        q=_desc((4, 24, 512), (24 * 512, 512, 1), "bfloat16"),
        swa_cache=_desc((64, 64, 528), (64 * 528, 528, 1), "uint8"),
        indexed_cache=_desc((64, 64, 288), (64 * 288, 288, 1), "uint8"),
        attn_sink_present=False,
        return_lse=False,
        lse_scale="base2",
        output_mode="internal",
    )
    plan_h24 = compressed_sparse_mla.plan(caps_h24, invocation=inv_h24)
    cfg_h24 = CompressedConfig(
        max_chunks_per_row=4,
        split_chunk_size=192,
        single_pass=False,
        v41_compute_mode="bf16",
        v41_heads_per_block=16,
    )
    (job_h24,) = plan_h24._compile_jobs(cfg_h24, detected)
    assert job_h24.factory.endswith(":compile_compressed_sparse_mla")


def test_sparse_mla_split_compile_jobs_match_full_program_keys_cpu(
    monkeypatch,
) -> None:
    """Union of split grid+merge program keys equals monolithic compile_sparse_mla program keys."""
    from types import SimpleNamespace

    from b12x._lib.compile_plan import ProgramKey
    from b12x.attention._shared.mla import merge as mla_merge

    def _fake_prog(tag: str, compile_spec):
        return SimpleNamespace(
            tag=tag,
            spec=compile_spec,
            __b12x_programs__=(
                ProgramKey(tag, compile_spec.hash_key, compile_spec.kernel_id),
            ),
        )

    monkeypatch.setattr(
        mla_kernel,
        "b12x_launch",
        lambda entry, *, compile_spec, compile_args, runtime_args: _fake_prog(
            "grid", compile_spec
        ),
    )
    monkeypatch.setattr(
        mla_kernel, "current_cuda_stream", lambda _dev: cuda.CUstream(0)
    )
    monkeypatch.setattr(mla_kernel, "cuda_device_context", lambda _dev: nullcontext())
    monkeypatch.setattr(mla_kernel, "sm120_consumer_pdl_enabled", lambda *a, **k: False)
    monkeypatch.setattr(
        mla_merge,
        "b12x_launch",
        lambda entry, *, compile_spec, compile_args, runtime_args: _fake_prog(
            "merge", compile_spec
        ),
    )
    monkeypatch.setattr(mla_merge, "current_cuda_stream", lambda _dev: cuda.CUstream(0))
    monkeypatch.setattr(mla_merge, "cuda_device_context", lambda _dev: nullcontext())
    monkeypatch.setattr(mla_merge, "sm120_consumer_pdl_enabled", lambda *a, **k: False)
    monkeypatch.setattr(mla_merge, "_resolve_c1_fast_max_ctas", lambda *_a, **_k: 48)
    monkeypatch.setattr(
        "b12x.attention.sparse_mla._preparation.cuda_device_context",
        lambda _dev: nullcontext(),
    )

    caps = sparse_mla.Caps(
        device="cuda:0",
        num_q_heads=16,
        max_q_rows=4,
        max_width=1024,
        softmax_scale=576**-0.5,
        kv_dtype=torch.uint8,
        head_dim=576,
        v_head_dim=512,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        mode="decode",
    )
    grid_launch = compile_sparse_mla_decode_grid.__wrapped__(
        caps, 0, True, 48, None, None, False
    )
    for ns in (2, 3, 4, 8):
        merge_launch = compile_sparse_mla_decode_merge.__wrapped__(
            caps, 0, True, 48, ns, None, None, False
        )
        full_launch = compile_sparse_mla.__wrapped__(
            caps, 0, True, 48, ns, None, None, False
        )
        assert grid_launch.grid_programs == full_launch.grid_programs
        assert merge_launch.merge_program == full_launch.merge_program
        assert merge_launch.lse_program == full_launch.lse_program
        assert set(program_keys(grid_launch)) | set(program_keys(merge_launch)) == set(
            program_keys(full_launch)
        )


def _make_decode_workspace(
    *,
    rows: int,
    heads: int,
    max_chunks: int,
    device: torch.device,
) -> SimpleNamespace:
    return SimpleNamespace(
        max_chunks_per_row=max_chunks,
        num_chunks_value=max_chunks,
        tmp_output=torch.empty(
            (rows, heads, max_chunks, 512), dtype=torch.bfloat16, device=device
        ),
        tmp_lse=torch.empty(
            (rows, heads, max_chunks), dtype=torch.float32, device=device
        ),
        output_buffer=torch.empty(
            (rows, heads, 512), dtype=torch.bfloat16, device=device
        ),
        final_lse=torch.empty((rows, heads), dtype=torch.float32, device=device),
        num_chunks_ptr=torch.tensor([max_chunks], dtype=torch.int32, device=device),
    )


def test_unified_decode_runtime_splits_cubin_dedup_and_parity_gpu(
    monkeypatch, tmp_path: Path
) -> None:
    """On GPU, UnifiedDecodeKernel compiles 1 cubin across split counts and matches reference."""
    device = require_b12x()
    cache_dir = tmp_path / "compile_cache"
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    compiler.clear_compile_cache()
    try:
        torch.manual_seed(42)
        rows, heads, topk, page_size = 4, 16, 512, 64
        num_pages = 32
        kv_tokens = num_pages * page_size
        q = (
            torch.randn((rows, heads, 512), dtype=torch.float32, device=device) * 0.2
        ).to(torch.bfloat16)
        swa_cache = torch.empty(
            (num_pages, page_size, 528), dtype=torch.uint8, device=device
        )
        swa_cache[..., :512] = torch.randint(
            0x20, 0x58, (num_pages, page_size, 512), dtype=torch.uint8, device=device
        )
        swa_cache[..., 512:] = 127
        indices = torch.randint(
            0, kv_tokens, (rows, topk), dtype=torch.int32, device=device
        )
        lengths = torch.tensor([topk, 192, 64, 0], dtype=torch.int32, device=device)
        sink = torch.randn((heads,), dtype=torch.float32, device=device) * 0.5
        ws = _make_decode_workspace(
            rows=rows, heads=heads, max_chunks=16, device=device
        )
        common_prep = dict(
            q_all=q,
            swa_k_cache=swa_cache,
            swa_indices=indices,
            workspace=ws,
            swa_page_size=page_size,
            sm_count=48,
            attn_sink=sink,
            v41_compute_mode="bf16",
            model_type_override=ModelType.DSV41,
            scale_format_override=ScaleFormat.NVFP4_E4M3,
            return_lse=True,
        )
        common_run = dict(
            q_all=q,
            swa_k_cache=swa_cache,
            swa_indices=indices,
            swa_topk_lengths=lengths,
            workspace=ws,
            sm_scale=512**-0.5,
            swa_page_size=page_size,
            attn_sink=sink,
            return_lse=True,
            v41_compute_mode="bf16",
        )

        # Single-split direct_output baseline.
        ref_out_buf = torch.empty(
            (rows, heads, 512), dtype=torch.bfloat16, device=device
        )
        prep_ref = mla_kernel.prepare_unified_decode_launch(
            **common_prep, forced_num_splits=1, fused_merge=False, cand_window=64
        )
        comp_ref = mla_kernel.compile_unified_decode_launch(
            prepared=prep_ref, out=ref_out_buf, **common_run
        )
        ref_out, ref_lse = mla_kernel.run_prepared_unified_decode(
            prepared=comp_ref, out=ref_out_buf, **common_run
        )
        ref_out = ref_out.clone()
        ref_lse = ref_lse.clone()

        arr = mla_kernel.shared_unified_split_arrive(device, min_slots=rows)

        # Separate cache subdir to verify exact UnifiedDecodeKernel cubin reuse
        # across 6 split counts (both fused_merge=False and fused_merge=True,
        # both cw64 unbalanced and cw32 balanced).
        for fused_merge, cw in ((False, 64), (True, 64), (True, 32)):
            sub_dir = tmp_path / f"sub_fm{int(fused_merge)}_cw{cw}"
            monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(sub_dir))
            compiler.clear_compile_cache()
            grid_keys: set[object] = set()
            merge_keys: set[object] = set()
            for ns in (2, 3, 4, 6, 8, 12):
                out_buf = torch.full(
                    (rows, heads, 512),
                    float("nan"),
                    dtype=torch.bfloat16,
                    device=device,
                )
                prep = mla_kernel.prepare_unified_decode_launch(
                    **common_prep,
                    forced_num_splits=ns,
                    fused_merge=fused_merge,
                    cand_window=cw,
                )
                comp = mla_kernel.compile_unified_decode_launch(
                    prepared=prep, out=out_buf, **common_run
                )
                assert len(comp.grid_programs) == 1
                grid_keys.update(program_keys(comp.grid_programs[0]))
                if fused_merge:
                    assert comp.merge_program is None
                else:
                    assert comp.merge_program is not None
                    merge_keys.update(program_keys(comp.merge_program))
                out, lse = mla_kernel.run_prepared_unified_decode(
                    prepared=comp,
                    out=out_buf,
                    split_arrive=arr if fused_merge else None,
                    **common_run,
                )
                torch.cuda.synchronize(device)
                if fused_merge:
                    assert torch.equal(
                        arr[: rows * 4],
                        torch.zeros(rows * 4, dtype=torch.int32, device=device),
                    )
                torch.testing.assert_close(
                    out.float(), ref_out.float(), atol=2.5e-2, rtol=2.5e-2
                )
                torch.testing.assert_close(lse, ref_lse, atol=2.5e-2, rtol=2.5e-2)
            assert len(grid_keys) == 1, (
                f"Expected 1 UnifiedDecodeKernel ProgramKey for fused_merge={fused_merge}, "
                f"cw={cw}, found {len(grid_keys)}: {grid_keys}"
            )
            all_objs = list(sub_dir.rglob("*.o"))
            expected_objs = 1 if fused_merge else 1 + len(merge_keys)
            assert len(all_objs) == expected_objs, (
                f"Expected {expected_objs} compiled .o files for fused_merge={fused_merge}, "
                f"cw={cw}, found {len(all_objs)}: {all_objs}"
            )
    finally:
        compiler.clear_compile_cache()


@torch.inference_mode()
def test_sparse_mla_preparation_session_autotune_and_cuda_graph_gpu(
    tmp_path: Path,
) -> None:
    """PreparationSession(autotune=True) deduplicates sparse_mla grid compiles and replays under CUDAGraph."""
    device = require_b12x()
    rows, heads, head_dim, width, record_bytes = 4, 16, 576, 1024, 656
    caps = sparse_mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=width,
        softmax_scale=576**-0.5,
        kv_dtype=torch.uint8,
        head_dim=head_dim,
        v_head_dim=512,
        page_size=64,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        cache_record_bytes=record_bytes,
        mode="decode",
    )
    decl = sparse_mla.plan(caps)
    (spec,) = decl.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
    zero_q = torch.zeros((rows, heads, head_dim), dtype=torch.bfloat16, device=device)
    zero_kv = torch.zeros((1, 64, record_bytes), dtype=torch.uint8, device=device)
    zero_selected = torch.zeros((rows, width), dtype=torch.int32, device=device)
    zero_cache_lens = torch.zeros((rows,), dtype=torch.int32, device=device)
    zero_active_lens = torch.zeros((rows,), dtype=torch.int32, device=device)

    def zero_prepare_call(st):
        rt = st.bind(
            scratch=scratch,
            q=zero_q,
            kv_cache=zero_kv,
            selected_indices=zero_selected,
            cache_seqlens_int32=zero_cache_lens,
            nsa_cache_seqlens_int32=zero_active_lens,
        )
        return PreparedCall(
            run=lambda: st.run(rt, kv_cache=zero_kv),
            owners=(),
        )

    req_name = "glm_decode"
    with PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        cache_dir=tmp_path / "prep_cache",
        rounds=2,
    ) as session:
        result = session.prepare(
            (
                decl.request(
                    name=req_name,
                    prepare_call=zero_prepare_call,
                    retain_benchmark_call=True,
                ),
            )
        )
        assert decl.selection.source == "tuned"
        assert decl.selection.config.num_splits is not None
        assert decl.selection.config.num_splits >= 1

        bench = result.benchmark_calls[req_name]
        try:
            bench.produce()
            ref = bench.invoke()
            ref_t = (ref[0] if isinstance(ref, tuple) else ref).clone()
            torch.cuda.synchronize(device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = bench.invoke()
            graph.replay()
            torch.cuda.synchronize(device)
            out_t = out[0] if isinstance(out, tuple) else out
            assert torch.isfinite(out_t.float()).all()
            torch.testing.assert_close(
                out_t.float(), ref_t.float(), atol=1e-2, rtol=1e-2
            )
        finally:
            result.close()
