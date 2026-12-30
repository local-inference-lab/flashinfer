"""Offline SM120a PTX, CUDA-graph parity, and SASS tests for warp_hist_topk_dsa Pass-2 .cs streaming."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_ptr

from b12x._lib.compiler import clear_compile_cache
from b12x.attention import warp_hist_topk_dsa as mod
from b12x.attention.warp_hist_topk_dsa import (
    SplitCoarseHistKernel,
    SplitFilterAndGatherKernel,
    WarpHistTopkDsaSingleKernel,
    allocate_warp_hist_topk_outputs,
    allocate_warp_hist_topk_workspace,
    compile_warp_hist_topk_dsa,
    fused_radix_topk_page_gather,
    warp_hist_topk_dsa_reference,
)


def _compile_ptx(tmp_path: Path, subdir: str, entry, *args) -> str:
    out_dir = tmp_path / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    cute.compile(
        entry,
        *args,
        options=(
            f"--keep-ptx --gpu-arch {os.environ.get('CUTE_DSL_ARCH', 'sm_120a')} "
            f"--dump-dir {out_dir}"
        ),
    )
    ptx_files = sorted(out_dir.glob("*.ptx"))
    assert ptx_files, f"expected PTX output in {out_dir}"
    return "\n".join(path.read_text() for path in ptx_files)


def _fake_ptr(dtype):
    return make_ptr(dtype, 256, cute.AddressSpace.gmem, assumed_align=16)


def _score_cutlass_dtype(name: str):
    return {
        "float32": cutlass.Float32,
        "float16": cutlass.Float16,
        "bfloat16": cutlass.BFloat16,
    }[name]


@pytest.mark.parametrize("score_dtype", ["float32", "float16", "bfloat16"])
def test_warp_hist_topk_pass2_cs_ptx_and_compile_version(
    tmp_path: Path,
    score_dtype: str,
) -> None:
    """Pass 2 emits ld.global.cs while Pass 1 stays cached and live stores stay write-back."""
    assert mod._COMPILE_VERSION >= 2
    s_ty = _score_cutlass_dtype(score_dtype)
    p_scores = _fake_ptr(s_ty)
    p_i32 = _fake_ptr(cutlass.Int32)
    p_f32 = _fake_ptr(cutlass.Float32)
    i32 = cutlass.Int32(0)
    stream = cuda.CUstream(0)

    # 1. SplitCoarseHistKernel (Pass 1): must remain normal cached (zero ld.global.cs).
    p1_ptx = _compile_ptx(
        tmp_path,
        f"p1_{score_dtype}",
        SplitCoarseHistKernel(score_dtype, use_pdl=False),
        p_scores,
        p_i32,
        p_i32,
        i32,
        i32,
        i32,
        stream,
    )
    assert len(re.findall(r"\bld\.global\.cs\.", p1_ptx)) == 0
    assert len(re.findall(r"\bst\.global\.cs\.", p1_ptx)) == 0

    # 2. SplitFilterAndGatherKernel (Pass 2): must stream dead score loads with ld.global.cs.
    p2_ptx = _compile_ptx(
        tmp_path,
        f"p2_{score_dtype}",
        SplitFilterAndGatherKernel(2048, score_dtype, use_pdl=False),
        p_scores,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_f32,
        p_i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        stream,
    )
    assert len(re.findall(r"\bld\.global\.cs\.", p2_ptx)) >= 2
    assert len(re.findall(r"\bst\.global\.cs\.", p2_ptx)) == 0

    # 3. WarpHistTopkDsaSingleKernel: Pass-2 dead score loads stream while outputs stay write-back.
    single_ptx = _compile_ptx(
        tmp_path,
        f"single_{score_dtype}",
        WarpHistTopkDsaSingleKernel(2048, score_dtype, use_pdl=False),
        p_scores,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_f32,
        p_i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        stream,
    )
    assert len(re.findall(r"\bld\.global\.cs\.", single_ptx)) >= 2
    assert len(re.findall(r"\bst\.global\.cs\.", single_ptx)) == 0


def _audit_obj_sass(
    cuobjdump: str, obj_path: Path, tmp_path: Path
) -> dict[str, object]:
    from tests.experimental.b12x.test_sm120_decode_pdl import _extract_em_cuda_cubins

    cubins = _extract_em_cuda_cubins(obj_path)
    assert cubins, f"no EM_CUDA cubin found in {obj_path}"
    tmp_path.mkdir(parents=True, exist_ok=True)
    cubin_path = tmp_path / (obj_path.stem + ".cubin")
    cubin_path.write_bytes(cubins[0])
    res = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
    )
    sass = subprocess.check_output(
        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
    )
    fn_match = re.search(r"Function\s+([^\s:]+)", res)
    reg = max((int(m) for m in re.findall(r"REG:(\d+)", res)), default=0)
    stack = max((int(m) for m in re.findall(r"STACK:(\d+)", res)), default=0)
    opcodes = [
        m.group(1)
        for line in sass.splitlines()
        if (m := re.search(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", line))
    ]
    return {
        "fn": fn_match.group(1) if fn_match else obj_path.stem,
        "reg": reg,
        "stack": stack,
        "ldg_ef": sum(op.startswith("LDG.E") and ".EF" in op for op in opcodes),
        "stg_ef": sum(op.startswith("STG.E") and ".EF" in op for op in opcodes),
    }


@pytest.mark.parametrize("score_dtype", ["float32", "float16", "bfloat16"])
def test_warp_hist_topk_pass2_cs_parity_and_cudagraph_cuda(score_dtype: str) -> None:
    """Pass-2 .cs streaming matches reference bit-for-bit across dtypes, edge values, and CUDA graphs."""
    from tests.experimental.b12x.conftest import require_b12x

    require_b12x()
    device_idx = torch.cuda.current_device()
    device = torch.device("cuda", device_idx)
    dtype = getattr(torch, score_dtype)
    batch, n_seq, topk, page_size = 4, 8192, 512, 64
    gen = torch.Generator(device=device).manual_seed(123)
    scores = torch.randn((batch, n_seq), dtype=dtype, device=device, generator=gen)
    # Exercise -0.0 / +0.0 / NaN / -inf / ties and total_valid <= topk row.
    scores[0, :16] = float("nan")
    scores[0, 16:32] = float("-inf")
    scores[0, 32:48] = -0.0
    scores[0, 48:64] = 0.0
    scores[1, :100] = 3.5
    seq_lens = torch.tensor(
        [n_seq, n_seq, 200, n_seq - 7], dtype=torch.int32, device=device
    )
    max_pages = (n_seq + page_size - 1) // page_size
    page_table = torch.arange(
        batch * max_pages, dtype=torch.int32, device=device
    ).reshape(batch, max_pages)

    ref = warp_hist_topk_dsa_reference(
        scores.cpu(),
        seq_lens.cpu(),
        topk=topk,
        page_table=page_table.cpu(),
        page_size=page_size,
        emit_logical=True,
        emit_scores=True,
    )

    for num_splits in (1, 4):
        got = fused_radix_topk_page_gather(
            scores,
            seq_lens,
            topk=topk,
            page_table=page_table,
            page_size=page_size,
            emit_logical=True,
            emit_scores=True,
            num_splits=num_splits,
            use_pdl=False,
        )
        assert torch.equal(got.q2k_indices.cpu(), ref.q2k_indices)
        assert torch.equal(got.logical_indices.cpu(), ref.logical_indices)
        assert torch.equal(got.selected_counts.cpu(), ref.selected_counts)
        assert torch.equal(
            got.scores.cpu().view(torch.uint32), ref.scores.view(torch.uint32)
        )

    # CUDA graph capture + replay on split mode.
    handle = compile_warp_hist_topk_dsa(
        device_idx,
        topk,
        score_dtype=score_dtype,  # type: ignore[arg-type]
        has_page_table=True,
        emit_logical=True,
        emit_scores=True,
        split_mode=True,
        use_pdl=False,
    )
    outs = allocate_warp_hist_topk_outputs(
        batch, topk, device=device, emit_logical=True, emit_scores=True
    )
    ws = allocate_warp_hist_topk_workspace(batch, topk, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        handle.run(
            scores,
            seq_lens,
            page_table=page_table,
            page_size=page_size,
            outputs=outs,
            workspace=ws,
            num_splits=4,
        )
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        handle.run(
            scores,
            seq_lens,
            page_table=page_table,
            page_size=page_size,
            outputs=outs,
            workspace=ws,
            num_splits=4,
        )
    with torch.cuda.stream(stream):
        outs.q2k_indices.fill_(-9)
        outs.logical_indices.fill_(-9)
        outs.scores.fill_(float("nan"))
        outs.selected_counts.zero_()
        graph.replay()
    stream.synchronize()
    assert torch.equal(outs.q2k_indices.cpu(), ref.q2k_indices)
    assert torch.equal(outs.logical_indices.cpu(), ref.logical_indices)
    assert torch.equal(outs.selected_counts.cpu(), ref.selected_counts)
    assert torch.equal(
        outs.scores.cpu().view(torch.uint32), ref.scores.view(torch.uint32)
    )


def test_warp_hist_topk_pass2_cs_cubin_sass_and_zero_stack_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compiled cubins emit LDG.E*.EF on Pass-2 kernels only, with STACK:0 and STG.EF:0."""
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import _find_cuobjdump

    require_b12x()
    device_idx = torch.cuda.current_device()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump unavailable")

    # Audit Phase 1 (cached), Phase 2 (.cs), and Single (.cs) in isolated cache dirs.
    for label, split_mode, expected_objs in (
        ("single", False, 1),
        ("split", True, 2),
    ):
        cache_dir = tmp_path / f"cache_{label}"
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
        clear_compile_cache()
        mod._compile_single_cached.cache_clear()
        mod._compile_split_phase1_cached.cache_clear()
        mod._compile_split_phase2_cached.cache_clear()
        try:
            compile_warp_hist_topk_dsa(
                device_idx,
                2048,
                score_dtype="float32",
                has_page_table=True,
                emit_logical=True,
                emit_scores=False,
                split_mode=split_mode,
                use_pdl=False,
            )
            objs = sorted(cache_dir.rglob("*.o"))
            assert len(objs) == expected_objs, (
                f"{label}: expected {expected_objs} .o, got {objs}"
            )
            audits = [_audit_obj_sass(cuobjdump, obj, tmp_path / label) for obj in objs]
            for audit in audits:
                assert audit["stack"] == 0, audit
                assert audit["stg_ef"] == 0, audit
            if not split_mode:
                assert "WarpHistTopkDsaSingle" in str(audits[0]["fn"]), audits
                assert int(audits[0]["ldg_ef"]) >= 2, audits
            else:
                phase1 = [a for a in audits if "SplitCoarse" in str(a["fn"])]
                phase2 = [a for a in audits if "SplitFilter" in str(a["fn"])]
                assert len(phase1) == 1 and len(phase2) == 1, audits
                assert int(phase1[0]["ldg_ef"]) == 0, phase1
                assert int(phase2[0]["ldg_ef"]) >= 2, phase2
        finally:
            clear_compile_cache()
            mod._compile_single_cached.cache_clear()
            mod._compile_split_phase1_cached.cache_clear()
            mod._compile_split_phase2_cached.cache_clear()
