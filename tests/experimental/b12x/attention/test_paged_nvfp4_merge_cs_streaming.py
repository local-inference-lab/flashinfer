"""PTX, CUDA-graph parity, and SASS tests for paged_nvfp4 split-merge .cs streaming."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import from_dlpack, make_fake_tensor

from b12x._lib.compiler import (
    KernelCompileSpec,
    clear_compile_cache,
    launch as b12x_launch,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x.attention.paged_nvfp4 import _preparation as nvfp4_prep
from b12x.attention.paged_nvfp4._prefill_kernel import PagedNVFP4SplitMergeKernel
from b12x.testing.reference.helpers import require_b12x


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


def _to_cute(tensor: torch.Tensor, dtype, *, align: int = 16):
    ct = from_dlpack(tensor, assumed_align=align)
    ct.element_type = dtype
    return ct


def _reference_split_merge(
    partial_o: torch.Tensor,
    partial_lse: torch.Tensor,
    qo_lens: list[int],
    splits_per_req: list[int],
) -> torch.Tensor:
    total_q = sum(qo_lens)
    heads = partial_o.shape[1]
    dim = partial_o.shape[2]
    out = torch.zeros(
        (total_q, heads, dim), dtype=torch.float32, device=partial_o.device
    )
    q_off = 0
    p_off = 0
    for qo, ns in zip(qo_lens, splits_per_req, strict=True):
        for ql in range(qo):
            row_base = p_off + ql * ns
            row_o = partial_o[row_base : row_base + ns].float()  # [ns, H, D]
            row_lse = partial_lse[row_base : row_base + ns].float()  # [ns, H]
            has_pos_inf = torch.isposinf(row_lse).any(dim=0)  # [H]
            finite_mask = torch.isfinite(row_lse)  # [ns, H]
            has_finite = finite_mask.any(dim=0) & ~has_pos_inf  # [H]
            safe_lse = torch.where(
                finite_mask, row_lse, torch.full_like(row_lse, -float("inf"))
            )
            max_lse = safe_lse.max(dim=0, keepdim=True).values
            weights = torch.where(
                finite_mask, torch.exp2(safe_lse - max_lse), torch.zeros_like(row_lse)
            )
            denom = weights.sum(dim=0, keepdim=True).clamp(min=1e-30)
            merged = (row_o * weights.unsqueeze(-1)).sum(dim=0) / denom.transpose(0, 1)
            merged = torch.where(
                has_finite.unsqueeze(-1), merged, torch.zeros_like(merged)
            )
            out[q_off + ql] = merged
        q_off += qo
        p_off += qo * ns
    return out


@pytest.mark.parametrize(
    ("head_dim_qk", "head_dim_vo"),
    [
        (128, 128),
        (256, 256),
        (512, 256),
        (512, 512),
    ],
)
def test_paged_nvfp4_split_merge_ptx_cs_streaming_and_compile_version(
    tmp_path: Path,
    head_dim_qk: int,
    head_dim_vo: int,
) -> None:
    assert nvfp4_prep._COMPILE_VERSION >= 15

    batch, total_q, heads, partial_cap = 4, 32, 32, 256
    d_chunks = head_dim_vo // 128
    m_partial_o = make_fake_tensor(
        cutlass.BFloat16,
        (partial_cap, heads, head_dim_vo),
        (heads * head_dim_vo, head_dim_vo, 1),
        assumed_align=16,
    )
    m_partial_lse = make_fake_tensor(
        cutlass.Float32,
        (partial_cap, heads),
        (heads, 1),
        assumed_align=4,
    )
    m_seqlens = make_fake_tensor(cutlass.Int32, (batch,), (1,), assumed_align=4)
    m_cu_seqlens_q = make_fake_tensor(
        cutlass.Int32, (batch + 1,), (1,), assumed_align=4
    )
    m_o = make_fake_tensor(
        cutlass.BFloat16,
        (total_q, heads, head_dim_vo),
        (heads * head_dim_vo, head_dim_vo, 1),
        assumed_align=16,
    )
    kernel = PagedNVFP4SplitMergeKernel(
        group_size=4,
        window_left=-1,
        stage_rows=32,
        head_dim_qk=head_dim_qk,
        head_dim_vo=head_dim_vo,
    )
    ptx = _compile_ptx(
        tmp_path,
        f"split_merge_{head_dim_qk}_{head_dim_vo}",
        kernel,
        m_partial_o,
        m_partial_lse,
        m_seqlens,
        m_cu_seqlens_q,
        m_o,
        cutlass.Int32(64),
        cutlass.Int32(partial_cap),
        cutlass.Int32(1),
        cuda.CUstream(0),
    )

    cs_v2_loads = re.findall(r"ld\.global\.cs\.v2\.u32", ptx)
    assert len(cs_v2_loads) >= 2 * d_chunks, (len(cs_v2_loads), d_chunks)
    assert "ld.global.nc.v2.u32" not in ptx
    assert "st.global.cs" not in ptx
    assert "st.global.v2.u32" in ptx
    # Scalar mPartialLSE loads remain normal cached (no .cs modifier).
    assert not re.search(r"ld\.global\.cs\.(?:f32|b32|u32)", ptx)


@pytest.mark.parametrize(
    ("head_dim_qk", "head_dim_vo"),
    [
        (128, 128),
        (256, 256),
        (512, 512),
    ],
)
def test_paged_nvfp4_split_merge_cuda_graph_parity(
    head_dim_qk: int,
    head_dim_vo: int,
) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261229 + head_dim_qk + head_dim_vo)

    qo_lens = [1, 3, 2, 2]
    splits_per_req = [1, 8, 4, 3]
    stage_rows = 32
    heads = 16
    total_q = sum(qo_lens)
    max_splits = max(splits_per_req)
    total_partials = sum(q * s for q, s in zip(qo_lens, splits_per_req, strict=True))
    partial_cap = total_q * max_splits
    work_slots = total_q * max_splits

    cu_q_vals = [0]
    for qo in qo_lens:
        cu_q_vals.append(cu_q_vals[-1] + qo)

    partial_o = (
        torch.randn(
            (partial_cap, heads, head_dim_vo), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    partial_lse = (
        torch.randn((partial_cap, heads), dtype=torch.float32, device=device) * 2.0
    )

    # Exercise edge states in request 1 (8 splits):
    # - row 0, head 0: leading -inf splits followed by finite splits
    # - row 1, head 1: all -inf splits -> zero output
    # - row 2, head 2: +inf sink split -> zero output
    req1_base = qo_lens[0] * splits_per_req[0]
    partial_lse[req1_base : req1_base + 3, 0] = -float("inf")
    partial_lse[req1_base + 8 : req1_base + 16, 1] = -float("inf")
    partial_lse[req1_base + 16 + 4, 2] = float("inf")

    seqlens = torch.tensor(
        [s * stage_rows for s in splits_per_req], dtype=torch.int32, device=device
    )
    cu_seqlens_q = torch.tensor(cu_q_vals, dtype=torch.int32, device=device)
    out = torch.full(
        (total_q, heads, head_dim_vo), float("nan"), dtype=torch.bfloat16, device=device
    )

    kernel = PagedNVFP4SplitMergeKernel(
        group_size=4,
        window_left=-1,
        stage_rows=stage_rows,
        head_dim_qk=head_dim_qk,
        head_dim_vo=head_dim_vo,
    )
    args = (
        _to_cute(partial_o, cutlass.BFloat16, align=16),
        _to_cute(partial_lse, cutlass.Float32, align=4),
        _to_cute(seqlens, cutlass.Int32, align=4),
        _to_cute(cu_seqlens_q, cutlass.Int32, align=4),
        _to_cute(out, cutlass.BFloat16, align=16),
        cutlass.Int32(work_slots),
        cutlass.Int32(partial_cap),
        cutlass.Int32(1),
    )
    spec = KernelCompileSpec.from_key(
        "test.paged_nvfp4.split_merge.cs_parity",
        nvfp4_prep._COMPILE_VERSION,
        (head_dim_qk, head_dim_vo, total_q, heads, partial_cap, total_partials),
        labels=(
            "head_dim_qk",
            "head_dim_vo",
            "total_q",
            "heads",
            "partial_cap",
            "total_partials",
        ),
    )

    def run_once() -> None:
        stream = current_cuda_stream(device)
        b12x_launch(
            kernel,
            compile_spec=spec,
            compile_args=(*args, stream),
            runtime_args=(*args, stream),
        )

    run_once()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_once()

    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)

    ref = _reference_split_merge(partial_o, partial_lse, qo_lens, splits_per_req)
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out.float(), ref, atol=1.5e-2, rtol=1.5e-2)
    # All -inf and +inf edge rows must produce exact zeros.
    assert torch.count_nonzero(out[qo_lens[0] + 1, 1]) == 0
    assert torch.count_nonzero(out[qo_lens[0] + 2, 2]) == 0


def test_paged_nvfp4_split_merge_cubin_sass_cs_and_zero_stack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    cache_dir = tmp_path / "b12x_paged_nvfp4_merge_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    clear_compile_cache()
    try:
        batch, qo, splits, heads, dim = 4, 8, 8, 32, 128
        total_q = batch * qo
        partial_cap = total_q * splits
        partial_o = torch.zeros(
            (partial_cap, heads, dim), dtype=torch.bfloat16, device=device
        )
        partial_lse = torch.zeros(
            (partial_cap, heads), dtype=torch.float32, device=device
        )
        seqlens = torch.full((batch,), splits * 32, dtype=torch.int32, device=device)
        cu_seqlens_q = torch.arange(
            0, (batch + 1) * qo, qo, dtype=torch.int32, device=device
        )
        out = torch.empty((total_q, heads, dim), dtype=torch.bfloat16, device=device)

        kernel = PagedNVFP4SplitMergeKernel(
            group_size=4,
            window_left=-1,
            stage_rows=32,
            head_dim_qk=dim,
            head_dim_vo=dim,
        )
        args = (
            _to_cute(partial_o, cutlass.BFloat16, align=16),
            _to_cute(partial_lse, cutlass.Float32, align=4),
            _to_cute(seqlens, cutlass.Int32, align=4),
            _to_cute(cu_seqlens_q, cutlass.Int32, align=4),
            _to_cute(out, cutlass.BFloat16, align=16),
            cutlass.Int32(partial_cap),
            cutlass.Int32(partial_cap),
            cutlass.Int32(1),
        )
        spec = KernelCompileSpec.from_key(
            "test.paged_nvfp4.split_merge.sass_audit",
            nvfp4_prep._COMPILE_VERSION,
            (batch, qo, splits, heads, dim),
            labels=("batch", "qo", "splits", "heads", "dim"),
        )
        stream = current_cuda_stream(device)
        b12x_launch(
            kernel,
            compile_spec=spec,
            compile_args=(*args, stream),
            runtime_args=(*args, stream),
        )
        torch.cuda.synchronize(device)
    finally:
        clear_compile_cache()

    obj_files = sorted(cache_dir.rglob("*.o"))
    assert len(obj_files) == 1, f"expected 1 compiled .o object, got {obj_files}"
    cubins = _extract_em_cuda_cubins(obj_files[0])
    assert cubins
    cubin_path = tmp_path / "paged_nvfp4_merge.cubin"
    cubin_path.write_bytes(cubins[0])

    res = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
    )
    sass = subprocess.check_output(
        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
    )
    stack = int(re.search(r"STACK:(\d+)", res).group(1))
    opcodes = [
        m.group(1)
        for line in sass.splitlines()
        if (m := re.search(r"\*/\s*([A-Z0-9_.]+)", line))
    ]
    ldg64_ef = sum(
        op.startswith("LDG.E") and ".64" in op and ".EF" in op for op in opcodes
    )
    ldg32_ef = sum(
        op.startswith("LDG.E") and ".64" not in op and ".128" not in op and ".EF" in op
        for op in opcodes
    )
    stg_ef = sum(op.startswith("STG.E") and ".EF" in op for op in opcodes)
    assert stack == 0, res
    assert ldg64_ef >= 2, f"expected >=2 64-bit LDG.E*.EF opcodes, got {ldg64_ef}"
    assert ldg32_ef == 0, f"expected 0 scalar LDG.E*.EF opcodes, got {ldg32_ef}"
    assert stg_ef == 0, f"expected 0 STG.E*.EF opcodes, got {stg_ef}"
