"""PTX, CUDA-graph parity, and SASS tests for paged merge L2::evict_first streaming."""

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
from cutlass.cute.runtime import from_dlpack, make_fake_tensor

from b12x._lib.compiler import (
    KernelCompileSpec,
    clear_compile_cache,
    launch as b12x_launch,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x.attention.paged.merge import (
    LagunaVerifierMergeKernel,
    PagedPersistentMergeKernel,
    default_paged_persistent_ctas,
)
from b12x.testing.reference.helpers import require_b12x

from .test_attention_paged_merge import _merge_reference_base2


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


def test_paged_persistent_merge_ptx_evict_first_loads_and_normal_stores(
    tmp_path: Path,
) -> None:
    rows, splits, heads, dim = 64, 8, 32, 128
    partial_rows = rows * splits
    mv_partial = make_fake_tensor(
        cutlass.BFloat16,
        (partial_rows, heads, dim),
        (heads * dim, dim, 1),
        assumed_align=16,
    )
    mlse_partial = make_fake_tensor(
        cutlass.Float32,
        (partial_rows, heads),
        (heads, 1),
        assumed_align=4,
    )
    merge_indptr = make_fake_tensor(cutlass.Int32, (rows + 1,), (1,), assumed_align=4)
    cache_seqlens = make_fake_tensor(cutlass.Int32, (rows,), (1,), assumed_align=4)
    kv_chunk_size_ptr = make_fake_tensor(cutlass.Int32, (1,), (1,), assumed_align=4)
    mo = make_fake_tensor(
        cutlass.BFloat16,
        (rows, heads, dim),
        (heads * dim, dim, 1),
        assumed_align=16,
    )
    mlse = make_fake_tensor(cutlass.Float32, (heads, rows), (rows, 1), assumed_align=4)
    total_rows_ptr = make_fake_tensor(cutlass.Int32, (1,), (1,), assumed_align=4)
    kernel = PagedPersistentMergeKernel(
        cutlass.BFloat16,
        cutlass.BFloat16,
        head_dim=dim,
        vec_size=8,
        bdx=16,
        bdy=8,
        persistent_ctas=144,
        allow_finite_states=True,
    )
    ptx = _compile_ptx(
        tmp_path,
        "paged_persistent_merge",
        kernel,
        mv_partial,
        mlse_partial,
        merge_indptr,
        cache_seqlens,
        kv_chunk_size_ptr,
        mo,
        mlse,
        total_rows_ptr,
        cuda.CUstream(0),
    )
    assert "createpolicy.fractional.L2::evict_first.b64" in ptx
    assert "cp.async.cg.shared.global.L2::cache_hint" in ptx
    assert "ld.global.cs" not in ptx
    assert "st.global.cs" not in ptx


def test_laguna_verifier_merge_ptx_evict_first_loads_and_normal_stores(
    tmp_path: Path,
) -> None:
    rows, chunks, heads, dim = 16, 16, 24, 128
    partial_rows = rows * chunks
    mv_partial = make_fake_tensor(
        cutlass.BFloat16,
        (partial_rows, heads, dim),
        (heads * dim, dim, 1),
        assumed_align=16,
    )
    mlse_partial = make_fake_tensor(
        cutlass.Float32,
        (partial_rows, heads),
        (heads, 1),
        assumed_align=4,
    )
    cache_seqlens = make_fake_tensor(cutlass.Int32, (rows // 8,), (1,), assumed_align=4)
    mo = make_fake_tensor(
        cutlass.BFloat16,
        (rows, heads, dim),
        (heads * dim, dim, 1),
        assumed_align=16,
    )
    mlse = make_fake_tensor(cutlass.Float32, (heads, rows), (rows, 1), assumed_align=4)
    kernel = LagunaVerifierMergeKernel(persistent_ctas=192)
    ptx = _compile_ptx(
        tmp_path,
        "laguna_verifier_merge",
        kernel,
        mv_partial,
        mlse_partial,
        cache_seqlens,
        mo,
        mlse,
        cuda.CUstream(0),
    )
    assert "createpolicy.fractional.L2::evict_first.b64" in ptx
    assert "cp.async.cg.shared.global.L2::cache_hint" in ptx
    assert "ld.global.cs" not in ptx
    assert "st.global.cs" not in ptx


@pytest.mark.parametrize(
    ("head_dim", "vec_size", "bdx", "bdy", "pair_bf16", "finite", "counts"),
    [
        (128, 8, 16, 8, False, False, [0, 1, 2, 8, 16]),
        (128, 8, 16, 8, False, True, [2, 4, 8, 16]),
        (256, 8, 32, 4, False, True, [1, 4, 8]),
        (128, 4, 32, 4, True, True, [1, 8, 12]),
    ],
)
def test_paged_merge_cuda_graph_parity(
    head_dim: int,
    vec_size: int,
    bdx: int,
    bdy: int,
    pair_bf16: bool,
    finite: bool,
    counts: list[int],
) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261229 + head_dim + vec_size)

    rows = len(counts)
    heads = 16
    indptr_vals = [0]
    for count in counts:
        indptr_vals.append(indptr_vals[-1] + count)
    total_partials = indptr_vals[-1]

    mv_partial = (
        torch.randn(
            (total_partials, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    mlse_partial = (
        torch.randn((total_partials, heads), dtype=torch.float32, device=device) * 2.0
    )
    merge_indptr = torch.tensor(indptr_vals, dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor(
        [max(count, 1) * 1024 for count in counts], dtype=torch.int32, device=device
    )
    kv_chunk_size_ptr = torch.tensor([1024], dtype=torch.int32, device=device)
    total_rows_ptr = torch.tensor([rows], dtype=torch.int32, device=device)
    mo = torch.full(
        (rows, heads, head_dim), float("nan"), dtype=torch.bfloat16, device=device
    )
    mlse = torch.full((heads, rows), float("nan"), dtype=torch.float32, device=device)

    ctas = default_paged_persistent_ctas(
        total_rows=rows, num_heads=heads, device=device
    )
    kernel = PagedPersistentMergeKernel(
        cutlass.BFloat16,
        cutlass.BFloat16,
        head_dim=head_dim,
        vec_size=vec_size,
        bdx=bdx,
        bdy=bdy,
        persistent_ctas=ctas,
        pair_bf16_partial_loads=pair_bf16,
        allow_finite_states=finite,
    )
    args = (
        _to_cute(mv_partial, cutlass.BFloat16, align=16),
        _to_cute(mlse_partial, cutlass.Float32, align=4),
        _to_cute(merge_indptr, cutlass.Int32, align=4),
        _to_cute(cache_seqlens, cutlass.Int32, align=4),
        _to_cute(kv_chunk_size_ptr, cutlass.Int32, align=4),
        _to_cute(mo, cutlass.BFloat16, align=16),
        _to_cute(mlse, cutlass.Float32, align=4),
        _to_cute(total_rows_ptr, cutlass.Int32, align=4),
    )
    spec = KernelCompileSpec.from_key(
        "test.paged.merge.evict_first",
        1,
        (
            head_dim,
            vec_size,
            bdx,
            bdy,
            pair_bf16,
            finite,
            rows,
            heads,
            total_partials,
            ctas,
        ),
        labels=(
            "head_dim",
            "vec_size",
            "bdx",
            "bdy",
            "pair_bf16",
            "finite",
            "rows",
            "heads",
            "total_partials",
            "ctas",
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

    mo.fill_(float("nan"))
    mlse.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)

    ref_o, ref_lse = _merge_reference_base2(mv_partial, mlse_partial, merge_indptr)
    torch.testing.assert_close(mo.float(), ref_o, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(mlse, ref_lse, atol=2e-3, rtol=2e-3, equal_nan=False)


def test_laguna_verifier_merge_cuda_graph_parity() -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261230)

    # 3 requests x 8 verify rows = 24 rows, covering 0, 1, and 6 active splits
    # (LagunaVerifierMergeKernel uses 64-token stage tiles capped at max_chunks).
    req_seqlens = [0, 64, 384]
    rows = len(req_seqlens) * 8
    heads = 24
    dim = 128
    max_chunks = 8

    mv_partial = (
        torch.randn(
            (rows * max_chunks, heads, dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    mlse_partial = (
        torch.randn((rows * max_chunks, heads), dtype=torch.float32, device=device)
        * 2.0
    )
    cache_seqlens = torch.tensor(req_seqlens, dtype=torch.int32, device=device)
    mo = torch.full(
        (rows, heads, dim), float("nan"), dtype=torch.bfloat16, device=device
    )
    mlse = torch.full((heads, rows), float("nan"), dtype=torch.float32, device=device)

    kernel = LagunaVerifierMergeKernel(persistent_ctas=rows * heads)
    args = (
        _to_cute(mv_partial, cutlass.BFloat16, align=16),
        _to_cute(mlse_partial, cutlass.Float32, align=4),
        _to_cute(cache_seqlens, cutlass.Int32, align=4),
        _to_cute(mo, cutlass.BFloat16, align=16),
        _to_cute(mlse, cutlass.Float32, align=4),
    )
    spec = KernelCompileSpec.from_key(
        "test.paged.laguna_verify_merge.evict_first",
        1,
        (rows, max_chunks, heads, dim),
        labels=("rows", "max_chunks", "heads", "dim"),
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

    mo.fill_(float("nan"))
    mlse.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)

    # Build equivalent indptr using LagunaVerifierMergeKernel's 64-token tiling.
    indptr = [0]
    packed_o = []
    packed_lse = []
    for row_idx in range(rows):
        req_len = req_seqlens[row_idx // 8]
        n_splits = min((req_len + 63) // 64, max_chunks) if req_len > 0 else 0
        start = row_idx * max_chunks
        packed_o.append(mv_partial[start : start + n_splits])
        packed_lse.append(mlse_partial[start : start + n_splits])
        indptr.append(indptr[-1] + n_splits)
    ref_o, ref_lse = _merge_reference_base2(
        torch.cat(packed_o, dim=0),
        torch.cat(packed_lse, dim=0),
        torch.tensor(indptr, dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(mo.float(), ref_o, atol=1.5e-2, rtol=1.5e-2)
    torch.testing.assert_close(mlse, ref_lse, atol=2e-3, rtol=2e-3, equal_nan=False)


def test_paged_merge_cubin_sass_evict_first_and_zero_stack(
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

    cache_dir = tmp_path / "b12x_paged_merge_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    clear_compile_cache()
    try:
        rows, splits, heads, dim = 64, 8, 32, 128
        partial_rows = rows * splits
        mv_partial = torch.zeros(
            (partial_rows, heads, dim), dtype=torch.bfloat16, device=device
        )
        mlse_partial = torch.zeros(
            (partial_rows, heads), dtype=torch.float32, device=device
        )
        merge_indptr = torch.arange(
            0, (rows + 1) * splits, splits, dtype=torch.int32, device=device
        )
        cache_seqlens = torch.full(
            (rows,), splits * 1024, dtype=torch.int32, device=device
        )
        kv_chunk_size_ptr = torch.tensor([1024], dtype=torch.int32, device=device)
        total_rows_ptr = torch.tensor([rows], dtype=torch.int32, device=device)
        mo = torch.empty((rows, heads, dim), dtype=torch.bfloat16, device=device)
        mlse = torch.empty((heads, rows), dtype=torch.float32, device=device)

        ctas = default_paged_persistent_ctas(
            total_rows=rows, num_heads=heads, device=device
        )
        kernel = PagedPersistentMergeKernel(
            cutlass.BFloat16,
            cutlass.BFloat16,
            head_dim=dim,
            vec_size=8,
            bdx=16,
            bdy=8,
            persistent_ctas=ctas,
            allow_finite_states=True,
        )
        args = (
            _to_cute(mv_partial, cutlass.BFloat16, align=16),
            _to_cute(mlse_partial, cutlass.Float32, align=4),
            _to_cute(merge_indptr, cutlass.Int32, align=4),
            _to_cute(cache_seqlens, cutlass.Int32, align=4),
            _to_cute(kv_chunk_size_ptr, cutlass.Int32, align=4),
            _to_cute(mo, cutlass.BFloat16, align=16),
            _to_cute(mlse, cutlass.Float32, align=4),
            _to_cute(total_rows_ptr, cutlass.Int32, align=4),
        )
        spec = KernelCompileSpec.from_key(
            "test.paged.merge.sass_audit",
            1,
            (rows, splits, heads, dim, ctas),
            labels=("rows", "splits", "heads", "dim", "ctas"),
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
    cubin_path = tmp_path / "paged_merge.cubin"
    cubin_path.write_bytes(cubins[0])

    res = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
    )
    sass = subprocess.check_output(
        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
    )
    stack = int(re.search(r"STACK:(\d+)", res).group(1))
    ldg_ef = sum("LDG.E" in line and ".EF" in line for line in sass.splitlines())
    stg_ef = sum("STG.E" in line and ".EF" in line for line in sass.splitlines())
    ldgsts_desc = sum(
        "LDGSTS" in line and "desc[" in line for line in sass.splitlines()
    )
    assert stack == 0
    assert ldgsts_desc > 0
    assert ldg_ef == 0
    assert stg_ef == 0
