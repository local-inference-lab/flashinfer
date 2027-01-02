# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract, PTX, GPU parity, CUDAGraph, and SASS tests for ld.global.cs streaming in DenseMlaMergeKernel."""

from __future__ import annotations

import ast
import gc
import math
import os
from pathlib import Path
import re
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_MERGE_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "dense_mla"
    / "_merge.py"
)
_KERNEL_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "dense_mla"
    / "_kernel.py"
)
_LN2 = math.log(2.0)


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def _reference_dense_mla_merge(
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    active_splits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for DenseMlaMergeKernel (base-2 partial LSE -> natural-log final LSE)."""
    lse = partial_lse[:, :, :active_splits].to(torch.float32)
    out = partial_output[:, :, :active_splits, :].to(torch.float32)
    max_lse = lse.amax(dim=2, keepdim=True)
    live = torch.isfinite(lse) & (lse != float("-inf"))
    safe_diff = torch.where(live, lse - max_lse, torch.full_like(lse, float("-inf")))
    weights = torch.where(live, torch.exp2(safe_diff), torch.zeros_like(lse))
    denom = weights.sum(dim=2, keepdim=True)
    has_live = denom > 0.0
    inv = torch.where(
        has_live,
        1.0 / torch.where(has_live, denom, torch.ones_like(denom)),
        torch.zeros_like(denom),
    )
    # Zero out inactive/poisoned partial rows before weighted reduction so NaN * 0 cannot propagate.
    safe_out = torch.where(live.unsqueeze(-1), out, torch.zeros_like(out))
    merged = ((safe_out * weights.unsqueeze(-1)).sum(dim=2) * inv).to(torch.bfloat16)
    final_lse = torch.where(
        has_live.squeeze(-1),
        (
            max_lse.squeeze(-1)
            + torch.log2(
                torch.where(has_live, denom, torch.ones_like(denom)).squeeze(-1)
            )
        )
        * _LN2,
        torch.full_like(max_lse.squeeze(-1), float("-inf")),
    )
    return merged, final_lse


def test_dense_mla_merge_cs_streaming_contract_and_compile_version() -> None:
    """Verify streaming .cs loads on partial_output, cached partial_lse, and bumped merge compile version."""
    merge_src = _MERGE_PATH.read_text(encoding="utf-8")
    merge_tree = ast.parse(merge_src)

    mem_imports: set[str] = set()
    for node in merge_tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "b12x._lib.intrinsics.memory"
        ):
            mem_imports.update(alias.name for alias in node.names)
    assert "ld_global_cs_v4_u32" in mem_imports
    assert "u32_as_f32" in mem_imports
    assert "ld_global_f32" in mem_imports
    assert "st_global_f32" in mem_imports
    assert "st_global_v2_u32" in mem_imports
    assert "ld_global_v2_u32" not in mem_imports
    assert "ld_global_v4_f32" not in mem_imports

    # Kernel keeps twice-read partial_lse on ld_global_f32 and streams partial_output via .cs helpers.
    cls_node = next(
        n
        for n in merge_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DenseMlaMergeKernel"
    )
    kernel_fn = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == "kernel"
    )
    counts = {
        "ld_global_f32": 0,
        "ld_global_cs_v4_u32": 0,
        "_ld_global_cs_v2_u32": 0,
        "ld_global_v2_u32": 0,
        "ld_global_v4_f32": 0,
    }
    for n in ast.walk(kernel_fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id in counts:
                counts[n.func.id] += 1
    assert counts == {
        "ld_global_f32": 2,
        "ld_global_cs_v4_u32": 1,
        "_ld_global_cs_v2_u32": 1,
        "ld_global_v2_u32": 0,
        "ld_global_v4_f32": 0,
    }, counts

    # KernelCompileSpec version for attention.dense_mla.merge bumped to >= 9.
    kernel_tree = ast.parse(_KERNEL_PATH.read_text(encoding="utf-8"))
    merge_ver = 0
    for n in ast.walk(kernel_tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "from_fields"
            and len(n.args) >= 2
            and isinstance(n.args[0], ast.Constant)
            and n.args[0].value == "attention.dense_mla.merge"
        ):
            merge_ver = ast.literal_eval(n.args[1])
    assert merge_ver >= 9


@pytest.mark.parametrize(
    ("partial_fp32", "value_dim"),
    [(False, 512), (True, 512), (True, 1024)],
)
def test_dense_mla_merge_emits_ld_global_cs_ptx(
    tmp_path: Path, partial_fp32: bool, value_dim: int
) -> None:
    """Offline SM120 PTX emits ld.global.cs on partial_output and keeps partial_lse/output normal-cached."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from cutlass.cute.runtime import make_fake_tensor

    from b12x.attention.dense_mla._merge import DenseMlaMergeKernel

    rows, heads, splits = 16, 64, 8
    partial_dtype = cutlass.Float32 if partial_fp32 else cutlass.BFloat16
    partial_output = make_fake_tensor(
        partial_dtype,
        (rows, heads, splits, value_dim),
        (heads * splits * value_dim, splits * value_dim, value_dim, 1),
        assumed_align=16,
    )
    partial_lse = make_fake_tensor(
        cutlass.Float32,
        (rows, heads, splits),
        (heads * splits, splits, 1),
        assumed_align=4,
    )
    output = make_fake_tensor(
        cutlass.BFloat16,
        (rows, heads, value_dim),
        (heads * value_dim, value_dim, 1),
        assumed_align=16,
    )
    final_lse = make_fake_tensor(
        cutlass.Float32,
        (rows, heads),
        (heads, 1),
        assumed_align=4,
    )
    attn_sink = make_fake_tensor(cutlass.Float32, (heads,), (1,), assumed_align=4)
    out_dir = tmp_path / f"ptx_fp32_{int(partial_fp32)}_d{value_dim}"
    out_dir.mkdir(parents=True, exist_ok=True)
    kernel = DenseMlaMergeKernel(
        num_splits=splits, value_dim=value_dim, partial_fp32=partial_fp32
    )
    cute.compile(
        kernel,
        partial_output,
        partial_lse,
        output,
        final_lse,
        attn_sink,
        Int32(splits),
        cuda.CUstream(0),
        options=f"--keep-ptx --gpu-arch {os.environ.get('CUTE_DSL_ARCH', 'sm_120a')} --dump-dir {out_dir}",
    )
    ptx_files = sorted(out_dir.glob("*.ptx"))
    assert ptx_files
    ptx = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
    expected_ld = "ld.global.cs.v4.u32" if partial_fp32 else "ld.global.cs.v2.u32"
    assert expected_ld in ptx
    assert "ld.global.f32" in ptx
    assert "ld.global.cs.f32" not in ptx
    assert "st.global.cs." not in ptx


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    ("partial_fp32", "value_dim", "rows", "heads", "splits", "active_splits"),
    [
        (False, 512, 16, 64, 8, 8),
        (False, 512, 8, 128, 8, 6),
        (False, 1024, 8, 64, 8, 8),
        (True, 512, 16, 64, 8, 8),
        (True, 512, 8, 128, 8, 5),
        (True, 1024, 8, 64, 8, 8),
    ],
)
@torch.inference_mode()
def test_dense_mla_merge_cs_streaming_gpu_parity_and_cudagraph(
    partial_fp32: bool,
    value_dim: int,
    rows: int,
    heads: int,
    splits: int,
    active_splits: int,
) -> None:
    """Verify FP32 reference parity (including poisoned tail splits) and bit-exact CUDAGraph replay."""
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import Int32

    from b12x._lib.compiler import compile as b12x_compile, run_compiled
    from b12x.attention.dense_mla._kernel import _to_cute
    from b12x.attention.dense_mla._merge import DenseMlaMergeKernel
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    device = torch.device(
        "cuda",
        torch.cuda.current_device() if device.index is None else device.index,
    )
    torch.manual_seed(20261229 + rows + heads + value_dim + int(partial_fp32))

    p_dtype = torch.float32 if partial_fp32 else torch.bfloat16
    p_cute_dtype = cutlass.Float32 if partial_fp32 else cutlass.BFloat16
    partial_output = torch.empty(
        (rows, heads, splits, value_dim), dtype=p_dtype, device=device
    ).normal_(mean=0.0, std=0.25)
    partial_lse = torch.empty(
        (rows, heads, splits), dtype=torch.float32, device=device
    ).normal_(mean=-0.3, std=1.1)
    # Poison one live-range split with -inf LSE and NaN partial values to verify masked-skip behavior.
    if active_splits > 2:
        partial_lse[:, 0, active_splits - 1] = float("-inf")
        partial_output[:, 0, active_splits - 1, :] = float("nan")
    if active_splits < splits:
        partial_lse[:, :, active_splits:] = float("-inf")
        partial_output[:, :, active_splits:, :] = float("nan")

    output = torch.full(
        (rows, heads, value_dim), float("nan"), dtype=torch.bfloat16, device=device
    )
    final_lse = torch.full(
        (rows, heads), float("nan"), dtype=torch.float32, device=device
    )

    attn_sink = torch.zeros((heads,), dtype=torch.float32, device=device)

    def _make_args(out_t: torch.Tensor, lse_t: torch.Tensor):
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        return (
            _to_cute(partial_output, p_cute_dtype, align=16, dynamic_layout=True),
            _to_cute(partial_lse, cutlass.Float32, align=4, dynamic_layout=True),
            _to_cute(out_t, cutlass.BFloat16, align=16, dynamic_layout=True),
            _to_cute(lse_t, cutlass.Float32, align=4, dynamic_layout=True),
            _to_cute(attn_sink, cutlass.Float32, align=4, dynamic_layout=True),
            Int32(active_splits),
            stream,
        )

    entry = DenseMlaMergeKernel(
        num_splits=splits, value_dim=value_dim, partial_fp32=partial_fp32
    )
    with torch.cuda.device(device):
        compiled = b12x_compile(entry, *_make_args(output, final_lse))
        run_compiled(compiled, _make_args(output, final_lse))
    torch.cuda.synchronize(device)

    ref_out, ref_lse = _reference_dense_mla_merge(
        partial_output, partial_lse, active_splits
    )
    assert torch.isfinite(output).all()
    assert torch.isfinite(final_lse).all()
    torch.testing.assert_close(output, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(final_lse, ref_lse, atol=2e-3, rtol=2e-3)

    # CUDAGraph capture & replay
    out_g = torch.full_like(output, float("nan"))
    lse_g = torch.full_like(final_lse, float("nan"))
    with torch.cuda.device(device):
        run_compiled(compiled, _make_args(out_g, lse_g))
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_compiled(compiled, _make_args(out_g, lse_g))
        out_g.fill_(float("nan"))
        lse_g.fill_(float("nan"))
        graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(out_g, output)
    assert torch.equal(lse_g, final_lse)


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@torch.inference_mode()
def test_dense_mla_merge_cs_streaming_sass_and_resource_audit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify BF16 and FP32 DenseMlaMergeKernel cubins emit LDG.E*.EF with STACK:0 and no STG.EF."""
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import Int32

    from b12x._lib import compiler as b12x_compiler
    from b12x._lib import program_cache as b12x_prog_cache
    from b12x.attention.dense_mla._kernel import (
        _to_cute,
        clear_dense_mla_kernel_caches,
    )
    from b12x.attention.dense_mla._merge import DenseMlaMergeKernel
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    device = require_b12x()
    device = torch.device(
        "cuda",
        torch.cuda.current_device() if device.index is None else device.index,
    )
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    compile_dir = tmp_path / "compile"
    compile_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(compile_dir))

    gc.collect()
    clear_dense_mla_kernel_caches()
    b12x_compiler.clear_compile_cache()
    b12x_prog_cache.evict_unretained(frozenset())
    try:
        for partial_fp32, value_dim in ((False, 512), (True, 512), (True, 1024)):
            p_dtype = torch.float32 if partial_fp32 else torch.bfloat16
            p_cute = cutlass.Float32 if partial_fp32 else cutlass.BFloat16
            po = torch.zeros((8, 64, 8, value_dim), dtype=p_dtype, device=device)
            pl = torch.zeros((8, 64, 8), dtype=torch.float32, device=device)
            out = torch.empty((8, 64, value_dim), dtype=torch.bfloat16, device=device)
            fl = torch.empty((8, 64), dtype=torch.float32, device=device)
            stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
            attn_sink = torch.zeros((64,), dtype=torch.float32, device=device)
            args = (
                _to_cute(po, p_cute, align=16, dynamic_layout=True),
                _to_cute(pl, cutlass.Float32, align=4, dynamic_layout=True),
                _to_cute(out, cutlass.BFloat16, align=16, dynamic_layout=True),
                _to_cute(fl, cutlass.Float32, align=4, dynamic_layout=True),
                _to_cute(attn_sink, cutlass.Float32, align=4, dynamic_layout=True),
                Int32(8),
                stream,
            )
            entry = DenseMlaMergeKernel(
                num_splits=8, value_dim=value_dim, partial_fp32=partial_fp32
            )
            spec = b12x_compiler.KernelCompileSpec.from_key(
                "attention.dense_mla.merge.test_audit",
                1,
                (partial_fp32, value_dim),
            )
            with torch.cuda.device(device):
                compiled = b12x_compiler.compile(entry, *args, compile_spec=spec)
                b12x_compiler.run_compiled(compiled, args)
        torch.cuda.synchronize(device)

        checked = 0
        for obj_path in sorted(compile_dir.rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                cubin_path = tmp_path / f"{obj_path.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                if "DenseMlaMergeKernel" not in sass:
                    continue
                checked += 1
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
                m_reg = re.search(r"REG:(\d+)", res)
                m_stk = re.search(r"STACK:(\d+)", res)
                assert m_reg is not None and int(m_reg.group(1)) <= 64, res
                assert m_stk is not None and int(m_stk.group(1)) == 0, res
                ldg_ef = len(re.findall(r"\bLDG\.E[^\n]*\.EF\b", sass))
                stg_ef = len(re.findall(r"\bSTG\.E[^\n]*\.EF\b", sass))
                assert ldg_ef >= 1, (
                    f"Expected >=1 LDG.E*.EF streaming load in {obj_path.name}, got {ldg_ef}"
                )
                assert stg_ef == 0, (
                    f"Expected 0 STG.E*.EF streaming stores in {obj_path.name}, got {stg_ef}"
                )
        assert checked == 3, (
            f"Expected 3 distinct DenseMlaMergeKernel cubins, checked {checked}"
        )
    finally:
        gc.collect()
        clear_dense_mla_kernel_caches()
        b12x_compiler.clear_compile_cache()
        b12x_prog_cache.evict_unretained(frozenset())
