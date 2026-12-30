# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract, GPU parity, CUDAGraph, and SASS tests for ld.global.cs streaming in MLA merge."""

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
_MOD_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "_shared"
    / "mla"
    / "merge.py"
)
_HEAD_DIM = 512
_LOG2_E = 1.0 / math.log(2.0)


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def _reference_merge(
    tmp_output: torch.Tensor,
    tmp_lse: torch.Tensor,
    *,
    attn_sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for split-KV MLA merge (with optional attention sink)."""
    lse_f32 = tmp_lse.to(torch.float32)
    out_f32 = tmp_output.to(torch.float32)
    if attn_sink is not None:
        sink_lse = attn_sink.to(torch.float32).view(1, -1, 1) * _LOG2_E
        max_lse = torch.maximum(lse_f32.amax(dim=2, keepdim=True), sink_lse)
        weights = torch.exp2(lse_f32 - max_lse)
        sink_w = torch.exp2(sink_lse - max_lse)
        denom = weights.sum(dim=2, keepdim=True) + sink_w
    else:
        max_lse = lse_f32.amax(dim=2, keepdim=True)
        weights = torch.exp2(lse_f32 - max_lse)
        denom = weights.sum(dim=2, keepdim=True)
    norm_w = weights / denom
    merged = (out_f32 * norm_w.unsqueeze(-1)).sum(dim=2)
    return merged.to(torch.bfloat16)


def test_mla_merge_cs_streaming_contract_and_compile_versions() -> None:
    """Verify shared ld_global_cs_v4_u32 on tmp_output, normal-cached tmp_lse, and bumped specs."""
    src = _MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 1. Uses shared ld_global_cs_v4_u32 and normal-cached ld_global_f32 from memory.py.
    mem_imports: set[str] = set()
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module == "b12x._lib.intrinsics.memory":
            mem_imports.update(alias.name for alias in n.names)
    assert "ld_global_cs_v4_u32" in mem_imports
    assert "ld_global_f32" in mem_imports
    assert "ld_global_v4_u32" not in mem_imports

    # 2. All 5 merge routines stream tmp_output (ld_global_cs_v4_u32) and keep tmp_lse cached (ld_global_f32).
    expected_counts = {
        "_merge_accumulate_pass": (0, 1),
        "_merge_split_partials": (1, 1),
        "_merge_split_partials_reg_direct": (1, 2),
        "_merge_split_partials_reg_direct_split_d": (1, 1),
        "_merge_split_partials_reg_direct_c1_fast": (1, 2),
    }
    for fn_name, (exp_f32, exp_v4) in expected_counts.items():
        fn = next(
            (
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == fn_name
            ),
            None,
        )
        assert fn is not None, f"Missing merge routine {fn_name}"
        lse_f32 = 0
        cs_v4 = 0
        legacy_v4 = 0
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                if n.func.id == "ld_global_f32":
                    lse_f32 += 1
                elif n.func.id == "ld_global_cs_v4_u32":
                    cs_v4 += 1
                elif n.func.id == "ld_global_v4_u32":
                    legacy_v4 += 1
        assert (lse_f32, cs_v4, legacy_v4) == (exp_f32, exp_v4, 0), (
            f"{fn_name}: got lse_f32={lse_f32}, cs_v4={cs_v4}, legacy_v4={legacy_v4}"
        )

    # 3. Both compile specs bumped to >= 15.
    found_vers: dict[str, int] = {}
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "from_key"
            and len(n.args) >= 2
            and isinstance(n.args[0], ast.Constant)
            and n.args[0].value in ("attention.mla.merge", "attention.mla.sink_merge")
        ):
            found_vers[n.args[0].value] = ast.literal_eval(n.args[1])
    assert found_vers.get("attention.mla.merge", 0) >= 15
    assert found_vers.get("attention.mla.sink_merge", 0) >= 15


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    ("rows", "heads", "chunks", "has_sink"),
    [
        (4, 128, 8, False),
        (16, 128, 4, False),
        (128, 128, 4, False),
        (16, 128, 8, False),
        (4, 128, 8, True),
        (16, 128, 4, True),
    ],
    ids=[
        "c1_fast",
        "reg_direct_split_d",
        "reg_direct_base",
        "legacy_smem",
        "sink_c1_fast",
        "sink_split_d",
    ],
)
@torch.inference_mode()
def test_mla_merge_cs_streaming_gpu_parity_and_cudagraph(
    rows: int,
    heads: int,
    chunks: int,
    has_sink: bool,
) -> None:
    """Verify FP32 reference parity and bit-exact CUDAGraph replay across all 4 merge paths."""
    import b12x.attention._shared.mla.merge as mla_merge
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    device = torch.device(
        "cuda",
        torch.cuda.current_device() if device.index is None else device.index,
    )
    torch.manual_seed(20261229 + rows + chunks + int(has_sink))

    storage = torch.empty(
        rows * heads * chunks * _HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    tmp_output = storage.as_strided(
        (rows, heads, chunks, _HEAD_DIM),
        (heads * _HEAD_DIM, _HEAD_DIM, rows * heads * _HEAD_DIM, 1),
    )
    tmp_output.normal_(mean=0.0, std=0.25)
    tmp_lse = torch.empty(
        (rows, heads, chunks), dtype=torch.float32, device=device
    ).normal_(mean=-0.25, std=1.1)
    num_chunks_ptr = torch.full((1,), chunks, dtype=torch.int32, device=device)
    attn_sink = (
        torch.empty((heads,), dtype=torch.float32, device=device).normal_(
            mean=0.1, std=0.5
        )
        if has_sink
        else None
    )
    output = torch.full(
        (rows, heads, _HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device
    )

    mla_merge.run_sparse_mla_split_decode_merge(
        tmp_output=tmp_output,
        tmp_lse=tmp_lse,
        num_chunks_ptr=num_chunks_ptr,
        num_chunks=chunks,
        output=output,
        attn_sink=attn_sink,
    )
    torch.cuda.synchronize(device)
    ref = _reference_merge(tmp_output, tmp_lse, attn_sink=attn_sink)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, ref, atol=2e-2, rtol=2e-2)

    # CUDAGraph capture & replay
    output_g = torch.full_like(output, float("nan"))
    mla_merge.run_sparse_mla_split_decode_merge(
        tmp_output=tmp_output,
        tmp_lse=tmp_lse,
        num_chunks_ptr=num_chunks_ptr,
        num_chunks=chunks,
        output=output_g,
        attn_sink=attn_sink,
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mla_merge.run_sparse_mla_split_decode_merge(
            tmp_output=tmp_output,
            tmp_lse=tmp_lse,
            num_chunks_ptr=num_chunks_ptr,
            num_chunks=chunks,
            output=output_g,
            attn_sink=attn_sink,
        )
    output_g.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(output_g, output)


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@torch.inference_mode()
def test_mla_merge_cs_streaming_sass_and_resource_audit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify all 4 merge cubins emit LDG.E*.EF with STACK:0 and no register regression."""
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib import program_cache as b12x_prog_cache
    import b12x.attention._shared.mla.merge as mla_merge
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
    b12x_compiler.clear_compile_cache()
    b12x_prog_cache.evict_unretained(frozenset())
    try:
        # Exercise all 4 distinct merge kernel specializations:
        # c1_fast, reg_direct_split_d, reg_direct_base, legacy_smem.
        for rows, chunks in ((4, 8), (16, 4), (128, 4), (16, 8)):
            storage = torch.zeros(
                rows * 128 * chunks * _HEAD_DIM, dtype=torch.bfloat16, device=device
            )
            tmp_output = storage.as_strided(
                (rows, 128, chunks, _HEAD_DIM),
                (128 * _HEAD_DIM, _HEAD_DIM, rows * 128 * _HEAD_DIM, 1),
            )
            tmp_lse = torch.zeros(
                (rows, 128, chunks), dtype=torch.float32, device=device
            )
            num_chunks_ptr = torch.full((1,), chunks, dtype=torch.int32, device=device)
            output = torch.empty(
                (rows, 128, _HEAD_DIM), dtype=torch.bfloat16, device=device
            )
            mla_merge.run_sparse_mla_split_decode_merge(
                tmp_output=tmp_output,
                tmp_lse=tmp_lse,
                num_chunks_ptr=num_chunks_ptr,
                num_chunks=chunks,
                output=output,
            )
            torch.cuda.synchronize(device)

        checked = 0
        for obj_path in sorted(compile_dir.rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                cubin_path = tmp_path / f"{obj_path.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                if "SparseMLASplitDecodeMergeKernel" not in sass:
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
                assert ldg_ef >= 2, (
                    f"Expected >=2 LDG.E*.EF streaming loads in {obj_path.name}, got {ldg_ef}"
                )
        assert checked == 4, f"Expected 4 distinct merge cubins, checked {checked}"
    finally:
        gc.collect()
        b12x_compiler.clear_compile_cache()
        b12x_prog_cache.evict_unretained(frozenset())
