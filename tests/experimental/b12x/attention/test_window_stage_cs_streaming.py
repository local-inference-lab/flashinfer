# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract, exhaustive FP8 parity, CUDAGraph, and SASS tests for WindowStageKernel streaming."""

from __future__ import annotations

import ast
import gc
from pathlib import Path
import re
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_STAGE_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "_window_stage.py"
)
_CONTRACT_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "paged"
    / "_window_contract.py"
)


def test_window_stage_cs_streaming_contract_and_compile_version() -> None:
    """Verify streaming .cs loads, write-back ok/ov stores, SWAR NaN canonicalization, and spec v4."""
    src = _STAGE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    assert '"ld.global.cs.u32 $0, [$1];"' in src
    assert '"ld.global.cs.v2.u32 {$0, $1}, [$2];"' in src
    assert "st.global.cs" not in src

    contract_src = _CONTRACT_PATH.read_text(encoding="utf-8")
    assert re.search(r'"attention\.window_stage"\s*,\s*4\b', contract_src) is not None

    kernel_fn = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "WindowStageKernel":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                    kernel_fn = item
                    break
    assert kernel_fn is not None
    calls = [
        c.func.id
        for c in ast.walk(kernel_fn)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
    ]
    assert calls.count("_ld_global_cs_u32") == 2
    assert calls.count("_ld_global_cs_v2_u32") == 4
    assert not any("st_global_cs" in name for name in calls)

    # Verify the SWAR E4M3FN -NaN (0xff -> 0x7f) canonicalization across all 256 byte values in all 4 lanes.
    for lane in range(4):
        for byte_val in range(256):
            other = 0xFFFFFFFF & ~(0xFF << (8 * lane))
            word = other | (byte_val << (8 * lane))
            m = word & (word >> 1)
            m = m & (m >> 2)
            m = m & (m >> 4)
            out = word ^ ((m & 0x01010101) << 7)
            got = (out >> (8 * lane)) & 0xFF
            exp = 0x7F if byte_val == 0xFF else byte_val
            assert got == exp


@torch.no_grad()
def test_window_stage_fp8_all_256_bytes_bit_exact_cuda() -> None:
    """Verify all 256 E4M3FN byte values (including -0.0 and 0xff -NaN) match reference bitwise."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x.attention.paged import compile_window_stage, run_window_stage
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.attention.test_window_stage import (
        _reference_window_stage,
    )

    device = require_b12x()
    hk = (
        torch.arange(256, dtype=torch.uint8, device=device)
        .view(1, 2, 1, 128)
        .view(torch.float8_e4m3fn)
    )
    hv = (
        torch.arange(255, -1, -1, dtype=torch.uint8, device=device)
        .view(1, 2, 1, 128)
        .view(torch.float8_e4m3fn)
    )
    key = torch.zeros((2, 1, 128), dtype=torch.bfloat16, device=device)
    value = torch.zeros((2, 1, 128), dtype=torch.bfloat16, device=device)
    ok = torch.full((1, 2, 1, 128), 0x55, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    ov = torch.full_like(ok.view(torch.uint8), 0xAA).view(torch.float8_e4m3fn)
    starts = torch.tensor([10], dtype=torch.int64, device=device)
    states = torch.tensor([0], dtype=torch.int64, device=device)
    offsets = torch.tensor([0], dtype=torch.int32, device=device)
    lengths = torch.tensor([1], dtype=torch.int32, device=device)
    counts = torch.tensor([1], dtype=torch.int32, device=device)

    dev_idx = torch.cuda.current_device() if device.index is None else device.index
    program = compile_window_stage(
        heads=1,
        dim=128,
        capacity=2,
        window=2,
        history_dtype="float8_e4m3fn",
        first_position=0,
        device_ordinal=dev_idx,
    )
    run_window_stage(
        program,
        (hk, hv, key, value, ok, ov, starts, states, offsets, lengths, counts),
        history_dtype="float8_e4m3fn",
    )
    torch.cuda.synchronize(device)

    ref_k, ref_v = _reference_window_stage(
        hk,
        hv,
        key,
        value,
        starts,
        states,
        offsets,
        lengths,
        counts,
        capacity=2,
        window=2,
        first_position=0,
        lookback=2,
    )
    assert torch.equal(ok.view(torch.uint8), ref_k.view(torch.uint8))
    assert torch.equal(ov.view(torch.uint8), ref_v.view(torch.uint8))


@pytest.mark.parametrize("history_dtype", ["float8_e4m3fn", "bfloat16"])
@torch.no_grad()
def test_window_stage_vector_unaligned_fallback_and_cudagraph_cuda(
    history_dtype: str,
) -> None:
    """Verify aligned vectorized .cs path, unaligned stride fallback, and CUDAGraph replay match bitwise."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x.attention.paged import compile_window_stage, run_window_stage
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.attention.test_window_stage import (
        _reference_window_stage,
    )

    device = require_b12x()
    torch.manual_seed(303)
    heads, dim = 2, 128
    window, capacity, lookback, first_position = 1152, 1160, 1024, 5
    num_states = 4
    hist_dt = (
        torch.float8_e4m3fn if history_dtype == "float8_e4m3fn" else torch.bfloat16
    )

    hk_aligned = (torch.randn(num_states, window, heads, dim, device=device) * 3.0).to(
        hist_dt
    )
    hv_aligned = (torch.randn(num_states, window, heads, dim, device=device) * 3.0).to(
        hist_dt
    )
    # Include extreme BF16 values (+/-1000, +/-inf) to test clamping parity.
    if history_dtype == "bfloat16":
        hk_aligned[0, 0, 0, :4] = torch.tensor(
            [-1000.0, 1000.0, float("-inf"), float("inf")],
            dtype=torch.bfloat16,
            device=device,
        )
    counts = torch.tensor([5, 4, 3, 4], dtype=torch.int32, device=device)
    offsets = torch.tensor([0, 5, 9, 12], dtype=torch.int32, device=device)
    lengths = torch.tensor([1, 1, 1, 0], dtype=torch.int32, device=device)
    starts = torch.tensor(
        [window + 300, 20, first_position + lookback, window + 50],
        dtype=torch.int64,
        device=device,
    )
    states = torch.tensor([0, 2, -1, 1], dtype=torch.int64, device=device)
    total_cand = int(counts.sum().item())
    key_aligned = (torch.randn(total_cand, heads, dim, device=device) * 3.0).bfloat16()
    val_aligned = (torch.randn(total_cand, heads, dim, device=device) * 3.0).bfloat16()
    key_aligned[0, 0, :4] = torch.tensor(
        [-900.0, 900.0, float("-inf"), float("inf")],
        dtype=torch.bfloat16,
        device=device,
    )

    # Construct an unaligned-stride view (dim+1 outer stride -> exercises scalar fallback on odd heads).
    hk_pad = torch.zeros(
        num_states, window, heads, dim + 1, dtype=hist_dt, device=device
    )
    hv_pad = torch.zeros_like(hk_pad)
    hk_pad[..., :dim].copy_(hk_aligned)
    hv_pad[..., :dim].copy_(hv_aligned)
    hk_unaligned = hk_pad[..., :dim]
    hv_unaligned = hv_pad[..., :dim]
    key_pad = torch.zeros(
        total_cand, heads, dim + 1, dtype=torch.bfloat16, device=device
    )
    val_pad = torch.zeros_like(key_pad)
    key_pad[..., :dim].copy_(key_aligned)
    val_pad[..., :dim].copy_(val_aligned)
    key_unaligned = key_pad[..., :dim]
    val_unaligned = val_pad[..., :dim]

    ok_vec = torch.full((4, capacity, heads, dim), 1.5, device=device).to(
        torch.float8_e4m3fn
    )
    ov_vec = torch.full_like(ok_vec.float(), -2.5).to(torch.float8_e4m3fn)
    ok_fb = ok_vec.clone()
    ov_fb = ov_vec.clone()

    dev_idx = torch.cuda.current_device() if device.index is None else device.index
    program = compile_window_stage(
        heads=heads,
        dim=dim,
        capacity=capacity,
        window=window,
        history_dtype=history_dtype,
        first_position=first_position,
        device_ordinal=dev_idx,
        lookback=lookback,
    )
    # Warmup and CUDAGraph capture on aligned path
    run_window_stage(
        program,
        (
            hk_aligned,
            hv_aligned,
            key_aligned,
            val_aligned,
            ok_vec,
            ov_vec,
            starts,
            states,
            offsets,
            lengths,
            counts,
        ),
        history_dtype=history_dtype,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_window_stage(
            program,
            (
                hk_aligned,
                hv_aligned,
                key_aligned,
                val_aligned,
                ok_vec,
                ov_vec,
                starts,
                states,
                offsets,
                lengths,
                counts,
            ),
            history_dtype=history_dtype,
        )
    ok_vec.fill_(float("nan"))
    ov_vec.fill_(float("nan"))
    graph.replay()
    run_window_stage(
        program,
        (
            hk_unaligned,
            hv_unaligned,
            key_unaligned,
            val_unaligned,
            ok_fb,
            ov_fb,
            starts,
            states,
            offsets,
            lengths,
            counts,
        ),
        history_dtype=history_dtype,
    )
    torch.cuda.synchronize(device)
    graph.reset()

    ref_k, ref_v = _reference_window_stage(
        hk_aligned,
        hv_aligned,
        key_aligned,
        val_aligned,
        starts,
        states,
        offsets,
        lengths,
        counts,
        capacity=capacity,
        window=window,
        first_position=first_position,
        lookback=lookback,
    )
    assert torch.equal(ok_vec.view(torch.uint8), ref_k.view(torch.uint8))
    assert torch.equal(ov_vec.view(torch.uint8), ref_v.view(torch.uint8))
    assert torch.equal(ok_vec.view(torch.uint8), ok_fb.view(torch.uint8))
    assert torch.equal(ov_vec.view(torch.uint8), ov_fb.view(torch.uint8))


@torch.no_grad()
def test_window_stage_cs_streaming_sass_and_resource_audit_cuda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify FP8 and BF16 WindowStageKernel cubins emit LDG.E*.EF, zero STG.EF, STACK:0, and REG<=32."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib import program_cache as b12x_prog_cache
    from b12x.attention.paged import compile_window_stage
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    device = require_b12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    dev_idx = torch.cuda.current_device() if device.index is None else device.index
    compile_dir = tmp_path / "compile"
    compile_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(compile_dir))

    gc.collect()
    b12x_compiler.clear_compile_cache()
    b12x_prog_cache.evict_unretained(frozenset())
    try:
        for hdt, min_ldg64 in (("float8_e4m3fn", 2), ("bfloat16", 4)):
            sub_dir = compile_dir / hdt
            sub_dir.mkdir()
            monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(sub_dir))
            b12x_compiler.clear_compile_cache()
            compile_window_stage(
                heads=4,
                dim=128,
                capacity=1160,
                window=1152,
                history_dtype=hdt,
                first_position=0,
                device_ordinal=dev_idx,
            )
            checked = 0
            for obj_path in sorted(sub_dir.rglob("*.o")):
                for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                    cp = tmp_path / f"{hdt}_{obj_path.stem}_{idx}.cubin"
                    cp.write_bytes(cubin)
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cp)], text=True
                    )
                    if "WindowStageKernel" not in sass:
                        continue
                    checked += 1
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cp)], text=True
                    )
                    m_reg = re.search(r"REG:(\d+)", res)
                    m_stk = re.search(r"STACK:(\d+)", res)
                    assert m_reg is not None and int(m_reg.group(1)) <= 32, res
                    assert m_stk is not None and int(m_stk.group(1)) == 0, res
                    opcodes = re.findall(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", sass)
                    ldg_ef = sum(
                        1 for op in opcodes if op.startswith("LDG.") and ".EF" in op
                    )
                    ldg_64 = sum(
                        1 for op in opcodes if op.startswith("LDG.") and ".64" in op
                    )
                    stg_ef = sum(
                        1 for op in opcodes if op.startswith("STG.") and ".EF" in op
                    )
                    assert ldg_ef >= 4, f"{hdt}: expected >=4 LDG.E*.EF, got {ldg_ef}"
                    assert ldg_64 >= min_ldg64, (
                        f"{hdt}: expected >={min_ldg64} LDG.E*.64, got {ldg_64}"
                    )
                    assert stg_ef == 0, f"{hdt}: expected 0 STG.E*.EF, got {stg_ef}"
            assert checked == 1, (
                f"{hdt}: expected 1 WindowStageKernel cubin, checked {checked}"
            )
    finally:
        gc.collect()
        b12x_compiler.clear_compile_cache()
        b12x_prog_cache.evict_unretained(frozenset())
