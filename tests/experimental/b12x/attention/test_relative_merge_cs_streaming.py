# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract, GPU parity, CUDAGraph, and SASS tests for ld.global.cs streaming in relative merge."""

from __future__ import annotations

import ast
import gc
import os
from pathlib import Path
import re
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DECODE_KERNEL_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "relative_decode"
    / "_kernel.py"
)
_DECODE_PREP_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "relative_decode"
    / "_preparation.py"
)
_PREFILL_KERNEL_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "relative_prefill"
    / "_kernel.py"
)
_PREFILL_PREP_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "relative_prefill"
    / "_preparation.py"
)
_HEAD_DIM = 128


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def _memory_imports(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "b12x._lib.intrinsics.memory"
        ):
            names.update(alias.name for alias in node.names)
    return names


def _call_counts(node: ast.AST) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
            counts[sub.func.id] = counts.get(sub.func.id, 0) + 1
    return counts


def _compile_version(path: Path) -> int:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_COMPILE_VERSION"
        ):
            val = ast.literal_eval(node.value)
            assert isinstance(val, int)
            return val
    raise AssertionError(f"_COMPILE_VERSION not found in {path}")


def _reference_relative_merge(
    o_part: torch.Tensor,
    lse_part: torch.Tensor,
    active_per_row: list[int],
    gate: torch.Tensor,
    sink: torch.Tensor,
    total_live: int,
) -> torch.Tensor:
    """FP32 reference for RelativeDecodeMergeKernel and RelativePrefillMergeKernel."""
    total_cap, num_heads, _, head_dim = o_part.shape
    out = torch.zeros(
        (total_cap, num_heads, head_dim), dtype=torch.bfloat16, device=o_part.device
    )
    for row in range(total_live):
        active = active_per_row[row]
        lse = lse_part[row, :, :active].to(torch.float32)  # [Hq, active]
        op = o_part[row, :, :active, :].to(torch.float32)  # [Hq, active, D]
        m = lse.amax(dim=-1, keepdim=True)  # [Hq, 1]
        finite = torch.isfinite(m) & torch.isfinite(lse)
        w = torch.where(finite, torch.exp(torch.where(finite, lse - m, 0.0)), 0.0)
        s = w.sum(dim=-1, keepdim=True)  # [Hq, 1]
        valid = torch.isfinite(m) & (s > 0.0)
        inv_s = torch.where(valid, 1.0 / torch.where(valid, s, 1.0), 0.0)
        lse_total = m + torch.log(torch.where(valid, s, 1.0))
        sink_row = row if sink.shape[0] > 1 else 0
        sink_val = sink[sink_row].to(torch.float32).unsqueeze(-1)
        sink_sig = torch.where(valid, torch.sigmoid(lse_total - sink_val), 0.0)
        acc = (w.unsqueeze(-1) * op).sum(dim=1)  # [Hq, D]
        g = torch.sigmoid(gate[row].to(torch.float32))
        out[row] = ((acc * inv_s) * g * sink_sig).to(torch.bfloat16)
    return out


def _decode_active_splits(
    start: int,
    qo_len: int,
    num_splits: int,
    min_tiles_per_split: int,
    *,
    is_window: bool,
    commit_ring: bool,
    page_or_window: int,
    window_left: int,
    stage_rows: int = 16,
) -> int:
    first_key = max(0, start - window_left) if is_window else 0
    tile_begin = first_key // stage_rows
    tile_end = (start + stage_rows - 1) // stage_rows
    num_hist_tiles = (
        (tile_end - tile_begin) if (start > first_key and tile_end > tile_begin) else 0
    )
    tile_end = tile_begin + num_hist_tiles
    ring_overlap = (
        is_window
        and commit_ring
        and num_hist_tiles > 0
        and (start + qo_len - tile_begin * stage_rows) > page_or_window
    )
    if num_hist_tiles <= 0:
        return 1
    split_tile_begin = (
        tile_begin + 1
        if (is_window and commit_ring and ring_overlap and num_hist_tiles > 1)
        else tile_begin
    )
    split_hist_tiles = tile_end - split_tile_begin
    tiles_per_split = max(
        (split_hist_tiles + num_splits - 1) // num_splits, min_tiles_per_split
    )
    return (split_hist_tiles + tiles_per_split - 1) // tiles_per_split


def _prefill_active_splits(
    length: int,
    qo_len: int,
    tok_loc: int,
    num_splits: int,
    min_stages_per_split: int,
    *,
    q_tile_tokens: int = 64,
    stage_rows: int = 64,
) -> int:
    start = length - qo_len
    q_tile_idx = tok_loc // q_tile_tokens
    q_tile_hi = min((q_tile_idx + 1) * q_tile_tokens, qo_len)
    max_key_excl = min(start + q_tile_hi, length)
    tile_end = (max_key_excl + stage_rows - 1) // stage_rows
    tiles_per_split = max(
        (tile_end + num_splits - 1) // num_splits, min_stages_per_split
    )
    return (tile_end + tiles_per_split - 1) // tiles_per_split


def test_relative_merge_cs_streaming_contract_and_compile_versions() -> None:
    """Verify ld_global_cs_v4_u32 streams mOPart in both merge kernels and bumps compile versions."""
    decode_tree = ast.parse(_DECODE_KERNEL_PATH.read_text(encoding="utf-8"))
    prefill_tree = ast.parse(_PREFILL_KERNEL_PATH.read_text(encoding="utf-8"))

    # 1. Both modules import shared ld_global_cs_v4_u32 + u32_as_f32 and drop ld_global_v4_f32.
    for path, tree in (
        (_DECODE_KERNEL_PATH, decode_tree),
        (_PREFILL_KERNEL_PATH, prefill_tree),
    ):
        imports = _memory_imports(tree)
        assert "ld_global_cs_v4_u32" in imports, path
        assert "u32_as_f32" in imports, path
        assert "ld_global_v4_f32" not in imports, path

    # 2. relative_decode: helper wraps ld_global_cs_v4_u32 + 4x u32_as_f32, and all 6 mOPart
    # load sites in RelativeDecodeMergeKernel.kernel call it while keeping mGate/mSink/mGated intact.
    helper_fn = next(
        (
            n
            for n in decode_tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_ld_global_cs_v4_f32"
        ),
        None,
    )
    assert helper_fn is not None
    helper_calls = _call_counts(helper_fn)
    assert helper_calls.get("ld_global_cs_v4_u32", 0) == 1
    assert helper_calls.get("u32_as_f32", 0) == 4

    decode_merge_cls = next(
        n
        for n in decode_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "RelativeDecodeMergeKernel"
    )
    decode_merge_kernel = next(
        n
        for n in decode_merge_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "kernel"
    )
    dm_calls = _call_counts(decode_merge_kernel)
    assert dm_calls.get("_ld_global_cs_v4_f32", 0) == 6
    assert dm_calls.get("ld_global_v4_f32", 0) == 0
    assert dm_calls.get("ld_global_nc_v2_u32", 0) == 1
    assert dm_calls.get("_load_sink_f32", 0) == 1
    assert dm_calls.get("st_global_v2_u32", 0) >= 1

    # 3. relative_prefill: _add_partial uses ld_global_cs_v4_u32 + 4x u32_as_f32, and
    # RelativePrefillMergeKernel.kernel calls _add_partial in both ragged and non-ragged loops.
    add_partial_fn = next(
        (
            n
            for n in prefill_tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_add_partial"
        ),
        None,
    )
    assert add_partial_fn is not None
    ap_calls = _call_counts(add_partial_fn)
    assert ap_calls.get("ld_global_cs_v4_u32", 0) == 1
    assert ap_calls.get("u32_as_f32", 0) == 4
    assert ap_calls.get("ld_global_v4_f32", 0) == 0

    prefill_merge_cls = next(
        n
        for n in prefill_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "RelativePrefillMergeKernel"
    )
    prefill_merge_kernel = next(
        n
        for n in prefill_merge_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "kernel"
    )
    pm_calls = _call_counts(prefill_merge_kernel)
    assert pm_calls.get("_add_partial", 0) == 2
    assert pm_calls.get("ld_global_v4_f32", 0) == 0
    assert pm_calls.get("ld_global_nc_v2_u32", 0) == 1
    assert pm_calls.get("ld_global_nc_u16_zext_u32", 0) == 1
    assert pm_calls.get("st_global_v2_u32", 0) >= 2

    # 4. Both preparation modules bumped _COMPILE_VERSION >= 11.
    assert _compile_version(_DECODE_PREP_PATH) >= 11
    assert _compile_version(_PREFILL_PREP_PATH) >= 11


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    (
        "starts_list",
        "qo_lens",
        "total_cap",
        "num_splits",
        "min_tiles",
        "is_window",
        "commit_ring",
        "page_or_window",
        "window_left",
        "per_row_sink",
    ),
    [
        # active <= 32: req0 active=22 (with WPR=4 hits 4-way unroll AND remainder loop), plus 2 padded rows
        ([704, 512], [1, 1], 4, 24, 2, False, False, 128, -1, False),
        # active > 32: req0 active=40 (hits else-branch loop), req1 active=36
        ([640, 576], [1, 1], 2, 48, 1, False, False, 128, -1, False),
        # windowed verify with ring commit and per-row sink (window_left + max_q_per_req <= page_or_window)
        ([2048, 1536], [4, 2], 8, 16, 2, True, True, 1024, 1020, True),
    ],
    ids=[
        "decode_active_le32_unroll_and_rem",
        "decode_active_gt32",
        "window_verify_ring",
    ],
)
@torch.inference_mode()
def test_relative_decode_merge_cs_streaming_gpu_parity_and_cudagraph(
    starts_list: list[int],
    qo_lens: list[int],
    total_cap: int,
    num_splits: int,
    min_tiles: int,
    is_window: bool,
    commit_ring: bool,
    page_or_window: int,
    window_left: int,
    per_row_sink: bool,
) -> None:
    """Verify RelativeDecodeMergeKernel FP32 parity, padded-row zeroing, and CUDAGraph replay."""
    from b12x._lib.compiler import run_compiled
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.attention._shared._relative_prep import kernel_operand
    from b12x.attention.relative_decode import _preparation as rd_prep
    from b12x.attention.relative_decode._tuning import (
        RelativeDecodeConfig,
        RelativeDecodeQuery,
    )
    from cutlass import Int32
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    device = torch.device(
        "cuda",
        torch.cuda.current_device() if device.index is None else device.index,
    )
    ordinal = device.index
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    num_q_heads = 24
    num_kv_heads = 4
    max_q_per_req = max(qo_lens)
    total_live = sum(qo_lens)

    query = RelativeDecodeQuery(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=_HEAD_DIM,
        is_window=is_window,
        commit_ring=commit_ring,
        page_or_window=page_or_window,
        window_left=window_left,
        rel_extent=1024,
        max_batch=len(starts_list),
        max_q_per_req=max_q_per_req,
        max_total_q=total_cap,
        sm_count=sm_count,
    )
    row_groups = (query.group_size * max_q_per_req + 15) // 16
    config = RelativeDecodeConfig(
        split_kv=True,
        max_splits=2,
        stage_rows=16,
        num_stages=4,
        num_consumer_warps=max(2, row_groups),
        min_tiles_per_split=min_tiles,
    )
    merge_prog = rd_prep.compile_relative_decode(
        tuple(sorted(query.__dict__.items())),
        dict(config.__dict__),
        ordinal,
    )["merge"]

    torch.manual_seed(20261229 + num_splits + total_cap + int(is_window))
    o_part = torch.empty(
        (total_cap, num_q_heads, num_splits, _HEAD_DIM),
        dtype=torch.float32,
        device=device,
    ).normal_(mean=0.0, std=0.25)
    lse_part = torch.empty(
        (total_cap, num_q_heads, num_splits), dtype=torch.float32, device=device
    ).normal_(mean=-0.25, std=1.1)
    # Exercise a -inf split in row 0 so the lv != -inf branch is tested.
    lse_part[0, 0, num_splits - 1] = float("-inf")
    starts = torch.tensor(starts_list, dtype=torch.int64, device=device)
    cu_list = [0]
    for ql in qo_lens:
        cu_list.append(cu_list[-1] + ql)
    cu_seqlens_q = torch.tensor(cu_list, dtype=torch.int32, device=device)
    gate = torch.empty(
        (total_cap, num_q_heads, _HEAD_DIM), dtype=torch.bfloat16, device=device
    ).normal_(mean=0.0, std=0.75)
    sink_rows = total_cap if per_row_sink else 1
    sink = torch.empty(
        (sink_rows, num_q_heads), dtype=torch.bfloat16, device=device
    ).normal_(mean=0.1, std=0.5)
    gated = torch.full(
        (total_cap, num_q_heads, _HEAD_DIM),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )

    def _launch(out_tensor: torch.Tensor) -> None:
        tensors = {
            "o_part": o_part,
            "lse_part": lse_part,
            "starts": starts,
            "cu_seqlens_q": cu_seqlens_q,
            "gate": gate,
            "sink": sink,
            "gated": out_tensor,
        }
        run_compiled(
            merge_prog,
            (
                *(
                    kernel_operand(tensors[name], dt, align)
                    for name, _, dt, align in rd_prep._MERGE_OPERANDS
                ),
                Int32(min_tiles),
                current_cuda_stream(),
            ),
        )

    _launch(gated)
    torch.cuda.synchronize(device)

    active_per_row: list[int] = []
    for start_val, ql in zip(starts_list, qo_lens, strict=True):
        act = _decode_active_splits(
            start_val,
            ql,
            num_splits,
            min_tiles,
            is_window=is_window,
            commit_ring=commit_ring,
            page_or_window=page_or_window,
            window_left=window_left,
        )
        active_per_row.extend([act] * ql)

    ref = _reference_relative_merge(
        o_part, lse_part, active_per_row, gate, sink, total_live
    )
    assert torch.isfinite(gated).all()
    if total_live < total_cap:
        assert torch.all(gated[total_live:] == 0)
    torch.testing.assert_close(gated, ref, atol=2e-2, rtol=2e-2)

    gated_g = torch.full_like(gated, float("nan"))
    _launch(gated_g)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(gated_g)
    gated_g.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(gated_g, gated)


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    (
        "lengths_list",
        "qo_lens",
        "total_cap",
        "num_splits",
        "min_stages",
        "per_row_sink",
    ),
    [
        ([8192, 4096], [128, 64], 208, 16, 4, False),
        ([16384], [256], 256, 16, 16, True),
    ],
    ids=["prefill_batched_padded_broadcast_sink", "prefill_long_ctx_per_row_sink"],
)
@torch.inference_mode()
def test_relative_prefill_merge_cs_streaming_gpu_parity_and_cudagraph(
    lengths_list: list[int],
    qo_lens: list[int],
    total_cap: int,
    num_splits: int,
    min_stages: int,
    per_row_sink: bool,
) -> None:
    """Verify RelativePrefillMergeKernel FP32 parity, padded-row zeroing, and CUDAGraph replay."""
    from cutlass import Int32
    from b12x._lib.compiler import run_compiled
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.attention._shared._relative_prep import kernel_operand
    from b12x.attention.relative_prefill import _preparation as rp_prep
    from b12x.attention.relative_prefill._tuning import (
        RelativePrefillConfig,
        RelativePrefillQuery,
    )
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    device = torch.device(
        "cuda",
        torch.cuda.current_device() if device.index is None else device.index,
    )
    ordinal = device.index
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    num_q_heads = 24
    total_live = sum(qo_lens)

    query = RelativePrefillQuery(
        num_q_heads=num_q_heads,
        num_kv_heads=8,
        head_dim=_HEAD_DIM,
        page_size=128,
        rel_extent=1024,
        max_batch=len(lengths_list),
        max_total_q=total_cap,
        sm_count=sm_count,
        window_left=-1,
    )
    config = RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=True,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=True,
        max_splits=2,
        min_stages_per_split=min_stages,
        q_in_smem=False,
    )
    merge_prog = rp_prep.compile_relative_prefill(
        tuple(sorted(query.__dict__.items())),
        dict(config.__dict__),
        ordinal,
    )["merge"]

    torch.manual_seed(20261230 + num_splits + total_cap + min_stages)
    o_part = torch.empty(
        (total_cap, num_q_heads, num_splits, _HEAD_DIM),
        dtype=torch.float32,
        device=device,
    ).normal_(mean=0.0, std=0.25)
    lse_part = torch.empty(
        (total_cap, num_q_heads, num_splits), dtype=torch.float32, device=device
    ).normal_(mean=-0.25, std=1.1)
    lengths = torch.tensor(lengths_list, dtype=torch.int32, device=device)
    cu_list = [0]
    for ql in qo_lens:
        cu_list.append(cu_list[-1] + ql)
    cu_seqlens_q = torch.tensor(cu_list, dtype=torch.int32, device=device)
    gate = torch.empty(
        (total_cap, num_q_heads, _HEAD_DIM), dtype=torch.bfloat16, device=device
    ).normal_(mean=0.0, std=0.75)
    sink_rows = total_cap if per_row_sink else 1
    sink = torch.empty(
        (sink_rows, num_q_heads), dtype=torch.bfloat16, device=device
    ).normal_(mean=0.1, std=0.5)
    gated = torch.full(
        (total_cap, num_q_heads, _HEAD_DIM),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )

    def _launch(out_tensor: torch.Tensor) -> None:
        tensors = {
            "o_part": o_part,
            "lse_part": lse_part,
            "lengths": lengths,
            "cu_seqlens_q": cu_seqlens_q,
            "gate": gate,
            "sink": sink,
            "gated": out_tensor,
        }
        run_compiled(
            merge_prog,
            (
                *(
                    kernel_operand(tensors[name], dt, align)
                    for name, _, dt, align in rp_prep._MERGE_OPERANDS
                ),
                Int32(min_stages),
                current_cuda_stream(),
            ),
        )

    _launch(gated)
    torch.cuda.synchronize(device)

    active_per_row: list[int] = []
    for length_val, ql in zip(lengths_list, qo_lens, strict=True):
        for tok_loc in range(ql):
            active_per_row.append(
                _prefill_active_splits(length_val, ql, tok_loc, num_splits, min_stages)
            )

    ref = _reference_relative_merge(
        o_part, lse_part, active_per_row, gate, sink, total_live
    )
    assert torch.isfinite(gated).all()
    if total_live < total_cap:
        assert torch.all(gated[total_live:] == 0)
    torch.testing.assert_close(gated, ref, atol=2e-2, rtol=2e-2)

    gated_g = torch.full_like(gated, float("nan"))
    _launch(gated_g)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(gated_g)
    gated_g.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(gated_g, gated)


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@torch.inference_mode()
def test_relative_merge_cs_streaming_sass_and_resource_audit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify both relative merge cubins emit LDG.E*.EF with STACK:0 and bounded registers."""
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib import program_cache as b12x_prog_cache
    from b12x.attention.relative_decode import _preparation as rd_prep
    from b12x.attention.relative_decode._tuning import (
        RelativeDecodeConfig,
        RelativeDecodeQuery,
    )
    from b12x.attention.relative_prefill import _preparation as rp_prep
    from b12x.attention.relative_prefill._tuning import (
        RelativePrefillConfig,
        RelativePrefillQuery,
    )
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
    ordinal = device.index
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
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
        dq = RelativeDecodeQuery(
            num_q_heads=24,
            num_kv_heads=4,
            head_dim=_HEAD_DIM,
            is_window=False,
            commit_ring=False,
            page_or_window=128,
            window_left=-1,
            rel_extent=1024,
            max_batch=1,
            max_q_per_req=1,
            max_total_q=1,
            sm_count=sm_count,
        )
        dcfg = RelativeDecodeConfig(
            split_kv=True,
            max_splits=2,
            stage_rows=16,
            num_stages=4,
            num_consumer_warps=2,
            min_tiles_per_split=2,
        )
        rd_prep.compile_relative_decode(
            tuple(sorted(dq.__dict__.items())), dict(dcfg.__dict__), ordinal
        )

        pq = RelativePrefillQuery(
            num_q_heads=24,
            num_kv_heads=8,
            head_dim=_HEAD_DIM,
            page_size=128,
            rel_extent=1024,
            max_batch=1,
            max_total_q=256,
            sm_count=sm_count,
            window_left=-1,
        )
        pcfg = RelativePrefillConfig(
            q_tile_tokens=64,
            grouped=True,
            stage_rows=64,
            bn_sub=64,
            num_stages=3,
            split_kv=True,
            max_splits=2,
            min_stages_per_split=4,
            q_in_smem=False,
        )
        rp_prep.compile_relative_prefill(
            tuple(sorted(pq.__dict__.items())), dict(pcfg.__dict__), ordinal
        )

        seen: dict[str, tuple[int, int, int]] = {}
        for obj_path in sorted(compile_dir.rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                cubin_path = tmp_path / f"{obj_path.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                for kname in (
                    "RelativeDecodeMergeKernel",
                    "RelativePrefillMergeKernel",
                ):
                    if kname not in sass:
                        continue
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)],
                        text=True,
                    )
                    m_reg = re.search(r"REG:(\d+)", res)
                    m_stk = re.search(r"STACK:(\d+)", res)
                    assert m_reg is not None and int(m_reg.group(1)) <= 64, res
                    assert m_stk is not None and int(m_stk.group(1)) == 0, res
                    ldg_ef = len(re.findall(r"\bLDG\.E[^\n]*\.EF\b", sass))
                    seen[kname] = (int(m_reg.group(1)), int(m_stk.group(1)), ldg_ef)

        assert "RelativeDecodeMergeKernel" in seen, seen
        assert "RelativePrefillMergeKernel" in seen, seen
        assert seen["RelativeDecodeMergeKernel"][2] >= 6, seen
        assert seen["RelativePrefillMergeKernel"][2] >= 1, seen
    finally:
        gc.collect()
        b12x_compiler.clear_compile_cache()
        b12x_prog_cache.evict_unretained(frozenset())
