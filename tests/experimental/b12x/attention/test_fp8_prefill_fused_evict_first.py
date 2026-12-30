# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract, GPU parity, CUDAGraph, and SASS tests for L2::evict_first in fp8_prefill_fused."""

from __future__ import annotations

import ast
import contextlib
import gc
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
    / "dsa_indexer"
    / "fp8_prefill_fused.py"
)


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def test_fp8_prefill_fused_evict_first_contract_and_compile_version():
    """Verify pure evict_first policy, 256B+evict_first helper safety, and compile version."""
    src = _MOD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 1. Pure policy helper uses createpolicy.fractional.L2::evict_first with
    # has_side_effects=False so LLVM/ptxas rematerializes it without extending live ranges.
    policy_fn = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "_create_l2_evict_first_policy_pure"
        ),
        None,
    )
    assert policy_fn is not None
    policy_asm = [
        n
        for n in ast.walk(policy_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "inline_asm"
    ]
    assert len(policy_asm) == 1
    assert "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;" in ast.literal_eval(
        policy_asm[0].args[2]
    )
    policy_side_kw = next(
        (kw for kw in policy_asm[0].keywords if kw.arg == "has_side_effects"), None
    )
    assert (
        policy_side_kw is not None and ast.literal_eval(policy_side_kw.value) is False
    )

    # 2. Helper masks smem_addr to 20 bits (err-715) and sets has_side_effects=True.
    helper_fn = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "_cp_async4_shared_global_l2_256b_l2hint"
        ),
        None,
    )
    assert helper_fn is not None
    asm_calls = [
        n
        for n in ast.walk(helper_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "inline_asm"
    ]
    assert len(asm_calls) == 1
    asm_str = ast.literal_eval(asm_calls[0].args[2])
    assert "and.b32 sm, $0, 0x000fffff;" in asm_str
    assert (
        "cp.async.cg.shared.global.L2::256B.L2::cache_hint [sm], [$1], 16, $2;"
        in asm_str
    )
    side_kw = next(
        (kw for kw in asm_calls[0].keywords if kw.arg == "has_side_effects"), None
    )
    assert side_kw is not None and ast.literal_eval(side_kw.value) is True
    policy_calls = [
        n
        for n in ast.walk(helper_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_create_l2_evict_first_policy_pure"
    ]
    assert len(policy_calls) == 1

    # 3. _issue_4page_step issues 5x L2::256B+evict_first loads (4x K + 1x 256B K scales).
    step_fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_issue_4page_step"
    )
    evict_calls = 0
    legacy_calls = 0
    for n in ast.walk(step_fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id == "_cp_async4_shared_global_l2_256b_l2hint":
                evict_calls += 1
            elif n.func.id == "cp_async4_shared_global_pred_l2_256b":
                legacy_calls += 1
    assert evict_calls == 5 and legacy_calls == 0

    # 4. Compile spec version bumped to >= 4.
    found_ver = None
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "from_key"
            and len(n.args) >= 2
            and isinstance(n.args[0], ast.Constant)
            and n.args[0].value == "attention.indexer.fp8_prefill_fused"
        ):
            found_ver = ast.literal_eval(n.args[1])
    assert isinstance(found_ver, int) and found_ver >= 4


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize(
    ("h", "m", "q_tile", "ctx", "topk", "sm_limit"),
    [
        (4, 16, 16, 4096, 2048, None),
        (16, 16, 16, 4096, 2048, None),
        (32, 16, 16, 4096, 2048, None),
        (4, 128, 32, 4096, 2048, None),
        (16, 64, 16, 4096, 2048, 40),
    ],
    ids=["h4_m16", "h16_m16", "h32_m16", "h4_m128_qt32", "h16_m64_40sm"],
)
def test_fp8_prefill_fused_evict_first_gpu_parity_and_cudagraph(
    h: int,
    m: int,
    q_tile: int,
    ctx: int,
    topk: int,
    sm_limit: int | None,
):
    """Verify FP32 reference top-k parity and CUDAGraph replay across single/multi Q-tiles."""
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.attention.dsa_indexer.fp8_prefill_fused import (
        fp8_prefill_fused_scratch_shapes,
        run_fp8_prefill_fused,
    )
    from b12x.attention.dsa_indexer.reference import paged_decode_logits_reference
    from tests.experimental.b12x.attention.test_fp8_prefill_fused_indexer import (
        _make_fp8_case,
    )
    from tests.experimental.b12x.conftest import require_b12x

    require_b12x()
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    if sm_limit is not None and sm_count < sm_limit:
        pytest.skip(f"device has fewer than {sm_limit} SMs")

    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m, h=h, ctx=ctx, seed=200 + h + m
    )
    dev = q_fp8.device

    scope = (
        limit_active_sm_count(sm_limit)
        if sm_limit is not None
        else contextlib.nullcontext()
    )
    with scope:
        carry_shape = fp8_prefill_fused_scratch_shapes(
            max_q_rows=m, num_heads=h, topk=topk, device=dev, q_tile=q_tile
        )
        carry = torch.empty(carry_shape, device=dev, dtype=torch.int64)
        out_idx = torch.full((m, topk), -999, device=dev, dtype=torch.int32)
        out_sc = torch.full((m, topk), float("nan"), device=dev, dtype=torch.float32)

        run_fp8_prefill_fused(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=k_cache,
            real_page_table=page_table,
            seqlens=seqlens,
            carry_pairs=carry,
            out_indices=out_idx,
            out_scores=out_sc,
            q_tile=q_tile,
            topk=topk,
        )
        torch.cuda.synchronize(dev)

        ref_logits = paged_decode_logits_reference(
            q_fp8=q_fp8,
            weights=weights.to(torch.float32),
            index_k_cache=k_cache,
            real_page_table=page_table[:1].contiguous(),
            query_row_to_batch=torch.zeros(m, device=dev, dtype=torch.int32),
            seqlens_per_query=seqlens,
            page_size=64,
        )
        ref_vals, _ = torch.topk(ref_logits, k=topk, dim=1, largest=True, sorted=True)
        assert (out_idx >= 0).all() and (out_idx < ctx).all()
        assert torch.isfinite(out_sc).all()
        gathered = torch.gather(ref_logits, 1, out_idx.to(torch.int64))
        got_sorted = torch.sort(gathered, dim=-1, descending=True).values
        torch.testing.assert_close(got_sorted, ref_vals, rtol=1e-2, atol=1e-2)

        # CUDAGraph capture & replay
        out_idx_g = torch.full((m, topk), -999, device=dev, dtype=torch.int32)
        out_sc_g = torch.full((m, topk), float("nan"), device=dev, dtype=torch.float32)
        run_fp8_prefill_fused(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=k_cache,
            real_page_table=page_table,
            seqlens=seqlens,
            carry_pairs=carry,
            out_indices=out_idx_g,
            out_scores=out_sc_g,
            q_tile=q_tile,
            topk=topk,
        )
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_fp8_prefill_fused(
                q_fp8=q_fp8,
                weights=weights,
                index_k_cache=k_cache,
                real_page_table=page_table,
                seqlens=seqlens,
                carry_pairs=carry,
                out_indices=out_idx_g,
                out_scores=out_sc_g,
                q_tile=q_tile,
                topk=topk,
            )
        out_idx_g.fill_(-999)
        out_sc_g.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(dev)
        assert torch.equal(out_idx_g, out_idx)
        assert torch.equal(out_sc_g, out_sc)


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_fp8_prefill_fused_evict_first_sass_and_resource_audit(monkeypatch, tmp_path):
    """Verify compiled SASS emits LDGSTS with L2 cache-policy descriptors and no reg/stack regression."""
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib import program_cache as b12x_prog_cache
    from b12x.attention.dsa_indexer.fp8_prefill_fused import (
        fp8_prefill_fused_scratch_shapes,
        run_fp8_prefill_fused,
    )
    from tests.experimental.b12x.attention.test_fp8_prefill_fused_indexer import (
        _make_fp8_case,
    )
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    require_b12x()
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
        for h, q_tile in ((4, 16), (32, 16)):
            q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
                m=16, h=h, ctx=4096, seed=300 + h
            )
            dev = q_fp8.device
            carry_shape = fp8_prefill_fused_scratch_shapes(
                max_q_rows=16, num_heads=h, topk=2048, device=dev, q_tile=q_tile
            )
            carry = torch.empty(carry_shape, device=dev, dtype=torch.int64)
            out_idx = torch.full((16, 2048), -999, device=dev, dtype=torch.int32)
            out_sc = torch.full(
                (16, 2048), float("nan"), device=dev, dtype=torch.float32
            )
            run_fp8_prefill_fused(
                q_fp8=q_fp8,
                weights=weights,
                index_k_cache=k_cache,
                real_page_table=page_table,
                seqlens=seqlens,
                carry_pairs=carry,
                out_indices=out_idx,
                out_scores=out_sc,
                q_tile=q_tile,
                topk=2048,
            )
            torch.cuda.synchronize(dev)

        checked = 0
        saw_zero_stack = False
        for obj_path in sorted(compile_dir.rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                cubin_path = tmp_path / f"{obj_path.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                if "MultiQueryFusedFP8Kernel" not in sass:
                    continue
                checked += 1
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
                m_reg = re.search(r"REG:(\d+)", res)
                m_stk = re.search(r"STACK:(\d+)", res)
                assert m_reg is not None and int(m_reg.group(1)) <= 128, res
                assert m_stk is not None and int(m_stk.group(1)) <= 48, res
                ldgsts = [ln for ln in sass.splitlines() if "LDGSTS" in ln]
                descs = {
                    d
                    for d in re.findall(r"desc\[(UR\w+)\]", "\n".join(ldgsts))
                    if d != "URZ"
                }
                if int(m_stk.group(1)) == 0:
                    saw_zero_stack = True
                    assert int(m_reg.group(1)) <= 124, res
                    assert len(descs) >= 2, (
                        f"Expected >=2 distinct LDGSTS cache-policy descriptors "
                        f"(Q normal + K evict_first) in non-chunked cubin {obj_path.name}, "
                        f"got {sorted(descs)}"
                    )
                else:
                    assert len(descs) >= 1, (
                        f"Expected non-URZ L2 cache-policy descriptor on LDGSTS in {obj_path.name}"
                    )
        assert checked >= 2, f"Expected >=2 compiled cubins, found {checked}"
        assert saw_zero_stack, "Expected STACK:0 on non-chunked (H=4) cubin"
    finally:
        gc.collect()
        b12x_compiler.clear_compile_cache()
        b12x_prog_cache.evict_unretained(frozenset())
