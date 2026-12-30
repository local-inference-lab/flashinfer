# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract, parity, CUDAGraph, and SASS tests for ld.global.cs streaming in mla_compress."""

from __future__ import annotations

import ast
import gc
from pathlib import Path
import re
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CUTE_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "mla_compress"
    / "_cute.py"
)


def test_mla_compress_cs_streaming_contract_and_compile_versions() -> None:
    """Verify streaming .cs load usage, cached weight, write-back output, and spec versions."""
    src = _CUTE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    mem_imports: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "b12x._lib.intrinsics.memory"
        ):
            for alias in node.names:
                mem_imports.add(alias.name)

    assert "ld_global_cs_v4_u32" in mem_imports
    assert "ld_global_v4_u32" in mem_imports
    assert "ld_global_nc_v4_u32" in mem_imports
    assert not any(name.startswith("st_global_cs") for name in mem_imports)

    assert '"ld.global.cs.v2.u32 {$0, $1}, [$2];"' in src
    assert '"attention.mla_compress.cute", 6, key' in src
    assert '"attention.mla_compress.cute_no_commit", 5, key' in src

    # Inspect _Compress.kernel AST directly: streaming loads present, no streaming stores.
    kernel_fn = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "_Compress":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                    kernel_fn = item
                    break
    assert kernel_fn is not None
    call_names = [
        call.func.id
        for call in ast.walk(kernel_fn)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    ]
    assert call_names.count("ld_global_cs_v4_u32") == 6
    assert call_names.count("_ld_global_cs_v2_u32") == 1
    assert call_names.count("ld_global_v4_u32") == 2
    assert call_names.count("ld_global_nc_v4_u32") == 2
    assert not any("st_global_cs" in name for name in call_names)


def _prepare_session(
    device: torch.device,
    *,
    ratio: int,
    max_tokens: int,
    max_requests: int,
    max_states: int,
    cache_dir: Path,
):
    from b12x.attention import mla_compress as op
    from b12x.preparation import PreparedCall, PreparationSession

    caps = op.Caps(
        device=device,
        max_tokens=max_tokens,
        max_requests=max_requests,
        max_states=max_states,
        ratio=ratio,
    )
    decl = op.plan(caps)
    owned = dict(
        values=torch.empty(
            (max_tokens, 512),
            dtype=torch.float32 if ratio == 2 else torch.bfloat16,
            device=device,
        ),
        weight=torch.linspace(-1.1, 1.3, 512, device=device),
        query_start_loc=torch.zeros(max_requests + 1, dtype=torch.int32, device=device),
        positions=torch.zeros(max_requests, dtype=torch.int64, device=device),
        state_ids=torch.full((max_requests,), -1, dtype=torch.int64, device=device),
        destination_slots=torch.arange(max_tokens, dtype=torch.int64, device=device)
        + 1024,
        live_counts=torch.zeros(2, dtype=torch.int32, device=device),
        out=torch.empty((max_tokens, 512), dtype=torch.bfloat16, device=device),
        emitted=torch.empty(max_tokens, dtype=torch.bool, device=device),
        emitted_slots=torch.empty(max_tokens, dtype=torch.int64, device=device),
    )
    if ratio == 2:
        owned.update(
            gates=torch.empty((max_tokens, 512), dtype=torch.float32, device=device),
            pending_values=torch.empty(
                (max_states, 512), dtype=torch.float32, device=device
            ),
            pending_gates=torch.empty(
                (max_states, 512), dtype=torch.float32, device=device
            ),
            pending_position=torch.full(
                (max_states,), -1, dtype=torch.int64, device=device
            ),
        )

    def prepare_call(state):
        owned["values"].fill_(1)
        owned["query_start_loc"][:] = 2
        owned["query_start_loc"][0] = 0
        owned["positions"][:] = -1
        owned["positions"][0] = 0
        owned["state_ids"][:] = -1
        owned["state_ids"][0] = 0
        owned["live_counts"][:] = torch.tensor([2, 1], dtype=torch.int32, device=device)
        if ratio == 2:
            owned["gates"].zero_()
            owned["pending_position"].fill_(-1)
        binding = state.bind(**owned)
        return PreparedCall(run=lambda: state.run(binding))

    session = PreparationSession(
        device=device, autotune=False, compile_workers=1, cache_dir=str(cache_dir)
    )
    result = session.prepare(
        (decl.request(name="mla-compress", prepare_call=prepare_call),)
    )
    return session, result, result.plans["mla-compress"], owned


def _fill_step(binding, lengths, positions, ids, seed: int) -> dict:
    max_tokens = binding.values.shape[0]
    max_requests = binding.positions.shape[0]
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    nt = starts[-1]
    binding.query_start_loc.copy_(
        torch.tensor(
            starts + [nt] * (max_requests + 1 - len(starts)),
            dtype=torch.int32,
            device=binding.values.device,
        )
    )
    binding.positions.copy_(
        torch.tensor(
            positions + [-1] * (max_requests - len(positions)),
            dtype=torch.int64,
            device=binding.values.device,
        )
    )
    binding.state_ids.copy_(
        torch.tensor(
            ids + [-1] * (max_requests - len(ids)),
            dtype=torch.int64,
            device=binding.values.device,
        )
    )
    binding.live_counts.copy_(
        torch.tensor(
            [nt, len(lengths)], dtype=torch.int32, device=binding.values.device
        )
    )
    gen = torch.Generator().manual_seed(seed)
    values = torch.randn((max_tokens, 512), generator=gen).to(binding.values.dtype)
    binding.values.copy_(values)
    gates = None
    if binding.gates is not None:
        gates = torch.randn((max_tokens, 512), generator=gen) * 20.0
        gates[:, ::2] *= -1.0
        binding.gates.copy_(gates)
    return dict(
        values=values,
        gates=gates,
        weight=binding.weight.cpu(),
        starts=starts,
        positions=positions,
        state_ids=ids,
        slots=binding.destination_slots.cpu(),
        ratio=binding._state.caps.ratio,
    )


@torch.no_grad()
def test_mla_compress_ratio1_vector_and_scalar_paths_match_bitwise(
    tmp_path: Path,
) -> None:
    """Verify ratio=1 vectorized .cs path matches unaligned scalar fallback bitwise and oracle."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x.attention import mla_compress as op
    from b12x.attention.mla_compress.reference import streaming_reference
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    session, result, plan, owned = _prepare_session(
        device,
        ratio=1,
        max_tokens=512,
        max_requests=4,
        max_states=8,
        cache_dir=tmp_path / "r1_cache",
    )
    try:
        aligned = op.bind(plan, **owned)
        scalar_owned = dict(owned)
        for name in ("values", "out"):
            t = owned[name]
            storage = torch.empty(t.numel() + 1, device=t.device, dtype=t.dtype)
            scalar_owned[name] = storage[1:].view_as(t)
            assert t.data_ptr() % 8 == 0
            assert scalar_owned[name].data_ptr() % 8 != 0
        scalar_owned["emitted"] = torch.empty_like(owned["emitted"])
        scalar_owned["emitted_slots"] = torch.empty_like(owned["emitted_slots"])
        scalar = op.bind(plan, **scalar_owned)

        state_a: dict = {}
        state_s: dict = {}
        for step_seed, (lengths, positions, ids) in enumerate(
            (([13, 7, 5], [0, 3, 1], [0, 1, 2]), ([1, 0, 4], [13, 10, 6], [0, 1, 2]))
        ):
            for st, binding in ((state_a, aligned), (state_s, scalar)):
                kwargs = _fill_step(binding, lengths, positions, ids, 101 + step_seed)
                expected = streaming_reference(**kwargs, state=st)
                binding.out.fill_(float("nan"))
                binding.emitted.fill_(True)
                binding.emitted_slots.fill_(99)
                op.run(binding)
                torch.cuda.synchronize(device)
                torch.testing.assert_close(
                    binding.out.cpu(), expected[0], rtol=0.012, atol=0.016
                )
                torch.testing.assert_close(
                    binding.emitted.cpu(), expected[1], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    binding.emitted_slots.cpu(), expected[2], rtol=0, atol=0
                )
            assert torch.equal(
                aligned.out.view(torch.uint16), scalar.out.view(torch.uint16)
            )
            assert torch.equal(aligned.emitted, scalar.emitted)
            assert torch.equal(aligned.emitted_slots, scalar.emitted_slots)
    finally:
        result.close()
        session.close()


@pytest.mark.parametrize("max_tokens", [16, 512])
@torch.no_grad()
def test_mla_compress_ratio2_streaming_parity_and_cudagraph(
    max_tokens: int, tmp_path: Path
) -> None:
    """Verify ratio=2 .cs streaming matches scalar bitwise and replays under CUDAGraph for PDL & non-PDL."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x.attention import mla_compress as op
    from b12x.attention.mla_compress.reference import streaming_reference
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    session, result, plan, owned = _prepare_session(
        device,
        ratio=2,
        max_tokens=max_tokens,
        max_requests=4,
        max_states=8,
        cache_dir=tmp_path / f"r2_{max_tokens}",
    )
    graph = None
    try:
        aligned = op.bind(plan, **owned)
        scalar_owned = {**owned, "pending_position": owned["pending_position"].clone()}
        for name in ("values", "gates", "pending_values", "pending_gates", "out"):
            t = owned[name]
            storage = torch.empty(t.numel() + 1, device=t.device, dtype=t.dtype)
            scalar_owned[name] = storage[1:].view_as(t)
            assert t.data_ptr() % 16 == 0
            assert scalar_owned[name].data_ptr() % 16 != 0
        scalar_owned["emitted"] = torch.empty_like(owned["emitted"])
        scalar_owned["emitted_slots"] = torch.empty_like(owned["emitted_slots"])
        scalar = op.bind(plan, **scalar_owned)

        # Warmup and capture CUDAGraph on aligned path.
        _fill_step(aligned, [2], [0], [0], 11)
        aligned.pending_position.fill_(-1)
        op.run(aligned)
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            op.run(aligned)

        aligned.pending_position.fill_(-1)
        scalar.pending_position.fill_(-1)
        ref_state: dict = {}
        for step_seed, (lengths, positions, ids) in enumerate(
            (([5, 3], [0, 0], [0, 1]), ([3, 2], [5, 3], [0, 1]))
        ):
            kwargs = _fill_step(aligned, lengths, positions, ids, 200 + step_seed)
            _fill_step(scalar, lengths, positions, ids, 200 + step_seed)
            expected = streaming_reference(**kwargs, state=ref_state)

            aligned.out.fill_(float("nan"))
            aligned.emitted.fill_(True)
            aligned.emitted_slots.fill_(42)
            scalar.out.fill_(float("nan"))
            scalar.emitted.fill_(True)
            scalar.emitted_slots.fill_(42)

            graph.replay()
            op.run(scalar)
            torch.cuda.synchronize(device)

            torch.testing.assert_close(
                aligned.out.cpu(), expected[0], rtol=0.012, atol=0.016
            )
            assert torch.equal(
                aligned.out.view(torch.uint16), scalar.out.view(torch.uint16)
            )
            assert torch.equal(aligned.emitted, scalar.emitted)
            assert torch.equal(aligned.emitted_slots, scalar.emitted_slots)
            assert torch.equal(aligned.pending_position, scalar.pending_position)
    finally:
        if graph is not None:
            graph.reset()
        result.close()
        session.close()


@torch.no_grad()
def test_mla_compress_cs_streaming_sass_and_resource_audit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify compiled mla_compress cubins emit LDG.E*.EF, zero STG.EF, STACK:0, and REG<=40."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib import program_cache as b12x_prog_cache
    from b12x.attention.mla_compress import _cute
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    device = require_b12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    dev_idx = device.index or 0
    compile_dir = tmp_path / "compile"
    compile_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(compile_dir))

    gc.collect()
    _cute.compile_compress.cache_clear()
    _cute._compile_compress_no_commit.cache_clear()
    b12x_compiler.clear_compile_cache()
    b12x_prog_cache.evict_unretained(frozenset())
    try:
        for ratio, max_tokens, min_ldg_ef in (
            (2, 16, 6),
            (2, 512, 6),
            (1, 512, 1),
        ):
            sub_dir = compile_dir / f"r{ratio}_t{max_tokens}"
            sub_dir.mkdir()
            monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(sub_dir))
            _cute.compile_compress.cache_clear()
            _cute._compile_compress_no_commit.cache_clear()
            b12x_compiler.clear_compile_cache()
            _cute.compile_compress(ratio, max_tokens, 4, 8, dev_idx)

            checked_kernel = 0
            for obj_path in sorted(sub_dir.rglob("*.o")):
                for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                    cubin_path = (
                        tmp_path / f"r{ratio}_t{max_tokens}_{obj_path.stem}_{idx}.cubin"
                    )
                    cubin_path.write_bytes(cubin)
                    sass = subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                    )
                    res = subprocess.check_output(
                        [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                    )
                    m_reg = re.search(r"REG:(\d+)", res)
                    m_stk = re.search(r"STACK:(\d+)", res)
                    assert m_reg is not None and int(m_reg.group(1)) <= 40, res
                    assert m_stk is not None and int(m_stk.group(1)) == 0, res
                    opcodes = re.findall(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", sass)
                    stg_ef = sum(
                        1 for op in opcodes if op.startswith("STG.") and ".EF" in op
                    )
                    assert stg_ef == 0, (
                        f"Expected 0 STG.E*.EF in {obj_path.name}, got {stg_ef}"
                    )
                    if "kernel" in sass:
                        checked_kernel += 1
                        ldg_ef = sum(
                            1 for op in opcodes if op.startswith("LDG.") and ".EF" in op
                        )
                        assert ldg_ef >= min_ldg_ef, (
                            f"ratio={ratio} max_tokens={max_tokens}: expected >= {min_ldg_ef} "
                            f"LDG.E*.EF, got {ldg_ef}"
                        )
            assert checked_kernel >= 1, (
                f"Expected >= 1 compiled kernel cubin for ratio={ratio} max_tokens={max_tokens}"
            )
    finally:
        gc.collect()
        _cute.compile_compress.cache_clear()
        _cute._compile_compress_no_commit.cache_clear()
        b12x_compiler.clear_compile_cache()
        b12x_prog_cache.evict_unretained(frozenset())
