"""Tests for vectorized .cs streaming FP32->BF16 reduction in raw_route_sum."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.experimental.b12x.conftest import require_b12x


def _reference_raw_route_sum(
    parts: torch.Tensor,
    ids: torch.Tensor,
    routes: int,
    experts: int,
    slices: int,
) -> torch.Tensor:
    hidden = parts.shape[-1]
    view = parts.reshape(-1)[: slices * routes * hidden].reshape(slices, routes, hidden)
    total = torch.zeros((routes, hidden), dtype=torch.float32, device=parts.device)
    for plane in range(slices):
        total = total + view[plane]
    valid = (ids[:routes] >= 0) & (ids[:routes] < experts)
    total = torch.where(valid.unsqueeze(1), total, torch.zeros_like(total))
    return total.to(torch.bfloat16)


def test_compile_raw_route_sum_spec_version_and_alignment_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe._shared.kernels import raw_route_sum

    specs = []
    launched = []

    def fake_compile(kernel, *_args, compile_spec=None, **_kwargs):
        specs.append((kernel.vectorized, compile_spec))

        def raw(*_call_args):
            return None

        return raw

    monkeypatch.setattr(raw_route_sum, "b12x_compile", fake_compile)
    monkeypatch.setattr(raw_route_sum, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        raw_route_sum,
        "run_compiled",
        lambda _raw, call_args: launched.append(call_args),
    )

    raw_route_sum.compile_raw_route_sum.cache_clear()
    try:
        run_vec = raw_route_sum.compile_raw_route_sum(0, 4096, 4, torch.int32)
        run_scalar = raw_route_sum.compile_raw_route_sum(0, 30, 4, torch.int64)
        assert len(specs) == 2
        assert specs[0][0] is True
        assert specs[0][1].kernel_id == "moe.raw_route_sum"
        assert specs[0][1].version == 2
        assert specs[1][0] is False
        assert specs[1][1].version == 2

        aligned_parts = SimpleNamespace(data_ptr=lambda: 0x1000)
        misaligned_parts = SimpleNamespace(data_ptr=lambda: 0x1004)
        aligned_ids = SimpleNamespace(data_ptr=lambda: 0x2000)
        aligned_out = SimpleNamespace(data_ptr=lambda: 0x3000)
        misaligned_out = SimpleNamespace(data_ptr=lambda: 0x3002)

        with pytest.raises(ValueError, match="16-byte aligned parts"):
            run_vec(misaligned_parts, aligned_ids, aligned_out, 4, 8)
        with pytest.raises(ValueError, match="8-byte aligned output"):
            run_vec(aligned_parts, aligned_ids, misaligned_out, 4, 8)
        assert launched == []

        run_vec(aligned_parts, aligned_ids, aligned_out, 4, 8)
        run_scalar(misaligned_parts, aligned_ids, misaligned_out, 4, 8)
        assert len(launched) == 2
    finally:
        raw_route_sum.compile_raw_route_sum.cache_clear()


@pytest.mark.parametrize(
    ("routes", "hidden", "slices", "ids_dtype"),
    [
        (33, 2048, 1, torch.int32),
        (65, 4096, 4, torch.int32),
        (17, 7168, 8, torch.int64),
        (19, 30, 4, torch.int32),
        (9, 6, 2, torch.int64),
    ],
)
def test_raw_route_sum_vec4_cs_bitwise_parity_and_scalar_fallback(
    routes: int,
    hidden: int,
    slices: int,
    ids_dtype: torch.dtype,
) -> None:
    require_b12x()
    from b12x.moe._shared.kernels.raw_route_sum import compile_raw_route_sum

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(routes * 31 + hidden + slices)
    experts = 12
    parts = torch.randn((slices, routes, hidden), dtype=torch.float32, device=device)
    # Inject special IEEE values (Inf, -Inf, -0.0, subnormal) on row 0.
    if hidden >= 6:
        parts[0, 0, 0] = float("inf")
        parts[0, 0, 1] = float("-inf")
        parts[0, 0, 2] = -0.0
        parts[0, 0, 3] = 1e-40
        for s in range(1, slices):
            parts[s, 0, 2] = -0.0
    ids = torch.randint(-2, experts + 3, (routes,), dtype=ids_dtype, device=device)
    ids[0] = 0
    ids[-1] = -1
    if routes > 2:
        ids[1] = experts

    output = torch.full(
        (routes, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    run = compile_raw_route_sum(device.index, hidden, slices, ids_dtype)
    run(parts, ids, output, routes, experts)
    torch.cuda.synchronize(device)

    expected = _reference_raw_route_sum(parts, ids, routes, experts, slices)
    assert torch.equal(output.view(torch.uint16), expected.view(torch.uint16))


def test_raw_route_sum_vec4_cs_cuda_graph_replay() -> None:
    require_b12x()
    from b12x.moe._shared.kernels.raw_route_sum import compile_raw_route_sum

    device = torch.device("cuda", torch.cuda.current_device())
    routes, hidden, slices, experts = 128, 4096, 4, 8
    torch.manual_seed(7)
    parts = torch.randn((slices, routes, hidden), dtype=torch.float32, device=device)
    ids = torch.randint(-1, experts + 2, (routes,), dtype=torch.int32, device=device)
    output = torch.full(
        (routes, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    expected = _reference_raw_route_sum(parts, ids, routes, experts, slices)

    run = compile_raw_route_sum(device.index, hidden, slices, torch.int32)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        run(parts, ids, output, routes, experts)
        output.fill_(float("nan"))
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run(parts, ids, output, routes, experts)

    with torch.cuda.stream(stream):
        output.fill_(float("nan"))
        before = torch.cuda.memory_allocated(device)
        graph.replay()
        after = torch.cuda.memory_allocated(device)
    stream.synchronize()

    assert after == before
    assert torch.equal(output.view(torch.uint16), expected.view(torch.uint16))


def test_raw_route_sum_vec4_cs_cubin_sass_and_zero_stack(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    require_b12x()
    from b12x._lib import compiler as b12x_compiler
    from b12x.moe._shared.kernels.raw_route_sum import compile_raw_route_sum
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    cache_dir = tmp_path / "compile_cache"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    device_index = torch.cuda.current_device()

    b12x_compiler.clear_compile_cache()
    compile_raw_route_sum.cache_clear()
    try:
        compile_raw_route_sum(device_index, 4096, 4, torch.int32)
        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) == 1, f"expected 1 compiled object, got {objs}"
        cubins = _extract_em_cuda_cubins(objs[0])
        assert len(cubins) == 1
        with tempfile.NamedTemporaryFile(suffix=".cubin") as tmp:
            tmp.write(cubins[0])
            tmp.flush()
            res = subprocess.check_output(
                [cuobjdump, "--dump-resource-usage", tmp.name], text=True
            )
            sass = subprocess.check_output(
                [cuobjdump, "--dump-sass", tmp.name], text=True
            )
        reg_m = re.search(r"REG:(\d+)", res)
        stack_m = re.search(r"STACK:(\d+)", res)
        assert reg_m is not None and stack_m is not None
        assert int(stack_m.group(1)) == 0, f"unexpected stack spill: {res}"
        assert int(reg_m.group(1)) <= 32, f"unexpected high register count: {res}"

        ops = re.findall(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", sass)
        ldg128_ef = sum(
            1 for op in ops if op.startswith("LDG.") and ".128" in op and ".EF" in op
        )
        stg64 = sum(1 for op in ops if op.startswith("STG.") and ".64" in op)
        stg_ef = sum(1 for op in ops if op.startswith("STG.") and ".EF" in op)
        assert ldg128_ef >= 4, f"expected >=4 128-bit EF loads for 4 slices, got {ops}"
        assert stg64 >= 1, f"expected >=1 64-bit write-back store, got {ops}"
        assert stg_ef == 0, f"output stores must stay write-back, got {ops}"
    finally:
        b12x_compiler.clear_compile_cache()
        compile_raw_route_sum.cache_clear()
