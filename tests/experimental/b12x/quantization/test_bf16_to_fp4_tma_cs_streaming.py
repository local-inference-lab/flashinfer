"""Tests for .cs streaming dead-input loads in Bf16ToFp4TmaKernel."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import torch

from tests.experimental.b12x.conftest import require_b12x


def test_bf16_to_fp4_tma_compile_spec_version_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.quantization.nvfp4 import _impl as mod

    captured = []

    def _fake_compile(kernel, *_args, compile_spec=None, **_kwargs):
        captured.append((kernel, compile_spec))

        def raw(*_call_args):
            return None

        return raw

    monkeypatch.setattr(mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "get_active_sm_count", lambda *_a, **_kw: 48)

    mod._KERNEL_CACHE.clear()
    try:
        mod.compile_bf16_to_fp4_tma(
            256,
            4096,
            liveness_strategy="packed",
            device=0,
            sm_count=48,
        )
        assert len(captured) == 1
        assert captured[0][1].kernel_id == "quantization.bf16_to_fp4_tma"
        assert captured[0][1].version == 5
    finally:
        mod._KERNEL_CACHE.clear()


@pytest.mark.parametrize(
    ("m", "k"),
    [
        (256, 4096),
        (512, 8192),
    ],
)
def test_bf16_to_fp4_tma_cs_cudagraph_replay_parity(m: int, k: int) -> None:
    require_b12x()
    from b12x.quantization.nvfp4._impl import (
        allocate_bf16_to_fp4_tma_outputs,
        compile_bf16_to_fp4_tma,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(400 + m + k)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device)
    gs = torch.tensor([1.25], dtype=torch.float32, device=device)
    launch = compile_bf16_to_fp4_tma(m, k, liveness_strategy="packed", device=device)

    eager_out = allocate_bf16_to_fp4_tma_outputs(m, k, device=device)
    launch(x, gs, eager_out.packed_a_flat, eager_out.scale_flat)
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        graph_out = allocate_bf16_to_fp4_tma_outputs(m, k, device=device)
        launch(x, gs, graph_out.packed_a_flat, graph_out.scale_flat)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch(x, gs, graph_out.packed_a_flat, graph_out.scale_flat)

    with torch.cuda.stream(stream):
        graph_out.packed_a_flat.fill_(0xA5)
        graph_out.scale_flat.fill_(0x5A)
        before = torch.cuda.memory_allocated(device)
        graph.replay()
        after = torch.cuda.memory_allocated(device)
    stream.synchronize()

    assert after == before
    assert torch.equal(graph_out.packed_a_flat, eager_out.packed_a_flat)
    assert torch.equal(graph_out.scale_flat, eager_out.scale_flat)


def test_bf16_to_fp4_tma_cubin_sass_cs_and_zero_stack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    require_b12x()
    from b12x._lib import compiler as b12x_compiler
    from b12x.quantization.nvfp4 import _impl as mod
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    device = torch.device("cuda", torch.cuda.current_device())
    op_re = re.compile(r"\*/\s*(?:@!?U?P(?:\d+|T)\s+)?([A-Z0-9_.]+)")

    try:
        case_dir = tmp_path / "bf16_to_fp4_tma"
        case_dir.mkdir()
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(case_dir))
        b12x_compiler.clear_compile_cache()
        mod._KERNEL_CACHE.clear()
        mod.compile_bf16_to_fp4_tma(
            512, 4096, liveness_strategy="packed", device=device
        )

        objs = sorted(case_dir.rglob("*.o"))
        assert len(objs) >= 1, f"expected compiled .o in {case_dir}"
        cubins = _extract_em_cuda_cubins(objs[0])
        assert len(cubins) >= 1, f"expected EM_CUDA cubin in {objs[0]}"
        cubin_path = case_dir / "bf16_to_fp4_tma.cubin"
        cubin_path.write_bytes(cubins[0])

        out = subprocess.run(
            [cuobjdump, "--dump-resource-usage", "--dump-sass", str(cubin_path)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        stack_m = re.search(r"STACK:(\d+)", out)
        assert stack_m is not None and int(stack_m.group(1)) == 0, (
            f"non-zero stack frame: {out[:400]}"
        )
        ops = [m.group(1) for m in op_re.finditer(out)]
        ldg128_ef = sum(
            1 for op in ops if op.startswith("LDG") and ".EF" in op and ".128" in op
        )
        stg_ef = sum(1 for op in ops if op.startswith("STG") and ".EF" in op)
        assert ldg128_ef >= 2, f"expected >= 2 LDG.*.128.EF, got {ldg128_ef}"
        assert stg_ef == 0, f"expected STG.*.EF == 0 on live outputs, got {stg_ef}"
    finally:
        b12x_compiler.clear_compile_cache()
        mod._KERNEL_CACHE.clear()
