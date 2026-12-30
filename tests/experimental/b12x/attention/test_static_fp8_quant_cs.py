"""Offline SM120a PTX, CUDA parity, CUDA-graph, and SASS tests for static_fp8_quant .cs streaming."""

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
from cutlass import Int32
from cutlass.cute.runtime import make_fake_tensor

from b12x._lib.compiler import clear_compile_cache
from b12x.attention._shared import static_fp8_quant


def test_static_fp8_quant_emits_cs_v2_ptx_offline(tmp_path: Path) -> None:
    """Offline SM120a PTX emits 64-bit .cs loads + 32-bit write-back stores and zero .cs stores."""
    out_dir = tmp_path / "ptx"
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = static_fp8_quant._StaticFp8QuantKernel()
    src_t = make_fake_tensor(cutlass.Uint8, (cute.sym_int(32),), (1,), assumed_align=16)
    dst_t = make_fake_tensor(cutlass.Uint8, (cute.sym_int(32),), (1,), assumed_align=16)
    scl_t = make_fake_tensor(
        cutlass.Float32, (cute.sym_int(32),), (1,), assumed_align=4
    )
    cute.compile(
        entry,
        src_t,
        dst_t,
        scl_t,
        Int32(1024),
        Int32(1024),
        cuda.CUstream(0),
        options=(
            f"--keep-ptx --gpu-arch {os.environ.get('CUTE_DSL_ARCH', 'sm_120a')} "
            f"--dump-dir {out_dir}"
        ),
    )
    ptx_files = sorted(out_dir.glob("*.ptx"))
    assert ptx_files, f"expected PTX in {out_dir}"
    ptx = "\n".join(p.read_text() for p in ptx_files)
    assert len(re.findall(r"\bld\.global\.cs\.v2\.u32\b", ptx)) == 1
    assert len(re.findall(r"\bst\.global\.u32\b", ptx)) == 1
    assert len(re.findall(r"\bst\.global\.cs\.", ptx)) == 0


def _ref_quantize_e4m3(src: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    s = scale.to(torch.float32)
    inv = torch.tensor(1.0, dtype=torch.float32, device=src.device) / s
    if torch.isfinite(inv):
        scaled = src.to(torch.float32) * inv
    else:
        scaled = src.to(torch.float32) / s
    return scaled.to(torch.float8_e4m3fn)


def _audit_obj_sass(cuobjdump: str, obj_path: Path, tmp_path: Path) -> dict[str, int]:
    from tests.experimental.b12x.test_sm120_decode_pdl import _extract_em_cuda_cubins

    cubins = _extract_em_cuda_cubins(obj_path)
    assert cubins, f"no EM_CUDA cubin in {obj_path}"
    tmp_path.mkdir(parents=True, exist_ok=True)
    cpath = tmp_path / (obj_path.stem + ".cubin")
    cpath.write_bytes(cubins[0])
    res = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", str(cpath)], text=True
    )
    sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cpath)], text=True)
    reg = max((int(m) for m in re.findall(r"REG:(\d+)", res)), default=0)
    stack = max((int(m) for m in re.findall(r"STACK:(\d+)", res)), default=0)
    ops = re.findall(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", sass)
    return {
        "reg": reg,
        "stack": stack,
        "ldg64_ef": sum(
            1 for op in ops if op.startswith("LDG.E") and ".64" in op and ".EF" in op
        ),
        "stg": sum(1 for op in ops if op.startswith("STG.E")),
        "stg_ef": sum(1 for op in ops if op.startswith("STG.E") and ".EF" in op),
    }


def test_static_fp8_quant_cs_parity_graph_and_sass_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify live SASS, bit-exact parity (normal & subnormal scales), and CUDA Graph replay."""
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import _find_cuobjdump

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())

    # 1) Live cubin SASS audit.
    cuobjdump = _find_cuobjdump()
    if cuobjdump is not None:
        cache_dir = tmp_path / "cubin_cache"
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
        clear_compile_cache()
        static_fp8_quant.clear_caches()
        try:
            src0 = torch.empty((1024,), dtype=torch.bfloat16, device=device)
            dst0 = torch.empty((1024,), dtype=torch.float8_e4m3fn, device=device)
            scl0 = torch.ones((1,), dtype=torch.float32, device=device)
            b0 = static_fp8_quant.bind(
                source=src0, output=dst0, scale=scl0, max_numel=1024
            )
            static_fp8_quant.compile(binding=b0)
            objs = sorted(cache_dir.rglob("*.o"))
            assert len(objs) == 1, objs
            sass = _audit_obj_sass(cuobjdump, objs[0], tmp_path / "sass")
            assert sass["stack"] == 0, sass
            assert sass["ldg64_ef"] == 1, sass
            assert sass["stg"] == 1, sass
            assert sass["stg_ef"] == 0, sass
        finally:
            clear_compile_cache()
            static_fp8_quant.clear_caches()
            monkeypatch.delenv("B12X_COMPILE_CACHE_DIR", raising=False)

    # 2) Bit-exact parity across small, non-multiple-of-8, dynamic active < max_numel,
    #    MLA decode/prefill shapes, and subnormal scales (inverse_scale == inf fallback).
    gen = torch.Generator(device=device).manual_seed(303)
    for numel, max_numel, scale_val in (
        (4, 16, 0.25),
        (12, 32, 0.5),
        (1020, 2048, 0.125),
        (1028, 2048, 1e-40),
        (16 * 576, 32 * 576, 0.375),
        (128 * 192, 128 * 192, 1e-42),
    ):
        src = torch.randn((numel,), dtype=torch.bfloat16, device=device, generator=gen)
        dst = torch.empty((numel,), dtype=torch.float8_e4m3fn, device=device)
        scl = torch.tensor([scale_val], dtype=torch.float32, device=device)
        bd = static_fp8_quant.bind(
            source=src, output=dst, scale=scl, max_numel=max_numel
        )
        launcher = static_fp8_quant.resolve_static_fp8_quant_launcher(binding=bd)
        launcher.run(bd)
        torch.cuda.synchronize(device)
        expected = _ref_quantize_e4m3(src, scl)
        assert torch.equal(dst.view(torch.uint8), expected.view(torch.uint8)), (
            numel,
            scale_val,
        )

    # 3) Stream-synchronized CUDA Graph replay.
    numel = 2052
    src = torch.randn((numel,), dtype=torch.bfloat16, device=device, generator=gen)
    dst = torch.empty((numel,), dtype=torch.float8_e4m3fn, device=device)
    scl = torch.tensor([0.25], dtype=torch.float32, device=device)
    bd = static_fp8_quant.bind(source=src, output=dst, scale=scl, max_numel=4096)
    launcher = static_fp8_quant.resolve_static_fp8_quant_launcher(binding=bd)
    ref = _ref_quantize_e4m3(src, scl)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        launcher.run(bd)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launcher.run(bd)

    with torch.cuda.stream(stream):
        dst.view(torch.uint8).zero_()
        graph.replay()
    stream.synchronize()
    assert torch.equal(dst.view(torch.uint8), ref.view(torch.uint8))
