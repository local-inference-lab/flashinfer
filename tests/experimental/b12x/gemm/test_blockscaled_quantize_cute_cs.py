# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compile-spec, SASS, and CUDA-graph parity checks for blockscaled quantizer .cs streaming."""

from __future__ import annotations

from contextlib import nullcontext
import os
import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compiler import clear_compile_cache
from b12x.gemm.blockscaled import _quantize_cute
from tests.experimental.b12x.gemm.test_blockscaled_quantize_cute import (
    _run_triton_reference,
)
from tests.experimental.b12x.test_sm120_decode_pdl import (
    _extract_em_cuda_cubins,
    _find_cuobjdump,
)


def _require_sm12x_cuda() -> None:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("Set FLARE_RUN_CUDA_TESTS=1 to run CUDA tests")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cc = torch.cuda.get_device_capability()
    if cc not in ((12, 0), (12, 1)):
        pytest.skip(f"SM120/SM121 required, got {cc}")


def _disassemble_cache_dir_sass(cache_dir: Path) -> tuple[str, int]:
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found in PATH")
    objs = sorted(cache_dir.rglob("*.o"))
    assert objs, f"expected compiled .o artifacts in {cache_dir}"
    cubins: list[bytes] = []
    for obj in objs:
        cubins.extend(_extract_em_cuda_cubins(obj))
    assert cubins, "expected compiled EM_CUDA cubin embedded in compiled .o"

    sass_parts: list[str] = []
    max_stack = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, blob in enumerate(cubins):
            path = Path(tmpdir) / f"k{idx}.cubin"
            path.write_bytes(blob)
            out_sass = subprocess.run(
                [cuobjdump, "-sass", str(path)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            out_res = subprocess.run(
                [cuobjdump, "-res-usage", str(path)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            sass_parts.append(out_sass)
            for match in re.finditer(r"STACK:(\d+)", out_res):
                max_stack = max(max_stack, int(match.group(1)))
    return "\n".join(sass_parts), max_stack


def test_blockscaled_quantize_compile_spec_version_and_vec_loads_distinct_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs: list[object] = []

    def fake_compile(launch_obj, *args, compile_spec, **kwargs):
        del launch_obj, args, kwargs
        specs.append(compile_spec)
        return SimpleNamespace()

    monkeypatch.setattr(
        _quantize_cute,
        "cuda_device_context",
        lambda _ordinal: nullcontext(),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(_quantize_cute, "make_ptr", lambda *a, **kw: None)
    monkeypatch.setattr(_quantize_cute, "b12x_compile", fake_compile)
    monkeypatch.setattr(_quantize_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_quantize_cute, "attach_programs", lambda fn, *a: fn)

    _quantize_cute.compile_blockscaled_quantize._function(
        1024, 1024, True, False, 16, False, False, True, False, 0
    )
    _quantize_cute.compile_blockscaled_quantize._function(
        1024, 1024, True, False, 16, True, False, True, False, 0
    )
    _quantize_cute.compile_blockscaled_quantize._function(
        1024, 1024, True, False, 16, False, False, False, False, 0
    )
    assert len(specs) == 3
    assert all(spec.version == 3 for spec in specs)
    assert len({spec.hash_key for spec in specs}) == 3


@pytest.mark.parametrize(
    ("fp4", "group", "swiglu", "vec_loads"),
    [
        (True, 16, False, True),
        (True, 16, True, True),
        (True, 32, False, True),
        (False, 32, False, True),
        (False, 32, True, True),
        (True, 16, False, False),
    ],
)
def test_blockscaled_quantize_sass_uses_cs_streaming_only_for_non_swiglu_vec_loads_cuda(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fp4: bool,
    group: int,
    swiglu: bool,
    vec_loads: bool,
) -> None:
    _require_sm12x_cuda()
    ordinal = torch.cuda.current_device()
    cache_dir = (
        tmp_path / f"cache_fp4{int(fp4)}_g{group}_sw{int(swiglu)}_v{int(vec_loads)}"
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    clear_compile_cache()
    _quantize_cute.compile_blockscaled_quantize.cache_clear()
    try:
        _quantize_cute.compile_blockscaled_quantize(
            input_k=1024,
            k=1024,
            fp4=fp4,
            reciprocal=False,
            group=group,
            swiglu=swiglu,
            pad_scale_rows=not fp4,
            vec_loads=vec_loads,
            release_dependents=False,
            device_ordinal=ordinal,
        )
    finally:
        clear_compile_cache()
        _quantize_cute.compile_blockscaled_quantize.cache_clear()
    sass, max_stack = _disassemble_cache_dir_sass(cache_dir)
    assert max_stack == 0
    ldg128_ef = len(
        re.findall(
            r"\bLDG\.E(?:\.[A-Z0-9]+)*\.(?:EF(?:\.[A-Z0-9]+)*\.128|128(?:\.[A-Z0-9]+)*\.EF)\b",
            sass,
        )
    )
    ldg_any_ef = len(re.findall(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
    stg_any_ef = len(re.findall(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
    assert stg_any_ef == 0
    if vec_loads and not swiglu:
        assert ldg128_ef >= 1
    else:
        assert ldg_any_ef == 0


@pytest.mark.parametrize(
    ("fp4", "group", "swiglu"),
    [
        (True, 16, False),
        (True, 16, True),
        (False, 32, False),
        (False, 32, True),
    ],
)
def test_blockscaled_quantize_cs_cuda_graph_parity_cuda(
    fp4: bool,
    group: int,
    swiglu: bool,
) -> None:
    _require_sm12x_cuda()
    ordinal = torch.cuda.current_device()
    device = torch.device("cuda", ordinal)
    m, k = 256, 1024
    pad_scale_rows = not fp4
    fn = _quantize_cute.compile_blockscaled_quantize(
        input_k=k,
        k=k,
        fp4=fp4,
        reciprocal=False,
        group=group,
        swiglu=swiglu,
        pad_scale_rows=pad_scale_rows,
        vec_loads=True,
        release_dependents=False,
        device_ordinal=ordinal,
    )
    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(capture_stream):
        gen = torch.Generator(device=device).manual_seed(42)
        in_cols = 2 * k if swiglu else k
        x = torch.randn(
            (m, in_cols), device=device, dtype=torch.bfloat16, generator=gen
        )
        q_cols = k // 2 if fp4 else k
        q_dtype = torch.uint8 if fp4 else torch.float8_e4m3fn
        k_tiles = (k // group) // 4
        padded_m = ((m + 127) // 128) * 128
        s_bytes = (padded_m // 128) * k_tiles * 512
        q_eager = torch.empty((m * q_cols,), device=device, dtype=torch.uint8).view(
            q_dtype
        )
        s_eager = torch.empty((s_bytes,), device=device, dtype=torch.uint8)
        q_graph = torch.empty_like(q_eager)
        s_graph = torch.empty_like(s_eager)
        ag = torch.tensor([128.0], device=device, dtype=torch.float32)
        wg = torch.tensor([0.375], device=device, dtype=torch.float32)
        alpha_eager = torch.empty((1,), device=device, dtype=torch.float32)
        alpha_graph = torch.empty((1,), device=device, dtype=torch.float32)

        fn(x, q_eager, s_eager, ag, wg, alpha_eager, m)

        # Warmup and capture on the dedicated capture stream.
        fn(x, q_graph, s_graph, ag, wg, alpha_graph, m)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            fn(x, q_graph, s_graph, ag, wg, alpha_graph, m)
        q_graph.view(torch.uint8).fill_(0xA5)
        s_graph.fill_(0x5A)
        alpha_graph.fill_(-1.0)
        graph.replay()
    capture_stream.synchronize()

    assert torch.equal(q_graph.view(torch.uint8), q_eager.view(torch.uint8))
    assert torch.equal(s_graph, s_eager)
    assert torch.equal(alpha_graph, alpha_eager)
    if not swiglu:
        q_ref, s_ref, alpha_ref = _run_triton_reference(
            x,
            input_k=k,
            k=k,
            fp4=fp4,
            reciprocal=False,
            group=group,
            swiglu=False,
            pad_scale_rows=pad_scale_rows,
            ag=ag,
            wg=wg,
        )
        assert torch.equal(alpha_eager, alpha_ref)
        assert torch.equal(q_eager.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s_eager, s_ref)
