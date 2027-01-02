"""SM120/SM121 CUDA numerical parity and CUDA-graph replay tests for pdl_bmm_cute."""

from __future__ import annotations

import glob
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import pytest
import torch

from b12x._lib import compiler as _b12x_compiler
from b12x._lib.compile_plan import load_programs, program_keys
from b12x.gemm.pdl_bmm_cute import (
    _compile_pdl_l2_fill,
    run_pdl_kv_b_v,
    run_pdl_l2_fill,
)
from ..conftest import require_b12x


@pytest.mark.parametrize(
    "rows,heads,real_heads,out_dtype,with_prefetch",
    [
        (1, 8, 8, torch.bfloat16, False),
        (4, 8, 7, torch.bfloat16, True),
        (8, 64, 64, torch.float32, False),
        (16, 64, 64, torch.float32, False),
        (24, 64, 64, torch.float32, False),
    ],
)
def test_pdl_kv_b_v_matches_fp32_reference(
    rows: int,
    heads: int,
    real_heads: int,
    out_dtype: torch.dtype,
    with_prefetch: bool,
) -> None:
    device = require_b12x()
    gen = torch.Generator(device=device).manual_seed(42 + rows + heads)
    attended = torch.randn(
        (rows, heads, 512), device=device, dtype=torch.bfloat16, generator=gen
    )
    weights = torch.randn(
        (real_heads, 256, 512), device=device, dtype=torch.bfloat16, generator=gen
    )
    out = torch.full((rows, heads, 256), float("nan"), device=device, dtype=out_dtype)
    prefetch = (
        torch.empty((2048, 2048), device=device, dtype=torch.bfloat16)
        if with_prefetch
        else None
    )

    run_pdl_kv_b_v(
        attended,
        weights,
        out,
        real_heads=real_heads,
        prefetch_tensor=prefetch,
        prefetch_max_bytes=2 << 20 if with_prefetch else 0,
        use_pdl=True,
        launch_dependents=True,
    )
    torch.cuda.synchronize(device)

    ref = torch.zeros((rows, heads, 256), device=device, dtype=torch.float32)
    ref[:, :real_heads, :] = torch.einsum(
        "mhk,hnk->mhn",
        attended[:, :real_heads, :].float(),
        weights.float(),
    )
    if out_dtype == torch.float32:
        torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)
    else:
        torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
    if real_heads < heads:
        assert torch.all(out[:, real_heads:, :] == 0)


def test_pdl_l2_fill_and_kv_b_v_cuda_graph_replay() -> None:
    device = require_b12x()
    gen = torch.Generator(device=device).manual_seed(99)
    attended = torch.randn(
        (16, 64, 512), device=device, dtype=torch.bfloat16, generator=gen
    )
    weights = torch.randn(
        (64, 256, 512), device=device, dtype=torch.bfloat16, generator=gen
    )
    prefetch_a = torch.empty((1024, 1024), device=device, dtype=torch.bfloat16)
    prefetch_b = torch.empty((512, 1024), device=device, dtype=torch.bfloat16)
    out_graph = torch.empty((16, 64, 256), device=device, dtype=torch.float32)

    # Warmup outside capture.
    run_pdl_l2_fill(
        (prefetch_a, prefetch_b),
        max_bytes=(2 << 20, 1 << 20),
        ctas=32,
        threads=256,
        use_pdl=True,
        wait_pdl=True,
        launch_dependents=False,
    )
    run_pdl_kv_b_v(attended, weights, out_graph, use_pdl=True, launch_dependents=True)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_pdl_l2_fill(
            (prefetch_a, prefetch_b),
            max_bytes=(2 << 20, 1 << 20),
            ctas=32,
            threads=256,
            use_pdl=True,
            wait_pdl=True,
            launch_dependents=False,
        )
        run_pdl_kv_b_v(
            attended, weights, out_graph, use_pdl=True, launch_dependents=True
        )

    # Mutate inputs and replay, asserting exact parity with eager execution.
    attended.copy_(
        torch.randn((16, 64, 512), device=device, dtype=torch.bfloat16, generator=gen)
    )
    out_graph.zero_()
    graph.replay()
    torch.cuda.synchronize(device)

    out_eager = torch.empty_like(out_graph)
    run_pdl_kv_b_v(attended, weights, out_eager, use_pdl=True, launch_dependents=True)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_graph, out_eager, rtol=0, atol=0)


def test_pdl_l2_fill_sass_retains_256b_loads_before_acqbulk() -> None:
    """Verify ptxas does not DCE the 256-bit GDDR7->L2 loads in PdlL2FillKernel."""
    device = require_b12x()
    compiled = _compile_pdl_l2_fill(
        ctas=64,
        threads=256,
        use_pdl=True,
        wait_pdl=True,
        launch_dependents=False,
        device_ordinal=device.index,
    )
    load_programs(compiled)
    pks = program_keys(compiled)
    assert len(pks) >= 1

    cache_dir = (
        str(_b12x_compiler._cute_compile_cache_dir())
        if hasattr(_b12x_compiler, "_cute_compile_cache_dir")
        else str(_b12x_compiler._disk_cache_root())
        if hasattr(_b12x_compiler, "_disk_cache_root")
        else os.path.expanduser("~/.cache/b12x")
    )
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    assert Path(cuobjdump).exists(), f"cuobjdump not found at {cuobjdump}"

    inspected = 0
    for pk in pks:
        for obj_path in glob.glob(
            os.path.join(cache_dir, "**", f"*{pk.key}*.o"), recursive=True
        ):
            data = Path(obj_path).read_bytes()
            pos = data.find(b"\x50\xed\x55\xba")
            if pos < 0:
                continue
            _, _, header_sz, fat_sz = struct.unpack_from("<IHHQ", data, pos)
            fatbin = data[pos : pos + header_sz + fat_sz]
            with tempfile.NamedTemporaryFile(suffix=".fatbin") as fb_file:
                fb_file.write(fatbin)
                fb_file.flush()
                sass_out = subprocess.check_output(
                    [cuobjdump, "--dump-sass", fb_file.name], text=True
                )
            ldg256_before_acq = 0
            saw_acqbulk = False
            for line in sass_out.splitlines():
                if "ACQBULK" in line:
                    saw_acqbulk = True
                    break
                if "LDG.E.NA" in line and ".256" in line:
                    ldg256_before_acq += 1
            assert saw_acqbulk, "Expected ACQBULK (griddepcontrol.wait) in SASS"
            assert ldg256_before_acq >= 3, (
                f"Expected >=3 256-bit LDG.E.NA loads before ACQBULK (one per slot), "
                f"got {ldg256_before_acq}\nSASS:\n{sass_out}"
            )
            inspected += 1
    assert inspected >= 1, (
        "Expected at least one compiled PdlL2FillKernel object in disk cache"
    )
