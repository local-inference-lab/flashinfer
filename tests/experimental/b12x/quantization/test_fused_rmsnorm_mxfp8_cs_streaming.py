"""Tests for .cs streaming dead-input loads in FusedRmsNormMxfp8Kernel."""

from __future__ import annotations

import re
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from tests.experimental.b12x.conftest import require_b12x


def test_fused_rmsnorm_mxfp8_compile_spec_version_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.quantization.mxfp8 import _fused_rmsnorm_mxfp8 as mod

    captured = []

    def _fake_compile(kernel, *_args, compile_spec=None, **_kwargs):
        captured.append((kernel, compile_spec))

        def raw(*_call_args):
            return None

        return raw

    monkeypatch.setattr(mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "_forbid_cold_compile_during_capture", lambda *_a: None)
    monkeypatch.setattr(mod, "is_supported", lambda *_a, **_kw: True)
    monkeypatch.setattr(mod.torch.cuda, "device", lambda *_a: nullcontext())

    mod.clear_fused_rmsnorm_mxfp8_cache()
    try:
        mod.compile_fused_rmsnorm_mxfp8(0, 4096, use_pdl=False)
        assert len(captured) == 1
        assert captured[0][1].kernel_id == "quantization.fused_rmsnorm_mxfp8"
        assert captured[0][1].version == 2
    finally:
        mod.clear_fused_rmsnorm_mxfp8_cache()


@pytest.mark.parametrize(
    ("k", "fuse_residual", "use_pdl"),
    [
        (4096, False, False),
        (4096, True, False),
        (4096, False, True),
        (8192, False, False),
        (8192, True, True),
    ],
)
def test_fused_rmsnorm_mxfp8_cs_cudagraph_replay_parity(
    k: int,
    fuse_residual: bool,
    use_pdl: bool,
) -> None:
    require_b12x()
    from b12x.quantization.mxfp8._fused_rmsnorm_mxfp8 import (
        allocate_fused_rmsnorm_mxfp8_outputs,
        compile_fused_rmsnorm_mxfp8,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    rows = 37
    torch.manual_seed(300 + k + int(fuse_residual) * 13 + int(use_pdl) * 5)
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=device)
    weight = 1.0 + 0.1 * torch.randn((k,), dtype=torch.bfloat16, device=device)
    res_init = (
        torch.randn((rows, k), dtype=torch.bfloat16, device=device)
        if fuse_residual
        else None
    )

    prepared = compile_fused_rmsnorm_mxfp8(
        device.index,
        k,
        fuse_residual=fuse_residual,
        use_pdl=use_pdl,
    )
    eager_out = allocate_fused_rmsnorm_mxfp8_outputs(
        rows,
        k,
        device=device,
        fuse_residual=fuse_residual,
    )
    if eager_out.residual_out is not None and res_init is not None:
        eager_out.residual_out.copy_(res_init)
    prepared.run(
        x,
        weight,
        residual=eager_out.residual_out,
        outputs=eager_out,
    )
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        graph_out = allocate_fused_rmsnorm_mxfp8_outputs(
            rows,
            k,
            device=device,
            fuse_residual=fuse_residual,
        )
        if graph_out.residual_out is not None and res_init is not None:
            graph_out.residual_out.copy_(res_init)
        prepared.run(
            x,
            weight,
            residual=graph_out.residual_out,
            outputs=graph_out,
        )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        prepared.run(
            x,
            weight,
            residual=graph_out.residual_out,
            outputs=graph_out,
        )

    with torch.cuda.stream(stream):
        graph_out.q_out.view(torch.uint8).fill_(0xA5)
        graph_out.scale_out.view(torch.uint8).fill_(0x5A)
        if graph_out.residual_out is not None and res_init is not None:
            graph_out.residual_out.copy_(res_init)
        before = torch.cuda.memory_allocated(device)
        graph.replay()
        after = torch.cuda.memory_allocated(device)
    stream.synchronize()

    assert after == before
    assert torch.equal(
        graph_out.q_out.view(torch.uint8), eager_out.q_out.view(torch.uint8)
    )
    assert torch.equal(
        graph_out.scale_out.view(torch.uint8), eager_out.scale_out.view(torch.uint8)
    )
    if graph_out.residual_out is not None and eager_out.residual_out is not None:
        assert torch.equal(
            graph_out.residual_out.view(torch.uint16),
            eager_out.residual_out.view(torch.uint16),
        )


def test_fused_rmsnorm_mxfp8_cubin_sass_cs_and_zero_stack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    require_b12x()
    from b12x._lib import compiler as b12x_compiler
    from b12x.quantization.mxfp8 import _fused_rmsnorm_mxfp8 as mod
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    device = torch.device("cuda", torch.cuda.current_device())
    op_re = re.compile(r"\*/\s*(?:@!?U?P(?:\d+|T)\s+)?([A-Z0-9_.]+)")

    cases = [
        ("k4096_nores_nopdl", {"k": 4096, "fuse_residual": False, "use_pdl": False}),
        ("k4096_res_nopdl", {"k": 4096, "fuse_residual": True, "use_pdl": False}),
        ("k4096_nores_pdl", {"k": 4096, "fuse_residual": False, "use_pdl": True}),
        ("k8192_nores_pdl", {"k": 8192, "fuse_residual": False, "use_pdl": True}),
        ("k8192_res_pdl", {"k": 8192, "fuse_residual": True, "use_pdl": True}),
    ]
    ef_by_label: dict[str, int] = {}
    try:
        for label, kwargs in cases:
            case_dir = tmp_path / label
            case_dir.mkdir()
            monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(case_dir))
            b12x_compiler.clear_compile_cache()
            mod.clear_fused_rmsnorm_mxfp8_cache()
            mod.compile_fused_rmsnorm_mxfp8(device.index, **kwargs)

            objs = sorted(case_dir.rglob("*.o"))
            assert len(objs) >= 1, f"{label}: expected compiled .o in {case_dir}"
            cubins = _extract_em_cuda_cubins(objs[0])
            assert len(cubins) >= 1, f"{label}: expected EM_CUDA cubin in {objs[0]}"
            cubin_path = case_dir / f"{label}.cubin"
            cubin_path.write_bytes(cubins[0])

            out = subprocess.run(
                [cuobjdump, "--dump-resource-usage", "--dump-sass", str(cubin_path)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            stack_m = re.search(r"STACK:(\d+)", out)
            assert stack_m is not None and int(stack_m.group(1)) == 0, (
                f"{label}: non-zero stack frame: {out[:400]}"
            )
            ops = [m.group(1) for m in op_re.finditer(out)]
            ldg64_ef = sum(
                1 for op in ops if op.startswith("LDG") and ".EF" in op and ".64" in op
            )
            stg_ef = sum(1 for op in ops if op.startswith("STG") and ".EF" in op)
            ef_by_label[label] = ldg64_ef
            assert ldg64_ef >= 1, f"{label}: expected >= 1 LDG.*.64.EF, got {ldg64_ef}"
            assert stg_ef == 0, (
                f"{label}: expected STG.*.EF == 0 on live outputs, got {stg_ef}"
            )
        # Residual loads stay default-cached, so fuse_residual=True adds 0 LDG.EF.
        assert ef_by_label["k4096_res_nopdl"] == ef_by_label["k4096_nores_nopdl"]
        assert ef_by_label["k8192_res_pdl"] == ef_by_label["k8192_nores_pdl"]
    finally:
        b12x_compiler.clear_compile_cache()
        mod.clear_fused_rmsnorm_mxfp8_cache()
