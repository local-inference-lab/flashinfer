"""Tests for .cs streaming dead-input loads in FusedGatedRmsNormNvfp4Kernel and FusedRmsNormNvfp4Kernel."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import torch

from tests.experimental.b12x.conftest import require_b12x


def test_fused_rmsnorm_nvfp4_compile_spec_versions_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.quantization.nvfp4 import _fused_gated_rmsnorm_nvfp4 as gated_mod
    from b12x.quantization.nvfp4 import _fused_rmsnorm as rms_mod

    gated_specs = []
    rms_specs = []

    def _fake_gated_compile(kernel, *_args, compile_spec=None, **_kwargs):
        gated_specs.append((kernel, compile_spec))

        def raw(*_call_args):
            return None

        return raw

    def _fake_rms_compile(kernel, *_args, compile_spec=None, **_kwargs):
        rms_specs.append((kernel, compile_spec))

        def raw(*_call_args):
            return None

        return raw

    monkeypatch.setattr(gated_mod, "b12x_compile", _fake_gated_compile)
    monkeypatch.setattr(rms_mod, "b12x_compile", _fake_rms_compile)
    monkeypatch.setattr(rms_mod, "current_cuda_stream", lambda: 0)

    gated_mod.clear_fused_gated_rmsnorm_nvfp4_cache()
    rms_mod._COMPILED_CACHE.clear()
    try:
        gated_mod.compile_fused_gated_rmsnorm_nvfp4(
            max_m=256,
            num_heads=32,
            head_dim=128,
            device_ordinal=0,
        )
        rms_mod.compile_fused_rmsnorm_nvfp4(
            max_m=256,
            k=4096,
            device_ordinal=0,
        )
        assert len(gated_specs) == 1
        assert gated_specs[0][1].kernel_id == "quantization.fused_gated_rmsnorm_nvfp4"
        assert gated_specs[0][1].version == 3
        assert len(rms_specs) == 1
        assert rms_specs[0][1].kernel_id == "quantization.fused_rmsnorm_nvfp4"
        assert rms_specs[0][1].version == 2
    finally:
        gated_mod.clear_fused_gated_rmsnorm_nvfp4_cache()
        rms_mod._COMPILED_CACHE.clear()


@pytest.mark.parametrize(
    ("num_heads", "head_dim", "dynamic_gs", "norm_before_gate"),
    [
        (32, 128, False, True),
        (32, 128, True, True),
        (32, 128, False, False),
    ],
)
def test_fused_gated_rmsnorm_nvfp4_cs_cudagraph_replay_parity(
    num_heads: int,
    head_dim: int,
    dynamic_gs: bool,
    norm_before_gate: bool,
) -> None:
    require_b12x()
    from b12x.quantization.nvfp4._fused_gated_rmsnorm_nvfp4 import (
        compile_fused_gated_rmsnorm_nvfp4,
        fused_gated_rmsnorm_nvfp4_scale_shape,
        launch_fused_gated_rmsnorm_nvfp4,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    rows = 37
    hidden_dim = num_heads * head_dim
    torch.manual_seed(100 + hidden_dim + int(dynamic_gs) * 7 + int(norm_before_gate))
    hidden = torch.randn((rows, hidden_dim), dtype=torch.bfloat16, device=device)
    gate = torch.randn((rows, hidden_dim), dtype=torch.bfloat16, device=device)
    weight = 1.0 + 0.1 * torch.randn((head_dim,), dtype=torch.bfloat16, device=device)
    gs_in = (
        None if dynamic_gs else torch.tensor([1.25], dtype=torch.float32, device=device)
    )
    gs_out = (
        torch.empty((rows,), dtype=torch.float32, device=device) if dynamic_gs else None
    )
    sf_shape = fused_gated_rmsnorm_nvfp4_scale_shape(
        rows, num_heads, head_dim, scale_layout="swizzled_128x4"
    )
    fp4_eager = torch.empty((rows, hidden_dim // 2), dtype=torch.uint8, device=device)
    sf_eager = torch.empty(sf_shape, dtype=torch.uint8, device=device)
    gs_eager = torch.empty_like(gs_out) if gs_out is not None else None

    bundle = compile_fused_gated_rmsnorm_nvfp4(
        max_m=rows,
        num_heads=num_heads,
        head_dim=head_dim,
        norm_before_gate=norm_before_gate,
        dynamic_global_scale=dynamic_gs,
        device_ordinal=device.index,
    )
    launch_fused_gated_rmsnorm_nvfp4(
        hidden,
        gate,
        weight,
        fp4_eager,
        sf_eager,
        global_scale=gs_in,
        global_scale_out=gs_eager,
        norm_before_gate=norm_before_gate,
        compiled=bundle,
    )
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        fp4_graph = torch.empty_like(fp4_eager)
        sf_graph = torch.empty_like(sf_eager)
        gs_graph = torch.empty_like(gs_out) if gs_out is not None else None
        launch_fused_gated_rmsnorm_nvfp4(
            hidden,
            gate,
            weight,
            fp4_graph,
            sf_graph,
            global_scale=gs_in,
            global_scale_out=gs_graph,
            norm_before_gate=norm_before_gate,
            compiled=bundle,
        )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch_fused_gated_rmsnorm_nvfp4(
            hidden,
            gate,
            weight,
            fp4_graph,
            sf_graph,
            global_scale=gs_in,
            global_scale_out=gs_graph,
            norm_before_gate=norm_before_gate,
            compiled=bundle,
        )

    with torch.cuda.stream(stream):
        fp4_graph.fill_(0xA5)
        sf_graph.fill_(0x5A)
        if gs_graph is not None:
            gs_graph.fill_(float("nan"))
        before = torch.cuda.memory_allocated(device)
        graph.replay()
        after = torch.cuda.memory_allocated(device)
    stream.synchronize()

    assert after == before
    assert torch.equal(fp4_graph, fp4_eager)
    assert torch.equal(sf_graph, sf_eager)
    if gs_graph is not None and gs_eager is not None:
        assert torch.equal(gs_graph.view(torch.int32), gs_eager.view(torch.int32))


@pytest.mark.parametrize(
    ("k", "fuse_residual", "dynamic_gs"),
    [
        (4096, False, False),
        (4096, True, False),
        (8192, False, False),
        (8192, True, True),
    ],
)
def test_fused_rmsnorm_nvfp4_cs_cudagraph_replay_parity(
    k: int,
    fuse_residual: bool,
    dynamic_gs: bool,
) -> None:
    require_b12x()
    from b12x.quantization.nvfp4._fused_rmsnorm import (
        compile_fused_rmsnorm_nvfp4,
        fused_rmsnorm_nvfp4_scale_shape,
        launch_fused_rmsnorm_nvfp4,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    rows = 37
    torch.manual_seed(200 + k + int(fuse_residual) * 11 + int(dynamic_gs))
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=device)
    weight = 1.0 + 0.1 * torch.randn((k,), dtype=torch.bfloat16, device=device)
    res_init = (
        torch.randn((rows, k), dtype=torch.bfloat16, device=device)
        if fuse_residual
        else None
    )
    gs_in = (
        None if dynamic_gs else torch.tensor([1.25], dtype=torch.float32, device=device)
    )
    gs_out = (
        torch.empty((rows,), dtype=torch.float32, device=device) if dynamic_gs else None
    )
    sf_shape = fused_rmsnorm_nvfp4_scale_shape(rows, k, scale_layout="swizzled_128x4")
    fp4_eager = torch.empty((rows, k // 2), dtype=torch.uint8, device=device)
    sf_eager = torch.empty(sf_shape, dtype=torch.uint8, device=device)
    gs_eager = torch.empty_like(gs_out) if gs_out is not None else None
    res_eager = res_init.clone() if res_init is not None else None

    bundle = compile_fused_rmsnorm_nvfp4(
        max_m=rows,
        k=k,
        fuse_residual=fuse_residual,
        dynamic_global_scale=dynamic_gs,
        device_ordinal=device.index,
    )
    launch_fused_rmsnorm_nvfp4(
        x=x,
        weight=weight,
        fp4_out=fp4_eager,
        scale_out=sf_eager,
        global_scale=gs_in,
        global_scale_out=gs_eager,
        residual=res_eager,
        residual_out=res_eager,
        compiled=bundle,
    )
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        fp4_graph = torch.empty_like(fp4_eager)
        sf_graph = torch.empty_like(sf_eager)
        gs_graph = torch.empty_like(gs_out) if gs_out is not None else None
        res_graph = res_init.clone() if res_init is not None else None
        launch_fused_rmsnorm_nvfp4(
            x=x,
            weight=weight,
            fp4_out=fp4_graph,
            scale_out=sf_graph,
            global_scale=gs_in,
            global_scale_out=gs_graph,
            residual=res_graph,
            residual_out=res_graph,
            compiled=bundle,
        )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch_fused_rmsnorm_nvfp4(
            x=x,
            weight=weight,
            fp4_out=fp4_graph,
            scale_out=sf_graph,
            global_scale=gs_in,
            global_scale_out=gs_graph,
            residual=res_graph,
            residual_out=res_graph,
            compiled=bundle,
        )

    with torch.cuda.stream(stream):
        fp4_graph.fill_(0xA5)
        sf_graph.fill_(0x5A)
        if gs_graph is not None:
            gs_graph.fill_(float("nan"))
        if res_graph is not None and res_init is not None:
            res_graph.copy_(res_init)
        before = torch.cuda.memory_allocated(device)
        graph.replay()
        after = torch.cuda.memory_allocated(device)
    stream.synchronize()

    assert after == before
    assert torch.equal(fp4_graph, fp4_eager)
    assert torch.equal(sf_graph, sf_eager)
    if res_graph is not None and res_eager is not None:
        assert torch.equal(res_graph.view(torch.uint16), res_eager.view(torch.uint16))
    if gs_graph is not None and gs_eager is not None:
        assert torch.equal(gs_graph.view(torch.int32), gs_eager.view(torch.int32))


def test_fused_rmsnorm_nvfp4_cubin_sass_cs_and_zero_stack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    require_b12x()
    from b12x._lib import compiler as b12x_compiler
    from b12x.quantization.nvfp4 import _fused_gated_rmsnorm_nvfp4 as gated_mod
    from b12x.quantization.nvfp4 import _fused_rmsnorm as rms_mod
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    device = torch.device("cuda", torch.cuda.current_device())
    op_re = re.compile(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)")

    cases = [
        (
            "gated_h32_d128_static",
            "gated",
            {"num_heads": 32, "head_dim": 128, "dynamic_global_scale": False},
            4,
        ),
        (
            "gated_h32_d128_dyn",
            "gated",
            {"num_heads": 32, "head_dim": 128, "dynamic_global_scale": True},
            4,
        ),
        ("rms_k4096_nores", "rms", {"k": 4096, "fuse_residual": False}, 2),
        ("rms_k4096_res", "rms", {"k": 4096, "fuse_residual": True}, 2),
        ("rms_k8192_nores", "rms", {"k": 8192, "fuse_residual": False}, 2),
        ("rms_k8192_res", "rms", {"k": 8192, "fuse_residual": True}, 2),
    ]
    ef_by_label: dict[str, int] = {}
    try:
        for label, kind, kwargs, min_ef in cases:
            case_dir = tmp_path / label
            case_dir.mkdir()
            monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(case_dir))
            b12x_compiler.clear_compile_cache()
            if kind == "gated":
                gated_mod.clear_fused_gated_rmsnorm_nvfp4_cache()
                gated_mod.compile_fused_gated_rmsnorm_nvfp4(
                    max_m=256, device_ordinal=device.index, **kwargs
                )
            else:
                rms_mod._COMPILED_CACHE.clear()
                rms_mod.compile_fused_rmsnorm_nvfp4(
                    max_m=256, device_ordinal=device.index, **kwargs
                )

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
            ldg128_ef = sum(
                1 for op in ops if op.startswith("LDG") and ".EF" in op and ".128" in op
            )
            stg_ef = sum(1 for op in ops if op.startswith("STG") and ".EF" in op)
            ef_by_label[label] = ldg128_ef
            assert ldg128_ef >= min_ef, (
                f"{label}: expected >= {min_ef} LDG.*.EF.128, got {ldg128_ef}"
            )
            assert stg_ef == 0, (
                f"{label}: expected STG.*.EF == 0 on live outputs, got {stg_ef}"
            )
        # Residual loads stay default-cached, so fuse_residual=True adds 0 LDG.EF.
        assert ef_by_label["rms_k4096_res"] == ef_by_label["rms_k4096_nores"]
        assert ef_by_label["rms_k8192_res"] == ef_by_label["rms_k8192_nores"]
    finally:
        b12x_compiler.clear_compile_cache()
        gated_mod.clear_fused_gated_rmsnorm_nvfp4_cache()
        rms_mod._COMPILED_CACHE.clear()
