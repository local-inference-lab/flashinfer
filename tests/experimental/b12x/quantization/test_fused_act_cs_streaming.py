"""Tests for .cs streaming dead-input loads in FusedActNvfp4Kernel and FusedActMxfp8Kernel."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import torch

from tests.experimental.b12x.conftest import require_b12x


def test_fused_act_compile_spec_versions_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from b12x.quantization.mxfp8 import _fused_act_mxfp8 as mxfp8_mod
    from b12x.quantization.nvfp4 import _fused_act_nvfp4 as nvfp4_mod

    nvfp4_specs = []
    mxfp8_specs = []

    def _fake_nvfp4_compile(kernel, *_args, compile_spec=None, **_kwargs):
        nvfp4_specs.append((kernel, compile_spec))

        def raw(*_call_args):
            return None

        return raw

    def _fake_mxfp8_compile(kernel, *_args, compile_spec=None, **_kwargs):
        mxfp8_specs.append((kernel, compile_spec))

        def raw(*_call_args):
            return None

        return raw

    monkeypatch.setattr(nvfp4_mod, "b12x_compile", _fake_nvfp4_compile)
    monkeypatch.setattr(nvfp4_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mxfp8_mod, "b12x_compile", _fake_mxfp8_compile)

    nvfp4_mod.clear_fused_act_nvfp4_cache()
    mxfp8_mod.clear_fused_act_mxfp8_cache()
    try:
        nvfp4_mod.compile_fused_act_nvfp4(
            intermediate_size=4096,
            activation="silu_and_mul",
            max_m=256,
            device_ordinal=0,
        )
        mxfp8_mod.compile_fused_act_mxfp8(
            intermediate_size=4096,
            activation="silu_and_mul",
            max_m=256,
            device_ordinal=0,
        )
        assert len(nvfp4_specs) == 1
        assert nvfp4_specs[0][1].kernel_id == "quantization.fused_act_nvfp4"
        assert nvfp4_specs[0][1].version == 3
        assert len(mxfp8_specs) == 1
        assert mxfp8_specs[0][1].kernel_id == "quantization.fused_act_mxfp8"
        assert mxfp8_specs[0][1].version == 4
    finally:
        nvfp4_mod.clear_fused_act_nvfp4_cache()
        mxfp8_mod.clear_fused_act_mxfp8_cache()


@pytest.mark.parametrize(
    ("activation", "inter", "dynamic_gs"),
    [
        ("silu_and_mul", 4096, False),
        ("silu_and_mul", 2048, True),
        ("silu_and_mul", 6144, True),
        ("relu2", 2048, False),
    ],
)
def test_fused_act_nvfp4_cs_cudagraph_replay_parity(
    activation: str,
    inter: int,
    dynamic_gs: bool,
) -> None:
    require_b12x()
    from b12x.quantization.nvfp4._fused_act_nvfp4 import (
        FUSED_ACT_NVFP4_GATED_ACTIVATIONS,
        compile_fused_act_nvfp4,
        fused_act_nvfp4_scale_shape,
        launch_fused_act_nvfp4,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    rows = 37
    in_width = inter * 2 if activation in FUSED_ACT_NVFP4_GATED_ACTIVATIONS else inter
    torch.manual_seed(100 + inter + int(dynamic_gs))
    x = torch.randn((rows, in_width), dtype=torch.bfloat16, device=device)
    gs_in = (
        None if dynamic_gs else torch.tensor([1.25], dtype=torch.float32, device=device)
    )
    gs_out = (
        torch.empty((rows,), dtype=torch.float32, device=device) if dynamic_gs else None
    )
    sf_shape = fused_act_nvfp4_scale_shape(rows, inter, scale_layout="swizzled_128x4")
    fp4_eager = torch.empty((rows, inter // 2), dtype=torch.uint8, device=device)
    sf_eager = torch.empty(sf_shape, dtype=torch.uint8, device=device)
    gs_eager = torch.empty_like(gs_out) if gs_out is not None else None

    bundle = compile_fused_act_nvfp4(
        intermediate_size=inter,
        activation=activation,
        dynamic_global_scale=dynamic_gs,
        max_m=rows,
        device_ordinal=device.index,
    )
    launch_fused_act_nvfp4(
        x=x,
        fp4_out=fp4_eager,
        scale_out=sf_eager,
        activation=activation,
        global_scale=gs_in,
        global_scale_out=gs_eager,
        compiled=bundle,
    )
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        fp4_graph = torch.empty_like(fp4_eager)
        sf_graph = torch.empty_like(sf_eager)
        gs_graph = torch.empty_like(gs_out) if gs_out is not None else None
        launch_fused_act_nvfp4(
            x=x,
            fp4_out=fp4_graph,
            scale_out=sf_graph,
            activation=activation,
            global_scale=gs_in,
            global_scale_out=gs_graph,
            compiled=bundle,
        )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch_fused_act_nvfp4(
            x=x,
            fp4_out=fp4_graph,
            scale_out=sf_graph,
            activation=activation,
            global_scale=gs_in,
            global_scale_out=gs_graph,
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
    ("activation", "inter"),
    [
        ("silu_and_mul", 4096),
        ("relu2", 2048),
    ],
)
def test_fused_act_mxfp8_cs_cudagraph_replay_parity(
    activation: str,
    inter: int,
) -> None:
    require_b12x()
    from b12x.quantization.mxfp8._fused_act_mxfp8 import (
        FUSED_ACT_MXFP8_GATED_ACTIVATIONS,
        compile_fused_act_mxfp8,
        fused_act_mxfp8_scale_shape,
        launch_fused_act_mxfp8,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    rows = 37
    in_width = inter * 2 if activation in FUSED_ACT_MXFP8_GATED_ACTIVATIONS else inter
    torch.manual_seed(200 + inter)
    x = torch.randn((rows, in_width), dtype=torch.bfloat16, device=device)
    sf_shape = fused_act_mxfp8_scale_shape(rows, inter, scale_layout="swizzled_128x4")
    q_eager = torch.empty((rows, inter), dtype=torch.float8_e4m3fn, device=device)
    sf_eager = torch.empty(sf_shape, dtype=torch.uint8, device=device)

    bundle = compile_fused_act_mxfp8(
        intermediate_size=inter,
        activation=activation,
        max_m=rows,
        device_ordinal=device.index,
    )
    launch_fused_act_mxfp8(
        x,
        q_eager,
        sf_eager,
        activation=activation,
        compiled=bundle,
    )
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        q_graph = torch.empty_like(q_eager)
        sf_graph = torch.empty_like(sf_eager)
        launch_fused_act_mxfp8(
            x,
            q_graph,
            sf_graph,
            activation=activation,
            compiled=bundle,
        )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch_fused_act_mxfp8(
            x,
            q_graph,
            sf_graph,
            activation=activation,
            compiled=bundle,
        )

    with torch.cuda.stream(stream):
        q_graph.view(torch.uint8).fill_(0xA5)
        sf_graph.fill_(0x5A)
        before = torch.cuda.memory_allocated(device)
        graph.replay()
        after = torch.cuda.memory_allocated(device)
    stream.synchronize()

    assert after == before
    assert torch.equal(q_graph.view(torch.uint8), q_eager.view(torch.uint8))
    assert torch.equal(sf_graph, sf_eager)


def test_fused_act_nvfp4_and_mxfp8_cubin_sass_cs_and_zero_stack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    require_b12x()
    from b12x._lib import compiler as b12x_compiler
    from b12x.quantization.mxfp8 import _fused_act_mxfp8 as mxfp8_mod
    from b12x.quantization.nvfp4 import _fused_act_nvfp4 as nvfp4_mod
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
        ("nvfp4_silu_static", "nvfp4", "silu_and_mul", 4096, False, 4),
        ("nvfp4_silu_dyn_reg", "nvfp4", "silu_and_mul", 2048, True, 4),
        ("nvfp4_silu_dyn_smem", "nvfp4", "silu_and_mul", 6144, True, 4),
        ("nvfp4_relu2_static", "nvfp4", "relu2", 2048, False, 2),
        ("mxfp8_silu", "mxfp8", "silu_and_mul", 4096, False, 2),
        ("mxfp8_relu2", "mxfp8", "relu2", 2048, False, 1),
    ]
    try:
        for label, kind, act, inter, dyn_gs, min_ldg_ef in cases:
            case_dir = tmp_path / label
            case_dir.mkdir()
            monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(case_dir))
            b12x_compiler.clear_compile_cache()
            if kind == "nvfp4":
                nvfp4_mod.clear_fused_act_nvfp4_cache()
                nvfp4_mod.compile_fused_act_nvfp4(
                    intermediate_size=inter,
                    activation=act,
                    dynamic_global_scale=dyn_gs,
                    max_m=256,
                    device_ordinal=device.index,
                )
            else:
                mxfp8_mod.clear_fused_act_mxfp8_cache()
                mxfp8_mod.compile_fused_act_mxfp8(
                    intermediate_size=inter,
                    activation=act,
                    max_m=256,
                    device_ordinal=device.index,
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
            assert ldg128_ef >= min_ldg_ef, (
                f"{label}: expected >= {min_ldg_ef} LDG.*.EF.128, got {ldg128_ef}"
            )
            assert stg_ef == 0, (
                f"{label}: expected STG.*.EF == 0 on live outputs, got {stg_ef}"
            )
    finally:
        b12x_compiler.clear_compile_cache()
        nvfp4_mod.clear_fused_act_nvfp4_cache()
        mxfp8_mod.clear_fused_act_mxfp8_cache()
