"""Tests for .cs streaming dead-input loads in b12x._lib.quant.mxfp8_rows."""

from __future__ import annotations

import re
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from tests.experimental.b12x.conftest import require_b12x


def test_mxfp8_rows_compile_spec_versions_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.quant import mxfp8_rows as mod

    captured = []

    def _fake_compile(kernel, *_args, compile_spec=None, **_kwargs):
        captured.append((kernel, compile_spec))

        def raw(*_call_args):
            return None

        return raw

    monkeypatch.setattr(mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "get_active_sm_count", lambda *_a, **_kw: 48)
    monkeypatch.setattr(mod.torch.cuda, "device", lambda *_a: nullcontext())

    mod._get_compiled_mxfp8_rows_quant.cache_clear()
    mod._get_compiled_swiglu_mxfp8_rows_quant.cache_clear()
    mod._get_compiled_quantize_pack_ffn_shard.cache_clear()
    try:
        mod._get_compiled_mxfp8_rows_quant(
            4096,
            torch.bfloat16,
            4,
            256,
            "linear",
            0.0,
            False,
            write_scale_rows=True,
            device_ordinal=0,
        )
        mod._get_compiled_swiglu_mxfp8_rows_quant(
            4096,
            4096,
            4,
            128,
            float("inf"),
            False,
            False,
            1.0,
            0.0,
            0.0,
            False,
            True,
            device_ordinal=0,
        )
        mod._get_compiled_quantize_pack_ffn_shard(4096, 8, device_ordinal=0)
        assert [(spec.kernel_id, spec.version) for _, spec in captured] == [
            ("gemm.mxfp8_quant_cute", 7),
            ("gemm.swiglu_mxfp8_quant_cute", 6),
            ("gemm.quantize_pack_ffn_shard_cute", 3),
        ]
    finally:
        mod._get_compiled_mxfp8_rows_quant.cache_clear()
        mod._get_compiled_swiglu_mxfp8_rows_quant.cache_clear()
        mod._get_compiled_quantize_pack_ffn_shard.cache_clear()


@pytest.mark.parametrize(
    ("rows", "expected_m", "k"),
    [
        (4, 4, 4096),
        (37, 64, 4096),
        (37, 64, 8192),
    ],
)
def test_quantize_mxfp8_rows_cs_cudagraph_replay_parity(
    rows: int, expected_m: int, k: int
) -> None:
    require_b12x()
    from b12x.quantization.mxfp8.api import (
        dense_rows_storage_shapes,
        quantize_mxfp8_rows_cute,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(500 + rows + k)
    src = torch.randn((rows, k), dtype=torch.bfloat16, device=device)
    v_shape, sr_shape, sm_shape = dense_rows_storage_shapes(rows, k)
    v_eager = torch.empty(v_shape, dtype=torch.float8_e4m3fn, device=device)
    sr_eager = torch.empty(sr_shape, dtype=torch.uint8, device=device)
    sm_eager = torch.empty(sm_shape, dtype=torch.uint8, device=device)

    quantize_mxfp8_rows_cute(src, v_eager, sr_eager, sm_eager, expected_m=expected_m)
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        v_graph = torch.empty_like(v_eager)
        sr_graph = torch.empty_like(sr_eager)
        sm_graph = torch.empty_like(sm_eager)
        quantize_mxfp8_rows_cute(
            src, v_graph, sr_graph, sm_graph, expected_m=expected_m
        )
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        quantize_mxfp8_rows_cute(
            src, v_graph, sr_graph, sm_graph, expected_m=expected_m
        )

    with torch.cuda.stream(stream):
        v_graph.view(torch.uint8).fill_(0xA5)
        sr_graph.fill_(0x5A)
        sm_graph.fill_(0x3C)
        before = torch.cuda.memory_allocated(device)
        graph.replay()
        after = torch.cuda.memory_allocated(device)
    stream.synchronize()

    assert after == before
    assert torch.equal(v_graph.view(torch.uint8), v_eager.view(torch.uint8))
    assert torch.equal(sr_graph, sr_eager)
    assert torch.equal(sm_graph, sm_eager)


def test_swiglu_and_pack_ffn_shard_mxfp8_cs_cudagraph_replay_parity() -> None:
    require_b12x()
    from b12x._lib.quant.mxfp8_rows import (
        quantize_pack_ffn_shard_cute,
        swiglu_quantize_mxfp8_rows_cute,
    )
    from b12x.quantization.mxfp8.api import dense_rows_storage_shapes

    device = torch.device("cuda", torch.cuda.current_device())
    rows, width, top_k = 37, 4096, 8
    torch.manual_seed(600 + rows + width)
    gate_up = torch.randn((rows, 2 * width), dtype=torch.bfloat16, device=device)
    v_shape, sr_shape, sm_shape = dense_rows_storage_shapes(rows, width)
    v_eager = torch.empty(v_shape, dtype=torch.float8_e4m3fn, device=device)
    sr_eager = torch.empty(sr_shape, dtype=torch.uint8, device=device)
    sm_eager = torch.empty(sm_shape, dtype=torch.uint8, device=device)

    swiglu_quantize_mxfp8_rows_cute(gate_up, v_eager, sr_eager, sm_eager, expected_m=64)

    normed = torch.randn((rows, width), dtype=torch.bfloat16, device=device)
    route_ids = torch.randint(0, 64, (rows, top_k), dtype=torch.int32, device=device)
    route_weights = torch.rand((rows, top_k), dtype=torch.float32, device=device)
    total_bytes = width + width // 32 + 8 * top_k
    pack_eager = torch.empty((rows * total_bytes,), dtype=torch.uint8, device=device)
    quantize_pack_ffn_shard_cute(normed, route_ids, route_weights, pack_eager)
    torch.cuda.synchronize(device)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        v_graph = torch.empty_like(v_eager)
        sr_graph = torch.empty_like(sr_eager)
        sm_graph = torch.empty_like(sm_eager)
        pack_graph = torch.empty_like(pack_eager)
        swiglu_quantize_mxfp8_rows_cute(
            gate_up, v_graph, sr_graph, sm_graph, expected_m=64
        )
        quantize_pack_ffn_shard_cute(normed, route_ids, route_weights, pack_graph)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        swiglu_quantize_mxfp8_rows_cute(
            gate_up, v_graph, sr_graph, sm_graph, expected_m=64
        )
        quantize_pack_ffn_shard_cute(normed, route_ids, route_weights, pack_graph)

    with torch.cuda.stream(stream):
        v_graph.view(torch.uint8).fill_(0xA5)
        sr_graph.fill_(0x5A)
        sm_graph.fill_(0x3C)
        pack_graph.fill_(0x69)
        before = torch.cuda.memory_allocated(device)
        graph.replay()
        after = torch.cuda.memory_allocated(device)
    stream.synchronize()

    assert after == before
    assert torch.equal(v_graph.view(torch.uint8), v_eager.view(torch.uint8))
    assert torch.equal(sr_graph, sr_eager)
    assert torch.equal(sm_graph, sm_eager)
    assert torch.equal(pack_graph, pack_eager)


def test_mxfp8_rows_cubin_sass_cs_and_zero_stack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    require_b12x()
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib.quant import mxfp8_rows as mod
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    op_re = re.compile(r"\*/\s*(?:@!?U?P(?:\d+|T)\s+)?([A-Z0-9_.]+)")

    cases = [
        ("rows_sw4", ".128", 1),
        ("rows_sw8", ".64", 1),
        ("swiglu_sw4", ".128", 2),
        ("pack_ffn_shard", ".128", 1),
    ]
    try:
        for label, width_tok, min_ef in cases:
            case_dir = tmp_path / label
            case_dir.mkdir()
            monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(case_dir))
            b12x_compiler.clear_compile_cache()
            mod._get_compiled_mxfp8_rows_quant.cache_clear()
            mod._get_compiled_swiglu_mxfp8_rows_quant.cache_clear()
            mod._get_compiled_quantize_pack_ffn_shard.cache_clear()
            if label == "rows_sw4":
                mod._get_compiled_mxfp8_rows_quant(
                    4096,
                    torch.bfloat16,
                    4,
                    256,
                    "linear",
                    0.0,
                    False,
                    write_scale_rows=True,
                )
            elif label == "rows_sw8":
                mod._get_compiled_mxfp8_rows_quant(
                    4096,
                    torch.bfloat16,
                    8,
                    128,
                    "linear",
                    0.0,
                    False,
                    write_scale_rows=True,
                )
            elif label == "swiglu_sw4":
                mod._get_compiled_swiglu_mxfp8_rows_quant(
                    4096,
                    4096,
                    4,
                    128,
                    float("inf"),
                    False,
                    False,
                    1.0,
                    0.0,
                    0.0,
                    False,
                    True,
                )
            else:
                mod._get_compiled_quantize_pack_ffn_shard(4096, 8)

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
            ldg_ef = sum(
                1
                for op in ops
                if op.startswith("LDG") and ".EF" in op and width_tok in op
            )
            stg_ef = sum(1 for op in ops if op.startswith("STG") and ".EF" in op)
            assert ldg_ef >= min_ef, (
                f"{label}: expected >= {min_ef} LDG.*{width_tok}.EF, got {ldg_ef}"
            )
            assert stg_ef == 0, (
                f"{label}: expected STG.*.EF == 0 on live outputs, got {stg_ef}"
            )
    finally:
        b12x_compiler.clear_compile_cache()
        mod._get_compiled_mxfp8_rows_quant.cache_clear()
        mod._get_compiled_swiglu_mxfp8_rows_quant.cache_clear()
        mod._get_compiled_quantize_pack_ffn_shard.cache_clear()
