"""CUDA parity and graph-replay tests for in-tree Hadamard-128 and MUL1 trellis_linear."""

from __future__ import annotations

import pytest
import torch

from b12x.gemm import trellis_linear
from b12x.moe._shared.kernels.w4a16.kernel.hadamard128 import make_in_tree_hadamard_128
from b12x.moe._shared.trellis_codebooks import trellis_tile_i16
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared

from ..moe.test_w4a16_ungated_mixed_mul1 import (
    _dequantize_mul1_matrix,
    _hadamard_128,
    _mul1_lut_fp16,
    _sm12x_available,
)


def _ref_had128(
    x: torch.Tensor,
    pre: torch.Tensor | None,
    post: torch.Tensor | None,
    scale: float,
    h128: torch.Tensor,
) -> torch.Tensor:
    y = x.float()
    if pre is not None:
        y = y * pre.float().unsqueeze(0)
    rows, cols = y.shape
    y = (y.reshape(rows, cols // 128, 128) @ h128).reshape(rows, cols) * float(scale)
    if post is not None:
        y = y * post.float().unsqueeze(0)
    return y.half()


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
@pytest.mark.parametrize("has_pre", [False, True])
@pytest.mark.parametrize("has_post", [False, True])
@pytest.mark.parametrize("rows,cols", [(1, 128), (16, 2048), (64, 8192)])
def test_in_tree_hadamard_128_parity(
    has_pre: bool, has_post: bool, rows: int, cols: int
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(123 + rows + cols)
    x = (torch.randn((rows, cols), generator=gen) * 0.5).to(
        device=device, dtype=torch.float16
    )
    pre = (
        (torch.randn((cols,), generator=gen) * 0.25 + 1.0).to(
            device=device, dtype=torch.float16
        )
        if has_pre
        else None
    )
    post = (
        (torch.randn((cols,), generator=gen) * 0.25 + 1.0).to(
            device=device, dtype=torch.float16
        )
        if has_post
        else None
    )
    out = torch.empty_like(x)
    had = make_in_tree_hadamard_128()
    had(x, out, pre, post, 1.0)
    torch.cuda.synchronize(device)

    ref = _ref_had128(x, pre, post, 1.0, _hadamard_128(device))
    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    rel = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    assert float(rel) < 5e-3


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
@pytest.mark.parametrize(
    "k,n,bits,m",
    [
        (8192, 2560, 6, 1),
        (8192, 2560, 6, 16),
        (2048, 8192, 5, 16),
        (8192, 2048, 5, 128),
        (8192, 8192, 5, 16),
    ],
)
def test_trellis_linear_mul1_in_tree_had128_and_cudagraph(
    k: int, n: int, bits: int, m: int
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(700 + k + n + bits + m)
    tile_words = trellis_tile_i16(bits)
    trellis = torch.randint(
        -32768, 32767, (k // 16, n // 16, tile_words), generator=gen, dtype=torch.int16
    ).to(device=device)
    suh = (torch.randn((k,), generator=gen) * 0.1 + 1.0).to(
        device=device, dtype=torch.float16
    )
    svh = (torch.randn((n,), generator=gen) * 0.1 + 1.0).to(
        device=device, dtype=torch.float16
    )
    weight = trellis_linear.prepare_weight(
        trellis, suh, svh, codebook="mul1", params_dtype=torch.float16
    )
    x = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    input_f16 = torch.empty((m, k), dtype=torch.float16, device=device)
    rotated_f16 = torch.empty((m, k), dtype=torch.float16, device=device)
    gemm_output = torch.empty((m, n), dtype=torch.float16, device=device)
    output_f16 = torch.empty((m, n), dtype=torch.float16, device=device)

    query = trellis_linear.query_from_weight(
        weight,
        max_rows=m,
        input_dtype=torch.bfloat16,
        output_mode="provided",
        c_tmp_mode="internal",
        hadamard_128=None,
        gemm_output_provided=True,
        input_f16_provided=True,
        rotated_f16_provided=True,
        output_f16_provided=True,
    )
    pl = trellis_linear.plan(query, weight=weight, hadamard_128=None)

    def _make_call(state):
        return PreparedCall(
            run=lambda: state.run(
                x,
                output=out,
                gemm_output=gemm_output,
                input_f16=input_f16,
                rotated_f16=rotated_f16,
                output_f16=output_f16,
            ),
            produce=lambda: None,
        )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare((pl.request(name=f"tl_{k}_{n}_{bits}_{m}", prepare_call=_make_call),))
        state = require_prepared(pl, "gemm.trellis_linear", device)
        assert len(state.__b12x_dependencies__) == 3  # gemm + had128_pre + had128_post

        # Warm and capture CUDA graph with zero allocations inside capture.
        state.run(
            x,
            output=out,
            gemm_output=gemm_output,
            input_f16=input_f16,
            rotated_f16=rotated_f16,
            output_f16=output_f16,
        )
        torch.cuda.synchronize(device)
        out_eager = out.clone()

        graph = torch.cuda.CUDAGraph()
        out.fill_(float("nan"))
        with torch.cuda.graph(graph):
            state.run(
                x,
                output=out,
                gemm_output=gemm_output,
                input_f16=input_f16,
                rotated_f16=rotated_f16,
                output_f16=output_f16,
            )
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        assert torch.equal(out, out_eager)

    lut = _mul1_lut_fp16(device)
    h128 = _hadamard_128(device)
    w_ref = _dequantize_mul1_matrix(trellis, bits, suh, svh, lut, h128)
    y_ref = x.float() @ w_ref.transpose(0, 1)
    rel = (out.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6)
    assert float(rel) < 2e-2, f"rel_err={float(rel)}"
