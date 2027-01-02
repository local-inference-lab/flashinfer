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
    gemm_output = torch.empty((m, n), dtype=torch.bfloat16, device=device)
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
        sess.prepare(
            (pl.request(name=f"tl_{k}_{n}_{bits}_{m}", prepare_call=_make_call),)
        )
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


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
def test_in_tree_hadamard_128_bf16_io_avoids_fp16_overflow() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(9001)
    rows, cols = 4, 512
    h128 = _hadamard_128(device)
    had = make_in_tree_hadamard_128()

    # BF16 -> FP16 pre-scale path with activations > FP16 max (65504) and a zero scale channel.
    x_bf16 = (torch.randn((rows, cols), generator=gen) * 100.0).to(
        device=device, dtype=torch.bfloat16
    )
    x_bf16[:, 0] = 100_000.0
    x_bf16[:, 1] = 120_000.0
    pre = torch.full((cols,), 0.0065, dtype=torch.float16, device=device)
    pre[1] = 0.0
    out_f16 = torch.empty((rows, cols), dtype=torch.float16, device=device)
    had(x_bf16, out_f16, pre, None, 1.0)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_f16).all()

    ref_pre = (
        (x_bf16.float() * pre.float().unsqueeze(0)).reshape(rows, cols // 128, 128)
        @ h128
    ).reshape(rows, cols)
    assert torch.allclose(out_f16.float(), ref_pre, atol=2e-2, rtol=2e-2)

    # FP16 -> BF16 post-scale path producing outputs > FP16 max (65504).
    y_f16 = torch.full((rows, cols), 0.0, dtype=torch.float16, device=device)
    y_f16[:, 0] = 40_000.0
    post = torch.full((cols,), 25.0, dtype=torch.float16, device=device)
    out_bf16 = torch.empty((rows, cols), dtype=torch.bfloat16, device=device)
    had(y_f16, out_bf16, None, post, 1.0)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_bf16).all()
    assert float(out_bf16.float().abs().max()) > 70_000.0

    ref_post = (y_f16.float().reshape(rows, cols // 128, 128) @ h128).reshape(
        rows, cols
    ) * post.float().unsqueeze(0)
    assert torch.allclose(out_bf16.float(), ref_post, atol=1e3, rtol=2e-2)


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
def test_trellis_linear_mul1_bf16_overflow_direct_io_and_cudagraph() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(9002)
    k, n, bits, m = 512, 256, 5, 16
    tile_words = trellis_tile_i16(bits)
    trellis = torch.randint(
        -32768, 32767, (k // 16, n // 16, tile_words), generator=gen, dtype=torch.int16
    ).to(device=device)
    suh = torch.full((k,), 0.0065, dtype=torch.float16, device=device)
    suh[1] = 0.0
    svh = (torch.randn((n,), generator=gen) * 0.1 + 1.0).to(
        device=device, dtype=torch.float16
    )
    weight = trellis_linear.prepare_weight(
        trellis, suh, svh, codebook="mul1", params_dtype=torch.float16
    )
    x = (torch.randn((m, k), generator=gen) * 100.0).to(
        device=device, dtype=torch.bfloat16
    )
    x[:, 0] = 100_000.0
    x[:, 1] = 120_000.0
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    rotated_f16 = torch.empty((m, k), dtype=torch.float16, device=device)
    gemm_output = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    query = trellis_linear.query_from_weight(
        weight,
        max_rows=m,
        input_dtype=torch.bfloat16,
        output_mode="provided",
        c_tmp_mode="internal",
        hadamard_128=None,
        gemm_output_provided=True,
        input_f16_provided=False,
        rotated_f16_provided=True,
        output_f16_provided=False,
    )
    pl = trellis_linear.plan(query, weight=weight, hadamard_128=None)

    def _make_call(state):
        return PreparedCall(
            run=lambda: state.run(
                x,
                output=out,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
            ),
            produce=lambda: None,
        )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare((pl.request(name="tl_bf16_overflow", prepare_call=_make_call),))
        state = require_prepared(pl, "gemm.trellis_linear", device)
        state.run(
            x,
            output=out,
            gemm_output=gemm_output,
            rotated_f16=rotated_f16,
        )
        torch.cuda.synchronize(device)
        out_eager = out.clone()
        assert torch.isfinite(out_eager).all()

        graph = torch.cuda.CUDAGraph()
        out.fill_(float("nan"))
        with torch.cuda.graph(graph):
            state.run(
                x,
                output=out,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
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


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
def test_trellis_linear_mul1_bf16_gemm_output_overflow() -> None:
    """Verify BF16 gemm_output prevents FP16 overflow when post-GEMM pre-svh values exceed 65,504."""
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(9003)
    k, n, bits, m = 512, 256, 5, 16
    tile_words = trellis_tile_i16(bits)
    trellis = torch.randint(
        -32768, 32767, (k // 16, n // 16, tile_words), generator=gen, dtype=torch.int16
    ).to(device=device)
    suh = torch.ones((k,), dtype=torch.float16, device=device)
    svh = torch.ones((n,), dtype=torch.float16, device=device)
    lut = _mul1_lut_fp16(device)
    h128 = _hadamard_128(device)
    w_ref = _dequantize_mul1_matrix(trellis, bits, suh, svh, lut, h128)
    # Build input aligned with output column 0 (after H128) so gemm_output > 100,000
    # while rotated input stays well inside FP16 range (< 65,504).
    w_svh = (w_ref.transpose(0, 1).reshape(k, n // 128, 128) @ h128).reshape(k, n)
    x_dir = torch.sign(w_svh[:, 0]).clamp_min(-1.0)
    x_dir = torch.where(x_dir == 0, torch.ones_like(x_dir), x_dir)
    # Scale so max |rot_in| is well below FP16 max while dot product exceeds 100,000.
    x_unit = x_dir.unsqueeze(0).expand(m, k).contiguous()
    gemm_unit = (x_unit @ w_svh).abs().max()
    # Pick scale so gemm_out_max ~ 120,000.
    scale = float(120_000.0 / gemm_unit.clamp_min(1e-6))
    x = (x_unit * scale).to(dtype=torch.bfloat16)
    rot_max = float(
        ((x.float() * suh.float()).reshape(m, k // 128, 128) @ h128).abs().max()
    )
    assert rot_max < 60_000.0, f"rot_in unexpectedly large: {rot_max}"
    gemm_ref = x.float() @ w_svh
    assert float(gemm_ref.abs().max()) > 100_000.0

    weight = trellis_linear.prepare_weight(
        trellis, suh, svh, codebook="mul1", params_dtype=torch.float16
    )
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    rotated_f16 = torch.empty((m, k), dtype=torch.float16, device=device)
    gemm_output = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    query = trellis_linear.query_from_weight(
        weight,
        max_rows=m,
        input_dtype=torch.bfloat16,
        output_mode="provided",
        c_tmp_mode="internal",
        hadamard_128=None,
        gemm_output_provided=True,
        input_f16_provided=False,
        rotated_f16_provided=True,
        output_f16_provided=False,
    )
    pl = trellis_linear.plan(query, weight=weight, hadamard_128=None)

    def _make_call(state):
        return PreparedCall(
            run=lambda: state.run(
                x,
                output=out,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
            ),
            produce=lambda: None,
        )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (pl.request(name="tl_bf16_gemm_out_overflow", prepare_call=_make_call),)
        )
        state = require_prepared(pl, "gemm.trellis_linear", device)
        state.run(
            x,
            output=out,
            gemm_output=gemm_output,
            rotated_f16=rotated_f16,
        )
        torch.cuda.synchronize(device)

    assert torch.isfinite(gemm_output).all()
    assert float(gemm_output.float().abs().max()) > 100_000.0
    assert torch.isfinite(out).all()
    y_ref = x.float() @ w_ref.transpose(0, 1)
    rel = (out.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6)
    assert float(rel) < 2e-2, f"rel_err={float(rel)}"


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
def test_trellis_linear_supplied_in_tree_had128_is_precompiled_for_frozen_capture() -> (
    None
):
    """A supplied in-tree callable must carry its precompiled pre/post launchers."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(9010)
    k, n, bits, m = 512, 256, 5, 16
    tile_words = trellis_tile_i16(bits)
    trellis = torch.randint(
        -32768, 32767, (k // 16, n // 16, tile_words), generator=gen, dtype=torch.int16
    ).to(device=device)
    suh = torch.ones((k,), dtype=torch.float16, device=device)
    svh = torch.ones((n,), dtype=torch.float16, device=device)
    weight = trellis_linear.prepare_weight(
        trellis, suh, svh, codebook="mul1", params_dtype=torch.float16
    )
    x = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    rotated_f16 = torch.empty((m, k), dtype=torch.float16, device=device)
    gemm_output = torch.empty((m, n), dtype=torch.float16, device=device)

    had = make_in_tree_hadamard_128()
    query = trellis_linear.query_from_weight(
        weight,
        max_rows=m,
        input_dtype=torch.bfloat16,
        output_mode="provided",
        c_tmp_mode="internal",
        hadamard_128=had,
        gemm_output_provided=True,
        input_f16_provided=False,
        rotated_f16_provided=True,
        output_f16_provided=False,
    )
    assert query.transform_mode == "supplied"
    assert query.in_tree_transform is True
    pl = trellis_linear.plan(query, weight=weight, hadamard_128=had)

    def _make_call(state):
        return PreparedCall(
            run=lambda: state.run(
                x,
                output=out,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
            ),
            produce=lambda: None,
        )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                pl.request(
                    name="tl_supplied_in_tree_had128",
                    prepare_call=_make_call,
                ),
            )
        )
        state = require_prepared(pl, "gemm.trellis_linear", device)
        assert len(state.__b12x_dependencies__) == 3  # gemm + had128_pre + had128_post
        with kernel_resolution_guard("supplied in-tree Hadamard-128 frozen capture"):
            state.run(
                x,
                output=out,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
            )
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            out_eager = out.clone()

            graph = torch.cuda.CUDAGraph()
            out.fill_(float("nan"))
            with torch.cuda.graph(graph):
                state.run(
                    x,
                    output=out,
                    gemm_output=gemm_output,
                    rotated_f16=rotated_f16,
                )
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            assert torch.equal(out, out_eager)


def test_clear_w4a16_kernel_cache_clears_had128_and_resolve_rejects_none() -> None:
    from b12x.moe._shared.kernels.w4a16.kernel.execution import (
        _resolve_exl3_hadamard_128,
        clear_w4a16_kernel_cache,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.hadamard128 import _HAD128_CACHE

    sentinel = ("_test_sentinel",)
    _HAD128_CACHE[sentinel] = object()  # type: ignore[assignment]
    try:
        clear_w4a16_kernel_cache()
        assert sentinel not in _HAD128_CACHE
        assert len(_HAD128_CACHE) == 0
    finally:
        _HAD128_CACHE.pop(sentinel, None)

    with pytest.raises(TypeError, match="hadamard_128 must be callable"):
        _resolve_exl3_hadamard_128(None)


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
def test_in_tree_hadamard_128_8byte_aligned_views() -> None:
    """Verify in-tree Hadamard-128 runs accurately on 8-byte (non-16-byte) aligned pointers."""
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(4242)
    rows, cols = 8, 256
    pad = 4  # 4 * 2 bytes = 8-byte offset -> data_ptr() % 16 == 8

    x_backing = torch.empty((rows, cols + 8), dtype=torch.float16, device=device)
    out_backing = torch.empty((rows, cols + 8), dtype=torch.float16, device=device)
    pre_backing = torch.empty((cols + 8,), dtype=torch.float16, device=device)
    post_backing = torch.empty((cols + 8,), dtype=torch.float16, device=device)

    x_vals = (torch.randn((rows, cols), generator=gen) * 0.5).to(
        device=device, dtype=torch.float16
    )
    pre_vals = (torch.randn((cols,), generator=gen) * 0.25 + 1.0).to(
        device=device, dtype=torch.float16
    )
    post_vals = (torch.randn((cols,), generator=gen) * 0.25 + 1.0).to(
        device=device, dtype=torch.float16
    )
    # Build contiguous 8-byte-aligned views using flat storage slices.
    x = x_backing.view(-1)[pad : pad + rows * cols].view(rows, cols)
    out = out_backing.view(-1)[pad : pad + rows * cols].view(rows, cols)
    pre = pre_backing[pad : pad + cols]
    post = post_backing[pad : pad + cols]
    assert x.is_contiguous() and out.is_contiguous()
    assert x.data_ptr() % 16 == 8 and out.data_ptr() % 16 == 8
    assert pre.data_ptr() % 16 == 8 and post.data_ptr() % 16 == 8

    x.copy_(x_vals)
    pre.copy_(pre_vals)
    post.copy_(post_vals)
    had = make_in_tree_hadamard_128()
    had(x, out, pre, post, 1.0)
    torch.cuda.synchronize(device)

    ref = _ref_had128(x_vals, pre_vals, post_vals, 1.0, _hadamard_128(device))
    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    rel = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    assert float(rel) < 5e-3


def test_trellis_linear_c_tmp_mode_call_rejects_plan_time_buffer() -> None:
    from b12x.gemm.trellis_linear._preparation import (
        _TrellisExecutionState,
        plan as tl_plan,
    )
    from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight

    weight = PreparedTrellis256DenseWeight(
        trellis=torch.empty((8, 8, 24), dtype=torch.int32),
        suh=torch.empty((128,), dtype=torch.float16),
        svh=torch.empty((128,), dtype=torch.float16),
        scale=torch.empty((1,), dtype=torch.uint8),
        global_scale=torch.empty((1,), dtype=torch.float32),
        workspace=torch.empty((1,), dtype=torch.int32),
        in_features=128,
        out_features=128,
        params_dtype=torch.float16,
        trellis_bits=3,
        trellis_codebook="mul1",
    )
    query = trellis_linear.query_from_weight(
        weight,
        max_rows=16,
        input_dtype=torch.bfloat16,
        output_mode="provided",
        c_tmp_mode="call",
        hadamard_128=None,
    )
    with pytest.raises(ValueError, match="must be None at plan\\(\\) time"):
        tl_plan(
            query,
            weight=weight,
            c_tmp=torch.empty((16,), dtype=torch.float32),
        )
    assert _TrellisExecutionState.__dataclass_fields__["c_tmp_elements"].default is None


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
def test_trellis_linear_c_tmp_mode_call_parity_and_cudagraph() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(9010)
    k, n, bits, m = 512, 256, 5, 16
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
    rotated_f16 = torch.empty((m, k), dtype=torch.float16, device=device)
    gemm_output = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    query = trellis_linear.query_from_weight(
        weight,
        max_rows=m,
        input_dtype=torch.bfloat16,
        output_mode="provided",
        c_tmp_mode="call",
        hadamard_128=None,
        gemm_output_provided=True,
        input_f16_provided=False,
        rotated_f16_provided=True,
        output_f16_provided=False,
    )
    pl = trellis_linear.plan(query, weight=weight, hadamard_128=None)

    def _make_call(state):
        c_tmp = torch.empty((state.c_tmp_elements,), dtype=torch.float32, device=device)
        return PreparedCall(
            run=lambda: state.run(
                x,
                output=out,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
                c_tmp=c_tmp,
            ),
            produce=lambda: None,
        )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare((pl.request(name="tl_call_c_tmp", prepare_call=_make_call),))
        state = require_prepared(pl, "gemm.trellis_linear", device)
        assert state.launch.c_tmp is None
        mem = pl.memory_requirements()
        c_tmp_specs = [s for s in mem.scratch if s.name == "trellis_linear.c_tmp"]
        assert len(c_tmp_specs) == 1
        assert c_tmp_specs[0].nbytes == state.c_tmp_elements * 4
        assert not any(
            isinstance(p.key, tuple) and p.key[0] == "gemm.trellis_linear.c_tmp"
            for p in mem.persistent
        )
        with pytest.raises(ValueError, match="call-time Trellis c_tmp"):
            state.run(
                x,
                output=out,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
                c_tmp=None,
            )

        c_tmp = torch.empty((state.c_tmp_elements,), dtype=torch.float32, device=device)
        trellis_linear.run(
            x,
            plan=pl,
            output=out,
            gemm_output=gemm_output,
            rotated_f16=rotated_f16,
            c_tmp=c_tmp,
        )
        torch.cuda.synchronize(device)
        out_eager = out.clone()

        graph = torch.cuda.CUDAGraph()
        out.fill_(float("nan"))
        with torch.cuda.graph(graph):
            trellis_linear.run(
                x,
                plan=pl,
                output=out,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
                c_tmp=c_tmp,
            )
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(out, out_eager)

    lut = _mul1_lut_fp16(device)
    h128 = _hadamard_128(device)
    w_ref = _dequantize_mul1_matrix(trellis, bits, suh, svh, lut, h128)
    y_ref = x.float() @ w_ref.transpose(0, 1)
    rel = (out.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6)
    assert float(rel) < 2e-2, f"rel_err={float(rel)}"


def test_trellis_linear_weight_override_validation() -> None:
    from dataclasses import replace as dc_replace
    from types import SimpleNamespace

    from b12x.gemm.trellis_linear._preparation import (
        _TrellisExecutionState,
        _validate_weight_matches_query,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.execution import (
        run_trellis256_dense,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.types import (
        W4A16GemmCompileResult,
        _W4A16GemmLaunch,
    )
    from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight
    from b12x.moe.fused_moe.trellis import resolve_mixed_trellis_tiers

    assert resolve_mixed_trellis_tiers("mul1", (2, 3)) == (2, 3, 4)

    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _trellis256_payload_byte_bounds,
    )

    def _make_weight(
        *,
        in_features: int = 128,
        out_features: int = 128,
        params_dtype: torch.dtype = torch.float16,
        trellis_bits: int | float = 3,
        trellis_codebook: str = "mul1",
        trellis_pair_kind: str | None = None,
        trellis_rate_axis: str | None = None,
        device: str = "cpu",
    ) -> PreparedTrellis256DenseWeight:
        min_bytes, _, _ = _trellis256_payload_byte_bounds(
            num_experts=1,
            size_k=in_features,
            size_n=out_features,
            trellis_bits=trellis_bits,
            pair_kind=trellis_pair_kind,
        )
        shape = (
            (in_features // 16, out_features // 16, trellis_tile_i16(trellis_bits) // 2)
            if trellis_pair_kind is None
            else (min_bytes // 4,)
        )
        return PreparedTrellis256DenseWeight(
            trellis=torch.empty(shape, dtype=torch.int32, device=device),
            suh=torch.empty((in_features,), dtype=torch.float16, device=device),
            svh=torch.empty((out_features,), dtype=torch.float16, device=device),
            scale=torch.empty((1,), dtype=torch.uint8, device=device),
            global_scale=torch.empty((1,), dtype=torch.float32, device=device),
            workspace=torch.empty((1,), dtype=torch.int32, device=device),
            in_features=in_features,
            out_features=out_features,
            params_dtype=params_dtype,
            trellis_bits=trellis_bits,
            trellis_codebook=trellis_codebook,
            trellis_pair_kind=trellis_pair_kind,
            trellis_rate_axis=trellis_rate_axis,
        )

    base_fp16 = _make_weight(params_dtype=torch.float16)
    base_bf16 = _make_weight(params_dtype=torch.bfloat16)
    x = torch.zeros((16, 128), dtype=torch.bfloat16, device="cpu")
    out = torch.empty((16, 128), dtype=torch.bfloat16, device="cpu")
    c_tmp = torch.empty((16,), dtype=torch.float32, device="cpu")

    def _make_state(w: PreparedTrellis256DenseWeight, *, device: torch.device):
        q = trellis_linear.query_from_weight(
            w,
            max_rows=16,
            input_dtype=torch.bfloat16,
            output_mode="provided",
            c_tmp_mode="call",
            hadamard_128=None,
        )
        fake_kernel = W4A16GemmCompileResult(
            compiled=object(),
            tile_n=128,
            tile_k=128,
            moe_block_size=16,
            max_m_blocks=1,
            blocks_per_sm=1,
            weight_layout="trellis_t256",
            w13_layout="packed",
            dense_route_fast_path=True,
            trellis_bits=w.trellis_bits,
            trellis_codebook=w.trellis_codebook,
            trellis_pair_kind=w.trellis_pair_kind,
            trellis_rate_axis=w.trellis_rate_axis,
            size_n=w.out_features,
            size_k=w.in_features,
            num_experts=1,
            element_dtype="fp16" if w.params_dtype == torch.float16 else "bf16",
            output_dtype="bf16",
        )
        return _TrellisExecutionState(
            query=q,
            weight=w,
            device=device,
            launch=_W4A16GemmLaunch(kernel=fake_kernel, c_tmp=None),
            execution_lut=None,
            hadamard_128=SimpleNamespace(),
            grid_cap=1,
            c_tmp_owner=None,
            plan_handle=0,
            c_tmp_elements=16,
        )

    state_fp16 = _make_state(base_fp16, device=torch.device("cpu"))
    state_bf16 = _make_state(base_bf16, device=torch.device("cpu"))

    with pytest.raises(TypeError, match="PreparedTrellis256DenseWeight"):
        state_fp16.run(x, output=out, c_tmp=c_tmp, weight="not-a-weight")

    # Verify explicit output_dtype="fp16" on a bf16-compute kernel allocates fp16
    # gemm_output, and invalid output_dtype fails closed.
    if _sm12x_available():
        from unittest import mock

        from b12x.moe._shared.kernels.w4a16.kernel import execution as w4a16_execution
        from b12x.moe._shared.kernels.w4a16.kernel.execution import (
            _run_trellis256_dense_current_device,
        )

        seen_gemm_dtypes: list[torch.dtype] = []
        orig_dense_buffer = w4a16_execution._trellis_dense_buffer

        def _spy_dense_buffer(name, buf, **kwargs):
            result = orig_dense_buffer(name, buf, **kwargs)
            if name == "gemm_output":
                seen_gemm_dtypes.append(result.dtype)
            return result

        class _StopAfterAlloc(RuntimeError):
            pass

        def _capture_had(src, dst, pre, post, scale):
            del src, dst, pre, post, scale
            raise _StopAfterAlloc

        gpu_dev = torch.device("cuda", torch.cuda.current_device())
        w_bf16_gpu = _make_weight(params_dtype=torch.bfloat16, device=str(gpu_dev))
        x_gpu = torch.zeros((16, 128), dtype=torch.bfloat16, device=gpu_dev)
        out_gpu = torch.empty((16, 128), dtype=torch.bfloat16, device=gpu_dev)
        c_tmp_gpu = torch.empty((16,), dtype=torch.float32, device=gpu_dev)
        fp16_out_kernel = W4A16GemmCompileResult(
            compiled=object(),
            tile_n=128,
            tile_k=128,
            moe_block_size=16,
            max_m_blocks=1,
            blocks_per_sm=1,
            weight_layout="trellis_t256",
            w13_layout="packed",
            dense_route_fast_path=True,
            trellis_bits=3,
            trellis_codebook="mul1",
            size_n=128,
            size_k=128,
            num_experts=1,
            element_dtype="bf16",
            output_dtype="fp16",
        )
        with (
            mock.patch.object(
                w4a16_execution,
                "_trellis_dense_buffer",
                side_effect=_spy_dense_buffer,
            ),
            pytest.raises(_StopAfterAlloc),
        ):
            _run_trellis256_dense_current_device(
                x_gpu,
                w_bf16_gpu,
                launch=_W4A16GemmLaunch(kernel=fp16_out_kernel, c_tmp=c_tmp_gpu),
                execution_lut=None,
                grid_cap=1,
                output=out_gpu,
                gemm_output=None,
                hadamard_128=_capture_had,
            )
        assert seen_gemm_dtypes == [torch.float16]

        bad_out_kernel = dc_replace(fp16_out_kernel, output_dtype="fp32")
        with pytest.raises(
            ValueError, match="unsupported prepared Trellis output_dtype"
        ):
            _run_trellis256_dense_current_device(
                x_gpu,
                w_bf16_gpu,
                launch=_W4A16GemmLaunch(kernel=bad_out_kernel, c_tmp=c_tmp_gpu),
                execution_lut=None,
                grid_cap=1,
                output=out_gpu,
                gemm_output=None,
                hadamard_128=_capture_had,
            )

    for bad in (
        _make_weight(params_dtype=torch.bfloat16),
        _make_weight(in_features=256),
        _make_weight(out_features=256),
        _make_weight(trellis_codebook="mcg"),
        _make_weight(trellis_bits=4),
        _make_weight(trellis_pair_kind="p24", trellis_rate_axis="k"),
    ):
        with pytest.raises(ValueError, match="declaration metadata differs"):
            state_fp16.run(x, output=out, c_tmp=c_tmp, weight=bad)

    with pytest.raises(ValueError, match="declaration metadata differs"):
        state_bf16.run(x, output=out, c_tmp=c_tmp, weight=base_fp16)

    state_cuda_dev = dc_replace(state_fp16, device=torch.device("cuda", 0))
    with pytest.raises(ValueError, match="weight device differs"):
        _validate_weight_matches_query(
            state_cuda_dev.query, base_fp16, expected_device=torch.device("cuda", 0)
        )

    assert (
        W4A16GemmCompileResult(
            compiled=object(),
            tile_n=128,
            tile_k=128,
            moe_block_size=16,
            max_m_blocks=1,
            blocks_per_sm=1,
        ).element_dtype
        == "bf16"
    )
    assert callable(run_trellis256_dense)


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
def test_trellis_linear_weight_override_parity_cudagraph_and_mismatch() -> None:
    from b12x.moe._shared.kernels.w4a16.kernel.execution import (
        run_trellis256_dense,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.types import _W4A16GemmLaunch

    device = torch.device("cuda", torch.cuda.current_device())
    k, n, bits, m = 512, 256, 5, 16
    tile_words = trellis_tile_i16(bits)

    def _make_gpu_weight(seed: int, *, params_dtype: torch.dtype):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        trellis = torch.randint(
            -32768,
            32767,
            (k // 16, n // 16, tile_words),
            generator=gen,
            dtype=torch.int16,
        ).to(device=device)
        suh = (torch.randn((k,), generator=gen) * 0.1 + 1.0).to(
            device=device, dtype=torch.float16
        )
        svh = (torch.randn((n,), generator=gen) * 0.1 + 1.0).to(
            device=device, dtype=torch.float16
        )
        return (
            trellis_linear.prepare_weight(
                trellis, suh, svh, codebook="mul1", params_dtype=params_dtype
            ),
            trellis,
            suh,
            svh,
        )

    weight_a, _, _, _ = _make_gpu_weight(9101, params_dtype=torch.float16)
    weight_b, trellis_b, suh_b, svh_b = _make_gpu_weight(
        9202, params_dtype=torch.float16
    )
    weight_bf16, _, _, _ = _make_gpu_weight(9303, params_dtype=torch.bfloat16)
    weight_fp16_other, _, _, _ = _make_gpu_weight(9404, params_dtype=torch.float16)

    gen_x = torch.Generator(device="cpu").manual_seed(9505)
    x = (torch.randn((m, k), generator=gen_x) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    out_a = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_b = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    rotated_f16 = torch.empty((m, k), dtype=torch.float16, device=device)
    rotated_compute = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    gemm_output = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    query_fp16 = trellis_linear.query_from_weight(
        weight_a,
        max_rows=m,
        input_dtype=torch.bfloat16,
        output_mode="provided",
        c_tmp_mode="call",
        hadamard_128=None,
        gemm_output_provided=True,
        input_f16_provided=False,
        rotated_f16_provided=True,
        output_f16_provided=False,
    )
    pl_fp16 = trellis_linear.plan(query_fp16, weight=weight_a, hadamard_128=None)

    query_bf16 = trellis_linear.query_from_weight(
        weight_bf16,
        max_rows=m,
        input_dtype=torch.bfloat16,
        output_mode="provided",
        c_tmp_mode="call",
        hadamard_128=None,
        gemm_output_provided=True,
        input_f16_provided=False,
        rotated_f16_provided=True,
        rotated_compute_provided=True,
        output_f16_provided=False,
    )
    pl_bf16 = trellis_linear.plan(query_bf16, weight=weight_bf16, hadamard_128=None)

    def _make_call_fp16(state):
        c_tmp = torch.empty((state.c_tmp_elements,), dtype=torch.float32, device=device)
        return PreparedCall(
            run=lambda: state.run(
                x,
                output=out_a,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
                c_tmp=c_tmp,
            ),
            produce=lambda: None,
        )

    def _make_call_bf16(state):
        c_tmp = torch.empty((state.c_tmp_elements,), dtype=torch.float32, device=device)
        return PreparedCall(
            run=lambda: state.run(
                x,
                output=out_a,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
                rotated_compute=rotated_compute,
                c_tmp=c_tmp,
            ),
            produce=lambda: None,
        )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                pl_fp16.request(name="tl_override_fp16", prepare_call=_make_call_fp16),
                pl_bf16.request(name="tl_override_bf16", prepare_call=_make_call_bf16),
            )
        )
        state_fp16 = require_prepared(pl_fp16, "gemm.trellis_linear", device)
        state_bf16 = require_prepared(pl_bf16, "gemm.trellis_linear", device)
        assert state_fp16.launch.kernel.element_dtype == "fp16"
        assert state_bf16.launch.kernel.element_dtype == "bf16"

        c_tmp_fp16 = torch.empty(
            (state_fp16.c_tmp_elements,), dtype=torch.float32, device=device
        )
        c_tmp_bf16 = torch.empty(
            (state_bf16.c_tmp_elements,), dtype=torch.float32, device=device
        )

        # Compatible FP16 override succeeds eagerly and under CUDA graph replay.
        trellis_linear.run(
            x,
            plan=pl_fp16,
            output=out_a,
            gemm_output=gemm_output,
            rotated_f16=rotated_f16,
            c_tmp=c_tmp_fp16,
        )
        trellis_linear.run(
            x,
            plan=pl_fp16,
            output=out_b,
            gemm_output=gemm_output,
            rotated_f16=rotated_f16,
            c_tmp=c_tmp_fp16,
            weight=weight_b,
        )
        torch.cuda.synchronize(device)
        assert not torch.equal(out_a, out_b)
        out_b_eager = out_b.clone()

        graph = torch.cuda.CUDAGraph()
        out_b.fill_(float("nan"))
        with torch.cuda.graph(graph):
            trellis_linear.run(
                x,
                plan=pl_fp16,
                output=out_b,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
                c_tmp=c_tmp_fp16,
                weight=weight_b,
            )
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(out_b, out_b_eager)

        lut = _mul1_lut_fp16(device)
        h128 = _hadamard_128(device)
        w_b_ref = _dequantize_mul1_matrix(trellis_b, bits, suh_b, svh_b, lut, h128)
        y_b_ref = x.float() @ w_b_ref.transpose(0, 1)
        rel_b = (out_b.float() - y_b_ref).norm() / y_b_ref.norm().clamp_min(1e-6)
        assert float(rel_b) < 2e-2, f"rel_err={float(rel_b)}"

        # Mismatched params_dtype rejected by trellis_linear.run() and direct run_trellis256_dense().
        with pytest.raises(ValueError, match="declaration metadata differs"):
            trellis_linear.run(
                x,
                plan=pl_fp16,
                output=out_b,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
                c_tmp=c_tmp_fp16,
                weight=weight_bf16,
            )
        with pytest.raises(ValueError, match="launcher metadata differs"):
            run_trellis256_dense(
                x,
                weight_bf16,
                launch=_W4A16GemmLaunch(
                    kernel=state_fp16.launch.kernel, c_tmp=c_tmp_fp16
                ),
                execution_lut=state_fp16.execution_lut,
                grid_cap=state_fp16.grid_cap,
                output=out_b,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
                rotated_compute=rotated_compute,
                hadamard_128=state_fp16.hadamard_128,
            )

        with pytest.raises(ValueError, match="declaration metadata differs"):
            trellis_linear.run(
                x,
                plan=pl_bf16,
                output=out_b,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
                rotated_compute=rotated_compute,
                c_tmp=c_tmp_bf16,
                weight=weight_fp16_other,
            )
        with pytest.raises(ValueError, match="launcher metadata differs"):
            run_trellis256_dense(
                x,
                weight_fp16_other,
                launch=_W4A16GemmLaunch(
                    kernel=state_bf16.launch.kernel, c_tmp=c_tmp_bf16
                ),
                execution_lut=state_bf16.execution_lut,
                grid_cap=state_bf16.grid_cap,
                output=out_b,
                gemm_output=gemm_output,
                rotated_f16=rotated_f16,
                hadamard_128=state_bf16.hadamard_128,
            )
