from __future__ import annotations

import pytest
import torch

from benchmarks.experimental.b12x.common import require_sm120
from b12x.norm import mhc
from b12x.testing.mhc import make_inputs, post_reference, pre_reference
from ._mhc import bind, mhc_session, prepare
from .test_mhc_lagged import _lagged_reference


@pytest.mark.parametrize(
    "backend,unaligned_weights,tile_m",
    [
        ("native", False, 16),
        ("tf32_fused", False, 16),
        ("tf32_fused", True, 16),
        ("tf32_fused", False, 32),
    ],
)
@pytest.mark.parametrize("phase", ["pre", "post_pre"])
@pytest.mark.parametrize("rows", [1, 8, 17, 32, 128, 256])
def test_fused_tf32_graph(phase, rows, backend, unaligned_weights, tile_m, mhc_session):
    device = require_sm120()
    hidden = 5120
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=9137, device=device
    )
    if unaligned_weights:
        storage = torch.empty(fn.numel() + 1, dtype=fn.dtype, device=device)
        fn = storage[1:].view_as(fn).copy_(fn)
        assert fn.data_ptr() % 16 == 4
    incoming = (
        torch.tensor([0.75, -0.5, 0.25, 0.125], device=device)
        .expand(rows, -1)
        .contiguous()
    )
    norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
    options = dict(
        pre_mix=incoming,
        norm_weight=norm,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        (residual, fn, scale, bias)
        if phase == "pre"
        else (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
    )
    plan = prepare(
        mhc_session,
        phase,
        args,
        options,
        backend=backend,
        fused_tile_m=tile_m,
        lagged_prepare=backend == "native",
    )
    predicted = torch.empty_like(incoming)
    binding = bind(plan, pre_out=predicted)
    run = getattr(mhc, "run_" + phase)
    actual = run(*args, binding=binding, **options)
    torch.cuda.synchronize()
    mhc_session.freeze()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(*args, binding=binding, **options)
    for factor in (1.0, 0.5):
        residual.mul_(factor)
        binding.partials.fill_(float("nan"))
        binding.y.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected_residual = (
            residual
            if phase == "pre"
            else post_reference(x, residual, prev_post, prev_comb)
        )
        torch.testing.assert_close(actual[0], expected_residual, rtol=0, atol=8e-3)
        post, comb, y, pre = _lagged_reference(
            actual[0], fn, scale, bias, incoming, norm
        )
        for got, expected in ((actual[1], post), (actual[2], comb), (predicted, pre)):
            torch.testing.assert_close(got, expected, rtol=2e-5, atol=4e-5)
        torch.testing.assert_close(actual[3], y, rtol=1e-2, atol=8e-3)


@pytest.mark.parametrize("tile_m,k_splits", [(32, 10), (64, 10), (64, 16), (64, 20)])
@pytest.mark.parametrize("phase", ["pre", "post_pre"])
@pytest.mark.parametrize("rows", [517, 1024])
def test_fused_tf32_multistage_prefill_graph(
    phase, rows, tile_m, k_splits, mhc_session
):
    from b12x.norm.mhc._tuning import _fused_config
    from b12x.preparation import FrozenMapping

    device = require_sm120()
    hidden = 5120
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=9137, device=device
    )
    incoming = (
        torch.tensor([0.75, -0.5, 0.25, 0.125], device=device)
        .expand(rows, -1)
        .contiguous()
    )
    norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
    options = dict(
        pre_mix=incoming,
        norm_weight=norm,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        (residual, fn, scale, bias)
        if phase == "pre"
        else (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
    )
    invocation = FrozenMapping(
        dict(
            operation=phase,
            output_mode="provided",
            expanded_residual=(phase == "pre"),
            lagged_mix=True,
            has_norm_weight=True,
            norm_weight_dtype="bfloat16",
            has_fn_bf16=False,
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-20,
        )
    )
    caps = mhc.Caps(device=device, max_tokens=rows, hidden_size=hidden)
    base_plan = mhc.plan(caps, invocation=invocation)
    config = _fused_config(base_plan.query, tile_m, k_splits)
    plan = mhc.plan(caps, invocation=invocation, override=config)
    plan = prepare(mhc_session, phase, args, options, plan=plan)
    predicted = torch.empty_like(incoming)
    binding = bind(plan, pre_out=predicted)
    assert binding.partials.shape == (rows, k_splits, 26)
    run = getattr(mhc, "run_" + phase)
    actual = run(*args, binding=binding, **options)
    torch.cuda.synchronize()
    mhc_session.freeze()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(*args, binding=binding, **options)
    for factor in (1.0, 0.5):
        residual.mul_(factor)
        binding.partials.fill_(float("nan"))
        binding.y.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected_residual = (
            residual
            if phase == "pre"
            else post_reference(x, residual, prev_post, prev_comb)
        )
        torch.testing.assert_close(actual[0], expected_residual, rtol=0, atol=8e-3)
        post, comb, y, pre = _lagged_reference(
            actual[0], fn, scale, bias, incoming, norm
        )
        for got, expected in ((actual[1], post), (actual[2], comb), (predicted, pre)):
            torch.testing.assert_close(got, expected, rtol=2e-5, atol=4e-5)
        torch.testing.assert_close(actual[3], y, rtol=1e-2, atol=8e-3)


@pytest.mark.parametrize("phase", ["pre", "post_pre"])
@pytest.mark.parametrize("fuse_norm", [True, False])
@pytest.mark.parametrize("rows", [52, 517, 1024, 4096])
def test_fused_tf32_non_lagged_graph(phase, fuse_norm, rows, mhc_session):
    """Non-lagged 2-stage TF32 fused mHC (hidden=4096) with CUDA graph replay."""
    from b12x.norm.mhc._tuning import _fused_config
    from b12x.preparation import FrozenMapping

    device = require_sm120()
    hidden = 4096
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=9141, device=device
    )
    norm = (
        torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
        if fuse_norm
        else None
    )
    options = dict(
        norm_weight=norm,
        norm_eps=1e-6 if fuse_norm else 0.0,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        (residual, fn, scale, bias)
        if phase == "pre"
        else (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
    )
    invocation = FrozenMapping(
        dict(
            operation=phase,
            output_mode="provided",
            expanded_residual=(phase == "pre"),
            lagged_mix=False,
            has_norm_weight=fuse_norm,
            norm_weight_dtype="bfloat16" if fuse_norm else None,
            has_fn_bf16=False,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-6 if fuse_norm else 0.0,
        )
    )
    caps = mhc.Caps(device=device, max_tokens=rows, hidden_size=hidden)
    base_plan = mhc.plan(caps, invocation=invocation)
    config = _fused_config(base_plan.query, 64, 8)
    plan = mhc.plan(caps, invocation=invocation, override=config)
    plan = prepare(mhc_session, phase, args, options, plan=plan)
    binding = bind(plan)
    assert binding.partials.shape == (rows, 8, 26)
    run = getattr(mhc, "run_" + phase)
    actual = run(*args, binding=binding, **options)
    torch.cuda.synchronize()
    mhc_session.freeze()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(*args, binding=binding, **options)
    for factor in (1.0, 0.5):
        residual.mul_(factor)
        binding.partials.view(torch.uint8).fill_(0xFF)
        binding.y.view(torch.uint8).fill_(0xFF)
        graph.replay()
        torch.cuda.synchronize()
        expected_residual = (
            residual
            if phase == "pre"
            else post_reference(x, residual, prev_post, prev_comb)
        )
        torch.testing.assert_close(actual[0], expected_residual, rtol=0, atol=8e-3)
        collapsed_ref, post_ref, comb_ref = pre_reference(
            actual[0], fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
        )
        for got, expected in ((actual[1], post_ref), (actual[2], comb_ref)):
            torch.testing.assert_close(got, expected, rtol=2e-5, atol=4e-5)
        y_ref = collapsed_ref.float()
        if fuse_norm:
            y_ref = (
                y_ref
                * torch.rsqrt(y_ref.square().mean(-1, keepdim=True) + 1e-6)
                * norm.float()
            )
        torch.testing.assert_close(actual[3], y_ref.bfloat16(), rtol=1e-2, atol=8e-3)
