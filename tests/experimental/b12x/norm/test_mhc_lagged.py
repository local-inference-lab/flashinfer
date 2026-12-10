"""Prepared lagged mHC rounding, coefficient propagation and graph replay."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import from_dlpack
import pytest
import torch
import torch.nn.functional as F

import b12x
from b12x._lib.utils.device import current_cuda_stream
from b12x.norm import mhc
from b12x.preparation import PreparationSession
from b12x.testing.mhc import (
    make_inputs as _make_inputs,
    pre_reference as _mhc_pre_reference,
    post_reference as _mhc_post_reference,
)
from ..conftest import require_b12x as require_sm120
from ._mhc import prepare, bind, prepare_collapse, mhc_session


def _lagged_reference(residual, fn, scale, bias, incoming, weight):
    flat = residual.flatten(1).float()
    projection = F.linear(flat, fn) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + 1e-20
    )
    predicted = torch.sigmoid(projection[:, :4] * scale[0] + bias[:4]) + 1e-6
    _, post, comb = _mhc_pre_reference(
        residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
    )
    collapsed = (incoming.unsqueeze(-1) * residual.float()).sum(1).bfloat16()
    y = collapsed.float()
    if weight is not None:
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-20) * weight.float()
    return post, comb, y.bfloat16(), predicted


@pytest.mark.parametrize("hidden_size", [4096, 5120])
def test_mhc_lagged_multisublayer_propagation(hidden_size, mhc_session):
    device = require_sm120()
    tokens = 3
    residual, x, fn, scale, bias = _make_inputs(
        tokens=tokens, hidden_size=hidden_size, seed=92150, device=device
    )
    weight = torch.linspace(0.5, 1.5, hidden_size, device=device).bfloat16()
    incoming = torch.zeros((tokens, 4), device=device)
    incoming[:, 0] = 1
    prev_post = prev_comb = None
    for layer in range(3):
        predicted = torch.full_like(incoming, float("nan"))
        options = dict(
            pre_mix=incoming,
            pre_out=predicted,
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_weight=weight,
            norm_eps=1e-20,
        )
        args = (
            (residual, fn, scale, bias)
            if layer == 0
            else (x, residual, prev_post, prev_comb, fn, scale, bias)
        )
        plan = prepare(
            mhc_session,
            "pre" if layer == 0 else "post_pre",
            args,
            options,
            output_mode="functional",
        )
        if layer == 0:
            actual = mhc.run_pre(
                residual,
                fn,
                scale,
                bias,
                pre_mix=incoming,
                pre_out=predicted,
                plan=plan,
                rms_eps=1e-20,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_weight=weight,
                norm_eps=1e-20,
            )
            current = residual
        else:
            current = _mhc_post_reference(x, residual, prev_post, prev_comb)
            actual = mhc.run_post_pre(
                x,
                residual,
                prev_post,
                prev_comb,
                fn,
                scale,
                bias,
                pre_mix=incoming,
                pre_out=predicted,
                plan=plan,
                rms_eps=1e-20,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_weight=weight,
                norm_eps=1e-20,
            )
        torch.testing.assert_close(actual[0], current, rtol=0, atol=0.008)
        expected = _lagged_reference(actual[0], fn, scale, bias, incoming, weight)
        for got, want in zip((*actual[1:], predicted), expected, strict=True):
            torch.testing.assert_close(
                got,
                want,
                rtol=2e-5,
                atol=0.008 if got.dtype == torch.bfloat16 else 4e-5,
            )
        residual, prev_post, prev_comb, x = actual
        incoming = predicted
        # Distinct sublayer projections prevent accidentally carrying a stale mix.
        fn = -fn
        bias = bias.roll(4)


def test_mhc_lagged_rounded_variance_and_ownership(mhc_session):
    device = require_sm120()
    hidden_size = 5120
    residual, _, fn, scale, bias = _make_inputs(
        tokens=1, hidden_size=hidden_size, seed=92151, device=device
    )
    residual[:, 0] = 1
    residual[:, 1] = 1
    residual[:, 1, 4096:] = 1.0078125
    incoming = torch.tensor([[1.0, -0.999, 0.0, 0.0]], device=device)
    predicted = torch.empty_like(incoming)
    weight = torch.ones(hidden_size, dtype=torch.bfloat16, device=device)
    kwargs = dict(rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20)
    options = dict(
        kwargs, pre_mix=incoming, pre_out=predicted, norm_weight=weight, norm_eps=1e-20
    )
    plan = prepare(
        mhc_session,
        "pre",
        (residual, fn, scale, bias),
        options,
        output_mode="functional",
    )
    provided = prepare(mhc_session, "pre", (residual, fn, scale, bias), options)
    actual = mhc.run_pre(
        residual,
        fn,
        scale,
        bias,
        pre_mix=incoming,
        pre_out=predicted,
        norm_weight=weight,
        norm_eps=1e-20,
        plan=plan,
        **kwargs,
    )
    expected = _lagged_reference(residual, fn, scale, bias, incoming, weight)
    torch.testing.assert_close(actual[-1], expected[2], rtol=0, atol=0.001)
    with pytest.raises(ValueError, match="supplied together"):
        mhc.run_pre(residual, fn, scale, bias, pre_mix=incoming, plan=plan, **kwargs)
    with pytest.raises(ValueError, match="must not alias"):
        mhc.run_pre(
            residual,
            fn,
            scale,
            bias,
            pre_mix=incoming,
            pre_out=incoming,
            norm_weight=weight,
            norm_eps=1e-20,
            plan=plan,
            **kwargs,
        )
    with pytest.raises(ValueError, match="must not alias"):
        mhc.run_pre(
            residual,
            fn,
            scale,
            bias,
            pre_mix=incoming,
            pre_out=predicted,
            post_out=predicted,
            norm_weight=weight,
            norm_eps=1e-20,
            plan=provided,
            **kwargs,
        )
    binding = bind(provided, pre_out=predicted)
    with pytest.raises(ValueError, match="binding owns scratch and output buffers"):
        mhc.run_pre(
            residual,
            fn,
            scale,
            bias,
            pre_mix=incoming,
            pre_out=predicted,
            binding=binding,
            norm_weight=weight,
            norm_eps=1e-20,
            **kwargs,
        )


@pytest.mark.parametrize(
    ("phase", "capacity", "fuse_norm"),
    [
        ("pre", 17, False),
        ("pre", 17, True),
        ("pre", 389, True),
        ("post_pre", 17, True),
        ("post_pre", 389, True),
    ],
)
def test_mhc_lagged_frozen_multilive_graph(phase, capacity, fuse_norm, mhc_session):
    device = require_sm120()
    hidden_size = 5120
    residual, x, fn, scale, bias = _make_inputs(
        tokens=capacity, hidden_size=hidden_size, seed=92152, device=device
    )
    _, prev_post, prev_comb = _mhc_pre_reference(
        residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
    )
    prev_post, prev_comb = prev_post.contiguous(), prev_comb.contiguous()
    weight = (
        torch.ones(hidden_size, dtype=torch.bfloat16, device=device)
        if fuse_norm
        else None
    )
    incoming = torch.zeros((capacity, 4), device=device)
    incoming[:, 0] = 1
    predicted = torch.empty_like(incoming)
    options = dict(
        pre_mix=incoming,
        norm_weight=weight,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    args = (
        (residual, fn, scale, bias)
        if phase == "pre"
        else (x, residual, prev_post, prev_comb, fn, scale, bias)
    )
    plan = prepare(mhc_session, phase, args, options)
    binding = bind(plan, pre_out=predicted)

    def run(live):
        if phase == "pre":
            return mhc.run_pre(
                residual[:live],
                fn,
                scale,
                bias,
                binding=binding,
                pre_mix=incoming[:live],
                norm_weight=weight,
                norm_eps=1e-20,
                rms_eps=1e-20,
                hc_eps=1e-6,
                sinkhorn_iters=20,
            )
        return mhc.run_post_pre(
            x[:live],
            residual[:live],
            prev_post[:live],
            prev_comb[:live],
            fn,
            scale,
            bias,
            binding=binding,
            pre_mix=incoming[:live],
            norm_weight=weight,
            norm_eps=1e-20,
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
        )

    run(capacity)
    torch.cuda.synchronize(device)
    mhc_session.freeze()
    for live in (3, capacity - 1, capacity):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run(live)
        pointers = tuple(t.data_ptr() for t in (*actual, predicted))
        # Replay must read the incoming mix anew, not the warmup one-hot value.
        incoming.copy_(incoming.roll(1, dims=1))
        for output in (*actual, predicted):
            output.fill_(float("nan"))
        allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
        assert tuple(t.data_ptr() for t in (*actual, predicted)) == pointers
        current = (
            residual[:live]
            if phase == "pre"
            else _mhc_post_reference(
                x[:live], residual[:live], prev_post[:live], prev_comb[:live]
            )
        )
        torch.testing.assert_close(actual[0], current, rtol=0, atol=0.008)
        expected = _lagged_reference(
            actual[0], fn, scale, bias, incoming[:live], weight
        )
        for got, want in zip((*actual[1:], predicted[:live]), expected, strict=True):
            torch.testing.assert_close(
                got,
                want,
                rtol=2e-5,
                atol=0.008 if got.dtype == torch.bfloat16 else 4e-5,
            )
        assert bool(torch.isnan(predicted[live:]).all())
        graph.reset()


def test_lagged_prefill_fp32_projection_precision(mhc_session):
    """Tensor-core projection retains FP32 mixing coefficients at long K."""
    device = require_sm120()
    hidden, rows = 5120, 513
    residual, _, fn, scale, bias = _make_inputs(
        tokens=rows, hidden_size=hidden, seed=415120, device=device
    )
    incoming = torch.full((rows, 4), 0.25, device=device)
    weight = torch.ones(hidden, dtype=torch.bfloat16, device=device)
    options = dict(
        pre_mix=incoming,
        norm_weight=weight,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    plan = prepare(
        mhc_session, "pre", (residual, fn, scale, bias), options, capacity=4096
    )
    assert plan.prepared.selection.config.backend in ("tf32_fused", "tf32_tma")
    predicted = torch.empty_like(incoming)
    binding = bind(plan, tokens=rows, pre_out=predicted)
    _, post, _, _ = mhc.run_pre(
        residual,
        fn,
        scale,
        bias,
        binding=binding,
        pre_mix=incoming,
        norm_weight=weight,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    flat = residual.flatten(1).double()
    mixes = (flat @ fn.double().T) * torch.rsqrt(
        flat.square().mean(dim=-1, keepdim=True) + 1e-20
    )
    expected = 2 * torch.sigmoid(mixes[:, 4:8] * scale.double()[1] + bias.double()[4:8])
    torch.testing.assert_close(post.double(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("capacity", [128, 4096])
def test_lagged_prefill_scalar_parity_graph(mhc_session, capacity):
    """Projection changes preserve scalar BF16 rounding and fixed-capacity replay.

    The scalar finalizer defines BF16 normalization rounding. Independent Torch
    norm reductions can straddle a BF16 midpoint; strict scalar parity prevents
    a projection optimization from changing that rounding contract.
    """

    device = require_sm120()
    hidden = 5120
    residual, x, fn, scale, bias = _make_inputs(
        tokens=capacity, hidden_size=hidden, seed=92152, device=device
    )
    incoming = torch.zeros((capacity, 4), device=device)
    incoming[:, 0] = 1
    weight = torch.ones(hidden, dtype=torch.bfloat16, device=device)
    options = dict(
        pre_mix=incoming,
        norm_weight=weight,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    plans = [
        prepare(
            mhc_session, "pre", (residual, fn, scale, bias), options, backend=backend
        )
        for backend in ("tf32_tma", "native")
    ]
    bindings = [bind(plan, pre_out=torch.empty_like(incoming)) for plan in plans]

    def run(binding, live):
        return mhc.run_pre(
            residual[:live],
            fn,
            scale,
            bias,
            binding=binding,
            pre_mix=incoming[:live],
            norm_weight=weight,
            norm_eps=1e-20,
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
        )

    for binding in bindings:
        run(binding, capacity)
    torch.cuda.synchronize(device)
    mhc_session.freeze()
    for live in (3, capacity - 1, capacity):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run(bindings[0], live)
        incoming.copy_(incoming.roll(1, dims=1))
        for output in (*actual, bindings[0].pre_out):
            output.fill_(float("nan"))
        graph.replay()
        expected = run(bindings[1], live)
        torch.cuda.synchronize(device)
        for got, want in zip(
            (*actual, bindings[0].pre_out[:live]),
            (*expected, bindings[1].pre_out[:live]),
            strict=True,
        ):
            if got.dtype == torch.bfloat16:
                torch.testing.assert_close(got, want, rtol=0, atol=0)
            else:
                torch.testing.assert_close(got, want, rtol=2e-6, atol=2e-6)
        assert bool(torch.isnan(bindings[0].pre_out[live:]).all())
        graph.reset()


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
def test_standalone_collapse_fp32_accumulation_and_frozen_replay(hidden, mhc_session):
    device = require_sm120()
    capacity = 9
    state = torch.empty(capacity, 4, hidden, dtype=torch.bfloat16, device=device)
    # BF16 intermediate accumulation would lose the small positive streams.
    streams = torch.tensor([256.0, 1.0, -256.0, 0.5], device=device)
    state.copy_(streams[None, :, None].expand_as(state))
    mix = torch.tensor([1.0, 0.75, 1.0, 0.25], device=device).repeat(capacity, 1)
    weighted = torch.empty(capacity, hidden, dtype=torch.bfloat16, device=device)
    mean = torch.empty_like(weighted)
    weighted_plan = prepare_collapse(mhc_session, state, mix, weighted)
    mean_plan = prepare_collapse(mhc_session, state, None, mean)

    def launch(rows):
        return (
            mhc.run_collapse(
                state[:rows], mix[:rows], out=weighted[:rows], plan=weighted_plan
            ),
            mhc.run_collapse(state[:rows], None, out=mean[:rows], plan=mean_plan),
        )

    launch(capacity)
    torch.cuda.synchronize(device)
    mhc_session.freeze()
    for rows in (0, 1, 7, capacity):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = launch(rows)
        pointers = tuple(t.data_ptr() for t in outputs)
        state[:, 1].add_(0.5)
        mix[:, 3].add_(0.125)
        weighted.fill_(float("nan"))
        mean.fill_(float("nan"))
        allocations = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert (
            torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocations
        )
        assert tuple(t.data_ptr() for t in outputs) == pointers
        expected = (state[:rows].float() * mix[:rows, :, None]).sum(1).bfloat16()
        expected_mean = state[:rows].float().mean(1).bfloat16()
        torch.testing.assert_close(outputs[0], expected, rtol=0, atol=0)
        torch.testing.assert_close(outputs[1], expected_mean, rtol=0, atol=0)
        assert bool(torch.isnan(weighted[rows:]).all())
        assert bool(torch.isnan(mean[rows:]).all())
        graph.reset()


@pytest.mark.parametrize(
    "tile_k,stages,tokens,geometry",
    [
        (32, 3, 1, {}),
        (32, 3, 17, {}),
        (64, 2, 1, {}),
        (64, 2, 17, {}),
        (
            64,
            2,
            1,
            {
                "projection_tile_n": 64,
                "projection_num_m_warps": 2,
                "projection_tile_m": 32,
            },
        ),
        (64, 2, 1, {"projection_tile_n": 32, "projection_num_n_warps": 4}),
        (256, 4, 1, {"projection_k_splits": 40}),
    ],
)
def test_lagged_post_pre_tf32_small_projection_tile(
    tile_k,
    stages,
    tokens,
    geometry,
    mhc_session,
    monkeypatch,
):
    if geometry:
        monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "audit")
    device = require_sm120()
    hidden = 5120
    residual, x, fn, scale, bias = _make_inputs(
        tokens=tokens,
        hidden_size=hidden,
        seed=92154,
        device=device,
    )
    _, prev_post, prev_comb = _mhc_pre_reference(
        residual,
        fn,
        scale,
        bias,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    prev_post, prev_comb = prev_post.contiguous(), prev_comb.contiguous()
    incoming = torch.zeros((tokens, 4), device=device)
    incoming[:, 0] = 1
    weight = torch.ones(hidden, dtype=torch.bfloat16, device=device)
    options = dict(
        pre_mix=incoming,
        norm_weight=weight,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    config = mhc.MhcConfig(
        backend="tf32_tma",
        projection_tile_m=16,
        projection_tile_n=8,
        projection_tile_k=tile_k,
        projection_num_stages=stages,
        projection_num_m_warps=1,
        projection_num_n_warps=1,
        projection_k_splits=2,
        lagged_prepare=False,
    )
    from dataclasses import replace

    config = replace(config, **geometry)
    from b12x.preparation import FrozenMapping

    plan = mhc.plan(
        mhc.Caps(device=device, max_tokens=tokens, hidden_size=hidden),
        invocation=FrozenMapping(
            dict(
                operation="post_pre",
                lagged_mix=True,
                has_norm_weight=True,
                norm_eps=1e-20,
                rms_eps=1e-20,
                hc_eps=1e-6,
                sinkhorn_iters=20,
            )
        ),
        override=config,
    )
    if geometry:
        from b12x.norm.mhc._tuning import TUNING

        choice = config.to_dict()
        del choice["projection_tile_m"]
        TUNING.parameter_space(plan.query, None).validate(choice)
    args = (x, residual, prev_post, prev_comb, fn, scale, bias)
    prepare(mhc_session, "post_pre", args, options, plan=plan)
    predicted = torch.empty_like(incoming)
    binding = bind(plan, pre_out=predicted)
    mhc_session.freeze()
    graph = torch.cuda.CUDAGraph()
    try:
        with mhc_session.capture(), torch.cuda.graph(graph):
            actual = mhc.run_post_pre(*args, **options, binding=binding)
        pointers = tuple(t.data_ptr() for t in (*actual, predicted))
        incoming.copy_(incoming.roll(1, dims=1))
        x.neg_()
        for output in (*actual, predicted):
            output.fill_(float("nan"))
        allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
        assert tuple(t.data_ptr() for t in (*actual, predicted)) == pointers
        current = _mhc_post_reference(x, residual, prev_post, prev_comb)
        torch.testing.assert_close(actual[0], current, rtol=0, atol=0.008)
        expected = _lagged_reference(actual[0], fn, scale, bias, incoming, weight)
        for got, want in zip((*actual[1:], predicted), expected, strict=True):
            assert bool(torch.isfinite(got).all()) and bool(got.count_nonzero())
            torch.testing.assert_close(
                got,
                want,
                rtol=2e-5,
                atol=0.008 if got.dtype == torch.bfloat16 else 4e-5,
            )
    finally:
        graph.reset()


@pytest.mark.parametrize("operation", ["pre", "post_pre"])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32, None])
def test_lagged_tf32_tma_prepared_storage_offsets(operation, weight_dtype, mhc_session):
    device = require_sm120()
    capacity, live, hidden = 1024, 9, 5120
    residual, x, fn, scale, bias = _make_inputs(
        tokens=capacity, hidden_size=hidden, seed=9153, device=device
    )
    prev_post = torch.rand((capacity, 4), device=device)
    prev_comb = torch.rand((capacity, 4, 4), device=device)
    incoming = torch.rand((capacity, 4), device=device)
    weight = (
        None
        if weight_dtype is None
        else torch.linspace(0.5, 1.5, hidden, device=device, dtype=weight_dtype)
    )
    options = dict(
        pre_mix=incoming,
        norm_weight=weight,
        norm_eps=0.0 if weight is None else 1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    args = (
        (residual, fn, scale, bias)
        if operation == "pre"
        else (x, residual, prev_post, prev_comb, fn, scale, bias)
    )
    # Unweighted lagged calls use the native prepared route by contract.
    backend = "native" if weight is None else "tf32_tma"
    plan = prepare(
        mhc_session,
        operation,
        args,
        options,
        backend=backend,
        lagged_prepare=weight is None,
    )
    assert plan.prepared.selection.config.backend == backend

    def clone_offset(tensor, offset_bytes: int):
        assert offset_bytes % tensor.element_size() == 0
        offset = offset_bytes // tensor.element_size()
        storage = tensor.new_empty(tensor.numel() + offset)
        view = storage[offset:].view_as(tensor)
        view.copy_(tensor)
        assert view.is_contiguous() and view.data_ptr() % 16 == offset_bytes
        return view

    def make_binding(y_offset_bytes: int = 0, out_offset_bytes: int = 0, y_alias=None):
        out = torch.empty_like(residual)
        y = torch.empty_like(x)
        (spec,) = plan.scratch_specs()
        return mhc.bind(
            plan,
            tokens=capacity,
            scratch=torch.empty(spec.shape, dtype=spec.dtype, device=device),
            out=clone_offset(out, out_offset_bytes) if out_offset_bytes else out,
            y=(
                y_alias
                if y_alias is not None
                else clone_offset(y, y_offset_bytes)
                if y_offset_bytes
                else y
            ),
            post=torch.empty_like(prev_post),
            comb=torch.empty_like(prev_comb),
            pre_out=torch.empty_like(incoming),
        )

    def run(rows, binding, res, x_in, norm, fn_in=fn):
        kwargs = {
            **options,
            "binding": binding,
            "norm_weight": norm,
            "pre_mix": incoming[:rows],
        }
        if operation == "pre":
            return mhc.run_pre(res[:rows], fn_in, scale, bias, **kwargs)
        return mhc.run_post_pre(
            x_in[:rows],
            res[:rows],
            prev_post[:rows],
            prev_comb[:rows],
            fn_in,
            scale,
            bias,
            **kwargs,
        )

    def outputs(binding):
        return (
            binding.out,
            binding.post_buffer,
            binding.comb_buffer,
            binding.y,
            binding.pre_out,
        )

    aligned = make_binding()
    run(live, aligned, residual, x, weight)
    torch.cuda.synchronize(device)

    # Exercise both 4-byte (word) and 2-byte (halfword) offsets for BF16 non-TMA
    # operands while keeping TMA operands (out, fn) 16-byte aligned.
    offset_cases = (4, 2) if weight is not None else (0,)
    for offset_bytes in offset_cases:
        narrow = make_binding(y_offset_bytes=offset_bytes)
        offset_residual = (
            clone_offset(residual, offset_bytes) if offset_bytes else residual
        )
        offset_x = clone_offset(x, offset_bytes) if offset_bytes else x
        if weight is None or not offset_bytes:
            offset_weight = weight
        else:
            w_off = max(offset_bytes, weight.element_size())
            offset_weight = clone_offset(weight, w_off)

        # Zero rows return without touching backing buffers. Nine live rows
        # exercise a partially filled eight-row finalizer group.
        for tensor in outputs(narrow):
            tensor.fill_(float("nan"))
        empty = run(0, narrow, offset_residual, offset_x, offset_weight)
        assert all(tensor.shape[0] == 0 for tensor in empty)
        assert all(torch.isnan(tensor).all() for tensor in outputs(narrow))

        allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        run(live, narrow, offset_residual, offset_x, offset_weight)
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
        for got, expected in zip(outputs(narrow), outputs(aligned), strict=True):
            torch.testing.assert_close(got[:live], expected[:live], rtol=0, atol=0)
            assert torch.isnan(got[live:]).all()

    if backend == "tf32_tma":
        # TMA operands (out and fn) must fail closed on non-16-byte alignment
        # without silently cloning or mutating outputs.
        bad_out_binding = make_binding(out_offset_bytes=4)
        for tensor in outputs(bad_out_binding):
            tensor.fill_(float("nan"))
        allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        with pytest.raises(ValueError, match="16-byte aligned"):
            run(live, bad_out_binding, residual, x, weight)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
        assert all(torch.isnan(tensor).all() for tensor in outputs(bad_out_binding))

        bad_fn = clone_offset(fn, 4)
        clean_binding = make_binding()
        for tensor in outputs(clean_binding):
            tensor.fill_(float("nan"))
        allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        with pytest.raises(ValueError, match="16-byte aligned"):
            run(live, clean_binding, residual, x, weight, fn_in=bad_fn)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
        assert all(torch.isnan(tensor).all() for tensor in outputs(clean_binding))

    # Supply the alias through the same prepared API as the valid offset case.
    offset_residual = clone_offset(residual, 4) if weight is not None else residual
    offset_x = clone_offset(x, 4) if weight is not None else x
    offset_weight = clone_offset(weight, 4) if weight is not None else None
    y_alias = offset_residual.view(-1)[: capacity * hidden].view_as(x)
    with pytest.raises(ValueError, match="y output must not alias"):
        run(
            live,
            make_binding(y_alias=y_alias),
            offset_residual,
            offset_x,
            offset_weight,
        )


@dsl_user_op
def _nanosleep_u32(ns: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _SlowPdlProducer:
    @cute.jit
    def __call__(
        self,
        res_flat: cute.Tensor,
        x_flat: cute.Tensor,
        mix_flat: cute.Tensor,
        n_res: Int32,
        n_x: Int32,
        n_mix: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(res_flat, x_flat, mix_flat, n_res, n_x, n_mix).launch(
            grid=((n_res + Int32(255)) // Int32(256), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        res_flat: cute.Tensor,
        x_flat: cute.Tensor,
        mix_flat: cute.Tensor,
        n_res: Int32,
        n_x: Int32,
        n_mix: Int32,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range_constexpr(8):
            _nanosleep_u32(Int32(1_000_000))
        idx = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(
            cute.arch.thread_idx()[0]
        )
        if idx < n_res:
            res_flat[idx] = Float32(2.0).to(cutlass.BFloat16)
        if idx < n_x:
            x_flat[idx] = Float32(1.5).to(cutlass.BFloat16)
        if idx < n_mix:
            mix_flat[idx] = Float32(0.25)


def _run_lagged_tf32_tma_pdl_cuda_graph_raw_case(operation: str) -> None:
    from b12x.norm.mhc import _kernels

    assert _kernels._MHC_PDL is True
    device = torch.device("cuda")
    capacity, live, hidden = 1024, 16, 5120
    residual, x, fn, scale, bias = _make_inputs(
        tokens=capacity, hidden_size=hidden, seed=92164, device=device
    )
    prev_post = torch.full((capacity, 4), 0.5, dtype=torch.float32, device=device)
    prev_comb = (
        torch.eye(4, dtype=torch.float32, device=device)
        .unsqueeze(0)
        .expand(capacity, 4, 4)
        .contiguous()
    )
    incoming = torch.full((capacity, 4), 0.25, dtype=torch.float32, device=device)
    weight = torch.linspace(0.5, 1.5, hidden, dtype=torch.bfloat16, device=device)
    options = dict(
        pre_mix=incoming,
        norm_weight=weight,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    args = (
        (residual, fn, scale, bias)
        if operation == "pre"
        else (x, residual, prev_post, prev_comb, fn, scale, bias)
    )

    session = PreparationSession()
    plan = prepare(session, operation, args, options, backend="tf32_tma")
    assert plan.prepared.selection.config.backend == "tf32_tma"
    (spec,) = plan.scratch_specs()
    binding = mhc.bind(
        plan,
        tokens=capacity,
        scratch=torch.empty(spec.shape, dtype=spec.dtype, device=device),
        out=torch.empty_like(residual),
        y=torch.empty_like(x),
        post=torch.empty_like(prev_post),
        comb=torch.empty_like(prev_comb),
        pre_out=torch.empty_like(incoming),
    )
    session.freeze()

    res_live = residual[:live]
    x_live = x[:live]
    mix_live = incoming[:live]
    live_options = {**options, "pre_mix": mix_live, "binding": binding}
    live_args = (
        (res_live, fn, scale, bias)
        if operation == "pre"
        else (x_live, res_live, prev_post[:live], prev_comb[:live], fn, scale, bias)
    )

    producer = _SlowPdlProducer()
    res_ct = from_dlpack(res_live.view(-1), assumed_align=16)
    x_ct = from_dlpack(x_live.view(-1), assumed_align=16)
    mix_ct = from_dlpack(mix_live.view(-1), assumed_align=16)
    compiled_prod = cute.compile(
        producer,
        res_ct,
        x_ct,
        mix_ct,
        Int32(res_live.numel()),
        Int32(x_live.numel()),
        Int32(mix_live.numel()),
        current_cuda_stream(),
    )

    # Warm up outside graph capture.
    compiled_prod(
        res_ct,
        x_ct,
        mix_ct,
        Int32(res_live.numel()),
        Int32(x_live.numel()),
        Int32(mix_live.numel()),
        current_cuda_stream(),
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    try:
        with session.capture(), torch.cuda.graph(graph):
            compiled_prod(
                res_ct,
                x_ct,
                mix_ct,
                Int32(res_live.numel()),
                Int32(x_live.numel()),
                Int32(mix_live.numel()),
                current_cuda_stream(),
            )
            if operation == "pre":
                actual = mhc.run_pre(*live_args, **live_options)
            else:
                actual = mhc.run_post_pre(*live_args, **live_options)

        for _ in range(3):
            res_live.zero_()
            x_live.zero_()
            mix_live.zero_()
            for out_t in (*actual, binding.pre_out[:live]):
                out_t.fill_(float("nan"))
            torch.cuda.synchronize(device)
            graph.replay()
            torch.cuda.synchronize(device)

            zeros = int((actual[0] == 0).sum().item())
            assert zeros == 0, (
                f"{operation} observed {zeros}/{actual[0].numel()} stale zeros"
            )
            expected_res = (
                torch.full_like(res_live, 2.0)
                if operation == "pre"
                else _mhc_post_reference(
                    torch.full_like(x_live, 1.5),
                    torch.full_like(res_live, 2.0),
                    prev_post[:live],
                    prev_comb[:live],
                )
            )
            torch.testing.assert_close(actual[0], expected_res, rtol=0, atol=0.008)
            expected = _lagged_reference(
                actual[0],
                fn,
                scale,
                bias,
                torch.full_like(mix_live, 0.25),
                weight,
            )
            for got, want in zip(
                (*actual[1:], binding.pre_out[:live]), expected, strict=True
            ):
                assert bool(torch.isfinite(got).all())
                torch.testing.assert_close(
                    got,
                    want,
                    rtol=2e-5,
                    atol=0.008 if got.dtype == torch.bfloat16 else 4e-5,
                )
    finally:
        graph.reset()


@pytest.mark.parametrize("operation", ["pre", "post_pre"])
def test_lagged_tf32_tma_pdl_cuda_graph_raw_safety(operation):
    """Consumer PDL must wait for an early-releasing producer before reading inputs."""
    require_sm120()
    b12x_parent = str(Path(b12x.__file__).resolve().parents[1])
    repo_root = str(Path(__file__).resolve().parents[4])
    existing_pp = os.environ.get("PYTHONPATH", "")
    py_path = os.pathsep.join(p for p in (b12x_parent, repo_root, existing_pp) if p)
    env = {**os.environ, "B12X_MHC_PDL": "1", "PYTHONPATH": py_path}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from tests.experimental.b12x.norm.test_mhc_lagged import "
                "_run_lagged_tf32_tma_pdl_cuda_graph_raw_case; "
                f"_run_lagged_tf32_tma_pdl_cuda_graph_raw_case({operation!r})"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"B12X_MHC_PDL=1 CUDA Graph RAW check failed for {operation}:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.parametrize("single_cta_groups", [1, 2])
@pytest.mark.parametrize("fuse_norm", [True, False])
def test_single_cta_finalize_2byte_storage_offsets(single_cta_groups, fuse_norm):
    """Non-lagged single-CTA finalize handles 2-byte storage-offset BF16 operands."""
    from b12x._lib.compile_plan import compile_only_launches
    from b12x.norm.mhc import _kernels

    device = require_sm120()
    tokens, hidden, split_k = 3, 4096, 64
    residual, _, fn, scale, bias = _make_inputs(
        tokens=tokens, hidden_size=hidden, seed=92171, device=device
    )
    weight = torch.linspace(0.5, 1.5, hidden, dtype=torch.bfloat16, device=device)
    partials = torch.zeros((tokens, split_k, 25), dtype=torch.float32, device=device)
    flat = residual.flatten(1).float()
    partials[:, 0, 0] = flat.square().sum(dim=-1)
    partials[:, 0, 1:25] = F.linear(flat, fn)
    r_f = residual.float()
    gram_pairs = (
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 3),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 3),
    )
    for gp, (a, b) in enumerate(gram_pairs):
        partials[:, 32, gp] = (r_f[:, a] * r_f[:, b]).sum(dim=-1)

    def clone_offset_2b(tensor: torch.Tensor) -> torch.Tensor:
        storage = tensor.new_empty(tensor.numel() + 1)
        view = storage[1:].view_as(tensor)
        view.copy_(tensor)
        assert view.is_contiguous() and view.data_ptr() % 4 == 2
        return view

    base_kwargs = dict(
        partials=partials,
        scale=scale,
        bias=bias,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-20 if fuse_norm else 0.0,
        fuse_norm=fuse_norm,
        single_cta_threads=256,
        single_cta_groups=single_cta_groups,
        active_source_splits=32,
    )

    y_aligned = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    post_aligned = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_aligned = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    with compile_only_launches():
        prog = _kernels._run_mhc_finalize_gram_launch(
            residual=residual,
            y=y_aligned,
            post=post_aligned,
            comb=comb_aligned,
            norm_weight=weight,
            **base_kwargs,
        )
    _kernels._run_mhc_finalize_gram_launch(
        residual=residual,
        y=y_aligned,
        post=post_aligned,
        comb=comb_aligned,
        norm_weight=weight,
        _prepared=prog,
        **base_kwargs,
    )
    torch.cuda.synchronize(device)

    y_pre_ref, post_ref, comb_ref = _mhc_pre_reference(
        residual,
        fn,
        scale,
        bias,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    if fuse_norm:
        y_f = y_pre_ref.float()
        y_ref = (
            y_f
            * torch.rsqrt(y_f.square().mean(dim=-1, keepdim=True) + 1e-20)
            * weight.float()
        ).bfloat16()
    else:
        y_ref = y_pre_ref

    torch.testing.assert_close(y_aligned, y_ref, rtol=1.6e-2, atol=0.008)
    torch.testing.assert_close(post_aligned, post_ref, rtol=2e-5, atol=4e-5)
    torch.testing.assert_close(comb_aligned, comb_ref, rtol=2e-5, atol=4e-5)

    for res_2b, nw_2b, y_2b in (
        (True, True, True),
        (False, True, False),
        (True, False, False),
        (False, False, True),
    ):
        res_in = clone_offset_2b(residual) if res_2b else residual
        nw_in = clone_offset_2b(weight) if nw_2b else weight
        y_out = (
            clone_offset_2b(torch.empty_like(y_aligned))
            if y_2b
            else torch.empty_like(y_aligned)
        )
        post_out = torch.empty_like(post_aligned)
        comb_out = torch.empty_like(comb_aligned)
        _kernels._run_mhc_finalize_gram_launch(
            residual=res_in,
            y=y_out,
            post=post_out,
            comb=comb_out,
            norm_weight=nw_in,
            _prepared=prog,
            **base_kwargs,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(y_out, y_aligned, rtol=0, atol=0)
        torch.testing.assert_close(post_out, post_aligned, rtol=0, atol=0)
        torch.testing.assert_close(comb_out, comb_aligned, rtol=0, atol=0)


def test_direct_lagged_launchers_overlap_and_disjoint_views():
    """Direct lagged launchers reject overlapping views but accept disjoint arena views."""
    from b12x._lib.compile_plan import compile_only_launches
    from b12x.norm.mhc import _kernels
    from b12x.norm.mhc._pre_prefill import prepare_lagged_prefill

    device = require_sm120()
    tokens, hidden, split_k = 4, 4096, 64
    residual, x, fn, scale, bias = _make_inputs(
        tokens=tokens, hidden_size=hidden, seed=92172, device=device
    )
    _, prev_post, prev_comb = _mhc_pre_reference(
        residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
    )
    prev_post = prev_post.contiguous()
    prev_comb = prev_comb.contiguous()
    pre_mix = torch.tensor(
        [[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32, device=device
    ).repeat(tokens, 1)
    weight_bf16 = torch.linspace(0.5, 1.5, hidden, dtype=torch.bfloat16, device=device)
    weight_fp32 = weight_bf16.float()

    # Pack all operands into one CUDA byte arena with disjoint storage-offset views
    # (including 2-byte offsets for BF16 and 4-byte offsets for FP32).
    arena = torch.empty(4 * 1024 * 1024, dtype=torch.uint8, device=device)
    cursor = 0

    def alloc_view(shape, dtype, align_mod16: int):
        nonlocal cursor
        rem = cursor % 16
        cursor += (align_mod16 - rem) % 16
        elem_size = torch.empty((), dtype=dtype).element_size()
        assert cursor % elem_size == 0
        nbytes = int(torch.Size(shape).numel()) * elem_size
        view = arena[cursor : cursor + nbytes].view(dtype).view(shape)
        cursor += nbytes
        assert view.is_contiguous() and view.data_ptr() % 16 == align_mod16
        return view

    x_v = alloc_view(x.shape, torch.bfloat16, 2)
    res_v = alloc_view(residual.shape, torch.bfloat16, 2)
    out_v = alloc_view(residual.shape, torch.bfloat16, 2)
    y_v = alloc_view(x.shape, torch.bfloat16, 2)
    post_v = alloc_view(prev_post.shape, torch.float32, 4)
    comb_v = alloc_view(prev_comb.shape, torch.float32, 4)
    mix_v = alloc_view(pre_mix.shape, torch.float32, 4)
    part_v = alloc_view((tokens, split_k, 25), torch.float32, 4)
    nw_bf16_v = alloc_view(weight_bf16.shape, torch.bfloat16, 2)
    nw_fp32_v = alloc_view(weight_fp32.shape, torch.float32, 4)

    x_v.copy_(x)
    res_v.copy_(residual)
    post_v.copy_(prev_post)
    comb_v.copy_(prev_comb)
    mix_v.copy_(pre_mix)
    nw_bf16_v.copy_(weight_bf16)
    nw_fp32_v.copy_(weight_fp32)

    def overlap_view(target: torch.Tensor, template: torch.Tensor) -> torch.Tensor:
        elem = template.element_size()
        nbytes = template.numel() * elem
        raw = target.view(torch.uint8).reshape(-1)
        pad = (-raw.data_ptr()) % elem
        view = raw[pad : pad + nbytes].view(template.dtype).view_as(template)
        assert view.is_contiguous()
        return view

    # 1. Direct Gram launcher: disjoint views sharing storage match aligned run
    # bit-for-bit and match the PyTorch reference.
    gram_kwargs = dict(
        x=x_v,
        residual=res_v,
        prev_post=post_v,
        prev_comb=comb_v,
        partials=part_v,
        out=out_v,
        pre_mix=mix_v,
        y=y_v,
        norm_weight=nw_bf16_v,
        norm_eps=1e-20,
        fuse_norm=True,
    )
    with compile_only_launches():
        gram_prog = _kernels._run_mhc_post_pre_prefill_gram_launch(**gram_kwargs)
    out_aligned = torch.empty_like(residual)
    part_aligned = torch.empty(
        (tokens, split_k, 25), dtype=torch.float32, device=device
    )
    y_aligned = torch.empty_like(x)
    _kernels._run_mhc_post_pre_prefill_gram_launch(
        x=x,
        residual=residual,
        prev_post=prev_post,
        prev_comb=prev_comb,
        partials=part_aligned,
        out=out_aligned,
        pre_mix=pre_mix,
        y=y_aligned,
        norm_weight=weight_bf16,
        norm_eps=1e-20,
        fuse_norm=True,
        _prepared=gram_prog,
    )
    out_v.fill_(float("nan"))
    part_v.fill_(float("nan"))
    y_v.fill_(float("nan"))
    _kernels._run_mhc_post_pre_prefill_gram_launch(**gram_kwargs, _prepared=gram_prog)
    torch.cuda.synchronize(device)

    torch.testing.assert_close(out_v, out_aligned, rtol=0, atol=0)
    torch.testing.assert_close(part_v[:, 0, 0], part_aligned[:, 0, 0], rtol=0, atol=0)
    torch.testing.assert_close(y_v, y_aligned, rtol=0, atol=0)

    expected_out = _mhc_post_reference(x, residual, prev_post, prev_comb)
    torch.testing.assert_close(out_v, expected_out, rtol=0, atol=0.008)
    expected_sq = out_v.flatten(1).float().square().sum(dim=-1)
    torch.testing.assert_close(part_v[:, 0, 0], expected_sq, rtol=1e-4, atol=1e-2)
    collapsed = (pre_mix.unsqueeze(-1) * out_v.float()).sum(1).bfloat16().float()
    expected_y = (
        collapsed
        * torch.rsqrt(collapsed.square().mean(dim=-1, keepdim=True) + 1e-20)
        * weight_bf16.float()
    ).bfloat16()
    torch.testing.assert_close(y_v, expected_y, rtol=1.6e-2, atol=0.008)

    # Direct Gram launcher: overlapping y/out, pre_mix/(out|partials), and
    # norm_weight/(out|partials) fail closed before launch.
    y_overlap_out = out_v.view(-1)[1 : 1 + y_v.numel()].view_as(y_v)
    mix_overlap_out = overlap_view(out_v, mix_v)
    mix_overlap_part = overlap_view(part_v, mix_v)
    nw_overlap_out = overlap_view(out_v, nw_bf16_v)
    nw_overlap_part = overlap_view(part_v, nw_bf16_v)
    for bad_updates in (
        {"y": y_overlap_out},
        {"pre_mix": mix_overlap_out},
        {"pre_mix": mix_overlap_part},
        {"norm_weight": nw_overlap_out},
        {"norm_weight": nw_overlap_part},
    ):
        out_v.fill_(float("nan"))
        part_v.fill_(float("nan"))
        y_v.fill_(float("nan"))
        with pytest.raises(ValueError, match="must not alias"):
            _kernels._run_mhc_post_pre_prefill_gram_launch(
                **{**gram_kwargs, **bad_updates},
                _prepared=gram_prog,
            )
        assert bool(torch.isnan(out_v).all())
        assert bool(torch.isnan(part_v).all())
        assert bool(torch.isnan(y_v).all())

    # 2. prepare_lagged_prefill: disjoint views sharing storage succeed accurately
    # for both BF16 and FP32 norm_weight and without fuse_norm.
    for nw_t, nw_aligned in (
        (nw_bf16_v, weight_bf16),
        (nw_fp32_v, weight_fp32),
        (None, None),
    ):
        prep_kwargs = dict(
            pre_mix=mix_v,
            y=y_v,
            norm_weight=nw_t,
            norm_eps=1e-20 if nw_t is not None else 0.0,
        )
        with compile_only_launches():
            prep_prog = prepare_lagged_prefill(res_v, out_v, part_v, **prep_kwargs)
        out_a = torch.empty_like(residual)
        part_a = torch.empty((tokens, split_k, 25), dtype=torch.float32, device=device)
        y_a = torch.empty_like(x)
        prepare_lagged_prefill(
            residual,
            out_a,
            part_a,
            pre_mix=pre_mix,
            y=y_a,
            norm_weight=nw_aligned,
            norm_eps=1e-20 if nw_aligned is not None else 0.0,
            _prepared=prep_prog,
        )
        out_v.fill_(float("nan"))
        part_v.fill_(float("nan"))
        y_v.fill_(float("nan"))
        prepare_lagged_prefill(res_v, out_v, part_v, **prep_kwargs, _prepared=prep_prog)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_v, out_a, rtol=0, atol=0)
        torch.testing.assert_close(part_v[:, 0, 0], part_a[:, 0, 0], rtol=0, atol=0)
        torch.testing.assert_close(y_v, y_a, rtol=0, atol=0)
        torch.testing.assert_close(out_v, residual, rtol=0, atol=0)
        torch.testing.assert_close(
            part_v[:, 0, 0],
            residual.flatten(1).float().square().sum(dim=-1),
            rtol=1e-4,
            atol=1e-2,
        )
        collapsed_res = (
            (pre_mix.unsqueeze(-1) * residual.float()).sum(1).bfloat16().float()
        )
        if nw_t is not None:
            want_y = (
                collapsed_res
                * torch.rsqrt(collapsed_res.square().mean(dim=-1, keepdim=True) + 1e-20)
                * nw_t.float()
            ).bfloat16()
        else:
            want_y = collapsed_res.bfloat16()
        torch.testing.assert_close(y_v, want_y, rtol=1.6e-2, atol=0.008)

        # Overlapping pre_mix/(output|partials) must fail before launch.
        bad_cases = [
            {"pre_mix": mix_overlap_out},
            {"pre_mix": mix_overlap_part},
        ]
        if nw_t is not None:
            bad_cases.extend(
                [
                    {"norm_weight": overlap_view(out_v, nw_t)},
                    {"norm_weight": overlap_view(part_v, nw_t)},
                ]
            )
        for bad_updates in bad_cases:
            out_v.fill_(float("nan"))
            part_v.fill_(float("nan"))
            y_v.fill_(float("nan"))
            with pytest.raises(ValueError, match="must not alias"):
                prepare_lagged_prefill(
                    res_v,
                    out_v,
                    part_v,
                    **{**prep_kwargs, **bad_updates},
                    _prepared=prep_prog,
                )
            assert bool(torch.isnan(out_v).all())
            assert bool(torch.isnan(part_v).all())
            assert bool(torch.isnan(y_v).all())
