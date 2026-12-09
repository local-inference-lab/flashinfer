"""Regression tests for loading compiled Triton programs during materialization."""

from __future__ import annotations

import torch

from b12x.attention import sparse_mla
from b12x.norm import hyperconnection as hc
from b12x.norm.hyperconnection import _impl as hc_impl
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x


def test_hyperconnection_grouped_rmsnorm_frozen_capture_without_prime():
    device = require_b12x()
    torch.manual_seed(20261209)
    rows, streams, width = 8, 4, 2560
    eps = 1e-6
    state = torch.randn((rows, streams * width), dtype=torch.bfloat16, device=device)
    weight = torch.randn((streams * width,), dtype=torch.bfloat16, device=device)
    normalized = torch.full(
        (rows, streams * width), float("nan"), dtype=torch.bfloat16, device=device
    )
    bottleneck = torch.empty((rows, 320), dtype=torch.bfloat16, device=device)
    block_input = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    plan = hc.plan(
        hc.Caps(device=device, max_tokens=rows, hidden_size=width, streams=streams),
        invocation={
            "operation": "grouped_rmsnorm",
            "eps": eps,
            "zero_centered": True,
        },
    )
    with PreparationSession(
        device=device, autotune=False, prime=False, compile_workers=1
    ) as session:
        def prepare(prepared):
            return PreparedCall(
                run=lambda: hc_impl.run_grouped_rmsnorm_impl(
                    state,
                    weight,
                    eps=eps,
                    plan=prepared,
                    out=normalized,
                    zero_centered=True,
                )
            )

        with session.prepare(
            (plan.request(name="hc_grouped_rmsnorm", prepare_call=prepare),)
        ):
            session.freeze()
            binding = hc.bind(
                plan,
                normalized=normalized,
                bottleneck=bottleneck,
                block_input=block_input,
                tokens=rows,
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    hc.run_grouped_rmsnorm(
                        state, weight, eps=eps, binding=binding, zero_centered=True
                    )
                normalized.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    values = state.float().reshape(rows, streams, width)
    scale = 1.0 + weight.float().reshape(streams, width)
    expected = (
        values
        * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
        * scale
    ).reshape(rows, streams * width).to(torch.bfloat16)
    torch.testing.assert_close(normalized, expected, rtol=1.6e-2, atol=2e-2)


def test_hyperconnection_gate_mean_frozen_capture_without_prime():
    device = require_b12x()
    torch.manual_seed(20261210)
    rows, streams, width = 8, 4, 2560
    normalized = torch.randn(
        (rows, streams * width), dtype=torch.bfloat16, device=device
    )
    gate_logits = torch.randn(
        (rows, streams * width), dtype=torch.bfloat16, device=device
    )
    bottleneck = torch.empty((rows, 320), dtype=torch.bfloat16, device=device)
    block_input = torch.full(
        (rows, width), float("nan"), dtype=torch.bfloat16, device=device
    )
    plan = hc.plan(
        hc.Caps(device=device, max_tokens=rows, hidden_size=width, streams=streams),
        invocation={"operation": "gate_mean"},
    )
    with PreparationSession(
        device=device, autotune=False, prime=False, compile_workers=1
    ) as session:
        def prepare(prepared):
            return PreparedCall(
                run=lambda: hc_impl.run_gate_mean_impl(
                    normalized, gate_logits, plan=prepared, out=block_input
                )
            )

        with session.prepare(
            (plan.request(name="hc_gate_mean", prepare_call=prepare),)
        ):
            session.freeze()
            binding = hc.bind(
                plan,
                normalized=normalized,
                bottleneck=bottleneck,
                block_input=block_input,
                tokens=rows,
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    hc.run_gate_mean(normalized, gate_logits, binding=binding)
                block_input.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    gated = (
        normalized.float().reshape(rows, streams, width)
        * torch.sigmoid(gate_logits.float().reshape(rows, streams, width))
    )
    expected = gated.mean(dim=1).to(torch.bfloat16)
    torch.testing.assert_close(block_input, expected, rtol=1.6e-2, atol=2e-2)


def test_pooled_selection_frozen_capture_without_prime():
    device = require_b12x()
    rows, page_size, pool_size, pool_topk = 4, 64, 4, 512
    num_cache_blocks, max_pt_width = 64, 64
    out_width = pool_topk * pool_size + pool_size - 1
    pool_indices = (
        torch.arange(pool_topk, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    positions = torch.full(
        (rows,), pool_topk * pool_size, dtype=torch.int64, device=device
    )
    request_ids = torch.arange(rows, dtype=torch.int32, device=device)
    block_table = (
        torch.arange(max_pt_width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    output = torch.full((rows, out_width), -1, dtype=torch.int32, device=device)
    active_counts = torch.full((rows,), -1, dtype=torch.int32, device=device)
    plan = sparse_mla.plan_pooled_selection(
        device=device,
        max_rows=rows,
        page_size=page_size,
        max_page_table_width=max_pt_width,
        num_cache_blocks=num_cache_blocks,
        pool_size=pool_size,
        pool_topk=pool_topk,
    )
    with PreparationSession(
        device=device, autotune=False, prime=False, compile_workers=1
    ) as session:
        def prepare(_state):
            return PreparedCall(run=lambda: None)

        with session.prepare((plan.request(name="pooled_sel", prepare_call=prepare),)):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    sparse_mla.expand_pooled_topk_to_physical_slots(
                        pool_indices,
                        positions,
                        request_ids,
                        block_table,
                        output,
                        active_counts,
                        pool_size=pool_size,
                        block_size=page_size,
                        block_stride_rows=page_size,
                        num_cache_blocks=num_cache_blocks,
                        plan=plan,
                    )
                output.fill_(-1)
                active_counts.fill_(-1)
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    expected_count = pool_topk * pool_size + 1
    assert torch.equal(
        active_counts,
        torch.full((rows,), expected_count, dtype=torch.int32, device=device),
    )
    expected_slots = torch.arange(expected_count, dtype=torch.int32, device=device)
    for row in range(rows):
        assert torch.equal(output[row, :expected_count], expected_slots)
        assert torch.all(output[row, expected_count:] == -1)
