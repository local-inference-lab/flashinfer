"""Regression tests for loading compiled Triton programs during sequence materialization."""

from __future__ import annotations

import pytest
import torch

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdn_decode, short_conv

from ..conftest import require_b12x
from ..sequence.test_short_conv import _Case as ShortConvCase


@pytest.mark.parametrize("mode", ["decode", "prefill"])
def test_short_conv_frozen_capture_without_prime(mode, tmp_path):
    device = require_b12x()
    torch.manual_seed(20261211 + (0 if mode == "decode" else 1))
    case = ShortConvCase(
        mode,
        channels=256,
        speculative_tokens=1,
        max_tokens=4,
    )
    case.batch(
        lengths=[2, 2],
        slots=[0, 1],
        fresh=[True, True],
        accepted=[1, 1],
    )
    initial_state = case.state.clone()
    expected_out, expected_state = case.oracle()

    plan = short_conv.plan(
        case.caps, invocation=short_conv.invocation_from_tensors(**case.args)
    )
    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:

        def prepare(prepared):
            (spec,) = plan.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            bound = prepared.bind(plan=plan, scratch=scratch, **case.args)
            return PreparedCall(run=lambda: short_conv.run(bound), owners=(bound,))

        with session.prepare((plan.request(name=f"sc_{mode}", prepare_call=prepare),)):
            session.freeze()
            (spec,) = plan.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = short_conv.bind(plan, scratch=scratch, **case.args)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    short_conv.run(binding)
                case.state.copy_(initial_state)
                case.args["out"].fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    out = case.args["out"]
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected_out, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(case.state, expected_state, rtol=1e-2, atol=2e-2)


def test_gdn_decode_frozen_capture_without_prime(tmp_path):
    device = require_b12x()
    torch.manual_seed(20261213)
    tokens, seqs, slots, key_heads, value_heads = 4, 2, 6, 2, 4
    conv_dim = (2 * key_heads + value_heads) * 128
    mixed_qkv = (
        torch.randn((tokens, conv_dim), dtype=torch.bfloat16, device=device) * 0.25
    )
    a = torch.randn((tokens, value_heads), dtype=torch.bfloat16, device=device) * 0.25
    b = torch.randn((tokens, value_heads), dtype=torch.bfloat16, device=device) * 0.25
    A_log = torch.zeros((value_heads,), dtype=torch.float32, device=device)
    dt_bias = torch.ones((value_heads,), dtype=torch.bfloat16, device=device) * 0.1
    initial_state = (
        torch.randn((slots, value_heads, 128, 128), dtype=torch.float32, device=device)
        * 0.1
    )
    initial_state[0].zero_()
    recurrent_state = initial_state.clone()
    query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    num_accepted_tokens = torch.tensor([1, 1], dtype=torch.int32, device=device)
    state_indices = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64, device=device)
    num_seqs = torch.tensor([seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
    output = torch.full(
        (tokens, value_heads, 128), float("nan"), dtype=torch.bfloat16, device=device
    )
    z = (
        torch.randn((tokens, value_heads, 128), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    norm_weight = torch.ones((128,), dtype=torch.bfloat16, device=device)

    caps = gdn_decode.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=seqs,
        max_state_slots=slots,
        key_heads=key_heads,
        value_heads=value_heads,
        state_index_columns=2,
        state_dtype=torch.float32,
        gate_activation="silu",
        null_state_index=0,
    )
    args = dict(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
        state_indices=state_indices,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
        z=z,
        norm_weight=norm_weight,
    )
    ref_state = initial_state.clone()
    expected = gdn_decode.reference.decode(
        mixed_qkv,
        a,
        b,
        z,
        A_log,
        dt_bias,
        norm_weight,
        ref_state,
        query_start_loc,
        num_accepted_tokens,
        state_indices,
        num_seqs,
        num_tokens,
        key_heads=key_heads,
        value_heads=value_heads,
        gate_activation="silu",
        null_state_index=0,
    )

    plan = gdn_decode.plan(
        caps, invocation=gdn_decode.invocation_from_tensors(caps, **args)
    )
    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:

        def prepare(prepared):
            (spec,) = prepared.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            bound = prepared.bind(scratch=scratch, **args)
            return PreparedCall(run=lambda: gdn_decode.run(bound), owners=(bound,))

        with session.prepare((plan.request(name="gdn_decode", prepare_call=prepare),)):
            session.freeze()
            (spec,) = plan.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = gdn_decode.bind(plan, scratch=scratch, **args)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    gdn_decode.run(binding)
                recurrent_state.copy_(initial_state)
                output.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, expected, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(recurrent_state, ref_state, rtol=1e-4, atol=2e-4)


def test_kda_decode_frozen_capture_without_prime(tmp_path):
    device = require_b12x()
    torch.manual_seed(20261214)
    tokens, seqs, slots, heads = 4, 2, 6, 4
    conv_dim = 3 * heads * 128
    mixed_qkv = (
        torch.randn((tokens, conv_dim), dtype=torch.bfloat16, device=device) * 0.25
    )
    raw_g = (
        torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device=device) * 0.25
    )
    raw_beta = torch.randn((tokens, heads), dtype=torch.bfloat16, device=device) * 0.25
    A_log = torch.zeros((heads,), dtype=torch.float32, device=device)
    dt_bias = torch.ones((heads, 128), dtype=torch.bfloat16, device=device) * 0.1
    initial_state = (
        torch.randn((slots, heads, 128, 128), dtype=torch.float32, device=device) * 0.1
    )
    initial_state[0].zero_()
    recurrent_state = initial_state.clone()
    query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    num_accepted_tokens = torch.tensor([1, 1], dtype=torch.int32, device=device)
    state_indices = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64, device=device)
    num_seqs = torch.tensor([seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([tokens], dtype=torch.int32, device=device)
    output = torch.full(
        (tokens, heads, 128), float("nan"), dtype=torch.bfloat16, device=device
    )
    z = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device=device) * 0.25
    norm_weight = torch.ones((128,), dtype=torch.bfloat16, device=device)

    caps = gdn_decode.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=seqs,
        max_state_slots=slots,
        key_heads=heads,
        value_heads=heads,
        state_index_columns=2,
        state_dtype=torch.float32,
        gate_activation="sigmoid",
        null_state_index=0,
    )
    args = dict(
        mixed_qkv=mixed_qkv,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted_tokens,
        state_indices=state_indices,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
        z=z,
        norm_weight=norm_weight,
    )
    ref_state = initial_state.clone()
    expected = gdn_decode.reference.decode_kda(
        mixed_qkv,
        raw_g,
        raw_beta,
        z,
        A_log,
        dt_bias,
        norm_weight,
        ref_state,
        query_start_loc,
        num_accepted_tokens,
        state_indices,
        num_seqs,
        num_tokens,
        heads=heads,
        null_state_index=0,
    )

    plan = gdn_decode.plan(
        caps, invocation=gdn_decode.invocation_from_tensors(caps, **args)
    )
    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:

        def prepare(prepared):
            (spec,) = prepared.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            bound = prepared.bind_kda(scratch=scratch, **args)
            return PreparedCall(run=lambda: gdn_decode.run_kda(bound), owners=(bound,))

        with session.prepare((plan.request(name="kda_decode", prepare_call=prepare),)):
            session.freeze()
            (spec,) = plan.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = gdn_decode.bind_kda(plan, scratch=scratch, **args)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    gdn_decode.run_kda(binding)
                recurrent_state.copy_(initial_state)
                output.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, expected, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(recurrent_state, ref_state, rtol=1e-4, atol=2e-4)
