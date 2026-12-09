"""Regression tests for eager program loading during sequence backend materialization."""

from __future__ import annotations

import torch

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import engram, mtp_feedback as mtp, ple, ple_embedding, ple_hash
from b12x.sequence.engram import _impl as engram_impl

from ..conftest import require_b12x


def test_engram_hash_frozen_capture_without_prime() -> None:
    device = require_b12x()
    caps = engram.Caps(
        device=device,
        max_tokens=7,
        max_seqs=3,
        max_requests=4,
        vocab_size=32,
        layer_id=1,
        tp_rank=0,
        tp_size=2,
    )
    geometry = engram.build_geometry(base_table_size=101, compressed_vocab_size=32)
    declaration = engram.plan(
        caps, token_map=list(range(32)), geometry=geometry, invocation={}
    )
    inputs = dict(
        token_ids=torch.arange(7, dtype=torch.int64, device=device),
        token_mask=torch.ones(7, dtype=torch.bool, device=device),
        query_start_loc=torch.tensor([0, 7, 7, 7], dtype=torch.int32, device=device),
        request_slots=torch.tensor([2, 0, 3], dtype=torch.int32, device=device),
        committed_history=torch.tensor(
            [[-1, -1, -1], [4, 5, 6], [7, -1, 9], [10, 11, 12]],
            dtype=torch.int64,
            device=device,
        ),
        num_seqs=torch.tensor([1], dtype=torch.int32, device=device),
        num_tokens=torch.tensor([7], dtype=torch.int32, device=device),
        hash_ids=torch.empty((7, 24), dtype=torch.int64, device=device),
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        captured = {}

        def prepare(state):
            spec = state.scratch_specs()[0]
            inputs["scratch"] = torch.empty(
                spec.shape, dtype=spec.dtype, device=spec.device
            )
            binding = engram_impl._bind_state(state, **inputs)
            captured["run"] = lambda: state.run(binding, 7)
            return PreparedCall(run=captured["run"], owners=(binding,))

        with session.prepare((declaration.request(name="engram", prepare_call=prepare),)):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    captured["run"]()
                inputs["hash_ids"].fill_(-777)
                graph.replay()
                torch.cuda.synchronize()
                replayed = inputs["hash_ids"].clone()
                inputs["hash_ids"].fill_(-777)
                captured["run"]()
                torch.cuda.synchronize()
                torch.testing.assert_close(replayed, inputs["hash_ids"], rtol=0.0, atol=0.0)
            finally:
                graph.reset()


def test_mtp_feedback_frozen_capture_without_prime() -> None:
    device = require_b12x()
    torch.manual_seed(201)
    caps = mtp.Caps(device=device, max_tokens=4, streams=4, hidden_size=2048)
    tensors = {
        "token_embedding": torch.randn((4, 2048), device=device, dtype=torch.bfloat16)
        * 0.2,
        "multi_state": torch.randn((4, 4, 2048), device=device, dtype=torch.bfloat16)
        * 0.2,
        "token_norm_weight": torch.ones((2048,), device=device, dtype=torch.bfloat16),
        "state_norm_weight": torch.ones(
            (4 * 2048,), device=device, dtype=torch.bfloat16
        ),
        "embedding_fc_weight": torch.randn(
            (2048, 2048), device=device, dtype=torch.bfloat16
        )
        * 0.02,
        "hidden_fc_weight": torch.randn(
            (2048, 2048), device=device, dtype=torch.bfloat16
        )
        * 0.02,
        "output": torch.empty((4, 4, 2048), device=device, dtype=torch.bfloat16),
    }
    declaration = mtp.plan(caps, invocation=mtp.invocation_from_tensors(**tensors))
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        captured = {}

        def prepare(state):
            (spec,) = state.layout.scratch_specs()
            tensors["scratch"] = torch.empty(
                spec.shape, dtype=spec.dtype, device=spec.device
            )
            binding = state.bind(**tensors)
            captured["run"] = lambda: state.run(binding)
            return PreparedCall(run=captured["run"], owners=(binding,))

        with session.prepare((declaration.request(name="mtp", prepare_call=prepare),)):
            session.freeze()
            # Run once while frozen (unpatched main raises KernelResolutionFrozenError on
            # _token_norm_kernel here) before capturing the CUDA graph.
            captured["run"]()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    captured["run"]()
                tensors["output"].fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                replayed = tensors["output"].clone()
                tensors["output"].fill_(float("nan"))
                captured["run"]()
                torch.cuda.synchronize()
                assert torch.isfinite(replayed).all()
                torch.testing.assert_close(replayed, tensors["output"], rtol=0.0, atol=0.0)
            finally:
                graph.reset()


def test_ple_hash_frozen_capture_without_prime() -> None:
    device = require_b12x()
    caps = ple_hash.Caps(
        device=device,
        max_tokens=2,
        max_seqs=1,
        vocab_size=100,
        eos_token_id=99,
        max_order=3,
        heads_per_order=2,
        dense_layer_ordinal=0,
        base_table_size=101,
    )
    geometry = ple_hash.compute_geometry(caps)
    gt = ple_hash.allocate_geometry(geometry, device=device)
    n_heads = int(gt.prime_sizes.numel())
    tensors = dict(
        token_ids=torch.tensor([9, 10], device=device, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2], device=device, dtype=torch.int32),
        committed_history=torch.full((1, 2), -1, device=device, dtype=torch.int64),
        num_seqs=torch.tensor([1], device=device, dtype=torch.int32),
        num_tokens=torch.tensor([2], device=device, dtype=torch.int32),
        out=torch.empty((2, n_heads), device=device, dtype=torch.int64),
    )
    declaration = ple_hash.plan(
        caps,
        geometry=geometry,
        prime_sizes=gt.prime_sizes,
        table_offsets=gt.table_offsets,
        multipliers=gt.multipliers,
        invocation=ple_hash.invocation_from_tensors(**tensors),
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        captured = {}

        def prepare(state):
            (spec,) = state.layout.scratch_specs()
            tensors["scratch"] = torch.empty(
                spec.shape, dtype=spec.dtype, device=spec.device
            )
            binding = state.bind(**tensors)
            captured["run"] = lambda: state.run(binding)
            return PreparedCall(run=captured["run"], owners=(binding,))

        with session.prepare((declaration.request(name="ph", prepare_call=prepare),)):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    captured["run"]()
                tensors["out"].fill_(-777)
                graph.replay()
                torch.cuda.synchronize()
                replayed = tensors["out"].clone()
                tensors["out"].fill_(-777)
                captured["run"]()
                torch.cuda.synchronize()
                torch.testing.assert_close(replayed, tensors["out"], rtol=0.0, atol=0.0)
            finally:
                graph.reset()


def test_ple_layer_frozen_capture_without_prime() -> None:
    device = require_b12x()
    torch.manual_seed(202)
    residual = torch.randn((4, 4, 64), device=device, dtype=torch.bfloat16)
    key = torch.randn_like(residual)
    value = torch.randn((4, 64), device=device, dtype=torch.bfloat16)
    w0 = torch.ones((4 * 64,), device=device, dtype=torch.bfloat16)
    conv_weight = torch.randn((4 * 64, 3), device=device, dtype=torch.bfloat16) * 0.1
    conv_state = torch.zeros((4, 4 * 64, 4), device=device, dtype=torch.bfloat16)
    initial_state = conv_state.clone()
    caps = ple.Caps(
        device=device,
        mode="decode",
        max_tokens=4,
        max_seqs=2,
        max_state_slots=4,
        max_speculative_tokens=2,
        streams=4,
        hidden_size=64,
        kernel_size=3,
        dilation=1,
    )
    out = torch.empty_like(residual)
    tensors = dict(
        residual=residual,
        key=key,
        value=value,
        k_norm_weight=w0,
        q_norm_weight=w0,
        u_norm_weight=w0,
        conv_weight=conv_weight,
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
        state_slot_ids=torch.tensor([0, 1], dtype=torch.int64, device=device),
        state_is_fresh=torch.tensor([False, False], dtype=torch.bool, device=device),
        num_accepted_tokens=torch.tensor([1, 1], dtype=torch.int32, device=device),
        num_seqs=torch.tensor([2], dtype=torch.int32, device=device),
        num_tokens=torch.tensor([4], dtype=torch.int32, device=device),
        conv_state=conv_state,
        out=out,
        request_is_prefill=None,
    )
    declaration = ple.plan(caps, invocation=ple.invocation_from_tensors(**tensors))
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        captured = {}

        def prepare(state):
            (spec,) = state.layout.scratch_specs()
            tensors["scratch"] = torch.empty(
                spec.shape, dtype=spec.dtype, device=spec.device
            )
            binding = state.bind(**tensors)
            captured["run"] = lambda: state.run(binding, eps=1e-6)
            return PreparedCall(run=captured["run"], owners=(binding,))

        with session.prepare((declaration.request(name="ple", prepare_call=prepare),)):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    captured["run"]()
                conv_state.copy_(initial_state)
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                replayed = out.clone()
                conv_state.copy_(initial_state)
                out.fill_(float("nan"))
                captured["run"]()
                torch.cuda.synchronize()
                assert torch.isfinite(replayed).all()
                torch.testing.assert_close(replayed, out, rtol=0.0, atol=0.0)
            finally:
                graph.reset()


def test_ple_embedding_frozen_capture_without_prime() -> None:
    device = require_b12x()
    torch.manual_seed(203)
    caps = ple_embedding.Caps(
        device=device,
        max_tokens=4,
        max_seqs=2,
        vocab_size=100,
        eos_token_id=99,
        max_order=3,
        heads_per_order=2,
        dense_layer_ordinal=0,
        base_table_size=5,
        embedding_dim=64,
        tp_rank=0,
        tp_size=1,
        table_alignment=8,
        quant_mode="bf16",
        table_memory="device",
    )
    geometry = ple_embedding.compute_geometry(
        caps,
        prime_sizes=torch.tensor([5, 7, 11, 13], dtype=torch.int64),
        table_offsets=torch.tensor([0, 5, 12, 23], dtype=torch.int64),
        multipliers=torch.tensor([11, 13, 17], dtype=torch.int64),
    )
    gt = ple_hash.allocate_geometry(geometry, device=device)
    layout = ple_embedding.storage_layout(caps)
    weight = torch.randn(layout.weight_shape, device=device, dtype=torch.bfloat16)
    tensors = dict(
        weight=weight,
        weight_scale=None,
        weight_scale_2=None,
        token_ids=torch.tensor([1, 2, 3, 4], device=device, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2, 4], device=device, dtype=torch.int32),
        committed_history=torch.full((2, 2), -1, device=device, dtype=torch.int64),
        num_seqs=torch.tensor([2], device=device, dtype=torch.int32),
        num_tokens=torch.tensor([4], device=device, dtype=torch.int32),
        out=torch.empty(
            layout.output_shape, device=device, dtype=layout.output_dtype
        ),
    )
    declaration = ple_embedding.plan(
        caps,
        geometry=geometry,
        prime_sizes=gt.prime_sizes,
        table_offsets=gt.table_offsets,
        multipliers=gt.multipliers,
        invocation=ple_embedding.invocation_from_tensors(**tensors),
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        captured = {}

        def prepare(state):
            (spec,) = state.layout.scratch_specs()
            tensors["scratch"] = torch.empty(
                spec.shape, dtype=spec.dtype, device=spec.device
            )
            binding = state.bind(**tensors)
            captured["run"] = lambda: state.run(binding)
            return PreparedCall(run=captured["run"], owners=(binding,))

        with session.prepare((declaration.request(name="pe", prepare_call=prepare),)):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    captured["run"]()
                tensors["out"].fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                replayed = tensors["out"].clone()
                tensors["out"].fill_(float("nan"))
                captured["run"]()
                torch.cuda.synchronize()
                assert torch.isfinite(replayed).all()
                torch.testing.assert_close(
                    replayed, tensors["out"], rtol=0.0, atol=0.0
                )
            finally:
                graph.reset()
