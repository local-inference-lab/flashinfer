"""Tests for SM121 L2 window budget and ring-indexed GDN prefill hooks."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.sequence import gdn_prefill
from b12x.sequence._shared.delta_prefill import _cute_kernels
from b12x.sequence._shared.delta_prefill.workspace import (
    CHUNK_TOKENS,
    WINDOW_BYTES_BUDGET,
    default_window_tiles,
)
from b12x.sequence.gdn_prefill._tuning import TUNING, GdnPrefillQuery
from b12x.testing.delta_prefill_cases import PrefillCase, make_inputs

from tests.experimental.b12x.conftest import require_b12x


def test_sm121_window_budget_is_bounded_and_preserves_sm120():
    query = GdnPrefillQuery(
        key_heads=16,
        value_heads=32,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        intermediate_dtype="bfloat16",
        qk_l2norm=True,
        checkpoint_export=True,
        max_tokens=8192,
        max_seqs=16,
        max_state_slots=64,
        null_state_index=0,
    )
    sm120 = DeviceIdentity("nvidia", (12, 0), 148, "synthetic SM120")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "synthetic SM121")

    cfg_120 = TUNING.default_config(query, sm120)
    cfg_121 = TUNING.default_config(query, sm121)

    expected_sm120 = default_window_tiles(
        query.heads,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=WINDOW_BYTES_BUDGET,
    )
    expected_sm121 = default_window_tiles(
        query.heads, query.max_tokens, query.max_seqs, window_bytes_budget=9 << 20
    )
    assert cfg_120.window_tiles == 83
    assert cfg_121.window_tiles == 20
    assert cfg_120.window_tiles == expected_sm120
    assert cfg_121.window_tiles == expected_sm121
    assert cfg_121.window_tiles < cfg_120.window_tiles


def test_side_resources_canonicalizes_cuda_device_and_isolates_ordinals(monkeypatch):
    side_backup = dict(_cute_kernels._SIDE)
    _cute_kernels._SIDE.clear()
    try:
        current_dev = [0]
        capturing = [False]

        class _FakeStream:
            def __init__(self, *, device):
                self.device = device

        class _FakeEvent:
            def record(self, _stream):
                pass

        monkeypatch.setattr(torch.cuda, "current_device", lambda: current_dev[0])
        monkeypatch.setattr(
            torch.cuda, "is_current_stream_capturing", lambda: capturing[0]
        )
        monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
        monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda dev: _FakeStream(device=dev)
        )

        res_explicit = _cute_kernels._side_resources(torch.device("cuda:0"), 3)
        assert None not in _cute_kernels._SIDE
        assert 0 in _cute_kernels._SIDE

        # Capture with unindexed torch.device("cuda") must hit the warmed ordinal 0 pool.
        capturing[0] = True
        res_implicit = _cute_kernels._side_resources(torch.device("cuda"), 3)
        assert res_implicit is res_explicit

        # Switching to device 1 must not reuse device 0's handles and must fail during capture.
        current_dev[0] = 1
        with pytest.raises(RuntimeError, match="must be created by a warm run"):
            _cute_kernels._side_resources(torch.device("cuda"), 3)

        capturing[0] = False
        res_dev1 = _cute_kernels._side_resources(torch.device("cuda"), 3)
        assert res_dev1 is not res_explicit
        assert set(_cute_kernels._SIDE.keys()) == {0, 1}
        assert res_dev1.stream.device == torch.device("cuda:1")
    finally:
        _cute_kernels._SIDE.clear()
        _cute_kernels._SIDE.update(side_backup)


def test_ring_vs_linear_launch_row_capacity_guards(monkeypatch):
    prep_backup = dict(_cute_kernels._PREPARE_CACHE)
    rec_backup = dict(_cute_kernels._RECURRENCE_CACHE)
    _cute_kernels._PREPARE_CACHE.clear()
    _cute_kernels._RECURRENCE_CACHE.clear()
    try:
        monkeypatch.setattr(
            _cute_kernels, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
        )
        monkeypatch.setattr(_cute_kernels, "_PrepareKernel", lambda **kw: object())
        monkeypatch.setattr(_cute_kernels, "_RecurrenceKernel", lambda **kw: object())
        monkeypatch.setattr(
            _cute_kernels, "b12x_compile", lambda *a, **kw: lambda *x: None
        )
        monkeypatch.setattr(_cute_kernels, "attach_programs", lambda *a, **kw: None)
        monkeypatch.setattr(_cute_kernels, "current_cuda_stream", lambda: None)
        monkeypatch.setattr(_cute_kernels, "_fake_pointer", lambda *a, **kw: None)
        monkeypatch.setattr(_cute_kernels, "_pointer", lambda *a, **kw: None)

        caps = SimpleNamespace(
            is_gdn=True,
            heads=4,
            key_heads=4,
            qk_l2norm=True,
            tiles_capacity=16,
            checkpoint_export=False,
            null_state_index=0,
        )
        state = SimpleNamespace(
            caps=caps,
            window_tiles=2,
            max_windows=4,
            recurrence_rows=4,
            v_split=1,
            k_split=1,
            stages=2,
            max_sequence_tiles=16,
        )

        def _make_binding(
            *,
            token_capacity: int = 128,
            q_rows: int = 128,
            v_rows: int = 128,
            g_rows: int = 128,
            out_rows: int = 128,
        ):
            t_i32 = torch.zeros((4,), dtype=torch.int32)
            t_f32 = torch.zeros((4,), dtype=torch.float32)
            return SimpleNamespace(
                _state=state,
                token_capacity=token_capacity,
                q=torch.zeros((q_rows, 4, 128), dtype=torch.bfloat16),
                k=torch.zeros((q_rows, 4, 128), dtype=torch.bfloat16),
                v=torch.zeros((v_rows, 4, 128), dtype=torch.bfloat16),
                raw_g=torch.zeros((g_rows, 4), dtype=torch.bfloat16),
                raw_beta=torch.zeros((g_rows, 4), dtype=torch.bfloat16),
                A_log=t_f32,
                dt_bias=t_f32,
                cu_seqlens=t_i32,
                band_base=t_i32,
                sorted_seq=t_i32,
                window_table=t_i32,
                pos_seq=t_i32,
                pos_local=t_i32,
                initial_state_indices=t_i32,
                final_state_indices=torch.zeros((4, 1), dtype=torch.int32),
                checkpoint_state_indices=t_i32,
                checkpoint_offsets=t_i32,
                num_seqs=t_i32,
                ready_flags=t_i32,
                ws=torch.zeros((64,), dtype=torch.uint8),
                recurrent_state=torch.zeros((4, 4, 128, 128), dtype=torch.float32),
                output=torch.zeros((out_rows, 4, 128), dtype=torch.bfloat16),
            )

        base = _make_binding()
        _, prep_lin = _cute_kernels._compile_prepare(base, ring_qkv=False)
        _, prep_ring = _cute_kernels._compile_prepare(base, ring_qkv=True)
        _, rec_lin = _cute_kernels._compile_recurrence(
            base, ring_qkv=False, ring_out=False
        )
        _, rec_ring = _cute_kernels._compile_recurrence(
            base, ring_qkv=True, ring_out=True
        )

        # Ring-sized binding (2 * 2 * 16 = 64 < 128) must be rejected by linear programs.
        ring_binding = _make_binding(q_rows=64, v_rows=64, g_rows=128, out_rows=64)
        with pytest.raises(ValueError, match="prepare requires q/k rows >= 128"):
            prep_lin(ring_binding, 1.0, 1.0, 1e-6, 0)
        with pytest.raises(ValueError, match="recurrence requires v rows >= 128"):
            rec_lin(ring_binding, 0)

        # Ring-sized raw_g/raw_beta (64 < 128) must be rejected even with ring_qkv=True.
        bad_g_binding = _make_binding(q_rows=64, v_rows=64, g_rows=64, out_rows=64)
        with pytest.raises(ValueError, match="linear raw_g/raw_beta rows >= 128"):
            prep_ring(bad_g_binding, 1.0, 1.0, 1e-6, 0)

        # Undersized 1-slot ring buffers (32 < 64) must fail immediately on window 0
        # before any GPU state mutation or window-1 callback can run.
        undersized = _make_binding(q_rows=32, v_rows=32, g_rows=128, out_rows=32)
        with pytest.raises(ValueError, match="prepare requires q/k rows >= 64"):
            prep_ring(undersized, 1.0, 1.0, 1e-6, 0)
        with pytest.raises(ValueError, match="recurrence requires v rows >= 64"):
            rec_ring(undersized, 0)

        # Valid ring binding passes on both even and odd windows.
        prep_ring(ring_binding, 1.0, 1.0, 1e-6, 0)
        prep_ring(ring_binding, 1.0, 1.0, 1e-6, 1)
        rec_ring(ring_binding, 0)
        rec_ring(ring_binding, 1)
    finally:
        _cute_kernels._PREPARE_CACHE.clear()
        _cute_kernels._PREPARE_CACHE.update(prep_backup)
        _cute_kernels._RECURRENCE_CACHE.clear()
        _cute_kernels._RECURRENCE_CACHE.update(rec_backup)


def test_run_prefill_resolves_resources_inside_target_cuda_device(monkeypatch):
    from contextlib import contextmanager

    order = []
    active_device = [None]
    target = torch.device("cuda:1")

    @contextmanager
    def fake_cuda_device(dev):
        order.append(("enter", dev))
        prev = active_device[0]
        active_device[0] = dev
        try:
            yield
        finally:
            active_device[0] = prev
            order.append(("exit", dev))

    def fake_side_resources(dev, windows):
        order.append(("side_resources", dev, active_device[0], windows))
        # Return insufficient events to exit cleanly right after verifying device scoping.
        return _cute_kernels._SideResources(
            stream=None, events=[], out_stream=None, out_events=[]
        )

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(_cute_kernels, "_side_resources", fake_side_resources)

    binding = SimpleNamespace(
        _state=SimpleNamespace(max_windows=2),
        output=SimpleNamespace(device=target),
    )
    with pytest.raises(ValueError, match="prepared prefill event capacity"):
        _cute_kernels.run_prefill(
            binding,
            programs=(lambda _b: None, lambda *_a: None, lambda *_a: None),
            resources=None,
            lower_bound=-1e9,
            scale=1.0,
            eps=1e-6,
        )
    assert order == [
        ("enter", target),
        ("side_resources", target, target, 2),
        ("exit", target),
    ]


def test_ring_qkv_rejects_kda_and_run_prefill_validates_out_events():
    kda_binding = SimpleNamespace(
        _state=SimpleNamespace(caps=SimpleNamespace(is_gdn=False), max_windows=2),
        output=SimpleNamespace(device=torch.device("cpu")),
    )
    with pytest.raises(ValueError, match="ring_qkv is only supported for GDN prefill"):
        _cute_kernels._compile_prepare(kda_binding, ring_qkv=True)
    with pytest.raises(ValueError, match="ring_qkv is only supported for GDN prefill"):
        _cute_kernels._compile_recurrence(kda_binding, ring_qkv=True)

    resources = SimpleNamespace(events=[None] * 5, out_events=[None])
    with pytest.raises(ValueError, match="output event capacity is insufficient"):
        _cute_kernels.run_prefill(
            kda_binding,
            programs=(None, None, None),
            resources=resources,
            lower_bound=-1e9,
            scale=1.0,
            eps=1e-6,
            on_window_output=lambda _b, _w: None,
        )


def test_ring_qkv_and_ring_out_match_linear_prefill_bit_exact():
    device = require_b12x()

    torch.manual_seed(7)
    # Ragged multi-sequence lengths with partial tails (<16 tokens) and >=3
    # windows on both SM120 (36 MiB budget -> 83 tiles/window) and SM121.
    case = PrefillCase(
        recipe="gdn",
        lengths=(907, 1341, 525, 419),
        key_heads=16,
        value_heads=32,
    )
    values = make_inputs(case, device=device)
    args = dict(values)
    args["a"], args["b"] = args.pop("raw_g"), args.pop("raw_beta")

    tokens = int(args["q"].shape[0])
    key_heads = int(args["q"].shape[1])
    value_heads = int(args["v"].shape[1])
    head_dim = int(args["q"].shape[2])

    caps = gdn_prefill.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=int(args["cu_seqlens"].numel() - 1),
        max_state_slots=int(args["recurrent_state"].shape[0]),
        key_heads=key_heads,
        value_heads=value_heads,
        head_dim=head_dim,
        model_dtype=torch.bfloat16,
        state_dtype=args["recurrent_state"].dtype,
        intermediate_dtype=torch.bfloat16,
        qk_l2norm=True,
        checkpoint_export=True,
        null_state_index=0,
    )

    state_lin = args["recurrent_state"].clone()
    out_lin = torch.zeros_like(args["output"])
    lin_args = dict(args, recurrent_state=state_lin, output=out_lin)

    plan = gdn_prefill.plan(
        caps, invocation=gdn_prefill.invocation_from_tensors(**lin_args)
    )
    saved = {}

    def prepare(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = state.bind(scratch=scratch, **lin_args)
        saved["binding"] = binding
        saved["scratch"] = scratch
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((plan.request(name="linear", prepare_call=prepare),))
        state = plan.prepared.state
        assert state.layout.max_windows >= 3
        state.run(saved["binding"])
        torch.cuda.synchronize(device)

        window_tiles = int(state.layout.window_tiles)
        ring_tokens = 2 * window_tiles * CHUNK_TOKENS
        q_ring = torch.empty(
            (ring_tokens, key_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        k_ring = torch.empty(
            (ring_tokens, key_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        v_ring = torch.empty(
            (ring_tokens, value_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        out_ring = torch.empty(
            (ring_tokens, value_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        out_reconstructed = torch.zeros_like(out_lin)
        state_ring = args["recurrent_state"].clone()

        binding_ring = replace(
            saved["binding"],
            q=q_ring,
            k=k_ring,
            v=v_ring,
            output=out_ring,
            recurrent_state=state_ring,
        )
        resources = _cute_kernels.prewarm_binding(
            binding_ring, ring_qkv=True, ring_out=True
        )
        prologue, prepare_ring, recurrence_ring = _cute_kernels.compile_binding(
            binding_ring, ring_qkv=True, ring_out=True
        )

        cu = args["cu_seqlens"]
        chunk_offsets = torch.arange(CHUNK_TOKENS, device=device, dtype=torch.int64)

        def _window_token_map(b, window: int):
            t0 = window * window_tiles
            t1 = min(t0 + window_tiles, int(b.pos_seq.numel()))
            tile_count = t1 - t0
            ring_base = (window & 1) * window_tiles
            seqs = b.pos_seq[t0:t1].to(torch.int64)
            locals_ = b.pos_local[t0:t1].to(torch.int64)
            valid_tile = seqs >= 0
            safe_seqs = seqs.clamp_min(0)
            seq_start = cu[safe_seqs].to(torch.int64)
            seq_end = cu[safe_seqs + 1].to(torch.int64)
            src_tok = (
                seq_start[:, None]
                + locals_[:, None] * CHUNK_TOKENS
                + chunk_offsets[None, :]
            )
            dst_tok = (
                ring_base + torch.arange(tile_count, device=device, dtype=torch.int64)
            )[:, None] * CHUNK_TOKENS + chunk_offsets[None, :]
            valid = valid_tile[:, None] & (src_tok < seq_end[:, None])
            return src_tok[valid], dst_tok[valid]

        def on_window_prepare(b, window: int) -> None:
            src_idx, dst_idx = _window_token_map(b, window)
            if src_idx.numel() > 0:
                q_ring[dst_idx] = args["q"][src_idx]
                k_ring[dst_idx] = args["k"][src_idx]
                v_ring[dst_idx] = args["v"][src_idx]

        def on_window_output(b, window: int) -> None:
            src_idx, dst_idx = _window_token_map(b, window)
            if src_idx.numel() > 0:
                out_reconstructed[src_idx] = out_ring[dst_idx]

        _cute_kernels.run_prefill(
            binding_ring,
            programs=(prologue, prepare_ring, recurrence_ring),
            resources=resources,
            lower_bound=-1e9,
            scale=1.0 / math.sqrt(head_dim),
            eps=1e-6,
            on_window_prepare=on_window_prepare,
            on_window_output=on_window_output,
        )
        torch.cuda.synchronize(device)

        torch.testing.assert_close(out_reconstructed, out_lin, atol=0.0, rtol=0.0)
        torch.testing.assert_close(state_ring, state_lin, atol=0.0, rtol=0.0)

        # Verify CUDA-graph capture and replay of the 3-stream ring pipeline using
        # static-shape callbacks and automatic prewarmed resource resolution (resources=None).
        window_maps = [
            _window_token_map(binding_ring, w) for w in range(state.layout.max_windows)
        ]
        out_graph = torch.zeros_like(out_lin)
        state_graph = args["recurrent_state"].clone()
        binding_graph = replace(binding_ring, recurrent_state=state_graph)

        def on_window_prepare_graph(_b, window: int) -> None:
            src_idx, dst_idx = window_maps[window]
            if src_idx.numel() > 0:
                q_ring.index_copy_(0, dst_idx, args["q"].index_select(0, src_idx))
                k_ring.index_copy_(0, dst_idx, args["k"].index_select(0, src_idx))
                v_ring.index_copy_(0, dst_idx, args["v"].index_select(0, src_idx))

        def on_window_output_graph(_b, window: int) -> None:
            src_idx, dst_idx = window_maps[window]
            if src_idx.numel() > 0:
                out_graph.index_copy_(0, src_idx, out_ring.index_select(0, dst_idx))

        def _run_graph_pipeline() -> None:
            _cute_kernels.run_prefill(
                binding_graph,
                programs=(prologue, prepare_ring, recurrence_ring),
                resources=None,
                lower_bound=-1e9,
                scale=1.0 / math.sqrt(head_dim),
                eps=1e-6,
                on_window_prepare=on_window_prepare_graph,
                on_window_output=on_window_output_graph,
            )

        # Warm-run the static-shape callbacks eagerly before CUDA-graph capture.
        _run_graph_pipeline()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_graph, out_lin, atol=0.0, rtol=0.0)
        torch.testing.assert_close(state_graph, state_lin, atol=0.0, rtol=0.0)

        graph = torch.cuda.CUDAGraph()
        try:
            state_graph.copy_(args["recurrent_state"])
            out_graph.zero_()
            with torch.cuda.graph(graph):
                _run_graph_pipeline()
            for _ in range(2):
                state_graph.copy_(args["recurrent_state"])
                out_graph.zero_()
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_graph, out_lin, atol=0.0, rtol=0.0)
                torch.testing.assert_close(state_graph, state_lin, atol=0.0, rtol=0.0)
        finally:
            graph.reset()
