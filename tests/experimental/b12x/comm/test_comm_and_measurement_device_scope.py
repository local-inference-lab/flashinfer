"""Multi-GPU CUDA device and stream scoping tests for PCIe/RoCE launchers and measurement."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch


def _install_two_ordinal_env(monkeypatch: pytest.MonkeyPatch):
    """Simulate two CUDA ordinals (ambient GPU 0 vs target GPU 1)."""
    active = [0]
    streams = {
        0: SimpleNamespace(
            cuda_stream=0xAAA0,
            device=torch.device("cuda", 0),
            wait_stream=lambda _other: None,
            synchronize=lambda: None,
        ),
        1: SimpleNamespace(
            cuda_stream=0xBBB1,
            device=torch.device("cuda", 1),
            wait_stream=lambda _other: None,
            synchronize=lambda: None,
        ),
    }
    stream_queries: list[tuple[object, int]] = []

    @contextmanager
    def fake_device(dev):
        prev = active[0]
        if isinstance(dev, int):
            active[0] = dev
        else:
            d = torch.device(dev)
            active[0] = active[0] if d.index is None else int(d.index)
        try:
            yield
        finally:
            active[0] = prev

    def fake_current_stream(dev=None):
        if dev is None:
            ordinal = active[0]
        elif isinstance(dev, int):
            ordinal = dev
        else:
            d = torch.device(dev)
            ordinal = active[0] if d.index is None else int(d.index)
        stream_queries.append((dev, ordinal))
        return streams[ordinal]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active[0])
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "current_stream", fake_current_stream)
    return active, streams, stream_queries


def _make_stub_compiler(
    active: list[int],
    compile_events: list[tuple[int, int]],
    launch_events: list[tuple[int, int]],
):
    def fake_compile(_launch, *args, **_kwargs):
        compile_events.append((active[0], int(args[-1])))

        def raw(*call_args):
            launch_events.append((active[0], int(call_args[-1])))

        return raw

    return fake_compile


def _make_stub_require_sms(
    active: list[int],
    require_events: list[tuple[int, object, int, str]],
):
    def fake_require(min_sms, *, device=None, stream=None, owner=""):
        require_events.append((active[0], device, int(stream), owner))

    return fake_require


def test_pcie_device_indexed_launchers_scope_compile_and_run_to_target_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import (
        _dcp_kv_dedup_hash_cute,
        _dcp_kv_gather_cute,
        _dcp_topk_cute,
        _hierarchical_cute,
        _kimi_route_cute,
        _ring_gather_cute,
        _runtime_gather_cute,
        _twoshot_cute,
        _vocab_argmax_cute,
        _wire_mxfp8_cute,
        _word_exchange,
    )

    active, _streams, _stream_queries = _install_two_ordinal_env(monkeypatch)
    slabs4 = (256, 512, 768, 1024)
    slabs8 = tuple(256 * (i + 1) for i in range(8))
    slabs16 = tuple(256 * (i + 1) for i in range(16))

    compile_events: list[tuple[int, int]] = []
    launch_events: list[tuple[int, int]] = []
    require_events: list[tuple[int, object, int, str]] = []

    stub_compile = _make_stub_compiler(active, compile_events, launch_events)
    stub_require = _make_stub_require_sms(active, require_events)

    for mod, compile_attr in (
        (_dcp_kv_dedup_hash_cute, "b12x_compile"),
        (_dcp_kv_gather_cute, "b12x_compile"),
        (_dcp_topk_cute, "b12x_compile"),
        (_hierarchical_cute, "b12x_compile"),
        (_twoshot_cute, "b12x_compile"),
        (_vocab_argmax_cute, "b12x_compile"),
        (_wire_mxfp8_cute, "b12x_compile"),
        (_kimi_route_cute, "compile_kernel"),
        (_ring_gather_cute, "compile_kernel"),
        (_runtime_gather_cute, "compile_kernel"),
        (_word_exchange, "compile_kernel"),
    ):
        monkeypatch.setattr(mod, compile_attr, stub_compile)
        if hasattr(mod, "require_min_compute_sms"):
            monkeypatch.setattr(mod, "require_min_compute_sms", stub_require)

    cached_fns = (
        _dcp_kv_dedup_hash_cute._get_compiled_hash_clear,
        _dcp_kv_dedup_hash_cute._get_compiled_hash_encode_insert,
        _dcp_kv_dedup_hash_cute._get_compiled_hash_block_count,
        _dcp_kv_dedup_hash_cute._get_compiled_hash_assign_uids,
        _dcp_kv_dedup_hash_cute._get_compiled_hash_remap_scratch,
        _dcp_kv_gather_cute._get_compiled_kv_gather,
        _dcp_kv_gather_cute._get_compiled_kv_gather_dedup,
        _dcp_topk_cute._get_compiled_topk_stage,
        _dcp_topk_cute._get_compiled_fused_topk_merge,
        _hierarchical_cute.get_hierarchical_launcher,
        _twoshot_cute.get_twoshot_launcher,
        _vocab_argmax_cute.get_vocab_argmax_launcher,
        _wire_mxfp8_cute._compiled_wire_mxfp8_rsag,
        _kimi_route_cute.compile_row_route_tp8,
        _kimi_route_cute.compile_row_route,
        _kimi_route_cute.compile_single_row_route,
        _ring_gather_cute.compile_varlen_ring,
        _runtime_gather_cute.compile_selected_gather,
        _word_exchange.compile_word_exchange,
    )
    for fn in cached_fns:
        fn.cache_clear()

    try:
        cases = [
            (
                "hash_clear",
                False,
                lambda: _dcp_kv_dedup_hash_cute._get_compiled_hash_clear(
                    device_index=1
                )(16, 32, table_size=64, grid_x=1),
            ),
            (
                "hash_encode_insert",
                False,
                lambda: _dcp_kv_dedup_hash_cute._get_compiled_hash_encode_insert(
                    4, False, device_index=1
                )(
                    16,
                    32,
                    None,
                    64,
                    80,
                    96,
                    112,
                    n_elements=64,
                    topk=8,
                    group_records=16,
                    local_page_records=128,
                    pt_rows=1,
                    page_width=1,
                    pt_row_stride=1,
                    num_pages=64,
                    table_size=128,
                    grid_x=1,
                ),
            ),
            (
                "hash_block_count",
                False,
                lambda: _dcp_kv_dedup_hash_cute._get_compiled_hash_block_count(
                    4, False, device_index=1
                )(
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    128,
                    n_elements=64,
                    num_chunks=1,
                    grid_x=1,
                ),
            ),
            (
                "hash_assign_uids",
                False,
                lambda: _dcp_kv_dedup_hash_cute._get_compiled_hash_assign_uids(
                    4, False, device_index=1
                )(
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    128,
                    144,
                    160,
                    n_elements=64,
                    num_chunks=1,
                    max_unique=64,
                    slot_offset=0,
                    grid_x=1,
                ),
            ),
            (
                "hash_remap_scratch",
                False,
                lambda: _dcp_kv_dedup_hash_cute._get_compiled_hash_remap_scratch(
                    device_index=1
                )(16, 32, 48, 64, n_elements=64, grid_x=1),
            ),
            (
                "kv_gather",
                True,
                lambda: _dcp_kv_gather_cute._get_compiled_kv_gather(
                    4, 0, 32, device_index=1
                )(
                    16,
                    32,
                    48,
                    None,
                    64,
                    slabs4,
                    slabs4,
                    rows=1,
                    group_records=16,
                    local_page_records=128,
                    page_rows=1,
                    page_width=1,
                    page_row_stride=1,
                    page_stride_bytes=128 * 288,
                    num_pages=1,
                    blocks=4,
                    wait_for_prior_consumer=False,
                ),
            ),
            (
                "kv_gather_dedup",
                True,
                lambda: _dcp_kv_gather_cute._get_compiled_kv_gather_dedup(
                    4, 0, device_index=1
                )(
                    16,
                    32,
                    48,
                    64,
                    None,
                    None,
                    slabs4,
                    slabs4,
                    max_unique=16,
                    dst_slot_offset=0,
                    dst_capacity_records=32,
                    page_stride_bytes=128 * 288,
                    num_pages=1,
                    max_records_per_page=128,
                    blocks=4,
                    wait_for_prior_consumer=False,
                ),
            ),
            (
                "dcp_topk_stage",
                True,
                lambda: _dcp_topk_cute._get_compiled_topk_stage(
                    4, 0, 8, 256, device_index=1
                )(16, 32, None, slabs4, slabs4, 4, 64, 4, False),
            ),
            (
                "dcp_topk_fused_merge",
                True,
                lambda: _dcp_topk_cute._get_compiled_fused_topk_merge(
                    4, 0, 8, 256, True, device_index=1
                )(16, 32, 48, 64, None, slabs4, slabs4, 4, 16, 64, 4, False),
            ),
            (
                "hierarchical",
                True,
                lambda: _hierarchical_cute.get_hierarchical_launcher(16, 0, 1)(
                    slabs16, 16, 32, 256, 512, 768, 1024, 1280, 1536, 4096, 8
                ),
            ),
            (
                "twoshot",
                True,
                lambda: _twoshot_cute.get_twoshot_launcher(
                    "reduce_scatter", 4, 0, False, 0, 256, 128, 1
                )(16, 32, slabs8, slabs8, 48, 0, 128, 0, 128, 256, 4, 128, 4),
            ),
            (
                "vocab_argmax",
                True,
                lambda: _vocab_argmax_cute.get_vocab_argmax_launcher(
                    8, 0, 1, wait_nanosleep_cycles=0
                )(slabs8, 16, 32, 48, 1024, 1024, 1024, 4),
            ),
            (
                "wire_mxfp8_rsag",
                True,
                lambda: _wire_mxfp8_cute.launch_wire_mxfp8_rsag(
                    inp_ptr=16,
                    residual_ptr=32,
                    norm_weight_ptr=48,
                    out_values_ptr=64,
                    out_scale_rows_ptr=80,
                    out_scale_mma_ptr=96,
                    residual_out_ptr=112,
                    staging_ptrs=slabs8,
                    signal_ptrs=slabs8,
                    world_size=4,
                    rank=0,
                    rs_wire="bf16",
                    row_elems=128,
                    eps=1e-6,
                    rs_shard_bytes=256,
                    rs_sf_offset=0,
                    rs_sf_shard_bytes=0,
                    ag_offset=512,
                    ag_shard_bytes=256,
                    ag_sf_offset=768,
                    ag_sf_shard_bytes=64,
                    shard_rows=4,
                    grid_x=4,
                    device=torch.device("cuda", 1),
                ),
            ),
            (
                "kimi_row_route_tp8",
                True,
                lambda: _kimi_route_cute.compile_row_route_tp8(
                    0, True, rows=4, device_index=1
                )(16, 32, 48, 64, 80, 96, 112, slabs8, slabs8, 1),
            ),
            (
                "kimi_row_route",
                True,
                lambda: _kimi_route_cute.compile_row_route(
                    0, True, rows=4, device_index=1
                )(16, 32, 48, 64, 80, 96, 112, slabs16, slabs16, 1),
            ),
            (
                "kimi_single_row_route",
                True,
                lambda: _kimi_route_cute.compile_single_row_route(
                    0, True, device_index=1
                )(16, 32, 48, 64, 80, 96, slabs16, slabs16, 1, 28, 14, 1),
            ),
            (
                "varlen_ring",
                True,
                lambda: _ring_gather_cute.compile_varlen_ring(
                    8, 0, 4096, 1024, device_index=1
                )(16, 32, slabs8, slabs8, 4096),
            ),
            (
                "selected_gather",
                True,
                lambda: _runtime_gather_cute.compile_selected_gather(
                    8, 0, 128, 128, 8, 1, "ring", device_index=1
                )(16, 65536, 32, slabs8, slabs8, 2, 4096, 0, 512),
            ),
            (
                "word_exchange",
                True,
                lambda: _word_exchange.compile_word_exchange(
                    0, 4, 1024, 256, 16, 128, device_index=1
                )(16, 32, slabs4, 4096, 256, 512, 8),
            ),
        ]

        for name, checks_sms, invoke in cases:
            compile_events.clear()
            launch_events.clear()
            require_events.clear()
            active[0] = 0
            invoke()
            assert active[0] == 0, f"{name}: ambient CUDA device was not restored"
            assert compile_events == [(1, 0xBBB1)], (
                f"{name}: expected compile on GPU 1 stream 0xBBB1, got {compile_events}"
            )
            assert launch_events == [(1, 0xBBB1)], (
                f"{name}: expected launch on GPU 1 stream 0xBBB1, got {launch_events}"
            )
            if checks_sms:
                assert len(require_events) == 1, f"{name}: expected 1 SM guard check"
                req_ordinal, req_device, req_stream, _owner = require_events[0]
                assert req_ordinal == 1, f"{name}: SM guard ran on GPU {req_ordinal}"
                assert req_stream == 0xBBB1, (
                    f"{name}: SM guard got stream {req_stream:#x}"
                )
                assert req_device in (1, torch.device("cuda", 1)), (
                    f"{name}: SM guard got device={req_device!r}"
                )
    finally:
        for fn in cached_fns:
            fn.cache_clear()


def test_roce_launchers_scope_compile_and_run_to_target_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.roce import (
        _ring2_cute,
        _ring_scatter_gather_cute,
        _scatter_gather_cute,
        _varlen_cute,
    )

    active, _streams, _stream_queries = _install_two_ordinal_env(monkeypatch)
    compile_events: list[tuple[int, int]] = []
    launch_events: list[tuple[int, int]] = []
    require_events: list[tuple[int, object, int, str]] = []

    stub_compile = _make_stub_compiler(active, compile_events, launch_events)
    stub_require = _make_stub_require_sms(active, require_events)

    modules = (
        _ring2_cute,
        _ring_scatter_gather_cute,
        _scatter_gather_cute,
        _varlen_cute,
    )
    for mod in modules:
        monkeypatch.setattr(mod, "b12x_compile", stub_compile)
        monkeypatch.setattr(mod, "require_min_compute_sms", stub_require)
        mod.get_launcher.cache_clear()

    try:
        cases = [
            (
                "roce_ring2",
                lambda: _ring2_cute.get_launcher("bfloat16", 4, 0, 512, 2, 64, 1, 1)(
                    16,
                    16,
                    32,
                    0,
                    64,
                    1024,
                    64,
                    128,
                    192,
                    256,
                    4096,
                    16,
                    32,
                    48,
                    64,
                    80,
                    96,
                    112,
                    1000,
                    4,
                ),
            ),
            (
                "roce_ring_scatter_gather",
                lambda: _ring_scatter_gather_cute.get_launcher(
                    "ring_rsag", "bfloat16", 4, 0, 512, 64, 1, 8, 1
                )(
                    16,
                    32,
                    64,
                    1024,
                    64,
                    1,
                    64,
                    128,
                    192,
                    4096,
                    256,
                    16,
                    32,
                    48,
                    1000,
                    4,
                ),
            ),
            (
                "roce_scatter_gather",
                lambda: _scatter_gather_cute.get_launcher(
                    "reduce_scatter", "bfloat16", 4, 0, 512, 64, 1, 8, 1
                )(
                    16,
                    32,
                    64,
                    1024,
                    64,
                    1,
                    64,
                    128,
                    192,
                    4096,
                    256,
                    16,
                    32,
                    48,
                    1000,
                    4,
                ),
            ),
            (
                "roce_varlen",
                lambda: _varlen_cute.get_launcher(4, 0, 512, 64, 1, 8, 1)(
                    16,
                    32,
                    48,
                    64,
                    1024,
                    1,
                    16,
                    64,
                    128,
                    4096,
                    256,
                    16,
                    32,
                    48,
                    1000,
                    4,
                ),
            ),
        ]

        for name, invoke in cases:
            compile_events.clear()
            launch_events.clear()
            require_events.clear()
            active[0] = 0
            invoke()
            assert active[0] == 0, f"{name}: ambient CUDA device was not restored"
            assert compile_events == [(1, 0xBBB1)], (
                f"{name}: expected compile on GPU 1 stream 0xBBB1, got {compile_events}"
            )
            assert launch_events == [(1, 0xBBB1)], (
                f"{name}: expected launch on GPU 1 stream 0xBBB1, got {launch_events}"
            )
            assert require_events == [(1, 1, 0xBBB1, require_events[0][3])], (
                f"{name}: expected SM guard on GPU 1 stream 0xBBB1, got {require_events}"
            )
    finally:
        for mod in modules:
            mod.get_launcher.cache_clear()


def test_gather_preparation_states_scope_launches_to_runtime_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import _gather_preparation

    active, _streams, _stream_queries = _install_two_ordinal_env(monkeypatch)
    events: list[tuple[str, int]] = []

    @contextmanager
    def _null_residency():
        yield

    runtime = SimpleNamespace(
        device=torch.device("cuda", 1),
        _device_slot_selection=False,
        _next_slot=0,
        _graph_base_slot=0,
        _staging_ptrs={0: (256, 512), 1: (768, 1024)},
        _signal_ptrs=(128, 256),
        _slot_bytes=4096,
        _exchange_offset=0,
        _exchange_counter_offset=64,
        _check_stream=lambda: events.append(("check_stream", active[0])),
        _concurrent_residency_scope=_null_residency,
    )

    selected_state = _gather_preparation.SelectedGatherState(
        query=SimpleNamespace(call={"shape": (2, 4), "dtype": "torch.bfloat16"}),
        runtime=runtime,
        launcher=lambda *_args: events.append(("selected_launch", active[0])),
        selector=torch.zeros(1, dtype=torch.uint32),
    )
    src = torch.zeros((2, 4), dtype=torch.bfloat16)
    dst = torch.zeros((2, 8), dtype=torch.bfloat16)
    active[0] = 0
    selected_state.run_selected(src, dst)
    assert active[0] == 0
    assert events == [("selected_launch", 1)]

    events.clear()
    varlen_state = _gather_preparation.VarlenGatherState(
        query=SimpleNamespace(call={"capacity": 8}),
        runtime=runtime,
        launcher=lambda *_args: events.append(("varlen_launch", active[0])),
    )
    out = torch.zeros((2, 8), dtype=torch.bfloat16)
    counts = torch.zeros(2, dtype=torch.int64)
    active[0] = 0
    varlen_state.run(out=out, counts=counts)
    assert active[0] == 0
    assert events == [("check_stream", 1), ("varlen_launch", 1)]


def test_measurement_capture_and_timed_call_scope_to_target_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.preparation import PreparedCall, _measurement

    active, streams, stream_queries = _install_two_ordinal_env(monkeypatch)
    events: list[tuple[str, int, object]] = []

    class FakeGraph:
        def __init__(self):
            events.append(("graph_init", active[0], None))

        def replay(self):
            events.append(("graph_replay", active[0], None))

        def reset(self):
            events.append(("graph_reset", active[0], None))

    class FakeStream:
        def __init__(self):
            self.ordinal = active[0]
            events.append(("stream_init", active[0], None))

        def wait_stream(self, other):
            events.append(("wait_stream", active[0], other.cuda_stream))

        def synchronize(self):
            events.append(("stream_sync", active[0], None))

    class FakeEvent:
        def __init__(self, *, enable_timing=False):
            events.append(("event_init", active[0], enable_timing))

        def record(self, stream=None):
            events.append(
                (
                    "event_record",
                    active[0],
                    None if stream is None else stream.cuda_stream,
                )
            )

    @contextmanager
    def fake_stream_ctx(stream):
        events.append(("stream_ctx", active[0], stream.ordinal))
        yield

    @contextmanager
    def fake_graph_ctx(_graph, *, stream):
        events.append(("graph_ctx", active[0], stream.ordinal))
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "graph", fake_graph_ctx)

    call = PreparedCall(
        run=lambda: events.append(("call_run", active[0], None)),
        produce=lambda: events.append(("call_produce", active[0], None)),
    )

    active[0] = 0
    captured = _measurement.capture_benchmark_call(
        call, repetitions=2, device_ordinal=1
    )
    assert active[0] == 0
    assert ("graph_init", 1, None) in events
    assert ("stream_init", 1, None) in events
    assert ("wait_stream", 1, 0xBBB1) in events
    assert ("graph_ctx", 1, 1) in events
    assert stream_queries[-1] == (1, 1)

    events.clear()
    captured.run()
    assert active[0] == 0
    assert events == [("graph_replay", 1, None)]

    events.clear()
    captured.close()
    assert active[0] == 0
    assert events == [("graph_reset", 1, None)]

    # Verify _TimedCall inherits gate.device_ordinal and scopes Event init + replay.
    events.clear()
    stream_queries.clear()
    gate_holds: list[tuple[int, int]] = []

    class FakeGate:
        device_ordinal = 1

        @contextmanager
        def hold(self, stream):
            gate_holds.append((active[0], stream.cuda_stream))
            yield

    timer_call = PreparedCall(
        run=lambda: events.append(("timer_run", active[0], None)),
        produce=lambda: events.append(("timer_produce", active[0], None)),
    )
    active[0] = 0
    timer = _measurement._TimedCall(timer_call, None, 1, FakeGate())
    assert active[0] == 0
    assert timer.device_ordinal == 1
    assert ("event_init", 1, True) in events
    assert ("event_record", 1, None) in events

    events.clear()
    timer.replay(align=True)
    assert active[0] == 0
    assert stream_queries == [(1, 1)]
    assert gate_holds == [(1, 0xBBB1)]
    assert ("timer_run", 1, None) in events
    assert ("event_record", 1, 0xBBB1) in events

    with pytest.raises(ValueError, match="device_ordinal"):
        _measurement.capture_benchmark_call(call, device_ordinal=-1)
    with pytest.raises(ValueError, match="device_ordinal"):
        _measurement.capture_benchmark_call(call, device_ordinal=True)
    with pytest.raises(ValueError, match="device_ordinal"):
        _measurement._TimedCall(timer_call, None, 1, None, device_ordinal=-1)
