"""Lifecycle, stream-scoping, and fail-closed drain tests for GdsRows."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from b12x.sequence._shared import _gds, disk_table


class _FakeEvent:
    def __init__(
        self,
        log: list[object],
        *,
        fail_sync_once: bool = False,
        fail_record: bool = False,
    ):
        self._log = log
        self._fail_sync_once = fail_sync_once
        self._fail_record = fail_record
        self.sync_calls = 0
        self.record_calls = 0

    def synchronize(self) -> None:
        self.sync_calls += 1
        self._log.append(("event.synchronize", self.sync_calls))
        if self._fail_sync_once and self.sync_calls == 1:
            raise RuntimeError("injected event synchronize failure")

    def record(self, stream) -> None:
        self.record_calls += 1
        self._log.append(("event.record", stream.cuda_stream))
        if self._fail_record:
            raise RuntimeError("injected event record failure")


class _FakeStream:
    def __init__(
        self,
        handle: int,
        log: list[object],
        *,
        fail_sync: bool = False,
        sync_exc: BaseException | None = None,
    ):
        self.cuda_stream = handle
        self._log = log
        self._fail_sync = fail_sync
        self._sync_exc = sync_exc

    def synchronize(self) -> None:
        self._log.append(("stream.synchronize", self.cuda_stream))
        if self._sync_exc is not None:
            raise self._sync_exc
        if self._fail_sync:
            raise RuntimeError("injected stream synchronize failure")


def _install_gds_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_on_execute: bool = False,
    fail_on_configure: bool = False,
    fail_event_sync_once: bool = False,
    fail_event_record: bool = False,
    fail_device_exit_on_close: bool = False,
):
    from b12x.loader import _gds_native

    log: list[object] = []
    active_device = [torch.device("cuda", 0)]
    active_stream = [0]
    created_events: list[_FakeEvent] = []
    close_calls: list[object] = []
    device_exit_armed = [False]

    @contextmanager
    def fake_device(dev):
        prev = active_device[0]
        active_device[0] = dev
        log.append(("device.enter", dev))
        try:
            yield
        finally:
            active_device[0] = prev
            log.append(("device.exit", dev))
            if fail_device_exit_on_close and device_exit_armed[0]:
                device_exit_armed[0] = False
                raise RuntimeError("injected device restore failure")

    @contextmanager
    def fake_stream(stream):
        prev = active_stream[0]
        active_stream[0] = stream.cuda_stream
        log.append(("stream.enter", stream.cuda_stream))
        try:
            yield
        finally:
            active_stream[0] = prev
            log.append(("stream.exit", stream.cuda_stream))

    def fake_event():
        log.append(("Event", active_device[0]))
        ev = _FakeEvent(
            log, fail_sync_once=fail_event_sync_once, fail_record=fail_event_record
        )
        created_events.append(ev)
        return ev

    class _TrackedTensor:
        def __init__(self, name: str):
            self.name = name

        def data_ptr(self) -> int:
            return 4096 if self.name == "weight" else 8192

        def __getitem__(self, item):
            return self

        def zero_(self):
            log.append((f"{self.name}.zero_", active_device[0], active_stream[0]))
            return self

    def fake_empty(shape, *, dtype=None, device=None):
        name = "weight" if shape[1] == 32 else "scale"
        log.append((f"empty.{name}", device))
        return _TrackedTensor(name)

    reader_token = object()

    class _FakeNative:
        def create(self, *args):
            log.append(("native.create", active_device[0], args[-1]))
            return reader_token

        def info(self, reader):
            assert reader is reader_token
            return (16384, 32768, 1024, 16, 2)

        def configure_gather(self, reader, *args):
            assert reader is reader_token
            log.append(("native.configure_gather", active_device[0]))
            if fail_on_configure:
                raise RuntimeError("injected configure_gather failure")

        def begin(self, reader, ids_buffer, count, raw_stream):
            assert reader is reader_token
            log.append(("native.begin", active_device[0], raw_stream, count))

        def execute(self, reader, raw_stream):
            assert reader is reader_token
            log.append(("native.execute", active_device[0], raw_stream))
            if fail_on_execute:
                raise RuntimeError("injected execute failure")

        def close(self, reader):
            close_calls.append(reader)
            log.append(("native.close", active_device[0]))

    fake_program = SimpleNamespace(
        _init_handles=lambda: None,
        function=12345,
        metadata=SimpleNamespace(
            global_scratch_size=0,
            profile_scratch_size=0,
            num_ctas=1,
            launch_cooperative_grid=False,
            launch_pdl=False,
            num_warps=4,
            warp_size=32,
            shared=0,
        ),
    )

    monkeypatch.setattr(_gds_native, "load", lambda: _FakeNative())
    monkeypatch.setattr(_gds, "compile_gather", lambda ordinal: fake_program)
    monkeypatch.setattr(
        disk_table,
        "_tensor_from_pointer",
        lambda ptr, **kw: SimpleNamespace(ptr=ptr, **kw),
    )
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "stream", fake_stream)
    monkeypatch.setattr(torch.cuda, "Event", fake_event)
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda dev=None: log.append(("cuda.synchronize", dev)),
    )
    monkeypatch.setattr(torch, "empty", fake_empty)

    cache = SimpleNamespace(
        device=torch.device("cuda", 1),
        shard_rows=16,
        table_rows=32,
        shard_start=0,
        shard_end=32,
        weight_row_bytes=32,
        scale_row_bytes=8,
        max_lookups=4,
    )
    return cache, log, created_events, close_calls, device_exit_armed


def test_gds_rows_read_scopes_device_and_runs_zero_on_explicit_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache, log, created_events, close_calls, _ = _install_gds_stubs(monkeypatch)
    gds = _gds.GdsRows(cache, queue_depth=2)
    try:
        # Event must be created inside torch.cuda.device(cache.device).
        assert ("Event", torch.device("cuda", 1)) in log

        log.clear()
        stream = _FakeStream(0xCAFE, log)
        gds.read(memoryview(bytearray(32)), 4, stream)

        assert log == [
            ("device.enter", torch.device("cuda", 1)),
            ("native.begin", torch.device("cuda", 1), 0xCAFE, 4),
            ("stream.enter", 0xCAFE),
            ("weight.zero_", torch.device("cuda", 1), 0xCAFE),
            ("scale.zero_", torch.device("cuda", 1), 0xCAFE),
            ("stream.exit", 0xCAFE),
            ("native.execute", torch.device("cuda", 1), 0xCAFE),
            ("event.record", 0xCAFE),
            ("device.exit", torch.device("cuda", 1)),
        ]
        assert gds.used is True
        assert created_events[0].record_calls == 1
    finally:
        gds.close()
    assert len(close_calls) == 1
    assert gds.closed is True
    assert gds._teardown_complete is True
    assert gds.reader is None


def test_gds_rows_init_rolls_back_under_target_device_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache, log, _, close_calls, _ = _install_gds_stubs(
        monkeypatch, fail_on_configure=True
    )
    with pytest.raises(RuntimeError, match="injected configure_gather failure"):
        _gds.GdsRows(cache, queue_depth=2)
    assert len(close_calls) == 1
    assert ("native.close", torch.device("cuda", 1)) in log


def test_gds_rows_read_rejects_closed_and_failed_reader_without_uaf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache, log, _, close_calls, _ = _install_gds_stubs(
        monkeypatch, fail_on_execute=True, fail_event_sync_once=True
    )
    gds = _gds.GdsRows(cache, queue_depth=2)
    stream = _FakeStream(0xBEEF, log)

    with pytest.raises(RuntimeError, match="injected execute failure") as exc_info:
        gds.read(memoryview(bytearray(32)), 2, stream)

    # Secondary close() drain failure is preserved via add_note, not swallowed.
    notes = getattr(exc_info.value, "__notes__", ())
    assert any("injected event synchronize failure" in note for note in notes)
    # Operational close is active immediately, while undrained reader stays retained.
    assert gds.closed is True
    assert gds._teardown_complete is False
    assert gds.reader is not None
    assert len(close_calls) == 0

    log.clear()
    with pytest.raises(RuntimeError, match="GDS row reader is closed"):
        gds.read(memoryview(bytearray(32)), 2, stream)
    assert log == []

    # Retry close succeeds once event drain succeeds, closing native reader once.
    gds.close()
    assert len(close_calls) == 1
    assert gds.reader is None
    assert gds._teardown_complete is True
    # Repeated close is a no-op.
    gds.close()
    assert len(close_calls) == 1


def test_gds_rows_record_and_stream_sync_failure_forces_device_drain_on_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache, log, _, close_calls, _ = _install_gds_stubs(
        monkeypatch, fail_on_execute=True, fail_event_record=True
    )
    gds = _gds.GdsRows(cache, queue_depth=2)
    stream = _FakeStream(0xDEAD, log, fail_sync=True)

    with pytest.raises(RuntimeError, match="injected execute failure") as exc_info:
        gds.read(memoryview(bytearray(32)), 2, stream)

    notes = getattr(exc_info.value, "__notes__", ())
    assert any("failed to record drain event" in note for note in notes)
    assert any("stream drain failed" in note for note in notes)
    assert gds.closed is True
    assert gds._drain_device is True
    assert gds._teardown_complete is False
    assert len(close_calls) == 0

    # Retry close must synchronize the full device before freeing native reader.
    log.clear()
    gds.close()
    assert ("cuda.synchronize", torch.device("cuda", 1)) in log
    assert len(close_calls) == 1
    assert gds._drain_device is False
    assert gds._teardown_complete is True


def test_gds_rows_base_exception_during_stream_drain_forces_device_drain_on_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache, log, _, close_calls, _ = _install_gds_stubs(
        monkeypatch, fail_on_execute=True, fail_event_record=True
    )
    gds = _gds.GdsRows(cache, queue_depth=2)
    stream = _FakeStream(
        0xDEAD, log, sync_exc=KeyboardInterrupt("interrupted during stream drain")
    )

    with pytest.raises(KeyboardInterrupt, match="interrupted during stream drain"):
        gds.read(memoryview(bytearray(32)), 2, stream)

    # Interrupting stream.synchronize() must leave _drain_device=True and used=False
    # so a subsequent close() drains the full device before freeing native resources.
    assert gds.closed is True
    assert gds.used is False
    assert gds._drain_device is True
    assert gds._teardown_complete is False
    assert len(close_calls) == 0

    log.clear()
    gds.close()
    assert ("cuda.synchronize", torch.device("cuda", 1)) in log
    assert len(close_calls) == 1
    assert gds._drain_device is False
    assert gds._teardown_complete is True


def test_gds_rows_close_does_not_double_close_if_device_restore_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache, _, _, close_calls, device_exit_armed = _install_gds_stubs(
        monkeypatch, fail_device_exit_on_close=True
    )
    gds = _gds.GdsRows(cache, queue_depth=2)
    device_exit_armed[0] = True
    with pytest.raises(RuntimeError, match="injected device restore failure"):
        gds.close()
    assert len(close_calls) == 1
    assert gds.reader is None
    assert gds._teardown_complete is True
    # Subsequent close does not double-close the already-freed native reader.
    gds.close()
    assert len(close_calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gds_rows_read_cuda_zero_executes_on_target_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real CUDA weight/scale zero_() runs on the explicit stream before execute."""
    from b12x.loader import _gds_native

    device = torch.device("cuda", torch.cuda.current_device())
    observed: dict[str, object] = {}
    reader_token = object()
    side_stream = torch.cuda.Stream(device=device)

    class _FakeCudaNative:
        def create(self, *args):
            return reader_token

        def info(self, reader):
            return (0, 0, 0, 0, 1)

        def configure_gather(self, reader, *args):
            pass

        def begin(self, reader, ids_buffer, count, raw_stream):
            observed["begin_stream"] = raw_stream

        def execute(self, reader, raw_stream):
            observed["execute_stream"] = raw_stream
            # Write a non-zero sentinel ONLY to row 0 on side_stream AFTER zero_();
            # row 1 must become 0 from zero_() on side_stream, and row 0 must survive
            # without being clobbered by a delayed default-stream zero_().
            with torch.cuda.stream(side_stream):
                gds.weight[0].fill_(77)
                gds.scale[0].fill_(55)

        def close(self, reader):
            observed["closed"] = True

    fake_program = SimpleNamespace(
        _init_handles=lambda: None,
        function=1,
        metadata=SimpleNamespace(
            global_scratch_size=0,
            profile_scratch_size=0,
            num_ctas=1,
            launch_cooperative_grid=False,
            launch_pdl=False,
            num_warps=4,
            warp_size=32,
            shared=0,
        ),
    )

    monkeypatch.setattr(_gds_native, "load", lambda: _FakeCudaNative())
    monkeypatch.setattr(_gds, "compile_gather", lambda ordinal: fake_program)
    monkeypatch.setattr(
        disk_table,
        "_tensor_from_pointer",
        lambda ptr, **kw: torch.empty(0, dtype=kw["dtype"], device=device),
    )

    cache = SimpleNamespace(
        device=device,
        shard_rows=16,
        table_rows=16,
        shard_start=0,
        shard_end=16,
        weight_row_bytes=32,
        scale_row_bytes=8,
        max_lookups=4,
    )
    gds = _gds.GdsRows(cache, queue_depth=1)
    try:
        gds.weight.fill_(99)
        gds.scale.fill_(88)
        torch.cuda.synchronize(device)

        zero_streams: list[int] = []
        orig_zero_ = torch.Tensor.zero_
        tracked_storages = {
            gds.weight.untyped_storage().data_ptr(),
            gds.scale.untyped_storage().data_ptr(),
        }

        def _tracked_zero_(self: torch.Tensor):
            if self.is_cuda and self.untyped_storage().data_ptr() in tracked_storages:
                zero_streams.append(torch.cuda.current_stream(device).cuda_stream)
            return orig_zero_(self)

        monkeypatch.setattr(torch.Tensor, "zero_", _tracked_zero_)

        # Hold the default stream busy while side_stream runs read(); zero_() must
        # execute on side_stream (not wait behind the default stream or clobber row 0).
        torch.cuda._sleep(50_000_000)
        gds.read(memoryview(bytearray(16)), 2, side_stream)
        side_stream.synchronize()

        assert observed["begin_stream"] == side_stream.cuda_stream
        assert observed["execute_stream"] == side_stream.cuda_stream
        assert zero_streams == [side_stream.cuda_stream, side_stream.cuda_stream]
        assert torch.all(gds.weight[0] == 77)
        assert torch.all(gds.weight[1] == 0)
        assert torch.all(gds.weight[2:] == 99)
        assert torch.all(gds.scale[0] == 55)
        assert torch.all(gds.scale[1] == 0)
        assert torch.all(gds.scale[2:] == 88)

        # Drain the delayed default stream and confirm row 0 was not clobbered.
        torch.cuda.synchronize(device)
        assert torch.all(gds.weight[0] == 77)
        assert torch.all(gds.scale[0] == 55)
    finally:
        gds.close()
    assert observed.get("closed") is True
