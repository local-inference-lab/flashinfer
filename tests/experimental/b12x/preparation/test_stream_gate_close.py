"""Lifecycle, stream-sync error handling, and CUDA device-scoping tests for _StreamGate."""

from __future__ import annotations

import ctypes
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import _measurement
from b12x.testing.reference.helpers import require_b12x


class _FakeDriver:
    class CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_INVALID_VALUE = 1

    class CUstreamWaitValue_flags:
        CU_STREAM_WAIT_VALUE_GEQ = 1

    CU_MEMHOSTALLOC_DEVICEMAP = 2

    def __init__(
        self,
        active_device: list[int],
        *,
        fail_get_dev_ptr: bool = False,
        fail_free: bool = False,
    ) -> None:
        self._active_device = active_device
        self._fail_get_dev_ptr = fail_get_dev_ptr
        self._fail_free = fail_free
        self._buffers: list[ctypes.c_uint32] = []
        self.events: list[tuple[str, object, int]] = []

    def cuMemHostAlloc(self, size: int, flags: int):
        assert size == 4 and flags == self.CU_MEMHOSTALLOC_DEVICEMAP
        buf = ctypes.c_uint32(0)
        self._buffers.append(buf)
        ptr = ctypes.addressof(buf)
        self.events.append(("alloc", ptr, self._active_device[0]))
        return (self.CUresult.CUDA_SUCCESS, ptr)

    def cuMemHostGetDevicePointer(self, ptr: int, flags: int):
        del flags
        self.events.append(("get_dev_ptr", ptr, self._active_device[0]))
        if self._fail_get_dev_ptr:
            return (self.CUresult.CUDA_ERROR_INVALID_VALUE, 0)
        return (self.CUresult.CUDA_SUCCESS, ptr + 0x1000)

    def cuStreamWaitValue32(self, stream_handle, dev_ptr, value, flags):
        del dev_ptr, flags
        self.events.append(("wait", (stream_handle, value), self._active_device[0]))
        return (self.CUresult.CUDA_SUCCESS,)

    def cuMemFreeHost(self, ptr: int):
        self.events.append(("free", ptr, self._active_device[0]))
        if self._fail_free:
            return (self.CUresult.CUDA_ERROR_INVALID_VALUE,)
        return (self.CUresult.CUDA_SUCCESS,)


def _patch_cuda_and_driver(
    monkeypatch: pytest.MonkeyPatch,
    active_device: list[int],
    driver: _FakeDriver,
) -> None:
    fake_bindings = SimpleNamespace(driver=driver)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", driver)
    monkeypatch.delenv("CUDA_LAUNCH_BLOCKING", raising=False)

    @contextmanager
    def _fake_device(ordinal: int):
        prev = active_device[0]
        active_device[0] = ordinal
        try:
            yield
        finally:
            active_device[0] = prev

    monkeypatch.setattr(torch.cuda, "device", _fake_device)


class _FakeStream:
    def __init__(self, handle: int, *, on_sync=None) -> None:
        self.cuda_stream = handle
        self._on_sync = on_sync
        self.sync_calls = 0

    def synchronize(self) -> None:
        self.sync_calls += 1
        if self._on_sync is not None:
            self._on_sync(self.sync_calls)


def test_stream_gate_close_syncs_all_streams_retains_pointer_on_error_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed stream sync must still drain other streams, retain pointer, and allow retry."""
    active_device = [0]
    driver = _FakeDriver(active_device)
    _patch_cuda_and_driver(monkeypatch, active_device, driver)

    gate = _measurement._StreamGate(device_ordinal=1)
    assert active_device[0] == 0
    assert gate.device_ordinal == 1

    flag_at_sync: list[int] = []
    fail_first = [True]

    def _s1_sync(_count: int) -> None:
        flag_at_sync.append(gate.flag.value)
        if fail_first[0]:
            raise RuntimeError("s1 sync failed")

    def _s2_sync(_count: int) -> None:
        flag_at_sync.append(gate.flag.value)

    s1 = _FakeStream(101, on_sync=_s1_sync)
    s2 = _FakeStream(202, on_sync=_s2_sync)

    with gate.hold(s1):
        pass
    with gate.hold(s2):
        pass
    # Simulate an un-released wait so close() must publish gate.sequence first.
    gate.flag.value = 0

    with pytest.raises(RuntimeError, match="s1 sync failed"):
        gate.close()

    # Flag was published before any synchronize(), and both streams were attempted.
    assert flag_at_sync == [gate.sequence, gate.sequence]
    assert s1.sync_calls == 1
    assert s2.sync_calls == 1
    # s2 drained and was removed; s1 stayed pending and host memory was NOT freed.
    assert list(gate.streams.keys()) == [101]
    assert gate.pointer is not None
    assert not any(ev[0] == "free" for ev in driver.events)
    assert active_device[0] == 0

    # Once s1 recovers, retry close() only syncs s1 and frees on owning device 1.
    fail_first[0] = False
    gate.close()
    assert s1.sync_calls == 2
    assert s2.sync_calls == 1
    assert gate.pointer is None
    assert gate.streams == {}
    free_events = [ev for ev in driver.events if ev[0] == "free"]
    assert len(free_events) == 1
    assert free_events[0][2] == 1
    assert active_device[0] == 0

    # Repeated close() is an idempotent no-op (no double-free), and hold() rejects closed gate.
    gate.close()
    assert len([ev for ev in driver.events if ev[0] == "free"]) == 1
    with pytest.raises(RuntimeError, match="already closed"):
        with gate.hold(s1):
            pass


def test_stream_gate_close_preserves_primary_error_and_attaches_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When multiple streams fail to sync, the first error is raised with secondary notes."""
    active_device = [0]
    driver = _FakeDriver(active_device)
    _patch_cuda_and_driver(monkeypatch, active_device, driver)

    gate = _measurement._StreamGate(device_ordinal=2)
    s1 = _FakeStream(
        11, on_sync=lambda _c: (_ for _ in ()).throw(RuntimeError("first sync boom"))
    )
    s2 = _FakeStream(
        22, on_sync=lambda _c: (_ for _ in ()).throw(RuntimeError("second sync boom"))
    )
    with gate.hold(s1):
        pass
    with gate.hold(s2):
        pass

    with pytest.raises(RuntimeError, match="first sync boom") as exc_info:
        gate.close()

    assert s1.sync_calls == 1
    assert s2.sync_calls == 1
    assert any("second sync boom" in note for note in exc_info.value.__notes__)
    assert set(gate.streams.keys()) == {11, 22}
    assert gate.pointer is not None
    assert not any(ev[0] == "free" for ev in driver.events)


def test_stream_gate_binds_and_restores_device_on_init_rollback_and_free_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both __init__ rollback and close() bind the owning device and restore the caller device."""
    active_device = [0]
    driver = _FakeDriver(active_device, fail_get_dev_ptr=True)
    _patch_cuda_and_driver(monkeypatch, active_device, driver)

    with pytest.raises(RuntimeError, match="CUDA autotuning stream gate failed"):
        _measurement._StreamGate(device_ordinal=3)
    assert [ev[0] for ev in driver.events] == ["alloc", "get_dev_ptr", "free"]
    assert all(ev[2] == 3 for ev in driver.events)
    assert active_device[0] == 0

    driver_free_fail = _FakeDriver(active_device, fail_free=True)
    _patch_cuda_and_driver(monkeypatch, active_device, driver_free_fail)
    gate = _measurement._StreamGate(device_ordinal=2)
    assert active_device[0] == 0
    with pytest.raises(RuntimeError, match="CUDA autotuning stream gate failed"):
        gate.close()
    assert driver_free_fail.events[-1][0] == "free"
    assert driver_free_fail.events[-1][2] == 2
    assert active_device[0] == 0
    # Failed cuMemFreeHost did not free the allocation; pointer remains tracked.
    assert gate.pointer is not None

    with pytest.raises(ValueError, match="device_ordinal"):
        _measurement._StreamGate(device_ordinal=-1)
    with pytest.raises(ValueError, match="device_ordinal"):
        _measurement._StreamGate(device_ordinal=True)


def test_prepared_race_close_retries_unsynchronized_gate_without_reclosing_timers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PreparedRace.close() stays retryable until all gates drain, closing timers once."""
    active_device = [0]
    driver = _FakeDriver(active_device)
    _patch_cuda_and_driver(monkeypatch, active_device, driver)

    gate = _measurement._StreamGate(device_ordinal=1)
    should_fail = [True]
    stream = _FakeStream(
        77,
        on_sync=lambda _c: (
            (_ for _ in ()).throw(RuntimeError("transient sync error"))
            if should_fail[0]
            else None
        ),
    )
    with gate.hold(stream):
        pass

    timer_closes = 0

    class _CountingTimer:
        def close(self) -> None:
            nonlocal timer_closes
            timer_closes += 1

    race = _measurement.PreparedRace((_CountingTimer(),), None, 1, gate=gate)
    with pytest.raises(RuntimeError, match="transient sync error"):
        race.close()
    assert timer_closes == 1
    assert race._closed is False
    assert gate.pointer is not None

    should_fail[0] = False
    race.close()
    assert timer_closes == 1
    assert race._closed is True
    assert gate.pointer is None
    assert [ev[2] for ev in driver.events if ev[0] == "free"] == [1]

    race.close()
    assert timer_closes == 1
    assert len([ev for ev in driver.events if ev[0] == "free"]) == 1


def test_measure_race_steps_passes_device_ordinal_to_collective_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """measure_race_steps allocates collective_gate on device_ordinal, not ambient device."""
    seen_ordinals: list[int | None] = []

    class _RecordingGate:
        def __init__(self, *, device_ordinal=None) -> None:
            seen_ordinals.append(device_ordinal)
            self.pointer = None

        @contextmanager
        def hold(self, _stream):
            yield

        def close(self) -> None:
            pass

    class _FakeTimer:
        events = ((object(), object()),)
        repetitions = 1

        def prepare_sample(self, _idx) -> None:
            pass

        def enqueue_sample(self, _idx, _stream) -> None:
            pass

        def samples(self):
            return (10.0,)

        def close(self) -> None:
            pass

    monkeypatch.setattr(_measurement, "_StreamGate", _RecordingGate)
    monkeypatch.setattr(_measurement, "no_compilation", contextmanager(lambda: (yield)))
    monkeypatch.setattr(torch.cuda, "device", contextmanager(lambda _d: (yield)))
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _d=None: SimpleNamespace(synchronize=lambda: None),
    )

    def _launch_exchange(_indices, _turn, _rep, _sample):
        if False:
            yield

    race = _measurement.PreparedRace((_FakeTimer(),), None, 1)
    steps = _measurement.measure_race_steps(
        race,
        device_ordinal=3,
        rounds=1,
        eliminate=False,
        launch_exchange=_launch_exchange,
    )
    while True:
        try:
            next(steps)
        except StopIteration:
            break
    assert seen_ordinals == [3]
    race.close()


@torch.inference_mode()
def test_stream_gate_device_scoped_close_cuda() -> None:
    """Real CUDA _StreamGate captures owning ordinal, synchronizes, and closes idempotently."""
    device = require_b12x()
    ordinal = int(device.index or 0)
    buf = torch.zeros(1, device=device)
    # Prime PyTorch's add_ kernel module before holding the stream so lazy
    # cuModuleLoadData cannot deadlock against cuStreamWaitValue32.
    buf.add_(1)
    buf.zero_()
    torch.cuda.synchronize(device)

    gate = _measurement._StreamGate(device_ordinal=ordinal)
    assert gate.device_ordinal == ordinal
    assert gate.pointer is not None
    try:
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream), gate.hold(stream):
            buf.add_(1)
        gate.close()
        assert gate.pointer is None
        assert gate.streams == {}
        assert int(buf.item()) == 1
        # Repeated close is a safe no-op.
        gate.close()
    finally:
        gate.close()
