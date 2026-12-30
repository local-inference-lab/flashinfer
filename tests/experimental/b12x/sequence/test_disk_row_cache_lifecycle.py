"""CPU lifecycle, partial-init rollback, and error-isolation tests for DiskRowCache and DiskTable."""

from __future__ import annotations

import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x.sequence._shared import disk_table
from b12x.sequence._shared.disk_table import DiskRowCache
from b12x.sequence.engram import _disk as engram_disk
from b12x.sequence.engram import _impl as engram_impl
from b12x.sequence.engram._disk import DiskTable


class _FakeAllocation:
    def __init__(
        self,
        shape,
        dtype,
        device,
        *,
        name: str,
        events: list[str],
        fail_on: set[str] | None = None,
    ):
        del device
        self.name = name
        self._events = events
        self._fail_on = fail_on or set()
        self.host_view = torch.zeros(shape, dtype=dtype)
        self.device_view = self.host_view
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        self._events.append(f"close:{self.name}:{self.close_calls}")
        if f"{self.name}:{self.close_calls}" in self._fail_on:
            raise RuntimeError(f"{self.name} close failure #{self.close_calls}")


def _patch_io_uring_init(monkeypatch, *, alloc_factory, event_factory):
    from b12x.loader import _native

    entered_devices: list[object] = []

    def record_device(dev):
        entered_devices.append(dev)
        return nullcontext()

    fake_native = SimpleNamespace(
        ple_reader=lambda *args: SimpleNamespace(args=args),
        ple_reader_stats=lambda _reader: {
            "staging_bytes": 0,
            "metadata_bytes": 0,
        },
    )
    monkeypatch.setattr(_native, "load", lambda: fake_native)
    monkeypatch.setattr(disk_table, "MappedHostAllocation", alloc_factory)
    monkeypatch.setattr(torch.cuda, "Event", event_factory)
    monkeypatch.setattr(torch.cuda, "device", record_device)
    orig_empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.delenv("B12X_DISK_BACKEND", raising=False)
    return entered_devices


def _new_cache(**overrides) -> DiskRowCache:
    params = dict(
        device=torch.device("cuda", 0),
        max_lookups=4,
        table_rows=16,
        shard_start=0,
        shard_end=16,
        shard_rows=16,
        weight_row_bytes=32,
        scale_row_bytes=8,
        queue_depth=2,
    )
    params.update(overrides)
    return DiskRowCache(**params)


def test_disk_row_cache_init_rolls_back_weight_allocation_when_scale_alloc_fails(
    monkeypatch,
) -> None:
    events: list[str] = []
    created: list[_FakeAllocation] = []

    def alloc_factory(shape, dtype, device):
        if not created:
            alloc = _FakeAllocation(shape, dtype, device, name="weight", events=events)
            created.append(alloc)
            return alloc
        raise RuntimeError("injected scale MappedHostAllocation failure")

    _patch_io_uring_init(
        monkeypatch,
        alloc_factory=alloc_factory,
        event_factory=lambda: SimpleNamespace(synchronize=lambda: None),
    )

    with pytest.raises(
        RuntimeError, match="injected scale MappedHostAllocation failure"
    ):
        _new_cache()

    assert len(created) == 1
    assert created[0].close_calls == 1
    assert events == ["close:weight:1"]


def test_disk_row_cache_init_rolls_back_all_allocations_when_event_creation_fails(
    monkeypatch,
) -> None:
    events: list[str] = []
    created: list[_FakeAllocation] = []

    def alloc_factory(shape, dtype, device):
        name = "weight" if not created else "scale"
        alloc = _FakeAllocation(shape, dtype, device, name=name, events=events)
        created.append(alloc)
        return alloc

    event_calls = 0

    def failing_event():
        nonlocal event_calls
        event_calls += 1
        if event_calls == 2:
            raise RuntimeError("injected second cuda Event failure")
        return SimpleNamespace(synchronize=lambda: None)

    _patch_io_uring_init(
        monkeypatch,
        alloc_factory=alloc_factory,
        event_factory=failing_event,
    )

    with pytest.raises(RuntimeError, match="injected second cuda Event failure"):
        _new_cache()

    assert [a.close_calls for a in created] == [1, 1]
    assert events == ["close:scale:1", "close:weight:1"]


def test_disk_row_cache_init_rolls_back_gds_when_event_creation_fails(
    monkeypatch,
) -> None:
    from b12x.sequence._shared import _gds

    events: list[str] = []

    class _FakeGdsRows:
        def __init__(self, cache, queue_depth):
            del cache, queue_depth
            self.weight = torch.zeros((4, 32), dtype=torch.uint8)
            self.scale = torch.zeros((4, 8), dtype=torch.uint8)

        def close(self) -> None:
            events.append("close:gds")

    monkeypatch.setenv("B12X_DISK_BACKEND", "gds")
    monkeypatch.setattr(_gds, "GdsRows", _FakeGdsRows)
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: (_ for _ in ()).throw(RuntimeError("event boom"))
    )
    orig_empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)

    with pytest.raises(RuntimeError, match="event boom"):
        _new_cache()

    assert events == ["close:gds"]


def test_disk_row_cache_close_preserves_fail_closed_gpu_drain_before_freeing(
    monkeypatch,
) -> None:
    events: list[str] = []
    allocs: list[_FakeAllocation] = []

    def alloc_factory(shape, dtype, device):
        name = "weight" if not allocs else "scale"
        alloc = _FakeAllocation(shape, dtype, device, name=name, events=events)
        allocs.append(alloc)
        return alloc

    sync_calls = 0

    class _FakeEvent:
        def synchronize(self) -> None:
            nonlocal sync_calls
            sync_calls += 1
            events.append(f"sync:{sync_calls}")
            if sync_calls == 1:
                raise RuntimeError("gpu drain failed")

    entered_devices = _patch_io_uring_init(
        monkeypatch,
        alloc_factory=alloc_factory,
        event_factory=_FakeEvent,
    )
    cache = _new_cache()
    cache._cache_used = True

    with pytest.raises(RuntimeError, match="gpu drain failed"):
        cache.close()

    assert entered_devices == [torch.device("cuda", 0)]

    # Host allocations must NOT be freed while GPU drain failed, yet the cache is
    # operationally closed to new work while remaining retryable for teardown.
    assert [a.close_calls for a in allocs] == [0, 0]
    assert cache._closed is True
    assert cache._teardown_complete is False
    assert cache._cache_used is True
    with pytest.raises(RuntimeError, match="closed"):
        cache.stats()
    with pytest.raises(RuntimeError, match="closed"):
        with cache.transaction():
            pass

    # Retry succeeds once GPU drain succeeds, and frees both allocations once.
    cache.close()
    assert [a.close_calls for a in allocs] == [1, 1]
    assert cache._closed is True
    assert cache._teardown_complete is True
    assert cache._cache_used is False
    assert events == ["sync:1", "sync:2", "close:scale:1", "close:weight:1"]

    # Repeated close is a no-op.
    cache.close()
    assert [a.close_calls for a in allocs] == [1, 1]


def test_disk_row_cache_close_isolates_errors_and_retries_without_double_close(
    monkeypatch,
) -> None:
    events: list[str] = []
    allocs: list[_FakeAllocation] = []

    def alloc_factory(shape, dtype, device):
        name = "weight" if not allocs else "scale"
        alloc = _FakeAllocation(
            shape,
            dtype,
            device,
            name=name,
            events=events,
            fail_on={"scale:1", "weight:1"},
        )
        allocs.append(alloc)
        return alloc

    _patch_io_uring_init(
        monkeypatch,
        alloc_factory=alloc_factory,
        event_factory=lambda: SimpleNamespace(synchronize=lambda: None),
    )
    cache = _new_cache()

    with pytest.raises(RuntimeError, match="scale close failure #1") as exc_info:
        cache.close()

    # Both closers ran; secondary failure attached via __notes__.
    # Operational state is immediately closed while teardown stays retryable.
    assert [a.close_calls for a in allocs] == [1, 1]
    assert any(
        "weight close failure #1" in note
        for note in getattr(exc_info.value, "__notes__", ())
    )
    assert cache._closed is True
    assert cache._teardown_complete is False
    assert cache._reader is None and cache._native is None
    with pytest.raises(RuntimeError, match="closed"):
        cache.require_complete()
    with pytest.raises(RuntimeError, match="closed"):
        cache.stats()
    with pytest.raises(RuntimeError, match="closed"):
        with cache.transaction():
            pass

    # Retry closes both cleanly without error, then marks teardown complete.
    cache.close()
    assert [a.close_calls for a in allocs] == [2, 2]
    assert cache._closed is True
    assert cache._teardown_complete is True

    # Single-failure case: healthy allocation and its views are cleared so operational
    # methods reject calls immediately and retry does not double-close it.
    events.clear()
    allocs.clear()

    def alloc_factory_single(shape, dtype, device):
        name = "weight" if not allocs else "scale"
        alloc = _FakeAllocation(
            shape,
            dtype,
            device,
            name=name,
            events=events,
            fail_on={"scale:1"},
        )
        allocs.append(alloc)
        return alloc

    monkeypatch.setattr(disk_table, "MappedHostAllocation", alloc_factory_single)
    cache2 = _new_cache()
    with pytest.raises(RuntimeError, match="scale close failure #1"):
        cache2.close()
    # weight succeeded and must not be double-closed on retry; operational calls reject.
    assert events == ["close:scale:1", "close:weight:1"]
    assert cache2._closed is True
    assert cache2._teardown_complete is False
    assert cache2._weight_allocation is None
    assert cache2.weight is None
    assert cache2._scale_allocation is not None
    with pytest.raises(RuntimeError, match="closed"):
        cache2.add_shard(0, "/tmp/unused", 0)
    with pytest.raises(RuntimeError, match="closed"):
        with cache2.transaction():
            pass
    cache2.close()
    assert events == ["close:scale:1", "close:weight:1", "close:scale:2"]
    assert cache2._teardown_complete is True
    assert cache2.scale is None


def _fake_engram_state(*, resident_scales: bool = True):
    state = object.__new__(engram_impl._State)
    for name, value in dict(
        caps=SimpleNamespace(device=torch.device("cuda", 0), max_tokens=2),
        table_rows=8,
        shard_start=0,
        shard_end=8,
        shard_rows=8,
        compact_rows=True,
        resident_scales=resident_scales,
    ).items():
        object.__setattr__(state, name, value)
    return state


def test_engram_disk_table_close_isolates_cache_and_scale_owner_and_retries_safely(
    monkeypatch,
) -> None:
    events: list[str] = []

    class _FakeCache:
        def __init__(self, **kwargs):
            del kwargs
            self._lock = threading.RLock()
            self._transaction_thread = None
            self.weight = torch.zeros((48, 256), dtype=torch.uint8)
            self.scale = None
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            events.append(f"cache:{self.close_calls}")
            if self.close_calls == 1:
                raise RuntimeError("cache close failure #1")

    created_scales: list[_FakeAllocation] = []

    def scale_factory(shape, dtype, device):
        alloc = _FakeAllocation(
            shape,
            dtype,
            device,
            name="scale_owner",
            events=events,
            fail_on={"scale_owner:1"},
        )
        created_scales.append(alloc)
        return alloc

    monkeypatch.setattr(disk_table, "DiskRowCache", _FakeCache)
    monkeypatch.setattr(disk_table, "MappedHostAllocation", scale_factory)
    monkeypatch.setattr(engram_disk, "_require_disk_eager", lambda _dev: None)

    table = DiskTable(_fake_engram_state(resident_scales=True), resident_scales=True)

    # First close: both fail; scale_owner still executes, primary error preserves secondary note.
    # Table is immediately operationally closed while teardown remains retryable.
    with pytest.raises(RuntimeError, match="cache close failure #1") as exc_info:
        table.close()
    assert events == ["cache:1", "close:scale_owner:1"]
    assert any(
        "scale_owner close failure #1" in note
        for note in getattr(exc_info.value, "__notes__", ())
    )
    assert table._closed is True
    assert table._teardown_complete is False
    with pytest.raises(RuntimeError, match="closed"):
        table.require_complete()
    with pytest.raises(RuntimeError, match="closed"):
        table.stats()
    with pytest.raises(RuntimeError, match="closed"):
        with table:
            pass

    # Second close retries both and marks teardown complete.
    table.close()
    assert events == [
        "cache:1",
        "close:scale_owner:1",
        "cache:2",
        "close:scale_owner:2",
    ]
    assert table._closed is True
    assert table._teardown_complete is True

    # Third close is a no-op.
    table.close()
    assert events == [
        "cache:1",
        "close:scale_owner:1",
        "cache:2",
        "close:scale_owner:2",
    ]


def test_engram_disk_table_close_does_not_double_close_completed_resource_on_retry(
    monkeypatch,
) -> None:
    events: list[str] = []

    class _HealthyCache:
        def __init__(self, **kwargs):
            del kwargs
            self._lock = threading.RLock()
            self._transaction_thread = None
            self.weight = torch.zeros((48, 256), dtype=torch.uint8)
            self.scale = None
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            events.append(f"cache:{self.close_calls}")

    def scale_factory(shape, dtype, device):
        return _FakeAllocation(
            shape,
            dtype,
            device,
            name="scale_owner",
            events=events,
            fail_on={"scale_owner:1"},
        )

    monkeypatch.setattr(disk_table, "DiskRowCache", _HealthyCache)
    monkeypatch.setattr(disk_table, "MappedHostAllocation", scale_factory)
    monkeypatch.setattr(engram_disk, "_require_disk_eager", lambda _dev: None)

    table = DiskTable(_fake_engram_state(resident_scales=True), resident_scales=True)

    with pytest.raises(RuntimeError, match="scale_owner close failure #1"):
        table.close()
    assert events == ["cache:1", "close:scale_owner:1"]
    assert table._closed is True
    assert table._teardown_complete is False
    assert table.weight is None
    with pytest.raises(RuntimeError, match="closed"):
        table.require_complete()
    with pytest.raises(RuntimeError, match="closed"):
        table.freeze()

    # Retry must ONLY close scale_owner, never double-closing cache.
    table.close()
    assert events == ["cache:1", "close:scale_owner:1", "close:scale_owner:2"]
    assert table._teardown_complete is True
    assert table.scale_bytes is None


def test_engram_disk_table_close_rejects_active_transaction_without_freeing_scale_owner(
    monkeypatch,
) -> None:
    events: list[str] = []

    class _ActiveCache:
        def __init__(self, **kwargs):
            del kwargs
            self._lock = threading.RLock()
            self._transaction_thread = threading.get_ident()
            self.weight = torch.zeros((48, 256), dtype=torch.uint8)
            self.scale = None

        def close(self) -> None:
            events.append("cache:close")

    def scale_factory(shape, dtype, device):
        return _FakeAllocation(shape, dtype, device, name="scale_owner", events=events)

    monkeypatch.setattr(disk_table, "DiskRowCache", _ActiveCache)
    monkeypatch.setattr(disk_table, "MappedHostAllocation", scale_factory)
    monkeypatch.setattr(engram_disk, "_require_disk_eager", lambda _dev: None)

    table = DiskTable(_fake_engram_state(resident_scales=True), resident_scales=True)

    with pytest.raises(RuntimeError, match="during a transaction"):
        table.close()

    assert events == []
    assert table._closed is False
    assert table._teardown_complete is False

    table._cache._transaction_thread = None
    table.close()
    assert events == ["cache:close", "close:scale_owner:1"]
    assert table._closed is True
    assert table._teardown_complete is True


def test_engram_disk_table_init_rolls_back_cache_and_scale_owner_on_zero_error(
    monkeypatch,
) -> None:
    events: list[str] = []

    class _FakeCache:
        def __init__(self, **kwargs):
            del kwargs
            self._lock = threading.RLock()
            self._transaction_thread = None
            self.weight = torch.zeros((48, 256), dtype=torch.uint8)
            self.scale = None

        def close(self) -> None:
            events.append("cache:close")
            raise RuntimeError("rollback cache error")

    class _FailingZeroAlloc(_FakeAllocation):
        def __init__(self, shape, dtype, device):
            super().__init__(shape, dtype, device, name="scale_owner", events=events)
            self.host_view = SimpleNamespace(
                zero_=lambda: (_ for _ in ()).throw(RuntimeError("zero boom"))
            )

    monkeypatch.setattr(disk_table, "DiskRowCache", _FakeCache)
    monkeypatch.setattr(disk_table, "MappedHostAllocation", _FailingZeroAlloc)
    monkeypatch.setattr(engram_disk, "_require_disk_eager", lambda _dev: None)

    with pytest.raises(RuntimeError, match="zero boom") as exc_info:
        DiskTable(_fake_engram_state(resident_scales=True), resident_scales=True)

    assert events == ["cache:close", "close:scale_owner:1"]
    assert any(
        "rollback cache error" in note
        for note in getattr(exc_info.value, "__notes__", ())
    )


def test_engram_disk_table_close_preserves_resident_scale_on_gpu_drain_failure(
    monkeypatch,
) -> None:
    """Undrained GPU lookup reads resident scale_bytes; never free it on sync failure."""
    events: list[str] = []

    class _UndrainedCache:
        def __init__(self, **kwargs):
            del kwargs
            self._lock = threading.RLock()
            self._transaction_thread = None
            self._cache_used = True
            self.weight = torch.zeros((48, 256), dtype=torch.uint8)
            self.scale = None
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            events.append(f"cache:{self.close_calls}")
            if self.close_calls == 1:
                raise RuntimeError("gpu drain failed")
            self._cache_used = False

    def scale_factory(shape, dtype, device):
        return _FakeAllocation(shape, dtype, device, name="scale_owner", events=events)

    monkeypatch.setattr(disk_table, "DiskRowCache", _UndrainedCache)
    monkeypatch.setattr(disk_table, "MappedHostAllocation", scale_factory)
    monkeypatch.setattr(engram_disk, "_require_disk_eager", lambda _dev: None)

    table = DiskTable(_fake_engram_state(resident_scales=True), resident_scales=True)

    with pytest.raises(RuntimeError, match="gpu drain failed"):
        table.close()

    # GPU drain failed -> resident scale_owner must NOT be freed yet, while table is
    # operationally closed and teardown remains incomplete for retry.
    assert events == ["cache:1"]
    assert table._closed is True
    assert table._teardown_complete is False
    assert table._scale_owner is not None
    assert table._scale_owner.close_calls == 0
    with pytest.raises(RuntimeError, match="closed"):
        table.stats()

    # Once GPU drain succeeds on retry, both cache and resident scale_owner close cleanly.
    table.close()
    assert events == ["cache:1", "cache:2", "close:scale_owner:1"]
    assert table._teardown_complete is True
    assert table._scale_owner is None
    assert table.weight is None
    assert table.scale_bytes is None


def test_stats_checks_open_state_under_lock_against_concurrent_close(
    monkeypatch,
) -> None:
    """stats() on both DiskRowCache and engram.DiskTable checks _require_open under _lock."""
    events: list[str] = []
    allocs: list[_FakeAllocation] = []

    def alloc_factory(shape, dtype, device):
        name = "weight" if not allocs else "scale"
        alloc = _FakeAllocation(shape, dtype, device, name=name, events=events)
        allocs.append(alloc)
        return alloc

    _patch_io_uring_init(
        monkeypatch,
        alloc_factory=alloc_factory,
        event_factory=lambda: SimpleNamespace(synchronize=lambda: None),
    )
    cache = _new_cache()

    # Deterministic lock wrapper: simulate close() completing on another thread right
    # as stats() acquires _lock (no AttributeError on cleared _native / weight).
    real_lock = cache._lock
    close_on_enter = True

    class _ClosingOnEnterLock:
        def __enter__(self):
            nonlocal close_on_enter
            real_lock.acquire()
            if close_on_enter:
                close_on_enter = False
                cache.close()
            return self

        def __exit__(self, exc_type, exc, tb):
            real_lock.release()
            return False

        def acquire(self, *args, **kwargs):
            return real_lock.acquire(*args, **kwargs)

        def release(self):
            return real_lock.release()

    cache._lock = _ClosingOnEnterLock()
    with pytest.raises(RuntimeError, match="disk row cache is closed"):
        cache.stats()

    # Same TOCTOU check on engram.DiskTable.stats() with resident scales: close()
    # running just as stats() acquires _cache._lock must raise RuntimeError("closed"),
    # never AttributeError on cleared _scale_owner / _cache views.
    table_lock = threading.RLock()
    table_close_on_enter = True
    table_holder: list[DiskTable] = []

    class _TableClosingLock:
        def __enter__(self):
            nonlocal table_close_on_enter
            table_lock.acquire()
            if table_close_on_enter and table_holder:
                table_close_on_enter = False
                table_holder[0].close()
            return self

        def __exit__(self, exc_type, exc, tb):
            table_lock.release()
            return False

        def acquire(self, *args, **kwargs):
            return table_lock.acquire(*args, **kwargs)

        def release(self):
            return table_lock.release()

    class _HealthyTableCache:
        def __init__(self, **kwargs):
            del kwargs
            self._lock = _TableClosingLock()
            self._transaction_thread = None
            self._cache_used = False
            self.weight = torch.zeros((48, 256), dtype=torch.uint8)
            self.scale = None
            self._closed = False

        def close(self) -> None:
            self._closed = True
            self.weight = None

        def stats(self) -> dict[str, int | float]:
            if self._closed:
                raise RuntimeError("disk row cache is closed")
            return {"owned_host_bytes": 128}

    class _SizedScaleAlloc(_FakeAllocation):
        def __init__(self, shape, dtype, device):
            super().__init__(shape, dtype, device, name="scale_owner", events=events)
            self.nbytes = 64

    monkeypatch.setattr(disk_table, "DiskRowCache", _HealthyTableCache)
    monkeypatch.setattr(disk_table, "MappedHostAllocation", _SizedScaleAlloc)
    monkeypatch.setattr(engram_disk, "_require_disk_eager", lambda _dev: None)

    table = DiskTable(_fake_engram_state(resident_scales=True), resident_scales=True)
    table_holder.append(table)
    with pytest.raises(RuntimeError, match="disk Engram table is closed"):
        table.stats()


def test_close_isolates_base_exception_across_remaining_resources(
    monkeypatch,
) -> None:
    """KeyboardInterrupt mid-close() still releases remaining resources and clears views."""
    events: list[str] = []
    allocs: list[_FakeAllocation] = []

    class _InterruptingAllocation(_FakeAllocation):
        def close(self) -> None:
            self.close_calls += 1
            self._events.append(f"close:{self.name}:{self.close_calls}")
            if f"{self.name}:{self.close_calls}" in self._fail_on:
                raise KeyboardInterrupt(f"{self.name} interrupt #{self.close_calls}")

    def alloc_factory(shape, dtype, device):
        name = "weight" if not allocs else "scale"
        alloc = _InterruptingAllocation(
            shape,
            dtype,
            device,
            name=name,
            events=events,
            fail_on={"scale:1"},
        )
        allocs.append(alloc)
        return alloc

    _patch_io_uring_init(
        monkeypatch,
        alloc_factory=alloc_factory,
        event_factory=lambda: SimpleNamespace(synchronize=lambda: None),
    )
    cache = _new_cache()
    with pytest.raises(KeyboardInterrupt, match="scale interrupt #1"):
        cache.close()

    assert events == ["close:scale:1", "close:weight:1"]
    assert cache._closed is True
    assert cache._teardown_complete is False
    assert cache._weight_allocation is None
    assert cache.weight is None
    assert cache._reader is None and cache._native is None
    cache.close()
    assert events == ["close:scale:1", "close:weight:1", "close:scale:2"]
    assert cache._teardown_complete is True

    # Engram DiskTable: KeyboardInterrupt in cache.close() after GPU drain cleared
    # still closes _scale_owner and clears table.weight immediately if cache.weight cleared.
    events.clear()

    class _InterruptingCache:
        def __init__(self, **kwargs):
            del kwargs
            self._lock = threading.RLock()
            self._transaction_thread = None
            self._cache_used = False
            self.weight = torch.zeros((48, 256), dtype=torch.uint8)
            self.scale = None
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            events.append(f"cache:{self.close_calls}")
            self.weight = None
            if self.close_calls == 1:
                raise KeyboardInterrupt("cache close interrupt #1")

    monkeypatch.setattr(disk_table, "DiskRowCache", _InterruptingCache)
    monkeypatch.setattr(
        disk_table,
        "MappedHostAllocation",
        lambda shape, dtype, device: _FakeAllocation(
            shape, dtype, device, name="scale_owner", events=events
        ),
    )
    monkeypatch.setattr(engram_disk, "_require_disk_eager", lambda _dev: None)

    table = DiskTable(_fake_engram_state(resident_scales=True), resident_scales=True)
    with pytest.raises(KeyboardInterrupt, match="cache close interrupt #1"):
        table.close()

    assert events == ["cache:1", "close:scale_owner:1"]
    assert table._closed is True
    assert table._teardown_complete is False
    assert table.weight is None
    assert table._scale_owner is None
    assert table.scale_bytes is None
    table.close()
    assert events == ["cache:1", "close:scale_owner:1", "cache:2"]
    assert table._teardown_complete is True
