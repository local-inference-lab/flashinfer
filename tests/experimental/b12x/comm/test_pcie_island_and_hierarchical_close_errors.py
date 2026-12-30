"""CPU coordinated-teardown, retry, partial-init, and barrier-abort tests for IslandRS and Hierarchical."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from b12x.comm.pcie import pcie_hierarchical as hier_mod
from b12x.comm.pcie import pcie_island_rs as island_mod
from b12x.comm.pcie import pcie_oneshot as oneshot_mod


def _make_owner(
    cls,
    *,
    device: torch.device,
    ipc,
    has_packet_transport: bool,
    events: list[str],
):
    ch = object.__new__(cls)
    ch._closed = False
    ch._ipc_imports_closed = False
    ch._ipc_exports_freed = False
    ch._coordinated_close_complete = False
    ch._close_collective_failed = False
    ch._closed_remote_indices = set()
    ch.device = device
    ch.group = object()
    ch._ipc = ipc
    ch._slab_ptrs = (0x100, 0x200)
    ch._remote_ptrs = [0x100, 0x200]
    ch._local_ptr = 0x300
    if has_packet_transport:
        ch._group_timing_records = object()
        ch._packet_transport = SimpleNamespace(
            close=lambda: events.append("packet_close")
        )
    return ch


@pytest.mark.parametrize(
    ("cls", "has_packet_transport"),
    [
        (island_mod.PCIeIslandRSAllReduce, True),
        (hier_mod.PCIeHierarchicalAllReduce, False),
    ],
)
def test_unmap_failure_exchanges_status_retains_export_and_retries_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    cls,
    has_packet_transport: bool,
) -> None:
    events: list[str] = []
    fail_unmap_100 = True
    fail_free = True

    class _RetryingIPC:
        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            events.append(f"unmap:{ptr:#x}")
            if fail_unmap_100 and ptr == 0x100:
                raise RuntimeError("unmap boom")

        def cudaFree(self, ptr: int) -> None:
            events.append(f"free:{ptr:#x}")
            if fail_free:
                raise RuntimeError("free boom")

    monkeypatch.setattr(
        dist, "barrier", lambda group=None, device_ids=None: events.append("barrier")
    )
    monkeypatch.setattr(
        oneshot_mod,
        "_broadcast_gather_object",
        lambda local_obj, group: [local_obj],
    )
    ch = _make_owner(
        cls,
        device=torch.device("cpu"),
        ipc=_RetryingIPC(),
        has_packet_transport=has_packet_transport,
        events=events,
    )

    # Attempt 1: 0x100 fails unmap, 0x200 succeeds; status exchange aborts before cudaFree.
    with pytest.raises(RuntimeError, match="IPC unmap") as exc_info:
        ch.close()
    assert "unmap boom" in str(exc_info.value)
    assert events.count("barrier") == 1
    assert "unmap:0x100" in events and "unmap:0x200" in events
    assert "free:0x300" not in events
    assert ch._closed is True
    assert ch._coordinated_close_complete is False
    assert ch._close_collective_failed is False
    assert ch.mapped_peer_count == 1
    assert ch._local_ptr == 0x300
    if has_packet_transport:
        assert events.count("packet_close") == 1
        assert ch._packet_transport is None

    # Attempt 2: unmap of 0x100 now succeeds (zero double-unmap of 0x200), cudaFree fails -> retains _local_ptr.
    fail_unmap_100 = False
    events.clear()
    with pytest.raises(RuntimeError, match="IPC export free") as exc_info:
        ch.close()
    assert "free boom" in str(exc_info.value)
    assert events.count("barrier") == 2
    assert events.count("unmap:0x100") == 1
    assert "unmap:0x200" not in events
    assert events.count("free:0x300") == 1
    assert ch.mapped_peer_count == 0
    assert ch._ipc_imports_closed is True
    assert ch._ipc_exports_freed is False
    assert ch._local_ptr == 0x300
    assert ch._coordinated_close_complete is False

    # Attempt 3: cudaFree succeeds, final barrier completes -> idempotent thereafter.
    fail_free = False
    events.clear()
    ch.close()
    assert events.count("barrier") == 3
    assert "unmap:0x100" not in events and "unmap:0x200" not in events
    assert events.count("free:0x300") == 1
    assert ch._local_ptr == 0
    assert ch._ipc_exports_freed is True
    assert ch._coordinated_close_complete is True

    events.clear()
    ch.close()
    assert events == []


@pytest.mark.parametrize(
    ("cls", "has_packet_transport"),
    [
        (island_mod.PCIeIslandRSAllReduce, True),
        (hier_mod.PCIeHierarchicalAllReduce, False),
    ],
)
def test_close_retries_after_initial_synchronize_failure(
    monkeypatch: pytest.MonkeyPatch,
    cls,
    has_packet_transport: bool,
) -> None:
    events: list[str] = []
    sync_calls = 0

    class _FakeIPC:
        def cudaGetDevice(self) -> int:
            return 0

        def cudaSetDevice(self, dev: int) -> None:
            events.append(f"set_device:{dev}")

        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            events.append(f"unmap:{ptr:#x}")

        def cudaFree(self, ptr: int) -> None:
            events.append(f"free:{ptr:#x}")

    def _flaky_sync(dev) -> None:
        nonlocal sync_calls
        del dev
        sync_calls += 1
        events.append(f"sync:{sync_calls}")
        if sync_calls == 1:
            raise RuntimeError("transient sync failure")

    monkeypatch.setattr(torch.cuda, "synchronize", _flaky_sync)
    monkeypatch.setattr(
        dist, "barrier", lambda group=None, device_ids=None: events.append("barrier")
    )
    monkeypatch.setattr(
        oneshot_mod,
        "_broadcast_gather_object",
        lambda local_obj, group: [local_obj],
    )

    ch = _make_owner(
        cls,
        device=torch.device("cuda", 1),
        ipc=_FakeIPC(),
        has_packet_transport=has_packet_transport,
        events=events,
    )

    with pytest.raises(RuntimeError, match="transient sync failure"):
        ch.close()

    # Fail-closed on sync error: pointers and packet transport remain untouched so retry works.
    assert ch._closed is False
    assert ch._coordinated_close_complete is False
    assert ch._close_collective_failed is False
    assert ch._remote_ptrs == [0x100, 0x200]
    assert ch._local_ptr == 0x300
    assert events.count("barrier") == 0
    if has_packet_transport:
        assert "packet_close" not in events
        assert ch._packet_transport is not None

    # Retry succeeds and releases all resources cleanly.
    ch.close()
    assert ch._closed is True
    assert ch._coordinated_close_complete is True
    assert ch._remote_ptrs == []
    assert ch._local_ptr == 0
    assert events.count("barrier") == 3
    if has_packet_transport:
        assert events.count("packet_close") == 1
        assert ch._packet_transport is None


@pytest.mark.parametrize(
    ("cls", "has_packet_transport"),
    [
        (island_mod.PCIeIslandRSAllReduce, True),
        (hier_mod.PCIeHierarchicalAllReduce, False),
    ],
)
@pytest.mark.parametrize("fail_barrier_num", [1, 2, 3])
def test_close_and_context_exit_do_not_reenter_barrier_after_barrier_failure(
    monkeypatch: pytest.MonkeyPatch,
    cls,
    has_packet_transport: bool,
    fail_barrier_num: int,
) -> None:
    events: list[str] = []
    barrier_calls = 0

    class _FakeIPC:
        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            events.append(f"unmap:{ptr:#x}")

        def cudaFree(self, ptr: int) -> None:
            events.append(f"free:{ptr:#x}")

    def _failing_barrier(group=None, device_ids=None) -> None:
        nonlocal barrier_calls
        del group, device_ids
        barrier_calls += 1
        events.append(f"barrier:{barrier_calls}")
        if barrier_calls == fail_barrier_num:
            raise RuntimeError(f"barrier {fail_barrier_num} boom")

    monkeypatch.setattr(dist, "barrier", _failing_barrier)
    monkeypatch.setattr(
        oneshot_mod,
        "_broadcast_gather_object",
        lambda local_obj, group: [local_obj],
    )
    ch = _make_owner(
        cls,
        device=torch.device("cpu"),
        ipc=_FakeIPC(),
        has_packet_transport=has_packet_transport,
        events=events,
    )

    # Simulate `with runtime: runtime.close()` where __exit__ calls close() again after barrier error.
    with pytest.raises(RuntimeError, match=f"barrier {fail_barrier_num} boom"):
        with ch:
            ch.close()

    # Exact barrier count equals fail_barrier_num: __exit__ did NOT re-enter dist.barrier().
    assert barrier_calls == fail_barrier_num
    assert ch._closed is True
    assert ch._close_collective_failed is True
    assert ch._coordinated_close_complete is False

    # Additional repeat close() must also never re-enter dist.barrier().
    ch.close()
    assert barrier_calls == fail_barrier_num

    # Never cudaFree exported _local_ptr unless post-unmap barrier (#2) succeeded.
    if fail_barrier_num in (1, 2):
        assert "free:0x300" not in events
        assert ch._local_ptr == 0x300
    else:
        assert "free:0x300" in events
        assert ch._local_ptr == 0

    if has_packet_transport:
        assert events.count("packet_close") == 1
        assert ch._packet_transport is None


@pytest.mark.parametrize(
    ("cls", "kwargs"),
    [
        (island_mod.PCIeIslandRSAllReduce, {"max_elements": 0}),
        (hier_mod.PCIeHierarchicalAllReduce, {"max_elements": 0}),
    ],
)
def test_partially_constructed_instance_close_is_noop(
    monkeypatch: pytest.MonkeyPatch,
    cls,
    kwargs: dict[str, object],
) -> None:
    """An instance whose __init__ raised before slab allocation treats close() as a no-op."""
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 16)
    monkeypatch.setattr(
        dist,
        "barrier",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError(
                "close() must not enter barrier on partially constructed instance"
            )
        ),
    )

    inst = object.__new__(cls)
    with pytest.raises(ValueError, match="max_elements"):
        cls.__init__(
            inst,
            exchange_group=object(),
            device=torch.device("cuda:0"),
            **kwargs,
        )

    assert inst._closed is True
    assert inst._coordinated_close_complete is True
    inst.close()


def test_island_rs_close_handles_missing_packet_transport_attr_and_preserves_primary_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bare object.__new__ without _packet_transport succeeds and packet close error attaches via add_note."""
    monkeypatch.setattr(dist, "barrier", lambda group=None, device_ids=None: None)
    monkeypatch.setattr(
        oneshot_mod,
        "_broadcast_gather_object",
        lambda local_obj, group: [local_obj],
    )

    class _OkIPC:
        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            pass

        def cudaFree(self, ptr: int) -> None:
            pass

    # 1. Bare object.__new__ without _packet_transport attribute does not raise AttributeError.
    bare = object.__new__(island_mod.PCIeIslandRSAllReduce)
    bare._closed = False
    bare.device = torch.device("cpu")
    bare.group = object()
    bare._ipc = _OkIPC()
    bare._slab_ptrs = (0x100,)
    bare._remote_ptrs = [0x100]
    bare._local_ptr = 0x200
    bare.close()
    assert bare._coordinated_close_complete is True
    bare.close()

    # 2. If both barrier and _packet_transport.close() fail, barrier error stays primary and transport error is noted.
    def _boom_barrier(group=None, device_ids=None):
        raise RuntimeError("barrier 1 primary boom")

    monkeypatch.setattr(dist, "barrier", _boom_barrier)
    ch = _make_owner(
        island_mod.PCIeIslandRSAllReduce,
        device=torch.device("cpu"),
        ipc=_OkIPC(),
        has_packet_transport=True,
        events=[],
    )
    ch._packet_transport = SimpleNamespace(
        close=lambda: (_ for _ in ()).throw(
            RuntimeError("packet stream secondary boom")
        )
    )
    with pytest.raises(RuntimeError, match="barrier 1 primary boom") as exc_info:
        with ch:
            ch.close()
    assert any(
        "packet stream secondary boom" in note
        for note in getattr(exc_info.value, "__notes__", ())
    )
    assert ch._close_collective_failed is True
