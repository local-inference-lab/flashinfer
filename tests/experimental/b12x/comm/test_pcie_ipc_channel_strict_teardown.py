"""Regression tests for strict IPC teardown and coordinated rollback on _IPCChannel subclasses."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import pytest
import torch

from b12x.comm.pcie import pcie_dcp_kv_gather as kv_gather_mod
from b12x.comm.pcie import pcie_dcp_kv_reconstruct as kv_reconstruct_mod
from b12x.comm.pcie import pcie_dcp_topk as dcp_topk_mod
from b12x.comm.pcie import pcie_oneshot as pcie_oneshot_mod
from b12x.comm.pcie import pcie_sm_allgather as sm_allgather_mod
from b12x.comm.pcie.pcie_oneshot import (
    _ABANDONED_PCIE_RUNTIME_QUARANTINE,
    _RETAINED_FAILED_IPC_EXPORTS,
    _OwnedSharedBuffer,
)

ALL_SUBCLASSES = (
    dcp_topk_mod.PCIeDCPTopKOwnerExchange,
    sm_allgather_mod.PCIeSmP2PAllGather,
    kv_gather_mod.PCIeDCPKVGather,
    kv_reconstruct_mod.PCIeDCPKVReconstruct,
)


class _RecordingIPC:
    def __init__(
        self,
        *,
        initial_device: int = 0,
        close_failures: dict[int, int] | None = None,
        free_failures: dict[int, int] | None = None,
        fail_restore_once: bool = False,
    ) -> None:
        self.current_device = initial_device
        self.set_devices: list[int] = []
        self.close_calls: list[tuple[int, int]] = []
        self.free_calls: list[tuple[int, int]] = []
        self._close_failures = dict(close_failures or {})
        self._free_failures = dict(free_failures or {})
        self._fail_restore_once = fail_restore_once
        self._initial_device = initial_device

    def cudaGetDevice(self) -> int:
        return self.current_device

    def cudaSetDevice(self, dev: int) -> None:
        self.set_devices.append(int(dev))
        if (
            self._fail_restore_once
            and int(dev) == self._initial_device
            and self.current_device != self._initial_device
        ):
            self._fail_restore_once = False
            raise RuntimeError("restore cudaSetDevice failed")
        self.current_device = int(dev)

    def cudaIpcCloseMemHandle(self, ptr: int) -> None:
        self.close_calls.append((self.current_device, int(ptr)))
        remaining = self._close_failures.get(int(ptr), 0)
        if remaining > 0:
            self._close_failures[int(ptr)] = remaining - 1
            raise RuntimeError(f"unmap failed for {ptr:#x}")

    def cudaFree(self, ptr: int) -> None:
        self.free_calls.append((self.current_device, int(ptr)))
        remaining = self._free_failures.get(int(ptr), 0)
        if remaining > 0:
            self._free_failures[int(ptr)] = remaining - 1
            raise RuntimeError(f"cudaFree failed for {ptr:#x}")


def _make_channel(
    cls,
    *,
    ipc: _RecordingIPC | None,
    owned_buffers: tuple[_OwnedSharedBuffer, ...],
    device: torch.device = torch.device("cuda", 2),
    exchange_group: object | None = None,
):
    ch = object.__new__(cls)
    ch._init_channel(
        device=device,
        exchange_group=exchange_group,
        ipc=ipc,
        owned_buffers=owned_buffers,
        stream_affine=True,
    )
    ch._capture_context_depth = 0
    ch._candidate_views = ("view0",)
    ch._count_views = ("count0",)
    ch._prepared_fused_launchers = {(1, False, False): object()}
    ch._prepared_launcher = object()
    ch._prepared_gated_launcher = object()
    ch._prepared_launchers = {(True, False): object()}
    ch._prepared_dedup_launchers = {(1, False, False, False): object()}
    ch._prepared_m5_launchers = {False: object()}
    ch._scratch_views = ("scratch0",)
    ch._contiguous_slab_view = object()
    return ch


def _patch_close_collectives(
    monkeypatch: pytest.MonkeyPatch,
    events: list[object],
    *,
    gather_fn=None,
    barrier_fn=None,
) -> None:
    def _default_barrier(group=None, device_ids=None):
        events.append(("barrier", device_ids))

    def _default_gather(local_obj, group):
        events.append(("gather", local_obj))
        return [local_obj, ()]

    monkeypatch.setattr(
        pcie_oneshot_mod.dist,
        "barrier",
        barrier_fn if barrier_fn is not None else _default_barrier,
    )
    monkeypatch.setattr(
        pcie_oneshot_mod.torch.cuda,
        "synchronize",
        lambda dev: events.append(("sync", dev)),
    )
    monkeypatch.setattr(
        pcie_oneshot_mod,
        "_broadcast_gather_object",
        gather_fn if gather_fn is not None else _default_gather,
    )


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_strict_unmap_failure_retains_remaining_handles_and_withholds_free(
    monkeypatch: pytest.MonkeyPatch, cls
) -> None:
    events: list[object] = []
    _patch_close_collectives(monkeypatch, events)
    ipc = _RecordingIPC(initial_device=0, close_failures={0x3000: 1})
    buf = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000, 0x3000),
        remote_ptrs=(0x2000, 0x3000),
        nbytes=4096,
    )
    ch = _make_channel(cls, ipc=ipc, owned_buffers=(buf,), exchange_group=object())

    with pytest.raises(RuntimeError, match="IPC unmap"):
        ch.close()

    assert ch._closed is True
    assert ch._ipc_imports_closed is False
    assert ch._ipc_exports_freed is False
    assert ch._coordinated_close_complete is False
    assert ipc.close_calls == [(2, 0x2000), (2, 0x3000)]
    assert ipc.free_calls == []
    assert ipc.current_device == 0

    # Retry closes only the previously failed remote handle, then frees export.
    ch.close()

    assert ch._ipc_imports_closed is True
    assert ch._ipc_exports_freed is True
    assert ch._coordinated_close_complete is True
    assert ipc.close_calls == [(2, 0x2000), (2, 0x3000), (2, 0x3000)]
    assert ipc.free_calls == [(2, 0x1000)]
    assert ipc.current_device == 0
    assert ch._owned_buffers == []


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_peer_unmap_failure_withholds_local_export_free_until_retry(
    monkeypatch: pytest.MonkeyPatch, cls
) -> None:
    events: list[object] = []
    peer_failures = [("channel 0: RuntimeError: peer unmap boom",)]

    def _gather(local_obj, _group):
        events.append(("gather", local_obj))
        if peer_failures:
            return [local_obj, peer_failures.pop(0)]
        return [local_obj, ()]

    _patch_close_collectives(monkeypatch, events, gather_fn=_gather)
    ipc = _RecordingIPC(initial_device=0)
    buf = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000),
        remote_ptrs=(0x2000,),
        nbytes=4096,
    )
    ch = _make_channel(cls, ipc=ipc, owned_buffers=(buf,), exchange_group=object())

    with pytest.raises(RuntimeError, match="peer unmap boom"):
        ch.close()

    assert ch._ipc_imports_closed is True
    assert ch._ipc_exports_freed is False
    assert ch._coordinated_close_complete is False
    assert ipc.close_calls == [(2, 0x2000)]
    assert ipc.free_calls == []

    ch.close()

    assert ch._coordinated_close_complete is True
    assert ipc.close_calls == [(2, 0x2000)]
    assert ipc.free_calls == [(2, 0x1000)]


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_strict_export_free_failure_retains_unfreed_buffers_and_avoids_double_free(
    monkeypatch: pytest.MonkeyPatch, cls
) -> None:
    events: list[object] = []
    _patch_close_collectives(monkeypatch, events)
    ipc = _RecordingIPC(initial_device=0, free_failures={0x1100: 1})
    buf0 = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000),
        remote_ptrs=(0x2000,),
        nbytes=4096,
    )
    buf1 = _OwnedSharedBuffer(
        local_ptr=0x1100,
        peer_ptrs=(0x1100, 0x2100),
        remote_ptrs=(0x2100,),
        nbytes=4096,
    )
    ch = _make_channel(
        cls, ipc=ipc, owned_buffers=(buf0, buf1), exchange_group=object()
    )

    with pytest.raises(RuntimeError, match="IPC export free"):
        ch.close()

    assert ch._ipc_imports_closed is True
    assert ch._ipc_exports_freed is False
    assert ch._coordinated_close_complete is False
    assert [b.local_ptr for b in ch._owned_buffers] == [0x1100]
    assert ipc.free_calls == [(2, 0x1000), (2, 0x1100)]

    # Retry frees only buf1 without double-freeing buf0 or re-closing imports.
    ch.close()

    assert ch._ipc_exports_freed is True
    assert ch._coordinated_close_complete is True
    assert ch._owned_buffers == []
    assert ipc.close_calls == [(2, 0x2000), (2, 0x2100)]
    assert ipc.free_calls == [(2, 0x1000), (2, 0x1100), (2, 0x1100)]


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_device_restore_error_after_free_does_not_double_free_on_retry(
    monkeypatch: pytest.MonkeyPatch, cls
) -> None:
    events: list[object] = []
    _patch_close_collectives(monkeypatch, events)
    ipc = _RecordingIPC(initial_device=0, fail_restore_once=True)
    buf = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000,),
        remote_ptrs=(),
        nbytes=4096,
    )
    ch = _make_channel(cls, ipc=ipc, owned_buffers=(buf,), exchange_group=object())

    with pytest.raises(RuntimeError, match="restore cudaSetDevice failed"):
        ch.close()

    assert ch._owned_buffers == []
    assert ch._ipc_exports_freed is False
    assert ch._coordinated_close_complete is False
    assert ipc.free_calls == [(2, 0x1000)]

    ch.close()

    assert ch._ipc_exports_freed is True
    assert ch._coordinated_close_complete is True
    assert ipc.free_calls == [(2, 0x1000)]


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_repeat_close_after_barrier_failure_retries_safely(
    monkeypatch: pytest.MonkeyPatch, cls
) -> None:
    events: list[object] = []
    barrier_calls = {"count": 0}

    def _flaky_barrier(group=None, device_ids=None):
        barrier_calls["count"] += 1
        events.append(("barrier", barrier_calls["count"]))
        if barrier_calls["count"] == 2:
            raise RuntimeError("barrier 2 failed")

    _patch_close_collectives(monkeypatch, events, barrier_fn=_flaky_barrier)
    ipc = _RecordingIPC(initial_device=0)
    buf = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000),
        remote_ptrs=(0x2000,),
        nbytes=4096,
    )
    ch = _make_channel(cls, ipc=ipc, owned_buffers=(buf,), exchange_group=object())

    with pytest.raises(RuntimeError, match="barrier 2 failed"):
        ch.close()

    assert ch._ipc_imports_closed is True
    assert ch._ipc_exports_freed is False
    assert ch._coordinated_close_complete is False
    assert ipc.close_calls == [(2, 0x2000)]
    assert ipc.free_calls == []

    ch.close()

    assert ch._coordinated_close_complete is True
    assert ipc.close_calls == [(2, 0x2000)]
    assert ipc.free_calls == [(2, 0x1000)]


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_partially_constructed_channel_close_and_del_are_noops(
    monkeypatch: pytest.MonkeyPatch, cls
) -> None:
    barrier_called = []
    monkeypatch.setattr(
        pcie_oneshot_mod.dist,
        "barrier",
        lambda *a, **kw: barrier_called.append((a, kw)),
    )

    ch = object.__new__(cls)
    ch.close()
    ch.close_coordinated()
    ch.__del__()

    assert barrier_called == []
    assert id(ch) not in _ABANDONED_PCIE_RUNTIME_QUARANTINE


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_del_quarantines_unclosed_live_ipc_channel_only(cls) -> None:
    ipc = _RecordingIPC(initial_device=0)
    buf = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000),
        remote_ptrs=(0x2000,),
        nbytes=4096,
    )
    live = _make_channel(cls, ipc=ipc, owned_buffers=(buf,), exchange_group=None)
    try:
        live.__del__()
        assert id(live) in _ABANDONED_PCIE_RUNTIME_QUARANTINE
        assert ipc.close_calls == []
        assert ipc.free_calls == []
    finally:
        _ABANDONED_PCIE_RUNTIME_QUARANTINE.pop(id(live), None)

    non_owning = _make_channel(cls, ipc=None, owned_buffers=(), exchange_group=None)
    non_owning.__del__()
    assert id(non_owning) not in _ABANDONED_PCIE_RUNTIME_QUARANTINE

    closed = _make_channel(cls, ipc=ipc, owned_buffers=(buf,), exchange_group=None)
    closed.close()
    assert closed._coordinated_close_complete is True
    closed.__del__()
    assert id(closed) not in _ABANDONED_PCIE_RUNTIME_QUARANTINE


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_close_inside_active_capture_raises(cls) -> None:
    ch = _make_channel(cls, ipc=None, owned_buffers=(), exchange_group=None)
    ch._capture_context_depth = 1
    with pytest.raises(RuntimeError, match="active capture"):
        ch.close()
    with pytest.raises(RuntimeError, match="active capture"):
        ch.close_coordinated()


def _invoke_factory_failure(
    monkeypatch: pytest.MonkeyPatch,
    cls,
    *,
    ipc: _RecordingIPC,
    device: torch.device,
    ctor_exc: BaseException,
    unmap_peer_fail: bool = False,
):
    buf = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000),
        remote_ptrs=(0x2000,),
        nbytes=4096,
    )
    gather_log: list[object] = []

    def _gather(local_obj, _group):
        gather_log.append(local_obj)
        if unmap_peer_fail and isinstance(local_obj, tuple) and local_obj == ():
            # Only inject peer unmap failure on rollback unmap (after initial setup exchange).
            if any(
                isinstance(prev, tuple) and len(prev) > 0 for prev in gather_log[:-1]
            ):
                return [local_obj, ("peer unmap failed",)]
        return [local_obj, ()]

    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        "torch.distributed.all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj, obj]),
    )
    monkeypatch.setattr(pcie_oneshot_mod, "_broadcast_gather_object", _gather)
    monkeypatch.setattr(
        pcie_oneshot_mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(lambda *a, **kw: buf),
    )

    def _boom(*args, **kwargs):
        raise ctor_exc

    monkeypatch.setattr(cls, "__init__", _boom)

    if cls is dcp_topk_mod.PCIeDCPTopKOwnerExchange:
        monkeypatch.setattr(dcp_topk_mod, "get_visible_sm_count", lambda _d: 48)
        return cls.from_exchange_group(
            exchange_group=object(),
            device=device,
            max_rows=8,
            topk=4,
            ipc=ipc,
        )
    if cls is sm_allgather_mod.PCIeSmP2PAllGather:
        monkeypatch.setattr(sm_allgather_mod, "_device_guard", lambda _d: nullcontext())
        monkeypatch.setattr(sm_allgather_mod, "get_visible_sm_count", lambda _d: 48)
        monkeypatch.setattr(
            sm_allgather_mod,
            "_broadcast_gather_object",
            lambda local, _g: [local, local],
        )
        monkeypatch.setattr(
            sm_allgather_mod,
            "_require_collective_contract",
            lambda **kw: None,
        )
        return cls.from_exchange_group(
            exchange_group=object(),
            device=device,
            max_bytes=4096,
            ipc=ipc,
        )
    if cls is kv_gather_mod.PCIeDCPKVGather:
        monkeypatch.setattr(kv_gather_mod, "get_visible_sm_count", lambda _d: 48)
        return cls.from_exchange_group(
            exchange_group=object(),
            device=device,
            max_rows=8,
            topk=32,
            ipc=ipc,
        )
    if cls is kv_reconstruct_mod.PCIeDCPKVReconstruct:
        monkeypatch.setattr(
            kv_reconstruct_mod, "_device_guard", lambda _d: nullcontext()
        )
        monkeypatch.setattr(kv_reconstruct_mod, "get_visible_sm_count", lambda _d: 48)
        monkeypatch.setattr(
            kv_reconstruct_mod,
            "_broadcast_gather_object",
            lambda local, _g: [local, local],
        )
        monkeypatch.setattr(
            kv_reconstruct_mod,
            "_require_collective_contract",
            lambda **kw: None,
        )
        return cls.from_exchange_group(
            exchange_group=object(),
            device=device,
            max_shard_bytes=4096,
            ipc=ipc,
        )
    raise AssertionError(f"unexpected class {cls}")


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_factory_rollback_coordinates_on_target_device_and_withholds_free_on_peer_unmap_error(
    monkeypatch: pytest.MonkeyPatch, cls
) -> None:
    ipc = _RecordingIPC(initial_device=0)
    with pytest.raises(RuntimeError, match="ctor boom"):
        _invoke_factory_failure(
            monkeypatch,
            cls,
            ipc=ipc,
            device=torch.device("cuda", 3),
            ctor_exc=RuntimeError("ctor boom"),
        )
    assert ipc.close_calls == [(3, 0x2000)]
    assert ipc.free_calls == [(3, 0x1000)]
    assert ipc.current_device == 0

    # When a peer fails rollback unmap, local rank MUST NOT call cudaFree.
    ipc2 = _RecordingIPC(initial_device=0)
    retained_before = set(_RETAINED_FAILED_IPC_EXPORTS)
    try:
        with pytest.raises(RuntimeError, match="peer unmap failed"):
            _invoke_factory_failure(
                monkeypatch,
                cls,
                ipc=ipc2,
                device=torch.device("cuda", 3),
                ctor_exc=RuntimeError("ctor boom"),
                unmap_peer_fail=True,
            )
        assert ipc2.close_calls == [(3, 0x2000)]
        assert ipc2.free_calls == []
        assert ipc2.current_device == 0
    finally:
        for key in set(_RETAINED_FAILED_IPC_EXPORTS) - retained_before:
            _RETAINED_FAILED_IPC_EXPORTS.pop(key, None)


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_factory_keyboard_interrupt_does_not_enter_collective_rollback(
    monkeypatch: pytest.MonkeyPatch, cls
) -> None:
    ipc = _RecordingIPC(initial_device=0)
    with pytest.raises(KeyboardInterrupt):
        _invoke_factory_failure(
            monkeypatch,
            cls,
            ipc=ipc,
            device=torch.device("cuda", 2),
            ctor_exc=KeyboardInterrupt(),
        )
    assert ipc.close_calls == []
    assert ipc.free_calls == []
    assert ipc.current_device == 0


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_factory_peer_failure_detaches_local_runtime_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch, cls
) -> None:
    ipc = _RecordingIPC(initial_device=0)
    buf = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000),
        remote_ptrs=(0x2000,),
        nbytes=4096,
    )
    constructed: list[object] = []
    orig_init = cls.__init__

    def _recording_init(self, *args, **kwargs):
        # Construct on CPU so view creation does not need live CUDA pointers,
        # while still attaching owned_buffers and verifying detach_shared_ownership().
        kwargs["device"] = "cpu"
        orig_init(self, *args, **kwargs)
        constructed.append(self)

    gather_calls = {"count": 0}

    def _peer_failed_gather(local_obj, _group):
        gather_calls["count"] += 1
        # First verdict round after allocation reports peer failure while local succeeded.
        if (
            isinstance(local_obj, tuple)
            and local_obj == ()
            and len(constructed) == 1
            and gather_calls["count"] >= 1
        ):
            # Only fail on the initial native initialization verdict, not rollback unmap/free.
            if not ipc.close_calls:
                return [(), ("RuntimeError: peer ctor failed",)]
        return [local_obj, ()]

    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        "torch.distributed.all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj, obj]),
    )
    monkeypatch.setattr(
        pcie_oneshot_mod, "_broadcast_gather_object", _peer_failed_gather
    )
    monkeypatch.setattr(
        pcie_oneshot_mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(lambda *a, **kw: buf),
    )
    monkeypatch.setattr(cls, "__init__", _recording_init)

    if cls is dcp_topk_mod.PCIeDCPTopKOwnerExchange:
        monkeypatch.setattr(dcp_topk_mod, "get_visible_sm_count", lambda _d: 48)
        call = lambda: cls.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 3),
            max_rows=8,
            topk=4,
            ipc=ipc,
        )
    elif cls is sm_allgather_mod.PCIeSmP2PAllGather:
        monkeypatch.setattr(sm_allgather_mod, "_device_guard", lambda _d: nullcontext())
        monkeypatch.setattr(sm_allgather_mod, "get_visible_sm_count", lambda _d: 48)
        monkeypatch.setattr(
            sm_allgather_mod,
            "_broadcast_gather_object",
            lambda local, _g: [local, local],
        )
        monkeypatch.setattr(
            sm_allgather_mod, "_require_collective_contract", lambda **kw: None
        )
        call = lambda: cls.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 3),
            max_bytes=4096,
            ipc=ipc,
        )
    elif cls is kv_gather_mod.PCIeDCPKVGather:
        monkeypatch.setattr(kv_gather_mod, "get_visible_sm_count", lambda _d: 48)
        call = lambda: cls.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 3),
            max_rows=8,
            topk=32,
            ipc=ipc,
        )
    else:
        monkeypatch.setattr(
            kv_reconstruct_mod, "_device_guard", lambda _d: nullcontext()
        )
        monkeypatch.setattr(kv_reconstruct_mod, "get_visible_sm_count", lambda _d: 48)
        monkeypatch.setattr(
            kv_reconstruct_mod,
            "_broadcast_gather_object",
            lambda local, _g: [local, local],
        )
        monkeypatch.setattr(
            kv_reconstruct_mod, "_require_collective_contract", lambda **kw: None
        )
        call = lambda: cls.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 3),
            max_shard_bytes=4096,
            ipc=ipc,
        )

    with pytest.raises(RuntimeError, match="peer ctor failed"):
        call()

    assert len(constructed) == 1
    rt = constructed[0]
    assert rt._owned_buffers == []
    assert rt._coordinated_close_complete is True
    assert ipc.close_calls == [(3, 0x2000)]
    assert ipc.free_calls == [(3, 0x1000)]
    assert ipc.current_device == 0

    # Detached runtime must neither quarantine nor re-close on __del__/close.
    rt.__del__()
    assert id(rt) not in _ABANDONED_PCIE_RUNTIME_QUARANTINE


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
def test_mid_init_failure_does_not_attach_ownership_or_quarantine(
    monkeypatch: pytest.MonkeyPatch, cls
) -> None:
    buf = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000),
        remote_ptrs=(0x2000,),
        nbytes=4096,
    )
    ch = object.__new__(cls)
    if cls is dcp_topk_mod.PCIeDCPTopKOwnerExchange:
        monkeypatch.setattr(
            dcp_topk_mod,
            "_tensor_from_cuda_pointer",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("view boom")),
        )
        with pytest.raises(RuntimeError, match="view boom"):
            ch.__init__(
                rank=0,
                world_size=2,
                device=torch.device("cuda", 0),
                signal_ptrs=(0x1000, 0x2000),
                staging0_ptrs=(0x10000, 0x20000),
                staging1_ptrs=(0x30000, 0x40000),
                max_rows=8,
                topk=4,
                owned_buffers=(buf,),
            )
    elif cls is sm_allgather_mod.PCIeSmP2PAllGather:
        with pytest.raises(ValueError, match="explicit rank-agreed"):
            ch.__init__(
                rank=0,
                world_size=2,
                device=torch.device("cuda", 0),
                max_bytes=4096,
                signal_ptrs=(0x1000, 0x2000),
                staging_ptrs=(0x10000, 0x20000),
                owned_buffers=(buf,),
            )
    elif cls is kv_gather_mod.PCIeDCPKVGather:
        monkeypatch.setattr(
            kv_gather_mod,
            "_tensor_from_cuda_pointer",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("view boom")),
        )
        with pytest.raises(RuntimeError, match="view boom"):
            ch.__init__(
                rank=0,
                world_size=2,
                device=torch.device("cuda", 0),
                signal_ptrs=(0x1000, 0x2000),
                staging0_ptrs=(0x10000, 0x20000),
                staging1_ptrs=(0x30000, 0x40000),
                max_rows=8,
                topk=32,
                owned_buffers=(buf,),
                max_resident_blocks=16,
            )
    else:
        with pytest.raises(ValueError):
            ch.__init__(
                rank=0,
                world_size=2,
                device="cpu",
                max_shard_bytes=4096,
                signal_ptrs=(0x1000, 0x2000),
                staging_ptrs=(0x10000, 0x20000),
                threads=7,
                blocks=1,
                owned_buffers=(buf,),
            )

    assert ch._coordinated_close_complete is True
    assert not getattr(ch, "_owned_buffers", ())
    ch.close()
    ch.__del__()
    assert id(ch) not in _ABANDONED_PCIE_RUNTIME_QUARANTINE


@pytest.mark.parametrize("cls", ALL_SUBCLASSES)
@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_close_scopes_torch_cuda_device_for_nccl_status_exchange(
    monkeypatch: pytest.MonkeyPatch, cls, ambient: int, target: int
) -> None:
    state = {"active": ambient}
    exchange_devices: list[int] = []
    barrier_devices: list[int] = []

    @contextmanager
    def _fake_cuda_device(dev):
        ordinal = dev.index if isinstance(dev, torch.device) else int(dev)
        prev = state["active"]
        state["active"] = ordinal
        try:
            yield
        finally:
            state["active"] = prev

    def _gather(local_obj, _group):
        exchange_devices.append(state["active"])
        return [local_obj, ()]

    def _barrier(group=None, device_ids=None):
        del group, device_ids
        barrier_devices.append(state["active"])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["active"])
    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    _patch_close_collectives(monkeypatch, [], gather_fn=_gather, barrier_fn=_barrier)

    ipc = _RecordingIPC(initial_device=ambient)
    buf = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000),
        remote_ptrs=(0x2000,),
        nbytes=4096,
    )
    ch = _make_channel(
        cls,
        ipc=ipc,
        owned_buffers=(buf,),
        device=torch.device("cuda", target),
        exchange_group=object(),
    )

    ch.close()

    assert exchange_devices == [target, target]
    assert barrier_devices == [target, target, target]
    assert state["active"] == ambient
    assert ipc.current_device == ambient


@pytest.mark.parametrize(
    "cls",
    (
        dcp_topk_mod.PCIeDCPTopKOwnerExchange,
        kv_gather_mod.PCIeDCPKVGather,
        sm_allgather_mod.PCIeSmP2PAllGather,
        kv_reconstruct_mod.PCIeDCPKVReconstruct,
    ),
)
@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_from_exchange_group_scopes_torch_cuda_device_for_setup_status_exchange(
    monkeypatch: pytest.MonkeyPatch, cls, ambient: int, target: int
) -> None:
    state = {"active": ambient}
    finish_devices: list[int] = []

    @contextmanager
    def _fake_cuda_device(dev):
        ordinal = dev.index if isinstance(dev, torch.device) else int(dev)
        prev = state["active"]
        state["active"] = ordinal
        try:
            yield
        finally:
            state["active"] = prev

    def _gather(local_obj, _group):
        finish_devices.append(state["active"])
        return [local_obj, ()]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["active"])
    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        "torch.distributed.all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj, obj]),
    )
    monkeypatch.setattr(pcie_oneshot_mod, "_broadcast_gather_object", _gather)
    buf = _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000),
        remote_ptrs=(0x2000,),
        nbytes=4096,
    )
    monkeypatch.setattr(
        pcie_oneshot_mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(lambda *a, **kw: buf),
    )

    def _boom(*_args, **_kwargs):
        raise RuntimeError("ctor boom")

    monkeypatch.setattr(cls, "__init__", _boom)
    ipc = _RecordingIPC(initial_device=ambient)
    dev = torch.device("cuda", target)

    with pytest.raises(RuntimeError, match="ctor boom"):
        if cls is dcp_topk_mod.PCIeDCPTopKOwnerExchange:
            monkeypatch.setattr(dcp_topk_mod, "get_visible_sm_count", lambda _d: 48)
            cls.from_exchange_group(
                exchange_group=object(),
                device=dev,
                max_rows=8,
                topk=4,
                ipc=ipc,
            )
        elif cls is kv_gather_mod.PCIeDCPKVGather:
            monkeypatch.setattr(kv_gather_mod, "get_visible_sm_count", lambda _d: 48)
            cls.from_exchange_group(
                exchange_group=object(),
                device=dev,
                max_rows=8,
                topk=32,
                ipc=ipc,
            )
        elif cls is sm_allgather_mod.PCIeSmP2PAllGather:
            monkeypatch.setattr(sm_allgather_mod, "get_visible_sm_count", lambda _d: 48)
            monkeypatch.setattr(
                sm_allgather_mod,
                "_broadcast_gather_object",
                lambda local, _g: [local, local],
            )
            monkeypatch.setattr(
                sm_allgather_mod,
                "_require_collective_contract",
                lambda **kw: None,
            )
            cls.from_exchange_group(
                exchange_group=object(),
                device=dev,
                max_bytes=4096,
                ipc=ipc,
            )
        else:
            monkeypatch.setattr(
                kv_reconstruct_mod, "get_visible_sm_count", lambda _d: 48
            )
            monkeypatch.setattr(
                kv_reconstruct_mod,
                "_broadcast_gather_object",
                lambda local, _g: [local, local],
            )
            monkeypatch.setattr(
                kv_reconstruct_mod,
                "_require_collective_contract",
                lambda **kw: None,
            )
            cls.from_exchange_group(
                exchange_group=object(),
                device=dev,
                max_shard_bytes=4096,
                ipc=ipc,
            )

    # Initial status exchange + rollback unmap + rollback export free all saw target device.
    assert len(finish_devices) >= 3
    assert finish_devices[-3:] == [target, target, target]
    assert state["active"] == ambient
    assert ipc.current_device == ambient
