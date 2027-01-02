"""CPU lifecycle tests verifying CUDA runtime device bind/restore in PCIe comm runtimes."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie import (
    pcie_dcp_kv_gather,
    pcie_dcp_topk,
    pcie_twoshot,
    pcie_wire_mxfp8,
)
from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer


class _FakeIPC:
    """Track active CUDA runtime device across set/alloc/close/free calls."""

    def __init__(
        self,
        *,
        initial_device: int = 0,
        fail_close: bool = False,
        fail_free: bool = False,
    ) -> None:
        self.current_device = initial_device
        self.fail_close = fail_close
        self.fail_free = fail_free
        self.set_history: list[int] = []
        self.close_devices: list[tuple[int, int]] = []
        self.free_devices: list[tuple[int, int]] = []
        self.alloc_devices: list[int] = []

    def cudaGetDevice(self) -> int:
        return self.current_device

    def cudaSetDevice(self, index: int) -> None:
        self.current_device = int(index)
        self.set_history.append(int(index))

    def cudaMalloc(self, nbytes: int) -> int:
        self.alloc_devices.append(self.current_device)
        return 0x10000 + nbytes

    def cudaIpcCloseMemHandle(self, ptr: int) -> None:
        self.close_devices.append((self.current_device, int(ptr)))
        if self.fail_close:
            raise RuntimeError("mock close failure")

    def cudaFree(self, ptr: int) -> None:
        self.free_devices.append((self.current_device, int(ptr)))
        if self.fail_free:
            raise RuntimeError("mock free failure")


def _shared() -> _OwnedSharedBuffer:
    return _OwnedSharedBuffer(
        local_ptr=0x1000,
        peer_ptrs=(0x1000, 0x2000),
        remote_ptrs=(0x2000,),
        nbytes=4096,
    )


def test_pcie_twoshot_teardown_binds_and_restores_device_even_on_error() -> None:
    ipc = _FakeIPC(initial_device=0, fail_close=True)
    rt = pcie_twoshot.PCIeTwoShotSP.__new__(pcie_twoshot.PCIeTwoShotSP)
    rt.device = torch.device("cuda", 2)
    rt._ipc = ipc
    rt._owned_buffers = [_shared()]
    rt._closed = False
    rt._ipc_imports_closed = False
    rt._ipc_exports_freed = False
    rt._closed_ipc_import_indices = set()

    with pytest.raises(RuntimeError, match="IPC import close"):
        rt._close_ipc_imports_strict()
    assert ipc.close_devices == [(2, 0x2000)]
    assert ipc.current_device == 0

    ipc.fail_close = False
    ipc.fail_free = True
    with pytest.raises(RuntimeError, match="IPC export free"):
        rt._free_ipc_exports_strict()
    assert ipc.close_devices == [(2, 0x2000), (2, 0x2000)]
    assert ipc.free_devices == [(2, 0x1000)]
    assert ipc.current_device == 0


def test_pcie_twoshot_from_exchange_group_restores_caller_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ipc = _FakeIPC(initial_device=0)
    alloc_devices: list[int] = []
    factory_devices: list[int] = []

    monkeypatch.setattr(pcie_twoshot.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_twoshot.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_twoshot, "CudaRTLibrary", lambda: ipc)
    monkeypatch.setattr(pcie_twoshot, "_require_full_grid_residency", lambda **kw: None)
    monkeypatch.setattr(
        pcie_twoshot, "_run_collective_preallocation_setup", lambda **kw: kw["setup"]()
    )
    monkeypatch.setattr(pcie_twoshot, "_require_collective_contract", lambda **kw: None)
    monkeypatch.setattr(
        pcie_twoshot, "_twoshot_resident_block_capacity", lambda dev: 48
    )

    def _fake_alloc(*args, **kwargs):
        alloc_devices.append(ipc.current_device)
        return _shared()

    monkeypatch.setattr(
        pcie_twoshot.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(_fake_alloc),
    )

    def _fake_factory(cls, **kwargs):
        factory_devices.append(ipc.current_device)
        return SimpleNamespace(_owned_buffers=list(kwargs["owned_buffers"]))

    monkeypatch.setattr(
        pcie_twoshot.PCIeTwoShotSP,
        "_from_prepared_factory",
        classmethod(_fake_factory),
    )
    monkeypatch.setattr(
        pcie_twoshot, "_finish_collective_runtime_setup", lambda **kw: None
    )

    pcie_twoshot.PCIeTwoShotSP.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 3),
        max_rows=16,
        row_elems=64,
    )
    assert alloc_devices == [3]
    assert factory_devices == [3]
    assert ipc.current_device == 0


def test_pcie_wire_mxfp8_setup_and_teardown_bind_and_restore_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ipc = _FakeIPC(initial_device=0)
    alloc_devices: list[int] = []

    monkeypatch.setattr(pcie_wire_mxfp8.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_wire_mxfp8.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_wire_mxfp8, "CudaRTLibrary", lambda: ipc)
    monkeypatch.setattr(pcie_wire_mxfp8, "_device_guard", lambda dev: nullcontext())
    monkeypatch.setattr(
        pcie_wire_mxfp8, "_require_full_grid_residency", lambda **kw: None
    )
    monkeypatch.setattr(
        pcie_wire_mxfp8,
        "_run_collective_preallocation_setup",
        lambda **kw: kw["setup"](),
    )
    monkeypatch.setattr(
        pcie_wire_mxfp8, "_require_collective_contract", lambda **kw: None
    )
    monkeypatch.setattr(
        pcie_wire_mxfp8, "_pcie_resident_block_capacity", lambda *a, **kw: 48
    )
    monkeypatch.setattr(
        pcie_wire_mxfp8, "_finish_collective_runtime_setup", lambda **kw: None
    )

    def _fake_alloc(*args, **kwargs):
        alloc_devices.append(ipc.current_device)
        return _shared()

    monkeypatch.setattr(
        pcie_wire_mxfp8.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(_fake_alloc),
    )

    rt = pcie_wire_mxfp8.PCIeWireMxfp8RSAG(
        rank=0,
        world_size=2,
        max_rows=16,
        row_elems=128,
        exchange_group=object(),
        device=torch.device("cuda", 2),
    )
    assert alloc_devices == [2]
    assert ipc.current_device == 0

    ipc.fail_close = True
    with pytest.raises(RuntimeError, match="IPC import close"):
        rt._close_ipc_imports_strict()
    assert ipc.close_devices == [(2, 0x2000)]
    assert ipc.current_device == 0

    ipc.fail_close = False
    rt._free_ipc_exports_strict()
    assert ipc.close_devices == [(2, 0x2000), (2, 0x2000)]
    assert ipc.free_devices == [(2, 0x1000)]
    assert ipc.current_device == 0


def test_pcie_dcp_topk_setup_rollback_and_teardown_restore_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ipc = _FakeIPC(initial_device=0)
    alloc_devices: list[int] = []

    monkeypatch.setattr(pcie_dcp_topk.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_dcp_topk.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_dcp_topk, "get_visible_sm_count", lambda dev: 48)
    monkeypatch.setattr(
        pcie_dcp_topk.dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj, obj]),
    )
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_oneshot._broadcast_gather_object",
        lambda local_obj, group=None: [local_obj, ()],
    )

    def _fake_alloc(*args, **kwargs):
        alloc_devices.append(ipc.current_device)
        return _shared()

    monkeypatch.setattr(
        pcie_dcp_topk.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(_fake_alloc),
    )

    # Trigger rollback inside cls(...) after slab allocation.
    def _boom(*args, **kwargs):
        raise RuntimeError("ctor failed")

    monkeypatch.setattr(pcie_dcp_topk.PCIeDCPTopKOwnerExchange, "__init__", _boom)
    with pytest.raises(RuntimeError, match="ctor failed"):
        pcie_dcp_topk.PCIeDCPTopKOwnerExchange.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 1),
            max_rows=8,
            topk=4,
            ipc=ipc,
        )
    assert alloc_devices == [1]
    assert ipc.close_devices == [(1, 0x2000)]
    assert ipc.free_devices == [(1, 0x1000)]
    assert ipc.current_device == 0

    # Standalone teardown binds self.device and restores caller device.
    ipc2 = _FakeIPC(initial_device=0)
    rt = pcie_dcp_topk.PCIeDCPTopKOwnerExchange.__new__(
        pcie_dcp_topk.PCIeDCPTopKOwnerExchange
    )
    rt.device = torch.device("cuda", 3)
    rt._ipc = ipc2
    rt._owned_buffers = [_shared()]
    rt._closed = False
    rt._ipc_imports_closed = False
    rt._ipc_exports_freed = False
    rt._free_ipc_exports()
    assert ipc2.close_devices == [(3, 0x2000)]
    assert ipc2.free_devices == [(3, 0x1000)]
    assert ipc2.current_device == 0


def test_pcie_dcp_kv_gather_setup_and_rollback_restore_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ipc = _FakeIPC(initial_device=0)
    alloc_devices: list[int] = []

    monkeypatch.setattr(pcie_dcp_kv_gather.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_dcp_kv_gather.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_dcp_kv_gather, "get_visible_sm_count", lambda dev: 48)
    monkeypatch.setattr(
        pcie_dcp_kv_gather.dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj, obj]),
    )
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_oneshot._broadcast_gather_object",
        lambda local_obj, group=None: [local_obj, ()],
    )

    def _fake_alloc(*args, **kwargs):
        alloc_devices.append(ipc.current_device)
        return _shared()

    monkeypatch.setattr(
        pcie_dcp_kv_gather.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(_fake_alloc),
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("kv gather ctor failed")

    monkeypatch.setattr(pcie_dcp_kv_gather.PCIeDCPKVGather, "__init__", _boom)
    with pytest.raises(RuntimeError, match="kv gather ctor failed"):
        pcie_dcp_kv_gather.PCIeDCPKVGather.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 2),
            max_rows=8,
            topk=32,
            ipc=ipc,
        )
    assert alloc_devices == [2]
    assert ipc.close_devices == [(2, 0x2000)]
    assert ipc.free_devices == [(2, 0x1000)]
    assert ipc.current_device == 0
