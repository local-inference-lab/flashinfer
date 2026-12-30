"""CPU lifecycle tests for CUDA runtime device scoping in PCIeTwoShotBF16 and PCIeDCPA2A."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie import pcie_dcp_a2a, pcie_twoshot_bf16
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
        self.fail_set_targets: dict[int, int] = {}
        self.set_history: list[int] = []
        self.close_devices: list[tuple[int, int]] = []
        self.free_devices: list[tuple[int, int]] = []

    def cudaGetDevice(self) -> int:
        return self.current_device

    def cudaSetDevice(self, index: int) -> None:
        idx = int(index)
        self.set_history.append(idx)
        remaining = self.fail_set_targets.get(idx, 0)
        if remaining > 0:
            self.fail_set_targets[idx] = remaining - 1
            raise RuntimeError(f"mock cudaSetDevice({idx}) failure")
        self.current_device = idx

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


def _isolate_cuda_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_kw: None)


def test_pcie_twoshot_bf16_from_exchange_group_restores_device_and_forwards_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_cuda_state(monkeypatch)
    ipc = _FakeIPC(initial_device=0)
    alloc_records: list[tuple[int, torch.device | None]] = []
    finish_records: list[tuple[torch.device | None, BaseException | None]] = []

    monkeypatch.setattr(pcie_twoshot_bf16.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_twoshot_bf16.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        pcie_twoshot_bf16, "_require_full_grid_residency", lambda **kw: None
    )
    monkeypatch.setattr(
        pcie_twoshot_bf16,
        "_run_collective_preallocation_setup",
        lambda **kw: kw["setup"](),
    )
    monkeypatch.setattr(
        pcie_twoshot_bf16, "_require_collective_contract", lambda **kw: None
    )
    monkeypatch.setattr(
        pcie_twoshot_bf16, "_twoshot_resident_block_capacity", lambda dev, **kw: 48
    )

    def _fake_alloc(*args, **kwargs):
        alloc_records.append((ipc.current_device, kwargs.get("device")))
        return _shared()

    monkeypatch.setattr(
        pcie_twoshot_bf16.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(_fake_alloc),
    )

    def _fake_factory(cls, **kwargs):
        return SimpleNamespace(_owned_buffers=list(kwargs["owned_buffers"]))

    monkeypatch.setattr(
        pcie_twoshot_bf16.PCIeTwoShotBF16,
        "_from_prepared_factory",
        classmethod(_fake_factory),
    )

    def _fake_finish(**kwargs):
        finish_records.append((kwargs.get("device"), kwargs.get("local_error")))

    monkeypatch.setattr(
        pcie_twoshot_bf16, "_finish_collective_runtime_setup", _fake_finish
    )

    # 1. Eager path binds GPU 3, forwards device=cuda:3, and restores caller GPU 0.
    pcie_twoshot_bf16.PCIeTwoShotBF16.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 3),
        max_rows=16,
        row_elems=64,
        ipc=ipc,
    )
    assert alloc_records == [(3, torch.device("cuda", 3))]
    assert finish_records == [(torch.device("cuda", 3), None)]
    assert ipc.current_device == 0

    # 2. Lazy path prepare() probes cudaSetDevice(3) and restores caller GPU 0.
    alloc_records.clear()
    finish_records.clear()
    pcie_twoshot_bf16.PCIeTwoShotBF16.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 3),
        max_rows=16,
        row_elems=64,
        ipc=ipc,
        lazy=True,
    )
    assert alloc_records == []
    assert ipc.current_device == 0

    # 3. Restore-time cudaSetDevice(0) failure after allocation still calls _finish_collective_runtime_setup.
    ipc_restore = _FakeIPC(initial_device=0)
    ipc_restore.fail_set_targets[0] = 2  # skip prepare() restore? fail on 2nd restore!
    # Fail restore on the post-alloc exit specifically (2nd call to cudaSetDevice(0)).
    orig_set = ipc_restore.cudaSetDevice
    restore_hits = 0

    def _fail_second_restore(idx: int) -> None:
        nonlocal restore_hits
        if idx == 0:
            restore_hits += 1
            if restore_hits == 2:
                ipc_restore.set_history.append(0)
                raise RuntimeError("post-alloc restore boom")
        orig_set(idx)

    ipc_restore.fail_set_targets.clear()
    ipc_restore.cudaSetDevice = _fail_second_restore  # type: ignore[method-assign]
    finish_records.clear()
    pcie_twoshot_bf16.PCIeTwoShotBF16.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 3),
        max_rows=16,
        row_elems=64,
        ipc=ipc_restore,
    )
    assert len(finish_records) == 1
    assert finish_records[0][0] == torch.device("cuda", 3)
    assert isinstance(finish_records[0][1], RuntimeError)
    assert "post-alloc restore boom" in str(finish_records[0][1])


def test_pcie_twoshot_bf16_ensure_allocated_and_teardown_device_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_cuda_state(monkeypatch)
    ipc = _FakeIPC(initial_device=0)
    alloc_records: list[tuple[int, torch.device | None]] = []
    finish_devices: list[torch.device | None] = []

    monkeypatch.setattr(pcie_twoshot_bf16, "_device_guard", lambda _d: nullcontext())
    monkeypatch.setattr(
        pcie_twoshot_bf16.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(
            lambda *a, **kw: (
                alloc_records.append((ipc.current_device, kw.get("device")))
                or _shared()
            )
        ),
    )
    monkeypatch.setattr(
        pcie_twoshot_bf16,
        "_finish_collective_runtime_setup",
        lambda **kw: finish_devices.append(kw.get("device")),
    )
    orig_empty = torch.empty
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, **kw: orig_empty(shape, dtype=kw.get("dtype")),
    )

    rt = pcie_twoshot_bf16.PCIeTwoShotBF16.__new__(pcie_twoshot_bf16.PCIeTwoShotBF16)
    rt.rank = 0
    rt.world_size = 2
    rt.device = torch.device("cuda", 2)
    rt.exchange_group = object()
    rt._ipc = ipc
    rt._slab_bytes = 4096
    rt._signal_bytes = 64
    rt._slot_bytes = 1024
    rt._pack_stride = 16
    rt._closed = False
    rt._allocated = False
    rt._owned_buffers = []
    rt._closed_ipc_import_indices = set()
    rt._ipc_imports_closed = False
    rt._ipc_exports_freed = False
    rt._coordinated_close_complete = False

    rt.ensure_allocated()
    assert alloc_records == [(2, torch.device("cuda", 2))]
    assert finish_devices == [torch.device("cuda", 2)]
    assert ipc.current_device == 0

    # Teardown binds GPU 2 and restores GPU 0, even on unmap/free/restore failures without double-close/free.
    ipc.fail_set_targets[0] = 1
    with pytest.raises(RuntimeError, match="IPC import close"):
        rt._close_ipc_imports_strict()
    assert ipc.close_devices == [(2, 0x2000)]
    assert (0, 0) in rt._closed_ipc_import_indices
    assert rt._ipc_imports_closed is False

    # Retry unmap skips already-closed 0x2000 (zero double-close) and completes.
    ipc.current_device = 0
    rt._close_ipc_imports_strict()
    assert ipc.close_devices == [(2, 0x2000)]
    assert rt._ipc_imports_closed is True

    # Restore failure after succeeding cudaFree updates _owned_buffers first (zero double-free on retry).
    ipc.fail_set_targets[0] = 1
    with pytest.raises(RuntimeError, match="IPC export free"):
        rt._free_ipc_exports_strict()
    assert ipc.free_devices == [(2, 0x1000)]
    assert rt._owned_buffers == []
    assert rt._ipc_exports_freed is False

    ipc.current_device = 0
    rt._free_ipc_exports_strict()
    assert ipc.free_devices == [(2, 0x1000)]
    assert rt._ipc_exports_freed is True


def test_pcie_dcp_a2a_from_exchange_group_and_teardown_device_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_cuda_state(monkeypatch)
    ipc = _FakeIPC(initial_device=0)
    alloc_records: list[tuple[int, torch.device | None]] = []
    finish_records: list[tuple[torch.device | None, BaseException | None]] = []

    monkeypatch.setattr(pcie_dcp_a2a.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_dcp_a2a.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_dcp_a2a, "_require_full_grid_residency", lambda **kw: None)
    monkeypatch.setattr(
        pcie_dcp_a2a,
        "_run_collective_preallocation_setup",
        lambda **kw: kw["setup"](),
    )
    monkeypatch.setattr(pcie_dcp_a2a, "_require_collective_contract", lambda **kw: None)
    monkeypatch.setattr(pcie_dcp_a2a, "_resident_block_capacity", lambda dev: 48)
    monkeypatch.setattr(
        pcie_dcp_a2a.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(
            lambda *a, **kw: (
                alloc_records.append((ipc.current_device, kw.get("device")))
                or _shared()
            )
        ),
    )

    def _fake_factory(cls, **kwargs):
        rt = SimpleNamespace(_owned_buffers=list(kwargs["owned_buffers"]), _ptr=0)
        return rt, None

    monkeypatch.setattr(
        pcie_dcp_a2a.PCIeDCPA2A, "_from_prepared_factory", classmethod(_fake_factory)
    )
    monkeypatch.setattr(
        pcie_dcp_a2a,
        "_finish_collective_runtime_setup",
        lambda **kw: finish_records.append((kw.get("device"), kw.get("local_error"))),
    )

    pcie_dcp_a2a.PCIeDCPA2A.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 3),
        max_batch_size=4,
        total_heads=8,
        head_dim=64,
        ipc=ipc,
    )
    assert alloc_records == [(3, torch.device("cuda", 3))]
    assert finish_records == [(torch.device("cuda", 3), None)]
    assert ipc.current_device == 0

    # Teardown binds GPU 2, restores GPU 0, and handles entry/restore cudaSetDevice errors cleanly.
    ipc_td = _FakeIPC(initial_device=0)
    dcp = pcie_dcp_a2a.PCIeDCPA2A.__new__(pcie_dcp_a2a.PCIeDCPA2A)
    dcp.device = torch.device("cuda", 2)
    dcp._ipc = ipc_td
    dcp._ptr = 0
    dcp._legacy_ext_module = None
    dcp._owned_buffers = [_shared()]
    dcp._closed = False
    dcp._ipc_imports_closed = False
    dcp._ipc_exports_freed = False
    dcp._closed_ipc_import_indices = set()

    # Entry cudaSetDevice(2) failure leaves imports unclosed for retry.
    ipc_td.fail_set_targets[2] = 1
    with pytest.raises(RuntimeError, match="IPC import close"):
        dcp._close_ipc_imports_strict()
    assert ipc_td.close_devices == []
    assert dcp._ipc_imports_closed is False

    # Restore failure after unmap still marks import closed (no double-close on retry).
    ipc_td.fail_set_targets[0] = 1
    with pytest.raises(RuntimeError, match="IPC import close"):
        dcp._close_ipc_imports_strict()
    assert ipc_td.close_devices == [(2, 0x2000)]
    assert (0, 0) in dcp._closed_ipc_import_indices
    ipc_td.current_device = 0
    dcp._close_ipc_imports_strict()
    assert ipc_td.close_devices == [(2, 0x2000)]
    assert dcp._ipc_imports_closed is True

    # Restore failure after cudaFree commits _owned_buffers=[] before restore (no double-free on retry).
    ipc_td.fail_set_targets[0] = 1
    with pytest.raises(RuntimeError, match="IPC export free"):
        dcp._free_ipc_exports_strict()
    assert ipc_td.free_devices == [(2, 0x1000)]
    assert dcp._owned_buffers == []
    assert dcp._ipc_exports_freed is False
    ipc_td.current_device = 0
    dcp._free_ipc_exports_strict()
    assert ipc_td.free_devices == [(2, 0x1000)]
    assert dcp._ipc_exports_freed is True
