"""CPU lifecycle tests verifying CUDA runtime device bind/restore in pcie_oneshot."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie import pcie_oneshot
from b12x.comm.pcie.pcie_oneshot import (
    _OwnedSharedBuffer,
    _RETAINED_FAILED_IPC_EXPORTS,
    _retain_failed_ipc_setup,
)


class _FakeIPC:
    """Track active CUDA runtime device across set/close/free calls."""

    def __init__(
        self,
        *,
        initial_device: int = 0,
        fail_close: bool = False,
        fail_free: bool = False,
        fail_set_device_on: set[int] | None = None,
    ) -> None:
        self.current_device = initial_device
        self.fail_close = fail_close
        self.fail_free = fail_free
        self.fail_set_device_on = set(fail_set_device_on or ())
        self.set_devices: list[int] = []
        self.close_devices: list[tuple[int, int]] = []
        self.free_devices: list[tuple[int, int]] = []

    def cudaGetDevice(self) -> int:
        return self.current_device

    def cudaSetDevice(self, index: int) -> None:
        idx = int(index)
        self.set_devices.append(idx)
        if idx in self.fail_set_device_on:
            raise RuntimeError(f"mock setDevice({idx}) failure")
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


def test_oneshot_teardown_binds_and_restores_device_even_on_error() -> None:
    ipc = _FakeIPC(initial_device=0, fail_close=True)
    rt = pcie_oneshot.PCIeOneshotAllReduce.__new__(pcie_oneshot.PCIeOneshotAllReduce)
    rt.device = torch.device("cuda", 3)
    rt._ipc = ipc
    rt._ptr = 0
    rt._owned_buffers = [_shared()]
    rt._registered_input_ptrs = {}
    rt._closed = False
    rt._ipc_imports_closed = False
    rt._ipc_exports_freed = False
    rt._closed_ipc_import_indices = set()

    with pytest.raises(RuntimeError, match="IPC import close"):
        rt._close_ipc_imports_strict()
    assert ipc.close_devices == [(3, 0x2000)]
    assert ipc.current_device == 0

    ipc.fail_close = False
    ipc.fail_free = True
    with pytest.raises(RuntimeError, match="IPC export free"):
        rt._free_ipc_exports_strict()
    assert ipc.close_devices == [(3, 0x2000), (3, 0x2000)]
    assert ipc.free_devices == [(3, 0x1000)]
    assert ipc.current_device == 0


def test_retryable_ipc_export_infers_device_and_restores_caller_device() -> None:
    ipc = _FakeIPC(initial_device=2)
    retained = _retain_failed_ipc_setup(
        ipc=ipc,
        local_ptr=0x1000,
        exchange_group=None,  # type: ignore[arg-type]
        owner="test",
        phase="rollback",
        remote_ptrs=(0x2000,),
        state="unmap",
    )
    try:
        # Caller switches to device 0 before retrying cleanup.
        ipc.current_device = 0
        retained.retry()
        assert ipc.close_devices == [(2, 0x2000)]
        assert ipc.free_devices == [(2, 0x1000)]
        assert ipc.current_device == 0
    finally:
        _RETAINED_FAILED_IPC_EXPORTS.pop(retained.key, None)


def test_oneshot_from_exchange_group_binds_during_alloc_and_restores_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ipc = _FakeIPC(initial_device=0)
    ext_load_devices: list[int] = []
    alloc_devices: list[int] = []
    factory_devices: list[int] = []

    monkeypatch.setattr(pcie_oneshot.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_oneshot.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_oneshot, "CudaRTLibrary", lambda: ipc)
    monkeypatch.setattr(pcie_oneshot, "_require_full_grid_residency", lambda **kw: None)
    monkeypatch.setattr(
        pcie_oneshot, "_payload_ready_capability", lambda **kw: (False, 36)
    )
    monkeypatch.setattr(
        pcie_oneshot, "_run_collective_preallocation_setup", lambda **kw: kw["setup"]()
    )
    monkeypatch.setattr(pcie_oneshot, "_require_collective_contract", lambda **kw: None)

    def _fake_load_ext():
        ext_load_devices.append(ipc.current_device)
        return SimpleNamespace(meta_size=lambda: 256, dispose=lambda ptr: None)

    monkeypatch.setattr(pcie_oneshot, "_load_extension", _fake_load_ext)

    def _fake_alloc(*args, **kwargs):
        alloc_devices.append(ipc.current_device)
        return SimpleNamespace(
            owned_buffer=_shared(),
            signal_ptrs=(0x1000, 0x2000),
            eager0_ptrs=(0x1100, 0x2100),
            eager1_ptrs=(0x1200, 0x2200),
        )

    monkeypatch.setattr(
        pcie_oneshot.PCIeOneshotAllReduce,
        "_allocate_eager_channel_buffers",
        staticmethod(_fake_alloc),
    )

    def _fake_factory(cls, **kwargs):
        factory_devices.append(ipc.current_device)
        return SimpleNamespace(
            _owned_buffers=list(kwargs["owned_buffers"]), _ptr=0
        ), None

    monkeypatch.setattr(
        pcie_oneshot.PCIeOneshotAllReduce,
        "_from_prepared_factory",
        classmethod(_fake_factory),
    )
    monkeypatch.setattr(
        pcie_oneshot, "_finish_collective_runtime_setup", lambda **kw: None
    )

    pcie_oneshot.PCIeOneshotAllReduce.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 2),
        eager_buffer_bytes=4096,
        max_size=4096,
    )
    assert ext_load_devices == [2]
    assert alloc_devices == [2]
    assert factory_devices == [2]
    assert ipc.current_device == 0


def test_oneshot_pool_init_and_new_channel_restore_caller_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ipc = _FakeIPC(initial_device=0)
    ext_load_devices: list[int] = []
    alloc_devices: list[int] = []
    alloc_device_args: list[object] = []
    finish_device_args: list[object] = []

    monkeypatch.setattr(pcie_oneshot.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_oneshot.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_oneshot, "CudaRTLibrary", lambda: ipc)
    monkeypatch.setattr(pcie_oneshot, "_require_full_grid_residency", lambda **kw: None)
    monkeypatch.setattr(
        pcie_oneshot, "_payload_ready_capability", lambda **kw: (False, 36)
    )
    monkeypatch.setattr(
        pcie_oneshot, "_run_collective_preallocation_setup", lambda **kw: kw["setup"]()
    )
    monkeypatch.setattr(pcie_oneshot, "_require_collective_contract", lambda **kw: None)

    def _fake_load_ext():
        ext_load_devices.append(ipc.current_device)
        return SimpleNamespace(meta_size=lambda: 256, dispose=lambda ptr: None)

    monkeypatch.setattr(pcie_oneshot, "_load_extension", _fake_load_ext)

    pool = pcie_oneshot.PCIeOneshotAllReducePool(
        rank=0,
        world_size=2,
        device=torch.device("cuda", 1),
        exchange_group=object(),
        eager_buffer_bytes=4096,
        max_size=4096,
        single_channel=False,
    )
    assert ext_load_devices == [1]
    assert ipc.current_device == 0

    def _fake_alloc(*args, **kwargs):
        alloc_devices.append(ipc.current_device)
        alloc_device_args.append(kwargs.get("device"))
        return SimpleNamespace(
            owned_buffer=_shared(),
            signal_ptrs=(0x1000, 0x2000),
            eager0_ptrs=(0x1100, 0x2100),
            eager1_ptrs=(0x1200, 0x2200),
        )

    monkeypatch.setattr(
        pcie_oneshot.PCIeOneshotAllReduce,
        "_allocate_eager_channel_buffers",
        staticmethod(_fake_alloc),
    )
    monkeypatch.setattr(
        pcie_oneshot.PCIeOneshotAllReduce,
        "_from_prepared_factory",
        classmethod(
            lambda cls, **kw: (
                SimpleNamespace(
                    _owned_buffers=list(kw["owned_buffers"]),
                    _ptr=0,
                    _bind_stream_key=lambda k: None,
                ),
                None,
            )
        ),
    )
    monkeypatch.setattr(
        pcie_oneshot,
        "_finish_collective_runtime_setup",
        lambda **kw: finish_device_args.append(kw.get("device")),
    )

    pool._new_channel(None)
    assert alloc_devices == [1]
    assert alloc_device_args == [torch.device("cuda", 1)]
    assert finish_device_args == [torch.device("cuda", 1)]
    assert ipc.current_device == 0


@pytest.mark.parametrize("fail_phase", ["unmap", "free"])
def test_abort_collective_ipc_setup_retains_explicit_device(
    monkeypatch: pytest.MonkeyPatch, fail_phase: str
) -> None:
    ipc = _FakeIPC(
        initial_device=0,
        fail_close=(fail_phase == "unmap"),
        fail_free=(fail_phase == "free"),
    )
    monkeypatch.setattr(
        pcie_oneshot,
        "_exchange_setup_failures",
        lambda local_error, **kw: (
            (f"{type(local_error).__name__}: {local_error}" if local_error else None),
            None,
        ),
    )

    with pytest.raises(RuntimeError) as exc_info:
        pcie_oneshot._abort_collective_ipc_setup(
            owner="PCIe oneshot",
            setup_phase="native initialization",
            setup_statuses=("rank 0 boom", None),
            exchange_group=object(),  # type: ignore[arg-type]
            ipc=ipc,  # type: ignore[arg-type]
            local_ptr=0x1000,
            remote_ptrs=(0x2000,),
            local_error=RuntimeError("init boom"),
            device=torch.device("cuda", 2),
        )

    retained = exc_info.value.retryable_setup  # type: ignore[attr-defined]
    try:
        # Caller device was restored to 0, yet retained setup MUST record cuda:2.
        assert ipc.current_device == 0
        assert retained.device == torch.device("cuda", 2)

        ipc.fail_close = False
        ipc.fail_free = False
        ipc.close_devices.clear()
        ipc.free_devices.clear()
        retained.retry()
        if fail_phase == "unmap":
            assert ipc.close_devices == [(2, 0x2000)]
        else:
            assert ipc.close_devices == []
        assert ipc.free_devices == [(2, 0x1000)]
        assert ipc.current_device == 0
    finally:
        _RETAINED_FAILED_IPC_EXPORTS.pop(retained.key, None)


def test_allocate_shared_buffer_threads_device_without_cuda_get_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _WriteOnlyDeviceIPC:
        def __init__(self) -> None:
            self.set_devices: list[int] = []
            self.malloc_devices: list[int] = []
            self.free_devices: list[int] = []
            self.current_device = 0
            self.fail_free = True

        def cudaSetDevice(self, index: int) -> None:
            self.current_device = int(index)
            self.set_devices.append(self.current_device)

        def cudaMalloc(self, nbytes: int) -> int:
            self.malloc_devices.append(self.current_device)
            return 0x4000

        def cudaMemset(self, ptr: int, val: int, nbytes: int) -> None:
            return None

        def cudaStreamSynchronize(self, stream: int) -> None:
            return None

        def cudaIpcGetMemHandleBytes(self, ptr: int) -> bytes:
            return b"handle"

        def cudaFree(self, ptr: int) -> None:
            self.free_devices.append(self.current_device)
            if self.fail_free:
                raise RuntimeError("mock free failure")

    ipc = _WriteOnlyDeviceIPC()
    group = object()
    monkeypatch.setattr(pcie_oneshot.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_oneshot.dist, "get_rank", lambda group=None: 0)
    statuses = iter(
        [
            (None, None),  # retained CUDA IPC setup gate
            (None, "peer alloc failed"),
            ("RuntimeError: mock free failure", None),
            (None, None),  # retry export free
        ]
    )
    monkeypatch.setattr(
        pcie_oneshot,
        "_exchange_setup_failures",
        lambda local_error, **kw: next(statuses),
    )

    with pytest.raises(RuntimeError, match="export preparation rollback") as exc_info:
        pcie_oneshot.PCIeOneshotAllReduce._allocate_shared_buffer(
            group,  # type: ignore[arg-type]
            4096,
            zero_fill=True,
            ipc=ipc,  # type: ignore[arg-type]
            device=torch.device("cuda", 2),
        )

    retained = exc_info.value.retryable_setup  # type: ignore[attr-defined]
    try:
        assert ipc.malloc_devices == [2]
        assert ipc.free_devices == [2]
        assert retained.device == torch.device("cuda", 2)

        ipc.fail_free = False
        ipc.current_device = 0
        retained.retry()
        assert ipc.free_devices == [2, 2]
    finally:
        _RETAINED_FAILED_IPC_EXPORTS.pop(retained.key, None)


def test_collective_rollback_retry_and_strict_free_survive_set_device_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Entry cudaSetDevice error during _abort_collective_ipc_setup must still
    # reach _exchange_setup_failures (no peer deadlock) and retain all handles.
    ipc_entry_fail = _FakeIPC(initial_device=0, fail_set_device_on={2})
    exchanged_phases: list[tuple[str, bool]] = []

    def _record_exchange(local_error, *, phase: str, **kw):
        exchanged_phases.append((phase, local_error is not None))
        return (
            f"{type(local_error).__name__}: {local_error}" if local_error else None,
            None,
        )

    monkeypatch.setattr(pcie_oneshot, "_exchange_setup_failures", _record_exchange)

    with pytest.raises(RuntimeError) as exc_info:
        pcie_oneshot._abort_collective_ipc_setup(
            owner="PCIe oneshot",
            setup_phase="native initialization",
            setup_statuses=("init failed", None),
            exchange_group=object(),  # type: ignore[arg-type]
            ipc=ipc_entry_fail,  # type: ignore[arg-type]
            local_ptr=0x1000,
            remote_ptrs=(0x2000, 0x3000),
            local_error=RuntimeError("init failed"),
            device=torch.device("cuda", 2),
        )
    retained = exc_info.value.retryable_setup  # type: ignore[attr-defined]
    try:
        assert exchanged_phases == [("native initialization rollback unmap", True)]
        assert retained.remote_ptrs == [0x2000, 0x3000]
        assert retained.local_ptr == 0x1000
        assert retained.device == torch.device("cuda", 2)
    finally:
        _RETAINED_FAILED_IPC_EXPORTS.pop(retained.key, None)

    # 2. Exit restore cudaSetDevice error in _RetryableIPCExport.retry() must
    # still reach _exchange_setup_failures and never double-close or double-free.
    ipc_exit_fail = _FakeIPC(initial_device=0, fail_set_device_on={0})
    exchanged_phases.clear()
    retained_retry = _retain_failed_ipc_setup(
        ipc=ipc_exit_fail,  # type: ignore[arg-type]
        local_ptr=0x1000,
        exchange_group=object(),  # type: ignore[arg-type]
        owner="PCIe oneshot",
        phase="rollback",
        remote_ptrs=(0x2000,),
        state="unmap",
        device=torch.device("cuda", 2),
    )
    try:
        with pytest.raises(RuntimeError, match="retry unmap"):
            retained_retry.retry()
        assert exchanged_phases == [("rollback retry unmap", True)]
        assert ipc_exit_fail.close_devices == [(2, 0x2000)]
        assert retained_retry.remote_ptrs == []

        # Retry advances to free; exit restore fails after cudaFree succeeds,
        # clearing local_ptr so a subsequent retry never double-frees.
        exchanged_phases.clear()
        ipc_exit_fail.current_device = 0
        with pytest.raises(RuntimeError, match="retry export free"):
            retained_retry.retry()
        assert exchanged_phases == [
            ("rollback retry unmap", False),
            ("rollback retry export free", True),
        ]
        assert ipc_exit_fail.close_devices == [(2, 0x2000)]
        assert ipc_exit_fail.free_devices == [(2, 0x1000)]
        assert retained_retry.local_ptr == 0

        # Final retry succeeds cleanly without repeating cudaIpcCloseMemHandle/cudaFree.
        ipc_exit_fail.fail_set_device_on.clear()
        retained_retry.retry()
        assert ipc_exit_fail.close_devices == [(2, 0x2000)]
        assert ipc_exit_fail.free_devices == [(2, 0x1000)]
    finally:
        _RETAINED_FAILED_IPC_EXPORTS.pop(retained_retry.key, None)

    # 3. Exit restore cudaSetDevice error in _free_ipc_exports_strict() must
    # commit _owned_buffers=[] so retry never double-frees.
    ipc_strict = _FakeIPC(initial_device=0, fail_set_device_on={0})
    rt = pcie_oneshot.PCIeOneshotAllReduce.__new__(pcie_oneshot.PCIeOneshotAllReduce)
    rt.device = torch.device("cuda", 3)
    rt._ipc = ipc_strict
    rt._ptr = 0
    rt._owned_buffers = [_shared()]
    rt._registered_input_ptrs = {}
    rt._closed = False
    rt._ipc_imports_closed = True
    rt._ipc_exports_freed = False
    rt._closed_ipc_import_indices = {(0, 0)}

    with pytest.raises(RuntimeError, match="IPC export free"):
        rt._free_ipc_exports_strict()
    assert ipc_strict.free_devices == [(3, 0x1000)]
    assert rt._owned_buffers == []
    assert rt._ipc_exports_freed is False

    ipc_strict.fail_set_device_on.clear()
    rt._free_ipc_exports_strict()
    assert ipc_strict.free_devices == [(3, 0x1000)]
    assert rt._ipc_exports_freed is True
