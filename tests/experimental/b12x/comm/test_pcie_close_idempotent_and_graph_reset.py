"""Regression tests for idempotent PCIe channel close, barrier safety, and DMA graph reset."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from b12x.comm.pcie import pcie_dcp_kv_gather as kv_gather_mod
from b12x.comm.pcie import pcie_dcp_kv_reconstruct as kv_reconstruct_mod
from b12x.comm.pcie import pcie_dcp_topk as dcp_topk_mod
from b12x.comm.pcie import pcie_dma as pcie_dma_mod
from b12x.comm.pcie import pcie_hierarchical as pcie_hier_mod
from b12x.comm.pcie import pcie_island_rs as pcie_island_mod
from b12x.comm.pcie import pcie_oneshot as pcie_oneshot_mod
from b12x.comm.pcie import pcie_sm_allgather as sm_allgather_mod


@pytest.mark.parametrize(
    "cls",
    [
        dcp_topk_mod.PCIeDCPTopKOwnerExchange,
        kv_gather_mod.PCIeDCPKVGather,
        kv_reconstruct_mod.PCIeDCPKVReconstruct,
        sm_allgather_mod.PCIeSmP2PAllGather,
    ],
)
def test_ipc_channel_subclasses_close_is_idempotent(
    monkeypatch: pytest.MonkeyPatch, cls
) -> None:
    events: list[str] = []

    class _FakeIPC:
        def cudaIpcCloseMemHandle(self, ptr):
            events.append(f"unmap:{ptr}")

        def cudaFree(self, ptr):
            events.append(f"free:{ptr}")

    monkeypatch.setattr(
        pcie_oneshot_mod.dist,
        "barrier",
        lambda group=None, device_ids=None: events.append("barrier"),
    )
    monkeypatch.setattr(
        pcie_oneshot_mod.dist,
        "get_backend",
        lambda group=None: "gloo",
    )
    monkeypatch.setattr(
        pcie_oneshot_mod.torch.cuda,
        "synchronize",
        lambda _dev: events.append("sync"),
    )

    ch = object.__new__(cls)
    shared = SimpleNamespace(remote_ptrs=(0x100, 0x200), local_ptr=0x300)
    ch._init_channel(
        device=torch.device("cpu"),
        exchange_group=object(),
        ipc=_FakeIPC(),
        owned_buffers=(shared,),
        stream_affine=True,
    )
    ch._capture_context_depth = 0
    ch._prepared_launchers = {}
    ch._prepared_dedup_launchers = {}
    ch._prepared_launcher = None
    ch._scratch_views = ()

    ch.close()
    first_events = list(events)
    assert first_events == [
        "barrier",
        "unmap:256",
        "unmap:512",
        "barrier",
        "free:768",
        "barrier",
    ]
    assert ch._coordinated_close_complete is True

    # Repeat close() and close_coordinated() must NOT re-enter dist.barrier().
    ch.close()
    ch.close_coordinated()
    assert events == first_events


@pytest.mark.parametrize(
    ("cls", "has_packet_transport"),
    [
        (pcie_island_mod.PCIeIslandRSAllReduce, True),
        (pcie_hier_mod.PCIeHierarchicalAllReduce, False),
    ],
)
@pytest.mark.parametrize("fail_phase", ["unmap", "free"])
def test_island_and_hierarchical_close_runs_all_barriers_on_ipc_error(
    monkeypatch: pytest.MonkeyPatch,
    cls,
    has_packet_transport: bool,
    fail_phase: str,
) -> None:
    events: list[str] = []

    class _FailingIPC:
        def cudaIpcCloseMemHandle(self, ptr):
            events.append(f"unmap:{ptr}")
            if fail_phase == "unmap" and ptr == 0x100:
                raise RuntimeError("unmap boom")

        def cudaFree(self, ptr):
            events.append(f"free:{ptr}")
            if fail_phase == "free":
                raise RuntimeError("free boom")

    monkeypatch.setattr(
        dist,
        "barrier",
        lambda group=None, device_ids=None: events.append("barrier"),
    )
    monkeypatch.setattr(
        pcie_oneshot_mod,
        "_broadcast_gather_object",
        lambda local_obj, group: [local_obj],
    )

    ch = object.__new__(cls)
    ch._closed = False
    ch.device = torch.device("cpu")
    ch.group = object()
    ch._ipc = _FailingIPC()
    ch._slab_ptrs = (0x100, 0x200)
    ch._remote_ptrs = [0x100, 0x200]
    ch._local_ptr = 0x300
    ch._group_timing_records = None
    if has_packet_transport:
        ch._packet_transport = SimpleNamespace(
            close=lambda: events.append("packet_close")
        )

    expected_msg = "unmap boom" if fail_phase == "unmap" else "free boom"
    with pytest.raises(RuntimeError, match=expected_msg):
        ch.close()

    # The second healthy remote handle (0x200) must still be unmapped when 0x100
    # raises, while exported _local_ptr is retained fail-closed on unmap failure
    # and on cudaFree failure without marking coordinated close complete.
    assert "unmap:256" in events and "unmap:512" in events
    assert ch._coordinated_close_complete is False
    if fail_phase == "unmap":
        assert events.count("barrier") == 1
        assert "free:768" not in events
        assert ch.mapped_peer_count == 1
        assert ch._local_ptr == 0x300
    else:
        assert events.count("barrier") == 2
        assert "free:768" in events
        assert ch._remote_ptrs == []
        assert ch._local_ptr == 0x300
    if has_packet_transport:
        assert "packet_close" in events
        assert ch._packet_transport is None


def test_pcie_dma_close_resets_eager_replay_graphs_before_ipc_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _FakeGraph:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def reset(self) -> None:
            events.append(f"graph_reset:{self._tag}")

    class _FakeIPC:
        def cudaIpcCloseMemHandle(self, ptr):
            events.append(f"unmap:{ptr}")

        def cudaFree(self, ptr):
            events.append(f"free:{ptr}")

    monkeypatch.setattr(
        pcie_dma_mod.torch.cuda,
        "synchronize",
        lambda _dev: events.append("sync"),
    )
    monkeypatch.setattr(
        pcie_dma_mod.dist,
        "barrier",
        lambda group=None, device_ids=None: events.append("barrier"),
    )

    dma = object.__new__(pcie_dma_mod.PCIeDmaAllReduce)
    dma._closed = False
    dma._capture_context_depth = 0
    dma.device = torch.device("cpu")
    dma.group = object()
    dma._ipc = _FakeIPC()
    dma._slab = SimpleNamespace(remote_ptrs=(0x100,), local_ptr=0x200)
    dma._scratch_u8_views = ()
    dma._owned_streams = []
    dma._eager_replays = {
        torch.bfloat16: (
            (None, None, _FakeGraph("bf16_small")),
            (None, None, _FakeGraph("bf16_large")),
        ),
        torch.float16: ((None, None, _FakeGraph("fp16_small")),),
    }

    dma.close()

    assert dma._eager_replays == {}
    assert events == [
        "sync",
        "graph_reset:bf16_small",
        "graph_reset:bf16_large",
        "graph_reset:fp16_small",
        "barrier",
        "unmap:256",
        "barrier",
        "free:512",
        "barrier",
    ]


def test_cudart_library_exposes_cuda_get_device() -> None:
    import ctypes

    from b12x.comm.pcie._cuda_ipc import CudaRTLibrary

    assert any(spec.name == "cudaGetDevice" for spec in CudaRTLibrary._FUNCTIONS)
    stub = object.__new__(CudaRTLibrary)

    def fake_get_device(ptr_arg):
        ptr_arg._obj.value = 3
        return 0

    stub.funcs = {"cudaGetDevice": fake_get_device}
    assert stub.cudaGetDevice() == 3


@pytest.mark.parametrize("fail_on_open", [False, True])
def test_hierarchical_init_uses_coordinated_ipc_setup_and_restores_cuda_device(
    monkeypatch: pytest.MonkeyPatch, fail_on_open: bool
) -> None:
    events: list[object] = []
    current_device = [0]

    class _FakeIPC:
        def cudaGetDevice(self) -> int:
            return current_device[0]

        def cudaSetDevice(self, dev: int) -> None:
            events.append(("set_device", dev))
            current_device[0] = dev

        def cudaMalloc(self, size: int) -> int:
            events.append(("malloc", current_device[0], size))
            return 0x1000

        def cudaMemset(self, ptr: int, value: int, size: int) -> None:
            events.append(("memset", current_device[0], ptr, value, size))

        def cudaStreamSynchronize(self, stream: int = 0) -> None:
            events.append(("stream_sync", current_device[0], stream))

        def cudaIpcGetMemHandleBytes(self, ptr: int) -> bytes:
            events.append(("get_handle", ptr))
            return b"H" * 128

        def cudaIpcOpenMemHandleBytes(self, handle: bytes) -> int:
            events.append(("open_handle", current_device[0]))
            if fail_on_open:
                raise RuntimeError("peer IPC open failed")
            return 0x2000 + len(events)

        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            events.append(("close_handle", current_device[0], ptr))

        def cudaFree(self, ptr: int) -> None:
            events.append(("free", current_device[0], ptr))

    group = object()
    monkeypatch.setattr(pcie_hier_mod.dist, "get_rank", lambda group=None: 1)
    monkeypatch.setattr(pcie_hier_mod.dist, "get_world_size", lambda group=None: 9)
    monkeypatch.setattr(pcie_oneshot_mod.dist, "get_rank", lambda group=None: 1)
    monkeypatch.setattr(pcie_oneshot_mod.dist, "get_world_size", lambda group=None: 9)

    exchange_calls: list[object] = []

    def fake_broadcast_gather(local_obj, exchange_group):
        assert exchange_group is group
        exchange_calls.append(local_obj)
        # 1st call: retained IPC setup gate (all healthy)
        if len(exchange_calls) == 1:
            return [() for _ in range(9)]
        # 2nd call: export-prep statuses (all healthy)
        if len(exchange_calls) == 2:
            return [() for _ in range(9)]
        # 3rd call: handles
        if len(exchange_calls) == 3:
            return [b"H" * 128 for _ in range(9)]
        # 4th call: open statuses (rank 1 failed if fail_on_open else all healthy)
        if len(exchange_calls) == 4:
            statuses = [() for _ in range(9)]
            statuses[1] = local_obj
            return statuses
        # 5th call: failure classification
        if len(exchange_calls) == 5:
            classes = [() for _ in range(9)]
            classes[1] = local_obj
            return classes
        # 6th/7th calls: collective unmap status, then collective free status
        return [() for _ in range(9)]

    monkeypatch.setattr(
        pcie_oneshot_mod, "_broadcast_gather_object", fake_broadcast_gather
    )

    if fail_on_open:
        with pytest.raises(RuntimeError, match="CUDA IPC import open"):
            pcie_hier_mod.PCIeHierarchicalAllReduce(
                exchange_group=group,  # type: ignore[arg-type]
                device=torch.device("cuda:1"),
                max_elements=1024,
                ipc=_FakeIPC(),  # type: ignore[arg-type]
            )
        # Export free only happened AFTER collective unmap coordination (exchange #5),
        # never as an uncoordinated local cudaFree on open failure.
        assert len(exchange_calls) >= 5
        assert ("free", 1, 0x1000) in events
        assert current_device[0] == 0
        assert events[0] == ("set_device", 1)
        assert events[-1] == ("set_device", 0)
    else:
        rt = pcie_hier_mod.PCIeHierarchicalAllReduce(
            exchange_group=group,  # type: ignore[arg-type]
            device=torch.device("cuda:1"),
            max_elements=1024,
            ipc=_FakeIPC(),  # type: ignore[arg-type]
        )
        assert current_device[0] == 0
        assert events[0] == ("set_device", 1)
        assert events[-1] == ("set_device", 0)
        assert rt._local_ptr == 0x1000
        assert len(rt._remote_ptrs) == 1
        assert rt._closed is False


@pytest.mark.parametrize("fail_setup", [False, True])
def test_island_rs_init_restores_cuda_device_and_supports_context_manager(
    monkeypatch: pytest.MonkeyPatch, fail_setup: bool
) -> None:
    events: list[object] = []
    current_device = [0]

    class _FakeIPC:
        def cudaGetDevice(self) -> int:
            return current_device[0]

        def cudaSetDevice(self, dev: int) -> None:
            events.append(("set_device", dev))
            current_device[0] = dev

        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            events.append(("close_handle", current_device[0], ptr))

        def cudaFree(self, ptr: int) -> None:
            events.append(("free", current_device[0], ptr))

    group = object()
    monkeypatch.setattr(pcie_island_mod.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_island_mod.dist, "get_world_size", lambda group=None: 16)
    monkeypatch.setattr(
        pcie_island_mod,
        "_run_collective_preallocation_setup",
        lambda *, owner, exchange_group, setup: setup(),
    )
    monkeypatch.setattr(pcie_island_mod, "get_visible_sm_count", lambda device: 64)

    def fake_all_gather(out, obj, group=None):
        for i in range(len(out)):
            out[i] = obj

    monkeypatch.setattr(pcie_island_mod.dist, "all_gather_object", fake_all_gather)
    monkeypatch.setattr(
        pcie_island_mod.torch.cuda,
        "synchronize",
        lambda dev: events.append(("sync", current_device[0], dev)),
    )
    monkeypatch.setattr(
        pcie_island_mod.dist,
        "barrier",
        lambda group=None, device_ids=None: events.append("barrier"),
    )
    monkeypatch.setattr(
        pcie_oneshot_mod,
        "_broadcast_gather_object",
        lambda local_obj, group: [local_obj],
    )

    def fake_alloc(*args, **kwargs):
        events.append(("alloc", current_device[0]))
        if fail_setup:
            raise RuntimeError("shared buffer boom")
        return SimpleNamespace(
            local_ptr=0x3000,
            remote_ptrs=(0x4000,),
            peer_ptrs=(0x3000, 0x4000),
        )

    monkeypatch.setattr(
        pcie_island_mod.PCIeOneshotAllReduce, "_allocate_shared_buffer", fake_alloc
    )
    monkeypatch.setattr(
        pcie_island_mod,
        "_finish_collective_runtime_setup",
        lambda **kwargs: None,
    )

    if fail_setup:
        with pytest.raises(RuntimeError, match="shared buffer boom"):
            pcie_island_mod.PCIeIslandRSAllReduce(
                exchange_group=group,  # type: ignore[arg-type]
                device=torch.device("cuda:2"),
                max_elements=1024,
                ipc=_FakeIPC(),
            )
        assert current_device[0] == 0
        assert events == [("set_device", 2), ("alloc", 2), ("set_device", 0)]
        return

    with pcie_island_mod.PCIeIslandRSAllReduce(
        exchange_group=group,  # type: ignore[arg-type]
        device=torch.device("cuda:2"),
        max_elements=1024,
        ipc=_FakeIPC(),
    ) as rt:
        assert current_device[0] == 0
        assert rt._closed is False

    # Exiting the context manager ran coordinated close on device 2 and restored device 0.
    assert rt._closed is True
    assert rt._coordinated_close_complete is True
    assert current_device[0] == 0
    assert ("close_handle", 2, 0x4000) in events
    assert ("free", 2, 0x3000) in events

    # __del__ must remain non-blocking and never enter dist.barrier.
    events.clear()
    rt._closed = False
    rt.__del__()
    assert events == []


@pytest.mark.parametrize(
    "cls",
    [
        pcie_hier_mod.PCIeHierarchicalAllReduce,
        pcie_island_mod.PCIeIslandRSAllReduce,
    ],
)
@pytest.mark.parametrize("fail_phase", [None, "unmap", "free"])
def test_hierarchical_and_island_close_binds_and_restores_cuda_device(
    monkeypatch: pytest.MonkeyPatch, cls, fail_phase: str | None
) -> None:
    events: list[object] = []
    current_device = [0]

    class _DeviceTrackingIPC:
        def cudaGetDevice(self) -> int:
            return current_device[0]

        def cudaSetDevice(self, dev: int) -> None:
            events.append(("set_device", dev))
            current_device[0] = dev

        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            events.append(("unmap", current_device[0], ptr))
            if fail_phase == "unmap":
                raise RuntimeError("unmap boom")

        def cudaFree(self, ptr: int) -> None:
            events.append(("free", current_device[0], ptr))
            if fail_phase == "free":
                raise RuntimeError("free boom")

    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda dev: events.append(("sync", current_device[0], dev.index)),
    )
    monkeypatch.setattr(
        dist,
        "barrier",
        lambda group=None, device_ids=None: events.append("barrier"),
    )
    monkeypatch.setattr(
        pcie_oneshot_mod,
        "_broadcast_gather_object",
        lambda local_obj, group: [local_obj],
    )

    ch = object.__new__(cls)
    ch._closed = False
    ch.device = torch.device("cuda:3")
    ch.group = object()
    ch._ipc = _DeviceTrackingIPC()
    ch._slab_ptrs = (0x100, 0x200)
    ch._remote_ptrs = [0x100]
    ch._local_ptr = 0x300
    ch._group_timing_records = None
    ch._packet_transport = None

    if fail_phase is not None:
        with pytest.raises(RuntimeError, match=f"{fail_phase} boom"):
            ch.close()
    else:
        ch.close()

    assert current_device[0] == 0
    assert events[0] == ("set_device", 3)
    assert ("sync", 3, 3) in events
    assert ("unmap", 3, 0x100) in events
    if fail_phase == "unmap":
        assert ("free", 3, 0x300) not in events
        assert events.count("barrier") == 1
        assert ch._local_ptr == 0x300
        assert ch._coordinated_close_complete is False
    elif fail_phase == "free":
        assert ("free", 3, 0x300) in events
        assert events.count("barrier") == 2
        assert ch._local_ptr == 0x300
        assert ch._coordinated_close_complete is False
    else:
        assert ("free", 3, 0x300) in events
        assert events.count("barrier") == 3
        assert ch._local_ptr == 0
        assert ch._coordinated_close_complete is True
