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
    monkeypatch.setattr(
        pcie_oneshot_mod,
        "_broadcast_gather_object",
        lambda local_obj, group: [local_obj],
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
    monkeypatch.setattr(
        pcie_oneshot_mod,
        "_exchange_close_failures",
        lambda local_errors, **kwargs: (local_errors,),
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


def test_pcie_dma_rejects_invalid_sym_ag_fast_mode_before_slab_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pcie_dma_mod.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_dma_mod.dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(
        pcie_dma_mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(
            lambda *a, **kw: pytest.fail(
                "_allocate_shared_buffer must not run for invalid sym_ag_fast_mode"
            )
        ),
    )
    monkeypatch.setattr(
        pcie_dma_mod,
        "_create_high_priority_stream",
        lambda _dev: pytest.fail("stream creation must not run before validation"),
    )

    with pytest.raises(ValueError, match="sym_ag_fast_mode"):
        pcie_dma_mod.PCIeDmaAllReduce(
            exchange_group=object(),  # type: ignore[arg-type]
            device=torch.device("cuda:0"),
            max_bytes=4096,
            ipc=SimpleNamespace(),
            sym_ag_fast_mode=99,
        )


@pytest.mark.parametrize("failure_mode", ["none", "local_stream", "remote_peer"])
def test_pcie_dma_init_coordinates_slab_rollback_and_restores_cuda_device(
    monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    events: list[object] = []
    current_device = [0]
    released_streams: list[int] = []
    stream_counter = [0]

    class _FakeIPC:
        def cudaGetDevice(self) -> int:
            return current_device[0]

        def cudaSetDevice(self, dev: int) -> None:
            events.append(("set_device", dev))
            current_device[0] = dev

        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            events.append(("unmap", current_device[0], ptr))

        def cudaFree(self, ptr: int) -> None:
            events.append(("free", current_device[0], ptr))

    class _FakeStream:
        def __init__(self, sid: int) -> None:
            self.sid = sid

        def _b12x_release(self) -> None:
            released_streams.append(self.sid)

    def fake_create_stream(_dev):
        stream_counter[0] += 1
        if failure_mode == "local_stream" and stream_counter[0] == 2:
            raise RuntimeError("stream OOM")
        return _FakeStream(stream_counter[0])

    orig_empty = torch.empty
    orig_ones = torch.ones
    orig_as_tensor = torch.as_tensor
    group = object()
    monkeypatch.setattr(pcie_dma_mod.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_dma_mod.dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(pcie_oneshot_mod.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_oneshot_mod.dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(pcie_dma_mod, "_load_kernels", lambda _ipc: SimpleNamespace())
    monkeypatch.setattr(
        pcie_dma_mod, "_create_high_priority_stream", fake_create_stream
    )
    monkeypatch.setattr(pcie_dma_mod.torch.cuda, "Event", lambda: SimpleNamespace())
    monkeypatch.setattr(
        pcie_dma_mod.torch,
        "empty",
        lambda *size, **kw: orig_empty(*size, **{**kw, "device": "cpu"}),
    )
    monkeypatch.setattr(
        pcie_dma_mod.torch,
        "ones",
        lambda *size, **kw: orig_ones(*size, **{**kw, "device": "cpu"}),
    )
    monkeypatch.setattr(
        pcie_dma_mod.torch,
        "as_tensor",
        lambda obj, **kw: (
            orig_empty(0, dtype=torch.uint8)
            if isinstance(obj, pcie_dma_mod._ScratchSlabView)
            else orig_as_tensor(obj, **kw)
        ),
    )

    shared = SimpleNamespace(
        local_ptr=0x5000,
        remote_ptrs=(0x6000, 0x7000, 0x8000),
        peer_ptrs=(0x5000, 0x6000, 0x7000, 0x8000),
    )
    monkeypatch.setattr(
        pcie_dma_mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(
            lambda *a, **kw: (events.append(("alloc", current_device[0])) or shared)
        ),
    )

    exchange_calls: list[object] = []

    def fake_broadcast_gather(local_obj, exchange_group):
        assert exchange_group is group
        exchange_calls.append(local_obj)
        # 1st call: setup statuses from _finish_collective_runtime_setup
        if len(exchange_calls) == 1:
            statuses = [() for _ in range(4)]
            statuses[0] = local_obj
            if failure_mode == "remote_peer":
                statuses[2] = ("RuntimeError: peer stream OOM",)
            return statuses
        # 2nd/3rd calls: collective unmap status, then collective free status
        return [() for _ in range(4)]

    monkeypatch.setattr(
        pcie_oneshot_mod, "_broadcast_gather_object", fake_broadcast_gather
    )

    if failure_mode == "none":
        dma = pcie_dma_mod.PCIeDmaAllReduce(
            exchange_group=group,  # type: ignore[arg-type]
            device=torch.device("cuda:2"),
            max_bytes=4096,
            ipc=_FakeIPC(),
        )
        assert current_device[0] == 0
        assert events[0] == ("set_device", 2)
        assert events[-1] == ("set_device", 0)
        assert dma._closed is False
        assert dma._slab is shared
        assert released_streams == []
        return

    with pytest.raises(RuntimeError, match="PCIe DMA all-reduce"):
        pcie_dma_mod.PCIeDmaAllReduce(
            exchange_group=group,  # type: ignore[arg-type]
            device=torch.device("cuda:2"),
            max_bytes=4096,
            ipc=_FakeIPC(),
        )
    # Device was bound to cuda:2 for allocation + rollback and restored to cuda:0.
    assert current_device[0] == 0
    assert events[0] == ("set_device", 2)
    assert events[-1] == ("set_device", 0)
    # All remote IPC handles unmapped before local export freed, on device 2.
    assert ("unmap", 2, 0x6000) in events
    assert ("unmap", 2, 0x7000) in events
    assert ("unmap", 2, 0x8000) in events
    assert ("free", 2, 0x5000) in events
    assert events.index(("unmap", 2, 0x8000)) < events.index(("free", 2, 0x5000))
    # Owned streams created before failure (1 on local_stream, 4 on remote_peer) were destroyed.
    expected_streams = [1] if failure_mode == "local_stream" else [1, 2, 3, 4]
    assert released_streams == expected_streams


@pytest.mark.parametrize("fail_phase", [None, "unmap", "free"])
def test_pcie_dma_close_binds_and_restores_cuda_device_and_coordinates_retries(
    monkeypatch: pytest.MonkeyPatch, fail_phase: str | None
) -> None:
    events: list[object] = []
    current_device = [0]
    fail_active = [fail_phase]

    class _DeviceTrackingIPC:
        def cudaGetDevice(self) -> int:
            return current_device[0]

        def cudaSetDevice(self, dev: int) -> None:
            events.append(("set_device", dev))
            current_device[0] = dev

        def cudaIpcCloseMemHandle(self, ptr: int) -> None:
            events.append(("unmap", current_device[0], ptr))
            if fail_active[0] == "unmap" and ptr == 0x100:
                raise RuntimeError("unmap boom")

        def cudaFree(self, ptr: int) -> None:
            events.append(("free", current_device[0], ptr))
            if fail_active[0] == "free":
                raise RuntimeError("free boom")

    monkeypatch.setattr(
        pcie_dma_mod.torch.cuda,
        "synchronize",
        lambda dev: events.append(("sync", current_device[0], dev.index)),
    )
    monkeypatch.setattr(
        pcie_dma_mod.dist,
        "barrier",
        lambda group=None, device_ids=None: events.append("barrier"),
    )
    monkeypatch.setattr(
        pcie_oneshot_mod,
        "_exchange_close_failures",
        lambda local_errors, **kwargs: (local_errors,),
    )

    dma = object.__new__(pcie_dma_mod.PCIeDmaAllReduce)
    dma._closed = False
    dma._ipc_imports_closed = False
    dma._ipc_exports_freed = False
    dma._coordinated_close_complete = False
    dma._closed_ipc_import_indices = set()
    dma._capture_context_depth = 0
    dma.device = torch.device("cuda:3")
    dma.group = object()
    dma._ipc = _DeviceTrackingIPC()
    dma._slab = SimpleNamespace(remote_ptrs=(0x100, 0x200), local_ptr=0x300)
    dma._flags_base = [0x300, 0x100, 0x200]
    dma._scratch_base = [0x310, 0x110, 0x210]
    dma._send_counters_base = 0x320
    dma._wait_counters_base = 0x330
    dma._wait_done_base = 0x340
    dma._scratch_u8_views = ()
    dma._local_accum = None
    dma._fp8_stage = object()
    dma._const_one = object()
    dma._owned_streams = [
        SimpleNamespace(_b12x_release=lambda: events.append("destroy_stream"))
    ]
    dma._eager_replays = {}

    if fail_phase == "unmap":
        with pytest.raises(RuntimeError, match="unmap boom"):
            dma.close()
        # Caller device restored; export MUST remain retained and unfreed on unmap failure.
        assert current_device[0] == 0
        assert ("unmap", 3, 0x100) in events
        assert ("unmap", 3, 0x200) in events
        assert ("free", 3, 0x300) not in events
        assert dma._slab is not None
        assert dma._coordinated_close_complete is False

        # Retrying close() after transient unmap error skips already-closed 0x200,
        # closes 0x100, frees 0x300, and completes cleanup without leaking.
        fail_active[0] = None
        events.clear()
        dma.close()
        assert current_device[0] == 0
        assert ("unmap", 3, 0x100) in events
        assert ("unmap", 3, 0x200) not in events
        assert ("free", 3, 0x300) in events
    elif fail_phase == "free":
        with pytest.raises(RuntimeError, match="free boom"):
            dma.close()
        assert current_device[0] == 0
        assert ("free", 3, 0x300) in events
        assert dma._slab is not None
        assert dma._ipc_imports_closed is True
        assert dma._coordinated_close_complete is False

        # Retrying close() skips unmap and completes export free.
        fail_active[0] = None
        events.clear()
        dma.close()
        assert current_device[0] == 0
        assert not any(isinstance(e, tuple) and e[0] == "unmap" for e in events)
        assert ("free", 3, 0x300) in events
    else:
        dma.close()
        assert current_device[0] == 0
        assert events[0] == ("set_device", 3)
        assert events[-1] == ("set_device", 0)
        assert ("sync", 3, 3) in events
        assert ("unmap", 3, 0x100) in events
        assert ("unmap", 3, 0x200) in events
        assert ("free", 3, 0x300) in events
        assert events.count("barrier") == 3

    assert "destroy_stream" in events
    assert dma._slab is None
    assert dma._owned_streams == []
    assert dma._send_counters_base == 0
    assert dma._wait_counters_base == 0
    assert dma._wait_done_base == 0
    assert dma._fp8_stage is None
    assert dma._const_one is None
    assert dma._coordinated_close_complete is True


def test_pcie_dma_init_binds_device_for_memop_probe_and_propagates_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_device = [0]
    probe_devices: list[int] = []
    gather_devices: list[int] = []
    created_streams: list[int] = []
    released_streams: list[int] = []
    finish_called = [False]

    class _FakeIPC:
        def cudaGetDevice(self) -> int:
            return current_device[0]

        def cudaSetDevice(self, dev: int) -> None:
            current_device[0] = dev

    orig_empty = torch.empty
    orig_ones = torch.ones
    orig_as_tensor = torch.as_tensor
    monkeypatch.setattr(pcie_dma_mod.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(pcie_dma_mod.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(pcie_dma_mod, "_load_kernels", lambda ipc: SimpleNamespace())
    monkeypatch.setattr(pcie_dma_mod.torch.cuda, "Event", lambda: SimpleNamespace())
    monkeypatch.setattr(
        pcie_dma_mod.torch,
        "empty",
        lambda *size, **kw: orig_empty(*size, **{**kw, "device": "cpu"}),
    )
    monkeypatch.setattr(
        pcie_dma_mod.torch,
        "ones",
        lambda *size, **kw: orig_ones(*size, **{**kw, "device": "cpu"}),
    )
    monkeypatch.setattr(
        pcie_dma_mod.torch,
        "as_tensor",
        lambda obj, **kw: (
            orig_empty(0, dtype=torch.uint8)
            if isinstance(obj, pcie_dma_mod._ScratchSlabView)
            else orig_as_tensor(obj, **kw)
        ),
    )

    def fake_supports_memop(dev_idx: int) -> bool:
        probe_devices.append(current_device[0])
        return True

    def fake_all_gather(out, val, group=None):
        gather_devices.append(current_device[0])
        out[:] = [val, val]

    monkeypatch.setattr(pcie_dma_mod, "supports_stream_mem_ops", fake_supports_memop)
    monkeypatch.setattr(pcie_dma_mod.dist, "all_gather_object", fake_all_gather)
    monkeypatch.setattr(
        pcie_dma_mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(
            lambda *a, **kw: SimpleNamespace(
                local_ptr=0x5000,
                peer_ptrs=(0x5000, 0x6000),
                remote_ptrs=(0x6000,),
            )
        ),
    )

    def fake_stream(device):
        if not created_streams:
            created_streams.append(1)
            return SimpleNamespace(_b12x_release=lambda: released_streams.append(1))
        raise KeyboardInterrupt("sigint")

    monkeypatch.setattr(pcie_dma_mod, "_create_high_priority_stream", fake_stream)
    monkeypatch.setattr(
        pcie_dma_mod,
        "_finish_collective_runtime_setup",
        lambda **kw: finish_called.__setitem__(0, True),
    )

    with pytest.raises(KeyboardInterrupt, match="sigint"):
        pcie_dma_mod.PCIeDmaAllReduce(
            exchange_group=object(),  # type: ignore[arg-type]
            device=torch.device("cuda:2"),
            max_bytes=4096,
            use_memop_sync=True,
            ipc=_FakeIPC(),
        )

    assert probe_devices == [2]
    assert gather_devices == [2]
    assert released_streams == [1]
    assert finish_called[0] is False
    assert current_device[0] == 0


@pytest.mark.parametrize("peer_fail_phase", ["unmap", "free"])
def test_pcie_dma_close_peer_failure_retry_completes_coordinated_protocol(
    monkeypatch: pytest.MonkeyPatch, peer_fail_phase: str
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

        def cudaFree(self, ptr: int) -> None:
            events.append(("free", current_device[0], ptr))

    if peer_fail_phase == "unmap":
        peer_statuses = iter(
            [
                lambda local: [local, ("peer close failed",)],
                lambda local: [local, ()],
                lambda local: [local, ()],
            ]
        )
    else:
        peer_statuses = iter(
            [
                lambda local: [local, ()],
                lambda local: [local, ("peer export free failed",)],
                lambda local: [local, ()],
                lambda local: [local, ()],
            ]
        )

    monkeypatch.setattr(
        pcie_oneshot_mod.torch.cuda,
        "synchronize",
        lambda dev: events.append(("sync", current_device[0], dev.index)),
    )
    monkeypatch.setattr(
        pcie_oneshot_mod.dist,
        "barrier",
        lambda group=None, device_ids=None: events.append(("barrier", device_ids)),
    )
    monkeypatch.setattr(
        pcie_oneshot_mod,
        "_broadcast_gather_object",
        lambda local_status, group: next(peer_statuses)(local_status),
    )

    class _DropTracker:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def __del__(self) -> None:
            events.append(("drop", self._tag))

    dma = object.__new__(pcie_dma_mod.PCIeDmaAllReduce)
    dma._closed = False
    dma._ipc_imports_closed = False
    dma._ipc_exports_freed = False
    dma._coordinated_close_complete = False
    dma._closed_ipc_import_indices = set()
    dma._capture_context_depth = 0
    dma.device = torch.device("cuda:2")
    dma.group = object()
    dma._ipc = _DeviceTrackingIPC()
    dma._slab = SimpleNamespace(remote_ptrs=(0x100, 0x200), local_ptr=0x300)
    dma._flags_base = [0x300, 0x100, 0x200]
    dma._scratch_base = [0x310, 0x110, 0x210]
    dma._send_counters_base = 0x320
    dma._wait_counters_base = 0x330
    dma._wait_done_base = 0x340
    dma._scratch_u8_views = ()
    dma._local_accum = _DropTracker("local_accum")
    dma._fp8_stage = _DropTracker("fp8_stage")
    dma._const_one = _DropTracker("const_one")
    dma._owned_streams = [
        SimpleNamespace(_b12x_release=lambda: events.append("destroy_stream"))
    ]
    dma._eager_replays = {}

    if peer_fail_phase == "unmap":
        with pytest.raises(RuntimeError, match="group rank 1: peer close failed"):
            dma.close()
        assert current_device[0] == 0
        # Even with _eager_replays empty, synchronize MUST precede dropping channel tensors.
        first_sync = events.index(("sync", 2, 2))
        assert first_sync < events.index(("drop", "local_accum"))
        assert first_sync < events.index(("drop", "fp8_stage"))
        assert first_sync < events.index(("drop", "const_one"))
        assert ("free", 2, 0x300) not in events
        assert dma._slab is not None
        assert dma._ipc_imports_closed is True
        assert dma._ipc_exports_freed is False
        assert dma._coordinated_close_complete is False

        events.clear()
        dma.close()
        assert current_device[0] == 0
        assert not any(isinstance(e, tuple) and e[0] == "unmap" for e in events)
        assert ("free", 2, 0x300) in events
        assert events.count(("barrier", [2])) == 3
        assert ("sync", 2, 2) in events
        assert dma._coordinated_close_complete is True
    else:
        with pytest.raises(RuntimeError, match="group rank 1: peer export free failed"):
            dma.close()
        assert current_device[0] == 0
        first_sync = events.index(("sync", 2, 2))
        assert first_sync < events.index(("drop", "local_accum"))
        assert first_sync < events.index(("drop", "fp8_stage"))
        assert first_sync < events.index(("drop", "const_one"))
        assert dma._slab is None
        assert dma._ipc_exports_freed is True
        assert dma._owned_streams == []
        assert dma._coordinated_close_complete is False

        # Locally-freed rank must still enter _coordinated_close_channels on retry
        # and run all 3 barriers so the failing peer never deadlocks.
        events.clear()
        dma.close()
        assert current_device[0] == 0
        assert not any(isinstance(e, tuple) and e[0] == "unmap" for e in events)
        assert not any(isinstance(e, tuple) and e[0] == "free" for e in events)
        assert events.count(("barrier", [2])) == 3
        assert ("sync", 2, 2) in events
        assert dma._coordinated_close_complete is True

        # Once coordinated close completes, subsequent close() calls are no-ops.
        events_after_complete = list(events)
        dma.close()
        assert events == events_after_complete
