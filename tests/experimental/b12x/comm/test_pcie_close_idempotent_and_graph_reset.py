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

    # All 3 teardown barriers must still run AND the second healthy remote handle
    # (0x200) must still be unmapped before barrier #2 even when 0x100 raises.
    assert events.count("barrier") == 3
    first_barrier = events.index("barrier")
    second_barrier = events.index("barrier", first_barrier + 1)
    assert events[first_barrier + 1 : second_barrier] == ["unmap:256", "unmap:512"]
    assert ch._remote_ptrs == []
    assert ch._local_ptr == 0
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
