# SPDX-License-Identifier: Apache-2.0
"""CPU-simulated multi-GPU and SM-partition residency tests for ClusterMhcAllReducePostYNorm."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import cuda.bindings.driver as cu
import pytest
import torch

from b12x.norm.mhc import _split_lagged


class _TwoGpuOccupancyStub:
    """Simulated two-GPU driver stub (ambient GPU 0, target GPU 1) for occupancy queries."""

    STREAMS = {0: 0xAAA0, 1: 0xBBB1}

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        potential: int = 4,
        active_clusters: int = 42,
        blocks_per_sm: int = 1,
        occ_status=cu.CUresult.CUDA_SUCCESS,
    ) -> None:
        self.active = 0
        self.events: list[tuple[str, int, int | None]] = []

        @contextmanager
        def _fake_device(dev):
            prev = self.active
            if isinstance(dev, torch.device):
                target = 0 if dev.index is None else int(dev.index)
            else:
                target = int(dev)
            self.active = target
            try:
                yield
            finally:
                self.active = prev

        def _fake_current_stream(dev=None):
            if dev is None:
                ordinal = self.active
            elif isinstance(dev, torch.device):
                ordinal = self.active if dev.index is None else int(dev.index)
            elif isinstance(dev, str):
                parsed = torch.device(dev)
                ordinal = self.active if parsed.index is None else int(parsed.index)
            else:
                ordinal = int(dev)
            return SimpleNamespace(cuda_stream=self.STREAMS[ordinal])

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)
        monkeypatch.setattr(torch.cuda, "current_stream", _fake_current_stream)
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda _dev=None: (12, 0)
        )
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev=None: SimpleNamespace(multi_processor_count=170),
        )
        monkeypatch.setattr(
            _split_lagged, "_stream_green_ctx_sm_count", lambda *_a, **_kw: None
        )

        def _get_kernel(_lib, _name):
            self.events.append(("cuLibraryGetKernel", self.active, None))
            return (cu.CUresult.CUDA_SUCCESS, object())

        def _get_func(_k):
            self.events.append(("cuKernelGetFunction", self.active, None))
            return (cu.CUresult.CUDA_SUCCESS, object())

        def _max_pot(_fn, cfg):
            self.events.append(
                ("cuOccupancyMaxPotentialClusterSize", self.active, int(cfg.hStream))
            )
            return (cu.CUresult.CUDA_SUCCESS, potential)

        def _max_act(_fn, cfg):
            self.events.append(
                ("cuOccupancyMaxActiveClusters", self.active, int(cfg.hStream))
            )
            return (cu.CUresult.CUDA_SUCCESS, active_clusters)

        def _max_blk(_fn, _threads, _smem):
            self.events.append(
                ("cuOccupancyMaxActiveBlocksPerMultiprocessor", self.active, None)
            )
            return (occ_status, blocks_per_sm)

        monkeypatch.setattr(cu, "cuLibraryGetKernel", _get_kernel)
        monkeypatch.setattr(cu, "cuKernelGetFunction", _get_func)
        monkeypatch.setattr(cu, "cuOccupancyMaxPotentialClusterSize", _max_pot)
        monkeypatch.setattr(cu, "cuOccupancyMaxActiveClusters", _max_act)
        monkeypatch.setattr(cu, "cuOccupancyMaxActiveBlocksPerMultiprocessor", _max_blk)


def _fake_compiled_raw():
    return SimpleNamespace(_executable=SimpleNamespace(kernel_info=("k",), library=1))


def test_query_cluster_allreduce_clamps_by_sm_count_and_scopes_device_and_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cluster residency must respect sm_count partitions, target device, and hStream."""
    stub = _TwoGpuOccupancyStub(
        monkeypatch, potential=4, active_clusters=42, blocks_per_sm=1
    )
    raw = _fake_compiled_raw()

    # 36 active SMs with cluster_size=4 and 1 block/SM can host at most 9 clusters,
    # even when cuOccupancyMaxActiveClusters reports 42 on the full 170-SM GPU.
    cap = _split_lagged._query_cluster_allreduce_max_resident_rows(
        raw,
        threads=256,
        cluster_size=4,
        sm_count=36,
        device=torch.device("cuda", 1),
        stream=0xCCC9,
    )
    assert cap == 9
    assert stub.active == 0
    assert stub.events == [
        ("cuLibraryGetKernel", 1, None),
        ("cuKernelGetFunction", 1, None),
        ("cuOccupancyMaxPotentialClusterSize", 1, 0xCCC9),
        ("cuOccupancyMaxActiveClusters", 1, 0xCCC9),
        ("cuOccupancyMaxActiveBlocksPerMultiprocessor", 1, None),
    ]

    # When stream is None, hStream resolves against target device 1's current stream.
    stub.events.clear()
    cap_default_stream = _split_lagged._query_cluster_allreduce_max_resident_rows(
        raw,
        threads=256,
        cluster_size=4,
        sm_count=36,
        device=torch.device("cuda", 1),
    )
    assert cap_default_stream == 9
    assert stub.events[2] == ("cuOccupancyMaxPotentialClusterSize", 1, 0xBBB1)
    assert stub.events[3] == ("cuOccupancyMaxActiveClusters", 1, 0xBBB1)

    # cs=1 also runs inside target device 1's context.
    stub.events.clear()
    cap_cs1 = _split_lagged._query_cluster_allreduce_max_resident_rows(
        raw,
        threads=256,
        cluster_size=1,
        sm_count=36,
        device=torch.device("cuda", 1),
    )
    assert cap_cs1 == 36
    assert stub.events == [
        ("cuLibraryGetKernel", 1, None),
        ("cuKernelGetFunction", 1, None),
        ("cuOccupancyMaxActiveBlocksPerMultiprocessor", 1, None),
    ]


def test_query_cluster_allreduce_fails_closed_on_occupancy_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _TwoGpuOccupancyStub(
        monkeypatch,
        potential=4,
        active_clusters=42,
        blocks_per_sm=0,
        occ_status=cu.CUresult.CUDA_ERROR_INVALID_VALUE,
    )
    cap = _split_lagged._query_cluster_allreduce_max_resident_rows(
        _fake_compiled_raw(),
        threads=256,
        cluster_size=4,
        sm_count=36,
        device=torch.device("cuda", 1),
    )
    assert cap == 0


def test_supports_cluster_allreduce_rejects_oversubscribed_partition_with_compiled_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partitioned available_sms=36 must reject cluster_size=4 grids > 9 rows on compiled kernels."""
    stub = _TwoGpuOccupancyStub(
        monkeypatch, potential=4, active_clusters=42, blocks_per_sm=1
    )
    raw = _fake_compiled_raw()
    dev1 = torch.device("cuda", 1)

    # Direct compiled_kernel path
    assert not _split_lagged.supports_cluster_allreduce_post_y_norm(
        dev1,
        16,
        5120,
        torch.bfloat16,
        4,
        cluster_size=4,
        compiled_kernel=raw,
        available_sms=36,
        stream=0xDDD7,
    )
    assert stub.active == 0
    assert all(active == 1 for _, active, _ in stub.events)
    assert ("cuOccupancyMaxActiveClusters", 1, 0xDDD7) in stub.events

    assert _split_lagged.supports_cluster_allreduce_post_y_norm(
        dev1,
        9,
        5120,
        torch.bfloat16,
        4,
        cluster_size=4,
        compiled_kernel=raw,
        available_sms=36,
        stream=0xDDD7,
    )

    # Compiled runner with _b12x_compiled_by_spec + full-device cached _b12x_max_resident_rows
    runner = SimpleNamespace(
        _b12x_compiled_by_spec={(4, "oneshot"): raw, (4, "rsag"): raw},
        _b12x_max_resident_rows={(4, "oneshot"): 42, (4, "rsag"): 42},
    )
    stub.events.clear()
    assert not _split_lagged.supports_cluster_allreduce_post_y_norm(
        dev1,
        16,
        5120,
        torch.bfloat16,
        4,
        cluster_size=4,
        compiled_kernel=runner,
        available_sms=36,
        stream=0xEEE5,
    )
    assert stub.active == 0
    assert all(active == 1 for _, active, _ in stub.events)
    assert ("cuOccupancyMaxActiveClusters", 1, 0xEEE5) in stub.events

    assert _split_lagged.supports_cluster_allreduce_post_y_norm(
        dev1,
        9,
        5120,
        torch.bfloat16,
        4,
        cluster_size=4,
        compiled_kernel=runner,
        available_sms=36,
        stream=0xEEE5,
    )
