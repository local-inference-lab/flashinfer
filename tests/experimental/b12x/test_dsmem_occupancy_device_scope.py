# SPDX-License-Identifier: Apache-2.0
"""CPU-simulated multi-GPU and cache-key isolation tests for b12x._lib.utils.dsmem occupancy."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import cuda.bindings.driver as cu
import pytest
import torch

from b12x._lib.utils import dsmem


class _TwoGpuDsmemHarness:
    STREAMS = {0: 0xAAA0, 1: 0xBBB1}

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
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

        monkeypatch.setattr(dsmem, "_occupancy_query_prohibited", lambda: False)
        monkeypatch.setattr(dsmem, "_driver_prohibited", lambda: False)
        monkeypatch.setattr(dsmem, "_CLUSTER_OCCUPANCY_CACHE", {})
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)
        monkeypatch.setattr(torch.cuda, "current_stream", _fake_current_stream)


def test_query_cluster_occupancy_scopes_function_and_occupancy_to_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _TwoGpuDsmemHarness(monkeypatch)
    fake_raw = SimpleNamespace(
        _executable=SimpleNamespace(kernel_info=("k",), library=1)
    )

    def _resolve_fn(_raw):
        harness.events.append(("_resolve_cu_function", harness.active, None))
        return object()

    def _max_pot(_fn, cfg):
        harness.events.append(
            ("cuOccupancyMaxPotentialClusterSize", harness.active, int(cfg.hStream))
        )
        return (cu.CUresult.CUDA_SUCCESS, 4)

    def _max_act(_fn, cfg):
        harness.events.append(
            ("cuOccupancyMaxActiveClusters", harness.active, int(cfg.hStream))
        )
        return (cu.CUresult.CUDA_SUCCESS, 12)

    monkeypatch.setattr(dsmem, "_resolve_cu_function", _resolve_fn)
    monkeypatch.setattr(cu, "cuOccupancyMaxPotentialClusterSize", _max_pot)
    monkeypatch.setattr(cu, "cuOccupancyMaxActiveClusters", _max_act)

    pot, act = dsmem.query_cluster_occupancy(
        fake_raw,
        grid_x=8,
        cluster_size=4,
        threads_per_block=128,
        dynamic_smem_bytes=2048,
        ordinal=1,
    )
    assert (pot, act) == (4, 12)
    assert harness.active == 0
    assert harness.events == [
        ("_resolve_cu_function", 1, None),
        ("cuOccupancyMaxPotentialClusterSize", 1, 0xBBB1),
        ("cuOccupancyMaxActiveClusters", 1, 0xBBB1),
    ]


@pytest.mark.parametrize(
    "bad_ordinal",
    ["cpu", torch.device("cpu"), "meta", torch.device("meta"), -1, True, False],
)
def test_dsmem_occupancy_fails_closed_on_invalid_or_non_cuda_ordinal(
    bad_ordinal: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _TwoGpuDsmemHarness(monkeypatch)
    called: list[object] = []

    def _record_resolve(raw):
        called.append(raw)
        return object()

    monkeypatch.setattr(dsmem, "_resolve_cu_function", _record_resolve)
    raw = SimpleNamespace(__b12x_programs__=("prog-key",))
    launcher = SimpleNamespace(__b12x_dependencies__=(raw,))

    assert dsmem.query_cluster_occupancy(
        raw,
        grid_x=8,
        cluster_size=4,
        threads_per_block=128,
        ordinal=bad_ordinal,
    ) == (0, 0)
    assert called == []
    assert (
        dsmem.validate_launcher_dsmem_cluster(
            launcher,
            grid_x=8,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2048,
            require_single_wave=True,
            ordinal=bad_ordinal,
        )
        is False
    )
    assert called == []


def test_validate_launcher_dsmem_cluster_isolates_cache_by_ordinal_and_none_green_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _TwoGpuDsmemHarness(monkeypatch)
    raw = SimpleNamespace(__b12x_programs__=("shared-program-key",))
    launcher = SimpleNamespace(__b12x_dependencies__=(raw,))
    queries: list[tuple[int | None, object]] = []

    stream_full = object()
    stream_green = object()
    sms_by_stream = {stream_full: 48, stream_green: 16}

    def _fake_active_sms(device=None, *, stream=None):
        if stream in sms_by_stream:
            return sms_by_stream[stream]
        return 48

    def _fake_query(
        _raw,
        *,
        grid_x,
        cluster_size,
        threads_per_block,
        dynamic_smem_bytes,
        ordinal,
        stream,
    ):
        del grid_x, cluster_size, threads_per_block, dynamic_smem_bytes
        queries.append((ordinal, stream))
        if stream is stream_green:
            return (4, 4)
        # Heterogeneous GPUs with same SM count (48): GPU 0 reports 12, GPU 1 reports 6
        return (4, 12 if ordinal == 0 else 6)

    monkeypatch.setattr(dsmem, "get_active_sm_count", _fake_active_sms)
    monkeypatch.setattr(dsmem, "query_cluster_occupancy", _fake_query)

    # 1. Cross-ordinal isolation with identical program key and identical SM count (48):
    assert (
        dsmem.validate_launcher_dsmem_cluster(
            launcher,
            grid_x=8,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2048,
            require_single_wave=True,
            ordinal=0,
        )
        is True
    )
    assert (
        dsmem.validate_launcher_dsmem_cluster(
            launcher,
            grid_x=8,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2048,
            require_single_wave=True,
            ordinal=1,
        )
        is False
    )
    assert queries == [(0, None), (1, None)]

    # 2. ordinal=None must still include get_active_sm_count(resolved_ordinal, stream=stream)
    #    so switching from a full stream (48 SMs) to a green-context stream (16 SMs) does
    #    not hit a stale active_sms=0 cache entry.
    queries.clear()
    dsmem._CLUSTER_OCCUPANCY_CACHE.clear()
    assert (
        dsmem.validate_launcher_dsmem_cluster(
            launcher,
            grid_x=8,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2048,
            require_single_wave=True,
            ordinal=None,
            stream=stream_full,
        )
        is True
    )
    assert (
        dsmem.validate_launcher_dsmem_cluster(
            launcher,
            grid_x=8,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2048,
            require_single_wave=True,
            ordinal=None,
            stream=stream_green,
        )
        is False
    )
    assert queries == [(0, stream_full), (0, stream_green)]
    assert harness.active == 0
