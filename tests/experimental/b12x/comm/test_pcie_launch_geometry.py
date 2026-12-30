from __future__ import annotations

import pytest

from b12x.comm.pcie._launch_geometry import (
    DIAGNOSTIC_GEOMETRY_ENV,
    require_diagnostic_geometry,
)


def test_reviewed_launch_geometry_needs_no_opt_in(monkeypatch) -> None:
    monkeypatch.delenv(DIAGNOSTIC_GEOMETRY_ENV, raising=False)

    require_diagnostic_geometry(
        "oneshot",
        threads=(256, 256),
        block_limit=(8, 8),
    )


def test_nondefault_launch_geometry_is_diagnostic_only(monkeypatch) -> None:
    monkeypatch.delenv(DIAGNOSTIC_GEOMETRY_ENV, raising=False)

    with pytest.raises(
        ValueError, match="non-default launch geometry.*diagnostic-only"
    ):
        require_diagnostic_geometry(
            "twoshot",
            threads=(256, 512),
            block_limit=(64, 64),
        )


@pytest.mark.parametrize("enabled", ["1", "true", "YES", "on"])
def test_shared_opt_in_allows_diagnostic_geometry(monkeypatch, enabled: str) -> None:
    monkeypatch.setenv(DIAGNOSTIC_GEOMETRY_ENV, enabled)

    require_diagnostic_geometry(
        "dcp_topk",
        threads=(128, 512),
        block_limit=(32, 128),
    )


def test_validate_cluster_residency_scopes_device_stream_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    import cuda.bindings.driver as cu
    import torch

    import b12x._lib.utils.device as dev_utils
    from b12x.comm.pcie._launch_geometry import validate_cluster_residency
    from b12x.preparation.types import CandidateResourceIneligibleError

    active = {"dev": 0}
    streams = {0: 0xAAA0, 1: 0xBBB1}
    events: list[tuple[str, int, int | None]] = []

    @contextmanager
    def _fake_device(dev):
        prev = active["dev"]
        if isinstance(dev, torch.device):
            target = 0 if dev.index is None else int(dev.index)
        else:
            target = int(dev)
        active["dev"] = target
        try:
            yield
        finally:
            active["dev"] = prev

    def _fake_current_stream(dev=None):
        if dev is None:
            ordinal = active["dev"]
        elif isinstance(dev, torch.device):
            ordinal = active["dev"] if dev.index is None else int(dev.index)
        else:
            ordinal = int(dev)
        return SimpleNamespace(cuda_stream=streams[ordinal])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active["dev"])
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "current_stream", _fake_current_stream)
    monkeypatch.setattr(dev_utils, "get_active_sm_count", lambda _d, stream=None: 48)

    occ_result = {"status": cu.CUresult.CUDA_SUCCESS, "blocks": 2}

    def _get_kernel(_lib, _name):
        events.append(("cuLibraryGetKernel", active["dev"], None))
        return (cu.CUresult.CUDA_SUCCESS, object())

    def _get_func(_k):
        events.append(("cuKernelGetFunction", active["dev"], None))
        return (cu.CUresult.CUDA_SUCCESS, object())

    def _max_pot(_fn, cfg):
        events.append(
            ("cuOccupancyMaxPotentialClusterSize", active["dev"], int(cfg.hStream))
        )
        return (cu.CUresult.CUDA_SUCCESS, 8)

    def _max_act(_fn, cfg):
        events.append(("cuOccupancyMaxActiveClusters", active["dev"], int(cfg.hStream)))
        return (cu.CUresult.CUDA_SUCCESS, 6)

    def _max_blk(_fn, _t, _s):
        events.append(
            ("cuOccupancyMaxActiveBlocksPerMultiprocessor", active["dev"], None)
        )
        return (occ_result["status"], occ_result["blocks"])

    monkeypatch.setattr(cu, "cuLibraryGetKernel", _get_kernel)
    monkeypatch.setattr(cu, "cuKernelGetFunction", _get_func)
    monkeypatch.setattr(cu, "cuOccupancyMaxPotentialClusterSize", _max_pot)
    monkeypatch.setattr(cu, "cuOccupancyMaxActiveClusters", _max_act)
    monkeypatch.setattr(cu, "cuOccupancyMaxActiveBlocksPerMultiprocessor", _max_blk)

    fake_launcher = SimpleNamespace(
        __b12x_dependencies__=(
            SimpleNamespace(
                _executable=SimpleNamespace(kernel_info=("k",), library=1),
            ),
        )
    )

    validate_cluster_residency(
        fake_launcher,
        blocks=16,
        threads=256,
        cluster_size=8,
        device=torch.device("cuda", 1),
    )
    assert active["dev"] == 0
    assert events == [
        ("cuLibraryGetKernel", 1, None),
        ("cuKernelGetFunction", 1, None),
        ("cuOccupancyMaxPotentialClusterSize", 1, 0xBBB1),
        ("cuOccupancyMaxActiveClusters", 1, 0xBBB1),
        ("cuOccupancyMaxActiveBlocksPerMultiprocessor", 1, None),
    ]

    # Non-CUDA / invalid device arguments fail closed with ValueError.
    for bad_dev in (
        "cpu",
        torch.device("cpu"),
        "meta",
        torch.device("meta"),
        -1,
        True,
        False,
    ):
        with pytest.raises(ValueError, match="CUDA device"):
            validate_cluster_residency(
                fake_launcher,
                blocks=16,
                threads=256,
                cluster_size=8,
                device=bad_dev,
            )

    # Error or zero return from cuOccupancyMaxActiveBlocksPerMultiprocessor fails closed.
    occ_result["status"] = cu.CUresult.CUDA_ERROR_INVALID_VALUE
    occ_result["blocks"] = 0
    with pytest.raises(
        CandidateResourceIneligibleError, match="active SM partition residency"
    ):
        validate_cluster_residency(
            fake_launcher,
            blocks=16,
            threads=256,
            cluster_size=8,
            device=torch.device("cuda", 1),
        )
    assert active["dev"] == 0
