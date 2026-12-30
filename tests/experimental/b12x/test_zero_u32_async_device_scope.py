# SPDX-License-Identifier: Apache-2.0
"""CPU-simulated multi-GPU device/stream scoping tests for b12x._lib.utils.device.zero_u32_async."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import cuda.bindings.driver as cu
import pytest
import torch

from b12x._lib.utils import device as device_utils


class _FakeCudaTensor:
    """Minimal tensor stub simulating a CUDA tensor on CPU-only PyTorch."""

    def __init__(
        self,
        *,
        device: torch.device,
        numel: int = 16,
        element_size: int = 4,
        contiguous: bool = True,
        ptr: int = 0x10000,
    ) -> None:
        self.device = device
        self._numel = numel
        self._element_size = element_size
        self._contiguous = contiguous
        self._ptr = ptr

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._element_size

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr


def test_zero_u32_async_scopes_context_and_stream_to_tensor_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = {"dev": 0}
    streams = {0: 0xAAA0, 1: 0xBBB1}
    memset_calls: list[tuple[int, int, int, int, int]] = []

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

    def _fake_memset(ptr, value, nwords, cu_stream):
        memset_calls.append(
            (active["dev"], int(ptr), int(value), int(nwords), int(cu_stream))
        )
        return (cu.CUresult.CUDA_SUCCESS,)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active["dev"])
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "current_stream", _fake_current_stream)
    monkeypatch.setattr(cu, "cuMemsetD32Async", _fake_memset)

    gpu1_tensor = _FakeCudaTensor(device=torch.device("cuda", 1), numel=32, ptr=0x20000)

    # Default stream=None must enter device 1 and resolve device 1's stream (0xBBB1).
    device_utils.zero_u32_async(gpu1_tensor)
    assert active["dev"] == 0
    assert memset_calls == [(1, 0x20000, 0, 32, 0xBBB1)]

    # Explicit integer stream handle still runs inside device 1's context.
    device_utils.zero_u32_async(gpu1_tensor, 0xCCC9)
    assert active["dev"] == 0
    assert memset_calls[-1] == (1, 0x20000, 0, 32, 0xCCC9)

    # Explicit CUstream handle still runs inside device 1's context.
    device_utils.zero_u32_async(gpu1_tensor, cu.CUstream(0xDDD7))
    assert active["dev"] == 0
    assert memset_calls[-1] == (1, 0x20000, 0, 32, 0xDDD7)

    # Zero-element valid CUDA tensor is a no-op.
    empty_gpu1 = _FakeCudaTensor(device=torch.device("cuda", 1), numel=0)
    prev_len = len(memset_calls)
    device_utils.zero_u32_async(empty_gpu1)
    assert len(memset_calls) == prev_len

    # Driver failure raises RuntimeError and restores ambient device 0.
    monkeypatch.setattr(
        cu,
        "cuMemsetD32Async",
        lambda *_a: (cu.CUresult.CUDA_ERROR_INVALID_VALUE,),
    )
    with pytest.raises(RuntimeError, match="cuMemsetD32Async failed"):
        device_utils.zero_u32_async(gpu1_tensor)
    assert active["dev"] == 0


def test_zero_u32_async_rejects_non_cuda_and_invalid_layout() -> None:
    for non_cuda in (
        torch.empty((8,), dtype=torch.int32, device="cpu"),
        torch.empty((0,), dtype=torch.int32, device="cpu"),
        torch.empty((8,), dtype=torch.int32, device="meta"),
    ):
        with pytest.raises(ValueError, match="CUDA tensor"):
            device_utils.zero_u32_async(non_cuda)

    bad_dtype = _FakeCudaTensor(device=torch.device("cuda", 1), element_size=2)
    with pytest.raises(ValueError, match="contiguous 32-bit"):
        device_utils.zero_u32_async(bad_dtype)

    bad_contig = _FakeCudaTensor(device=torch.device("cuda", 1), contiguous=False)
    with pytest.raises(ValueError, match="contiguous 32-bit"):
        device_utils.zero_u32_async(bad_contig)
