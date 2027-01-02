"""Tests that FlashInfer cache buffers honor active persistent_constant_allocator scopes."""

from __future__ import annotations

import pytest
import torch

from flashinfer._device_constants import (
    clear_device_constants,
    device_constant_snapshot,
    persistent_constant_allocator,
)
from flashinfer.utils import (
    _cache_buf,
    _cache_buf_retired,
    _get_cache_alibi_slopes_buf,
    _get_cache_buf,
    _get_stream_cache_buf,
    _stream_cache_buf,
    _stream_cache_mem_pools,
)


def _recording_cpu_allocator(
    calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]],
):
    def _alloc(
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        calls.append((shape, dtype, device))
        return torch.full(shape, 7, dtype=dtype, device=device)

    return _alloc


def test_stream_cache_buf_allocates_call_locally_without_mempool_escape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under a bound scope, _get_stream_cache_buf allocates call-locally and never creates MemPool."""
    real_mem_pool = torch.cuda.MemPool

    class _ForbiddenMemPool(real_mem_pool):
        def __new__(cls, *_args, **_kwargs):
            raise AssertionError(
                "bare torch.cuda.MemPool() must not be created inside scoped allocator"
            )

    monkeypatch.setattr(torch.cuda, "MemPool", _ForbiddenMemPool)

    calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    retired_before = len(_cache_buf_retired)
    stream_keys_before = set(_stream_cache_buf.keys())
    pools_before = dict(_stream_cache_mem_pools)

    with persistent_constant_allocator(_recording_cpu_allocator(calls)) as scope:
        buf1 = _get_stream_cache_buf("test_ws", 64, torch.device("cpu"), zero_init=True)
        buf2 = _get_stream_cache_buf("test_ws", 64, torch.device("cpu"), zero_init=False)
        assert buf1.shape == (64,)
        assert buf2.shape == (64,)
        assert buf1 is not buf2
        assert int(buf1.sum().item()) == 0
        # Mutable scratch must bypass the persistent constant allocator and scope cache.
        assert calls == []
        assert len(scope) == 0
        assert device_constant_snapshot(scope=scope) == {}
        clear_device_constants(scope=scope)
        assert buf1.shape == (64,)

    assert len(_cache_buf_retired) == retired_before
    assert set(_stream_cache_buf.keys()) == stream_keys_before
    assert _stream_cache_mem_pools == pools_before


def test_cache_buf_allocates_call_locally_and_alibi_slopes_use_persistent_constant() -> (
    None
):
    """Under a bound scope, _get_cache_buf is call-local while alibi slopes stay constant-cached."""
    calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    global_keys_before = set(_cache_buf.keys())
    retired_before = len(_cache_buf_retired)

    with persistent_constant_allocator(_recording_cpu_allocator(calls)) as scope:
        buf1 = _get_cache_buf("test_global_ws", 48, torch.device("cpu"), zero_init=True)
        buf2 = _get_cache_buf("test_global_ws", 48, torch.device("cpu"), zero_init=True)
        assert buf1 is not buf2
        assert int(buf1.sum().item()) == 0
        assert calls == []
        assert len(scope) == 0

        # Read-only ALiBi slopes stay routed through get_device_constant().
        slopes1 = _get_cache_alibi_slopes_buf(8, torch.device("cpu"))
        slopes2 = _get_cache_alibi_slopes_buf(8, torch.device("cpu"))
        assert slopes1 is slopes2
        assert slopes1.shape == (8,)
        assert len(calls) == 1
        assert len(scope) == 1

    assert set(_cache_buf.keys()) == global_keys_before
    assert len(_cache_buf_retired) == retired_before


def test_unscoped_cache_buf_fallback_preserves_legacy_behavior() -> None:
    """Unscoped callers (scope.allocator is None) continue using legacy module-global cache."""
    key_name = "test_unscoped_fallback_ws"
    key = (key_name, torch.device("cpu"))
    try:
        with persistent_constant_allocator(None):
            buf = _get_cache_buf(key_name, 32, torch.device("cpu"), zero_init=True)
            assert _cache_buf[key] is buf
    finally:
        _cache_buf.pop(key, None)


def test_stream_cache_buf_uses_call_local_allocation_on_cuda_device_under_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under a bound scope, CUDA _get_stream_cache_buf calls torch.empty/torch.zeros directly."""
    calls: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    alloc_calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
    stream_keys_before = set(_stream_cache_buf.keys())
    pools_before = dict(_stream_cache_mem_pools)

    orig_empty = torch.empty
    orig_zeros = torch.zeros

    def _fake_empty(*args, **kwargs):
        alloc_calls.append(("empty", args, kwargs))
        return orig_empty(args[0], dtype=kwargs["dtype"], device="cpu")

    def _fake_zeros(*args, **kwargs):
        alloc_calls.append(("zeros", args, kwargs))
        return orig_zeros(args[0], dtype=kwargs["dtype"], device="cpu")

    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch, "zeros", _fake_zeros)

    with persistent_constant_allocator(_recording_cpu_allocator(calls)) as scope:
        buf1 = _get_stream_cache_buf("ws", 64, torch.device("cuda", 0), zero_init=False)
        buf2 = _get_stream_cache_buf("ws", 64, torch.device("cuda", 0), zero_init=True)
        assert buf1 is not buf2
        assert alloc_calls == [
            ("empty", (64,), {"dtype": torch.uint8, "device": torch.device("cuda", 0)}),
            ("zeros", (64,), {"dtype": torch.uint8, "device": torch.device("cuda", 0)}),
        ]
        assert calls == []
        assert len(scope) == 0

    assert set(_stream_cache_buf.keys()) == stream_keys_before
    assert _stream_cache_mem_pools == pools_before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_stream_cache_buf_uses_active_cuda_mem_pool_and_isolates_graph_capture() -> None:
    """Real CUDA capture allocates call-locally inside the active pool without leaking MemPools."""
    device = torch.device("cuda", 0)
    persistent_pool = torch.cuda.MemPool()
    active_pool = torch.cuda.MemPool()
    persistent_backing: list[torch.Tensor] = []
    pools_before = dict(_stream_cache_mem_pools)
    cache_keys_before = set(_cache_buf.keys())
    stream_keys_before = set(_stream_cache_buf.keys())

    def _persistent_alloc(
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        with torch.cuda.use_mem_pool(persistent_pool, device=device):
            t = torch.empty(shape, dtype=dtype, device=device)
        persistent_backing.append(t)
        return t

    with persistent_constant_allocator(_persistent_alloc) as scope:
        with torch.cuda.use_mem_pool(active_pool, device=device):
            stream_a = torch.cuda.Stream(device=device)
            stream_b = torch.cuda.Stream(device=device)
            graph_a = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph_a, stream=stream_a):
                buf_a = _get_stream_cache_buf("cuda_capture_ws", 1024, device)
                buf_a.fill_(3)
                gbuf_a = _get_cache_buf("cuda_global_ws", 2048, device)
                gbuf_a.fill_(5)

            graph_b = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph_b, stream=stream_b):
                buf_b = _get_stream_cache_buf("cuda_capture_ws", 1024, device)
                buf_b.fill_(9)

            graph_a.replay()
            graph_b.replay()
            torch.cuda.synchronize(device)

        assert _stream_cache_mem_pools == pools_before
        assert set(_cache_buf.keys()) == cache_keys_before
        assert set(_stream_cache_buf.keys()) == stream_keys_before
        assert persistent_backing == []
        assert len(scope) == 0

        # Buffers came from active_pool (no blocks allocated in persistent_pool).
        persistent_blocks = [
            blk
            for seg in torch.cuda.memory_snapshot(include_traces=False)
            if seg["device"] == device.index
            and tuple(seg["segment_pool_id"]) == tuple(persistent_pool.id)
            for blk in seg["blocks"]
            if blk["state"] != "inactive"
        ]
        assert persistent_blocks == []
        assert int(buf_a[0].item()) == 3
        assert int(gbuf_a[0].item()) == 5
        assert int(buf_b[0].item()) == 9
