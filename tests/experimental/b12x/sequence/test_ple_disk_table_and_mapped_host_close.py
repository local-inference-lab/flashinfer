"""CPU lifecycle and CUDA-device scoping tests for MappedHostAllocation and ple_embedding.DiskTable."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from types import SimpleNamespace

import pytest
import torch

from b12x.sequence._shared.disk_table import MappedHostAllocation
from b12x.sequence.ple_embedding import _disk as ple_disk
from b12x.sequence.ple_embedding._disk import DiskTable


def test_mapped_host_allocation_close_scopes_cuda_free_host_to_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cuda.bindings import runtime as cudart

    active = 0
    events: list[tuple[str, object]] = []

    @contextmanager
    def _fake_device(dev):
        nonlocal active
        prev = active
        target = int(dev.index) if isinstance(dev, torch.device) else int(dev)
        active = target
        events.append(("enter", target))
        try:
            yield
        finally:
            events.append(("exit", prev))
            active = prev

    def _fake_sync(dev) -> None:
        events.append(("sync", int(dev.index)))

    def _fake_free_host(ptr: int):
        events.append(("free_host", ptr, active))
        return (cudart.cudaError_t.cudaSuccess,)

    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "synchronize", _fake_sync)
    monkeypatch.setattr(cudart, "cudaFreeHost", _fake_free_host)

    alloc = object.__new__(MappedHostAllocation)
    alloc.device = torch.device("cuda", 1)
    alloc.nbytes = 4096
    alloc._host_pointer = 0xCAFE0000
    alloc._closed = False

    alloc.close()
    assert active == 0
    assert alloc._closed is True
    assert alloc._host_pointer == 0
    assert events == [
        ("sync", 1),
        ("enter", 1),
        ("free_host", 0xCAFE0000, 1),
        ("exit", 0),
    ]

    # Second close() is an idempotent no-op.
    alloc.close()
    assert len(events) == 4


def test_mapped_host_allocation_close_retains_pointer_on_sync_or_free_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cuda.bindings import runtime as cudart

    free_calls: list[int] = []
    fail_sync = True
    fail_free = True

    @contextmanager
    def _fake_device(_dev):
        yield

    def _fake_sync(_dev) -> None:
        if fail_sync:
            raise RuntimeError("sync boom")

    def _fake_free_host(ptr: int):
        free_calls.append(ptr)
        if fail_free:
            return (cudart.cudaError_t.cudaErrorInvalidValue,)
        return (cudart.cudaError_t.cudaSuccess,)

    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "synchronize", _fake_sync)
    monkeypatch.setattr(cudart, "cudaFreeHost", _fake_free_host)

    alloc = object.__new__(MappedHostAllocation)
    alloc.device = torch.device("cuda", 1)
    alloc.nbytes = 4096
    alloc._host_pointer = 0xBEEF0000
    alloc._closed = False

    # Phase 1: synchronize failure keeps pointer intact without calling cudaFreeHost.
    with pytest.raises(RuntimeError, match="sync boom"):
        alloc.close()
    assert free_calls == []
    assert alloc._closed is False
    assert alloc._host_pointer == 0xBEEF0000

    # Phase 2: cudaFreeHost failure retains pointer and keeps _closed False for retry.
    fail_sync = False
    with pytest.raises(RuntimeError, match="cudaFreeHost"):
        alloc.close()
    assert free_calls == [0xBEEF0000]
    assert alloc._closed is False
    assert alloc._host_pointer == 0xBEEF0000

    # Phase 3: retry succeeds, clearing pointer and marking closed.
    fail_free = False
    alloc.close()
    assert free_calls == [0xBEEF0000, 0xBEEF0000]
    assert alloc._closed is True
    assert alloc._host_pointer == 0


def test_mapped_host_allocation_close_zero_pointer_and_device_exit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cuda.bindings import runtime as cudart

    sync_calls: list[int] = []
    free_calls: list[int] = []

    @contextmanager
    def _failing_exit_device(_dev):
        yield
        raise RuntimeError("device restore boom")

    monkeypatch.setattr(torch.cuda, "device", _failing_exit_device)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda dev: sync_calls.append(int(dev.index))
    )
    monkeypatch.setattr(
        cudart,
        "cudaFreeHost",
        lambda ptr: (free_calls.append(ptr), (cudart.cudaError_t.cudaSuccess,))[1],
    )

    # Zero-pointer allocation returns early without synchronizing or freeing.
    zero_alloc = object.__new__(MappedHostAllocation)
    zero_alloc.device = torch.device("cuda", 1)
    zero_alloc.nbytes = 0
    zero_alloc._host_pointer = 0
    zero_alloc._closed = False
    zero_alloc.close()
    assert zero_alloc._closed is True
    assert sync_calls == []
    assert free_calls == []

    # Device-context restore error after cudaFreeHost succeeded still clears ownership
    # so a subsequent close() never double-frees the host pointer.
    alloc = object.__new__(MappedHostAllocation)
    alloc.device = torch.device("cuda", 1)
    alloc.nbytes = 4096
    alloc._host_pointer = 0xDEAD0000
    alloc._closed = False
    with pytest.raises(RuntimeError, match="device restore boom"):
        alloc.close()
    assert sync_calls == [1]
    assert free_calls == [0xDEAD0000]
    assert alloc._host_pointer == 0
    assert alloc._closed is True
    alloc.close()
    assert free_calls == [0xDEAD0000]


def _stub_ple_disk_table(cache) -> DiskTable:
    table = object.__new__(DiskTable)
    table.layout = SimpleNamespace(head_count=2)
    table._cache = cache
    table.weight = torch.zeros((4, 8), dtype=torch.bfloat16)
    table.weight_host = torch.zeros((4, 8), dtype=torch.bfloat16)
    table.weight_scale = torch.zeros((4, 1), dtype=torch.float8_e4m3fn)
    table.weight_scale_host = torch.zeros((4, 1), dtype=torch.float8_e4m3fn)
    table._closed = False
    table._teardown_complete = False
    return table


def test_ple_disk_table_context_manager_close_is_idempotent_and_blocks_post_close_use() -> (
    None
):
    close_calls = 0

    class _FakeCache:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._transaction_thread = None
            self.weight = torch.zeros((4, 16), dtype=torch.uint8)
            self.scale = torch.zeros((4, 1), dtype=torch.uint8)

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1
            self.weight = None
            self.scale = None

        def stats(self) -> dict[str, int]:
            return {"ok": 1}

    table = _stub_ple_disk_table(_FakeCache())
    with table as entered:
        assert entered is table
        assert table.stats() == {"ok": 1}

    assert close_calls == 1
    assert table._closed is True
    assert table._teardown_complete is True
    assert table._cache is None
    assert table.weight is None
    assert table.weight_host is None
    assert table.weight_scale is None
    assert table.weight_scale_host is None

    # Idempotent repeat close.
    table.close()
    assert close_calls == 1

    # Operational methods and re-entry reject closed tables.
    with pytest.raises(RuntimeError, match="closed"):
        table.stats()
    with pytest.raises(RuntimeError, match="closed"):
        table.add_shard(0, "/nonexistent", 0)
    with pytest.raises(RuntimeError, match="closed"):
        with table:
            pass


def test_ple_disk_table_close_rejects_active_transaction_and_retries_partial_failure() -> (
    None
):
    close_calls = 0

    class _FlakyCache:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._transaction_thread: int | None = threading.get_ident()
            self.weight = torch.zeros((4, 16), dtype=torch.uint8)
            self.scale = torch.zeros((4, 1), dtype=torch.uint8)

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1
            if close_calls == 1:
                self.weight = None
                raise RuntimeError("partial cache close boom")
            self.scale = None

        def stats(self) -> dict[str, int]:
            return {"ok": 1}

    cache = _FlakyCache()
    table = _stub_ple_disk_table(cache)

    # Active transaction blocks close without flipping _closed.
    with pytest.raises(RuntimeError, match="during a transaction"):
        table.close()
    assert table._closed is False
    assert close_calls == 0

    # End transaction, inject partial close failure: operationally closed immediately,
    # cleared weight views dropped, retry still finishes tearing down cache.
    cache._transaction_thread = None
    with pytest.raises(RuntimeError, match="partial cache close boom"):
        table.close()
    assert table._closed is True
    assert table._teardown_complete is False
    assert table._cache is cache
    assert table.weight is None
    assert table.weight_host is None
    assert table.weight_scale is not None
    with pytest.raises(RuntimeError, match="closed"):
        table.stats()

    table.close()
    assert close_calls == 2
    assert table._teardown_complete is True
    assert table._cache is None
    assert table.weight_scale is None
    assert table.weight_scale_host is None


def test_ple_disk_table_init_rolls_back_cache_when_view_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.sequence import ple_embedding

    closed: list[str] = []
    fail_rollback = False

    class _BadWeightCache:
        def __init__(self, **_kwargs) -> None:
            # Incompatible byte count so .view(torch.bfloat16) raises RuntimeError.
            self.weight = torch.zeros((3,), dtype=torch.uint8)
            self.weight_host = None
            self.scale = None
            self.scale_host = None

        def close(self) -> None:
            closed.append("closed")
            if fail_rollback:
                raise RuntimeError("rollback close boom")

    monkeypatch.setattr(ple_disk, "DiskRowCache", _BadWeightCache)
    caps = ple_embedding.Caps(
        device=torch.device("cuda", 0),
        max_tokens=2,
        max_seqs=1,
        vocab_size=100,
        eos_token_id=99,
        max_order=2,
        heads_per_order=1,
        dense_layer_ordinal=0,
        base_table_size=5,
        embedding_dim=64,
        tp_size=1,
        tp_rank=0,
        table_alignment=8,
        quant_mode="bf16",
        table_memory="io_uring",
    )
    geom = ple_embedding.compute_geometry(caps)
    layout = ple_embedding.storage_layout(caps, geometry=geom)

    with pytest.raises(RuntimeError):
        DiskTable(layout, shard_rows=layout.padded_vocab_size)
    assert closed == ["closed"]

    # If rollback cache.close() also raises, the primary view error propagates with a note.
    fail_rollback = True
    with pytest.raises(RuntimeError) as exc_info:
        DiskTable(layout, shard_rows=layout.padded_vocab_size)
    assert closed == ["closed", "closed"]
    assert any(
        "rollback close failed: RuntimeError('rollback close boom')" in note
        for note in getattr(exc_info.value, "__notes__", ())
    )
