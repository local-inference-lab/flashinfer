"""Prepared Engram native hashing and lookup numerical/capture contracts."""

from __future__ import annotations

import pytest
import torch

from b12x.preparation import PreparedCall, PreparationSession
from b12x.sequence import engram
from b12x.sequence.engram.reference import hash_reference
from b12x.sequence.engram import _impl
from b12x.testing.reference.helpers import require_b12x


@pytest.mark.parametrize("resident_scales", [False, True])
@pytest.mark.parametrize("prefetch", [False, True])
def test_disk_lookup_transaction_recovers_after_read_failure(
    resident_scales,
    prefetch,
    monkeypatch,
):
    """Host lifecycle coverage for synchronous reads and explicit close."""
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace
    from b12x.sequence._shared import disk_table
    from b12x.sequence.engram import _disk

    class Cache:
        def __init__(self, **kwargs):
            self.weight = torch.zeros((72, 256), dtype=torch.uint8)
            self.scale = torch.zeros((72, 8), dtype=torch.uint8)
            self.active = False
            self.rows = None
            self.fail_read = False
            self.closed = False

        @contextmanager
        def transaction(self):
            assert not self.active and not self.closed
            self.active = True
            try:
                yield
            finally:
                self.active = False

        def read_rows(self, ids, count):
            assert self.active
            if self.fail_read:
                raise OSError("injected read failure")
            self.rows = ids.view(-1)[:count].clone()

        def close(self):
            assert not self.active
            self.closed = True

    scale_closed = []

    def mapped_scales(shape, dtype, device):
        host = torch.zeros(shape, dtype=dtype)
        return SimpleNamespace(
            host_view=host,
            device_view=host,
            close=lambda: scale_closed.append(True),
        )

    monkeypatch.setattr(disk_table, "DiskRowCache", Cache)
    monkeypatch.setattr(disk_table, "MappedHostAllocation", mapped_scales)
    monkeypatch.setattr(_disk, "_require_disk_eager", lambda _: None)
    state = object.__new__(_impl._State)
    for name, value in dict(
        caps=SimpleNamespace(device=torch.device("cuda:0"), max_tokens=3),
        table_rows=6,
        shard_start=0,
        shard_end=6,
        shard_rows=6,
        compact_rows=True,
        resident_scales=resident_scales,
    ).items():
        object.__setattr__(state, name, value)
    table = engram.DiskTable(state, resident_scales=resident_scales, prefetch=prefetch)
    cache = table._cache
    ids = torch.arange(72).reshape(3, 24)
    out = torch.full((3,), -1, dtype=torch.int64)
    binding = engram.LookupBinding(
        plan=SimpleNamespace(handle=1),
        _state=state,
        disk_table=table,
        weight=table.weight,
        scale_bytes=table.scale_bytes,
        hash_ids=ids,
        num_tokens=torch.tensor([2], dtype=torch.int32),
        out=out,
    )

    def lookup(handle, weight, scales, hash_ids, num_tokens, result, count, clear_tail):
        assert cache.active and clear_tail is False
        result[:count].copy_(cache.rows.view(count, 24)[:, 0])

    monkeypatch.setitem(
        sys.modules,
        "b12x.sequence.engram._kernels",
        SimpleNamespace(lookup_op=lookup),
    )
    try:
        table.prefetch(binding, token_count=2)
        assert cache.rows is None and not table.prefetch_pending
        engram.run_lookup(binding, token_count=2, clear_tail=False)
        torch.testing.assert_close(out, torch.tensor([0, 24, -1]))
        assert not cache.active and not table.prefetch_pending

        cache.fail_read = True
        with pytest.raises(OSError, match="injected"):
            engram.run_lookup(binding, token_count=2, clear_tail=False)
        assert not cache.active and not table.prefetch_pending
        table.abort_prefetch()
        cache.fail_read = False
        ids.add_(1)
        engram.run_lookup(binding, token_count=2, clear_tail=False)
        torch.testing.assert_close(out, torch.tensor([1, 25, -1]))
        assert not cache.active
    finally:
        table.close()
    assert cache.closed and bool(scale_closed) == resident_scales
    with pytest.raises(RuntimeError, match="closed"):
        engram.run_lookup(binding, token_count=2, clear_tail=False)


@pytest.mark.parametrize("resident_scales", [False, True])
@pytest.mark.parametrize(
    ("shard_start", "shard_end", "shard_rows"),
    [(100, 100, 64), (100, 100, 100), (64, 64, 64), (37, 37, 16)],
)
def test_disk_empty_tp_shard_range_require_complete_and_freeze(
    resident_scales,
    shard_start,
    shard_end,
    shard_rows,
):
    """Empty TP shard ranges (aligned or unaligned to shard_rows) require no shards."""
    import threading
    from b12x.sequence._shared.disk_table import DiskRowCache
    from b12x.sequence.engram._disk import DiskTable

    cache = object.__new__(DiskRowCache)
    cache._closed = False
    cache._frozen = False
    cache._lock = threading.RLock()
    cache._sources = set()
    cache.table_rows = 100
    cache.shard_start = shard_start
    cache.shard_end = shard_end
    cache.shard_rows = shard_rows
    cache.scale_row_bytes = 0 if resident_scales else 8
    cache.require_complete()
    cache.freeze()
    assert cache._frozen

    table = object.__new__(DiskTable)
    table._closed = False
    table.resident_scales = resident_scales
    table._scale_sources = set()
    table._scale_owner = None
    table._cache = cache
    table.require_complete()
    table.freeze()

    # Non-empty shard range still rejects missing weight/scale shards.
    non_empty = object.__new__(DiskRowCache)
    non_empty._closed = False
    non_empty._frozen = False
    non_empty._lock = threading.RLock()
    non_empty._sources = set()
    non_empty.table_rows = 100
    non_empty.shard_start = 64
    non_empty.shard_end = 100
    non_empty.shard_rows = 64
    non_empty.scale_row_bytes = 0 if resident_scales else 8
    with pytest.raises(ValueError, match="missing disk weight shard 1"):
        non_empty.require_complete()

    if resident_scales:
        non_empty._sources.add((False, 1))
        non_empty.require_complete()
        table_non_empty = object.__new__(DiskTable)
        table_non_empty._closed = False
        table_non_empty.resident_scales = True
        table_non_empty._scale_sources = set()
        table_non_empty._scale_owner = None
        table_non_empty._cache = non_empty
        with pytest.raises(ValueError, match="missing resident scale shard 1"):
            table_non_empty.require_complete()


def test_disk_table_init_closes_cache_when_resident_scale_allocation_fails(monkeypatch):
    """DiskTable.__init__ must close DiskRowCache if MappedHostAllocation raises."""
    from types import SimpleNamespace
    from b12x.sequence._shared import disk_table
    from b12x.sequence.engram import _disk

    closed = []

    class FakeCache:
        def __init__(self, **kwargs):
            self.weight = torch.zeros((72, 256), dtype=torch.uint8)
            self.scale = None

        def close(self):
            closed.append(True)

    def fail_alloc(*args, **kwargs):
        raise RuntimeError("injected host alloc failure")

    monkeypatch.setattr(disk_table, "DiskRowCache", FakeCache)
    monkeypatch.setattr(disk_table, "MappedHostAllocation", fail_alloc)
    monkeypatch.setattr(_disk, "_require_disk_eager", lambda _: None)
    state = object.__new__(_impl._State)
    for name, value in dict(
        caps=SimpleNamespace(device=torch.device("cuda:0"), max_tokens=3),
        table_rows=6,
        shard_start=0,
        shard_end=6,
        shard_rows=6,
        compact_rows=True,
        resident_scales=True,
    ).items():
        object.__setattr__(state, name, value)

    with pytest.raises(RuntimeError, match="injected host alloc failure"):
        engram.DiskTable(state, resident_scales=True)
    assert closed == [True]


def test_run_lookups_lock_order_duplicate_fallback_and_worker_drain(monkeypatch):
    """Verify canonical lock ordering, duplicate-table fallback, and BaseException drain."""
    import sys
    import threading
    from contextlib import contextmanager
    from types import SimpleNamespace

    events: list[tuple[str, str]] = []

    class FakeCache:
        def __init__(self, name: str):
            self.name = name
            self._lock = threading.RLock()
            self.active = False
            self.staged_counts: list[int] = []
            self.read_hook = None
            self.read_done = False

        @contextmanager
        def transaction(self):
            with self._lock:
                assert not self.active, f"nested transaction on {self.name}"
                self.active = True
                events.append(("enter", self.name))
                try:
                    yield self
                finally:
                    events.append(("exit", self.name))
                    self.active = False

        def _stage_ids(self, ids, count):
            assert self.active
            self.staged_counts.append(count)

        def _read_staged(self, count):
            assert self.active
            if self.read_hook is not None:
                self.read_hook(self, count)
            self.read_done = True

        def read_rows(self, ids, count):
            self._stage_ids(ids, count)
            self._read_staged(count)

    class FakeTable:
        def __init__(self, name: str):
            self._cache = FakeCache(name)
            self._closed = False

        def _require_open(self):
            if self._closed:
                raise RuntimeError("disk Engram table is closed")

    def make_binding(table, seed: int):
        return engram.LookupBinding(
            plan=SimpleNamespace(handle=seed),
            _state=None,
            disk_table=table,
            weight=torch.zeros((1,), dtype=torch.uint8),
            scale_bytes=torch.zeros((1,), dtype=torch.uint8),
            hash_ids=torch.full((2, 24), seed, dtype=torch.int64),
            num_tokens=torch.tensor([2], dtype=torch.int32),
            out=torch.zeros((2,), dtype=torch.int64),
        )

    lookup_calls: list[int] = []

    def fake_lookup(
        handle, weight, scales, hash_ids, num_tokens, out, count, clear_tail
    ):
        lookup_calls.append(handle)
        out[:count].fill_(handle)

    monkeypatch.setitem(
        sys.modules,
        "b12x.sequence.engram._kernels",
        SimpleNamespace(lookup_op=fake_lookup),
    )

    t_a, t_b = FakeTable("A"), FakeTable("B")
    b_a, b_b = make_binding(t_a, 10), make_binding(t_b, 20)

    # 1. Duplicate DiskTable falls back sequentially without nested transaction error.
    outs = engram.run_lookups([b_a, b_a], [1, 2])
    assert len(outs) == 2 and lookup_calls == [10, 10]
    assert events == [("enter", "A"), ("exit", "A"), ("enter", "A"), ("exit", "A")]

    # 2. Distinct tables always enter transactions in canonical id(cache) order.
    expected_order = [
        t._cache.name for t in sorted((t_a, t_b), key=lambda t: id(t._cache))
    ]
    for pair in ([b_a, b_b], [b_b, b_a]):
        events.clear()
        engram.run_lookups(pair, [2, 2])
        entered = [name for kind, name in events if kind == "enter"]
        assert entered == expected_order

    # 3. Concurrent opposite-order run_lookups([A, B]) and run_lookups([B, A]) never deadlock.
    barrier = threading.Barrier(2)
    thread_errors: list[BaseException] = []

    def worker(pair):
        try:
            barrier.wait(timeout=5.0)
            for _ in range(25):
                engram.run_lookups(pair, [2, 2])
        except BaseException as exc:
            thread_errors.append(exc)

    th1 = threading.Thread(target=worker, args=([b_a, b_b],))
    th2 = threading.Thread(target=worker, args=([b_b, b_a],))
    th1.start()
    th2.start()
    th1.join(timeout=10.0)
    th2.join(timeout=10.0)
    assert not th1.is_alive() and not th2.is_alive()
    assert thread_errors == []

    # 4. Primary read failure still waits for in-flight worker read before exiting transactions.
    worker_started = threading.Event()
    release_worker = threading.Event()
    worker_saw_active = []

    def slow_worker(cache, _count):
        worker_started.set()
        assert release_worker.wait(timeout=5.0)
        worker_saw_active.append(cache.active)

    def failing_primary(_cache, _count):
        assert worker_started.wait(timeout=5.0)
        threading.Timer(0.05, release_worker.set).start()
        raise OSError("primary read failed")

    t_a._cache.read_hook = failing_primary
    t_b._cache.read_hook = slow_worker
    with pytest.raises(OSError, match="primary read failed"):
        engram.run_lookups([b_a, b_b], [2, 2])
    assert worker_saw_active == [True]
    assert not t_a._cache.active and not t_b._cache.active

    # 5. BaseException (KeyboardInterrupt) during drain still waits for worker before exit.
    from concurrent.futures import Future

    worker_started.clear()
    release_worker.clear()
    worker_saw_active.clear()
    t_a._cache.read_hook = lambda _c, _n: (
        worker_started.wait(timeout=5.0),
        threading.Timer(0.05, release_worker.set).start(),
    )
    t_b._cache.read_hook = slow_worker
    orig_exception = Future.exception
    interrupted = [False]

    def interrupting_exception(self, timeout=None):
        if not interrupted[0]:
            interrupted[0] = True
            raise KeyboardInterrupt("injected interrupt during drain")
        return orig_exception(self, timeout=timeout)

    monkeypatch.setattr(Future, "exception", interrupting_exception)
    with pytest.raises(KeyboardInterrupt, match="injected interrupt"):
        engram.run_lookups([b_a, b_b], [2, 2])
    assert worker_saw_active == [True]
    assert not t_a._cache.active and not t_b._cache.active

    # 6. Submit failure partway through drains already-submitted workers and never hangs.
    monkeypatch.setattr(Future, "exception", orig_exception)
    worker_started.clear()
    release_worker.clear()
    worker_saw_active.clear()
    t_a._cache.read_hook = None
    t_b._cache.read_hook = slow_worker
    t_c = FakeTable("C")
    b_c = make_binding(t_c, 30)
    submit_count = [0]
    spawned: list[threading.Thread] = []

    class FailingPool:
        def submit(self, fn, *args):
            submit_count[0] += 1
            if submit_count[0] == 2:
                assert worker_started.wait(timeout=5.0)
                threading.Timer(0.05, release_worker.set).start()
                raise RuntimeError("injected submit failure")
            thread = threading.Thread(target=fn, args=args)
            spawned.append(thread)
            thread.start()

    monkeypatch.setattr(_impl, "_READ_POOL", FailingPool())
    with pytest.raises(RuntimeError, match="injected submit failure"):
        engram.run_lookups([b_a, b_b, b_c], [2, 2, 2])
    for thread in spawned:
        thread.join(timeout=5.0)
    assert worker_saw_active == [True]
    assert not t_a._cache.active and not t_b._cache.active and not t_c._cache.active

    # 6b. Post-enqueue submit failures (CPython enqueues _WorkItem before _adjust_thread_count):
    # (i) if a worker already started the failing submission, run_lookups drains it before exit;
    # (ii) if the failing submission is still queued, run_lookups cancels it so later dequeue is a no-op.
    worker_started.clear()
    release_worker.clear()
    worker_saw_active.clear()
    spawned.clear()

    class StartedThenFailPool:
        def submit(self, fn, *args):
            thread = threading.Thread(target=fn, args=args)
            spawned.append(thread)
            thread.start()
            assert worker_started.wait(timeout=5.0)
            threading.Timer(0.05, release_worker.set).start()
            raise RuntimeError("post-enqueue worker-started failure")

    monkeypatch.setattr(_impl, "_READ_POOL", StartedThenFailPool())
    with pytest.raises(RuntimeError, match="post-enqueue worker-started failure"):
        engram.run_lookups([b_a, b_b], [2, 2])
    for thread in spawned:
        thread.join(timeout=5.0)
    assert worker_saw_active == [True]
    assert not t_a._cache.active and not t_b._cache.active

    queued_items: list[tuple] = []
    late_read_called = [False]
    t_b._cache.read_hook = lambda _c, _n: late_read_called.__setitem__(0, True)

    class QueuedThenFailPool:
        def submit(self, fn, *args):
            queued_items.append((fn, args))
            raise RuntimeError("post-enqueue queued failure")

    monkeypatch.setattr(_impl, "_READ_POOL", QueuedThenFailPool())
    with pytest.raises(RuntimeError, match="post-enqueue queued failure"):
        engram.run_lookups([b_a, b_b], [2, 2])
    assert len(queued_items) == 1
    assert not t_a._cache.active and not t_b._cache.active
    # Dequeuing the stale _WorkItem later must exit without touching the closed transaction.
    queued_fn, queued_args = queued_items[0]
    queued_fn(*queued_args)
    assert not late_read_called[0]

    # 7. Worker read exception propagates and closes all transactions cleanly.
    monkeypatch.undo()
    monkeypatch.setitem(
        sys.modules,
        "b12x.sequence.engram._kernels",
        SimpleNamespace(lookup_op=fake_lookup),
    )
    t_a._cache.read_hook = None
    t_b._cache.read_hook = lambda _c, _n: (_ for _ in ()).throw(
        OSError("worker read failed")
    )
    with pytest.raises(OSError, match="worker read failed"):
        engram.run_lookups([b_a, b_b], [2, 2])
    assert not t_a._cache.active and not t_b._cache.active


def _declaration(device, *, tokens=7, rank=0, tp=2, base=101, invocation=None):
    geometry = engram.build_geometry(base_table_size=base, compressed_vocab_size=32)
    return engram.plan(
        engram.Caps(
            device=device,
            max_tokens=tokens,
            max_seqs=3,
            max_requests=4,
            vocab_size=32,
            layer_id=1,
            tp_rank=rank,
            tp_size=tp,
        ),
        token_map=list(range(32)),
        geometry=geometry,
        invocation={} if invocation is None else invocation,
    )


def _hash_inputs(caps):
    device = caps.device
    return dict(
        scratch=torch.empty((4096,), dtype=torch.uint8, device=device),
        token_ids=torch.zeros(caps.max_tokens, dtype=torch.int64, device=device),
        token_mask=torch.ones(caps.max_tokens, dtype=torch.bool, device=device),
        query_start_loc=torch.tensor(
            [0, caps.max_tokens, caps.max_tokens, caps.max_tokens],
            dtype=torch.int32,
            device=device,
        ),
        request_slots=torch.tensor([2, 0, 3], dtype=torch.int32, device=device),
        committed_history=torch.tensor(
            [[-1, -1, -1], [4, 5, 6], [7, -1, 9], [10, 11, 12]],
            dtype=torch.int64,
            device=device,
        ),
        num_seqs=torch.tensor([1], dtype=torch.int32, device=device),
        num_tokens=torch.tensor([caps.max_tokens], dtype=torch.int32, device=device),
        hash_ids=torch.empty((caps.max_tokens, 24), dtype=torch.int64, device=device),
    )


def _prepared_hash(device, *, tokens=7):
    declaration = _declaration(device, tokens=tokens)
    inputs = _hash_inputs(
        engram.Caps(
            device=device,
            max_tokens=tokens,
            max_seqs=3,
            max_requests=4,
            vocab_size=32,
            layer_id=1,
            tp_rank=0,
            tp_size=2,
        )
    )

    # The private binder is intentionally used only by the pre-publication callback.
    def prepare_call(state):
        spec = state.scratch_specs()[0]
        inputs["scratch"] = torch.empty(
            spec.shape, dtype=spec.dtype, device=spec.device
        )
        before = inputs["hash_ids"].clone()
        binding = _impl._bind_state(state, **inputs)
        return PreparedCall(
            run=lambda: state.run(binding, tokens),
            restore=lambda: inputs["hash_ids"].copy_(before),
        )

    session = PreparationSession(device=device, autotune=False, compile_workers=2)
    result = session.prepare(
        (declaration.request(name="engram-hash", prepare_call=prepare_call),)
    )
    return session, result, declaration, inputs


def test_prepared_hash_replay_matches_signed_reference_and_preserves_history():
    device = require_b12x()
    session, result, plan, inputs = _prepared_hash(device)
    try:
        binding = engram.bind(plan, **inputs)
        history = binding.committed_history.clone()
        cases = [
            (
                [1, 13, 14, 15, 16, 17, 18],
                [True, True, False, True, True, True, True],
                [0, 3, 3, 7],
                [2, 0, 3],
            ),
            ([19, 1, 20, 21, 22], [True] * 5, [0, 1, 4, 5], [3, 2, 0]),
        ]
        launch = torch.compile(lambda: engram.run(binding), fullgraph=True)
        launch()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            launch()
        for tokens, mask, starts, slots in cases:
            count = len(tokens)
            binding.token_ids.zero_()
            binding.token_ids[:count].copy_(torch.tensor(tokens, device=device))
            binding.token_mask.zero_()
            binding.token_mask[:count].copy_(torch.tensor(mask, device=device))
            binding.query_start_loc.copy_(
                torch.tensor(starts, dtype=torch.int32, device=device)
            )
            binding.request_slots.copy_(
                torch.tensor(slots, dtype=torch.int32, device=device)
            )
            binding.num_seqs.fill_(len(slots))
            binding.num_tokens.fill_(count)
            graph.replay()
            expected = hash_reference(
                tokens,
                mask,
                starts,
                slots,
                history.cpu().tolist(),
                list(range(32)),
                binding._state.geometry,
                1,
            )
            torch.testing.assert_close(
                binding.hash_ids[:count].cpu(), expected, rtol=0, atol=0
            )
            assert binding.hash_ids[count:].eq(-1).all()
            torch.testing.assert_close(
                binding.committed_history, history, rtol=0, atol=0
            )
    finally:
        del graph
        result.close()
        session.close()


def test_prepared_lookup_accepts_e8m0_bytes_and_exact_row_shards():
    device = require_b12x()
    declaration = _declaration(
        device,
        tokens=2,
        rank=1,
        tp=3,
        invocation={"operation": "lookup", "compact_rows": False},
    )
    weight = torch.empty(
        ((declaration.query.table_rows + 2) // 3, 256),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    scales = torch.empty((weight.shape[0], 8), dtype=torch.uint8, device=device)
    ids = torch.full((2, 24), -1, dtype=torch.int64, device=device)
    out = torch.empty((2, 6144), dtype=torch.bfloat16, device=device)
    count = torch.tensor([1], dtype=torch.int32, device=device)
    row = 1
    weight.zero_()
    weight[row].fill_(2)
    scale = torch.tensor(
        [0, 1, 126, 127, 128, 253, 255, 127], dtype=torch.uint8, device=device
    )
    scales.zero_()
    scales[row].copy_(scale)
    shard_rows = weight.shape[0]
    ids[0, ::3] = shard_rows + row

    def prepare_call(state):
        before = out.clone()
        binding = _impl._bind_lookup_state(
            state,
            weight=weight,
            scales=scales.view(torch.float8_e8m0fnu),
            hash_ids=ids,
            num_tokens=count,
            out=out,
        )
        return PreparedCall(
            run=lambda: state.run_lookup(binding, 1, clear_tail=True),
            restore=lambda: out.copy_(before),
        )

    session = PreparationSession(device=device, autotune=False, compile_workers=2)
    result = session.prepare(
        (declaration.request(name="engram-lookup", prepare_call=prepare_call),)
    )
    try:
        binding = engram.bind_lookup(
            declaration,
            weight=weight,
            scales=scales.view(torch.float8_e8m0fnu),
            hash_ids=ids,
            num_tokens=count,
            out=out,
        )
        torch.compile(
            lambda: engram.run_lookup(binding, token_count=1), fullgraph=True
        )()
        expected = (
            2 * scale.view(torch.float8_e8m0fnu).float().repeat_interleave(32)
        ).to(torch.bfloat16)
        torch.testing.assert_close(
            out[0].view(24, 256)[::3],
            expected.expand(8, -1),
            rtol=0,
            atol=0,
            equal_nan=True,
        )
        assert torch.count_nonzero(out[0].view(24, 256)[1::3]) == 0
    finally:
        result.close()
        session.close()


def test_run_lookups_overlaps_disk_reads_and_matches_sequential(tmp_path):
    """Batched lookups over two disk tables equal the tables read one by one."""
    from contextlib import ExitStack

    device = require_b12x()
    plan = _declaration(
        device,
        tokens=3,
        rank=1,
        tp=3,
        invocation={
            "operation": "lookup",
            "compact_rows": True,
            "resident_scales": False,
        },
    )
    rows = plan.query.table_rows
    tables_data = []
    for k in range(2):
        weights = (
            torch.arange(rows * 256, dtype=torch.float32)
            .add(k * 5)
            .remainder(15)
            .sub(7)
        )
        weights = weights.reshape(rows, 256).to(torch.float8_e4m3fn)
        scales = (
            torch.arange(rows * 8)
            .add(k)
            .remainder(5)
            .add(125)
            .to(torch.uint8)
            .reshape(rows, 8)
        )
        paths = [tmp_path / f"weights{k}.bin", tmp_path / f"scales{k}.bin"]
        for path, data in zip(paths, (weights, scales)):
            path.write_bytes(bytes(4093) + data.view(torch.uint8).numpy().tobytes())
        tables_data.append((weights, scales, paths))
    ids = [torch.full((3, 24), -1, dtype=torch.int64, device=device) for _ in range(2)]
    count = torch.tensor([3], dtype=torch.int32, device=device)
    outs = [
        torch.full((3, 6144), 73, dtype=torch.bfloat16, device=device) for _ in range(2)
    ]
    states = []
    with ExitStack() as resources:
        session = resources.enter_context(
            PreparationSession(device=device, autotune=False, compile_workers=2)
        )

        def prepare_call(state):
            states.append(state)
            return PreparedCall(run=lambda: None)

        resources.enter_context(
            session.prepare(
                (plan.request(name="engram-disk-batch", prepare_call=prepare_call),)
            )
        )
        tables = []
        for weights, scales, paths in tables_data:
            table = engram.DiskTable(states[-1], queue_depth=4)
            resources.callback(table.close)
            for scale, path in zip((False, True), paths):
                table.add_shard(0, str(path), 4093, scale=scale)
            tables.append(table)
        bindings = [
            engram.bind_lookup(plan, disk_table=t, hash_ids=i, num_tokens=count, out=o)
            for t, i, o in zip(tables, ids, outs)
        ]
        start, end = tables[0].state.shard_start, min(tables[0].state.shard_end, rows)
        cases = (
            torch.tensor(
                [start, end - 1, start, start - 1, end, -1, start + 3, start + 17],
                device=device,
            )
            .repeat(9)
            .reshape(3, 24)
        )
        for live in (3, 1, 2):
            for k in range(2):
                ids[k].copy_(cases.roll(k + live, dims=1))
                outs[k].fill_(73)
            count.fill_(live)
            engram.run_lookups(bindings, [live, live])
            torch.cuda.synchronize(device)
            for k, (weights, scales, _) in enumerate(tables_data):
                expected = torch.zeros((3, 24, 256), dtype=torch.bfloat16)
                cpu_ids = ids[k].cpu()
                valid = (cpu_ids[:live] >= start) & (cpu_ids[:live] < end)
                selected = cpu_ids[:live][valid]
                expected[:live][valid] = (
                    weights.float()[selected]
                    * scales[selected]
                    .view(torch.float8_e8m0fnu)
                    .float()
                    .repeat_interleave(32, dim=1)
                ).to(torch.bfloat16)
                torch.testing.assert_close(
                    outs[k].cpu(), expected.flatten(1), rtol=0, atol=0
                )


@torch.inference_mode()
@pytest.mark.parametrize("resident_scales", [False, True])
def test_disk_lookup_matches_varied_rows_with_graph_replay_and_stream_reuse(
    resident_scales,
    tmp_path,
    monkeypatch,
):
    from contextlib import ExitStack
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = require_b12x()
    plan = _declaration(
        device,
        tokens=3,
        rank=1,
        tp=3,
        invocation={
            "operation": "lookup",
            "compact_rows": True,
            "resident_scales": resident_scales,
        },
    )
    rows = plan.query.table_rows
    weights = (
        torch.arange(rows * 256, dtype=torch.float32)
        .remainder(15)
        .sub(7)
        .reshape(rows, 256)
        .to(torch.float8_e4m3fn)
    )
    scales = (
        torch.arange(rows * 8).remainder(5).add(125).to(torch.uint8).reshape(rows, 8)
    )
    paths = [tmp_path / "weights.bin", tmp_path / "scales.bin"]
    for path, data in zip(paths, (weights, scales)):
        path.write_bytes(bytes(4093) + data.view(torch.uint8).numpy().tobytes())
    ids = torch.full((3, 24), -1, dtype=torch.int64, device=device)
    count = torch.tensor([3], dtype=torch.int32, device=device)
    out = torch.full((3, 6144), 73, dtype=torch.bfloat16, device=device)
    tables = []
    with ExitStack() as resources:
        session = resources.enter_context(
            PreparationSession(device=device, autotune=False, compile_workers=2)
        )

        def prepare_call(state):
            table = engram.DiskTable(
                state, queue_depth=2, resident_scales=resident_scales
            )
            resources.callback(table.close)
            for scale, path in zip((False, True), paths):
                table.add_shard(0, str(path), 4093, scale=scale)
            tables.append(table)
            trial = _impl._bind_lookup_state(
                state, disk_table=table, hash_ids=ids, num_tokens=count, out=out
            )

            def run():
                with table._cache.transaction():
                    table._cache.read_rows(ids, 72)
                    state.run_lookup(trial, 3, clear_tail=True)

            return PreparedCall(run=run)

        resources.enter_context(
            session.prepare(
                (plan.request(name="engram-disk", prepare_call=prepare_call),)
            )
        )
        table = tables[-1]
        binding = engram.bind_lookup(
            plan, disk_table=table, hash_ids=ids, num_tokens=count, out=out
        )
        start, end = table.state.shard_start, min(table.state.shard_end, rows)
        cases = (
            torch.tensor(
                [start, end - 1, start, start - 1, end, -1, start + 3, start + 17],
                device=device,
            )
            .repeat(9)
            .reshape(3, 24)
        )
        ids.copy_(cases)
        engram.run_lookup(binding)
        consumed = torch.empty_like(out)
        graph = torch.cuda.CUDAGraph()
        resources.callback(graph.reset)
        with session.capture(), torch.cuda.graph(graph):
            torch.mul(out, 2, out=consumed)
        pointers = out.data_ptr(), table.weight.data_ptr(), table.scale_bytes.data_ptr()
        streams = [torch.cuda.Stream(device=device) for _ in range(2)]
        for iteration, live in enumerate([3, 1, 0, 2, 3]):
            with (
                torch.cuda.stream(streams[iteration % 2]),
                kernel_resolution_guard("disk lookup reuses prepared programs"),
            ):
                count.fill_(live)
                ids.copy_(cases.roll(iteration, dims=1))
                out.fill_(73)
                engram.run_lookup(binding, token_count=live)
                graph.replay()
                streams[iteration % 2].synchronize()
            expected = torch.zeros((3, 24, 256), dtype=torch.bfloat16)
            cpu_ids = ids.cpu()
            valid = (cpu_ids[:live] >= start) & (cpu_ids[:live] < end)
            selected = cpu_ids[:live][valid]
            expected[:live][valid] = (
                weights.float()[selected]
                * scales[selected]
                .view(torch.float8_e8m0fnu)
                .float()
                .repeat_interleave(32, dim=1)
            ).to(torch.bfloat16)
            torch.testing.assert_close(out.cpu(), expected.flatten(1), rtol=0, atol=0)
            torch.testing.assert_close(
                consumed.cpu(), expected.flatten(1) * 2, rtol=0, atol=0
            )
            assert pointers == (
                out.data_ptr(),
                table.weight.data_ptr(),
                table.scale_bytes.data_ptr(),
            )
        with monkeypatch.context() as patch:
            patch.setattr(
                table._cache,
                "read_rows",
                lambda *a: pytest.fail("consumer replay cannot read disk"),
            )
            graph.replay()
            torch.cuda.synchronize(device)
        if table._cache._gds:
            assert table._cache.weight_host is None
            assert (table._scale_owner is not None) == resident_scales
