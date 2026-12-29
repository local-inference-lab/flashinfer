"""A failed lazy (first-use) preparation drops only the programs it added."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.compile_plan import ProgramKey
from b12x._lib.program_cache import (
    discard_added_programs,
    program_cache,
    program_cache_snapshot,
    register_program_cache,
)


class _Program:
    """Fake compiled program exposed via ``__b12x_programs__``."""

    def __init__(self, name):
        self.__b12x_programs__ = (ProgramKey("cute", f"fake-{name}", name),)


def test_discard_removes_only_entries_added_after_the_snapshot():
    @program_cache
    def compile_fake(name):
        if name == "boom":
            raise RuntimeError("compiler failed half-way")
        return _Program(name)

    mapping, mirror = {}, {}
    register_program_cache(mapping, mirrors=(mirror,))
    old = compile_fake("old")
    mapping["old"] = old
    snapshot = program_cache_snapshot()

    new = compile_fake("new")
    live = compile_fake("live")
    mapping["new"], mirror["new"] = new, "derived"
    with pytest.raises(RuntimeError):
        compile_fake("boom")
    other = compile_fake("other")
    owned = new.__b12x_programs__ + live.__b12x_programs__

    removed = discard_added_programs(snapshot, owned, keep=live.__b12x_programs__)
    assert removed == 2
    assert compile_fake("old") is old
    assert compile_fake("live") is live
    assert compile_fake("other") is other
    assert compile_fake("new") is not new
    assert mapping == {"old": old} and "new" not in mirror

    later = program_cache(lambda name: _Program(name))
    stale = later("late")
    discard_added_programs(snapshot, stale.__b12x_programs__)
    assert later("late") is not stale


def test_discard_preserves_triton_jit_registered_after_snapshot(monkeypatch):
    """Lazily discovered Triton JITs absent from snapshot are never evicted."""
    from b12x._lib import compile_plan

    preexisting_prog = _Program("captured-triton")
    known_old = _Program("known-old")
    known_new = _Program("known-new")

    class _FakeTritonJIT:
        def __init__(self, kernel_cache, key_cache):
            self.device_caches = {0: (kernel_cache, key_cache, None, None)}

    known_kernels = {"k_old": known_old}
    known_keys = {("sig_old",): "k_old"}
    known_jit = _FakeTritonJIT(known_kernels, known_keys)

    late_kernels = {"k_cap": preexisting_prog}
    late_keys = {("sig_cap",): "k_cap"}
    late_jit = _FakeTritonJIT(late_kernels, late_keys)

    native_jits = {known_jit}
    monkeypatch.setattr(compile_plan, "_NATIVE_JITS", native_jits)

    snapshot = program_cache_snapshot()

    # Known JIT gains a new entry; an untracked JIT with a pre-existing kernel
    # enters _NATIVE_JITS only after the snapshot.
    known_kernels["k_new"] = known_new
    known_keys[("sig_new",)] = "k_new"
    native_jits.add(late_jit)

    owned = known_new.__b12x_programs__ + preexisting_prog.__b12x_programs__
    removed = discard_added_programs(snapshot, owned)

    assert removed == 1
    assert known_kernels == {"k_old": known_old}
    assert known_keys == {("sig_old",): "k_old"}
    assert late_kernels == {"k_cap": preexisting_prog}
    assert late_keys == {("sig_cap",): "k_cap"}


def test_reclaim_programs_validation_and_autotune_guards(tmp_path, monkeypatch):
    """reclaim_programs requires bool and disables pressure/OOM eviction."""
    from contextlib import nullcontext
    from dataclasses import replace

    from b12x._lib import program_cache
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.device import DetectedDevice
    from b12x.preparation import session as session_mod
    from tests.experimental.b12x.preparation.test_device_reclaim import (
        contract,
        declaration,
        request,
    )

    with pytest.raises(TypeError, match="reclaim_programs must be a bool"):
        PreparationSession(
            device=DetectedDevice(None, None),
            cache_dir=tmp_path,
            autotune=False,
            compile_workers=0,
            reclaim_programs="false",
        )

    evicted = []
    reclaimed = []
    monkeypatch.setattr(
        session_mod,
        "evict_unretained",
        lambda keep: evicted.append(frozenset(keep)) or 0,
    )
    monkeypatch.setattr(
        program_cache,
        "reclaim_device_memory",
        lambda keep, *, stack_limit: reclaimed.append((frozenset(keep), stack_limit)),
    )
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda ordinal: (256 << 20, 96 << 30)
    )

    with PreparationSession(
        device=DetectedDevice(None, None),
        cache_dir=tmp_path,
        autotune=True,
        compile_workers=0,
        reclaim_programs=False,
    ) as engine:
        job = engine.begin((request(name="no_reclaim", tuning=contract()),))
        job._benchmarked = 2
        monkeypatch.setattr(engine, "device", DetectedDevice(0, None))
        monkeypatch.setattr(engine, "_synchronize", lambda: None)
        monkeypatch.setattr(engine, "_gpu_scope", nullcontext)
        assert job._maybe_reclaim_device_pressure() is False
        job._reclaim_device_pressure(release_eviction=True)
        assert evicted == []
        assert reclaimed == []

    # OOM during _instantiate does not reclaim or retry when reclaim_programs=False.
    attempts = []

    def always_oom(selection, device):
        attempts.append(1)
        raise torch.OutOfMemoryError("CUDA out of memory")

    plan = replace(
        declaration(tuning=contract(values=(2,))),
        _materialize=always_oom,
    )
    item = plan.request(
        name="lazy_oom",
        prepare_call=lambda state: PreparedCall(run=lambda: state),
    )
    with PreparationSession(
        device=DetectedDevice(None, None),
        cache_dir=tmp_path,
        autotune=False,
        compile_workers=0,
        reclaim_programs=False,
    ) as engine:
        with pytest.raises(torch.OutOfMemoryError, match="lazy_oom failed to prepare"):
            engine.prepare((item,))
        assert len(attempts) == 1
        assert evicted == []
        assert reclaimed == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_failed_first_use_preparation_keeps_earlier_programs_and_graphs():
    """Failed lazy preparation drops only newly compiled programs and keeps live graphs valid."""
    from b12x.gemm import blockscaled
    from b12x.preparation import PreparedCall, prepare_default
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    generator = torch.Generator(device=device).manual_seed(17)

    def weight(n, k):
        raw = torch.randn(n, k, device=device, generator=generator).to(
            torch.float8_e4m3fn
        )
        scales = torch.full((n, k // 32), 127, device=device, dtype=torch.uint8)
        return blockscaled.pack_mxfp8_linear_weight(raw, scales)

    def plan_for(x, w):
        return blockscaled.plan(
            blockscaled.query_from_call(x, w, activation_mode="a16")
        )

    x_a = torch.randn(8, 512, device=device, generator=generator, dtype=torch.bfloat16)
    w_a = weight(256, 512)
    plan_a = plan_for(x_a, w_a)
    expected_a = blockscaled.mm(x_a, w_a, plan=plan_a)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = blockscaled.mm(x_a, w_a, plan=plan_a)

    x_b = torch.randn(8, 1024, device=device, generator=generator, dtype=torch.bfloat16)
    w_b = weight(384, 1024)
    plan_b = plan_for(x_b, w_b)
    snapshot = program_cache_snapshot()

    def failing_call(state):
        raise RuntimeError("preparation failed after compilation")

    with pytest.raises(RuntimeError, match="after compilation"):
        prepare_default(plan_b.request(name="fails", prepare_call=failing_call))
    after = program_cache_snapshot()
    a_programs = set(plan_a.prepared.programs)
    from b12x._lib.compile_plan import program_keys

    left = set()
    for entries, keys in after.values():
        known = snapshot.get(id(entries))
        before = known[1] if known is not None and known[0] is entries else set()
        for key in keys - before:
            left |= set(program_keys(entries[key])) - a_programs
    assert not left, left

    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, expected_a)
    plan_b = plan_for(x_b, w_b)
    prepare_default(
        plan_b.request(name="ok", prepare_call=lambda s: PreparedCall(run=lambda: None))
    )
    out_b = blockscaled.mm(x_b, w_b, plan=plan_b)
    assert out_b.shape == (8, 384)
    assert torch.isfinite(out_b.float()).all()


def test_track_live_kernel_reentrant_gc_cleanup_no_deadlock_or_orphan():
    """Re-entrant weakref GC cleanup inside _LIVE_PROGRAMS_LOCK must neither
    deadlock nor orphan newly tracked kernels for the same ProgramKey."""
    import gc
    from b12x._lib import compile_plan as cp

    class _DummyKernel:
        pass

    program = cp.ProgramKey(dialect="test", key="reentrant-gc-key")
    registry: dict[cp.ProgramKey, dict[int, object]] = {}

    # Seed one kernel that becomes collectible, then verify a re-entrant
    # cleanup triggered while _LIVE_PROGRAMS_LOCK is held does not deadlock
    # and does not orphan a live kernel tracked for the same ProgramKey.
    k_dead = _DummyKernel()
    cp._track_live_kernel(registry, program, k_dead)
    assert cp._live_kernels_for(registry, program) == (k_dead,)

    # Simulate cyclic GC triggering weakref cleanup while _LIVE_PROGRAMS_LOCK is held.
    with cp._LIVE_PROGRAMS_LOCK:
        del k_dead
        gc.collect()
        assert program not in registry
        k_live = _DummyKernel()
        cp._track_live_kernel(registry, program, k_live)

    assert cp._live_kernels_for(registry, program) == (k_live,)

    # Simulate bucket replacement during re-entrant cleanup: _untrack_live_kernel
    # must only remove registry[program] when it still holds the emptied bucket.
    k_live2 = _DummyKernel()
    cp._track_live_kernel(registry, program, k_live2)
    cp._untrack_live_kernel(registry, program, k_live)
    assert cp._live_kernels_for(registry, program) == (k_live2,)
    cp._untrack_live_kernel(registry, program, k_live2)
    assert program not in registry
