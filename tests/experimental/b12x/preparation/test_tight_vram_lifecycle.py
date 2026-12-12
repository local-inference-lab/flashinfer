"""Tests for warm fast-path, shard playoff, collective batching, and tight-VRAM lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compile_plan import ProgramKey
from b12x._lib.compile_pool import CompilationPlan, CompileJob
from b12x.comm.pcie._collective_tuning import (
    CollectiveConfig,
    coarse_active_blocks,
    select_collective_coarse_indices,
    select_collective_polish_indices,
    select_collective_refinement_indices,
)
from b12x.preparation import (
    CollectiveRequirement,
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    TuningCacheRequirement,
    TuningRequirement,
)
from b12x.preparation import _collective, _discovery, _measurement
from b12x.preparation._cache import SelectionCache
from b12x.preparation._race_cache import RaceCache
from .test_defaults import Config, contract
from .test_scratch_limit import _request as _scratch_request
from .test_session import _deterministic_timer, declaration, session


def _fake_device(ordinal: int = 0) -> DetectedDevice:
    return DetectedDevice(
        None,
        DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA RTX PRO 6000 Blackwell"),
        f"gpu-uuid-{ordinal}",
        101376,
        102400,
    )


def _warm_session(tmp_path: Path, monkeypatch, *, rank: int = 0, **kwargs):
    from b12x.preparation import session as session_mod

    monkeypatch.setattr(_discovery, "_compiler_context", lambda cc: ("toolchain", cc))
    monkeypatch.setattr(session_mod, "_compiler_context", lambda cc: ("toolchain", cc))
    engine = PreparationSession(device=_fake_device(rank), compile_workers=0, **kwargs)
    engine._cache = SelectionCache(
        tmp_path, {"schema_version": 23, "tuning_cache_version": 1}
    )
    return engine


def _run_sharded_sessions(
    engines, requests_by_rank, *, step_log=None, collective_log=None
):
    """Drive multiple PreparationSessions together with full cache/tuning/collective exchanges."""
    jobs = [
        engine.begin(reqs)
        for engine, reqs in zip(engines, requests_by_rank, strict=True)
    ]
    auths = [{} for _ in jobs]
    states = [job.advance(**auth) for job, auth in zip(jobs, auths, strict=True)]
    while not all(state.done for state in states):
        progressed = False
        for i, (job, state) in enumerate(zip(jobs, states, strict=True)):
            if state.done:
                continue
            if (
                state.ready_cache is None
                and not state.ready_tuning
                and state.ready_collective_tuning is None
                and not state.ready_collectives
            ):
                states[i] = job.advance()
                progressed = True
        if progressed:
            continue

        if all(state.ready_cache is not None for state in states):
            snapshots = tuple(state.ready_cache for state in states)
            if step_log is not None:
                step_log.append(("cache", snapshots[0].digest is not None))
            states = [job.advance(cache=snapshots) for job in jobs]
            continue

        if all(state.ready_collective_tuning is not None for state in states):
            reqs = tuple(state.ready_collective_tuning for state in states)
            if step_log is not None:
                step_log.append(("collective_tuning", reqs[0].step))
            if collective_log is not None:
                collective_log.append(reqs)
            states = [job.advance(collective_tuning=reqs) for job in jobs]
            continue

        if all(state.ready_tuning for state in states):
            by_key: dict[str, list[TuningRequirement]] = {}
            for state in states:
                for item in state.ready_tuning:
                    by_key.setdefault(item.key, []).append(item)
            winners = []
            for key, items in by_key.items():
                valid = [item for item in items if item.assignment is not None]
                best = min(
                    valid, key=lambda item: (item.latency_us, item.candidate_index)
                )
                winners.append(
                    replace(
                        best,
                        rejected_count=sum(item.rejected_count for item in items),
                    )
                )
            if step_log is not None:
                step_log.append(("tuning", tuple(by_key)))
            states = [job.advance(tuning=tuple(winners)) for job in jobs]
            continue

        if all(state.ready_collectives for state in states):
            key = states[0].ready_collectives[0].key
            if step_log is not None:
                step_log.append(("collective", key))
            states = [job.advance(collective_key=key) for job in jobs]
            continue

        raise AssertionError(f"Sharded sessions deadlocked in states: {states}")
    return [job.result() for job in jobs]


class _LatencyTolerancePolicy:
    def __init__(self, tolerance: float = 0.15, name: str = "prefer_small_scratch"):
        self.tolerance = tolerance
        self.confirmation_margin = 1.0 + float(tolerance)
        self.identity = {
            "policy": name,
            "tolerance": tolerance,
            "confirmation_margin": self.confirmation_margin,
        }

    def choose(self, entries, reference):
        fastest = min(entry[0] for entry in entries)
        if reference is not None:
            fastest = min(fastest, reference)
        eligible = [
            pos
            for pos, entry in enumerate(entries)
            if entry[0] <= fastest * (1.0 + self.tolerance)
        ]
        return min(
            eligible,
            key=lambda pos: (entries[pos][2], entries[pos][0], entries[pos][1]),
        )


def _latency_timer(monkeypatch, latencies_by_width, *, record_eliminate=None):
    def prepare(calls, **kwargs):
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    def measure(race, **kwargs):
        if record_eliminate is not None:
            record_eliminate.append(kwargs.get("eliminate"))
        yield
        latencies = tuple(
            float(latencies_by_width[call.output // 3]) for call in race.calls
        )
        rounds = int(kwargs.get("rounds", 3))
        return _measurement.RaceMeasurements(
            latencies,
            0,
            scored_rounds=tuple(rounds for _ in race.calls),
        )

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
    monkeypatch.setattr(_measurement, "measure_race_steps", measure)


def test_warm_fast_path_skips_configure_search_and_discovery(tmp_path, monkeypatch):
    from b12x.preparation.tuning import TuningContract

    _deterministic_timer(monkeypatch)
    search_flags: list[bool] = []
    tuning = contract(default=1, values=(1, 2, 4))
    original_configure = TuningContract.configure

    def tracked_configure(self, query, *, device=None, override=None, search=True):
        if self is tuning:
            search_flags.append(bool(search))
        return original_configure(
            self, query, device=device, override=override, search=search
        )

    monkeypatch.setattr(TuningContract, "configure", tracked_configure)

    with _warm_session(tmp_path, monkeypatch, warm_fast_path=True) as engine1:
        item1 = _scratch_request("op", tuning=tuning, scale=128)
        res1 = engine1.prepare((item1,))
        assert res1.selections["op"].source == "tuned"
        assert res1.selections["op"].config == Config(2)
        assert res1.benchmarked_candidates == 3

    search_flags.clear()
    with _warm_session(tmp_path, monkeypatch, warm_fast_path=True) as engine2:
        item2 = _scratch_request("op", tuning=tuning, scale=128)
        res2 = engine2.prepare((item2,))
        assert res2.selections["op"].source == "cached"
        assert res2.selections["op"].config == Config(2)
        assert res2.cache_hits == 1
        assert res2.benchmarked_candidates == 0
        # Warm fast-path bypassed configure(search=True).
        assert search_flags == [False]

    search_flags.clear()
    with _warm_session(tmp_path, monkeypatch) as engine3:
        assert engine3.warm_fast_path is False
        assert engine3.shard_playoff is False
        assert engine3.staged_collective_search is False
        assert engine3.rounds == 15
        item3 = _scratch_request("op", tuning=tuning, scale=128)
        res3 = engine3.prepare((item3,))
        assert res3.selections["op"].source == "cached"
        # Default warm_fast_path=False preserves full discovery (search=True).
        assert search_flags == [True]


def test_warm_fast_path_coalesced_bindings_do_not_crash_or_reuse_wrong_catalog(
    tmp_path, monkeypatch
):
    """Autobot Blocker #1 counterexample: single binding -> coalesced tighter binding."""
    _latency_timer(monkeypatch, {1: 40.0, 2: 20.0, 4: 10.0})
    tuning = contract(default=1, values=(1, 2, 4))

    # Session 1: single binding scale=128, scratch_limit=512 -> width=4 fits (512 <= 512) and wins.
    with _warm_session(tmp_path, monkeypatch, warm_fast_path=True) as engine1:
        engine1.configure_scratch_limit(512)
        first = _scratch_request("first", tuning=tuning, scale=128)
        res1 = engine1.prepare((first,))
        assert res1.selections["first"].config == Config(4)
        assert res1.coverage["first"]["scratch_ineligible_count"] == 0

    # Session 2: coalesced (first, second) where second has scale=256 (width=4 -> 1024 > 512).
    # Must NOT hit first's warm record or crash with CandidateResourceIneligibleError.
    with _warm_session(tmp_path, monkeypatch, warm_fast_path=True) as engine2:
        engine2.configure_scratch_limit(512)
        first2 = _scratch_request("first", tuning=tuning, scale=128)
        second2 = _scratch_request("second", tuning=tuning, scale=256)
        env = engine2.candidate_memory_envelope((first2, second2))
        assert env.scratch_nbytes == 512
        res2 = engine2.prepare((first2, second2))
        assert res2.selections["first"].config == Config(2)
        assert res2.selections["second"].config == Config(2)
        assert res2.coverage["first"]["scratch_ineligible_count"] == 1
        assert res2.benchmarked_candidates == 2

    # Session 3: single binding scale=256 with scratch_limit=512 must also miss first's warm record.
    with _warm_session(tmp_path, monkeypatch, warm_fast_path=True) as engine3:
        engine3.configure_scratch_limit(512)
        second_only = _scratch_request("second", tuning=tuning, scale=256)
        res3 = engine3.prepare((second_only,))
        assert res3.selections["second"].config == Config(2)
        assert res3.coverage["second"]["scratch_ineligible_count"] == 1


def test_warm_fast_path_invalidates_on_compile_jobs_change_and_digest_mismatch(
    tmp_path, monkeypatch
):
    from b12x.preparation import session as session_mod

    _deterministic_timer(monkeypatch)
    tuning = contract(default=1, values=(1, 2, 4))

    def fake_describe(job):
        tag = job.args[0]
        return CompilationPlan(job, (ProgramKey("cute", f"prog-{tag}"),))

    monkeypatch.setattr(session_mod, "describe_compilation", fake_describe)
    monkeypatch.setattr(session_mod, "compiled_program_available", lambda p: True)

    def make_req(tag_fn):
        base = _scratch_request("op", tuning=tuning, scale=128)
        return replace(
            base,
            plan=replace(
                base.plan,
                _compile_jobs=lambda config, device: (
                    CompileJob.create(
                        "b12x.norm._vision_preparation:compile_vision",
                        tag_fn(config),
                    ),
                ),
            ),
        )

    # Session 1 populates warm record for tag v1.
    with _warm_session(tmp_path, monkeypatch, warm_fast_path=True) as engine1:
        res1 = engine1.prepare((make_req(lambda c: f"v1-{c.width}"),))
        assert res1.selections["op"].source == "tuned"

    # Corrupt winner_jobs_digest in SQLite: warm lookup must reject and fall back cleanly.
    with _warm_session(tmp_path, monkeypatch, warm_fast_path=True) as engine2:
        rc = engine2._race_progress_cache()
        rows = rc.connection.execute(
            "SELECT key, payload FROM warm_declarations_v1"
        ).fetchall()
        assert len(rows) == 1
        import json

        key, payload = rows[0]
        record = json.loads(payload)
        record["winner_jobs_digest"] = "0" * 64
        rc.save_warm_declaration(key, record)

        from b12x.preparation.tuning import TuningContract

        search_flags = []
        orig = TuningContract.configure

        def track(self, query, *, device=None, override=None, search=True):
            if self is tuning:
                search_flags.append(bool(search))
            return orig(self, query, device=device, override=override, search=search)

        monkeypatch.setattr(TuningContract, "configure", track)
        res2 = engine2.prepare((make_req(lambda c: f"v1-{c.width}"),))
        assert res2.selections["op"].source == "cached"
        # Mismatch rejected warm hit and fell back to search=True.
        assert search_flags == [True]

    # Changing _compile_jobs closure output (v2) must reject warm hit AND re-race for new program keys!
    with _warm_session(tmp_path, monkeypatch, warm_fast_path=True) as engine3:
        res3 = engine3.prepare((make_req(lambda c: f"v2-{c.width}"),))
        assert res3.selections["op"].source == "tuned"
        assert res3.benchmarked_candidates == 3


def test_warm_fast_path_multi_rank_agrees_without_desync(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)
    tuning = contract(default=1, values=(1, 2, 4))

    # Populate rank 0's local cache directory only (rank 1 starts cold with separate dir).
    dir0 = tmp_path / "rank0"
    dir1 = tmp_path / "rank1"
    with _warm_session(dir0, monkeypatch, rank=0, warm_fast_path=True) as pre:
        pre.prepare((_scratch_request("op", tuning=tuning, scale=128),))

    # Case A: shard_playoff=False -> local warm shortcut does NOT unilaterally fire on sharded ranks.
    e0 = _warm_session(
        dir0, monkeypatch, rank=0, warm_fast_path=True, shard_playoff=False
    )
    e1 = _warm_session(
        dir1, monkeypatch, rank=1, warm_fast_path=True, shard_playoff=False
    )
    try:
        e0.configure_tuning_shard(0, (0, 1))
        e1.configure_tuning_shard(1, (0, 1))
        steps = []
        r0, r1 = _run_sharded_sessions(
            (e0, e1),
            (
                (_scratch_request("op", tuning=tuning, scale=128),),
                (_scratch_request("op", tuning=tuning, scale=128),),
            ),
            step_log=steps,
        )
        assert r0.selections["op"].config == r1.selections["op"].config == Config(2)
        assert ("collective_tuning", "warm_agree") not in steps
    finally:
        e0.close()
        e1.close()

    # Case B: shard_playoff=True -> rank 0 has warm record, rank 1 has none -> warm_agree falls back
    # symmetrically without deadlock, and TuningContract.configure(..., search=True) runs!
    from b12x.preparation.tuning import TuningContract

    configure_searches: list[bool] = []
    real_configure = TuningContract.configure

    def _spy_configure(self, *args, **kwargs):
        configure_searches.append(bool(kwargs.get("search", True)))
        return real_configure(self, *args, **kwargs)

    monkeypatch.setattr(TuningContract, "configure", _spy_configure)

    dir1_fresh = tmp_path / "rank1_fresh"
    e0 = _warm_session(
        dir0, monkeypatch, rank=0, warm_fast_path=True, shard_playoff=True
    )
    e1 = _warm_session(
        dir1_fresh, monkeypatch, rank=1, warm_fast_path=True, shard_playoff=True
    )
    try:
        e0.configure_tuning_shard(0, (0, 1))
        e1.configure_tuning_shard(1, (0, 1))
        steps = []
        r0, r1 = _run_sharded_sessions(
            (e0, e1),
            (
                (_scratch_request("op", tuning=tuning, scale=128),),
                (_scratch_request("op", tuning=tuning, scale=128),),
            ),
            step_log=steps,
        )
        assert ("collective_tuning", "warm_agree") in steps
        assert r0.selections["op"].config == r1.selections["op"].config == Config(2)
        assert r0.selections["op"].source == "cached"
        assert r1.selections["op"].source == "cached"
        assert True in configure_searches
    finally:
        e0.close()
        e1.close()

    # Case C: both ranks now have matching warm records -> both commit warm_hit via warm_agree
    # with search=False only!
    configure_searches.clear()
    e0 = _warm_session(
        dir0, monkeypatch, rank=0, warm_fast_path=True, shard_playoff=True
    )
    e1 = _warm_session(
        dir1_fresh, monkeypatch, rank=1, warm_fast_path=True, shard_playoff=True
    )
    try:
        e0.configure_tuning_shard(0, (0, 1))
        e1.configure_tuning_shard(1, (0, 1))
        steps = []
        r0, r1 = _run_sharded_sessions(
            (e0, e1),
            (
                (_scratch_request("op", tuning=tuning, scale=128),),
                (_scratch_request("op", tuning=tuning, scale=128),),
            ),
            step_log=steps,
        )
        assert ("collective_tuning", "warm_agree") in steps
        assert r0.cache_hits == 1 and r1.cache_hits == 1
        assert r0.benchmarked_candidates == 0 and r1.benchmarked_candidates == 0
        assert configure_searches and all(s is False for s in configure_searches)
    finally:
        e0.close()
        e1.close()


def test_shard_playoff_opt_in_and_coordinator_none_guard(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)
    tuning = contract(default=1, values=(1, 2, 4))

    # Default shard_playoff is False even when collective_barrier is supplied.
    with session(tmp_path / "optin", collective_barrier=lambda k, r: None) as eng:
        assert eng.shard_playoff is False
        eng.configure_tuning_shard(0, (0, 1))
        job = eng.begin((_scratch_request("op", tuning=tuning),))
        assert job._shard_playoff_enabled() is False
        job.close()

    # With shard_playoff=True and coordinator=None, prepare() raises ValueError (not TypeError).
    with session(tmp_path / "guard", shard_playoff=True) as eng:
        eng.configure_tuning_shard(0, (0, 1))
        with pytest.raises(
            ValueError, match="sharded preparation requires a coordinator"
        ):
            eng.prepare((_scratch_request("op", tuning=tuning),), coordinator=None)


def test_shard_playoff_preserves_scratch_policy_winner_and_disables_elimination(
    tmp_path, monkeypatch
):
    """4-rank shard playoff: rank 3's low-scratch winner (4th by latency) must survive into playoff."""
    # Widths (8, 4, 2, 1): width=8 fastest (10.0), width=4 (10.1), width=2 (10.2),
    # width=1 (10.3, smallest scratch). Shards across 4 ranks in enumeration order:
    # rank 0 -> width 8 (10.0), rank 1 -> width 4 (10.1), rank 2 -> width 2 (10.2),
    # rank 3 -> width 1 (10.3, scratch=256B, within 10.0 * 1.15).
    # Pure raw-latency [:3] would drop width=1 before playoff!
    eliminate_calls: list[bool] = []
    _latency_timer(
        monkeypatch,
        {8: 10.0, 4: 10.1, 2: 10.2, 1: 10.3},
        record_eliminate=eliminate_calls,
    )
    tuning = contract(default=1, values=(8, 4, 2, 1))
    policy = _LatencyTolerancePolicy(tolerance=0.15)

    engines = []
    try:
        for rank in range(4):
            eng = session(tmp_path / f"r{rank}", compile_workers=0, shard_playoff=True)
            eng.configure_tuning_shard(rank, (0, 1, 2, 3))
            eng.configure_scratch_preference(policy)
            engines.append(eng)
        steps = []
        results = _run_sharded_sessions(
            engines,
            [(_scratch_request("op", tuning=tuning, scale=256),) for _ in range(4)],
            step_log=steps,
        )
        assert ("collective_tuning", "playoff_gather") in steps
        assert ("collective_tuning", "playoff_result") in steps
        # Playoff measurement must run with eliminate=False.
        assert False in eliminate_calls
        # Rank 3's low-scratch champion (width=1) was preserved and won the playoff on all ranks!
        for res in results:
            assert res.selections["op"].config == Config(1)
    finally:
        for eng in engines:
            eng.close()


def test_configure_scratch_preference_reselects_from_retained_checkpoint(
    tmp_path, monkeypatch
):
    _latency_timer(monkeypatch, {1: 10.4, 2: 10.2, 4: 10.0})
    tuning = contract(default=1, values=(1, 2, 4))

    # Session 1: fastest wins (width=4); checkpoint is retained in races_v1 after flush().
    with session(tmp_path, compile_workers=0) as eng1:
        res1 = eng1.prepare((_scratch_request("op", tuning=tuning, scale=256),))
        assert res1.selections["op"].config == Config(4)
        assert res1.benchmarked_candidates == 3

    # Session 2: configure_scratch_preference picks smallest scratch within 10% (width=1)
    # directly from the retained policy-free checkpoint without re-benchmarking any candidate!
    with session(tmp_path, compile_workers=0) as eng2:
        eng2.configure_scratch_preference(_LatencyTolerancePolicy(tolerance=0.10))
        res2 = eng2.prepare((_scratch_request("op", tuning=tuning, scale=256),))
        assert res2.selections["op"].config == Config(1)
        assert res2.benchmarked_candidates == 0
        assert res2.restored_candidates == 3


def test_selection_cache_digest_reconcile_and_missing_vs_empty_parity(tmp_path):
    identity = {"schema_version": 23, "tuning_cache_version": 1}
    missing = SelectionCache(tmp_path / "missing", identity)
    empty = SelectionCache(tmp_path / "empty", identity)
    empty.path.parent.mkdir(parents=True, exist_ok=True)
    empty.path.write_text(
        '{"identity":{"schema_version":23,"tuning_cache_version":1},"records":{}}'
    )
    empty_reloaded = SelectionCache(tmp_path / "empty", identity)

    # Missing file and empty-{} file produce the exact same sha256 digest!
    d_missing = missing.snapshot_digest()
    d_empty = empty_reloaded.snapshot_digest()
    assert d_missing["sha256"] == d_empty["sha256"]
    assert d_missing["record_count"] == d_empty["record_count"] == 0

    snap0 = TuningCacheRequirement((0, 1), identity, {}, digest=d_missing)
    snap1 = TuningCacheRequirement((0, 1), identity, {}, digest=d_empty)
    assert missing.reconcile_if_matching_digests((snap0, snap1)) is True
    assert missing._agreed_records == {}

    # Divergent record_count/sha256 returns False so full reconciliation runs.
    snap_other = TuningCacheRequirement(
        (0, 1),
        identity,
        {},
        digest={**d_empty, "sha256": "0" * 64, "record_count": 1},
    )
    assert missing.reconcile_if_matching_digests((snap0, snap_other)) is False


def test_race_cache_ledger_unbounded_default_and_opt_in_pruning(tmp_path):
    default_cache = RaceCache(tmp_path / "default.sqlite3")
    try:
        for i in range(10):
            default_cache.append_ledger(
                "k", shard_index=0, shard_count=1, session=f"s{i}", record={"i": i}
            )
        rows = default_cache.ledger_records("k")
        assert len(rows) == 10
        assert [row["record"]["i"] for row in rows] == list(range(10))
    finally:
        default_cache.close()

    bounded_cache = RaceCache(tmp_path / "bounded.sqlite3", ledger_max_per_key=3)
    try:
        for i in range(6):
            bounded_cache.append_ledger(
                "k", shard_index=0, shard_count=1, session=f"s{i}", record={"i": i}
            )
        rows = bounded_cache.ledger_records("k")
        assert len(rows) == 3
        assert [row["record"]["i"] for row in rows] == [3, 4, 5]
    finally:
        bounded_cache.close()


def test_external_closure_follows_lazy_b12x_reexports_and_fails_closed(
    tmp_path, monkeypatch
):
    from b12x._lib.source_dependencies import source_dependencies

    pkg_dir = tmp_path / "ext_lazy_test_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")
    (pkg_dir / "uses_lazy.py").write_text(
        "def build():\n    from b12x.gemm.bf16_gemv import mm\n    return mm\n"
    )
    (pkg_dir / "missing_b12x_dep.py").write_text(
        "__b12x_source_dependencies__ = ('b12x.definitely_does_not_exist_xyz',)\n"
    )
    (pkg_dir / "outside_ext_dep.py").write_text(
        "__b12x_source_dependencies__ = ('some_untracked_external_pkg.mod',)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    b12x_root = Path(_discovery.__file__).resolve().parents[1]
    deps = source_dependencies(b12x_root)

    res = _discovery._external_closure(("ext_lazy_test_pkg.uses_lazy",), deps)
    assert res is not None
    _, b12x_roots = res
    root_names = {mod for mod, _ in b12x_roots}
    assert "b12x.gemm.bf16_gemv" in root_names
    assert "b12x.gemm.bf16_gemv.api" in root_names

    # Missing required=True b12x dependency must fail closed (return None).
    assert (
        _discovery._external_closure(("ext_lazy_test_pkg.missing_b12x_dep",), deps)
        is None
    )
    # Required external dependency outside package_roots must fail closed (return None).
    assert (
        _discovery._external_closure(("ext_lazy_test_pkg.outside_ext_dep",), deps)
        is None
    )


def test_two_stage_collective_selection_helpers():
    assert coarse_active_blocks(0) == ()
    anchors = coarse_active_blocks(32, default_active=7)
    assert anchors[0] == 1 and anchors[-1] == 32 and 7 in anchors

    # Build >24 candidates across 2 implementations with a dense active_blocks axis (>10).
    candidates = []
    for impl in ("remote_push_full", "remote_push_rsag"):
        for threads in (128, 256, 512):
            for active in range(1, 17):
                cfg = CollectiveConfig(
                    implementation=impl,
                    threads=threads,
                    blocks=16,
                    active_blocks=active,
                )
                assign = FrozenMapping(
                    {
                        "implementation": impl,
                        "threads": threads,
                        "blocks": 16,
                        "submode": "",
                        "active_blocks": active,
                    }
                )
                candidates.append((assign, cfg))
    default_cfg = CollectiveConfig(
        implementation="remote_push_full", threads=256, blocks=16, active_blocks=7
    )
    coarse = select_collective_coarse_indices(candidates, default_config=default_cfg)
    assert coarse is not None
    assert 0 < len(coarse) < len(candidates)
    default_idx = next(i for i, (_, c) in enumerate(candidates) if c == default_cfg)
    assert default_idx in coarse

    # Stage 2 refinement picks unmeasured neighbors of top coarse winners.
    stage1_meas = {idx: 100.0 + idx * 0.01 for idx in coarse}
    stage1_meas[default_idx] = 10.0
    refine = select_collective_refinement_indices(candidates, stage1_meas)
    assert len(refine) > 0
    assert set(refine).isdisjoint(stage1_meas)

    # Stage 3 polish fires when a Stage-2 dense-axis candidate beats Stage 1.
    all_meas = dict(stage1_meas)
    for idx in refine:
        all_meas[idx] = 50.0
    best_stage2 = refine[0]
    all_meas[best_stage2] = 5.0
    polish = select_collective_polish_indices(
        candidates, all_meas, stage1_indices=frozenset(coarse)
    )
    assert len(polish) > 0
    assert set(polish).isdisjoint(all_meas)

    # When Stage-1 candidate remains fastest, polish is empty.
    all_meas[best_stage2] = 50.0
    assert (
        select_collective_polish_indices(
            candidates, all_meas, stage1_indices=frozenset(coarse)
        )
        == ()
    )


def test_batch_select_cached_and_effective_collective_rounds(tmp_path, monkeypatch):
    from .test_defaults import Query

    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)
    tuning = replace(
        contract(default=1, values=(1, 2, 4)),
        component_id="comm.pcie",
        collective_signature=lambda query: (query.rows,),
    )

    def make_reqs():
        reqs = []
        for i in range(2):
            base = _scratch_request(f"pcie_{i}", tuning=tuning, scale=128)
            plan = replace(base.plan, query=Query(3 + i))
            reqs.append(
                replace(
                    base,
                    plan=plan,
                    collective=CollectiveRequirement(f"comm.pcie:{i}", (0, 1)),
                )
            )
        return tuple(reqs)

    # Session 1 with rounds=20 exceeds COLLECTIVE_MAX_ROUNDS (15) and records effective
    # rounds=15 in ledger.
    assert _measurement.COLLECTIVE_MAX_ROUNDS == 15
    assert _measurement._COLLECTIVE_T_CRITICAL == {
        3: 9.925,
        6: 4.033,
        9: 3.356,
        12: 3.106,
        15: 2.977,
    }
    e0 = session(tmp_path, compile_workers=0, rounds=20)
    e1 = session(tmp_path, compile_workers=0, rounds=20)
    e0.device = replace(e0.device, uuid="gpu-0")
    e1.device = replace(e1.device, uuid="gpu-1")
    try:
        r0, r1 = _run_sharded_sessions((e0, e1), (make_reqs(), make_reqs()))
        assert r0.selections["pcie_0"].source == "tuned"
        assert r0.selections["pcie_1"].source == "tuned"
        rows = e0._race_progress_cache().ledger_records()
        assert len(rows) >= 2
        assert all(
            row["record"]["protocol"]["rounds"] == _measurement.COLLECTIVE_MAX_ROUNDS
            for row in rows
        )
    finally:
        e0.close()
        e1.close()

    # Session 2 with rounds=15 must share the exact same effective rounds (15) cache key and
    # resolve both comm.pcie collectives via batch_select_cached (batch_catalog + batch_cache).
    e0 = session(tmp_path, compile_workers=0, rounds=15)
    e1 = session(tmp_path, compile_workers=0, rounds=15)
    e0.device = replace(e0.device, uuid="gpu-0")
    e1.device = replace(e1.device, uuid="gpu-1")
    try:
        steps = []
        r0, r1 = _run_sharded_sessions(
            (e0, e1), (make_reqs(), make_reqs()), step_log=steps
        )
        assert r0.selections["pcie_0"].source == "cached"
        assert r0.selections["pcie_1"].source == "cached"
        assert r0.cache_hits == 2 and r1.cache_hits == 2
        coll_steps = [step for kind, step in steps if kind == "collective_tuning"]
        assert "batch_catalog" in coll_steps
        assert "batch_cache" in coll_steps
        assert "catalog" not in coll_steps
    finally:
        e0.close()
        e1.close()


def test_collective_release_lazy_key_agreement_and_mismatch_error(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)
    tuning = replace(
        contract(default=1, values=(1, 2)),
        collective_signature=lambda query: (),
    )

    class _FakeLazyRuntime:
        def __init__(self, key):
            self._lazy = True
            self._lazy_key = key
            self._allocated = True
            self._retained_states = ()
            self._capture_context_depth = 0
            self.released = 0

        def release_storage(self):
            self.released += 1
            self._allocated = False

    def build_pair(key_for_width_1_rank1):
        runtimes = [{}, {}]
        reqs = []
        for rank in (0, 1):

            def materialize(selection, device, rank=rank):
                w = selection.config.width
                k = f"rt-{w}" if not (rank == 1 and w == 1) else key_for_width_1_rank1
                rt = runtimes[rank].setdefault(w, _FakeLazyRuntime(k))
                return SimpleNamespace(value=w * 3, runtime=rt)

            plan = replace(declaration(tuning=tuning), _materialize=materialize)
            req = plan.request(
                name="lazy_coll",
                prepare_call=lambda state: PreparedCall(run=lambda: state.value),
                benchmark_call=lambda state: PreparedCall(
                    run=lambda: state.value, produce=lambda: None
                ),
                collective=CollectiveRequirement("lazy:0", (0, 1)),
            )
            reqs.append((req,))
        return runtimes, reqs

    # Case 1: Matching deterministic lazy_keys -> losing runtime (width=1) is released on both ranks.
    runtimes, reqs = build_pair("rt-1")
    e0 = session(tmp_path / "match", compile_workers=0)
    e1 = session(tmp_path / "match", compile_workers=0)
    e0.device = replace(e0.device, uuid="gpu-0")
    e1.device = replace(e1.device, uuid="gpu-1")
    try:
        steps = []
        _run_sharded_sessions((e0, e1), reqs, step_log=steps)
        assert ("collective_tuning", "release_lazy") in steps
        assert runtimes[0][1].released == 1 and runtimes[1][1].released == 1
        assert runtimes[0][2].released == 0 and runtimes[1][2].released == 0
    finally:
        e0.close()
        e1.close()

    # Case 2: Mismatched lazy_keys across ranks -> raises ValueError instead of deadlocking.
    _, bad_reqs = build_pair("rt-1-divergent")
    e0 = session(tmp_path / "mismatch", compile_workers=0)
    e1 = session(tmp_path / "mismatch", compile_workers=0)
    e0.device = replace(e0.device, uuid="gpu-0")
    e1.device = replace(e1.device, uuid="gpu-1")
    try:
        with pytest.raises(ValueError, match="lazy_keys"):
            _run_sharded_sessions((e0, e1), bad_reqs)
    finally:
        e0.close()
        e1.close()


def test_configure_reclaim_threshold_and_release_example_owners(tmp_path):
    class _BaseSlot:
        __slots__ = ("tensor",)

        def __init__(self, tensor):
            self.tensor = tensor

    class _ChildSlot(_BaseSlot):
        __slots__ = ("tag",)

        def __init__(self, tensor, tag):
            super().__init__(tensor)
            self.tag = tag

    pool_tensor = torch.ones(16, dtype=torch.float32)
    unrelated_tensor = torch.ones(16, dtype=torch.float32)
    empty_pool = torch.empty(0, dtype=torch.float32)
    empty_unrelated = torch.empty(0, dtype=torch.float32)
    assert empty_pool.untyped_storage().data_ptr() == 0
    assert empty_unrelated.untyped_storage().data_ptr() == 0

    with session(tmp_path, compile_workers=0) as eng:
        assert not hasattr(eng, "release_transient_owners")
        assert eng.reclaim_threshold_bytes is None
        eng.configure_reclaim_threshold(512 << 20)
        assert eng.reclaim_threshold_bytes == 512 << 20
        with pytest.raises(ValueError, match="nonnegative integer"):
            eng.configure_reclaim_threshold(-1)

        item = declaration(tuning=contract(default=2, values=(2,))).request(
            name="owners",
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.value,
                owners=(
                    _ChildSlot(pool_tensor, "from_pool"),
                    _ChildSlot(unrelated_tensor, "keep_me"),
                    _ChildSlot(empty_unrelated, "empty_keep_me"),
                ),
            ),
        )
        eng.prepare((item,))
        assert len(item.plan.prepared.owners) == 3

        # Empty tensor (data_ptr == 0) in pool_tensors must NOT drop unrelated empty owners!
        dropped_empty = eng.release_example_owners(pool_tensors=(empty_pool,))
        assert dropped_empty == 0
        assert len(item.plan.prepared.owners) == 3

        # Inherited __slots__ reference to pool_tensor IS found and dropped cleanly.
        dropped_pool = eng.release_example_owners(pool_tensors=(pool_tensor,))
        assert dropped_pool == 1
        assert [owner.tag for owner in item.plan.prepared.owners] == [
            "keep_me",
            "empty_keep_me",
        ]

        # Calling without pool_tensors drops all remaining transient owners.
        assert eng.release_example_owners() == 2
        assert item.plan.prepared.owners == ()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_gpu_warm_fast_path_and_reclaim_lifecycle(tmp_path):
    """End-to-end SM120 GPU verification of cold tune -> warm fast-path -> reclaim."""
    from b12x.gemm import bf16_gemv

    device = torch.device("cuda", 0)
    x = torch.randn(4, 2048, dtype=torch.bfloat16, device=device)
    w = torch.randn(64, 2048, dtype=torch.bfloat16, device=device)
    out = torch.empty(4, 64, dtype=torch.bfloat16, device=device)
    query = bf16_gemv.query_from_call(x, w, out=out)

    def make_request():
        plan = bf16_gemv.plan(query)
        return plan.request(
            name="bf16_gemv",
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.run(x, w, out=out),
                owners=(x, w),
            ),
            benchmark_call=lambda state: PreparedCall(
                run=lambda: state.run(x, w, out=out),
                produce=lambda: None,
            ),
        )

    # Cold session: autotunes on GPU, writes SelectionCache + warm_declarations_v1.
    with PreparationSession(
        device=0,
        cache_dir=tmp_path,
        compile_workers=0,
        rounds=3,
        warm_fast_path=True,
    ) as cold_session:
        cold_req = make_request()
        cold_res = cold_session.prepare((cold_req,))
        assert cold_res.selections["bf16_gemv"].source == "tuned"
        assert cold_res.benchmarked_candidates >= 2
        cold_out = bf16_gemv.mm(x, w, plan=cold_req.plan).clone()
        assert cold_session.release_example_owners(pool_tensors=(x,)) == 1
        # Execution still works after releasing transient example owners.
        after_out = bf16_gemv.mm(x, w, plan=cold_req.plan).clone()
        torch.testing.assert_close(cold_out, after_out)

    # Warm session: hits warm_declarations_v1 fast path with 0 benchmarked candidates.
    with PreparationSession(
        device=0,
        cache_dir=tmp_path,
        compile_workers=0,
        rounds=3,
        warm_fast_path=True,
    ) as warm_session:
        warm_req = make_request()
        warm_res = warm_session.prepare((warm_req,))
        assert (
            warm_res.selections["bf16_gemv"].config
            == cold_res.selections["bf16_gemv"].config
        )
        assert warm_res.selections["bf16_gemv"].source == "cached"
        assert warm_res.cache_hits == 1
        assert warm_res.benchmarked_candidates == 0
        warm_out = bf16_gemv.mm(x, w, plan=warm_req.plan).clone()
        torch.testing.assert_close(cold_out, warm_out)


def test_comm_pcie_staged_search_opt_in_and_audit_full_grid(tmp_path, monkeypatch):
    """Default comm.pcie search stays exhaustive; staged search is opt-in and lifted by AUDIT."""
    from dataclasses import dataclass
    from b12x.preparation._efficiency import AutotuneEffort
    from b12x.preparation.tuning import (
        Knob,
        ParameterBinding,
        ParameterSpace,
        TuningContract,
    )

    with pytest.raises(TypeError, match="staged_collective_search must be a bool"):
        PreparationSession(device=_fake_device(0), staged_collective_search=1)

    @dataclass(frozen=True)
    class _PcieQuery:
        size: int = 1024

    @dataclass(frozen=True)
    class _PcieCfg:
        implementation: str
        threads: int
        blocks: int
        active_blocks: int
        submode: str = ""

    knobs = (
        Knob(
            name="implementation",
            values=("oneshot", "twoshot"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(name="threads", values=(128, 256), binding=ParameterBinding.COMPILE),
        Knob(name="blocks", values=(16, 32, 64), binding=ParameterBinding.COMPILE),
        Knob(
            name="active_blocks",
            values=(2, 4, 8, 16),
            binding=ParameterBinding.COMPILE,
        ),
    )

    def _run_effort(
        effort: AutotuneEffort,
        *,
        staged: bool | tuple[bool, bool],
        cache_dir: Path | None = None,
    ) -> tuple[set[tuple], list[dict]]:
        measured: set[tuple] = set()
        staged_r0, staged_r1 = staged if isinstance(staged, tuple) else (staged, staged)

        pcie_contract = TuningContract(
            component_id="comm.pcie",
            query_schema_version=1,
            config_schema_version=1,
            query_fields=frozenset({"size"}),
            config_fields=frozenset(
                {"implementation", "threads", "blocks", "active_blocks", "submode"}
            ),
            encode_query=lambda q: {"size": q.size},
            encode_config=lambda c: {
                "implementation": c.implementation,
                "threads": c.threads,
                "blocks": c.blocks,
                "active_blocks": c.active_blocks,
                "submode": c.submode,
            },
            decode_config=lambda d: _PcieCfg(**d),
            validate_query=lambda q, d: None,
            validate_config=lambda q, c, d: None,
            default_config=lambda q, d: _PcieCfg("oneshot", 128, 16, 2),
            knobs=knobs,
            parameters=lambda q, d: ParameterSpace.create(
                knobs, autotune_effort=effort
            ),
            materialize=lambda q, d, a: _PcieCfg(
                a["implementation"], a["threads"], a["blocks"], a["active_blocks"]
            ),
            collective_signature=lambda q: {"size": q.size},
        )

        def _fake_prepare(calls, **kwargs):
            yield
            return SimpleNamespace(
                calls=calls,
                close=lambda: None,
                completed_rounds=0,
                planned_rounds=0,
                active_count=len(calls),
                latest_round_us=(),
            )

        def _fake_measure(race, **kwargs):
            yield
            for call in race.calls:
                call.run()
            rounds = int(kwargs.get("rounds", 1))
            return _measurement.RaceMeasurements(
                (10.0,) * len(race.calls),
                0,
                scored_rounds=(rounds,) * len(race.calls),
            )

        monkeypatch.setattr(
            _collective, "capture_benchmark_call", lambda call, **kw: call
        )
        monkeypatch.setattr(_measurement, "prepare_race_steps", _fake_prepare)
        monkeypatch.setattr(_measurement, "measure_race_steps", _fake_measure)

        def _make_req(rank: int):
            plan = replace(
                declaration(tuning=pcie_contract),
                query=_PcieQuery(),
                _materialize=lambda selection, device: SimpleNamespace(
                    config=selection.config
                ),
            )
            return plan.request(
                name="pcie_ar",
                collective=CollectiveRequirement(
                    key="pcie_ar",
                    ranks=(0, 1),
                ),
                prepare_call=lambda state: PreparedCall(run=lambda: None),
                benchmark_call=lambda state: PreparedCall(
                    run=lambda cfg=state.config: (
                        measured.add(
                            (
                                cfg.implementation,
                                cfg.threads,
                                cfg.blocks,
                                cfg.active_blocks,
                            )
                        )
                        if rank == 0
                        else None
                    ),
                    produce=lambda: None,
                ),
            )

        tag = f"{effort.value}_{int(staged_r0)}_{int(staged_r1)}"
        dir0 = cache_dir if cache_dir is not None else tmp_path / f"{tag}_r0"
        dir1 = cache_dir if cache_dir is not None else tmp_path / f"{tag}_r1"
        e0 = _warm_session(
            dir0, monkeypatch, rank=0, staged_collective_search=staged_r0
        )
        e1 = _warm_session(
            dir1, monkeypatch, rank=1, staged_collective_search=staged_r1
        )
        try:
            e0._autotune_effort = effort
            e1._autotune_effort = effort
            _run_sharded_sessions((e0, e1), ((_make_req(0),), (_make_req(1),)))
            ledger_rows = e0._race_progress_cache().ledger_records()
        finally:
            e0.close()
            e1.close()
        return measured, ledger_rows

    # 1. Opt-in staged_collective_search=True runs staged pruning under DEFAULT.
    shared_cache = tmp_path / "shared_cache"
    staged_measured, staged_rows = _run_effort(
        AutotuneEffort.DEFAULT, staged=True, cache_dir=shared_cache
    )
    assert len(staged_measured) < 48
    assert (
        staged_rows
        and staged_rows[-1]["record"]["protocol"].get("staged_collective_search")
        is True
    )

    # 2. Default (staged_collective_search=False) preserves exhaustive 48-candidate grid
    # and must NOT reuse the staged cache key even when sharing the same cache dir.
    default_measured, default_rows = _run_effort(
        AutotuneEffort.DEFAULT, staged=False, cache_dir=shared_cache
    )
    assert len(default_measured) == 48
    assert "staged_collective_search" not in default_rows[-1]["record"]["protocol"]

    # 3. AutotuneEffort.AUDIT evaluates full 48-candidate grid even with staged opt-in.
    audit_measured, audit_rows = _run_effort(AutotuneEffort.AUDIT, staged=True)
    assert len(audit_measured) == 48
    assert "staged_collective_search" not in audit_rows[-1]["record"]["protocol"]

    # 4. Cross-rank mismatch on staged_collective_search fails fast without deadlock.
    with pytest.raises(ValueError, match="staged_search"):
        _run_effort(AutotuneEffort.DEFAULT, staged=(True, False))


def test_external_closure_follows_lazy_external_reexport_and_fails_closed_unresolved(
    tmp_path, monkeypatch
):
    """_external_closure tracks bound lazy external submodules and fails closed when unresolved."""
    import importlib
    import sys as _sys

    from b12x._lib.source_dependencies import source_dependencies

    pkg_name = "ext_lazy_reexport_testpkg"
    pkg_dir = tmp_path / pkg_name
    impl_dir = pkg_dir / "_impl"
    impl_dir.mkdir(parents=True)

    (pkg_dir / "__init__.py").write_text(
        "import importlib\n"
        "def __getattr__(name):\n"
        "    if name == 'helper':\n"
        "        return importlib.import_module('._impl.helper', __name__).helper\n"
        "    raise AttributeError(name)\n"
    )
    helper_file = impl_dir / "helper.py"
    helper_file.write_text("def helper():\n    return 1\n")
    (pkg_dir / "factory_bound.py").write_text(
        f"from {pkg_name} import helper\ndef make():\n    return helper()\n"
    )
    (pkg_dir / "factory_unresolved.py").write_text(
        f"def make():\n    from {pkg_name} import helper\n    return helper()\n"
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    b12x_root = Path(_discovery.__file__).resolve().parents[1]
    deps = source_dependencies(b12x_root)
    load_mod = getattr(importlib, "import_module")
    try:
        # Case 1: bound lazy re-export is followed via _bound_external_module and hashed.
        load_mod(f"{pkg_name}.factory_bound")
        res1 = _discovery._external_closure((f"{pkg_name}.factory_bound",), deps)
        assert res1 is not None
        files1 = dict(res1[0])
        assert f"{pkg_name}._impl.helper" in files1

        helper_file.write_text("def helper():\n    return 2\n")
        res2 = _discovery._external_closure((f"{pkg_name}.factory_bound",), deps)
        assert res2 is not None
        files2 = dict(res2[0])
        assert files2[f"{pkg_name}._impl.helper"] != files1[f"{pkg_name}._impl.helper"]

        # Case 2: unresolved lazy import from external __init__.py without
        # __b12x_source_dependencies__ must fail closed (return None).
        # Clear cached attribute from __init__ vars if any, and do not call make().
        init_mod = _sys.modules[pkg_name]
        vars(init_mod).pop("helper", None)
        load_mod(f"{pkg_name}.factory_unresolved")
        assert (
            _discovery._external_closure((f"{pkg_name}.factory_unresolved",), deps)
            is None
        )
    finally:
        for mod_key in list(_sys.modules):
            if mod_key == pkg_name or mod_key.startswith(pkg_name + "."):
                _sys.modules.pop(mod_key, None)


def test_warm_agree_asymmetric_cancel_tuning_no_deadlock(tmp_path, monkeypatch):
    """Rank 0 calling cancel_tuning() before _configure() must not deadlock warm_agree."""
    _deterministic_timer(monkeypatch)
    tuning = contract(default=1, values=(1, 2, 4))

    dir0 = tmp_path / "r0"
    dir1 = tmp_path / "r1"
    # Populate matching warm records on both ranks first.
    for rank, d in ((0, dir0), (1, dir1)):
        eng = _warm_session(d, monkeypatch, rank=rank, warm_fast_path=True)
        try:
            eng.prepare((_scratch_request("op", tuning=tuning, scale=128),))
        finally:
            eng.close()

    # Now launch sharded shard_playoff=True sessions where cache sync has already
    # completed and ONLY rank 0 cancels right before _configure() enters warm_agree!
    e0 = _warm_session(
        dir0, monkeypatch, rank=0, warm_fast_path=True, shard_playoff=True
    )
    e1 = _warm_session(
        dir1, monkeypatch, rank=1, warm_fast_path=True, shard_playoff=True
    )
    try:
        e0.configure_tuning_shard(0, (0, 1))
        e1.configure_tuning_shard(1, (0, 1))
        e0._tuning_cache_synchronized = True
        e1._tuning_cache_synchronized = True
        e0.cancel_tuning()
        from b12x.preparation.tuning import TuningContract

        searches: list[bool] = []
        real_configure = TuningContract.configure
        monkeypatch.setattr(
            TuningContract,
            "configure",
            lambda self, *a, **kw: (
                searches.append(bool(kw.get("search", True))),
                real_configure(self, *a, **kw),
            )[1],
        )
        steps = []
        r0, r1 = _run_sharded_sessions(
            (e0, e1),
            (
                (_scratch_request("op", tuning=tuning, scale=128),),
                (_scratch_request("op", tuning=tuning, scale=128),),
            ),
            step_log=steps,
        )
        # Both ranks participate in warm_agree without deadlock, clear warm_hits
        # (forcing search=True on rank 1 instead of warm shortcut), and finish cleanly.
        assert ("collective_tuning", "warm_agree") in steps
        assert r0.selections["op"].source == "default"
        assert r1.selections["op"].source == "cached"
        assert True in searches
    finally:
        e0.close()
        e1.close()


def test_warm_fast_path_invalidates_when_losing_candidate_compile_jobs_closure_changes(
    tmp_path, monkeypatch
):
    """Mutating a non-callable closure captured by _compile_jobs invalidates warm fast-path even if winner returns ()."""
    from b12x.preparation import session as session_mod

    _latency_timer(monkeypatch, {1: 20.0, 2: 5.0})
    monkeypatch.setattr(
        session_mod,
        "describe_compilation",
        lambda job: CompilationPlan(job, (ProgramKey("cute", f"prog-{job.args[0]}"),)),
    )
    monkeypatch.setattr(session_mod, "compiled_program_available", lambda p: True)
    tuning = contract(default=1, values=(1, 2))
    knob_table = {"loser_variant": "v1"}

    def make_req():
        def compile_jobs(config, device):
            if config.width == 2:
                return ()
            return (
                CompileJob.create(
                    "b12x.preparation._discovery:_static_triton_backend",
                    knob_table["loser_variant"],
                ),
            )

        base = _scratch_request("op", tuning=tuning, scale=128)
        return replace(base, plan=replace(base.plan, _compile_jobs=compile_jobs))

    cache_dir = tmp_path / "cache"
    eng1 = _warm_session(cache_dir, monkeypatch, warm_fast_path=True)
    try:
        res1 = eng1.prepare((make_req(),))
        assert res1.selections["op"].config == Config(2)
    finally:
        eng1.close()

    # Unchanged closure -> warm fast-path hits with search=False.
    from b12x.preparation.tuning import TuningContract

    searches: list[bool] = []
    real_configure = TuningContract.configure
    monkeypatch.setattr(
        TuningContract,
        "configure",
        lambda self, *a, **kw: (
            searches.append(bool(kw.get("search", True))),
            real_configure(self, *a, **kw),
        )[1],
    )

    eng2 = _warm_session(cache_dir, monkeypatch, warm_fast_path=True)
    try:
        res2 = eng2.prepare((make_req(),))
        assert res2.cache_hits == 1
        assert searches == [False]
    finally:
        eng2.close()

    # Mutate closed-over dict affecting ONLY losing candidate width=1 (winner width=2 still returns ()).
    knob_table["loser_variant"] = "v2"
    searches.clear()
    eng3 = _warm_session(cache_dir, monkeypatch, warm_fast_path=True)
    try:
        eng3.prepare((make_req(),))
        assert True in searches
    finally:
        eng3.close()


def test_callable_source_fingerprint_handles_mixed_class_and_function_qualnames():
    """Mixing class (lineno=None) and function (lineno=int) with identical qualname must not raise TypeError."""

    class _SharedName:
        pass

    def _wrapper():
        return _SharedName

    _wrapper.__qualname__ = _SharedName.__qualname__
    fp = _discovery._callable_source_fingerprint(_wrapper)
    assert isinstance(fp, str) and len(fp) == 64


def test_confirmation_margin_uses_explicit_attribute_only(tmp_path):
    """Only explicit confirmation_margin (>= 1.0) widens race confirmation, ignoring arbitrary attributes."""
    tuning = contract(default=1, values=(1, 2))

    class _UnrelatedAttrsPolicy:
        tolerance = 0.5
        margin = 1.5
        identity = {"policy": "unrelated", "tolerance": 0.5, "margin": 1.5}

        def choose(self, entries, reference):
            return 0

    class _ExplicitMarginPolicy:
        confirmation_margin = 1.25
        identity = {"policy": "explicit", "confirmation_margin": 1.25}

        def choose(self, entries, reference):
            return 0

    with session(tmp_path / "unrelated") as eng:
        eng.configure_scratch_preference(_UnrelatedAttrsPolicy())
        job = eng.begin((_scratch_request("op", tuning=tuning),))
        assert job._confirmation_margin(None) == 1.0
        job.close()

    with session(tmp_path / "explicit") as eng:
        eng.configure_scratch_preference(_ExplicitMarginPolicy())
        job = eng.begin((_scratch_request("op", tuning=tuning),))
        assert job._confirmation_margin(None) == 1.25
        job.close()


@dataclass(frozen=True)
class _FakeLowering:
    width: int
    tag: str


def test_warm_agree_asymmetric_cancel_on_coalesced_default_prepared_group(
    tmp_path, monkeypatch
):
    """Asymmetric cancel_tuning() on a coalesced (default-prepared, unprepared) group must not deadlock warm_agree."""
    _deterministic_timer(monkeypatch)
    tuning = contract(default=1, values=(1, 2, 4))

    dir0 = tmp_path / "r0"
    dir1 = tmp_path / "r1"
    for rank, d in ((0, dir0), (1, dir1)):
        eng = _warm_session(d, monkeypatch, rank=rank, warm_fast_path=True)
        try:
            eng.prepare((_scratch_request("op_a", tuning=tuning, scale=128),))
        finally:
            eng.close()

    e0 = _warm_session(
        dir0, monkeypatch, rank=0, warm_fast_path=True, shard_playoff=True
    )
    e1 = _warm_session(
        dir1, monkeypatch, rank=1, warm_fast_path=True, shard_playoff=True
    )
    try:
        # Prepare op_a on both ranks with autotune=False (selection.source == "default").
        r0_default = _scratch_request("op_a", tuning=tuning, scale=128)
        r1_default = _scratch_request("op_a", tuning=tuning, scale=128)
        e0.prepare((r0_default,), autotune=False)
        e1.prepare((r1_default,), autotune=False)
        assert r0_default.plan.prepared is not None
        assert r0_default.plan.selection.source == "default"
        assert r1_default.plan.prepared is not None
        assert r1_default.plan.selection.source == "default"

        # Pair with an unprepared coalesced alias op_b on both ranks.
        r0_unprepared = _scratch_request("op_b", tuning=tuning, scale=128)
        r1_unprepared = _scratch_request("op_b", tuning=tuning, scale=128)

        e0.configure_tuning_shard(0, (0, 1))
        e1.configure_tuning_shard(1, (0, 1))
        e0._tuning_cache_synchronized = True
        e1._tuning_cache_synchronized = True
        # Only rank 0 cancels: rank 0 picks r0_default (eligible=False) while
        # rank 1 skips r1_default and picks r1_unprepared (eligible=True).
        e0.cancel_tuning()

        from b12x.preparation.tuning import TuningContract

        searches: list[bool] = []
        real_configure = TuningContract.configure
        monkeypatch.setattr(
            TuningContract,
            "configure",
            lambda self, *a, **kw: (
                searches.append(bool(kw.get("search", True))),
                real_configure(self, *a, **kw),
            )[1],
        )
        steps = []
        res0, res1 = _run_sharded_sessions(
            (e0, e1),
            ((r0_default, r0_unprepared), (r1_default, r1_unprepared)),
            step_log=steps,
        )
        assert ("collective_tuning", "warm_agree") in steps
        assert res0.selections["op_a"].source == "default"
        assert res1.selections["op_b"].source == "cached"
        assert True in searches
    finally:
        e0.close()
        e1.close()


def test_warm_agree_asymmetric_prepared_plan_no_deadlock(tmp_path, monkeypatch):
    """Rank-asymmetric plan.prepared in a shard_playoff=True session must not deadlock warm_agree."""
    _deterministic_timer(monkeypatch)
    tuning = contract(default=1, values=(1, 2, 4))

    dir0 = tmp_path / "r0"
    dir1 = tmp_path / "r1"
    for rank, d in ((0, dir0), (1, dir1)):
        eng = _warm_session(d, monkeypatch, rank=rank, warm_fast_path=True)
        try:
            eng.prepare((_scratch_request("op", tuning=tuning, scale=128),))
        finally:
            eng.close()

    e0 = _warm_session(
        dir0, monkeypatch, rank=0, warm_fast_path=True, shard_playoff=True
    )
    e1 = _warm_session(
        dir1, monkeypatch, rank=1, warm_fast_path=True, shard_playoff=True
    )
    try:
        r0 = _scratch_request("op", tuning=tuning, scale=128)
        r1 = _scratch_request("op", tuning=tuning, scale=128)
        # Rank 0 already prepared its plan (source="cached"); rank 1 has not.
        e0.prepare((r0,))
        assert r0.plan.prepared is not None
        assert r1.plan.prepared is None

        e0.configure_tuning_shard(0, (0, 1))
        e1.configure_tuning_shard(1, (0, 1))
        e0._tuning_cache_synchronized = True
        e1._tuning_cache_synchronized = True

        steps = []
        res0, res1 = _run_sharded_sessions((e0, e1), ((r0,), (r1,)), step_log=steps)
        assert ("collective_tuning", "warm_agree") in steps
        assert res0.selections["op"].source == "cached"
        assert res1.selections["op"].source == "cached"
    finally:
        e0.close()
        e1.close()


def test_warm_fast_path_hits_when_compile_jobs_memoizes_in_per_plan_dict(
    tmp_path, monkeypatch
):
    """Per-plan lowering memo dicts mutated during discovery must still hit warm_declarations_v1."""
    from b12x.preparation import session as session_mod
    from b12x.preparation.tuning import TuningContract

    _latency_timer(monkeypatch, {1: 20.0, 2: 5.0, 4: 15.0})
    monkeypatch.setattr(
        session_mod,
        "describe_compilation",
        lambda job: CompilationPlan(job, (ProgramKey("cute", f"prog-{job.args[0]}"),)),
    )
    monkeypatch.setattr(session_mod, "compiled_program_available", lambda p: True)
    tuning = contract(default=1, values=(1, 2, 4))

    def make_req():
        # Mirrors blockscaled._plan_bf16 (lowerings = {}) and wo_projection.plan
        # (fused = {}, ordinary = {}): empty before discovery, populated with
        # frozen dataclasses as _compile_jobs runs.
        lowerings: dict[int, _FakeLowering] = {}

        def compile_jobs(config, device):
            entry = lowerings.get(config.width)
            if entry is None:
                entry = _FakeLowering(config.width, "v1")
                lowerings[config.width] = entry
            return (
                CompileJob.create(
                    "b12x.preparation._discovery:_static_triton_backend",
                    entry.width,
                ),
            )

        base = _scratch_request("op", tuning=tuning, scale=128)
        return replace(
            base, plan=replace(base.plan, _compile_jobs=compile_jobs)
        ), lowerings

    cache_dir = tmp_path / "cache"
    eng1 = _warm_session(cache_dir, monkeypatch, warm_fast_path=True)
    try:
        req1, memo1 = make_req()
        assert memo1 == {}
        res1 = eng1.prepare((req1,))
        assert res1.selections["op"].config == Config(2)
        # Discovery populated the per-plan memo dict for every candidate.
        assert set(memo1.keys()) == {1, 2, 4}
        rows = (
            eng1._race_progress_cache()
            .connection.execute("SELECT COUNT(*) FROM warm_declarations_v1")
            .fetchone()[0]
        )
        assert rows == 1
    finally:
        eng1.close()

    searches: list[bool] = []
    real_configure = TuningContract.configure
    monkeypatch.setattr(
        TuningContract,
        "configure",
        lambda self, *a, **kw: (
            searches.append(bool(kw.get("search", True))),
            real_configure(self, *a, **kw),
        )[1],
    )

    # Fresh session calling candidate_memory_envelope() then prepare() on the SAME Plan
    # must hit the warm fast-path on both calls without writing orphan rows.
    eng2 = _warm_session(cache_dir, monkeypatch, warm_fast_path=True)
    try:
        req2, memo2 = make_req()
        assert memo2 == {}
        envelope = eng2.candidate_memory_envelope((req2,))
        assert envelope.scratch_nbytes >= 0
        # candidate_memory_envelope invoked _compile_jobs for winner verification,
        # populating memo2[2], yet prepare() on the same Plan still hits warm cache!
        assert 2 in memo2
        res2 = eng2.prepare((req2,))
        assert res2.cache_hits == 1
        assert res2.benchmarked_candidates == 0
        assert res2.selections["op"].config == Config(2)
        assert searches == [False]
        rows = (
            eng2._race_progress_cache()
            .connection.execute("SELECT COUNT(*) FROM warm_declarations_v1")
            .fetchone()[0]
        )
        assert rows == 1
    finally:
        eng2.close()

    # Fresh session calling prepare() directly also hits warm fast-path.
    searches.clear()
    eng3 = _warm_session(cache_dir, monkeypatch, warm_fast_path=True)
    try:
        req3, _ = make_req()
        res3 = eng3.prepare((req3,))
        assert res3.cache_hits == 1
        assert res3.benchmarked_candidates == 0
        assert res3.selections["op"].config == Config(2)
        assert searches == [False]
    finally:
        eng3.close()


def test_race_cache_schema_ready_recreates_missing_ledger_index(tmp_path):
    """_schema_ready() must detect a missing ledger_v1_key index so reopen recreates it."""
    db_path = tmp_path / "progress.sqlite3"
    cache = RaceCache(db_path)
    try:
        assert cache._schema_ready() is True
        cache.connection.execute("DROP INDEX ledger_v1_key")
        cache.connection.commit()
        assert cache._schema_ready() is False
    finally:
        cache.close()

    reopened = RaceCache(db_path)
    try:
        assert reopened._schema_ready() is True
        idx = reopened.connection.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='ledger_v1_key'"
        ).fetchone()
        assert idx is not None
    finally:
        reopened.close()


def test_build_collective_grid_fails_closed_on_duplicate_coordinates():
    """Duplicate (threads, blocks, active_blocks) coordinates must fail closed to full grid."""
    candidates = []
    for extra in (0, 1):
        for active in range(1, 17):
            cfg = CollectiveConfig(
                implementation="remote_push_full",
                threads=128,
                blocks=16,
                active_blocks=active,
            )
            assign = FrozenMapping(
                {
                    "implementation": "remote_push_full",
                    "threads": 128,
                    "blocks": 16,
                    "submode": "",
                    "active_blocks": active,
                    "extra_knob": extra,
                }
            )
            candidates.append((assign, cfg))
    assert len(candidates) == 32
    assert select_collective_coarse_indices(candidates) is None


def test_configure_scratch_preference_rejects_non_mapping_identity(tmp_path):
    """configure_scratch_preference validates Mapping identity eagerly."""

    class _BadIdentityPolicy:
        identity = [("policy", "bad")]

        def choose(self, entries, reference):
            return 0

    with session(tmp_path, compile_workers=0) as eng:
        with pytest.raises(TypeError, match="Mapping identity"):
            eng.configure_scratch_preference(_BadIdentityPolicy())


def test_shard_playoff_asymmetric_cancel_single_obligation_no_deadlock(
    tmp_path, monkeypatch
):
    """1-obligation asymmetric cancel_tuning() (pending=[] vs [O1]) exits playoff symmetrically."""
    _deterministic_timer(monkeypatch)
    tuning = contract(default=1, values=(1, 2, 4, 8))

    # Case 1A: Rank 0 cancels mid-race on op1 -> rank 0 has pending=[], rank 1 has [op1].
    e0 = session(tmp_path / "mid_r0", compile_workers=0, shard_playoff=True)
    e1 = session(tmp_path / "mid_r1", compile_workers=0, shard_playoff=True)
    try:
        e0.configure_tuning_shard(0, (0, 1))
        e1.configure_tuning_shard(1, (0, 1))

        def make_req(rank: int):
            base = _scratch_request("op1", tuning=tuning, scale=128)
            orig_bench = base.benchmark_call

            def bench(state):
                if rank == 0:
                    e0.cancel_tuning()
                return orig_bench(state)

            return replace(base, benchmark_call=bench)

        steps = []
        exchanges = []
        r0, r1 = _run_sharded_sessions(
            (e0, e1),
            ((make_req(0),), (make_req(1),)),
            step_log=steps,
            collective_log=exchanges,
        )
        assert ("collective_tuning", "playoff_gather") in steps
        assert ("collective_tuning", "playoff_result") not in steps
        gather = next(reqs for reqs in exchanges if reqs[0].step == "playoff_gather")
        assert gather[0].key == gather[1].key
        assert gather[0].payload["stopped"] is True
        assert gather[0].payload["entries"] == ()
        assert gather[1].payload["stopped"] is False
        assert len(gather[1].payload["entries"]) == 1
        assert r0.selections["op1"].source == "default"
        assert r1.selections["op1"].source == "default"
        assert e0._cache.records == {}
        assert e1._cache.records == {}
    finally:
        e0.close()
        e1.close()

    # Case 1B: Rank 0 cancels before _configure() on a cold cache (after cache sync).
    e0 = session(tmp_path / "pre_r0", compile_workers=0, shard_playoff=True)
    e1 = session(tmp_path / "pre_r1", compile_workers=0, shard_playoff=True)
    try:
        e0.configure_tuning_shard(0, (0, 1))
        e1.configure_tuning_shard(1, (0, 1))
        e0._tuning_cache_synchronized = True
        e1._tuning_cache_synchronized = True
        e0.cancel_tuning()

        steps = []
        exchanges = []
        r0, r1 = _run_sharded_sessions(
            (e0, e1),
            (
                (_scratch_request("op1", tuning=tuning, scale=128),),
                (_scratch_request("op1", tuning=tuning, scale=128),),
            ),
            step_log=steps,
            collective_log=exchanges,
        )
        assert ("collective_tuning", "playoff_gather") in steps
        assert ("collective_tuning", "playoff_result") not in steps
        gather = next(reqs for reqs in exchanges if reqs[0].step == "playoff_gather")
        assert gather[0].key == gather[1].key
        assert gather[0].payload["stopped"] is True
        assert gather[0].payload["entries"] == ()
        assert gather[1].payload["stopped"] is False
        assert len(gather[1].payload["entries"]) == 1
        assert r0.selections["op1"].source == "default"
        assert r1.selections["op1"].source == "default"
        assert e0._cache.records == {}
        assert e1._cache.records == {}
    finally:
        e0.close()
        e1.close()


def test_shard_playoff_asymmetric_cancel_two_obligations_wave_key_and_exit(
    tmp_path, monkeypatch
):
    """2-obligation asymmetric cancel_tuning() ([O1] vs [O1, O2]) shares wave batch_key and exits."""
    from .test_defaults import Query

    _deterministic_timer(monkeypatch)
    tuning = contract(default=1, values=(1, 2, 4, 8))

    def make_pair(rank: int, *, cancel_on: str, engine, dependent: bool = False):
        reqs = []
        for idx, (name, rows) in enumerate((("op1", 3), ("op2", 5))):
            base = _scratch_request(name, tuning=tuning, scale=128)
            plan = replace(base.plan, query=Query(rows))
            orig_bench = base.benchmark_call

            def bench(state, orig=orig_bench, op_name=name):
                if rank == 0 and op_name == cancel_on:
                    engine.cancel_tuning()
                return orig(state)

            reqs.append(
                replace(
                    base,
                    plan=plan,
                    dependencies=("op1",) if dependent and idx == 1 else (),
                    benchmark_call=bench,
                )
            )
        return tuple(reqs)

    # Case 2A: Independent wave [op1, op2]; rank 0 finishes op1 then cancels during op2.
    # Rank 0 enters playoff_gather with entries=[op1], rank 1 with entries=[op1, op2].
    e0 = session(tmp_path / "two_r0", compile_workers=0, shard_playoff=True)
    e1 = session(tmp_path / "two_r1", compile_workers=0, shard_playoff=True)
    try:
        e0.configure_tuning_shard(0, (0, 1))
        e1.configure_tuning_shard(1, (0, 1))
        steps = []
        exchanges = []
        r0, r1 = _run_sharded_sessions(
            (e0, e1),
            (
                make_pair(0, cancel_on="op2", engine=e0),
                make_pair(1, cancel_on="op2", engine=e1),
            ),
            step_log=steps,
            collective_log=exchanges,
        )
        assert ("collective_tuning", "playoff_gather") in steps
        assert ("collective_tuning", "playoff_result") not in steps
        gather = next(reqs for reqs in exchanges if reqs[0].step == "playoff_gather")
        assert gather[0].key == gather[1].key
        assert gather[0].payload["stopped"] is True
        assert len(gather[0].payload["entries"]) == 1
        assert gather[1].payload["stopped"] is False
        assert len(gather[1].payload["entries"]) == 2
        for res in (r0, r1):
            assert res.selections["op1"].source == "default"
            assert res.selections["op2"].source == "default"
        assert e0._cache.records == {}
        assert e1._cache.records == {}
    finally:
        e0.close()
        e1.close()

    # Case 2B: Independent wave [op1, op2]; rank 0 cancels during op1 so op2 hits _warmup_only.
    # Both ranks must still derive the exact same wave batch_key across [op1, op2].
    e0 = session(tmp_path / "two_early_r0", compile_workers=0, shard_playoff=True)
    e1 = session(tmp_path / "two_early_r1", compile_workers=0, shard_playoff=True)
    try:
        e0.configure_tuning_shard(0, (0, 1))
        e1.configure_tuning_shard(1, (0, 1))
        steps = []
        exchanges = []
        r0, r1 = _run_sharded_sessions(
            (e0, e1),
            (
                make_pair(0, cancel_on="op1", engine=e0),
                make_pair(1, cancel_on="op1", engine=e1),
            ),
            step_log=steps,
            collective_log=exchanges,
        )
        assert ("collective_tuning", "playoff_gather") in steps
        assert ("collective_tuning", "playoff_result") not in steps
        gather = next(reqs for reqs in exchanges if reqs[0].step == "playoff_gather")
        assert gather[0].key == gather[1].key
        assert gather[0].payload["stopped"] is True
        assert gather[0].payload["entries"] == ()
        assert gather[1].payload["stopped"] is False
        assert len(gather[1].payload["entries"]) == 2
        for res in (r0, r1):
            assert res.selections["op1"].source == "default"
            assert res.selections["op2"].source == "default"
    finally:
        e0.close()
        e1.close()

    # Case 2C: Dependent waves op1 -> op2; rank 0 cancels during op1 -> both flush wave 1 then wave 2.
    e0 = session(tmp_path / "dep_r0", compile_workers=0, shard_playoff=True)
    e1 = session(tmp_path / "dep_r1", compile_workers=0, shard_playoff=True)
    try:
        e0.configure_tuning_shard(0, (0, 1))
        e1.configure_tuning_shard(1, (0, 1))
        exchanges = []
        r0, r1 = _run_sharded_sessions(
            (e0, e1),
            (
                make_pair(0, cancel_on="op1", engine=e0, dependent=True),
                make_pair(1, cancel_on="op1", engine=e1, dependent=True),
            ),
            collective_log=exchanges,
        )
        gathers = [reqs for reqs in exchanges if reqs[0].step == "playoff_gather"]
        assert len(gathers) == 2
        assert gathers[0][0].key == gathers[0][1].key
        assert gathers[1][0].key == gathers[1][1].key
        assert gathers[0][0].key != gathers[1][0].key
        for res in (r0, r1):
            assert res.selections["op1"].source == "default"
            assert res.selections["op2"].source == "default"
    finally:
        e0.close()
        e1.close()


def test_shard_playoff_cancelled_job_advance_empty_collective_tuning(
    tmp_path, monkeypatch
):
    """Direct job.advance(collective_tuning=()) releases a cancelled rank on playoff_gather/result."""
    from .test_defaults import Query

    _deterministic_timer(monkeypatch)
    tuning = contract(default=1, values=(1, 2, 4, 8))

    # Case A: Release cancelled rank awaiting playoff_gather.
    with session(tmp_path / "gather", compile_workers=0, shard_playoff=True) as eng:
        eng.configure_tuning_shard(0, (0, 1))
        requests = tuple(
            replace(
                base := _scratch_request(f"q{i}", tuning=tuning, scale=128),
                plan=replace(base.plan, query=Query(3 + i)),
            )
            for i in range(2)
        )
        job = eng.begin(requests)
        snap = job.advance().ready_cache
        assert snap is not None
        progress = job.advance(cache=(snap, snap))
        while not progress.done and progress.ready_collective_tuning is None:
            progress = job.advance()
        assert progress.ready_collective_tuning is not None
        assert progress.ready_collective_tuning.step == "playoff_gather"
        # Empty exchange is still rejected before cancel_tuning().
        with pytest.raises(ValueError, match="collective tuning exchange"):
            job.advance(collective_tuning=())
        eng.cancel_tuning()
        progress = job.advance(collective_tuning=())
        while not progress.done:
            progress = job.advance()
        res = job.result()
        assert res.selections["q0"].source == "default"
        assert res.selections["q1"].source == "default"
        assert eng._cache.records == {}

    # Case B: Release cancelled rank awaiting playoff_result.
    with session(tmp_path / "result", compile_workers=0, shard_playoff=True) as eng:
        eng.configure_tuning_shard(1, (0, 1))
        req = _scratch_request("op", tuning=tuning, scale=128)
        job = eng.begin((req,))
        snap = job.advance().ready_cache
        assert snap is not None
        progress = job.advance(cache=(snap, snap))
        while not progress.done and progress.ready_collective_tuning is None:
            progress = job.advance()
        gather_req = progress.ready_collective_tuning
        assert gather_req is not None and gather_req.step == "playoff_gather"
        # Feed a valid 2-rank playoff_gather exchange so non-root rank 1 advances to playoff_result.
        peer0 = replace(
            gather_req,
            payload={
                "stopped": False,
                "entries": [
                    {
                        **gather_req.payload["entries"][0],
                        "candidate_index": 0,
                        "latency_us": 5.0,
                    }
                ],
            },
        )
        progress = job.advance(collective_tuning=(peer0, gather_req))
        while not progress.done and progress.ready_collective_tuning is None:
            progress = job.advance()
        assert progress.ready_collective_tuning is not None
        assert progress.ready_collective_tuning.step == "playoff_result"
        with pytest.raises(ValueError, match="collective tuning exchange"):
            job.advance(collective_tuning=())
        eng.cancel_tuning()
        progress = job.advance(collective_tuning=())
        while not progress.done:
            progress = job.advance()
        res = job.result()
        assert res.selections["op"].source == "default"
        assert eng._cache.records == {}

    # Case C: Non-playoff step (warm_agree) still rejects collective_tuning=() even when cancelled.
    with _warm_session(
        tmp_path / "warm", monkeypatch, warm_fast_path=True, shard_playoff=True
    ) as eng:
        eng.configure_tuning_shard(0, (0, 1))
        eng._tuning_cache_synchronized = True
        job = eng.begin((_scratch_request("op", tuning=tuning, scale=128),))
        progress = job.advance()
        assert progress.ready_collective_tuning is not None
        assert progress.ready_collective_tuning.step == "warm_agree"
        eng.cancel_tuning()
        with pytest.raises(ValueError, match="collective tuning exchange"):
            job.advance(collective_tuning=())
        job.close()


def test_effective_collective_rounds_and_race_cache_wal_synchronous(tmp_path):
    """effective_collective_rounds clamps to COLLECTIVE_MAX_ROUNDS; RaceCache sets synchronous=NORMAL on WAL."""
    assert (
        _measurement.effective_collective_rounds(20)
        == _measurement.COLLECTIVE_MAX_ROUNDS
    )
    assert _measurement.effective_collective_rounds(6) == 6

    cache = RaceCache(tmp_path / "wal.sqlite3")
    try:
        mode = cache.connection.execute("PRAGMA journal_mode").fetchone()[0]
        sync = cache.connection.execute("PRAGMA synchronous").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(sync) == 1  # NORMAL
    finally:
        cache.close()
