"""Unit tests for bounded batched collective racing, memory throttling, and playoffs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import (
    CollectiveBucket,
    CollectiveGrid,
    CollectiveRequirement,
    Knob,
    MemoryRequirements,
    ParameterSpace,
    Plan,
    PreparedCall,
    TuningContract,
)
from b12x.preparation import _collective, _measurement
from b12x.preparation._efficiency import capture_autotune_effort
from b12x.preparation._measurement import (
    COLLECTIVE_ELIMINATION_MARGIN,
    SURVIVOR_ROUNDS,
    PreparedRace,
)

from .test_collective_buckets import coordinate
from .test_defaults import Query
from .test_session import _deterministic_timer, session


@dataclass(frozen=True)
class _CandConfig:
    idx: int


def _run_two_rank(sessions, requests_by_rank):
    """Drive two PreparationSessions in lockstep over real collective exchanges."""
    jobs = [
        sess.begin(reqs) for sess, reqs in zip(sessions, requests_by_rank, strict=True)
    ]
    auths = [{}, {}]
    states = [None, None]
    while True:
        for rank in (0, 1):
            if states[rank] is None or not states[rank].done:
                states[rank] = jobs[rank].advance(**auths[rank])
                auths[rank] = {}
        if all(state.done for state in states):
            return [job.result() for job in jobs]
        if all(state.ready_collective_tuning is not None for state in states):
            reqs = tuple(state.ready_collective_tuning for state in states)
            auths = [{"collective_tuning": reqs}, {"collective_tuning": reqs}]
            continue
        if all(state.ready_collectives for state in states):
            key = states[0].ready_collectives[0].key
            auths = [{"collective_key": key}, {"collective_key": key}]
            continue
        # Handle asymmetric advancement (one rank still doing local steps).
        advanced = False
        for rank in (0, 1):
            if (
                not states[rank].done
                and states[rank].ready_collective_tuning is None
                and not states[rank].ready_collectives
            ):
                advanced = True
        if not advanced:
            raise AssertionError(f"deadlocked two-rank driver: {states!r}")


def _make_collective_request(
    *,
    num_candidates: int,
    bucketed: bool = True,
    bucket_limit: int = 4,
    ranks: tuple[int, ...] = (0, 1),
    benchmark_factory=None,
    latencies=None,
):
    values = tuple(range(num_candidates))
    knobs = (Knob(name="idx", values=values),)
    tuning = TuningContract(
        component_id="test.batched_collective",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"rows"}),
        config_fields=frozenset({"idx"}),
        encode_query=lambda q: {"rows": q.rows},
        encode_config=asdict,
        decode_config=lambda d: _CandConfig(**d),
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: _CandConfig(0),
        knobs=knobs,
        parameters=lambda q, d: ParameterSpace(
            knobs=knobs, autotune_effort=capture_autotune_effort()
        ),
        materialize=lambda q, d, a: _CandConfig(**a),
        collective_signature=lambda q: {"rows": q.rows},
        collective_bucket=(
            (
                lambda q: CollectiveBucket(
                    identity={"family": "batched"},
                    size_bytes=q.rows,
                    limit=bucket_limit,
                    grid=CollectiveGrid(upper_bytes=max(16, q.rows), band=0),
                )
            )
            if bucketed
            else None
        ),
    )

    def _default_bench(state):
        val = float(state.idx + 1) if latencies is None else float(latencies[state.idx])
        return PreparedCall(
            run=lambda v=val: 6.0 + v,
            output=6.0 + val,
            produce=lambda: None,
        )

    plan = Plan(
        contract=tuning,
        query=Query(64),
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: SimpleNamespace(idx=s.config.idx),
        _benchmark_call=benchmark_factory or _default_bench,
    )
    return plan.request(
        name="coll",
        collective=CollectiveRequirement(key="coll", ranks=ranks),
        prepare_call=lambda s: PreparedCall(run=lambda: s.idx, output=s.idx),
    )


def _install_real_measure_steps_host_harness(monkeypatch, sample_provider):
    """Run real measure_race_steps on CPU by stubbing only CUDA timers, stream gate, and replay."""
    from b12x.preparation.session import PreparationJob

    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)
    orig_measure = PreparationJob._measure

    def host_measure(self, trials, **kwargs):
        kwargs["launch_exchange"] = None
        return (yield from orig_measure(self, trials, **kwargs))

    monkeypatch.setattr(PreparationJob, "_measure", host_measure)

    class _FakeTimer:
        def __init__(self, call, samples_per_round):
            self.call = call
            self.repetitions = call.benchmark_repetitions
            self._samples_per_round = samples_per_round
            self._round_calls = 0

        def samples(self):
            self._round_calls += 1
            return sample_provider(
                self.call, self._round_calls, self._samples_per_round
            )

        def close(self):
            self.call = None

    def fake_prepare_race_steps(
        calls,
        *,
        device_ordinal,
        samples=2,
        primed=False,
        eviction=None,
        cache_policy="cold",
        repetitions=1,
    ):
        yield
        timers = tuple(_FakeTimer(call, samples) for call in calls)
        return PreparedRace(timers=timers, eviction=None, sample_count=samples)

    def fake_replay_timers(
        timers, *, device_ordinal, sample_count=0, compilation_active=None
    ):
        return 0

    monkeypatch.setattr(_measurement, "prepare_race_steps", fake_prepare_race_steps)
    monkeypatch.setattr(_measurement, "_replay_timers", fake_replay_timers)


def test_batched_collective_real_measure_race_steps_batch0_3rounds_and_120_margin(
    tmp_path, monkeypatch
):
    """Exercise real measure_race_steps: 3-round Batch 0 and 1.20x vs 1.10x Round-0 screening."""
    # Use ~300 us scale so ROUND_BUDGET_US (256 us) produces 1 repeat per round,
    # making Round 0 literally equal to call_num == 1 without adaptive-repeat averaging:
    # 0: 300.0 us (baseline)
    # 1: 300.0 us (leader on Round 0)
    # 2: Round 0 = 348.0 us (1.16x leader -> survives 1.20x, ELIMINATED under 1.10x!),
    #    Round 1 = 285.0 us, Round 2 = 285.0 us -> wins Batch 1 under 1.20x!
    # 3: 450.0 us (1.50x leader -> eliminated after Round 0!)
    # 4: 540.0 us (1.80x leader -> eliminated after Round 0!)
    batch_call_counts: list[dict[int, int]] = []

    def sample_provider(call, call_num, n_samples):
        idx = int(call.run())
        if batch_call_counts:
            batch_call_counts[-1][idx] = batch_call_counts[-1].get(idx, 0) + 1
        if idx == 2:
            val = 348.0 if call_num == 1 else 285.0
        elif idx in (0, 1):
            val = 300.0
        elif idx == 3:
            val = 450.0
        else:
            val = 540.0
        return (val,) * n_samples

    _install_real_measure_steps_host_harness(monkeypatch, sample_provider)
    orig_prepare = _measurement.prepare_race_steps

    def tracking_prepare(*args, **kwargs):
        batch_call_counts.append({})
        return (yield from orig_prepare(*args, **kwargs))

    monkeypatch.setattr(_measurement, "prepare_race_steps", tracking_prepare)

    req = _make_collective_request(
        num_candidates=5,
        bucketed=True,
        benchmark_factory=lambda s: PreparedCall(
            run=lambda i=s.idx: i,
            output=torch.empty(64, dtype=torch.bfloat16),
            produce=lambda: None,
        ),
    )
    with session(tmp_path / "m120", rounds=15, samples=2, race_batch=8) as engine:
        result = engine.prepare((req,), coordinator=coordinate)
        ledger_records = [
            entry["record"] for entry in engine._race_progress_cache().ledger_records()
        ]

    assert result.selections["coll"].config == _CandConfig(2)
    assert len(ledger_records) == 1
    rec = ledger_records[0]
    assert rec["protocol"]["elimination_margin"] == COLLECTIVE_ELIMINATION_MARGIN
    batches = rec["batches"]
    # Batch 0 is candidate 0 alone -> MUST run exactly SURVIVOR_ROUNDS (3), NOT 15!
    assert batches[0]["candidates"] == [0]
    assert batch_call_counts[0] == {0: SURVIVOR_ROUNDS}
    # In Batch 1, candidates 3 & 4 (1.50x / 1.80x) were eliminated after Round 0 (1 call),
    # while candidate 2 (1.16x <= 1.20x) survived all 3 rounds and won!
    assert batch_call_counts[1][3] == 1
    assert batch_call_counts[1][4] == 1
    assert batch_call_counts[1][2] == SURVIVOR_ROUNDS
    cand3 = next(c for c in rec["candidates"] if c["index"] == 3)
    cand4 = next(c for c in rec["candidates"] if c["index"] == 4)
    assert len(cand3["rounds"]) == 1
    assert len(cand4["rounds"]) == 1
    cand2 = next(c for c in rec["candidates"] if c["index"] == 2)
    assert len(cand2.get("screening_rounds", cand2["rounds"])) == SURVIVOR_ROUNDS

    # Direct contrast proving 1.10x WOULD falsely eliminate candidate 2 on Round 0!
    monkeypatch.setattr(_collective, "COLLECTIVE_ELIMINATION_MARGIN", 1.10)
    batch_call_counts.clear()
    req_110 = _make_collective_request(
        num_candidates=5,
        bucketed=True,
        benchmark_factory=lambda s: PreparedCall(
            run=lambda i=s.idx: i,
            output=torch.empty(64, dtype=torch.bfloat16),
            produce=lambda: None,
        ),
    )
    with session(tmp_path / "m110", rounds=15, samples=2, race_batch=8) as engine_110:
        res_110 = engine_110.prepare((req_110,), coordinator=coordinate)
    # Under 1.10x, candidate 2 was eliminated at Round 0 (only 1 call) and LOST!
    assert batch_call_counts[1][2] == 1
    assert res_110.selections["coll"].config != _CandConfig(2)


def test_collective_asymmetric_race_batch_agreement_and_cache_policy_mismatch(
    tmp_path, monkeypatch
):
    """Ranks with different race_batch agree on min(); mismatched cache_policy fails loudly."""
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)

    latencies = {i: 20.0 - i * 0.5 for i in range(10)}
    latencies[7] = 5.0
    req0 = _make_collective_request(num_candidates=10, latencies=latencies)
    req1 = _make_collective_request(num_candidates=10, latencies=latencies)

    with (
        session(tmp_path / "r0", race_batch=8) as s0,
        session(tmp_path / "r1", race_batch=3) as s1,
    ):
        res0, res1 = _run_two_rank((s0, s1), ((req0,), (req1,)))
        led0 = s0._race_progress_cache().ledger_records()[0]["record"]
        led1 = s1._race_progress_cache().ledger_records()[0]["record"]
    assert res0.selections["coll"].config == _CandConfig(7)
    assert res1.selections["coll"].config == _CandConfig(7)
    # Both ranks agreed on min(8, 3) = 3 challengers per batch (max 4 trials per batch).
    assert led0["protocol"]["race_batch"] == 3
    assert led1["protocol"]["race_batch"] == 3
    assert max(len(b["candidates"]) for b in led0["batches"]) == 4
    assert [b["candidates"] for b in led0["batches"]] == [
        b["candidates"] for b in led1["batches"]
    ]

    # Mismatched cache_policy must raise ValueError symmetrically.
    req0_m = _make_collective_request(num_candidates=4, latencies=latencies)
    req1_m = _make_collective_request(num_candidates=4, latencies=latencies)
    with (
        session(tmp_path / "m0", cache_policy="cold") as s0,
        session(tmp_path / "m1", cache_policy="warm") as s1,
    ):
        with pytest.raises(ValueError, match="cache_policy"):
            _run_two_rank((s0, s1), ((req0_m,), (req1_m,)))


def test_collective_memory_throttling_multi_buffer_output_none_and_small_unbucketed(
    tmp_path, monkeypatch
):
    """Verify _trial_owned_nbytes multi-buffer/dedup/exclusion and dynamic VRAM throttling."""
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)

    # 1. Direct unit check of _trial_owned_nbytes: sums private buffers, dedups views,
    #    skips shared runtime and _Reference objects, handles output=None.
    t1 = torch.empty(1024, dtype=torch.uint8)
    t1_view = t1[128:512]
    t2 = torch.empty(2048, dtype=torch.uint8)
    shared_ref = SimpleNamespace(
        seeds=(torch.empty(9999, dtype=torch.uint8),), expected=()
    )
    shared_rt = SimpleNamespace(
        lazy_storage_key=lambda: "rt",
        slab=torch.empty(8888, dtype=torch.uint8),
    )
    fixture = SimpleNamespace(
        source=t1, alias=t1_view, residual=t2, reference=shared_ref
    )
    state = SimpleNamespace(runtime=shared_rt)
    priming_buf = torch.empty(4096, dtype=torch.uint8)
    call = PreparedCall(
        run=lambda: None,
        output=None,
        owners=(fixture, shared_rt),
        priming_owners=(priming_buf,),
    )
    assert _collective._trial_owned_nbytes(call, state=state) == 1024 + 2048 + 4096

    # 2. 10-candidate bucketed race where each trial owns 48 MiB across two tensors
    #    with output=None -> 128 MiB // 48 MiB = 2 total trials -> pairwise (max batch len 2)!
    def big_bench(state):
        a = torch.empty(24 << 20, dtype=torch.uint8)
        b = torch.empty(24 << 20, dtype=torch.uint8)
        val = 10.0 + float(state.idx)
        return PreparedCall(
            run=lambda v=val: v,
            output=None,
            produce=lambda: None,
            owners=(a, b),
        )

    req_big = _make_collective_request(
        num_candidates=6, bucketed=True, benchmark_factory=big_bench
    )
    with session(tmp_path / "big", race_batch=8) as engine:
        engine.prepare((req_big,), coordinator=coordinate)
        led_big = engine._race_progress_cache().ledger_records()[0]["record"]
    assert max(len(b["candidates"]) for b in led_big["batches"]) == 2
    assert not any(b["playoff"] for b in led_big["batches"])

    # 3. C2-1 strict budget enforcement via pre-capture deferral:
    #    Champion=40 MiB, cand 1=40 MiB (live=80 MiB), cand 2=60 MiB (would be 140 MiB > 128 MiB!).
    #    cand 2 MUST be deferred before measurement so Batch 1 runs [0, 1] (80 MiB <= 128 MiB)
    #    and Batch 2 runs [champ, 2] (100 MiB <= 128 MiB)!
    sizes_c21 = {0: 40 << 20, 1: 40 << 20, 2: 60 << 20, 3: 40 << 20}

    def c21_bench(state):
        buf = torch.empty(sizes_c21[state.idx], dtype=torch.uint8)
        val = 10.0 + float(state.idx)
        return PreparedCall(
            run=lambda v=val: 6.0 + v,
            output=buf,
            produce=lambda: None,
        )

    # Note: _deterministic_timer inspects call.output; use a lightweight stub timer
    # reading call.run() so tensor outputs work directly.
    monkeypatch.setattr(
        _measurement,
        "measure_race_steps",
        lambda race, **kw: (
            (yield),
            _measurement.RaceMeasurements(
                tuple(float(call.run()) for call in race.calls), 0
            ),
        )[1],
    )
    req_c21 = _make_collective_request(
        num_candidates=4, bucketed=True, benchmark_factory=c21_bench
    )
    with session(tmp_path / "c21", race_batch=8) as engine:
        engine.prepare((req_c21,), coordinator=coordinate)
        led_c21 = engine._race_progress_cache().ledger_records()[0]["record"]
    # Every measured batch stayed strictly within 128 MiB!
    for batch in led_c21["batches"]:
        total_mib = sum(sizes_c21[idx] for idx in batch["candidates"]) >> 20
        assert total_mib <= 128, (
            f"batch {batch['candidates']} exceeded 128 MiB: {total_mib}"
        )
    assert led_c21["batches"][1]["candidates"] == [0, 1]
    assert led_c21["batches"][2]["candidates"] == [0, 2]

    # 3b. Partial-rank unknown footprint in a bucketed race must preserve the peer's
    #     known 60 MiB size rather than discarding it to None.
    def r0_c21(state):
        buf = torch.empty(sizes_c21[state.idx], dtype=torch.uint8)
        val = 10.0 + float(state.idx)
        return PreparedCall(run=lambda v=val: 6.0 + v, output=buf, produce=lambda: None)

    def r1_partial_unknown(state):
        val = 10.0 + float(state.idx)
        if state.idx == 2:
            return PreparedCall(
                run=lambda v=val: 6.0 + v, output=None, produce=lambda: None
            )
        buf = torch.empty(sizes_c21[state.idx], dtype=torch.uint8)
        return PreparedCall(run=lambda v=val: 6.0 + v, output=buf, produce=lambda: None)

    req_pu0 = _make_collective_request(
        num_candidates=4, bucketed=True, benchmark_factory=r0_c21
    )
    req_pu1 = _make_collective_request(
        num_candidates=4, bucketed=True, benchmark_factory=r1_partial_unknown
    )
    with (
        session(tmp_path / "pu0", race_batch=8) as s0,
        session(tmp_path / "pu1", race_batch=8) as s1,
    ):
        _run_two_rank((s0, s1), ((req_pu0,), (req_pu1,)))
        led_pu0 = s0._race_progress_cache().ledger_records()[0]["record"]
    for batch in led_pu0["batches"]:
        total_mib = sum(sizes_c21[idx] for idx in batch["candidates"]) >> 20
        assert total_mib <= 128, f"partial-unknown batch exceeded 128 MiB: {total_mib}"
    assert led_pu0["batches"][1]["candidates"] == [0, 1]
    assert led_pu0["batches"][2]["candidates"] == [0, 2]

    # 4. C2-2 mixed known + unknown footprints on unbucketed 9-candidate race:
    #    cand 0 = 4 MiB, cands 1..8 = unknown (output=None, owners=()) -> must fall back
    #    to pairwise as soon as unknown footprint is observed!
    def mixed_unknown_bench(state):
        val = 10.0 + float(state.idx)
        if state.idx == 0:
            buf = torch.empty(4 << 20, dtype=torch.uint8)
            return PreparedCall(
                run=lambda v=val: 6.0 + v, output=buf, produce=lambda: None
            )
        return PreparedCall(
            run=lambda v=val: 6.0 + v, output=None, produce=lambda: None
        )

    req_mixed_unk = _make_collective_request(
        num_candidates=9, bucketed=False, benchmark_factory=mixed_unknown_bench
    )
    with session(tmp_path / "mixed_unk", race_batch=8) as engine:
        engine.prepare((req_mixed_unk,), coordinator=coordinate)
        led_mu = engine._race_progress_cache().ledger_records()[0]["record"]
    assert max(len(b["candidates"]) for b in led_mu["batches"]) == 2

    # 5. Small unbucketed race (6 candidates <= 8) stays pairwise.
    req_small_unb = _make_collective_request(num_candidates=6, bucketed=False)
    with session(tmp_path / "small_unb", race_batch=8) as engine:
        engine.prepare((req_small_unb,), coordinator=coordinate)
        led_su = engine._race_progress_cache().ledger_records()[0]["record"]
    assert max(len(b["candidates"]) for b in led_su["batches"]) == 2

    # 6. Unbucketed race with all-unknown footprints (output=None, owners=(), 10 candidates)
    #    fails safe to pairwise.
    req_unknown = _make_collective_request(
        num_candidates=10,
        bucketed=False,
        benchmark_factory=lambda s: PreparedCall(
            run=lambda v=float(s.idx + 1): 6.0 + v,
            output=None,
            produce=lambda: None,
        ),
    )
    with session(tmp_path / "unknown", race_batch=8) as engine:
        engine.prepare((req_unknown,), coordinator=coordinate)
        led_unk = engine._race_progress_cache().ledger_records()[0]["record"]
    assert max(len(b["candidates"]) for b in led_unk["batches"]) == 2


def test_collective_clock_drift_playoff_preserves_dethroned_winner_and_ledger_rounds(
    tmp_path, monkeypatch
):
    """Cross-batch clock drift must still include dethroned winner in playoff and preserve ledger rounds."""
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)

    # 10 candidates with race_batch=4 ->
    #   Batch 0: [0]
    #   Batch 1: [0, 1, 2, 3, 4] (normal clock: 1=10.0, 2=10.5, 0/3/4=30.0) -> winner=1
    #   Batch 2: [1, 5, 6, 7, 8] (+50% slow clock: 1=15.0, 5=14.7 [norm 9.8], 6/7/8=30.0) -> winner=5
    #   Batch 3: [5, 9] (trailing singleton pairwise: 5=15.0, 9=30.0) -> winner=5, paired_with={(5, 9)}
    #   Playoff 1: [5, 1] (matched clock: 1=10.0 beats 5=10.4!) -> champion becomes 1!
    #   Playoff 2: [1, 2] (matched clock: 1=10.0 beats 2=10.5!) -> champion stays 1!
    batch_counter = [0]

    class _DriftTimer:
        def __init__(self, call, batch_id, n_samples):
            self.call = call
            self.repetitions = 1
            self._batch_id = batch_id
            self._n = n_samples

        def samples(self):
            idx = int(self.call.run())
            b = self._batch_id
            if b == 1:
                table = {0: 30.0}
            elif b == 2:
                table = {0: 30.0, 1: 10.0, 2: 10.5, 3: 30.0, 4: 30.0}
            elif b == 3:
                # +50% clock slowdown during Batch 2!
                table = {1: 15.0, 5: 14.7, 6: 30.0, 7: 30.0, 8: 30.0}
            elif b == 4:
                # Trailing singleton [5, 9]
                table = {5: 15.0, 9: 30.0}
            elif b == 5:
                # Playoff 1: [5, 1] under matched clock -> 1 truly beats 5!
                table = {5: 10.4, 1: 10.0}
            else:
                # Playoff 2: [1, 2] under matched clock -> 1 beats 2!
                table = {1: 10.0, 2: 10.5}
            return (table[idx],) * self._n

        def close(self):
            self.call = None

    def fake_prepare(calls, *, device_ordinal, samples=2, **kw):
        batch_counter[0] += 1
        bid = batch_counter[0]
        yield
        return PreparedRace(
            timers=tuple(_DriftTimer(c, bid, samples) for c in calls),
            eviction=None,
            sample_count=samples,
        )

    from b12x.preparation.session import PreparationJob

    orig_measure = PreparationJob._measure

    def host_measure(self, trials, **kwargs):
        kwargs["launch_exchange"] = None
        return (yield from orig_measure(self, trials, **kwargs))

    monkeypatch.setattr(PreparationJob, "_measure", host_measure)
    monkeypatch.setattr(_measurement, "prepare_race_steps", fake_prepare)
    monkeypatch.setattr(
        _measurement,
        "_replay_timers",
        lambda timers, *, device_ordinal, sample_count=0, compilation_active=None: 0,
    )

    req = _make_collective_request(
        num_candidates=10,
        bucketed=True,
        bucket_limit=3,
        benchmark_factory=lambda s: PreparedCall(
            run=lambda i=s.idx: i,
            output=torch.empty(64, dtype=torch.bfloat16),
            produce=lambda: None,
        ),
    )
    with session(tmp_path, rounds=15, samples=2, race_batch=4) as engine:
        result = engine.prepare((req,), coordinator=coordinate)
        led = engine._race_progress_cache().ledger_records()[0]["record"]

    assert result.selections["coll"].config == _CandConfig(1)
    assert result.benchmarked_candidates == 10
    playoffs = [b for b in led["batches"] if b["playoff"]]
    assert [b["candidates"] for b in playoffs] == [[5, 1], [1, 2]]
    # Verify candidate 1 participated in BOTH playoffs and RaceLedger preserved all
    # playoff rounds sequentially without overwriting Playoff 1's rounds!
    cand1 = next(c for c in led["candidates"] if c["index"] == 1)
    assert "screening_rounds" in cand1
    assert len(cand1["rounds"]) >= 6
    assert [r["round"] for r in cand1["rounds"]] == list(range(len(cand1["rounds"])))
    # bucket_choices ranks champion 1 first, followed by 5 and 2 (normalized latencies).
    assert result.coverage["coll"]["bucket_choices"] == (
        {"idx": 1},
        {"idx": 5},
        {"idx": 2},
    )


@pytest.mark.parametrize("cancel_at", ("mid_batch", "mid_playoff", "at_selected"))
def test_collective_cancellation_mid_batch_playoff_and_selected_leaves_no_cache(
    tmp_path, monkeypatch, cancel_at
):
    """One-rank cancellation during batch, playoff, or final selected step returns default and skips cache."""
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(_collective, "capture_benchmark_call", lambda call, **kw: call)

    latencies = {i: 20.0 for i in range(6)}
    latencies[1] = 10.0
    latencies[2] = 10.5
    req0 = _make_collective_request(num_candidates=6, latencies=latencies)
    req1 = _make_collective_request(num_candidates=6, latencies=latencies)

    with (
        session(tmp_path / "c0", race_batch=4) as s0,
        session(tmp_path / "c1", race_batch=4) as s1,
    ):
        jobs = [s0.begin((req0,)), s1.begin((req1,))]
        auths = [{}, {}]
        states = [None, None]
        triggered = False
        saw_selected = False
        while True:
            for rank in (0, 1):
                if states[rank] is None or not states[rank].done:
                    states[rank] = jobs[rank].advance(**auths[rank])
                    auths[rank] = {}
            if all(state.done for state in states):
                res0, res1 = jobs[0].result(), jobs[1].result()
                break
            if all(state.ready_collective_tuning is not None for state in states):
                step = states[0].ready_collective_tuning.step
                if step == "selected":
                    saw_selected = True
                if not triggered:
                    if cancel_at == "mid_batch" and step == "bound/2":
                        s1.cancel_tuning()
                        triggered = True
                    elif cancel_at == "mid_playoff" and step.startswith(
                        "playoff/bound/"
                    ):
                        s1.cancel_tuning()
                        triggered = True
                    elif (
                        cancel_at == "at_selected"
                        and step.startswith("playoff/validated/")
                        and step.count("/") == 2
                    ):
                        # Payoff validation payloads already carry cancel=False; cancelling
                        # here lets playoff finish and triggers cancel at the "selected" step.
                        s1.cancel_tuning()
                        triggered = True
                reqs = tuple(state.ready_collective_tuning for state in states)
                auths = [{"collective_tuning": reqs}, {"collective_tuning": reqs}]
            elif all(state.ready_collectives for state in states):
                key = states[0].ready_collectives[0].key
                auths = [{"collective_key": key}, {"collective_key": key}]
        assert triggered
        if cancel_at == "at_selected":
            assert saw_selected
        assert res0.selections["coll"].source == "default"
        assert res1.selections["coll"].source == "default"
        # Selection cache and tuning ledger must remain empty (no cancelled entry committed).
        assert not s0._selection_cache().records
        assert not s1._selection_cache().records
        assert not s0._race_progress_cache().ledger_records()
        assert not s1._race_progress_cache().ledger_records()
