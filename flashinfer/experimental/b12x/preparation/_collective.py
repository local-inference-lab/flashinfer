"""Group-coordinated candidate races using the preparation sampler."""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from ._cache import digest
from ._efficiency import AutotuneEffort
from ._ledger import RaceLedger
from ._measurement import (
    COLLECTIVE_ELIMINATION_MARGIN,
    SURVIVOR_ROUNDS,
    capture_benchmark_call,
    effective_collective_rounds,
    no_compilation,
)
from .tuning import CollectiveBucket
from . import types as _types
from .types import (
    CollectiveTuningRequirement,
    FrozenMapping,
    call_scope,
)


if TYPE_CHECKING:
    from .session import _Obligation


@dataclass(frozen=True)
class _CollectiveCalibration:
    role: Literal["full", "refined", "reused"]
    parents: tuple[_Obligation, ...] = ()


@dataclass(frozen=True)
class _CollectiveCalibrationRecord:
    bucket: CollectiveBucket
    ranks: tuple[int, ...]
    key: str
    coverage: FrozenMapping
    role: Literal["full", "refined", "reused"]
    parents: tuple[tuple[str, tuple[FrozenMapping, ...]], ...]


def _parent_records(calibration):
    return tuple(
        (
            parent.key,
            tuple(
                FrozenMapping(choice) for choice in parent.coverage["bucket_choices"]
            ),
        )
        for parent in calibration.parents
    )


def validate_retained_calibration(obligation):
    calibration = obligation.collective_calibration
    if calibration is None:
        return
    record = obligation.collective_record
    if record.role == "full":
        return
    if any(parent.selection.source == "default" for parent in calibration.parents):
        return
    if calibration.role != record.role or record.parents != _parent_records(
        calibration
    ):
        raise ValueError(
            f"retained collective {obligation.request.name} has a {record.role} calibration "
            f"that cannot supply the declared {calibration.role} calibration"
        )


# Cap concurrent challengers in a collective race batch so private benchmark
# fixtures and CUDA graphs stay within a bounded memory footprint per rank.
_COLLECTIVE_RACE_BATCH = 8
_COLLECTIVE_BATCH_PAYLOAD_BUDGET = 128 << 20
_COLLECTIVE_PLAYOFF_MAX_CANDIDATES = 3


def _trial_owned_nbytes(call, *, state=None) -> int | None:
    """Estimate unique private tensor storage bytes owned by one trial, or None if unknown."""
    try:
        import torch
    except Exception:
        return None
    runtime = None if state is None else getattr(state, "runtime", None)
    seen_storages: set[tuple[str, int, int]] = set()
    seen_objects: set[int] = set()
    total = 0
    found_tensor = False

    def visit(obj, depth: int) -> None:
        nonlocal total, found_tensor
        if obj is None or depth > 5 or obj is state or obj is runtime:
            return
        obj_id = id(obj)
        if obj_id in seen_objects:
            return
        seen_objects.add(obj_id)
        if isinstance(obj, torch.Tensor):
            found_tensor = True
            try:
                storage = obj.untyped_storage()
                nbytes = int(storage.nbytes())
                key = (str(obj.device), int(storage.data_ptr()), nbytes)
            except Exception:
                nbytes = int(obj.numel()) * int(obj.element_size())
                key = (str(obj.device), obj_id, nbytes)
            if key not in seen_storages:
                seen_storages.add(key)
                total += nbytes
            return
        # Skip shared collective runtimes, IPC handle owners, and shared
        # reference fixtures so we measure trial-private operand memory.
        if (
            isinstance(obj, type)
            or callable(getattr(obj, "lazy_storage_key", None))
            or hasattr(obj, "ipc_handles")
            or hasattr(obj, "peer_ptrs")
            or hasattr(obj, "contract")
            or hasattr(obj, "session_id")
            or (hasattr(obj, "seeds") and hasattr(obj, "expected"))
        ):
            return
        if isinstance(obj, (tuple, list, set, frozenset)):
            for item in obj:
                visit(item, depth + 1)
        elif isinstance(obj, Mapping):
            for item in obj.values():
                visit(item, depth + 1)
        else:
            if hasattr(obj, "__dict__"):
                for attr, value in vars(obj).items():
                    if attr in ("state", "runtime", "reference"):
                        continue
                    visit(value, depth + 1)
            for cls in type(obj).__mro__:
                slots = cls.__dict__.get("__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for attr in slots:
                    if attr in (
                        "__dict__",
                        "__weakref__",
                        "state",
                        "runtime",
                        "reference",
                    ):
                        continue
                    if hasattr(obj, attr):
                        visit(getattr(obj, attr), depth + 1)

    visit(call.output, 0)
    visit(call.owners, 0)
    visit(getattr(call, "priming_owners", ()), 0)
    return total if found_tensor else None


class _Cancelled(Exception):
    pass


def tuning_bucket(obligation):
    request = obligation.request
    contract = request.plan.contract
    callback = contract.collective_bucket
    if request.collective is None or callback is None:
        return None
    space = obligation.configuration.space
    if (
        space is None
        or space.autotune_effort is not AutotuneEffort.DEFAULT
        or obligation.configuration.pinned is not None
        or request.dependencies
        or request.benchmark_call is not request.plan._benchmark_call
    ):
        return None
    if obligation.ready:
        record = obligation.collective_record
        return None if record is None else record.bucket
    bucket = callback(request.plan.query)
    if bucket is None:
        return None
    if not isinstance(bucket, CollectiveBucket):
        raise TypeError("collective_bucket must return a CollectiveBucket or None")
    eligible = tuple(
        sorted((assignment for assignment, _ in obligation.candidates), key=digest)
    )
    return replace(
        bucket,
        identity=FrozenMapping(
            dict(
                contract=(
                    contract.component_id,
                    contract.query_schema_version,
                    contract.config_schema_version,
                    contract.semantic_version,
                    contract.candidate_contract_version,
                    contract.source_fingerprint,
                ),
                invocation=request.plan.invocation.to_dict(),
                bucket=bucket.identity,
                parameters=tuple(knob.name for knob in contract.knobs),
                limit=bucket.limit,
                eligible=eligible,
            )
        ),
    )


def calibration_order(obligations):
    """Order full calibrations, refined intervals, and exact-query validation."""
    grids = {}
    for index, obligation in enumerate(obligations):
        if obligation.selection is not None and not obligation.ready:
            continue
        bucket = tuning_bucket(obligation)
        if bucket is None:
            continue
        key = digest(
            FrozenMapping(
                dict(
                    ranks=obligation.request.collective.ranks,
                    identity=bucket.identity,
                )
            )
        )
        grids.setdefault(key, []).append((index, obligation, bucket))

    ordered = {"full": [], "refined": [], "reused": []}
    grid_indices = set()
    for family, members in sorted(grids.items()):
        intervals = {}
        for member in members:
            intervals.setdefault(member[2].grid.upper_bytes, []).append(member)
        fine = [
            min(
                group,
                key=lambda item: (-item[2].size_bytes, item[1].request.collective.key),
            )
            for group in intervals.values()
        ]
        fine.sort(key=lambda item: (item[2].size_bytes, item[1].request.collective.key))
        bands = {}
        for member in fine:
            bands[member[2].grid.band] = member
        anchors = {member[0]: member for member in (fine[0], *bands.values())}
        full = sorted(anchors.values(), key=lambda item: item[2].size_bytes)
        for position, representative, bucket in fine:
            if position in anchors:
                calibration = _CollectiveCalibration("full")
            else:
                lower = max(
                    (item for item in full if item[2].size_bytes < bucket.size_bytes),
                    key=lambda item: item[2].size_bytes,
                )
                upper = min(
                    (item for item in full if item[2].size_bytes > bucket.size_bytes),
                    key=lambda item: item[2].size_bytes,
                )
                calibration = _CollectiveCalibration("refined", (lower[1], upper[1]))
            representative.collective_calibration = calibration
            ordered[calibration.role].append(
                (family, bucket.size_bytes, representative)
            )
            for index, obligation, member_bucket in intervals[bucket.grid.upper_bytes]:
                grid_indices.add(index)
                if obligation is not representative:
                    obligation.collective_calibration = _CollectiveCalibration(
                        "reused", (representative,)
                    )
                    ordered["reused"].append(
                        (family, member_bucket.size_bytes, obligation)
                    )
    result = [
        item
        for role in ("full", "refined", "reused")
        for _, _, item in sorted(
            ordered[role],
            key=lambda entry: (entry[0], entry[1], entry[2].request.collective.key),
        )
    ]
    result.extend(
        item for index, item in enumerate(obligations) if index not in grid_indices
    )
    return result


def exchange(requirement, step, **payload):
    peers = yield CollectiveTuningRequirement(
        requirement.key, requirement.ranks, step, FrozenMapping(payload)
    )
    return tuple(item.payload for item in peers)


def _same(peers, field):
    value = peers[0][field]
    if any(peer[field] != value for peer in peers[1:]):
        raise ValueError(f"collective tuning ranks disagree on {field}")
    return value


def _load(job, obligation, record):
    from .._lib.utils.l2 import device_l2_cache_bytes_scope

    contract = obligation.request.plan.contract
    configuration = obligation.configuration
    assignment = FrozenMapping(record["assignment"])
    configuration.space.validate(assignment)
    with device_l2_cache_bytes_scope(
        job.session.device.identity, job.session.device.l2_cache_size
    ):
        config = contract._lower(configuration.query, configuration.device, assignment)
    if contract.config_payload(config) != record["config"]:
        raise ValueError("collective cached assignment differs from its configuration")
    obligation.coverage = dict(record["coverage"])
    job._cache_hits += 1
    return job._selection(obligation, config, "cached", assignment)


def _validate_bucket_choices(bucket, choices, assignment, parent_choices):
    if not isinstance(choices, (tuple, list)) or not 0 < len(choices) <= bucket.limit:
        raise ValueError(
            "collective bucket choices must be nonempty and within the limit"
        )
    if any(not isinstance(choice, Mapping) for choice in choices):
        raise ValueError("collective bucket choices must be complete assignments")
    choices = tuple(FrozenMapping(choice) for choice in choices)
    unique = set(choices)
    if not unique.issubset(bucket.identity["eligible"]):
        raise ValueError("collective bucket choice is outside its eligible assignments")
    if len(unique) != len(choices):
        raise ValueError("collective bucket choices must be unique")
    if choices[0] != FrozenMapping(assignment):
        raise ValueError("cached collective grid winner differs from its first choice")
    if parent_choices is not None and not unique.issubset(parent_choices):
        raise ValueError("cached collective choices differ from its grid parents")


def select(job, obligation, selections):
    requirement = obligation.request.collective
    contract = obligation.request.plan.contract
    if contract.collective_signature is None:
        raise ValueError(
            "collective tuning requires a group-consistent query signature"
        )
    bucket = tuning_bucket(obligation)
    bucket_payload = None
    grid = None
    if bucket is not None:
        grid = obligation.collective_calibration or _CollectiveCalibration("full")
        bucket_payload = dict(
            identity=bucket.identity.to_dict(),
            size_bytes=bucket.size_bytes,
            parameters=bucket.identity["parameters"],
            limit=bucket.limit,
            grid=dict(upper_bytes=bucket.grid.upper_bytes, band=bucket.grid.band),
        )
    grid_payload = (
        None
        if grid is None
        else dict(
            role=grid.role,
            parents=tuple(parent.request.collective.key for parent in grid.parents),
        )
    )
    candidates = tuple(
        (assignment.to_dict(), contract.config_payload(config).to_dict())
        for assignment, config in obligation.candidates
    )
    effective_rounds = effective_collective_rounds(job.session.rounds)
    local_race_batch = max(1, min(job.session.race_batch, _COLLECTIVE_RACE_BATCH))
    peers = yield from exchange(
        requirement,
        "catalog",
        candidates=candidates,
        signature=contract.collective_signature(obligation.request.plan.query),
        local_key=job._choice_key(obligation, selections),
        device=job.session.device.uuid,
        cache_only=job.session.cache_only,
        cache_policy=job.session.cache_policy,
        rounds=effective_rounds,
        samples=job.session.samples,
        race_batch=local_race_batch,
        cancel=job.session._stop.is_set(),
        bucket=bucket_payload,
        grid=grid_payload,
    )
    for field in (
        "signature",
        "candidates",
        "cache_only",
        "cache_policy",
        "rounds",
        "samples",
        "bucket",
        "grid",
    ):
        _same(peers, field)
    if any(
        type(peer["race_batch"]) is not int or peer["race_batch"] < 1 for peer in peers
    ):
        raise ValueError("collective tuning ranks reported invalid race_batch")
    agreed_race_batch = min(peer["race_batch"] for peer in peers)
    if any(peer["cancel"] for peer in peers):
        return job._selection(obligation, obligation.configuration.default, "default")
    grid_parents = ()
    grid_choices = None
    if grid is not None:
        if any(parent.selection.source == "default" for parent in grid.parents):
            return job._selection(
                obligation, obligation.configuration.default, "default"
            )
        grid_parents = tuple(
            (key, tuple(choice.to_dict() for choice in choices))
            for key, choices in _parent_records(grid)
        )
        if grid.role == "refined":
            grid_choices = {
                FrozenMapping(choice)
                for _, choices in grid_parents
                for choice in choices
            }
        elif grid.role == "reused":
            grid_choices = (FrozenMapping(grid_parents[0][1][0]),)
    cache_identity = {
        "measurement": (
            "collective_max_stream_gated_graph_v7_aligned_sample_token_scaled"
        ),
        "repetitions": {"reduction_token_target": 100, "default": 1},
        "rounds": effective_rounds,
        "samples": job.session.samples,
        "members": tuple((peer["device"], peer["local_key"]) for peer in peers),
    }
    if bucket is not None:
        cache_identity["collective_bucket"] = (2, bucket_payload)
        # Version 2 bucket keys reserve this field.
        cache_identity["bucket_calibration"] = None
        cache_identity["collective_grid"] = (1, grid.role, grid_parents)
    obligation.key = digest(cache_identity)
    cache = job.session._selection_cache()
    peers = yield from exchange(
        requirement,
        "cache",
        record=cache.get(obligation.key),
        grid_parents=grid_parents,
    )
    _same(peers, "grid_parents")
    record = next(
        (peer["record"] for peer in peers if peer["record"] is not None), None
    )
    if record is not None:
        if bucket is not None:
            _validate_bucket_choices(
                bucket,
                record["coverage"].get("bucket_choices"),
                record["assignment"],
                grid_choices,
            )
        selection = _load(job, obligation, record)
    else:
        if job.session.cache_only:
            raise LookupError(
                f"no completed collective selection for {obligation.request.name}"
            )
        if obligation.request.benchmark_call is None:
            raise ValueError(
                "collective tuning requires a representative benchmark call"
            )
        if grid is not None and grid.role == "refined":
            before = len(obligation.candidates)
            obligation.candidates = [
                (assignment, config)
                for assignment, config in obligation.candidates
                if assignment in grid_choices
            ]
            if not obligation.candidates:
                raise ValueError(
                    "collective bucket choices have no eligible configurations"
                )
            obligation.coverage["bucket_pruned_count"] = before - len(
                obligation.candidates
            )
        try:
            if grid is not None and grid.role == "reused":
                selection = yield from _reuse_calibration(
                    job, obligation, grid_choices[0]
                )
            else:
                selection = yield from race(
                    job, obligation, bucket=bucket, race_batch=agreed_race_batch
                )
        except _Cancelled:
            return job._selection(
                obligation, obligation.configuration.default, "default"
            )
    if grid is not None:
        obligation.collective_record = _CollectiveCalibrationRecord(
            bucket,
            requirement.ranks,
            obligation.key,
            FrozenMapping(obligation.coverage),
            grid.role,
            _parent_records(grid),
        )
    return selection


def _prepare_trial(
    job,
    obligation,
    index,
    assignment,
    config,
    live,
    *,
    ledger=None,
    capture=True,
    step_prefix="",
    trial_nbytes_out=None,
    defer_if_over_bytes=None,
    bucket_present=False,
):
    from .session import _CallGuard, _Trial

    requirement = obligation.request.collective
    contract = obligation.request.plan.contract
    job._phase = "preparing candidates"
    if ledger is not None and index not in ledger.precompiled:
        ledger.note_precompiled(
            index,
            obligation.programs.get(contract.config_payload(config), frozenset()),
        )
    compile_started = time.perf_counter()
    try:
        programs = yield from job._compile(obligation, config, required=True)
        yield from job._wait_programs(programs, obligation)
    finally:
        if ledger is not None:
            ledger.add_phase("compile", time.perf_counter() - compile_started)
    compile_assignment = obligation.configuration.space.compile_assignment(assignment)
    previous = obligation.compile_assignments.setdefault(compile_assignment, programs)
    if previous != programs:
        raise ValueError("collective runtime parameter changed actual compile keys")
    selected = job._selection(obligation, config, "tuned", assignment)
    state, call, guard, retained = job._call(
        obligation,
        selected,
        obligation.request.benchmark_call,
        synchronize=False,
        prime=False,
    )
    trial = _Trial(index, assignment, config, call, guard, retained, state)
    live.append(trial)
    job._temporaries.remove(guard.finish)
    local_trial_nbytes = _trial_owned_nbytes(call, state=state)
    peers = yield from exchange(
        requirement,
        f"{step_prefix}bound/{index}",
        cancel=job.session._stop.is_set(),
        producers=len(call.benchmark_producers) or 1,
        has_producer=call.produce is not None,
        repetitions=call.benchmark_repetitions,
        trial_nbytes=local_trial_nbytes,
    )
    _same(peers, "producers")
    repetitions = _same(peers, "repetitions")
    if type(repetitions) is not int or repetitions <= 0:
        raise ValueError("benchmark repetitions must be a positive integer")
    if not all(peer["has_producer"] for peer in peers):
        raise ValueError(
            "collective benchmark requires an input producer on every rank"
        )
    if any(peer["cancel"] for peer in peers):
        raise _Cancelled
    known_sizes = [
        int(peer["trial_nbytes"])
        for peer in peers
        if peer.get("trial_nbytes") is not None
    ]
    unknown_nbytes = any(peer.get("trial_nbytes") is None for peer in peers)
    agreed_nbytes = max(known_sizes) if known_sizes else None
    if trial_nbytes_out is not None:
        trial_nbytes_out[index] = agreed_nbytes
    if defer_if_over_bytes is not None and (
        (unknown_nbytes and not bucket_present)
        or (agreed_nbytes is not None and agreed_nbytes > defer_if_over_bytes)
    ):
        job.session._synchronize()
        trial.close()
        live.remove(trial)
        return None
    # Every rank has bound its operands before collective priming starts.
    for producer_index, producer in enumerate(
        call.benchmark_producers or (call.produce,)
    ):
        if producer is None:
            raise ValueError("collective benchmark requires an input producer")
        with job.session._gpu_scope(), no_compilation():
            with call_scope():
                if call.reset is not None:
                    call.reset()
                producer()
                call.invoke()
            job.session._synchronize()
            validation_error = None
            try:
                if call.validate is not None:
                    call.validate()
            except BaseException as error:
                validation_error = error
        peers = yield from exchange(
            requirement,
            f"{step_prefix}validated/{index}/{producer_index}",
            error=None
            if validation_error is None
            else f"{type(validation_error).__name__}: {validation_error}",
            cancel=job.session._stop.is_set(),
        )
        if validation_error is not None:
            raise validation_error
        failures = [
            f"rank {rank}: {peer['error']}"
            for rank, peer in zip(requirement.ranks, peers, strict=True)
            if peer["error"] is not None
        ]
        if failures:
            raise RuntimeError("collective validation failed; " + "; ".join(failures))
        if any(peer["cancel"] for peer in peers):
            raise _Cancelled
    if capture:
        with job.session._gpu_scope(), no_compilation():
            captured = capture_benchmark_call(
                replace(call, restore=guard.restore, close=guard.close, validate=None),
                repetitions=repetitions,
            )
            trial.call = captured
            trial.guard = _CallGuard(captured)
    peers = yield from exchange(
        requirement,
        f"{step_prefix}validated/{index}",
        cancel=job.session._stop.is_set(),
    )
    if any(peer["cancel"] for peer in peers):
        raise _Cancelled
    return trial


def _reuse_calibration(job, obligation, choice):
    live = []
    try:
        index, (assignment, config) = next(
            (index, candidate)
            for index, candidate in enumerate(obligation.candidates)
            if candidate[0] == choice
        )
        yield from _prepare_trial(
            job, obligation, index, assignment, config, live, capture=False
        )
        obligation.coverage.update(
            measured_count=0,
            bucket_pruned_count=len(obligation.candidates) - 1,
            bucket_choices=(choice.to_dict(),),
        )
        obligation.cache_pending = True
        return job._selection(obligation, config, "tuned", assignment)
    finally:
        job.session._synchronize()
        for trial in reversed(live):
            trial.close()


def race(job, obligation, *, bucket=None, race_batch=None):
    requirement = obligation.request.collective
    contract = obligation.request.plan.contract
    champion = None
    live = []
    measurements = {}
    normalized_us: dict[int, float] = {}
    batch_winners: list[int] = []
    paired_with: set[tuple[int, int]] = set()
    trial_nbytes: dict[int, int | None] = {}
    max_trial_nbytes = 0
    any_unknown_nbytes = False
    defer_counts: dict[int, int] = {}
    raced_lazy_runtimes: dict[str, object] = {}
    raced_lazy_by_id: dict[int, str] = {}

    def record_lazy_runtime(trial) -> None:
        """Track a lazy collective runtime for post-race storage reclamation.

        Runtimes implementing ``lazy_storage_key()`` (and returning a non-None
        key) must also implement both ``can_release_storage()`` and
        ``release_storage()``; partial implementations fail loudly with
        ``TypeError``.
        """
        runtime = getattr(trial.state, "runtime", None)
        key_fn = getattr(runtime, "lazy_storage_key", None)
        if not callable(key_fn):
            return
        runtime_key = key_fn()
        if runtime_key is None:
            return
        if not isinstance(runtime_key, str) or not runtime_key:
            raise ValueError("lazy_storage_key() must return a non-empty str or None")
        if not (
            callable(getattr(runtime, "can_release_storage", None))
            and callable(getattr(runtime, "release_storage", None))
        ):
            raise TypeError(
                "lazy collective runtime must implement "
                "can_release_storage() and release_storage()"
            )
        rt_id = id(runtime)
        if rt_id not in raced_lazy_by_id:
            if runtime_key in raced_lazy_runtimes:
                runtime_key = f"{runtime_key}@{trial.index}"
            raced_lazy_by_id[rt_id] = runtime_key
            raced_lazy_runtimes[runtime_key] = runtime

    total_candidates = len(obligation.candidates)
    batch_cap = max(
        1,
        min(
            getattr(job.session, "race_batch", _COLLECTIVE_RACE_BATCH)
            if race_batch is None
            else race_batch,
            _COLLECTIVE_RACE_BATCH,
        ),
    )

    def _live_nbytes() -> int:
        fallback = 0 if bucket is None else max(1, bucket.size_bytes * 4)
        total = 0
        for item in live:
            observed = trial_nbytes.get(item.index)
            total += fallback if observed is None else observed
        return total

    def _can_admit_next(batch_new_len: int) -> bool:
        if batch_new_len == 0:
            return True
        if batch_new_len >= batch_cap:
            return False
        # Small unbucketed races (such as fused collectives or composition
        # benchmarks) stay pairwise to preserve two-fixture residency and full
        # paired Student-t precision without extra screening overhead.
        if bucket is None and total_candidates <= _COLLECTIVE_RACE_BATCH:
            return False
        if any_unknown_nbytes and bucket is None:
            return False
        predicted_next = (
            max_trial_nbytes
            if max_trial_nbytes > 0
            else (max(1, bucket.size_bytes * 4) if bucket is not None else None)
        )
        if predicted_next is None:
            return False
        return _live_nbytes() + predicted_next <= _COLLECTIVE_BATCH_PAYLOAD_BUDGET

    job._candidate_sharded = False
    job._candidate_count = total_candidates
    ledger = RaceLedger(
        job=job,
        obligation=obligation,
        kind="collective",
        shard_index=0,
        shard_count=1,
        local_indices=range(total_candidates),
        restored={},
        race_batch=batch_cap,
        elimination_margin=COLLECTIVE_ELIMINATION_MARGIN,
    )

    def sample_exchange(indices, turn, repetition, groups):
        peers = yield from exchange(
            requirement,
            f"samples/{job._batch_index}/{turn}/{repetition}",
            indices=indices,
            samples=groups,
            cancel=job.session._stop.is_set(),
        )
        _same(peers, "indices")
        if any(peer["cancel"] for peer in peers):
            raise _Cancelled
        if any(
            len(peer["samples"]) != len(groups)
            or any(
                len(values) != len(expected)
                for values, expected in zip(peer["samples"], groups, strict=True)
            )
            for peer in peers
        ):
            raise ValueError("collective ranks measured different sample counts")
        if any(
            not math.isfinite(value) or value <= 0
            for peer in peers
            for values in peer["samples"]
            for value in values
        ):
            raise ValueError("collective rank produced an invalid latency")
        result = tuple(
            tuple(
                max(peer["samples"][i][j] for peer in peers) for j in range(len(values))
            )
            for i, values in enumerate(groups)
        )
        if any(
            not math.isfinite(value) or value <= 0 for row in result for value in row
        ):
            raise ValueError("collective race produced an invalid latency")
        return result

    def launch_exchange(indices, turn, repetition, sample):
        peers = yield from exchange(
            requirement,
            f"queued/{job._batch_index}/{turn}/{repetition}/{sample}",
            indices=indices,
        )
        _same(peers, "indices")

    completed = False
    try:
        if (
            job.session.compile_workers > 0
            and not job.session.cache_only
            and not job.session._stop.is_set()
        ):
            compile_started = time.perf_counter()
            try:
                for index, (_, config) in enumerate(obligation.candidates):
                    if job.session._stop.is_set():
                        break
                    ledger.note_precompiled(
                        index,
                        obligation.programs.get(
                            contract.config_payload(config),
                            frozenset(),
                        ),
                    )
                    yield from job._compile(obligation, config, required=False)
            finally:
                ledger.add_phase("compile", time.perf_counter() - compile_started)
        multi_candidate_batches = 0
        cursor = 0
        while cursor < total_candidates:
            job._batch_index += 1
            batch_new = []
            if champion is None:
                index = cursor
                cursor += 1
                assignment, config = obligation.candidates[index]
                compile_before = ledger.phase_seconds.get("compile", 0.0)
                trial_started = time.perf_counter()
                trial = yield from _prepare_trial(
                    job,
                    obligation,
                    index,
                    assignment,
                    config,
                    live,
                    ledger=ledger,
                    trial_nbytes_out=trial_nbytes,
                    bucket_present=bucket is not None,
                )
                record_lazy_runtime(trial)
                observed = trial_nbytes.get(index)
                if observed is None:
                    any_unknown_nbytes = True
                else:
                    max_trial_nbytes = max(max_trial_nbytes, observed)
                compile_delta = (
                    ledger.phase_seconds.get("compile", 0.0) - compile_before
                )
                job._candidates_prepared += 1
                ledger.prepared(
                    trial,
                    seconds=max(
                        0.0, time.perf_counter() - trial_started - compile_delta
                    ),
                    batch=job._batch_index,
                )
                batch_new.append(trial)
            else:
                while cursor < total_candidates and _can_admit_next(len(batch_new)):
                    index = cursor
                    cursor += 1
                    assignment, config = obligation.candidates[index]
                    retry_count = defer_counts.get(index, 0)
                    prefix = f"deferred{retry_count}/" if retry_count else ""
                    remaining_budget = (
                        max(0, _COLLECTIVE_BATCH_PAYLOAD_BUDGET - _live_nbytes())
                        if batch_new
                        else None
                    )
                    compile_before = ledger.phase_seconds.get("compile", 0.0)
                    trial_started = time.perf_counter()
                    trial = yield from _prepare_trial(
                        job,
                        obligation,
                        index,
                        assignment,
                        config,
                        live,
                        ledger=ledger,
                        step_prefix=prefix,
                        trial_nbytes_out=trial_nbytes,
                        defer_if_over_bytes=remaining_budget,
                        bucket_present=bucket is not None,
                    )
                    observed = trial_nbytes.get(index)
                    if observed is None:
                        any_unknown_nbytes = True
                    else:
                        max_trial_nbytes = max(max_trial_nbytes, observed)
                    if trial is None:
                        # Candidate exceeded remaining batch memory budget (or had
                        # unknown footprint on an unbucketed race); defer to next
                        # batch before validation/capture so residency stays bounded.
                        defer_counts[index] = retry_count + 1
                        cursor -= 1
                        break
                    record_lazy_runtime(trial)
                    compile_delta = (
                        ledger.phase_seconds.get("compile", 0.0) - compile_before
                    )
                    job._candidates_prepared += 1
                    ledger.prepared(
                        trial,
                        seconds=max(
                            0.0, time.perf_counter() - trial_started - compile_delta
                        ),
                        batch=job._batch_index,
                    )
                    batch_new.append(trial)
            trials = ([] if champion is None else [champion]) + batch_new
            repetitions = trials[0].call.benchmark_repetitions
            if any(item.call.benchmark_repetitions != repetitions for item in trials):
                raise ValueError(
                    "collective candidates require the same repetition count"
                )
            job._batch_candidates = len(trials)
            job._completed_rounds = 0
            job._total_rounds = 0
            job._active_count = len(trials)
            job._latest_round_us = ()
            measure_started = time.perf_counter()
            if len(trials) == 1:
                # For 3+ candidate races, candidate 0 is re-timed head-to-head in
                # Batch 1, so 3 baseline rounds suffice instead of 15. Keep full
                # effective rounds on <=2 candidate races to preserve pairwise
                # round consistency contracts.
                measurement = yield from job._measure(
                    trials,
                    champion=False,
                    eliminate=False,
                    adaptive_collective_pair=False,
                    rounds=SURVIVOR_ROUNDS if total_candidates > 2 else None,
                    repetitions=repetitions,
                    sample_exchange=sample_exchange,
                    launch_exchange=launch_exchange,
                    sample_observer=ledger.observer(trials),
                )
            elif len(trials) == 2:
                measurement = yield from job._measure(
                    trials,
                    champion=True,
                    eliminate=False,
                    adaptive_collective_pair=True,
                    repetitions=repetitions,
                    sample_exchange=sample_exchange,
                    launch_exchange=launch_exchange,
                    sample_observer=ledger.observer(trials),
                )
                paired_with.add(
                    (
                        min(trials[0].index, trials[1].index),
                        max(trials[0].index, trials[1].index),
                    )
                )
            else:
                multi_candidate_batches += 1
                measurement = yield from job._measure(
                    trials,
                    champion=True,
                    eliminate=True,
                    elimination_margin=COLLECTIVE_ELIMINATION_MARGIN,
                    adaptive_collective_pair=False,
                    repetitions=repetitions,
                    sample_exchange=sample_exchange,
                    launch_exchange=launch_exchange,
                    sample_observer=ledger.observer(trials),
                )
            best = min(
                range(len(trials)),
                key=lambda i: (measurement.latencies_us[i], trials[i].index),
            )
            if champion is None:
                measurements[trials[0].index] = measurement.latencies_us[0]
                normalized_us[trials[0].index] = measurement.latencies_us[0]
            else:
                prev_champion_index = champion.index
                anchor = normalized_us[prev_champion_index]
                batch_scale = anchor / measurement.latencies_us[0]
                for item, latency in zip(trials, measurement.latencies_us, strict=True):
                    measurements[item.index] = latency
                    if item.index != prev_champion_index:
                        normalized_us[item.index] = latency * batch_scale
            ledger.batch(
                job._batch_index,
                trials,
                measurement,
                champion=champion,
                winner=trials[best].index,
                seconds=time.perf_counter() - measure_started,
            )
            if len(trials) > 1 and trials[best].index not in batch_winners:
                batch_winners.append(trials[best].index)
            for position, item in enumerate(trials):
                if position != best:
                    item.close()
                    live.remove(item)
            champion = trials[best]
            champion.latency_us = measurement.latencies_us[best]
            with job._timing.span("trial_reclamation"):
                job._program_cache.clear()
                if job.session.reclaim_programs_enabled:
                    from b12x._lib.program_cache import evict_unretained

                    evict_unretained(())
            job._benchmarked += len(batch_new)
            job._timing.record(
                "collective_batch_end",
                request=obligation.request.name,
                candidates=[item.index for item in trials],
                latencies_us=measurement.latencies_us,
                winner=champion.index,
            )
        if champion is None:
            raise ValueError("collective race has no eligible candidates")
        if multi_candidate_batches > 0 and len(measurements) > 1:
            # Confirm the final winner against dethroned batch winners and any
            # close screened runners-up using full pairwise Student-t timing.
            champ_norm = normalized_us[champion.index]
            contenders: list[int] = []
            dethroned = sorted(
                (
                    idx
                    for idx in batch_winners
                    if idx != champion.index
                    and (min(idx, champion.index), max(idx, champion.index))
                    not in paired_with
                ),
                key=lambda idx: (normalized_us.get(idx, measurements[idx]), idx),
            )
            for idx in dethroned:
                if len(contenders) >= _COLLECTIVE_PLAYOFF_MAX_CANDIDATES - 1:
                    break
                contenders.append(idx)
            close_runners = sorted(
                (
                    idx
                    for idx in measurements
                    if idx != champion.index
                    and idx not in contenders
                    and (min(idx, champion.index), max(idx, champion.index))
                    not in paired_with
                    and normalized_us.get(idx, measurements[idx])
                    <= COLLECTIVE_ELIMINATION_MARGIN * champ_norm
                ),
                key=lambda idx: (normalized_us.get(idx, measurements[idx]), idx),
            )
            for idx in close_runners:
                if len(contenders) >= _COLLECTIVE_PLAYOFF_MAX_CANDIDATES - 1:
                    break
                contenders.append(idx)
            for contender_index in contenders:
                pair_key = (
                    min(champion.index, contender_index),
                    max(champion.index, contender_index),
                )
                if pair_key in paired_with:
                    continue
                job._batch_index += 1
                assignment, config = obligation.candidates[contender_index]
                compile_before = ledger.phase_seconds.get("compile", 0.0)
                trial_started = time.perf_counter()
                contender_trial = yield from _prepare_trial(
                    job,
                    obligation,
                    contender_index,
                    assignment,
                    config,
                    live,
                    ledger=ledger,
                    step_prefix="playoff/",
                )
                record_lazy_runtime(contender_trial)
                compile_delta = (
                    ledger.phase_seconds.get("compile", 0.0) - compile_before
                )
                ledger.prepared(
                    contender_trial,
                    seconds=max(
                        0.0, time.perf_counter() - trial_started - compile_delta
                    ),
                    batch=job._batch_index,
                    playoff=True,
                )
                playoff_trials = [champion, contender_trial]
                repetitions = playoff_trials[0].call.benchmark_repetitions
                if any(
                    item.call.benchmark_repetitions != repetitions
                    for item in playoff_trials
                ):
                    raise ValueError(
                        "collective candidates require the same repetition count"
                    )
                job._batch_candidates = len(playoff_trials)
                job._completed_rounds = 0
                job._total_rounds = 0
                job._active_count = len(playoff_trials)
                job._latest_round_us = ()
                measure_started = time.perf_counter()
                measurement = yield from job._measure(
                    playoff_trials,
                    champion=True,
                    eliminate=False,
                    adaptive_collective_pair=True,
                    repetitions=repetitions,
                    sample_exchange=sample_exchange,
                    launch_exchange=launch_exchange,
                    sample_observer=ledger.observer(playoff_trials, playoff=True),
                )
                paired_with.add(pair_key)
                job._ran_playoff = True
                best = min(
                    range(len(playoff_trials)),
                    key=lambda i: (
                        measurement.latencies_us[i],
                        playoff_trials[i].index,
                    ),
                )
                prev_champion_index = champion.index
                anchor = normalized_us[prev_champion_index]
                batch_scale = anchor / measurement.latencies_us[0]
                for item, latency in zip(
                    playoff_trials, measurement.latencies_us, strict=True
                ):
                    measurements[item.index] = latency
                    if item.index != prev_champion_index:
                        normalized_us[item.index] = latency * batch_scale
                ledger.batch(
                    job._batch_index,
                    playoff_trials,
                    measurement,
                    champion=champion,
                    winner=playoff_trials[best].index,
                    seconds=time.perf_counter() - measure_started,
                    playoff=True,
                )
                for position, item in enumerate(playoff_trials):
                    if position != best:
                        item.close()
                        live.remove(item)
                champion = playoff_trials[best]
                champion.latency_us = measurement.latencies_us[best]
                with job._timing.span("trial_reclamation"):
                    job._program_cache.clear()
                    if job.session.reclaim_programs_enabled:
                        from b12x._lib.program_cache import evict_unretained

                        evict_unretained(())
                job._timing.record(
                    "collective_batch_end",
                    request=obligation.request.name,
                    candidates=[item.index for item in playoff_trials],
                    latencies_us=measurement.latencies_us,
                    winner=champion.index,
                    playoff=True,
                )
        champion_runtime = getattr(champion.state, "runtime", None)
        lazy_release_keys = tuple(
            sorted(
                key
                for key, runtime in raced_lazy_runtimes.items()
                if runtime is not champion_runtime
            )
        )
        peers = yield from exchange(
            requirement,
            "selected",
            assignment=champion.assignment,
            lazy_keys=lazy_release_keys,
            cancel=job.session._stop.is_set(),
        )
        if any(peer.get("cancel") for peer in peers):
            raise _Cancelled
        _same(peers, "assignment")
        agreed_lazy_keys = _same(peers, "lazy_keys")
        champion_index = champion.index
        champion_config = champion.config
        champion_assignment = champion.assignment
        # Release benchmark trials before potentially releasing lazy collective
        # storage so no captured benchmark graph retains pointers into freed slabs.
        job.session._synchronize()
        for trial in reversed(live):
            trial.close()
        live.clear()
        trials = None
        trial = None
        item = None
        champion = None
        if agreed_lazy_keys:
            gc.collect()
            live_plans = (
                *getattr(job.session, "_plans", ()),
                *_types._PLANS.values(),
            )
            local_releasable = tuple(
                bool(runtime.can_release_storage())
                and not any(
                    plan.prepared is not None
                    and not plan.prepared.closed
                    and getattr(plan.prepared.state, "runtime", None) is runtime
                    for plan in live_plans
                )
                for runtime in (raced_lazy_runtimes[k] for k in agreed_lazy_keys)
            )
            peers = yield from exchange(
                requirement,
                "release_lazy",
                keys=agreed_lazy_keys,
                releasable=local_releasable,
            )
            _same(peers, "keys")
            if any(len(peer["releasable"]) != len(agreed_lazy_keys) for peer in peers):
                raise ValueError(
                    "collective ranks reported mismatched lazy storage releasable counts"
                )
            for idx, key in enumerate(agreed_lazy_keys):
                if all(peer["releasable"][idx] for peer in peers):
                    raced_lazy_runtimes[key].release_storage()
        obligation.coverage["measured_count"] = len(measurements)
        if bucket is not None:
            ranked = sorted(
                measurements,
                key=lambda index: (
                    index != champion_index,
                    normalized_us.get(index, measurements[index]),
                    digest(obligation.candidates[index][0]),
                ),
            )
            obligation.coverage["bucket_choices"] = tuple(
                obligation.candidates[index][0].to_dict()
                for index in ranked[: bucket.limit]
            )
        obligation.cache_pending = True
        if obligation.key is not None:
            ledger.commit(
                job.session._race_progress_cache,
                measurements=measurements,
                champion_index=champion_index,
                rejected_count=0,
            )
        result = job._selection(
            obligation, champion_config, "tuned", champion_assignment
        )
        completed = True
        return result
    finally:
        job.session._synchronize()
        for trial in reversed(live):
            trial.close()
        if completed:
            job._maybe_reclaim_device_pressure()
