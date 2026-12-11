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
    COLLECTIVE_MAX_ROUNDS,
    capture_benchmark_call,
    no_compilation,
)
from .tuning import CollectiveBucket
from .types import (
    CollectiveRequirement,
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
    contract = obligation.request.plan.contract
    configuration = obligation.configuration
    assignment = FrozenMapping(record["assignment"])
    configuration.space.validate(assignment)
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


def _build_collective_metadata(job, obligation, selections):
    contract = obligation.request.plan.contract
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
    signature = contract.collective_signature(obligation.request.plan.query)
    local_key = job._choice_key(obligation, selections)
    return (
        bucket,
        bucket_payload,
        grid,
        grid_payload,
        candidates,
        signature,
        local_key,
    )


_TP3_ACTIVE_BLOCK_ANCHORS = (3, 6, 12, 18, 24, 36)
_TWO_STAGE_MIN_CANDIDATES = 24
_DENSE_AXIS_MIN_LENGTH = 10


def coarse_active_blocks(
    blocks: int, *, default_active: int = 0, compact: bool = False
) -> tuple[int, ...]:
    """Return sorted coarse anchor block counts in ``1..blocks``."""
    blocks = int(blocks)
    if blocks <= 0:
        return ()
    anchors = {1, blocks}
    if blocks >= 2:
        anchors.add(2)
        anchors.add(blocks - 1)
    if blocks >= 4:
        anchors.add(4)
    for frac in (blocks // 4, blocks // 2, (3 * blocks) // 4):
        if 1 <= frac <= blocks:
            anchors.add(frac)
    power = 1
    while power <= blocks:
        anchors.add(power)
        power <<= 1
    if not compact:
        for value in _TP3_ACTIVE_BLOCK_ANCHORS:
            if 1 <= value <= blocks:
                anchors.add(value)
    if 1 <= int(default_active) <= blocks:
        anchors.add(int(default_active))
    return tuple(sorted(anchors))


def _stride3_indices(length: int) -> tuple[int, ...]:
    """Select anchor indices so every position in ``0..length-1`` is within distance <= 1."""
    if length <= 2:
        return tuple(range(length))
    if length == 3:
        return (0, 2)
    anchors = list(range(1, length, 3))
    if length - 1 - anchors[-1] > 1:
        anchors.append(length - 1)
    return tuple(anchors)


def _collective_candidate_coords(assignment, config):
    if (
        config is not None
        and hasattr(config, "implementation")
        and hasattr(config, "threads")
    ):
        return (
            (config.implementation, getattr(config, "submode", "")),
            int(config.threads),
            int(getattr(config, "blocks", 0)),
            int(getattr(config, "active_blocks", 0)),
        )
    if isinstance(assignment, FrozenMapping) or hasattr(assignment, "get"):
        if "implementation" in assignment and "threads" in assignment:
            return (
                (assignment["implementation"], assignment.get("submode", "")),
                int(assignment["threads"]),
                int(assignment.get("blocks", 0)),
                int(assignment.get("active_blocks", 0)),
            )
    return None


def _build_collective_grid(candidates):
    groups = {}
    indexed = {}
    for index, (assignment, config) in enumerate(candidates):
        coords = _collective_candidate_coords(assignment, config)
        if coords is None:
            return None, None
        group_key, threads, blocks, active_blocks = coords
        entry = groups.setdefault(group_key, {})
        coord = (threads, blocks, active_blocks)
        if coord in entry:
            return None, None
        entry[coord] = index
        indexed[index] = (group_key, threads, blocks, active_blocks)
    axes = {}
    for group_key, coord_map in groups.items():
        t_vals = tuple(sorted({coord[0] for coord in coord_map}))
        b_vals = tuple(sorted({coord[1] for coord in coord_map}))
        a_vals = tuple(sorted({coord[2] for coord in coord_map}))
        axes[group_key] = (
            coord_map,
            t_vals,
            b_vals,
            a_vals,
            {v: i for i, v in enumerate(t_vals)},
            {v: i for i, v in enumerate(b_vals)},
            {v: i for i, v in enumerate(a_vals)},
        )
    return axes, indexed


def _coarse_axis_positions(
    values: tuple[int, ...], *, compact: bool = False
) -> set[int]:
    length = len(values)
    if length <= _DENSE_AXIS_MIN_LENGTH:
        return set(_stride3_indices(length))
    anchors = set(coarse_active_blocks(values[-1], compact=compact))
    positions = {i for i, v in enumerate(values) if v in anchors}
    if not positions:
        positions = set(_stride3_indices(length))
    else:
        positions.add(0)
        positions.add(length - 1)
    return positions


def select_collective_coarse_indices(
    candidates,
    *,
    default_config=None,
    min_candidates: int = _TWO_STAGE_MIN_CANDIDATES,
) -> tuple[int, ...] | None:
    """Return Stage-1 coarse candidate indices for 2-stage collective tuning, or None for full grid."""
    if len(candidates) <= min_candidates:
        return None
    axes, _ = _build_collective_grid(candidates)
    if axes is None:
        return None
    num_groups = len(axes)
    coarse: set[int] = set()
    for group_key, (coord_map, t_vals, b_vals, a_vals, *_) in axes.items():
        t_pos = set(_stride3_indices(len(t_vals)))
        compact = num_groups * max(1, len(t_pos)) > 4
        b_pos = _coarse_axis_positions(b_vals, compact=compact)
        a_pos = _coarse_axis_positions(a_vals, compact=compact)
        selected_t = {t_vals[i] for i in t_pos}
        selected_b = {b_vals[i] for i in b_pos}
        selected_a = {a_vals[i] for i in a_pos}
        group_hits = 0
        for (threads, blocks, active_blocks), idx in coord_map.items():
            if (
                threads in selected_t
                and blocks in selected_b
                and active_blocks in selected_a
            ):
                coarse.add(idx)
                group_hits += 1
        if group_hits == 0:
            for ti in t_pos:
                for bi in b_pos:
                    for ai in a_pos:
                        target = (t_vals[ti], b_vals[bi], a_vals[ai])
                        nearest = min(
                            coord_map,
                            key=lambda c: (
                                abs(c[0] - target[0]),
                                abs(c[1] - target[1]),
                                abs(c[2] - target[2]),
                                coord_map[c],
                            ),
                        )
                        coarse.add(coord_map[nearest])
    if default_config is not None:
        default_coords = _collective_candidate_coords(None, default_config)
        if default_coords is not None:
            group_key, threads, blocks, active_blocks = default_coords
            group = axes.get(group_key)
            if group is not None:
                default_idx = group[0].get((threads, blocks, active_blocks))
                if default_idx is not None:
                    coarse.add(default_idx)
    if not coarse or len(coarse) >= len(candidates):
        return None
    return tuple(sorted(coarse))


def _axis_neighbor_positions(
    pos: int, values: tuple[int, ...], coarse_positions: set[int]
) -> set[int]:
    length = len(values)
    if length <= _DENSE_AXIS_MIN_LENGTH:
        return {p for p in (pos - 1, pos, pos + 1) if 0 <= p < length}
    neighbors = {p for p in (pos - 1, pos, pos + 1) if 0 <= p < length}
    sorted_anchors = sorted(coarse_positions)
    lower = max((a for a in sorted_anchors if a < pos), default=0)
    upper = min((a for a in sorted_anchors if a > pos), default=length - 1)
    for lo, hi in ((lower, pos), (pos, upper)):
        span = hi - lo
        if span <= 1:
            continue
        if span <= 3:
            neighbors.update(range(lo + 1, hi))
        elif span <= 8:
            neighbors.add((lo + hi) // 2)
        else:
            neighbors.add((lo + hi) // 2)
            neighbors.add(lo + span // 4)
            neighbors.add(lo + (3 * span) // 4)
    return {p for p in neighbors if 0 <= p < length}


def select_collective_refinement_indices(
    candidates,
    measurements: dict[int, float],
    *,
    top_k: int = 2,
    top_impls: int = 2,
) -> tuple[int, ...]:
    """Return Stage-2 local neighbor candidate indices around top coarse winners."""
    if not measurements:
        return ()
    axes, indexed = _build_collective_grid(candidates)
    if axes is None:
        return ()
    ranked = sorted(measurements, key=lambda idx: (measurements[idx], idx))
    seeds: list[int] = list(ranked[:top_k])
    seen_groups = set()
    for idx in ranked:
        group_key = indexed[idx][0]
        if group_key in seen_groups:
            continue
        seen_groups.add(group_key)
        if idx not in seeds:
            seeds.append(idx)
        if len(seen_groups) >= top_impls:
            break
    num_groups = len(axes)
    refinements: set[int] = set()
    refined_groups: set[object] = set()
    for seed_idx in seeds:
        group_key, threads, blocks, active_blocks = indexed[seed_idx]
        coord_map, t_vals, b_vals, a_vals, t_idx_map, b_idx_map, a_idx_map = axes[
            group_key
        ]
        t_pos = set(_stride3_indices(len(t_vals)))
        compact = num_groups * max(1, len(t_pos)) > 4
        b_coarse = _coarse_axis_positions(b_vals, compact=compact)
        a_coarse = _coarse_axis_positions(a_vals, compact=compact)
        ti = t_idx_map[threads]
        bi = b_idx_map[blocks]
        ai = a_idx_map[active_blocks]
        t_nbrs = _axis_neighbor_positions(ti, t_vals, t_pos)
        b_nbrs = _axis_neighbor_positions(bi, b_vals, b_coarse)
        a_nbrs = _axis_neighbor_positions(ai, a_vals, a_coarse)
        if group_key not in refined_groups:
            refined_groups.add(group_key)
            for nt in t_nbrs:
                for nb in b_nbrs:
                    for na in a_nbrs:
                        cand_idx = coord_map.get((t_vals[nt], b_vals[nb], a_vals[na]))
                        if cand_idx is not None and cand_idx not in measurements:
                            refinements.add(cand_idx)
        else:
            for nt in t_nbrs:
                cand_idx = coord_map.get((t_vals[nt], b_vals[bi], a_vals[ai]))
                if cand_idx is not None and cand_idx not in measurements:
                    refinements.add(cand_idx)
            for nb in b_nbrs:
                for na in a_nbrs:
                    cand_idx = coord_map.get((t_vals[ti], b_vals[nb], a_vals[na]))
                    if cand_idx is not None and cand_idx not in measurements:
                        refinements.add(cand_idx)
    return tuple(sorted(refinements))


def select_collective_polish_indices(
    candidates,
    measurements: dict[int, float],
    *,
    stage1_indices,
) -> tuple[int, ...]:
    """Polish immediate +-1/+-2 neighbors when a Stage-2 dense-axis candidate beats Stage 1."""
    if not measurements:
        return ()
    axes, indexed = _build_collective_grid(candidates)
    if axes is None:
        return ()
    best_idx = min(measurements, key=lambda idx: (measurements[idx], idx))
    if best_idx in stage1_indices:
        return ()
    group_key, threads, blocks, active_blocks = indexed[best_idx]
    coord_map, t_vals, b_vals, a_vals, t_idx_map, b_idx_map, a_idx_map = axes[group_key]
    if len(b_vals) <= _DENSE_AXIS_MIN_LENGTH and len(a_vals) <= _DENSE_AXIS_MIN_LENGTH:
        return ()
    ti = t_idx_map[threads]
    bi = b_idx_map[blocks]
    ai = a_idx_map[active_blocks]
    t_nbrs = {p for p in (ti - 1, ti, ti + 1) if 0 <= p < len(t_vals)}
    b_nbrs = (
        {p for p in range(bi - 2, bi + 3) if 0 <= p < len(b_vals)}
        if len(b_vals) > _DENSE_AXIS_MIN_LENGTH
        else {bi}
    )
    a_nbrs = (
        {p for p in range(ai - 2, ai + 3) if 0 <= p < len(a_vals)}
        if len(a_vals) > _DENSE_AXIS_MIN_LENGTH
        else {ai}
    )
    polish: set[int] = set()
    for nb in b_nbrs:
        for na in a_nbrs:
            cand_idx = coord_map.get((t_vals[ti], b_vals[nb], a_vals[na]))
            if cand_idx is not None and cand_idx not in measurements:
                polish.add(cand_idx)
    for nt in t_nbrs:
        for nb in (p for p in (bi - 1, bi, bi + 1) if 0 <= p < len(b_vals)):
            for na in (p for p in (ai - 1, ai, ai + 1) if 0 <= p < len(a_vals)):
                cand_idx = coord_map.get((t_vals[nt], b_vals[nb], a_vals[na]))
                if cand_idx is not None and cand_idx not in measurements:
                    polish.add(cand_idx)
    return tuple(sorted(polish))


def _effective_collective_rounds(job) -> int:
    return min(job.session.rounds, COLLECTIVE_MAX_ROUNDS)


def _use_staged_collective_search(job, obligation) -> bool:
    if not getattr(job.session, "staged_collective_search", False):
        return False
    contract = obligation.request.plan.contract
    configuration = getattr(obligation, "configuration", None)
    space = None if configuration is None else getattr(configuration, "space", None)
    return (
        getattr(contract, "component_id", None) == "comm.pcie"
        and space is not None
        and space.autotune_effort is AutotuneEffort.DEFAULT
    )


def batch_select_cached(job, obligations, selections):
    """Batch catalog+cache agreement for cached ``comm.pcie`` collectives.

    Replaces O(N) individual per-obligation Gloo round-trips with at most two
    compact batched exchanges per rank group. Any obligation that misses or
    disagrees across ranks falls back cleanly to per-obligation ``select()``.
    """
    if not job.session.cache_only and not job.autotune:
        return 0
    groups: dict[tuple[int, ...], list[_Obligation]] = {}
    for obligation in obligations:
        request = obligation.request
        if (
            obligation.ready
            or obligation.selection is not None
            or request.collective is None
            or request.dependencies
            or request.plan.contract.component_id != "comm.pcie"
            or request.plan.contract.collective_signature is None
        ):
            continue
        groups.setdefault(request.collective.ranks, []).append(obligation)
    resolved_total = 0
    effective_rounds = _effective_collective_rounds(job)
    previous_request = job._active_request
    previous_candidate_count = job._candidate_count
    previous_global_candidate_count = job._global_candidate_count
    try:
        for ranks, group in sorted(groups.items()):
            if len(group) < 2:
                continue
            metadata = []
            for obligation in group:
                job._active_request = obligation.request
                job._global_candidate_count = job._candidate_count = len(
                    obligation.candidates
                )
                yield from job._describe_candidates(obligation)
                item_meta = _build_collective_metadata(job, obligation, selections)
                (
                    bucket,
                    bucket_payload,
                    grid,
                    grid_payload,
                    candidates,
                    signature,
                    local_key,
                ) = item_meta
                staged_search = _use_staged_collective_search(job, obligation)
                catalog_digest = digest(
                    {
                        "signature": signature,
                        "candidates": candidates,
                        "cache_only": job.session.cache_only,
                        "rounds": effective_rounds,
                        "samples": job.session.samples,
                        "bucket": bucket_payload,
                        "grid": grid_payload,
                        "staged_search": staged_search,
                    }
                )
                metadata.append(
                    (
                        bucket,
                        bucket_payload,
                        grid,
                        catalog_digest,
                        local_key,
                        staged_search,
                    )
                )

            cache = job.session._selection_cache()
            local_records = (
                cache.records
                if cache._agreed_records is None
                else cache._agreed_records
            )
            batch_keys = tuple(ob.request.collective.key for ob in group)
            batch_req = CollectiveRequirement(
                f"comm.pcie:batch:{digest(batch_keys)[:16]}", ranks
            )
            job._phase = "selecting"
            peers = yield from exchange(
                batch_req,
                "batch_catalog",
                keys=batch_keys,
                items=tuple(
                    (cat_digest, local_key)
                    for _, _, _, cat_digest, local_key, _ in metadata
                ),
                device=job.session.device.uuid,
                cache_only=job.session.cache_only,
                rounds=effective_rounds,
                samples=job.session.samples,
                cancel=job.session._stop.is_set(),
                has_cache=bool(local_records),
            )
            for field in ("keys", "cache_only", "rounds", "samples"):
                _same(peers, field)
            for idx in range(len(group)):
                expected_digest = peers[0]["items"][idx][0]
                if any(peer["items"][idx][0] != expected_digest for peer in peers[1:]):
                    raise ValueError(
                        f"collective tuning ranks disagree on catalog for {batch_keys[idx]}"
                    )
            if any(peer["cancel"] for peer in peers):
                for obligation in group:
                    obligation.selection = job._selection(
                        obligation, obligation.configuration.default, "default"
                    )
                continue
            if not any(peer["has_cache"] for peer in peers):
                continue

            # Compute cache keys and validate local hits in calibration order (full -> refined -> reused).
            tentative = {}
            local_hits = []
            for idx, (
                obligation,
                (bucket, bucket_payload, grid, _, _, staged_search),
            ) in enumerate(zip(group, metadata, strict=True)):
                grid_parents = ()
                grid_choices = None
                if grid is not None:
                    parent_entries = []
                    parents_ready = True
                    for parent in grid.parents:
                        if (
                            parent.selection is not None
                            and parent.selection.source == "default"
                        ):
                            parents_ready = False
                            break
                        if parent.selection is not None and parent.key is not None:
                            parent_key = parent.key
                            parent_choices = tuple(
                                FrozenMapping(choice)
                                for choice in parent.coverage["bucket_choices"]
                            )
                        elif id(parent) in tentative:
                            parent_key = tentative[id(parent)][0]
                            parent_choices = tuple(
                                FrozenMapping(choice)
                                for choice in tentative[id(parent)][2]["bucket_choices"]
                            )
                        else:
                            parents_ready = False
                            break
                        parent_entries.append(
                            (
                                parent_key,
                                tuple(choice.to_dict() for choice in parent_choices),
                            )
                        )
                    if not parents_ready:
                        local_hits.append(None)
                        continue
                    grid_parents = tuple(parent_entries)
                    if grid.role == "refined":
                        grid_choices = {
                            FrozenMapping(choice)
                            for _, choices in grid_parents
                            for choice in choices
                        }
                    elif grid.role == "reused":
                        grid_choices = (FrozenMapping(grid_parents[0][1][0]),)
                cache_identity = {
                    "measurement": "collective_max_stream_gated_graph_v7_aligned_sample_token_scaled",
                    "repetitions": {"reduction_token_target": 100, "default": 1},
                    "rounds": effective_rounds,
                    "samples": job.session.samples,
                    "members": tuple(
                        (peer["device"], peer["items"][idx][1]) for peer in peers
                    ),
                }
                if bucket is not None:
                    cache_identity["collective_bucket"] = (2, bucket_payload)
                    cache_identity["bucket_calibration"] = None
                    cache_identity["collective_grid"] = (1, grid.role, grid_parents)
                if staged_search:
                    cache_identity["staged_collective_search"] = True
                ob_key = digest(cache_identity)
                record = cache.get(ob_key)
                if record is None:
                    local_hits.append(None)
                    continue
                try:
                    if bucket is not None:
                        _validate_bucket_choices(
                            bucket,
                            record["coverage"].get("bucket_choices"),
                            record["assignment"],
                            grid_choices,
                        )
                    contract = obligation.request.plan.contract
                    configuration = obligation.configuration
                    assignment = FrozenMapping(record["assignment"])
                    configuration.space.validate(assignment)
                    config = contract._lower(
                        configuration.query, configuration.device, assignment
                    )
                    if contract.config_payload(config) != record["config"]:
                        raise ValueError(
                            "collective cached assignment differs from its configuration"
                        )
                except Exception:
                    # Let per-obligation select() surface the exact validation error.
                    local_hits.append(None)
                    continue
                tentative[id(obligation)] = (
                    ob_key,
                    record,
                    dict(record["coverage"]),
                    bucket,
                    grid,
                )
                local_hits.append((digest(record), digest(grid_parents)))

            cache_peers = yield from exchange(
                batch_req,
                "batch_cache",
                hits=tuple(local_hits),
            )
            finalized_ids: set[int] = set()
            for idx, obligation in enumerate(group):
                entries = [peer["hits"][idx] for peer in cache_peers]
                if entries[0] is None or any(
                    entry != entries[0] for entry in entries[1:]
                ):
                    continue
                ob_key, record, _, bucket, grid = tentative[id(obligation)]
                if grid is not None and any(
                    id(parent) in tentative and id(parent) not in finalized_ids
                    for parent in grid.parents
                ):
                    continue
                obligation.key = ob_key
                obligation.selection = _load(job, obligation, record)
                if grid is not None:
                    obligation.collective_record = _CollectiveCalibrationRecord(
                        bucket,
                        obligation.request.collective.ranks,
                        obligation.key,
                        FrozenMapping(obligation.coverage),
                        grid.role,
                        _parent_records(grid),
                    )
                finalized_ids.add(id(obligation))
                resolved_total += 1
    finally:
        job._active_request = previous_request
        job._candidate_count = previous_candidate_count
        job._global_candidate_count = previous_global_candidate_count
    return resolved_total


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
    effective_rounds = _effective_collective_rounds(job)
    staged_search = _use_staged_collective_search(job, obligation)
    peers = yield from exchange(
        requirement,
        "catalog",
        candidates=candidates,
        signature=contract.collective_signature(obligation.request.plan.query),
        local_key=job._choice_key(obligation, selections),
        device=job.session.device.uuid,
        cache_only=job.session.cache_only,
        rounds=effective_rounds,
        samples=job.session.samples,
        cancel=job.session._stop.is_set(),
        bucket=bucket_payload,
        grid=grid_payload,
        staged_search=staged_search,
    )
    for field in (
        "signature",
        "candidates",
        "cache_only",
        "rounds",
        "samples",
        "bucket",
        "grid",
        "staged_search",
    ):
        _same(peers, field)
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
        "measurement": "collective_max_stream_gated_graph_v7_aligned_sample_token_scaled",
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
    if staged_search:
        cache_identity["staged_collective_search"] = True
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
                selection = yield from race(job, obligation, bucket=bucket)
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
    job, obligation, index, assignment, config, live, *, ledger=None, capture=True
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
    peers = yield from exchange(
        requirement,
        f"bound/{index}",
        cancel=job.session._stop.is_set(),
        producers=len(call.benchmark_producers) or 1,
        has_producer=call.produce is not None,
        repetitions=call.benchmark_repetitions,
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
            f"validated/{index}/{producer_index}",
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
        requirement, f"validated/{index}", cancel=job.session._stop.is_set()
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


def race(job, obligation, *, bucket=None):
    requirement = obligation.request.collective
    contract = obligation.request.plan.contract
    champion = None
    live = []
    measurements = {}
    raced_lazy_runtimes: dict[str, object] = {}
    raced_lazy_by_id: dict[int, str] = {}

    def record_lazy_runtime(trial) -> None:
        runtime = getattr(trial.state, "runtime", None)
        if runtime is not None and getattr(runtime, "_lazy", False):
            rt_id = id(runtime)
            if rt_id not in raced_lazy_by_id:
                explicit_key = getattr(runtime, "_lazy_key", None)
                runtime_key = (
                    str(explicit_key)
                    if explicit_key is not None
                    else f"cand:{trial.index}"
                )
                if runtime_key in raced_lazy_runtimes:
                    runtime_key = f"{runtime_key}@{trial.index}"
                raced_lazy_by_id[rt_id] = runtime_key
                raced_lazy_runtimes[runtime_key] = runtime

    job._candidate_sharded = False
    job._candidate_count = len(obligation.candidates)
    ledger = RaceLedger(
        job=job,
        obligation=obligation,
        kind="collective",
        shard_index=0,
        shard_count=1,
        local_indices=range(len(obligation.candidates)),
        restored={},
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
    job._capture_race_watermark()
    try:
        coarse_indices = None
        if _use_staged_collective_search(job, obligation):
            coarse_indices = select_collective_coarse_indices(
                obligation.candidates,
                default_config=obligation.configuration.default,
            )

        def _precompile_indices(indices):
            if (
                getattr(job.session, "compile_workers", 0) > 0
                and not getattr(job.session, "cache_only", False)
                and not job.session._stop.is_set()
            ):
                compile_started = time.perf_counter()
                try:
                    for idx in indices:
                        if job.session._stop.is_set():
                            break
                        _, config = obligation.candidates[idx]
                        ledger.note_precompiled(
                            idx,
                            obligation.programs.get(
                                contract.config_payload(config),
                                frozenset(),
                            ),
                        )
                        yield from job._compile(obligation, config, required=False)
                finally:
                    ledger.add_phase("compile", time.perf_counter() - compile_started)

        def _race_indices(indices):
            nonlocal champion
            yield from _precompile_indices(indices)
            for idx in indices:
                assignment, config = obligation.candidates[idx]
                compile_before = getattr(ledger, "phase_seconds", {}).get(
                    "compile", 0.0
                )
                trial_started = time.perf_counter()
                trial = yield from _prepare_trial(
                    job, obligation, idx, assignment, config, live, ledger=ledger
                )
                record_lazy_runtime(trial)
                compile_delta = (
                    getattr(ledger, "phase_seconds", {}).get("compile", 0.0)
                    - compile_before
                )
                repetitions = trial.call.benchmark_repetitions
                job._candidates_prepared += 1
                job._batch_index += 1
                ledger.prepared(
                    trial,
                    seconds=max(
                        0.0, time.perf_counter() - trial_started - compile_delta
                    ),
                    batch=job._batch_index,
                )
                trials = ([] if champion is None else [champion]) + [trial]
                if any(
                    item.call.benchmark_repetitions != repetitions for item in trials
                ):
                    raise ValueError(
                        "collective candidates require the same repetition count"
                    )
                job._batch_candidates = len(trials)
                measure_started = time.perf_counter()
                measurement = yield from job._measure(
                    trials,
                    champion=len(trials) == 2,
                    adaptive_collective_pair=len(trials) == 2,
                    repetitions=repetitions,
                    sample_exchange=sample_exchange,
                    launch_exchange=launch_exchange,
                    sample_observer=ledger.observer(trials),
                )
                best = min(
                    range(len(trials)),
                    key=lambda i: (measurement.latencies_us[i], trials[i].index),
                )
                measurements.update(
                    (item.index, latency)
                    for item, latency in zip(
                        trials, measurement.latencies_us, strict=True
                    )
                )
                ledger.batch(
                    job._batch_index,
                    trials,
                    measurement,
                    champion=champion,
                    winner=trials[best].index,
                    seconds=time.perf_counter() - measure_started,
                )
                for position, item in enumerate(trials):
                    if position != best:
                        item.close()
                        live.remove(item)
                champion = trials[best]
                champion.latency_us = measurement.latencies_us[best]
                with job._timing.span("trial_reclamation"):
                    job._program_cache.clear()
                    if getattr(job.session, "reclaim_programs_enabled", True):
                        from b12x._lib.program_cache import evict_unretained

                        evict_unretained(())
                job._benchmarked += 1
                job._timing.record(
                    "collective_batch_end",
                    request=obligation.request.name,
                    candidates=[item.index for item in trials],
                    latencies_us=measurement.latencies_us,
                    winner=champion.index,
                )

        if coarse_indices is None:
            yield from _race_indices(range(len(obligation.candidates)))
        else:
            yield from _race_indices(coarse_indices)
            refine_indices = select_collective_refinement_indices(
                obligation.candidates, measurements
            )
            if refine_indices:
                yield from _race_indices(refine_indices)
            polish_indices = select_collective_polish_indices(
                obligation.candidates,
                measurements,
                stage1_indices=frozenset(coarse_indices),
            )
            if polish_indices:
                yield from _race_indices(polish_indices)
        if champion is None:
            raise ValueError("collective race has no eligible candidates")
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
        )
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
            local_releasable = tuple(
                bool(getattr(runtime, "_allocated", False))
                and not getattr(runtime, "_retained_states", None)
                and getattr(runtime, "_capture_context_depth", 0) == 0
                and not any(
                    plan.prepared is not None
                    and not plan.prepared.closed
                    and getattr(plan.prepared.state, "runtime", None) is runtime
                    for plan in getattr(job.session, "_plans", ())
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
            for idx, key in enumerate(agreed_lazy_keys):
                if all(peer["releasable"][idx] for peer in peers):
                    raced_lazy_runtimes[key].release_storage()
        obligation.coverage["measured_count"] = len(measurements)
        if bucket is not None:
            ranked = sorted(
                measurements,
                key=lambda index: (
                    index != champion_index,
                    measurements[index],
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
