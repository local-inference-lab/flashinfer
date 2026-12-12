"""One serial preparation lifecycle with cooperative compilation and tuning.

The session fills each plan's prepared slot in place. Plans that are already
prepared are skipped unless a job supplies a different selected configuration.
Plan handles remain stable when their prepared payloads change. Candidate races are
timed in bounded batches; the running best candidate is carried into every
later batch so each candidate is compared head to head with it.
Completed batches checkpoint their measurements and champion before releasing
trials. Restarts resume the same race and tuning shard from that checkpoint.
"""

from __future__ import annotations

import functools
import logging
import gc
import hashlib
import inspect
import math
import os
import pickle
import re
import threading
import time
import uuid
import weakref
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from functools import cached_property, lru_cache
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING

from filelock import Timeout

from b12x._lib.compile_plan import (
    ProgramKey,
    _RESIDENT_PROGRAMS,
    compiled_program_available,
    evict_planning_artifacts,
    load_materialized_programs,
    observe_programs,
    retain_compiled_programs,
    unloaded_retained_programs,
)
from b12x._lib.compile_pool import (
    CompilationPlan,
    CompilePool,
    describe_compilation,
    compile_in_process,
)
from b12x._lib.compiler import discard_prefetched_cute_objects, prefetch_cute_objects
from b12x._lib.program_cache import (
    PreparationProgramCache,
    discard_added_programs,
    evict_unretained,
    program_cache_snapshot,
)
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from ._cache import SelectionCache, _json, cache_identity, digest
from ._efficiency import AutotuneEffort, capture_autotune_effort
from ._discovery import (
    _active_b12x_codegen_env,
    _callable_source_fingerprint,
    _compiler_context,
    _factory_sources,
    discovery_key,
    discovery_record,
    restore_discovery,
)
from ._measurement import (
    COLLECTIVE_MAX_ROUNDS,
    DEFAULT_SAMPLES,
    effective_collective_rounds,
)
from ._ledger import RaceLedger
from ._race_cache import RaceCache, RaceCheckpoint
from ._timing import PreparationTiming
from .device import DetectedDevice, detect_device
from .types import (
    CandidateResourceIneligibleError,
    CollectiveRequirement,
    CollectiveTuningRequirement,
    FixedMemoryRequirements,
    FrozenMapping,
    MemoryRequirements,
    Plan,
    PreparationProgress,
    PreparationRequest,
    PreparationResult,
    PreparedCall,
    Selection,
    TuningCacheRequirement,
    TuningRequirement,
    _CompositePlan,
    _Prepared,
    _close_all,
    _plan_scope,
    _prime,
    _set_lazy_preparer,
    call_scope,
)

if TYPE_CHECKING:
    from ._collective import _CollectiveCalibration, _CollectiveCalibrationRecord


logger = logging.getLogger("b12x.preparation")


class _CandidateLaunchRejected(Exception):
    """A trial could not launch, but its resources were safely released."""


def _cooperative_launch_rejected(error):
    from cutlass.base_dsl.common import DSLCudaRuntimeError

    return isinstance(error, DSLCudaRuntimeError) and error.error_code == 720


@dataclass
class _Obligation:
    request: PreparationRequest
    configuration: object
    requests: tuple = ()
    candidates: list = field(default_factory=list)
    coverage: dict = field(default_factory=dict)
    selection: Selection | None = None
    key: str | None = None
    race_key: str | None = None
    candidate_program_identity: str | None = None
    programs: dict = field(default_factory=dict)
    compiled: dict = field(default_factory=dict)
    jobs: dict = field(default_factory=dict)
    compile_assignments: dict = field(default_factory=dict)
    cache_pending: bool = False
    collective_calibration: _CollectiveCalibration | None = None
    collective_record: _CollectiveCalibrationRecord | None = None
    ready: bool = False
    planned_candidates: int = 0
    discovery: _Discovery | None = None
    compiles_submitted: bool = False
    payloads: dict = field(default_factory=dict)
    warm_shortcut: bool = False
    scratch_envelope: tuple | None = None
    compile_jobs_identity: str | None = None

    @cached_property
    def memory_requests(self):
        return _memory_requests(self.requests or (self.request,))


@dataclass
class _Discovery:
    """Program discovery for one obligation, advanced in non-blocking steps."""

    candidates: tuple
    key: str | None
    cache: object | None
    cache_checked: bool = False
    lock: object | None = None
    batches: list = field(default_factory=list)
    submitted: bool = False
    done: bool = False


@dataclass(frozen=True)
class _TuningBatch:
    contributions: tuple[TuningRequirement, ...]


class _CallGuard:
    """Run a prepared call's restore and close callbacks at most once each."""

    def __init__(self, call):
        if not isinstance(call, PreparedCall):
            raise TypeError("call factory must return PreparedCall")
        self.call = call
        self._restored = self._closed = False

    def restore(self):
        if not self._restored:
            self._restored = True
            if self.call.restore is not None:
                with call_scope():
                    self.call.restore()

    def close(self):
        if not self._closed:
            self._closed = True
            if self.call.close is not None:
                self.call.close()

    def finish(self):
        try:
            _close_all((self.restore, self.close))
        finally:
            self.call = None


@dataclass
class _Trial:
    index: int
    assignment: object
    config: object
    call: PreparedCall
    guard: _CallGuard
    retained: object
    state: object
    latency_us: float | None = None

    def close(self):
        try:
            self.guard.finish()
        finally:
            self.call = self.state = self.retained = None


# Local metadata and GPU steps share one time slice. Collective readiness and
# pending compilation always return control before more work is admitted.
_ADVANCE_SECONDS = 0.1


# Cross-rank priming assumes co-scheduled ranks: a collective authorization is
# consumed in the round after the exchange, and the local work before the launch
# (autotune rounds) is unbounded, so the barrier converts the shared
# authorization into a launch lockstep. Generous by default: it only ever waits
# during preparation, and must cover the slowest rank's pre-launch round.
def _barrier_timeout_seconds():
    """Return the finite positive collective-barrier deadline from the environment."""
    try:
        timeout = float(os.environ.get("B12X_COLLECTIVE_BARRIER_TIMEOUT", "120"))
    except ValueError as error:
        raise ValueError(
            "B12X_COLLECTIVE_BARRIER_TIMEOUT must be a finite positive number of seconds"
        ) from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            "B12X_COLLECTIVE_BARRIER_TIMEOUT must be a finite positive number of seconds"
        )
    return timeout


class CollectiveBarrierTimeout(RuntimeError):
    """A collective barrier callback exceeded its deadline."""

    def __init__(
        self,
        key: str,
        ranks: tuple[int, ...],
        arrived: tuple[int, ...] | None = None,
        *,
        timeout: float = 120.0,
    ):
        """Record verified arrivals when the barrier backend supplies them."""
        if arrived is None:
            message = (
                f"collective barrier callback timed out for {key!r} after {timeout:g}s"
            )
        else:
            waiting = tuple(sorted(set(ranks) - set(arrived)))
            message = (
                f"collective barrier timed out for {key!r} after "
                f"{timeout:g}s: ranks {waiting} never entered "
                f"(arrived: {tuple(sorted(arrived))})"
            )
        super().__init__(message)
        self.key = key
        self.ranks = ranks
        self.arrived = None if arrived is None else tuple(sorted(arrived))
        self.timeout = timeout


def _declaration_key(plan):
    """Return the immutable declaration identity used to coalesce requests."""
    if isinstance(plan, _CompositePlan):
        return (
            plan.component_id,
            plan.composite_semantic_version,
            plan.capacity_metadata,
            tuple(
                (count, _declaration_key(child))
                for count, child in plan.variants.items()
            ),
        )
    contract = plan.contract
    return (
        contract.component_id,
        contract.query_schema_version,
        contract.config_schema_version,
        contract.semantic_version,
        contract.candidate_contract_version,
        contract.source_fingerprint,
        FrozenMapping(contract.encode_query(plan.query)),
        plan.invocation,
        None if plan.override is None else contract.config_payload(plan.override),
        plan._device,
    )


def _selection_key_identity(
    plan,
    encoded_query,
    candidate_program_identity,
    *,
    rounds: int,
    samples: int,
    pin=None,
    dependencies=(),
) -> dict[str, object]:
    """Build the core policy-free selection-key identity dictionary."""
    contract = plan.contract
    return {
        "component": contract.component_id,
        "query_schema": contract.query_schema_version,
        "config_schema": contract.config_schema_version,
        "semantic_version": contract.semantic_version,
        "candidate_contract_version": contract.candidate_contract_version,
        "candidate_contract_fingerprint": contract.source_fingerprint,
        "query": encoded_query.to_dict(),
        "invocation": plan.invocation.to_dict(),
        "pin": pin,
        "dependencies": list(dependencies),
        "candidate_programs": candidate_program_identity,
        "measurement": {
            "rounds": rounds,
            "samples": samples,
        },
    }


def _apply_scratch_preference_identity(identity: dict[str, object], preference) -> str:
    """Digest a selection-key identity with an optional scratch preference policy."""
    if preference is None:
        return digest(identity)
    identity["scratch_preference"] = dict(preference.identity)
    identity["scratch_preference_version"] = 2
    return digest(identity)


def _topological(requests):
    by_name = {}
    for request in requests:
        if not isinstance(request, PreparationRequest):
            raise TypeError("preparation batches contain PreparationRequest values")
        if request.name in by_name:
            raise ValueError(f"duplicate preparation name {request.name!r}")
        by_name[request.name] = request
    missing = {
        name for request in requests for name in request.dependencies
    } - by_name.keys()
    if missing:
        raise ValueError(f"unknown preparation dependencies: {sorted(missing)}")
    ordered, visiting, visited = [], set(), set()

    def visit(name):
        if name in visiting:
            raise ValueError("preparation dependencies contain a cycle")
        if name in visited:
            return
        visiting.add(name)
        for dependency in by_name[name].dependencies:
            visit(dependency)
        visiting.remove(name)
        visited.add(name)
        ordered.append(by_name[name])

    for name in by_name:
        visit(name)
    return ordered


def _child_requests(request):
    plan = request.plan
    return {
        count: child.request(
            name=f"{request.name}/m{count}",
            prepare_call=request.prepare_call[count],
            benchmark_call=None
            if request.benchmark_call is None
            else request.benchmark_call[count],
            dependencies=request.dependencies,
            collective=request.collective,
            retain_benchmark_call=request.retain_benchmark_call,
        )
        for count, child in plan.variants.items()
    }


def _expand_requests(requests):
    requests = list(_topological(requests))
    expanded, composites = [], {}
    for request in requests:
        if request.plan.shared and (
            request.dependencies or request.collective is not None
        ):
            raise ValueError(
                f"shared plan {request.name!r} cannot declare dependencies or collectives"
            )
        if isinstance(request.plan, _CompositePlan):
            children = _child_requests(request)
            composites[request.name] = (request, children)
            expanded.extend(children.values())
        else:
            expanded.append(request)

    from dataclasses import replace

    normalized = []
    for request in expanded:
        dependencies = []
        for name in request.dependencies:
            if name in composites:
                dependencies.extend(
                    child.name for child in composites[name][1].values()
                )
            else:
                dependencies.append(name)
        normalized.append(
            replace(request, dependencies=tuple(dict.fromkeys(dependencies)))
        )
    return _topological(normalized), composites


def _coalesce_requests(requests):
    """Group declaration-equivalent work while preserving its runtime bindings."""
    groups, keys, ranks_by_plan = {}, {}, {}
    for request in requests:
        ranks = None if request.collective is None else request.collective.ranks
        if request.plan in ranks_by_plan and ranks_by_plan[request.plan] != ranks:
            raise ValueError(
                "requests for the same Plan must agree on collective ranks"
            )
        ranks_by_plan[request.plan] = ranks
        prepared = request.plan.prepared
        if prepared is not None and prepared.collective_tuning is not None:
            if ranks != prepared.collective_tuning.ranks:
                raise ValueError(
                    f"retained collective {request.name} cannot use ranks {ranks}; "
                    f"prepared ranks are {prepared.collective_tuning.ranks}"
                )
        key = (
            _declaration_key(request.plan),
            tuple(dict.fromkeys(keys[name] for name in request.dependencies)),
            ranks,
        )
        keys[request.name] = key
        groups.setdefault(key, []).append(request)
    return tuple(tuple(group) for group in groups.values())


def _memory_requests(requests):
    """Keep one representative for each fixed memory binding or dynamic plan."""
    distinct = {}
    for request in requests:
        plan = request.plan
        memory = plan._memory_requirements
        key = (memory, plan.shared) if type(memory) is FixedMemoryRequirements else plan
        distinct.setdefault(key, request)
    return tuple(distinct.values())


def _plans_of(request):
    """Return a request plan and every child plan of a composite request."""
    plan = request.plan
    if isinstance(plan, _CompositePlan):
        return (plan, *plan.variants.values())
    return (plan,)


declaration_key = _declaration_key
expand_requests = _expand_requests
coalesce_requests = _coalesce_requests
iter_plans = _plans_of


_SPARK_DEFAULT_COMPILE_WORKERS = 4
_DISCRETE_BASE_COMPILE_WORKERS = 8
_DISCRETE_MAX_COMPILE_WORKERS = 16
_HOST_OS_HEADROOM_BYTES = 8 << 30
_COMPILE_WORKER_RAM_BYTES = 2 << 30


def _canonical_job_arg(value):
    kind = type(value)
    if kind is dict:
        items = tuple((k, _canonical_job_arg(v)) for k, v in value.items())
        try:
            return ("__dict__", tuple(sorted(items)))
        except TypeError:
            return ("__dict__", tuple(sorted(items, key=lambda item: repr(item[0]))))
    if kind is tuple:
        return tuple(_canonical_job_arg(item) for item in value)
    if kind is list:
        return ("__list__", tuple(_canonical_job_arg(item) for item in value))
    return value


def _winner_jobs_digest(jobs) -> str | None:
    try:
        checksum = hashlib.sha256(b"winner_jobs_v1\0")
        for job in jobs:
            canonical = (
                job.factory,
                _canonical_job_arg(job.args),
                tuple((k, _canonical_job_arg(v)) for k, v in job.kwargs),
            )
            checksum.update(pickle.dumps(canonical, protocol=5))
            checksum.update(b"\0")
        return checksum.hexdigest()
    except Exception:
        return None


class _UnkeyableMemoryBinding(Exception):
    pass


def _encode_memory_value(
    value, *, plan, seen: set[int], allow_containers: bool = False
):
    if value is plan:
        return ("__plan__",)
    if value is plan.query:
        return ("__plan_query__",)
    if value is plan.contract:
        return ("__plan_contract__",)
    if value is plan.invocation:
        return ("__plan_invocation__",)
    if value is None or type(value) in (bool, int, str):
        return (type(value).__name__, value)
    if type(value) is float:
        if not math.isfinite(value):
            raise _UnkeyableMemoryBinding
        return ("float", value)
    if type(value) is bytes:
        return ("bytes", hashlib.sha256(value).hexdigest())
    if isinstance(value, Enum):
        return (
            "enum",
            type(value).__module__,
            type(value).__qualname__,
            _encode_memory_value(
                value.value, plan=plan, seen=seen, allow_containers=allow_containers
            ),
        )
    if isinstance(value, Path):
        return ("Path", str(value))
    if isinstance(value, FrozenMapping):
        return (
            "FrozenMapping",
            [
                [
                    k,
                    _encode_memory_value(
                        v, plan=plan, seen=seen, allow_containers=allow_containers
                    ),
                ]
                for k, v in sorted(value.items())
            ],
        )
    if allow_containers and isinstance(value, (dict, MappingProxyType)):
        oid = id(value)
        if oid in seen:
            raise _UnkeyableMemoryBinding
        seen.add(oid)
        try:
            items = [
                [
                    _encode_memory_value(
                        k, plan=plan, seen=seen, allow_containers=allow_containers
                    ),
                    _encode_memory_value(
                        v, plan=plan, seen=seen, allow_containers=allow_containers
                    ),
                ]
                for k, v in value.items()
            ]
            return ("mapping", sorted(items, key=digest))
        finally:
            seen.remove(oid)
    if allow_containers and type(value) is list:
        oid = id(value)
        if oid in seen:
            raise _UnkeyableMemoryBinding
        seen.add(oid)
        try:
            return (
                "list",
                [
                    _encode_memory_value(
                        item, plan=plan, seen=seen, allow_containers=allow_containers
                    )
                    for item in value
                ],
            )
        finally:
            seen.remove(oid)
    if allow_containers and type(value) is set:
        oid = id(value)
        if oid in seen:
            raise _UnkeyableMemoryBinding
        seen.add(oid)
        try:
            encoded = [
                _encode_memory_value(
                    item, plan=plan, seen=seen, allow_containers=allow_containers
                )
                for item in value
            ]
            return ("set", sorted(encoded, key=digest))
        finally:
            seen.remove(oid)
    if type(value) is tuple:
        return (
            "tuple",
            [
                _encode_memory_value(
                    item, plan=plan, seen=seen, allow_containers=allow_containers
                )
                for item in value
            ],
        )
    if type(value) is frozenset:
        encoded = [
            _encode_memory_value(
                item, plan=plan, seen=seen, allow_containers=allow_containers
            )
            for item in value
        ]
        return ("frozenset", sorted(encoded, key=digest))
    value_type = type(value)
    if value_type.__module__ == "torch" and value_type.__name__ in ("device", "dtype"):
        return (value_type.__name__, str(value))
    if isinstance(value, (type, ModuleType)):
        return (
            "symbol",
            value.__module__ if isinstance(value, type) else value.__name__,
            getattr(value, "__qualname__", getattr(value, "__name__", "")),
        )
    if (
        is_dataclass(value)
        and not isinstance(value, type)
        and getattr(value, "__dataclass_params__", None) is not None
        and value.__dataclass_params__.frozen
    ):
        oid = id(value)
        if oid in seen:
            raise _UnkeyableMemoryBinding
        seen.add(oid)
        try:
            return (
                "dataclass",
                value_type.__module__,
                value_type.__qualname__,
                [
                    [
                        item.name,
                        _encode_memory_value(
                            getattr(value, item.name),
                            plan=plan,
                            seen=seen,
                            allow_containers=allow_containers,
                        ),
                    ]
                    for item in fields(value)
                ],
            )
        finally:
            seen.remove(oid)
    if (
        isinstance(value, functools.partial)
        or inspect.isfunction(value)
        or inspect.ismethod(value)
    ):
        return _encode_memory_callable(
            value, plan=plan, seen=seen, allow_containers=allow_containers
        )
    raise _UnkeyableMemoryBinding


def _encode_memory_callable(
    func, *, plan, seen: set[int], allow_containers: bool = False
):
    oid = id(func)
    if oid in seen:
        raise _UnkeyableMemoryBinding
    seen.add(oid)
    try:
        source_fp = _callable_source_fingerprint(func)
        if source_fp is None:
            raise _UnkeyableMemoryBinding
        if isinstance(func, functools.partial):
            return (
                "partial",
                source_fp,
                _encode_memory_callable(
                    func.func, plan=plan, seen=seen, allow_containers=allow_containers
                ),
                [
                    _encode_memory_value(
                        a, plan=plan, seen=seen, allow_containers=allow_containers
                    )
                    for a in func.args
                ],
                [
                    [
                        k,
                        _encode_memory_value(
                            v, plan=plan, seen=seen, allow_containers=allow_containers
                        ),
                    ]
                    for k, v in sorted((func.keywords or {}).items())
                ],
            )
        if inspect.ismethod(func):
            return (
                "method",
                source_fp,
                _encode_memory_value(
                    func.__self__,
                    plan=plan,
                    seen=seen,
                    allow_containers=allow_containers,
                ),
                _encode_memory_callable(
                    func.__func__,
                    plan=plan,
                    seen=seen,
                    allow_containers=allow_containers,
                ),
            )
        if not inspect.isfunction(func):
            raise _UnkeyableMemoryBinding
        defaults = [
            _encode_memory_value(
                item, plan=plan, seen=seen, allow_containers=allow_containers
            )
            for item in (func.__defaults__ or ())
        ]
        kwdefaults = [
            [
                k,
                _encode_memory_value(
                    v, plan=plan, seen=seen, allow_containers=allow_containers
                ),
            ]
            for k, v in sorted((func.__kwdefaults__ or {}).items())
        ]
        closure_items = []
        freevars = func.__code__.co_freevars
        for var_name, cell in zip(freevars, func.__closure__ or (), strict=True):
            try:
                cell_val = cell.cell_contents
            except ValueError as error:
                raise _UnkeyableMemoryBinding from error
            closure_items.append(
                [
                    var_name,
                    _encode_memory_value(
                        cell_val,
                        plan=plan,
                        seen=seen,
                        allow_containers=allow_containers,
                    ),
                ]
            )
        return ("function", source_fp, defaults, kwdefaults, closure_items)
    finally:
        seen.remove(oid)


def _compile_jobs_identity(plan) -> str | None:
    """Return a deterministic source+closure digest for ``plan._compile_jobs``, or None."""
    try:
        encoded = _encode_memory_callable(
            plan._compile_jobs, plan=plan, seen=set(), allow_containers=True
        )
    except _UnkeyableMemoryBinding:
        return None
    return digest(encoded)


def _memory_bindings_identity(requests) -> str | None:
    """Return a deterministic digest of every binding's memory callback, or None."""
    entries = []
    for request in requests:
        plan = request.plan
        memory = plan._memory_requirements
        if type(memory) is FixedMemoryRequirements:
            req = memory.requirements
            scratch_enc = [
                [spec.name, list(spec.shape), str(spec.dtype), str(spec.device)]
                for spec in req.scratch
            ]
            persistent_enc = []
            for entry in req.persistent:
                if entry.key is plan:
                    key_enc = ("__plan__",)
                elif isinstance(entry.key, (str, int, bool)) or (
                    isinstance(entry.key, tuple)
                    and all(isinstance(part, (str, int, bool)) for part in entry.key)
                ):
                    key_enc = entry.key
                else:
                    return None
                persistent_enc.append(
                    [key_enc, int(entry.required_nbytes), int(entry.resident_nbytes)]
                )
            entries.append(["fixed", bool(plan.shared), scratch_enc, persistent_enc])
        else:
            try:
                encoded = _encode_memory_callable(memory, plan=plan, seen=set())
            except _UnkeyableMemoryBinding:
                return None
            entries.append(["callable", bool(plan.shared), encoded])
    return digest({"schema": 1, "bindings": entries})


_LOW_VRAM_RECLAIM_MAX_BYTES = 2 << 30
_LOW_VRAM_RECLAIM_FLOOR_MAX_BYTES = 384 << 20
_LOW_VRAM_RECLAIM_MIN_BYTES = 256 << 20
_LOW_VRAM_RECLAIM_DROP_BYTES = 256 << 20


_MOUNTINFO_OCTAL_ESCAPE = re.compile(r"\\([0-7]{3})")


def _unescape_mountinfo(field: str) -> str:
    return _MOUNTINFO_OCTAL_ESCAPE.sub(lambda match: chr(int(match.group(1), 8)), field)


def _read_lf_lines(path: Path) -> list[str]:
    return [
        raw.decode("utf-8", errors="surrogateescape")
        for raw in path.read_bytes().split(b"\n")
    ]


def _iter_cgroup_v2_dirs(
    cgroups: Path = Path("/proc/self/cgroup"),
    mounts: Path = Path("/proc/self/mountinfo"),
    *,
    private_ns_mount: Path = Path("/sys/fs/cgroup"),
):
    try:
        cgroup_lines = _read_lf_lines(cgroups)
        mount_lines = _read_lf_lines(mounts)
    except OSError:
        return
    group = next(
        (line.split(":", 2)[2] for line in cgroup_lines if line.startswith("0::")),
        None,
    )
    if group is None:
        return
    group_path = Path("/" + group.lstrip("/"))
    cgroup2_mounts: list[tuple[Path, Path]] = []
    for line in mount_lines:
        parts = line.split(" - ", 1)
        if len(parts) != 2:
            continue
        left, right = parts
        fs_type = right.split(" ", 1)[0]
        if fs_type != "cgroup2":
            continue
        fields = left.split(" ")
        if len(fields) < 5:
            continue
        subtree_root = Path("/" + _unescape_mountinfo(fields[3]).lstrip("/"))
        mount_point = Path(_unescape_mountinfo(fields[4]))
        cgroup2_mounts.append((subtree_root, mount_point))

    def _walk(start: Path, stop: Path):
        if not start.is_dir():
            return
        current = start
        while True:
            yield current
            if current == stop or current.parent == current:
                break
            current = current.parent

    # Private cgroup namespace: /proc/self/cgroup is namespace-relative while the
    # canonical container mount (/sys/fs/cgroup) reports a non-root host subtree_root.
    # Check it first and return immediately so an extra host-root mount with a
    # colliding child directory cannot misattribute unrelated host limits.
    ns_rel = group_path.relative_to("/")
    for subtree_root, mount_point in cgroup2_mounts:
        if subtree_root != Path("/") and mount_point == private_ns_mount:
            start = mount_point / ns_rel
            if start.is_dir():
                yield from _walk(start, mount_point)
                return

    for subtree_root, mount_point in cgroup2_mounts:
        try:
            rel = group_path.relative_to(subtree_root)
        except ValueError:
            continue
        start = mount_point / rel
        if not start.is_dir():
            continue
        yield from _walk(start, mount_point)


def _cgroup_v2_cpu_quota(
    cgroups: Path = Path("/proc/self/cgroup"),
    mounts: Path = Path("/proc/self/mountinfo"),
    *,
    private_ns_mount: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    limits: list[int] = []
    for current in _iter_cgroup_v2_dirs(
        cgroups, mounts, private_ns_mount=private_ns_mount
    ):
        try:
            fields = (current / "cpu.max").read_text().split()
            if len(fields) >= 2 and fields[0] != "max":
                quota = int(fields[0])
                period = int(fields[1])
                if quota > 0 and period > 0:
                    limits.append(max(1, (quota + period - 1) // period))
        except (OSError, ValueError):
            pass
    return min(limits) if limits else None


def _parse_cpuset_list(text: str) -> int | None:
    text = text.strip()
    if not text:
        return None
    total = 0
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            parts = token.split("-", 1)
            start, end = int(parts[0]), int(parts[1])
            if end < start or start < 0:
                return None
            total += end - start + 1
        else:
            if int(token) < 0:
                return None
            total += 1
    return total if total > 0 else None


def _cgroup_v2_cpuset_count(
    cgroups: Path = Path("/proc/self/cgroup"),
    mounts: Path = Path("/proc/self/mountinfo"),
    *,
    private_ns_mount: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    counts: list[int] = []
    for current in _iter_cgroup_v2_dirs(
        cgroups, mounts, private_ns_mount=private_ns_mount
    ):
        try:
            parsed = _parse_cpuset_list((current / "cpuset.cpus.effective").read_text())
            if parsed is not None:
                counts.append(parsed)
        except (OSError, ValueError):
            pass
    return min(counts) if counts else None


def _affinity_cpu_count() -> int | None:
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = len(os.sched_getaffinity(0))
            if affinity > 0:
                return affinity
        except OSError:
            pass
    return None


def _effective_cpu_count() -> int:
    count = _affinity_cpu_count()
    if count is None:
        count = max(1, os.cpu_count() or 1)
    quota = _cgroup_v2_cpu_quota()
    if quota is not None:
        return max(1, min(count, quota))
    return count


def _cgroup_v2_inactive_file_bytes(directory: Path) -> int:
    try:
        lines = _read_lf_lines(directory / "memory.stat")
    except OSError:
        return 0
    for line in lines:
        if line.startswith("inactive_file "):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return max(0, int(parts[1]))
                except ValueError:
                    return 0
    return 0


def _cgroup_v2_available_bytes(
    cgroups: Path = Path("/proc/self/cgroup"),
    mounts: Path = Path("/proc/self/mountinfo"),
    *,
    private_ns_mount: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    remaining: list[int] = []
    for current in _iter_cgroup_v2_dirs(
        cgroups, mounts, private_ns_mount=private_ns_mount
    ):
        try:
            raw_max = (current / "memory.max").read_text().strip()
            if raw_max != "max":
                limit = int(raw_max)
                raw_cur = (current / "memory.current").read_text().strip()
                used = max(0, int(raw_cur) - _cgroup_v2_inactive_file_bytes(current))
                remaining.append(max(0, limit - used))
        except (OSError, ValueError):
            pass
    return min(remaining) if remaining else None


def _available_host_memory_bytes(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    avail = None
    try:
        for line in _read_lf_lines(meminfo):
            if line.startswith("MemAvailable:"):
                fields = line.split()
                if len(fields) >= 2:
                    avail = int(fields[1]) * 1024
                break
    except (OSError, ValueError):
        avail = None
    cgroup_avail = _cgroup_v2_available_bytes()
    if avail is None:
        return cgroup_avail
    if cgroup_avail is None:
        return avail
    return min(avail, cgroup_avail)


def _is_integrated_device(device: DetectedDevice) -> bool:
    if device.ordinal is None:
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        return bool(torch.cuda.get_device_properties(device.ordinal).is_integrated)
    except Exception:
        return False


def _local_co_tenants() -> int:
    raw = os.environ.get("LOCAL_WORLD_SIZE")
    if raw is None:
        return 1
    try:
        value = int(raw)
    except ValueError:
        return 1
    return max(1, value)


def _per_rank_cpu_count(co_tenants: int) -> int:
    effective = _effective_cpu_count()
    if co_tenants <= 1:
        return effective
    affinity = _affinity_cpu_count()
    host_cpus = os.cpu_count() or 0
    cpuset_cpus = _cgroup_v2_cpuset_count()
    if host_cpus > 0 and cpuset_cpus is not None:
        pool_cpus = min(host_cpus, cpuset_cpus)
    else:
        pool_cpus = cpuset_cpus if cpuset_cpus is not None else host_cpus
    if (
        affinity is not None
        and pool_cpus > 0
        and 0 < affinity * co_tenants <= pool_cpus
    ):
        # Affinity is partitioned within the visible host/cpuset pool; keep per-rank
        # affinity, but still divide any shared cgroup cpu.max quota across co-tenants.
        per_rank = min(effective, affinity)
    else:
        per_rank = max(1, effective // co_tenants)
    quota = _cgroup_v2_cpu_quota()
    if quota is not None:
        per_rank = min(per_rank, max(1, quota // co_tenants))
    return max(1, per_rank)


def _default_compile_workers(device):
    override = os.environ.get("B12X_COMPILE_WORKERS")
    if override is not None:
        return int(override)
    identity = device.identity
    if identity is None:
        return _DISCRETE_BASE_COMPILE_WORKERS
    spark = identity.vendor == "nvidia" and identity.product_name in {
        "gb10",
        "nvidia gb10",
    }
    if spark or _is_integrated_device(device):
        return _SPARK_DEFAULT_COMPILE_WORKERS
    co_tenants = _local_co_tenants()
    cpus = _per_rank_cpu_count(co_tenants)
    if cpus >= _DISCRETE_BASE_COMPILE_WORKERS:
        cpu_cap = min(
            _DISCRETE_MAX_COMPILE_WORKERS,
            max(_DISCRETE_BASE_COMPILE_WORKERS, cpus // 4),
        )
    else:
        cpu_cap = cpus
    available_ram = _available_host_memory_bytes()
    if available_ram is not None:
        ram_cap = max(
            1,
            (available_ram - _HOST_OS_HEADROOM_BYTES)
            // (co_tenants * _COMPILE_WORKER_RAM_BYTES),
        )
        return max(1, min(cpu_cap, ram_cap))
    return max(1, cpu_cap)


class PreparationSession:
    def __init__(
        self,
        *,
        device=None,
        autotune=True,
        cache_dir=None,
        namespace=None,
        compile_workers=None,
        rounds=COLLECTIVE_MAX_ROUNDS,
        samples=DEFAULT_SAMPLES,
        cache_only=False,
        race_batch=32,
        race_budget=None,
        cache_policy="cold",
        collective_barrier=None,
        prime=True,
        reclaim_programs=True,
        reclaim_threshold_bytes: int | None = None,
        warm_fast_path: bool = False,
        shard_playoff: bool = False,
        staged_collective_search: bool = False,
    ):
        """Initialize planning resources and an optional collective entry barrier.

        ``reclaim_programs=False`` disables global program-cache reclamation
        across job completion, autotuning races, pressure/OOM recovery, and
        ``release()``/``close()`` (failed jobs still roll back newly added
        programs via snapshot discard): a first-use (lazy) preparation can run
        after CUDA graph capture, and evicting then unloads executables that
        captured graphs still launch.

        ``collective_barrier(key, ranks)`` runs in a daemon thread and must be
        safe to call there. A timeout does not cancel that callback; another
        preparation job cannot begin until the callback exits.

        ``race_batch`` bounds the candidates timed together; ``race_budget`` is
        accepted for compatibility and no longer limits a batch.

        ``prime=False`` materializes and binds selected plans without running
        their prepare calls. The caller must warm every execution path before
        capture or freeze. Candidate and retained benchmark calls still prime.
        Prepare-call factories, synchronization, program checks, resource
        retention, and restore/close hooks run regardless of this setting.

        ``reclaim_threshold_bytes`` overrides the adaptive low-VRAM threshold
        used to trigger mid-race program/device-memory reclamation (``None``
        selects the adaptive floor; ``0`` disables mid-race low-VRAM pressure
        reclamation because ``free_bytes < 0`` is never satisfied).

        ``warm_fast_path=True`` opts into reusing verified ``warm_declarations_v1``
        entries so warm sessions skip redundant search-space enumeration and
        program discovery (default ``False`` preserves full discovery). On
        multi-rank sharded sessions (``len(_tuning_ranks) > 1``),
        ``warm_fast_path`` only activates when ``shard_playoff=True`` so legacy
        sharded coordinators that do not service ``ready_collective_tuning``
        are not required to handle ``warm_agree`` exchanges.

        ``shard_playoff=True`` enables opt-in head-to-head rank-0 consolidation
        of sharded race champions and multi-rank ``warm_agree`` synchronization;
        it requires a coordinator that handles ``ready_collective_tuning``.

        ``staged_collective_search=True`` enables opt-in three-stage
        coarse/refinement/polish candidate search for ``comm.pcie`` collectives
        under ``AutotuneEffort.DEFAULT`` (``AutotuneEffort.AUDIT`` always
        evaluates the full legal grid; default ``False`` preserves exhaustive
        collective search).
        """
        if type(prime) is not bool:
            raise TypeError("prime must be a bool")
        self.prime = prime
        if type(warm_fast_path) is not bool:
            raise TypeError("warm_fast_path must be a bool")
        self.warm_fast_path = warm_fast_path
        if type(shard_playoff) is not bool:
            raise TypeError("shard_playoff must be a bool")
        self.shard_playoff = shard_playoff
        if type(staged_collective_search) is not bool:
            raise TypeError("staged_collective_search must be a bool")
        self.staged_collective_search = staged_collective_search
        if reclaim_threshold_bytes is not None and (
            type(reclaim_threshold_bytes) is not int or reclaim_threshold_bytes < 0
        ):
            raise ValueError(
                "reclaim_threshold_bytes must be a nonnegative integer or None"
            )
        self._reclaim_threshold_bytes = reclaim_threshold_bytes
        if cache_policy not in ("cold", "warm"):
            raise ValueError("cache_policy must be cold or warm")
        self._cache_policy = cache_policy
        self.device = (
            device if isinstance(device, DetectedDevice) else detect_device(device)
        )
        if compile_workers is None:
            compile_workers = _default_compile_workers(self.device)
        for name, value in (
            ("compile_workers", compile_workers),
            ("rounds", rounds),
            ("samples", samples),
            ("race_batch", race_batch),
        ):
            minimum = 0 if name == "compile_workers" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        if race_budget is not None and (
            type(race_budget) is not int or race_budget <= 0
        ):
            raise ValueError("race_budget must be a positive byte count or None")
        if type(autotune) is not bool or type(cache_only) is not bool:
            raise TypeError("autotune and cache_only must be boolean")
        if type(reclaim_programs) is not bool:
            raise TypeError("reclaim_programs must be a bool")
        self.reclaim_programs_enabled = reclaim_programs
        self._autotune_effort = capture_autotune_effort()
        self.autotune = autotune and self._autotune_effort is not AutotuneEffort.OFF
        self.cache_only = cache_only and self._autotune_effort is not AutotuneEffort.OFF
        self.compile_workers, self.rounds, self.samples = (
            compile_workers,
            rounds,
            samples,
        )
        self.race_batch, self.race_budget = race_batch, race_budget
        self.namespace = FrozenMapping(namespace or {})
        if collective_barrier is not None and not callable(collective_barrier):
            raise TypeError("collective_barrier must be callable")
        self.collective_barrier = collective_barrier
        self._barrier_timeout = (
            _barrier_timeout_seconds() if collective_barrier is not None else 120.0
        )
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self._cache = None
        self._race_cache = None
        self._stop = threading.Event()
        if os.environ.get("B12X_AUTOTUNE", "1") == "0":
            self._stop.set()
        self._thread = threading.get_ident()
        self._pool = None
        self._job = None
        self._pending_collective_barrier = None
        self._plans = {}
        self._scratch_limit = None
        self._scratch_limit_locked = False
        self._scratch_preference = None
        self._enumeration_cache = {}
        self._compile_jobs_identities = weakref.WeakKeyDictionary()
        self._shared = {}
        self._guard = None
        self._tuning_rank = 0
        self._tuning_ranks = (0,)
        self._tuning_cache_synchronized = False
        self.session_id = uuid.uuid4().hex
        self.state = "OPEN"

    def configure_compile_workers(self, workers: int | None = None) -> None:
        """Change compiler concurrency between preparation jobs."""
        self._check_thread()
        if self._job is not None or self._pool is not None:
            raise RuntimeError("compiler concurrency can only change between jobs")
        if workers is None:
            workers = _default_compile_workers(self.device)
        if type(workers) is not int or workers < 0:
            raise ValueError("compile_workers must be an integer of at least 0")
        self.compile_workers = workers

    def configure_tuning_shard(self, rank: int, ranks: tuple[int, ...]) -> None:
        """Assign this process a disjoint share of non-collective candidates."""
        self._check_thread()
        if self._job is not None:
            raise RuntimeError("cannot change tuning ranks during preparation")
        ranks = tuple(ranks)
        if (
            type(rank) is not int
            or rank < 0
            or not ranks
            or any(type(item) is not int or item < 0 for item in ranks)
            or ranks != tuple(sorted(set(ranks)))
            or rank not in ranks
        ):
            raise ValueError(
                "tuning ranks must be sorted, unique, and include this rank"
            )
        self._tuning_rank = rank
        self._tuning_ranks = ranks
        self._tuning_cache_synchronized = False

    def configure_scratch_limit(self, max_bytes: int | None) -> None:
        """Limit each candidate's scratch before starting preparation jobs.

        Autotuning excludes configurations above this byte count. Explicit,
        default, and retained selections must fit. ``None`` removes the limit.
        """
        self._check_thread()
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
            raise ValueError("scratch limit must be a nonnegative byte count or None")
        if self._scratch_limit_locked and max_bytes != self._scratch_limit:
            raise RuntimeError(
                "scratch limit must be configured before preparation begins"
            )
        self._scratch_limit = max_bytes

    def configure_reclaim_threshold(self, threshold_bytes: int | None) -> None:
        """Configure the low-VRAM device-memory reclaim threshold in bytes.

        Pass ``None`` to use the adaptive floor or ``0`` to disable mid-race
        low-VRAM pressure reclamation (``free_bytes < 0`` is always false).
        """
        self._check_thread()
        if threshold_bytes is not None and (
            type(threshold_bytes) is not int or threshold_bytes < 0
        ):
            raise ValueError(
                "reclaim_threshold_bytes must be a nonnegative integer or None"
            )
        self._reclaim_threshold_bytes = threshold_bytes

    @property
    def reclaim_threshold_bytes(self) -> int | None:
        """Explicit low-VRAM reclaim threshold in bytes (0 disables; None is adaptive)."""
        return self._reclaim_threshold_bytes

    def configure_scratch_preference(self, preference) -> None:
        """Let a caller policy pick among near-equal race candidates.

        ``preference`` is ``None`` (fastest wins) or an object with an
        ``identity`` mapping, which joins the selection cache key, and
        ``choose(entries, reference)``, which returns a position in
        ``entries``: ``(latency_us, candidate_index, scratch_nbytes)`` tuples.
        ``reference`` is a faster latency measured elsewhere, or ``None``. An
        optional ``confirmation_margin`` attribute (or ``identity`` key) with a
        finite ``float >= 1.0`` widens adaptive race confirmation so candidates
        within that multiplicative latency band survive elimination. The
        policy applies after each local race, to every measured candidate; the
        race and its checkpoint keep the fastest champion and a policy-free key,
        so recorded measurements are re-selected without racing again.
        """
        self._check_thread()
        if preference is not None and (
            not callable(getattr(preference, "choose", None))
            or not isinstance(getattr(preference, "identity", None), Mapping)
        ):
            raise TypeError("scratch preference needs choose() and a Mapping identity")
        if getattr(self, "_scratch_limit_locked", False) and preference is not getattr(
            self, "_scratch_preference", None
        ):
            raise RuntimeError(
                "scratch preference must be configured before preparation begins"
            )
        self._scratch_preference = preference

    def _candidate_scratch_nbytes(self, requests, config):
        try:
            return self._candidate_memory(requests, config).scratch_nbytes
        except CandidateResourceIneligibleError:
            return math.inf

    def _raw_candidate_memory(self, requests, config):
        if (
            len(requests) == 1
            and type(requests[0].plan._memory_requirements) is FixedMemoryRequirements
        ):
            return requests[0].plan._memory_requirements.requirements
        requirements, shared = [], False
        for request in requests:
            plan = request.plan
            if plan.shared and shared and self._scratch_limit is None:
                continue
            memory = plan._memory_requirements
            if type(memory) is FixedMemoryRequirements:
                requirement = memory.requirements
            else:
                with _plan_scope(plan):
                    requirement = memory(config, self.device)
            requirements.append(
                replace(requirement, persistent=())
                if plan.shared and shared
                else requirement
            )
            shared |= plan.shared
        return MemoryRequirements.sequential(requirements)

    def _candidate_memory(self, requests, config):
        requirement = self._raw_candidate_memory(requests, config)
        if (
            self._scratch_limit is not None
            and requirement.scratch_nbytes > self._scratch_limit
        ):
            raise CandidateResourceIneligibleError(
                f"{requests[0].plan.component_id} configuration {config!r} requires "
                f"{requirement.scratch_nbytes} scratch bytes, exceeding the session "
                f"scratch limit of {self._scratch_limit} bytes"
            )
        return requirement

    def _enumerate_declaration(self, plan, configuration):
        key = (_declaration_key(plan), self.device.identity, self._autotune_effort)
        cached = self._enumeration_cache.get(key)
        if cached is not None:
            return cached
        iterator = plan.contract.iterate(configuration)
        candidates = tuple(iterator)
        coverage = {
            "cartesian_count": iterator.cartesian_count,
            "legal_count": iterator.legal_count,
            "effective_count": iterator.effective_count,
            "measured_count": 0,
        }
        result = (candidates, coverage, dict(iterator.payloads))
        self._enumeration_cache[key] = result
        return result

    def _initial_compile_jobs_identity(self, plan) -> str | None:
        try:
            if plan in self._compile_jobs_identities:
                return self._compile_jobs_identities[plan]
        except TypeError:
            return _compile_jobs_identity(plan)
        value = _compile_jobs_identity(plan)
        try:
            self._compile_jobs_identities[plan] = value
        except TypeError:
            pass
        return value

    def _warm_declaration_key(
        self,
        plan,
        encoded_query,
        *,
        memory_bindings_key: str | None,
        compile_jobs_identity: str | None = None,
        compiler_context=None,
        b12x_env=None,
    ) -> str | None:
        identity = self.device.identity
        if identity is None or plan.override is not None:
            return None
        if compile_jobs_identity is None:
            compile_jobs_identity = _compile_jobs_identity(plan)
            if compile_jobs_identity is None:
                return None
        if compiler_context is None:
            compiler_context = _compiler_context(identity.compute_capability)
        if b12x_env is None:
            b12x_env = _active_b12x_codegen_env()
        contract = plan.contract
        return digest(
            {
                "schema": 4,
                "component": contract.component_id,
                "query_schema": contract.query_schema_version,
                "config_schema": contract.config_schema_version,
                "semantic_version": contract.semantic_version,
                "candidate_contract_version": contract.candidate_contract_version,
                "candidate_contract_fingerprint": contract.source_fingerprint,
                "compile_jobs_identity": compile_jobs_identity,
                "memory_bindings": memory_bindings_key,
                "scratch_preference": (
                    None
                    if self._scratch_preference is None
                    else dict(self._scratch_preference.identity)
                ),
                "query": encoded_query.to_dict(),
                "invocation": plan.invocation.to_dict(),
                "effort": self._autotune_effort.value,
                "target": (
                    identity.vendor,
                    identity.compute_capability,
                    identity.sm_count,
                    self.device.max_shared_memory_per_block,
                    self.device.max_shared_memory_per_multiprocessor,
                ),
                "compiler": compiler_context,
                "b12x_env": b12x_env,
            }
        )

    def _warm_choice_key(self, plan, encoded_query, candidate_program_identity) -> str:
        identity = _selection_key_identity(
            plan,
            encoded_query,
            candidate_program_identity,
            rounds=self.rounds,
            samples=self.samples,
        )
        return _apply_scratch_preference_identity(
            identity, getattr(self, "_scratch_preference", None)
        )

    def _lookup_warm_declaration(
        self,
        plan,
        encoded_query,
        *,
        memory_requests,
        require_memory_key: bool = False,
        compile_jobs_identity: str | None = None,
        compiler_context=None,
        b12x_env=None,
    ):
        if (
            not self.warm_fast_path
            or self.device.identity is None
            or plan.override is not None
            or self._autotune_effort is AutotuneEffort.OFF
            or (not self.autotune and not self.cache_only)
        ):
            return None
        if self._cache is None and self.device.ordinal is None:
            return None
        cache = self._selection_cache()
        records = (
            cache.records if cache._agreed_records is None else cache._agreed_records
        )
        if not records:
            return None
        mem_key = _memory_bindings_identity(memory_requests)
        if require_memory_key and mem_key is None:
            return None
        warm_key = self._warm_declaration_key(
            plan,
            encoded_query,
            memory_bindings_key=mem_key,
            compile_jobs_identity=compile_jobs_identity,
            compiler_context=compiler_context,
            b12x_env=b12x_env,
        )
        if warm_key is None:
            return None
        warm = self._race_progress_cache().load_warm_declaration(warm_key)
        if not isinstance(warm, dict) or warm.get("schema") != 4:
            return None
        if warm.get("memory_bindings") != mem_key:
            return None
        factories = warm.get("factories")
        stored_sources = warm.get("factory_sources")
        cand_identity = warm.get("candidate_program_identity")
        winner_cfg = warm.get("winner_config")
        winner_programs = warm.get("winner_programs")
        stored_jobs_digest = warm.get("winner_jobs_digest")
        if (
            not isinstance(factories, list)
            or not all(isinstance(f, str) for f in factories)
            or not isinstance(stored_sources, str)
            or not isinstance(cand_identity, str)
            or not isinstance(winner_cfg, Mapping)
            or not isinstance(winner_programs, list)
            or not isinstance(stored_jobs_digest, str)
        ):
            return None
        current_sources = _factory_sources(tuple(factories))
        if current_sources is None or current_sources != stored_sources:
            return None
        choice_key = self._warm_choice_key(plan, encoded_query, cand_identity)
        sel_record = cache.get(choice_key)
        if sel_record is None:
            return None
        try:
            assignment = FrozenMapping(sel_record["assignment"])
            config = plan.contract._lower(plan.query, self.device.identity, assignment)
            payload = plan.contract.config_payload(config)
            if payload != sel_record["config"] or payload != FrozenMapping(winner_cfg):
                return None
            winner_jobs = tuple(plan._compile_jobs(config, self.device))
            if (
                len(winner_jobs) != len(winner_programs)
                or _winner_jobs_digest(winner_jobs) != stored_jobs_digest
            ):
                return None
        except Exception:
            return None
        return warm, choice_key, sel_record, assignment, config, winner_jobs

    @staticmethod
    def _warm_scratch_interval_matches(
        warm: Mapping[str, object], limit: int | None
    ) -> bool:
        max_inc = warm.get("max_included_scratch")
        min_exc = warm.get("min_excluded_scratch")
        if type(max_inc) is not int:
            return False
        if min_exc is None:
            return limit is None or max_inc <= limit
        return limit is not None and max_inc <= limit < min_exc

    @property
    def cache_policy(self):
        """Whether tuning races evict L2 or retain warmed data between samples."""
        return self._cache_policy

    @property
    def scratch_limit(self) -> int | None:
        """Configured per-candidate scratch budget in bytes, or None when unbounded."""
        return self._scratch_limit

    def is_cancelled(self) -> bool:
        """Return True once ``cancel_tuning()`` has been requested on this session."""
        return self._stop.is_set()

    def check_thread(self) -> None:
        """Reject use from another thread or after the session closes."""
        self._check_thread()

    def _check_thread(self):
        """Reject use from another thread or after the session closes."""
        if threading.get_ident() != self._thread:
            raise RuntimeError("only cancel_tuning may run on another thread")
        if self.state == "CLOSED":
            raise RuntimeError("preparation session is closed")

    def selection_cache(self):
        """Return the session selection cache, creating it for CUDA devices."""
        return self._selection_cache()

    def _selection_cache(self):
        """Return the session selection cache, creating it for CUDA devices."""
        if self._cache is None:
            if self.device.ordinal is None:
                raise RuntimeError("selection caching requires a CUDA device")
            root = self.cache_dir
            if root is None:
                from b12x._lib.compiler import _cute_compile_cache_dir

                root = _cute_compile_cache_dir() / "preparation"
            self._cache = SelectionCache(
                root,
                cache_identity(
                    self.namespace.to_dict(),
                    self.device.ordinal,
                    cache_policy=self.cache_policy,
                ),
            )
        return self._cache

    def _race_progress_cache(self):
        if self._race_cache is None:
            path = self._selection_cache().path.with_suffix(".progress.sqlite3")
            self._race_cache = RaceCache(path)
        return self._race_cache

    def _gpu_scope(self):
        """Return the CUDA device context for preparation operations."""
        if self.device.ordinal is None:
            return nullcontext()
        import torch

        return torch.cuda.device(self.device.ordinal)

    def synchronize(self) -> None:
        """Synchronize the preparation device when it is CUDA-backed."""
        self._synchronize()

    def _synchronize(self):
        """Synchronize the preparation device when it is CUDA-backed."""
        if self.device.ordinal is not None:
            import torch

            torch.cuda.synchronize(self.device.ordinal)

    def begin(self, requests, *, autotune=None, selected_configs=None):
        """Start a job, optionally replacing scalar plans' selected configurations.

        ``selected_configs`` maps original scalar plans to validated configurations.
        Choices apply to declaration-equivalent aliases in this batch, preserve
        plan handles, and cannot replace an explicit declaration override.
        Composite children are scalar plans.
        """
        self._check_thread()
        if self._job is not None:
            raise RuntimeError("one preparation job may be active")
        pending = self._pending_collective_barrier
        if pending is not None:
            if not pending.is_set():
                raise RuntimeError("previous collective barrier is still running")
            self._pending_collective_barrier = None
        if autotune is not None and type(autotune) is not bool:
            raise TypeError("job autotune override must be boolean or None")
        requests = tuple(requests)
        _topological(requests)
        selected_configs = dict(selected_configs or {})
        if selected_configs:
            if self.state == "FROZEN":
                raise KernelResolutionFrozenError(
                    "selected configurations cannot change after session freeze"
                )
            expanded, _ = _expand_requests(requests)
            if not selected_configs.keys() <= {item.plan for item in expanded}:
                raise ValueError(
                    "selected configurations must name scalar plans in this batch"
                )
            for group in _coalesce_requests(expanded):
                choices = [
                    (item.plan, selected_configs[item.plan])
                    for item in group
                    if item.plan in selected_configs
                ]
                if not choices:
                    continue
                plan, config = choices[0]
                payload = plan.contract.config_payload(config)
                if any(
                    other.contract.config_payload(value) != payload
                    for other, value in choices[1:]
                ):
                    raise ValueError(
                        "declaration-equivalent plans selected different configurations"
                    )
                for item in group:
                    plan = item.plan
                    plan.contract.configure(
                        plan.query,
                        device=self.device.identity,
                        override=config,
                        search=False,
                    )
                    if (
                        plan.override is not None
                        and plan.contract.config_payload(plan.override) != payload
                    ):
                        raise ValueError(
                            "selected configuration conflicts with the plan override"
                        )
                    selected_configs[plan] = config
        if self.state == "FROZEN":
            for request in requests:
                if any(plan.prepared is None for plan in _plans_of(request)):
                    raise KernelResolutionFrozenError(
                        "new preparation obligation after session freeze"
                    )
        job = PreparationJob(
            self,
            requests,
            autotune=(self.autotune if autotune is None else autotune)
            and self._autotune_effort is not AutotuneEffort.OFF,
            selected_configs=selected_configs,
        )
        self._scratch_limit_locked = True
        self._job = job
        if self.state != "FROZEN":
            self.state = "PREPARING"
        return job

    def prepare(
        self,
        requests,
        *,
        coordinator=None,
        progress=None,
        autotune=None,
        selected_configs=None,
    ):
        requests = tuple(requests)
        if coordinator is None and any(
            request.collective is not None for request in requests
        ):
            raise ValueError("collective preparation requires a coordinator")
        job = self.begin(requests, autotune=autotune, selected_configs=selected_configs)
        authorization = {}
        while True:
            state = job.advance(**authorization)
            if progress is not None:
                progress(state)
            if state.done:
                return job.result()
            if state.ready_collective_tuning is not None:
                if coordinator is None:
                    raise ValueError("sharded preparation requires a coordinator")
                authorization = {"collective_tuning": coordinator(state)}
            elif state.ready_cache is not None or state.ready_tuning:
                if coordinator is None:
                    raise ValueError("sharded preparation requires a coordinator")
                key = "cache" if state.ready_cache is not None else "tuning"
                authorization = {key: coordinator(state)}
            else:
                authorization = {
                    "collective_key": coordinator(state)
                    if coordinator is not None
                    else None
                }
            if state.pending_compilation and self._pool is not None:
                self._pool.wait_for_progress()

    def candidate_memory_envelope(self, requests):
        """Return the largest scratch envelope across eligible configurations."""
        self._check_thread()
        if self._job is not None:
            raise RuntimeError("cannot inspect memory while preparation is active")
        expanded, _ = _expand_requests(tuple(requests))
        requirements = []
        identity = self.device.identity
        warm_envelope_allowed = (
            self.warm_fast_path
            and identity is not None
            and self._autotune_effort is not AutotuneEffort.OFF
            and (self.autotune or self.cache_only)
        )
        compiler_context = (
            _compiler_context(identity.compute_capability)
            if warm_envelope_allowed
            else None
        )
        b12x_env = _active_b12x_codegen_env() if warm_envelope_allowed else None
        for group in _coalesce_requests(expanded):
            mem_requests = _memory_requests(group)
            plan = mem_requests[0].plan
            if (
                warm_envelope_allowed
                and plan.override is None
                and all(
                    not item.dependencies and item.collective is None for item in group
                )
            ):
                plan.contract.validate_query(plan.query, identity)
                encoded_query = FrozenMapping(plan.contract.encode_query(plan.query))
                compile_jobs_id = self._initial_compile_jobs_identity(plan)
                warm_hit = (
                    None
                    if compile_jobs_id is None
                    else self._lookup_warm_declaration(
                        plan,
                        encoded_query,
                        memory_requests=mem_requests,
                        require_memory_key=True,
                        compile_jobs_identity=compile_jobs_id,
                        compiler_context=compiler_context,
                        b12x_env=b12x_env,
                    )
                )
                if (
                    warm_hit is not None
                    and warm_hit[0].get("persistent_envelope_exact") is True
                ):
                    warm, _, sel_record, _, winner_config, _ = warm_hit
                    if self._scratch_limit is not None:
                        max_inc = warm.get("max_included_scratch")
                        max_inc_assign = warm.get("max_included_assignment")
                        if (
                            self._warm_scratch_interval_matches(
                                warm, self._scratch_limit
                            )
                            and warm.get("default_fits_included", True)
                            and type(max_inc) is int
                        ):
                            try:
                                winner_req = self._candidate_memory(
                                    mem_requests, winner_config
                                )
                                if max_inc_assign is not None and FrozenMapping(
                                    max_inc_assign
                                ) != FrozenMapping(sel_record["assignment"]):
                                    max_inc_config = plan.contract._lower(
                                        plan.query,
                                        self.device.identity,
                                        FrozenMapping(max_inc_assign),
                                    )
                                    max_inc_req = self._candidate_memory(
                                        mem_requests, max_inc_config
                                    )
                                    combined = MemoryRequirements.sequential(
                                        (winner_req, max_inc_req)
                                    )
                                else:
                                    combined = winner_req
                                if combined.scratch_nbytes >= max_inc:
                                    requirements.append(combined)
                                    continue
                            except Exception:
                                pass
                    else:
                        max_unfiltered = warm.get("max_unfiltered_scratch")
                        max_assign = warm.get("max_scratch_assignment")
                        if (
                            warm.get("default_fits_envelope", True)
                            and type(max_unfiltered) is int
                            and max_assign is not None
                        ):
                            try:
                                winner_req = self._candidate_memory(
                                    mem_requests, winner_config
                                )
                                if FrozenMapping(max_assign) != FrozenMapping(
                                    sel_record["assignment"]
                                ):
                                    max_config = plan.contract._lower(
                                        plan.query,
                                        self.device.identity,
                                        FrozenMapping(max_assign),
                                    )
                                    max_req = self._candidate_memory(
                                        mem_requests, max_config
                                    )
                                    combined = MemoryRequirements.sequential(
                                        (winner_req, max_req)
                                    )
                                else:
                                    combined = winner_req
                                if combined.scratch_nbytes >= max_unfiltered:
                                    requirements.append(combined)
                                    continue
                            except Exception:
                                pass
            configuration = plan.contract.configure(
                plan.query,
                device=self.device.identity,
                override=plan.override,
                search=self._autotune_effort is not AutotuneEffort.OFF,
            )
            if configuration.pinned is not None:
                configs = (configuration.pinned,)
            elif self._autotune_effort is AutotuneEffort.OFF:
                configs = (configuration.default,)
            else:
                candidates, _, _ = self._enumerate_declaration(plan, configuration)
                configs = (
                    configuration.default,
                    *(config for _, config in candidates),
                )
            seen = set()
            admitted = 0
            for config in configs:
                payload = plan.contract.config_payload(config)
                if payload in seen:
                    continue
                seen.add(payload)
                try:
                    requirement = self._candidate_memory(mem_requests, config)
                except CandidateResourceIneligibleError:
                    if (
                        self._scratch_limit is None
                        or configuration.pinned is not None
                        or self._autotune_effort is AutotuneEffort.OFF
                    ):
                        raise
                    continue
                admitted += 1
                requirements.append(requirement)
            if not admitted:
                raise CandidateResourceIneligibleError(
                    f"no eligible configurations for {plan.component_id} within "
                    f"the session scratch limit of {self._scratch_limit} bytes"
                )
        return MemoryRequirements.sequential(requirements)

    def cancel_tuning(self):
        self._stop.set()
        pool = self._pool
        if pool is not None:
            pool.wake()

    def _compiler(self):
        if self._pool is None:
            if (
                self.device.ordinal is None
                or self.device.identity is None
                or self.device.uuid is None
                or self.device.max_shared_memory_per_block is None
                or self.device.max_shared_memory_per_multiprocessor is None
            ):
                raise RuntimeError("kernel compilation requires a CUDA device")
            self._pool = CompilePool(
                device_ordinal=self.device.ordinal,
                compute_capability=self.device.identity.compute_capability,
                device_uuid=self.device.uuid,
                product_name=self.device.identity.product_name,
                sm_count=self.device.identity.sm_count,
                max_shared_memory_per_block=self.device.max_shared_memory_per_block,
                max_shared_memory_per_multiprocessor=(
                    self.device.max_shared_memory_per_multiprocessor
                ),
                workers=self.compile_workers,
            )
        return self._pool

    def _drain(self):
        if self._pool is not None:
            if self._stop.is_set():
                pool, self._pool = self._pool, None
                summary = pool.summary()
                pool.close(terminate=True)
                return summary
            while self._pool.pending:
                yield "compile"
            summary = self._pool.summary()
            self._pool.close()
            self._pool = None
            return summary
        return None

    def _release_payload(self, plan, prepared):
        if plan in prepared.users:
            prepared.users.remove(plan)
        if plan._prepared is prepared:
            plan._clear()
        if plan._prepared is None:
            self._plans.pop(plan, None)
        if plan.shared:
            key = _declaration_key(plan)
            if self._shared.get(key) is plan and plan.prepared is not prepared:
                if plan.prepared is None:
                    replacement = next(
                        (user for user in prepared.users if user.shared), None
                    )
                    if replacement is None:
                        self._shared.pop(key)
                    else:
                        self._shared[key] = replacement
        if prepared.users or prepared.closed:
            return
        prepared.closed = True
        closers, prepared.closers = prepared.closers, ()
        try:
            _close_all(closers)
        finally:
            prepared.retained = None
            prepared.state = None
            prepared.owners = ()

    def release(self, plan):
        """Drop a plan's prepared state; destroy graphs that replay it first."""
        self.release_many((plan,))

    def release_many(self, plans) -> None:
        """Release a batch after graph teardown, then reclaim unused programs once.

        Global program-cache reclamation is skipped when ``reclaim_programs=False``.
        """
        self._check_thread()
        if self._job is not None:
            raise RuntimeError("cannot release resources during preparation")
        pending = {}

        def collect(plan):
            if plan in pending:
                return
            pending[plan] = plan._prepared
            if isinstance(plan, _CompositePlan):
                for child in plan.variants.values():
                    collect(child)

        for plan in plans:
            collect(plan)
        closers = [
            lambda plan=plan, prepared=prepared: self._release_payload(plan, prepared)
            for plan, prepared in pending.items()
            if prepared is not None
        ]
        if not closers:
            return
        try:
            _close_all((self._synchronize, *closers))
        finally:
            _close_all((self._reclaim_programs,))

    def _discard_added(self, snapshot, owned):
        """Drop programs added by a failed job while keeping live plans."""
        keep = frozenset(
            program
            for plan in self._plans
            if plan.prepared is not None
            for program in plan.prepared.programs
        )
        discard_added_programs(snapshot, owned, keep)
        gc.collect()

    def release_example_owners(self, *, pool_tensors=None, plans=None) -> int:
        """Drop transient preparation/example owners from prepared plans.

        Compiled programs, retained executables, materialized operator states,
        and plan closers remain intact so functional execution and CUDA graph
        capture continue working normally.
        """
        if self.state == "CLOSED":
            return 0
        self._check_thread()
        if self._job is not None:
            raise RuntimeError("cannot release example owners during preparation")

        seen_plans: set[int] = set()
        payloads = []
        seen_payloads: set[int] = set()

        def collect(plan):
            if plan is None or id(plan) in seen_plans:
                return
            seen_plans.add(id(plan))
            prepared = getattr(plan, "_prepared", None)
            if prepared is not None and not prepared.closed:
                if id(prepared) not in seen_payloads:
                    seen_payloads.add(id(prepared))
                    payloads.append(prepared)
                if prepared.variants:
                    for child in prepared.variants.values():
                        collect(child)
            if isinstance(plan, _CompositePlan):
                for child in plan.variants.values():
                    collect(child)

        roots = (
            (*tuple(self._plans), *tuple(self._shared.values()))
            if plans is None
            else tuple(plans)
        )
        for plan in roots:
            collect(plan)

        if pool_tensors is None:
            pending = [(p, ()) for p in payloads if p.owners]
            released = sum(len(p.owners) for p, _ in pending)
        else:
            target_ptrs: set[int] = set()
            for item in pool_tensors:
                if isinstance(item, int):
                    ptr = item
                elif hasattr(item, "untyped_storage"):
                    if getattr(item, "is_meta", False):
                        continue
                    ptr = int(item.untyped_storage().data_ptr())
                elif hasattr(item, "data_ptr"):
                    ptr = int(item.data_ptr())
                else:
                    continue
                if ptr != 0:
                    target_ptrs.add(ptr)
            if not target_ptrs:
                return 0

            def _refs_pool(obj, visited, depth=0):
                if (
                    obj is None
                    or depth > 8
                    or isinstance(obj, (int, float, bool, str, bytes, type))
                ):
                    return False
                oid = id(obj)
                if oid in visited:
                    return False
                visited.add(oid)
                if hasattr(obj, "untyped_storage"):
                    if getattr(obj, "is_meta", False):
                        return False
                    ptr = int(obj.untyped_storage().data_ptr())
                    return ptr != 0 and ptr in target_ptrs
                if isinstance(obj, (tuple, list, set, frozenset)):
                    return any(_refs_pool(child, visited, depth + 1) for child in obj)
                if isinstance(obj, Mapping):
                    return any(
                        _refs_pool(val, visited, depth + 1) for val in obj.values()
                    )
                obj_dict = getattr(obj, "__dict__", None)
                if isinstance(obj_dict, dict):
                    if any(
                        _refs_pool(val, visited, depth + 1) for val in obj_dict.values()
                    ):
                        return True
                for cls in type(obj).__mro__:
                    slots = getattr(cls, "__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for slot in slots:
                        if slot in ("__dict__", "__weakref__"):
                            continue
                        try:
                            val = getattr(obj, slot)
                        except AttributeError:
                            continue
                        if _refs_pool(val, visited, depth + 1):
                            return True
                return False

            pending = []
            released = 0
            for prepared in payloads:
                if not prepared.owners:
                    continue
                kept = tuple(
                    owner for owner in prepared.owners if not _refs_pool(owner, set())
                )
                dropped = len(prepared.owners) - len(kept)
                if dropped:
                    pending.append((prepared, kept))
                    released += dropped

        if not released:
            return 0
        self._synchronize()
        for prepared, kept in pending:
            prepared.owners = kept
        gc.collect()
        return released

    def reclaim_programs(self):
        """Evict unretained compiled programs while keeping live session plans.

        No-op when ``reclaim_programs=False`` (including during ``release()``
        and ``close()``).
        """
        if not self.reclaim_programs_enabled:
            return
        timing = PreparationTiming("cleanup", rank=self._tuning_rank)
        keep = frozenset(
            program
            for plan in self._plans
            if plan.prepared is not None
            for program in plan.prepared.programs
        )
        with timing.span("program_reclamation"):
            removed = evict_unretained(keep)
            gc.collect()
        timing.record("complete", evicted_entries=removed)

    def _reclaim_programs(self):
        return self.reclaim_programs()

    @contextmanager
    def capture(self):
        """Refuse kernel resolution for the duration of a CUDA graph capture."""
        self._check_thread()
        if self._job is not None or self._pool is not None:
            raise RuntimeError("capture requires drained preparation")
        with kernel_resolution_guard("prepared CUDA graph capture"):
            yield

    def freeze(self):
        """Forbid later kernel resolution after all preparation work drains."""
        self._check_thread()
        if self._job is not None or self._pool is not None:
            raise RuntimeError("freeze requires drained preparation")
        if self._guard is None:
            self._guard = kernel_resolution_guard("prepared serving session")
            self._guard.__enter__()
        self.state = "FROZEN"

    def close(self):
        """Release preparation resources and mark the session closed."""
        if self.state == "CLOSED":
            return
        self._check_thread()
        synchronize = bool(self._plans) or self._job is not None
        closers = []
        if self._job is not None:
            closers.append(self._job.close)
        if self._pool is not None:
            pool, self._pool = self._pool, None
            pool.cancel_optional()
            closers.append(pool.close)
        for plan in reversed(tuple(self._plans)):
            prepared = plan._prepared
            if prepared is not None:
                closers.append(
                    lambda plan=plan, prepared=prepared: self._release_payload(
                        plan, prepared
                    )
                )
        if self._guard is not None:
            guard, self._guard = self._guard, None
            closers.append(lambda: guard.__exit__(None, None, None))
        if self._cache is not None:
            closers.append(self._cache.flush)
        if self._race_cache is not None:
            cache, self._race_cache = self._race_cache, None
            closers.append(cache.close)
        self.state = "CLOSED"
        try:
            _close_all(((self._synchronize,) if synchronize else ()) + tuple(closers))
        finally:
            self._plans.clear()
            self._shared.clear()
            self._enumeration_cache.clear()
            self._compile_jobs_identities.clear()
            _close_all((self._reclaim_programs,))

    def __enter__(self):
        """Enter the session after validating the owning thread."""
        self._check_thread()
        return self

    def __exit__(self, kind, value, traceback):
        """Close session resources and preserve a body exception if cleanup fails."""
        try:
            self.close()
        except BaseException as error:
            if value is None:
                raise
            value.add_note(f"session cleanup failed: {error!r}")


class PreparationJob:
    def __init__(self, session, requests, *, autotune, selected_configs=None):
        """Initialize state for one bounded sequence of preparation requests."""
        self.session, self.requests = session, requests
        self.autotune = autotune
        self._selected_configs = dict(selected_configs or {})
        self._steps = self._run()
        self._blocked = None
        self._result = None
        self._error = None
        self._closed = False
        self._temporaries = []
        self._new_plans = []
        self._benchmark_closers = []
        self._cache_hits = self._benchmarked = self._overlaps = 0
        self._restored = self._rejected = 0
        self._all_programs = set()
        self._dependency_programs = {}
        self._coverage = {}
        self._described_candidates = {}
        self._described_jobs = {}
        self._discovery_locks = {}
        self._available_programs = set()
        self._pipeline = ()
        self._selections = {}
        self._benchmark_calls = {}
        self._plans_by_name = {}
        self._started = time.monotonic()
        self._timing = PreparationTiming("job", rank=session._tuning_rank)
        self._program_cache = PreparationProgramCache(self._timing)
        self._cache_snapshot = (
            None if session.reclaim_programs_enabled else program_cache_snapshot()
        )
        self._last_advance_end = None
        self._phase = "planning"
        self._active_request = None
        self._total_requests = len(requests)
        self._completed_requests = 0
        self._planned_requests = 0
        self._candidates_described = 0
        self._selection_counts = {}
        self._candidate_count = self._candidates_prepared = 0
        self._global_candidate_count = 0
        self._total_candidates = None
        self._candidate_sharded = False
        self._batch_index = self._batch_candidates = 0
        self._completed_rounds = self._total_rounds = self._active_count = 0
        self._latest_round_us = ()
        self._race_eviction = None
        self._compilations = 0
        self._stack_limit = None
        self._baseline_free_bytes = None
        self._race_free_watermark = None
        self._direct_ready = False
        if session.device.ordinal is not None:
            from b12x._lib.program_cache import stack_limit_bytes

            with session._gpu_scope():
                self._stack_limit = stack_limit_bytes()
            try:
                import torch

                free_bytes, _ = torch.cuda.mem_get_info(session.device.ordinal)
                self._baseline_free_bytes = int(free_bytes)
            except Exception:
                pass

    def _progress(
        self,
        running,
        pending_compilation,
        ready_collectives,
        done,
        ready_tuning=(),
        ready_cache=None,
        ready_collective_tuning=None,
    ):
        """Build a preparation progress snapshot from the live job state."""
        active_compilations = 0
        if self.session._pool is not None:
            summary = self.session._pool.summary()
            self._compilations = summary.cute_compilations + summary.triton_compilations
            active_compilations = self.session._pool.active_compilations
        phase = (
            "ready"
            if done
            else "waiting for ranks"
            if ready_collectives
            or ready_tuning
            or ready_cache
            or ready_collective_tuning
            else "compiling"
            if pending_compilation and self._phase != "planning programs"
            else self._phase
        )
        request = self._active_request
        return PreparationProgress(
            running,
            pending_compilation,
            ready_collectives,
            done,
            phase=phase,
            component_id="" if request is None else request.plan.component_id,
            request_name="" if request is None else request.name,
            completed_requests=self._completed_requests,
            total_requests=self._total_requests,
            candidate_count=self._candidate_count,
            candidates_prepared=self._candidates_prepared,
            measured_candidates=self._benchmarked,
            completed_rounds=self._completed_rounds,
            total_rounds=self._total_rounds if phase == "autotuning" else 0,
            active_count=self._active_count,
            latest_round_us=self._latest_round_us,
            cache_hits=self._cache_hits,
            compilations=self._compilations,
            active_compilations=active_compilations,
            elapsed_seconds=time.monotonic() - self._started,
            tuning_stopped=self._warmup_only and self.session._stop.is_set(),
            ready_tuning=tuple(ready_tuning),
            candidate_sharded=self._candidate_sharded,
            batch_index=self._batch_index,
            batch_candidates=self._batch_candidates,
            tuning_rank=self.session._tuning_rank,
            total_candidates=self._total_candidates,
            global_candidate_count=self._global_candidate_count,
            selection_counts=tuple(sorted(self._selection_counts.items())),
            ready_cache=ready_cache,
            planned_requests=self._planned_requests,
            candidates_described=self._candidates_described,
            restored_candidates=self._restored,
            rejected_candidates=self._rejected,
            ready_collective_tuning=ready_collective_tuning,
        )

    def _collective_barrier(self, requirement: CollectiveRequirement) -> None:
        """Convert a shared collective authorization into a launch lockstep.

        All participant ranks were authorized for the same requirement in the
        same exchange round, but the local work before any rank launches is
        unbounded (autotune races). The embedder-supplied barrier waits for
        every participant rank to enter before this rank proceeds to the
        launch, so the kernel-side spin window only covers launch jitter.
        """
        barrier = self.session.collective_barrier
        completed = threading.Event()
        errors = []

        def wait_for_peers():
            """Run the embedder barrier and publish its terminal state."""
            try:
                barrier(requirement.key, requirement.ranks)
            except BaseException as error:
                errors.append(error)
            finally:
                completed.set()

        try:
            thread = threading.Thread(target=wait_for_peers, daemon=True)
            self.session._pending_collective_barrier = completed
            try:
                thread.start()
            except BaseException:
                self.session._pending_collective_barrier = None
                raise
            if not completed.wait(self.session._barrier_timeout):
                raise CollectiveBarrierTimeout(
                    requirement.key,
                    requirement.ranks,
                    timeout=self.session._barrier_timeout,
                )
            if errors:
                raise errors[0]
        except CollectiveBarrierTimeout:
            raise
        except Exception as error:
            raise RuntimeError(
                f"collective barrier for {requirement.key!r} failed: {error}"
            ) from error

    def advance(
        self, *, collective_key=None, tuning=None, cache=None, collective_tuning=None
    ):
        """Advance preparation until work completes or reaches a readiness boundary.

        For each ready tuning key, ``tuning`` contains its consolidated winner.
        """
        started = time.perf_counter()
        if self._last_advance_end is not None:
            self._timing.add("between_advances", started - self._last_advance_end)
        try:
            with self._program_cache.activate():
                return self._advance(
                    collective_key=collective_key,
                    tuning=tuning,
                    cache=cache,
                    collective_tuning=collective_tuning,
                )
        finally:
            if self._result is not None or self._closed:
                self._program_cache.clear()
            self._timing.add("advance", time.perf_counter() - started)
            self._timing.record(
                "complete" if self._result is not None else "progress",
                periodic=self._result is None and self._error is None,
                phase=self._phase,
                failed=self._error is not None,
                request=None
                if self._active_request is None
                else self._active_request.name,
                completed_requests=self._completed_requests,
            )
            self._last_advance_end = time.perf_counter()

    def _advance(
        self, *, collective_key=None, tuning=None, cache=None, collective_tuning=None
    ):
        """Run work until it reaches a readiness boundary or time slice."""
        self.session._check_thread()
        if self._error is not None:
            raise self._error
        if self._result is not None:
            return self._progress(False, False, (), True)
        if self._closed:
            raise RuntimeError("preparation job is closed")
        if self._locally_stopped and self.session._pool is not None:
            pool, self.session._pool = self.session._pool, None
            pool.cancel_optional()
            pool.close(terminate=True)
        send_value = None
        if isinstance(self._blocked, CollectiveTuningRequirement):
            if collective_tuning is None:
                return self._progress(
                    False, False, (), False, ready_collective_tuning=self._blocked
                )
            peers = tuple(collective_tuning)
            expected = self._blocked
            if (
                not peers
                and self.session._stop.is_set()
                and expected.step in ("playoff_gather", "playoff_result")
            ):
                pass
            elif len(peers) != len(expected.ranks) or any(
                not isinstance(item, CollectiveTuningRequirement)
                or (item.key, item.ranks, item.step)
                != (expected.key, expected.ranks, expected.step)
                for item in peers
            ):
                raise ValueError("collective tuning exchange differs from ready work")
            self._blocked = None
            send_value = peers
        elif collective_tuning is not None:
            raise ValueError("collective tuning exchange does not match ready work")
        elif isinstance(self._blocked, TuningCacheRequirement):
            if cache is None:
                return self._progress(
                    False, False, (), False, ready_cache=self._blocked
                )
            snapshots = tuple(cache)
            if not snapshots and self.session._stop.is_set():
                pass
            elif len(snapshots) != len(self._blocked.ranks) or any(
                not isinstance(item, TuningCacheRequirement)
                or item.ranks != self._blocked.ranks
                for item in snapshots
            ):
                raise ValueError(
                    "tuning cache agreement does not match participating ranks"
                )
            self._blocked = None
            send_value = snapshots
        elif cache is not None:
            raise ValueError("tuning cache agreement does not match ready work")
        elif isinstance(self._blocked, CollectiveRequirement):
            if collective_key != self._blocked.key:
                return self._progress(False, False, (self._blocked,), False)
            if self.session.collective_barrier is not None:
                try:
                    self._collective_barrier(self._blocked)
                except BaseException as error:
                    self._error = error
                    try:
                        self.close()
                    except BaseException as cleanup:
                        error.add_note(f"job cleanup failed: {cleanup!r}")
                    raise
            self._blocked = None
        elif isinstance(self._blocked, _TuningBatch):
            required = self._blocked.contributions
            if tuning is None:
                return self._progress(False, False, (), False, required)
            contributions = (
                (tuning,) if isinstance(tuning, TuningRequirement) else tuple(tuning)
            )
            expected = {item.key: item for item in required}
            grouped = {key: [] for key in expected}
            if not contributions and self.session._stop.is_set():
                pass
            else:
                for item in contributions:
                    if (
                        not isinstance(item, TuningRequirement)
                        or item.key not in expected
                        or item.ranks != expected[item.key].ranks
                    ):
                        raise ValueError(
                            "tuning consolidation does not match pending races"
                        )
                    grouped[item.key].append(item)
                for items in grouped.values():
                    if len(items) != 1 or items[0].assignment is None:
                        raise ValueError(
                            "tuning consolidation does not match pending races"
                        )
            self._blocked = None
            send_value = contributions
        elif isinstance(self._blocked, TuningRequirement):
            if tuning is None:
                return self._progress(False, False, (), False, (self._blocked,))
            if (
                not isinstance(tuning, TuningRequirement)
                or tuning.key != self._blocked.key
                or tuning.ranks != self._blocked.ranks
                or tuning.assignment is None
            ):
                raise ValueError("tuning authorization does not match ready work")
            self._blocked = None
            send_value = tuning
        elif collective_key is not None:
            raise ValueError("collective authorization does not match ready work")
        elif tuning is not None:
            raise ValueError("tuning authorization does not match ready work")
        try:
            deadline = time.monotonic() + _ADVANCE_SECONDS
            while True:
                started = time.perf_counter()
                try:
                    signal = self._steps.send(send_value)
                finally:
                    self._timing.add(self._phase, time.perf_counter() - started)
                send_value = None
                if isinstance(signal, CollectiveTuningRequirement):
                    self._release_discovery_locks()
                    self._blocked = signal
                    return self._progress(
                        False, False, (), False, ready_collective_tuning=signal
                    )
                if isinstance(signal, TuningCacheRequirement):
                    self._release_discovery_locks()
                    self._blocked = signal
                    return self._progress(False, False, (), False, ready_cache=signal)
                if isinstance(signal, CollectiveRequirement):
                    self._release_discovery_locks()
                    self._blocked = signal
                    return self._progress(False, False, (signal,), False)
                if isinstance(signal, _TuningBatch):
                    self._release_discovery_locks()
                    self._blocked = signal
                    return self._progress(False, False, (), False, signal.contributions)
                if isinstance(signal, TuningRequirement):
                    self._release_discovery_locks()
                    self._blocked = signal
                    return self._progress(False, False, (), False, (signal,))
                if signal == "compile":
                    return self._progress(False, True, (), False)
                if time.monotonic() >= deadline:
                    break
        except StopIteration as finished:
            self._result = finished.value
            self.session._job = None
            if self.session.state != "FROZEN":
                self.session.state = "READY"
            return self._progress(False, False, (), True)
        except BaseException as error:
            self._error = error
            try:
                self.close()
            except BaseException as cleanup:
                error.add_note(f"job cleanup failed: {cleanup!r}")
            raise
        return self._progress(True, False, (), False)

    def result(self):
        if self._error is not None:
            raise self._error
        if self._result is None:
            raise RuntimeError("preparation is not complete")
        return self._result

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._release_race_resources()
        closers = [self._steps.close, *reversed(self._temporaries)]
        self._temporaries.clear()
        closers.extend(lock.release for lock in list(self._discovery_locks))
        self._discovery_locks.clear()
        if self.session._cache is not None:
            closers.append(self.session._cache.flush)
        if self._result is None:
            closers.extend(reversed(self._benchmark_closers))
            self._benchmark_closers.clear()
            for plan in reversed(self._new_plans):
                prepared = plan._prepared
                if prepared is not None:
                    closers.append(
                        lambda plan=plan, prepared=prepared: (
                            self.session._release_payload(plan, prepared)
                        )
                    )
        if self.session._pool is not None:
            pool, self.session._pool = self.session._pool, None
            pool.cancel_optional()
            closers.append(lambda: pool.close(terminate=self._error is not None))
        self.session._job = None
        try:
            _close_all(closers)
        finally:
            self._program_cache.clear()
            snapshot, self._cache_snapshot = self._cache_snapshot, None
            if self._result is None:
                if snapshot is None:
                    _close_all((self.session._reclaim_programs,))
                else:
                    _close_all(
                        (
                            lambda: self.session._discard_added(
                                snapshot, self._all_programs
                            ),
                        )
                    )

    def _choice_key(self, obligation, selections):
        if obligation.candidate_program_identity is None:
            return None
        request, configuration = obligation.request, obligation.configuration
        dependencies = []
        for name in request.dependencies:
            if name not in selections:
                return None
            selection, contract = selections[name]
            dependencies.append(
                {
                    "component": selection.component_id,
                    "query": selection.query.to_dict(),
                    "config": contract.config_payload(selection.config).to_dict(),
                    "semantic_version": contract.semantic_version,
                }
            )
        contract = request.plan.contract
        identity = _selection_key_identity(
            request.plan,
            configuration.encoded_query,
            obligation.candidate_program_identity,
            rounds=(
                effective_collective_rounds(self.session.rounds)
                if request.collective is not None
                else self.session.rounds
            ),
            samples=self.session.samples,
            pin=(
                None
                if configuration.pinned is None
                else contract.config_payload(configuration.pinned).to_dict()
            ),
            dependencies=dependencies,
        )
        # Measurements do not depend on the selection policy; checkpoints keep
        # the policy-free key so a policy change re-selects recorded races.
        obligation.race_key = digest(identity)
        preference = self._scratch_policy(obligation)
        if preference is None:
            return obligation.race_key
        return _apply_scratch_preference_identity(identity, preference)

    def _selection(self, obligation, config, source, assignment=None):
        if self.session._scratch_limit is not None:
            self.session._candidate_memory(obligation.memory_requests, config)
        return Selection(
            obligation.request.plan.component_id,
            obligation.configuration.encoded_query,
            config,
            source,
            assignment,
        )

    def _validate_retained_scratch(self, obligation, prepared):
        if self.session._scratch_limit is None:
            return
        requests = obligation.memory_requests
        self.session._candidate_memory(requests, prepared.selection.config)

    def _lookup(self, obligation, selections):
        if obligation.selection is not None:
            return
        obligation.key = self._choice_key(obligation, selections)
        if obligation.key is None:
            return
        with self._timing.span("cache_lookup"):
            cache = self.session._selection_cache()
            record = cache.get(obligation.key)
        if record is None:
            return
        configuration, contract = (
            obligation.configuration,
            obligation.request.plan.contract,
        )
        assignment = FrozenMapping(record["assignment"])
        config = contract._lower(configuration.query, configuration.device, assignment)
        obligation.selection = self._selection(obligation, config, "cached", assignment)
        obligation.coverage = dict(record["coverage"])
        self._cache_hits += 1

    def _alias_shared(self, obligation):
        """Install an equal shared declaration's payload; True when aliased."""
        plan = obligation.request.plan
        if not plan.shared:
            return False
        owner = self.session._shared.get(_declaration_key(plan))
        if owner is None or owner is plan or owner.prepared is None:
            return False
        prepared = owner.prepared
        if obligation.selection is not None and plan.contract.config_payload(
            prepared.selection.config
        ) != plan.contract.config_payload(obligation.selection.config):
            return False
        if (
            prepared.selection.source == "default"
            and self.autotune
            and not self.session._stop.is_set()
        ):
            return False
        self._validate_retained_scratch(obligation, prepared)
        previous = plan._prepared
        prepared.users.append(plan)
        plan._install(prepared)
        if previous is not None and previous is not prepared:
            self.session._release_payload(plan, previous)
        self.session._plans[plan] = None
        self._new_plans.append(plan)
        obligation.selection = prepared.selection
        obligation.ready = True
        return True

    @property
    def _locally_stopped(self):
        request = self._active_request
        if (
            request is not None
            and request.collective is not None
            and request.plan.contract.collective_signature is not None
        ):
            # Collective cancellation is agreed at drained group boundaries.
            return False
        return self.session._stop.is_set()

    @property
    def _warmup_only(self):
        return not self.session.cache_only and (
            not self.autotune or self._locally_stopped
        )

    def _direct_compilation(self):
        if self._direct_ready:
            return
        if self.session._pool is not None:
            pool, self.session._pool = self.session._pool, None
            pool.close(terminate=True)
        from b12x._lib.compile_plan import evict_planning_artifacts

        evict_planning_artifacts()
        self._direct_ready = True

    def _configure(self, groups):
        obligations, enumerations, requirements = [], {}, []
        ordered_groups = []
        group_keys = []
        warm_structural = []
        warm_hits = []
        warm_eligible = []
        compile_jobs_identities = []
        multi_rank = len(self.session._tuning_ranks) > 1
        identity = self.session.device.identity
        warm_structurally_allowed = (
            self.session.warm_fast_path
            and identity is not None
            and (self.autotune or self.session.cache_only)
            and self.session._autotune_effort is not AutotuneEffort.OFF
            and (not multi_rank or self._shard_playoff_enabled())
        )
        warm_save_allowed = (
            self.session.warm_fast_path
            and identity is not None
            and not self._warmup_only
            and self.session._autotune_effort is not AutotuneEffort.OFF
            and (self.autotune or self.session.cache_only)
        )
        compiler_context = (
            _compiler_context(identity.compute_capability)
            if identity is not None and (warm_structurally_allowed or warm_save_allowed)
            else None
        )
        b12x_env = (
            _active_b12x_codegen_env()
            if identity is not None and (warm_structurally_allowed or warm_save_allowed)
            else None
        )
        self._warm_compiler_context = compiler_context
        self._warm_b12x_env = b12x_env
        require_mem_key = (
            self.session._scratch_limit is not None
            or self.session._scratch_preference is not None
        )
        for requests in groups:
            # Derive rank-invariant warm_agree group keys and structural
            # participation before rank-local representative selection.
            group_keys.append(tuple(sorted(item.name for item in requests)))
            structural = warm_structurally_allowed and all(
                item.plan.override is None
                and not item.dependencies
                and item.collective is None
                for item in requests
            )
            warm_structural.append(structural)

            request = next(
                (
                    item
                    for item in requests
                    if item.plan.prepared is not None
                    and (
                        not self.autotune
                        or self._locally_stopped
                        or item.plan.selection.source != "default"
                    )
                ),
                None,
            )
            if request is None:
                request = next(
                    (item for item in requests if item.benchmark_call is not None),
                    requests[0],
                )
            requests = (request, *(item for item in requests if item is not request))
            plan = request.plan
            caps_device = plan._device
            if caps_device is None:
                caps_device = getattr(plan.query, "device", None)
            if caps_device is not None:
                import torch

                resolved = torch.device(caps_device)
                if (
                    resolved.type != "cuda"
                    or resolved.index != self.session.device.ordinal
                ):
                    raise ValueError("declaration and session devices differ")
            ordered_groups.append((request, requests))
            eligible = (
                structural
                and plan not in self._selected_configs
                and plan.prepared is None
                and not (plan.shared and _declaration_key(plan) in self.session._shared)
            )
            warm_eligible.append(eligible)
            # Snapshot _compile_jobs_identity before discovery can populate
            # per-plan lowering memo dicts (e.g. blockscaled, wo_projection).
            can_save_warm = (
                warm_save_allowed
                and plan not in self._selected_configs
                and plan.override is None
                and not request.dependencies
                and request.collective is None
            )
            compile_jobs_id = (
                self.session._initial_compile_jobs_identity(plan)
                if (eligible or can_save_warm)
                else None
            )
            compile_jobs_identities.append(compile_jobs_id)
            warm_hit = None
            if eligible and not self._locally_stopped and compile_jobs_id is not None:
                plan.contract.validate_query(plan.query, identity)
                encoded_query = FrozenMapping(plan.contract.encode_query(plan.query))
                mem_requests = _memory_requests(requests)
                candidate_hit = self.session._lookup_warm_declaration(
                    plan,
                    encoded_query,
                    memory_requests=mem_requests,
                    require_memory_key=require_mem_key,
                    compile_jobs_identity=compile_jobs_id,
                    compiler_context=compiler_context,
                    b12x_env=b12x_env,
                )
                if (
                    candidate_hit is not None
                    and self.session._warm_scratch_interval_matches(
                        candidate_hit[0], self.session._scratch_limit
                    )
                ):
                    if self.session._scratch_limit is not None:
                        try:
                            self.session._candidate_memory(
                                mem_requests, candidate_hit[4]
                            )
                        except CandidateResourceIneligibleError:
                            candidate_hit = None
                    warm_hit = candidate_hit
            warm_hits.append(warm_hit)

        structural_indices = [idx for idx, flag in enumerate(warm_structural) if flag]
        if multi_rank and warm_structurally_allowed and structural_indices:
            ranks = tuple(self.session._tuning_ranks)
            batch_key = digest(
                {"warm_agree": [group_keys[idx] for idx in structural_indices]}
            )
            locally_stopped = bool(self._locally_stopped or self.session._stop.is_set())
            local_tokens = tuple(
                None
                if locally_stopped or not warm_eligible[idx] or warm_hits[idx] is None
                else (
                    warm_hits[idx][1],
                    warm_hits[idx][0]["winner_jobs_digest"],
                    digest(warm_hits[idx][2]),
                )
                for idx in structural_indices
            )
            peers = yield CollectiveTuningRequirement(
                batch_key,
                ranks,
                "warm_agree",
                FrozenMapping({"hits": local_tokens, "stopped": locally_stopped}),
            )
            if any(
                len(peer.payload["hits"]) != len(structural_indices) for peer in peers
            ):
                raise ValueError("warm_agree peer token count mismatch")
            if any(peer.payload.get("stopped") for peer in peers):
                for idx in structural_indices:
                    warm_hits[idx] = None
            else:
                for pos, idx in enumerate(structural_indices):
                    expected = peers[0].payload["hits"][pos]
                    if expected is None or any(
                        peer.payload["hits"][pos] != expected for peer in peers[1:]
                    ):
                        warm_hits[idx] = None

        for (request, requests), warm_hit, compile_jobs_id in zip(
            ordered_groups, warm_hits, compile_jobs_identities, strict=True
        ):
            self._active_request = request
            self._candidate_count = self._candidates_prepared = 0
            self._candidate_sharded = False
            plan = request.plan
            configuration = plan.contract.configure(
                plan.query,
                device=self.session.device.identity,
                override=self._selected_configs.get(plan, plan.override),
                search=(not self._warmup_only and warm_hit is None),
            )
            obligation = _Obligation(
                request,
                configuration,
                requests=requests,
                warm_shortcut=warm_hit is not None,
                compile_jobs_identity=compile_jobs_id,
            )
            obligations.append(obligation)
            prepared = plan.prepared
            if warm_hit is not None:
                warm, choice_key, sel_record, assignment, config, winner_jobs = warm_hit
                obligation.selection = self._selection(
                    obligation, config, "cached", assignment
                )
                obligation.coverage = dict(sel_record["coverage"])
                obligation.key = choice_key
                obligation.candidate_program_identity = warm[
                    "candidate_program_identity"
                ]
                payload = plan.contract.config_payload(config)
                obligation.payloads[id(config)] = payload
                descriptions = warm["winner_programs"]
                compiled = tuple(
                    CompilationPlan(job, tuple(ProgramKey(*p) for p in keys))
                    for job, keys in zip(winner_jobs, descriptions, strict=True)
                )
                obligation.jobs[payload] = winner_jobs
                obligation.compiled[payload] = compiled
                obligation.programs[payload] = frozenset(
                    p for item in compiled for p in item.programs
                )
                self._cache_hits += 1
            elif plan in self._selected_configs:
                obligation.selection = self._selection(
                    obligation, configuration.pinned, "override"
                )
                if prepared is not None and plan.contract.config_payload(
                    prepared.selection.config
                ) == plan.contract.config_payload(obligation.selection.config):
                    self._validate_retained_scratch(obligation, prepared)
                    obligation.selection = prepared.selection
                    obligation.ready = True
            elif prepared is not None and (
                not self.autotune
                or self._locally_stopped
                or prepared.selection.source != "default"
            ):
                self._validate_retained_scratch(obligation, prepared)
                obligation.selection = prepared.selection
                obligation.ready = True
            elif self._alias_shared(obligation):
                pass
            elif configuration.pinned is not None:
                obligation.selection = self._selection(
                    obligation, configuration.pinned, "override"
                )
            elif self._warmup_only or (
                configuration.space is not None
                and configuration.space.autotune_effort is AutotuneEffort.OFF
            ):
                obligation.selection = self._selection(
                    obligation, configuration.default, "default"
                )
            else:
                single_product = all(
                    len(knob.values) == 1 for knob in configuration.space.knobs
                )
                if (
                    obligation.selection is None
                    and not single_product
                    and not self.session.cache_only
                    and (not self.autotune or self._locally_stopped)
                ):
                    obligation.selection = self._selection(
                        obligation, configuration.default, "default"
                    )
                if obligation.selection is None:
                    declaration = _declaration_key(plan)
                    session_enum_key = (
                        declaration,
                        self.session.device.identity,
                        self.session._autotune_effort,
                    )
                    enumerated = enumerations.get(declaration)
                    if enumerated is None:
                        enumerated = self.session._enumeration_cache.get(
                            session_enum_key
                        )
                    if enumerated is not None:
                        candidates, coverage, payloads = enumerated
                        obligation.candidates.extend(candidates)
                        obligation.payloads.update(payloads)
                        complete = True
                    else:
                        iterator = plan.contract.iterate(configuration)
                        while not iterator.done:
                            if (
                                not single_product
                                and self._locally_stopped
                                and not self.session.cache_only
                            ):
                                break
                            try:
                                candidate = iterator.step()
                            except StopIteration:
                                break
                            if candidate is not None:
                                obligation.candidates.append(candidate)
                            if iterator.cartesian_count % 256 == 0:
                                yield "metadata"
                        complete = iterator.done
                        coverage = {
                            "cartesian_count": iterator.cartesian_count,
                            "legal_count": iterator.legal_count,
                            "effective_count": iterator.effective_count,
                            "measured_count": 0,
                        }
                        # Equal declarations enumerate to the same candidates; an
                        # interrupted enumeration describes the stop, not the space.
                        obligation.payloads.update(iterator.payloads)
                        if complete:
                            entry = (
                                tuple(obligation.candidates),
                                coverage,
                                dict(iterator.payloads),
                            )
                            enumerations[declaration] = entry
                            self.session._enumeration_cache[session_enum_key] = entry
                    if self.session._scratch_limit is not None:
                        eligible = []
                        max_included = 0
                        max_inc_assign = None
                        min_excluded = None
                        max_unfiltered = -1
                        max_assign = None
                        unfiltered_persistent = []
                        eligible_persistent = []
                        max_assign_persistent = ()
                        max_inc_assign_persistent = ()
                        for candidate in obligation.candidates:
                            req_mem = self.session._raw_candidate_memory(
                                obligation.memory_requests, candidate[1]
                            )
                            nbytes = req_mem.scratch_nbytes
                            if req_mem.persistent:
                                unfiltered_persistent.extend(req_mem.persistent)
                            if nbytes > max_unfiltered:
                                max_unfiltered = nbytes
                                max_assign = candidate[0].to_dict()
                                max_assign_persistent = req_mem.persistent
                            if nbytes > self.session._scratch_limit:
                                min_excluded = (
                                    nbytes
                                    if min_excluded is None
                                    else min(min_excluded, nbytes)
                                )
                                continue
                            if req_mem.persistent:
                                eligible_persistent.extend(req_mem.persistent)
                            if max_inc_assign is None or nbytes > max_included:
                                max_included = nbytes
                                max_inc_assign = candidate[0].to_dict()
                                max_inc_assign_persistent = req_mem.persistent
                            eligible.append(candidate)
                        excluded = len(obligation.candidates) - len(eligible)
                        obligation.candidates = eligible
                        if complete and eligible:
                            obligation.scratch_envelope = (
                                max_included,
                                min_excluded,
                                max(0, max_unfiltered),
                                max_assign,
                                max_inc_assign,
                                tuple(unfiltered_persistent),
                                tuple(eligible_persistent),
                                max_assign_persistent,
                                max_inc_assign_persistent,
                            )
                        coverage = dict(coverage)
                        coverage["scratch_ineligible_count"] = excluded
                        obligation.coverage = dict(coverage)
                    self._global_candidate_count = self._candidate_count = len(
                        obligation.candidates
                    )
                    if complete and not obligation.candidates:
                        if self.session._scratch_limit is not None and excluded:
                            raise CandidateResourceIneligibleError(
                                f"no eligible configurations for {plan.component_id} "
                                f"within the session scratch limit of "
                                f"{self.session._scratch_limit} bytes"
                            )
                        raise ValueError(
                            f"no eligible configurations for {plan.component_id}"
                        )
                    if complete and len(obligation.candidates) == 1:
                        assignment, config = obligation.candidates[0]
                        obligation.selection = self._selection(
                            obligation, config, "fixed", assignment
                        )
                    elif self._locally_stopped and not self.session.cache_only:
                        obligation.selection = self._selection(
                            obligation, configuration.default, "default"
                        )
                    if obligation.selection is None:
                        obligation.coverage = dict(coverage)
            if obligation.ready:
                record = plan.prepared.collective_tuning
                if record is not None:
                    obligation.collective_record = record
                    obligation.key = record.key
                    obligation.coverage = record.coverage.to_dict()
            for item in obligation.memory_requests:
                if (
                    item.plan.prepared is not None
                    and item.plan.selection == obligation.selection
                    or item is not request
                    and item.plan.shared
                    and plan.shared
                ):
                    continue
                config = (
                    configuration.default
                    if obligation.selection is None
                    else obligation.selection.config
                )
                memory = item.plan._memory_requirements
                if type(memory) is FixedMemoryRequirements:
                    requirements.append(memory.requirements)
                else:
                    with _plan_scope(item.plan):
                        requirements.append(memory(config, self.session.device))
            self._planned_requests += 1
            yield "metadata"
        MemoryRequirements.sequential(requirements)
        rank_index = self.session._tuning_ranks.index(self.session._tuning_rank)
        rank_count = len(self.session._tuning_ranks)
        for obligation in obligations:
            if obligation.selection is None:
                obligation.planned_candidates = len(
                    obligation.candidates
                    if obligation.request.collective is not None
                    else obligation.candidates[rank_index::rank_count]
                )
        self._total_candidates = sum(item.planned_candidates for item in obligations)
        return obligations

    def _describe_candidates(self, obligation):
        """Complete program discovery for an obligation, waiting as needed."""
        self._phase = "planning programs"
        yield from self._advance_discovery(obligation, wait=True)

    def _advance_discovery(self, obligation, *, wait):
        """Advance one obligation's discovery; with ``wait`` it runs to completion.

        Without ``wait`` the step never blocks on the pool or another rank's
        discovery lock, so later obligations can be described while the current
        race measures.
        """
        if obligation.candidate_program_identity is not None:
            return
        plan = obligation.request.plan
        contract = plan.contract
        state = obligation.discovery
        if state is None or state.done:
            catalog_key = self._candidate_catalog_key(obligation)
            cached = self._described_candidates.get(catalog_key)
            if cached is not None:
                (
                    obligation.candidate_program_identity,
                    obligation.compiled,
                    obligation.programs,
                ) = cached
                if wait:
                    self._candidates_described = len(obligation.candidates)
                return
            candidates = []
            for assignment, config in obligation.candidates:
                if self._warmup_only:
                    return
                payload = self._payload(obligation, config)
                jobs = tuple(plan._compile_jobs(config, self.session.device))
                obligation.jobs[payload] = jobs
                candidates.append((assignment, payload, jobs))
                if len(candidates) % 32 == 0:
                    yield "metadata"
            with self._timing.span("discovery_key"):
                key = discovery_key(candidates, self.session.device)
            cache = self.session._race_progress_cache() if key is not None else None
            state = obligation.discovery = _Discovery(tuple(candidates), key, cache)
        if wait:
            self._candidates_described = 0
        if state.cache is not None and state.lock is None:
            admitted = wait or len(self._discovery_locks) < max(
                1, self.session.compile_workers
            )
            if state.cache_checked and not admitted:
                return
            record = state.cache.load_discovery(state.key)
            state.cache_checked = True
            if record is None:
                # Bound open discovery descriptors while compiler work is pending.
                # Required discovery bypasses admission so the active race can progress.
                if not admitted:
                    return
                lock = state.cache.discovery_lock(state.key)
                while True:
                    if self._warmup_only:
                        return
                    try:
                        lock.acquire(timeout=0)
                        break
                    except Timeout:
                        if not wait:
                            return
                        self._release_discovery_locks(exclude=state)
                        yield "compile"
                record = state.cache.load_discovery(state.key)
                if record is None:
                    state.lock = lock
                    self._discovery_locks[lock] = state
                else:
                    lock.release()
            if record is not None:
                (
                    obligation.candidate_program_identity,
                    obligation.compiled,
                    obligation.programs,
                ) = restore_discovery(state.candidates, record)
                self._finish_discovery(obligation, state, publish=False)
                return
        try:
            completed = yield from self._discover_candidates(obligation, state, wait)
        except BaseException:
            self._release_discovery_lock(state)
            raise
        if not completed:
            if self._warmup_only:
                self._release_discovery_lock(state)
            return
        self._finish_discovery(obligation, state, publish=True)

    def _release_discovery_lock(self, state):
        lock, state.lock = state.lock, None
        if lock is not None:
            self._discovery_locks.pop(lock, None)
            lock.release()

    def _release_discovery_locks(self, *, exclude=None):
        """Release uncommitted discovery locks before waiting on peers or another lock."""
        for _, state in list(self._discovery_locks.items()):
            if state is exclude:
                continue
            self._release_discovery_lock(state)

    def _finish_discovery(self, obligation, state, *, publish):
        if publish and state.cache is not None:
            state.cache.save_discovery(
                state.key,
                discovery_record(
                    state.candidates,
                    obligation.compiled,
                    obligation.candidate_program_identity,
                ),
            )
        self._release_discovery_lock(state)
        state.done = True
        if obligation.request is self._active_request:
            self._candidates_described = len(obligation.candidates)
        self._described_candidates[self._candidate_catalog_key(obligation)] = (
            obligation.candidate_program_identity,
            obligation.compiled,
            obligation.programs,
        )

    def _candidate_catalog_key(self, obligation):
        declaration = _declaration_key(obligation.request.plan)
        if self.session._scratch_limit is None:
            return declaration
        return (
            declaration,
            tuple(
                (FrozenMapping(assignment), self._payload(obligation, config))
                for assignment, config in obligation.candidates
            ),
        )

    def _discover_candidates(self, obligation, state, wait):
        """Describe programs through the pool; True once every candidate is known."""
        contract = obligation.request.plan.contract
        use_pool = (
            self.session.compile_workers > 0 and self.session.device.ordinal is not None
        )
        # Avoid spawning a multi-worker CompilePool solely to describe a small
        # uncached external-factory obligation during a warm session.
        in_process_external = False
        if (
            use_pool
            and self.session._pool is None
            and state.key is None
            and self.session._cache is not None
            and bool(
                self.session._cache.records
                if self.session._cache._agreed_records is None
                else self.session._cache._agreed_records
            )
        ):
            total_jobs = sum(
                len(obligation.jobs.get(self._payload(obligation, cfg), ()))
                for _, cfg in obligation.candidates
            )
            if total_jobs <= 16:
                use_pool = False
                in_process_external = True
        if use_pool:
            pool = self.session._compiler()
            if not state.submitted:
                batch_size = 32 * self.session.compile_workers
                for start in range(0, len(obligation.candidates), batch_size):
                    jobs, configs = [], []
                    for _, config in obligation.candidates[start : start + batch_size]:
                        payload = self._payload(obligation, config)
                        candidate_jobs = obligation.jobs[payload]
                        configs.append((payload, len(candidate_jobs)))
                        jobs.extend(candidate_jobs)
                    state.batches.append((pool.describe(jobs) if jobs else (), configs))
                state.submitted = True
            while state.batches:
                if self._warmup_only:
                    return False
                keys, configs = state.batches[0]
                descriptions = pool.descriptions(keys) if keys else ()
                if descriptions is None:
                    if not wait:
                        return False
                    yield from self._pump_pipeline(obligation)
                    yield "compile"
                    continue
                offset = 0
                for payload, count in configs:
                    compiled = descriptions[offset : offset + count]
                    offset += count
                    obligation.compiled[payload] = compiled
                    obligation.programs[payload] = frozenset(
                        p for item in compiled for p in item.programs
                    )
                    if wait:
                        self._candidates_described += 1
                state.batches.pop(0)
                yield "metadata"
        checksum = hashlib.sha256()
        for count, (assignment, config) in enumerate(obligation.candidates, 1):
            programs = yield from self._describe_programs(obligation, config)
            if self._warmup_only:
                return False
            checksum.update(
                _json(
                    (
                        assignment.to_dict(),
                        self._payload(obligation, config).to_dict(),
                        sorted((p.dialect, p.key) for p in programs),
                    )
                ).encode()
            )
            if wait:
                self._candidates_described = max(self._candidates_described, count)
        if in_process_external:
            evict_planning_artifacts()
        obligation.candidate_program_identity = checksum.hexdigest()
        return True

    def _pump_pipeline(self, current):
        """Run discovery, cache lookups and compile submission ahead of the race.

        Later obligations are described while the current one measures, looked
        up once their dependencies are selected, and their local candidates'
        programs are queued behind the current race's compiles so the pool stays
        busy. Nothing here blocks on the pool.
        """
        if (
            self._warmup_only
            or self.session.cache_only
            or not self.autotune
            or not self.session.compile_workers
        ):
            return
        remaining = []
        pipeline = self._pipeline
        for position, obligation in enumerate(pipeline):
            if self._locally_stopped:
                self._pipeline = remaining + list(pipeline[position:])
                return
            if (
                obligation.ready
                or obligation.selection is not None
                or obligation.compiles_submitted
            ):
                continue
            remaining.append(obligation)
            if obligation is current:
                continue
            yield from self._advance_discovery(obligation, wait=False)
            if (
                obligation.candidate_program_identity is None
                or obligation.request.collective is not None
            ):
                continue
            if obligation.key is None:
                self._lookup(obligation, self._selections)
            if obligation.selection is None and obligation.key is not None:
                self._submit_candidate_compiles(obligation)
        self._pipeline = [
            item
            for item in remaining
            if not (item.ready or item.selection is not None or item.compiles_submitted)
        ]

    def _checkpoint_key(self, obligation, rank_index, rank_count):
        return digest(
            {
                "race": obligation.race_key or obligation.key,
                "shard_index": rank_index,
                "shard_count": rank_count,
                "rounds": self.session.rounds,
                "samples": self.session.samples,
            }
        )

    def _submit_candidate_compiles(self, obligation):
        """Queue this shard's unmeasured candidates and a restored champion."""
        rank_index = self.session._tuning_ranks.index(self.session._tuning_rank)
        rank_count = len(self.session._tuning_ranks)
        checkpoint = self.session._race_progress_cache().load(
            self._checkpoint_key(obligation, rank_index, rank_count)
        )
        measured = (
            frozenset()
            if checkpoint is None
            else frozenset(checkpoint.measurements) - {checkpoint.champion}
        )
        plans = []
        for index in range(rank_index, len(obligation.candidates), rank_count):
            if index in measured:
                continue
            payload = self._payload(obligation, obligation.candidates[index][1])
            compiled = obligation.compiled.get(payload)
            if compiled is None:
                continue
            self._all_programs.update(obligation.programs[payload])
            plans.extend(
                item for item in compiled if not self._programs_available(item.programs)
            )
        if plans:
            self.session._compiler().submit_plans(plans, required=False)
        obligation.compiles_submitted = True

    def _ready_first(self, obligation, pending):
        """Order remaining candidates ready first; return the order and cold count."""
        contract = obligation.request.plan.contract
        ready, cold = [], []
        for item in pending:
            programs = obligation.programs.get(
                self._payload(obligation, item[1][1]), frozenset()
            )
            (ready if self._programs_available(programs) else cold).append(item)
        return ready + cold, len(cold)

    def _payload(self, obligation, config):
        """A candidate's payload from enumeration; other configs are encoded."""
        payload = obligation.payloads.get(id(config))
        if payload is None:
            payload = obligation.request.plan.contract.config_payload(config)
        return payload

    def _prefetch(self, obligation, items):
        """Queue object loads for the next batch of ready candidates."""
        keys = []
        for _, (_, config) in items[: self.session.race_batch]:
            for program in obligation.programs.get(
                self._payload(obligation, config), ()
            ):
                if program.dialect == "cute" and program not in _RESIDENT_PROGRAMS:
                    keys.append(program.key)
        if keys:
            prefetch_cute_objects(keys)

    def _programs_available(self, programs):
        """Availability with a job-lifetime memo; published programs stay published."""
        available = self._available_programs
        for program in programs:
            if program not in available:
                if not compiled_program_available(program):
                    return False
                available.add(program)
        return True

    def _describe_programs(self, obligation, config):
        plan = obligation.request.plan
        payload = self._payload(obligation, config)
        if payload not in obligation.compiled:
            compiled = []
            if payload not in obligation.jobs:
                obligation.jobs[payload] = tuple(
                    plan._compile_jobs(config, self.session.device)
                )
            for job in obligation.jobs[payload]:
                if self._warmup_only:
                    return frozenset()
                key = pickle.dumps(job, protocol=5)
                description = self._described_jobs.get(key)
                if description is None:
                    with self.session._gpu_scope():
                        with self._timing.span("compile_plan"):
                            description = describe_compilation(job)
                    self._described_jobs[key] = description
                compiled.append(description)
                yield "metadata"
            obligation.compiled[payload] = tuple(compiled)
            obligation.programs[payload] = frozenset(
                p for item in compiled for p in item.programs
            )
        return obligation.programs[payload]

    def _compile(self, obligation, config, *, required):
        programs = yield from self._describe_programs(obligation, config)
        payload = self._payload(obligation, config)
        if payload not in obligation.compiled:
            return programs
        self._all_programs.update(programs)
        missing = [
            item
            for item in obligation.compiled[payload]
            if not self._programs_available(item.programs)
        ]
        if missing:
            if self._warmup_only:
                return programs
            if self.session.cache_only:
                raise LookupError(
                    f"missing required compiled artifact for {obligation.request.name}"
                )
            if self.session.compile_workers == 0:
                # No compiler workers: compile in this process, the way a
                # kernel compiles on first use without startup preparation.
                with self.session._gpu_scope():
                    compile_in_process(missing)
            else:
                pool = self.session._compiler()
                pool.submit_plans(missing, required=required)
        return programs

    def _require_compile_pool(self):
        pool = self.session._pool
        if pool is None:
            raise LookupError("required compiler artifacts are unavailable")
        return pool

    def _check_pool_ready(self, pool, programs):
        if not pool.ready(tuple(programs)):
            return False
        if self._programs_available(programs):
            return True
        raise RuntimeError("compiler completed without publishing required artifacts")

    def _wait_for_programs(
        self,
        programs,
        current=None,
        *,
        stop_on_cancel=False,
        warmup_return=False,
        check_pending=False,
        recheck_ready=False,
    ):
        while not self._programs_available(programs):
            if warmup_return and self._warmup_only:
                return True
            if stop_on_cancel and self.session._stop.is_set():
                return False
            pool = self._require_compile_pool()
            if self._check_pool_ready(pool, programs) and recheck_ready:
                break
            yield from self._pump_pipeline(current)
            if stop_on_cancel and self.session._stop.is_set():
                return False
            if recheck_ready and self._programs_available(programs):
                break
            yield "compile"
        if stop_on_cancel and self.session._stop.is_set():
            return False
        if check_pending and self.session._pool is not None:
            # Surface a factory failure even if another job published shared code.
            self.session._pool.pending
        return True

    def _wait_programs(self, programs, current=None):
        yield from self._wait_for_programs(
            programs, current, warmup_return=True, check_pending=True
        )

    def _retained_programs(self):
        return frozenset(
            program
            for plan in self.session._plans
            if plan.prepared is not None
            for program in plan.prepared.programs
        )

    def _capture_race_watermark(self) -> None:
        ordinal = self.session.device.ordinal
        if ordinal is None:
            return
        try:
            import torch

            free_bytes, _ = torch.cuda.mem_get_info(ordinal)
            free_bytes = int(free_bytes)
        except Exception:
            return
        if self._baseline_free_bytes is None:
            self._baseline_free_bytes = free_bytes
        self._race_free_watermark = free_bytes

    def _reclaim_device_pressure(
        self,
        *,
        release_eviction: bool = True,
        extra_keep: frozenset = frozenset(),
        clear_cache: bool = True,
        force_gc: bool = False,
    ) -> None:
        if not self.session.reclaim_programs_enabled:
            return
        from b12x._lib.program_cache import reclaim_device_memory

        if release_eviction:
            self._release_race_resources()
        # evict_unretained() and reclaim_device_memory() also union
        # retained_program_keys(), keeping live trials' programs and stack limits
        # intact even during mid-batch OOM recovery.
        keep = self._retained_programs() | extra_keep
        self.session._synchronize()
        if clear_cache:
            self._program_cache.clear()
        evict_unretained(keep)
        if force_gc:
            gc.collect()
        with self.session._gpu_scope():
            reclaim_device_memory(keep, stack_limit=self._stack_limit)

    def _maybe_reclaim_device_pressure(self) -> bool:
        ordinal = self.session.device.ordinal
        if (
            not self.session.reclaim_programs_enabled
            or ordinal is None
            or not self._benchmarked
        ):
            return False
        try:
            import torch

            free_bytes, total_bytes = torch.cuda.mem_get_info(ordinal)
        except Exception:
            return False
        free_bytes = int(free_bytes)
        total_bytes = int(total_bytes)
        override = self.session.reclaim_threshold_bytes
        if override is not None:
            should_reclaim = free_bytes < override
        else:
            baseline = self._baseline_free_bytes
            if baseline is None:
                adaptive_floor = min(
                    _LOW_VRAM_RECLAIM_FLOOR_MAX_BYTES,
                    max(_LOW_VRAM_RECLAIM_MIN_BYTES, total_bytes // 20),
                )
            else:
                adaptive_floor = min(_LOW_VRAM_RECLAIM_FLOOR_MAX_BYTES, baseline // 2)
            critical = free_bytes < _LOW_VRAM_RECLAIM_MIN_BYTES
            below_floor = free_bytes < adaptive_floor
            watermark = self._race_free_watermark
            tight_drop = (
                watermark is not None
                and free_bytes < _LOW_VRAM_RECLAIM_MAX_BYTES
                and (watermark - free_bytes) > _LOW_VRAM_RECLAIM_DROP_BYTES
            )
            should_reclaim = critical or below_floor or tight_drop
        self._race_free_watermark = None
        if not should_reclaim:
            return False
        with self._timing.span("low_vram_reclamation"):
            self._reclaim_device_pressure(release_eviction=True)
        return True

    def _instantiate(
        self,
        request,
        selection,
        factory,
        expected,
        *,
        synchronize=True,
        compile_directly=False,
        reject_unlaunchable=False,
        prime=True,
    ):
        import torch

        from ._measurement import _is_cuda_oom, no_compilation

        def _wrap_error(error):
            message = (
                f"{request.name} failed to prepare with configuration "
                f"{selection.config!r} ({selection.source}): {error}"
            )
            try:
                return type(error)(message)
            except Exception:
                return RuntimeError(message)

        for attempt in range(2):
            guard = None
            state = call = None
            rejected = None
            reclaim_retry = False
            compilation = nullcontext() if compile_directly else no_compilation()
            with (
                _plan_scope(request.plan),
                self.session._gpu_scope(),
                compilation,
                retain_compiled_programs() as retained,
                observe_programs() as used,
            ):
                # Prepared resources outlive the caller's profiling scope and must
                # remain mutable during later serving warmup and graph replay.
                try:
                    with torch.inference_mode(False), torch.no_grad():
                        try:
                            with self._timing.span("materialize"):
                                state = request.plan._materialize(
                                    selection, self.session.device
                                )
                                load_materialized_programs(state)
                        except CandidateResourceIneligibleError as error:
                            if not reject_unlaunchable:
                                raise
                            rejected = error
                        if rejected is None:
                            with self._timing.span("bind"):
                                call = factory(state)
                                load_materialized_programs(state)
                            checked_programs = used if compile_directly else expected
                            require_resident = (
                                self.session.device.ordinal is not None
                                and self.session.device.identity is not None
                            )
                            unloaded = unloaded_retained_programs(
                                retained,
                                programs=checked_programs,
                                require_resident=require_resident,
                            )
                            if unloaded:
                                raise RuntimeError(
                                    f"preparation left unloaded programs for "
                                    f"{request.name}: {', '.join(unloaded)}"
                                )
                            guard = _CallGuard(call)
                            self._temporaries.append(guard.finish)
                    if rejected is None:
                        try:
                            if prime:
                                with self._timing.span("prime"):
                                    _prime(call)
                        except Exception as error:
                            if not reject_unlaunchable or not (
                                _cooperative_launch_rejected(error)
                                or isinstance(error, CandidateResourceIneligibleError)
                            ):
                                raise
                            rejected = error
                    if rejected is None and synchronize:
                        self.session._synchronize()
                except _CandidateLaunchRejected:
                    raise
                except Exception as error:
                    if (
                        attempt == 0
                        and self.session.reclaim_programs_enabled
                        and request.collective is None
                        and _is_cuda_oom(error)
                    ):
                        reclaim_retry = True
                    else:
                        raise _wrap_error(error) from error
                finally:
                    self._all_programs.update(used)
                if rejected is not None:
                    # Drain preceding launches before restoring scratch. Cleanup
                    # runs outside the retriable handler so its failures stay fatal
                    # while preserving prepare error context.
                    try:
                        self.session._synchronize()
                        if guard is not None:
                            guard.finish()
                            self._temporaries.remove(guard.finish)
                            guard = None
                    except Exception as cleanup_error:
                        raise _wrap_error(cleanup_error) from cleanup_error
                    reason = (
                        "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE (720)"
                        if _cooperative_launch_rejected(rejected)
                        else str(rejected)
                    )
                    raise _CandidateLaunchRejected(reason) from rejected
                if reclaim_retry:
                    # Clean up any partial guard inside _gpu_scope() before dropping
                    # retain_compiled_programs() and reclaiming device memory.
                    if guard is not None:
                        try:
                            self.session._synchronize()
                            guard.finish()
                            self._temporaries.remove(guard.finish)
                            guard = None
                        except Exception as cleanup_error:
                            raise _wrap_error(cleanup_error) from cleanup_error
                    state = call = None
            if reclaim_retry:
                # Release attempt 0's _RetainedPrograms handle before reclaiming so
                # its unshared modules, stack reservations, and (for direct compiles)
                # preparation memos are evicted. Under compile_directly=False,
                # no_compilation() still allows disk-artifact reload on retry while
                # self._retained_programs() and retained_program_keys() keep prepared
                # plans and live sibling trials pinned.
                retained = None
                used = None
                # _instantiate runs outside _measure (before batch measurement or on
                # finalization), so releasing _race_eviction cannot split a race batch.
                with self._timing.span("oom_reclamation"):
                    self._reclaim_device_pressure(
                        release_eviction=True,
                        extra_keep=frozenset(),
                        clear_cache=compile_directly,
                        force_gc=True,
                    )
                continue
            if compile_directly:
                expected.update(used)
            if used - expected:
                raise RuntimeError(
                    f"preparation used undeclared programs for {request.name}"
                )
            return state, call, guard, retained
        raise AssertionError("unreachable")

    def _call(
        self,
        obligation,
        selection,
        factory,
        *,
        request=None,
        synchronize=True,
        reject_unlaunchable=False,
        prime=True,
    ):
        request = obligation.request if request is None else request
        plan = request.plan
        expected = obligation.programs[self._payload(obligation, selection.config)]
        expected = expected | frozenset(
            program
            for name in request.dependencies
            for program in self._dependency_programs[name]
        )
        with self._timing.span("materialize_prime" if prime else "materialize_bind"):
            return self._instantiate(
                request,
                selection,
                factory,
                expected,
                synchronize=synchronize,
                reject_unlaunchable=reject_unlaunchable,
                prime=prime,
            )

    def _trial(self, obligation, index, assignment, config):
        if self.session._stop.is_set():
            return None
        request = obligation.request
        programs = obligation.programs[self._payload(obligation, config)]
        if not self._programs_available(programs):
            yield from self._compile(obligation, config, required=True)
        if not (
            yield from self._wait_for_programs(
                programs, obligation, stop_on_cancel=True
            )
        ):
            return None
        selection = self._selection(obligation, config, "tuned", assignment)
        state, call, guard, retained = self._call(
            obligation,
            selection,
            request.benchmark_call,
            synchronize=False,
            reject_unlaunchable=True,
        )
        self._candidates_prepared += 1
        yield "gpu"
        self._temporaries.remove(guard.finish)
        return _Trial(index, assignment, config, call, guard, retained, state)

    def _observe(self, race):
        self._completed_rounds = race.completed_rounds
        self._total_rounds = race.planned_rounds
        self._latest_round_us = race.latest_round_us
        self._active_count = race.active_count

    def _release_race_resources(self):
        self._race_eviction = None

    def _measure(
        self,
        trials,
        *,
        champion,
        sample_exchange=None,
        launch_exchange=None,
        sample_observer=None,
        eliminate=True,
        adaptive_repeats=True,
        adaptive_collective_pair=False,
        repetitions=1,
        confirmation_margin=1.0,
    ):
        from ._measurement import _l2_flush_fn, prepare_race_steps, measure_race_steps

        calls = [trial.call for trial in trials]
        race = None
        steps = measuring = None
        try:
            self._phase = "calibrating"
            if self._race_eviction is None and self.session.device.ordinal is not None:
                import torch

                free_before = None
                if self._race_free_watermark is not None:
                    try:
                        free_before = int(
                            torch.cuda.mem_get_info(self.session.device.ordinal)[0]
                        )
                    except Exception:
                        free_before = None
                with self.session._gpu_scope():
                    self._race_eviction = _l2_flush_fn(
                        torch.device("cuda", self.session.device.ordinal),
                        enabled=self.session.cache_policy == "cold",
                    )
                if free_before is not None and self._race_free_watermark is not None:
                    try:
                        free_after = int(
                            torch.cuda.mem_get_info(self.session.device.ordinal)[0]
                        )
                        l2_cost = max(0, free_before - free_after)
                        self._race_free_watermark = max(
                            0, self._race_free_watermark - l2_cost
                        )
                    except Exception:
                        pass
            steps = prepare_race_steps(
                calls,
                device_ordinal=self.session.device.ordinal,
                samples=self.session.samples,
                primed=True,
                eviction=self._race_eviction,
                cache_policy=self.session.cache_policy,
                repetitions=repetitions,
            )
            while sample_exchange is not None or not self.session._stop.is_set():
                try:
                    next(steps)
                except StopIteration as finished:
                    race = finished.value
                    break
                yield "gpu"
            if race is None:
                return None
            self._phase = "autotuning"
            measuring = measure_race_steps(
                race,
                device_ordinal=self.session.device.ordinal,
                rounds=self.session.rounds,
                compilation_active=lambda: (
                    self.session._pool is not None
                    and self.session._pool.active_compilations
                ),
                eliminate=eliminate,
                adaptive_collective_pair=adaptive_collective_pair,
                champion=champion,
                adaptive_repeats=adaptive_repeats,
                sample_exchange=sample_exchange,
                launch_exchange=launch_exchange,
                sample_observer=sample_observer,
                confirmation_margin=confirmation_margin,
            )
            response = None
            while sample_exchange is not None or not self.session._stop.is_set():
                try:
                    signal = measuring.send(response)
                    self._observe(race)
                except StopIteration as finished:
                    self._observe(race)
                    return finished.value
                response = yield "gpu" if signal is None else signal
            return None
        finally:
            closers = []
            for generator in (steps, measuring):
                if generator is not None:
                    closers.append(generator.close)
            if race is not None:
                closers.append(race.close)
            with self._timing.span("race_cleanup"):
                _close_all(closers)

    def _scratch_policy(self, obligation):
        del obligation
        return getattr(self.session, "_scratch_preference", None)

    def _confirmation_margin(self, obligation) -> float:
        preference = self._scratch_policy(obligation)
        if preference is None:
            return 1.0
        value = getattr(preference, "confirmation_margin", None)
        if value is None and isinstance(preference.identity, Mapping):
            value = preference.identity.get("confirmation_margin")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            margin = float(value)
            if math.isfinite(margin) and margin >= 1.0:
                return margin
        return 1.0

    def _scratch_of(self, obligation, index):
        return self.session._candidate_scratch_nbytes(
            obligation.requests or (obligation.request,),
            obligation.candidates[index][1],
        )

    def _prefer_scratch(self, obligation, timed, reference):
        """Position chosen by the session scratch preference among timed candidates."""
        entries = [
            (latency, index, self._scratch_of(obligation, index))
            for latency, index in timed
        ]
        position = self._scratch_policy(obligation).choose(entries, reference)
        if type(position) is not int or not 0 <= position < len(entries):
            raise ValueError("scratch preference returned an invalid position")
        return position

    def _race(self, obligation):
        request = obligation.request
        self._phase = "preparing candidates"
        self._capture_race_watermark()
        rank_index = self.session._tuning_ranks.index(self.session._tuning_rank)
        rank_count = len(self.session._tuning_ranks)
        indexed_candidates = tuple(enumerate(obligation.candidates))
        local_candidates = indexed_candidates[rank_index::rank_count]
        self._candidate_count = len(local_candidates)
        self._candidate_sharded = rank_count > 1
        self._candidates_prepared = self._completed_rounds = self._active_count = 0
        self._total_rounds = 0
        self._latest_round_us = ()
        if request.benchmark_call is None:
            raise ValueError(
                f"multi-candidate preparation requires a representative benchmark: {request.name}"
            )
        cache = checkpoint = checkpoint_key = None
        if obligation.key is not None:
            cache = self.session._race_progress_cache()
            checkpoint_key = self._checkpoint_key(obligation, rank_index, rank_count)
            checkpoint = cache.load(checkpoint_key)
        measurements = {} if checkpoint is None else dict(checkpoint.measurements)
        if not set(measurements).issubset(index for index, _ in local_candidates):
            raise ValueError("race checkpoint contains candidates outside its shard")
        self._restored += len(measurements)
        self._candidates_prepared = len(measurements)
        remaining = [item for item in local_candidates if item[0] not in measurements]
        best_index = None if checkpoint is None else checkpoint.champion
        if checkpoint is None:
            survivors: set[int] = set()
        elif checkpoint.survivors is not None:
            survivors = set(checkpoint.survivors)
        else:
            # Legacy checkpoints did not record which candidates survived full
            # screening rounds; only the carried champion is guaranteed equal-round.
            survivors = {best_index} if best_index is not None else set()
        ledger = RaceLedger(
            job=self,
            obligation=obligation,
            kind="local",
            shard_index=rank_index,
            shard_count=rank_count,
            local_indices=[index for index, _ in local_candidates],
            restored=measurements,
        )
        compile_candidates = list(remaining)
        if remaining and best_index is not None:
            compile_candidates.append((best_index, obligation.candidates[best_index]))
        required_programs = ()
        compile_started = time.perf_counter()
        if rank_count == 1 and remaining:
            required_programs = yield from self._compile(
                obligation, obligation.configuration.default, required=True
            )
        for index, (assignment, config) in compile_candidates:
            if self.session._stop.is_set():
                return None
            ledger.note_precompiled(
                index,
                obligation.programs.get(self._payload(obligation, config), frozenset()),
            )
            yield from self._compile(obligation, config, required=False)
            if self.session._stop.is_set():
                return None
            compile_assignment = obligation.configuration.space.compile_assignment(
                assignment
            )
            actual = obligation.programs[self._payload(obligation, config)]
            previous = obligation.compile_assignments.setdefault(
                compile_assignment, actual
            )
            if previous != actual:
                raise ValueError(
                    f"runtime parameter changed actual compile keys for {request.name}"
                )
        yield from self._pump_pipeline(obligation)
        yield from self._wait_programs(required_programs, obligation)
        ledger.add_phase("compile", time.perf_counter() - compile_started)
        if not local_candidates:
            return TuningRequirement(
                obligation.key,
                self.session._tuning_ranks,
                None,
                None,
                None,
            )
        pending = remaining
        champion = None
        live = []
        rejected_count = 0
        completed = False
        promoted_required: set[int] = set()
        in_pending_promoted = 0

        def _first_ready_pos(prefetched):
            if prefetched:
                for pos, (cand_index, (_, cand_config)) in enumerate(pending):
                    if cand_index not in prefetched:
                        continue
                    if self._programs_available(
                        obligation.programs[self._payload(obligation, cand_config)]
                    ):
                        return pos
            for pos, (_, (_, cand_config)) in enumerate(pending):
                if self._programs_available(
                    obligation.programs[self._payload(obligation, cand_config)]
                ):
                    return pos
            return None

        try:
            if pending and best_index is not None:
                assignment, config = obligation.candidates[best_index]
                champ_programs = obligation.programs[self._payload(obligation, config)]
                if not self._programs_available(champ_programs):
                    wait_started = time.perf_counter()
                    try:
                        yield from self._compile(obligation, config, required=True)
                        ready = yield from self._wait_for_programs(
                            champ_programs,
                            obligation,
                            stop_on_cancel=True,
                            recheck_ready=True,
                        )
                    finally:
                        ledger.add_phase("compile", time.perf_counter() - wait_started)
                    if not ready:
                        return None
                if self.session._stop.is_set():
                    return None
                try:
                    champion = yield from self._trial(
                        obligation, best_index, assignment, config
                    )
                except _CandidateLaunchRejected:
                    # A resource-dependent launch rejection can invalidate the
                    # carried winner. Its eliminated competitors must race again.
                    cache.delete(checkpoint_key)
                    self._restored -= len(measurements)
                    return (yield from self._race(obligation))
                if champion is None:
                    return None
                live.append(champion)
                self._candidates_prepared -= 1
            while pending:
                if self.session._stop.is_set():
                    return None
                self._phase = "preparing candidates"
                self._batch_index += 1
                self._batch_candidates = 0
                self._completed_rounds = self._total_rounds = self._active_count = 0
                self._latest_round_us = ()
                pending, cold = self._ready_first(obligation, pending)
                ready_count = len(pending) - cold
                initial_ready = pending[: min(ready_count, self.session.race_batch)]
                self._prefetch(obligation, initial_ready)
                prefetched_indices = {cand_index for cand_index, _ in initial_ready}
                if cold and ready_count < self.session.race_batch:
                    deficit = self.session.race_batch - ready_count
                    compile_promote_started = time.perf_counter()
                    try:
                        promoted_now = 0
                        for cand_index, (_, config) in pending[ready_count:]:
                            if cand_index in promoted_required:
                                promoted_now += 1
                            else:
                                yield from self._compile(
                                    obligation, config, required=True
                                )
                                promoted_required.add(cand_index)
                                in_pending_promoted += 1
                                promoted_now += 1
                            if promoted_now >= deficit:
                                break
                    finally:
                        ledger.add_phase(
                            "compile", time.perf_counter() - compile_promote_started
                        )
                batch = []
                while pending and len(batch) < self.session.race_batch:
                    ready_pos = None
                    while ready_pos is None:
                        if self.session._stop.is_set():
                            return None
                        # Prefer candidates already prefetched for this batch so
                        # every prefetched load is consumed before race timing.
                        ready_pos = _first_ready_pos(prefetched_indices)
                        if ready_pos is not None:
                            break
                        # Ensure at least the remaining batch deficit is promoted
                        # (e.g. after launch rejections or when compile_workers == 0).
                        needed = self.session.race_batch - len(batch)
                        if in_pending_promoted < min(needed, len(pending)):
                            promote_started = time.perf_counter()
                            try:
                                for cand_index, (_, cand_config) in pending:
                                    if cand_index in promoted_required:
                                        continue
                                    yield from self._compile(
                                        obligation, cand_config, required=True
                                    )
                                    promoted_required.add(cand_index)
                                    in_pending_promoted += 1
                                    if in_pending_promoted >= min(needed, len(pending)):
                                        break
                            finally:
                                ledger.add_phase(
                                    "compile", time.perf_counter() - promote_started
                                )
                            continue
                        pool = self._require_compile_pool()
                        for pos, (cand_index, (_, cand_config)) in enumerate(pending):
                            if cand_index not in promoted_required:
                                continue
                            cand_programs = obligation.programs[
                                self._payload(obligation, cand_config)
                            ]
                            if self._check_pool_ready(pool, cand_programs):
                                ready_pos = pos
                                break
                        if ready_pos is not None:
                            break
                        wait_started = time.perf_counter()
                        try:
                            yield from self._pump_pipeline(obligation)
                            if self.session._stop.is_set():
                                return None
                            ready_pos = _first_ready_pos(prefetched_indices)
                            if ready_pos is not None:
                                break
                            yield "compile"
                        finally:
                            ledger.add_phase(
                                "compile", time.perf_counter() - wait_started
                            )
                    # Prefetch newly ready peers up to the remaining capacity
                    # of this batch so every prefetched candidate is consumed
                    # before race timing begins.
                    slots_after_current = self.session.race_batch - len(batch) - 1
                    if slots_after_current > 0:
                        selected_index = pending[ready_pos][0]
                        already_prefetched = len(prefetched_indices) - (
                            1 if selected_index in prefetched_indices else 0
                        )
                        need_prefetch = slots_after_current - already_prefetched
                        if need_prefetch > 0:
                            ready_peers = []
                            for idx, item in enumerate(pending):
                                if idx == ready_pos or item[0] in prefetched_indices:
                                    continue
                                if self._programs_available(
                                    obligation.programs[
                                        self._payload(obligation, item[1][1])
                                    ]
                                ):
                                    ready_peers.append(item)
                                    if len(ready_peers) >= need_prefetch:
                                        break
                            if ready_peers:
                                self._prefetch(obligation, ready_peers)
                                prefetched_indices.update(
                                    cand_index for cand_index, _ in ready_peers
                                )
                    index, (assignment, config) = pending.pop(ready_pos)
                    prefetched_indices.discard(index)
                    if index in promoted_required:
                        in_pending_promoted -= 1
                    trial_started = time.perf_counter()
                    try:
                        trial = yield from self._trial(
                            obligation, index, assignment, config
                        )
                    except _CandidateLaunchRejected as error:
                        rejected_count += 1
                        self._rejected += 1
                        ledger.reject(index, config, str(error))
                        logger.warning(
                            "Skipping %s candidate %d on rank %d: %r: %s",
                            request.name,
                            index,
                            self.session._tuning_rank,
                            config,
                            error,
                        )
                        self._timing.record(
                            "candidate_rejected",
                            request=request.name,
                            candidate_index=index,
                            reason=str(error),
                        )
                        continue
                    if trial is None:
                        return None
                    ledger.prepared(
                        trial,
                        seconds=time.perf_counter() - trial_started,
                        batch=self._batch_index,
                    )
                    live.append(trial)
                    batch.append(trial)
                if not batch:
                    continue
                trials = ([] if champion is None else [champion]) + batch
                self._batch_candidates = len(trials)
                self._timing.record(
                    "batch_begin",
                    request=request.name,
                    batch=self._batch_index,
                    candidate_indices=[trial.index for trial in trials],
                    carried_champion=None if champion is None else champion.index,
                    local_candidates=len(local_candidates),
                    remaining=len(pending),
                )
                measure_started = time.perf_counter()
                measurement = yield from self._measure(
                    trials,
                    champion=champion is not None,
                    sample_observer=ledger.observer(trials),
                    confirmation_margin=self._confirmation_margin(obligation),
                )
                if measurement is None:
                    return None
                # Global enumeration order breaks exact timing ties without
                # adding a second policy to the distributed selection.
                best = min(
                    range(len(trials)),
                    key=lambda position: (
                        measurement.latencies_us[position],
                        trials[position].index,
                    ),
                )
                best_index = trials[best].index
                measurements.update(
                    (trial.index, float(latency))
                    for trial, latency in zip(
                        trials, measurement.latencies_us, strict=True
                    )
                )
                if measurement.scored_rounds:
                    most_rounds = max(measurement.scored_rounds)
                    for trial, rounds_done in zip(
                        trials, measurement.scored_rounds, strict=True
                    ):
                        if rounds_done >= most_rounds:
                            survivors.add(trial.index)
                        else:
                            survivors.discard(trial.index)
                else:
                    survivors.update(trial.index for trial in trials)
                ledger.batch(
                    self._batch_index,
                    trials,
                    measurement,
                    champion=champion,
                    winner=best_index,
                    seconds=time.perf_counter() - measure_started,
                )
                if cache is not None:
                    with self._timing.span("race_checkpoint"):
                        cache.save(
                            checkpoint_key,
                            RaceCheckpoint(
                                measurements, best_index, frozenset(survivors)
                            ),
                        )
                self._benchmarked += len(batch)
                self._overlaps += measurement.overlapped_samples
                with self._timing.span("trial_release"):
                    for position, trial in enumerate(trials):
                        if position != best:
                            trial.close()
                            live.remove(trial)
                champion = trials[best]
                champion.latency_us = float(measurement.latencies_us[best])
                with self._timing.span("trial_reclamation"):
                    self._program_cache.clear()
                    if self.session.reclaim_programs_enabled:
                        evict_unretained(())
                self._timing.record(
                    "batch_end",
                    request=request.name,
                    batch=self._batch_index,
                    candidate_indices=[trial.index for trial in trials],
                    latencies_us=list(measurement.latencies_us),
                    winner=champion.index,
                )
                yield from self._pump_pipeline(obligation)
            eligible_measurements = {
                index: latency
                for index, latency in measurements.items()
                if index in survivors
            }
            if best_index is not None and best_index in measurements:
                eligible_measurements.setdefault(best_index, measurements[best_index])
            if (
                best_index is not None
                and eligible_measurements
                and self._scratch_policy(obligation) is not None
            ):
                # The tournament and its checkpoint keep the fastest champion;
                # the policy then picks only among full-round survivors so an
                # early-eliminated cold-clock score can never defeat a warm survivor.
                timed = sorted(eligible_measurements.items())
                best_index = timed[
                    self._prefer_scratch(
                        obligation,
                        [(latency, index) for index, latency in timed],
                        None,
                    )
                ][0]
            obligation.coverage["measured_count"] = len(measurements)
            if cache is not None and best_index is not None:
                ledger.commit(
                    lambda: cache,
                    measurements=measurements,
                    champion_index=best_index,
                    rejected_count=rejected_count,
                )
            if best_index is None:
                if rank_count > 1:
                    completed = True
                    return TuningRequirement(
                        obligation.key,
                        self.session._tuning_ranks,
                        None,
                        None,
                        None,
                        rejected_count=rejected_count,
                    )
                raise RuntimeError(
                    f"no launchable candidates for {request.name}: "
                    f"all {rejected_count} candidates rejected by resource or "
                    "cooperative launch limits"
                )
            assignment, config = obligation.candidates[best_index]
            candidate_index, latency_us = best_index, measurements[best_index]
            scratch_fields = {}
            if self._scratch_policy(obligation) is not None:
                scratch = self._scratch_of(obligation, best_index)
                scratch_fields = {
                    "scratch_nbytes": None if math.isinf(scratch) else scratch,
                    "fastest_latency_us": float(
                        min(eligible_measurements.values())
                        if eligible_measurements
                        else min(measurements.values())
                    ),
                }
            if rank_count > 1:
                completed = True
                return TuningRequirement(
                    obligation.key,
                    self.session._tuning_ranks,
                    assignment,
                    latency_us,
                    candidate_index,
                    rejected_count=rejected_count,
                    cute_programs=tuple(
                        program.key
                        for program in obligation.programs[
                            request.plan.contract.config_payload(config)
                        ]
                        if program.dialect == "cute"
                    ),
                    **scratch_fields,
                )
            selection = self._selection(obligation, config, "tuned", assignment)
            obligation.cache_pending = rejected_count == 0
            completed = True
            return selection
        finally:
            closers = [self.session._synchronize, discard_prefetched_cute_objects]
            closers.extend(trial.close for trial in live)
            _close_all(closers)
            if completed:
                self._maybe_reclaim_device_pressure()

    def _publish(
        self,
        request,
        selection,
        state,
        call,
        retained,
        programs,
        variants=None,
    ):
        plan = request.plan
        prepared = _Prepared(
            state=state,
            selection=selection,
            programs=programs,
            retained=retained,
            owners=() if call is None else tuple(call.owners),
            closers=() if call is None or call.close is None else (call.close,),
            device=self.session.device,
            variants=variants,
        )
        prepared.users.append(plan)
        previous = plan._prepared
        plan._install(prepared)
        self.session._plans[plan] = None
        if plan.shared:
            self.session._shared[_declaration_key(plan)] = plan
        self._new_plans.append(plan)
        self._plans_by_name[request.name] = plan
        if previous is not None and not previous.closed:
            self.session._release_payload(plan, previous)
        return prepared

    def _retain_benchmark(self, request, selection, expected):
        compile_directly = self._warmup_only and self.session.state != "FROZEN"
        if compile_directly:
            self._direct_compilation()
            expected = set(expected)
        state, call, guard, retained = self._instantiate(
            request,
            selection,
            request.benchmark_call,
            expected,
            compile_directly=compile_directly,
        )
        self._all_programs.update(expected)
        self._temporaries.remove(guard.finish)
        holder = (state, retained)
        self._benchmark_closers.append(lambda holder=holder: guard.finish())
        self._benchmark_calls[request.name] = call
        yield "gpu"

    def _save_warm_declaration(self, obligation, selection) -> None:
        request = obligation.request
        plan = request.plan
        if (
            obligation.warm_shortcut
            or self._warmup_only
            or not self.session.warm_fast_path
            or self.session.device.identity is None
            or plan.override is not None
            or request.dependencies
            or request.collective is not None
            or selection.source not in ("tuned", "cached")
            or obligation.candidate_program_identity is None
            or not obligation.candidates
            or (self.session._cache is None and self.session.device.ordinal is None)
        ):
            return
        factories = tuple(
            sorted(
                {
                    item.job.factory
                    for plans in obligation.compiled.values()
                    for item in plans
                }
                or {job.factory for jobs in obligation.jobs.values() for job in jobs}
            )
        )
        if not factories and any(obligation.programs.values()):
            return
        factory_sources = _factory_sources(factories)
        if factory_sources is None:
            return
        winner_payload = self._payload(obligation, selection.config)
        winner_compiled = obligation.compiled.get(winner_payload)
        if winner_compiled is None:
            return
        winner_jobs_digest = _winner_jobs_digest(
            tuple(item.job for item in winner_compiled)
        )
        if winner_jobs_digest is None:
            return
        mem_key = _memory_bindings_identity(obligation.memory_requests)
        if (
            self.session._scratch_limit is not None
            or self.session._scratch_preference is not None
        ) and mem_key is None:
            return
        if obligation.compile_jobs_identity is None:
            return
        warm_key = self.session._warm_declaration_key(
            plan,
            obligation.configuration.encoded_query,
            memory_bindings_key=mem_key,
            compile_jobs_identity=obligation.compile_jobs_identity,
            compiler_context=getattr(self, "_warm_compiler_context", None),
            b12x_env=getattr(self, "_warm_b12x_env", None),
        )
        if warm_key is None:
            return
        default_req = self.session._raw_candidate_memory(
            obligation.memory_requests, obligation.configuration.default
        )
        default_nbytes = default_req.scratch_nbytes
        winner_req = self.session._raw_candidate_memory(
            obligation.memory_requests, selection.config
        )
        if obligation.scratch_envelope is not None:
            (
                max_inc,
                min_exc,
                max_unfiltered,
                max_assign,
                max_inc_assign,
                unfiltered_persistent,
                eligible_persistent,
                max_assign_persistent,
                max_inc_assign_persistent,
            ) = obligation.scratch_envelope
            if (
                not default_req.persistent
                and not winner_req.persistent
                and not unfiltered_persistent
                and not eligible_persistent
            ):
                persistent_envelope_exact = True
            else:
                try:
                    unfiltered_all_p = MemoryRequirements(
                        persistent=(*default_req.persistent, *unfiltered_persistent)
                    )._persistent_by_key()
                    unfiltered_cover_p = MemoryRequirements(
                        persistent=(*winner_req.persistent, *max_assign_persistent)
                    )._persistent_by_key()
                    included_all_p = MemoryRequirements(
                        persistent=(*default_req.persistent, *eligible_persistent)
                    )._persistent_by_key()
                    included_cover_p = MemoryRequirements(
                        persistent=(*winner_req.persistent, *max_inc_assign_persistent)
                    )._persistent_by_key()
                    persistent_envelope_exact = (
                        unfiltered_all_p == unfiltered_cover_p
                        and included_all_p == included_cover_p
                    )
                except Exception:
                    persistent_envelope_exact = False
        else:
            max_inc = 0
            max_assign = None
            max_assign_persistent = ()
            all_persistent = list(default_req.persistent)
            for assignment, config in obligation.candidates:
                req_mem = self.session._raw_candidate_memory(
                    obligation.memory_requests, config
                )
                nbytes = req_mem.scratch_nbytes
                if req_mem.persistent:
                    all_persistent.extend(req_mem.persistent)
                if max_assign is None or nbytes > max_inc:
                    max_inc = nbytes
                    max_assign = assignment.to_dict()
                    max_assign_persistent = req_mem.persistent
            min_exc = None
            max_unfiltered = max_inc
            max_inc_assign = max_assign
            if not all_persistent and not winner_req.persistent:
                persistent_envelope_exact = True
            else:
                try:
                    full_p = MemoryRequirements(
                        persistent=tuple(all_persistent)
                    )._persistent_by_key()
                    cover_p = MemoryRequirements(
                        persistent=(*winner_req.persistent, *max_assign_persistent)
                    )._persistent_by_key()
                    persistent_envelope_exact = full_p == cover_p
                except Exception:
                    persistent_envelope_exact = False
        record = {
            "schema": 4,
            "memory_bindings": mem_key,
            "factories": list(factories),
            "factory_sources": factory_sources,
            "candidate_program_identity": obligation.candidate_program_identity,
            "max_included_scratch": int(max_inc),
            "max_included_assignment": max_inc_assign,
            "min_excluded_scratch": None if min_exc is None else int(min_exc),
            "max_unfiltered_scratch": int(max_unfiltered),
            "max_scratch_assignment": max_assign,
            "default_fits_envelope": default_nbytes <= max_unfiltered,
            "default_fits_included": default_nbytes <= max_inc,
            "persistent_envelope_exact": bool(persistent_envelope_exact),
            "winner_config": winner_payload.to_dict(),
            "winner_jobs_digest": winner_jobs_digest,
            "winner_programs": [
                [(p.dialect, p.key, p.name) for p in item.programs]
                for item in winner_compiled
            ],
        }
        try:
            self.session._race_progress_cache().save_warm_declaration(warm_key, record)
        except Exception:
            logger.debug(
                "Could not save warm declaration record for %s",
                request.name,
                exc_info=True,
            )

    def _install_obligation(self, obligation, selections):
        request, plan = obligation.request, obligation.request.plan
        selection = obligation.selection
        validated_scratch = set()
        default_selection = None

        def validate_scratch(selected):
            if self.session._scratch_limit is not None:
                payload = plan.contract.config_payload(selected.config)
                if payload not in validated_scratch:
                    self.session._candidate_memory(
                        obligation.memory_requests, selected.config
                    )
                    validated_scratch.add(payload)

        def warmup_selection(prepared):
            nonlocal default_selection
            if plan in self._selected_configs:
                return obligation.selection
            if prepared is not None:
                return prepared.selection
            if default_selection is None:
                configuration = obligation.configuration
                source = "override" if configuration.pinned is not None else "default"
                default_selection = self._selection(
                    obligation, configuration.default, source
                )
                if self.session._scratch_limit is not None:
                    validated_scratch.add(
                        plan.contract.config_payload(default_selection.config)
                    )
            return default_selection

        validate_scratch(selection)
        self._active_request = request
        if obligation.ready:
            programs = plan.prepared.programs
        else:
            programs = frozenset()
            if not self._warmup_only:
                programs = yield from self._compile(
                    obligation, selection.config, required=True
                )
                yield from self._wait_programs(programs, obligation)
            if self._warmup_only:
                selection = warmup_selection(None)
                obligation.selection = selection
                obligation.cache_pending = False
                obligation.coverage = {}
                programs = frozenset()
                self._direct_compilation()
            if obligation.cache_pending:
                with self._timing.span("cache_save"):
                    cache = self.session._selection_cache()
                    cache.deferred = True
                    cache.save(
                        obligation.key,
                        assignment=selection.assignment,
                        config=plan.contract.config_payload(selection.config),
                        coverage=obligation.coverage,
                        programs=programs,
                    )
            self._save_warm_declaration(obligation, selection)
        for item in obligation.requests:
            self._active_request = item
            item_plan = item.plan
            prepared = item_plan.prepared
            dependencies = frozenset(
                program
                for name in item.dependencies
                for program in self._dependency_programs[name]
            )
            if self._warmup_only:
                selection = warmup_selection(prepared)
            validate_scratch(selection)
            if prepared is None or prepared.selection != selection:
                alias = _Obligation(item, obligation.configuration, selection=selection)
                if not self._alias_shared(alias):
                    if item.collective is not None:
                        yield item.collective
                    if self._warmup_only:
                        selection = warmup_selection(prepared)
                        validate_scratch(selection)
                    if prepared is None or prepared.selection != selection:
                        self._phase = (
                            ("warming heuristics" if self._warmup_only else "priming")
                            if self.session.prime
                            else "materializing"
                        )
                        if self._warmup_only:
                            self._direct_compilation()
                            with _plan_scope(item_plan):
                                item_plan._memory_requirements(
                                    selection.config, self.session.device
                                )
                            expected = set(dependencies)
                            try:
                                with self._timing.span(
                                    "materialize_prime"
                                    if self.session.prime
                                    else "materialize_bind"
                                ):
                                    state, call, guard, retained = self._instantiate(
                                        item,
                                        selection,
                                        item.prepare_call,
                                        expected,
                                        compile_directly=True,
                                        prime=self.session.prime,
                                    )
                            finally:
                                self._all_programs.update(expected)
                            expected = frozenset(expected)
                        else:
                            expected = programs | dependencies
                            state, call, guard, retained = self._call(
                                obligation,
                                selection,
                                item.prepare_call,
                                request=item,
                                prime=self.session.prime,
                            )
                        self._publish(
                            item,
                            selection,
                            state,
                            call,
                            retained,
                            expected,
                        )
                        self._temporaries.remove(guard.finish)
                        guard.restore()
                        del call, guard
                        yield "gpu"
            if obligation.collective_record is not None:
                item_plan.prepared.collective_tuning = obligation.collective_record
            selection = item_plan.selection
            expected = item_plan.prepared.programs | dependencies
            selections[item.name] = (selection, item_plan.contract)
            self._dependency_programs[item.name] = expected
            self._plans_by_name[item.name] = item_plan
            self._coverage[item.name] = obligation.coverage
            if item.retain_benchmark_call:
                if item.collective is not None:
                    yield item.collective
                yield from self._retain_benchmark(item, selection, expected)
        self._timing.record(
            "request_end",
            request=request.name,
            source=selection.source,
            coverage=obligation.coverage,
        )
        source = plan.selection.source
        self._selection_counts[source] = self._selection_counts.get(source, 0) + 1
        self._completed_requests += 1

    _PLAYOFF_MAX_FINALISTS = 3

    def _shard_playoff_enabled(self) -> bool:
        """Return True when multi-GPU sharded tuning runs a same-GPU playoff on rank 0."""
        return len(self.session._tuning_ranks) > 1 and self.session.shard_playoff

    def _consolidate_playoff(self, playoff_items, *, wave_keys=()):
        """Re-benchmark up to 3 shard champions head-to-head on rank 0."""
        ranks = tuple(self.session._tuning_ranks)
        root_rank = ranks[0]
        is_root = self.session._tuning_rank == root_rank
        batch_key = digest(
            {
                "shard_playoff": (
                    list(wave_keys)
                    if wave_keys
                    else [contribution.key for _, contribution in playoff_items]
                )
            }
        )
        gather_payload = {
            "stopped": bool(self.session._stop.is_set()),
            "entries": [
                {
                    "key": contribution.key,
                    "candidate_index": contribution.candidate_index,
                    "latency_us": (
                        None
                        if contribution.latency_us is None
                        else float(contribution.latency_us)
                    ),
                    "rejected_count": int(contribution.rejected_count),
                    "scratch_nbytes": contribution.scratch_nbytes,
                    "fastest_latency_us": contribution.fastest_latency_us,
                }
                for _, contribution in playoff_items
            ],
        }
        self._phase = "shard playoff"
        gathered = yield CollectiveTuningRequirement(
            batch_key, ranks, "playoff_gather", gather_payload
        )
        if not gathered or any(bool(peer.payload.get("stopped")) for peer in gathered):
            return None
        if all(not peer.payload.get("entries") for peer in gathered):
            return {}
        expected_entry_keys = [entry["key"] for entry in gathered[0].payload["entries"]]
        if [
            contribution.key for _, contribution in playoff_items
        ] != expected_entry_keys or any(
            [entry["key"] for entry in peer.payload["entries"]] != expected_entry_keys
            for peer in gathered[1:]
        ):
            raise ValueError("shard playoff gather key mismatch across ranks")

        playoff_stopped = False
        playoff_error = None
        root_exception = None
        winners_payload = {}
        if is_root:
            saved_active_request = self._active_request
            saved_candidates_prepared = self._candidates_prepared
            try:
                for item_idx, (obligation, contribution) in enumerate(playoff_items):
                    if self.session._stop.is_set():
                        playoff_stopped = True
                        break
                    peer_entries = [
                        peer.payload["entries"][item_idx] for peer in gathered
                    ]
                    total_rejected = sum(
                        int(entry["rejected_count"]) for entry in peer_entries
                    )
                    best_by_candidate = {}
                    fastest_refs = []
                    for entry in peer_entries:
                        fastest_lat = entry.get("fastest_latency_us")
                        if fastest_lat is not None:
                            fastest_refs.append(float(fastest_lat))
                        cand_idx = entry["candidate_index"]
                        if cand_idx is None:
                            continue
                        cand_idx = int(cand_idx)
                        if cand_idx < 0 or cand_idx >= len(obligation.candidates):
                            raise ValueError(
                                "shard playoff candidate index is outside legal catalog"
                            )
                        lat = float(entry["latency_us"])
                        if fastest_lat is None:
                            fastest_refs.append(lat)
                        prev = best_by_candidate.get(cand_idx)
                        if prev is None or lat < prev:
                            best_by_candidate[cand_idx] = lat
                    if not best_by_candidate:
                        raise RuntimeError(
                            f"no launchable candidates across tuning shards for "
                            f"{obligation.request.name}"
                        )
                    finalists = sorted(
                        best_by_candidate.items(),
                        key=lambda pair: (pair[1], pair[0]),
                    )[: self._PLAYOFF_MAX_FINALISTS]
                    if self._scratch_policy(obligation) is not None and len(
                        best_by_candidate
                    ) > len(finalists):
                        all_timed = sorted(
                            (lat, cand_idx)
                            for cand_idx, lat in best_by_candidate.items()
                        )
                        ref_fastest = min(fastest_refs) if fastest_refs else None
                        policy_pos = self._prefer_scratch(
                            obligation, all_timed, ref_fastest
                        )
                        policy_idx = all_timed[policy_pos][1]
                        if policy_idx not in {idx for idx, _ in finalists}:
                            finalists.append(
                                (policy_idx, best_by_candidate[policy_idx])
                            )
                    if len(finalists) == 1:
                        win_idx, win_lat = finalists[0]
                        winners_payload[contribution.key] = {
                            "candidate_index": win_idx,
                            "latency_us": float(win_lat),
                            "rejected_count": total_rejected,
                        }
                        continue

                    self._active_request = obligation.request
                    self._phase = "shard playoff"
                    trials = []
                    compiled_finalists = []
                    try:
                        for cand_idx, _ in finalists:
                            if self.session._stop.is_set():
                                playoff_stopped = True
                                break
                            _, config = obligation.candidates[cand_idx]
                            try:
                                yield from self._compile(
                                    obligation, config, required=False
                                )
                            except Exception as error:
                                logger.warning(
                                    "Shard playoff skipped %s candidate %d compile on rank %d: %s",
                                    obligation.request.name,
                                    cand_idx,
                                    root_rank,
                                    error,
                                )
                                continue
                            compiled_finalists.append(cand_idx)
                        if playoff_stopped:
                            break
                        for cand_idx in compiled_finalists:
                            if self.session._stop.is_set():
                                playoff_stopped = True
                                break
                            assignment, config = obligation.candidates[cand_idx]
                            try:
                                trial = yield from self._trial(
                                    obligation, cand_idx, assignment, config
                                )
                            except (
                                _CandidateLaunchRejected,
                                RuntimeError,
                                LookupError,
                            ) as error:
                                logger.warning(
                                    "Shard playoff skipped %s candidate %d on rank %d: %s",
                                    obligation.request.name,
                                    cand_idx,
                                    root_rank,
                                    error,
                                )
                                continue
                            if trial is None:
                                playoff_stopped = True
                                break
                            trials.append(trial)
                        if playoff_stopped:
                            break
                        if len(trials) >= 2:
                            measurement = yield from self._measure(
                                trials,
                                champion=False,
                                eliminate=False,
                                confirmation_margin=self._confirmation_margin(
                                    obligation
                                ),
                            )
                            if measurement is None:
                                playoff_stopped = True
                                break
                            if self._scratch_policy(obligation) is not None:
                                if measurement.scored_rounds:
                                    most_rounds = max(measurement.scored_rounds)
                                    eligible_positions = [
                                        pos
                                        for pos, rounds_done in enumerate(
                                            measurement.scored_rounds
                                        )
                                        if rounds_done >= most_rounds
                                    ]
                                else:
                                    eligible_positions = list(range(len(trials)))
                                selected_pos = self._prefer_scratch(
                                    obligation,
                                    [
                                        (
                                            float(measurement.latencies_us[pos]),
                                            trials[pos].index,
                                        )
                                        for pos in eligible_positions
                                    ],
                                    None,
                                )
                                best_pos = eligible_positions[selected_pos]
                            else:
                                best_pos = min(
                                    range(len(trials)),
                                    key=lambda pos: (
                                        measurement.latencies_us[pos],
                                        trials[pos].index,
                                    ),
                                )
                            win_idx = trials[best_pos].index
                            win_lat = float(measurement.latencies_us[best_pos])
                            self._timing.record(
                                "shard_playoff",
                                request=obligation.request.name,
                                candidates=[trial.index for trial in trials],
                                latencies_us=[
                                    float(lat) for lat in measurement.latencies_us
                                ],
                                winner=win_idx,
                            )
                        elif len(trials) == 1:
                            win_idx = trials[0].index
                            win_lat = float(best_by_candidate[win_idx])
                        else:
                            win_idx, win_lat = finalists[0]
                        winners_payload[contribution.key] = {
                            "candidate_index": win_idx,
                            "latency_us": float(win_lat),
                            "rejected_count": total_rejected,
                        }
                    finally:
                        closers = [
                            self.session._synchronize,
                            discard_prefetched_cute_objects,
                        ]
                        closers.extend(trial.close for trial in trials)
                        _close_all(closers)
                        self._program_cache.clear()
                        if self.session.reclaim_programs_enabled:
                            evict_unretained(())
            except Exception as error:
                root_exception = error
                playoff_error = f"{type(error).__name__}: {error}"
            finally:
                self._active_request = saved_active_request
                self._candidates_prepared = saved_candidates_prepared

        result_payload = (
            {
                "root": True,
                "stopped": playoff_stopped,
                "error": playoff_error,
                "winners": winners_payload,
            }
            if is_root
            else {}
        )
        self._phase = "consolidating"
        broadcast = yield CollectiveTuningRequirement(
            batch_key, ranks, "playoff_result", result_payload
        )
        if root_exception is not None:
            raise root_exception
        if not broadcast:
            return None
        root_result = next(
            (peer.payload for peer in broadcast if peer.payload.get("root")),
            None,
        )
        if root_result is None:
            raise ValueError("shard playoff broadcast missing root result payload")
        if root_result.get("error"):
            raise RuntimeError(
                f"shard playoff failed on rank {root_rank}: {root_result['error']}"
            )
        if root_result.get("stopped"):
            return None
        winners = root_result["winners"]
        resolved = {}
        for obligation, contribution in playoff_items:
            info = winners[contribution.key]
            win_idx = int(info["candidate_index"])
            if win_idx < 0 or win_idx >= len(obligation.candidates):
                raise ValueError("shard playoff winner index is outside legal catalog")
            assignment, _ = obligation.candidates[win_idx]
            resolved[contribution.key] = TuningRequirement(
                contribution.key,
                ranks,
                FrozenMapping(assignment),
                float(info["latency_us"]),
                win_idx,
                rejected_count=int(info["rejected_count"]),
            )
        return resolved

    def _consolidate(self, pending, selections, wave_keys=()):
        playoff_enabled = self._shard_playoff_enabled()
        if not pending and not (playoff_enabled and wave_keys):
            return
        playoff_winners = None
        playoff_stopped = False
        playoff_keys = set()
        if playoff_enabled:
            playoff_items = list(pending)
            if playoff_items or wave_keys:
                playoff_winners = yield from self._consolidate_playoff(
                    playoff_items, wave_keys=wave_keys
                )
                playoff_keys = {item[1].key for item in playoff_items}
                if playoff_winners is None:
                    playoff_stopped = True
        passthrough = [item for item in pending if item[1].key not in playoff_keys]
        by_key = {}
        if passthrough:
            contributions = tuple(item[1] for item in passthrough)
            self._phase = "consolidating"
            received = yield _TuningBatch(contributions)
            for contribution in received:
                by_key.setdefault(contribution.key, []).append(contribution)
        for obligation, contribution in pending:
            configuration = obligation.configuration
            if self.session._stop.is_set() or (
                playoff_stopped and contribution.key in playoff_keys
            ):
                obligation.selection = self._selection(
                    obligation, configuration.default, "default"
                )
            else:
                if playoff_winners is not None and contribution.key in playoff_winners:
                    winner = playoff_winners[contribution.key]
                else:
                    (winner,) = by_key[contribution.key]
                configuration.space.validate(winner.assignment)
                config = obligation.request.plan.contract._lower(
                    configuration.query,
                    configuration.device,
                    winner.assignment,
                )
                obligation.selection = self._selection(
                    obligation, config, "tuned", winner.assignment
                )
                obligation.coverage["measured_count"] = (
                    len(obligation.candidates) - winner.rejected_count
                )
                obligation.cache_pending = winner.rejected_count == 0
            self._timing.record("request_resume", request=obligation.request.name)
            yield from self._install_obligation(obligation, selections)
        pending.clear()

    def _run(self):
        if not self.requests:
            return PreparationResult(plans={})
        if (
            self.session.state != "FROZEN"
            and not self._warmup_only
            and len(self.session._tuning_ranks) > 1
            and not self.session._tuning_cache_synchronized
        ):
            cache = self.session._selection_cache()
            digest_snapshots = yield TuningCacheRequirement(
                self.session._tuning_ranks,
                cache.identity,
                {},
                digest=cache.snapshot_digest(),
            )
            if digest_snapshots:
                if cache.reconcile_if_matching_digests(digest_snapshots):
                    self.session._tuning_cache_synchronized = True
                else:
                    snapshots = yield TuningCacheRequirement(
                        self.session._tuning_ranks,
                        cache.identity,
                        cache.records,
                    )
                    if snapshots:
                        cache.reconcile(snapshots)
                        self.session._tuning_cache_synchronized = True
        if self.session.state == "FROZEN":
            requests, composites = self._expand()
            groups = _coalesce_requests(requests)
            self._total_requests = len(groups)
            for request in requests:
                plan = request.plan
                if self.session._scratch_limit is not None:
                    self._validate_retained_scratch(
                        _Obligation(request, None), plan.prepared
                    )
                self._plans_by_name[request.name] = plan
                if request.retain_benchmark_call:
                    if request.collective is not None:
                        yield request.collective
                    yield from self._retain_benchmark(
                        request, plan.selection, plan.prepared.programs
                    )
            for name, (request, children) in composites.items():
                self._plans_by_name[name] = request.plan
            for group in groups:
                source = group[0].plan.selection.source
                self._selection_counts[source] = (
                    self._selection_counts.get(source, 0) + 1
                )
            self._completed_requests = self._total_requests
            result = PreparationResult(
                plans=self._plans_by_name,
                benchmark_calls=self._benchmark_calls,
                benchmark_closers=self._benchmark_closers,
            )
            self._benchmark_closers = []
            closers, self._temporaries = self._temporaries, []
            _close_all(reversed(closers))
            return result
        requests, composites = self._expand()
        groups = _coalesce_requests(requests)
        self._total_requests = len(groups)
        obligations = yield from self._configure(groups)
        dependencies = {name for request in requests for name in request.dependencies}
        terminal_collectives = [
            obligation
            for obligation in obligations
            if obligation.request.collective is not None
            and not any(item.name in dependencies for item in obligation.requests)
        ]
        terminal_ids = {id(item) for item in terminal_collectives}
        from ._collective import calibration_order

        terminal_collectives = calibration_order(terminal_collectives)
        obligations = [
            item for item in obligations if id(item) not in terminal_ids
        ] + terminal_collectives
        selections = self._selections = {}
        self._pipeline = tuple(
            item for item in obligations if not item.ready and item.selection is None
        )
        yield from self._pump_pipeline(None)
        pending = []
        pending_names = set()
        wave_keys = []
        wave_names = set()
        playoff_enabled = self._shard_playoff_enabled()
        batch_collectives_done = False
        for obligation in obligations:
            request = obligation.request
            plan = request.plan
            obligation_deps = {
                dep for item in obligation.requests for dep in item.dependencies
            }
            if (
                pending_names.intersection(obligation_deps)
                or (pending and request.collective is not None)
                or wave_names.intersection(obligation_deps)
                or (wave_keys and request.collective is not None)
            ):
                yield from self._consolidate(pending, selections, wave_keys)
                pending_names.clear()
                wave_keys.clear()
                wave_names.clear()
            if (
                playoff_enabled
                and self.autotune
                and not self.session.cache_only
                and not obligation.warm_shortcut
                and all(
                    item.collective is None and item.plan.override is None
                    for item in obligation.requests
                )
                and any(
                    item.plan not in self._selected_configs
                    for item in obligation.requests
                )
            ):
                wave_keys.append(
                    tuple(sorted(item.name for item in obligation.requests))
                )
                wave_names.update(item.name for item in obligation.requests)
            self._active_request = request
            if not batch_collectives_done and id(obligation) in terminal_ids:
                batch_collectives_done = True
                from ._collective import batch_select_cached

                yield from batch_select_cached(self, terminal_collectives, selections)
            self._phase = "selecting"
            self._batch_index = self._batch_candidates = 0
            self._candidate_sharded = False
            self._timing.record(
                "request_begin",
                request=request.name,
                component=plan.component_id,
                candidates=len(obligation.candidates),
                ready=obligation.ready,
                query=obligation.configuration.encoded_query.to_dict(),
                bindings=len(obligation.requests),
            )
            self._global_candidate_count = self._candidate_count = len(
                obligation.candidates
            )
            self._candidates_prepared = self._completed_rounds = self._active_count = 0
            self._total_rounds = 0
            self._latest_round_us = ()
            if obligation.ready:
                from ._collective import validate_retained_calibration

                validate_retained_calibration(obligation)
                selection = obligation.selection
                programs = plan.prepared.programs
                obligation.programs[plan.contract.config_payload(selection.config)] = (
                    programs
                )
            else:
                if self._warmup_only:
                    configuration = obligation.configuration
                    source = (
                        "override" if configuration.pinned is not None else "default"
                    )
                    obligation.selection = self._selection(
                        obligation, configuration.default, source
                    )
                completed_before_selection = self._benchmarked + self._restored
                if obligation.selection is None:
                    yield from self._describe_candidates(obligation)
                    self._phase = "selecting"
                    if request.collective is not None:
                        from ._collective import select

                        obligation.selection = yield from select(
                            self, obligation, selections
                        )
                    else:
                        self._lookup(obligation, selections)
                if obligation.selection is not None and obligation.planned_candidates:
                    completed_during_selection = (
                        self._benchmarked + self._restored - completed_before_selection
                    )
                    self._total_candidates -= (
                        obligation.planned_candidates - completed_during_selection
                    )
                    obligation.planned_candidates = 0
                if obligation.selection is None:
                    if self.session.cache_only:
                        raise LookupError(f"no completed selection for {request.name}")
                    if not self.session._stop.is_set() and self.autotune:
                        result = yield from self._race(obligation)
                        if isinstance(result, TuningRequirement):
                            pending.append((obligation, result))
                            pending_names.update(
                                item.name for item in obligation.requests
                            )
                            self._timing.record("local_race_end", request=request.name)
                            continue
                        obligation.selection = result
                    if obligation.selection is None:
                        obligation.selection = self._selection(
                            obligation, obligation.configuration.default, "default"
                        )
            yield from self._install_obligation(obligation, selections)
        yield from self._consolidate(pending, selections, wave_keys)
        pending_names.clear()
        wave_keys.clear()
        wave_names.clear()
        if self.session._cache is not None:
            with self._timing.span("cache_save"):
                self.session._cache.flush()
        for name, (request, children) in composites.items():
            plan = request.plan
            child_plans = {count: child.plan for count, child in children.items()}
            if (
                plan.prepared is not None
                and all(child.prepared is not None for child in child_plans.values())
                and plan.prepared.variants is not None
                and all(
                    plan.prepared.variants[count] is child
                    for count, child in child_plans.items()
                )
                and not any(child in self._new_plans for child in child_plans.values())
            ):
                self._plans_by_name[name] = plan
                continue
            states = {
                count: child.prepared.state for count, child in child_plans.items()
            }
            programs = frozenset(
                program
                for child in child_plans.values()
                for program in child.prepared.programs
            )
            state = plan._assemble(states, self.session.device)
            self._publish(
                request, None, state, None, None, programs, variants=plan.variants
            )
            yield "metadata"
        self._release_race_resources()
        self._phase = "finishing"
        summary = yield from self.session._drain()
        if summary is not None:
            self._compilations = summary.cute_compilations + summary.triton_compilations
        from b12x._lib.program_cache import evict_unretained

        keep = self._retained_programs()
        self.session._synchronize()
        self._program_cache.clear()
        if self.session.reclaim_programs_enabled:
            evict_unretained(keep)
        result = PreparationResult(
            plans=self._plans_by_name,
            coverage=self._coverage,
            benchmark_calls=self._benchmark_calls,
            benchmark_closers=self._benchmark_closers,
            cache_hits=self._cache_hits,
            benchmarked_candidates=self._benchmarked,
            restored_candidates=self._restored,
            rejected_candidates=self._rejected,
            elapsed_seconds=time.monotonic() - self._started,
            compilation=summary,
            overlapped_benchmark_samples=self._overlaps,
            program_counts={
                dialect: sum(
                    program.dialect == dialect for program in self._all_programs
                )
                for dialect in ("cute", "triton")
            },
        )
        self._benchmark_closers = []
        closers, self._temporaries = self._temporaries, []
        _close_all(reversed(closers))
        del closers
        if self._benchmarked and self.session.reclaim_programs_enabled:
            # Losing candidates were launched: their executables are now
            # unreferenced and their local memory growth is undone.
            from b12x._lib.program_cache import reclaim_device_memory

            self.session._synchronize()
            with self.session._gpu_scope():
                reclaim_device_memory(keep, stack_limit=self._stack_limit)
        return result

    def _expand(self):
        return _expand_requests(self.requests)


_LAZY_SESSIONS: dict[object, PreparationSession] = {}


def prepare_default(request):
    """Prepare one request with its default configuration, outside any driver.

    Allowed while no session is frozen and no stream is capturing. The
    request's own prepare call primes the state, so families whose state
    depends on the caller's storage (a KV cache, a pool) materialize it for
    that storage. Returns the plan's prepared payload.
    """
    from b12x._lib.runtime_control import kernel_resolution_frozen

    plan = request.plan
    name = plan.component_id
    if kernel_resolution_frozen():
        raise RuntimeError(
            f"{name} plan is not prepared and kernel resolution is frozen"
        )
    try:
        import torch

        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
    except Exception:
        capturing = False
    if capturing:
        raise RuntimeError(
            f"{name} plan {request.name!r} is not prepared; a shape used under CUDA "
            "graph capture must be declared and prepared before the capture"
        )
    first = plan if isinstance(plan, Plan) else next(iter(plan.variants.values()))
    device = (
        first._device
        if first._device is not None
        else getattr(first.query, "device", None)
    )
    detected = detect_device(device)
    session = _LAZY_SESSIONS.get(detected.ordinal)
    if session is None or session.state == "CLOSED" or session._job is not None:
        # Compiles in this process: a first-use default is a JIT kernel, not a
        # startup pass with compiler workers. Keep compiled programs so lazy
        # preparation after CUDA graph capture cannot unload captured kernels.
        session = PreparationSession(
            device=detected,
            autotune=False,
            compile_workers=0,
            reclaim_programs=False,
        )
        _LAZY_SESSIONS[detected.ordinal] = session
    session.prepare((request,), autotune=False)
    return plan._prepared


@lru_cache(maxsize=256)
def _warn_unprepared_declaration(key, component_id, query_type, dimensions):
    shape = f" ({dimensions})" if dimensions else ""
    logger.warning(
        "%s: %s%s was not prepared before its first use; preparing its default "
        "configuration. Repeated matching declarations are logged at DEBUG.",
        component_id,
        query_type,
        shape,
    )


def _prepare_default(plan):
    """Materialize an unprepared plan with its default configuration, without priming.

    This is the path a plan takes when it is bound or run without having been
    prepared: the heuristic configuration, its scratch, and kernels that
    compile on first use. Warnings identify distinct declarations; layer-local
    plan handles and complete queries remain available at DEBUG.
    """
    if isinstance(plan, _CompositePlan):
        query_type, query = type(plan).__name__, plan.capacity_metadata
    else:
        query_type = type(plan.query).__name__
        query = plan.contract.encode_query(plan.query)
    fields = [
        (name, value)
        for name, value in query.items()
        if type(value) in (int, float, str)
        or isinstance(value, (tuple, list))
        and len(value) <= 8
        and all(type(item) is int for item in value)
    ]
    fields.sort(key=lambda item: not item[0].startswith(("max_", "planned_")))
    dimensions = ", ".join(f"{name}={value}" for name, value in fields[:8])
    if len(fields) > 8:
        dimensions += ", ..."
    _warn_unprepared_declaration(
        _declaration_key(plan),
        plan.component_id,
        query_type,
        dimensions,
    )
    logger.debug(
        "%s: unprepared plan %s#%s: %r",
        plan.component_id,
        query_type,
        plan.handle,
        query,
    )

    def noop(state):
        return PreparedCall(run=lambda: None)

    if isinstance(plan, _CompositePlan):
        request = plan.request(
            name=f"default:{plan.handle}",
            prepare_calls={count: noop for count in plan.token_counts},
        )
    else:
        request = plan.request(name=f"default:{plan.handle}", prepare_call=noop)
    return prepare_default(request)


_set_lazy_preparer(_prepare_default)
