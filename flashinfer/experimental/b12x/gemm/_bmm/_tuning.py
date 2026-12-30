"""Host execution and tuning contract for native rowwise-MXFP8 BMM."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from b12x._lib.utils.l2 import (
    DEFAULT_SM121_L2_CACHE_BYTES,
    l2_working_set_threshold_bytes,
    resolve_l2_cache_bytes,
)
from b12x.gemm._shared._mxfp8_bmm_policy import (
    ALL_SCHEDULES,
    PREFILL_MIN_M,
    SCHEDULE_SPECS,
    can_implement_geometry,
    default_schedule,
    schedule_is_legal,
    schedule_tile_count,
    supports_ptx92_e4m3_to_bf16,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import AutotuneEffort, capture_autotune_effort

_supports_ptx92_e4m3_to_bf16 = supports_ptx92_e4m3_to_bf16
_TINY_RACE_MIN_M = 32
_SM121_COMPUTE_CAPABILITY = (12, 1)
_SM121_TINY_MULTI_TILE_MIN_M = 33
_SM121_SINGLE_TILE_128_MAX_M = 128
_SM121_TWO_TILE_128_TAIL_MAX_M = 192
_SM121_ROW_TILE_128_L2_CAP_BYTES = l2_working_set_threshold_bytes(
    DEFAULT_SM121_L2_CACHE_BYTES
)


@dataclass(frozen=True, kw_only=True)
class BmmQuery:
    batch: int
    max_rows: int
    in_features: int
    out_features: int
    b_major: str
    sf_axis: str
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )


@dataclass(frozen=True, kw_only=True)
class BmmConfig:
    backend: str = "cutedsl"
    schedule: str = "tiny"

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> BmmConfig:
        if set(payload) != {"backend", "schedule"}:
            raise ValueError("BMM configs require exactly backend and schedule")
        backend = payload["backend"]
        schedule = payload["schedule"]
        if not isinstance(backend, str) or not isinstance(schedule, str):
            raise ValueError("BMM config backend and schedule must be strings")
        return cls(backend=backend, schedule=schedule)

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "schedule": self.schedule,
        }


def _encode_query(query: BmmQuery) -> dict[str, object]:
    return {name: getattr(query, name) for name in BmmQuery.__dataclass_fields__}


def _device_identity(device: DeviceIdentity | None) -> DeviceIdentity | None:
    if device is None:
        return None
    return getattr(device, "identity", device)


def _device_sm_count(device: DeviceIdentity | None) -> int | None:
    identity = _device_identity(device)
    raw = None if identity is None else getattr(identity, "sm_count", None)
    return raw if type(raw) is int and raw > 0 else None


def _is_sm121(device: DeviceIdentity | None) -> bool:
    identity = _device_identity(device)
    return (
        identity is not None
        and getattr(identity, "compute_capability", None) == _SM121_COMPUTE_CAPABILITY
    )


def _row_tile_128_working_set_bytes(
    *, groups: int, in_features: int, out_features: int
) -> int:
    # One M=128 row tile across all groups touches BF16 A [G, 128, K],
    # FP8 B [G, K, N], and BF16 C [G, 128, N].
    return int(groups) * (
        256 * (int(in_features) + int(out_features))
        + int(in_features) * int(out_features)
    )


def _default_schedule(
    query: BmmQuery,
    device: DeviceIdentity | None,
    *,
    ptx92_supported: bool,
) -> str:
    base = default_schedule(
        b_major=query.b_major,
        groups=query.batch,
        m=query.max_rows,
        n=query.out_features,
        k=query.in_features,
        ptx92_supported=ptx92_supported,
    )
    if not ptx92_supported or not _is_sm121(device):
        return base
    sms = _device_sm_count(device)
    if sms is None:
        return base
    m = int(query.max_rows)
    # For 33 <= M <= 63, tiny (tile_m=32) launches two M-tiles and reads B
    # twice without native PTX 9.2 FP8->BF16 conversion; prefill_64x128 covers
    # all rows in one M-tile once a full wave fills active SMs.
    if _SM121_TINY_MULTI_TILE_MIN_M <= m < PREFILL_MIN_M:
        tiles_64 = schedule_tile_count(
            groups=query.batch,
            m=m,
            n=query.out_features,
            schedule="prefill_64x128",
        )
        if tiles_64 >= sms:
            return "prefill_64x128"
        return base
    # For 65 <= M <= 128, prefill_64x128 launches two M-tiles (two B passes),
    # while prefill_128x128 covers all rows in one M-tile with evict-first B
    # loads once a full wave fills active SMs.
    if PREFILL_MIN_M < m <= _SM121_SINGLE_TILE_128_MAX_M:
        tiles_128 = schedule_tile_count(
            groups=query.batch,
            m=m,
            n=query.out_features,
            schedule="prefill_128x128",
        )
        if tiles_128 >= sms:
            return "prefill_128x128"
        return base
    # For M >= 129, prefill_64x128 (128 threads, ~34 KiB SMEM -> 2 CTAs/SM on
    # SM121 100 KiB SMEM) avoids 25-50% padded rows in 129 <= M <= 192 and
    # keeps per-row-tile traffic inside two-thirds of SM121 L2 (16 MiB on
    # 24 MiB GB10) when a 128-row tile across all groups reaches that cap.
    row_tile_128_l2_cap_bytes = l2_working_set_threshold_bytes(
        resolve_l2_cache_bytes(device, compute_capability=_SM121_COMPUTE_CAPABILITY)
    )
    if m > _SM121_SINGLE_TILE_128_MAX_M and (
        m <= _SM121_TWO_TILE_128_TAIL_MAX_M
        or _row_tile_128_working_set_bytes(
            groups=query.batch,
            in_features=query.in_features,
            out_features=query.out_features,
        )
        >= row_tile_128_l2_cap_bytes
    ):
        return "prefill_64x128"
    return base


def validate_query(query: BmmQuery) -> None:
    if not isinstance(query, BmmQuery):
        raise TypeError("query must be BmmQuery")
    if (
        not isinstance(query.b_major, str)
        or query.b_major not in ("k", "n")
        or query.sf_axis != query.b_major
    ):
        raise ValueError(
            "BMM plan requires canonical lowercase b_major and matching sf_axis ('k' or 'n')"
        )
    if not can_implement_geometry(
        batch=query.batch,
        max_m=query.max_rows,
        n=query.out_features,
        k=query.in_features,
        b_major=query.b_major,
        sf_axis=query.sf_axis,
    ):
        raise ValueError("BMM plan requires a supported BF16 x MXFP8 geometry")


def _validate_query(query: BmmQuery, _device: DeviceIdentity | None) -> None:
    validate_query(query)


def _validate_config(
    query: BmmQuery,
    config: BmmConfig,
    _device: DeviceIdentity | None,
) -> None:
    if not isinstance(config, BmmConfig):
        raise TypeError("config must be BmmConfig")
    if config.backend != "cutedsl":
        raise ValueError(f"unsupported gemm.bmm backend {config.backend!r}")
    if config.schedule not in SCHEDULE_SPECS:
        raise ValueError(f"unsupported gemm.bmm schedule {config.schedule!r}")
    ptx92 = _supports_ptx92_e4m3_to_bf16()
    if not schedule_is_legal(
        n=query.out_features,
        k=query.in_features,
        schedule=config.schedule,
        ptx92_supported=ptx92,
    ):
        if SCHEDULE_SPECS[config.schedule].variant == "prefill" and not ptx92:
            raise ValueError(
                f"gemm.bmm schedule {config.schedule!r} requires PTX 9.2 (CUDA/NVRTC >= 13.2)"
            )
        raise ValueError(
            f"gemm.bmm schedule {config.schedule!r} is incompatible with "
            f"N={query.out_features}, K={query.in_features}"
        )


def _default_config(
    query: BmmQuery,
    device: DeviceIdentity | None,
) -> BmmConfig:
    return BmmConfig(
        backend="cutedsl",
        schedule=_default_schedule(
            query,
            device,
            ptx92_supported=_supports_ptx92_e4m3_to_bf16(),
        ),
    )


def _tuning_parameters(
    query: BmmQuery,
    device: DeviceIdentity | None,
) -> ParameterSpace:
    ptx92 = _supports_ptx92_e4m3_to_bf16()
    legal_schedules = ALL_SCHEDULES if ptx92 else ("tiny",)
    default_sched = _default_schedule(
        query,
        device,
        ptx92_supported=ptx92,
    )
    sms = _device_sm_count(device)
    m = int(query.max_rows)

    def _schedule_is_valid(choice: Mapping[str, object]) -> bool:
        return schedule_is_legal(
            n=query.out_features,
            k=query.in_features,
            schedule=str(choice["schedule"]),
            ptx92_supported=ptx92,
        )

    def _schedule_is_efficient(choice: Mapping[str, object]) -> bool:
        sched = str(choice["schedule"])
        if sched == default_sched:
            return True
        if not ptx92:
            return sched == "tiny"
        if m < _TINY_RACE_MIN_M:
            return sched == "tiny"
        if sched == "tiny":
            return m < PREFILL_MIN_M
        if sched == "prefill_64x128":
            return True
        # prefill_128x128 and prefill_128x256 use m_warps=2 (warp_m=64);
        # at M <= 64 the second M-warp computes only zero-padded rows.
        if m <= PREFILL_MIN_M:
            return False
        tiles = schedule_tile_count(
            groups=query.batch,
            m=m,
            n=query.out_features,
            schedule=sched,
        )
        if sms is None:
            return True
        half_wave = (sms + 1) // 2
        return tiles >= half_wave

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": ("cutedsl",),
            "schedule": legal_schedules,
        },
        predicates=(_schedule_is_valid,),
        efficiency_predicates=(_schedule_is_efficient,),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.bmm",
    query_schema_version=23,
    config_schema_version=23,
    query_fields=frozenset(BmmQuery.__dataclass_fields__),
    config_fields=frozenset(BmmConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=BmmConfig.to_dict,
    decode_config=BmmConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    candidate_contract_version=2,
    knobs=(
        Knob(
            name="backend",
            values=("cutedsl",),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="schedule",
            values=ALL_SCHEDULES,
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=_tuning_parameters,
)

__all__ = [
    "ALL_SCHEDULES",
    "BmmConfig",
    "BmmQuery",
    "TUNING",
    "validate_query",
]
