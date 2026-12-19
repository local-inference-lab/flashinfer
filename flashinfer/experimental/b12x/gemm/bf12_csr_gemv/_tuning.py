"""Configuration contract for BF12 + CSR GEMV preparation."""

from __future__ import annotations

from dataclasses import dataclass, field

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)

from ._weight import (
    BF12_CHUNK_K,
    BF12_LUT_SIZE,
    BF12_MAX_K,
    BF12_OUTLIER_CODE,
    BF12_TILE_N,
    MAX_SINGLE_LAUNCH_M as _MAX_SINGLE_LAUNCH_M,
    VALID_SCHEDULES as _VALID_SCHEDULES,
    select_schedule as _default_schedule,
)

_VALID_OUTPUT_DTYPES = frozenset(("bfloat16", "float32"))


@dataclass(frozen=True, kw_only=True)
class BF12CSRGemvQuery:
    max_rows: int
    in_features: int
    out_features: int
    output_dtype: str = "bfloat16"
    exp_lut: tuple[int, ...] | None = None
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )
        if self.exp_lut is not None and not isinstance(self.exp_lut, tuple):
            object.__setattr__(self, "exp_lut", tuple(int(v) for v in self.exp_lut))


@dataclass(frozen=True, kw_only=True)
class BF12CSRGemvConfig:
    warps_per_n: int
    n_groups: int
    smem_m_tiles: int

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "BF12CSRGemvConfig":
        expected = {"warps_per_n", "n_groups", "smem_m_tiles"}
        if set(payload) != expected:
            raise ValueError(
                "BF12 + CSR GEMV configs require warps_per_n, n_groups, and smem_m_tiles"
            )
        return cls(
            warps_per_n=int(payload["warps_per_n"]),
            n_groups=int(payload["n_groups"]),
            smem_m_tiles=int(payload["smem_m_tiles"]),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "warps_per_n": self.warps_per_n,
            "n_groups": self.n_groups,
            "smem_m_tiles": self.smem_m_tiles,
        }


def _encode_query(query: BF12CSRGemvQuery) -> dict[str, object]:
    return {
        name: getattr(query, name) for name in BF12CSRGemvQuery.__dataclass_fields__
    }


def _default_config(
    query: BF12CSRGemvQuery,
    _device: DeviceIdentity | None,
) -> BF12CSRGemvConfig:
    wpn, ng, smt = _default_schedule(query.max_rows)
    return BF12CSRGemvConfig(
        warps_per_n=wpn,
        n_groups=ng,
        smem_m_tiles=smt,
    )


def _validate_query(
    query: BF12CSRGemvQuery,
    _device: DeviceIdentity | None,
) -> None:
    if not isinstance(query, BF12CSRGemvQuery):
        raise TypeError("query must be BF12CSRGemvQuery")
    if query.output_dtype not in _VALID_OUTPUT_DTYPES:
        raise ValueError(
            f"BF12 + CSR GEMV output_dtype must be bfloat16 or float32, got {query.output_dtype!r}"
        )
    if not 0 < query.max_rows < (1 << 31):
        raise ValueError("max_rows must be positive and fit Int32")
    if query.out_features <= 0 or query.out_features % BF12_TILE_N != 0:
        raise ValueError(
            f"out_features must be positive and divisible by {BF12_TILE_N}, "
            f"got {query.out_features}"
        )
    if (
        query.in_features <= 0
        or query.in_features % BF12_CHUNK_K != 0
        or query.in_features > BF12_MAX_K
    ):
        raise ValueError(
            f"in_features must be positive, divisible by {BF12_CHUNK_K}, "
            f"and <= {BF12_MAX_K}, got {query.in_features}"
        )
    if query.exp_lut is not None:
        if len(query.exp_lut) != BF12_LUT_SIZE:
            raise ValueError(
                f"exp_lut must have length {BF12_LUT_SIZE}, got {len(query.exp_lut)}"
            )
        if any(not 0 <= int(v) <= 255 for v in query.exp_lut):
            raise ValueError("exp_lut entries must lie in [0, 255]")
        if int(query.exp_lut[BF12_OUTLIER_CODE]) != 0:
            raise ValueError(
                f"exp_lut[{BF12_OUTLIER_CODE}] must be 0, got {query.exp_lut[BF12_OUTLIER_CODE]}"
            )


def _validate_config(
    query: BF12CSRGemvQuery,
    config: BF12CSRGemvConfig,
    _device: DeviceIdentity | None,
) -> None:
    del query
    if not isinstance(config, BF12CSRGemvConfig):
        raise TypeError("config must be BF12CSRGemvConfig")
    if config.warps_per_n <= 0 or config.n_groups <= 0 or config.smem_m_tiles <= 0:
        raise ValueError("BF12 + CSR GEMV config parameters must be positive")
    if config.warps_per_n * config.n_groups > 32:
        raise ValueError("warps_per_n * n_groups must be <= 32")


def _tuning_parameters(query: BF12CSRGemvQuery, _device: DeviceIdentity | None):
    default_tuple = _default_schedule(query.max_rows)

    def _is_valid_schedule(choice) -> bool:
        return (
            choice["warps_per_n"],
            choice["n_groups"],
            choice["smem_m_tiles"],
        ) in _VALID_SCHEDULES

    def _is_efficient(choice) -> bool:
        return (
            choice["warps_per_n"],
            choice["n_groups"],
            choice["smem_m_tiles"],
        ) == default_tuple

    return ParameterSpace.create(
        TUNING.knobs,
        predicates=(_is_valid_schedule,),
        efficiency_predicates=(_is_efficient,),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.bf12_csr_gemv",
    query_schema_version=22,
    config_schema_version=22,
    query_fields=frozenset(BF12CSRGemvQuery.__dataclass_fields__),
    config_fields=frozenset(BF12CSRGemvConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=BF12CSRGemvConfig.to_dict,
    decode_config=BF12CSRGemvConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    candidate_contract_version=1,
    knobs=(
        Knob(
            name="warps_per_n",
            values=(1, 2, 3, 8, 24),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="n_groups",
            values=(1, 4, 6),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="smem_m_tiles",
            values=(1, 2, 4),
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=_tuning_parameters,
)

__all__ = [
    "BF12CSRGemvConfig",
    "BF12CSRGemvQuery",
    "TUNING",
]
