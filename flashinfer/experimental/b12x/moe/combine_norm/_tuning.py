# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Geometry and tuning contract for prepared SM120/SM121 fused MoE combine + residual + RMSNorm."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from b12x.preparation._efficiency import AutotuneEffort, capture_autotune_effort
from b12x.preparation.tuning import (
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation.types import DeviceIdentity, FrozenMapping

COMBINE_NORM_WARP_CHOICES = (4, 8, 16, 32)
_DEFAULT_NUM_WARPS = 8
_VALID_AUTOTUNE_EFFORTS = frozenset(effort.value for effort in AutotuneEffort)


def _supports_pdl(device: DeviceIdentity | None) -> bool:
    return device is None or device.compute_capability[0] >= 9


@dataclass(frozen=True, kw_only=True)
class FusedMoeCombineNormQuery:
    hidden_size: int
    top_k: int
    max_rows: int | None = None
    has_shared_expert: bool = False
    has_residual: bool = False
    norm_dtype: str | None = "fp32"
    norm_weight_dtype: str = "bfloat16"
    use_pdl: bool = True
    fast_math: bool = False
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        if (
            isinstance(self.hidden_size, bool)
            or not isinstance(self.hidden_size, int)
            or not 0 < self.hidden_size <= 16384
        ):
            raise ValueError("hidden_size must be an int in 1..16384")
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or not 2 <= self.top_k <= 16
        ):
            raise ValueError("top_k must be an int in 2..16")
        if self.max_rows is not None and (
            type(self.max_rows) is not int or self.max_rows <= 0
        ):
            raise ValueError("max_rows must be None or a positive int")
        if self.norm_dtype not in (None, "fp32", "fp64"):
            raise ValueError("norm_dtype must be None, 'fp32', or 'fp64'")
        if self.norm_weight_dtype not in ("bfloat16", "float32"):
            raise ValueError("norm_weight_dtype must be 'bfloat16' or 'float32'")
        if self.norm_dtype is None and self.norm_weight_dtype != "bfloat16":
            raise ValueError(
                "norm_weight_dtype must be 'bfloat16' when norm_dtype is None"
            )
        for name in ("has_shared_expert", "has_residual", "use_pdl", "fast_math"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool")
        if (
            not isinstance(self.autotune_effort, str)
            or self.autotune_effort not in _VALID_AUTOTUNE_EFFORTS
        ):
            raise ValueError(
                f"unsupported combine_norm autotune_effort: {self.autotune_effort!r}"
            )
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )


@dataclass(frozen=True, kw_only=True)
class FusedMoeCombineNormConfig:
    num_warps: int = _DEFAULT_NUM_WARPS
    use_pdl: bool = True

    def __post_init__(self) -> None:
        if (
            type(self.num_warps) is not int
            or self.num_warps not in COMBINE_NORM_WARP_CHOICES
        ):
            raise ValueError(
                f"combine_norm num_warps must be one of {COMBINE_NORM_WARP_CHOICES}, "
                f"got {self.num_warps!r}"
            )
        if type(self.use_pdl) is not bool:
            raise TypeError("combine_norm use_pdl must be a bool")

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> FusedMoeCombineNormConfig:
        expected = frozenset(("num_warps", "use_pdl"))
        if set(payload.keys()) != expected:
            raise ValueError(
                "combine_norm configs require exactly num_warps and use_pdl"
            )
        return cls(num_warps=payload["num_warps"], use_pdl=payload["use_pdl"])


def _validate_query(
    query: FusedMoeCombineNormQuery,
    device: DeviceIdentity | None,
) -> None:
    del device
    if not isinstance(query, FusedMoeCombineNormQuery):
        raise TypeError("query must be FusedMoeCombineNormQuery")
    if query.max_rows is not None and (
        type(query.max_rows) is not int or query.max_rows <= 0
    ):
        raise ValueError("max_rows must be None or a positive int")
    if (
        not isinstance(query.autotune_effort, str)
        or query.autotune_effort not in _VALID_AUTOTUNE_EFFORTS
    ):
        raise ValueError(
            f"unsupported combine_norm autotune_effort: {query.autotune_effort!r}"
        )


def _default_config(
    query: FusedMoeCombineNormQuery,
    device: DeviceIdentity | None,
) -> FusedMoeCombineNormConfig:
    return FusedMoeCombineNormConfig(
        num_warps=_DEFAULT_NUM_WARPS,
        use_pdl=bool(query.use_pdl and _supports_pdl(device)),
    )


def _validate_config(
    query: FusedMoeCombineNormQuery,
    config: FusedMoeCombineNormConfig,
    device: DeviceIdentity | None,
) -> None:
    if not isinstance(config, FusedMoeCombineNormConfig):
        raise TypeError("config must be FusedMoeCombineNormConfig")
    if (
        type(config.num_warps) is not int
        or config.num_warps not in COMBINE_NORM_WARP_CHOICES
    ):
        raise ValueError(
            f"combine_norm num_warps must be one of {COMBINE_NORM_WARP_CHOICES}"
        )
    if type(config.use_pdl) is not bool:
        raise TypeError("combine_norm use_pdl must be a bool")
    if config.use_pdl and not query.use_pdl:
        raise ValueError("combine_norm use_pdl=True conflicts with query.use_pdl=False")
    if config.use_pdl and not _supports_pdl(device):
        raise ValueError("combine_norm use_pdl=True requires compute capability >= 9.0")


_KNOBS = (
    Knob(
        name="num_warps",
        values=COMBINE_NORM_WARP_CHOICES,
        binding=ParameterBinding.COMPILE,
    ),
    Knob(
        name="use_pdl",
        values=(False, True),
        binding=ParameterBinding.COMPILE,
    ),
)
_QUERY_FIELDS = frozenset(FusedMoeCombineNormQuery.__dataclass_fields__)


def _parameters(
    query: FusedMoeCombineNormQuery,
    device: DeviceIdentity | None,
) -> ParameterSpace:
    _validate_query(query, device)
    effort = AutotuneEffort(query.autotune_effort)
    default = _default_config(query, device)
    if effort is AutotuneEffort.OFF:
        return ParameterSpace.create(
            _KNOBS,
            values={
                "num_warps": (default.num_warps,),
                "use_pdl": (default.use_pdl,),
            },
            autotune_effort=effort,
        )
    pdl_values = (
        (True, False) if (query.use_pdl and _supports_pdl(device)) else (False,)
    )
    default_pdl = default.use_pdl
    hidden = query.hidden_size

    def _is_default_efficient(assignment) -> bool:
        if bool(assignment["use_pdl"]) != default_pdl:
            return False
        warps = int(assignment["num_warps"])
        if warps == _DEFAULT_NUM_WARPS:
            return True
        if warps == 4:
            return 256 <= hidden <= 4096
        if warps == 16:
            return hidden >= 512
        if warps == 32:
            return hidden >= 1024
        return False

    return ParameterSpace.create(
        _KNOBS,
        values={
            "num_warps": COMBINE_NORM_WARP_CHOICES,
            "use_pdl": pdl_values,
        },
        efficiency_predicates=(_is_default_efficient,),
        autotune_effort=effort,
    )


TUNING = TuningContract(
    component_id="moe.combine_norm",
    query_schema_version=23,
    config_schema_version=23,
    candidate_contract_version=1,
    query_fields=_QUERY_FIELDS,
    config_fields=frozenset(FusedMoeCombineNormConfig.__dataclass_fields__),
    encode_query=lambda query: {name: getattr(query, name) for name in _QUERY_FIELDS},
    encode_config=asdict,
    decode_config=FusedMoeCombineNormConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=_KNOBS,
    parameters=_parameters,
)

__all__ = [
    "COMBINE_NORM_WARP_CHOICES",
    "FusedMoeCombineNormConfig",
    "FusedMoeCombineNormQuery",
    "TUNING",
]
