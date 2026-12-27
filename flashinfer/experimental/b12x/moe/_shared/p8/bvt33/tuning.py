# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Preparation tuning contract for BVT v3.3 PAIR8K routed MoE capacities.

Races execution arms (Regime 0 direct decode, Regime 1 grouped M16, Regime 2
warp-specialized prefill with FP16 route-reduce or FP32 fused scatter),
weight-load cache streaming (``use_noalloc``), and paired Regime-1 W2
occupancy schedules (``m16_w2_schedule``) per capacity without GPU-specific
lockouts in the candidate space.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, Mapping

from b12x.moe._shared.p8.launch import P8LaunchConfig
from b12x.preparation import (
    AutotuneEffort,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import capture_autotune_effort

BVT33_BACKEND = "bvt33_pair8k"

BVT33_ARMS: tuple[str, ...] = (
    "auto",
    "dec_n8",
    "dec_n16",
    "m16_8w",
    "m16_4w",
    "ws_fp16",
    "ws_f32",
)

BVT33_M16_W2_SCHEDULES: dict[str, tuple[int, int]] = {
    "6c80r": (6, 80),
    "5c96r": (5, 96),
    "4c96r": (4, 96),
}

_BVT33_DEC_MAX_ROUTES = 128
_BVT33_DEC_RACE_MAX_TOKENS = 16
_BVT33_WS_RACE_MIN_TOKENS = 512
_BVT33_M16_RACE_MAX_TOKENS = 2048
_BVT33_PREFILL_CHUNK_TOKENS = 8192


@dataclass(frozen=True, kw_only=True)
class Bvt33Query:
    """Identity of one BVT v3.3 PAIR8K capacity."""

    backend: str
    package: str
    options: str
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    num_tokens: int
    rate_set: tuple[str, ...] = ()
    apply_h128_in: bool = True
    apply_h128_mid: bool = True
    use_pdl: bool = True
    dec_w1_pre_expand_x: bool = False
    regime0_max_r: int = 48
    regime1_max_m: int = 1024
    m16_w1_4w_min_m: int = 32
    route_out_fp16: bool = False
    deterministic_prefill: bool = False
    io_dtype: str = "bfloat16"
    activation: str = "silu"
    swiglu_limit: float = 10.0
    autotune_effort: str = field(
        default_factory=lambda: capture_autotune_effort().value
    )


@dataclass(frozen=True, kw_only=True)
class Bvt33LaunchConfig:
    """One complete BVT v3.3 PAIR8K launch configuration.

    ``arm`` selects the execution arm for this capacity:
    - ``"auto"``: follow the runtime default regime dispatch.
    - ``"dec_n8"`` / ``"dec_n16"``: Regime-0 direct decode with N=8 or N=16 W1.
    - ``"m16_8w"`` / ``"m16_4w"``: Regime-1 grouped M16 with 8-warp or 4-warp W1.
    - ``"ws_fp16"``: Regime-2 warp-specialized prefill with FP16 per-route
      output and deterministic ``reduce_topk``.
    - ``"ws_f32"``: Regime-2 warp-specialized prefill with fused FP32 atomic
      scatter and ``cast_f32``.

    ``use_noalloc`` controls L1 ``no_allocate`` weight streaming hints.
    ``m16_w2_schedule`` selects a paired ``(ctas_per_sm, max_rregcount)``
    occupancy schedule for ``Bvt33M16W2Kernel``.
    """

    backend: str = BVT33_BACKEND
    arm: str = "auto"
    use_noalloc: bool = False
    m16_w2_schedule: str = "6c80r"

    def __post_init__(self) -> None:
        if type(self.backend) is not str or self.backend != BVT33_BACKEND:
            raise ValueError(f"unsupported BVT33 backend {self.backend!r}")
        if type(self.arm) is not str or self.arm not in BVT33_ARMS:
            raise ValueError(f"BVT33 arm must be one of {BVT33_ARMS}; got {self.arm!r}")
        if type(self.use_noalloc) is not bool:
            raise TypeError(
                f"BVT33 use_noalloc must be bool; got {type(self.use_noalloc).__name__}"
            )
        if (
            type(self.m16_w2_schedule) is not str
            or self.m16_w2_schedule not in BVT33_M16_W2_SCHEDULES
        ):
            raise ValueError(
                f"BVT33 m16_w2_schedule must be one of {tuple(BVT33_M16_W2_SCHEDULES)}; "
                f"got {self.m16_w2_schedule!r}"
            )
        if (
            self.arm not in ("auto", "m16_8w", "m16_4w")
            and self.m16_w2_schedule != "6c80r"
        ):
            raise ValueError(
                f"BVT33 arm {self.arm!r} does not use m16_w2_schedule={self.m16_w2_schedule!r}; "
                "keep it at 6c80r"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "arm": self.arm,
            "use_noalloc": self.use_noalloc,
            "m16_w2_schedule": self.m16_w2_schedule,
        }

    @classmethod
    def from_config(cls, payload: Mapping[str, Any]) -> Bvt33LaunchConfig:
        if not isinstance(payload, Mapping):
            raise TypeError("BVT33 launch config payload must be a mapping")
        unknown = set(payload) - {"backend", "arm", "use_noalloc", "m16_w2_schedule"}
        if unknown:
            raise ValueError(
                f"unexpected BVT33 launch config fields: {sorted(unknown)}"
            )
        return cls(
            backend=payload.get("backend", BVT33_BACKEND),
            arm=payload.get("arm", "auto"),
            use_noalloc=payload.get("use_noalloc", False),
            m16_w2_schedule=payload.get("m16_w2_schedule", "6c80r"),
        )


def bvt33_launch_spec(spec, config: object | None):
    """Apply a ``Bvt33LaunchConfig`` to a ``Bvt33ProgramSpec``.

    ``None`` and legacy ``P8LaunchConfig`` inputs (forwarded by persistent-decode
    callers) return ``spec`` unchanged; any other non-``Bvt33LaunchConfig`` type
    raises ``TypeError``.
    """
    if config is None or isinstance(config, P8LaunchConfig):
        return spec
    if not isinstance(config, Bvt33LaunchConfig):
        raise TypeError(
            f"BVT33 config must be Bvt33LaunchConfig, P8LaunchConfig, or None; "
            f"got {type(config).__name__}"
        )
    ctas_per_sm, max_regs = BVT33_M16_W2_SCHEDULES[config.m16_w2_schedule]
    route_out_fp16 = spec.route_out_fp16
    if config.arm == "ws_fp16":
        route_out_fp16 = True
    elif config.arm == "ws_f32":
        route_out_fp16 = False
    return replace(
        spec,
        arm=config.arm,
        use_noalloc=bool(config.use_noalloc),
        m16_w2_ctas_per_sm=int(ctas_per_sm),
        m16_w2_max_regs=int(max_regs),
        route_out_fp16=bool(route_out_fp16),
    )


def _is_compact_sm_device(device) -> bool:
    if device is None:
        return False
    cc = getattr(device, "compute_capability", None)
    sm_count = int(getattr(device, "sm_count", 0) or 0)
    return cc == (12, 1) or (0 < sm_count <= 64)


def _bvt33_default_config(query: Bvt33Query, device) -> Bvt33LaunchConfig:
    """Hardware-derived default launch configuration used when tuning is off."""
    tokens = int(query.num_tokens)
    routed = tokens * int(query.top_k)
    compact = _is_compact_sm_device(device)
    if tokens <= _BVT33_DEC_RACE_MAX_TOKENS and routed <= (32 if compact else 48):
        arm = "dec_n8" if (compact or routed <= 16) else "dec_n16"
        return Bvt33LaunchConfig(arm=arm, use_noalloc=False, m16_w2_schedule="6c80r")
    if tokens <= 1024:
        min_8w_m = 6 if compact else 16
        arm = "m16_8w" if (min_8w_m <= tokens < 32) else "m16_4w"
        return Bvt33LaunchConfig(arm=arm, use_noalloc=False, m16_w2_schedule="6c80r")
    arm = "ws_fp16" if (compact or query.deterministic_prefill) else "ws_f32"
    return Bvt33LaunchConfig(arm=arm, use_noalloc=False, m16_w2_schedule="6c80r")


_BVT33_KNOBS = (
    Knob(name="backend", values=(BVT33_BACKEND,)),
    Knob(name="arm", values=("auto",), binding=ParameterBinding.COMPILE),
    Knob(name="use_noalloc", values=(False,), binding=ParameterBinding.COMPILE),
    Knob(name="m16_w2_schedule", values=("6c80r",), binding=ParameterBinding.COMPILE),
)


def _bvt33_parameter_space(query: Bvt33Query, device) -> ParameterSpace:
    """Hardware-agnostic candidate space for one BVT33 capacity."""
    del device
    tokens = int(query.num_tokens)
    routed = tokens * int(query.top_k)
    can_dec = (tokens <= 128) and (routed <= _BVT33_DEC_MAX_ROUTES)

    if tokens <= 2 and routed <= 32:
        arms: tuple[str, ...] = ("dec_n8", "dec_n16")
    elif tokens <= _BVT33_DEC_RACE_MAX_TOKENS and can_dec:
        arms = ("dec_n8", "dec_n16", "m16_8w", "m16_4w")
    elif tokens < _BVT33_WS_RACE_MIN_TOKENS:
        arms = ("m16_8w", "m16_4w")
    elif tokens < _BVT33_M16_RACE_MAX_TOKENS:
        arms = ("m16_8w", "m16_4w", "ws_fp16", "ws_f32")
    elif tokens == _BVT33_M16_RACE_MAX_TOKENS:
        arms = ("m16_4w", "ws_fp16", "ws_f32")
    else:
        arms = ("ws_fp16", "ws_f32")
    if query.deterministic_prefill:
        arms = tuple(a for a in arms if a != "ws_f32")

    has_m16 = any(a in ("m16_8w", "m16_4w") for a in arms)
    schedules = tuple(BVT33_M16_W2_SCHEDULES) if has_m16 else ("6c80r",)

    def axes_consistent(assignment) -> bool:
        arm = assignment["arm"]
        if arm not in ("m16_8w", "m16_4w") and assignment["m16_w2_schedule"] != "6c80r":
            return False
        return True

    def default_effort_filter(assignment) -> bool:
        arm = assignment["arm"]
        if arm in ("ws_fp16", "ws_f32"):
            return True
        # Regime-0/1 decode is memory-bandwidth bound; race use_noalloc in AUDIT
        # effort only so DEFAULT effort stays compact and fast.
        if assignment["use_noalloc"]:
            return False
        return True

    return ParameterSpace.create(
        _BVT33_KNOBS,
        values={
            "backend": (BVT33_BACKEND,),
            "arm": arms,
            "use_noalloc": (False, True),
            "m16_w2_schedule": schedules,
        },
        predicates=(axes_consistent,),
        efficiency_predicates=(default_effort_filter,),
        autotune_effort=query.autotune_effort,
    )


def _validate_bvt33_query(query, device) -> None:
    del device
    if not isinstance(query, Bvt33Query):
        raise TypeError("query must be a Bvt33Query")
    if int(query.num_tokens) <= 0:
        raise ValueError(f"num_tokens must be positive; got {query.num_tokens!r}")
    if int(query.top_k) <= 0:
        raise ValueError(f"top_k must be positive; got {query.top_k!r}")
    if (
        int(query.num_experts) <= 0
        or int(query.hidden_size) <= 0
        or int(query.intermediate_size) <= 0
    ):
        raise ValueError("BVT33 query dimensions must be positive")
    if not (0 <= int(query.regime0_max_r) <= _BVT33_DEC_MAX_ROUTES):
        raise ValueError(
            f"regime0_max_r must be in [0, {_BVT33_DEC_MAX_ROUTES}]; "
            f"got {query.regime0_max_r!r}"
        )
    if int(query.regime1_max_m) < 128:
        raise ValueError(f"regime1_max_m must be >= 128; got {query.regime1_max_m!r}")
    if int(query.m16_w1_4w_min_m) < 0:
        raise ValueError(
            f"m16_w1_4w_min_m must be non-negative; got {query.m16_w1_4w_min_m!r}"
        )


def _validate_bvt33_config(query, config, device) -> None:
    del device
    if not isinstance(config, Bvt33LaunchConfig):
        raise TypeError("config must be a Bvt33LaunchConfig")
    if config.backend != BVT33_BACKEND:
        raise ValueError(f"unsupported BVT33 backend {config.backend!r}")
    tokens = int(query.num_tokens)
    routed = tokens * int(query.top_k)
    if config.arm in ("dec_n8", "dec_n16"):
        if tokens > 128 or routed > _BVT33_DEC_MAX_ROUTES:
            raise ValueError(
                f"BVT33 arm {config.arm!r} requires tokens <= 128 and routed <= "
                f"{_BVT33_DEC_MAX_ROUTES}; got tokens={tokens}, routed={routed}"
            )
    if query.deterministic_prefill and config.arm == "ws_f32":
        raise ValueError(
            "BVT33 arm 'ws_f32' uses non-deterministic FP32 atomic scatter and is "
            "disallowed when deterministic_prefill=True"
        )
    if (
        config.arm not in ("auto", "m16_8w", "m16_4w")
        and config.m16_w2_schedule != "6c80r"
    ):
        raise ValueError(
            f"BVT33 arm {config.arm!r} does not use m16_w2_schedule={config.m16_w2_schedule!r}; "
            "keep it at 6c80r"
        )


def _bvt33_runtime_auto_arm_for_chunk(
    query: Bvt33Query, chunk_tokens: int, *, compact_sm: bool, route_out_fp16: bool
) -> str:
    """Resolve the concrete arm that Bvt33Pair8kNativeTPMoE._run_chunk launches for arm='auto'."""
    M = int(chunk_tokens)
    R = M * int(query.top_k)
    if M <= 128 and R <= int(query.regime0_max_r):
        max_n8_r = 32 if compact_sm else 16
        return "dec_n8" if R <= max_n8_r else "dec_n16"
    if M <= int(query.regime1_max_m):
        min_8w_m = 6 if compact_sm else 16
        use_4w = (M < min_8w_m) or (M >= int(query.m16_w1_4w_min_m))
        return "m16_4w" if use_4w else "m16_8w"
    return "ws_fp16" if route_out_fp16 else "ws_f32"


def _bvt33_runtime_auto_arms_for_compact(
    query: Bvt33Query, *, compact_sm: bool
) -> tuple[str, ...]:
    """Return the distinct concrete arms launched across runtime chunks for arm='auto'."""
    tokens = int(query.num_tokens)
    route_out_fp16 = bool(query.route_out_fp16)
    chunk_tokens = (
        min(max(1, int(query.regime1_max_m)), _BVT33_PREFILL_CHUNK_TOKENS)
        if (query.deterministic_prefill and not route_out_fp16)
        else _BVT33_PREFILL_CHUNK_TOKENS
    )
    if tokens <= chunk_tokens:
        return (
            _bvt33_runtime_auto_arm_for_chunk(
                query, tokens, compact_sm=compact_sm, route_out_fp16=route_out_fp16
            ),
        )
    full_arm = _bvt33_runtime_auto_arm_for_chunk(
        query, chunk_tokens, compact_sm=compact_sm, route_out_fp16=route_out_fp16
    )
    rem = tokens % chunk_tokens
    if rem == 0:
        return (full_arm,)
    rem_arm = _bvt33_runtime_auto_arm_for_chunk(
        query, rem, compact_sm=compact_sm, route_out_fp16=route_out_fp16
    )
    return (full_arm,) if rem_arm == full_arm else (full_arm, rem_arm)


def _bvt33_runtime_auto_resolution(query: Bvt33Query, device) -> tuple[str, bool]:
    """Resolve arm='auto' to (arm, uses_m16_w2) matching Bvt33Pair8kNativeTPMoE dispatch."""
    if device is None:
        compact_arms = _bvt33_runtime_auto_arms_for_compact(query, compact_sm=True)
        large_arms = _bvt33_runtime_auto_arms_for_compact(query, compact_sm=False)
        all_arms = compact_arms + large_arms
        uses_m16 = any(a in ("m16_8w", "m16_4w") for a in all_arms)
        if len(compact_arms) == 1 and compact_arms == large_arms:
            return compact_arms[0], uses_m16
        return "auto", uses_m16
    sm_count = int(getattr(device, "sm_count", 0) or 0)
    compact_sm = (sm_count <= 64) if sm_count > 0 else _is_compact_sm_device(device)
    arms = _bvt33_runtime_auto_arms_for_compact(query, compact_sm=compact_sm)
    uses_m16 = any(a in ("m16_8w", "m16_4w") for a in arms)
    return (arms[0] if len(arms) == 1 else "auto"), uses_m16


def _bvt33_equivalence_key(
    query: Bvt33Query, device, config: Bvt33LaunchConfig
) -> FrozenMapping:
    payload = config.to_dict()
    uses_m16 = payload["arm"] in ("m16_8w", "m16_4w")
    if payload["arm"] == "auto":
        resolved_arm, uses_m16 = _bvt33_runtime_auto_resolution(query, device)
        payload["arm"] = resolved_arm
    if not uses_m16:
        payload["m16_w2_schedule"] = "6c80r"
    return FrozenMapping(payload)


BVT33_TUNING = TuningContract(
    component_id="moe.decode",
    query_schema_version=1,
    config_schema_version=1,
    candidate_contract_version=1,
    query_fields=frozenset(f.name for f in fields(Bvt33Query)),
    config_fields=frozenset(f.name for f in fields(Bvt33LaunchConfig)),
    encode_query=lambda query: {
        f.name: getattr(query, f.name) for f in fields(Bvt33Query)
    },
    encode_config=Bvt33LaunchConfig.to_dict,
    decode_config=Bvt33LaunchConfig.from_config,
    validate_query=_validate_bvt33_query,
    validate_config=_validate_bvt33_config,
    default_config=_bvt33_default_config,
    knobs=_BVT33_KNOBS,
    parameters=_bvt33_parameter_space,
    equivalence_key=_bvt33_equivalence_key,
)

__all__ = [
    "BVT33_ARMS",
    "BVT33_BACKEND",
    "BVT33_M16_W2_SCHEDULES",
    "BVT33_TUNING",
    "Bvt33LaunchConfig",
    "Bvt33Query",
    "bvt33_launch_spec",
]
