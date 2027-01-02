# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Preparation tuning contract for BVT v3.3 PAIR8K / HYB-E4M3 routed MoE capacities.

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

BVT_BACKEND = "bvt_pair8k"

BVT_ARMS: tuple[str, ...] = (
    "auto",
    "dec_n8",
    "dec_n16",
    "m16_8w",
    "m16_4w",
    "ws_fp16",
    "ws_f32",
)

BVT_M16_W2_SCHEDULES: dict[str, tuple[int, int]] = {
    "6c80r": (6, 80),
    "5c96r": (5, 96),
    "4c96r": (4, 96),
}

_BVT_DEC_MAX_ROUTES = 128
_BVT_DEC_RACE_MAX_TOKENS = 16
_BVT_WS_RACE_MIN_TOKENS = 512
_BVT_M16_RACE_MAX_TOKENS = 2048
_BVT_PREFILL_CHUNK_TOKENS = 8192
BVT_WS_F32_CHUNK_TOKENS = 2048
# Pure-Python copy of ops.N32K64_DEFAULT_SBITS_PACKED so tuning imports without cutlass.
_N32K64_DEFAULT_SBITS_PACKED = 0x89ABBB


_BVT_WS_F32_L2_WEIGHT_BUDGET_BYTES = 128 * 1024 * 1024


def bvt_chunk_tokens(
    *,
    regime1_max_m: int,
    route_out_fp16: bool,
    deterministic_prefill: bool,
    arm: str = "auto",
    experts: int = 0,
    hidden: int = 0,
    intermediate: int = 0,
    gated: bool = True,
    ws_f32_chunk_tokens: int | None = None,
) -> int:
    """Resolve runtime chunk size for BVT prefill/dispatch.

    For ``ws_f32`` (non-FP16 route output):
    - When layer weights fit inside GB202 L2 (<=128 MiB) or an explicit
      ``ws_f32_chunk_tokens`` cap is requested, chunk at 2048 tokens (40 MiB
      FP32 accum for H=5120) so both weights and d_accum_f32 stay 100% L2-resident
      and retained scratch shrinks by 120 MiB/GPU.
    - When layer weights exceed L2 (e.g., DS-4.1 E=384 = 2.24 GiB >> 128 MiB L2),
      chunking at 2048 would re-stream 2.24 GiB of weights 2x..4x per prefill;
      stream weights once up to 8192 tokens while pinning d_accum_f32 in L2 via
      accessPolicyWindow across ZeroF32 -> WsFc2 -> CastF32ToBf16.
    """
    if deterministic_prefill and not route_out_fp16 and arm != "ws_f32":
        return min(max(1, int(regime1_max_m)), _BVT_PREFILL_CHUNK_TOKENS)
    if route_out_fp16 or arm in ("m16_8w", "m16_4w"):
        return _BVT_PREFILL_CHUNK_TOKENS
    if ws_f32_chunk_tokens is not None:
        return min(
            max(int(regime1_max_m), int(ws_f32_chunk_tokens)),
            _BVT_PREFILL_CHUNK_TOKENS,
        )
    if experts > 0 and hidden > 0 and intermediate > 0:
        est_weight_bytes = (
            int(experts)
            * (3 if gated else 2)
            * int(hidden)
            * int(intermediate)
            * 5
            // 16
        )
        if est_weight_bytes > _BVT_WS_F32_L2_WEIGHT_BUDGET_BYTES:
            return _BVT_PREFILL_CHUNK_TOKENS
    return min(
        max(int(regime1_max_m), BVT_WS_F32_CHUNK_TOKENS),
        _BVT_PREFILL_CHUNK_TOKENS,
    )


@dataclass(frozen=True, kw_only=True)
class BvtQuery:
    """Identity of one BVT v3.3 PAIR8K / HYB-E4M3 capacity."""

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
    gated: bool = True
    activation: str = "silu"
    swiglu_limit: float = 10.0
    clamp_scale: float = 10.0
    lut_entries: int = 4096
    per_rate_lut: bool = False
    sign_xor_mode: str = "pair_msb"
    w1_sign_xor_mode: str | None = None
    w2_sign_xor_mode: str | None = None
    w2_lut_entries: int | None = None
    w2_per_rate_lut: bool | None = None
    allow_dual2_w1: bool | None = None
    allow_dual2_w2: bool | None = None
    allow_dual2_hi_w1: bool | None = None
    allow_dual2_hi_w2: bool | None = None
    tile_layout: str = "n16k128"
    rate_s_bits_packed: int = _N32K64_DEFAULT_SBITS_PACKED
    use_pdl: bool = True
    dec_w1_pre_expand_x: bool = False
    regime0_max_r: int = 48
    regime1_max_m: int = 1024
    m16_w1_4w_min_m: int | None = None
    route_out_fp16: bool = False
    deterministic_prefill: bool = False
    external_stream_pool: bool = False
    num_atoms: int = 1
    dual_atom_max_m: int = 4
    io_dtype: str = "bfloat16"
    autotune_effort: str = field(
        default_factory=lambda: capture_autotune_effort().value
    )

    def __post_init__(self) -> None:
        if self.m16_w1_4w_min_m is None:
            object.__setattr__(
                self,
                "m16_w1_4w_min_m",
                48 if self.tile_layout == "hyb_n32k64" else 32,
            )


@dataclass(frozen=True, kw_only=True)
class BvtLaunchConfig:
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
    occupancy schedule for ``BvtM16W2Kernel``.
    """

    backend: str = BVT_BACKEND
    arm: str = "auto"
    use_noalloc: bool = False
    m16_w2_schedule: str = "6c80r"

    def __post_init__(self) -> None:
        if type(self.backend) is not str or self.backend != BVT_BACKEND:
            raise ValueError(f"unsupported BVT backend {self.backend!r}")
        if type(self.arm) is not str or self.arm not in BVT_ARMS:
            raise ValueError(f"BVT arm must be one of {BVT_ARMS}; got {self.arm!r}")
        if type(self.use_noalloc) is not bool:
            raise TypeError(
                f"BVT use_noalloc must be bool; got {type(self.use_noalloc).__name__}"
            )
        if (
            type(self.m16_w2_schedule) is not str
            or self.m16_w2_schedule not in BVT_M16_W2_SCHEDULES
        ):
            raise ValueError(
                f"BVT m16_w2_schedule must be one of {tuple(BVT_M16_W2_SCHEDULES)}; "
                f"got {self.m16_w2_schedule!r}"
            )
        if (
            self.arm not in ("auto", "m16_8w", "m16_4w")
            and self.m16_w2_schedule != "6c80r"
        ):
            raise ValueError(
                f"BVT arm {self.arm!r} does not use m16_w2_schedule={self.m16_w2_schedule!r}; "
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
    def from_config(cls, payload: Mapping[str, Any]) -> BvtLaunchConfig:
        if not isinstance(payload, Mapping):
            raise TypeError("BVT launch config payload must be a mapping")
        unknown = set(payload) - {"backend", "arm", "use_noalloc", "m16_w2_schedule"}
        if unknown:
            raise ValueError(f"unexpected BVT launch config fields: {sorted(unknown)}")
        return cls(
            backend=payload.get("backend", BVT_BACKEND),
            arm=payload.get("arm", "auto"),
            use_noalloc=payload.get("use_noalloc", False),
            m16_w2_schedule=payload.get("m16_w2_schedule", "6c80r"),
        )


def bvt_launch_spec(spec, config: object | None):
    """Apply a ``BvtLaunchConfig`` to a ``BvtProgramSpec``.

    ``None`` and legacy ``P8LaunchConfig`` inputs (forwarded by persistent-decode
    callers) return ``spec`` unchanged; any other non-``BvtLaunchConfig`` type
    raises ``TypeError``.
    """
    if config is None or isinstance(config, P8LaunchConfig):
        return spec
    if not isinstance(config, BvtLaunchConfig):
        raise TypeError(
            f"BVT config must be BvtLaunchConfig, P8LaunchConfig, or None; "
            f"got {type(config).__name__}"
        )
    ctas_per_sm, max_regs = BVT_M16_W2_SCHEDULES[config.m16_w2_schedule]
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


_BVT_COMPACT_HYB_N32K64_REGIME0_MAX_R = 24


def _is_compact_sm_device(device) -> bool:
    if device is None:
        return False
    cc = getattr(device, "compute_capability", None)
    sm_count = int(getattr(device, "sm_count", 0) or 0)
    return cc == (12, 1) or (0 < sm_count <= 64)


def _effective_regime0_max_r(
    regime0_max_r: int, *, tile_layout: str, compact_sm: bool
) -> int:
    """Cap Regime-0 direct-decode routes on compact/SM121 hyb_n32k64 to avoid the B=8 cliff."""
    limit = int(regime0_max_r)
    if compact_sm and tile_layout == "hyb_n32k64":
        return min(limit, _BVT_COMPACT_HYB_N32K64_REGIME0_MAX_R)
    return limit


def _is_dual_atom_decode_eligible(query: BvtQuery, tokens: int) -> bool:
    """Return True when dual-atom persistent decode is eligible for ``(query, tokens)``."""
    m = int(tokens)
    return (
        int(query.num_atoms) == 2
        and query.tile_layout == "hyb_n32k64"
        and 1 <= m <= int(query.dual_atom_max_m)
        and m * int(query.top_k) <= _BVT_DEC_MAX_ROUTES
    )


def _bvt_default_config(query: BvtQuery, device) -> BvtLaunchConfig:
    """Hardware-derived default launch configuration used when tuning is off."""
    tokens = int(query.num_tokens)
    routed = tokens * int(query.top_k)
    compact = _is_compact_sm_device(device)
    is_hyb_n32k64 = query.tile_layout == "hyb_n32k64"
    default_noalloc = bool(is_hyb_n32k64)
    m16_4w_min = int(query.m16_w1_4w_min_m)
    if _is_dual_atom_decode_eligible(query, tokens):
        return BvtLaunchConfig(
            arm="dec_n16", use_noalloc=default_noalloc, m16_w2_schedule="6c80r"
        )
    dec_max_r = (
        _BVT_COMPACT_HYB_N32K64_REGIME0_MAX_R
        if (compact and is_hyb_n32k64)
        else (32 if compact else 48)
    )
    if tokens <= _BVT_DEC_RACE_MAX_TOKENS and routed <= dec_max_r:
        if query.tile_layout in ("hyb_4x32", "hyb_n32k64"):
            arm = "dec_n16"
        else:
            arm = "dec_n8" if (compact or routed <= 16) else "dec_n16"
        return BvtLaunchConfig(
            arm=arm, use_noalloc=default_noalloc, m16_w2_schedule="6c80r"
        )
    route_out_bytes = tokens * int(query.top_k) * int(query.hidden_size) * 2
    if tokens <= 1024 and (
        compact
        or query.deterministic_prefill
        or tokens < _BVT_WS_RACE_MIN_TOKENS
        or route_out_bytes <= 96 * 1024 * 1024
    ):
        min_8w_m = 6 if (compact or is_hyb_n32k64) else 16
        use_8w = bool(query.gated) and (min_8w_m <= tokens < m16_4w_min)
        arm = "m16_8w" if use_8w else "m16_4w"
        return BvtLaunchConfig(
            arm=arm, use_noalloc=default_noalloc, m16_w2_schedule="6c80r"
        )
    arm = "ws_fp16" if (compact or query.deterministic_prefill) else "ws_f32"
    return BvtLaunchConfig(
        arm=arm, use_noalloc=default_noalloc, m16_w2_schedule="6c80r"
    )


_BVT_KNOBS = (
    Knob(name="backend", values=(BVT_BACKEND,)),
    Knob(name="arm", values=("auto",), binding=ParameterBinding.COMPILE),
    Knob(name="use_noalloc", values=(False,), binding=ParameterBinding.COMPILE),
    Knob(name="m16_w2_schedule", values=("6c80r",), binding=ParameterBinding.COMPILE),
)


def _bvt_parameter_space(query: BvtQuery, device) -> ParameterSpace:
    """Hardware-agnostic candidate space for one BVT capacity."""
    del device
    tokens = int(query.num_tokens)
    routed = tokens * int(query.top_k)
    can_dec = (tokens <= 128) and (routed <= _BVT_DEC_MAX_ROUTES)
    default_noalloc = query.tile_layout == "hyb_n32k64"

    small_dec_only_max_r = (
        _BVT_COMPACT_HYB_N32K64_REGIME0_MAX_R
        if query.tile_layout == "hyb_n32k64"
        else 32
    )
    if tokens <= 2 and routed <= small_dec_only_max_r:
        arms: tuple[str, ...] = ("dec_n8", "dec_n16")
    elif tokens <= _BVT_DEC_RACE_MAX_TOKENS and can_dec:
        arms = ("dec_n8", "dec_n16", "m16_8w", "m16_4w")
    elif tokens < _BVT_WS_RACE_MIN_TOKENS:
        arms = ("m16_8w", "m16_4w")
    elif tokens < _BVT_M16_RACE_MAX_TOKENS:
        arms = ("m16_8w", "m16_4w", "ws_fp16", "ws_f32")
    elif tokens == _BVT_M16_RACE_MAX_TOKENS:
        arms = ("m16_4w", "ws_fp16", "ws_f32")
    else:
        arms = ("ws_fp16", "ws_f32")
    if query.deterministic_prefill:
        arms = tuple(a for a in arms if a != "ws_f32")
    if not query.gated:
        arms = tuple(a for a in arms if a != "m16_8w")
    if query.tile_layout != "n16k128":
        # The N=8 W1 kernel only decodes n16k128 codes.
        arms = tuple(a for a in arms if a != "dec_n8")
    if _is_dual_atom_decode_eligible(query, tokens) and "dec_n16" not in arms:
        arms = ("dec_n16",) + arms

    has_m16 = any(a in ("m16_8w", "m16_4w") for a in arms)
    schedules = tuple(BVT_M16_W2_SCHEDULES) if has_m16 else ("6c80r",)

    def axes_consistent(assignment) -> bool:
        arm = assignment["arm"]
        if arm not in ("m16_8w", "m16_4w") and assignment["m16_w2_schedule"] != "6c80r":
            return False
        return True

    def default_effort_filter(assignment) -> bool:
        arm = assignment["arm"]
        if arm in ("ws_fp16", "ws_f32"):
            return True
        # Regime-0/1 decode keeps the layout-optimal use_noalloc default in
        # DEFAULT effort and races both values in AUDIT effort.
        if assignment["use_noalloc"] != default_noalloc:
            return False
        return True

    return ParameterSpace.create(
        _BVT_KNOBS,
        values={
            "backend": (BVT_BACKEND,),
            "arm": arms,
            "use_noalloc": (False, True),
            "m16_w2_schedule": schedules,
        },
        predicates=(axes_consistent,),
        efficiency_predicates=(default_effort_filter,),
        autotune_effort=query.autotune_effort,
    )


def _validate_bvt_query(query, device) -> None:
    del device
    if not isinstance(query, BvtQuery):
        raise TypeError("query must be a BvtQuery")
    if int(query.num_tokens) <= 0:
        raise ValueError(f"num_tokens must be positive; got {query.num_tokens!r}")
    if int(query.top_k) <= 0:
        raise ValueError(f"top_k must be positive; got {query.top_k!r}")
    if (
        int(query.num_experts) <= 0
        or int(query.hidden_size) <= 0
        or int(query.intermediate_size) <= 0
    ):
        raise ValueError("BVT query dimensions must be positive")
    if not (0 <= int(query.regime0_max_r) <= _BVT_DEC_MAX_ROUTES):
        raise ValueError(
            f"regime0_max_r must be in [0, {_BVT_DEC_MAX_ROUTES}]; "
            f"got {query.regime0_max_r!r}"
        )
    if int(query.regime1_max_m) < 128:
        raise ValueError(f"regime1_max_m must be >= 128; got {query.regime1_max_m!r}")
    if int(query.m16_w1_4w_min_m) < 0:
        raise ValueError(
            f"m16_w1_4w_min_m must be non-negative; got {query.m16_w1_4w_min_m!r}"
        )
    if type(query.external_stream_pool) is not bool:
        raise TypeError(
            "external_stream_pool must be bool; "
            f"got {type(query.external_stream_pool).__name__}"
        )
    if int(query.num_atoms) < 1:
        raise ValueError(f"num_atoms must be >= 1; got {query.num_atoms!r}")
    if int(query.intermediate_size) % int(query.num_atoms) != 0:
        raise ValueError(
            f"intermediate_size={query.intermediate_size} must be divisible by "
            f"num_atoms={query.num_atoms}"
        )
    if not (1 <= int(query.dual_atom_max_m) <= 128):
        raise ValueError(
            f"dual_atom_max_m must be in [1, 128]; got {query.dual_atom_max_m!r}"
        )


def _validate_bvt_config(query, config, device) -> None:
    del device
    if not isinstance(config, BvtLaunchConfig):
        raise TypeError("config must be a BvtLaunchConfig")
    if config.backend != BVT_BACKEND:
        raise ValueError(f"unsupported BVT backend {config.backend!r}")
    tokens = int(query.num_tokens)
    routed = tokens * int(query.top_k)
    if config.arm in ("dec_n8", "dec_n16"):
        if tokens > 128 or routed > _BVT_DEC_MAX_ROUTES:
            raise ValueError(
                f"BVT arm {config.arm!r} requires tokens <= 128 and routed <= "
                f"{_BVT_DEC_MAX_ROUTES}; got tokens={tokens}, routed={routed}"
            )
    if config.arm == "dec_n8" and query.tile_layout != "n16k128":
        raise ValueError(
            "BVT arm dec_n8 only decodes tile_layout='n16k128'; "
            f"got {query.tile_layout!r}"
        )
    if query.deterministic_prefill and config.arm == "ws_f32":
        raise ValueError(
            "BVT arm ws_f32 uses non-deterministic FP32 atomic scatter and is "
            "disallowed when deterministic_prefill=True"
        )
    if not query.gated and config.arm == "m16_8w":
        raise ValueError("BVT arm m16_8w requires gated=True")
    if (
        config.arm not in ("auto", "m16_8w", "m16_4w")
        and config.m16_w2_schedule != "6c80r"
    ):
        raise ValueError(
            f"BVT arm {config.arm!r} does not use m16_w2_schedule={config.m16_w2_schedule!r}; "
            "keep it at 6c80r"
        )


def _bvt_runtime_auto_arm_for_chunk(
    query: BvtQuery,
    chunk_tokens: int,
    *,
    compact_sm: bool,
    route_out_fp16: bool,
    allow_dual_atom: bool = True,
) -> str:
    """Resolve the concrete arm that BvtNativeTPMoE._run_chunk launches for arm=auto."""
    M = int(chunk_tokens)
    if allow_dual_atom and _is_dual_atom_decode_eligible(query, M):
        return "dec_n16"
    R = M * int(query.top_k)
    eff_regime0_max_r = _effective_regime0_max_r(
        int(query.regime0_max_r),
        tile_layout=query.tile_layout,
        compact_sm=compact_sm,
    )
    if M <= 128 and R <= eff_regime0_max_r:
        if query.tile_layout in ("hyb_4x32", "hyb_n32k64"):
            return "dec_n16"
        max_n8_r = 32 if compact_sm else 16
        return "dec_n8" if R <= max_n8_r else "dec_n16"
    if M <= int(query.regime1_max_m):
        min_8w_m = 6 if (compact_sm or query.tile_layout == "hyb_n32k64") else 16
        use_4w = (
            (not query.gated) or (M < min_8w_m) or (M >= int(query.m16_w1_4w_min_m))
        )
        return "m16_4w" if use_4w else "m16_8w"
    return "ws_fp16" if (route_out_fp16 or query.deterministic_prefill) else "ws_f32"


def _bvt_runtime_auto_arms_for_compact(
    query: BvtQuery, *, compact_sm: bool
) -> tuple[str, ...]:
    """Return the distinct concrete arms launched across runtime chunks for arm=auto."""
    tokens = int(query.num_tokens)
    route_out_fp16 = bool(query.route_out_fp16)
    inter_local = int(query.intermediate_size) // max(1, int(query.num_atoms))
    chunk_tokens = bvt_chunk_tokens(
        regime1_max_m=int(query.regime1_max_m),
        route_out_fp16=route_out_fp16,
        deterministic_prefill=bool(query.deterministic_prefill),
        arm="auto",
        experts=int(query.num_experts),
        hidden=int(query.hidden_size),
        intermediate=inter_local,
        gated=bool(query.gated),
    )
    if tokens <= chunk_tokens:
        return (
            _bvt_runtime_auto_arm_for_chunk(
                query,
                tokens,
                compact_sm=compact_sm,
                route_out_fp16=route_out_fp16,
                allow_dual_atom=True,
            ),
        )
    full_arm = _bvt_runtime_auto_arm_for_chunk(
        query,
        chunk_tokens,
        compact_sm=compact_sm,
        route_out_fp16=route_out_fp16,
        allow_dual_atom=False,
    )
    rem = tokens % chunk_tokens
    if rem == 0:
        return (full_arm,)
    rem_arm = _bvt_runtime_auto_arm_for_chunk(
        query,
        rem,
        compact_sm=compact_sm,
        route_out_fp16=route_out_fp16,
        allow_dual_atom=False,
    )
    return (full_arm,) if rem_arm == full_arm else (full_arm, rem_arm)


def _bvt_runtime_auto_resolution(query: BvtQuery, device) -> tuple[str, bool]:
    """Resolve arm=auto to (arm, uses_m16_w2) matching BvtNativeTPMoE dispatch."""
    if device is None:
        compact_arms = _bvt_runtime_auto_arms_for_compact(query, compact_sm=True)
        large_arms = _bvt_runtime_auto_arms_for_compact(query, compact_sm=False)
        all_arms = compact_arms + large_arms
        uses_m16 = any(a in ("m16_8w", "m16_4w") for a in all_arms)
        if len(compact_arms) == 1 and compact_arms == large_arms:
            return compact_arms[0], uses_m16
        return "auto", uses_m16
    sm_count = int(getattr(device, "sm_count", 0) or 0)
    compact_sm = getattr(device, "compute_capability", None) == (12, 1) or (
        (sm_count <= 64) if sm_count > 0 else _is_compact_sm_device(device)
    )
    arms = _bvt_runtime_auto_arms_for_compact(query, compact_sm=compact_sm)
    uses_m16 = any(a in ("m16_8w", "m16_4w") for a in arms)
    return (arms[0] if len(arms) == 1 else "auto"), uses_m16


def _bvt_equivalence_key(
    query: BvtQuery, device, config: BvtLaunchConfig
) -> FrozenMapping:
    payload = config.to_dict()
    uses_m16 = payload["arm"] in ("m16_8w", "m16_4w")
    if payload["arm"] == "auto":
        resolved_arm, uses_m16 = _bvt_runtime_auto_resolution(query, device)
        payload["arm"] = resolved_arm
    if not uses_m16:
        payload["m16_w2_schedule"] = "6c80r"
    return FrozenMapping(payload)


BVT_TUNING = TuningContract(
    component_id="moe.decode",
    query_schema_version=2,
    config_schema_version=1,
    candidate_contract_version=2,
    query_fields=frozenset(f.name for f in fields(BvtQuery)),
    config_fields=frozenset(f.name for f in fields(BvtLaunchConfig)),
    encode_query=lambda query: {
        f.name: getattr(query, f.name) for f in fields(BvtQuery)
    },
    encode_config=BvtLaunchConfig.to_dict,
    decode_config=BvtLaunchConfig.from_config,
    validate_query=_validate_bvt_query,
    validate_config=_validate_bvt_config,
    default_config=_bvt_default_config,
    knobs=_BVT_KNOBS,
    parameters=_bvt_parameter_space,
    equivalence_key=_bvt_equivalence_key,
)

__all__ = [
    "BVT_ARMS",
    "BVT_BACKEND",
    "BVT_M16_W2_SCHEDULES",
    "BVT_TUNING",
    "BVT_WS_F32_CHUNK_TOKENS",
    "BvtLaunchConfig",
    "BvtQuery",
    "bvt_chunk_tokens",
    "bvt_launch_spec",
]
