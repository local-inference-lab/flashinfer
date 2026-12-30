# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparationSession plan and custom op for SM120 fused gated RMSNorm + NVFP4 quantization."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.pdl import resolve_sm120_consumer_pdl
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    make_fixed_contract,
)
from b12x.preparation.types import (
    plan_from_handle,
    require_prepared,
    validate_fake_plan_handle,
)

from ._fused_gated_rmsnorm_nvfp4 import (
    FUSED_GATED_RMSNORM_NVFP4_MAX_M,
    _require_pdl_bool,
    _validate_params,
    compile_fused_gated_rmsnorm_nvfp4,
    launch_fused_gated_rmsnorm_nvfp4,
)

FUSED_GATED_RMSNORM_NVFP4_COMPONENT = "quantization.nvfp4_fused_gated_rmsnorm"


def _coerce_float_arg(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, not bool")
    if isinstance(value, torch.SymFloat):
        return value
    if isinstance(value, torch.SymInt):
        return torch.sym_float(value)
    return float(value)


@dataclass(frozen=True, kw_only=True)
class FusedGatedRmsNormCaps:
    """Static capacity and mode contract for SM120 fused gated RMSNorm + NVFP4 quantization."""

    device: torch.device | str
    max_m: int
    num_heads: int
    head_dim: int
    gate_activation: str = "silu"
    norm_before_gate: bool = True
    weight_per_head: bool = False
    weight_dtype: str = "bfloat16"
    round_normalized: bool = False
    bf16_weight: bool = False
    has_weight_offset: bool = False
    scale_layout: str = "swizzled_128x4"
    emit_normed: bool = False
    dynamic_global_scale: bool = False
    per_row_global_scale: bool = False
    has_live_rows: bool = False
    fp64_norm: bool = False
    fast_math: bool = False
    use_pdl: bool | None = None


@dataclass(frozen=True, kw_only=True)
class FusedGatedRmsNormNvfp4Query:
    max_m: int
    num_heads: int
    head_dim: int
    gate_activation: str
    norm_before_gate: bool
    weight_per_head: bool
    weight_dtype: str
    round_normalized: bool
    bf16_weight: bool
    has_weight_offset: bool
    scale_layout: str
    emit_normed: bool
    dynamic_global_scale: bool
    per_row_global_scale: bool
    has_live_rows: bool
    fp64_norm: bool
    fast_math: bool
    use_pdl: bool

    def __post_init__(self) -> None:
        if (
            type(self.max_m) is not int
            or self.max_m < 1
            or self.max_m > FUSED_GATED_RMSNORM_NVFP4_MAX_M
        ):
            raise ValueError(
                f"max_m must be an int in [1, {FUSED_GATED_RMSNORM_NVFP4_MAX_M}], "
                f"got {self.max_m!r}"
            )
        _require_pdl_bool(self.use_pdl)
        _validate_params(
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            gate_activation=self.gate_activation,
            weight_dtype=self.weight_dtype,
            scale_layout=self.scale_layout,
            round_normalized=self.round_normalized,
            bf16_weight=self.bf16_weight,
            dynamic_global_scale=self.dynamic_global_scale,
            per_row_global_scale=self.per_row_global_scale,
        )


FUSED_GATED_RMSNORM_TUNING = make_fixed_contract(
    component_id=FUSED_GATED_RMSNORM_NVFP4_COMPONENT,
    query_type=FusedGatedRmsNormNvfp4Query,
    backend="cute",
)


def _compile_query_payload(query: FusedGatedRmsNormNvfp4Query) -> FrozenMapping:
    """Canonicalize ``max_m`` so capacity buckets share one compiled bundle."""
    payload = FUSED_GATED_RMSNORM_TUNING.encode_query(query)
    payload["max_m"] = FUSED_GATED_RMSNORM_NVFP4_MAX_M
    return FrozenMapping(payload)


@program_cache(scope="preparation")
def compile_fused_gated_rmsnorm_plan(payload, ordinal):
    q = FusedGatedRmsNormNvfp4Query(**dict(payload))
    with torch.cuda.device(ordinal):
        return compile_fused_gated_rmsnorm_nvfp4(
            max_m=q.max_m,
            num_heads=q.num_heads,
            head_dim=q.head_dim,
            gate_activation=q.gate_activation,
            norm_before_gate=q.norm_before_gate,
            weight_per_head=q.weight_per_head,
            weight_dtype=q.weight_dtype,
            round_normalized=q.round_normalized,
            bf16_weight=q.bf16_weight,
            has_weight_offset=q.has_weight_offset,
            scale_layout=q.scale_layout,
            emit_normed=q.emit_normed,
            dynamic_global_scale=q.dynamic_global_scale,
            per_row_global_scale=q.per_row_global_scale,
            has_live_rows=q.has_live_rows,
            fp64_norm=q.fp64_norm,
            fast_math=q.fast_math,
            use_pdl=q.use_pdl,
            device_ordinal=int(ordinal),
        )


@dataclass(frozen=True)
class PreparedFusedGatedRmsNormNvfp4:
    query: FusedGatedRmsNormNvfp4Query
    device: torch.device
    bundle: object

    def run(
        self,
        hidden: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        fp4_out: torch.Tensor,
        scale_out: torch.Tensor,
        *,
        global_scale: torch.Tensor | None = None,
        global_scale_out: torch.Tensor | None = None,
        normed_out: torch.Tensor | None = None,
        live_rows: torch.Tensor | None = None,
        eps: float = 1e-6,
        weight_offset: float = 0.0,
    ) -> None:
        q = self.query
        if (
            isinstance(hidden, torch.Tensor)
            and hidden.ndim in (2, 3)
            and int(hidden.shape[0]) > q.max_m
        ):
            raise ValueError(
                f"runtime m={int(hidden.shape[0])} exceeds compiled max_m={q.max_m}"
            )
        launch_fused_gated_rmsnorm_nvfp4(
            hidden=hidden,
            gate=gate,
            weight=weight,
            fp4_out=fp4_out,
            scale_out=scale_out,
            global_scale=global_scale,
            global_scale_out=global_scale_out,
            normed_out=normed_out,
            live_rows=live_rows,
            eps=eps,
            gate_activation=q.gate_activation,
            norm_before_gate=q.norm_before_gate,
            round_normalized=q.round_normalized,
            bf16_weight=q.bf16_weight,
            weight_offset=weight_offset,
            scale_layout=q.scale_layout,
            fp64_norm=q.fp64_norm,
            fast_math=q.fast_math,
            use_pdl=q.use_pdl,
            max_m=None,
            compiled=self.bundle,
        )


@torch.library.custom_op(
    "b12x::fused_gated_rmsnorm_nvfp4",
    mutates_args=("fp4_out", "scale_out", "global_scale_out", "normed_out"),
)
def fused_gated_rmsnorm_nvfp4_op(
    plan_handle: int,
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    fp4_out: torch.Tensor,
    scale_out: torch.Tensor,
    global_scale: torch.Tensor | None,
    global_scale_out: torch.Tensor | None,
    normed_out: torch.Tensor | None,
    live_rows: torch.Tensor | None,
    eps: float,
    weight_offset: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, FUSED_GATED_RMSNORM_NVFP4_COMPONENT, hidden.device).run(
        hidden,
        gate,
        weight,
        fp4_out,
        scale_out,
        global_scale=global_scale,
        global_scale_out=global_scale_out,
        normed_out=normed_out,
        live_rows=live_rows,
        eps=eps,
        weight_offset=weight_offset,
    )


@fused_gated_rmsnorm_nvfp4_op.register_fake
def _fused_gated_rmsnorm_nvfp4_fake(
    plan_handle: int,
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    fp4_out: torch.Tensor,
    scale_out: torch.Tensor,
    global_scale: torch.Tensor | None,
    global_scale_out: torch.Tensor | None,
    normed_out: torch.Tensor | None,
    live_rows: torch.Tensor | None,
    eps: float,
    weight_offset: float,
) -> None:
    validate_fake_plan_handle(
        plan_handle,
        FUSED_GATED_RMSNORM_NVFP4_COMPONENT,
        op_name="fused_gated_rmsnorm_nvfp4",
    )


def plan_fused_gated_rmsnorm(
    caps: FusedGatedRmsNormCaps, *, invocation=None, override=None
) -> Plan:
    """Declare a prepared SM120 fused gated RMSNorm + NVFP4 quantization plan."""
    if not isinstance(caps, FusedGatedRmsNormCaps):
        raise TypeError("caps must be quantization.nvfp4.FusedGatedRmsNormCaps")
    if invocation:
        raise ValueError(
            "fused_gated_rmsnorm_nvfp4 declarations carry no invocation metadata"
        )
    nh, hd, gact, wdt, slayout = _validate_params(
        num_heads=caps.num_heads,
        head_dim=caps.head_dim,
        gate_activation=caps.gate_activation,
        weight_dtype=caps.weight_dtype,
        scale_layout=caps.scale_layout,
        round_normalized=bool(caps.round_normalized),
        bf16_weight=bool(caps.bf16_weight),
        dynamic_global_scale=bool(caps.dynamic_global_scale),
        per_row_global_scale=bool(caps.per_row_global_scale),
    )
    device = torch.device(caps.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    resolved_pdl = resolve_sm120_consumer_pdl(device, caps.use_pdl, default=True)
    query = FusedGatedRmsNormNvfp4Query(
        max_m=caps.max_m,
        num_heads=nh,
        head_dim=hd,
        gate_activation=gact,
        norm_before_gate=bool(caps.norm_before_gate),
        weight_per_head=bool(caps.weight_per_head),
        weight_dtype=wdt,
        round_normalized=bool(caps.round_normalized),
        bf16_weight=bool(caps.bf16_weight),
        has_weight_offset=bool(caps.has_weight_offset),
        scale_layout=slayout,
        emit_normed=bool(caps.emit_normed),
        dynamic_global_scale=bool(caps.dynamic_global_scale),
        per_row_global_scale=bool(caps.per_row_global_scale),
        has_live_rows=bool(caps.has_live_rows),
        fp64_norm=bool(caps.fp64_norm),
        fast_math=bool(caps.fast_math),
        use_pdl=resolved_pdl,
    )

    compile_payload = _compile_query_payload(query)

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.quantization.nvfp4._fused_gated_rmsnorm_prep:"
                "compile_fused_gated_rmsnorm_plan",
                compile_payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        bundle = compile_fused_gated_rmsnorm_plan(compile_payload, detected.ordinal)
        load_programs(bundle)
        cuda_device = torch.device("cuda", detected.ordinal)
        return attach_programs(
            PreparedFusedGatedRmsNormNvfp4(query, cuda_device, bundle),
            bundle,
        )

    return Plan(
        contract=FUSED_GATED_RMSNORM_TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )


def run_fused_gated_rmsnorm(
    *,
    plan: Plan,
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    fp4_out: torch.Tensor,
    scale_out: torch.Tensor,
    global_scale: torch.Tensor | None = None,
    global_scale_out: torch.Tensor | None = None,
    normed_out: torch.Tensor | None = None,
    live_rows: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> None:
    """Execute a prepared SM120 fused gated RMSNorm + NVFP4 quantization plan."""
    fused_gated_rmsnorm_nvfp4_op(
        plan.handle,
        hidden,
        gate,
        weight,
        fp4_out,
        scale_out,
        global_scale,
        global_scale_out,
        normed_out,
        live_rows,
        _coerce_float_arg("eps", eps),
        _coerce_float_arg("weight_offset", weight_offset),
    )
