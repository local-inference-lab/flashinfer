# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparationSession plan and custom op for SM120 fused RMSNorm + MXFP8 quantization."""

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

from ._fused_rmsnorm_mxfp8 import (
    FUSED_RMSNORM_MXFP8_K_ALIGN,
    FUSED_RMSNORM_MXFP8_MAX_K,
    FUSED_RMSNORM_MXFP8_MIN_K,
    FUSED_RMSNORM_MXFP8_SCALE_LAYOUTS,
    FusedRmsNormMxfp8Outputs,
    PreparedFusedRmsNormMxfp8,
    compile_fused_rmsnorm_mxfp8,
)

FUSED_RMSNORM_MXFP8_COMPONENT = "quantization.mxfp8_fused_rmsnorm"
_ACT_DTYPES = ("bfloat16", "float16")
_WEIGHT_DTYPES = ("bfloat16", "float16", "float32")


def _coerce_float_arg(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, not bool")
    if isinstance(value, torch.SymFloat):
        return value
    if isinstance(value, torch.SymInt):
        return torch.sym_float(value)
    return float(value)


def _validate_fused_rmsnorm_params(
    *,
    k: int,
    act_dtype: str,
    weight_dtype: str,
    scale_layout: str,
    emit_scale_rows: bool,
) -> tuple[int, str, str, str]:
    if (
        type(k) is not int
        or k < FUSED_RMSNORM_MXFP8_MIN_K
        or k > FUSED_RMSNORM_MXFP8_MAX_K
        or k % FUSED_RMSNORM_MXFP8_K_ALIGN != 0
    ):
        raise ValueError(
            f"k must be an int in [{FUSED_RMSNORM_MXFP8_MIN_K}, "
            f"{FUSED_RMSNORM_MXFP8_MAX_K}] divisible by "
            f"{FUSED_RMSNORM_MXFP8_K_ALIGN}, got {k!r}"
        )
    if act_dtype not in _ACT_DTYPES:
        raise ValueError(f"act_dtype must be in {_ACT_DTYPES}, got {act_dtype!r}")
    if weight_dtype not in _WEIGHT_DTYPES:
        raise ValueError(
            f"weight_dtype must be in {_WEIGHT_DTYPES}, got {weight_dtype!r}"
        )
    if scale_layout not in FUSED_RMSNORM_MXFP8_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be in {FUSED_RMSNORM_MXFP8_SCALE_LAYOUTS}, "
            f"got {scale_layout!r}"
        )
    if emit_scale_rows and scale_layout == "linear":
        raise ValueError(
            "emit_scale_rows=True is redundant with scale_layout='linear'; "
            "use scale_out directly"
        )
    return int(k), str(act_dtype), str(weight_dtype), str(scale_layout)


@dataclass(frozen=True, kw_only=True)
class FusedRmsNormCaps:
    """Static geometry and mode contract for SM120 fused RMSNorm + MXFP8 quantization."""

    device: torch.device | str
    k: int
    act_dtype: str = "bfloat16"
    weight_dtype: str = "bfloat16"
    scale_layout: str = "swizzled_128x4"
    fuse_residual: bool = False
    emit_normed: bool = False
    emit_scale_rows: bool = False
    fp64_norm: bool = False
    use_pdl: bool | None = None


@dataclass(frozen=True, kw_only=True)
class FusedRmsNormMxfp8Query:
    k: int
    act_dtype: str
    weight_dtype: str
    scale_layout: str
    fuse_residual: bool
    emit_normed: bool
    emit_scale_rows: bool
    fp64_norm: bool
    use_pdl: bool

    def __post_init__(self) -> None:
        _validate_fused_rmsnorm_params(
            k=self.k,
            act_dtype=self.act_dtype,
            weight_dtype=self.weight_dtype,
            scale_layout=self.scale_layout,
            emit_scale_rows=bool(self.emit_scale_rows),
        )
        if not isinstance(self.use_pdl, bool):
            raise TypeError(
                f"use_pdl must be a bool, got {type(self.use_pdl).__name__}"
            )


FUSED_RMSNORM_TUNING = make_fixed_contract(
    component_id=FUSED_RMSNORM_MXFP8_COMPONENT,
    query_type=FusedRmsNormMxfp8Query,
    backend="cute",
)


@program_cache(scope="preparation")
def compile_fused_rmsnorm_plan(payload, ordinal):
    q = FusedRmsNormMxfp8Query(**dict(payload))
    with torch.cuda.device(ordinal):
        return compile_fused_rmsnorm_mxfp8(
            int(ordinal),
            q.k,
            act_dtype=q.act_dtype,  # type: ignore[arg-type]
            weight_dtype=q.weight_dtype,  # type: ignore[arg-type]
            scale_layout=q.scale_layout,  # type: ignore[arg-type]
            fuse_residual=q.fuse_residual,
            emit_normed=q.emit_normed,
            emit_scale_rows=q.emit_scale_rows,
            fp64_norm=q.fp64_norm,
            use_pdl=q.use_pdl,
        )


@dataclass(frozen=True)
class PreparedFusedRmsNormMxfp8State:
    query: FusedRmsNormMxfp8Query
    device: torch.device
    prepared: PreparedFusedRmsNormMxfp8

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        q_out: torch.Tensor,
        scale_out: torch.Tensor,
        *,
        residual: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        normed_out: torch.Tensor | None = None,
        scale_rows_out: torch.Tensor | None = None,
        eps: float = 1e-6,
        weight_offset: float = 0.0,
        min_amax: float = 0.0,
        runtime_m: int | None = None,
    ) -> None:
        outputs = FusedRmsNormMxfp8Outputs(
            q_out=q_out,
            scale_out=scale_out,
            residual_out=residual_out,
            normed_out=normed_out,
            scale_rows_out=scale_rows_out,
        )
        self.prepared.run(
            x,
            weight,
            residual=residual,
            eps=eps,
            weight_offset=weight_offset,
            min_amax=min_amax,
            scale_dtype=scale_out.dtype,
            runtime_m=runtime_m,
            outputs=outputs,
        )


@torch.library.custom_op(
    "b12x::fused_rmsnorm_mxfp8",
    mutates_args=(
        "q_out",
        "scale_out",
        "residual_out",
        "normed_out",
        "scale_rows_out",
    ),
)
def fused_rmsnorm_mxfp8_op(
    plan_handle: int,
    x: torch.Tensor,
    weight: torch.Tensor,
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    residual: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    normed_out: torch.Tensor | None,
    scale_rows_out: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    min_amax: float,
    runtime_m: int | None,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, FUSED_RMSNORM_MXFP8_COMPONENT, x.device).run(
        x,
        weight,
        q_out,
        scale_out,
        residual=residual,
        residual_out=residual_out,
        normed_out=normed_out,
        scale_rows_out=scale_rows_out,
        eps=eps,
        weight_offset=weight_offset,
        min_amax=min_amax,
        runtime_m=runtime_m,
    )


@fused_rmsnorm_mxfp8_op.register_fake
def _fused_rmsnorm_mxfp8_fake(
    plan_handle: int,
    x: torch.Tensor,
    weight: torch.Tensor,
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    residual: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    normed_out: torch.Tensor | None,
    scale_rows_out: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    min_amax: float,
    runtime_m: int | None,
) -> None:
    validate_fake_plan_handle(
        plan_handle,
        FUSED_RMSNORM_MXFP8_COMPONENT,
        op_name="fused_rmsnorm_mxfp8",
    )


def plan_fused_rmsnorm(
    caps: FusedRmsNormCaps, *, invocation=None, override=None
) -> Plan:
    """Declare a prepared SM120 fused RMSNorm + MXFP8 quantization plan."""
    if not isinstance(caps, FusedRmsNormCaps):
        raise TypeError("caps must be quantization.mxfp8.FusedRmsNormCaps")
    if invocation:
        raise ValueError(
            "fused_rmsnorm_mxfp8 declarations carry no invocation metadata"
        )
    k, act_dtype, weight_dtype, scale_layout = _validate_fused_rmsnorm_params(
        k=caps.k,
        act_dtype=caps.act_dtype,
        weight_dtype=caps.weight_dtype,
        scale_layout=caps.scale_layout,
        emit_scale_rows=bool(caps.emit_scale_rows),
    )
    device = torch.device(caps.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    resolved_pdl = resolve_sm120_consumer_pdl(
        device,
        caps.use_pdl,
        env_var="B12X_FUSED_RMSNORM_MXFP8_PDL",
        default=True,
    )
    query = FusedRmsNormMxfp8Query(
        k=k,
        act_dtype=act_dtype,
        weight_dtype=weight_dtype,
        scale_layout=scale_layout,
        fuse_residual=bool(caps.fuse_residual),
        emit_normed=bool(caps.emit_normed),
        emit_scale_rows=bool(caps.emit_scale_rows),
        fp64_norm=bool(caps.fp64_norm),
        use_pdl=resolved_pdl,
    )

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.quantization.mxfp8._fused_rmsnorm_prep:compile_fused_rmsnorm_plan",
                FUSED_RMSNORM_TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        prepared = compile_fused_rmsnorm_plan(
            FUSED_RMSNORM_TUNING.encode_query(query), detected.ordinal
        )
        load_programs(prepared)
        cuda_device = torch.device("cuda", detected.ordinal)
        return attach_programs(
            PreparedFusedRmsNormMxfp8State(query, cuda_device, prepared),
            prepared,
        )

    return Plan(
        contract=FUSED_RMSNORM_TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )


def run_fused_rmsnorm(
    *,
    plan: Plan,
    x: torch.Tensor,
    weight: torch.Tensor,
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    normed_out: torch.Tensor | None = None,
    scale_rows_out: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    min_amax: float = 0.0,
    runtime_m: int | None = None,
) -> None:
    """Execute a prepared SM120 fused RMSNorm + MXFP8 quantization plan."""
    fused_rmsnorm_mxfp8_op(
        plan.handle,
        x,
        weight,
        q_out,
        scale_out,
        residual,
        residual_out,
        normed_out,
        scale_rows_out,
        _coerce_float_arg("eps", eps),
        _coerce_float_arg("weight_offset", weight_offset),
        _coerce_float_arg("min_amax", min_amax),
        runtime_m,
    )
