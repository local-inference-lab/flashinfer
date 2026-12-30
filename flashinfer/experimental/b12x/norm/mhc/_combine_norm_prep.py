# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparationSession plan and custom op for SM120 fused mHC combine + RMSNorm + MXFP8."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    make_fixed_contract,
)
from b12x.preparation.types import plan_from_handle, require_prepared

from ._fused_mhc_combine_norm_mxfp8 import (
    FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS,
    _validate_params,
    compile_fused_mhc_combine_norm_mxfp8,
    launch_fused_mhc_combine_norm_mxfp8,
)

FUSED_MHC_COMBINE_NORM_MXFP8_COMPONENT = "norm.mhc_combine_norm_mxfp8"


@dataclass(frozen=True, kw_only=True)
class FusedMhcCombineNormMxfp8Caps:
    """Static capacity and mode contract for SM120 fused 4-stream mHC combine + RMSNorm + MXFP8."""

    device: torch.device | str
    max_tokens: int
    hidden_size: int
    has_pre_mix: bool = True
    pre_mix_dtype: torch.dtype | str = "float32"
    weight_dtype: torch.dtype | str = "bfloat16"
    norm_precision: str = "fp32"
    scale_layout: str = "swizzled_128x4"
    round_combined: bool = True
    eps_outside_sqrt: bool = False
    emit_norm_bf16: bool = False
    emit_combined_bf16: bool = False
    min_amax: float = 0.0
    use_pdl: bool = True


@dataclass(frozen=True, kw_only=True)
class FusedMhcCombineNormMxfp8Query:
    max_tokens: int
    hidden_size: int
    has_pre_mix: bool
    pre_mix_dtype: str
    weight_dtype: str
    norm_precision: str
    scale_layout: str
    round_combined: bool
    eps_outside_sqrt: bool
    emit_norm_bf16: bool
    emit_combined_bf16: bool
    min_amax: float
    use_pdl: bool

    def __post_init__(self) -> None:
        if (
            type(self.max_tokens) is not int
            or self.max_tokens < 1
            or self.max_tokens > FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS
        ):
            raise ValueError(
                f"max_tokens must be in [1, {FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS}], "
                f"got {self.max_tokens!r}"
            )
        _validate_params(
            hidden_size=self.hidden_size,
            norm_precision=self.norm_precision,
            scale_layout=self.scale_layout,
            weight_dtype=self.weight_dtype,
            pre_mix_dtype=self.pre_mix_dtype,
            min_amax=self.min_amax,
        )


COMBINE_NORM_MXFP8_TUNING = make_fixed_contract(
    component_id=FUSED_MHC_COMBINE_NORM_MXFP8_COMPONENT,
    query_type=FusedMhcCombineNormMxfp8Query,
    backend="cute",
)


def _compile_query_payload(query: FusedMhcCombineNormMxfp8Query) -> FrozenMapping:
    """Canonicalize ``max_tokens`` so capacity buckets share one compiled bundle."""
    payload = COMBINE_NORM_MXFP8_TUNING.encode_query(query)
    payload["max_tokens"] = FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS
    return FrozenMapping(payload)


@program_cache(scope="preparation")
def compile_combine_norm_mxfp8_plan(payload, ordinal):
    q = FusedMhcCombineNormMxfp8Query(**dict(payload))
    with torch.cuda.device(ordinal):
        return compile_fused_mhc_combine_norm_mxfp8(
            max_tokens=q.max_tokens,
            hidden_size=q.hidden_size,
            has_pre_mix=q.has_pre_mix,
            pre_mix_dtype=q.pre_mix_dtype,
            weight_dtype=q.weight_dtype,
            norm_precision=q.norm_precision,
            scale_layout=q.scale_layout,
            round_combined=q.round_combined,
            eps_outside_sqrt=q.eps_outside_sqrt,
            emit_norm_bf16=q.emit_norm_bf16,
            emit_combined_bf16=q.emit_combined_bf16,
            min_amax=q.min_amax,
            use_pdl=q.use_pdl,
            device_ordinal=int(ordinal),
        )


@dataclass(frozen=True)
class PreparedMhcCombineNormMxfp8:
    query: FusedMhcCombineNormMxfp8Query
    device: torch.device
    bundle: object

    def run(
        self,
        state: torch.Tensor,
        norm_weight: torch.Tensor,
        fp8_out: torch.Tensor,
        scale_out: torch.Tensor,
        *,
        pre_mix: torch.Tensor | None = None,
        norm_out: torch.Tensor | None = None,
        combined_out: torch.Tensor | None = None,
        eps: float = 1e-6,
        weight_offset: float = 0.0,
    ) -> None:
        q = self.query
        if (
            isinstance(state, torch.Tensor)
            and state.ndim == 3
            and int(state.shape[0]) > q.max_tokens
        ):
            raise ValueError(
                f"runtime num_tokens={int(state.shape[0])} exceeds compiled max_tokens={q.max_tokens}"
            )
        launch_fused_mhc_combine_norm_mxfp8(
            state,
            norm_weight,
            fp8_out,
            scale_out,
            pre_mix=pre_mix,
            norm_out=norm_out,
            combined_out=combined_out,
            eps=eps,
            weight_offset=weight_offset,
            norm_precision=q.norm_precision,
            scale_layout=q.scale_layout,
            round_combined=q.round_combined,
            eps_outside_sqrt=q.eps_outside_sqrt,
            min_amax=q.min_amax,
            use_pdl=q.use_pdl,
            max_tokens=None,
            compiled=self.bundle,
        )


@torch.library.custom_op(
    "b12x::fused_mhc_combine_norm_mxfp8",
    mutates_args=("fp8_out", "scale_out", "norm_out", "combined_out"),
)
def fused_mhc_combine_norm_mxfp8_op(
    plan_handle: int,
    state: torch.Tensor,
    norm_weight: torch.Tensor,
    fp8_out: torch.Tensor,
    scale_out: torch.Tensor,
    pre_mix: torch.Tensor | None,
    norm_out: torch.Tensor | None,
    combined_out: torch.Tensor | None,
    eps: float,
    weight_offset: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, FUSED_MHC_COMBINE_NORM_MXFP8_COMPONENT, state.device).run(
        state,
        norm_weight,
        fp8_out,
        scale_out,
        pre_mix=pre_mix,
        norm_out=norm_out,
        combined_out=combined_out,
        eps=eps,
        weight_offset=weight_offset,
    )


@fused_mhc_combine_norm_mxfp8_op.register_fake
def _fused_mhc_combine_norm_mxfp8_fake(
    plan_handle: int,
    state: torch.Tensor,
    norm_weight: torch.Tensor,
    fp8_out: torch.Tensor,
    scale_out: torch.Tensor,
    pre_mix: torch.Tensor | None,
    norm_out: torch.Tensor | None,
    combined_out: torch.Tensor | None,
    eps: float,
    weight_offset: float,
) -> None:
    pass


def plan_combine_norm_mxfp8(
    caps: FusedMhcCombineNormMxfp8Caps,
    *,
    invocation=None,
    override=None,
) -> Plan:
    """Declare a prepared SM120 fused 4-stream mHC combine + RMSNorm + MXFP8 plan."""
    if not isinstance(caps, FusedMhcCombineNormMxfp8Caps):
        raise TypeError("caps must be norm.mhc.FusedMhcCombineNormMxfp8Caps")
    if invocation:
        raise ValueError(
            "fused_mhc_combine_norm_mxfp8 declarations carry no invocation metadata"
        )
    has_pre_mix = bool(caps.has_pre_mix)
    pre_mix_dtype = (
        str(caps.pre_mix_dtype).removeprefix("torch.") if has_pre_mix else "float32"
    )
    weight_dtype = str(caps.weight_dtype).removeprefix("torch.")
    hd, np_s, sl_s, wdt, pmdt, min_amax_f = _validate_params(
        hidden_size=caps.hidden_size,
        norm_precision=caps.norm_precision,
        scale_layout=caps.scale_layout,
        weight_dtype=weight_dtype,
        pre_mix_dtype=pre_mix_dtype,
        min_amax=caps.min_amax,
    )
    query = FusedMhcCombineNormMxfp8Query(
        max_tokens=caps.max_tokens,
        hidden_size=hd,
        has_pre_mix=has_pre_mix,
        pre_mix_dtype=pmdt,
        weight_dtype=wdt,
        norm_precision=np_s,
        scale_layout=sl_s,
        round_combined=bool(caps.round_combined),
        eps_outside_sqrt=bool(caps.eps_outside_sqrt),
        emit_norm_bf16=bool(caps.emit_norm_bf16),
        emit_combined_bf16=bool(caps.emit_combined_bf16),
        min_amax=min_amax_f,
        use_pdl=bool(caps.use_pdl),
    )
    device = torch.device(caps.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    compile_payload = _compile_query_payload(query)

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.norm.mhc._combine_norm_prep:compile_combine_norm_mxfp8_plan",
                compile_payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        bundle = compile_combine_norm_mxfp8_plan(compile_payload, detected.ordinal)
        load_programs(bundle)
        cuda_device = torch.device("cuda", detected.ordinal)
        return attach_programs(
            PreparedMhcCombineNormMxfp8(query, cuda_device, bundle),
            bundle,
        )

    return Plan(
        contract=COMBINE_NORM_MXFP8_TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )


def run_combine_norm_mxfp8(
    *,
    plan: Plan,
    state: torch.Tensor,
    norm_weight: torch.Tensor,
    fp8_out: torch.Tensor,
    scale_out: torch.Tensor,
    pre_mix: torch.Tensor | None = None,
    norm_out: torch.Tensor | None = None,
    combined_out: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> None:
    """Execute a prepared SM120 fused 4-stream mHC combine + RMSNorm + MXFP8 plan."""
    fused_mhc_combine_norm_mxfp8_op(
        plan.handle,
        state,
        norm_weight,
        fp8_out,
        scale_out,
        pre_mix,
        norm_out,
        combined_out,
        float(eps),
        float(weight_offset),
    )
