# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparationSession plan and custom op for SM120 fused activation + NVFP4 quantization."""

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

from ._fused_act_nvfp4 import (
    FUSED_ACT_NVFP4_MAX_M,
    _validate_fused_act_params,
    compile_fused_act_nvfp4,
    launch_fused_act_nvfp4,
)

FUSED_ACT_NVFP4_COMPONENT = "quantization.nvfp4_fused_act"


@dataclass(frozen=True, kw_only=True)
class FusedActCaps:
    """Static capacity and mode contract for SM120 fused activation + NVFP4 quantization."""

    device: torch.device | str
    max_m: int
    intermediate_size: int
    activation: str = "silu_and_mul"
    w13_layout: str = "w31"
    scale_layout: str = "swizzled_128x4"
    emit_act: bool = False
    dynamic_global_scale: bool = False
    per_row_global_scale: bool = False
    fast_math: bool = False
    use_pdl: bool = True


@dataclass(frozen=True, kw_only=True)
class FusedActNvfp4Query:
    max_m: int
    intermediate_size: int
    activation: str
    w13_layout: str
    scale_layout: str
    emit_act: bool
    dynamic_global_scale: bool
    per_row_global_scale: bool
    fast_math: bool
    use_pdl: bool

    def __post_init__(self) -> None:
        if (
            type(self.max_m) is not int
            or self.max_m < 1
            or self.max_m > FUSED_ACT_NVFP4_MAX_M
        ):
            raise ValueError(
                f"max_m must be an int in [1, {FUSED_ACT_NVFP4_MAX_M}], got {self.max_m!r}"
            )
        if self.dynamic_global_scale and self.per_row_global_scale:
            raise ValueError(
                "dynamic_global_scale and per_row_global_scale are mutually exclusive"
            )
        _validate_fused_act_params(
            intermediate_size=self.intermediate_size,
            activation=self.activation,
            w13_layout=self.w13_layout,
            scale_layout=self.scale_layout,
            dynamic_global_scale=self.dynamic_global_scale,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
        )


FUSED_ACT_TUNING = make_fixed_contract(
    component_id=FUSED_ACT_NVFP4_COMPONENT,
    query_type=FusedActNvfp4Query,
    backend="cute",
)


def _compile_query_payload(query: FusedActNvfp4Query) -> FrozenMapping:
    """Canonicalize ``max_m`` so capacity buckets share one compiled bundle."""
    payload = FUSED_ACT_TUNING.encode_query(query)
    payload["max_m"] = FUSED_ACT_NVFP4_MAX_M
    return FrozenMapping(payload)


@program_cache(scope="preparation")
def compile_fused_act_plan(payload, ordinal):
    q = FusedActNvfp4Query(**dict(payload))
    with torch.cuda.device(ordinal):
        return compile_fused_act_nvfp4(
            max_m=q.max_m,
            intermediate_size=q.intermediate_size,
            activation=q.activation,
            w13_layout=q.w13_layout,
            scale_layout=q.scale_layout,
            emit_act=q.emit_act,
            dynamic_global_scale=q.dynamic_global_scale,
            per_row_global_scale=q.per_row_global_scale,
            fast_math=q.fast_math,
            use_pdl=q.use_pdl,
            device_ordinal=int(ordinal),
        )


@dataclass(frozen=True)
class PreparedFusedActNvfp4:
    query: FusedActNvfp4Query
    device: torch.device
    bundle: object

    def run(
        self,
        x: torch.Tensor,
        fp4_out: torch.Tensor,
        scale_out: torch.Tensor,
        *,
        global_scale: torch.Tensor | None = None,
        global_scale_out: torch.Tensor | None = None,
        act_out: torch.Tensor | None = None,
        swiglu_limit: float | None = None,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
    ) -> None:
        q = self.query
        if isinstance(x, torch.Tensor) and x.ndim == 2 and int(x.shape[0]) > q.max_m:
            raise ValueError(
                f"runtime m={int(x.shape[0])} exceeds compiled max_m={q.max_m}"
            )
        launch_fused_act_nvfp4(
            x=x,
            fp4_out=fp4_out,
            scale_out=scale_out,
            activation=q.activation,
            w13_layout=q.w13_layout,
            global_scale=global_scale,
            global_scale_out=global_scale_out,
            act_out=act_out,
            scale_layout=q.scale_layout,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            fast_math=q.fast_math,
            use_pdl=q.use_pdl,
            max_m=None,
            compiled=self.bundle,
        )


@torch.library.custom_op(
    "b12x::fused_act_nvfp4",
    mutates_args=("fp4_out", "scale_out", "global_scale_out", "act_out"),
)
def fused_act_nvfp4_op(
    plan_handle: int,
    x: torch.Tensor,
    fp4_out: torch.Tensor,
    scale_out: torch.Tensor,
    global_scale: torch.Tensor | None,
    global_scale_out: torch.Tensor | None,
    act_out: torch.Tensor | None,
    swiglu_limit: float | None,
    swiglu_alpha: float | None,
    swiglu_beta: float | None,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, FUSED_ACT_NVFP4_COMPONENT, x.device).run(
        x,
        fp4_out,
        scale_out,
        global_scale=global_scale,
        global_scale_out=global_scale_out,
        act_out=act_out,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
    )


@fused_act_nvfp4_op.register_fake
def _fused_act_nvfp4_fake(
    plan_handle: int,
    x: torch.Tensor,
    fp4_out: torch.Tensor,
    scale_out: torch.Tensor,
    global_scale: torch.Tensor | None,
    global_scale_out: torch.Tensor | None,
    act_out: torch.Tensor | None,
    swiglu_limit: float | None,
    swiglu_alpha: float | None,
    swiglu_beta: float | None,
) -> None:
    pass


def plan_fused_act(caps: FusedActCaps, *, invocation=None, override=None) -> Plan:
    """Declare a prepared SM120 fused activation + NVFP4 quantization plan."""
    if not isinstance(caps, FusedActCaps):
        raise TypeError("caps must be quantization.nvfp4.FusedActCaps")
    if invocation:
        raise ValueError("fused_act_nvfp4 declarations carry no invocation metadata")
    act, eff_layout, _, _, _ = _validate_fused_act_params(
        intermediate_size=caps.intermediate_size,
        activation=caps.activation,
        w13_layout=caps.w13_layout,
        scale_layout=caps.scale_layout,
        dynamic_global_scale=bool(caps.dynamic_global_scale),
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
    )
    query = FusedActNvfp4Query(
        max_m=caps.max_m,
        intermediate_size=caps.intermediate_size,
        activation=act,
        w13_layout=eff_layout,
        scale_layout=str(caps.scale_layout),
        emit_act=bool(caps.emit_act),
        dynamic_global_scale=bool(caps.dynamic_global_scale),
        per_row_global_scale=bool(caps.per_row_global_scale),
        fast_math=bool(caps.fast_math),
        use_pdl=bool(caps.use_pdl),
    )
    device = torch.device(caps.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    compile_payload = _compile_query_payload(query)

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.quantization.nvfp4._fused_act_prep:compile_fused_act_plan",
                compile_payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        bundle = compile_fused_act_plan(compile_payload, detected.ordinal)
        load_programs(bundle)
        cuda_device = torch.device("cuda", detected.ordinal)
        return attach_programs(
            PreparedFusedActNvfp4(query, cuda_device, bundle),
            bundle,
        )

    return Plan(
        contract=FUSED_ACT_TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )


def run_fused_act(
    *,
    plan: Plan,
    x: torch.Tensor,
    fp4_out: torch.Tensor,
    scale_out: torch.Tensor,
    global_scale: torch.Tensor | None = None,
    global_scale_out: torch.Tensor | None = None,
    act_out: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
) -> None:
    """Execute a prepared SM120 fused activation + NVFP4 quantization plan."""
    fused_act_nvfp4_op(
        plan.handle,
        x,
        fp4_out,
        scale_out,
        global_scale,
        global_scale_out,
        act_out,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
