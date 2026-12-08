# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Public surface for :mod:`b12x.moe.situ_moe`."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.preparation import Plan
from b12x.preparation.types import require_prepared

from ..._lib.gating import default_is_supported
from . import META
from ._scales import (
    PreparedCsfScales,
    PreparedMxfp8Scale,
    partition_csf_slab_offsets,
    prepare_csf_scales,
    prepare_mxfp8_scale,
)
from ._tuning import SituMoeConfig, SituMoeQuery, validate_query

_COMPONENT = "moe.situ_moe"


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static contract for one SM120/SM121 fused route-weighted SiTU MoE family."""

    device: torch.device | str
    weight_format: str  # "nvfp4" or "mxfp8"
    hidden: int
    intermediate: int
    num_experts: int
    top_k: int
    max_tokens: int
    has_csf: bool = False
    deterministic_output: bool = False


@dataclass(frozen=True)
class Binding:
    """Bound tensors and cached CuTe operand views for one prepared ``situ_moe`` invocation."""

    plan: Plan
    x: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    output: torch.Tensor
    g13: torch.Tensor | None
    g2: torch.Tensor | None
    s13_exc: torch.Tensor | None
    s13_slab_offsets: torch.Tensor | None
    s2_exc: torch.Tensor | None
    s2_slab_offsets: torch.Tensor | None
    scratch_views: dict[str, torch.Tensor]
    _operands: object = None
    _retained_tensors: tuple[torch.Tensor, ...] = ()


def plan(caps: Caps, *, invocation=None, override: SituMoeConfig | None = None) -> Plan:
    """Declare a prepared SiTU MoE execution plan."""
    from ._preparation import make_plan

    return make_plan(caps, invocation=invocation, override=override)


def bind(
    plan: Plan,
    *,
    scratch=(),
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor | PreparedCsfScales | PreparedMxfp8Scale,
    w2: torch.Tensor,
    s2: torch.Tensor | PreparedCsfScales | PreparedMxfp8Scale,
    output: torch.Tensor,
    g13: torch.Tensor | None = None,
    g2: torch.Tensor | None = None,
) -> Binding:
    """Bind live activation, routing, weight, and scratch tensors to a prepared plan.

    Performs O(1) metadata-only validation with zero D2H stream syncs and zero
    GPU allocations, making ``bind()`` unconditionally safe for hot-path re-binding
    and CUDA-graph capture. Weight scales must be prepared once at load time:
      - ``has_csf=True``: pass ``PreparedCsfScales`` (from ``prepare_csf_scales(CsfSource)``,
        or constructed from raw components via ``partition_csf_slab_offsets()`` ->
        ``PreparedCsfScales(...)``)
      - ``weight_format="mxfp8"``: pass ``PreparedMxfp8Scale`` (from ``prepare_mxfp8_scale()``)
      - dense NVFP4 (``has_csf=False``): pass contiguous ``uint8`` / ``float8_e4m3fn`` tensors
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    state = require_prepared(plan, _COMPONENT, x.device)
    return state.bind(
        plan=plan,
        scratch=scratch,
        x=x,
        ids=ids,
        weights=weights,
        w13=w13,
        s13=s13,
        w2=w2,
        s2=s2,
        output=output,
        g13=g13,
        g2=g2,
    )


def run(binding: Binding) -> torch.Tensor:
    """Execute a bound prepared SiTU MoE plan."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be situ_moe.Binding")
    return require_prepared(binding.plan, _COMPONENT, binding.x.device).run(binding)


def is_supported(device=None) -> bool:
    """Return True if the target CUDA device supports SM120/SM121 SiTU MoE."""
    return default_is_supported(device, requires=META.requires)


def supports(
    *,
    weight_format: str,
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    max_tokens: int,
    has_csf: bool = False,
    deterministic_output: bool = False,
) -> bool:
    """Return True if the requested geometry and quantization format are supported."""
    try:
        validate_query(
            SituMoeQuery(
                weight_format=weight_format,
                hidden=int(hidden),
                intermediate=int(intermediate),
                num_experts=int(num_experts),
                top_k=int(top_k),
                max_tokens=int(max_tokens),
                has_csf=bool(has_csf),
                deterministic_output=bool(deterministic_output),
                sm_count=1,
            )
        )
    except (TypeError, ValueError):
        return False
    return True


def clear_caches() -> None:
    """Compiled programs live on prepared plans."""


__all__ = [
    "Binding",
    "Caps",
    "Plan",
    "PreparedCsfScales",
    "PreparedMxfp8Scale",
    "SituMoeConfig",
    "SituMoeQuery",
    "bind",
    "clear_caches",
    "is_supported",
    "partition_csf_slab_offsets",
    "plan",
    "prepare_csf_scales",
    "prepare_mxfp8_scale",
    "run",
    "supports",
]
