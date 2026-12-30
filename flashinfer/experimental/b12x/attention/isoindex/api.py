# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isoindex)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Public surface for :mod:`b12x.attention.isoindex`."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.preparation import Plan
from b12x.preparation.types import require_prepared

from ..._lib.gating import default_is_supported
from . import META
from ._preparation import Binding, IsoIndexPagedPool, make_plan
from ._tuning import (
    D_IDX,
    ISOINDEX_TUNING,
    PAGE_SIZE_GROUPS,
    IsoIndexConfig,
    IsoIndexQuery,
    plane_specs,
    validate_query,
)
from .reference import IsoIndexGauge, fit_centered_bures_gauge

_COMPONENT = "attention.isoindex"


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static contract for one prepared IsoIndex sparse selector family."""

    device: torch.device | str
    variant: str = "qsa"
    num_index_heads: int = 4
    group_size: int = 4
    budget_groups: int = 512
    lsb_bits: int = 4
    max_batch: int = 16
    max_groups: int = 32768
    signed_weights: bool = False
    apply_norm_rope: bool = False
    include_pack: bool = True


def plan(
    caps: Caps,
    *,
    invocation=None,
    override: IsoIndexConfig | None = None,
) -> Plan:
    """Declare a prepared IsoIndex sparse selector plan."""
    return make_plan(caps, invocation=invocation, override=override)


def bind(
    plan: Plan,
    *,
    scratch=(),
    pool: IsoIndexPagedPool,
    gauge: IsoIndexGauge,
    index_query: torch.Tensor,
    comp_block_table: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    selected_positions: torch.Tensor,
    head_weights: torch.Tensor | None = None,
    request_ids: torch.Tensor | None = None,
    q_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    z_param: float = 1.0,
    rms_eps: float = 1e-6,
) -> Binding:
    """Validate and bind live tensors to a prepared IsoIndex selection plan."""
    state = require_prepared(plan, _COMPONENT, index_query.device)
    return state.bind(
        plan=plan,
        scratch=scratch,
        pool=pool,
        gauge=gauge,
        index_query=index_query,
        comp_block_table=comp_block_table,
        query_positions=query_positions,
        sequence_lengths=sequence_lengths,
        selected_positions=selected_positions,
        head_weights=head_weights,
        request_ids=request_ids,
        q_norm_w=q_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        z_param=z_param,
        rms_eps=rms_eps,
    )


def run(binding: Binding) -> torch.Tensor:
    """Execute a bound prepared IsoIndex selection invocation."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be isoindex.Binding")
    state = require_prepared(binding.plan, _COMPONENT, binding.index_query.device)
    return state.run(binding)


def pack_groups(
    plan: Plan,
    *,
    pool: IsoIndexPagedPool,
    gauge: IsoIndexGauge,
    k_in: torch.Tensor,
    slot_mapping: torch.Tensor,
    from_raw: bool = False,
    group_pos: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    rope_cos: torch.Tensor | None = None,
    rope_sin: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
) -> None:
    """Pack compressed or raw index-key groups into ``IsoIndexPagedPool``."""
    state = require_prepared(plan, _COMPONENT, k_in.device)
    state.pack_groups(
        pool=pool,
        gauge=gauge,
        k_in=k_in,
        slot_mapping=slot_mapping,
        from_raw=from_raw,
        group_pos=group_pos,
        k_norm_w=k_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        rms_eps=rms_eps,
    )


def is_supported(device: torch.device | str | None = None) -> bool:
    return default_is_supported(device, requires=META.requires)


def supports(caps: Caps) -> bool:
    try:
        query = IsoIndexQuery(
            variant=str(caps.variant),
            num_index_heads=int(caps.num_index_heads),
            group_size=int(caps.group_size),
            budget_groups=int(caps.budget_groups),
            lsb_bits=int(caps.lsb_bits),
            max_batch=int(caps.max_batch),
            max_groups=int(caps.max_groups),
            signed_weights=bool(caps.signed_weights),
            apply_norm_rope=bool(caps.apply_norm_rope),
            include_pack=bool(caps.include_pack),
        )
        validate_query(query)
    except (TypeError, ValueError):
        return False
    return is_supported(caps.device)


def clear_caches() -> None:
    """Compiled programs live on prepared plans."""


__all__ = [
    "Binding",
    "Caps",
    "D_IDX",
    "ISOINDEX_TUNING",
    "IsoIndexConfig",
    "IsoIndexGauge",
    "IsoIndexPagedPool",
    "IsoIndexQuery",
    "PAGE_SIZE_GROUPS",
    "Plan",
    "bind",
    "clear_caches",
    "fit_centered_bures_gauge",
    "is_supported",
    "pack_groups",
    "plan",
    "plane_specs",
    "run",
    "supports",
]
