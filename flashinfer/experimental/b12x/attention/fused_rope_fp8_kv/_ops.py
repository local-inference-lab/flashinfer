# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch compiler custom op boundary for prepared fused QK(V)-Norm/RoPE/FP8-Q/KV write."""

from __future__ import annotations

import torch

from b12x.preparation.types import (
    plan_from_handle,
    require_prepared,
    validate_fake_plan_handle,
)

from ._tuning import COMPONENT_ID


@torch.library.custom_op(
    "b12x::fused_rope_fp8_kv_write",
    mutates_args=("k_cache", "v_cache", "q_out", "q_fp8_out", "k_out", "v_out"),
)
def fused_rope_fp8_kv_write_op(
    plan_handle: int,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_out: torch.Tensor | None,
    q_fp8_out: torch.Tensor | None,
    k_out: torch.Tensor | None,
    v_out: torch.Tensor | None,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    positions: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    eps: float,
    weight_offset: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, COMPONENT_ID, q.device).run(
        q=q,
        k=k,
        v=v,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_mapping=slot_mapping,
        q_out=q_out,
        q_fp8_out=q_fp8_out,
        k_out=k_out,
        v_out=v_out,
        q_norm_weight=q_norm_weight,
        k_norm_weight=k_norm_weight,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        eps=eps,
        weight_offset=weight_offset,
    )


@fused_rope_fp8_kv_write_op.register_fake
def _fused_rope_fp8_kv_write_fake(
    plan_handle: int,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_out: torch.Tensor | None,
    q_fp8_out: torch.Tensor | None,
    k_out: torch.Tensor | None,
    v_out: torch.Tensor | None,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    positions: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    eps: float,
    weight_offset: float,
) -> None:
    validate_fake_plan_handle(
        plan_handle,
        COMPONENT_ID,
        op_name="fused_rope_fp8_kv_write",
    )
