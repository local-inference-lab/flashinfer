# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Public surface for :mod:`b12x.attention.fused_rope_fp8_kv`."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.preparation import Plan

from . import META
from .._fused_rope_fp8_kv_write import (
    FUSED_ROPE_FP8_KV_DTYPES,
    FUSED_ROPE_FP8_KV_HEAD_DIMS,
    FUSED_ROPE_FP8_KV_MAX_GRID_CTAS,
    FUSED_ROPE_FP8_KV_MAX_TOKENS,
    FUSED_ROPE_FP8_KV_NEOX_ROTARY_DIMS,
    FUSED_ROPE_FP8_KV_ROPE_STYLES,
    FUSED_ROPE_FP8_KV_THREADS,
    FUSED_ROPE_FP8_KV_WARPS,
    FUSED_ROPE_FP8_KV_WEIGHT_DTYPES,
    FusedRopeFp8KvWriteKernel,
    clear_fused_rope_fp8_kv_write_cache as clear_caches,
    compile_fused_rope_fp8_kv_write,
    fused_rope_fp8_kv_write_supported,
    is_supported,
    launch_fused_rope_fp8_kv_write,
)
from ._ops import fused_rope_fp8_kv_write_op
from ._preparation import make_plan
from ._tuning import FusedRopeFp8KvQuery

SUPPORTS_FUSED_ROPE_FP8_KV = True


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static geometry and mode contract for fused QK(V)-Norm + RoPE + FP8/BF16 KV write."""

    device: torch.device | str
    max_tokens: int
    num_q_heads: int
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int | None = None
    page_size: int = 16
    rotary_dim: int | None = None
    rope_style: str = "neox"
    kv_dtype: str = "float8_e4m3fn"
    has_q_norm: bool = True
    has_k_norm: bool = True
    has_v_norm: bool = False
    q_norm_weight_dtype: str = "bfloat16"
    k_norm_weight_dtype: str = "bfloat16"
    emit_q_bf16: bool = True
    emit_q_fp8: bool = False
    emit_k_bf16: bool = False
    emit_v_bf16: bool = False
    positions_i64: bool = True
    slot_mapping_i64: bool = True
    fp64_norm: bool = False
    use_pdl: bool | None = None


def plan(caps: Caps, *, invocation=None, override=None) -> Plan:
    """Declare a prepared fused QK(V)-Norm + RoPE + FP8/BF16 paged KV write plan."""
    return make_plan(caps, invocation=invocation, override=override)


def run(
    plan: Plan,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_out: torch.Tensor | None = None,
    q_fp8_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> None:
    """Execute a prepared fused QK(V)-Norm + RoPE + FP8/BF16 KV write through its custom op."""
    if isinstance(eps, bool) or isinstance(weight_offset, bool):
        raise TypeError("eps and weight_offset must be real numbers, not bool")
    eps_arg = (
        eps
        if isinstance(eps, torch.SymFloat)
        else (torch.sym_float(eps) if isinstance(eps, torch.SymInt) else float(eps))
    )
    woff_arg = (
        weight_offset
        if isinstance(weight_offset, torch.SymFloat)
        else (
            torch.sym_float(weight_offset)
            if isinstance(weight_offset, torch.SymInt)
            else float(weight_offset)
        )
    )
    fused_rope_fp8_kv_write_op(
        plan.handle,
        q,
        k,
        v,
        k_cache,
        v_cache,
        slot_mapping,
        q_out,
        q_fp8_out,
        k_out,
        v_out,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        q_scale,
        k_scale,
        v_scale,
        eps_arg,
        woff_arg,
    )


__all__ = list(META.entry_points)
