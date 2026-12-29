# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed preparation contract for SM120 fused QK(V)-Norm/RoPE/FP8-Q/paged KV write."""

from __future__ import annotations

from dataclasses import dataclass

from b12x.preparation import make_fixed_contract

from .._fused_rope_fp8_kv_write import (
    FUSED_ROPE_FP8_KV_MAX_TOKENS,
    _is_valid_int,
    _validate_bool_param,
    _validate_params,
)

COMPONENT_ID = "attention.fused_rope_fp8_kv"


@dataclass(frozen=True, kw_only=True)
class FusedRopeFp8KvQuery:
    max_tokens: int
    num_q_heads: int
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int
    page_size: int
    rotary_dim: int
    rope_style: str
    kv_dtype: str
    has_q_norm: bool
    has_k_norm: bool
    has_v_norm: bool
    q_norm_weight_dtype: str
    k_norm_weight_dtype: str
    emit_q_bf16: bool
    emit_q_fp8: bool
    emit_k_bf16: bool
    emit_v_bf16: bool
    positions_i64: bool
    slot_mapping_i64: bool
    fp64_norm: bool
    use_pdl: bool

    def __post_init__(self) -> None:
        if (
            not _is_valid_int(self.max_tokens)
            or self.max_tokens < 1
            or self.max_tokens > FUSED_ROPE_FP8_KV_MAX_TOKENS
        ):
            raise ValueError(
                f"max_tokens must be an int in [1, {FUSED_ROPE_FP8_KV_MAX_TOKENS}], "
                f"got {self.max_tokens!r}"
            )
        _validate_params(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim_k=self.head_dim_k,
            head_dim_v=self.head_dim_v,
            page_size=self.page_size,
            rotary_dim=self.rotary_dim,
            rope_style=self.rope_style,
            kv_dtype=self.kv_dtype,
            q_norm_weight_dtype=self.q_norm_weight_dtype,
            k_norm_weight_dtype=self.k_norm_weight_dtype,
        )
        for name in (
            "has_q_norm",
            "has_k_norm",
            "has_v_norm",
            "emit_q_bf16",
            "emit_q_fp8",
            "emit_k_bf16",
            "emit_v_bf16",
            "positions_i64",
            "slot_mapping_i64",
            "fp64_norm",
            "use_pdl",
        ):
            _validate_bool_param(name, getattr(self, name))
        if not self.emit_q_bf16 and not self.emit_q_fp8:
            raise ValueError("At least one of emit_q_bf16 or emit_q_fp8 must be True")


TUNING = make_fixed_contract(
    component_id=COMPONENT_ID,
    query_type=FusedRopeFp8KvQuery,
    backend="cute",
)
