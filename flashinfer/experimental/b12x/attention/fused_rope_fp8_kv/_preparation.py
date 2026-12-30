# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparationSession compilation and execution for fused QK(V)-Norm/RoPE/FP8-Q/KV write."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.pdl import resolve_sm120_consumer_pdl
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from .._fused_rope_fp8_kv_write import (
    FUSED_ROPE_FP8_KV_MAX_TOKENS,
    _validate_bool_param,
    compile_fused_rope_fp8_kv_write,
    launch_fused_rope_fp8_kv_write,
)
from ._tuning import FusedRopeFp8KvQuery, TUNING


def _compile_query_payload(query: FusedRopeFp8KvQuery) -> FrozenMapping:
    """Canonicalize ``max_tokens`` so capacity buckets share one compiled bundle."""
    payload = TUNING.encode_query(query)
    payload["max_tokens"] = FUSED_ROPE_FP8_KV_MAX_TOKENS
    return FrozenMapping(payload)


@program_cache(scope="preparation")
def compile_kernel(payload, ordinal):
    q = FusedRopeFp8KvQuery(**dict(payload))
    with torch.cuda.device(ordinal):
        return compile_fused_rope_fp8_kv_write(
            max_tokens=q.max_tokens,
            num_q_heads=q.num_q_heads,
            num_kv_heads=q.num_kv_heads,
            head_dim_k=q.head_dim_k,
            head_dim_v=q.head_dim_v,
            page_size=q.page_size,
            rotary_dim=q.rotary_dim,
            rope_style=q.rope_style,
            kv_dtype=q.kv_dtype,
            has_q_norm=q.has_q_norm,
            has_k_norm=q.has_k_norm,
            has_v_norm=q.has_v_norm,
            q_norm_weight_dtype=q.q_norm_weight_dtype,
            k_norm_weight_dtype=q.k_norm_weight_dtype,
            emit_q_bf16=q.emit_q_bf16,
            emit_q_fp8=q.emit_q_fp8,
            emit_k_bf16=q.emit_k_bf16,
            emit_v_bf16=q.emit_v_bf16,
            positions_i64=q.positions_i64,
            slot_mapping_i64=q.slot_mapping_i64,
            fp64_norm=q.fp64_norm,
            use_pdl=q.use_pdl,
            device_ordinal=int(ordinal),
        )


@dataclass(frozen=True)
class PreparedFusedRopeFp8Kv:
    query: FusedRopeFp8KvQuery
    device: torch.device
    bundle: object

    def run(
        self,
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
        query = self.query
        if (
            isinstance(q, torch.Tensor)
            and q.ndim == 3
            and int(q.shape[0]) > query.max_tokens
        ):
            raise ValueError(
                f"runtime num_tokens={int(q.shape[0])} exceeds compiled max_tokens={query.max_tokens}"
            )
        launch_fused_rope_fp8_kv_write(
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
            v_norm=query.has_v_norm,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            rotary_dim=query.rotary_dim,
            rope_style=query.rope_style,
            eps=eps,
            weight_offset=weight_offset,
            fp64_norm=query.fp64_norm,
            use_pdl=query.use_pdl,
            max_tokens=None,
            compiled=self.bundle,
        )


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be fused_rope_fp8_kv.Caps")
    if invocation:
        raise ValueError("fused_rope_fp8_kv declarations carry no invocation metadata")
    device = torch.device(caps.device)
    if device.type != "cuda":
        raise ValueError(f"CUDA device required, got {device!r}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    dv = caps.head_dim_k if caps.head_dim_v is None else caps.head_dim_v
    rd = caps.head_dim_k if caps.rotary_dim is None else caps.rotary_dim
    has_q_norm = _validate_bool_param("has_q_norm", caps.has_q_norm)
    has_k_norm = _validate_bool_param("has_k_norm", caps.has_k_norm)
    eff_qwdt = str(caps.q_norm_weight_dtype) if has_q_norm else "bfloat16"
    eff_kwdt = str(caps.k_norm_weight_dtype) if has_k_norm else "bfloat16"
    eff_pos_i64 = (
        _validate_bool_param("positions_i64", caps.positions_i64) if rd > 0 else False
    )
    eff_rstyle = str(caps.rope_style) if rd > 0 else "neox"
    resolved_pdl = resolve_sm120_consumer_pdl(device, caps.use_pdl, default=True)

    query = FusedRopeFp8KvQuery(
        max_tokens=caps.max_tokens,
        num_q_heads=caps.num_q_heads,
        num_kv_heads=caps.num_kv_heads,
        head_dim_k=caps.head_dim_k,
        head_dim_v=dv,
        page_size=caps.page_size,
        rotary_dim=rd,
        rope_style=eff_rstyle,
        kv_dtype=str(caps.kv_dtype),
        has_q_norm=has_q_norm,
        has_k_norm=has_k_norm,
        has_v_norm=_validate_bool_param("has_v_norm", caps.has_v_norm),
        q_norm_weight_dtype=eff_qwdt,
        k_norm_weight_dtype=eff_kwdt,
        emit_q_bf16=_validate_bool_param("emit_q_bf16", caps.emit_q_bf16),
        emit_q_fp8=_validate_bool_param("emit_q_fp8", caps.emit_q_fp8),
        emit_k_bf16=_validate_bool_param("emit_k_bf16", caps.emit_k_bf16),
        emit_v_bf16=_validate_bool_param("emit_v_bf16", caps.emit_v_bf16),
        positions_i64=eff_pos_i64,
        slot_mapping_i64=_validate_bool_param(
            "slot_mapping_i64", caps.slot_mapping_i64
        ),
        fp64_norm=_validate_bool_param("fp64_norm", caps.fp64_norm),
        use_pdl=resolved_pdl,
    )

    compile_payload = _compile_query_payload(query)

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.attention.fused_rope_fp8_kv._preparation:compile_kernel",
                compile_payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        del selection
        ordinal = detected.ordinal
        if ordinal is None:
            raise RuntimeError("fused_rope_fp8_kv requires a CUDA device")
        if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
            raise ValueError(
                f"fused_rope_fp8_kv requires a non-negative integer CUDA ordinal, "
                f"got {ordinal!r}"
            )
        if ordinal != device.index:
            raise ValueError(
                f"fused_rope_fp8_kv plan targets {device}, got CUDA ordinal {ordinal}"
            )
        cuda_device = torch.device("cuda", ordinal)
        with torch.cuda.device(cuda_device):
            bundle = compile_kernel(compile_payload, ordinal)
            load_programs(bundle)
        return attach_programs(
            PreparedFusedRopeFp8Kv(query, cuda_device, bundle),
            bundle,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )
