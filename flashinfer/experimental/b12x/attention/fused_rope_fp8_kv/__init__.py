# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared SM120 single-launch QK(V)-RMSNorm + RoPE + optional FP8 Q + FP8/BF16 paged KV write.

Declare ``plan(Caps(...))``, admit through ``PreparationSession``, and invoke
``run(plan, q=..., k=..., v=..., k_cache=..., v_cache=..., slot_mapping=..., ...)``
through the ``b12x::fused_rope_fp8_kv_write`` compiler-visible custom op.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="fused_rope_fp8_kv",
    group="attention",
    api_style="planned",
    entry_points=(
        "Caps",
        "Plan",
        "FusedRopeFp8KvQuery",
        "FusedRopeFp8KvWriteKernel",
        "FUSED_ROPE_FP8_KV_DTYPES",
        "FUSED_ROPE_FP8_KV_HEAD_DIMS",
        "FUSED_ROPE_FP8_KV_MAX_GRID_CTAS",
        "FUSED_ROPE_FP8_KV_MAX_TOKENS",
        "FUSED_ROPE_FP8_KV_NEOX_ROTARY_DIMS",
        "FUSED_ROPE_FP8_KV_ROPE_STYLES",
        "FUSED_ROPE_FP8_KV_THREADS",
        "FUSED_ROPE_FP8_KV_WARPS",
        "FUSED_ROPE_FP8_KV_WEIGHT_DTYPES",
        "SUPPORTS_FUSED_ROPE_FP8_KV",
        "plan",
        "run",
        "compile_fused_rope_fp8_kv_write",
        "launch_fused_rope_fp8_kv_write",
        "fused_rope_fp8_kv_write_supported",
        "is_supported",
        "clear_caches",
    ),
    dtypes=("bf16", "fp8_e4m3"),
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/flashinfer",
        commit="b994efc04",
        paths=("flashinfer/experimental/b12x/attention/_fused_rope_fp8_kv_write.py",),
    ),
    test_path="tests/experimental/b12x/attention/test_fused_rope_fp8_kv_write.py",
    since="0.7.3",
    notes=(
        "SM120/SM121 single-launch fused QK(V)-RMSNorm, RoPE, optional static FP8 Q, "
        "and FP8/BF16 paged KV append with PDL."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        FUSED_ROPE_FP8_KV_DTYPES,
        FUSED_ROPE_FP8_KV_HEAD_DIMS,
        FUSED_ROPE_FP8_KV_MAX_GRID_CTAS,
        FUSED_ROPE_FP8_KV_MAX_TOKENS,
        FUSED_ROPE_FP8_KV_NEOX_ROTARY_DIMS,
        FUSED_ROPE_FP8_KV_ROPE_STYLES,
        FUSED_ROPE_FP8_KV_THREADS,
        FUSED_ROPE_FP8_KV_WARPS,
        FUSED_ROPE_FP8_KV_WEIGHT_DTYPES,
        SUPPORTS_FUSED_ROPE_FP8_KV,
        Caps,
        FusedRopeFp8KvQuery,
        FusedRopeFp8KvWriteKernel,
        Plan,
        clear_caches,
        compile_fused_rope_fp8_kv_write,
        fused_rope_fp8_kv_write_supported,
        is_supported,
        launch_fused_rope_fp8_kv_write,
        plan,
        run,
    )

install_lazy_api(globals(), META)
