# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared SM120 single-launch MoE weighted unpermute, residual add, and RMSNorm.

Declare ``plan(Caps(...))``, admit through ``PreparationSession``, and invoke
``run(plan, expert_outputs, unpermute_indices, expert_weights, output, ...)``
through the ``b12x::fused_moe_combine_residual_norm`` custom op.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="combine_norm",
    group="moe",
    api_style="planned",
    entry_points=(
        "Caps",
        "Plan",
        "FusedMoeCombineNormConfig",
        "FusedMoeCombineNormQuery",
        "FusedMoeCombineResidualNormKernel",
        "SUPPORTS_FUSED_MOE_COMBINE_NORM",
        "plan",
        "run",
        "fused_moe_combine_residual_norm",
        "is_supported",
        "clear_caches",
    ),
    dtypes=("bf16",),
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/flashinfer",
        commit="e57f15778",
        paths=("flashinfer/experimental/b12x/moe/_fused_moe_combine_norm.py",),
    ),
    test_path="tests/experimental/b12x/moe/test_fused_moe_combine_norm.py",
    since="0.7.3",
    notes="SM120/SM121 single-launch MoE unpermute/combine + optional shared expert + residual + RMSNorm with PDL.",
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        SUPPORTS_FUSED_MOE_COMBINE_NORM,
        Caps,
        FusedMoeCombineNormConfig,
        FusedMoeCombineNormQuery,
        FusedMoeCombineResidualNormKernel,
        Plan,
        clear_caches,
        fused_moe_combine_residual_norm,
        is_supported,
        plan,
        run,
    )

install_lazy_api(globals(), META)
