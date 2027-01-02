# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CuTeDSL SM120/SM121 BVT (E4M3 pair-LUT, single-plane and dual-plane Vernier) MoE runtime."""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Canonical BVT names
    "BVT_COMPILE_VERSION": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BVT_COMPILE_VERSION",
    ),
    "BVT_DUAL_ATOM_COMPILE_VERSION": (
        "b12x.moe._shared.p8.bvt.dual_atom_decode",
        "BVT_DUAL_ATOM_COMPILE_VERSION",
    ),
    "BVT_MULTI_ATOM_PROGRAM_FACTORY": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BVT_MULTI_ATOM_PROGRAM_FACTORY",
    ),
    "BVT_PROGRAM_FACTORY": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BVT_PROGRAM_FACTORY",
    ),
    "BvtCompiledPrograms": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BvtCompiledPrograms",
    ),
    "BvtDualAtomDecodeKernel": (
        "b12x.moe._shared.p8.bvt.dual_atom_decode",
        "BvtDualAtomDecodeKernel",
    ),
    "BvtMaskInactiveRoutesKernel": (
        "b12x.moe._shared.p8.bvt.dual_atom_decode",
        "BvtMaskInactiveRoutesKernel",
    ),
    "BvtMultiAtomCompiledPrograms": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BvtMultiAtomCompiledPrograms",
    ),
    "BvtMultiAtomTPMoE": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BvtMultiAtomTPMoE",
    ),
    "BvtNativeTPMoE": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BvtNativeTPMoE",
    ),
    "BvtProgramSpec": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BvtProgramSpec",
    ),
    "bvt_capacity_scratch_nbytes": (
        "b12x.moe._shared.p8.bvt.runtime",
        "bvt_capacity_scratch_nbytes",
    ),
    "compile_bvt_multi_atom_programs": (
        "b12x.moe._shared.p8.bvt.runtime",
        "compile_bvt_multi_atom_programs",
    ),
    "compile_bvt_programs": (
        "b12x.moe._shared.p8.bvt.runtime",
        "compile_bvt_programs",
    ),
    "init_bvt_dual_atom_sync": (
        "b12x.moe._shared.p8.bvt.dual_atom_decode",
        "init_bvt_dual_atom_sync",
    ),
    "BVT_ARMS": ("b12x.moe._shared.p8.bvt.tuning", "BVT_ARMS"),
    "BVT_BACKEND": ("b12x.moe._shared.p8.bvt.tuning", "BVT_BACKEND"),
    "BVT_M16_W2_SCHEDULES": (
        "b12x.moe._shared.p8.bvt.tuning",
        "BVT_M16_W2_SCHEDULES",
    ),
    "BVT_TUNING": ("b12x.moe._shared.p8.bvt.tuning", "BVT_TUNING"),
    "BvtLaunchConfig": ("b12x.moe._shared.p8.bvt.tuning", "BvtLaunchConfig"),
    "BvtQuery": ("b12x.moe._shared.p8.bvt.tuning", "BvtQuery"),
    "bvt_chunk_tokens": ("b12x.moe._shared.p8.bvt.tuning", "bvt_chunk_tokens"),
    "bvt_launch_spec": ("b12x.moe._shared.p8.bvt.tuning", "bvt_launch_spec"),
    "BvtDecW1N8FusedSiluKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtDecW1N8FusedSiluKernel",
    ),
    "BvtDecW1N16FusedSiluKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtDecW1N16FusedSiluKernel",
    ),
    "BvtDecW1N16SplitKKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtDecW1N16SplitKKernel",
    ),
    "BvtDecW1SplitKReduceKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtDecW1SplitKReduceKernel",
    ),
    "BvtDecW2FusedH128Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtDecW2FusedH128Kernel",
    ),
    "BvtM16W1Fused4WarpKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtM16W1Fused4WarpKernel",
    ),
    "BvtM16W1Fused8WarpKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtM16W1Fused8WarpKernel",
    ),
    "BvtM16W2Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtM16W2Kernel",
    ),
    "BvtWsFc1M128SiluKernel": (
        "b12x.moe._shared.p8.bvt.kernels_prefill",
        "BvtWsFc1M128SiluKernel",
    ),
    "BvtWsFc2M128Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_prefill",
        "BvtWsFc2M128Kernel",
    ),
    "BvtZeroF32Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_prefill",
        "BvtZeroF32Kernel",
    ),
    "BvtZeroBf16Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_prefill",
        "BvtZeroBf16Kernel",
    ),
    "BvtCastF32ToBf16Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_prefill",
        "BvtCastF32ToBf16Kernel",
    ),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


__all__ = list(_LAZY_EXPORTS)
