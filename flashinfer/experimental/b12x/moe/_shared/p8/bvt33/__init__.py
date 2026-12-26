# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 BVT v3.3 PAIR8K (Single-Plane E4M3xE4M3 8 KiB Pair-LUT) MoE Runtime."""

from b12x.moe._shared.p8.bvt33.runtime import (
    BVT33_COMPILE_VERSION,
    BVT33_PROGRAM_FACTORY,
    Bvt33CompiledPrograms,
    Bvt33Pair8kNativeTPMoE,
    Bvt33ProgramSpec,
    bvt33_capacity_scratch_nbytes,
    compile_bvt33_programs,
)

__all__ = [
    "BVT33_COMPILE_VERSION",
    "BVT33_PROGRAM_FACTORY",
    "Bvt33CompiledPrograms",
    "Bvt33Pair8kNativeTPMoE",
    "Bvt33ProgramSpec",
    "bvt33_capacity_scratch_nbytes",
    "compile_bvt33_programs",
]
