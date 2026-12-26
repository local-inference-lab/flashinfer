# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 BVT v3.3 PAIR8K (Single-Plane E4M3xE4M3 8 KiB Pair-LUT) MoE Runtime."""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BVT33_COMPILE_VERSION": (
        "b12x.moe._shared.p8.bvt33.runtime",
        "BVT33_COMPILE_VERSION",
    ),
    "BVT33_PROGRAM_FACTORY": (
        "b12x.moe._shared.p8.bvt33.runtime",
        "BVT33_PROGRAM_FACTORY",
    ),
    "Bvt33CompiledPrograms": (
        "b12x.moe._shared.p8.bvt33.runtime",
        "Bvt33CompiledPrograms",
    ),
    "Bvt33Pair8kNativeTPMoE": (
        "b12x.moe._shared.p8.bvt33.runtime",
        "Bvt33Pair8kNativeTPMoE",
    ),
    "Bvt33ProgramSpec": ("b12x.moe._shared.p8.bvt33.runtime", "Bvt33ProgramSpec"),
    "bvt33_capacity_scratch_nbytes": (
        "b12x.moe._shared.p8.bvt33.runtime",
        "bvt33_capacity_scratch_nbytes",
    ),
    "compile_bvt33_programs": (
        "b12x.moe._shared.p8.bvt33.runtime",
        "compile_bvt33_programs",
    ),
    "BVT33_ARMS": ("b12x.moe._shared.p8.bvt33.tuning", "BVT33_ARMS"),
    "BVT33_BACKEND": ("b12x.moe._shared.p8.bvt33.tuning", "BVT33_BACKEND"),
    "BVT33_M16_W2_SCHEDULES": (
        "b12x.moe._shared.p8.bvt33.tuning",
        "BVT33_M16_W2_SCHEDULES",
    ),
    "BVT33_TUNING": ("b12x.moe._shared.p8.bvt33.tuning", "BVT33_TUNING"),
    "Bvt33LaunchConfig": ("b12x.moe._shared.p8.bvt33.tuning", "Bvt33LaunchConfig"),
    "Bvt33Query": ("b12x.moe._shared.p8.bvt33.tuning", "Bvt33Query"),
    "bvt33_launch_spec": ("b12x.moe._shared.p8.bvt33.tuning", "bvt33_launch_spec"),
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
