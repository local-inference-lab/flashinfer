"""Direct M32 N128 FC1 owner for full-coupled P8, inheriting the per-expert-capable M16 owner."""

from __future__ import annotations

from b12x.moe._shared.p8.kernels.route_hoist_k5 import P8H128FC1Kernel


class P8DirectM32FC1Kernel(P8H128FC1Kernel):
    tile_m = 32
    source_tile_m = 32
    mma_m_blocks = 2
    owned_row_groups = 8


class P8DirectM32FC1KernelDX2(P8DirectM32FC1Kernel):
    """D-x2 down-hop remainder."""

    p8_down_remainder = True


class P8DirectM32FC1KernelRP(P8DirectM32FC1Kernel):
    """D-x2-RP row-packed down-hop remainder."""

    p8_dx2_rowpack = True


class P8DirectM32FC1KernelRP2(P8DirectM32FC1Kernel):
    """D-x2-RP2: row-packed remainder at both hops."""

    p8_dx2_rowpack = True
    p8_input_rowpack = True


__all__ = [
    "P8DirectM32FC1Kernel",
    "P8DirectM32FC1KernelDX2",
    "P8DirectM32FC1KernelRP",
    "P8DirectM32FC1KernelRP2",
]
