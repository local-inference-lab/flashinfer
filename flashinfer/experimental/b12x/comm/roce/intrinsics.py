"""Public CuTe-DSL polling, synchronization, and memory intrinsics for RoCE collectives.

Consumers building fused RoCE CuTe-DSL kernels import from this module so their
compile-cache dependency closure stays restricted to the PTX intrinsic helpers
without pulling runtime or unrelated collective kernels.
"""

from __future__ import annotations

from ._cute_intrinsics import (
    GPU_WAKE_SLEEP_NS,
    HOST_POLL_SLEEP_NS,
    PACK_BYTES,
    atomic_add_relaxed_gpu_u32,
    f32_as_u32,
    fence_sc_gpu,
    fence_sc_sys,
    ld_global_v4_u32,
    ld_relaxed_gpu_u32,
    ld_relaxed_gpu_u64,
    ld_relaxed_sys_u32,
    ld_relaxed_sys_u64,
    ld_relaxed_sys_v4_u32,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
    spin_until_eq_acquire_gpu_u64,
    spin_until_eq_acquire_sys_u64,
    st_global_v4_u32,
    st_release_gpu_u64,
    st_relaxed_sys_u32,
    st_relaxed_sys_u64,
    u32_as_f32,
    unpack_bf16x2,
    unpack_f16x2,
)

__all__ = [
    "GPU_WAKE_SLEEP_NS",
    "HOST_POLL_SLEEP_NS",
    "PACK_BYTES",
    "atomic_add_relaxed_gpu_u32",
    "f32_as_u32",
    "fence_sc_gpu",
    "fence_sc_sys",
    "ld_global_v4_u32",
    "ld_relaxed_gpu_u32",
    "ld_relaxed_gpu_u64",
    "ld_relaxed_sys_u32",
    "ld_relaxed_sys_u64",
    "ld_relaxed_sys_v4_u32",
    "pack_f32x2_to_bf16x2",
    "pack_f32x2_to_f16x2",
    "spin_until_eq_acquire_gpu_u64",
    "spin_until_eq_acquire_sys_u64",
    "st_global_v4_u32",
    "st_release_gpu_u64",
    "st_relaxed_sys_u32",
    "st_relaxed_sys_u64",
    "u32_as_f32",
    "unpack_bf16x2",
    "unpack_f16x2",
]
