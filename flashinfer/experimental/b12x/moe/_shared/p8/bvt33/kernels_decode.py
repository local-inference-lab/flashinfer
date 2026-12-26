# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 BVT v3.3 PAIR8K Decode & Mid-M Rooftop Kernels (Zero .cu/.so/ctypes).

Single-plane E4M3xE4M3 variable/per-rate SMEM pair LUT (default 8 KiB; 0 IMAD in R150/R200/R250,
0 palette regs, 0 dual-plane MMA doubling, 0 scale bytes sfb=127) across rates {0=R150, 1=R200, 3=R250, 5=R300, 6=R350, 7=R400}.

Rooftop optimizations:
  - SM120 L1::no_allocate + L2::evict_first streaming weight loads (0 R-regs via UR policy)
  - Deferred-UE8M0 unscaled F2FP dot in DecW1 (saves 4x hmul2 + 2x floats2half2 per ks, 0 FP16 underflow)
  - Multi-N tile-reuse DecW1N16 & DecW2_64 (1 perfect wave across M=1..8, up to 8x fewer s_pair/s_x/H128 loads)
  - 4-warp M16W1 (4 CTAs/SM, 128 regs, 0 spills) + spill-free 8-warp M16W1 (128 regs) & M16W2 (96 regs, 5 CTAs/SM)
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics.memory import shared_ptr_to_u32
from b12x.moe._shared.p8.bvt32.kernels_decode import (
    _m16_stage_a_inter,
    _m16_stage_a_tok,
    _m16_stage_a_tok_256,
)
from b12x.moe._shared.p8.bvt32.ops import (
    b3_atomic_add_global_i32,
    b3_cp_async_wait,
    b3_e4m3x4_scale_to_h2x2,
    b3_f32x4_to_e4m3x4,
    b3_fabs_f32,
    b3_fmax_f32,
    b3_had128_warp4,
    b3_k32_perm_warp4,
    b3_ld_nc_f16_as_f32,
    b3_ld_nc_i32,
    b3_ld_nc_i64,
    b3_ld_nc_u32,
    b3_ld_nc_u8,
    b3_ld_nc_v2_u32,
    b3_ld_shared_f32,
    b3_ld_shared_i32,
    b3_ld_shared_u32,
    b3_ld_shared_u8,
    b3_ld_shared_v2_u32,
    b3_ldmatrix_x4,
    b3_pack_f32x2_to_h2,
    b3_pow2_ceil_ue8m0,
    b3_shfl_xor_f32,
    b3_st_global_f16_from_f32,
    b3_st_global_f32,
    b3_st_global_u32,
    b3_st_global_u8,
    b3_st_global_v2_f32,
    b3_st_global_v2_u32,
    b3_st_shared_f32,
    b3_st_shared_i32,
    b3_st_shared_u32,
    b3_unpack_h2_to_f32x2,
)
from b12x.moe._shared.p8.bvt33.ops import (
    P8K_RATE_SB_BYTES,
    _p8k_sb_bytes_dyn,
    b3_act_gate,
    b3_act_gated,
    b3_act_up,
    b33_e4m3x8_to_h2x4_unscaled,
    b33_fma_f32,
    b33_ld_nc_v4_u32,
    b33_st_shared_v4_u32,
    b33_mma_4x_e4m3_sfb127,
    b33_ue8m0_to_f32,
    bvt33_dot_h2x4_pair8k,
    bvt33_extract_ks_half_pair8k_const,
    bvt33_extract_ks_pair8k_const,
    bvt33_load_codebook_smem_v4_n,
    bvt33_load_raw_const,
    bvt33_load_raw_half_const,
    bvt33_unpack_qmma_pair8k,
    create_l2_evict_first_policy,
)


def _align4_u32(n_u32: int) -> int:
    """Round a uint32 count up to a 16-byte (4 x uint32) boundary for v4.b32 SMEM stores."""
    return (int(n_u32) + 3) & ~3


def dec_w1_n8_smem_u32(hidden: int, lut_entries: int) -> int:
    return (
        (int(hidden) // 4) + _align4_u32(int(hidden) // 128) + (int(lut_entries) // 2)
    )


def dec_w1_n16_smem_u32(hidden: int, lut_entries: int, pre_expand_x: bool) -> int:
    if pre_expand_x:
        return (int(hidden) // 2) + 64 + (int(lut_entries) // 2)
    return (
        (int(hidden) // 4)
        + _align4_u32(int(hidden) // 128)
        + 64
        + (int(lut_entries) // 2)
    )


def dec_w2_smem_u32(inter: int, lut_entries: int) -> int:
    return (int(inter) // 2) + 64 + (int(lut_entries) // 2)


M16_W1_4W_BASE_SMEM_U32 = 1584 + 20
M16_W1_8W_BASE_SMEM_U32 = 2048 + 20
M16_W2_BASE_SMEM_U32 = 1584 + 20


# =============================================================================
# 1. REGIME 0 (M = 1..8): Deferred-UE DecW1 (N=8 / Multi-N16) + Multi-N DecW2
# =============================================================================


@cute.jit
def _p8k_dec_half_loop(
    base_sb: Int64,
    s_x_e4m3: Uint32,
    s_sf_u8: Uint32,
    s_pair: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k128: Int32,
    lane: Int32,
    half: Int32,
    l2_policy: Uint64,
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
) -> Float32:
    t_in_4 = lane & Int32(3)
    sb_bytes = Int64(P8K_RATE_SB_BYTES[int(rate)])
    acc = Float32(0.0)
    k128 = k_start
    while k128 < n_k128:
        raw = bvt33_load_raw_half_const(
            base_sb + Int64(k128) * sb_bytes, lane, half, rate, l2_policy, use_noalloc
        )
        for ks in cutlass.range_constexpr(4):
            k32 = (k128 << Int32(2)) + Int32(ks)
            xb = (k32 << Int32(5)) + (t_in_4 << Int32(2))
            ue = b3_ld_shared_u8(s_sf_u8 + Uint32(k32))
            u4_lo = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb))
            u4_hi = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb + Int32(16)))
            x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(u4_lo, u4_hi)
            wp = bvt33_extract_ks_half_pair8k_const(raw, ks, rate)
            dot = bvt33_dot_h2x4_pair8k(
                wp, s_pair, x0, x1, x2, x3, rate, lut_entries, sign_xor_mode
            )
            acc = b33_fma_f32(dot, b33_ue8m0_to_f32(ue), acc)
        k128 = k128 + k_step
    return acc


@cute.jit
def _p8k_dec_half_dispatch(
    base_sb: Int64,
    s_x_e4m3: Uint32,
    s_sf_u8: Uint32,
    s_pair: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k128: Int32,
    lane: Int32,
    half: Int32,
    rate: Int32,
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
) -> Float32:
    acc = Float32(0.0)
    if rate == Int32(0):
        acc = _p8k_dec_half_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            half,
            l2_policy,
            0,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(1):
        acc = _p8k_dec_half_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            half,
            l2_policy,
            1,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(3):
        acc = _p8k_dec_half_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            half,
            l2_policy,
            3,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(5):
        acc = _p8k_dec_half_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            half,
            l2_policy,
            5,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(6):
        acc = _p8k_dec_half_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            half,
            l2_policy,
            6,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    else:
        acc = _p8k_dec_half_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            half,
            l2_policy,
            7,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    return acc


@cute.jit
def _p8k_dec_full_compact_loop(
    base_sb: Int64,
    s_x_e4m3: Uint32,
    s_sf_u8: Uint32,
    s_pair: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k128: Int32,
    lane: Int32,
    l2_policy: Uint64,
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    """N=16 compact MXFP8 SMEM loop: converts (u4_lo, u4_hi) & ue ONCE and shares across both n8 halves!"""
    t_in_4 = lane & Int32(3)
    sb_bytes = Int64(P8K_RATE_SB_BYTES[int(rate)])
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    k128 = k_start
    while k128 < n_k128:
        raw = bvt33_load_raw_const(
            base_sb + Int64(k128) * sb_bytes, lane, rate, l2_policy, use_noalloc
        )
        for ks in cutlass.range_constexpr(4):
            k32 = (k128 << Int32(2)) + Int32(ks)
            xb = (k32 << Int32(5)) + (t_in_4 << Int32(2))
            sa = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32)))
            u4_lo = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb))
            u4_hi = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb + Int32(16)))
            x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(u4_lo, u4_hi)
            wp0, wp1 = bvt33_extract_ks_pair8k_const(raw, ks, rate)
            acc0 = b33_fma_f32(
                bvt33_dot_h2x4_pair8k(
                    wp0, s_pair, x0, x1, x2, x3, rate, lut_entries, sign_xor_mode
                ),
                sa,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt33_dot_h2x4_pair8k(
                    wp1, s_pair, x0, x1, x2, x3, rate, lut_entries, sign_xor_mode
                ),
                sa,
                acc1,
            )
        k128 = k128 + k_step
    return acc0, acc1


@cute.jit
def _p8k_dec_full_compact_dispatch(
    base_sb: Int64,
    s_x_e4m3: Uint32,
    s_sf_u8: Uint32,
    s_pair: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k128: Int32,
    lane: Int32,
    rate: Int32,
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    if rate == Int32(0):
        acc0, acc1 = _p8k_dec_full_compact_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            0,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(1):
        acc0, acc1 = _p8k_dec_full_compact_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            1,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(3):
        acc0, acc1 = _p8k_dec_full_compact_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            3,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(5):
        acc0, acc1 = _p8k_dec_full_compact_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            5,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(6):
        acc0, acc1 = _p8k_dec_full_compact_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            6,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    else:
        acc0, acc1 = _p8k_dec_full_compact_loop(
            base_sb,
            s_x_e4m3,
            s_sf_u8,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            7,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    return acc0, acc1


@cute.jit
def _p8k_dec_full_loop(
    base_sb: Int64,
    s_x_h2: Uint32,
    s_pair: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k128: Int32,
    lane: Int32,
    l2_policy: Uint64,
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    t_in_4 = lane & Int32(3)
    sb_bytes = Int64(P8K_RATE_SB_BYTES[int(rate)])
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    k128 = k_start
    while k128 < n_k128:
        raw = bvt33_load_raw_const(
            base_sb + Int64(k128) * sb_bytes, lane, rate, l2_policy, use_noalloc
        )
        for ks in cutlass.range_constexpr(4):
            xb0 = (
                (((k128 << Int32(2)) + Int32(ks)) << Int32(4)) + (t_in_4 << Int32(1))
            ) << Int32(2)
            x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0))
            x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0 + Int32(32)))
            wp0, wp1 = bvt33_extract_ks_pair8k_const(raw, ks, rate)
            acc0 = acc0 + bvt33_dot_h2x4_pair8k(
                wp0, s_pair, x0, x1, x2, x3, rate, lut_entries, sign_xor_mode
            )
            acc1 = acc1 + bvt33_dot_h2x4_pair8k(
                wp1, s_pair, x0, x1, x2, x3, rate, lut_entries, sign_xor_mode
            )
        k128 = k128 + k_step
    return acc0, acc1


@cute.jit
def _p8k_dec_full_dispatch(
    base_sb: Int64,
    s_x_h2: Uint32,
    s_pair: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k128: Int32,
    lane: Int32,
    rate: Int32,
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    if rate == Int32(0):
        acc0, acc1 = _p8k_dec_full_loop(
            base_sb,
            s_x_h2,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            0,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(1):
        acc0, acc1 = _p8k_dec_full_loop(
            base_sb,
            s_x_h2,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            1,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(3):
        acc0, acc1 = _p8k_dec_full_loop(
            base_sb,
            s_x_h2,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            3,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(5):
        acc0, acc1 = _p8k_dec_full_loop(
            base_sb,
            s_x_h2,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            5,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    elif rate == Int32(6):
        acc0, acc1 = _p8k_dec_full_loop(
            base_sb,
            s_x_h2,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            6,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    else:
        acc0, acc1 = _p8k_dec_full_loop(
            base_sb,
            s_x_h2,
            s_pair,
            k_start,
            k_step,
            n_k128,
            lane,
            l2_policy,
            7,
            use_noalloc,
            lut_entries,
            sign_xor_mode,
        )
    return acc0, acc1


class Bvt33DecW1N8FusedSiluKernel:
    """Fine-grained N=8 DecW1 (7 CTAs/SM @ 64 regs, 13.5 KiB SMEM -> 1-wave at M=1 R=8!)."""

    max_rregcount = 64

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 8,
        hidden: int = 5120,
        inter: int = 1152,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "pair_msb",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 64,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        n_routes: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            w1_scales_ptr,
            lut_ptr,
            packed_a_ptr,
            scale_flat_ptr,
            topk_ids_ptr,
            d_act_raw_ptr,
        ).launch(grid=(self.inter // 8, n_routes, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        x_u32 = self.hidden // 4
        sf_u32_pad = _align4_u32(self.hidden // 128)
        smem = cute.arch.alloc_smem(
            Uint32, dec_w1_n8_smem_u32(self.hidden, self.lut_entries), alignment=16
        )
        s_x_e4m3 = shared_ptr_to_u32(smem)
        s_sf_u8 = s_x_e4m3 + Uint32(x_u32 * 4)
        s_pair = s_sf_u8 + Uint32(sf_u32_pad * 4)

        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        n8_idx = Int32(bidx)
        route = Int32(bidy)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)
        l2_policy = create_l2_evict_first_policy()

        eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
        if eid < Int32(0) or eid >= Int32(self.experts):
            if tid < Int32(8):
                b3_st_global_f16_from_f32(
                    Int64(d_act_raw_ptr.toint())
                    + (
                        Int64(route) * Int64(self.inter)
                        + Int64(n8_idx * Int32(8) + tid)
                    )
                    * Int64(2),
                    Float32(0.0),
                )
        else:
            rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
            lut_row = rate if cutlass.const_expr(self.per_rate_lut) else Int32(0)
            bvt33_load_codebook_smem_v4_n(
                s_pair, lut_ptr, lut_row, tid, 128, self.lut_entries
            )
            tok = route // Int32(self.topk)
            a_base = Int64(packed_a_ptr.toint()) + Int64(tok) * Int64(self.hidden)
            sf_base = Int64(scale_flat_ptr.toint()) + Int64(tok) * Int64(
                self.hidden // 32
            )
            n_v4 = self.hidden // 16
            for it in cutlass.range_constexpr((n_v4 + 127) // 128):
                idx = Int32(it * 128) + tid
                if idx < Int32(n_v4):
                    v0, v1, v2, v3 = b33_ld_nc_v4_u32(a_base + Int64(idx) * Int64(16))
                    b33_st_shared_v4_u32(
                        s_x_e4m3 + Uint32(idx << Int32(4)), v0, v1, v2, v3
                    )
            n_sf_u32 = self.hidden // 128
            if tid < Int32(n_sf_u32):
                b3_st_shared_u32(
                    s_sf_u8 + Uint32(tid << Int32(2)),
                    b3_ld_nc_u32(sf_base + Int64(tid) * Int64(4)),
                )
            cute.arch.sync_threads()
            is_up = warp >> Int32(1)
            k_half = warp & Int32(1)
            n16_idx = n8_idx >> Int32(1)
            half = n8_idx & Int32(1)
            n16_tot = (
                (Int32(self.inter // 16) + n16_idx) if is_up != Int32(0) else n16_idx
            )
            n_k128 = Int32(self.hidden // 128)
            e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
            base_sb = (
                Int64(w1_codes_ptr.toint())
                + e_off
                + Int64(n16_tot) * Int64(n_k128) * _p8k_sb_bytes_dyn(rate)
            )

            acc = _p8k_dec_half_dispatch(
                base_sb,
                s_x_e4m3,
                s_sf_u8,
                s_pair,
                k_half,
                Int32(2),
                n_k128,
                lane,
                half,
                rate,
                l2_policy,
                self.use_noalloc,
                self.lut_entries,
                self.sign_xor_mode,
            )
            acc = acc + b3_shfl_xor_f32(acc, 1)
            acc = acc + b3_shfl_xor_f32(acc, 2)
            cute.arch.sync_threads()
            if t_in_4 == Int32(0):
                b3_st_shared_f32(
                    s_x_e4m3 + Uint32(((warp * Int32(8) + r_in_8) << Int32(2))), acc
                )
            cute.arch.sync_threads()
            if tid < Int32(8):
                rs_base = Int64(w1_scales_ptr.toint()) + Int64(eid) * Int64(
                    2 * self.inter * 2
                )
                col = n8_idx * Int32(8) + tid
                rsg = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                rsu = b3_ld_nc_f16_as_f32(rs_base + Int64(self.inter + col) * Int64(2))
                g = (
                    b3_ld_shared_f32(s_x_e4m3 + Uint32(tid << Int32(2)))
                    + b3_ld_shared_f32(s_x_e4m3 + Uint32((Int32(8) + tid) << Int32(2)))
                ) * rsg
                u = (
                    b3_ld_shared_f32(s_x_e4m3 + Uint32((Int32(16) + tid) << Int32(2)))
                    + b3_ld_shared_f32(s_x_e4m3 + Uint32((Int32(24) + tid) << Int32(2)))
                ) * rsu
                act_v = b3_act_gated(g, u, self.activation, self.clamp_scale)
                b3_st_global_f16_from_f32(
                    Int64(d_act_raw_ptr.toint())
                    + (Int64(route) * Int64(self.inter) + Int64(col)) * Int64(2),
                    act_v,
                )
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33DecW1N16FusedSiluKernel:
    """Multi-N16 DecW1 with runtime n_rep (N=16/32/64 per CTA): loads s_pair + s_x ONCE per CTA!

    - pre_expand_x=False: 13.4 KiB SMEM (7 CTAs/SM), deferred-UE shared across both n8 halves.
    - pre_expand_x=True:  18.25 KiB SMEM (5 CTAs/SM), 0 conversion/ue ALU in all n_rep inner loops.
    """

    max_rregcount = 64

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 8,
        hidden: int = 5120,
        inter: int = 1152,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "pair_msb",
        pre_expand_x: bool = False,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 64,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.pre_expand_x = bool(pre_expand_x)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        n_routes: Int32,
        n_rep: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = Int32(self.inter // 16) // n_rep
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            w1_scales_ptr,
            lut_ptr,
            packed_a_ptr,
            scale_flat_ptr,
            topk_ids_ptr,
            d_act_raw_ptr,
            n_rep,
        ).launch(grid=(grid_x, n_routes, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        n_rep: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.pre_expand_x):
            x_h2_u32 = self.hidden // 2
            smem = cute.arch.alloc_smem(
                Uint32,
                dec_w1_n16_smem_u32(self.hidden, self.lut_entries, True),
                alignment=16,
            )
            s_x = shared_ptr_to_u32(smem)
            s_sf_u8 = s_x  # unused
            s_part = s_x + Uint32(x_h2_u32 * 4)
            s_pair = s_part + Uint32(64 * 4)
        else:
            x_u32 = self.hidden // 4
            sf_u32_pad = _align4_u32(self.hidden // 128)
            smem = cute.arch.alloc_smem(
                Uint32,
                dec_w1_n16_smem_u32(self.hidden, self.lut_entries, False),
                alignment=16,
            )
            s_x = shared_ptr_to_u32(smem)
            s_sf_u8 = s_x + Uint32(x_u32 * 4)
            s_part = s_sf_u8 + Uint32(sf_u32_pad * 4)
            s_pair = s_part + Uint32(64 * 4)

        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        bidx_i = Int32(bidx)
        route = Int32(bidy)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)
        l2_policy = create_l2_evict_first_policy()

        eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
        if eid < Int32(0) or eid >= Int32(self.experts):
            rep = Int32(0)
            while rep < n_rep:
                n16_idx = bidx_i * n_rep + rep
                if tid < Int32(16):
                    b3_st_global_f16_from_f32(
                        Int64(d_act_raw_ptr.toint())
                        + (
                            Int64(route) * Int64(self.inter)
                            + Int64(n16_idx * Int32(16) + tid)
                        )
                        * Int64(2),
                        Float32(0.0),
                    )
                rep = rep + Int32(1)
        else:
            rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
            lut_row = rate if cutlass.const_expr(self.per_rate_lut) else Int32(0)
            bvt33_load_codebook_smem_v4_n(
                s_pair, lut_ptr, lut_row, tid, 128, self.lut_entries
            )
            tok = route // Int32(self.topk)
            a_base = Int64(packed_a_ptr.toint()) + Int64(tok) * Int64(self.hidden)
            sf_base = Int64(scale_flat_ptr.toint()) + Int64(tok) * Int64(
                self.hidden // 32
            )
            if cutlass.const_expr(self.pre_expand_x):
                n_u4 = self.hidden // 4
                for it in cutlass.range_constexpr((n_u4 + 127) // 128):
                    i = Int32(it * 128) + tid
                    if i < Int32(n_u4):
                        u4 = b3_ld_nc_u32(a_base + Int64(i << Int32(2)))
                        ue = b3_ld_nc_u8(sf_base + Int64(i >> Int32(3)))
                        h0, h1 = b3_e4m3x4_scale_to_h2x2(u4, ue)
                        b3_st_shared_u32(s_x + Uint32((i << Int32(3)) + Int32(0)), h0)
                        b3_st_shared_u32(s_x + Uint32((i << Int32(3)) + Int32(4)), h1)
            else:
                n_v4 = self.hidden // 16
                for it in cutlass.range_constexpr((n_v4 + 127) // 128):
                    idx = Int32(it * 128) + tid
                    if idx < Int32(n_v4):
                        v0, v1, v2, v3 = b33_ld_nc_v4_u32(
                            a_base + Int64(idx) * Int64(16)
                        )
                        b33_st_shared_v4_u32(
                            s_x + Uint32(idx << Int32(4)), v0, v1, v2, v3
                        )
                n_sf_u32 = self.hidden // 128
                if tid < Int32(n_sf_u32):
                    b3_st_shared_u32(
                        s_sf_u8 + Uint32(tid << Int32(2)),
                        b3_ld_nc_u32(sf_base + Int64(tid) * Int64(4)),
                    )
            cute.arch.sync_threads()
            is_up = warp >> Int32(1)
            k_half = warp & Int32(1)
            n_k128 = Int32(self.hidden // 128)
            e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
            sb_stride = Int64(n_k128) * _p8k_sb_bytes_dyn(rate)
            w1_base_e = Int64(w1_codes_ptr.toint()) + e_off
            rs_base = Int64(w1_scales_ptr.toint()) + Int64(eid) * Int64(
                2 * self.inter * 2
            )
            act_route_base = Int64(d_act_raw_ptr.toint()) + Int64(route) * Int64(
                self.inter * 2
            )

            rep = Int32(0)
            while rep < n_rep:
                n16_idx = bidx_i * n_rep + rep
                n16_tot = (
                    (Int32(self.inter // 16) + n16_idx)
                    if is_up != Int32(0)
                    else n16_idx
                )
                base_sb = w1_base_e + Int64(n16_tot) * sb_stride

                if cutlass.const_expr(self.pre_expand_x):
                    acc0, acc1 = _p8k_dec_full_dispatch(
                        base_sb,
                        s_x,
                        s_pair,
                        k_half,
                        Int32(2),
                        n_k128,
                        lane,
                        rate,
                        l2_policy,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                else:
                    acc0, acc1 = _p8k_dec_full_compact_dispatch(
                        base_sb,
                        s_x,
                        s_sf_u8,
                        s_pair,
                        k_half,
                        Int32(2),
                        n_k128,
                        lane,
                        rate,
                        l2_policy,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                acc0 = acc0 + b3_shfl_xor_f32(acc0, 1)
                acc0 = acc0 + b3_shfl_xor_f32(acc0, 2)
                acc1 = acc1 + b3_shfl_xor_f32(acc1, 1)
                acc1 = acc1 + b3_shfl_xor_f32(acc1, 2)
                if t_in_4 == Int32(0):
                    b3_st_shared_f32(
                        s_part + Uint32(((warp * Int32(16) + r_in_8) << Int32(2))), acc0
                    )
                    b3_st_shared_f32(
                        s_part
                        + Uint32(((warp * Int32(16) + r_in_8 + Int32(8)) << Int32(2))),
                        acc1,
                    )
                cute.arch.sync_threads()
                if tid < Int32(16):
                    col = n16_idx * Int32(16) + tid
                    rsg = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                    rsu = b3_ld_nc_f16_as_f32(
                        rs_base + Int64(self.inter + col) * Int64(2)
                    )
                    g = (
                        b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                        + b3_ld_shared_f32(
                            s_part + Uint32((Int32(16) + tid) << Int32(2))
                        )
                    ) * rsg
                    u = (
                        b3_ld_shared_f32(s_part + Uint32((Int32(32) + tid) << Int32(2)))
                        + b3_ld_shared_f32(
                            s_part + Uint32((Int32(48) + tid) << Int32(2))
                        )
                    ) * rsu
                    act_v = b3_act_gated(g, u, self.activation, self.clamp_scale)
                    b3_st_global_f16_from_f32(
                        act_route_base + Int64(col) * Int64(2), act_v
                    )
                cute.arch.sync_threads()
                rep = rep + Int32(1)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33DecW2FusedH128Kernel:
    """Multi-N DecW2 (8 CTAs/SM @ 64 regs, 10.5 KiB SMEM): loads s_pair + H128 ONCE per CTA across n_rep tiles!"""

    max_rregcount = 64

    def __init__(
        self,
        *,
        experts: int = 384,
        hidden: int = 5120,
        inter: int = 1152,
        n_tile: int = 32,
        out_is_fp16: bool = True,
        apply_h128: bool = True,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "pair_msb",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 64,
    ):
        self.experts = int(experts)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.n_tile = int(n_tile)
        self.out_is_fp16 = bool(out_is_fp16)
        self.apply_h128 = bool(apply_h128)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)

    @cute.jit
    def __call__(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
        n_routes: Int32,
        n_rep: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = Int32(self.hidden // self.n_tile) // n_rep
        self.kernel(
            w2_codes_ptr,
            w2_offs_ptr,
            w2_rates_ptr,
            w2_scales_ptr,
            lut_ptr,
            d_act_raw_ptr,
            topk_ids_ptr,
            routes_out_ptr,
            n_rep,
        ).launch(grid=(grid_x, n_routes, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
        n_rep: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        x_h2_u32 = self.inter // 2
        smem = cute.arch.alloc_smem(
            Uint32, dec_w2_smem_u32(self.inter, self.lut_entries), alignment=16
        )
        s_x_h2 = shared_ptr_to_u32(smem)
        s_part = s_x_h2 + Uint32(x_h2_u32 * 4)
        s_pair = s_part + Uint32(64 * 4)

        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        bidx_i = Int32(bidx)
        route = Int32(bidy)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)
        l2_policy = create_l2_evict_first_policy()

        eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
        if eid < Int32(0) or eid >= Int32(self.experts):
            rep = Int32(0)
            while rep < n_rep:
                n_blk = bidx_i * n_rep + rep
                if tid < Int32(self.n_tile):
                    col = n_blk * Int32(self.n_tile) + tid
                    if cutlass.const_expr(self.out_is_fp16):
                        b3_st_global_f16_from_f32(
                            Int64(routes_out_ptr.toint())
                            + (Int64(route) * Int64(self.hidden) + Int64(col))
                            * Int64(2),
                            Float32(0.0),
                        )
                    else:
                        b3_st_global_f32(
                            Int64(routes_out_ptr.toint())
                            + (Int64(route) * Int64(self.hidden) + Int64(col))
                            * Int64(4),
                            Float32(0.0),
                        )
                rep = rep + Int32(1)
        else:
            rate = Int32(b3_ld_nc_u8(Int64(w2_rates_ptr.toint()) + Int64(eid)))
            lut_row = rate if cutlass.const_expr(self.per_rate_lut) else Int32(0)
            bvt33_load_codebook_smem_v4_n(
                s_pair, lut_ptr, lut_row, tid, 128, self.lut_entries
            )
            n_i128 = Int32(self.inter // 128)
            act_base = Int64(d_act_raw_ptr.toint()) + Int64(route) * Int64(
                self.inter * 2
            )
            blk = warp
            while blk < n_i128:
                col = (blk << Int32(7)) + (lane << Int32(2))
                r0, r1 = b3_ld_nc_v2_u32(act_base + Int64(col) * Int64(2))
                v0, v1 = b3_unpack_h2_to_f32x2(r0)
                v2, v3 = b3_unpack_h2_to_f32x2(r1)
                if cutlass.const_expr(self.apply_h128):
                    v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                b3_st_shared_u32(
                    s_x_h2 + Uint32((col >> Int32(1)) * Int32(4)),
                    b3_pack_f32x2_to_h2(v0, v1),
                )
                b3_st_shared_u32(
                    s_x_h2 + Uint32(((col >> Int32(1)) + Int32(1)) * Int32(4)),
                    b3_pack_f32x2_to_h2(v2, v3),
                )
                blk = blk + Int32(4)
            cute.arch.sync_threads()
            n_k128 = Int32(self.inter // 128)
            e_off = b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(eid) * Int64(8))
            sb_stride = Int64(n_k128) * _p8k_sb_bytes_dyn(rate)
            w2_base_e = Int64(w2_codes_ptr.toint()) + e_off
            rs_base = Int64(w2_scales_ptr.toint()) + Int64(eid) * Int64(self.hidden * 2)

            rep = Int32(0)
            while rep < n_rep:
                n_blk = bidx_i * n_rep + rep
                if cutlass.const_expr(self.n_tile == 32):
                    n16_tot = n_blk * Int32(2) + (warp >> Int32(1))
                    k_start = warp & Int32(1)
                    k_step = Int32(2)
                else:
                    n16_tot = n_blk * Int32(4) + warp
                    k_start = Int32(0)
                    k_step = Int32(1)
                base_sb = w2_base_e + Int64(n16_tot) * sb_stride

                acc0, acc1 = _p8k_dec_full_dispatch(
                    base_sb,
                    s_x_h2,
                    s_pair,
                    k_start,
                    k_step,
                    n_k128,
                    lane,
                    rate,
                    l2_policy,
                    self.use_noalloc,
                    self.lut_entries,
                    self.sign_xor_mode,
                )
                acc0 = acc0 + b3_shfl_xor_f32(acc0, 1)
                acc0 = acc0 + b3_shfl_xor_f32(acc0, 2)
                acc1 = acc1 + b3_shfl_xor_f32(acc1, 1)
                acc1 = acc1 + b3_shfl_xor_f32(acc1, 2)

                if cutlass.const_expr(self.n_tile == 32):
                    if t_in_4 == Int32(0):
                        b3_st_shared_f32(
                            s_part + Uint32(((warp * Int32(16) + r_in_8) << Int32(2))),
                            acc0,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(16) + r_in_8 + Int32(8)) << Int32(2))
                            ),
                            acc1,
                        )
                    cute.arch.sync_threads()
                    if tid < Int32(32):
                        half_n = tid >> Int32(4)
                        r_loc = tid & Int32(15)
                        col = n_blk * Int32(32) + tid
                        rs = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                        val = (
                            b3_ld_shared_f32(
                                s_part
                                + Uint32(((half_n * Int32(32) + r_loc) << Int32(2)))
                            )
                            + b3_ld_shared_f32(
                                s_part
                                + Uint32(
                                    (
                                        (half_n * Int32(32) + Int32(16) + r_loc)
                                        << Int32(2)
                                    )
                                )
                            )
                        ) * rs
                        if cutlass.const_expr(self.out_is_fp16):
                            b3_st_global_f16_from_f32(
                                Int64(routes_out_ptr.toint())
                                + (Int64(route) * Int64(self.hidden) + Int64(col))
                                * Int64(2),
                                val,
                            )
                        else:
                            b3_st_global_f32(
                                Int64(routes_out_ptr.toint())
                                + (Int64(route) * Int64(self.hidden) + Int64(col))
                                * Int64(4),
                                val,
                            )
                    cute.arch.sync_threads()
                else:
                    if t_in_4 == Int32(0):
                        c0 = n16_tot * Int32(16) + r_in_8
                        c1 = c0 + Int32(8)
                        acc0 = acc0 * b3_ld_nc_f16_as_f32(
                            rs_base + Int64(c0) * Int64(2)
                        )
                        acc1 = acc1 * b3_ld_nc_f16_as_f32(
                            rs_base + Int64(c1) * Int64(2)
                        )
                        if cutlass.const_expr(self.out_is_fp16):
                            o_base = Int64(routes_out_ptr.toint()) + Int64(
                                route
                            ) * Int64(self.hidden * 2)
                            b3_st_global_f16_from_f32(
                                o_base + Int64(c0) * Int64(2), acc0
                            )
                            b3_st_global_f16_from_f32(
                                o_base + Int64(c1) * Int64(2), acc1
                            )
                        else:
                            o_base = Int64(routes_out_ptr.toint()) + Int64(
                                route
                            ) * Int64(self.hidden * 4)
                            b3_st_global_f32(o_base + Int64(c0) * Int64(4), acc0)
                            b3_st_global_f32(o_base + Int64(c1) * Int64(4), acc1)
                rep = rep + Int32(1)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# 2. REGIME 1 (M = 8..128): 4-Warp & 8-Warp M16W1 + 5-CTA/SM M16W2 (0 Spills!)
# =============================================================================


@cute.jit
def _p8k_m16_w1_4w_kloop(
    g_acc,
    u_acc,
    w1_base_e: Int64,
    w_n16_g0: Int32,
    w_n16_u0: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    s_pair: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    l2_policy: Uint64,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    n_k128 = Int32(hidden // 128)
    sb_bytes = Int64(P8K_RATE_SB_BYTES[int(rate)])
    stg = Int32(0)
    k128 = Int32(0)
    while k128 < n_k128:
        nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
        if k128 + Int32(1) < n_k128:
            _m16_stage_a_tok(
                s_a,
                s_sfa,
                s_tok,
                packed_a_i64,
                scale_flat_i64,
                tid,
                nxt,
                k128 + Int32(1),
                hidden,
            )
        addr_g0 = w1_base_e + (Int64(w_n16_g0) * Int64(n_k128) + Int64(k128)) * sb_bytes
        addr_g1 = (
            w1_base_e
            + (Int64(w_n16_g0 + Int32(1)) * Int64(n_k128) + Int64(k128)) * sb_bytes
        )
        addr_u0 = w1_base_e + (Int64(w_n16_u0) * Int64(n_k128) + Int64(k128)) * sb_bytes
        addr_u1 = (
            w1_base_e
            + (Int64(w_n16_u0 + Int32(1)) * Int64(n_k128) + Int64(k128)) * sb_bytes
        )
        rg0 = bvt33_load_raw_const(addr_g0, lane, rate, l2_policy, use_noalloc)
        rg1 = bvt33_load_raw_const(addr_g1, lane, rate, l2_policy, use_noalloc)
        ru0 = bvt33_load_raw_const(addr_u0, lane, rate, l2_policy, use_noalloc)
        ru1 = bvt33_load_raw_const(addr_u1, lane, rate, l2_policy, use_noalloc)
        if k128 + Int32(1) < n_k128:
            b3_cp_async_wait(1)
        else:
            b3_cp_async_wait(0)
        cute.arch.sync_threads()
        sfa4 = b3_ld_shared_u32(
            s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
        )
        for ks in cutlass.range_constexpr(4):
            a_addr = s_a + Uint32(
                (stg * Int32(16 * 128))
                + (ld_r * Int32(128))
                + (((Int32(ks * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
            )
            a0, a1, a2, a3 = b3_ldmatrix_x4(a_addr)
            sfa = sfa4 >> Uint32(ks * 8)
            wp0, wp1 = bvt33_extract_ks_pair8k_const(rg0, ks, rate)
            wp2, wp3 = bvt33_extract_ks_pair8k_const(rg1, ks, rate)
            b00, b01 = bvt33_unpack_qmma_pair8k(
                wp0, s_pair, rate, lut_entries, sign_xor_mode
            )
            b10, b11 = bvt33_unpack_qmma_pair8k(
                wp1, s_pair, rate, lut_entries, sign_xor_mode
            )
            b20, b21 = bvt33_unpack_qmma_pair8k(
                wp2, s_pair, rate, lut_entries, sign_xor_mode
            )
            b30, b31 = bvt33_unpack_qmma_pair8k(
                wp3, s_pair, rate, lut_entries, sign_xor_mode
            )
            out_g = b33_mma_4x_e4m3_sfb127(
                g_acc[0],
                g_acc[1],
                g_acc[2],
                g_acc[3],
                g_acc[4],
                g_acc[5],
                g_acc[6],
                g_acc[7],
                g_acc[8],
                g_acc[9],
                g_acc[10],
                g_acc[11],
                g_acc[12],
                g_acc[13],
                g_acc[14],
                g_acc[15],
                a0,
                a1,
                a2,
                a3,
                b00,
                b01,
                b10,
                b11,
                b20,
                b21,
                b30,
                b31,
                sfa,
            )
            for ii in cutlass.range_constexpr(16):
                g_acc[ii] = out_g[ii]
            wp0, wp1 = bvt33_extract_ks_pair8k_const(ru0, ks, rate)
            wp2, wp3 = bvt33_extract_ks_pair8k_const(ru1, ks, rate)
            b00, b01 = bvt33_unpack_qmma_pair8k(
                wp0, s_pair, rate, lut_entries, sign_xor_mode
            )
            b10, b11 = bvt33_unpack_qmma_pair8k(
                wp1, s_pair, rate, lut_entries, sign_xor_mode
            )
            b20, b21 = bvt33_unpack_qmma_pair8k(
                wp2, s_pair, rate, lut_entries, sign_xor_mode
            )
            b30, b31 = bvt33_unpack_qmma_pair8k(
                wp3, s_pair, rate, lut_entries, sign_xor_mode
            )
            out_u = b33_mma_4x_e4m3_sfb127(
                u_acc[0],
                u_acc[1],
                u_acc[2],
                u_acc[3],
                u_acc[4],
                u_acc[5],
                u_acc[6],
                u_acc[7],
                u_acc[8],
                u_acc[9],
                u_acc[10],
                u_acc[11],
                u_acc[12],
                u_acc[13],
                u_acc[14],
                u_acc[15],
                a0,
                a1,
                a2,
                a3,
                b00,
                b01,
                b10,
                b11,
                b20,
                b21,
                b30,
                b31,
                sfa,
            )
            for ii in cutlass.range_constexpr(16):
                u_acc[ii] = out_u[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class Bvt33M16W1Fused4WarpKernel:
    """4-warp (128T) fused Gate+Up M16W1 (4 CTAs/SM @ 128 regs, 14.3 KiB SMEM, 0 spills!)."""

    max_rregcount = 128

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        apply_h128: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "pair_msb",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 128,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.apply_h128 = bool(apply_h128)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        d_inter_sf_ptr: cute.Pointer,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            w1_scales_ptr,
            lut_ptr,
            packed_a_ptr,
            scale_flat_ptr,
            d_sorted_tok_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            d_inter_a_ptr,
            d_inter_sf_ptr,
        ).launch(grid=(grid_ctas, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        d_inter_sf_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cute.arch.alloc_smem(
            Uint32, M16_W1_4W_BASE_SMEM_U32 + (self.lut_entries // 2), alignment=16
        )
        s_a = shared_ptr_to_u32(smem)
        s_sfa = s_a + Uint32(6144)
        s_tok = s_sfa + Uint32(192)
        s_task = s_tok + Uint32(64)
        s_pair = s_task + Uint32(16)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        loaded_rate = Int32(-1)
        if cutlass.const_expr(not self.per_rate_lut):
            bvt33_load_codebook_smem_v4_n(
                s_pair, lut_ptr, Int32(0), tid, 128, self.lut_entries
            )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        sfa_row_lane = g_id + ((lane & Int32(1)) << Int32(3))
        l2_policy = create_l2_evict_first_policy()

        n_n128 = Int32(self.inter // 128)
        meta_i64 = Int64(d_meta_ptr.toint())
        total_tasks = b3_ld_nc_i32(meta_i64) * n_n128
        packed_a_i64 = Int64(packed_a_ptr.toint())
        scale_flat_i64 = Int64(scale_flat_ptr.toint())
        cute.arch.sync_threads()

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                b3_st_shared_i32(
                    s_task, b3_atomic_add_global_i32(meta_i64 + Int64(4), Int32(1))
                )
            cute.arch.sync_threads()
            task = b3_ld_shared_i32(s_task)
            if task >= total_tasks:
                keep_going = Int32(0)
            else:
                t_idx = task // n_n128
                n128_i = task - t_idx * n_n128
                eid = b3_ld_nc_i32(
                    Int64(d_tile_eid_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_off = b3_ld_nc_i32(
                    Int64(d_tile_off_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_cnt = b3_ld_nc_i32(
                    Int64(d_tile_cnt_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
                e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
                if tid < Int32(16):
                    tk = (
                        b3_ld_nc_i32(
                            Int64(d_sorted_tok_ptr.toint())
                            + Int64(t_off + tid) * Int64(4)
                        )
                        if tid < t_cnt
                        else Int32(-1)
                    )
                    b3_st_shared_i32(s_tok + Uint32(tid << Int32(2)), tk)
                if cutlass.const_expr(self.per_rate_lut):
                    if rate != loaded_rate:
                        bvt33_load_codebook_smem_v4_n(
                            s_pair, lut_ptr, rate, tid, 128, self.lut_entries
                        )
                        loaded_rate = rate
                cute.arch.sync_threads()

                g_acc = cute.make_rmem_tensor((16,), Float32)
                u_acc = cute.make_rmem_tensor((16,), Float32)
                for ii in cutlass.range_constexpr(16):
                    g_acc[ii] = Float32(0.0)
                    u_acc[ii] = Float32(0.0)
                _m16_stage_a_tok(
                    s_a,
                    s_sfa,
                    s_tok,
                    packed_a_i64,
                    scale_flat_i64,
                    tid,
                    Int32(0),
                    Int32(0),
                    self.hidden,
                )
                w_n16_g0 = n128_i * Int32(8) + warp * Int32(2)
                w_n16_u0 = Int32(self.inter // 16) + w_n16_g0
                w1_base_e = Int64(w1_codes_ptr.toint()) + e_off

                if rate == Int32(0):
                    _p8k_m16_w1_4w_kloop(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        0,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(1):
                    _p8k_m16_w1_4w_kloop(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        1,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(3):
                    _p8k_m16_w1_4w_kloop(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        3,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(5):
                    _p8k_m16_w1_4w_kloop(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        5,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(6):
                    _p8k_m16_w1_4w_kloop(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        6,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                else:
                    _p8k_m16_w1_4w_kloop(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        7,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                cute.arch.sync_threads()

                c_base = warp * Int32(32) + t_id * Int32(2)
                r0 = g_id
                r1 = g_id + Int32(8)
                rsg_base = Int64(w1_scales_ptr.toint()) + (
                    Int64(eid) * Int64(2 * self.inter) + Int64(n128_i << Int32(7))
                ) * Int64(2)
                rsu_base = rsg_base + Int64(self.inter * 2)
                for ni in cutlass.range_constexpr(4):
                    c = c_base + Int32(ni * 8)
                    sg0 = b3_ld_nc_f16_as_f32(rsg_base + Int64(c) * Int64(2))
                    sg1 = b3_ld_nc_f16_as_f32(rsg_base + Int64(c + Int32(1)) * Int64(2))
                    su0 = b3_ld_nc_f16_as_f32(rsu_base + Int64(c) * Int64(2))
                    su1 = b3_ld_nc_f16_as_f32(rsu_base + Int64(c + Int32(1)) * Int64(2))
                    h_r0 = b3_pack_f32x2_to_h2(
                        b3_act_gated(
                            g_acc[ni * 4 + 0] * sg0,
                            u_acc[ni * 4 + 0] * su0,
                            self.activation,
                            self.clamp_scale,
                        ),
                        b3_act_gated(
                            g_acc[ni * 4 + 1] * sg1,
                            u_acc[ni * 4 + 1] * su1,
                            self.activation,
                            self.clamp_scale,
                        ),
                    )
                    h_r1 = b3_pack_f32x2_to_h2(
                        b3_act_gated(
                            g_acc[ni * 4 + 2] * sg0,
                            u_acc[ni * 4 + 2] * su0,
                            self.activation,
                            self.clamp_scale,
                        ),
                        b3_act_gated(
                            g_acc[ni * 4 + 3] * sg1,
                            u_acc[ni * 4 + 3] * su1,
                            self.activation,
                            self.clamp_scale,
                        ),
                    )
                    b3_st_shared_u32(
                        s_a + Uint32((r0 * Int32(128) + c) * Int32(2)), h_r0
                    )
                    b3_st_shared_u32(
                        s_a + Uint32((r1 * Int32(128) + c) * Int32(2)), h_r1
                    )
                cute.arch.sync_threads()

                ia_i64 = Int64(d_inter_a_ptr.toint())
                isf_i64 = Int64(d_inter_sf_ptr.toint())
                rr = warp
                while rr < t_cnt:
                    srow = Int64(t_off + rr)
                    col = lane << Int32(2)
                    p0, p1 = b3_ld_shared_v2_u32(
                        s_a + Uint32((rr * Int32(128) + col) * Int32(2))
                    )
                    v0, v1 = b3_unpack_h2_to_f32x2(p0)
                    v2, v3 = b3_unpack_h2_to_f32x2(p1)
                    if cutlass.const_expr(self.apply_h128):
                        v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                    v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                    bmax = b3_fmax_f32(
                        b3_fmax_f32(b3_fabs_f32(v0), b3_fabs_f32(v1)),
                        b3_fmax_f32(b3_fabs_f32(v2), b3_fabs_f32(v3)),
                    )
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 1))
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 2))
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 4))
                    ue, inv_s = b3_pow2_ceil_ue8m0(bmax)
                    b3_st_global_u32(
                        ia_i64
                        + srow * Int64(self.inter)
                        + Int64((n128_i << Int32(7)) + col),
                        b3_f32x4_to_e4m3x4(v0, v1, v2, v3, inv_s),
                    )
                    if (lane & Int32(7)) == Int32(0):
                        b3_st_global_u8(
                            isf_i64
                            + srow * Int64(self.inter // 32)
                            + Int64((n128_i << Int32(2)) + (lane >> Int32(3))),
                            ue,
                        )
                    rr = rr + Int32(4)
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _p8k_m16_w1_8w_kloop(
    acc,
    w1_base_e: Int64,
    w_n16_0: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    s_pair: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    l2_policy: Uint64,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    n_k128 = Int32(hidden // 128)
    sb_bytes = Int64(P8K_RATE_SB_BYTES[int(rate)])
    stg = Int32(0)
    k128 = Int32(0)
    while k128 < n_k128:
        nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
        if k128 + Int32(1) < n_k128:
            _m16_stage_a_tok_256(
                s_a,
                s_sfa,
                s_tok,
                packed_a_i64,
                scale_flat_i64,
                tid,
                nxt,
                k128 + Int32(1),
                hidden,
            )
        addr0 = w1_base_e + (Int64(w_n16_0) * Int64(n_k128) + Int64(k128)) * sb_bytes
        addr1 = (
            w1_base_e
            + (Int64(w_n16_0 + Int32(1)) * Int64(n_k128) + Int64(k128)) * sb_bytes
        )
        r0 = bvt33_load_raw_const(addr0, lane, rate, l2_policy, use_noalloc)
        r1 = bvt33_load_raw_const(addr1, lane, rate, l2_policy, use_noalloc)
        if k128 + Int32(1) < n_k128:
            b3_cp_async_wait(1)
        else:
            b3_cp_async_wait(0)
        cute.arch.sync_threads()
        sfa4 = b3_ld_shared_u32(
            s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
        )
        for ks in cutlass.range_constexpr(4):
            a_addr = s_a + Uint32(
                (stg * Int32(16 * 128))
                + (ld_r * Int32(128))
                + (((Int32(ks * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
            )
            a0, a1, a2, a3 = b3_ldmatrix_x4(a_addr)
            sfa = sfa4 >> Uint32(ks * 8)
            wp0, wp1 = bvt33_extract_ks_pair8k_const(r0, ks, rate)
            wp2, wp3 = bvt33_extract_ks_pair8k_const(r1, ks, rate)
            b00, b01 = bvt33_unpack_qmma_pair8k(
                wp0, s_pair, rate, lut_entries, sign_xor_mode
            )
            b10, b11 = bvt33_unpack_qmma_pair8k(
                wp1, s_pair, rate, lut_entries, sign_xor_mode
            )
            b20, b21 = bvt33_unpack_qmma_pair8k(
                wp2, s_pair, rate, lut_entries, sign_xor_mode
            )
            b30, b31 = bvt33_unpack_qmma_pair8k(
                wp3, s_pair, rate, lut_entries, sign_xor_mode
            )
            out_d = b33_mma_4x_e4m3_sfb127(
                acc[0],
                acc[1],
                acc[2],
                acc[3],
                acc[4],
                acc[5],
                acc[6],
                acc[7],
                acc[8],
                acc[9],
                acc[10],
                acc[11],
                acc[12],
                acc[13],
                acc[14],
                acc[15],
                a0,
                a1,
                a2,
                a3,
                b00,
                b01,
                b10,
                b11,
                b20,
                b21,
                b30,
                b31,
                sfa,
            )
            for ii in cutlass.range_constexpr(16):
                acc[ii] = out_d[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class Bvt33M16W1Fused8WarpKernel:
    """8-warp (256T) Gate||Up parallel M16W1 (2 CTAs/SM @ 128 regs, 16.5 KiB SMEM, 0 spills!)."""

    max_rregcount = 128

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        apply_h128: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "pair_msb",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 128,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.apply_h128 = bool(apply_h128)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        d_inter_sf_ptr: cute.Pointer,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            w1_scales_ptr,
            lut_ptr,
            packed_a_ptr,
            scale_flat_ptr,
            d_sorted_tok_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            d_inter_a_ptr,
            d_inter_sf_ptr,
        ).launch(grid=(grid_ctas, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        d_inter_sf_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cute.arch.alloc_smem(
            Uint32, M16_W1_8W_BASE_SMEM_U32 + (self.lut_entries // 2), alignment=16
        )
        s_a = shared_ptr_to_u32(smem)
        s_sfa = s_a + Uint32(6144)
        s_tok = s_a + Uint32(8192)
        s_task = s_tok + Uint32(64)
        s_pair = s_task + Uint32(16)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        loaded_rate = Int32(-1)
        if cutlass.const_expr(not self.per_rate_lut):
            bvt33_load_codebook_smem_v4_n(
                s_pair, lut_ptr, Int32(0), tid, 256, self.lut_entries
            )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        is_up = warp >> Int32(2)
        w_loc = warp & Int32(3)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        sfa_row_lane = g_id + ((lane & Int32(1)) << Int32(3))
        l2_policy = create_l2_evict_first_policy()

        n_n128 = Int32(self.inter // 128)
        meta_i64 = Int64(d_meta_ptr.toint())
        total_tasks = b3_ld_nc_i32(meta_i64) * n_n128
        packed_a_i64 = Int64(packed_a_ptr.toint())
        scale_flat_i64 = Int64(scale_flat_ptr.toint())
        cute.arch.sync_threads()

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                b3_st_shared_i32(
                    s_task, b3_atomic_add_global_i32(meta_i64 + Int64(4), Int32(1))
                )
            cute.arch.sync_threads()
            task = b3_ld_shared_i32(s_task)
            if task >= total_tasks:
                keep_going = Int32(0)
            else:
                t_idx = task // n_n128
                n128_i = task - t_idx * n_n128
                eid = b3_ld_nc_i32(
                    Int64(d_tile_eid_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_off = b3_ld_nc_i32(
                    Int64(d_tile_off_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_cnt = b3_ld_nc_i32(
                    Int64(d_tile_cnt_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
                e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
                if tid < Int32(16):
                    tk = (
                        b3_ld_nc_i32(
                            Int64(d_sorted_tok_ptr.toint())
                            + Int64(t_off + tid) * Int64(4)
                        )
                        if tid < t_cnt
                        else Int32(-1)
                    )
                    b3_st_shared_i32(s_tok + Uint32(tid << Int32(2)), tk)
                if cutlass.const_expr(self.per_rate_lut):
                    if rate != loaded_rate:
                        bvt33_load_codebook_smem_v4_n(
                            s_pair, lut_ptr, rate, tid, 256, self.lut_entries
                        )
                        loaded_rate = rate
                cute.arch.sync_threads()

                acc = cute.make_rmem_tensor((16,), Float32)
                for ii in cutlass.range_constexpr(16):
                    acc[ii] = Float32(0.0)
                _m16_stage_a_tok_256(
                    s_a,
                    s_sfa,
                    s_tok,
                    packed_a_i64,
                    scale_flat_i64,
                    tid,
                    Int32(0),
                    Int32(0),
                    self.hidden,
                )
                w_n16_0 = (
                    n128_i * Int32(8)
                    + w_loc * Int32(2)
                    + (Int32(self.inter // 16) if is_up != Int32(0) else Int32(0))
                )
                w1_base_e = Int64(w1_codes_ptr.toint()) + e_off

                if rate == Int32(0):
                    _p8k_m16_w1_8w_kloop(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        0,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(1):
                    _p8k_m16_w1_8w_kloop(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        1,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(3):
                    _p8k_m16_w1_8w_kloop(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        3,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(5):
                    _p8k_m16_w1_8w_kloop(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        5,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(6):
                    _p8k_m16_w1_8w_kloop(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        6,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                else:
                    _p8k_m16_w1_8w_kloop(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        s_pair,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.hidden,
                        7,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                cute.arch.sync_threads()

                c_base = w_loc * Int32(32) + t_id * Int32(2)
                r0 = g_id
                r1 = g_id + Int32(8)
                rs_base = Int64(w1_scales_ptr.toint()) + (
                    Int64(eid) * Int64(2 * self.inter)
                    + (Int64(self.inter) if is_up != Int32(0) else Int64(0))
                    + Int64(n128_i << Int32(7))
                ) * Int64(2)
                plane_off = Uint32(4096) if is_up != Int32(0) else Uint32(0)
                for ni in cutlass.range_constexpr(4):
                    c = c_base + Int32(ni * 8)
                    s0 = b3_ld_nc_f16_as_f32(rs_base + Int64(c) * Int64(2))
                    s1 = b3_ld_nc_f16_as_f32(rs_base + Int64(c + Int32(1)) * Int64(2))
                    v0, v1 = acc[ni * 4 + 0] * s0, acc[ni * 4 + 1] * s1
                    v2, v3 = acc[ni * 4 + 2] * s0, acc[ni * 4 + 3] * s1
                    if is_up == Int32(0):
                        v0 = b3_act_gate(v0, self.activation, self.clamp_scale)
                        v1 = b3_act_gate(v1, self.activation, self.clamp_scale)
                        v2 = b3_act_gate(v2, self.activation, self.clamp_scale)
                        v3 = b3_act_gate(v3, self.activation, self.clamp_scale)
                    else:
                        v0 = b3_act_up(v0, self.clamp_scale)
                        v1 = b3_act_up(v1, self.clamp_scale)
                        v2 = b3_act_up(v2, self.clamp_scale)
                        v3 = b3_act_up(v3, self.clamp_scale)
                    b3_st_shared_u32(
                        s_a + plane_off + Uint32((r0 * Int32(128) + c) * Int32(2)),
                        b3_pack_f32x2_to_h2(v0, v1),
                    )
                    b3_st_shared_u32(
                        s_a + plane_off + Uint32((r1 * Int32(128) + c) * Int32(2)),
                        b3_pack_f32x2_to_h2(v2, v3),
                    )
                cute.arch.sync_threads()

                ia_i64 = Int64(d_inter_a_ptr.toint())
                isf_i64 = Int64(d_inter_sf_ptr.toint())
                rr = warp
                while rr < t_cnt:
                    srow = Int64(t_off + rr)
                    col = lane << Int32(2)
                    rg0, rg1 = b3_ld_shared_v2_u32(
                        s_a + Uint32((rr * Int32(128) + col) * Int32(2))
                    )
                    ru0, ru1 = b3_ld_shared_v2_u32(
                        s_a + Uint32(4096) + Uint32((rr * Int32(128) + col) * Int32(2))
                    )
                    g0, g1 = b3_unpack_h2_to_f32x2(rg0)
                    g2, g3 = b3_unpack_h2_to_f32x2(rg1)
                    u0, u1 = b3_unpack_h2_to_f32x2(ru0)
                    u2, u3 = b3_unpack_h2_to_f32x2(ru1)
                    v0, v1, v2, v3 = g0 * u0, g1 * u1, g2 * u2, g3 * u3
                    if cutlass.const_expr(self.apply_h128):
                        v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                    v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                    bmax = b3_fmax_f32(
                        b3_fmax_f32(b3_fabs_f32(v0), b3_fabs_f32(v1)),
                        b3_fmax_f32(b3_fabs_f32(v2), b3_fabs_f32(v3)),
                    )
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 1))
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 2))
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 4))
                    ue, inv_s = b3_pow2_ceil_ue8m0(bmax)
                    b3_st_global_u32(
                        ia_i64
                        + srow * Int64(self.inter)
                        + Int64((n128_i << Int32(7)) + col),
                        b3_f32x4_to_e4m3x4(v0, v1, v2, v3, inv_s),
                    )
                    if (lane & Int32(7)) == Int32(0):
                        b3_st_global_u8(
                            isf_i64
                            + srow * Int64(self.inter // 32)
                            + Int64((n128_i << Int32(2)) + (lane >> Int32(3))),
                            ue,
                        )
                    rr = rr + Int32(8)
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _p8k_m16_w2_kloop(
    d_acc,
    w2_base_e: Int64,
    w_n16_0: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_pair: Uint32,
    inter_a_i64: Int64,
    inter_sf_i64: Int64,
    t_off: Int32,
    t_cnt: Int32,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    l2_policy: Uint64,
    inter: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    n_k128 = Int32(inter // 128)
    sb_bytes = Int64(P8K_RATE_SB_BYTES[int(rate)])
    stg = Int32(0)
    k128 = Int32(0)
    while k128 < n_k128:
        nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
        if k128 + Int32(1) < n_k128:
            _m16_stage_a_inter(
                s_a,
                s_sfa,
                inter_a_i64,
                inter_sf_i64,
                t_off,
                t_cnt,
                tid,
                nxt,
                k128 + Int32(1),
                inter,
            )
        addr0 = w2_base_e + (Int64(w_n16_0) * Int64(n_k128) + Int64(k128)) * sb_bytes
        addr1 = (
            w2_base_e
            + (Int64(w_n16_0 + Int32(1)) * Int64(n_k128) + Int64(k128)) * sb_bytes
        )
        r0 = bvt33_load_raw_const(addr0, lane, rate, l2_policy, use_noalloc)
        r1 = bvt33_load_raw_const(addr1, lane, rate, l2_policy, use_noalloc)
        if k128 + Int32(1) < n_k128:
            b3_cp_async_wait(1)
        else:
            b3_cp_async_wait(0)
        cute.arch.sync_threads()
        sfa4 = b3_ld_shared_u32(
            s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
        )
        for ks in cutlass.range_constexpr(4):
            a_addr = s_a + Uint32(
                (stg * Int32(16 * 128))
                + (ld_r * Int32(128))
                + (((Int32(ks * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
            )
            a0, a1, a2, a3 = b3_ldmatrix_x4(a_addr)
            sfa = sfa4 >> Uint32(ks * 8)
            wp0, wp1 = bvt33_extract_ks_pair8k_const(r0, ks, rate)
            wp2, wp3 = bvt33_extract_ks_pair8k_const(r1, ks, rate)
            b00, b01 = bvt33_unpack_qmma_pair8k(
                wp0, s_pair, rate, lut_entries, sign_xor_mode
            )
            b10, b11 = bvt33_unpack_qmma_pair8k(
                wp1, s_pair, rate, lut_entries, sign_xor_mode
            )
            b20, b21 = bvt33_unpack_qmma_pair8k(
                wp2, s_pair, rate, lut_entries, sign_xor_mode
            )
            b30, b31 = bvt33_unpack_qmma_pair8k(
                wp3, s_pair, rate, lut_entries, sign_xor_mode
            )
            out_d = b33_mma_4x_e4m3_sfb127(
                d_acc[0],
                d_acc[1],
                d_acc[2],
                d_acc[3],
                d_acc[4],
                d_acc[5],
                d_acc[6],
                d_acc[7],
                d_acc[8],
                d_acc[9],
                d_acc[10],
                d_acc[11],
                d_acc[12],
                d_acc[13],
                d_acc[14],
                d_acc[15],
                a0,
                a1,
                a2,
                a3,
                b00,
                b01,
                b10,
                b11,
                b20,
                b21,
                b30,
                b31,
                sfa,
            )
            for ii in cutlass.range_constexpr(16):
                d_acc[ii] = out_d[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class Bvt33M16W2Kernel:
    """4-warp (128T) persistent M16W2 (5 CTAs/SM @ 96 regs or 4 CTAs/SM @ 128 regs, 14.3 KiB SMEM, 0 spills!)."""

    max_rregcount = 96

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        out_is_fp16: bool = True,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "pair_msb",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 96,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.out_is_fp16 = bool(out_is_fp16)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)

    @cute.jit
    def __call__(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        d_inter_sf_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w2_codes_ptr,
            w2_offs_ptr,
            w2_rates_ptr,
            w2_scales_ptr,
            lut_ptr,
            d_inter_a_ptr,
            d_inter_sf_ptr,
            d_sorted_route_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            routes_out_ptr,
        ).launch(grid=(grid_ctas, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        d_inter_sf_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cute.arch.alloc_smem(
            Uint32, M16_W2_BASE_SMEM_U32 + (self.lut_entries // 2), alignment=16
        )
        s_a = shared_ptr_to_u32(smem)
        s_sfa = s_a + Uint32(6144)
        s_route = s_sfa + Uint32(192)
        s_task = s_route + Uint32(64)
        s_pair = s_task + Uint32(16)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        loaded_rate = Int32(-1)
        if cutlass.const_expr(not self.per_rate_lut):
            bvt33_load_codebook_smem_v4_n(
                s_pair, lut_ptr, Int32(0), tid, 128, self.lut_entries
            )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        sfa_row_lane = g_id + ((lane & Int32(1)) << Int32(3))
        l2_policy = create_l2_evict_first_policy()

        n_n128 = Int32(self.hidden // 128)
        meta_i64 = Int64(d_meta_ptr.toint())
        total_tasks = b3_ld_nc_i32(meta_i64) * n_n128
        ia_i64 = Int64(d_inter_a_ptr.toint())
        isf_i64 = Int64(d_inter_sf_ptr.toint())
        cute.arch.sync_threads()

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                b3_st_shared_i32(
                    s_task, b3_atomic_add_global_i32(meta_i64 + Int64(8), Int32(1))
                )
            cute.arch.sync_threads()
            task = b3_ld_shared_i32(s_task)
            if task >= total_tasks:
                keep_going = Int32(0)
            else:
                t_idx = task // n_n128
                n128_i = task - t_idx * n_n128
                eid = b3_ld_nc_i32(
                    Int64(d_tile_eid_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_off = b3_ld_nc_i32(
                    Int64(d_tile_off_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_cnt = b3_ld_nc_i32(
                    Int64(d_tile_cnt_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                rate = Int32(b3_ld_nc_u8(Int64(w2_rates_ptr.toint()) + Int64(eid)))
                e_off = b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(eid) * Int64(8))
                if tid < Int32(16):
                    rt = (
                        b3_ld_nc_i32(
                            Int64(d_sorted_route_ptr.toint())
                            + Int64(t_off + tid) * Int64(4)
                        )
                        if tid < t_cnt
                        else Int32(-1)
                    )
                    b3_st_shared_i32(s_route + Uint32(tid << Int32(2)), rt)
                if cutlass.const_expr(self.per_rate_lut):
                    if rate != loaded_rate:
                        bvt33_load_codebook_smem_v4_n(
                            s_pair, lut_ptr, rate, tid, 128, self.lut_entries
                        )
                        loaded_rate = rate
                cute.arch.sync_threads()

                d_acc = cute.make_rmem_tensor((16,), Float32)
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = Float32(0.0)
                _m16_stage_a_inter(
                    s_a,
                    s_sfa,
                    ia_i64,
                    isf_i64,
                    t_off,
                    t_cnt,
                    tid,
                    Int32(0),
                    Int32(0),
                    self.inter,
                )
                w_n16_0 = n128_i * Int32(8) + warp * Int32(2)
                w2_base_e = Int64(w2_codes_ptr.toint()) + e_off

                if rate == Int32(0):
                    _p8k_m16_w2_kloop(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_pair,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.inter,
                        0,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(1):
                    _p8k_m16_w2_kloop(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_pair,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.inter,
                        1,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(3):
                    _p8k_m16_w2_kloop(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_pair,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.inter,
                        3,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(5):
                    _p8k_m16_w2_kloop(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_pair,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.inter,
                        5,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                elif rate == Int32(6):
                    _p8k_m16_w2_kloop(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_pair,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.inter,
                        6,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                else:
                    _p8k_m16_w2_kloop(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_pair,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        l2_policy,
                        self.inter,
                        7,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                    )
                cute.arch.sync_threads()

                rs_base = Int64(w2_scales_ptr.toint()) + (
                    Int64(eid) * Int64(self.hidden) + Int64(n128_i << Int32(7))
                ) * Int64(2)
                cb = warp * Int32(32) + t_id * Int32(2)
                if cutlass.const_expr(self.out_is_fp16):
                    r0 = g_id
                    r1 = g_id + Int32(8)
                    for ni in cutlass.range_constexpr(4):
                        c = cb + Int32(ni * 8)
                        s0 = b3_ld_nc_f16_as_f32(rs_base + Int64(c) * Int64(2))
                        s1 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(c + Int32(1)) * Int64(2)
                        )
                        b3_st_shared_u32(
                            s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                            b3_pack_f32x2_to_h2(
                                d_acc[ni * 4 + 0] * s0, d_acc[ni * 4 + 1] * s1
                            ),
                        )
                        b3_st_shared_u32(
                            s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                            b3_pack_f32x2_to_h2(
                                d_acc[ni * 4 + 2] * s0, d_acc[ni * 4 + 3] * s1
                            ),
                        )
                    cute.arch.sync_threads()
                    ro_i64 = Int64(routes_out_ptr.toint())
                    rr = warp
                    while rr < t_cnt:
                        rt = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                        v0, v1 = b3_ld_shared_v2_u32(
                            s_a
                            + Uint32((rr * Int32(128) + (lane << Int32(2))) * Int32(2))
                        )
                        b3_st_global_v2_u32(
                            ro_i64
                            + (
                                Int64(rt) * Int64(self.hidden)
                                + Int64((n128_i << Int32(7)) + (lane << Int32(2)))
                            )
                            * Int64(2),
                            v0,
                            v1,
                        )
                        rr = rr + Int32(4)
                else:
                    ro_i64 = Int64(routes_out_ptr.toint())
                    rt0 = b3_ld_shared_i32(s_route + Uint32(g_id << Int32(2)))
                    rt1 = b3_ld_shared_i32(
                        s_route + Uint32((g_id + Int32(8)) << Int32(2))
                    )
                    col0 = (n128_i << Int32(7)) + cb
                    for ni in cutlass.range_constexpr(4):
                        c = cb + Int32(ni * 8)
                        s0 = b3_ld_nc_f16_as_f32(rs_base + Int64(c) * Int64(2))
                        s1 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(c + Int32(1)) * Int64(2)
                        )
                        if rt0 >= Int32(0):
                            b3_st_global_v2_f32(
                                ro_i64
                                + (
                                    Int64(rt0) * Int64(self.hidden)
                                    + Int64(col0 + Int32(ni * 8))
                                )
                                * Int64(4),
                                d_acc[ni * 4 + 0] * s0,
                                d_acc[ni * 4 + 1] * s1,
                            )
                        if rt1 >= Int32(0):
                            b3_st_global_v2_f32(
                                ro_i64
                                + (
                                    Int64(rt1) * Int64(self.hidden)
                                    + Int64(col0 + Int32(ni * 8))
                                )
                                * Int64(4),
                                d_acc[ni * 4 + 2] * s0,
                                d_acc[ni * 4 + 3] * s1,
                            )
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
