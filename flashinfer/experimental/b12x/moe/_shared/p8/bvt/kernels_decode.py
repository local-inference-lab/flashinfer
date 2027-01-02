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
    b3_had64_warp4,
    b3_had128_or_64_warp4,
    b3_k32_perm_warp4,
    b3_ld_nc_f16_as_f32,
    b3_ld_nc_f32,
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
    b3_pack_f32x2_to_h2_sat,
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
    b3_warp_sched_fence,
)
from b12x.moe._shared.p8.bvt.ops import (
    HYB4X32_RATE_SB32_BYTES,
    N32K64_DEFAULT_SBITS_PACKED,
    N32K64_RATE_KSTEP,
    N32K64_RATE_SB_BYTES,
    P8K_RATE_KSTEP,
    P8K_RATE_SB_BYTES,
    _hyb4x32_sb32_bytes_dyn,
    _p8k_sb_bytes_dyn,
    b3_act_gate,
    b3_act_gated,
    b3_act_ungated,
    b3_act_up,
    b33_e4m3x8_to_h2x4_unscaled,
    b33_fma_f32,
    b33_ld_nc_v4_u32,
    b33_st_shared_v4_u32,
    b33_mma_4x_e4m3_sfb127,
    b33_mma_4x_e4m3_sfb_const,
    b33_ue8m0_to_f32,
    dual2_plane_params,
    is_dual2_rate,
    bvt_dot_h2x4_pair8k,
    bvt_extract_ks_half_pair8k_const,
    bvt_extract_ks_pair8k_const,
    bvt_load_codebook_smem_v4_n,
    bvt_load_raw_const,
    bvt_load_raw_half_const,
    bvt_dot_4x32_h2x4_ni,
    bvt_load_slice_4x32_const,
    bvt_dot_n32k64_h2x4_ni,
    bvt_halo_n32k64_const,
    bvt_ldg_n32k64_raw,
    bvt_load_n32k64_const,
    bvt_unpack_4x32_qmma_ni,
    bvt_unpack_n32k64_qmma_ni,
    bvt_unpack_qmma_pair8k,
    create_l2_evict_first_policy,
)


def _align4_u32(n_u32: int) -> int:
    """Round a uint32 count up to a 16-byte (4 x uint32) boundary for v4.b32 SMEM stores."""
    return (int(n_u32) + 3) & ~3


def dec_w1_n8_smem_u32(hidden: int, lut_entries: int) -> int:
    return (
        (int(hidden) // 4)
        + _align4_u32((int(hidden) // 32 + 3) // 4)
        + (int(lut_entries) // 2)
    )


def dec_w1_n16_smem_u32(hidden: int, lut_entries: int, pre_expand_x: bool) -> int:
    if pre_expand_x:
        return (int(hidden) // 2) + 128 + (int(lut_entries) // 2)
    return (
        (int(hidden) // 4)
        + _align4_u32((int(hidden) // 32 + 3) // 4)
        + 128
        + (int(lut_entries) // 2)
    )


def dec_w2_smem_u32(inter: int, lut_entries: int) -> int:
    return (int(inter) // 2) + 128 + (int(lut_entries) // 2)


M16_W1_4W_BASE_SMEM_U32 = 1584 + 20
M16_W1_8W_BASE_SMEM_U32 = 2048 + 20
M16_W2_BASE_SMEM_U32 = 1584 + 20


def _resolve_allow_dual2(
    tile_layout: str,
    sign_xor_mode: str,
    lut_entries: int,
    allow_dual2: bool | None,
    allow_dual2_hi: bool | None,
) -> tuple[bool, bool]:
    if allow_dual2 is None:
        d2 = (str(sign_xor_mode) == "hyb_octant_dual2") or (
            str(tile_layout) in ("hyb_4x32", "hyb_n32k64")
            and str(sign_xor_mode) == "pair_msb_swap"
            and int(lut_entries) >= 4096
        )
    else:
        d2 = bool(allow_dual2)
    d2_hi = bool(d2) if allow_dual2_hi is None else bool(allow_dual2_hi)
    if d2_hi:
        d2 = True
    return d2, d2_hi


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
    r_hi, r_lo, lo_off, _, lo_scale = dual2_plane_params(int(rate), "n16k128")
    is_d2 = is_dual2_rate(int(rate))
    s_lut_lo = s_pair + Uint32(lut_entries)
    while k128 < n_k128:
        sbp = base_sb + Int64(k128) * sb_bytes
        raw = bvt_load_raw_half_const(sbp, lane, half, r_hi, l2_policy, use_noalloc)
        for ks in cutlass.range_constexpr(4):
            k32 = (k128 << Int32(2)) + Int32(ks)
            xb = (k32 << Int32(5)) + (t_in_4 << Int32(2))
            ue = b3_ld_shared_u8(s_sf_u8 + Uint32(k32))
            u4_lo = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb))
            u4_hi = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb + Int32(16)))
            x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(u4_lo, u4_hi)
            wp = bvt_extract_ks_half_pair8k_const(raw, ks, r_hi, sign_xor_mode)
            dot = bvt_dot_h2x4_pair8k(
                wp, s_pair, x0, x1, x2, x3, r_hi, lut_entries, sign_xor_mode
            )
            acc = b33_fma_f32(dot, b33_ue8m0_to_f32(ue), acc)
        if cutlass.const_expr(is_d2):
            raw_lo = bvt_load_raw_half_const(
                sbp + Int64(lo_off), lane, half, r_lo, l2_policy, use_noalloc
            )
            for ks in cutlass.range_constexpr(4):
                k32 = (k128 << Int32(2)) + Int32(ks)
                xb = (k32 << Int32(5)) + (t_in_4 << Int32(2))
                ue = b3_ld_shared_u8(s_sf_u8 + Uint32(k32))
                u4_lo = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb))
                u4_hi = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb + Int32(16)))
                x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(u4_lo, u4_hi)
                wp_lo = bvt_extract_ks_half_pair8k_const(
                    raw_lo, ks, r_lo, sign_xor_mode
                )
                dot_lo = bvt_dot_h2x4_pair8k(
                    wp_lo, s_lut_lo, x0, x1, x2, x3, r_lo, lut_entries, sign_xor_mode
                )
                acc = b33_fma_f32(dot_lo, b33_ue8m0_to_f32(ue) * Float32(lo_scale), acc)
        k128 = k128 + k_step
    return acc * Float32(32.0)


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
    allow_dual2: cutlass.Constexpr[bool] = False,
    allow_dual2_hi: cutlass.Constexpr[bool] = False,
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
    elif rate == Int32(7):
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
    else:
        if cutlass.const_expr(allow_dual2):
            if rate == Int32(8):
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
                    8,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            elif rate == Int32(12) or cutlass.const_expr(not allow_dual2_hi):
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
                    12,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            elif rate == Int32(9):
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
                    9,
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
                    10,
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
    r_hi, r_lo, lo_off, _, lo_scale = dual2_plane_params(int(rate), "n16k128")
    is_d2 = is_dual2_rate(int(rate))
    s_lut_lo = s_pair + Uint32(lut_entries)
    while k128 < n_k128:
        sbp = base_sb + Int64(k128) * sb_bytes
        raw = bvt_load_raw_const(sbp, lane, r_hi, l2_policy, use_noalloc)
        for ks in cutlass.range_constexpr(4):
            k32 = (k128 << Int32(2)) + Int32(ks)
            xb = (k32 << Int32(5)) + (t_in_4 << Int32(2))
            sa = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32)))
            u4_lo = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb))
            u4_hi = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb + Int32(16)))
            x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(u4_lo, u4_hi)
            wp0, wp1 = bvt_extract_ks_pair8k_const(raw, ks, r_hi, sign_xor_mode)
            acc0 = b33_fma_f32(
                bvt_dot_h2x4_pair8k(
                    wp0, s_pair, x0, x1, x2, x3, r_hi, lut_entries, sign_xor_mode
                ),
                sa,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt_dot_h2x4_pair8k(
                    wp1, s_pair, x0, x1, x2, x3, r_hi, lut_entries, sign_xor_mode
                ),
                sa,
                acc1,
            )
        if cutlass.const_expr(is_d2):
            raw_lo = bvt_load_raw_const(
                sbp + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc
            )
            for ks in cutlass.range_constexpr(4):
                k32 = (k128 << Int32(2)) + Int32(ks)
                xb = (k32 << Int32(5)) + (t_in_4 << Int32(2))
                sa_lo = b33_ue8m0_to_f32(
                    b3_ld_shared_u8(s_sf_u8 + Uint32(k32))
                ) * Float32(lo_scale)
                u4_lo = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb))
                u4_hi = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb + Int32(16)))
                x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(u4_lo, u4_hi)
                wp0, wp1 = bvt_extract_ks_pair8k_const(raw_lo, ks, r_lo, sign_xor_mode)
                acc0 = b33_fma_f32(
                    bvt_dot_h2x4_pair8k(
                        wp0, s_lut_lo, x0, x1, x2, x3, r_lo, lut_entries, sign_xor_mode
                    ),
                    sa_lo,
                    acc0,
                )
                acc1 = b33_fma_f32(
                    bvt_dot_h2x4_pair8k(
                        wp1, s_lut_lo, x0, x1, x2, x3, r_lo, lut_entries, sign_xor_mode
                    ),
                    sa_lo,
                    acc1,
                )
        k128 = k128 + k_step
    return acc0 * Float32(32.0), acc1 * Float32(32.0)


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
    allow_dual2: cutlass.Constexpr[bool] = False,
    allow_dual2_hi: cutlass.Constexpr[bool] = False,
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
    elif rate == Int32(7):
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
    else:
        if cutlass.const_expr(allow_dual2):
            if rate == Int32(8):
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
                    8,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            elif rate == Int32(12) or cutlass.const_expr(not allow_dual2_hi):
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
                    12,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            elif rate == Int32(9):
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
                    9,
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
                    10,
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
    r_hi, r_lo, lo_off, _, lo_scale = dual2_plane_params(int(rate), "n16k128")
    is_d2 = is_dual2_rate(int(rate))
    s_lut_lo = s_pair + Uint32(lut_entries)
    while k128 < n_k128:
        sbp = base_sb + Int64(k128) * sb_bytes
        raw = bvt_load_raw_const(sbp, lane, r_hi, l2_policy, use_noalloc)
        for ks in cutlass.range_constexpr(4):
            xb0 = (
                (((k128 << Int32(2)) + Int32(ks)) << Int32(4)) + (t_in_4 << Int32(1))
            ) << Int32(2)
            x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0))
            x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0 + Int32(32)))
            wp0, wp1 = bvt_extract_ks_pair8k_const(raw, ks, r_hi, sign_xor_mode)
            acc0 = acc0 + bvt_dot_h2x4_pair8k(
                wp0, s_pair, x0, x1, x2, x3, r_hi, lut_entries, sign_xor_mode
            )
            acc1 = acc1 + bvt_dot_h2x4_pair8k(
                wp1, s_pair, x0, x1, x2, x3, r_hi, lut_entries, sign_xor_mode
            )
        if cutlass.const_expr(is_d2):
            raw_lo = bvt_load_raw_const(
                sbp + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc
            )
            for ks in cutlass.range_constexpr(4):
                xb0 = (
                    (((k128 << Int32(2)) + Int32(ks)) << Int32(4))
                    + (t_in_4 << Int32(1))
                ) << Int32(2)
                x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0))
                x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0 + Int32(32)))
                wp0, wp1 = bvt_extract_ks_pair8k_const(raw_lo, ks, r_lo, sign_xor_mode)
                acc0 = b33_fma_f32(
                    bvt_dot_h2x4_pair8k(
                        wp0, s_lut_lo, x0, x1, x2, x3, r_lo, lut_entries, sign_xor_mode
                    ),
                    Float32(lo_scale),
                    acc0,
                )
                acc1 = b33_fma_f32(
                    bvt_dot_h2x4_pair8k(
                        wp1, s_lut_lo, x0, x1, x2, x3, r_lo, lut_entries, sign_xor_mode
                    ),
                    Float32(lo_scale),
                    acc1,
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
    allow_dual2: cutlass.Constexpr[bool] = False,
    allow_dual2_hi: cutlass.Constexpr[bool] = False,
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
    elif rate == Int32(7):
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
    else:
        if cutlass.const_expr(allow_dual2):
            if rate == Int32(8):
                acc0, acc1 = _p8k_dec_full_loop(
                    base_sb,
                    s_x_h2,
                    s_pair,
                    k_start,
                    k_step,
                    n_k128,
                    lane,
                    l2_policy,
                    8,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            elif rate == Int32(12) or cutlass.const_expr(not allow_dual2_hi):
                acc0, acc1 = _p8k_dec_full_loop(
                    base_sb,
                    s_x_h2,
                    s_pair,
                    k_start,
                    k_step,
                    n_k128,
                    lane,
                    l2_policy,
                    12,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            elif rate == Int32(9):
                acc0, acc1 = _p8k_dec_full_loop(
                    base_sb,
                    s_x_h2,
                    s_pair,
                    k_start,
                    k_step,
                    n_k128,
                    lane,
                    l2_policy,
                    9,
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
                    10,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
    return acc0, acc1


@cute.jit
def _hyb4x32_dec_n32_compact_loop(
    base_n32: Int64,
    s_x_e4m3: Uint32,
    s_sf_u8: Uint32,
    s_pair: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k32: Int32,
    lane: Int32,
    l2_policy: Uint64,
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    """Zero-shuffle (4x32) N=32 compact MXFP8 decode loop: 1 Slice4x32 load + 4x activation reuse!"""
    r_in_8 = lane >> Int32(2)
    t4 = lane & Int32(3)
    sb32 = Int64(HYB4X32_RATE_SB32_BYTES[int(rate)])
    r_hi, r_lo, lo_off, _, lo_scale = dual2_plane_params(int(rate), "hyb_4x32")
    is_d2 = is_dual2_rate(int(rate))
    ring_hi_off = Int64(r_in_8) * Int64(8 * P8K_RATE_KSTEP[r_hi])
    ring_lo_off = Int64(lo_off) + Int64(r_in_8) * Int64(8 * P8K_RATE_KSTEP[r_lo])
    s_lut_lo = s_pair + Uint32(lut_entries)
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    acc2 = Float32(0.0)
    acc3 = Float32(0.0)
    k32 = k_start
    if cutlass.const_expr(not is_d2):
        k_step2 = k_step + k_step
        while k32 + k_step < n_k32:
            k32_b = k32 + k_step
            tp0 = base_n32 + Int64(k32) * sb32 + ring_hi_off
            tp1 = base_n32 + Int64(k32_b) * sb32 + ring_hi_off
            sl0 = bvt_load_slice_4x32_const(tp0, t4, r_hi, l2_policy, use_noalloc)
            sl1 = bvt_load_slice_4x32_const(tp1, t4, r_hi, l2_policy, use_noalloc)
            xb0 = (k32 << Int32(5)) + (t4 << Int32(2))
            sa0 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32)))
            x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xb0)),
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xb0 + Int32(16))),
            )
            acc0 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl0, s_pair, x0, x1, x2, x3, 0, r_hi, lut_entries, sign_xor_mode
                ),
                sa0,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl0, s_pair, x0, x1, x2, x3, 1, r_hi, lut_entries, sign_xor_mode
                ),
                sa0,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl0, s_pair, x0, x1, x2, x3, 2, r_hi, lut_entries, sign_xor_mode
                ),
                sa0,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl0, s_pair, x0, x1, x2, x3, 3, r_hi, lut_entries, sign_xor_mode
                ),
                sa0,
                acc3,
            )
            xb1 = (k32_b << Int32(5)) + (t4 << Int32(2))
            sa1 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_b)))
            y0, y1, y2, y3 = b33_e4m3x8_to_h2x4_unscaled(
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xb1)),
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xb1 + Int32(16))),
            )
            acc0 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl1, s_pair, y0, y1, y2, y3, 0, r_hi, lut_entries, sign_xor_mode
                ),
                sa1,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl1, s_pair, y0, y1, y2, y3, 1, r_hi, lut_entries, sign_xor_mode
                ),
                sa1,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl1, s_pair, y0, y1, y2, y3, 2, r_hi, lut_entries, sign_xor_mode
                ),
                sa1,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl1, s_pair, y0, y1, y2, y3, 3, r_hi, lut_entries, sign_xor_mode
                ),
                sa1,
                acc3,
            )
            k32 = k32 + k_step2
    while k32 < n_k32:
        tile_p = base_n32 + Int64(k32) * sb32
        xb = (k32 << Int32(5)) + (t4 << Int32(2))
        sa = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32)))
        u4_lo = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb))
        u4_hi = b3_ld_shared_u32(s_x_e4m3 + Uint32(xb + Int32(16)))
        x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(u4_lo, u4_hi)
        sl = bvt_load_slice_4x32_const(
            tile_p + ring_hi_off, t4, r_hi, l2_policy, use_noalloc
        )
        acc0 = b33_fma_f32(
            bvt_dot_4x32_h2x4_ni(
                sl, s_pair, x0, x1, x2, x3, 0, r_hi, lut_entries, sign_xor_mode
            ),
            sa,
            acc0,
        )
        acc1 = b33_fma_f32(
            bvt_dot_4x32_h2x4_ni(
                sl, s_pair, x0, x1, x2, x3, 1, r_hi, lut_entries, sign_xor_mode
            ),
            sa,
            acc1,
        )
        acc2 = b33_fma_f32(
            bvt_dot_4x32_h2x4_ni(
                sl, s_pair, x0, x1, x2, x3, 2, r_hi, lut_entries, sign_xor_mode
            ),
            sa,
            acc2,
        )
        acc3 = b33_fma_f32(
            bvt_dot_4x32_h2x4_ni(
                sl, s_pair, x0, x1, x2, x3, 3, r_hi, lut_entries, sign_xor_mode
            ),
            sa,
            acc3,
        )
        if cutlass.const_expr(is_d2):
            sa_lo = sa * Float32(lo_scale)
            sl_lo = bvt_load_slice_4x32_const(
                tile_p + ring_lo_off, t4, r_lo, l2_policy, use_noalloc
            )
            acc0 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl_lo, s_lut_lo, x0, x1, x2, x3, 0, r_lo, lut_entries, sign_xor_mode
                ),
                sa_lo,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl_lo, s_lut_lo, x0, x1, x2, x3, 1, r_lo, lut_entries, sign_xor_mode
                ),
                sa_lo,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl_lo, s_lut_lo, x0, x1, x2, x3, 2, r_lo, lut_entries, sign_xor_mode
                ),
                sa_lo,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl_lo, s_lut_lo, x0, x1, x2, x3, 3, r_lo, lut_entries, sign_xor_mode
                ),
                sa_lo,
                acc3,
            )
        k32 = k32 + k_step
    return (
        acc0 * Float32(32.0),
        acc1 * Float32(32.0),
        acc2 * Float32(32.0),
        acc3 * Float32(32.0),
    )


@cute.jit
def _hyb4x32_dec_n32_preexp_loop(
    base_n32: Int64,
    s_x_h2: Uint32,
    s_pair: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k32: Int32,
    lane: Int32,
    l2_policy: Uint64,
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    """Zero-shuffle (4x32) N=32 pre-expanded FP16 SMEM decode loop (4x activation reuse)."""
    r_in_8 = lane >> Int32(2)
    t4 = lane & Int32(3)
    sb32 = Int64(HYB4X32_RATE_SB32_BYTES[int(rate)])
    r_hi, r_lo, lo_off, _, lo_scale = dual2_plane_params(int(rate), "hyb_4x32")
    is_d2 = is_dual2_rate(int(rate))
    ring_hi_off = Int64(r_in_8) * Int64(8 * P8K_RATE_KSTEP[r_hi])
    ring_lo_off = Int64(lo_off) + Int64(r_in_8) * Int64(8 * P8K_RATE_KSTEP[r_lo])
    s_lut_lo = s_pair + Uint32(lut_entries)
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    acc2 = Float32(0.0)
    acc3 = Float32(0.0)
    k32 = k_start
    if cutlass.const_expr(not is_d2):
        k_step2 = k_step + k_step
        while k32 + k_step < n_k32:
            k32_b = k32 + k_step
            tp0 = base_n32 + Int64(k32) * sb32 + ring_hi_off
            tp1 = base_n32 + Int64(k32_b) * sb32 + ring_hi_off
            sl0 = bvt_load_slice_4x32_const(tp0, t4, r_hi, l2_policy, use_noalloc)
            sl1 = bvt_load_slice_4x32_const(tp1, t4, r_hi, l2_policy, use_noalloc)
            xb0 = ((k32 << Int32(5)) + (t4 << Int32(2))) << Int32(1)
            x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0))
            x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0 + Int32(32)))
            acc0 = acc0 + bvt_dot_4x32_h2x4_ni(
                sl0, s_pair, x0, x1, x2, x3, 0, r_hi, lut_entries, sign_xor_mode
            )
            acc1 = acc1 + bvt_dot_4x32_h2x4_ni(
                sl0, s_pair, x0, x1, x2, x3, 1, r_hi, lut_entries, sign_xor_mode
            )
            acc2 = acc2 + bvt_dot_4x32_h2x4_ni(
                sl0, s_pair, x0, x1, x2, x3, 2, r_hi, lut_entries, sign_xor_mode
            )
            acc3 = acc3 + bvt_dot_4x32_h2x4_ni(
                sl0, s_pair, x0, x1, x2, x3, 3, r_hi, lut_entries, sign_xor_mode
            )
            xb1 = ((k32_b << Int32(5)) + (t4 << Int32(2))) << Int32(1)
            y0, y1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb1))
            y2, y3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb1 + Int32(32)))
            acc0 = acc0 + bvt_dot_4x32_h2x4_ni(
                sl1, s_pair, y0, y1, y2, y3, 0, r_hi, lut_entries, sign_xor_mode
            )
            acc1 = acc1 + bvt_dot_4x32_h2x4_ni(
                sl1, s_pair, y0, y1, y2, y3, 1, r_hi, lut_entries, sign_xor_mode
            )
            acc2 = acc2 + bvt_dot_4x32_h2x4_ni(
                sl1, s_pair, y0, y1, y2, y3, 2, r_hi, lut_entries, sign_xor_mode
            )
            acc3 = acc3 + bvt_dot_4x32_h2x4_ni(
                sl1, s_pair, y0, y1, y2, y3, 3, r_hi, lut_entries, sign_xor_mode
            )
            k32 = k32 + k_step2
    while k32 < n_k32:
        tile_p = base_n32 + Int64(k32) * sb32
        xb = ((k32 << Int32(5)) + (t4 << Int32(2))) << Int32(1)
        x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb))
        x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb + Int32(32)))
        sl = bvt_load_slice_4x32_const(
            tile_p + ring_hi_off, t4, r_hi, l2_policy, use_noalloc
        )
        acc0 = acc0 + bvt_dot_4x32_h2x4_ni(
            sl, s_pair, x0, x1, x2, x3, 0, r_hi, lut_entries, sign_xor_mode
        )
        acc1 = acc1 + bvt_dot_4x32_h2x4_ni(
            sl, s_pair, x0, x1, x2, x3, 1, r_hi, lut_entries, sign_xor_mode
        )
        acc2 = acc2 + bvt_dot_4x32_h2x4_ni(
            sl, s_pair, x0, x1, x2, x3, 2, r_hi, lut_entries, sign_xor_mode
        )
        acc3 = acc3 + bvt_dot_4x32_h2x4_ni(
            sl, s_pair, x0, x1, x2, x3, 3, r_hi, lut_entries, sign_xor_mode
        )
        if cutlass.const_expr(is_d2):
            sl_lo = bvt_load_slice_4x32_const(
                tile_p + ring_lo_off, t4, r_lo, l2_policy, use_noalloc
            )
            acc0 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl_lo, s_lut_lo, x0, x1, x2, x3, 0, r_lo, lut_entries, sign_xor_mode
                ),
                Float32(lo_scale),
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl_lo, s_lut_lo, x0, x1, x2, x3, 1, r_lo, lut_entries, sign_xor_mode
                ),
                Float32(lo_scale),
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl_lo, s_lut_lo, x0, x1, x2, x3, 2, r_lo, lut_entries, sign_xor_mode
                ),
                Float32(lo_scale),
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt_dot_4x32_h2x4_ni(
                    sl_lo, s_lut_lo, x0, x1, x2, x3, 3, r_lo, lut_entries, sign_xor_mode
                ),
                Float32(lo_scale),
                acc3,
            )
        k32 = k32 + k_step
    return acc0, acc1, acc2, acc3


@cute.jit
def _hyb4x32_dec_n32_dispatch(
    base_n32: Int64,
    s_x: Uint32,
    s_sf_u8: Uint32,
    s_pair: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k32: Int32,
    lane: Int32,
    rate: Int32,
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    pre_expand_x: cutlass.Constexpr[bool],
    allow_dual2: cutlass.Constexpr[bool] = False,
    allow_dual2_hi: cutlass.Constexpr[bool] = False,
):
    a0 = Float32(0.0)
    a1 = Float32(0.0)
    a2 = Float32(0.0)
    a3 = Float32(0.0)
    if cutlass.const_expr(pre_expand_x):
        if rate == Int32(0):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                0,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif rate == Int32(1):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                1,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif rate == Int32(3):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                3,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif rate == Int32(5):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                5,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif rate == Int32(6):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                6,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif rate == Int32(7):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                7,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif cutlass.const_expr(allow_dual2):
            if rate == Int32(8):
                a0, a1, a2, a3 = _hyb4x32_dec_n32_preexp_loop(
                    base_n32,
                    s_x,
                    s_pair,
                    k_start,
                    k_step,
                    n_k32,
                    lane,
                    l2_policy,
                    8,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            elif rate == Int32(12) or cutlass.const_expr(not allow_dual2_hi):
                a0, a1, a2, a3 = _hyb4x32_dec_n32_preexp_loop(
                    base_n32,
                    s_x,
                    s_pair,
                    k_start,
                    k_step,
                    n_k32,
                    lane,
                    l2_policy,
                    12,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            elif rate == Int32(9):
                a0, a1, a2, a3 = _hyb4x32_dec_n32_preexp_loop(
                    base_n32,
                    s_x,
                    s_pair,
                    k_start,
                    k_step,
                    n_k32,
                    lane,
                    l2_policy,
                    9,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            else:
                a0, a1, a2, a3 = _hyb4x32_dec_n32_preexp_loop(
                    base_n32,
                    s_x,
                    s_pair,
                    k_start,
                    k_step,
                    n_k32,
                    lane,
                    l2_policy,
                    10,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
    else:
        if rate == Int32(0):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                0,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif rate == Int32(1):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                1,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif rate == Int32(3):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                3,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif rate == Int32(5):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                5,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif rate == Int32(6):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                6,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif rate == Int32(7):
            a0, a1, a2, a3 = _hyb4x32_dec_n32_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k_start,
                k_step,
                n_k32,
                lane,
                l2_policy,
                7,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
            )
        elif cutlass.const_expr(allow_dual2):
            if rate == Int32(8):
                a0, a1, a2, a3 = _hyb4x32_dec_n32_compact_loop(
                    base_n32,
                    s_x,
                    s_sf_u8,
                    s_pair,
                    k_start,
                    k_step,
                    n_k32,
                    lane,
                    l2_policy,
                    8,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            elif rate == Int32(12) or cutlass.const_expr(not allow_dual2_hi):
                a0, a1, a2, a3 = _hyb4x32_dec_n32_compact_loop(
                    base_n32,
                    s_x,
                    s_sf_u8,
                    s_pair,
                    k_start,
                    k_step,
                    n_k32,
                    lane,
                    l2_policy,
                    12,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            elif rate == Int32(9):
                a0, a1, a2, a3 = _hyb4x32_dec_n32_compact_loop(
                    base_n32,
                    s_x,
                    s_sf_u8,
                    s_pair,
                    k_start,
                    k_step,
                    n_k32,
                    lane,
                    l2_policy,
                    9,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
            else:
                a0, a1, a2, a3 = _hyb4x32_dec_n32_compact_loop(
                    base_n32,
                    s_x,
                    s_sf_u8,
                    s_pair,
                    k_start,
                    k_step,
                    n_k32,
                    lane,
                    l2_policy,
                    10,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                )
    return a0, a1, a2, a3


@cute.jit
def _n32k64_dec_compact_loop(
    base_n32: Int64,
    s_x_e4m3: Uint32,
    s_sf_u8: Uint32,
    s_pair: Uint32,
    k64_start: Int32,
    k64_step: Int32,
    n_k64: Int32,
    n_k32: Int32,
    lane: Int32,
    l2_policy: Uint64,
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "hash_msb_d2",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    evict_first: cutlass.Constexpr[bool] = False,
):
    """Warp-striped (N32, K64) compact MXFP8 decode loop: coalesced LDG.E.128 + pipelined halo."""
    t4 = lane & Int32(3)
    sb_bytes = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    r_hi, r_lo, lo_off, _, lo_scale = dual2_plane_params(int(rate), "hyb_n32k64")
    is_d2 = is_dual2_rate(int(rate))
    k_step_hi = N32K64_RATE_KSTEP[r_hi]
    bb_hi = 16 if (k_step_hi & 1) != 0 else 0
    k_step_lo = N32K64_RATE_KSTEP[r_lo]
    bb_lo = 16 if (k_step_lo & 1) != 0 else 0
    s_lut_lo = s_pair + Uint32(lut_entries)
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    acc2 = Float32(0.0)
    acc3 = Float32(0.0)
    k64 = k64_start
    # 2-stage raw-LDG software pipelining: issue BOTH k64 & k64_n LDG.E.128 BEFORE shfl.idx halo stall!
    if cutlass.const_expr(not is_d2):
        k64_step2 = k64_step + k64_step
        while k64 + k64_step < n_k64:
            k64_n = k64 + k64_step
            raw0 = bvt_ldg_n32k64_raw(
                base_n32 + Int64(k64) * sb_bytes,
                lane,
                r_hi,
                l2_policy,
                use_noalloc,
                evict_first,
            )
            raw1 = bvt_ldg_n32k64_raw(
                base_n32 + Int64(k64_n) * sb_bytes,
                lane,
                r_hi,
                l2_policy,
                use_noalloc,
                evict_first,
            )
            sl0_a, sl0_b = bvt_halo_n32k64_const(raw0, lane, r_hi)
            # --- Stage 0: k64 ---
            k32_a0 = k64 << Int32(1)
            xba0 = (k32_a0 << Int32(5)) + (t4 << Int32(2))
            saa0 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_a0)))
            x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xba0)),
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xba0 + Int32(16))),
            )
            acc0 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl0_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa0,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl0_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa0,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl0_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa0,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl0_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa0,
                acc3,
            )
            k32_b0 = k32_a0 + Int32(1)
            xbb0 = (k32_b0 << Int32(5)) + (t4 << Int32(2))
            sab0 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_b0)))
            x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb0)),
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb0 + Int32(16))),
            )
            acc0 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl0_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab0,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl0_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab0,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl0_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab0,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl0_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab0,
                acc3,
            )
            # --- Stage 1: k64_n (raw1 already returned during Stage 0!) ---
            sl1_a, sl1_b = bvt_halo_n32k64_const(raw1, lane, r_hi)
            k32_a1 = k64_n << Int32(1)
            xba1 = (k32_a1 << Int32(5)) + (t4 << Int32(2))
            saa1 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_a1)))
            x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xba1)),
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xba1 + Int32(16))),
            )
            acc0 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl1_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa1,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl1_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa1,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl1_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa1,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl1_a,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa1,
                acc3,
            )
            k32_b1 = k32_a1 + Int32(1)
            if k32_b1 < n_k32:
                xbb1 = (k32_b1 << Int32(5)) + (t4 << Int32(2))
                sab1 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_b1)))
                x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
                    b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb1)),
                    b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb1 + Int32(16))),
                )
                acc0 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl1_b,
                        s_pair,
                        x0,
                        x1,
                        x2,
                        x3,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab1,
                    acc0,
                )
                acc1 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl1_b,
                        s_pair,
                        x0,
                        x1,
                        x2,
                        x3,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab1,
                    acc1,
                )
                acc2 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl1_b,
                        s_pair,
                        x0,
                        x1,
                        x2,
                        x3,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab1,
                    acc2,
                )
                acc3 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl1_b,
                        s_pair,
                        x0,
                        x1,
                        x2,
                        x3,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab1,
                    acc3,
                )
            k64 = k64 + k64_step2
    while k64 < n_k64:
        sb_p = base_n32 + Int64(k64) * sb_bytes
        sl_a, sl_b = bvt_load_n32k64_const(
            sb_p, lane, r_hi, l2_policy, use_noalloc, evict_first
        )
        k32_a = k64 << Int32(1)
        xba = (k32_a << Int32(5)) + (t4 << Int32(2))
        saa = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_a)))
        x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xba)),
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xba + Int32(16))),
        )
        acc0 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            saa,
            acc0,
        )
        acc1 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            saa,
            acc1,
        )
        acc2 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            saa,
            acc2,
        )
        acc3 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            ),
            saa,
            acc3,
        )
        k32_b = k32_a + Int32(1)
        if k32_b < n_k32:
            xbb = (k32_b << Int32(5)) + (t4 << Int32(2))
            sab = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_b)))
            y0, y1, y2, y3 = b33_e4m3x8_to_h2x4_unscaled(
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb)),
                b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb + Int32(16))),
            )
            acc0 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_b,
                    s_pair,
                    y0,
                    y1,
                    y2,
                    y3,
                    0,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_b,
                    s_pair,
                    y0,
                    y1,
                    y2,
                    y3,
                    1,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_b,
                    s_pair,
                    y0,
                    y1,
                    y2,
                    y3,
                    2,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_b,
                    s_pair,
                    y0,
                    y1,
                    y2,
                    y3,
                    3,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                sab,
                acc3,
            )
        if cutlass.const_expr(is_d2):
            sl_la, sl_lb = bvt_load_n32k64_const(
                sb_p + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc, evict_first
            )
            saa_lo = saa * Float32(lo_scale)
            acc0 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa_lo,
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa_lo,
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa_lo,
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                saa_lo,
                acc3,
            )
            if k32_b < n_k32:
                xbb = (k32_b << Int32(5)) + (t4 << Int32(2))
                sab_lo = b33_ue8m0_to_f32(
                    b3_ld_shared_u8(s_sf_u8 + Uint32(k32_b))
                ) * Float32(lo_scale)
                z0, z1, z2, z3 = b33_e4m3x8_to_h2x4_unscaled(
                    b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb)),
                    b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb + Int32(16))),
                )
                acc0 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        0,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab_lo,
                    acc0,
                )
                acc1 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        1,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab_lo,
                    acc1,
                )
                acc2 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        2,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab_lo,
                    acc2,
                )
                acc3 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        3,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    sab_lo,
                    acc3,
                )
        k64 = k64 + k64_step
    return (
        acc0 * Float32(32.0),
        acc1 * Float32(32.0),
        acc2 * Float32(32.0),
        acc3 * Float32(32.0),
    )


@cute.jit
def _n32k64_dec_preexp_loop(
    base_n32: Int64,
    s_x_h2: Uint32,
    s_pair: Uint32,
    k64_start: Int32,
    k64_step: Int32,
    n_k64: Int32,
    n_k32: Int32,
    lane: Int32,
    l2_policy: Uint64,
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "hash_msb_d2",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    evict_first: cutlass.Constexpr[bool] = False,
):
    """Warp-striped (N32, K64) pre-expanded half2 decode loop (DecW2 / pre_expand_x)."""
    t4 = lane & Int32(3)
    sb_bytes = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    r_hi, r_lo, lo_off, _, lo_scale = dual2_plane_params(int(rate), "hyb_n32k64")
    is_d2 = is_dual2_rate(int(rate))
    k_step_hi = N32K64_RATE_KSTEP[r_hi]
    bb_hi = 16 if (k_step_hi & 1) != 0 else 0
    k_step_lo = N32K64_RATE_KSTEP[r_lo]
    bb_lo = 16 if (k_step_lo & 1) != 0 else 0
    s_lut_lo = s_pair + Uint32(lut_entries)
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    acc2 = Float32(0.0)
    acc3 = Float32(0.0)
    k64 = k64_start
    if cutlass.const_expr(not is_d2):
        k64_step2 = k64_step + k64_step
        while k64 + k64_step < n_k64:
            k64_n = k64 + k64_step
            raw0 = bvt_ldg_n32k64_raw(
                base_n32 + Int64(k64) * sb_bytes,
                lane,
                r_hi,
                l2_policy,
                use_noalloc,
                evict_first,
            )
            raw1 = bvt_ldg_n32k64_raw(
                base_n32 + Int64(k64_n) * sb_bytes,
                lane,
                r_hi,
                l2_policy,
                use_noalloc,
                evict_first,
            )
            sl0_a, sl0_b = bvt_halo_n32k64_const(raw0, lane, r_hi)
            k32_a0 = k64 << Int32(1)
            xha0 = (k32_a0 << Int32(4)) + (t4 << Int32(1))
            x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xha0 << Int32(2)))
            x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32((xha0 + Int32(8)) << Int32(2)))
            acc0 = acc0 + bvt_dot_n32k64_h2x4_ni(
                sl0_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc1 = acc1 + bvt_dot_n32k64_h2x4_ni(
                sl0_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc2 = acc2 + bvt_dot_n32k64_h2x4_ni(
                sl0_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc3 = acc3 + bvt_dot_n32k64_h2x4_ni(
                sl0_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            k32_b0 = k32_a0 + Int32(1)
            xhb0 = (k32_b0 << Int32(4)) + (t4 << Int32(1))
            x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xhb0 << Int32(2)))
            x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32((xhb0 + Int32(8)) << Int32(2)))
            acc0 = acc0 + bvt_dot_n32k64_h2x4_ni(
                sl0_b,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc1 = acc1 + bvt_dot_n32k64_h2x4_ni(
                sl0_b,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc2 = acc2 + bvt_dot_n32k64_h2x4_ni(
                sl0_b,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc3 = acc3 + bvt_dot_n32k64_h2x4_ni(
                sl0_b,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            sl1_a, sl1_b = bvt_halo_n32k64_const(raw1, lane, r_hi)
            k32_a1 = k64_n << Int32(1)
            xha1 = (k32_a1 << Int32(4)) + (t4 << Int32(1))
            x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xha1 << Int32(2)))
            x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32((xha1 + Int32(8)) << Int32(2)))
            acc0 = acc0 + bvt_dot_n32k64_h2x4_ni(
                sl1_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc1 = acc1 + bvt_dot_n32k64_h2x4_ni(
                sl1_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc2 = acc2 + bvt_dot_n32k64_h2x4_ni(
                sl1_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc3 = acc3 + bvt_dot_n32k64_h2x4_ni(
                sl1_a,
                s_pair,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            k32_b1 = k32_a1 + Int32(1)
            if k32_b1 < n_k32:
                xhb1 = (k32_b1 << Int32(4)) + (t4 << Int32(1))
                x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xhb1 << Int32(2)))
                x2, x3 = b3_ld_shared_v2_u32(
                    s_x_h2 + Uint32((xhb1 + Int32(8)) << Int32(2))
                )
                acc0 = acc0 + bvt_dot_n32k64_h2x4_ni(
                    sl1_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
                acc1 = acc1 + bvt_dot_n32k64_h2x4_ni(
                    sl1_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
                acc2 = acc2 + bvt_dot_n32k64_h2x4_ni(
                    sl1_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
                acc3 = acc3 + bvt_dot_n32k64_h2x4_ni(
                    sl1_b,
                    s_pair,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
            k64 = k64 + k64_step2
    while k64 < n_k64:
        sb_p = base_n32 + Int64(k64) * sb_bytes
        sl_a, sl_b = bvt_load_n32k64_const(
            sb_p, lane, r_hi, l2_policy, use_noalloc, evict_first
        )
        k32_a = k64 << Int32(1)
        xha = (k32_a << Int32(4)) + (t4 << Int32(1))
        x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xha << Int32(2)))
        x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32((xha + Int32(8)) << Int32(2)))
        acc0 = acc0 + bvt_dot_n32k64_h2x4_ni(
            sl_a,
            s_pair,
            x0,
            x1,
            x2,
            x3,
            0,
            r_hi,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed=rate_s_bits_packed,
        )
        acc1 = acc1 + bvt_dot_n32k64_h2x4_ni(
            sl_a,
            s_pair,
            x0,
            x1,
            x2,
            x3,
            1,
            r_hi,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed=rate_s_bits_packed,
        )
        acc2 = acc2 + bvt_dot_n32k64_h2x4_ni(
            sl_a,
            s_pair,
            x0,
            x1,
            x2,
            x3,
            2,
            r_hi,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed=rate_s_bits_packed,
        )
        acc3 = acc3 + bvt_dot_n32k64_h2x4_ni(
            sl_a,
            s_pair,
            x0,
            x1,
            x2,
            x3,
            3,
            r_hi,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed=rate_s_bits_packed,
        )
        k32_b = k32_a + Int32(1)
        if k32_b < n_k32:
            xhb = (k32_b << Int32(4)) + (t4 << Int32(1))
            y0, y1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xhb << Int32(2)))
            y2, y3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32((xhb + Int32(8)) << Int32(2)))
            acc0 = acc0 + bvt_dot_n32k64_h2x4_ni(
                sl_b,
                s_pair,
                y0,
                y1,
                y2,
                y3,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc1 = acc1 + bvt_dot_n32k64_h2x4_ni(
                sl_b,
                s_pair,
                y0,
                y1,
                y2,
                y3,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc2 = acc2 + bvt_dot_n32k64_h2x4_ni(
                sl_b,
                s_pair,
                y0,
                y1,
                y2,
                y3,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
            acc3 = acc3 + bvt_dot_n32k64_h2x4_ni(
                sl_b,
                s_pair,
                y0,
                y1,
                y2,
                y3,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        if cutlass.const_expr(is_d2):
            sl_la, sl_lb = bvt_load_n32k64_const(
                sb_p + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc, evict_first
            )
            acc0 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    0,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                Float32(lo_scale),
                acc0,
            )
            acc1 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    1,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                Float32(lo_scale),
                acc1,
            )
            acc2 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    2,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                Float32(lo_scale),
                acc2,
            )
            acc3 = b33_fma_f32(
                bvt_dot_n32k64_h2x4_ni(
                    sl_la,
                    s_lut_lo,
                    x0,
                    x1,
                    x2,
                    x3,
                    3,
                    r_lo,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                ),
                Float32(lo_scale),
                acc3,
            )
            if k32_b < n_k32:
                xhb = (k32_b << Int32(4)) + (t4 << Int32(1))
                z0, z1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xhb << Int32(2)))
                z2, z3 = b3_ld_shared_v2_u32(
                    s_x_h2 + Uint32((xhb + Int32(8)) << Int32(2))
                )
                acc0 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        0,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    Float32(lo_scale),
                    acc0,
                )
                acc1 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        1,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    Float32(lo_scale),
                    acc1,
                )
                acc2 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        2,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    Float32(lo_scale),
                    acc2,
                )
                acc3 = b33_fma_f32(
                    bvt_dot_n32k64_h2x4_ni(
                        sl_lb,
                        s_lut_lo,
                        z0,
                        z1,
                        z2,
                        z3,
                        3,
                        r_lo,
                        bb_lo,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    ),
                    Float32(lo_scale),
                    acc3,
                )
        k64 = k64 + k64_step
    return acc0, acc1, acc2, acc3


@cute.jit
def _n32k64_dec_dispatch(
    base_n32: Int64,
    s_x: Uint32,
    s_sf_u8: Uint32,
    s_pair: Uint32,
    k64_start: Int32,
    k64_step: Int32,
    n_k64: Int32,
    n_k32: Int32,
    lane: Int32,
    rate: Int32,
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    pre_expand_x: cutlass.Constexpr[bool],
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    allow_dual2: cutlass.Constexpr[bool] = False,
    allow_dual2_hi: cutlass.Constexpr[bool] = False,
):
    a0 = Float32(0.0)
    a1 = Float32(0.0)
    a2 = Float32(0.0)
    a3 = Float32(0.0)
    if cutlass.const_expr(pre_expand_x):
        if rate == Int32(0):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                0,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(1):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                1,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(3):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                3,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(5):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                5,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(6):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                6,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(7):
            a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                base_n32,
                s_x,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                7,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif cutlass.const_expr(allow_dual2):
            if rate == Int32(8):
                a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                    base_n32,
                    s_x,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    8,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
            elif rate == Int32(12) or cutlass.const_expr(not allow_dual2_hi):
                a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                    base_n32,
                    s_x,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    12,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
            elif rate == Int32(9):
                a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                    base_n32,
                    s_x,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    9,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
            else:
                a0, a1, a2, a3 = _n32k64_dec_preexp_loop(
                    base_n32,
                    s_x,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    10,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
    else:
        if rate == Int32(0):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                0,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(1):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                1,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(3):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                3,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(5):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                5,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(6):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                6,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif rate == Int32(7):
            a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                base_n32,
                s_x,
                s_sf_u8,
                s_pair,
                k64_start,
                k64_step,
                n_k64,
                n_k32,
                lane,
                l2_policy,
                7,
                use_noalloc,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed=rate_s_bits_packed,
            )
        elif cutlass.const_expr(allow_dual2):
            if rate == Int32(8):
                a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                    base_n32,
                    s_x,
                    s_sf_u8,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    8,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
            elif rate == Int32(12) or cutlass.const_expr(not allow_dual2_hi):
                a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                    base_n32,
                    s_x,
                    s_sf_u8,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    12,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
            elif rate == Int32(9):
                a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                    base_n32,
                    s_x,
                    s_sf_u8,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    9,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
            else:
                a0, a1, a2, a3 = _n32k64_dec_compact_loop(
                    base_n32,
                    s_x,
                    s_sf_u8,
                    s_pair,
                    k64_start,
                    k64_step,
                    n_k64,
                    n_k32,
                    lane,
                    l2_policy,
                    10,
                    use_noalloc,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed=rate_s_bits_packed,
                )
    return a0, a1, a2, a3


class BvtDecW1N8FusedSiluKernel:
    """Fine-grained N=8 DecW1 (7 CTAs/SM @ 64 regs, 13.5 KiB SMEM -> 1-wave at M=1 R=8!)."""

    max_rregcount = 64

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 8,
        hidden: int = 5120,
        inter: int = 1152,
        gated: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "pair_msb",
        tile_layout: str = "n16k128",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 64,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
        allow_dual2: bool | None = None,
        allow_dual2_hi: bool | None = None,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.gated = bool(gated)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.tile_layout = str(tile_layout)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.allow_dual2, self.allow_dual2_hi = _resolve_allow_dual2(
            self.tile_layout,
            self.sign_xor_mode,
            self.lut_entries,
            allow_dual2,
            allow_dual2_hi,
        )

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
        sf_u32_pad = _align4_u32((self.hidden // 32 + 3) // 4)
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
        l2_policy = (
            Uint64(0)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64")
            else create_l2_evict_first_policy()
        )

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
            bvt_load_codebook_smem_v4_n(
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
            n_sf_u32 = (self.hidden // 32 + 3) // 4
            if tid < Int32(n_sf_u32):
                b3_st_shared_u32(
                    s_sf_u8 + Uint32(tid << Int32(2)),
                    b3_ld_nc_u32(sf_base + Int64(tid) * Int64(4)),
                )
            cute.arch.sync_threads()
            is_up = warp >> Int32(1)
            k_start = (warp & Int32(1)) if cutlass.const_expr(self.gated) else warp
            k_step = Int32(2) if cutlass.const_expr(self.gated) else Int32(4)
            n16_idx = n8_idx >> Int32(1)
            half = n8_idx & Int32(1)
            n16_tot = (
                ((Int32(self.inter // 16) + n16_idx) if is_up != Int32(0) else n16_idx)
                if cutlass.const_expr(self.gated)
                else n16_idx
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
                k_start,
                k_step,
                n_k128,
                lane,
                half,
                rate,
                l2_policy,
                self.use_noalloc,
                self.lut_entries,
                self.sign_xor_mode,
                self.allow_dual2,
                self.allow_dual2_hi,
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
                    (2 * self.inter if cutlass.const_expr(self.gated) else self.inter)
                    * 2
                )
                col = n8_idx * Int32(8) + tid
                rsg = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                if cutlass.const_expr(self.gated):
                    rsu = b3_ld_nc_f16_as_f32(
                        rs_base + Int64(self.inter + col) * Int64(2)
                    )
                    g = (
                        b3_ld_shared_f32(s_x_e4m3 + Uint32(tid << Int32(2)))
                        + b3_ld_shared_f32(
                            s_x_e4m3 + Uint32((Int32(8) + tid) << Int32(2))
                        )
                    ) * rsg
                    u = (
                        b3_ld_shared_f32(
                            s_x_e4m3 + Uint32((Int32(16) + tid) << Int32(2))
                        )
                        + b3_ld_shared_f32(
                            s_x_e4m3 + Uint32((Int32(24) + tid) << Int32(2))
                        )
                    ) * rsu
                    act_v = b3_act_gated(g, u, self.activation, self.clamp_scale)
                else:
                    g = (
                        b3_ld_shared_f32(s_x_e4m3 + Uint32(tid << Int32(2)))
                        + b3_ld_shared_f32(
                            s_x_e4m3 + Uint32((Int32(8) + tid) << Int32(2))
                        )
                        + b3_ld_shared_f32(
                            s_x_e4m3 + Uint32((Int32(16) + tid) << Int32(2))
                        )
                        + b3_ld_shared_f32(
                            s_x_e4m3 + Uint32((Int32(24) + tid) << Int32(2))
                        )
                    ) * rsg
                    act_v = b3_act_ungated(g, self.activation, self.clamp_scale)
                b3_st_global_f16_from_f32(
                    Int64(d_act_raw_ptr.toint())
                    + (Int64(route) * Int64(self.inter) + Int64(col)) * Int64(2),
                    act_v,
                )
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class BvtDecW1N16FusedSiluKernel:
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
        gated: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "pair_msb",
        tile_layout: str = "n16k128",
        pre_expand_x: bool = False,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 64,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
        reuse_x: bool = False,
        allow_dual2: bool | None = None,
        allow_dual2_hi: bool | None = None,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.gated = bool(gated)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.tile_layout = str(tile_layout)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.pre_expand_x = bool(pre_expand_x)
        self.reuse_x = bool(reuse_x)
        if self.reuse_x and (
            self.tile_layout != "hyb_n32k64" or self.pre_expand_x or self.hidden < 512
        ):
            raise ValueError("Partial sums need 512 bytes of packed hyb_n32k64 input")
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.allow_dual2, self.allow_dual2_hi = _resolve_allow_dual2(
            self.tile_layout,
            self.sign_xor_mode,
            self.lut_entries,
            allow_dual2,
            allow_dual2_hi,
        )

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
        grid_x = (
            Int32(
                ((self.inter + 31) // 32)
                if str(self.tile_layout) in ("hyb_4x32", "hyb_n32k64")
                else (self.inter // 16)
            )
            // n_rep
        )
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
            s_pair = s_part + Uint32(128 * 4)
        else:
            x_u32 = self.hidden // 4
            sf_u32_pad = _align4_u32((self.hidden // 32 + 3) // 4)
            smem = cute.arch.alloc_smem(
                Uint32,
                dec_w1_n16_smem_u32(self.hidden, self.lut_entries, False)
                - (128 if self.reuse_x else 0),
                alignment=16,
            )
            s_x = shared_ptr_to_u32(smem)
            s_sf_u8 = s_x + Uint32(x_u32 * 4)
            after_sf = s_sf_u8 + Uint32(sf_u32_pad * 4)
            if cutlass.const_expr(self.reuse_x):
                s_part = s_x
                s_pair = after_sf
            else:
                s_part = after_sf
                s_pair = s_part + Uint32(128 * 4)

        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        bidx_i = Int32(bidx)
        route = Int32(bidy)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)
        l2_policy = (
            Uint64(0)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64")
            else create_l2_evict_first_policy()
        )

        eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
        if eid < Int32(0) or eid >= Int32(self.experts):
            rep = Int32(0)
            while rep < n_rep:
                n16_idx = bidx_i * n_rep + rep
                if tid < Int32(
                    32 if str(self.tile_layout) in ("hyb_4x32", "hyb_n32k64") else 16
                ):
                    b3_st_global_f16_from_f32(
                        Int64(d_act_raw_ptr.toint())
                        + (
                            Int64(route) * Int64(self.inter)
                            + Int64(
                                n16_idx
                                * Int32(
                                    32
                                    if str(self.tile_layout)
                                    in ("hyb_4x32", "hyb_n32k64")
                                    else 16
                                )
                                + tid
                            )
                        )
                        * Int64(2),
                        Float32(0.0),
                    )
                rep = rep + Int32(1)
        else:
            rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
            lut_row = rate if cutlass.const_expr(self.per_rate_lut) else Int32(0)
            bvt_load_codebook_smem_v4_n(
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
                n_sf_u32 = (self.hidden // 32 + 3) // 4
                if tid < Int32(n_sf_u32):
                    b3_st_shared_u32(
                        s_sf_u8 + Uint32(tid << Int32(2)),
                        b3_ld_nc_u32(sf_base + Int64(tid) * Int64(4)),
                    )
            cute.arch.sync_threads()
            is_up = warp >> Int32(1)
            k_start = (warp & Int32(1)) if cutlass.const_expr(self.gated) else warp
            k_step = Int32(2) if cutlass.const_expr(self.gated) else Int32(4)
            e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
            w1_base_e = Int64(w1_codes_ptr.toint()) + e_off
            rs_base = Int64(w1_scales_ptr.toint()) + Int64(eid) * Int64(
                (2 * self.inter if cutlass.const_expr(self.gated) else self.inter) * 2
            )
            act_route_base = Int64(d_act_raw_ptr.toint()) + Int64(route) * Int64(
                self.inter * 2
            )
            if cutlass.const_expr(str(self.tile_layout) == "hyb_4x32"):
                n_k32 = Int32(self.hidden // 32)
                sb32_stride = Int64(n_k32) * _hyb4x32_sb32_bytes_dyn(rate)
                rep = Int32(0)
                while rep < n_rep:
                    n32_idx = bidx_i * n_rep + rep
                    n32_tot = (
                        (
                            (Int32(self.inter // 32) + n32_idx)
                            if is_up != Int32(0)
                            else n32_idx
                        )
                        if cutlass.const_expr(self.gated)
                        else n32_idx
                    )
                    base_n32 = w1_base_e + Int64(n32_tot) * sb32_stride
                    a0, a1, a2, a3 = _hyb4x32_dec_n32_dispatch(
                        base_n32,
                        s_x,
                        s_sf_u8,
                        s_pair,
                        k_start,
                        k_step,
                        n_k32,
                        lane,
                        rate,
                        l2_policy,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                        self.pre_expand_x,
                        self.allow_dual2,
                        self.allow_dual2_hi,
                    )
                    a0 = a0 + b3_shfl_xor_f32(a0, 1)
                    a0 = a0 + b3_shfl_xor_f32(a0, 2)
                    a1 = a1 + b3_shfl_xor_f32(a1, 1)
                    a1 = a1 + b3_shfl_xor_f32(a1, 2)
                    a2 = a2 + b3_shfl_xor_f32(a2, 1)
                    a2 = a2 + b3_shfl_xor_f32(a2, 2)
                    a3 = a3 + b3_shfl_xor_f32(a3, 1)
                    a3 = a3 + b3_shfl_xor_f32(a3, 2)
                    if t_in_4 == Int32(0):
                        b3_st_shared_f32(
                            s_part + Uint32(((warp * Int32(32) + r_in_8) << Int32(2))),
                            a0,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(8)) << Int32(2))
                            ),
                            a1,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(16)) << Int32(2))
                            ),
                            a2,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(24)) << Int32(2))
                            ),
                            a3,
                        )
                    cute.arch.sync_threads()
                    if tid < Int32(32):
                        col = n32_idx * Int32(32) + tid
                        rsg = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                        if cutlass.const_expr(self.gated):
                            rsu = b3_ld_nc_f16_as_f32(
                                rs_base + Int64(self.inter + col) * Int64(2)
                            )
                            g = (
                                b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(32) + tid) << Int32(2))
                                )
                            ) * rsg
                            u = (
                                b3_ld_shared_f32(
                                    s_part + Uint32((Int32(64) + tid) << Int32(2))
                                )
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(96) + tid) << Int32(2))
                                )
                            ) * rsu
                            act_v = b3_act_gated(
                                g, u, self.activation, self.clamp_scale
                            )
                        else:
                            g = (
                                b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(32) + tid) << Int32(2))
                                )
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(64) + tid) << Int32(2))
                                )
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(96) + tid) << Int32(2))
                                )
                            ) * rsg
                            act_v = b3_act_ungated(g, self.activation, self.clamp_scale)
                        b3_st_global_f16_from_f32(
                            act_route_base + Int64(col) * Int64(2), act_v
                        )
                    cute.arch.sync_threads()
                    rep = rep + Int32(1)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64"):
                n_k32 = Int32(self.hidden // 32)
                n_k64 = Int32((self.hidden + 63) // 64)
                n_n32_inter = Int32((self.inter + 31) // 32)
                sb64_stride = Int64(n_k64) * _p8k_sb_bytes_dyn(rate)
                rep = Int32(0)
                while rep < n_rep:
                    n32_idx = bidx_i * n_rep + rep
                    a0 = Float32(0.0)
                    a1 = Float32(0.0)
                    a2 = Float32(0.0)
                    a3 = Float32(0.0)
                    if n32_idx < n_n32_inter:
                        n32_tot = (
                            ((n_n32_inter + n32_idx) if is_up != Int32(0) else n32_idx)
                            if cutlass.const_expr(self.gated)
                            else n32_idx
                        )
                        base_n32 = w1_base_e + Int64(n32_tot) * sb64_stride
                        a0, a1, a2, a3 = _n32k64_dec_dispatch(
                            base_n32,
                            s_x,
                            s_sf_u8,
                            s_pair,
                            k_start,
                            k_step,
                            n_k64,
                            n_k32,
                            lane,
                            rate,
                            l2_policy,
                            self.use_noalloc,
                            self.lut_entries,
                            self.sign_xor_mode,
                            self.pre_expand_x,
                            rate_s_bits_packed=self.rate_s_bits_packed,
                            allow_dual2=self.allow_dual2,
                            allow_dual2_hi=self.allow_dual2_hi,
                        )
                    a0 = a0 + b3_shfl_xor_f32(a0, 1)
                    a0 = a0 + b3_shfl_xor_f32(a0, 2)
                    a1 = a1 + b3_shfl_xor_f32(a1, 1)
                    a1 = a1 + b3_shfl_xor_f32(a1, 2)
                    a2 = a2 + b3_shfl_xor_f32(a2, 1)
                    a2 = a2 + b3_shfl_xor_f32(a2, 2)
                    a3 = a3 + b3_shfl_xor_f32(a3, 1)
                    a3 = a3 + b3_shfl_xor_f32(a3, 2)
                    if cutlass.const_expr(self.reuse_x):
                        # All warps must finish reading X before partials reuse its prefix.
                        x_addr = s_x + Uint32(tid << Int32(2))
                        x_word = b3_ld_shared_u32(x_addr)
                        cute.arch.sync_threads()
                    if t_in_4 == Int32(0):
                        b3_st_shared_f32(
                            s_part + Uint32(((warp * Int32(32) + r_in_8) << Int32(2))),
                            a0,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(8)) << Int32(2))
                            ),
                            a1,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(16)) << Int32(2))
                            ),
                            a2,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(24)) << Int32(2))
                            ),
                            a3,
                        )
                    cute.arch.sync_threads()
                    if tid < Int32(32):
                        col = n32_idx * Int32(32) + tid
                        if col < Int32(self.inter):
                            rsg = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                            if cutlass.const_expr(self.gated):
                                rsu = b3_ld_nc_f16_as_f32(
                                    rs_base + Int64(self.inter + col) * Int64(2)
                                )
                                g = (
                                    b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                                    + b3_ld_shared_f32(
                                        s_part + Uint32((Int32(32) + tid) << Int32(2))
                                    )
                                ) * rsg
                                u = (
                                    b3_ld_shared_f32(
                                        s_part + Uint32((Int32(64) + tid) << Int32(2))
                                    )
                                    + b3_ld_shared_f32(
                                        s_part + Uint32((Int32(96) + tid) << Int32(2))
                                    )
                                ) * rsu
                                act_v = b3_act_gated(
                                    g, u, self.activation, self.clamp_scale
                                )
                            else:
                                g = (
                                    b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                                    + b3_ld_shared_f32(
                                        s_part + Uint32((Int32(32) + tid) << Int32(2))
                                    )
                                    + b3_ld_shared_f32(
                                        s_part + Uint32((Int32(64) + tid) << Int32(2))
                                    )
                                    + b3_ld_shared_f32(
                                        s_part + Uint32((Int32(96) + tid) << Int32(2))
                                    )
                                ) * rsg
                                act_v = b3_act_ungated(
                                    g, self.activation, self.clamp_scale
                                )
                            b3_st_global_f16_from_f32(
                                act_route_base + Int64(col) * Int64(2), act_v
                            )
                    cute.arch.sync_threads()
                    rep = rep + Int32(1)
                    if cutlass.const_expr(self.reuse_x):
                        # Only forced multi-tile launches need the 512 bytes back.
                        if rep < n_rep:
                            b3_st_shared_u32(x_addr, x_word)
                            cute.arch.sync_threads()
            n_k128 = Int32(self.hidden // 128)
            sb_stride = Int64(n_k128) * _p8k_sb_bytes_dyn(rate)
            rep = Int32(0)
            while rep < (
                Int32(0)
                if cutlass.const_expr(
                    str(self.tile_layout) in ("hyb_4x32", "hyb_n32k64")
                )
                else n_rep
            ):
                n16_idx = bidx_i * n_rep + rep
                n16_tot = (
                    (
                        (Int32(self.inter // 16) + n16_idx)
                        if is_up != Int32(0)
                        else n16_idx
                    )
                    if cutlass.const_expr(self.gated)
                    else n16_idx
                )
                base_sb = w1_base_e + Int64(n16_tot) * sb_stride

                if cutlass.const_expr(self.pre_expand_x):
                    acc0, acc1 = _p8k_dec_full_dispatch(
                        base_sb,
                        s_x,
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
                        self.allow_dual2,
                        self.allow_dual2_hi,
                    )
                else:
                    acc0, acc1 = _p8k_dec_full_compact_dispatch(
                        base_sb,
                        s_x,
                        s_sf_u8,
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
                        self.allow_dual2,
                        self.allow_dual2_hi,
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
                    if cutlass.const_expr(self.gated):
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
                            b3_ld_shared_f32(
                                s_part + Uint32((Int32(32) + tid) << Int32(2))
                            )
                            + b3_ld_shared_f32(
                                s_part + Uint32((Int32(48) + tid) << Int32(2))
                            )
                        ) * rsu
                        act_v = b3_act_gated(g, u, self.activation, self.clamp_scale)
                    else:
                        g = (
                            b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                            + b3_ld_shared_f32(
                                s_part + Uint32((Int32(16) + tid) << Int32(2))
                            )
                            + b3_ld_shared_f32(
                                s_part + Uint32((Int32(32) + tid) << Int32(2))
                            )
                            + b3_ld_shared_f32(
                                s_part + Uint32((Int32(48) + tid) << Int32(2))
                            )
                        ) * rsg
                        act_v = b3_act_ungated(g, self.activation, self.clamp_scale)
                    b3_st_global_f16_from_f32(
                        act_route_base + Int64(col) * Int64(2), act_v
                    )
                cute.arch.sync_threads()
                rep = rep + Int32(1)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class BvtDecW1N16SplitKKernel:
    """Split-K grid_z (2x/4x) DecW1N16 for single-expert C=1 FC1 (72 -> 144/288 CTAs, strictly runtime)."""

    max_rregcount = 64

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 8,
        hidden: int = 5120,
        inter: int = 2304,
        gated: bool = True,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "hash_msb_d2",
        tile_layout: str = "hyb_n32k64",
        pre_expand_x: bool = False,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 64,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
        allow_dual2: bool | None = None,
        allow_dual2_hi: bool | None = None,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.gated = bool(gated)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.tile_layout = str(tile_layout)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.pre_expand_x = bool(pre_expand_x)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.allow_dual2, self.allow_dual2_hi = _resolve_allow_dual2(
            self.tile_layout,
            self.sign_xor_mode,
            self.lut_entries,
            allow_dual2,
            allow_dual2_hi,
        )

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_splitk_ptr: cute.Pointer,
        n_routes: Int32,
        n_rep: Int32,
        split_k: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = Int32((self.inter + 31) // 32) // n_rep
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            lut_ptr,
            packed_a_ptr,
            scale_flat_ptr,
            topk_ids_ptr,
            d_splitk_ptr,
            n_rep,
            split_k,
        ).launch(grid=(grid_x, n_routes, split_k), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_splitk_ptr: cute.Pointer,
        n_rep: Int32,
        split_k: Int32,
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
            s_sf_u8 = s_x
            s_part = s_x + Uint32(x_h2_u32 * 4)
            s_pair = s_part + Uint32(128 * 4)
        else:
            x_u32 = self.hidden // 4
            sf_u32_pad = _align4_u32((self.hidden // 32 + 3) // 4)
            smem = cute.arch.alloc_smem(
                Uint32,
                dec_w1_n16_smem_u32(self.hidden, self.lut_entries, False),
                alignment=16,
            )
            s_x = shared_ptr_to_u32(smem)
            s_sf_u8 = s_x + Uint32(x_u32 * 4)
            s_part = s_sf_u8 + Uint32(sf_u32_pad * 4)
            s_pair = s_part + Uint32(128 * 4)

        bidx, bidy, bidz = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        bidx_i = Int32(bidx)
        route = Int32(bidy)
        kz = Int32(bidz)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)
        l2_policy = (
            Uint64(0)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64")
            else create_l2_evict_first_policy()
        )

        eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
        if eid < Int32(0) or eid >= Int32(self.experts):
            planes = Int64(2 if self.gated else 1)
            out_base = Int64(d_splitk_ptr.toint()) + (
                (Int64(route) * Int64(split_k) + Int64(kz)) * planes * Int64(self.inter)
            ) * Int64(4)
            rep = Int32(0)
            while rep < n_rep:
                n32_idx = bidx_i * n_rep + rep
                if tid < Int32(32):
                    col = n32_idx * Int32(32) + tid
                    if col < Int32(self.inter):
                        b3_st_global_f32(out_base + Int64(col) * Int64(4), Float32(0.0))
                        if cutlass.const_expr(self.gated):
                            b3_st_global_f32(
                                out_base + Int64(self.inter + col) * Int64(4),
                                Float32(0.0),
                            )
                rep = rep + Int32(1)
        else:
            rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
            lut_row = rate if cutlass.const_expr(self.per_rate_lut) else Int32(0)
            bvt_load_codebook_smem_v4_n(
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
                        u4 = b3_ld_nc_u32(a_base + Int64(i) * Int64(4))
                        ue = b3_ld_nc_u8(sf_base + Int64(i >> Int32(3)))
                        h0, h1 = b3_e4m3x4_scale_to_h2x2(u4, ue)
                        b3_st_shared_u32(s_x + Uint32(i * Int32(8)), h0)
                        b3_st_shared_u32(s_x + Uint32(i * Int32(8) + Int32(4)), h1)
            else:
                n_v4 = self.hidden // 16
                for it in cutlass.range_constexpr((n_v4 + 127) // 128):
                    i = Int32(it * 128) + tid
                    if i < Int32(n_v4):
                        q0, q1, q2, q3 = b33_ld_nc_v4_u32(a_base + Int64(i) * Int64(16))
                        b33_st_shared_v4_u32(
                            s_x + Uint32(i << Int32(4)), q0, q1, q2, q3
                        )
                n_sf_u32 = (self.hidden // 32 + 3) // 4
                if tid < Int32(n_sf_u32):
                    b3_st_shared_u32(
                        s_sf_u8 + Uint32(tid << Int32(2)),
                        b3_ld_nc_u32(sf_base + Int64(tid) * Int64(4)),
                    )
            cute.arch.sync_threads()

            e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
            w1_base_e = Int64(w1_codes_ptr.toint()) + e_off
            is_up = (warp >> Int32(1)) if cutlass.const_expr(self.gated) else Int32(0)
            k_base_step = Int32(2) if cutlass.const_expr(self.gated) else Int32(4)
            w_k_off = (warp & Int32(1)) if cutlass.const_expr(self.gated) else warp
            k_start_z = kz * k_base_step + w_k_off
            k_step_z = k_base_step * split_k

            n_k32 = Int32(self.hidden // 32)
            n_k64 = Int32((self.hidden + 63) // 64)
            n_n32_inter = Int32((self.inter + 31) // 32)
            sb_stride = (
                Int64(n_k64) * _p8k_sb_bytes_dyn(rate)
                if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64")
                else Int64(n_k32) * _hyb4x32_sb32_bytes_dyn(rate)
            )
            rep = Int32(0)
            while rep < n_rep:
                n32_idx = bidx_i * n_rep + rep
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                a2 = Float32(0.0)
                a3 = Float32(0.0)
                if n32_idx < n_n32_inter:
                    n32_tot = (
                        ((n_n32_inter + n32_idx) if is_up != Int32(0) else n32_idx)
                        if cutlass.const_expr(self.gated)
                        else n32_idx
                    )
                    base_n32 = w1_base_e + Int64(n32_tot) * sb_stride
                    if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64"):
                        a0, a1, a2, a3 = _n32k64_dec_dispatch(
                            base_n32,
                            s_x,
                            s_sf_u8,
                            s_pair,
                            k_start_z,
                            k_step_z,
                            n_k64,
                            n_k32,
                            lane,
                            rate,
                            l2_policy,
                            self.use_noalloc,
                            self.lut_entries,
                            self.sign_xor_mode,
                            self.pre_expand_x,
                            rate_s_bits_packed=self.rate_s_bits_packed,
                            allow_dual2=self.allow_dual2,
                            allow_dual2_hi=self.allow_dual2_hi,
                        )
                    else:
                        a0, a1, a2, a3 = _hyb4x32_dec_n32_dispatch(
                            base_n32,
                            s_x,
                            s_sf_u8,
                            s_pair,
                            k_start_z,
                            k_step_z,
                            n_k32,
                            lane,
                            rate,
                            l2_policy,
                            self.use_noalloc,
                            self.lut_entries,
                            self.sign_xor_mode,
                            self.pre_expand_x,
                            self.allow_dual2,
                            self.allow_dual2_hi,
                        )
                a0 = a0 + b3_shfl_xor_f32(a0, 1)
                a0 = a0 + b3_shfl_xor_f32(a0, 2)
                a1 = a1 + b3_shfl_xor_f32(a1, 1)
                a1 = a1 + b3_shfl_xor_f32(a1, 2)
                a2 = a2 + b3_shfl_xor_f32(a2, 1)
                a2 = a2 + b3_shfl_xor_f32(a2, 2)
                a3 = a3 + b3_shfl_xor_f32(a3, 1)
                a3 = a3 + b3_shfl_xor_f32(a3, 2)
                if t_in_4 == Int32(0):
                    b3_st_shared_f32(
                        s_part + Uint32(((warp * Int32(32) + r_in_8) << Int32(2))), a0
                    )
                    b3_st_shared_f32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(8)) << Int32(2))),
                        a1,
                    )
                    b3_st_shared_f32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(16)) << Int32(2))),
                        a2,
                    )
                    b3_st_shared_f32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(24)) << Int32(2))),
                        a3,
                    )
                cute.arch.sync_threads()
                if tid < Int32(32):
                    col = n32_idx * Int32(32) + tid
                    if col < Int32(self.inter):
                        planes = Int64(2 if self.gated else 1)
                        out_base = Int64(d_splitk_ptr.toint()) + (
                            (Int64(route) * Int64(split_k) + Int64(kz))
                            * planes
                            * Int64(self.inter)
                        ) * Int64(4)
                        if cutlass.const_expr(self.gated):
                            g = b3_ld_shared_f32(
                                s_part + Uint32(tid << Int32(2))
                            ) + b3_ld_shared_f32(
                                s_part + Uint32((Int32(32) + tid) << Int32(2))
                            )
                            u = b3_ld_shared_f32(
                                s_part + Uint32((Int32(64) + tid) << Int32(2))
                            ) + b3_ld_shared_f32(
                                s_part + Uint32((Int32(96) + tid) << Int32(2))
                            )
                            b3_st_global_f32(out_base + Int64(col) * Int64(4), g)
                            b3_st_global_f32(
                                out_base + Int64(self.inter + col) * Int64(4), u
                            )
                        else:
                            g = (
                                b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(32) + tid) << Int32(2))
                                )
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(64) + tid) << Int32(2))
                                )
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(96) + tid) << Int32(2))
                                )
                            )
                            b3_st_global_f32(out_base + Int64(col) * Int64(4), g)
                cute.arch.sync_threads()
                rep = rep + Int32(1)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class BvtDecW1SplitKReduceKernel:
    """Deterministic L2-resident FP32 Split-K reducer + row_scale + fused SwiGLU -> d_act_raw (FP16)."""

    def __init__(
        self,
        *,
        experts: int = 384,
        inter: int = 2304,
        gated: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        use_pdl: bool = True,
    ):
        self.experts = int(experts)
        self.inter = int(inter)
        self.gated = bool(gated)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        d_splitk_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        n_routes: Int32,
        split_k: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = Int32((self.inter + 127) // 128)
        self.kernel(
            d_splitk_ptr,
            w1_scales_ptr,
            topk_ids_ptr,
            d_act_raw_ptr,
            split_k,
        ).launch(grid=(grid_x, n_routes, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        d_splitk_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        split_k: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        col = Int32(bidx) * Int32(128) + Int32(tidx)
        route = Int32(bidy)
        if col < Int32(self.inter):
            eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
            act_addr = Int64(d_act_raw_ptr.toint()) + (
                Int64(route) * Int64(self.inter) + Int64(col)
            ) * Int64(2)
            if eid < Int32(0) or eid >= Int32(self.experts):
                b3_st_global_f16_from_f32(act_addr, Float32(0.0))
            else:
                planes = Int64(2 if self.gated else 1)
                stride_z = planes * Int64(self.inter) * Int64(4)
                r_base = (
                    Int64(d_splitk_ptr.toint())
                    + Int64(route) * Int64(split_k) * stride_z
                )
                rs_base = Int64(w1_scales_ptr.toint()) + Int64(eid) * Int64(
                    (2 if self.gated else 1) * self.inter * 2
                )
                g_sum = Float32(0.0)
                u_sum = Float32(0.0)
                z = Int32(0)
                while z < split_k:
                    zp = r_base + Int64(z) * stride_z
                    g_sum = g_sum + b3_ld_nc_f32(zp + Int64(col) * Int64(4))
                    if cutlass.const_expr(self.gated):
                        u_sum = u_sum + b3_ld_nc_f32(
                            zp + Int64(self.inter + col) * Int64(4)
                        )
                    z = z + Int32(1)
                rsg = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                if cutlass.const_expr(self.gated):
                    rsu = b3_ld_nc_f16_as_f32(
                        rs_base + Int64(self.inter + col) * Int64(2)
                    )
                    act_v = b3_act_gated(
                        g_sum * rsg, u_sum * rsu, self.activation, self.clamp_scale
                    )
                else:
                    act_v = b3_act_ungated(
                        g_sum * rsg, self.activation, self.clamp_scale
                    )
                b3_st_global_f16_from_f32(act_addr, act_v)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class BvtDecW2FusedH128Kernel:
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
        tile_layout: str = "n16k128",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 64,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
        allow_dual2: bool | None = None,
        allow_dual2_hi: bool | None = None,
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
        self.tile_layout = str(tile_layout)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.allow_dual2, self.allow_dual2_hi = _resolve_allow_dual2(
            self.tile_layout,
            self.sign_xor_mode,
            self.lut_entries,
            allow_dual2,
            allow_dual2_hi,
        )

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
        grid_x = Int32((self.hidden + self.n_tile - 1) // self.n_tile) // n_rep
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
        s_pair = s_part + Uint32(128 * 4)

        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        bidx_i = Int32(bidx)
        route = Int32(bidy)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)
        l2_policy = (
            Uint64(0)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64")
            else create_l2_evict_first_policy()
        )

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
            bvt_load_codebook_smem_v4_n(
                s_pair, lut_ptr, lut_row, tid, 128, self.lut_entries
            )
            n_i128 = Int32(self.inter // 128)
            act_base = Int64(d_act_raw_ptr.toint()) + Int64(route) * Int64(
                self.inter * 2
            )
            # Power-of-two per-route normalization so |H128/H64(d_act_raw) * inv_s_act| <= 30.2,
            # avoiding FP16 s_x_h2 saturation/clipping on large SwiGLU activations and
            # avoiding FP16 subnormal underflow on small activations (0.0 ULP power-of-2 scale).
            local_max = Float32(0.0)
            blk = warp
            while blk < n_i128:
                col = (blk << Int32(7)) + (lane << Int32(2))
                r0, r1 = b3_ld_nc_v2_u32(act_base + Int64(col) * Int64(2))
                v0, v1 = b3_unpack_h2_to_f32x2(r0)
                v2, v3 = b3_unpack_h2_to_f32x2(r1)
                m01 = b3_fmax_f32(b3_fabs_f32(v0), b3_fabs_f32(v1))
                m23 = b3_fmax_f32(b3_fabs_f32(v2), b3_fabs_f32(v3))
                local_max = b3_fmax_f32(local_max, b3_fmax_f32(m01, m23))
                blk = blk + Int32(4)
            if cutlass.const_expr((self.inter % 128) == 64):
                if warp == Int32(0) and lane < Int32(16):
                    col_t = (n_i128 << Int32(7)) + (lane << Int32(2))
                    r0, r1 = b3_ld_nc_v2_u32(act_base + Int64(col_t) * Int64(2))
                    v0, v1 = b3_unpack_h2_to_f32x2(r0)
                    v2, v3 = b3_unpack_h2_to_f32x2(r1)
                    m01 = b3_fmax_f32(b3_fabs_f32(v0), b3_fabs_f32(v1))
                    m23 = b3_fmax_f32(b3_fabs_f32(v2), b3_fabs_f32(v3))
                    local_max = b3_fmax_f32(local_max, b3_fmax_f32(m01, m23))
            local_max = b3_fmax_f32(local_max, b3_shfl_xor_f32(local_max, 16))
            local_max = b3_fmax_f32(local_max, b3_shfl_xor_f32(local_max, 8))
            local_max = b3_fmax_f32(local_max, b3_shfl_xor_f32(local_max, 4))
            local_max = b3_fmax_f32(local_max, b3_shfl_xor_f32(local_max, 2))
            local_max = b3_fmax_f32(local_max, b3_shfl_xor_f32(local_max, 1))
            if lane == Int32(0):
                b3_st_shared_f32(s_part + Uint32(warp << Int32(2)), local_max)
            cute.arch.sync_threads()
            raw_amax = b3_fmax_f32(
                b3_fmax_f32(
                    b3_ld_shared_f32(s_part), b3_ld_shared_f32(s_part + Uint32(4))
                ),
                b3_fmax_f32(
                    b3_ld_shared_f32(s_part + Uint32(8)),
                    b3_ld_shared_f32(s_part + Uint32(12)),
                ),
            )
            ue_act, inv_s_act = b3_pow2_ceil_ue8m0(raw_amax * Float32(512.0))
            s_act = b33_ue8m0_to_f32(ue_act)

            blk = warp
            while blk < n_i128:
                col = (blk << Int32(7)) + (lane << Int32(2))
                r0, r1 = b3_ld_nc_v2_u32(act_base + Int64(col) * Int64(2))
                v0, v1 = b3_unpack_h2_to_f32x2(r0)
                v2, v3 = b3_unpack_h2_to_f32x2(r1)
                if cutlass.const_expr(self.apply_h128):
                    v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                v0 = v0 * inv_s_act
                v1 = v1 * inv_s_act
                v2 = v2 * inv_s_act
                v3 = v3 * inv_s_act
                b3_st_shared_u32(
                    s_x_h2 + Uint32((col >> Int32(1)) * Int32(4)),
                    b3_pack_f32x2_to_h2_sat(v0, v1),
                )
                b3_st_shared_u32(
                    s_x_h2 + Uint32(((col >> Int32(1)) + Int32(1)) * Int32(4)),
                    b3_pack_f32x2_to_h2_sat(v2, v3),
                )
                blk = blk + Int32(4)
            if cutlass.const_expr((self.inter % 128) == 64):
                if warp == Int32(0):
                    col_t = (n_i128 << Int32(7)) + (lane << Int32(2))
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    v2 = Float32(0.0)
                    v3 = Float32(0.0)
                    if lane < Int32(16):
                        r0, r1 = b3_ld_nc_v2_u32(act_base + Int64(col_t) * Int64(2))
                        v0, v1 = b3_unpack_h2_to_f32x2(r0)
                        v2, v3 = b3_unpack_h2_to_f32x2(r1)
                    if cutlass.const_expr(self.apply_h128):
                        v0, v1, v2, v3 = b3_had64_warp4(v0, v1, v2, v3, lane)
                    v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                    v0 = v0 * inv_s_act
                    v1 = v1 * inv_s_act
                    v2 = v2 * inv_s_act
                    v3 = v3 * inv_s_act
                    if lane < Int32(16):
                        b3_st_shared_u32(
                            s_x_h2 + Uint32((col_t >> Int32(1)) * Int32(4)),
                            b3_pack_f32x2_to_h2_sat(v0, v1),
                        )
                        b3_st_shared_u32(
                            s_x_h2
                            + Uint32(((col_t >> Int32(1)) + Int32(1)) * Int32(4)),
                            b3_pack_f32x2_to_h2_sat(v2, v3),
                        )
            cute.arch.sync_threads()
            e_off = b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(eid) * Int64(8))
            w2_base_e = Int64(w2_codes_ptr.toint()) + e_off
            rs_base = Int64(w2_scales_ptr.toint()) + Int64(eid) * Int64(self.hidden * 2)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_4x32"):
                n_k32 = Int32(self.inter // 32)
                sb32_stride = Int64(n_k32) * _hyb4x32_sb32_bytes_dyn(rate)
                k_start_4 = (
                    warp if cutlass.const_expr(self.n_tile == 32) else (warp & Int32(1))
                )
                k_step_4 = (
                    Int32(4) if cutlass.const_expr(self.n_tile == 32) else Int32(2)
                )
                rep = Int32(0)
                while rep < n_rep:
                    n_blk = bidx_i * n_rep + rep
                    n32_tot = (
                        n_blk
                        if cutlass.const_expr(self.n_tile == 32)
                        else (n_blk * Int32(2) + (warp >> Int32(1)))
                    )
                    base_n32 = w2_base_e + Int64(n32_tot) * sb32_stride
                    a0, a1, a2, a3 = _hyb4x32_dec_n32_dispatch(
                        base_n32,
                        s_x_h2,
                        s_x_h2,
                        s_pair,
                        k_start_4,
                        k_step_4,
                        n_k32,
                        lane,
                        rate,
                        l2_policy,
                        self.use_noalloc,
                        self.lut_entries,
                        self.sign_xor_mode,
                        True,
                        self.allow_dual2,
                        self.allow_dual2_hi,
                    )
                    a0 = a0 + b3_shfl_xor_f32(a0, 1)
                    a0 = a0 + b3_shfl_xor_f32(a0, 2)
                    a1 = a1 + b3_shfl_xor_f32(a1, 1)
                    a1 = a1 + b3_shfl_xor_f32(a1, 2)
                    a2 = a2 + b3_shfl_xor_f32(a2, 1)
                    a2 = a2 + b3_shfl_xor_f32(a2, 2)
                    a3 = a3 + b3_shfl_xor_f32(a3, 1)
                    a3 = a3 + b3_shfl_xor_f32(a3, 2)
                    if t_in_4 == Int32(0):
                        b3_st_shared_f32(
                            s_part + Uint32(((warp * Int32(32) + r_in_8) << Int32(2))),
                            a0,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(8)) << Int32(2))
                            ),
                            a1,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(16)) << Int32(2))
                            ),
                            a2,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(24)) << Int32(2))
                            ),
                            a3,
                        )
                    cute.arch.sync_threads()
                    if cutlass.const_expr(self.n_tile == 32):
                        if tid < Int32(32):
                            col = n_blk * Int32(32) + tid
                            rs = (
                                b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                                * s_act
                            )
                            val = (
                                b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(32) + tid) << Int32(2))
                                )
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(64) + tid) << Int32(2))
                                )
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(96) + tid) << Int32(2))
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
                    else:
                        if tid < Int32(64):
                            half_n = tid >> Int32(5)
                            r_loc = tid & Int32(31)
                            col = n_blk * Int32(64) + tid
                            rs = (
                                b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                                * s_act
                            )
                            val = (
                                b3_ld_shared_f32(
                                    s_part
                                    + Uint32(((half_n * Int32(64) + r_loc) << Int32(2)))
                                )
                                + b3_ld_shared_f32(
                                    s_part
                                    + Uint32(
                                        (
                                            (half_n * Int32(64) + Int32(32) + r_loc)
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
                    rep = rep + Int32(1)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64"):
                n_k32 = Int32(self.inter // 32)
                n_k64 = Int32((self.inter + 63) // 64)
                n_n32_hidden = Int32((self.hidden + 31) // 32)
                sb64_stride = Int64(n_k64) * _p8k_sb_bytes_dyn(rate)
                k_start_4 = (
                    warp if cutlass.const_expr(self.n_tile == 32) else (warp & Int32(1))
                )
                k_step_4 = (
                    Int32(4) if cutlass.const_expr(self.n_tile == 32) else Int32(2)
                )
                rep = Int32(0)
                while rep < n_rep:
                    n_blk = bidx_i * n_rep + rep
                    n32_tot = (
                        n_blk
                        if cutlass.const_expr(self.n_tile == 32)
                        else (n_blk * Int32(2) + (warp >> Int32(1)))
                    )
                    a0 = Float32(0.0)
                    a1 = Float32(0.0)
                    a2 = Float32(0.0)
                    a3 = Float32(0.0)
                    if n32_tot < n_n32_hidden:
                        base_n32 = w2_base_e + Int64(n32_tot) * sb64_stride
                        a0, a1, a2, a3 = _n32k64_dec_dispatch(
                            base_n32,
                            s_x_h2,
                            s_x_h2,
                            s_pair,
                            k_start_4,
                            k_step_4,
                            n_k64,
                            n_k32,
                            lane,
                            rate,
                            l2_policy,
                            self.use_noalloc,
                            self.lut_entries,
                            self.sign_xor_mode,
                            True,
                            rate_s_bits_packed=self.rate_s_bits_packed,
                            allow_dual2=self.allow_dual2,
                            allow_dual2_hi=self.allow_dual2_hi,
                        )
                    a0 = a0 + b3_shfl_xor_f32(a0, 1)
                    a0 = a0 + b3_shfl_xor_f32(a0, 2)
                    a1 = a1 + b3_shfl_xor_f32(a1, 1)
                    a1 = a1 + b3_shfl_xor_f32(a1, 2)
                    a2 = a2 + b3_shfl_xor_f32(a2, 1)
                    a2 = a2 + b3_shfl_xor_f32(a2, 2)
                    a3 = a3 + b3_shfl_xor_f32(a3, 1)
                    a3 = a3 + b3_shfl_xor_f32(a3, 2)
                    if t_in_4 == Int32(0):
                        b3_st_shared_f32(
                            s_part + Uint32(((warp * Int32(32) + r_in_8) << Int32(2))),
                            a0,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(8)) << Int32(2))
                            ),
                            a1,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(16)) << Int32(2))
                            ),
                            a2,
                        )
                        b3_st_shared_f32(
                            s_part
                            + Uint32(
                                ((warp * Int32(32) + r_in_8 + Int32(24)) << Int32(2))
                            ),
                            a3,
                        )
                    cute.arch.sync_threads()
                    if cutlass.const_expr(self.n_tile == 32):
                        if tid < Int32(32):
                            col = n_blk * Int32(32) + tid
                            if col < Int32(self.hidden):
                                rs = (
                                    b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                                    * s_act
                                )
                                val = (
                                    b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                                    + b3_ld_shared_f32(
                                        s_part + Uint32((Int32(32) + tid) << Int32(2))
                                    )
                                    + b3_ld_shared_f32(
                                        s_part + Uint32((Int32(64) + tid) << Int32(2))
                                    )
                                    + b3_ld_shared_f32(
                                        s_part + Uint32((Int32(96) + tid) << Int32(2))
                                    )
                                ) * rs
                                if cutlass.const_expr(self.out_is_fp16):
                                    b3_st_global_f16_from_f32(
                                        Int64(routes_out_ptr.toint())
                                        + (
                                            Int64(route) * Int64(self.hidden)
                                            + Int64(col)
                                        )
                                        * Int64(2),
                                        val,
                                    )
                                else:
                                    b3_st_global_f32(
                                        Int64(routes_out_ptr.toint())
                                        + (
                                            Int64(route) * Int64(self.hidden)
                                            + Int64(col)
                                        )
                                        * Int64(4),
                                        val,
                                    )
                    else:
                        if tid < Int32(64):
                            half_n = tid >> Int32(5)
                            r_loc = tid & Int32(31)
                            col = n_blk * Int32(64) + tid
                            if col < Int32(self.hidden):
                                rs = (
                                    b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                                    * s_act
                                )
                                val = (
                                    b3_ld_shared_f32(
                                        s_part
                                        + Uint32(
                                            ((half_n * Int32(64) + r_loc) << Int32(2))
                                        )
                                    )
                                    + b3_ld_shared_f32(
                                        s_part
                                        + Uint32(
                                            (
                                                (half_n * Int32(64) + Int32(32) + r_loc)
                                                << Int32(2)
                                            )
                                        )
                                    )
                                ) * rs
                                if cutlass.const_expr(self.out_is_fp16):
                                    b3_st_global_f16_from_f32(
                                        Int64(routes_out_ptr.toint())
                                        + (
                                            Int64(route) * Int64(self.hidden)
                                            + Int64(col)
                                        )
                                        * Int64(2),
                                        val,
                                    )
                                else:
                                    b3_st_global_f32(
                                        Int64(routes_out_ptr.toint())
                                        + (
                                            Int64(route) * Int64(self.hidden)
                                            + Int64(col)
                                        )
                                        * Int64(4),
                                        val,
                                    )
                    cute.arch.sync_threads()
                    rep = rep + Int32(1)
            n_k128 = Int32(self.inter // 128)
            sb_stride = Int64(n_k128) * _p8k_sb_bytes_dyn(rate)
            rep = Int32(0)
            while rep < (
                Int32(0)
                if cutlass.const_expr(
                    str(self.tile_layout) in ("hyb_4x32", "hyb_n32k64")
                )
                else n_rep
            ):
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
                    self.allow_dual2,
                    self.allow_dual2_hi,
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
                        rs = (
                            b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2)) * s_act
                        )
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
                        acc0 = acc0 * (
                            b3_ld_nc_f16_as_f32(rs_base + Int64(c0) * Int64(2)) * s_act
                        )
                        acc1 = acc1 * (
                            b3_ld_nc_f16_as_f32(rs_base + Int64(c1) * Int64(2)) * s_act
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
    gated: cutlass.Constexpr[bool] = True,
    tile_layout: cutlass.Constexpr[str] = "n16k128",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    inter: cutlass.Constexpr[int] = 0,
):
    n_k128 = Int32(hidden // 128)
    r_hi, r_lo, lo_off, lo_sfb, _ = dual2_plane_params(int(rate), str(tile_layout))
    is_d2 = is_dual2_rate(int(rate))
    s_lut_lo = s_pair + Uint32(lut_entries)
    if cutlass.const_expr(str(tile_layout) == "hyb_n32k64"):
        n_k128_c = Int32((hidden + 127) // 128)
        n_k64 = Int32((hidden + 63) // 64)
        n_k32 = Int32(hidden // 32)
        sb64 = Int64(N32K64_RATE_SB_BYTES[int(rate)])
        k_step_hi = N32K64_RATE_KSTEP[r_hi]
        bb_hi = 16 if (k_step_hi & 1) != 0 else 0
        k_step_lo = N32K64_RATE_KSTEP[r_lo]
        bb_lo = 16 if (k_step_lo & 1) != 0 else 0
        n32_g = w_n16_g0 >> Int32(1)
        exact_k128 = (int(hidden) % 128) == 0
        has_const_inter = int(inter) > 0
        exact_n = has_const_inter and ((int(inter) % 128) == 0)
        n_n32_lim = (
            Int32(int(inter) // 32)
            if cutlass.const_expr(has_const_inter)
            else (
                Int32((w_n16_u0 - w_n16_g0) >> Int32(1))
                if cutlass.const_expr(gated)
                else Int32(1 << 20)
            )
        )
        valid_n = (
            (n32_g < n_n32_lim)
            if cutlass.const_expr((has_const_inter or gated) and (not exact_n))
            else (n32_g >= Int32(0))
        )
        row_g = w1_base_e + Int64(n32_g) * Int64(n_k64) * sb64
        u_stride = (
            Int64(
                (int(inter) // 32)
                * ((int(hidden) + 63) // 64)
                * N32K64_RATE_SB_BYTES[int(rate)]
            )
            if cutlass.const_expr(has_const_inter)
            else (Int64(n_n32_lim) * Int64(n_k64) * sb64)
        )
        n_words = N32K64_RATE_SB_BYTES[r_hi] // 128
        # Peel k64=0 Gate raw LDG for rates <= 6 (n_words <= 3) & ungated; rate 7 (n_words == 4) uses intra-k128 ping-pong -> 0 B stack spills at -O3!
        use_cross_k128_g = (
            (not is_d2) and exact_k128 and ((not gated) or (n_words <= 3))
        )
        row_g_safe = row_g if (cutlass.const_expr(exact_n) or valid_n) else w1_base_e
        cur_g = (
            bvt_ldg_n32k64_raw(row_g_safe, lane, r_hi, l2_policy, use_noalloc, False)
            if cutlass.const_expr(use_cross_k128_g)
            else ()
        )
        stg = Int32(0)
        k128 = Int32(0)
        while k128 < n_k128_c:
            nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
            if k128 + Int32(1) < n_k128_c:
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
            if k128 + Int32(1) < n_k128_c:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            cute.arch.sync_threads()
            sfa4 = b3_ld_shared_u32(
                s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
            )
            if cutlass.const_expr((not is_d2) and gated and exact_k128):
                if cutlass.const_expr(exact_n) or valid_n:
                    # half=0: cur_g(k64=2*k128) prefetched when n_words <= 3; rate 7 issues Gate0+Up0 together for 2x MLP with 0 spills!
                    k64_0 = k128 << Int32(1)
                    if cutlass.const_expr(use_cross_k128_g):
                        slg_a, slg_b = bvt_halo_n32k64_const(cur_g, lane, r_hi)
                        raw_u0 = bvt_ldg_n32k64_raw(
                            row_g_safe + Int64(k64_0) * sb64 + u_stride,
                            lane,
                            r_hi,
                            l2_policy,
                            use_noalloc,
                            False,
                        )
                    else:
                        sbg0_r7 = row_g_safe + Int64(k64_0) * sb64
                        raw_g0 = bvt_ldg_n32k64_raw(
                            sbg0_r7, lane, r_hi, l2_policy, use_noalloc, False
                        )
                        raw_u0 = bvt_ldg_n32k64_raw(
                            sbg0_r7 + u_stride,
                            lane,
                            r_hi,
                            l2_policy,
                            use_noalloc,
                            False,
                        )
                        slg_a, slg_b = bvt_halo_n32k64_const(raw_g0, lane, r_hi)
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(0) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        slg_a,
                        s_pair,
                        0,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        slg_a,
                        s_pair,
                        1,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        slg_a,
                        s_pair,
                        2,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        slg_a,
                        s_pair,
                        3,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4,
                    )
                    for ii in cutlass.range_constexpr(16):
                        g_acc[ii] = out_g[ii]
                    slu_a, slu_b = bvt_halo_n32k64_const(raw_u0, lane, r_hi)
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        slu_a,
                        s_pair,
                        0,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        slu_a,
                        s_pair,
                        1,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        slu_a,
                        s_pair,
                        2,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        slu_a,
                        s_pair,
                        3,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4,
                    )
                    for ii in cutlass.range_constexpr(16):
                        u_acc[ii] = out_u[ii]
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(2) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    sfa1 = sfa4 >> Uint32(8)
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        slg_b,
                        s_pair,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        slg_b,
                        s_pair,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        slg_b,
                        s_pair,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        slg_b,
                        s_pair,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa1,
                    )
                    for ii in cutlass.range_constexpr(16):
                        g_acc[ii] = out_g[ii]
                    # slg_a/slg_b/slu_a all dead -> prefetch Gate1 right before Up0 ks1!
                    raw_g1 = bvt_ldg_n32k64_raw(
                        row_g_safe + Int64(k64_0 + Int32(1)) * sb64,
                        lane,
                        r_hi,
                        l2_policy,
                        use_noalloc,
                        False,
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        slu_b,
                        s_pair,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        slu_b,
                        s_pair,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        slu_b,
                        s_pair,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        slu_b,
                        s_pair,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa1,
                    )
                    for ii in cutlass.range_constexpr(16):
                        u_acc[ii] = out_u[ii]
                    # half=1: Gate1 already ready! Halo Gate1 -> prefetch Up1 -> Gate1 ks2 -> Up1 ks2 -> ks3!
                    slg_a, slg_b = bvt_halo_n32k64_const(raw_g1, lane, r_hi)
                    raw_u1 = bvt_ldg_n32k64_raw(
                        row_g_safe + Int64(k64_0 + Int32(1)) * sb64 + u_stride,
                        lane,
                        r_hi,
                        l2_policy,
                        use_noalloc,
                        False,
                    )
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(4) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    sfa2 = sfa4 >> Uint32(16)
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        slg_a,
                        s_pair,
                        0,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        slg_a,
                        s_pair,
                        1,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        slg_a,
                        s_pair,
                        2,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        slg_a,
                        s_pair,
                        3,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa2,
                    )
                    for ii in cutlass.range_constexpr(16):
                        g_acc[ii] = out_g[ii]
                    slu_a, slu_b = bvt_halo_n32k64_const(raw_u1, lane, r_hi)
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        slu_a,
                        s_pair,
                        0,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        slu_a,
                        s_pair,
                        1,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        slu_a,
                        s_pair,
                        2,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        slu_a,
                        s_pair,
                        3,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa2,
                    )
                    for ii in cutlass.range_constexpr(16):
                        u_acc[ii] = out_u[ii]
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(6) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    sfa3 = sfa4 >> Uint32(24)
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        slg_b,
                        s_pair,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        slg_b,
                        s_pair,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        slg_b,
                        s_pair,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        slg_b,
                        s_pair,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa3,
                    )
                    for ii in cutlass.range_constexpr(16):
                        g_acc[ii] = out_g[ii]
                    # slg_a/slg_b/slu_a all dead -> prefetch Gate0(k128+1) into cur_g right before Up1 ks3!
                    if cutlass.const_expr(use_cross_k128_g):
                        kn = (
                            (k64_0 + Int32(2))
                            if (k128 + Int32(1) < n_k128_c)
                            else Int32(0)
                        )
                        cur_g = bvt_ldg_n32k64_raw(
                            row_g_safe + Int64(kn) * sb64,
                            lane,
                            r_hi,
                            l2_policy,
                            use_noalloc,
                            False,
                        )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        slu_b,
                        s_pair,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        slu_b,
                        s_pair,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        slu_b,
                        s_pair,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        slu_b,
                        s_pair,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa3,
                    )
                    for ii in cutlass.range_constexpr(16):
                        u_acc[ii] = out_u[ii]
            elif cutlass.const_expr((not is_d2) and gated):
                for half in cutlass.range_constexpr(2):
                    k64 = (k128 << Int32(1)) + Int32(half)
                    if (k64 < n_k64) and (cutlass.const_expr(exact_n) or valid_n):
                        ks0 = half * 2
                        ks1 = half * 2 + 1
                        k32_b = (k64 << Int32(1)) + Int32(1)
                        sbg = row_g_safe + Int64(k64) * sb64
                        raw_g = bvt_ldg_n32k64_raw(
                            sbg, lane, r_hi, l2_policy, use_noalloc, False
                        )
                        raw_u = bvt_ldg_n32k64_raw(
                            sbg + u_stride, lane, r_hi, l2_policy, use_noalloc, False
                        )
                        slg_a, slg_b = bvt_halo_n32k64_const(raw_g, lane, r_hi)
                        a0, a1, a2, a3 = b3_ldmatrix_x4(
                            s_a
                            + Uint32(
                                (stg * Int32(16 * 128))
                                + (ld_r * Int32(128))
                                + (((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                            )
                        )
                        sfa0 = sfa4 >> Uint32(ks0 * 8)
                        b00, b01 = bvt_unpack_n32k64_qmma_ni(
                            slg_a,
                            s_pair,
                            0,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b10, b11 = bvt_unpack_n32k64_qmma_ni(
                            slg_a,
                            s_pair,
                            1,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b20, b21 = bvt_unpack_n32k64_qmma_ni(
                            slg_a,
                            s_pair,
                            2,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b30, b31 = bvt_unpack_n32k64_qmma_ni(
                            slg_a,
                            s_pair,
                            3,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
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
                            sfa0,
                        )
                        for ii in cutlass.range_constexpr(16):
                            g_acc[ii] = out_g[ii]
                        slu_a, slu_b = bvt_halo_n32k64_const(raw_u, lane, r_hi)
                        b00, b01 = bvt_unpack_n32k64_qmma_ni(
                            slu_a,
                            s_pair,
                            0,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b10, b11 = bvt_unpack_n32k64_qmma_ni(
                            slu_a,
                            s_pair,
                            1,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b20, b21 = bvt_unpack_n32k64_qmma_ni(
                            slu_a,
                            s_pair,
                            2,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b30, b31 = bvt_unpack_n32k64_qmma_ni(
                            slu_a,
                            s_pair,
                            3,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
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
                            sfa0,
                        )
                        for ii in cutlass.range_constexpr(16):
                            u_acc[ii] = out_u[ii]
                        if k32_b < n_k32:
                            a0, a1, a2, a3 = b3_ldmatrix_x4(
                                s_a
                                + Uint32(
                                    (stg * Int32(16 * 128))
                                    + (ld_r * Int32(128))
                                    + (
                                        ((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz)
                                        << Int32(4)
                                    )
                                )
                            )
                            sfa1 = sfa4 >> Uint32(ks1 * 8)
                            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                slg_b,
                                s_pair,
                                0,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                slg_b,
                                s_pair,
                                1,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                slg_b,
                                s_pair,
                                2,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                slg_b,
                                s_pair,
                                3,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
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
                                sfa1,
                            )
                            for ii in cutlass.range_constexpr(16):
                                g_acc[ii] = out_g[ii]
                            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                slu_b,
                                s_pair,
                                0,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                slu_b,
                                s_pair,
                                1,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                slu_b,
                                s_pair,
                                2,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                slu_b,
                                s_pair,
                                3,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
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
                                sfa1,
                            )
                            for ii in cutlass.range_constexpr(16):
                                u_acc[ii] = out_u[ii]
            elif cutlass.const_expr((not is_d2) and (not gated) and exact_k128):
                if valid_n:
                    k64_0 = k128 << Int32(1)
                    sl0_a, sl0_b = bvt_halo_n32k64_const(cur_g, lane, r_hi)
                    raw1 = bvt_ldg_n32k64_raw(
                        row_g_safe + Int64(k64_0 + Int32(1)) * sb64,
                        lane,
                        r_hi,
                        l2_policy,
                        use_noalloc,
                        False,
                    )
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(0) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        0,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        1,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        2,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        3,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4,
                    )
                    for ii in cutlass.range_constexpr(16):
                        g_acc[ii] = out_g[ii]
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(2) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4 >> Uint32(8),
                    )
                    for ii in cutlass.range_constexpr(16):
                        g_acc[ii] = out_g[ii]
                    sl1_a, sl1_b = bvt_halo_n32k64_const(raw1, lane, r_hi)
                    kn = (
                        (k64_0 + Int32(2)) if (k128 + Int32(1) < n_k128_c) else Int32(0)
                    )
                    cur_g = bvt_ldg_n32k64_raw(
                        row_g_safe + Int64(kn) * sb64,
                        lane,
                        r_hi,
                        l2_policy,
                        use_noalloc,
                        False,
                    )
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(4) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        0,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        1,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        2,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        3,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4 >> Uint32(16),
                    )
                    for ii in cutlass.range_constexpr(16):
                        g_acc[ii] = out_g[ii]
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(6) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4 >> Uint32(24),
                    )
                    for ii in cutlass.range_constexpr(16):
                        g_acc[ii] = out_g[ii]
            else:
                for half in cutlass.range_constexpr(2):
                    k64 = (k128 << Int32(1)) + Int32(half)
                    if k64 < n_k64 and valid_n:
                        ks0 = half * 2
                        ks1 = half * 2 + 1
                        k32_b = (k64 << Int32(1)) + Int32(1)
                        sbg = (
                            w1_base_e
                            + (Int64(n32_g) * Int64(n_k64) + Int64(k64)) * sb64
                        )
                        slg_a, slg_b = bvt_load_n32k64_const(
                            sbg, lane, r_hi, l2_policy, use_noalloc, False
                        )
                        a0, a1, a2, a3 = b3_ldmatrix_x4(
                            s_a
                            + Uint32(
                                (stg * Int32(16 * 128))
                                + (ld_r * Int32(128))
                                + (((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                            )
                        )
                        b00, b01 = bvt_unpack_n32k64_qmma_ni(
                            slg_a,
                            s_pair,
                            0,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b10, b11 = bvt_unpack_n32k64_qmma_ni(
                            slg_a,
                            s_pair,
                            1,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b20, b21 = bvt_unpack_n32k64_qmma_ni(
                            slg_a,
                            s_pair,
                            2,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b30, b31 = bvt_unpack_n32k64_qmma_ni(
                            slg_a,
                            s_pair,
                            3,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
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
                            sfa4 >> Uint32(ks0 * 8),
                        )
                        for ii in cutlass.range_constexpr(16):
                            g_acc[ii] = out_g[ii]
                        if k32_b < n_k32:
                            a0, a1, a2, a3 = b3_ldmatrix_x4(
                                s_a
                                + Uint32(
                                    (stg * Int32(16 * 128))
                                    + (ld_r * Int32(128))
                                    + (
                                        ((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz)
                                        << Int32(4)
                                    )
                                )
                            )
                            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                slg_b,
                                s_pair,
                                0,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                slg_b,
                                s_pair,
                                1,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                slg_b,
                                s_pair,
                                2,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                slg_b,
                                s_pair,
                                3,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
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
                                sfa4 >> Uint32(ks1 * 8),
                            )
                            for ii in cutlass.range_constexpr(16):
                                g_acc[ii] = out_g[ii]
                        if cutlass.const_expr(gated):
                            sbu = sbg + u_stride
                            slu_a, slu_b = bvt_load_n32k64_const(
                                sbu, lane, r_hi, l2_policy, use_noalloc, False
                            )
                            a0, a1, a2, a3 = b3_ldmatrix_x4(
                                s_a
                                + Uint32(
                                    (stg * Int32(16 * 128))
                                    + (ld_r * Int32(128))
                                    + (
                                        ((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz)
                                        << Int32(4)
                                    )
                                )
                            )
                            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                slu_a,
                                s_pair,
                                0,
                                r_hi,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                slu_a,
                                s_pair,
                                1,
                                r_hi,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                slu_a,
                                s_pair,
                                2,
                                r_hi,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                slu_a,
                                s_pair,
                                3,
                                r_hi,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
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
                                sfa4 >> Uint32(ks0 * 8),
                            )
                            for ii in cutlass.range_constexpr(16):
                                u_acc[ii] = out_u[ii]
                            if k32_b < n_k32:
                                a0, a1, a2, a3 = b3_ldmatrix_x4(
                                    s_a
                                    + Uint32(
                                        (stg * Int32(16 * 128))
                                        + (ld_r * Int32(128))
                                        + (
                                            ((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz)
                                            << Int32(4)
                                        )
                                    )
                                )
                                b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                    slu_b,
                                    s_pair,
                                    0,
                                    r_hi,
                                    bb_hi,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                    slu_b,
                                    s_pair,
                                    1,
                                    r_hi,
                                    bb_hi,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                    slu_b,
                                    s_pair,
                                    2,
                                    r_hi,
                                    bb_hi,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                    slu_b,
                                    s_pair,
                                    3,
                                    r_hi,
                                    bb_hi,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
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
                                    sfa4 >> Uint32(ks1 * 8),
                                )
                                for ii in cutlass.range_constexpr(16):
                                    u_acc[ii] = out_u[ii]
                        if cutlass.const_expr(is_d2):
                            slg_la, slg_lb = bvt_load_n32k64_const(
                                sbg + Int64(lo_off),
                                lane,
                                r_lo,
                                l2_policy,
                                use_noalloc,
                                False,
                            )
                            a0, a1, a2, a3 = b3_ldmatrix_x4(
                                s_a
                                + Uint32(
                                    (stg * Int32(16 * 128))
                                    + (ld_r * Int32(128))
                                    + (
                                        ((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz)
                                        << Int32(4)
                                    )
                                )
                            )
                            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                slg_la,
                                s_lut_lo,
                                0,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                slg_la,
                                s_lut_lo,
                                1,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                slg_la,
                                s_lut_lo,
                                2,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                slg_la,
                                s_lut_lo,
                                3,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            out_g = b33_mma_4x_e4m3_sfb_const(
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
                                sfa4 >> Uint32(ks0 * 8),
                                lo_sfb,
                            )
                            for ii in cutlass.range_constexpr(16):
                                g_acc[ii] = out_g[ii]
                            if k32_b < n_k32:
                                a0, a1, a2, a3 = b3_ldmatrix_x4(
                                    s_a
                                    + Uint32(
                                        (stg * Int32(16 * 128))
                                        + (ld_r * Int32(128))
                                        + (
                                            ((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz)
                                            << Int32(4)
                                        )
                                    )
                                )
                                b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                    slg_lb,
                                    s_lut_lo,
                                    0,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                    slg_lb,
                                    s_lut_lo,
                                    1,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                    slg_lb,
                                    s_lut_lo,
                                    2,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                    slg_lb,
                                    s_lut_lo,
                                    3,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                out_g = b33_mma_4x_e4m3_sfb_const(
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
                                    sfa4 >> Uint32(ks1 * 8),
                                    lo_sfb,
                                )
                                for ii in cutlass.range_constexpr(16):
                                    g_acc[ii] = out_g[ii]
                            if cutlass.const_expr(gated):
                                sbu = sbg + u_stride
                                slu_la, slu_lb = bvt_load_n32k64_const(
                                    sbu + Int64(lo_off),
                                    lane,
                                    r_lo,
                                    l2_policy,
                                    use_noalloc,
                                    False,
                                )
                                a0, a1, a2, a3 = b3_ldmatrix_x4(
                                    s_a
                                    + Uint32(
                                        (stg * Int32(16 * 128))
                                        + (ld_r * Int32(128))
                                        + (
                                            ((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz)
                                            << Int32(4)
                                        )
                                    )
                                )
                                b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                    slu_la,
                                    s_lut_lo,
                                    0,
                                    r_lo,
                                    0,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                    slu_la,
                                    s_lut_lo,
                                    1,
                                    r_lo,
                                    0,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                    slu_la,
                                    s_lut_lo,
                                    2,
                                    r_lo,
                                    0,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                    slu_la,
                                    s_lut_lo,
                                    3,
                                    r_lo,
                                    0,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                out_u = b33_mma_4x_e4m3_sfb_const(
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
                                    sfa4 >> Uint32(ks0 * 8),
                                    lo_sfb,
                                )
                                for ii in cutlass.range_constexpr(16):
                                    u_acc[ii] = out_u[ii]
                                if k32_b < n_k32:
                                    a_addr1 = s_a + Uint32(
                                        (stg * Int32(16 * 128))
                                        + (ld_r * Int32(128))
                                        + (
                                            ((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz)
                                            << Int32(4)
                                        )
                                    )
                                    a0, a1, a2, a3 = b3_ldmatrix_x4(a_addr1)
                                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                        slu_lb,
                                        s_lut_lo,
                                        0,
                                        r_lo,
                                        bb_lo,
                                        lut_entries,
                                        sign_xor_mode,
                                        rate_s_bits_packed=rate_s_bits_packed,
                                    )
                                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                        slu_lb,
                                        s_lut_lo,
                                        1,
                                        r_lo,
                                        bb_lo,
                                        lut_entries,
                                        sign_xor_mode,
                                        rate_s_bits_packed=rate_s_bits_packed,
                                    )
                                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                        slu_lb,
                                        s_lut_lo,
                                        2,
                                        r_lo,
                                        bb_lo,
                                        lut_entries,
                                        sign_xor_mode,
                                        rate_s_bits_packed=rate_s_bits_packed,
                                    )
                                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                        slu_lb,
                                        s_lut_lo,
                                        3,
                                        r_lo,
                                        bb_lo,
                                        lut_entries,
                                        sign_xor_mode,
                                        rate_s_bits_packed=rate_s_bits_packed,
                                    )
                                    out_u = b33_mma_4x_e4m3_sfb_const(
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
                                        sfa4 >> Uint32(ks1 * 8),
                                        lo_sfb,
                                    )
                                    for ii in cutlass.range_constexpr(16):
                                        u_acc[ii] = out_u[ii]
            stg = nxt
            k128 = k128 + Int32(1)
        return
    if cutlass.const_expr(str(tile_layout) == "hyb_4x32"):
        n_k32 = Int32(hidden // 32)
        sb32 = Int64(HYB4X32_RATE_SB32_BYTES[int(rate)])
        r_in_8 = lane >> Int32(2)
        t4 = lane & Int32(3)
        ring_hi_off = Int64(r_in_8) * Int64(8 * P8K_RATE_KSTEP[r_hi])
        ring_lo_off = Int64(lo_off) + Int64(r_in_8) * Int64(8 * P8K_RATE_KSTEP[r_lo])
        n32_g = w_n16_g0 >> Int32(1)
        n32_u = w_n16_u0 >> Int32(1)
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
            if k128 + Int32(1) < n_k128:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            cute.arch.sync_threads()
            sfa4 = b3_ld_shared_u32(
                s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
            )
            for ks in cutlass.range_constexpr(4):
                k32 = (k128 << Int32(2)) + Int32(ks)
                a_addr = s_a + Uint32(
                    (stg * Int32(16 * 128))
                    + (ld_r * Int32(128))
                    + (((Int32(ks * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                )
                a0, a1, a2, a3 = b3_ldmatrix_x4(a_addr)
                sfa = sfa4 >> Uint32(ks * 8)
                tg = w1_base_e + (Int64(n32_g) * Int64(n_k32) + Int64(k32)) * sb32
                slg = bvt_load_slice_4x32_const(
                    tg + ring_hi_off, t4, r_hi, l2_policy, use_noalloc
                )
                b00, b01 = bvt_unpack_4x32_qmma_ni(
                    slg, s_pair, 0, r_hi, lut_entries, sign_xor_mode
                )
                b10, b11 = bvt_unpack_4x32_qmma_ni(
                    slg, s_pair, 1, r_hi, lut_entries, sign_xor_mode
                )
                b20, b21 = bvt_unpack_4x32_qmma_ni(
                    slg, s_pair, 2, r_hi, lut_entries, sign_xor_mode
                )
                b30, b31 = bvt_unpack_4x32_qmma_ni(
                    slg, s_pair, 3, r_hi, lut_entries, sign_xor_mode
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
                if cutlass.const_expr(is_d2):
                    slg_lo = bvt_load_slice_4x32_const(
                        tg + ring_lo_off, t4, r_lo, l2_policy, use_noalloc
                    )
                    b00, b01 = bvt_unpack_4x32_qmma_ni(
                        slg_lo, s_lut_lo, 0, r_lo, lut_entries, sign_xor_mode
                    )
                    b10, b11 = bvt_unpack_4x32_qmma_ni(
                        slg_lo, s_lut_lo, 1, r_lo, lut_entries, sign_xor_mode
                    )
                    b20, b21 = bvt_unpack_4x32_qmma_ni(
                        slg_lo, s_lut_lo, 2, r_lo, lut_entries, sign_xor_mode
                    )
                    b30, b31 = bvt_unpack_4x32_qmma_ni(
                        slg_lo, s_lut_lo, 3, r_lo, lut_entries, sign_xor_mode
                    )
                    out_g = b33_mma_4x_e4m3_sfb_const(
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
                        lo_sfb,
                    )
                    for ii in cutlass.range_constexpr(16):
                        g_acc[ii] = out_g[ii]
                if cutlass.const_expr(gated):
                    tu = w1_base_e + (Int64(n32_u) * Int64(n_k32) + Int64(k32)) * sb32
                    slu = bvt_load_slice_4x32_const(
                        tu + ring_hi_off, t4, r_hi, l2_policy, use_noalloc
                    )
                    b00, b01 = bvt_unpack_4x32_qmma_ni(
                        slu, s_pair, 0, r_hi, lut_entries, sign_xor_mode
                    )
                    b10, b11 = bvt_unpack_4x32_qmma_ni(
                        slu, s_pair, 1, r_hi, lut_entries, sign_xor_mode
                    )
                    b20, b21 = bvt_unpack_4x32_qmma_ni(
                        slu, s_pair, 2, r_hi, lut_entries, sign_xor_mode
                    )
                    b30, b31 = bvt_unpack_4x32_qmma_ni(
                        slu, s_pair, 3, r_hi, lut_entries, sign_xor_mode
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
                    if cutlass.const_expr(is_d2):
                        slu_lo = bvt_load_slice_4x32_const(
                            tu + ring_lo_off, t4, r_lo, l2_policy, use_noalloc
                        )
                        b00, b01 = bvt_unpack_4x32_qmma_ni(
                            slu_lo, s_lut_lo, 0, r_lo, lut_entries, sign_xor_mode
                        )
                        b10, b11 = bvt_unpack_4x32_qmma_ni(
                            slu_lo, s_lut_lo, 1, r_lo, lut_entries, sign_xor_mode
                        )
                        b20, b21 = bvt_unpack_4x32_qmma_ni(
                            slu_lo, s_lut_lo, 2, r_lo, lut_entries, sign_xor_mode
                        )
                        b30, b31 = bvt_unpack_4x32_qmma_ni(
                            slu_lo, s_lut_lo, 3, r_lo, lut_entries, sign_xor_mode
                        )
                        out_u = b33_mma_4x_e4m3_sfb_const(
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
                            lo_sfb,
                        )
                        for ii in cutlass.range_constexpr(16):
                            u_acc[ii] = out_u[ii]
            stg = nxt
            k128 = k128 + Int32(1)
        return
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
        rg0 = bvt_load_raw_const(addr_g0, lane, r_hi, l2_policy, use_noalloc)
        rg1 = bvt_load_raw_const(addr_g1, lane, r_hi, l2_policy, use_noalloc)
        ru0 = (
            bvt_load_raw_const(addr_u0, lane, r_hi, l2_policy, use_noalloc)
            if cutlass.const_expr(gated)
            else rg0
        )
        ru1 = (
            bvt_load_raw_const(addr_u1, lane, r_hi, l2_policy, use_noalloc)
            if cutlass.const_expr(gated)
            else rg1
        )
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
            wp0, wp1 = bvt_extract_ks_pair8k_const(rg0, ks, r_hi, sign_xor_mode)
            wp2, wp3 = bvt_extract_ks_pair8k_const(rg1, ks, r_hi, sign_xor_mode)
            b00, b01 = bvt_unpack_qmma_pair8k(
                wp0, s_pair, r_hi, lut_entries, sign_xor_mode
            )
            b10, b11 = bvt_unpack_qmma_pair8k(
                wp1, s_pair, r_hi, lut_entries, sign_xor_mode
            )
            b20, b21 = bvt_unpack_qmma_pair8k(
                wp2, s_pair, r_hi, lut_entries, sign_xor_mode
            )
            b30, b31 = bvt_unpack_qmma_pair8k(
                wp3, s_pair, r_hi, lut_entries, sign_xor_mode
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
            if cutlass.const_expr(gated):
                wp0, wp1 = bvt_extract_ks_pair8k_const(ru0, ks, r_hi, sign_xor_mode)
                wp2, wp3 = bvt_extract_ks_pair8k_const(ru1, ks, r_hi, sign_xor_mode)
                b00, b01 = bvt_unpack_qmma_pair8k(
                    wp0, s_pair, r_hi, lut_entries, sign_xor_mode
                )
                b10, b11 = bvt_unpack_qmma_pair8k(
                    wp1, s_pair, r_hi, lut_entries, sign_xor_mode
                )
                b20, b21 = bvt_unpack_qmma_pair8k(
                    wp2, s_pair, r_hi, lut_entries, sign_xor_mode
                )
                b30, b31 = bvt_unpack_qmma_pair8k(
                    wp3, s_pair, r_hi, lut_entries, sign_xor_mode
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
        if cutlass.const_expr(is_d2):
            rg0_lo = bvt_load_raw_const(
                addr_g0 + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc
            )
            rg1_lo = bvt_load_raw_const(
                addr_g1 + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc
            )
            ru0_lo = (
                bvt_load_raw_const(
                    addr_u0 + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc
                )
                if cutlass.const_expr(gated)
                else rg0_lo
            )
            ru1_lo = (
                bvt_load_raw_const(
                    addr_u1 + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc
                )
                if cutlass.const_expr(gated)
                else rg1_lo
            )
            for ks in cutlass.range_constexpr(4):
                a_addr = s_a + Uint32(
                    (stg * Int32(16 * 128))
                    + (ld_r * Int32(128))
                    + (((Int32(ks * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                )
                a0, a1, a2, a3 = b3_ldmatrix_x4(a_addr)
                sfa = sfa4 >> Uint32(ks * 8)
                wp0, wp1 = bvt_extract_ks_pair8k_const(rg0_lo, ks, r_lo, sign_xor_mode)
                wp2, wp3 = bvt_extract_ks_pair8k_const(rg1_lo, ks, r_lo, sign_xor_mode)
                b00, b01 = bvt_unpack_qmma_pair8k(
                    wp0, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                b10, b11 = bvt_unpack_qmma_pair8k(
                    wp1, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                b20, b21 = bvt_unpack_qmma_pair8k(
                    wp2, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                b30, b31 = bvt_unpack_qmma_pair8k(
                    wp3, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                out_g = b33_mma_4x_e4m3_sfb_const(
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
                    lo_sfb,
                )
                for ii in cutlass.range_constexpr(16):
                    g_acc[ii] = out_g[ii]
                if cutlass.const_expr(gated):
                    wp0, wp1 = bvt_extract_ks_pair8k_const(
                        ru0_lo, ks, r_lo, sign_xor_mode
                    )
                    wp2, wp3 = bvt_extract_ks_pair8k_const(
                        ru1_lo, ks, r_lo, sign_xor_mode
                    )
                    b00, b01 = bvt_unpack_qmma_pair8k(
                        wp0, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                    )
                    b10, b11 = bvt_unpack_qmma_pair8k(
                        wp1, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                    )
                    b20, b21 = bvt_unpack_qmma_pair8k(
                        wp2, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                    )
                    b30, b31 = bvt_unpack_qmma_pair8k(
                        wp3, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                    )
                    out_u = b33_mma_4x_e4m3_sfb_const(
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
                        lo_sfb,
                    )
                    for ii in cutlass.range_constexpr(16):
                        u_acc[ii] = out_u[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class BvtM16W1Fused4WarpKernel:
    """4-warp (128T) fused Gate+Up M16W1 (4 CTAs/SM @ 128 regs, 14.3 KiB SMEM, 0 spills!)."""

    max_rregcount = 128

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        apply_h128: bool = True,
        gated: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "pair_msb",
        tile_layout: str = "n16k128",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 128,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
        allow_dual2: bool | None = None,
        allow_dual2_hi: bool | None = None,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.apply_h128 = bool(apply_h128)
        self.gated = bool(gated)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.tile_layout = str(tile_layout)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.allow_dual2, self.allow_dual2_hi = _resolve_allow_dual2(
            self.tile_layout,
            self.sign_xor_mode,
            self.lut_entries,
            allow_dual2,
            allow_dual2_hi,
        )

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
            bvt_load_codebook_smem_v4_n(
                s_pair, lut_ptr, Int32(0), tid, 128, self.lut_entries
            )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        sfa_row_lane = (lane >> Int32(2)) + ((lane & Int32(1)) << Int32(3))
        l2_policy = (
            Uint64(0)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64")
            else create_l2_evict_first_policy()
        )

        n_n128 = Int32((self.inter + 127) // 128)
        total_tasks = b3_ld_nc_i32(Int64(d_meta_ptr.toint())) * n_n128
        packed_a_i64 = Int64(packed_a_ptr.toint())
        scale_flat_i64 = Int64(scale_flat_ptr.toint())
        cute.arch.sync_threads()

        # The first grid of tasks belongs to the CTAs in block index order.
        block_x, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        first_pass = Int32(1)
        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                tk_id = block_x
                if first_pass == Int32(0):
                    tk_id = grid_x + b3_atomic_add_global_i32(
                        Int64(d_meta_ptr.toint()) + Int64(4), Int32(1)
                    )
                b3_st_shared_i32(s_task, tk_id)
                if tk_id < total_tasks:
                    ti_0 = tk_id // n_n128
                    b3_st_shared_i32(
                        s_task + Uint32(4),
                        b3_ld_nc_i32(
                            Int64(d_tile_eid_ptr.toint()) + Int64(ti_0) * Int64(4)
                        ),
                    )
                    b3_st_shared_i32(
                        s_task + Uint32(8),
                        b3_ld_nc_i32(
                            Int64(d_tile_off_ptr.toint()) + Int64(ti_0) * Int64(4)
                        ),
                    )
                    b3_st_shared_i32(
                        s_task + Uint32(12),
                        b3_ld_nc_i32(
                            Int64(d_tile_cnt_ptr.toint()) + Int64(ti_0) * Int64(4)
                        ),
                    )
            cute.arch.sync_threads()
            first_pass = Int32(0)
            task = b3_ld_shared_i32(s_task)
            if task >= total_tasks:
                keep_going = Int32(0)
            else:
                keep_going = Int32(total_tasks > grid_x)
                t_idx = task // n_n128
                n128_i = task - t_idx * n_n128
                eid = b3_ld_shared_i32(s_task + Uint32(4))
                t_off = b3_ld_shared_i32(s_task + Uint32(8))
                t_cnt = b3_ld_shared_i32(s_task + Uint32(12))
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
                        bvt_load_codebook_smem_v4_n(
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
                        self.gated,
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                        inter=self.inter,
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
                        self.gated,
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                        inter=self.inter,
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
                        self.gated,
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                        inter=self.inter,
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
                        self.gated,
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                        inter=self.inter,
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
                        self.gated,
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                        inter=self.inter,
                    )
                elif rate == Int32(7):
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
                        self.gated,
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                        inter=self.inter,
                    )
                else:
                    if cutlass.const_expr(self.allow_dual2):
                        if rate == Int32(8):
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
                                8,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.gated,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                                inter=self.inter,
                            )
                        elif rate == Int32(12) or cutlass.const_expr(
                            not self.allow_dual2_hi
                        ):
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
                                12,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.gated,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                                inter=self.inter,
                            )
                        elif rate == Int32(9):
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
                                9,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.gated,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                                inter=self.inter,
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
                                10,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.gated,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                                inter=self.inter,
                            )
                cute.arch.sync_threads()

                task_ep = b3_ld_shared_i32(s_task)
                n128_ep = task_ep - (task_ep // n_n128) * n_n128
                eid_ep = b3_ld_shared_i32(s_task + Uint32(4))
                t_off_ep = b3_ld_shared_i32(s_task + Uint32(8))
                t_cnt_ep = b3_ld_shared_i32(s_task + Uint32(12))
                g_id = lane >> Int32(2)
                t_id = lane & Int32(3)
                c_base = warp * Int32(32) + t_id * Int32(2)
                r0 = g_id
                r1 = g_id + Int32(8)
                rsg_base = Int64(w1_scales_ptr.toint()) + (
                    Int64(eid_ep)
                    * Int64(
                        2 * self.inter if cutlass.const_expr(self.gated) else self.inter
                    )
                    + Int64(n128_ep << Int32(7))
                ) * Int64(2)
                rsu_base = rsg_base + Int64(self.inter * 2)
                for ni in cutlass.range_constexpr(4):
                    c = c_base + Int32(ni * 8)
                    c_ok = cutlass.const_expr((self.inter % 128) == 0) or (
                        ((n128_ep << Int32(7)) + c) < Int32(self.inter)
                    )
                    sg0 = (
                        b3_ld_nc_f16_as_f32(rsg_base + Int64(c) * Int64(2))
                        if c_ok
                        else Float32(0.0)
                    )
                    sg1 = (
                        b3_ld_nc_f16_as_f32(rsg_base + Int64(c + Int32(1)) * Int64(2))
                        if c_ok
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.gated):
                        su0 = (
                            b3_ld_nc_f16_as_f32(rsu_base + Int64(c) * Int64(2))
                            if c_ok
                            else Float32(0.0)
                        )
                        su1 = (
                            b3_ld_nc_f16_as_f32(
                                rsu_base + Int64(c + Int32(1)) * Int64(2)
                            )
                            if c_ok
                            else Float32(0.0)
                        )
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
                    else:
                        h_r0 = b3_pack_f32x2_to_h2(
                            b3_act_ungated(
                                g_acc[ni * 4 + 0] * sg0,
                                self.activation,
                                self.clamp_scale,
                            ),
                            b3_act_ungated(
                                g_acc[ni * 4 + 1] * sg1,
                                self.activation,
                                self.clamp_scale,
                            ),
                        )
                        h_r1 = b3_pack_f32x2_to_h2(
                            b3_act_ungated(
                                g_acc[ni * 4 + 2] * sg0,
                                self.activation,
                                self.clamp_scale,
                            ),
                            b3_act_ungated(
                                g_acc[ni * 4 + 3] * sg1,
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
                while rr < t_cnt_ep:
                    srow = Int64(t_off_ep + rr)
                    col = lane << Int32(2)
                    p0, p1 = b3_ld_shared_v2_u32(
                        s_a + Uint32((rr * Int32(128) + col) * Int32(2))
                    )
                    v0, v1 = b3_unpack_h2_to_f32x2(p0)
                    v2, v3 = b3_unpack_h2_to_f32x2(p1)
                    col_abs = (n128_ep << Int32(7)) + col
                    if cutlass.const_expr(self.apply_h128):
                        if cutlass.const_expr((self.inter % 128) == 0):
                            v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                        else:
                            v0, v1, v2, v3 = b3_had128_or_64_warp4(
                                v0,
                                v1,
                                v2,
                                v3,
                                lane,
                                ((n128_ep << Int32(7)) + Int32(128))
                                <= Int32(self.inter),
                            )
                    v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                    bmax = b3_fmax_f32(
                        b3_fmax_f32(b3_fabs_f32(v0), b3_fabs_f32(v1)),
                        b3_fmax_f32(b3_fabs_f32(v2), b3_fabs_f32(v3)),
                    )
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 1))
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 2))
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 4))
                    ue, inv_s = b3_pow2_ceil_ue8m0(bmax)
                    if cutlass.const_expr((self.inter % 128) == 0) or col_abs < Int32(
                        self.inter
                    ):
                        b3_st_global_u32(
                            ia_i64 + srow * Int64(self.inter) + Int64(col_abs),
                            b3_f32x4_to_e4m3x4(v0, v1, v2, v3, inv_s),
                        )
                        if (lane & Int32(7)) == Int32(0):
                            b3_st_global_u8(
                                isf_i64
                                + srow * Int64(self.inter // 32)
                                + Int64((n128_ep << Int32(2)) + (lane >> Int32(3))),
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
    tile_layout: cutlass.Constexpr[str] = "n16k128",
    n_n32_max: cutlass.Constexpr[int] = 0,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
):
    n_k128 = Int32(hidden // 128)
    r_hi, r_lo, lo_off, lo_sfb, _ = dual2_plane_params(int(rate), str(tile_layout))
    is_d2 = is_dual2_rate(int(rate))
    s_lut_lo = s_pair + Uint32(lut_entries)
    if cutlass.const_expr(str(tile_layout) == "hyb_n32k64"):
        n_k128_c = Int32((hidden + 127) // 128)
        n_k64 = Int32((hidden + 63) // 64)
        n_k32 = Int32(hidden // 32)
        sb64 = Int64(N32K64_RATE_SB_BYTES[int(rate)])
        k_step_hi = N32K64_RATE_KSTEP[r_hi]
        bb_hi = 16 if (k_step_hi & 1) != 0 else 0
        k_step_lo = N32K64_RATE_KSTEP[r_lo]
        bb_lo = 16 if (k_step_lo & 1) != 0 else 0
        n32_0 = w_n16_0 >> Int32(1)
        exact_k128 = (int(hidden) % 128) == 0
        valid_n = (
            (n32_0 < Int32(n_n32_max))
            if cutlass.const_expr(int(n_n32_max) > 0)
            else (n32_0 >= Int32(0))
        )
        n_words = N32K64_RATE_SB_BYTES[r_hi] // 128
        row_base_8w = w1_base_e + Int64(n32_0) * Int64(n_k64) * sb64
        cur_raw_8w = cute.make_rmem_tensor((n_words,), Uint32)
        if cutlass.const_expr(exact_k128 and (not is_d2)):
            if valid_n:
                r0_init = bvt_ldg_n32k64_raw(
                    row_base_8w, lane, r_hi, l2_policy, use_noalloc, False
                )
                for wi in cutlass.range_constexpr(n_words):
                    cur_raw_8w[wi] = r0_init[wi]
        stg = Int32(0)
        k128 = Int32(0)
        while k128 < n_k128_c:
            nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
            if k128 + Int32(1) < n_k128_c:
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
            if k128 + Int32(1) < n_k128_c:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            cute.arch.sync_threads()
            sfa4 = b3_ld_shared_u32(
                s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
            )
            if cutlass.const_expr(exact_k128 and (not is_d2)):
                if valid_n:
                    k64_0 = k128 << Int32(1)
                    sl0_a, sl0_b = bvt_halo_n32k64_const(
                        tuple(cur_raw_8w[wi] for wi in range(n_words)), lane, r_hi
                    )
                    raw1 = bvt_ldg_n32k64_raw(
                        row_base_8w + Int64(k64_0 + Int32(1)) * sb64,
                        lane,
                        r_hi,
                        l2_policy,
                        use_noalloc,
                        False,
                    )
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(0) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        0,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        1,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        2,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        3,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4,
                    )
                    for ii in cutlass.range_constexpr(16):
                        acc[ii] = out_d[ii]
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(2) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4 >> Uint32(8),
                    )
                    for ii in cutlass.range_constexpr(16):
                        acc[ii] = out_d[ii]
                    # half=1: issue k128+1 (k64_0+2) into dead cur_raw_8w regs immediately after halo(raw1)!
                    sl1_a, sl1_b = bvt_halo_n32k64_const(raw1, lane, r_hi)
                    if k128 + Int32(1) < n_k128_c:
                        r_nxt_8w = bvt_ldg_n32k64_raw(
                            row_base_8w + Int64(k64_0 + Int32(2)) * sb64,
                            lane,
                            r_hi,
                            l2_policy,
                            use_noalloc,
                            False,
                        )
                        for wi in cutlass.range_constexpr(n_words):
                            cur_raw_8w[wi] = r_nxt_8w[wi]
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(4) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        0,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        1,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        2,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        3,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4 >> Uint32(16),
                    )
                    for ii in cutlass.range_constexpr(16):
                        acc[ii] = out_d[ii]
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(6) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4 >> Uint32(24),
                    )
                    for ii in cutlass.range_constexpr(16):
                        acc[ii] = out_d[ii]
            else:
                for half in cutlass.range_constexpr(2):
                    k64 = (k128 << Int32(1)) + Int32(half)
                    if k64 < n_k64 and valid_n:
                        tp = (
                            w1_base_e
                            + (Int64(n32_0) * Int64(n_k64) + Int64(k64)) * sb64
                        )
                        sl_a, sl_b = bvt_load_n32k64_const(
                            tp, lane, r_hi, l2_policy, use_noalloc, False
                        )
                        ks0 = half * 2
                        a0, a1, a2, a3 = b3_ldmatrix_x4(
                            s_a
                            + Uint32(
                                (stg * Int32(16 * 128))
                                + (ld_r * Int32(128))
                                + (((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                            )
                        )
                        b00, b01 = bvt_unpack_n32k64_qmma_ni(
                            sl_a,
                            s_pair,
                            0,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b10, b11 = bvt_unpack_n32k64_qmma_ni(
                            sl_a,
                            s_pair,
                            1,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b20, b21 = bvt_unpack_n32k64_qmma_ni(
                            sl_a,
                            s_pair,
                            2,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b30, b31 = bvt_unpack_n32k64_qmma_ni(
                            sl_a,
                            s_pair,
                            3,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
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
                            sfa4 >> Uint32(ks0 * 8),
                        )
                        for ii in cutlass.range_constexpr(16):
                            acc[ii] = out_d[ii]
                        ks1 = half * 2 + 1
                        k32_b = (k64 << Int32(1)) + Int32(1)
                        if k32_b < n_k32:
                            a0, a1, a2, a3 = b3_ldmatrix_x4(
                                s_a
                                + Uint32(
                                    (stg * Int32(16 * 128))
                                    + (ld_r * Int32(128))
                                    + (
                                        ((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz)
                                        << Int32(4)
                                    )
                                )
                            )
                            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                sl_b,
                                s_pair,
                                0,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                sl_b,
                                s_pair,
                                1,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                sl_b,
                                s_pair,
                                2,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                sl_b,
                                s_pair,
                                3,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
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
                                sfa4 >> Uint32(ks1 * 8),
                            )
                            for ii in cutlass.range_constexpr(16):
                                acc[ii] = out_d[ii]
                        if cutlass.const_expr(is_d2):
                            sl_la, sl_lb = bvt_load_n32k64_const(
                                tp + Int64(lo_off),
                                lane,
                                r_lo,
                                l2_policy,
                                use_noalloc,
                                False,
                            )
                            a0, a1, a2, a3 = b3_ldmatrix_x4(
                                s_a
                                + Uint32(
                                    (stg * Int32(16 * 128))
                                    + (ld_r * Int32(128))
                                    + (
                                        ((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz)
                                        << Int32(4)
                                    )
                                )
                            )
                            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                sl_la,
                                s_lut_lo,
                                0,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                sl_la,
                                s_lut_lo,
                                1,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                sl_la,
                                s_lut_lo,
                                2,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                sl_la,
                                s_lut_lo,
                                3,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            out_d = b33_mma_4x_e4m3_sfb_const(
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
                                sfa4 >> Uint32(ks0 * 8),
                                lo_sfb,
                            )
                            for ii in cutlass.range_constexpr(16):
                                acc[ii] = out_d[ii]
                            if k32_b < n_k32:
                                a0, a1, a2, a3 = b3_ldmatrix_x4(
                                    s_a
                                    + Uint32(
                                        (stg * Int32(16 * 128))
                                        + (ld_r * Int32(128))
                                        + (
                                            ((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz)
                                            << Int32(4)
                                        )
                                    )
                                )
                                b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                    sl_lb,
                                    s_lut_lo,
                                    0,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                    sl_lb,
                                    s_lut_lo,
                                    1,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                    sl_lb,
                                    s_lut_lo,
                                    2,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                    sl_lb,
                                    s_lut_lo,
                                    3,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                out_d = b33_mma_4x_e4m3_sfb_const(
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
                                    sfa4 >> Uint32(ks1 * 8),
                                    lo_sfb,
                                )
                                for ii in cutlass.range_constexpr(16):
                                    acc[ii] = out_d[ii]
            stg = nxt
            k128 = k128 + Int32(1)
        return
    if cutlass.const_expr(str(tile_layout) == "hyb_4x32"):
        n_k32 = Int32(hidden // 32)
        sb32 = Int64(HYB4X32_RATE_SB32_BYTES[int(rate)])
        r_in_8 = lane >> Int32(2)
        t4 = lane & Int32(3)
        ring_hi_off = Int64(r_in_8) * Int64(8 * P8K_RATE_KSTEP[r_hi])
        ring_lo_off = Int64(lo_off) + Int64(r_in_8) * Int64(8 * P8K_RATE_KSTEP[r_lo])
        n32_0 = w_n16_0 >> Int32(1)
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
            if k128 + Int32(1) < n_k128:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            cute.arch.sync_threads()
            sfa4 = b3_ld_shared_u32(
                s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
            )
            for ks in cutlass.range_constexpr(4):
                k32 = (k128 << Int32(2)) + Int32(ks)
                a_addr = s_a + Uint32(
                    (stg * Int32(16 * 128))
                    + (ld_r * Int32(128))
                    + (((Int32(ks * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                )
                a0, a1, a2, a3 = b3_ldmatrix_x4(a_addr)
                sfa = sfa4 >> Uint32(ks * 8)
                tp = w1_base_e + (Int64(n32_0) * Int64(n_k32) + Int64(k32)) * sb32
                sl = bvt_load_slice_4x32_const(
                    tp + ring_hi_off, t4, r_hi, l2_policy, use_noalloc
                )
                b00, b01 = bvt_unpack_4x32_qmma_ni(
                    sl, s_pair, 0, r_hi, lut_entries, sign_xor_mode
                )
                b10, b11 = bvt_unpack_4x32_qmma_ni(
                    sl, s_pair, 1, r_hi, lut_entries, sign_xor_mode
                )
                b20, b21 = bvt_unpack_4x32_qmma_ni(
                    sl, s_pair, 2, r_hi, lut_entries, sign_xor_mode
                )
                b30, b31 = bvt_unpack_4x32_qmma_ni(
                    sl, s_pair, 3, r_hi, lut_entries, sign_xor_mode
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
                if cutlass.const_expr(is_d2):
                    sl_lo = bvt_load_slice_4x32_const(
                        tp + ring_lo_off, t4, r_lo, l2_policy, use_noalloc
                    )
                    b00, b01 = bvt_unpack_4x32_qmma_ni(
                        sl_lo, s_lut_lo, 0, r_lo, lut_entries, sign_xor_mode
                    )
                    b10, b11 = bvt_unpack_4x32_qmma_ni(
                        sl_lo, s_lut_lo, 1, r_lo, lut_entries, sign_xor_mode
                    )
                    b20, b21 = bvt_unpack_4x32_qmma_ni(
                        sl_lo, s_lut_lo, 2, r_lo, lut_entries, sign_xor_mode
                    )
                    b30, b31 = bvt_unpack_4x32_qmma_ni(
                        sl_lo, s_lut_lo, 3, r_lo, lut_entries, sign_xor_mode
                    )
                    out_d = b33_mma_4x_e4m3_sfb_const(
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
                        lo_sfb,
                    )
                    for ii in cutlass.range_constexpr(16):
                        acc[ii] = out_d[ii]
            stg = nxt
            k128 = k128 + Int32(1)
        return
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
        r0 = bvt_load_raw_const(addr0, lane, r_hi, l2_policy, use_noalloc)
        r1 = bvt_load_raw_const(addr1, lane, r_hi, l2_policy, use_noalloc)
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
            wp0, wp1 = bvt_extract_ks_pair8k_const(r0, ks, r_hi, sign_xor_mode)
            wp2, wp3 = bvt_extract_ks_pair8k_const(r1, ks, r_hi, sign_xor_mode)
            b00, b01 = bvt_unpack_qmma_pair8k(
                wp0, s_pair, r_hi, lut_entries, sign_xor_mode
            )
            b10, b11 = bvt_unpack_qmma_pair8k(
                wp1, s_pair, r_hi, lut_entries, sign_xor_mode
            )
            b20, b21 = bvt_unpack_qmma_pair8k(
                wp2, s_pair, r_hi, lut_entries, sign_xor_mode
            )
            b30, b31 = bvt_unpack_qmma_pair8k(
                wp3, s_pair, r_hi, lut_entries, sign_xor_mode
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
        if cutlass.const_expr(is_d2):
            r0_lo = bvt_load_raw_const(
                addr0 + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc
            )
            r1_lo = bvt_load_raw_const(
                addr1 + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc
            )
            for ks in cutlass.range_constexpr(4):
                a_addr = s_a + Uint32(
                    (stg * Int32(16 * 128))
                    + (ld_r * Int32(128))
                    + (((Int32(ks * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                )
                a0, a1, a2, a3 = b3_ldmatrix_x4(a_addr)
                sfa = sfa4 >> Uint32(ks * 8)
                wp0, wp1 = bvt_extract_ks_pair8k_const(r0_lo, ks, r_lo, sign_xor_mode)
                wp2, wp3 = bvt_extract_ks_pair8k_const(r1_lo, ks, r_lo, sign_xor_mode)
                b00, b01 = bvt_unpack_qmma_pair8k(
                    wp0, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                b10, b11 = bvt_unpack_qmma_pair8k(
                    wp1, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                b20, b21 = bvt_unpack_qmma_pair8k(
                    wp2, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                b30, b31 = bvt_unpack_qmma_pair8k(
                    wp3, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                out_d = b33_mma_4x_e4m3_sfb_const(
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
                    lo_sfb,
                )
                for ii in cutlass.range_constexpr(16):
                    acc[ii] = out_d[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class BvtM16W1Fused8WarpKernel:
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
        tile_layout: str = "n16k128",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 128,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
        allow_dual2: bool | None = None,
        allow_dual2_hi: bool | None = None,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.apply_h128 = bool(apply_h128)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.tile_layout = str(tile_layout)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.allow_dual2, self.allow_dual2_hi = _resolve_allow_dual2(
            self.tile_layout,
            self.sign_xor_mode,
            self.lut_entries,
            allow_dual2,
            allow_dual2_hi,
        )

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
            bvt_load_codebook_smem_v4_n(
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
        l2_policy = (
            Uint64(0)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64")
            else create_l2_evict_first_policy()
        )

        n_n128 = Int32((self.inter + 127) // 128)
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
                        bvt_load_codebook_smem_v4_n(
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
                n32_loc = (n128_i << Int32(2)) + w_loc
                w_n16_0 = (
                    (
                        n128_i * Int32(8)
                        + w_loc * Int32(2)
                        + (Int32(self.inter // 16) if is_up != Int32(0) else Int32(0))
                    )
                    if (
                        cutlass.const_expr((self.inter % 128) == 0)
                        or n32_loc < Int32(self.inter // 32)
                    )
                    else Int32(-2)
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                    )
                elif rate == Int32(7):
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                    )
                else:
                    if cutlass.const_expr(self.allow_dual2):
                        if rate == Int32(8):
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
                                8,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                            )
                        elif rate == Int32(12) or cutlass.const_expr(
                            not self.allow_dual2_hi
                        ):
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
                                12,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                            )
                        elif rate == Int32(9):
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
                                9,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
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
                                10,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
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
                    c_ok = cutlass.const_expr((self.inter % 128) == 0) or (
                        ((n128_i << Int32(7)) + c) < Int32(self.inter)
                    )
                    s0 = (
                        b3_ld_nc_f16_as_f32(rs_base + Int64(c) * Int64(2))
                        if c_ok
                        else Float32(0.0)
                    )
                    s1 = (
                        b3_ld_nc_f16_as_f32(rs_base + Int64(c + Int32(1)) * Int64(2))
                        if c_ok
                        else Float32(0.0)
                    )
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
                    col_abs = (n128_i << Int32(7)) + col
                    if cutlass.const_expr(self.apply_h128):
                        if cutlass.const_expr((self.inter % 128) == 0):
                            v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                        else:
                            v0, v1, v2, v3 = b3_had128_or_64_warp4(
                                v0,
                                v1,
                                v2,
                                v3,
                                lane,
                                ((n128_i << Int32(7)) + Int32(128))
                                <= Int32(self.inter),
                            )
                    v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                    bmax = b3_fmax_f32(
                        b3_fmax_f32(b3_fabs_f32(v0), b3_fabs_f32(v1)),
                        b3_fmax_f32(b3_fabs_f32(v2), b3_fabs_f32(v3)),
                    )
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 1))
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 2))
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 4))
                    ue, inv_s = b3_pow2_ceil_ue8m0(bmax)
                    if cutlass.const_expr((self.inter % 128) == 0) or col_abs < Int32(
                        self.inter
                    ):
                        b3_st_global_u32(
                            ia_i64 + srow * Int64(self.inter) + Int64(col_abs),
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
    tile_layout: cutlass.Constexpr[str] = "n16k128",
    n_n32_max: cutlass.Constexpr[int] = 0,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
):
    n_k128 = Int32(inter // 128)
    r_hi, r_lo, lo_off, lo_sfb, _ = dual2_plane_params(int(rate), str(tile_layout))
    is_d2 = is_dual2_rate(int(rate))
    s_lut_lo = s_pair + Uint32(lut_entries)
    if cutlass.const_expr(str(tile_layout) == "hyb_n32k64"):
        n_k128_c = Int32((inter + 127) // 128)
        n_k64 = Int32((inter + 63) // 64)
        n_k32 = Int32(inter // 32)
        sb64 = Int64(N32K64_RATE_SB_BYTES[int(rate)])
        k_step_hi = N32K64_RATE_KSTEP[r_hi]
        bb_hi = 16 if (k_step_hi & 1) != 0 else 0
        k_step_lo = N32K64_RATE_KSTEP[r_lo]
        bb_lo = 16 if (k_step_lo & 1) != 0 else 0
        n32_0 = w_n16_0 >> Int32(1)
        exact_k128 = (int(inter) % 128) == 0
        valid_n = (
            (n32_0 < Int32(n_n32_max))
            if cutlass.const_expr(int(n_n32_max) > 0)
            else (n32_0 >= Int32(0))
        )
        row_base_w2 = (
            w2_base_e + Int64(n32_0) * Int64(n_k64) * sb64
            if (cutlass.const_expr(int(n_n32_max) == 0) or valid_n)
            else w2_base_e
        )
        cur_w2 = (
            bvt_ldg_n32k64_raw(row_base_w2, lane, r_hi, l2_policy, use_noalloc, False)
            if cutlass.const_expr(exact_k128 and (not is_d2))
            else ()
        )
        stg = Int32(0)
        k128 = Int32(0)
        while k128 < n_k128_c:
            nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
            if k128 + Int32(1) < n_k128_c:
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
            if k128 + Int32(1) < n_k128_c:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            cute.arch.sync_threads()
            sfa4 = b3_ld_shared_u32(
                s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
            )
            if cutlass.const_expr(exact_k128 and (not is_d2)):
                if cutlass.const_expr(int(n_n32_max) == 0) or valid_n:
                    k64_0 = k128 << Int32(1)
                    sl0_a, sl0_b = bvt_halo_n32k64_const(cur_w2, lane, r_hi)
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(0) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        0,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        1,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        2,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        3,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4,
                    )
                    for ii in cutlass.range_constexpr(16):
                        d_acc[ii] = out_d[ii]
                    # Issue k64_0+1 right after sl0_a is dead (hides across sl0_b MMAs, 0 B stack spills!)
                    raw1 = bvt_ldg_n32k64_raw(
                        row_base_w2 + Int64(k64_0 + Int32(1)) * sb64,
                        lane,
                        r_hi,
                        l2_policy,
                        use_noalloc,
                        False,
                    )
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(2) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl0_b,
                        s_pair,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4 >> Uint32(8),
                    )
                    for ii in cutlass.range_constexpr(16):
                        d_acc[ii] = out_d[ii]
                    # half=1: halo raw1 -> consume sl1_a -> issue k128+1 (k64_0+2) into dead cur_raw_w2 regs!
                    sl1_a, sl1_b = bvt_halo_n32k64_const(raw1, lane, r_hi)
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(4) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        0,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        1,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        2,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        3,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4 >> Uint32(16),
                    )
                    for ii in cutlass.range_constexpr(16):
                        d_acc[ii] = out_d[ii]
                    kn = (
                        (k64_0 + Int32(2)) if (k128 + Int32(1) < n_k128_c) else Int32(0)
                    )
                    cur_w2 = bvt_ldg_n32k64_raw(
                        row_base_w2 + Int64(kn) * sb64,
                        lane,
                        r_hi,
                        l2_policy,
                        use_noalloc,
                        False,
                    )
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(6) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    b00, b01 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_pair,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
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
                        sfa4 >> Uint32(24),
                    )
                    for ii in cutlass.range_constexpr(16):
                        d_acc[ii] = out_d[ii]
            else:
                for half in cutlass.range_constexpr(2):
                    k64 = (k128 << Int32(1)) + Int32(half)
                    if k64 < n_k64 and valid_n:
                        tp = (
                            w2_base_e
                            + (Int64(n32_0) * Int64(n_k64) + Int64(k64)) * sb64
                        )
                        sl_a, sl_b = bvt_load_n32k64_const(
                            tp, lane, r_hi, l2_policy, use_noalloc, False
                        )
                        ks0 = half * 2
                        a0, a1, a2, a3 = b3_ldmatrix_x4(
                            s_a
                            + Uint32(
                                (stg * Int32(16 * 128))
                                + (ld_r * Int32(128))
                                + (((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                            )
                        )
                        b00, b01 = bvt_unpack_n32k64_qmma_ni(
                            sl_a,
                            s_pair,
                            0,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b10, b11 = bvt_unpack_n32k64_qmma_ni(
                            sl_a,
                            s_pair,
                            1,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b20, b21 = bvt_unpack_n32k64_qmma_ni(
                            sl_a,
                            s_pair,
                            2,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b30, b31 = bvt_unpack_n32k64_qmma_ni(
                            sl_a,
                            s_pair,
                            3,
                            r_hi,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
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
                            sfa4 >> Uint32(ks0 * 8),
                        )
                        for ii in cutlass.range_constexpr(16):
                            d_acc[ii] = out_d[ii]
                        ks1 = half * 2 + 1
                        k32_b = (k64 << Int32(1)) + Int32(1)
                        if k32_b < n_k32:
                            a0, a1, a2, a3 = b3_ldmatrix_x4(
                                s_a
                                + Uint32(
                                    (stg * Int32(16 * 128))
                                    + (ld_r * Int32(128))
                                    + (
                                        ((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz)
                                        << Int32(4)
                                    )
                                )
                            )
                            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                sl_b,
                                s_pair,
                                0,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                sl_b,
                                s_pair,
                                1,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                sl_b,
                                s_pair,
                                2,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                sl_b,
                                s_pair,
                                3,
                                r_hi,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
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
                                sfa4 >> Uint32(ks1 * 8),
                            )
                            for ii in cutlass.range_constexpr(16):
                                d_acc[ii] = out_d[ii]
                        if cutlass.const_expr(is_d2):
                            sl_la, sl_lb = bvt_load_n32k64_const(
                                tp + Int64(lo_off),
                                lane,
                                r_lo,
                                l2_policy,
                                use_noalloc,
                                False,
                            )
                            a0, a1, a2, a3 = b3_ldmatrix_x4(
                                s_a
                                + Uint32(
                                    (stg * Int32(16 * 128))
                                    + (ld_r * Int32(128))
                                    + (
                                        ((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz)
                                        << Int32(4)
                                    )
                                )
                            )
                            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                sl_la,
                                s_lut_lo,
                                0,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                sl_la,
                                s_lut_lo,
                                1,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                sl_la,
                                s_lut_lo,
                                2,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                sl_la,
                                s_lut_lo,
                                3,
                                r_lo,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            out_d = b33_mma_4x_e4m3_sfb_const(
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
                                sfa4 >> Uint32(ks0 * 8),
                                lo_sfb,
                            )
                            for ii in cutlass.range_constexpr(16):
                                d_acc[ii] = out_d[ii]
                            if k32_b < n_k32:
                                a0, a1, a2, a3 = b3_ldmatrix_x4(
                                    s_a
                                    + Uint32(
                                        (stg * Int32(16 * 128))
                                        + (ld_r * Int32(128))
                                        + (
                                            ((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz)
                                            << Int32(4)
                                        )
                                    )
                                )
                                b00, b01 = bvt_unpack_n32k64_qmma_ni(
                                    sl_lb,
                                    s_lut_lo,
                                    0,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b10, b11 = bvt_unpack_n32k64_qmma_ni(
                                    sl_lb,
                                    s_lut_lo,
                                    1,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b20, b21 = bvt_unpack_n32k64_qmma_ni(
                                    sl_lb,
                                    s_lut_lo,
                                    2,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                b30, b31 = bvt_unpack_n32k64_qmma_ni(
                                    sl_lb,
                                    s_lut_lo,
                                    3,
                                    r_lo,
                                    bb_lo,
                                    lut_entries,
                                    sign_xor_mode,
                                    rate_s_bits_packed=rate_s_bits_packed,
                                )
                                out_d = b33_mma_4x_e4m3_sfb_const(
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
                                    sfa4 >> Uint32(ks1 * 8),
                                    lo_sfb,
                                )
                                for ii in cutlass.range_constexpr(16):
                                    d_acc[ii] = out_d[ii]
            stg = nxt
            k128 = k128 + Int32(1)
        return
    if cutlass.const_expr(str(tile_layout) == "hyb_4x32"):
        n_k32 = Int32(inter // 32)
        sb32 = Int64(HYB4X32_RATE_SB32_BYTES[int(rate)])
        r_in_8 = lane >> Int32(2)
        t4 = lane & Int32(3)
        ring_hi_off = Int64(r_in_8) * Int64(8 * P8K_RATE_KSTEP[r_hi])
        ring_lo_off = Int64(lo_off) + Int64(r_in_8) * Int64(8 * P8K_RATE_KSTEP[r_lo])
        n32_0 = w_n16_0 >> Int32(1)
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
            if k128 + Int32(1) < n_k128:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            cute.arch.sync_threads()
            sfa4 = b3_ld_shared_u32(
                s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
            )
            for ks in cutlass.range_constexpr(4):
                k32 = (k128 << Int32(2)) + Int32(ks)
                a_addr = s_a + Uint32(
                    (stg * Int32(16 * 128))
                    + (ld_r * Int32(128))
                    + (((Int32(ks * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                )
                a0, a1, a2, a3 = b3_ldmatrix_x4(a_addr)
                sfa = sfa4 >> Uint32(ks * 8)
                tp = w2_base_e + (Int64(n32_0) * Int64(n_k32) + Int64(k32)) * sb32
                sl = bvt_load_slice_4x32_const(
                    tp + ring_hi_off, t4, r_hi, l2_policy, use_noalloc
                )
                b00, b01 = bvt_unpack_4x32_qmma_ni(
                    sl, s_pair, 0, r_hi, lut_entries, sign_xor_mode
                )
                b10, b11 = bvt_unpack_4x32_qmma_ni(
                    sl, s_pair, 1, r_hi, lut_entries, sign_xor_mode
                )
                b20, b21 = bvt_unpack_4x32_qmma_ni(
                    sl, s_pair, 2, r_hi, lut_entries, sign_xor_mode
                )
                b30, b31 = bvt_unpack_4x32_qmma_ni(
                    sl, s_pair, 3, r_hi, lut_entries, sign_xor_mode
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
                if cutlass.const_expr(is_d2):
                    sl_lo = bvt_load_slice_4x32_const(
                        tp + ring_lo_off, t4, r_lo, l2_policy, use_noalloc
                    )
                    b00, b01 = bvt_unpack_4x32_qmma_ni(
                        sl_lo, s_lut_lo, 0, r_lo, lut_entries, sign_xor_mode
                    )
                    b10, b11 = bvt_unpack_4x32_qmma_ni(
                        sl_lo, s_lut_lo, 1, r_lo, lut_entries, sign_xor_mode
                    )
                    b20, b21 = bvt_unpack_4x32_qmma_ni(
                        sl_lo, s_lut_lo, 2, r_lo, lut_entries, sign_xor_mode
                    )
                    b30, b31 = bvt_unpack_4x32_qmma_ni(
                        sl_lo, s_lut_lo, 3, r_lo, lut_entries, sign_xor_mode
                    )
                    out_d = b33_mma_4x_e4m3_sfb_const(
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
                        lo_sfb,
                    )
                    for ii in cutlass.range_constexpr(16):
                        d_acc[ii] = out_d[ii]
            stg = nxt
            k128 = k128 + Int32(1)
        return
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
        r0 = bvt_load_raw_const(addr0, lane, r_hi, l2_policy, use_noalloc)
        r1 = bvt_load_raw_const(addr1, lane, r_hi, l2_policy, use_noalloc)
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
            wp0, wp1 = bvt_extract_ks_pair8k_const(r0, ks, r_hi, sign_xor_mode)
            wp2, wp3 = bvt_extract_ks_pair8k_const(r1, ks, r_hi, sign_xor_mode)
            b00, b01 = bvt_unpack_qmma_pair8k(
                wp0, s_pair, r_hi, lut_entries, sign_xor_mode
            )
            b10, b11 = bvt_unpack_qmma_pair8k(
                wp1, s_pair, r_hi, lut_entries, sign_xor_mode
            )
            b20, b21 = bvt_unpack_qmma_pair8k(
                wp2, s_pair, r_hi, lut_entries, sign_xor_mode
            )
            b30, b31 = bvt_unpack_qmma_pair8k(
                wp3, s_pair, r_hi, lut_entries, sign_xor_mode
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
        if cutlass.const_expr(is_d2):
            r0_lo = bvt_load_raw_const(
                addr0 + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc
            )
            r1_lo = bvt_load_raw_const(
                addr1 + Int64(lo_off), lane, r_lo, l2_policy, use_noalloc
            )
            for ks in cutlass.range_constexpr(4):
                a_addr = s_a + Uint32(
                    (stg * Int32(16 * 128))
                    + (ld_r * Int32(128))
                    + (((Int32(ks * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                )
                a0, a1, a2, a3 = b3_ldmatrix_x4(a_addr)
                sfa = sfa4 >> Uint32(ks * 8)
                wp0, wp1 = bvt_extract_ks_pair8k_const(r0_lo, ks, r_lo, sign_xor_mode)
                wp2, wp3 = bvt_extract_ks_pair8k_const(r1_lo, ks, r_lo, sign_xor_mode)
                b00, b01 = bvt_unpack_qmma_pair8k(
                    wp0, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                b10, b11 = bvt_unpack_qmma_pair8k(
                    wp1, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                b20, b21 = bvt_unpack_qmma_pair8k(
                    wp2, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                b30, b31 = bvt_unpack_qmma_pair8k(
                    wp3, s_lut_lo, r_lo, lut_entries, sign_xor_mode
                )
                out_d = b33_mma_4x_e4m3_sfb_const(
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
                    lo_sfb,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class BvtM16W2Kernel:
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
        tile_layout: str = "n16k128",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 96,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
        allow_dual2: bool | None = None,
        allow_dual2_hi: bool | None = None,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.out_is_fp16 = bool(out_is_fp16)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.tile_layout = str(tile_layout)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.allow_dual2, self.allow_dual2_hi = _resolve_allow_dual2(
            self.tile_layout,
            self.sign_xor_mode,
            self.lut_entries,
            allow_dual2,
            allow_dual2_hi,
        )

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
            bvt_load_codebook_smem_v4_n(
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
        l2_policy = (
            Uint64(0)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64")
            else create_l2_evict_first_policy()
        )

        n_n128 = Int32((self.hidden + 127) // 128)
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
                        bvt_load_codebook_smem_v4_n(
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                    )
                elif rate == Int32(7):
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
                        self.tile_layout,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                    )
                else:
                    if cutlass.const_expr(self.allow_dual2):
                        if rate == Int32(8):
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
                                8,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                            )
                        elif rate == Int32(12) or cutlass.const_expr(
                            not self.allow_dual2_hi
                        ):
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
                                12,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                            )
                        elif rate == Int32(9):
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
                                9,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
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
                                10,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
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
