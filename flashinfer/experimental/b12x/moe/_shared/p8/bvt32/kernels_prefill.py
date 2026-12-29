# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 BVT v3.2 Warp-Specialized Prefill Kernels (Regime 2: M > 128).

Implements:
  - Bvt32WsFc1M128SiluKernel (12 warps = 4P + 8C, adaptive M64/M128, 42.3 KiB SMEM, 0 spills)
  - Bvt32WsFc2M128Kernel     (6 warps = 2P + 4C / 4P + 2C, 2 CTAs/SM, 34.1 KiB SMEM, 0 spills)

Both support rates 0..7 (BVT v3.1 bit-identical) AND rate 8 (BVT v3.2 R400_DUAL2
W_hi + 0.25*W_lo via sfb=127 on stg=0 + sfb=125 on stg=1 with 0 B extra SMEM!).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics.memory import shared_ptr_to_u32
from b12x.moe._shared.p8.bvt32.ops import (
    BVT3_PAL0_LO_N0,
    BVT3_PAL0_LO_N4,
    BVT3_PAL1_LO_N0,
    BVT3_PAL1_LO_N4,
    BVT3_RATE_SB_BYTES,
    RATE_200,
    RATE_400_DUAL2,
    b3_atomic_add_global_i32,
    b3_bar_arrive,
    b3_bar_sync,
    b3_clamp10,
    b3_cp_async_16b_cg,
    b3_cp_async_16b_cg_zfill0,
    b3_cp_async_commit,
    b3_cp_async_wait,
    b3_f32x4_to_e4m3x4,
    b3_fabs_f32,
    b3_fmax_f32,
    b3_had128_warp4,
    b3_k32_perm_warp4,
    b3_ld_nc_f16_as_f32,
    b3_ld_nc_i32,
    b3_ld_nc_i64,
    b3_ld_nc_u8,
    b3_ld_shared_i32,
    b3_ld_shared_i64,
    b3_ld_shared_u32,
    b3_ld_shared_u8,
    b3_ld_shared_v2_u32,
    b3_ldmatrix_x4,
    b3_mma_4x_sfb_const,
    b3_pack_f32x2_to_h2,
    b3_pin_r,
    b3_pow2_ceil_ue8m0,
    b3_presplit_to_qmma,
    b3_shfl_xor_f32,
    b3_silu_cap10,
    b3_st_global_u32,
    b3_st_global_u8,
    b3_st_global_v2_u32,
    b3_st_shared_i32,
    b3_st_shared_i64,
    b3_st_shared_u32,
    b3_st_shared_u8,
    b3_swiglu_cap10,
    b3_unpack_h2_to_f32x2,
    b3_warp_sched_fence,
    bvt3_extract_ks_const,
    bvt3_load_lane_const,
    bvt3_load_raw_const,
    bvt3_unpack_presplit_const,
)


# =============================================================================
# 1. FC1 Warp-Specialized 4P+8C (384T) Adaptive M64/M128 + Fused SwiGLU/H128/MXFP8
# =============================================================================


@cute.jit
def _fc1_stage_a_4p(
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    ptid: Int32,
    a_stg: Int32,
    k64: Int32,
    is_m64: Int32,
    hidden: cutlass.Constexpr[int],
):
    n_k32 = Int32(hidden // 32)
    a_stg_base = s_a + Uint32(a_stg * Int32(128 * 64))
    sfa_stg_base = s_sfa + Uint32(a_stg * Int32(128 * 2))
    if is_m64 != Int32(0):
        r = ptid >> Int32(1)
        c_h = (ptid & Int32(1)) << Int32(1)
        swz = r & Int32(3)
        tok = b3_ld_shared_i32(s_tok + Uint32(r << Int32(2)))
        if tok >= Int32(0):
            a_src = packed_a_i64 + Int64(tok) * Int64(hidden) + Int64(k64 << Int32(6))
            b3_cp_async_16b_cg(
                a_stg_base
                + Uint32((r << Int32(6)) + (((c_h + Int32(0)) ^ swz) << Int32(4))),
                a_src + Int64((c_h + Int32(0)) << Int32(4)),
            )
            b3_cp_async_16b_cg(
                a_stg_base
                + Uint32((r << Int32(6)) + (((c_h + Int32(1)) ^ swz) << Int32(4))),
                a_src + Int64((c_h + Int32(1)) << Int32(4)),
            )
            if (ptid & Int32(1)) == Int32(0):
                sfp = (
                    scale_flat_i64 + Int64(tok) * Int64(n_k32) + Int64(k64 << Int32(1))
                )
                b3_st_shared_u8(
                    sfa_stg_base + Uint32(r * Int32(2) + Int32(0)), b3_ld_nc_u8(sfp)
                )
                b3_st_shared_u8(
                    sfa_stg_base + Uint32(r * Int32(2) + Int32(1)),
                    b3_ld_nc_u8(sfp + Int64(1)),
                )
        else:
            b3_cp_async_16b_cg_zfill0(
                a_stg_base
                + Uint32((r << Int32(6)) + (((c_h + Int32(0)) ^ swz) << Int32(4))),
                packed_a_i64,
            )
            b3_cp_async_16b_cg_zfill0(
                a_stg_base
                + Uint32((r << Int32(6)) + (((c_h + Int32(1)) ^ swz) << Int32(4))),
                packed_a_i64,
            )
            if (ptid & Int32(1)) == Int32(0):
                b3_st_shared_u8(
                    sfa_stg_base + Uint32(r * Int32(2) + Int32(0)), Uint32(127)
                )
                b3_st_shared_u8(
                    sfa_stg_base + Uint32(r * Int32(2) + Int32(1)), Uint32(127)
                )
    else:
        tok = b3_ld_shared_i32(s_tok + Uint32(ptid << Int32(2)))
        swz = ptid & Int32(3)
        if tok >= Int32(0):
            a_src = packed_a_i64 + Int64(tok) * Int64(hidden) + Int64(k64 << Int32(6))
            for c in cutlass.range_constexpr(4):
                b3_cp_async_16b_cg(
                    a_stg_base
                    + Uint32((ptid << Int32(6)) + ((Int32(c) ^ swz) << Int32(4))),
                    a_src + Int64(c * 16),
                )
            sfp = scale_flat_i64 + Int64(tok) * Int64(n_k32) + Int64(k64 << Int32(1))
            b3_st_shared_u8(
                sfa_stg_base + Uint32(ptid * Int32(2) + Int32(0)), b3_ld_nc_u8(sfp)
            )
            b3_st_shared_u8(
                sfa_stg_base + Uint32(ptid * Int32(2) + Int32(1)),
                b3_ld_nc_u8(sfp + Int64(1)),
            )
        else:
            for c in cutlass.range_constexpr(4):
                b3_cp_async_16b_cg_zfill0(
                    a_stg_base
                    + Uint32((ptid << Int32(6)) + ((Int32(c) ^ swz) << Int32(4))),
                    packed_a_i64,
                )
            b3_st_shared_u8(
                sfa_stg_base + Uint32(ptid * Int32(2) + Int32(0)), Uint32(127)
            )
            b3_st_shared_u8(
                sfa_stg_base + Uint32(ptid * Int32(2) + Int32(1)), Uint32(127)
            )
    b3_cp_async_commit()


@cute.jit
def _fc1_prod_loop_rate(
    w1_base_e: Int64,
    n16_g_base: Int32,
    n16_u_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    is_m64: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_bg: Uint32,
    s_bu: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
):
    n_k64 = Int32(hidden // 64)
    n_k128 = Int32(hidden // 128)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    p0_n0 = b3_pin_r(Uint32(BVT3_PAL0_LO_N0), lane)
    p1_n0 = b3_pin_r(Uint32(BVT3_PAL1_LO_N0), lane)
    p0_n4 = b3_pin_r(Uint32(BVT3_PAL0_LO_N4), lane)
    p1_n4 = b3_pin_r(Uint32(BVT3_PAL1_LO_N4), lane)
    n0 = pwarp * Int32(2)
    n1 = n0 + Int32(1)
    n8_0 = pwarp * Int32(4)

    a_cur = Int32(0)
    k128 = Int32(0)
    while k128 < n_k128:
        ag0 = (
            w1_base_e
            + (Int64(n16_g_base + n0) * Int64(n_k128) + Int64(k128)) * sb_bytes
        )
        ag1 = (
            w1_base_e
            + (Int64(n16_g_base + n1) * Int64(n_k128) + Int64(k128)) * sb_bytes
        )
        au0 = (
            w1_base_e
            + (Int64(n16_u_base + n0) * Int64(n_k128) + Int64(k128)) * sb_bytes
        )
        au1 = (
            w1_base_e
            + (Int64(n16_u_base + n1) * Int64(n_k128) + Int64(k128)) * sb_bytes
        )

        if cutlass.const_expr(int(rate) == RATE_400_DUAL2):
            # 2-plane dual R200: raw loads only (32 regs instead of 64, 0 premature scoreboard stall!)
            cg0_h = bvt3_load_raw_const(ag0, lane, RATE_200)
            cg1_h = bvt3_load_raw_const(ag1, lane, RATE_200)
            cu0_h = bvt3_load_raw_const(au0, lane, RATE_200)
            cu1_h = bvt3_load_raw_const(au1, lane, RATE_200)
            cg0_l = bvt3_load_raw_const(ag0 + Int64(512), lane, RATE_200)
            cg1_l = bvt3_load_raw_const(ag1 + Int64(512), lane, RATE_200)
            cu0_l = bvt3_load_raw_const(au0 + Int64(512), lane, RATE_200)
            cu1_l = bvt3_load_raw_const(au1 + Int64(512), lane, RATE_200)
            for kh in cutlass.range_constexpr(2):
                k64 = (k128 << Int32(1)) + Int32(kh)
                a_nxt = Int32(0) if a_cur == Int32(2) else (a_cur + Int32(1))
                # Plane 0 (hi) -> stg=0
                if k64 >= Int32(1):
                    b3_bar_sync(3, 384)
                for ksub in cutlass.range_constexpr(2):
                    ks = kh * 2 + ksub
                    b_off = Uint32(
                        ((Int32(ksub * 16) + n8_0) * Int32(32) + lane) << Int32(2)
                    )
                    g00, g01 = bvt3_extract_ks_const(cg0_h, ks, RATE_200)
                    g10, g11 = bvt3_extract_ks_const(cg1_h, ks, RATE_200)
                    u00, u01 = bvt3_extract_ks_const(cu0_h, ks, RATE_200)
                    u10, u11 = bvt3_extract_ks_const(cu1_h, ks, RATE_200)
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            g00, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            g01, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            g10, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            g11, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            u00, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            u01, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            u10, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            u11, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                b3_cp_async_wait(0)
                b3_bar_arrive(1, 384)
                # Plane 1 (lo) -> stg=1, overlap staging next k64 A into a_nxt!
                if k64 >= Int32(1):
                    b3_bar_sync(4, 384)
                if k64 + Int32(1) < n_k64:
                    _fc1_stage_a_4p(
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        ptid,
                        a_nxt,
                        k64 + Int32(1),
                        is_m64,
                        hidden,
                    )
                for ksub in cutlass.range_constexpr(2):
                    ks = kh * 2 + ksub
                    b_off = Uint32(4096) + Uint32(
                        ((Int32(ksub * 16) + n8_0) * Int32(32) + lane) << Int32(2)
                    )
                    g00, g01 = bvt3_extract_ks_const(cg0_l, ks, RATE_200)
                    g10, g11 = bvt3_extract_ks_const(cg1_l, ks, RATE_200)
                    u00, u01 = bvt3_extract_ks_const(cu0_l, ks, RATE_200)
                    u10, u11 = bvt3_extract_ks_const(cu1_l, ks, RATE_200)
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            g00, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            g01, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            g10, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            g11, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            u00, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            u01, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            u10, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            u11, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                b3_bar_arrive(2, 384)
                a_cur = a_nxt
        else:
            cg0 = bvt3_load_raw_const(ag0, lane, rate)
            cg1 = bvt3_load_raw_const(ag1, lane, rate)
            cu0 = bvt3_load_raw_const(au0, lane, rate)
            cu1 = bvt3_load_raw_const(au1, lane, rate)
            for kh in cutlass.range_constexpr(2):
                k64 = (k128 << Int32(1)) + Int32(kh)
                a_nxt = Int32(0) if a_cur == Int32(2) else (a_cur + Int32(1))
                if k64 >= Int32(2):
                    if cutlass.const_expr(kh == 0):
                        b3_bar_sync(3, 384)
                    else:
                        b3_bar_sync(4, 384)
                if k64 + Int32(1) < n_k64:
                    _fc1_stage_a_4p(
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        ptid,
                        a_nxt,
                        k64 + Int32(1),
                        is_m64,
                        hidden,
                    )
                stg_off = Uint32(kh * 4096)
                for ksub in cutlass.range_constexpr(2):
                    ks = kh * 2 + ksub
                    b_off = stg_off + Uint32(
                        ((Int32(ksub * 16) + n8_0) * Int32(32) + lane) << Int32(2)
                    )
                    g00, g01 = bvt3_extract_ks_const(cg0, ks, rate)
                    g10, g11 = bvt3_extract_ks_const(cg1, ks, rate)
                    u00, u01 = bvt3_extract_ks_const(cu0, ks, rate)
                    u10, u11 = bvt3_extract_ks_const(cu1, ks, rate)
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            g00, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            g01, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            g10, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_bg + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            g11, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            u00, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            u01, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            u10, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_bu + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            u11, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                if k64 + Int32(1) < n_k64:
                    b3_cp_async_wait(1)
                else:
                    b3_cp_async_wait(0)
                if cutlass.const_expr(kh == 0):
                    b3_bar_arrive(1, 384)
                else:
                    b3_bar_arrive(2, 384)
                a_cur = a_nxt
        k128 = k128 + Int32(1)


@cute.jit
def _fc1_cons_ksub_4m(
    acc,
    s_a: Uint32,
    s_sfa: Uint32,
    s_b_plane: Uint32,
    a_cur: Int32,
    stg: Int32,
    ksub: cutlass.Constexpr[int],
    m_base: Int32,
    n8_base: Int32,
    lane: Int32,
    ld_r_loc: Int32,
    ld_c_hi: Int32,
    sfa_off: Int32,
    sfb_const: cutlass.Constexpr[int],
):
    b_off = Uint32(
        (stg * Int32(1024) + Int32(ksub * 16) * Int32(32) + n8_base * Int32(32) + lane)
        << Int32(2)
    )
    b00, b01 = b3_presplit_to_qmma(
        b3_ld_shared_u32(s_b_plane + b_off + Uint32(0 * 128))
    )
    b10, b11 = b3_presplit_to_qmma(
        b3_ld_shared_u32(s_b_plane + b_off + Uint32(1 * 128))
    )
    b20, b21 = b3_presplit_to_qmma(
        b3_ld_shared_u32(s_b_plane + b_off + Uint32(2 * 128))
    )
    b30, b31 = b3_presplit_to_qmma(
        b3_ld_shared_u32(s_b_plane + b_off + Uint32(3 * 128))
    )
    a_stg_base = s_a + Uint32(a_cur * Int32(128 * 64))
    sfa_stg_base = s_sfa + Uint32(a_cur * Int32(128 * 2))
    c0_base = Int32(ksub * 2)
    for mi in cutlass.range_constexpr(4):
        mr = m_base + Int32(mi * 16)
        ld_row = mr + ld_r_loc
        a0, a1, a2, a3 = b3_ldmatrix_x4(
            a_stg_base
            + Uint32(
                (ld_row << Int32(6))
                + (((c0_base + ld_c_hi) ^ (ld_row & Int32(3))) << Int32(4))
            )
        )
        sfa = b3_ld_shared_u8(
            sfa_stg_base + Uint32((mr + sfa_off) * Int32(2) + Int32(ksub))
        )
        o = mi * 16
        res = b3_mma_4x_sfb_const(
            acc[o + 0],
            acc[o + 1],
            acc[o + 2],
            acc[o + 3],
            acc[o + 4],
            acc[o + 5],
            acc[o + 6],
            acc[o + 7],
            acc[o + 8],
            acc[o + 9],
            acc[o + 10],
            acc[o + 11],
            acc[o + 12],
            acc[o + 13],
            acc[o + 14],
            acc[o + 15],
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
            sfb_const,
        )
        for ii in cutlass.range_constexpr(16):
            acc[o + ii] = res[ii]
        b3_warp_sched_fence()


class Bvt32WsFc1M128SiluKernel:
    max_rregcount = 168

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        apply_h128: bool = True,
        grid_ctas: int = 188,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.apply_h128 = bool(apply_h128)
        self.grid_ctas = int(grid_ctas)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        d_inter_sf_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            w1_scales_ptr,
            packed_a_ptr,
            scale_flat_ptr,
            d_sorted_tok_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            d_inter_a_ptr,
            d_inter_sf_ptr,
        ).launch(grid=(self.grid_ctas, 1, 1), block=(384, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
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
        # SMEM: A[3][128][64]=24576 + SFA[3][128][2]=768 + Bg[2][2][16][32]=8192 + Bu=8192 -> 41728B (10432 u32)
        # + s_tok[128] (512B) + s_meta[8] (32B) + s_eoff (8B) = 42280B < 48 KiB!
        smem = cute.arch.alloc_smem(Uint32, 10432 + 128 + 12, alignment=16)
        s_a = shared_ptr_to_u32(smem)
        s_sfa = s_a + Uint32(24576)
        s_bg = s_sfa + Uint32(768)
        s_bu = s_bg + Uint32(8192)
        s_tok = s_bu + Uint32(8192)
        s_meta = s_tok + Uint32(512)
        s_eoff = s_meta + Uint32(32)  # 8-byte aligned

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r_loc = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)

        meta_i64 = Int64(d_meta_ptr.toint())
        if tid == Int32(0):
            b3_st_shared_i32(
                s_meta + Uint32(24), b3_ld_nc_i32(meta_i64) * Int32(self.inter // 128)
            )
        cute.arch.sync_threads()

        n_k64 = Int32(self.hidden // 64)
        packed_a_i64 = Int64(packed_a_ptr.toint())
        scale_flat_i64 = Int64(scale_flat_ptr.toint())

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                tk = b3_atomic_add_global_i32(meta_i64 + Int64(4), Int32(1))
                b3_st_shared_i32(s_meta + Uint32(0), tk)
                if tk < b3_ld_shared_i32(s_meta + Uint32(24)):
                    nn = Int32(self.inter // 128)
                    ti = tk // nn
                    e = b3_ld_nc_i32(
                        Int64(d_tile_eid_ptr.toint()) + Int64(ti) * Int64(4)
                    )
                    b3_st_shared_i32(s_meta + Uint32(12), tk - ti * nn)
                    b3_st_shared_i32(
                        s_meta + Uint32(4),
                        b3_ld_nc_i32(
                            Int64(d_tile_off_ptr.toint()) + Int64(ti) * Int64(4)
                        ),
                    )
                    b3_st_shared_i32(
                        s_meta + Uint32(8),
                        b3_ld_nc_i32(
                            Int64(d_tile_cnt_ptr.toint()) + Int64(ti) * Int64(4)
                        ),
                    )
                    b3_st_shared_i32(s_meta + Uint32(16), e)
                    b3_st_shared_i32(
                        s_meta + Uint32(20),
                        Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(e))),
                    )
                    b3_st_shared_i64(
                        s_eoff,
                        b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(e) * Int64(8)),
                    )
            cute.arch.sync_threads()
            if b3_ld_shared_i32(s_meta + Uint32(0)) >= b3_ld_shared_i32(
                s_meta + Uint32(24)
            ):
                keep_going = Int32(0)
            else:
                t_off_m = b3_ld_shared_i32(s_meta + Uint32(4))
                t_cnt_m = b3_ld_shared_i32(s_meta + Uint32(8))
                n128_m = b3_ld_shared_i32(s_meta + Uint32(12))
                eid_m = b3_ld_shared_i32(s_meta + Uint32(16))
                rate_m = b3_ld_shared_i32(s_meta + Uint32(20))
                is_m64 = Int32(1) if t_cnt_m <= Int32(64) else Int32(0)
                if tid < Int32(128):
                    tk = (
                        b3_ld_nc_i32(
                            Int64(d_sorted_tok_ptr.toint())
                            + Int64(t_off_m + tid) * Int64(4)
                        )
                        if tid < t_cnt_m
                        else Int32(-1)
                    )
                    b3_st_shared_i32(s_tok + Uint32(tid << Int32(2)), tk)
                cute.arch.sync_threads()

                if warp >= Int32(8):
                    ptid = tid - Int32(256)
                    pwarp = warp - Int32(8)
                    e_off = b3_ld_shared_i64(s_eoff)
                    w1_base_e = Int64(w1_codes_ptr.toint()) + e_off
                    n16_g_base = n128_m * Int32(8)
                    n16_u_base = Int32(self.inter // 16) + n16_g_base
                    _fc1_stage_a_4p(
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        ptid,
                        Int32(0),
                        Int32(0),
                        is_m64,
                        self.hidden,
                    )
                    if rate_m == Int32(0):
                        _fc1_prod_loop_rate(
                            w1_base_e,
                            n16_g_base,
                            n16_u_base,
                            pwarp,
                            ptid,
                            lane,
                            is_m64,
                            s_a,
                            s_sfa,
                            s_bg,
                            s_bu,
                            s_tok,
                            packed_a_i64,
                            scale_flat_i64,
                            self.hidden,
                            0,
                        )
                    elif rate_m == Int32(1):
                        _fc1_prod_loop_rate(
                            w1_base_e,
                            n16_g_base,
                            n16_u_base,
                            pwarp,
                            ptid,
                            lane,
                            is_m64,
                            s_a,
                            s_sfa,
                            s_bg,
                            s_bu,
                            s_tok,
                            packed_a_i64,
                            scale_flat_i64,
                            self.hidden,
                            1,
                        )
                    elif rate_m == Int32(2):
                        _fc1_prod_loop_rate(
                            w1_base_e,
                            n16_g_base,
                            n16_u_base,
                            pwarp,
                            ptid,
                            lane,
                            is_m64,
                            s_a,
                            s_sfa,
                            s_bg,
                            s_bu,
                            s_tok,
                            packed_a_i64,
                            scale_flat_i64,
                            self.hidden,
                            2,
                        )
                    elif rate_m == Int32(3):
                        _fc1_prod_loop_rate(
                            w1_base_e,
                            n16_g_base,
                            n16_u_base,
                            pwarp,
                            ptid,
                            lane,
                            is_m64,
                            s_a,
                            s_sfa,
                            s_bg,
                            s_bu,
                            s_tok,
                            packed_a_i64,
                            scale_flat_i64,
                            self.hidden,
                            3,
                        )
                    elif rate_m == Int32(4):
                        _fc1_prod_loop_rate(
                            w1_base_e,
                            n16_g_base,
                            n16_u_base,
                            pwarp,
                            ptid,
                            lane,
                            is_m64,
                            s_a,
                            s_sfa,
                            s_bg,
                            s_bu,
                            s_tok,
                            packed_a_i64,
                            scale_flat_i64,
                            self.hidden,
                            4,
                        )
                    elif rate_m == Int32(5):
                        _fc1_prod_loop_rate(
                            w1_base_e,
                            n16_g_base,
                            n16_u_base,
                            pwarp,
                            ptid,
                            lane,
                            is_m64,
                            s_a,
                            s_sfa,
                            s_bg,
                            s_bu,
                            s_tok,
                            packed_a_i64,
                            scale_flat_i64,
                            self.hidden,
                            5,
                        )
                    elif rate_m == Int32(6):
                        _fc1_prod_loop_rate(
                            w1_base_e,
                            n16_g_base,
                            n16_u_base,
                            pwarp,
                            ptid,
                            lane,
                            is_m64,
                            s_a,
                            s_sfa,
                            s_bg,
                            s_bu,
                            s_tok,
                            packed_a_i64,
                            scale_flat_i64,
                            self.hidden,
                            6,
                        )
                    elif rate_m == Int32(7):
                        _fc1_prod_loop_rate(
                            w1_base_e,
                            n16_g_base,
                            n16_u_base,
                            pwarp,
                            ptid,
                            lane,
                            is_m64,
                            s_a,
                            s_sfa,
                            s_bg,
                            s_bu,
                            s_tok,
                            packed_a_i64,
                            scale_flat_i64,
                            self.hidden,
                            7,
                        )
                    else:
                        _fc1_prod_loop_rate(
                            w1_base_e,
                            n16_g_base,
                            n16_u_base,
                            pwarp,
                            ptid,
                            lane,
                            is_m64,
                            s_a,
                            s_sfa,
                            s_bg,
                            s_bu,
                            s_tok,
                            packed_a_i64,
                            scale_flat_i64,
                            self.hidden,
                            8,
                        )
                    b3_bar_arrive(5, 384)
                else:
                    m_grp = warp >> Int32(2)
                    n_grp = warp & Int32(3)
                    m_base = Int32(0) if is_m64 != Int32(0) else (m_grp * Int32(64))
                    n8_base = n_grp * Int32(4)
                    sfa_off = g_id + ((lane & Int32(1)) << Int32(3))
                    g_acc = cute.make_rmem_tensor((64,), Float32)
                    u_acc = cute.make_rmem_tensor((64,), Float32)
                    for ii in cutlass.range_constexpr(64):
                        g_acc[ii] = Float32(0.0)
                        u_acc[ii] = Float32(0.0)

                    rsg_base = Int64(w1_scales_ptr.toint()) + (
                        Int64(eid_m) * Int64(2 * self.inter) + Int64(n128_m << Int32(7))
                    ) * Int64(2)
                    rsu_base = rsg_base + Int64(self.inter * 2)

                    if is_m64 != Int32(0):
                        s_b_my = s_bg if m_grp == Int32(0) else s_bu
                        a_cur = Int32(0)
                        k64 = Int32(0)
                        if rate_m == Int32(RATE_400_DUAL2):
                            while k64 < n_k64:
                                b3_bar_sync(1, 384)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc1_cons_ksub_4m(
                                        g_acc,
                                        s_a,
                                        s_sfa,
                                        s_b_my,
                                        a_cur,
                                        Int32(0),
                                        ksub,
                                        Int32(0),
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        127,
                                    )
                                if k64 + Int32(1) < n_k64:
                                    b3_bar_arrive(3, 384)
                                b3_bar_sync(2, 384)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc1_cons_ksub_4m(
                                        g_acc,
                                        s_a,
                                        s_sfa,
                                        s_b_my,
                                        a_cur,
                                        Int32(1),
                                        ksub,
                                        Int32(0),
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        125,
                                    )
                                if k64 + Int32(1) < n_k64:
                                    b3_bar_arrive(4, 384)
                                a_cur = (
                                    Int32(0)
                                    if a_cur == Int32(2)
                                    else (a_cur + Int32(1))
                                )
                                k64 = k64 + Int32(1)
                        else:
                            while k64 < n_k64:
                                stg = k64 & Int32(1)
                                if stg == Int32(0):
                                    b3_bar_sync(1, 384)
                                else:
                                    b3_bar_sync(2, 384)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc1_cons_ksub_4m(
                                        g_acc,
                                        s_a,
                                        s_sfa,
                                        s_b_my,
                                        a_cur,
                                        stg,
                                        ksub,
                                        Int32(0),
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        127,
                                    )
                                if k64 + Int32(2) < n_k64:
                                    if stg == Int32(0):
                                        b3_bar_arrive(3, 384)
                                    else:
                                        b3_bar_arrive(4, 384)
                                a_cur = (
                                    Int32(0)
                                    if a_cur == Int32(2)
                                    else (a_cur + Int32(1))
                                )
                                k64 = k64 + Int32(1)
                        b3_bar_sync(5, 384)
                        c_base = n_grp * Int32(32) + t_id * Int32(2)
                        row_off = m_grp * Int32(64)
                        my_rs_base = rsg_base if m_grp == Int32(0) else rsu_base
                        rs0 = cute.make_rmem_tensor((4,), Float32)
                        rs1 = cute.make_rmem_tensor((4,), Float32)
                        for ni in cutlass.range_constexpr(4):
                            c = c_base + Int32(ni * 8)
                            rs0[ni] = b3_ld_nc_f16_as_f32(
                                my_rs_base + Int64(c) * Int64(2)
                            )
                            rs1[ni] = b3_ld_nc_f16_as_f32(
                                my_rs_base + Int64(c + Int32(1)) * Int64(2)
                            )
                        for mi in cutlass.range_constexpr(4):
                            r0 = row_off + Int32(mi * 16) + g_id
                            r1 = r0 + Int32(8)
                            for ni in cutlass.range_constexpr(4):
                                c = c_base + Int32(ni * 8)
                                o = mi * 16 + ni * 4
                                v0 = g_acc[o + 0] * rs0[ni]
                                v1 = g_acc[o + 1] * rs1[ni]
                                v2 = g_acc[o + 2] * rs0[ni]
                                v3 = g_acc[o + 3] * rs1[ni]
                                if m_grp == Int32(0):
                                    v0, v1, v2, v3 = (
                                        b3_silu_cap10(v0),
                                        b3_silu_cap10(v1),
                                        b3_silu_cap10(v2),
                                        b3_silu_cap10(v3),
                                    )
                                else:
                                    v0, v1, v2, v3 = (
                                        b3_clamp10(v0),
                                        b3_clamp10(v1),
                                        b3_clamp10(v2),
                                        b3_clamp10(v3),
                                    )
                                b3_st_shared_u32(
                                    s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(v0, v1),
                                )
                                b3_st_shared_u32(
                                    s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(v2, v3),
                                )
                    else:
                        a_cur = Int32(0)
                        k64 = Int32(0)
                        if rate_m == Int32(RATE_400_DUAL2):
                            while k64 < n_k64:
                                b3_bar_sync(1, 384)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc1_cons_ksub_4m(
                                        g_acc,
                                        s_a,
                                        s_sfa,
                                        s_bg,
                                        a_cur,
                                        Int32(0),
                                        ksub,
                                        m_base,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        127,
                                    )
                                    _fc1_cons_ksub_4m(
                                        u_acc,
                                        s_a,
                                        s_sfa,
                                        s_bu,
                                        a_cur,
                                        Int32(0),
                                        ksub,
                                        m_base,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        127,
                                    )
                                if k64 + Int32(1) < n_k64:
                                    b3_bar_arrive(3, 384)
                                b3_bar_sync(2, 384)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc1_cons_ksub_4m(
                                        g_acc,
                                        s_a,
                                        s_sfa,
                                        s_bg,
                                        a_cur,
                                        Int32(1),
                                        ksub,
                                        m_base,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        125,
                                    )
                                    _fc1_cons_ksub_4m(
                                        u_acc,
                                        s_a,
                                        s_sfa,
                                        s_bu,
                                        a_cur,
                                        Int32(1),
                                        ksub,
                                        m_base,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        125,
                                    )
                                if k64 + Int32(1) < n_k64:
                                    b3_bar_arrive(4, 384)
                                a_cur = (
                                    Int32(0)
                                    if a_cur == Int32(2)
                                    else (a_cur + Int32(1))
                                )
                                k64 = k64 + Int32(1)
                        else:
                            while k64 < n_k64:
                                stg = k64 & Int32(1)
                                if stg == Int32(0):
                                    b3_bar_sync(1, 384)
                                else:
                                    b3_bar_sync(2, 384)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc1_cons_ksub_4m(
                                        g_acc,
                                        s_a,
                                        s_sfa,
                                        s_bg,
                                        a_cur,
                                        stg,
                                        ksub,
                                        m_base,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        127,
                                    )
                                    _fc1_cons_ksub_4m(
                                        u_acc,
                                        s_a,
                                        s_sfa,
                                        s_bu,
                                        a_cur,
                                        stg,
                                        ksub,
                                        m_base,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        127,
                                    )
                                if k64 + Int32(2) < n_k64:
                                    if stg == Int32(0):
                                        b3_bar_arrive(3, 384)
                                    else:
                                        b3_bar_arrive(4, 384)
                                a_cur = (
                                    Int32(0)
                                    if a_cur == Int32(2)
                                    else (a_cur + Int32(1))
                                )
                                k64 = k64 + Int32(1)
                        b3_bar_sync(5, 384)
                        c_base = n_grp * Int32(32) + t_id * Int32(2)
                        sg0 = cute.make_rmem_tensor((4,), Float32)
                        sg1 = cute.make_rmem_tensor((4,), Float32)
                        su0 = cute.make_rmem_tensor((4,), Float32)
                        su1 = cute.make_rmem_tensor((4,), Float32)
                        for ni in cutlass.range_constexpr(4):
                            c = c_base + Int32(ni * 8)
                            sg0[ni] = b3_ld_nc_f16_as_f32(
                                rsg_base + Int64(c) * Int64(2)
                            )
                            sg1[ni] = b3_ld_nc_f16_as_f32(
                                rsg_base + Int64(c + Int32(1)) * Int64(2)
                            )
                            su0[ni] = b3_ld_nc_f16_as_f32(
                                rsu_base + Int64(c) * Int64(2)
                            )
                            su1[ni] = b3_ld_nc_f16_as_f32(
                                rsu_base + Int64(c + Int32(1)) * Int64(2)
                            )
                        for mi in cutlass.range_constexpr(4):
                            r0 = m_base + Int32(mi * 16) + g_id
                            r1 = r0 + Int32(8)
                            for ni in cutlass.range_constexpr(4):
                                c = c_base + Int32(ni * 8)
                                o = mi * 16 + ni * 4
                                b3_st_shared_u32(
                                    s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        b3_swiglu_cap10(
                                            g_acc[o + 0] * sg0[ni],
                                            u_acc[o + 0] * su0[ni],
                                        ),
                                        b3_swiglu_cap10(
                                            g_acc[o + 1] * sg1[ni],
                                            u_acc[o + 1] * su1[ni],
                                        ),
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        b3_swiglu_cap10(
                                            g_acc[o + 2] * sg0[ni],
                                            u_acc[o + 2] * su0[ni],
                                        ),
                                        b3_swiglu_cap10(
                                            g_acc[o + 3] * sg1[ni],
                                            u_acc[o + 3] * su1[ni],
                                        ),
                                    ),
                                )
                cute.arch.sync_threads()

                # 12-warp parallel H128 + K32_PERM + MXFP8 quant epilogue
                ia_i64 = Int64(d_inter_a_ptr.toint())
                isf_i64 = Int64(d_inter_sf_ptr.toint())
                rr = warp
                while rr < t_cnt_m:
                    srow = Int64(t_off_m + rr)
                    col = lane << Int32(2)
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    v2 = Float32(0.0)
                    v3 = Float32(0.0)
                    if is_m64 != Int32(0):
                        rg0, rg1 = b3_ld_shared_v2_u32(
                            s_a + Uint32((rr * Int32(128) + col) * Int32(2))
                        )
                        ru0, ru1 = b3_ld_shared_v2_u32(
                            s_a
                            + Uint32(((rr + Int32(64)) * Int32(128) + col) * Int32(2))
                        )
                        g0, g1 = b3_unpack_h2_to_f32x2(rg0)
                        g2, g3 = b3_unpack_h2_to_f32x2(rg1)
                        u0, u1 = b3_unpack_h2_to_f32x2(ru0)
                        u2, u3 = b3_unpack_h2_to_f32x2(ru1)
                        v0, v1, v2, v3 = g0 * u0, g1 * u1, g2 * u2, g3 * u3
                    else:
                        r0, r1 = b3_ld_shared_v2_u32(
                            s_a + Uint32((rr * Int32(128) + col) * Int32(2))
                        )
                        v0, v1 = b3_unpack_h2_to_f32x2(r0)
                        v2, v3 = b3_unpack_h2_to_f32x2(r1)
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
                        + Int64((n128_m << Int32(7)) + col),
                        b3_f32x4_to_e4m3x4(v0, v1, v2, v3, inv_s),
                    )
                    if (lane & Int32(7)) == Int32(0):
                        b3_st_global_u8(
                            isf_i64
                            + srow * Int64(self.inter // 32)
                            + Int64((n128_m << Int32(2)) + (lane >> Int32(3))),
                            ue,
                        )
                    rr = rr + Int32(12)
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# 2. FC2 Warp-Specialized 6-Warp (192T, 2 CTAs/SM!, 34.1 KiB SMEM) Adaptive M64/M128
# =============================================================================


@cute.jit
def _fc2_stage_a_m128_2p(
    s_a: Uint32,
    s_sfa: Uint32,
    ia_i64: Int64,
    isf_i64: Int64,
    t_off: Int32,
    t_cnt: Int32,
    ptid: Int32,
    a_stg: Int32,
    k64: Int32,
    inter: cutlass.Constexpr[int],
):
    n_k32 = Int32(inter // 32)
    a_stg_base = s_a + Uint32(a_stg * Int32(128 * 64))
    sfa_stg_base = s_sfa + Uint32(a_stg * Int32(128 * 2))
    for rj in cutlass.range_constexpr(2):
        r = ptid + Int32(rj * 64)
        swz = r & Int32(3)
        if r < t_cnt:
            a_src = ia_i64 + Int64(t_off + r) * Int64(inter) + Int64(k64 << Int32(6))
            for c in cutlass.range_constexpr(4):
                b3_cp_async_16b_cg(
                    a_stg_base
                    + Uint32((r << Int32(6)) + ((Int32(c) ^ swz) << Int32(4))),
                    a_src + Int64(c * 16),
                )
            sfp = isf_i64 + Int64(t_off + r) * Int64(n_k32) + Int64(k64 << Int32(1))
            b3_st_shared_u8(
                sfa_stg_base + Uint32(r * Int32(2) + Int32(0)), b3_ld_nc_u8(sfp)
            )
            b3_st_shared_u8(
                sfa_stg_base + Uint32(r * Int32(2) + Int32(1)),
                b3_ld_nc_u8(sfp + Int64(1)),
            )
        else:
            for c in cutlass.range_constexpr(4):
                b3_cp_async_16b_cg_zfill0(
                    a_stg_base
                    + Uint32((r << Int32(6)) + ((Int32(c) ^ swz) << Int32(4))),
                    ia_i64,
                )
            b3_st_shared_u8(sfa_stg_base + Uint32(r * Int32(2) + Int32(0)), Uint32(127))
            b3_st_shared_u8(sfa_stg_base + Uint32(r * Int32(2) + Int32(1)), Uint32(127))
    b3_cp_async_commit()


@cute.jit
def _fc2_stage_a_m64_4p(
    s_a: Uint32,
    s_sfa: Uint32,
    ia_i64: Int64,
    isf_i64: Int64,
    t_off: Int32,
    t_cnt: Int32,
    ptid: Int32,
    a_stg: Int32,
    k64: Int32,
    inter: cutlass.Constexpr[int],
):
    n_k32 = Int32(inter // 32)
    a_stg_base = s_a + Uint32(a_stg * Int32(128 * 64))
    sfa_stg_base = s_sfa + Uint32(a_stg * Int32(128 * 2))
    r = ptid >> Int32(1)
    c_h = (ptid & Int32(1)) << Int32(1)
    swz = r & Int32(3)
    if r < t_cnt:
        a_src = ia_i64 + Int64(t_off + r) * Int64(inter) + Int64(k64 << Int32(6))
        b3_cp_async_16b_cg(
            a_stg_base
            + Uint32((r << Int32(6)) + (((c_h + Int32(0)) ^ swz) << Int32(4))),
            a_src + Int64((c_h + Int32(0)) << Int32(4)),
        )
        b3_cp_async_16b_cg(
            a_stg_base
            + Uint32((r << Int32(6)) + (((c_h + Int32(1)) ^ swz) << Int32(4))),
            a_src + Int64((c_h + Int32(1)) << Int32(4)),
        )
        if (ptid & Int32(1)) == Int32(0):
            sfp = isf_i64 + Int64(t_off + r) * Int64(n_k32) + Int64(k64 << Int32(1))
            b3_st_shared_u8(
                sfa_stg_base + Uint32(r * Int32(2) + Int32(0)), b3_ld_nc_u8(sfp)
            )
            b3_st_shared_u8(
                sfa_stg_base + Uint32(r * Int32(2) + Int32(1)),
                b3_ld_nc_u8(sfp + Int64(1)),
            )
    else:
        b3_cp_async_16b_cg_zfill0(
            a_stg_base
            + Uint32((r << Int32(6)) + (((c_h + Int32(0)) ^ swz) << Int32(4))),
            ia_i64,
        )
        b3_cp_async_16b_cg_zfill0(
            a_stg_base
            + Uint32((r << Int32(6)) + (((c_h + Int32(1)) ^ swz) << Int32(4))),
            ia_i64,
        )
        if (ptid & Int32(1)) == Int32(0):
            b3_st_shared_u8(sfa_stg_base + Uint32(r * Int32(2) + Int32(0)), Uint32(127))
            b3_st_shared_u8(sfa_stg_base + Uint32(r * Int32(2) + Int32(1)), Uint32(127))
    b3_cp_async_commit()


@cute.jit
def _fc2_prod_2p_rate(
    w2_base_e: Int64,
    n16_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    t_off: Int32,
    t_cnt: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_b: Uint32,
    ia_i64: Int64,
    isf_i64: Int64,
    inter: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
):
    n_k64 = Int32(inter // 64)
    n_k128 = Int32(inter // 128)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    p0_n0 = b3_pin_r(Uint32(BVT3_PAL0_LO_N0), lane)
    p1_n0 = b3_pin_r(Uint32(BVT3_PAL1_LO_N0), lane)
    p0_n4 = b3_pin_r(Uint32(BVT3_PAL0_LO_N4), lane)
    p1_n4 = b3_pin_r(Uint32(BVT3_PAL1_LO_N4), lane)
    nb = n16_base + pwarp * Int32(4)
    n8_0 = pwarp * Int32(8)
    a_cur = Int32(0)
    k128 = Int32(0)
    while k128 < n_k128:
        a0 = w2_base_e + (Int64(nb + Int32(0)) * Int64(n_k128) + Int64(k128)) * sb_bytes
        a1 = w2_base_e + (Int64(nb + Int32(1)) * Int64(n_k128) + Int64(k128)) * sb_bytes
        a2 = w2_base_e + (Int64(nb + Int32(2)) * Int64(n_k128) + Int64(k128)) * sb_bytes
        a3 = w2_base_e + (Int64(nb + Int32(3)) * Int64(n_k128) + Int64(k128)) * sb_bytes
        if cutlass.const_expr(int(rate) == RATE_400_DUAL2):
            c0h = bvt3_load_raw_const(a0, lane, RATE_200)
            c1h = bvt3_load_raw_const(a1, lane, RATE_200)
            c2h = bvt3_load_raw_const(a2, lane, RATE_200)
            c3h = bvt3_load_raw_const(a3, lane, RATE_200)
            c0l = bvt3_load_raw_const(a0 + Int64(512), lane, RATE_200)
            c1l = bvt3_load_raw_const(a1 + Int64(512), lane, RATE_200)
            c2l = bvt3_load_raw_const(a2 + Int64(512), lane, RATE_200)
            c3l = bvt3_load_raw_const(a3 + Int64(512), lane, RATE_200)
            for kh in cutlass.range_constexpr(2):
                k64 = (k128 << Int32(1)) + Int32(kh)
                a_nxt = Int32(0) if a_cur == Int32(2) else (a_cur + Int32(1))
                if k64 >= Int32(1):
                    b3_bar_sync(3, 192)
                for ksub in cutlass.range_constexpr(2):
                    ks = kh * 2 + ksub
                    b_off = Uint32(
                        ((Int32(ksub * 16) + n8_0) * Int32(32) + lane) << Int32(2)
                    )
                    w00, w01 = bvt3_extract_ks_const(c0h, ks, RATE_200)
                    w10, w11 = bvt3_extract_ks_const(c1h, ks, RATE_200)
                    w20, w21 = bvt3_extract_ks_const(c2h, ks, RATE_200)
                    w30, w31 = bvt3_extract_ks_const(c3h, ks, RATE_200)
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            w00, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            w01, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            w10, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            w11, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(4 * 128),
                        bvt3_unpack_presplit_const(
                            w20, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(5 * 128),
                        bvt3_unpack_presplit_const(
                            w21, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(6 * 128),
                        bvt3_unpack_presplit_const(
                            w30, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(7 * 128),
                        bvt3_unpack_presplit_const(
                            w31, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                b3_cp_async_wait(0)
                b3_bar_arrive(1, 192)
                if k64 >= Int32(1):
                    b3_bar_sync(4, 192)
                if k64 + Int32(1) < n_k64:
                    _fc2_stage_a_m128_2p(
                        s_a,
                        s_sfa,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        ptid,
                        a_nxt,
                        k64 + Int32(1),
                        inter,
                    )
                for ksub in cutlass.range_constexpr(2):
                    ks = kh * 2 + ksub
                    b_off = Uint32(4096) + Uint32(
                        ((Int32(ksub * 16) + n8_0) * Int32(32) + lane) << Int32(2)
                    )
                    w00, w01 = bvt3_extract_ks_const(c0l, ks, RATE_200)
                    w10, w11 = bvt3_extract_ks_const(c1l, ks, RATE_200)
                    w20, w21 = bvt3_extract_ks_const(c2l, ks, RATE_200)
                    w30, w31 = bvt3_extract_ks_const(c3l, ks, RATE_200)
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            w00, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            w01, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            w10, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            w11, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(4 * 128),
                        bvt3_unpack_presplit_const(
                            w20, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(5 * 128),
                        bvt3_unpack_presplit_const(
                            w21, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(6 * 128),
                        bvt3_unpack_presplit_const(
                            w30, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(7 * 128),
                        bvt3_unpack_presplit_const(
                            w31, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                b3_bar_arrive(2, 192)
                a_cur = a_nxt
        else:
            c0 = bvt3_load_raw_const(a0, lane, rate)
            c1 = bvt3_load_raw_const(a1, lane, rate)
            c2 = bvt3_load_raw_const(a2, lane, rate)
            c3 = bvt3_load_raw_const(a3, lane, rate)
            for kh in cutlass.range_constexpr(2):
                k64 = (k128 << Int32(1)) + Int32(kh)
                a_nxt = Int32(0) if a_cur == Int32(2) else (a_cur + Int32(1))
                if k64 >= Int32(2):
                    if cutlass.const_expr(kh == 0):
                        b3_bar_sync(3, 192)
                    else:
                        b3_bar_sync(4, 192)
                if k64 + Int32(1) < n_k64:
                    _fc2_stage_a_m128_2p(
                        s_a,
                        s_sfa,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        ptid,
                        a_nxt,
                        k64 + Int32(1),
                        inter,
                    )
                stg_off = Uint32(kh * 4096)
                for ksub in cutlass.range_constexpr(2):
                    ks = kh * 2 + ksub
                    b_off = stg_off + Uint32(
                        ((Int32(ksub * 16) + n8_0) * Int32(32) + lane) << Int32(2)
                    )
                    w00, w01 = bvt3_extract_ks_const(c0, ks, rate)
                    w10, w11 = bvt3_extract_ks_const(c1, ks, rate)
                    w20, w21 = bvt3_extract_ks_const(c2, ks, rate)
                    w30, w31 = bvt3_extract_ks_const(c3, ks, rate)
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            w00, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            w01, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            w10, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            w11, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(4 * 128),
                        bvt3_unpack_presplit_const(
                            w20, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(5 * 128),
                        bvt3_unpack_presplit_const(
                            w21, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(6 * 128),
                        bvt3_unpack_presplit_const(
                            w30, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(7 * 128),
                        bvt3_unpack_presplit_const(
                            w31, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                if k64 + Int32(1) < n_k64:
                    b3_cp_async_wait(1)
                else:
                    b3_cp_async_wait(0)
                if cutlass.const_expr(kh == 0):
                    b3_bar_arrive(1, 192)
                else:
                    b3_bar_arrive(2, 192)
                a_cur = a_nxt
        k128 = k128 + Int32(1)


@cute.jit
def _fc2_prod_4p_rate(
    w2_base_e: Int64,
    n16_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    t_off: Int32,
    t_cnt: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_b: Uint32,
    ia_i64: Int64,
    isf_i64: Int64,
    inter: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
):
    n_k64 = Int32(inter // 64)
    n_k128 = Int32(inter // 128)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    p0_n0 = b3_pin_r(Uint32(BVT3_PAL0_LO_N0), lane)
    p1_n0 = b3_pin_r(Uint32(BVT3_PAL1_LO_N0), lane)
    p0_n4 = b3_pin_r(Uint32(BVT3_PAL0_LO_N4), lane)
    p1_n4 = b3_pin_r(Uint32(BVT3_PAL1_LO_N4), lane)
    nb = n16_base + pwarp * Int32(2)
    n8_0 = pwarp * Int32(4)
    a_cur = Int32(0)
    k128 = Int32(0)
    while k128 < n_k128:
        a0 = w2_base_e + (Int64(nb + Int32(0)) * Int64(n_k128) + Int64(k128)) * sb_bytes
        a1 = w2_base_e + (Int64(nb + Int32(1)) * Int64(n_k128) + Int64(k128)) * sb_bytes
        if cutlass.const_expr(int(rate) == RATE_400_DUAL2):
            c0h = bvt3_load_raw_const(a0, lane, RATE_200)
            c1h = bvt3_load_raw_const(a1, lane, RATE_200)
            c0l = bvt3_load_raw_const(a0 + Int64(512), lane, RATE_200)
            c1l = bvt3_load_raw_const(a1 + Int64(512), lane, RATE_200)
            for kh in cutlass.range_constexpr(2):
                k64 = (k128 << Int32(1)) + Int32(kh)
                a_nxt = Int32(0) if a_cur == Int32(2) else (a_cur + Int32(1))
                if k64 >= Int32(1):
                    b3_bar_sync(3, 192)
                for ksub in cutlass.range_constexpr(2):
                    ks = kh * 2 + ksub
                    b_off = Uint32(
                        ((Int32(ksub * 16) + n8_0) * Int32(32) + lane) << Int32(2)
                    )
                    w00, w01 = bvt3_extract_ks_const(c0h, ks, RATE_200)
                    w10, w11 = bvt3_extract_ks_const(c1h, ks, RATE_200)
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            w00, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            w01, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            w10, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            w11, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                b3_cp_async_wait(0)
                b3_bar_arrive(1, 192)
                if k64 >= Int32(1):
                    b3_bar_sync(4, 192)
                if k64 + Int32(1) < n_k64:
                    _fc2_stage_a_m64_4p(
                        s_a,
                        s_sfa,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        ptid,
                        a_nxt,
                        k64 + Int32(1),
                        inter,
                    )
                for ksub in cutlass.range_constexpr(2):
                    ks = kh * 2 + ksub
                    b_off = Uint32(4096) + Uint32(
                        ((Int32(ksub * 16) + n8_0) * Int32(32) + lane) << Int32(2)
                    )
                    w00, w01 = bvt3_extract_ks_const(c0l, ks, RATE_200)
                    w10, w11 = bvt3_extract_ks_const(c1l, ks, RATE_200)
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            w00, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            w01, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            w10, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            w11, p0_n0, p1_n0, p0_n4, p1_n4, RATE_200
                        ),
                    )
                b3_bar_arrive(2, 192)
                a_cur = a_nxt
        else:
            c0 = bvt3_load_raw_const(a0, lane, rate)
            c1 = bvt3_load_raw_const(a1, lane, rate)
            for kh in cutlass.range_constexpr(2):
                k64 = (k128 << Int32(1)) + Int32(kh)
                a_nxt = Int32(0) if a_cur == Int32(2) else (a_cur + Int32(1))
                if k64 >= Int32(2):
                    if cutlass.const_expr(kh == 0):
                        b3_bar_sync(3, 192)
                    else:
                        b3_bar_sync(4, 192)
                if k64 + Int32(1) < n_k64:
                    _fc2_stage_a_m64_4p(
                        s_a,
                        s_sfa,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        ptid,
                        a_nxt,
                        k64 + Int32(1),
                        inter,
                    )
                stg_off = Uint32(kh * 4096)
                for ksub in cutlass.range_constexpr(2):
                    ks = kh * 2 + ksub
                    b_off = stg_off + Uint32(
                        ((Int32(ksub * 16) + n8_0) * Int32(32) + lane) << Int32(2)
                    )
                    w00, w01 = bvt3_extract_ks_const(c0, ks, rate)
                    w10, w11 = bvt3_extract_ks_const(c1, ks, rate)
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(0 * 128),
                        bvt3_unpack_presplit_const(
                            w00, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(1 * 128),
                        bvt3_unpack_presplit_const(
                            w01, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(2 * 128),
                        bvt3_unpack_presplit_const(
                            w10, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                    b3_st_shared_u32(
                        s_b + b_off + Uint32(3 * 128),
                        bvt3_unpack_presplit_const(
                            w11, p0_n0, p1_n0, p0_n4, p1_n4, rate
                        ),
                    )
                if k64 + Int32(1) < n_k64:
                    b3_cp_async_wait(1)
                else:
                    b3_cp_async_wait(0)
                if cutlass.const_expr(kh == 0):
                    b3_bar_arrive(1, 192)
                else:
                    b3_bar_arrive(2, 192)
                a_cur = a_nxt
        k128 = k128 + Int32(1)


@cute.jit
def _fc2_cons_ksub_8m(
    acc,
    s_a: Uint32,
    s_sfa: Uint32,
    s_b: Uint32,
    a_cur: Int32,
    stg: Int32,
    ksub: cutlass.Constexpr[int],
    n8_base: Int32,
    lane: Int32,
    ld_r_loc: Int32,
    ld_c_hi: Int32,
    sfa_off: Int32,
    m_count: cutlass.Constexpr[int],
    acc_off: cutlass.Constexpr[int],
    sfb_const: cutlass.Constexpr[int],
):
    b_off = Uint32(
        (stg * Int32(1024) + Int32(ksub * 16) * Int32(32) + n8_base * Int32(32) + lane)
        << Int32(2)
    )
    b00, b01 = b3_presplit_to_qmma(b3_ld_shared_u32(s_b + b_off + Uint32(0 * 128)))
    b10, b11 = b3_presplit_to_qmma(b3_ld_shared_u32(s_b + b_off + Uint32(1 * 128)))
    b20, b21 = b3_presplit_to_qmma(b3_ld_shared_u32(s_b + b_off + Uint32(2 * 128)))
    b30, b31 = b3_presplit_to_qmma(b3_ld_shared_u32(s_b + b_off + Uint32(3 * 128)))
    a_stg_base = s_a + Uint32(a_cur * Int32(128 * 64))
    sfa_stg_base = s_sfa + Uint32(a_cur * Int32(128 * 2))
    c0_base = Int32(ksub * 2)
    for mi in cutlass.range_constexpr(m_count):
        mr = Int32(mi * 16)
        ld_row = mr + ld_r_loc
        a0, a1, a2, a3 = b3_ldmatrix_x4(
            a_stg_base
            + Uint32(
                (ld_row << Int32(6))
                + (((c0_base + ld_c_hi) ^ (ld_row & Int32(3))) << Int32(4))
            )
        )
        sfa = b3_ld_shared_u8(
            sfa_stg_base + Uint32((mr + sfa_off) * Int32(2) + Int32(ksub))
        )
        o = (acc_off + mi) * 16
        res = b3_mma_4x_sfb_const(
            acc[o + 0],
            acc[o + 1],
            acc[o + 2],
            acc[o + 3],
            acc[o + 4],
            acc[o + 5],
            acc[o + 6],
            acc[o + 7],
            acc[o + 8],
            acc[o + 9],
            acc[o + 10],
            acc[o + 11],
            acc[o + 12],
            acc[o + 13],
            acc[o + 14],
            acc[o + 15],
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
            sfb_const,
        )
        for ii in cutlass.range_constexpr(16):
            acc[o + ii] = res[ii]
        b3_warp_sched_fence()


class Bvt32WsFc2M128Kernel:
    max_rregcount = 168

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        grid_ctas: int = 376,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.grid_ctas = int(grid_ctas)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        d_inter_sf_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        routes_out_fp16_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w2_codes_ptr,
            w2_offs_ptr,
            w2_rates_ptr,
            w2_scales_ptr,
            d_inter_a_ptr,
            d_inter_sf_ptr,
            d_sorted_route_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            routes_out_fp16_ptr,
        ).launch(grid=(self.grid_ctas, 1, 1), block=(192, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        d_inter_sf_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        routes_out_fp16_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        # SMEM: A[3][128][64]=24576 + SFA[3][128][2]=768 + B[2][2][16][32]=8192 -> 33536B (8384 u32)
        # + s_route[128] (512B) + s_meta[8] (32B) + s_eoff (8B) = 34088B -> 2 CTAs/SM!
        smem = cute.arch.alloc_smem(Uint32, 8384 + 128 + 12, alignment=16)
        s_a = shared_ptr_to_u32(smem)
        s_sfa = s_a + Uint32(24576)
        s_b = s_sfa + Uint32(768)
        s_route = s_b + Uint32(8192)
        s_meta = s_route + Uint32(512)
        s_eoff = s_meta + Uint32(32)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r_loc = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)

        meta_i64 = Int64(d_meta_ptr.toint())
        if tid == Int32(0):
            b3_st_shared_i32(
                s_meta + Uint32(24), b3_ld_nc_i32(meta_i64) * Int32(self.hidden // 128)
            )
        cute.arch.sync_threads()

        n_k64 = Int32(self.inter // 64)
        ia_i64 = Int64(d_inter_a_ptr.toint())
        isf_i64 = Int64(d_inter_sf_ptr.toint())
        ro_i64 = Int64(routes_out_fp16_ptr.toint())

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                tk = b3_atomic_add_global_i32(meta_i64 + Int64(8), Int32(1))
                b3_st_shared_i32(s_meta + Uint32(0), tk)
                if tk < b3_ld_shared_i32(s_meta + Uint32(24)):
                    nn = Int32(self.hidden // 128)
                    ti = tk // nn
                    e = b3_ld_nc_i32(
                        Int64(d_tile_eid_ptr.toint()) + Int64(ti) * Int64(4)
                    )
                    b3_st_shared_i32(s_meta + Uint32(12), tk - ti * nn)
                    b3_st_shared_i32(
                        s_meta + Uint32(4),
                        b3_ld_nc_i32(
                            Int64(d_tile_off_ptr.toint()) + Int64(ti) * Int64(4)
                        ),
                    )
                    b3_st_shared_i32(
                        s_meta + Uint32(8),
                        b3_ld_nc_i32(
                            Int64(d_tile_cnt_ptr.toint()) + Int64(ti) * Int64(4)
                        ),
                    )
                    b3_st_shared_i32(s_meta + Uint32(16), e)
                    b3_st_shared_i32(
                        s_meta + Uint32(20),
                        Int32(b3_ld_nc_u8(Int64(w2_rates_ptr.toint()) + Int64(e))),
                    )
                    b3_st_shared_i64(
                        s_eoff,
                        b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(e) * Int64(8)),
                    )
            cute.arch.sync_threads()
            if b3_ld_shared_i32(s_meta + Uint32(0)) >= b3_ld_shared_i32(
                s_meta + Uint32(24)
            ):
                keep_going = Int32(0)
            else:
                t_off_m = b3_ld_shared_i32(s_meta + Uint32(4))
                t_cnt_m = b3_ld_shared_i32(s_meta + Uint32(8))
                n128_m = b3_ld_shared_i32(s_meta + Uint32(12))
                eid_m = b3_ld_shared_i32(s_meta + Uint32(16))
                rate_m = b3_ld_shared_i32(s_meta + Uint32(20))
                is_m64 = Int32(1) if t_cnt_m <= Int32(64) else Int32(0)
                if tid < Int32(128):
                    rt = (
                        b3_ld_nc_i32(
                            Int64(d_sorted_route_ptr.toint())
                            + Int64(t_off_m + tid) * Int64(4)
                        )
                        if tid < t_cnt_m
                        else Int32(-1)
                    )
                    b3_st_shared_i32(s_route + Uint32(tid << Int32(2)), rt)
                cute.arch.sync_threads()

                if is_m64 != Int32(0):
                    if warp >= Int32(2):
                        ptid = tid - Int32(64)
                        pwarp = warp - Int32(2)
                        w2_base_e = Int64(w2_codes_ptr.toint()) + b3_ld_shared_i64(
                            s_eoff
                        )
                        n16_base = n128_m * Int32(8)
                        _fc2_stage_a_m64_4p(
                            s_a,
                            s_sfa,
                            ia_i64,
                            isf_i64,
                            t_off_m,
                            t_cnt_m,
                            ptid,
                            Int32(0),
                            Int32(0),
                            self.inter,
                        )
                        if rate_m == Int32(0):
                            _fc2_prod_4p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                0,
                            )
                        elif rate_m == Int32(1):
                            _fc2_prod_4p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                1,
                            )
                        elif rate_m == Int32(2):
                            _fc2_prod_4p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                2,
                            )
                        elif rate_m == Int32(3):
                            _fc2_prod_4p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                3,
                            )
                        elif rate_m == Int32(4):
                            _fc2_prod_4p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                4,
                            )
                        elif rate_m == Int32(5):
                            _fc2_prod_4p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                5,
                            )
                        elif rate_m == Int32(6):
                            _fc2_prod_4p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                6,
                            )
                        elif rate_m == Int32(7):
                            _fc2_prod_4p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                7,
                            )
                        else:
                            _fc2_prod_4p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                8,
                            )
                        b3_bar_arrive(5, 192)
                        b3_bar_sync(6, 192)
                        rr = warp
                        while rr < t_cnt_m:
                            rt = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                            v0, v1 = b3_ld_shared_v2_u32(
                                s_a
                                + Uint32(
                                    (rr * Int32(128) + (lane << Int32(2))) * Int32(2)
                                )
                            )
                            b3_st_global_v2_u32(
                                ro_i64
                                + (
                                    Int64(rt) * Int64(self.hidden)
                                    + Int64((n128_m << Int32(7)) + (lane << Int32(2)))
                                )
                                * Int64(2),
                                v0,
                                v1,
                            )
                            rr = rr + Int32(6)
                    else:
                        acc = cute.make_rmem_tensor((128,), Float32)
                        for ii in cutlass.range_constexpr(128):
                            acc[ii] = Float32(0.0)
                        n8_base = warp * Int32(8)
                        sfa_off = g_id + ((lane & Int32(1)) << Int32(3))
                        a_cur = Int32(0)
                        k64 = Int32(0)
                        if rate_m == Int32(RATE_400_DUAL2):
                            while k64 < n_k64:
                                b3_bar_sync(1, 192)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc2_cons_ksub_8m(
                                        acc,
                                        s_a,
                                        s_sfa,
                                        s_b,
                                        a_cur,
                                        Int32(0),
                                        ksub,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        4,
                                        0,
                                        127,
                                    )
                                    _fc2_cons_ksub_8m(
                                        acc,
                                        s_a,
                                        s_sfa,
                                        s_b,
                                        a_cur,
                                        Int32(0),
                                        ksub,
                                        n8_base + Int32(4),
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        4,
                                        4,
                                        127,
                                    )
                                if k64 + Int32(1) < n_k64:
                                    b3_bar_arrive(3, 192)
                                b3_bar_sync(2, 192)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc2_cons_ksub_8m(
                                        acc,
                                        s_a,
                                        s_sfa,
                                        s_b,
                                        a_cur,
                                        Int32(1),
                                        ksub,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        4,
                                        0,
                                        125,
                                    )
                                    _fc2_cons_ksub_8m(
                                        acc,
                                        s_a,
                                        s_sfa,
                                        s_b,
                                        a_cur,
                                        Int32(1),
                                        ksub,
                                        n8_base + Int32(4),
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        4,
                                        4,
                                        125,
                                    )
                                if k64 + Int32(1) < n_k64:
                                    b3_bar_arrive(4, 192)
                                a_cur = (
                                    Int32(0)
                                    if a_cur == Int32(2)
                                    else (a_cur + Int32(1))
                                )
                                k64 = k64 + Int32(1)
                        else:
                            while k64 < n_k64:
                                stg = k64 & Int32(1)
                                if stg == Int32(0):
                                    b3_bar_sync(1, 192)
                                else:
                                    b3_bar_sync(2, 192)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc2_cons_ksub_8m(
                                        acc,
                                        s_a,
                                        s_sfa,
                                        s_b,
                                        a_cur,
                                        stg,
                                        ksub,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        4,
                                        0,
                                        127,
                                    )
                                    _fc2_cons_ksub_8m(
                                        acc,
                                        s_a,
                                        s_sfa,
                                        s_b,
                                        a_cur,
                                        stg,
                                        ksub,
                                        n8_base + Int32(4),
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        4,
                                        4,
                                        127,
                                    )
                                if k64 + Int32(2) < n_k64:
                                    if stg == Int32(0):
                                        b3_bar_arrive(3, 192)
                                    else:
                                        b3_bar_arrive(4, 192)
                                a_cur = (
                                    Int32(0)
                                    if a_cur == Int32(2)
                                    else (a_cur + Int32(1))
                                )
                                k64 = k64 + Int32(1)
                        b3_bar_sync(5, 192)
                        rs_base = Int64(w2_scales_ptr.toint()) + (
                            Int64(eid_m) * Int64(self.hidden)
                            + Int64(n128_m << Int32(7))
                        ) * Int64(2)
                        cb = warp * Int32(64) + t_id * Int32(2)
                        rsa0 = cute.make_rmem_tensor((4,), Float32)
                        rsa1 = cute.make_rmem_tensor((4,), Float32)
                        rsb0 = cute.make_rmem_tensor((4,), Float32)
                        rsb1 = cute.make_rmem_tensor((4,), Float32)
                        for ni in cutlass.range_constexpr(4):
                            c = cb + Int32(ni * 8)
                            rsa0[ni] = b3_ld_nc_f16_as_f32(
                                rs_base + Int64(c) * Int64(2)
                            )
                            rsa1[ni] = b3_ld_nc_f16_as_f32(
                                rs_base + Int64(c + Int32(1)) * Int64(2)
                            )
                            rsb0[ni] = b3_ld_nc_f16_as_f32(
                                rs_base + Int64(c + Int32(32)) * Int64(2)
                            )
                            rsb1[ni] = b3_ld_nc_f16_as_f32(
                                rs_base + Int64(c + Int32(33)) * Int64(2)
                            )
                        for mi in cutlass.range_constexpr(4):
                            r0 = Int32(mi * 16) + g_id
                            r1 = r0 + Int32(8)
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                oa = mi * 16 + ni * 4
                                ob = (mi + 4) * 16 + ni * 4
                                b3_st_shared_u32(
                                    s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        acc[oa + 0] * rsa0[ni], acc[oa + 1] * rsa1[ni]
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        acc[oa + 2] * rsa0[ni], acc[oa + 3] * rsa1[ni]
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a
                                    + Uint32(
                                        (r0 * Int32(128) + c + Int32(32)) * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        acc[ob + 0] * rsb0[ni], acc[ob + 1] * rsb1[ni]
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a
                                    + Uint32(
                                        (r1 * Int32(128) + c + Int32(32)) * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        acc[ob + 2] * rsb0[ni], acc[ob + 3] * rsb1[ni]
                                    ),
                                )
                        b3_bar_arrive(6, 192)
                        b3_bar_sync(7, 64)
                        rr = warp
                        while rr < t_cnt_m:
                            rt = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                            v0, v1 = b3_ld_shared_v2_u32(
                                s_a
                                + Uint32(
                                    (rr * Int32(128) + (lane << Int32(2))) * Int32(2)
                                )
                            )
                            b3_st_global_v2_u32(
                                ro_i64
                                + (
                                    Int64(rt) * Int64(self.hidden)
                                    + Int64((n128_m << Int32(7)) + (lane << Int32(2)))
                                )
                                * Int64(2),
                                v0,
                                v1,
                            )
                            rr = rr + Int32(6)
                else:
                    if warp >= Int32(4):
                        ptid = tid - Int32(128)
                        pwarp = warp - Int32(4)
                        w2_base_e = Int64(w2_codes_ptr.toint()) + b3_ld_shared_i64(
                            s_eoff
                        )
                        n16_base = n128_m * Int32(8)
                        _fc2_stage_a_m128_2p(
                            s_a,
                            s_sfa,
                            ia_i64,
                            isf_i64,
                            t_off_m,
                            t_cnt_m,
                            ptid,
                            Int32(0),
                            Int32(0),
                            self.inter,
                        )
                        if rate_m == Int32(0):
                            _fc2_prod_2p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                0,
                            )
                        elif rate_m == Int32(1):
                            _fc2_prod_2p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                1,
                            )
                        elif rate_m == Int32(2):
                            _fc2_prod_2p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                2,
                            )
                        elif rate_m == Int32(3):
                            _fc2_prod_2p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                3,
                            )
                        elif rate_m == Int32(4):
                            _fc2_prod_2p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                4,
                            )
                        elif rate_m == Int32(5):
                            _fc2_prod_2p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                5,
                            )
                        elif rate_m == Int32(6):
                            _fc2_prod_2p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                6,
                            )
                        elif rate_m == Int32(7):
                            _fc2_prod_2p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                7,
                            )
                        else:
                            _fc2_prod_2p_rate(
                                w2_base_e,
                                n16_base,
                                pwarp,
                                ptid,
                                lane,
                                t_off_m,
                                t_cnt_m,
                                s_a,
                                s_sfa,
                                s_b,
                                ia_i64,
                                isf_i64,
                                self.inter,
                                8,
                            )
                        b3_bar_arrive(5, 192)
                        b3_bar_sync(6, 192)
                        rr = warp
                        while rr < Int32(64):
                            rt = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                            v0, v1 = b3_ld_shared_v2_u32(
                                s_a
                                + Uint32(
                                    (rr * Int32(128) + (lane << Int32(2))) * Int32(2)
                                )
                            )
                            b3_st_global_v2_u32(
                                ro_i64
                                + (
                                    Int64(rt) * Int64(self.hidden)
                                    + Int64((n128_m << Int32(7)) + (lane << Int32(2)))
                                )
                                * Int64(2),
                                v0,
                                v1,
                            )
                            rr = rr + Int32(6)
                        b3_bar_arrive(5, 192)
                        b3_bar_sync(6, 192)
                        cnt1 = t_cnt_m - Int32(64)
                        rr = warp
                        while rr < cnt1:
                            rt = b3_ld_shared_i32(
                                s_route + Uint32((Int32(64) + rr) << Int32(2))
                            )
                            v0, v1 = b3_ld_shared_v2_u32(
                                s_a
                                + Uint32(
                                    (rr * Int32(128) + (lane << Int32(2))) * Int32(2)
                                )
                            )
                            b3_st_global_v2_u32(
                                ro_i64
                                + (
                                    Int64(rt) * Int64(self.hidden)
                                    + Int64((n128_m << Int32(7)) + (lane << Int32(2)))
                                )
                                * Int64(2),
                                v0,
                                v1,
                            )
                            rr = rr + Int32(6)
                    else:
                        acc = cute.make_rmem_tensor((128,), Float32)
                        for ii in cutlass.range_constexpr(128):
                            acc[ii] = Float32(0.0)
                        n8_base = warp * Int32(4)
                        sfa_off = g_id + ((lane & Int32(1)) << Int32(3))
                        a_cur = Int32(0)
                        k64 = Int32(0)
                        if rate_m == Int32(RATE_400_DUAL2):
                            while k64 < n_k64:
                                b3_bar_sync(1, 192)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc2_cons_ksub_8m(
                                        acc,
                                        s_a,
                                        s_sfa,
                                        s_b,
                                        a_cur,
                                        Int32(0),
                                        ksub,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        8,
                                        0,
                                        127,
                                    )
                                if k64 + Int32(1) < n_k64:
                                    b3_bar_arrive(3, 192)
                                b3_bar_sync(2, 192)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc2_cons_ksub_8m(
                                        acc,
                                        s_a,
                                        s_sfa,
                                        s_b,
                                        a_cur,
                                        Int32(1),
                                        ksub,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        8,
                                        0,
                                        125,
                                    )
                                if k64 + Int32(1) < n_k64:
                                    b3_bar_arrive(4, 192)
                                a_cur = (
                                    Int32(0)
                                    if a_cur == Int32(2)
                                    else (a_cur + Int32(1))
                                )
                                k64 = k64 + Int32(1)
                        else:
                            while k64 < n_k64:
                                stg = k64 & Int32(1)
                                if stg == Int32(0):
                                    b3_bar_sync(1, 192)
                                else:
                                    b3_bar_sync(2, 192)
                                for ksub in cutlass.range_constexpr(2):
                                    _fc2_cons_ksub_8m(
                                        acc,
                                        s_a,
                                        s_sfa,
                                        s_b,
                                        a_cur,
                                        stg,
                                        ksub,
                                        n8_base,
                                        lane,
                                        ld_r_loc,
                                        ld_c_hi,
                                        sfa_off,
                                        8,
                                        0,
                                        127,
                                    )
                                if k64 + Int32(2) < n_k64:
                                    if stg == Int32(0):
                                        b3_bar_arrive(3, 192)
                                    else:
                                        b3_bar_arrive(4, 192)
                                a_cur = (
                                    Int32(0)
                                    if a_cur == Int32(2)
                                    else (a_cur + Int32(1))
                                )
                                k64 = k64 + Int32(1)
                        b3_bar_sync(5, 192)
                        rs_base = Int64(w2_scales_ptr.toint()) + (
                            Int64(eid_m) * Int64(self.hidden)
                            + Int64(n128_m << Int32(7))
                        ) * Int64(2)
                        cb = warp * Int32(32) + t_id * Int32(2)
                        rs0 = cute.make_rmem_tensor((4,), Float32)
                        rs1 = cute.make_rmem_tensor((4,), Float32)
                        for ni in cutlass.range_constexpr(4):
                            c = cb + Int32(ni * 8)
                            rs0[ni] = b3_ld_nc_f16_as_f32(rs_base + Int64(c) * Int64(2))
                            rs1[ni] = b3_ld_nc_f16_as_f32(
                                rs_base + Int64(c + Int32(1)) * Int64(2)
                            )
                        for mi in cutlass.range_constexpr(4):
                            r0 = Int32(mi * 16) + g_id
                            r1 = r0 + Int32(8)
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                o = mi * 16 + ni * 4
                                b3_st_shared_u32(
                                    s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        acc[o + 0] * rs0[ni], acc[o + 1] * rs1[ni]
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        acc[o + 2] * rs0[ni], acc[o + 3] * rs1[ni]
                                    ),
                                )
                        b3_bar_arrive(6, 192)
                        b3_bar_sync(7, 128)
                        rr = warp
                        while rr < Int32(64):
                            rt = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                            v0, v1 = b3_ld_shared_v2_u32(
                                s_a
                                + Uint32(
                                    (rr * Int32(128) + (lane << Int32(2))) * Int32(2)
                                )
                            )
                            b3_st_global_v2_u32(
                                ro_i64
                                + (
                                    Int64(rt) * Int64(self.hidden)
                                    + Int64((n128_m << Int32(7)) + (lane << Int32(2)))
                                )
                                * Int64(2),
                                v0,
                                v1,
                            )
                            rr = rr + Int32(6)
                        b3_bar_sync(5, 192)
                        for mi in cutlass.range_constexpr(4):
                            r0 = Int32(mi * 16) + g_id
                            r1 = r0 + Int32(8)
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                o = (mi + 4) * 16 + ni * 4
                                b3_st_shared_u32(
                                    s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        acc[o + 0] * rs0[ni], acc[o + 1] * rs1[ni]
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        acc[o + 2] * rs0[ni], acc[o + 3] * rs1[ni]
                                    ),
                                )
                        b3_bar_arrive(6, 192)
                        b3_bar_sync(7, 128)
                        cnt1 = t_cnt_m - Int32(64)
                        rr = warp
                        while rr < cnt1:
                            rt = b3_ld_shared_i32(
                                s_route + Uint32((Int32(64) + rr) << Int32(2))
                            )
                            v0, v1 = b3_ld_shared_v2_u32(
                                s_a
                                + Uint32(
                                    (rr * Int32(128) + (lane << Int32(2))) * Int32(2)
                                )
                            )
                            b3_st_global_v2_u32(
                                ro_i64
                                + (
                                    Int64(rt) * Int64(self.hidden)
                                    + Int64((n128_m << Int32(7)) + (lane << Int32(2)))
                                )
                                * Int64(2),
                                v0,
                                v1,
                            )
                            rr = rr + Int32(6)
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
