# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 BVT v3.3 PAIR8K Warp-Specialized Prefill Kernels (Regime 2: M > 128).

Implements:
  - Bvt33WsFc1M128SiluKernel (12 warps = 8P + 4C for M64 / 4P + 8C for M128, 41.0 KiB SMEM, 0 spills)
  - Bvt33WsFc2M128Kernel     (6 warps = 2P + 4C / 4P + 2C, 2 CTAs/SM, 33.0 KiB SMEM, 0 spills)

100% single-plane E4M3xE4M3 across all 5 rates {1=R200, 3=R250, 5=R300, 6=R350, 7=R400}:
  - 4-stage k32 cp.async ring for A + 0-bank-conflict ldmatrix.x4 swizzle ((r >> 2) & 1)
  - 2-stage k32 direct (b0, b1) v2.u32 B-staging -> ZERO unpack instructions in consumer warps!
  - Vectorized 128-bit v4 load of 8 KiB s_pair SMEM LUT ONCE per CTA lifetime
  - Selectable SM120 L1::no_allocate + L2::evict_first streaming weight loads + fast LOP3 sign XOR
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics.memory import shared_ptr_to_u32
from b12x.moe._shared.p8.bvt32.ops import (
    BVT3_RATE_SB_BYTES,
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
    b3_ld_cs_v2_u32,
    b3_ld_cs_v4_f32,
    b3_ld_nc_f16_as_f32,
    b3_ld_nc_f32,
    b3_ld_nc_i32,
    b3_ld_nc_i64,
    b3_ld_nc_u8,
    b3_ld_shared_f32,
    b3_ld_shared_i32,
    b3_ld_shared_i64,
    b3_ld_shared_u8,
    b3_ld_shared_v2_u32,
    b3_ldmatrix_x4,
    b3_pack_f32x2_to_bf16x2,
    b3_pack_f32x2_to_h2,
    b3_pow2_ceil_ue8m0,
    b3_shfl_xor_f32,
    b3_silu_cap10,
    b3_st_global_u32,
    b3_st_global_u8,
    b3_st_global_v2_u32,
    b3_st_global_v4_u32,
    b3_st_shared_f32,
    b3_st_shared_i32,
    b3_st_shared_i64,
    b3_st_shared_u32,
    b3_st_shared_u8,
    b3_swiglu_cap10,
    b3_unpack_bf16x2_to_f32x2,
    b3_unpack_h2_to_f32x2,
    b3_warp_sched_fence,
)
from b12x.moe._shared.p8.bvt33.ops import (
    b33_ld_nc_v4_u32,
    b33_mma_4x_e4m3_sfb127,
    b33_red_add_f32,
    b33_st_shared_v2_u32,
    b33_st_shared_v4_u32,
    bvt33_extract_ks_pair8k_const,
    bvt33_load_raw_const,
    bvt33_unpack_qmma_pair8k,
    create_l2_evict_first_policy,
)


@cute.jit
def _load_pair8k_smem_v4_n(
    s_pair: Uint32, lut_ptr: cute.Pointer, tid: Int32, n_threads: cutlass.Constexpr[int]
):
    """Load 8 KiB PAIR8K table (512 x 16B) once per CTA lifetime via 128-bit vectorized v4 loads."""
    lut_i64 = Int64(lut_ptr.toint())
    n_iters = (512 + int(n_threads) - 1) // int(n_threads)
    for ii in cutlass.range_constexpr(n_iters):
        idx = tid + Int32(ii * int(n_threads))
        if idx < Int32(512):
            v0, v1, v2, v3 = b33_ld_nc_v4_u32(lut_i64 + Int64(idx) * Int64(16))
            b33_st_shared_v4_u32(s_pair + Uint32(idx << Int32(4)), v0, v1, v2, v3)


# =============================================================================
# 1. FC1 Warp-Specialized 8P+4C (M64) / 4P+8C (M128) (384T, 41.0 KiB SMEM)
# =============================================================================


@cute.jit
def _p8k_fc1_stage_a_4p(
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    ptid: Int32,
    a_stg: Int32,
    k32: Int32,
    is_m64: Int32,
    hidden: cutlass.Constexpr[int],
):
    n_k32 = Int32(hidden // 32)
    a_stg_base = s_a + Uint32(a_stg * Int32(128 * 32))
    sfa_stg_base = s_sfa + Uint32(a_stg * Int32(128))
    if is_m64 != Int32(0):
        r = ptid >> Int32(1)
        c = ptid & Int32(1)
        swz = (r >> Int32(2)) & Int32(1)
        tok = b3_ld_shared_i32(s_tok + Uint32(r << Int32(2)))
        if tok >= Int32(0):
            a_src = (
                packed_a_i64
                + Int64(tok) * Int64(hidden)
                + Int64(k32 << Int32(5))
                + Int64(c << Int32(4))
            )
            b3_cp_async_16b_cg(
                a_stg_base + Uint32((r << Int32(5)) + ((c ^ swz) << Int32(4))), a_src
            )
            if c == Int32(0):
                b3_st_shared_u8(
                    sfa_stg_base + Uint32(r),
                    b3_ld_nc_u8(
                        scale_flat_i64 + Int64(tok) * Int64(n_k32) + Int64(k32)
                    ),
                )
        else:
            b3_cp_async_16b_cg_zfill0(
                a_stg_base + Uint32((r << Int32(5)) + ((c ^ swz) << Int32(4))),
                packed_a_i64,
            )
            if c == Int32(0):
                b3_st_shared_u8(sfa_stg_base + Uint32(r), Uint32(127))
    else:
        r = ptid
        swz = (r >> Int32(2)) & Int32(1)
        tok = b3_ld_shared_i32(s_tok + Uint32(r << Int32(2)))
        if tok >= Int32(0):
            a_src = packed_a_i64 + Int64(tok) * Int64(hidden) + Int64(k32 << Int32(5))
            b3_cp_async_16b_cg(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(0) ^ swz) << Int32(4))),
                a_src,
            )
            b3_cp_async_16b_cg(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(1) ^ swz) << Int32(4))),
                a_src + Int64(16),
            )
            b3_st_shared_u8(
                sfa_stg_base + Uint32(r),
                b3_ld_nc_u8(scale_flat_i64 + Int64(tok) * Int64(n_k32) + Int64(k32)),
            )
        else:
            b3_cp_async_16b_cg_zfill0(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(0) ^ swz) << Int32(4))),
                packed_a_i64,
            )
            b3_cp_async_16b_cg_zfill0(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(1) ^ swz) << Int32(4))),
                packed_a_i64,
            )
            b3_st_shared_u8(sfa_stg_base + Uint32(r), Uint32(127))
    b3_cp_async_commit()


@cute.jit
def _p8k_fc1_prod_loop_rate(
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
    s_pair: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    l2_policy: Uint64,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
):
    n_k32 = Int32(hidden // 32)
    n_k128 = Int32(hidden // 128)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    n0 = pwarp * Int32(2)
    n1 = n0 + Int32(1)
    n8_0 = pwarp * Int32(4)

    cg0 = bvt33_load_raw_const(
        w1_base_e + (Int64(n16_g_base + n0) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    cg1 = bvt33_load_raw_const(
        w1_base_e + (Int64(n16_g_base + n1) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    cu0 = bvt33_load_raw_const(
        w1_base_e + (Int64(n16_u_base + n0) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    cu1 = bvt33_load_raw_const(
        w1_base_e + (Int64(n16_u_base + n1) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )

    k128 = Int32(0)
    while k128 < n_k128:
        nxt_k128 = k128 + Int32(1)
        kn = nxt_k128 if nxt_k128 < n_k128 else k128
        for ks in cutlass.range_constexpr(4):
            k32 = (k128 << Int32(2)) + Int32(ks)
            b_stg = ks & 1
            if k32 >= Int32(2):
                if cutlass.const_expr(b_stg == 0):
                    b3_bar_sync(3, 384)
                else:
                    b3_bar_sync(4, 384)
            if k32 + Int32(1) < n_k32:
                _p8k_fc1_stage_a_4p(
                    s_a,
                    s_sfa,
                    s_tok,
                    packed_a_i64,
                    scale_flat_i64,
                    ptid,
                    (k32 + Int32(1)) & Int32(3),
                    k32 + Int32(1),
                    is_m64,
                    hidden,
                )
            b_off = Uint32(b_stg * 4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            g00, g01 = bvt33_extract_ks_pair8k_const(cg0, ks, rate)
            g10, g11 = bvt33_extract_ks_pair8k_const(cg1, ks, rate)
            u00, u01 = bvt33_extract_ks_pair8k_const(cu0, ks, rate)
            u10, u11 = bvt33_extract_ks_pair8k_const(cu1, ks, rate)
            if cutlass.const_expr(ks == 3):
                # Reuse dead raw register slots immediately after ks=3 extraction to overlap k128+1 loads.
                cg0 = bvt33_load_raw_const(
                    w1_base_e
                    + (Int64(n16_g_base + n0) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
                cg1 = bvt33_load_raw_const(
                    w1_base_e
                    + (Int64(n16_g_base + n1) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
                cu0 = bvt33_load_raw_const(
                    w1_base_e
                    + (Int64(n16_u_base + n0) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
                cu1 = bvt33_load_raw_const(
                    w1_base_e
                    + (Int64(n16_u_base + n1) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
            p0, p1 = bvt33_unpack_qmma_pair8k(g00, s_pair, rate)
            b33_st_shared_v2_u32(s_bg + b_off + Uint32(0 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(g01, s_pair, rate)
            b33_st_shared_v2_u32(s_bg + b_off + Uint32(1 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(g10, s_pair, rate)
            b33_st_shared_v2_u32(s_bg + b_off + Uint32(2 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(g11, s_pair, rate)
            b33_st_shared_v2_u32(s_bg + b_off + Uint32(3 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(u00, s_pair, rate)
            b33_st_shared_v2_u32(s_bu + b_off + Uint32(0 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(u01, s_pair, rate)
            b33_st_shared_v2_u32(s_bu + b_off + Uint32(1 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(u10, s_pair, rate)
            b33_st_shared_v2_u32(s_bu + b_off + Uint32(2 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(u11, s_pair, rate)
            b33_st_shared_v2_u32(s_bu + b_off + Uint32(3 * 256), p0, p1)
            if k32 + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            if cutlass.const_expr(b_stg == 0):
                b3_bar_arrive(1, 384)
            else:
                b3_bar_arrive(2, 384)
        k128 = nxt_k128


@cute.jit
def _p8k_fc1_stage_a_8p_m64(
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    ptid: Int32,
    a_stg: Int32,
    k32: Int32,
    hidden: cutlass.Constexpr[int],
):
    if ptid < Int32(128):
        n_k32 = Int32(hidden // 32)
        a_stg_base = s_a + Uint32(a_stg * Int32(128 * 32))
        sfa_stg_base = s_sfa + Uint32(a_stg * Int32(128))
        r = ptid >> Int32(1)
        c = ptid & Int32(1)
        swz = (r >> Int32(2)) & Int32(1)
        tok = b3_ld_shared_i32(s_tok + Uint32(r << Int32(2)))
        if tok >= Int32(0):
            a_src = (
                packed_a_i64
                + Int64(tok) * Int64(hidden)
                + Int64(k32 << Int32(5))
                + Int64(c << Int32(4))
            )
            b3_cp_async_16b_cg(
                a_stg_base + Uint32((r << Int32(5)) + ((c ^ swz) << Int32(4))), a_src
            )
            if c == Int32(0):
                b3_st_shared_u8(
                    sfa_stg_base + Uint32(r),
                    b3_ld_nc_u8(
                        scale_flat_i64 + Int64(tok) * Int64(n_k32) + Int64(k32)
                    ),
                )
        else:
            b3_cp_async_16b_cg_zfill0(
                a_stg_base + Uint32((r << Int32(5)) + ((c ^ swz) << Int32(4))),
                packed_a_i64,
            )
            if c == Int32(0):
                b3_st_shared_u8(sfa_stg_base + Uint32(r), Uint32(127))
    b3_cp_async_commit()


@cute.jit
def _p8k_fc1_prod_8p_m64_rate(
    w1_base_e: Int64,
    n16_g_base: Int32,
    n16_u_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_bg: Uint32,
    s_bu: Uint32,
    s_tok: Uint32,
    s_pair: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    l2_policy: Uint64,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
):
    # 8 producer warps (4 gate + 4 up), 2 superblocks/warp, 1-stage k128+1 software pipeline.
    n_k32 = Int32(hidden // 32)
    n_k128 = Int32(hidden // 128)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    is_up = pwarp >> Int32(2)
    sub_w = pwarp & Int32(3)
    n0 = sub_w * Int32(2)
    n1 = n0 + Int32(1)
    n8_0 = sub_w * Int32(4)
    n16_base = n16_u_base if is_up != Int32(0) else n16_g_base
    s_b_dst = s_bu if is_up != Int32(0) else s_bg

    c0 = bvt33_load_raw_const(
        w1_base_e + (Int64(n16_base + n0) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    c1 = bvt33_load_raw_const(
        w1_base_e + (Int64(n16_base + n1) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    k128 = Int32(0)
    while k128 < n_k128:
        nxt_k128 = k128 + Int32(1)
        kn = nxt_k128 if nxt_k128 < n_k128 else k128
        c0_n = bvt33_load_raw_const(
            w1_base_e + (Int64(n16_base + n0) * Int64(n_k128) + Int64(kn)) * sb_bytes,
            lane,
            rate,
            l2_policy,
            use_noalloc,
        )
        c1_n = bvt33_load_raw_const(
            w1_base_e + (Int64(n16_base + n1) * Int64(n_k128) + Int64(kn)) * sb_bytes,
            lane,
            rate,
            l2_policy,
            use_noalloc,
        )
        for ks in cutlass.range_constexpr(4):
            k32 = (k128 << Int32(2)) + Int32(ks)
            b_stg = ks & 1
            if k32 >= Int32(2):
                if cutlass.const_expr(b_stg == 0):
                    b3_bar_sync(3, 384)
                else:
                    b3_bar_sync(4, 384)
            if k32 + Int32(1) < n_k32:
                _p8k_fc1_stage_a_8p_m64(
                    s_a,
                    s_sfa,
                    s_tok,
                    packed_a_i64,
                    scale_flat_i64,
                    ptid,
                    (k32 + Int32(1)) & Int32(3),
                    k32 + Int32(1),
                    hidden,
                )
            b_off = Uint32(b_stg * 4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            w00, w01 = bvt33_extract_ks_pair8k_const(c0, ks, rate)
            w10, w11 = bvt33_extract_ks_pair8k_const(c1, ks, rate)
            p0, p1 = bvt33_unpack_qmma_pair8k(w00, s_pair, rate)
            b33_st_shared_v2_u32(s_b_dst + b_off + Uint32(0 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w01, s_pair, rate)
            b33_st_shared_v2_u32(s_b_dst + b_off + Uint32(1 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w10, s_pair, rate)
            b33_st_shared_v2_u32(s_b_dst + b_off + Uint32(2 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w11, s_pair, rate)
            b33_st_shared_v2_u32(s_b_dst + b_off + Uint32(3 * 256), p0, p1)
            if k32 + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            if cutlass.const_expr(b_stg == 0):
                b3_bar_arrive(1, 384)
            else:
                b3_bar_arrive(2, 384)
        c0 = c0_n
        c1 = c1_n
        k128 = nxt_k128


@cute.jit
def _p8k_fc1_cons_k32_4m(
    acc,
    s_a: Uint32,
    s_sfa: Uint32,
    s_b_plane: Uint32,
    a_cur: Int32,
    b_stg: Int32,
    m_base: Int32,
    n8_base: Int32,
    lane: Int32,
    ld_r_loc: Int32,
    ld_c_hi: Int32,
    sfa_off: Int32,
):
    b_off = Uint32(b_stg * Int32(4096) + ((n8_base * Int32(32) + lane) << Int32(3)))
    b00, b01 = b3_ld_shared_v2_u32(s_b_plane + b_off + Uint32(0 * 256))
    b10, b11 = b3_ld_shared_v2_u32(s_b_plane + b_off + Uint32(1 * 256))
    b20, b21 = b3_ld_shared_v2_u32(s_b_plane + b_off + Uint32(2 * 256))
    b30, b31 = b3_ld_shared_v2_u32(s_b_plane + b_off + Uint32(3 * 256))
    a_stg_base = s_a + Uint32(a_cur * Int32(128 * 32))
    sfa_stg_base = s_sfa + Uint32(a_cur * Int32(128))
    for mi in cutlass.range_constexpr(4):
        mr = m_base + Int32(mi * 16)
        ld_row = mr + ld_r_loc
        swz = (ld_row >> Int32(2)) & Int32(1)
        a0, a1, a2, a3 = b3_ldmatrix_x4(
            a_stg_base + Uint32((ld_row << Int32(5)) + ((ld_c_hi ^ swz) << Int32(4)))
        )
        sfa = b3_ld_shared_u8(sfa_stg_base + Uint32(mr + sfa_off))
        o = mi * 16
        res = b33_mma_4x_e4m3_sfb127(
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
        )
        for ii in cutlass.range_constexpr(16):
            acc[o + ii] = res[ii]
        b3_warp_sched_fence()


class Bvt33WsFc1M128SiluKernel:
    max_rregcount = 168

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        apply_h128: bool = True,
        grid_ctas: int = 188,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 168,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.apply_h128 = bool(apply_h128)
        self.grid_ctas = int(grid_ctas)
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
        ).launch(grid=(self.grid_ctas, 1, 1), block=(384, 1, 1), stream=stream)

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
        smem = cute.arch.alloc_smem(Uint32, 10512, alignment=16)
        s_a = shared_ptr_to_u32(smem)
        s_sfa = s_a + Uint32(16384)
        s_bg = s_sfa + Uint32(512)
        s_bu = s_bg + Uint32(8192)
        s_tok = s_bu + Uint32(8192)
        s_meta = s_tok + Uint32(512)
        s_eoff = s_meta + Uint32(32)
        s_pair = s_eoff + Uint32(16)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        _load_pair8k_smem_v4_n(s_pair, lut_ptr, tid, 384)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r_loc = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        l2_policy = create_l2_evict_first_policy()

        meta_i64 = Int64(d_meta_ptr.toint())
        if tid == Int32(0):
            b3_st_shared_i32(
                s_meta + Uint32(24), b3_ld_nc_i32(meta_i64) * Int32(self.inter // 128)
            )
        cute.arch.sync_threads()

        n_k32 = Int32(self.hidden // 32)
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

                if is_m64 != Int32(0):
                    # 8P + 4C for M<=64: warps 4..11 unpack gate+up in parallel (2x producer throughput);
                    # warps 0..3 hold both g_acc and u_acc (same 168 regs) and fuse SwiGLU in FP32.
                    if warp >= Int32(4):
                        pwarp = warp - Int32(4)
                        ptid = tid - Int32(128)
                        w1_base_e = Int64(w1_codes_ptr.toint()) + b3_ld_shared_i64(
                            s_eoff
                        )
                        n16_g_base = n128_m * Int32(8)
                        n16_u_base = Int32(self.inter // 16) + n16_g_base
                        _p8k_fc1_stage_a_8p_m64(
                            s_a,
                            s_sfa,
                            s_tok,
                            packed_a_i64,
                            scale_flat_i64,
                            ptid,
                            Int32(0),
                            Int32(0),
                            self.hidden,
                        )
                        if rate_m == Int32(1):
                            _p8k_fc1_prod_8p_m64_rate(
                                w1_base_e,
                                n16_g_base,
                                n16_u_base,
                                pwarp,
                                ptid,
                                lane,
                                s_a,
                                s_sfa,
                                s_bg,
                                s_bu,
                                s_tok,
                                s_pair,
                                packed_a_i64,
                                scale_flat_i64,
                                l2_policy,
                                self.hidden,
                                1,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(3):
                            _p8k_fc1_prod_8p_m64_rate(
                                w1_base_e,
                                n16_g_base,
                                n16_u_base,
                                pwarp,
                                ptid,
                                lane,
                                s_a,
                                s_sfa,
                                s_bg,
                                s_bu,
                                s_tok,
                                s_pair,
                                packed_a_i64,
                                scale_flat_i64,
                                l2_policy,
                                self.hidden,
                                3,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(5):
                            _p8k_fc1_prod_8p_m64_rate(
                                w1_base_e,
                                n16_g_base,
                                n16_u_base,
                                pwarp,
                                ptid,
                                lane,
                                s_a,
                                s_sfa,
                                s_bg,
                                s_bu,
                                s_tok,
                                s_pair,
                                packed_a_i64,
                                scale_flat_i64,
                                l2_policy,
                                self.hidden,
                                5,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(6):
                            _p8k_fc1_prod_8p_m64_rate(
                                w1_base_e,
                                n16_g_base,
                                n16_u_base,
                                pwarp,
                                ptid,
                                lane,
                                s_a,
                                s_sfa,
                                s_bg,
                                s_bu,
                                s_tok,
                                s_pair,
                                packed_a_i64,
                                scale_flat_i64,
                                l2_policy,
                                self.hidden,
                                6,
                                self.use_noalloc,
                            )
                        else:
                            _p8k_fc1_prod_8p_m64_rate(
                                w1_base_e,
                                n16_g_base,
                                n16_u_base,
                                pwarp,
                                ptid,
                                lane,
                                s_a,
                                s_sfa,
                                s_bg,
                                s_bu,
                                s_tok,
                                s_pair,
                                packed_a_i64,
                                scale_flat_i64,
                                l2_policy,
                                self.hidden,
                                7,
                                self.use_noalloc,
                            )
                        b3_bar_arrive(5, 384)
                    else:
                        n_grp = warp
                        n8_base = n_grp * Int32(4)
                        sfa_off = g_id + ((lane & Int32(1)) << Int32(3))
                        g_acc = cute.make_rmem_tensor((64,), Float32)
                        u_acc = cute.make_rmem_tensor((64,), Float32)
                        for ii in cutlass.range_constexpr(64):
                            g_acc[ii] = Float32(0.0)
                            u_acc[ii] = Float32(0.0)
                        k32 = Int32(0)
                        while k32 < n_k32:
                            b_stg = k32 & Int32(1)
                            a_cur = k32 & Int32(3)
                            if b_stg == Int32(0):
                                b3_bar_sync(1, 384)
                            else:
                                b3_bar_sync(2, 384)
                            _p8k_fc1_cons_k32_4m(
                                g_acc,
                                s_a,
                                s_sfa,
                                s_bg,
                                a_cur,
                                b_stg,
                                Int32(0),
                                n8_base,
                                lane,
                                ld_r_loc,
                                ld_c_hi,
                                sfa_off,
                            )
                            _p8k_fc1_cons_k32_4m(
                                u_acc,
                                s_a,
                                s_sfa,
                                s_bu,
                                a_cur,
                                b_stg,
                                Int32(0),
                                n8_base,
                                lane,
                                ld_r_loc,
                                ld_c_hi,
                                sfa_off,
                            )
                            if k32 + Int32(2) < n_k32:
                                if b_stg == Int32(0):
                                    b3_bar_arrive(3, 384)
                                else:
                                    b3_bar_arrive(4, 384)
                            k32 = k32 + Int32(1)
                        b3_bar_sync(5, 384)
                        rsg_base = Int64(w1_scales_ptr.toint()) + (
                            Int64(eid_m) * Int64(2 * self.inter)
                            + Int64(n128_m << Int32(7))
                        ) * Int64(2)
                        rsu_base = rsg_base + Int64(self.inter * 2)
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
                            r0 = Int32(mi * 16) + g_id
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
                else:
                    if warp >= Int32(8):
                        ptid = tid - Int32(256)
                        pwarp = warp - Int32(8)
                        w1_base_e = Int64(w1_codes_ptr.toint()) + b3_ld_shared_i64(
                            s_eoff
                        )
                        n16_g_base = n128_m * Int32(8)
                        n16_u_base = Int32(self.inter // 16) + n16_g_base
                        _p8k_fc1_stage_a_4p(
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
                        if rate_m == Int32(1):
                            _p8k_fc1_prod_loop_rate(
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
                                s_pair,
                                packed_a_i64,
                                scale_flat_i64,
                                l2_policy,
                                self.hidden,
                                1,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(3):
                            _p8k_fc1_prod_loop_rate(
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
                                s_pair,
                                packed_a_i64,
                                scale_flat_i64,
                                l2_policy,
                                self.hidden,
                                3,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(5):
                            _p8k_fc1_prod_loop_rate(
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
                                s_pair,
                                packed_a_i64,
                                scale_flat_i64,
                                l2_policy,
                                self.hidden,
                                5,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(6):
                            _p8k_fc1_prod_loop_rate(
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
                                s_pair,
                                packed_a_i64,
                                scale_flat_i64,
                                l2_policy,
                                self.hidden,
                                6,
                                self.use_noalloc,
                            )
                        else:
                            _p8k_fc1_prod_loop_rate(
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
                                s_pair,
                                packed_a_i64,
                                scale_flat_i64,
                                l2_policy,
                                self.hidden,
                                7,
                                self.use_noalloc,
                            )
                        b3_bar_arrive(5, 384)
                    else:
                        m_grp = warp >> Int32(2)
                        n_grp = warp & Int32(3)
                        m_base = m_grp * Int32(64)
                        n8_base = n_grp * Int32(4)
                        sfa_off = g_id + ((lane & Int32(1)) << Int32(3))
                        g_acc = cute.make_rmem_tensor((64,), Float32)
                        u_acc = cute.make_rmem_tensor((64,), Float32)
                        for ii in cutlass.range_constexpr(64):
                            g_acc[ii] = Float32(0.0)
                            u_acc[ii] = Float32(0.0)

                        rsg_base = Int64(w1_scales_ptr.toint()) + (
                            Int64(eid_m) * Int64(2 * self.inter)
                            + Int64(n128_m << Int32(7))
                        ) * Int64(2)
                        rsu_base = rsg_base + Int64(self.inter * 2)

                        k32 = Int32(0)
                        while k32 < n_k32:
                            b_stg = k32 & Int32(1)
                            a_cur = k32 & Int32(3)
                            if b_stg == Int32(0):
                                b3_bar_sync(1, 384)
                            else:
                                b3_bar_sync(2, 384)
                            _p8k_fc1_cons_k32_4m(
                                g_acc,
                                s_a,
                                s_sfa,
                                s_bg,
                                a_cur,
                                b_stg,
                                m_base,
                                n8_base,
                                lane,
                                ld_r_loc,
                                ld_c_hi,
                                sfa_off,
                            )
                            _p8k_fc1_cons_k32_4m(
                                u_acc,
                                s_a,
                                s_sfa,
                                s_bu,
                                a_cur,
                                b_stg,
                                m_base,
                                n8_base,
                                lane,
                                ld_r_loc,
                                ld_c_hi,
                                sfa_off,
                            )
                            if k32 + Int32(2) < n_k32:
                                if b_stg == Int32(0):
                                    b3_bar_arrive(3, 384)
                                else:
                                    b3_bar_arrive(4, 384)
                            k32 = k32 + Int32(1)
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

                ia_i64 = Int64(d_inter_a_ptr.toint())
                isf_i64 = Int64(d_inter_sf_ptr.toint())
                rr = warp
                while rr < t_cnt_m:
                    srow = Int64(t_off_m + rr)
                    col = lane << Int32(2)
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
# 2. FC2 Warp-Specialized 6-Warp (192T, 2 CTAs/SM, 33.0 KiB SMEM) Adaptive M64/M128
# =============================================================================


@cute.jit
def _p8k_fc2_stage_a_m128_2p(
    s_a: Uint32,
    s_sfa: Uint32,
    ia_i64: Int64,
    isf_i64: Int64,
    t_off: Int32,
    t_cnt: Int32,
    ptid: Int32,
    a_stg: Int32,
    k32: Int32,
    inter: cutlass.Constexpr[int],
):
    n_k32 = Int32(inter // 32)
    a_stg_base = s_a + Uint32(a_stg * Int32(128 * 32))
    sfa_stg_base = s_sfa + Uint32(a_stg * Int32(128))
    for rj in cutlass.range_constexpr(2):
        r = ptid + Int32(rj * 64)
        swz = (r >> Int32(2)) & Int32(1)
        if r < t_cnt:
            a_src = ia_i64 + Int64(t_off + r) * Int64(inter) + Int64(k32 << Int32(5))
            b3_cp_async_16b_cg(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(0) ^ swz) << Int32(4))),
                a_src,
            )
            b3_cp_async_16b_cg(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(1) ^ swz) << Int32(4))),
                a_src + Int64(16),
            )
            b3_st_shared_u8(
                sfa_stg_base + Uint32(r),
                b3_ld_nc_u8(isf_i64 + Int64(t_off + r) * Int64(n_k32) + Int64(k32)),
            )
        else:
            b3_cp_async_16b_cg_zfill0(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(0) ^ swz) << Int32(4))),
                ia_i64,
            )
            b3_cp_async_16b_cg_zfill0(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(1) ^ swz) << Int32(4))),
                ia_i64,
            )
            b3_st_shared_u8(sfa_stg_base + Uint32(r), Uint32(127))
    b3_cp_async_commit()


@cute.jit
def _p8k_fc2_stage_a_m64_4p(
    s_a: Uint32,
    s_sfa: Uint32,
    ia_i64: Int64,
    isf_i64: Int64,
    t_off: Int32,
    t_cnt: Int32,
    ptid: Int32,
    a_stg: Int32,
    k32: Int32,
    inter: cutlass.Constexpr[int],
):
    n_k32 = Int32(inter // 32)
    a_stg_base = s_a + Uint32(a_stg * Int32(128 * 32))
    sfa_stg_base = s_sfa + Uint32(a_stg * Int32(128))
    r = ptid >> Int32(1)
    c = ptid & Int32(1)
    swz = (r >> Int32(2)) & Int32(1)
    if r < t_cnt:
        a_src = (
            ia_i64
            + Int64(t_off + r) * Int64(inter)
            + Int64(k32 << Int32(5))
            + Int64(c << Int32(4))
        )
        b3_cp_async_16b_cg(
            a_stg_base + Uint32((r << Int32(5)) + ((c ^ swz) << Int32(4))), a_src
        )
        if c == Int32(0):
            b3_st_shared_u8(
                sfa_stg_base + Uint32(r),
                b3_ld_nc_u8(isf_i64 + Int64(t_off + r) * Int64(n_k32) + Int64(k32)),
            )
    else:
        b3_cp_async_16b_cg_zfill0(
            a_stg_base + Uint32((r << Int32(5)) + ((c ^ swz) << Int32(4))), ia_i64
        )
        if c == Int32(0):
            b3_st_shared_u8(sfa_stg_base + Uint32(r), Uint32(127))
    b3_cp_async_commit()


@cute.jit
def _p8k_fc2_prod_2p_rate(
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
    s_pair: Uint32,
    ia_i64: Int64,
    isf_i64: Int64,
    l2_policy: Uint64,
    inter: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
):
    n_k32 = Int32(inter // 32)
    n_k128 = Int32(inter // 128)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    nb = n16_base + pwarp * Int32(4)
    n8_0 = pwarp * Int32(8)
    c0 = bvt33_load_raw_const(
        w2_base_e + (Int64(nb + Int32(0)) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    c1 = bvt33_load_raw_const(
        w2_base_e + (Int64(nb + Int32(1)) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    c2 = bvt33_load_raw_const(
        w2_base_e + (Int64(nb + Int32(2)) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    c3 = bvt33_load_raw_const(
        w2_base_e + (Int64(nb + Int32(3)) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    k128 = Int32(0)
    while k128 < n_k128:
        nxt_k128 = k128 + Int32(1)
        kn = nxt_k128 if nxt_k128 < n_k128 else k128
        c0_n = bvt33_load_raw_const(
            w2_base_e + (Int64(nb + Int32(0)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
            lane,
            rate,
            l2_policy,
            use_noalloc,
        )
        c1_n = bvt33_load_raw_const(
            w2_base_e + (Int64(nb + Int32(1)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
            lane,
            rate,
            l2_policy,
            use_noalloc,
        )
        c2_n = bvt33_load_raw_const(
            w2_base_e + (Int64(nb + Int32(2)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
            lane,
            rate,
            l2_policy,
            use_noalloc,
        )
        c3_n = bvt33_load_raw_const(
            w2_base_e + (Int64(nb + Int32(3)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
            lane,
            rate,
            l2_policy,
            use_noalloc,
        )
        for ks in cutlass.range_constexpr(4):
            k32 = (k128 << Int32(2)) + Int32(ks)
            b_stg = ks & 1
            if k32 >= Int32(2):
                if cutlass.const_expr(b_stg == 0):
                    b3_bar_sync(3, 192)
                else:
                    b3_bar_sync(4, 192)
            if k32 + Int32(1) < n_k32:
                _p8k_fc2_stage_a_m128_2p(
                    s_a,
                    s_sfa,
                    ia_i64,
                    isf_i64,
                    t_off,
                    t_cnt,
                    ptid,
                    (k32 + Int32(1)) & Int32(3),
                    k32 + Int32(1),
                    inter,
                )
            b_off = Uint32(b_stg * 4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            w00, w01 = bvt33_extract_ks_pair8k_const(c0, ks, rate)
            w10, w11 = bvt33_extract_ks_pair8k_const(c1, ks, rate)
            w20, w21 = bvt33_extract_ks_pair8k_const(c2, ks, rate)
            w30, w31 = bvt33_extract_ks_pair8k_const(c3, ks, rate)
            p0, p1 = bvt33_unpack_qmma_pair8k(w00, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(0 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w01, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(1 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w10, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(2 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w11, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(3 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w20, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(4 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w21, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(5 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w30, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(6 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w31, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(7 * 256), p0, p1)
            if k32 + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            if cutlass.const_expr(b_stg == 0):
                b3_bar_arrive(1, 192)
            else:
                b3_bar_arrive(2, 192)
        c0, c1, c2, c3 = c0_n, c1_n, c2_n, c3_n
        k128 = nxt_k128


@cute.jit
def _p8k_fc2_prod_4p_rate(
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
    s_pair: Uint32,
    ia_i64: Int64,
    isf_i64: Int64,
    l2_policy: Uint64,
    inter: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
):
    n_k32 = Int32(inter // 32)
    n_k128 = Int32(inter // 128)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    nb = n16_base + pwarp * Int32(2)
    n8_0 = pwarp * Int32(4)
    c0 = bvt33_load_raw_const(
        w2_base_e + (Int64(nb + Int32(0)) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    c1 = bvt33_load_raw_const(
        w2_base_e + (Int64(nb + Int32(1)) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    k128 = Int32(0)
    while k128 < n_k128:
        nxt_k128 = k128 + Int32(1)
        kn = nxt_k128 if nxt_k128 < n_k128 else k128
        c0_n = bvt33_load_raw_const(
            w2_base_e + (Int64(nb + Int32(0)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
            lane,
            rate,
            l2_policy,
            use_noalloc,
        )
        c1_n = bvt33_load_raw_const(
            w2_base_e + (Int64(nb + Int32(1)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
            lane,
            rate,
            l2_policy,
            use_noalloc,
        )
        for ks in cutlass.range_constexpr(4):
            k32 = (k128 << Int32(2)) + Int32(ks)
            b_stg = ks & 1
            if k32 >= Int32(2):
                if cutlass.const_expr(b_stg == 0):
                    b3_bar_sync(3, 192)
                else:
                    b3_bar_sync(4, 192)
            if k32 + Int32(1) < n_k32:
                _p8k_fc2_stage_a_m64_4p(
                    s_a,
                    s_sfa,
                    ia_i64,
                    isf_i64,
                    t_off,
                    t_cnt,
                    ptid,
                    (k32 + Int32(1)) & Int32(3),
                    k32 + Int32(1),
                    inter,
                )
            b_off = Uint32(b_stg * 4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            w00, w01 = bvt33_extract_ks_pair8k_const(c0, ks, rate)
            w10, w11 = bvt33_extract_ks_pair8k_const(c1, ks, rate)
            p0, p1 = bvt33_unpack_qmma_pair8k(w00, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(0 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w01, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(1 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w10, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(2 * 256), p0, p1)
            p0, p1 = bvt33_unpack_qmma_pair8k(w11, s_pair, rate)
            b33_st_shared_v2_u32(s_b + b_off + Uint32(3 * 256), p0, p1)
            if k32 + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            if cutlass.const_expr(b_stg == 0):
                b3_bar_arrive(1, 192)
            else:
                b3_bar_arrive(2, 192)
        c0, c1 = c0_n, c1_n
        k128 = nxt_k128


@cute.jit
def _p8k_fc2_cons_k32_8m(
    acc,
    s_a: Uint32,
    s_sfa: Uint32,
    s_b: Uint32,
    a_cur: Int32,
    b_stg: Int32,
    n8_base: Int32,
    lane: Int32,
    ld_r_loc: Int32,
    ld_c_hi: Int32,
    sfa_off: Int32,
    m_count: cutlass.Constexpr[int],
    acc_off: cutlass.Constexpr[int],
):
    b_off = Uint32(b_stg * Int32(4096) + ((n8_base * Int32(32) + lane) << Int32(3)))
    b00, b01 = b3_ld_shared_v2_u32(s_b + b_off + Uint32(0 * 256))
    b10, b11 = b3_ld_shared_v2_u32(s_b + b_off + Uint32(1 * 256))
    b20, b21 = b3_ld_shared_v2_u32(s_b + b_off + Uint32(2 * 256))
    b30, b31 = b3_ld_shared_v2_u32(s_b + b_off + Uint32(3 * 256))
    a_stg_base = s_a + Uint32(a_cur * Int32(128 * 32))
    sfa_stg_base = s_sfa + Uint32(a_cur * Int32(128))
    for mi in cutlass.range_constexpr(m_count):
        mr = Int32(mi * 16)
        ld_row = mr + ld_r_loc
        swz = (ld_row >> Int32(2)) & Int32(1)
        a0, a1, a2, a3 = b3_ldmatrix_x4(
            a_stg_base + Uint32((ld_row << Int32(5)) + ((ld_c_hi ^ swz) << Int32(4)))
        )
        sfa = b3_ld_shared_u8(sfa_stg_base + Uint32(mr + sfa_off))
        o = (acc_off + mi) * 16
        res = b33_mma_4x_e4m3_sfb127(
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
        )
        for ii in cutlass.range_constexpr(16):
            acc[o + ii] = res[ii]
        b3_warp_sched_fence()


class Bvt33ZeroF32Kernel:
    """Fast vectorized zero-fill for L2-resident FP32 prefill accumulation buffer."""

    def __init__(
        self, *, hidden: int = 5120, grid_ctas: int = 188, use_pdl: bool = True
    ):
        self.hidden = int(hidden)
        self.grid_ctas = int(grid_ctas)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(self, buf_ptr: cute.Pointer, m_tok: Int32, stream: cuda.CUstream):
        self.kernel(buf_ptr, m_tok).launch(
            grid=(self.grid_ctas, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, buf_ptr: cute.Pointer, m_tok: Int32):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(bidx) * Int32(256) + Int32(tidx)
        stride = Int32(gdim) * Int32(256)
        total_v4 = m_tok * Int32(self.hidden // 4)
        base = Int64(buf_ptr.toint())
        z = Uint32(0)
        i = tid
        while i < total_v4:
            b3_st_global_v4_u32(base + Int64(i) * Int64(16), z, z, z, z)
            i = i + stride
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33CastF32ToBf16Kernel:
    """Convert L2-resident FP32 prefill MoE accumulation buffer to BF16 (optional residual add)."""

    def __init__(
        self,
        *,
        hidden: int = 5120,
        accumulate_output: bool = False,
        grid_ctas: int = 188,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.accumulate_output = bool(accumulate_output)
        self.grid_ctas = int(grid_ctas)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        accum_f32_ptr: cute.Pointer,
        out_bf16_ptr: cute.Pointer,
        m_tok: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(accum_f32_ptr, out_bf16_ptr, m_tok).launch(
            grid=(self.grid_ctas, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, accum_f32_ptr: cute.Pointer, out_bf16_ptr: cute.Pointer, m_tok: Int32
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(bidx) * Int32(256) + Int32(tidx)
        stride = Int32(gdim) * Int32(256)
        total_v4 = m_tok * Int32(self.hidden // 4)
        src_base = Int64(accum_f32_ptr.toint())
        dst_base = Int64(out_bf16_ptr.toint())
        i = tid
        while i < total_v4:
            f0, f1, f2, f3 = b3_ld_cs_v4_f32(src_base + Int64(i) * Int64(16))
            if cutlass.const_expr(self.accumulate_output):
                p0, p1 = b3_ld_cs_v2_u32(dst_base + Int64(i) * Int64(8))
                e0, e1 = b3_unpack_bf16x2_to_f32x2(p0)
                e2, e3 = b3_unpack_bf16x2_to_f32x2(p1)
                f0 = f0 + e0
                f1 = f1 + e1
                f2 = f2 + e2
                f3 = f3 + e3
            o0 = b3_pack_f32x2_to_bf16x2(f0, f1)
            o1 = b3_pack_f32x2_to_bf16x2(f2, f3)
            b3_st_global_v2_u32(dst_base + Int64(i) * Int64(8), o0, o1)
            i = i + stride
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33WsFc2M128Kernel:
    max_rregcount = 168

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        topk: int = 6,
        grid_ctas: int = 376,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 168,
        route_out_fp16: bool = False,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.topk = int(topk)
        self.grid_ctas = int(grid_ctas)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.route_out_fp16 = bool(route_out_fp16)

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
        d_topk_weights_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        accum_f32_ptr: cute.Pointer,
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
            d_topk_weights_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            accum_f32_ptr,
        ).launch(grid=(self.grid_ctas, 1, 1), block=(192, 1, 1), stream=stream)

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
        d_topk_weights_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        accum_f32_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cute.arch.alloc_smem(Uint32, 8592, alignment=16)
        s_a = shared_ptr_to_u32(smem)
        s_sfa = s_a + Uint32(16384)
        s_b = s_sfa + Uint32(512)
        s_route = s_b + Uint32(8192)
        s_wt = s_route + Uint32(512)
        s_meta = s_wt + Uint32(512)
        s_eoff = s_meta + Uint32(32)
        s_pair = s_eoff + Uint32(16)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        _load_pair8k_smem_v4_n(s_pair, lut_ptr, tid, 192)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r_loc = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        l2_policy = create_l2_evict_first_policy()

        meta_i64 = Int64(d_meta_ptr.toint())
        if tid == Int32(0):
            b3_st_shared_i32(
                s_meta + Uint32(24), b3_ld_nc_i32(meta_i64) * Int32(self.hidden // 128)
            )
        cute.arch.sync_threads()

        n_k32 = Int32(self.inter // 32)
        ia_i64 = Int64(d_inter_a_ptr.toint())
        isf_i64 = Int64(d_inter_sf_ptr.toint())
        acc_i64 = Int64(accum_f32_ptr.toint())
        wts_i64 = Int64(d_topk_weights_ptr.toint())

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
                    tok_i = Int32(-1)
                    wt_i = Float32(0.0)
                    if tid < t_cnt_m:
                        rt = b3_ld_nc_i32(
                            Int64(d_sorted_route_ptr.toint())
                            + Int64(t_off_m + tid) * Int64(4)
                        )
                        if rt >= Int32(0):
                            if cutlass.const_expr(self.route_out_fp16):
                                tok_i = rt
                            else:
                                tok_i = rt // Int32(self.topk)
                                wt_i = b3_ld_nc_f32(wts_i64 + Int64(rt) * Int64(4))
                    b3_st_shared_i32(s_route + Uint32(tid << Int32(2)), tok_i)
                    b3_st_shared_f32(s_wt + Uint32(tid << Int32(2)), wt_i)
                cute.arch.sync_threads()

                if is_m64 != Int32(0):
                    if warp >= Int32(2):
                        ptid = tid - Int32(64)
                        pwarp = warp - Int32(2)
                        w2_base_e = Int64(w2_codes_ptr.toint()) + b3_ld_shared_i64(
                            s_eoff
                        )
                        n16_base = n128_m * Int32(8)
                        _p8k_fc2_stage_a_m64_4p(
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
                        if rate_m == Int32(1):
                            _p8k_fc2_prod_4p_rate(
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
                                s_pair,
                                ia_i64,
                                isf_i64,
                                l2_policy,
                                self.inter,
                                1,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(3):
                            _p8k_fc2_prod_4p_rate(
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
                                s_pair,
                                ia_i64,
                                isf_i64,
                                l2_policy,
                                self.inter,
                                3,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(5):
                            _p8k_fc2_prod_4p_rate(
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
                                s_pair,
                                ia_i64,
                                isf_i64,
                                l2_policy,
                                self.inter,
                                5,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(6):
                            _p8k_fc2_prod_4p_rate(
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
                                s_pair,
                                ia_i64,
                                isf_i64,
                                l2_policy,
                                self.inter,
                                6,
                                self.use_noalloc,
                            )
                        else:
                            _p8k_fc2_prod_4p_rate(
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
                                s_pair,
                                ia_i64,
                                isf_i64,
                                l2_policy,
                                self.inter,
                                7,
                                self.use_noalloc,
                            )
                        b3_bar_arrive(5, 192)
                        b3_bar_sync(6, 192)
                        rr = warp
                        while rr < t_cnt_m:
                            tok = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                            if tok >= Int32(0):
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            rr * Int32(128)
                                            + (
                                                (lane << Int32(2))
                                                ^ ((rr & Int32(7)) << Int32(3))
                                            )
                                        )
                                        * Int32(2)
                                    )
                                )
                                if cutlass.const_expr(self.route_out_fp16):
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(2)
                                    b3_st_global_v2_u32(dst, v0, v1)
                                else:
                                    wt = b3_ld_shared_f32(s_wt + Uint32(rr << Int32(2)))
                                    f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                    f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(4)
                                    b33_red_add_f32(dst, f0 * wt)
                                    b33_red_add_f32(dst + Int64(4), f1 * wt)
                                    b33_red_add_f32(dst + Int64(8), f2 * wt)
                                    b33_red_add_f32(dst + Int64(12), f3 * wt)
                            rr = rr + Int32(6)
                    else:
                        acc = cute.make_rmem_tensor((128,), Float32)
                        for ii in cutlass.range_constexpr(128):
                            acc[ii] = Float32(0.0)
                        n8_base = warp * Int32(8)
                        sfa_off = g_id + ((lane & Int32(1)) << Int32(3))
                        k32 = Int32(0)
                        while k32 < n_k32:
                            b_stg = k32 & Int32(1)
                            a_cur = k32 & Int32(3)
                            if b_stg == Int32(0):
                                b3_bar_sync(1, 192)
                            else:
                                b3_bar_sync(2, 192)
                            _p8k_fc2_cons_k32_8m(
                                acc,
                                s_a,
                                s_sfa,
                                s_b,
                                a_cur,
                                b_stg,
                                n8_base,
                                lane,
                                ld_r_loc,
                                ld_c_hi,
                                sfa_off,
                                4,
                                0,
                            )
                            _p8k_fc2_cons_k32_8m(
                                acc,
                                s_a,
                                s_sfa,
                                s_b,
                                a_cur,
                                b_stg,
                                n8_base + Int32(4),
                                lane,
                                ld_r_loc,
                                ld_c_hi,
                                sfa_off,
                                4,
                                4,
                            )
                            if k32 + Int32(2) < n_k32:
                                if b_stg == Int32(0):
                                    b3_bar_arrive(3, 192)
                                else:
                                    b3_bar_arrive(4, 192)
                            k32 = k32 + Int32(1)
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
                                    s_a
                                    + Uint32(
                                        (
                                            r0 * Int32(128)
                                            + (c ^ ((r0 & Int32(7)) << Int32(3)))
                                        )
                                        * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        acc[oa + 0] * rsa0[ni], acc[oa + 1] * rsa1[ni]
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            r1 * Int32(128)
                                            + (c ^ ((r1 & Int32(7)) << Int32(3)))
                                        )
                                        * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        acc[oa + 2] * rsa0[ni], acc[oa + 3] * rsa1[ni]
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            r0 * Int32(128)
                                            + (
                                                (c + Int32(32))
                                                ^ ((r0 & Int32(7)) << Int32(3))
                                            )
                                        )
                                        * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        acc[ob + 0] * rsb0[ni], acc[ob + 1] * rsb1[ni]
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            r1 * Int32(128)
                                            + (
                                                (c + Int32(32))
                                                ^ ((r1 & Int32(7)) << Int32(3))
                                            )
                                        )
                                        * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        acc[ob + 2] * rsb0[ni], acc[ob + 3] * rsb1[ni]
                                    ),
                                )
                        b3_bar_arrive(6, 192)
                        b3_bar_sync(7, 64)
                        rr = warp
                        while rr < t_cnt_m:
                            tok = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                            if tok >= Int32(0):
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            rr * Int32(128)
                                            + (
                                                (lane << Int32(2))
                                                ^ ((rr & Int32(7)) << Int32(3))
                                            )
                                        )
                                        * Int32(2)
                                    )
                                )
                                if cutlass.const_expr(self.route_out_fp16):
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(2)
                                    b3_st_global_v2_u32(dst, v0, v1)
                                else:
                                    wt = b3_ld_shared_f32(s_wt + Uint32(rr << Int32(2)))
                                    f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                    f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(4)
                                    b33_red_add_f32(dst, f0 * wt)
                                    b33_red_add_f32(dst + Int64(4), f1 * wt)
                                    b33_red_add_f32(dst + Int64(8), f2 * wt)
                                    b33_red_add_f32(dst + Int64(12), f3 * wt)
                            rr = rr + Int32(6)
                else:
                    if warp >= Int32(4):
                        ptid = tid - Int32(128)
                        pwarp = warp - Int32(4)
                        w2_base_e = Int64(w2_codes_ptr.toint()) + b3_ld_shared_i64(
                            s_eoff
                        )
                        n16_base = n128_m * Int32(8)
                        _p8k_fc2_stage_a_m128_2p(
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
                        if rate_m == Int32(1):
                            _p8k_fc2_prod_2p_rate(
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
                                s_pair,
                                ia_i64,
                                isf_i64,
                                l2_policy,
                                self.inter,
                                1,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(3):
                            _p8k_fc2_prod_2p_rate(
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
                                s_pair,
                                ia_i64,
                                isf_i64,
                                l2_policy,
                                self.inter,
                                3,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(5):
                            _p8k_fc2_prod_2p_rate(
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
                                s_pair,
                                ia_i64,
                                isf_i64,
                                l2_policy,
                                self.inter,
                                5,
                                self.use_noalloc,
                            )
                        elif rate_m == Int32(6):
                            _p8k_fc2_prod_2p_rate(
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
                                s_pair,
                                ia_i64,
                                isf_i64,
                                l2_policy,
                                self.inter,
                                6,
                                self.use_noalloc,
                            )
                        else:
                            _p8k_fc2_prod_2p_rate(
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
                                s_pair,
                                ia_i64,
                                isf_i64,
                                l2_policy,
                                self.inter,
                                7,
                                self.use_noalloc,
                            )
                        b3_bar_arrive(5, 192)
                        b3_bar_sync(6, 192)
                        rr = warp
                        while rr < Int32(64):
                            tok = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                            if tok >= Int32(0):
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            rr * Int32(128)
                                            + (
                                                (lane << Int32(2))
                                                ^ ((rr & Int32(7)) << Int32(3))
                                            )
                                        )
                                        * Int32(2)
                                    )
                                )
                                if cutlass.const_expr(self.route_out_fp16):
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(2)
                                    b3_st_global_v2_u32(dst, v0, v1)
                                else:
                                    wt = b3_ld_shared_f32(s_wt + Uint32(rr << Int32(2)))
                                    f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                    f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(4)
                                    b33_red_add_f32(dst, f0 * wt)
                                    b33_red_add_f32(dst + Int64(4), f1 * wt)
                                    b33_red_add_f32(dst + Int64(8), f2 * wt)
                                    b33_red_add_f32(dst + Int64(12), f3 * wt)
                            rr = rr + Int32(6)
                        b3_bar_arrive(5, 192)
                        b3_bar_sync(6, 192)
                        cnt1 = t_cnt_m - Int32(64)
                        rr = warp
                        while rr < cnt1:
                            tok = b3_ld_shared_i32(
                                s_route + Uint32((Int32(64) + rr) << Int32(2))
                            )
                            if tok >= Int32(0):
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            rr * Int32(128)
                                            + (
                                                (lane << Int32(2))
                                                ^ ((rr & Int32(7)) << Int32(3))
                                            )
                                        )
                                        * Int32(2)
                                    )
                                )
                                if cutlass.const_expr(self.route_out_fp16):
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(2)
                                    b3_st_global_v2_u32(dst, v0, v1)
                                else:
                                    wt = b3_ld_shared_f32(
                                        s_wt + Uint32((Int32(64) + rr) << Int32(2))
                                    )
                                    f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                    f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(4)
                                    b33_red_add_f32(dst, f0 * wt)
                                    b33_red_add_f32(dst + Int64(4), f1 * wt)
                                    b33_red_add_f32(dst + Int64(8), f2 * wt)
                                    b33_red_add_f32(dst + Int64(12), f3 * wt)
                            rr = rr + Int32(6)
                    else:
                        acc = cute.make_rmem_tensor((128,), Float32)
                        for ii in cutlass.range_constexpr(128):
                            acc[ii] = Float32(0.0)
                        n8_base = warp * Int32(4)
                        sfa_off = g_id + ((lane & Int32(1)) << Int32(3))
                        k32 = Int32(0)
                        while k32 < n_k32:
                            b_stg = k32 & Int32(1)
                            a_cur = k32 & Int32(3)
                            if b_stg == Int32(0):
                                b3_bar_sync(1, 192)
                            else:
                                b3_bar_sync(2, 192)
                            _p8k_fc2_cons_k32_8m(
                                acc,
                                s_a,
                                s_sfa,
                                s_b,
                                a_cur,
                                b_stg,
                                n8_base,
                                lane,
                                ld_r_loc,
                                ld_c_hi,
                                sfa_off,
                                8,
                                0,
                            )
                            if k32 + Int32(2) < n_k32:
                                if b_stg == Int32(0):
                                    b3_bar_arrive(3, 192)
                                else:
                                    b3_bar_arrive(4, 192)
                            k32 = k32 + Int32(1)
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
                                    s_a
                                    + Uint32(
                                        (
                                            r0 * Int32(128)
                                            + (c ^ ((r0 & Int32(7)) << Int32(3)))
                                        )
                                        * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        acc[o + 0] * rs0[ni], acc[o + 1] * rs1[ni]
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            r1 * Int32(128)
                                            + (c ^ ((r1 & Int32(7)) << Int32(3)))
                                        )
                                        * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        acc[o + 2] * rs0[ni], acc[o + 3] * rs1[ni]
                                    ),
                                )
                        b3_bar_arrive(6, 192)
                        b3_bar_sync(7, 128)
                        rr = warp
                        while rr < Int32(64):
                            tok = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                            if tok >= Int32(0):
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            rr * Int32(128)
                                            + (
                                                (lane << Int32(2))
                                                ^ ((rr & Int32(7)) << Int32(3))
                                            )
                                        )
                                        * Int32(2)
                                    )
                                )
                                if cutlass.const_expr(self.route_out_fp16):
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(2)
                                    b3_st_global_v2_u32(dst, v0, v1)
                                else:
                                    wt = b3_ld_shared_f32(s_wt + Uint32(rr << Int32(2)))
                                    f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                    f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(4)
                                    b33_red_add_f32(dst, f0 * wt)
                                    b33_red_add_f32(dst + Int64(4), f1 * wt)
                                    b33_red_add_f32(dst + Int64(8), f2 * wt)
                                    b33_red_add_f32(dst + Int64(12), f3 * wt)
                            rr = rr + Int32(6)
                        b3_bar_sync(5, 192)
                        for mi in cutlass.range_constexpr(4):
                            r0 = Int32(mi * 16) + g_id
                            r1 = r0 + Int32(8)
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                o = (mi + 4) * 16 + ni * 4
                                b3_st_shared_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            r0 * Int32(128)
                                            + (c ^ ((r0 & Int32(7)) << Int32(3)))
                                        )
                                        * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        acc[o + 0] * rs0[ni], acc[o + 1] * rs1[ni]
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            r1 * Int32(128)
                                            + (c ^ ((r1 & Int32(7)) << Int32(3)))
                                        )
                                        * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        acc[o + 2] * rs0[ni], acc[o + 3] * rs1[ni]
                                    ),
                                )
                        b3_bar_arrive(6, 192)
                        b3_bar_sync(7, 128)
                        cnt1 = t_cnt_m - Int32(64)
                        rr = warp
                        while rr < cnt1:
                            tok = b3_ld_shared_i32(
                                s_route + Uint32((Int32(64) + rr) << Int32(2))
                            )
                            if tok >= Int32(0):
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (
                                            rr * Int32(128)
                                            + (
                                                (lane << Int32(2))
                                                ^ ((rr & Int32(7)) << Int32(3))
                                            )
                                        )
                                        * Int32(2)
                                    )
                                )
                                if cutlass.const_expr(self.route_out_fp16):
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(2)
                                    b3_st_global_v2_u32(dst, v0, v1)
                                else:
                                    wt = b3_ld_shared_f32(
                                        s_wt + Uint32((Int32(64) + rr) << Int32(2))
                                    )
                                    f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                    f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64(
                                            (n128_m << Int32(7)) + (lane << Int32(2))
                                        )
                                    ) * Int64(4)
                                    b33_red_add_f32(dst, f0 * wt)
                                    b33_red_add_f32(dst + Int64(4), f1 * wt)
                                    b33_red_add_f32(dst + Int64(8), f2 * wt)
                                    b33_red_add_f32(dst + Int64(12), f3 * wt)
                            rr = rr + Int32(6)
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
