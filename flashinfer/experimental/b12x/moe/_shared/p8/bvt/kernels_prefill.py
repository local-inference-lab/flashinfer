# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 BVT v3.3 PAIR8K Warp-Specialized Prefill Kernels (Regime 2: M > 128).

Implements:
  - BvtWsFc1M128SiluKernel (12 warps = 4P + 8C, adaptive M64/M128, 41.0 KiB SMEM, 0 spills)
  - BvtWsFc2M128Kernel     (6 warps = 2P + 4C / 4P + 2C, 2 CTAs/SM, 33.0 KiB SMEM, 0 spills)

100% single-plane E4M3xE4M3 across all 6 rates {0=R150, 1=R200, 3=R250, 5=R300, 6=R350, 7=R400}:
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
    b3_atomic_add_global_i32,
    b3_bar_arrive,
    b3_bar_sync,
    b3_cp_async_16b_cg,
    b3_cp_async_16b_cg_zfill0,
    b3_cp_async_commit,
    b3_cp_async_wait,
    b3_f32x4_to_e4m3x4,
    b3_fabs_f32,
    b3_fmax_f32,
    b3_had128_warp4,
    b3_had128_or_64_warp4,
    b3_k32_perm_warp4,
    b3_ld_cs_v2_u32,
    b3_ld_cs_v4_f32,
    b3_ld_nc_f16_as_f32,
    b3_ld_nc_f32,
    b3_ld_nc_i32,
    b3_ld_nc_i64,
    b3_ld_nc_u32,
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
    b3_st_global_u32,
    b3_st_global_u8,
    b3_st_global_v2_u32,
    b3_st_global_v4_u32,
    b3_st_shared_f32,
    b3_st_shared_i32,
    b3_st_shared_i64,
    b3_st_shared_u32,
    b3_st_shared_u8,
    b3_unpack_bf16x2_to_f32x2,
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
    b3_act_gate,
    b3_act_gated,
    b3_act_ungated,
    b3_act_up,
    b33_ld_shared_v4_u32,
    b33_mma_4x_e4m3_sfb_const,
    b33_pack_f32x2_to_bf16x2,
    b33_red_add_v4_bf16x2_16b,
    b33_red_add_v4_f32,
    b33_st_shared_v2_u32,
    bvt_extract_ks_pair8k_const,
    bvt_halo_n32k64_const,
    bvt_ldg_n32k64_raw,
    bvt_load_codebook_smem_v4_n,
    bvt_load_raw_const,
    bvt_load_slice_4x32_const,
    bvt_load_n32k64_const,
    bvt_unpack_4x32_qmma_ni,
    bvt_unpack_n32k64_qmma_ni,
    bvt_unpack_qmma_pair8k,
    create_l2_evict_first_policy,
    dual2_plane_params,
)


WS_FC1_BASE_SMEM_U32 = 8464
WS_FC2_BASE_SMEM_U32 = 6544
WS_FC2_1PASS_BASE_SMEM_U32 = 8464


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
# 1. FC1 Warp-Specialized 4P+8C (384T) Adaptive M64/M128 (41.0 KiB SMEM)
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
def _st_n32k64_4ni(
    s_dst: Uint32,
    b_off: Uint32,
    sl,
    s_pair: Uint32,
    rate: cutlass.Constexpr[int],
    bit_base: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
):
    for ni in cutlass.range_constexpr(4):
        p0, p1 = bvt_unpack_n32k64_qmma_ni(
            sl,
            s_pair,
            ni,
            rate,
            bit_base,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed=rate_s_bits_packed,
        )
        b33_st_shared_v2_u32(s_dst + b_off + Uint32(ni * 256), p0, p1)


@cute.jit
def _p8k_fc1_prod_1plane_rate(
    w1_base_e: Int64,
    n16_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    is_m64: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_b_plane: Uint32,
    s_tok: Uint32,
    s_pair: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    l2_policy: Uint64,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "hash_msb_d2",
    sb_bytes_override: cutlass.Constexpr[int] = 0,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    exact_n128: cutlass.Constexpr[bool] = False,
    stage_a: cutlass.Constexpr[bool] = True,
    n_n32_lim: Int32 = Int32(0),
    tile_layout: cutlass.Constexpr[str] = "hyb_n32k64",
):
    """Single-plane producer for adaptive 8P+4C M64 WsFc1 (hyb_n32k64 k64+1 & n16k128 k128+1 prefetch)."""
    n_k32 = Int32(hidden // 32)
    n8_0 = pwarp * Int32(4)
    if cutlass.const_expr(str(tile_layout) == "n16k128"):
        n_k128 = Int32(hidden // 128)
        sb_bytes = Int64(
            int(sb_bytes_override)
            if int(sb_bytes_override) > 0
            else P8K_RATE_SB_BYTES[int(rate)]
        )
        n0 = pwarp * Int32(2)
        n1 = n0 + Int32(1)
        c0 = bvt_load_raw_const(
            w1_base_e + (Int64(n16_base + n0) * Int64(n_k128)) * sb_bytes,
            lane,
            rate,
            l2_policy,
            use_noalloc,
        )
        c1 = bvt_load_raw_const(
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
            for ks in cutlass.range_constexpr(4):
                k32 = (k128 << Int32(2)) + Int32(ks)
                b_stg = ks & 1
                if k32 >= Int32(2):
                    if cutlass.const_expr(b_stg == 0):
                        b3_bar_sync(3, 384)
                    else:
                        b3_bar_sync(4, 384)
                if cutlass.const_expr(stage_a):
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
                b_off = Uint32(b_stg * 4096) + Uint32(
                    (n8_0 * Int32(32) + lane) << Int32(3)
                )
                w00, w01 = bvt_extract_ks_pair8k_const(c0, ks, rate, sign_xor_mode)
                w10, w11 = bvt_extract_ks_pair8k_const(c1, ks, rate, sign_xor_mode)
                if cutlass.const_expr(ks == 3):
                    c0 = bvt_load_raw_const(
                        w1_base_e
                        + (Int64(n16_base + n0) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                        lane,
                        rate,
                        l2_policy,
                        use_noalloc,
                    )
                    c1 = bvt_load_raw_const(
                        w1_base_e
                        + (Int64(n16_base + n1) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                        lane,
                        rate,
                        l2_policy,
                        use_noalloc,
                    )
                p0, p1 = bvt_unpack_qmma_pair8k(
                    w00, s_pair, rate, lut_entries, sign_xor_mode
                )
                b33_st_shared_v2_u32(s_b_plane + b_off + Uint32(0 * 256), p0, p1)
                p0, p1 = bvt_unpack_qmma_pair8k(
                    w01, s_pair, rate, lut_entries, sign_xor_mode
                )
                b33_st_shared_v2_u32(s_b_plane + b_off + Uint32(1 * 256), p0, p1)
                p0, p1 = bvt_unpack_qmma_pair8k(
                    w10, s_pair, rate, lut_entries, sign_xor_mode
                )
                b33_st_shared_v2_u32(s_b_plane + b_off + Uint32(2 * 256), p0, p1)
                p0, p1 = bvt_unpack_qmma_pair8k(
                    w11, s_pair, rate, lut_entries, sign_xor_mode
                )
                b33_st_shared_v2_u32(s_b_plane + b_off + Uint32(3 * 256), p0, p1)
                if cutlass.const_expr(stage_a):
                    if k32 + Int32(1) < n_k32:
                        b3_cp_async_wait(1)
                    else:
                        b3_cp_async_wait(0)
                if cutlass.const_expr(b_stg == 0):
                    b3_bar_arrive(1, 384)
                else:
                    b3_bar_arrive(2, 384)
            k128 = nxt_k128
        return
    sb64_bytes = Int64(
        int(sb_bytes_override)
        if int(sb_bytes_override) > 0
        else N32K64_RATE_SB_BYTES[int(rate)]
    )
    k_step = N32K64_RATE_KSTEP[int(rate)]
    bb_hi = 16 if (k_step & 1) != 0 else 0
    n_words = N32K64_RATE_SB_BYTES[int(rate)] // 128
    n32_p = (n16_base >> Int32(1)) + pwarp
    valid_n = (
        (n32_p < n_n32_lim)
        if cutlass.const_expr(not exact_n128)
        else (n32_p >= Int32(0))
    )
    n_k64 = Int32((hidden + 63) // 64)
    row_base = (
        w1_base_e
        + Int64(n32_p if (cutlass.const_expr(exact_n128) or valid_n) else Int32(0))
        * Int64(n_k64)
        * sb64_bytes
    )
    # Peel k64=0 raw LDG (evict_first=False: L1::no_allocate, hot experts stay in 96 MiB L2)
    cur_buf = cute.make_rmem_tensor((n_words,), Uint32)
    raw0 = bvt_ldg_n32k64_raw(row_base, lane, rate, l2_policy, use_noalloc, False)
    for wi in cutlass.range_constexpr(n_words):
        cur_buf[wi] = raw0[wi]

    k64 = Int32(0)
    while k64 < n_k64:
        k32_a = k64 << Int32(1)
        k32_b = k32_a + Int32(1)
        raw_cur = tuple(cur_buf[wi] for wi in range(n_words))
        # Issue k64+1 LDG.E.128 BEFORE bar_sync(3) & unpack -> hides Cold-L2 GDDR7 latency!
        if k64 + Int32(1) < n_k64:
            raw_nxt = bvt_ldg_n32k64_raw(
                row_base + Int64(k64 + Int32(1)) * sb64_bytes,
                lane,
                rate,
                l2_policy,
                use_noalloc,
                False,
            )
            for wi in cutlass.range_constexpr(n_words):
                cur_buf[wi] = raw_nxt[wi]
        # --- ks = 0 (k32_a, b_stg = 0) ---
        if k32_a >= Int32(2):
            b3_bar_sync(3, 384)
        if cutlass.const_expr(stage_a):
            if k32_a + Int32(1) < n_k32:
                _p8k_fc1_stage_a_4p(
                    s_a,
                    s_sfa,
                    s_tok,
                    packed_a_i64,
                    scale_flat_i64,
                    ptid,
                    (k32_a + Int32(1)) & Int32(3),
                    k32_a + Int32(1),
                    is_m64,
                    hidden,
                )
        b_off0 = Uint32((n8_0 * Int32(32) + lane) << Int32(3))
        sl_a, sl_b = bvt_halo_n32k64_const(raw_cur, lane, rate)
        if cutlass.const_expr(exact_n128) or valid_n:
            _st_n32k64_4ni(
                s_b_plane,
                b_off0,
                sl_a,
                s_pair,
                rate,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
        else:
            for ni in cutlass.range_constexpr(4):
                b33_st_shared_v2_u32(
                    s_b_plane + b_off0 + Uint32(ni * 256), Uint32(0), Uint32(0)
                )
        if cutlass.const_expr(stage_a):
            if k32_a + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
        b3_bar_arrive(1, 384)
        # --- ks = 1 (k32_b, b_stg = 1) ---
        if k32_b < n_k32:
            if k32_b >= Int32(2):
                b3_bar_sync(4, 384)
            if cutlass.const_expr(stage_a):
                if k32_b + Int32(1) < n_k32:
                    _p8k_fc1_stage_a_4p(
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        ptid,
                        (k32_b + Int32(1)) & Int32(3),
                        k32_b + Int32(1),
                        is_m64,
                        hidden,
                    )
            b_off1 = Uint32(4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            if cutlass.const_expr(exact_n128) or valid_n:
                _st_n32k64_4ni(
                    s_b_plane,
                    b_off1,
                    sl_b,
                    s_pair,
                    rate,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
            else:
                for ni in cutlass.range_constexpr(4):
                    b33_st_shared_v2_u32(
                        s_b_plane + b_off1 + Uint32(ni * 256), Uint32(0), Uint32(0)
                    )
            if cutlass.const_expr(stage_a):
                if k32_b + Int32(1) < n_k32:
                    b3_cp_async_wait(1)
                else:
                    b3_cp_async_wait(0)
            b3_bar_arrive(2, 384)
        k64 = k64 + Int32(1)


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
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
    gated: cutlass.Constexpr[bool] = True,
    sb_bytes_override: cutlass.Constexpr[int] = 0,
    tile_layout: cutlass.Constexpr[str] = "n16k128",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    exact_n128: cutlass.Constexpr[bool] = False,
):
    n_k32 = Int32(hidden // 32)
    n8_0 = pwarp * Int32(4)
    if cutlass.const_expr(str(tile_layout) == "hyb_n32k64"):
        sb64_bytes = Int64(
            int(sb_bytes_override)
            if int(sb_bytes_override) > 0
            else N32K64_RATE_SB_BYTES[int(rate)]
        )
        k_step = N32K64_RATE_KSTEP[int(rate)]
        bb_hi = 16 if (k_step & 1) != 0 else 0
        n_words = N32K64_RATE_SB_BYTES[int(rate)] // 128
        n32_g = (n16_g_base >> Int32(1)) + pwarp
        n32_u = (n16_u_base >> Int32(1)) + pwarp
        n_n32_lim = (n16_u_base - n16_g_base) >> Int32(1)
        valid_n = (
            (n32_g < n_n32_lim)
            if cutlass.const_expr(gated or (not exact_n128))
            else (n32_g >= Int32(0))
        )
        n_k64 = Int32((hidden + 63) // 64)
        if cutlass.const_expr(str(sign_xor_mode) != "pair_msb_swap" or (not gated)):
            row_g = (
                w1_base_e
                + Int64(
                    n32_g if (cutlass.const_expr(exact_n128) or valid_n) else Int32(0)
                )
                * Int64(n_k64)
                * sb64_bytes
            )
            row_u = (
                w1_base_e
                + Int64(
                    n32_u if (cutlass.const_expr(exact_n128) or valid_n) else Int32(0)
                )
                * Int64(n_k64)
                * sb64_bytes
            )
            # Peel k64=0 raw LDGs (evict_first=False: L1::no_allocate, hot experts stay in 96 MiB L2)
            cur_g = cute.make_rmem_tensor((n_words,), Uint32)
            cur_u = cute.make_rmem_tensor((n_words,), Uint32)
            raw_g0 = bvt_ldg_n32k64_raw(
                row_g, lane, rate, l2_policy, use_noalloc, False
            )
            for wi in cutlass.range_constexpr(n_words):
                cur_g[wi] = raw_g0[wi]
            if cutlass.const_expr(gated):
                raw_u0 = bvt_ldg_n32k64_raw(
                    row_u, lane, rate, l2_policy, use_noalloc, False
                )
                for wi in cutlass.range_constexpr(n_words):
                    cur_u[wi] = raw_u0[wi]
            k64 = Int32(0)
            while k64 < n_k64:
                k32_a = k64 << Int32(1)
                k32_b = k32_a + Int32(1)
                raw_g = tuple(cur_g[wi] for wi in range(n_words))
                raw_u = tuple(cur_u[wi] for wi in range(n_words))
                # Issue k64+1 Gate & Up LDG.E.128 BEFORE bar_sync(3) & unpack -> hides GDDR7 latency!
                if k64 + Int32(1) < n_k64:
                    nxt_off = Int64(k64 + Int32(1)) * sb64_bytes
                    ng = bvt_ldg_n32k64_raw(
                        row_g + nxt_off, lane, rate, l2_policy, use_noalloc, False
                    )
                    for wi in cutlass.range_constexpr(n_words):
                        cur_g[wi] = ng[wi]
                    if cutlass.const_expr(gated):
                        nu = bvt_ldg_n32k64_raw(
                            row_u + nxt_off, lane, rate, l2_policy, use_noalloc, False
                        )
                        for wi in cutlass.range_constexpr(n_words):
                            cur_u[wi] = nu[wi]
                # --- ks = 0 (k32_a, b_stg = 0) ---
                if k32_a >= Int32(2):
                    b3_bar_sync(3, 384)
                if k32_a + Int32(1) < n_k32:
                    _p8k_fc1_stage_a_4p(
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        ptid,
                        (k32_a + Int32(1)) & Int32(3),
                        k32_a + Int32(1),
                        is_m64,
                        hidden,
                    )
                b_off0 = Uint32((n8_0 * Int32(32) + lane) << Int32(3))
                slg_a, slg_b = bvt_halo_n32k64_const(raw_g, lane, rate)
                if cutlass.const_expr(exact_n128):
                    _st_n32k64_4ni(
                        s_bg,
                        b_off0,
                        slg_a,
                        s_pair,
                        rate,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed,
                    )
                    if cutlass.const_expr(gated):
                        slu_a, slu_b = bvt_halo_n32k64_const(raw_u, lane, rate)
                        _st_n32k64_4ni(
                            s_bu,
                            b_off0,
                            slu_a,
                            s_pair,
                            rate,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed,
                        )
                else:
                    if cutlass.const_expr(gated):
                        slu_a, slu_b = bvt_halo_n32k64_const(raw_u, lane, rate)
                    if valid_n:
                        _st_n32k64_4ni(
                            s_bg,
                            b_off0,
                            slg_a,
                            s_pair,
                            rate,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed,
                        )
                        if cutlass.const_expr(gated):
                            _st_n32k64_4ni(
                                s_bu,
                                b_off0,
                                slu_a,
                                s_pair,
                                rate,
                                0,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed,
                            )
                    else:
                        for ni in cutlass.range_constexpr(4):
                            b33_st_shared_v2_u32(
                                s_bg + b_off0 + Uint32(ni * 256), Uint32(0), Uint32(0)
                            )
                            if cutlass.const_expr(gated):
                                b33_st_shared_v2_u32(
                                    s_bu + b_off0 + Uint32(ni * 256),
                                    Uint32(0),
                                    Uint32(0),
                                )
                if k32_a + Int32(1) < n_k32:
                    b3_cp_async_wait(1)
                else:
                    b3_cp_async_wait(0)
                b3_bar_arrive(1, 384)
                # --- ks = 1 (k32_b, b_stg = 1) ---
                if k32_b < n_k32:
                    if k32_b >= Int32(2):
                        b3_bar_sync(4, 384)
                    if k32_b + Int32(1) < n_k32:
                        _p8k_fc1_stage_a_4p(
                            s_a,
                            s_sfa,
                            s_tok,
                            packed_a_i64,
                            scale_flat_i64,
                            ptid,
                            (k32_b + Int32(1)) & Int32(3),
                            k32_b + Int32(1),
                            is_m64,
                            hidden,
                        )
                    b_off1 = Uint32(4096) + Uint32(
                        (n8_0 * Int32(32) + lane) << Int32(3)
                    )
                    if cutlass.const_expr(exact_n128) or valid_n:
                        _st_n32k64_4ni(
                            s_bg,
                            b_off1,
                            slg_b,
                            s_pair,
                            rate,
                            bb_hi,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed,
                        )
                        if cutlass.const_expr(gated):
                            _st_n32k64_4ni(
                                s_bu,
                                b_off1,
                                slu_b,
                                s_pair,
                                rate,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed,
                            )
                    else:
                        for ni in cutlass.range_constexpr(4):
                            b33_st_shared_v2_u32(
                                s_bg + b_off1 + Uint32(ni * 256), Uint32(0), Uint32(0)
                            )
                            if cutlass.const_expr(gated):
                                b33_st_shared_v2_u32(
                                    s_bu + b_off1 + Uint32(ni * 256),
                                    Uint32(0),
                                    Uint32(0),
                                )
                    if k32_b + Int32(1) < n_k32:
                        b3_cp_async_wait(1)
                    else:
                        b3_cp_async_wait(0)
                    b3_bar_arrive(2, 384)
                k64 = k64 + Int32(1)
            return
        # Vernier (pair_msb_swap) staggered 4P path to preserve 0 B spills on dual2!
        k64 = Int32(0)
        while k64 < n_k64:
            k32_a = k64 << Int32(1)
            k32_b = k32_a + Int32(1)
            sbg = (
                w1_base_e
                + (Int64(n32_g if valid_n else Int32(0)) * Int64(n_k64) + Int64(k64))
                * sb64_bytes
            )
            slg_a, slg_b = bvt_load_n32k64_const(
                sbg, lane, rate, l2_policy, use_noalloc, False
            )
            if k32_a >= Int32(2):
                b3_bar_sync(3, 384)
            if k32_a + Int32(1) < n_k32:
                _p8k_fc1_stage_a_4p(
                    s_a,
                    s_sfa,
                    s_tok,
                    packed_a_i64,
                    scale_flat_i64,
                    ptid,
                    (k32_a + Int32(1)) & Int32(3),
                    k32_a + Int32(1),
                    is_m64,
                    hidden,
                )
            b_off0 = Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            if valid_n:
                _st_n32k64_4ni(
                    s_bg,
                    b_off0,
                    slg_a,
                    s_pair,
                    rate,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
            else:
                for ni in cutlass.range_constexpr(4):
                    b33_st_shared_v2_u32(
                        s_bg + b_off0 + Uint32(ni * 256), Uint32(0), Uint32(0)
                    )
            if cutlass.const_expr(gated):
                sbu = (
                    w1_base_e
                    + (
                        Int64(n32_u if valid_n else Int32(0)) * Int64(n_k64)
                        + Int64(k64)
                    )
                    * sb64_bytes
                )
                slu_a, slu_b = bvt_load_n32k64_const(
                    sbu, lane, rate, l2_policy, use_noalloc, False
                )
                if valid_n:
                    _st_n32k64_4ni(
                        s_bu,
                        b_off0,
                        slu_a,
                        s_pair,
                        rate,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed,
                    )
                else:
                    for ni in cutlass.range_constexpr(4):
                        b33_st_shared_v2_u32(
                            s_bu + b_off0 + Uint32(ni * 256), Uint32(0), Uint32(0)
                        )
            if k32_a + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            b3_bar_arrive(1, 384)
            if k32_b < n_k32:
                if k32_b >= Int32(2):
                    b3_bar_sync(4, 384)
                if k32_b + Int32(1) < n_k32:
                    _p8k_fc1_stage_a_4p(
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        ptid,
                        (k32_b + Int32(1)) & Int32(3),
                        k32_b + Int32(1),
                        is_m64,
                        hidden,
                    )
                b_off1 = Uint32(4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
                if valid_n:
                    _st_n32k64_4ni(
                        s_bg,
                        b_off1,
                        slg_b,
                        s_pair,
                        rate,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed,
                    )
                    if cutlass.const_expr(gated):
                        _st_n32k64_4ni(
                            s_bu,
                            b_off1,
                            slu_b,
                            s_pair,
                            rate,
                            bb_hi,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed,
                        )
                else:
                    for ni in cutlass.range_constexpr(4):
                        b33_st_shared_v2_u32(
                            s_bg + b_off1 + Uint32(ni * 256), Uint32(0), Uint32(0)
                        )
                        if cutlass.const_expr(gated):
                            b33_st_shared_v2_u32(
                                s_bu + b_off1 + Uint32(ni * 256), Uint32(0), Uint32(0)
                            )
                if k32_b + Int32(1) < n_k32:
                    b3_cp_async_wait(1)
                else:
                    b3_cp_async_wait(0)
                b3_bar_arrive(2, 384)
            k64 = k64 + Int32(1)
        return
    if cutlass.const_expr(str(tile_layout) == "hyb_4x32"):
        r_in_8 = lane >> Int32(2)
        t4 = lane & Int32(3)
        ring_bytes = Int64(8 * P8K_RATE_KSTEP[int(rate)])
        sb32_bytes = Int64(
            int(sb_bytes_override)
            if int(sb_bytes_override) > 0
            else HYB4X32_RATE_SB32_BYTES[int(rate)]
        )
        n32_g = (n16_g_base >> Int32(1)) + pwarp
        n32_u = (n16_u_base >> Int32(1)) + pwarp
        n_k64 = Int32((hidden // 32 + 1) // 2)
        k64 = Int32(0)
        while k64 < n_k64:
            for ks in cutlass.range_constexpr(2):
                k32 = (k64 << Int32(1)) + Int32(ks)
                if k32 < n_k32:
                    b_stg = ks
                    rg = (
                        w1_base_e
                        + (Int64(n32_g) * Int64(n_k32) + Int64(k32)) * sb32_bytes
                        + Int64(r_in_8) * ring_bytes
                    )
                    sl_g = bvt_load_slice_4x32_const(
                        rg, t4, rate, l2_policy, use_noalloc
                    )
                    if cutlass.const_expr(gated):
                        ru = (
                            w1_base_e
                            + (Int64(n32_u) * Int64(n_k32) + Int64(k32)) * sb32_bytes
                            + Int64(r_in_8) * ring_bytes
                        )
                        sl_u = bvt_load_slice_4x32_const(
                            ru, t4, rate, l2_policy, use_noalloc
                        )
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
                    b_off = Uint32(b_stg * 4096) + Uint32(
                        (n8_0 * Int32(32) + lane) << Int32(3)
                    )
                    for ni in cutlass.range_constexpr(4):
                        p0, p1 = bvt_unpack_4x32_qmma_ni(
                            sl_g, s_pair, ni, rate, lut_entries, sign_xor_mode
                        )
                        b33_st_shared_v2_u32(s_bg + b_off + Uint32(ni * 256), p0, p1)
                    if cutlass.const_expr(gated):
                        for ni in cutlass.range_constexpr(4):
                            p0, p1 = bvt_unpack_4x32_qmma_ni(
                                sl_u, s_pair, ni, rate, lut_entries, sign_xor_mode
                            )
                            b33_st_shared_v2_u32(
                                s_bu + b_off + Uint32(ni * 256), p0, p1
                            )
                    if k32 + Int32(1) < n_k32:
                        b3_cp_async_wait(1)
                    else:
                        b3_cp_async_wait(0)
                    if cutlass.const_expr(b_stg == 0):
                        b3_bar_arrive(1, 384)
                    else:
                        b3_bar_arrive(2, 384)
            k64 = k64 + Int32(1)
        return
    n_k128 = Int32(hidden // 128)
    sb_bytes = Int64(
        int(sb_bytes_override)
        if int(sb_bytes_override) > 0
        else P8K_RATE_SB_BYTES[int(rate)]
    )
    n0 = pwarp * Int32(2)
    n1 = n0 + Int32(1)

    cg0 = bvt_load_raw_const(
        w1_base_e + (Int64(n16_g_base + n0) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    cg1 = bvt_load_raw_const(
        w1_base_e + (Int64(n16_g_base + n1) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    cu0 = (
        bvt_load_raw_const(
            w1_base_e + (Int64(n16_u_base + n0) * Int64(n_k128)) * sb_bytes,
            lane,
            rate,
            l2_policy,
            use_noalloc,
        )
        if cutlass.const_expr(gated)
        else cg0
    )
    cu1 = (
        bvt_load_raw_const(
            w1_base_e + (Int64(n16_u_base + n1) * Int64(n_k128)) * sb_bytes,
            lane,
            rate,
            l2_policy,
            use_noalloc,
        )
        if cutlass.const_expr(gated)
        else cg1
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
            g00, g01 = bvt_extract_ks_pair8k_const(cg0, ks, rate, sign_xor_mode)
            g10, g11 = bvt_extract_ks_pair8k_const(cg1, ks, rate, sign_xor_mode)
            if cutlass.const_expr(gated):
                u00, u01 = bvt_extract_ks_pair8k_const(cu0, ks, rate, sign_xor_mode)
                u10, u11 = bvt_extract_ks_pair8k_const(cu1, ks, rate, sign_xor_mode)
            if cutlass.const_expr(ks == 3):
                # Reuse dead raw register slots right after ks=3 extraction to overlap k128+1 loads.
                cg0 = bvt_load_raw_const(
                    w1_base_e
                    + (Int64(n16_g_base + n0) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
                cg1 = bvt_load_raw_const(
                    w1_base_e
                    + (Int64(n16_g_base + n1) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
                if cutlass.const_expr(gated):
                    cu0 = bvt_load_raw_const(
                        w1_base_e
                        + (Int64(n16_u_base + n0) * Int64(n_k128) + Int64(kn))
                        * sb_bytes,
                        lane,
                        rate,
                        l2_policy,
                        use_noalloc,
                    )
                    cu1 = bvt_load_raw_const(
                        w1_base_e
                        + (Int64(n16_u_base + n1) * Int64(n_k128) + Int64(kn))
                        * sb_bytes,
                        lane,
                        rate,
                        l2_policy,
                        use_noalloc,
                    )
            p0, p1 = bvt_unpack_qmma_pair8k(
                g00, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_bg + b_off + Uint32(0 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                g01, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_bg + b_off + Uint32(1 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                g10, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_bg + b_off + Uint32(2 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                g11, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_bg + b_off + Uint32(3 * 256), p0, p1)
            if cutlass.const_expr(gated):
                p0, p1 = bvt_unpack_qmma_pair8k(
                    u00, s_pair, rate, lut_entries, sign_xor_mode
                )
                b33_st_shared_v2_u32(s_bu + b_off + Uint32(0 * 256), p0, p1)
                p0, p1 = bvt_unpack_qmma_pair8k(
                    u01, s_pair, rate, lut_entries, sign_xor_mode
                )
                b33_st_shared_v2_u32(s_bu + b_off + Uint32(1 * 256), p0, p1)
                p0, p1 = bvt_unpack_qmma_pair8k(
                    u10, s_pair, rate, lut_entries, sign_xor_mode
                )
                b33_st_shared_v2_u32(s_bu + b_off + Uint32(2 * 256), p0, p1)
                p0, p1 = bvt_unpack_qmma_pair8k(
                    u11, s_pair, rate, lut_entries, sign_xor_mode
                )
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
    sfb_scale: cutlass.Constexpr[int] = 127,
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
        res = b33_mma_4x_e4m3_sfb_const(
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
            sfb_scale,
        )
        for ii in cutlass.range_constexpr(16):
            acc[o + ii] = res[ii]
        b3_warp_sched_fence()


@cute.jit
def _p8k_fc1_prod_1plane_dual2(
    w1_base_e: Int64,
    n16_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    is_m64: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_b: Uint32,
    s_tok: Uint32,
    s_pair: Uint32,
    s_lut_lo: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    l2_policy: Uint64,
    hidden: int,
    dual2_rate: int,
    use_noalloc: bool,
    lut_entries: int,
    sign_xor_mode: str,
    rate_s_bits_packed: int,
    exact_n128: bool,
    stage_a: bool,
    n_n32_lim: Int32,
    tile_layout: str,
):
    r_hi, r_lo, lo_off, _, _ = dual2_plane_params(dual2_rate, tile_layout)
    sb_stride = (
        HYB4X32_RATE_SB32_BYTES[dual2_rate]
        if str(tile_layout) == "hyb_4x32"
        else P8K_RATE_SB_BYTES[dual2_rate]
    )
    _p8k_fc1_prod_1plane_rate(
        w1_base_e,
        n16_base,
        pwarp,
        ptid,
        lane,
        is_m64,
        s_a,
        s_sfa,
        s_b,
        s_tok,
        s_pair,
        packed_a_i64,
        scale_flat_i64,
        l2_policy,
        hidden,
        r_hi,
        use_noalloc,
        lut_entries,
        sign_xor_mode,
        sb_stride,
        rate_s_bits_packed=rate_s_bits_packed,
        exact_n128=exact_n128,
        stage_a=stage_a,
        n_n32_lim=n_n32_lim,
        tile_layout=tile_layout,
    )
    b3_bar_sync(5, 384)
    if cutlass.const_expr(stage_a):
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
            hidden,
        )
    _p8k_fc1_prod_1plane_rate(
        w1_base_e + Int64(lo_off),
        n16_base,
        pwarp,
        ptid,
        lane,
        is_m64,
        s_a,
        s_sfa,
        s_b,
        s_tok,
        s_lut_lo,
        packed_a_i64,
        scale_flat_i64,
        l2_policy,
        hidden,
        r_lo,
        use_noalloc,
        lut_entries,
        sign_xor_mode,
        sb_stride,
        rate_s_bits_packed=rate_s_bits_packed,
        exact_n128=exact_n128,
        stage_a=stage_a,
        n_n32_lim=n_n32_lim,
        tile_layout=tile_layout,
    )


@cute.jit
def _p8k_fc1_prod_loop_dual2(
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
    s_lut_lo: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    l2_policy: Uint64,
    hidden: int,
    dual2_rate: int,
    use_noalloc: bool,
    lut_entries: int,
    sign_xor_mode: str,
    gated: bool,
    tile_layout: str,
    rate_s_bits_packed: int,
    exact_n128: bool,
):
    r_hi, r_lo, lo_off, _, _ = dual2_plane_params(dual2_rate, tile_layout)
    sb_stride = (
        HYB4X32_RATE_SB32_BYTES[dual2_rate]
        if str(tile_layout) == "hyb_4x32"
        else P8K_RATE_SB_BYTES[dual2_rate]
    )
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
        hidden,
        r_hi,
        use_noalloc,
        lut_entries,
        sign_xor_mode,
        gated,
        sb_stride,
        tile_layout,
        rate_s_bits_packed=rate_s_bits_packed,
        exact_n128=exact_n128,
    )
    b3_bar_sync(5, 384)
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
        hidden,
    )
    _p8k_fc1_prod_loop_rate(
        w1_base_e + Int64(lo_off),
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
        s_lut_lo,
        packed_a_i64,
        scale_flat_i64,
        l2_policy,
        hidden,
        r_lo,
        use_noalloc,
        lut_entries,
        sign_xor_mode,
        gated,
        sb_stride,
        tile_layout,
        rate_s_bits_packed=rate_s_bits_packed,
        exact_n128=exact_n128,
    )


class BvtWsFc1M128SiluKernel:
    max_rregcount = 168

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
        max_rregcount: int = 168,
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
        ).launch(grid=(grid_ctas, 1, 1), block=(384, 1, 1), stream=stream)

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
            Uint32, WS_FC1_BASE_SMEM_U32 + (self.lut_entries // 2), alignment=16
        )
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
        loaded_rate = Int32(-1)
        if cutlass.const_expr(not self.per_rate_lut):
            bvt_load_codebook_smem_v4_n(
                s_pair, lut_ptr, Int32(0), tid, 384, self.lut_entries
            )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        l2_policy = (
            Uint64(0)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64")
            else create_l2_evict_first_policy()
        )

        if tid == Int32(0):
            b3_st_shared_i32(
                s_meta + Uint32(24),
                b3_ld_nc_i32(Int64(d_meta_ptr.toint()))
                * Int32((self.inter + 127) // 128),
            )
        cute.arch.sync_threads()

        n_k32 = Int32(self.hidden // 32)
        exact_n128_fc1 = (self.inter % 128) == 0
        allow_dual2 = self.allow_dual2
        allow_dual2_hi = self.allow_dual2_hi
        use_8p4c_m64 = self.gated and (
            (
                str(self.tile_layout) == "hyb_n32k64"
                and str(self.sign_xor_mode) != "pair_msb_swap"
            )
            or (str(self.tile_layout) == "n16k128" and (not allow_dual2))
        )

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                tk = b3_atomic_add_global_i32(
                    Int64(d_meta_ptr.toint()) + Int64(4), Int32(1)
                )
                b3_st_shared_i32(s_meta + Uint32(0), tk)
                if tk < b3_ld_shared_i32(s_meta + Uint32(24)):
                    nn = Int32((self.inter + 127) // 128)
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
                if cutlass.const_expr(self.per_rate_lut):
                    rate_l = b3_ld_shared_i32(s_meta + Uint32(20))
                    if rate_l != loaded_rate:
                        bvt_load_codebook_smem_v4_n(
                            s_pair, lut_ptr, rate_l, tid, 384, self.lut_entries
                        )
                        loaded_rate = rate_l
                cute.arch.sync_threads()

                if cutlass.const_expr(use_8p4c_m64) and is_m64 != Int32(0):
                    # Adaptive 8P+4C on M64 tiles (doubles producer LDG+unpack BW, 0 extra regs, 0 extra SMEM!):
                    #   warp 4..7  = Gate producers + s_a/s_sfa stagers
                    #   warp 8..11 = Up producers
                    #   warp 0..3  = Gate+Up consumers (g_acc[64] + u_acc[64]) -> fused act_gated into s_a[0..63]
                    if warp >= Int32(4):
                        n128_p = b3_ld_shared_i32(s_meta + Uint32(12))
                        rate_p = b3_ld_shared_i32(s_meta + Uint32(20))
                        w1_base_e = Int64(w1_codes_ptr.toint()) + b3_ld_shared_i64(
                            s_eoff
                        )
                        packed_a_i64 = Int64(packed_a_ptr.toint())
                        scale_flat_i64 = Int64(scale_flat_ptr.toint())
                        if warp < Int32(8):
                            ptid = tid - Int32(128)
                            pwarp = warp - Int32(4)
                            n16_g_base = n128_p * Int32(8)
                            n_n32_lim = Int32(self.inter // 32)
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
                            if rate_p == Int32(0):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_g_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bg,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    0,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=True,
                                    n_n32_lim=n_n32_lim,
                                    tile_layout=self.tile_layout,
                                )
                            elif rate_p == Int32(1):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_g_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bg,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    1,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=True,
                                    n_n32_lim=n_n32_lim,
                                    tile_layout=self.tile_layout,
                                )
                            elif rate_p == Int32(3):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_g_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bg,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    3,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=True,
                                    n_n32_lim=n_n32_lim,
                                    tile_layout=self.tile_layout,
                                )
                            elif rate_p == Int32(5):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_g_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bg,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    5,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=True,
                                    n_n32_lim=n_n32_lim,
                                    tile_layout=self.tile_layout,
                                )
                            elif rate_p == Int32(6):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_g_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bg,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    6,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=True,
                                    n_n32_lim=n_n32_lim,
                                    tile_layout=self.tile_layout,
                                )
                            elif rate_p == Int32(7):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_g_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bg,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    7,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=True,
                                    n_n32_lim=n_n32_lim,
                                    tile_layout=self.tile_layout,
                                )
                            else:
                                if cutlass.const_expr(allow_dual2):
                                    s_lut_lo = s_pair + Uint32(self.lut_entries)
                                    if rate_p == Int32(8):
                                        _p8k_fc1_prod_1plane_dual2(
                                            w1_base_e,
                                            n16_g_base,
                                            pwarp,
                                            ptid,
                                            lane,
                                            is_m64,
                                            s_a,
                                            s_sfa,
                                            s_bg,
                                            s_tok,
                                            s_pair,
                                            s_lut_lo,
                                            packed_a_i64,
                                            scale_flat_i64,
                                            l2_policy,
                                            self.hidden,
                                            8,
                                            self.use_noalloc,
                                            self.lut_entries,
                                            self.sign_xor_mode,
                                            self.rate_s_bits_packed,
                                            exact_n128_fc1,
                                            True,
                                            n_n32_lim,
                                            self.tile_layout,
                                        )
                                    else:
                                        if cutlass.const_expr(allow_dual2_hi):
                                            if rate_p == Int32(12):
                                                _p8k_fc1_prod_1plane_dual2(
                                                    w1_base_e,
                                                    n16_g_base,
                                                    pwarp,
                                                    ptid,
                                                    lane,
                                                    is_m64,
                                                    s_a,
                                                    s_sfa,
                                                    s_bg,
                                                    s_tok,
                                                    s_pair,
                                                    s_lut_lo,
                                                    packed_a_i64,
                                                    scale_flat_i64,
                                                    l2_policy,
                                                    self.hidden,
                                                    12,
                                                    self.use_noalloc,
                                                    self.lut_entries,
                                                    self.sign_xor_mode,
                                                    self.rate_s_bits_packed,
                                                    exact_n128_fc1,
                                                    True,
                                                    n_n32_lim,
                                                    self.tile_layout,
                                                )
                                            elif rate_p == Int32(9):
                                                _p8k_fc1_prod_1plane_dual2(
                                                    w1_base_e,
                                                    n16_g_base,
                                                    pwarp,
                                                    ptid,
                                                    lane,
                                                    is_m64,
                                                    s_a,
                                                    s_sfa,
                                                    s_bg,
                                                    s_tok,
                                                    s_pair,
                                                    s_lut_lo,
                                                    packed_a_i64,
                                                    scale_flat_i64,
                                                    l2_policy,
                                                    self.hidden,
                                                    9,
                                                    self.use_noalloc,
                                                    self.lut_entries,
                                                    self.sign_xor_mode,
                                                    self.rate_s_bits_packed,
                                                    exact_n128_fc1,
                                                    True,
                                                    n_n32_lim,
                                                    self.tile_layout,
                                                )
                                            else:
                                                _p8k_fc1_prod_1plane_dual2(
                                                    w1_base_e,
                                                    n16_g_base,
                                                    pwarp,
                                                    ptid,
                                                    lane,
                                                    is_m64,
                                                    s_a,
                                                    s_sfa,
                                                    s_bg,
                                                    s_tok,
                                                    s_pair,
                                                    s_lut_lo,
                                                    packed_a_i64,
                                                    scale_flat_i64,
                                                    l2_policy,
                                                    self.hidden,
                                                    10,
                                                    self.use_noalloc,
                                                    self.lut_entries,
                                                    self.sign_xor_mode,
                                                    self.rate_s_bits_packed,
                                                    exact_n128_fc1,
                                                    True,
                                                    n_n32_lim,
                                                    self.tile_layout,
                                                )
                                        else:
                                            _p8k_fc1_prod_1plane_dual2(
                                                w1_base_e,
                                                n16_g_base,
                                                pwarp,
                                                ptid,
                                                lane,
                                                is_m64,
                                                s_a,
                                                s_sfa,
                                                s_bg,
                                                s_tok,
                                                s_pair,
                                                s_lut_lo,
                                                packed_a_i64,
                                                scale_flat_i64,
                                                l2_policy,
                                                self.hidden,
                                                12,
                                                self.use_noalloc,
                                                self.lut_entries,
                                                self.sign_xor_mode,
                                                self.rate_s_bits_packed,
                                                exact_n128_fc1,
                                                True,
                                                n_n32_lim,
                                                self.tile_layout,
                                            )
                        else:
                            ptid = tid - Int32(256)
                            pwarp = warp - Int32(8)
                            n16_u_base = Int32(self.inter // 16) + n128_p * Int32(8)
                            n_n32_u_lim = Int32((2 * self.inter) // 32)
                            if rate_p == Int32(0):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_u_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bu,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    0,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=False,
                                    n_n32_lim=n_n32_u_lim,
                                    tile_layout=self.tile_layout,
                                )
                            elif rate_p == Int32(1):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_u_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bu,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    1,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=False,
                                    n_n32_lim=n_n32_u_lim,
                                    tile_layout=self.tile_layout,
                                )
                            elif rate_p == Int32(3):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_u_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bu,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    3,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=False,
                                    n_n32_lim=n_n32_u_lim,
                                    tile_layout=self.tile_layout,
                                )
                            elif rate_p == Int32(5):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_u_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bu,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    5,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=False,
                                    n_n32_lim=n_n32_u_lim,
                                    tile_layout=self.tile_layout,
                                )
                            elif rate_p == Int32(6):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_u_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bu,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    6,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=False,
                                    n_n32_lim=n_n32_u_lim,
                                    tile_layout=self.tile_layout,
                                )
                            elif rate_p == Int32(7):
                                _p8k_fc1_prod_1plane_rate(
                                    w1_base_e,
                                    n16_u_base,
                                    pwarp,
                                    ptid,
                                    lane,
                                    is_m64,
                                    s_a,
                                    s_sfa,
                                    s_bu,
                                    s_tok,
                                    s_pair,
                                    packed_a_i64,
                                    scale_flat_i64,
                                    l2_policy,
                                    self.hidden,
                                    7,
                                    self.use_noalloc,
                                    self.lut_entries,
                                    self.sign_xor_mode,
                                    0,
                                    rate_s_bits_packed=self.rate_s_bits_packed,
                                    exact_n128=exact_n128_fc1,
                                    stage_a=False,
                                    n_n32_lim=n_n32_u_lim,
                                    tile_layout=self.tile_layout,
                                )
                            else:
                                if cutlass.const_expr(allow_dual2):
                                    s_lut_lo = s_pair + Uint32(self.lut_entries)
                                    if rate_p == Int32(8):
                                        _p8k_fc1_prod_1plane_dual2(
                                            w1_base_e,
                                            n16_u_base,
                                            pwarp,
                                            ptid,
                                            lane,
                                            is_m64,
                                            s_a,
                                            s_sfa,
                                            s_bu,
                                            s_tok,
                                            s_pair,
                                            s_lut_lo,
                                            packed_a_i64,
                                            scale_flat_i64,
                                            l2_policy,
                                            self.hidden,
                                            8,
                                            self.use_noalloc,
                                            self.lut_entries,
                                            self.sign_xor_mode,
                                            self.rate_s_bits_packed,
                                            exact_n128_fc1,
                                            False,
                                            n_n32_u_lim,
                                            self.tile_layout,
                                        )
                                    else:
                                        if cutlass.const_expr(allow_dual2_hi):
                                            if rate_p == Int32(12):
                                                _p8k_fc1_prod_1plane_dual2(
                                                    w1_base_e,
                                                    n16_u_base,
                                                    pwarp,
                                                    ptid,
                                                    lane,
                                                    is_m64,
                                                    s_a,
                                                    s_sfa,
                                                    s_bu,
                                                    s_tok,
                                                    s_pair,
                                                    s_lut_lo,
                                                    packed_a_i64,
                                                    scale_flat_i64,
                                                    l2_policy,
                                                    self.hidden,
                                                    12,
                                                    self.use_noalloc,
                                                    self.lut_entries,
                                                    self.sign_xor_mode,
                                                    self.rate_s_bits_packed,
                                                    exact_n128_fc1,
                                                    False,
                                                    n_n32_u_lim,
                                                    self.tile_layout,
                                                )
                                            elif rate_p == Int32(9):
                                                _p8k_fc1_prod_1plane_dual2(
                                                    w1_base_e,
                                                    n16_u_base,
                                                    pwarp,
                                                    ptid,
                                                    lane,
                                                    is_m64,
                                                    s_a,
                                                    s_sfa,
                                                    s_bu,
                                                    s_tok,
                                                    s_pair,
                                                    s_lut_lo,
                                                    packed_a_i64,
                                                    scale_flat_i64,
                                                    l2_policy,
                                                    self.hidden,
                                                    9,
                                                    self.use_noalloc,
                                                    self.lut_entries,
                                                    self.sign_xor_mode,
                                                    self.rate_s_bits_packed,
                                                    exact_n128_fc1,
                                                    False,
                                                    n_n32_u_lim,
                                                    self.tile_layout,
                                                )
                                            else:
                                                _p8k_fc1_prod_1plane_dual2(
                                                    w1_base_e,
                                                    n16_u_base,
                                                    pwarp,
                                                    ptid,
                                                    lane,
                                                    is_m64,
                                                    s_a,
                                                    s_sfa,
                                                    s_bu,
                                                    s_tok,
                                                    s_pair,
                                                    s_lut_lo,
                                                    packed_a_i64,
                                                    scale_flat_i64,
                                                    l2_policy,
                                                    self.hidden,
                                                    10,
                                                    self.use_noalloc,
                                                    self.lut_entries,
                                                    self.sign_xor_mode,
                                                    self.rate_s_bits_packed,
                                                    exact_n128_fc1,
                                                    False,
                                                    n_n32_u_lim,
                                                    self.tile_layout,
                                                )
                                        else:
                                            _p8k_fc1_prod_1plane_dual2(
                                                w1_base_e,
                                                n16_u_base,
                                                pwarp,
                                                ptid,
                                                lane,
                                                is_m64,
                                                s_a,
                                                s_sfa,
                                                s_bu,
                                                s_tok,
                                                s_pair,
                                                s_lut_lo,
                                                packed_a_i64,
                                                scale_flat_i64,
                                                l2_policy,
                                                self.hidden,
                                                12,
                                                self.use_noalloc,
                                                self.lut_entries,
                                                self.sign_xor_mode,
                                                self.rate_s_bits_packed,
                                                exact_n128_fc1,
                                                False,
                                                n_n32_u_lim,
                                                self.tile_layout,
                                            )
                        b3_bar_arrive(5, 384)
                    else:
                        n8_base = warp * Int32(4)
                        ld_r_loc = lane & Int32(15)
                        ld_c_hi = lane >> Int32(4)
                        sfa_off = (lane >> Int32(2)) + ((lane & Int32(1)) << Int32(3))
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
                        if cutlass.const_expr(allow_dual2):
                            rate_c = b3_ld_shared_i32(s_meta + Uint32(20))
                            if rate_c == Int32(8) or rate_c == Int32(12):
                                b3_bar_sync(5, 384)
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
                                        125,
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
                                        125,
                                    )
                                    if k32 + Int32(2) < n_k32:
                                        if b_stg == Int32(0):
                                            b3_bar_arrive(3, 384)
                                        else:
                                            b3_bar_arrive(4, 384)
                                    k32 = k32 + Int32(1)
                            else:
                                if cutlass.const_expr(allow_dual2_hi):
                                    if rate_c == Int32(9) or rate_c == Int32(10):
                                        b3_bar_sync(5, 384)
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
                                                124,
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
                                                124,
                                            )
                                            if k32 + Int32(2) < n_k32:
                                                if b_stg == Int32(0):
                                                    b3_bar_arrive(3, 384)
                                                else:
                                                    b3_bar_arrive(4, 384)
                                            k32 = k32 + Int32(1)
                        b3_bar_sync(5, 384)
                        g_id = lane >> Int32(2)
                        t_id = lane & Int32(3)
                        eid_ep = b3_ld_shared_i32(s_meta + Uint32(16))
                        n128_ep = b3_ld_shared_i32(s_meta + Uint32(12))
                        c_base = warp * Int32(32) + t_id * Int32(2)
                        rsg_base = Int64(w1_scales_ptr.toint()) + (
                            Int64(eid_ep) * Int64(2 * self.inter)
                            + Int64(n128_ep << Int32(7))
                        ) * Int64(2)
                        # ni-outer with packed u32 scale loads -> 4 scalar scale regs, 0 spills!
                        for ni in cutlass.range_constexpr(4):
                            c = c_base + Int32(ni * 8)
                            c_ok = cutlass.const_expr((self.inter % 128) == 0) or (
                                ((n128_ep << Int32(7)) + c) < Int32(self.inter)
                            )
                            rsg_c = rsg_base + Int64(c) * Int64(2)
                            sg0_v, sg1_v = b3_unpack_h2_to_f32x2(
                                b3_ld_nc_u32(rsg_c) if c_ok else Uint32(0)
                            )
                            su0_v, su1_v = b3_unpack_h2_to_f32x2(
                                b3_ld_nc_u32(rsg_c + Int64(self.inter * 2))
                                if c_ok
                                else Uint32(0)
                            )
                            b3_warp_sched_fence()
                            for mi in cutlass.range_constexpr(4):
                                r0 = Int32(mi * 16) + g_id
                                r1 = r0 + Int32(8)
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
                                        b3_act_gated(
                                            g_acc[o + 0] * sg0_v,
                                            u_acc[o + 0] * su0_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                        b3_act_gated(
                                            g_acc[o + 1] * sg1_v,
                                            u_acc[o + 1] * su1_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                    ),
                                )
                                b3_warp_sched_fence()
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
                                        b3_act_gated(
                                            g_acc[o + 2] * sg0_v,
                                            u_acc[o + 2] * su0_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                        b3_act_gated(
                                            g_acc[o + 3] * sg1_v,
                                            u_acc[o + 3] * su1_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                    ),
                                )
                                b3_warp_sched_fence()
                else:
                    if warp >= Int32(8):
                        n128_p = b3_ld_shared_i32(s_meta + Uint32(12))
                        rate_p = b3_ld_shared_i32(s_meta + Uint32(20))
                        ptid = tid - Int32(256)
                        pwarp = warp - Int32(8)
                        w1_base_e = Int64(w1_codes_ptr.toint()) + b3_ld_shared_i64(
                            s_eoff
                        )
                        packed_a_i64 = Int64(packed_a_ptr.toint())
                        scale_flat_i64 = Int64(scale_flat_ptr.toint())
                        n16_g_base = n128_p * Int32(8)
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
                        if rate_p == Int32(0):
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
                                0,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.gated,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                                exact_n128=exact_n128_fc1,
                            )
                        elif rate_p == Int32(1):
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.gated,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                                exact_n128=exact_n128_fc1,
                            )
                        elif rate_p == Int32(3):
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.gated,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                                exact_n128=exact_n128_fc1,
                            )
                        elif rate_p == Int32(5):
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.gated,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                                exact_n128=exact_n128_fc1,
                            )
                        elif rate_p == Int32(6):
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.gated,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                                exact_n128=exact_n128_fc1,
                            )
                        elif rate_p == Int32(7):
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                self.gated,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                                exact_n128=exact_n128_fc1,
                            )
                        else:
                            if cutlass.const_expr(allow_dual2):
                                s_lut_lo = s_pair + Uint32(self.lut_entries)
                                if rate_p == Int32(8):
                                    _p8k_fc1_prod_loop_dual2(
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
                                        s_lut_lo,
                                        packed_a_i64,
                                        scale_flat_i64,
                                        l2_policy,
                                        self.hidden,
                                        8,
                                        self.use_noalloc,
                                        self.lut_entries,
                                        self.sign_xor_mode,
                                        self.gated,
                                        self.tile_layout,
                                        self.rate_s_bits_packed,
                                        exact_n128_fc1,
                                    )
                                else:
                                    if cutlass.const_expr(allow_dual2_hi):
                                        if rate_p == Int32(12):
                                            _p8k_fc1_prod_loop_dual2(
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
                                                s_lut_lo,
                                                packed_a_i64,
                                                scale_flat_i64,
                                                l2_policy,
                                                self.hidden,
                                                12,
                                                self.use_noalloc,
                                                self.lut_entries,
                                                self.sign_xor_mode,
                                                self.gated,
                                                self.tile_layout,
                                                self.rate_s_bits_packed,
                                                exact_n128_fc1,
                                            )
                                        elif rate_p == Int32(9):
                                            _p8k_fc1_prod_loop_dual2(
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
                                                s_lut_lo,
                                                packed_a_i64,
                                                scale_flat_i64,
                                                l2_policy,
                                                self.hidden,
                                                9,
                                                self.use_noalloc,
                                                self.lut_entries,
                                                self.sign_xor_mode,
                                                self.gated,
                                                self.tile_layout,
                                                self.rate_s_bits_packed,
                                                exact_n128_fc1,
                                            )
                                        else:
                                            _p8k_fc1_prod_loop_dual2(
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
                                                s_lut_lo,
                                                packed_a_i64,
                                                scale_flat_i64,
                                                l2_policy,
                                                self.hidden,
                                                10,
                                                self.use_noalloc,
                                                self.lut_entries,
                                                self.sign_xor_mode,
                                                self.gated,
                                                self.tile_layout,
                                                self.rate_s_bits_packed,
                                                exact_n128_fc1,
                                            )
                                    else:
                                        _p8k_fc1_prod_loop_dual2(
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
                                            s_lut_lo,
                                            packed_a_i64,
                                            scale_flat_i64,
                                            l2_policy,
                                            self.hidden,
                                            12,
                                            self.use_noalloc,
                                            self.lut_entries,
                                            self.sign_xor_mode,
                                            self.gated,
                                            self.tile_layout,
                                            self.rate_s_bits_packed,
                                            exact_n128_fc1,
                                        )
                        b3_bar_arrive(5, 384)
                    else:
                        m_grp = warp >> Int32(2)
                        m_base = (
                            (m_grp * Int32(64))
                            if cutlass.const_expr(use_8p4c_m64)
                            else (
                                Int32(0) if is_m64 != Int32(0) else (m_grp * Int32(64))
                            )
                        )
                        n8_base = (warp & Int32(3)) * Int32(4)
                        ld_r_loc = lane & Int32(15)
                        ld_c_hi = lane >> Int32(4)
                        sfa_off = (lane >> Int32(2)) + ((lane & Int32(1)) << Int32(3))
                        g_acc = cute.make_rmem_tensor((64,), Float32)
                        u_acc = cute.make_rmem_tensor((64,), Float32)
                        for ii in cutlass.range_constexpr(64):
                            g_acc[ii] = Float32(0.0)
                            u_acc[ii] = Float32(0.0)

                        if cutlass.const_expr(
                            self.gated and (not use_8p4c_m64)
                        ) and is_m64 != Int32(0):
                            s_b_my = (
                                s_bg
                                if (
                                    m_grp == Int32(0)
                                    or not cutlass.const_expr(self.gated)
                                )
                                else s_bu
                            )
                            k32 = Int32(0)
                            while k32 < n_k32:
                                b_stg = k32 & Int32(1)
                                a_cur = k32 & Int32(3)
                                if b_stg == Int32(0):
                                    b3_bar_sync(1, 384)
                                else:
                                    b3_bar_sync(2, 384)
                                if cutlass.const_expr(self.gated) or m_grp == Int32(0):
                                    _p8k_fc1_cons_k32_4m(
                                        g_acc,
                                        s_a,
                                        s_sfa,
                                        s_b_my,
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
                            if cutlass.const_expr(allow_dual2):
                                rate_c = b3_ld_shared_i32(s_meta + Uint32(20))
                                if rate_c == Int32(8) or rate_c == Int32(12):
                                    b3_bar_sync(5, 384)
                                    k32 = Int32(0)
                                    while k32 < n_k32:
                                        b_stg = k32 & Int32(1)
                                        a_cur = k32 & Int32(3)
                                        if b_stg == Int32(0):
                                            b3_bar_sync(1, 384)
                                        else:
                                            b3_bar_sync(2, 384)
                                        if cutlass.const_expr(
                                            self.gated
                                        ) or m_grp == Int32(0):
                                            _p8k_fc1_cons_k32_4m(
                                                g_acc,
                                                s_a,
                                                s_sfa,
                                                s_b_my,
                                                a_cur,
                                                b_stg,
                                                Int32(0),
                                                n8_base,
                                                lane,
                                                ld_r_loc,
                                                ld_c_hi,
                                                sfa_off,
                                                125,
                                            )
                                        if k32 + Int32(2) < n_k32:
                                            if b_stg == Int32(0):
                                                b3_bar_arrive(3, 384)
                                            else:
                                                b3_bar_arrive(4, 384)
                                        k32 = k32 + Int32(1)
                                else:
                                    if cutlass.const_expr(allow_dual2_hi):
                                        if rate_c == Int32(9) or rate_c == Int32(10):
                                            b3_bar_sync(5, 384)
                                            k32 = Int32(0)
                                            while k32 < n_k32:
                                                b_stg = k32 & Int32(1)
                                                a_cur = k32 & Int32(3)
                                                if b_stg == Int32(0):
                                                    b3_bar_sync(1, 384)
                                                else:
                                                    b3_bar_sync(2, 384)
                                                if cutlass.const_expr(
                                                    self.gated
                                                ) or m_grp == Int32(0):
                                                    _p8k_fc1_cons_k32_4m(
                                                        g_acc,
                                                        s_a,
                                                        s_sfa,
                                                        s_b_my,
                                                        a_cur,
                                                        b_stg,
                                                        Int32(0),
                                                        n8_base,
                                                        lane,
                                                        ld_r_loc,
                                                        ld_c_hi,
                                                        sfa_off,
                                                        124,
                                                    )
                                                if k32 + Int32(2) < n_k32:
                                                    if b_stg == Int32(0):
                                                        b3_bar_arrive(3, 384)
                                                    else:
                                                        b3_bar_arrive(4, 384)
                                                k32 = k32 + Int32(1)
                            b3_bar_sync(5, 384)
                            g_id = lane >> Int32(2)
                            t_id = lane & Int32(3)
                            eid_ep = b3_ld_shared_i32(s_meta + Uint32(16))
                            n128_ep = b3_ld_shared_i32(s_meta + Uint32(12))
                            rsg_base = Int64(w1_scales_ptr.toint()) + (
                                Int64(eid_ep) * Int64(2 * self.inter)
                                + Int64(n128_ep << Int32(7))
                            ) * Int64(2)
                            rsu_base = rsg_base + Int64(self.inter * 2)
                            c_base = (warp & Int32(3)) * Int32(32) + t_id * Int32(2)
                            row_off = m_grp * Int32(64)
                            my_rs_base = rsg_base if m_grp == Int32(0) else rsu_base
                            for ni in cutlass.range_constexpr(4):
                                c = c_base + Int32(ni * 8)
                                c_ok = cutlass.const_expr((self.inter % 128) == 0) or (
                                    ((n128_ep << Int32(7)) + c) < Int32(self.inter)
                                )
                                rs0_v, rs1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(my_rs_base + Int64(c) * Int64(2))
                                    if c_ok
                                    else Uint32(0)
                                )
                                for mi in cutlass.range_constexpr(4):
                                    r0 = row_off + Int32(mi * 16) + g_id
                                    r1 = r0 + Int32(8)
                                    o = mi * 16 + ni * 4
                                    v0 = g_acc[o + 0] * rs0_v
                                    v1 = g_acc[o + 1] * rs1_v
                                    v2 = g_acc[o + 2] * rs0_v
                                    v3 = g_acc[o + 3] * rs1_v
                                    if m_grp == Int32(0):
                                        v0 = b3_act_gate(
                                            v0, self.activation, self.clamp_scale
                                        )
                                        v1 = b3_act_gate(
                                            v1, self.activation, self.clamp_scale
                                        )
                                        v2 = b3_act_gate(
                                            v2, self.activation, self.clamp_scale
                                        )
                                        v3 = b3_act_gate(
                                            v3, self.activation, self.clamp_scale
                                        )
                                    else:
                                        v0 = b3_act_up(v0, self.clamp_scale)
                                        v1 = b3_act_up(v1, self.clamp_scale)
                                        v2 = b3_act_up(v2, self.clamp_scale)
                                        v3 = b3_act_up(v3, self.clamp_scale)
                                    b3_st_shared_u32(
                                        s_a
                                        + Uint32(
                                            (
                                                r0 * Int32(128)
                                                + (c ^ ((r0 & Int32(7)) << Int32(3)))
                                            )
                                            * Int32(2)
                                        ),
                                        b3_pack_f32x2_to_h2(v0, v1),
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
                                        b3_pack_f32x2_to_h2(v2, v3),
                                    )
                                b3_warp_sched_fence()
                        else:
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
                                if cutlass.const_expr(self.gated):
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
                            if cutlass.const_expr(allow_dual2):
                                rate_c = b3_ld_shared_i32(s_meta + Uint32(20))
                                if rate_c == Int32(8) or rate_c == Int32(12):
                                    b3_bar_sync(5, 384)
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
                                            125,
                                        )
                                        if cutlass.const_expr(self.gated):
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
                                                125,
                                            )
                                        if k32 + Int32(2) < n_k32:
                                            if b_stg == Int32(0):
                                                b3_bar_arrive(3, 384)
                                            else:
                                                b3_bar_arrive(4, 384)
                                        k32 = k32 + Int32(1)
                                else:
                                    if cutlass.const_expr(allow_dual2_hi):
                                        if rate_c == Int32(9) or rate_c == Int32(10):
                                            b3_bar_sync(5, 384)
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
                                                    124,
                                                )
                                                if cutlass.const_expr(self.gated):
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
                                                        124,
                                                    )
                                                if k32 + Int32(2) < n_k32:
                                                    if b_stg == Int32(0):
                                                        b3_bar_arrive(3, 384)
                                                    else:
                                                        b3_bar_arrive(4, 384)
                                                k32 = k32 + Int32(1)
                            b3_bar_sync(5, 384)
                            g_id = lane >> Int32(2)
                            t_id = lane & Int32(3)
                            eid_ep = b3_ld_shared_i32(s_meta + Uint32(16))
                            n128_ep = b3_ld_shared_i32(s_meta + Uint32(12))
                            rsg_base = Int64(w1_scales_ptr.toint()) + (
                                Int64(eid_ep)
                                * Int64(
                                    2 * self.inter
                                    if cutlass.const_expr(self.gated)
                                    else self.inter
                                )
                                + Int64(n128_ep << Int32(7))
                            ) * Int64(2)
                            c_base = (warp & Int32(3)) * Int32(32) + t_id * Int32(2)
                            # ni-outer with packed u32 scale loads -> 4 scalar scale regs, 0 spills!
                            for ni in cutlass.range_constexpr(4):
                                c = c_base + Int32(ni * 8)
                                c_ok = cutlass.const_expr((self.inter % 128) == 0) or (
                                    ((n128_ep << Int32(7)) + c) < Int32(self.inter)
                                )
                                rsg_c = rsg_base + Int64(c) * Int64(2)
                                sg0_v, sg1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rsg_c) if c_ok else Uint32(0)
                                )
                                if cutlass.const_expr(self.gated):
                                    su0_v, su1_v = b3_unpack_h2_to_f32x2(
                                        b3_ld_nc_u32(rsg_c + Int64(self.inter * 2))
                                        if c_ok
                                        else Uint32(0)
                                    )
                                b3_warp_sched_fence()
                                for mi in cutlass.range_constexpr(4):
                                    r0 = m_base + Int32(mi * 16) + g_id
                                    r1 = r0 + Int32(8)
                                    o = mi * 16 + ni * 4
                                    if cutlass.const_expr(self.gated):
                                        b3_st_shared_u32(
                                            s_a
                                            + Uint32(
                                                (
                                                    r0 * Int32(128)
                                                    + (
                                                        c
                                                        ^ ((r0 & Int32(7)) << Int32(3))
                                                    )
                                                )
                                                * Int32(2)
                                            ),
                                            b3_pack_f32x2_to_h2(
                                                b3_act_gated(
                                                    g_acc[o + 0] * sg0_v,
                                                    u_acc[o + 0] * su0_v,
                                                    self.activation,
                                                    self.clamp_scale,
                                                ),
                                                b3_act_gated(
                                                    g_acc[o + 1] * sg1_v,
                                                    u_acc[o + 1] * su1_v,
                                                    self.activation,
                                                    self.clamp_scale,
                                                ),
                                            ),
                                        )
                                        b3_warp_sched_fence()
                                        b3_st_shared_u32(
                                            s_a
                                            + Uint32(
                                                (
                                                    r1 * Int32(128)
                                                    + (
                                                        c
                                                        ^ ((r1 & Int32(7)) << Int32(3))
                                                    )
                                                )
                                                * Int32(2)
                                            ),
                                            b3_pack_f32x2_to_h2(
                                                b3_act_gated(
                                                    g_acc[o + 2] * sg0_v,
                                                    u_acc[o + 2] * su0_v,
                                                    self.activation,
                                                    self.clamp_scale,
                                                ),
                                                b3_act_gated(
                                                    g_acc[o + 3] * sg1_v,
                                                    u_acc[o + 3] * su1_v,
                                                    self.activation,
                                                    self.clamp_scale,
                                                ),
                                            ),
                                        )
                                    else:
                                        b3_st_shared_u32(
                                            s_a
                                            + Uint32(
                                                (
                                                    r0 * Int32(128)
                                                    + (
                                                        c
                                                        ^ ((r0 & Int32(7)) << Int32(3))
                                                    )
                                                )
                                                * Int32(2)
                                            ),
                                            b3_pack_f32x2_to_h2(
                                                b3_act_ungated(
                                                    g_acc[o + 0] * sg0_v,
                                                    self.activation,
                                                    self.clamp_scale,
                                                ),
                                                b3_act_ungated(
                                                    g_acc[o + 1] * sg1_v,
                                                    self.activation,
                                                    self.clamp_scale,
                                                ),
                                            ),
                                        )
                                        b3_st_shared_u32(
                                            s_a
                                            + Uint32(
                                                (
                                                    r1 * Int32(128)
                                                    + (
                                                        c
                                                        ^ ((r1 & Int32(7)) << Int32(3))
                                                    )
                                                )
                                                * Int32(2)
                                            ),
                                            b3_pack_f32x2_to_h2(
                                                b3_act_ungated(
                                                    g_acc[o + 2] * sg0_v,
                                                    self.activation,
                                                    self.clamp_scale,
                                                ),
                                                b3_act_ungated(
                                                    g_acc[o + 3] * sg1_v,
                                                    self.activation,
                                                    self.clamp_scale,
                                                ),
                                            ),
                                        )
                                    b3_warp_sched_fence()
                cute.arch.sync_threads()

                t_off_ep = b3_ld_shared_i32(s_meta + Uint32(4))
                t_cnt_ep = b3_ld_shared_i32(s_meta + Uint32(8))
                n128_ep2 = b3_ld_shared_i32(s_meta + Uint32(12))
                ia_i64 = Int64(d_inter_a_ptr.toint())
                isf_i64 = Int64(d_inter_sf_ptr.toint())
                rr = warp
                while rr < t_cnt_ep:
                    srow = Int64(t_off_ep + rr)
                    col = lane << Int32(2)
                    col_swz = col ^ ((rr & Int32(7)) << Int32(3))
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    v2 = Float32(0.0)
                    v3 = Float32(0.0)
                    if cutlass.const_expr(
                        self.gated and (not use_8p4c_m64)
                    ) and is_m64 != Int32(0):
                        rg0, rg1 = b3_ld_shared_v2_u32(
                            s_a + Uint32((rr * Int32(128) + col_swz) * Int32(2))
                        )
                        ru0, ru1 = b3_ld_shared_v2_u32(
                            s_a
                            + Uint32(
                                ((rr + Int32(64)) * Int32(128) + col_swz) * Int32(2)
                            )
                        )
                        g0, g1 = b3_unpack_h2_to_f32x2(rg0)
                        g2, g3 = b3_unpack_h2_to_f32x2(rg1)
                        u0, u1 = b3_unpack_h2_to_f32x2(ru0)
                        u2, u3 = b3_unpack_h2_to_f32x2(ru1)
                        v0, v1, v2, v3 = g0 * u0, g1 * u1, g2 * u2, g3 * u3
                    else:
                        r0, r1 = b3_ld_shared_v2_u32(
                            s_a + Uint32((rr * Int32(128) + col_swz) * Int32(2))
                        )
                        v0, v1 = b3_unpack_h2_to_f32x2(r0)
                        v2, v3 = b3_unpack_h2_to_f32x2(r1)
                    col_abs = (n128_ep2 << Int32(7)) + col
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
                                ((n128_ep2 << Int32(7)) + Int32(128))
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
                                + Int64((n128_ep2 << Int32(2)) + (lane >> Int32(3))),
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
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
    sb_bytes_override: cutlass.Constexpr[int] = 0,
    tile_layout: cutlass.Constexpr[str] = "n16k128",
    n_n32_max: cutlass.Constexpr[int] = 0,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
):
    n_k32 = Int32(inter // 32)
    n8_0 = pwarp * Int32(8)
    if cutlass.const_expr(str(tile_layout) == "hyb_n32k64"):
        sb64_bytes = Int64(
            int(sb_bytes_override)
            if int(sb_bytes_override) > 0
            else N32K64_RATE_SB_BYTES[int(rate)]
        )
        k_step = N32K64_RATE_KSTEP[int(rate)]
        bb_hi = 16 if (k_step & 1) != 0 else 0
        n_words = N32K64_RATE_SB_BYTES[int(rate)] // 128
        n32_0 = (n16_base >> Int32(1)) + pwarp * Int32(2)
        n32_1 = n32_0 + Int32(1)
        exact_n = int(n_n32_max) == 0
        v0 = (
            (n32_0 < Int32(n_n32_max))
            if cutlass.const_expr(not exact_n)
            else (n32_0 >= Int32(0))
        )
        v1 = (
            (n32_1 < Int32(n_n32_max))
            if cutlass.const_expr(not exact_n)
            else (n32_1 >= Int32(0))
        )
        n_k64 = Int32((inter + 63) // 64)
        row0 = (
            w2_base_e
            + Int64(n32_0 if (cutlass.const_expr(exact_n) or v0) else Int32(0))
            * Int64(n_k64)
            * sb64_bytes
        )
        row1 = (
            w2_base_e
            + Int64(n32_1 if (cutlass.const_expr(exact_n) or v1) else Int32(0))
            * Int64(n_k64)
            * sb64_bytes
        )
        # Peel k64=0 raw LDGs (evict_first=False: L1::no_allocate, hot experts stay in 96 MiB L2)
        cur0 = cute.make_rmem_tensor((n_words,), Uint32)
        cur1 = cute.make_rmem_tensor((n_words,), Uint32)
        r0_init = bvt_ldg_n32k64_raw(row0, lane, rate, l2_policy, use_noalloc, False)
        r1_init = bvt_ldg_n32k64_raw(row1, lane, rate, l2_policy, use_noalloc, False)
        for wi in cutlass.range_constexpr(n_words):
            cur0[wi] = r0_init[wi]
            cur1[wi] = r1_init[wi]
        k64 = Int32(0)
        while k64 < n_k64:
            k32_a = k64 << Int32(1)
            k32_b = k32_a + Int32(1)
            raw0 = tuple(cur0[wi] for wi in range(n_words))
            raw1 = tuple(cur1[wi] for wi in range(n_words))
            if k32_a >= Int32(2):
                b3_bar_sync(3, 192)
            if k32_a + Int32(1) < n_k32:
                _p8k_fc2_stage_a_m128_2p(
                    s_a,
                    s_sfa,
                    ia_i64,
                    isf_i64,
                    t_off,
                    t_cnt,
                    ptid,
                    (k32_a + Int32(1)) & Int32(3),
                    k32_a + Int32(1),
                    inter,
                )
            b_off0 = Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            sl0_a, sl0_b = bvt_halo_n32k64_const(raw0, lane, rate)
            if cutlass.const_expr(exact_n):
                for ni in cutlass.range_constexpr(4):
                    p0, p1 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        ni,
                        rate,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b33_st_shared_v2_u32(s_b + b_off0 + Uint32(ni * 256), p0, p1)
                sl1_a, sl1_b = bvt_halo_n32k64_const(raw1, lane, rate)
                for ni in cutlass.range_constexpr(4):
                    p0, p1 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_pair,
                        ni,
                        rate,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b33_st_shared_v2_u32(s_b + b_off0 + Uint32((4 + ni) * 256), p0, p1)
            else:
                sl1_a, sl1_b = bvt_halo_n32k64_const(raw1, lane, rate)
                if v0:
                    for ni in cutlass.range_constexpr(4):
                        p0, p1 = bvt_unpack_n32k64_qmma_ni(
                            sl0_a,
                            s_pair,
                            ni,
                            rate,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b33_st_shared_v2_u32(s_b + b_off0 + Uint32(ni * 256), p0, p1)
                else:
                    for ni in cutlass.range_constexpr(4):
                        b33_st_shared_v2_u32(
                            s_b + b_off0 + Uint32(ni * 256), Uint32(0), Uint32(0)
                        )
                if v1:
                    for ni in cutlass.range_constexpr(4):
                        p0, p1 = bvt_unpack_n32k64_qmma_ni(
                            sl1_a,
                            s_pair,
                            ni,
                            rate,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b33_st_shared_v2_u32(
                            s_b + b_off0 + Uint32((4 + ni) * 256), p0, p1
                        )
                else:
                    for ni in cutlass.range_constexpr(4):
                        b33_st_shared_v2_u32(
                            s_b + b_off0 + Uint32((4 + ni) * 256), Uint32(0), Uint32(0)
                        )
            if k32_a + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            b3_bar_arrive(1, 192)
            # Issue k64+1 LDGs AFTER sl0_a/sl1_a are consumed -> 0 overlap with raw0/raw1 AND hides latency during sl0_b/sl1_b + MMA!
            if k64 + Int32(1) < n_k64:
                nxt_off = Int64(k64 + Int32(1)) * sb64_bytes
                n0 = bvt_ldg_n32k64_raw(
                    row0 + nxt_off, lane, rate, l2_policy, use_noalloc, False
                )
                n1 = bvt_ldg_n32k64_raw(
                    row1 + nxt_off, lane, rate, l2_policy, use_noalloc, False
                )
                for wi in cutlass.range_constexpr(n_words):
                    cur0[wi] = n0[wi]
                    cur1[wi] = n1[wi]
            if k32_b < n_k32:
                if k32_b >= Int32(2):
                    b3_bar_sync(4, 192)
                if k32_b + Int32(1) < n_k32:
                    _p8k_fc2_stage_a_m128_2p(
                        s_a,
                        s_sfa,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        ptid,
                        (k32_b + Int32(1)) & Int32(3),
                        k32_b + Int32(1),
                        inter,
                    )
                b_off1 = Uint32(4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
                if cutlass.const_expr(exact_n):
                    for ni in cutlass.range_constexpr(4):
                        p0, p1 = bvt_unpack_n32k64_qmma_ni(
                            sl0_b,
                            s_pair,
                            ni,
                            rate,
                            bb_hi,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b33_st_shared_v2_u32(s_b + b_off1 + Uint32(ni * 256), p0, p1)
                    for ni in cutlass.range_constexpr(4):
                        p0, p1 = bvt_unpack_n32k64_qmma_ni(
                            sl1_b,
                            s_pair,
                            ni,
                            rate,
                            bb_hi,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b33_st_shared_v2_u32(
                            s_b + b_off1 + Uint32((4 + ni) * 256), p0, p1
                        )
                else:
                    if v0:
                        for ni in cutlass.range_constexpr(4):
                            p0, p1 = bvt_unpack_n32k64_qmma_ni(
                                sl0_b,
                                s_pair,
                                ni,
                                rate,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b33_st_shared_v2_u32(
                                s_b + b_off1 + Uint32(ni * 256), p0, p1
                            )
                    else:
                        for ni in cutlass.range_constexpr(4):
                            b33_st_shared_v2_u32(
                                s_b + b_off1 + Uint32(ni * 256), Uint32(0), Uint32(0)
                            )
                    if v1:
                        for ni in cutlass.range_constexpr(4):
                            p0, p1 = bvt_unpack_n32k64_qmma_ni(
                                sl1_b,
                                s_pair,
                                ni,
                                rate,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b33_st_shared_v2_u32(
                                s_b + b_off1 + Uint32((4 + ni) * 256), p0, p1
                            )
                    else:
                        for ni in cutlass.range_constexpr(4):
                            b33_st_shared_v2_u32(
                                s_b + b_off1 + Uint32((4 + ni) * 256),
                                Uint32(0),
                                Uint32(0),
                            )
                if k32_b + Int32(1) < n_k32:
                    b3_cp_async_wait(1)
                else:
                    b3_cp_async_wait(0)
                b3_bar_arrive(2, 192)
            k64 = k64 + Int32(1)
        return
    if cutlass.const_expr(str(tile_layout) == "hyb_4x32"):
        r_in_8 = lane >> Int32(2)
        t4 = lane & Int32(3)
        ring_bytes = Int64(8 * P8K_RATE_KSTEP[int(rate)])
        sb32_bytes = Int64(
            int(sb_bytes_override)
            if int(sb_bytes_override) > 0
            else HYB4X32_RATE_SB32_BYTES[int(rate)]
        )
        n32_0 = (n16_base >> Int32(1)) + pwarp * Int32(2)
        n_k64 = Int32((inter // 32 + 1) // 2)
        k64 = Int32(0)
        while k64 < n_k64:
            for ks in cutlass.range_constexpr(2):
                k32 = (k64 << Int32(1)) + Int32(ks)
                if k32 < n_k32:
                    b_stg = ks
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
                    b_off = Uint32(b_stg * 4096) + Uint32(
                        (n8_0 * Int32(32) + lane) << Int32(3)
                    )
                    for sub in cutlass.range_constexpr(2):
                        rptr = (
                            w2_base_e
                            + (Int64(n32_0 + Int32(sub)) * Int64(n_k32) + Int64(k32))
                            * sb32_bytes
                            + Int64(r_in_8) * ring_bytes
                        )
                        sl = bvt_load_slice_4x32_const(
                            rptr, t4, rate, l2_policy, use_noalloc
                        )
                        for ni in cutlass.range_constexpr(4):
                            p0, p1 = bvt_unpack_4x32_qmma_ni(
                                sl, s_pair, ni, rate, lut_entries, sign_xor_mode
                            )
                            b33_st_shared_v2_u32(
                                s_b + b_off + Uint32((sub * 4 + ni) * 256), p0, p1
                            )
                    if k32 + Int32(1) < n_k32:
                        b3_cp_async_wait(1)
                    else:
                        b3_cp_async_wait(0)
                    if cutlass.const_expr(b_stg == 0):
                        b3_bar_arrive(1, 192)
                    else:
                        b3_bar_arrive(2, 192)
            k64 = k64 + Int32(1)
        return
    n_k128 = Int32(inter // 128)
    sb_bytes = Int64(
        int(sb_bytes_override)
        if int(sb_bytes_override) > 0
        else P8K_RATE_SB_BYTES[int(rate)]
    )
    nb = n16_base + pwarp * Int32(4)
    c0 = bvt_load_raw_const(
        w2_base_e + (Int64(nb + Int32(0)) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    c1 = bvt_load_raw_const(
        w2_base_e + (Int64(nb + Int32(1)) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    c2 = bvt_load_raw_const(
        w2_base_e + (Int64(nb + Int32(2)) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    c3 = bvt_load_raw_const(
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
            w00, w01 = bvt_extract_ks_pair8k_const(c0, ks, rate, sign_xor_mode)
            w10, w11 = bvt_extract_ks_pair8k_const(c1, ks, rate, sign_xor_mode)
            w20, w21 = bvt_extract_ks_pair8k_const(c2, ks, rate, sign_xor_mode)
            w30, w31 = bvt_extract_ks_pair8k_const(c3, ks, rate, sign_xor_mode)
            if cutlass.const_expr(ks == 3):
                c0 = bvt_load_raw_const(
                    w2_base_e
                    + (Int64(nb + Int32(0)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
                c1 = bvt_load_raw_const(
                    w2_base_e
                    + (Int64(nb + Int32(1)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
                c2 = bvt_load_raw_const(
                    w2_base_e
                    + (Int64(nb + Int32(2)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
                c3 = bvt_load_raw_const(
                    w2_base_e
                    + (Int64(nb + Int32(3)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
            p0, p1 = bvt_unpack_qmma_pair8k(
                w00, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(0 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                w01, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(1 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                w10, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(2 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                w11, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(3 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                w20, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(4 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                w21, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(5 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                w30, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(6 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                w31, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(7 * 256), p0, p1)
            if k32 + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            if cutlass.const_expr(b_stg == 0):
                b3_bar_arrive(1, 192)
            else:
                b3_bar_arrive(2, 192)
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
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
    sb_bytes_override: cutlass.Constexpr[int] = 0,
    tile_layout: cutlass.Constexpr[str] = "n16k128",
    n_n32_max: cutlass.Constexpr[int] = 0,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
):
    n_k32 = Int32(inter // 32)
    n8_0 = pwarp * Int32(4)
    if cutlass.const_expr(str(tile_layout) == "hyb_n32k64"):
        sb64_bytes = Int64(
            int(sb_bytes_override)
            if int(sb_bytes_override) > 0
            else N32K64_RATE_SB_BYTES[int(rate)]
        )
        k_step = N32K64_RATE_KSTEP[int(rate)]
        bb_hi = 16 if (k_step & 1) != 0 else 0
        n_words = N32K64_RATE_SB_BYTES[int(rate)] // 128
        n32_0 = (n16_base >> Int32(1)) + pwarp
        exact_n = int(n_n32_max) == 0
        v0 = (
            (n32_0 < Int32(n_n32_max))
            if cutlass.const_expr(not exact_n)
            else (n32_0 >= Int32(0))
        )
        n_k64 = Int32((inter + 63) // 64)
        row0 = (
            w2_base_e
            + Int64(n32_0 if (cutlass.const_expr(exact_n) or v0) else Int32(0))
            * Int64(n_k64)
            * sb64_bytes
        )
        # Peel k64=0 raw LDG (evict_first=False: L1::no_allocate, hot experts stay in 96 MiB L2)
        cur0 = cute.make_rmem_tensor((n_words,), Uint32)
        r0_init = bvt_ldg_n32k64_raw(row0, lane, rate, l2_policy, use_noalloc, False)
        for wi in cutlass.range_constexpr(n_words):
            cur0[wi] = r0_init[wi]
        k64 = Int32(0)
        while k64 < n_k64:
            k32_a = k64 << Int32(1)
            k32_b = k32_a + Int32(1)
            raw0 = tuple(cur0[wi] for wi in range(n_words))
            # Issue k64+1 LDG.E.128 BEFORE bar_sync(3) & unpack!
            if k64 + Int32(1) < n_k64:
                n0 = bvt_ldg_n32k64_raw(
                    row0 + Int64(k64 + Int32(1)) * sb64_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                    False,
                )
                for wi in cutlass.range_constexpr(n_words):
                    cur0[wi] = n0[wi]
            if k32_a >= Int32(2):
                b3_bar_sync(3, 192)
            if k32_a + Int32(1) < n_k32:
                _p8k_fc2_stage_a_m64_4p(
                    s_a,
                    s_sfa,
                    ia_i64,
                    isf_i64,
                    t_off,
                    t_cnt,
                    ptid,
                    (k32_a + Int32(1)) & Int32(3),
                    k32_a + Int32(1),
                    inter,
                )
            b_off0 = Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            sl0_a, sl0_b = bvt_halo_n32k64_const(raw0, lane, rate)
            if cutlass.const_expr(exact_n):
                for ni in cutlass.range_constexpr(4):
                    p0, p1 = bvt_unpack_n32k64_qmma_ni(
                        sl0_a,
                        s_pair,
                        ni,
                        rate,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed=rate_s_bits_packed,
                    )
                    b33_st_shared_v2_u32(s_b + b_off0 + Uint32(ni * 256), p0, p1)
            else:
                if v0:
                    for ni in cutlass.range_constexpr(4):
                        p0, p1 = bvt_unpack_n32k64_qmma_ni(
                            sl0_a,
                            s_pair,
                            ni,
                            rate,
                            0,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b33_st_shared_v2_u32(s_b + b_off0 + Uint32(ni * 256), p0, p1)
                else:
                    for ni in cutlass.range_constexpr(4):
                        b33_st_shared_v2_u32(
                            s_b + b_off0 + Uint32(ni * 256), Uint32(0), Uint32(0)
                        )
            if k32_a + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            b3_bar_arrive(1, 192)
            if k32_b < n_k32:
                if k32_b >= Int32(2):
                    b3_bar_sync(4, 192)
                if k32_b + Int32(1) < n_k32:
                    _p8k_fc2_stage_a_m64_4p(
                        s_a,
                        s_sfa,
                        ia_i64,
                        isf_i64,
                        t_off,
                        t_cnt,
                        ptid,
                        (k32_b + Int32(1)) & Int32(3),
                        k32_b + Int32(1),
                        inter,
                    )
                b_off1 = Uint32(4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
                if cutlass.const_expr(exact_n):
                    for ni in cutlass.range_constexpr(4):
                        p0, p1 = bvt_unpack_n32k64_qmma_ni(
                            sl0_b,
                            s_pair,
                            ni,
                            rate,
                            bb_hi,
                            lut_entries,
                            sign_xor_mode,
                            rate_s_bits_packed=rate_s_bits_packed,
                        )
                        b33_st_shared_v2_u32(s_b + b_off1 + Uint32(ni * 256), p0, p1)
                else:
                    if v0:
                        for ni in cutlass.range_constexpr(4):
                            p0, p1 = bvt_unpack_n32k64_qmma_ni(
                                sl0_b,
                                s_pair,
                                ni,
                                rate,
                                bb_hi,
                                lut_entries,
                                sign_xor_mode,
                                rate_s_bits_packed=rate_s_bits_packed,
                            )
                            b33_st_shared_v2_u32(
                                s_b + b_off1 + Uint32(ni * 256), p0, p1
                            )
                    else:
                        for ni in cutlass.range_constexpr(4):
                            b33_st_shared_v2_u32(
                                s_b + b_off1 + Uint32(ni * 256), Uint32(0), Uint32(0)
                            )
                if k32_b + Int32(1) < n_k32:
                    b3_cp_async_wait(1)
                else:
                    b3_cp_async_wait(0)
                b3_bar_arrive(2, 192)
            k64 = k64 + Int32(1)
        return
    if cutlass.const_expr(str(tile_layout) == "hyb_4x32"):
        r_in_8 = lane >> Int32(2)
        t4 = lane & Int32(3)
        ring_bytes = Int64(8 * P8K_RATE_KSTEP[int(rate)])
        sb32_bytes = Int64(
            int(sb_bytes_override)
            if int(sb_bytes_override) > 0
            else HYB4X32_RATE_SB32_BYTES[int(rate)]
        )
        n32_0 = (n16_base >> Int32(1)) + pwarp
        n_k64 = Int32((inter // 32 + 1) // 2)
        k64 = Int32(0)
        while k64 < n_k64:
            for ks in cutlass.range_constexpr(2):
                k32 = (k64 << Int32(1)) + Int32(ks)
                if k32 < n_k32:
                    b_stg = ks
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
                    b_off = Uint32(b_stg * 4096) + Uint32(
                        (n8_0 * Int32(32) + lane) << Int32(3)
                    )
                    rptr = (
                        w2_base_e
                        + (Int64(n32_0) * Int64(n_k32) + Int64(k32)) * sb32_bytes
                        + Int64(r_in_8) * ring_bytes
                    )
                    sl = bvt_load_slice_4x32_const(
                        rptr, t4, rate, l2_policy, use_noalloc
                    )
                    for ni in cutlass.range_constexpr(4):
                        p0, p1 = bvt_unpack_4x32_qmma_ni(
                            sl, s_pair, ni, rate, lut_entries, sign_xor_mode
                        )
                        b33_st_shared_v2_u32(s_b + b_off + Uint32(ni * 256), p0, p1)
                    if k32 + Int32(1) < n_k32:
                        b3_cp_async_wait(1)
                    else:
                        b3_cp_async_wait(0)
                    if cutlass.const_expr(b_stg == 0):
                        b3_bar_arrive(1, 192)
                    else:
                        b3_bar_arrive(2, 192)
            k64 = k64 + Int32(1)
        return
    n_k128 = Int32(inter // 128)
    sb_bytes = Int64(
        int(sb_bytes_override)
        if int(sb_bytes_override) > 0
        else P8K_RATE_SB_BYTES[int(rate)]
    )
    nb = n16_base + pwarp * Int32(2)
    c0 = bvt_load_raw_const(
        w2_base_e + (Int64(nb + Int32(0)) * Int64(n_k128)) * sb_bytes,
        lane,
        rate,
        l2_policy,
        use_noalloc,
    )
    c1 = bvt_load_raw_const(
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
            w00, w01 = bvt_extract_ks_pair8k_const(c0, ks, rate, sign_xor_mode)
            w10, w11 = bvt_extract_ks_pair8k_const(c1, ks, rate, sign_xor_mode)
            if cutlass.const_expr(ks == 3):
                c0 = bvt_load_raw_const(
                    w2_base_e
                    + (Int64(nb + Int32(0)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
                c1 = bvt_load_raw_const(
                    w2_base_e
                    + (Int64(nb + Int32(1)) * Int64(n_k128) + Int64(kn)) * sb_bytes,
                    lane,
                    rate,
                    l2_policy,
                    use_noalloc,
                )
            p0, p1 = bvt_unpack_qmma_pair8k(
                w00, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(0 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                w01, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(1 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                w10, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(2 * 256), p0, p1)
            p0, p1 = bvt_unpack_qmma_pair8k(
                w11, s_pair, rate, lut_entries, sign_xor_mode
            )
            b33_st_shared_v2_u32(s_b + b_off + Uint32(3 * 256), p0, p1)
            if k32 + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            if cutlass.const_expr(b_stg == 0):
                b3_bar_arrive(1, 192)
            else:
                b3_bar_arrive(2, 192)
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
    sfb_scale: cutlass.Constexpr[int] = 127,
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
        res = b33_mma_4x_e4m3_sfb_const(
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
            sfb_scale,
        )
        for ii in cutlass.range_constexpr(16):
            acc[o + ii] = res[ii]
        b3_warp_sched_fence()


class BvtZeroF32Kernel:
    """Fast vectorized zero-fill for L2-resident FP32 prefill accumulation buffer."""

    def __init__(self, *, hidden: int = 5120, use_pdl: bool = True):
        self.hidden = int(hidden)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        buf_ptr: cute.Pointer,
        m_tok: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(buf_ptr, m_tok).launch(
            grid=(grid_ctas, 1, 1), block=(256, 1, 1), stream=stream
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


class BvtZeroBf16Kernel:
    """Vectorized zero-fill for the L2-resident BF16 prefill output buffer."""

    def __init__(self, *, hidden: int = 5120, use_pdl: bool = True):
        self.hidden = int(hidden)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        buf_ptr: cute.Pointer,
        m_tok: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(buf_ptr, m_tok).launch(
            grid=(grid_ctas, 1, 1), block=(256, 1, 1), stream=stream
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
        total_v4 = m_tok * Int32(self.hidden // 8)
        base = Int64(buf_ptr.toint())
        z = Uint32(0)
        i = tid
        while i < total_v4:
            b3_st_global_v4_u32(base + Int64(i) * Int64(16), z, z, z, z)
            i = i + stride
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class BvtCastF32ToBf16Kernel:
    """Convert L2-resident FP32 prefill MoE accumulation buffer to BF16 (optional residual add)."""

    def __init__(
        self,
        *,
        hidden: int = 5120,
        accumulate_output: bool = False,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.accumulate_output = bool(accumulate_output)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        accum_f32_ptr: cute.Pointer,
        out_bf16_ptr: cute.Pointer,
        m_tok: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(accum_f32_ptr, out_bf16_ptr, m_tok).launch(
            grid=(grid_ctas, 1, 1), block=(256, 1, 1), stream=stream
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


@cute.jit
def _p8k_fc2_prod_4p_dual2(
    w2_base_e: Int64,
    n16_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    t_off_m: Int32,
    t_cnt_m: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_b: Uint32,
    s_pair: Uint32,
    s_lut_lo: Uint32,
    ia_i64: Int64,
    isf_i64: Int64,
    l2_policy: Uint64,
    inter: int,
    dual2_rate: int,
    use_noalloc: bool,
    lut_entries: int,
    sign_xor_mode: str,
    tile_layout: str,
    rate_s_bits_packed: int,
):
    r_hi, r_lo, lo_off, _, _ = dual2_plane_params(dual2_rate, tile_layout)
    sb_stride = (
        HYB4X32_RATE_SB32_BYTES[dual2_rate]
        if str(tile_layout) == "hyb_4x32"
        else P8K_RATE_SB_BYTES[dual2_rate]
    )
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
        inter,
        r_hi,
        use_noalloc,
        lut_entries,
        sign_xor_mode,
        sb_stride,
        tile_layout,
        rate_s_bits_packed=rate_s_bits_packed,
    )
    b3_bar_sync(5, 192)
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
        inter,
    )
    _p8k_fc2_prod_4p_rate(
        w2_base_e + Int64(lo_off),
        n16_base,
        pwarp,
        ptid,
        lane,
        t_off_m,
        t_cnt_m,
        s_a,
        s_sfa,
        s_b,
        s_lut_lo,
        ia_i64,
        isf_i64,
        l2_policy,
        inter,
        r_lo,
        use_noalloc,
        lut_entries,
        sign_xor_mode,
        sb_stride,
        tile_layout,
        rate_s_bits_packed=rate_s_bits_packed,
    )


@cute.jit
def _p8k_fc2_prod_2p_dual2(
    w2_base_e: Int64,
    n16_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    t_off_m: Int32,
    t_cnt_m: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_b: Uint32,
    s_pair: Uint32,
    s_lut_lo: Uint32,
    ia_i64: Int64,
    isf_i64: Int64,
    l2_policy: Uint64,
    inter: int,
    dual2_rate: int,
    use_noalloc: bool,
    lut_entries: int,
    sign_xor_mode: str,
    tile_layout: str,
    rate_s_bits_packed: int,
):
    r_hi, r_lo, lo_off, _, _ = dual2_plane_params(dual2_rate, tile_layout)
    sb_stride = (
        HYB4X32_RATE_SB32_BYTES[dual2_rate]
        if str(tile_layout) == "hyb_4x32"
        else P8K_RATE_SB_BYTES[dual2_rate]
    )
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
        inter,
        r_hi,
        use_noalloc,
        lut_entries,
        sign_xor_mode,
        sb_stride,
        tile_layout,
        rate_s_bits_packed=rate_s_bits_packed,
    )
    b3_bar_sync(5, 192)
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
        inter,
    )
    _p8k_fc2_prod_2p_rate(
        w2_base_e + Int64(lo_off),
        n16_base,
        pwarp,
        ptid,
        lane,
        t_off_m,
        t_cnt_m,
        s_a,
        s_sfa,
        s_b,
        s_lut_lo,
        ia_i64,
        isf_i64,
        l2_policy,
        inter,
        r_lo,
        use_noalloc,
        lut_entries,
        sign_xor_mode,
        sb_stride,
        tile_layout,
        rate_s_bits_packed=rate_s_bits_packed,
    )


class BvtWsFc2M128Kernel:
    max_rregcount = 168

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        topk: int = 6,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "pair_msb",
        tile_layout: str = "n16k128",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 168,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
        route_out_fp16: bool = False,
        direct_bf16_atomic: bool = False,
        allow_dual2: bool | None = None,
        allow_dual2_hi: bool | None = None,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.topk = int(topk)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.tile_layout = str(tile_layout)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.route_out_fp16 = bool(route_out_fp16)
        self.direct_bf16_atomic = bool(direct_bf16_atomic and not self.route_out_fp16)
        self.one_pass_epil = bool(self.direct_bf16_atomic and self.lut_entries <= 4096)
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
        d_topk_weights_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        accum_f32_ptr: cute.Pointer,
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
            d_topk_weights_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            accum_f32_ptr,
        ).launch(grid=(grid_ctas, 1, 1), block=(192, 1, 1), stream=stream)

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
        smem_base_u32 = (
            WS_FC2_1PASS_BASE_SMEM_U32
            if cutlass.const_expr(self.one_pass_epil)
            else WS_FC2_BASE_SMEM_U32
        )
        smem = cute.arch.alloc_smem(
            Uint32, smem_base_u32 + (self.lut_entries // 2), alignment=16
        )
        s_a = shared_ptr_to_u32(smem)
        s_sfa = s_a + Uint32(16384)
        s_b = s_sfa + Uint32(512)
        s_route = (
            s_a + Uint32(32768)
            if cutlass.const_expr(self.one_pass_epil)
            else s_b + Uint32(8192)
        )
        s_wt = s_route + Uint32(512)
        s_meta = s_wt + Uint32(512)
        s_eoff = s_meta + Uint32(32)
        s_pair = s_eoff + Uint32(16)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        loaded_rate = Int32(-1)
        if cutlass.const_expr(not self.per_rate_lut):
            bvt_load_codebook_smem_v4_n(
                s_pair, lut_ptr, Int32(0), tid, 192, self.lut_entries
            )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r_loc = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        hw = lane >> Int32(4)
        hl = lane & Int32(15)
        l2_policy = (
            Uint64(0)
            if cutlass.const_expr(str(self.tile_layout) == "hyb_n32k64")
            else create_l2_evict_first_policy()
        )

        meta_i64 = Int64(d_meta_ptr.toint())
        if tid == Int32(0):
            b3_st_shared_i32(
                s_meta + Uint32(24),
                b3_ld_nc_i32(meta_i64) * Int32((self.hidden + 127) // 128),
            )
            # Store n_k32 in unused s_meta+28 so LLVM never unrolls short-K consumer loops (e.g. Kimi I=384)
            b3_st_shared_i32(s_meta + Uint32(28), Int32(self.inter // 32))
        cute.arch.sync_threads()

        n_k32 = b3_ld_shared_i32(s_meta + Uint32(28))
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
                    nn = Int32((self.hidden + 127) // 128)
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
                if cutlass.const_expr(self.per_rate_lut):
                    if rate_m != loaded_rate:
                        bvt_load_codebook_smem_v4_n(
                            s_pair, lut_ptr, rate_m, tid, 192, self.lut_entries
                        )
                        loaded_rate = rate_m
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
                        if rate_m == Int32(0):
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
                                0,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                            )
                        elif rate_m == Int32(1):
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                            )
                        elif rate_m == Int32(7):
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                            )
                        else:
                            if cutlass.const_expr(self.allow_dual2):
                                s_lut_lo = s_pair + Uint32(self.lut_entries)
                                if rate_m == Int32(8):
                                    _p8k_fc2_prod_4p_dual2(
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
                                        s_lut_lo,
                                        ia_i64,
                                        isf_i64,
                                        l2_policy,
                                        self.inter,
                                        8,
                                        self.use_noalloc,
                                        self.lut_entries,
                                        self.sign_xor_mode,
                                        self.tile_layout,
                                        self.rate_s_bits_packed,
                                    )
                                else:
                                    if cutlass.const_expr(self.allow_dual2_hi):
                                        if rate_m == Int32(12):
                                            _p8k_fc2_prod_4p_dual2(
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
                                                s_lut_lo,
                                                ia_i64,
                                                isf_i64,
                                                l2_policy,
                                                self.inter,
                                                12,
                                                self.use_noalloc,
                                                self.lut_entries,
                                                self.sign_xor_mode,
                                                self.tile_layout,
                                                self.rate_s_bits_packed,
                                            )
                                        elif rate_m == Int32(9):
                                            _p8k_fc2_prod_4p_dual2(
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
                                                s_lut_lo,
                                                ia_i64,
                                                isf_i64,
                                                l2_policy,
                                                self.inter,
                                                9,
                                                self.use_noalloc,
                                                self.lut_entries,
                                                self.sign_xor_mode,
                                                self.tile_layout,
                                                self.rate_s_bits_packed,
                                            )
                                        else:
                                            _p8k_fc2_prod_4p_dual2(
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
                                                s_lut_lo,
                                                ia_i64,
                                                isf_i64,
                                                l2_policy,
                                                self.inter,
                                                10,
                                                self.use_noalloc,
                                                self.lut_entries,
                                                self.sign_xor_mode,
                                                self.tile_layout,
                                                self.rate_s_bits_packed,
                                            )
                                    else:
                                        _p8k_fc2_prod_4p_dual2(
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
                                            s_lut_lo,
                                            ia_i64,
                                            isf_i64,
                                            l2_policy,
                                            self.inter,
                                            12,
                                            self.use_noalloc,
                                            self.lut_entries,
                                            self.sign_xor_mode,
                                            self.tile_layout,
                                            self.rate_s_bits_packed,
                                        )
                        b3_bar_arrive(5, 192)
                        b3_bar_sync(6, 192)
                        if cutlass.const_expr(self.direct_bf16_atomic):
                            rr = (warp << Int32(1)) + hw
                            while rr < t_cnt_m:
                                tok = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                                if tok >= Int32(0):
                                    v0, v1, v2, v3 = b33_ld_shared_v4_u32(
                                        s_a
                                        + Uint32(
                                            (
                                                rr * Int32(128)
                                                + (
                                                    (hl << Int32(3))
                                                    ^ ((rr & Int32(7)) << Int32(3))
                                                )
                                            )
                                            * Int32(2)
                                        )
                                    )
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64((n128_m << Int32(7)) + (hl << Int32(3)))
                                    ) * Int64(2)
                                    b33_red_add_v4_bf16x2_16b(dst, v0, v1, v2, v3)
                                rr = rr + Int32(12)
                        else:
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
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
                                            )
                                        ) * Int64(2)
                                        b3_st_global_v2_u32(dst, v0, v1)
                                    else:
                                        wt = b3_ld_shared_f32(
                                            s_wt + Uint32(rr << Int32(2))
                                        )
                                        f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                        f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                        dst = acc_i64 + (
                                            Int64(tok) * Int64(self.hidden)
                                            + Int64(
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
                                            )
                                        ) * Int64(4)
                                        b33_red_add_v4_f32(
                                            dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt
                                        )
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
                        if cutlass.const_expr(self.allow_dual2):
                            if rate_m == Int32(8) or rate_m == Int32(12):
                                b3_bar_sync(5, 192)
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
                                        125,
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
                                        125,
                                    )
                                    if k32 + Int32(2) < n_k32:
                                        if b_stg == Int32(0):
                                            b3_bar_arrive(3, 192)
                                        else:
                                            b3_bar_arrive(4, 192)
                                    k32 = k32 + Int32(1)
                            else:
                                if cutlass.const_expr(self.allow_dual2_hi):
                                    if rate_m == Int32(9) or rate_m == Int32(10):
                                        b3_bar_sync(5, 192)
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
                                                124,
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
                                                124,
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
                        if cutlass.const_expr(self.direct_bf16_atomic):
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                rsa0_v, rsa1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rs_base + Int64(c) * Int64(2))
                                )
                                rsb0_v, rsb1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(
                                        rs_base + Int64(c + Int32(32)) * Int64(2)
                                    )
                                )
                                for mi in cutlass.range_constexpr(4):
                                    r0 = Int32(mi * 16) + g_id
                                    r1 = r0 + Int32(8)
                                    wt0 = b3_ld_shared_f32(
                                        s_wt + Uint32(r0 << Int32(2))
                                    )
                                    wt1 = b3_ld_shared_f32(
                                        s_wt + Uint32(r1 << Int32(2))
                                    )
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
                                        b33_pack_f32x2_to_bf16x2(
                                            acc[oa + 0] * rsa0_v * wt0,
                                            acc[oa + 1] * rsa1_v * wt0,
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
                                        b33_pack_f32x2_to_bf16x2(
                                            acc[oa + 2] * rsa0_v * wt1,
                                            acc[oa + 3] * rsa1_v * wt1,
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
                                        b33_pack_f32x2_to_bf16x2(
                                            acc[ob + 0] * rsb0_v * wt0,
                                            acc[ob + 1] * rsb1_v * wt0,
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
                                        b33_pack_f32x2_to_bf16x2(
                                            acc[ob + 2] * rsb0_v * wt1,
                                            acc[ob + 3] * rsb1_v * wt1,
                                        ),
                                    )
                                b3_warp_sched_fence()
                            b3_bar_sync(6, 192)
                            rr = (warp << Int32(1)) + hw
                            while rr < t_cnt_m:
                                tok = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                                if tok >= Int32(0):
                                    v0, v1, v2, v3 = b33_ld_shared_v4_u32(
                                        s_a
                                        + Uint32(
                                            (
                                                rr * Int32(128)
                                                + (
                                                    (hl << Int32(3))
                                                    ^ ((rr & Int32(7)) << Int32(3))
                                                )
                                            )
                                            * Int32(2)
                                        )
                                    )
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64((n128_m << Int32(7)) + (hl << Int32(3)))
                                    ) * Int64(2)
                                    b33_red_add_v4_bf16x2_16b(dst, v0, v1, v2, v3)
                                rr = rr + Int32(12)
                        else:
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                rsa0_v, rsa1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rs_base + Int64(c) * Int64(2))
                                )
                                rsb0_v, rsb1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(
                                        rs_base + Int64(c + Int32(32)) * Int64(2)
                                    )
                                )
                                for mi in cutlass.range_constexpr(4):
                                    r0 = Int32(mi * 16) + g_id
                                    r1 = r0 + Int32(8)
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
                                            acc[oa + 0] * rsa0_v, acc[oa + 1] * rsa1_v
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
                                            acc[oa + 2] * rsa0_v, acc[oa + 3] * rsa1_v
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
                                            acc[ob + 0] * rsb0_v, acc[ob + 1] * rsb1_v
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
                                            acc[ob + 2] * rsb0_v, acc[ob + 3] * rsb1_v
                                        ),
                                    )
                                b3_warp_sched_fence()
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
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
                                            )
                                        ) * Int64(2)
                                        b3_st_global_v2_u32(dst, v0, v1)
                                    else:
                                        wt = b3_ld_shared_f32(
                                            s_wt + Uint32(rr << Int32(2))
                                        )
                                        f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                        f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                        dst = acc_i64 + (
                                            Int64(tok) * Int64(self.hidden)
                                            + Int64(
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
                                            )
                                        ) * Int64(4)
                                        b33_red_add_v4_f32(
                                            dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt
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
                        if rate_m == Int32(0):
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
                                0,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                            )
                        elif rate_m == Int32(1):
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                            )
                        elif rate_m == Int32(7):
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
                                self.lut_entries,
                                self.sign_xor_mode,
                                0,
                                self.tile_layout,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                            )
                        else:
                            if cutlass.const_expr(self.allow_dual2):
                                s_lut_lo = s_pair + Uint32(self.lut_entries)
                                if rate_m == Int32(8):
                                    _p8k_fc2_prod_2p_dual2(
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
                                        s_lut_lo,
                                        ia_i64,
                                        isf_i64,
                                        l2_policy,
                                        self.inter,
                                        8,
                                        self.use_noalloc,
                                        self.lut_entries,
                                        self.sign_xor_mode,
                                        self.tile_layout,
                                        self.rate_s_bits_packed,
                                    )
                                else:
                                    if cutlass.const_expr(self.allow_dual2_hi):
                                        if rate_m == Int32(12):
                                            _p8k_fc2_prod_2p_dual2(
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
                                                s_lut_lo,
                                                ia_i64,
                                                isf_i64,
                                                l2_policy,
                                                self.inter,
                                                12,
                                                self.use_noalloc,
                                                self.lut_entries,
                                                self.sign_xor_mode,
                                                self.tile_layout,
                                                self.rate_s_bits_packed,
                                            )
                                        elif rate_m == Int32(9):
                                            _p8k_fc2_prod_2p_dual2(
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
                                                s_lut_lo,
                                                ia_i64,
                                                isf_i64,
                                                l2_policy,
                                                self.inter,
                                                9,
                                                self.use_noalloc,
                                                self.lut_entries,
                                                self.sign_xor_mode,
                                                self.tile_layout,
                                                self.rate_s_bits_packed,
                                            )
                                        else:
                                            _p8k_fc2_prod_2p_dual2(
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
                                                s_lut_lo,
                                                ia_i64,
                                                isf_i64,
                                                l2_policy,
                                                self.inter,
                                                10,
                                                self.use_noalloc,
                                                self.lut_entries,
                                                self.sign_xor_mode,
                                                self.tile_layout,
                                                self.rate_s_bits_packed,
                                            )
                                    else:
                                        _p8k_fc2_prod_2p_dual2(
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
                                            s_lut_lo,
                                            ia_i64,
                                            isf_i64,
                                            l2_policy,
                                            self.inter,
                                            12,
                                            self.use_noalloc,
                                            self.lut_entries,
                                            self.sign_xor_mode,
                                            self.tile_layout,
                                            self.rate_s_bits_packed,
                                        )
                        if cutlass.const_expr(
                            self.direct_bf16_atomic and self.one_pass_epil
                        ):
                            b3_bar_arrive(5, 192)
                            b3_bar_sync(6, 192)
                            rr = (warp << Int32(1)) + hw
                            while rr < t_cnt_m:
                                tok = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                                if tok >= Int32(0):
                                    v0, v1, v2, v3 = b33_ld_shared_v4_u32(
                                        s_a
                                        + Uint32(
                                            (
                                                rr * Int32(128)
                                                + (
                                                    (hl << Int32(3))
                                                    ^ ((rr & Int32(7)) << Int32(3))
                                                )
                                            )
                                            * Int32(2)
                                        )
                                    )
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64((n128_m << Int32(7)) + (hl << Int32(3)))
                                    ) * Int64(2)
                                    b33_red_add_v4_bf16x2_16b(dst, v0, v1, v2, v3)
                                rr = rr + Int32(12)
                        elif cutlass.const_expr(self.direct_bf16_atomic):
                            b3_bar_arrive(5, 192)
                            b3_bar_sync(6, 192)
                            rr = (warp << Int32(1)) + hw
                            while rr < Int32(64):
                                tok = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                                if tok >= Int32(0):
                                    v0, v1, v2, v3 = b33_ld_shared_v4_u32(
                                        s_a
                                        + Uint32(
                                            (
                                                rr * Int32(128)
                                                + (
                                                    (hl << Int32(3))
                                                    ^ ((rr & Int32(7)) << Int32(3))
                                                )
                                            )
                                            * Int32(2)
                                        )
                                    )
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64((n128_m << Int32(7)) + (hl << Int32(3)))
                                    ) * Int64(2)
                                    b33_red_add_v4_bf16x2_16b(dst, v0, v1, v2, v3)
                                rr = rr + Int32(12)
                            b3_bar_arrive(5, 192)
                            b3_bar_sync(6, 192)
                            cnt1 = t_cnt_m - Int32(64)
                            rr = (warp << Int32(1)) + hw
                            while rr < cnt1:
                                tok = b3_ld_shared_i32(
                                    s_route + Uint32((Int32(64) + rr) << Int32(2))
                                )
                                if tok >= Int32(0):
                                    v0, v1, v2, v3 = b33_ld_shared_v4_u32(
                                        s_a
                                        + Uint32(
                                            (
                                                rr * Int32(128)
                                                + (
                                                    (hl << Int32(3))
                                                    ^ ((rr & Int32(7)) << Int32(3))
                                                )
                                            )
                                            * Int32(2)
                                        )
                                    )
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64((n128_m << Int32(7)) + (hl << Int32(3)))
                                    ) * Int64(2)
                                    b33_red_add_v4_bf16x2_16b(dst, v0, v1, v2, v3)
                                rr = rr + Int32(12)
                        else:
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
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
                                            )
                                        ) * Int64(2)
                                        b3_st_global_v2_u32(dst, v0, v1)
                                    else:
                                        wt = b3_ld_shared_f32(
                                            s_wt + Uint32(rr << Int32(2))
                                        )
                                        f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                        f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                        dst = acc_i64 + (
                                            Int64(tok) * Int64(self.hidden)
                                            + Int64(
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
                                            )
                                        ) * Int64(4)
                                        b33_red_add_v4_f32(
                                            dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt
                                        )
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
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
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
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
                                            )
                                        ) * Int64(4)
                                        b33_red_add_v4_f32(
                                            dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt
                                        )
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
                        if cutlass.const_expr(self.allow_dual2):
                            if rate_m == Int32(8) or rate_m == Int32(12):
                                b3_bar_sync(5, 192)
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
                                        125,
                                    )
                                    if k32 + Int32(2) < n_k32:
                                        if b_stg == Int32(0):
                                            b3_bar_arrive(3, 192)
                                        else:
                                            b3_bar_arrive(4, 192)
                                    k32 = k32 + Int32(1)
                            else:
                                if cutlass.const_expr(self.allow_dual2_hi):
                                    if rate_m == Int32(9) or rate_m == Int32(10):
                                        b3_bar_sync(5, 192)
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
                                                124,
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
                        if cutlass.const_expr(
                            self.direct_bf16_atomic and self.one_pass_epil
                        ):
                            rs0_arr = cute.make_rmem_tensor((4,), Float32)
                            rs1_arr = cute.make_rmem_tensor((4,), Float32)
                            for ni in cutlass.range_constexpr(4):
                                r0v, r1v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(
                                        rs_base + Int64(cb + Int32(ni * 8)) * Int64(2)
                                    )
                                )
                                rs0_arr[ni] = r0v
                                rs1_arr[ni] = r1v
                            for mi in cutlass.range_constexpr(8):
                                r0 = Int32(mi * 16) + g_id
                                r1 = r0 + Int32(8)
                                wt0 = b3_ld_shared_f32(s_wt + Uint32(r0 << Int32(2)))
                                wt1 = b3_ld_shared_f32(s_wt + Uint32(r1 << Int32(2)))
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
                                        b33_pack_f32x2_to_bf16x2(
                                            acc[o + 0] * rs0_arr[ni] * wt0,
                                            acc[o + 1] * rs1_arr[ni] * wt0,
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
                                        b33_pack_f32x2_to_bf16x2(
                                            acc[o + 2] * rs0_arr[ni] * wt1,
                                            acc[o + 3] * rs1_arr[ni] * wt1,
                                        ),
                                    )
                                b3_warp_sched_fence()
                            b3_bar_sync(6, 192)
                            rr = (warp << Int32(1)) + hw
                            while rr < t_cnt_m:
                                tok = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                                if tok >= Int32(0):
                                    v0, v1, v2, v3 = b33_ld_shared_v4_u32(
                                        s_a
                                        + Uint32(
                                            (
                                                rr * Int32(128)
                                                + (
                                                    (hl << Int32(3))
                                                    ^ ((rr & Int32(7)) << Int32(3))
                                                )
                                            )
                                            * Int32(2)
                                        )
                                    )
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64((n128_m << Int32(7)) + (hl << Int32(3)))
                                    ) * Int64(2)
                                    b33_red_add_v4_bf16x2_16b(dst, v0, v1, v2, v3)
                                rr = rr + Int32(12)
                        elif cutlass.const_expr(self.direct_bf16_atomic):
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                rs0_v, rs1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rs_base + Int64(c) * Int64(2))
                                )
                                for mi in cutlass.range_constexpr(4):
                                    r0 = Int32(mi * 16) + g_id
                                    r1 = r0 + Int32(8)
                                    wt0 = b3_ld_shared_f32(
                                        s_wt + Uint32(r0 << Int32(2))
                                    )
                                    wt1 = b3_ld_shared_f32(
                                        s_wt + Uint32(r1 << Int32(2))
                                    )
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
                                        b33_pack_f32x2_to_bf16x2(
                                            acc[o + 0] * rs0_v * wt0,
                                            acc[o + 1] * rs1_v * wt0,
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
                                        b33_pack_f32x2_to_bf16x2(
                                            acc[o + 2] * rs0_v * wt1,
                                            acc[o + 3] * rs1_v * wt1,
                                        ),
                                    )
                                b3_warp_sched_fence()
                            b3_bar_sync(6, 192)
                            rr = (warp << Int32(1)) + hw
                            while rr < Int32(64):
                                tok = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                                if tok >= Int32(0):
                                    v0, v1, v2, v3 = b33_ld_shared_v4_u32(
                                        s_a
                                        + Uint32(
                                            (
                                                rr * Int32(128)
                                                + (
                                                    (hl << Int32(3))
                                                    ^ ((rr & Int32(7)) << Int32(3))
                                                )
                                            )
                                            * Int32(2)
                                        )
                                    )
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64((n128_m << Int32(7)) + (hl << Int32(3)))
                                    ) * Int64(2)
                                    b33_red_add_v4_bf16x2_16b(dst, v0, v1, v2, v3)
                                rr = rr + Int32(12)
                            b3_bar_sync(5, 192)
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                rs0_v, rs1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rs_base + Int64(c) * Int64(2))
                                )
                                for mi in cutlass.range_constexpr(4):
                                    r0 = Int32(mi * 16) + g_id
                                    r1 = r0 + Int32(8)
                                    wt0 = b3_ld_shared_f32(
                                        s_wt + Uint32((Int32(64) + r0) << Int32(2))
                                    )
                                    wt1 = b3_ld_shared_f32(
                                        s_wt + Uint32((Int32(64) + r1) << Int32(2))
                                    )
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
                                        b33_pack_f32x2_to_bf16x2(
                                            acc[o + 0] * rs0_v * wt0,
                                            acc[o + 1] * rs1_v * wt0,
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
                                        b33_pack_f32x2_to_bf16x2(
                                            acc[o + 2] * rs0_v * wt1,
                                            acc[o + 3] * rs1_v * wt1,
                                        ),
                                    )
                                b3_warp_sched_fence()
                            b3_bar_sync(6, 192)
                            cnt1 = t_cnt_m - Int32(64)
                            rr = (warp << Int32(1)) + hw
                            while rr < cnt1:
                                tok = b3_ld_shared_i32(
                                    s_route + Uint32((Int32(64) + rr) << Int32(2))
                                )
                                if tok >= Int32(0):
                                    v0, v1, v2, v3 = b33_ld_shared_v4_u32(
                                        s_a
                                        + Uint32(
                                            (
                                                rr * Int32(128)
                                                + (
                                                    (hl << Int32(3))
                                                    ^ ((rr & Int32(7)) << Int32(3))
                                                )
                                            )
                                            * Int32(2)
                                        )
                                    )
                                    dst = acc_i64 + (
                                        Int64(tok) * Int64(self.hidden)
                                        + Int64((n128_m << Int32(7)) + (hl << Int32(3)))
                                    ) * Int64(2)
                                    b33_red_add_v4_bf16x2_16b(dst, v0, v1, v2, v3)
                                rr = rr + Int32(12)
                        else:
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                rs0_v, rs1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rs_base + Int64(c) * Int64(2))
                                )
                                for mi in cutlass.range_constexpr(4):
                                    r0 = Int32(mi * 16) + g_id
                                    r1 = r0 + Int32(8)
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
                                            acc[o + 0] * rs0_v, acc[o + 1] * rs1_v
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
                                            acc[o + 2] * rs0_v, acc[o + 3] * rs1_v
                                        ),
                                    )
                                b3_warp_sched_fence()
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
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
                                            )
                                        ) * Int64(2)
                                        b3_st_global_v2_u32(dst, v0, v1)
                                    else:
                                        wt = b3_ld_shared_f32(
                                            s_wt + Uint32(rr << Int32(2))
                                        )
                                        f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                        f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                        dst = acc_i64 + (
                                            Int64(tok) * Int64(self.hidden)
                                            + Int64(
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
                                            )
                                        ) * Int64(4)
                                        b33_red_add_v4_f32(
                                            dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt
                                        )
                                rr = rr + Int32(6)
                            b3_bar_sync(5, 192)
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                rs0_v, rs1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rs_base + Int64(c) * Int64(2))
                                )
                                for mi in cutlass.range_constexpr(4):
                                    r0 = Int32(mi * 16) + g_id
                                    r1 = r0 + Int32(8)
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
                                            acc[o + 0] * rs0_v, acc[o + 1] * rs1_v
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
                                            acc[o + 2] * rs0_v, acc[o + 3] * rs1_v
                                        ),
                                    )
                                b3_warp_sched_fence()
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
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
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
                                                (n128_m << Int32(7))
                                                + (lane << Int32(2))
                                            )
                                        ) * Int64(4)
                                        b33_red_add_v4_f32(
                                            dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt
                                        )
                                rr = rr + Int32(6)
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
