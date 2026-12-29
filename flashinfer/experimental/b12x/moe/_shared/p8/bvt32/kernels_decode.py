# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 BVT v3.2 Decode & Mid-M Kernels (Regime 0 + Regime 1 + Prep/Route/Reduce).

All kernels support:
  - Rates 0..7 (bit-identical to BVT v3.1: 1.75..4.00_RAW, sfb=127, 0 B SMEM LUT)
  - Rate 8 (BVT v3.2 R400_DUAL2: 2x R200 W_hi + 0.25*W_lo, sfb=127 + sfb=125, 0 extra scale bytes)
  - Strict SM120 PDL ordering (griddepcontrol_wait at entry, __syncthreads before launch_dependents)
  - Strict -1 invalid-route guarding and 0-spill register budgets.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics.memory import shared_ptr_to_u32
from b12x.moe._shared.p8.bvt32.ops import (
    BVT3_MAX_EXPERTS,
    BVT3_PAL0_LO,
    BVT3_PAL0_LO_N0,
    BVT3_PAL1_LO,
    BVT3_PAL1_LO_N0,
    BVT3_RATE_SB_BYTES,
    RATE_200,
    RATE_400_DUAL2,
    b3_atomic_add_global_i32,
    b3_atomic_add_shared_u32,
    b3_clamp10,
    b3_cp_async_16b_cg,
    b3_cp_async_16b_cg_zfill0,
    b3_cp_async_commit,
    b3_cp_async_wait,
    b3_e2m1x8_dot_h2x4_f32,
    b3_e4m3x4_scale_to_h2x2,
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
    b3_ld_nc_u32,
    b3_ld_nc_u8,
    b3_ld_nc_v2_u32,
    b3_ld_shared_f32,
    b3_ld_shared_i32,
    b3_ld_shared_u32,
    b3_ld_shared_v2_u32,
    b3_ldmatrix_x4,
    b3_mma_4x_sfb_const,
    b3_pack_f32x2_to_bf16x2,
    b3_pack_f32x2_to_h2,
    b3_pin_r,
    b3_pow2_ceil_ue8m0,
    b3_shfl_up_i32,
    b3_shfl_xor_f32,
    b3_silu_cap10,
    b3_st_global_f16_from_f32,
    b3_st_global_f32,
    b3_st_global_i32,
    b3_st_global_u32,
    b3_st_global_u8,
    b3_st_global_v2_f32,
    b3_st_global_v2_u32,
    b3_st_global_v4_u32,
    b3_st_shared_f32,
    b3_st_shared_i32,
    b3_st_shared_u32,
    b3_swiglu_cap10,
    b3_unpack_bf16x2_to_f32x2,
    b3_unpack_h2_to_f32x2,
    bvt3_extract_ks_const,
    bvt3_extract_ks_half_const,
    bvt3_load_lane_const,
    bvt3_load_raw_const,
    bvt3_load_raw_half_const,
    bvt3_unpack_qmma_const,
    bvt3_unpack_seq_nib8_const,
)


@cute.jit
def _b3_sb_bytes_dyn(rate: Int32) -> Int64:
    # Exact 32*B per rate 0..8
    res = Int64(512)
    if rate == Int32(0):
        res = Int64(448)
    elif rate == Int32(1):
        res = Int64(512)
    elif rate == Int32(2):
        res = Int64(576)
    elif rate == Int32(3):
        res = Int64(640)
    elif rate == Int32(4):
        res = Int64(704)
    elif rate == Int32(5):
        res = Int64(768)
    elif rate == Int32(6):
        res = Int64(896)
    else:
        res = Int64(1024)
    return res


# =============================================================================
# 1. Standalone Input Prep (BF16 -> H128 -> K32_PERM -> MXFP8 E4M3/UE8M0-K32)
#    Used for standalone / prefill (M > 128); SKIPPED on decode (PreFfn does it!)
# =============================================================================


class Bvt32PrepAMxfp8Kernel:
    max_rregcount = 64

    def __init__(
        self, *, hidden: int = 5120, apply_h128: bool = True, use_pdl: bool = True
    ):
        self.hidden = int(hidden)
        self.apply_h128 = bool(apply_h128)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x_bf16_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        m_tokens: Int32,
        stream: cuda.CUstream,
    ):
        n_warps = m_tokens * Int32(self.hidden // 128)
        grid_x = (n_warps + Int32(7)) >> Int32(3)
        self.kernel(x_bf16_ptr, packed_a_ptr, scale_flat_ptr, m_tokens).launch(
            grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        x_bf16_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        m_tokens: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_g = Int32(bidx) * Int32(8) + (Int32(tidx) >> Int32(5))
        lane = Int32(tidx) & Int32(31)
        n_h128 = Int32(self.hidden // 128)
        if warp_g < m_tokens * n_h128:
            tok = warp_g // n_h128
            blk = warp_g - tok * n_h128
            col = (blk << Int32(7)) + (lane << Int32(2))
            x_addr = Int64(x_bf16_ptr.toint()) + (
                Int64(tok) * Int64(self.hidden) + Int64(col)
            ) * Int64(2)
            r0, r1 = b3_ld_nc_v2_u32(x_addr)
            v0, v1 = b3_unpack_bf16x2_to_f32x2(r0)
            v2, v3 = b3_unpack_bf16x2_to_f32x2(r1)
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
            q4 = b3_f32x4_to_e4m3x4(v0, v1, v2, v3, inv_s)
            b3_st_global_u32(
                Int64(packed_a_ptr.toint())
                + Int64(tok) * Int64(self.hidden)
                + Int64(col),
                q4,
            )
            if (lane & Int32(7)) == Int32(0):
                b3_st_global_u8(
                    Int64(scale_flat_ptr.toint())
                    + Int64(tok) * Int64(self.hidden // 32)
                    + Int64((blk << Int32(2)) + (lane >> Int32(3))),
                    ue,
                )
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# 2. Single-CTA 8-Warp Packed Histogram Route Grouper (Regimes 1 & 2)
# =============================================================================


_BVT32_ROUTE_GROUP_MAX_CTAS = 180
_BVT32_ROUTE_GROUP_MAX_ZERO_CTAS = _BVT32_ROUTE_GROUP_MAX_CTAS - 1


def bvt32_route_group_grid_x(
    m_tokens: int | Int32, topk: int, *, zero_invalid_routes: bool
):
    """Compute launch grid.x for Bvt32RouteGroupKernel.

    Shared by both Python callers/tests (int) and CuTe DSL launch staging
    (Int32). CTA 0 performs route grouping and valid-route scatter. When
    invalid-route zeroing is enabled, up to _BVT32_ROUTE_GROUP_MAX_ZERO_CTAS
    worker CTAs (8 warps each) clear invalid rows concurrently across SMs,
    capping total launch grid.x at _BVT32_ROUTE_GROUP_MAX_CTAS (180).
    """
    if not zero_invalid_routes:
        return 1
    r_total = m_tokens * topk
    zero_ctas = cutlass.min(
        _BVT32_ROUTE_GROUP_MAX_ZERO_CTAS,
        (cutlass.max(0, r_total) + 7) >> 3,
    )
    return 1 + zero_ctas


@cute.jit
def _zero_invalid_routes_coalesced(
    tids_i64: Int64,
    rt_out_i64: Int64,
    r_total: Int32,
    n_experts: Int32,
    gw: Int32,
    nw: Int32,
    lane: Int32,
    hidden: cutlass.Constexpr[int],
    route_is_fp16: cutlass.Constexpr[bool],
):
    """Zero invalid routes_out rows with warp-coalesced 16-byte global stores."""
    row_bytes = (
        Int64(hidden * 2) if cutlass.const_expr(route_is_fp16) else Int64(hidden * 4)
    )
    n_vec16 = (
        Int32(hidden // 8) if cutlass.const_expr(route_is_fp16) else Int32(hidden // 4)
    )
    r = gw
    while r < r_total:
        eid = b3_ld_nc_i32(tids_i64 + Int64(r) * Int64(4))
        if eid < Int32(0) or eid >= n_experts:
            row_addr = rt_out_i64 + Int64(r) * row_bytes
            j = lane
            while j < n_vec16:
                b3_st_global_v4_u32(
                    row_addr + Int64(j) * Int64(16),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                j = j + Int32(32)
        r = r + nw


class Bvt32RouteGroupKernel:
    max_rregcount = 64

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 6,
        hidden: int = 5120,
        tile_m_shift: int = 4,
        zero_invalid_routes: bool = True,
        route_is_fp16: bool = True,
        use_pdl: bool = True,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.tile_m_shift = int(tile_m_shift)
        self.zero_invalid_routes = bool(zero_invalid_routes)
        self.route_is_fp16 = bool(route_is_fp16)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        topk_ids_ptr: cute.Pointer,
        expert_rates_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,  # [num_tiles, work_ctr0, work_ctr1]
        routes_out_ptr: cute.Pointer,
        m_tokens: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = bvt32_route_group_grid_x(
            m_tokens, self.topk, zero_invalid_routes=self.zero_invalid_routes
        )
        self.kernel(
            topk_ids_ptr,
            expert_rates_ptr,
            d_sorted_tok_ptr,
            d_sorted_route_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            routes_out_ptr,
            m_tokens,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def _route_group_block0(
        self,
        s_wcnt2: Uint32,
        tids_i64: Int64,
        expert_rates_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        R: Int32,
        E: Int32,
    ) -> Int32:
        s_cnt = s_wcnt2 + Uint32(4 * 512 * 4)
        s_off = s_cnt + Uint32(512 * 4)
        s_toff_hi = s_off + Uint32(512 * 4)
        s_toff_lo = s_toff_hi + Uint32(512 * 4)
        s_wsum_r = s_toff_lo + Uint32(512 * 4)
        s_wsum_th = s_wsum_r + Uint32(16 * 4)
        s_wsum_tl = s_wsum_th + Uint32(16 * 4)
        tile_m = Int32(1 << self.tile_m_shift)

        for i in cutlass.range_constexpr(8):
            idx = tid + Int32(i * 256)
            b3_st_shared_u32(s_wcnt2 + Uint32(idx << Int32(2)), Uint32(0))
        if tid == Int32(0):
            meta_i64 = Int64(d_meta_ptr.toint())
            b3_st_global_i32(meta_i64 + Int64(4), Int32(0))
            b3_st_global_i32(meta_i64 + Int64(8), Int32(0))
        cute.arch.sync_threads()

        chunk = (((R + Int32(7)) >> Int32(3)) + Int32(31)) & Int32(~31)
        r_beg = warp * chunk
        if r_beg > R:
            r_beg = R
        r_end = (warp + Int32(1)) * chunk
        if r_end > R:
            r_end = R
        w_pair = warp >> Int32(1)
        w_hi = warp & Int32(1)
        w_inc = Uint32(0x00010000) if w_hi != Int32(0) else Uint32(1)

        r = r_beg + lane
        while r < r_end:
            eid = b3_ld_nc_i32(tids_i64 + Int64(r) * Int64(4))
            if eid >= Int32(0) and eid < E:
                b3_atomic_add_shared_u32(
                    s_wcnt2 + Uint32(((w_pair * Int32(512) + eid) << Int32(2))), w_inc
                )
            r = r + Int32(32)
        cute.arch.sync_threads()

        # Cross-warp exclusive prefix sum per expert
        for p in cutlass.range_constexpr(2):
            e = Int32(p * 256) + tid
            if e < E:
                acc = Int32(0)
                for wp in cutlass.range_constexpr(4):
                    addr = s_wcnt2 + Uint32(((Int32(wp * 512) + e) << Int32(2)))
                    packed = b3_ld_shared_u32(addr)
                    c_lo = Int32(packed & Uint32(0xFFFF))
                    c_hi = Int32(packed >> Uint32(16))
                    off_lo = Uint32(acc) & Uint32(0xFFFF)
                    acc = acc + c_lo
                    off_hi = Uint32(acc) & Uint32(0xFFFF)
                    acc = acc + c_hi
                    b3_st_shared_u32(addr, off_lo | (off_hi << Uint32(16)))
                b3_st_shared_i32(s_cnt + Uint32(e << Int32(2)), acc)
            else:
                b3_st_shared_i32(s_cnt + Uint32(e << Int32(2)), Int32(0))
        cute.arch.sync_threads()

        # LPT (Longest-Processing-Time-First): read rates ONCE and bucket rate >= 5 (R300/R400_DUAL2) FIRST!
        rates_i64 = Int64(expert_rates_ptr.toint())
        for p in cutlass.range_constexpr(2):
            e = Int32(p * 256) + tid
            c = b3_ld_shared_i32(s_cnt + Uint32(e << Int32(2))) if e < E else Int32(0)
            t = (
                ((c + tile_m - Int32(1)) >> Int32(self.tile_m_shift))
                if c > Int32(0)
                else Int32(0)
            )
            is_hi_i = (
                Int32(1)
                if (e < E and Int32(b3_ld_nc_u8(rates_i64 + Int64(e))) >= Int32(5))
                else Int32(0)
            )
            if e < E:
                b3_st_shared_i32(
                    s_cnt + Uint32(e << Int32(2)), (c << Int32(1)) | is_hi_i
                )
            th = t if is_hi_i != Int32(0) else Int32(0)
            tl = Int32(0) if is_hi_i != Int32(0) else t
            sr = c
            sth = th
            stl = tl
            for sh in cutlass.range_constexpr(5):
                off = 1 << sh
                nr = b3_shfl_up_i32(sr, off)
                nth = b3_shfl_up_i32(sth, off)
                ntl = b3_shfl_up_i32(stl, off)
                if lane >= Int32(off):
                    sr = sr + nr
                    sth = sth + nth
                    stl = stl + ntl
            b3_st_shared_i32(s_off + Uint32(e << Int32(2)), sr - c)
            b3_st_shared_i32(s_toff_hi + Uint32(e << Int32(2)), sth - th)
            b3_st_shared_i32(s_toff_lo + Uint32(e << Int32(2)), stl - tl)
            if lane == Int32(31):
                b3_st_shared_i32(
                    s_wsum_r + Uint32((Int32(p * 8) + warp) << Int32(2)), sr
                )
                b3_st_shared_i32(
                    s_wsum_th + Uint32((Int32(p * 8) + warp) << Int32(2)), sth
                )
                b3_st_shared_i32(
                    s_wsum_tl + Uint32((Int32(p * 8) + warp) << Int32(2)), stl
                )
        cute.arch.sync_threads()

        if tid < Int32(16):
            wr = b3_ld_shared_i32(s_wsum_r + Uint32(tid << Int32(2)))
            wth = b3_ld_shared_i32(s_wsum_th + Uint32(tid << Int32(2)))
            wtl = b3_ld_shared_i32(s_wsum_tl + Uint32(tid << Int32(2)))
            for sh in cutlass.range_constexpr(4):
                off = 1 << sh
                nr = b3_shfl_up_i32(wr, off, 0x0000FFFF)
                nth = b3_shfl_up_i32(wth, off, 0x0000FFFF)
                ntl = b3_shfl_up_i32(wtl, off, 0x0000FFFF)
                if tid >= Int32(off):
                    wr = wr + nr
                    wth = wth + nth
                    wtl = wtl + ntl
            b3_st_shared_i32(s_wsum_r + Uint32(tid << Int32(2)), wr)
            b3_st_shared_i32(s_wsum_th + Uint32(tid << Int32(2)), wth)
            b3_st_shared_i32(s_wsum_tl + Uint32(tid << Int32(2)), wtl)
            if tid == Int32(15):
                b3_st_global_i32(Int64(d_meta_ptr.toint()), wth + wtl)
        cute.arch.sync_threads()

        total_valid = b3_ld_shared_i32(s_wsum_r + Uint32(15 * 4))
        if total_valid > Int32(0):
            total_hi = b3_ld_shared_i32(s_wsum_th + Uint32(15 * 4))
            teid_i64 = Int64(d_tile_eid_ptr.toint())
            toff_i64 = Int64(d_tile_off_ptr.toint())
            tcnt_i64 = Int64(d_tile_cnt_ptr.toint())
            for p in cutlass.range_constexpr(2):
                e = Int32(p * 256) + tid
                if e < E:
                    wg = e >> Int32(5)
                    br = (
                        b3_ld_shared_i32(s_wsum_r + Uint32((wg - Int32(1)) << Int32(2)))
                        if wg > Int32(0)
                        else Int32(0)
                    )
                    bth = (
                        b3_ld_shared_i32(
                            s_wsum_th + Uint32((wg - Int32(1)) << Int32(2))
                        )
                        if wg > Int32(0)
                        else Int32(0)
                    )
                    btl = (
                        b3_ld_shared_i32(
                            s_wsum_tl + Uint32((wg - Int32(1)) << Int32(2))
                        )
                        if wg > Int32(0)
                        else Int32(0)
                    )
                    c_pack = b3_ld_shared_i32(s_cnt + Uint32(e << Int32(2)))
                    c = c_pack >> Int32(1)
                    is_hi_i = c_pack & Int32(1)
                    ob = b3_ld_shared_i32(s_off + Uint32(e << Int32(2))) + br
                    tb = (
                        (b3_ld_shared_i32(s_toff_hi + Uint32(e << Int32(2))) + bth)
                        if is_hi_i != Int32(0)
                        else (
                            total_hi
                            + b3_ld_shared_i32(s_toff_lo + Uint32(e << Int32(2)))
                            + btl
                        )
                    )
                    b3_st_shared_i32(s_off + Uint32(e << Int32(2)), ob)
                    if c > Int32(0):
                        nt = (c + tile_m - Int32(1)) >> Int32(self.tile_m_shift)
                        ti = Int32(0)
                        while ti < nt:
                            m_off = ti << Int32(self.tile_m_shift)
                            rem = c - m_off
                            cnt_t = rem if rem < tile_m else tile_m
                            g_off = Int64(tb + ti) * Int64(4)
                            b3_st_global_i32(teid_i64 + g_off, e)
                            b3_st_global_i32(toff_i64 + g_off, ob + m_off)
                            b3_st_global_i32(tcnt_i64 + g_off, cnt_t)
                            ti = ti + Int32(1)
            cute.arch.sync_threads()

            stok_i64 = Int64(d_sorted_tok_ptr.toint())
            srt_i64 = Int64(d_sorted_route_ptr.toint())
            r = r_beg + lane
            while r < r_end:
                eid = b3_ld_nc_i32(tids_i64 + Int64(r) * Int64(4))
                if eid >= Int32(0) and eid < E:
                    old = b3_atomic_add_shared_u32(
                        s_wcnt2 + Uint32(((w_pair * Int32(512) + eid) << Int32(2))),
                        w_inc,
                    )
                    rel = (
                        Int32(old >> Uint32(16))
                        if w_hi != Int32(0)
                        else Int32(old & Uint32(0xFFFF))
                    )
                    dst = b3_ld_shared_i32(s_off + Uint32(eid << Int32(2))) + rel
                    tok = r // Int32(self.topk)
                    b3_st_global_i32(stok_i64 + Int64(dst) * Int64(4), tok)
                    b3_st_global_i32(srt_i64 + Int64(dst) * Int64(4), r)
                r = r + Int32(32)
        return total_valid

    @cute.kernel
    def kernel(
        self,
        topk_ids_ptr: cute.Pointer,
        expert_rates_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
        m_tokens: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        # SMEM: s_wcnt2[4*512]=2048 u32, s_cnt[512], s_off[512], s_toff_hi[512], s_toff_lo[512], s_wsum_{r,th,tl}[16 each]
        smem = cute.arch.alloc_smem(Uint32, 4 * 512 + 4 * 512 + 48, alignment=16)
        s_wcnt2 = shared_ptr_to_u32(smem)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        R = m_tokens * Int32(self.topk) if m_tokens > Int32(0) else Int32(0)
        E = Int32(self.experts)
        tids_i64 = Int64(topk_ids_ptr.toint())

        if cutlass.const_expr(self.zero_invalid_routes):
            bidx, _, _ = cute.arch.block_idx()
            gdx, _, _ = cute.arch.grid_dim()
            rt_out_i64 = Int64(routes_out_ptr.toint())
            if Int32(bidx) != Int32(0):
                # Dedicated worker CTAs clear invalid routes concurrently with CTA 0.
                nw = (Int32(gdx) - Int32(1)) * Int32(8)
                gw = (Int32(bidx) - Int32(1)) * Int32(8) + warp
                _zero_invalid_routes_coalesced(
                    tids_i64,
                    rt_out_i64,
                    R,
                    E,
                    gw,
                    nw,
                    lane,
                    self.hidden,
                    self.route_is_fp16,
                )
            else:
                total_valid = self._route_group_block0(
                    s_wcnt2,
                    tids_i64,
                    expert_rates_ptr,
                    d_sorted_tok_ptr,
                    d_sorted_route_ptr,
                    d_tile_eid_ptr,
                    d_tile_off_ptr,
                    d_tile_cnt_ptr,
                    d_meta_ptr,
                    tid,
                    warp,
                    lane,
                    R,
                    E,
                )
                # Single-CTA fallback remains coalesced if launched with grid.x == 1.
                if Int32(gdx) == Int32(1) and total_valid < R:
                    _zero_invalid_routes_coalesced(
                        tids_i64,
                        rt_out_i64,
                        R,
                        E,
                        warp,
                        Int32(8),
                        lane,
                        self.hidden,
                        self.route_is_fp16,
                    )
        else:
            self._route_group_block0(
                s_wcnt2,
                tids_i64,
                expert_rates_ptr,
                d_sorted_tok_ptr,
                d_sorted_route_ptr,
                d_tile_eid_ptr,
                d_tile_off_ptr,
                d_tile_cnt_ptr,
                d_meta_ptr,
                tid,
                warp,
                lane,
                R,
                E,
            )
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# 3. REGIME 0 (M <= 128, R <= 24): 6 CTAs/SM Direct FP16 half2 Decode
# =============================================================================


@cute.jit
def _dec_k128_loop_rate(
    base_sb: Int64,
    s_x_h2: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k128: Int32,
    lane: Int32,
    rate: cutlass.Constexpr[int],
):
    t_in_4 = lane & Int32(3)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    p0_n0 = b3_pin_r(Uint32(BVT3_PAL0_LO_N0), lane)
    p1_n0 = b3_pin_r(Uint32(BVT3_PAL1_LO_N0), lane)
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    k128 = k_start
    while k128 < n_k128:
        sbp = base_sb + Int64(k128) * sb_bytes
        if cutlass.const_expr(int(rate) == RATE_400_DUAL2):
            # Only 8 raw u32 regs total (4 hi + 4 lo) instead of 16 -> DecW1 drops <= 64 regs (8 CTAs/SM)!
            rh = bvt3_load_raw_const(sbp, lane, RATE_200)
            rl = bvt3_load_raw_const(sbp + Int64(512), lane, RATE_200)
            for ks in cutlass.range_constexpr(4):
                xb0 = (
                    (((k128 << Int32(2)) + Int32(ks)) << Int32(4))
                    + (t_in_4 << Int32(1))
                ) << Int32(2)
                x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0))
                x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0 + Int32(32)))
                h0, h1 = bvt3_extract_ks_const(rh, ks, RATE_200)
                l0, l1 = bvt3_extract_ks_const(rl, ks, RATE_200)
                n0h = bvt3_unpack_seq_nib8_const(h0, p0_n0, p1_n0, RATE_200)
                n0l = bvt3_unpack_seq_nib8_const(l0, p0_n0, p1_n0, RATE_200)
                acc0 = (
                    acc0
                    + b3_e2m1x8_dot_h2x4_f32(n0h, x0, x1, x2, x3)
                    + Float32(0.25) * b3_e2m1x8_dot_h2x4_f32(n0l, x0, x1, x2, x3)
                )
                n1h = bvt3_unpack_seq_nib8_const(h1, p0_n0, p1_n0, RATE_200)
                n1l = bvt3_unpack_seq_nib8_const(l1, p0_n0, p1_n0, RATE_200)
                acc1 = (
                    acc1
                    + b3_e2m1x8_dot_h2x4_f32(n1h, x0, x1, x2, x3)
                    + Float32(0.25) * b3_e2m1x8_dot_h2x4_f32(n1l, x0, x1, x2, x3)
                )
        else:
            raw = bvt3_load_raw_const(sbp, lane, rate)
            for ks in cutlass.range_constexpr(4):
                xb0 = (
                    (((k128 << Int32(2)) + Int32(ks)) << Int32(4))
                    + (t_in_4 << Int32(1))
                ) << Int32(2)
                x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0))
                x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0 + Int32(32)))
                w0, w1 = bvt3_extract_ks_const(raw, ks, rate)
                n0 = bvt3_unpack_seq_nib8_const(w0, p0_n0, p1_n0, rate)
                acc0 = acc0 + b3_e2m1x8_dot_h2x4_f32(n0, x0, x1, x2, x3)
                n1 = bvt3_unpack_seq_nib8_const(w1, p0_n0, p1_n0, rate)
                acc1 = acc1 + b3_e2m1x8_dot_h2x4_f32(n1, x0, x1, x2, x3)
        k128 = k128 + k_step
    return acc0, acc1


@cute.jit
def _dec_k128_dispatch(
    base_sb: Int64,
    s_x_h2: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k128: Int32,
    lane: Int32,
    rate: Int32,
):
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    if rate == Int32(0):
        acc0, acc1 = _dec_k128_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, 0
        )
    elif rate == Int32(1):
        acc0, acc1 = _dec_k128_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, 1
        )
    elif rate == Int32(2):
        acc0, acc1 = _dec_k128_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, 2
        )
    elif rate == Int32(3):
        acc0, acc1 = _dec_k128_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, 3
        )
    elif rate == Int32(4):
        acc0, acc1 = _dec_k128_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, 4
        )
    elif rate == Int32(5):
        acc0, acc1 = _dec_k128_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, 5
        )
    elif rate == Int32(6):
        acc0, acc1 = _dec_k128_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, 6
        )
    elif rate == Int32(7):
        acc0, acc1 = _dec_k128_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, 7
        )
    else:
        acc0, acc1 = _dec_k128_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, 8
        )
    return acc0, acc1


class Bvt32DecW1FusedSiluKernel:
    max_rregcount = 64

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 6,
        hidden: int = 5120,
        inter: int = 1152,
        use_pdl: bool = True,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.inter = int(inter)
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
            packed_a_ptr,
            scale_flat_ptr,
            topk_ids_ptr,
            d_act_raw_ptr,
        ).launch(grid=(self.inter // 16, n_routes, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cute.arch.alloc_smem(
            Uint32, 2560, alignment=16
        )  # 10,240 B = half2[2560], aliased with float[4][16]
        s_x_h2 = shared_ptr_to_u32(smem)

        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        n16_idx = Int32(bidx)
        route = Int32(bidy)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)

        eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
        if eid < Int32(0) or eid >= Int32(self.experts):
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
        else:
            tok = route // Int32(self.topk)
            a_base = Int64(packed_a_ptr.toint()) + Int64(tok) * Int64(self.hidden)
            sf_base = Int64(scale_flat_ptr.toint()) + Int64(tok) * Int64(
                self.hidden // 32
            )
            for it in cutlass.range_constexpr(self.hidden // (4 * 128)):
                i = Int32(it * 128) + tid
                u4 = b3_ld_nc_u32(a_base + Int64(i << Int32(2)))
                ue = b3_ld_nc_u8(sf_base + Int64(i >> Int32(3)))
                h0, h1 = b3_e4m3x4_scale_to_h2x2(u4, ue)
                b3_st_shared_u32(s_x_h2 + Uint32((i << Int32(3)) + Int32(0)), h0)
                b3_st_shared_u32(s_x_h2 + Uint32((i << Int32(3)) + Int32(4)), h1)
            cute.arch.sync_threads()

            rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
            is_up = warp >> Int32(1)
            k_half = warp & Int32(1)
            n16_tot = (
                (Int32(self.inter // 16) + n16_idx) if is_up != Int32(0) else n16_idx
            )
            n_k128 = Int32(self.hidden // 128)
            e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
            base_sb = (
                Int64(w1_codes_ptr.toint())
                + e_off
                + Int64(n16_tot) * Int64(n_k128) * _b3_sb_bytes_dyn(rate)
            )

            acc0, acc1 = _dec_k128_dispatch(
                base_sb, s_x_h2, k_half, Int32(2), n_k128, lane, rate
            )
            acc0 = acc0 + b3_shfl_xor_f32(acc0, 1)
            acc0 = acc0 + b3_shfl_xor_f32(acc0, 2)
            acc1 = acc1 + b3_shfl_xor_f32(acc1, 1)
            acc1 = acc1 + b3_shfl_xor_f32(acc1, 2)
            cute.arch.sync_threads()
            if t_in_4 == Int32(0):
                b3_st_shared_f32(
                    s_x_h2 + Uint32(((warp * Int32(16) + r_in_8) << Int32(2))), acc0
                )
                b3_st_shared_f32(
                    s_x_h2
                    + Uint32(((warp * Int32(16) + r_in_8 + Int32(8)) << Int32(2))),
                    acc1,
                )
            cute.arch.sync_threads()
            if tid < Int32(16):
                rs_base = Int64(w1_scales_ptr.toint()) + Int64(eid) * Int64(
                    2 * self.inter * 2
                )
                col = n16_idx * Int32(16) + tid
                rsg = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                rsu = b3_ld_nc_f16_as_f32(rs_base + Int64(self.inter + col) * Int64(2))
                g = (
                    b3_ld_shared_f32(s_x_h2 + Uint32(tid << Int32(2)))
                    + b3_ld_shared_f32(s_x_h2 + Uint32((Int32(16) + tid) << Int32(2)))
                ) * rsg
                u = (
                    b3_ld_shared_f32(s_x_h2 + Uint32((Int32(32) + tid) << Int32(2)))
                    + b3_ld_shared_f32(s_x_h2 + Uint32((Int32(48) + tid) << Int32(2)))
                ) * rsu
                b3_st_global_f16_from_f32(
                    Int64(d_act_raw_ptr.toint())
                    + (Int64(route) * Int64(self.inter) + Int64(col)) * Int64(2),
                    b3_swiglu_cap10(g, u),
                )
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _dec_k128_half_loop_rate(
    base_sb: Int64,
    s_x_h2: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k128: Int32,
    lane: Int32,
    half: Int32,
    rate: cutlass.Constexpr[int],
) -> Float32:
    t_in_4 = lane & Int32(3)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    p0_n0 = b3_pin_r(Uint32(BVT3_PAL0_LO_N0), lane)
    p1_n0 = b3_pin_r(Uint32(BVT3_PAL1_LO_N0), lane)
    acc = Float32(0.0)
    k128 = k_start
    while k128 < n_k128:
        sbp = base_sb + Int64(k128) * sb_bytes
        if cutlass.const_expr(int(rate) == RATE_400_DUAL2):
            rh = bvt3_load_raw_half_const(sbp, lane, half, RATE_200)
            rl = bvt3_load_raw_half_const(sbp + Int64(512), lane, half, RATE_200)
            for ks in cutlass.range_constexpr(4):
                xb0 = (
                    (((k128 << Int32(2)) + Int32(ks)) << Int32(4))
                    + (t_in_4 << Int32(1))
                ) << Int32(2)
                x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0))
                x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0 + Int32(32)))
                wh = bvt3_extract_ks_half_const(rh, ks, RATE_200)
                wl = bvt3_extract_ks_half_const(rl, ks, RATE_200)
                nh = bvt3_unpack_seq_nib8_const(wh, p0_n0, p1_n0, RATE_200)
                nl = bvt3_unpack_seq_nib8_const(wl, p0_n0, p1_n0, RATE_200)
                acc = (
                    acc
                    + b3_e2m1x8_dot_h2x4_f32(nh, x0, x1, x2, x3)
                    + Float32(0.25) * b3_e2m1x8_dot_h2x4_f32(nl, x0, x1, x2, x3)
                )
        else:
            raw = bvt3_load_raw_half_const(sbp, lane, half, rate)
            for ks in cutlass.range_constexpr(4):
                xb0 = (
                    (((k128 << Int32(2)) + Int32(ks)) << Int32(4))
                    + (t_in_4 << Int32(1))
                ) << Int32(2)
                x0, x1 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0))
                x2, x3 = b3_ld_shared_v2_u32(s_x_h2 + Uint32(xb0 + Int32(32)))
                w = bvt3_extract_ks_half_const(raw, ks, rate)
                n0 = bvt3_unpack_seq_nib8_const(w, p0_n0, p1_n0, rate)
                acc = acc + b3_e2m1x8_dot_h2x4_f32(n0, x0, x1, x2, x3)
        k128 = k128 + k_step
    return acc


@cute.jit
def _dec_k128_half_dispatch(
    base_sb: Int64,
    s_x_h2: Uint32,
    k_start: Int32,
    k_step: Int32,
    n_k128: Int32,
    lane: Int32,
    half: Int32,
    rate: Int32,
) -> Float32:
    acc = Float32(0.0)
    if rate == Int32(0):
        acc = _dec_k128_half_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, half, 0
        )
    elif rate == Int32(1):
        acc = _dec_k128_half_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, half, 1
        )
    elif rate == Int32(2):
        acc = _dec_k128_half_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, half, 2
        )
    elif rate == Int32(3):
        acc = _dec_k128_half_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, half, 3
        )
    elif rate == Int32(4):
        acc = _dec_k128_half_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, half, 4
        )
    elif rate == Int32(5):
        acc = _dec_k128_half_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, half, 5
        )
    elif rate == Int32(6):
        acc = _dec_k128_half_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, half, 6
        )
    elif rate == Int32(7):
        acc = _dec_k128_half_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, half, 7
        )
    else:
        acc = _dec_k128_half_loop_rate(
            base_sb, s_x_h2, k_start, k_step, n_k128, lane, half, 8
        )
    return acc


class Bvt32DecW1N8FusedSiluKernel:
    """Fine-grained N=8 DecW1 (2x CTAs: 1,152 CTAs at R=8 on 188 SMs -> cuts 4-vs-3 SM tail in half!)."""

    max_rregcount = 64

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 6,
        hidden: int = 5120,
        inter: int = 1152,
        use_pdl: bool = True,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.inter = int(inter)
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
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cute.arch.alloc_smem(Uint32, 2560, alignment=16)
        s_x_h2 = shared_ptr_to_u32(smem)

        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        n8_idx = Int32(bidx)
        n16_idx = n8_idx >> Int32(1)
        half = n8_idx & Int32(1)
        route = Int32(bidy)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)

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
            tok = route // Int32(self.topk)
            a_base = Int64(packed_a_ptr.toint()) + Int64(tok) * Int64(self.hidden)
            sf_base = Int64(scale_flat_ptr.toint()) + Int64(tok) * Int64(
                self.hidden // 32
            )
            for it in cutlass.range_constexpr(self.hidden // (4 * 128)):
                i = Int32(it * 128) + tid
                u4 = b3_ld_nc_u32(a_base + Int64(i << Int32(2)))
                ue = b3_ld_nc_u8(sf_base + Int64(i >> Int32(3)))
                h0, h1 = b3_e4m3x4_scale_to_h2x2(u4, ue)
                b3_st_shared_u32(s_x_h2 + Uint32((i << Int32(3)) + Int32(0)), h0)
                b3_st_shared_u32(s_x_h2 + Uint32((i << Int32(3)) + Int32(4)), h1)
            cute.arch.sync_threads()

            rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
            is_up = warp >> Int32(1)
            k_half = warp & Int32(1)
            n16_tot = (
                (Int32(self.inter // 16) + n16_idx) if is_up != Int32(0) else n16_idx
            )
            n_k128 = Int32(self.hidden // 128)
            e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
            base_sb = (
                Int64(w1_codes_ptr.toint())
                + e_off
                + Int64(n16_tot) * Int64(n_k128) * _b3_sb_bytes_dyn(rate)
            )

            acc = _dec_k128_half_dispatch(
                base_sb, s_x_h2, k_half, Int32(2), n_k128, lane, half, rate
            )
            acc = acc + b3_shfl_xor_f32(acc, 1)
            acc = acc + b3_shfl_xor_f32(acc, 2)
            cute.arch.sync_threads()
            if t_in_4 == Int32(0):
                b3_st_shared_f32(
                    s_x_h2 + Uint32(((warp * Int32(8) + r_in_8) << Int32(2))), acc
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
                    b3_ld_shared_f32(s_x_h2 + Uint32(tid << Int32(2)))
                    + b3_ld_shared_f32(s_x_h2 + Uint32((Int32(8) + tid) << Int32(2)))
                ) * rsg
                u = (
                    b3_ld_shared_f32(s_x_h2 + Uint32((Int32(16) + tid) << Int32(2)))
                    + b3_ld_shared_f32(s_x_h2 + Uint32((Int32(24) + tid) << Int32(2)))
                ) * rsu
                b3_st_global_f16_from_f32(
                    Int64(d_act_raw_ptr.toint())
                    + (Int64(route) * Int64(self.inter) + Int64(col)) * Int64(2),
                    b3_swiglu_cap10(g, u),
                )
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class Bvt32DecW2FusedH128Kernel:
    max_rregcount = 64

    def __init__(
        self,
        *,
        experts: int = 384,
        hidden: int = 5120,
        inter: int = 1152,
        n_tile: int = 64,
        out_is_fp16: bool = True,
        apply_h128: bool = True,
        use_pdl: bool = True,
    ):
        self.experts = int(experts)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.n_tile = int(n_tile)
        self.out_is_fp16 = bool(out_is_fp16)
        self.apply_h128 = bool(apply_h128)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
        n_routes: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w2_codes_ptr,
            w2_offs_ptr,
            w2_rates_ptr,
            w2_scales_ptr,
            d_act_raw_ptr,
            topk_ids_ptr,
            routes_out_ptr,
        ).launch(
            grid=(self.hidden // self.n_tile, n_routes, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cute.arch.alloc_smem(
            Uint32, 2048, alignment=16
        )  # 8,192 B = half2[2048], covers I <= 4096
        s_x_h2 = shared_ptr_to_u32(smem)

        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        n_blk = Int32(bidx)
        route = Int32(bidy)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)

        eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
        if eid < Int32(0) or eid >= Int32(self.experts):
            if tid < Int32(self.n_tile):
                col = n_blk * Int32(self.n_tile) + tid
                if cutlass.const_expr(self.out_is_fp16):
                    b3_st_global_f16_from_f32(
                        Int64(routes_out_ptr.toint())
                        + (Int64(route) * Int64(self.hidden) + Int64(col)) * Int64(2),
                        Float32(0.0),
                    )
                else:
                    b3_st_global_f32(
                        Int64(routes_out_ptr.toint())
                        + (Int64(route) * Int64(self.hidden) + Int64(col)) * Int64(4),
                        Float32(0.0),
                    )
        else:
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

            rate = Int32(b3_ld_nc_u8(Int64(w2_rates_ptr.toint()) + Int64(eid)))
            n_k128 = Int32(self.inter // 128)
            e_off = b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(eid) * Int64(8))
            if cutlass.const_expr(self.n_tile == 32):
                n16_tot = n_blk * Int32(2) + (warp >> Int32(1))
                k_start = warp & Int32(1)
                k_step = Int32(2)
            else:
                n16_tot = n_blk * Int32(4) + warp
                k_start = Int32(0)
                k_step = Int32(1)
            base_sb = (
                Int64(w2_codes_ptr.toint())
                + e_off
                + Int64(n16_tot) * Int64(n_k128) * _b3_sb_bytes_dyn(rate)
            )

            acc0, acc1 = _dec_k128_dispatch(
                base_sb, s_x_h2, k_start, k_step, n_k128, lane, rate
            )
            acc0 = acc0 + b3_shfl_xor_f32(acc0, 1)
            acc0 = acc0 + b3_shfl_xor_f32(acc0, 2)
            acc1 = acc1 + b3_shfl_xor_f32(acc1, 1)
            acc1 = acc1 + b3_shfl_xor_f32(acc1, 2)

            if cutlass.const_expr(self.n_tile == 32):
                cute.arch.sync_threads()
                if t_in_4 == Int32(0):
                    b3_st_shared_f32(
                        s_x_h2 + Uint32(((warp * Int32(16) + r_in_8) << Int32(2))), acc0
                    )
                    b3_st_shared_f32(
                        s_x_h2
                        + Uint32(((warp * Int32(16) + r_in_8 + Int32(8)) << Int32(2))),
                        acc1,
                    )
                cute.arch.sync_threads()
                if tid < Int32(32):
                    half_n = tid >> Int32(4)
                    r_loc = tid & Int32(15)
                    col = n_blk * Int32(32) + tid
                    rs = b3_ld_nc_f16_as_f32(
                        Int64(w2_scales_ptr.toint())
                        + (Int64(eid) * Int64(self.hidden) + Int64(col)) * Int64(2)
                    )
                    val = (
                        b3_ld_shared_f32(
                            s_x_h2 + Uint32(((half_n * Int32(32) + r_loc) << Int32(2)))
                        )
                        + b3_ld_shared_f32(
                            s_x_h2
                            + Uint32(
                                ((half_n * Int32(32) + Int32(16) + r_loc) << Int32(2))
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
            else:
                if t_in_4 == Int32(0):
                    c0 = n16_tot * Int32(16) + r_in_8
                    c1 = c0 + Int32(8)
                    rs_base = Int64(w2_scales_ptr.toint()) + Int64(eid) * Int64(
                        self.hidden * 2
                    )
                    acc0 = acc0 * b3_ld_nc_f16_as_f32(rs_base + Int64(c0) * Int64(2))
                    acc1 = acc1 * b3_ld_nc_f16_as_f32(rs_base + Int64(c1) * Int64(2))
                    if cutlass.const_expr(self.out_is_fp16):
                        o_base = Int64(routes_out_ptr.toint()) + Int64(route) * Int64(
                            self.hidden * 2
                        )
                        b3_st_global_f16_from_f32(o_base + Int64(c0) * Int64(2), acc0)
                        b3_st_global_f16_from_f32(o_base + Int64(c1) * Int64(2), acc1)
                    else:
                        o_base = Int64(routes_out_ptr.toint()) + Int64(route) * Int64(
                            self.hidden * 4
                        )
                        b3_st_global_f32(o_base + Int64(c0) * Int64(4), acc0)
                        b3_st_global_f32(o_base + Int64(c1) * Int64(4), acc1)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# 4. REGIME 1 (M = 8..128): 4 CTAs/SM 3-Stage cp.async + ldmatrix + 4-MMA
# =============================================================================


@cute.jit
def _m16_stage_a_tok(
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    tid: Int32,
    stg: Int32,
    k128: Int32,
    hidden: cutlass.Constexpr[int],
):
    r = tid >> Int32(3)
    c = tid & Int32(7)
    c_swz = (c ^ (r & Int32(7))) << Int32(4)
    dst_a = s_a + Uint32((stg * Int32(16 * 128)) + (r * Int32(128)) + c_swz)
    tok = b3_ld_shared_i32(s_tok + Uint32(r << Int32(2)))
    if tok >= Int32(0):
        b3_cp_async_16b_cg(
            dst_a,
            packed_a_i64
            + Int64(tok) * Int64(hidden)
            + Int64((k128 << Int32(7)) + (c << Int32(4))),
        )
    else:
        b3_cp_async_16b_cg_zfill0(dst_a, packed_a_i64)
    if tid < Int32(16):
        tk = b3_ld_shared_i32(s_tok + Uint32(tid << Int32(2)))
        sf_w = (
            b3_ld_nc_u32(
                scale_flat_i64
                + Int64(tk) * Int64(hidden // 32)
                + Int64(k128 << Int32(2))
            )
            if tk >= Int32(0)
            else Uint32(0x7F7F7F7F)
        )
        b3_st_shared_u32(s_sfa + Uint32((stg * Int32(16) + tid) << Int32(2)), sf_w)
    b3_cp_async_commit()


@cute.jit
def _m16_w1_kloop_rate(
    g_acc,
    u_acc,
    w1_base_e: Int64,
    w_n16_g0: Int32,
    w_n16_u0: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
):
    n_k128 = Int32(hidden // 128)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    pal0_lo = b3_pin_r(Uint32(BVT3_PAL0_LO), lane)
    pal1_lo = b3_pin_r(Uint32(BVT3_PAL1_LO), lane)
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

        if cutlass.const_expr(int(rate) == RATE_400_DUAL2):
            # Issue ALL 8 raw ld.global.cs.v4 back-to-back (32 regs total = same as old hi-only!)
            # for 100% GDDR7 MLP overlap + SINGLE fused ks loop (1x ldmatrix.x4 instead of 2x)!
            rg0_h = bvt3_load_raw_const(addr_g0, lane, RATE_200)
            rg1_h = bvt3_load_raw_const(addr_g1, lane, RATE_200)
            ru0_h = bvt3_load_raw_const(addr_u0, lane, RATE_200)
            ru1_h = bvt3_load_raw_const(addr_u1, lane, RATE_200)
            rg0_l = bvt3_load_raw_const(addr_g0 + Int64(512), lane, RATE_200)
            rg1_l = bvt3_load_raw_const(addr_g1 + Int64(512), lane, RATE_200)
            ru0_l = bvt3_load_raw_const(addr_u0 + Int64(512), lane, RATE_200)
            ru1_l = bvt3_load_raw_const(addr_u1 + Int64(512), lane, RATE_200)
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
                # g_hi (sfb=127)
                w0, w1 = bvt3_extract_ks_const(rg0_h, ks, RATE_200)
                w2, w3 = bvt3_extract_ks_const(rg1_h, ks, RATE_200)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, RATE_200)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, RATE_200)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, RATE_200)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, RATE_200)
                out_g = b3_mma_4x_sfb_const(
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
                    127,
                )
                for ii in cutlass.range_constexpr(16):
                    g_acc[ii] = out_g[ii]
                # u_hi (sfb=127) — interleaved to double MMA latency hiding!
                w0, w1 = bvt3_extract_ks_const(ru0_h, ks, RATE_200)
                w2, w3 = bvt3_extract_ks_const(ru1_h, ks, RATE_200)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, RATE_200)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, RATE_200)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, RATE_200)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, RATE_200)
                out_u = b3_mma_4x_sfb_const(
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
                    127,
                )
                for ii in cutlass.range_constexpr(16):
                    u_acc[ii] = out_u[ii]
                # g_lo (sfb=125)
                w0, w1 = bvt3_extract_ks_const(rg0_l, ks, RATE_200)
                w2, w3 = bvt3_extract_ks_const(rg1_l, ks, RATE_200)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, RATE_200)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, RATE_200)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, RATE_200)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, RATE_200)
                out_g = b3_mma_4x_sfb_const(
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
                    125,
                )
                for ii in cutlass.range_constexpr(16):
                    g_acc[ii] = out_g[ii]
                # u_lo (sfb=125)
                w0, w1 = bvt3_extract_ks_const(ru0_l, ks, RATE_200)
                w2, w3 = bvt3_extract_ks_const(ru1_l, ks, RATE_200)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, RATE_200)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, RATE_200)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, RATE_200)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, RATE_200)
                out_u = b3_mma_4x_sfb_const(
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
                    125,
                )
                for ii in cutlass.range_constexpr(16):
                    u_acc[ii] = out_u[ii]
        else:
            rg0 = bvt3_load_raw_const(addr_g0, lane, rate)
            rg1 = bvt3_load_raw_const(addr_g1, lane, rate)
            ru0 = bvt3_load_raw_const(addr_u0, lane, rate)
            ru1 = bvt3_load_raw_const(addr_u1, lane, rate)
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
                w0, w1 = bvt3_extract_ks_const(rg0, ks, rate)
                w2, w3 = bvt3_extract_ks_const(rg1, ks, rate)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, rate)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, rate)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, rate)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, rate)
                out_g = b3_mma_4x_sfb_const(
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
                    127,
                )
                for ii in cutlass.range_constexpr(16):
                    g_acc[ii] = out_g[ii]
                w0, w1 = bvt3_extract_ks_const(ru0, ks, rate)
                w2, w3 = bvt3_extract_ks_const(ru1, ks, rate)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, rate)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, rate)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, rate)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, rate)
                out_u = b3_mma_4x_sfb_const(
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
                    127,
                )
                for ii in cutlass.range_constexpr(16):
                    u_acc[ii] = out_u[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class Bvt32M16W1FusedKernel:
    max_rregcount = 128

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        apply_h128: bool = True,
        grid_ctas: int = 752,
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
        ).launch(grid=(self.grid_ctas, 1, 1), block=(128, 1, 1), stream=stream)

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
        # Union: A[3][16][128]=6144B + SFA[3][16][4]=192B = 6336B (1584 u32); aliased with epi[16][128] half (4096B)
        smem = cute.arch.alloc_smem(Uint32, 1584 + 20, alignment=16)
        s_a = shared_ptr_to_u32(smem)
        s_sfa = s_a + Uint32(6144)
        s_tok = s_sfa + Uint32(192)
        s_task = s_tok + Uint32(64)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        sfa_row_lane = g_id + ((lane & Int32(1)) << Int32(3))

        n_n128 = Int32(self.inter // 128)
        meta_i64 = Int64(d_meta_ptr.toint())
        total_tasks = b3_ld_nc_i32(meta_i64) * n_n128
        packed_a_i64 = Int64(packed_a_ptr.toint())
        scale_flat_i64 = Int64(scale_flat_ptr.toint())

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
                    _m16_w1_kloop_rate(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        0,
                    )
                elif rate == Int32(1):
                    _m16_w1_kloop_rate(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        1,
                    )
                elif rate == Int32(2):
                    _m16_w1_kloop_rate(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        2,
                    )
                elif rate == Int32(3):
                    _m16_w1_kloop_rate(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        3,
                    )
                elif rate == Int32(4):
                    _m16_w1_kloop_rate(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        4,
                    )
                elif rate == Int32(5):
                    _m16_w1_kloop_rate(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        5,
                    )
                elif rate == Int32(6):
                    _m16_w1_kloop_rate(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        6,
                    )
                elif rate == Int32(7):
                    _m16_w1_kloop_rate(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        7,
                    )
                else:
                    _m16_w1_kloop_rate(
                        g_acc,
                        u_acc,
                        w1_base_e,
                        w_n16_g0,
                        w_n16_u0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        8,
                    )
                cute.arch.sync_threads()

                # Epilogue: SwiGLU cap10 -> s_a aliased as half[16][128]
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
                        b3_swiglu_cap10(
                            g_acc[ni * 4 + 0] * sg0, u_acc[ni * 4 + 0] * su0
                        ),
                        b3_swiglu_cap10(
                            g_acc[ni * 4 + 1] * sg1, u_acc[ni * 4 + 1] * su1
                        ),
                    )
                    h_r1 = b3_pack_f32x2_to_h2(
                        b3_swiglu_cap10(
                            g_acc[ni * 4 + 2] * sg0, u_acc[ni * 4 + 2] * su0
                        ),
                        b3_swiglu_cap10(
                            g_acc[ni * 4 + 3] * sg1, u_acc[ni * 4 + 3] * su1
                        ),
                    )
                    b3_st_shared_u32(
                        s_a + Uint32((r0 * Int32(128) + c) * Int32(2)), h_r0
                    )
                    b3_st_shared_u32(
                        s_a + Uint32((r1 * Int32(128) + c) * Int32(2)), h_r1
                    )
                cute.arch.sync_threads()

                # Fused H128 + K32_PERM + MXFP8 quant -> d_inter_a / d_inter_sf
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
def _m16_stage_a_tok_256(
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    tid: Int32,
    stg: Int32,
    k128: Int32,
    hidden: cutlass.Constexpr[int],
):
    if tid < Int32(128):
        r = tid >> Int32(3)
        c = tid & Int32(7)
        c_swz = (c ^ (r & Int32(7))) << Int32(4)
        dst_a = s_a + Uint32((stg * Int32(16 * 128)) + (r * Int32(128)) + c_swz)
        tok = b3_ld_shared_i32(s_tok + Uint32(r << Int32(2)))
        if tok >= Int32(0):
            b3_cp_async_16b_cg(
                dst_a,
                packed_a_i64
                + Int64(tok) * Int64(hidden)
                + Int64((k128 << Int32(7)) + (c << Int32(4))),
            )
        else:
            b3_cp_async_16b_cg_zfill0(dst_a, packed_a_i64)
    elif tid < Int32(144):
        row = tid - Int32(128)
        tk = b3_ld_shared_i32(s_tok + Uint32(row << Int32(2)))
        sf_w = (
            b3_ld_nc_u32(
                scale_flat_i64
                + Int64(tk) * Int64(hidden // 32)
                + Int64(k128 << Int32(2))
            )
            if tk >= Int32(0)
            else Uint32(0x7F7F7F7F)
        )
        b3_st_shared_u32(s_sfa + Uint32((stg * Int32(16) + row) << Int32(2)), sf_w)
    b3_cp_async_commit()


@cute.jit
def _m16_w1_8w_kloop_rate(
    acc,
    w1_base_e: Int64,
    w_n16_0: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
):
    n_k128 = Int32(hidden // 128)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    pal0_lo = b3_pin_r(Uint32(BVT3_PAL0_LO), lane)
    pal1_lo = b3_pin_r(Uint32(BVT3_PAL1_LO), lane)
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

        if cutlass.const_expr(int(rate) == RATE_400_DUAL2):
            r0_h = bvt3_load_raw_const(addr0, lane, RATE_200)
            r1_h = bvt3_load_raw_const(addr1, lane, RATE_200)
            r0_l = bvt3_load_raw_const(addr0 + Int64(512), lane, RATE_200)
            r1_l = bvt3_load_raw_const(addr1 + Int64(512), lane, RATE_200)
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
                w0, w1 = bvt3_extract_ks_const(r0_h, ks, RATE_200)
                w2, w3 = bvt3_extract_ks_const(r1_h, ks, RATE_200)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, RATE_200)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, RATE_200)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, RATE_200)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, RATE_200)
                out_d = b3_mma_4x_sfb_const(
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
                    127,
                )
                for ii in cutlass.range_constexpr(16):
                    acc[ii] = out_d[ii]
                w0, w1 = bvt3_extract_ks_const(r0_l, ks, RATE_200)
                w2, w3 = bvt3_extract_ks_const(r1_l, ks, RATE_200)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, RATE_200)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, RATE_200)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, RATE_200)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, RATE_200)
                out_d = b3_mma_4x_sfb_const(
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
                    125,
                )
                for ii in cutlass.range_constexpr(16):
                    acc[ii] = out_d[ii]
        else:
            r0 = bvt3_load_raw_const(addr0, lane, rate)
            r1 = bvt3_load_raw_const(addr1, lane, rate)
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
                w0, w1 = bvt3_extract_ks_const(r0, ks, rate)
                w2, w3 = bvt3_extract_ks_const(r1, ks, rate)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, rate)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, rate)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, rate)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, rate)
                out_d = b3_mma_4x_sfb_const(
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
                    127,
                )
                for ii in cutlass.range_constexpr(16):
                    acc[ii] = out_d[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class Bvt32M16W1Fused8WarpKernel:
    """8-warp (256T) Gate||Up parallel M16W1: 2x faster per-task latency & 3 CTAs/SM (24 warps/SM)!"""

    max_rregcount = 80

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        apply_h128: bool = True,
        grid_ctas: int = 564,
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
        ).launch(grid=(self.grid_ctas, 1, 1), block=(256, 1, 1), stream=stream)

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
        # Union: A[3][16][128]=6144B + SFA[3][16][4]=192B (6336B) aliased with G[16][128](4096B) + U[16][128](4096B) = 8192B (2048 u32)
        smem = cute.arch.alloc_smem(Uint32, 2048 + 20, alignment=16)
        s_a = shared_ptr_to_u32(smem)
        s_sfa = s_a + Uint32(6144)
        s_tok = s_a + Uint32(8192)
        s_task = s_tok + Uint32(64)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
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

        n_n128 = Int32(self.inter // 128)
        meta_i64 = Int64(d_meta_ptr.toint())
        total_tasks = b3_ld_nc_i32(meta_i64) * n_n128
        packed_a_i64 = Int64(packed_a_ptr.toint())
        scale_flat_i64 = Int64(scale_flat_ptr.toint())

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
                    _m16_w1_8w_kloop_rate(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        0,
                    )
                elif rate == Int32(1):
                    _m16_w1_8w_kloop_rate(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        1,
                    )
                elif rate == Int32(2):
                    _m16_w1_8w_kloop_rate(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        2,
                    )
                elif rate == Int32(3):
                    _m16_w1_8w_kloop_rate(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        3,
                    )
                elif rate == Int32(4):
                    _m16_w1_8w_kloop_rate(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        4,
                    )
                elif rate == Int32(5):
                    _m16_w1_8w_kloop_rate(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        5,
                    )
                elif rate == Int32(6):
                    _m16_w1_8w_kloop_rate(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        6,
                    )
                elif rate == Int32(7):
                    _m16_w1_8w_kloop_rate(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        7,
                    )
                else:
                    _m16_w1_8w_kloop_rate(
                        acc,
                        w1_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
                        s_tok,
                        packed_a_i64,
                        scale_flat_i64,
                        tid,
                        lane,
                        ld_r,
                        ld_c_hi,
                        ld_swz,
                        sfa_row_lane,
                        self.hidden,
                        8,
                    )
                cute.arch.sync_threads()

                # Epilogue: warps 0..3 -> s_a[0..4095] silu_cap10(g*sg), warps 4..7 -> s_a[4096..8191] clamp10(u*su)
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
                    v0 = acc[ni * 4 + 0] * s0
                    v1 = acc[ni * 4 + 1] * s1
                    v2 = acc[ni * 4 + 2] * s0
                    v3 = acc[ni * 4 + 3] * s1
                    if is_up == Int32(0):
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
                        s_a + plane_off + Uint32((r0 * Int32(128) + c) * Int32(2)),
                        b3_pack_f32x2_to_h2(v0, v1),
                    )
                    b3_st_shared_u32(
                        s_a + plane_off + Uint32((r1 * Int32(128) + c) * Int32(2)),
                        b3_pack_f32x2_to_h2(v2, v3),
                    )
                cute.arch.sync_threads()

                # 8-warp parallel SwiGLU combine + H128 + K32_PERM + MXFP8 quant -> d_inter_a / d_inter_sf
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
def _m16_stage_a_inter(
    s_a: Uint32,
    s_sfa: Uint32,
    inter_a_i64: Int64,
    inter_sf_i64: Int64,
    t_off: Int32,
    t_cnt: Int32,
    tid: Int32,
    stg: Int32,
    k128: Int32,
    inter: cutlass.Constexpr[int],
):
    r = tid >> Int32(3)
    c = tid & Int32(7)
    c_swz = (c ^ (r & Int32(7))) << Int32(4)
    dst_a = s_a + Uint32((stg * Int32(16 * 128)) + (r * Int32(128)) + c_swz)
    if r < t_cnt:
        b3_cp_async_16b_cg(
            dst_a,
            inter_a_i64
            + Int64(t_off + r) * Int64(inter)
            + Int64((k128 << Int32(7)) + (c << Int32(4))),
        )
    else:
        b3_cp_async_16b_cg_zfill0(dst_a, inter_a_i64)
    if tid < Int32(16):
        sf_w = (
            b3_ld_nc_u32(
                inter_sf_i64
                + Int64(t_off + tid) * Int64(inter // 32)
                + Int64(k128 << Int32(2))
            )
            if tid < t_cnt
            else Uint32(0x7F7F7F7F)
        )
        b3_st_shared_u32(s_sfa + Uint32((stg * Int32(16) + tid) << Int32(2)), sf_w)
    b3_cp_async_commit()


@cute.jit
def _m16_w2_kloop_rate(
    d_acc,
    w2_base_e: Int64,
    w_n16_0: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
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
    inter: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
):
    n_k128 = Int32(inter // 128)
    sb_bytes = Int64(BVT3_RATE_SB_BYTES[int(rate)])
    pal0_lo = b3_pin_r(Uint32(BVT3_PAL0_LO), lane)
    pal1_lo = b3_pin_r(Uint32(BVT3_PAL1_LO), lane)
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

        if cutlass.const_expr(int(rate) == RATE_400_DUAL2):
            # Issue ALL 4 raw ld.global.cs.v4 back-to-back (16 regs total!) + SINGLE fused ks loop!
            r0_h = bvt3_load_raw_const(addr0, lane, RATE_200)
            r1_h = bvt3_load_raw_const(addr1, lane, RATE_200)
            r0_l = bvt3_load_raw_const(addr0 + Int64(512), lane, RATE_200)
            r1_l = bvt3_load_raw_const(addr1 + Int64(512), lane, RATE_200)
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
                # hi plane (sfb=127)
                w0, w1 = bvt3_extract_ks_const(r0_h, ks, RATE_200)
                w2, w3 = bvt3_extract_ks_const(r1_h, ks, RATE_200)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, RATE_200)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, RATE_200)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, RATE_200)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, RATE_200)
                out_d = b3_mma_4x_sfb_const(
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
                    127,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
                # lo plane (sfb=125)
                w0, w1 = bvt3_extract_ks_const(r0_l, ks, RATE_200)
                w2, w3 = bvt3_extract_ks_const(r1_l, ks, RATE_200)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, RATE_200)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, RATE_200)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, RATE_200)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, RATE_200)
                out_d = b3_mma_4x_sfb_const(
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
                    125,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
        else:
            r0 = bvt3_load_raw_const(addr0, lane, rate)
            r1 = bvt3_load_raw_const(addr1, lane, rate)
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
                w0, w1 = bvt3_extract_ks_const(r0, ks, rate)
                w2, w3 = bvt3_extract_ks_const(r1, ks, rate)
                b00, b01 = bvt3_unpack_qmma_const(w0, pal0_lo, pal1_lo, rate)
                b10, b11 = bvt3_unpack_qmma_const(w1, pal0_lo, pal1_lo, rate)
                b20, b21 = bvt3_unpack_qmma_const(w2, pal0_lo, pal1_lo, rate)
                b30, b31 = bvt3_unpack_qmma_const(w3, pal0_lo, pal1_lo, rate)
                out_d = b3_mma_4x_sfb_const(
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
                    127,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class Bvt32M16W2Kernel:
    max_rregcount = 80

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        out_is_fp16: bool = True,
        grid_ctas: int = 1128,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.out_is_fp16 = bool(out_is_fp16)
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
        routes_out_ptr: cute.Pointer,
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
            routes_out_ptr,
        ).launch(grid=(self.grid_ctas, 1, 1), block=(128, 1, 1), stream=stream)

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
        routes_out_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cute.arch.alloc_smem(Uint32, 1584 + 20, alignment=16)
        s_a = shared_ptr_to_u32(smem)
        s_sfa = s_a + Uint32(6144)
        s_route = s_sfa + Uint32(192)
        s_task = s_route + Uint32(64)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        sfa_row_lane = g_id + ((lane & Int32(1)) << Int32(3))

        n_n128 = Int32(self.hidden // 128)
        meta_i64 = Int64(d_meta_ptr.toint())
        total_tasks = b3_ld_nc_i32(meta_i64) * n_n128
        ia_i64 = Int64(d_inter_a_ptr.toint())
        isf_i64 = Int64(d_inter_sf_ptr.toint())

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
                    _m16_w2_kloop_rate(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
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
                        self.inter,
                        0,
                    )
                elif rate == Int32(1):
                    _m16_w2_kloop_rate(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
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
                        self.inter,
                        1,
                    )
                elif rate == Int32(2):
                    _m16_w2_kloop_rate(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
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
                        self.inter,
                        2,
                    )
                elif rate == Int32(3):
                    _m16_w2_kloop_rate(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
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
                        self.inter,
                        3,
                    )
                elif rate == Int32(4):
                    _m16_w2_kloop_rate(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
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
                        self.inter,
                        4,
                    )
                elif rate == Int32(5):
                    _m16_w2_kloop_rate(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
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
                        self.inter,
                        5,
                    )
                elif rate == Int32(6):
                    _m16_w2_kloop_rate(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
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
                        self.inter,
                        6,
                    )
                elif rate == Int32(7):
                    _m16_w2_kloop_rate(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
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
                        self.inter,
                        7,
                    )
                else:
                    _m16_w2_kloop_rate(
                        d_acc,
                        w2_base_e,
                        w_n16_0,
                        s_a,
                        s_sfa,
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
                        self.inter,
                        8,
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


# =============================================================================
# 5. Deterministic Top-K Weighted Reducer (Standalone & Prefill)
# =============================================================================


class Bvt32ReduceTopkKernel:
    max_rregcount = 48

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 6,
        hidden: int = 5120,
        in_is_fp16: bool = True,
        accumulate_output: bool = False,
        use_pdl: bool = True,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.in_is_fp16 = bool(in_is_fp16)
        self.accumulate_output = bool(accumulate_output)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        routes_in_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        y_bf16_ptr: cute.Pointer,
        m_tokens: Int32,
        stream: cuda.CUstream,
    ):
        total = m_tokens * Int32(self.hidden // 4)
        grid_x = (total + Int32(255)) >> Int32(8)
        self.kernel(
            routes_in_ptr, topk_ids_ptr, topk_weights_ptr, y_bf16_ptr, m_tokens
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        routes_in_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        y_bf16_ptr: cute.Pointer,
        m_tokens: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        idx = Int32(bidx) * Int32(256) + Int32(tidx)
        h4 = Int32(self.hidden // 4)
        if idx < m_tokens * h4:
            tok = idx // h4
            col = (idx - tok * h4) << Int32(2)
            s0 = Float32(0.0)
            s1 = Float32(0.0)
            s2 = Float32(0.0)
            s3 = Float32(0.0)
            tids_i64 = Int64(topk_ids_ptr.toint())
            twts_i64 = Int64(topk_weights_ptr.toint())
            rin_i64 = Int64(routes_in_ptr.toint())
            for k in cutlass.range_constexpr(self.topk):
                r_idx = tok * Int32(self.topk) + Int32(k)
                eid = b3_ld_nc_i32(tids_i64 + Int64(r_idx) * Int64(4))
                if eid >= Int32(0) and eid < Int32(self.experts):
                    w = b3_ld_nc_f32(twts_i64 + Int64(r_idx) * Int64(4))
                    if cutlass.const_expr(self.in_is_fp16):
                        u0, u1 = b3_ld_cs_v2_u32(
                            rin_i64
                            + (Int64(r_idx) * Int64(self.hidden) + Int64(col))
                            * Int64(2)
                        )
                        v0, v1 = b3_unpack_h2_to_f32x2(u0)
                        v2, v3 = b3_unpack_h2_to_f32x2(u1)
                    else:
                        v0, v1, v2, v3 = b3_ld_cs_v4_f32(
                            rin_i64
                            + (Int64(r_idx) * Int64(self.hidden) + Int64(col))
                            * Int64(4)
                        )
                    s0 = s0 + v0 * w
                    s1 = s1 + v1 * w
                    s2 = s2 + v2 * w
                    s3 = s3 + v3 * w
            y_addr = Int64(y_bf16_ptr.toint()) + (
                Int64(tok) * Int64(self.hidden) + Int64(col)
            ) * Int64(2)
            if cutlass.const_expr(self.accumulate_output):
                yu0, yu1 = b3_ld_cs_v2_u32(y_addr)
                e0, e1 = b3_unpack_bf16x2_to_f32x2(yu0)
                e2, e3 = b3_unpack_bf16x2_to_f32x2(yu1)
                s0 = s0 + e0
                s1 = s1 + e1
                s2 = s2 + e2
                s3 = s3 + e3
            o0 = b3_pack_f32x2_to_bf16x2(s0, s1)
            o1 = b3_pack_f32x2_to_bf16x2(s2, s3)
            b3_st_global_v2_u32(y_addr, o0, o1)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()
