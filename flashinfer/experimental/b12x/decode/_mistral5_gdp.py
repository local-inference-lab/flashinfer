"""Zero-barrier SM120 GDP wo + Tile-AR_5632 + WideRes_3Stream megakernel (v9) for Mistral 5.

Implements ``Mistral5GdpWoArWideResKernel`` (100% Pure-CuTeDSL, 0 `.cu`/`.so`,
0 grid barriers, 256 threads / 16 half-warps, 176 N32 PUSH CTAs across ALL M=1..128):
  - **100%-warp-utilized 176-CTA N32 MXFP8 ``wo [5632, 640]``:**
      * ``max_tokens <= 8`` (BF16 ``gated``): zero-SMEM ``2 N16 x 4 K-splits`` (8/8 warps active).
      * ``9 <= max_tokens <= 16`` (BF16 ``gated``): zero-SMEM ``2 m8 x 2 N16 x 2 K-splits`` (8/8 warps active).
      * ``max_tokens > 16``: native SM120 ``mxfp8_mma_m16n8k32_f32_e4m3`` (5 K128 steps,
        zero FP8->BF16 dequant, 24.5 KiB SMEM @ M<=64!) when ``input_is_mxfp8=True``, or
        2-stage K64 W8A16 BF16 fallback when ``input_is_mxfp8=False``.
  - **75% GMEM skip on ``rsag``:** PUSH CTAs write ``wo_local_out`` only for ``owner == rank``
    tiles; non-owner tiles skip local store, local load, and local ``wo_tile_sync`` spin!
  - **1-wave Tile-AR_5632 + 2-pass non-blocking ``rsag``:**
      * ``max_tokens <= 4``: ``ep_parts = 4`` (11 tiles/CTA <= 16 half-warps -> ALL 44 tiles
        poll simultaneously in 1 wave; 180..192 total CTAs = 1 wave on 188 SMs!).
      * ``max_tokens >= 8``: ``ep_parts = 1`` (0 cross-CTA ``ep_sq`` atomic!). On ``rsag``,
        Pass A reduces & publishes all 11 ``owner == rank`` tiles simultaneously (11 <= 16
        half-warps, 0 head-of-line blocking!), then Pass B gathers the 33 remote AG tiles.
  - **Unconditional ``row_c == 0`` drain guard:** drains all 44 ``wo_tile_sync`` flags on
    ``row_c == 0`` regardless of ``row_act`` before ``fin_addr`` advances Lamport epoch &
    ``replay_tag`` (zero replay race for ``0 <= live_tokens <= rows``).
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    round_satfinite_bf16_f32,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_l2hint,
    create_l2_evict_first_policy,
    ld_global_cg_f32,
    ld_global_cg_i32,
    ld_global_cg_u32,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u8,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32, mxfp8_mma_m16n8k32_f32_e4m3
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.sync import (
    fence_acq_rel_gpu,
    ld_global_acquire_i32,
    st_global_release_i32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import align_up
from b12x._lib.utils.device import (
    cuda_device_context,
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import unpack_bf16x2
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _e4m3x4_scaled_to_bf16x2x2_sm120,
    _f8_128x4_offset,
    _ld_global_nc_u8,
    _ue8m0_to_bf16x2_sm120,
)
from b12x.moe._fused_router_topk import (
    _atomic_add_acq_rel_gpu_i32,
    _st_relaxed_gpu_i32,
    _warp_reduce_sum_f32,
)

from ._mistral5_moe import _div_rn_f32, _rsqrt_exact_f32
from ._tile_ar import (
    LAMPORT_MAX_BANKS,
    TILE_COLS_128,
    encode_slot_mode,
    tile_ar_advance_epoch_direct,
    tile_ar_push_pack_oneshot,
    tile_ar_push_pack_rs,
    tile_ar_read_epoch_only,
    tile_ar_recv_tile128_halfwarp,
    tile_ar_slot_and_bank_offset,
)
from ._w4a8_layer import (
    GB202_MID_M_MAX_TOKENS,
    GB202_MID_M_SMEM_LIMIT,
    GB202_SMALL_M_MAX_TOKENS,
    _spin_wait_eq_i32,
    query_persistent_blocks_per_sm,
)


M5_GDP_EPILOGUE_OUTPUT_ONLY = 0
M5_GDP_EPILOGUE_WIDE_RES_3STREAM = 1
M5_GDP_VALID_EPILOGUE_MODES = (
    M5_GDP_EPILOGUE_OUTPUT_ONLY,
    M5_GDP_EPILOGUE_WIDE_RES_3STREAM,
)


@dsl_user_op
def _ld_shared_v2_u32(saddr: Int32, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(saddr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.u32 {$0, $1}, [$2];",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_shared_u32_ro(saddr: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(saddr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _mxfp8_wo_smallm_n32_cta(
    x_base: Int64,
    w_base: Int64,
    s_base: Int64,
    out_base: Int64,
    smem_base: Int32,
    n32_tile: Int32,
    tid: Int32,
    rows: Int32,
    live_tokens: Int32,
    *,
    in_features: cutlass.Constexpr[int],
    out_features: cutlass.Constexpr[int],
    max_tokens: cutlass.Constexpr[int],
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    ar_transport: cutlass.Constexpr[str],
) -> None:
    """Zero-SMEM 256-thr 100%-warp-utilized N32 MXFP8 TC-GEMV for ``wo [5632, 640]`` (M<=16).

    - ``max_tokens <= 8``: 8 warps = ``(2 N16 halves) x (4 K-splits of 5 k32)`` -> 8/8 warps active!
    - ``9 <= max_tokens <= 16``: 8 warps = ``(2 m8 tiles) x (2 N16 halves) x (2 K-splits of 10 k32)`` -> 8/8 active!
    - On ``rsag``, skips ``wo_local_out`` GMEM store for ``owner != rank`` tiles (75% less write traffic!).
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    first_n = n32_tile * Int32(32)
    tile_h = n32_tile >> Int32(2)
    store_local = (
        Boolean(True)
        if const_expr(world_size == 1 or ar_transport == "oneshot")
        else ((tile_h % Int32(world_size)) == rank)
    )
    k_blocks4 = in_features // 128
    x_row_bytes = Int64(in_features * 2)

    if const_expr(max_tokens <= 8):
        # 2 N16 halves (warp >> 2) x 4 K-splits (warp & 3), 5 k32/warp exact for K=640.
        n_half = warp >> Int32(2)
        wk = warp & Int32(3)
        k32_per_w = (in_features // 32) // 4  # 5
        w_beg = wk * Int32(k32_per_w)
        row_a = first_n + n_half * Int32(16) + group
        row_b = row_a + Int32(8)
        r0 = cutlass.min(group, rows - Int32(1))
        k_col0 = w_beg * Int32(32) + quad * Int32(8)
        wa_p = w_base + Int64(row_a) * Int64(in_features) + Int64(k_col0)
        wb_p = w_base + Int64(row_b) * Int64(in_features) + Int64(k_col0)
        x0_p = x_base + Int64(r0) * x_row_bytes + Int64(k_col0) * Int64(2)
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        for ks in cutlass.range_constexpr(k32_per_w):
            g_idx = w_beg + Int32(ks)
            pa0, pa1 = ld_global_nc_v2_u32(wa_p + Int64(ks * 32))
            pb0, pb1 = ld_global_nc_v2_u32(wb_p + Int64(ks * 32))
            sa_bf = _ue8m0_to_bf16x2_sm120(
                _ld_global_nc_u8(s_base + _f8_128x4_offset(row_a, g_idx, k_blocks4))
            )
            sb_bf = _ue8m0_to_bf16x2_sm120(
                _ld_global_nc_u8(s_base + _f8_128x4_offset(row_b, g_idx, k_blocks4))
            )
            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa_bf)
            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa_bf)
            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb_bf)
            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb_bf)
            x0, x1, x2, x3 = ld_global_v4_u32(x0_p + Int64(ks * 64))
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
            )
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
            )

        # 8 warps x 128 floats = 4,096 B SMEM: [n_half=0..1, wk=0..3, r=0..7, col=0..15]
        ep_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((8 * 128,)),
        )
        r_lo = quad * Int32(2)
        wb_s = warp * Int32(128)
        ep_smem[wb_s + r_lo * Int32(16) + group] = a0
        ep_smem[wb_s + (r_lo + Int32(1)) * Int32(16) + group] = a1
        ep_smem[wb_s + r_lo * Int32(16) + group + Int32(8)] = a2
        ep_smem[wb_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = a3
        cute.arch.sync_threads()

        if tid < Int32(32):
            r_abs = tid >> Int32(2)  # 0..7
            q4 = tid & Int32(3)  # 0..3 -> 8 cols each across N32
            if r_abs < rows:
                nh = q4 >> Int32(1)
                hn = q4 & Int32(1)
                be = nh * Int32(512) + r_abs * Int32(16) + hn * Int32(8)
                f0 = (
                    ep_smem[be]
                    + ep_smem[be + Int32(128)]
                    + ep_smem[be + Int32(256)]
                    + ep_smem[be + Int32(384)]
                )
                f1 = (
                    ep_smem[be + Int32(1)]
                    + ep_smem[be + Int32(129)]
                    + ep_smem[be + Int32(257)]
                    + ep_smem[be + Int32(385)]
                )
                f2 = (
                    ep_smem[be + Int32(2)]
                    + ep_smem[be + Int32(130)]
                    + ep_smem[be + Int32(258)]
                    + ep_smem[be + Int32(386)]
                )
                f3 = (
                    ep_smem[be + Int32(3)]
                    + ep_smem[be + Int32(131)]
                    + ep_smem[be + Int32(259)]
                    + ep_smem[be + Int32(387)]
                )
                f4 = (
                    ep_smem[be + Int32(4)]
                    + ep_smem[be + Int32(132)]
                    + ep_smem[be + Int32(260)]
                    + ep_smem[be + Int32(388)]
                )
                f5 = (
                    ep_smem[be + Int32(5)]
                    + ep_smem[be + Int32(133)]
                    + ep_smem[be + Int32(261)]
                    + ep_smem[be + Int32(389)]
                )
                f6 = (
                    ep_smem[be + Int32(6)]
                    + ep_smem[be + Int32(134)]
                    + ep_smem[be + Int32(262)]
                    + ep_smem[be + Int32(390)]
                )
                f7 = (
                    ep_smem[be + Int32(7)]
                    + ep_smem[be + Int32(135)]
                    + ep_smem[be + Int32(263)]
                    + ep_smem[be + Int32(391)]
                )
                p0 = pack_f32x2_to_bfloat2(f0, f1)
                p1 = pack_f32x2_to_bfloat2(f2, f3)
                p2 = pack_f32x2_to_bfloat2(f4, f5)
                p3 = pack_f32x2_to_bfloat2(f6, f7)
                col8 = first_n + q4 * Int32(8)
                if store_local:
                    elem_off = Int64(r_abs) * Int64(out_features) + Int64(col8)
                    st_global_v4_u32(out_base + elem_off * Int64(2), p0, p1, p2, p3)
                if const_expr(world_size > 1):
                    if r_abs < live_tokens:
                        pidx = Int64(r_abs) * Int64(out_features // 8) + Int64(
                            col8 >> Int32(3)
                        )
                        if const_expr(ar_transport == "oneshot"):
                            tile_ar_push_pack_oneshot(
                                slot_table,
                                region_bytes,
                                shard_packs,
                                bank_off_packs,
                                pidx,
                                p0,
                                p1,
                                p2,
                                p3,
                                rank,
                                world_size,
                            )
                        else:
                            tile_ar_push_pack_rs(
                                slot_table,
                                region_bytes,
                                shard_packs,
                                bank_off_packs,
                                pidx,
                                tile_h,
                                p0,
                                p1,
                                p2,
                                p3,
                                rank,
                                world_size,
                            )
    else:
        # 9 <= max_tokens <= 16: 8 warps = (2 m8 tiles) x (2 N16 halves) x (2 K-splits of 10 k32).
        wm = warp >> Int32(2)  # 0 or 1 (m8 tile)
        n_half = (warp >> Int32(1)) & Int32(1)
        wk = warp & Int32(1)
        k32_per_w = (in_features // 32) // 2  # 10
        w_beg = wk * Int32(k32_per_w)
        row_a = first_n + n_half * Int32(16) + group
        row_b = row_a + Int32(8)
        active_m = (wm == Int32(0)) or (rows > Int32(8))
        r_m = cutlass.min(wm * Int32(8) + group, rows - Int32(1))
        k_col0 = w_beg * Int32(32) + quad * Int32(8)
        wa_p = w_base + Int64(row_a) * Int64(in_features) + Int64(k_col0)
        wb_p = w_base + Int64(row_b) * Int64(in_features) + Int64(k_col0)
        x_p = x_base + Int64(r_m) * x_row_bytes + Int64(k_col0) * Int64(2)
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if active_m:
            for ks in cutlass.range_constexpr(k32_per_w):
                g_idx = w_beg + Int32(ks)
                pa0, pa1 = ld_global_nc_v2_u32(wa_p + Int64(ks * 32))
                pb0, pb1 = ld_global_nc_v2_u32(wb_p + Int64(ks * 32))
                sa_bf = _ue8m0_to_bf16x2_sm120(
                    _ld_global_nc_u8(s_base + _f8_128x4_offset(row_a, g_idx, k_blocks4))
                )
                sb_bf = _ue8m0_to_bf16x2_sm120(
                    _ld_global_nc_u8(s_base + _f8_128x4_offset(row_b, g_idx, k_blocks4))
                )
                wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa_bf)
                wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa_bf)
                wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb_bf)
                wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb_bf)
                x0, x1, x2, x3 = ld_global_v4_u32(x_p + Int64(ks * 64))
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                )

        ep_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((8 * 128,)),
        )
        r_lo = quad * Int32(2)
        wb_s = warp * Int32(128)
        ep_smem[wb_s + r_lo * Int32(16) + group] = a0
        ep_smem[wb_s + (r_lo + Int32(1)) * Int32(16) + group] = a1
        ep_smem[wb_s + r_lo * Int32(16) + group + Int32(8)] = a2
        ep_smem[wb_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = a3
        cute.arch.sync_threads()

        if tid < Int32(64):
            r_abs = tid >> Int32(2)  # 0..15
            q4 = tid & Int32(3)  # 0..3
            if r_abs < rows:
                mt_c = r_abs >> Int32(3)
                lr = r_abs & Int32(7)
                nh = q4 >> Int32(1)
                hn = q4 & Int32(1)
                be = (
                    (mt_c * Int32(4) + nh * Int32(2)) * Int32(128)
                    + lr * Int32(16)
                    + hn * Int32(8)
                )
                f0 = ep_smem[be] + ep_smem[be + Int32(128)]
                f1 = ep_smem[be + Int32(1)] + ep_smem[be + Int32(129)]
                f2 = ep_smem[be + Int32(2)] + ep_smem[be + Int32(130)]
                f3 = ep_smem[be + Int32(3)] + ep_smem[be + Int32(131)]
                f4 = ep_smem[be + Int32(4)] + ep_smem[be + Int32(132)]
                f5 = ep_smem[be + Int32(5)] + ep_smem[be + Int32(133)]
                f6 = ep_smem[be + Int32(6)] + ep_smem[be + Int32(134)]
                f7 = ep_smem[be + Int32(7)] + ep_smem[be + Int32(135)]
                p0 = pack_f32x2_to_bfloat2(f0, f1)
                p1 = pack_f32x2_to_bfloat2(f2, f3)
                p2 = pack_f32x2_to_bfloat2(f4, f5)
                p3 = pack_f32x2_to_bfloat2(f6, f7)
                col8 = first_n + q4 * Int32(8)
                if store_local:
                    elem_off = Int64(r_abs) * Int64(out_features) + Int64(col8)
                    st_global_v4_u32(out_base + elem_off * Int64(2), p0, p1, p2, p3)
                if const_expr(world_size > 1):
                    if r_abs < live_tokens:
                        pidx = Int64(r_abs) * Int64(out_features // 8) + Int64(
                            col8 >> Int32(3)
                        )
                        if const_expr(ar_transport == "oneshot"):
                            tile_ar_push_pack_oneshot(
                                slot_table,
                                region_bytes,
                                shard_packs,
                                bank_off_packs,
                                pidx,
                                p0,
                                p1,
                                p2,
                                p3,
                                rank,
                                world_size,
                            )
                        else:
                            tile_ar_push_pack_rs(
                                slot_table,
                                region_bytes,
                                shard_packs,
                                bank_off_packs,
                                pidx,
                                tile_h,
                                p0,
                                p1,
                                p2,
                                p3,
                                rank,
                                world_size,
                            )
    cute.arch.sync_threads()


@cute.jit
def _mxfp8_wo_midm_mx_n32_cta(
    x_fp8_base: Int64,
    x_sf_base: Int64,
    w_base: Int64,
    s_base: Int64,
    out_base: Int64,
    smem_base: Int32,
    n32_tile: Int32,
    tid: Int32,
    rows: Int32,
    live_tokens: Int32,
    *,
    in_features: cutlass.Constexpr[int],
    out_features: cutlass.Constexpr[int],
    max_tokens: cutlass.Constexpr[int],
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    ar_transport: cutlass.Constexpr[str],
) -> None:
    """Native SM120 MXFP8 E4M3xE4M3 2-stage K128 N32 TC-GEMM for ``wo [5632, 640]`` (5 K-steps!).

    SMEM: 24,576 B (M<=64 -> 4 CTAs/SM!), 40,960 B (M<=128 -> 2 CTAs/SM!).
    Skips ``wo_local_out`` store for ``owner != rank`` on ``rsag`` (75% less GMEM write!).
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    first_n = n32_tile * Int32(32)
    tile_h = n32_tile >> Int32(2)
    store_local = (
        Boolean(True)
        if const_expr(world_size == 1 or ar_transport == "oneshot")
        else ((tile_h % Int32(world_size)) == rank)
    )
    k_blocks4 = in_features // 128
    sf_k = in_features // 32
    m_tiles = (rows + Int32(7)) >> Int32(3)
    l2_pol = create_l2_evict_first_policy()

    m_cap = 64 if const_expr(max_tokens <= 64) else 128
    m_per_w = 1 if const_expr(max_tokens <= 64) else 2
    x_chunks32 = m_cap // 32  # 2 or 4
    k_step = 128
    n_k = in_features // k_step  # 5 for K=640!

    w_bytes = 32 * k_step  # 4096 B
    x_bytes = m_cap * k_step  # 8192 B (M<=64) or 16384 B (M<=128)
    st_stride = w_bytes + x_bytes  # 12288 B (x2=24576 B) or 20480 B (x2=40960 B)

    mt0 = warp
    mt1 = warp + Int32(8)
    has_mt0 = mt0 < m_tiles
    has_mt1 = (mt1 < m_tiles) if const_expr(m_per_w == 2) else Boolean(False)
    r_s0 = cutlass.min(mt0 * Int32(8) + group, rows - Int32(1))
    r_s1 = cutlass.min(mt1 * Int32(8) + group, rows - Int32(1))

    # 256 threads x 16B = 4096 B -> loads W[32, 128] in 1 single cp.async pass!
    rl = tid >> Int32(3)  # 0..31
    c16 = tid & Int32(7)  # 0..7
    sw = (rl << Int32(7)) + ((c16 ^ (rl & Int32(7))) << Int32(4))

    # Prefetch stage 0
    k0_b = Int64(c16 << Int32(4))
    cp_async4_shared_global_l2hint(
        smem_base + sw,
        w_base + Int64(first_n + rl) * Int64(in_features) + k0_b,
        l2_pol,
    )
    for xc in cutlass.range_constexpr(x_chunks32):
        xr = Int32(xc * 32) + rl
        if xr < rows:
            cp_async4_shared_global_l2hint(
                smem_base + Int32(w_bytes + xc * 4096) + sw,
                x_fp8_base + Int64(xr) * Int64(in_features) + k0_b,
                l2_pol,
            )
    cute.arch.cp_async_commit_group()

    a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    b00, b01, b02, b03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    b10, b11, b12, b13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

    sf_a_sub = group + ((quad & Int32(1)) << Int32(3))
    row_sfa0 = first_n + sf_a_sub
    row_sfa1 = first_n + Int32(16) + sf_a_sub
    w_r0_xor = group & Int32(7)
    w_r1_xor = (group + Int32(8)) & Int32(7)
    x_r0_xor = r_s0 & Int32(7)
    x_r1_xor = r_s1 & Int32(7)
    sub4 = quad << Int32(2)

    step = Int32(0)
    cur_st = Int32(0)
    while step < Int32(n_k):
        cur_ptr = smem_base + cur_st * Int32(st_stride)
        pf_step = step + Int32(1)
        pf_st = Int32(1) - cur_st
        if pf_step < Int32(n_k):
            pf_ptr = smem_base + pf_st * Int32(st_stride)
            kp_b = Int64(pf_step * k_step) + Int64(c16 << Int32(4))
            cp_async4_shared_global_l2hint(
                pf_ptr + sw,
                w_base + Int64(first_n + rl) * Int64(in_features) + kp_b,
                l2_pol,
            )
            for xc in cutlass.range_constexpr(x_chunks32):
                xr = Int32(xc * 32) + rl
                if xr < rows:
                    cp_async4_shared_global_l2hint(
                        pf_ptr + Int32(w_bytes + xc * 4096) + sw,
                        x_fp8_base + Int64(xr) * Int64(in_features) + kp_b,
                        l2_pol,
                    )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        if has_mt0:
            # 1 single 32-bit load per row fetches ALL 4 K32 UE8M0 scales for K128!
            g4 = step << Int32(2)
            sfa0 = ld_global_nc_u32(s_base + _f8_128x4_offset(row_sfa0, g4, k_blocks4))
            sfa1 = ld_global_nc_u32(s_base + _f8_128x4_offset(row_sfa1, g4, k_blocks4))
            sfb0 = ld_global_cg_u32(x_sf_base + Int64(r_s0) * Int64(sf_k) + Int64(g4))
            sfb1 = Uint32(0)
            if const_expr(m_per_w == 2):
                if has_mt1:
                    sfb1 = ld_global_cg_u32(
                        x_sf_base + Int64(r_s1) * Int64(sf_k) + Int64(g4)
                    )

            for kb in cutlass.range_constexpr(4):
                c_lo = Int32(kb * 2)
                c_hi = Int32(kb * 2 + 1)
                bx0_lo = _ld_shared_u32_ro(
                    cur_ptr
                    + Int32(w_bytes)
                    + (r_s0 << Int32(7))
                    + ((c_lo ^ x_r0_xor) << Int32(4))
                    + sub4
                )
                bx0_hi = _ld_shared_u32_ro(
                    cur_ptr
                    + Int32(w_bytes)
                    + (r_s0 << Int32(7))
                    + ((c_hi ^ x_r0_xor) << Int32(4))
                    + sub4
                )
                bx1_lo, bx1_hi = Uint32(0), Uint32(0)
                if const_expr(m_per_w == 2):
                    if has_mt1:
                        bx1_lo = _ld_shared_u32_ro(
                            cur_ptr
                            + Int32(w_bytes)
                            + (r_s1 << Int32(7))
                            + ((c_lo ^ x_r1_xor) << Int32(4))
                            + sub4
                        )
                        bx1_hi = _ld_shared_u32_ro(
                            cur_ptr
                            + Int32(w_bytes)
                            + (r_s1 << Int32(7))
                            + ((c_hi ^ x_r1_xor) << Int32(4))
                            + sub4
                        )

                # N0..15
                aw0 = _ld_shared_u32_ro(
                    cur_ptr
                    + (group << Int32(7))
                    + ((c_lo ^ w_r0_xor) << Int32(4))
                    + sub4
                )
                aw1 = _ld_shared_u32_ro(
                    cur_ptr
                    + ((group + Int32(8)) << Int32(7))
                    + ((c_lo ^ w_r1_xor) << Int32(4))
                    + sub4
                )
                aw2 = _ld_shared_u32_ro(
                    cur_ptr
                    + (group << Int32(7))
                    + ((c_hi ^ w_r0_xor) << Int32(4))
                    + sub4
                )
                aw3 = _ld_shared_u32_ro(
                    cur_ptr
                    + ((group + Int32(8)) << Int32(7))
                    + ((c_hi ^ w_r1_xor) << Int32(4))
                    + sub4
                )
                a00, a01, a02, a03 = mxfp8_mma_m16n8k32_f32_e4m3(
                    a00,
                    a01,
                    a02,
                    a03,
                    aw0,
                    aw1,
                    aw2,
                    aw3,
                    bx0_lo,
                    bx0_hi,
                    sfa0,
                    sfb0,
                    bid_a=kb,
                    tid_a=0,
                    bid_b=kb,
                    tid_b=0,
                )
                if const_expr(m_per_w == 2):
                    if has_mt1:
                        a10, a11, a12, a13 = mxfp8_mma_m16n8k32_f32_e4m3(
                            a10,
                            a11,
                            a12,
                            a13,
                            aw0,
                            aw1,
                            aw2,
                            aw3,
                            bx1_lo,
                            bx1_hi,
                            sfa0,
                            sfb1,
                            bid_a=kb,
                            tid_a=0,
                            bid_b=kb,
                            tid_b=0,
                        )

                # N16..31
                bw0 = _ld_shared_u32_ro(
                    cur_ptr
                    + ((group + Int32(16)) << Int32(7))
                    + ((c_lo ^ w_r0_xor) << Int32(4))
                    + sub4
                )
                bw1 = _ld_shared_u32_ro(
                    cur_ptr
                    + ((group + Int32(24)) << Int32(7))
                    + ((c_lo ^ w_r1_xor) << Int32(4))
                    + sub4
                )
                bw2 = _ld_shared_u32_ro(
                    cur_ptr
                    + ((group + Int32(16)) << Int32(7))
                    + ((c_hi ^ w_r0_xor) << Int32(4))
                    + sub4
                )
                bw3 = _ld_shared_u32_ro(
                    cur_ptr
                    + ((group + Int32(24)) << Int32(7))
                    + ((c_hi ^ w_r1_xor) << Int32(4))
                    + sub4
                )
                b00, b01, b02, b03 = mxfp8_mma_m16n8k32_f32_e4m3(
                    b00,
                    b01,
                    b02,
                    b03,
                    bw0,
                    bw1,
                    bw2,
                    bw3,
                    bx0_lo,
                    bx0_hi,
                    sfa1,
                    sfb0,
                    bid_a=kb,
                    tid_a=0,
                    bid_b=kb,
                    tid_b=0,
                )
                if const_expr(m_per_w == 2):
                    if has_mt1:
                        b10, b11, b12, b13 = mxfp8_mma_m16n8k32_f32_e4m3(
                            b10,
                            b11,
                            b12,
                            b13,
                            bw0,
                            bw1,
                            bw2,
                            bw3,
                            bx1_lo,
                            bx1_hi,
                            sfa1,
                            sfb1,
                            bid_a=kb,
                            tid_a=0,
                            bid_b=kb,
                            tid_b=0,
                        )
        cute.arch.sync_threads()
        step += Int32(1)
        cur_st = pf_st

    ep_smem = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((8 * 256,)),
    )
    r_lo = quad * Int32(2)
    for mp in cutlass.range_constexpr(m_per_w):
        if has_mt0 if const_expr(mp == 0) else has_mt1:
            mt_c = mt0 if const_expr(mp == 0) else mt1
            wb = warp * Int32(256)
            ep_smem[wb + r_lo * Int32(32) + group] = a00 if const_expr(mp == 0) else a10
            ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + group] = (
                a01 if const_expr(mp == 0) else a11
            )
            ep_smem[wb + r_lo * Int32(32) + group + Int32(8)] = (
                a02 if const_expr(mp == 0) else a12
            )
            ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + group + Int32(8)] = (
                a03 if const_expr(mp == 0) else a13
            )
            ep_smem[wb + r_lo * Int32(32) + group + Int32(16)] = (
                b00 if const_expr(mp == 0) else b10
            )
            ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + group + Int32(16)] = (
                b01 if const_expr(mp == 0) else b11
            )
            ep_smem[wb + r_lo * Int32(32) + group + Int32(24)] = (
                b02 if const_expr(mp == 0) else b12
            )
            ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + group + Int32(24)] = (
                b03 if const_expr(mp == 0) else b13
            )
            cute.arch.sync_warp()
            lr = lane >> Int32(2)
            q4 = lane & Int32(3)
            r_abs = mt_c * Int32(8) + lr
            if r_abs < rows:
                eb = wb + lr * Int32(32) + q4 * Int32(8)
                p0 = pack_f32x2_to_bfloat2(ep_smem[eb], ep_smem[eb + Int32(1)])
                p1 = pack_f32x2_to_bfloat2(
                    ep_smem[eb + Int32(2)], ep_smem[eb + Int32(3)]
                )
                p2 = pack_f32x2_to_bfloat2(
                    ep_smem[eb + Int32(4)], ep_smem[eb + Int32(5)]
                )
                p3 = pack_f32x2_to_bfloat2(
                    ep_smem[eb + Int32(6)], ep_smem[eb + Int32(7)]
                )
                col8 = first_n + q4 * Int32(8)
                if store_local:
                    elem_off = Int64(r_abs) * Int64(out_features) + Int64(col8)
                    st_global_v4_u32(out_base + elem_off * Int64(2), p0, p1, p2, p3)
                if const_expr(world_size > 1):
                    if r_abs < live_tokens:
                        pidx = Int64(r_abs) * Int64(out_features // 8) + Int64(
                            col8 >> Int32(3)
                        )
                        if const_expr(ar_transport == "oneshot"):
                            tile_ar_push_pack_oneshot(
                                slot_table,
                                region_bytes,
                                shard_packs,
                                bank_off_packs,
                                pidx,
                                p0,
                                p1,
                                p2,
                                p3,
                                rank,
                                world_size,
                            )
                        else:
                            tile_ar_push_pack_rs(
                                slot_table,
                                region_bytes,
                                shard_packs,
                                bank_off_packs,
                                pidx,
                                tile_h,
                                p0,
                                p1,
                                p2,
                                p3,
                                rank,
                                world_size,
                            )
    cute.arch.sync_threads()


@cute.jit
def _mxfp8_wo_midm_n32_cta(
    x_base: Int64,
    w_base: Int64,
    s_base: Int64,
    out_base: Int64,
    smem_base: Int32,
    n32_tile: Int32,
    tid: Int32,
    rows: Int32,
    live_tokens: Int32,
    *,
    in_features: cutlass.Constexpr[int],
    out_features: cutlass.Constexpr[int],
    max_tokens: cutlass.Constexpr[int],
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    ar_transport: cutlass.Constexpr[str],
) -> None:
    """Zero-spill 2-stage K64 SMEM W8A16 BF16 N32 TC-GEMM fallback for ``wo [5632, 640]`` (M>16)."""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    first_n = n32_tile * Int32(32)
    tile_h = n32_tile >> Int32(2)
    store_local = (
        Boolean(True)
        if const_expr(world_size == 1 or ar_transport == "oneshot")
        else ((tile_h % Int32(world_size)) == rank)
    )
    k_blocks4 = in_features // 128
    x_row_bytes = Int64(in_features * 2)
    m_tiles = (rows + Int32(7)) >> Int32(3)
    l2_pol = create_l2_evict_first_policy()

    m_cap = 64 if const_expr(max_tokens <= 64) else 128
    m_per_w = 1 if const_expr(max_tokens <= 64) else 2
    x_chunks32 = m_cap // 32
    k_step = 64
    q32_per_st = 2
    n_k = in_features // k_step

    w_bytes = 32 * k_step
    x_bytes = m_cap * k_step * 2
    st_stride = w_bytes + x_bytes

    mt0 = warp
    mt1 = warp + Int32(8)
    has_mt0 = mt0 < m_tiles
    has_mt1 = (mt1 < m_tiles) if const_expr(m_per_w == 2) else Boolean(False)
    r_s0 = cutlass.min(mt0 * Int32(8) + group, rows - Int32(1))
    r_s1 = cutlass.min(mt1 * Int32(8) + group, rows - Int32(1))

    w_r = tid >> Int32(2)
    w_c16 = tid & Int32(3)
    w_sw = (w_r << Int32(6)) + ((w_c16 ^ (w_r & Int32(3))) << Int32(4))
    x_rl = tid >> Int32(3)
    x_c16 = tid & Int32(7)
    x_sw = (x_rl << Int32(7)) + ((x_c16 ^ (x_rl & Int32(7))) << Int32(4))
    r0_xor = r_s0 & Int32(7)
    r1_xor = r_s1 & Int32(7)

    if tid < Int32(128):
        cp_async4_shared_global_l2hint(
            smem_base + w_sw,
            w_base
            + Int64(first_n + w_r) * Int64(in_features)
            + Int64(w_c16 << Int32(4)),
            l2_pol,
        )
    for xc in cutlass.range_constexpr(x_chunks32):
        xr = Int32(xc * 32) + x_rl
        if xr < rows:
            cp_async4_shared_global_l2hint(
                smem_base + Int32(w_bytes + xc * 4096) + x_sw,
                x_base + Int64(xr) * x_row_bytes + Int64(x_c16 << Int32(4)),
                l2_pol,
            )
    cute.arch.cp_async_commit_group()

    a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    b00, b01, b02, b03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    b10, b11, b12, b13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    sub8 = (quad & Int32(1)) << Int32(3)
    q_hi = quad >> Int32(1)
    gm3 = group & Int32(3)
    row_a0 = first_n + group
    row_b0 = first_n + group + Int32(8)
    row_a1 = first_n + group + Int32(16)
    row_b1 = first_n + group + Int32(24)

    step = Int32(0)
    cur_st = Int32(0)
    while step < Int32(n_k):
        cur_ptr = smem_base + cur_st * Int32(st_stride)
        pf_step = step + Int32(1)
        pf_st = Int32(1) - cur_st
        if pf_step < Int32(n_k):
            pf_ptr = smem_base + pf_st * Int32(st_stride)
            kp_b = Int64(pf_step) * Int64(k_step)
            if tid < Int32(128):
                cp_async4_shared_global_l2hint(
                    pf_ptr + w_sw,
                    w_base
                    + Int64(first_n + w_r) * Int64(in_features)
                    + kp_b
                    + Int64(w_c16 << Int32(4)),
                    l2_pol,
                )
            for xc in cutlass.range_constexpr(x_chunks32):
                xr = Int32(xc * 32) + x_rl
                if xr < rows:
                    cp_async4_shared_global_l2hint(
                        pf_ptr + Int32(w_bytes + xc * 4096) + x_sw,
                        x_base
                        + Int64(xr) * x_row_bytes
                        + kp_b * Int64(2)
                        + Int64(x_c16 << Int32(4)),
                        l2_pol,
                    )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        if has_mt0:
            g_base_step = step * Int32(q32_per_st)
            for q32 in cutlass.range_constexpr(q32_per_st):
                g_idx = g_base_step + Int32(q32)
                c16_w = Int32(q32 * 2) + q_hi
                c16_x = Int32(q32 * 4) + quad
                x0, x1, x2, x3 = ld_shared_v4_u32(
                    cur_ptr
                    + Int32(w_bytes)
                    + (r_s0 << Int32(7))
                    + ((c16_x ^ r0_xor) << Int32(4))
                )
                y0, y1, y2, y3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if const_expr(m_per_w == 2):
                    if has_mt1:
                        y0, y1, y2, y3 = ld_shared_v4_u32(
                            cur_ptr
                            + Int32(w_bytes)
                            + (r_s1 << Int32(7))
                            + ((c16_x ^ r1_xor) << Int32(4))
                        )

                sa0 = _ue8m0_to_bf16x2_sm120(
                    _ld_global_nc_u8(
                        s_base + _f8_128x4_offset(row_a0, g_idx, k_blocks4)
                    )
                )
                sb0 = _ue8m0_to_bf16x2_sm120(
                    _ld_global_nc_u8(
                        s_base + _f8_128x4_offset(row_b0, g_idx, k_blocks4)
                    )
                )
                pa0, pa1 = _ld_shared_v2_u32(
                    cur_ptr + (group << Int32(6)) + ((c16_w ^ gm3) << Int32(4)) + sub8
                )
                pb0, pb1 = _ld_shared_v2_u32(
                    cur_ptr
                    + ((group + Int32(8)) << Int32(6))
                    + ((c16_w ^ gm3) << Int32(4))
                    + sub8
                )
                wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa0)
                wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa0)
                wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb0)
                wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb0)
                a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                    a00, a01, a02, a03, wa0, wb0, wa1, wb1, x0, x1
                )
                a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                    a00, a01, a02, a03, wa2, wb2, wa3, wb3, x2, x3
                )
                if const_expr(m_per_w == 2):
                    if has_mt1:
                        a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                            a10, a11, a12, a13, wa0, wb0, wa1, wb1, y0, y1
                        )
                        a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                            a10, a11, a12, a13, wa2, wb2, wa3, wb3, y2, y3
                        )

                sa1 = _ue8m0_to_bf16x2_sm120(
                    _ld_global_nc_u8(
                        s_base + _f8_128x4_offset(row_a1, g_idx, k_blocks4)
                    )
                )
                sb1 = _ue8m0_to_bf16x2_sm120(
                    _ld_global_nc_u8(
                        s_base + _f8_128x4_offset(row_b1, g_idx, k_blocks4)
                    )
                )
                pa0, pa1 = _ld_shared_v2_u32(
                    cur_ptr
                    + ((group + Int32(16)) << Int32(6))
                    + ((c16_w ^ gm3) << Int32(4))
                    + sub8
                )
                pb0, pb1 = _ld_shared_v2_u32(
                    cur_ptr
                    + ((group + Int32(24)) << Int32(6))
                    + ((c16_w ^ gm3) << Int32(4))
                    + sub8
                )
                wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa1)
                wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa1)
                wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb1)
                wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb1)
                b00, b01, b02, b03 = bf16_mma_m16n8k16_f32(
                    b00, b01, b02, b03, wa0, wb0, wa1, wb1, x0, x1
                )
                b00, b01, b02, b03 = bf16_mma_m16n8k16_f32(
                    b00, b01, b02, b03, wa2, wb2, wa3, wb3, x2, x3
                )
                if const_expr(m_per_w == 2):
                    if has_mt1:
                        b10, b11, b12, b13 = bf16_mma_m16n8k16_f32(
                            b10, b11, b12, b13, wa0, wb0, wa1, wb1, y0, y1
                        )
                        b10, b11, b12, b13 = bf16_mma_m16n8k16_f32(
                            b10, b11, b12, b13, wa2, wb2, wa3, wb3, y2, y3
                        )
        cute.arch.sync_threads()
        step += Int32(1)
        cur_st = pf_st

    ep_smem = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((8 * 256,)),
    )
    r_lo = quad * Int32(2)
    for mp in cutlass.range_constexpr(m_per_w):
        if has_mt0 if const_expr(mp == 0) else has_mt1:
            mt_c = mt0 if const_expr(mp == 0) else mt1
            wb = warp * Int32(256)
            ep_smem[wb + r_lo * Int32(32) + group] = a00 if const_expr(mp == 0) else a10
            ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + group] = (
                a01 if const_expr(mp == 0) else a11
            )
            ep_smem[wb + r_lo * Int32(32) + group + Int32(8)] = (
                a02 if const_expr(mp == 0) else a12
            )
            ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + group + Int32(8)] = (
                a03 if const_expr(mp == 0) else a13
            )
            ep_smem[wb + r_lo * Int32(32) + group + Int32(16)] = (
                b00 if const_expr(mp == 0) else b10
            )
            ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + group + Int32(16)] = (
                b01 if const_expr(mp == 0) else b11
            )
            ep_smem[wb + r_lo * Int32(32) + group + Int32(24)] = (
                b02 if const_expr(mp == 0) else b12
            )
            ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + group + Int32(24)] = (
                b03 if const_expr(mp == 0) else b13
            )
            cute.arch.sync_warp()
            lr = lane >> Int32(2)
            q4 = lane & Int32(3)
            r_abs = mt_c * Int32(8) + lr
            if r_abs < rows:
                eb = wb + lr * Int32(32) + q4 * Int32(8)
                p0 = pack_f32x2_to_bfloat2(ep_smem[eb], ep_smem[eb + Int32(1)])
                p1 = pack_f32x2_to_bfloat2(
                    ep_smem[eb + Int32(2)], ep_smem[eb + Int32(3)]
                )
                p2 = pack_f32x2_to_bfloat2(
                    ep_smem[eb + Int32(4)], ep_smem[eb + Int32(5)]
                )
                p3 = pack_f32x2_to_bfloat2(
                    ep_smem[eb + Int32(6)], ep_smem[eb + Int32(7)]
                )
                col8 = first_n + q4 * Int32(8)
                if store_local:
                    elem_off = Int64(r_abs) * Int64(out_features) + Int64(col8)
                    st_global_v4_u32(out_base + elem_off * Int64(2), p0, p1, p2, p3)
                if const_expr(world_size > 1):
                    if r_abs < live_tokens:
                        pidx = Int64(r_abs) * Int64(out_features // 8) + Int64(
                            col8 >> Int32(3)
                        )
                        if const_expr(ar_transport == "oneshot"):
                            tile_ar_push_pack_oneshot(
                                slot_table,
                                region_bytes,
                                shard_packs,
                                bank_off_packs,
                                pidx,
                                p0,
                                p1,
                                p2,
                                p3,
                                rank,
                                world_size,
                            )
                        else:
                            tile_ar_push_pack_rs(
                                slot_table,
                                region_bytes,
                                shard_packs,
                                bank_off_packs,
                                pidx,
                                tile_h,
                                p0,
                                p1,
                                p2,
                                p3,
                                rank,
                                world_size,
                            )
    cute.arch.sync_threads()


@cute.jit
def _wideres_3stream_apply_tile(
    c0: Uint32,
    c1: Uint32,
    c2: Uint32,
    c3: Uint32,
    row_stream_base: Int64,
    stream_stride_bytes: Int64,
    col8: Int32,
    local_c8: Int32,
    s_scalars: cute.Tensor,
    s_mix1_base: Int32,
    s_mix2_base: Int32,
    *,
    store_streams: cutlass.Constexpr[bool],
    has_read2: cutlass.Constexpr[bool],
) -> tuple[Float32, Float32]:
    """Apply 3-stream WideRes update + dual reads for one 8-BF16 pack; return (sq1, sq2)."""
    u0, u1 = unpack_bf16x2(c0)
    u2, u3 = unpack_bf16x2(c1)
    u4, u5 = unpack_bf16x2(c2)
    u6, u7 = unpack_bf16x2(c3)
    m1_0, m1_1, m1_2, m1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    m1_4, m1_5, m1_6, m1_7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    m2_0, m2_1, m2_2, m2_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    m2_4, m2_5, m2_6, m2_7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    for s_idx in cutlass.range_constexpr(3):
        w_s = s_scalars[s_idx]
        r_s = s_scalars[s_idx + 3]
        g1_s = s_scalars[s_idx + 6]
        g2_s = s_scalars[s_idx + 9] if const_expr(has_read2) else Float32(0.0)
        s_addr = (
            row_stream_base
            + Int64(s_idx) * stream_stride_bytes
            + Int64(col8) * Int64(2)
        )
        rs0, rs1, rs2, rs3 = ld_global_v4_u32(s_addr)
        x0, x1 = unpack_bf16x2(rs0)
        x2, x3 = unpack_bf16x2(rs1)
        x4, x5 = unpack_bf16x2(rs2)
        x6, x7 = unpack_bf16x2(rs3)
        xn0 = pack_f32x2_to_bfloat2(u0 * w_s + x0 * r_s, u1 * w_s + x1 * r_s)
        xn1 = pack_f32x2_to_bfloat2(u2 * w_s + x2 * r_s, u3 * w_s + x3 * r_s)
        xn2 = pack_f32x2_to_bfloat2(u4 * w_s + x4 * r_s, u5 * w_s + x5 * r_s)
        xn3 = pack_f32x2_to_bfloat2(u6 * w_s + x6 * r_s, u7 * w_s + x7 * r_s)
        if const_expr(store_streams):
            st_global_v4_u32(s_addr, xn0, xn1, xn2, xn3)
        xf0, xf1 = unpack_bf16x2(xn0)
        xf2, xf3 = unpack_bf16x2(xn1)
        xf4, xf5 = unpack_bf16x2(xn2)
        xf6, xf7 = unpack_bf16x2(xn3)
        m1_0, m1_1 = m1_0 + g1_s * xf0, m1_1 + g1_s * xf1
        m1_2, m1_3 = m1_2 + g1_s * xf2, m1_3 + g1_s * xf3
        m1_4, m1_5 = m1_4 + g1_s * xf4, m1_5 + g1_s * xf5
        m1_6, m1_7 = m1_6 + g1_s * xf6, m1_7 + g1_s * xf7
        if const_expr(has_read2):
            m2_0, m2_1 = m2_0 + g2_s * xf0, m2_1 + g2_s * xf1
            m2_2, m2_3 = m2_2 + g2_s * xf2, m2_3 + g2_s * xf3
            m2_4, m2_5 = m2_4 + g2_s * xf4, m2_5 + g2_s * xf5
            m2_6, m2_7 = m2_6 + g2_s * xf6, m2_7 + g2_s * xf7

    p1_0 = pack_f32x2_to_bfloat2(m1_0, m1_1)
    p1_1 = pack_f32x2_to_bfloat2(m1_2, m1_3)
    p1_2 = pack_f32x2_to_bfloat2(m1_4, m1_5)
    p1_3 = pack_f32x2_to_bfloat2(m1_6, m1_7)
    st_shared_v4_u32(s_mix1_base + (local_c8 << Int32(1)), p1_0, p1_1, p1_2, p1_3)
    bf0, bf1 = unpack_bf16x2(p1_0)
    bf2, bf3 = unpack_bf16x2(p1_1)
    bf4, bf5 = unpack_bf16x2(p1_2)
    bf6, bf7 = unpack_bf16x2(p1_3)
    sq1 = (
        bf0 * bf0
        + bf1 * bf1
        + bf2 * bf2
        + bf3 * bf3
        + bf4 * bf4
        + bf5 * bf5
        + bf6 * bf6
        + bf7 * bf7
    )
    sq2 = Float32(0.0)
    if const_expr(has_read2):
        p2_0 = pack_f32x2_to_bfloat2(m2_0, m2_1)
        p2_1 = pack_f32x2_to_bfloat2(m2_2, m2_3)
        p2_2 = pack_f32x2_to_bfloat2(m2_4, m2_5)
        p2_3 = pack_f32x2_to_bfloat2(m2_6, m2_7)
        st_shared_v4_u32(s_mix2_base + (local_c8 << Int32(1)), p2_0, p2_1, p2_2, p2_3)
        cf0, cf1 = unpack_bf16x2(p2_0)
        cf2, cf3 = unpack_bf16x2(p2_1)
        cf4, cf5 = unpack_bf16x2(p2_2)
        cf6, cf7 = unpack_bf16x2(p2_3)
        sq2 = (
            cf0 * cf0
            + cf1 * cf1
            + cf2 * cf2
            + cf3 * cf3
            + cf4 * cf4
            + cf5 * cf5
            + cf6 * cf6
            + cf7 * cf7
        )
    return sq1, sq2


@dataclass(frozen=True)
class Mistral5GdpWoArScratchLayout:
    sync_bytes: int
    work_bytes: int
    total_bytes: int
    epoch_word_off: int
    wo_tile_sync_off: int
    ep_sync_off: int
    ep_sq_off: int


def compute_mistral5_gdp_wo_ar_scratch_layout(
    *,
    max_tokens: int,
    hidden_size: int = 5632,
) -> Mistral5GdpWoArScratchLayout:
    num_hidden_tiles = hidden_size // TILE_COLS_128  # 44
    s = 0
    epoch_word_off = s
    s = align_up(s + 128, 128)
    wo_tile_sync_off = s
    s = align_up(s + num_hidden_tiles * 128, 128)
    ep_sync_off = s
    s = align_up(s + (max_tokens + 2) * 128, 128)
    sync_bytes = align_up(s, 256)

    w = 0
    ep_sq_off = w
    w = align_up(w + max_tokens * 8 * 4, 256)
    work_bytes = align_up(max(w, 256), 256)

    return Mistral5GdpWoArScratchLayout(
        sync_bytes=sync_bytes,
        work_bytes=work_bytes,
        total_bytes=sync_bytes + work_bytes,
        epoch_word_off=epoch_word_off,
        wo_tile_sync_off=wo_tile_sync_off,
        ep_sync_off=ep_sync_off,
        ep_sq_off=ep_sq_off,
    )


def init_mistral5_gdp_wo_ar_scratch(
    device: torch.device,
    layout: Mistral5GdpWoArScratchLayout,
    *,
    sync_only: bool = False,
) -> torch.Tensor:
    nbytes = layout.sync_bytes if sync_only else layout.total_bytes
    return torch.zeros((nbytes,), dtype=torch.uint8, device=device)


class Mistral5GdpWoArWideResKernel:
    """Zero-barrier 256-thr 176-CTA N32 MXFP8 wo + 2-Pass Tile-AR_5632 + WideRes_3Stream megakernel (v9)."""

    def __init__(
        self,
        *,
        hidden_size: int = 5632,
        output_dim: int = 640,
        world_size: int = 4,
        max_tokens: int = 16,
        transport: str = "oneshot",
        input_is_mxfp8: bool = False,
        epilogue_mode: int = M5_GDP_EPILOGUE_WIDE_RES_3STREAM,
        store_streams: bool = True,
        has_read2: bool = False,
        emit_next_mxfp8: bool = False,
        num_banks: int = LAMPORT_MAX_BANKS,
        use_pdl: bool = True,
    ) -> None:
        if hidden_size % TILE_COLS_128 != 0 or hidden_size % 512 != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by 512")
        if output_dim % 128 != 0:
            raise ValueError(f"output_dim={output_dim} must be divisible by 128")
        if epilogue_mode not in M5_GDP_VALID_EPILOGUE_MODES:
            raise ValueError(f"invalid epilogue_mode {epilogue_mode!r}")

        self.hidden_size = int(hidden_size)
        self.output_dim = int(output_dim)
        self.world_size = int(world_size)
        self.max_tokens = int(max_tokens)
        self.transport = "bypass" if self.world_size == 1 else str(transport)
        self.input_is_mxfp8 = bool(
            input_is_mxfp8 and self.max_tokens > GB202_SMALL_M_MAX_TOKENS
        )
        self.epilogue_mode = int(epilogue_mode)
        self.store_streams = bool(store_streams)
        self.has_read2 = bool(has_read2)
        self.emit_next_mxfp8 = bool(emit_next_mxfp8)
        self.num_banks = int(num_banks)
        self.use_pdl = bool(use_pdl)

        # Unified 256-thread (8 warps = 16 half-warps), 176 N32 PUSH CTAs across ALL M!
        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.num_warps = 8
        self.threads = 256
        self.max_rregcount = 64 if self.is_small_m else 80
        self.target_ctas_per_sm = (
            4 if self.max_tokens <= 4 else (3 if self.max_tokens <= 64 else 2)
        )

        self.n_wo_tasks = self.hidden_size // 32  # 176
        self.wo_tiles_per_ar128 = 4
        self.num_hidden_tiles128 = self.hidden_size // TILE_COLS_128  # 44
        # M <= 16: ep_parts=4 (11 tiles/CTA <= 16 half-warps -> 1 single simultaneous PCIe wave!)
        # M >= 32: ep_parts=1 (0 cross-CTA ep_sq atomic; 2-pass rsag has 11 owned tiles <= 16 half-warps!)
        self.ep_parts = 4 if self.max_tokens <= 16 else 1
        self.ep_tiles_per_part = self.num_hidden_tiles128 // self.ep_parts
        self.ep_cols_per_part = self.ep_tiles_per_part * TILE_COLS_128

        if self.is_small_m:
            wo_smem = 4096
        elif self.input_is_mxfp8:
            wo_smem = 24_576 if self.max_tokens <= 64 else 40_960
        else:
            wo_smem = 20_480 if self.max_tokens <= 64 else 36_864
        ep_smem = (
            self.ep_cols_per_part * (4 if self.has_read2 else 2) + 512
            if self.epilogue_mode == M5_GDP_EPILOGUE_WIDE_RES_3STREAM
            else 1024
        )
        self.ctrl_offset = align_up(max(4096, wo_smem, ep_smem), 256)
        self.smem_bytes = align_up(self.ctrl_offset + 128, 256)
        if self.smem_bytes > GB202_MID_M_SMEM_LIMIT:
            raise ValueError(
                f"Mistral5GdpWoArWideResKernel smem {self.smem_bytes} > {GB202_MID_M_SMEM_LIMIT}"
            )
        self.smem_words = self.smem_bytes // 4

    def scratch_layout(self) -> Mistral5GdpWoArScratchLayout:
        return compute_mistral5_gdp_wo_ar_scratch_layout(
            max_tokens=self.max_tokens,
            hidden_size=self.hidden_size,
        )

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        gated: cute.Pointer,
        gated_sf: cute.Pointer,
        wo_w: cute.Pointer,
        wo_s: cute.Pointer,
        wo_local_out: cute.Pointer,
        streams: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        read_logit1: cute.Pointer,
        norm_w1: cute.Pointer,
        read_logit2: cute.Pointer,
        norm_w2: cute.Pointer,
        out1: cute.Pointer,
        out2: cute.Pointer,
        out1_fp8: cute.Pointer,
        out1_sf_rows: cute.Pointer,
        out1_sf_mma: cute.Pointer,
        num_tokens_ptr: cute.Pointer,
        scratch: cute.Pointer,
        work_scratch: cute.Pointer,
        rows: Int32,
        rank: Int32,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        slot_mode: Int32,
        max_forget: Float32,
        norm_eps: Float32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            gated,
            gated_sf,
            wo_w,
            wo_s,
            wo_local_out,
            streams,
            write_logit,
            retention_logit,
            read_logit1,
            norm_w1,
            read_logit2,
            norm_w2,
            out1,
            out2,
            out1_fp8,
            out1_sf_rows,
            out1_sf_mma,
            num_tokens_ptr,
            scratch,
            work_scratch,
            rows,
            rank,
            shard_packs,
            region_packs,
            bank_stride_packs,
            ag_off_packs,
            slot_mode,
            max_forget,
            norm_eps,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=self.target_ctas_per_sm,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        gated: cute.Pointer,
        gated_sf: cute.Pointer,
        wo_w: cute.Pointer,
        wo_s: cute.Pointer,
        wo_local_out: cute.Pointer,
        streams: cute.Pointer,
        write_logit: cute.Pointer,
        retention_logit: cute.Pointer,
        read_logit1: cute.Pointer,
        norm_w1: cute.Pointer,
        read_logit2: cute.Pointer,
        norm_w2: cute.Pointer,
        out1: cute.Pointer,
        out2: cute.Pointer,
        out1_fp8: cute.Pointer,
        out1_sf_rows: cute.Pointer,
        out1_sf_mma: cute.Pointer,
        num_tokens_ptr: cute.Pointer,
        scratch: cute.Pointer,
        work_scratch: cute.Pointer,
        rows: Int32,
        rank: Int32,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        slot_mode: Int32,
        max_forget: Float32,
        norm_eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        grid_ctas = Int32(gdim)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class UnionStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(UnionStorage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        smem_flag = cute.make_tensor(
            cute.make_ptr(
                Int32,
                smem_base + Int32(self.ctrl_offset),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((8,)),
        )

        layout = self.scratch_layout()
        sync_base = Int64(scratch.toint())
        work_base = Int64(work_scratch.toint())
        if tid == Int32(0):
            cur_ep = ld_global_acquire_i32(sync_base + Int64(layout.epoch_word_off))
            smem_flag[0] = cur_ep + Int32(1)
            if const_expr(self.world_size > 1):
                gen = tile_ar_read_epoch_only(signal_ptrs, rank, slot_mode)
                smem_flag[1] = gen.to(Int32)
            else:
                smem_flag[1] = Int32(0)
            smem_flag[2] = cutlass.max(
                Int32(0),
                cutlass.min(ld_global_cg_i32(Int64(num_tokens_ptr.toint())), rows),
            )
        cute.arch.sync_threads()
        replay_tag = smem_flag[0]
        gen_u32 = smem_flag[1].to(Uint32)
        live_tokens = smem_flag[2]
        region_bytes = region_packs * Int64(16)

        slot_table_0 = peer_ptrs
        bank_off_0 = Int64(0)
        if const_expr(self.world_size > 1):
            slot_table_0, bank_off_0 = tile_ar_slot_and_bank_offset(
                peer_ptrs, gen_u32, bank_stride_packs, slot_mode, self.num_banks
            )

        wo_sync_base = sync_base + Int64(layout.wo_tile_sync_off)
        ep_sync_base = sync_base + Int64(layout.ep_sync_off)
        ep_sq_base = work_base + Int64(layout.ep_sq_off)
        gated_base = Int64(gated.toint())
        gated_sf_base = Int64(gated_sf.toint())
        wo_w_base = Int64(wo_w.toint())
        wo_s_base = Int64(wo_s.toint())
        wo_local_base = Int64(wo_local_out.toint())

        # CTAs 0..175: non-spinning 176 N32 MXFP8 wo + Tile-AR_5632 PUSH!
        if cta < Int32(self.n_wo_tasks):
            if const_expr(self.is_small_m):
                _mxfp8_wo_smallm_n32_cta(
                    gated_base,
                    wo_w_base,
                    wo_s_base,
                    wo_local_base,
                    smem_base,
                    cta,
                    tid,
                    rows,
                    live_tokens,
                    in_features=self.output_dim,
                    out_features=self.hidden_size,
                    max_tokens=self.max_tokens,
                    slot_table=slot_table_0,
                    region_bytes=region_bytes,
                    shard_packs=shard_packs,
                    bank_off_packs=bank_off_0,
                    rank=rank,
                    world_size=self.world_size,
                    ar_transport=self.transport,
                )
            elif const_expr(self.input_is_mxfp8):
                _mxfp8_wo_midm_mx_n32_cta(
                    gated_base,
                    gated_sf_base,
                    wo_w_base,
                    wo_s_base,
                    wo_local_base,
                    smem_base,
                    cta,
                    tid,
                    rows,
                    live_tokens,
                    in_features=self.output_dim,
                    out_features=self.hidden_size,
                    max_tokens=self.max_tokens,
                    slot_table=slot_table_0,
                    region_bytes=region_bytes,
                    shard_packs=shard_packs,
                    bank_off_packs=bank_off_0,
                    rank=rank,
                    world_size=self.world_size,
                    ar_transport=self.transport,
                )
            else:
                _mxfp8_wo_midm_n32_cta(
                    gated_base,
                    wo_w_base,
                    wo_s_base,
                    wo_local_base,
                    smem_base,
                    cta,
                    tid,
                    rows,
                    live_tokens,
                    in_features=self.output_dim,
                    out_features=self.hidden_size,
                    max_tokens=self.max_tokens,
                    slot_table=slot_table_0,
                    region_bytes=region_bytes,
                    shard_packs=shard_packs,
                    bank_off_packs=bank_off_0,
                    rank=rank,
                    world_size=self.world_size,
                    ar_transport=self.transport,
                )
            if const_expr(
                self.epilogue_mode == M5_GDP_EPILOGUE_WIDE_RES_3STREAM
                and self.emit_next_mxfp8
            ):
                padded_rows = ((rows + Int32(127)) // Int32(128)) * Int32(128)
                k_tiles_mma = self.hidden_size // 128
                sf_groups = self.hidden_size // 32
                out1_sfm_base = Int64(out1_sf_mma.toint())
                pr = rows + cta
                while pr < padded_rows:
                    g = tid
                    while g < Int32(sf_groups):
                        sf_mma_off = (
                            (pr // Int32(128)) * Int32(k_tiles_mma * 512)
                            + (g // Int32(4)) * Int32(512)
                            + (pr % Int32(32)) * Int32(16)
                            + ((pr % Int32(128)) // Int32(32)) * Int32(4)
                            + (g % Int32(4))
                        )
                        st_global_u8(out1_sfm_base + Int64(sf_mma_off), Uint8(127))
                        g += Int32(self.threads)
                    pr += Int32(self.n_wo_tasks)
            fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                t_h = cta >> Int32(2)
                tc_addr = wo_sync_base + Int64(t_h * Int32(128))
                prev_t = _atomic_add_acq_rel_gpu_i32(tc_addr, Int32(1))
                if prev_t == Int32(self.wo_tiles_per_ar128 - 1):
                    _st_relaxed_gpu_i32(tc_addr, Int32(0))
                    st_global_release_i32(tc_addr + Int64(4), replay_tag)
        else:
            # CTAs 176..grid_ctas-1: overlapped 1-Wave / 2-Pass Non-Blocking RECV + Epilogue!
            total_ep_tasks = rows * Int32(self.ep_parts)
            ep_stride = grid_ctas - Int32(self.n_wo_tasks)
            units_per_cta = 16
            unit_in_cta = tid >> Int32(4)
            lane_16 = tid & Int32(15)
            out1_base = Int64(out1.toint())
            out2_base = Int64(out2.toint())
            streams_base = Int64(streams.toint())
            norm_w1_base = Int64(norm_w1.toint())
            norm_w2_base = Int64(norm_w2.toint())
            is_two_pass_rsag = const_expr(
                self.world_size > 1 and self.transport == "rsag"
            )
            owned_per_row = (
                self.num_hidden_tiles128 + self.world_size - 1
            ) // self.world_size  # 11 @ TP4, 15 @ TP3!
            remote_per_row = owned_per_row * max(
                1, self.world_size - 1
            )  # 33 @ TP4, 30 @ TP3!

            task_ep = cta - Int32(self.n_wo_tasks)
            while task_ep < total_ep_tasks:
                row_c = task_ep // Int32(self.ep_parts)
                part_c = task_ep - row_c * Int32(self.ep_parts)
                tile_start = part_c * Int32(self.ep_tiles_per_part)
                col_part_base = tile_start * Int32(TILE_COLS_128)
                row_act = row_c < live_tokens

                if const_expr(self.epilogue_mode == M5_GDP_EPILOGUE_OUTPUT_ONLY):
                    if not row_act:
                        lt = unit_in_cta
                        while lt < Int32(self.ep_tiles_per_part):
                            tile_h = tile_start + lt
                            col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                            pidx_h = Int64(row_c) * Int64(
                                self.hidden_size // 8
                            ) + Int64(col8 >> Int32(3))
                            st_global_v4_u32(
                                out1_base + pidx_h * Int64(16),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                            lt += Int32(units_per_cta)
                    elif const_expr(is_two_pass_rsag and self.ep_parts == 1):
                        # Pass A: reduce & AG-broadcast all owned tiles (strided for owned_per_row > 16).
                        oi = unit_in_cta
                        while oi < Int32(owned_per_row):
                            tile_h = oi * Int32(self.world_size) + rank
                            if tile_h < Int32(self.num_hidden_tiles128):
                                _spin_wait_eq_i32(
                                    wo_sync_base
                                    + Int64(tile_h * Int32(128) + Int32(4)),
                                    replay_tag,
                                )
                                col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(
                                    8
                                )
                                pidx_h = Int64(row_c) * Int64(
                                    self.hidden_size // 8
                                ) + Int64(col8 >> Int32(3))
                                sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                                    wo_local_base + pidx_h * Int64(16)
                                )
                                r0, r1, r2, r3 = tile_ar_recv_tile128_halfwarp(
                                    slot_table_0,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_0,
                                    ag_off_packs,
                                    row_c,
                                    tile_h,
                                    lane_16,
                                    sw0,
                                    sw1,
                                    sw2,
                                    sw3,
                                    num_tiles=self.num_hidden_tiles128,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                )
                                st_global_v4_u32(
                                    out1_base + pidx_h * Int64(16), r0, r1, r2, r3
                                )
                            oi += Int32(units_per_cta)
                        # Pass B: remote tiles (0 local wo_local load, 0 local wo_tile_sync wait!)
                        ri = unit_in_cta
                        while ri < Int32(remote_per_row):
                            grp_r = ri // Int32(self.world_size - 1)
                            off_r = ri - grp_r * Int32(self.world_size - 1)
                            tile_h = grp_r * Int32(self.world_size) + (
                                (rank + Int32(1) + off_r) % Int32(self.world_size)
                            )
                            if tile_h < Int32(self.num_hidden_tiles128):
                                col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(
                                    8
                                )
                                pidx_h = Int64(row_c) * Int64(
                                    self.hidden_size // 8
                                ) + Int64(col8 >> Int32(3))
                                r0, r1, r2, r3 = tile_ar_recv_tile128_halfwarp(
                                    slot_table_0,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_0,
                                    ag_off_packs,
                                    row_c,
                                    tile_h,
                                    lane_16,
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    num_tiles=self.num_hidden_tiles128,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                )
                                st_global_v4_u32(
                                    out1_base + pidx_h * Int64(16), r0, r1, r2, r3
                                )
                            ri += Int32(units_per_cta)
                    else:
                        lt = unit_in_cta
                        while lt < Int32(self.ep_tiles_per_part):
                            tile_h = tile_start + lt
                            col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                            pidx_h = Int64(row_c) * Int64(
                                self.hidden_size // 8
                            ) + Int64(col8 >> Int32(3))
                            need_local = (
                                Boolean(True)
                                if const_expr(not is_two_pass_rsag)
                                else ((tile_h % Int32(self.world_size)) == rank)
                            )
                            sw0, sw1, sw2, sw3 = (
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                            if need_local:
                                _spin_wait_eq_i32(
                                    wo_sync_base
                                    + Int64(tile_h * Int32(128) + Int32(4)),
                                    replay_tag,
                                )
                                sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                                    wo_local_base + pidx_h * Int64(16)
                                )
                            r0, r1, r2, r3 = tile_ar_recv_tile128_halfwarp(
                                slot_table_0,
                                region_bytes,
                                shard_packs,
                                bank_off_0,
                                ag_off_packs,
                                row_c,
                                tile_h,
                                lane_16,
                                sw0,
                                sw1,
                                sw2,
                                sw3,
                                num_tiles=self.num_hidden_tiles128,
                                rank=rank,
                                world_size=self.world_size,
                                transport=self.transport,
                            )
                            st_global_v4_u32(
                                out1_base + pidx_h * Int64(16), r0, r1, r2, r3
                            )
                            lt += Int32(units_per_cta)
                    cute.arch.sync_threads()
                else:
                    s_mix1_base = smem_base
                    s_mix2_base = smem_base + Int32(self.ep_cols_per_part * 2)
                    s_meta_off = (
                        self.ep_cols_per_part * (4 if self.has_read2 else 2) + 128
                    )
                    s_wsq1 = cute.make_tensor(
                        cute.make_ptr(
                            Float32,
                            smem_base + Int32(s_meta_off),
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        cute.make_layout((self.num_warps,)),
                    )
                    s_wsq2 = cute.make_tensor(
                        cute.make_ptr(
                            Float32,
                            smem_base + Int32(s_meta_off + 64),
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        cute.make_layout((self.num_warps,)),
                    )
                    s_scalars = cute.make_tensor(
                        cute.make_ptr(
                            Float32,
                            smem_base + Int32(s_meta_off + 128),
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        cute.make_layout((12,)),
                    )
                    if tid == Int32(0):
                        wl_b = Int64(write_logit.toint())
                        rl_b = Int64(retention_logit.toint())
                        r1_b = Int64(read_logit1.toint())
                        r2_b = Int64(read_logit2.toint())
                        for sc_i in cutlass.range_constexpr(3):
                            off_b = Int64(sc_i * 4)
                            s_scalars[sc_i] = _div_rn_f32(
                                Float32(2.0),
                                Float32(1.0)
                                + cute.math.exp(
                                    -ld_global_nc_f32(wl_b + off_b), fastmath=False
                                ),
                            )
                            s_scalars[sc_i + 3] = Float32(
                                1.0
                            ) - max_forget * _div_rn_f32(
                                Float32(1.0),
                                Float32(1.0)
                                + cute.math.exp(
                                    ld_global_nc_f32(rl_b + off_b), fastmath=False
                                ),
                            )
                            s_scalars[sc_i + 6] = round_satfinite_bf16_f32(
                                _div_rn_f32(
                                    Float32(1.0),
                                    Float32(1.0)
                                    + cute.math.exp(
                                        -ld_global_nc_f32(r1_b + off_b), fastmath=False
                                    ),
                                )
                            )
                            if const_expr(self.has_read2):
                                s_scalars[sc_i + 9] = round_satfinite_bf16_f32(
                                    _div_rn_f32(
                                        Float32(1.0),
                                        Float32(1.0)
                                        + cute.math.exp(
                                            -ld_global_nc_f32(r2_b + off_b),
                                            fastmath=False,
                                        ),
                                    )
                                )
                            else:
                                s_scalars[sc_i + 9] = Float32(0.0)
                    cute.arch.sync_threads()

                    stream_stride_bytes = Int64(self.hidden_size * 2)
                    row_stream_base = (
                        streams_base + Int64(row_c) * Int64(3) * stream_stride_bytes
                    )
                    n_vec8 = self.ep_cols_per_part // 8
                    out1_fp8_base = Int64(out1_fp8.toint())
                    out1_sfr_base = Int64(out1_sf_rows.toint())
                    out1_sfm_base = Int64(out1_sf_mma.toint())
                    k_tiles_mma = self.hidden_size // 128

                    if not row_act:
                        vi = tid
                        while vi < Int32(n_vec8):
                            lc8 = vi * Int32(8)
                            gc8 = col_part_base + lc8
                            pidx_h = Int64(row_c) * Int64(
                                self.hidden_size // 8
                            ) + Int64(gc8 >> Int32(3))
                            st_global_v4_u32(
                                out1_base + pidx_h * Int64(16),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                            if const_expr(self.has_read2):
                                st_global_v4_u32(
                                    out2_base + pidx_h * Int64(16),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                            if const_expr(self.emit_next_mxfp8):
                                st_global_v2_u32(
                                    out1_fp8_base
                                    + Int64(row_c) * Int64(self.hidden_size)
                                    + Int64(gc8),
                                    Uint32(0),
                                    Uint32(0),
                                )
                                if (vi & Int32(3)) == Int32(0):
                                    grp = gc8 >> Int32(5)
                                    st_global_u8(
                                        out1_sfr_base
                                        + Int64(row_c) * Int64(self.hidden_size // 32)
                                        + Int64(grp),
                                        Uint8(127),
                                    )
                                    sf_mma_off = (
                                        (row_c // Int32(128)) * Int32(k_tiles_mma * 512)
                                        + (grp // Int32(4)) * Int32(512)
                                        + (row_c % Int32(32)) * Int32(16)
                                        + ((row_c % Int32(128)) // Int32(32)) * Int32(4)
                                        + (grp % Int32(4))
                                    )
                                    st_global_u8(
                                        out1_sfm_base + Int64(sf_mma_off), Uint8(127)
                                    )
                            vi += Int32(self.threads)
                        cute.arch.sync_threads()
                    else:
                        my_sq1 = Float32(0.0)
                        my_sq2 = Float32(0.0)
                        if const_expr(is_two_pass_rsag and self.ep_parts == 1):
                            # Pass A: reduce & AG-broadcast all owned tiles (strided for owned_per_row > 16).
                            oi = unit_in_cta
                            while oi < Int32(owned_per_row):
                                tile_h = oi * Int32(self.world_size) + rank
                                if tile_h < Int32(self.num_hidden_tiles128):
                                    _spin_wait_eq_i32(
                                        wo_sync_base
                                        + Int64(tile_h * Int32(128) + Int32(4)),
                                        replay_tag,
                                    )
                                    col8 = tile_h * Int32(
                                        TILE_COLS_128
                                    ) + lane_16 * Int32(8)
                                    pidx_h = Int64(row_c) * Int64(
                                        self.hidden_size // 8
                                    ) + Int64(col8 >> Int32(3))
                                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                                        wo_local_base + pidx_h * Int64(16)
                                    )
                                    c0, c1, c2, c3 = tile_ar_recv_tile128_halfwarp(
                                        slot_table_0,
                                        region_bytes,
                                        shard_packs,
                                        bank_off_0,
                                        ag_off_packs,
                                        row_c,
                                        tile_h,
                                        lane_16,
                                        sw0,
                                        sw1,
                                        sw2,
                                        sw3,
                                        num_tiles=self.num_hidden_tiles128,
                                        rank=rank,
                                        world_size=self.world_size,
                                        transport=self.transport,
                                    )
                                    s1, s2 = _wideres_3stream_apply_tile(
                                        c0,
                                        c1,
                                        c2,
                                        c3,
                                        row_stream_base,
                                        stream_stride_bytes,
                                        col8,
                                        col8,
                                        s_scalars,
                                        s_mix1_base,
                                        s_mix2_base,
                                        store_streams=self.store_streams,
                                        has_read2=self.has_read2,
                                    )
                                    my_sq1 = my_sq1 + s1
                                    my_sq2 = my_sq2 + s2
                                oi += Int32(units_per_cta)
                            # Pass B: remote tiles (poll AG directly; 0 local wo_local load!)
                            ri = unit_in_cta
                            while ri < Int32(remote_per_row):
                                grp_r = ri // Int32(self.world_size - 1)
                                off_r = ri - grp_r * Int32(self.world_size - 1)
                                tile_h = grp_r * Int32(self.world_size) + (
                                    (rank + Int32(1) + off_r) % Int32(self.world_size)
                                )
                                if tile_h < Int32(self.num_hidden_tiles128):
                                    col8 = tile_h * Int32(
                                        TILE_COLS_128
                                    ) + lane_16 * Int32(8)
                                    c0, c1, c2, c3 = tile_ar_recv_tile128_halfwarp(
                                        slot_table_0,
                                        region_bytes,
                                        shard_packs,
                                        bank_off_0,
                                        ag_off_packs,
                                        row_c,
                                        tile_h,
                                        lane_16,
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                        num_tiles=self.num_hidden_tiles128,
                                        rank=rank,
                                        world_size=self.world_size,
                                        transport=self.transport,
                                    )
                                    s1, s2 = _wideres_3stream_apply_tile(
                                        c0,
                                        c1,
                                        c2,
                                        c3,
                                        row_stream_base,
                                        stream_stride_bytes,
                                        col8,
                                        col8,
                                        s_scalars,
                                        s_mix1_base,
                                        s_mix2_base,
                                        store_streams=self.store_streams,
                                        has_read2=self.has_read2,
                                    )
                                    my_sq1 = my_sq1 + s1
                                    my_sq2 = my_sq2 + s2
                                ri += Int32(units_per_cta)
                        else:
                            # ep_parts == 4 (11 tiles <= 16 half-warps -> 1 simultaneous wave!) or oneshot/bypass
                            lt = unit_in_cta
                            while lt < Int32(self.ep_tiles_per_part):
                                tile_h = tile_start + lt
                                col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(
                                    8
                                )
                                local_c8 = col8 - col_part_base
                                pidx_h = Int64(row_c) * Int64(
                                    self.hidden_size // 8
                                ) + Int64(col8 >> Int32(3))
                                need_local = (
                                    Boolean(True)
                                    if const_expr(not is_two_pass_rsag)
                                    else ((tile_h % Int32(self.world_size)) == rank)
                                )
                                sw0, sw1, sw2, sw3 = (
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                                if need_local:
                                    _spin_wait_eq_i32(
                                        wo_sync_base
                                        + Int64(tile_h * Int32(128) + Int32(4)),
                                        replay_tag,
                                    )
                                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                                        wo_local_base + pidx_h * Int64(16)
                                    )
                                c0, c1, c2, c3 = tile_ar_recv_tile128_halfwarp(
                                    slot_table_0,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_0,
                                    ag_off_packs,
                                    row_c,
                                    tile_h,
                                    lane_16,
                                    sw0,
                                    sw1,
                                    sw2,
                                    sw3,
                                    num_tiles=self.num_hidden_tiles128,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                )
                                s1, s2 = _wideres_3stream_apply_tile(
                                    c0,
                                    c1,
                                    c2,
                                    c3,
                                    row_stream_base,
                                    stream_stride_bytes,
                                    col8,
                                    local_c8,
                                    s_scalars,
                                    s_mix1_base,
                                    s_mix2_base,
                                    store_streams=self.store_streams,
                                    has_read2=self.has_read2,
                                )
                                my_sq1 = my_sq1 + s1
                                my_sq2 = my_sq2 + s2
                                lt += Int32(units_per_cta)

                        w_sq1 = _warp_reduce_sum_f32(my_sq1)
                        w_sq2 = (
                            _warp_reduce_sum_f32(my_sq2)
                            if const_expr(self.has_read2)
                            else Float32(0.0)
                        )
                        if lane == Int32(0):
                            s_wsq1[warp] = w_sq1
                            if const_expr(self.has_read2):
                                s_wsq2[warp] = w_sq2
                        cute.arch.sync_threads()

                        if tid == Int32(0):
                            p_sq1 = Float32(0.0)
                            p_sq2 = Float32(0.0)
                            for w in cutlass.range_constexpr(self.num_warps):
                                p_sq1 = p_sq1 + s_wsq1[w]
                                if const_expr(self.has_read2):
                                    p_sq2 = p_sq2 + s_wsq2[w]
                            if const_expr(self.ep_parts == 1):
                                s_wsq1[0] = _rsqrt_exact_f32(
                                    _div_rn_f32(p_sq1, Float32(self.hidden_size))
                                    + norm_eps
                                )
                                if const_expr(self.has_read2):
                                    s_wsq2[0] = _rsqrt_exact_f32(
                                        _div_rn_f32(p_sq2, Float32(self.hidden_size))
                                        + norm_eps
                                    )
                            else:
                                st_global_f32(
                                    ep_sq_base
                                    + Int64(row_c * Int32(8) + part_c) * Int64(4),
                                    p_sq1,
                                )
                                if const_expr(self.has_read2):
                                    st_global_f32(
                                        ep_sq_base
                                        + Int64(row_c * Int32(8) + Int32(4) + part_c)
                                        * Int64(4),
                                        p_sq2,
                                    )
                                fence_acq_rel_gpu()
                                c_addr = ep_sync_base + Int64(row_c * Int32(128))
                                s_addr = c_addr + Int64(4)
                                prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
                                if prev == Int32(self.ep_parts - 1):
                                    _st_relaxed_gpu_i32(c_addr, Int32(0))
                                    st_global_release_i32(s_addr, replay_tag)
                                else:
                                    _spin_wait_eq_i32(s_addr, replay_tag)
                                t_sq1 = Float32(0.0)
                                t_sq2 = Float32(0.0)
                                for pp in cutlass.range_constexpr(self.ep_parts):
                                    t_sq1 = t_sq1 + ld_global_cg_f32(
                                        ep_sq_base
                                        + Int64(row_c * Int32(8) + Int32(pp)) * Int64(4)
                                    )
                                    if const_expr(self.has_read2):
                                        t_sq2 = t_sq2 + ld_global_cg_f32(
                                            ep_sq_base
                                            + Int64(
                                                row_c * Int32(8) + Int32(4) + Int32(pp)
                                            )
                                            * Int64(4)
                                        )
                                s_wsq1[0] = _rsqrt_exact_f32(
                                    _div_rn_f32(t_sq1, Float32(self.hidden_size))
                                    + norm_eps
                                )
                                if const_expr(self.has_read2):
                                    s_wsq2[0] = _rsqrt_exact_f32(
                                        _div_rn_f32(t_sq2, Float32(self.hidden_size))
                                        + norm_eps
                                    )
                        cute.arch.sync_threads()
                        inv1 = s_wsq1[0]
                        inv2 = s_wsq2[0] if const_expr(self.has_read2) else Float32(0.0)

                        n_vec8_wp = ((n_vec8 + 31) // 32) * 32
                        vi = tid
                        while vi < Int32(n_vec8_wp):
                            in_v = vi < Int32(n_vec8)
                            lc8 = vi * Int32(8)
                            gc8 = col_part_base + lc8
                            pidx_h = Int64(row_c) * Int64(
                                self.hidden_size // 8
                            ) + Int64(gc8 >> Int32(3))
                            y0, y1, y2, y3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            if in_v:
                                x0, x1, x2, x3 = ld_shared_v4_u32(
                                    s_mix1_base + (lc8 << Int32(1))
                                )
                                w0, w1, w2, w3 = ld_global_v4_u32(
                                    norm_w1_base + Int64(gc8) * Int64(2)
                                )
                                xf0, xf1 = unpack_bf16x2(x0)
                                xf2, xf3 = unpack_bf16x2(x1)
                                xf4, xf5 = unpack_bf16x2(x2)
                                xf6, xf7 = unpack_bf16x2(x3)
                                wf0, wf1 = unpack_bf16x2(w0)
                                wf2, wf3 = unpack_bf16x2(w1)
                                wf4, wf5 = unpack_bf16x2(w2)
                                wf6, wf7 = unpack_bf16x2(w3)
                                y0 = pack_f32x2_to_bfloat2(
                                    xf0 * inv1 * wf0, xf1 * inv1 * wf1
                                )
                                y1 = pack_f32x2_to_bfloat2(
                                    xf2 * inv1 * wf2, xf3 * inv1 * wf3
                                )
                                y2 = pack_f32x2_to_bfloat2(
                                    xf4 * inv1 * wf4, xf5 * inv1 * wf5
                                )
                                y3 = pack_f32x2_to_bfloat2(
                                    xf6 * inv1 * wf6, xf7 * inv1 * wf7
                                )
                                st_global_v4_u32(
                                    out1_base + pidx_h * Int64(16), y0, y1, y2, y3
                                )

                            if const_expr(self.emit_next_mxfp8):
                                q4 = vi & Int32(3)
                                yf0, yf1 = unpack_bf16x2(y0)
                                yf2, yf3 = unpack_bf16x2(y1)
                                yf4, yf5 = unpack_bf16x2(y2)
                                yf6, yf7 = unpack_bf16x2(y3)
                                m0 = fmax_f32(
                                    fmax_f32(fabs_f32(yf0), fabs_f32(yf1)),
                                    fmax_f32(fabs_f32(yf2), fabs_f32(yf3)),
                                )
                                m1 = fmax_f32(
                                    fmax_f32(fabs_f32(yf4), fabs_f32(yf5)),
                                    fmax_f32(fabs_f32(yf6), fabs_f32(yf7)),
                                )
                                amax = fmax_f32(m0, m1)
                                amax = fmax_f32(
                                    amax,
                                    Float32(
                                        cute.arch.shuffle_sync_bfly(amax, offset=1)
                                    ),
                                )
                                amax = fmax_f32(
                                    amax,
                                    Float32(
                                        cute.arch.shuffle_sync_bfly(amax, offset=2)
                                    ),
                                )
                                _, sc_b = pow2_ceil_ue8m0(
                                    amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                                )
                                if amax == Float32(0.0):
                                    sc_b = Uint32(127)
                                inv_s = ue8m0_to_output_scale(sc_b)
                                qp0 = cvt_f32x4_to_e4m3x4(
                                    yf0 * inv_s, yf1 * inv_s, yf2 * inv_s, yf3 * inv_s
                                )
                                qp1 = cvt_f32x4_to_e4m3x4(
                                    yf4 * inv_s, yf5 * inv_s, yf6 * inv_s, yf7 * inv_s
                                )
                                if in_v:
                                    st_global_v2_u32(
                                        out1_fp8_base
                                        + Int64(row_c) * Int64(self.hidden_size)
                                        + Int64(gc8),
                                        qp0,
                                        qp1,
                                    )
                                    if q4 == Int32(0):
                                        grp = gc8 >> Int32(5)
                                        st_global_u8(
                                            out1_sfr_base
                                            + Int64(row_c)
                                            * Int64(self.hidden_size // 32)
                                            + Int64(grp),
                                            sc_b.to(Uint8),
                                        )
                                        sf_mma_off = (
                                            (row_c // Int32(128))
                                            * Int32(k_tiles_mma * 512)
                                            + (grp // Int32(4)) * Int32(512)
                                            + (row_c % Int32(32)) * Int32(16)
                                            + ((row_c % Int32(128)) // Int32(32))
                                            * Int32(4)
                                            + (grp % Int32(4))
                                        )
                                        st_global_u8(
                                            out1_sfm_base + Int64(sf_mma_off),
                                            sc_b.to(Uint8),
                                        )

                            if const_expr(self.has_read2):
                                if in_v:
                                    x0, x1, x2, x3 = ld_shared_v4_u32(
                                        s_mix2_base + (lc8 << Int32(1))
                                    )
                                    w0, w1, w2, w3 = ld_global_v4_u32(
                                        norm_w2_base + Int64(gc8) * Int64(2)
                                    )
                                    xf0, xf1 = unpack_bf16x2(x0)
                                    xf2, xf3 = unpack_bf16x2(x1)
                                    xf4, xf5 = unpack_bf16x2(x2)
                                    xf6, xf7 = unpack_bf16x2(x3)
                                    wf0, wf1 = unpack_bf16x2(w0)
                                    wf2, wf3 = unpack_bf16x2(w1)
                                    wf4, wf5 = unpack_bf16x2(w2)
                                    wf6, wf7 = unpack_bf16x2(w3)
                                    st_global_v4_u32(
                                        out2_base + pidx_h * Int64(16),
                                        pack_f32x2_to_bfloat2(
                                            xf0 * inv2 * wf0, xf1 * inv2 * wf1
                                        ),
                                        pack_f32x2_to_bfloat2(
                                            xf2 * inv2 * wf2, xf3 * inv2 * wf3
                                        ),
                                        pack_f32x2_to_bfloat2(
                                            xf4 * inv2 * wf4, xf5 * inv2 * wf5
                                        ),
                                        pack_f32x2_to_bfloat2(
                                            xf6 * inv2 * wf6, xf7 * inv2 * wf7
                                        ),
                                    )
                            vi += Int32(self.threads)
                        cute.arch.sync_threads()

                # UNCONDITIONAL RACE GUARD: on row_c == 0, drain ALL
                # wo_tile_sync flags (regardless of row_act and including non-owned rsag tiles)
                # BEFORE fin_addr can advance Lamport epoch & replay_tag!
                if row_c == Int32(0):
                    dt = unit_in_cta
                    while dt < Int32(self.ep_tiles_per_part):
                        tile_h = tile_start + dt
                        _spin_wait_eq_i32(
                            wo_sync_base + Int64(tile_h * Int32(128) + Int32(4)),
                            replay_tag,
                        )
                        dt += Int32(units_per_cta)
                    cute.arch.sync_threads()

                if tid == Int32(0):
                    if total_ep_tasks == Int32(1):
                        if const_expr(self.world_size > 1):
                            tile_ar_advance_epoch_direct(
                                signal_ptrs, rank, gen_u32, 1, slot_mode
                            )
                        st_global_release_i32(
                            sync_base + Int64(layout.epoch_word_off), replay_tag
                        )
                    else:
                        fin_addr = ep_sync_base + Int64(self.max_tokens * 128)
                        prev_fin = _atomic_add_acq_rel_gpu_i32(fin_addr, Int32(1))
                        if prev_fin == total_ep_tasks - Int32(1):
                            _st_relaxed_gpu_i32(fin_addr, Int32(0))
                            if const_expr(self.world_size > 1):
                                tile_ar_advance_epoch_direct(
                                    signal_ptrs, rank, gen_u32, 1, slot_mode
                                )
                            st_global_release_i32(
                                sync_base + Int64(layout.epoch_word_off), replay_tag
                            )
                task_ep += ep_stride

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class _CompiledMistral5GdpWoArBundle:
    def __init__(self, compiled, kernel, layout, measured_bpsm):
        self.compiled = compiled
        self.kernel = kernel
        self.layout = layout
        self.measured_blocks_per_sm = measured_bpsm


@program_cache(scope="preparation")
def _compile_mistral5_gdp_wo_ar_cubin(
    device_index: int,
    hidden_size: int,
    output_dim: int,
    world_size: int,
    max_tokens: int,
    transport: str,
    input_is_mxfp8: bool,
    epilogue_mode: int,
    store_streams: bool,
    has_read2: bool,
    emit_next_mxfp8: bool,
    num_banks: int,
    use_pdl: bool,
) -> _CompiledMistral5GdpWoArBundle:
    kernel = Mistral5GdpWoArWideResKernel(
        hidden_size=hidden_size,
        output_dim=output_dim,
        world_size=world_size,
        max_tokens=max_tokens,
        transport=transport,
        input_is_mxfp8=input_is_mxfp8,
        epilogue_mode=epilogue_mode,
        store_streams=store_streams,
        has_read2=has_read2,
        emit_next_mxfp8=emit_next_mxfp8,
        num_banks=num_banks,
        use_pdl=use_pdl,
    )
    layout = kernel.scratch_layout()

    def _p(dtype):
        return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16)

    fake_args = (
        _p(Int64),  # peer_ptrs
        _p(Int64),  # signal_ptrs
        _p(Uint8 if kernel.input_is_mxfp8 else BFloat16),  # gated
        _p(Uint8),  # gated_sf
        _p(Uint8),  # wo_w
        _p(Uint8),  # wo_s
        _p(BFloat16),  # wo_local_out
        _p(BFloat16),  # streams
        _p(Float32),  # write_logit
        _p(Float32),  # retention_logit
        _p(Float32),  # read_logit1
        _p(BFloat16),  # norm_w1
        _p(Float32),  # read_logit2
        _p(BFloat16),  # norm_w2
        _p(BFloat16),  # out1
        _p(BFloat16),  # out2
        _p(Uint8),  # out1_fp8
        _p(Uint8),  # out1_sf_rows
        _p(Uint8),  # out1_sf_mma
        _p(Int32),  # num_tokens_ptr
        _p(Uint8),  # scratch
        _p(Uint8),  # work_scratch
        Int32(1),  # rows
        Int32(0),  # rank
        Int64(0),  # shard_packs
        Int64(0),  # region_packs
        Int64(0),  # bank_stride_packs
        Int64(0),  # ag_off_packs
        Int32(0),  # slot_mode
        Float32(0.0),  # max_forget
        Float32(1e-5),  # norm_eps
        Int32(kernel.n_wo_tasks + kernel.ep_parts),  # grid_ctas
    )
    key = (
        hidden_size,
        output_dim,
        world_size,
        max_tokens,
        kernel.transport,
        kernel.input_is_mxfp8,
        epilogue_mode,
        store_streams,
        has_read2,
        emit_next_mxfp8,
        num_banks,
        use_pdl,
        kernel.max_rregcount,
        kernel.ep_parts,
    )
    with torch.cuda.device(device_index):
        compiled = b12x_compile(
            kernel,
            *fake_args,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "decode.mistral5_gdp_wo_ar", 11, key
            ),
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={kernel.max_rregcount}",
        )
    measured = query_persistent_blocks_per_sm(
        compiled,
        threads=kernel.threads,
        dynamic_smem_bytes=0,
    )
    bundle = _CompiledMistral5GdpWoArBundle(compiled, kernel, layout, measured)
    return attach_programs(bundle, compiled)


@program_cache(scope="preparation")
def compile_mistral5_gdp_wo_ar_decode(
    device_index: int,
    *,
    hidden_size: int = 5632,
    output_dim: int = 640,
    world_size: int = 4,
    rank: int = 0,
    max_tokens: int = 16,
    transport: str = "oneshot",
    input_is_mxfp8: bool = False,
    epilogue_mode: int = M5_GDP_EPILOGUE_WIDE_RES_3STREAM,
    store_streams: bool = True,
    has_read2: bool = False,
    emit_next_mxfp8: bool = False,
    num_banks: int = LAMPORT_MAX_BANKS,
    use_pdl: bool = True,
):
    bundle = _compile_mistral5_gdp_wo_ar_cubin(
        device_index=device_index,
        hidden_size=hidden_size,
        output_dim=output_dim,
        world_size=world_size,
        max_tokens=max_tokens,
        transport=transport,
        input_is_mxfp8=input_is_mxfp8,
        epilogue_mode=epilogue_mode,
        store_streams=store_streams,
        has_read2=has_read2,
        emit_next_mxfp8=emit_next_mxfp8,
        num_banks=num_banks,
        use_pdl=use_pdl,
    )
    kernel = bundle.kernel
    layout = bundle.layout
    compiled = bundle.compiled
    dev = torch.device("cuda", device_index)
    ep_cap_ctas = 64

    def run(
        *,
        gated: torch.Tensor,
        wo_w: torch.Tensor,
        wo_s: torch.Tensor,
        wo_local_out: torch.Tensor,
        num_tokens: torch.Tensor,
        scratch: torch.Tensor,
        out1: torch.Tensor,
        gated_sf: torch.Tensor | None = None,
        streams: torch.Tensor | None = None,
        write_logit: torch.Tensor | None = None,
        retention_logit: torch.Tensor | None = None,
        read_logit1: torch.Tensor | None = None,
        norm_w1: torch.Tensor | None = None,
        read_logit2: torch.Tensor | None = None,
        norm_w2: torch.Tensor | None = None,
        out2: torch.Tensor | None = None,
        out1_fp8: torch.Tensor | None = None,
        out1_sf_rows: torch.Tensor | None = None,
        out1_sf_mma: torch.Tensor | None = None,
        work_scratch: torch.Tensor | None = None,
        peer_table_address: int = 0,
        signal_table_address: int = 0,
        shard_packs: int = 0,
        region_packs: int = 0,
        bank_stride_packs: int = 0,
        ag_off_packs: int = 0,
        slot_mode: int = 0,
        max_forget: float = 0.0,
        norm_eps: float = 1e-5,
        stream: int | None = None,
    ) -> None:
        rows = int(gated.shape[0])
        if rows < 1 or rows > kernel.max_tokens:
            raise ValueError(f"rows={rows} outside [1, {kernel.max_tokens}]")
        if kernel.input_is_mxfp8:
            if (
                not gated.is_contiguous()
                or gated.element_size() != 1
                or gated.ndim != 2
                or int(gated.shape[1]) != kernel.output_dim
            ):
                raise ValueError(
                    f"gated must be contiguous 1-byte [rows, {kernel.output_dim}] when input_is_mxfp8=True"
                )
            if gated_sf is None:
                raise ValueError("gated_sf is required when input_is_mxfp8=True")
            min_gsf = rows * (kernel.output_dim // 32)
            if (
                not gated_sf.is_contiguous()
                or gated_sf.element_size() != 1
                or int(gated_sf.numel()) < min_gsf
            ):
                raise ValueError(
                    f"gated_sf must be contiguous 1-byte with >= {min_gsf} elements"
                )
        else:
            if (
                not gated.is_contiguous()
                or gated.dtype != torch.bfloat16
                or gated.ndim != 2
                or int(gated.shape[1]) != kernel.output_dim
            ):
                raise ValueError(
                    f"gated must be contiguous bfloat16 [rows, {kernel.output_dim}], "
                    f"got {gated.dtype} {tuple(gated.shape)}"
                )
        if not wo_w.is_contiguous() or wo_w.element_size() != 1:
            raise ValueError("wo_w must be contiguous 1-byte MXFP8 weight storage")
        if not wo_s.is_contiguous() or wo_s.element_size() != 1:
            raise ValueError("wo_s must be contiguous 1-byte MXFP8 scale storage")
        if (
            not wo_local_out.is_contiguous()
            or wo_local_out.dtype != torch.bfloat16
            or wo_local_out.ndim != 2
            or int(wo_local_out.shape[0]) < rows
            or int(wo_local_out.shape[1]) != kernel.hidden_size
        ):
            raise ValueError(
                f"wo_local_out must be contiguous bfloat16 [>= {rows}, {kernel.hidden_size}]"
            )
        if (
            not num_tokens.is_contiguous()
            or num_tokens.dtype != torch.int32
            or int(num_tokens.numel()) < 1
        ):
            raise ValueError("num_tokens must be contiguous int32 with >= 1 element")
        if (
            not out1.is_contiguous()
            or out1.dtype != torch.bfloat16
            or out1.ndim != 2
            or int(out1.shape[0]) < rows
            or int(out1.shape[1]) != kernel.hidden_size
        ):
            raise ValueError(
                f"out1 must be contiguous bfloat16 [>= {rows}, {kernel.hidden_size}]"
            )
        if kernel.epilogue_mode == M5_GDP_EPILOGUE_WIDE_RES_3STREAM:
            if (
                streams is None
                or write_logit is None
                or retention_logit is None
                or read_logit1 is None
                or norm_w1 is None
            ):
                raise ValueError(
                    "M5_GDP_EPILOGUE_WIDE_RES_3STREAM requires streams, "
                    "write_logit, retention_logit, read_logit1, and norm_w1"
                )
            if (
                not streams.is_contiguous()
                or streams.dtype != torch.bfloat16
                or int(streams.numel()) < rows * 3 * kernel.hidden_size
            ):
                raise ValueError(
                    f"streams must be contiguous bfloat16 with >= {rows * 3 * kernel.hidden_size} elements"
                )
            for _lname, _lt in (
                ("write_logit", write_logit),
                ("retention_logit", retention_logit),
                ("read_logit1", read_logit1),
            ):
                if (
                    not _lt.is_contiguous()
                    or _lt.dtype != torch.float32
                    or int(_lt.numel()) < 3
                ):
                    raise ValueError(
                        f"{_lname} must be contiguous float32 with >= 3 elements"
                    )
            if (
                not norm_w1.is_contiguous()
                or norm_w1.dtype != torch.bfloat16
                or int(norm_w1.numel()) != kernel.hidden_size
            ):
                raise ValueError(
                    f"norm_w1 must be contiguous bfloat16 with {kernel.hidden_size} elements"
                )
            if kernel.has_read2:
                if read_logit2 is None or norm_w2 is None or out2 is None:
                    raise ValueError(
                        "has_read2=True requires read_logit2, norm_w2, and out2"
                    )
                if (
                    not read_logit2.is_contiguous()
                    or read_logit2.dtype != torch.float32
                    or int(read_logit2.numel()) < 3
                ):
                    raise ValueError(
                        "read_logit2 must be contiguous float32 with >= 3 elements"
                    )
                if (
                    not norm_w2.is_contiguous()
                    or norm_w2.dtype != torch.bfloat16
                    or int(norm_w2.numel()) != kernel.hidden_size
                ):
                    raise ValueError(
                        f"norm_w2 must be contiguous bfloat16 with {kernel.hidden_size} elements"
                    )
                if (
                    not out2.is_contiguous()
                    or out2.dtype != torch.bfloat16
                    or out2.ndim != 2
                    or int(out2.shape[0]) < rows
                    or int(out2.shape[1]) != kernel.hidden_size
                ):
                    raise ValueError(
                        f"out2 must be contiguous bfloat16 [>= {rows}, {kernel.hidden_size}]"
                    )
            if kernel.emit_next_mxfp8:
                if out1_fp8 is None or out1_sf_rows is None or out1_sf_mma is None:
                    raise ValueError(
                        "emit_next_mxfp8=True requires out1_fp8, out1_sf_rows, and out1_sf_mma"
                    )
                if (
                    not out1_fp8.is_contiguous()
                    or out1_fp8.element_size() != 1
                    or out1_fp8.ndim != 2
                    or int(out1_fp8.shape[0]) < rows
                    or int(out1_fp8.shape[1]) != kernel.hidden_size
                ):
                    raise ValueError(
                        f"out1_fp8 must be contiguous 1-byte [>= {rows}, {kernel.hidden_size}]"
                    )
                min_sfr = rows * (kernel.hidden_size // 32)
                if (
                    not out1_sf_rows.is_contiguous()
                    or out1_sf_rows.element_size() != 1
                    or int(out1_sf_rows.numel()) < min_sfr
                ):
                    raise ValueError(
                        f"out1_sf_rows must be contiguous 1-byte with >= {min_sfr} elements"
                    )
                min_sfm = ((rows + 127) // 128) * 128 * (kernel.hidden_size // 32)
                if (
                    not out1_sf_mma.is_contiguous()
                    or out1_sf_mma.element_size() != 1
                    or int(out1_sf_mma.numel()) < min_sfm
                ):
                    raise ValueError(
                        f"out1_sf_mma must be contiguous 1-byte with >= {min_sfm} elements"
                    )

        scratch_bytes = int(scratch.numel()) * int(scratch.element_size())
        if work_scratch is None:
            if scratch_bytes < layout.total_bytes:
                raise ValueError(
                    f"scratch ({scratch_bytes} B) < {layout.total_bytes} B"
                )
            work_addr = int(scratch.data_ptr()) + int(layout.sync_bytes)
        else:
            if scratch_bytes < layout.sync_bytes:
                raise ValueError(
                    f"sync scratch ({scratch_bytes} B) < {layout.sync_bytes} B"
                )
            work_bytes = int(work_scratch.numel()) * int(work_scratch.element_size())
            if work_bytes < layout.work_bytes:
                raise ValueError(
                    f"work scratch ({work_bytes} B) < {layout.work_bytes} B"
                )
            work_addr = int(work_scratch.data_ptr())
        if kernel.world_size > 1:
            if (
                int(peer_table_address) <= 0
                or int(signal_table_address) <= 0
                or int(shard_packs) <= 0
                or int(region_packs) <= 0
            ):
                raise ValueError(
                    "world_size > 1 requires positive peer_table_address, "
                    "signal_table_address, shard_packs, and region_packs"
                )
            two_shot = kernel.transport == "rsag"
            rs_p = ((rows * (kernel.hidden_size // 8) + 31) // 32) * 32
            bank_p = rs_p * (2 if two_shot else 1)
            if int(bank_stride_packs) < bank_p or (
                kernel.num_banks * int(bank_stride_packs) > int(shard_packs)
            ):
                raise ValueError(
                    f"Tile-AR bank geometry out of bounds: num_banks={kernel.num_banks} "
                    f"* bank_stride_packs={bank_stride_packs} > shard_packs={shard_packs} "
                    f"(required bank_p={bank_p})"
                )
            if two_shot and not (
                rs_p <= int(ag_off_packs) <= int(bank_stride_packs) - rs_p
            ):
                raise ValueError(
                    f"Tile-AR rsag ag_off_packs={ag_off_packs} out of range "
                    f"[{rs_p}, {int(bank_stride_packs) - rs_p}]"
                )
        sb_fallback = int(scratch.data_ptr())
        pt_addr = sb_fallback if peer_table_address == 0 else int(peer_table_address)
        sg_addr = (
            sb_fallback if signal_table_address == 0 else int(signal_table_address)
        )
        n_ep_ctas = min(rows * kernel.ep_parts, ep_cap_ctas)
        grid_ctas = kernel.n_wo_tasks + n_ep_ctas
        target_dev = gated.device if gated.device.type == "cuda" else dev
        eff_stream = stream
        if eff_stream is None and torch.cuda.is_initialized():
            eff_stream = torch.cuda.current_stream(target_dev)
        measured_bpsm = bundle.measured_blocks_per_sm
        if measured_bpsm is None and torch.cuda.is_initialized():
            measured_bpsm = query_persistent_blocks_per_sm(
                compiled, threads=kernel.threads, dynamic_smem_bytes=0, allow_load=True
            )
            if measured_bpsm is not None:
                bundle.measured_blocks_per_sm = measured_bpsm
                run.measured_blocks_per_sm = measured_bpsm
        if measured_bpsm == 0:
            raise RuntimeError(
                "Mistral5GdpWoArWideResKernel reported 0 active blocks/SM; refusing persistent launch"
            )
        bpsm = (
            max(1, min(kernel.target_ctas_per_sm, int(measured_bpsm)))
            if (measured_bpsm is not None and measured_bpsm > 0)
            else 1
        )
        require_min_compute_sms(
            (grid_ctas + bpsm - 1) // bpsm,
            device=target_dev,
            stream=eff_stream,
            owner="Mistral5GdpWoArWideResKernel",
        )
        stream_int = (
            eff_stream.cuda_stream if hasattr(eff_stream, "cuda_stream") else eff_stream
        )
        cu_stream = cuda_stream_from_int_or_current(stream_int, target_dev)

        def _p(t: torch.Tensor | None, dtype) -> cute.Pointer:
            return make_ptr(
                dtype,
                sb_fallback if t is None else int(t.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )

        with cuda_device_context(target_dev):
            run_compiled(
                compiled,
                (
                    make_ptr(Int64, pt_addr, cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(Int64, sg_addr, cute.AddressSpace.gmem, assumed_align=16),
                    _p(gated, Uint8 if kernel.input_is_mxfp8 else BFloat16),
                    _p(gated_sf, Uint8),
                    _p(wo_w, Uint8),
                    _p(wo_s, Uint8),
                    _p(wo_local_out, BFloat16),
                    _p(streams, BFloat16),
                    _p(write_logit, Float32),
                    _p(retention_logit, Float32),
                    _p(read_logit1, Float32),
                    _p(norm_w1, BFloat16),
                    _p(read_logit2, Float32),
                    _p(norm_w2, BFloat16),
                    _p(out1, BFloat16),
                    _p(out2, BFloat16),
                    _p(out1_fp8, Uint8),
                    _p(out1_sf_rows, Uint8),
                    _p(out1_sf_mma, Uint8),
                    _p(num_tokens, Int32),
                    _p(scratch, Uint8),
                    make_ptr(
                        Uint8, work_addr, cute.AddressSpace.gmem, assumed_align=16
                    ),
                    Int32(rows),
                    Int32(rank),
                    Int64(shard_packs),
                    Int64(region_packs),
                    Int64(bank_stride_packs),
                    Int64(ag_off_packs),
                    Int32(slot_mode),
                    Float32(max_forget),
                    Float32(norm_eps),
                    Int32(grid_ctas),
                    cu_stream,
                ),
            )

    run.kernel = kernel
    run.layout = layout
    run.measured_blocks_per_sm = bundle.measured_blocks_per_sm
    return attach_programs(run, compiled)
