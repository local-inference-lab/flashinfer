"""Zero-barrier 2-kernel PDL + 1-wave Fused-Shared Latent MoE Combine + WideRes (v3) for Mistral 5.

Implements:
  1. **``fuse_shared=False`` (ZERO grid barriers across ALL M=1..128!):**
     - **``Mistral5LatentArNormKernel`` (K1)**: ``M`` CTAs x 256 threads (16 half-warps >=
       12 latent tiles -> 1 single PCIe wave, 0 head-of-line blocking!), exact FP32
       ``routed_norm`` emitting ``normed_slice [M, 384]``, leaves ``_LAMPORT_GRAPH_EPOCH_OFFSET``
       untouched (``delta = 0``), emits ``griddepcontrol_launch_dependents()``!
     - **``Mistral5UpAddArWideResKernel`` (K2)**: ``176 + ep_ctas`` CTAs x 256 threads
       (0 grid barriers!):
         * **BEFORE ``griddepcontrol_wait()``**: reads unmodified ``gen``, binds ``gen + 1``,
           and prefetches static ``up_w [32, 384]`` into L2 while K1 waits on PCIe AR15!
         * **After ``griddepcontrol_wait()``**: 100%-warp-utilized 176-CTA N32 ``up_proj +
           shared_local`` (M=1 v8 register dot; M=2..8 2 N16 x 4 K; M=9..16 2 m8 x 2 N16 x 2 K;
           M>16 8 m8 2-stage K64) + 75% GMEM skip on ``rsag`` + 1-wave ``ep_parts=4 (M<=4)`` /
           ``ep_parts=1 (M>=8)`` + 2-pass non-blocking ``rsag`` + unconditional ``row_c == 0``
           drain guard + ``delta = 2`` Lamport epoch advance at ``fin_addr``!
  2. **``fuse_shared=True`` (M=1..2 backbone & MTP, optional ``absorb_mwr``):**
     - Unified 256-thread (16 half-warps), ``180``/``184`` CTAs (fits 1 wave on 188 SMs!):
       Stage S1 ``112`` N16 ``sh_w1`` (1 wave!) || early ``Lamport1536`` PUSH;
       Stage S2 ``176`` N32 ``sh_w2`` (1 wave!) || 1-wave ``Lamport1536`` RECV + norm;
       Stage S3 zero-barrier 176-CTA N32 ``up_proj + shared_local + AR56 || WideRes``!
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint8, Uint32, const_expr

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
    ld_global_nc_f32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    prefetch_global_l2,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u8,
    st_global_v2_u32,
    st_global_v4_f32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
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
from b12x.moe._fused_router_topk import (
    _atomic_add_acq_rel_gpu_i32,
    _ld_global_cg_v4_f32,
    _st_relaxed_gpu_i32,
    _warp_reduce_sum_f32,
)

from ._mistral5_gdp import _wideres_3stream_apply_tile
from ._mistral5_moe import (
    M5_ACTIVE_ALL,
    M5_ACTIVE_POSITIONS_I64,
    M5_ACTIVE_VALID_TOKENS_I32,
    M5_ACTIVE_VALID_TOKENS_I64,
    M5_EPILOGUE_COMBINED_ONLY,
    M5_EPILOGUE_MTP_1STREAM,
    M5_EPILOGUE_WIDE_RES_3STREAM,
    M5_VALID_EPILOGUE_MODES,
    _bf16_gemm_n32_cta,
    _bf16_v8_dot_row1,
    _clamped_relu2_accurate,
    _div_rn_f32,
    _is_row_active,
    _m5_mixer_write_ffn_read_task,
    _rsqrt_exact_f32,
    _tree_grid_barrier,
)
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
    _ld_global_nc_l2_evict_v4_u32_ro,
    _spin_wait_eq_i32,
    _sptr,
    query_persistent_blocks_per_sm,
)


_M5F_NUM_BARRIERS = 4
_M5F_BARRIER_STRIDE = 128


@cute.jit
def _bf16_up_row1_n32_cta(
    x_ptr: cute.Pointer,
    w_ptr: cute.Pointer,
    add_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    smem_base: Int32,
    n32_tile: Int32,
    tid: Int32,
    rows: Int32,
    *,
    in_features: cutlass.Constexpr[int],
    out_features: cutlass.Constexpr[int],
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    ar_transport: cutlass.Constexpr[str],
    valid_or_pos_base: Int64,
    active_mode: cutlass.Constexpr[int],
) -> None:
    """Zero-SMEM 256-thr (8-warp) M==1 BF16 N32 register GEMV + shared_local + Tile-AR PUSH!

    Each warp computes 4 rows (8 lanes/row -> 48 BF16s/lane for K=384 = 6 v4 loads -> ~1.1 us!).
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    sub_row = lane >> Int32(3)  # 0..3
    sub_lane = lane & Int32(7)  # 0..7
    first_n = n32_tile * Int32(32)
    tile_h = n32_tile >> Int32(2)
    store_local = (
        Boolean(True)
        if const_expr(world_size == 1 or ar_transport == "oneshot")
        else ((tile_h % Int32(world_size)) == rank)
    )
    x_base = Int64(x_ptr.toint())
    w_base = Int64(w_ptr.toint())
    add_base = Int64(add_ptr.toint())
    out_base = Int64(out_ptr.toint())
    w_row_b = Int64(in_features * 2)

    r_idx = warp * Int32(4) + sub_row
    dot = _bf16_v8_dot_row1(
        x_base,
        w_base + Int64(first_n + r_idx) * w_row_b,
        sub_lane,
        in_features=in_features,
        group_lanes=8,
    )
    s_out = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((32,)),
    )
    if sub_lane == Int32(0):
        s_out[r_idx] = dot
    cute.arch.sync_threads()

    if tid < Int32(4):
        col8 = first_n + tid * Int32(8)
        off8 = tid * Int32(8)
        r0, r1, r2, r3 = ld_global_v4_u32(add_base + Int64(col8) * Int64(2))
        b0, b1 = unpack_bf16x2(r0)
        b2, b3 = unpack_bf16x2(r1)
        b4, b5 = unpack_bf16x2(r2)
        b6, b7 = unpack_bf16x2(r3)
        p0 = pack_f32x2_to_bfloat2(s_out[off8] + b0, s_out[off8 + Int32(1)] + b1)
        p1 = pack_f32x2_to_bfloat2(
            s_out[off8 + Int32(2)] + b2, s_out[off8 + Int32(3)] + b3
        )
        p2 = pack_f32x2_to_bfloat2(
            s_out[off8 + Int32(4)] + b4, s_out[off8 + Int32(5)] + b5
        )
        p3 = pack_f32x2_to_bfloat2(
            s_out[off8 + Int32(6)] + b6, s_out[off8 + Int32(7)] + b7
        )
        if store_local:
            st_global_v4_u32(out_base + Int64(col8) * Int64(2), p0, p1, p2, p3)
        if const_expr(world_size > 1):
            if _is_row_active(
                Int32(0), rows, valid_or_pos_base, active_mode=active_mode
            ):
                pidx = Int64(col8 >> Int32(3))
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
def _bf16_up_smallm_n32_cta(
    x_ptr: cute.Pointer,
    w_ptr: cute.Pointer,
    add_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    smem_base: Int32,
    n32_tile: Int32,
    tid: Int32,
    rows: Int32,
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
    valid_or_pos_base: Int64,
    active_mode: cutlass.Constexpr[int],
) -> None:
    """Zero-SMEM 256-thr 100%-warp-utilized N32 BF16 TC-GEMV for SmallM ``up_proj [5632, 384]``.

    - ``max_tokens <= 8``: 8 warps = ``(2 N16 halves) x (4 K-splits of 3 K32 = 96 cols)`` -> 8/8 active!
    - ``9 <= max_tokens <= 16``: 8 warps = ``(2 m8 tiles) x (2 N16 halves) x (2 K-splits of 6 K32 = 192 cols)``!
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
    x_base = Int64(x_ptr.toint())
    w_base = Int64(w_ptr.toint())
    add_base = Int64(add_ptr.toint())
    out_base = Int64(out_ptr.toint())
    row_b = Int64(in_features * 2)

    if const_expr(max_tokens <= 8 and in_features % 128 == 0):
        n_half = warp >> Int32(2)
        wk = warp & Int32(3)
        k32_per_w = (in_features // 32) // 4  # 3 exact for K=384!
        w_beg = wk * Int32(k32_per_w)
        row_a = first_n + n_half * Int32(16) + group
        row_b_idx = row_a + Int32(8)
        r0 = cutlass.min(group, rows - Int32(1))
        k_col0_b = Int64((w_beg * Int32(32) + quad * Int32(8)) * Int32(2))
        wa_p = w_base + Int64(row_a) * row_b + k_col0_b
        wb_p = w_base + Int64(row_b_idx) * row_b + k_col0_b
        x0_p = x_base + Int64(r0) * row_b + k_col0_b
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        for ks in cutlass.range_constexpr(k32_per_w):
            kb = Int64(ks * 64)
            wa0, wa1, wa2, wa3 = ld_global_v4_u32(wa_p + kb)
            wb0, wb1, wb2, wb3 = ld_global_v4_u32(wb_p + kb)
            x0, x1, x2, x3 = ld_global_v4_u32(x0_p + kb)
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

        if tid < Int32(32):
            r_abs = tid >> Int32(2)
            q4 = tid & Int32(3)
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
                col8 = first_n + q4 * Int32(8)
                elem_off = Int64(r_abs) * Int64(out_features) + Int64(col8)
                ar0, ar1, ar2, ar3 = ld_global_v4_u32(add_base + elem_off * Int64(2))
                b0, b1 = unpack_bf16x2(ar0)
                b2, b3 = unpack_bf16x2(ar1)
                b4, b5 = unpack_bf16x2(ar2)
                b6, b7 = unpack_bf16x2(ar3)
                p0 = pack_f32x2_to_bfloat2(f0 + b0, f1 + b1)
                p1 = pack_f32x2_to_bfloat2(f2 + b2, f3 + b3)
                p2 = pack_f32x2_to_bfloat2(f4 + b4, f5 + b5)
                p3 = pack_f32x2_to_bfloat2(f6 + b6, f7 + b7)
                if store_local:
                    st_global_v4_u32(out_base + elem_off * Int64(2), p0, p1, p2, p3)
                if const_expr(world_size > 1):
                    if _is_row_active(
                        r_abs, rows, valid_or_pos_base, active_mode=active_mode
                    ):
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
        wm = warp >> Int32(2)
        n_half = (warp >> Int32(1)) & Int32(1)
        wk = warp & Int32(1)
        k32_per_w = (in_features // 32) // 2  # 6 exact for K=384!
        w_beg = wk * Int32(k32_per_w)
        row_a = first_n + n_half * Int32(16) + group
        row_b_idx = row_a + Int32(8)
        active_m = (wm == Int32(0)) or (rows > Int32(8))
        r_m = cutlass.min(wm * Int32(8) + group, rows - Int32(1))
        k_col0_b = Int64((w_beg * Int32(32) + quad * Int32(8)) * Int32(2))
        wa_p = w_base + Int64(row_a) * row_b + k_col0_b
        wb_p = w_base + Int64(row_b_idx) * row_b + k_col0_b
        x_p = x_base + Int64(r_m) * row_b + k_col0_b
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if active_m:
            for ks in cutlass.range_constexpr(k32_per_w):
                kb = Int64(ks * 64)
                wa0, wa1, wa2, wa3 = ld_global_v4_u32(wa_p + kb)
                wb0, wb1, wb2, wb3 = ld_global_v4_u32(wb_p + kb)
                x0, x1, x2, x3 = ld_global_v4_u32(x_p + kb)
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
            r_abs = tid >> Int32(2)
            q4 = tid & Int32(3)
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
                col8 = first_n + q4 * Int32(8)
                elem_off = Int64(r_abs) * Int64(out_features) + Int64(col8)
                ar0, ar1, ar2, ar3 = ld_global_v4_u32(add_base + elem_off * Int64(2))
                b0, b1 = unpack_bf16x2(ar0)
                b2, b3 = unpack_bf16x2(ar1)
                b4, b5 = unpack_bf16x2(ar2)
                b6, b7 = unpack_bf16x2(ar3)
                p0 = pack_f32x2_to_bfloat2(f0 + b0, f1 + b1)
                p1 = pack_f32x2_to_bfloat2(f2 + b2, f3 + b3)
                p2 = pack_f32x2_to_bfloat2(f4 + b4, f5 + b5)
                p3 = pack_f32x2_to_bfloat2(f6 + b6, f7 + b7)
                if store_local:
                    st_global_v4_u32(out_base + elem_off * Int64(2), p0, p1, p2, p3)
                if const_expr(world_size > 1):
                    if _is_row_active(
                        r_abs, rows, valid_or_pos_base, active_mode=active_mode
                    ):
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
def _bf16_up_midm_k64_n32_cta(
    x_ptr: cute.Pointer,
    w_ptr: cute.Pointer,
    add_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    smem_base: Int32,
    n32_tile: Int32,
    tid: Int32,
    rows: Int32,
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
    valid_or_pos_base: Int64,
    active_mode: cutlass.Constexpr[int],
) -> None:
    """Zero-spill 2-stage K64 N32 BF16 TC GEMM for MidM up_proj + shared_local + Tile-AR PUSH!

    Skips ``combined_local`` GMEM store for ``owner != rank`` tiles on ``rsag`` (75% less write traffic!).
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
    x_base = Int64(x_ptr.toint())
    w_base = Int64(w_ptr.toint())
    add_base = Int64(add_ptr.toint())
    out_base = Int64(out_ptr.toint())
    x_row_b = Int64(in_features * 2)
    w_row_b = Int64(in_features * 2)
    l2_pol = create_l2_evict_first_policy()
    m_tiles = (rows + Int32(7)) >> Int32(3)

    m_cap = 64 if const_expr(max_tokens <= 64) else 128
    m_per_w = 1 if const_expr(max_tokens <= 64) else 2
    x_chunks32 = m_cap // 32
    n_k = in_features // 64
    w_bytes = 4096
    x_bytes = m_cap * 128
    st_stride = w_bytes + x_bytes

    rl = tid >> Int32(3)
    cp_c16 = tid & Int32(7)
    sw = (rl << Int32(7)) + ((cp_c16 ^ (rl & Int32(7))) << Int32(4))
    g_sw_w = group << Int32(4)

    mt0 = warp
    mt1 = warp + Int32(8)
    has_mt0 = mt0 < m_tiles
    has_mt1 = (mt1 < m_tiles) if const_expr(m_per_w == 2) else Boolean(False)
    r_s0 = cutlass.min(mt0 * Int32(8) + group, rows - Int32(1))
    r_s1 = cutlass.min(mt1 * Int32(8) + group, rows - Int32(1))
    g_sw_x0 = (r_s0 & Int32(7)) << Int32(4)
    g_sw_x1 = (r_s1 & Int32(7)) << Int32(4)

    k0_b = Int64(cp_c16 << Int32(4))
    cp_async4_shared_global_l2hint(
        smem_base + sw, w_base + Int64(first_n + rl) * w_row_b + k0_b, l2_pol
    )
    for xc in cutlass.range_constexpr(x_chunks32):
        xr = Int32(xc * 32) + rl
        if xr < rows:
            cp_async4_shared_global_l2hint(
                smem_base + Int32(w_bytes + xc * 4096) + sw,
                x_base + Int64(xr) * x_row_b + k0_b,
                l2_pol,
            )
    cute.arch.cp_async_commit_group()

    a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    b00, b01, b02, b03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    b10, b11, b12, b13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

    step = Int32(0)
    cur_st = Int32(0)
    while step < Int32(n_k):
        cur_ptr = smem_base + cur_st * Int32(st_stride)
        pf_step = step + Int32(1)
        pf_st = Int32(1) - cur_st
        if pf_step < Int32(n_k):
            pf_ptr = smem_base + pf_st * Int32(st_stride)
            kb = Int64(pf_step * Int32(128) + (cp_c16 << Int32(4)))
            cp_async4_shared_global_l2hint(
                pf_ptr + sw, w_base + Int64(first_n + rl) * w_row_b + kb, l2_pol
            )
            for xc in cutlass.range_constexpr(x_chunks32):
                xr = Int32(xc * 32) + rl
                if xr < rows:
                    cp_async4_shared_global_l2hint(
                        pf_ptr + Int32(w_bytes + xc * 4096) + sw,
                        x_base + Int64(xr) * x_row_b + kb,
                        l2_pol,
                    )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        if has_mt0:
            for h32 in cutlass.range_constexpr(2):
                off_base = Int32(h32 * 64) + (quad << Int32(4))
                off_w = off_base ^ g_sw_w
                x0, x1, x2, x3 = ld_shared_v4_u32(
                    cur_ptr + Int32(w_bytes) + (r_s0 << Int32(7)) + (off_base ^ g_sw_x0)
                )
                y0, y1, y2, y3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if const_expr(m_per_w == 2):
                    if has_mt1:
                        y0, y1, y2, y3 = ld_shared_v4_u32(
                            cur_ptr
                            + Int32(w_bytes)
                            + (r_s1 << Int32(7))
                            + (off_base ^ g_sw_x1)
                        )
                wa0, wa1, wa2, wa3 = ld_shared_v4_u32(
                    cur_ptr + (group << Int32(7)) + off_w
                )
                wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
                    cur_ptr + ((group + Int32(8)) << Int32(7)) + off_w
                )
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
                wa0, wa1, wa2, wa3 = ld_shared_v4_u32(
                    cur_ptr + ((group + Int32(16)) << Int32(7)) + off_w
                )
                wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
                    cur_ptr + ((group + Int32(24)) << Int32(7)) + off_w
                )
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
                col8 = first_n + q4 * Int32(8)
                elem_off = Int64(r_abs) * Int64(out_features) + Int64(col8)
                ar0, ar1, ar2, ar3 = ld_global_v4_u32(add_base + elem_off * Int64(2))
                b0, b1 = unpack_bf16x2(ar0)
                b2, b3 = unpack_bf16x2(ar1)
                b4, b5 = unpack_bf16x2(ar2)
                b6, b7 = unpack_bf16x2(ar3)
                p0 = pack_f32x2_to_bfloat2(
                    ep_smem[eb] + b0, ep_smem[eb + Int32(1)] + b1
                )
                p1 = pack_f32x2_to_bfloat2(
                    ep_smem[eb + Int32(2)] + b2, ep_smem[eb + Int32(3)] + b3
                )
                p2 = pack_f32x2_to_bfloat2(
                    ep_smem[eb + Int32(4)] + b4, ep_smem[eb + Int32(5)] + b5
                )
                p3 = pack_f32x2_to_bfloat2(
                    ep_smem[eb + Int32(6)] + b6, ep_smem[eb + Int32(7)] + b7
                )
                if store_local:
                    st_global_v4_u32(out_base + elem_off * Int64(2), p0, p1, p2, p3)
                if const_expr(world_size > 1):
                    if _is_row_active(
                        r_abs, rows, valid_or_pos_base, active_mode=active_mode
                    ):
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
def _bf16_sh2_row1_n32_cta(
    x_ptr: cute.Pointer,
    w_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    smem_base: Int32,
    n32_tile: Int32,
    tid: Int32,
    *,
    in_features: cutlass.Constexpr[int],
    out_features: cutlass.Constexpr[int],
) -> None:
    """256-thr M==1 N32 BF16 GEMV for ``sh_w2 [5632, 1792]`` (176 tasks = 1 single wave!)."""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    sub_row = lane >> Int32(3)
    sub_lane = lane & Int32(7)
    first_n = n32_tile * Int32(32)
    r_idx = warp * Int32(4) + sub_row
    dot = _bf16_v8_dot_row1(
        Int64(x_ptr.toint()),
        Int64(w_ptr.toint()) + Int64(first_n + r_idx) * Int64(in_features * 2),
        sub_lane,
        in_features=in_features,
        group_lanes=8,
    )
    s_out = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((32,)),
    )
    if sub_lane == Int32(0):
        s_out[r_idx] = dot
    cute.arch.sync_threads()
    if tid < Int32(4):
        off8 = tid * Int32(8)
        st_global_v4_u32(
            Int64(out_ptr.toint()) + Int64(first_n + off8) * Int64(2),
            pack_f32x2_to_bfloat2(s_out[off8], s_out[off8 + Int32(1)]),
            pack_f32x2_to_bfloat2(s_out[off8 + Int32(2)], s_out[off8 + Int32(3)]),
            pack_f32x2_to_bfloat2(s_out[off8 + Int32(4)], s_out[off8 + Int32(5)]),
            pack_f32x2_to_bfloat2(s_out[off8 + Int32(6)], s_out[off8 + Int32(7)]),
        )
    cute.arch.sync_threads()


@cute.jit
def _bf16_sh2_smallm_n32_cta(
    x_ptr: cute.Pointer,
    w_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    smem_base: Int32,
    n32_tile: Int32,
    tid: Int32,
    rows: Int32,
    *,
    in_features: cutlass.Constexpr[int],
    out_features: cutlass.Constexpr[int],
) -> None:
    """256-thr M=2..8 N32 BF16 TC-GEMV for ``sh_w2 [5632, 1792]`` (2 N16 x 4 K-splits, 176 tasks = 1 wave!)."""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    first_n = n32_tile * Int32(32)
    n_half = warp >> Int32(2)
    wk = warp & Int32(3)
    k32_per_w = (in_features // 32) // 4  # 14 exact for K=1792!
    w_beg = wk * Int32(k32_per_w)
    row_a = first_n + n_half * Int32(16) + group
    row_b_idx = row_a + Int32(8)
    r0 = cutlass.min(group, rows - Int32(1))
    row_b = Int64(in_features * 2)
    k_col0_b = Int64((w_beg * Int32(32) + quad * Int32(8)) * Int32(2))
    wa_p = Int64(w_ptr.toint()) + Int64(row_a) * row_b + k_col0_b
    wb_p = Int64(w_ptr.toint()) + Int64(row_b_idx) * row_b + k_col0_b
    x0_p = Int64(x_ptr.toint()) + Int64(r0) * row_b + k_col0_b
    a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    for ks in cutlass.range_constexpr(k32_per_w):
        kb = Int64(ks * 64)
        wa0, wa1, wa2, wa3 = ld_global_v4_u32(wa_p + kb)
        wb0, wb1, wb2, wb3 = ld_global_v4_u32(wb_p + kb)
        x0, x1, x2, x3 = ld_global_v4_u32(x0_p + kb)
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

    if tid < Int32(32):
        r_abs = tid >> Int32(2)
        q4 = tid & Int32(3)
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
            col8 = first_n + q4 * Int32(8)
            elem_off = Int64(r_abs) * Int64(out_features) + Int64(col8)
            st_global_v4_u32(
                Int64(out_ptr.toint()) + elem_off * Int64(2),
                pack_f32x2_to_bfloat2(f0, f1),
                pack_f32x2_to_bfloat2(f2, f3),
                pack_f32x2_to_bfloat2(f4, f5),
                pack_f32x2_to_bfloat2(f6, f7),
            )
    cute.arch.sync_threads()


@cute.jit
def _m5_finish_epilogue_and_drain(
    cta_ep_idx: Int32,
    total_ep_tasks: Int32,
    ep_stride: Int32,
    rows: Int32,
    rank: Int32,
    replay_tag: Int32,
    gen_u32: Uint32,
    slot_mode: Int32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    smem_base: Int32,
    sync_base: Int64,
    p4b_sync_base: Int64,
    p4_sync_base: Int64,
    ep_sq_base: Int64,
    combined_local_base: Int64,
    streams_base: Int64,
    valid_base: Int64,
    out1_base: Int64,
    out2_base: Int64,
    norm_w1_base: Int64,
    norm_w2_base: Int64,
    write_logit: cute.Pointer,
    retention_logit: cute.Pointer,
    read_logit1: cute.Pointer,
    read_logit2: cute.Pointer,
    out1_fp8: cute.Pointer,
    out1_sf_rows: cute.Pointer,
    out1_sf_mma: cute.Pointer,
    signal_ptrs: cute.Pointer,
    slot_table_1: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_1: Int64,
    ag_off_packs: Int64,
    max_forget: Float32,
    norm_eps: Float32,
    *,
    hidden_size: cutlass.Constexpr[int],
    num_hidden_tiles128: cutlass.Constexpr[int],
    ep_parts: cutlass.Constexpr[int],
    ep_tiles_per_part: cutlass.Constexpr[int],
    ep_cols_per_part: cutlass.Constexpr[int],
    max_tokens: cutlass.Constexpr[int],
    epoch_word_off: cutlass.Constexpr[int],
    world_size: cutlass.Constexpr[int],
    mlp_transport: cutlass.Constexpr[str],
    epilogue_mode: cutlass.Constexpr[int],
    store_streams: cutlass.Constexpr[bool],
    has_read2: cutlass.Constexpr[bool],
    emit_next_mxfp8: cutlass.Constexpr[bool],
    active_mode: cutlass.Constexpr[int],
    epoch_delta: cutlass.Constexpr[int],
) -> None:
    """Shared 1-wave / 2-pass non-blocking AR56 RECV + Epilogue + unconditional row_c==0 drain."""
    units_per_cta = 16
    unit_in_cta = tid >> Int32(4)
    lane_16 = tid & Int32(15)
    is_two_pass_rsag = const_expr(world_size > 1 and mlp_transport == "rsag")
    owned_per_row = (num_hidden_tiles128 + world_size - 1) // world_size
    remote_per_row = owned_per_row * max(1, world_size - 1)

    task_4c = cta_ep_idx
    while task_4c < total_ep_tasks:
        row_c = task_4c // Int32(ep_parts)
        part_c = task_4c - row_c * Int32(ep_parts)
        tile_start = part_c * Int32(ep_tiles_per_part)
        col_part_base = tile_start * Int32(TILE_COLS_128)
        row_act = _is_row_active(row_c, rows, valid_base, active_mode=active_mode)

        if const_expr(epilogue_mode == M5_EPILOGUE_COMBINED_ONLY):
            if not row_act:
                lt = unit_in_cta
                while lt < Int32(ep_tiles_per_part):
                    tile_h = tile_start + lt
                    col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                    pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                        col8 >> Int32(3)
                    )
                    st_global_v4_u32(
                        out1_base + pidx_h * Int64(16),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    lt += Int32(units_per_cta)
            elif const_expr(is_two_pass_rsag and ep_parts == 1):
                oi = unit_in_cta
                while oi < Int32(owned_per_row):
                    tile_h = oi * Int32(world_size) + rank
                    if tile_h < Int32(num_hidden_tiles128):
                        _spin_wait_eq_i32(
                            p4b_sync_base + Int64(tile_h * Int32(128) + Int32(4)),
                            replay_tag,
                        )
                        col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                        pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                            col8 >> Int32(3)
                        )
                        sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                            combined_local_base + pidx_h * Int64(16)
                        )
                        r0, r1, r2, r3 = tile_ar_recv_tile128_halfwarp(
                            slot_table_1,
                            region_bytes,
                            shard_packs,
                            bank_off_1,
                            ag_off_packs,
                            row_c,
                            tile_h,
                            lane_16,
                            sw0,
                            sw1,
                            sw2,
                            sw3,
                            num_tiles=num_hidden_tiles128,
                            rank=rank,
                            world_size=world_size,
                            transport=mlp_transport,
                        )
                        st_global_v4_u32(out1_base + pidx_h * Int64(16), r0, r1, r2, r3)
                    oi += Int32(units_per_cta)
                ri = unit_in_cta
                while ri < Int32(remote_per_row):
                    grp_r = ri // Int32(world_size - 1)
                    off_r = ri - grp_r * Int32(world_size - 1)
                    tile_h = grp_r * Int32(world_size) + (
                        (rank + Int32(1) + off_r) % Int32(world_size)
                    )
                    if tile_h < Int32(num_hidden_tiles128):
                        col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                        pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                            col8 >> Int32(3)
                        )
                        r0, r1, r2, r3 = tile_ar_recv_tile128_halfwarp(
                            slot_table_1,
                            region_bytes,
                            shard_packs,
                            bank_off_1,
                            ag_off_packs,
                            row_c,
                            tile_h,
                            lane_16,
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            num_tiles=num_hidden_tiles128,
                            rank=rank,
                            world_size=world_size,
                            transport=mlp_transport,
                        )
                        st_global_v4_u32(out1_base + pidx_h * Int64(16), r0, r1, r2, r3)
                    ri += Int32(units_per_cta)
            else:
                lt = unit_in_cta
                while lt < Int32(ep_tiles_per_part):
                    tile_h = tile_start + lt
                    col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                    pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                        col8 >> Int32(3)
                    )
                    need_local = (
                        Boolean(True)
                        if const_expr(not is_two_pass_rsag)
                        else ((tile_h % Int32(world_size)) == rank)
                    )
                    sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if need_local:
                        _spin_wait_eq_i32(
                            p4b_sync_base + Int64(tile_h * Int32(128) + Int32(4)),
                            replay_tag,
                        )
                        sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                            combined_local_base + pidx_h * Int64(16)
                        )
                    r0, r1, r2, r3 = tile_ar_recv_tile128_halfwarp(
                        slot_table_1,
                        region_bytes,
                        shard_packs,
                        bank_off_1,
                        ag_off_packs,
                        row_c,
                        tile_h,
                        lane_16,
                        sw0,
                        sw1,
                        sw2,
                        sw3,
                        num_tiles=num_hidden_tiles128,
                        rank=rank,
                        world_size=world_size,
                        transport=mlp_transport,
                    )
                    st_global_v4_u32(out1_base + pidx_h * Int64(16), r0, r1, r2, r3)
                    lt += Int32(units_per_cta)
            cute.arch.sync_threads()
        elif const_expr(epilogue_mode == M5_EPILOGUE_MTP_1STREAM):
            s_upd_base = smem_base
            s_wsq = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    smem_base + Int32(ep_cols_per_part * 2 + 128),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((8,)),
            )
            n_vec8 = ep_cols_per_part // 8
            if not row_act:
                vi = tid
                while vi < Int32(n_vec8):
                    gc8 = col_part_base + vi * Int32(8)
                    pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                        gc8 >> Int32(3)
                    )
                    st_global_v4_u32(
                        out1_base + pidx_h * Int64(16),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    vi += Int32(256)
                cute.arch.sync_threads()
            else:
                my_sq = Float32(0.0)
                if const_expr(is_two_pass_rsag and ep_parts == 1):
                    oi = unit_in_cta
                    while oi < Int32(owned_per_row):
                        tile_h = oi * Int32(world_size) + rank
                        if tile_h < Int32(num_hidden_tiles128):
                            _spin_wait_eq_i32(
                                p4b_sync_base + Int64(tile_h * Int32(128) + Int32(4)),
                                replay_tag,
                            )
                            col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                            pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                                col8 >> Int32(3)
                            )
                            sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                                combined_local_base + pidx_h * Int64(16)
                            )
                            c0, c1, c2, c3 = tile_ar_recv_tile128_halfwarp(
                                slot_table_1,
                                region_bytes,
                                shard_packs,
                                bank_off_1,
                                ag_off_packs,
                                row_c,
                                tile_h,
                                lane_16,
                                sw0,
                                sw1,
                                sw2,
                                sw3,
                                num_tiles=num_hidden_tiles128,
                                rank=rank,
                                world_size=world_size,
                                transport=mlp_transport,
                            )
                            rs0, rs1, rs2, rs3 = ld_global_v4_u32(
                                streams_base + pidx_h * Int64(16)
                            )
                            u0, u1 = unpack_bf16x2(c0)
                            u2, u3 = unpack_bf16x2(c1)
                            u4, u5 = unpack_bf16x2(c2)
                            u6, u7 = unpack_bf16x2(c3)
                            r0, r1 = unpack_bf16x2(rs0)
                            r2, r3 = unpack_bf16x2(rs1)
                            r4, r5 = unpack_bf16x2(rs2)
                            r6, r7 = unpack_bf16x2(rs3)
                            q0 = pack_f32x2_to_bfloat2(r0 + u0, r1 + u1)
                            q1 = pack_f32x2_to_bfloat2(r2 + u2, r3 + u3)
                            q2 = pack_f32x2_to_bfloat2(r4 + u4, r5 + u5)
                            q3 = pack_f32x2_to_bfloat2(r6 + u6, r7 + u7)
                            st_global_v4_u32(
                                streams_base + pidx_h * Int64(16), q0, q1, q2, q3
                            )
                            st_shared_v4_u32(
                                s_upd_base + (col8 << Int32(1)), q0, q1, q2, q3
                            )
                            x0, x1 = unpack_bf16x2(q0)
                            x2, x3 = unpack_bf16x2(q1)
                            x4, x5 = unpack_bf16x2(q2)
                            x6, x7 = unpack_bf16x2(q3)
                            my_sq = my_sq + (
                                x0 * x0
                                + x1 * x1
                                + x2 * x2
                                + x3 * x3
                                + x4 * x4
                                + x5 * x5
                                + x6 * x6
                                + x7 * x7
                            )
                        oi += Int32(units_per_cta)
                    ri = unit_in_cta
                    while ri < Int32(remote_per_row):
                        grp_r = ri // Int32(world_size - 1)
                        off_r = ri - grp_r * Int32(world_size - 1)
                        tile_h = grp_r * Int32(world_size) + (
                            (rank + Int32(1) + off_r) % Int32(world_size)
                        )
                        if tile_h < Int32(num_hidden_tiles128):
                            col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                            pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                                col8 >> Int32(3)
                            )
                            c0, c1, c2, c3 = tile_ar_recv_tile128_halfwarp(
                                slot_table_1,
                                region_bytes,
                                shard_packs,
                                bank_off_1,
                                ag_off_packs,
                                row_c,
                                tile_h,
                                lane_16,
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                num_tiles=num_hidden_tiles128,
                                rank=rank,
                                world_size=world_size,
                                transport=mlp_transport,
                            )
                            rs0, rs1, rs2, rs3 = ld_global_v4_u32(
                                streams_base + pidx_h * Int64(16)
                            )
                            u0, u1 = unpack_bf16x2(c0)
                            u2, u3 = unpack_bf16x2(c1)
                            u4, u5 = unpack_bf16x2(c2)
                            u6, u7 = unpack_bf16x2(c3)
                            r0, r1 = unpack_bf16x2(rs0)
                            r2, r3 = unpack_bf16x2(rs1)
                            r4, r5 = unpack_bf16x2(rs2)
                            r6, r7 = unpack_bf16x2(rs3)
                            q0 = pack_f32x2_to_bfloat2(r0 + u0, r1 + u1)
                            q1 = pack_f32x2_to_bfloat2(r2 + u2, r3 + u3)
                            q2 = pack_f32x2_to_bfloat2(r4 + u4, r5 + u5)
                            q3 = pack_f32x2_to_bfloat2(r6 + u6, r7 + u7)
                            st_global_v4_u32(
                                streams_base + pidx_h * Int64(16), q0, q1, q2, q3
                            )
                            st_shared_v4_u32(
                                s_upd_base + (col8 << Int32(1)), q0, q1, q2, q3
                            )
                            x0, x1 = unpack_bf16x2(q0)
                            x2, x3 = unpack_bf16x2(q1)
                            x4, x5 = unpack_bf16x2(q2)
                            x6, x7 = unpack_bf16x2(q3)
                            my_sq = my_sq + (
                                x0 * x0
                                + x1 * x1
                                + x2 * x2
                                + x3 * x3
                                + x4 * x4
                                + x5 * x5
                                + x6 * x6
                                + x7 * x7
                            )
                        ri += Int32(units_per_cta)
                else:
                    lt = unit_in_cta
                    while lt < Int32(ep_tiles_per_part):
                        tile_h = tile_start + lt
                        col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                        local_c8 = col8 - col_part_base
                        pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                            col8 >> Int32(3)
                        )
                        need_local = (
                            Boolean(True)
                            if const_expr(not is_two_pass_rsag)
                            else ((tile_h % Int32(world_size)) == rank)
                        )
                        sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if need_local:
                            _spin_wait_eq_i32(
                                p4b_sync_base + Int64(tile_h * Int32(128) + Int32(4)),
                                replay_tag,
                            )
                            sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                                combined_local_base + pidx_h * Int64(16)
                            )
                        c0, c1, c2, c3 = tile_ar_recv_tile128_halfwarp(
                            slot_table_1,
                            region_bytes,
                            shard_packs,
                            bank_off_1,
                            ag_off_packs,
                            row_c,
                            tile_h,
                            lane_16,
                            sw0,
                            sw1,
                            sw2,
                            sw3,
                            num_tiles=num_hidden_tiles128,
                            rank=rank,
                            world_size=world_size,
                            transport=mlp_transport,
                        )
                        rs0, rs1, rs2, rs3 = ld_global_v4_u32(
                            streams_base + pidx_h * Int64(16)
                        )
                        u0, u1 = unpack_bf16x2(c0)
                        u2, u3 = unpack_bf16x2(c1)
                        u4, u5 = unpack_bf16x2(c2)
                        u6, u7 = unpack_bf16x2(c3)
                        r0, r1 = unpack_bf16x2(rs0)
                        r2, r3 = unpack_bf16x2(rs1)
                        r4, r5 = unpack_bf16x2(rs2)
                        r6, r7 = unpack_bf16x2(rs3)
                        q0 = pack_f32x2_to_bfloat2(r0 + u0, r1 + u1)
                        q1 = pack_f32x2_to_bfloat2(r2 + u2, r3 + u3)
                        q2 = pack_f32x2_to_bfloat2(r4 + u4, r5 + u5)
                        q3 = pack_f32x2_to_bfloat2(r6 + u6, r7 + u7)
                        st_global_v4_u32(
                            streams_base + pidx_h * Int64(16), q0, q1, q2, q3
                        )
                        st_shared_v4_u32(
                            s_upd_base + (local_c8 << Int32(1)), q0, q1, q2, q3
                        )
                        x0, x1 = unpack_bf16x2(q0)
                        x2, x3 = unpack_bf16x2(q1)
                        x4, x5 = unpack_bf16x2(q2)
                        x6, x7 = unpack_bf16x2(q3)
                        my_sq = my_sq + (
                            x0 * x0
                            + x1 * x1
                            + x2 * x2
                            + x3 * x3
                            + x4 * x4
                            + x5 * x5
                            + x6 * x6
                            + x7 * x7
                        )
                        lt += Int32(units_per_cta)
                w_sq = _warp_reduce_sum_f32(my_sq)
                if lane == Int32(0):
                    s_wsq[warp] = w_sq
                cute.arch.sync_threads()
                if tid == Int32(0):
                    p_sq = Float32(0.0)
                    for w in cutlass.range_constexpr(8):
                        p_sq = p_sq + s_wsq[w]
                    if const_expr(ep_parts == 1):
                        s_wsq[0] = _rsqrt_exact_f32(
                            _div_rn_f32(p_sq, Float32(hidden_size)) + norm_eps
                        )
                    else:
                        st_global_f32(
                            ep_sq_base + Int64(row_c * Int32(8) + part_c) * Int64(4),
                            p_sq,
                        )
                        fence_acq_rel_gpu()
                        c_addr = p4_sync_base + Int64(row_c * Int32(128))
                        s_addr = c_addr + Int64(4)
                        prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
                        if prev == Int32(ep_parts - 1):
                            _st_relaxed_gpu_i32(c_addr, Int32(0))
                            st_global_release_i32(s_addr, replay_tag)
                        else:
                            _spin_wait_eq_i32(s_addr, replay_tag)
                        tot_sq = Float32(0.0)
                        for pp in cutlass.range_constexpr(ep_parts):
                            tot_sq = tot_sq + ld_global_cg_f32(
                                ep_sq_base
                                + Int64(row_c * Int32(8) + Int32(pp)) * Int64(4)
                            )
                        s_wsq[0] = _rsqrt_exact_f32(
                            _div_rn_f32(tot_sq, Float32(hidden_size)) + norm_eps
                        )
                cute.arch.sync_threads()
                inv = s_wsq[0]
                vi = tid
                while vi < Int32(n_vec8):
                    lc8 = vi * Int32(8)
                    gc8 = col_part_base + lc8
                    pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                        gc8 >> Int32(3)
                    )
                    x0, x1, x2, x3 = ld_shared_v4_u32(s_upd_base + (lc8 << Int32(1)))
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
                    st_global_v4_u32(
                        out1_base + pidx_h * Int64(16),
                        pack_f32x2_to_bfloat2(xf0 * inv * wf0, xf1 * inv * wf1),
                        pack_f32x2_to_bfloat2(xf2 * inv * wf2, xf3 * inv * wf3),
                        pack_f32x2_to_bfloat2(xf4 * inv * wf4, xf5 * inv * wf5),
                        pack_f32x2_to_bfloat2(xf6 * inv * wf6, xf7 * inv * wf7),
                    )
                    vi += Int32(256)
                cute.arch.sync_threads()
        else:
            s_mix1_base = smem_base
            s_mix2_base = smem_base + Int32(ep_cols_per_part * 2)
            s_meta_off = ep_cols_per_part * (4 if has_read2 else 2) + 128
            s_wsq1 = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    smem_base + Int32(s_meta_off),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((8,)),
            )
            s_wsq2 = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    smem_base + Int32(s_meta_off + 64),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((8,)),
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
                    s_scalars[sc_i + 3] = Float32(1.0) - max_forget * _div_rn_f32(
                        Float32(1.0),
                        Float32(1.0)
                        + cute.math.exp(ld_global_nc_f32(rl_b + off_b), fastmath=False),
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
                    if const_expr(has_read2):
                        s_scalars[sc_i + 9] = round_satfinite_bf16_f32(
                            _div_rn_f32(
                                Float32(1.0),
                                Float32(1.0)
                                + cute.math.exp(
                                    -ld_global_nc_f32(r2_b + off_b), fastmath=False
                                ),
                            )
                        )
                    else:
                        s_scalars[sc_i + 9] = Float32(0.0)
            cute.arch.sync_threads()

            stream_stride_bytes = Int64(hidden_size * 2)
            row_stream_base = (
                streams_base + Int64(row_c) * Int64(3) * stream_stride_bytes
            )
            n_vec8 = ep_cols_per_part // 8
            out1_fp8_base = Int64(out1_fp8.toint())
            out1_sfr_base = Int64(out1_sf_rows.toint())
            out1_sfm_base = Int64(out1_sf_mma.toint())
            k_tiles_mma = hidden_size // 128

            if not row_act:
                vi = tid
                while vi < Int32(n_vec8):
                    lc8 = vi * Int32(8)
                    gc8 = col_part_base + lc8
                    pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                        gc8 >> Int32(3)
                    )
                    st_global_v4_u32(
                        out1_base + pidx_h * Int64(16),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    if const_expr(has_read2):
                        st_global_v4_u32(
                            out2_base + pidx_h * Int64(16),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                    if const_expr(emit_next_mxfp8):
                        st_global_v2_u32(
                            out1_fp8_base
                            + Int64(row_c) * Int64(hidden_size)
                            + Int64(gc8),
                            Uint32(0),
                            Uint32(0),
                        )
                        if (vi & Int32(3)) == Int32(0):
                            grp = gc8 >> Int32(5)
                            st_global_u8(
                                out1_sfr_base
                                + Int64(row_c) * Int64(hidden_size // 32)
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
                            st_global_u8(out1_sfm_base + Int64(sf_mma_off), Uint8(127))
                    vi += Int32(256)
                cute.arch.sync_threads()
            else:
                my_sq1 = Float32(0.0)
                my_sq2 = Float32(0.0)
                if const_expr(is_two_pass_rsag and ep_parts == 1):
                    # Pass A: reduce & AG-broadcast all owned tiles (strided for owned_per_row > 16).
                    oi = unit_in_cta
                    while oi < Int32(owned_per_row):
                        tile_h = oi * Int32(world_size) + rank
                        if tile_h < Int32(num_hidden_tiles128):
                            _spin_wait_eq_i32(
                                p4b_sync_base + Int64(tile_h * Int32(128) + Int32(4)),
                                replay_tag,
                            )
                            col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                            pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                                col8 >> Int32(3)
                            )
                            sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                                combined_local_base + pidx_h * Int64(16)
                            )
                            c0, c1, c2, c3 = tile_ar_recv_tile128_halfwarp(
                                slot_table_1,
                                region_bytes,
                                shard_packs,
                                bank_off_1,
                                ag_off_packs,
                                row_c,
                                tile_h,
                                lane_16,
                                sw0,
                                sw1,
                                sw2,
                                sw3,
                                num_tiles=num_hidden_tiles128,
                                rank=rank,
                                world_size=world_size,
                                transport=mlp_transport,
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
                                store_streams=store_streams,
                                has_read2=has_read2,
                            )
                            my_sq1 = my_sq1 + s1
                            my_sq2 = my_sq2 + s2
                        oi += Int32(units_per_cta)
                    # Pass B: remote tiles (0 local combined_local load!)
                    ri = unit_in_cta
                    while ri < Int32(remote_per_row):
                        grp_r = ri // Int32(world_size - 1)
                        off_r = ri - grp_r * Int32(world_size - 1)
                        tile_h = grp_r * Int32(world_size) + (
                            (rank + Int32(1) + off_r) % Int32(world_size)
                        )
                        if tile_h < Int32(num_hidden_tiles128):
                            col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                            c0, c1, c2, c3 = tile_ar_recv_tile128_halfwarp(
                                slot_table_1,
                                region_bytes,
                                shard_packs,
                                bank_off_1,
                                ag_off_packs,
                                row_c,
                                tile_h,
                                lane_16,
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                num_tiles=num_hidden_tiles128,
                                rank=rank,
                                world_size=world_size,
                                transport=mlp_transport,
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
                                store_streams=store_streams,
                                has_read2=has_read2,
                            )
                            my_sq1 = my_sq1 + s1
                            my_sq2 = my_sq2 + s2
                        ri += Int32(units_per_cta)
                else:
                    lt = unit_in_cta
                    while lt < Int32(ep_tiles_per_part):
                        tile_h = tile_start + lt
                        col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                        local_c8 = col8 - col_part_base
                        pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                            col8 >> Int32(3)
                        )
                        need_local = (
                            Boolean(True)
                            if const_expr(not is_two_pass_rsag)
                            else ((tile_h % Int32(world_size)) == rank)
                        )
                        sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if need_local:
                            _spin_wait_eq_i32(
                                p4b_sync_base + Int64(tile_h * Int32(128) + Int32(4)),
                                replay_tag,
                            )
                            sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                                combined_local_base + pidx_h * Int64(16)
                            )
                        c0, c1, c2, c3 = tile_ar_recv_tile128_halfwarp(
                            slot_table_1,
                            region_bytes,
                            shard_packs,
                            bank_off_1,
                            ag_off_packs,
                            row_c,
                            tile_h,
                            lane_16,
                            sw0,
                            sw1,
                            sw2,
                            sw3,
                            num_tiles=num_hidden_tiles128,
                            rank=rank,
                            world_size=world_size,
                            transport=mlp_transport,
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
                            store_streams=store_streams,
                            has_read2=has_read2,
                        )
                        my_sq1 = my_sq1 + s1
                        my_sq2 = my_sq2 + s2
                        lt += Int32(units_per_cta)

                w_sq1 = _warp_reduce_sum_f32(my_sq1)
                w_sq2 = (
                    _warp_reduce_sum_f32(my_sq2)
                    if const_expr(has_read2)
                    else Float32(0.0)
                )
                if lane == Int32(0):
                    s_wsq1[warp] = w_sq1
                    if const_expr(has_read2):
                        s_wsq2[warp] = w_sq2
                cute.arch.sync_threads()

                if tid == Int32(0):
                    p_sq1 = Float32(0.0)
                    p_sq2 = Float32(0.0)
                    for w in cutlass.range_constexpr(8):
                        p_sq1 = p_sq1 + s_wsq1[w]
                        if const_expr(has_read2):
                            p_sq2 = p_sq2 + s_wsq2[w]
                    if const_expr(ep_parts == 1):
                        s_wsq1[0] = _rsqrt_exact_f32(
                            _div_rn_f32(p_sq1, Float32(hidden_size)) + norm_eps
                        )
                        if const_expr(has_read2):
                            s_wsq2[0] = _rsqrt_exact_f32(
                                _div_rn_f32(p_sq2, Float32(hidden_size)) + norm_eps
                            )
                    else:
                        st_global_f32(
                            ep_sq_base + Int64(row_c * Int32(8) + part_c) * Int64(4),
                            p_sq1,
                        )
                        if const_expr(has_read2):
                            st_global_f32(
                                ep_sq_base
                                + Int64(row_c * Int32(8) + Int32(4) + part_c)
                                * Int64(4),
                                p_sq2,
                            )
                        fence_acq_rel_gpu()
                        c_addr = p4_sync_base + Int64(row_c * Int32(128))
                        s_addr = c_addr + Int64(4)
                        prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
                        if prev == Int32(ep_parts - 1):
                            _st_relaxed_gpu_i32(c_addr, Int32(0))
                            st_global_release_i32(s_addr, replay_tag)
                        else:
                            _spin_wait_eq_i32(s_addr, replay_tag)
                        t_sq1 = Float32(0.0)
                        t_sq2 = Float32(0.0)
                        for pp in cutlass.range_constexpr(ep_parts):
                            t_sq1 = t_sq1 + ld_global_cg_f32(
                                ep_sq_base
                                + Int64(row_c * Int32(8) + Int32(pp)) * Int64(4)
                            )
                            if const_expr(has_read2):
                                t_sq2 = t_sq2 + ld_global_cg_f32(
                                    ep_sq_base
                                    + Int64(row_c * Int32(8) + Int32(4) + Int32(pp))
                                    * Int64(4)
                                )
                        s_wsq1[0] = _rsqrt_exact_f32(
                            _div_rn_f32(t_sq1, Float32(hidden_size)) + norm_eps
                        )
                        if const_expr(has_read2):
                            s_wsq2[0] = _rsqrt_exact_f32(
                                _div_rn_f32(t_sq2, Float32(hidden_size)) + norm_eps
                            )
                cute.arch.sync_threads()
                inv1 = s_wsq1[0]
                inv2 = s_wsq2[0] if const_expr(has_read2) else Float32(0.0)

                n_vec8_wp = ((n_vec8 + 31) // 32) * 32
                vi = tid
                while vi < Int32(n_vec8_wp):
                    in_v = vi < Int32(n_vec8)
                    lc8 = vi * Int32(8)
                    gc8 = col_part_base + lc8
                    pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(
                        gc8 >> Int32(3)
                    )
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
                        y0 = pack_f32x2_to_bfloat2(xf0 * inv1 * wf0, xf1 * inv1 * wf1)
                        y1 = pack_f32x2_to_bfloat2(xf2 * inv1 * wf2, xf3 * inv1 * wf3)
                        y2 = pack_f32x2_to_bfloat2(xf4 * inv1 * wf4, xf5 * inv1 * wf5)
                        y3 = pack_f32x2_to_bfloat2(xf6 * inv1 * wf6, xf7 * inv1 * wf7)
                        st_global_v4_u32(out1_base + pidx_h * Int64(16), y0, y1, y2, y3)

                    if const_expr(emit_next_mxfp8):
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
                            amax, Float32(cute.arch.shuffle_sync_bfly(amax, offset=1))
                        )
                        amax = fmax_f32(
                            amax, Float32(cute.arch.shuffle_sync_bfly(amax, offset=2))
                        )
                        _, sc_b = pow2_ceil_ue8m0(amax * Float32(1.0 / FLOAT8_E4M3_MAX))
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
                                + Int64(row_c) * Int64(hidden_size)
                                + Int64(gc8),
                                qp0,
                                qp1,
                            )
                            if q4 == Int32(0):
                                grp = gc8 >> Int32(5)
                                st_global_u8(
                                    out1_sfr_base
                                    + Int64(row_c) * Int64(hidden_size // 32)
                                    + Int64(grp),
                                    sc_b.to(Uint8),
                                )
                                sf_mma_off = (
                                    (row_c // Int32(128)) * Int32(k_tiles_mma * 512)
                                    + (grp // Int32(4)) * Int32(512)
                                    + (row_c % Int32(32)) * Int32(16)
                                    + ((row_c % Int32(128)) // Int32(32)) * Int32(4)
                                    + (grp % Int32(4))
                                )
                                st_global_u8(
                                    out1_sfm_base + Int64(sf_mma_off), sc_b.to(Uint8)
                                )

                    if const_expr(has_read2):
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
                    vi += Int32(256)
                cute.arch.sync_threads()

        # UNCONDITIONAL RACE GUARD: drain all p4b_tile_sync flags on row_c == 0
        # regardless of row_act before fin_addr advances Lamport epoch & replay_tag!
        if row_c == Int32(0):
            dt = unit_in_cta
            while dt < Int32(ep_tiles_per_part):
                tile_h = tile_start + dt
                _spin_wait_eq_i32(
                    p4b_sync_base + Int64(tile_h * Int32(128) + Int32(4)), replay_tag
                )
                dt += Int32(units_per_cta)
            cute.arch.sync_threads()

        if tid == Int32(0):
            if total_ep_tasks == Int32(1):
                if const_expr(world_size > 1):
                    tile_ar_advance_epoch_direct(
                        signal_ptrs, rank, gen_u32, epoch_delta, slot_mode
                    )
                st_global_release_i32(sync_base + Int64(epoch_word_off), replay_tag)
            else:
                fin_addr = p4_sync_base + Int64(max_tokens * 128)
                prev_fin = _atomic_add_acq_rel_gpu_i32(fin_addr, Int32(1))
                if prev_fin == total_ep_tasks - Int32(1):
                    _st_relaxed_gpu_i32(fin_addr, Int32(0))
                    if const_expr(world_size > 1):
                        tile_ar_advance_epoch_direct(
                            signal_ptrs, rank, gen_u32, epoch_delta, slot_mode
                        )
                    st_global_release_i32(sync_base + Int64(epoch_word_off), replay_tag)
        task_4c += ep_stride


@dataclass(frozen=True)
class Mistral5FinishScratchLayout:
    sync_bytes: int
    work_bytes: int
    total_bytes: int
    epoch_word_off: int
    sync_cnt_off: int
    sync_sense_off: int
    sync_tree_off: int
    sh1_flags_off: int
    p4b_tile_sync_off: int
    p4_sync_off: int
    mwr_sync_off: int
    normed_slice_off: int
    combined_local_off: int
    ep_sq_off: int
    sh_inter_off: int
    sh_local_off: int
    sh1_partials_off: int
    ffn_in_buf_off: int
    mwr_sq_off: int


def compute_mistral5_finish_scratch_layout(
    *,
    max_tokens: int,
    hidden_size: int = 5632,
    latent_dim: int = 1536,
    shared_inter: int = 1792,
    world_size: int = 4,
    fuse_shared: bool = False,
    absorb_mwr: bool = False,
) -> Mistral5FinishScratchLayout:
    is_small = max_tokens <= GB202_SMALL_M_MAX_TOKENS
    num_hidden_tiles = hidden_size // TILE_COLS_128  # 44
    up_k_local = latent_dim // world_size
    n32_sh1 = shared_inter // 32
    sk_sh1 = 4 if is_small else 2
    m_tiles = (max_tokens + 7) // 8

    s = 0
    epoch_word_off = s
    s = align_up(s + 128, 128)
    sync_cnt_off = s
    s = align_up(s + _M5F_NUM_BARRIERS * _M5F_BARRIER_STRIDE, 128)
    sync_sense_off = s
    s = align_up(s + _M5F_NUM_BARRIERS * _M5F_BARRIER_STRIDE, 128)
    sync_tree_off = s
    s = align_up(s + _M5F_NUM_BARRIERS * 16 * 128, 128)
    sh1_flags_off = s
    s = align_up(s + ((shared_inter // 16) if fuse_shared else 1) * 128, 128)
    p4b_tile_sync_off = s
    s = align_up(s + num_hidden_tiles * 128, 128)
    p4_sync_off = s
    s = align_up(s + (max_tokens + 2) * 128, 128)
    mwr_sync_off = s
    s = align_up(s + (max_tokens if absorb_mwr else 1) * 128, 128)
    sync_bytes = align_up(s, 256)

    w = 0
    normed_slice_off = w
    w = align_up(w + max_tokens * up_k_local * 2, 256)
    combined_local_off = w
    w = align_up(w + max_tokens * hidden_size * 2, 256)
    ep_sq_off = w
    w = align_up(w + max_tokens * 8 * 4, 256)
    sh_inter_off = w
    w = align_up(w + (max_tokens * shared_inter * 2 if fuse_shared else 256), 256)
    sh_local_off = w
    w = align_up(w + (max_tokens * hidden_size * 2 if fuse_shared else 256), 256)
    sh1_partials_off = w
    w = align_up(
        w
        + (
            max(
                n32_sh1 * sk_sh1 * m_tiles * 256 * 4, (shared_inter // 16) * 4 * 128 * 4
            )
            if fuse_shared
            else 256
        ),
        256,
    )
    ffn_in_buf_off = w
    w = align_up(w + (max_tokens * hidden_size * 2 if absorb_mwr else 256), 256)
    mwr_sq_off = w
    w = align_up(w + (max_tokens * 4 * 4 if absorb_mwr else 256), 256)
    work_bytes = align_up(w, 256)

    return Mistral5FinishScratchLayout(
        sync_bytes=sync_bytes,
        work_bytes=work_bytes,
        total_bytes=sync_bytes + work_bytes,
        epoch_word_off=epoch_word_off,
        sync_cnt_off=sync_cnt_off,
        sync_sense_off=sync_sense_off,
        sync_tree_off=sync_tree_off,
        sh1_flags_off=sh1_flags_off,
        p4b_tile_sync_off=p4b_tile_sync_off,
        p4_sync_off=p4_sync_off,
        mwr_sync_off=mwr_sync_off,
        normed_slice_off=normed_slice_off,
        combined_local_off=combined_local_off,
        ep_sq_off=ep_sq_off,
        sh_inter_off=sh_inter_off,
        sh_local_off=sh_local_off,
        sh1_partials_off=sh1_partials_off,
        ffn_in_buf_off=ffn_in_buf_off,
        mwr_sq_off=mwr_sq_off,
    )


def init_mistral5_finish_scratch(
    device: torch.device,
    layout: Mistral5FinishScratchLayout,
    *,
    sync_only: bool = False,
) -> torch.Tensor:
    nbytes = layout.sync_bytes if sync_only else layout.total_bytes
    return torch.zeros((nbytes,), dtype=torch.uint8, device=device)


# ---------------------------------------------------------------------------
# K1: Zero-Barrier 1-Wave Lamport1536 + Exact FP32 routed_norm (delta = 0!)
# ---------------------------------------------------------------------------


class Mistral5LatentArNormKernel:
    """Zero-barrier 256-thr 1-wave Lamport1536 + exact FP32 routed_norm (PDL K1, delta=0)."""

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        world_size: int = 4,
        latent_transport: str = "oneshot",
        active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
        num_banks: int = LAMPORT_MAX_BANKS,
        use_pdl: bool = True,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.world_size = int(world_size)
        self.up_k_local = self.latent_dim // self.world_size
        self.latent_transport = (
            "bypass" if self.world_size == 1 else str(latent_transport)
        )
        self.active_mode = int(active_mode)
        self.num_banks = int(num_banks)
        self.use_pdl = bool(use_pdl)
        if self.latent_dim <= 0 or self.latent_dim % TILE_COLS_128 != 0:
            raise ValueError(
                f"latent_dim={self.latent_dim} must be a positive multiple of {TILE_COLS_128}"
            )
        self.num_latent_tiles128 = (
            self.latent_dim // TILE_COLS_128
        )  # 12 <= 16 half-warps!
        if self.num_latent_tiles128 > 16:
            raise ValueError(
                f"Mistral5LatentArNormKernel requires latent_dim // {TILE_COLS_128} <= 16 "
                f"(got {self.num_latent_tiles128} for latent_dim={self.latent_dim})"
            )
        self.threads = 256
        self.max_rregcount = 48
        self.smem_bytes = align_up(self.latent_dim * 2 + 256, 256)
        self.smem_words = self.smem_bytes // 4

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        local_latent: cute.Pointer,
        valid_or_pos: cute.Pointer,
        routed_norm_w: cute.Pointer,
        normed_slice: cute.Pointer,
        rows: Int32,
        rank: Int32,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        slot_mode: Int32,
        norm_eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            local_latent,
            valid_or_pos,
            routed_norm_w,
            normed_slice,
            rows,
            rank,
            shard_packs,
            region_packs,
            bank_stride_packs,
            ag_off_packs,
            slot_mode,
            norm_eps,
        ).launch(
            grid=(rows, 1, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=4,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        local_latent: cute.Pointer,
        valid_or_pos: cute.Pointer,
        routed_norm_w: cute.Pointer,
        normed_slice: cute.Pointer,
        rows: Int32,
        rank: Int32,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        slot_mode: Int32,
        norm_eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        row_a = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        unit_in_cta = tid >> Int32(4)  # 0..15 (>= 12 latent tiles!)
        lane_16 = tid & Int32(15)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class K1Storage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(K1Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        s_wsq = cute.make_tensor(
            cute.make_ptr(
                Float32,
                smem_base + Int32(self.latent_dim * 2 + 64),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((16,)),
        )
        s_gen = cute.make_tensor(
            cute.make_ptr(
                Int32,
                smem_base + Int32(self.latent_dim * 2 + 128),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((4,)),
        )

        valid_base = Int64(valid_or_pos.toint())
        normed_slice_base = Int64(normed_slice.toint())
        local_lat_base = Int64(local_latent.toint())
        routed_norm_base = Int64(routed_norm_w.toint())
        col_start_up = rank * Int32(self.up_k_local)

        row_act = _is_row_active(row_a, rows, valid_base, active_mode=self.active_mode)
        if not row_act:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            z_col = tid * Int32(8)
            while z_col < Int32(self.up_k_local):
                st_global_v4_u32(
                    normed_slice_base
                    + (Int64(row_a) * Int64(self.up_k_local) + Int64(z_col)) * Int64(2),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                z_col += Int32(256 * 8)
        else:
            if tid == Int32(0):
                if const_expr(self.world_size > 1):
                    s_gen[0] = tile_ar_read_epoch_only(signal_ptrs, rank, slot_mode).to(
                        Int32
                    )
                else:
                    s_gen[0] = Int32(0)
            cute.arch.sync_threads()
            gen_u32 = s_gen[0].to(Uint32)
            region_bytes = region_packs * Int64(16)
            slot_table_0, bank_off_0 = peer_ptrs, Int64(0)
            if const_expr(self.world_size > 1):
                slot_table_0, bank_off_0 = tile_ar_slot_and_bank_offset(
                    peer_ptrs, gen_u32, bank_stride_packs, slot_mode, self.num_banks
                )

            # ALL 12 tiles pushed first, then launch_dependents() BEFORE PCIe recv spin
            # so K2 prefetches 4.33 MB static up_w into L2 on idle SMs DURING our 7-14 us PCIe AR15 wait!
            sw0, sw1, sw2, sw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if unit_in_cta < Int32(self.num_latent_tiles128):
                col8 = unit_in_cta * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                pidx_l = Int64(row_a) * Int64(self.latent_dim // 8) + Int64(
                    col8 >> Int32(3)
                )
                sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                    local_lat_base + pidx_l * Int64(16)
                )
                if const_expr(self.world_size > 1):
                    if const_expr(self.latent_transport == "oneshot"):
                        tile_ar_push_pack_oneshot(
                            slot_table_0,
                            region_bytes,
                            shard_packs,
                            bank_off_0,
                            pidx_l,
                            sw0,
                            sw1,
                            sw2,
                            sw3,
                            rank,
                            self.world_size,
                        )
                    else:
                        tile_ar_push_pack_rs(
                            slot_table_0,
                            region_bytes,
                            shard_packs,
                            bank_off_0,
                            pidx_l,
                            unit_in_cta,
                            sw0,
                            sw1,
                            sw2,
                            sw3,
                            rank,
                            self.world_size,
                        )
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            my_sq = Float32(0.0)
            if unit_in_cta < Int32(self.num_latent_tiles128):
                col8 = unit_in_cta * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                r0, r1, r2, r3 = tile_ar_recv_tile128_halfwarp(
                    slot_table_0,
                    region_bytes,
                    shard_packs,
                    bank_off_0,
                    ag_off_packs,
                    row_a,
                    unit_in_cta,
                    lane_16,
                    sw0,
                    sw1,
                    sw2,
                    sw3,
                    num_tiles=self.num_latent_tiles128,
                    rank=rank,
                    world_size=self.world_size,
                    transport=self.latent_transport,
                )
                st_shared_v4_u32(smem_base + (col8 << Int32(1)), r0, r1, r2, r3)
                f0, f1 = unpack_bf16x2(r0)
                f2, f3 = unpack_bf16x2(r1)
                f4, f5 = unpack_bf16x2(r2)
                f6, f7 = unpack_bf16x2(r3)
                my_sq = (
                    f0 * f0
                    + f1 * f1
                    + f2 * f2
                    + f3 * f3
                    + f4 * f4
                    + f5 * f5
                    + f6 * f6
                    + f7 * f7
                )

            w_sq = _warp_reduce_sum_f32(my_sq)
            if lane == Int32(0):
                s_wsq[warp] = w_sq
            cute.arch.sync_threads()
            if tid == Int32(0):
                tot_sq = Float32(0.0)
                for w in cutlass.range_constexpr(8):
                    tot_sq = tot_sq + s_wsq[w]
                s_wsq[0] = _rsqrt_exact_f32(
                    _div_rn_f32(tot_sq, Float32(self.latent_dim)) + norm_eps
                )
            cute.arch.sync_threads()
            inv_rms = s_wsq[0]

            n_vec8 = self.up_k_local // 8  # 48 for TP4, 192 for TP1
            v_idx = tid
            while v_idx < Int32(n_vec8):
                local_c8 = v_idx * Int32(8)
                glob_c8 = col_start_up + local_c8
                x0, x1, x2, x3 = ld_shared_v4_u32(smem_base + (glob_c8 << Int32(1)))
                w0, w1, w2, w3 = ld_global_v4_u32(
                    routed_norm_base + Int64(glob_c8) * Int64(2)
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
                    normed_slice_base
                    + (Int64(row_a) * Int64(self.up_k_local) + Int64(local_c8))
                    * Int64(2),
                    pack_f32x2_to_bfloat2(xf0 * inv_rms * wf0, xf1 * inv_rms * wf1),
                    pack_f32x2_to_bfloat2(xf2 * inv_rms * wf2, xf3 * inv_rms * wf3),
                    pack_f32x2_to_bfloat2(xf4 * inv_rms * wf4, xf5 * inv_rms * wf5),
                    pack_f32x2_to_bfloat2(xf6 * inv_rms * wf6, xf7 * inv_rms * wf7),
                )
                v_idx += Int32(self.threads)


# ---------------------------------------------------------------------------
# K2: Zero-Barrier 176-CTA N32 up_proj + shared_local + AR56 + WideRes (delta=2!)
# ---------------------------------------------------------------------------


class Mistral5UpAddArWideResKernel:
    """Zero-barrier 256-thr 176-CTA N32 up_proj + shared_local + 2-Pass AR56 + WideRes (PDL K2)."""

    def __init__(
        self,
        *,
        hidden_size: int = 5632,
        latent_dim: int = 1536,
        world_size: int = 4,
        max_tokens: int = 16,
        mlp_transport: str = "oneshot",
        epilogue_mode: int = M5_EPILOGUE_WIDE_RES_3STREAM,
        store_streams: bool = True,
        has_read2: bool = True,
        emit_next_mxfp8: bool = False,
        active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
        num_banks: int = LAMPORT_MAX_BANKS,
        use_pdl: bool = True,
    ) -> None:
        if epilogue_mode not in M5_VALID_EPILOGUE_MODES:
            raise ValueError(f"invalid epilogue_mode {epilogue_mode!r}")
        self.hidden_size = int(hidden_size)
        self.latent_dim = int(latent_dim)
        self.world_size = int(world_size)
        self.max_tokens = int(max_tokens)
        if self.max_tokens < 1 or self.max_tokens > GB202_MID_M_MAX_TOKENS:
            raise ValueError(
                f"Mistral5UpAddArWideResKernel requires 1 <= max_tokens <= {GB202_MID_M_MAX_TOKENS}, "
                f"got {self.max_tokens}"
            )
        if (
            self.world_size < 1
            or self.latent_dim <= 0
            or self.latent_dim % self.world_size != 0
        ):
            raise ValueError(
                f"latent_dim={self.latent_dim} must be a positive multiple of world_size={self.world_size}"
            )
        self.up_k_local = self.latent_dim // self.world_size
        if self.up_k_local % 64 != 0:
            raise ValueError(
                f"Mistral5UpAddArWideResKernel requires latent_dim // world_size % 64 == 0, "
                f"got {self.up_k_local} (latent_dim={self.latent_dim}, world_size={self.world_size})"
            )
        if self.hidden_size <= 0 or self.hidden_size % TILE_COLS_128 != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} must be a positive multiple of {TILE_COLS_128}"
            )
        self.mlp_transport = "bypass" if self.world_size == 1 else str(mlp_transport)
        self.epilogue_mode = int(epilogue_mode)
        self.store_streams = bool(store_streams)
        self.has_read2 = bool(has_read2)
        self.emit_next_mxfp8 = bool(emit_next_mxfp8)
        self.active_mode = int(active_mode)
        self.num_banks = int(num_banks)
        self.use_pdl = bool(use_pdl)

        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.num_warps = 8
        self.threads = 256
        self.max_rregcount = 64 if self.is_small_m else 80
        self.target_ctas_per_sm = (
            4 if self.max_tokens <= 4 else (3 if self.max_tokens <= 64 else 2)
        )

        self.n_up_tasks = self.hidden_size // 32  # 176
        self.up_tiles_per_ar128 = 4
        self.num_hidden_tiles128 = self.hidden_size // TILE_COLS_128  # 44
        self.ep_parts = 4 if self.max_tokens <= 16 else 1
        if self.num_hidden_tiles128 % self.ep_parts != 0:
            raise ValueError(
                f"hidden_size // {TILE_COLS_128} ({self.num_hidden_tiles128}) must be divisible by ep_parts={self.ep_parts}"
            )
        self.ep_tiles_per_part = self.num_hidden_tiles128 // self.ep_parts
        self.ep_cols_per_part = self.ep_tiles_per_part * TILE_COLS_128

        up_smem = (
            4096 if self.is_small_m else (24_576 if self.max_tokens <= 64 else 40_960)
        )
        ep_smem = (
            self.ep_cols_per_part * (4 if self.has_read2 else 2) + 512
            if self.epilogue_mode == M5_EPILOGUE_WIDE_RES_3STREAM
            else (self.ep_cols_per_part * 2 + 512)
        )
        self.ctrl_offset = align_up(max(4096, up_smem, ep_smem), 256)
        self.smem_bytes = align_up(self.ctrl_offset + 128, 256)
        if self.smem_bytes > GB202_MID_M_SMEM_LIMIT:
            raise ValueError(
                f"Mistral5UpAddArWideResKernel smem {self.smem_bytes} > {GB202_MID_M_SMEM_LIMIT}"
            )
        self.smem_words = self.smem_bytes // 4

    def scratch_layout(self) -> Mistral5FinishScratchLayout:
        return compute_mistral5_finish_scratch_layout(
            max_tokens=self.max_tokens,
            hidden_size=self.hidden_size,
            latent_dim=self.latent_dim,
            world_size=self.world_size,
            fuse_shared=False,
            absorb_mwr=False,
        )

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        shared_local: cute.Pointer,
        streams_or_resid: cute.Pointer,
        valid_or_pos: cute.Pointer,
        up_w: cute.Pointer,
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
            shared_local,
            streams_or_resid,
            valid_or_pos,
            up_w,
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
        shared_local: cute.Pointer,
        streams_or_resid: cute.Pointer,
        valid_or_pos: cute.Pointer,
        up_w: cute.Pointer,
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

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class K2Storage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(K2Storage)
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
        valid_base = Int64(valid_or_pos.toint())

        # PRE-WAIT PDL PROLOGUE:
        # 1) Read epoch (K1 never mutates _LAMPORT_GRAPH_EPOCH_OFFSET!) & replay_tag.
        # 2) Prefetch static up_w [32, 384] (4.33 MB total across 176 CTAs) into L2
        #    while K1 waits on PCIe AR15 -> hides ~2.5 us of weight DRAM read for FREE!
        if const_expr(self.use_pdl):
            if cta < Int32(self.n_up_tasks):
                up_w_base = Int64(up_w.toint())
                tile_bytes = Int32(
                    32 * self.up_k_local * 2
                )  # 24,576 B = 192 x 128B cache lines
                base_tile = up_w_base + Int64(cta) * Int64(tile_bytes)
                cl = tid * Int32(128)
                if cl < tile_bytes:
                    prefetch_global_l2(base_tile + Int64(cl))
            cute.arch.griddepcontrol_wait()

        if tid == Int32(0):
            cur_ep = ld_global_acquire_i32(sync_base + Int64(layout.epoch_word_off))
            smem_flag[0] = cur_ep + Int32(1)
            if const_expr(self.world_size > 1):
                smem_flag[1] = tile_ar_read_epoch_only(signal_ptrs, rank, slot_mode).to(
                    Int32
                )
            else:
                smem_flag[1] = Int32(0)
        cute.arch.sync_threads()
        replay_tag = smem_flag[0]
        gen_u32 = smem_flag[1].to(Uint32)
        region_bytes = region_packs * Int64(16)

        slot_table_1, bank_off_1 = peer_ptrs, Int64(0)
        if const_expr(self.world_size > 1):
            slot_table_1, bank_off_1 = tile_ar_slot_and_bank_offset(
                peer_ptrs,
                gen_u32 + Uint32(1),
                bank_stride_packs,
                slot_mode,
                self.num_banks,
            )

        normed_slice_ptr = _sptr(work_scratch, BFloat16, layout.normed_slice_off)
        combined_local_ptr = _sptr(work_scratch, BFloat16, layout.combined_local_off)
        combined_local_base = Int64(combined_local_ptr.toint())
        p4b_sync_base = sync_base + Int64(layout.p4b_tile_sync_off)
        p4_sync_base = sync_base + Int64(layout.p4_sync_off)
        ep_sq_base = work_base + Int64(layout.ep_sq_off)
        total_ep_tasks = rows * Int32(self.ep_parts)

        if cta < Int32(self.n_up_tasks):
            if const_expr(self.is_small_m):
                if rows == Int32(1):
                    _bf16_up_row1_n32_cta(
                        normed_slice_ptr,
                        up_w,
                        shared_local,
                        combined_local_ptr,
                        smem_base,
                        cta,
                        tid,
                        rows,
                        in_features=self.up_k_local,
                        out_features=self.hidden_size,
                        slot_table=slot_table_1,
                        region_bytes=region_bytes,
                        shard_packs=shard_packs,
                        bank_off_packs=bank_off_1,
                        rank=rank,
                        world_size=self.world_size,
                        ar_transport=self.mlp_transport,
                        valid_or_pos_base=valid_base,
                        active_mode=self.active_mode,
                    )
                else:
                    _bf16_up_smallm_n32_cta(
                        normed_slice_ptr,
                        up_w,
                        shared_local,
                        combined_local_ptr,
                        smem_base,
                        cta,
                        tid,
                        rows,
                        in_features=self.up_k_local,
                        out_features=self.hidden_size,
                        max_tokens=self.max_tokens,
                        slot_table=slot_table_1,
                        region_bytes=region_bytes,
                        shard_packs=shard_packs,
                        bank_off_packs=bank_off_1,
                        rank=rank,
                        world_size=self.world_size,
                        ar_transport=self.mlp_transport,
                        valid_or_pos_base=valid_base,
                        active_mode=self.active_mode,
                    )
            else:
                _bf16_up_midm_k64_n32_cta(
                    normed_slice_ptr,
                    up_w,
                    shared_local,
                    combined_local_ptr,
                    smem_base,
                    cta,
                    tid,
                    rows,
                    in_features=self.up_k_local,
                    out_features=self.hidden_size,
                    max_tokens=self.max_tokens,
                    slot_table=slot_table_1,
                    region_bytes=region_bytes,
                    shard_packs=shard_packs,
                    bank_off_packs=bank_off_1,
                    rank=rank,
                    world_size=self.world_size,
                    ar_transport=self.mlp_transport,
                    valid_or_pos_base=valid_base,
                    active_mode=self.active_mode,
                )
            if const_expr(
                self.epilogue_mode == M5_EPILOGUE_WIDE_RES_3STREAM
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
                    pr += Int32(self.n_up_tasks)
            fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                t_h = cta >> Int32(2)
                tc_addr = p4b_sync_base + Int64(t_h * Int32(128))
                prev_t = _atomic_add_acq_rel_gpu_i32(tc_addr, Int32(1))
                if prev_t == Int32(self.up_tiles_per_ar128 - 1):
                    _st_relaxed_gpu_i32(tc_addr, Int32(0))
                    st_global_release_i32(tc_addr + Int64(4), replay_tag)
        else:
            _m5_finish_epilogue_and_drain(
                cta - Int32(self.n_up_tasks),
                total_ep_tasks,
                grid_ctas - Int32(self.n_up_tasks),
                rows,
                rank,
                replay_tag,
                gen_u32,
                slot_mode,
                tid,
                warp,
                lane,
                smem_base,
                sync_base,
                p4b_sync_base,
                p4_sync_base,
                ep_sq_base,
                combined_local_base,
                Int64(streams_or_resid.toint()),
                valid_base,
                Int64(out1.toint()),
                Int64(out2.toint()),
                Int64(norm_w1.toint()),
                Int64(norm_w2.toint()),
                write_logit,
                retention_logit,
                read_logit1,
                read_logit2,
                out1_fp8,
                out1_sf_rows,
                out1_sf_mma,
                signal_ptrs,
                slot_table_1,
                region_bytes,
                shard_packs,
                bank_off_1,
                ag_off_packs,
                max_forget,
                norm_eps,
                hidden_size=self.hidden_size,
                num_hidden_tiles128=self.num_hidden_tiles128,
                ep_parts=self.ep_parts,
                ep_tiles_per_part=self.ep_tiles_per_part,
                ep_cols_per_part=self.ep_cols_per_part,
                max_tokens=self.max_tokens,
                epoch_word_off=layout.epoch_word_off,
                world_size=self.world_size,
                mlp_transport=self.mlp_transport,
                epilogue_mode=self.epilogue_mode,
                store_streams=self.store_streams,
                has_read2=self.has_read2,
                emit_next_mxfp8=self.emit_next_mxfp8,
                active_mode=self.active_mode,
                epoch_delta=2,
            )

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Zero-Barrier 2-Kernel PDL Fused-Shared (M = 1..8, absorb_mwr = False):
#   K1: 448-CTA N4/N16x4 sh_w1 + clamped_relu2 || M-CTA Lamport1536 + norm
#   K2: 176-CTA FUSED (sh_w2 + up_proj) in registers + AR56 + WideRes!
# ---------------------------------------------------------------------------


class Mistral5Sh1LatentArNormKernel:
    """Zero-barrier 128-thr PDL K1: 448-CTA sh_w1+clamped_relu2 || M-CTA Lamport1536+norm (delta=0)."""

    def __init__(
        self,
        *,
        hidden_size: int = 5632,
        latent_dim: int = 1536,
        shared_inter: int = 1792,
        world_size: int = 4,
        max_tokens: int = 8,
        latent_transport: str = "oneshot",
        active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
        num_banks: int = LAMPORT_MAX_BANKS,
        use_pdl: bool = True,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.latent_dim = int(latent_dim)
        self.shared_inter = int(shared_inter)
        self.world_size = int(world_size)
        self.max_tokens = int(max_tokens)
        if self.max_tokens < 1 or self.max_tokens > 8:
            raise ValueError(
                f"Mistral5Sh1LatentArNormKernel requires 1 <= max_tokens <= 8, got {self.max_tokens}"
            )
        if (
            self.world_size < 1
            or self.latent_dim <= 0
            or self.latent_dim % self.world_size != 0
        ):
            raise ValueError(
                f"latent_dim={self.latent_dim} must be a positive multiple of world_size={self.world_size}"
            )
        self.up_k_local = self.latent_dim // self.world_size
        if self.up_k_local % 64 != 0:
            raise ValueError(
                f"Mistral5Sh1LatentArNormKernel requires latent_dim // world_size % 64 == 0, got {self.up_k_local}"
            )
        if self.hidden_size <= 0 or self.hidden_size % 512 != 0:
            raise ValueError(
                f"Mistral5Sh1LatentArNormKernel requires hidden_size % 512 == 0, got {self.hidden_size}"
            )
        if self.shared_inter <= 0 or self.shared_inter % 128 != 0:
            raise ValueError(
                f"Mistral5Sh1LatentArNormKernel requires shared_inter % 128 == 0, got {self.shared_inter}"
            )
        self.latent_transport = (
            "bypass" if self.world_size == 1 else str(latent_transport)
        )
        self.active_mode = int(active_mode)
        self.num_banks = int(num_banks)
        self.use_pdl = bool(use_pdl)

        self.threads = 128
        self.max_rregcount = 48
        self.n_sh1_ctas = (
            self.shared_inter // 4
        )  # 448 (M==1: N4; M=2..8: 112 N16 x 4 split_k)
        if self.latent_dim <= 0 or self.latent_dim % TILE_COLS_128 != 0:
            raise ValueError(
                f"latent_dim={self.latent_dim} must be a positive multiple of {TILE_COLS_128}"
            )
        self.num_latent_tiles128 = self.latent_dim // TILE_COLS_128  # 12
        if self.num_latent_tiles128 > 16:
            raise ValueError(
                f"Mistral5Sh1LatentArNormKernel requires latent_dim // {TILE_COLS_128} <= 16 "
                f"(got {self.num_latent_tiles128} for latent_dim={self.latent_dim})"
            )
        self.smem_bytes = align_up(max(self.latent_dim * 2 + 256, 2048 + 256), 256)
        self.smem_words = self.smem_bytes // 4

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        local_latent: cute.Pointer,
        ffn_in: cute.Pointer,
        valid_or_pos: cute.Pointer,
        routed_norm_w: cute.Pointer,
        sh_w1: cute.Pointer,
        normed_slice: cute.Pointer,
        sh_inter: cute.Pointer,
        sh1_partials: cute.Pointer,
        sh1_flags: cute.Pointer,
        rows: Int32,
        rank: Int32,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        slot_mode: Int32,
        clamp_scale: Float32,
        norm_eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            local_latent,
            ffn_in,
            valid_or_pos,
            routed_norm_w,
            sh_w1,
            normed_slice,
            sh_inter,
            sh1_partials,
            sh1_flags,
            rows,
            rank,
            shard_packs,
            region_packs,
            bank_stride_packs,
            ag_off_packs,
            slot_mode,
            clamp_scale,
            norm_eps,
        ).launch(
            grid=(Int32(self.n_sh1_ctas) + rows, 1, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=4,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        local_latent: cute.Pointer,
        ffn_in: cute.Pointer,
        valid_or_pos: cute.Pointer,
        routed_norm_w: cute.Pointer,
        sh_w1: cute.Pointer,
        normed_slice: cute.Pointer,
        sh_inter: cute.Pointer,
        sh1_partials: cute.Pointer,
        sh1_flags: cute.Pointer,
        rows: Int32,
        rank: Int32,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        slot_mode: Int32,
        clamp_scale: Float32,
        norm_eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Sh1LatStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(Sh1LatStorage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        inv_clamp = Float32(1.0) / clamp_scale

        if cta >= Int32(self.n_sh1_ctas):
            # M CTAs: 1-RTT Lamport1536 (push all 12 tiles first, then recv all 12!) + routed_norm
            row_a = cta - Int32(self.n_sh1_ctas)
            unit_in_cta = tid >> Int32(4)  # 0..7
            lane_16 = tid & Int32(15)
            valid_base = Int64(valid_or_pos.toint())
            normed_slice_base = Int64(normed_slice.toint())
            local_lat_base = Int64(local_latent.toint())
            routed_norm_base = Int64(routed_norm_w.toint())
            col_start_up = rank * Int32(self.up_k_local)
            s_wsq = cute.make_tensor(
                cute.make_ptr(
                    Float32,
                    smem_base + Int32(self.latent_dim * 2 + 64),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((8,)),
            )
            s_gen = cute.make_tensor(
                cute.make_ptr(
                    Int32,
                    smem_base + Int32(self.latent_dim * 2 + 128),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout((4,)),
            )
            if not _is_row_active(
                row_a, rows, valid_base, active_mode=self.active_mode
            ):
                z_col = tid * Int32(8)
                while z_col < Int32(self.up_k_local):
                    st_global_v4_u32(
                        normed_slice_base
                        + (Int64(row_a) * Int64(self.up_k_local) + Int64(z_col))
                        * Int64(2),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    z_col += Int32(self.threads * 8)
            else:
                if tid == Int32(0):
                    if const_expr(self.world_size > 1):
                        s_gen[0] = tile_ar_read_epoch_only(
                            signal_ptrs, rank, slot_mode
                        ).to(Int32)
                    else:
                        s_gen[0] = Int32(0)
                cute.arch.sync_threads()
                gen_u32 = s_gen[0].to(Uint32)
                region_bytes = region_packs * Int64(16)
                slot_table_0, bank_off_0 = peer_ptrs, Int64(0)
                if const_expr(self.world_size > 1):
                    slot_table_0, bank_off_0 = tile_ar_slot_and_bank_offset(
                        peer_ptrs, gen_u32, bank_stride_packs, slot_mode, self.num_banks
                    )

                # Push ALL latent tiles first (0..min(7,N-1) then 8..N-1) so all cross PCIe in 1 single RTT!
                t0 = unit_in_cta
                a0, a1, a2, a3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if t0 < Int32(self.num_latent_tiles128):
                    col8_0 = t0 * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                    pidx_0 = Int64(row_a) * Int64(self.latent_dim // 8) + Int64(
                        col8_0 >> Int32(3)
                    )
                    a0, a1, a2, a3 = ld_global_v4_u32(
                        local_lat_base + pidx_0 * Int64(16)
                    )
                    if const_expr(self.world_size > 1):
                        if const_expr(self.latent_transport == "oneshot"):
                            tile_ar_push_pack_oneshot(
                                slot_table_0,
                                region_bytes,
                                shard_packs,
                                bank_off_0,
                                pidx_0,
                                a0,
                                a1,
                                a2,
                                a3,
                                rank,
                                self.world_size,
                            )
                        else:
                            tile_ar_push_pack_rs(
                                slot_table_0,
                                region_bytes,
                                shard_packs,
                                bank_off_0,
                                pidx_0,
                                t0,
                                a0,
                                a1,
                                a2,
                                a3,
                                rank,
                                self.world_size,
                            )
                t1 = unit_in_cta + Int32(8)
                b0, b1, b2, b3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if t1 < Int32(self.num_latent_tiles128):
                    col8_1 = t1 * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                    pidx_1 = Int64(row_a) * Int64(self.latent_dim // 8) + Int64(
                        col8_1 >> Int32(3)
                    )
                    b0, b1, b2, b3 = ld_global_v4_u32(
                        local_lat_base + pidx_1 * Int64(16)
                    )
                    if const_expr(self.world_size > 1):
                        if const_expr(self.latent_transport == "oneshot"):
                            tile_ar_push_pack_oneshot(
                                slot_table_0,
                                region_bytes,
                                shard_packs,
                                bank_off_0,
                                pidx_1,
                                b0,
                                b1,
                                b2,
                                b3,
                                rank,
                                self.world_size,
                            )
                        else:
                            tile_ar_push_pack_rs(
                                slot_table_0,
                                region_bytes,
                                shard_packs,
                                bank_off_0,
                                pidx_1,
                                t1,
                                b0,
                                b1,
                                b2,
                                b3,
                                rank,
                                self.world_size,
                            )

                my_sq = Float32(0.0)
                if t0 < Int32(self.num_latent_tiles128):
                    col8_0 = t0 * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                    r0, r1, r2, r3 = tile_ar_recv_tile128_halfwarp(
                        slot_table_0,
                        region_bytes,
                        shard_packs,
                        bank_off_0,
                        ag_off_packs,
                        row_a,
                        t0,
                        lane_16,
                        a0,
                        a1,
                        a2,
                        a3,
                        num_tiles=self.num_latent_tiles128,
                        rank=rank,
                        world_size=self.world_size,
                        transport=self.latent_transport,
                    )
                    st_shared_v4_u32(smem_base + (col8_0 << Int32(1)), r0, r1, r2, r3)
                    f0, f1 = unpack_bf16x2(r0)
                    f2, f3 = unpack_bf16x2(r1)
                    f4, f5 = unpack_bf16x2(r2)
                    f6, f7 = unpack_bf16x2(r3)
                    my_sq = (
                        f0 * f0
                        + f1 * f1
                        + f2 * f2
                        + f3 * f3
                        + f4 * f4
                        + f5 * f5
                        + f6 * f6
                        + f7 * f7
                    )

                if t1 < Int32(self.num_latent_tiles128):
                    col8_1 = t1 * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                    q0, q1, q2, q3 = tile_ar_recv_tile128_halfwarp(
                        slot_table_0,
                        region_bytes,
                        shard_packs,
                        bank_off_0,
                        ag_off_packs,
                        row_a,
                        t1,
                        lane_16,
                        b0,
                        b1,
                        b2,
                        b3,
                        num_tiles=self.num_latent_tiles128,
                        rank=rank,
                        world_size=self.world_size,
                        transport=self.latent_transport,
                    )
                    st_shared_v4_u32(smem_base + (col8_1 << Int32(1)), q0, q1, q2, q3)
                    g0, g1 = unpack_bf16x2(q0)
                    g2, g3 = unpack_bf16x2(q1)
                    g4, g5 = unpack_bf16x2(q2)
                    g6, g7 = unpack_bf16x2(q3)
                    my_sq = my_sq + (
                        g0 * g0
                        + g1 * g1
                        + g2 * g2
                        + g3 * g3
                        + g4 * g4
                        + g5 * g5
                        + g6 * g6
                        + g7 * g7
                    )

                w_sq = _warp_reduce_sum_f32(my_sq)
                if lane == Int32(0):
                    s_wsq[warp] = w_sq
                cute.arch.sync_threads()
                if tid == Int32(0):
                    tot_sq = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]
                    s_wsq[0] = _rsqrt_exact_f32(
                        _div_rn_f32(tot_sq, Float32(self.latent_dim)) + norm_eps
                    )
                cute.arch.sync_threads()
                inv_rms = s_wsq[0]

                n_vec8 = self.up_k_local // 8  # 48 for TP4, 192 for TP1 (> 128 threads)
                v_idx = tid
                while v_idx < Int32(n_vec8):
                    local_c8 = v_idx * Int32(8)
                    glob_c8 = col_start_up + local_c8
                    x0, x1, x2, x3 = ld_shared_v4_u32(smem_base + (glob_c8 << Int32(1)))
                    w0, w1, w2, w3 = ld_global_v4_u32(
                        routed_norm_base + Int64(glob_c8) * Int64(2)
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
                        normed_slice_base
                        + (Int64(row_a) * Int64(self.up_k_local) + Int64(local_c8))
                        * Int64(2),
                        pack_f32x2_to_bfloat2(xf0 * inv_rms * wf0, xf1 * inv_rms * wf1),
                        pack_f32x2_to_bfloat2(xf2 * inv_rms * wf2, xf3 * inv_rms * wf3),
                        pack_f32x2_to_bfloat2(xf4 * inv_rms * wf4, xf5 * inv_rms * wf5),
                        pack_f32x2_to_bfloat2(xf6 * inv_rms * wf6, xf7 * inv_rms * wf7),
                    )
                    v_idx += Int32(self.threads)
        else:
            # 448 CTAs: 100%-SM-saturated sh_w1 [1792, 5632] + clamped_relu2 -> sh_inter [M, 1792]
            x_base = Int64(ffn_in.toint())
            w_base = Int64(sh_w1.toint())
            w_row_b = Int64(self.hidden_size * 2)
            sh_int_b = Int64(sh_inter.toint())
            if rows == Int32(1):
                s_out4 = cute.make_tensor(
                    cute.make_ptr(
                        Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                    ),
                    cute.make_layout((4,)),
                )
                e0 = cta * Int32(4)
                a0 = _bf16_v8_dot_row1(
                    x_base,
                    w_base + Int64(e0 + warp) * w_row_b,
                    lane,
                    in_features=self.hidden_size,
                    group_lanes=32,
                )
                if lane == Int32(0):
                    s_out4[warp] = _clamped_relu2_accurate(
                        a0, clamp_scale, inv_clamp, round_before_square=False
                    )
                cute.arch.sync_threads()
                if tid == Int32(0):
                    st_global_v2_u32(
                        sh_int_b + Int64(e0) * Int64(2),
                        pack_f32x2_to_bfloat2(s_out4[0], s_out4[1]),
                        pack_f32x2_to_bfloat2(s_out4[2], s_out4[3]),
                    )
            else:
                # M = 2..8: 112 N16 tiles x 4 split_k x 4 warps = 16 K-splits x 11 K32 = 5632 EXACT!
                smem_flag = cute.make_tensor(
                    cute.make_ptr(
                        Int32,
                        smem_base + Int32(2048),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    cute.make_layout((8,)),
                )
                group = lane >> Int32(2)
                quad = lane & Int32(3)
                tile_n = cta >> Int32(2)  # 0..111
                ks_id = cta & Int32(3)  # 0..3
                first_n = tile_n * Int32(16)
                k32_per_w = (self.hidden_size // 32) // 16  # 11 exact!
                w_beg = (ks_id * Int32(4) + warp) * Int32(k32_per_w)
                row_a = first_n + group
                row_b = row_a + Int32(8)
                r0 = cutlass.min(group, rows - Int32(1))
                k_col0_b = Int64((w_beg * Int32(32) + quad * Int32(8)) * Int32(2))
                wa_p = w_base + Int64(row_a) * w_row_b + k_col0_b
                wb_p = w_base + Int64(row_b) * w_row_b + k_col0_b
                x0_p = x_base + Int64(r0) * w_row_b + k_col0_b

                l2_ev = create_l2_evict_first_policy()
                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                for ks in cutlass.range_constexpr(k32_per_w):
                    kb = Int64(ks * 64)
                    wa0, wa1, wa2, wa3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        wa_p + kb, l2_ev
                    )
                    wb0, wb1, wb2, wb3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        wb_p + kb, l2_ev
                    )
                    x0, x1, x2, x3 = ld_global_v4_u32(x0_p + kb)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                    )

                ep_smem = cute.make_tensor(
                    cute.make_ptr(
                        Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                    ),
                    cute.make_layout((4 * 128,)),
                )
                r_lo = quad * Int32(2)
                wb_s = warp * Int32(128)
                ep_smem[wb_s + r_lo * Int32(16) + group] = a0
                ep_smem[wb_s + (r_lo + Int32(1)) * Int32(16) + group] = a1
                ep_smem[wb_s + r_lo * Int32(16) + group + Int32(8)] = a2
                ep_smem[wb_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = a3
                cute.arch.sync_threads()

                part_base = Int64(sh1_partials.toint())
                if tid < Int32(32):
                    r_abs = tid >> Int32(2)
                    q4 = (tid & Int32(3)) * Int32(4)
                    if r_abs < rows:
                        be = r_abs * Int32(16) + q4
                        s0 = (
                            ep_smem[be]
                            + ep_smem[be + Int32(128)]
                            + ep_smem[be + Int32(256)]
                            + ep_smem[be + Int32(384)]
                        )
                        s1 = (
                            ep_smem[be + Int32(1)]
                            + ep_smem[be + Int32(129)]
                            + ep_smem[be + Int32(257)]
                            + ep_smem[be + Int32(385)]
                        )
                        s2 = (
                            ep_smem[be + Int32(2)]
                            + ep_smem[be + Int32(130)]
                            + ep_smem[be + Int32(258)]
                            + ep_smem[be + Int32(386)]
                        )
                        s3 = (
                            ep_smem[be + Int32(3)]
                            + ep_smem[be + Int32(131)]
                            + ep_smem[be + Int32(259)]
                            + ep_smem[be + Int32(387)]
                        )
                        sp_off = (
                            (Int64(tile_n) * Int64(4) + Int64(ks_id)) * Int64(128)
                            + Int64(be)
                        ) * Int64(4)
                        st_global_v4_f32(part_base + sp_off, s0, s1, s2, s3)
                fence_acq_rel_gpu()
                cute.arch.sync_threads()
                if tid == Int32(0):
                    t_addr = Int64(sh1_flags.toint()) + Int64(tile_n) * Int64(128)
                    prev_k = _atomic_add_acq_rel_gpu_i32(t_addr, Int32(1))
                    if prev_k == Int32(3):
                        _st_relaxed_gpu_i32(t_addr, Int32(0))
                        smem_flag[0] = Int32(1)
                    else:
                        smem_flag[0] = Int32(0)
                cute.arch.sync_threads()
                if smem_flag[0] != Int32(0):
                    p0_b = part_base + Int64(tile_n) * Int64(4 * 128 * 4)
                    if tid < Int32(16):
                        r_abs = tid >> Int32(1)
                        hn = (tid & Int32(1)) * Int32(8)
                        if r_abs < rows:
                            eo = Int64(r_abs * Int32(16) + hn) * Int64(4)
                            s0, s1, s2, s3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            s4, s5, s6, s7 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            for sp in cutlass.range_constexpr(4):
                                u0, u1, u2, u3 = _ld_global_cg_v4_f32(
                                    p0_b + Int64(sp * 128 * 4) + eo
                                )
                                u4, u5, u6, u7 = _ld_global_cg_v4_f32(
                                    p0_b + Int64(sp * 128 * 4) + eo + Int64(16)
                                )
                                s0, s1, s2, s3 = s0 + u0, s1 + u1, s2 + u2, s3 + u3
                                s4, s5, s6, s7 = s4 + u4, s5 + u5, s6 + u6, s7 + u7
                            st_global_v4_u32(
                                sh_int_b
                                + (
                                    Int64(r_abs) * Int64(self.shared_inter)
                                    + Int64(first_n + hn)
                                )
                                * Int64(2),
                                pack_f32x2_to_bfloat2(
                                    _clamped_relu2_accurate(
                                        s0,
                                        clamp_scale,
                                        inv_clamp,
                                        round_before_square=False,
                                    ),
                                    _clamped_relu2_accurate(
                                        s1,
                                        clamp_scale,
                                        inv_clamp,
                                        round_before_square=False,
                                    ),
                                ),
                                pack_f32x2_to_bfloat2(
                                    _clamped_relu2_accurate(
                                        s2,
                                        clamp_scale,
                                        inv_clamp,
                                        round_before_square=False,
                                    ),
                                    _clamped_relu2_accurate(
                                        s3,
                                        clamp_scale,
                                        inv_clamp,
                                        round_before_square=False,
                                    ),
                                ),
                                pack_f32x2_to_bfloat2(
                                    _clamped_relu2_accurate(
                                        s4,
                                        clamp_scale,
                                        inv_clamp,
                                        round_before_square=False,
                                    ),
                                    _clamped_relu2_accurate(
                                        s5,
                                        clamp_scale,
                                        inv_clamp,
                                        round_before_square=False,
                                    ),
                                ),
                                pack_f32x2_to_bfloat2(
                                    _clamped_relu2_accurate(
                                        s6,
                                        clamp_scale,
                                        inv_clamp,
                                        round_before_square=False,
                                    ),
                                    _clamped_relu2_accurate(
                                        s7,
                                        clamp_scale,
                                        inv_clamp,
                                        round_before_square=False,
                                    ),
                                ),
                            )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Mistral5FusedSh2UpArWideResKernel:
    """Zero-barrier 256-thr PDL K2: FUSED (sh_w2 + up_proj) in registers + AR56 + WideRes (delta=2)!"""

    def __init__(
        self,
        *,
        hidden_size: int = 5632,
        latent_dim: int = 1536,
        shared_inter: int = 1792,
        world_size: int = 4,
        max_tokens: int = 8,
        mlp_transport: str = "oneshot",
        epilogue_mode: int = M5_EPILOGUE_WIDE_RES_3STREAM,
        store_streams: bool = True,
        has_read2: bool = True,
        emit_next_mxfp8: bool = False,
        active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
        num_banks: int = LAMPORT_MAX_BANKS,
        use_pdl: bool = True,
    ) -> None:
        if epilogue_mode not in M5_VALID_EPILOGUE_MODES:
            raise ValueError(f"invalid epilogue_mode {epilogue_mode!r}")
        self.hidden_size = int(hidden_size)
        self.latent_dim = int(latent_dim)
        self.shared_inter = int(shared_inter)
        self.world_size = int(world_size)
        self.max_tokens = int(max_tokens)
        if self.max_tokens < 1 or self.max_tokens > 8:
            raise ValueError(
                f"Mistral5FusedSh2UpArWideResKernel requires 1 <= max_tokens <= 8, got {self.max_tokens}"
            )
        if (
            self.world_size < 1
            or self.latent_dim <= 0
            or self.latent_dim % self.world_size != 0
        ):
            raise ValueError(
                f"latent_dim={self.latent_dim} must be a positive multiple of world_size={self.world_size}"
            )
        self.up_k_local = self.latent_dim // self.world_size
        if self.up_k_local % 64 != 0:
            raise ValueError(
                f"Mistral5FusedSh2UpArWideResKernel requires latent_dim // world_size % 64 == 0, got {self.up_k_local}"
            )
        if self.hidden_size <= 0 or self.hidden_size % TILE_COLS_128 != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} must be a positive multiple of {TILE_COLS_128}"
            )
        if self.shared_inter <= 0 or self.shared_inter % 128 != 0:
            raise ValueError(
                f"Mistral5FusedSh2UpArWideResKernel requires shared_inter % 128 == 0, got {self.shared_inter}"
            )
        self.mlp_transport = "bypass" if self.world_size == 1 else str(mlp_transport)
        self.epilogue_mode = int(epilogue_mode)
        self.store_streams = bool(store_streams)
        self.has_read2 = bool(has_read2)
        self.emit_next_mxfp8 = bool(emit_next_mxfp8)
        self.active_mode = int(active_mode)
        self.num_banks = int(num_banks)
        self.use_pdl = bool(use_pdl)

        self.num_warps = 8
        self.threads = 256
        self.max_rregcount = 64
        self.target_ctas_per_sm = 4 if self.max_tokens <= 4 else 3
        self.n_up_tasks = self.hidden_size // 32  # 176
        self.up_tiles_per_ar128 = 4
        self.num_hidden_tiles128 = self.hidden_size // TILE_COLS_128  # 44
        self.ep_parts = 4
        if self.num_hidden_tiles128 % self.ep_parts != 0:
            raise ValueError(
                f"hidden_size // {TILE_COLS_128} ({self.num_hidden_tiles128}) must be divisible by ep_parts={self.ep_parts}"
            )
        self.ep_tiles_per_part = self.num_hidden_tiles128 // self.ep_parts  # 11
        self.ep_cols_per_part = self.ep_tiles_per_part * TILE_COLS_128  # 1408

        ep_smem = (
            self.ep_cols_per_part * (4 if self.has_read2 else 2) + 512
            if self.epilogue_mode == M5_EPILOGUE_WIDE_RES_3STREAM
            else (self.ep_cols_per_part * 2 + 512)
        )
        self.ctrl_offset = align_up(max(4096, ep_smem), 256)
        self.smem_bytes = align_up(self.ctrl_offset + 128, 256)
        self.smem_words = self.smem_bytes // 4

    def scratch_layout(self) -> Mistral5FinishScratchLayout:
        return compute_mistral5_finish_scratch_layout(
            max_tokens=self.max_tokens,
            hidden_size=self.hidden_size,
            latent_dim=self.latent_dim,
            shared_inter=self.shared_inter,
            world_size=self.world_size,
            fuse_shared=True,
            absorb_mwr=False,
        )

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        streams_or_resid: cute.Pointer,
        valid_or_pos: cute.Pointer,
        up_w: cute.Pointer,
        sh_w2: cute.Pointer,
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
            streams_or_resid,
            valid_or_pos,
            up_w,
            sh_w2,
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
        streams_or_resid: cute.Pointer,
        valid_or_pos: cute.Pointer,
        up_w: cute.Pointer,
        sh_w2: cute.Pointer,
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

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class K2FusedStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(K2FusedStorage)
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
        valid_base = Int64(valid_or_pos.toint())

        # PDL prologue: prefetch static up_w into L2 while K1 finishes!
        if const_expr(self.use_pdl):
            if cta < Int32(self.n_up_tasks):
                up_w_base_p = Int64(up_w.toint())
                tile_bytes = Int32(32 * self.up_k_local * 2)
                cl = tid * Int32(128)
                if cl < tile_bytes:
                    prefetch_global_l2(
                        up_w_base_p + Int64(cta) * Int64(tile_bytes) + Int64(cl)
                    )
            cute.arch.griddepcontrol_wait()

        if tid == Int32(0):
            cur_ep = ld_global_acquire_i32(sync_base + Int64(layout.epoch_word_off))
            smem_flag[0] = cur_ep + Int32(1)
            if const_expr(self.world_size > 1):
                smem_flag[1] = tile_ar_read_epoch_only(signal_ptrs, rank, slot_mode).to(
                    Int32
                )
            else:
                smem_flag[1] = Int32(0)
        cute.arch.sync_threads()
        replay_tag = smem_flag[0]
        gen_u32 = smem_flag[1].to(Uint32)
        region_bytes = region_packs * Int64(16)

        slot_table_1, bank_off_1 = peer_ptrs, Int64(0)
        if const_expr(self.world_size > 1):
            slot_table_1, bank_off_1 = tile_ar_slot_and_bank_offset(
                peer_ptrs,
                gen_u32 + Uint32(1),
                bank_stride_packs,
                slot_mode,
                self.num_banks,
            )

        normed_slice_base = work_base + Int64(layout.normed_slice_off)
        sh_inter_base = work_base + Int64(layout.sh_inter_off)
        combined_local_base = work_base + Int64(layout.combined_local_off)
        p4b_sync_base = sync_base + Int64(layout.p4b_tile_sync_off)
        p4_sync_base = sync_base + Int64(layout.p4_sync_off)
        ep_sq_base = work_base + Int64(layout.ep_sq_off)
        total_ep_tasks = rows * Int32(self.ep_parts)

        if cta < Int32(self.n_up_tasks):
            first_n = cta * Int32(32)
            tile_h = cta >> Int32(2)
            store_local = (
                Boolean(True)
                if const_expr(self.world_size == 1 or self.mlp_transport == "oneshot")
                else ((tile_h % Int32(self.world_size)) == rank)
            )
            sh2_w_base = Int64(sh_w2.toint())
            up_w_base = Int64(up_w.toint())
            sh_row_b = Int64(self.shared_inter * 2)
            up_row_b = Int64(self.up_k_local * 2)

            if rows == Int32(1):
                # 32 x 8-lane groups: fuse sh_w2 (1792) + up_proj (384) directly in registers!
                sub_row = lane >> Int32(3)
                sub_lane = lane & Int32(7)
                r_idx = warp * Int32(4) + sub_row
                g_row = first_n + r_idx
                dot_sh = _bf16_v8_dot_row1(
                    sh_inter_base,
                    sh2_w_base + Int64(g_row) * sh_row_b,
                    sub_lane,
                    in_features=self.shared_inter,
                    group_lanes=8,
                )
                dot_up = _bf16_v8_dot_row1(
                    normed_slice_base,
                    up_w_base + Int64(g_row) * up_row_b,
                    sub_lane,
                    in_features=self.up_k_local,
                    group_lanes=8,
                )
                s_out = cute.make_tensor(
                    cute.make_ptr(
                        Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                    ),
                    cute.make_layout((32,)),
                )
                if sub_lane == Int32(0):
                    s_out[r_idx] = dot_sh + dot_up
                cute.arch.sync_threads()
                if tid < Int32(4):
                    col8 = first_n + tid * Int32(8)
                    off8 = tid * Int32(8)
                    p0 = pack_f32x2_to_bfloat2(s_out[off8], s_out[off8 + Int32(1)])
                    p1 = pack_f32x2_to_bfloat2(
                        s_out[off8 + Int32(2)], s_out[off8 + Int32(3)]
                    )
                    p2 = pack_f32x2_to_bfloat2(
                        s_out[off8 + Int32(4)], s_out[off8 + Int32(5)]
                    )
                    p3 = pack_f32x2_to_bfloat2(
                        s_out[off8 + Int32(6)], s_out[off8 + Int32(7)]
                    )
                    if store_local:
                        st_global_v4_u32(
                            combined_local_base + Int64(col8) * Int64(2), p0, p1, p2, p3
                        )
                    if const_expr(self.world_size > 1):
                        if _is_row_active(
                            Int32(0), rows, valid_base, active_mode=self.active_mode
                        ):
                            pidx = Int64(col8 >> Int32(3))
                            if const_expr(self.mlp_transport == "oneshot"):
                                tile_ar_push_pack_oneshot(
                                    slot_table_1,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_1,
                                    pidx,
                                    p0,
                                    p1,
                                    p2,
                                    p3,
                                    rank,
                                    self.world_size,
                                )
                            else:
                                tile_ar_push_pack_rs(
                                    slot_table_1,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_1,
                                    pidx,
                                    tile_h,
                                    p0,
                                    p1,
                                    p2,
                                    p3,
                                    rank,
                                    self.world_size,
                                )
                cute.arch.sync_threads()
            else:
                # M = 2..8: 8 warps = (2 N16 halves) x (4 K-splits)!
                # 14 K32 of sh_w2 + 3 K32 of up_proj accumulate into SAME a0..a3 (0 sh_local GMEM!)
                group = lane >> Int32(2)
                quad = lane & Int32(3)
                n_half = warp >> Int32(2)
                wk = warp & Int32(3)
                row_a = first_n + n_half * Int32(16) + group
                row_b = row_a + Int32(8)
                r0 = cutlass.min(group, rows - Int32(1))

                k32_sh = (self.shared_inter // 32) // 4  # 14 exact for 1792!
                w_beg_sh = wk * Int32(k32_sh)
                k_col_sh = Int64((w_beg_sh * Int32(32) + quad * Int32(8)) * Int32(2))
                swa_p = sh2_w_base + Int64(row_a) * sh_row_b + k_col_sh
                swb_p = sh2_w_base + Int64(row_b) * sh_row_b + k_col_sh
                sx_p = sh_inter_base + Int64(r0) * sh_row_b + k_col_sh

                l2_ev = create_l2_evict_first_policy()
                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                for ks in cutlass.range_constexpr(k32_sh):
                    kb = Int64(ks * 64)
                    wa0, wa1, wa2, wa3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        swa_p + kb, l2_ev
                    )
                    wb0, wb1, wb2, wb3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        swb_p + kb, l2_ev
                    )
                    x0, x1, x2, x3 = ld_global_v4_u32(sx_p + kb)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                    )

                if const_expr(self.up_k_local % 128 == 0):
                    k32_up = (self.up_k_local // 32) // 4  # 3 exact for 384!
                    w_beg_up = wk * Int32(k32_up)
                    k_col_up = Int64(
                        (w_beg_up * Int32(32) + quad * Int32(8)) * Int32(2)
                    )
                    uwa_p = up_w_base + Int64(row_a) * up_row_b + k_col_up
                    uwb_p = up_w_base + Int64(row_b) * up_row_b + k_col_up
                    ux_p = normed_slice_base + Int64(r0) * up_row_b + k_col_up
                    for ks in cutlass.range_constexpr(k32_up):
                        kb = Int64(ks * 64)
                        wa0, wa1, wa2, wa3 = ld_global_nc_v4_u32(uwa_p + kb)
                        wb0, wb1, wb2, wb3 = ld_global_nc_v4_u32(uwb_p + kb)
                        x0, x1, x2, x3 = ld_global_v4_u32(ux_p + kb)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                        )
                else:
                    k32_up = (
                        self.up_k_local // 32
                    ) // 2  # exact for % 64 == 0 (e.g. Nano TP4 K=192 -> 3)
                    if wk < Int32(2):
                        w_beg_up = wk * Int32(k32_up)
                        k_col_up = Int64(
                            (w_beg_up * Int32(32) + quad * Int32(8)) * Int32(2)
                        )
                        uwa_p = up_w_base + Int64(row_a) * up_row_b + k_col_up
                        uwb_p = up_w_base + Int64(row_b) * up_row_b + k_col_up
                        ux_p = normed_slice_base + Int64(r0) * up_row_b + k_col_up
                        for ks in cutlass.range_constexpr(k32_up):
                            kb = Int64(ks * 64)
                            wa0, wa1, wa2, wa3 = ld_global_nc_v4_u32(uwa_p + kb)
                            wb0, wb1, wb2, wb3 = ld_global_nc_v4_u32(uwb_p + kb)
                            x0, x1, x2, x3 = ld_global_v4_u32(ux_p + kb)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                            )

                ep_smem = cute.make_tensor(
                    cute.make_ptr(
                        Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                    ),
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
                    r_abs = tid >> Int32(2)
                    q4 = tid & Int32(3)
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
                        col8 = first_n + q4 * Int32(8)
                        elem_off = Int64(r_abs) * Int64(self.hidden_size) + Int64(col8)
                        p0 = pack_f32x2_to_bfloat2(f0, f1)
                        p1 = pack_f32x2_to_bfloat2(f2, f3)
                        p2 = pack_f32x2_to_bfloat2(f4, f5)
                        p3 = pack_f32x2_to_bfloat2(f6, f7)
                        if store_local:
                            st_global_v4_u32(
                                combined_local_base + elem_off * Int64(2),
                                p0,
                                p1,
                                p2,
                                p3,
                            )
                        if const_expr(self.world_size > 1):
                            if _is_row_active(
                                r_abs, rows, valid_base, active_mode=self.active_mode
                            ):
                                pidx = elem_off >> Int64(3)
                                if const_expr(self.mlp_transport == "oneshot"):
                                    tile_ar_push_pack_oneshot(
                                        slot_table_1,
                                        region_bytes,
                                        shard_packs,
                                        bank_off_1,
                                        pidx,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        rank,
                                        self.world_size,
                                    )
                                else:
                                    tile_ar_push_pack_rs(
                                        slot_table_1,
                                        region_bytes,
                                        shard_packs,
                                        bank_off_1,
                                        pidx,
                                        tile_h,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        rank,
                                        self.world_size,
                                    )
                cute.arch.sync_threads()

            if const_expr(
                self.epilogue_mode == M5_EPILOGUE_WIDE_RES_3STREAM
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
                    pr += Int32(self.n_up_tasks)

            fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                t_h = cta >> Int32(2)
                tc_addr = p4b_sync_base + Int64(t_h * Int32(128))
                prev_t = _atomic_add_acq_rel_gpu_i32(tc_addr, Int32(1))
                if prev_t == Int32(self.up_tiles_per_ar128 - 1):
                    _st_relaxed_gpu_i32(tc_addr, Int32(0))
                    st_global_release_i32(tc_addr + Int64(4), replay_tag)
        else:
            _m5_finish_epilogue_and_drain(
                cta - Int32(self.n_up_tasks),
                total_ep_tasks,
                grid_ctas - Int32(self.n_up_tasks),
                rows,
                rank,
                replay_tag,
                gen_u32,
                slot_mode,
                tid,
                warp,
                lane,
                smem_base,
                sync_base,
                p4b_sync_base,
                p4_sync_base,
                ep_sq_base,
                combined_local_base,
                Int64(streams_or_resid.toint()),
                valid_base,
                Int64(out1.toint()),
                Int64(out2.toint()),
                Int64(norm_w1.toint()),
                Int64(norm_w2.toint()),
                write_logit,
                retention_logit,
                read_logit1,
                read_logit2,
                out1_fp8,
                out1_sf_rows,
                out1_sf_mma,
                signal_ptrs,
                slot_table_1,
                region_bytes,
                shard_packs,
                bank_off_1,
                ag_off_packs,
                max_forget,
                norm_eps,
                hidden_size=self.hidden_size,
                num_hidden_tiles128=self.num_hidden_tiles128,
                ep_parts=self.ep_parts,
                ep_tiles_per_part=self.ep_tiles_per_part,
                ep_cols_per_part=self.ep_cols_per_part,
                max_tokens=self.max_tokens,
                epoch_word_off=layout.epoch_word_off,
                world_size=self.world_size,
                mlp_transport=self.mlp_transport,
                epilogue_mode=self.epilogue_mode,
                store_streams=self.store_streams,
                has_read2=self.has_read2,
                emit_next_mxfp8=self.emit_next_mxfp8,
                active_mode=self.active_mode,
                epoch_delta=2,
            )

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Fused-Shared Kernel (absorb_mwr=True fallback): 256-thr, 1-wave S1/S2/S3
# ---------------------------------------------------------------------------


class Mistral5FinishCombineKernel:
    """SM120 (>= 60 active SMs for H=5632) 256-thr 1-wave Fused-Shared Latent MoE Combine + WideRes.

    Launches ``n_up_tasks + rows * ep_parts`` co-resident CTAs (e.g. ``>= 180`` CTAs at
    ``target_ctas_per_sm = 3`` for ``hidden_size = 5632``). Co-residency is enforced fail-closed
    at launch via ``require_min_compute_sms`` (lower-SM devices such as 48-SM SM121/GB10 fail
    closed rather than deadlocking).
    """

    def __init__(
        self,
        *,
        hidden_size: int = 5632,
        latent_dim: int = 1536,
        shared_inter: int = 1792,
        world_size: int = 4,
        max_tokens: int = 4,
        latent_transport: str = "oneshot",
        mlp_transport: str = "oneshot",
        fuse_shared: bool = True,
        absorb_mwr: bool = False,
        epilogue_mode: int = M5_EPILOGUE_WIDE_RES_3STREAM,
        store_streams: bool = True,
        has_read2: bool = True,
        emit_next_mxfp8: bool = False,
        active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
        num_banks: int = LAMPORT_MAX_BANKS,
        use_pdl: bool = True,
    ) -> None:
        if epilogue_mode not in M5_VALID_EPILOGUE_MODES:
            raise ValueError(f"invalid epilogue_mode {epilogue_mode!r}")
        if absorb_mwr and not fuse_shared:
            raise ValueError("absorb_mwr=True requires fuse_shared=True")

        self.hidden_size = int(hidden_size)
        self.latent_dim = int(latent_dim)
        self.shared_inter = int(shared_inter)
        self.world_size = int(world_size)
        self.max_tokens = int(max_tokens)
        if self.max_tokens < 1 or self.max_tokens > GB202_MID_M_MAX_TOKENS:
            raise ValueError(
                f"Mistral5FinishCombineKernel requires 1 <= max_tokens <= {GB202_MID_M_MAX_TOKENS}, "
                f"got {self.max_tokens}"
            )
        if (
            self.world_size < 1
            or self.latent_dim <= 0
            or self.latent_dim % self.world_size != 0
        ):
            raise ValueError(
                f"latent_dim={self.latent_dim} must be a positive multiple of world_size={self.world_size}"
            )
        self.up_k_local = self.latent_dim // self.world_size
        if self.up_k_local % 64 != 0:
            raise ValueError(
                f"Mistral5FinishCombineKernel requires latent_dim // world_size % 64 == 0, "
                f"got {self.up_k_local} (latent_dim={self.latent_dim}, world_size={self.world_size})"
            )
        if self.hidden_size <= 0 or self.hidden_size % TILE_COLS_128 != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} must be a positive multiple of {TILE_COLS_128}"
            )
        if fuse_shared and (self.shared_inter <= 0 or self.shared_inter % 128 != 0):
            raise ValueError(
                f"Mistral5FinishCombineKernel requires shared_inter % 128 == 0 when fuse_shared=True, "
                f"got {self.shared_inter}"
            )
        self.latent_transport = (
            "bypass" if self.world_size == 1 else str(latent_transport)
        )
        self.mlp_transport = "bypass" if self.world_size == 1 else str(mlp_transport)
        self.fuse_shared = bool(fuse_shared)
        self.absorb_mwr = bool(absorb_mwr)
        self.epilogue_mode = int(epilogue_mode)
        self.store_streams = bool(store_streams)
        self.has_read2 = bool(has_read2)
        self.emit_next_mxfp8 = bool(emit_next_mxfp8)
        self.active_mode = int(active_mode)
        self.num_banks = int(num_banks)
        self.use_pdl = bool(use_pdl)

        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.num_warps = 8
        self.threads = 256
        self.max_rregcount = 80
        self.target_ctas_per_sm = 3

        if self.latent_dim <= 0 or self.latent_dim % TILE_COLS_128 != 0:
            raise ValueError(
                f"latent_dim={self.latent_dim} must be a positive multiple of {TILE_COLS_128}"
            )
        self.num_latent_tiles128 = (
            self.latent_dim // TILE_COLS_128
        )  # 12 <= 16 half-warps!
        if self.num_latent_tiles128 > 16:
            raise ValueError(
                f"Mistral5FinishCombineKernel requires latent_dim // {TILE_COLS_128} <= 16 "
                f"(got {self.num_latent_tiles128} for latent_dim={self.latent_dim})"
            )
        self.num_hidden_tiles128 = self.hidden_size // TILE_COLS_128  # 44
        self.n_up_tasks = self.hidden_size // 32  # 176
        self.up_tiles_per_ar128 = 4
        self.n32_sh1 = self.shared_inter // 32  # 56
        self.sk_sh1 = 3 if self.is_small_m else 2
        self.n32_sh2 = self.hidden_size // 32  # 176 -> 1 single wave!

        self.ep_parts = 4 if self.max_tokens <= 16 else 1
        if self.num_hidden_tiles128 % self.ep_parts != 0:
            raise ValueError(
                f"hidden_size // {TILE_COLS_128} ({self.num_hidden_tiles128}) must be divisible by ep_parts={self.ep_parts}"
            )
        self.ep_tiles_per_part = self.num_hidden_tiles128 // self.ep_parts
        self.ep_cols_per_part = self.ep_tiles_per_part * TILE_COLS_128

        up_smem = (
            4096 if self.is_small_m else (24_576 if self.max_tokens <= 64 else 40_960)
        )
        sh_smem = 36_864 if self.max_tokens <= 64 else 40_960
        ep_smem = (
            self.ep_cols_per_part * (4 if self.has_read2 else 2) + 512
            if self.epilogue_mode == M5_EPILOGUE_WIDE_RES_3STREAM
            else (self.ep_cols_per_part * 2 + 512)
        )
        self.ctrl_offset = align_up(
            max(4_608, self.latent_dim * 2 + 256, up_smem, sh_smem, ep_smem), 128
        )
        self.smem_bytes = align_up(self.ctrl_offset + 128, 256)
        if self.smem_bytes > GB202_MID_M_SMEM_LIMIT:
            raise ValueError(
                f"Mistral5FinishCombineKernel smem {self.smem_bytes} > {GB202_MID_M_SMEM_LIMIT}"
            )
        self.smem_words = self.smem_bytes // 4

    def scratch_layout(self) -> Mistral5FinishScratchLayout:
        return compute_mistral5_finish_scratch_layout(
            max_tokens=self.max_tokens,
            hidden_size=self.hidden_size,
            latent_dim=self.latent_dim,
            shared_inter=self.shared_inter,
            world_size=self.world_size,
            fuse_shared=self.fuse_shared,
            absorb_mwr=self.absorb_mwr,
        )

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        local_latent: cute.Pointer,
        shared_local: cute.Pointer,
        ffn_in: cute.Pointer,
        mixer_local: cute.Pointer,
        streams_or_resid: cute.Pointer,
        valid_or_pos: cute.Pointer,
        routed_norm_w: cute.Pointer,
        up_w: cute.Pointer,
        sh_w1: cute.Pointer,
        sh_w2: cute.Pointer,
        mixer_write_logit: cute.Pointer,
        mixer_retention_logit: cute.Pointer,
        ffn_read_logit: cute.Pointer,
        ffn_norm_w: cute.Pointer,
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
        scratch: cute.Pointer,
        work_scratch: cute.Pointer,
        rows: Int32,
        rank: Int32,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        slot_mode: Int32,
        clamp_scale: Float32,
        max_forget: Float32,
        norm_eps: Float32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            local_latent,
            shared_local,
            ffn_in,
            mixer_local,
            streams_or_resid,
            valid_or_pos,
            routed_norm_w,
            up_w,
            sh_w1,
            sh_w2,
            mixer_write_logit,
            mixer_retention_logit,
            ffn_read_logit,
            ffn_norm_w,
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
            scratch,
            work_scratch,
            rows,
            rank,
            shard_packs,
            region_packs,
            bank_stride_packs,
            ag_off_packs,
            slot_mode,
            clamp_scale,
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
        local_latent: cute.Pointer,
        shared_local: cute.Pointer,
        ffn_in: cute.Pointer,
        mixer_local: cute.Pointer,
        streams_or_resid: cute.Pointer,
        valid_or_pos: cute.Pointer,
        routed_norm_w: cute.Pointer,
        up_w: cute.Pointer,
        sh_w1: cute.Pointer,
        sh_w2: cute.Pointer,
        mixer_write_logit: cute.Pointer,
        mixer_retention_logit: cute.Pointer,
        ffn_read_logit: cute.Pointer,
        ffn_norm_w: cute.Pointer,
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
        scratch: cute.Pointer,
        work_scratch: cute.Pointer,
        rows: Int32,
        rank: Int32,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        slot_mode: Int32,
        clamp_scale: Float32,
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
        unit_in_cta = tid >> Int32(4)  # 0..15 (>= 12 latent tiles!)
        lane_16 = tid & Int32(15)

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
            cute.make_layout((16,)),
        )

        layout = self.scratch_layout()
        sync_base = Int64(scratch.toint())
        work_base = Int64(work_scratch.toint())
        valid_base = Int64(valid_or_pos.toint())
        inv_clamp_scale = Float32(1.0) / clamp_scale

        if tid == Int32(0):
            cur_ep = ld_global_acquire_i32(sync_base + Int64(layout.epoch_word_off))
            smem_flag[0] = cur_ep + Int32(1)
            if const_expr(self.world_size > 1):
                smem_flag[1] = tile_ar_read_epoch_only(signal_ptrs, rank, slot_mode).to(
                    Int32
                )
            else:
                smem_flag[1] = Int32(0)
        cute.arch.sync_threads()
        replay_tag = smem_flag[0]
        gen_u32 = smem_flag[1].to(Uint32)
        region_bytes = region_packs * Int64(16)

        slot_table_0, bank_off_0 = peer_ptrs, Int64(0)
        slot_table_1, bank_off_1 = peer_ptrs, Int64(0)
        if const_expr(self.world_size > 1):
            slot_table_0, bank_off_0 = tile_ar_slot_and_bank_offset(
                peer_ptrs, gen_u32, bank_stride_packs, slot_mode, self.num_banks
            )
            slot_table_1, bank_off_1 = tile_ar_slot_and_bank_offset(
                peer_ptrs,
                gen_u32 + Uint32(1),
                bank_stride_packs,
                slot_mode,
                self.num_banks,
            )

        sync_cnt_ptr = _sptr(scratch, Int32, layout.sync_cnt_off)
        sync_sense_ptr = _sptr(scratch, Int32, layout.sync_sense_off)
        sync_tree_ptr = _sptr(scratch, Int32, layout.sync_tree_off)
        normed_slice_ptr = _sptr(work_scratch, BFloat16, layout.normed_slice_off)
        normed_slice_base = Int64(normed_slice_ptr.toint())
        local_lat_base = Int64(local_latent.toint())
        routed_norm_base = Int64(routed_norm_w.toint())
        col_start_up = rank * Int32(self.up_k_local)
        streams_base = Int64(streams_or_resid.toint())
        sh_inter_ptr = _sptr(work_scratch, BFloat16, layout.sh_inter_off)
        sh_local_ptr = _sptr(work_scratch, BFloat16, layout.sh_local_off)
        sh1_flags_ptr = _sptr(scratch, Int32, layout.sh1_flags_off)
        ffn_src_ptr = (
            _sptr(work_scratch, BFloat16, layout.ffn_in_buf_off)
            if const_expr(self.absorb_mwr)
            else ffn_in
        )
        ffn_src_base = Int64(ffn_src_ptr.toint())

        # Optional Stage S0 (absorb_mwr): mwr (no AR) || early 1-wave Lamport1536 PUSH -> Bar 0
        if const_expr(self.absorb_mwr):
            mwr_sq_base = work_base + Int64(layout.mwr_sq_off)
            mwr_sync_base = sync_base + Int64(layout.mwr_sync_off)
            mixer_local_base = Int64(mixer_local.toint())
            total_mwr = rows * Int32(self.ep_parts)
            if cta < total_mwr:
                row_m = cta // Int32(self.ep_parts)
                part_m = cta - row_m * Int32(self.ep_parts)
                _m5_mixer_write_ffn_read_task(
                    mixer_local_base,
                    streams_base,
                    mixer_write_logit,
                    mixer_retention_logit,
                    ffn_read_logit,
                    ffn_norm_w,
                    ffn_src_base,
                    mwr_sq_base,
                    mwr_sync_base,
                    smem_base,
                    row_m,
                    part_m,
                    rows,
                    replay_tag,
                    valid_base,
                    max_forget,
                    norm_eps,
                    tid,
                    hidden_size=self.hidden_size,
                    num_hidden_tiles128=self.num_hidden_tiles128,
                    ep_parts=self.ep_parts,
                    ep_tiles_per_part=self.ep_tiles_per_part,
                    ep_cols_per_part=self.ep_cols_per_part,
                    num_warps=self.num_warps,
                    threads=self.threads,
                    active_mode=self.active_mode,
                    do_mixer_ar=False,
                    slot_table_m=slot_table_0,
                    region_bytes=region_bytes,
                    shard_packs=shard_packs,
                    bank_off_m=bank_off_0,
                    ag_off_packs=ag_off_packs,
                    rank=rank,
                    world_size=self.world_size,
                    mixer_transport=self.mlp_transport,
                )
            elif cta >= total_mwr:
                if const_expr(self.world_size > 1):
                    rp = cta - total_mwr
                    rp_stride = grid_ctas - total_mwr
                    while rp < rows:
                        if _is_row_active(
                            rp, rows, valid_base, active_mode=self.active_mode
                        ):
                            if unit_in_cta < Int32(self.num_latent_tiles128):
                                col8 = unit_in_cta * Int32(
                                    TILE_COLS_128
                                ) + lane_16 * Int32(8)
                                pidx_l = Int64(rp) * Int64(
                                    self.latent_dim // 8
                                ) + Int64(col8 >> Int32(3))
                                p0, p1, p2, p3 = ld_global_v4_u32(
                                    local_lat_base + pidx_l * Int64(16)
                                )
                                if const_expr(self.latent_transport == "oneshot"):
                                    tile_ar_push_pack_oneshot(
                                        slot_table_0,
                                        region_bytes,
                                        shard_packs,
                                        bank_off_0,
                                        pidx_l,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        rank,
                                        self.world_size,
                                    )
                                else:
                                    tile_ar_push_pack_rs(
                                        slot_table_0,
                                        region_bytes,
                                        shard_packs,
                                        bank_off_0,
                                        pidx_l,
                                        unit_in_cta,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        rank,
                                        self.world_size,
                                    )
                            cute.arch.sync_threads()
                        rp += rp_stride
            _tree_grid_barrier(
                sync_cnt_ptr,
                sync_sense_ptr,
                sync_tree_ptr,
                0,
                replay_tag,
                cta,
                tid,
                grid_ctas,
                slot_stride_bytes=_M5F_BARRIER_STRIDE,
            )

        # Stage S1: sh_w1 (1 single wave on 180/184 CTAs!) || early 1-wave Lamport1536 PUSH!
        if const_expr(not self.absorb_mwr and self.world_size > 1):
            if cta >= grid_ctas - rows:
                rp = grid_ctas - Int32(1) - cta
                if _is_row_active(rp, rows, valid_base, active_mode=self.active_mode):
                    if unit_in_cta < Int32(self.num_latent_tiles128):
                        col8 = unit_in_cta * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                        pidx_l = Int64(rp) * Int64(self.latent_dim // 8) + Int64(
                            col8 >> Int32(3)
                        )
                        p0, p1, p2, p3 = ld_global_v4_u32(
                            local_lat_base + pidx_l * Int64(16)
                        )
                        if const_expr(self.latent_transport == "oneshot"):
                            tile_ar_push_pack_oneshot(
                                slot_table_0,
                                region_bytes,
                                shard_packs,
                                bank_off_0,
                                pidx_l,
                                p0,
                                p1,
                                p2,
                                p3,
                                rank,
                                self.world_size,
                            )
                        else:
                            tile_ar_push_pack_rs(
                                slot_table_0,
                                region_bytes,
                                shard_packs,
                                bank_off_0,
                                pidx_l,
                                unit_in_cta,
                                p0,
                                p1,
                                p2,
                                p3,
                                rank,
                                self.world_size,
                            )
                    cute.arch.sync_threads()

        if const_expr(self.is_small_m) and rows == Int32(1):
            # 112 N16 tasks (8 warps = 2 rows/warp? Even better: 16 rows/CTA -> 224 N8 tasks?
            # Wait: 1792 / 16 = 112 CTAs, 8 warps = 1 row/warp x 2 passes OR 16 half-warps = 1 row/half-warp!
            # 16 half-warps (16 lanes/row, K=5632 -> 44 v4 loads/lane) -> 112 CTAs <= 179 -> 1 SINGLE WAVE!!
            n_s16 = self.shared_inter // 16  # 112!
            w_row_b = Int64(self.hidden_size * 2)
            sh1_w_b = Int64(sh_w1.toint())
            sh_int_b = Int64(sh_inter_ptr.toint())
            s_out16 = cute.make_tensor(
                cute.make_ptr(
                    Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                ),
                cute.make_layout((16,)),
            )
            if cta < Int32(n_s16):
                s0 = cta * Int32(16)
                a0 = _bf16_v8_dot_row1(
                    ffn_src_base,
                    sh1_w_b + Int64(s0 + unit_in_cta) * w_row_b,
                    lane_16,
                    in_features=self.hidden_size,
                    group_lanes=16,
                )
                if lane_16 == Int32(0):
                    s_out16[unit_in_cta] = _clamped_relu2_accurate(
                        a0, clamp_scale, inv_clamp_scale, round_before_square=False
                    )
                cute.arch.sync_threads()
                if tid < Int32(2):
                    off8 = tid * Int32(8)
                    st_global_v4_u32(
                        sh_int_b + Int64(s0 + off8) * Int64(2),
                        pack_f32x2_to_bfloat2(s_out16[off8], s_out16[off8 + Int32(1)]),
                        pack_f32x2_to_bfloat2(
                            s_out16[off8 + Int32(2)], s_out16[off8 + Int32(3)]
                        ),
                        pack_f32x2_to_bfloat2(
                            s_out16[off8 + Int32(4)], s_out16[off8 + Int32(5)]
                        ),
                        pack_f32x2_to_bfloat2(
                            s_out16[off8 + Int32(6)], s_out16[off8 + Int32(7)]
                        ),
                    )
                cute.arch.sync_threads()
        else:
            # M >= 2: 56 N32 x 3 split-K = 168 tasks <= 180 CTAs -> 1 SINGLE WAVE!
            n_sh1_tasks = self.n32_sh1 * self.sk_sh1
            ts1 = cta
            while ts1 < Int32(n_sh1_tasks):
                s_tile = ts1 // Int32(self.sk_sh1)
                s_ks = ts1 - s_tile * Int32(self.sk_sh1)
                _bf16_gemm_n32_cta(
                    ffn_src_ptr,
                    sh_w1,
                    sh_inter_ptr,
                    _sptr(work_scratch, Uint8, 0),
                    _sptr(work_scratch, Float32, layout.sh1_partials_off),
                    sh1_flags_ptr,
                    smem_base,
                    smem_flag,
                    s_tile,
                    s_ks,
                    tid,
                    rows,
                    clamp_scale,
                    inv_clamp_scale,
                    in_features=self.hidden_size,
                    out_features=self.shared_inter,
                    split_k=self.sk_sh1,
                    is_small_m=False,
                    max_tokens=self.max_tokens,
                    epilogue_kind=2,
                )
                ts1 += grid_ctas

        _tree_grid_barrier(
            sync_cnt_ptr,
            sync_sense_ptr,
            sync_tree_ptr,
            1,
            replay_tag,
            cta,
            tid,
            grid_ctas,
            slot_stride_bytes=_M5F_BARRIER_STRIDE,
        )

        # Stage S2: 1-Wave Lamport1536 RECV + routed_norm (CTAs 0..rows-1) OVERLAPPED with 176 N32 sh_w2 (CTAs rows..rows+175)!
        if cta < rows:
            row_a = cta
            row_act = _is_row_active(
                row_a, rows, valid_base, active_mode=self.active_mode
            )
            if not row_act:
                z_col = tid * Int32(8)
                while z_col < Int32(self.up_k_local):
                    st_global_v4_u32(
                        normed_slice_base
                        + (Int64(row_a) * Int64(self.up_k_local) + Int64(z_col))
                        * Int64(2),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    z_col += Int32(256 * 8)
                cute.arch.sync_threads()
            else:
                s_lat_red = smem_base
                s_wsq = cute.make_tensor(
                    cute.make_ptr(
                        Float32,
                        smem_base + Int32(self.latent_dim * 2 + 64),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    cute.make_layout((8,)),
                )
                my_sq = Float32(0.0)
                if unit_in_cta < Int32(self.num_latent_tiles128):
                    col8 = unit_in_cta * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                    pidx_l = Int64(row_a) * Int64(self.latent_dim // 8) + Int64(
                        col8 >> Int32(3)
                    )
                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                        local_lat_base + pidx_l * Int64(16)
                    )
                    r0, r1, r2, r3 = tile_ar_recv_tile128_halfwarp(
                        slot_table_0,
                        region_bytes,
                        shard_packs,
                        bank_off_0,
                        ag_off_packs,
                        row_a,
                        unit_in_cta,
                        lane_16,
                        sw0,
                        sw1,
                        sw2,
                        sw3,
                        num_tiles=self.num_latent_tiles128,
                        rank=rank,
                        world_size=self.world_size,
                        transport=self.latent_transport,
                    )
                    st_shared_v4_u32(s_lat_red + (col8 << Int32(1)), r0, r1, r2, r3)
                    f0, f1 = unpack_bf16x2(r0)
                    f2, f3 = unpack_bf16x2(r1)
                    f4, f5 = unpack_bf16x2(r2)
                    f6, f7 = unpack_bf16x2(r3)
                    my_sq = (
                        f0 * f0
                        + f1 * f1
                        + f2 * f2
                        + f3 * f3
                        + f4 * f4
                        + f5 * f5
                        + f6 * f6
                        + f7 * f7
                    )
                w_sq = _warp_reduce_sum_f32(my_sq)
                if lane == Int32(0):
                    s_wsq[warp] = w_sq
                cute.arch.sync_threads()
                if tid == Int32(0):
                    tot_sq = Float32(0.0)
                    for w in cutlass.range_constexpr(8):
                        tot_sq = tot_sq + s_wsq[w]
                    s_wsq[0] = _rsqrt_exact_f32(
                        _div_rn_f32(tot_sq, Float32(self.latent_dim)) + norm_eps
                    )
                cute.arch.sync_threads()
                inv_rms = s_wsq[0]
                n_vec8 = self.up_k_local // 8
                v_idx = tid
                while v_idx < Int32(n_vec8):
                    local_c8 = v_idx * Int32(8)
                    glob_c8 = col_start_up + local_c8
                    x0, x1, x2, x3 = ld_shared_v4_u32(s_lat_red + (glob_c8 << Int32(1)))
                    w0, w1, w2, w3 = ld_global_v4_u32(
                        routed_norm_base + Int64(glob_c8) * Int64(2)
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
                        normed_slice_base
                        + (Int64(row_a) * Int64(self.up_k_local) + Int64(local_c8))
                        * Int64(2),
                        pack_f32x2_to_bfloat2(xf0 * inv_rms * wf0, xf1 * inv_rms * wf1),
                        pack_f32x2_to_bfloat2(xf2 * inv_rms * wf2, xf3 * inv_rms * wf3),
                        pack_f32x2_to_bfloat2(xf4 * inv_rms * wf4, xf5 * inv_rms * wf5),
                        pack_f32x2_to_bfloat2(xf6 * inv_rms * wf6, xf7 * inv_rms * wf7),
                    )
                    v_idx += Int32(self.threads)
                cute.arch.sync_threads()
        else:
            # 176 N32 sh_w2 tasks across CTAs rows..grid_ctas-1 -> fits in 1 SINGLE WAVE!
            sh2_tile = cta - rows
            sh2_stride = grid_ctas - rows
            while sh2_tile < Int32(self.n32_sh2):
                if rows == Int32(1):
                    _bf16_sh2_row1_n32_cta(
                        sh_inter_ptr,
                        sh_w2,
                        sh_local_ptr,
                        smem_base,
                        sh2_tile,
                        tid,
                        in_features=self.shared_inter,
                        out_features=self.hidden_size,
                    )
                elif const_expr(self.max_tokens <= 8):
                    _bf16_sh2_smallm_n32_cta(
                        sh_inter_ptr,
                        sh_w2,
                        sh_local_ptr,
                        smem_base,
                        sh2_tile,
                        tid,
                        rows,
                        in_features=self.shared_inter,
                        out_features=self.hidden_size,
                    )
                else:
                    _bf16_gemm_n32_cta(
                        sh_inter_ptr,
                        sh_w2,
                        sh_local_ptr,
                        _sptr(work_scratch, Uint8, 0),
                        _sptr(work_scratch, Float32, layout.sh1_partials_off),
                        sh1_flags_ptr,
                        smem_base,
                        smem_flag,
                        sh2_tile,
                        Int32(0),
                        tid,
                        rows,
                        clamp_scale,
                        inv_clamp_scale,
                        in_features=self.shared_inter,
                        out_features=self.hidden_size,
                        split_k=1,
                        is_small_m=False,
                        max_tokens=self.max_tokens,
                        epilogue_kind=0,
                    )
                sh2_tile += sh2_stride

        _tree_grid_barrier(
            sync_cnt_ptr,
            sync_sense_ptr,
            sync_tree_ptr,
            2,
            replay_tag,
            cta,
            tid,
            grid_ctas,
            slot_stride_bytes=_M5F_BARRIER_STRIDE,
        )

        # Stage S3: Zero-barrier 176-CTA N32 up_proj + shared_local + 1-wave AR56 + WideRes!
        combined_local_ptr = _sptr(work_scratch, BFloat16, layout.combined_local_off)
        combined_local_base = Int64(combined_local_ptr.toint())
        p4b_sync_base = sync_base + Int64(layout.p4b_tile_sync_off)
        p4_sync_base = sync_base + Int64(layout.p4_sync_off)
        ep_sq_base = work_base + Int64(layout.ep_sq_off)
        total_ep_tasks = rows * Int32(self.ep_parts)

        if cta < Int32(self.n_up_tasks):
            if const_expr(self.is_small_m):
                if rows == Int32(1):
                    _bf16_up_row1_n32_cta(
                        normed_slice_ptr,
                        up_w,
                        sh_local_ptr,
                        combined_local_ptr,
                        smem_base,
                        cta,
                        tid,
                        rows,
                        in_features=self.up_k_local,
                        out_features=self.hidden_size,
                        slot_table=slot_table_1,
                        region_bytes=region_bytes,
                        shard_packs=shard_packs,
                        bank_off_packs=bank_off_1,
                        rank=rank,
                        world_size=self.world_size,
                        ar_transport=self.mlp_transport,
                        valid_or_pos_base=valid_base,
                        active_mode=self.active_mode,
                    )
                else:
                    _bf16_up_smallm_n32_cta(
                        normed_slice_ptr,
                        up_w,
                        sh_local_ptr,
                        combined_local_ptr,
                        smem_base,
                        cta,
                        tid,
                        rows,
                        in_features=self.up_k_local,
                        out_features=self.hidden_size,
                        max_tokens=self.max_tokens,
                        slot_table=slot_table_1,
                        region_bytes=region_bytes,
                        shard_packs=shard_packs,
                        bank_off_packs=bank_off_1,
                        rank=rank,
                        world_size=self.world_size,
                        ar_transport=self.mlp_transport,
                        valid_or_pos_base=valid_base,
                        active_mode=self.active_mode,
                    )
            else:
                _bf16_up_midm_k64_n32_cta(
                    normed_slice_ptr,
                    up_w,
                    sh_local_ptr,
                    combined_local_ptr,
                    smem_base,
                    cta,
                    tid,
                    rows,
                    in_features=self.up_k_local,
                    out_features=self.hidden_size,
                    max_tokens=self.max_tokens,
                    slot_table=slot_table_1,
                    region_bytes=region_bytes,
                    shard_packs=shard_packs,
                    bank_off_packs=bank_off_1,
                    rank=rank,
                    world_size=self.world_size,
                    ar_transport=self.mlp_transport,
                    valid_or_pos_base=valid_base,
                    active_mode=self.active_mode,
                )
            if const_expr(
                self.epilogue_mode == M5_EPILOGUE_WIDE_RES_3STREAM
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
                    pr += Int32(self.n_up_tasks)
            fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                t_h = cta >> Int32(2)
                tc_addr = p4b_sync_base + Int64(t_h * Int32(128))
                prev_t = _atomic_add_acq_rel_gpu_i32(tc_addr, Int32(1))
                if prev_t == Int32(self.up_tiles_per_ar128 - 1):
                    _st_relaxed_gpu_i32(tc_addr, Int32(0))
                    st_global_release_i32(tc_addr + Int64(4), replay_tag)
        elif cta < Int32(self.n_up_tasks) + total_ep_tasks:
            _m5_finish_epilogue_and_drain(
                cta - Int32(self.n_up_tasks),
                total_ep_tasks,
                total_ep_tasks,
                rows,
                rank,
                replay_tag,
                gen_u32,
                slot_mode,
                tid,
                warp,
                lane,
                smem_base,
                sync_base,
                p4b_sync_base,
                p4_sync_base,
                ep_sq_base,
                combined_local_base,
                streams_base,
                valid_base,
                Int64(out1.toint()),
                Int64(out2.toint()),
                Int64(norm_w1.toint()),
                Int64(norm_w2.toint()),
                write_logit,
                retention_logit,
                read_logit1,
                read_logit2,
                out1_fp8,
                out1_sf_rows,
                out1_sf_mma,
                signal_ptrs,
                slot_table_1,
                region_bytes,
                shard_packs,
                bank_off_1,
                ag_off_packs,
                max_forget,
                norm_eps,
                hidden_size=self.hidden_size,
                num_hidden_tiles128=self.num_hidden_tiles128,
                ep_parts=self.ep_parts,
                ep_tiles_per_part=self.ep_tiles_per_part,
                ep_cols_per_part=self.ep_cols_per_part,
                max_tokens=self.max_tokens,
                epoch_word_off=layout.epoch_word_off,
                world_size=self.world_size,
                mlp_transport=self.mlp_transport,
                epilogue_mode=self.epilogue_mode,
                store_streams=self.store_streams,
                has_read2=self.has_read2,
                emit_next_mxfp8=self.emit_next_mxfp8,
                active_mode=self.active_mode,
                epoch_delta=2,
            )

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class _CompiledMistral5FinishBundle:
    def __init__(
        self,
        compiled,
        kernel,
        layout,
        measured_bpsm,
        *,
        compiled_k1=None,
        k1_kernel=None,
        is_fused_2k=False,
    ):
        self.compiled = compiled
        self.compiled_k1 = compiled_k1
        self.kernel = kernel
        self.k1_kernel = k1_kernel
        self.layout = layout
        self.measured_blocks_per_sm = measured_bpsm
        self.is_fused_2k = is_fused_2k


@program_cache(scope="preparation")
def _compile_mistral5_finish_cubin(
    device_index: int,
    hidden_size: int,
    latent_dim: int,
    shared_inter: int,
    world_size: int,
    max_tokens: int,
    latent_transport: str,
    mlp_transport: str,
    fuse_shared: bool,
    absorb_mwr: bool,
    epilogue_mode: int,
    store_streams: bool,
    has_read2: bool,
    emit_next_mxfp8: bool,
    active_mode: int,
    num_banks: int,
    use_pdl: bool,
) -> _CompiledMistral5FinishBundle:
    def _p(dtype):
        return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16)

    if not fuse_shared:
        k1 = Mistral5LatentArNormKernel(
            latent_dim=latent_dim,
            world_size=world_size,
            latent_transport=latent_transport,
            active_mode=active_mode,
            num_banks=num_banks,
            use_pdl=use_pdl,
        )
        k2 = Mistral5UpAddArWideResKernel(
            hidden_size=hidden_size,
            latent_dim=latent_dim,
            world_size=world_size,
            max_tokens=max_tokens,
            mlp_transport=mlp_transport,
            epilogue_mode=epilogue_mode,
            store_streams=store_streams,
            has_read2=has_read2,
            emit_next_mxfp8=emit_next_mxfp8,
            active_mode=active_mode,
            num_banks=num_banks,
            use_pdl=use_pdl,
        )
        layout = k2.scratch_layout()
        fake_k1 = (
            _p(Int64),
            _p(Int64),
            _p(BFloat16),
            _p(Uint8),
            _p(BFloat16),
            _p(BFloat16),
            Int32(1),
            Int32(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Float32(1e-5),
        )
        fake_k2 = (
            _p(Int64),
            _p(Int64),
            _p(BFloat16),
            _p(BFloat16),
            _p(Uint8),
            _p(BFloat16),
            _p(Float32),
            _p(Float32),
            _p(Float32),
            _p(BFloat16),
            _p(Float32),
            _p(BFloat16),
            _p(BFloat16),
            _p(BFloat16),
            _p(Uint8),
            _p(Uint8),
            _p(Uint8),
            _p(Uint8),
            _p(Uint8),
            Int32(1),
            Int32(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Float32(0.0),
            Float32(1e-5),
            Int32(k2.n_up_tasks + k2.ep_parts),
        )
        key_k1 = (
            latent_dim,
            world_size,
            k1.latent_transport,
            active_mode,
            num_banks,
            use_pdl,
        )
        key_k2 = (
            hidden_size,
            latent_dim,
            world_size,
            max_tokens,
            k2.mlp_transport,
            epilogue_mode,
            store_streams,
            has_read2,
            emit_next_mxfp8,
            active_mode,
            num_banks,
            use_pdl,
            k2.max_rregcount,
            k2.ep_parts,
        )
        with torch.cuda.device(device_index):
            c_k1 = b12x_compile(
                k1,
                *fake_k1,
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.mistral5_latent_ar_norm", 4, key_k1
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k1.max_rregcount}",
            )
            c_k2 = b12x_compile(
                k2,
                *fake_k2,
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.mistral5_up_add_ar_wr", 6, key_k2
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k2.max_rregcount}",
            )
        measured = query_persistent_blocks_per_sm(
            c_k2, threads=k2.threads, dynamic_smem_bytes=0
        )
        bundle = _CompiledMistral5FinishBundle(
            c_k2, k2, layout, measured, compiled_k1=c_k1, k1_kernel=k1
        )
        return attach_programs(bundle, c_k1, c_k2)

    if (
        fuse_shared
        and (not absorb_mwr)
        and max_tokens <= 8
        and (hidden_size % 512 == 0)
        and (shared_inter % 128 == 0)
        and (latent_dim // world_size) % 128 == 0
    ):
        k1 = Mistral5Sh1LatentArNormKernel(
            hidden_size=hidden_size,
            latent_dim=latent_dim,
            shared_inter=shared_inter,
            world_size=world_size,
            max_tokens=max_tokens,
            latent_transport=latent_transport,
            active_mode=active_mode,
            num_banks=num_banks,
            use_pdl=use_pdl,
        )
        k2 = Mistral5FusedSh2UpArWideResKernel(
            hidden_size=hidden_size,
            latent_dim=latent_dim,
            shared_inter=shared_inter,
            world_size=world_size,
            max_tokens=max_tokens,
            mlp_transport=mlp_transport,
            epilogue_mode=epilogue_mode,
            store_streams=store_streams,
            has_read2=has_read2,
            emit_next_mxfp8=emit_next_mxfp8,
            active_mode=active_mode,
            num_banks=num_banks,
            use_pdl=use_pdl,
        )
        layout = k2.scratch_layout()
        fake_k1 = (
            _p(Int64),
            _p(Int64),
            _p(BFloat16),
            _p(BFloat16),
            _p(Uint8),
            _p(BFloat16),
            _p(BFloat16),
            _p(BFloat16),
            _p(BFloat16),
            _p(Float32),
            _p(Int32),
            Int32(1),
            Int32(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Float32(16.0),
            Float32(1e-5),
        )
        fake_k2 = (
            _p(Int64),
            _p(Int64),
            _p(BFloat16),
            _p(Uint8),
            _p(BFloat16),
            _p(BFloat16),
            _p(Float32),
            _p(Float32),
            _p(Float32),
            _p(BFloat16),
            _p(Float32),
            _p(BFloat16),
            _p(BFloat16),
            _p(BFloat16),
            _p(Uint8),
            _p(Uint8),
            _p(Uint8),
            _p(Uint8),
            _p(Uint8),
            Int32(1),
            Int32(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Float32(0.0),
            Float32(1e-5),
            Int32(k2.n_up_tasks + k2.ep_parts),
        )
        key_k1 = (
            hidden_size,
            latent_dim,
            shared_inter,
            world_size,
            max_tokens,
            k1.latent_transport,
            active_mode,
            num_banks,
            use_pdl,
        )
        key_k2 = (
            hidden_size,
            latent_dim,
            shared_inter,
            world_size,
            max_tokens,
            k2.mlp_transport,
            epilogue_mode,
            store_streams,
            has_read2,
            emit_next_mxfp8,
            active_mode,
            num_banks,
            use_pdl,
            k2.max_rregcount,
            k2.ep_parts,
        )
        with torch.cuda.device(device_index):
            c_k1 = b12x_compile(
                k1,
                *fake_k1,
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_sh1_lat_ar_norm", 3, key_k1
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k1.max_rregcount}",
            )
            c_k2 = b12x_compile(
                k2,
                *fake_k2,
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_fused_sh2_up_ar_wr", 3, key_k2
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k2.max_rregcount}",
            )
        measured = query_persistent_blocks_per_sm(
            c_k2, threads=k2.threads, dynamic_smem_bytes=0
        )
        bundle = _CompiledMistral5FinishBundle(
            c_k2, k2, layout, measured, compiled_k1=c_k1, k1_kernel=k1, is_fused_2k=True
        )
        return attach_programs(bundle, c_k1, c_k2)

    kernel = Mistral5FinishCombineKernel(
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        shared_inter=shared_inter,
        world_size=world_size,
        max_tokens=max_tokens,
        latent_transport=latent_transport,
        mlp_transport=mlp_transport,
        fuse_shared=True,
        absorb_mwr=absorb_mwr,
        epilogue_mode=epilogue_mode,
        store_streams=store_streams,
        has_read2=has_read2,
        emit_next_mxfp8=emit_next_mxfp8,
        active_mode=active_mode,
        num_banks=num_banks,
        use_pdl=use_pdl,
    )
    layout = kernel.scratch_layout()
    fake_args = (
        _p(Int64),
        _p(Int64),
        _p(BFloat16),
        _p(BFloat16),
        _p(BFloat16),
        _p(BFloat16),
        _p(BFloat16),
        _p(Uint8),
        _p(BFloat16),
        _p(BFloat16),
        _p(BFloat16),
        _p(BFloat16),
        _p(Float32),
        _p(Float32),
        _p(Float32),
        _p(BFloat16),
        _p(Float32),
        _p(Float32),
        _p(Float32),
        _p(BFloat16),
        _p(Float32),
        _p(BFloat16),
        _p(BFloat16),
        _p(BFloat16),
        _p(Uint8),
        _p(Uint8),
        _p(Uint8),
        _p(Uint8),
        _p(Uint8),
        Int32(1),
        Int32(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Float32(16.0),
        Float32(0.0),
        Float32(1e-5),
        Int32(kernel.n_up_tasks + kernel.ep_parts),
    )
    key = (
        hidden_size,
        latent_dim,
        shared_inter,
        world_size,
        max_tokens,
        kernel.latent_transport,
        kernel.mlp_transport,
        True,
        absorb_mwr,
        epilogue_mode,
        store_streams,
        has_read2,
        emit_next_mxfp8,
        active_mode,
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
                "decode.mistral5_finish_fsh", 5, key
            ),
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={kernel.max_rregcount}",
        )
    measured = query_persistent_blocks_per_sm(
        compiled, threads=kernel.threads, dynamic_smem_bytes=0
    )
    bundle = _CompiledMistral5FinishBundle(compiled, kernel, layout, measured)
    return attach_programs(bundle, compiled)


@program_cache(scope="preparation")
def compile_mistral5_finish_combine_decode(
    device_index: int,
    *,
    hidden_size: int = 5632,
    latent_dim: int = 1536,
    shared_inter: int = 1792,
    world_size: int = 4,
    rank: int = 0,
    max_tokens: int = 16,
    latent_transport: str = "oneshot",
    mlp_transport: str = "oneshot",
    fuse_shared: bool = False,
    absorb_mwr: bool = False,
    epilogue_mode: int = M5_EPILOGUE_WIDE_RES_3STREAM,
    store_streams: bool = True,
    has_read2: bool = True,
    emit_next_mxfp8: bool = False,
    active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
    num_banks: int = LAMPORT_MAX_BANKS,
    use_pdl: bool = True,
):
    if world_size > 1 and num_banks < 3:
        raise ValueError(
            f"compile_mistral5_finish_combine_decode requires num_banks >= 3 for TP>1, got {num_banks}"
        )
    bundle = _compile_mistral5_finish_cubin(
        device_index=device_index,
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        shared_inter=shared_inter,
        world_size=world_size,
        max_tokens=max_tokens,
        latent_transport=latent_transport,
        mlp_transport=mlp_transport,
        fuse_shared=fuse_shared,
        absorb_mwr=absorb_mwr,
        epilogue_mode=epilogue_mode,
        store_streams=store_streams,
        has_read2=has_read2,
        emit_next_mxfp8=emit_next_mxfp8,
        active_mode=active_mode,
        num_banks=num_banks,
        use_pdl=use_pdl,
    )
    kernel = bundle.kernel
    layout = bundle.layout
    compiled = bundle.compiled
    compiled_k1 = bundle.compiled_k1
    is_fused_2k = bundle.is_fused_2k
    dev = torch.device("cuda", device_index)
    ep_cap_ctas = 64

    def _resolve_bpsm() -> int:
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
                f"{type(kernel).__name__} reported 0 active blocks/SM; refusing persistent launch"
            )
        return (
            max(1, min(kernel.target_ctas_per_sm, int(measured_bpsm)))
            if (measured_bpsm is not None and measured_bpsm > 0)
            else 1
        )

    def run(
        *,
        local_latent: torch.Tensor,
        routed_norm_w: torch.Tensor,
        up_w: torch.Tensor,
        out1: torch.Tensor,
        scratch: torch.Tensor,
        shared_local: torch.Tensor | None = None,
        ffn_in: torch.Tensor | None = None,
        mixer_local: torch.Tensor | None = None,
        streams_or_resid: torch.Tensor | None = None,
        valid_or_pos: torch.Tensor | None = None,
        sh_w1: torch.Tensor | None = None,
        sh_w2: torch.Tensor | None = None,
        mixer_write_logit: torch.Tensor | None = None,
        mixer_retention_logit: torch.Tensor | None = None,
        ffn_read_logit: torch.Tensor | None = None,
        ffn_norm_w: torch.Tensor | None = None,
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
        clamp_scale: float = 16.0,
        max_forget: float = 0.0,
        norm_eps: float = 1e-5,
        stream: int | None = None,
    ) -> None:
        rows = int(local_latent.shape[0])
        if rows < 1 or rows > kernel.max_tokens:
            raise ValueError(f"rows={rows} outside [1, {kernel.max_tokens}]")
        if (
            not local_latent.is_contiguous()
            or local_latent.dtype != torch.bfloat16
            or local_latent.ndim != 2
            or int(local_latent.shape[1]) != kernel.latent_dim
        ):
            raise ValueError(
                f"local_latent must be contiguous bfloat16 [rows, {kernel.latent_dim}], "
                f"got {local_latent.dtype} {tuple(local_latent.shape)}"
            )
        if (
            not routed_norm_w.is_contiguous()
            or routed_norm_w.dtype != torch.bfloat16
            or int(routed_norm_w.numel()) != kernel.latent_dim
        ):
            raise ValueError(
                f"routed_norm_w must be contiguous bfloat16 with {kernel.latent_dim} elements"
            )
        if (
            not up_w.is_contiguous()
            or up_w.dtype != torch.bfloat16
            or up_w.ndim != 2
            or tuple(int(s) for s in up_w.shape)
            != (kernel.hidden_size, kernel.up_k_local)
        ):
            raise ValueError(
                f"up_w must be contiguous bfloat16 ({kernel.hidden_size}, {kernel.up_k_local}), "
                f"got {up_w.dtype} {tuple(up_w.shape)}"
            )
        if (
            not out1.is_contiguous()
            or out1.dtype != torch.bfloat16
            or out1.ndim != 2
            or int(out1.shape[0]) < rows
            or int(out1.shape[1]) != kernel.hidden_size
        ):
            raise ValueError(
                f"out1 must be contiguous bfloat16 [>= {rows}, {kernel.hidden_size}], "
                f"got {out1.dtype} {tuple(out1.shape)}"
            )

        is_fused_shared = (compiled_k1 is None) or is_fused_2k
        is_absorb_mwr = bool(getattr(kernel, "absorb_mwr", False))
        shared_inter_eff = int(getattr(kernel, "shared_inter", shared_inter))
        if is_fused_shared:
            if sh_w1 is None or sh_w2 is None:
                raise ValueError("fuse_shared=True requires sh_w1 and sh_w2")
            if (
                not sh_w1.is_contiguous()
                or sh_w1.dtype != torch.bfloat16
                or sh_w1.ndim != 2
                or tuple(int(s) for s in sh_w1.shape)
                != (shared_inter_eff, kernel.hidden_size)
            ):
                raise ValueError(
                    f"sh_w1 must be contiguous bfloat16 ({shared_inter_eff}, {kernel.hidden_size})"
                )
            if (
                not sh_w2.is_contiguous()
                or sh_w2.dtype != torch.bfloat16
                or sh_w2.ndim != 2
                or tuple(int(s) for s in sh_w2.shape)
                != (kernel.hidden_size, shared_inter_eff)
            ):
                raise ValueError(
                    f"sh_w2 must be contiguous bfloat16 ({kernel.hidden_size}, {shared_inter_eff})"
                )
            if is_absorb_mwr:
                if (
                    mixer_local is None
                    or streams_or_resid is None
                    or mixer_write_logit is None
                    or mixer_retention_logit is None
                    or ffn_read_logit is None
                    or ffn_norm_w is None
                ):
                    raise ValueError(
                        "absorb_mwr=True requires mixer_local, streams_or_resid, "
                        "mixer_write_logit, mixer_retention_logit, ffn_read_logit, and ffn_norm_w"
                    )
                if (
                    not mixer_local.is_contiguous()
                    or mixer_local.dtype != torch.bfloat16
                    or mixer_local.ndim != 2
                    or int(mixer_local.shape[0]) < rows
                    or int(mixer_local.shape[1]) != kernel.hidden_size
                ):
                    raise ValueError(
                        f"mixer_local must be contiguous bfloat16 [>= {rows}, {kernel.hidden_size}]"
                    )
                if (
                    not streams_or_resid.is_contiguous()
                    or streams_or_resid.dtype != torch.bfloat16
                    or int(streams_or_resid.numel()) < rows * 3 * kernel.hidden_size
                ):
                    raise ValueError(
                        f"streams_or_resid must be contiguous bfloat16 with >= {rows * 3 * kernel.hidden_size} elements"
                    )
                for _lname, _lt in (
                    ("mixer_write_logit", mixer_write_logit),
                    ("mixer_retention_logit", mixer_retention_logit),
                    ("ffn_read_logit", ffn_read_logit),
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
                    not ffn_norm_w.is_contiguous()
                    or ffn_norm_w.dtype != torch.bfloat16
                    or int(ffn_norm_w.numel()) != kernel.hidden_size
                ):
                    raise ValueError(
                        f"ffn_norm_w must be contiguous bfloat16 with {kernel.hidden_size} elements"
                    )
            else:
                if ffn_in is None:
                    raise ValueError(
                        "ffn_in is required when fuse_shared=True and absorb_mwr=False"
                    )
                if (
                    not ffn_in.is_contiguous()
                    or ffn_in.dtype != torch.bfloat16
                    or ffn_in.ndim != 2
                    or int(ffn_in.shape[0]) < rows
                    or int(ffn_in.shape[1]) != kernel.hidden_size
                ):
                    raise ValueError(
                        f"ffn_in must be contiguous bfloat16 [>= {rows}, {kernel.hidden_size}]"
                    )
        else:
            if shared_local is None:
                raise ValueError("shared_local is required when fuse_shared=False")
            if (
                not shared_local.is_contiguous()
                or shared_local.dtype != torch.bfloat16
                or shared_local.ndim != 2
                or int(shared_local.shape[0]) < rows
                or int(shared_local.shape[1]) != kernel.hidden_size
            ):
                raise ValueError(
                    f"shared_local must be contiguous bfloat16 [>= {rows}, {kernel.hidden_size}]"
                )

        if kernel.active_mode != M5_ACTIVE_ALL:
            if valid_or_pos is None:
                raise ValueError(
                    "valid_or_pos is required when active_mode != M5_ACTIVE_ALL"
                )
            exp_v_dtype = (
                torch.int32
                if kernel.active_mode == M5_ACTIVE_VALID_TOKENS_I32
                else torch.int64
            )
            min_v_elems = rows if kernel.active_mode == M5_ACTIVE_POSITIONS_I64 else 1
            if (
                not valid_or_pos.is_contiguous()
                or valid_or_pos.dtype != exp_v_dtype
                or int(valid_or_pos.numel()) < min_v_elems
            ):
                raise ValueError(
                    f"valid_or_pos must be contiguous {exp_v_dtype} with >= {min_v_elems} elements"
                )

        if kernel.epilogue_mode == M5_EPILOGUE_MTP_1STREAM:
            if streams_or_resid is None or norm_w1 is None:
                raise ValueError(
                    "M5_EPILOGUE_MTP_1STREAM requires streams_or_resid and norm_w1"
                )
            if (
                not streams_or_resid.is_contiguous()
                or streams_or_resid.dtype != torch.bfloat16
                or streams_or_resid.ndim != 2
                or int(streams_or_resid.shape[0]) < rows
                or int(streams_or_resid.shape[1]) != kernel.hidden_size
            ):
                raise ValueError(
                    f"streams_or_resid must be contiguous bfloat16 [>= {rows}, {kernel.hidden_size}]"
                )
            if (
                not norm_w1.is_contiguous()
                or norm_w1.dtype != torch.bfloat16
                or int(norm_w1.numel()) != kernel.hidden_size
            ):
                raise ValueError(
                    f"norm_w1 must be contiguous bfloat16 with {kernel.hidden_size} elements"
                )
        elif kernel.epilogue_mode == M5_EPILOGUE_WIDE_RES_3STREAM:
            if (
                streams_or_resid is None
                or write_logit is None
                or retention_logit is None
                or read_logit1 is None
                or norm_w1 is None
            ):
                raise ValueError(
                    "M5_EPILOGUE_WIDE_RES_3STREAM requires streams_or_resid, "
                    "write_logit, retention_logit, read_logit1, and norm_w1"
                )
            if (
                not streams_or_resid.is_contiguous()
                or streams_or_resid.dtype != torch.bfloat16
                or int(streams_or_resid.numel()) < rows * 3 * kernel.hidden_size
            ):
                raise ValueError(
                    f"streams_or_resid must be contiguous bfloat16 with >= {rows * 3 * kernel.hidden_size} elements"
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
            lat_tr = (
                bundle.k1_kernel.latent_transport
                if bundle.k1_kernel is not None
                else getattr(kernel, "latent_transport", latent_transport)
            )
            two_shot_any = lat_tr == "rsag" or kernel.mlp_transport == "rsag"
            rs_p = ((rows * (kernel.hidden_size // 8) + 31) // 32) * 32
            bank_p = rs_p * (2 if two_shot_any else 1)
            if int(bank_stride_packs) < bank_p or (
                kernel.num_banks * int(bank_stride_packs) > int(shard_packs)
            ):
                raise ValueError(
                    f"Tile-AR bank geometry out of bounds: num_banks={kernel.num_banks} "
                    f"* bank_stride_packs={bank_stride_packs} > shard_packs={shard_packs} "
                    f"(required bank_p={bank_p})"
                )
            if two_shot_any and not (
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
        target_dev = local_latent.device if local_latent.device.type == "cuda" else dev
        eff_stream = stream
        if eff_stream is None and torch.cuda.is_initialized():
            eff_stream = torch.cuda.current_stream(target_dev)
        bpsm = _resolve_bpsm()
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

        if compiled_k1 is not None:
            wb_ptr = work_addr
            sb_ptr = int(scratch.data_ptr())
            n_ep_ctas = min(rows * kernel.ep_parts, ep_cap_ctas)
            grid_ctas = kernel.n_up_tasks + n_ep_ctas
            require_min_compute_sms(
                (grid_ctas + bpsm - 1) // bpsm,
                device=target_dev,
                stream=eff_stream,
                owner=type(kernel).__name__,
            )
            if is_fused_2k:
                # Zero-barrier 2-kernel PDL Fused-Shared (K1: 448-CTA sh_w1 || Lamport1536 -> K2: fused sh_w2+up+AR56+WR)
                with cuda_device_context(target_dev):
                    run_compiled(
                        compiled_k1,
                        (
                            make_ptr(
                                Int64, pt_addr, cute.AddressSpace.gmem, assumed_align=16
                            ),
                            make_ptr(
                                Int64, sg_addr, cute.AddressSpace.gmem, assumed_align=16
                            ),
                            _p(local_latent, BFloat16),
                            _p(ffn_in, BFloat16),
                            _p(valid_or_pos, Uint8),
                            _p(routed_norm_w, BFloat16),
                            _p(sh_w1, BFloat16),
                            make_ptr(
                                BFloat16,
                                wb_ptr + layout.normed_slice_off,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            make_ptr(
                                BFloat16,
                                wb_ptr + layout.sh_inter_off,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            make_ptr(
                                Float32,
                                wb_ptr + layout.sh1_partials_off,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            make_ptr(
                                Int32,
                                sb_ptr + layout.sh1_flags_off,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            Int32(rows),
                            Int32(rank),
                            Int64(shard_packs),
                            Int64(region_packs),
                            Int64(bank_stride_packs),
                            Int64(ag_off_packs),
                            Int32(slot_mode),
                            Float32(clamp_scale),
                            Float32(norm_eps),
                            cu_stream,
                        ),
                    )
                    run_compiled(
                        compiled,
                        (
                            make_ptr(
                                Int64, pt_addr, cute.AddressSpace.gmem, assumed_align=16
                            ),
                            make_ptr(
                                Int64, sg_addr, cute.AddressSpace.gmem, assumed_align=16
                            ),
                            _p(streams_or_resid, BFloat16),
                            _p(valid_or_pos, Uint8),
                            _p(up_w, BFloat16),
                            _p(sh_w2, BFloat16),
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
                            _p(scratch, Uint8),
                            make_ptr(
                                Uint8,
                                work_addr,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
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
                return
            # Zero-barrier 2-kernel PDL path (K1: Lamport1536+norm [delta=0] -> K2: up+AR56+WR [delta=2])
            normed_slice_addr = wb_ptr + layout.normed_slice_off
            with cuda_device_context(target_dev):
                run_compiled(
                    compiled_k1,
                    (
                        make_ptr(
                            Int64, pt_addr, cute.AddressSpace.gmem, assumed_align=16
                        ),
                        make_ptr(
                            Int64, sg_addr, cute.AddressSpace.gmem, assumed_align=16
                        ),
                        _p(local_latent, BFloat16),
                        _p(valid_or_pos, Uint8),
                        _p(routed_norm_w, BFloat16),
                        make_ptr(
                            BFloat16,
                            normed_slice_addr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        Int32(rows),
                        Int32(rank),
                        Int64(shard_packs),
                        Int64(region_packs),
                        Int64(bank_stride_packs),
                        Int64(ag_off_packs),
                        Int32(slot_mode),
                        Float32(norm_eps),
                        cu_stream,
                    ),
                )
                run_compiled(
                    compiled,
                    (
                        make_ptr(
                            Int64, pt_addr, cute.AddressSpace.gmem, assumed_align=16
                        ),
                        make_ptr(
                            Int64, sg_addr, cute.AddressSpace.gmem, assumed_align=16
                        ),
                        _p(shared_local, BFloat16),
                        _p(streams_or_resid, BFloat16),
                        _p(valid_or_pos, Uint8),
                        _p(up_w, BFloat16),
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
            return

        need_ctas = kernel.n_up_tasks + rows * kernel.ep_parts
        require_min_compute_sms(
            (need_ctas + bpsm - 1) // bpsm,
            device=target_dev,
            stream=eff_stream,
            owner="Mistral5FinishCombineKernel",
        )
        with cuda_device_context(target_dev):
            run_compiled(
                compiled,
                (
                    make_ptr(Int64, pt_addr, cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(Int64, sg_addr, cute.AddressSpace.gmem, assumed_align=16),
                    _p(local_latent, BFloat16),
                    _p(shared_local, BFloat16),
                    _p(ffn_in, BFloat16),
                    _p(mixer_local, BFloat16),
                    _p(streams_or_resid, BFloat16),
                    _p(valid_or_pos, Uint8),
                    _p(routed_norm_w, BFloat16),
                    _p(up_w, BFloat16),
                    _p(sh_w1, BFloat16),
                    _p(sh_w2, BFloat16),
                    _p(mixer_write_logit, Float32),
                    _p(mixer_retention_logit, Float32),
                    _p(ffn_read_logit, Float32),
                    _p(ffn_norm_w, BFloat16),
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
                    Float32(clamp_scale),
                    Float32(max_forget),
                    Float32(norm_eps),
                    Int32(need_ctas),
                    cu_stream,
                ),
            )

    run.kernel = kernel
    run.layout = layout
    run.measured_blocks_per_sm = bundle.measured_blocks_per_sm
    return (
        attach_programs(run, compiled)
        if compiled_k1 is None
        else attach_programs(run, compiled_k1, compiled)
    )
