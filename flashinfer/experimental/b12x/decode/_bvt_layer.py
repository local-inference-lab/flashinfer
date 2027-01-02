# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-launch SM120 persistent post-attention BVT HYB-E4M3 decode megakernel.

Fuses the entire DeepSeek-V4.1 post-attention decode layer into ONE persistent
cooperative-free SM120 megakernel launch for ``bvt_pair_e4m3_v1`` (``hyb_n32k64``):

- **Immortal 8,192 B ``P1_8K_D2`` LUT**: pinned in SMEM for the entire routed MoE
  lifetime (SmallM: ``[work_payload .. work_payload+8192)`` loaded once at startup;
  MidM: ``[34,048 .. 42,240)`` loaded once at Phase 3 entry) — zero reloads across
  all FC1 & 20-tile FC2 tasks.
- **In-register Phase-1 ``RMSNorm -> H128 + K32_PERM -> MXFP8``**: zero SMEM,
  zero GMEM round-trip, eliminating ``Bvt32PrepAMxfp8Kernel`` completely.
- **Dual-occupancy GB202 contracts**:
  * ``SmallM (1 <= max_tokens <= 16)``: ``3 CTAs/SM x 128 thr @ <= 168 regs``,
    ``SMEM <= 32,768 B`` (24,832 B @ H=5120). Hybrid FC1/FC2 dispatches
    ``g_cnt == 1`` 1-row streamed ``HFMA2`` + ``2^-5`` overflow-free Direct-Dot,
    ``g_cnt == 2`` Dual-Row Direct-Dot (2.0x weight & LUT reuse across 2 tokens),
    and ``g_cnt >= 3`` 4W-QMMA (``m16n8k32``) with ``k128+1`` weight prefetch.
  * ``MidM (17 <= max_tokens <= 128)``: ``2 CTAs/SM x 256 thr @ <= 128 regs``,
    ``SMEM <= 49,152 B`` (43,520 B @ H=5120). 8W-QMMA FC1 (Gate W0..3 || Up W4..7)
    and 8W-QMMA ``N256`` full-tile FC2 with 3-stage ``cp.async`` activation staging and zero-spill register budget.
- **Unified FP32 SwiGLU -> ``H128/H64`` -> ``K32_PERM`` -> MXFP8**: handles both
  TP=2 (``I_local = 1152``) and TP=4 tail-64 (``I_local = 576`` via ``b3_had64_warp4``
  on the final 64 columns), zero FP16 65,504 clipping, and zero redundant H128 in FC2.
- **Tile-outer FC2 || Overlapped Tile MLP-AR || Post-FFN mHC || EndNorm**: hides
  95% (19/20 tiles) of Combine + P2P AllReduce + mHC behind FC2, with
  ``nanosleep.u32 64`` spin-wait relief for Max-Q 325W power budgets.

Attribution:
- Derek Yates / Eidonix: BVT codec & ``bvt_pair_e4m3_v1`` (``HYB-E4M3`` ``P1_8K_D2``,
  ``hyb_n32k64``, ``hash_msb_d2``, ``inter % 64 == 0`` tail-64).
- Brandon M. Music: ``b12x`` SM120 architecture, ``TrellisMXP8`` contracts, and
  ``b12x.preparation`` planning/tuning infrastructure.
- Jeremy Blankenship: ``BVT_TUNING``, ``k128+1`` weight prefetch, bank-conflict-free
  epilogue swizzles, and ``accessPolicyWindow`` L2 persistence.
- Peter Charles Seelman: multi-CTA route zeroing and decode verification contributions.
- Martin Vit: Pure-CuTeDSL SM120 BVT v3.2/v3.3/v4 kernels, Wave 3.2 ``HYB-E4M3``
  optimizations, and persistent post-attention decode megakernel architecture.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import (
    BFloat16,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    const_expr,
)
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import ld_shared_u32, st_shared_u32
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_cg_i32 as _ld_global_cg_i32,
    ld_global_u8,
    ld_global_u32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.sync import (
    fence_acq_rel_gpu,
    ld_global_acquire_i32,
    st_global_release_i32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import ScratchBufferSpec, scratch_buffer_spec
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.utils.device import (
    cuda_device_context,
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    get_active_sm_count,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import unpack_bf16x2
from b12x.moe._fused_router_topk import (
    _atomic_add_acq_rel_gpu_i32,
    _st_relaxed_gpu_i32,
    _warp_reduce_sum_f32,
)
from b12x.moe._shared.p8.bvt32.ops import (
    b3_cp_async_16b_cg,
    b3_cp_async_16b_cg_zfill0,
    b3_cp_async_commit,
    b3_cp_async_wait,
    b3_f32x4_to_e4m3x4,
    b3_fabs_f32,
    b3_fmax_f32,
    b3_had128_or_64_warp4,
    b3_had128_warp4,
    b3_k32_perm_warp4,
    b3_ld_nc_f16_as_f32,
    b3_ld_nc_i64,
    b3_ld_nc_u8,
    b3_ld_shared_f32,
    b3_ld_shared_i32,
    b3_ld_shared_u8,
    b3_ld_shared_u32,
    b3_ld_shared_v2_u32,
    b3_ld_shared_v4_f32,
    b3_ldmatrix_x4,
    b3_pow2_ceil_ue8m0,
    b3_shfl_xor_f32,
    b3_st_global_u8,
    b3_st_global_u32,
    b3_st_global_v2_f32,
    b3_st_global_v2_u32,
    b3_st_shared_f32,
    b3_st_shared_u8,
    b3_st_shared_u32,
    b3_st_shared_v2_f32,
)
from b12x.moe._shared.p8.bvt.ops import (
    N32K64_DEFAULT_SBITS_PACKED,
    N32K64_RATE_KSTEP,
    N32K64_RATE_SB_BYTES,
    N32K64_RATE_SBITS_FLAGSHIP,
    _extract_n32k64_win,
    _p8k_sb_bytes_dyn,
    b3_act_gated,
    b33_e4m3x2x4_dot_h2x4_f32,
    b33_e4m3x8_to_h2x4_unscaled,
    b33_fma_f32,
    b33_hyb_d2_decode_u16,
    b33_hyb_octant_decode_u16,
    b33_mma_4x_e4m3_sfb127,
    b33_mma_4x_e4m3_sfb_u32,
    b33_st_shared_v4_u32,
    b33_ue8m0_to_f32,
    bvt_dot_n32k64_h2x4_ni,
    bvt_halo_n32k64_const,
    bvt_ldg_n32k64_raw,
    bvt_load_codebook_smem_v4_n,
    bvt_load_n32k64_const,
    bvt_unpack_n32k64_qmma_ni,
    n32k64_win_bits,
    pack_n32k64_rate_sbits,
    unpack_n32k64_rate_sbits,
)

from ._args import (
    BVT_ARG_AG_OFF_PACKS,
    BVT_ARG_ATTN_BIAS,
    BVT_ARG_ATTN_COMB_IN,
    BVT_ARG_ATTN_FN,
    BVT_ARG_ATTN_OUT,
    BVT_ARG_ATTN_POST_IN,
    BVT_ARG_ATTN_PRE_IN,
    BVT_ARG_ATTN_SCALE,
    BVT_ARG_BANK_STRIDE_PACKS,
    BVT_ARG_CORR_BIAS,
    BVT_ARG_COS_SIN,
    BVT_ARG_COS_SIN_STRIDE,
    BVT_ARG_FFN_BIAS,
    BVT_ARG_FFN_COMB_IN,
    BVT_ARG_FFN_FN,
    BVT_ARG_FFN_NORM_W,
    BVT_ARG_FFN_POST_IN,
    BVT_ARG_FFN_SCALE,
    BVT_ARG_HEAD_HIDDEN,
    BVT_ARG_IMG_BIAS,
    BVT_ARG_IMG_MASK,
    BVT_ARG_LUT_U16,
    BVT_ARG_NEXT_NORM_W,
    BVT_ARG_NEXT_PRE_MIX,
    BVT_ARG_NEXT_Y_FP8,
    BVT_ARG_NEXT_Y_NORM,
    BVT_ARG_NEXT_Y_SF_MMA,
    BVT_ARG_NEXT_Y_SF_ROWS,
    BVT_ARG_NUM_PTRS,
    BVT_ARG_NUM_SCALARS,
    BVT_ARG_NUM_VALID,
    BVT_ARG_PEER_PTRS,
    BVT_ARG_POSITIONS,
    BVT_ARG_REGION_PACKS,
    BVT_ARG_RESID_IN,
    BVT_ARG_RESID_OUT,
    BVT_ARG_ROUTER_W,
    BVT_ARG_SHARD_PACKS,
    BVT_ARG_SH_DOWN_S,
    BVT_ARG_SH_DOWN_W,
    BVT_ARG_SH_GU_S,
    BVT_ARG_SH_GU_W,
    BVT_ARG_SIGNAL_PTRS,
    BVT_ARG_STREAM_MEAN,
    BVT_ARG_TOKEN_SCALE,
    BVT_ARG_W1_CODES,
    BVT_ARG_W1_OFFSETS,
    BVT_ARG_W1_RATES,
    BVT_ARG_W1_SCALES,
    BVT_ARG_W2_CODES,
    BVT_ARG_W2_LUT_U16,
    BVT_ARG_W2_OFFSETS,
    BVT_ARG_W2_RATES,
    BVT_ARG_W2_SCALES,
    BVT_ARG_WO_A_S,
    BVT_ARG_WO_A_W,
    BVT_ARG_WO_B_S,
    BVT_ARG_WO_B_W,
    load_arg_i64,
    load_arg_ptr,
)
from ._mhc_norm import (
    EPILOGUE_COLLAPSE_FINAL_NORM,
    EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    EPILOGUE_POST_ONLY,
    MHC_PARTIAL_STRIDE,
    VALID_EPILOGUE_MODES,
    _atomic_add_release_gpu_i32,
    _fence_release_gpu,
    bvt_h128_k32perm_mxfp8_warp8,
    mhc_background_fn_sinkhorn_cta,
    mhc_post_update_contract_tile_warp,
    rmsnorm_bvt_mxfp8_tile_warp,
    rmsnorm_mxfp8_tile_warp,
)
from ._midm_ops import (
    router_midm_smem_x_n16_cta,
    wo_a_inv_rope_quant_mxfp8_cta,
    wo_a_midm_mxfp8_cta,
)
from ._tile_ar import (
    LAMPORT_NUM_BANKS,
    TILE_COLS,
    TILE_PACKS,
    encode_slot_mode,
    resolve_and_validate_tile_ar_config,
    tile_ar_advance_epoch_direct,
    tile_ar_advance_epoch_epilogue,
    tile_ar_push_pack_oneshot,
    tile_ar_push_pack_rs,
    tile_ar_read_and_advance_epoch,
    tile_ar_read_epoch_only,
    tile_ar_recv_tile_warp,
    tile_ar_slot_and_bank_offset,
    validate_decode_geometry,
    validate_tile_ar_ipc_params,
)
from ._w4a8_layer import (
    GB202_MID_M_MAX_REGS,
    GB202_MID_M_MAX_TOKENS,
    GB202_MID_M_SMEM_LIMIT,
    GB202_SMALL_M_MAX_REGS,
    GB202_SMALL_M_MAX_TOKENS,
    GB202_SMALL_M_SMEM_LIMIT,
    _NUM_PERSISTENT_BARRIERS,
    _atomic_add_relaxed_gpu_i32,
    _flat,
    _fn_ctas_for_hidden,
    _persistent_grid_barrier,
    _producer_barrier,
    _router_split_k,
    _sh_fc1_split_k,
    _shared_expert_down_midm_smem_cta,
    _shared_expert_down_n64_cta,
    _shared_expert_down_n64_mxfp8_cta,
    _shared_expert_fc1_mxfp8_n32_midm_cta,
    _shared_expert_fc1_mxfp8_n32_smallm_cta,
    _shared_expert_fc1_mxfp8_smallm_cta,
    _shared_expert_fc1_mxfp8_smem_cta,
    _spin_wait_eq_i32,
    _sptr,
    _wo_a_split_k,
    query_persistent_blocks_per_sm,
)
from ._wo_router import (
    _ctz_u32,
    _quant_bf16x8_to_mxfp8_4lane,
    _store_mxfp8_n32_4lane,
    _transpose_4x4_quad_u32,
    _warp_pack_m16n8_bf16_row,
    route_dedup_o1_publish_cta,
    route_dedup_registers_warp,
    route_dedup_registers_warp64,
    route_lpt_sort_smem_cta,
    router_fast_gemv_topk_cta,
    router_gemv_topk_cta,
    router_midm_smem_cta,
    router_topk_4warp_single_row_cta,
    router_topk_multiwarp_row_cta,
    router_topk_single_row_warp,
    wo_a_midm_smem_cta,
    wo_a_smallm_n32_cta,
    wo_a_tile_cta,
    wo_b_midm_smem_cta,
    wo_b_midm_smem_x_cta,
    wo_b_smallm_mxfp8_cta,
    wo_b_smallm_reg_mxfp8_cta,
    wo_b_tile_cta,
)

_BVT_N32K64_RATE_K_STEP = (3, 4, 5, 6, 7, 8)
_BVT_HYB_SIGN_XOR_MODES = frozenset({"hash_msb_d2", "pair_msb_swap"})
_BVT_FC1_SPLITK_BUF_SLOTS = 640
_BVT_LUT_BYTES = 8192
# Rollover threshold for the signed 32-bit local epoch counter (keeps cur_epoch in
# [1, 0x7FFFFFFE], never negative and never 0, and cooperatively zeroes sync_bytes on wrap).
_LOCAL_EPOCH_ROLLOVER = 0x7FFFFFFE
# Non-zero positive 24-bit ready-tile epoch tag: bit 22 always set (0x00400000..0x007FFFFF),
# so ((ep24 << 8) | tile_t) stays positive and can never collide with cleared 0x00000000 slots.
_READY_TILE_EPOCH_MASK = 0x003FFFFF
_READY_TILE_EPOCH_TAG = 0x00400000


# ---------------------------------------------------------------------------
# Max-Q 325W Power-Relief Spin-Wait Helpers (nanosleep.u32 64)
# ---------------------------------------------------------------------------


@dsl_user_op
def _spin_wait_eq_i32_bvt(addr: Int64, expected: Int32, *, loc=None, ip=None) -> None:
    """Spin-wait with ``nanosleep.u32 64`` to spare Max-Q 325W power/clock budget."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(expected).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred wait_p;
            .reg .s32 seen;
        bvt_spin_eq:
            ld.global.cg.s32 seen, [$0];
            setp.ne.s32 wait_p, seen, $1;
            @wait_p nanosleep.u32 64;
            @wait_p bra bvt_spin_eq;
            ld.global.acquire.gpu.s32 seen, [$0];
        }
        """,
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _spin_wait_ready_tile_u32_bvt(
    addr: Int64, expected_epoch: Int32, *, loc=None, ip=None
) -> Int32:
    """Spin on ready-tile slot (ep24 << 8) | tile_t (ep24 != 0) with ``nanosleep.u32 64``."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(expected_epoch).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred wait_p;
                .reg .u32 seen;
                .reg .u32 ep;
            bvt_spin_rtile:
                ld.global.cg.u32 seen, [$1];
                shr.u32 ep, seen, 8;
                setp.ne.u32 wait_p, ep, $2;
                @wait_p nanosleep.u32 64;
                @wait_p bra bvt_spin_rtile;
                ld.global.acquire.gpu.u32 seen, [$1];
                and.b32 $0, seen, 255;
            }
            """,
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# BVT hyb_n32k64 Compute Primitives (1-Row, Dual-Row, 4W-QMMA, 8W-QMMA)
# ---------------------------------------------------------------------------


@cute.jit
def _bvt_unpack_n32k64_4pairs_ni(
    sl,
    s_lut: Uint32,
    ni: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    base_bit: cutlass.Constexpr[int] = 0,
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "hash_msb_d2",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
):
    """Unpack 4 E4M3x2 pairs (8 weights) for row ni ONCE from immortal SMEM LUT."""
    win_bits = n32k64_win_bits(int(rate), int(rate_s_bits_packed))
    win_mask = (1 << win_bits) - 1
    p0_idx = int(ni) * 4
    w0 = _extract_n32k64_win(sl, p0_idx + 0, rate, base_bit, rate_s_bits_packed)
    w1 = _extract_n32k64_win(sl, p0_idx + 1, rate, base_bit, rate_s_bits_packed)
    w2 = _extract_n32k64_win(sl, p0_idx + 2, rate, base_bit, rate_s_bits_packed)
    w3 = _extract_n32k64_win(sl, p0_idx + 3, rate, base_bit, rate_s_bits_packed)
    if const_expr(str(sign_xor_mode) == "pair_msb_swap"):
        eff_entries = 2048 if int(lut_entries) >= 4096 else int(lut_entries)
        lb = eff_entries.bit_length() - 1
        sr = 29 - lb
        p0 = b33_hyb_octant_decode_u16(w0, s_lut, win_mask, sr, lb)
        p1 = b33_hyb_octant_decode_u16(w1, s_lut, win_mask, sr, lb)
        p2 = b33_hyb_octant_decode_u16(w2, s_lut, win_mask, sr, lb)
        p3 = b33_hyb_octant_decode_u16(w3, s_lut, win_mask, sr, lb)
    else:
        eff_entries = int(lut_entries)
        lb = eff_entries.bit_length() - 1
        sr = 30 - lb
        p0 = b33_hyb_d2_decode_u16(w0, s_lut, win_mask, sr, lb)
        p1 = b33_hyb_d2_decode_u16(w1, s_lut, win_mask, sr, lb)
        p2 = b33_hyb_d2_decode_u16(w2, s_lut, win_mask, sr, lb)
        p3 = b33_hyb_d2_decode_u16(w3, s_lut, win_mask, sr, lb)
    return p0, p1, p2, p3


@cute.jit
def _bvt_dual2_decode_meta(
    rate: Int32,
    allow_dual2_hi: cutlass.Constexpr[bool] = False,
):
    """Map runtime rate id -> (r_hi, is_d2, r_lo, lo_off, lo_sfb, lo_scale, sb_bytes)."""
    r_hi = rate
    is_d2 = Int32(0)
    r_lo = Int32(3)
    lo_off = Int64(640)
    lo_sfb = Uint32(125)
    lo_scale = Float32(0.25)
    sb_bytes = _p8k_sb_bytes_dyn(rate)
    if rate == Int32(8):
        r_hi = Int32(3)
        is_d2 = Int32(1)
        r_lo = Int32(3)
        lo_off = Int64(640)
        lo_sfb = Uint32(125)
        lo_scale = Float32(0.25)
    elif rate == Int32(12):
        r_hi = Int32(3)
        is_d2 = Int32(1)
        r_lo = Int32(1)
        lo_off = Int64(640)
        lo_sfb = Uint32(125)
        lo_scale = Float32(0.25)
    if const_expr(allow_dual2_hi):
        if rate == Int32(9):
            r_hi = Int32(5)
            is_d2 = Int32(1)
            r_lo = Int32(3)
            lo_off = Int64(768)
            lo_sfb = Uint32(124)
            lo_scale = Float32(0.125)
        elif rate == Int32(10):
            r_hi = Int32(5)
            is_d2 = Int32(1)
            r_lo = Int32(5)
            lo_off = Int64(768)
            lo_sfb = Uint32(124)
            lo_scale = Float32(0.125)
    return r_hi, is_d2, r_lo, lo_off, lo_sfb, lo_scale, sb_bytes


@cute.jit
def _bvt_mma_4x_e4m3_opt(
    d00: Float32,
    d01: Float32,
    d02: Float32,
    d03: Float32,
    d10: Float32,
    d11: Float32,
    d12: Float32,
    d13: Float32,
    d20: Float32,
    d21: Float32,
    d22: Float32,
    d23: Float32,
    d30: Float32,
    d31: Float32,
    d32: Float32,
    d33: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    b20: Uint32,
    b21: Uint32,
    b30: Uint32,
    b31: Uint32,
    sfa: Uint32,
    use_dyn_sfb: cutlass.Constexpr[bool],
    sfb_dyn: Uint32,
):
    if const_expr(use_dyn_sfb):
        return b33_mma_4x_e4m3_sfb_u32(
            d00,
            d01,
            d02,
            d03,
            d10,
            d11,
            d12,
            d13,
            d20,
            d21,
            d22,
            d23,
            d30,
            d31,
            d32,
            d33,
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
            sfb_dyn,
        )
    return b33_mma_4x_e4m3_sfb127(
        d00,
        d01,
        d02,
        d03,
        d10,
        d11,
        d12,
        d13,
        d20,
        d21,
        d22,
        d23,
        d30,
        d31,
        d32,
        d33,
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


@cute.jit
def _bvt_n32k64_dec_1row_plane(
    base_n32: Int64,
    s_x_e4m3: Uint32,
    s_sf_u8: Uint32,
    s_lut: Uint32,
    k64_base: Int32,
    k64_start: Int32,
    k64_end: Int32,
    k64_step: Int32,
    lane: Int32,
    sb_bytes: Int64,
    r_hi: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "hash_msb_d2",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
):
    """Single-plane 1-row streamed Direct-Dot over ``[k64_start, k64_end)`` (returns 2^-5 unscaled acc)."""
    t4 = lane & Int32(3)
    k_step_hi = N32K64_RATE_KSTEP[int(r_hi)]
    bb_hi = 16 if (k_step_hi & 1) != 0 else 0
    l2_pol = Uint64(0)
    k32_base = k64_base << Int32(1)
    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    acc2 = Float32(0.0)
    acc3 = Float32(0.0)
    k64 = k64_start
    k64_step2 = k64_step + k64_step
    while k64 + k64_step < k64_end:
        k64_n = k64 + k64_step
        raw0 = bvt_ldg_n32k64_raw(
            base_n32 + Int64(k64) * sb_bytes, lane, r_hi, l2_pol, True, False
        )
        raw1 = bvt_ldg_n32k64_raw(
            base_n32 + Int64(k64_n) * sb_bytes, lane, r_hi, l2_pol, True, False
        )
        sl0_a, sl0_b = bvt_halo_n32k64_const(raw0, lane, r_hi)
        # Stage 0: k64
        k32_a0 = (k64 << Int32(1)) - k32_base
        xba0 = (k32_a0 << Int32(5)) + (t4 << Int32(2))
        saa0 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_a0)))
        x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xba0)),
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xba0 + Int32(16))),
        )
        acc0 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl0_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            saa0,
            acc0,
        )
        acc1 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl0_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            saa0,
            acc1,
        )
        acc2 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl0_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            saa0,
            acc2,
        )
        acc3 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl0_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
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
                s_lut,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab0,
            acc0,
        )
        acc1 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl0_b,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab0,
            acc1,
        )
        acc2 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl0_b,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab0,
            acc2,
        )
        acc3 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl0_b,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab0,
            acc3,
        )
        # Stage 1: k64_n
        sl1_a, sl1_b = bvt_halo_n32k64_const(raw1, lane, r_hi)
        k32_a1 = (k64_n << Int32(1)) - k32_base
        xba1 = (k32_a1 << Int32(5)) + (t4 << Int32(2))
        saa1 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_a1)))
        x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xba1)),
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xba1 + Int32(16))),
        )
        acc0 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl1_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            saa1,
            acc0,
        )
        acc1 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl1_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            saa1,
            acc1,
        )
        acc2 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl1_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            saa1,
            acc2,
        )
        acc3 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl1_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            saa1,
            acc3,
        )
        k32_b1 = k32_a1 + Int32(1)
        xbb1 = (k32_b1 << Int32(5)) + (t4 << Int32(2))
        sab1 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_b1)))
        x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb1)),
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb1 + Int32(16))),
        )
        acc0 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl1_b,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab1,
            acc0,
        )
        acc1 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl1_b,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab1,
            acc1,
        )
        acc2 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl1_b,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab1,
            acc2,
        )
        acc3 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl1_b,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab1,
            acc3,
        )
        k64 = k64 + k64_step2
    if k64 < k64_end:
        sl_a, sl_b = bvt_load_n32k64_const(
            base_n32 + Int64(k64) * sb_bytes, lane, r_hi, l2_pol, True, False
        )
        k32_a = (k64 << Int32(1)) - k32_base
        xba = (k32_a << Int32(5)) + (t4 << Int32(2))
        saa = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_a)))
        x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xba)),
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xba + Int32(16))),
        )
        acc0 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            saa,
            acc0,
        )
        acc1 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            saa,
            acc1,
        )
        acc2 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            saa,
            acc2,
        )
        acc3 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_a,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            saa,
            acc3,
        )
        k32_b = k32_a + Int32(1)
        xbb = (k32_b << Int32(5)) + (t4 << Int32(2))
        sab = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf_u8 + Uint32(k32_b)))
        x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb)),
            b3_ld_shared_u32(s_x_e4m3 + Uint32(xbb + Int32(16))),
        )
        acc0 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_b,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab,
            acc0,
        )
        acc1 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_b,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab,
            acc1,
        )
        acc2 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_b,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab,
            acc2,
        )
        acc3 = b33_fma_f32(
            bvt_dot_n32k64_h2x4_ni(
                sl_b,
                s_lut,
                x0,
                x1,
                x2,
                x3,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            ),
            sab,
            acc3,
        )
    return acc0, acc1, acc2, acc3


@cute.jit
def _bvt_n32k64_dec_1row_6way(
    base_n32: Int64,
    s_x_e4m3: Uint32,
    s_sf_u8: Uint32,
    s_lut: Uint32,
    k64_base: Int32,
    k64_start: Int32,
    k64_end: Int32,
    k64_step: Int32,
    lane: Int32,
    sb_bytes_dyn: Int64,
    rate: Int32,
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    use_dyn_sb: cutlass.Constexpr[bool],
):
    a0 = Float32(0.0)
    a1 = Float32(0.0)
    a2 = Float32(0.0)
    a3 = Float32(0.0)
    if rate == Int32(0):
        a0, a1, a2, a3 = _bvt_n32k64_dec_1row_plane(
            base_n32,
            s_x_e4m3,
            s_sf_u8,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[0]),
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    elif rate == Int32(1):
        a0, a1, a2, a3 = _bvt_n32k64_dec_1row_plane(
            base_n32,
            s_x_e4m3,
            s_sf_u8,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[1]),
            1,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    elif rate == Int32(3):
        a0, a1, a2, a3 = _bvt_n32k64_dec_1row_plane(
            base_n32,
            s_x_e4m3,
            s_sf_u8,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[3]),
            3,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    elif rate == Int32(5):
        a0, a1, a2, a3 = _bvt_n32k64_dec_1row_plane(
            base_n32,
            s_x_e4m3,
            s_sf_u8,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[5]),
            5,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    elif rate == Int32(6):
        a0, a1, a2, a3 = _bvt_n32k64_dec_1row_plane(
            base_n32,
            s_x_e4m3,
            s_sf_u8,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[6]),
            6,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    else:
        a0, a1, a2, a3 = _bvt_n32k64_dec_1row_plane(
            base_n32,
            s_x_e4m3,
            s_sf_u8,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[7]),
            7,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    return a0, a1, a2, a3


@cute.jit
def _bvt_n32k64_dec_1row_dispatch(
    base_n32: Int64,
    s_x_e4m3: Uint32,
    s_sf_u8: Uint32,
    s_lut: Uint32,
    k64_base: Int32,
    k64_start: Int32,
    k64_end: Int32,
    k64_step: Int32,
    lane: Int32,
    rate: Int32,
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    allow_dual2: cutlass.Constexpr[bool] = False,
    allow_dual2_hi: cutlass.Constexpr[bool] = False,
):
    if const_expr(not allow_dual2):
        s0, s1, s2, s3 = _bvt_n32k64_dec_1row_6way(
            base_n32,
            s_x_e4m3,
            s_sf_u8,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            Int64(0),
            rate,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            False,
        )
        s32 = Float32(32.0)
        return s0 * s32, s1 * s32, s2 * s32, s3 * s32
    else:
        r_hi, is_d2, r_lo, lo_off, _, lo_scale, sb_bytes = _bvt_dual2_decode_meta(
            rate, allow_dual2_hi
        )
        a0 = Float32(0.0)
        a1 = Float32(0.0)
        a2 = Float32(0.0)
        a3 = Float32(0.0)
        n_planes = Int32(2) if is_d2 != Int32(0) else Int32(1)
        plane = Int32(0)
        while plane < n_planes:
            p_base = base_n32 if plane == Int32(0) else (base_n32 + lo_off)
            p_lut = s_lut if plane == Int32(0) else (s_lut + Uint32(lut_entries))
            p_rate = r_hi if plane == Int32(0) else r_lo
            p_sc = Float32(32.0) if plane == Int32(0) else (lo_scale * Float32(32.0))
            t0, t1, t2, t3 = _bvt_n32k64_dec_1row_6way(
                p_base,
                s_x_e4m3,
                s_sf_u8,
                p_lut,
                k64_base,
                k64_start,
                k64_end,
                k64_step,
                lane,
                sb_bytes,
                p_rate,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
                True,
            )
            a0 = b33_fma_f32(t0, p_sc, a0)
            a1 = b33_fma_f32(t1, p_sc, a1)
            a2 = b33_fma_f32(t2, p_sc, a2)
            a3 = b33_fma_f32(t3, p_sc, a3)
            plane = plane + Int32(1)
        return a0, a1, a2, a3


@cute.jit
def _bvt_n32k64_dec_2row_step(
    sl,
    s_lut: Uint32,
    s_x0: Uint32,
    s_x1: Uint32,
    s_sf0: Uint32,
    s_sf1: Uint32,
    k32_loc: Int32,
    t4: Int32,
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    b0: Float32,
    b1: Float32,
    b2: Float32,
    b3: Float32,
    rate: cutlass.Constexpr[int],
    bb: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
):
    """Share 1 LUT unpack across 2 tokens (g_cnt == 2) with overflow-free 2^-5 HFMA2."""
    xb = (k32_loc << Int32(5)) + (t4 << Int32(2))
    sa0 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf0 + Uint32(k32_loc)))
    sa1 = b33_ue8m0_to_f32(b3_ld_shared_u8(s_sf1 + Uint32(k32_loc)))
    x0, x1, x2, x3 = b33_e4m3x8_to_h2x4_unscaled(
        b3_ld_shared_u32(s_x0 + Uint32(xb)),
        b3_ld_shared_u32(s_x0 + Uint32(xb + Int32(16))),
    )
    y0, y1, y2, y3 = b33_e4m3x8_to_h2x4_unscaled(
        b3_ld_shared_u32(s_x1 + Uint32(xb)),
        b3_ld_shared_u32(s_x1 + Uint32(xb + Int32(16))),
    )
    p0, p1, p2, p3 = _bvt_unpack_n32k64_4pairs_ni(
        sl, s_lut, 0, rate, bb, lut_entries, sign_xor_mode, rate_s_bits_packed
    )
    a0 = b33_fma_f32(b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, x0, x1, x2, x3), sa0, a0)
    b0 = b33_fma_f32(b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, y0, y1, y2, y3), sa1, b0)
    p0, p1, p2, p3 = _bvt_unpack_n32k64_4pairs_ni(
        sl, s_lut, 1, rate, bb, lut_entries, sign_xor_mode, rate_s_bits_packed
    )
    a1 = b33_fma_f32(b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, x0, x1, x2, x3), sa0, a1)
    b1 = b33_fma_f32(b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, y0, y1, y2, y3), sa1, b1)
    p0, p1, p2, p3 = _bvt_unpack_n32k64_4pairs_ni(
        sl, s_lut, 2, rate, bb, lut_entries, sign_xor_mode, rate_s_bits_packed
    )
    a2 = b33_fma_f32(b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, x0, x1, x2, x3), sa0, a2)
    b2 = b33_fma_f32(b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, y0, y1, y2, y3), sa1, b2)
    p0, p1, p2, p3 = _bvt_unpack_n32k64_4pairs_ni(
        sl, s_lut, 3, rate, bb, lut_entries, sign_xor_mode, rate_s_bits_packed
    )
    a3 = b33_fma_f32(b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, x0, x1, x2, x3), sa0, a3)
    b3 = b33_fma_f32(b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, y0, y1, y2, y3), sa1, b3)
    return a0, a1, a2, a3, b0, b1, b2, b3


@cute.jit
def _bvt_n32k64_dec_2row_plane(
    base_n32: Int64,
    s_x0: Uint32,
    s_x1: Uint32,
    s_sf0: Uint32,
    s_sf1: Uint32,
    s_lut: Uint32,
    k64_base: Int32,
    k64_start: Int32,
    k64_end: Int32,
    k64_step: Int32,
    lane: Int32,
    sb_bytes: Int64,
    r_hi: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "hash_msb_d2",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
):
    """Single-plane Dual-Row Direct-Dot (g_cnt == 2): returns 2^-5 unscaled accumulators."""
    t4 = lane & Int32(3)
    k_step_hi = N32K64_RATE_KSTEP[int(r_hi)]
    bb_hi = 16 if (k_step_hi & 1) != 0 else 0
    l2_pol = Uint64(0)
    k32_base = k64_base << Int32(1)
    a0 = Float32(0.0)
    a1 = Float32(0.0)
    a2 = Float32(0.0)
    a3 = Float32(0.0)
    b0 = Float32(0.0)
    b1 = Float32(0.0)
    b2 = Float32(0.0)
    b3 = Float32(0.0)
    k64 = k64_start
    k64_step2 = k64_step + k64_step
    while k64 + k64_step < k64_end:
        k64_n = k64 + k64_step
        raw0 = bvt_ldg_n32k64_raw(
            base_n32 + Int64(k64) * sb_bytes, lane, r_hi, l2_pol, True, False
        )
        raw1 = bvt_ldg_n32k64_raw(
            base_n32 + Int64(k64_n) * sb_bytes, lane, r_hi, l2_pol, True, False
        )
        sl0_a, sl0_b = bvt_halo_n32k64_const(raw0, lane, r_hi)
        k32_a0 = (k64 << Int32(1)) - k32_base
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_step(
            sl0_a,
            s_lut,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            k32_a0,
            t4,
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            r_hi,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_step(
            sl0_b,
            s_lut,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            k32_a0 + Int32(1),
            t4,
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            r_hi,
            bb_hi,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
        sl1_a, sl1_b = bvt_halo_n32k64_const(raw1, lane, r_hi)
        k32_a1 = (k64_n << Int32(1)) - k32_base
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_step(
            sl1_a,
            s_lut,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            k32_a1,
            t4,
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            r_hi,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_step(
            sl1_b,
            s_lut,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            k32_a1 + Int32(1),
            t4,
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            r_hi,
            bb_hi,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
        k64 = k64 + k64_step2
    if k64 < k64_end:
        sl_a, sl_b = bvt_load_n32k64_const(
            base_n32 + Int64(k64) * sb_bytes, lane, r_hi, l2_pol, True, False
        )
        k32_a = (k64 << Int32(1)) - k32_base
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_step(
            sl_a,
            s_lut,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            k32_a,
            t4,
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            r_hi,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_step(
            sl_b,
            s_lut,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            k32_a + Int32(1),
            t4,
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            r_hi,
            bb_hi,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    return a0, a1, a2, a3, b0, b1, b2, b3


@cute.jit
def _bvt_n32k64_dec_2row_6way(
    base_n32: Int64,
    s_x0: Uint32,
    s_x1: Uint32,
    s_sf0: Uint32,
    s_sf1: Uint32,
    s_lut: Uint32,
    k64_base: Int32,
    k64_start: Int32,
    k64_end: Int32,
    k64_step: Int32,
    lane: Int32,
    sb_bytes_dyn: Int64,
    rate: Int32,
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    use_dyn_sb: cutlass.Constexpr[bool],
):
    a0 = Float32(0.0)
    a1 = Float32(0.0)
    a2 = Float32(0.0)
    a3 = Float32(0.0)
    b0 = Float32(0.0)
    b1 = Float32(0.0)
    b2 = Float32(0.0)
    b3 = Float32(0.0)
    if rate == Int32(0):
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_plane(
            base_n32,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[0]),
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    elif rate == Int32(1):
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_plane(
            base_n32,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[1]),
            1,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    elif rate == Int32(3):
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_plane(
            base_n32,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[3]),
            3,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    elif rate == Int32(5):
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_plane(
            base_n32,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[5]),
            5,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    elif rate == Int32(6):
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_plane(
            base_n32,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[6]),
            6,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    else:
        a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_plane(
            base_n32,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            sb_bytes_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[7]),
            7,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
        )
    return a0, a1, a2, a3, b0, b1, b2, b3


@cute.jit
def _bvt_n32k64_dec_2row_dispatch(
    base_n32: Int64,
    s_x0: Uint32,
    s_x1: Uint32,
    s_sf0: Uint32,
    s_sf1: Uint32,
    s_lut: Uint32,
    k64_base: Int32,
    k64_start: Int32,
    k64_end: Int32,
    k64_step: Int32,
    lane: Int32,
    rate: Int32,
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    allow_dual2: cutlass.Constexpr[bool] = False,
    allow_dual2_hi: cutlass.Constexpr[bool] = False,
):
    if const_expr(not allow_dual2):
        sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3 = _bvt_n32k64_dec_2row_6way(
            base_n32,
            s_x0,
            s_x1,
            s_sf0,
            s_sf1,
            s_lut,
            k64_base,
            k64_start,
            k64_end,
            k64_step,
            lane,
            Int64(0),
            rate,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            False,
        )
        s32 = Float32(32.0)
        return (
            sa0 * s32,
            sa1 * s32,
            sa2 * s32,
            sa3 * s32,
            sb0 * s32,
            sb1 * s32,
            sb2 * s32,
            sb3 * s32,
        )
    else:
        r_hi, is_d2, r_lo, lo_off, _, lo_scale, sb_bytes = _bvt_dual2_decode_meta(
            rate, allow_dual2_hi
        )
        a0 = Float32(0.0)
        a1 = Float32(0.0)
        a2 = Float32(0.0)
        a3 = Float32(0.0)
        b0 = Float32(0.0)
        b1 = Float32(0.0)
        b2 = Float32(0.0)
        b3 = Float32(0.0)
        n_planes = Int32(2) if is_d2 != Int32(0) else Int32(1)
        plane = Int32(0)
        while plane < n_planes:
            p_base = base_n32 if plane == Int32(0) else (base_n32 + lo_off)
            p_lut = s_lut if plane == Int32(0) else (s_lut + Uint32(lut_entries))
            p_rate = r_hi if plane == Int32(0) else r_lo
            p_sc = Float32(32.0) if plane == Int32(0) else (lo_scale * Float32(32.0))
            ta0, ta1, ta2, ta3, tb0, tb1, tb2, tb3 = _bvt_n32k64_dec_2row_6way(
                p_base,
                s_x0,
                s_x1,
                s_sf0,
                s_sf1,
                p_lut,
                k64_base,
                k64_start,
                k64_end,
                k64_step,
                lane,
                sb_bytes,
                p_rate,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
                True,
            )
            a0 = b33_fma_f32(ta0, p_sc, a0)
            a1 = b33_fma_f32(ta1, p_sc, a1)
            a2 = b33_fma_f32(ta2, p_sc, a2)
            a3 = b33_fma_f32(ta3, p_sc, a3)
            b0 = b33_fma_f32(tb0, p_sc, b0)
            b1 = b33_fma_f32(tb1, p_sc, b1)
            b2 = b33_fma_f32(tb2, p_sc, b2)
            b3 = b33_fma_f32(tb3, p_sc, b3)
            plane = plane + Int32(1)
        return a0, a1, a2, a3, b0, b1, b2, b3


@cute.jit
def _bvt_m16_stage_a_tok(
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    tid: Int32,
    stg: Int32,
    k128: Int32,
    hidden: cutlass.Constexpr[int],
    n_threads: cutlass.Constexpr[int] = 128,
):
    if const_expr(n_threads == 128):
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
                ld_global_u32(
                    scale_flat_i64
                    + Int64(tk) * Int64(hidden // 32)
                    + Int64(k128 << Int32(2))
                )
                if tk >= Int32(0)
                else Uint32(0x7F7F7F7F)
            )
            b3_st_shared_u32(s_sfa + Uint32((stg * Int32(16) + tid) << Int32(2)), sf_w)
    else:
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
                ld_global_u32(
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
def _bvt_m16_stage_a_inter(
    s_a: Uint32,
    s_sfa: Uint32,
    s_pair: Uint32,
    inter_a_i64: Int64,
    inter_sf_i64: Int64,
    g_cnt: Int32,
    tid: Int32,
    stg: Int32,
    k128: Int32,
    inter_pad: cutlass.Constexpr[int],
    n_threads: cutlass.Constexpr[int] = 128,
):
    """Stage 16x128 E4M3 + 4B-aligned UE8M0 scales from pair-indexed ``moe_inter_fp8``."""
    sf_stride = inter_pad // 32
    if const_expr(n_threads == 128):
        r = tid >> Int32(3)
        c = tid & Int32(7)
        c_swz = (c ^ (r & Int32(7))) << Int32(4)
        dst_a = s_a + Uint32((stg * Int32(16 * 128)) + (r * Int32(128)) + c_swz)
        if r < g_cnt:
            pair = b3_ld_shared_i32(s_pair + Uint32(r << Int32(2)))
            b3_cp_async_16b_cg(
                dst_a,
                inter_a_i64
                + Int64(pair) * Int64(inter_pad)
                + Int64((k128 << Int32(7)) + (c << Int32(4))),
            )
        else:
            b3_cp_async_16b_cg_zfill0(dst_a, inter_a_i64)
        if tid < Int32(16):
            sf_w = Uint32(0x7F7F7F7F)
            if tid < g_cnt:
                pair = b3_ld_shared_i32(s_pair + Uint32(tid << Int32(2)))
                sf_w = ld_global_u32(
                    inter_sf_i64
                    + Int64(pair) * Int64(sf_stride)
                    + Int64(k128 << Int32(2))
                )
            b3_st_shared_u32(s_sfa + Uint32((stg * Int32(16) + tid) << Int32(2)), sf_w)
    else:
        if tid < Int32(128):
            r = tid >> Int32(3)
            c = tid & Int32(7)
            c_swz = (c ^ (r & Int32(7))) << Int32(4)
            dst_a = s_a + Uint32((stg * Int32(16 * 128)) + (r * Int32(128)) + c_swz)
            if r < g_cnt:
                pair = b3_ld_shared_i32(s_pair + Uint32(r << Int32(2)))
                b3_cp_async_16b_cg(
                    dst_a,
                    inter_a_i64
                    + Int64(pair) * Int64(inter_pad)
                    + Int64((k128 << Int32(7)) + (c << Int32(4))),
                )
            else:
                b3_cp_async_16b_cg_zfill0(dst_a, inter_a_i64)
        elif tid < Int32(144):
            row = tid - Int32(128)
            sf_w = Uint32(0x7F7F7F7F)
            if row < g_cnt:
                pair = b3_ld_shared_i32(s_pair + Uint32(row << Int32(2)))
                sf_w = ld_global_u32(
                    inter_sf_i64
                    + Int64(pair) * Int64(sf_stride)
                    + Int64(k128 << Int32(2))
                )
            b3_st_shared_u32(s_sfa + Uint32((stg * Int32(16) + row) << Int32(2)), sf_w)
    b3_cp_async_commit()


@cute.jit
def _bvt_fc1_4w_qmma_kloop(
    g_acc,
    u_acc,
    w1_base_e: Int64,
    n32_g: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    s_lut: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    k128_begin: Int32,
    k128_end: Int32,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    hidden: cutlass.Constexpr[int],
    inter: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    use_dyn_sb: cutlass.Constexpr[bool] = False,
    sb64_dyn: Int64 = Int64(0),
    sfb_dyn: Uint32 = Uint32(127),
):
    """4-warp Gate||Up QMMA K-loop with k128+1 cross-iteration prefetch and tail-64 guard."""
    n_k64 = hidden // 64
    n_n32_inter = inter // 32
    sb64 = (
        sb64_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[int(rate)])
    )
    r_hi = int(rate)
    k_step_hi = N32K64_RATE_KSTEP[r_hi]
    bb_hi = 16 if (k_step_hi & 1) != 0 else 0
    l2_pol = Uint64(0)
    exact_n = (int(inter) % 128) == 0
    valid_n = True if const_expr(exact_n) else (n32_g < Int32(n_n32_inter))
    row_g_safe = (
        w1_base_e + Int64(n32_g) * Int64(n_k64) * sb64
        if (const_expr(exact_n) or valid_n)
        else w1_base_e
    )
    u_stride = Int64(n_n32_inter) * Int64(n_k64) * sb64
    n_words = N32K64_RATE_SB_BYTES[r_hi] // 128
    pipe_g = r_hi <= 5
    if const_expr(pipe_g):
        cur_g = cute.make_rmem_tensor((n_words,), Uint32)
        if (const_expr(exact_n) or valid_n) and k128_begin < k128_end:
            rg_init = bvt_ldg_n32k64_raw(
                row_g_safe + Int64(k128_begin << Int32(1)) * sb64,
                lane,
                r_hi,
                l2_pol,
                True,
                False,
            )
            for wi in cutlass.range_constexpr(n_words):
                cur_g[wi] = rg_init[wi]
    stg = Int32(0)
    k128 = k128_begin
    while k128 < k128_end:
        nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
        if k128 + Int32(1) < k128_end:
            _bvt_m16_stage_a_tok(
                s_a,
                s_sfa,
                s_tok,
                packed_a_i64,
                scale_flat_i64,
                tid,
                nxt,
                k128 + Int32(1),
                hidden,
                128,
            )
        if k128 + Int32(1) < k128_end:
            b3_cp_async_wait(1)
        else:
            b3_cp_async_wait(0)
        cute.arch.sync_threads()
        sfa4 = b3_ld_shared_u32(
            s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
        )
        if const_expr(exact_n) or valid_n:
            k64_0 = k128 << Int32(1)
            sbg0 = row_g_safe + Int64(k64_0) * sb64
            if const_expr(pipe_g):
                raw_u0 = bvt_ldg_n32k64_raw(
                    sbg0 + u_stride, lane, r_hi, l2_pol, True, False
                )
                slg_a, slg_b = bvt_halo_n32k64_const(
                    tuple(cur_g[wi] for wi in range(n_words)), lane, r_hi
                )
            else:
                raw_g0 = bvt_ldg_n32k64_raw(sbg0, lane, r_hi, l2_pol, True, False)
                raw_u0 = bvt_ldg_n32k64_raw(
                    sbg0 + u_stride, lane, r_hi, l2_pol, True, False
                )
                slg_a, slg_b = bvt_halo_n32k64_const(raw_g0, lane, r_hi)
            # ks=0: Gate0 & Up0
            a0, a1, a2, a3 = b3_ldmatrix_x4(
                s_a
                + Uint32(
                    (stg * Int32(16 * 128))
                    + (ld_r * Int32(128))
                    + (((Int32(0) + ld_c_hi) ^ ld_swz) << Int32(4))
                )
            )
            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                slg_a, s_lut, 0, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                slg_a, s_lut, 1, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                slg_a, s_lut, 2, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                slg_a, s_lut, 3, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            out_g = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                g_acc[ii] = out_g[ii]
            slu_a, slu_b = bvt_halo_n32k64_const(raw_u0, lane, r_hi)
            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                slu_a, s_lut, 0, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                slu_a, s_lut, 1, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                slu_a, s_lut, 2, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                slu_a, s_lut, 3, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            out_u = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                u_acc[ii] = out_u[ii]
            # ks=1: Gate0_b & Up0_b (prefetch Gate1 before Up0_b!)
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
                s_lut,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                slg_b,
                s_lut,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                slg_b,
                s_lut,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                slg_b,
                s_lut,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            out_g = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                g_acc[ii] = out_g[ii]
            if const_expr(pipe_g):
                raw_g1 = bvt_ldg_n32k64_raw(
                    row_g_safe + Int64(k64_0 + Int32(1)) * sb64,
                    lane,
                    r_hi,
                    l2_pol,
                    True,
                    False,
                )
            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                slu_b,
                s_lut,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                slu_b,
                s_lut,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                slu_b,
                s_lut,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                slu_b,
                s_lut,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            out_u = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                u_acc[ii] = out_u[ii]
            # ks=2: Gate1 & Up1 (prefetch Up1 before Gate1_a!)
            if const_expr(not pipe_g):
                raw_g1 = bvt_ldg_n32k64_raw(
                    row_g_safe + Int64(k64_0 + Int32(1)) * sb64,
                    lane,
                    r_hi,
                    l2_pol,
                    True,
                    False,
                )
            raw_u1 = bvt_ldg_n32k64_raw(
                row_g_safe + Int64(k64_0 + Int32(1)) * sb64 + u_stride,
                lane,
                r_hi,
                l2_pol,
                True,
                False,
            )
            slg1_a, slg1_b = bvt_halo_n32k64_const(raw_g1, lane, r_hi)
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
                slg1_a,
                s_lut,
                0,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                slg1_a,
                s_lut,
                1,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                slg1_a,
                s_lut,
                2,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                slg1_a,
                s_lut,
                3,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            out_g = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                g_acc[ii] = out_g[ii]
            slu1_a, slu1_b = bvt_halo_n32k64_const(raw_u1, lane, r_hi)
            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                slu1_a,
                s_lut,
                0,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                slu1_a,
                s_lut,
                1,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                slu1_a,
                s_lut,
                2,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                slu1_a,
                s_lut,
                3,
                r_hi,
                0,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            out_u = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                u_acc[ii] = out_u[ii]
            # ks=3: Gate1_b & Up1_b (prefetch next k128 Gate0 before Up1_b!)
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
                slg1_b,
                s_lut,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                slg1_b,
                s_lut,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                slg1_b,
                s_lut,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                slg1_b,
                s_lut,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            out_g = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                g_acc[ii] = out_g[ii]
            if const_expr(pipe_g):
                if k128 + Int32(1) < k128_end:
                    rg_nxt = bvt_ldg_n32k64_raw(
                        row_g_safe + Int64(k64_0 + Int32(2)) * sb64,
                        lane,
                        r_hi,
                        l2_pol,
                        True,
                        False,
                    )
                    for wi in cutlass.range_constexpr(n_words):
                        cur_g[wi] = rg_nxt[wi]
            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                slu1_b,
                s_lut,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                slu1_b,
                s_lut,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                slu1_b,
                s_lut,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                slu1_b,
                s_lut,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            out_u = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                u_acc[ii] = out_u[ii]
        stg = nxt
        k128 = k128 + Int32(1)


@cute.jit
def _bvt_fc1_8w_qmma_kloop(
    acc,
    w1_base_e: Int64,
    n32_0: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    s_lut: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    hidden: cutlass.Constexpr[int],
    n_n32_max: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    use_dyn_sb: cutlass.Constexpr[bool] = False,
    sb64_dyn: Int64 = Int64(0),
    sfb_dyn: Uint32 = Uint32(127),
):
    """8-warp QMMA K-loop (Warps 0..3 = Gate, Warps 4..7 = Up) with k128+1 weight prefetch."""
    n_k128 = hidden // 128
    n_k64 = hidden // 64
    sb64 = (
        sb64_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[int(rate)])
    )
    r_hi = int(rate)
    k_step_hi = N32K64_RATE_KSTEP[r_hi]
    bb_hi = 16 if (k_step_hi & 1) != 0 else 0
    l2_pol = Uint64(0)
    valid_n = (n32_0 < Int32(n_n32_max)) if const_expr(int(n_n32_max) > 0) else True
    row_base = w1_base_e + Int64(n32_0) * Int64(n_k64) * sb64 if valid_n else w1_base_e
    n_words = N32K64_RATE_SB_BYTES[r_hi] // 128
    use_prefetch = False
    if const_expr(use_prefetch):
        cur_raw = cute.make_rmem_tensor((n_words,), Uint32)
        if valid_n:
            r0 = bvt_ldg_n32k64_raw(row_base, lane, r_hi, l2_pol, True, False)
            for wi in cutlass.range_constexpr(n_words):
                cur_raw[wi] = r0[wi]
    stg = Int32(0)
    k128 = Int32(0)
    while k128 < Int32(n_k128):
        nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
        if k128 + Int32(1) < Int32(n_k128):
            _bvt_m16_stage_a_tok(
                s_a,
                s_sfa,
                s_tok,
                packed_a_i64,
                scale_flat_i64,
                tid,
                nxt,
                k128 + Int32(1),
                hidden,
                256,
            )
        if k128 + Int32(1) < Int32(n_k128):
            b3_cp_async_wait(1)
        else:
            b3_cp_async_wait(0)
        cute.arch.sync_threads()
        sfa4 = b3_ld_shared_u32(
            s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
        )
        if valid_n:
            k64_0 = k128 << Int32(1)
            if const_expr(use_prefetch):
                sl0_a, sl0_b = bvt_halo_n32k64_const(
                    tuple(cur_raw[wi] for wi in range(n_words)), lane, r_hi
                )
            else:
                raw0 = bvt_ldg_n32k64_raw(
                    row_base + Int64(k64_0) * sb64, lane, r_hi, l2_pol, True, False
                )
                sl0_a, sl0_b = bvt_halo_n32k64_const(raw0, lane, r_hi)
            a0, a1, a2, a3 = b3_ldmatrix_x4(
                s_a
                + Uint32(
                    (stg * Int32(16 * 128))
                    + (ld_r * Int32(128))
                    + (((Int32(0) + ld_c_hi) ^ ld_swz) << Int32(4))
                )
            )
            b00, b01 = bvt_unpack_n32k64_qmma_ni(
                sl0_a, s_lut, 0, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                sl0_a, s_lut, 1, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                sl0_a, s_lut, 2, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                sl0_a, s_lut, 3, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            out_d = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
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
                s_lut,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                sl0_b,
                s_lut,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                sl0_b,
                s_lut,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                sl0_b,
                s_lut,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            out_d = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                acc[ii] = out_d[ii]
            raw1 = bvt_ldg_n32k64_raw(
                row_base + Int64(k64_0 + Int32(1)) * sb64,
                lane,
                r_hi,
                l2_pol,
                True,
                False,
            )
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
                sl1_a, s_lut, 0, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                sl1_a, s_lut, 1, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                sl1_a, s_lut, 2, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                sl1_a, s_lut, 3, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            out_d = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                acc[ii] = out_d[ii]
            if const_expr(use_prefetch):
                if k128 + Int32(1) < Int32(n_k128):
                    r_nxt = bvt_ldg_n32k64_raw(
                        row_base + Int64(k64_0 + Int32(2)) * sb64,
                        lane,
                        r_hi,
                        l2_pol,
                        True,
                        False,
                    )
                    for wi in cutlass.range_constexpr(n_words):
                        cur_raw[wi] = r_nxt[wi]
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
                s_lut,
                0,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                sl1_b,
                s_lut,
                1,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                sl1_b,
                s_lut,
                2,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                sl1_b,
                s_lut,
                3,
                r_hi,
                bb_hi,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
            )
            out_d = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                acc[ii] = out_d[ii]
        stg = nxt
        k128 = k128 + Int32(1)


@cute.jit
def _bvt_fc2_qmma_kloop(
    d_acc,
    w2_base_e: Int64,
    n32_w2: Int32,
    active_warp: cutlass.Boolean,
    s_a: Uint32,
    s_sfa: Uint32,
    s_pair: Uint32,
    s_lut: Uint32,
    inter_a_i64: Int64,
    inter_sf_i64: Int64,
    g_cnt: Int32,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    inter: cutlass.Constexpr[int],
    inter_pad: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    n_threads: cutlass.Constexpr[int] = 128,
    use_dyn_sb: cutlass.Constexpr[bool] = False,
    sb64_dyn: Int64 = Int64(0),
    sfb_dyn: Uint32 = Uint32(127),
):
    """4W (N64/N128) & 8W (N256) FC2 QMMA K-loop with k128+1 prefetch & TP=4 tail-64 guard."""
    n_k128 = (int(inter) + 127) // 128
    n_k64 = int(inter) // 64
    exact_k128 = (int(inter) % 128) == 0
    sb64 = (
        sb64_dyn if const_expr(use_dyn_sb) else Int64(N32K64_RATE_SB_BYTES[int(rate)])
    )
    r_hi = int(rate)
    k_step_hi = N32K64_RATE_KSTEP[r_hi]
    bb_hi = 16 if (k_step_hi & 1) != 0 else 0
    l2_pol = Uint64(0)
    row_base = (
        w2_base_e + Int64(n32_w2) * Int64(n_k64) * sb64 if active_warp else w2_base_e
    )
    n_words = N32K64_RATE_SB_BYTES[r_hi] // 128
    use_prefetch = (r_hi <= 5) and (int(n_threads) == 128)
    if const_expr(use_prefetch):
        cur_raw = cute.make_rmem_tensor((n_words,), Uint32)
        if active_warp:
            r0 = bvt_ldg_n32k64_raw(row_base, lane, r_hi, l2_pol, True, False)
            for wi in cutlass.range_constexpr(n_words):
                cur_raw[wi] = r0[wi]
    stg = Int32(0)
    k128 = Int32(0)
    while k128 < Int32(n_k128):
        nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
        if k128 + Int32(1) < Int32(n_k128):
            _bvt_m16_stage_a_inter(
                s_a,
                s_sfa,
                s_pair,
                inter_a_i64,
                inter_sf_i64,
                g_cnt,
                tid,
                nxt,
                k128 + Int32(1),
                inter_pad,
                n_threads,
            )
        if k128 + Int32(1) < Int32(n_k128):
            b3_cp_async_wait(1)
        else:
            b3_cp_async_wait(0)
        cute.arch.sync_threads()
        sfa4 = b3_ld_shared_u32(
            s_sfa + Uint32((stg * Int32(16) + sfa_row_lane) << Int32(2))
        )
        if active_warp:
            k64_0 = k128 << Int32(1)
            if const_expr(use_prefetch):
                sl0_a, sl0_b = bvt_halo_n32k64_const(
                    tuple(cur_raw[wi] for wi in range(n_words)), lane, r_hi
                )
            else:
                raw0 = bvt_ldg_n32k64_raw(
                    row_base + Int64(k64_0) * sb64, lane, r_hi, l2_pol, True, False
                )
                sl0_a, sl0_b = bvt_halo_n32k64_const(raw0, lane, r_hi)
            has_k64_1 = (
                True if const_expr(exact_k128) else ((k64_0 + Int32(1)) < Int32(n_k64))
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
                sl0_a, s_lut, 0, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b10, b11 = bvt_unpack_n32k64_qmma_ni(
                sl0_a, s_lut, 1, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b20, b21 = bvt_unpack_n32k64_qmma_ni(
                sl0_a, s_lut, 2, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            b30, b31 = bvt_unpack_n32k64_qmma_ni(
                sl0_a, s_lut, 3, r_hi, 0, lut_entries, sign_xor_mode, rate_s_bits_packed
            )
            out_d = _bvt_mma_4x_e4m3_opt(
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
                use_dyn_sb,
                sfb_dyn,
            )
            for ii in cutlass.range_constexpr(16):
                d_acc[ii] = out_d[ii]
            if const_expr(exact_k128):
                overlap_r1 = (r_hi <= 3) and (int(n_threads) == 128)
                if const_expr(overlap_r1):
                    raw1 = bvt_ldg_n32k64_raw(
                        row_base + Int64(k64_0 + Int32(1)) * sb64,
                        lane,
                        r_hi,
                        l2_pol,
                        True,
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
                    s_lut,
                    0,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b10, b11 = bvt_unpack_n32k64_qmma_ni(
                    sl0_b,
                    s_lut,
                    1,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b20, b21 = bvt_unpack_n32k64_qmma_ni(
                    sl0_b,
                    s_lut,
                    2,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b30, b31 = bvt_unpack_n32k64_qmma_ni(
                    sl0_b,
                    s_lut,
                    3,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                out_d = _bvt_mma_4x_e4m3_opt(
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
                    use_dyn_sb,
                    sfb_dyn,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
                if const_expr(not overlap_r1):
                    raw1 = bvt_ldg_n32k64_raw(
                        row_base + Int64(k64_0 + Int32(1)) * sb64,
                        lane,
                        r_hi,
                        l2_pol,
                        True,
                        False,
                    )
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
                    s_lut,
                    0,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b10, b11 = bvt_unpack_n32k64_qmma_ni(
                    sl1_a,
                    s_lut,
                    1,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b20, b21 = bvt_unpack_n32k64_qmma_ni(
                    sl1_a,
                    s_lut,
                    2,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b30, b31 = bvt_unpack_n32k64_qmma_ni(
                    sl1_a,
                    s_lut,
                    3,
                    r_hi,
                    0,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                out_d = _bvt_mma_4x_e4m3_opt(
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
                    use_dyn_sb,
                    sfb_dyn,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
                if const_expr(use_prefetch):
                    if k128 + Int32(1) < Int32(n_k128):
                        r_nxt = bvt_ldg_n32k64_raw(
                            row_base + Int64(k64_0 + Int32(2)) * sb64,
                            lane,
                            r_hi,
                            l2_pol,
                            True,
                            False,
                        )
                        for wi in cutlass.range_constexpr(n_words):
                            cur_raw[wi] = r_nxt[wi]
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
                    s_lut,
                    0,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b10, b11 = bvt_unpack_n32k64_qmma_ni(
                    sl1_b,
                    s_lut,
                    1,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b20, b21 = bvt_unpack_n32k64_qmma_ni(
                    sl1_b,
                    s_lut,
                    2,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b30, b31 = bvt_unpack_n32k64_qmma_ni(
                    sl1_b,
                    s_lut,
                    3,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                out_d = _bvt_mma_4x_e4m3_opt(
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
                    use_dyn_sb,
                    sfb_dyn,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
            else:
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
                    s_lut,
                    0,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b10, b11 = bvt_unpack_n32k64_qmma_ni(
                    sl0_b,
                    s_lut,
                    1,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b20, b21 = bvt_unpack_n32k64_qmma_ni(
                    sl0_b,
                    s_lut,
                    2,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                b30, b31 = bvt_unpack_n32k64_qmma_ni(
                    sl0_b,
                    s_lut,
                    3,
                    r_hi,
                    bb_hi,
                    lut_entries,
                    sign_xor_mode,
                    rate_s_bits_packed,
                )
                out_d = _bvt_mma_4x_e4m3_opt(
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
                    use_dyn_sb,
                    sfb_dyn,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
                if has_k64_1:
                    raw1 = bvt_ldg_n32k64_raw(
                        row_base + Int64(k64_0 + Int32(1)) * sb64,
                        lane,
                        r_hi,
                        l2_pol,
                        True,
                        False,
                    )
                    sl1_a, sl1_b = bvt_halo_n32k64_const(raw1, lane, r_hi)
                    if const_expr(use_prefetch):
                        if k128 + Int32(1) < Int32(n_k128):
                            r_nxt = bvt_ldg_n32k64_raw(
                                row_base + Int64(k64_0 + Int32(2)) * sb64,
                                lane,
                                r_hi,
                                l2_pol,
                                True,
                                False,
                            )
                            for wi in cutlass.range_constexpr(n_words):
                                cur_raw[wi] = r_nxt[wi]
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
                        s_lut,
                        0,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_lut,
                        1,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_lut,
                        2,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl1_a,
                        s_lut,
                        3,
                        r_hi,
                        0,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed,
                    )
                    out_d = _bvt_mma_4x_e4m3_opt(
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
                        use_dyn_sb,
                        sfb_dyn,
                    )
                    for ii in cutlass.range_constexpr(16):
                        d_acc[ii] = out_d[ii]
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
                        s_lut,
                        0,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed,
                    )
                    b10, b11 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_lut,
                        1,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed,
                    )
                    b20, b21 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_lut,
                        2,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed,
                    )
                    b30, b31 = bvt_unpack_n32k64_qmma_ni(
                        sl1_b,
                        s_lut,
                        3,
                        r_hi,
                        bb_hi,
                        lut_entries,
                        sign_xor_mode,
                        rate_s_bits_packed,
                    )
                    out_d = _bvt_mma_4x_e4m3_opt(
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
                        use_dyn_sb,
                        sfb_dyn,
                    )
                    for ii in cutlass.range_constexpr(16):
                        d_acc[ii] = out_d[ii]
        stg = nxt
        k128 = k128 + Int32(1)


@cute.jit
def _bvt_fc1_4w_qmma_6way(
    g_acc,
    u_acc,
    w1_base_e: Int64,
    n32_g: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    s_lut: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    k128_b: Int32,
    k128_e: Int32,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    hidden: cutlass.Constexpr[int],
    inter: cutlass.Constexpr[int],
    rate: Int32,
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    use_dyn_sb: cutlass.Constexpr[bool],
    sb64_dyn: Int64,
    sfb_dyn: Uint32,
):
    if rate == Int32(0):
        _bvt_fc1_4w_qmma_kloop(
            g_acc,
            u_acc,
            w1_base_e,
            n32_g,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            k128_b,
            k128_e,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            inter,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(1):
        _bvt_fc1_4w_qmma_kloop(
            g_acc,
            u_acc,
            w1_base_e,
            n32_g,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            k128_b,
            k128_e,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            inter,
            1,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(3):
        _bvt_fc1_4w_qmma_kloop(
            g_acc,
            u_acc,
            w1_base_e,
            n32_g,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            k128_b,
            k128_e,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            inter,
            3,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(5):
        _bvt_fc1_4w_qmma_kloop(
            g_acc,
            u_acc,
            w1_base_e,
            n32_g,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            k128_b,
            k128_e,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            inter,
            5,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(6):
        _bvt_fc1_4w_qmma_kloop(
            g_acc,
            u_acc,
            w1_base_e,
            n32_g,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            k128_b,
            k128_e,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            inter,
            6,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    else:
        _bvt_fc1_4w_qmma_kloop(
            g_acc,
            u_acc,
            w1_base_e,
            n32_g,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            k128_b,
            k128_e,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            inter,
            7,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )


@cute.jit
def _bvt_fc1_4w_qmma_dispatch(
    g_acc,
    u_acc,
    w1_base_e: Int64,
    n32_g: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    s_lut: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    k128_b: Int32,
    k128_e: Int32,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    hidden: cutlass.Constexpr[int],
    inter: cutlass.Constexpr[int],
    rate: Int32,
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    allow_dual2: cutlass.Constexpr[bool],
    allow_dual2_hi: cutlass.Constexpr[bool],
):
    if const_expr(not allow_dual2):
        _bvt_m16_stage_a_tok(
            s_a,
            s_sfa,
            s_tok,
            packed_a_i64,
            scale_flat_i64,
            tid,
            Int32(0),
            k128_b,
            hidden,
            128,
        )
        _bvt_fc1_4w_qmma_6way(
            g_acc,
            u_acc,
            w1_base_e,
            n32_g,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            k128_b,
            k128_e,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            inter,
            rate,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            False,
            Int64(0),
            Uint32(127),
        )
    else:
        r_hi, is_d2, r_lo, lo_off, lo_sfb, _, sb_bytes = _bvt_dual2_decode_meta(
            rate, allow_dual2_hi
        )
        n_planes = Int32(2) if is_d2 != Int32(0) else Int32(1)
        plane = Int32(0)
        while plane < n_planes:
            if plane > Int32(0):
                cute.arch.sync_threads()
            _bvt_m16_stage_a_tok(
                s_a,
                s_sfa,
                s_tok,
                packed_a_i64,
                scale_flat_i64,
                tid,
                Int32(0),
                k128_b,
                hidden,
                128,
            )
            p_base = w1_base_e if plane == Int32(0) else (w1_base_e + lo_off)
            p_lut = s_lut if plane == Int32(0) else (s_lut + Uint32(lut_entries))
            p_rate = r_hi if plane == Int32(0) else r_lo
            p_sfb = Uint32(127) if plane == Int32(0) else lo_sfb
            _bvt_fc1_4w_qmma_6way(
                g_acc,
                u_acc,
                p_base,
                n32_g,
                s_a,
                s_sfa,
                s_tok,
                p_lut,
                packed_a_i64,
                scale_flat_i64,
                k128_b,
                k128_e,
                tid,
                lane,
                ld_r,
                ld_c_hi,
                ld_swz,
                sfa_row_lane,
                hidden,
                inter,
                p_rate,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
                True,
                sb_bytes,
                p_sfb,
            )
            plane = plane + Int32(1)


@cute.jit
def _bvt_fc1_8w_qmma_6way(
    acc,
    w1_base_e: Int64,
    n32_0: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    s_lut: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    hidden: cutlass.Constexpr[int],
    n_n32_max: cutlass.Constexpr[int],
    rate: Int32,
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    use_dyn_sb: cutlass.Constexpr[bool],
    sb64_dyn: Int64,
    sfb_dyn: Uint32,
):
    if rate == Int32(0):
        _bvt_fc1_8w_qmma_kloop(
            acc,
            w1_base_e,
            n32_0,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            n_n32_max,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(1):
        _bvt_fc1_8w_qmma_kloop(
            acc,
            w1_base_e,
            n32_0,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            n_n32_max,
            1,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(3):
        _bvt_fc1_8w_qmma_kloop(
            acc,
            w1_base_e,
            n32_0,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            n_n32_max,
            3,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(5):
        _bvt_fc1_8w_qmma_kloop(
            acc,
            w1_base_e,
            n32_0,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            n_n32_max,
            5,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(6):
        _bvt_fc1_8w_qmma_kloop(
            acc,
            w1_base_e,
            n32_0,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            n_n32_max,
            6,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    else:
        _bvt_fc1_8w_qmma_kloop(
            acc,
            w1_base_e,
            n32_0,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            n_n32_max,
            7,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )


@cute.jit
def _bvt_fc1_8w_qmma_dispatch(
    acc,
    w1_base_e: Int64,
    n32_0: Int32,
    s_a: Uint32,
    s_sfa: Uint32,
    s_tok: Uint32,
    s_lut: Uint32,
    packed_a_i64: Int64,
    scale_flat_i64: Int64,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    hidden: cutlass.Constexpr[int],
    n_n32_max: cutlass.Constexpr[int],
    rate: Int32,
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    allow_dual2: cutlass.Constexpr[bool],
    allow_dual2_hi: cutlass.Constexpr[bool],
):
    if const_expr(not allow_dual2):
        _bvt_m16_stage_a_tok(
            s_a,
            s_sfa,
            s_tok,
            packed_a_i64,
            scale_flat_i64,
            tid,
            Int32(0),
            Int32(0),
            hidden,
            256,
        )
        _bvt_fc1_8w_qmma_6way(
            acc,
            w1_base_e,
            n32_0,
            s_a,
            s_sfa,
            s_tok,
            s_lut,
            packed_a_i64,
            scale_flat_i64,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            hidden,
            n_n32_max,
            rate,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            False,
            Int64(0),
            Uint32(127),
        )
    else:
        r_hi, is_d2, r_lo, lo_off, lo_sfb, _, sb_bytes = _bvt_dual2_decode_meta(
            rate, allow_dual2_hi
        )
        n_planes = Int32(2) if is_d2 != Int32(0) else Int32(1)
        plane = Int32(0)
        while plane < n_planes:
            if plane > Int32(0):
                cute.arch.sync_threads()
            _bvt_m16_stage_a_tok(
                s_a,
                s_sfa,
                s_tok,
                packed_a_i64,
                scale_flat_i64,
                tid,
                Int32(0),
                Int32(0),
                hidden,
                256,
            )
            p_base = w1_base_e if plane == Int32(0) else (w1_base_e + lo_off)
            p_lut = s_lut if plane == Int32(0) else (s_lut + Uint32(lut_entries))
            p_rate = r_hi if plane == Int32(0) else r_lo
            p_sfb = Uint32(127) if plane == Int32(0) else lo_sfb
            _bvt_fc1_8w_qmma_6way(
                acc,
                p_base,
                n32_0,
                s_a,
                s_sfa,
                s_tok,
                p_lut,
                packed_a_i64,
                scale_flat_i64,
                tid,
                lane,
                ld_r,
                ld_c_hi,
                ld_swz,
                sfa_row_lane,
                hidden,
                n_n32_max,
                p_rate,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
                True,
                sb_bytes,
                p_sfb,
            )
            plane = plane + Int32(1)


@cute.jit
def _bvt_fc2_qmma_6way(
    d_acc,
    w2_base_e: Int64,
    n32_w2: Int32,
    active_warp: cutlass.Boolean,
    s_a: Uint32,
    s_sfa: Uint32,
    s_pair: Uint32,
    s_lut: Uint32,
    inter_a_i64: Int64,
    inter_sf_i64: Int64,
    g_cnt: Int32,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    inter: cutlass.Constexpr[int],
    inter_pad: cutlass.Constexpr[int],
    rate: Int32,
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    n_threads: cutlass.Constexpr[int],
    use_dyn_sb: cutlass.Constexpr[bool],
    sb64_dyn: Int64,
    sfb_dyn: Uint32,
):
    if rate == Int32(0):
        _bvt_fc2_qmma_kloop(
            d_acc,
            w2_base_e,
            n32_w2,
            active_warp,
            s_a,
            s_sfa,
            s_pair,
            s_lut,
            inter_a_i64,
            inter_sf_i64,
            g_cnt,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            inter,
            inter_pad,
            0,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            n_threads,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(1):
        _bvt_fc2_qmma_kloop(
            d_acc,
            w2_base_e,
            n32_w2,
            active_warp,
            s_a,
            s_sfa,
            s_pair,
            s_lut,
            inter_a_i64,
            inter_sf_i64,
            g_cnt,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            inter,
            inter_pad,
            1,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            n_threads,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(3):
        _bvt_fc2_qmma_kloop(
            d_acc,
            w2_base_e,
            n32_w2,
            active_warp,
            s_a,
            s_sfa,
            s_pair,
            s_lut,
            inter_a_i64,
            inter_sf_i64,
            g_cnt,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            inter,
            inter_pad,
            3,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            n_threads,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(5):
        _bvt_fc2_qmma_kloop(
            d_acc,
            w2_base_e,
            n32_w2,
            active_warp,
            s_a,
            s_sfa,
            s_pair,
            s_lut,
            inter_a_i64,
            inter_sf_i64,
            g_cnt,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            inter,
            inter_pad,
            5,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            n_threads,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    elif rate == Int32(6):
        _bvt_fc2_qmma_kloop(
            d_acc,
            w2_base_e,
            n32_w2,
            active_warp,
            s_a,
            s_sfa,
            s_pair,
            s_lut,
            inter_a_i64,
            inter_sf_i64,
            g_cnt,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            inter,
            inter_pad,
            6,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            n_threads,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )
    else:
        _bvt_fc2_qmma_kloop(
            d_acc,
            w2_base_e,
            n32_w2,
            active_warp,
            s_a,
            s_sfa,
            s_pair,
            s_lut,
            inter_a_i64,
            inter_sf_i64,
            g_cnt,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            inter,
            inter_pad,
            7,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            n_threads,
            use_dyn_sb,
            sb64_dyn,
            sfb_dyn,
        )


@cute.jit
def _bvt_fc2_qmma_dispatch(
    d_acc,
    w2_base_e: Int64,
    n32_w2: Int32,
    active_warp: cutlass.Boolean,
    s_a: Uint32,
    s_sfa: Uint32,
    s_pair: Uint32,
    s_lut: Uint32,
    inter_a_i64: Int64,
    inter_sf_i64: Int64,
    g_cnt: Int32,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    sfa_row_lane: Int32,
    inter: cutlass.Constexpr[int],
    inter_pad: cutlass.Constexpr[int],
    rate: Int32,
    lut_entries: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str],
    rate_s_bits_packed: cutlass.Constexpr[int],
    n_threads: cutlass.Constexpr[int],
    allow_dual2: cutlass.Constexpr[bool],
    allow_dual2_hi: cutlass.Constexpr[bool],
):
    if const_expr(not allow_dual2):
        _bvt_m16_stage_a_inter(
            s_a,
            s_sfa,
            s_pair,
            inter_a_i64,
            inter_sf_i64,
            g_cnt,
            tid,
            Int32(0),
            Int32(0),
            inter_pad,
            n_threads,
        )
        _bvt_fc2_qmma_6way(
            d_acc,
            w2_base_e,
            n32_w2,
            active_warp,
            s_a,
            s_sfa,
            s_pair,
            s_lut,
            inter_a_i64,
            inter_sf_i64,
            g_cnt,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            inter,
            inter_pad,
            rate,
            lut_entries,
            sign_xor_mode,
            rate_s_bits_packed,
            n_threads,
            False,
            Int64(0),
            Uint32(127),
        )
    else:
        r_hi, is_d2, r_lo, lo_off, lo_sfb, _, sb_bytes = _bvt_dual2_decode_meta(
            rate, allow_dual2_hi
        )
        n_planes = Int32(2) if is_d2 != Int32(0) else Int32(1)
        plane = Int32(0)
        while plane < n_planes:
            if plane > Int32(0):
                cute.arch.sync_threads()
            _bvt_m16_stage_a_inter(
                s_a,
                s_sfa,
                s_pair,
                inter_a_i64,
                inter_sf_i64,
                g_cnt,
                tid,
                Int32(0),
                Int32(0),
                inter_pad,
                n_threads,
            )
            p_base = w2_base_e if plane == Int32(0) else (w2_base_e + lo_off)
            p_lut = s_lut if plane == Int32(0) else (s_lut + Uint32(lut_entries))
            p_rate = r_hi if plane == Int32(0) else r_lo
            p_sfb = Uint32(127) if plane == Int32(0) else lo_sfb
            _bvt_fc2_qmma_6way(
                d_acc,
                p_base,
                n32_w2,
                active_warp,
                s_a,
                s_sfa,
                s_pair,
                p_lut,
                inter_a_i64,
                inter_sf_i64,
                g_cnt,
                tid,
                lane,
                ld_r,
                ld_c_hi,
                ld_swz,
                sfa_row_lane,
                inter,
                inter_pad,
                p_rate,
                lut_entries,
                sign_xor_mode,
                rate_s_bits_packed,
                n_threads,
                True,
                sb_bytes,
                p_sfb,
            )
            plane = plane + Int32(1)


@cute.jit
def _bvt_fc1_finish_row_warp(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    pair_id: Int32,
    nt128: Int32,
    lane: Int32,
    ia_i64: Int64,
    isf_i64: Int64,
    *,
    inter_local: cutlass.Constexpr[int],
    inter_pad: cutlass.Constexpr[int],
    apply_h128_mid: cutlass.Constexpr[bool],
) -> None:
    """Unified FP32 -> [H128/H64] -> K32_PERM -> MXFP8 write for 128 cols (zero-pads tail-64!)."""
    if const_expr(apply_h128_mid):
        if const_expr((inter_local % 128) == 0):
            v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
        else:
            v0, v1, v2, v3 = b3_had128_or_64_warp4(
                v0,
                v1,
                v2,
                v3,
                lane,
                ((nt128 << Int32(7)) + Int32(128)) <= Int32(inter_local),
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
    col_abs = (nt128 << Int32(7)) + (lane << Int32(2))
    b3_st_global_u32(
        ia_i64 + Int64(pair_id) * Int64(inter_pad) + Int64(col_abs),
        b3_f32x4_to_e4m3x4(v0, v1, v2, v3, inv_s),
    )
    if (lane & Int32(7)) == Int32(0):
        b3_st_global_u8(
            isf_i64
            + Int64(pair_id) * Int64(inter_pad // 32)
            + Int64((nt128 << Int32(2)) + (lane >> Int32(3))),
            ue,
        )


# ---------------------------------------------------------------------------
# Scratch Layout & Split-K Planning
# ---------------------------------------------------------------------------


def _bvt_fc1_max_split_k(is_small_m: bool, hidden_size: int) -> int:
    if not is_small_m:
        return 1
    n_k64 = int(hidden_size) // 64
    return max(1, min(16, n_k64))


def bvt_decode_split_k_params(
    *,
    max_tokens: int,
    hidden_size: int,
    local_groups: int,
    rank_dim: int,
    group_width: int = 4096,
    experts: int = 384,
    shared_inter: int = 0,
    has_attn_fn: bool = True,
) -> tuple[int, int, int, int, int, int, int]:
    """Deterministic ``(fn_ctas, wo_a_split_k, router_split_k, sh_fc1_split_k, fc1_max_split_k, sh_n_step, max_group_rows)``."""
    m = int(max_tokens)
    is_small_m = m <= GB202_SMALL_M_MAX_TOKENS
    num_warps = 4 if is_small_m else 8
    max_group_rows = 8 if m <= 8 else 16
    grid_cap = 564 if is_small_m else 376
    can_n32_wo = (int(rank_dim) % 128 == 0) and (int(group_width) % 128 == 0)
    use_smallm_n32_wo_a = is_small_m and can_n32_wo
    use_midm_mxfp8_wo_a = (
        (not is_small_m)
        and (int(rank_dim) % 32 == 0)
        and (int(group_width) % 256 == 0)
        and (m <= 128)
    )
    use_midm_smem_x_router = (
        (not is_small_m)
        and (int(experts) % 16 == 0)
        and (int(hidden_size) % 64 == 0)
        and (m <= 128)
    )
    sh_n_step = 32 if int(shared_inter) > 0 else 16
    if (
        is_small_m
        and ((4 * int(hidden_size)) % 80 == 0)
        and (((4 * int(hidden_size)) // 80) % 64 == 0)
    ):
        fn_ctas = 80
    else:
        fn_ctas = _fn_ctas_for_hidden(hidden_size)
    fn0_ctas_p0 = fn_ctas if bool(has_attn_fn) else 0
    wo_n_step_init = (
        32 if (use_midm_mxfp8_wo_a or (not is_small_m) or use_smallm_n32_wo_a) else 16
    )
    wo_a_split_k = _wo_a_split_k(
        local_groups,
        rank_dim,
        grid_cap,
        group_width,
        num_warps,
        fn0_ctas_p0,
        n_step=32 if use_midm_mxfp8_wo_a else wo_n_step_init,
    )
    if (
        use_midm_smem_x_router
        and (int(experts) // 16 >= 16)
        and ((int(hidden_size) // 64) % 10 == 0)
        and ((int(experts) // 16) * 10 <= grid_cap)
    ):
        router_split_k = 10
    elif (
        use_midm_smem_x_router
        and (int(experts) // 16 >= 16)
        and ((int(hidden_size) // 64) % 5 == 0)
        and ((int(experts) // 16) * 5 <= grid_cap)
    ):
        router_split_k = 5
    else:
        router_split_k = _router_split_k(
            hidden_size,
            experts,
            num_warps,
            shared_inter,
            grid_cap,
            decouple_sh_fc1=True,
            fn_ctas_override=fn_ctas,
            n_step=16,
        )
    sh_fc1_split_k = _sh_fc1_split_k(
        hidden_size,
        shared_inter,
        num_warps,
        grid_cap if is_small_m else 192,
        n_step=sh_n_step,
    )
    fc1_max_split_k = _bvt_fc1_max_split_k(is_small_m, hidden_size)
    return (
        fn_ctas,
        wo_a_split_k,
        router_split_k,
        sh_fc1_split_k,
        fc1_max_split_k,
        sh_n_step,
        max_group_rows,
    )


@dataclass(frozen=True)
class BvtDecodeScratchLayout:
    """Deterministic caller-owned scratch layout for persistent BVT decode layers."""

    total_bytes: int
    sync_bytes: int
    work_bytes: int
    sync_cnt_off: int
    sync_sense_off: int
    sync_tree_off: int
    epoch_word_off: int
    wo_tmp_off: int
    wo_splitk_off: int
    wo_splitk_flags_off: int
    wo_local_off: int
    wo_tile_ready_off: int
    fn0_partials_off: int
    fn0_arrive_off: int
    fn1_partials_off: int
    fn1_arrive_off: int
    attn_pre_off: int
    attn_post_off: int
    attn_comb_off: int
    ffn_post_off: int
    ffn_comb_off: int
    y_pre_norm_off: int
    tile_sq_off: int
    y_ffn_norm_off: int
    y_ffn_fp8_off: int
    y_ffn_sf_off: int
    bvt_a_fp8_off: int
    bvt_a_sf_off: int
    router_partials_off: int
    router_counter_off: int
    router_logits_off: int
    topk_logits_off: int
    topk_ids_off: int
    topk_weights_off: int
    route_meta_off: int
    shared_inter_off: int
    shared_out_off: int
    sh_fc1_splitk_off: int
    sh_fc1_splitk_flags_off: int
    fc1_splitk_off: int
    fc1_splitk_flags_off: int
    moe_inter_fp8_off: int
    moe_inter_sf_off: int
    fc2_routes_off: int
    fc2_tile_arrive_off: int
    mlp_local_off: int
    mlp_tile_pushed_off: int
    ffn_dag_ctrl_off: int
    fc1_exp_cnt_off: int
    fc1_exp_sense_off: int
    resid_mid_off: int

    def spec(self, device: torch.device) -> ScratchBufferSpec:
        return scratch_buffer_spec(
            "decode_bvt_layer",
            nbytes=self.total_bytes,
            device=torch.device(device),
            alignment=SCRATCH_ALIGN_BYTES,
        )

    def work_spec(self, device: torch.device) -> ScratchBufferSpec:
        return scratch_buffer_spec(
            "decode_bvt_work",
            nbytes=self.work_bytes,
            device=torch.device(device),
            alignment=SCRATCH_ALIGN_BYTES,
        )


def compute_bvt_decode_scratch_layout(
    *,
    max_tokens: int,
    hidden_size: int,
    inter_local: int,
    experts: int,
    top_k: int,
    local_groups: int,
    rank_dim: int,
    group_width: int = 4096,
    shared_inter: int = 0,
    world_size: int = 1,
    transport: str | None = None,
    mlp_transport: str | None = None,
    wire_mode: str = "bf16",
    has_attn_fn: bool = True,
    run_ffn_fn: bool = True,
    num_banks: int = LAMPORT_NUM_BANKS,
    max_group_rows: int | None = None,
    wo_a_split_k: int | None = None,
    router_split_k: int | None = None,
    sh_fc1_split_k: int | None = None,
    fc1_split_k: int | None = None,
    fn_ctas_override: int | None = None,
    sh_n_step: int | None = None,
) -> BvtDecodeScratchLayout:
    """Compute exact 256B-aligned sync and transient workspace offsets for BVT decode."""
    del world_size, transport, mlp_transport, wire_mode, run_ffn_fn, num_banks
    (
        def_fn_ctas,
        def_wo_sk,
        def_r_sk,
        def_sh_sk,
        def_fc1_sk,
        def_sh_n_step,
        def_max_gr,
    ) = bvt_decode_split_k_params(
        max_tokens=max_tokens,
        hidden_size=hidden_size,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        experts=experts,
        shared_inter=shared_inter,
        has_attn_fn=has_attn_fn,
    )
    fn_ctas = def_fn_ctas if fn_ctas_override is None else int(fn_ctas_override)
    wo_sk = def_wo_sk if wo_a_split_k is None else int(wo_a_split_k)
    r_sk = def_r_sk if router_split_k is None else int(router_split_k)
    sh_sk = def_sh_sk if sh_fc1_split_k is None else int(sh_fc1_split_k)
    fc1_sk = def_fc1_sk if fc1_split_k is None else int(fc1_split_k)
    sh_step = def_sh_n_step if sh_n_step is None else int(sh_n_step)
    mgr = def_max_gr if max_group_rows is None else int(max_group_rows)

    m = int(max_tokens)
    h = int(hidden_size)
    num_tiles = h // TILE_COLS
    m_tiles = (m + 7) // 8
    max_pairs = m * int(top_k)
    inter_pad = ((int(inter_local) + 127) // 128) * 128
    n_n128 = (int(inter_local) + 127) // 128
    wo_n_blocks = int(local_groups) * (int(rank_dim) // 16)
    r_n_blocks = (int(experts) + 15) // 16
    sh_n_blocks = max(1, int(shared_inter) // sh_step)
    sh_elem_per_mt = 512 if sh_step == 32 else 256

    cursor = 0

    def alloc(nbytes: int) -> int:
        nonlocal cursor
        off = cursor
        cursor = align_up(cursor + max(int(nbytes), 16), SCRATCH_ALIGN_BYTES)
        return off

    # Self-resetting zero-initialized sync/control region [0 .. sync_bytes)
    sync_cnt_off = alloc(_NUM_PERSISTENT_BARRIERS * 128)
    sync_sense_off = alloc(_NUM_PERSISTENT_BARRIERS * 128)
    sync_tree_off = alloc(16 * 128)
    epoch_word_off = alloc(384)
    wo_splitk_flags_off = alloc(wo_n_blocks * 128)
    wo_tile_ready_off = alloc((2 * num_tiles + 4) * 128)
    fn0_arrive_off = alloc(4 * 128)
    fn1_arrive_off = alloc(4 * 128)
    router_counter_off = alloc(
        max(
            (r_n_blocks + 4) * 4,
            (r_n_blocks + 6) * 128,
            ((int(experts) * 4 + 127) // 128) * 128 + 18 * 128,
        )
    )
    sh_fc1_splitk_flags_off = alloc(sh_n_blocks * 128)
    fc1_splitk_slots = (
        max(_BVT_FC1_SPLITK_BUF_SLOTS, max_pairs * n_n128) if fc1_sk > 1 else 1
    )
    fc1_splitk_flags_off = alloc(fc1_splitk_slots * 128)
    fc2_tile_arrive_off = alloc(num_tiles * 128)
    mlp_tile_pushed_off = alloc((num_tiles + 4) * 128)
    ffn_dag_ctrl_off = alloc(16 * 128)
    fc1_exp_cnt_off = alloc(max_pairs * 128)
    fc1_exp_sense_off = alloc(max_pairs * 128)
    sync_bytes = cursor

    # Ephemeral data workspace (0-based in work_ptr; no zero-init required)
    wcursor = 0

    def walloc(nbytes: int) -> int:
        nonlocal wcursor
        off = wcursor
        wcursor = align_up(wcursor + max(int(nbytes), 16), SCRATCH_ALIGN_BYTES)
        return off

    wo_tmp_off = walloc(m * int(local_groups) * int(rank_dim) * 2)
    wo_local_off = walloc(m * h * 2)
    fn0_partials_off = walloc(m * fn_ctas * MHC_PARTIAL_STRIDE * 4)
    fn1_partials_off = walloc(m * fn_ctas * MHC_PARTIAL_STRIDE * 4)
    attn_pre_off = walloc(m * 4 * 4)
    attn_post_off = walloc(m * 4 * 4)
    attn_comb_off = walloc(m * 16 * 4)
    ffn_post_off = walloc(m * 4 * 4)
    ffn_comb_off = walloc(m * 16 * 4)
    y_pre_norm_off = walloc(m * h * 2)
    tile_sq_off = walloc(m * num_tiles * 4)
    y_ffn_norm_off = walloc(m * h * 2)
    y_ffn_fp8_off = walloc(m * h)
    y_ffn_sf_off = walloc(m * (h // 32))
    if int(shared_inter) > 0:
        bvt_a_fp8_off = walloc(m * h)
        bvt_a_sf_off = walloc(m * (h // 32))
    else:
        bvt_a_fp8_off = y_ffn_fp8_off
        bvt_a_sf_off = y_ffn_sf_off
    topk_logits_off = walloc(max_pairs * 4)
    topk_ids_off = walloc(max_pairs * 4)
    topk_weights_off = walloc(max_pairs * 4)
    route_meta_off = walloc((1 + (2 + mgr) * max_pairs) * 4)
    shared_inter_off = walloc(max(1, m * int(shared_inter)) * 2)
    shared_out_off = walloc(m * h * 2)
    moe_inter_fp8_off = walloc(max_pairs * inter_pad)
    moe_inter_sf_off = walloc(max_pairs * (inter_pad // 32))
    woa_quant_bytes = align_up(
        m * int(local_groups) * int(group_width), SCRATCH_ALIGN_BYTES
    ) + align_up(
        m * int(local_groups) * max(1, int(group_width) // 32), SCRATCH_ALIGN_BYTES
    )
    fc2_routes_off = walloc(max(max_pairs * h * 2, woa_quant_bytes))
    resid_mid_off = walloc(m * 4 * h * 2)

    # Barrier-disjoint phase union: Branch A (Phase 0 wo_splitk) vs Branch B (Phase 2-4)
    union_base = wcursor
    wo_n32_blocks = int(local_groups) * max(1, int(rank_dim) // 32)
    wo_splitk_slots = max(
        wo_n_blocks * wo_sk,
        (wo_n32_blocks * max(wo_sk, 8) * 2) if wo_sk > 1 else wo_n_blocks,
        640 if wo_sk > 1 else wo_n_blocks,
    )
    wo_splitk_off = union_base
    branch_a_end = align_up(
        union_base + max(wo_splitk_slots * m_tiles * 128 * 4, 16), SCRATCH_ALIGN_BYTES
    )

    wcursor = union_base
    r_n_blocks_32 = (int(experts) + 31) // 32
    r_partials_base_bytes = align_up(
        max(r_n_blocks * 128, r_n_blocks_32 * 256) * r_sk * m_tiles * 4,
        256,
    )
    router_partials_off = walloc(
        r_partials_base_bytes + 8 * int(experts) * 12 + int(experts) * 2 * 4
    )
    router_logits_off = walloc(m * int(experts) * 4)
    sh_fc1_splitk_off = walloc(
        (sh_n_blocks * sh_sk * m_tiles * sh_elem_per_mt * 4)
        if (int(shared_inter) > 0 and sh_sk > 1)
        else 16
    )
    # BVT SmallM N128 split-K buffer: 256 FP32 (128 Gate + 128 Up) per (slot, row).
    fc1_splitk_off = walloc(
        (_BVT_FC1_SPLITK_BUF_SLOTS * mgr * 256 * 4) if fc1_sk > 1 else 16
    )
    mlp_local_off = walloc(m * h * 2)
    wcursor = max(branch_a_end, wcursor)
    work_bytes = wcursor

    return BvtDecodeScratchLayout(
        total_bytes=sync_bytes + work_bytes,
        sync_bytes=sync_bytes,
        work_bytes=work_bytes,
        sync_cnt_off=sync_cnt_off,
        sync_sense_off=sync_sense_off,
        sync_tree_off=sync_tree_off,
        epoch_word_off=epoch_word_off,
        wo_tmp_off=wo_tmp_off,
        wo_splitk_off=wo_splitk_off,
        wo_splitk_flags_off=wo_splitk_flags_off,
        wo_local_off=wo_local_off,
        wo_tile_ready_off=wo_tile_ready_off,
        fn0_partials_off=fn0_partials_off,
        fn0_arrive_off=fn0_arrive_off,
        fn1_partials_off=fn1_partials_off,
        fn1_arrive_off=fn1_arrive_off,
        attn_pre_off=attn_pre_off,
        attn_post_off=attn_post_off,
        attn_comb_off=attn_comb_off,
        ffn_post_off=ffn_post_off,
        ffn_comb_off=ffn_comb_off,
        y_pre_norm_off=y_pre_norm_off,
        tile_sq_off=tile_sq_off,
        y_ffn_norm_off=y_ffn_norm_off,
        y_ffn_fp8_off=y_ffn_fp8_off,
        y_ffn_sf_off=y_ffn_sf_off,
        bvt_a_fp8_off=bvt_a_fp8_off,
        bvt_a_sf_off=bvt_a_sf_off,
        router_partials_off=router_partials_off,
        router_counter_off=router_counter_off,
        router_logits_off=router_logits_off,
        topk_logits_off=topk_logits_off,
        topk_ids_off=topk_ids_off,
        topk_weights_off=topk_weights_off,
        route_meta_off=route_meta_off,
        shared_inter_off=shared_inter_off,
        shared_out_off=shared_out_off,
        sh_fc1_splitk_off=sh_fc1_splitk_off,
        sh_fc1_splitk_flags_off=sh_fc1_splitk_flags_off,
        fc1_splitk_off=fc1_splitk_off,
        fc1_splitk_flags_off=fc1_splitk_flags_off,
        moe_inter_fp8_off=moe_inter_fp8_off,
        moe_inter_sf_off=moe_inter_sf_off,
        fc2_routes_off=fc2_routes_off,
        fc2_tile_arrive_off=fc2_tile_arrive_off,
        mlp_local_off=mlp_local_off,
        mlp_tile_pushed_off=mlp_tile_pushed_off,
        ffn_dag_ctrl_off=ffn_dag_ctrl_off,
        fc1_exp_cnt_off=fc1_exp_cnt_off,
        fc1_exp_sense_off=fc1_exp_sense_off,
        resid_mid_off=resid_mid_off,
    )


def init_bvt_decode_scratch(
    scratch: torch.Tensor, layout: BvtDecodeScratchLayout
) -> None:
    """Zero-initialize only the self-resetting control counters once before first launch."""
    if scratch.numel() * scratch.element_size() < layout.sync_bytes:
        raise ValueError(
            f"BVT decode sync scratch too small: need {layout.sync_bytes} B, got "
            f"{scratch.numel() * scratch.element_size()} B"
        )
    scratch.view(torch.uint8).narrow(0, 0, layout.sync_bytes).zero_()


# ---------------------------------------------------------------------------
# Single-Launch Monolithic Persistent BVT Decode Megakernel
# ---------------------------------------------------------------------------


class BvtDecodeLayerKernel:
    """Single-launch SM120 persistent post-attention decode megakernel for BVT HYB-E4M3."""

    def __init__(
        self,
        *,
        hidden_size: int = 5120,
        inter_local: int = 1152,
        experts: int = 384,
        top_k: int = 6,
        local_groups: int = 4,
        rank_dim: int = 1024,
        group_width: int = 4096,
        shared_inter: int = 0,
        world_size: int = 2,
        rank: int = 0,
        max_tokens: int = 16,
        tile_layout: str = "hyb_n32k64",
        sign_xor_mode: str = "hash_msb_d2",
        w1_sign_xor_mode: str | None = None,
        w2_sign_xor_mode: str | None = None,
        allow_dual2_w1: bool = False,
        allow_dual2_w2: bool = False,
        allow_dual2_hi_w1: bool = False,
        allow_dual2_hi_w2: bool = False,
        lut_entries: int = 4096,
        apply_h128_in: bool = True,
        apply_h128_mid: bool = True,
        rate_k_step: tuple[int, ...] = _BVT_N32K64_RATE_K_STEP,
        rate_s_bits: tuple[int, ...] = N32K64_RATE_SBITS_FLAGSHIP,
        rate_s_bits_packed: int | None = None,
        transport: str | None = None,
        mlp_transport: str | None = None,
        wire_mode: str = "bf16",
        epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
        has_attn_fn: bool = True,
        run_ffn_fn: bool = True,
        write_stream_mean: bool = False,
        has_token_scale: bool = False,
        fuse_inv_rope: bool = True,
        head_dim: int = 512,
        nope_dim: int = 448,
        rope_dim: int = 64,
        fn_is_bf16: bool = False,
        norm_is_bf16: bool = True,
        score_func: str = "sigmoid",
        renormalize: bool = True,
        has_correction_bias: bool = True,
        has_image_bias: bool = False,
        has_valid_tokens: bool = False,
        bias_is_bf16: bool = False,
        rms_eps: float = 1e-20,
        hc_eps: float = 1e-6,
        norm_eps: float = 1e-6,
        sinkhorn_iters: int = 20,
        swiglu_limit: float | None = None,
        emit_next_mxfp8: bool = True,
        num_banks: int = LAMPORT_NUM_BANKS,
        ffn_only: bool = False,
        use_mhc: bool = True,
        use_pdl: bool = True,
    ) -> None:
        if epilogue_mode not in VALID_EPILOGUE_MODES:
            raise ValueError(f"invalid epilogue_mode {epilogue_mode!r}")
        if str(tile_layout) != "hyb_n32k64":
            raise ValueError(
                f"BvtDecodeLayerKernel requires tile_layout='hyb_n32k64', got {tile_layout!r}"
            )
        if str(sign_xor_mode) not in _BVT_HYB_SIGN_XOR_MODES:
            raise ValueError(
                f"BvtDecodeLayerKernel requires sign_xor_mode in {sorted(_BVT_HYB_SIGN_XOR_MODES)}, "
                f"got {sign_xor_mode!r}"
            )
        eff_w1_xor = str(
            sign_xor_mode if w1_sign_xor_mode is None else w1_sign_xor_mode
        )
        eff_w2_xor = str(
            sign_xor_mode if w2_sign_xor_mode is None else w2_sign_xor_mode
        )
        if eff_w1_xor not in _BVT_HYB_SIGN_XOR_MODES:
            raise ValueError(
                f"BvtDecodeLayerKernel requires w1_sign_xor_mode in {sorted(_BVT_HYB_SIGN_XOR_MODES)}, "
                f"got {eff_w1_xor!r}"
            )
        if eff_w2_xor not in _BVT_HYB_SIGN_XOR_MODES:
            raise ValueError(
                f"BvtDecodeLayerKernel requires w2_sign_xor_mode in {sorted(_BVT_HYB_SIGN_XOR_MODES)}, "
                f"got {eff_w2_xor!r}"
            )
        eff_d2_hi_w1 = bool(allow_dual2_hi_w1)
        eff_d2_w1 = bool(allow_dual2_w1 or eff_d2_hi_w1)
        eff_d2_hi_w2 = bool(allow_dual2_hi_w2)
        eff_d2_w2 = bool(allow_dual2_w2 or eff_d2_hi_w2)
        if eff_d2_w1 and eff_w1_xor != "pair_msb_swap":
            raise ValueError(
                f"BvtDecodeLayerKernel allow_dual2_w1=True requires w1_sign_xor_mode='pair_msb_swap', "
                f"got {eff_w1_xor!r}"
            )
        if eff_d2_w2 and eff_w2_xor != "pair_msb_swap":
            raise ValueError(
                f"BvtDecodeLayerKernel allow_dual2_w2=True requires w2_sign_xor_mode='pair_msb_swap', "
                f"got {eff_w2_xor!r}"
            )
        if int(lut_entries) != 4096:
            raise ValueError(
                f"BvtDecodeLayerKernel requires lut_entries=4096 (8 KiB P1_8K_D2), got {lut_entries}"
            )
        ks_tuple = tuple(int(x) for x in rate_k_step)
        if ks_tuple != _BVT_N32K64_RATE_K_STEP:
            raise ValueError(
                f"BvtDecodeLayerKernel requires rate_k_step={_BVT_N32K64_RATE_K_STEP}, got {ks_tuple!r}"
            )
        if rate_s_bits_packed is not None:
            s_packed = int(rate_s_bits_packed)
            sb_tuple = unpack_n32k64_rate_sbits(s_packed)
            if pack_n32k64_rate_sbits(sb_tuple) != s_packed:
                raise ValueError(f"invalid rate_s_bits_packed={s_packed}")
        else:
            sb_tuple = tuple(int(x) for x in rate_s_bits)
            s_packed = pack_n32k64_rate_sbits(sb_tuple)

        validate_decode_geometry(
            backend=("bvt_ffn" if ffn_only else "bvt"),
            hidden_size=hidden_size,
            inter_local=inter_local,
            experts=experts,
            top_k=top_k,
            local_groups=local_groups,
            rank_dim=rank_dim,
            group_width=group_width,
            shared_inter=shared_inter,
            world_size=world_size,
            rank=rank,
            max_tokens=max_tokens,
            fuse_inv_rope=fuse_inv_rope,
            head_dim=head_dim,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            has_attn_fn=has_attn_fn,
            check_wo=(not ffn_only),
        )
        eff_transport, eff_mlp_transport, eff_wire_mode = (
            resolve_and_validate_tile_ar_config(
                world_size=world_size,
                rank=rank,
                transport=transport,
                wire_mode=wire_mode,
                mlp_transport=mlp_transport,
                check_mlp_transport=True,
            )
        )

        self.hidden_size = int(hidden_size)
        self.num_tiles = self.hidden_size // TILE_COLS
        self.inter_local = int(inter_local)
        self.inter_pad = ((self.inter_local + 127) // 128) * 128
        self.n64_tail = (self.inter_local % 128) == 64
        self.n_n128_tiles = (self.inter_local + 127) // 128
        self.n_k64_fc1 = self.hidden_size // 64
        self.n_k128_fc1 = self.hidden_size // 128
        self.n_k64_fc2 = self.inter_local // 64
        self.n_k128_fc2 = (self.inter_local + 127) // 128
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.local_groups = int(local_groups)
        self.rank_dim = int(rank_dim)
        self.group_width = int(group_width)
        self.shared_inter = int(shared_inter)
        self.has_shared_expert = self.shared_inter > 0
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.max_tokens = int(max_tokens)
        self.tile_layout = str(tile_layout)
        self.sign_xor_mode = str(sign_xor_mode)
        self.w1_sign_xor_mode = eff_w1_xor
        self.w2_sign_xor_mode = eff_w2_xor
        self.allow_dual2_w1 = eff_d2_w1
        self.allow_dual2_w2 = eff_d2_w2
        self.allow_dual2_hi_w1 = eff_d2_hi_w1
        self.allow_dual2_hi_w2 = eff_d2_hi_w2
        self.lut_entries = int(lut_entries)
        self.apply_h128_in = bool(apply_h128_in)
        self.apply_h128_mid = bool(apply_h128_mid)
        self.rate_k_step = ks_tuple
        self.rate_s_bits = sb_tuple
        self.rate_s_bits_packed = s_packed
        self.transport = eff_transport
        self.mlp_transport = eff_mlp_transport
        self.wire_mode = eff_wire_mode
        self.mlp_wire_mode = "bf16" if self.mlp_transport != "rsag" else self.wire_mode
        self.epilogue_mode = int(epilogue_mode)
        self.has_attn_fn = bool(has_attn_fn)
        self.run_ffn_fn = bool(run_ffn_fn)
        self.write_stream_mean = bool(write_stream_mean)
        self.has_token_scale = bool(has_token_scale)
        self.fuse_inv_rope = bool(fuse_inv_rope)
        self.head_dim = int(head_dim)
        self.nope_dim = int(nope_dim)
        self.rope_dim = int(rope_dim)
        self.fn_is_bf16 = bool(fn_is_bf16)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.score_func = str(score_func)
        self.renormalize = bool(renormalize)
        self.has_correction_bias = bool(has_correction_bias)
        self.has_image_bias = bool(has_image_bias)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.bias_is_bf16 = bool(bias_is_bf16)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.norm_eps = float(norm_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        self.emit_next_mxfp8 = bool(emit_next_mxfp8)
        if int(num_banks) < 1:
            raise ValueError(
                f"BvtDecodeLayerKernel requires num_banks >= 1, got {num_banks}"
            )
        self.num_banks = int(num_banks)
        self.ffn_only = bool(ffn_only)
        self.use_mhc = bool(use_mhc)
        if not self.use_mhc:
            if not self.ffn_only:
                raise ValueError(
                    "BvtDecodeLayerKernel use_mhc=False requires ffn_only=True"
                )
            if self.write_stream_mean:
                raise ValueError(
                    "BvtDecodeLayerKernel use_mhc=False does not support write_stream_mean=True"
                )
            self.has_attn_fn = False
            self.run_ffn_fn = False
        self.use_pdl = bool(use_pdl)

        # Dual-occupancy GB202 regime selection.
        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        can_n32_wo = (self.rank_dim % 128 == 0) and (self.group_width % 128 == 0)
        self.use_mxfp8_wo_a = False
        self.use_mxfp8_wo_b = can_n32_wo
        self.use_mxfp8_sh_down = self.has_shared_expert
        self.use_smallm_n32_wo_a = self.is_small_m and can_n32_wo
        self.use_smallm_smem_wo_b = self.is_small_m and self.use_mxfp8_wo_b
        self.use_midm_mxfp8_wo_a = (
            (not self.is_small_m)
            and (self.rank_dim % 32 == 0)
            and (self.group_width % 256 == 0)
            and (self.max_tokens <= 128)
        )
        self.use_midm_smem_x_wo_b = (
            (not self.is_small_m)
            and self.use_mxfp8_wo_b
            and (self.hidden_size % 32 == 0)
            and (self.rank_dim % 128 == 0)
            and (self.max_tokens <= 128)
        )
        self.use_midm_smem_x_router = (
            (not self.is_small_m)
            and (self.experts % 16 == 0)
            and (self.hidden_size % 64 == 0)
            and (self.max_tokens <= 128)
        )
        self.wob_direct_push_rsag = False
        self.target_ctas_per_sm = 3 if self.is_small_m else 2
        self.num_warps = 4 if self.is_small_m else 8
        self.threads = self.num_warps * 32
        self.max_rregcount = (
            GB202_SMALL_M_MAX_REGS if self.is_small_m else GB202_MID_M_MAX_REGS
        )
        self.smem_limit = (
            GB202_SMALL_M_SMEM_LIMIT if self.is_small_m else GB202_MID_M_SMEM_LIMIT
        )

        self.use_register_dispatch = (
            self.max_tokens <= 8 and (self.max_tokens * self.top_k) <= 64
        )
        self.max_pairs = self.max_tokens * self.top_k
        (
            self.fn_ctas,
            self.wo_a_split_k,
            self.router_split_k,
            self.sh_fc1_split_k,
            self.fc1_max_split_k,
            self.sh_n_step,
            self.max_group_rows,
        ) = bvt_decode_split_k_params(
            max_tokens=self.max_tokens,
            hidden_size=self.hidden_size,
            local_groups=self.local_groups,
            rank_dim=self.rank_dim,
            group_width=self.group_width,
            experts=self.experts,
            shared_inter=self.shared_inter,
            has_attn_fn=self.has_attn_fn,
        )
        self.fc1_split_k = self.fc1_max_split_k

        # Exact SMEM layout with immortal 8,192 B P1_8K_D2 LUT!
        lpt_bytes = (2 * self.experts + self.max_tokens + 16 + 2 * self.max_pairs) * 4
        wo_partials_bytes = (2 * self.num_warps * 128) * 4
        if self.is_small_m:
            fc1_2row_need = 2 * self.hidden_size + 2560
            fc2_2row_need = 2 * self.inter_local + 1536
            cand_2row = max(
                15360, fc1_2row_need, fc2_2row_need, lpt_bytes, wo_partials_bytes
            )
            cand_2row = ((cand_2row + 255) // 256) * 256
            if cand_2row + _BVT_LUT_BYTES + 1280 <= self.smem_limit:
                self.can_dual_row_fc1 = True
                self.can_dual_row_fc2 = True
                self.work_smem_limit = cand_2row
            else:
                self.can_dual_row_fc1 = False
                self.can_dual_row_fc2 = fc2_2row_need <= 15360
                fc1_1row_need = self.hidden_size + 2560
                cand_1row = max(15360, fc1_1row_need, lpt_bytes, wo_partials_bytes)
                self.work_smem_limit = ((cand_1row + 255) // 256) * 256
            self.lut_offset = self.work_smem_limit
            self.ctrl_offset = self.lut_offset + _BVT_LUT_BYTES
        else:
            self.can_dual_row_fc1 = False
            self.can_dual_row_fc2 = False
            self.work_smem_limit = 34048
            self.lut_offset = 34048
            min_midm_p02 = max(
                self.lut_offset + _BVT_LUT_BYTES,
                38144 if self.max_tokens <= 64 else 42240,
                lpt_bytes,
                wo_partials_bytes,
            )
            self.ctrl_offset = ((min_midm_p02 + 255) // 256) * 256

        self.pair_smem_off = self.ctrl_offset + 64
        self.tok_smem_off = self.ctrl_offset + 192
        self.batch_exp_smem_off = self.ctrl_offset + 64
        self.batch_cnt_smem_off = self.ctrl_offset + 80
        self.batch_pairs_smem_off = self.ctrl_offset + 192
        self.smem_bytes = ((self.ctrl_offset + 1280 + 255) // 256) * 256
        self.smem_words = self.smem_bytes // 4
        if self.smem_bytes > self.smem_limit:
            raise ValueError(
                f"BvtDecodeLayerKernel SMEM ({self.smem_bytes} B) exceeds GB202 "
                f"{self.target_ctas_per_sm}-CTA/SM limit ({self.smem_limit} B)!"
            )

    def scratch_layout(self) -> BvtDecodeScratchLayout:
        return compute_bvt_decode_scratch_layout(
            max_tokens=self.max_tokens,
            hidden_size=self.hidden_size,
            inter_local=self.inter_local,
            experts=self.experts,
            top_k=self.top_k,
            local_groups=self.local_groups,
            rank_dim=self.rank_dim,
            group_width=self.group_width,
            shared_inter=self.shared_inter,
            world_size=self.world_size,
            transport=self.transport,
            mlp_transport=self.mlp_transport,
            wire_mode=self.wire_mode,
            has_attn_fn=self.has_attn_fn,
            run_ffn_fn=self.run_ffn_fn,
            num_banks=self.num_banks,
            max_group_rows=self.max_group_rows,
            wo_a_split_k=self.wo_a_split_k,
            router_split_k=self.router_split_k,
            sh_fc1_split_k=self.sh_fc1_split_k,
            fc1_split_k=self.fc1_max_split_k,
            fn_ctas_override=self.fn_ctas,
            sh_n_step=self.sh_n_step,
        )

    @cute.jit
    def _run_bvt_fc1_smallm_task(
        self,
        bvt_a_fp8_ptr: cute.Pointer,
        bvt_a_sf_ptr: cute.Pointer,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        moe_inter_fp8_ptr: cute.Pointer,
        moe_inter_sf_ptr: cute.Pointer,
        fc1_splitk_ptr: cute.Pointer,
        fc1_splitk_flags_ptr: cute.Pointer,
        smem_base: Int32,
        s_lut: Uint32,
        smem_flag: cute.Tensor,
        expert_g: Int32,
        nt128: Int32,
        k_sp: Int32,
        eff_fc1_sk: Int32,
        base_task: Int32,
        g_cnt: Int32,
        rows: Int32,
        pair_ids_smem: Int32,
        tok_ids_smem: Int32,
        tid: Int32,
    ) -> None:
        """SmallM (4-warp = 128T) Hybrid BVT FC1: 1-row, 2-row Dual-Dot, or 4W-QMMA + unified H128/H64 MXFP8."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        t4 = lane & Int32(3)
        r_in_8 = lane >> Int32(2)

        rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(expert_g)))
        e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(expert_g) * Int64(8))
        w1_base_e = Int64(w1_codes_ptr.toint()) + e_off
        a_i64 = Int64(bvt_a_fp8_ptr.toint())
        sf_i64 = Int64(bvt_a_sf_ptr.toint())
        ia_i64 = Int64(moe_inter_fp8_ptr.toint())
        isf_i64 = Int64(moe_inter_sf_ptr.toint())
        sk_i64 = Int64(fc1_splitk_ptr.toint())
        rsg_base = Int64(w1_scales_ptr.toint()) + (
            Int64(expert_g) * Int64(2 * self.inter_local) + Int64(nt128 << Int32(7))
        ) * Int64(2)
        rsu_base = rsg_base + Int64(self.inter_local * 2)

        n_k64 = Int32(self.n_k64_fc1)
        n_n32_inter = Int32(self.inter_local // 32)
        exact_n128 = (self.inter_local % 128) == 0
        is_tail64 = (
            cutlass.Boolean(False)
            if const_expr(exact_n128)
            else ((nt128 * Int32(4) + Int32(4)) > n_n32_inter)
        )
        sb64_dyn = _p8k_sb_bytes_dyn(rate)
        sb64_stride = Int64(n_k64) * sb64_dyn
        u_stride = Int64(n_n32_inter) * sb64_stride

        use_direct_1 = (g_cnt == Int32(1)) and (rows <= Int32(8))
        use_direct_2 = (
            (g_cnt == Int32(2)) and (rows <= Int32(8))
            if const_expr(self.can_dual_row_fc1)
            else cutlass.Boolean(False)
        )
        use_splitk = (
            (eff_fc1_sk > Int32(1))
            if const_expr(self.fc1_max_split_k > 1)
            else cutlass.Boolean(False)
        )

        if use_direct_1:
            k64_b = (k_sp * n_k64) // eff_fc1_sk if use_splitk else Int32(0)
            k64_e = ((k_sp + Int32(1)) * n_k64) // eff_fc1_sk if use_splitk else n_k64
            k64_len = k64_e - k64_b
            chunk_bytes = k64_len << Int32(6)
            chunk_k32 = k64_len << Int32(1)
            s_x0 = Uint32(smem_base)
            s_sf0 = s_x0 + Uint32(((chunk_bytes + Int32(15)) // Int32(16)) * Int32(16))
            s_part = s_sf0 + Uint32(((chunk_k32 + Int32(15)) // Int32(16)) * Int32(16))
            tok0 = b3_ld_shared_i32(Uint32(tok_ids_smem))
            n_v4 = chunk_bytes >> Int32(4)
            src_x0 = (
                a_i64 + Int64(tok0) * Int64(self.hidden_size) + Int64(k64_b << Int32(6))
            )
            vi = tid
            while vi < n_v4:
                v0, v1, v2, v3 = ld_global_v4_u32(src_x0 + Int64(vi) * Int64(16))
                b33_st_shared_v4_u32(s_x0 + Uint32(vi << Int32(4)), v0, v1, v2, v3)
                vi += Int32(128)
            src_sf0 = (
                sf_i64
                + Int64(tok0) * Int64(self.hidden_size // 32)
                + Int64(k64_b << Int32(1))
            )
            si = tid
            while si < chunk_k32:
                b3_st_shared_u8(
                    s_sf0 + Uint32(si), Uint32(ld_global_u8(src_sf0 + Int64(si)))
                )
                si += Int32(128)
            cute.arch.sync_threads()

            # Single unified loop over Gate/Up (and tail-64): 1x dispatch instead of 3x!
            n_gu = Int32(1) if is_tail64 else Int32(2)
            gu_i = Int32(0)
            while gu_i < n_gu:
                is_up_w = (warp >> Int32(1)) if is_tail64 else gu_i
                n32_loc = (warp & Int32(1)) if is_tail64 else warp
                n32_abs = nt128 * Int32(4) + n32_loc
                base_n32 = (
                    w1_base_e
                    + Int64(n32_abs) * sb64_stride
                    + (u_stride if is_up_w != Int32(0) else Int64(0))
                )
                a0, a1, a2, a3 = _bvt_n32k64_dec_1row_dispatch(
                    base_n32,
                    s_x0,
                    s_sf0,
                    s_lut,
                    k64_b,
                    k64_b,
                    k64_e,
                    Int32(1),
                    lane,
                    rate,
                    self.lut_entries,
                    self.w1_sign_xor_mode,
                    self.rate_s_bits_packed,
                    self.allow_dual2_w1,
                    self.allow_dual2_hi_w1,
                )
                a0 = a0 + b3_shfl_xor_f32(a0, 1)
                a0 = a0 + b3_shfl_xor_f32(a0, 2)
                a1 = a1 + b3_shfl_xor_f32(a1, 1)
                a1 = a1 + b3_shfl_xor_f32(a1, 2)
                a2 = a2 + b3_shfl_xor_f32(a2, 1)
                a2 = a2 + b3_shfl_xor_f32(a2, 2)
                a3 = a3 + b3_shfl_xor_f32(a3, 1)
                a3 = a3 + b3_shfl_xor_f32(a3, 2)
                if t4 == Int32(0):
                    p_off = (
                        (Int32(128) if is_up_w != Int32(0) else Int32(0))
                        + n32_loc * Int32(32)
                        + r_in_8
                    )
                    b3_st_shared_f32(s_part + Uint32(p_off << Int32(2)), a0)
                    b3_st_shared_f32(
                        s_part + Uint32((p_off + Int32(8)) << Int32(2)), a1
                    )
                    b3_st_shared_f32(
                        s_part + Uint32((p_off + Int32(16)) << Int32(2)), a2
                    )
                    b3_st_shared_f32(
                        s_part + Uint32((p_off + Int32(24)) << Int32(2)), a3
                    )
                gu_i += Int32(1)
            if is_tail64 and tid < Int32(64):
                b3_st_shared_f32(
                    s_part + Uint32((Int32(64) + tid) << Int32(2)), Float32(0.0)
                )
                b3_st_shared_f32(
                    s_part + Uint32((Int32(192) + tid) << Int32(2)), Float32(0.0)
                )
            cute.arch.sync_threads()

            if not use_splitk:
                if warp == Int32(0):
                    col = lane << Int32(2)
                    g0, g1, g2, g3 = b3_ld_shared_v4_f32(
                        s_part + Uint32(col << Int32(2))
                    )
                    u0, u1, u2, u3 = b3_ld_shared_v4_f32(
                        s_part + Uint32((Int32(128) + col) << Int32(2))
                    )
                    c_ok = (
                        True
                        if const_expr(exact_n128)
                        else (((nt128 << Int32(7)) + col) < Int32(self.inter_local))
                    )
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    v2 = Float32(0.0)
                    v3 = Float32(0.0)
                    if const_expr(exact_n128) or c_ok:
                        sg0 = b3_ld_nc_f16_as_f32(rsg_base + Int64(col) * Int64(2))
                        sg1 = b3_ld_nc_f16_as_f32(
                            rsg_base + Int64(col + Int32(1)) * Int64(2)
                        )
                        sg2 = b3_ld_nc_f16_as_f32(
                            rsg_base + Int64(col + Int32(2)) * Int64(2)
                        )
                        sg3 = b3_ld_nc_f16_as_f32(
                            rsg_base + Int64(col + Int32(3)) * Int64(2)
                        )
                        su0 = b3_ld_nc_f16_as_f32(rsu_base + Int64(col) * Int64(2))
                        su1 = b3_ld_nc_f16_as_f32(
                            rsu_base + Int64(col + Int32(1)) * Int64(2)
                        )
                        su2 = b3_ld_nc_f16_as_f32(
                            rsu_base + Int64(col + Int32(2)) * Int64(2)
                        )
                        su3 = b3_ld_nc_f16_as_f32(
                            rsu_base + Int64(col + Int32(3)) * Int64(2)
                        )
                        v0 = b3_act_gated(g0 * sg0, u0 * su0, "silu", self.swiglu_limit)
                        v1 = b3_act_gated(g1 * sg1, u1 * su1, "silu", self.swiglu_limit)
                        v2 = b3_act_gated(g2 * sg2, u2 * su2, "silu", self.swiglu_limit)
                        v3 = b3_act_gated(g3 * sg3, u3 * su3, "silu", self.swiglu_limit)
                    pair0 = b3_ld_shared_i32(Uint32(pair_ids_smem))
                    _bvt_fc1_finish_row_warp(
                        v0,
                        v1,
                        v2,
                        v3,
                        pair0,
                        nt128,
                        lane,
                        ia_i64,
                        isf_i64,
                        inter_local=self.inter_local,
                        inter_pad=self.inter_pad,
                        apply_h128_mid=self.apply_h128_mid,
                    )
                if tid == Int32(0):
                    smem_flag[0] = Int32(1)
                cute.arch.sync_threads()
            else:
                dst_slot = sk_i64 + (
                    Int64(base_task) * Int64(eff_fc1_sk) * Int64(self.max_group_rows)
                    + Int64(k_sp)
                ) * Int64(256 * 4)
                if tid < Int32(64):
                    q0, q1, q2, q3 = b3_ld_shared_v4_f32(
                        s_part + Uint32(tid << Int32(4))
                    )
                    _st_global_v4_f32(dst_slot + Int64(tid) * Int64(16), q0, q1, q2, q3)
                cute.arch.sync_threads()

        elif use_direct_2:
            k64_b = (k_sp * n_k64) // eff_fc1_sk if use_splitk else Int32(0)
            k64_e = ((k_sp + Int32(1)) * n_k64) // eff_fc1_sk if use_splitk else n_k64
            k64_len = k64_e - k64_b
            chunk_bytes = k64_len << Int32(6)
            chunk_bytes_a = ((chunk_bytes + Int32(15)) // Int32(16)) * Int32(16)
            chunk_k32 = k64_len << Int32(1)
            chunk_k32_a = ((chunk_k32 + Int32(15)) // Int32(16)) * Int32(16)
            s_x0 = Uint32(smem_base)
            s_x1 = s_x0 + Uint32(chunk_bytes_a)
            s_sf0 = s_x1 + Uint32(chunk_bytes_a)
            s_sf1 = s_sf0 + Uint32(chunk_k32_a)
            s_part = s_sf1 + Uint32(chunk_k32_a)
            tok0 = b3_ld_shared_i32(Uint32(tok_ids_smem))
            tok1 = b3_ld_shared_i32(Uint32(tok_ids_smem + Int32(4)))
            n_v4 = chunk_bytes >> Int32(4)
            src_x0 = (
                a_i64 + Int64(tok0) * Int64(self.hidden_size) + Int64(k64_b << Int32(6))
            )
            src_x1 = (
                a_i64 + Int64(tok1) * Int64(self.hidden_size) + Int64(k64_b << Int32(6))
            )
            vi = tid
            while vi < n_v4:
                v0, v1, v2, v3 = ld_global_v4_u32(src_x0 + Int64(vi) * Int64(16))
                b33_st_shared_v4_u32(s_x0 + Uint32(vi << Int32(4)), v0, v1, v2, v3)
                w0, w1, w2, w3 = ld_global_v4_u32(src_x1 + Int64(vi) * Int64(16))
                b33_st_shared_v4_u32(s_x1 + Uint32(vi << Int32(4)), w0, w1, w2, w3)
                vi += Int32(128)
            src_sf0 = (
                sf_i64
                + Int64(tok0) * Int64(self.hidden_size // 32)
                + Int64(k64_b << Int32(1))
            )
            src_sf1 = (
                sf_i64
                + Int64(tok1) * Int64(self.hidden_size // 32)
                + Int64(k64_b << Int32(1))
            )
            si = tid
            while si < chunk_k32:
                b3_st_shared_u8(
                    s_sf0 + Uint32(si), Uint32(ld_global_u8(src_sf0 + Int64(si)))
                )
                b3_st_shared_u8(
                    s_sf1 + Uint32(si), Uint32(ld_global_u8(src_sf1 + Int64(si)))
                )
                si += Int32(128)
            cute.arch.sync_threads()

            # Single unified loop over Gate/Up (and tail-64) for Dual-Row: 1x dispatch instead of 3x!
            n_gu = Int32(1) if is_tail64 else Int32(2)
            gu_i = Int32(0)
            while gu_i < n_gu:
                is_up_w = (warp >> Int32(1)) if is_tail64 else gu_i
                n32_loc = (warp & Int32(1)) if is_tail64 else warp
                n32_abs = nt128 * Int32(4) + n32_loc
                base_n32 = (
                    w1_base_e
                    + Int64(n32_abs) * sb64_stride
                    + (u_stride if is_up_w != Int32(0) else Int64(0))
                )
                a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_dispatch(
                    base_n32,
                    s_x0,
                    s_x1,
                    s_sf0,
                    s_sf1,
                    s_lut,
                    k64_b,
                    k64_b,
                    k64_e,
                    Int32(1),
                    lane,
                    rate,
                    self.lut_entries,
                    self.w1_sign_xor_mode,
                    self.rate_s_bits_packed,
                    self.allow_dual2_w1,
                    self.allow_dual2_hi_w1,
                )
                a0 = a0 + b3_shfl_xor_f32(a0, 1)
                a0 = a0 + b3_shfl_xor_f32(a0, 2)
                a1 = a1 + b3_shfl_xor_f32(a1, 1)
                a1 = a1 + b3_shfl_xor_f32(a1, 2)
                a2 = a2 + b3_shfl_xor_f32(a2, 1)
                a2 = a2 + b3_shfl_xor_f32(a2, 2)
                a3 = a3 + b3_shfl_xor_f32(a3, 1)
                a3 = a3 + b3_shfl_xor_f32(a3, 2)
                b0 = b0 + b3_shfl_xor_f32(b0, 1)
                b0 = b0 + b3_shfl_xor_f32(b0, 2)
                b1 = b1 + b3_shfl_xor_f32(b1, 1)
                b1 = b1 + b3_shfl_xor_f32(b1, 2)
                b2 = b2 + b3_shfl_xor_f32(b2, 1)
                b2 = b2 + b3_shfl_xor_f32(b2, 2)
                b3 = b3 + b3_shfl_xor_f32(b3, 1)
                b3 = b3 + b3_shfl_xor_f32(b3, 2)
                if t4 == Int32(0):
                    p0 = (
                        (Int32(128) if is_up_w != Int32(0) else Int32(0))
                        + n32_loc * Int32(32)
                        + r_in_8
                    )
                    b3_st_shared_f32(s_part + Uint32(p0 << Int32(2)), a0)
                    b3_st_shared_f32(s_part + Uint32((p0 + Int32(8)) << Int32(2)), a1)
                    b3_st_shared_f32(s_part + Uint32((p0 + Int32(16)) << Int32(2)), a2)
                    b3_st_shared_f32(s_part + Uint32((p0 + Int32(24)) << Int32(2)), a3)
                    p1 = Int32(256) + p0
                    b3_st_shared_f32(s_part + Uint32(p1 << Int32(2)), b0)
                    b3_st_shared_f32(s_part + Uint32((p1 + Int32(8)) << Int32(2)), b1)
                    b3_st_shared_f32(s_part + Uint32((p1 + Int32(16)) << Int32(2)), b2)
                    b3_st_shared_f32(s_part + Uint32((p1 + Int32(24)) << Int32(2)), b3)
                gu_i += Int32(1)
            if is_tail64 and tid < Int32(64):
                b3_st_shared_f32(
                    s_part + Uint32((Int32(64) + tid) << Int32(2)), Float32(0.0)
                )
                b3_st_shared_f32(
                    s_part + Uint32((Int32(192) + tid) << Int32(2)), Float32(0.0)
                )
                b3_st_shared_f32(
                    s_part + Uint32((Int32(320) + tid) << Int32(2)), Float32(0.0)
                )
                b3_st_shared_f32(
                    s_part + Uint32((Int32(448) + tid) << Int32(2)), Float32(0.0)
                )
            cute.arch.sync_threads()

            if not use_splitk:
                if warp < Int32(2):
                    col = lane << Int32(2)
                    r_off = warp * Int32(256)
                    g0, g1, g2, g3 = b3_ld_shared_v4_f32(
                        s_part + Uint32((r_off + col) << Int32(2))
                    )
                    u0, u1, u2, u3 = b3_ld_shared_v4_f32(
                        s_part + Uint32((r_off + Int32(128) + col) << Int32(2))
                    )
                    c_ok = (
                        True
                        if const_expr(exact_n128)
                        else (((nt128 << Int32(7)) + col) < Int32(self.inter_local))
                    )
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    v2 = Float32(0.0)
                    v3 = Float32(0.0)
                    if const_expr(exact_n128) or c_ok:
                        sg0 = b3_ld_nc_f16_as_f32(rsg_base + Int64(col) * Int64(2))
                        sg1 = b3_ld_nc_f16_as_f32(
                            rsg_base + Int64(col + Int32(1)) * Int64(2)
                        )
                        sg2 = b3_ld_nc_f16_as_f32(
                            rsg_base + Int64(col + Int32(2)) * Int64(2)
                        )
                        sg3 = b3_ld_nc_f16_as_f32(
                            rsg_base + Int64(col + Int32(3)) * Int64(2)
                        )
                        su0 = b3_ld_nc_f16_as_f32(rsu_base + Int64(col) * Int64(2))
                        su1 = b3_ld_nc_f16_as_f32(
                            rsu_base + Int64(col + Int32(1)) * Int64(2)
                        )
                        su2 = b3_ld_nc_f16_as_f32(
                            rsu_base + Int64(col + Int32(2)) * Int64(2)
                        )
                        su3 = b3_ld_nc_f16_as_f32(
                            rsu_base + Int64(col + Int32(3)) * Int64(2)
                        )
                        v0 = b3_act_gated(g0 * sg0, u0 * su0, "silu", self.swiglu_limit)
                        v1 = b3_act_gated(g1 * sg1, u1 * su1, "silu", self.swiglu_limit)
                        v2 = b3_act_gated(g2 * sg2, u2 * su2, "silu", self.swiglu_limit)
                        v3 = b3_act_gated(g3 * sg3, u3 * su3, "silu", self.swiglu_limit)
                    pair_r = b3_ld_shared_i32(
                        Uint32(pair_ids_smem + (warp << Int32(2)))
                    )
                    _bvt_fc1_finish_row_warp(
                        v0,
                        v1,
                        v2,
                        v3,
                        pair_r,
                        nt128,
                        lane,
                        ia_i64,
                        isf_i64,
                        inter_local=self.inter_local,
                        inter_pad=self.inter_pad,
                        apply_h128_mid=self.apply_h128_mid,
                    )
                if tid == Int32(0):
                    smem_flag[0] = Int32(1)
                cute.arch.sync_threads()
            else:
                dst_slot = sk_i64 + (
                    Int64(base_task) * Int64(eff_fc1_sk) * Int64(self.max_group_rows)
                    + Int64(k_sp) * Int64(2)
                ) * Int64(256 * 4)
                q0, q1, q2, q3 = b3_ld_shared_v4_f32(s_part + Uint32(tid << Int32(4)))
                _st_global_v4_f32(dst_slot + Int64(tid) * Int64(16), q0, q1, q2, q3)
                cute.arch.sync_threads()

        else:
            # Sub-path 3B (g_cnt >= 3): 4-Warp QMMA M16xN128 with k128+1 prefetch & FP32 SwiGLU!
            s_a = Uint32(smem_base)
            s_sfa = s_a + Uint32(6144)
            ld_r = lane & Int32(15)
            ld_c_hi = lane >> Int32(4)
            ld_swz = ld_r & Int32(7)
            sfa_row_lane = (lane >> Int32(2)) + ((lane & Int32(1)) << Int32(3))
            n_k128 = Int32(self.n_k128_fc1)
            k128_b = (k_sp * n_k128) // eff_fc1_sk if use_splitk else Int32(0)
            k128_e = (
                ((k_sp + Int32(1)) * n_k128) // eff_fc1_sk if use_splitk else n_k128
            )
            g_acc = cute.make_rmem_tensor((16,), Float32)
            u_acc = cute.make_rmem_tensor((16,), Float32)
            for ii in cutlass.range_constexpr(16):
                g_acc[ii] = Float32(0.0)
                u_acc[ii] = Float32(0.0)
            if k128_b < k128_e:
                n32_g = nt128 * Int32(4) + warp
                _bvt_fc1_4w_qmma_dispatch(
                    g_acc,
                    u_acc,
                    w1_base_e,
                    n32_g,
                    s_a,
                    s_sfa,
                    Uint32(tok_ids_smem),
                    s_lut,
                    a_i64,
                    sf_i64,
                    k128_b,
                    k128_e,
                    tid,
                    lane,
                    ld_r,
                    ld_c_hi,
                    ld_swz,
                    sfa_row_lane,
                    self.hidden_size,
                    self.inter_local,
                    rate,
                    self.lut_entries,
                    self.w1_sign_xor_mode,
                    self.rate_s_bits_packed,
                    self.allow_dual2_w1,
                    self.allow_dual2_hi_w1,
                )
            cute.arch.sync_threads()

            g_id = lane >> Int32(2)
            t_id = lane & Int32(3)
            c_base = warp * Int32(32) + t_id * Int32(2)
            r0 = g_id
            r1 = g_id + Int32(8)
            if not use_splitk:
                for ni in cutlass.range_constexpr(4):
                    c = c_base + Int32(ni * 8)
                    c_ok = (
                        True
                        if const_expr(exact_n128)
                        else (((nt128 << Int32(7)) + c) < Int32(self.inter_local))
                    )
                    a00 = Float32(0.0)
                    a01 = Float32(0.0)
                    a10 = Float32(0.0)
                    a11 = Float32(0.0)
                    if const_expr(exact_n128) or c_ok:
                        sg0 = b3_ld_nc_f16_as_f32(rsg_base + Int64(c) * Int64(2))
                        sg1 = b3_ld_nc_f16_as_f32(
                            rsg_base + Int64(c + Int32(1)) * Int64(2)
                        )
                        su0 = b3_ld_nc_f16_as_f32(rsu_base + Int64(c) * Int64(2))
                        su1 = b3_ld_nc_f16_as_f32(
                            rsu_base + Int64(c + Int32(1)) * Int64(2)
                        )
                        a00 = b3_act_gated(
                            g_acc[ni * 4 + 0] * sg0,
                            u_acc[ni * 4 + 0] * su0,
                            "silu",
                            self.swiglu_limit,
                        )
                        a01 = b3_act_gated(
                            g_acc[ni * 4 + 1] * sg1,
                            u_acc[ni * 4 + 1] * su1,
                            "silu",
                            self.swiglu_limit,
                        )
                        a10 = b3_act_gated(
                            g_acc[ni * 4 + 2] * sg0,
                            u_acc[ni * 4 + 2] * su0,
                            "silu",
                            self.swiglu_limit,
                        )
                        a11 = b3_act_gated(
                            g_acc[ni * 4 + 3] * sg1,
                            u_acc[ni * 4 + 3] * su1,
                            "silu",
                            self.swiglu_limit,
                        )
                    c_sw0 = c ^ ((r0 & Int32(7)) << Int32(2))
                    b3_st_shared_v2_f32(
                        s_a + Uint32((r0 * Int32(128) + c_sw0) << Int32(2)), a00, a01
                    )
                    if const_expr(self.max_group_rows > 8):
                        c_sw1 = c ^ ((r1 & Int32(7)) << Int32(2))
                        b3_st_shared_v2_f32(
                            s_a + Uint32((r1 * Int32(128) + c_sw1) << Int32(2)),
                            a10,
                            a11,
                        )
                cute.arch.sync_threads()
                rr = warp
                while rr < g_cnt:
                    pair_r = b3_ld_shared_i32(Uint32(pair_ids_smem + (rr << Int32(2))))
                    col_sw = (lane << Int32(2)) ^ ((rr & Int32(7)) << Int32(2))
                    v0, v1, v2, v3 = b3_ld_shared_v4_f32(
                        s_a + Uint32((rr * Int32(128) + col_sw) << Int32(2))
                    )
                    _bvt_fc1_finish_row_warp(
                        v0,
                        v1,
                        v2,
                        v3,
                        pair_r,
                        nt128,
                        lane,
                        ia_i64,
                        isf_i64,
                        inter_local=self.inter_local,
                        inter_pad=self.inter_pad,
                        apply_h128_mid=self.apply_h128_mid,
                    )
                    rr += Int32(4)
                if tid == Int32(0):
                    smem_flag[0] = Int32(1)
                cute.arch.sync_threads()
            else:
                slot_base = sk_i64 + (
                    Int64(base_task) * Int64(eff_fc1_sk) * Int64(self.max_group_rows)
                    + Int64(k_sp) * Int64(g_cnt)
                ) * Int64(256 * 4)
                for ni in cutlass.range_constexpr(4):
                    c = c_base + Int32(ni * 8)
                    if r0 < g_cnt:
                        row_p0 = slot_base + Int64(r0) * Int64(256 * 4)
                        b3_st_global_v2_f32(
                            row_p0 + Int64(c) * Int64(4),
                            g_acc[ni * 4 + 0],
                            g_acc[ni * 4 + 1],
                        )
                        b3_st_global_v2_f32(
                            row_p0 + Int64(Int32(128) + c) * Int64(4),
                            u_acc[ni * 4 + 0],
                            u_acc[ni * 4 + 1],
                        )
                    if const_expr(self.max_group_rows > 8):
                        if r1 < g_cnt:
                            row_p1 = slot_base + Int64(r1) * Int64(256 * 4)
                            b3_st_global_v2_f32(
                                row_p1 + Int64(c) * Int64(4),
                                g_acc[ni * 4 + 2],
                                g_acc[ni * 4 + 3],
                            )
                            b3_st_global_v2_f32(
                                row_p1 + Int64(Int32(128) + c) * Int64(4),
                                u_acc[ni * 4 + 2],
                                u_acc[ni * 4 + 3],
                            )
                cute.arch.sync_threads()

        # Unified Split-K Arrival & Reduction Epilogue (shared across g_cnt == 1, 2, >= 3!)
        if use_splitk:
            if tid == Int32(0):
                f_addr = Int64(fc1_splitk_flags_ptr.toint()) + Int64(base_task) * Int64(
                    128
                )
                prev = _atomic_add_acq_rel_gpu_i32(f_addr, Int32(1))
                if prev == eff_fc1_sk - Int32(1):
                    _st_relaxed_gpu_i32(f_addr, Int32(0))
                    smem_flag[0] = Int32(1)
                else:
                    smem_flag[0] = Int32(0)
            cute.arch.sync_threads()
            if smem_flag[0] != Int32(0):
                task_base = sk_i64 + (
                    Int64(base_task) * Int64(eff_fc1_sk) * Int64(self.max_group_rows)
                ) * Int64(256 * 4)
                col = lane << Int32(2)
                c_ok = (
                    True
                    if const_expr(exact_n128)
                    else (((nt128 << Int32(7)) + col) < Int32(self.inter_local))
                )
                sg0 = Float32(0.0)
                sg1 = Float32(0.0)
                sg2 = Float32(0.0)
                sg3 = Float32(0.0)
                su0 = Float32(0.0)
                su1 = Float32(0.0)
                su2 = Float32(0.0)
                su3 = Float32(0.0)
                if const_expr(exact_n128) or c_ok:
                    sg0 = b3_ld_nc_f16_as_f32(rsg_base + Int64(col) * Int64(2))
                    sg1 = b3_ld_nc_f16_as_f32(
                        rsg_base + Int64(col + Int32(1)) * Int64(2)
                    )
                    sg2 = b3_ld_nc_f16_as_f32(
                        rsg_base + Int64(col + Int32(2)) * Int64(2)
                    )
                    sg3 = b3_ld_nc_f16_as_f32(
                        rsg_base + Int64(col + Int32(3)) * Int64(2)
                    )
                    su0 = b3_ld_nc_f16_as_f32(rsu_base + Int64(col) * Int64(2))
                    su1 = b3_ld_nc_f16_as_f32(
                        rsu_base + Int64(col + Int32(1)) * Int64(2)
                    )
                    su2 = b3_ld_nc_f16_as_f32(
                        rsu_base + Int64(col + Int32(2)) * Int64(2)
                    )
                    su3 = b3_ld_nc_f16_as_f32(
                        rsu_base + Int64(col + Int32(3)) * Int64(2)
                    )
                rr = warp
                while rr < g_cnt:
                    g0 = Float32(0.0)
                    g1 = Float32(0.0)
                    g2 = Float32(0.0)
                    g3 = Float32(0.0)
                    u0 = Float32(0.0)
                    u1 = Float32(0.0)
                    u2 = Float32(0.0)
                    u3 = Float32(0.0)
                    sp = Int32(0)
                    while sp < eff_fc1_sk:
                        r_addr = task_base + (
                            Int64(sp) * Int64(g_cnt) + Int64(rr)
                        ) * Int64(256 * 4)
                        pg0, pg1, pg2, pg3 = ld_global_v4_f32(
                            r_addr + Int64(col) * Int64(4)
                        )
                        pu0, pu1, pu2, pu3 = ld_global_v4_f32(
                            r_addr + Int64(Int32(128) + col) * Int64(4)
                        )
                        g0 = g0 + pg0
                        g1 = g1 + pg1
                        g2 = g2 + pg2
                        g3 = g3 + pg3
                        u0 = u0 + pu0
                        u1 = u1 + pu1
                        u2 = u2 + pu2
                        u3 = u3 + pu3
                        sp += Int32(1)
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    v2 = Float32(0.0)
                    v3 = Float32(0.0)
                    if const_expr(exact_n128) or c_ok:
                        v0 = b3_act_gated(g0 * sg0, u0 * su0, "silu", self.swiglu_limit)
                        v1 = b3_act_gated(g1 * sg1, u1 * su1, "silu", self.swiglu_limit)
                        v2 = b3_act_gated(g2 * sg2, u2 * su2, "silu", self.swiglu_limit)
                        v3 = b3_act_gated(g3 * sg3, u3 * su3, "silu", self.swiglu_limit)
                    pair_r = b3_ld_shared_i32(Uint32(pair_ids_smem + (rr << Int32(2))))
                    _bvt_fc1_finish_row_warp(
                        v0,
                        v1,
                        v2,
                        v3,
                        pair_r,
                        nt128,
                        lane,
                        ia_i64,
                        isf_i64,
                        inter_local=self.inter_local,
                        inter_pad=self.inter_pad,
                        apply_h128_mid=self.apply_h128_mid,
                    )
                    rr += Int32(4)
                cute.arch.sync_threads()

    @cute.jit
    def _run_bvt_fc1_midm_task(
        self,
        bvt_a_fp8_ptr: cute.Pointer,
        bvt_a_sf_ptr: cute.Pointer,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        moe_inter_fp8_ptr: cute.Pointer,
        moe_inter_sf_ptr: cute.Pointer,
        smem_base: Int32,
        s_lut: Uint32,
        smem_flag: cute.Tensor,
        expert_g: Int32,
        nt128: Int32,
        g_cnt: Int32,
        pair_ids_smem: Int32,
        tok_ids_smem: Int32,
        tid: Int32,
    ) -> None:
        """MidM (8-warp = 256T) QMMA M16xN128 Gate(W0..3)||Up(W4..7) -> FP32 SwiGLU -> H128/H64 MXFP8."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        is_up = warp >> Int32(2)
        w_loc = warp & Int32(3)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        sfa_row_lane = (lane >> Int32(2)) + ((lane & Int32(1)) << Int32(3))

        rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(expert_g)))
        e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(expert_g) * Int64(8))
        w1_base_e = Int64(w1_codes_ptr.toint()) + e_off
        a_i64 = Int64(bvt_a_fp8_ptr.toint())
        sf_i64 = Int64(bvt_a_sf_ptr.toint())

        s_a = Uint32(smem_base)
        s_sfa = s_a + Uint32(6144)
        acc = cute.make_rmem_tensor((16,), Float32)
        for ii in cutlass.range_constexpr(16):
            acc[ii] = Float32(0.0)
        n_n32_inter = self.inter_local // 32
        n32_g = nt128 * Int32(4) + w_loc
        n32_0 = (Int32(n_n32_inter) + n32_g) if is_up != Int32(0) else n32_g
        n32_max = 0 if (self.inter_local % 128) == 0 else (2 * n_n32_inter)
        if const_expr((self.inter_local % 128) != 0):
            if n32_g >= Int32(n_n32_inter):
                n32_0 = Int32(2 * n_n32_inter)

        _bvt_fc1_8w_qmma_dispatch(
            acc,
            w1_base_e,
            n32_0,
            s_a,
            s_sfa,
            Uint32(tok_ids_smem),
            s_lut,
            a_i64,
            sf_i64,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            self.hidden_size,
            n32_max,
            rate,
            self.lut_entries,
            self.w1_sign_xor_mode,
            self.rate_s_bits_packed,
            self.allow_dual2_w1,
            self.allow_dual2_hi_w1,
        )
        cute.arch.sync_threads()

        # Bank-conflict-free FP32 Gate[16,128] ([0..8192)) + Up[16,128] ([8192..16384)) -> FP32 SwiGLU!
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        c_base = w_loc * Int32(32) + t_id * Int32(2)
        r0 = g_id
        r1 = g_id + Int32(8)
        exact_n128 = (self.inter_local % 128) == 0
        rs_base = Int64(w1_scales_ptr.toint()) + (
            Int64(expert_g) * Int64(2 * self.inter_local)
            + (Int64(self.inter_local) if is_up != Int32(0) else Int64(0))
            + Int64(nt128 << Int32(7))
        ) * Int64(2)
        plane_off = Uint32(8192) if is_up != Int32(0) else Uint32(0)
        for ni in cutlass.range_constexpr(4):
            c = c_base + Int32(ni * 8)
            c_ok = (
                True
                if const_expr(exact_n128)
                else (((nt128 << Int32(7)) + c) < Int32(self.inter_local))
            )
            v00 = Float32(0.0)
            v01 = Float32(0.0)
            v10 = Float32(0.0)
            v11 = Float32(0.0)
            if const_expr(exact_n128) or c_ok:
                s0 = b3_ld_nc_f16_as_f32(rs_base + Int64(c) * Int64(2))
                s1 = b3_ld_nc_f16_as_f32(rs_base + Int64(c + Int32(1)) * Int64(2))
                v00 = acc[ni * 4 + 0] * s0
                v01 = acc[ni * 4 + 1] * s1
                v10 = acc[ni * 4 + 2] * s0
                v11 = acc[ni * 4 + 3] * s1
            c_sw0 = c ^ ((r0 & Int32(7)) << Int32(2))
            c_sw1 = c ^ ((r1 & Int32(7)) << Int32(2))
            b3_st_shared_v2_f32(
                s_a + plane_off + Uint32((r0 * Int32(128) + c_sw0) << Int32(2)),
                v00,
                v01,
            )
            b3_st_shared_v2_f32(
                s_a + plane_off + Uint32((r1 * Int32(128) + c_sw1) << Int32(2)),
                v10,
                v11,
            )
        cute.arch.sync_threads()

        ia_i64 = Int64(moe_inter_fp8_ptr.toint())
        isf_i64 = Int64(moe_inter_sf_ptr.toint())
        rr = warp
        while rr < g_cnt:
            pair_r = b3_ld_shared_i32(Uint32(pair_ids_smem + (rr << Int32(2))))
            col_sw = (lane << Int32(2)) ^ ((rr & Int32(7)) << Int32(2))
            g0, g1, g2, g3 = b3_ld_shared_v4_f32(
                s_a + Uint32((rr * Int32(128) + col_sw) << Int32(2))
            )
            u0, u1, u2, u3 = b3_ld_shared_v4_f32(
                s_a + Uint32(8192) + Uint32((rr * Int32(128) + col_sw) << Int32(2))
            )
            v0 = b3_act_gated(g0, u0, "silu", self.swiglu_limit)
            v1 = b3_act_gated(g1, u1, "silu", self.swiglu_limit)
            v2 = b3_act_gated(g2, u2, "silu", self.swiglu_limit)
            v3 = b3_act_gated(g3, u3, "silu", self.swiglu_limit)
            _bvt_fc1_finish_row_warp(
                v0,
                v1,
                v2,
                v3,
                pair_r,
                nt128,
                lane,
                ia_i64,
                isf_i64,
                inter_local=self.inter_local,
                inter_pad=self.inter_pad,
                apply_h128_mid=self.apply_h128_mid,
            )
            rr += Int32(8)
        if tid == Int32(0):
            smem_flag[0] = Int32(1)
        cute.arch.sync_threads()

    @cute.jit
    def _run_bvt_fc2_smallm_task(
        self,
        moe_inter_fp8_ptr: cute.Pointer,
        moe_inter_sf_ptr: cute.Pointer,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        fc2_routes_ptr: cute.Pointer,
        smem_base: Int32,
        s_lut: Uint32,
        expert_g: Int32,
        tile_t: Int32,
        sub_i: Int32,
        p4_sub: Int32,
        g_cnt: Int32,
        rows: Int32,
        pair_ids_smem: Int32,
        tid: Int32,
    ) -> None:
        """SmallM (4-warp = 128T) Tile-Major BVT FC2: 1-Row, 2-Row Dual-Dot, or 4W-QMMA (N64, N128, or N256)."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        t4 = lane & Int32(3)
        r_in_8 = lane >> Int32(2)

        rate = Int32(b3_ld_nc_u8(Int64(w2_rates_ptr.toint()) + Int64(expert_g)))
        e_off = b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(expert_g) * Int64(8))
        w2_base_e = Int64(w2_codes_ptr.toint()) + e_off
        ia_i64 = Int64(moe_inter_fp8_ptr.toint())
        isf_i64 = Int64(moe_inter_sf_ptr.toint())
        ro_i64 = Int64(fc2_routes_ptr.toint())
        rs_base = Int64(w2_scales_ptr.toint()) + Int64(expert_g) * Int64(
            self.hidden_size * 2
        )

        is_n64 = p4_sub == Int32(4)
        is_n256 = p4_sub == Int32(1)
        col_start = tile_t * Int32(TILE_COLS) + (
            sub_i * Int32(64)
            if is_n64
            else (Int32(0) if is_n256 else sub_i * Int32(128))
        )
        n_k64 = Int32(self.n_k64_fc2)
        sb64_stride = Int64(n_k64) * _p8k_sb_bytes_dyn(rate)
        sf_stride = self.inter_pad // 32

        use_direct_1 = (g_cnt == Int32(1)) and (rows <= Int32(8))
        use_direct_2 = (
            (g_cnt == Int32(2)) and (rows <= Int32(8))
            if const_expr(self.can_dual_row_fc2)
            else cutlass.Boolean(False)
        )

        if use_direct_1:
            s_x0 = Uint32(smem_base)
            s_sf0 = s_x0 + Uint32(self.inter_local)
            s_part = s_sf0 + Uint32(((self.inter_local // 32 + 15) // 16) * 16)
            s_bf16 = s_part + Uint32(512)
            pair0 = b3_ld_shared_i32(Uint32(pair_ids_smem))
            n_v4 = self.inter_local // 16
            src_x0 = ia_i64 + Int64(pair0) * Int64(self.inter_pad)
            vi = tid
            while vi < Int32(n_v4):
                v0, v1, v2, v3 = ld_global_v4_u32(src_x0 + Int64(vi) * Int64(16))
                b33_st_shared_v4_u32(s_x0 + Uint32(vi << Int32(4)), v0, v1, v2, v3)
                vi += Int32(128)
            n_sf = self.inter_local // 32
            src_sf0 = isf_i64 + Int64(pair0) * Int64(sf_stride)
            si = tid
            while si < Int32(n_sf):
                b3_st_shared_u8(
                    s_sf0 + Uint32(si), Uint32(ld_global_u8(src_sf0 + Int64(si)))
                )
                si += Int32(128)
            cute.arch.sync_threads()

            # Single unified 1-row FC2 loop (handles N64, N128, N256 with ONE dispatch!)
            n_halves = Int32(2) if is_n256 else Int32(1)
            k_start_f = (warp & Int32(1)) if is_n64 else Int32(0)
            k_step_f = Int32(2) if is_n64 else Int32(1)
            h_i = Int32(0)
            while h_i < n_halves:
                sub_eff = h_i if is_n256 else sub_i
                col_eff = tile_t * Int32(TILE_COLS) + (
                    sub_eff * Int32(64) if is_n64 else sub_eff * Int32(128)
                )
                n32_idx = tile_t * Int32(8) + (
                    (sub_eff * Int32(2) + (warp >> Int32(1)))
                    if is_n64
                    else (sub_eff * Int32(4) + warp)
                )
                a0, a1, a2, a3 = _bvt_n32k64_dec_1row_dispatch(
                    w2_base_e + Int64(n32_idx) * sb64_stride,
                    s_x0,
                    s_sf0,
                    s_lut,
                    Int32(0),
                    k_start_f,
                    n_k64,
                    k_step_f,
                    lane,
                    rate,
                    self.lut_entries,
                    self.w2_sign_xor_mode,
                    self.rate_s_bits_packed,
                    self.allow_dual2_w2,
                    self.allow_dual2_hi_w2,
                )
                a0 = a0 + b3_shfl_xor_f32(a0, 1)
                a0 = a0 + b3_shfl_xor_f32(a0, 2)
                a1 = a1 + b3_shfl_xor_f32(a1, 1)
                a1 = a1 + b3_shfl_xor_f32(a1, 2)
                a2 = a2 + b3_shfl_xor_f32(a2, 1)
                a2 = a2 + b3_shfl_xor_f32(a2, 2)
                a3 = a3 + b3_shfl_xor_f32(a3, 1)
                a3 = a3 + b3_shfl_xor_f32(a3, 2)
                if t4 == Int32(0):
                    p = warp * Int32(32) + r_in_8
                    b3_st_shared_f32(s_part + Uint32(p << Int32(2)), a0)
                    b3_st_shared_f32(s_part + Uint32((p + Int32(8)) << Int32(2)), a1)
                    b3_st_shared_f32(s_part + Uint32((p + Int32(16)) << Int32(2)), a2)
                    b3_st_shared_f32(s_part + Uint32((p + Int32(24)) << Int32(2)), a3)
                cute.arch.sync_threads()
                if is_n64:
                    if tid < Int32(32):
                        c2 = tid << Int32(1)
                        hn = c2 >> Int32(5)
                        rl = c2 & Int32(31)
                        s0 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(col_eff + c2) * Int64(2)
                        )
                        s1 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(col_eff + c2 + Int32(1)) * Int64(2)
                        )
                        val0 = (
                            b3_ld_shared_f32(
                                s_part + Uint32((hn * Int32(64) + rl) << Int32(2))
                            )
                            + b3_ld_shared_f32(
                                s_part
                                + Uint32((hn * Int32(64) + Int32(32) + rl) << Int32(2))
                            )
                        ) * s0
                        val1 = (
                            b3_ld_shared_f32(
                                s_part
                                + Uint32((hn * Int32(64) + rl + Int32(1)) << Int32(2))
                            )
                            + b3_ld_shared_f32(
                                s_part
                                + Uint32((hn * Int32(64) + Int32(33) + rl) << Int32(2))
                            )
                        ) * s1
                        b3_st_shared_u32(
                            s_bf16 + Uint32(tid << Int32(2)),
                            pack_f32x2_to_bfloat2(val0, val1),
                        )
                    cute.arch.sync_threads()
                    if tid < Int32(8):
                        q0, q1, q2, q3 = ld_shared_v4_u32(
                            Int32(s_bf16) + (tid << Int32(4))
                        )
                        st_global_v4_u32(
                            ro_i64
                            + (
                                Int64(pair0) * Int64(self.hidden_size)
                                + Int64(col_eff + (tid << Int32(3)))
                            )
                            * Int64(2),
                            q0,
                            q1,
                            q2,
                            q3,
                        )
                else:
                    if tid < Int32(64):
                        c2 = tid << Int32(1)
                        s0 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(col_eff + c2) * Int64(2)
                        )
                        s1 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(col_eff + c2 + Int32(1)) * Int64(2)
                        )
                        v0 = b3_ld_shared_f32(s_part + Uint32(c2 << Int32(2))) * s0
                        v1 = (
                            b3_ld_shared_f32(
                                s_part + Uint32((c2 + Int32(1)) << Int32(2))
                            )
                            * s1
                        )
                        b3_st_shared_u32(
                            s_bf16 + Uint32(tid << Int32(2)),
                            pack_f32x2_to_bfloat2(v0, v1),
                        )
                    cute.arch.sync_threads()
                    if tid < Int32(16):
                        q0, q1, q2, q3 = ld_shared_v4_u32(
                            Int32(s_bf16) + (tid << Int32(4))
                        )
                        st_global_v4_u32(
                            ro_i64
                            + (
                                Int64(pair0) * Int64(self.hidden_size)
                                + Int64(col_eff + (tid << Int32(3)))
                            )
                            * Int64(2),
                            q0,
                            q1,
                            q2,
                            q3,
                        )
                h_i += Int32(1)
                if h_i < n_halves:
                    cute.arch.sync_threads()

        elif use_direct_2:
            s_x0 = Uint32(smem_base)
            s_x1 = s_x0 + Uint32(self.inter_local)
            sf_aln = ((self.inter_local // 32 + 15) // 16) * 16
            s_sf0 = s_x1 + Uint32(self.inter_local)
            s_sf1 = s_sf0 + Uint32(sf_aln)
            s_part = s_sf1 + Uint32(sf_aln)
            s_bf16 = s_part + Uint32(1024)
            pair0 = b3_ld_shared_i32(Uint32(pair_ids_smem))
            pair1 = b3_ld_shared_i32(Uint32(pair_ids_smem + Int32(4)))
            n_v4 = self.inter_local // 16
            src_x0 = ia_i64 + Int64(pair0) * Int64(self.inter_pad)
            src_x1 = ia_i64 + Int64(pair1) * Int64(self.inter_pad)
            vi = tid
            while vi < Int32(n_v4):
                v0, v1, v2, v3 = ld_global_v4_u32(src_x0 + Int64(vi) * Int64(16))
                b33_st_shared_v4_u32(s_x0 + Uint32(vi << Int32(4)), v0, v1, v2, v3)
                w0, w1, w2, w3 = ld_global_v4_u32(src_x1 + Int64(vi) * Int64(16))
                b33_st_shared_v4_u32(s_x1 + Uint32(vi << Int32(4)), w0, w1, w2, w3)
                vi += Int32(128)
            n_sf = self.inter_local // 32
            src_sf0 = isf_i64 + Int64(pair0) * Int64(sf_stride)
            src_sf1 = isf_i64 + Int64(pair1) * Int64(sf_stride)
            si = tid
            while si < Int32(n_sf):
                b3_st_shared_u8(
                    s_sf0 + Uint32(si), Uint32(ld_global_u8(src_sf0 + Int64(si)))
                )
                b3_st_shared_u8(
                    s_sf1 + Uint32(si), Uint32(ld_global_u8(src_sf1 + Int64(si)))
                )
                si += Int32(128)
            cute.arch.sync_threads()

            # Single unified 2-row FC2 loop (handles N64, N128, N256 with ONE dispatch!)
            n_halves = Int32(2) if is_n256 else Int32(1)
            k_start_f = (warp & Int32(1)) if is_n64 else Int32(0)
            k_step_f = Int32(2) if is_n64 else Int32(1)
            h_i = Int32(0)
            while h_i < n_halves:
                sub_eff = h_i if is_n256 else sub_i
                col_eff = tile_t * Int32(TILE_COLS) + (
                    sub_eff * Int32(64) if is_n64 else sub_eff * Int32(128)
                )
                n32_idx = tile_t * Int32(8) + (
                    (sub_eff * Int32(2) + (warp >> Int32(1)))
                    if is_n64
                    else (sub_eff * Int32(4) + warp)
                )
                a0, a1, a2, a3, b0, b1, b2, b3 = _bvt_n32k64_dec_2row_dispatch(
                    w2_base_e + Int64(n32_idx) * sb64_stride,
                    s_x0,
                    s_x1,
                    s_sf0,
                    s_sf1,
                    s_lut,
                    Int32(0),
                    k_start_f,
                    n_k64,
                    k_step_f,
                    lane,
                    rate,
                    self.lut_entries,
                    self.w2_sign_xor_mode,
                    self.rate_s_bits_packed,
                    self.allow_dual2_w2,
                    self.allow_dual2_hi_w2,
                )
                a0 = a0 + b3_shfl_xor_f32(a0, 1)
                a0 = a0 + b3_shfl_xor_f32(a0, 2)
                a1 = a1 + b3_shfl_xor_f32(a1, 1)
                a1 = a1 + b3_shfl_xor_f32(a1, 2)
                a2 = a2 + b3_shfl_xor_f32(a2, 1)
                a2 = a2 + b3_shfl_xor_f32(a2, 2)
                a3 = a3 + b3_shfl_xor_f32(a3, 1)
                a3 = a3 + b3_shfl_xor_f32(a3, 2)
                b0 = b0 + b3_shfl_xor_f32(b0, 1)
                b0 = b0 + b3_shfl_xor_f32(b0, 2)
                b1 = b1 + b3_shfl_xor_f32(b1, 1)
                b1 = b1 + b3_shfl_xor_f32(b1, 2)
                b2 = b2 + b3_shfl_xor_f32(b2, 1)
                b2 = b2 + b3_shfl_xor_f32(b2, 2)
                b3 = b3 + b3_shfl_xor_f32(b3, 1)
                b3 = b3 + b3_shfl_xor_f32(b3, 2)
                if t4 == Int32(0):
                    p0 = warp * Int32(32) + r_in_8
                    b3_st_shared_f32(s_part + Uint32(p0 << Int32(2)), a0)
                    b3_st_shared_f32(s_part + Uint32((p0 + Int32(8)) << Int32(2)), a1)
                    b3_st_shared_f32(s_part + Uint32((p0 + Int32(16)) << Int32(2)), a2)
                    b3_st_shared_f32(s_part + Uint32((p0 + Int32(24)) << Int32(2)), a3)
                    p1 = Int32(128) + p0
                    b3_st_shared_f32(s_part + Uint32(p1 << Int32(2)), b0)
                    b3_st_shared_f32(s_part + Uint32((p1 + Int32(8)) << Int32(2)), b1)
                    b3_st_shared_f32(s_part + Uint32((p1 + Int32(16)) << Int32(2)), b2)
                    b3_st_shared_f32(s_part + Uint32((p1 + Int32(24)) << Int32(2)), b3)
                cute.arch.sync_threads()
                if is_n64:
                    if tid < Int32(64):
                        r_id = tid >> Int32(5)
                        t_loc = tid & Int32(31)
                        c2 = t_loc << Int32(1)
                        hn = c2 >> Int32(5)
                        rl = c2 & Int32(31)
                        s0 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(col_eff + c2) * Int64(2)
                        )
                        s1 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(col_eff + c2 + Int32(1)) * Int64(2)
                        )
                        rb = r_id * Int32(128)
                        val0 = (
                            b3_ld_shared_f32(
                                s_part + Uint32((rb + hn * Int32(64) + rl) << Int32(2))
                            )
                            + b3_ld_shared_f32(
                                s_part
                                + Uint32(
                                    (rb + hn * Int32(64) + Int32(32) + rl) << Int32(2)
                                )
                            )
                        ) * s0
                        val1 = (
                            b3_ld_shared_f32(
                                s_part
                                + Uint32(
                                    (rb + hn * Int32(64) + rl + Int32(1)) << Int32(2)
                                )
                            )
                            + b3_ld_shared_f32(
                                s_part
                                + Uint32(
                                    (rb + hn * Int32(64) + Int32(33) + rl) << Int32(2)
                                )
                            )
                        ) * s1
                        b3_st_shared_u32(
                            s_bf16 + Uint32(tid << Int32(2)),
                            pack_f32x2_to_bfloat2(val0, val1),
                        )
                    cute.arch.sync_threads()
                    if tid < Int32(16):
                        r_id = tid >> Int32(3)
                        c_i = tid & Int32(7)
                        pr = pair0 if r_id == Int32(0) else pair1
                        q0, q1, q2, q3 = ld_shared_v4_u32(
                            Int32(s_bf16) + (tid << Int32(4))
                        )
                        st_global_v4_u32(
                            ro_i64
                            + (
                                Int64(pr) * Int64(self.hidden_size)
                                + Int64(col_eff + (c_i << Int32(3)))
                            )
                            * Int64(2),
                            q0,
                            q1,
                            q2,
                            q3,
                        )
                else:
                    r_id = tid >> Int32(6)
                    t_loc = tid & Int32(63)
                    c2 = t_loc << Int32(1)
                    s0 = b3_ld_nc_f16_as_f32(rs_base + Int64(col_eff + c2) * Int64(2))
                    s1 = b3_ld_nc_f16_as_f32(
                        rs_base + Int64(col_eff + c2 + Int32(1)) * Int64(2)
                    )
                    rb = r_id * Int32(128)
                    v0 = b3_ld_shared_f32(s_part + Uint32((rb + c2) << Int32(2))) * s0
                    v1 = (
                        b3_ld_shared_f32(
                            s_part + Uint32((rb + c2 + Int32(1)) << Int32(2))
                        )
                        * s1
                    )
                    b3_st_shared_u32(
                        s_bf16 + Uint32(tid << Int32(2)), pack_f32x2_to_bfloat2(v0, v1)
                    )
                    cute.arch.sync_threads()
                    if tid < Int32(32):
                        r_id2 = tid >> Int32(4)
                        c_i = tid & Int32(15)
                        pr = pair0 if r_id2 == Int32(0) else pair1
                        q0, q1, q2, q3 = ld_shared_v4_u32(
                            Int32(s_bf16) + (tid << Int32(4))
                        )
                        st_global_v4_u32(
                            ro_i64
                            + (
                                Int64(pr) * Int64(self.hidden_size)
                                + Int64(col_eff + (c_i << Int32(3)))
                            )
                            * Int64(2),
                            q0,
                            q1,
                            q2,
                            q3,
                        )
                h_i += Int32(1)
                if h_i < n_halves:
                    cute.arch.sync_threads()
        else:
            # Sub-path 4B: 4-Warp QMMA FC2 (N64, N128, or N256) -> coalesced BF16 store!
            s_a = Uint32(smem_base)
            s_sfa = s_a + Uint32(6144)
            ld_r = lane & Int32(15)
            ld_c_hi = lane >> Int32(4)
            ld_swz = ld_r & Int32(7)
            sfa_row_lane = (lane >> Int32(2)) + ((lane & Int32(1)) << Int32(3))
            n_halves = Int32(2) if is_n256 else Int32(1)
            h_i = Int32(0)
            while h_i < n_halves:
                sub_eff = h_i if is_n256 else sub_i
                col_eff = tile_t * Int32(TILE_COLS) + (
                    sub_eff * Int32(64) if is_n64 else sub_eff * Int32(128)
                )
                d_acc = cute.make_rmem_tensor((16,), Float32)
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = Float32(0.0)
                n32_w2 = (
                    tile_t * Int32(8)
                    + (sub_eff * Int32(2) if is_n64 else sub_eff * Int32(4))
                    + warp
                )
                act_w = (warp < Int32(2)) if is_n64 else cutlass.Boolean(True)
                _bvt_fc2_qmma_dispatch(
                    d_acc,
                    w2_base_e,
                    n32_w2,
                    act_w,
                    s_a,
                    s_sfa,
                    Uint32(pair_ids_smem),
                    s_lut,
                    ia_i64,
                    isf_i64,
                    g_cnt,
                    tid,
                    lane,
                    ld_r,
                    ld_c_hi,
                    ld_swz,
                    sfa_row_lane,
                    self.inter_local,
                    self.inter_pad,
                    rate,
                    self.lut_entries,
                    self.w2_sign_xor_mode,
                    self.rate_s_bits_packed,
                    128,
                    self.allow_dual2_w2,
                    self.allow_dual2_hi_w2,
                )
                cute.arch.sync_threads()

                g_id = lane >> Int32(2)
                t_id = lane & Int32(3)
                r0 = g_id
                r1 = g_id + Int32(8)
                cb = warp * Int32(32) + t_id * Int32(2)
                if act_w:
                    for ni in cutlass.range_constexpr(4):
                        c = cb + Int32(ni * 8)
                        s0 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(col_eff + c) * Int64(2)
                        )
                        s1 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(col_eff + c + Int32(1)) * Int64(2)
                        )
                        b3_st_shared_u32(
                            s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                            pack_f32x2_to_bfloat2(
                                d_acc[ni * 4 + 0] * s0, d_acc[ni * 4 + 1] * s1
                            ),
                        )
                        if const_expr(self.max_group_rows > 8):
                            b3_st_shared_u32(
                                s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                                pack_f32x2_to_bfloat2(
                                    d_acc[ni * 4 + 2] * s0, d_acc[ni * 4 + 3] * s1
                                ),
                            )
                cute.arch.sync_threads()
                rr = warp
                while rr < g_cnt:
                    pair_r = b3_ld_shared_i32(Uint32(pair_ids_smem + (rr << Int32(2))))
                    if (not is_n64) or (lane < Int32(16)):
                        v0, v1 = b3_ld_shared_v2_u32(
                            s_a
                            + Uint32((rr * Int32(128) + (lane << Int32(2))) * Int32(2))
                        )
                        b3_st_global_v2_u32(
                            ro_i64
                            + (
                                Int64(pair_r) * Int64(self.hidden_size)
                                + Int64(col_eff + (lane << Int32(2)))
                            )
                            * Int64(2),
                            v0,
                            v1,
                        )
                    rr += Int32(4)
                h_i += Int32(1)
                if h_i < n_halves:
                    cute.arch.sync_threads()

    @cute.jit
    def _run_bvt_fc2_midm_task(
        self,
        moe_inter_fp8_ptr: cute.Pointer,
        moe_inter_sf_ptr: cute.Pointer,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        fc2_routes_ptr: cute.Pointer,
        smem_base: Int32,
        s_lut: Uint32,
        expert_g: Int32,
        tile_t: Int32,
        g_cnt: Int32,
        pair_ids_smem: Int32,
        tid: Int32,
    ) -> None:
        """MidM (8-warp = 256T) Full-Tile N256 QMMA FC2 (1 CTA = 1 full 256-col tile_t) -> 16B coalesced BF16!"""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        sfa_row_lane = (lane >> Int32(2)) + ((lane & Int32(1)) << Int32(3))

        rate = Int32(b3_ld_nc_u8(Int64(w2_rates_ptr.toint()) + Int64(expert_g)))
        e_off = b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(expert_g) * Int64(8))
        w2_base_e = Int64(w2_codes_ptr.toint()) + e_off
        ia_i64 = Int64(moe_inter_fp8_ptr.toint())
        isf_i64 = Int64(moe_inter_sf_ptr.toint())
        col_start = tile_t * Int32(TILE_COLS)

        s_a = Uint32(smem_base)
        s_sfa = s_a + Uint32(6144)
        d_acc = cute.make_rmem_tensor((16,), Float32)
        for ii in cutlass.range_constexpr(16):
            d_acc[ii] = Float32(0.0)
        n32_w2 = tile_t * Int32(8) + warp
        act_w = cutlass.Boolean(True)
        _bvt_fc2_qmma_dispatch(
            d_acc,
            w2_base_e,
            n32_w2,
            act_w,
            s_a,
            s_sfa,
            Uint32(pair_ids_smem),
            s_lut,
            ia_i64,
            isf_i64,
            g_cnt,
            tid,
            lane,
            ld_r,
            ld_c_hi,
            ld_swz,
            sfa_row_lane,
            self.inter_local,
            self.inter_pad,
            rate,
            self.lut_entries,
            self.w2_sign_xor_mode,
            self.rate_s_bits_packed,
            256,
            self.allow_dual2_w2,
            self.allow_dual2_hi_w2,
        )
        cute.arch.sync_threads()

        # Store 16 x 256 BF16 (8,192 B <= 34,048 B) -> 32-lane coalesced 16B v4 stores!
        rs_base = Int64(w2_scales_ptr.toint()) + (
            Int64(expert_g) * Int64(self.hidden_size) + Int64(col_start)
        ) * Int64(2)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        r0 = g_id
        r1 = g_id + Int32(8)
        cb = warp * Int32(32) + t_id * Int32(2)
        for ni in cutlass.range_constexpr(4):
            c = cb + Int32(ni * 8)
            s0 = b3_ld_nc_f16_as_f32(rs_base + Int64(c) * Int64(2))
            s1 = b3_ld_nc_f16_as_f32(rs_base + Int64(c + Int32(1)) * Int64(2))
            b3_st_shared_u32(
                s_a + Uint32((r0 * Int32(256) + c) * Int32(2)),
                pack_f32x2_to_bfloat2(d_acc[ni * 4 + 0] * s0, d_acc[ni * 4 + 1] * s1),
            )
            b3_st_shared_u32(
                s_a + Uint32((r1 * Int32(256) + c) * Int32(2)),
                pack_f32x2_to_bfloat2(d_acc[ni * 4 + 2] * s0, d_acc[ni * 4 + 3] * s1),
            )
        cute.arch.sync_threads()

        ro_i64 = Int64(fc2_routes_ptr.toint())
        rr = warp
        while rr < g_cnt:
            pair_r = b3_ld_shared_i32(Uint32(pair_ids_smem + (rr << Int32(2))))
            q0, q1, q2, q3 = ld_shared_v4_u32(
                Int32(s_a) + (rr * Int32(512)) + (lane << Int32(4))
            )
            st_global_v4_u32(
                ro_i64
                + (
                    Int64(pair_r) * Int64(self.hidden_size)
                    + Int64(col_start + (lane << Int32(3)))
                )
                * Int64(2),
                q0,
                q1,
                q2,
                q3,
            )
            rr += Int32(8)

    @cute.jit
    def _publish_reg_route_table_cta(
        self,
        topk_ids: cute.Tensor,
        route_meta_u32: cute.Tensor,
        smem_base: Int32,
        reg_eid_smem: Int32,
        reg_mask_smem: Int32,
        reg_mask_hi_smem: Int32,
        smem_flag: cute.Tensor,
        num_pairs: Int32,
        tid: Int32,
    ) -> None:
        """Build compact (num_groups, eid, mask_lo, mask_hi) table ONCE on P2 winner -> L2!"""
        if const_expr(self.experts * 4 <= self.work_smem_limit):
            route_dedup_o1_publish_cta(
                topk_ids,
                route_meta_u32,
                smem_base,
                num_pairs,
                tid,
                num_experts=self.experts,
                max_pairs=self.max_pairs,
                threads=self.threads,
                do_fence=False,
            )
        else:
            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            if warp == Int32(0):
                ng_r = route_dedup_registers_warp64(
                    topk_ids,
                    num_pairs,
                    lane,
                    reg_eid_smem,
                    reg_mask_smem,
                    reg_mask_hi_smem,
                    num_experts=self.experts,
                )
                if lane == Int32(0):
                    smem_flag[1] = ng_r
                    route_meta_u32[Int64(0)] = ng_r.to(Uint32)
            cute.arch.sync_threads()
            ng_pub = smem_flag[1]
            if tid < ng_pub:
                route_meta_u32[Int64(1) + Int64(tid)] = ld_shared_u32(
                    reg_eid_smem + (tid << Int32(2))
                )
                route_meta_u32[Int64(1 + self.max_pairs) + Int64(tid)] = ld_shared_u32(
                    reg_mask_smem + (tid << Int32(2))
                )
                route_meta_u32[Int64(1 + 2 * self.max_pairs) + Int64(tid)] = (
                    ld_shared_u32(reg_mask_hi_smem + (tid << Int32(2)))
                )
            cute.arch.sync_threads()

    @cute.jit
    def _combine_mlp_row_warp(
        self,
        fc2_base: Int64,
        sh_base: Int64,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        row: Int32,
        pack_in_row: Int32,
    ) -> tuple[Uint32, Uint32, Uint32, Uint32]:
        """Deterministic router-order weighted FC2 sum + Shared Down for one (row, pack)."""
        boff = Int64(pack_in_row) * Int64(16)
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if const_expr(self.has_shared_expert):
            sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                sh_base + Int64(row) * Int64(self.hidden_size * 2) + boff
            )
            a0, a1 = unpack_bf16x2(sw0)
            a2, a3 = unpack_bf16x2(sw1)
            a4, a5 = unpack_bf16x2(sw2)
            a6, a7 = unpack_bf16x2(sw3)

        for k in cutlass.range_constexpr(self.top_k):
            pair = Int64(row) * Int64(self.top_k) + Int64(k)
            eid = Int32(topk_ids[pair])
            wk = Float32(topk_weights[pair])
            if eid >= Int32(0) and eid < Int32(self.experts) and wk != Float32(0.0):
                rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                    fc2_base + pair * Int64(self.hidden_size * 2) + boff
                )
                v0, v1 = unpack_bf16x2(rw0)
                v2, v3 = unpack_bf16x2(rw1)
                v4, v5 = unpack_bf16x2(rw2)
                v6, v7 = unpack_bf16x2(rw3)
                a0, a1 = a0 + wk * v0, a1 + wk * v1
                a2, a3 = a2 + wk * v2, a3 + wk * v3
                a4, a5 = a4 + wk * v4, a5 + wk * v5
                a6, a7 = a6 + wk * v6, a7 + wk * v7

        return (
            pack_f32x2_to_bfloat2(a0, a1),
            pack_f32x2_to_bfloat2(a2, a3),
            pack_f32x2_to_bfloat2(a4, a5),
            pack_f32x2_to_bfloat2(a6, a7),
        )

    @cute.jit
    def _combine_and_push_mlp_tile(
        self,
        fc2_routes_ptr: cute.Pointer,
        shared_out_ptr: cute.Pointer,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        mlp_local_ptr: cute.Pointer,
        slot_table: cute.Pointer,
        region_bytes: Int64,
        shard_packs: Int64,
        bank_off_packs: Int64,
        tile_t: Int32,
        tid: Int32,
        rows: Int32,
        rank: Int32,
    ) -> None:
        """Deterministic router-order weighted sum + Shared Down -> L2 + PCIe MLP-AR push."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        row_packs = Int64(self.hidden_size // 8)
        fc2_base = Int64(fc2_routes_ptr.toint())
        sh_base = Int64(shared_out_ptr.toint())
        out_base = Int64(mlp_local_ptr.toint())

        r = warp
        while r < rows:
            pack_in_row = tile_t * Int32(TILE_PACKS) + lane
            boff = Int64(pack_in_row) * Int64(16)
            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if const_expr(self.has_shared_expert):
                sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                    sh_base + Int64(r) * Int64(self.hidden_size * 2) + boff
                )
                a0, a1 = unpack_bf16x2(sw0)
                a2, a3 = unpack_bf16x2(sw1)
                a4, a5 = unpack_bf16x2(sw2)
                a6, a7 = unpack_bf16x2(sw3)

            for k in cutlass.range_constexpr(self.top_k):
                pair = Int64(r) * Int64(self.top_k) + Int64(k)
                eid = Int32(topk_ids[pair])
                wk = Float32(topk_weights[pair])
                if eid >= Int32(0) and eid < Int32(self.experts) and wk != Float32(0.0):
                    rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                        fc2_base + pair * Int64(self.hidden_size * 2) + boff
                    )
                    v0, v1 = unpack_bf16x2(rw0)
                    v2, v3 = unpack_bf16x2(rw1)
                    v4, v5 = unpack_bf16x2(rw2)
                    v6, v7 = unpack_bf16x2(rw3)
                    a0, a1 = a0 + wk * v0, a1 + wk * v1
                    a2, a3 = a2 + wk * v2, a3 + wk * v3
                    a4, a5 = a4 + wk * v4, a5 + wk * v5
                    a6, a7 = a6 + wk * v6, a7 + wk * v7

            p0 = pack_f32x2_to_bfloat2(a0, a1)
            p1 = pack_f32x2_to_bfloat2(a2, a3)
            p2 = pack_f32x2_to_bfloat2(a4, a5)
            p3 = pack_f32x2_to_bfloat2(a6, a7)
            pack_idx = Int64(r) * row_packs + Int64(pack_in_row)
            st_global_v4_u32(out_base + pack_idx * Int64(16), p0, p1, p2, p3)
            if const_expr(self.world_size > 1):
                if const_expr(self.mlp_transport == "oneshot"):
                    tile_ar_push_pack_oneshot(
                        slot_table,
                        region_bytes,
                        shard_packs,
                        bank_off_packs,
                        pack_idx,
                        p0,
                        p1,
                        p2,
                        p3,
                        rank,
                        self.world_size,
                    )
                else:
                    tile_ar_push_pack_rs(
                        slot_table,
                        region_bytes,
                        shard_packs,
                        bank_off_packs,
                        pack_idx,
                        tile_t,
                        p0,
                        p1,
                        p2,
                        p3,
                        rank,
                        self.world_size,
                    )
            r += Int32(self.num_warps)
        cute.arch.sync_threads()

    @cute.jit
    def _combine_push_recv_mhc_mlp_tile(
        self,
        fc2_routes_ptr: cute.Pointer,
        shared_out_ptr: cute.Pointer,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        eff_resid_mid_ptr: cute.Pointer,
        resid_out_ptr: cute.Pointer,
        y_pre_norm_ptr: cute.Pointer,
        tile_sq_ptr: cute.Pointer,
        stream_mean_ptr: cute.Pointer,
        head_hidden_ptr: cute.Pointer,
        ffn_post_t: cute.Tensor,
        ffn_comb_t: cute.Tensor,
        ffn_pre_out_t: cute.Tensor,
        token_scale_t: cute.Tensor,
        slot_table: cute.Pointer,
        region_bytes: Int64,
        shard_packs: Int64,
        bank_off_packs: Int64,
        ag_off_packs: Int64,
        tile_t: Int32,
        tid: Int32,
        rows: Int32,
        rank: Int32,
        *,
        store_y_pre: cutlass.Constexpr[bool] = False,
        stage_y_smem: cutlass.Constexpr[bool] = False,
        smem_base: Int32 = Int32(0),
    ) -> tuple[Uint32, Uint32, Uint32, Uint32]:
        """Zero-roundtrip fused Combine + PCIe Push + Recv + Post-FFN mHC in registers!

        When ``stage_y_smem=True`` (SmallM ``rows <= 8``, 4 warps), pushes BOTH
        row passes (``warp`` and ``warp + 4``) to peers BEFORE polling recv (1 PCIe RTT
        instead of 2 serial RTTs!) and stages both passes' ``y_pre`` into ``smem_base[0..4095]``.
        """
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        row_packs = Int64(self.hidden_size // 8)
        fc2_base = Int64(fc2_routes_ptr.toint())
        sh_base = Int64(shared_out_ptr.toint())
        ry0, ry1, ry2, ry3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)

        if const_expr(stage_y_smem and self.num_warps == 4):
            pack_in_row = tile_t * Int32(TILE_PACKS) + lane
            boff = Int64(pack_in_row) * Int64(16)
            r0 = warp
            r1 = warp + Int32(4)
            p0, p1, p2, p3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            q0, q1, q2, q3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)

            # Pass A: Combine + Push BOTH r0 and r1 before waiting (1 PCIe RTT for M=5..8!).
            if r0 < rows:
                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if const_expr(self.has_shared_expert):
                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                        sh_base + Int64(r0) * Int64(self.hidden_size * 2) + boff
                    )
                    a0, a1 = unpack_bf16x2(sw0)
                    a2, a3 = unpack_bf16x2(sw1)
                    a4, a5 = unpack_bf16x2(sw2)
                    a6, a7 = unpack_bf16x2(sw3)
                for k in cutlass.range_constexpr(self.top_k):
                    pair = Int64(r0) * Int64(self.top_k) + Int64(k)
                    eid = Int32(topk_ids[pair])
                    wk = Float32(topk_weights[pair])
                    if (
                        eid >= Int32(0)
                        and eid < Int32(self.experts)
                        and wk != Float32(0.0)
                    ):
                        rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                            fc2_base + pair * Int64(self.hidden_size * 2) + boff
                        )
                        v0, v1 = unpack_bf16x2(rw0)
                        v2, v3 = unpack_bf16x2(rw1)
                        v4, v5 = unpack_bf16x2(rw2)
                        v6, v7 = unpack_bf16x2(rw3)
                        a0, a1 = a0 + wk * v0, a1 + wk * v1
                        a2, a3 = a2 + wk * v2, a3 + wk * v3
                        a4, a5 = a4 + wk * v4, a5 + wk * v5
                        a6, a7 = a6 + wk * v6, a7 + wk * v7
                p0 = pack_f32x2_to_bfloat2(a0, a1)
                p1 = pack_f32x2_to_bfloat2(a2, a3)
                p2 = pack_f32x2_to_bfloat2(a4, a5)
                p3 = pack_f32x2_to_bfloat2(a6, a7)
                if const_expr(self.world_size > 1):
                    pack_idx0 = Int64(r0) * row_packs + Int64(pack_in_row)
                    if const_expr(self.mlp_transport == "oneshot"):
                        tile_ar_push_pack_oneshot(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx0,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )
                    else:
                        tile_ar_push_pack_rs(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx0,
                            tile_t,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )

            if r1 < rows:
                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if const_expr(self.has_shared_expert):
                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                        sh_base + Int64(r1) * Int64(self.hidden_size * 2) + boff
                    )
                    a0, a1 = unpack_bf16x2(sw0)
                    a2, a3 = unpack_bf16x2(sw1)
                    a4, a5 = unpack_bf16x2(sw2)
                    a6, a7 = unpack_bf16x2(sw3)
                for k in cutlass.range_constexpr(self.top_k):
                    pair = Int64(r1) * Int64(self.top_k) + Int64(k)
                    eid = Int32(topk_ids[pair])
                    wk = Float32(topk_weights[pair])
                    if (
                        eid >= Int32(0)
                        and eid < Int32(self.experts)
                        and wk != Float32(0.0)
                    ):
                        rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                            fc2_base + pair * Int64(self.hidden_size * 2) + boff
                        )
                        v0, v1 = unpack_bf16x2(rw0)
                        v2, v3 = unpack_bf16x2(rw1)
                        v4, v5 = unpack_bf16x2(rw2)
                        v6, v7 = unpack_bf16x2(rw3)
                        a0, a1 = a0 + wk * v0, a1 + wk * v1
                        a2, a3 = a2 + wk * v2, a3 + wk * v3
                        a4, a5 = a4 + wk * v4, a5 + wk * v5
                        a6, a7 = a6 + wk * v6, a7 + wk * v7
                q0 = pack_f32x2_to_bfloat2(a0, a1)
                q1 = pack_f32x2_to_bfloat2(a2, a3)
                q2 = pack_f32x2_to_bfloat2(a4, a5)
                q3 = pack_f32x2_to_bfloat2(a6, a7)
                if const_expr(self.world_size > 1):
                    pack_idx1 = Int64(r1) * row_packs + Int64(pack_in_row)
                    if const_expr(self.mlp_transport == "oneshot"):
                        tile_ar_push_pack_oneshot(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx1,
                            q0,
                            q1,
                            q2,
                            q3,
                            rank,
                            self.world_size,
                        )
                    else:
                        tile_ar_push_pack_rs(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx1,
                            tile_t,
                            q0,
                            q1,
                            q2,
                            q3,
                            rank,
                            self.world_size,
                        )

            # Pass B: Recv + Post-FFN mHC for r0 then r1, staging y_pre in SMEM[0..4095].
            if r0 < rows:
                x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                    slot_table,
                    region_bytes,
                    shard_packs,
                    bank_off_packs,
                    ag_off_packs,
                    r0,
                    tile_t,
                    lane,
                    p0,
                    p1,
                    p2,
                    p3,
                    num_tiles=self.num_tiles,
                    rank=rank,
                    world_size=self.world_size,
                    transport=self.mlp_transport,
                    wire_mode=self.mlp_wire_mode,
                )
                ry0, ry1, ry2, ry3 = mhc_post_update_contract_tile_warp(
                    eff_resid_mid_ptr,
                    resid_out_ptr,
                    y_pre_norm_ptr,
                    tile_sq_ptr,
                    stream_mean_ptr,
                    head_hidden_ptr,
                    ffn_post_t,
                    ffn_comb_t,
                    ffn_pre_out_t,
                    token_scale_t,
                    r0,
                    tile_t,
                    lane,
                    x0,
                    x1,
                    x2,
                    x3,
                    hidden_size=self.hidden_size,
                    num_tiles=self.num_tiles,
                    epilogue_mode=self.epilogue_mode,
                    write_stream_mean=self.write_stream_mean,
                    has_token_scale=False,
                    store_y_pre=False,
                    use_mhc=self.use_mhc,
                )
                st_shared_v4_u32(smem_base + (tid << Int32(4)), ry0, ry1, ry2, ry3)

            if r1 < rows:
                x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                    slot_table,
                    region_bytes,
                    shard_packs,
                    bank_off_packs,
                    ag_off_packs,
                    r1,
                    tile_t,
                    lane,
                    q0,
                    q1,
                    q2,
                    q3,
                    num_tiles=self.num_tiles,
                    rank=rank,
                    world_size=self.world_size,
                    transport=self.mlp_transport,
                    wire_mode=self.mlp_wire_mode,
                )
                ry1_0, ry1_1, ry1_2, ry1_3 = mhc_post_update_contract_tile_warp(
                    eff_resid_mid_ptr,
                    resid_out_ptr,
                    y_pre_norm_ptr,
                    tile_sq_ptr,
                    stream_mean_ptr,
                    head_hidden_ptr,
                    ffn_post_t,
                    ffn_comb_t,
                    ffn_pre_out_t,
                    token_scale_t,
                    r1,
                    tile_t,
                    lane,
                    x0,
                    x1,
                    x2,
                    x3,
                    hidden_size=self.hidden_size,
                    num_tiles=self.num_tiles,
                    epilogue_mode=self.epilogue_mode,
                    write_stream_mean=self.write_stream_mean,
                    has_token_scale=False,
                    store_y_pre=False,
                    use_mhc=self.use_mhc,
                )
                st_shared_v4_u32(
                    smem_base + Int32(2048) + (tid << Int32(4)),
                    ry1_0,
                    ry1_1,
                    ry1_2,
                    ry1_3,
                )
            cute.arch.sync_threads()
        elif const_expr(stage_y_smem and self.num_warps == 8):
            # 1-pass 8-warp Combine + Push + Recv + Post-FFN mHC -> SMEM[0..4095] (rows <= 8, 1 RTT!).
            pack_in_row = tile_t * Int32(TILE_PACKS) + lane
            boff = Int64(pack_in_row) * Int64(16)
            r0 = warp
            if r0 < rows:
                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if const_expr(self.has_shared_expert):
                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                        sh_base + Int64(r0) * Int64(self.hidden_size * 2) + boff
                    )
                    a0, a1 = unpack_bf16x2(sw0)
                    a2, a3 = unpack_bf16x2(sw1)
                    a4, a5 = unpack_bf16x2(sw2)
                    a6, a7 = unpack_bf16x2(sw3)
                for k in cutlass.range_constexpr(self.top_k):
                    pair = Int64(r0) * Int64(self.top_k) + Int64(k)
                    eid = Int32(topk_ids[pair])
                    wk = Float32(topk_weights[pair])
                    if (
                        eid >= Int32(0)
                        and eid < Int32(self.experts)
                        and wk != Float32(0.0)
                    ):
                        rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                            fc2_base + pair * Int64(self.hidden_size * 2) + boff
                        )
                        v0, v1 = unpack_bf16x2(rw0)
                        v2, v3 = unpack_bf16x2(rw1)
                        v4, v5 = unpack_bf16x2(rw2)
                        v6, v7 = unpack_bf16x2(rw3)
                        a0, a1 = a0 + wk * v0, a1 + wk * v1
                        a2, a3 = a2 + wk * v2, a3 + wk * v3
                        a4, a5 = a4 + wk * v4, a5 + wk * v5
                        a6, a7 = a6 + wk * v6, a7 + wk * v7
                p0 = pack_f32x2_to_bfloat2(a0, a1)
                p1 = pack_f32x2_to_bfloat2(a2, a3)
                p2 = pack_f32x2_to_bfloat2(a4, a5)
                p3 = pack_f32x2_to_bfloat2(a6, a7)
                if const_expr(self.world_size > 1):
                    pack_idx0 = Int64(r0) * row_packs + Int64(pack_in_row)
                    if const_expr(self.mlp_transport == "oneshot"):
                        tile_ar_push_pack_oneshot(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx0,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )
                    else:
                        tile_ar_push_pack_rs(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx0,
                            tile_t,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )
                x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                    slot_table,
                    region_bytes,
                    shard_packs,
                    bank_off_packs,
                    ag_off_packs,
                    r0,
                    tile_t,
                    lane,
                    p0,
                    p1,
                    p2,
                    p3,
                    num_tiles=self.num_tiles,
                    rank=rank,
                    world_size=self.world_size,
                    transport=self.mlp_transport,
                    wire_mode=self.mlp_wire_mode,
                )
                ry0, ry1, ry2, ry3 = mhc_post_update_contract_tile_warp(
                    eff_resid_mid_ptr,
                    resid_out_ptr,
                    y_pre_norm_ptr,
                    tile_sq_ptr,
                    stream_mean_ptr,
                    head_hidden_ptr,
                    ffn_post_t,
                    ffn_comb_t,
                    ffn_pre_out_t,
                    token_scale_t,
                    r0,
                    tile_t,
                    lane,
                    x0,
                    x1,
                    x2,
                    x3,
                    hidden_size=self.hidden_size,
                    num_tiles=self.num_tiles,
                    epilogue_mode=self.epilogue_mode,
                    write_stream_mean=self.write_stream_mean,
                    has_token_scale=False,
                    store_y_pre=False,
                    use_mhc=self.use_mhc,
                )
                st_shared_v4_u32(smem_base + (tid << Int32(4)), ry0, ry1, ry2, ry3)
            cute.arch.sync_threads()
        else:
            r = warp
            while r < rows:
                pack_in_row = tile_t * Int32(TILE_PACKS) + lane
                boff = Int64(pack_in_row) * Int64(16)
                a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if const_expr(self.has_shared_expert):
                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                        sh_base + Int64(r) * Int64(self.hidden_size * 2) + boff
                    )
                    a0, a1 = unpack_bf16x2(sw0)
                    a2, a3 = unpack_bf16x2(sw1)
                    a4, a5 = unpack_bf16x2(sw2)
                    a6, a7 = unpack_bf16x2(sw3)

                for k in cutlass.range_constexpr(self.top_k):
                    pair = Int64(r) * Int64(self.top_k) + Int64(k)
                    eid = Int32(topk_ids[pair])
                    wk = Float32(topk_weights[pair])
                    if (
                        eid >= Int32(0)
                        and eid < Int32(self.experts)
                        and wk != Float32(0.0)
                    ):
                        rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                            fc2_base + pair * Int64(self.hidden_size * 2) + boff
                        )
                        v0, v1 = unpack_bf16x2(rw0)
                        v2, v3 = unpack_bf16x2(rw1)
                        v4, v5 = unpack_bf16x2(rw2)
                        v6, v7 = unpack_bf16x2(rw3)
                        a0, a1 = a0 + wk * v0, a1 + wk * v1
                        a2, a3 = a2 + wk * v2, a3 + wk * v3
                        a4, a5 = a4 + wk * v4, a5 + wk * v5
                        a6, a7 = a6 + wk * v6, a7 + wk * v7

                p0 = pack_f32x2_to_bfloat2(a0, a1)
                p1 = pack_f32x2_to_bfloat2(a2, a3)
                p2 = pack_f32x2_to_bfloat2(a4, a5)
                p3 = pack_f32x2_to_bfloat2(a6, a7)
                pack_idx = Int64(r) * row_packs + Int64(pack_in_row)
                if const_expr(self.world_size > 1):
                    if const_expr(self.mlp_transport == "oneshot"):
                        tile_ar_push_pack_oneshot(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )
                    else:
                        tile_ar_push_pack_rs(
                            slot_table,
                            region_bytes,
                            shard_packs,
                            bank_off_packs,
                            pack_idx,
                            tile_t,
                            p0,
                            p1,
                            p2,
                            p3,
                            rank,
                            self.world_size,
                        )
                # Keep p0..p3 directly in registers -> tile_ar_recv + mhc_post_update!
                x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                    slot_table,
                    region_bytes,
                    shard_packs,
                    bank_off_packs,
                    ag_off_packs,
                    r,
                    tile_t,
                    lane,
                    p0,
                    p1,
                    p2,
                    p3,
                    num_tiles=self.num_tiles,
                    rank=rank,
                    world_size=self.world_size,
                    transport=self.mlp_transport,
                    wire_mode=self.mlp_wire_mode,
                )
                ry0, ry1, ry2, ry3 = mhc_post_update_contract_tile_warp(
                    eff_resid_mid_ptr,
                    resid_out_ptr,
                    y_pre_norm_ptr,
                    tile_sq_ptr,
                    stream_mean_ptr,
                    head_hidden_ptr,
                    ffn_post_t,
                    ffn_comb_t,
                    ffn_pre_out_t,
                    token_scale_t,
                    r,
                    tile_t,
                    lane,
                    x0,
                    x1,
                    x2,
                    x3,
                    hidden_size=self.hidden_size,
                    num_tiles=self.num_tiles,
                    epilogue_mode=self.epilogue_mode,
                    write_stream_mean=self.write_stream_mean,
                    has_token_scale=False,
                    store_y_pre=store_y_pre,
                    use_mhc=self.use_mhc,
                )
                r += Int32(self.num_warps)
            cute.arch.sync_threads()
        return ry0, ry1, ry2, ry3

    @cute.jit
    def __call__(
        self,
        _ap0: cute.Pointer,
        _ap1: cute.Pointer,
        _ap2: cute.Pointer,
        _ap3: cute.Pointer,
        _ap4: cute.Pointer,
        _ap5: cute.Pointer,
        _ap6: cute.Pointer,
        _ap7: cute.Pointer,
        _ap8: cute.Pointer,
        _ap9: cute.Pointer,
        _ap10: cute.Pointer,
        _ap11: cute.Pointer,
        _ap12: cute.Pointer,
        _ap13: cute.Pointer,
        _ap14: cute.Pointer,
        _ap15: cute.Pointer,
        _ap16: cute.Pointer,
        _ap17: cute.Pointer,
        _ap18: cute.Pointer,
        _ap19: cute.Pointer,
        _ap20: cute.Pointer,
        _ap21: cute.Pointer,
        _ap22: cute.Pointer,
        _ap23: cute.Pointer,
        _ap24: cute.Pointer,
        _ap25: cute.Pointer,
        _ap26: cute.Pointer,
        _ap27: cute.Pointer,
        _ap28: cute.Pointer,
        _ap29: cute.Pointer,
        _ap30: cute.Pointer,
        _ap31: cute.Pointer,
        _ap32: cute.Pointer,
        _ap33: cute.Pointer,
        _ap34: cute.Pointer,
        _ap35: cute.Pointer,
        _ap36: cute.Pointer,
        _ap37: cute.Pointer,
        _ap38: cute.Pointer,
        _ap39: cute.Pointer,
        _ap40: cute.Pointer,
        _ap41: cute.Pointer,
        _ap42: cute.Pointer,
        _ap43: cute.Pointer,
        _ap44: cute.Pointer,
        _ap45: cute.Pointer,
        _ap46: cute.Pointer,
        _ap47: cute.Pointer,
        _ap48: cute.Pointer,
        _ap49: cute.Pointer,
        _ap50: cute.Pointer,
        _as0: Int64,
        _as1: Int64,
        _as2: Int64,
        _as3: Int64,
        _as4: Int64,
        scratch_ptr: cute.Pointer,
        work_ptr: cute.Pointer,
        routed_scaling_factor: Float32,
        rows: Int32,
        active_wo_groups: Int32,
        rank: Int32,
        slot_mode: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _ap0,
            _ap1,
            _ap2,
            _ap3,
            _ap4,
            _ap5,
            _ap6,
            _ap7,
            _ap8,
            _ap9,
            _ap10,
            _ap11,
            _ap12,
            _ap13,
            _ap14,
            _ap15,
            _ap16,
            _ap17,
            _ap18,
            _ap19,
            _ap20,
            _ap21,
            _ap22,
            _ap23,
            _ap24,
            _ap25,
            _ap26,
            _ap27,
            _ap28,
            _ap29,
            _ap30,
            _ap31,
            _ap32,
            _ap33,
            _ap34,
            _ap35,
            _ap36,
            _ap37,
            _ap38,
            _ap39,
            _ap40,
            _ap41,
            _ap42,
            _ap43,
            _ap44,
            _ap45,
            _ap46,
            _ap47,
            _ap48,
            _ap49,
            _ap50,
            _as0,
            _as1,
            _as2,
            _as3,
            _as4,
            scratch_ptr,
            work_ptr,
            routed_scaling_factor,
            rows,
            active_wo_groups,
            rank,
            slot_mode,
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
        _ap0: cute.Pointer,
        _ap1: cute.Pointer,
        _ap2: cute.Pointer,
        _ap3: cute.Pointer,
        _ap4: cute.Pointer,
        _ap5: cute.Pointer,
        _ap6: cute.Pointer,
        _ap7: cute.Pointer,
        _ap8: cute.Pointer,
        _ap9: cute.Pointer,
        _ap10: cute.Pointer,
        _ap11: cute.Pointer,
        _ap12: cute.Pointer,
        _ap13: cute.Pointer,
        _ap14: cute.Pointer,
        _ap15: cute.Pointer,
        _ap16: cute.Pointer,
        _ap17: cute.Pointer,
        _ap18: cute.Pointer,
        _ap19: cute.Pointer,
        _ap20: cute.Pointer,
        _ap21: cute.Pointer,
        _ap22: cute.Pointer,
        _ap23: cute.Pointer,
        _ap24: cute.Pointer,
        _ap25: cute.Pointer,
        _ap26: cute.Pointer,
        _ap27: cute.Pointer,
        _ap28: cute.Pointer,
        _ap29: cute.Pointer,
        _ap30: cute.Pointer,
        _ap31: cute.Pointer,
        _ap32: cute.Pointer,
        _ap33: cute.Pointer,
        _ap34: cute.Pointer,
        _ap35: cute.Pointer,
        _ap36: cute.Pointer,
        _ap37: cute.Pointer,
        _ap38: cute.Pointer,
        _ap39: cute.Pointer,
        _ap40: cute.Pointer,
        _ap41: cute.Pointer,
        _ap42: cute.Pointer,
        _ap43: cute.Pointer,
        _ap44: cute.Pointer,
        _ap45: cute.Pointer,
        _ap46: cute.Pointer,
        _ap47: cute.Pointer,
        _ap48: cute.Pointer,
        _ap49: cute.Pointer,
        _ap50: cute.Pointer,
        _as0: Int64,
        _as1: Int64,
        _as2: Int64,
        _as3: Int64,
        _as4: Int64,
        scratch_ptr: cute.Pointer,
        work_ptr: cute.Pointer,
        routed_scaling_factor: Float32,
        rows: Int32,
        active_wo_groups: Int32,
        rank: Int32,
        slot_mode: Int32,
    ) -> None:
        args_ptr = (
            _ap0,
            _ap1,
            _ap2,
            _ap3,
            _ap4,
            _ap5,
            _ap6,
            _ap7,
            _ap8,
            _ap9,
            _ap10,
            _ap11,
            _ap12,
            _ap13,
            _ap14,
            _ap15,
            _ap16,
            _ap17,
            _ap18,
            _ap19,
            _ap20,
            _ap21,
            _ap22,
            _ap23,
            _ap24,
            _ap25,
            _ap26,
            _ap27,
            _ap28,
            _ap29,
            _ap30,
            _ap31,
            _ap32,
            _ap33,
            _ap34,
            _ap35,
            _ap36,
            _ap37,
            _ap38,
            _ap39,
            _ap40,
            _ap41,
            _ap42,
            _ap43,
            _ap44,
            _ap45,
            _ap46,
            _ap47,
            _ap48,
            _ap49,
            _ap50,
            _as0,
            _as1,
            _as2,
            _as3,
            _as4,
        )
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        fn_dt = BFloat16 if const_expr(self.fn_is_bf16) else Float32
        norm_dt = BFloat16 if const_expr(self.norm_is_bf16) else Float32
        bias_dt = BFloat16 if const_expr(self.bias_is_bf16) else Float32

        # Single unioned shared memory buffer strictly <= smem_limit with IMMORTAL 8 KiB LUT!
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class UnionStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(UnionStorage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        smem_partials = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((2 * self.num_warps * 128,)),
        )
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

        # SmallM: preload IMMORTAL 8,192 B P1_8K_D2 LUT ONCE right at kernel entry!
        if const_expr(self.is_small_m):
            bvt_load_codebook_smem_v4_n(
                Uint32(smem_base + Int32(self.lut_offset)),
                load_arg_ptr(args_ptr, BVT_ARG_LUT_U16, Uint16, 16),
                Int32(0),
                tid,
                128,
                self.lut_entries,
            )

        ar_delta = 1 if const_expr(self.ffn_only) else 2
        if tid == Int32(0):
            eff_rows_init = rows
            if const_expr(self.has_valid_tokens):
                nv_init = Int32(
                    _flat(load_arg_ptr(args_ptr, BVT_ARG_NUM_VALID, Int32, 4), 8)[
                        Int64(0)
                    ]
                )
                if nv_init < Int32(1):
                    nv_init = Int32(1)
                if nv_init < eff_rows_init:
                    eff_rows_init = nv_init
            smem_flag[0] = eff_rows_init
            raw_epoch = ld_global_acquire_i32(
                (Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off))
            )
            smem_flag[8] = raw_epoch
            smem_flag[15] = Int32(gdim)
            gen_init = Uint32(0)
            if const_expr(self.world_size > 1):
                gen_init = tile_ar_read_epoch_only(
                    load_arg_ptr(args_ptr, BVT_ARG_SIGNAL_PTRS, Int64, 8),
                    rank,
                    slot_mode,
                )
            smem_flag[9] = gen_init.to(Int32)
            ent_cnt = (
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off) + Int64(128)
            )
            ent_sense = (
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off) + Int64(256)
            )
            is_epoch_rollover = (raw_epoch >= Int32(_LOCAL_EPOCH_ROLLOVER)) or (
                raw_epoch < Int32(0)
            )
            prev_ent = _atomic_add_acq_rel_gpu_i32(ent_cnt, Int32(1))
            if is_epoch_rollover:
                if prev_ent == Int32(gdim) - Int32(1):
                    _st_relaxed_gpu_i32(ent_cnt, Int32(0))
                    st_global_release_i32(ent_sense, Int32(-1))
                else:
                    _spin_wait_eq_i32(ent_sense, Int32(-1))
            else:
                if prev_ent == Int32(gdim) - Int32(1):
                    _st_relaxed_gpu_i32(ent_cnt, Int32(0))
                    st_global_release_i32(ent_sense, raw_epoch + Int32(1))
        cute.arch.sync_threads()
        if (smem_flag[8] >= Int32(_LOCAL_EPOCH_ROLLOVER)) or (smem_flag[8] < Int32(0)):
            # Rollover (once every 2^31 - 2 launches): cooperatively zero all sync/sense
            # words outside [epoch_word_off, epoch_word_off + 384) so wrapping back to
            # epoch 1 can never collide with stale sense values from earlier launches.
            n_sync_words = Int32(layout.sync_bytes // 4)
            ep_lo_w = Int32(layout.epoch_word_off // 4)
            ep_hi_w = Int32((layout.epoch_word_off + 384) // 4)
            w_idx = cta * Int32(self.threads) + tid
            w_step = Int32(gdim) * Int32(self.threads)
            scratch_base_r = Int64(scratch_ptr.toint())
            while w_idx < n_sync_words:
                if (w_idx < ep_lo_w) or (w_idx >= ep_hi_w):
                    _st_relaxed_gpu_i32(
                        scratch_base_r + Int64(w_idx) * Int64(4), Int32(0)
                    )
                w_idx += w_step
            fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                ent_cnt_r = scratch_base_r + Int64(layout.epoch_word_off) + Int64(128)
                ent_sense_r = scratch_base_r + Int64(layout.epoch_word_off) + Int64(256)
                prev_ent_r = _atomic_add_acq_rel_gpu_i32(ent_cnt_r, Int32(1))
                if prev_ent_r == Int32(gdim) - Int32(1):
                    _st_relaxed_gpu_i32(ent_cnt_r, Int32(0))
                    st_global_release_i32(ent_sense_r, Int32(1))
                else:
                    _spin_wait_eq_i32(ent_sense_r, Int32(1))
                smem_flag[8] = Int32(0)
            cute.arch.sync_threads()
        rows = smem_flag[0]

        # PHASE 0 & PHASE 1 (Full Layer Only):
        #   Phase 0: invRoPE + WO-A || Background Stage B0 (attn.fn + Sinkhorn)
        #   Phase 1: WO-B (direct PCIe push!) || Tile Attn-AR + Post-Attn mHC + Pre-FFN Norm/MXFP8
        # =====================================================================
        if const_expr(not self.ffn_only):
            grid_ctas_p0 = smem_flag[15]
            wo_n_step = (
                32
                if (
                    self.use_midm_mxfp8_wo_a
                    or (not self.is_small_m)
                    or self.use_smallm_n32_wo_a
                )
                else 16
            )
            wo_n_blocks = self.local_groups * (self.rank_dim // wo_n_step)
            wo_total_tasks = wo_n_blocks * self.wo_a_split_k
            fn0_ctas_eff = self.fn_ctas if self.has_attn_fn else 0
            eff_wo_sk_p0 = Int32(self.wo_a_split_k)
            eff_woa_tasks = Int32(wo_total_tasks)
            if const_expr(self.use_midm_mxfp8_wo_a):
                active_wo_blocks = active_wo_groups * Int32(self.rank_dim // 32)
                eff_woa_tasks = active_wo_blocks * eff_wo_sk_p0
            elif const_expr((not self.is_small_m) or self.use_smallm_n32_wo_a):
                active_wo_blocks = active_wo_groups * Int32(self.rank_dim // 32)
                if const_expr(self.wo_a_split_k > 1):
                    if const_expr(self.is_small_m):
                        if (
                            active_wo_groups < Int32(self.local_groups)
                            and (
                                active_wo_blocks * Int32(8) + Int32(fn0_ctas_eff)
                                <= grid_ctas_p0
                            )
                            and (active_wo_blocks * Int32(8) <= Int32(512))
                        ):
                            eff_wo_sk_p0 = Int32(8)
                        elif (
                            active_wo_groups < Int32(self.local_groups)
                            and (
                                active_wo_blocks * Int32(7) + Int32(fn0_ctas_eff)
                                <= grid_ctas_p0
                            )
                            and (active_wo_blocks * Int32(7) <= Int32(448))
                        ):
                            eff_wo_sk_p0 = Int32(7)
                    else:
                        if (
                            active_wo_groups < Int32(self.local_groups)
                            and (
                                active_wo_blocks * Int32(5) + Int32(fn0_ctas_eff)
                                <= grid_ctas_p0
                            )
                            and (active_wo_blocks * Int32(5) <= Int32(320))
                        ):
                            eff_wo_sk_p0 = Int32(5)
                eff_woa_tasks = active_wo_blocks * eff_wo_sk_p0
            fn_prods_p0 = (
                (
                    cutlass.min(rows, Int32(self.fn_ctas))
                    if rows > Int32(1)
                    else Int32(1)
                )
                if const_expr(self.has_attn_fn)
                else Int32(0)
            )
            wo_b_blocks = (
                (self.hidden_size // 32)
                if self.use_midm_smem_x_wo_b
                else (self.hidden_size // 16)
            )
            wo_b_per_tile = (
                (TILE_COLS // 32) if self.use_midm_smem_x_wo_b else (TILE_COLS // 16)
            )
            inline_p1_recv = (
                (rows <= Int32(4))
                if const_expr(self.is_small_m)
                else cutlass.Boolean(False)
            )
            k_recv_p1 = Int32(1)
            if const_expr(self.is_small_m):
                if rows > Int32(8) and grid_ctas_p0 >= Int32(
                    wo_b_blocks + 4 * self.num_tiles
                ):
                    k_recv_p1 = Int32(4)
                elif rows > Int32(4) and grid_ctas_p0 >= Int32(
                    wo_b_blocks + 2 * self.num_tiles
                ):
                    k_recv_p1 = Int32(2)
            else:
                # 1-Wave MidM WO-B (160 CTAs for N=32): cap k_recv_p1 at 8 so
                # wo_b_blocks (160) + 20*8 (160) = 320 <= 336 keeps midm_ext_p1_recv=True
                # (100% WO-B <-> Attn-AR overlap + pipelined 2-pass push/recv for M=65..128!).
                if rows > Int32(48) and grid_ctas_p0 >= Int32(
                    max(wo_b_blocks, 8 * self.num_tiles)
                ):
                    k_recv_p1 = Int32(8)
                elif rows > Int32(32) and grid_ctas_p0 >= Int32(
                    max(wo_b_blocks, 6 * self.num_tiles)
                ):
                    k_recv_p1 = Int32(6)
                elif rows > Int32(16) and grid_ctas_p0 >= Int32(
                    max(wo_b_blocks, 4 * self.num_tiles)
                ):
                    k_recv_p1 = Int32(4)
                elif rows > Int32(8) and grid_ctas_p0 >= Int32(
                    max(wo_b_blocks, 2 * self.num_tiles)
                ):
                    k_recv_p1 = Int32(2)
                else:
                    k_recv_p1 = Int32(1)
            recv_total_p1 = Int32(self.num_tiles) * k_recv_p1
            p1_non_fn_need = (
                Int32(wo_b_blocks) + (Int32(0) if inline_p1_recv else recv_total_p1)
                if const_expr(self.is_small_m)
                else cutlass.max(Int32(wo_b_blocks), recv_total_p1)
            )
            overlap_attn_ar_p0 = (
                (grid_ctas_p0 >= Int32(wo_b_blocks))
                if const_expr(not self.is_small_m)
                else (grid_ctas_p0 >= Int32(wo_b_blocks + self.num_tiles))
            )
            decouple_attn_fn = (
                (grid_ctas_p0 >= eff_woa_tasks + Int32(self.fn_ctas))
                and (grid_ctas_p0 >= p1_non_fn_need + Int32(self.fn_ctas))
                if const_expr(self.has_attn_fn)
                else cutlass.Boolean(False)
            )
            split_p0 = decouple_attn_fn or (
                grid_ctas_p0 >= eff_woa_tasks + Int32(fn0_ctas_eff)
            )
            fn0_cta_base = (
                (grid_ctas_p0 - Int32(self.fn_ctas))
                if decouple_attn_fn
                else eff_woa_tasks
            )
            is_decoupled_fn0 = decouple_attn_fn and (cta >= fn0_cta_base)

            # Store P0->P1 scalar controls in smem_flag[4..7, 12..14] -> 0 live prologue regs (0B lmem!).
            p0_wo_prods_init = active_wo_groups * Int32(self.rank_dim // wo_n_step)
            p0_prods_init = p0_wo_prods_init + (
                Int32(0) if decouple_attn_fn else fn_prods_p0
            )
            use_wo_a_grp_sync = (
                split_p0
                and overlap_attn_ar_p0
                and (decouple_attn_fn or const_expr(not self.has_attn_fn))
                and const_expr(
                    (self.local_groups <= 8) and ((self.rank_dim % 128) == 0)
                )
            )
            if tid == Int32(0):
                smem_flag[4] = fn0_cta_base
                smem_flag[5] = p0_prods_init
                smem_flag[6] = (
                    Int32(2)
                    if use_wo_a_grp_sync
                    else (Int32(1) if split_p0 else Int32(0))
                )
                smem_flag[7] = fn_prods_p0
                smem_flag[12] = Int32(1) if is_decoupled_fn0 else Int32(0)
                smem_flag[13] = Int32(1) if decouple_attn_fn else Int32(0)
                smem_flag[14] = k_recv_p1
            cute.arch.sync_threads()

            if const_expr(self.use_midm_mxfp8_wo_a):
                if smem_flag[12] == Int32(0):
                    quant_ctas_p0 = (
                        smem_flag[4] if (smem_flag[13] == Int32(1)) else grid_ctas_p0
                    )
                    woa_xfp8_off = layout.fc2_routes_off
                    woa_xsf_off = woa_xfp8_off + align_up(
                        self.max_tokens * self.local_groups * self.group_width,
                        SCRATCH_ALIGN_BYTES,
                    )
                    if cta < quant_ctas_p0:
                        wo_a_inv_rope_quant_mxfp8_cta(
                            load_arg_ptr(args_ptr, BVT_ARG_ATTN_OUT, BFloat16),
                            _flat(load_arg_ptr(args_ptr, BVT_ARG_POSITIONS, Int64, 8)),
                            load_arg_ptr(args_ptr, BVT_ARG_COS_SIN, Float32),
                            _sptr(work_ptr, Uint8, woa_xfp8_off),
                            _sptr(work_ptr, Uint8, woa_xsf_off),
                            cta,
                            quant_ctas_p0,
                            tid,
                            rows,
                            active_wo_groups,
                            load_arg_i64(args_ptr, BVT_ARG_COS_SIN_STRIDE),
                            local_groups=self.local_groups,
                            group_width=self.group_width,
                            fuse_inv_rope=self.fuse_inv_rope,
                            head_dim=self.head_dim,
                            nope_dim=self.nope_dim,
                            rope_dim=self.rope_dim,
                        )
                    _producer_barrier(
                        _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                        _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                        10,
                        (smem_flag[8] + Int32(1)),
                        cta < quant_ctas_p0,
                        quant_ctas_p0,
                        tid,
                        do_fence=False,
                        slot_stride_bytes=128,
                    )

            is_p0_prod = cutlass.Boolean(False)
            do_wo_a = (smem_flag[12] == Int32(0)) and (
                (cta < eff_woa_tasks) or (smem_flag[6] == Int32(0))
            )
            if do_wo_a:
                t_wo = cta
                while t_wo < eff_woa_tasks:
                    if const_expr(self.is_small_m and self.use_smallm_n32_wo_a):
                        wo_a_smallm_n32_cta(
                            load_arg_ptr(args_ptr, BVT_ARG_ATTN_OUT, BFloat16),
                            _flat(load_arg_ptr(args_ptr, BVT_ARG_POSITIONS, Int64, 8)),
                            load_arg_ptr(args_ptr, BVT_ARG_COS_SIN, Float32),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_A_W, Uint8),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_A_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            _sptr(work_ptr, Float32, layout.wo_splitk_off),
                            _sptr(scratch_ptr, Int32, layout.wo_splitk_flags_off),
                            smem_base,
                            smem_flag,
                            t_wo // eff_wo_sk_p0,
                            t_wo % eff_wo_sk_p0,
                            tid,
                            rows,
                            active_wo_groups,
                            load_arg_i64(args_ptr, BVT_ARG_COS_SIN_STRIDE),
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            group_width=self.group_width,
                            max_split_k=max(self.wo_a_split_k, 8),
                            fuse_inv_rope=self.fuse_inv_rope,
                            max_tokens=self.max_tokens,
                            head_dim=self.head_dim,
                            nope_dim=self.nope_dim,
                            rope_dim=self.rope_dim,
                            flag_stride_bytes=128,
                            eff_split_k=eff_wo_sk_p0,
                            use_mxfp8_mma=self.use_mxfp8_wo_a,
                            emit_mxfp8_out=self.use_mxfp8_wo_b,
                        )
                    elif const_expr(self.is_small_m):
                        wo_a_tile_cta(
                            load_arg_ptr(args_ptr, BVT_ARG_ATTN_OUT, BFloat16),
                            _flat(load_arg_ptr(args_ptr, BVT_ARG_POSITIONS, Int64, 8)),
                            load_arg_ptr(args_ptr, BVT_ARG_COS_SIN, Float32),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_A_W, Uint8),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_A_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            _sptr(work_ptr, Float32, layout.wo_splitk_off),
                            _sptr(scratch_ptr, Int32, layout.wo_splitk_flags_off),
                            smem_partials,
                            smem_flag,
                            t_wo // Int32(self.wo_a_split_k),
                            t_wo % Int32(self.wo_a_split_k),
                            tid,
                            rows,
                            active_wo_groups,
                            load_arg_i64(args_ptr, BVT_ARG_COS_SIN_STRIDE),
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            group_width=self.group_width,
                            split_k=self.wo_a_split_k,
                            num_warps=self.num_warps,
                            fuse_inv_rope=self.fuse_inv_rope,
                            head_dim=self.head_dim,
                            nope_dim=self.nope_dim,
                            rope_dim=self.rope_dim,
                            mt_group=2,
                            flag_stride_bytes=128,
                        )
                    elif const_expr(self.use_midm_mxfp8_wo_a):
                        woa_xfp8_off_w = layout.fc2_routes_off
                        woa_xsf_off_w = woa_xfp8_off_w + align_up(
                            self.max_tokens * self.local_groups * self.group_width,
                            SCRATCH_ALIGN_BYTES,
                        )
                        wo_a_midm_mxfp8_cta(
                            _sptr(work_ptr, Uint8, woa_xfp8_off_w),
                            _sptr(work_ptr, Uint8, woa_xsf_off_w),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_A_W, Uint8),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_A_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            _sptr(work_ptr, Float32, layout.wo_splitk_off),
                            _sptr(scratch_ptr, Int32, layout.wo_splitk_flags_off),
                            smem_base,
                            smem_flag,
                            t_wo // eff_wo_sk_p0,
                            t_wo % eff_wo_sk_p0,
                            tid,
                            rows,
                            active_wo_groups,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            group_width=self.group_width,
                            split_k=self.wo_a_split_k,
                            max_tokens=self.max_tokens,
                            flag_stride_bytes=128,
                            eff_split_k=eff_wo_sk_p0,
                            emit_mxfp8_out=self.use_mxfp8_wo_b,
                        )
                    else:
                        wo_a_midm_smem_cta(
                            load_arg_ptr(args_ptr, BVT_ARG_ATTN_OUT, BFloat16),
                            _flat(load_arg_ptr(args_ptr, BVT_ARG_POSITIONS, Int64, 8)),
                            load_arg_ptr(args_ptr, BVT_ARG_COS_SIN, Float32),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_A_W, Uint8),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_A_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            _sptr(work_ptr, Float32, layout.wo_splitk_off),
                            _sptr(scratch_ptr, Int32, layout.wo_splitk_flags_off),
                            smem_base,
                            smem_flag,
                            t_wo // eff_wo_sk_p0,
                            t_wo % eff_wo_sk_p0,
                            tid,
                            rows,
                            active_wo_groups,
                            load_arg_i64(args_ptr, BVT_ARG_COS_SIN_STRIDE),
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            group_width=self.group_width,
                            split_k=self.wo_a_split_k,
                            fuse_inv_rope=self.fuse_inv_rope,
                            max_tokens=self.max_tokens,
                            head_dim=self.head_dim,
                            nope_dim=self.nope_dim,
                            rope_dim=self.rope_dim,
                            flag_stride_bytes=128,
                            eff_split_k=eff_wo_sk_p0,
                            use_mxfp8_mma=self.use_mxfp8_wo_a,
                            emit_mxfp8_out=self.use_mxfp8_wo_b,
                        )
                    if smem_flag[0] != Int32(0):
                        if smem_flag[6] == Int32(2):
                            if tid == Int32(0):
                                n_blk_pg = Int32(self.rank_dim // wo_n_step)
                                g_done = (t_wo // eff_wo_sk_p0) // n_blk_pg
                                gc_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.sync_tree_off)
                                    + Int64(g_done) * Int64(128)
                                )
                                prev_g = _atomic_add_acq_rel_gpu_i32(gc_addr, Int32(1))
                                if prev_g == n_blk_pg - Int32(1):
                                    _st_relaxed_gpu_i32(gc_addr, Int32(0))
                                    st_global_release_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.sync_tree_off + 8 * 128)
                                        + Int64(g_done) * Int64(128),
                                        smem_flag[8] + Int32(1),
                                    )
                        else:
                            is_p0_prod = cutlass.Boolean(True)
                    t_wo = (
                        eff_woa_tasks
                        if (smem_flag[6] != Int32(0))
                        else (t_wo + smem_flag[15])
                    )

            if const_expr(self.has_attn_fn):
                split_p0_f = smem_flag[6] != Int32(0)
                fn0_base_f = smem_flag[4]
                do_fn0 = (
                    (cta >= fn0_base_f and cta < fn0_base_f + Int32(self.fn_ctas))
                    if split_p0_f
                    else (cta < Int32(self.fn_ctas))
                )
                if do_fn0:
                    fi0 = (cta - fn0_base_f) if split_p0_f else cta
                    while fi0 < Int32(self.fn_ctas):
                        mhc_background_fn_sinkhorn_cta(
                            load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16),
                            load_arg_ptr(args_ptr, BVT_ARG_ATTN_FN, fn_dt),
                            _flat(
                                load_arg_ptr(args_ptr, BVT_ARG_ATTN_SCALE, Float32, 4),
                                16,
                            ),
                            _flat(
                                load_arg_ptr(args_ptr, BVT_ARG_ATTN_BIAS, Float32, 4),
                                16,
                            ),
                            _flat(
                                _sptr(work_ptr, Float32, layout.fn0_partials_off), 28
                            ),
                            _sptr(work_ptr, Float32, layout.fn0_partials_off),
                            _sptr(scratch_ptr, Int32, layout.fn0_arrive_off),
                            _flat(_sptr(work_ptr, Float32, layout.attn_pre_off), 24),
                            _flat(_sptr(work_ptr, Float32, layout.attn_post_off), 24),
                            _flat(_sptr(work_ptr, Float32, layout.attn_comb_off), 24),
                            smem_partials,
                            smem_flag,
                            fi0,
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            fn_ctas=self.fn_ctas,
                            num_warps=self.num_warps,
                            fn_is_bf16=self.fn_is_bf16,
                            rms_eps=self.rms_eps,
                            hc_eps=self.hc_eps,
                            sinkhorn_iters=self.sinkhorn_iters,
                            replay_tag=(
                                (smem_flag[8] + Int32(1)) if split_p0_f else Int32(0)
                            ),
                            stage_resid_smem=True,
                            parallel_sinkhorn_min_tokens=2,
                            do_fence=False,
                        )
                        if smem_flag[0] != Int32(0):
                            if smem_flag[13] != Int32(0):
                                if tid == Int32(0):
                                    fn_p0_r = smem_flag[7]
                                    if fn_p0_r == Int32(1):
                                        st_global_release_i32(
                                            Int64(scratch_ptr.toint())
                                            + Int64(layout.fn0_arrive_off + 12),
                                            (smem_flag[8] + Int32(1)),
                                        )
                                    else:
                                        prev_f0 = _atomic_add_acq_rel_gpu_i32(
                                            Int64(scratch_ptr.toint())
                                            + Int64(layout.fn0_arrive_off + 8),
                                            Int32(1),
                                        )
                                        if prev_f0 == fn_p0_r - Int32(1):
                                            _st_relaxed_gpu_i32(
                                                Int64(scratch_ptr.toint())
                                                + Int64(layout.fn0_arrive_off + 8),
                                                Int32(0),
                                            )
                                            st_global_release_i32(
                                                Int64(scratch_ptr.toint())
                                                + Int64(layout.fn0_arrive_off + 12),
                                                (smem_flag[8] + Int32(1)),
                                            )
                            else:
                                is_p0_prod = cutlass.Boolean(True)
                        fi0 = (
                            Int32(self.fn_ctas) if split_p0_f else (fi0 + smem_flag[15])
                        )

            if smem_flag[6] == Int32(1):
                if smem_flag[12] == Int32(0):
                    _producer_barrier(
                        _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                        _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                        0,
                        (smem_flag[8] + Int32(1)),
                        is_p0_prod,
                        smem_flag[5],
                        tid,
                        do_fence=False,
                        slot_stride_bytes=128,
                    )
            elif smem_flag[6] == Int32(0):
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    0,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    smem_flag[15],
                    do_fence=False,
                    slot_stride_bytes=128,
                )

            # Phase 1: 320-CTA N16 WO-B || Tile Attn-AR + Post-Attn mHC + Pre-FFN Norm!
            grid_ctas = smem_flag[15]
            shard_p1 = load_arg_i64(args_ptr, BVT_ARG_SHARD_PACKS)
            region_b_p1 = load_arg_i64(args_ptr, BVT_ARG_REGION_PACKS) * Int64(16)
            slot_table_attn, bank_off_attn = tile_ar_slot_and_bank_offset(
                load_arg_ptr(args_ptr, BVT_ARG_PEER_PTRS, Int64, 8),
                smem_flag[9].to(Uint32),
                load_arg_i64(args_ptr, BVT_ARG_BANK_STRIDE_PACKS),
                slot_mode,
                self.num_banks,
            )
            overlap_attn_ar = (
                (grid_ctas >= Int32(wo_b_blocks))
                if const_expr(not self.is_small_m)
                else (grid_ctas >= Int32(wo_b_blocks + self.num_tiles))
            )
            # SmallM M<=2 direct oneshot push overlaps PCIe with WO-B; M>=4 keeps 512B MPS bursts in do_recv_p1.
            wob_direct_push = self.is_small_m and (
                (self.transport == "oneshot" and self.max_tokens <= 2)
                or self.wob_direct_push_rsag
            )
            if overlap_attn_ar:
                do_recv_p1 = cutlass.Boolean(False)
                tile_t_p1 = Int32(0)
                sub_r_p1 = Int32(0)
                if smem_flag[12] == Int32(0):
                    k_recv_p1_l = smem_flag[14]
                    if const_expr(self.is_small_m):
                        if cta < Int32(wo_b_blocks):
                            wo_grp_s_base = (
                                (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.sync_tree_off + 8 * 128)
                                )
                                if (smem_flag[6] == Int32(2))
                                else Int64(0)
                            )
                            if const_expr(self.use_smallm_smem_wo_b):
                                wo_b_smallm_mxfp8_cta(
                                    _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                                    load_arg_ptr(args_ptr, BVT_ARG_WO_B_W, Uint8),
                                    load_arg_ptr(args_ptr, BVT_ARG_WO_B_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.wo_local_off),
                                    slot_table_attn,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off_attn,
                                    smem_base,
                                    cta,
                                    tid,
                                    rows,
                                    active_wo_groups,
                                    hidden_size=self.hidden_size,
                                    local_groups=self.local_groups,
                                    rank_dim=self.rank_dim,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                    push_pcie=wob_direct_push,
                                    max_tokens=self.max_tokens,
                                    wait_grp_sense_base=wo_grp_s_base,
                                    expected_grp_sense=(smem_flag[8] + Int32(1)),
                                    use_mxfp8_mma=self.use_mxfp8_wo_b,
                                )
                            elif const_expr(self.use_mxfp8_wo_b):
                                wo_b_smallm_reg_mxfp8_cta(
                                    _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                                    load_arg_ptr(args_ptr, BVT_ARG_WO_B_W, Uint8),
                                    load_arg_ptr(args_ptr, BVT_ARG_WO_B_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.wo_local_off),
                                    slot_table_attn,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off_attn,
                                    smem_partials,
                                    cta,
                                    tid,
                                    rows,
                                    active_wo_groups,
                                    hidden_size=self.hidden_size,
                                    local_groups=self.local_groups,
                                    rank_dim=self.rank_dim,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                    push_pcie=wob_direct_push,
                                    max_tokens=self.max_tokens,
                                    wait_grp_sense_base=wo_grp_s_base,
                                    expected_grp_sense=(smem_flag[8] + Int32(1)),
                                )
                            else:
                                wo_b_tile_cta(
                                    _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                                    load_arg_ptr(args_ptr, BVT_ARG_WO_B_W, Uint8),
                                    load_arg_ptr(args_ptr, BVT_ARG_WO_B_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.wo_local_off),
                                    slot_table_attn,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off_attn,
                                    smem_partials,
                                    cta,
                                    tid,
                                    rows,
                                    active_wo_groups,
                                    hidden_size=self.hidden_size,
                                    local_groups=self.local_groups,
                                    rank_dim=self.rank_dim,
                                    num_warps=self.num_warps,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                    mt_group=2,
                                    push_pcie=wob_direct_push,
                                    wait_grp_sense_base=wo_grp_s_base,
                                    expected_grp_sense=(smem_flag[8] + Int32(1)),
                                )
                            t_id = cta >> Int32(4)
                            need_loc_wob_s = (
                                True
                                if const_expr(
                                    (not wob_direct_push)
                                    or (self.world_size == 1)
                                    or (self.transport == "oneshot")
                                )
                                else ((t_id % Int32(self.world_size)) == rank)
                            )
                            if inline_p1_recv or need_loc_wob_s:
                                s_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.wo_tile_ready_off)
                                ) + Int64((Int32(self.num_tiles) + t_id) * Int32(128))
                                if tid == Int32(0):
                                    r_addr = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.wo_tile_ready_off)
                                    ) + Int64(t_id) * Int64(128)
                                    prev_w = _atomic_add_acq_rel_gpu_i32(
                                        r_addr, Int32(1)
                                    )
                                    if prev_w == Int32(wo_b_per_tile - 1):
                                        _st_relaxed_gpu_i32(r_addr, Int32(0))
                                        if inline_p1_recv:
                                            smem_flag[0] = Int32(1)
                                        else:
                                            st_global_release_i32(
                                                s_addr, (smem_flag[8] + Int32(1))
                                            )
                                            smem_flag[0] = Int32(0)
                                    else:
                                        smem_flag[0] = Int32(0)
                                cute.arch.sync_threads()
                                if inline_p1_recv and smem_flag[0] != Int32(0):
                                    do_recv_p1 = cutlass.Boolean(True)
                                    tile_t_p1 = t_id
                                    sub_r_p1 = Int32(0)
                        elif (not inline_p1_recv) and (
                            cta
                            < Int32(wo_b_blocks) + Int32(self.num_tiles) * k_recv_p1_l
                        ):
                            rel_r = cta - Int32(wo_b_blocks)
                            tile_t_p1 = rel_r % Int32(self.num_tiles)
                            sub_r_p1 = rel_r // Int32(self.num_tiles)
                            need_wait_s = (
                                True
                                if const_expr(
                                    (not wob_direct_push)
                                    or (self.world_size == 1)
                                    or (self.transport == "oneshot")
                                )
                                else ((tile_t_p1 % Int32(self.world_size)) == rank)
                            )
                            if need_wait_s:
                                s_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.wo_tile_ready_off)
                                ) + Int64(
                                    (Int32(self.num_tiles) + tile_t_p1) * Int32(128)
                                )
                                if tid == Int32(0):
                                    _spin_wait_eq_i32(s_addr, (smem_flag[8] + Int32(1)))
                                cute.arch.sync_threads()
                            do_recv_p1 = cutlass.Boolean(True)
                    else:
                        # MidM 1-Wave 320-CTA WO-B: overlap Attn-AR on idle CTAs [320..320+20*k_recv_p1)
                        # whenever they fit without colliding with decoupled attn.fn (e.g. M <= 16 on 376 CTAs!).
                        cta_p1_lim = (
                            smem_flag[4] if (smem_flag[13] != Int32(0)) else grid_ctas
                        )
                        midm_ext_p1_recv = (
                            Int32(wo_b_blocks) + Int32(self.num_tiles) * k_recv_p1_l
                            <= cta_p1_lim
                        )
                        if cta < Int32(wo_b_blocks):
                            m_tiles_wob = (rows + Int32(7)) >> Int32(3)
                            wo_grp_s_base = (
                                (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.sync_tree_off + 8 * 128)
                                )
                                if (smem_flag[6] == Int32(2))
                                else Int64(0)
                            )
                            if const_expr(self.use_midm_smem_x_wo_b):
                                wo_b_midm_smem_x_cta(
                                    _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                                    load_arg_ptr(args_ptr, BVT_ARG_WO_B_W, Uint8),
                                    load_arg_ptr(args_ptr, BVT_ARG_WO_B_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.wo_local_off),
                                    slot_table_attn,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off_attn,
                                    smem_base,
                                    cta,
                                    tid,
                                    rows,
                                    active_wo_groups,
                                    hidden_size=self.hidden_size,
                                    local_groups=self.local_groups,
                                    rank_dim=self.rank_dim,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                    push_pcie=wob_direct_push,
                                    max_tokens=self.max_tokens,
                                    wait_grp_sense_base=wo_grp_s_base,
                                    expected_grp_sense=(smem_flag[8] + Int32(1)),
                                )
                            else:
                                wo_b_midm_smem_cta(
                                    _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                                    load_arg_ptr(args_ptr, BVT_ARG_WO_B_W, Uint8),
                                    load_arg_ptr(args_ptr, BVT_ARG_WO_B_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.wo_local_off),
                                    slot_table_attn,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off_attn,
                                    smem_base,
                                    cta,
                                    tid,
                                    rows,
                                    active_wo_groups,
                                    hidden_size=self.hidden_size,
                                    local_groups=self.local_groups,
                                    rank_dim=self.rank_dim,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.transport,
                                    push_pcie=wob_direct_push,
                                    max_tokens=self.max_tokens,
                                    wait_grp_sense_base=wo_grp_s_base,
                                    expected_grp_sense=(smem_flag[8] + Int32(1)),
                                    use_mxfp8_mma=self.use_mxfp8_wo_b,
                                )
                            t_id = (
                                (cta >> Int32(3))
                                if const_expr(self.use_midm_smem_x_wo_b)
                                else (cta >> Int32(4))
                            )
                            need_loc_wob_m = (
                                True
                                if const_expr(
                                    (not wob_direct_push)
                                    or (self.world_size == 1)
                                    or (self.transport == "oneshot")
                                )
                                else ((t_id % Int32(self.world_size)) == rank)
                            )
                            if need_loc_wob_m:
                                if tid == Int32(0):
                                    r_addr = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.wo_tile_ready_off)
                                    ) + Int64(t_id) * Int64(128)
                                    s_addr = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.wo_tile_ready_off)
                                    ) + Int64(
                                        (Int32(self.num_tiles) + t_id) * Int32(128)
                                    )
                                    prev_w = _atomic_add_acq_rel_gpu_i32(
                                        r_addr, Int32(1)
                                    )
                                    if prev_w == Int32(wo_b_per_tile - 1):
                                        _st_relaxed_gpu_i32(r_addr, Int32(0))
                                        st_global_release_i32(
                                            s_addr, (smem_flag[8] + Int32(1))
                                        )
                                cute.arch.sync_threads()
                            if (not midm_ext_p1_recv) and (
                                cta < Int32(self.num_tiles) * k_recv_p1_l
                            ):
                                tile_t_p1 = cta // k_recv_p1_l
                                sub_r_p1 = cta % k_recv_p1_l
                                need_wait_m = (
                                    True
                                    if const_expr(
                                        (not wob_direct_push)
                                        or (self.world_size == 1)
                                        or (self.transport == "oneshot")
                                    )
                                    else ((tile_t_p1 % Int32(self.world_size)) == rank)
                                )
                                if need_wait_m:
                                    s_addr = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.wo_tile_ready_off)
                                    ) + Int64(
                                        (Int32(self.num_tiles) + tile_t_p1) * Int32(128)
                                    )
                                    if tid == Int32(0):
                                        _spin_wait_eq_i32(
                                            s_addr, (smem_flag[8] + Int32(1))
                                        )
                                    cute.arch.sync_threads()
                                do_recv_p1 = cutlass.Boolean(True)
                        elif (not midm_ext_p1_recv) and (
                            cta < Int32(self.num_tiles) * k_recv_p1_l
                        ):
                            tile_t_p1 = cta // k_recv_p1_l
                            sub_r_p1 = cta % k_recv_p1_l
                            need_wait_m = (
                                True
                                if const_expr(
                                    (not wob_direct_push)
                                    or (self.world_size == 1)
                                    or (self.transport == "oneshot")
                                )
                                else ((tile_t_p1 % Int32(self.world_size)) == rank)
                            )
                            if need_wait_m:
                                s_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.wo_tile_ready_off)
                                ) + Int64(
                                    (Int32(self.num_tiles) + tile_t_p1) * Int32(128)
                                )
                                if tid == Int32(0):
                                    _spin_wait_eq_i32(s_addr, (smem_flag[8] + Int32(1)))
                                cute.arch.sync_threads()
                            do_recv_p1 = cutlass.Boolean(True)
                        elif midm_ext_p1_recv and (
                            cta
                            < Int32(wo_b_blocks) + Int32(self.num_tiles) * k_recv_p1_l
                        ):
                            rel_r = cta - Int32(wo_b_blocks)
                            tile_t_p1 = rel_r % Int32(self.num_tiles)
                            sub_r_p1 = rel_r // Int32(self.num_tiles)
                            need_wait_m = (
                                True
                                if const_expr(
                                    (not wob_direct_push)
                                    or (self.world_size == 1)
                                    or (self.transport == "oneshot")
                                )
                                else ((tile_t_p1 % Int32(self.world_size)) == rank)
                            )
                            if need_wait_m:
                                s_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.wo_tile_ready_off)
                                ) + Int64(
                                    (Int32(self.num_tiles) + tile_t_p1) * Int32(128)
                                )
                                if tid == Int32(0):
                                    _spin_wait_eq_i32(s_addr, (smem_flag[8] + Int32(1)))
                                cute.arch.sync_threads()
                            do_recv_p1 = cutlass.Boolean(True)

                if do_recv_p1:
                    ag_off_p1 = load_arg_i64(args_ptr, BVT_ARG_AG_OFF_PACKS)
                    attn_pre_t = _flat(
                        _sptr(work_ptr, Float32, layout.attn_pre_off)
                        if const_expr(self.has_attn_fn)
                        else load_arg_ptr(args_ptr, BVT_ARG_ATTN_PRE_IN, Float32, 4),
                        24,
                    )
                    attn_post_t = _flat(
                        _sptr(work_ptr, Float32, layout.attn_post_off)
                        if const_expr(self.has_attn_fn)
                        else load_arg_ptr(args_ptr, BVT_ARG_ATTN_POST_IN, Float32, 4),
                        24,
                    )
                    attn_comb_t = _flat(
                        _sptr(work_ptr, Float32, layout.attn_comb_off)
                        if const_expr(self.has_attn_fn)
                        else load_arg_ptr(args_ptr, BVT_ARG_ATTN_COMB_IN, Float32, 4),
                        24,
                    )
                    k_recv_p1_r = smem_flag[14]
                    recv_total_p1_r = Int32(self.num_tiles) * k_recv_p1_r
                    row_packs = Int64(self.hidden_size // 8)
                    wo_loc_base = Int64(work_ptr.toint()) + Int64(layout.wo_local_off)
                    r_stride = k_recv_p1_r * Int32(self.num_warps)
                    need_loc_p1 = (
                        True
                        if const_expr(
                            (not wob_direct_push)
                            or (self.world_size == 1)
                            or (self.transport == "oneshot")
                        )
                        else ((tile_t_p1 % Int32(self.world_size)) == rank)
                    )
                    # Start Attn-AR IMMEDIATELY without waiting for attn.fn (100% overlap of Sinkhorn + PCIe AR!).
                    # Stage up to 2 row passes in SMEM (2x2048B SmallM, 2x4096B MidM) -> ZERO y_pre_norm HBM roundtrip for ALL M <= 128!
                    n_r_iters = (rows + r_stride - Int32(1)) // r_stride
                    smem_row_bytes = (
                        Int32(2048) if const_expr(self.is_small_m) else Int32(4096)
                    )
                    keep_p1_y_smem = n_r_iters <= Int32(2)
                    # Pipeline all P2P RS/oneshot pushes before recv when n_r_iters > 1 (1 PCIe RTT instead of 2!).
                    pipe_p1_push = (n_r_iters > Int32(1)) and need_loc_p1
                    if const_expr((not wob_direct_push) and self.world_size > 1):
                        if pipe_p1_push:
                            r_it_p = Int32(0)
                            while r_it_p < n_r_iters:
                                r_p = (
                                    r_it_p * r_stride
                                    + sub_r_p1 * Int32(self.num_warps)
                                    + warp
                                )
                                if r_p < rows:
                                    pidx_p = Int64(r_p) * row_packs + Int64(
                                        tile_t_p1 * Int32(TILE_PACKS) + lane
                                    )
                                    ps0, ps1, ps2, ps3 = ld_global_v4_u32(
                                        wo_loc_base + pidx_p * Int64(16)
                                    )
                                    if const_expr(self.transport == "oneshot"):
                                        tile_ar_push_pack_oneshot(
                                            slot_table_attn,
                                            region_b_p1,
                                            shard_p1,
                                            bank_off_attn,
                                            pidx_p,
                                            ps0,
                                            ps1,
                                            ps2,
                                            ps3,
                                            rank,
                                            self.world_size,
                                        )
                                    else:
                                        tile_ar_push_pack_rs(
                                            slot_table_attn,
                                            region_b_p1,
                                            shard_p1,
                                            bank_off_attn,
                                            pidx_p,
                                            tile_t_p1,
                                            ps0,
                                            ps1,
                                            ps2,
                                            ps3,
                                            rank,
                                            self.world_size,
                                        )
                                r_it_p += Int32(1)
                    r_it = Int32(0)
                    while r_it < n_r_iters:
                        r = r_it * r_stride + sub_r_p1 * Int32(self.num_warps) + warp
                        x0, x1, x2, x3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if r < rows:
                            s0, s1, s2, s3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            if need_loc_p1:
                                pidx = Int64(r) * row_packs + Int64(
                                    tile_t_p1 * Int32(TILE_PACKS) + lane
                                )
                                if const_expr(
                                    (not wob_direct_push) and self.world_size > 1
                                ):
                                    if not pipe_p1_push:
                                        s0, s1, s2, s3 = ld_global_v4_u32(
                                            wo_loc_base + pidx * Int64(16)
                                        )
                                        if const_expr(self.transport == "oneshot"):
                                            tile_ar_push_pack_oneshot(
                                                slot_table_attn,
                                                region_b_p1,
                                                shard_p1,
                                                bank_off_attn,
                                                pidx,
                                                s0,
                                                s1,
                                                s2,
                                                s3,
                                                rank,
                                                self.world_size,
                                            )
                                        else:
                                            tile_ar_push_pack_rs(
                                                slot_table_attn,
                                                region_b_p1,
                                                shard_p1,
                                                bank_off_attn,
                                                pidx,
                                                tile_t_p1,
                                                s0,
                                                s1,
                                                s2,
                                                s3,
                                                rank,
                                                self.world_size,
                                            )
                                    elif (const_expr(self.transport == "oneshot")) or (
                                        (tile_t_p1 % Int32(self.world_size)) == rank
                                    ):
                                        s0, s1, s2, s3 = ld_global_v4_u32(
                                            wo_loc_base + pidx * Int64(16)
                                        )
                                else:
                                    s0, s1, s2, s3 = ld_global_v4_u32(
                                        wo_loc_base + pidx * Int64(16)
                                    )
                            x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                                slot_table_attn,
                                region_b_p1,
                                shard_p1,
                                bank_off_attn,
                                ag_off_p1,
                                r,
                                tile_t_p1,
                                lane,
                                s0,
                                s1,
                                s2,
                                s3,
                                num_tiles=self.num_tiles,
                                rank=rank,
                                world_size=self.world_size,
                                transport=self.transport,
                                wire_mode=self.wire_mode,
                            )
                        if smem_flag[13] != Int32(0):
                            if r_it == Int32(0):
                                if tid == Int32(0):
                                    _spin_wait_eq_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fn0_arrive_off + 12),
                                        (smem_flag[8] + Int32(1)),
                                    )
                                cute.arch.sync_threads()
                        if r < rows:
                            if keep_p1_y_smem:
                                p1_y0, p1_y1, p1_y2, p1_y3 = (
                                    mhc_post_update_contract_tile_warp(
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_RESID_IN, BFloat16
                                        ),
                                        _sptr(work_ptr, BFloat16, layout.resid_mid_off),
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_pre_norm_off
                                        ),
                                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_STREAM_MEAN, BFloat16
                                        ),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_HEAD_HIDDEN, BFloat16
                                        ),
                                        attn_post_t,
                                        attn_comb_t,
                                        attn_pre_t,
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr,
                                                BVT_ARG_TOKEN_SCALE,
                                                Float32,
                                                4,
                                            ),
                                            20,
                                        ),
                                        r,
                                        tile_t_p1,
                                        lane,
                                        x0,
                                        x1,
                                        x2,
                                        x3,
                                        hidden_size=self.hidden_size,
                                        num_tiles=self.num_tiles,
                                        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                                        write_stream_mean=False,
                                        has_token_scale=self.has_token_scale,
                                        store_y_pre=False,
                                    )
                                )
                                st_shared_v4_u32(
                                    smem_base
                                    + r_it * smem_row_bytes
                                    + (tid << Int32(4)),
                                    p1_y0,
                                    p1_y1,
                                    p1_y2,
                                    p1_y3,
                                )
                            else:
                                mhc_post_update_contract_tile_warp(
                                    load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16),
                                    _sptr(work_ptr, BFloat16, layout.resid_mid_off),
                                    _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(work_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(
                                        args_ptr, BVT_ARG_STREAM_MEAN, BFloat16
                                    ),
                                    load_arg_ptr(
                                        args_ptr, BVT_ARG_HEAD_HIDDEN, BFloat16
                                    ),
                                    attn_post_t,
                                    attn_comb_t,
                                    attn_pre_t,
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_TOKEN_SCALE, Float32, 4
                                        ),
                                        20,
                                    ),
                                    r,
                                    tile_t_p1,
                                    lane,
                                    x0,
                                    x1,
                                    x2,
                                    x3,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                                    write_stream_mean=False,
                                    has_token_scale=self.has_token_scale,
                                    store_y_pre=True,
                                )
                        r_it += Int32(1)
                    if const_expr(self.is_small_m):
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            sq_cnt_addr = Int64(scratch_ptr.toint()) + Int64(
                                layout.wo_tile_ready_off + 2 * self.num_tiles * 128
                            )
                            sq_sense_addr = sq_cnt_addr + Int64(128)
                            prev_sq = _atomic_add_acq_rel_gpu_i32(sq_cnt_addr, Int32(1))
                            if prev_sq == recv_total_p1_r - Int32(1):
                                _st_relaxed_gpu_i32(sq_cnt_addr, Int32(0))
                                st_global_release_i32(
                                    sq_sense_addr, (smem_flag[8] + Int32(1))
                                )
                            else:
                                _spin_wait_eq_i32(
                                    sq_sense_addr, (smem_flag[8] + Int32(1))
                                )
                        cute.arch.sync_threads()
                        if keep_p1_y_smem:
                            r_it_n = Int32(0)
                            while r_it_n < n_r_iters:
                                r_reg = (
                                    r_it_n * r_stride
                                    + sub_r_p1 * Int32(self.num_warps)
                                    + warp
                                )
                                if r_reg < rows:
                                    p1_ry0, p1_ry1, p1_ry2, p1_ry3 = ld_shared_v4_u32(
                                        smem_base
                                        + r_it_n * Int32(2048)
                                        + (tid << Int32(4))
                                    )
                                    rmsnorm_bvt_mxfp8_tile_warp(
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_pre_norm_off
                                        ),
                                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_FFN_NORM_W, norm_dt
                                        ),
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_ffn_norm_off
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Uint32, layout.y_ffn_fp8_off
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            _sptr(work_ptr, Uint8, layout.y_ffn_sf_off),
                                            32,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Uint32, layout.bvt_a_fp8_off
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            _sptr(work_ptr, Uint8, layout.bvt_a_sf_off),
                                            32,
                                        ),
                                        r_reg,
                                        tile_t_p1,
                                        lane,
                                        hidden_size=self.hidden_size,
                                        num_tiles=self.num_tiles,
                                        norm_eps=self.norm_eps,
                                        norm_is_bf16=self.norm_is_bf16,
                                        emit_unrotated_mxfp8=self.has_shared_expert,
                                        apply_h128_in=self.apply_h128_in,
                                        use_reg_y=True,
                                        reg_y0=p1_ry0,
                                        reg_y1=p1_ry1,
                                        reg_y2=p1_ry2,
                                        reg_y3=p1_ry3,
                                    )
                                r_it_n += Int32(1)
                        else:
                            r_n = sub_r_p1 * Int32(self.num_warps) + warp
                            while r_n < rows:
                                rmsnorm_bvt_mxfp8_tile_warp(
                                    _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(work_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(args_ptr, BVT_ARG_FFN_NORM_W, norm_dt),
                                    _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off),
                                        32,
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.bvt_a_fp8_off),
                                        32,
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint8, layout.bvt_a_sf_off), 32
                                    ),
                                    r_n,
                                    tile_t_p1,
                                    lane,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    norm_eps=self.norm_eps,
                                    norm_is_bf16=self.norm_is_bf16,
                                    emit_unrotated_mxfp8=self.has_shared_expert,
                                    apply_h128_in=self.apply_h128_in,
                                )
                                r_n += r_stride
                        if sub_r_p1 == Int32(0) and tid == Int32(0):
                            _st_relaxed_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.mlp_tile_pushed_off)
                                + Int64(tile_t_p1) * Int64(128),
                                Int32(0),
                            )
                            if const_expr(self.num_tiles <= 96):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 13 * 128)
                                    + Int64(tile_t_p1) * Int64(4),
                                    Int32(0),
                                )
                if const_expr(self.is_small_m):
                    _producer_barrier(
                        _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                        _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                        2,
                        (smem_flag[8] + Int32(1)),
                        do_recv_p1,
                        Int32(self.num_tiles) * smem_flag[14],
                        tid,
                        do_fence=False,
                        slot_stride_bytes=128,
                        reset_addr0=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                        reset_addr1=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                        reset_addr2=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                    )
                else:
                    # MidM: fuse Pre-FFN Norm directly into do_recv_p1 CTAs (ZERO y_pre_norm HBM for M<=64!)
                    if do_recv_p1:
                        k_recv_p1_m = smem_flag[14]
                        recv_total_p1_m = Int32(self.num_tiles) * k_recv_p1_m
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            sq_cnt_addr = Int64(scratch_ptr.toint()) + Int64(
                                layout.wo_tile_ready_off + 2 * self.num_tiles * 128
                            )
                            sq_sense_addr = sq_cnt_addr + Int64(128)
                            prev_sq = _atomic_add_acq_rel_gpu_i32(sq_cnt_addr, Int32(1))
                            if prev_sq == recv_total_p1_m - Int32(1):
                                _st_relaxed_gpu_i32(sq_cnt_addr, Int32(0))
                                st_global_release_i32(
                                    sq_sense_addr, (smem_flag[8] + Int32(1))
                                )
                            else:
                                _spin_wait_eq_i32(
                                    sq_sense_addr, (smem_flag[8] + Int32(1))
                                )
                        cute.arch.sync_threads()
                        r_stride_m = k_recv_p1_m * Int32(self.num_warps)
                        n_r_iters_m = (rows + r_stride_m - Int32(1)) // r_stride_m
                        if n_r_iters_m <= Int32(2):
                            r_it_m = Int32(0)
                            while r_it_m < n_r_iters_m:
                                r_reg_m = (
                                    r_it_m * r_stride_m
                                    + sub_r_p1 * Int32(self.num_warps)
                                    + warp
                                )
                                if r_reg_m < rows:
                                    p1_ry0, p1_ry1, p1_ry2, p1_ry3 = ld_shared_v4_u32(
                                        smem_base
                                        + r_it_m * Int32(4096)
                                        + (tid << Int32(4))
                                    )
                                    rmsnorm_bvt_mxfp8_tile_warp(
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_pre_norm_off
                                        ),
                                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_FFN_NORM_W, norm_dt
                                        ),
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_ffn_norm_off
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Uint32, layout.y_ffn_fp8_off
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            _sptr(work_ptr, Uint8, layout.y_ffn_sf_off),
                                            32,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Uint32, layout.bvt_a_fp8_off
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            _sptr(work_ptr, Uint8, layout.bvt_a_sf_off),
                                            32,
                                        ),
                                        r_reg_m,
                                        tile_t_p1,
                                        lane,
                                        hidden_size=self.hidden_size,
                                        num_tiles=self.num_tiles,
                                        norm_eps=self.norm_eps,
                                        norm_is_bf16=self.norm_is_bf16,
                                        emit_unrotated_mxfp8=self.has_shared_expert,
                                        apply_h128_in=self.apply_h128_in,
                                        use_reg_y=True,
                                        reg_y0=p1_ry0,
                                        reg_y1=p1_ry1,
                                        reg_y2=p1_ry2,
                                        reg_y3=p1_ry3,
                                    )
                                r_it_m += Int32(1)
                        else:
                            r_n = sub_r_p1 * Int32(self.num_warps) + warp
                            while r_n < rows:
                                rmsnorm_bvt_mxfp8_tile_warp(
                                    _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(work_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(args_ptr, BVT_ARG_FFN_NORM_W, norm_dt),
                                    _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off),
                                        32,
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.bvt_a_fp8_off),
                                        32,
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint8, layout.bvt_a_sf_off), 32
                                    ),
                                    r_n,
                                    tile_t_p1,
                                    lane,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    norm_eps=self.norm_eps,
                                    norm_is_bf16=self.norm_is_bf16,
                                    emit_unrotated_mxfp8=self.has_shared_expert,
                                    apply_h128_in=self.apply_h128_in,
                                )
                                r_n += r_stride_m
                        if sub_r_p1 == Int32(0) and tid == Int32(0):
                            _st_relaxed_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.mlp_tile_pushed_off)
                                + Int64(tile_t_p1) * Int64(128),
                                Int32(0),
                            )
                            if const_expr(self.num_tiles <= 96):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 13 * 128)
                                    + Int64(tile_t_p1) * Int64(4),
                                    Int32(0),
                                )
                    _producer_barrier(
                        _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                        _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                        2,
                        (smem_flag[8] + Int32(1)),
                        do_recv_p1,
                        Int32(self.num_tiles) * smem_flag[14],
                        tid,
                        do_fence=False,
                        slot_stride_bytes=128,
                        reset_addr0=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                        reset_addr1=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                        reset_addr2=Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                    )
            else:
                # Non-overlapping Green-Context fallback (still 100% deadlock-free).
                nb = cta
                while nb < Int32(wo_b_blocks):
                    if const_expr(self.is_small_m and self.use_smallm_smem_wo_b):
                        wo_b_smallm_mxfp8_cta(
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_B_W, Uint8),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_B_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_local_off),
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            smem_base,
                            nb,
                            tid,
                            rows,
                            active_wo_groups,
                            hidden_size=self.hidden_size,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            push_pcie=True,
                            max_tokens=self.max_tokens,
                            use_mxfp8_mma=self.use_mxfp8_wo_b,
                        )
                    elif const_expr(self.is_small_m and self.use_mxfp8_wo_b):
                        wo_b_smallm_reg_mxfp8_cta(
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_B_W, Uint8),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_B_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_local_off),
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            smem_partials,
                            nb,
                            tid,
                            rows,
                            active_wo_groups,
                            hidden_size=self.hidden_size,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            push_pcie=True,
                            max_tokens=self.max_tokens,
                        )
                    elif const_expr(self.is_small_m):
                        wo_b_tile_cta(
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_B_W, Uint8),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_B_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_local_off),
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            smem_partials,
                            nb,
                            tid,
                            rows,
                            active_wo_groups,
                            hidden_size=self.hidden_size,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            num_warps=self.num_warps,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            mt_group=2,
                            push_pcie=True,
                        )
                    elif const_expr(self.use_midm_smem_x_wo_b):
                        wo_b_midm_smem_x_cta(
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_B_W, Uint8),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_B_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_local_off),
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            smem_base,
                            nb,
                            tid,
                            rows,
                            active_wo_groups,
                            hidden_size=self.hidden_size,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            push_pcie=True,
                            max_tokens=self.max_tokens,
                        )
                    else:
                        wo_b_midm_smem_cta(
                            _sptr(work_ptr, BFloat16, layout.wo_tmp_off),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_B_W, Uint8),
                            load_arg_ptr(args_ptr, BVT_ARG_WO_B_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.wo_local_off),
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            smem_base,
                            nb,
                            tid,
                            rows,
                            active_wo_groups,
                            hidden_size=self.hidden_size,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            push_pcie=True,
                            max_tokens=self.max_tokens,
                            use_mxfp8_mma=self.use_mxfp8_wo_b,
                        )
                    nb += grid_ctas
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    6,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                ag_off_p1 = load_arg_i64(args_ptr, BVT_ARG_AG_OFF_PACKS)
                attn_pre_t = _flat(
                    _sptr(work_ptr, Float32, layout.attn_pre_off)
                    if const_expr(self.has_attn_fn)
                    else load_arg_ptr(args_ptr, BVT_ARG_ATTN_PRE_IN, Float32, 4),
                    24,
                )
                attn_post_t = _flat(
                    _sptr(work_ptr, Float32, layout.attn_post_off)
                    if const_expr(self.has_attn_fn)
                    else load_arg_ptr(args_ptr, BVT_ARG_ATTN_POST_IN, Float32, 4),
                    24,
                )
                attn_comb_t = _flat(
                    _sptr(work_ptr, Float32, layout.attn_comb_off)
                    if const_expr(self.has_attn_fn)
                    else load_arg_ptr(args_ptr, BVT_ARG_ATTN_COMB_IN, Float32, 4),
                    24,
                )
                row_packs = Int64(self.hidden_size // 8)
                wo_loc_base = Int64(work_ptr.toint()) + Int64(layout.wo_local_off)
                tile_t = cta
                while tile_t < Int32(self.num_tiles):
                    need_loc_fb = (
                        True
                        if const_expr(
                            (self.world_size == 1) or (self.transport == "oneshot")
                        )
                        else ((tile_t % Int32(self.world_size)) == rank)
                    )
                    r = warp
                    while r < rows:
                        s0, s1, s2, s3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if need_loc_fb:
                            pidx = Int64(r) * row_packs + Int64(
                                tile_t * Int32(TILE_PACKS) + lane
                            )
                            s0, s1, s2, s3 = ld_global_v4_u32(
                                wo_loc_base + pidx * Int64(16)
                            )
                        x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                            slot_table_attn,
                            region_b_p1,
                            shard_p1,
                            bank_off_attn,
                            ag_off_p1,
                            r,
                            tile_t,
                            lane,
                            s0,
                            s1,
                            s2,
                            s3,
                            num_tiles=self.num_tiles,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            wire_mode=self.wire_mode,
                        )
                        mhc_post_update_contract_tile_warp(
                            load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16),
                            _sptr(work_ptr, BFloat16, layout.resid_mid_off),
                            _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(work_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, BVT_ARG_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, BVT_ARG_HEAD_HIDDEN, BFloat16),
                            attn_post_t,
                            attn_comb_t,
                            attn_pre_t,
                            _flat(
                                load_arg_ptr(args_ptr, BVT_ARG_TOKEN_SCALE, Float32, 4),
                                20,
                            ),
                            r,
                            tile_t,
                            lane,
                            x0,
                            x1,
                            x2,
                            x3,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                            write_stream_mean=False,
                            has_token_scale=self.has_token_scale,
                        )
                        r += Int32(self.num_warps)
                    tile_t += grid_ctas
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    1,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                total_norm_tasks = rows * Int32(self.num_tiles)
                nt_idx = cta * Int32(self.num_warps) + warp
                nt_step = grid_ctas * Int32(self.num_warps)
                while nt_idx < total_norm_tasks:
                    rmsnorm_bvt_mxfp8_tile_warp(
                        _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                        load_arg_ptr(args_ptr, BVT_ARG_FFN_NORM_W, norm_dt),
                        _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                        _flat(_sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32),
                        _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                        _flat(_sptr(work_ptr, Uint32, layout.bvt_a_fp8_off), 32),
                        _flat(_sptr(work_ptr, Uint8, layout.bvt_a_sf_off), 32),
                        nt_idx // Int32(self.num_tiles),
                        nt_idx % Int32(self.num_tiles),
                        lane,
                        hidden_size=self.hidden_size,
                        num_tiles=self.num_tiles,
                        norm_eps=self.norm_eps,
                        norm_is_bf16=self.norm_is_bf16,
                        emit_unrotated_mxfp8=self.has_shared_expert,
                        apply_h128_in=self.apply_h128_in,
                    )
                    nt_idx += nt_step
                if cta == Int32(0):
                    if tid == Int32(0):
                        _st_relaxed_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                            Int32(0),
                        )
                        _st_relaxed_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                            Int32(0),
                        )
                        _st_relaxed_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                            Int32(0),
                        )
                    t_rst0 = tid
                    while t_rst0 < Int32(self.num_tiles):
                        _st_relaxed_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.mlp_tile_pushed_off)
                            + Int64(t_rst0) * Int64(128),
                            Int32(0),
                        )
                        if const_expr(self.num_tiles <= 96):
                            _st_relaxed_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 13 * 128)
                                + Int64(t_rst0) * Int64(4),
                                Int32(0),
                            )
                        t_rst0 += Int32(self.num_warps * 32)
                fence_acq_rel_gpu()
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    2,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    do_fence=False,
                    slot_stride_bytes=128,
                )
        else:
            # FFN-only mode: quantize attn_out_ptr [M, H] BF16 -> y_ffn_fp8 + y_ffn_sf in L2.
            grid_ctas = smem_flag[15]
            total_q_tiles = rows * Int32(self.num_tiles)
            qt = cta * Int32(self.num_warps) + warp
            qt_step = grid_ctas * Int32(self.num_warps)
            src_base = Int64(load_arg_ptr(args_ptr, BVT_ARG_ATTN_OUT, BFloat16).toint())
            y_norm_base = Int64(work_ptr.toint()) + Int64(layout.y_ffn_norm_off)
            y_fp8_u32_f = _flat(_sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32)
            y_sf_u8_f = _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32)
            while qt < total_q_tiles:
                r_q = qt // Int32(self.num_tiles)
                t_q = qt % Int32(self.num_tiles)
                pack = t_q * Int32(TILE_PACKS) + lane
                boff = Int64(r_q) * Int64(self.hidden_size * 2) + Int64(pack) * Int64(
                    16
                )
                w0, w1, w2, w3 = ld_global_v4_u32(src_base + boff)
                st_global_v4_u32(y_norm_base + boff, w0, w1, w2, w3)
                vals_f = cute.make_rmem_tensor((8,), Float32)
                ws = (w0, w1, w2, w3)
                max_abs = Float32(0.0)
                for wd in cutlass.range_constexpr(4):
                    lo, hi = unpack_bf16x2(ws[wd])
                    vals_f[wd * 2] = lo
                    vals_f[wd * 2 + 1] = hi
                    max_abs = fmax_f32(max_abs, fabs_f32(lo))
                    max_abs = fmax_f32(max_abs, fabs_f32(hi))
                max_abs = fmax_f32(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1)
                )
                max_abs = fmax_f32(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2)
                )
                is_zero_blk = max_abs == Float32(0.0)
                eff_max = fmax_f32(max_abs, Float32(1e-4))
                _, sc_byte = pow2_ceil_ue8m0(eff_max * Float32(1.0 / FLOAT8_E4M3_MAX))
                if is_zero_blk:
                    sc_byte = Uint32(127)
                inv_sc = ue8m0_to_output_scale(sc_byte)
                word_base = Int64(r_q) * Int64(self.hidden_size // 4) + Int64(
                    pack * Int32(2)
                )
                y_fp8_u32_f[word_base] = cvt_f32x4_to_e4m3x4(
                    vals_f[0] * inv_sc,
                    vals_f[1] * inv_sc,
                    vals_f[2] * inv_sc,
                    vals_f[3] * inv_sc,
                )
                y_fp8_u32_f[word_base + Int64(1)] = cvt_f32x4_to_e4m3x4(
                    vals_f[4] * inv_sc,
                    vals_f[5] * inv_sc,
                    vals_f[6] * inv_sc,
                    vals_f[7] * inv_sc,
                )
                if (lane & Int32(3)) == Int32(0):
                    y_sf_u8_f[
                        Int64(r_q) * Int64(self.hidden_size // 32)
                        + Int64(pack >> Int32(2))
                    ] = sc_byte.to(Uint8)
                bvt_h128_k32perm_mxfp8_warp8(
                    vals_f,
                    _flat(_sptr(work_ptr, Uint32, layout.bvt_a_fp8_off), 32),
                    _flat(_sptr(work_ptr, Uint8, layout.bvt_a_sf_off), 32),
                    r_q,
                    pack,
                    lane,
                    hidden_size=self.hidden_size,
                    apply_h128_in=self.apply_h128_in,
                )
                qt += qt_step
            if cta == Int32(0):
                if tid == Int32(0):
                    _st_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                        Int32(0),
                    )
                    _st_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                        Int32(0),
                    )
                    _st_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                        Int32(0),
                    )
                t_rst1 = tid
                while t_rst1 < Int32(self.num_tiles):
                    _st_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.mlp_tile_pushed_off)
                        + Int64(t_rst1) * Int64(128),
                        Int32(0),
                    )
                    if const_expr(self.num_tiles <= 96):
                        _st_relaxed_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 13 * 128)
                            + Int64(t_rst1) * Int64(4),
                            Int32(0),
                        )
                    t_rst1 += Int32(self.num_warps * 32)
            _persistent_grid_barrier(
                _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                2,
                (smem_flag[8] + Int32(1)),
                tid,
                grid_ctas,
                slot_stride_bytes=128,
            )

        # =====================================================================
        # PHASE 2 (Hybrid Optimal Schedule — Proven on GB202 SM120 Silicon!):
        #   - M <= 4 (SmallM): Router (256-CTA sk=2 Draft M=1; 384-CTA DS4.1 M=1..4 w/ inline
        #     multi-row pre_key!) || ShFC1 (top of grid, sh_sk=3/4) || ffn.fn (NEVER blocks FC1!)
        #   - M >= 8 (SmallM M=8,16 & MidM M=32,64): 100% Uncontended Router (480 SmallM /
        #     240 MidM) + parallel 4/8-warp Top-K + LPT! (ShFC1 [sh_sk=1, 0 split-K!] & ffn.fn
        #     run at front of P3 where they finish in first 10-20% of Routed FC1!)
        # =====================================================================
        grid_ctas = smem_flag[15]
        r_n_blocks_16 = (self.experts + 15) // 16
        r_n_blocks = r_n_blocks_16
        r_done_slot = r_n_blocks_16 + 1
        r_done_stride = 128 if self.use_midm_smem_x_router else 4
        router_ctas = r_n_blocks * self.router_split_k
        sh_n_blocks = (
            (self.shared_inter // self.sh_n_step) if self.has_shared_expert else 0
        )
        fn1_ctas_eff = self.fn_ctas if self.run_ffn_fn else 0
        runs_lpt_p2 = (
            cutlass.Boolean(False)
            if const_expr(self.use_register_dispatch)
            else ((rows > Int32(8)) or (rows * Int32(self.top_k) > Int32(64)))
        )
        use_reg_rt_p2 = (
            cutlass.Boolean(True)
            if const_expr(self.use_register_dispatch)
            else ((rows <= Int32(8)) and ((rows * Int32(self.top_k)) <= Int32(64)))
        )
        reg_eid_smem_p2 = smem_base + Int32(self.ctrl_offset + 320)
        reg_mask_smem_p2 = smem_base + Int32(self.ctrl_offset + 576)
        reg_mask_hi_smem_p2 = smem_base + Int32(self.ctrl_offset + 832)
        can_4warp_tk = (
            self.is_small_m
            and (self.num_warps == 4)
            and (self.score_func in ("sigmoid", "sqrtsoftplus"))
            and (self.experts % 128 == 0)
            and (4 * self.top_k <= 32)
        )
        can_6warp_multi_tk = (
            (not self.is_small_m)
            and (self.num_warps >= 6)
            and (self.score_func in ("sigmoid", "sqrtsoftplus"))
            and (self.experts % 192 == 0)
            and (6 * self.top_k <= 64)
        )
        can_4warp_multi_tk = (
            (self.num_warps >= 4)
            and (self.score_func in ("sigmoid", "sqrtsoftplus"))
            and (self.experts % 128 == 0)
            and (4 * self.top_k <= 32)
        )
        use_multiwarp_tk = can_6warp_multi_tk or can_4warp_multi_tk
        tk_warps_per_row = 6 if can_6warp_multi_tk else 4
        can_fast_router = (
            self.is_small_m
            and (self.num_warps == 4)
            and (self.hidden_size % 1024 == 0)
            and (self.experts >= 32)
        )
        can_fast_router_epc2 = (
            can_fast_router and (self.experts >= 256) and (self.experts % 2 == 0)
        )
        can_fast_router_sk2 = (
            can_fast_router
            and (self.experts < 256)
            and ((self.hidden_size // 16) % 2 == 0)
        )
        min_sh_ctas = (
            Int32(sh_n_blocks) if const_expr(self.has_shared_expert) else Int32(0)
        )
        use_fast_router_epc2 = (
            (rows == Int32(1))
            and (
                grid_ctas
                >= Int32(self.experts // 2) + min_sh_ctas + Int32(fn1_ctas_eff)
            )
            if const_expr(can_fast_router_epc2)
            else cutlass.Boolean(False)
        )
        use_fast_router_sk2 = (
            (not use_fast_router_epc2)
            and (rows == Int32(1))
            and (grid_ctas >= Int32(self.experts * 2))
            if const_expr(can_fast_router_sk2)
            else cutlass.Boolean(False)
        )
        use_fast_router_sk1 = (
            (not use_fast_router_epc2)
            and (not use_fast_router_sk2)
            and (rows == Int32(1))
            and (grid_ctas >= Int32(self.experts))
            if const_expr(can_fast_router)
            else cutlass.Boolean(False)
        )
        use_fast_router = (
            use_fast_router_epc2 or use_fast_router_sk2 or use_fast_router_sk1
        )
        eff_r_ctas = (
            Int32(self.experts // 2)
            if use_fast_router_epc2
            else (
                Int32(self.experts * 2)
                if use_fast_router_sk2
                else (
                    Int32(self.experts) if use_fast_router_sk1 else Int32(router_ctas)
                )
            )
        )
        # Hybrid P2:
        # - M == 1 (SmallM): ShFC1 inline (full sk=4, ZERO ShDown stall in P4!) + fn1 after r_done.
        # - M >= 2 (SmallM, has_shared_expert): TC Router + immediate ShFC1 + fn1 (full 564 CTAs for P3!).
        # - M >= 2 (SmallM, Draft / no shared expert): uncontended Router -> fn1 wakes after r_done!
        p2_runs_sh_inline = (
            (rows == Int32(1)) and (grid_ctas >= eff_r_ctas + min_sh_ctas)
            if const_expr(self.is_small_m and self.has_shared_expert)
            else cutlass.Boolean(False)
        )
        fn1_ctas_p2 = Int32(fn1_ctas_eff)
        use_par_pk_p2 = (
            can_4warp_tk and (self.router_split_k > 1) and (self.experts % 16 == 0)
        )
        # Inline Zero-Wakeup Half-Warp Compressed Top-K (1-5 u64 regs/lane, 0 spills, 0 bar.sync, 0 ext wakeup!).
        tk_cta_cap = (
            cutlass.max(
                Int32(router_ctas),
                cutlass.min(rows, grid_ctas - fn1_ctas_p2 - min_sh_ctas),
            )
            if (
                const_expr(use_multiwarp_tk)
                and (grid_ctas >= fn1_ctas_p2 + min_sh_ctas + Int32(1))
            )
            else Int32(router_ctas)
        )
        n_tk_ctas = (
            cutlass.min(rows, tk_cta_cap)
            if const_expr(use_multiwarp_tk)
            else cutlass.min(
                (rows + Int32(self.num_warps - 1)) // Int32(self.num_warps),
                Int32(router_ctas),
            )
        )
        r_tk_lim = cutlass.max(eff_r_ctas, n_tk_ctas)
        min_p2_keep = (
            r_tk_lim
            if (use_fast_router or const_expr(not self.is_small_m))
            else n_tk_ctas
        )
        avail_after_r = grid_ctas - min_p2_keep - fn1_ctas_p2
        p2_fn1_only_after_r = (
            (not use_fast_router_epc2)
            and p2_runs_sh_inline
            and const_expr(self.run_ffn_fn)
            and (
                grid_ctas >= eff_r_ctas + fn1_ctas_p2
                or (
                    grid_ctas >= fn1_ctas_p2 + n_tk_ctas
                    and (not use_fast_router or (grid_ctas - fn1_ctas_p2 >= eff_r_ctas))
                )
            )
        )
        p2_after_r = (
            (not p2_runs_sh_inline)
            and (grid_ctas >= r_tk_lim)
            and (avail_after_r >= min_sh_ctas)
            and const_expr(self.has_shared_expert or self.run_ffn_fn)
        )
        p2_did_sh_flag = p2_runs_sh_inline or p2_after_r
        p2_did_fn1_flag = (
            p2_fn1_only_after_r
            or p2_after_r
            or (
                use_fast_router_epc2
                and p2_runs_sh_inline
                and const_expr(self.run_ffn_fn)
            )
        )
        eff_sh_sk_p2 = Int32(1)
        if const_expr(self.has_shared_expert):
            if p2_runs_sh_inline:
                rem_sh_p2 = (
                    grid_ctas
                    - eff_r_ctas
                    - (fn1_ctas_p2 if use_fast_router_epc2 else Int32(0))
                )
                if rem_sh_p2 >= Int32(sh_n_blocks):
                    eff_sh_sk_p2 = cutlass.min(
                        Int32(self.sh_fc1_split_k), rem_sh_p2 // Int32(sh_n_blocks)
                    )
            elif p2_after_r:
                if avail_after_r >= Int32(sh_n_blocks):
                    sh_cap_ar = (
                        Int32(2)
                        if const_expr(not self.is_small_m)
                        else Int32(self.sh_fc1_split_k)
                    )
                    eff_sh_sk_p2 = cutlass.min(
                        sh_cap_ar,
                        cutlass.min(
                            Int32(self.sh_fc1_split_k),
                            avail_after_r // Int32(sh_n_blocks),
                        ),
                    )
        eff_sh_ctas_p2 = (
            (Int32(sh_n_blocks) * eff_sh_sk_p2)
            if (
                (p2_runs_sh_inline or p2_after_r) and const_expr(self.has_shared_expert)
            )
            else Int32(0)
        )
        p2_immediate_sh_fn_ctrl = (
            p2_after_r
            and (r_tk_lim + fn1_ctas_p2 + eff_sh_ctas_p2 <= grid_ctas)
            and (
                cutlass.Boolean(False)
                if const_expr((not self.is_small_m) or (not self.has_shared_expert))
                else (rows >= Int32(2))
            )
        )
        p3_fast_ctas_p2 = (
            (grid_ctas - fn1_ctas_p2)
            if p2_fn1_only_after_r
            else (
                grid_ctas
                if p2_immediate_sh_fn_ctrl
                else (
                    (grid_ctas - eff_sh_ctas_p2 - fn1_ctas_p2)
                    if p2_after_r
                    else grid_ctas
                )
            )
        )
        if tid == Int32(0):
            smem_flag[12] = p3_fast_ctas_p2
            smem_flag[13] = (Int32(1) if p2_did_sh_flag else Int32(0)) | (
                Int32(2) if p2_did_fn1_flag else Int32(0)
            )
        cute.arch.sync_threads()

        if use_fast_router or (grid_ctas >= r_tk_lim):
            sh1_cta_lo = eff_r_ctas
            fn1_cta_lo = eff_r_ctas + eff_sh_ctas_p2
            r_done_addr_p2 = Int64(scratch_ptr.toint()) + Int64(
                layout.router_counter_off + r_done_slot * r_done_stride
            )
            if cta < r_tk_lim:
                corr_bias_p = load_arg_ptr(args_ptr, BVT_ARG_CORR_BIAS, bias_dt)
                img_bias_p = load_arg_ptr(args_ptr, BVT_ARG_IMG_BIAS, bias_dt)
                img_mask_t = _flat(
                    load_arg_ptr(args_ptr, BVT_ARG_IMG_MASK, Uint8, 1), 20
                )
                num_valid_t = _flat(
                    load_arg_ptr(args_ptr, BVT_ARG_NUM_VALID, Int32, 4), 8
                )
                if const_expr(can_fast_router_epc2):
                    if use_fast_router_epc2 and cta < eff_r_ctas:
                        router_fast_gemv_topk_cta(
                            _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                            load_arg_ptr(args_ptr, BVT_ARG_ROUTER_W, BFloat16),
                            _sptr(work_ptr, Float32, layout.router_partials_off),
                            _sptr(scratch_ptr, Int32, layout.router_counter_off),
                            _sptr(work_ptr, Float32, layout.router_logits_off),
                            _flat(_sptr(work_ptr, Float32, layout.topk_logits_off), 24),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            corr_bias_p,
                            _flat(corr_bias_p, 20),
                            img_bias_p,
                            _flat(img_bias_p, 20),
                            img_mask_t,
                            num_valid_t,
                            smem_base,
                            smem_flag,
                            cta,
                            tid,
                            rows,
                            routed_scaling_factor,
                            hidden_size=self.hidden_size,
                            experts=self.experts,
                            top_k=self.top_k,
                            k_splits=1,
                            experts_per_cta=2,
                            score_func=self.score_func,
                            renormalize=self.renormalize,
                            has_correction_bias=self.has_correction_bias,
                            has_image_bias=self.has_image_bias,
                            has_valid_tokens=self.has_valid_tokens,
                            bias_is_bf16=self.bias_is_bf16,
                            max_fast_rows=8,
                            signal_r_done=True,
                            r_done_sense=(smem_flag[8] + Int32(1)),
                            defer_multi_row_topk=False,
                            do_topk_fence=False,
                        )
                        if smem_flag[0] == Int32(2):
                            if use_reg_rt_p2:
                                self._publish_reg_route_table_cta(
                                    _flat(
                                        _sptr(work_ptr, Int32, layout.topk_ids_off), 24
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.route_meta_off),
                                        24,
                                    ),
                                    smem_base,
                                    reg_eid_smem_p2,
                                    reg_mask_smem_p2,
                                    reg_mask_hi_smem_p2,
                                    smem_flag,
                                    rows * Int32(self.top_k),
                                    tid,
                                )
                            elif const_expr(not self.use_register_dispatch):
                                if runs_lpt_p2:
                                    route_lpt_sort_smem_cta(
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Int32, layout.route_meta_off
                                            ),
                                            24,
                                        ),
                                        smem_base,
                                        tid,
                                        rows * Int32(self.top_k),
                                        rows,
                                        num_experts=self.experts,
                                        max_pairs=self.max_pairs,
                                        max_group_rows=self.max_group_rows,
                                        threads=self.threads,
                                    )
                                    cute.arch.sync_threads()
                            if tid == Int32(0):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                                    Int32(0),
                                )
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                if const_expr(can_fast_router_sk2):
                    if use_fast_router_sk2 and cta < eff_r_ctas:
                        router_fast_gemv_topk_cta(
                            _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                            load_arg_ptr(args_ptr, BVT_ARG_ROUTER_W, BFloat16),
                            _sptr(work_ptr, Float32, layout.router_partials_off),
                            _sptr(scratch_ptr, Int32, layout.router_counter_off),
                            _sptr(work_ptr, Float32, layout.router_logits_off),
                            _flat(_sptr(work_ptr, Float32, layout.topk_logits_off), 24),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            corr_bias_p,
                            _flat(corr_bias_p, 20),
                            img_bias_p,
                            _flat(img_bias_p, 20),
                            img_mask_t,
                            num_valid_t,
                            smem_base,
                            smem_flag,
                            cta,
                            tid,
                            rows,
                            routed_scaling_factor,
                            hidden_size=self.hidden_size,
                            experts=self.experts,
                            top_k=self.top_k,
                            k_splits=2,
                            experts_per_cta=1,
                            score_func=self.score_func,
                            renormalize=self.renormalize,
                            has_correction_bias=self.has_correction_bias,
                            has_image_bias=self.has_image_bias,
                            has_valid_tokens=self.has_valid_tokens,
                            bias_is_bf16=self.bias_is_bf16,
                            max_fast_rows=8,
                            signal_r_done=True,
                            r_done_sense=(smem_flag[8] + Int32(1)),
                            defer_multi_row_topk=False,
                            do_topk_fence=False,
                        )
                        if smem_flag[0] == Int32(2):
                            if use_reg_rt_p2:
                                self._publish_reg_route_table_cta(
                                    _flat(
                                        _sptr(work_ptr, Int32, layout.topk_ids_off), 24
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.route_meta_off),
                                        24,
                                    ),
                                    smem_base,
                                    reg_eid_smem_p2,
                                    reg_mask_smem_p2,
                                    reg_mask_hi_smem_p2,
                                    smem_flag,
                                    rows * Int32(self.top_k),
                                    tid,
                                )
                            elif const_expr(not self.use_register_dispatch):
                                if runs_lpt_p2:
                                    route_lpt_sort_smem_cta(
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Int32, layout.route_meta_off
                                            ),
                                            24,
                                        ),
                                        smem_base,
                                        tid,
                                        rows * Int32(self.top_k),
                                        rows,
                                        num_experts=self.experts,
                                        max_pairs=self.max_pairs,
                                        max_group_rows=self.max_group_rows,
                                        threads=self.threads,
                                    )
                                    cute.arch.sync_threads()
                            if tid == Int32(0):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                                    Int32(0),
                                )
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                if const_expr(can_fast_router):
                    if use_fast_router_sk1 and cta < eff_r_ctas:
                        router_fast_gemv_topk_cta(
                            _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                            load_arg_ptr(args_ptr, BVT_ARG_ROUTER_W, BFloat16),
                            _sptr(work_ptr, Float32, layout.router_partials_off),
                            _sptr(scratch_ptr, Int32, layout.router_counter_off),
                            _sptr(work_ptr, Float32, layout.router_logits_off),
                            _flat(_sptr(work_ptr, Float32, layout.topk_logits_off), 24),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            corr_bias_p,
                            _flat(corr_bias_p, 20),
                            img_bias_p,
                            _flat(img_bias_p, 20),
                            img_mask_t,
                            num_valid_t,
                            smem_base,
                            smem_flag,
                            cta,
                            tid,
                            rows,
                            routed_scaling_factor,
                            hidden_size=self.hidden_size,
                            experts=self.experts,
                            top_k=self.top_k,
                            k_splits=1,
                            experts_per_cta=1,
                            score_func=self.score_func,
                            renormalize=self.renormalize,
                            has_correction_bias=self.has_correction_bias,
                            has_image_bias=self.has_image_bias,
                            has_valid_tokens=self.has_valid_tokens,
                            bias_is_bf16=self.bias_is_bf16,
                            max_fast_rows=8,
                            signal_r_done=True,
                            r_done_sense=(smem_flag[8] + Int32(1)),
                            defer_multi_row_topk=False,
                            do_topk_fence=False,
                        )
                        if smem_flag[0] == Int32(2):
                            if use_reg_rt_p2:
                                self._publish_reg_route_table_cta(
                                    _flat(
                                        _sptr(work_ptr, Int32, layout.topk_ids_off), 24
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.route_meta_off),
                                        24,
                                    ),
                                    smem_base,
                                    reg_eid_smem_p2,
                                    reg_mask_smem_p2,
                                    reg_mask_hi_smem_p2,
                                    smem_flag,
                                    rows * Int32(self.top_k),
                                    tid,
                                )
                            elif const_expr(not self.use_register_dispatch):
                                if runs_lpt_p2:
                                    route_lpt_sort_smem_cta(
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Int32, layout.route_meta_off
                                            ),
                                            24,
                                        ),
                                        smem_base,
                                        tid,
                                        rows * Int32(self.top_k),
                                        rows,
                                        num_experts=self.experts,
                                        max_pairs=self.max_pairs,
                                        max_group_rows=self.max_group_rows,
                                        threads=self.threads,
                                    )
                                    cute.arch.sync_threads()
                            if tid == Int32(0):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                                    Int32(0),
                                )
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                if not use_fast_router:
                    use_par_pk = (
                        can_4warp_tk
                        and (self.router_split_k > 1)
                        and (self.experts % 16 == 0)
                    )
                    r_pk_off = layout.router_partials_off + align_up(
                        max(r_n_blocks * 128, ((self.experts + 31) // 32) * 256)
                        * self.router_split_k
                        * ((self.max_tokens + 7) // 8)
                        * 4,
                        256,
                    )
                    if cta < eff_r_ctas:
                        if const_expr(self.is_small_m):
                            router_gemv_topk_cta(
                                _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                load_arg_ptr(args_ptr, BVT_ARG_ROUTER_W, BFloat16),
                                _sptr(work_ptr, Float32, layout.router_partials_off),
                                _sptr(scratch_ptr, Int32, layout.router_counter_off),
                                _sptr(work_ptr, Float32, layout.router_logits_off),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.router_logits_off),
                                    28,
                                ),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.topk_logits_off), 24
                                ),
                                _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.topk_weights_off),
                                    24,
                                ),
                                corr_bias_p,
                                _flat(corr_bias_p, 20),
                                img_bias_p,
                                _flat(img_bias_p, 20),
                                img_mask_t,
                                num_valid_t,
                                _flat(
                                    _sptr(work_ptr, Int32, layout.route_meta_off), 24
                                ),
                                smem_partials,
                                smem_flag,
                                smem_base,
                                cta // Int32(self.router_split_k),
                                cta % Int32(self.router_split_k),
                                tid,
                                rows,
                                routed_scaling_factor,
                                hidden_size=self.hidden_size,
                                experts=self.experts,
                                top_k=self.top_k,
                                split_k=self.router_split_k,
                                num_warps=self.num_warps,
                                score_func=self.score_func,
                                renormalize=self.renormalize,
                                has_correction_bias=self.has_correction_bias,
                                has_image_bias=self.has_image_bias,
                                has_valid_tokens=self.has_valid_tokens,
                                bias_is_bf16=self.bias_is_bf16,
                                run_lpt_sort=False,
                                max_pairs=self.max_pairs,
                                max_group_rows=self.max_group_rows,
                                defer_topk=True,
                                signal_done=True,
                                inline_small_m_signal=True,
                                use_smem_sense=True,
                                mt_group=2,
                                prekey_ptr=_sptr(work_ptr, Uint8, r_pk_off),
                                use_parallel_prekey=use_par_pk,
                                padded_counters=True,
                                max_fast_rows=8,
                            )
                        elif const_expr(self.use_midm_smem_x_router):
                            router_midm_smem_x_n16_cta(
                                _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                load_arg_ptr(args_ptr, BVT_ARG_ROUTER_W, BFloat16),
                                _sptr(work_ptr, Float32, layout.router_partials_off),
                                _sptr(scratch_ptr, Int32, layout.router_counter_off),
                                _sptr(work_ptr, Float32, layout.router_logits_off),
                                smem_base,
                                smem_flag,
                                cta // Int32(self.router_split_k),
                                cta % Int32(self.router_split_k),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                experts=self.experts,
                                split_k=self.router_split_k,
                                max_tokens=self.max_tokens,
                                signal_done=True,
                                expected_sense=(smem_flag[8] + Int32(1)),
                                done_slot=r_done_slot,
                                counter_stride_bytes=128,
                            )
                        else:
                            router_midm_smem_cta(
                                _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                                load_arg_ptr(args_ptr, BVT_ARG_ROUTER_W, BFloat16),
                                _sptr(work_ptr, Float32, layout.router_partials_off),
                                _sptr(scratch_ptr, Int32, layout.router_counter_off),
                                _sptr(work_ptr, Float32, layout.router_logits_off),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.router_logits_off),
                                    28,
                                ),
                                smem_base,
                                smem_flag,
                                cta // Int32(self.router_split_k),
                                cta % Int32(self.router_split_k),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                experts=self.experts,
                                split_k=self.router_split_k,
                                signal_done=True,
                                expected_sense=(smem_flag[8] + Int32(1)),
                            )
                    else:
                        if tid == Int32(0):
                            smem_flag[0] = Int32(0)
                        cute.arch.sync_threads()
                    r_done_addr = Int64(scratch_ptr.toint()) + Int64(
                        layout.router_counter_off + r_done_slot * r_done_stride
                    )
                    inline_tk = (
                        (rows <= Int32(8))
                        if const_expr(use_par_pk)
                        else (
                            (rows <= Int32(4))
                            if const_expr(self.is_small_m)
                            else cutlass.Boolean(False)
                        )
                    )
                    run_tk_cta = (
                        (
                            (cta < eff_r_ctas)
                            and (
                                (smem_flag[0] == Int32(2)) or (smem_flag[0] == Int32(3))
                            )
                        )
                        if inline_tk
                        else (cta < n_tk_ctas)
                    )
                    if run_tk_cta:
                        if not inline_tk:
                            if tid == Int32(0):
                                _spin_wait_eq_i32(
                                    r_done_addr, (smem_flag[8] + Int32(1))
                                )
                            cute.arch.sync_threads()
                        if (not inline_tk) or (smem_flag[0] != Int32(3)):
                            valid_rows_m = rows
                            if const_expr(self.has_valid_tokens):
                                valid_rows_m = Int32(num_valid_t[Int64(0)])
                            did_4warp_tk = cutlass.Boolean(False)
                            if const_expr(can_4warp_tk):
                                if inline_tk and (rows == Int32(1)):
                                    did_4warp_tk = cutlass.Boolean(True)
                                    router_topk_4warp_single_row_cta(
                                        _sptr(
                                            work_ptr, Float32, layout.router_logits_off
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr,
                                                Float32,
                                                layout.topk_logits_off,
                                            ),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr,
                                                Float32,
                                                layout.topk_weights_off,
                                            ),
                                            24,
                                        ),
                                        corr_bias_p,
                                        _flat(corr_bias_p, 20),
                                        img_bias_p,
                                        _flat(img_bias_p, 20),
                                        img_mask_t,
                                        smem_base,
                                        valid_rows_m,
                                        tid,
                                        routed_scaling_factor,
                                        experts=self.experts,
                                        top_k=self.top_k,
                                        score_func=self.score_func,
                                        renormalize=self.renormalize,
                                        has_correction_bias=self.has_correction_bias,
                                        has_image_bias=self.has_image_bias,
                                        has_valid_tokens=self.has_valid_tokens,
                                        bias_is_bf16=self.bias_is_bf16,
                                    )
                                    if tid < Int32(self.top_k):
                                        fence_acq_rel_gpu()
                            if const_expr(use_multiwarp_tk):
                                if (not did_4warp_tk) and (not inline_tk):
                                    did_4warp_tk = cutlass.Boolean(True)
                                    r_mw = cta
                                    while r_mw < rows:
                                        router_topk_multiwarp_row_cta(
                                            _sptr(
                                                work_ptr,
                                                Float32,
                                                layout.router_logits_off,
                                            ),
                                            _flat(
                                                _sptr(
                                                    work_ptr,
                                                    Float32,
                                                    layout.topk_logits_off,
                                                ),
                                                24,
                                            ),
                                            _flat(
                                                _sptr(
                                                    work_ptr, Int32, layout.topk_ids_off
                                                ),
                                                24,
                                            ),
                                            _flat(
                                                _sptr(
                                                    work_ptr,
                                                    Float32,
                                                    layout.topk_weights_off,
                                                ),
                                                24,
                                            ),
                                            corr_bias_p,
                                            _flat(corr_bias_p, 20),
                                            img_bias_p,
                                            _flat(img_bias_p, 20),
                                            img_mask_t,
                                            smem_base,
                                            r_mw,
                                            valid_rows_m,
                                            tid,
                                            routed_scaling_factor,
                                            experts=self.experts,
                                            top_k=self.top_k,
                                            warps_per_row=tk_warps_per_row,
                                            score_func=self.score_func,
                                            renormalize=self.renormalize,
                                            has_correction_bias=self.has_correction_bias,
                                            has_image_bias=self.has_image_bias,
                                            has_valid_tokens=self.has_valid_tokens,
                                            bias_is_bf16=self.bias_is_bf16,
                                        )
                                        r_mw += n_tk_ctas
                            if not did_4warp_tk:
                                # Use ALL warps per CTA (4 warps on SmallM, 8 warps on MidM) for parallel Top-K!
                                r_tk = (
                                    warp
                                    if inline_tk
                                    else (cta * Int32(self.num_warps) + warp)
                                )
                                r_tk_step = (
                                    Int32(self.num_warps)
                                    if inline_tk
                                    else Int32(router_ctas * self.num_warps)
                                )
                                did_tk_w = r_tk < rows
                                while r_tk < rows:
                                    router_topk_single_row_warp(
                                        _sptr(
                                            work_ptr, Float32, layout.router_logits_off
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr,
                                                Float32,
                                                layout.topk_logits_off,
                                            ),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr,
                                                Float32,
                                                layout.topk_weights_off,
                                            ),
                                            24,
                                        ),
                                        corr_bias_p,
                                        _flat(corr_bias_p, 20),
                                        img_bias_p,
                                        _flat(img_bias_p, 20),
                                        img_mask_t,
                                        r_tk,
                                        valid_rows_m,
                                        lane,
                                        routed_scaling_factor,
                                        experts=self.experts,
                                        top_k=self.top_k,
                                        score_func=self.score_func,
                                        renormalize=self.renormalize,
                                        has_correction_bias=self.has_correction_bias,
                                        has_image_bias=self.has_image_bias,
                                        has_valid_tokens=self.has_valid_tokens,
                                        bias_is_bf16=self.bias_is_bf16,
                                    )
                                    r_tk += r_tk_step
                                if did_tk_w and lane < Int32(self.top_k):
                                    fence_acq_rel_gpu()
                            cute.arch.sync_threads()
                        if not inline_tk:
                            if tid == Int32(0):
                                tk_cnt_addr = r_done_addr + Int64(r_done_stride)
                                prev_tk = _atomic_add_acq_rel_gpu_i32(
                                    tk_cnt_addr, Int32(1)
                                )
                                if prev_tk == n_tk_ctas - Int32(1):
                                    _st_relaxed_gpu_i32(tk_cnt_addr, Int32(0))
                                    smem_flag[0] = Int32(1)
                                else:
                                    smem_flag[0] = Int32(0)
                            cute.arch.sync_threads()
                        if inline_tk or (smem_flag[0] != Int32(0)):
                            if use_reg_rt_p2:
                                self._publish_reg_route_table_cta(
                                    _flat(
                                        _sptr(work_ptr, Int32, layout.topk_ids_off), 24
                                    ),
                                    _flat(
                                        _sptr(work_ptr, Uint32, layout.route_meta_off),
                                        24,
                                    ),
                                    smem_base,
                                    reg_eid_smem_p2,
                                    reg_mask_smem_p2,
                                    reg_mask_hi_smem_p2,
                                    smem_flag,
                                    rows * Int32(self.top_k),
                                    tid,
                                )
                            elif const_expr(not self.use_register_dispatch):
                                if runs_lpt_p2:
                                    route_lpt_sort_smem_cta(
                                        _flat(
                                            _sptr(work_ptr, Int32, layout.topk_ids_off),
                                            24,
                                        ),
                                        _flat(
                                            _sptr(
                                                work_ptr, Int32, layout.route_meta_off
                                            ),
                                            24,
                                        ),
                                        smem_base,
                                        tid,
                                        rows * Int32(self.top_k),
                                        rows,
                                        num_experts=self.experts,
                                        max_pairs=self.max_pairs,
                                        max_group_rows=self.max_group_rows,
                                        threads=self.threads,
                                    )
                                    cute.arch.sync_threads()
                            if tid == Int32(0):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                                    Int32(0),
                                )
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
            elif (
                const_expr(self.has_shared_expert and self.is_small_m)
                and p2_runs_sh_inline
                and (cta >= sh1_cta_lo and cta < sh1_cta_lo + eff_sh_ctas_p2)
            ):
                sh_t = cta - sh1_cta_lo
                if const_expr(self.use_mxfp8_sh_down):
                    _shared_expert_fc1_mxfp8_n32_smallm_cta(
                        _sptr(work_ptr, Uint8, layout.y_ffn_fp8_off),
                        _sptr(work_ptr, Uint8, layout.y_ffn_sf_off),
                        load_arg_ptr(args_ptr, BVT_ARG_SH_GU_W, Uint8),
                        load_arg_ptr(args_ptr, BVT_ARG_SH_GU_S, Uint8),
                        _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                        smem_base,
                        sh_t // eff_sh_sk_p2,
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        shared_inter=self.shared_inter,
                        max_tokens=self.max_tokens,
                        max_split_k=self.sh_fc1_split_k,
                        split_k=eff_sh_sk_p2,
                        k_split=sh_t % eff_sh_sk_p2,
                        splitk_scratch_ptr=_sptr(
                            work_ptr, Float32, layout.sh_fc1_splitk_off
                        ),
                        splitk_flags_ptr=_sptr(
                            scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                        ),
                        smem_flag=smem_flag,
                        has_swiglu_limit=self.has_swiglu_limit,
                        swiglu_limit=self.swiglu_limit,
                        do_fence=False,
                    )
                else:
                    _shared_expert_fc1_mxfp8_smallm_cta(
                        _flat(_sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32),
                        _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                        load_arg_ptr(args_ptr, BVT_ARG_SH_GU_W, Uint8),
                        load_arg_ptr(args_ptr, BVT_ARG_SH_GU_S, Uint8),
                        _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                        smem_base,
                        sh_t // eff_sh_sk_p2,
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        shared_inter=self.shared_inter,
                        max_split_k=self.sh_fc1_split_k,
                        split_k=eff_sh_sk_p2,
                        k_split=sh_t % eff_sh_sk_p2,
                        splitk_scratch_ptr=_sptr(
                            work_ptr, Float32, layout.sh_fc1_splitk_off
                        ),
                        splitk_flags_ptr=_sptr(
                            scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                        ),
                        smem_flag=smem_flag,
                        has_swiglu_limit=self.has_swiglu_limit,
                        swiglu_limit=self.swiglu_limit,
                        do_fence=False,
                    )
                if smem_flag[0] != Int32(0):
                    if tid == Int32(0):
                        prev_sh = _atomic_add_acq_rel_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                            Int32(1),
                        )
                        if prev_sh == Int32(sh_n_blocks - 1):
                            _st_relaxed_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                                Int32(0),
                            )
                            st_global_release_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
            elif (
                const_expr(self.run_ffn_fn and self.is_small_m)
                and use_fast_router_epc2
                and p2_runs_sh_inline
                and (not p2_fn1_only_after_r)
                and (cta >= fn1_cta_lo and cta < fn1_cta_lo + Int32(fn1_ctas_eff))
            ):
                eff_resid_mid_p2 = (
                    load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16)
                    if const_expr(self.ffn_only)
                    else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                )
                fn1_prods_p2 = (
                    cutlass.min(rows, Int32(self.fn_ctas))
                    if rows > Int32(1)
                    else Int32(1)
                )
                mhc_background_fn_sinkhorn_cta(
                    eff_resid_mid_p2,
                    load_arg_ptr(args_ptr, BVT_ARG_FFN_FN, fn_dt),
                    _flat(load_arg_ptr(args_ptr, BVT_ARG_FFN_SCALE, Float32, 4), 16),
                    _flat(load_arg_ptr(args_ptr, BVT_ARG_FFN_BIAS, Float32, 4), 16),
                    _flat(_sptr(work_ptr, Float32, layout.fn1_partials_off), 28),
                    _sptr(work_ptr, Float32, layout.fn1_partials_off),
                    _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                    _flat(load_arg_ptr(args_ptr, BVT_ARG_NEXT_PRE_MIX, Float32, 4), 24),
                    _flat(_sptr(work_ptr, Float32, layout.ffn_post_off), 24),
                    _flat(_sptr(work_ptr, Float32, layout.ffn_comb_off), 24),
                    smem_partials,
                    smem_flag,
                    cta - fn1_cta_lo,
                    tid,
                    rows,
                    hidden_size=self.hidden_size,
                    fn_ctas=self.fn_ctas,
                    num_warps=self.num_warps,
                    fn_is_bf16=self.fn_is_bf16,
                    rms_eps=self.rms_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.sinkhorn_iters,
                    replay_tag=(smem_flag[8] + Int32(1)),
                    stage_resid_smem=True,
                    parallel_sinkhorn_min_tokens=2,
                    do_fence=False,
                )
                if smem_flag[0] != Int32(0):
                    if tid == Int32(0):
                        if fn1_prods_p2 == Int32(1):
                            st_global_release_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                        else:
                            prev_f1 = _atomic_add_acq_rel_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                Int32(1),
                            )
                            if prev_f1 == fn1_prods_p2 - Int32(1):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )

            if p2_fn1_only_after_r:
                fn1_lo_only = grid_ctas - Int32(fn1_ctas_eff)
                if const_expr(self.run_ffn_fn) and (cta >= fn1_lo_only):
                    if tid == Int32(0):
                        _spin_wait_eq_i32(r_done_addr_p2, (smem_flag[8] + Int32(1)))
                    cute.arch.sync_threads()
                    eff_resid_mid_fo = (
                        load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16)
                        if const_expr(self.ffn_only)
                        else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                    )
                    fn1_prods_fo = (
                        cutlass.min(rows, Int32(self.fn_ctas))
                        if rows > Int32(1)
                        else Int32(1)
                    )
                    mhc_background_fn_sinkhorn_cta(
                        eff_resid_mid_fo,
                        load_arg_ptr(args_ptr, BVT_ARG_FFN_FN, fn_dt),
                        _flat(
                            load_arg_ptr(args_ptr, BVT_ARG_FFN_SCALE, Float32, 4), 16
                        ),
                        _flat(load_arg_ptr(args_ptr, BVT_ARG_FFN_BIAS, Float32, 4), 16),
                        _flat(_sptr(work_ptr, Float32, layout.fn1_partials_off), 28),
                        _sptr(work_ptr, Float32, layout.fn1_partials_off),
                        _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                        _flat(
                            load_arg_ptr(args_ptr, BVT_ARG_NEXT_PRE_MIX, Float32, 4),
                            24,
                        ),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_post_off), 24),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_comb_off), 24),
                        smem_partials,
                        smem_flag,
                        cta - fn1_lo_only,
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        fn_ctas=self.fn_ctas,
                        num_warps=self.num_warps,
                        fn_is_bf16=self.fn_is_bf16,
                        rms_eps=self.rms_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.sinkhorn_iters,
                        replay_tag=(smem_flag[8] + Int32(1)),
                        stage_resid_smem=True,
                        parallel_sinkhorn_min_tokens=2,
                        do_fence=False,
                    )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            if fn1_prods_fo == Int32(1):
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                            else:
                                prev_f1 = _atomic_add_acq_rel_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                    Int32(1),
                                )
                                if prev_f1 == fn1_prods_fo - Int32(1):
                                    _st_relaxed_gpu_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                        Int32(0),
                                    )
                                    st_global_release_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )

            # Overlapped post-Router Shadow Pool (M >= 8, SmallM & MidM):
            # Wakes STRICTLY AFTER r_done_addr -> ZERO Router contention, overlaps
            # fn1 + ShFC1(full sh_sk=4!) behind Top-K + LPT! (ShDown runs at front of P3!)
            if p2_after_r:
                sh1_lo_ar = grid_ctas - eff_sh_ctas_p2
                fn1_lo_ar = sh1_lo_ar - fn1_ctas_p2
                p2_immediate_sh_fn = p2_immediate_sh_fn_ctrl
                if const_expr(self.has_shared_expert) and (cta >= sh1_lo_ar):
                    sh_t_ar = cta - sh1_lo_ar
                    if not p2_immediate_sh_fn:
                        if tid == Int32(0):
                            _spin_wait_eq_i32(r_done_addr_p2, (smem_flag[8] + Int32(1)))
                        cute.arch.sync_threads()
                    if const_expr(self.is_small_m):
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_fc1_mxfp8_n32_smallm_cta(
                                _sptr(work_ptr, Uint8, layout.y_ffn_fp8_off),
                                _sptr(work_ptr, Uint8, layout.y_ffn_sf_off),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t_ar // eff_sh_sk_p2,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_tokens=self.max_tokens,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=eff_sh_sk_p2,
                                k_split=sh_t_ar % eff_sh_sk_p2,
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                                do_fence=False,
                            )
                        else:
                            _shared_expert_fc1_mxfp8_smallm_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t_ar // eff_sh_sk_p2,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=eff_sh_sk_p2,
                                k_split=sh_t_ar % eff_sh_sk_p2,
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                                do_fence=False,
                            )
                    else:
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_fc1_mxfp8_n32_midm_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t_ar // eff_sh_sk_p2,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_tokens=self.max_tokens,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=eff_sh_sk_p2,
                                k_split=sh_t_ar % eff_sh_sk_p2,
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                        else:
                            _shared_expert_fc1_mxfp8_smem_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t_ar // eff_sh_sk_p2,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=eff_sh_sk_p2,
                                k_split=sh_t_ar % eff_sh_sk_p2,
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            prev_sh = _atomic_add_acq_rel_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                                Int32(1),
                            )
                            if prev_sh == Int32(sh_n_blocks - 1):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                elif const_expr(self.run_ffn_fn) and (
                    cta >= fn1_lo_ar and cta < sh1_lo_ar
                ):
                    if not p2_immediate_sh_fn:
                        if tid == Int32(0):
                            _spin_wait_eq_i32(r_done_addr_p2, (smem_flag[8] + Int32(1)))
                        cute.arch.sync_threads()
                    eff_resid_mid_ar = (
                        load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16)
                        if const_expr(self.ffn_only)
                        else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                    )
                    fn1_prods_ar = (
                        cutlass.min(rows, Int32(self.fn_ctas))
                        if rows > Int32(1)
                        else Int32(1)
                    )
                    mhc_background_fn_sinkhorn_cta(
                        eff_resid_mid_ar,
                        load_arg_ptr(args_ptr, BVT_ARG_FFN_FN, fn_dt),
                        _flat(
                            load_arg_ptr(args_ptr, BVT_ARG_FFN_SCALE, Float32, 4), 16
                        ),
                        _flat(load_arg_ptr(args_ptr, BVT_ARG_FFN_BIAS, Float32, 4), 16),
                        _flat(_sptr(work_ptr, Float32, layout.fn1_partials_off), 28),
                        _sptr(work_ptr, Float32, layout.fn1_partials_off),
                        _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                        _flat(
                            load_arg_ptr(args_ptr, BVT_ARG_NEXT_PRE_MIX, Float32, 4),
                            24,
                        ),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_post_off), 24),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_comb_off), 24),
                        smem_partials,
                        smem_flag,
                        cta - fn1_lo_ar,
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        fn_ctas=self.fn_ctas,
                        num_warps=self.num_warps,
                        fn_is_bf16=self.fn_is_bf16,
                        rms_eps=self.rms_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.sinkhorn_iters,
                        replay_tag=(smem_flag[8] + Int32(1)),
                        stage_resid_smem=True,
                        parallel_sinkhorn_min_tokens=2,
                        do_fence=False,
                    )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            if fn1_prods_ar == Int32(1):
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                            else:
                                prev_f1 = _atomic_add_acq_rel_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                    Int32(1),
                                )
                                if prev_f1 == fn1_prods_ar - Int32(1):
                                    _st_relaxed_gpu_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                        Int32(0),
                                    )
                                    st_global_release_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )

            if tid == Int32(0):
                if const_expr(not self.is_small_m):
                    _spin_wait_eq_i32_bvt(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                        (smem_flag[8] + Int32(1)),
                    )
                else:
                    _spin_wait_eq_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 4 * 128),
                        (smem_flag[8] + Int32(1)),
                    )
            cute.arch.sync_threads()
        else:
            # Green-context sequential fallback (100% deadlock-free even at grid_ctas=1!).
            if tid == Int32(0):
                smem_flag[12] = grid_ctas
                smem_flag[13] = Int32(0)
            cute.arch.sync_threads()
            corr_bias_p = load_arg_ptr(args_ptr, BVT_ARG_CORR_BIAS, bias_dt)
            img_bias_p = load_arg_ptr(args_ptr, BVT_ARG_IMG_BIAS, bias_dt)
            img_mask_t = _flat(load_arg_ptr(args_ptr, BVT_ARG_IMG_MASK, Uint8, 1), 20)
            num_valid_t = _flat(load_arg_ptr(args_ptr, BVT_ARG_NUM_VALID, Int32, 4), 8)
            rt_i = cta
            while rt_i < Int32(router_ctas):
                if const_expr(self.is_small_m):
                    router_gemv_topk_cta(
                        _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                        load_arg_ptr(args_ptr, BVT_ARG_ROUTER_W, BFloat16),
                        _sptr(work_ptr, Float32, layout.router_partials_off),
                        _sptr(scratch_ptr, Int32, layout.router_counter_off),
                        _sptr(work_ptr, Float32, layout.router_logits_off),
                        _flat(_sptr(work_ptr, Float32, layout.router_logits_off), 28),
                        _flat(_sptr(work_ptr, Float32, layout.topk_logits_off), 24),
                        _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                        _flat(_sptr(work_ptr, Float32, layout.topk_weights_off), 24),
                        corr_bias_p,
                        _flat(corr_bias_p, 20),
                        img_bias_p,
                        _flat(img_bias_p, 20),
                        img_mask_t,
                        num_valid_t,
                        _flat(_sptr(work_ptr, Int32, layout.route_meta_off), 24),
                        smem_partials,
                        smem_flag,
                        smem_base,
                        rt_i // Int32(self.router_split_k),
                        rt_i % Int32(self.router_split_k),
                        tid,
                        rows,
                        routed_scaling_factor,
                        hidden_size=self.hidden_size,
                        experts=self.experts,
                        top_k=self.top_k,
                        split_k=self.router_split_k,
                        num_warps=self.num_warps,
                        score_func=self.score_func,
                        renormalize=self.renormalize,
                        has_correction_bias=self.has_correction_bias,
                        has_image_bias=self.has_image_bias,
                        has_valid_tokens=self.has_valid_tokens,
                        bias_is_bf16=self.bias_is_bf16,
                        run_lpt_sort=False,
                        max_pairs=self.max_pairs,
                        max_group_rows=self.max_group_rows,
                        defer_topk=True,
                        signal_done=False,
                        inline_small_m_signal=False,
                        mt_group=2,
                    )
                elif const_expr(self.use_midm_smem_x_router):
                    router_midm_smem_x_n16_cta(
                        _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                        load_arg_ptr(args_ptr, BVT_ARG_ROUTER_W, BFloat16),
                        _sptr(work_ptr, Float32, layout.router_partials_off),
                        _sptr(scratch_ptr, Int32, layout.router_counter_off),
                        _sptr(work_ptr, Float32, layout.router_logits_off),
                        smem_base,
                        smem_flag,
                        rt_i // Int32(self.router_split_k),
                        rt_i % Int32(self.router_split_k),
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        experts=self.experts,
                        split_k=self.router_split_k,
                        max_tokens=self.max_tokens,
                        signal_done=False,
                        done_slot=r_done_slot,
                        counter_stride_bytes=128,
                    )
                else:
                    router_midm_smem_cta(
                        _sptr(work_ptr, BFloat16, layout.y_ffn_norm_off),
                        load_arg_ptr(args_ptr, BVT_ARG_ROUTER_W, BFloat16),
                        _sptr(work_ptr, Float32, layout.router_partials_off),
                        _sptr(scratch_ptr, Int32, layout.router_counter_off),
                        _sptr(work_ptr, Float32, layout.router_logits_off),
                        _flat(_sptr(work_ptr, Float32, layout.router_logits_off), 28),
                        smem_base,
                        smem_flag,
                        rt_i // Int32(self.router_split_k),
                        rt_i % Int32(self.router_split_k),
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        experts=self.experts,
                        split_k=self.router_split_k,
                        signal_done=False,
                    )
                rt_i += grid_ctas
            _persistent_grid_barrier(
                _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                8,
                (smem_flag[8] + Int32(1)),
                tid,
                grid_ctas,
                do_fence=False,
                slot_stride_bytes=128,
            )
            valid_rows_m = rows
            if const_expr(self.has_valid_tokens):
                valid_rows_m = Int32(num_valid_t[Int64(0)])
            if warp == Int32(0):
                r_tk = cta
                while r_tk < rows:
                    router_topk_single_row_warp(
                        _sptr(work_ptr, Float32, layout.router_logits_off),
                        _flat(_sptr(work_ptr, Float32, layout.topk_logits_off), 24),
                        _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                        _flat(_sptr(work_ptr, Float32, layout.topk_weights_off), 24),
                        corr_bias_p,
                        _flat(corr_bias_p, 20),
                        img_bias_p,
                        _flat(img_bias_p, 20),
                        img_mask_t,
                        r_tk,
                        valid_rows_m,
                        lane,
                        routed_scaling_factor,
                        experts=self.experts,
                        top_k=self.top_k,
                        score_func=self.score_func,
                        renormalize=self.renormalize,
                        has_correction_bias=self.has_correction_bias,
                        has_image_bias=self.has_image_bias,
                        has_valid_tokens=self.has_valid_tokens,
                        bias_is_bf16=self.bias_is_bf16,
                    )
                    r_tk += grid_ctas
                if cta < rows and lane < Int32(self.top_k):
                    fence_acq_rel_gpu()
            if use_reg_rt_p2 or runs_lpt_p2:
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    9,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    do_fence=False,
                    slot_stride_bytes=128,
                )
                if cta == Int32(0):
                    if use_reg_rt_p2:
                        self._publish_reg_route_table_cta(
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(_sptr(work_ptr, Uint32, layout.route_meta_off), 24),
                            smem_base,
                            reg_eid_smem_p2,
                            reg_mask_smem_p2,
                            reg_mask_hi_smem_p2,
                            smem_flag,
                            rows * Int32(self.top_k),
                            tid,
                        )
                    elif const_expr(not self.use_register_dispatch):
                        route_lpt_sort_smem_cta(
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(_sptr(work_ptr, Int32, layout.route_meta_off), 24),
                            smem_base,
                            tid,
                            rows * Int32(self.top_k),
                            rows,
                            num_experts=self.experts,
                            max_pairs=self.max_pairs,
                            max_group_rows=self.max_group_rows,
                            threads=self.threads,
                        )
                        fence_acq_rel_gpu()
            if cta == Int32(0) and tid == Int32(0):
                _st_relaxed_gpu_i32(
                    Int64(scratch_ptr.toint())
                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                    Int32(0),
                )
                _st_relaxed_gpu_i32(
                    Int64(scratch_ptr.toint())
                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                    Int32(0),
                )
            _persistent_grid_barrier(
                _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                3,
                (smem_flag[8] + Int32(1)),
                tid,
                grid_ctas,
                do_fence=False,
                slot_stride_bytes=128,
            )

        # =====================================================================
        # HYBRID EXPERT SCHEDULER RESOLUTION (stored in SMEM ctrl tail -> 0 live regs!):
        # =====================================================================
        use_reg_rt = (
            cutlass.Boolean(True)
            if const_expr(self.use_register_dispatch)
            else ((rows <= Int32(8)) and ((rows * Int32(self.top_k)) <= Int32(64)))
        )
        reg_eid_smem = smem_base + Int32(self.ctrl_offset + 320)
        reg_mask_smem = smem_base + Int32(self.ctrl_offset + 576)
        reg_mask_hi_smem = smem_base + Int32(self.ctrl_offset + 832)
        route_meta_t = _flat(_sptr(work_ptr, Int32, layout.route_meta_off), 24)
        num_groups = Int32(0)
        if use_reg_rt:
            route_meta_u32 = _flat(_sptr(work_ptr, Uint32, layout.route_meta_off), 24)
            num_groups = Uint32(route_meta_u32[Int64(0)]).to(Int32)
            if tid < num_groups:
                st_shared_u32(
                    reg_eid_smem + (tid << Int32(2)),
                    Uint32(route_meta_u32[Int64(1) + Int64(tid)]),
                )
                st_shared_u32(
                    reg_mask_smem + (tid << Int32(2)),
                    Uint32(route_meta_u32[Int64(1 + self.max_pairs) + Int64(tid)]),
                )
                st_shared_u32(
                    reg_mask_hi_smem + (tid << Int32(2)),
                    Uint32(route_meta_u32[Int64(1 + 2 * self.max_pairs) + Int64(tid)]),
                )
            cute.arch.sync_threads()
        else:
            num_groups = Int32(route_meta_t[Int64(0)])

        # =====================================================================
        # =====================================================================
        # PHASE 3 (BVT HYB-E4M3 Hybrid Optimal Pool — ZERO Barrier 4!):
        # =====================================================================
        if const_expr(not self.is_small_m):
            cute.arch.sync_threads()
            bvt_load_codebook_smem_v4_n(
                Uint32(smem_base + Int32(self.lut_offset)),
                load_arg_ptr(args_ptr, BVT_ARG_LUT_U16, Uint16, 16),
                Int32(0),
                tid,
                256,
                self.lut_entries,
            )
            cute.arch.sync_threads()
        s_lut = Uint32(smem_base + Int32(self.lut_offset))

        pair_ids_smem = smem_base + Int32(self.pair_smem_off)
        tok_ids_smem = smem_base + Int32(self.tok_smem_off)

        grid_ctas = smem_flag[15]
        p3_fast_ctas = smem_flag[12]
        p2_did_sh = (smem_flag[13] & Int32(1)) != Int32(0)
        p2_did_fn1 = (smem_flag[13] & Int32(2)) != Int32(0)
        fc1_n_tiles = Int32(self.n_n128_tiles)
        total_fc1_base = num_groups * fc1_n_tiles
        p3_fn1_tasks = (
            Int32(0)
            if p2_did_fn1
            else (Int32(fn1_ctas_eff) if const_expr(self.run_ffn_fn) else Int32(0))
        )
        p3_sh_fc1_tasks = (
            Int32(0)
            if p2_did_sh
            else (
                Int32(sh_n_blocks) if const_expr(self.has_shared_expert) else Int32(0)
            )
        )

        # Strict 1-wave FC1 split-K saturation on SmallM (<= _BVT_FC1_SPLITK_BUF_SLOTS slots).
        eff_fc1_sk = Int32(1)
        if const_expr(self.fc1_max_split_k > 1):
            if const_expr(self.is_small_m) and total_fc1_base > Int32(0):
                grid_eff_fc1 = grid_ctas - p3_fn1_tasks - p3_sh_fc1_tasks
                if grid_eff_fc1 < Int32(64):
                    grid_eff_fc1 = Int32(64)
                avail_with_sh = grid_eff_fc1 - (
                    Int32(self.num_tiles * 4)
                    if const_expr(self.has_shared_expert)
                    else Int32(0)
                )
                if avail_with_sh < Int32(64):
                    avail_with_sh = Int32(64)
                slot_cap = cutlass.min(avail_with_sh, Int32(_BVT_FC1_SPLITK_BUF_SLOTS))
                slot_cap_hi = cutlass.min(
                    grid_eff_fc1, Int32(_BVT_FC1_SPLITK_BUF_SLOTS)
                )
                if const_expr(self.n_k64_fc1 == 80) and (grid_ctas >= Int32(256)):
                    if total_fc1_base * Int32(16) <= slot_cap:
                        eff_fc1_sk = Int32(16)
                    elif total_fc1_base * Int32(10) <= slot_cap:
                        eff_fc1_sk = Int32(10)
                    elif total_fc1_base * Int32(8) <= slot_cap:
                        eff_fc1_sk = Int32(8)
                    elif total_fc1_base * Int32(5) <= slot_cap:
                        eff_fc1_sk = Int32(5)
                    elif total_fc1_base * Int32(4) <= slot_cap_hi:
                        eff_fc1_sk = Int32(4)
                    elif total_fc1_base * Int32(3) <= slot_cap_hi:
                        eff_fc1_sk = Int32(3)
                    elif total_fc1_base * Int32(2) <= slot_cap_hi:
                        eff_fc1_sk = Int32(2)
                    else:
                        eff_fc1_sk = Int32(1)
                    if eff_fc1_sk > Int32(self.fc1_max_split_k):
                        eff_fc1_sk = Int32(self.fc1_max_split_k)
                else:
                    raw_sk = cutlass.min(
                        Int32(self.fc1_max_split_k), slot_cap // total_fc1_base
                    )
                    if raw_sk < Int32(1):
                        raw_sk = Int32(1)
                    ceil_sl = (Int32(self.n_k64_fc1) + raw_sk - Int32(1)) // raw_sk
                    eff_fc1_sk = (Int32(self.n_k64_fc1) + ceil_sl - Int32(1)) // ceil_sl
                    if total_fc1_base * eff_fc1_sk > Int32(_BVT_FC1_SPLITK_BUF_SLOTS):
                        eff_fc1_sk = Int32(_BVT_FC1_SPLITK_BUF_SLOTS) // total_fc1_base
                        if eff_fc1_sk < Int32(1):
                            eff_fc1_sk = Int32(1)

        total_fc1_tasks = total_fc1_base * eff_fc1_sk
        use_p3_sh_down = (
            (
                p2_did_sh
                and (const_expr(self.is_small_m) or rows <= Int32(8))
                and (total_fc1_base > Int32(0))
                and (grid_ctas >= Int32(256))
                and (
                    total_fc1_tasks + p3_fn1_tasks + Int32(self.num_tiles * 4)
                    <= grid_ctas
                )
            )
            if const_expr(self.has_shared_expert)
            else cutlass.Boolean(False)
        )
        if tid == Int32(0):
            smem_flag[10] = num_groups
            smem_flag[11] = Int32(1) if use_p3_sh_down else Int32(0)
        cute.arch.sync_threads()
        p3_sh_n32 = (
            use_p3_sh_down
            and (
                total_fc1_tasks + p3_fn1_tasks + Int32(self.num_tiles * 8) <= grid_ctas
            )
            if const_expr(self.is_small_m and self.use_mxfp8_sh_down)
            else cutlass.Boolean(False)
        )
        p3_sh_subs = Int32(8) if p3_sh_n32 else Int32(4)
        p3_sh_n16 = Int32(2) if p3_sh_n32 else Int32(4)
        p3_sh_down_tasks = (
            (Int32(self.num_tiles) * p3_sh_subs) if use_p3_sh_down else Int32(0)
        )
        total_p3_tasks = (
            p3_fn1_tasks + p3_sh_fc1_tasks + total_fc1_tasks + p3_sh_down_tasks
        )
        wave0_cnt = cutlass.min(p3_fast_ctas, total_p3_tasks)
        fn1_can_par_sk = grid_ctas >= Int32(self.fn_ctas)
        fn1_prods_p3 = (
            (
                cutlass.min(rows, Int32(self.fn_ctas))
                if (rows > Int32(1) and fn1_can_par_sk)
                else Int32(1)
            )
            if const_expr(self.run_ffn_fn)
            else Int32(0)
        )

        if total_p3_tasks > Int32(0):
            p3_i = total_p3_tasks
            if cta < wave0_cnt:
                # Lock-free immediate Wave-0 dispatch on all [0..p3_fast_ctas) CTAs!
                p3_i = cta
            elif wave0_cnt < total_p3_tasks:
                # Late CTAs (e.g. finished p2_after_r fn1/ShFC1) immediately pull trailing tasks!
                if tid == Int32(0):
                    smem_flag[3] = wave0_cnt + _atomic_add_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                        Int32(1),
                    )
                cute.arch.sync_threads()
                p3_i = smem_flag[3]
            while p3_i < total_p3_tasks:
                is_sh_down_t = use_p3_sh_down and (
                    p3_i >= (p3_fn1_tasks + p3_sh_fc1_tasks + total_fc1_tasks)
                )
                is_fn1_t = (not p2_did_fn1) and (p3_i < p3_fn1_tasks)
                is_sh_fc1_t = (not p2_did_sh) and (
                    p3_i >= p3_fn1_tasks and p3_i < p3_fn1_tasks + p3_sh_fc1_tasks
                )
                if const_expr(self.has_shared_expert) and is_sh_down_t:
                    sh_i = p3_i - p3_fn1_tasks - p3_sh_fc1_tasks - total_fc1_tasks
                    sh_tile = sh_i // p3_sh_subs
                    sh_sub = sh_i % p3_sh_subs
                    if tid == Int32(0):
                        _spin_wait_eq_i32_bvt(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                            (smem_flag[8] + Int32(1)),
                        )
                    cute.arch.sync_threads()
                    if const_expr(self.is_small_m):
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_down_n64_mxfp8_cta(
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                smem_base,
                                sh_tile,
                                sh_sub,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                num_warps=self.num_warps,
                                max_tokens=self.max_tokens,
                                n_sub_blocks=p3_sh_n16,
                                do_fence=False,
                            )
                        else:
                            _shared_expert_down_n64_cta(
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                smem_partials,
                                sh_tile,
                                sh_sub,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                num_warps=self.num_warps,
                                n_sub_blocks=p3_sh_n16,
                                mt_group=2,
                                do_fence=False,
                            )
                        cute.arch.sync_threads()
                    else:
                        _shared_expert_down_midm_smem_cta(
                            _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                            load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_W, Uint8),
                            load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_S, Uint8),
                            _sptr(work_ptr, BFloat16, layout.shared_out_off),
                            smem_base,
                            sh_tile,
                            sh_sub,
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            shared_inter=self.shared_inter,
                            use_mxfp8_mma=self.use_mxfp8_sh_down,
                            prequant_mxfp8_in=self.use_mxfp8_sh_down,
                            max_tokens=self.max_tokens,
                        )
                        cute.arch.sync_threads()
                    if tid == Int32(0):
                        sd_c = Int64(scratch_ptr.toint()) + Int64(
                            layout.ffn_dag_ctrl_off + 8 * 128
                        )
                        prev_sd = _atomic_add_acq_rel_gpu_i32(sd_c, Int32(1))
                        if prev_sd == p3_sh_down_tasks - Int32(1):
                            _st_relaxed_gpu_i32(sd_c, Int32(0))
                            st_global_release_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                    cute.arch.sync_threads()
                elif const_expr(self.run_ffn_fn) and is_fn1_t:
                    eff_resid_mid_p3 = (
                        load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16)
                        if const_expr(self.ffn_only)
                        else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                    )
                    mhc_background_fn_sinkhorn_cta(
                        eff_resid_mid_p3,
                        load_arg_ptr(args_ptr, BVT_ARG_FFN_FN, fn_dt),
                        _flat(
                            load_arg_ptr(args_ptr, BVT_ARG_FFN_SCALE, Float32, 4), 16
                        ),
                        _flat(load_arg_ptr(args_ptr, BVT_ARG_FFN_BIAS, Float32, 4), 16),
                        _flat(_sptr(work_ptr, Float32, layout.fn1_partials_off), 28),
                        _sptr(work_ptr, Float32, layout.fn1_partials_off),
                        _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                        _flat(
                            load_arg_ptr(args_ptr, BVT_ARG_NEXT_PRE_MIX, Float32, 4),
                            24,
                        ),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_post_off), 24),
                        _flat(_sptr(work_ptr, Float32, layout.ffn_comb_off), 24),
                        smem_partials,
                        smem_flag,
                        p3_i,
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        fn_ctas=self.fn_ctas,
                        num_warps=self.num_warps,
                        fn_is_bf16=self.fn_is_bf16,
                        rms_eps=self.rms_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.sinkhorn_iters,
                        replay_tag=(
                            (smem_flag[8] + Int32(1)) if fn1_can_par_sk else Int32(0)
                        ),
                        stage_resid_smem=True,
                        parallel_sinkhorn_min_tokens=2,
                        do_fence=False,
                    )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            if fn1_prods_p3 == Int32(1):
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                            else:
                                prev_f1 = _atomic_add_acq_rel_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                    Int32(1),
                                )
                                if prev_f1 == fn1_prods_p3 - Int32(1):
                                    _st_relaxed_gpu_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 2 * 128),
                                        Int32(0),
                                    )
                                    st_global_release_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                elif const_expr(self.has_shared_expert) and is_sh_fc1_t:
                    sh_t = p3_i - p3_fn1_tasks
                    if const_expr(self.is_small_m):
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_fc1_mxfp8_n32_smallm_cta(
                                _sptr(work_ptr, Uint8, layout.y_ffn_fp8_off),
                                _sptr(work_ptr, Uint8, layout.y_ffn_sf_off),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_tokens=self.max_tokens,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                                do_fence=False,
                            )
                        else:
                            _shared_expert_fc1_mxfp8_smallm_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                                do_fence=False,
                            )
                    else:
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_fc1_mxfp8_n32_midm_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_tokens=self.max_tokens,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                        else:
                            _shared_expert_fc1_mxfp8_smem_cta(
                                _flat(
                                    _sptr(work_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(_sptr(work_ptr, Uint8, layout.y_ffn_sf_off), 32),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_GU_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                sh_t,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_split_k=self.sh_fc1_split_k,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    work_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            prev_sh = _atomic_add_acq_rel_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                                Int32(1),
                            )
                            if prev_sh == Int32(sh_n_blocks - 1):
                                _st_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 0 * 128),
                                    Int32(0),
                                )
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                else:
                    fc1_i = p3_i - p3_fn1_tasks - p3_sh_fc1_tasks
                    base_task = fc1_i // eff_fc1_sk
                    k_sp = fc1_i % eff_fc1_sk
                    g_idx = base_task // fc1_n_tiles
                    nt_tile = base_task % fc1_n_tiles

                    expert_g = Int32(-1)
                    g_cnt = Int32(0)
                    if use_reg_rt:
                        expert_g = ld_shared_u32(reg_eid_smem + (g_idx << Int32(2))).to(
                            Int32
                        )
                        pmask_lo = ld_shared_u32(reg_mask_smem + (g_idx << Int32(2)))
                        pmask_hi = ld_shared_u32(reg_mask_hi_smem + (g_idx << Int32(2)))
                        if tid == Int32(0):
                            cnt_l = Int32(0)
                            mlo = pmask_lo
                            while mlo != Uint32(0):
                                b = _ctz_u32(mlo)
                                mlo = mlo & (mlo - Uint32(1))
                                if cnt_l < Int32(self.max_group_rows):
                                    st_shared_u32(
                                        pair_ids_smem + (cnt_l << Int32(2)),
                                        b.to(Uint32),
                                    )
                                    st_shared_u32(
                                        tok_ids_smem + (cnt_l << Int32(2)),
                                        (b // Int32(self.top_k)).to(Uint32),
                                    )
                                    cnt_l += Int32(1)
                            mhi = pmask_hi
                            while mhi != Uint32(0):
                                b = _ctz_u32(mhi) + Int32(32)
                                mhi = mhi & (mhi - Uint32(1))
                                if cnt_l < Int32(self.max_group_rows):
                                    st_shared_u32(
                                        pair_ids_smem + (cnt_l << Int32(2)),
                                        b.to(Uint32),
                                    )
                                    st_shared_u32(
                                        tok_ids_smem + (cnt_l << Int32(2)),
                                        (b // Int32(self.top_k)).to(Uint32),
                                    )
                                    cnt_l += Int32(1)
                            smem_flag[2] = cnt_l
                            pad_i = cnt_l
                            while pad_i < Int32(16):
                                st_shared_u32(
                                    tok_ids_smem + (pad_i << Int32(2)),
                                    Uint32(0xFFFFFFFF),
                                )
                                pad_i += Int32(1)
                        cute.arch.sync_threads()
                        g_cnt = smem_flag[2]
                    else:
                        expert_g = Int32(route_meta_t[Int64(1) + Int64(g_idx)])
                        g_cnt = Int32(
                            route_meta_t[Int64(1 + self.max_pairs) + Int64(g_idx)]
                        )
                        if tid < Int32(16):
                            if tid < g_cnt:
                                p_val = Int32(
                                    route_meta_t[
                                        Int64(1 + 2 * self.max_pairs)
                                        + Int64(g_idx) * Int64(self.max_group_rows)
                                        + Int64(tid)
                                    ]
                                )
                                st_shared_u32(
                                    pair_ids_smem + (tid << Int32(2)), p_val.to(Uint32)
                                )
                                st_shared_u32(
                                    tok_ids_smem + (tid << Int32(2)),
                                    (p_val // Int32(self.top_k)).to(Uint32),
                                )
                            else:
                                st_shared_u32(
                                    tok_ids_smem + (tid << Int32(2)), Uint32(0xFFFFFFFF)
                                )
                        cute.arch.sync_threads()

                    if expert_g >= Int32(0) and g_cnt > Int32(0):
                        if const_expr(self.is_small_m):
                            self._run_bvt_fc1_smallm_task(
                                _sptr(work_ptr, Uint8, layout.bvt_a_fp8_off),
                                _sptr(work_ptr, Uint8, layout.bvt_a_sf_off),
                                load_arg_ptr(args_ptr, BVT_ARG_W1_CODES, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_W1_OFFSETS, Int64, 8),
                                load_arg_ptr(args_ptr, BVT_ARG_W1_RATES, Uint8, 1),
                                load_arg_ptr(args_ptr, BVT_ARG_W1_SCALES, Uint16, 2),
                                _sptr(work_ptr, Uint8, layout.moe_inter_fp8_off),
                                _sptr(work_ptr, Uint8, layout.moe_inter_sf_off),
                                _sptr(work_ptr, Float32, layout.fc1_splitk_off),
                                _sptr(scratch_ptr, Int32, layout.fc1_splitk_flags_off),
                                smem_base,
                                s_lut,
                                smem_flag,
                                expert_g,
                                nt_tile,
                                k_sp,
                                eff_fc1_sk,
                                base_task,
                                g_cnt,
                                rows,
                                pair_ids_smem,
                                tok_ids_smem,
                                tid,
                            )
                        else:
                            self._run_bvt_fc1_midm_task(
                                _sptr(work_ptr, Uint8, layout.bvt_a_fp8_off),
                                _sptr(work_ptr, Uint8, layout.bvt_a_sf_off),
                                load_arg_ptr(args_ptr, BVT_ARG_W1_CODES, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_W1_OFFSETS, Int64, 8),
                                load_arg_ptr(args_ptr, BVT_ARG_W1_RATES, Uint8, 1),
                                load_arg_ptr(args_ptr, BVT_ARG_W1_SCALES, Uint16, 2),
                                _sptr(work_ptr, Uint8, layout.moe_inter_fp8_off),
                                _sptr(work_ptr, Uint8, layout.moe_inter_sf_off),
                                smem_base,
                                s_lut,
                                smem_flag,
                                expert_g,
                                nt_tile,
                                g_cnt,
                                pair_ids_smem,
                                tok_ids_smem,
                                tid,
                            )
                        if smem_flag[0] != Int32(0):
                            if tid == Int32(0):
                                ec_addr = (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.fc1_exp_cnt_off)
                                ) + Int64(g_idx) * Int64(128)
                                prev_e = _atomic_add_acq_rel_gpu_i32(ec_addr, Int32(1))
                                if prev_e == fc1_n_tiles - Int32(1):
                                    _st_relaxed_gpu_i32(ec_addr, Int32(0))
                                    st_global_release_i32(
                                        (
                                            Int64(scratch_ptr.toint())
                                            + Int64(layout.fc1_exp_sense_off)
                                        )
                                        + Int64(g_idx) * Int64(128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                    else:
                        if tid == Int32(0) and k_sp == Int32(0):
                            ec_addr = (
                                Int64(scratch_ptr.toint())
                                + Int64(layout.fc1_exp_cnt_off)
                            ) + Int64(g_idx) * Int64(128)
                            prev_e = _atomic_add_acq_rel_gpu_i32(ec_addr, Int32(1))
                            if prev_e == fc1_n_tiles - Int32(1):
                                _st_relaxed_gpu_i32(ec_addr, Int32(0))
                                st_global_release_i32(
                                    (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fc1_exp_sense_off)
                                    )
                                    + Int64(g_idx) * Int64(128),
                                    (smem_flag[8] + Int32(1)),
                                )

                if wave0_cnt >= total_p3_tasks:
                    p3_i = total_p3_tasks
                else:
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        smem_flag[3] = wave0_cnt + _atomic_add_relaxed_gpu_i32(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.ffn_dag_ctrl_off + 5 * 128),
                            Int32(1),
                        )
                    cute.arch.sync_threads()
                    p3_i = smem_flag[3]

        # =====================================================================
        # PHASE 4 (Zero-Barrier Per-Expert Tile-Major BVT FC2 || Overlapped Tile MLP-AR!):
        # =====================================================================
        w1_lut_p = load_arg_ptr(args_ptr, BVT_ARG_LUT_U16, Uint16, 16)
        w2_lut_p = load_arg_ptr(args_ptr, BVT_ARG_W2_LUT_U16, Uint16, 16)
        if Int64(w2_lut_p.toint()) != Int64(w1_lut_p.toint()):
            cute.arch.sync_threads()
            bvt_load_codebook_smem_v4_n(
                s_lut,
                w2_lut_p,
                Int32(0),
                tid,
                128 if const_expr(self.is_small_m) else 256,
                self.lut_entries,
            )
            cute.arch.sync_threads()
        grid_ctas = smem_flag[15]
        num_groups_p4 = smem_flag[10]
        use_p3_sh_down_p4 = smem_flag[11] != Int32(0)
        use_reg_rt_p4 = (
            cutlass.Boolean(True)
            if const_expr(self.use_register_dispatch)
            else ((rows <= Int32(8)) and ((rows * Int32(self.top_k)) <= Int32(64)))
        )
        inline_mlp_cap = Int32(self.num_tiles * 4)
        inline_mlp_ar = (
            (num_groups_p4 > Int32(0))
            and (grid_ctas >= Int32(self.num_tiles * 2))
            and (inline_mlp_cap * num_groups_p4 <= grid_ctas)
            and (rows <= Int32(8))
            if const_expr(self.is_small_m)
            else cutlass.Boolean(False)
        )
        p4_sub = Int32(2)
        if inline_mlp_ar:
            if Int32(self.num_tiles * 4) * num_groups_p4 <= grid_ctas:
                p4_sub = Int32(4)

        sh_down_tasks = (
            Int32(0)
            if use_p3_sh_down_p4
            else (
                Int32(self.num_tiles * 4)
                if const_expr(self.has_shared_expert)
                else Int32(0)
            )
        )
        sh_tile_arr = (
            Int32(0)
            if use_p3_sh_down_p4
            else (Int32(4) if const_expr(self.has_shared_expert) else Int32(0))
        )

        use_inline_recv_p4 = (
            (not inline_mlp_ar)
            and (rows <= Int32(4))
            and (grid_ctas >= Int32(self.num_tiles * 2))
        )
        use_drain_recv = (
            (not inline_mlp_ar)
            and (not use_inline_recv_p4)
            and (grid_ctas >= Int32(self.num_tiles))
        )
        k_recv_p4 = Int32(1)
        if use_drain_recv:
            if const_expr(self.is_small_m):
                if rows > Int32(8) and grid_ctas >= Int32(self.num_tiles * 4):
                    k_recv_p4 = Int32(4)
                elif rows > Int32(4) and grid_ctas >= Int32(self.num_tiles * 2):
                    k_recv_p4 = Int32(2)
            else:
                if rows > Int32(48) and grid_ctas >= Int32(self.num_tiles * 8):
                    k_recv_p4 = Int32(8)
                elif rows > Int32(32) and grid_ctas >= Int32(self.num_tiles * 6):
                    k_recv_p4 = Int32(6)
                elif rows > Int32(16) and grid_ctas >= Int32(self.num_tiles * 4):
                    k_recv_p4 = Int32(4)
                elif rows > Int32(8) and grid_ctas >= Int32(self.num_tiles * 2):
                    k_recv_p4 = Int32(2)
        recv_ctas_p4 = (
            (Int32(self.num_tiles) * k_recv_p4) if use_drain_recv else Int32(0)
        )
        use_p4_overlapped_drain = use_drain_recv and const_expr(self.num_tiles <= 96)
        can_peel_p4 = use_p4_overlapped_drain and (
            grid_ctas >= recv_ctas_p4 + Int32(32)
        )
        fuse_end_norm = inline_mlp_ar or use_inline_recv_p4 or use_p4_overlapped_drain

        do_fused_end = cutlass.Boolean(False)

        if const_expr(self.is_small_m):
            if inline_mlp_ar:
                total_fc2_t = Int32(self.num_tiles) * num_groups_p4 * p4_sub
                total_p4_t = sh_down_tasks + total_fc2_t
                tile_arr_target = num_groups_p4 * p4_sub + sh_tile_arr
                tasks_per_tile = num_groups_p4 * p4_sub
                use_static_p4 = total_p4_t <= grid_ctas
                p4_t = cta
                while p4_t < total_p4_t:
                    tile_t = Int32(0)
                    if const_expr(self.has_shared_expert) and p4_t >= total_fc2_t:
                        sh_i = p4_t - total_fc2_t
                        tile_t = sh_i >> Int32(2)
                        if tid == Int32(0):
                            _spin_wait_eq_i32_bvt(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                        cute.arch.sync_threads()
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_down_n64_mxfp8_cta(
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                smem_base,
                                tile_t,
                                sh_i & Int32(3),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                num_warps=self.num_warps,
                                max_tokens=self.max_tokens,
                                n_sub_blocks=4,
                                do_fence=False,
                            )
                        else:
                            _shared_expert_down_n64_cta(
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                smem_partials,
                                tile_t,
                                sh_i & Int32(3),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                num_warps=self.num_warps,
                                n_sub_blocks=4,
                                mt_group=2,
                                do_fence=False,
                            )
                    else:
                        fc2_i = p4_t
                        tile_t = fc2_i // tasks_per_tile
                        rem_t = fc2_i % tasks_per_tile
                        g_idx = rem_t // p4_sub
                        sub_i = rem_t % p4_sub
                        if tid == Int32(0):
                            _spin_wait_eq_i32_bvt(
                                (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.fc1_exp_sense_off)
                                )
                                + Int64(g_idx) * Int64(128),
                                (smem_flag[8] + Int32(1)),
                            )
                        cute.arch.sync_threads()

                        expert_g = Int32(-1)
                        g_cnt = Int32(0)
                        if use_reg_rt_p4:
                            expert_g = ld_shared_u32(
                                reg_eid_smem + (g_idx << Int32(2))
                            ).to(Int32)
                            pmask_lo = ld_shared_u32(
                                reg_mask_smem + (g_idx << Int32(2))
                            )
                            pmask_hi = ld_shared_u32(
                                reg_mask_hi_smem + (g_idx << Int32(2))
                            )
                            if tid == Int32(0):
                                cnt_l = Int32(0)
                                mlo = pmask_lo
                                while mlo != Uint32(0):
                                    b = _ctz_u32(mlo)
                                    mlo = mlo & (mlo - Uint32(1))
                                    if cnt_l < Int32(self.max_group_rows):
                                        st_shared_u32(
                                            pair_ids_smem + (cnt_l << Int32(2)),
                                            b.to(Uint32),
                                        )
                                        cnt_l += Int32(1)
                                mhi = pmask_hi
                                while mhi != Uint32(0):
                                    b = _ctz_u32(mhi) + Int32(32)
                                    mhi = mhi & (mhi - Uint32(1))
                                    if cnt_l < Int32(self.max_group_rows):
                                        st_shared_u32(
                                            pair_ids_smem + (cnt_l << Int32(2)),
                                            b.to(Uint32),
                                        )
                                        cnt_l += Int32(1)
                                smem_flag[2] = cnt_l
                            cute.arch.sync_threads()
                            g_cnt = smem_flag[2]
                        else:
                            expert_g = Int32(route_meta_t[Int64(1) + Int64(g_idx)])
                            g_cnt = Int32(
                                route_meta_t[Int64(1 + self.max_pairs) + Int64(g_idx)]
                            )
                            if tid < g_cnt:
                                p_val = Int32(
                                    route_meta_t[
                                        Int64(1 + 2 * self.max_pairs)
                                        + Int64(g_idx) * Int64(self.max_group_rows)
                                        + Int64(tid)
                                    ]
                                )
                                st_shared_u32(
                                    pair_ids_smem + (tid << Int32(2)), p_val.to(Uint32)
                                )
                            cute.arch.sync_threads()

                        if expert_g >= Int32(0) and g_cnt > Int32(0):
                            self._run_bvt_fc2_smallm_task(
                                _sptr(work_ptr, Uint8, layout.moe_inter_fp8_off),
                                _sptr(work_ptr, Uint8, layout.moe_inter_sf_off),
                                load_arg_ptr(args_ptr, BVT_ARG_W2_CODES, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_W2_OFFSETS, Int64, 8),
                                load_arg_ptr(args_ptr, BVT_ARG_W2_RATES, Uint8, 1),
                                load_arg_ptr(args_ptr, BVT_ARG_W2_SCALES, Uint16, 2),
                                _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                                smem_base,
                                s_lut,
                                expert_g,
                                tile_t,
                                sub_i,
                                p4_sub,
                                g_cnt,
                                rows,
                                pair_ids_smem,
                                tid,
                            )
                        cute.arch.sync_threads()

                    if tid == Int32(0):
                        a_addr = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.fc2_tile_arrive_off)
                        ) + Int64(tile_t) * Int64(128)
                        prev = _atomic_add_acq_rel_gpu_i32(a_addr, Int32(1))
                        if prev == tile_arr_target - Int32(1):
                            _st_relaxed_gpu_i32(a_addr, Int32(0))
                            smem_flag[0] = Int32(1)
                        else:
                            smem_flag[0] = Int32(0)
                    cute.arch.sync_threads()

                    if smem_flag[0] != Int32(0):
                        if use_p3_sh_down_p4 or self.run_ffn_fn:
                            if tid == Int32(0):
                                if use_p3_sh_down_p4:
                                    _spin_wait_eq_i32_bvt(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                                if const_expr(self.run_ffn_fn):
                                    _spin_wait_eq_i32_bvt(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                            cute.arch.sync_threads()
                        gen_p4_i = smem_flag[9].to(Uint32)
                        ep_mlp_i = (
                            gen_p4_i
                            if const_expr(self.ffn_only)
                            else (gen_p4_i + Uint32(1))
                        )
                        slot_table_mlp_i, bank_off_mlp_i = tile_ar_slot_and_bank_offset(
                            load_arg_ptr(args_ptr, BVT_ARG_PEER_PTRS, Int64, 8),
                            ep_mlp_i,
                            load_arg_i64(args_ptr, BVT_ARG_BANK_STRIDE_PACKS),
                            slot_mode,
                            self.num_banks,
                        )
                        ry0, ry1, ry2, ry3 = self._combine_push_recv_mhc_mlp_tile(
                            _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                            _sptr(work_ptr, BFloat16, layout.shared_out_off),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            (
                                load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16)
                                if const_expr(self.ffn_only)
                                else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                            ),
                            load_arg_ptr(args_ptr, BVT_ARG_RESID_OUT, BFloat16),
                            _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(work_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, BVT_ARG_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, BVT_ARG_HEAD_HIDDEN, BFloat16),
                            _flat(
                                _sptr(work_ptr, Float32, layout.ffn_post_off)
                                if const_expr(self.run_ffn_fn)
                                else load_arg_ptr(
                                    args_ptr, BVT_ARG_FFN_POST_IN, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                _sptr(work_ptr, Float32, layout.ffn_comb_off)
                                if const_expr(self.run_ffn_fn)
                                else load_arg_ptr(
                                    args_ptr, BVT_ARG_FFN_COMB_IN, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                load_arg_ptr(
                                    args_ptr, BVT_ARG_NEXT_PRE_MIX, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                load_arg_ptr(args_ptr, BVT_ARG_TOKEN_SCALE, Float32, 4),
                                20,
                            ),
                            slot_table_mlp_i,
                            load_arg_i64(args_ptr, BVT_ARG_REGION_PACKS) * Int64(16),
                            load_arg_i64(args_ptr, BVT_ARG_SHARD_PACKS),
                            bank_off_mlp_i,
                            load_arg_i64(args_ptr, BVT_ARG_AG_OFF_PACKS),
                            tile_t,
                            tid,
                            rows,
                            rank,
                            store_y_pre=False,
                            stage_y_smem=True,
                            smem_base=smem_base,
                        )
                        if tid == Int32(0):
                            smem_flag[6] = tile_t
                        cute.arch.sync_threads()
                        do_fused_end = cutlass.Boolean(True)
                        # Exit loop immediately so EXACTLY 20 distinct CTAs own end_tile_t = 0..19!
                        p4_t = total_p4_t
                    else:
                        if use_static_p4:
                            p4_t = total_p4_t
                        else:
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                smem_flag[4] = grid_ctas + _atomic_add_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                                    Int32(1),
                                )
                            cute.arch.sync_threads()
                            p4_t = smem_flag[4]

        if not inline_mlp_ar:
            use_p4_n256 = (
                cutlass.Boolean(True)
                if const_expr(not self.is_small_m)
                else (rows > Int32(8))
            )
            batches_per_half = num_groups_p4 if num_groups_p4 > Int32(0) else Int32(0)
            batches_per_tile = (
                batches_per_half if use_p4_n256 else (Int32(2) * batches_per_half)
            )
            total_fc2_batches = Int32(self.num_tiles) * batches_per_tile
            total_p4_batches = sh_down_tasks + total_fc2_batches
            tile_arrive_target = (
                num_groups_p4 if use_p4_n256 else (Int32(2) * num_groups_p4)
            ) + sh_tile_arr

            # Edge case: total_p4_batches == 0 (all tokens invalid & ShDown absent or already done in P2/P3!).
            if total_p4_batches == Int32(0):
                if use_p3_sh_down_p4 or (use_inline_recv_p4 and self.run_ffn_fn):
                    if tid == Int32(0):
                        if use_p3_sh_down_p4:
                            _spin_wait_eq_i32_bvt(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                        if use_inline_recv_p4 and const_expr(self.run_ffn_fn):
                            _spin_wait_eq_i32_bvt(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                    cute.arch.sync_threads()
                gen_p4_z = smem_flag[9].to(Uint32)
                ep_mlp_z = (
                    gen_p4_z if const_expr(self.ffn_only) else (gen_p4_z + Uint32(1))
                )
                slot_table_mlp_z, bank_off_mlp_z = tile_ar_slot_and_bank_offset(
                    load_arg_ptr(args_ptr, BVT_ARG_PEER_PTRS, Int64, 8),
                    ep_mlp_z,
                    load_arg_i64(args_ptr, BVT_ARG_BANK_STRIDE_PACKS),
                    slot_mode,
                    self.num_banks,
                )
                if use_inline_recv_p4:
                    if cta < Int32(self.num_tiles):
                        self._combine_push_recv_mhc_mlp_tile(
                            _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                            _sptr(work_ptr, BFloat16, layout.shared_out_off),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            (
                                load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16)
                                if const_expr(self.ffn_only)
                                else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                            ),
                            load_arg_ptr(args_ptr, BVT_ARG_RESID_OUT, BFloat16),
                            _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(work_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, BVT_ARG_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, BVT_ARG_HEAD_HIDDEN, BFloat16),
                            _flat(
                                _sptr(work_ptr, Float32, layout.ffn_post_off)
                                if const_expr(self.run_ffn_fn)
                                else load_arg_ptr(
                                    args_ptr, BVT_ARG_FFN_POST_IN, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                _sptr(work_ptr, Float32, layout.ffn_comb_off)
                                if const_expr(self.run_ffn_fn)
                                else load_arg_ptr(
                                    args_ptr, BVT_ARG_FFN_COMB_IN, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                load_arg_ptr(
                                    args_ptr, BVT_ARG_NEXT_PRE_MIX, Float32, 4
                                ),
                                24,
                            ),
                            _flat(
                                load_arg_ptr(args_ptr, BVT_ARG_TOKEN_SCALE, Float32, 4),
                                20,
                            ),
                            slot_table_mlp_z,
                            load_arg_i64(args_ptr, BVT_ARG_REGION_PACKS) * Int64(16),
                            load_arg_i64(args_ptr, BVT_ARG_SHARD_PACKS),
                            bank_off_mlp_z,
                            load_arg_i64(args_ptr, BVT_ARG_AG_OFF_PACKS),
                            cta,
                            tid,
                            rows,
                            rank,
                            store_y_pre=False,
                            stage_y_smem=True,
                            smem_base=smem_base,
                        )
                        if tid == Int32(0):
                            smem_flag[6] = cta
                        cute.arch.sync_threads()
                        do_fused_end = cutlass.Boolean(True)
                elif not use_p4_overlapped_drain:
                    t_z = cta
                    while t_z < Int32(self.num_tiles):
                        self._combine_and_push_mlp_tile(
                            _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                            _sptr(work_ptr, BFloat16, layout.shared_out_off),
                            _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            _sptr(work_ptr, BFloat16, layout.mlp_local_off),
                            slot_table_mlp_z,
                            load_arg_i64(args_ptr, BVT_ARG_REGION_PACKS) * Int64(16),
                            load_arg_i64(args_ptr, BVT_ARG_SHARD_PACKS),
                            bank_off_mlp_z,
                            t_z,
                            tid,
                            rows,
                            rank,
                        )
                        cute.arch.sync_threads()
                        fence_acq_rel_gpu()
                        cute.arch.sync_threads()
                        if use_drain_recv and tid == Int32(0):
                            st_global_release_i32(
                                (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.mlp_tile_pushed_off)
                                )
                                + Int64(t_z) * Int64(128),
                                (smem_flag[8] + Int32(1)),
                            )
                        t_z += grid_ctas

            my_rt_p4 = Int32(-1)
            if total_p4_batches > Int32(0):
                # Lock-free static Wave-0 dispatch across all grid_ctas (0 atomic contention on wave 0!).
                p4_t = cta
                while p4_t < total_p4_batches:
                    tile_t = Int32(0)
                    b_cnt = Int32(1)
                    if const_expr(self.has_shared_expert) and p4_t < sh_down_tasks:
                        tile_t = p4_t >> Int32(2)
                        if tid == Int32(0):
                            _spin_wait_eq_i32_bvt(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 1 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                        cute.arch.sync_threads()
                        if const_expr(self.is_small_m):
                            if const_expr(self.use_mxfp8_sh_down):
                                _shared_expert_down_n64_mxfp8_cta(
                                    _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                    load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_W, Uint8),
                                    load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                    smem_base,
                                    tile_t,
                                    p4_t & Int32(3),
                                    tid,
                                    rows,
                                    hidden_size=self.hidden_size,
                                    shared_inter=self.shared_inter,
                                    num_warps=self.num_warps,
                                    max_tokens=self.max_tokens,
                                    n_sub_blocks=4,
                                    do_fence=False,
                                )
                            else:
                                _shared_expert_down_n64_cta(
                                    _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                    load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_W, Uint8),
                                    load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_S, Uint8),
                                    _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                    smem_partials,
                                    tile_t,
                                    p4_t & Int32(3),
                                    tid,
                                    rows,
                                    hidden_size=self.hidden_size,
                                    shared_inter=self.shared_inter,
                                    num_warps=self.num_warps,
                                    n_sub_blocks=4,
                                    mt_group=2,
                                    do_fence=False,
                                )
                        else:
                            _shared_expert_down_midm_smem_cta(
                                _sptr(work_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, BVT_ARG_SH_DOWN_S, Uint8),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                smem_base,
                                tile_t,
                                p4_t & Int32(3),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                use_mxfp8_mma=self.use_mxfp8_sh_down,
                                prequant_mxfp8_in=self.use_mxfp8_sh_down,
                                max_tokens=self.max_tokens,
                            )
                            cute.arch.sync_threads()
                    else:
                        # Tile-outer, expert-inner: overlaps 19/20ths of MLP-AR behind FC2!
                        fc2_i = p4_t - sh_down_tasks
                        tile_t = fc2_i // batches_per_tile
                        rem_t = fc2_i % batches_per_tile
                        b_idx = rem_t if use_p4_n256 else (rem_t >> Int32(1))
                        sub_n128 = Int32(0) if use_p4_n256 else (rem_t & Int32(1))
                        g_start = b_idx
                        g_end = cutlass.min(b_idx + Int32(1), num_groups_p4)
                        b_cnt = g_end - g_start
                        g_idx = g_start
                        while g_idx < g_end:
                            if tid == Int32(0):
                                _spin_wait_eq_i32_bvt(
                                    (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fc1_exp_sense_off)
                                    )
                                    + Int64(g_idx) * Int64(128),
                                    (smem_flag[8] + Int32(1)),
                                )
                            cute.arch.sync_threads()

                            expert_g = Int32(-1)
                            g_cnt = Int32(0)
                            if use_reg_rt_p4:
                                expert_g = ld_shared_u32(
                                    reg_eid_smem + (g_idx << Int32(2))
                                ).to(Int32)
                                pmask_lo = ld_shared_u32(
                                    reg_mask_smem + (g_idx << Int32(2))
                                )
                                pmask_hi = ld_shared_u32(
                                    reg_mask_hi_smem + (g_idx << Int32(2))
                                )
                                if tid == Int32(0):
                                    cnt_l = Int32(0)
                                    mlo = pmask_lo
                                    while mlo != Uint32(0):
                                        b = _ctz_u32(mlo)
                                        mlo = mlo & (mlo - Uint32(1))
                                        if cnt_l < Int32(self.max_group_rows):
                                            st_shared_u32(
                                                pair_ids_smem + (cnt_l << Int32(2)),
                                                b.to(Uint32),
                                            )
                                            cnt_l += Int32(1)
                                    mhi = pmask_hi
                                    while mhi != Uint32(0):
                                        b = _ctz_u32(mhi) + Int32(32)
                                        mhi = mhi & (mhi - Uint32(1))
                                        if cnt_l < Int32(self.max_group_rows):
                                            st_shared_u32(
                                                pair_ids_smem + (cnt_l << Int32(2)),
                                                b.to(Uint32),
                                            )
                                            cnt_l += Int32(1)
                                    smem_flag[2] = cnt_l
                                cute.arch.sync_threads()
                                g_cnt = smem_flag[2]
                            else:
                                expert_g = Int32(route_meta_t[Int64(1) + Int64(g_idx)])
                                g_cnt = Int32(
                                    route_meta_t[
                                        Int64(1 + self.max_pairs) + Int64(g_idx)
                                    ]
                                )
                                if tid < g_cnt:
                                    p_val = Int32(
                                        route_meta_t[
                                            Int64(1 + 2 * self.max_pairs)
                                            + Int64(g_idx) * Int64(self.max_group_rows)
                                            + Int64(tid)
                                        ]
                                    )
                                    st_shared_u32(
                                        pair_ids_smem + (tid << Int32(2)),
                                        p_val.to(Uint32),
                                    )
                                cute.arch.sync_threads()

                            if expert_g >= Int32(0) and g_cnt > Int32(0):
                                if const_expr(self.is_small_m):
                                    self._run_bvt_fc2_smallm_task(
                                        _sptr(
                                            work_ptr, Uint8, layout.moe_inter_fp8_off
                                        ),
                                        _sptr(work_ptr, Uint8, layout.moe_inter_sf_off),
                                        load_arg_ptr(args_ptr, BVT_ARG_W2_CODES, Uint8),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_W2_OFFSETS, Int64, 8
                                        ),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_W2_RATES, Uint8, 1
                                        ),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_W2_SCALES, Uint16, 2
                                        ),
                                        _sptr(
                                            work_ptr, BFloat16, layout.fc2_routes_off
                                        ),
                                        smem_base,
                                        s_lut,
                                        expert_g,
                                        tile_t,
                                        sub_n128,
                                        Int32(1) if use_p4_n256 else Int32(2),
                                        g_cnt,
                                        rows,
                                        pair_ids_smem,
                                        tid,
                                    )
                                else:
                                    self._run_bvt_fc2_midm_task(
                                        _sptr(
                                            work_ptr, Uint8, layout.moe_inter_fp8_off
                                        ),
                                        _sptr(work_ptr, Uint8, layout.moe_inter_sf_off),
                                        load_arg_ptr(args_ptr, BVT_ARG_W2_CODES, Uint8),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_W2_OFFSETS, Int64, 8
                                        ),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_W2_RATES, Uint8, 1
                                        ),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_W2_SCALES, Uint16, 2
                                        ),
                                        _sptr(
                                            work_ptr, BFloat16, layout.fc2_routes_off
                                        ),
                                        smem_base,
                                        s_lut,
                                        expert_g,
                                        tile_t,
                                        g_cnt,
                                        pair_ids_smem,
                                        tid,
                                    )
                            g_idx += Int32(1)
                            if g_idx < g_end:
                                cute.arch.sync_threads()

                        cute.arch.sync_threads()

                    if tid == Int32(0):
                        a_addr = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.fc2_tile_arrive_off)
                        ) + Int64(tile_t) * Int64(128)
                        prev = _atomic_add_acq_rel_gpu_i32(a_addr, b_cnt)
                        smem_flag[5] = Int32(-1)
                        if prev + b_cnt == tile_arrive_target:
                            _st_relaxed_gpu_i32(a_addr, Int32(0))
                            if use_p4_overlapped_drain:
                                r_idx = _atomic_add_relaxed_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 11 * 128),
                                    Int32(1),
                                )
                                ep24 = (
                                    (smem_flag[8] + Int32(1))
                                    & Int32(_READY_TILE_EPOCH_MASK)
                                ) | Int32(_READY_TILE_EPOCH_TAG)
                                st_global_release_i32(
                                    (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 13 * 128)
                                    )
                                    + Int64(r_idx) * Int64(4),
                                    (ep24 << Int32(8)) | tile_t,
                                )
                                _atomic_add_release_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128),
                                    Int32(1),
                                )
                                if can_peel_p4:
                                    # Tile-finishing CTA immediately owns sub_p4=0 (zero overshoot, zero spin!).
                                    smem_flag[5] = r_idx * k_recv_p4
                                smem_flag[0] = Int32(0)
                            else:
                                smem_flag[0] = Int32(1)
                        else:
                            smem_flag[0] = Int32(0)
                        if smem_flag[0] == Int32(0) and smem_flag[5] < Int32(0):
                            if can_peel_p4 and (k_recv_p4 > Int32(1)):
                                n_ready = _ld_global_cg_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 12 * 128)
                                )
                                if n_ready > Int32(0):
                                    s_probe = n_ready - Int32(1)
                                    h_addr = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.mlp_tile_pushed_off)
                                        + Int64(s_probe) * Int64(128)
                                    )
                                    if _ld_global_cg_i32(h_addr) < (
                                        k_recv_p4 - Int32(1)
                                    ):
                                        h_got = _atomic_add_relaxed_gpu_i32(
                                            h_addr, Int32(1)
                                        )
                                        if h_got < (k_recv_p4 - Int32(1)):
                                            smem_flag[5] = (
                                                s_probe * k_recv_p4 + Int32(1) + h_got
                                            )
                            if smem_flag[5] < Int32(0):
                                if total_p4_batches > grid_ctas:
                                    smem_flag[4] = (
                                        grid_ctas
                                        + _atomic_add_relaxed_gpu_i32(
                                            Int64(scratch_ptr.toint())
                                            + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                                            Int32(1),
                                        )
                                    )
                    cute.arch.sync_threads()
                    did_win_inline_p4 = cutlass.Boolean(False)
                    if smem_flag[5] >= Int32(0):
                        my_rt_p4 = smem_flag[5]
                        did_win_inline_p4 = cutlass.Boolean(True)
                    elif smem_flag[0] != Int32(0):
                        if use_p3_sh_down_p4 or (
                            use_inline_recv_p4 and self.run_ffn_fn
                        ):
                            if tid == Int32(0):
                                if use_p3_sh_down_p4:
                                    _spin_wait_eq_i32_bvt(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                                if use_inline_recv_p4 and const_expr(self.run_ffn_fn):
                                    _spin_wait_eq_i32_bvt(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                            cute.arch.sync_threads()
                        gen_p4_c = smem_flag[9].to(Uint32)
                        ep_mlp_c = (
                            gen_p4_c
                            if const_expr(self.ffn_only)
                            else (gen_p4_c + Uint32(1))
                        )
                        slot_table_mlp_c, bank_off_mlp_c = tile_ar_slot_and_bank_offset(
                            load_arg_ptr(args_ptr, BVT_ARG_PEER_PTRS, Int64, 8),
                            ep_mlp_c,
                            load_arg_i64(args_ptr, BVT_ARG_BANK_STRIDE_PACKS),
                            slot_mode,
                            self.num_banks,
                        )
                        if use_inline_recv_p4:
                            self._combine_push_recv_mhc_mlp_tile(
                                _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.topk_weights_off),
                                    24,
                                ),
                                (
                                    load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16)
                                    if const_expr(self.ffn_only)
                                    else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                                ),
                                load_arg_ptr(args_ptr, BVT_ARG_RESID_OUT, BFloat16),
                                _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                _sptr(work_ptr, Float32, layout.tile_sq_off),
                                load_arg_ptr(args_ptr, BVT_ARG_STREAM_MEAN, BFloat16),
                                load_arg_ptr(args_ptr, BVT_ARG_HEAD_HIDDEN, BFloat16),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.ffn_post_off)
                                    if const_expr(self.run_ffn_fn)
                                    else load_arg_ptr(
                                        args_ptr, BVT_ARG_FFN_POST_IN, Float32, 4
                                    ),
                                    24,
                                ),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.ffn_comb_off)
                                    if const_expr(self.run_ffn_fn)
                                    else load_arg_ptr(
                                        args_ptr, BVT_ARG_FFN_COMB_IN, Float32, 4
                                    ),
                                    24,
                                ),
                                _flat(
                                    load_arg_ptr(
                                        args_ptr, BVT_ARG_NEXT_PRE_MIX, Float32, 4
                                    ),
                                    24,
                                ),
                                _flat(
                                    load_arg_ptr(
                                        args_ptr, BVT_ARG_TOKEN_SCALE, Float32, 4
                                    ),
                                    20,
                                ),
                                slot_table_mlp_c,
                                load_arg_i64(args_ptr, BVT_ARG_REGION_PACKS)
                                * Int64(16),
                                load_arg_i64(args_ptr, BVT_ARG_SHARD_PACKS),
                                bank_off_mlp_c,
                                load_arg_i64(args_ptr, BVT_ARG_AG_OFF_PACKS),
                                tile_t,
                                tid,
                                rows,
                                rank,
                                store_y_pre=False,
                                stage_y_smem=True,
                                smem_base=smem_base,
                            )
                            if tid == Int32(0):
                                smem_flag[6] = tile_t
                            cute.arch.sync_threads()
                            do_fused_end = cutlass.Boolean(True)
                            did_win_inline_p4 = cutlass.Boolean(True)
                        else:
                            self._combine_and_push_mlp_tile(
                                _sptr(work_ptr, BFloat16, layout.fc2_routes_off),
                                _sptr(work_ptr, BFloat16, layout.shared_out_off),
                                _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24),
                                _flat(
                                    _sptr(work_ptr, Float32, layout.topk_weights_off),
                                    24,
                                ),
                                _sptr(work_ptr, BFloat16, layout.mlp_local_off),
                                slot_table_mlp_c,
                                load_arg_i64(args_ptr, BVT_ARG_REGION_PACKS)
                                * Int64(16),
                                load_arg_i64(args_ptr, BVT_ARG_SHARD_PACKS),
                                bank_off_mlp_c,
                                tile_t,
                                tid,
                                rows,
                                rank,
                            )
                            cute.arch.sync_threads()
                            if warp < rows:
                                fence_acq_rel_gpu()
                            cute.arch.sync_threads()
                            if use_drain_recv and tid == Int32(0):
                                st_global_release_i32(
                                    (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.mlp_tile_pushed_off)
                                    )
                                    + Int64(tile_t) * Int64(128),
                                    (smem_flag[8] + Int32(1)),
                                )

                    if did_win_inline_p4 or (total_p4_batches <= grid_ctas):
                        p4_t = total_p4_batches
                    elif smem_flag[0] != Int32(0):
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            smem_flag[4] = grid_ctas + _atomic_add_relaxed_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 6 * 128),
                                Int32(1),
                            )
                        cute.arch.sync_threads()
                        p4_t = smem_flag[4]
                    else:
                        p4_t = smem_flag[4]

            # Zero-HBM Parallel Overlapped Combine+Push+Recv+mHC+SMEM-EndNorm (zero-overshoot per-slot peel)!
            if use_p4_overlapped_drain:
                if my_rt_p4 < Int32(0):
                    if tid == Int32(0):
                        if can_peel_p4 and (total_p4_batches > Int32(0)):
                            found_rt = recv_ctas_p4
                            if k_recv_p4 > Int32(1):
                                s0_d = cta % Int32(self.num_tiles)
                                step_d = Int32(0)
                                while step_d < Int32(self.num_tiles):
                                    s_d = s0_d + step_d
                                    if s_d >= Int32(self.num_tiles):
                                        s_d -= Int32(self.num_tiles)
                                    h_addr_d = (
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.mlp_tile_pushed_off)
                                        + Int64(s_d) * Int64(128)
                                    )
                                    if _ld_global_cg_i32(h_addr_d) < (
                                        k_recv_p4 - Int32(1)
                                    ):
                                        h_got_d = _atomic_add_relaxed_gpu_i32(
                                            h_addr_d, Int32(1)
                                        )
                                        if h_got_d < (k_recv_p4 - Int32(1)):
                                            found_rt = (
                                                s_d * k_recv_p4 + Int32(1) + h_got_d
                                            )
                                            step_d = Int32(self.num_tiles)
                                    step_d += Int32(1)
                            smem_flag[5] = found_rt
                        else:
                            smem_flag[5] = _atomic_add_relaxed_gpu_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                                Int32(1),
                            )
                    cute.arch.sync_threads()
                    my_rt_p4 = smem_flag[5]
                if my_rt_p4 < recv_ctas_p4:
                    tile_slot = my_rt_p4 // k_recv_p4
                    sub_p4 = my_rt_p4 % k_recv_p4
                    tile_t = tile_slot
                    if total_p4_batches > Int32(0):
                        if tid == Int32(0):
                            ep24_w = (
                                (smem_flag[8] + Int32(1))
                                & Int32(_READY_TILE_EPOCH_MASK)
                            ) | Int32(_READY_TILE_EPOCH_TAG)
                            smem_flag[6] = _spin_wait_ready_tile_u32_bvt(
                                (
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 13 * 128)
                                )
                                + Int64(tile_slot) * Int64(4),
                                ep24_w,
                            )
                            if use_p3_sh_down_p4:
                                _spin_wait_eq_i32_bvt(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                        cute.arch.sync_threads()
                        tile_t = smem_flag[6]
                    else:
                        if use_p3_sh_down_p4:
                            if tid == Int32(0):
                                _spin_wait_eq_i32_bvt(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 9 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                            cute.arch.sync_threads()

                    gen_p4_s = smem_flag[9].to(Uint32)
                    ep_mlp_s = (
                        gen_p4_s
                        if const_expr(self.ffn_only)
                        else (gen_p4_s + Uint32(1))
                    )
                    shard_p4_s = load_arg_i64(args_ptr, BVT_ARG_SHARD_PACKS)
                    region_b_p4_s = load_arg_i64(
                        args_ptr, BVT_ARG_REGION_PACKS
                    ) * Int64(16)
                    ag_off_p4_s = load_arg_i64(args_ptr, BVT_ARG_AG_OFF_PACKS)
                    slot_table_mlp_s, bank_off_mlp_s = tile_ar_slot_and_bank_offset(
                        load_arg_ptr(args_ptr, BVT_ARG_PEER_PTRS, Int64, 8),
                        ep_mlp_s,
                        load_arg_i64(args_ptr, BVT_ARG_BANK_STRIDE_PACKS),
                        slot_mode,
                        self.num_banks,
                    )
                    eff_resid_mid_s = (
                        load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16)
                        if const_expr(self.ffn_only)
                        else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                    )
                    ffn_post_s = _flat(
                        _sptr(work_ptr, Float32, layout.ffn_post_off)
                        if const_expr(self.run_ffn_fn)
                        else load_arg_ptr(args_ptr, BVT_ARG_FFN_POST_IN, Float32, 4),
                        24,
                    )
                    ffn_comb_s = _flat(
                        _sptr(work_ptr, Float32, layout.ffn_comb_off)
                        if const_expr(self.run_ffn_fn)
                        else load_arg_ptr(args_ptr, BVT_ARG_FFN_COMB_IN, Float32, 4),
                        24,
                    )
                    ffn_pre_s = _flat(
                        load_arg_ptr(args_ptr, BVT_ARG_NEXT_PRE_MIX, Float32, 4), 24
                    )
                    topk_ids_s = _flat(_sptr(work_ptr, Int32, layout.topk_ids_off), 24)
                    topk_w_s = _flat(
                        _sptr(work_ptr, Float32, layout.topk_weights_off), 24
                    )
                    fc2_base_s = Int64(work_ptr.toint()) + Int64(layout.fc2_routes_off)
                    sh_base_s = Int64(work_ptr.toint()) + Int64(layout.shared_out_off)
                    row_packs = Int64(self.hidden_size // 8)
                    pack_in_row_s = tile_t * Int32(TILE_PACKS) + lane
                    r_stride_p4 = k_recv_p4 * Int32(self.num_warps)
                    n_r_iters_p4 = (rows + r_stride_p4 - Int32(1)) // r_stride_p4
                    smem_row_b_p4 = (
                        Int32(2048) if const_expr(self.is_small_m) else Int32(4096)
                    )
                    keep_p4_smem = n_r_iters_p4 <= Int32(2)
                    need_loc_p4 = (
                        True
                        if const_expr(
                            (self.world_size == 1) or (self.mlp_transport == "oneshot")
                        )
                        else ((tile_t % Int32(self.world_size)) == rank)
                    )

                    if keep_p4_smem:
                        if n_r_iters_p4 == Int32(1):
                            r0 = sub_p4 * Int32(self.num_warps) + warp
                            x0, x1, x2, x3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            if r0 < rows:
                                p0, p1, p2, p3 = self._combine_mlp_row_warp(
                                    fc2_base_s,
                                    sh_base_s,
                                    topk_ids_s,
                                    topk_w_s,
                                    r0,
                                    pack_in_row_s,
                                )
                                if const_expr(self.world_size > 1):
                                    pidx0 = Int64(r0) * row_packs + Int64(pack_in_row_s)
                                    if const_expr(self.mlp_transport == "oneshot"):
                                        tile_ar_push_pack_oneshot(
                                            slot_table_mlp_s,
                                            region_b_p4_s,
                                            shard_p4_s,
                                            bank_off_mlp_s,
                                            pidx0,
                                            p0,
                                            p1,
                                            p2,
                                            p3,
                                            rank,
                                            self.world_size,
                                        )
                                    else:
                                        tile_ar_push_pack_rs(
                                            slot_table_mlp_s,
                                            region_b_p4_s,
                                            shard_p4_s,
                                            bank_off_mlp_s,
                                            pidx0,
                                            tile_t,
                                            p0,
                                            p1,
                                            p2,
                                            p3,
                                            rank,
                                            self.world_size,
                                        )
                                x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                                    slot_table_mlp_s,
                                    region_b_p4_s,
                                    shard_p4_s,
                                    bank_off_mlp_s,
                                    ag_off_p4_s,
                                    r0,
                                    tile_t,
                                    lane,
                                    p0,
                                    p1,
                                    p2,
                                    p3,
                                    num_tiles=self.num_tiles,
                                    rank=rank,
                                    world_size=self.world_size,
                                    transport=self.mlp_transport,
                                    wire_mode=self.mlp_wire_mode,
                                )
                            if const_expr(self.run_ffn_fn):
                                if tid == Int32(0):
                                    _spin_wait_eq_i32_bvt(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                        (smem_flag[8] + Int32(1)),
                                    )
                                cute.arch.sync_threads()
                            if r0 < rows:
                                ry0, ry1, ry2, ry3 = mhc_post_update_contract_tile_warp(
                                    eff_resid_mid_s,
                                    load_arg_ptr(args_ptr, BVT_ARG_RESID_OUT, BFloat16),
                                    _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(work_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(
                                        args_ptr, BVT_ARG_STREAM_MEAN, BFloat16
                                    ),
                                    load_arg_ptr(
                                        args_ptr, BVT_ARG_HEAD_HIDDEN, BFloat16
                                    ),
                                    ffn_post_s,
                                    ffn_comb_s,
                                    ffn_pre_s,
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_TOKEN_SCALE, Float32, 4
                                        ),
                                        20,
                                    ),
                                    r0,
                                    tile_t,
                                    lane,
                                    x0,
                                    x1,
                                    x2,
                                    x3,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    epilogue_mode=self.epilogue_mode,
                                    write_stream_mean=self.write_stream_mean,
                                    has_token_scale=False,
                                    store_y_pre=False,
                                    use_mhc=self.use_mhc,
                                )
                                st_shared_v4_u32(
                                    smem_base + (tid << Int32(4)), ry0, ry1, ry2, ry3
                                )
                        else:
                            # Pipelined 2-pass (M=65..128): push BOTH passes before polling PCIe (1 RTT!).
                            r_it_p = Int32(0)
                            while r_it_p < n_r_iters_p4:
                                r_p = (
                                    r_it_p * r_stride_p4
                                    + sub_p4 * Int32(self.num_warps)
                                    + warp
                                )
                                if r_p < rows:
                                    p0, p1, p2, p3 = self._combine_mlp_row_warp(
                                        fc2_base_s,
                                        sh_base_s,
                                        topk_ids_s,
                                        topk_w_s,
                                        r_p,
                                        pack_in_row_s,
                                    )
                                    if const_expr(self.world_size > 1):
                                        pidx_p = Int64(r_p) * row_packs + Int64(
                                            pack_in_row_s
                                        )
                                        if const_expr(self.mlp_transport == "oneshot"):
                                            tile_ar_push_pack_oneshot(
                                                slot_table_mlp_s,
                                                region_b_p4_s,
                                                shard_p4_s,
                                                bank_off_mlp_s,
                                                pidx_p,
                                                p0,
                                                p1,
                                                p2,
                                                p3,
                                                rank,
                                                self.world_size,
                                            )
                                        else:
                                            tile_ar_push_pack_rs(
                                                slot_table_mlp_s,
                                                region_b_p4_s,
                                                shard_p4_s,
                                                bank_off_mlp_s,
                                                pidx_p,
                                                tile_t,
                                                p0,
                                                p1,
                                                p2,
                                                p3,
                                                rank,
                                                self.world_size,
                                            )
                                    if need_loc_p4:
                                        st_shared_v4_u32(
                                            smem_base
                                            + r_it_p * smem_row_b_p4
                                            + (tid << Int32(4)),
                                            p0,
                                            p1,
                                            p2,
                                            p3,
                                        )
                                r_it_p += Int32(1)
                            r_it_r = Int32(0)
                            while r_it_r < n_r_iters_p4:
                                r_r = (
                                    r_it_r * r_stride_p4
                                    + sub_p4 * Int32(self.num_warps)
                                    + warp
                                )
                                x0, x1, x2, x3 = (
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                                if r_r < rows:
                                    s0, s1, s2, s3 = (
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                        Uint32(0),
                                    )
                                    if need_loc_p4:
                                        s0, s1, s2, s3 = ld_shared_v4_u32(
                                            smem_base
                                            + r_it_r * smem_row_b_p4
                                            + (tid << Int32(4))
                                        )
                                    x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                                        slot_table_mlp_s,
                                        region_b_p4_s,
                                        shard_p4_s,
                                        bank_off_mlp_s,
                                        ag_off_p4_s,
                                        r_r,
                                        tile_t,
                                        lane,
                                        s0,
                                        s1,
                                        s2,
                                        s3,
                                        num_tiles=self.num_tiles,
                                        rank=rank,
                                        world_size=self.world_size,
                                        transport=self.mlp_transport,
                                        wire_mode=self.mlp_wire_mode,
                                    )
                                if r_it_r == Int32(0) and const_expr(self.run_ffn_fn):
                                    if tid == Int32(0):
                                        _spin_wait_eq_i32_bvt(
                                            Int64(scratch_ptr.toint())
                                            + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                            (smem_flag[8] + Int32(1)),
                                        )
                                    cute.arch.sync_threads()
                                if r_r < rows:
                                    ry0, ry1, ry2, ry3 = (
                                        mhc_post_update_contract_tile_warp(
                                            eff_resid_mid_s,
                                            load_arg_ptr(
                                                args_ptr, BVT_ARG_RESID_OUT, BFloat16
                                            ),
                                            _sptr(
                                                work_ptr,
                                                BFloat16,
                                                layout.y_pre_norm_off,
                                            ),
                                            _sptr(
                                                work_ptr, Float32, layout.tile_sq_off
                                            ),
                                            load_arg_ptr(
                                                args_ptr,
                                                BVT_ARG_STREAM_MEAN,
                                                BFloat16,
                                            ),
                                            load_arg_ptr(
                                                args_ptr,
                                                BVT_ARG_HEAD_HIDDEN,
                                                BFloat16,
                                            ),
                                            ffn_post_s,
                                            ffn_comb_s,
                                            ffn_pre_s,
                                            _flat(
                                                load_arg_ptr(
                                                    args_ptr,
                                                    BVT_ARG_TOKEN_SCALE,
                                                    Float32,
                                                    4,
                                                ),
                                                20,
                                            ),
                                            r_r,
                                            tile_t,
                                            lane,
                                            x0,
                                            x1,
                                            x2,
                                            x3,
                                            hidden_size=self.hidden_size,
                                            num_tiles=self.num_tiles,
                                            epilogue_mode=self.epilogue_mode,
                                            write_stream_mean=self.write_stream_mean,
                                            has_token_scale=False,
                                            store_y_pre=False,
                                            use_mhc=self.use_mhc,
                                        )
                                    )
                                    st_shared_v4_u32(
                                        smem_base
                                        + r_it_r * smem_row_b_p4
                                        + (tid << Int32(4)),
                                        ry0,
                                        ry1,
                                        ry2,
                                        ry3,
                                    )
                                r_it_r += Int32(1)
                    else:
                        if const_expr(self.run_ffn_fn):
                            if tid == Int32(0):
                                _spin_wait_eq_i32_bvt(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                    (smem_flag[8] + Int32(1)),
                                )
                            cute.arch.sync_threads()
                        r = sub_p4 * Int32(self.num_warps) + warp
                        while r < rows:
                            p0, p1, p2, p3 = self._combine_mlp_row_warp(
                                fc2_base_s,
                                sh_base_s,
                                topk_ids_s,
                                topk_w_s,
                                r,
                                pack_in_row_s,
                            )
                            if const_expr(self.world_size > 1):
                                pidx = Int64(r) * row_packs + Int64(pack_in_row_s)
                                if const_expr(self.mlp_transport == "oneshot"):
                                    tile_ar_push_pack_oneshot(
                                        slot_table_mlp_s,
                                        region_b_p4_s,
                                        shard_p4_s,
                                        bank_off_mlp_s,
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
                                        slot_table_mlp_s,
                                        region_b_p4_s,
                                        shard_p4_s,
                                        bank_off_mlp_s,
                                        pidx,
                                        tile_t,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        rank,
                                        self.world_size,
                                    )
                            x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                                slot_table_mlp_s,
                                region_b_p4_s,
                                shard_p4_s,
                                bank_off_mlp_s,
                                ag_off_p4_s,
                                r,
                                tile_t,
                                lane,
                                p0,
                                p1,
                                p2,
                                p3,
                                num_tiles=self.num_tiles,
                                rank=rank,
                                world_size=self.world_size,
                                transport=self.mlp_transport,
                                wire_mode=self.mlp_wire_mode,
                            )
                            mhc_post_update_contract_tile_warp(
                                eff_resid_mid_s,
                                load_arg_ptr(args_ptr, BVT_ARG_RESID_OUT, BFloat16),
                                _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                _sptr(work_ptr, Float32, layout.tile_sq_off),
                                load_arg_ptr(args_ptr, BVT_ARG_STREAM_MEAN, BFloat16),
                                load_arg_ptr(args_ptr, BVT_ARG_HEAD_HIDDEN, BFloat16),
                                ffn_post_s,
                                ffn_comb_s,
                                ffn_pre_s,
                                _flat(
                                    load_arg_ptr(
                                        args_ptr, BVT_ARG_TOKEN_SCALE, Float32, 4
                                    ),
                                    20,
                                ),
                                r,
                                tile_t,
                                lane,
                                x0,
                                x1,
                                x2,
                                x3,
                                hidden_size=self.hidden_size,
                                num_tiles=self.num_tiles,
                                epilogue_mode=self.epilogue_mode,
                                write_stream_mean=self.write_stream_mean,
                                has_token_scale=False,
                                store_y_pre=True,
                                use_mhc=self.use_mhc,
                            )
                            r += r_stride_p4

                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        ec_d = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.mlp_tile_pushed_off)
                        ) + Int64(self.num_tiles * 128)
                        es_d = ec_d + Int64(128)
                        prev_d = _atomic_add_acq_rel_gpu_i32(ec_d, Int32(1))
                        if prev_d == recv_ctas_p4 - Int32(1):
                            _st_relaxed_gpu_i32(ec_d, Int32(0))
                            if const_expr(self.world_size > 1):
                                _spin_wait_eq_i32_bvt(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.epoch_word_off)
                                    + Int64(256),
                                    smem_flag[8] + Int32(1),
                                )
                                tile_ar_advance_epoch_direct(
                                    load_arg_ptr(
                                        args_ptr, BVT_ARG_SIGNAL_PTRS, Int64, 8
                                    ),
                                    rank,
                                    smem_flag[9].to(Uint32),
                                    ar_delta,
                                    slot_mode,
                                )
                            st_global_release_i32(es_d, (smem_flag[8] + Int32(1)))
                        else:
                            _spin_wait_eq_i32_bvt(es_d, (smem_flag[8] + Int32(1)))
                    cute.arch.sync_threads()

                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                        emit_mxfp8_out = (
                            self.emit_next_mxfp8
                            and self.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                        )
                        if keep_p4_smem:
                            r_it_e = Int32(0)
                            while r_it_e < n_r_iters_p4:
                                r_end = (
                                    r_it_e * r_stride_p4
                                    + sub_p4 * Int32(self.num_warps)
                                    + warp
                                )
                                if r_end < rows:
                                    end_ry0, end_ry1, end_ry2, end_ry3 = (
                                        ld_shared_v4_u32(
                                            smem_base
                                            + r_it_e * smem_row_b_p4
                                            + (tid << Int32(4))
                                        )
                                    )
                                    rmsnorm_mxfp8_tile_warp(
                                        _sptr(
                                            work_ptr, BFloat16, layout.y_pre_norm_off
                                        ),
                                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_NEXT_NORM_W, norm_dt
                                        ),
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_NEXT_Y_NORM, BFloat16
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, BVT_ARG_NEXT_Y_FP8, Uint32
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr,
                                                BVT_ARG_NEXT_Y_SF_ROWS,
                                                Uint8,
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, BVT_ARG_NEXT_Y_SF_MMA, Uint8
                                            ),
                                            32,
                                        ),
                                        r_end,
                                        tile_t,
                                        lane,
                                        hidden_size=self.hidden_size,
                                        num_tiles=self.num_tiles,
                                        norm_eps=self.norm_eps,
                                        norm_is_bf16=self.norm_is_bf16,
                                        emit_mxfp8=emit_mxfp8_out,
                                        emit_scale_rows=emit_mxfp8_out,
                                        emit_scale_mma=emit_mxfp8_out,
                                        min_amax=1e-4 if emit_mxfp8_out else 0.0,
                                        use_reg_y=True,
                                        reg_y0=end_ry0,
                                        reg_y1=end_ry1,
                                        reg_y2=end_ry2,
                                        reg_y3=end_ry3,
                                    )
                                r_it_e += Int32(1)
                        else:
                            r_end = sub_p4 * Int32(self.num_warps) + warp
                            while r_end < rows:
                                rmsnorm_mxfp8_tile_warp(
                                    _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(work_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(
                                        args_ptr, BVT_ARG_NEXT_NORM_W, norm_dt
                                    ),
                                    load_arg_ptr(
                                        args_ptr, BVT_ARG_NEXT_Y_NORM, BFloat16
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_NEXT_Y_FP8, Uint32
                                        ),
                                        32,
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_NEXT_Y_SF_ROWS, Uint8
                                        ),
                                        32,
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, BVT_ARG_NEXT_Y_SF_MMA, Uint8
                                        ),
                                        32,
                                    ),
                                    r_end,
                                    tile_t,
                                    lane,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    norm_eps=self.norm_eps,
                                    norm_is_bf16=self.norm_is_bf16,
                                    emit_mxfp8=emit_mxfp8_out,
                                    emit_scale_rows=emit_mxfp8_out,
                                    emit_scale_mma=emit_mxfp8_out,
                                    min_amax=1e-4 if emit_mxfp8_out else 0.0,
                                )
                                r_end += r_stride_p4
                    if my_rt_p4 == Int32(0) and tid == Int32(0):
                        _spin_wait_eq_i32_bvt(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.epoch_word_off)
                            + Int64(256),
                            smem_flag[8] + Int32(1),
                        )
                        st_global_release_i32(
                            (Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off)),
                            (smem_flag[8] + Int32(1)),
                        )
                else:
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
            elif use_drain_recv:
                if tid == Int32(0):
                    smem_flag[5] = _atomic_add_relaxed_gpu_i32(
                        Int64(scratch_ptr.toint())
                        + Int64(layout.ffn_dag_ctrl_off + 7 * 128),
                        Int32(1),
                    )
                cute.arch.sync_threads()
                rt = smem_flag[5]
                if rt < recv_ctas_p4:
                    tile_t = rt // k_recv_p4
                    sub_p4 = rt % k_recv_p4
                    if tid == Int32(0):
                        _spin_wait_eq_i32_bvt(
                            (
                                Int64(scratch_ptr.toint())
                                + Int64(layout.mlp_tile_pushed_off)
                            )
                            + Int64(tile_t) * Int64(128),
                            (smem_flag[8] + Int32(1)),
                        )
                        if const_expr(self.run_ffn_fn):
                            _spin_wait_eq_i32_bvt(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.ffn_dag_ctrl_off + 3 * 128),
                                (smem_flag[8] + Int32(1)),
                            )
                    cute.arch.sync_threads()
                    gen_p4_s = smem_flag[9].to(Uint32)
                    ep_mlp_s = (
                        gen_p4_s
                        if const_expr(self.ffn_only)
                        else (gen_p4_s + Uint32(1))
                    )
                    shard_p4_s = load_arg_i64(args_ptr, BVT_ARG_SHARD_PACKS)
                    region_b_p4_s = load_arg_i64(
                        args_ptr, BVT_ARG_REGION_PACKS
                    ) * Int64(16)
                    ag_off_p4_s = load_arg_i64(args_ptr, BVT_ARG_AG_OFF_PACKS)
                    slot_table_mlp_s, bank_off_mlp_s = tile_ar_slot_and_bank_offset(
                        load_arg_ptr(args_ptr, BVT_ARG_PEER_PTRS, Int64, 8),
                        ep_mlp_s,
                        load_arg_i64(args_ptr, BVT_ARG_BANK_STRIDE_PACKS),
                        slot_mode,
                        self.num_banks,
                    )
                    eff_resid_mid_s = (
                        load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16)
                        if const_expr(self.ffn_only)
                        else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                    )
                    ffn_post_s = _flat(
                        _sptr(work_ptr, Float32, layout.ffn_post_off)
                        if const_expr(self.run_ffn_fn)
                        else load_arg_ptr(args_ptr, BVT_ARG_FFN_POST_IN, Float32, 4),
                        24,
                    )
                    ffn_comb_s = _flat(
                        _sptr(work_ptr, Float32, layout.ffn_comb_off)
                        if const_expr(self.run_ffn_fn)
                        else load_arg_ptr(args_ptr, BVT_ARG_FFN_COMB_IN, Float32, 4),
                        24,
                    )
                    ffn_pre_s = _flat(
                        load_arg_ptr(args_ptr, BVT_ARG_NEXT_PRE_MIX, Float32, 4), 24
                    )
                    row_packs = Int64(self.hidden_size // 8)
                    mlp_loc_base = Int64(work_ptr.toint()) + Int64(layout.mlp_local_off)
                    r_stride_p4 = k_recv_p4 * Int32(self.num_warps)
                    r = sub_p4 * Int32(self.num_warps) + warp
                    while r < rows:
                        pidx = Int64(r) * row_packs + Int64(
                            tile_t * Int32(TILE_PACKS) + lane
                        )
                        s0, s1, s2, s3 = ld_global_v4_u32(
                            mlp_loc_base + pidx * Int64(16)
                        )
                        x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                            slot_table_mlp_s,
                            region_b_p4_s,
                            shard_p4_s,
                            bank_off_mlp_s,
                            ag_off_p4_s,
                            r,
                            tile_t,
                            lane,
                            s0,
                            s1,
                            s2,
                            s3,
                            num_tiles=self.num_tiles,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.mlp_transport,
                            wire_mode=self.mlp_wire_mode,
                        )
                        mhc_post_update_contract_tile_warp(
                            eff_resid_mid_s,
                            load_arg_ptr(args_ptr, BVT_ARG_RESID_OUT, BFloat16),
                            _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(work_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, BVT_ARG_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, BVT_ARG_HEAD_HIDDEN, BFloat16),
                            ffn_post_s,
                            ffn_comb_s,
                            ffn_pre_s,
                            _flat(
                                load_arg_ptr(args_ptr, BVT_ARG_TOKEN_SCALE, Float32, 4),
                                20,
                            ),
                            r,
                            tile_t,
                            lane,
                            x0,
                            x1,
                            x2,
                            x3,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            epilogue_mode=self.epilogue_mode,
                            write_stream_mean=self.write_stream_mean,
                            has_token_scale=False,
                            use_mhc=self.use_mhc,
                        )
                        r += r_stride_p4
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        ec_d = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.mlp_tile_pushed_off)
                        ) + Int64(self.num_tiles * 128)
                        es_d = ec_d + Int64(128)
                        prev_d = _atomic_add_acq_rel_gpu_i32(ec_d, Int32(1))
                        if prev_d == recv_ctas_p4 - Int32(1):
                            _st_relaxed_gpu_i32(ec_d, Int32(0))
                            if const_expr(self.world_size > 1):
                                _spin_wait_eq_i32_bvt(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.epoch_word_off)
                                    + Int64(256),
                                    smem_flag[8] + Int32(1),
                                )
                                tile_ar_advance_epoch_direct(
                                    load_arg_ptr(
                                        args_ptr, BVT_ARG_SIGNAL_PTRS, Int64, 8
                                    ),
                                    rank,
                                    smem_flag[9].to(Uint32),
                                    ar_delta,
                                    slot_mode,
                                )
                            st_global_release_i32(es_d, (smem_flag[8] + Int32(1)))
            elif not use_inline_recv_p4:
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    7,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                gen_p4_f = smem_flag[9].to(Uint32)
                ep_mlp_f = (
                    gen_p4_f if const_expr(self.ffn_only) else (gen_p4_f + Uint32(1))
                )
                shard_p4_f = load_arg_i64(args_ptr, BVT_ARG_SHARD_PACKS)
                region_b_p4_f = load_arg_i64(args_ptr, BVT_ARG_REGION_PACKS) * Int64(16)
                ag_off_p4_f = load_arg_i64(args_ptr, BVT_ARG_AG_OFF_PACKS)
                slot_table_mlp_f, bank_off_mlp_f = tile_ar_slot_and_bank_offset(
                    load_arg_ptr(args_ptr, BVT_ARG_PEER_PTRS, Int64, 8),
                    ep_mlp_f,
                    load_arg_i64(args_ptr, BVT_ARG_BANK_STRIDE_PACKS),
                    slot_mode,
                    self.num_banks,
                )
                eff_resid_mid_f = (
                    load_arg_ptr(args_ptr, BVT_ARG_RESID_IN, BFloat16)
                    if const_expr(self.ffn_only)
                    else _sptr(work_ptr, BFloat16, layout.resid_mid_off)
                )
                ffn_post_f = _flat(
                    _sptr(work_ptr, Float32, layout.ffn_post_off)
                    if const_expr(self.run_ffn_fn)
                    else load_arg_ptr(args_ptr, BVT_ARG_FFN_POST_IN, Float32, 4),
                    24,
                )
                ffn_comb_f = _flat(
                    _sptr(work_ptr, Float32, layout.ffn_comb_off)
                    if const_expr(self.run_ffn_fn)
                    else load_arg_ptr(args_ptr, BVT_ARG_FFN_COMB_IN, Float32, 4),
                    24,
                )
                ffn_pre_f = _flat(
                    load_arg_ptr(args_ptr, BVT_ARG_NEXT_PRE_MIX, Float32, 4), 24
                )
                row_packs = Int64(self.hidden_size // 8)
                mlp_loc_base = Int64(work_ptr.toint()) + Int64(layout.mlp_local_off)
                tile_t = cta
                while tile_t < Int32(self.num_tiles):
                    r = warp
                    while r < rows:
                        pidx = Int64(r) * row_packs + Int64(
                            tile_t * Int32(TILE_PACKS) + lane
                        )
                        s0, s1, s2, s3 = ld_global_v4_u32(
                            mlp_loc_base + pidx * Int64(16)
                        )
                        x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                            slot_table_mlp_f,
                            region_b_p4_f,
                            shard_p4_f,
                            bank_off_mlp_f,
                            ag_off_p4_f,
                            r,
                            tile_t,
                            lane,
                            s0,
                            s1,
                            s2,
                            s3,
                            num_tiles=self.num_tiles,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.mlp_transport,
                            wire_mode=self.mlp_wire_mode,
                        )
                        mhc_post_update_contract_tile_warp(
                            eff_resid_mid_f,
                            load_arg_ptr(args_ptr, BVT_ARG_RESID_OUT, BFloat16),
                            _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(work_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, BVT_ARG_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, BVT_ARG_HEAD_HIDDEN, BFloat16),
                            ffn_post_f,
                            ffn_comb_f,
                            ffn_pre_f,
                            _flat(
                                load_arg_ptr(args_ptr, BVT_ARG_TOKEN_SCALE, Float32, 4),
                                20,
                            ),
                            r,
                            tile_t,
                            lane,
                            x0,
                            x1,
                            x2,
                            x3,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            epilogue_mode=self.epilogue_mode,
                            write_stream_mean=self.write_stream_mean,
                            has_token_scale=False,
                            use_mhc=self.use_mhc,
                        )
                        r += Int32(self.num_warps)
                    tile_t += grid_ctas

        # Unified Fused EndNorm + Zero-Atomic Direct Epoch Advance (zero Barrier 5!) for SmallM M<=8!
        if do_fused_end:
            end_tile_t = smem_flag[6]
            end_bar_target = Int32(self.num_tiles)
            if const_expr(
                (self.epilogue_mode != EPILOGUE_POST_ONLY) or (self.world_size > 1)
            ):
                cute.arch.sync_threads()
                if tid == Int32(0):
                    ec_addr = (
                        Int64(scratch_ptr.toint()) + Int64(layout.mlp_tile_pushed_off)
                    ) + Int64(self.num_tiles * 128)
                    es_addr = ec_addr + Int64(128)
                    prev_e = _atomic_add_acq_rel_gpu_i32(ec_addr, Int32(1))
                    if prev_e == end_bar_target - Int32(1):
                        _st_relaxed_gpu_i32(ec_addr, Int32(0))
                        # 100% of Lamport slots are now consumed & cleared -> single winning CTA advances EPOCH!
                        if const_expr(self.world_size > 1):
                            _spin_wait_eq_i32_bvt(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.epoch_word_off)
                                + Int64(256),
                                smem_flag[8] + Int32(1),
                            )
                            tile_ar_advance_epoch_direct(
                                load_arg_ptr(args_ptr, BVT_ARG_SIGNAL_PTRS, Int64, 8),
                                rank,
                                smem_flag[9].to(Uint32),
                                ar_delta,
                                slot_mode,
                            )
                        st_global_release_i32(es_addr, (smem_flag[8] + Int32(1)))
                    else:
                        _spin_wait_eq_i32_bvt(es_addr, (smem_flag[8] + Int32(1)))
                cute.arch.sync_threads()
            # Early PDL release BEFORE rmsnorm_mxfp8_tile_warp so qkv_a overlaps epilogue!
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                emit_mxfp8_out = (
                    self.emit_next_mxfp8
                    and self.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                )
                end_ry0, end_ry1, end_ry2, end_ry3 = ld_shared_v4_u32(
                    smem_base + (tid << Int32(4))
                )
                if warp < rows:
                    rmsnorm_mxfp8_tile_warp(
                        _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                        load_arg_ptr(args_ptr, BVT_ARG_NEXT_NORM_W, norm_dt),
                        load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_NORM, BFloat16),
                        _flat(load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_FP8, Uint32), 32),
                        _flat(
                            load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_SF_ROWS, Uint8), 32
                        ),
                        _flat(load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_SF_MMA, Uint8), 32),
                        warp,
                        end_tile_t,
                        lane,
                        hidden_size=self.hidden_size,
                        num_tiles=self.num_tiles,
                        norm_eps=self.norm_eps,
                        norm_is_bf16=self.norm_is_bf16,
                        emit_mxfp8=emit_mxfp8_out,
                        emit_scale_rows=emit_mxfp8_out,
                        emit_scale_mma=emit_mxfp8_out,
                        min_amax=1e-4 if emit_mxfp8_out else 0.0,
                        use_reg_y=True,
                        reg_y0=end_ry0,
                        reg_y1=end_ry1,
                        reg_y2=end_ry2,
                        reg_y3=end_ry3,
                    )
                if const_expr(self.num_warps == 4) and ((warp + Int32(4)) < rows):
                    end1_ry0, end1_ry1, end1_ry2, end1_ry3 = ld_shared_v4_u32(
                        smem_base + Int32(2048) + (tid << Int32(4))
                    )
                    rmsnorm_mxfp8_tile_warp(
                        _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                        load_arg_ptr(args_ptr, BVT_ARG_NEXT_NORM_W, norm_dt),
                        load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_NORM, BFloat16),
                        _flat(load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_FP8, Uint32), 32),
                        _flat(
                            load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_SF_ROWS, Uint8), 32
                        ),
                        _flat(load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_SF_MMA, Uint8), 32),
                        warp + Int32(4),
                        end_tile_t,
                        lane,
                        hidden_size=self.hidden_size,
                        num_tiles=self.num_tiles,
                        norm_eps=self.norm_eps,
                        norm_is_bf16=self.norm_is_bf16,
                        emit_mxfp8=emit_mxfp8_out,
                        emit_scale_rows=emit_mxfp8_out,
                        emit_scale_mma=emit_mxfp8_out,
                        min_amax=1e-4 if emit_mxfp8_out else 0.0,
                        use_reg_y=True,
                        reg_y0=end1_ry0,
                        reg_y1=end1_ry1,
                        reg_y2=end1_ry2,
                        reg_y3=end1_ry3,
                    )
            if end_tile_t == Int32(0) and tid == Int32(0):
                _spin_wait_eq_i32_bvt(
                    Int64(scratch_ptr.toint())
                    + Int64(layout.epoch_word_off)
                    + Int64(256),
                    smem_flag[8] + Int32(1),
                )
                st_global_release_i32(
                    (Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off)),
                    (smem_flag[8] + Int32(1)),
                )
        elif fuse_end_norm and (not use_p4_overlapped_drain):
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

        if not fuse_end_norm:
            if use_drain_recv:
                # Zero-Barrier-5 wait: all 20*k_recv_p4 drain receivers finished RS+AG+mHC and
                # winning receiver advanced Lamport epoch directly!
                if tid == Int32(0):
                    es_d = (
                        Int64(scratch_ptr.toint()) + Int64(layout.mlp_tile_pushed_off)
                    ) + Int64((self.num_tiles + 1) * 128)
                    _spin_wait_eq_i32_bvt(es_d, (smem_flag[8] + Int32(1)))
                cute.arch.sync_threads()
            else:
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_off),
                    5,
                    (smem_flag[8] + Int32(1)),
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                if cta == Int32(0) and tid == Int32(0):
                    if const_expr(self.world_size > 1):
                        tile_ar_advance_epoch_direct(
                            load_arg_ptr(args_ptr, BVT_ARG_SIGNAL_PTRS, Int64, 8),
                            rank,
                            smem_flag[9].to(Uint32),
                            ar_delta,
                            slot_mode,
                        )

            # Early PDL release BEFORE rmsnorm_mxfp8_tile_warp!
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                emit_mxfp8_out = (
                    self.emit_next_mxfp8
                    and self.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                )
                total_out_tiles = rows * Int32(self.num_tiles)
                ot = cta * Int32(self.num_warps) + warp
                ot_step = grid_ctas * Int32(self.num_warps)
                while ot < total_out_tiles:
                    rmsnorm_mxfp8_tile_warp(
                        _sptr(work_ptr, BFloat16, layout.y_pre_norm_off),
                        _sptr(work_ptr, Float32, layout.tile_sq_off),
                        load_arg_ptr(args_ptr, BVT_ARG_NEXT_NORM_W, norm_dt),
                        load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_NORM, BFloat16),
                        _flat(load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_FP8, Uint32), 32),
                        _flat(
                            load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_SF_ROWS, Uint8), 32
                        ),
                        _flat(load_arg_ptr(args_ptr, BVT_ARG_NEXT_Y_SF_MMA, Uint8), 32),
                        ot // Int32(self.num_tiles),
                        ot % Int32(self.num_tiles),
                        lane,
                        hidden_size=self.hidden_size,
                        num_tiles=self.num_tiles,
                        norm_eps=self.norm_eps,
                        norm_is_bf16=self.norm_is_bf16,
                        emit_mxfp8=emit_mxfp8_out,
                        emit_scale_rows=emit_mxfp8_out,
                        emit_scale_mma=emit_mxfp8_out,
                        min_amax=1e-4 if emit_mxfp8_out else 0.0,
                    )
                    ot += ot_step

            if cta == Int32(0) and tid == Int32(0):
                _spin_wait_eq_i32_bvt(
                    Int64(scratch_ptr.toint())
                    + Int64(layout.epoch_word_off)
                    + Int64(256),
                    smem_flag[8] + Int32(1),
                )
                st_global_release_i32(
                    (Int64(scratch_ptr.toint()) + Int64(layout.epoch_word_off)),
                    (smem_flag[8] + Int32(1)),
                )


class BvtDecodeFfnKernel(BvtDecodeLayerKernel):
    """Standalone persistent FFN-only BVT decode megakernel (skips invRoPE/WO/Attn-AR)."""

    def __init__(self, **kwargs) -> None:
        kwargs["ffn_only"] = True
        super().__init__(**kwargs)


class _CompiledBvtDecodeBundle:
    """Cached rank- and phase-independent compiled BVT decode cubin bundle."""

    def __init__(self, compiled, kernel, layout, measured_bpsm):
        self.compiled = compiled
        self.kernel = kernel
        self.layout = layout
        self.measured_bpsm = measured_bpsm


@program_cache(scope="preparation")
def _compile_bvt_decode_cubin(
    ordinal: int,
    *,
    hidden_size: int = 5120,
    inter_local: int = 1152,
    experts: int = 384,
    top_k: int = 6,
    local_groups: int = 4,
    rank_dim: int = 1024,
    group_width: int = 4096,
    shared_inter: int = 0,
    world_size: int = 2,
    max_tokens: int = 16,
    tile_layout: str = "hyb_n32k64",
    sign_xor_mode: str = "hash_msb_d2",
    w1_sign_xor_mode: str | None = None,
    w2_sign_xor_mode: str | None = None,
    allow_dual2_w1: bool = False,
    allow_dual2_w2: bool = False,
    allow_dual2_hi_w1: bool = False,
    allow_dual2_hi_w2: bool = False,
    lut_entries: int = 4096,
    apply_h128_in: bool = True,
    apply_h128_mid: bool = True,
    rate_k_step: tuple[int, ...] = _BVT_N32K64_RATE_K_STEP,
    rate_s_bits: tuple[int, ...] = N32K64_RATE_SBITS_FLAGSHIP,
    rate_s_bits_packed: int | None = None,
    transport: str | None = None,
    mlp_transport: str | None = None,
    wire_mode: str = "bf16",
    epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
    has_attn_fn: bool = True,
    run_ffn_fn: bool = True,
    write_stream_mean: bool = False,
    has_token_scale: bool = False,
    fuse_inv_rope: bool = True,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    fn_is_bf16: bool = False,
    norm_is_bf16: bool = True,
    score_func: str = "sigmoid",
    renormalize: bool = True,
    has_correction_bias: bool = True,
    has_image_bias: bool = False,
    has_valid_tokens: bool = False,
    bias_is_bf16: bool = False,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    swiglu_limit: float | None = None,
    emit_next_mxfp8: bool = True,
    num_banks: int = LAMPORT_NUM_BANKS,
    ffn_only: bool = False,
    use_mhc: bool = True,
    use_pdl: bool = True,
):
    eff_transport, eff_mlp_transport, eff_wire_mode = (
        resolve_and_validate_tile_ar_config(
            world_size=world_size,
            rank=0,
            transport=transport,
            wire_mode=wire_mode,
            mlp_transport=mlp_transport,
            check_mlp_transport=True,
        )
    )
    kernel_cls = BvtDecodeFfnKernel if ffn_only else BvtDecodeLayerKernel
    kernel = kernel_cls(
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=world_size,
        rank=0,
        max_tokens=max_tokens,
        tile_layout=tile_layout,
        sign_xor_mode=sign_xor_mode,
        w1_sign_xor_mode=w1_sign_xor_mode,
        w2_sign_xor_mode=w2_sign_xor_mode,
        allow_dual2_w1=allow_dual2_w1,
        allow_dual2_w2=allow_dual2_w2,
        allow_dual2_hi_w1=allow_dual2_hi_w1,
        allow_dual2_hi_w2=allow_dual2_hi_w2,
        lut_entries=lut_entries,
        apply_h128_in=apply_h128_in,
        apply_h128_mid=apply_h128_mid,
        rate_k_step=rate_k_step,
        rate_s_bits=rate_s_bits,
        rate_s_bits_packed=rate_s_bits_packed,
        transport=eff_transport,
        mlp_transport=eff_mlp_transport,
        wire_mode=eff_wire_mode,
        epilogue_mode=epilogue_mode,
        has_attn_fn=has_attn_fn,
        run_ffn_fn=run_ffn_fn,
        write_stream_mean=write_stream_mean,
        has_token_scale=has_token_scale,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        fn_is_bf16=fn_is_bf16,
        norm_is_bf16=norm_is_bf16,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
        bias_is_bf16=bias_is_bf16,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        swiglu_limit=swiglu_limit,
        emit_next_mxfp8=emit_next_mxfp8,
        num_banks=num_banks,
        use_mhc=use_mhc,
        use_pdl=use_pdl,
    )
    fake_args = (
        *(
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
            for _ in range(BVT_ARG_NUM_PTRS)
        ),
        *(Int64(0) for _ in range(BVT_ARG_NUM_SCALARS)),
        make_ptr(
            Uint8, 256, cute.AddressSpace.gmem, assumed_align=256
        ),  # scratch (sync)
        make_ptr(Uint8, 512, cute.AddressSpace.gmem, assumed_align=256),  # work_scratch
        Float32(1.0),  # routed_scaling_factor
        Int32(1),  # rows
        Int32(local_groups),  # active_wo_groups
        Int32(0),  # rank
        Int32(1),  # slot_mode
        Int32(1),  # grid_ctas
    )
    key = (
        hidden_size,
        inter_local,
        experts,
        top_k,
        local_groups,
        rank_dim,
        group_width,
        shared_inter,
        world_size,
        max_tokens,
        kernel.tile_layout,
        kernel.sign_xor_mode,
        kernel.w1_sign_xor_mode,
        kernel.w2_sign_xor_mode,
        kernel.allow_dual2_w1,
        kernel.allow_dual2_w2,
        kernel.allow_dual2_hi_w1,
        kernel.allow_dual2_hi_w2,
        kernel.lut_entries,
        kernel.apply_h128_in,
        kernel.apply_h128_mid,
        kernel.rate_k_step,
        kernel.rate_s_bits_packed,
        eff_transport,
        eff_mlp_transport,
        eff_wire_mode,
        epilogue_mode,
        has_attn_fn,
        run_ffn_fn,
        write_stream_mean,
        has_token_scale,
        fuse_inv_rope,
        head_dim,
        nope_dim,
        rope_dim,
        fn_is_bf16,
        norm_is_bf16,
        score_func,
        renormalize,
        has_correction_bias,
        has_image_bias,
        has_valid_tokens,
        bias_is_bf16,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        swiglu_limit,
        emit_next_mxfp8,
        num_banks,
        ffn_only,
        kernel.use_mhc,
        use_pdl,
    )
    opt_level = 2 if kernel.is_small_m else 3
    with torch.cuda.device(ordinal):
        compiled = b12x_compile(
            kernel,
            *fake_args,
            current_cuda_stream(ordinal),
            compile_spec=KernelCompileSpec.from_key(
                "decode.bvt_ffn" if ffn_only else "decode.bvt_layer",
                9 if not kernel.is_small_m else 6,
                key,
            ),
            options=(
                f"--opt-level {opt_level} "
                f"--ptxas-options=--maxrregcount={kernel.max_rregcount}"
            ),
        )
        measured_bpsm = query_persistent_blocks_per_sm(
            compiled,
            threads=kernel.threads,
            dynamic_smem_bytes=0,
            device=ordinal,
        )
    layout = kernel.scratch_layout()
    bundle = _CompiledBvtDecodeBundle(compiled, kernel, layout, measured_bpsm)
    return attach_programs(bundle, compiled)


@program_cache(scope="preparation")
def compile_bvt_decode_layer(
    ordinal: int = 0,
    *,
    hidden_size: int = 5120,
    inter_local: int = 1152,
    experts: int = 384,
    top_k: int = 6,
    local_groups: int = 4,
    rank_dim: int = 1024,
    group_width: int = 4096,
    shared_inter: int = 0,
    world_size: int = 2,
    rank: int = 0,
    max_tokens: int = 16,
    tile_layout: str = "hyb_n32k64",
    sign_xor_mode: str = "hash_msb_d2",
    w1_sign_xor_mode: str | None = None,
    w2_sign_xor_mode: str | None = None,
    allow_dual2_w1: bool = False,
    allow_dual2_w2: bool = False,
    allow_dual2_hi_w1: bool = False,
    allow_dual2_hi_w2: bool = False,
    lut_entries: int = 4096,
    apply_h128_in: bool = True,
    apply_h128_mid: bool = True,
    rate_k_step: tuple[int, ...] = _BVT_N32K64_RATE_K_STEP,
    rate_s_bits: tuple[int, ...] = N32K64_RATE_SBITS_FLAGSHIP,
    rate_s_bits_packed: int | None = None,
    transport: str | None = None,
    mlp_transport: str | None = None,
    wire_mode: str = "bf16",
    epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
    has_attn_fn: bool = True,
    run_ffn_fn: bool = True,
    write_stream_mean: bool = False,
    has_token_scale: bool = False,
    fuse_inv_rope: bool = True,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    fn_is_bf16: bool = False,
    norm_is_bf16: bool = True,
    score_func: str = "sigmoid",
    renormalize: bool = True,
    has_correction_bias: bool = True,
    has_image_bias: bool = False,
    has_valid_tokens: bool = False,
    bias_is_bf16: bool = False,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    swiglu_limit: float | None = None,
    emit_next_mxfp8: bool = True,
    device_slot_selection: bool = False,
    slot_bias: int = 0,
    num_banks: int = LAMPORT_NUM_BANKS,
    ffn_only: bool = False,
    use_mhc: bool = True,
    use_pdl: bool = True,
) -> Callable:
    """Compile and cache a single-launch persistent BVT HYB-E4M3 decode megakernel."""
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 0 <= rank < world_size
    ):
        raise ValueError(f"rank {rank!r} out of [0, {world_size})")
    bundle = _compile_bvt_decode_cubin(
        ordinal,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=world_size,
        max_tokens=max_tokens,
        tile_layout=tile_layout,
        sign_xor_mode=sign_xor_mode,
        w1_sign_xor_mode=w1_sign_xor_mode,
        w2_sign_xor_mode=w2_sign_xor_mode,
        allow_dual2_w1=allow_dual2_w1,
        allow_dual2_w2=allow_dual2_w2,
        allow_dual2_hi_w1=allow_dual2_hi_w1,
        allow_dual2_hi_w2=allow_dual2_hi_w2,
        lut_entries=lut_entries,
        apply_h128_in=apply_h128_in,
        apply_h128_mid=apply_h128_mid,
        rate_k_step=tuple(int(x) for x in rate_k_step),
        rate_s_bits=tuple(int(x) for x in rate_s_bits),
        rate_s_bits_packed=rate_s_bits_packed,
        transport=transport,
        mlp_transport=mlp_transport,
        wire_mode=wire_mode,
        epilogue_mode=epilogue_mode,
        has_attn_fn=has_attn_fn,
        run_ffn_fn=run_ffn_fn,
        write_stream_mean=write_stream_mean,
        has_token_scale=has_token_scale,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        fn_is_bf16=fn_is_bf16,
        norm_is_bf16=norm_is_bf16,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
        bias_is_bf16=bias_is_bf16,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        swiglu_limit=swiglu_limit,
        emit_next_mxfp8=emit_next_mxfp8,
        num_banks=num_banks,
        ffn_only=ffn_only,
        use_mhc=use_mhc,
        use_pdl=use_pdl,
    )
    compiled = bundle.compiled
    kernel = bundle.kernel
    layout = bundle.layout
    rank_i32 = int(rank)
    slot_mode_i32 = encode_slot_mode(device_slot_selection, slot_bias)

    def _p(t: torch.Tensor | None, fallback: int) -> int:
        return fallback if t is None else int(t.data_ptr())

    def run(
        *,
        attn_out: torch.Tensor,
        resid_in: torch.Tensor,
        resid_out: torch.Tensor,
        w1_codes: torch.Tensor,
        w1_offsets: torch.Tensor,
        w1_rates: torch.Tensor,
        w1_scales: torch.Tensor,
        w2_codes: torch.Tensor,
        w2_offsets: torch.Tensor,
        w2_rates: torch.Tensor,
        w2_scales: torch.Tensor,
        lut_u16: torch.Tensor,
        router_w: torch.Tensor,
        scratch: torch.Tensor,
        w2_lut_u16: torch.Tensor | None = None,
        work_scratch: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        cos_sin: torch.Tensor | None = None,
        wo_a_w: torch.Tensor | None = None,
        wo_a_s: torch.Tensor | None = None,
        wo_b_w: torch.Tensor | None = None,
        wo_b_s: torch.Tensor | None = None,
        attn_fn: torch.Tensor | None = None,
        attn_scale: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
        attn_post_in: torch.Tensor | None = None,
        attn_comb_in: torch.Tensor | None = None,
        attn_pre_in: torch.Tensor | None = None,
        ffn_norm_w: torch.Tensor | None = None,
        token_scale: torch.Tensor | None = None,
        ffn_fn: torch.Tensor | None = None,
        ffn_scale: torch.Tensor | None = None,
        ffn_bias: torch.Tensor | None = None,
        ffn_post_in: torch.Tensor | None = None,
        ffn_comb_in: torch.Tensor | None = None,
        next_norm_w: torch.Tensor | None = None,
        correction_bias: torch.Tensor | None = None,
        image_bias: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        sh_gu_w: torch.Tensor | None = None,
        sh_gu_s: torch.Tensor | None = None,
        sh_down_w: torch.Tensor | None = None,
        sh_down_s: torch.Tensor | None = None,
        next_y_norm: torch.Tensor | None = None,
        next_y_fp8: torch.Tensor | None = None,
        next_y_sf_rows: torch.Tensor | None = None,
        next_y_sf_mma: torch.Tensor | None = None,
        next_pre_mix: torch.Tensor | None = None,
        stream_mean: torch.Tensor | None = None,
        head_hidden: torch.Tensor | None = None,
        routed_scaling_factor: float = 1.0,
        active_wo_groups: int | None = None,
        peer_table_address: int = 0,
        signal_table_address: int = 0,
        shard_packs: int = 0,
        region_packs: int = 0,
        bank_stride_packs: int = 0,
        ag_off_packs: int = 0,
        slot_mode: int | None = None,
        stream: int | torch.cuda.Stream | None = None,
    ) -> None:
        m = int(resid_in.shape[0])
        if m <= 0 or m > kernel.max_tokens:
            raise ValueError(
                f"rows={m} exceeds compiled max_tokens={kernel.max_tokens}"
            )
        missing_tensors: list[str] = []
        if not kernel.ffn_only:
            for name, val in (
                ("wo_a_w", wo_a_w),
                ("wo_a_s", wo_a_s),
                ("wo_b_w", wo_b_w),
                ("wo_b_s", wo_b_s),
                ("ffn_norm_w", ffn_norm_w),
            ):
                if val is None:
                    missing_tensors.append(name)
            if kernel.fuse_inv_rope:
                if positions is None:
                    missing_tensors.append("positions")
                if cos_sin is None:
                    missing_tensors.append("cos_sin")
            if kernel.has_attn_fn:
                for name, val in (
                    ("attn_fn", attn_fn),
                    ("attn_scale", attn_scale),
                    ("attn_bias", attn_bias),
                ):
                    if val is None:
                        missing_tensors.append(name)
            else:
                for name, val in (
                    ("attn_post_in", attn_post_in),
                    ("attn_comb_in", attn_comb_in),
                    ("attn_pre_in", attn_pre_in),
                ):
                    if val is None:
                        missing_tensors.append(name)
            if kernel.has_token_scale and token_scale is None:
                missing_tensors.append("token_scale")
        if kernel.has_correction_bias and correction_bias is None:
            missing_tensors.append("correction_bias")
        if kernel.has_image_bias:
            if image_bias is None:
                missing_tensors.append("image_bias")
            if image_mask is None:
                missing_tensors.append("image_mask")
        if kernel.has_valid_tokens and num_valid_tokens is None:
            missing_tensors.append("num_valid_tokens")
        if kernel.has_shared_expert:
            for name, val in (
                ("sh_gu_w", sh_gu_w),
                ("sh_gu_s", sh_gu_s),
                ("sh_down_w", sh_down_w),
                ("sh_down_s", sh_down_s),
            ):
                if val is None:
                    missing_tensors.append(name)
        if kernel.use_mhc:
            if kernel.run_ffn_fn:
                for name, val in (
                    ("ffn_fn", ffn_fn),
                    ("ffn_scale", ffn_scale),
                    ("ffn_bias", ffn_bias),
                ):
                    if val is None:
                        missing_tensors.append(name)
            else:
                if ffn_post_in is None:
                    missing_tensors.append("ffn_post_in")
                if ffn_comb_in is None:
                    missing_tensors.append("ffn_comb_in")
                if (
                    kernel.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                    and next_pre_mix is None
                ):
                    missing_tensors.append("next_pre_mix")
        if kernel.write_stream_mean and stream_mean is None:
            missing_tensors.append("stream_mean")
        if kernel.epilogue_mode != EPILOGUE_POST_ONLY:
            if next_norm_w is None:
                missing_tensors.append("next_norm_w")
            if next_y_norm is None:
                missing_tensors.append("next_y_norm")
        if (
            kernel.emit_next_mxfp8
            and kernel.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
        ):
            for name, val in (
                ("next_y_fp8", next_y_fp8),
                ("next_y_sf_rows", next_y_sf_rows),
                ("next_y_sf_mma", next_y_sf_mma),
            ):
                if val is None:
                    missing_tensors.append(name)
        if (
            kernel.epilogue_mode == EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED
            and head_hidden is None
        ):
            missing_tensors.append("head_hidden")
        if missing_tensors:
            raise ValueError(
                "BvtDecodeLayerKernel missing required tensor(s) for compiled features: "
                + ", ".join(missing_tensors)
            )
        lut_nbytes = int(lut_u16.numel()) * int(lut_u16.element_size())
        req_lut_nbytes = int(kernel.lut_entries) * 2
        if lut_nbytes < req_lut_nbytes:
            raise ValueError(
                f"lut_u16 too small: need {req_lut_nbytes} B for "
                f"lut_entries={kernel.lut_entries}, got {lut_nbytes} B"
            )
        if w2_lut_u16 is not None:
            w2_lut_nbytes = int(w2_lut_u16.numel()) * int(w2_lut_u16.element_size())
            if w2_lut_nbytes < req_lut_nbytes:
                raise ValueError(
                    f"w2_lut_u16 too small: need {req_lut_nbytes} B for "
                    f"lut_entries={kernel.lut_entries}, got {w2_lut_nbytes} B"
                )
        if work_scratch is None:
            if scratch.numel() * scratch.element_size() < layout.total_bytes:
                raise ValueError(
                    f"scratch too small: need {layout.total_bytes} B, got "
                    f"{scratch.numel() * scratch.element_size()} B"
                )
            work_addr = int(scratch.data_ptr()) + int(layout.sync_bytes)
        else:
            if scratch.numel() * scratch.element_size() < layout.sync_bytes:
                raise ValueError(
                    f"sync scratch too small: need {layout.sync_bytes} B, got "
                    f"{scratch.numel() * scratch.element_size()} B"
                )
            if work_scratch.numel() * work_scratch.element_size() < layout.work_bytes:
                raise ValueError(
                    f"work_scratch too small: need {layout.work_bytes} B, got "
                    f"{work_scratch.numel() * work_scratch.element_size()} B"
                )
            work_addr = int(work_scratch.data_ptr())

        eff_slot_mode = slot_mode_i32 if slot_mode is None else int(slot_mode)
        two_shot_ar = (not kernel.ffn_only and kernel.transport == "rsag") or (
            kernel.mlp_transport == "rsag"
        )
        if kernel.world_size > 1:
            validate_tile_ar_ipc_params(
                label="BvtDecodeLayerKernel",
                world_size=kernel.world_size,
                tokens=m,
                hidden_size=kernel.hidden_size,
                two_shot=two_shot_ar,
                num_banks=kernel.num_banks,
                peer_table_address=peer_table_address,
                signal_table_address=signal_table_address,
                shard_packs=shard_packs,
                region_packs=region_packs,
                bank_stride_packs=bank_stride_packs,
                ag_off_packs=ag_off_packs,
                slot_mode=eff_slot_mode,
                dual_ar=(not kernel.ffn_only),
                use_pdl=kernel.use_pdl,
            )

        target_dev = (
            resid_in.device
            if resid_in.device.type == "cuda"
            else torch.device("cuda", ordinal)
        )
        eff_stream = stream
        if eff_stream is None and torch.cuda.is_initialized():
            eff_stream = torch.cuda.current_stream(target_dev)
        measured_bpsm = bundle.measured_bpsm
        if measured_bpsm is None and torch.cuda.is_initialized():
            allow_load = True
            if isinstance(eff_stream, int) and eff_stream != 0:
                st_cap, cap_status = cuda.cuStreamIsCapturing(cuda.CUstream(eff_stream))
                if (
                    st_cap != cuda.CUresult.CUDA_SUCCESS
                    or cap_status
                    != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
                ):
                    allow_load = False
            measured_bpsm = query_persistent_blocks_per_sm(
                compiled,
                threads=kernel.threads,
                dynamic_smem_bytes=0,
                allow_load=allow_load,
                device=target_dev,
                stream=eff_stream,
            )
            if measured_bpsm is not None:
                bundle.measured_bpsm = measured_bpsm
                run.measured_blocks_per_sm = measured_bpsm
        if measured_bpsm == 0:
            raise RuntimeError(
                "BvtDecodeLayerKernel reported 0 active blocks/SM; refusing persistent launch"
            )
        if measured_bpsm is None and torch.cuda.is_initialized():
            with torch.cuda.device(target_dev):
                if isinstance(eff_stream, torch.cuda.Stream):
                    with torch.cuda.stream(eff_stream):
                        capturing_now = torch.cuda.is_current_stream_capturing()
                elif isinstance(eff_stream, int) and eff_stream != 0:
                    st_cap, cap_status = cuda.cuStreamIsCapturing(
                        cuda.CUstream(eff_stream)
                    )
                    capturing_now = (
                        st_cap != cuda.CUresult.CUDA_SUCCESS
                        or cap_status
                        != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
                    )
                else:
                    capturing_now = torch.cuda.is_current_stream_capturing()
            if capturing_now:
                raise RuntimeError(
                    "BvtDecodeLayerKernel occupancy is unmeasured during CUDA graph capture; "
                    "call load_programs() or run one eager warmup launch before capturing"
                )
        active_sms = max(1, int(get_active_sm_count(target_dev, stream=eff_stream)))
        require_min_compute_sms(
            active_sms,
            device=target_dev,
            stream=eff_stream,
            owner=("BvtDecodeFfnKernel" if kernel.ffn_only else "BvtDecodeLayerKernel"),
        )
        bpsm = (
            min(kernel.target_ctas_per_sm, measured_bpsm)
            if (measured_bpsm is not None and measured_bpsm > 0)
            else 1
        )
        grid_ctas = max(1, int(active_sms) * int(bpsm))
        eff_wo_groups = (
            kernel.local_groups if active_wo_groups is None else int(active_wo_groups)
        )
        cs_stride = (
            int(cos_sin.stride(0)) if cos_sin is not None and cos_sin.ndim >= 2 else 0
        )
        fb = work_addr + int(layout.wo_tmp_off)
        fb_pre_mix = work_addr + int(layout.attn_pre_off)
        ptr_addrs = (
            int(peer_table_address),
            int(signal_table_address),
            int(attn_out.data_ptr()),
            _p(positions, fb),
            _p(cos_sin, fb),
            _p(wo_a_w, fb),
            _p(wo_a_s, fb),
            _p(wo_b_w, fb),
            _p(wo_b_s, fb),
            int(resid_in.data_ptr()),
            _p(attn_fn, fb),
            _p(attn_scale, fb),
            _p(attn_bias, fb),
            _p(attn_post_in, fb),
            _p(attn_comb_in, fb),
            _p(attn_pre_in, fb),
            _p(ffn_norm_w, fb),
            _p(token_scale, fb),
            _p(ffn_fn, fb),
            _p(ffn_scale, fb),
            _p(ffn_bias, fb),
            _p(ffn_post_in, fb),
            _p(ffn_comb_in, fb),
            _p(next_norm_w, fb),
            int(router_w.data_ptr()),
            _p(correction_bias, fb),
            _p(image_bias, fb),
            _p(image_mask, fb),
            _p(num_valid_tokens, fb),
            int(w1_codes.data_ptr()),
            int(w1_offsets.data_ptr()),
            int(w1_rates.data_ptr()),
            int(w1_scales.data_ptr()),
            int(w2_codes.data_ptr()),
            int(w2_offsets.data_ptr()),
            int(w2_rates.data_ptr()),
            int(w2_scales.data_ptr()),
            int(lut_u16.data_ptr()),
            _p(sh_gu_w, fb),
            _p(sh_gu_s, fb),
            _p(sh_down_w, fb),
            _p(sh_down_s, fb),
            int(resid_out.data_ptr()),
            _p(next_y_norm, fb),
            _p(next_y_fp8, fb),
            _p(next_y_sf_rows, fb),
            _p(next_y_sf_mma, fb),
            _p(next_pre_mix, fb_pre_mix),
            _p(stream_mean, fb),
            _p(head_hidden, fb),
            _p(w2_lut_u16, int(lut_u16.data_ptr())),
        )
        stream_int = (
            eff_stream.cuda_stream if hasattr(eff_stream, "cuda_stream") else eff_stream
        )
        with cuda_device_context(target_dev):
            run_compiled(
                compiled,
                (
                    *(
                        make_ptr(Uint8, addr, cute.AddressSpace.gmem, assumed_align=1)
                        for addr in ptr_addrs
                    ),
                    Int64(shard_packs),
                    Int64(region_packs),
                    Int64(bank_stride_packs),
                    Int64(ag_off_packs),
                    Int64(cs_stride),
                    make_ptr(
                        Uint8,
                        scratch.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=256,
                    ),
                    make_ptr(
                        Uint8, work_addr, cute.AddressSpace.gmem, assumed_align=256
                    ),
                    Float32(routed_scaling_factor),
                    Int32(m),
                    Int32(eff_wo_groups),
                    Int32(rank_i32),
                    Int32(eff_slot_mode),
                    Int32(grid_ctas),
                    cuda_stream_from_int_or_current(stream_int, target_dev),
                ),
            )

    def _refresh_measured_bpsm() -> int | None:
        if not torch.cuda.is_initialized():
            return bundle.measured_bpsm
        bpsm_q = query_persistent_blocks_per_sm(
            compiled,
            threads=kernel.threads,
            dynamic_smem_bytes=0,
            allow_load=False,
            device=ordinal,
        )
        if bpsm_q is not None:
            bundle.measured_bpsm = bpsm_q
            run.measured_blocks_per_sm = bpsm_q
        return bundle.measured_bpsm

    run.kernel = kernel
    run.layout = layout
    run.measured_blocks_per_sm = bundle.measured_bpsm
    run._refresh_measured_bpsm = _refresh_measured_bpsm
    return attach_programs(run, compiled)


__all__ = [
    "BvtDecodeFfnKernel",
    "BvtDecodeLayerKernel",
    "BvtDecodeScratchLayout",
    "_compile_bvt_decode_cubin",
    "bvt_decode_split_k_params",
    "compile_bvt_decode_layer",
    "compute_bvt_decode_scratch_layout",
    "init_bvt_decode_scratch",
]
