"""Single-launch persistent SM120 Shortcut Latent MoE decode megakernel for Mistral 5.

Implements ``Mistral5LatentMoEDecodeKernel`` (100% Pure-CuTeDSL, 0 `.cu`/`.so`):
  - **Phase 1**: Unified dynamic-wave BF16 TC GEMMs for ``gate [E, H]``,
    ``routed_expert_down_proj [D_lat, H]`` (-> BF16-rounded inline MXFP8), and
    ``shared_experts.w1 [Sh_local, H]`` (-> post-square BF16 ``clamped_relu2``),
    with **overlapped 512-expert Normalized-Sigmoid Top-10 routing + O(1) dedup +
    LPT sorting** executing on spare/early-finishing CTAs as soon as ``gate`` completes.
  - **Phase 2**: Work-stealing ungated (``sections=1``) W4A8 MXFP4 Routed FC1
    (``I_local x D_lat``) supporting BOTH inline 1-bit CSF scales (zero-SMEM
    ``_csf_load_bounds_warp64`` + single-pass ``_csf_direct_finish_pair32``) AND
    dense repacked UE8M0 scales, with high-accuracy pre-square BF16 ``clamped_relu2``
    and inline block-32 MXFP8 quantization.
  - **Phase 3**: Overlapped dynamic work queue combining W4A8 MXFP4 Routed FC2
    (``D_lat x I_local``, N64-K2 at low active groups / N128 at high active groups,
    CSF & dense) + BF16 ``shared_experts.w2 [H, Sh_local]``, with **early
    ``LamportLatent1536`` (``tile_cols=128``, ``sub-AR 0``) push overlapped behind
    ``shared_experts.w2``**.
  - **Phase 4A**: ``LamportLatent1536`` receive (``oneshot`` or ``rsag``) + exact
    full-row FP32 ``routed_expert_norm`` emitting only the rank-local
    ``[rank * D_lat/W, (rank+1) * D_lat/W)`` BF16 slice.
  - **Phase 4B**: Zero-split-K BF16 TC ``routed_expert_up_proj [H, D_lat/W]``
    fused with ``+ shared_local`` and direct ``Tile-AR_5632`` (``tile_cols=128``,
    ``sub-AR 1``) push.
  - **Phase 4C**: 4-CTA/token (SmallM) or 2-CTA/token (MidM) ``Tile-AR_5632``
    receive + SMEM-staged epilogue supporting:
      * ``M5_EPILOGUE_WIDE_RES_3STREAM`` (3-stream wide-residual write + dual
        pre-mixer/shortcut RMSNorm + optional MXFP8 emission + optional
        ``store_streams=False`` on final block),
      * ``M5_EPILOGUE_MTP_1STREAM`` (in-place BF16 residual add + ``mtp_norm``),
      * ``M5_EPILOGUE_COMBINED_ONLY`` (direct BF16 combined output).
    Followed by direct ``delta=2`` Lamport epoch advance and Blackwell PDL
    ``griddepcontrol_launch_dependents()``.

GB202 (SM 12.0) Dual-Occupancy Hardware Contracts:
  - ``SmallM`` (``1 <= M <= 16``): ``3 CTAs/SM x 128 thr = 564 CTAs``,
    ``smem_bytes <= 32,768 B``, compiled with ``--maxrregcount=168``.
  - ``MidM`` (``17 <= M <= 128``): ``2 CTAs/SM x 256 thr = 376 CTAs``,
    ``smem_bytes <= 49,152 B``, compiled with ``--maxrregcount=128``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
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
    round_satfinite_bf16_f32,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_l2hint,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_cg_i32,
    ld_global_cg_u32,
    ld_global_nc_f32,
    ld_global_nc_noalloc_evict_first_v8_b32,
    ld_global_nc_u8,
    ld_global_nc_u32,
    ld_global_nc_u64,
    ld_global_u32,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u8,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_f32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import (
    bf16_mma_m16n8k16_f32,
    e2m1x8_to_qmma_e2m1x8,
    e2m1x8_to_qmma_e2m1x8_presplit,
    mxfp8_mma_m16n8k32_f32_e2m1_e4m3,
)
from b12x._lib.intrinsics.packed import byte_perm, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.sync import (
    fence_acq_rel_gpu,
    ld_global_acquire_i32,
    st_global_release_i32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.quant.csf_blocks import csf_group_bounds_nc
from b12x._lib.quant.csf_inline import CsfInlineReader
from b12x._lib.scratch_layout import align_up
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
    _ld_global_cg_v4_f32,
    _st_relaxed_gpu_i32,
    _warp_reduce_sum_f32,
)
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    normalize_w4a8_weight_pack,
    tag_compiled_w4a8_weight_pack,
)

from ._tile_ar import (
    LAMPORT_MAX_BANKS,
    TILE_COLS_128,
    TILE_PACKS_128,
    encode_slot_mode,
    tile_ar_advance_epoch_direct,
    tile_ar_bank_geometry,
    tile_ar_push_pack_oneshot,
    tile_ar_push_pack_rs,
    tile_ar_read_epoch_only,
    tile_ar_recv_tile128_halfwarp,
    tile_ar_slot_and_bank_offset,
)
from ._w4a8_layer import (
    GB202_MID_M_MAX_REGS,
    GB202_MID_M_MAX_TOKENS,
    GB202_MID_M_SMEM_LIMIT,
    GB202_SMALL_M_MAX_REGS,
    GB202_SMALL_M_MAX_TOKENS,
    GB202_SMALL_M_SMEM_LIMIT,
    _atomic_add_relaxed_gpu_i32,
    _csf_direct_finish_pair32,
    _csf_get_bounds_warp64,
    _csf_load_bounds_warp64,
    _csf_load_cword_pair32,
    _csf_prefetch_exc0,
    _flat,
    _ld_global_nc_l2_evict_v4_u32_ro,
    _persistent_grid_barrier,
    _spin_wait_eq_i32,
    _sptr,
    query_persistent_blocks_per_sm,
)
from ._wo_router import (
    _bf16x2_dot4_f32,
    _halfwarp_reduce_sum_f32,
    _store_mxfp8_n32_4lane,
)


# Epilogue modes for Mistral 5 Latent MoE persistent decode.
M5_EPILOGUE_COMBINED_ONLY = 0
M5_EPILOGUE_WIDE_RES_3STREAM = 1
M5_EPILOGUE_MTP_1STREAM = 2
M5_VALID_EPILOGUE_MODES = (
    M5_EPILOGUE_COMBINED_ONLY,
    M5_EPILOGUE_WIDE_RES_3STREAM,
    M5_EPILOGUE_MTP_1STREAM,
)

# Active-row predicate modes.
M5_ACTIVE_ALL = 0
M5_ACTIVE_VALID_TOKENS_I32 = 1
M5_ACTIVE_VALID_TOKENS_I64 = 2
M5_ACTIVE_POSITIONS_I64 = 3

_M5_NUM_BARRIERS = 8
_M5_BARRIER_STRIDE = 128


@dsl_user_op
def _f32_as_i32(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.bitcast(T.i32(), Float32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@dsl_user_op
def _ld_global_cg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.s64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atomic_add_shared_i32(saddr: Int32, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(saddr).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared.add.s32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_up_i32(val: Int32, offset: int, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.up.b32 $0, $1, {int(offset)}, 0x0, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_bf16_as_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b; ld.global.nc.u16 b, [$1]; cvt.f32.bf16 $0, b; }",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_f32(saddr: Int32, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(saddr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_f32(saddr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(saddr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_u16_zext_u32(saddr: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(saddr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 v; ld.shared.u16 v, [$1]; cvt.u32.u16 $0, v; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_u16_from_u32(saddr: Int32, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(saddr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .u16 v; cvt.u16.u32 v, $1; st.shared.u16 [$0], v; }",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _div_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rsqrt_exact_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """FP32 rsqrt via sqrt.rn + div.rn matching libdevice rsqrtf to <0.5 ULP."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 s; sqrt.rn.f32 s, $1; div.rn.f32 $0, 0f3F800000, s; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _sigmoid_exact_f32(x: Float32) -> Float32:
    """High-accuracy FP32 sigmoid(x) = 1 / (1 + exp(-x)) with 1 NR rcp step."""
    e = cute.math.exp2(x * Float32(-1.4426950408889634), fastmath=True)
    d = Float32(1.0) + e
    r = cute.arch.rcp_approx(d)
    r = r * (Float32(2.0) - d * r)
    return r


@cute.jit
def _clamped_relu2_accurate(
    x: Float32,
    clamp_scale: Float32,
    inv_clamp_scale: Float32,
    *,
    round_before_square: cutlass.Constexpr[bool],
) -> Float32:
    """High-accuracy clamped squared-ReLU with zero small-u cancellation (<1.5 ULP FP32).

    - ``round_before_square=True`` matches ``b12x.moe.fused_moe`` routed experts:
      ``relu(bf16(scale * tanh(x / scale)))^2``.
    - ``round_before_square=False`` matches ``mistral5.mlp`` shared experts:
      ``bf16(relu(scale * tanh(x / scale))^2)``.
    """
    out = Float32(0.0)
    if x > Float32(0.0):
        u = x * inv_clamp_scale
        th = Float32(1.0)
        if u < Float32(0.625):
            # [7/6] Pade approximant: < 2e-11 error on [0, 0.625] (zero cancellation).
            z = u * u
            num = u * (
                Float32(135135.0) + z * (Float32(17325.0) + z * (Float32(378.0) + z))
            )
            den = Float32(135135.0) + z * (
                Float32(62370.0) + z * (Float32(3150.0) + z * Float32(28.0))
            )
            r = cute.arch.rcp_approx(den)
            r = r * (Float32(2.0) - den * r)
            th = num * r
        elif u < Float32(9.0):
            # u >= 0.625 => e2 <= 0.286 => (1 - e2) >= 0.714 (zero cancellation).
            e2 = cute.math.exp2(u * Float32(-2.8853900817779268), fastmath=True)
            den = Float32(1.0) + e2
            r = cute.arch.rcp_approx(den)
            r = r * (Float32(2.0) - den * r)
            th = (Float32(1.0) - e2) * r
        c = clamp_scale * th
        if const_expr(round_before_square):
            c = round_satfinite_bf16_f32(c)
            rg = fmax_f32(c, Float32(0.0))
            out = rg * rg
        else:
            rg = fmax_f32(c, Float32(0.0))
            out = round_satfinite_bf16_f32(rg * rg)
    return out


@cute.jit
def _is_row_active(
    row: Int32,
    rows: Int32,
    valid_or_pos_base: Int64,
    *,
    active_mode: cutlass.Constexpr[int],
) -> cutlass.Boolean:
    ok = row < rows
    if const_expr(active_mode == M5_ACTIVE_VALID_TOKENS_I32):
        vt = ld_global_cg_i32(valid_or_pos_base)
        ok = ok and (row < vt)
    elif const_expr(active_mode == M5_ACTIVE_VALID_TOKENS_I64):
        vt = _ld_global_cg_i64(valid_or_pos_base)
        ok = ok and (Int64(row) < vt)
    elif const_expr(active_mode == M5_ACTIVE_POSITIONS_I64):
        if ok:
            pos = _ld_global_cg_i64(valid_or_pos_base + Int64(row) * Int64(8))
            ok = pos >= Int64(0)
    return ok


@dsl_user_op
def _st_global_f32_as_bf16(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; st.global.u16 [$0], b; }",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_v4_u32(
    addr: Int64, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@cute.jit
def _tree_grid_barrier(
    sync_cnt_ptr: cute.Pointer,
    sync_sense_ptr: cute.Pointer,
    sync_tree_ptr: cute.Pointer,
    phase_slot: cutlass.Constexpr[int],
    replay_tag: Int32,
    cta: Int32,
    tid: Int32,
    grid_ctas: Int32,
    *,
    do_fence: cutlass.Constexpr[bool] = True,
    slot_stride_bytes: cutlass.Constexpr[int] = 128,
) -> None:
    """16-bucket 2-level self-resetting monotonic-tag persistent tree grid barrier.

    Splits 564-CTA atomic contention across 16 cache-line-isolated L2 buckets (~35 CTAs/bucket),
    100% deadlock-free and self-resetting for ANY ``grid_ctas >= 1``.
    """
    if const_expr(do_fence):
        fence_acq_rel_gpu()
    cute.arch.sync_threads()
    if tid == Int32(0):
        b = cta & Int32(15)
        b_exp = (grid_ctas - b + Int32(15)) >> Int32(4)
        act_b = cutlass.min(grid_ctas, Int32(16))
        tree_addr = (
            Int64(sync_tree_ptr.toint())
            + Int64(phase_slot * 16 * 128)
            + Int64(b * Int32(128))
        )
        root_addr = Int64(sync_cnt_ptr.toint()) + Int64(phase_slot * slot_stride_bytes)
        s_addr = Int64(sync_sense_ptr.toint()) + Int64(phase_slot * slot_stride_bytes)
        prev_b = _atomic_add_acq_rel_gpu_i32(tree_addr, Int32(1))
        if prev_b == b_exp - Int32(1):
            _st_relaxed_gpu_i32(tree_addr, Int32(0))
            prev_r = _atomic_add_acq_rel_gpu_i32(root_addr, Int32(1))
            if prev_r == act_b - Int32(1):
                _st_relaxed_gpu_i32(root_addr, Int32(0))
                st_global_release_i32(s_addr, replay_tag)
            else:
                _spin_wait_eq_i32(s_addr, replay_tag)
        else:
            _spin_wait_eq_i32(s_addr, replay_tag)
    cute.arch.sync_threads()


@cute.jit
def _bf16_v8_dot_row1(
    x_base: Int64,
    w_row_ptr: Int64,
    lane_g: Int32,
    *,
    in_features: cutlass.Constexpr[int],
    group_lanes: cutlass.Constexpr[int],
) -> Float32:
    """Coalesced 2-load-ILP LDG.E.256 (v8) BF16 row dot product for M==1 (0 SMEM, 0 barriers!)."""
    n_v8 = in_features // 16
    a0 = Float32(0.0)
    v = lane_g
    pw = ld_global_nc_noalloc_evict_first_v8_b32(w_row_ptr + Int64(v) * Int64(32))
    while v < Int32(n_v8):
        off_b = Int64(v) * Int64(32)
        v_nxt = v + Int32(group_lanes)
        x0, x1, x2, x3 = ld_global_v4_u32(x_base + off_b)
        x4, x5, x6, x7 = ld_global_v4_u32(x_base + off_b + Int64(16))
        pw_nxt = pw
        if v_nxt < Int32(n_v8):
            pw_nxt = ld_global_nc_noalloc_evict_first_v8_b32(
                w_row_ptr + Int64(v_nxt) * Int64(32)
            )
        a0 = _bf16x2_dot4_f32(a0, pw[0], pw[1], pw[2], pw[3], x0, x1, x2, x3)
        a0 = _bf16x2_dot4_f32(a0, pw[4], pw[5], pw[6], pw[7], x4, x5, x6, x7)
        pw = pw_nxt
        v = v_nxt
    if const_expr(group_lanes == 32):
        return _warp_reduce_sum_f32(a0)
    if const_expr(group_lanes == 8):
        a0 = a0 + Float32(cute.arch.shuffle_sync_bfly(a0, offset=4))
        a0 = a0 + Float32(cute.arch.shuffle_sync_bfly(a0, offset=2))
        a0 = a0 + Float32(cute.arch.shuffle_sync_bfly(a0, offset=1))
        return a0
    return _halfwarp_reduce_sum_f32(a0)


@cute.jit
def _bf16_v4_dot_row1(
    x_base: Int64,
    w_row_ptr: Int64,
    lane_g: Int32,
    *,
    in_features: cutlass.Constexpr[int],
    group_lanes: cutlass.Constexpr[int],
) -> Float32:
    """Coalesced LDG.E.128 (v4) BF16 row dot product for M==1 (e.g. up_proj K=384)."""
    n_v4 = in_features // 8
    l2_pol = create_l2_evict_first_policy()
    a0 = Float32(0.0)
    v = lane_g
    while v < Int32(n_v4):
        off_b = Int64(v) * Int64(16)
        w0, w1, w2, w3 = _ld_global_nc_l2_evict_v4_u32_ro(w_row_ptr + off_b, l2_pol)
        x0, x1, x2, x3 = ld_global_v4_u32(x_base + off_b)
        a0 = _bf16x2_dot4_f32(a0, w0, w1, w2, w3, x0, x1, x2, x3)
        v += Int32(group_lanes)
    return _halfwarp_reduce_sum_f32(a0)


@cute.jit
def _bf16_fast_gemv_n16_row1_cta(
    x_ptr: cute.Pointer,
    w_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    smem_base: Int32,
    n16_tile: Int32,
    tid: Int32,
    *,
    in_features: cutlass.Constexpr[int],
    out_features: cutlass.Constexpr[int],
    add_bias_ptr: cute.Pointer | None = None,
    has_add_residual: cutlass.Constexpr[bool] = False,
    push_tile_ar: cutlass.Constexpr[bool] = False,
    slot_table: cute.Pointer | None = None,
    region_bytes: Int64 = Int64(0),
    shard_packs: Int64 = Int64(0),
    bank_off_packs: Int64 = Int64(0),
    rank: Int32 = Int32(0),
    world_size: cutlass.Constexpr[int] = 1,
    ar_transport: cutlass.Constexpr[str] = "oneshot",
    valid_or_pos_base: Int64 = Int64(0),
    active_mode: cutlass.Constexpr[int] = M5_ACTIVE_ALL,
) -> None:
    """Coalesced half-warp-per-row BF16 GEMV for M==1 (16 rows / CTA, 2 rows / half-warp)."""
    hw = tid >> Int32(4)
    l16 = tid & Int32(15)
    first_n = n16_tile * Int32(16)
    x_base = Int64(x_ptr.toint())
    w_base = Int64(w_ptr.toint())
    out_base = Int64(out_ptr.toint())
    add_base = (
        Int64(0) if const_expr(not has_add_residual) else Int64(add_bias_ptr.toint())
    )
    w_row_b = Int64(in_features * 2)

    ep_smem = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((16,)),
    )

    for sub in cutlass.range_constexpr(2):
        loc_n = hw + Int32(sub * 8)
        w_row_ptr = w_base + Int64(first_n + loc_n) * w_row_b
        if const_expr(in_features % 256 == 0):
            a0 = _bf16_v8_dot_row1(
                x_base, w_row_ptr, l16, in_features=in_features, group_lanes=16
            )
        else:
            a0 = _bf16_v4_dot_row1(
                x_base, w_row_ptr, l16, in_features=in_features, group_lanes=16
            )
        if l16 == Int32(0):
            ep_smem[loc_n] = a0
    cute.arch.sync_threads()

    if tid < Int32(2):
        half_n = tid
        eb = half_n * Int32(8)
        f0, f1 = ep_smem[eb], ep_smem[eb + Int32(1)]
        f2, f3 = ep_smem[eb + Int32(2)], ep_smem[eb + Int32(3)]
        f4, f5 = ep_smem[eb + Int32(4)], ep_smem[eb + Int32(5)]
        f6, f7 = ep_smem[eb + Int32(6)], ep_smem[eb + Int32(7)]
        col8 = first_n + half_n * Int32(8)
        elem_off = Int64(col8)
        if const_expr(has_add_residual):
            r0, r1, r2, r3 = ld_global_v4_u32(add_base + elem_off * Int64(2))
            b0, b1 = unpack_bf16x2(r0)
            b2, b3 = unpack_bf16x2(r1)
            b4, b5 = unpack_bf16x2(r2)
            b6, b7 = unpack_bf16x2(r3)
            f0, f1 = f0 + b0, f1 + b1
            f2, f3 = f2 + b2, f3 + b3
            f4, f5 = f4 + b4, f5 + b5
            f6, f7 = f6 + b6, f7 + b7
        p0 = pack_f32x2_to_bfloat2(f0, f1)
        p1 = pack_f32x2_to_bfloat2(f2, f3)
        p2 = pack_f32x2_to_bfloat2(f4, f5)
        p3 = pack_f32x2_to_bfloat2(f6, f7)
        st_global_v4_u32(out_base + elem_off * Int64(2), p0, p1, p2, p3)
        if const_expr(push_tile_ar and world_size > 1):
            if _is_row_active(
                Int32(0), Int32(1), valid_or_pos_base, active_mode=active_mode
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
                        col8 >> Int32(7),
                        p0,
                        p1,
                        p2,
                        p3,
                        rank,
                        world_size,
                    )
    cute.arch.sync_threads()


# ---------------------------------------------------------------------------
# Reusable BF16 TC GEMM Primitives (SmallM 4-warp & MidM 8-warp, 0 spills!)
# ---------------------------------------------------------------------------


@cute.jit
def _bf16_gemm_n16_cta(
    x_ptr: cute.Pointer,
    w_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    partials_ptr: cute.Pointer,
    flags_ptr: cute.Pointer,
    smem_base: Int32,
    smem_flag: cute.Tensor,
    n16_tile: Int32,
    k_split: Int32,
    tid: Int32,
    rows: Int32,
    *,
    in_features: cutlass.Constexpr[int],
    out_features: cutlass.Constexpr[int],
    split_k: cutlass.Constexpr[int],
    is_small_m: cutlass.Constexpr[bool],
    max_tokens: cutlass.Constexpr[int],
    out_is_f32: cutlass.Constexpr[bool],
    add_bias_ptr: cute.Pointer | None = None,
    has_add_residual: cutlass.Constexpr[bool] = False,
    signal_done_counter_slot: cutlass.Constexpr[int] = -1,
    signal_done_sense_slot: cutlass.Constexpr[int] = -1,
    expected_sense: Int32 = Int32(0),
    flag_stride_bytes: cutlass.Constexpr[int] = 128,
    push_tile_ar: cutlass.Constexpr[bool] = False,
    slot_table: cute.Pointer | None = None,
    region_bytes: Int64 = Int64(0),
    shard_packs: Int64 = Int64(0),
    bank_off_packs: Int64 = Int64(0),
    rank: Int32 = Int32(0),
    world_size: cutlass.Constexpr[int] = 1,
    ar_transport: cutlass.Constexpr[str] = "oneshot",
    valid_or_pos_base: Int64 = Int64(0),
    active_mode: cutlass.Constexpr[int] = M5_ACTIVE_ALL,
) -> None:
    """Coalesced 16B-XOR-swizzled BF16 TC GEMM for one N16 tile.

    - SmallM (4 warps, M<=16): 3-stage K128 ring (24,576 B SMEM), each warp owns
      one K32 quarter across both m8 row tiles (8 float accumulators, 0 spills!).
    - MidM (8 warps, M<=128): 3-stage (M<=64) or 2-stage (M<=128) K64 ring
      (<=36,864 B SMEM), each warp owns 1 or 2 m8 row tiles (<=8 float accs).
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    first_n = n16_tile * Int32(16)
    n_blocks = out_features // 16

    x_base = Int64(x_ptr.toint())
    w_base = Int64(w_ptr.toint())
    out_base = Int64(out_ptr.toint())
    add_base = (
        Int64(0) if const_expr(not has_add_residual) else Int64(add_bias_ptr.toint())
    )
    part_base = Int64(partials_ptr.toint())
    flag_base = Int64(flags_ptr.toint())
    x_row_bytes = Int64(in_features * 2)
    w_row_bytes = Int64(in_features * 2)
    l2_pol = create_l2_evict_first_policy()

    m_tiles = (rows + Int32(7)) >> Int32(3)

    if const_expr(is_small_m):
        # 3-stage cp.async K128 SMEM ring (24,576 B, 0 spills, 0-way bank-conflict swizzle):
        # W[16, 128] (4,096 B) + X[16, 128] (4,096 B) = 8,192 B/stage x 3 = 24,576 B.
        # Each of the 4 warps owns one K32 quarter across both m8 row tiles (8 float accs).
        total_k128 = in_features // 128
        k_beg = (k_split * Int32(total_k128)) // Int32(split_k)
        k_end = ((k_split + Int32(1)) * Int32(total_k128)) // Int32(split_k)
        n_k = k_end - k_beg
        w_bytes = 16 * 256
        x_bytes = 16 * 256
        st_stride = w_bytes + x_bytes
        rl = tid >> Int32(4)
        cp_col16 = tid & Int32(15)
        r_xor = ((rl & Int32(1)) << Int32(2)) | (rl >> Int32(1))
        sw = (rl << Int32(8)) + ((cp_col16 ^ r_xor) << Int32(4))
        g_sw_w = (((group & Int32(1)) << Int32(2)) | (group >> Int32(1))) << Int32(4)

        has_mt1 = rows > Int32(8)
        r_s0 = cutlass.min(group, rows - Int32(1))
        r_s1 = cutlass.min(Int32(8) + group, rows - Int32(1))
        g_sw_x0 = (
            ((r_s0 & Int32(1)) << Int32(2)) | ((r_s0 & Int32(7)) >> Int32(1))
        ) << Int32(4)
        g_sw_x1 = (
            ((r_s1 & Int32(1)) << Int32(2)) | ((r_s1 & Int32(7)) >> Int32(1))
        ) << Int32(4)

        for pre_s in cutlass.range_constexpr(2):
            if Int32(pre_s) < n_k:
                st_ptr = smem_base + Int32(pre_s * st_stride)
                k_b = (k_beg + Int32(pre_s)) * Int32(256)
                col_b = Int64(k_b + (cp_col16 << Int32(4)))
                cp_async4_shared_global_l2hint(
                    st_ptr + sw,
                    w_base + Int64(first_n + rl) * w_row_bytes + col_b,
                    l2_pol,
                )
                cp_async4_shared_global_l2hint(
                    st_ptr + Int32(2048) + sw,
                    w_base + Int64(first_n + Int32(8) + rl) * w_row_bytes + col_b,
                    l2_pol,
                )
                if rl < rows:
                    cp_async4_shared_global_l2hint(
                        st_ptr + Int32(w_bytes) + sw,
                        x_base + Int64(rl) * x_row_bytes + col_b,
                        l2_pol,
                    )
                if (rl + Int32(8)) < rows:
                    cp_async4_shared_global_l2hint(
                        st_ptr + Int32(w_bytes + 2048) + sw,
                        x_base + Int64(rl + Int32(8)) * x_row_bytes + col_b,
                        l2_pol,
                    )
                cute.arch.cp_async_commit_group()

        a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        off_base = (warp << Int32(6)) + (quad << Int32(4))
        off_w = off_base ^ g_sw_w
        off_x0 = off_base ^ g_sw_x0
        off_x1 = off_base ^ g_sw_x1
        step = Int32(0)
        cur_st = Int32(0)
        while step < n_k:
            cur_ptr = smem_base + cur_st * Int32(st_stride)
            pf_step = step + Int32(2)
            pf_st = cur_st - Int32(1)
            if pf_st < Int32(0):
                pf_st = Int32(2)
            if pf_step < n_k:
                pf_ptr = smem_base + pf_st * Int32(st_stride)
                k_b = (k_beg + pf_step) * Int32(256)
                col_b = Int64(k_b + (cp_col16 << Int32(4)))
                cp_async4_shared_global_l2hint(
                    pf_ptr + sw,
                    w_base + Int64(first_n + rl) * w_row_bytes + col_b,
                    l2_pol,
                )
                cp_async4_shared_global_l2hint(
                    pf_ptr + Int32(2048) + sw,
                    w_base + Int64(first_n + Int32(8) + rl) * w_row_bytes + col_b,
                    l2_pol,
                )
                if rl < rows:
                    cp_async4_shared_global_l2hint(
                        pf_ptr + Int32(w_bytes) + sw,
                        x_base + Int64(rl) * x_row_bytes + col_b,
                        l2_pol,
                    )
                if (rl + Int32(8)) < rows:
                    cp_async4_shared_global_l2hint(
                        pf_ptr + Int32(w_bytes + 2048) + sw,
                        x_base + Int64(rl + Int32(8)) * x_row_bytes + col_b,
                        l2_pol,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(2)
            else:
                if n_k - Int32(1) - step >= Int32(1):
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            wa0, wa1, wa2, wa3 = ld_shared_v4_u32(cur_ptr + (group << Int32(8)) + off_w)
            wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
                cur_ptr + ((group + Int32(8)) << Int32(8)) + off_w
            )
            x0_0, x0_1, x0_2, x0_3 = ld_shared_v4_u32(
                cur_ptr + Int32(w_bytes) + (r_s0 << Int32(8)) + off_x0
            )
            a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                a00, a01, a02, a03, wa0, wb0, wa1, wb1, x0_0, x0_1
            )
            a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                a00, a01, a02, a03, wa2, wb2, wa3, wb3, x0_2, x0_3
            )
            if has_mt1:
                x1_0, x1_1, x1_2, x1_3 = ld_shared_v4_u32(
                    cur_ptr + Int32(w_bytes) + (r_s1 << Int32(8)) + off_x1
                )
                a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                    a10, a11, a12, a13, wa0, wb0, wa1, wb1, x1_0, x1_1
                )
                a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                    a10, a11, a12, a13, wa2, wb2, wa3, wb3, x1_2, x1_3
                )
            cute.arch.sync_threads()
            step += Int32(1)
            cur_st += Int32(1)
            if cur_st == Int32(3):
                cur_st = Int32(0)

        # Reduce across 4 K-warps in epilogue SMEM (2 * 4 * 128 floats = 4,096 B).
        ep_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((8 * 128,)),
        )
        r_lo = quad * Int32(2)
        wb0_s = warp * Int32(128)
        ep_smem[wb0_s + r_lo * Int32(16) + group] = a00
        ep_smem[wb0_s + (r_lo + Int32(1)) * Int32(16) + group] = a01
        ep_smem[wb0_s + r_lo * Int32(16) + group + Int32(8)] = a02
        ep_smem[wb0_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = a03
        if has_mt1:
            wb1_s = (Int32(4) + warp) * Int32(128)
            ep_smem[wb1_s + r_lo * Int32(16) + group] = a10
            ep_smem[wb1_s + (r_lo + Int32(1)) * Int32(16) + group] = a11
            ep_smem[wb1_s + r_lo * Int32(16) + group + Int32(8)] = a12
            ep_smem[wb1_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = a13
        cute.arch.sync_threads()

        # Emit per-row outputs (tid < 32 handles rows 0..15 x 2 halves of 8 cols, or 64 threads for F32 v4).
        if const_expr(split_k == 1):
            if const_expr(out_is_f32):
                if tid < Int32(64):
                    r_abs = tid >> Int32(2)
                    q4 = (tid & Int32(3)) * Int32(4)
                    if r_abs < rows:
                        mt_c = r_abs >> Int32(3)
                        lr = r_abs & Int32(7)
                        base_e = mt_c * Int32(512) + lr * Int32(16) + q4
                        s0 = (
                            ep_smem[base_e]
                            + ep_smem[base_e + Int32(128)]
                            + ep_smem[base_e + Int32(256)]
                            + ep_smem[base_e + Int32(384)]
                        )
                        s1 = (
                            ep_smem[base_e + Int32(1)]
                            + ep_smem[base_e + Int32(129)]
                            + ep_smem[base_e + Int32(257)]
                            + ep_smem[base_e + Int32(385)]
                        )
                        s2 = (
                            ep_smem[base_e + Int32(2)]
                            + ep_smem[base_e + Int32(130)]
                            + ep_smem[base_e + Int32(258)]
                            + ep_smem[base_e + Int32(386)]
                        )
                        s3 = (
                            ep_smem[base_e + Int32(3)]
                            + ep_smem[base_e + Int32(131)]
                            + ep_smem[base_e + Int32(259)]
                            + ep_smem[base_e + Int32(387)]
                        )
                        st_global_v4_f32(
                            out_base
                            + (Int64(r_abs) * Int64(out_features) + Int64(first_n + q4))
                            * Int64(4),
                            s0,
                            s1,
                            s2,
                            s3,
                        )
            else:
                # 32 threads: each handles 1 row x 8 BF16 cols (16B pack).
                if tid < Int32(32):
                    r_abs = tid >> Int32(1)
                    half_n = tid & Int32(1)
                    if r_abs < rows:
                        mt_c = r_abs >> Int32(3)
                        lr = r_abs & Int32(7)
                        base_e = mt_c * Int32(512) + lr * Int32(16) + half_n * Int32(8)
                        f0 = (
                            ep_smem[base_e]
                            + ep_smem[base_e + Int32(128)]
                            + ep_smem[base_e + Int32(256)]
                            + ep_smem[base_e + Int32(384)]
                        )
                        f1 = (
                            ep_smem[base_e + Int32(1)]
                            + ep_smem[base_e + Int32(129)]
                            + ep_smem[base_e + Int32(257)]
                            + ep_smem[base_e + Int32(385)]
                        )
                        f2 = (
                            ep_smem[base_e + Int32(2)]
                            + ep_smem[base_e + Int32(130)]
                            + ep_smem[base_e + Int32(258)]
                            + ep_smem[base_e + Int32(386)]
                        )
                        f3 = (
                            ep_smem[base_e + Int32(3)]
                            + ep_smem[base_e + Int32(131)]
                            + ep_smem[base_e + Int32(259)]
                            + ep_smem[base_e + Int32(387)]
                        )
                        f4 = (
                            ep_smem[base_e + Int32(4)]
                            + ep_smem[base_e + Int32(132)]
                            + ep_smem[base_e + Int32(260)]
                            + ep_smem[base_e + Int32(388)]
                        )
                        f5 = (
                            ep_smem[base_e + Int32(5)]
                            + ep_smem[base_e + Int32(133)]
                            + ep_smem[base_e + Int32(261)]
                            + ep_smem[base_e + Int32(389)]
                        )
                        f6 = (
                            ep_smem[base_e + Int32(6)]
                            + ep_smem[base_e + Int32(134)]
                            + ep_smem[base_e + Int32(262)]
                            + ep_smem[base_e + Int32(390)]
                        )
                        f7 = (
                            ep_smem[base_e + Int32(7)]
                            + ep_smem[base_e + Int32(135)]
                            + ep_smem[base_e + Int32(263)]
                            + ep_smem[base_e + Int32(391)]
                        )
                        col8 = first_n + half_n * Int32(8)
                        elem_off = Int64(r_abs) * Int64(out_features) + Int64(col8)
                        if const_expr(has_add_residual):
                            r0, r1, r2, r3 = ld_global_v4_u32(
                                add_base + elem_off * Int64(2)
                            )
                            b0, b1 = unpack_bf16x2(r0)
                            b2, b3 = unpack_bf16x2(r1)
                            b4, b5 = unpack_bf16x2(r2)
                            b6, b7 = unpack_bf16x2(r3)
                            f0, f1 = f0 + b0, f1 + b1
                            f2, f3 = f2 + b2, f3 + b3
                            f4, f5 = f4 + b4, f5 + b5
                            f6, f7 = f6 + b6, f7 + b7
                        p0 = pack_f32x2_to_bfloat2(f0, f1)
                        p1 = pack_f32x2_to_bfloat2(f2, f3)
                        p2 = pack_f32x2_to_bfloat2(f4, f5)
                        p3 = pack_f32x2_to_bfloat2(f6, f7)
                        st_global_v4_u32(out_base + elem_off * Int64(2), p0, p1, p2, p3)
                        if const_expr(push_tile_ar and world_size > 1):
                            if _is_row_active(
                                r_abs,
                                rows,
                                valid_or_pos_base,
                                active_mode=active_mode,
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
                                        col8 >> Int32(7),
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        rank,
                                        world_size,
                                    )
        else:
            # Write FP32 split-K partials: [n_blocks, split_k, m_tiles, 128].
            if tid < Int32(64):
                r_abs = tid >> Int32(2)
                q4 = (tid & Int32(3)) * Int32(4)
                if r_abs < rows:
                    mt_c = r_abs >> Int32(3)
                    lr = r_abs & Int32(7)
                    base_e = mt_c * Int32(512) + lr * Int32(16) + q4
                    s0 = (
                        ep_smem[base_e]
                        + ep_smem[base_e + Int32(128)]
                        + ep_smem[base_e + Int32(256)]
                        + ep_smem[base_e + Int32(384)]
                    )
                    s1 = (
                        ep_smem[base_e + Int32(1)]
                        + ep_smem[base_e + Int32(129)]
                        + ep_smem[base_e + Int32(257)]
                        + ep_smem[base_e + Int32(385)]
                    )
                    s2 = (
                        ep_smem[base_e + Int32(2)]
                        + ep_smem[base_e + Int32(130)]
                        + ep_smem[base_e + Int32(258)]
                        + ep_smem[base_e + Int32(386)]
                    )
                    s3 = (
                        ep_smem[base_e + Int32(3)]
                        + ep_smem[base_e + Int32(131)]
                        + ep_smem[base_e + Int32(259)]
                        + ep_smem[base_e + Int32(387)]
                    )
                    sp_off = (
                        (Int64(n16_tile) * Int64(split_k) + Int64(k_split))
                        * Int64(m_tiles)
                        + Int64(mt_c)
                    ) * Int64(128) + Int64(lr * Int32(16) + q4)
                    st_global_v4_f32(part_base + sp_off * Int64(4), s0, s1, s2, s3)
        cute.arch.sync_threads()
    else:
        # MidM (8 warps, M<=128): K64 ring matching router_midm_smem_x_n16_cta.
        total_k64 = in_features // 64
        k_beg = (k_split * Int32(total_k64)) // Int32(split_k)
        k_end = ((k_split + Int32(1)) * Int32(total_k64)) // Int32(split_k)
        n_k = k_end - k_beg
        m_cap = 64 if const_expr(max_tokens <= 64) else 128
        m_per_w = 1 if const_expr(max_tokens <= 64) else 2
        n_st = 3 if const_expr(m_cap <= 64) else 2
        w_bytes = 16 * 128
        x_bytes = m_cap * 128
        st_stride = w_bytes + x_bytes
        x_chunks32 = m_cap // 32
        rl = tid >> Int32(3)
        cp_col16 = tid & Int32(7)
        sw = (rl << Int32(7)) + ((cp_col16 ^ (rl & Int32(7))) << Int32(4))
        g_sw_w = group << Int32(4)

        mt0 = warp
        mt1 = warp + Int32(8)
        has_mt0 = mt0 < m_tiles
        has_mt1 = (
            (mt1 < m_tiles) if const_expr(m_per_w == 2) else cutlass.Boolean(False)
        )
        r_s0 = cutlass.min(mt0 * Int32(8) + group, rows - Int32(1))
        r_s1 = cutlass.min(mt1 * Int32(8) + group, rows - Int32(1))
        g_sw_x0 = (r_s0 & Int32(7)) << Int32(4)
        g_sw_x1 = (r_s1 & Int32(7)) << Int32(4)

        for pre_s in cutlass.range_constexpr(n_st - 1):
            if Int32(pre_s) < n_k:
                st_ptr = smem_base + Int32(pre_s * st_stride)
                k_b = (k_beg + Int32(pre_s)) * Int32(128)
                if tid < Int32(128):
                    cp_async4_shared_global_l2hint(
                        st_ptr + sw,
                        w_base
                        + Int64(first_n + rl) * w_row_bytes
                        + Int64(k_b + (cp_col16 << Int32(4))),
                        l2_pol,
                    )
                for xc in cutlass.range_constexpr(x_chunks32):
                    xr = Int32(xc * 32) + rl
                    if xr < rows:
                        cp_async4_shared_global_l2hint(
                            st_ptr + Int32(w_bytes + xc * 4096) + sw,
                            x_base
                            + Int64(xr) * x_row_bytes
                            + Int64(k_b + (cp_col16 << Int32(4))),
                            l2_pol,
                        )
                cute.arch.cp_async_commit_group()

        a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        step = Int32(0)
        cur_st = Int32(0)
        while step < n_k:
            cur_ptr = smem_base + cur_st * Int32(st_stride)
            pf_step = step + Int32(n_st - 1)
            pf_st = cur_st - Int32(1)
            if pf_st < Int32(0):
                pf_st = Int32(n_st - 1)
            if pf_step < n_k:
                pf_ptr = smem_base + pf_st * Int32(st_stride)
                k_b = (k_beg + pf_step) * Int32(128)
                if tid < Int32(128):
                    cp_async4_shared_global_l2hint(
                        pf_ptr + sw,
                        w_base
                        + Int64(first_n + rl) * w_row_bytes
                        + Int64(k_b + (cp_col16 << Int32(4))),
                        l2_pol,
                    )
                for xc in cutlass.range_constexpr(x_chunks32):
                    xr = Int32(xc * 32) + rl
                    if xr < rows:
                        cp_async4_shared_global_l2hint(
                            pf_ptr + Int32(w_bytes + xc * 4096) + sw,
                            x_base
                            + Int64(xr) * x_row_bytes
                            + Int64(k_b + (cp_col16 << Int32(4))),
                            l2_pol,
                        )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(n_st - 1)
            else:
                if const_expr(n_st == 3):
                    if n_k - Int32(1) - step >= Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                else:
                    cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if has_mt0:
                for h32 in cutlass.range_constexpr(2):
                    off_base = Int32(h32 * 64) + (quad << Int32(4))
                    off_w = off_base ^ g_sw_w
                    wa0, wa1, wa2, wa3 = ld_shared_v4_u32(
                        cur_ptr + (group << Int32(7)) + off_w
                    )
                    wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + off_w
                    )
                    x0_0, x0_1, x0_2, x0_3 = ld_shared_v4_u32(
                        cur_ptr
                        + Int32(w_bytes)
                        + (r_s0 << Int32(7))
                        + (off_base ^ g_sw_x0)
                    )
                    a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                        a00, a01, a02, a03, wa0, wb0, wa1, wb1, x0_0, x0_1
                    )
                    a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                        a00, a01, a02, a03, wa2, wb2, wa3, wb3, x0_2, x0_3
                    )
                    if const_expr(m_per_w == 2):
                        if has_mt1:
                            x1_0, x1_1, x1_2, x1_3 = ld_shared_v4_u32(
                                cur_ptr
                                + Int32(w_bytes)
                                + (r_s1 << Int32(7))
                                + (off_base ^ g_sw_x1)
                            )
                            a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                                a10, a11, a12, a13, wa0, wb0, wa1, wb1, x1_0, x1_1
                            )
                            a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                                a10, a11, a12, a13, wa2, wb2, wa3, wb3, x1_2, x1_3
                            )
            cute.arch.sync_threads()
            step += Int32(1)
            cur_st += Int32(1)
            if cur_st == Int32(n_st):
                cur_st = Int32(0)

        ep_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((8 * 128,)),
        )
        for mp in cutlass.range_constexpr(m_per_w):
            if has_mt0 if const_expr(mp == 0) else has_mt1:
                mt_c = mt0 if const_expr(mp == 0) else mt1
                wb = warp * Int32(128)
                r_lo = quad * Int32(2)
                ep_smem[wb + r_lo * Int32(16) + group] = (
                    a00 if const_expr(mp == 0) else a10
                )
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group] = (
                    a01 if const_expr(mp == 0) else a11
                )
                ep_smem[wb + r_lo * Int32(16) + group + Int32(8)] = (
                    a02 if const_expr(mp == 0) else a12
                )
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = (
                    a03 if const_expr(mp == 0) else a13
                )
                cute.arch.sync_warp()
                if const_expr(split_k == 1):
                    if const_expr(out_is_f32):
                        lr = lane >> Int32(2)
                        q4 = (lane & Int32(3)) * Int32(4)
                        r_abs = mt_c * Int32(8) + lr
                        if r_abs < rows:
                            e4 = lane * Int32(4)
                            st_global_v4_f32(
                                out_base
                                + (
                                    Int64(r_abs) * Int64(out_features)
                                    + Int64(first_n + q4)
                                )
                                * Int64(4),
                                ep_smem[wb + e4],
                                ep_smem[wb + e4 + Int32(1)],
                                ep_smem[wb + e4 + Int32(2)],
                                ep_smem[wb + e4 + Int32(3)],
                            )
                    else:
                        if lane < Int32(16):
                            lr = lane >> Int32(1)
                            half_n = lane & Int32(1)
                            r_abs = mt_c * Int32(8) + lr
                            if r_abs < rows:
                                eb = wb + lr * Int32(16) + half_n * Int32(8)
                                f0, f1 = ep_smem[eb], ep_smem[eb + Int32(1)]
                                f2, f3 = ep_smem[eb + Int32(2)], ep_smem[eb + Int32(3)]
                                f4, f5 = ep_smem[eb + Int32(4)], ep_smem[eb + Int32(5)]
                                f6, f7 = ep_smem[eb + Int32(6)], ep_smem[eb + Int32(7)]
                                col8 = first_n + half_n * Int32(8)
                                elem_off = Int64(r_abs) * Int64(out_features) + Int64(
                                    col8
                                )
                                if const_expr(has_add_residual):
                                    r0, r1, r2, r3 = ld_global_v4_u32(
                                        add_base + elem_off * Int64(2)
                                    )
                                    b0, b1 = unpack_bf16x2(r0)
                                    b2, b3 = unpack_bf16x2(r1)
                                    b4, b5 = unpack_bf16x2(r2)
                                    b6, b7 = unpack_bf16x2(r3)
                                    f0, f1 = f0 + b0, f1 + b1
                                    f2, f3 = f2 + b2, f3 + b3
                                    f4, f5 = f4 + b4, f5 + b5
                                    f6, f7 = f6 + b6, f7 + b7
                                p0 = pack_f32x2_to_bfloat2(f0, f1)
                                p1 = pack_f32x2_to_bfloat2(f2, f3)
                                p2 = pack_f32x2_to_bfloat2(f4, f5)
                                p3 = pack_f32x2_to_bfloat2(f6, f7)
                                st_global_v4_u32(
                                    out_base + elem_off * Int64(2), p0, p1, p2, p3
                                )
                                if const_expr(push_tile_ar and world_size > 1):
                                    if _is_row_active(
                                        r_abs,
                                        rows,
                                        valid_or_pos_base,
                                        active_mode=active_mode,
                                    ):
                                        pidx = Int64(r_abs) * Int64(
                                            out_features // 8
                                        ) + Int64(col8 >> Int32(3))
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
                                                col8 >> Int32(7),
                                                p0,
                                                p1,
                                                p2,
                                                p3,
                                                rank,
                                                world_size,
                                            )
                else:
                    lr = lane >> Int32(2)
                    r_abs = mt_c * Int32(8) + lr
                    if r_abs < rows:
                        e4 = lane * Int32(4)
                        sp_off = (
                            (Int64(n16_tile) * Int64(split_k) + Int64(k_split))
                            * Int64(m_tiles)
                            + Int64(mt_c)
                        ) * Int64(128) + Int64(e4)
                        st_global_v4_f32(
                            part_base + sp_off * Int64(4),
                            ep_smem[wb + e4],
                            ep_smem[wb + e4 + Int32(1)],
                            ep_smem[wb + e4 + Int32(2)],
                            ep_smem[wb + e4 + Int32(3)],
                        )
        cute.arch.sync_threads()

    # Split-K reduction & optional tile-done signaling.
    if const_expr(split_k == 1):
        if const_expr(signal_done_counter_slot >= 0):
            if tid == Int32(0):
                fin_addr = flag_base + Int64(
                    signal_done_counter_slot * flag_stride_bytes
                )
                prev = _atomic_add_acq_rel_gpu_i32(fin_addr, Int32(1))
                if prev == Int32(n_blocks - 1):
                    _st_relaxed_gpu_i32(fin_addr, Int32(0))
                    st_global_release_i32(
                        flag_base + Int64(signal_done_sense_slot * flag_stride_bytes),
                        expected_sense,
                    )
            cute.arch.sync_threads()
    else:
        if tid == Int32(0):
            t_addr = flag_base + Int64(n16_tile) * Int64(flag_stride_bytes)
            prev_k = _atomic_add_acq_rel_gpu_i32(t_addr, Int32(1))
            if prev_k == Int32(split_k - 1):
                _st_relaxed_gpu_i32(t_addr, Int32(0))
                smem_flag[0] = Int32(1)
            else:
                smem_flag[0] = Int32(0)
        cute.arch.sync_threads()
        if smem_flag[0] != Int32(0):
            tile_sp_base = part_base + Int64(n16_tile) * Int64(split_k) * Int64(
                m_tiles
            ) * Int64(128 * 4)
            split_stride_bytes = Int64(m_tiles) * Int64(128 * 4)
            num_w = 4 if const_expr(is_small_m) else 8
            mt_r = warp
            while mt_r < m_tiles:
                lr = lane >> Int32(2)
                q4 = (lane & Int32(3)) * Int32(4)
                r_abs = mt_r * Int32(8) + lr
                if r_abs < rows:
                    s0, s1, s2, s3 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    e_off = Int64(mt_r * Int32(128) + lr * Int32(16) + q4) * Int64(4)
                    sp = Int32(0)
                    while sp < Int32(split_k):
                        v0, v1, v2, v3 = _ld_global_cg_v4_f32(
                            tile_sp_base + Int64(sp) * split_stride_bytes + e_off
                        )
                        s0, s1, s2, s3 = s0 + v0, s1 + v1, s2 + v2, s3 + v3
                        sp += Int32(1)
                    if const_expr(out_is_f32):
                        st_global_v4_f32(
                            out_base
                            + (Int64(r_abs) * Int64(out_features) + Int64(first_n + q4))
                            * Int64(4),
                            s0,
                            s1,
                            s2,
                            s3,
                        )
                    else:
                        p0 = pack_f32x2_to_bfloat2(s0, s1)
                        p1 = pack_f32x2_to_bfloat2(s2, s3)
                        st_global_v2_u32(
                            out_base
                            + (Int64(r_abs) * Int64(out_features) + Int64(first_n + q4))
                            * Int64(2),
                            p0,
                            p1,
                        )
                mt_r += Int32(num_w)
            cute.arch.sync_threads()
            if const_expr(signal_done_counter_slot >= 0):
                if tid == Int32(0):
                    fin_addr = flag_base + Int64(
                        signal_done_counter_slot * flag_stride_bytes
                    )
                    prev_n = _atomic_add_acq_rel_gpu_i32(fin_addr, Int32(1))
                    if prev_n == Int32(n_blocks - 1):
                        _st_relaxed_gpu_i32(fin_addr, Int32(0))
                        st_global_release_i32(
                            flag_base
                            + Int64(signal_done_sense_slot * flag_stride_bytes),
                            expected_sense,
                        )
                cute.arch.sync_threads()


@cute.jit
def _bf16_gemm_n32_cta(
    x_ptr: cute.Pointer,
    w_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    out_sf_ptr: cute.Pointer,
    partials_ptr: cute.Pointer,
    flags_ptr: cute.Pointer,
    smem_base: Int32,
    smem_flag: cute.Tensor,
    n32_tile: Int32,
    k_split: Int32,
    tid: Int32,
    rows: Int32,
    clamp_scale: Float32,
    inv_clamp_scale: Float32,
    *,
    in_features: cutlass.Constexpr[int],
    out_features: cutlass.Constexpr[int],
    split_k: cutlass.Constexpr[int],
    is_small_m: cutlass.Constexpr[bool],
    max_tokens: cutlass.Constexpr[int],
    epilogue_kind: cutlass.Constexpr[
        int
    ],  # 0=BF16, 1=BF16->MXFP8 (down_proj), 2=clamped_relu2->BF16 (sh_w1)
    flag_stride_bytes: cutlass.Constexpr[int] = 128,
) -> None:
    """Coalesced 16B-XOR-swizzled BF16 TC GEMM for one N32 tile (down_proj / shared.w1 / shared.w2).

    - SmallM (4 warps, M<=16): 3-stage K64 ring (18,432 B SMEM); warps 0,1 own N_lo
      (K32 halves 0,1) and warps 2,3 own N_hi (K32 halves 0,1) across both m8 tiles
      (8 float accumulators/warp, 0 spills!).
    - MidM (8 warps, M<=128): 3-stage (M<=64, 36,864 B) or 2-stage (M<=128, 40,960 B)
      K64 ring; each warp owns 1 or 2 m8 row tiles across all 32 cols (<=16 float accs).
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    first_n = n32_tile * Int32(32)

    x_base = Int64(x_ptr.toint())
    w_base = Int64(w_ptr.toint())
    out_base = Int64(out_ptr.toint())
    out_sf_base = Int64(out_sf_ptr.toint())
    part_base = Int64(partials_ptr.toint())
    flag_base = Int64(flags_ptr.toint())
    x_row_bytes = Int64(in_features * 2)
    w_row_bytes = Int64(in_features * 2)
    l2_pol = create_l2_evict_first_policy()

    total_k64 = in_features // 64
    k_beg = (k_split * Int32(total_k64)) // Int32(split_k)
    k_end = ((k_split + Int32(1)) * Int32(total_k64)) // Int32(split_k)
    n_k = k_end - k_beg
    m_tiles = (rows + Int32(7)) >> Int32(3)

    if const_expr(is_small_m):
        # 3-stage cp.async K64 SMEM ring (18,432 B, 0 spills, 0-way bank-conflict swizzle):
        # W[32, 64] (4,096 B) + X[16, 64] (2,048 B) = 6,144 B/stage x 3 = 18,432 B.
        # Warps (0,1) own N_lo[0..15] (K32 halves 0,1); warps (2,3) own N_hi[16..31]!
        w_bytes = 32 * 128
        x_bytes = 16 * 128
        st_stride = w_bytes + x_bytes
        rl = tid >> Int32(3)
        cp_col16 = tid & Int32(7)
        r_xor = ((rl & Int32(1)) << Int32(2)) | ((rl & Int32(7)) >> Int32(1))
        sw = (rl << Int32(7)) + ((cp_col16 ^ r_xor) << Int32(4))

        n_half = warp >> Int32(1)
        h32 = warp & Int32(1)
        g_sw_w = (((group & Int32(1)) << Int32(2)) | (group >> Int32(1))) << Int32(4)

        has_mt1 = rows > Int32(8)
        r_s0 = cutlass.min(group, rows - Int32(1))
        r_s1 = cutlass.min(Int32(8) + group, rows - Int32(1))
        g_sw_x0 = (
            ((r_s0 & Int32(1)) << Int32(2)) | ((r_s0 & Int32(7)) >> Int32(1))
        ) << Int32(4)
        g_sw_x1 = (
            ((r_s1 & Int32(1)) << Int32(2)) | ((r_s1 & Int32(7)) >> Int32(1))
        ) << Int32(4)

        for pre_s in cutlass.range_constexpr(2):
            if Int32(pre_s) < n_k:
                st_ptr = smem_base + Int32(pre_s * st_stride)
                k_b = (k_beg + Int32(pre_s)) * Int32(128)
                col_b = Int64(k_b + (cp_col16 << Int32(4)))
                cp_async4_shared_global_l2hint(
                    st_ptr + sw,
                    w_base + Int64(first_n + rl) * w_row_bytes + col_b,
                    l2_pol,
                )
                cp_async4_shared_global_l2hint(
                    st_ptr + Int32(2048) + sw,
                    w_base + Int64(first_n + Int32(16) + rl) * w_row_bytes + col_b,
                    l2_pol,
                )
                if rl < rows:
                    cp_async4_shared_global_l2hint(
                        st_ptr + Int32(w_bytes) + sw,
                        x_base + Int64(rl) * x_row_bytes + col_b,
                        l2_pol,
                    )
                cute.arch.cp_async_commit_group()

        a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        off_base = (h32 << Int32(6)) + (quad << Int32(4))
        off_w = off_base ^ g_sw_w
        off_x0 = off_base ^ g_sw_x0
        off_x1 = off_base ^ g_sw_x1
        w_r0 = (n_half << Int32(4)) + group
        step = Int32(0)
        cur_st = Int32(0)
        while step < n_k:
            cur_ptr = smem_base + cur_st * Int32(st_stride)
            pf_step = step + Int32(2)
            pf_st = cur_st - Int32(1)
            if pf_st < Int32(0):
                pf_st = Int32(2)
            if pf_step < n_k:
                pf_ptr = smem_base + pf_st * Int32(st_stride)
                k_b = (k_beg + pf_step) * Int32(128)
                col_b = Int64(k_b + (cp_col16 << Int32(4)))
                cp_async4_shared_global_l2hint(
                    pf_ptr + sw,
                    w_base + Int64(first_n + rl) * w_row_bytes + col_b,
                    l2_pol,
                )
                cp_async4_shared_global_l2hint(
                    pf_ptr + Int32(2048) + sw,
                    w_base + Int64(first_n + Int32(16) + rl) * w_row_bytes + col_b,
                    l2_pol,
                )
                if rl < rows:
                    cp_async4_shared_global_l2hint(
                        pf_ptr + Int32(w_bytes) + sw,
                        x_base + Int64(rl) * x_row_bytes + col_b,
                        l2_pol,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(2)
            else:
                if n_k - Int32(1) - step >= Int32(1):
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            wa0, wa1, wa2, wa3 = ld_shared_v4_u32(cur_ptr + (w_r0 << Int32(7)) + off_w)
            wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
                cur_ptr + ((w_r0 + Int32(8)) << Int32(7)) + off_w
            )
            x0_0, x0_1, x0_2, x0_3 = ld_shared_v4_u32(
                cur_ptr + Int32(w_bytes) + (r_s0 << Int32(7)) + off_x0
            )
            a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                a00, a01, a02, a03, wa0, wb0, wa1, wb1, x0_0, x0_1
            )
            a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                a00, a01, a02, a03, wa2, wb2, wa3, wb3, x0_2, x0_3
            )
            if has_mt1:
                x1_0, x1_1, x1_2, x1_3 = ld_shared_v4_u32(
                    cur_ptr + Int32(w_bytes) + (r_s1 << Int32(7)) + off_x1
                )
                a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                    a10, a11, a12, a13, wa0, wb0, wa1, wb1, x1_0, x1_1
                )
                a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                    a10, a11, a12, a13, wa2, wb2, wa3, wb3, x1_2, x1_3
                )
            cute.arch.sync_threads()
            step += Int32(1)
            cur_st += Int32(1)
            if cur_st == Int32(3):
                cur_st = Int32(0)

        # Stage [2 m_tiles, 2 k_halves, 8 rows, 32 cols] = 1,024 floats = 4,096 B in SMEM.
        ep_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((1024,)),
        )
        r_lo = quad * Int32(2)
        col_base_s = n_half * Int32(16) + group
        kh0_off = h32 * Int32(256)
        ep_smem[kh0_off + r_lo * Int32(32) + col_base_s] = a00
        ep_smem[kh0_off + (r_lo + Int32(1)) * Int32(32) + col_base_s] = a01
        ep_smem[kh0_off + r_lo * Int32(32) + col_base_s + Int32(8)] = a02
        ep_smem[kh0_off + (r_lo + Int32(1)) * Int32(32) + col_base_s + Int32(8)] = a03
        if has_mt1:
            kh1_off = Int32(512) + h32 * Int32(256)
            ep_smem[kh1_off + r_lo * Int32(32) + col_base_s] = a10
            ep_smem[kh1_off + (r_lo + Int32(1)) * Int32(32) + col_base_s] = a11
            ep_smem[kh1_off + r_lo * Int32(32) + col_base_s + Int32(8)] = a12
            ep_smem[kh1_off + (r_lo + Int32(1)) * Int32(32) + col_base_s + Int32(8)] = (
                a13
            )
        cute.arch.sync_threads()

        # 64 threads = 16 rows x 4 groups of 8 cols (warp-uniform 4-lane groups for MXFP8!).
        if tid < Int32(64):
            r_abs = tid >> Int32(2)
            q4 = tid & Int32(3)
            mt_c = r_abs >> Int32(3)
            lr = r_abs & Int32(7)
            eb = mt_c * Int32(512) + lr * Int32(32) + q4 * Int32(8)
            f0 = ep_smem[eb] + ep_smem[eb + Int32(256)]
            f1 = ep_smem[eb + Int32(1)] + ep_smem[eb + Int32(257)]
            f2 = ep_smem[eb + Int32(2)] + ep_smem[eb + Int32(258)]
            f3 = ep_smem[eb + Int32(3)] + ep_smem[eb + Int32(259)]
            f4 = ep_smem[eb + Int32(4)] + ep_smem[eb + Int32(260)]
            f5 = ep_smem[eb + Int32(5)] + ep_smem[eb + Int32(261)]
            f6 = ep_smem[eb + Int32(6)] + ep_smem[eb + Int32(262)]
            f7 = ep_smem[eb + Int32(7)] + ep_smem[eb + Int32(263)]
            if const_expr(split_k == 1):
                if const_expr(epilogue_kind == 1):
                    # down_proj: round to BF16 before MXFP8 to match PreparedLatentMoE exact BF16 latent!
                    f0 = round_satfinite_bf16_f32(f0)
                    f1 = round_satfinite_bf16_f32(f1)
                    f2 = round_satfinite_bf16_f32(f2)
                    f3 = round_satfinite_bf16_f32(f3)
                    f4 = round_satfinite_bf16_f32(f4)
                    f5 = round_satfinite_bf16_f32(f5)
                    f6 = round_satfinite_bf16_f32(f6)
                    f7 = round_satfinite_bf16_f32(f7)
                    _store_mxfp8_n32_4lane(
                        f0,
                        f1,
                        f2,
                        f3,
                        f4,
                        f5,
                        f6,
                        f7,
                        out_base,
                        out_sf_base,
                        r_abs,
                        rows,
                        out_features,
                        first_n,
                        q4,
                    )
                elif const_expr(epilogue_kind == 2):
                    if r_abs < rows:
                        f0 = _clamped_relu2_accurate(
                            f0, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f1 = _clamped_relu2_accurate(
                            f1, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f2 = _clamped_relu2_accurate(
                            f2, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f3 = _clamped_relu2_accurate(
                            f3, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f4 = _clamped_relu2_accurate(
                            f4, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f5 = _clamped_relu2_accurate(
                            f5, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f6 = _clamped_relu2_accurate(
                            f6, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f7 = _clamped_relu2_accurate(
                            f7, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        st_global_v4_u32(
                            out_base
                            + (
                                Int64(r_abs) * Int64(out_features)
                                + Int64(first_n + q4 * Int32(8))
                            )
                            * Int64(2),
                            pack_f32x2_to_bfloat2(f0, f1),
                            pack_f32x2_to_bfloat2(f2, f3),
                            pack_f32x2_to_bfloat2(f4, f5),
                            pack_f32x2_to_bfloat2(f6, f7),
                        )
                else:
                    if r_abs < rows:
                        st_global_v4_u32(
                            out_base
                            + (
                                Int64(r_abs) * Int64(out_features)
                                + Int64(first_n + q4 * Int32(8))
                            )
                            * Int64(2),
                            pack_f32x2_to_bfloat2(f0, f1),
                            pack_f32x2_to_bfloat2(f2, f3),
                            pack_f32x2_to_bfloat2(f4, f5),
                            pack_f32x2_to_bfloat2(f6, f7),
                        )
            else:
                if r_abs < rows:
                    sp_base = (
                        part_base
                        + (
                            (Int64(n32_tile) * Int64(split_k) + Int64(k_split))
                            * Int64(m_tiles)
                            + Int64(mt_c)
                        )
                        * Int64(256 * 4)
                        + Int64(lr * Int32(32) + q4 * Int32(8)) * Int64(4)
                    )
                    st_global_v4_f32(sp_base, f0, f1, f2, f3)
                    st_global_v4_f32(sp_base + Int64(16), f4, f5, f6, f7)
        cute.arch.sync_threads()
    else:
        # MidM (8 warps, M<=128): K64 ring with W[32, 64] + X[m_cap, 64].
        m_cap = 64 if const_expr(max_tokens <= 64) else 128
        m_per_w = 1 if const_expr(max_tokens <= 64) else 2
        n_st = 3 if const_expr(m_cap <= 64) else 2
        w_bytes = 32 * 128
        x_bytes = m_cap * 128
        st_stride = w_bytes + x_bytes
        x_chunks32 = m_cap // 32
        rl = tid >> Int32(3)
        cp_col16 = tid & Int32(7)
        sw = (rl << Int32(7)) + ((cp_col16 ^ (rl & Int32(7))) << Int32(4))
        g_sw_w = group << Int32(4)

        mt0 = warp
        mt1 = warp + Int32(8)
        has_mt0 = mt0 < m_tiles
        has_mt1 = (
            (mt1 < m_tiles) if const_expr(m_per_w == 2) else cutlass.Boolean(False)
        )
        r_s0 = cutlass.min(mt0 * Int32(8) + group, rows - Int32(1))
        r_s1 = cutlass.min(mt1 * Int32(8) + group, rows - Int32(1))
        g_sw_x0 = (r_s0 & Int32(7)) << Int32(4)
        g_sw_x1 = (r_s1 & Int32(7)) << Int32(4)

        for pre_s in cutlass.range_constexpr(n_st - 1):
            if Int32(pre_s) < n_k:
                st_ptr = smem_base + Int32(pre_s * st_stride)
                k_b = (k_beg + Int32(pre_s)) * Int32(128)
                cp_async4_shared_global_l2hint(
                    st_ptr + sw,
                    w_base
                    + Int64(first_n + rl) * w_row_bytes
                    + Int64(k_b + (cp_col16 << Int32(4))),
                    l2_pol,
                )
                for xc in cutlass.range_constexpr(x_chunks32):
                    xr = Int32(xc * 32) + rl
                    if xr < rows:
                        cp_async4_shared_global_l2hint(
                            st_ptr + Int32(w_bytes + xc * 4096) + sw,
                            x_base
                            + Int64(xr) * x_row_bytes
                            + Int64(k_b + (cp_col16 << Int32(4))),
                            l2_pol,
                        )
                cute.arch.cp_async_commit_group()

        a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        b00, b01, b02, b03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        b10, b11, b12, b13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        step = Int32(0)
        cur_st = Int32(0)
        while step < n_k:
            cur_ptr = smem_base + cur_st * Int32(st_stride)
            pf_step = step + Int32(n_st - 1)
            pf_st = cur_st - Int32(1)
            if pf_st < Int32(0):
                pf_st = Int32(n_st - 1)
            if pf_step < n_k:
                pf_ptr = smem_base + pf_st * Int32(st_stride)
                k_b = (k_beg + pf_step) * Int32(128)
                cp_async4_shared_global_l2hint(
                    pf_ptr + sw,
                    w_base
                    + Int64(first_n + rl) * w_row_bytes
                    + Int64(k_b + (cp_col16 << Int32(4))),
                    l2_pol,
                )
                for xc in cutlass.range_constexpr(x_chunks32):
                    xr = Int32(xc * 32) + rl
                    if xr < rows:
                        cp_async4_shared_global_l2hint(
                            pf_ptr + Int32(w_bytes + xc * 4096) + sw,
                            x_base
                            + Int64(xr) * x_row_bytes
                            + Int64(k_b + (cp_col16 << Int32(4))),
                            l2_pol,
                        )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(n_st - 1)
            else:
                if const_expr(n_st == 3):
                    if n_k - Int32(1) - step >= Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                else:
                    cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if has_mt0:
                for h32 in cutlass.range_constexpr(2):
                    off_base = Int32(h32 * 64) + (quad << Int32(4))
                    off_w = off_base ^ g_sw_w
                    x0_0, x0_1, x0_2, x0_3 = ld_shared_v4_u32(
                        cur_ptr
                        + Int32(w_bytes)
                        + (r_s0 << Int32(7))
                        + (off_base ^ g_sw_x0)
                    )
                    wa0, wa1, wa2, wa3 = ld_shared_v4_u32(
                        cur_ptr + (group << Int32(7)) + off_w
                    )
                    wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + off_w
                    )
                    a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                        a00, a01, a02, a03, wa0, wb0, wa1, wb1, x0_0, x0_1
                    )
                    a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                        a00, a01, a02, a03, wa2, wb2, wa3, wb3, x0_2, x0_3
                    )
                    x1_0, x1_1, x1_2, x1_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if const_expr(m_per_w == 2):
                        if has_mt1:
                            x1_0, x1_1, x1_2, x1_3 = ld_shared_v4_u32(
                                cur_ptr
                                + Int32(w_bytes)
                                + (r_s1 << Int32(7))
                                + (off_base ^ g_sw_x1)
                            )
                            a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                                a10, a11, a12, a13, wa0, wb0, wa1, wb1, x1_0, x1_1
                            )
                            a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                                a10, a11, a12, a13, wa2, wb2, wa3, wb3, x1_2, x1_3
                            )
                    wc0, wc1, wc2, wc3 = ld_shared_v4_u32(
                        cur_ptr + ((group + Int32(16)) << Int32(7)) + off_w
                    )
                    wd0, wd1, wd2, wd3 = ld_shared_v4_u32(
                        cur_ptr + ((group + Int32(24)) << Int32(7)) + off_w
                    )
                    b00, b01, b02, b03 = bf16_mma_m16n8k16_f32(
                        b00, b01, b02, b03, wc0, wd0, wc1, wd1, x0_0, x0_1
                    )
                    b00, b01, b02, b03 = bf16_mma_m16n8k16_f32(
                        b00, b01, b02, b03, wc2, wd2, wc3, wd3, x0_2, x0_3
                    )
                    if const_expr(m_per_w == 2):
                        if has_mt1:
                            b10, b11, b12, b13 = bf16_mma_m16n8k16_f32(
                                b10, b11, b12, b13, wc0, wd0, wc1, wd1, x1_0, x1_1
                            )
                            b10, b11, b12, b13 = bf16_mma_m16n8k16_f32(
                                b10, b11, b12, b13, wc2, wd2, wc3, wd3, x1_2, x1_3
                            )
            cute.arch.sync_threads()
            step += Int32(1)
            cur_st += Int32(1)
            if cur_st == Int32(n_st):
                cur_st = Int32(0)

        ep_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((8 * 256,)),
        )
        for mp in cutlass.range_constexpr(m_per_w):
            if has_mt0 if const_expr(mp == 0) else has_mt1:
                mt_c = mt0 if const_expr(mp == 0) else mt1
                wb = warp * Int32(256)
                r_lo = quad * Int32(2)
                ep_smem[wb + r_lo * Int32(32) + group] = (
                    a00 if const_expr(mp == 0) else a10
                )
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
                eb = wb + lr * Int32(32) + q4 * Int32(8)
                f0, f1 = ep_smem[eb], ep_smem[eb + Int32(1)]
                f2, f3 = ep_smem[eb + Int32(2)], ep_smem[eb + Int32(3)]
                f4, f5 = ep_smem[eb + Int32(4)], ep_smem[eb + Int32(5)]
                f6, f7 = ep_smem[eb + Int32(6)], ep_smem[eb + Int32(7)]
                if const_expr(split_k == 1):
                    if const_expr(epilogue_kind == 1):
                        f0 = round_satfinite_bf16_f32(f0)
                        f1 = round_satfinite_bf16_f32(f1)
                        f2 = round_satfinite_bf16_f32(f2)
                        f3 = round_satfinite_bf16_f32(f3)
                        f4 = round_satfinite_bf16_f32(f4)
                        f5 = round_satfinite_bf16_f32(f5)
                        f6 = round_satfinite_bf16_f32(f6)
                        f7 = round_satfinite_bf16_f32(f7)
                        _store_mxfp8_n32_4lane(
                            f0,
                            f1,
                            f2,
                            f3,
                            f4,
                            f5,
                            f6,
                            f7,
                            out_base,
                            out_sf_base,
                            r_abs,
                            rows,
                            out_features,
                            first_n,
                            q4,
                        )
                    elif const_expr(epilogue_kind == 2):
                        if r_abs < rows:
                            f0 = _clamped_relu2_accurate(
                                f0,
                                clamp_scale,
                                inv_clamp_scale,
                                round_before_square=False,
                            )
                            f1 = _clamped_relu2_accurate(
                                f1,
                                clamp_scale,
                                inv_clamp_scale,
                                round_before_square=False,
                            )
                            f2 = _clamped_relu2_accurate(
                                f2,
                                clamp_scale,
                                inv_clamp_scale,
                                round_before_square=False,
                            )
                            f3 = _clamped_relu2_accurate(
                                f3,
                                clamp_scale,
                                inv_clamp_scale,
                                round_before_square=False,
                            )
                            f4 = _clamped_relu2_accurate(
                                f4,
                                clamp_scale,
                                inv_clamp_scale,
                                round_before_square=False,
                            )
                            f5 = _clamped_relu2_accurate(
                                f5,
                                clamp_scale,
                                inv_clamp_scale,
                                round_before_square=False,
                            )
                            f6 = _clamped_relu2_accurate(
                                f6,
                                clamp_scale,
                                inv_clamp_scale,
                                round_before_square=False,
                            )
                            f7 = _clamped_relu2_accurate(
                                f7,
                                clamp_scale,
                                inv_clamp_scale,
                                round_before_square=False,
                            )
                            st_global_v4_u32(
                                out_base
                                + (
                                    Int64(r_abs) * Int64(out_features)
                                    + Int64(first_n + q4 * Int32(8))
                                )
                                * Int64(2),
                                pack_f32x2_to_bfloat2(f0, f1),
                                pack_f32x2_to_bfloat2(f2, f3),
                                pack_f32x2_to_bfloat2(f4, f5),
                                pack_f32x2_to_bfloat2(f6, f7),
                            )
                    else:
                        if r_abs < rows:
                            st_global_v4_u32(
                                out_base
                                + (
                                    Int64(r_abs) * Int64(out_features)
                                    + Int64(first_n + q4 * Int32(8))
                                )
                                * Int64(2),
                                pack_f32x2_to_bfloat2(f0, f1),
                                pack_f32x2_to_bfloat2(f2, f3),
                                pack_f32x2_to_bfloat2(f4, f5),
                                pack_f32x2_to_bfloat2(f6, f7),
                            )
                else:
                    if r_abs < rows:
                        sp_base = (
                            part_base
                            + (
                                (Int64(n32_tile) * Int64(split_k) + Int64(k_split))
                                * Int64(m_tiles)
                                + Int64(mt_c)
                            )
                            * Int64(256 * 4)
                            + Int64(lr * Int32(32) + q4 * Int32(8)) * Int64(4)
                        )
                        st_global_v4_f32(sp_base, f0, f1, f2, f3)
                        st_global_v4_f32(sp_base + Int64(16), f4, f5, f6, f7)
        cute.arch.sync_threads()

    if const_expr(split_k > 1):
        if tid == Int32(0):
            t_addr = flag_base + Int64(n32_tile) * Int64(flag_stride_bytes)
            prev_k = _atomic_add_acq_rel_gpu_i32(t_addr, Int32(1))
            if prev_k == Int32(split_k - 1):
                _st_relaxed_gpu_i32(t_addr, Int32(0))
                smem_flag[0] = Int32(1)
            else:
                smem_flag[0] = Int32(0)
        cute.arch.sync_threads()
        if smem_flag[0] != Int32(0):
            tile_sp_base = part_base + Int64(n32_tile) * Int64(split_k) * Int64(
                m_tiles
            ) * Int64(256 * 4)
            split_stride_bytes = Int64(m_tiles) * Int64(256 * 4)
            num_w = 4 if const_expr(is_small_m) else 8
            mt_r = warp
            while mt_r < m_tiles:
                lr = lane >> Int32(2)
                q4 = lane & Int32(3)
                r_abs = mt_r * Int32(8) + lr
                f0, f1, f2, f3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                f4, f5, f6, f7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if r_abs < rows:
                    e_off = Int64(
                        mt_r * Int32(256) + lr * Int32(32) + q4 * Int32(8)
                    ) * Int64(4)
                    sp = Int32(0)
                    while sp < Int32(split_k):
                        addr = tile_sp_base + Int64(sp) * split_stride_bytes + e_off
                        v0, v1, v2, v3 = _ld_global_cg_v4_f32(addr)
                        v4, v5, v6, v7 = _ld_global_cg_v4_f32(addr + Int64(16))
                        f0, f1, f2, f3 = f0 + v0, f1 + v1, f2 + v2, f3 + v3
                        f4, f5, f6, f7 = f4 + v4, f5 + v5, f6 + v6, f7 + v7
                        sp += Int32(1)
                if const_expr(epilogue_kind == 1):
                    f0 = round_satfinite_bf16_f32(f0)
                    f1 = round_satfinite_bf16_f32(f1)
                    f2 = round_satfinite_bf16_f32(f2)
                    f3 = round_satfinite_bf16_f32(f3)
                    f4 = round_satfinite_bf16_f32(f4)
                    f5 = round_satfinite_bf16_f32(f5)
                    f6 = round_satfinite_bf16_f32(f6)
                    f7 = round_satfinite_bf16_f32(f7)
                    _store_mxfp8_n32_4lane(
                        f0,
                        f1,
                        f2,
                        f3,
                        f4,
                        f5,
                        f6,
                        f7,
                        out_base,
                        out_sf_base,
                        r_abs,
                        rows,
                        out_features,
                        first_n,
                        q4,
                    )
                elif const_expr(epilogue_kind == 2):
                    if r_abs < rows:
                        f0 = _clamped_relu2_accurate(
                            f0, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f1 = _clamped_relu2_accurate(
                            f1, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f2 = _clamped_relu2_accurate(
                            f2, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f3 = _clamped_relu2_accurate(
                            f3, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f4 = _clamped_relu2_accurate(
                            f4, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f5 = _clamped_relu2_accurate(
                            f5, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f6 = _clamped_relu2_accurate(
                            f6, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        f7 = _clamped_relu2_accurate(
                            f7, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                        st_global_v4_u32(
                            out_base
                            + (
                                Int64(r_abs) * Int64(out_features)
                                + Int64(first_n + q4 * Int32(8))
                            )
                            * Int64(2),
                            pack_f32x2_to_bfloat2(f0, f1),
                            pack_f32x2_to_bfloat2(f2, f3),
                            pack_f32x2_to_bfloat2(f4, f5),
                            pack_f32x2_to_bfloat2(f6, f7),
                        )
                else:
                    if r_abs < rows:
                        st_global_v4_u32(
                            out_base
                            + (
                                Int64(r_abs) * Int64(out_features)
                                + Int64(first_n + q4 * Int32(8))
                            )
                            * Int64(2),
                            pack_f32x2_to_bfloat2(f0, f1),
                            pack_f32x2_to_bfloat2(f2, f3),
                            pack_f32x2_to_bfloat2(f4, f5),
                            pack_f32x2_to_bfloat2(f6, f7),
                        )
                mt_r += Int32(num_w)
            cute.arch.sync_threads()


# ---------------------------------------------------------------------------
# Exact 512-Expert Normalized-Sigmoid Top-K + O(1) Dedup + LPT Sort
# ---------------------------------------------------------------------------


@cute.jit
def _m5_router_topk_row_cta(
    logits_ptr: cute.Pointer,
    bias_ptr: cute.Pointer,
    topk_ids_ptr: cute.Pointer,
    topk_weights_ptr: cute.Pointer,
    smem_base: Int32,
    row: Int32,
    rows: Int32,
    tid: Int32,
    routed_scale: Float32,
    valid_or_pos_base: Int64,
    *,
    experts: cutlass.Constexpr[int],
    top_k: cutlass.Constexpr[int],
    num_threads: cutlass.Constexpr[int],
    has_bias: cutlass.Constexpr[bool],
    bias_is_bf16: cutlass.Constexpr[bool],
    bias_in_logit_space: cutlass.Constexpr[bool],
    ascending_tie_break: cutlass.Constexpr[bool],
    active_mode: cutlass.Constexpr[int],
) -> None:
    """Zero-SMEM, zero-barrier in-warp register Normalized-Sigmoid Top-K (warp 0, <0.4 us!)."""
    ids_base = Int64(topk_ids_ptr.toint()) + Int64(row * Int32(top_k)) * Int64(4)
    wts_base = Int64(topk_weights_ptr.toint()) + Int64(row * Int32(top_k)) * Int64(4)

    if not _is_row_active(row, rows, valid_or_pos_base, active_mode=active_mode):
        if tid < Int32(top_k):
            st_global_u32(ids_base + Int64(tid) * Int64(4), Uint32(0xFFFFFFFF))
            st_global_f32(wts_base + Int64(tid) * Int64(4), Float32(0.0))
        cute.arch.sync_threads()
    else:
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        if warp == Int32(0):
            iters = (experts + 31) // 32  # 16 for E=512
            logits_row = Int64(logits_ptr.toint()) + Int64(row) * Int64(experts * 4)
            bias_base = Int64(bias_ptr.toint())
            min_ord = Int32(-2147483648)

            k_reg = cute.make_rmem_tensor((iters,), Int32)
            sc_reg = cute.make_rmem_tensor((iters,), Float32)
            for it in cutlass.range_constexpr(iters):
                ei = lane + Int32(it * 32)
                if ei < Int32(experts):
                    lg = ld_global_cg_f32(logits_row + Int64(ei) * Int64(4))
                    sc = _sigmoid_exact_f32(lg)
                    key = sc
                    if const_expr(has_bias):
                        b = (
                            _ld_global_nc_bf16_as_f32(bias_base + Int64(ei) * Int64(2))
                            if const_expr(bias_is_bf16)
                            else ld_global_nc_f32(bias_base + Int64(ei) * Int64(4))
                        )
                        key = (lg + b) if const_expr(bias_in_logit_space) else (sc + b)
                    ok_k = key == key
                    bits = _f32_as_i32(key)
                    ord_k = (bits ^ Int32(0x7FFFFFFF)) if (bits < Int32(0)) else bits
                    k_reg[it] = ord_k if ok_k else min_ord
                    sc_reg[it] = sc
                else:
                    k_reg[it] = min_ord
                    sc_reg[it] = Float32(0.0)

            sel_id = cute.make_rmem_tensor((top_k,), Int32)
            sel_sc = cute.make_rmem_tensor((top_k,), Float32)

            for k in cutlass.range_constexpr(top_k):
                best_k = min_ord
                best_e = Int32(-1)
                best_sc = Float32(0.0)
                for it in cutlass.range_constexpr(iters):
                    ei = lane + Int32(it * 32)
                    ck = k_reg[it]
                    better = ck > best_k
                    if ck == best_k and ck != min_ord:
                        if const_expr(ascending_tie_break):
                            better = (best_e < Int32(0)) or (ei < best_e)
                        else:
                            better = ei > best_e
                    if better:
                        best_k = ck
                        best_e = ei
                        best_sc = sc_reg[it]

                for offset in (16, 8, 4, 2, 1):
                    ok = Int32(cute.arch.shuffle_sync_bfly(best_k, offset=offset))
                    oe = Int32(cute.arch.shuffle_sync_bfly(best_e, offset=offset))
                    os_ = Float32(cute.arch.shuffle_sync_bfly(best_sc, offset=offset))
                    better = ok > best_k
                    if ok == best_k and ok != min_ord:
                        if const_expr(ascending_tie_break):
                            better = (best_e < Int32(0)) or (
                                oe >= Int32(0) and oe < best_e
                            )
                        else:
                            better = oe > best_e
                    if better:
                        best_k = ok
                        best_e = oe
                        best_sc = os_

                if lane == Int32(0):
                    if best_k == min_ord or best_e < Int32(0):
                        sel_id[k] = Int32(-1)
                        sel_sc[k] = Float32(0.0)
                    else:
                        sel_id[k] = best_e
                        sel_sc[k] = best_sc

                for it in cutlass.range_constexpr(iters):
                    if (lane + Int32(it * 32)) == best_e:
                        k_reg[it] = min_ord

            if lane == Int32(0):
                w_sum = Float32(0.0)
                for k in cutlass.range_constexpr(top_k):
                    w_sum = w_sum + sel_sc[k]
                for k in cutlass.range_constexpr(top_k):
                    eid = sel_id[k]
                    st_global_u32(ids_base + Int64(k * 4), eid.to(Uint32))
                    wt = Float32(0.0)
                    if eid >= Int32(0) and w_sum > Float32(0.0):
                        wt = _div_rn_f32(sel_sc[k], w_sum) * routed_scale
                    st_global_f32(wts_base + Int64(k * 4), wt)
        cute.arch.sync_threads()


@cute.jit
def _m5_mixer_write_ffn_read_task(
    mixer_local_base: Int64,
    streams_base: Int64,
    m_write_logit: cute.Pointer,
    m_retention_logit: cute.Pointer,
    ffn_read_logit: cute.Pointer,
    ffn_norm_w: cute.Pointer,
    ffn_in_buf_base: Int64,
    mwr_sq_base: Int64,
    mwr_sync_base: Int64,
    smem_base: Int32,
    row_c: Int32,
    part_c: Int32,
    rows: Int32,
    replay_tag: Int32,
    valid_base: Int64,
    max_forget: Float32,
    norm_eps: Float32,
    tid: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    num_hidden_tiles128: cutlass.Constexpr[int],
    ep_parts: cutlass.Constexpr[int],
    ep_tiles_per_part: cutlass.Constexpr[int],
    ep_cols_per_part: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int],
    active_mode: cutlass.Constexpr[int],
    do_mixer_ar: cutlass.Constexpr[bool],
    slot_table_m: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_m: Int64,
    ag_off_packs: Int64,
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    mixer_transport: cutlass.Constexpr[str],
) -> None:
    """Exact 3-stream mixer_write_ffn_read (with optional Tile-AR_5632 recv for GDP+MoE!).

    Matches ``PreparedWideWriteSingleRead`` bit-for-bit (both BF16 rounding boundaries):
      1. ``x_new = bf16(u * write_g + x * ret_g)`` stored in-place to ``streams``.
      2. ``mix = bf16(sum(ffn_read_g * x_new))`` staged in SMEM -> exact FP32 RMSNorm
         -> BF16 ``ffn_in_buf [row_c, hidden_size]``.
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    units_per_cta = num_warps * 2
    unit_in_cta = tid >> Int32(4)
    lane_16 = tid & Int32(15)
    tile_start = part_c * Int32(ep_tiles_per_part)
    col_part_base = tile_start * Int32(TILE_COLS_128)
    row_act = _is_row_active(row_c, rows, valid_base, active_mode=active_mode)

    s_mix_base = smem_base
    s_meta_off = ep_cols_per_part * 2 + 128
    s_wsq = cute.make_tensor(
        cute.make_ptr(
            Float32,
            smem_base + Int32(s_meta_off),
            cute.AddressSpace.smem,
            assumed_align=16,
        ),
        cute.make_layout((num_warps,)),
    )
    s_scalars = cute.make_tensor(
        cute.make_ptr(
            Float32,
            smem_base + Int32(s_meta_off + 64),
            cute.AddressSpace.smem,
            assumed_align=16,
        ),
        cute.make_layout((9,)),
    )
    if tid == Int32(0):
        wl_b = Int64(m_write_logit.toint())
        rl_b = Int64(m_retention_logit.toint())
        r1_b = Int64(ffn_read_logit.toint())
        for sc_i in cutlass.range_constexpr(3):
            off_b = Int64(sc_i * 4)
            s_scalars[sc_i] = _div_rn_f32(
                Float32(2.0),
                Float32(1.0)
                + cute.math.exp(-ld_global_nc_f32(wl_b + off_b), fastmath=False),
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
                    + cute.math.exp(-ld_global_nc_f32(r1_b + off_b), fastmath=False),
                )
            )
    cute.arch.sync_threads()

    stream_stride_bytes = Int64(hidden_size * 2)
    row_stream_base = streams_base + Int64(row_c) * Int64(3) * stream_stride_bytes
    norm_w_base = Int64(ffn_norm_w.toint())
    n_vec8 = ep_cols_per_part // 8

    if not row_act:
        vi = tid
        while vi < Int32(n_vec8):
            gc8 = col_part_base + vi * Int32(8)
            pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(gc8 >> Int32(3))
            st_global_v4_u32(
                ffn_in_buf_base + pidx_h * Int64(16),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )
            vi += Int32(threads)
        cute.arch.sync_threads()
    else:
        my_sq = Float32(0.0)
        lt = unit_in_cta
        while lt < Int32(ep_tiles_per_part):
            tile_h = tile_start + lt
            col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
            local_c8 = col8 - col_part_base
            pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(col8 >> Int32(3))
            sw0, sw1, sw2, sw3 = ld_global_v4_u32(mixer_local_base + pidx_h * Int64(16))
            if const_expr(do_mixer_ar and world_size > 1):
                c0, c1, c2, c3 = tile_ar_recv_tile128_halfwarp(
                    slot_table_m,
                    region_bytes,
                    shard_packs,
                    bank_off_m,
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
                    transport=mixer_transport,
                )
            else:
                c0, c1, c2, c3 = sw0, sw1, sw2, sw3

            u0, u1 = unpack_bf16x2(c0)
            u2, u3 = unpack_bf16x2(c1)
            u4, u5 = unpack_bf16x2(c2)
            u6, u7 = unpack_bf16x2(c3)
            m0, m1, m2, m3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            m4, m5, m6, m7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            for s_idx in cutlass.range_constexpr(3):
                w_s = s_scalars[s_idx]
                r_s = s_scalars[s_idx + 3]
                g_s = s_scalars[s_idx + 6]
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
                st_global_v4_u32(s_addr, xn0, xn1, xn2, xn3)
                xf0, xf1 = unpack_bf16x2(xn0)
                xf2, xf3 = unpack_bf16x2(xn1)
                xf4, xf5 = unpack_bf16x2(xn2)
                xf6, xf7 = unpack_bf16x2(xn3)
                m0, m1 = m0 + g_s * xf0, m1 + g_s * xf1
                m2, m3 = m2 + g_s * xf2, m3 + g_s * xf3
                m4, m5 = m4 + g_s * xf4, m5 + g_s * xf5
                m6, m7 = m6 + g_s * xf6, m7 + g_s * xf7

            p0 = pack_f32x2_to_bfloat2(m0, m1)
            p1 = pack_f32x2_to_bfloat2(m2, m3)
            p2 = pack_f32x2_to_bfloat2(m4, m5)
            p3 = pack_f32x2_to_bfloat2(m6, m7)
            st_shared_v4_u32(s_mix_base + (local_c8 << Int32(1)), p0, p1, p2, p3)
            bf0, bf1 = unpack_bf16x2(p0)
            bf2, bf3 = unpack_bf16x2(p1)
            bf4, bf5 = unpack_bf16x2(p2)
            bf6, bf7 = unpack_bf16x2(p3)
            my_sq = my_sq + (
                bf0 * bf0
                + bf1 * bf1
                + bf2 * bf2
                + bf3 * bf3
                + bf4 * bf4
                + bf5 * bf5
                + bf6 * bf6
                + bf7 * bf7
            )
            lt += Int32(units_per_cta)

        w_sq = _warp_reduce_sum_f32(my_sq)
        if lane == Int32(0):
            s_wsq[warp] = w_sq
        cute.arch.sync_threads()

        if tid == Int32(0):
            p_sq = Float32(0.0)
            for w in cutlass.range_constexpr(num_warps):
                p_sq = p_sq + s_wsq[w]
            st_global_f32(
                mwr_sq_base + Int64(row_c * Int32(8) + part_c) * Int64(4), p_sq
            )
            fence_acq_rel_gpu()
            c_addr = mwr_sync_base + Int64(row_c * Int32(128))
            s_addr = c_addr + Int64(4)
            prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
            if prev == Int32(ep_parts - 1):
                _st_relaxed_gpu_i32(c_addr, Int32(0))
                st_global_release_i32(s_addr, replay_tag)
            else:
                _spin_wait_eq_i32(s_addr, replay_tag)
            t_sq = Float32(0.0)
            for pp in cutlass.range_constexpr(ep_parts):
                t_sq = t_sq + ld_global_cg_f32(
                    mwr_sq_base + Int64(row_c * Int32(8) + Int32(pp)) * Int64(4)
                )
            s_wsq[0] = _rsqrt_exact_f32(
                _div_rn_f32(t_sq, Float32(hidden_size)) + norm_eps
            )
        cute.arch.sync_threads()
        inv = s_wsq[0]

        vi = tid
        while vi < Int32(n_vec8):
            lc8 = vi * Int32(8)
            gc8 = col_part_base + lc8
            pidx_h = Int64(row_c) * Int64(hidden_size // 8) + Int64(gc8 >> Int32(3))
            x0, x1, x2, x3 = ld_shared_v4_u32(s_mix_base + (lc8 << Int32(1)))
            w0, w1, w2, w3 = ld_global_v4_u32(norm_w_base + Int64(gc8) * Int64(2))
            xf0, xf1 = unpack_bf16x2(x0)
            xf2, xf3 = unpack_bf16x2(x1)
            xf4, xf5 = unpack_bf16x2(x2)
            xf6, xf7 = unpack_bf16x2(x3)
            wf0, wf1 = unpack_bf16x2(w0)
            wf2, wf3 = unpack_bf16x2(w1)
            wf4, wf5 = unpack_bf16x2(w2)
            wf6, wf7 = unpack_bf16x2(w3)
            st_global_v4_u32(
                ffn_in_buf_base + pidx_h * Int64(16),
                pack_f32x2_to_bfloat2(xf0 * inv * wf0, xf1 * inv * wf1),
                pack_f32x2_to_bfloat2(xf2 * inv * wf2, xf3 * inv * wf3),
                pack_f32x2_to_bfloat2(xf4 * inv * wf4, xf5 * inv * wf5),
                pack_f32x2_to_bfloat2(xf6 * inv * wf6, xf7 * inv * wf7),
            )
            vi += Int32(threads)
        cute.arch.sync_threads()


@cute.jit
def _m5_dedup_lpt_cta(
    topk_ids_ptr: cute.Pointer,
    group_expert_ptr: cute.Pointer,
    group_offset_ptr: cute.Pointer,
    group_count_ptr: cute.Pointer,
    pair_ids_ptr: cute.Pointer,
    tok_ids_ptr: cute.Pointer,
    meta_ptr: cute.Pointer,  # [0]=num_groups, [1]=fc1_mode, [2]=use_fc2_n64
    smem_base: Int32,
    rows: Int32,
    tid: Int32,
    *,
    experts: cutlass.Constexpr[int],
    top_k: cutlass.Constexpr[int],
    max_group_rows: cutlass.Constexpr[int],
    num_threads: cutlass.Constexpr[int],
    is_small_m: cutlass.Constexpr[bool],
    absorb_mixer_ar: cutlass.Constexpr[bool] = False,
) -> None:
    """100%-parallel 128/256-thread O(1) dedup + 3-bucket LPT scan + atomic SMEM scatter (~1 us!)."""
    num_warps = num_threads // 32
    e_per_t = (experts + num_threads - 1) // num_threads
    warp = tid >> Int32(5)
    lane = tid & Int32(31)

    # Compact SMEM layout (4,256 B total << 8,192 B SmallM limit!):
    #   s_cnt   [512] : 0..2047
    #   s_cur   [512] : 2048..4095
    #   s_wrows [16]  : 4096..4159
    #   s_wgrps [16]  : 4160..4223
    #   s_bases [8]   : 4224..4255 ([0]=running_rows, [1]=running_grps)
    s_cnt = cute.make_tensor(
        cute.make_ptr(Int32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((experts,)),
    )
    s_cur_base = smem_base + Int32(experts * 4)
    s_wrows = cute.make_tensor(
        cute.make_ptr(
            Int32,
            smem_base + Int32(experts * 8),
            cute.AddressSpace.smem,
            assumed_align=16,
        ),
        cute.make_layout((16,)),
    )
    s_wgrps = cute.make_tensor(
        cute.make_ptr(
            Int32,
            smem_base + Int32(experts * 8 + 64),
            cute.AddressSpace.smem,
            assumed_align=16,
        ),
        cute.make_layout((16,)),
    )
    s_bases = cute.make_tensor(
        cute.make_ptr(
            Int32,
            smem_base + Int32(experts * 8 + 128),
            cute.AddressSpace.smem,
            assumed_align=16,
        ),
        cute.make_layout((8,)),
    )

    # 1. Parallel zero s_cnt[0..experts-1].
    for j in cutlass.range_constexpr(e_per_t):
        ei = tid * Int32(e_per_t) + Int32(j)
        if ei < Int32(experts):
            s_cnt[ei] = Int32(0)
    if tid == Int32(0):
        s_bases[0] = Int32(0)
        s_bases[1] = Int32(0)
    cute.arch.sync_threads()

    total_pairs = rows * Int32(top_k)
    ids_base = Int64(topk_ids_ptr.toint())
    ge_base = Int64(group_expert_ptr.toint())
    go_base = Int64(group_offset_ptr.toint())
    gc_base = Int64(group_count_ptr.toint())
    p_base = Int64(pair_ids_ptr.toint())
    t_base = Int64(tok_ids_ptr.toint())

    # 2. Parallel histogram into SMEM s_cnt.
    p = tid
    while p < total_pairs:
        e = ld_global_cg_i32(ids_base + Int64(p) * Int64(4))
        if e >= Int32(0) and e < Int32(experts):
            _atomic_add_shared_i32(smem_base + (e << Int32(2)), Int32(1))
        p += Int32(num_threads)
    cute.arch.sync_threads()

    # Load contiguous expert counts [tid*e_per_t .. tid*e_per_t + e_per_t) into registers.
    c_reg = cute.make_rmem_tensor((e_per_t,), Int32)
    for j in cutlass.range_constexpr(e_per_t):
        ei = tid * Int32(e_per_t) + Int32(j)
        c_reg[j] = s_cnt[ei] if (ei < Int32(experts)) else Int32(0)

    # 3. Parallel 3-bucket LPT prefix-sum + direct global group table emit!
    #    Bucket 0: c >= 9, Bucket 1: 2 <= c <= 8, Bucket 2: c == 1.
    for bucket in cutlass.range_constexpr(3):
        my_r = Int32(0)
        my_g = Int32(0)
        for j in cutlass.range_constexpr(e_per_t):
            c = c_reg[j]
            in_b = (
                (c >= Int32(9))
                if const_expr(bucket == 0)
                else (
                    (c >= Int32(2) and c <= Int32(8))
                    if const_expr(bucket == 1)
                    else (c == Int32(1))
                )
            )
            if in_b:
                my_r = my_r + c
                if const_expr(bucket == 2):
                    my_g = my_g + Int32(1)
                else:
                    my_g = my_g + (
                        (c + Int32(max_group_rows - 1)) // Int32(max_group_rows)
                    )

        scan_r = my_r
        scan_g = my_g
        for off in (1, 2, 4, 8, 16):
            pr = _shfl_up_i32(scan_r, off)
            pg = _shfl_up_i32(scan_g, off)
            if lane >= Int32(off):
                scan_r = scan_r + pr
                scan_g = scan_g + pg
        ex_r = scan_r - my_r
        ex_g = scan_g - my_g
        if lane == Int32(31):
            s_wrows[warp] = scan_r
            s_wgrps[warp] = scan_g
        cute.arch.sync_threads()

        if tid == Int32(0):
            br = s_bases[0]
            bg = s_bases[1]
            for w in cutlass.range_constexpr(num_warps):
                wr = s_wrows[w]
                wg = s_wgrps[w]
                s_wrows[w] = br
                s_wgrps[w] = bg
                br = br + wr
                bg = bg + wg
            s_bases[0] = br
            s_bases[1] = bg
        cute.arch.sync_threads()

        cur_r = s_wrows[warp] + ex_r
        cur_g = s_wgrps[warp] + ex_g
        for j in cutlass.range_constexpr(e_per_t):
            ei = tid * Int32(e_per_t) + Int32(j)
            c = c_reg[j]
            in_b = (
                (c >= Int32(9))
                if const_expr(bucket == 0)
                else (
                    (c >= Int32(2) and c <= Int32(8))
                    if const_expr(bucket == 1)
                    else (c == Int32(1))
                )
            )
            if in_b:
                st_shared_u32(s_cur_base + (ei << Int32(2)), cur_r.to(Uint32))
                if const_expr(bucket == 2):
                    st_global_u32(ge_base + Int64(cur_g) * Int64(4), ei.to(Uint32))
                    st_global_u32(go_base + Int64(cur_g) * Int64(4), cur_r.to(Uint32))
                    st_global_u32(gc_base + Int64(cur_g) * Int64(4), Uint32(1))
                    cur_r = cur_r + Int32(1)
                    cur_g = cur_g + Int32(1)
                else:
                    rem = c
                    co = cur_r
                    while rem > Int32(0):
                        take = cutlass.min(rem, Int32(max_group_rows))
                        st_global_u32(ge_base + Int64(cur_g) * Int64(4), ei.to(Uint32))
                        st_global_u32(go_base + Int64(cur_g) * Int64(4), co.to(Uint32))
                        st_global_u32(
                            gc_base + Int64(cur_g) * Int64(4), take.to(Uint32)
                        )
                        cur_g = cur_g + Int32(1)
                        co = co + take
                        rem = rem - take
                    cur_r = cur_r + c
        cute.arch.sync_threads()

    # 4. Parallel atomic scatter of pair_ids / tok_ids!
    p = tid
    while p < total_pairs:
        e = ld_global_cg_i32(ids_base + Int64(p) * Int64(4))
        if e >= Int32(0) and e < Int32(experts):
            dst = _atomic_add_shared_i32(s_cur_base + (e << Int32(2)), Int32(1))
            st_global_u32(p_base + Int64(dst) * Int64(4), p.to(Uint32))
            st_global_u32(
                t_base + Int64(dst) * Int64(4), (p // Int32(top_k)).to(Uint32)
            )
        p += Int32(num_threads)

    # 5. Publish route_meta (num_groups, fc1_mode, use_fc2_n64) tuned for 564-CTA SmallM waves.
    if tid == Int32(0):
        n_grp = s_bases[1]
        fc1_mode = Int32(0)
        use_n64 = Int32(0)
        if const_expr(is_small_m):
            if const_expr(absorb_mixer_ar):
                # Schedule B2 runs sh_w1 alongside FC1 in Phase 2 -> N64-K2 (28/grp) balances 45KB tasks!
                if n_grp <= Int32(16):
                    fc1_mode = Int32(1)
            else:
                if n_grp <= Int32(10):
                    fc1_mode = Int32(2)
                elif n_grp <= Int32(24):
                    fc1_mode = Int32(1)
            if n_grp <= Int32(16):
                use_n64 = Int32(1)
        m_base = Int64(meta_ptr.toint())
        st_global_u32(m_base, n_grp.to(Uint32))
        st_global_u32(m_base + Int64(4), fc1_mode.to(Uint32))
        st_global_u32(m_base + Int64(8), use_n64.to(Uint32))
    cute.arch.sync_threads()


# ---------------------------------------------------------------------------
# Scratch Layout for Mistral 5 Latent MoE Decode
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Mistral5MoEScratchLayout:
    sync_bytes: int
    work_bytes: int
    total_bytes: int
    # Sync region offsets (inside scratch):
    epoch_word_off: int
    sync_cnt_off: int
    sync_sense_off: int
    sync_tree_off: int
    p1_flags_off: int
    mwr_sync_off: int
    p2_claim_off: int
    p3_fc2_claim_off: int
    p3_sh2_claim_off: int
    p3_fc2_done_off: int
    p4b_tile_sync_off: int
    p4_sync_off: int
    # Work region offsets (inside work_scratch):
    ffn_in_buf_off: int
    mwr_sq_off: int
    router_logits_off: int
    topk_ids_off: int
    topk_weights_off: int
    group_expert_off: int
    group_offset_off: int
    group_count_off: int
    pair_ids_off: int
    tok_ids_off: int
    route_meta_off: int
    gate_partials_off: int
    down_partials_off: int
    sh1_partials_off: int
    latent_bf16_off: int
    latent_fp8_off: int
    latent_sf_off: int
    sh_inter_off: int
    moe_inter_fp8_off: int
    moe_inter_sf_off: int
    fc2_routes_off: int
    shared_local_off: int
    normed_latent_slice_off: int
    combined_local_off: int
    ep_sq_off: int


def compute_mistral5_moe_scratch_layout(
    *,
    max_tokens: int = 16,
    hidden_size: int = 5632,
    latent_dim: int = 1536,
    inter_local: int = 1792,
    shared_inter: int = 1792,
    experts: int = 512,
    top_k: int = 10,
    world_size: int = 4,
) -> Mistral5MoEScratchLayout:
    is_small_m = int(max_tokens) <= GB202_SMALL_M_MAX_TOKENS
    sk_gate = 4 if is_small_m else 2
    sk_down = 4 if is_small_m else 2
    sk_sh1 = 4 if is_small_m else 2
    m_tiles = (int(max_tokens) + 7) // 8
    max_pairs = int(max_tokens) * int(top_k)
    n16_gate = int(experts) // 16
    n32_down = int(latent_dim) // 32
    n32_sh1 = int(shared_inter) // 32
    up_k_local = int(latent_dim) // int(world_size)
    num_hidden_tiles128 = int(hidden_size) // TILE_COLS_128

    # Sync region (zero-initialized once, self-resetting across replays).
    s = 0
    epoch_word_off = s
    s = align_up(s + 128, 128)
    sync_cnt_off = s
    s = align_up(s + _M5_NUM_BARRIERS * _M5_BARRIER_STRIDE, 128)
    sync_sense_off = s
    s = align_up(s + _M5_NUM_BARRIERS * _M5_BARRIER_STRIDE, 128)
    sync_tree_off = s
    s = align_up(s + 4 * 16 * 128, 128)
    # Phase 1 flags: gate(n16+4) + down(n32) + sh1(n32) + route_claim/done(8)
    p1_flags_slots = (n16_gate + 4) + n32_down + n32_sh1 + 8
    p1_flags_off = s
    s = align_up(s + p1_flags_slots * 128, 128)
    mwr_sync_off = s
    s = align_up(s + (int(max_tokens) + 4) * 128, 128)
    p2_claim_off = s
    s = align_up(s + 256, 128)
    p3_fc2_claim_off = s
    s = align_up(s + 256, 128)
    p3_sh2_claim_off = s
    s = align_up(s + 256, 128)
    p3_fc2_done_off = s
    s = align_up(s + 512, 128)
    # Phase 4B per-tile128 ready counter + sense for overlapped Phase 4C (44 x 128 B).
    p4b_tile_sync_off = s
    s = align_up(s + num_hidden_tiles128 * 128, 128)
    # Phase 4C sibling reduction counters (max_tokens x 128B) + final epoch trigger.
    p4_sync_off = s
    s = align_up(s + (int(max_tokens) + 4) * 128, 256)
    sync_bytes = align_up(s, 256)

    # Work region (transient activations & partials; ZERO FC1 split-K partials or local_latent!).
    w = 0
    ffn_in_buf_off = w
    w = align_up(w + int(max_tokens) * int(hidden_size) * 2, 256)
    mwr_sq_off = w
    w = align_up(w + int(max_tokens) * 8 * 4, 256)
    router_logits_off = w
    w = align_up(w + int(max_tokens) * int(experts) * 4, 256)
    topk_ids_off = w
    w = align_up(w + max_pairs * 4, 256)
    topk_weights_off = w
    w = align_up(w + max_pairs * 4, 256)
    group_expert_off = w
    w = align_up(w + max_pairs * 4, 256)
    group_offset_off = w
    w = align_up(w + max_pairs * 4, 256)
    group_count_off = w
    w = align_up(w + max_pairs * 4, 256)
    pair_ids_off = w
    w = align_up(w + max_pairs * 4, 256)
    tok_ids_off = w
    w = align_up(w + max_pairs * 4, 256)
    route_meta_off = w
    w = align_up(w + 256, 256)
    gate_partials_off = w
    w = align_up(w + n16_gate * sk_gate * m_tiles * 128 * 4, 256)
    down_partials_off = w
    w = align_up(w + n32_down * sk_down * m_tiles * 256 * 4, 256)
    sh1_partials_off = w
    w = align_up(w + n32_sh1 * sk_sh1 * m_tiles * 256 * 4, 256)
    latent_bf16_off = w
    w = align_up(w + int(max_tokens) * int(latent_dim) * 2, 256)
    latent_fp8_off = w
    w = align_up(w + int(max_tokens) * int(latent_dim), 256)
    latent_sf_off = w
    w = align_up(w + int(max_tokens) * (int(latent_dim) // 32), 256)
    sh_inter_off = w
    w = align_up(w + int(max_tokens) * int(shared_inter) * 2, 256)
    moe_inter_fp8_off = w
    w = align_up(w + max_pairs * int(inter_local), 256)
    moe_inter_sf_off = w
    w = align_up(w + max_pairs * (int(inter_local) // 32), 256)
    fc2_routes_off = w
    w = align_up(w + max_pairs * int(latent_dim) * 2, 256)
    shared_local_off = w
    w = align_up(w + int(max_tokens) * int(hidden_size) * 2, 256)
    normed_latent_slice_off = w
    w = align_up(w + int(max_tokens) * up_k_local * 2, 256)
    combined_local_off = w
    w = align_up(w + int(max_tokens) * int(hidden_size) * 2, 256)
    ep_sq_off = w
    w = align_up(w + int(max_tokens) * 8 * 4, 256)
    work_bytes = align_up(w, 256)

    return Mistral5MoEScratchLayout(
        sync_bytes=sync_bytes,
        work_bytes=work_bytes,
        total_bytes=sync_bytes + work_bytes,
        epoch_word_off=epoch_word_off,
        sync_cnt_off=sync_cnt_off,
        sync_sense_off=sync_sense_off,
        sync_tree_off=sync_tree_off,
        p1_flags_off=p1_flags_off,
        mwr_sync_off=mwr_sync_off,
        p2_claim_off=p2_claim_off,
        p3_fc2_claim_off=p3_fc2_claim_off,
        p3_sh2_claim_off=p3_sh2_claim_off,
        p3_fc2_done_off=p3_fc2_done_off,
        p4b_tile_sync_off=p4b_tile_sync_off,
        p4_sync_off=p4_sync_off,
        ffn_in_buf_off=ffn_in_buf_off,
        mwr_sq_off=mwr_sq_off,
        router_logits_off=router_logits_off,
        topk_ids_off=topk_ids_off,
        topk_weights_off=topk_weights_off,
        group_expert_off=group_expert_off,
        group_offset_off=group_offset_off,
        group_count_off=group_count_off,
        pair_ids_off=pair_ids_off,
        tok_ids_off=tok_ids_off,
        route_meta_off=route_meta_off,
        gate_partials_off=gate_partials_off,
        down_partials_off=down_partials_off,
        sh1_partials_off=sh1_partials_off,
        latent_bf16_off=latent_bf16_off,
        latent_fp8_off=latent_fp8_off,
        latent_sf_off=latent_sf_off,
        sh_inter_off=sh_inter_off,
        moe_inter_fp8_off=moe_inter_fp8_off,
        moe_inter_sf_off=moe_inter_sf_off,
        fc2_routes_off=fc2_routes_off,
        shared_local_off=shared_local_off,
        normed_latent_slice_off=normed_latent_slice_off,
        combined_local_off=combined_local_off,
        ep_sq_off=ep_sq_off,
    )


def init_mistral5_moe_decode_scratch(
    device: torch.device | str,
    layout: Mistral5MoEScratchLayout,
    *,
    sync_only: bool = False,
) -> torch.Tensor:
    nbytes = layout.sync_bytes if sync_only else layout.total_bytes
    return torch.zeros((nbytes,), dtype=torch.uint8, device=device)


# ---------------------------------------------------------------------------
# Main Persistent Kernel: Mistral5LatentMoEDecodeKernel
# ---------------------------------------------------------------------------


class Mistral5LatentMoEDecodeKernel:
    """Single-launch persistent SM120 Shortcut Latent MoE decode megakernel."""

    def __init__(
        self,
        *,
        hidden_size: int = 5632,
        latent_dim: int = 1536,
        inter_local: int = 1792,
        shared_inter: int = 1792,
        experts: int = 512,
        top_k: int = 10,
        world_size: int = 4,
        max_tokens: int = 16,
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        csf_inline: bool = True,
        latent_transport: str = "oneshot",
        mlp_transport: str = "oneshot",
        mixer_transport: str = "oneshot",
        absorb_mixer_ar: bool = False,
        skip_routed_local: bool = False,
        epilogue_mode: int = M5_EPILOGUE_WIDE_RES_3STREAM,
        store_streams: bool = True,
        has_read2: bool = True,
        emit_next_mxfp8: bool = False,
        has_bias: bool = True,
        bias_is_bf16: bool = False,
        bias_in_logit_space: bool = True,
        ascending_tie_break: bool = True,
        active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
        num_banks: int = LAMPORT_MAX_BANKS,
        use_pdl: bool = True,
    ) -> None:
        if hidden_size % TILE_COLS_128 != 0 or hidden_size % 512 != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by 512")
        if latent_dim % TILE_COLS_128 != 0 or latent_dim % 256 != 0:
            raise ValueError(f"latent_dim={latent_dim} must be divisible by 256")
        if latent_dim % world_size != 0 or (latent_dim // world_size) % 128 != 0:
            raise ValueError(
                f"up_k_local={latent_dim // world_size} must be divisible by 128"
            )
        if inter_local % 256 != 0:
            raise ValueError(f"inter_local={inter_local} must be divisible by 256")
        if shared_inter % 128 != 0:
            raise ValueError(f"shared_inter={shared_inter} must be divisible by 128")
        if experts % 16 != 0 or experts > 512:
            raise ValueError(f"experts={experts} must be a multiple of 16 and <= 512")
        if epilogue_mode not in M5_VALID_EPILOGUE_MODES:
            raise ValueError(f"invalid epilogue_mode {epilogue_mode!r}")

        self.hidden_size = int(hidden_size)
        self.latent_dim = int(latent_dim)
        self.inter_local = int(inter_local)
        self.shared_inter = int(shared_inter)
        self.up_k_local = self.latent_dim // int(world_size)
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.world_size = int(world_size)
        self.max_tokens = int(max_tokens)
        self.weight_pack = normalize_w4a8_weight_pack(weight_pack)
        self.canonical_presplit = (
            self.weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        )
        if absorb_mixer_ar and skip_routed_local:
            raise ValueError(
                "absorb_mixer_ar and skip_routed_local are mutually exclusive"
            )
        self.csf_inline = bool(csf_inline)
        self.latent_transport = (
            "bypass" if self.world_size == 1 else str(latent_transport)
        )
        self.mlp_transport = "bypass" if self.world_size == 1 else str(mlp_transport)
        self.mixer_transport = (
            "bypass" if self.world_size == 1 else str(mixer_transport)
        )
        self.absorb_mixer_ar = bool(absorb_mixer_ar)
        self.skip_routed_local = bool(skip_routed_local)
        self.lamport_delta = 3 if self.absorb_mixer_ar else 2
        self.epilogue_mode = int(epilogue_mode)
        self.store_streams = bool(store_streams)
        self.has_read2 = bool(has_read2)
        self.emit_next_mxfp8 = bool(emit_next_mxfp8)
        self.has_bias = bool(has_bias)
        self.bias_is_bf16 = bool(bias_is_bf16)
        self.bias_in_logit_space = bool(bias_in_logit_space)
        self.ascending_tie_break = bool(ascending_tie_break)
        self.active_mode = int(active_mode)
        self.num_banks = int(num_banks)
        self.use_pdl = bool(use_pdl)

        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.num_warps = 4 if self.is_small_m else 8
        self.threads = self.num_warps * 32
        self.target_ctas_per_sm = 3 if self.is_small_m else 2
        self.max_rregcount = (
            GB202_SMALL_M_MAX_REGS if self.is_small_m else GB202_MID_M_MAX_REGS
        )
        self.max_group_rows = 8 if self.is_small_m else 16

        self.sk_gate = 4 if self.is_small_m else 2
        self.sk_down = 4 if self.is_small_m else 2
        self.sk_sh1 = 4 if self.is_small_m else 2
        self.n16_gate = self.experts // 16
        self.n32_down = self.latent_dim // 32
        self.n32_sh1 = self.shared_inter // 32
        self.n32_sh2 = self.hidden_size // 32
        self.n16_sh2 = self.hidden_size // 16
        self.n16_up = self.hidden_size // 16

        self.n_tiles_fc1_n256 = self.inter_local // 256
        self.n_tiles_fc1_n128 = self.inter_local // 128
        self.n_tiles_fc1_n64 = self.inter_local // 64
        self.n_tiles_fc1_n32 = self.inter_local // 32
        self.k_slices_fc1 = self.latent_dim // 128
        self.n_tiles_fc2_n256 = self.latent_dim // 256
        self.n_tiles_fc2_n128 = self.latent_dim // 128
        self.k_slices_fc2 = self.inter_local // 128

        self.num_latent_tiles128 = self.latent_dim // TILE_COLS_128  # 12
        self.num_hidden_tiles128 = self.hidden_size // TILE_COLS_128  # 44
        # Phase 4C CTA split per token: 4 parts (11 tiles = 1408 cols) SmallM, 2 parts (22 tiles) MidM.
        self.ep_parts = 4 if self.is_small_m else 2
        assert self.num_hidden_tiles128 % self.ep_parts == 0
        self.ep_tiles_per_part = self.num_hidden_tiles128 // self.ep_parts
        self.ep_cols_per_part = self.ep_tiles_per_part * TILE_COLS_128

        if self.csf_inline:
            self.w1_csf_reader = CsfInlineReader(
                (
                    self.inter_local,
                    self.latent_dim // 32,
                    1,
                    9,
                    self.inter_local,
                    self.latent_dim // 32,
                    self.experts,
                    8,
                    1,
                    3,
                    1,
                ),
                coherent=False,
            )
            self.w2_csf_reader = CsfInlineReader(
                (
                    self.latent_dim,
                    self.inter_local // 32,
                    1,
                    9,
                    self.latent_dim,
                    self.inter_local // 32,
                    self.experts,
                    8,
                    1,
                    3,
                    1,
                ),
                coherent=False,
            )
        else:
            self.w1_csf_reader = None
            self.w2_csf_reader = None

        # Compute exact union SMEM size and assert GB202 occupancy ceiling!
        # SmallM max (3-stage cp.async K128/K64 rings, 0 spills, 3 CTAs/SM <= 32 KiB):
        #   - N16 K128 3-stage: 3 * (4096 + 4096) = 24,576 B
        #   - N32 K64 3-stage: 3 * (4096 + 2048) = 18,432 B
        #   - Dedup+LPT (E=512): 4,256 B
        #   - Phase 3 fused Latent1536: 7,200 B
        #   - Phase 4C (11 tiles * 128 * 2B * 2 reads + wsq): 5,888 B
        # MidM max:
        #   - N32 K64 2-stage (M<=128): 40,960 B (or 3-stage M<=64: 36,864 B)
        if self.is_small_m:
            work_smem = 24_576
            smem_limit = GB202_SMALL_M_SMEM_LIMIT
        else:
            work_smem = 36_864 if self.max_tokens <= 64 else 40_960
            smem_limit = GB202_MID_M_SMEM_LIMIT
        self.work_smem_bytes = work_smem
        # Reserve 256 B footer for smem_flag + pair_ids/tok_ids cache (64 B + 64 B + 64 B).
        self.ctrl_offset = align_up(work_smem, 128)
        self.smem_bytes = align_up(self.ctrl_offset + 256, 256)
        self.smem_words = self.smem_bytes // 4
        if self.experts * 8 + 160 > self.work_smem_bytes:
            raise ValueError(
                f"Mistral5LatentMoEDecodeKernel dedup SMEM {self.experts * 8 + 160} B exceeds "
                f"work_smem_bytes {self.work_smem_bytes} B"
            )
        if self.smem_bytes > smem_limit:
            raise ValueError(
                f"Mistral5LatentMoEDecodeKernel SMEM {self.smem_bytes} B exceeds "
                f"GB202 limit {smem_limit} B"
            )

    def scratch_layout(self) -> Mistral5MoEScratchLayout:
        return compute_mistral5_moe_scratch_layout(
            max_tokens=self.max_tokens,
            hidden_size=self.hidden_size,
            latent_dim=self.latent_dim,
            inter_local=self.inter_local,
            shared_inter=self.shared_inter,
            experts=self.experts,
            top_k=self.top_k,
            world_size=self.world_size,
        )

    @cute.jit
    def _store_fc2_warp_m16_bf16(
        self,
        fc2_base: Int64,
        pair_ids_smem: Int32,
        col_w: Int32,
        group_count: Int32,
        a2_scale: Float32,
        r_off: Int32,
        acc0: Float32,
        acc1: Float32,
        acc2: Float32,
        acc3: Float32,
        lane: Int32,
    ) -> None:
        """Zero-SMEM coalesced 16B BF16 store for one N16 FC2 tile into fc2_routes [pair, D_lat]."""
        q = lane >> Int32(2)
        c = lane & Int32(3)
        m0 = r_off + c * Int32(2)
        m1 = m0 + Int32(1)

        v0_lo = a2_scale * acc0
        v0_hi = a2_scale * acc2
        v0_lo_n = Float32(cute.arch.shuffle_sync_bfly(v0_lo, offset=4))
        v0_hi_n = Float32(cute.arch.shuffle_sync_bfly(v0_hi, offset=4))
        bf0_lo = pack_f32x2_to_bfloat2(v0_lo, v0_lo_n)
        bf0_hi = pack_f32x2_to_bfloat2(v0_hi, v0_hi_n)
        p0 = Uint32(cute.arch.shuffle_sync(bf0_lo, c))
        p1 = Uint32(cute.arch.shuffle_sync(bf0_lo, c + Int32(8)))
        p2 = Uint32(cute.arch.shuffle_sync(bf0_lo, c + Int32(16)))
        p3 = Uint32(cute.arch.shuffle_sync(bf0_lo, c + Int32(24)))
        q0 = Uint32(cute.arch.shuffle_sync(bf0_hi, c))
        q1 = Uint32(cute.arch.shuffle_sync(bf0_hi, c + Int32(8)))
        q2 = Uint32(cute.arch.shuffle_sync(bf0_hi, c + Int32(16)))
        q3 = Uint32(cute.arch.shuffle_sync(bf0_hi, c + Int32(24)))
        if m0 < group_count:
            pair0 = ld_shared_u32(pair_ids_smem + (m0 << Int32(2))).to(Int32)
            row_addr0 = fc2_base + (
                Int64(pair0) * Int64(self.latent_dim) + Int64(col_w)
            ) * Int64(2)
            if q == Int32(0):
                st_global_v4_u32(row_addr0, p0, p1, p2, p3)
            if q == Int32(2):
                st_global_v4_u32(row_addr0 + Int64(16), q0, q1, q2, q3)

        v1_lo = a2_scale * acc1
        v1_hi = a2_scale * acc3
        v1_lo_n = Float32(cute.arch.shuffle_sync_bfly(v1_lo, offset=4))
        v1_hi_n = Float32(cute.arch.shuffle_sync_bfly(v1_hi, offset=4))
        bf1_lo = pack_f32x2_to_bfloat2(v1_lo, v1_lo_n)
        bf1_hi = pack_f32x2_to_bfloat2(v1_hi, v1_hi_n)
        p0 = Uint32(cute.arch.shuffle_sync(bf1_lo, c))
        p1 = Uint32(cute.arch.shuffle_sync(bf1_lo, c + Int32(8)))
        p2 = Uint32(cute.arch.shuffle_sync(bf1_lo, c + Int32(16)))
        p3 = Uint32(cute.arch.shuffle_sync(bf1_lo, c + Int32(24)))
        q0 = Uint32(cute.arch.shuffle_sync(bf1_hi, c))
        q1 = Uint32(cute.arch.shuffle_sync(bf1_hi, c + Int32(8)))
        q2 = Uint32(cute.arch.shuffle_sync(bf1_hi, c + Int32(16)))
        q3 = Uint32(cute.arch.shuffle_sync(bf1_hi, c + Int32(24)))
        if m1 < group_count:
            pair1 = ld_shared_u32(pair_ids_smem + (m1 << Int32(2))).to(Int32)
            row_addr1 = fc2_base + (
                Int64(pair1) * Int64(self.latent_dim) + Int64(col_w)
            ) * Int64(2)
            if q == Int32(0):
                st_global_v4_u32(row_addr1, p0, p1, p2, p3)
            if q == Int32(2):
                st_global_v4_u32(row_addr1 + Int64(16), q0, q1, q2, q3)

    @cute.jit
    def _run_fc1_task(
        self,
        latent_fp8_u32: cute.Tensor,
        latent_sf_u8: cute.Tensor,
        w1_rp: cute.Tensor,
        w1_sfb: cute.Tensor,
        alpha1: cute.Tensor,
        moe_inter_fp8_ptr: cute.Pointer,
        moe_inter_sf_ptr: cute.Pointer,
        smem_base: Int32,
        expert: Int32,
        tile_idx: Int32,
        group_count: Int32,
        pair_ids_smem: Int32,
        tok_ids_smem: Int32,
        clamp_scale: Float32,
        inv_clamp_scale: Float32,
        tid: Int32,
        *,
        fc1_k_split_warps: cutlass.Constexpr[int] = 1,
    ) -> None:
        """100%-coalesced LDG.E.128 ungated W4A8 MXFP4 FC1 (ZERO global split-K, CSF & dense).

        - fc1_k_split_warps == 1 (N128-K1): SmallM 4 warps own 32 N-rows each; MidM 8 warps own
          rows 0..7 (w0..3) and rows 8..15 (w4..7).
        - fc1_k_split_warps == 2 (N64-K2, SmallM): warps (0,1) & (2,3) split K=12 in-CTA (4 KB SMEM).
        - fc1_k_split_warps == 4 (N32-K4, SmallM): all 4 warps split K=12 for 1 N32 tile (4 KB SMEM).
        """
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        l2_pol = create_l2_evict_first_policy()

        if const_expr(fc1_k_split_warps == 4):
            n128_tile = tile_idx >> Int32(2)
            w_sub = tile_idx & Int32(3)
            r_off = Int32(0)
            k_begin = warp
            k_stride = 4
            n_k = self.k_slices_fc1 // 4
        elif const_expr(fc1_k_split_warps == 2):
            n128_tile = tile_idx >> Int32(1)
            w_sub = ((tile_idx & Int32(1)) << Int32(1)) + (warp & Int32(1))
            r_off = Int32(0)
            k_begin = warp >> Int32(1)
            k_stride = 2
            n_k = self.k_slices_fc1 // 2
        else:
            n128_tile = tile_idx
            w_sub = warp if const_expr(self.is_small_m) else (warp & Int32(3))
            r_off = (
                Int32(0)
                if const_expr(self.is_small_m)
                else ((warp >> Int32(2)) * Int32(8))
            )
            k_begin = Int32(0)
            k_stride = 1
            n_k = self.k_slices_fc1

        pt256 = n128_tile >> Int32(1)
        sub_n128 = n128_tile & Int32(1)
        half_w = w_sub >> Int32(1)
        n32_w = w_sub & Int32(1)
        sub_n64_0 = sub_n128 * Int32(2)
        row_lo_64 = (n32_w * Int32(4) + (lane & Int32(1))) * Int32(8) + q
        w_in_kb = Int64(
            (sub_n64_0 + half_w) * Int32(256) + n32_w * Int32(128) + lane * Int32(4)
        )

        a0_0, a0_1, a0_2, a0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a1_0, a1_1, a1_2, a1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        active_warp = r_off < group_count
        if active_warp:
            is_act_row = (r_off + q) < group_count
            tok_q = (
                ld_shared_u32(tok_ids_smem + ((r_off + q) << Int32(2))).to(Int32)
                if is_act_row
                else Int32(0)
            )
            a_row_w = Int64(tok_q) * Int64(self.latent_dim // 4)
            sf_row_b = Int64(latent_sf_u8.iterator.toint()) + Int64(tok_q) * Int64(
                self.latent_dim // 32
            )

            tile0 = (
                Int64(expert) * Int64(self.n_tiles_fc1_n256) + Int64(pt256)
            ) * Int64(self.k_slices_fc1)
            b_base0 = (tile0 + Int64(k_begin)) * Int64(4096) + w_in_kb
            w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                get_ptr_as_int64(w1_rp, b_base0), l2_pol
            )
            w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                get_ptr_as_int64(w1_rp, b_base0 + Int64(1024)), l2_pol
            )

            csf_r0 = half_w * Int32(64) + row_lo_64
            warp_row_lo = w_sub * Int32(32)
            csf_base = Int64(0)
            vo_base = Int64(0)
            src_rec_base = Int64(0)
            codes_grp = Int64(0)
            base0_bcast = Uint32(0)
            base1_bcast = Uint32(0)
            f_lo, e_lo, f_hi, e_hi = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            cw0, cw1, f_cur, e_cur, p0_cur, v0_cur = (
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )
            sfb0_cur, sfb1_cur = Uint32(0), Uint32(0)
            if const_expr(self.csf_inline):
                st1 = self.w1_csf_reader.plane.storage
                csf_base = Int64(w1_sfb.iterator.toint())
                vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
                src_rec_base = csf_base + Int64(st1.source_records)
                base_grp = (
                    csf_base
                    + Int64(st1.bases)
                    + Int64(expert * Int32(st1.rows) + n128_tile * Int32(128))
                )
                b0 = ld_global_nc_u8(base_grp + Int64(csf_r0)).to(Uint32)
                b1 = ld_global_nc_u8(base_grp + Int64(csf_r0 + Int32(16))).to(Uint32)
                base0_bcast = byte_perm(b0, Uint32(0), Int32(0x0000))
                base1_bcast = byte_perm(b1, Uint32(0), Int32(0x0000))
                codes_grp = (
                    csf_base
                    + Int64(st1.codes)
                    + Int64(expert) * Int64(st1.code_bytes)
                    + Int64(n128_tile) * Int64(128 * st1.columns // 8)
                )
                f_lo, e_lo, f_hi, e_hi = _csf_load_bounds_warp64(
                    csf_base,
                    expert,
                    n128_tile,
                    lane,
                    column_groups=st1.column_groups,
                    page_bases_off=st1.page_bases,
                    offsets_off=st1.offsets,
                    pages=st1.pages,
                    prefixes=st1.prefixes,
                )
                f_cur, e_cur = _csf_get_bounds_warp64(
                    f_lo, e_lo, f_hi, e_hi, k_begin, column_groups=st1.column_groups
                )
                cw0, cw1 = _csf_load_cword_pair32(
                    codes_grp,
                    k_begin,
                    Int32(128),
                    csf_r0,
                    is_tail_nc2=False,
                    rows_div_128=True,
                )
                p0_cur, v0_cur = _csf_prefetch_exc0(
                    src_rec_base, vo_base, f_cur, e_cur, lane
                )
            else:
                sf_w0 = (tile0 + Int64(k_begin)) * Int64(256) + Int64(
                    (sub_n64_0 + half_w) * Int32(64) + row_lo_64
                )
                sfb0_cur = ld_global_nc_u32(get_ptr_as_int64(w1_sfb, sf_w0))
                sfb1_cur = ld_global_nc_u32(get_ptr_as_int64(w1_sfb, sf_w0 + Int64(16)))
            asc_cur = (
                ld_global_cg_u32(sf_row_b + Int64(k_begin * Int32(4)))
                if is_act_row
                else Uint32(0)
            )

            step = Int32(0)
            k_cur = k_begin
            while step < Int32(n_k):
                b_cur = (tile0 + Int64(k_cur)) * Int64(4096) + w_in_kb
                w2_0, w2_1, w2_2, w2_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w1_rp, b_cur + Int64(2048)), l2_pol
                )
                w3_0, w3_1, w3_2, w3_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w1_rp, b_cur + Int64(3072)), l2_pol
                )
                if const_expr(self.csf_inline):
                    sfb0, sfb1 = _csf_direct_finish_pair32(
                        src_rec_base,
                        vo_base,
                        base0_bcast,
                        base1_bcast,
                        cw0,
                        cw1,
                        f_cur,
                        e_cur,
                        p0_cur,
                        v0_cur,
                        csf_r0,
                        warp_row_lo,
                        lane,
                        is_tail_nc2=False,
                    )
                else:
                    sfb0, sfb1 = sfb0_cur, sfb1_cur
                asc0 = asc_cur

                ax0_0, ax2_0, ax0_1, ax2_1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if is_act_row:
                    if const_expr(self.canonical_presplit):
                        aw0 = a_row_w + Int64(k_cur * Int32(32)) + Int64(c)
                        ax0_0 = Uint32(latent_fp8_u32[aw0])
                        ax2_0 = Uint32(latent_fp8_u32[aw0 + Int64(4)])
                        ax0_1 = Uint32(latent_fp8_u32[aw0 + Int64(8)])
                        ax2_1 = Uint32(latent_fp8_u32[aw0 + Int64(12)])
                    else:
                        aw0 = a_row_w + Int64(k_cur * Int32(32)) + Int64(c << Int32(1))
                        ax0_0 = Uint32(latent_fp8_u32[aw0])
                        ax2_0 = Uint32(latent_fp8_u32[aw0 + Int64(1)])
                        ax0_1 = Uint32(latent_fp8_u32[aw0 + Int64(8)])
                        ax2_1 = Uint32(latent_fp8_u32[aw0 + Int64(9)])
                if const_expr(self.canonical_presplit):
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_0,
                        ax2_0,
                        sfb0,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_0,
                        ax2_0,
                        sfb1,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_1,
                        ax2_1,
                        sfb0,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_1,
                        ax2_1,
                        sfb1,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )
                else:
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w0_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w0_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_0,
                        ax2_0,
                        sfb0,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w0_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w0_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_0,
                        ax2_0,
                        sfb1,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w1_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w1_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_1,
                        ax2_1,
                        sfb0,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w1_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w1_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_1,
                        ax2_1,
                        sfb1,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )

                if step + Int32(1) < Int32(n_k):
                    k_nxt = k_cur + Int32(k_stride)
                    b_nxt = (tile0 + Int64(k_nxt)) * Int64(4096) + w_in_kb
                    w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w1_rp, b_nxt), l2_pol
                    )
                    w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w1_rp, b_nxt + Int64(1024)), l2_pol
                    )
                    if const_expr(self.csf_inline):
                        f_cur, e_cur = _csf_get_bounds_warp64(
                            f_lo,
                            e_lo,
                            f_hi,
                            e_hi,
                            k_nxt,
                            column_groups=self.w1_csf_reader.plane.storage.column_groups,
                        )
                        cw0, cw1 = _csf_load_cword_pair32(
                            codes_grp,
                            k_nxt,
                            Int32(128),
                            csf_r0,
                            is_tail_nc2=False,
                            rows_div_128=True,
                        )
                        p0_cur, v0_cur = _csf_prefetch_exc0(
                            src_rec_base, vo_base, f_cur, e_cur, lane
                        )
                    else:
                        sf_wn = (tile0 + Int64(k_nxt)) * Int64(256) + Int64(
                            (sub_n64_0 + half_w) * Int32(64) + row_lo_64
                        )
                        sfb0_cur = ld_global_nc_u32(get_ptr_as_int64(w1_sfb, sf_wn))
                        sfb1_cur = ld_global_nc_u32(
                            get_ptr_as_int64(w1_sfb, sf_wn + Int64(16))
                        )
                    if is_act_row:
                        asc_cur = ld_global_cg_u32(sf_row_b + Int64(k_nxt * Int32(4)))

                ax0_2, ax2_2, ax0_3, ax2_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if is_act_row:
                    if const_expr(self.canonical_presplit):
                        aw2 = a_row_w + Int64(k_cur * Int32(32) + Int32(16)) + Int64(c)
                        ax0_2 = Uint32(latent_fp8_u32[aw2])
                        ax2_2 = Uint32(latent_fp8_u32[aw2 + Int64(4)])
                        ax0_3 = Uint32(latent_fp8_u32[aw2 + Int64(8)])
                        ax2_3 = Uint32(latent_fp8_u32[aw2 + Int64(12)])
                    else:
                        aw2 = (
                            a_row_w
                            + Int64(k_cur * Int32(32) + Int32(16))
                            + Int64(c << Int32(1))
                        )
                        ax0_2 = Uint32(latent_fp8_u32[aw2])
                        ax2_2 = Uint32(latent_fp8_u32[aw2 + Int64(1)])
                        ax0_3 = Uint32(latent_fp8_u32[aw2 + Int64(8)])
                        ax2_3 = Uint32(latent_fp8_u32[aw2 + Int64(9)])
                if const_expr(self.canonical_presplit):
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_2,
                        ax2_2,
                        sfb0,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_2,
                        ax2_2,
                        sfb1,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_3,
                        ax2_3,
                        sfb0,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_3,
                        ax2_3,
                        sfb1,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                else:
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w2_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w2_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_2,
                        ax2_2,
                        sfb0,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w2_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w2_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_2,
                        ax2_2,
                        sfb1,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w3_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w3_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_3,
                        ax2_3,
                        sfb0,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w3_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w3_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_3,
                        ax2_3,
                        sfb1,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                step += Int32(1)
                k_cur += Int32(k_stride)

        # Stage warp's 8 rows x 32 cols into SMEM: [num_warps, 256] floats (4 KB SmallM / 8 KB MidM).
        ep_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((self.num_warps * 256,)),
        )
        wb = warp * Int32(256)
        r_lo = c * Int32(2)
        ep_smem[wb + r_lo * Int32(32) + q] = a0_0
        ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + q] = a0_1
        ep_smem[wb + r_lo * Int32(32) + q + Int32(8)] = a0_2
        ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + q + Int32(8)] = a0_3
        ep_smem[wb + r_lo * Int32(32) + q + Int32(16)] = a1_0
        ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + q + Int32(16)] = a1_1
        ep_smem[wb + r_lo * Int32(32) + q + Int32(24)] = a1_2
        ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + q + Int32(24)] = a1_3
        if const_expr(fc1_k_split_warps == 1):
            cute.arch.sync_warp()
        else:
            cute.arch.sync_threads()

        a1_sc = Float32(alpha1[Int64(expert)])
        fp8_base = Int64(moe_inter_fp8_ptr.toint())
        sf_base = Int64(moe_inter_sf_ptr.toint())
        col_n32 = n128_tile * Int32(128) + w_sub * Int32(32)
        lr = lane >> Int32(2)
        q4 = lane & Int32(3)
        g_row = r_off + lr
        valid_r = g_row < group_count

        emit_warp = (
            active_warp
            if const_expr(fc1_k_split_warps == 1)
            else (
                (warp < Int32(2))
                if const_expr(fc1_k_split_warps == 2)
                else (warp == Int32(0))
            )
        )
        if emit_warp:
            eb = wb + lr * Int32(32) + q4 * Int32(8)
            if const_expr(fc1_k_split_warps == 4):
                v0 = (
                    ep_smem[eb]
                    + ep_smem[eb + Int32(256)]
                    + ep_smem[eb + Int32(512)]
                    + ep_smem[eb + Int32(768)]
                )
                v1 = (
                    ep_smem[eb + Int32(1)]
                    + ep_smem[eb + Int32(257)]
                    + ep_smem[eb + Int32(513)]
                    + ep_smem[eb + Int32(769)]
                )
                v2 = (
                    ep_smem[eb + Int32(2)]
                    + ep_smem[eb + Int32(258)]
                    + ep_smem[eb + Int32(514)]
                    + ep_smem[eb + Int32(770)]
                )
                v3 = (
                    ep_smem[eb + Int32(3)]
                    + ep_smem[eb + Int32(259)]
                    + ep_smem[eb + Int32(515)]
                    + ep_smem[eb + Int32(771)]
                )
                v4 = (
                    ep_smem[eb + Int32(4)]
                    + ep_smem[eb + Int32(260)]
                    + ep_smem[eb + Int32(516)]
                    + ep_smem[eb + Int32(772)]
                )
                v5 = (
                    ep_smem[eb + Int32(5)]
                    + ep_smem[eb + Int32(261)]
                    + ep_smem[eb + Int32(517)]
                    + ep_smem[eb + Int32(773)]
                )
                v6 = (
                    ep_smem[eb + Int32(6)]
                    + ep_smem[eb + Int32(262)]
                    + ep_smem[eb + Int32(518)]
                    + ep_smem[eb + Int32(774)]
                )
                v7 = (
                    ep_smem[eb + Int32(7)]
                    + ep_smem[eb + Int32(263)]
                    + ep_smem[eb + Int32(519)]
                    + ep_smem[eb + Int32(775)]
                )
            elif const_expr(fc1_k_split_warps == 2):
                v0 = ep_smem[eb] + ep_smem[eb + Int32(512)]
                v1 = ep_smem[eb + Int32(1)] + ep_smem[eb + Int32(513)]
                v2 = ep_smem[eb + Int32(2)] + ep_smem[eb + Int32(514)]
                v3 = ep_smem[eb + Int32(3)] + ep_smem[eb + Int32(515)]
                v4 = ep_smem[eb + Int32(4)] + ep_smem[eb + Int32(516)]
                v5 = ep_smem[eb + Int32(5)] + ep_smem[eb + Int32(517)]
                v6 = ep_smem[eb + Int32(6)] + ep_smem[eb + Int32(518)]
                v7 = ep_smem[eb + Int32(7)] + ep_smem[eb + Int32(519)]
            else:
                v0 = ep_smem[eb]
                v1 = ep_smem[eb + Int32(1)]
                v2 = ep_smem[eb + Int32(2)]
                v3 = ep_smem[eb + Int32(3)]
                v4 = ep_smem[eb + Int32(4)]
                v5 = ep_smem[eb + Int32(5)]
                v6 = ep_smem[eb + Int32(6)]
                v7 = ep_smem[eb + Int32(7)]
            f0 = _clamped_relu2_accurate(
                a1_sc * v0, clamp_scale, inv_clamp_scale, round_before_square=True
            )
            f1 = _clamped_relu2_accurate(
                a1_sc * v1, clamp_scale, inv_clamp_scale, round_before_square=True
            )
            f2 = _clamped_relu2_accurate(
                a1_sc * v2, clamp_scale, inv_clamp_scale, round_before_square=True
            )
            f3 = _clamped_relu2_accurate(
                a1_sc * v3, clamp_scale, inv_clamp_scale, round_before_square=True
            )
            f4 = _clamped_relu2_accurate(
                a1_sc * v4, clamp_scale, inv_clamp_scale, round_before_square=True
            )
            f5 = _clamped_relu2_accurate(
                a1_sc * v5, clamp_scale, inv_clamp_scale, round_before_square=True
            )
            f6 = _clamped_relu2_accurate(
                a1_sc * v6, clamp_scale, inv_clamp_scale, round_before_square=True
            )
            f7 = _clamped_relu2_accurate(
                a1_sc * v7, clamp_scale, inv_clamp_scale, round_before_square=True
            )
            pair_r = (
                ld_shared_u32(pair_ids_smem + (g_row << Int32(2))).to(Int32)
                if valid_r
                else Int32(0)
            )
            _store_mxfp8_n32_4lane(
                f0,
                f1,
                f2,
                f3,
                f4,
                f5,
                f6,
                f7,
                fp8_base,
                sf_base,
                pair_r if valid_r else Int32(1),
                (pair_r + Int32(1)) if valid_r else Int32(0),
                self.inter_local,
                col_n32,
                q4,
            )
        cute.arch.sync_threads()

    @cute.jit
    def _run_fc2_n128_task(
        self,
        moe_inter_fp8_u32: cute.Tensor,
        moe_inter_sf_u8: cute.Tensor,
        w2_rp: cute.Tensor,
        w2_sfb: cute.Tensor,
        alpha2: cute.Tensor,
        fc2_routes_ptr: cute.Pointer,
        expert: Int32,
        n128_tile: Int32,
        group_count: Int32,
        pair_ids_smem: Int32,
        tid: Int32,
    ) -> None:
        """100%-coalesced LDG.E.128 W4A8 MXFP4 FC2 (N128, CSF & dense, SmallM & MidM)."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        l2_pol = create_l2_evict_first_policy()

        w_sub = warp if const_expr(self.is_small_m) else (warp & Int32(3))
        r_off = (
            Int32(0) if const_expr(self.is_small_m) else ((warp >> Int32(2)) * Int32(8))
        )
        if r_off < group_count:
            pt256 = n128_tile >> Int32(1)
            sub_n128 = n128_tile & Int32(1)
            half_w = w_sub >> Int32(1)
            n32_w = w_sub & Int32(1)
            sub_n64_0 = sub_n128 * Int32(2)
            row_lo_64 = (n32_w * Int32(4) + (lane & Int32(1))) * Int32(8) + q
            w_in_kb = Int64(
                (sub_n64_0 + half_w) * Int32(256) + n32_w * Int32(128) + lane * Int32(4)
            )

            tile0 = (
                Int64(expert) * Int64(self.n_tiles_fc2_n256) + Int64(pt256)
            ) * Int64(self.k_slices_fc2)
            b_base0 = tile0 * Int64(4096) + w_in_kb
            w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                get_ptr_as_int64(w2_rp, b_base0), l2_pol
            )
            w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                get_ptr_as_int64(w2_rp, b_base0 + Int64(1024)), l2_pol
            )

            is_act_row = (r_off + q) < group_count
            a_pair = (
                ld_shared_u32(pair_ids_smem + ((r_off + q) << Int32(2))).to(Int32)
                if is_act_row
                else Int32(0)
            )
            a_row_w = Int64(a_pair) * Int64(self.inter_local // 4)
            sf_row_b = Int64(moe_inter_sf_u8.iterator.toint()) + Int64(a_pair) * Int64(
                self.inter_local // 32
            )
            a2_sc = Float32(alpha2[Int64(expert)])

            csf_r0 = half_w * Int32(64) + row_lo_64
            warp_row_lo = w_sub * Int32(32)
            csf_base = Int64(0)
            vo_base = Int64(0)
            src_rec_base = Int64(0)
            codes_grp = Int64(0)
            base0_bcast = Uint32(0)
            base1_bcast = Uint32(0)
            f_lo, e_lo, f_hi, e_hi = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            cw0, cw1, f_cur, e_cur, p0_cur, v0_cur = (
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )
            sfb0_cur, sfb1_cur = Uint32(0), Uint32(0)
            if const_expr(self.csf_inline):
                st2 = self.w2_csf_reader.plane.storage
                csf_base = Int64(w2_sfb.iterator.toint())
                vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
                src_rec_base = csf_base + Int64(st2.source_records)
                base_grp = (
                    csf_base
                    + Int64(st2.bases)
                    + Int64(expert * Int32(st2.rows) + n128_tile * Int32(128))
                )
                b0 = ld_global_nc_u8(base_grp + Int64(csf_r0)).to(Uint32)
                b1 = ld_global_nc_u8(base_grp + Int64(csf_r0 + Int32(16))).to(Uint32)
                base0_bcast = byte_perm(b0, Uint32(0), Int32(0x0000))
                base1_bcast = byte_perm(b1, Uint32(0), Int32(0x0000))
                codes_grp = (
                    csf_base
                    + Int64(st2.codes)
                    + Int64(expert) * Int64(st2.code_bytes)
                    + Int64(n128_tile) * Int64(128 * st2.columns // 8)
                )
                f_lo, e_lo, f_hi, e_hi = _csf_load_bounds_warp64(
                    csf_base,
                    expert,
                    n128_tile,
                    lane,
                    column_groups=st2.column_groups,
                    page_bases_off=st2.page_bases,
                    offsets_off=st2.offsets,
                    pages=st2.pages,
                    prefixes=st2.prefixes,
                )
                f_cur, e_cur = _csf_get_bounds_warp64(
                    f_lo, e_lo, f_hi, e_hi, Int32(0), column_groups=st2.column_groups
                )
                cw0, cw1 = _csf_load_cword_pair32(
                    codes_grp,
                    Int32(0),
                    Int32(128),
                    csf_r0,
                    is_tail_nc2=False,
                    rows_div_128=True,
                )
                p0_cur, v0_cur = _csf_prefetch_exc0(
                    src_rec_base, vo_base, f_cur, e_cur, lane
                )
            else:
                sf_w0 = tile0 * Int64(256) + Int64(
                    (sub_n64_0 + half_w) * Int32(64) + row_lo_64
                )
                sfb0_cur = ld_global_nc_u32(get_ptr_as_int64(w2_sfb, sf_w0))
                sfb1_cur = ld_global_nc_u32(get_ptr_as_int64(w2_sfb, sf_w0 + Int64(16)))
            asc_cur = ld_global_cg_u32(sf_row_b) if is_act_row else Uint32(0)

            a0_0, a0_1, a0_2, a0_3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            a1_0, a1_1, a1_2, a1_3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )

            for k_cur in cutlass.range_constexpr(self.k_slices_fc2):
                b_cur = (tile0 + Int64(k_cur)) * Int64(4096) + w_in_kb
                w2_0, w2_1, w2_2, w2_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_cur + Int64(2048)), l2_pol
                )
                w3_0, w3_1, w3_2, w3_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_cur + Int64(3072)), l2_pol
                )
                if const_expr(self.csf_inline):
                    sfb0, sfb1 = _csf_direct_finish_pair32(
                        src_rec_base,
                        vo_base,
                        base0_bcast,
                        base1_bcast,
                        cw0,
                        cw1,
                        f_cur,
                        e_cur,
                        p0_cur,
                        v0_cur,
                        csf_r0,
                        warp_row_lo,
                        lane,
                        is_tail_nc2=False,
                    )
                else:
                    sfb0, sfb1 = sfb0_cur, sfb1_cur
                asc0 = asc_cur

                ax0_0, ax2_0, ax0_1, ax2_1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if is_act_row:
                    if const_expr(self.canonical_presplit):
                        aw0 = a_row_w + Int64(k_cur * 32) + Int64(c)
                        ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                        ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(4)])
                        ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                        ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(12)])
                    else:
                        aw0 = a_row_w + Int64(k_cur * 32) + Int64(c << Int32(1))
                        ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                        ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(1)])
                        ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                        ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(9)])
                if const_expr(self.canonical_presplit):
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_0,
                        ax2_0,
                        sfb0,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_0,
                        ax2_0,
                        sfb1,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_1,
                        ax2_1,
                        sfb0,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_1,
                        ax2_1,
                        sfb1,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )
                else:
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w0_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w0_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_0,
                        ax2_0,
                        sfb0,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w0_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w0_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_0,
                        ax2_0,
                        sfb1,
                        asc0,
                        bid_a=0,
                        bid_b=0,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w1_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w1_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_1,
                        ax2_1,
                        sfb0,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w1_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w1_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_1,
                        ax2_1,
                        sfb1,
                        asc0,
                        bid_a=1,
                        bid_b=1,
                    )

                if const_expr(k_cur + 1 < self.k_slices_fc2):
                    b_nxt = (tile0 + Int64(k_cur + 1)) * Int64(4096) + w_in_kb
                    w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w2_rp, b_nxt), l2_pol
                    )
                    w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w2_rp, b_nxt + Int64(1024)), l2_pol
                    )
                    if const_expr(self.csf_inline):
                        st2 = self.w2_csf_reader.plane.storage
                        f_cur, e_cur = _csf_get_bounds_warp64(
                            f_lo,
                            e_lo,
                            f_hi,
                            e_hi,
                            Int32(k_cur + 1),
                            column_groups=st2.column_groups,
                        )
                        cw0, cw1 = _csf_load_cword_pair32(
                            codes_grp,
                            Int32(k_cur + 1),
                            Int32(128),
                            csf_r0,
                            is_tail_nc2=False,
                            rows_div_128=True,
                        )
                        p0_cur, v0_cur = _csf_prefetch_exc0(
                            src_rec_base, vo_base, f_cur, e_cur, lane
                        )
                    else:
                        sf_wn = (tile0 + Int64(k_cur + 1)) * Int64(256) + Int64(
                            (sub_n64_0 + half_w) * Int32(64) + row_lo_64
                        )
                        sfb0_cur = ld_global_nc_u32(get_ptr_as_int64(w2_sfb, sf_wn))
                        sfb1_cur = ld_global_nc_u32(
                            get_ptr_as_int64(w2_sfb, sf_wn + Int64(16))
                        )
                    if is_act_row:
                        asc_cur = ld_global_cg_u32(sf_row_b + Int64((k_cur + 1) * 4))

                ax0_2, ax2_2, ax0_3, ax2_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if is_act_row:
                    if const_expr(self.canonical_presplit):
                        aw2 = a_row_w + Int64(k_cur * 32 + 16) + Int64(c)
                        ax0_2 = Uint32(moe_inter_fp8_u32[aw2])
                        ax2_2 = Uint32(moe_inter_fp8_u32[aw2 + Int64(4)])
                        ax0_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(8)])
                        ax2_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(12)])
                    else:
                        aw2 = a_row_w + Int64(k_cur * 32 + 16) + Int64(c << Int32(1))
                        ax0_2 = Uint32(moe_inter_fp8_u32[aw2])
                        ax2_2 = Uint32(moe_inter_fp8_u32[aw2 + Int64(1)])
                        ax0_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(8)])
                        ax2_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(9)])
                if const_expr(self.canonical_presplit):
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_2,
                        ax2_2,
                        sfb0,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_2,
                        ax2_2,
                        sfb1,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_3,
                        ax2_3,
                        sfb0,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_3,
                        ax2_3,
                        sfb1,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                else:
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w2_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w2_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_2,
                        ax2_2,
                        sfb0,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w2_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w2_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_2,
                        ax2_2,
                        sfb1,
                        asc0,
                        bid_a=2,
                        bid_b=2,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w3_0)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w3_1)
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_3,
                        ax2_3,
                        sfb0,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )
                    u0, u2 = e2m1x8_to_qmma_e2m1x8(w3_2)
                    u1, u3 = e2m1x8_to_qmma_e2m1x8(w3_3)
                    a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                        a1_0,
                        a1_1,
                        a1_2,
                        a1_3,
                        u0,
                        u1,
                        u2,
                        u3,
                        ax0_3,
                        ax2_3,
                        sfb1,
                        asc0,
                        bid_a=3,
                        bid_b=3,
                    )

            fc2_base = Int64(fc2_routes_ptr.toint())
            col0 = n128_tile * Int32(128) + w_sub * Int32(32)
            self._store_fc2_warp_m16_bf16(
                fc2_base,
                pair_ids_smem,
                col0,
                group_count,
                a2_sc,
                r_off,
                a0_0,
                a0_1,
                a0_2,
                a0_3,
                lane,
            )
            self._store_fc2_warp_m16_bf16(
                fc2_base,
                pair_ids_smem,
                col0 + Int32(16),
                group_count,
                a2_sc,
                r_off,
                a1_0,
                a1_1,
                a1_2,
                a1_3,
                lane,
            )

    @cute.jit
    def _run_fc2_n64_k2_smallm_task(
        self,
        moe_inter_fp8_u32: cute.Tensor,
        moe_inter_sf_u8: cute.Tensor,
        w2_rp: cute.Tensor,
        w2_sfb: cute.Tensor,
        alpha2: cute.Tensor,
        fc2_routes_ptr: cute.Pointer,
        smem_base: Int32,
        expert: Int32,
        n64_tile: Int32,
        group_count: Int32,
        pair_ids_smem: Int32,
        tid: Int32,
    ) -> None:
        """SmallM 2-way in-CTA K-split N64 W4A8 FC2 (0 global split-K, 24 tasks/group)."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        l2_pol = create_l2_evict_first_policy()

        pt256 = n64_tile >> Int32(2)
        sub_n64 = n64_tile & Int32(3)
        sub_n128 = sub_n64 >> Int32(1)
        half_w = sub_n64 & Int32(1)
        n128_tile = pt256 * Int32(2) + sub_n128
        n32_w = warp & Int32(1)
        k_half = warp >> Int32(1)
        row_lo_64 = (n32_w * Int32(4) + (lane & Int32(1))) * Int32(8) + q
        w_in_kb = Int64(sub_n64 * Int32(256) + n32_w * Int32(128) + lane * Int32(4))

        tile0 = (Int64(expert) * Int64(self.n_tiles_fc2_n256) + Int64(pt256)) * Int64(
            self.k_slices_fc2
        )
        b_base0 = (tile0 + Int64(k_half)) * Int64(4096) + w_in_kb
        w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
            get_ptr_as_int64(w2_rp, b_base0), l2_pol
        )
        w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
            get_ptr_as_int64(w2_rp, b_base0 + Int64(1024)), l2_pol
        )

        is_act_row = q < group_count
        a_pair = (
            ld_shared_u32(pair_ids_smem + (q << Int32(2))).to(Int32)
            if is_act_row
            else Int32(0)
        )
        a_row_w = Int64(a_pair) * Int64(self.inter_local // 4)
        sf_row_b = Int64(moe_inter_sf_u8.iterator.toint()) + Int64(a_pair) * Int64(
            self.inter_local // 32
        )
        a2_sc = Float32(alpha2[Int64(expert)])

        csf_r0 = half_w * Int32(64) + row_lo_64
        warp_row_lo = half_w * Int32(64) + n32_w * Int32(32)
        csf_base = Int64(0)
        vo_base = Int64(0)
        src_rec_base = Int64(0)
        codes_grp = Int64(0)
        base0_bcast = Uint32(0)
        base1_bcast = Uint32(0)
        f_lo, e_lo, f_hi, e_hi = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        cw0, cw1, f_cur, e_cur, p0_cur, v0_cur = (
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
            Uint32(0),
        )
        sfb0_cur, sfb1_cur = Uint32(0), Uint32(0)
        if const_expr(self.csf_inline):
            st2 = self.w2_csf_reader.plane.storage
            csf_base = Int64(w2_sfb.iterator.toint())
            vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
            src_rec_base = csf_base + Int64(st2.source_records)
            base_grp = (
                csf_base
                + Int64(st2.bases)
                + Int64(expert * Int32(st2.rows) + n128_tile * Int32(128))
            )
            b0 = ld_global_nc_u8(base_grp + Int64(csf_r0)).to(Uint32)
            b1 = ld_global_nc_u8(base_grp + Int64(csf_r0 + Int32(16))).to(Uint32)
            base0_bcast = byte_perm(b0, Uint32(0), Int32(0x0000))
            base1_bcast = byte_perm(b1, Uint32(0), Int32(0x0000))
            codes_grp = (
                csf_base
                + Int64(st2.codes)
                + Int64(expert) * Int64(st2.code_bytes)
                + Int64(n128_tile) * Int64(128 * st2.columns // 8)
            )
            f_lo, e_lo, f_hi, e_hi = _csf_load_bounds_warp64(
                csf_base,
                expert,
                n128_tile,
                lane,
                column_groups=st2.column_groups,
                page_bases_off=st2.page_bases,
                offsets_off=st2.offsets,
                pages=st2.pages,
                prefixes=st2.prefixes,
            )
            f_cur, e_cur = _csf_get_bounds_warp64(
                f_lo, e_lo, f_hi, e_hi, k_half, column_groups=st2.column_groups
            )
            cw0, cw1 = _csf_load_cword_pair32(
                codes_grp,
                k_half,
                Int32(128),
                csf_r0,
                is_tail_nc2=False,
                rows_div_128=True,
            )
            p0_cur, v0_cur = _csf_prefetch_exc0(
                src_rec_base, vo_base, f_cur, e_cur, lane
            )
        else:
            sf_w0 = (tile0 + Int64(k_half)) * Int64(256) + Int64(
                sub_n64 * Int32(64) + row_lo_64
            )
            sfb0_cur = ld_global_nc_u32(get_ptr_as_int64(w2_sfb, sf_w0))
            sfb1_cur = ld_global_nc_u32(get_ptr_as_int64(w2_sfb, sf_w0 + Int64(16)))
        asc_cur = (
            ld_global_cg_u32(sf_row_b + Int64(k_half * Int32(4)))
            if is_act_row
            else Uint32(0)
        )

        a0_0, a0_1, a0_2, a0_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a1_0, a1_1, a1_2, a1_3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        k_iters = self.k_slices_fc2 // 2
        for ki in cutlass.range_constexpr(k_iters):
            k_cur = Int32(ki * 2) + k_half
            b_cur = (tile0 + Int64(k_cur)) * Int64(4096) + w_in_kb
            w2_0, w2_1, w2_2, w2_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                get_ptr_as_int64(w2_rp, b_cur + Int64(2048)), l2_pol
            )
            w3_0, w3_1, w3_2, w3_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                get_ptr_as_int64(w2_rp, b_cur + Int64(3072)), l2_pol
            )
            if const_expr(self.csf_inline):
                sfb0, sfb1 = _csf_direct_finish_pair32(
                    src_rec_base,
                    vo_base,
                    base0_bcast,
                    base1_bcast,
                    cw0,
                    cw1,
                    f_cur,
                    e_cur,
                    p0_cur,
                    v0_cur,
                    csf_r0,
                    warp_row_lo,
                    lane,
                    is_tail_nc2=False,
                )
            else:
                sfb0, sfb1 = sfb0_cur, sfb1_cur
            asc0 = asc_cur

            ax0_0, ax2_0, ax0_1, ax2_1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if is_act_row:
                if const_expr(self.canonical_presplit):
                    aw0 = a_row_w + Int64(k_cur * Int32(32)) + Int64(c)
                    ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                    ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(4)])
                    ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                    ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(12)])
                else:
                    aw0 = a_row_w + Int64(k_cur * Int32(32)) + Int64(c << Int32(1))
                    ax0_0 = Uint32(moe_inter_fp8_u32[aw0])
                    ax2_0 = Uint32(moe_inter_fp8_u32[aw0 + Int64(1)])
                    ax0_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(8)])
                    ax2_1 = Uint32(moe_inter_fp8_u32[aw0 + Int64(9)])
            if const_expr(self.canonical_presplit):
                u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_0)
                u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_0,
                    ax2_0,
                    sfb0,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w0_2)
                u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w0_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_0,
                    ax2_0,
                    sfb1,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_0)
                u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_1,
                    ax2_1,
                    sfb0,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w1_2)
                u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w1_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_1,
                    ax2_1,
                    sfb1,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )
            else:
                u0, u2 = e2m1x8_to_qmma_e2m1x8(w0_0)
                u1, u3 = e2m1x8_to_qmma_e2m1x8(w0_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_0,
                    ax2_0,
                    sfb0,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8(w0_2)
                u1, u3 = e2m1x8_to_qmma_e2m1x8(w0_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_0,
                    ax2_0,
                    sfb1,
                    asc0,
                    bid_a=0,
                    bid_b=0,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8(w1_0)
                u1, u3 = e2m1x8_to_qmma_e2m1x8(w1_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_1,
                    ax2_1,
                    sfb0,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8(w1_2)
                u1, u3 = e2m1x8_to_qmma_e2m1x8(w1_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_1,
                    ax2_1,
                    sfb1,
                    asc0,
                    bid_a=1,
                    bid_b=1,
                )

            if const_expr(ki + 1 < k_iters):
                k_nxt = Int32((ki + 1) * 2) + k_half
                b_nxt = (tile0 + Int64(k_nxt)) * Int64(4096) + w_in_kb
                w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_nxt), l2_pol
                )
                w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp, b_nxt + Int64(1024)), l2_pol
                )
                if const_expr(self.csf_inline):
                    st2 = self.w2_csf_reader.plane.storage
                    f_cur, e_cur = _csf_get_bounds_warp64(
                        f_lo, e_lo, f_hi, e_hi, k_nxt, column_groups=st2.column_groups
                    )
                    cw0, cw1 = _csf_load_cword_pair32(
                        codes_grp,
                        k_nxt,
                        Int32(128),
                        csf_r0,
                        is_tail_nc2=False,
                        rows_div_128=True,
                    )
                    p0_cur, v0_cur = _csf_prefetch_exc0(
                        src_rec_base, vo_base, f_cur, e_cur, lane
                    )
                else:
                    sf_wn = (tile0 + Int64(k_nxt)) * Int64(256) + Int64(
                        sub_n64 * Int32(64) + row_lo_64
                    )
                    sfb0_cur = ld_global_nc_u32(get_ptr_as_int64(w2_sfb, sf_wn))
                    sfb1_cur = ld_global_nc_u32(
                        get_ptr_as_int64(w2_sfb, sf_wn + Int64(16))
                    )
                if is_act_row:
                    asc_cur = ld_global_cg_u32(sf_row_b + Int64(k_nxt * Int32(4)))

            ax0_2, ax2_2, ax0_3, ax2_3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            if is_act_row:
                if const_expr(self.canonical_presplit):
                    aw2 = a_row_w + Int64(k_cur * Int32(32) + Int32(16)) + Int64(c)
                    ax0_2 = Uint32(moe_inter_fp8_u32[aw2])
                    ax2_2 = Uint32(moe_inter_fp8_u32[aw2 + Int64(4)])
                    ax0_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(8)])
                    ax2_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(12)])
                else:
                    aw2 = (
                        a_row_w
                        + Int64(k_cur * Int32(32) + Int32(16))
                        + Int64(c << Int32(1))
                    )
                    ax0_2 = Uint32(moe_inter_fp8_u32[aw2])
                    ax2_2 = Uint32(moe_inter_fp8_u32[aw2 + Int64(1)])
                    ax0_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(8)])
                    ax2_3 = Uint32(moe_inter_fp8_u32[aw2 + Int64(9)])
            if const_expr(self.canonical_presplit):
                u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_0)
                u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_2,
                    ax2_2,
                    sfb0,
                    asc0,
                    bid_a=2,
                    bid_b=2,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w2_2)
                u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w2_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_2,
                    ax2_2,
                    sfb1,
                    asc0,
                    bid_a=2,
                    bid_b=2,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_0)
                u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_3,
                    ax2_3,
                    sfb0,
                    asc0,
                    bid_a=3,
                    bid_b=3,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8_presplit(w3_2)
                u1, u3 = e2m1x8_to_qmma_e2m1x8_presplit(w3_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_3,
                    ax2_3,
                    sfb1,
                    asc0,
                    bid_a=3,
                    bid_b=3,
                )
            else:
                u0, u2 = e2m1x8_to_qmma_e2m1x8(w2_0)
                u1, u3 = e2m1x8_to_qmma_e2m1x8(w2_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_2,
                    ax2_2,
                    sfb0,
                    asc0,
                    bid_a=2,
                    bid_b=2,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8(w2_2)
                u1, u3 = e2m1x8_to_qmma_e2m1x8(w2_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_2,
                    ax2_2,
                    sfb1,
                    asc0,
                    bid_a=2,
                    bid_b=2,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8(w3_0)
                u1, u3 = e2m1x8_to_qmma_e2m1x8(w3_1)
                a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_3,
                    ax2_3,
                    sfb0,
                    asc0,
                    bid_a=3,
                    bid_b=3,
                )
                u0, u2 = e2m1x8_to_qmma_e2m1x8(w3_2)
                u1, u3 = e2m1x8_to_qmma_e2m1x8(w3_3)
                a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    u0,
                    u1,
                    u2,
                    u3,
                    ax0_3,
                    ax2_3,
                    sfb1,
                    asc0,
                    bid_a=3,
                    bid_b=3,
                )

        # Reduce k_half=1 into k_half=0 via 2,048 B SMEM (warps 2,3 write, warps 0,1 add & store).
        k_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((2 * 256,)),
        )
        if k_half == Int32(1):
            kb = n32_w * Int32(256) + lane * Int32(8)
            k_smem[kb + Int32(0)] = a0_0
            k_smem[kb + Int32(1)] = a0_1
            k_smem[kb + Int32(2)] = a0_2
            k_smem[kb + Int32(3)] = a0_3
            k_smem[kb + Int32(4)] = a1_0
            k_smem[kb + Int32(5)] = a1_1
            k_smem[kb + Int32(6)] = a1_2
            k_smem[kb + Int32(7)] = a1_3
        cute.arch.sync_threads()
        if k_half == Int32(0):
            kb = n32_w * Int32(256) + lane * Int32(8)
            a0_0 = a0_0 + k_smem[kb + Int32(0)]
            a0_1 = a0_1 + k_smem[kb + Int32(1)]
            a0_2 = a0_2 + k_smem[kb + Int32(2)]
            a0_3 = a0_3 + k_smem[kb + Int32(3)]
            a1_0 = a1_0 + k_smem[kb + Int32(4)]
            a1_1 = a1_1 + k_smem[kb + Int32(5)]
            a1_2 = a1_2 + k_smem[kb + Int32(6)]
            a1_3 = a1_3 + k_smem[kb + Int32(7)]
            fc2_base = Int64(fc2_routes_ptr.toint())
            col0 = n64_tile * Int32(64) + n32_w * Int32(32)
            self._store_fc2_warp_m16_bf16(
                fc2_base,
                pair_ids_smem,
                col0,
                group_count,
                a2_sc,
                Int32(0),
                a0_0,
                a0_1,
                a0_2,
                a0_3,
                lane,
            )
            self._store_fc2_warp_m16_bf16(
                fc2_base,
                pair_ids_smem,
                col0 + Int32(16),
                group_count,
                a2_sc,
                Int32(0),
                a1_0,
                a1_1,
                a1_2,
                a1_3,
                lane,
            )
        cute.arch.sync_threads()

    @cute.jit
    def __call__(
        self,
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        shortcut_in: cute.Pointer,
        ffn_in: cute.Pointer,
        streams_or_resid: cute.Pointer,
        valid_or_pos: cute.Pointer,
        gate_w: cute.Pointer,
        router_biases: cute.Pointer,
        down_w: cute.Pointer,
        routed_norm_w: cute.Pointer,
        up_w: cute.Pointer,
        w1_rp: cute.Pointer,
        w1_sfb: cute.Pointer,
        alpha1: cute.Pointer,
        w2_rp: cute.Pointer,
        w2_sfb: cute.Pointer,
        alpha2: cute.Pointer,
        sh_w1: cute.Pointer,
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
        mixer_local: cute.Pointer,
        mixer_write_logit: cute.Pointer,
        mixer_retention_logit: cute.Pointer,
        ffn_read_logit: cute.Pointer,
        ffn_norm_w: cute.Pointer,
        precomp_local_latent: cute.Pointer,
        scratch: cute.Pointer,
        work_scratch: cute.Pointer,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        routed_scale: Float32,
        clamp_scale: Float32,
        max_forget: Float32,
        norm_eps: Float32,
        rows: Int32,
        rank: Int32,
        slot_mode: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            peer_ptrs,
            signal_ptrs,
            shortcut_in,
            ffn_in,
            streams_or_resid,
            valid_or_pos,
            gate_w,
            router_biases,
            down_w,
            routed_norm_w,
            up_w,
            w1_rp,
            w1_sfb,
            alpha1,
            w2_rp,
            w2_sfb,
            alpha2,
            sh_w1,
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
            mixer_local,
            mixer_write_logit,
            mixer_retention_logit,
            ffn_read_logit,
            ffn_norm_w,
            precomp_local_latent,
            scratch,
            work_scratch,
            shard_packs,
            region_packs,
            bank_stride_packs,
            ag_off_packs,
            routed_scale,
            clamp_scale,
            max_forget,
            norm_eps,
            rows,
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
        peer_ptrs: cute.Pointer,
        signal_ptrs: cute.Pointer,
        shortcut_in: cute.Pointer,
        ffn_in: cute.Pointer,
        streams_or_resid: cute.Pointer,
        valid_or_pos: cute.Pointer,
        gate_w: cute.Pointer,
        router_biases: cute.Pointer,
        down_w: cute.Pointer,
        routed_norm_w: cute.Pointer,
        up_w: cute.Pointer,
        w1_rp: cute.Pointer,
        w1_sfb: cute.Pointer,
        alpha1: cute.Pointer,
        w2_rp: cute.Pointer,
        w2_sfb: cute.Pointer,
        alpha2: cute.Pointer,
        sh_w1: cute.Pointer,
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
        mixer_local: cute.Pointer,
        mixer_write_logit: cute.Pointer,
        mixer_retention_logit: cute.Pointer,
        ffn_read_logit: cute.Pointer,
        ffn_norm_w: cute.Pointer,
        precomp_local_latent: cute.Pointer,
        scratch: cute.Pointer,
        work_scratch: cute.Pointer,
        shard_packs: Int64,
        region_packs: Int64,
        bank_stride_packs: Int64,
        ag_off_packs: Int64,
        routed_scale: Float32,
        clamp_scale: Float32,
        max_forget: Float32,
        norm_eps: Float32,
        rows: Int32,
        rank: Int32,
        slot_mode: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        grid_ctas = Int32(gdim)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        # In absorb_mixer_ar mode (Schedule B2), NO griddepcontrol_wait() at entry so
        # gate + down_proj overlap immediately with Mistral5GdpDecodeKernel Stage 2+3!
        if const_expr(self.use_pdl and (not self.absorb_mixer_ar)):
            cute.arch.griddepcontrol_wait()

        # Single static unioned shared memory buffer strictly <= GB202 SMEM limit!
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
        pair_ids_smem = smem_base + Int32(self.ctrl_offset + 64)
        tok_ids_smem = smem_base + Int32(self.ctrl_offset + 128)

        layout = self.scratch_layout()
        sync_base = Int64(scratch.toint())
        valid_base = Int64(valid_or_pos.toint())
        inv_clamp_scale = _div_rn_f32(Float32(1.0), clamp_scale)

        # Read monotonic replay tag & Lamport epoch once at kernel entry (zero atomics!).
        if tid == Int32(0):
            cur_ep = ld_global_acquire_i32(sync_base + Int64(layout.epoch_word_off))
            smem_flag[8] = cur_ep + Int32(1)  # replay_tag
            if const_expr(self.world_size > 1):
                gen = tile_ar_read_epoch_only(signal_ptrs, rank, slot_mode)
                smem_flag[9] = gen.to(Int32)
            else:
                smem_flag[9] = Int32(0)
        cute.arch.sync_threads()
        replay_tag = smem_flag[8]
        gen_u32 = smem_flag[9].to(Uint32)
        region_bytes = region_packs * Int64(16)

        # Precompute Lamport banks:
        #   - absorb_mixer_ar=True (delta=3): gen+0=GDP_AR_5632, gen+1=Latent1536, gen+2=MoE_AR_5632
        #   - default / skip_routed_local (delta=2): gen+0=Latent1536, gen+1=MoE_AR_5632
        slot_table_m = peer_ptrs
        bank_off_m = Int64(0)
        slot_table_0 = peer_ptrs
        bank_off_0 = Int64(0)
        slot_table_1 = peer_ptrs
        bank_off_1 = Int64(0)
        if const_expr(self.world_size > 1):
            if const_expr(self.absorb_mixer_ar):
                slot_table_m, bank_off_m = tile_ar_slot_and_bank_offset(
                    peer_ptrs, gen_u32, bank_stride_packs, slot_mode, self.num_banks
                )
                slot_table_0, bank_off_0 = tile_ar_slot_and_bank_offset(
                    peer_ptrs,
                    gen_u32 + Uint32(1),
                    bank_stride_packs,
                    slot_mode,
                    self.num_banks,
                )
                slot_table_1, bank_off_1 = tile_ar_slot_and_bank_offset(
                    peer_ptrs,
                    gen_u32 + Uint32(2),
                    bank_stride_packs,
                    slot_mode,
                    self.num_banks,
                )
            else:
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
        p1_flags_ptr = _sptr(scratch, Int32, layout.p1_flags_off)
        p1_flags_base = Int64(p1_flags_ptr.toint())
        mwr_sync_base = sync_base + Int64(layout.mwr_sync_off)
        ffn_in_buf_ptr = _sptr(work_scratch, BFloat16, layout.ffn_in_buf_off)
        ffn_in_buf_base = Int64(ffn_in_buf_ptr.toint())
        mwr_sq_base = Int64(work_scratch.toint()) + Int64(layout.mwr_sq_off)
        mixer_local_base = Int64(mixer_local.toint())
        streams_base = Int64(streams_or_resid.toint())
        sh_inter_ptr = _sptr(work_scratch, BFloat16, layout.sh_inter_off)
        shared_local_ptr = _sptr(work_scratch, BFloat16, layout.shared_local_off)
        normed_slice_ptr = _sptr(work_scratch, BFloat16, layout.normed_latent_slice_off)
        normed_slice_base = Int64(normed_slice_ptr.toint())
        routed_norm_base = Int64(routed_norm_w.toint())
        col_start_up = rank * Int32(self.up_k_local)
        units_per_cta = self.num_warps * 2
        unit_in_cta = tid >> Int32(4)
        lane_16 = tid & Int32(15)
        n_gate_tasks = self.n16_gate * self.sk_gate
        n_sh1_tasks = self.n32_sh1 * self.sk_sh1
        n_down_tasks = self.n32_down * self.sk_down
        gate_done_cnt_slot = self.n16_gate
        gate_ready_sense_slot = self.n16_gate + 1
        down_flag_off_slots = self.n16_gate + 4
        sh1_flag_off_slots = down_flag_off_slots + self.n32_down
        route_claim_slot = sh1_flag_off_slots + self.n32_sh1
        route_done_slot = route_claim_slot + 1
        latent_sf_ptr = _sptr(work_scratch, Uint8, layout.latent_sf_off)

        if const_expr(self.skip_routed_local):
            # =================================================================
            # SPARSE-MQA + SHORTCUT-MOE FUSED POST-MIXER PATH (skip_routed_local=True):
            #   Stage S1: mixer_write_ffn_read (no AR) || early Lamport1536 PUSH -> Bar 1
            #   Stage S2: sh_w1 (ffn_in_buf -> sh_inter) -> Bar 2
            #   Stage S3: 352 N16 sh_w2 || Lamport1536 RECV + routed_norm -> Bar 3
            #   Stage S4: falls through to Phase 4B + Overlapped Phase 4C (delta=2)!
            # =================================================================
            precomp_lat_base = Int64(precomp_local_latent.toint())
            total_mwr = rows * Int32(self.ep_parts)
            can_ov_s1 = grid_ctas >= (total_mwr + rows)

            if can_ov_s1:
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
                        ffn_in_buf_base,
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
                        slot_table_m=slot_table_m,
                        region_bytes=region_bytes,
                        shard_packs=shard_packs,
                        bank_off_m=bank_off_m,
                        ag_off_packs=ag_off_packs,
                        rank=rank,
                        world_size=self.world_size,
                        mixer_transport=self.mixer_transport,
                    )
                elif cta < total_mwr + rows:
                    if const_expr(self.world_size > 1):
                        row_p = cta - total_mwr
                        if _is_row_active(
                            row_p, rows, valid_base, active_mode=self.active_mode
                        ):
                            t_l = unit_in_cta
                            while t_l < Int32(self.num_latent_tiles128):
                                col8 = t_l * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                                pidx_l = Int64(row_p) * Int64(
                                    self.latent_dim // 8
                                ) + Int64(col8 >> Int32(3))
                                p0, p1, p2, p3 = ld_global_v4_u32(
                                    precomp_lat_base + pidx_l * Int64(16)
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
                                        t_l,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        rank,
                                        self.world_size,
                                    )
                                t_l += Int32(units_per_cta)
                            cute.arch.sync_threads()
            else:
                tm = cta
                while tm < total_mwr:
                    row_m = tm // Int32(self.ep_parts)
                    part_m = tm - row_m * Int32(self.ep_parts)
                    _m5_mixer_write_ffn_read_task(
                        mixer_local_base,
                        streams_base,
                        mixer_write_logit,
                        mixer_retention_logit,
                        ffn_read_logit,
                        ffn_norm_w,
                        ffn_in_buf_base,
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
                        slot_table_m=slot_table_m,
                        region_bytes=region_bytes,
                        shard_packs=shard_packs,
                        bank_off_m=bank_off_m,
                        ag_off_packs=ag_off_packs,
                        rank=rank,
                        world_size=self.world_size,
                        mixer_transport=self.mixer_transport,
                    )
                    tm += grid_ctas
                if const_expr(self.world_size > 1):
                    rp = cta
                    while rp < rows:
                        if _is_row_active(
                            rp, rows, valid_base, active_mode=self.active_mode
                        ):
                            t_l = unit_in_cta
                            while t_l < Int32(self.num_latent_tiles128):
                                col8 = t_l * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                                pidx_l = Int64(rp) * Int64(
                                    self.latent_dim // 8
                                ) + Int64(col8 >> Int32(3))
                                p0, p1, p2, p3 = ld_global_v4_u32(
                                    precomp_lat_base + pidx_l * Int64(16)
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
                                        t_l,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        rank,
                                        self.world_size,
                                    )
                                t_l += Int32(units_per_cta)
                            cute.arch.sync_threads()
                        rp += grid_ctas

            # Barrier 1: ffn_in_buf visible (and Lamport1536 push in flight!).
            _tree_grid_barrier(
                sync_cnt_ptr,
                sync_sense_ptr,
                sync_tree_ptr,
                0,
                replay_tag,
                cta,
                tid,
                grid_ctas,
                slot_stride_bytes=_M5_BARRIER_STRIDE,
            )

            # Stage S2: sh_w1 reading ffn_in_buf -> sh_inter!
            if const_expr(self.is_small_m) and rows == Int32(1):
                n_s4 = (
                    self.shared_inter // 4
                )  # 448 tasks (1 warp/row, 11 exact v8 loads!)
                w_row_b = Int64(self.hidden_size * 2)
                sh1_w_b = Int64(sh_w1.toint())
                sh_int_b = Int64(sh_inter_ptr.toint())
                s_out4 = cute.make_tensor(
                    cute.make_ptr(
                        Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                    ),
                    cute.make_layout((4,)),
                )
                ts1 = cta
                while ts1 < Int32(n_s4):
                    s0 = ts1 * Int32(4)
                    a0 = _bf16_v8_dot_row1(
                        ffn_in_buf_base,
                        sh1_w_b + Int64(s0 + warp) * w_row_b,
                        lane,
                        in_features=self.hidden_size,
                        group_lanes=32,
                    )
                    if lane == Int32(0):
                        s_out4[warp] = _clamped_relu2_accurate(
                            a0, clamp_scale, inv_clamp_scale, round_before_square=False
                        )
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        st_global_v2_u32(
                            sh_int_b + Int64(s0) * Int64(2),
                            pack_f32x2_to_bfloat2(s_out4[0], s_out4[1]),
                            pack_f32x2_to_bfloat2(s_out4[2], s_out4[3]),
                        )
                    cute.arch.sync_threads()
                    ts1 += grid_ctas
            else:
                ts1 = cta
                while ts1 < Int32(n_sh1_tasks):
                    s_tile = ts1 // Int32(self.sk_sh1)
                    s_ks = ts1 - s_tile * Int32(self.sk_sh1)
                    _bf16_gemm_n32_cta(
                        ffn_in_buf_ptr,
                        sh_w1,
                        sh_inter_ptr,
                        latent_sf_ptr,
                        _sptr(work_scratch, Float32, layout.sh1_partials_off),
                        _sptr(
                            scratch,
                            Int32,
                            layout.p1_flags_off + sh1_flag_off_slots * 128,
                        ),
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
                        is_small_m=self.is_small_m,
                        max_tokens=self.max_tokens,
                        epilogue_kind=2,
                    )
                    ts1 += grid_ctas

            # Barrier 2: sh_inter visible!
            _tree_grid_barrier(
                sync_cnt_ptr,
                sync_sense_ptr,
                sync_tree_ptr,
                1,
                replay_tag,
                cta,
                tid,
                grid_ctas,
                slot_stride_bytes=_M5_BARRIER_STRIDE,
            )

            # Stage S3: Lamport1536 RECV + exact routed_norm on CTAs [0..rows-1]
            #           OVERLAPPED with 352 N16 sh_w2 tasks on CTAs [rows..grid_ctas-1]!
            can_ov_s3 = grid_ctas > rows
            if cta < rows:
                row_a = cta
                while row_a < rows:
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
                            z_col += Int32(self.threads * 8)
                        cute.arch.sync_threads()
                    else:
                        s_lat_red = smem_base
                        s_wsq = cute.make_tensor(
                            cute.make_ptr(
                                Float32,
                                smem_base + Int32(4096),
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            cute.make_layout((self.num_warps,)),
                        )
                        my_sq = Float32(0.0)
                        t_l = unit_in_cta
                        while t_l < Int32(self.num_latent_tiles128):
                            col8 = t_l * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                            pidx_l = Int64(row_a) * Int64(self.latent_dim // 8) + Int64(
                                col8 >> Int32(3)
                            )
                            sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                                precomp_lat_base + pidx_l * Int64(16)
                            )
                            r0, r1, r2, r3 = tile_ar_recv_tile128_halfwarp(
                                slot_table_0,
                                region_bytes,
                                shard_packs,
                                bank_off_0,
                                ag_off_packs,
                                row_a,
                                t_l,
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
                            st_shared_v4_u32(
                                s_lat_red + (col8 << Int32(1)), r0, r1, r2, r3
                            )
                            f0, f1 = unpack_bf16x2(r0)
                            f2, f3 = unpack_bf16x2(r1)
                            f4, f5 = unpack_bf16x2(r2)
                            f6, f7 = unpack_bf16x2(r3)
                            my_sq = my_sq + (
                                f0 * f0
                                + f1 * f1
                                + f2 * f2
                                + f3 * f3
                                + f4 * f4
                                + f5 * f5
                                + f6 * f6
                                + f7 * f7
                            )
                            t_l += Int32(units_per_cta)
                        w_sq = _warp_reduce_sum_f32(my_sq)
                        if lane == Int32(0):
                            s_wsq[warp] = w_sq
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            tot_sq = Float32(0.0)
                            for w in cutlass.range_constexpr(self.num_warps):
                                tot_sq = tot_sq + s_wsq[w]
                            s_wsq[0] = _rsqrt_exact_f32(
                                _div_rn_f32(tot_sq, Float32(self.latent_dim)) + norm_eps
                            )
                        cute.arch.sync_threads()
                        inv_rms = s_wsq[0]
                        v_idx = tid
                        n_vec8 = self.up_k_local // 8
                        while v_idx < Int32(n_vec8):
                            local_c8 = v_idx * Int32(8)
                            glob_c8 = col_start_up + local_c8
                            x0, x1, x2, x3 = ld_shared_v4_u32(
                                s_lat_red + (glob_c8 << Int32(1))
                            )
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
                                + (
                                    Int64(row_a) * Int64(self.up_k_local)
                                    + Int64(local_c8)
                                )
                                * Int64(2),
                                pack_f32x2_to_bfloat2(
                                    xf0 * inv_rms * wf0, xf1 * inv_rms * wf1
                                ),
                                pack_f32x2_to_bfloat2(
                                    xf2 * inv_rms * wf2, xf3 * inv_rms * wf3
                                ),
                                pack_f32x2_to_bfloat2(
                                    xf4 * inv_rms * wf4, xf5 * inv_rms * wf5
                                ),
                                pack_f32x2_to_bfloat2(
                                    xf6 * inv_rms * wf6, xf7 * inv_rms * wf7
                                ),
                            )
                            v_idx += Int32(self.threads)
                        cute.arch.sync_threads()
                    row_a += grid_ctas

            if (not can_ov_s3) or (cta >= rows):
                sh2_stride = (grid_ctas - rows) if can_ov_s3 else grid_ctas
                sh2_tile = (cta - rows) if can_ov_s3 else cta
                while sh2_tile < Int32(self.n16_sh2):
                    if const_expr(self.is_small_m) and rows == Int32(1):
                        _bf16_fast_gemv_n16_row1_cta(
                            sh_inter_ptr,
                            sh_w2,
                            shared_local_ptr,
                            smem_base,
                            sh2_tile,
                            tid,
                            in_features=self.shared_inter,
                            out_features=self.hidden_size,
                        )
                    else:
                        _bf16_gemm_n16_cta(
                            sh_inter_ptr,
                            sh_w2,
                            shared_local_ptr,
                            _sptr(work_scratch, Float32, layout.gate_partials_off),
                            p1_flags_ptr,
                            smem_base,
                            smem_flag,
                            sh2_tile,
                            Int32(0),
                            tid,
                            rows,
                            in_features=self.shared_inter,
                            out_features=self.hidden_size,
                            split_k=1,
                            is_small_m=self.is_small_m,
                            max_tokens=self.max_tokens,
                            out_is_f32=False,
                        )
                    sh2_tile += sh2_stride

            # Barrier 3: shared_local AND normed_latent_slice BOTH visible!
            _tree_grid_barrier(
                sync_cnt_ptr,
                sync_sense_ptr,
                sync_tree_ptr,
                2,
                replay_tag,
                cta,
                tid,
                grid_ctas,
                slot_stride_bytes=_M5_BARRIER_STRIDE,
            )
        else:
            # =================================================================
            # PHASE 1:
            #   - absorb_mixer_ar=True (Schedule B2, 24 GDP+MoE blocks):
            #       gate + down_proj (immediate, NO PDL wait!) || mwr CTAs
            #       (griddepcontrol_wait -> GDP Tile-AR_5632 recv + mixer_write_ffn_read
            #       -> ffn_in_buf) || in-warp Top-10 routing + Dedup/LPT!
            #   - absorb_mixer_ar=False (default standalone / MTP):
            #       gate + sh1 + down_proj || in-warp Top-10 routing + Dedup/LPT!
            # =================================================================
            total_p1_gemm = (
                (n_gate_tasks + n_down_tasks)
                if const_expr(self.absorb_mixer_ar)
                else (n_gate_tasks + n_sh1_tasks + n_down_tasks)
            )
            router_logits_ptr = _sptr(work_scratch, Float32, layout.router_logits_off)
            topk_ids_ptr = _sptr(work_scratch, Int32, layout.topk_ids_off)
            topk_weights_ptr = _sptr(work_scratch, Float32, layout.topk_weights_off)
            latent_bf16_ptr = _sptr(work_scratch, BFloat16, layout.latent_bf16_off)
            latent_fp8_ptr = _sptr(work_scratch, Uint8, layout.latent_fp8_off)

            if const_expr(self.absorb_mixer_ar):
                total_mwr = rows * Int32(self.ep_parts)
                if const_expr(self.is_small_m) and rows == Int32(1):
                    # Single-wave M==1 Schedule B2: 128 gate + 384 down (4 rows/CTA, 1 warp/row,
                    # 11 exact v8 loads!) = 512 CTAs + 4 dedicated mwr CTAs (512..515) + CTA 563 route!
                    n_g4 = self.experts // 4  # 128
                    n_d4 = self.latent_dim // 4  # 384
                    total_p1_gd = n_g4 + n_d4  # 512
                    w_row_b = Int64(self.hidden_size * 2)
                    sc_in_b = Int64(shortcut_in.toint())
                    gate_w_b = Int64(gate_w.toint())
                    down_w_b = Int64(down_w.toint())
                    logits_b = Int64(router_logits_ptr.toint())
                    lat_bf16_b = Int64(latent_bf16_ptr.toint())
                    lat_fp8_b = Int64(latent_fp8_ptr.toint())
                    lat_sf_b = Int64(latent_sf_ptr.toint())
                    gate_fin_addr = p1_flags_base + Int64(gate_done_cnt_slot * 128)
                    gate_sense_w = p1_flags_base + Int64(gate_ready_sense_slot * 128)
                    down_flg_base = p1_flags_base + Int64(down_flag_off_slots * 128)
                    s_out4 = cute.make_tensor(
                        cute.make_ptr(
                            Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                        ),
                        cute.make_layout((4,)),
                    )

                    tq = cta
                    while tq < Int32(total_p1_gd):
                        if tq < Int32(n_g4):
                            e0 = tq * Int32(4)
                            a0 = _bf16_v8_dot_row1(
                                sc_in_b,
                                gate_w_b + Int64(e0 + warp) * w_row_b,
                                lane,
                                in_features=self.hidden_size,
                                group_lanes=32,
                            )
                            if lane == Int32(0):
                                s_out4[warp] = a0
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                st_global_v4_f32(
                                    logits_b + Int64(e0) * Int64(4),
                                    s_out4[0],
                                    s_out4[1],
                                    s_out4[2],
                                    s_out4[3],
                                )
                                prev_g = _atomic_add_acq_rel_gpu_i32(
                                    gate_fin_addr, Int32(1)
                                )
                                if prev_g == Int32(n_g4 - 1):
                                    _st_relaxed_gpu_i32(gate_fin_addr, Int32(0))
                                    st_global_release_i32(gate_sense_w, replay_tag)
                        else:
                            dt = tq - Int32(n_g4)
                            d0 = dt * Int32(4)
                            a0 = _bf16_v8_dot_row1(
                                sc_in_b,
                                down_w_b + Int64(d0 + warp) * w_row_b,
                                lane,
                                in_features=self.hidden_size,
                                group_lanes=32,
                            )
                            if lane == Int32(0):
                                s_out4[warp] = a0
                            cute.arch.sync_threads()
                            grp_d = dt >> Int32(3)
                            if tid == Int32(0):
                                st_global_v2_u32(
                                    lat_bf16_b + Int64(d0) * Int64(2),
                                    pack_f32x2_to_bfloat2(s_out4[0], s_out4[1]),
                                    pack_f32x2_to_bfloat2(s_out4[2], s_out4[3]),
                                )
                                dg_addr = down_flg_base + Int64(grp_d * Int32(128))
                                prev_d = _atomic_add_acq_rel_gpu_i32(dg_addr, Int32(1))
                                if prev_d == Int32(7):
                                    _st_relaxed_gpu_i32(dg_addr, Int32(0))
                                    smem_flag[0] = Int32(1)
                                else:
                                    smem_flag[0] = Int32(0)
                            cute.arch.sync_threads()
                            if smem_flag[0] != Int32(0) and warp == Int32(0):
                                r_q = lane >> Int32(2)
                                q4 = lane & Int32(3)
                                col0 = grp_d * Int32(32)
                                f0, f1, f2, f3 = (
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                )
                                f4, f5, f6, f7 = (
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                )
                                if r_q == Int32(0):
                                    v0, v1, v2, v3 = _ld_global_cg_v4_u32(
                                        lat_bf16_b
                                        + Int64(col0 + q4 * Int32(8)) * Int64(2)
                                    )
                                    f0, f1 = unpack_bf16x2(v0)
                                    f2, f3 = unpack_bf16x2(v1)
                                    f4, f5 = unpack_bf16x2(v2)
                                    f6, f7 = unpack_bf16x2(v3)
                                _store_mxfp8_n32_4lane(
                                    f0,
                                    f1,
                                    f2,
                                    f3,
                                    f4,
                                    f5,
                                    f6,
                                    f7,
                                    lat_fp8_b,
                                    lat_sf_b,
                                    r_q,
                                    Int32(1),
                                    self.latent_dim,
                                    col0,
                                    q4,
                                )
                        cute.arch.sync_threads()
                        tq += grid_ctas

                    can_ded_mwr = grid_ctas >= (Int32(total_p1_gd) + total_mwr)
                    run_mwr = (
                        (
                            cta >= Int32(total_p1_gd)
                            and cta < Int32(total_p1_gd) + total_mwr
                        )
                        if can_ded_mwr
                        else (cta < total_mwr)
                    )
                    tm = (cta - Int32(total_p1_gd)) if can_ded_mwr else cta
                    if run_mwr:
                        if const_expr(self.use_pdl):
                            cute.arch.griddepcontrol_wait()
                        while tm < total_mwr:
                            row_m = tm // Int32(self.ep_parts)
                            part_m = tm - row_m * Int32(self.ep_parts)
                            _m5_mixer_write_ffn_read_task(
                                mixer_local_base,
                                streams_base,
                                mixer_write_logit,
                                mixer_retention_logit,
                                ffn_read_logit,
                                ffn_norm_w,
                                ffn_in_buf_base,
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
                                do_mixer_ar=True,
                                slot_table_m=slot_table_m,
                                region_bytes=region_bytes,
                                shard_packs=shard_packs,
                                bank_off_m=bank_off_m,
                                ag_off_packs=ag_off_packs,
                                rank=rank,
                                world_size=self.world_size,
                                mixer_transport=self.mixer_transport,
                            )
                            tm += grid_ctas
                else:
                    # M>=2 SmallM & MidM Schedule B2: gate + down_proj || dedicated mwr CTAs!
                    t1 = cta
                    while t1 < Int32(total_p1_gemm):
                        if t1 < Int32(n_gate_tasks):
                            g_tile = t1 // Int32(self.sk_gate)
                            g_ks = t1 % Int32(self.sk_gate)
                            _bf16_gemm_n16_cta(
                                shortcut_in,
                                gate_w,
                                router_logits_ptr,
                                _sptr(work_scratch, Float32, layout.gate_partials_off),
                                p1_flags_ptr,
                                smem_base,
                                smem_flag,
                                g_tile,
                                g_ks,
                                tid,
                                rows,
                                in_features=self.hidden_size,
                                out_features=self.experts,
                                split_k=self.sk_gate,
                                is_small_m=self.is_small_m,
                                max_tokens=self.max_tokens,
                                out_is_f32=True,
                                signal_done_counter_slot=gate_done_cnt_slot,
                                signal_done_sense_slot=gate_ready_sense_slot,
                                expected_sense=replay_tag,
                            )
                        else:
                            d_idx = t1 - Int32(n_gate_tasks)
                            d_tile = d_idx // Int32(self.sk_down)
                            d_ks = d_idx % Int32(self.sk_down)
                            _bf16_gemm_n32_cta(
                                shortcut_in,
                                down_w,
                                latent_fp8_ptr,
                                latent_sf_ptr,
                                _sptr(work_scratch, Float32, layout.down_partials_off),
                                _sptr(
                                    scratch,
                                    Int32,
                                    layout.p1_flags_off + down_flag_off_slots * 128,
                                ),
                                smem_base,
                                smem_flag,
                                d_tile,
                                d_ks,
                                tid,
                                rows,
                                clamp_scale,
                                inv_clamp_scale,
                                in_features=self.hidden_size,
                                out_features=self.latent_dim,
                                split_k=self.sk_down,
                                is_small_m=self.is_small_m,
                                max_tokens=self.max_tokens,
                                epilogue_kind=1,
                            )
                        t1 += grid_ctas

                    can_ded_mwr = grid_ctas >= (Int32(total_p1_gemm) + total_mwr)
                    run_mwr = (
                        (
                            cta >= Int32(total_p1_gemm)
                            and cta < Int32(total_p1_gemm) + total_mwr
                        )
                        if can_ded_mwr
                        else (cta < total_mwr)
                    )
                    tm = (cta - Int32(total_p1_gemm)) if can_ded_mwr else cta
                    if run_mwr:
                        if const_expr(self.use_pdl):
                            cute.arch.griddepcontrol_wait()
                        while tm < total_mwr:
                            row_m = tm // Int32(self.ep_parts)
                            part_m = tm - row_m * Int32(self.ep_parts)
                            _m5_mixer_write_ffn_read_task(
                                mixer_local_base,
                                streams_base,
                                mixer_write_logit,
                                mixer_retention_logit,
                                ffn_read_logit,
                                ffn_norm_w,
                                ffn_in_buf_base,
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
                                do_mixer_ar=True,
                                slot_table_m=slot_table_m,
                                region_bytes=region_bytes,
                                shard_packs=shard_packs,
                                bank_off_m=bank_off_m,
                                ag_off_packs=ag_off_packs,
                                rank=rank,
                                world_size=self.world_size,
                                mixer_transport=self.mixer_transport,
                            )
                            tm += grid_ctas
            elif const_expr(self.is_small_m) and rows == Int32(1):
                # Default M==1 single-wave zero-split-K coalesced v8 GEMV (gate + down + sh1).
                n_g8 = self.experts // 8
                n_d8 = self.latent_dim // 8
                n_s8 = self.shared_inter // 8
                total_p1_o8 = n_g8 + n_d8 + n_s8
                hw = tid >> Int32(4)
                l16 = tid & Int32(15)
                w_row_b = Int64(self.hidden_size * 2)
                sc_in_b = Int64(shortcut_in.toint())
                ffn_in_b = Int64(ffn_in.toint())
                gate_w_b = Int64(gate_w.toint())
                down_w_b = Int64(down_w.toint())
                sh1_w_b = Int64(sh_w1.toint())
                logits_b = Int64(router_logits_ptr.toint())
                lat_bf16_b = Int64(latent_bf16_ptr.toint())
                lat_fp8_b = Int64(latent_fp8_ptr.toint())
                lat_sf_b = Int64(latent_sf_ptr.toint())
                sh_int_b = Int64(sh_inter_ptr.toint())
                gate_fin_addr = p1_flags_base + Int64(gate_done_cnt_slot * 128)
                gate_sense_w = p1_flags_base + Int64(gate_ready_sense_slot * 128)
                down_flg_base = p1_flags_base + Int64(down_flag_off_slots * 128)
                s_out8 = cute.make_tensor(
                    cute.make_ptr(
                        Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                    ),
                    cute.make_layout((8,)),
                )

                tq = cta
                while tq < Int32(total_p1_o8):
                    if tq < Int32(n_g8):
                        e0 = tq * Int32(8)
                        a0 = _bf16_v8_dot_row1(
                            sc_in_b,
                            gate_w_b + Int64(e0 + hw) * w_row_b,
                            l16,
                            in_features=self.hidden_size,
                            group_lanes=16,
                        )
                        if l16 == Int32(0):
                            s_out8[hw] = a0
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            st_global_v4_f32(
                                logits_b + Int64(e0) * Int64(4),
                                s_out8[0],
                                s_out8[1],
                                s_out8[2],
                                s_out8[3],
                            )
                            st_global_v4_f32(
                                logits_b + Int64(e0 + Int32(4)) * Int64(4),
                                s_out8[4],
                                s_out8[5],
                                s_out8[6],
                                s_out8[7],
                            )
                            prev_g = _atomic_add_acq_rel_gpu_i32(
                                gate_fin_addr, Int32(1)
                            )
                            if prev_g == Int32(n_g8 - 1):
                                _st_relaxed_gpu_i32(gate_fin_addr, Int32(0))
                                st_global_release_i32(gate_sense_w, replay_tag)
                    elif tq < Int32(n_g8 + n_d8):
                        dt = tq - Int32(n_g8)
                        d0 = dt * Int32(8)
                        a0 = _bf16_v8_dot_row1(
                            sc_in_b,
                            down_w_b + Int64(d0 + hw) * w_row_b,
                            l16,
                            in_features=self.hidden_size,
                            group_lanes=16,
                        )
                        if l16 == Int32(0):
                            s_out8[hw] = a0
                        cute.arch.sync_threads()
                        grp_d = dt >> Int32(2)
                        if tid == Int32(0):
                            st_global_v4_u32(
                                lat_bf16_b + Int64(d0) * Int64(2),
                                pack_f32x2_to_bfloat2(s_out8[0], s_out8[1]),
                                pack_f32x2_to_bfloat2(s_out8[2], s_out8[3]),
                                pack_f32x2_to_bfloat2(s_out8[4], s_out8[5]),
                                pack_f32x2_to_bfloat2(s_out8[6], s_out8[7]),
                            )
                            dg_addr = down_flg_base + Int64(grp_d * Int32(128))
                            prev_d = _atomic_add_acq_rel_gpu_i32(dg_addr, Int32(1))
                            if prev_d == Int32(3):
                                _st_relaxed_gpu_i32(dg_addr, Int32(0))
                                smem_flag[0] = Int32(1)
                            else:
                                smem_flag[0] = Int32(0)
                        cute.arch.sync_threads()
                        if smem_flag[0] != Int32(0) and warp == Int32(0):
                            r_q = lane >> Int32(2)
                            q4 = lane & Int32(3)
                            col0 = grp_d * Int32(32)
                            f0, f1, f2, f3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            f4, f5, f6, f7 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            if r_q == Int32(0):
                                v0, v1, v2, v3 = _ld_global_cg_v4_u32(
                                    lat_bf16_b + Int64(col0 + q4 * Int32(8)) * Int64(2)
                                )
                                f0, f1 = unpack_bf16x2(v0)
                                f2, f3 = unpack_bf16x2(v1)
                                f4, f5 = unpack_bf16x2(v2)
                                f6, f7 = unpack_bf16x2(v3)
                            _store_mxfp8_n32_4lane(
                                f0,
                                f1,
                                f2,
                                f3,
                                f4,
                                f5,
                                f6,
                                f7,
                                lat_fp8_b,
                                lat_sf_b,
                                r_q,
                                Int32(1),
                                self.latent_dim,
                                col0,
                                q4,
                            )
                    else:
                        s0 = (tq - Int32(n_g8 + n_d8)) * Int32(8)
                        a0 = _bf16_v8_dot_row1(
                            ffn_in_b,
                            sh1_w_b + Int64(s0 + hw) * w_row_b,
                            l16,
                            in_features=self.hidden_size,
                            group_lanes=16,
                        )
                        if l16 == Int32(0):
                            s_out8[hw] = _clamped_relu2_accurate(
                                a0,
                                clamp_scale,
                                inv_clamp_scale,
                                round_before_square=False,
                            )
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            st_global_v4_u32(
                                sh_int_b + Int64(s0) * Int64(2),
                                pack_f32x2_to_bfloat2(s_out8[0], s_out8[1]),
                                pack_f32x2_to_bfloat2(s_out8[2], s_out8[3]),
                                pack_f32x2_to_bfloat2(s_out8[4], s_out8[5]),
                                pack_f32x2_to_bfloat2(s_out8[6], s_out8[7]),
                            )
                    cute.arch.sync_threads()
                    tq += grid_ctas
            else:
                t1 = cta
                while t1 < Int32(total_p1_gemm):
                    if t1 < Int32(n_gate_tasks):
                        g_tile = t1 // Int32(self.sk_gate)
                        g_ks = t1 % Int32(self.sk_gate)
                        _bf16_gemm_n16_cta(
                            shortcut_in,
                            gate_w,
                            router_logits_ptr,
                            _sptr(work_scratch, Float32, layout.gate_partials_off),
                            p1_flags_ptr,
                            smem_base,
                            smem_flag,
                            g_tile,
                            g_ks,
                            tid,
                            rows,
                            in_features=self.hidden_size,
                            out_features=self.experts,
                            split_k=self.sk_gate,
                            is_small_m=self.is_small_m,
                            max_tokens=self.max_tokens,
                            out_is_f32=True,
                            signal_done_counter_slot=gate_done_cnt_slot,
                            signal_done_sense_slot=gate_ready_sense_slot,
                            expected_sense=replay_tag,
                        )
                    elif t1 < Int32(n_gate_tasks + n_sh1_tasks):
                        s_idx = t1 - Int32(n_gate_tasks)
                        s_tile = s_idx // Int32(self.sk_sh1)
                        s_ks = s_idx % Int32(self.sk_sh1)
                        _bf16_gemm_n32_cta(
                            ffn_in,
                            sh_w1,
                            sh_inter_ptr,
                            latent_sf_ptr,
                            _sptr(work_scratch, Float32, layout.sh1_partials_off),
                            _sptr(
                                scratch,
                                Int32,
                                layout.p1_flags_off + sh1_flag_off_slots * 128,
                            ),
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
                            is_small_m=self.is_small_m,
                            max_tokens=self.max_tokens,
                            epilogue_kind=2,
                        )
                    else:
                        d_idx = t1 - Int32(n_gate_tasks + n_sh1_tasks)
                        d_tile = d_idx // Int32(self.sk_down)
                        d_ks = d_idx % Int32(self.sk_down)
                        _bf16_gemm_n32_cta(
                            shortcut_in,
                            down_w,
                            latent_fp8_ptr,
                            latent_sf_ptr,
                            _sptr(work_scratch, Float32, layout.down_partials_off),
                            _sptr(
                                scratch,
                                Int32,
                                layout.p1_flags_off + down_flag_off_slots * 128,
                            ),
                            smem_base,
                            smem_flag,
                            d_tile,
                            d_ks,
                            tid,
                            rows,
                            clamp_scale,
                            inv_clamp_scale,
                            in_features=self.hidden_size,
                            out_features=self.latent_dim,
                            split_k=self.sk_down,
                            is_small_m=self.is_small_m,
                            max_tokens=self.max_tokens,
                            epilogue_kind=1,
                        )
                    t1 += grid_ctas

            # Zero-atomic static reverse-CTA in-warp register routing + O(1) Dedup/LPT!
            rd_addr = p1_flags_base + Int64(route_done_slot * 128)
            gate_sense_addr = p1_flags_base + Int64(gate_ready_sense_slot * 128)
            my_route_row = (grid_ctas - Int32(1) - cta) if (grid_ctas >= rows) else cta
            if my_route_row < rows:
                if tid == Int32(0):
                    _spin_wait_eq_i32(gate_sense_addr, replay_tag)
                cute.arch.sync_threads()
                while my_route_row < rows:
                    _m5_router_topk_row_cta(
                        router_logits_ptr,
                        router_biases,
                        topk_ids_ptr,
                        topk_weights_ptr,
                        smem_base,
                        my_route_row,
                        rows,
                        tid,
                        routed_scale,
                        valid_base,
                        experts=self.experts,
                        top_k=self.top_k,
                        num_threads=self.threads,
                        has_bias=self.has_bias,
                        bias_is_bf16=self.bias_is_bf16,
                        bias_in_logit_space=self.bias_in_logit_space,
                        ascending_tie_break=self.ascending_tie_break,
                        active_mode=self.active_mode,
                    )
                    if rows == Int32(1):
                        _m5_dedup_lpt_cta(
                            topk_ids_ptr,
                            _sptr(work_scratch, Int32, layout.group_expert_off),
                            _sptr(work_scratch, Int32, layout.group_offset_off),
                            _sptr(work_scratch, Int32, layout.group_count_off),
                            _sptr(work_scratch, Int32, layout.pair_ids_off),
                            _sptr(work_scratch, Int32, layout.tok_ids_off),
                            _sptr(work_scratch, Int32, layout.route_meta_off),
                            smem_base,
                            rows,
                            tid,
                            experts=self.experts,
                            top_k=self.top_k,
                            max_group_rows=self.max_group_rows,
                            num_threads=self.threads,
                            is_small_m=self.is_small_m,
                            absorb_mixer_ar=self.absorb_mixer_ar,
                        )
                    else:
                        fence_acq_rel_gpu()
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            prev_r = _atomic_add_acq_rel_gpu_i32(rd_addr, Int32(1))
                            if prev_r == rows - Int32(1):
                                _st_relaxed_gpu_i32(rd_addr, Int32(0))
                                smem_flag[2] = Int32(1)
                            else:
                                smem_flag[2] = Int32(0)
                        cute.arch.sync_threads()
                        if smem_flag[2] != Int32(0):
                            _m5_dedup_lpt_cta(
                                topk_ids_ptr,
                                _sptr(work_scratch, Int32, layout.group_expert_off),
                                _sptr(work_scratch, Int32, layout.group_offset_off),
                                _sptr(work_scratch, Int32, layout.group_count_off),
                                _sptr(work_scratch, Int32, layout.pair_ids_off),
                                _sptr(work_scratch, Int32, layout.tok_ids_off),
                                _sptr(work_scratch, Int32, layout.route_meta_off),
                                smem_base,
                                rows,
                                tid,
                                experts=self.experts,
                                top_k=self.top_k,
                                max_group_rows=self.max_group_rows,
                                num_threads=self.threads,
                                is_small_m=self.is_small_m,
                                absorb_mixer_ar=self.absorb_mixer_ar,
                            )
                    my_route_row += grid_ctas

            if cta == Int32(0) and tid == Int32(0):
                _st_relaxed_gpu_i32(sync_base + Int64(layout.p2_claim_off), Int32(0))
                _st_relaxed_gpu_i32(
                    sync_base + Int64(layout.p3_fc2_claim_off), Int32(0)
                )
                _st_relaxed_gpu_i32(
                    sync_base + Int64(layout.p3_sh2_claim_off), Int32(0)
                )
                _st_relaxed_gpu_i32(sync_base + Int64(layout.p3_fc2_done_off), Int32(0))

            # Barrier 1: latent_fp8/sf + routed LPT worklist + (ffn_in_buf OR sh_inter) ALL ready!
            _tree_grid_barrier(
                sync_cnt_ptr,
                sync_sense_ptr,
                sync_tree_ptr,
                0,
                replay_tag,
                cta,
                tid,
                grid_ctas,
                slot_stride_bytes=_M5_BARRIER_STRIDE,
            )

            if tid == Int32(0):
                rm_base = Int64(work_scratch.toint()) + Int64(layout.route_meta_off)
                smem_flag[3] = ld_global_cg_i32(rm_base)
                smem_flag[4] = ld_global_cg_i32(rm_base + Int64(4))
                smem_flag[5] = ld_global_cg_i32(rm_base + Int64(8))
            cute.arch.sync_threads()
            num_groups = smem_flag[3]
            fc1_mode = smem_flag[4]
            use_fc2_n64 = smem_flag[5]

            # =================================================================
            # PHASE 2: Ungated W4A8 MXFP4 FC1 (+ unified sh_w1 when absorb_mixer_ar!)
            # =================================================================
            latent_fp8_u32 = _flat(_sptr(work_scratch, Uint32, layout.latent_fp8_off))
            latent_sf_u8 = _flat(_sptr(work_scratch, Uint8, layout.latent_sf_off))
            moe_inter_fp8_ptr = _sptr(work_scratch, Uint8, layout.moe_inter_fp8_off)
            moe_inter_sf_ptr = _sptr(work_scratch, Uint8, layout.moe_inter_sf_off)
            w1_rp_t = _flat(
                cute.make_ptr(
                    Uint32, w1_rp.toint(), cute.AddressSpace.gmem, assumed_align=16
                )
            )
            w1_sfb_t = _flat(
                cute.make_ptr(
                    Uint32, w1_sfb.toint(), cute.AddressSpace.gmem, assumed_align=4
                )
            )
            alpha1_t = _flat(
                cute.make_ptr(
                    Float32, alpha1.toint(), cute.AddressSpace.gmem, assumed_align=4
                )
            )
            ge_base = Int64(work_scratch.toint()) + Int64(layout.group_expert_off)
            go_base = Int64(work_scratch.toint()) + Int64(layout.group_offset_off)
            gc_base = Int64(work_scratch.toint()) + Int64(layout.group_count_off)
            pi_base = Int64(work_scratch.toint()) + Int64(layout.pair_ids_off)
            ti_base = Int64(work_scratch.toint()) + Int64(layout.tok_ids_off)

            fc1_tasks_per_grp = Int32(self.n_tiles_fc1_n128)
            if const_expr(self.is_small_m):
                if fc1_mode == Int32(2):
                    fc1_tasks_per_grp = Int32(self.n_tiles_fc1_n32)
                elif fc1_mode == Int32(1):
                    fc1_tasks_per_grp = Int32(self.n_tiles_fc1_n64)
            total_fc1_tasks = num_groups * fc1_tasks_per_grp
            p2_sh1_tasks = (
                (
                    Int32(self.shared_inter // 4)
                    if (const_expr(self.is_small_m) and rows == Int32(1))
                    else Int32(n_sh1_tasks)
                )
                if const_expr(self.absorb_mixer_ar)
                else Int32(0)
            )
            total_p2_tasks = total_fc1_tasks + p2_sh1_tasks
            p2_claim_addr = sync_base + Int64(layout.p2_claim_off)
            task2 = cta
            if rows > Int32(1):
                if tid == Int32(0):
                    smem_flag[6] = _atomic_add_relaxed_gpu_i32(p2_claim_addr, Int32(1))
                cute.arch.sync_threads()
                task2 = smem_flag[6]
            while task2 < total_p2_tasks:
                if task2 < total_fc1_tasks:
                    g_idx = task2 // fc1_tasks_per_grp
                    tile_fc1 = task2 - g_idx * fc1_tasks_per_grp
                    exp_id = ld_global_cg_i32(ge_base + Int64(g_idx) * Int64(4))
                    g_off = ld_global_cg_i32(go_base + Int64(g_idx) * Int64(4))
                    g_cnt = ld_global_cg_i32(gc_base + Int64(g_idx) * Int64(4))
                    if tid < g_cnt:
                        st_shared_u32(
                            pair_ids_smem + (tid << Int32(2)),
                            ld_global_cg_i32(
                                pi_base + Int64(g_off + tid) * Int64(4)
                            ).to(Uint32),
                        )
                        st_shared_u32(
                            tok_ids_smem + (tid << Int32(2)),
                            ld_global_cg_i32(
                                ti_base + Int64(g_off + tid) * Int64(4)
                            ).to(Uint32),
                        )
                    cute.arch.sync_threads()
                    if const_expr(self.is_small_m) and fc1_mode == Int32(2):
                        self._run_fc1_task(
                            latent_fp8_u32,
                            latent_sf_u8,
                            w1_rp_t,
                            w1_sfb_t,
                            alpha1_t,
                            moe_inter_fp8_ptr,
                            moe_inter_sf_ptr,
                            smem_base,
                            exp_id,
                            tile_fc1,
                            g_cnt,
                            pair_ids_smem,
                            tok_ids_smem,
                            clamp_scale,
                            inv_clamp_scale,
                            tid,
                            fc1_k_split_warps=4,
                        )
                    elif const_expr(self.is_small_m) and fc1_mode == Int32(1):
                        self._run_fc1_task(
                            latent_fp8_u32,
                            latent_sf_u8,
                            w1_rp_t,
                            w1_sfb_t,
                            alpha1_t,
                            moe_inter_fp8_ptr,
                            moe_inter_sf_ptr,
                            smem_base,
                            exp_id,
                            tile_fc1,
                            g_cnt,
                            pair_ids_smem,
                            tok_ids_smem,
                            clamp_scale,
                            inv_clamp_scale,
                            tid,
                            fc1_k_split_warps=2,
                        )
                    else:
                        self._run_fc1_task(
                            latent_fp8_u32,
                            latent_sf_u8,
                            w1_rp_t,
                            w1_sfb_t,
                            alpha1_t,
                            moe_inter_fp8_ptr,
                            moe_inter_sf_ptr,
                            smem_base,
                            exp_id,
                            tile_fc1,
                            g_cnt,
                            pair_ids_smem,
                            tok_ids_smem,
                            clamp_scale,
                            inv_clamp_scale,
                            tid,
                            fc1_k_split_warps=1,
                        )
                elif const_expr(self.absorb_mixer_ar):
                    s_idx = task2 - total_fc1_tasks
                    if const_expr(self.is_small_m) and rows == Int32(1):
                        s0 = s_idx * Int32(4)
                        w_row_b = Int64(self.hidden_size * 2)
                        sh1_w_b = Int64(sh_w1.toint())
                        sh_int_b = Int64(sh_inter_ptr.toint())
                        s_out4 = cute.make_tensor(
                            cute.make_ptr(
                                Float32,
                                smem_base,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            cute.make_layout((4,)),
                        )
                        a0 = _bf16_v8_dot_row1(
                            ffn_in_buf_base,
                            sh1_w_b + Int64(s0 + warp) * w_row_b,
                            lane,
                            in_features=self.hidden_size,
                            group_lanes=32,
                        )
                        if lane == Int32(0):
                            s_out4[warp] = _clamped_relu2_accurate(
                                a0,
                                clamp_scale,
                                inv_clamp_scale,
                                round_before_square=False,
                            )
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            st_global_v2_u32(
                                sh_int_b + Int64(s0) * Int64(2),
                                pack_f32x2_to_bfloat2(s_out4[0], s_out4[1]),
                                pack_f32x2_to_bfloat2(s_out4[2], s_out4[3]),
                            )
                        cute.arch.sync_threads()
                    else:
                        s_tile = s_idx // Int32(self.sk_sh1)
                        s_ks = s_idx - s_tile * Int32(self.sk_sh1)
                        _bf16_gemm_n32_cta(
                            ffn_in_buf_ptr,
                            sh_w1,
                            sh_inter_ptr,
                            latent_sf_ptr,
                            _sptr(work_scratch, Float32, layout.sh1_partials_off),
                            _sptr(
                                scratch,
                                Int32,
                                layout.p1_flags_off + sh1_flag_off_slots * 128,
                            ),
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
                            is_small_m=self.is_small_m,
                            max_tokens=self.max_tokens,
                            epilogue_kind=2,
                        )
                if rows == Int32(1):
                    task2 += grid_ctas
                else:
                    if tid == Int32(0):
                        smem_flag[6] = _atomic_add_relaxed_gpu_i32(
                            p2_claim_addr, Int32(1)
                        )
                    cute.arch.sync_threads()
                    task2 = smem_flag[6]

            # Barrier 2: Routed FC1 MXFP8 intermediates (+ sh_inter) ready!
            _tree_grid_barrier(
                sync_cnt_ptr,
                sync_sense_ptr,
                sync_tree_ptr,
                1,
                replay_tag,
                cta,
                tid,
                grid_ctas,
                slot_stride_bytes=_M5_BARRIER_STRIDE,
            )

            # =================================================================
            # PHASE 3 + FUSED PHASE 4A (352 N16 sh_w2 on BOTH SmallM & MidM!):
            # =================================================================
            moe_inter_fp8_u32 = _flat(
                _sptr(work_scratch, Uint32, layout.moe_inter_fp8_off)
            )
            moe_inter_sf_u8 = _flat(_sptr(work_scratch, Uint8, layout.moe_inter_sf_off))
            w2_rp_t = _flat(
                cute.make_ptr(
                    Uint32, w2_rp.toint(), cute.AddressSpace.gmem, assumed_align=16
                )
            )
            w2_sfb_t = _flat(
                cute.make_ptr(
                    Uint32, w2_sfb.toint(), cute.AddressSpace.gmem, assumed_align=4
                )
            )
            alpha2_t = _flat(
                cute.make_ptr(
                    Float32, alpha2.toint(), cute.AddressSpace.gmem, assumed_align=4
                )
            )
            fc2_routes_ptr = _sptr(work_scratch, BFloat16, layout.fc2_routes_off)

            fc2_tiles_per_grp = (
                Int32(self.n_tiles_fc2_n128 * 2)
                if (const_expr(self.is_small_m) and use_fc2_n64 != Int32(0))
                else Int32(self.n_tiles_fc2_n128)
            )
            num_fc2_tasks = num_groups * fc2_tiles_per_grp
            sh2_num_tasks = Int32(
                self.n16_sh2
            )  # 352 N16 tasks across ALL M (fills 94% of MidM 376 CTAs!)
            p3_fc2_claim_addr = sync_base + Int64(layout.p3_fc2_claim_off)
            p3_sh2_claim_addr = sync_base + Int64(layout.p3_sh2_claim_off)
            p3_fc2_done_addr = sync_base + Int64(layout.p3_fc2_done_off)
            p3_fc2_sense_addr = p3_fc2_done_addr + Int64(128)
            use_dedicated_ar = (num_fc2_tasks > Int32(0)) and (
                (num_fc2_tasks + rows) < grid_ctas
            )

            if num_fc2_tasks == Int32(0):
                if cta == Int32(0) and tid == Int32(0):
                    st_global_release_i32(p3_fc2_sense_addr, replay_tag)
            elif use_dedicated_ar:
                if cta >= rows:
                    if rows == Int32(1):
                        comp_ctas = grid_ctas - Int32(1)
                        total_p3 = num_fc2_tasks + sh2_num_tasks
                        t3 = cta - Int32(1)
                        while t3 < total_p3:
                            if t3 < num_fc2_tasks:
                                g_idx = t3 // fc2_tiles_per_grp
                                t_tile = t3 - g_idx * fc2_tiles_per_grp
                                exp_id = ld_global_cg_i32(
                                    ge_base + Int64(g_idx) * Int64(4)
                                )
                                g_off = ld_global_cg_i32(
                                    go_base + Int64(g_idx) * Int64(4)
                                )
                                g_cnt = ld_global_cg_i32(
                                    gc_base + Int64(g_idx) * Int64(4)
                                )
                                if tid < g_cnt:
                                    st_shared_u32(
                                        pair_ids_smem + (tid << Int32(2)),
                                        ld_global_cg_i32(
                                            pi_base + Int64(g_off + tid) * Int64(4)
                                        ).to(Uint32),
                                    )
                                cute.arch.sync_threads()
                                if const_expr(self.is_small_m) and use_fc2_n64 != Int32(
                                    0
                                ):
                                    self._run_fc2_n64_k2_smallm_task(
                                        moe_inter_fp8_u32,
                                        moe_inter_sf_u8,
                                        w2_rp_t,
                                        w2_sfb_t,
                                        alpha2_t,
                                        fc2_routes_ptr,
                                        smem_base,
                                        exp_id,
                                        t_tile,
                                        g_cnt,
                                        pair_ids_smem,
                                        tid,
                                    )
                                else:
                                    self._run_fc2_n128_task(
                                        moe_inter_fp8_u32,
                                        moe_inter_sf_u8,
                                        w2_rp_t,
                                        w2_sfb_t,
                                        alpha2_t,
                                        fc2_routes_ptr,
                                        exp_id,
                                        t_tile,
                                        g_cnt,
                                        pair_ids_smem,
                                        tid,
                                    )
                                fence_acq_rel_gpu()
                                cute.arch.sync_threads()
                                if tid == Int32(0):
                                    prev_f = _atomic_add_acq_rel_gpu_i32(
                                        p3_fc2_done_addr, Int32(1)
                                    )
                                    if prev_f == num_fc2_tasks - Int32(1):
                                        st_global_release_i32(
                                            p3_fc2_sense_addr, replay_tag
                                        )
                            else:
                                sh2_tile = t3 - num_fc2_tasks
                                if const_expr(self.is_small_m):
                                    _bf16_fast_gemv_n16_row1_cta(
                                        sh_inter_ptr,
                                        sh_w2,
                                        shared_local_ptr,
                                        smem_base,
                                        sh2_tile,
                                        tid,
                                        in_features=self.shared_inter,
                                        out_features=self.hidden_size,
                                    )
                                else:
                                    _bf16_gemm_n16_cta(
                                        sh_inter_ptr,
                                        sh_w2,
                                        shared_local_ptr,
                                        _sptr(
                                            work_scratch,
                                            Float32,
                                            layout.gate_partials_off,
                                        ),
                                        p1_flags_ptr,
                                        smem_base,
                                        smem_flag,
                                        sh2_tile,
                                        Int32(0),
                                        tid,
                                        rows,
                                        in_features=self.shared_inter,
                                        out_features=self.hidden_size,
                                        split_k=1,
                                        is_small_m=False,
                                        max_tokens=self.max_tokens,
                                        out_is_f32=False,
                                    )
                            t3 += comp_ctas
                    else:
                        if tid == Int32(0):
                            smem_flag[6] = _atomic_add_relaxed_gpu_i32(
                                p3_fc2_claim_addr, Int32(1)
                            )
                        cute.arch.sync_threads()
                        task_f = smem_flag[6]
                        while task_f < num_fc2_tasks:
                            g_idx = task_f // fc2_tiles_per_grp
                            t_tile = task_f - g_idx * fc2_tiles_per_grp
                            exp_id = ld_global_cg_i32(ge_base + Int64(g_idx) * Int64(4))
                            g_off = ld_global_cg_i32(go_base + Int64(g_idx) * Int64(4))
                            g_cnt = ld_global_cg_i32(gc_base + Int64(g_idx) * Int64(4))
                            if tid < g_cnt:
                                st_shared_u32(
                                    pair_ids_smem + (tid << Int32(2)),
                                    ld_global_cg_i32(
                                        pi_base + Int64(g_off + tid) * Int64(4)
                                    ).to(Uint32),
                                )
                            cute.arch.sync_threads()
                            if const_expr(self.is_small_m) and use_fc2_n64 != Int32(0):
                                self._run_fc2_n64_k2_smallm_task(
                                    moe_inter_fp8_u32,
                                    moe_inter_sf_u8,
                                    w2_rp_t,
                                    w2_sfb_t,
                                    alpha2_t,
                                    fc2_routes_ptr,
                                    smem_base,
                                    exp_id,
                                    t_tile,
                                    g_cnt,
                                    pair_ids_smem,
                                    tid,
                                )
                            else:
                                self._run_fc2_n128_task(
                                    moe_inter_fp8_u32,
                                    moe_inter_sf_u8,
                                    w2_rp_t,
                                    w2_sfb_t,
                                    alpha2_t,
                                    fc2_routes_ptr,
                                    exp_id,
                                    t_tile,
                                    g_cnt,
                                    pair_ids_smem,
                                    tid,
                                )
                            fence_acq_rel_gpu()
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                prev_f = _atomic_add_acq_rel_gpu_i32(
                                    p3_fc2_done_addr, Int32(1)
                                )
                                if prev_f == num_fc2_tasks - Int32(1):
                                    st_global_release_i32(p3_fc2_sense_addr, replay_tag)
                                smem_flag[6] = _atomic_add_relaxed_gpu_i32(
                                    p3_fc2_claim_addr, Int32(1)
                                )
                            cute.arch.sync_threads()
                            task_f = smem_flag[6]

                        if tid == Int32(0):
                            smem_flag[6] = _atomic_add_relaxed_gpu_i32(
                                p3_sh2_claim_addr, Int32(1)
                            )
                        cute.arch.sync_threads()
                        sh2_tile = smem_flag[6]
                        while sh2_tile < sh2_num_tasks:
                            _bf16_gemm_n16_cta(
                                sh_inter_ptr,
                                sh_w2,
                                shared_local_ptr,
                                _sptr(work_scratch, Float32, layout.gate_partials_off),
                                p1_flags_ptr,
                                smem_base,
                                smem_flag,
                                sh2_tile,
                                Int32(0),
                                tid,
                                rows,
                                in_features=self.shared_inter,
                                out_features=self.hidden_size,
                                split_k=1,
                                is_small_m=self.is_small_m,
                                max_tokens=self.max_tokens,
                                out_is_f32=False,
                            )
                            if tid == Int32(0):
                                smem_flag[6] = _atomic_add_relaxed_gpu_i32(
                                    p3_sh2_claim_addr, Int32(1)
                                )
                            cute.arch.sync_threads()
                            sh2_tile = smem_flag[6]
            else:
                if tid == Int32(0):
                    smem_flag[6] = _atomic_add_relaxed_gpu_i32(
                        p3_fc2_claim_addr, Int32(1)
                    )
                cute.arch.sync_threads()
                task_f = smem_flag[6]
                while task_f < num_fc2_tasks:
                    g_idx = task_f // fc2_tiles_per_grp
                    t_tile = task_f - g_idx * fc2_tiles_per_grp
                    exp_id = ld_global_cg_i32(ge_base + Int64(g_idx) * Int64(4))
                    g_off = ld_global_cg_i32(go_base + Int64(g_idx) * Int64(4))
                    g_cnt = ld_global_cg_i32(gc_base + Int64(g_idx) * Int64(4))
                    if tid < g_cnt:
                        st_shared_u32(
                            pair_ids_smem + (tid << Int32(2)),
                            ld_global_cg_i32(
                                pi_base + Int64(g_off + tid) * Int64(4)
                            ).to(Uint32),
                        )
                    cute.arch.sync_threads()
                    if const_expr(self.is_small_m) and use_fc2_n64 != Int32(0):
                        self._run_fc2_n64_k2_smallm_task(
                            moe_inter_fp8_u32,
                            moe_inter_sf_u8,
                            w2_rp_t,
                            w2_sfb_t,
                            alpha2_t,
                            fc2_routes_ptr,
                            smem_base,
                            exp_id,
                            t_tile,
                            g_cnt,
                            pair_ids_smem,
                            tid,
                        )
                    else:
                        self._run_fc2_n128_task(
                            moe_inter_fp8_u32,
                            moe_inter_sf_u8,
                            w2_rp_t,
                            w2_sfb_t,
                            alpha2_t,
                            fc2_routes_ptr,
                            exp_id,
                            t_tile,
                            g_cnt,
                            pair_ids_smem,
                            tid,
                        )
                    fence_acq_rel_gpu()
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        prev_f = _atomic_add_acq_rel_gpu_i32(p3_fc2_done_addr, Int32(1))
                        if prev_f == num_fc2_tasks - Int32(1):
                            st_global_release_i32(p3_fc2_sense_addr, replay_tag)
                        smem_flag[6] = _atomic_add_relaxed_gpu_i32(
                            p3_fc2_claim_addr, Int32(1)
                        )
                    cute.arch.sync_threads()
                    task_f = smem_flag[6]

            fc2_routes_base = Int64(fc2_routes_ptr.toint())
            topk_ids_base = Int64(topk_ids_ptr.toint())
            topk_wts_base = Int64(topk_weights_ptr.toint())

            if cta < rows:
                if tid == Int32(0):
                    _spin_wait_eq_i32(p3_fc2_sense_addr, replay_tag)
                cute.arch.sync_threads()
                row_a = cta
                while row_a < rows:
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
                            z_col += Int32(self.threads * 8)
                        cute.arch.sync_threads()
                    else:
                        s_lat_self = smem_base
                        s_lat_red = smem_base + Int32(4096)
                        s_wsq = cute.make_tensor(
                            cute.make_ptr(
                                Float32,
                                smem_base + Int32(7168),
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            cute.make_layout((self.num_warps,)),
                        )
                        t_l = unit_in_cta
                        while t_l < Int32(self.num_latent_tiles128):
                            col8 = t_l * Int32(TILE_COLS_128) + lane_16 * Int32(8)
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
                            for k in cutlass.range_constexpr(self.top_k):
                                eid = ld_global_cg_i32(
                                    topk_ids_base
                                    + Int64(row_a * Int32(self.top_k) + Int32(k))
                                    * Int64(4)
                                )
                                if eid >= Int32(0):
                                    wt = ld_global_cg_f32(
                                        topk_wts_base
                                        + Int64(row_a * Int32(self.top_k) + Int32(k))
                                        * Int64(4)
                                    )
                                    pair_idx = row_a * Int32(self.top_k) + Int32(k)
                                    r0, r1, r2, r3 = ld_global_v4_u32(
                                        fc2_routes_base
                                        + (
                                            Int64(pair_idx) * Int64(self.latent_dim)
                                            + Int64(col8)
                                        )
                                        * Int64(2)
                                    )
                                    v0, v1 = unpack_bf16x2(r0)
                                    v2, v3 = unpack_bf16x2(r1)
                                    v4, v5 = unpack_bf16x2(r2)
                                    v6, v7 = unpack_bf16x2(r3)
                                    s0, s1 = s0 + wt * v0, s1 + wt * v1
                                    s2, s3 = s2 + wt * v2, s3 + wt * v3
                                    s4, s5 = s4 + wt * v4, s5 + wt * v5
                                    s6, s7 = s6 + wt * v6, s7 + wt * v7
                            p0 = pack_f32x2_to_bfloat2(s0, s1)
                            p1 = pack_f32x2_to_bfloat2(s2, s3)
                            p2 = pack_f32x2_to_bfloat2(s4, s5)
                            p3 = pack_f32x2_to_bfloat2(s6, s7)
                            st_shared_v4_u32(
                                s_lat_self + (col8 << Int32(1)), p0, p1, p2, p3
                            )
                            if const_expr(self.world_size > 1):
                                pidx_l = Int64(row_a) * Int64(
                                    self.latent_dim // 8
                                ) + Int64(col8 >> Int32(3))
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
                                        t_l,
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                        rank,
                                        self.world_size,
                                    )
                            t_l += Int32(units_per_cta)
                        cute.arch.sync_threads()

                        my_sq = Float32(0.0)
                        t_l = unit_in_cta
                        while t_l < Int32(self.num_latent_tiles128):
                            col8 = t_l * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                            sw0, sw1, sw2, sw3 = ld_shared_v4_u32(
                                s_lat_self + (col8 << Int32(1))
                            )
                            r0, r1, r2, r3 = tile_ar_recv_tile128_halfwarp(
                                slot_table_0,
                                region_bytes,
                                shard_packs,
                                bank_off_0,
                                ag_off_packs,
                                row_a,
                                t_l,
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
                            st_shared_v4_u32(
                                s_lat_red + (col8 << Int32(1)), r0, r1, r2, r3
                            )
                            f0, f1 = unpack_bf16x2(r0)
                            f2, f3 = unpack_bf16x2(r1)
                            f4, f5 = unpack_bf16x2(r2)
                            f6, f7 = unpack_bf16x2(r3)
                            my_sq = my_sq + (
                                f0 * f0
                                + f1 * f1
                                + f2 * f2
                                + f3 * f3
                                + f4 * f4
                                + f5 * f5
                                + f6 * f6
                                + f7 * f7
                            )
                            t_l += Int32(units_per_cta)

                        w_sq = _warp_reduce_sum_f32(my_sq)
                        if lane == Int32(0):
                            s_wsq[warp] = w_sq
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            tot_sq = Float32(0.0)
                            for w in cutlass.range_constexpr(self.num_warps):
                                tot_sq = tot_sq + s_wsq[w]
                            var = _div_rn_f32(tot_sq, Float32(self.latent_dim))
                            s_wsq[0] = _rsqrt_exact_f32(var + norm_eps)
                        cute.arch.sync_threads()
                        inv_rms = s_wsq[0]

                        v_idx = tid
                        n_vec8 = self.up_k_local // 8
                        while v_idx < Int32(n_vec8):
                            local_c8 = v_idx * Int32(8)
                            glob_c8 = col_start_up + local_c8
                            x0, x1, x2, x3 = ld_shared_v4_u32(
                                s_lat_red + (glob_c8 << Int32(1))
                            )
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
                            o0 = pack_f32x2_to_bfloat2(
                                xf0 * inv_rms * wf0, xf1 * inv_rms * wf1
                            )
                            o1 = pack_f32x2_to_bfloat2(
                                xf2 * inv_rms * wf2, xf3 * inv_rms * wf3
                            )
                            o2 = pack_f32x2_to_bfloat2(
                                xf4 * inv_rms * wf4, xf5 * inv_rms * wf5
                            )
                            o3 = pack_f32x2_to_bfloat2(
                                xf6 * inv_rms * wf6, xf7 * inv_rms * wf7
                            )
                            st_global_v4_u32(
                                normed_slice_base
                                + (
                                    Int64(row_a) * Int64(self.up_k_local)
                                    + Int64(local_c8)
                                )
                                * Int64(2),
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            v_idx += Int32(self.threads)
                        cute.arch.sync_threads()
                    row_a += grid_ctas

            if not use_dedicated_ar:
                if tid == Int32(0):
                    smem_flag[6] = _atomic_add_relaxed_gpu_i32(
                        p3_sh2_claim_addr, Int32(1)
                    )
                cute.arch.sync_threads()
                sh2_tile = smem_flag[6]
                while sh2_tile < sh2_num_tasks:
                    if const_expr(self.is_small_m) and rows == Int32(1):
                        _bf16_fast_gemv_n16_row1_cta(
                            sh_inter_ptr,
                            sh_w2,
                            shared_local_ptr,
                            smem_base,
                            sh2_tile,
                            tid,
                            in_features=self.shared_inter,
                            out_features=self.hidden_size,
                        )
                    else:
                        _bf16_gemm_n16_cta(
                            sh_inter_ptr,
                            sh_w2,
                            shared_local_ptr,
                            _sptr(work_scratch, Float32, layout.gate_partials_off),
                            p1_flags_ptr,
                            smem_base,
                            smem_flag,
                            sh2_tile,
                            Int32(0),
                            tid,
                            rows,
                            in_features=self.shared_inter,
                            out_features=self.hidden_size,
                            split_k=1,
                            is_small_m=self.is_small_m,
                            max_tokens=self.max_tokens,
                            out_is_f32=False,
                        )
                    if tid == Int32(0):
                        smem_flag[6] = _atomic_add_relaxed_gpu_i32(
                            p3_sh2_claim_addr, Int32(1)
                        )
                    cute.arch.sync_threads()
                    sh2_tile = smem_flag[6]

            # Barrier 3: shared_local AND normed_latent_slice BOTH visible!
            _tree_grid_barrier(
                sync_cnt_ptr,
                sync_sense_ptr,
                sync_tree_ptr,
                2,
                replay_tag,
                cta,
                tid,
                grid_ctas,
                slot_stride_bytes=_M5_BARRIER_STRIDE,
            )

        # =====================================================================
        # PHASE 4B + OVERLAPPED PHASE 4C:
        #   - On SmallM (352 + 4*rows <= grid_ctas): CTAs 0..351 run up_proj +
        #     Tile-AR_5632 push and release per-tile128 senses; CTAs 352..352+4*M-1
        #     drain Tile-AR_5632 + epilogue simultaneously (ZERO Barrier 5!!).
        #   - Fallback (MidM or small grid): grid-stride up_proj -> Barrier 5 ->
        #     grid-stride Phase 4C (100% deadlock-free for any grid_ctas >= 1!).
        # =====================================================================
        combined_local_ptr = _sptr(work_scratch, BFloat16, layout.combined_local_off)
        combined_local_base = Int64(combined_local_ptr.toint())
        out1_base = Int64(out1.toint())
        out2_base = Int64(out2.toint())
        norm_w1_base = Int64(norm_w1.toint())
        norm_w2_base = Int64(norm_w2.toint())
        ep_sq_base = Int64(work_scratch.toint()) + Int64(layout.ep_sq_off)
        p4b_sync_base = sync_base + Int64(layout.p4b_tile_sync_off)
        p4_sync_base = sync_base + Int64(layout.p4_sync_off)

        total_4c_ctas = rows * Int32(self.ep_parts)
        can_overlap_4bc = grid_ctas >= (Int32(self.n16_up) + total_4c_ctas)

        if can_overlap_4bc:
            if cta < Int32(self.n16_up):
                if const_expr(self.is_small_m) and rows == Int32(1):
                    _bf16_fast_gemv_n16_row1_cta(
                        normed_slice_ptr,
                        up_w,
                        combined_local_ptr,
                        smem_base,
                        cta,
                        tid,
                        in_features=self.up_k_local,
                        out_features=self.hidden_size,
                        add_bias_ptr=shared_local_ptr,
                        has_add_residual=True,
                        push_tile_ar=True,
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
                    _bf16_gemm_n16_cta(
                        normed_slice_ptr,
                        up_w,
                        combined_local_ptr,
                        _sptr(work_scratch, Float32, layout.gate_partials_off),
                        p1_flags_ptr,
                        smem_base,
                        smem_flag,
                        cta,
                        Int32(0),
                        tid,
                        rows,
                        in_features=self.up_k_local,
                        out_features=self.hidden_size,
                        split_k=1,
                        is_small_m=self.is_small_m,
                        max_tokens=self.max_tokens,
                        out_is_f32=False,
                        add_bias_ptr=shared_local_ptr,
                        has_add_residual=True,
                        push_tile_ar=True,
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
                fence_acq_rel_gpu()
                cute.arch.sync_threads()
                if tid == Int32(0):
                    t_h = cta >> Int32(3)
                    tc_addr = p4b_sync_base + Int64(t_h * Int32(128))
                    prev_t = _atomic_add_acq_rel_gpu_i32(tc_addr, Int32(1))
                    if prev_t == Int32(7):
                        _st_relaxed_gpu_i32(tc_addr, Int32(0))
                        st_global_release_i32(tc_addr + Int64(4), replay_tag)
        else:
            t_up = cta
            while t_up < Int32(self.n16_up):
                _bf16_gemm_n16_cta(
                    normed_slice_ptr,
                    up_w,
                    combined_local_ptr,
                    _sptr(work_scratch, Float32, layout.gate_partials_off),
                    p1_flags_ptr,
                    smem_base,
                    smem_flag,
                    t_up,
                    Int32(0),
                    tid,
                    rows,
                    in_features=self.up_k_local,
                    out_features=self.hidden_size,
                    split_k=1,
                    is_small_m=self.is_small_m,
                    max_tokens=self.max_tokens,
                    out_is_f32=False,
                    add_bias_ptr=shared_local_ptr,
                    has_add_residual=True,
                    push_tile_ar=True,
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
                t_up += grid_ctas

            _tree_grid_barrier(
                sync_cnt_ptr,
                sync_sense_ptr,
                sync_tree_ptr,
                3,
                replay_tag,
                cta,
                tid,
                grid_ctas,
                slot_stride_bytes=_M5_BARRIER_STRIDE,
            )

        # Phase 4C: Grid-strided epilogue (overlapped on CTAs 352..352+total_4c-1 when can_overlap_4bc!).
        run_4c = (
            (cta >= Int32(self.n16_up) and cta < Int32(self.n16_up) + total_4c_ctas)
            if can_overlap_4bc
            else (cta < total_4c_ctas)
        )
        task_4c = (cta - Int32(self.n16_up)) if can_overlap_4bc else cta
        while run_4c and task_4c < total_4c_ctas:
            row_c = task_4c // Int32(self.ep_parts)
            part_c = task_4c - row_c * Int32(self.ep_parts)
            tile_start = part_c * Int32(self.ep_tiles_per_part)
            col_part_base = tile_start * Int32(TILE_COLS_128)
            row_act = _is_row_active(
                row_c, rows, valid_base, active_mode=self.active_mode
            )

            if const_expr(self.epilogue_mode == M5_EPILOGUE_COMBINED_ONLY):
                # Direct Tile-AR_5632 receive -> out1 [M, H] BF16.
                lt = unit_in_cta
                while lt < Int32(self.ep_tiles_per_part):
                    tile_h = tile_start + lt
                    if can_overlap_4bc:
                        _spin_wait_eq_i32(
                            p4b_sync_base + Int64(tile_h * Int32(128) + Int32(4)),
                            replay_tag,
                        )
                    col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                    pidx_h = Int64(row_c) * Int64(self.hidden_size // 8) + Int64(
                        col8 >> Int32(3)
                    )
                    if row_act:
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
                            num_tiles=self.num_hidden_tiles128,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.mlp_transport,
                        )
                        st_global_v4_u32(out1_base + pidx_h * Int64(16), r0, r1, r2, r3)
                    else:
                        st_global_v4_u32(
                            out1_base + pidx_h * Int64(16),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                    lt += Int32(units_per_cta)
                cute.arch.sync_threads()

            elif const_expr(self.epilogue_mode == M5_EPILOGUE_MTP_1STREAM):
                # In-place residual update + exact FP32 mtp_norm -> out1 [M, H] BF16!
                s_upd_base = smem_base
                s_wsq = cute.make_tensor(
                    cute.make_ptr(
                        Float32,
                        smem_base + Int32(self.ep_cols_per_part * 2 + 256),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    cute.make_layout((self.num_warps,)),
                )
                my_sq = Float32(0.0)
                lt = unit_in_cta
                while lt < Int32(self.ep_tiles_per_part):
                    tile_h = tile_start + lt
                    if can_overlap_4bc:
                        _spin_wait_eq_i32(
                            p4b_sync_base + Int64(tile_h * Int32(128) + Int32(4)),
                            replay_tag,
                        )
                    col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                    local_c8 = col8 - col_part_base
                    pidx_h = Int64(row_c) * Int64(self.hidden_size // 8) + Int64(
                        col8 >> Int32(3)
                    )
                    if row_act:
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
                            num_tiles=self.num_hidden_tiles128,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.mlp_transport,
                        )
                        r0, r1, r2, r3 = ld_global_v4_u32(
                            streams_base + pidx_h * Int64(16)
                        )
                        cf0, cf1 = unpack_bf16x2(c0)
                        cf2, cf3 = unpack_bf16x2(c1)
                        cf4, cf5 = unpack_bf16x2(c2)
                        cf6, cf7 = unpack_bf16x2(c3)
                        rf0, rf1 = unpack_bf16x2(r0)
                        rf2, rf3 = unpack_bf16x2(r1)
                        rf4, rf5 = unpack_bf16x2(r2)
                        rf6, rf7 = unpack_bf16x2(r3)
                        u0 = pack_f32x2_to_bfloat2(rf0 + cf0, rf1 + cf1)
                        u1 = pack_f32x2_to_bfloat2(rf2 + cf2, rf3 + cf3)
                        u2 = pack_f32x2_to_bfloat2(rf4 + cf4, rf5 + cf5)
                        u3 = pack_f32x2_to_bfloat2(rf6 + cf6, rf7 + cf7)
                        st_global_v4_u32(
                            streams_base + pidx_h * Int64(16), u0, u1, u2, u3
                        )
                        st_shared_v4_u32(
                            s_upd_base + (local_c8 << Int32(1)), u0, u1, u2, u3
                        )
                        uf0, uf1 = unpack_bf16x2(u0)
                        uf2, uf3 = unpack_bf16x2(u1)
                        uf4, uf5 = unpack_bf16x2(u2)
                        uf6, uf7 = unpack_bf16x2(u3)
                        my_sq = my_sq + (
                            uf0 * uf0
                            + uf1 * uf1
                            + uf2 * uf2
                            + uf3 * uf3
                            + uf4 * uf4
                            + uf5 * uf5
                            + uf6 * uf6
                            + uf7 * uf7
                        )
                    else:
                        st_shared_v4_u32(
                            s_upd_base + (local_c8 << Int32(1)),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                    lt += Int32(units_per_cta)

                w_sq = _warp_reduce_sum_f32(my_sq)
                if lane == Int32(0):
                    s_wsq[warp] = w_sq
                cute.arch.sync_threads()
                if tid == Int32(0):
                    p_sq = Float32(0.0)
                    for w in cutlass.range_constexpr(self.num_warps):
                        p_sq = p_sq + s_wsq[w]
                    st_global_f32(
                        ep_sq_base + Int64(row_c * Int32(8) + part_c) * Int64(4), p_sq
                    )
                    fence_acq_rel_gpu()
                    c_addr = p4_sync_base + Int64(row_c * Int32(128))
                    s_addr = c_addr + Int64(4)
                    prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
                    if prev == Int32(self.ep_parts - 1):
                        _st_relaxed_gpu_i32(c_addr, Int32(0))
                        st_global_release_i32(s_addr, replay_tag)
                    else:
                        _spin_wait_eq_i32(s_addr, replay_tag)
                    tot_sq = Float32(0.0)
                    for pp in cutlass.range_constexpr(self.ep_parts):
                        tot_sq = tot_sq + ld_global_cg_f32(
                            ep_sq_base + Int64(row_c * Int32(8) + Int32(pp)) * Int64(4)
                        )
                    s_wsq[0] = _rsqrt_exact_f32(
                        _div_rn_f32(tot_sq, Float32(self.hidden_size)) + norm_eps
                    )
                cute.arch.sync_threads()
                inv_rms = s_wsq[0]

                n_vec8 = self.ep_cols_per_part // 8
                vi = tid
                while vi < Int32(n_vec8):
                    lc8 = vi * Int32(8)
                    gc8 = col_part_base + lc8
                    pidx_h = Int64(row_c) * Int64(self.hidden_size // 8) + Int64(
                        gc8 >> Int32(3)
                    )
                    if row_act:
                        x0, x1, x2, x3 = ld_shared_v4_u32(
                            s_upd_base + (lc8 << Int32(1))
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
                        st_global_v4_u32(
                            out1_base + pidx_h * Int64(16),
                            pack_f32x2_to_bfloat2(
                                xf0 * inv_rms * wf0, xf1 * inv_rms * wf1
                            ),
                            pack_f32x2_to_bfloat2(
                                xf2 * inv_rms * wf2, xf3 * inv_rms * wf3
                            ),
                            pack_f32x2_to_bfloat2(
                                xf4 * inv_rms * wf4, xf5 * inv_rms * wf5
                            ),
                            pack_f32x2_to_bfloat2(
                                xf6 * inv_rms * wf6, xf7 * inv_rms * wf7
                            ),
                        )
                    else:
                        st_global_v4_u32(
                            out1_base + pidx_h * Int64(16),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                    vi += Int32(self.threads)
                cute.arch.sync_threads()

            else:
                # M5_EPILOGUE_WIDE_RES_3STREAM: exact 3-stream write + dual read + RMSNorm (+ optional MXFP8).
                # Stage mix1 [ep_cols_per_part] BF16 + mix2 [ep_cols_per_part] BF16 in SMEM (<= 11.2 KiB!).
                s_mix1_base = smem_base
                s_mix2_base = smem_base + Int32(self.ep_cols_per_part * 2)
                s_meta_off = self.ep_cols_per_part * (4 if self.has_read2 else 2) + 128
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

                # Precompute exact per-stream scalars in SMEM (FP32 static logits, exact exp + div_rn)
                # so 12 floats don't occupy registers across the tile_ar_recv + 3-stream loop!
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
                                        -ld_global_nc_f32(r2_b + off_b), fastmath=False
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
                    # Inactive padded row: still drain p4b tile senses if overlapping, do NOT touch streams,
                    # zero out1/out2/out1_fp8, and pad scale_rows/scale_mma with 127 (UE8M0=1.0)!
                    if can_overlap_4bc:
                        lt = unit_in_cta
                        while lt < Int32(self.ep_tiles_per_part):
                            tile_h = tile_start + lt
                            _spin_wait_eq_i32(
                                p4b_sync_base + Int64(tile_h * Int32(128) + Int32(4)),
                                replay_tag,
                            )
                            lt += Int32(units_per_cta)
                    vi = tid
                    while vi < Int32(n_vec8):
                        lc8 = vi * Int32(8)
                        gc8 = col_part_base + lc8
                        pidx_h = Int64(row_c) * Int64(self.hidden_size // 8) + Int64(
                            gc8 >> Int32(3)
                        )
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

                    lt = unit_in_cta
                    while lt < Int32(self.ep_tiles_per_part):
                        tile_h = tile_start + lt
                        if can_overlap_4bc:
                            _spin_wait_eq_i32(
                                p4b_sync_base + Int64(tile_h * Int32(128) + Int32(4)),
                                replay_tag,
                            )
                        col8 = tile_h * Int32(TILE_COLS_128) + lane_16 * Int32(8)
                        local_c8 = col8 - col_part_base
                        pidx_h = Int64(row_c) * Int64(self.hidden_size // 8) + Int64(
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
                            num_tiles=self.num_hidden_tiles128,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.mlp_transport,
                        )

                        u0, u1 = unpack_bf16x2(c0)
                        u2, u3 = unpack_bf16x2(c1)
                        u4, u5 = unpack_bf16x2(c2)
                        u6, u7 = unpack_bf16x2(c3)
                        m1_0, m1_1, m1_2, m1_3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        m1_4, m1_5, m1_6, m1_7 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        m2_0, m2_1, m2_2, m2_3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        m2_4, m2_5, m2_6, m2_7 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )

                        for s_idx in cutlass.range_constexpr(3):
                            w_s = s_scalars[s_idx]
                            r_s = s_scalars[s_idx + 3]
                            g1_s = s_scalars[s_idx + 6]
                            g2_s = (
                                s_scalars[s_idx + 9]
                                if const_expr(self.has_read2)
                                else Float32(0.0)
                            )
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
                            # Exact wide_residual.py rounding #1: x_new = bf16(u * w_s + x * r_s)
                            xn0 = pack_f32x2_to_bfloat2(
                                u0 * w_s + x0 * r_s, u1 * w_s + x1 * r_s
                            )
                            xn1 = pack_f32x2_to_bfloat2(
                                u2 * w_s + x2 * r_s, u3 * w_s + x3 * r_s
                            )
                            xn2 = pack_f32x2_to_bfloat2(
                                u4 * w_s + x4 * r_s, u5 * w_s + x5 * r_s
                            )
                            xn3 = pack_f32x2_to_bfloat2(
                                u6 * w_s + x6 * r_s, u7 * w_s + x7 * r_s
                            )
                            if const_expr(self.store_streams):
                                st_global_v4_u32(s_addr, xn0, xn1, xn2, xn3)
                            xf0, xf1 = unpack_bf16x2(xn0)
                            xf2, xf3 = unpack_bf16x2(xn1)
                            xf4, xf5 = unpack_bf16x2(xn2)
                            xf6, xf7 = unpack_bf16x2(xn3)
                            m1_0, m1_1 = m1_0 + g1_s * xf0, m1_1 + g1_s * xf1
                            m1_2, m1_3 = m1_2 + g1_s * xf2, m1_3 + g1_s * xf3
                            m1_4, m1_5 = m1_4 + g1_s * xf4, m1_5 + g1_s * xf5
                            m1_6, m1_7 = m1_6 + g1_s * xf6, m1_7 + g1_s * xf7
                            if const_expr(self.has_read2):
                                m2_0, m2_1 = m2_0 + g2_s * xf0, m2_1 + g2_s * xf1
                                m2_2, m2_3 = m2_2 + g2_s * xf2, m2_3 + g2_s * xf3
                                m2_4, m2_5 = m2_4 + g2_s * xf4, m2_5 + g2_s * xf5
                                m2_6, m2_7 = m2_6 + g2_s * xf6, m2_7 + g2_s * xf7

                        # Exact wide_residual.py rounding #2: round mix to BF16 before RMSNorm!
                        p1_0 = pack_f32x2_to_bfloat2(m1_0, m1_1)
                        p1_1 = pack_f32x2_to_bfloat2(m1_2, m1_3)
                        p1_2 = pack_f32x2_to_bfloat2(m1_4, m1_5)
                        p1_3 = pack_f32x2_to_bfloat2(m1_6, m1_7)
                        st_shared_v4_u32(
                            s_mix1_base + (local_c8 << Int32(1)), p1_0, p1_1, p1_2, p1_3
                        )
                        bf0, bf1 = unpack_bf16x2(p1_0)
                        bf2, bf3 = unpack_bf16x2(p1_1)
                        bf4, bf5 = unpack_bf16x2(p1_2)
                        bf6, bf7 = unpack_bf16x2(p1_3)
                        my_sq1 = my_sq1 + (
                            bf0 * bf0
                            + bf1 * bf1
                            + bf2 * bf2
                            + bf3 * bf3
                            + bf4 * bf4
                            + bf5 * bf5
                            + bf6 * bf6
                            + bf7 * bf7
                        )
                        if const_expr(self.has_read2):
                            p2_0 = pack_f32x2_to_bfloat2(m2_0, m2_1)
                            p2_1 = pack_f32x2_to_bfloat2(m2_2, m2_3)
                            p2_2 = pack_f32x2_to_bfloat2(m2_4, m2_5)
                            p2_3 = pack_f32x2_to_bfloat2(m2_6, m2_7)
                            st_shared_v4_u32(
                                s_mix2_base + (local_c8 << Int32(1)),
                                p2_0,
                                p2_1,
                                p2_2,
                                p2_3,
                            )
                            cf0, cf1 = unpack_bf16x2(p2_0)
                            cf2, cf3 = unpack_bf16x2(p2_1)
                            cf4, cf5 = unpack_bf16x2(p2_2)
                            cf6, cf7 = unpack_bf16x2(p2_3)
                            my_sq2 = my_sq2 + (
                                cf0 * cf0
                                + cf1 * cf1
                                + cf2 * cf2
                                + cf3 * cf3
                                + cf4 * cf4
                                + cf5 * cf5
                                + cf6 * cf6
                                + cf7 * cf7
                            )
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
                        st_global_f32(
                            ep_sq_base + Int64(row_c * Int32(8) + part_c) * Int64(4),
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
                        c_addr = p4_sync_base + Int64(row_c * Int32(128))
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
                                    + Int64(row_c * Int32(8) + Int32(4) + Int32(pp))
                                    * Int64(4)
                                )
                        s_wsq1[0] = _rsqrt_exact_f32(
                            _div_rn_f32(t_sq1, Float32(self.hidden_size)) + norm_eps
                        )
                        if const_expr(self.has_read2):
                            s_wsq2[0] = _rsqrt_exact_f32(
                                _div_rn_f32(t_sq2, Float32(self.hidden_size)) + norm_eps
                            )
                    cute.arch.sync_threads()
                    inv1 = s_wsq1[0]
                    inv2 = s_wsq2[0] if const_expr(self.has_read2) else Float32(0.0)

                    # Pad loop bound to a multiple of 32 so shuffle_sync_bfly (0xffffffff) in
                    # emit_next_mxfp8 is always warp-uniform even when n_vec8 % 32 != 0 (e.g. 176)!
                    n_vec8_wp = ((n_vec8 + 31) // 32) * 32
                    vi = tid
                    while vi < Int32(n_vec8_wp):
                        in_v = vi < Int32(n_vec8)
                        lc8 = vi * Int32(8)
                        gc8 = col_part_base + lc8
                        pidx_h = Int64(row_c) * Int64(self.hidden_size // 8) + Int64(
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
                                Float32(cute.arch.shuffle_sync_bfly(amax, offset=1)),
                            )
                            amax = fmax_f32(
                                amax,
                                Float32(cute.arch.shuffle_sync_bfly(amax, offset=2)),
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
                                        + Int64(row_c) * Int64(self.hidden_size // 32)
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

            # Per-task completion counter (grid-stride safe for ANY grid_ctas >= 1!).
            fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                fin_addr = p4_sync_base + Int64(self.max_tokens * 128)
                prev_fin = _atomic_add_acq_rel_gpu_i32(fin_addr, Int32(1))
                if prev_fin == total_4c_ctas - Int32(1):
                    _st_relaxed_gpu_i32(fin_addr, Int32(0))
                    if const_expr(self.world_size > 1):
                        tile_ar_advance_epoch_direct(
                            signal_ptrs, rank, gen_u32, self.lamport_delta, slot_mode
                        )
                    st_global_release_i32(
                        sync_base + Int64(layout.epoch_word_off), replay_tag
                    )
            task_4c += grid_ctas

        # If emit_next_mxfp8, pad scale_mma rows in [rows, ceil128(rows)) with 127 (UE8M0=1.0).
        if const_expr(
            self.epilogue_mode == M5_EPILOGUE_WIDE_RES_3STREAM and self.emit_next_mxfp8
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
                pr += grid_ctas

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class _CompiledMistral5MoEBundle:
    def __init__(self, compiled, kernel, layout, measured_bpsm, resolved_pack):
        self.compiled = compiled
        self.kernel = kernel
        self.layout = layout
        self.measured_bpsm = measured_bpsm
        self.resolved_pack = resolved_pack


@program_cache(scope="preparation")
def _compile_mistral5_moe_cubin(
    ordinal: int,
    *,
    hidden_size: int = 5632,
    latent_dim: int = 1536,
    inter_local: int = 1792,
    shared_inter: int = 1792,
    experts: int = 512,
    top_k: int = 10,
    world_size: int = 4,
    max_tokens: int = 16,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    csf_inline: bool = True,
    latent_transport: str = "oneshot",
    mlp_transport: str = "oneshot",
    mixer_transport: str = "oneshot",
    absorb_mixer_ar: bool = False,
    skip_routed_local: bool = False,
    epilogue_mode: int = M5_EPILOGUE_WIDE_RES_3STREAM,
    store_streams: bool = True,
    has_read2: bool = True,
    emit_next_mxfp8: bool = False,
    has_bias: bool = True,
    bias_is_bf16: bool = False,
    bias_in_logit_space: bool = True,
    ascending_tie_break: bool = True,
    active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
    num_banks: int = LAMPORT_MAX_BANKS,
    use_pdl: bool = True,
):
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    kernel = Mistral5LatentMoEDecodeKernel(
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        inter_local=inter_local,
        shared_inter=shared_inter,
        experts=experts,
        top_k=top_k,
        world_size=world_size,
        max_tokens=max_tokens,
        weight_pack=resolved_pack,
        csf_inline=csf_inline,
        latent_transport=latent_transport,
        mlp_transport=mlp_transport,
        mixer_transport=mixer_transport,
        absorb_mixer_ar=absorb_mixer_ar,
        skip_routed_local=skip_routed_local,
        epilogue_mode=epilogue_mode,
        store_streams=store_streams,
        has_read2=has_read2,
        emit_next_mxfp8=emit_next_mxfp8,
        has_bias=has_bias,
        bias_is_bf16=bias_is_bf16,
        bias_in_logit_space=bias_in_logit_space,
        ascending_tie_break=ascending_tie_break,
        active_mode=active_mode,
        num_banks=num_banks,
        use_pdl=use_pdl,
    )
    fake_ptr_u8 = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
    fake_ptr_i64 = make_ptr(Int64, 16, cute.AddressSpace.gmem, assumed_align=8)
    fake_args = (
        fake_ptr_i64,  # peer_ptrs
        fake_ptr_i64,  # signal_ptrs
        *(fake_ptr_u8 for _ in range(34)),
        make_ptr(Uint8, 256, cute.AddressSpace.gmem, assumed_align=256),  # scratch
        make_ptr(Uint8, 512, cute.AddressSpace.gmem, assumed_align=256),  # work_scratch
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Float32(3.16),
        Float32(16.0),
        Float32(0.1),
        Float32(1e-5),
        Int32(1),
        Int32(0),
        Int32(1),
        Int32(1),
    )
    key = (
        hidden_size,
        latent_dim,
        inter_local,
        shared_inter,
        experts,
        top_k,
        world_size,
        max_tokens,
        resolved_pack,
        csf_inline,
        kernel.latent_transport,
        kernel.mlp_transport,
        kernel.mixer_transport,
        absorb_mixer_ar,
        skip_routed_local,
        epilogue_mode,
        store_streams,
        has_read2,
        emit_next_mxfp8,
        has_bias,
        bias_is_bf16,
        bias_in_logit_space,
        ascending_tie_break,
        active_mode,
        num_banks,
        use_pdl,
    )
    with torch.cuda.device(ordinal):
        compiled = b12x_compile(
            kernel,
            *fake_args,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("decode.mistral5_moe", 22, key),
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={kernel.max_rregcount}",
        )
    tag_compiled_w4a8_weight_pack(compiled, resolved_pack)
    layout = kernel.scratch_layout()
    measured_bpsm = query_persistent_blocks_per_sm(
        compiled, threads=kernel.threads, dynamic_smem_bytes=0
    )
    bundle = _CompiledMistral5MoEBundle(
        compiled, kernel, layout, measured_bpsm, resolved_pack
    )
    return attach_programs(bundle, compiled)


@program_cache(scope="preparation")
def compile_mistral5_moe_decode(
    ordinal: int,
    *,
    hidden_size: int = 5632,
    latent_dim: int = 1536,
    inter_local: int = 1792,
    shared_inter: int = 1792,
    experts: int = 512,
    top_k: int = 10,
    world_size: int = 4,
    rank: int = 0,
    max_tokens: int = 16,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    csf_inline: bool = True,
    latent_transport: str = "oneshot",
    mlp_transport: str = "oneshot",
    mixer_transport: str = "oneshot",
    absorb_mixer_ar: bool = False,
    skip_routed_local: bool = False,
    epilogue_mode: int = M5_EPILOGUE_WIDE_RES_3STREAM,
    store_streams: bool = True,
    has_read2: bool = True,
    emit_next_mxfp8: bool = False,
    has_bias: bool = True,
    bias_is_bf16: bool = False,
    bias_in_logit_space: bool = True,
    ascending_tie_break: bool = True,
    active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    num_banks: int = LAMPORT_MAX_BANKS,
    use_pdl: bool = True,
):
    """Compile and cache a Mistral 5 Latent MoE persistent decode runner."""
    bundle = _compile_mistral5_moe_cubin(
        ordinal,
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        inter_local=inter_local,
        shared_inter=shared_inter,
        experts=experts,
        top_k=top_k,
        world_size=world_size,
        max_tokens=max_tokens,
        weight_pack=weight_pack,
        csf_inline=csf_inline,
        latent_transport=latent_transport,
        mlp_transport=mlp_transport,
        mixer_transport=mixer_transport,
        absorb_mixer_ar=absorb_mixer_ar,
        skip_routed_local=skip_routed_local,
        epilogue_mode=epilogue_mode,
        store_streams=store_streams,
        has_read2=has_read2,
        emit_next_mxfp8=emit_next_mxfp8,
        has_bias=has_bias,
        bias_is_bf16=bias_is_bf16,
        bias_in_logit_space=bias_in_logit_space,
        ascending_tie_break=ascending_tie_break,
        active_mode=active_mode,
        num_banks=num_banks,
        use_pdl=use_pdl,
    )
    compiled = bundle.compiled
    kernel = bundle.kernel
    layout = bundle.layout
    rank_i32 = int(rank)
    default_slot_mode = encode_slot_mode(device_slot_selection, slot_bias)

    def _p(t: torch.Tensor | None, fallback_addr: int) -> int:
        return int(t.data_ptr()) if t is not None else int(fallback_addr)

    def run(
        *,
        shortcut_in: torch.Tensor | None = None,
        ffn_in: torch.Tensor | None = None,
        gate_w: torch.Tensor | None = None,
        down_w: torch.Tensor | None = None,
        routed_norm_w: torch.Tensor,
        up_w: torch.Tensor,
        w1_rp: torch.Tensor | None = None,
        w1_sfb: torch.Tensor | None = None,
        alpha1: torch.Tensor | None = None,
        w2_rp: torch.Tensor | None = None,
        w2_sfb: torch.Tensor | None = None,
        alpha2: torch.Tensor | None = None,
        sh_w1: torch.Tensor,
        sh_w2: torch.Tensor,
        out1: torch.Tensor,
        scratch: torch.Tensor,
        work_scratch: torch.Tensor | None = None,
        streams_or_resid: torch.Tensor | None = None,
        valid_or_pos: torch.Tensor | None = None,
        router_biases: torch.Tensor | None = None,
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
        mixer_local: torch.Tensor | None = None,
        mixer_write_logit: torch.Tensor | None = None,
        mixer_retention_logit: torch.Tensor | None = None,
        ffn_read_logit: torch.Tensor | None = None,
        ffn_norm_w: torch.Tensor | None = None,
        precomp_local_latent: torch.Tensor | None = None,
        peer_table_address: int = 0,
        signal_table_address: int = 0,
        shard_packs: int = 0,
        region_packs: int = 0,
        bank_stride_packs: int = 0,
        ag_off_packs: int = 0,
        slot_mode: int | None = None,
        routed_scale: float = 3.16,
        clamp_scale: float = 16.0,
        max_forget: float = 0.1,
        norm_eps: float = 1e-5,
        stream=None,
    ) -> None:
        ref_in = shortcut_in if shortcut_in is not None else mixer_local
        if ref_in is None:
            raise ValueError(
                "Mistral5LatentMoEDecodeKernel requires shortcut_in or mixer_local"
            )
        m = int(ref_in.shape[0])
        if m == 0:
            return
        if m > kernel.max_tokens:
            raise ValueError(
                f"batch size {m} exceeds compiled Mistral5 MoE capacity {kernel.max_tokens}"
            )
        if kernel.absorb_mixer_ar or kernel.skip_routed_local:
            if (
                mixer_local is None
                or streams_or_resid is None
                or mixer_write_logit is None
                or mixer_retention_logit is None
                or ffn_read_logit is None
                or ffn_norm_w is None
            ):
                raise ValueError(
                    "absorb_mixer_ar/skip_routed_local requires mixer_local, streams_or_resid, "
                    "mixer_write_logit, mixer_retention_logit, ffn_read_logit, and ffn_norm_w"
                )
        else:
            if ffn_in is None:
                raise ValueError(
                    "ffn_in is required when absorb_mixer_ar=False and skip_routed_local=False"
                )
        if kernel.skip_routed_local:
            if precomp_local_latent is None:
                raise ValueError("skip_routed_local=True requires precomp_local_latent")
        else:
            if (
                shortcut_in is None
                or gate_w is None
                or down_w is None
                or w1_rp is None
                or w1_sfb is None
                or alpha1 is None
                or w2_rp is None
                or w2_sfb is None
                or alpha2 is None
            ):
                raise ValueError("routed expert weights and shortcut_in are required")
        if kernel.world_size > 1:
            if (
                int(peer_table_address) <= 0
                or int(signal_table_address) <= 0
                or int(shard_packs) <= 0
                or int(region_packs) <= 0
            ):
                raise ValueError(
                    "Mistral5LatentMoEDecodeKernel with world_size > 1 requires positive IPC args"
                )
            two_shot_any = (
                kernel.latent_transport == "rsag"
                or kernel.mlp_transport == "rsag"
                or (kernel.absorb_mixer_ar and kernel.mixer_transport == "rsag")
            )
            rs_p = ((m * (kernel.hidden_size // 8) + 31) // 32) * 32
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
                    f"Tile-AR rsag ag_off_packs={ag_off_packs} out of range [{rs_p}, {bank_stride_packs - rs_p}]"
                )
        if kernel.active_mode != M5_ACTIVE_ALL and valid_or_pos is None:
            raise ValueError(
                "valid_or_pos is required when active_mode != M5_ACTIVE_ALL"
            )
        if (not kernel.skip_routed_local) and kernel.has_bias and router_biases is None:
            raise ValueError("router_biases is required when has_bias=True")
        if kernel.epilogue_mode == M5_EPILOGUE_MTP_1STREAM:
            if streams_or_resid is None or norm_w1 is None:
                raise ValueError(
                    "M5_EPILOGUE_MTP_1STREAM requires streams_or_resid and norm_w1"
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
                    "M5_EPILOGUE_WIDE_RES_3STREAM requires streams_or_resid, write/retention/read1 logits, and norm_w1"
                )
            if kernel.has_read2 and (
                read_logit2 is None or norm_w2 is None or out2 is None
            ):
                raise ValueError(
                    "has_read2=True requires read_logit2, norm_w2, and out2"
                )
            if kernel.emit_next_mxfp8 and (
                out1_fp8 is None or out1_sf_rows is None or out1_sf_mma is None
            ):
                raise ValueError(
                    "emit_next_mxfp8=True requires out1_fp8, out1_sf_rows, and out1_sf_mma"
                )
        if work_scratch is None:
            if scratch.numel() * scratch.element_size() < layout.total_bytes:
                raise ValueError(
                    f"scratch ({scratch.numel() * scratch.element_size()} B) < {layout.total_bytes} B"
                )
            work_addr = int(scratch.data_ptr()) + int(layout.sync_bytes)
        else:
            if scratch.numel() * scratch.element_size() < layout.sync_bytes:
                raise ValueError("sync scratch too small")
            if work_scratch.numel() * work_scratch.element_size() < layout.work_bytes:
                raise ValueError("work scratch too small")
            work_addr = int(work_scratch.data_ptr())

        measured_bpsm = bundle.measured_bpsm
        if measured_bpsm is None and torch.cuda.is_initialized():
            measured_bpsm = query_persistent_blocks_per_sm(
                compiled, threads=kernel.threads, dynamic_smem_bytes=0, allow_load=True
            )
            if measured_bpsm is not None:
                bundle.measured_bpsm = measured_bpsm
                run.measured_blocks_per_sm = measured_bpsm
        if measured_bpsm == 0:
            raise RuntimeError(
                "Mistral5LatentMoEDecodeKernel reported 0 active blocks/SM; refusing persistent launch"
            )
        target_dev = (
            out1.device if out1.device.type == "cuda" else torch.device("cuda", ordinal)
        )
        eff_stream = stream
        if eff_stream is None and torch.cuda.is_initialized():
            eff_stream = torch.cuda.current_stream(target_dev)
        active_sms = get_active_sm_count(target_dev, stream=eff_stream)
        bpsm = (
            min(kernel.target_ctas_per_sm, measured_bpsm)
            if (measured_bpsm is not None and measured_bpsm > 0)
            else 1
        )
        grid_ctas = max(1, int(active_sms) * int(bpsm))
        if grid_ctas < kernel.ep_parts:
            raise ValueError(
                f"Mistral5LatentMoEDecodeKernel requires grid_ctas ({grid_ctas}) >= ep_parts ({kernel.ep_parts})"
            )
        min_sms = max(1, (max(grid_ctas, kernel.ep_parts) + bpsm - 1) // bpsm)
        require_min_compute_sms(
            min_sms,
            device=target_dev,
            stream=eff_stream,
            owner="Mistral5LatentMoEDecodeKernel",
        )

        fb = work_addr
        peer_addr = int(peer_table_address) if int(peer_table_address) > 0 else fb
        sig_addr = int(signal_table_address) if int(signal_table_address) > 0 else fb
        u8_addrs = (
            _p(shortcut_in, fb),
            _p(ffn_in, fb),
            _p(streams_or_resid, fb),
            _p(valid_or_pos, fb),
            _p(gate_w, fb),
            _p(router_biases, fb),
            _p(down_w, fb),
            int(routed_norm_w.data_ptr()),
            int(up_w.data_ptr()),
            _p(w1_rp, fb),
            _p(w1_sfb, fb),
            _p(alpha1, fb),
            _p(w2_rp, fb),
            _p(w2_sfb, fb),
            _p(alpha2, fb),
            int(sh_w1.data_ptr()),
            int(sh_w2.data_ptr()),
            _p(write_logit, fb),
            _p(retention_logit, fb),
            _p(read_logit1, fb),
            _p(norm_w1, fb),
            _p(read_logit2, fb),
            _p(norm_w2, fb),
            int(out1.data_ptr()),
            _p(out2, fb),
            _p(out1_fp8, fb),
            _p(out1_sf_rows, fb),
            _p(out1_sf_mma, fb),
            _p(mixer_local, fb),
            _p(mixer_write_logit, fb),
            _p(mixer_retention_logit, fb),
            _p(ffn_read_logit, fb),
            _p(ffn_norm_w, fb),
            _p(precomp_local_latent, fb),
        )
        stream_int = (
            eff_stream.cuda_stream if hasattr(eff_stream, "cuda_stream") else eff_stream
        )
        with cuda_device_context(target_dev):
            run_compiled(
                compiled,
                (
                    make_ptr(Int64, peer_addr, cute.AddressSpace.gmem, assumed_align=8),
                    make_ptr(Int64, sig_addr, cute.AddressSpace.gmem, assumed_align=8),
                    *(
                        make_ptr(Uint8, addr, cute.AddressSpace.gmem, assumed_align=1)
                        for addr in u8_addrs
                    ),
                    make_ptr(
                        Uint8,
                        scratch.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=256,
                    ),
                    make_ptr(
                        Uint8, work_addr, cute.AddressSpace.gmem, assumed_align=256
                    ),
                    Int64(shard_packs),
                    Int64(region_packs),
                    Int64(bank_stride_packs),
                    Int64(ag_off_packs),
                    Float32(routed_scale),
                    Float32(clamp_scale),
                    Float32(max_forget),
                    Float32(norm_eps),
                    Int32(m),
                    Int32(rank_i32),
                    Int32(default_slot_mode if slot_mode is None else int(slot_mode)),
                    Int32(grid_ctas),
                    cuda_stream_from_int_or_current(stream_int, target_dev),
                ),
            )

    run.kernel = kernel
    run.layout = layout
    run.measured_blocks_per_sm = bundle.measured_bpsm
    run.weight_pack = bundle.resolved_pack
    tag_compiled_w4a8_weight_pack(run, bundle.resolved_pack)
    return attach_programs(run, compiled)


__all__ = [
    "M5_ACTIVE_ALL",
    "M5_ACTIVE_POSITIONS_I64",
    "M5_ACTIVE_VALID_TOKENS_I32",
    "M5_ACTIVE_VALID_TOKENS_I64",
    "M5_EPILOGUE_COMBINED_ONLY",
    "M5_EPILOGUE_MTP_1STREAM",
    "M5_EPILOGUE_WIDE_RES_3STREAM",
    "Mistral5LatentMoEDecodeKernel",
    "Mistral5MoEScratchLayout",
    "compile_mistral5_moe_decode",
    "compute_mistral5_moe_scratch_layout",
    "init_mistral5_moe_decode_scratch",
]
