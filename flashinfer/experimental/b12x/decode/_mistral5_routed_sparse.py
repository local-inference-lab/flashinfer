"""Zero-grid-barrier Pure-CuTeDSL Compact-Sparse MoE routed-local decode kernels for Mistral 5.

Unifies static dead-neuron pruning (jagged N128 MXFP4+CSF W1) with dynamic clamped_relu2
activation sparsity (transposed K-major 6-bit E4M1 / 5-bit E3M1 W2_T, zero block scales)
across BOTH Tiny Decode (M=1..8) and High-Concurrency Mid Decode (M=9..128), supporting both
NemoChonk-Flash (latent=1536, inter_local=1792) and NemoChonk-Nano (latent=768, inter_local=4096).

Zero `.cu`/`.so`, zero grid barriers, CUDA-graph-capture-safe, low-priority side-stream safe!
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
    Boolean,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    Uint64,
    const_expr,
)
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import (
    cvt_bf16x2_to_f16x2,
    ld_shared_u32,
    scatter_add_bf16x2,
    st_shared_u32,
)
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3x2_to_f16x2_pair,
    cvt_e8m0_to_f32,
    cvt_f32x4_to_e4m3x4,
    f16x2_to_f32x2,
    pack_f32x2_to_f16x2,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.dot import fp4_dot4_sum_f32acc
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_cg_i32,
    ld_global_cg_u16,
    ld_global_cg_u32,
    ld_global_nc_f32,
    ld_global_nc_u8,
    ld_global_nc_u32,
    ld_global_nc_u64,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_global_u32,
    ld_shared_u16_zx,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_u16,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import (
    e2m1x8_to_qmma_e2m1x8,
    e2m1x8_to_qmma_e2m1x8_presplit,
    e2m1x8_unsplit_nibbles,
    mxfp8_mma_m16n8k32_f32_e2m1_e4m3,
    mxfp8_mma_m16n8k32_f32_e4m3,
)
from b12x._lib.intrinsics.packed import byte_perm, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import program_cache
from b12x._lib.quant.csf_blocks import (
    HEADER_BYTES as CSF_HEADER_BYTES,
    _l2_evict_first_policy,
    _ld_global_nc_l2_evict_first_u16,
    _ld_global_nc_l2_evict_first_u32,
)
from b12x._lib.quant.csf_inline import (
    _bfe_u32_4bit,
    _ctz_u32,
    _selp_patch_word_eq,
)
from b12x._lib.scratch_layout import align_up
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    get_active_sm_count,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    normalize_w4a8_weight_pack,
    tag_compiled_w4a8_weight_pack,
)

from ._mistral5_compact import W2_COMPACT_E3M1, W2_COMPACT_E4M1
from ._mistral5_moe import (
    M5_ACTIVE_ALL,
    M5_ACTIVE_POSITIONS_I64,
    M5_ACTIVE_VALID_TOKENS_I32,
    M5_ACTIVE_VALID_TOKENS_I64,
    _clamped_relu2_accurate,
    _m5_dedup_lpt_cta,
)
from ._mistral5_routed import (
    Mistral5MidGateDownMxKernel,
    Mistral5MidReduceLatentKernel,
    Mistral5TinyGateDownKernel,
    Mistral5TinyTopKKernel,
    _tiny_csf_decode_4rows,
    max_possible_routed_groups,
)
from ._w4a8_layer import (
    GB202_SMALL_M_MAX_TOKENS,
    _csf_direct_finish_pair32,
    _csf_load_cword_pair32,
    _csf_prefetch_exc0,
    _flat,
    _ld_global_nc_l2_evict_v4_u32_ro,
    query_persistent_blocks_per_sm,
)


def _sparse_tiny_max_tokens(latent_dim: int) -> int:
    """Use Tiny BF16-direct up to M=8 for latent_dim<=768 (Nano) and M=4 for latent_dim>768 (Flash)."""
    return 8 if int(latent_dim) <= 768 else 4


# ---------------------------------------------------------------------------
# Small PTX / CuTeDSL Helpers
# ---------------------------------------------------------------------------


@dsl_user_op
def _f16_u32_to_f32(u16_in_u32: Uint32, *, loc=None, ip=None) -> Float32:
    """Convert low 16 bits (IEEE FP16) of a u32 register to FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(u16_in_u32).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 h;
                cvt.u16.u32 h, $1;
                cvt.f32.f16 $0, h;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_l2evict_u32(
    addr: Int64, cache_policy: Uint64, *, loc=None, ip=None
) -> Uint32:
    """Streaming 32-bit read-only load with L2 evict-first hint."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint64(cache_policy).ir_value(loc=loc, ip=ip),
            ],
            "ld.global.nc.L2::cache_hint.u32 $0, [$1], $2;",
            "=r,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _csf_dyn_n128_bounds_nc(
    csf_base: Int64,
    virt_tile: Int32,
    kt: Int32,
    pb_off: Int64,
    off_off: Int64,
    *,
    prefixes: cutlass.Constexpr[int],
    cache_policy: Uint64,
) -> tuple[Uint32, Uint32]:
    """Load [first, end) CSF exception bounds for flat virtual N128 tile (pages == 1, page == 0)."""
    origin = _ld_global_nc_l2_evict_first_u32(
        csf_base + pb_off + Int64(virt_tile) * Int64(4),
        cache_policy,
    )
    prefix_idx = Int64(virt_tile) * Int64(prefixes) + Int64(kt)
    pair_addr = csf_base + off_off + prefix_idx * Int64(2)
    first = Uint32(0)
    end = Uint32(0)
    if (pair_addr & Int64(3)) == Int64(0):
        pair = _ld_global_nc_l2_evict_first_u32(pair_addr, cache_policy)
        first = origin + (pair & Uint32(0xFFFF))
        end = origin + (pair >> Uint32(16))
    else:
        first = origin + _ld_global_nc_l2_evict_first_u16(pair_addr, cache_policy).to(
            Uint32
        )
        end = origin + _ld_global_nc_l2_evict_first_u16(
            pair_addr + Int64(2), cache_policy
        ).to(Uint32)
    return first, end


@cute.jit
def _transpose_4x4_bytes(
    r0: Uint32, r1: Uint32, r2: Uint32, r3: Uint32
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """8-op prmt.b32 4x4 byte transpose: [k=0..3][n=0..3] -> [n=0..3][k=0..3]."""
    t0 = byte_perm(r0, r1, Int32(0x5140))
    t1 = byte_perm(r2, r3, Int32(0x5140))
    t2 = byte_perm(r0, r1, Int32(0x7362))
    t3 = byte_perm(r2, r3, Int32(0x7362))
    c0 = byte_perm(t0, t1, Int32(0x5410))
    c1 = byte_perm(t0, t1, Int32(0x7632))
    c2 = byte_perm(t2, t3, Int32(0x5410))
    c3 = byte_perm(t2, t3, Int32(0x7632))
    return c0, c1, c2, c3


@cute.jit
def _warp_load_w2_n128_raw(
    row_base: Int64,
    lane: Int32,
    l2_pol: Uint64,
    *,
    is_e4m1: cutlass.Constexpr[bool],
) -> Uint32:
    """Issue ONLY the non-blocking coalesced streaming u32 load for 1 active K row of 1 N128 tile.

    Splitting load from shuffle/unpack lets the caller batch 4-8 independent rows in flight
    simultaneously (full GDDR7 MLP) before stalling on any shuffle_sync!
    """
    n_lanes = 24 if const_expr(is_e4m1) else 20
    raw = Uint32(0)
    if lane < Int32(n_lanes):
        raw = _ld_global_nc_l2evict_u32(row_base + Int64(lane * Int32(4)), l2_pol)
    return raw


@cute.jit
def _warp_unpack_w2_n128_raw(
    raw: Uint32,
    lane: Int32,
    *,
    is_e4m1: cutlass.Constexpr[bool],
) -> Uint32:
    """Pure register warp-shuffle + bitwise unpack of 1 N128 row -> 4 contiguous FP8 bytes/lane."""
    if const_expr(is_e4m1):
        p = lane >> Int32(3)  # 0..3
        g = lane & Int32(7)  # 0..7
        w0 = Uint32(cute.arch.shuffle_sync(raw, g))
        w1 = Uint32(cute.arch.shuffle_sync(raw, Int32(8) + g))
        w2 = Uint32(cute.arch.shuffle_sync(raw, Int32(16) + g))
        out = raw & Uint32(0xFCFCFCFC)
        if p == Int32(3):
            out = (
                ((w0 & Uint32(0x03030303)) << Uint32(2))
                | ((w1 & Uint32(0x03030303)) << Uint32(4))
                | ((w2 & Uint32(0x03030303)) << Uint32(6))
            )
        return out
    else:
        mag_w = Uint32(cute.arch.shuffle_sync(raw, lane >> Int32(1)))
        sgn_w = Uint32(cute.arch.shuffle_sync(raw, Int32(16) + (lane >> Int32(3))))
        s4 = (sgn_w >> ((lane & Int32(7)) << Int32(2)).to(Uint32)) & Uint32(0xF)
        sgn_bytes = (s4 * Uint32(0x10204080)) & Uint32(0x80808080)
        mag_fp8 = (
            ((mag_w & Uint32(0x0F0F0F0F)) << Uint32(2))
            if ((lane & Int32(1)) == Int32(0))
            else ((mag_w & Uint32(0xF0F0F0F0)) >> Uint32(2))
        )
        return mag_fp8 | sgn_bytes


@cute.jit
def _cta128_compact_nz_mask(
    mask_row_base: Int64,
    n_mask_words: Int32,
    k_live: Int32,
    smem_k_base: Int32,
    smem_warp_tot_base: Int32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    *,
    inter_local: cutlass.Constexpr[int],
    also_gather_inter_f16: cutlass.Constexpr[bool] = False,
    inter_row_base: Int64 = Int64(0),
    smem_a_base: Int32 = Int32(0),
) -> Int32:
    """128-thread CTA compaction of bitmask ``nz_mask[0..n_mask_words)`` into ``smem_k[0..K_act)``.

    Supports up to ``inter_local <= 4096`` (128 uint32 words = 1 word per thread!).
    Returns exact ``K_act`` (broadcast to all 128 threads via SMEM).
    """
    m = Uint32(0)
    if tid < n_mask_words:
        m = ld_global_cg_u32(mask_row_base + Int64(tid) * Int64(4))
    cnt = cute.arch.popc(m).to(Int32)

    # Warp-level inclusive scan (5 shuffle steps)
    scan = cnt
    v1 = Int32(cute.arch.shuffle_sync_up(scan, offset=1))
    if lane >= Int32(1):
        scan = scan + v1
    v2 = Int32(cute.arch.shuffle_sync_up(scan, offset=2))
    if lane >= Int32(2):
        scan = scan + v2
    v4 = Int32(cute.arch.shuffle_sync_up(scan, offset=4))
    if lane >= Int32(4):
        scan = scan + v4
    v8 = Int32(cute.arch.shuffle_sync_up(scan, offset=8))
    if lane >= Int32(8):
        scan = scan + v8
    v16 = Int32(cute.arch.shuffle_sync_up(scan, offset=16))
    if lane >= Int32(16):
        scan = scan + v16

    if lane == Int32(31):
        st_shared_u32(smem_warp_tot_base + warp * Int32(4), scan.to(Uint32))
    cute.arch.sync_threads()

    w0 = ld_shared_u32(smem_warp_tot_base).to(Int32)
    w1 = ld_shared_u32(smem_warp_tot_base + Int32(4)).to(Int32)
    w2 = ld_shared_u32(smem_warp_tot_base + Int32(8)).to(Int32)
    w3 = ld_shared_u32(smem_warp_tot_base + Int32(12)).to(Int32)
    total_act = w0 + w1 + w2 + w3

    warp_off = Int32(0)
    if warp == Int32(1):
        warp_off = w0
    elif warp == Int32(2):
        warp_off = w0 + w1
    elif warp == Int32(3):
        warp_off = w0 + w1 + w2

    pos = warp_off + scan - cnt
    base_k = tid * Int32(32)
    while m != Uint32(0):
        b = _ctz_u32(m)
        m = m & (m - Uint32(1))
        k_idx = base_k + b
        if k_idx < k_live:
            st_shared_u16(smem_k_base + pos * Int32(2), k_idx.to(Uint32))
            if const_expr(also_gather_inter_f16):
                a_u16 = ld_global_cg_u16(inter_row_base + Int64(k_idx) * Int64(2))
                st_shared_u16(smem_a_base + pos * Int32(2), a_u16)
            pos += Int32(1)
    cute.arch.sync_threads()
    return total_act


# ---------------------------------------------------------------------------
# REGIME A (M = 1..4): Jagged W1 CSF + Dynamic-Sparse K-Major E4M1/E3M1 W2
# ---------------------------------------------------------------------------


class Mistral5TinyFC1JaggedCsfKernel:
    """Zero-barrier N64 x 2 K-split Jagged W1 FC1 with flat N128 inline 1-bit CSF + nz_mask!

    Works identically for Flash (latent=1536 -> kt13=12, 6/warp) and Nano (latent=768 -> kt13=6, 3/warp).
    Emits pre-activated FP16 ``inter_f16[rt, k]`` AND exact ``uint32 nz_mask[rt, k//32]`` (zero atomics!).
    """

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        inter_local: int = 1792,
        experts: int = 512,
        top_k: int = 10,
        max_tokens: int = 2,
        weight_pack: str = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        use_pdl: bool = True,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.inter_local = int(inter_local)
        if (
            self.inter_local <= 0
            or self.inter_local > 4096
            or self.inter_local % 128 != 0
        ):
            raise ValueError(
                f"inter_local={self.inter_local} must be in [128, 4096] and divisible by 128"
            )
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.max_tokens = int(max_tokens)
        self.weight_pack = normalize_w4a8_weight_pack(weight_pack)
        self.canonical_presplit = (
            self.weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        )
        self.use_pdl = bool(use_pdl)

        self.num_warps = 4
        self.threads = 128
        self.kt13 = self.latent_dim // 128
        self.k_splits = 4 if (self.max_tokens <= 2 and self.kt13 % 4 == 0) else 2
        self.n_per_cta = self.num_warps // self.k_splits  # 1 (N32) or 2 (N64)
        self.tile_n = self.n_per_cta * 32  # 32 or 64
        self.n_tiles_sub = self.inter_local // self.tile_n
        if self.kt13 % self.k_splits != 0:
            raise ValueError(
                f"kt13={self.kt13} must be divisible by k_splits={self.k_splits}"
            )
        self.kt_per_warp = self.kt13 // self.k_splits
        self.n_mask_words = self.inter_local // 32
        self.csf_code_bytes = 128 * (self.latent_dim // 32) // 8
        self.csf_prefixes = self.kt13 + 1
        self.smem_floats = self.num_warps * 32  # 512 B!
        self.max_rregcount = 48

    @cute.jit
    def __call__(
        self,
        latent_bf16: cute.Pointer,
        w1_rp: cute.Pointer,
        w1_csf: cute.Pointer,
        alpha1: cute.Pointer,
        expert_n128_off: cute.Pointer,
        expert_k_live: cute.Pointer,
        topk_ids: cute.Pointer,
        inter_f16: cute.Pointer,
        nz_mask: cute.Pointer,
        csf_codes_off: Int64,
        csf_pb_off: Int64,
        csf_off_off: Int64,
        csf_rec_off: Int64,
        rows: Int32,
        clamp_scale: Float32,
        stream: cuda.CUstream,
    ):
        grid_x = rows * Int32(self.top_k * self.n_tiles_sub)
        self.kernel(
            latent_bf16,
            w1_rp,
            w1_csf,
            alpha1,
            expert_n128_off,
            expert_k_live,
            topk_ids,
            inter_f16,
            nz_mask,
            csf_codes_off,
            csf_pb_off,
            csf_off_off,
            csf_rec_off,
            clamp_scale,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        latent_bf16: cute.Pointer,
        w1_rp: cute.Pointer,
        w1_csf: cute.Pointer,
        alpha1: cute.Pointer,
        expert_n128_off: cute.Pointer,
        expert_k_live: cute.Pointer,
        topk_ids: cute.Pointer,
        inter_f16: cute.Pointer,
        nz_mask: cute.Pointer,
        csf_codes_off: Int64,
        csf_pb_off: Int64,
        csf_off_off: Int64,
        csf_rec_off: Int64,
        clamp_scale: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r8 = lane >> Int32(2)
        cgrp = lane & Int32(3)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class TinyJaggedFC1Storage:
            acc: cute.struct.Align[cute.struct.MemRange[Float32, self.smem_floats], 16]

        storage = smem.allocate(TinyJaggedFC1Storage)
        s_acc = cute.make_tensor(
            cute.make_ptr(
                Float32,
                shared_ptr_to_u32(storage.acc.data_ptr()),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((self.smem_floats,)),
        )

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        rt_idx = cta // Int32(self.n_tiles_sub)
        sub_tile = cta - rt_idx * Int32(self.n_tiles_sub)  # 0 .. I//64 - 1
        eid = ld_global_cg_i32(Int64(topk_ids.toint()) + Int64(rt_idx) * Int64(4))

        if eid >= Int32(0) and eid < Int32(self.experts):
            n128_beg = ld_global_cg_i32(
                Int64(expert_n128_off.toint()) + Int64(eid) * Int64(4)
            )
            n128_end = ld_global_cg_i32(
                Int64(expert_n128_off.toint()) + Int64(eid + Int32(1)) * Int64(4)
            )
            n128_local = (
                (sub_tile >> Int32(2))
                if const_expr(self.k_splits == 4)
                else (sub_tile >> Int32(1))
            )
            if n128_local < (n128_end - n128_beg):
                virt_tile = n128_beg + n128_local
                k_live = ld_global_cg_i32(
                    Int64(expert_k_live.toint()) + Int64(eid) * Int64(4)
                )
                tok = rt_idx // Int32(self.top_k)

                if const_expr(self.k_splits == 4):
                    wk = warp
                    n8c = sub_tile & Int32(3)
                else:
                    n_sub = warp >> Int32(1)
                    wk = warp & Int32(1)
                    n8c = (sub_tile & Int32(1)) * Int32(2) + n_sub
                kt_start = wk * Int32(self.kt_per_warp)

                x_base = Int64(latent_bf16.toint()) + Int64(tok) * Int64(
                    self.latent_dim * 2
                )
                # w1_rp: [total_n128, kt13, k32=4, n8c=4, 32, 4] int32 -> 2048 int32 = 8192 B per K128 tile
                tile_e_base = Int64(w1_rp.toint()) + Int64(virt_tile) * Int64(
                    self.kt13 * 2048 * 4
                )
                word_off = Int64(
                    n8c * Int32(128) + r8 * Int32(16) + cgrp * Int32(4)
                ) * Int64(4)

                # Flat N128 inline 1-bit CSF setup (row_group == 0 always!)
                csf_base = Int64(w1_csf.toint())
                vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
                src_rec_base = csf_base + csf_rec_off
                warp_row_lo = n8c * Int32(32)
                base_grp = (
                    csf_base + Int64(CSF_HEADER_BYTES) + Int64(virt_tile) * Int64(128)
                )
                b0 = ld_global_nc_u8(base_grp + Int64(warp_row_lo + r8)).to(Uint32)
                b1 = ld_global_nc_u8(base_grp + Int64(warp_row_lo + Int32(8) + r8)).to(
                    Uint32
                )
                b2 = ld_global_nc_u8(base_grp + Int64(warp_row_lo + Int32(16) + r8)).to(
                    Uint32
                )
                b3 = ld_global_nc_u8(base_grp + Int64(warp_row_lo + Int32(24) + r8)).to(
                    Uint32
                )
                base_p4 = (
                    b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24))
                )
                codes_grp = (
                    csf_base
                    + csf_codes_off
                    + Int64(virt_tile) * Int64(self.csf_code_bytes)
                )
                l2_pol_csf = _l2_evict_first_policy()
                f_lo, e_lo = Uint32(0), Uint32(0)
                if lane < Int32(self.kt_per_warp):
                    f_lo, e_lo = _csf_dyn_n128_bounds_nc(
                        csf_base,
                        virt_tile,
                        kt_start + lane,
                        csf_pb_off,
                        csf_off_off,
                        prefixes=self.csf_prefixes,
                        cache_policy=l2_pol_csf,
                    )

                acc0, acc1, acc2, acc3 = (
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                )
                for kt_i in cutlass.range_constexpr(self.kt_per_warp):
                    kt = kt_start + Int32(kt_i)
                    tile_word = tile_e_base + Int64(kt) * Int64(2048 * 4)
                    sv0, sv1, sv2, sv3 = _tiny_csf_decode_4rows(
                        codes_grp,
                        src_rec_base,
                        vo_base,
                        base_p4,
                        f_lo,
                        e_lo,
                        kt,
                        Int32(kt_i),
                        warp_row_lo,
                        r8,
                        lane,
                    )
                    d0, d1, d2, d3 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    for k32 in cutlass.range_constexpr(4):
                        if const_expr(self.canonical_presplit):
                            ax_lo = x_base + (
                                Int64(kt * Int32(128))
                                + Int64(k32 * 32)
                                + Int64(cgrp * Int32(4))
                            ) * Int64(2)
                            bq0, bq1 = ld_global_nc_v2_u32(ax_lo)
                            bq2, bq3 = ld_global_nc_v2_u32(ax_lo + Int64(32))
                            x0 = cvt_bf16x2_to_f16x2(bq0)
                            x1 = cvt_bf16x2_to_f16x2(bq1)
                            x2 = cvt_bf16x2_to_f16x2(bq2)
                            x3 = cvt_bf16x2_to_f16x2(bq3)
                        else:
                            ax = x_base + (
                                Int64(kt * Int32(128))
                                + Int64(k32 * 32)
                                + Int64(cgrp * Int32(8))
                            ) * Int64(2)
                            bq0, bq1, bq2, bq3 = ld_global_nc_v4_u32(ax)
                            x0 = cvt_bf16x2_to_f16x2(bq0)
                            x1 = cvt_bf16x2_to_f16x2(bq1)
                            x2 = cvt_bf16x2_to_f16x2(bq2)
                            x3 = cvt_bf16x2_to_f16x2(bq3)
                        w0, w1, w2, w3 = ld_global_nc_v4_u32(
                            tile_word + Int64(k32 * 2048) + word_off
                        )
                        if const_expr(self.canonical_presplit):
                            w0 = e2m1x8_unsplit_nibbles(w0)
                            w1 = e2m1x8_unsplit_nibbles(w1)
                            w2 = e2m1x8_unsplit_nibbles(w2)
                            w3 = e2m1x8_unsplit_nibbles(w3)
                        s_sh = Uint32(k32 * 8)
                        sk0 = cvt_e8m0_to_f32(
                            sv0 if const_expr(k32 == 0) else (sv0 >> s_sh)
                        )
                        sk1 = cvt_e8m0_to_f32(
                            sv1 if const_expr(k32 == 0) else (sv1 >> s_sh)
                        )
                        sk2 = cvt_e8m0_to_f32(
                            sv2 if const_expr(k32 == 0) else (sv2 >> s_sh)
                        )
                        sk3 = cvt_e8m0_to_f32(
                            sv3 if const_expr(k32 == 0) else (sv3 >> s_sh)
                        )
                        d0 = d0 + sk0 * fp4_dot4_sum_f32acc(w0, x0, x1, x2, x3)
                        d1 = d1 + sk1 * fp4_dot4_sum_f32acc(w1, x0, x1, x2, x3)
                        d2 = d2 + sk2 * fp4_dot4_sum_f32acc(w2, x0, x1, x2, x3)
                        d3 = d3 + sk3 * fp4_dot4_sum_f32acc(w3, x0, x1, x2, x3)
                    acc0 = acc0 + d0
                    acc1 = acc1 + d1
                    acc2 = acc2 + d2
                    acc3 = acc3 + d3

                acc0 = warp_reduce(acc0, lambda a, b: a + b, width=4)
                acc1 = warp_reduce(acc1, lambda a, b: a + b, width=4)
                acc2 = warp_reduce(acc2, lambda a, b: a + b, width=4)
                acc3 = warp_reduce(acc3, lambda a, b: a + b, width=4)

                if cgrp == Int32(0):
                    wb = warp * Int32(32)
                    s_acc[wb + r8] = acc0
                    s_acc[wb + r8 + Int32(8)] = acc1
                    s_acc[wb + r8 + Int32(16)] = acc2
                    s_acc[wb + r8 + Int32(24)] = acc3
                cute.arch.sync_threads()

                # Epilogue: 1 lane/channel -> exact 32-bit nz_mask via ballot (0 atomics!)
                if warp < Int32(self.n_per_cta):
                    a1_sc = ld_global_nc_f32(
                        Int64(alpha1.toint()) + Int64(eid) * Int64(4)
                    )
                    inv_clamp = Float32(1.0) / clamp_scale
                    if const_expr(self.k_splits == 4):
                        v = (
                            s_acc[lane]
                            + s_acc[lane + Int32(32)]
                            + s_acc[lane + Int32(64)]
                            + s_acc[lane + Int32(96)]
                        )
                    else:
                        b_s = warp * Int32(64) + lane
                        v = s_acc[b_s] + s_acc[b_s + Int32(32)]
                    col_g = sub_tile * Int32(self.tile_n) + warp * Int32(32) + lane
                    f = Float32(0.0)
                    if col_g < k_live:
                        f = _clamped_relu2_accurate(
                            a1_sc * v, clamp_scale, inv_clamp, round_before_square=True
                        )
                    f_odd = Float32(cute.arch.shuffle_sync_bfly(f, offset=1))
                    if (lane & Int32(1)) == Int32(0):
                        ibase = Int64(inter_f16.toint()) + Int64(rt_idx) * Int64(
                            self.inter_local * 2
                        )
                        st_global_u32(
                            ibase + Int64(col_g) * Int64(2),
                            pack_f32x2_to_f16x2(f, f_odd),
                        )
                    m32 = cute.arch.vote_ballot_sync(f > Float32(0.0)).to(Uint32)
                    if lane == Int32(0):
                        mbase = Int64(nz_mask.toint()) + (
                            Int64(rt_idx) * Int64(self.n_mask_words)
                            + Int64(sub_tile * Int32(self.n_per_cta) + warp)
                        ) * Int64(4)
                        st_global_u32(mbase, m32)

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Mistral5TinyFC2SparseExM1Kernel:
    """Zero-barrier dynamic-ReLU2-sparse K-major E4M1/E3M1 TinyDecode FC2 (<=36 regs!).

    Streams ONLY active K rows from ``w2_t[expert_k_off[e] + k_act, :]`` (87.5% of W2 skipped at M=1..4!).
    Uses 128 threads (4 warps x 32 lanes), 1 N128 tile per CTA, optional k_splits for SM saturation at M=1..2.
    """

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        inter_local: int = 1792,
        experts: int = 512,
        top_k: int = 10,
        w2_format: str = W2_COMPACT_E4M1,
        k_splits: int = 2,
        use_pdl: bool = True,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.inter_local = int(inter_local)
        if (
            self.inter_local <= 0
            or self.inter_local > 4096
            or self.inter_local % 128 != 0
        ):
            raise ValueError(
                f"inter_local={self.inter_local} must be in [128, 4096] and divisible by 128"
            )
        self.experts = int(experts)
        self.top_k = int(top_k)
        if w2_format not in (W2_COMPACT_E4M1, W2_COMPACT_E3M1):
            raise ValueError(f"Unsupported w2_format: {w2_format!r}")
        self.w2_format = w2_format
        self.is_e4m1 = w2_format == W2_COMPACT_E4M1
        self.k_splits = int(k_splits)
        self.use_pdl = bool(use_pdl)

        self.threads = 128
        self.num_warps = 4
        self.nt128 = self.latent_dim // 128
        self.fc2_per_rt = self.nt128 * self.k_splits
        self.tile_u32s = 24 if self.is_e4m1 else 20
        self.row_stride_bytes = self.nt128 * self.tile_u32s * 4
        self.n_mask_words = self.inter_local // 32

        # SMEM: k_act[inter_local] u16 + a_act[inter_local] u16 + warp_tot[4] u32 (reused for 2KiB f32 red!)
        self.smem_k_bytes = align_up(self.inter_local * 2, 16)
        self.smem_a_off = self.smem_k_bytes
        self.smem_wtot_off = align_up(self.smem_a_off + self.inter_local * 2, 16)
        self.smem_bytes = max(align_up(self.smem_wtot_off + 32, 256), 2048 + 256)
        self.smem_words = self.smem_bytes // 4
        self.max_rregcount = 40

    @cute.jit
    def __call__(
        self,
        inter_f16: cute.Pointer,
        nz_mask: cute.Pointer,
        w2_t: cute.Pointer,
        w2_s_row: cute.Pointer,
        alpha2: cute.Pointer,
        expert_k_live: cute.Pointer,
        expert_k_off: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        out_latent: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = rows * Int32(self.top_k * self.fc2_per_rt)
        self.kernel(
            inter_f16,
            nz_mask,
            w2_t,
            w2_s_row,
            alpha2,
            expert_k_live,
            expert_k_off,
            topk_ids,
            topk_weights,
            out_latent,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        inter_f16: cute.Pointer,
        nz_mask: cute.Pointer,
        w2_t: cute.Pointer,
        w2_s_row: cute.Pointer,
        alpha2: cute.Pointer,
        expert_k_live: cute.Pointer,
        expert_k_off: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        out_latent: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class TinySparseFC2Storage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(TinySparseFC2Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        rt_idx = cta // Int32(self.fc2_per_rt)
        rem = cta - rt_idx * Int32(self.fc2_per_rt)
        nt = rem // Int32(self.k_splits)
        ks = rem - nt * Int32(self.k_splits)

        eid = ld_global_cg_i32(Int64(topk_ids.toint()) + Int64(rt_idx) * Int64(4))
        if eid >= Int32(0) and eid < Int32(self.experts):
            k_live = ld_global_cg_i32(
                Int64(expert_k_live.toint()) + Int64(eid) * Int64(4)
            )
            if k_live > Int32(0):
                n_mw = (k_live + Int32(31)) >> Int32(5)
                mask_row = Int64(nz_mask.toint()) + Int64(rt_idx) * Int64(
                    self.n_mask_words * 4
                )
                inter_row = Int64(inter_f16.toint()) + Int64(rt_idx) * Int64(
                    self.inter_local * 2
                )
                k_act = _cta128_compact_nz_mask(
                    mask_row,
                    n_mw,
                    k_live,
                    smem_base,
                    smem_base + Int32(self.smem_wtot_off),
                    tid,
                    warp,
                    lane,
                    inter_local=self.inter_local,
                    also_gather_inter_f16=True,
                    inter_row_base=inter_row,
                    smem_a_base=smem_base + Int32(self.smem_a_off),
                )
                if k_act > Int32(0):
                    ks_beg = (k_act * ks) // Int32(self.k_splits)
                    ks_end = (k_act * (ks + Int32(1))) // Int32(self.k_splits)
                    if ks_beg < ks_end:
                        k_off_e = ld_global_cg_i32(
                            Int64(expert_k_off.toint()) + Int64(eid) * Int64(4)
                        )
                        w2_e_tile = (
                            Int64(w2_t.toint())
                            + Int64(k_off_e) * Int64(self.row_stride_bytes)
                            + Int64(nt * Int32(self.tile_u32s * 4))
                        )
                        l2_pol = create_l2_evict_first_policy()

                        acc0, acc1, acc2, acc3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        idx = ks_beg + warp
                        # 4x unrolled batched-load loop: 4 independent DRAM rows in flight per warp (16/CTA)!
                        while idx + Int32(12) < ks_end:
                            k0 = ld_shared_u16_zx(smem_base + idx * Int32(2)).to(Int32)
                            k1 = ld_shared_u16_zx(
                                smem_base + (idx + Int32(4)) * Int32(2)
                            ).to(Int32)
                            k2 = ld_shared_u16_zx(
                                smem_base + (idx + Int32(8)) * Int32(2)
                            ).to(Int32)
                            k3 = ld_shared_u16_zx(
                                smem_base + (idx + Int32(12)) * Int32(2)
                            ).to(Int32)
                            r0 = _warp_load_w2_n128_raw(
                                w2_e_tile + Int64(k0) * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                            r1 = _warp_load_w2_n128_raw(
                                w2_e_tile + Int64(k1) * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                            r2 = _warp_load_w2_n128_raw(
                                w2_e_tile + Int64(k2) * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                            r3 = _warp_load_w2_n128_raw(
                                w2_e_tile + Int64(k3) * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                            a0 = _f16_u32_to_f32(
                                ld_shared_u16_zx(
                                    smem_base + Int32(self.smem_a_off) + idx * Int32(2)
                                )
                            )
                            a1 = _f16_u32_to_f32(
                                ld_shared_u16_zx(
                                    smem_base
                                    + Int32(self.smem_a_off)
                                    + (idx + Int32(4)) * Int32(2)
                                )
                            )
                            a2 = _f16_u32_to_f32(
                                ld_shared_u16_zx(
                                    smem_base
                                    + Int32(self.smem_a_off)
                                    + (idx + Int32(8)) * Int32(2)
                                )
                            )
                            a3 = _f16_u32_to_f32(
                                ld_shared_u16_zx(
                                    smem_base
                                    + Int32(self.smem_a_off)
                                    + (idx + Int32(12)) * Int32(2)
                                )
                            )

                            h01, h23 = cvt_e4m3x2_to_f16x2_pair(
                                _warp_unpack_w2_n128_raw(r0, lane, is_e4m1=self.is_e4m1)
                            )
                            w0, w1 = f16x2_to_f32x2(h01)
                            w2, w3 = f16x2_to_f32x2(h23)
                            acc0 = acc0 + a0 * w0
                            acc1 = acc1 + a0 * w1
                            acc2 = acc2 + a0 * w2
                            acc3 = acc3 + a0 * w3

                            h01, h23 = cvt_e4m3x2_to_f16x2_pair(
                                _warp_unpack_w2_n128_raw(r1, lane, is_e4m1=self.is_e4m1)
                            )
                            w0, w1 = f16x2_to_f32x2(h01)
                            w2, w3 = f16x2_to_f32x2(h23)
                            acc0 = acc0 + a1 * w0
                            acc1 = acc1 + a1 * w1
                            acc2 = acc2 + a1 * w2
                            acc3 = acc3 + a1 * w3

                            h01, h23 = cvt_e4m3x2_to_f16x2_pair(
                                _warp_unpack_w2_n128_raw(r2, lane, is_e4m1=self.is_e4m1)
                            )
                            w0, w1 = f16x2_to_f32x2(h01)
                            w2, w3 = f16x2_to_f32x2(h23)
                            acc0 = acc0 + a2 * w0
                            acc1 = acc1 + a2 * w1
                            acc2 = acc2 + a2 * w2
                            acc3 = acc3 + a2 * w3

                            h01, h23 = cvt_e4m3x2_to_f16x2_pair(
                                _warp_unpack_w2_n128_raw(r3, lane, is_e4m1=self.is_e4m1)
                            )
                            w0, w1 = f16x2_to_f32x2(h01)
                            w2, w3 = f16x2_to_f32x2(h23)
                            acc0 = acc0 + a3 * w0
                            acc1 = acc1 + a3 * w1
                            acc2 = acc2 + a3 * w2
                            acc3 = acc3 + a3 * w3
                            idx += Int32(16)

                        while idx < ks_end:
                            k_id = ld_shared_u16_zx(smem_base + idx * Int32(2)).to(
                                Int32
                            )
                            a_f = _f16_u32_to_f32(
                                ld_shared_u16_zx(
                                    smem_base + Int32(self.smem_a_off) + idx * Int32(2)
                                )
                            )
                            raw = _warp_load_w2_n128_raw(
                                w2_e_tile + Int64(k_id) * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                            fp8_4 = _warp_unpack_w2_n128_raw(
                                raw, lane, is_e4m1=self.is_e4m1
                            )
                            h01, h23 = cvt_e4m3x2_to_f16x2_pair(fp8_4)
                            w0, w1 = f16x2_to_f32x2(h01)
                            w2, w3 = f16x2_to_f32x2(h23)
                            acc0 = acc0 + a_f * w0
                            acc1 = acc1 + a_f * w1
                            acc2 = acc2 + a_f * w2
                            acc3 = acc3 + a_f * w3
                            idx += Int32(4)

                        cute.arch.sync_threads()
                        # Reduce 4 warps in SMEM [4, 128] f32 = 2048 B (reuses smem_base!)
                        red = cute.make_tensor(
                            cute.make_ptr(
                                Float32,
                                smem_base,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            cute.make_layout((4 * 128,)),
                        )
                        wb = warp * Int32(128) + lane * Int32(4)
                        red[wb] = acc0
                        red[wb + Int32(1)] = acc1
                        red[wb + Int32(2)] = acc2
                        red[wb + Int32(3)] = acc3
                        cute.arch.sync_threads()

                        if warp == Int32(0):
                            tok = rt_idx // Int32(self.top_k)
                            rw = ld_global_cg_f32(
                                Int64(topk_weights.toint()) + Int64(rt_idx) * Int64(4)
                            )
                            a2_sc = ld_global_nc_f32(
                                Int64(alpha2.toint()) + Int64(eid) * Int64(4)
                            )
                            scale_e = a2_sc * rw
                            col0 = nt * Int32(128) + lane * Int32(4)
                            sr4 = ld_global_nc_u32(
                                Int64(w2_s_row.toint())
                                + Int64(eid) * Int64(self.latent_dim)
                                + Int64(col0)
                            )
                            sc0 = scale_e * cvt_e8m0_to_f32(sr4)
                            sc1 = scale_e * cvt_e8m0_to_f32(sr4 >> Uint32(8))
                            sc2 = scale_e * cvt_e8m0_to_f32(sr4 >> Uint32(16))
                            sc3 = scale_e * cvt_e8m0_to_f32(sr4 >> Uint32(24))
                            c0 = lane * Int32(4)
                            s0 = (
                                red[c0]
                                + red[c0 + Int32(128)]
                                + red[c0 + Int32(256)]
                                + red[c0 + Int32(384)]
                            ) * sc0
                            s1 = (
                                red[c0 + Int32(1)]
                                + red[c0 + Int32(129)]
                                + red[c0 + Int32(257)]
                                + red[c0 + Int32(385)]
                            ) * sc1
                            s2 = (
                                red[c0 + Int32(2)]
                                + red[c0 + Int32(130)]
                                + red[c0 + Int32(258)]
                                + red[c0 + Int32(386)]
                            ) * sc2
                            s3 = (
                                red[c0 + Int32(3)]
                                + red[c0 + Int32(131)]
                                + red[c0 + Int32(259)]
                                + red[c0 + Int32(387)]
                            ) * sc3
                            ob = Int64(out_latent.toint()) + (
                                Int64(tok) * Int64(self.latent_dim) + Int64(col0)
                            ) * Int64(2)
                            scatter_add_bf16x2(ob, s0, s1)
                            scatter_add_bf16x2(ob + Int64(4), s2, s3)

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# REGIME B (M = 5..128): Packed Flat Worklist Jagged W1 + Sparse MMA E4M1/E3M1 W2
# ---------------------------------------------------------------------------


class Mistral5MidDedupJaggedWorklistKernel:
    """Zero-barrier 1-CTA PDL O(1) Dedup/LPT + flat jagged FC1 worklist builder (0 extra launches!)."""

    def __init__(
        self,
        *,
        experts: int = 512,
        top_k: int = 10,
        max_tokens: int = 64,
        use_pdl: bool = True,
    ) -> None:
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.max_tokens = int(max_tokens)
        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.max_group_rows = 8 if self.is_small_m else 16
        self.threads = 128 if self.is_small_m else 256
        self.use_pdl = bool(use_pdl)
        self.smem_words = 3072

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Pointer,
        expert_n128_off: cute.Pointer,
        group_expert: cute.Pointer,
        group_offset: cute.Pointer,
        group_count: cute.Pointer,
        pair_ids: cute.Pointer,
        tok_ids: cute.Pointer,
        route_meta: cute.Pointer,
        fc1_worklist: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            topk_ids,
            expert_n128_off,
            group_expert,
            group_offset,
            group_count,
            pair_ids,
            tok_ids,
            route_meta,
            fc1_worklist,
            rows,
        ).launch(
            grid=(1, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Pointer,
        expert_n128_off: cute.Pointer,
        group_expert: cute.Pointer,
        group_offset: cute.Pointer,
        group_count: cute.Pointer,
        pair_ids: cute.Pointer,
        tok_ids: cute.Pointer,
        route_meta: cute.Pointer,
        fc1_worklist: cute.Pointer,
        rows: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class DedupJaggedStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(DedupJaggedStorage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        _m5_dedup_lpt_cta(
            topk_ids,
            group_expert,
            group_offset,
            group_count,
            pair_ids,
            tok_ids,
            route_meta,
            smem_base,
            rows,
            tid,
            experts=self.experts,
            top_k=self.top_k,
            max_group_rows=self.max_group_rows,
            num_threads=self.threads,
            is_small_m=self.is_small_m,
        )
        cute.arch.sync_threads()

        # Build packed flat jagged FC1 worklist in SMEM (< 0.2 us for <= 560 groups!)
        # Note: MUST use coherent ld_global_u32 (NOT ld.global.nc!) because route_meta &
        # group_expert were just written by _m5_dedup_lpt_cta in this same CTA!
        num_groups = ld_global_u32(Int64(route_meta.toint())).to(Int32)
        s_off = cute.make_tensor(
            cute.make_ptr(Int32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((1536,)),
        )
        s_cnt = cute.make_tensor(
            cute.make_ptr(
                Int32, smem_base + Int32(6144), cute.AddressSpace.smem, assumed_align=16
            ),
            cute.make_layout((1536,)),
        )
        g = tid
        while g < num_groups:
            e = ld_global_u32(Int64(group_expert.toint()) + Int64(g) * Int64(4)).to(
                Int32
            )
            nb = ld_global_cg_i32(Int64(expert_n128_off.toint()) + Int64(e) * Int64(4))
            ne = ld_global_cg_i32(
                Int64(expert_n128_off.toint()) + Int64(e + Int32(1)) * Int64(4)
            )
            s_cnt[g] = ne - nb
            g += Int32(self.threads)
        cute.arch.sync_threads()

        if tid == Int32(0):
            acc = Int32(0)
            i = Int32(0)
            while i < num_groups:
                s_off[i] = acc
                acc = acc + s_cnt[i]
                i += Int32(1)
            st_global_u32(Int64(route_meta.toint()) + Int64(4), acc.to(Uint32))
        cute.arch.sync_threads()

        wl_base = Int64(fc1_worklist.toint())
        g = tid
        while g < num_groups:
            base_t = s_off[g]
            c_g = s_cnt[g]
            k_i = Int32(0)
            while k_i < c_g:
                entry = ((g << Int32(8)) | k_i).to(Uint32)
                st_global_u32(wl_base + Int64(base_t + k_i) * Int64(4), entry)
                k_i += Int32(1)
            g += Int32(self.threads)

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Mistral5MidFC1JaggedCsfKernel:
    """Zero-barrier packed-worklist Jagged W1 QMMA FC1 with inline 1-bit CSF -> inter_f16 + group_nz_mask!"""

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        inter_local: int = 1792,
        experts: int = 512,
        top_k: int = 10,
        max_tokens: int = 64,
        weight_pack: str = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        use_pdl: bool = True,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.inter_local = int(inter_local)
        if (
            self.inter_local <= 0
            or self.inter_local > 4096
            or self.inter_local % 128 != 0
        ):
            raise ValueError(
                f"inter_local={self.inter_local} must be in [128, 4096] and divisible by 128"
            )
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.max_tokens = int(max_tokens)
        self.weight_pack = normalize_w4a8_weight_pack(weight_pack)
        self.canonical_presplit = (
            self.weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        )
        self.use_pdl = bool(use_pdl)

        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.num_warps = 4 if self.is_small_m else 8
        self.threads = self.num_warps * 32
        self.max_group_rows = 8 if self.is_small_m else 16
        self.max_rregcount = 80 if self.is_small_m else 96

        self.n_tiles_fc1_n128 = self.inter_local // 128
        self.k_slices_fc1 = self.latent_dim // 128
        self.n_mask_words = self.inter_local // 32
        self.csf_code_bytes = 128 * (self.latent_dim // 32) // 8
        self.csf_prefixes = self.k_slices_fc1 + 1
        self.max_groups = max_possible_routed_groups(
            self.max_tokens,
            experts=self.experts,
            top_k=self.top_k,
            max_group_rows=self.max_group_rows,
        )
        self.grid_ctas = self.max_groups * self.n_tiles_fc1_n128

        self.ctrl_offset = align_up(self.num_warps * 256 * 4, 128)
        self.smem_bytes = align_up(self.ctrl_offset + 256, 256)
        self.smem_words = self.smem_bytes // 4

    @cute.jit
    def __call__(
        self,
        latent_fp8: cute.Pointer,
        latent_sf: cute.Pointer,
        w1_rp: cute.Pointer,
        w1_csf: cute.Pointer,
        alpha1: cute.Pointer,
        expert_n128_off: cute.Pointer,
        expert_k_live: cute.Pointer,
        inter_f16: cute.Pointer,
        group_nz_mask: cute.Pointer,
        group_expert: cute.Pointer,
        group_offset: cute.Pointer,
        group_count: cute.Pointer,
        pair_ids: cute.Pointer,
        tok_ids: cute.Pointer,
        route_meta: cute.Pointer,
        fc1_worklist: cute.Pointer,
        csf_codes_off: Int64,
        csf_pb_off: Int64,
        csf_off_off: Int64,
        csf_rec_off: Int64,
        clamp_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            latent_fp8,
            latent_sf,
            w1_rp,
            w1_csf,
            alpha1,
            expert_n128_off,
            expert_k_live,
            inter_f16,
            group_nz_mask,
            group_expert,
            group_offset,
            group_count,
            pair_ids,
            tok_ids,
            route_meta,
            fc1_worklist,
            csf_codes_off,
            csf_pb_off,
            csf_off_off,
            csf_rec_off,
            clamp_scale,
        ).launch(
            grid=(self.grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        latent_fp8: cute.Pointer,
        latent_sf: cute.Pointer,
        w1_rp: cute.Pointer,
        w1_csf: cute.Pointer,
        alpha1: cute.Pointer,
        expert_n128_off: cute.Pointer,
        expert_k_live: cute.Pointer,
        inter_f16: cute.Pointer,
        group_nz_mask: cute.Pointer,
        group_expert: cute.Pointer,
        group_offset: cute.Pointer,
        group_count: cute.Pointer,
        pair_ids: cute.Pointer,
        tok_ids: cute.Pointer,
        route_meta: cute.Pointer,
        fc1_worklist: cute.Pointer,
        csf_codes_off: Int64,
        csf_pb_off: Int64,
        csf_off_off: Int64,
        csf_rec_off: Int64,
        clamp_scale: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        total_tasks = ld_global_cg_i32(Int64(route_meta.toint()) + Int64(4))
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class MidJaggedFC1Storage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(MidJaggedFC1Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        pair_ids_smem = smem_base + Int32(self.ctrl_offset)
        tok_ids_smem = smem_base + Int32(self.ctrl_offset + 64)
        mask_smem = smem_base + Int32(self.ctrl_offset + 128)

        if cta < total_tasks:
            entry = ld_global_cg_u32(
                Int64(fc1_worklist.toint()) + Int64(cta) * Int64(4)
            )
            g_idx = (entry >> Uint32(8)).to(Int32)
            n128_local = (entry & Uint32(0xFF)).to(Int32)

            expert = ld_global_cg_i32(
                Int64(group_expert.toint()) + Int64(g_idx) * Int64(4)
            )
            g_off = ld_global_cg_i32(
                Int64(group_offset.toint()) + Int64(g_idx) * Int64(4)
            )
            g_cnt = ld_global_cg_i32(
                Int64(group_count.toint()) + Int64(g_idx) * Int64(4)
            )
            virt_tile = (
                ld_global_cg_i32(
                    Int64(expert_n128_off.toint()) + Int64(expert) * Int64(4)
                )
                + n128_local
            )
            k_live = ld_global_cg_i32(
                Int64(expert_k_live.toint()) + Int64(expert) * Int64(4)
            )

            if tid < g_cnt:
                st_shared_u32(
                    pair_ids_smem + (tid << Int32(2)),
                    ld_global_cg_i32(
                        Int64(pair_ids.toint()) + Int64(g_off + tid) * Int64(4)
                    ).to(Uint32),
                )
                st_shared_u32(
                    tok_ids_smem + (tid << Int32(2)),
                    ld_global_cg_i32(
                        Int64(tok_ids.toint()) + Int64(g_off + tid) * Int64(4)
                    ).to(Uint32),
                )
            if tid < Int32(8):
                st_shared_u32(mask_smem + (tid << Int32(2)), Uint32(0))
            cute.arch.sync_threads()

            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            q = lane >> Int32(2)
            c = lane & Int32(3)
            l2_pol = create_l2_evict_first_policy()

            w_sub = warp if const_expr(self.is_small_m) else (warp & Int32(3))
            r_off = (
                Int32(0)
                if const_expr(self.is_small_m)
                else ((warp >> Int32(2)) * Int32(8))
            )
            w_in_kb = Int64(w_sub * Int32(128) + lane * Int32(4))

            latent_fp8_u32 = _flat(
                cute.make_ptr(
                    Uint32, latent_fp8.toint(), cute.AddressSpace.gmem, assumed_align=16
                )
            )
            w1_rp_t = _flat(
                cute.make_ptr(
                    Uint32, w1_rp.toint(), cute.AddressSpace.gmem, assumed_align=16
                )
            )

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
            active_warp = r_off < g_cnt

            if active_warp:
                is_act_row = (r_off + q) < g_cnt
                tok_q = (
                    ld_shared_u32(tok_ids_smem + ((r_off + q) << Int32(2))).to(Int32)
                    if is_act_row
                    else Int32(0)
                )
                a_row_w = Int64(tok_q) * Int64(self.latent_dim // 4)
                sf_row_b = Int64(latent_sf.toint()) + Int64(tok_q) * Int64(
                    self.latent_dim // 32
                )
                tile0 = Int64(virt_tile) * Int64(self.k_slices_fc1)
                b_base0 = tile0 * Int64(2048) + w_in_kb
                w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w1_rp_t, b_base0), l2_pol
                )
                w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w1_rp_t, b_base0 + Int64(512)), l2_pol
                )

                csf_r0 = w_sub * Int32(32) + (lane & Int32(1)) * Int32(8) + q
                warp_row_lo = w_sub * Int32(32)
                csf_base = Int64(w1_csf.toint())
                vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
                src_rec_base = csf_base + csf_rec_off
                base_grp = (
                    csf_base + Int64(CSF_HEADER_BYTES) + Int64(virt_tile) * Int64(128)
                )
                base0_bcast = byte_perm(
                    ld_global_nc_u8(base_grp + Int64(csf_r0)).to(Uint32),
                    Uint32(0),
                    Int32(0x0000),
                )
                base1_bcast = byte_perm(
                    ld_global_nc_u8(base_grp + Int64(csf_r0 + Int32(16))).to(Uint32),
                    Uint32(0),
                    Int32(0x0000),
                )
                codes_grp = (
                    csf_base
                    + csf_codes_off
                    + Int64(virt_tile) * Int64(self.csf_code_bytes)
                )
                l2_pol_csf = _l2_evict_first_policy()

                f_lo, e_lo = Uint32(0), Uint32(0)
                if lane < Int32(self.k_slices_fc1):
                    f_lo, e_lo = _csf_dyn_n128_bounds_nc(
                        csf_base,
                        virt_tile,
                        lane,
                        csf_pb_off,
                        csf_off_off,
                        prefixes=self.csf_prefixes,
                        cache_policy=l2_pol_csf,
                    )
                f_cur = Uint32(cute.arch.shuffle_sync(f_lo, Int32(0)))
                e_cur = Uint32(cute.arch.shuffle_sync(e_lo, Int32(0)))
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
                asc_cur = ld_global_cg_u32(sf_row_b) if is_act_row else Uint32(0)

                for k_cur in cutlass.range_constexpr(self.k_slices_fc1):
                    b_cur = (tile0 + Int64(k_cur)) * Int64(2048) + w_in_kb
                    w2_0, w2_1, w2_2, w2_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w1_rp_t, b_cur + Int64(1024)), l2_pol
                    )
                    w3_0, w3_1, w3_2, w3_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w1_rp_t, b_cur + Int64(1536)), l2_pol
                    )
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
                    asc0 = asc_cur

                    ax0_0, ax2_0, ax0_1, ax2_1 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    if is_act_row:
                        if const_expr(self.canonical_presplit):
                            aw0 = a_row_w + Int64(k_cur * 32) + Int64(c)
                            ax0_0, ax2_0 = (
                                Uint32(latent_fp8_u32[aw0]),
                                Uint32(latent_fp8_u32[aw0 + Int64(4)]),
                            )
                            ax0_1, ax2_1 = (
                                Uint32(latent_fp8_u32[aw0 + Int64(8)]),
                                Uint32(latent_fp8_u32[aw0 + Int64(12)]),
                            )
                        else:
                            aw0 = a_row_w + Int64(k_cur * 32) + Int64(c << Int32(1))
                            ax0_0, ax2_0 = (
                                Uint32(latent_fp8_u32[aw0]),
                                Uint32(latent_fp8_u32[aw0 + Int64(1)]),
                            )
                            ax0_1, ax2_1 = (
                                Uint32(latent_fp8_u32[aw0 + Int64(8)]),
                                Uint32(latent_fp8_u32[aw0 + Int64(9)]),
                            )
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

                    if const_expr(k_cur + 1 < self.k_slices_fc1):
                        k_nxt = Int32(k_cur + 1)
                        b_nxt = (tile0 + Int64(k_nxt)) * Int64(2048) + w_in_kb
                        w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w1_rp_t, b_nxt), l2_pol
                        )
                        w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w1_rp_t, b_nxt + Int64(512)), l2_pol
                        )
                        f_cur = Uint32(cute.arch.shuffle_sync(f_lo, k_nxt))
                        e_cur = Uint32(cute.arch.shuffle_sync(e_lo, k_nxt))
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
                        if is_act_row:
                            asc_cur = ld_global_cg_u32(
                                sf_row_b + Int64(k_nxt * Int32(4))
                            )

                    ax0_2, ax2_2, ax0_3, ax2_3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    if is_act_row:
                        if const_expr(self.canonical_presplit):
                            aw2 = a_row_w + Int64(k_cur * 32 + 16) + Int64(c)
                            ax0_2, ax2_2 = (
                                Uint32(latent_fp8_u32[aw2]),
                                Uint32(latent_fp8_u32[aw2 + Int64(4)]),
                            )
                            ax0_3, ax2_3 = (
                                Uint32(latent_fp8_u32[aw2 + Int64(8)]),
                                Uint32(latent_fp8_u32[aw2 + Int64(12)]),
                            )
                        else:
                            aw2 = (
                                a_row_w + Int64(k_cur * 32 + 16) + Int64(c << Int32(1))
                            )
                            ax0_2, ax2_2 = (
                                Uint32(latent_fp8_u32[aw2]),
                                Uint32(latent_fp8_u32[aw2 + Int64(1)]),
                            )
                            ax0_3, ax2_3 = (
                                Uint32(latent_fp8_u32[aw2 + Int64(8)]),
                                Uint32(latent_fp8_u32[aw2 + Int64(9)]),
                            )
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

                ep_smem = cute.make_tensor(
                    cute.make_ptr(
                        Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                    ),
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
                cute.arch.sync_warp()

                # Epilogue: write exact FP16 inter_f16[pair, col] + compute group union nz_mask!
                a1_sc = ld_global_nc_f32(
                    Int64(alpha1.toint()) + Int64(expert) * Int64(4)
                )
                inv_clamp = Float32(1.0) / clamp_scale
                col_g = n128_local * Int32(128) + w_sub * Int32(32) + lane
                in_live = col_g < k_live
                any_pos = Boolean(False)
                ibase = Int64(inter_f16.toint())
                n_rows_w = cutlass.min(Int32(8), g_cnt - r_off)
                lr = Int32(0)
                while lr < n_rows_w:
                    pair_r = ld_shared_u32(
                        pair_ids_smem + ((r_off + lr) << Int32(2))
                    ).to(Int32)
                    f = Float32(0.0)
                    if in_live:
                        f = _clamped_relu2_accurate(
                            a1_sc * ep_smem[wb + lr * Int32(32) + lane],
                            clamp_scale,
                            inv_clamp,
                            round_before_square=True,
                        )
                    if f > Float32(0.0):
                        any_pos = Boolean(True)
                    f_odd = Float32(cute.arch.shuffle_sync_bfly(f, offset=1))
                    if (lane & Int32(1)) == Int32(0):
                        st_global_u32(
                            ibase
                            + (Int64(pair_r) * Int64(self.inter_local) + Int64(col_g))
                            * Int64(2),
                            pack_f32x2_to_f16x2(f, f_odd),
                        )
                    lr += Int32(1)

                w_mask = cute.arch.vote_ballot_sync(any_pos).to(Uint32)
                if lane == Int32(0):
                    st_shared_u32(mask_smem + (warp << Int32(2)), w_mask)

            cute.arch.sync_threads()
            if tid < Int32(4):
                m_lo = ld_shared_u32(mask_smem + (tid << Int32(2)))
                if const_expr(not self.is_small_m):
                    m_hi = ld_shared_u32(mask_smem + ((tid + Int32(4)) << Int32(2)))
                    m_lo = m_lo | m_hi
                st_global_u32(
                    Int64(group_nz_mask.toint())
                    + (
                        Int64(g_idx) * Int64(self.n_mask_words)
                        + Int64(n128_local * Int32(4) + tid)
                    )
                    * Int64(4),
                    m_lo,
                )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Mistral5MidFC2SparseExM1Kernel:
    """Zero-barrier dynamic-ReLU2-sparse MMA E4M1/E3M1 MidDecode FC2 (4 warps, 0 bank conflicts!).

    Uses Orientation 1 (A = X [M16, K32], B = W [N8, K32], ``mxfp8_mma_m16n8k32_f32_e4m3``):
      - 1 CTA (4 warps = 128 thr) covers M<=16 x N=128 with ZERO duplicated W2_T loads.
      - Streams ONLY active union K channels from ``group_nz_mask[g_idx, :]``.
      - On-the-fly FP16 gather + MXFP8 quantization of each 32-channel active block.
      - Coalesced K-major W2_T load -> register E4M1/E3M1 unpack -> 8-op prmt 4x4 byte transpose ->
        stride-136 bank-conflict-free SMEM -> 4 x mxfp8_mma_m16n8k32_f32_e4m3 with constant S_row!
      - Always zero-fills ``fc2_routes`` even when K_act == 0 (CUDA-graph replay safe!).
    """

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        inter_local: int = 1792,
        experts: int = 512,
        top_k: int = 10,
        max_tokens: int = 64,
        w2_format: str = W2_COMPACT_E4M1,
        use_pdl: bool = True,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.inter_local = int(inter_local)
        if (
            self.inter_local <= 0
            or self.inter_local > 4096
            or self.inter_local % 128 != 0
        ):
            raise ValueError(
                f"inter_local={self.inter_local} must be in [128, 4096] and divisible by 128"
            )
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.max_tokens = int(max_tokens)
        if w2_format not in (W2_COMPACT_E4M1, W2_COMPACT_E3M1):
            raise ValueError(f"Unsupported w2_format: {w2_format!r}")
        self.w2_format = w2_format
        self.is_e4m1 = w2_format == W2_COMPACT_E4M1
        self.use_pdl = bool(use_pdl)

        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.max_group_rows = 8 if self.is_small_m else 16
        self.num_warps = 4
        self.threads = 128
        self.nt128 = self.latent_dim // 128
        self.tile_u32s = 24 if self.is_e4m1 else 20
        self.row_stride_bytes = self.nt128 * self.tile_u32s * 4
        self.n_mask_words = self.inter_local // 32
        self.max_groups = max_possible_routed_groups(
            self.max_tokens,
            experts=self.experts,
            top_k=self.top_k,
            max_group_rows=self.max_group_rows,
        )
        self.grid_ctas = self.max_groups * self.nt128

        # Double-buffered SMEM layout (~13.5 KiB Flash / ~18 KiB Nano -> 5-6 CTAs/SM, 1 sync/K32!):
        # 1. smem_k: [inter_local] u16 (active K indices)
        # 2. stage[0..1]: each has s_a (512 B) + s_sfa (64 B) + s_b (8 x 136 x 4 = 4352 B) = 4928 B!
        # 3. pair_ids: [16] u32 = 64 B + warp_tot: [4] u32 = 16 B
        self.b_stride_u32 = 136  # 136 % 32 == 8 -> 0 bank conflicts on ld_shared_u32, 16B-aligned for st_v4!
        self.st_a_off = 0
        self.st_sfa_off = align_up(16 * 8 * 4, 16)
        self.st_b_off = align_up(self.st_sfa_off + 16 * 4, 16)
        self.stage_bytes = align_up(self.st_b_off + 8 * self.b_stride_u32 * 4, 16)

        off = 0
        self.smem_k_off = off
        off = align_up(off + self.inter_local * 2, 16)
        self.smem_stages_off = off
        off = align_up(off + 2 * self.stage_bytes, 16)
        self.smem_pair_off = off
        off = align_up(off + 16 * 4, 16)
        self.smem_wtot_off = off
        off = align_up(off + 16, 256)
        self.smem_bytes = off
        self.smem_words = self.smem_bytes // 4
        self.max_rregcount = 80

    @cute.jit
    def __call__(
        self,
        inter_f16: cute.Pointer,
        group_nz_mask: cute.Pointer,
        w2_t: cute.Pointer,
        w2_s_row: cute.Pointer,
        alpha2: cute.Pointer,
        expert_k_live: cute.Pointer,
        expert_k_off: cute.Pointer,
        fc2_routes: cute.Pointer,
        group_expert: cute.Pointer,
        group_offset: cute.Pointer,
        group_count: cute.Pointer,
        pair_ids: cute.Pointer,
        route_meta: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            inter_f16,
            group_nz_mask,
            w2_t,
            w2_s_row,
            alpha2,
            expert_k_live,
            expert_k_off,
            fc2_routes,
            group_expert,
            group_offset,
            group_count,
            pair_ids,
            route_meta,
        ).launch(
            grid=(self.grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        inter_f16: cute.Pointer,
        group_nz_mask: cute.Pointer,
        w2_t: cute.Pointer,
        w2_s_row: cute.Pointer,
        alpha2: cute.Pointer,
        expert_k_live: cute.Pointer,
        expert_k_off: cute.Pointer,
        fc2_routes: cute.Pointer,
        group_expert: cute.Pointer,
        group_offset: cute.Pointer,
        group_count: cute.Pointer,
        pair_ids: cute.Pointer,
        route_meta: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        num_groups = ld_global_cg_i32(Int64(route_meta.toint()))
        g_idx = cta // Int32(self.nt128)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class MidSparseFC2Storage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(MidSparseFC2Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        s_k = smem_base + Int32(self.smem_k_off)
        s_stages = smem_base + Int32(self.smem_stages_off)
        s_pair = smem_base + Int32(self.smem_pair_off)
        s_wtot = smem_base + Int32(self.smem_wtot_off)

        if g_idx < num_groups:
            nt = cta - g_idx * Int32(self.nt128)
            expert = ld_global_cg_i32(
                Int64(group_expert.toint()) + Int64(g_idx) * Int64(4)
            )
            g_off = ld_global_cg_i32(
                Int64(group_offset.toint()) + Int64(g_idx) * Int64(4)
            )
            g_cnt = ld_global_cg_i32(
                Int64(group_count.toint()) + Int64(g_idx) * Int64(4)
            )
            k_live = ld_global_cg_i32(
                Int64(expert_k_live.toint()) + Int64(expert) * Int64(4)
            )

            if tid < g_cnt:
                st_shared_u32(
                    s_pair + (tid << Int32(2)),
                    ld_global_cg_i32(
                        Int64(pair_ids.toint()) + Int64(g_off + tid) * Int64(4)
                    ).to(Uint32),
                )
            cute.arch.sync_threads()

            # Compact group_nz_mask -> s_k[0..k_act)
            k_act = Int32(0)
            if k_live > Int32(0):
                n_mw = (k_live + Int32(31)) >> Int32(5)
                mask_row = Int64(group_nz_mask.toint()) + Int64(g_idx) * Int64(
                    self.n_mask_words * 4
                )
                k_act = _cta128_compact_nz_mask(
                    mask_row,
                    n_mw,
                    k_live,
                    s_k,
                    s_wtot,
                    tid,
                    warp,
                    lane,
                    inter_local=self.inter_local,
                )

            # Initialize 4 x N8 MMA accumulators (zero -> guarantees exact 0.0 fill when k_act == 0!)
            d00, d01, d02, d03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            d10, d11, d12, d13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            d20, d21, d22, d23 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            d30, d31, d32, d33 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

            if k_act > Int32(0):
                # Preload constant per-row UE8M0 scales S_row ONCE outside K-loop!
                sr_base = (
                    Int64(w2_s_row.toint())
                    + Int64(expert) * Int64(self.latent_dim)
                    + Int64(nt * Int32(128) + warp * Int32(32) + q)
                )
                sfb0 = ld_global_nc_u8(sr_base).to(Uint32)
                sfb1 = ld_global_nc_u8(sr_base + Int64(8)).to(Uint32)
                sfb2 = ld_global_nc_u8(sr_base + Int64(16)).to(Uint32)
                sfb3 = ld_global_nc_u8(sr_base + Int64(24)).to(Uint32)

                k_off_e = ld_global_cg_i32(
                    Int64(expert_k_off.toint()) + Int64(expert) * Int64(4)
                )
                w2_e_tile = (
                    Int64(w2_t.toint())
                    + Int64(k_off_e) * Int64(self.row_stride_bytes)
                    + Int64(nt * Int32(self.tile_u32s * 4))
                )
                inter_base = Int64(inter_f16.toint())
                l2_pol = create_l2_evict_first_policy()

                # Cooperative A-quantizer thread role: 16 rows x 8 threads/row = 128 threads
                a_row = tid >> Int32(3)
                a_sub = tid & Int32(7)
                a_row_valid = a_row < g_cnt
                a_pair = (
                    ld_shared_u32(s_pair + (a_row << Int32(2))).to(Int32)
                    if a_row_valid
                    else Int32(0)
                )
                a_pair_ptr = inter_base + Int64(a_pair) * Int64(self.inter_local * 2)
                sf_a_subrow = q + ((c & Int32(1)) << Int32(3))

                # ---- PROLOGUE: batch ALL 8 W2_T row loads + 4 A gathers for k_blk = 0 simultaneously! ----
                v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if a_row_valid:
                    j0 = a_sub * Int32(4)
                    if j0 < k_act:
                        v0 = _f16_u32_to_f32(
                            ld_global_cg_u16(
                                a_pair_ptr
                                + Int64(ld_shared_u16_zx(s_k + j0 * Int32(2)).to(Int32))
                                * Int64(2)
                            )
                        )
                    if j0 + Int32(1) < k_act:
                        v1 = _f16_u32_to_f32(
                            ld_global_cg_u16(
                                a_pair_ptr
                                + Int64(
                                    ld_shared_u16_zx(
                                        s_k + (j0 + Int32(1)) * Int32(2)
                                    ).to(Int32)
                                )
                                * Int64(2)
                            )
                        )
                    if j0 + Int32(2) < k_act:
                        v2 = _f16_u32_to_f32(
                            ld_global_cg_u16(
                                a_pair_ptr
                                + Int64(
                                    ld_shared_u16_zx(
                                        s_k + (j0 + Int32(2)) * Int32(2)
                                    ).to(Int32)
                                )
                                * Int64(2)
                            )
                        )
                    if j0 + Int32(3) < k_act:
                        v3 = _f16_u32_to_f32(
                            ld_global_cg_u16(
                                a_pair_ptr
                                + Int64(
                                    ld_shared_u16_zx(
                                        s_k + (j0 + Int32(3)) * Int32(2)
                                    ).to(Int32)
                                )
                                * Int64(2)
                            )
                        )

                jb0 = warp * Int32(4)
                jb1 = (warp + Int32(4)) * Int32(4)
                r0 = (
                    _warp_load_w2_n128_raw(
                        w2_e_tile
                        + Int64(ld_shared_u16_zx(s_k + jb0 * Int32(2)).to(Int32))
                        * Int64(self.row_stride_bytes),
                        lane,
                        l2_pol,
                        is_e4m1=self.is_e4m1,
                    )
                    if jb0 < k_act
                    else Uint32(0)
                )
                r1 = (
                    _warp_load_w2_n128_raw(
                        w2_e_tile
                        + Int64(
                            ld_shared_u16_zx(s_k + (jb0 + Int32(1)) * Int32(2)).to(
                                Int32
                            )
                        )
                        * Int64(self.row_stride_bytes),
                        lane,
                        l2_pol,
                        is_e4m1=self.is_e4m1,
                    )
                    if (jb0 + Int32(1)) < k_act
                    else Uint32(0)
                )
                r2 = (
                    _warp_load_w2_n128_raw(
                        w2_e_tile
                        + Int64(
                            ld_shared_u16_zx(s_k + (jb0 + Int32(2)) * Int32(2)).to(
                                Int32
                            )
                        )
                        * Int64(self.row_stride_bytes),
                        lane,
                        l2_pol,
                        is_e4m1=self.is_e4m1,
                    )
                    if (jb0 + Int32(2)) < k_act
                    else Uint32(0)
                )
                r3 = (
                    _warp_load_w2_n128_raw(
                        w2_e_tile
                        + Int64(
                            ld_shared_u16_zx(s_k + (jb0 + Int32(3)) * Int32(2)).to(
                                Int32
                            )
                        )
                        * Int64(self.row_stride_bytes),
                        lane,
                        l2_pol,
                        is_e4m1=self.is_e4m1,
                    )
                    if (jb0 + Int32(3)) < k_act
                    else Uint32(0)
                )
                r4 = (
                    _warp_load_w2_n128_raw(
                        w2_e_tile
                        + Int64(ld_shared_u16_zx(s_k + jb1 * Int32(2)).to(Int32))
                        * Int64(self.row_stride_bytes),
                        lane,
                        l2_pol,
                        is_e4m1=self.is_e4m1,
                    )
                    if jb1 < k_act
                    else Uint32(0)
                )
                r5 = (
                    _warp_load_w2_n128_raw(
                        w2_e_tile
                        + Int64(
                            ld_shared_u16_zx(s_k + (jb1 + Int32(1)) * Int32(2)).to(
                                Int32
                            )
                        )
                        * Int64(self.row_stride_bytes),
                        lane,
                        l2_pol,
                        is_e4m1=self.is_e4m1,
                    )
                    if (jb1 + Int32(1)) < k_act
                    else Uint32(0)
                )
                r6 = (
                    _warp_load_w2_n128_raw(
                        w2_e_tile
                        + Int64(
                            ld_shared_u16_zx(s_k + (jb1 + Int32(2)) * Int32(2)).to(
                                Int32
                            )
                        )
                        * Int64(self.row_stride_bytes),
                        lane,
                        l2_pol,
                        is_e4m1=self.is_e4m1,
                    )
                    if (jb1 + Int32(2)) < k_act
                    else Uint32(0)
                )
                r7 = (
                    _warp_load_w2_n128_raw(
                        w2_e_tile
                        + Int64(
                            ld_shared_u16_zx(s_k + (jb1 + Int32(3)) * Int32(2)).to(
                                Int32
                            )
                        )
                        * Int64(self.row_stride_bytes),
                        lane,
                        l2_pol,
                        is_e4m1=self.is_e4m1,
                    )
                    if (jb1 + Int32(3)) < k_act
                    else Uint32(0)
                )

                # Quantize & store stage 0 A + unpack/transpose/store stage 0 B
                amax = fmax_f32(
                    fmax_f32(fabs_f32(v0), fabs_f32(v1)),
                    fmax_f32(fabs_f32(v2), fabs_f32(v3)),
                )
                amax = fmax_f32(
                    amax, Float32(cute.arch.shuffle_sync_bfly(amax, offset=1))
                )
                amax = fmax_f32(
                    amax, Float32(cute.arch.shuffle_sync_bfly(amax, offset=2))
                )
                amax = fmax_f32(
                    amax, Float32(cute.arch.shuffle_sync_bfly(amax, offset=4))
                )
                _, sc_a = pow2_ceil_ue8m0(amax * Float32(1.0 / FLOAT8_E4M3_MAX))
                if amax == Float32(0.0):
                    sc_a = Uint32(127)
                inv_sc = ue8m0_to_output_scale(sc_a)
                st_shared_u32(
                    s_stages
                    + Int32(self.st_a_off)
                    + (a_row * Int32(8) + a_sub) * Int32(4),
                    cvt_f32x4_to_e4m3x4(
                        v0 * inv_sc, v1 * inv_sc, v2 * inv_sc, v3 * inv_sc
                    ),
                )
                if a_sub == Int32(0):
                    st_shared_u32(
                        s_stages + Int32(self.st_sfa_off) + a_row * Int32(4), sc_a
                    )

                u0 = (
                    _warp_unpack_w2_n128_raw(r0, lane, is_e4m1=self.is_e4m1)
                    if jb0 < k_act
                    else Uint32(0)
                )
                u1 = (
                    _warp_unpack_w2_n128_raw(r1, lane, is_e4m1=self.is_e4m1)
                    if (jb0 + Int32(1)) < k_act
                    else Uint32(0)
                )
                u2 = (
                    _warp_unpack_w2_n128_raw(r2, lane, is_e4m1=self.is_e4m1)
                    if (jb0 + Int32(2)) < k_act
                    else Uint32(0)
                )
                u3 = (
                    _warp_unpack_w2_n128_raw(r3, lane, is_e4m1=self.is_e4m1)
                    if (jb0 + Int32(3)) < k_act
                    else Uint32(0)
                )
                c0, c1, c2, c3 = _transpose_4x4_bytes(u0, u1, u2, u3)
                st_shared_v4_u32(
                    s_stages
                    + Int32(self.st_b_off)
                    + (warp * Int32(self.b_stride_u32) + lane * Int32(4)) * Int32(4),
                    c0,
                    c1,
                    c2,
                    c3,
                )

                u4 = (
                    _warp_unpack_w2_n128_raw(r4, lane, is_e4m1=self.is_e4m1)
                    if jb1 < k_act
                    else Uint32(0)
                )
                u5 = (
                    _warp_unpack_w2_n128_raw(r5, lane, is_e4m1=self.is_e4m1)
                    if (jb1 + Int32(1)) < k_act
                    else Uint32(0)
                )
                u6 = (
                    _warp_unpack_w2_n128_raw(r6, lane, is_e4m1=self.is_e4m1)
                    if (jb1 + Int32(2)) < k_act
                    else Uint32(0)
                )
                u7 = (
                    _warp_unpack_w2_n128_raw(r7, lane, is_e4m1=self.is_e4m1)
                    if (jb1 + Int32(3)) < k_act
                    else Uint32(0)
                )
                c0, c1, c2, c3 = _transpose_4x4_bytes(u4, u5, u6, u7)
                st_shared_v4_u32(
                    s_stages
                    + Int32(self.st_b_off)
                    + ((warp + Int32(4)) * Int32(self.b_stride_u32) + lane * Int32(4))
                    * Int32(4),
                    c0,
                    c1,
                    c2,
                    c3,
                )
                cute.arch.sync_threads()

                # ---- MAIN DOUBLE-BUFFERED PIPELINED K-LOOP (1 sync/iter, 8-row MLP overlapped with MMA!) ----
                cur_st = Int32(0)
                k_blk = Int32(0)
                while k_blk < k_act:
                    nxt_k = k_blk + Int32(32)
                    has_nxt = nxt_k < k_act
                    st_cur_ptr = s_stages + cur_st * Int32(self.stage_bytes)
                    st_nxt_ptr = s_stages + (Int32(1) - cur_st) * Int32(
                        self.stage_bytes
                    )

                    # 1. Issue ALL 8 W2_T row loads + 4 A gathers for nxt_k FIRST (overlaps with current MMA!)
                    nv0, nv1, nv2, nv3 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    nr0, nr1, nr2, nr3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    nr4, nr5, nr6, nr7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    njb0 = nxt_k + warp * Int32(4)
                    njb1 = nxt_k + (warp + Int32(4)) * Int32(4)
                    if has_nxt:
                        if a_row_valid:
                            nj0 = nxt_k + a_sub * Int32(4)
                            if nj0 < k_act:
                                nv0 = _f16_u32_to_f32(
                                    ld_global_cg_u16(
                                        a_pair_ptr
                                        + Int64(
                                            ld_shared_u16_zx(s_k + nj0 * Int32(2)).to(
                                                Int32
                                            )
                                        )
                                        * Int64(2)
                                    )
                                )
                            if nj0 + Int32(1) < k_act:
                                nv1 = _f16_u32_to_f32(
                                    ld_global_cg_u16(
                                        a_pair_ptr
                                        + Int64(
                                            ld_shared_u16_zx(
                                                s_k + (nj0 + Int32(1)) * Int32(2)
                                            ).to(Int32)
                                        )
                                        * Int64(2)
                                    )
                                )
                            if nj0 + Int32(2) < k_act:
                                nv2 = _f16_u32_to_f32(
                                    ld_global_cg_u16(
                                        a_pair_ptr
                                        + Int64(
                                            ld_shared_u16_zx(
                                                s_k + (nj0 + Int32(2)) * Int32(2)
                                            ).to(Int32)
                                        )
                                        * Int64(2)
                                    )
                                )
                            if nj0 + Int32(3) < k_act:
                                nv3 = _f16_u32_to_f32(
                                    ld_global_cg_u16(
                                        a_pair_ptr
                                        + Int64(
                                            ld_shared_u16_zx(
                                                s_k + (nj0 + Int32(3)) * Int32(2)
                                            ).to(Int32)
                                        )
                                        * Int64(2)
                                    )
                                )
                        if njb0 < k_act:
                            nr0 = _warp_load_w2_n128_raw(
                                w2_e_tile
                                + Int64(
                                    ld_shared_u16_zx(s_k + njb0 * Int32(2)).to(Int32)
                                )
                                * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                        if (njb0 + Int32(1)) < k_act:
                            nr1 = _warp_load_w2_n128_raw(
                                w2_e_tile
                                + Int64(
                                    ld_shared_u16_zx(
                                        s_k + (njb0 + Int32(1)) * Int32(2)
                                    ).to(Int32)
                                )
                                * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                        if (njb0 + Int32(2)) < k_act:
                            nr2 = _warp_load_w2_n128_raw(
                                w2_e_tile
                                + Int64(
                                    ld_shared_u16_zx(
                                        s_k + (njb0 + Int32(2)) * Int32(2)
                                    ).to(Int32)
                                )
                                * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                        if (njb0 + Int32(3)) < k_act:
                            nr3 = _warp_load_w2_n128_raw(
                                w2_e_tile
                                + Int64(
                                    ld_shared_u16_zx(
                                        s_k + (njb0 + Int32(3)) * Int32(2)
                                    ).to(Int32)
                                )
                                * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                        if njb1 < k_act:
                            nr4 = _warp_load_w2_n128_raw(
                                w2_e_tile
                                + Int64(
                                    ld_shared_u16_zx(s_k + njb1 * Int32(2)).to(Int32)
                                )
                                * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                        if (njb1 + Int32(1)) < k_act:
                            nr5 = _warp_load_w2_n128_raw(
                                w2_e_tile
                                + Int64(
                                    ld_shared_u16_zx(
                                        s_k + (njb1 + Int32(1)) * Int32(2)
                                    ).to(Int32)
                                )
                                * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                        if (njb1 + Int32(2)) < k_act:
                            nr6 = _warp_load_w2_n128_raw(
                                w2_e_tile
                                + Int64(
                                    ld_shared_u16_zx(
                                        s_k + (njb1 + Int32(2)) * Int32(2)
                                    ).to(Int32)
                                )
                                * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )
                        if (njb1 + Int32(3)) < k_act:
                            nr7 = _warp_load_w2_n128_raw(
                                w2_e_tile
                                + Int64(
                                    ld_shared_u16_zx(
                                        s_k + (njb1 + Int32(3)) * Int32(2)
                                    ).to(Int32)
                                )
                                * Int64(self.row_stride_bytes),
                                lane,
                                l2_pol,
                                is_e4m1=self.is_e4m1,
                            )

                    # 2. Compute 4 x mxfp8_mma_m16n8k32_f32_e4m3 on st_cur_ptr while nxt_k loads are in flight!
                    s_a_c = st_cur_ptr + Int32(self.st_a_off)
                    s_sfa_c = st_cur_ptr + Int32(self.st_sfa_off)
                    s_b_c = st_cur_ptr + Int32(self.st_b_off)
                    af0 = ld_shared_u32(s_a_c + (q * Int32(8) + c) * Int32(4))
                    af1 = ld_shared_u32(
                        s_a_c + ((q + Int32(8)) * Int32(8) + c) * Int32(4)
                    )
                    af2 = ld_shared_u32(
                        s_a_c + (q * Int32(8) + c + Int32(4)) * Int32(4)
                    )
                    af3 = ld_shared_u32(
                        s_a_c + ((q + Int32(8)) * Int32(8) + c + Int32(4)) * Int32(4)
                    )
                    sfa = ld_shared_u32(s_sfa_c + sf_a_subrow * Int32(4))

                    b_w_col = warp * Int32(32) + q
                    b_r0 = s_b_c + (c * Int32(self.b_stride_u32) + b_w_col) * Int32(4)
                    b_r1 = s_b_c + (
                        (c + Int32(4)) * Int32(self.b_stride_u32) + b_w_col
                    ) * Int32(4)

                    d00, d01, d02, d03 = mxfp8_mma_m16n8k32_f32_e4m3(
                        d00,
                        d01,
                        d02,
                        d03,
                        af0,
                        af1,
                        af2,
                        af3,
                        ld_shared_u32(b_r0),
                        ld_shared_u32(b_r1),
                        sfa,
                        sfb0,
                    )
                    d10, d11, d12, d13 = mxfp8_mma_m16n8k32_f32_e4m3(
                        d10,
                        d11,
                        d12,
                        d13,
                        af0,
                        af1,
                        af2,
                        af3,
                        ld_shared_u32(b_r0 + Int32(32)),
                        ld_shared_u32(b_r1 + Int32(32)),
                        sfa,
                        sfb1,
                    )
                    d20, d21, d22, d23 = mxfp8_mma_m16n8k32_f32_e4m3(
                        d20,
                        d21,
                        d22,
                        d23,
                        af0,
                        af1,
                        af2,
                        af3,
                        ld_shared_u32(b_r0 + Int32(64)),
                        ld_shared_u32(b_r1 + Int32(64)),
                        sfa,
                        sfb2,
                    )
                    d30, d31, d32, d33 = mxfp8_mma_m16n8k32_f32_e4m3(
                        d30,
                        d31,
                        d32,
                        d33,
                        af0,
                        af1,
                        af2,
                        af3,
                        ld_shared_u32(b_r0 + Int32(96)),
                        ld_shared_u32(b_r1 + Int32(96)),
                        sfa,
                        sfb3,
                    )

                    # 3. Unpack/transpose/quantize nxt_k into st_nxt_ptr + ONE single sync_threads()!
                    if has_nxt:
                        namax = fmax_f32(
                            fmax_f32(fabs_f32(nv0), fabs_f32(nv1)),
                            fmax_f32(fabs_f32(nv2), fabs_f32(nv3)),
                        )
                        namax = fmax_f32(
                            namax, Float32(cute.arch.shuffle_sync_bfly(namax, offset=1))
                        )
                        namax = fmax_f32(
                            namax, Float32(cute.arch.shuffle_sync_bfly(namax, offset=2))
                        )
                        namax = fmax_f32(
                            namax, Float32(cute.arch.shuffle_sync_bfly(namax, offset=4))
                        )
                        _, nsc_a = pow2_ceil_ue8m0(
                            namax * Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        if namax == Float32(0.0):
                            nsc_a = Uint32(127)
                        ninv_sc = ue8m0_to_output_scale(nsc_a)
                        st_shared_u32(
                            st_nxt_ptr
                            + Int32(self.st_a_off)
                            + (a_row * Int32(8) + a_sub) * Int32(4),
                            cvt_f32x4_to_e4m3x4(
                                nv0 * ninv_sc,
                                nv1 * ninv_sc,
                                nv2 * ninv_sc,
                                nv3 * ninv_sc,
                            ),
                        )
                        if a_sub == Int32(0):
                            st_shared_u32(
                                st_nxt_ptr + Int32(self.st_sfa_off) + a_row * Int32(4),
                                nsc_a,
                            )

                        nu0 = (
                            _warp_unpack_w2_n128_raw(nr0, lane, is_e4m1=self.is_e4m1)
                            if njb0 < k_act
                            else Uint32(0)
                        )
                        nu1 = (
                            _warp_unpack_w2_n128_raw(nr1, lane, is_e4m1=self.is_e4m1)
                            if (njb0 + Int32(1)) < k_act
                            else Uint32(0)
                        )
                        nu2 = (
                            _warp_unpack_w2_n128_raw(nr2, lane, is_e4m1=self.is_e4m1)
                            if (njb0 + Int32(2)) < k_act
                            else Uint32(0)
                        )
                        nu3 = (
                            _warp_unpack_w2_n128_raw(nr3, lane, is_e4m1=self.is_e4m1)
                            if (njb0 + Int32(3)) < k_act
                            else Uint32(0)
                        )
                        nc0, nc1, nc2, nc3 = _transpose_4x4_bytes(nu0, nu1, nu2, nu3)
                        st_shared_v4_u32(
                            st_nxt_ptr
                            + Int32(self.st_b_off)
                            + (warp * Int32(self.b_stride_u32) + lane * Int32(4))
                            * Int32(4),
                            nc0,
                            nc1,
                            nc2,
                            nc3,
                        )

                        nu4 = (
                            _warp_unpack_w2_n128_raw(nr4, lane, is_e4m1=self.is_e4m1)
                            if njb1 < k_act
                            else Uint32(0)
                        )
                        nu5 = (
                            _warp_unpack_w2_n128_raw(nr5, lane, is_e4m1=self.is_e4m1)
                            if (njb1 + Int32(1)) < k_act
                            else Uint32(0)
                        )
                        nu6 = (
                            _warp_unpack_w2_n128_raw(nr6, lane, is_e4m1=self.is_e4m1)
                            if (njb1 + Int32(2)) < k_act
                            else Uint32(0)
                        )
                        nu7 = (
                            _warp_unpack_w2_n128_raw(nr7, lane, is_e4m1=self.is_e4m1)
                            if (njb1 + Int32(3)) < k_act
                            else Uint32(0)
                        )
                        nc0, nc1, nc2, nc3 = _transpose_4x4_bytes(nu4, nu5, nu6, nu7)
                        st_shared_v4_u32(
                            st_nxt_ptr
                            + Int32(self.st_b_off)
                            + (
                                (warp + Int32(4)) * Int32(self.b_stride_u32)
                                + lane * Int32(4)
                            )
                            * Int32(4),
                            nc0,
                            nc1,
                            nc2,
                            nc3,
                        )
                        cute.arch.sync_threads()

                    cur_st = Int32(1) - cur_st
                    k_blk = nxt_k

            # ---- Zero-shuffle epilogue (always runs -> guarantees 0.0 fill even when k_act == 0!) ----
            a2_sc = ld_global_nc_f32(Int64(alpha2.toint()) + Int64(expert) * Int64(4))
            fc2_base = Int64(fc2_routes.toint())
            col_w = nt * Int32(128) + warp * Int32(32) + c * Int32(2)
            if q < g_cnt:
                p0 = ld_shared_u32(s_pair + (q << Int32(2))).to(Int32)
                r0_addr = fc2_base + (
                    Int64(p0) * Int64(self.latent_dim) + Int64(col_w)
                ) * Int64(2)
                st_global_u32(r0_addr, pack_f32x2_to_bfloat2(a2_sc * d00, a2_sc * d01))
                st_global_u32(
                    r0_addr + Int64(16), pack_f32x2_to_bfloat2(a2_sc * d10, a2_sc * d11)
                )
                st_global_u32(
                    r0_addr + Int64(32), pack_f32x2_to_bfloat2(a2_sc * d20, a2_sc * d21)
                )
                st_global_u32(
                    r0_addr + Int64(48), pack_f32x2_to_bfloat2(a2_sc * d30, a2_sc * d31)
                )
            if (q + Int32(8)) < g_cnt:
                p1 = ld_shared_u32(s_pair + ((q + Int32(8)) << Int32(2))).to(Int32)
                r1_addr = fc2_base + (
                    Int64(p1) * Int64(self.latent_dim) + Int64(col_w)
                ) * Int64(2)
                st_global_u32(r1_addr, pack_f32x2_to_bfloat2(a2_sc * d02, a2_sc * d03))
                st_global_u32(
                    r1_addr + Int64(16), pack_f32x2_to_bfloat2(a2_sc * d12, a2_sc * d13)
                )
                st_global_u32(
                    r1_addr + Int64(32), pack_f32x2_to_bfloat2(a2_sc * d22, a2_sc * d23)
                )
                st_global_u32(
                    r1_addr + Int64(48), pack_f32x2_to_bfloat2(a2_sc * d32, a2_sc * d33)
                )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Unified Scratch Layout & Compiler Entrypoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Mistral5SparseRoutedScratchLayout:
    sync_bytes: int
    work_bytes: int
    total_bytes: int
    p1_flags_off: int
    router_logits_off: int
    topk_ids_off: int
    topk_weights_off: int
    latent_bf16_off: int
    latent_fp8_off: int
    latent_sf_off: int
    gate_partials_off: int
    down_partials_off: int
    group_expert_off: int
    group_offset_off: int
    group_count_off: int
    pair_ids_off: int
    tok_ids_off: int
    route_meta_off: int
    fc1_worklist_off: int
    inter_f16_off: int
    nz_mask_off: int
    fc2_routes_off: int


def compute_mistral5_sparse_routed_scratch_layout(
    *,
    max_tokens: int,
    latent_dim: int = 1536,
    inter_local: int = 1792,
    experts: int = 512,
    top_k: int = 10,
) -> Mistral5SparseRoutedScratchLayout:
    is_tiny = max_tokens <= _sparse_tiny_max_tokens(latent_dim)
    is_small_m = max_tokens <= GB202_SMALL_M_MAX_TOKENS
    max_group_rows = 8 if is_small_m else 16
    max_groups = max_possible_routed_groups(
        max_tokens, experts=experts, top_k=top_k, max_group_rows=max_group_rows
    )
    max_pairs = max_tokens * top_k
    m_tiles = (max_tokens + 7) // 8
    sk_gate = 4 if is_small_m else 2
    sk_down = 8 if is_small_m else 4
    n16_gate = experts // 16
    n32_down = latent_dim // 32
    n_flags = (
        (n16_gate + latent_dim // 16 + 16) if is_tiny else (n16_gate + n32_down + 16)
    )
    n_mask_words = inter_local // 32
    max_fc1_tasks = max_groups * (inter_local // 128)

    s = 0
    p1_flags_off = s
    s = align_up(s + n_flags * 128, 256)
    sync_bytes = max(256, s)

    w = 0
    router_logits_off = w
    w = align_up(w + max_tokens * experts * 4, 256)
    topk_ids_off = w
    w = align_up(w + max_pairs * 4, 256)
    topk_weights_off = w
    w = align_up(w + max_pairs * 4, 256)
    latent_bf16_off = w
    w = align_up(w + (max_tokens * latent_dim * 2 if is_tiny else 256), 256)
    latent_fp8_off = w
    w = align_up(w + (256 if is_tiny else max_tokens * latent_dim), 256)
    latent_sf_off = w
    w = align_up(w + (256 if is_tiny else max_tokens * (latent_dim // 32)), 256)
    gate_partials_off = w
    w = align_up(
        w
        + (
            (n16_gate + latent_dim // 16) * 4 * 128 * 4
            if is_tiny
            else n16_gate * sk_gate * m_tiles * 128 * 4
        ),
        256,
    )
    down_partials_off = w
    w = align_up(w + (256 if is_tiny else n32_down * sk_down * m_tiles * 256 * 4), 256)
    group_expert_off = w
    w = align_up(w + (256 if is_tiny else max_groups * 4), 256)
    group_offset_off = w
    w = align_up(w + (256 if is_tiny else max_groups * 4), 256)
    group_count_off = w
    w = align_up(w + (256 if is_tiny else max_groups * 4), 256)
    pair_ids_off = w
    w = align_up(w + (256 if is_tiny else max_pairs * 4), 256)
    tok_ids_off = w
    w = align_up(w + (256 if is_tiny else max_pairs * 4), 256)
    route_meta_off = w
    w = align_up(w + 256, 256)
    fc1_worklist_off = w
    w = align_up(w + (256 if is_tiny else max_fc1_tasks * 4), 256)
    inter_f16_off = w
    w = align_up(w + max_pairs * inter_local * 2, 256)
    nz_mask_off = w
    mask_rows = max_pairs if is_tiny else max_groups
    w = align_up(w + mask_rows * n_mask_words * 4, 256)
    fc2_routes_off = w
    w = align_up(w + (256 if is_tiny else max_pairs * latent_dim * 2), 256)
    work_bytes = align_up(w, 256)

    return Mistral5SparseRoutedScratchLayout(
        sync_bytes=sync_bytes,
        work_bytes=work_bytes,
        total_bytes=sync_bytes + work_bytes,
        p1_flags_off=p1_flags_off,
        router_logits_off=router_logits_off,
        topk_ids_off=topk_ids_off,
        topk_weights_off=topk_weights_off,
        latent_bf16_off=latent_bf16_off,
        latent_fp8_off=latent_fp8_off,
        latent_sf_off=latent_sf_off,
        gate_partials_off=gate_partials_off,
        down_partials_off=down_partials_off,
        group_expert_off=group_expert_off,
        group_offset_off=group_offset_off,
        group_count_off=group_count_off,
        pair_ids_off=pair_ids_off,
        tok_ids_off=tok_ids_off,
        route_meta_off=route_meta_off,
        fc1_worklist_off=fc1_worklist_off,
        inter_f16_off=inter_f16_off,
        nz_mask_off=nz_mask_off,
        fc2_routes_off=fc2_routes_off,
    )


class _CompiledMistral5SparseRoutedBundle:
    def __init__(
        self, *, is_tiny, layout, measured_bpsm, resolved_pack, w2_format, programs
    ):
        self.is_tiny = is_tiny
        self.layout = layout
        self.measured_blocks_per_sm = measured_bpsm
        self.weight_pack = resolved_pack
        self.w2_format = w2_format
        self.programs = programs


@program_cache(scope="preparation")
def _compile_mistral5_sparse_routed_cubin(
    device_index: int,
    hidden_size: int,
    latent_dim: int,
    inter_local: int,
    experts: int,
    top_k: int,
    max_tokens: int,
    w2_format: str,
    weight_pack: str,
    has_bias: bool,
    bias_is_bf16: bool,
    bias_in_logit_space: bool,
    ascending_tie_break: bool,
    active_mode: int,
    use_pdl: bool,
) -> _CompiledMistral5SparseRoutedBundle:
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    is_tiny = max_tokens <= _sparse_tiny_max_tokens(latent_dim)
    layout = compute_mistral5_sparse_routed_scratch_layout(
        max_tokens=max_tokens,
        latent_dim=latent_dim,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
    )

    def _p(dtype):
        return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16)

    k_topk = Mistral5TinyTopKKernel(
        experts=experts,
        top_k=top_k,
        has_bias=has_bias,
        bias_is_bf16=bias_is_bf16,
        bias_in_logit_space=bias_in_logit_space,
        ascending_tie_break=ascending_tie_break,
        active_mode=active_mode,
        use_pdl=use_pdl,
    )
    key_topk = (
        experts,
        top_k,
        has_bias,
        bias_is_bf16,
        bias_in_logit_space,
        ascending_tie_break,
        active_mode,
        use_pdl,
    )

    with torch.cuda.device(device_index):
        c_topk = b12x_compile(
            k_topk,
            _p(Float32),
            _p(Uint8),
            _p(Uint8),
            _p(Int32),
            _p(Float32),
            Int32(1),
            Float32(1.0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "decode.m5_routed_topk", 3, key_topk
            ),
            options="--opt-level 3 --ptxas-options=--maxrregcount=48",
        )
        if is_tiny:
            # Choose k_splits to saturate 188 SMs at M=1..4 while minimizing atomics at M=5..8
            nt128 = latent_dim // 128
            k_splits_fc2 = (
                2
                if (max_tokens <= 2 and nt128 >= 12)
                else (
                    4
                    if (max_tokens <= 2 and nt128 < 12)
                    else (2 if max_tokens <= 4 else 1)
                )
            )
            k_gd = Mistral5TinyGateDownKernel(
                hidden_size=hidden_size,
                latent_dim=latent_dim,
                experts=experts,
                max_tokens=max_tokens,
                use_pdl=use_pdl,
            )
            k_fc1 = Mistral5TinyFC1JaggedCsfKernel(
                latent_dim=latent_dim,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                max_tokens=max_tokens,
                weight_pack=resolved_pack,
                use_pdl=use_pdl,
            )
            k_fc2 = Mistral5TinyFC2SparseExM1Kernel(
                latent_dim=latent_dim,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                w2_format=w2_format,
                k_splits=k_splits_fc2,
                use_pdl=use_pdl,
            )
            c_gd = b12x_compile(
                k_gd,
                _p(BFloat16),
                _p(BFloat16),
                _p(BFloat16),
                _p(Float32),
                _p(BFloat16),
                _p(BFloat16),
                _p(Float32),
                _p(Int32),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_tiny_gd",
                    4,
                    (hidden_size, latent_dim, experts, max_tokens, use_pdl),
                ),
                options="--opt-level 3 --ptxas-options=--maxrregcount=48",
            )
            c_fc1 = b12x_compile(
                k_fc1,
                _p(BFloat16),
                _p(Uint32),
                _p(Uint8),
                _p(Float32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Uint8),
                _p(Uint32),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(1),
                Float32(16.0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_tiny_fc1_jagged",
                    2,
                    (
                        latent_dim,
                        inter_local,
                        experts,
                        top_k,
                        k_fc1.k_splits,
                        resolved_pack,
                        use_pdl,
                    ),
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k_fc1.max_rregcount}",
            )
            c_fc2 = b12x_compile(
                k_fc2,
                _p(Uint8),
                _p(Uint32),
                _p(Uint32),
                _p(Uint8),
                _p(Float32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Float32),
                _p(BFloat16),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_tiny_fc2_sparse",
                    2,
                    (
                        latent_dim,
                        inter_local,
                        experts,
                        top_k,
                        w2_format,
                        k_splits_fc2,
                        use_pdl,
                    ),
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k_fc2.max_rregcount}",
            )
            tag_compiled_w4a8_weight_pack(c_fc1, resolved_pack)
            measured = query_persistent_blocks_per_sm(
                c_fc2, threads=k_fc2.threads, dynamic_smem_bytes=0
            )
            progs = {"gd": c_gd, "topk": c_topk, "fc1": c_fc1, "fc2": c_fc2}
            bundle = _CompiledMistral5SparseRoutedBundle(
                is_tiny=True,
                layout=layout,
                measured_bpsm=measured,
                resolved_pack=resolved_pack,
                w2_format=w2_format,
                programs=progs,
            )
            return attach_programs(bundle, c_gd, c_topk, c_fc1, c_fc2)
        else:
            k_gd = Mistral5MidGateDownMxKernel(
                hidden_size=hidden_size,
                latent_dim=latent_dim,
                experts=experts,
                max_tokens=max_tokens,
                use_pdl=use_pdl,
            )
            k_dedup = Mistral5MidDedupJaggedWorklistKernel(
                experts=experts,
                top_k=top_k,
                max_tokens=max_tokens,
                use_pdl=use_pdl,
            )
            k_fc1 = Mistral5MidFC1JaggedCsfKernel(
                latent_dim=latent_dim,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                max_tokens=max_tokens,
                weight_pack=resolved_pack,
                use_pdl=use_pdl,
            )
            k_fc2 = Mistral5MidFC2SparseExM1Kernel(
                latent_dim=latent_dim,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                max_tokens=max_tokens,
                w2_format=w2_format,
                use_pdl=use_pdl,
            )
            k_red = Mistral5MidReduceLatentKernel(
                latent_dim=latent_dim,
                top_k=top_k,
                active_mode=active_mode,
                use_pdl=use_pdl,
            )
            c_gd = b12x_compile(
                k_gd,
                _p(BFloat16),
                _p(BFloat16),
                _p(BFloat16),
                _p(Float32),
                _p(Uint8),
                _p(Uint8),
                _p(Float32),
                _p(Float32),
                _p(Int32),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_mid_gd",
                    3,
                    (hidden_size, latent_dim, experts, max_tokens, use_pdl),
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k_gd.max_rregcount}",
            )
            c_dedup = b12x_compile(
                k_dedup,
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Uint32),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_mid_dedup_jagged",
                    3,
                    (experts, top_k, max_tokens, use_pdl),
                ),
                options="--opt-level 3 --ptxas-options=--maxrregcount=48",
            )
            c_fc1 = b12x_compile(
                k_fc1,
                _p(Uint8),
                _p(Uint8),
                _p(Uint32),
                _p(Uint8),
                _p(Float32),
                _p(Int32),
                _p(Int32),
                _p(Uint8),
                _p(Uint32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Uint32),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Float32(16.0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_mid_fc1_jagged",
                    1,
                    (
                        latent_dim,
                        inter_local,
                        experts,
                        top_k,
                        max_tokens,
                        resolved_pack,
                        use_pdl,
                    ),
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k_fc1.max_rregcount}",
            )
            c_fc2 = b12x_compile(
                k_fc2,
                _p(Uint8),
                _p(Uint32),
                _p(Uint32),
                _p(Uint8),
                _p(Float32),
                _p(Int32),
                _p(Int32),
                _p(BFloat16),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_mid_fc2_sparse",
                    2,
                    (
                        latent_dim,
                        inter_local,
                        experts,
                        top_k,
                        max_tokens,
                        w2_format,
                        use_pdl,
                    ),
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k_fc2.max_rregcount}",
            )
            c_red = b12x_compile(
                k_red,
                _p(BFloat16),
                _p(Int32),
                _p(Float32),
                _p(Uint8),
                _p(BFloat16),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_mid_red", 3, (latent_dim, top_k, active_mode, use_pdl)
                ),
                options="--opt-level 3 --ptxas-options=--maxrregcount=32",
            )
            tag_compiled_w4a8_weight_pack(c_fc1, resolved_pack)
            measured = query_persistent_blocks_per_sm(
                c_fc2, threads=k_fc2.threads, dynamic_smem_bytes=0
            )
            progs = {
                "gd": c_gd,
                "topk": c_topk,
                "dedup": c_dedup,
                "fc1": c_fc1,
                "fc2": c_fc2,
                "red": c_red,
            }
            bundle = _CompiledMistral5SparseRoutedBundle(
                is_tiny=False,
                layout=layout,
                measured_bpsm=measured,
                resolved_pack=resolved_pack,
                w2_format=w2_format,
                programs=progs,
            )
            return attach_programs(bundle, c_gd, c_topk, c_dedup, c_fc1, c_fc2, c_red)


@program_cache(scope="preparation")
def compile_mistral5_sparse_routed_local_decode(
    device_index: int,
    *,
    hidden_size: int = 5632,
    latent_dim: int = 1536,
    inter_local: int = 1792,
    experts: int = 512,
    top_k: int = 10,
    max_tokens: int = 16,
    w2_format: str = W2_COMPACT_E4M1,
    weight_pack: str = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    has_bias: bool = True,
    bias_is_bf16: bool = False,
    bias_in_logit_space: bool = True,
    ascending_tie_break: bool = True,
    active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
    use_pdl: bool = True,
):
    bundle = _compile_mistral5_sparse_routed_cubin(
        device_index=device_index,
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        max_tokens=max_tokens,
        w2_format=w2_format,
        weight_pack=weight_pack,
        has_bias=has_bias,
        bias_is_bf16=bias_is_bf16,
        bias_in_logit_space=bias_in_logit_space,
        ascending_tie_break=ascending_tie_break,
        active_mode=active_mode,
        use_pdl=use_pdl,
    )
    layout = bundle.layout
    progs = bundle.programs
    is_tiny = bundle.is_tiny
    dev = torch.device("cuda", device_index)
    active_sms = get_active_sm_count(dev)

    def _off(base_addr: int, off: int, dtype) -> cute.Pointer:
        return make_ptr(
            dtype, base_addr + off, cute.AddressSpace.gmem, assumed_align=16
        )

    def run(
        *,
        shortcut_in: torch.Tensor,
        gate_w: torch.Tensor,
        down_w: torch.Tensor,
        w1_rp: torch.Tensor,
        w1_csf: torch.Tensor,
        w1_csf_codes_off: int,
        w1_csf_pb_off: int,
        w1_csf_off_off: int,
        w1_csf_rec_off: int,
        alpha1: torch.Tensor,
        expert_n128_off: torch.Tensor,
        expert_k_live: torch.Tensor,
        expert_k_off: torch.Tensor,
        w2_t: torch.Tensor,
        w2_s_row: torch.Tensor,
        alpha2: torch.Tensor,
        out_latent: torch.Tensor,
        scratch: torch.Tensor,
        valid_or_pos: torch.Tensor | None = None,
        router_biases: torch.Tensor | None = None,
        work_scratch: torch.Tensor | None = None,
        routed_scale: float = 3.16,
        clamp_scale: float = 16.0,
        stream: int | None = None,
    ) -> None:
        rows = int(shortcut_in.shape[0])
        if rows < 1 or rows > max_tokens:
            raise ValueError(f"rows={rows} outside [1, {max_tokens}]")
        if (
            not shortcut_in.is_contiguous()
            or shortcut_in.dtype != torch.bfloat16
            or shortcut_in.ndim != 2
            or int(shortcut_in.shape[1]) != hidden_size
        ):
            raise ValueError(
                f"shortcut_in must be contiguous bfloat16 [rows, {hidden_size}], "
                f"got {shortcut_in.dtype} {tuple(shortcut_in.shape)}"
            )
        if (
            not gate_w.is_contiguous()
            or gate_w.dtype != torch.bfloat16
            or gate_w.ndim != 2
            or tuple(int(s) for s in gate_w.shape) != (experts, hidden_size)
        ):
            raise ValueError(
                f"gate_w must be contiguous bfloat16 ({experts}, {hidden_size})"
            )
        if (
            not down_w.is_contiguous()
            or down_w.dtype != torch.bfloat16
            or down_w.ndim != 2
            or tuple(int(s) for s in down_w.shape) != (latent_dim, hidden_size)
        ):
            raise ValueError(
                f"down_w must be contiguous bfloat16 ({latent_dim}, {hidden_size})"
            )
        if (
            not out_latent.is_contiguous()
            or out_latent.dtype != torch.bfloat16
            or out_latent.ndim != 2
            or int(out_latent.shape[0]) < rows
            or int(out_latent.shape[1]) != latent_dim
        ):
            raise ValueError(
                f"out_latent must be contiguous bfloat16 [>= {rows}, {latent_dim}]"
            )
        for _wname, _wt in (
            ("w1_rp", w1_rp),
            ("w1_csf", w1_csf),
            ("w2_t", w2_t),
            ("w2_s_row", w2_s_row),
        ):
            if not _wt.is_contiguous():
                raise ValueError(f"{_wname} must be contiguous")
        for _aname, _at in (("alpha1", alpha1), ("alpha2", alpha2)):
            if (
                not _at.is_contiguous()
                or _at.dtype != torch.float32
                or int(_at.numel()) < experts
            ):
                raise ValueError(
                    f"{_aname} must be contiguous float32 with >= {experts} elements"
                )
        for _iname, _it in (
            ("expert_n128_off", expert_n128_off),
            ("expert_k_live", expert_k_live),
            ("expert_k_off", expert_k_off),
        ):
            if (
                not _it.is_contiguous()
                or _it.dtype != torch.int32
                or int(_it.numel()) < experts
            ):
                raise ValueError(
                    f"{_iname} must be contiguous int32 with >= {experts} elements"
                )
        if has_bias:
            if router_biases is None:
                raise ValueError("router_biases is required when has_bias=True")
            exp_b_dtype = torch.bfloat16 if bias_is_bf16 else torch.float32
            if (
                not router_biases.is_contiguous()
                or router_biases.dtype != exp_b_dtype
                or int(router_biases.numel()) < experts
            ):
                raise ValueError(
                    f"router_biases must be contiguous {exp_b_dtype} with >= {experts} elements"
                )
        if active_mode != M5_ACTIVE_ALL:
            if valid_or_pos is None:
                raise ValueError(
                    "valid_or_pos is required when active_mode != M5_ACTIVE_ALL"
                )
            exp_v_dtype = (
                torch.int32
                if active_mode == M5_ACTIVE_VALID_TOKENS_I32
                else torch.int64
            )
            min_v_elems = rows if active_mode == M5_ACTIVE_POSITIONS_I64 else 1
            if (
                not valid_or_pos.is_contiguous()
                or valid_or_pos.dtype != exp_v_dtype
                or int(valid_or_pos.numel()) < min_v_elems
            ):
                raise ValueError(
                    f"valid_or_pos must be contiguous {exp_v_dtype} with >= {min_v_elems} elements"
                )
        scratch_bytes = int(scratch.numel()) * int(scratch.element_size())
        if work_scratch is None:
            if scratch_bytes < layout.total_bytes:
                raise ValueError(
                    f"scratch ({scratch_bytes} B) < {layout.total_bytes} B"
                )
            wb = int(scratch.data_ptr()) + int(layout.sync_bytes)
        else:
            if scratch_bytes < layout.sync_bytes:
                raise ValueError(
                    f"sync scratch ({scratch_bytes} B) < {layout.sync_bytes} B"
                )
            work_bytes = int(work_scratch.numel()) * int(work_scratch.element_size())
            if work_bytes < layout.work_bytes:
                raise ValueError(
                    f"work_scratch too small: {work_bytes} < {layout.work_bytes}"
                )
            wb = int(work_scratch.data_ptr())
        cu_stream = cuda_stream_from_int_or_current(stream)
        sb = int(scratch.data_ptr())

        def _p(t: torch.Tensor | None, dtype, align: int | None = 16) -> cute.Pointer:
            return make_ptr(
                dtype,
                sb if t is None else int(t.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=align,
            )

        logits_p = _off(wb, layout.router_logits_off, Float32)
        tids_p = _off(wb, layout.topk_ids_off, Int32)
        twts_p = _off(wb, layout.topk_weights_off, Float32)
        flags_p = _off(sb, layout.p1_flags_off, Int32)
        inter_p = _off(wb, layout.inter_f16_off, Uint8)
        nzm_p = _off(wb, layout.nz_mask_off, Uint32)

        if is_tiny:
            lat_bf16_p = _off(wb, layout.latent_bf16_off, BFloat16)
            run_compiled(
                progs["gd"],
                (
                    _p(shortcut_in, BFloat16),
                    _p(gate_w, BFloat16),
                    _p(down_w, BFloat16),
                    logits_p,
                    lat_bf16_p,
                    _p(out_latent, BFloat16),
                    _off(wb, layout.gate_partials_off, Float32),
                    flags_p,
                    Int32(rows),
                    cu_stream,
                ),
            )
            run_compiled(
                progs["topk"],
                (
                    logits_p,
                    _p(router_biases, Uint8, align=None),
                    _p(valid_or_pos, Uint8, align=None),
                    tids_p,
                    twts_p,
                    Int32(rows),
                    Float32(routed_scale),
                    cu_stream,
                ),
            )
            run_compiled(
                progs["fc1"],
                (
                    lat_bf16_p,
                    _p(w1_rp, Uint32),
                    _p(w1_csf, Uint8),
                    _p(alpha1, Float32, align=4),
                    _p(expert_n128_off, Int32, align=4),
                    _p(expert_k_live, Int32, align=4),
                    tids_p,
                    inter_p,
                    nzm_p,
                    Int64(w1_csf_codes_off),
                    Int64(w1_csf_pb_off),
                    Int64(w1_csf_off_off),
                    Int64(w1_csf_rec_off),
                    Int32(rows),
                    Float32(clamp_scale),
                    cu_stream,
                ),
            )
            run_compiled(
                progs["fc2"],
                (
                    inter_p,
                    nzm_p,
                    _p(w2_t, Uint32),
                    _p(w2_s_row, Uint8, align=1),
                    _p(alpha2, Float32, align=4),
                    _p(expert_k_live, Int32, align=4),
                    _p(expert_k_off, Int32, align=4),
                    tids_p,
                    twts_p,
                    _p(out_latent, BFloat16),
                    Int32(rows),
                    cu_stream,
                ),
            )
        else:
            lat_fp8_p = _off(wb, layout.latent_fp8_off, Uint8)
            lat_sf_p = _off(wb, layout.latent_sf_off, Uint8)
            ge_p = _off(wb, layout.group_expert_off, Int32)
            go_p = _off(wb, layout.group_offset_off, Int32)
            gc_p = _off(wb, layout.group_count_off, Int32)
            pi_p = _off(wb, layout.pair_ids_off, Int32)
            ti_p = _off(wb, layout.tok_ids_off, Int32)
            rm_p = _off(wb, layout.route_meta_off, Int32)
            wl_p = _off(wb, layout.fc1_worklist_off, Uint32)
            fc2_r_p = _off(wb, layout.fc2_routes_off, BFloat16)

            run_compiled(
                progs["gd"],
                (
                    _p(shortcut_in, BFloat16),
                    _p(gate_w, BFloat16),
                    _p(down_w, BFloat16),
                    logits_p,
                    lat_fp8_p,
                    lat_sf_p,
                    _off(wb, layout.gate_partials_off, Float32),
                    _off(wb, layout.down_partials_off, Float32),
                    flags_p,
                    Int32(rows),
                    cu_stream,
                ),
            )
            run_compiled(
                progs["topk"],
                (
                    logits_p,
                    _p(router_biases, Uint8, align=None),
                    _p(valid_or_pos, Uint8, align=None),
                    tids_p,
                    twts_p,
                    Int32(rows),
                    Float32(routed_scale),
                    cu_stream,
                ),
            )
            run_compiled(
                progs["dedup"],
                (
                    tids_p,
                    _p(expert_n128_off, Int32, align=4),
                    ge_p,
                    go_p,
                    gc_p,
                    pi_p,
                    ti_p,
                    rm_p,
                    wl_p,
                    Int32(rows),
                    cu_stream,
                ),
            )
            run_compiled(
                progs["fc1"],
                (
                    lat_fp8_p,
                    lat_sf_p,
                    _p(w1_rp, Uint32),
                    _p(w1_csf, Uint8),
                    _p(alpha1, Float32, align=4),
                    _p(expert_n128_off, Int32, align=4),
                    _p(expert_k_live, Int32, align=4),
                    inter_p,
                    nzm_p,
                    ge_p,
                    go_p,
                    gc_p,
                    pi_p,
                    ti_p,
                    rm_p,
                    wl_p,
                    Int64(w1_csf_codes_off),
                    Int64(w1_csf_pb_off),
                    Int64(w1_csf_off_off),
                    Int64(w1_csf_rec_off),
                    Float32(clamp_scale),
                    cu_stream,
                ),
            )
            run_compiled(
                progs["fc2"],
                (
                    inter_p,
                    nzm_p,
                    _p(w2_t, Uint32),
                    _p(w2_s_row, Uint8, align=1),
                    _p(alpha2, Float32, align=4),
                    _p(expert_k_live, Int32, align=4),
                    _p(expert_k_off, Int32, align=4),
                    fc2_r_p,
                    ge_p,
                    go_p,
                    gc_p,
                    pi_p,
                    rm_p,
                    cu_stream,
                ),
            )
            run_compiled(
                progs["red"],
                (
                    fc2_r_p,
                    tids_p,
                    twts_p,
                    _p(valid_or_pos, Uint8, align=None),
                    _p(out_latent, BFloat16),
                    Int32(rows),
                    cu_stream,
                ),
            )

    run.layout = layout
    run.is_tiny = is_tiny
    run.measured_blocks_per_sm = bundle.measured_blocks_per_sm
    run.active_sms = active_sms
    run.weight_pack = bundle.weight_pack
    run.w2_format = bundle.w2_format
    tag_compiled_w4a8_weight_pack(run, bundle.weight_pack)
    return attach_programs(run, *progs.values())
