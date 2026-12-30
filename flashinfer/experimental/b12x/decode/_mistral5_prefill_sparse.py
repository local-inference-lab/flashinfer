"""Zero-grid-barrier Pure-CuTeDSL Compact-Sparse MoE Prefill kernels (M = 129..8192) for Mistral 5.

Consumes the EXACT SAME single VRAM weight copy (``Mistral5CompactMoEWeights``: jagged N128
MXFP4+CSF W1 + contiguous K-major 6-bit E4M1 / 5-bit E3M1 W2_T with per-row UE8M0 S_row) as the
decode kernels — zero dual weight copies, zero FP8 bloat, zero offline conversion!

Pipeline (100% CUDA-graph safe, zero host syncs, zero `.cu`/`.so`, M128 x N128, 256 thr, 2 CTAs/SM):
  1. ``Mistral5PrefillQuantZeroKernel``: BF16 latent -> MXFP8 (fp8 + ue8m0) + zero out_latent + zero expert_cnt.
  2. ``Mistral5PrefillHistKernel``: per-expert route histogram over P = rows * top_k pairs.
  3. ``Mistral5PrefillBucketBuildKernel``: 1-CTA O(E) parallel prefix sum -> M128 expert buckets (1 bucket/expert
     at dual-microbatch M=4096) + exact N128 jagged FC1 worklist.
  4. ``Mistral5PrefillScatterPairsKernel``: scatters (tok_id, weight) into contiguous expert-sorted slots.
  5. ``Mistral5PrefillFC1JaggedCsfKernel``: 256-thr (8-warp = 2 warp_m x 4 warp_n) M128 x N128 x K64
     double-buffered W4A8 QMMA (29.0 KiB -> 2 CTAs/SM!) with cp.async A + contiguous 4 KiB cp.async W1
     + flat N128 inline 1-bit CSF + fused clamped_relu2 -> MXFP8 intermediate!
  6. ``Mistral5PrefillFC2CompactExM1Kernel``: 256-thr (8-warp = 2 warp_m x 4 warp_n) M128 x N128 x K64
     double-buffered mxfp8_mma_m16n8k32_f32_e4m3 (40.5 KiB -> 2 CTAs/SM!) with 64-row/CTA coalesced N128
     E4M1/E3M1 MLP + half-block sparsity skip + constant S_row + coalesced 128-bit ``red_add_global_v4_bf16x2``!
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    ld_shared_u32,
    red_add_global_v4_bf16x2,
    st_shared_u32,
)
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_l2hint,
    create_l2_evict_first_policy,
    create_l2_evict_normal_policy,
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_cg_i32,
    ld_global_cg_u32,
    ld_global_nc_f32,
    ld_global_nc_u8,
    ld_global_nc_u64,
    ld_global_nc_v4_u32,
    ld_global_u8,
    ld_global_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import (
    e2m1x8_to_qmma_e2m1x8,
    e2m1x8_to_qmma_e2m1x8_presplit,
    mxfp8_mma_m16n8k32_f32_e2m1_e4m3,
    mxfp8_mma_m16n8k32_f32_e4m3,
)
from b12x._lib.intrinsics.packed import byte_perm, pack_f32x2_to_bfloat2
from b12x._lib.program_cache import program_cache
from b12x._lib.quant.csf_blocks import (
    HEADER_BYTES as CSF_HEADER_BYTES,
    _l2_evict_first_policy,
)
from b12x._lib.scratch_layout import align_up
from b12x._lib.utils.device import cuda_stream_from_int_or_current, current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import unpack_bf16x2
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    normalize_w4a8_weight_pack,
    tag_compiled_w4a8_weight_pack,
)

from ._mistral5_compact import W2_COMPACT_E3M1, W2_COMPACT_E4M1
from ._mistral5_moe import _clamped_relu2_accurate
from ._mistral5_routed_sparse import (
    _csf_dyn_n128_bounds_nc,
    _transpose_4x4_bytes,
    _warp_load_w2_n128_raw,
    _warp_unpack_w2_n128_raw,
)
from ._w4a8_layer import (
    _csf_direct_finish_pair32,
    _csf_load_cword_pair32,
    _csf_prefetch_exc0,
    _flat,
)
from ._wo_router import _store_mxfp8_n32_4lane


@dsl_user_op
def _st_global_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _warp_or_u32(val: Uint32) -> Uint32:
    v = val
    v = v | Uint32(cute.arch.shuffle_sync_bfly(v, offset=16))
    v = v | Uint32(cute.arch.shuffle_sync_bfly(v, offset=8))
    v = v | Uint32(cute.arch.shuffle_sync_bfly(v, offset=4))
    v = v | Uint32(cute.arch.shuffle_sync_bfly(v, offset=2))
    v = v | Uint32(cute.arch.shuffle_sync_bfly(v, offset=1))
    return v


def max_prefill_m128_tiles(
    max_tokens: int, *, experts: int = 512, top_k: int = 10
) -> int:
    """Exact upper bound on number of M128 expert buckets for up to ``max_tokens``."""
    p = int(max_tokens) * int(top_k)
    e = int(experts)
    return min(p, e) + p // 128


max_prefill_m256_tiles = max_prefill_m128_tiles


# ---------------------------------------------------------------------------
# Stage 1: Quantize latent BF16 -> MXFP8 + Zero out_latent + Zero expert_cnt
# ---------------------------------------------------------------------------


class Mistral5PrefillQuantZeroKernel:
    """Fused BF16 latent -> MXFP8 quantizer + out_latent zeroer + expert_cnt zeroer."""

    def __init__(self, *, latent_dim: int = 1536, experts: int = 512) -> None:
        self.latent_dim = int(latent_dim)
        self.experts = int(experts)
        self.n32_blocks = self.latent_dim // 32
        self.threads = 128
        self.n_v4_out = self.latent_dim // 8

    @cute.jit
    def __call__(
        self,
        latent_bf16: cute.Pointer,
        latent_fp8: cute.Pointer,
        latent_sf: cute.Pointer,
        out_latent: cute.Pointer,
        expert_cnt: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            latent_bf16, latent_fp8, latent_sf, out_latent, expert_cnt, rows
        ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        latent_bf16: cute.Pointer,
        latent_fp8: cute.Pointer,
        latent_sf: cute.Pointer,
        out_latent: cute.Pointer,
        expert_cnt: cute.Pointer,
        rows: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        row = Int32(bidx)

        if row == Int32(0):
            ec_base = Int64(expert_cnt.toint())
            i = tid
            while i < Int32(self.experts):
                st_global_u32(ec_base + Int64(i) * Int64(4), Uint32(0))
                i += Int32(self.threads)

        out_row = Int64(out_latent.toint()) + Int64(row) * Int64(self.latent_dim * 2)
        z_i = tid
        while z_i < Int32(self.n_v4_out):
            st_global_v4_u32(
                out_row + Int64(z_i) * Int64(16),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )
            z_i += Int32(self.threads)

        blk_id = tid >> Int32(2)
        q4 = tid & Int32(3)
        x_row = Int64(latent_bf16.toint()) + Int64(row) * Int64(self.latent_dim * 2)
        fp8_base = Int64(latent_fp8.toint())
        sf_base = Int64(latent_sf.toint())
        while blk_id < Int32(self.n32_blocks):
            col32 = blk_id * Int32(32)
            b0, b1, b2, b3 = ld_global_nc_v4_u32(
                x_row + Int64(col32 + q4 * Int32(8)) * Int64(2)
            )
            f0, f1 = unpack_bf16x2(b0)
            f2, f3 = unpack_bf16x2(b1)
            f4, f5 = unpack_bf16x2(b2)
            f6, f7 = unpack_bf16x2(b3)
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
                row,
                rows,
                self.latent_dim,
                col32,
                q4,
            )
            blk_id += Int32(self.threads // 4)


# ---------------------------------------------------------------------------
# Stage 2: Route Histogram + Parallel M128 Bucket/N128 Worklist Build + Scatter
# ---------------------------------------------------------------------------


class Mistral5PrefillHistKernel:
    """Count occurrences per expert across P = rows * top_k pairs."""

    def __init__(self, *, experts: int = 512, top_k: int = 10) -> None:
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Pointer,
        expert_cnt: cute.Pointer,
        total_pairs: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (total_pairs + Int32(self.threads - 1)) // Int32(self.threads)
        self.kernel(topk_ids, expert_cnt, total_pairs).launch(
            grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, topk_ids: cute.Pointer, expert_cnt: cute.Pointer, total_pairs: Int32
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        p = Int32(bidx) * Int32(self.threads) + Int32(tidx)
        if p < total_pairs:
            eid = ld_global_cg_i32(Int64(topk_ids.toint()) + Int64(p) * Int64(4))
            if eid >= Int32(0) and eid < Int32(self.experts):
                atomic_add_global_i32(
                    Int64(expert_cnt.toint()) + Int64(eid) * Int64(4), Int32(1)
                )


@cute.jit
def _warp_scan_i32(val: Int32, lane: Int32) -> Int32:
    s = val
    v = Int32(cute.arch.shuffle_sync_up(s, offset=1))
    if lane >= Int32(1):
        s = s + v
    v = Int32(cute.arch.shuffle_sync_up(s, offset=2))
    if lane >= Int32(2):
        s = s + v
    v = Int32(cute.arch.shuffle_sync_up(s, offset=4))
    if lane >= Int32(4):
        s = s + v
    v = Int32(cute.arch.shuffle_sync_up(s, offset=8))
    if lane >= Int32(8):
        s = s + v
    v = Int32(cute.arch.shuffle_sync_up(s, offset=16))
    if lane >= Int32(16):
        s = s + v
    return s


class Mistral5PrefillBucketBuildKernel:
    """1-CTA 512-thr parallel warp-scan M128 bucket + exact jagged N128 FC1 worklist builder (~4 us!)."""

    def __init__(self, *, experts: int = 512) -> None:
        self.experts = int(experts)
        if self.experts <= 0 or self.experts > 512:
            raise ValueError(
                f"Mistral5PrefillBucketBuildKernel requires 1 <= experts <= 512, got {self.experts}"
            )
        self.threads = 512
        self.smem_words = 128

    @cute.jit
    def __call__(
        self,
        expert_cnt: cute.Pointer,
        expert_k_live: cute.Pointer,
        expert_write_cur: cute.Pointer,
        tile_expert: cute.Pointer,
        tile_start: cute.Pointer,
        tile_rows: cute.Pointer,
        fc1_worklist: cute.Pointer,
        prefill_meta: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            expert_cnt,
            expert_k_live,
            expert_write_cur,
            tile_expert,
            tile_start,
            tile_rows,
            fc1_worklist,
            prefill_meta,
        ).launch(grid=(1, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        expert_cnt: cute.Pointer,
        expert_k_live: cute.Pointer,
        expert_write_cur: cute.Pointer,
        tile_expert: cute.Pointer,
        tile_start: cute.Pointer,
        tile_rows: cute.Pointer,
        fc1_worklist: cute.Pointer,
        prefill_meta: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class FastBucketStorage:
            words: cute.struct.Align[cute.struct.MemRange[Int32, self.smem_words], 256]

        storage = smem.allocate(FastBucketStorage)
        base_s = shared_ptr_to_u32(storage.words.data_ptr())
        s_wp = cute.make_tensor(
            cute.make_ptr(Int32, base_s, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((16,)),
        )
        s_wt = cute.make_tensor(
            cute.make_ptr(
                Int32, base_s + Int32(64), cute.AddressSpace.smem, assumed_align=16
            ),
            cute.make_layout((16,)),
        )
        s_ww = cute.make_tensor(
            cute.make_ptr(
                Int32, base_s + Int32(128), cute.AddressSpace.smem, assumed_align=16
            ),
            cute.make_layout((16,)),
        )

        c = Int32(0)
        n128_tiles_e = Int32(0)
        if tid < Int32(self.experts):
            c = ld_global_u32(Int64(expert_cnt.toint()) + Int64(tid) * Int64(4)).to(
                Int32
            )
            kl = ld_global_cg_i32(Int64(expert_k_live.toint()) + Int64(tid) * Int64(4))
            n128_tiles_e = (kl + Int32(127)) >> Int32(7)
        nt = (c + Int32(127)) >> Int32(7)
        wl_c = nt * n128_tiles_e

        p_in = _warp_scan_i32(c, lane)
        t_in = _warp_scan_i32(nt, lane)
        w_in = _warp_scan_i32(wl_c, lane)
        if lane == Int32(31):
            s_wp[warp] = p_in
            s_wt[warp] = t_in
            s_ww[warp] = w_in
        cute.arch.sync_threads()

        if warp == Int32(0):
            vp = s_wp[lane] if lane < Int32(16) else Int32(0)
            vt = s_wt[lane] if lane < Int32(16) else Int32(0)
            vw = s_ww[lane] if lane < Int32(16) else Int32(0)
            sp = _warp_scan_i32(vp, lane)
            st_v = _warp_scan_i32(vt, lane)
            sw = _warp_scan_i32(vw, lane)
            if lane < Int32(16):
                s_wp[lane] = sp - vp
                s_wt[lane] = st_v - vt
                s_ww[lane] = sw - vw
            if lane == Int32(15):
                meta_b = Int64(prefill_meta.toint())
                st_global_u32(meta_b, st_v.to(Uint32))
                st_global_u32(meta_b + Int64(4), sw.to(Uint32))
        cute.arch.sync_threads()

        if tid < Int32(self.experts):
            p0 = s_wp[warp] + p_in - c
            t0 = s_wt[warp] + t_in - nt
            wl0 = s_ww[warp] + w_in - wl_c
            st_global_u32(
                Int64(expert_write_cur.toint()) + Int64(tid) * Int64(4), p0.to(Uint32)
            )
            if c > Int32(0):
                te_b = Int64(tile_expert.toint())
                ts_b = Int64(tile_start.toint())
                tr_b = Int64(tile_rows.toint())
                wl_b = Int64(fc1_worklist.toint())
                ti = Int32(0)
                while ti < nt:
                    mt = t0 + ti
                    r_start = p0 + ti * Int32(128)
                    r_cnt = cutlass.min(Int32(128), c - ti * Int32(128))
                    st_global_u32(te_b + Int64(mt) * Int64(4), tid.to(Uint32))
                    st_global_u32(ts_b + Int64(mt) * Int64(4), r_start.to(Uint32))
                    st_global_u32(tr_b + Int64(mt) * Int64(4), r_cnt.to(Uint32))
                    wl_cur = wl0 + ti * n128_tiles_e
                    n_i = Int32(0)
                    while n_i < n128_tiles_e:
                        st_global_u32(
                            wl_b + Int64(wl_cur + n_i) * Int64(4),
                            ((mt << Int32(8)) | n_i).to(Uint32),
                        )
                        n_i += Int32(1)
                    ti += Int32(1)


class Mistral5PrefillScatterPairsKernel:
    """Scatter (tok_id, weight) into contiguous expert-sorted slots."""

    def __init__(self, *, experts: int = 512, top_k: int = 10) -> None:
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        expert_write_cur: cute.Pointer,
        sorted_tok: cute.Pointer,
        sorted_wt: cute.Pointer,
        total_pairs: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (total_pairs + Int32(self.threads - 1)) // Int32(self.threads)
        self.kernel(
            topk_ids, topk_weights, expert_write_cur, sorted_tok, sorted_wt, total_pairs
        ).launch(grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        expert_write_cur: cute.Pointer,
        sorted_tok: cute.Pointer,
        sorted_wt: cute.Pointer,
        total_pairs: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        p = Int32(bidx) * Int32(self.threads) + Int32(tidx)
        if p < total_pairs:
            eid = ld_global_cg_i32(Int64(topk_ids.toint()) + Int64(p) * Int64(4))
            if eid >= Int32(0) and eid < Int32(self.experts):
                pos = atomic_add_global_i32(
                    Int64(expert_write_cur.toint()) + Int64(eid) * Int64(4), Int32(1)
                )
                tok = p // Int32(self.top_k)
                wt = ld_global_cg_f32(Int64(topk_weights.toint()) + Int64(p) * Int64(4))
                st_global_u32(
                    Int64(sorted_tok.toint()) + Int64(pos) * Int64(4), tok.to(Uint32)
                )
                _st_global_f32(Int64(sorted_wt.toint()) + Int64(pos) * Int64(4), wt)


# ---------------------------------------------------------------------------
# Stage 3: M128 x N128 x K64 Double-Buffered Jagged W1 CSF Prefill FC1 (256 thr, 2 CTAs/SM!)
# ---------------------------------------------------------------------------


class Mistral5PrefillFC1JaggedCsfKernel:
    """256-thr (8-warp = 2 warp_m x 4 warp_n) M128 x N128 x K64 Jagged W1 QMMA Prefill FC1!

    - Full N128 tile (1x CSF loads, 1x A loads, 1x contiguous 4 KiB cp.async W1 load across all 256 threads!).
    - Double-buffered K64 SMEM = 29.0 KiB -> guaranteed 2 CTAs/SM (16 warps/SM, zero barrier stalls!).
    - Exact 64 FP32 accumulators/warp (<=128 regs/thr -> 0 spills!).
    """

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        inter_local: int = 1792,
        experts: int = 512,
        top_k: int = 10,
        max_tokens: int = 8192,
        weight_pack: str = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.inter_local = int(inter_local)
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.max_tokens = int(max_tokens)
        self.weight_pack = normalize_w4a8_weight_pack(weight_pack)
        self.canonical_presplit = (
            self.weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        )

        self.num_warps = 8
        self.threads = 256
        self.k_slices = self.latent_dim // 128
        self.k64_slices = self.latent_dim // 64
        self.csf_code_bytes = 128 * (self.latent_dim // 32) // 8
        self.csf_prefixes = self.k_slices + 1

        # Double-buffered M128 x N128 x K64 stage:
        #   s_a:   128 x 80 B (64 B + 16 B pad -> 16B-aligned, 20 u32 -> 0 bank conflicts!) = 10,240 B
        #   s_sfa: 128 x 4 B = 512 B
        #   s_w1:  4,096 B (2 x k32 x N128 contiguous slice = 256 thr x 16 B!)
        # Per stage = 14,848 B -> 2 stages = 29,696 B (29.0 KiB -> 2 CTAs/SM = 58.0 KiB < 99 KiB!)
        self.a_stride_b = 80
        self.st_a_off = 0
        self.st_sfa_off = 128 * self.a_stride_b  # 10,240
        self.st_w1_off = self.st_sfa_off + 512  # 10,752
        self.stage_bytes = align_up(self.st_w1_off + 4096, 256)  # 14,848
        self.smem_bytes = 2 * self.stage_bytes  # 29,696 B
        self.smem_words = self.smem_bytes // 4
        self.max_rregcount = 128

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
        tile_expert: cute.Pointer,
        tile_start: cute.Pointer,
        tile_rows: cute.Pointer,
        sorted_tok: cute.Pointer,
        fc1_worklist: cute.Pointer,
        prefill_meta: cute.Pointer,
        inter_fp8: cute.Pointer,
        inter_sf: cute.Pointer,
        tile_k_nz_mask: cute.Pointer,
        csf_codes_off: Int64,
        csf_pb_off: Int64,
        csf_off_off: Int64,
        csf_rec_off: Int64,
        clamp_scale: Float32,
        grid_ctas: Int32,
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
            tile_expert,
            tile_start,
            tile_rows,
            sorted_tok,
            fc1_worklist,
            prefill_meta,
            inter_fp8,
            inter_sf,
            tile_k_nz_mask,
            csf_codes_off,
            csf_pb_off,
            csf_off_off,
            csf_rec_off,
            clamp_scale,
        ).launch(grid=(grid_ctas, 1, 1), block=(self.threads, 1, 1), stream=stream)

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
        tile_expert: cute.Pointer,
        tile_start: cute.Pointer,
        tile_rows: cute.Pointer,
        sorted_tok: cute.Pointer,
        fc1_worklist: cute.Pointer,
        prefill_meta: cute.Pointer,
        inter_fp8: cute.Pointer,
        inter_sf: cute.Pointer,
        tile_k_nz_mask: cute.Pointer,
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

        total_tasks = ld_global_cg_i32(Int64(prefill_meta.toint()) + Int64(4))
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class PrefillFC1M128N128Storage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(PrefillFC1M128N128Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        if cta < total_tasks:
            entry = ld_global_cg_u32(
                Int64(fc1_worklist.toint()) + Int64(cta) * Int64(4)
            )
            mt = (entry >> Uint32(8)).to(Int32)
            n128_local = (entry & Uint32(0xFF)).to(Int32)

            expert = ld_global_cg_i32(Int64(tile_expert.toint()) + Int64(mt) * Int64(4))
            m_start = ld_global_cg_i32(Int64(tile_start.toint()) + Int64(mt) * Int64(4))
            m_cnt = ld_global_cg_i32(Int64(tile_rows.toint()) + Int64(mt) * Int64(4))
            virt_tile = (
                ld_global_cg_i32(
                    Int64(expert_n128_off.toint()) + Int64(expert) * Int64(4)
                )
                + n128_local
            )
            k_live = ld_global_cg_i32(
                Int64(expert_k_live.toint()) + Int64(expert) * Int64(4)
            )

            warp = tid >> Int32(5)
            lane = tid & Int32(31)
            q = lane >> Int32(2)
            c = lane & Int32(3)
            warp_m = warp >> Int32(2)  # 0..1 (interleaved: mi*16 + warp_m*8!)
            warp_n = warp & Int32(3)  # 0..3 (32 N-cols = 2 x N16 each -> N128 total!)

            l2_pol_w = create_l2_evict_first_policy()
            l2_pol_a = create_l2_evict_normal_policy()
            l2_pol_csf = _l2_evict_first_policy()

            # 256 threads load 128 rows x 64 B of A (2 threads/row, 32 B = 2 x cp.async16 each)!
            a_row = tid >> Int32(1)
            a_half = tid & Int32(1)
            a_valid = a_row < m_cnt
            a_tok = (
                ld_global_cg_i32(
                    Int64(sorted_tok.toint()) + Int64(m_start + a_row) * Int64(4)
                )
                if a_valid
                else Int32(0)
            )
            a_g_base = (
                Int64(latent_fp8.toint())
                + Int64(a_tok) * Int64(self.latent_dim)
                + Int64(a_half * Int32(32))
            )
            sf_g_base = Int64(latent_sf.toint()) + Int64(a_tok) * Int64(
                self.latent_dim // 32
            )
            a_s_off = a_row * Int32(self.a_stride_b) + a_half * Int32(32)

            # All 256 threads load 4,096 B of W1 (1 contiguous cp.async16/thr, zero divergence!)
            w1_rp_t = _flat(
                cute.make_ptr(
                    Uint32, w1_rp.toint(), cute.AddressSpace.gmem, assumed_align=16
                )
            )
            tile0 = Int64(virt_tile) * Int64(self.k_slices)
            w_ld_off = tid * Int32(16)
            w_s_read_off = (warp_n * Int32(128) + lane * Int32(4)) * Int32(4)

            # Prologue: stage k64_cur = 0 into stage 0
            if a_valid:
                cp_async4_shared_global_l2hint(smem_base + a_s_off, a_g_base, l2_pol_a)
                cp_async4_shared_global_l2hint(
                    smem_base + a_s_off + Int32(16), a_g_base + Int64(16), l2_pol_a
                )
                if a_half == Int32(0):
                    st_shared_u32(
                        smem_base + Int32(self.st_sfa_off) + a_row * Int32(4),
                        ld_global_cg_u32(sf_g_base),
                    )
            else:
                st1_b = smem_base + Int32(self.stage_bytes)
                st_shared_v4_u32(
                    smem_base + a_s_off, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                )
                st_shared_v4_u32(
                    smem_base + a_s_off + Int32(16),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                st_shared_v4_u32(
                    st1_b + a_s_off, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                )
                st_shared_v4_u32(
                    st1_b + a_s_off + Int32(16),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                if a_half == Int32(0):
                    st_shared_u32(
                        smem_base + Int32(self.st_sfa_off) + a_row * Int32(4), Uint32(0)
                    )
                    st_shared_u32(
                        st1_b + Int32(self.st_sfa_off) + a_row * Int32(4), Uint32(0)
                    )
            w_g0 = get_ptr_as_int64(w1_rp_t, tile0 * Int64(2048)) + Int64(w_ld_off)
            cp_async4_shared_global_l2hint(
                smem_base + Int32(self.st_w1_off) + w_ld_off, w_g0, l2_pol_w
            )
            cute.arch.cp_async_commit_group()

            csf_r0 = warp_n * Int32(32) + (lane & Int32(1)) * Int32(8) + q
            warp_row_lo = warp_n * Int32(32)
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
                csf_base + csf_codes_off + Int64(virt_tile) * Int64(self.csf_code_bytes)
            )
            f_lo, e_lo = Uint32(0), Uint32(0)
            if lane < Int32(self.k_slices):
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
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # 8 x M8 chunks x 2 N16 = 64 FP32 accumulators per warp!
            acc = cute.make_rmem_tensor(cute.make_layout((8, 2, 4)), Float32)
            for mi in cutlass.range_constexpr(8):
                for ni in cutlass.range_constexpr(2):
                    for vi in cutlass.range_constexpr(4):
                        acc[mi, ni, vi] = Float32(0.0)

            sfb0, sfb1 = Uint32(0), Uint32(0)
            for k64_cur in cutlass.range_constexpr(self.k64_slices):
                k_half = k64_cur & 1
                st_cur = smem_base + Int32(k_half * self.stage_bytes)
                st_nxt = smem_base + Int32((1 - k_half) * self.stage_bytes)

                # 1. Immediately issue cp.async for next K64 stage (A + full 4 KiB W1)!
                if const_expr(k64_cur + 1 < self.k64_slices):
                    k64_nxt = k64_cur + 1
                    ks_nxt = k64_nxt >> 1
                    kh_nxt = k64_nxt & 1
                    if a_valid:
                        ng = a_g_base + Int64(k64_nxt * 64)
                        cp_async4_shared_global_l2hint(st_nxt + a_s_off, ng, l2_pol_a)
                        cp_async4_shared_global_l2hint(
                            st_nxt + a_s_off + Int32(16), ng + Int64(16), l2_pol_a
                        )
                        if a_half == Int32(0):
                            st_shared_u32(
                                st_nxt + Int32(self.st_sfa_off) + a_row * Int32(4),
                                ld_global_cg_u32(sf_g_base + Int64(ks_nxt * 4)),
                            )
                    w_gn = get_ptr_as_int64(
                        w1_rp_t, (tile0 + Int64(ks_nxt)) * Int64(2048)
                    ) + Int64(kh_nxt * 4096 + w_ld_off)
                    cp_async4_shared_global_l2hint(
                        st_nxt + Int32(self.st_w1_off) + w_ld_off, w_gn, l2_pol_w
                    )
                    cute.arch.cp_async_commit_group()

                # 2. Decode CSF once per K128 (on k_half == 0) & prefetch next K128 CSF!
                if const_expr(k_half == 0):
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
                    if const_expr((k64_cur >> 1) + 1 < self.k_slices):
                        k_nxt_i = Int32((k64_cur >> 1) + 1)
                        f_cur = Uint32(cute.arch.shuffle_sync(f_lo, k_nxt_i))
                        e_cur = Uint32(cute.arch.shuffle_sync(e_lo, k_nxt_i))
                        cw0, cw1 = _csf_load_cword_pair32(
                            codes_grp,
                            k_nxt_i,
                            Int32(128),
                            csf_r0,
                            is_tail_nc2=False,
                            rows_div_128=True,
                        )
                        p0_cur, v0_cur = _csf_prefetch_exc0(
                            src_rec_base, vo_base, f_cur, e_cur, lane
                        )

                # 3. Execute 2 x k32 sub-slices (only 8 unpack regs live at once -> 0 spills!)
                s_w1_c = st_cur + Int32(self.st_w1_off)
                sfa_base_c = st_cur + Int32(self.st_sfa_off)
                for k32_sub in cutlass.range_constexpr(2):
                    bid = k_half * 2 + k32_sub
                    w0, w1, w2, w3 = ld_shared_v4_u32(
                        s_w1_c + Int32(k32_sub * 2048) + w_s_read_off
                    )
                    if const_expr(self.canonical_presplit):
                        u00, u02 = e2m1x8_to_qmma_e2m1x8_presplit(w0)
                        u01, u03 = e2m1x8_to_qmma_e2m1x8_presplit(w1)
                        u10, u12 = e2m1x8_to_qmma_e2m1x8_presplit(w2)
                        u11, u13 = e2m1x8_to_qmma_e2m1x8_presplit(w3)
                    else:
                        u00, u02 = e2m1x8_to_qmma_e2m1x8(w0)
                        u01, u03 = e2m1x8_to_qmma_e2m1x8(w1)
                        u10, u12 = e2m1x8_to_qmma_e2m1x8(w2)
                        u11, u13 = e2m1x8_to_qmma_e2m1x8(w3)
                    for mi in cutlass.range_constexpr(8):
                        m_base = Int32(mi * 16) + warp_m * Int32(8)
                        if m_base < m_cnt:
                            row_m = m_base + q
                            asc_m = ld_shared_u32(sfa_base_c + row_m * Int32(4))
                            sr_k = (
                                st_cur
                                + row_m * Int32(self.a_stride_b)
                                + Int32(k32_sub * 32)
                            )
                            if const_expr(self.canonical_presplit):
                                ax0 = ld_shared_u32(sr_k + c * Int32(4))
                                ax2 = ld_shared_u32(sr_k + (c + Int32(4)) * Int32(4))
                            else:
                                ax0 = ld_shared_u32(sr_k + (c << Int32(3)))
                                ax2 = ld_shared_u32(sr_k + (c << Int32(3)) + Int32(4))
                            (
                                acc[mi, 0, 0],
                                acc[mi, 0, 1],
                                acc[mi, 0, 2],
                                acc[mi, 0, 3],
                            ) = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                acc[mi, 0, 0],
                                acc[mi, 0, 1],
                                acc[mi, 0, 2],
                                acc[mi, 0, 3],
                                u00,
                                u01,
                                u02,
                                u03,
                                ax0,
                                ax2,
                                sfb0,
                                asc_m,
                                bid_a=bid,
                                bid_b=bid,
                            )
                            (
                                acc[mi, 1, 0],
                                acc[mi, 1, 1],
                                acc[mi, 1, 2],
                                acc[mi, 1, 3],
                            ) = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                acc[mi, 1, 0],
                                acc[mi, 1, 1],
                                acc[mi, 1, 2],
                                acc[mi, 1, 3],
                                u10,
                                u11,
                                u12,
                                u13,
                                ax0,
                                ax2,
                                sfb1,
                                asc_m,
                                bid_a=bid,
                                bid_b=bid,
                            )

                if const_expr(k64_cur + 1 < self.k64_slices):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

            # ---- Epilogue: 8 interleaved M8 chunks across 2 warp_m -> MXFP8 inter! ----
            cute.arch.sync_threads()
            ep_smem = cute.make_tensor(
                cute.make_ptr(
                    Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                ),
                cute.make_layout((self.num_warps * 256,)),
            )
            a1_sc = ld_global_nc_f32(Int64(alpha1.toint()) + Int64(expert) * Int64(4))
            inv_clamp = Float32(1.0) / clamp_scale
            col_n32 = n128_local * Int32(128) + warp_n * Int32(32)
            wb = warp * Int32(256)
            r_lo = c * Int32(2)
            lr = lane >> Int32(2)
            q4 = lane & Int32(3)
            fp8_base = Int64(inter_fp8.toint())
            sf_base = Int64(inter_sf.toint())
            total_slots = Int32(self.max_tokens * self.top_k)
            nz_mask_warp = Uint32(0)

            for mi in cutlass.range_constexpr(8):
                m_base_w = Int32(mi * 16) + warp_m * Int32(8)
                if m_base_w < m_cnt:
                    ep_smem[wb + r_lo * Int32(32) + q] = acc[mi, 0, 0]
                    ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + q] = acc[mi, 0, 1]
                    ep_smem[wb + r_lo * Int32(32) + q + Int32(8)] = acc[mi, 0, 2]
                    ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + q + Int32(8)] = acc[
                        mi, 0, 3
                    ]
                    ep_smem[wb + r_lo * Int32(32) + q + Int32(16)] = acc[mi, 1, 0]
                    ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + q + Int32(16)] = acc[
                        mi, 1, 1
                    ]
                    ep_smem[wb + r_lo * Int32(32) + q + Int32(24)] = acc[mi, 1, 2]
                    ep_smem[wb + (r_lo + Int32(1)) * Int32(32) + q + Int32(24)] = acc[
                        mi, 1, 3
                    ]
                    cute.arch.sync_warp()

                    g_row = m_base_w + lr
                    valid_r = g_row < m_cnt
                    eb = wb + lr * Int32(32) + q4 * Int32(8)
                    c0 = col_n32 + q4 * Int32(8)
                    f0 = (
                        _clamped_relu2_accurate(
                            a1_sc * ep_smem[eb],
                            clamp_scale,
                            inv_clamp,
                            round_before_square=True,
                        )
                        if c0 < k_live
                        else Float32(0.0)
                    )
                    f1 = (
                        _clamped_relu2_accurate(
                            a1_sc * ep_smem[eb + Int32(1)],
                            clamp_scale,
                            inv_clamp,
                            round_before_square=True,
                        )
                        if (c0 + Int32(1)) < k_live
                        else Float32(0.0)
                    )
                    f2 = (
                        _clamped_relu2_accurate(
                            a1_sc * ep_smem[eb + Int32(2)],
                            clamp_scale,
                            inv_clamp,
                            round_before_square=True,
                        )
                        if (c0 + Int32(2)) < k_live
                        else Float32(0.0)
                    )
                    f3 = (
                        _clamped_relu2_accurate(
                            a1_sc * ep_smem[eb + Int32(3)],
                            clamp_scale,
                            inv_clamp,
                            round_before_square=True,
                        )
                        if (c0 + Int32(3)) < k_live
                        else Float32(0.0)
                    )
                    f4 = (
                        _clamped_relu2_accurate(
                            a1_sc * ep_smem[eb + Int32(4)],
                            clamp_scale,
                            inv_clamp,
                            round_before_square=True,
                        )
                        if (c0 + Int32(4)) < k_live
                        else Float32(0.0)
                    )
                    f5 = (
                        _clamped_relu2_accurate(
                            a1_sc * ep_smem[eb + Int32(5)],
                            clamp_scale,
                            inv_clamp,
                            round_before_square=True,
                        )
                        if (c0 + Int32(5)) < k_live
                        else Float32(0.0)
                    )
                    f6 = (
                        _clamped_relu2_accurate(
                            a1_sc * ep_smem[eb + Int32(6)],
                            clamp_scale,
                            inv_clamp,
                            round_before_square=True,
                        )
                        if (c0 + Int32(6)) < k_live
                        else Float32(0.0)
                    )
                    f7 = (
                        _clamped_relu2_accurate(
                            a1_sc * ep_smem[eb + Int32(7)],
                            clamp_scale,
                            inv_clamp,
                            round_before_square=True,
                        )
                        if (c0 + Int32(7)) < k_live
                        else Float32(0.0)
                    )
                    m8 = Uint32(0)
                    if valid_r:
                        if f0 > Float32(0.0):
                            m8 = m8 | Uint32(1)
                        if f1 > Float32(0.0):
                            m8 = m8 | Uint32(2)
                        if f2 > Float32(0.0):
                            m8 = m8 | Uint32(4)
                        if f3 > Float32(0.0):
                            m8 = m8 | Uint32(8)
                        if f4 > Float32(0.0):
                            m8 = m8 | Uint32(16)
                        if f5 > Float32(0.0):
                            m8 = m8 | Uint32(32)
                        if f6 > Float32(0.0):
                            m8 = m8 | Uint32(64)
                        if f7 > Float32(0.0):
                            m8 = m8 | Uint32(128)
                    nz_mask_warp = nz_mask_warp | _warp_or_u32(
                        m8 << (q4 * Int32(8)).to(Uint32)
                    )

                    pos_r = m_start + g_row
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
                        pos_r if valid_r else total_slots,
                        total_slots,
                        self.inter_local,
                        col_n32,
                        q4,
                    )
                    cute.arch.sync_warp()

            # Zero-atomic combine across warp_m = 0..1 for each warp_n = 0..3 -> plain st_global_u32!
            s_nz = smem_base + Int32(8192)
            if lane == Int32(0):
                st_shared_u32(
                    s_nz + ((warp_n * Int32(2) + warp_m) << Int32(2)), nz_mask_warp
                )
            cute.arch.sync_threads()
            if warp_m == Int32(0) and lane == Int32(0):
                b_nz = s_nz + (warp_n * Int32(2) << Int32(2))
                nz_tot = ld_shared_u32(b_nz) | ld_shared_u32(b_nz + Int32(4))
                n32_idx = (
                    mt * Int32(self.inter_local // 32) + n128_local * Int32(4) + warp_n
                )
                st_global_u32(
                    Int64(tile_k_nz_mask.toint()) + Int64(n32_idx) * Int64(4), nz_tot
                )


# ---------------------------------------------------------------------------
# Stage 4: M128 x N128 x K64 Double-Buffered Contiguous E4M1/E3M1 Prefill FC2 (256 thr, 2 CTAs/SM!)
# ---------------------------------------------------------------------------


class Mistral5PrefillFC2CompactExM1Kernel:
    """256-thr (8-warp = 2 warp_m x 4 warp_n) M128 x N128 x K64 double-buffered E4M1/E3M1 Prefill FC2!

    - Full coalesced N128 W2_T loads (0 sector waste on BOTH E4M1 and E3M1!), 64 rows in flight per CTA
      (128 rows/SM across 2 CTAs/SM!) overlapped with up to 32 MMAs!
    - K64 double-buffered -> 2x fewer sync_threads() & cp.async waits (28 iters Flash, 64 Nano)!
    - Per-half-block (k32_lo / k32_hi) dynamic sparsity skip so sparse layers never waste MMAs!
    - Double-buffered SMEM = 40.5 KiB -> guaranteed 2 CTAs/SM (81.0 KiB < 99 KiB, 16 warps/SM, 0 spills)!
    - Coalesced 128-bit ``red_add_global_v4_bf16x2`` epilogue via SMEM (4x fewer atomics!).
    """

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        inter_local: int = 1792,
        experts: int = 512,
        top_k: int = 10,
        max_tokens: int = 8192,
        w2_format: str = W2_COMPACT_E4M1,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.inter_local = int(inter_local)
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.max_tokens = int(max_tokens)
        if w2_format not in (W2_COMPACT_E4M1, W2_COMPACT_E3M1):
            raise ValueError(f"Unsupported w2_format: {w2_format!r}")
        self.w2_format = w2_format
        self.is_e4m1 = w2_format == W2_COMPACT_E4M1

        self.num_warps = 8
        self.threads = 256
        self.nt128 = self.latent_dim // 128
        self.tile_u32s = 24 if self.is_e4m1 else 20
        self.row_stride_bytes = self.nt128 * self.tile_u32s * 4

        # Double-buffered M128 x N128 x K64 stage:
        #   s_a:   128 x 80 B (64 B + 16 B pad -> 16B-aligned, 20 u32 -> 0 bank conflicts!) = 10,240 B
        #   s_sfa: 128 x 2 x 4 B = 1,024 B
        #   s_b:   16 x 136 x 4 B (136 % 32 == 8 -> 0 bank conflicts!) = 8,704 B
        # Per stage = 20,224 B; 2 stages + s_tok (512) + s_wt (512) = 41,472 B (40.5 KiB -> 2 CTAs/SM!)
        self.a_stride_b = 80
        self.b_stride_u32 = 136
        self.st_a_off = 0
        self.st_sfa_off = 128 * self.a_stride_b  # 10,240
        self.st_b_off = self.st_sfa_off + 1024  # 11,264
        self.stage_bytes = align_up(
            self.st_b_off + 16 * self.b_stride_u32 * 4, 256
        )  # 20,224
        self.s_tok_off = 2 * self.stage_bytes  # 40,448
        self.s_wt_off = self.s_tok_off + 512  # 40,960
        self.smem_bytes = align_up(self.s_wt_off + 512, 256)  # 41,472 B
        self.smem_words = self.smem_bytes // 4
        self.max_rregcount = 128

    @cute.jit
    def __call__(
        self,
        inter_fp8: cute.Pointer,
        inter_sf: cute.Pointer,
        tile_k_nz_mask: cute.Pointer,
        w2_t: cute.Pointer,
        w2_s_row: cute.Pointer,
        alpha2: cute.Pointer,
        expert_k_live: cute.Pointer,
        expert_k_off: cute.Pointer,
        tile_expert: cute.Pointer,
        tile_start: cute.Pointer,
        tile_rows: cute.Pointer,
        sorted_tok: cute.Pointer,
        sorted_wt: cute.Pointer,
        prefill_meta: cute.Pointer,
        out_latent: cute.Pointer,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            inter_fp8,
            inter_sf,
            tile_k_nz_mask,
            w2_t,
            w2_s_row,
            alpha2,
            expert_k_live,
            expert_k_off,
            tile_expert,
            tile_start,
            tile_rows,
            sorted_tok,
            sorted_wt,
            prefill_meta,
            out_latent,
        ).launch(grid=(grid_ctas, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        inter_fp8: cute.Pointer,
        inter_sf: cute.Pointer,
        tile_k_nz_mask: cute.Pointer,
        w2_t: cute.Pointer,
        w2_s_row: cute.Pointer,
        alpha2: cute.Pointer,
        expert_k_live: cute.Pointer,
        expert_k_off: cute.Pointer,
        tile_expert: cute.Pointer,
        tile_start: cute.Pointer,
        tile_rows: cute.Pointer,
        sorted_tok: cute.Pointer,
        sorted_wt: cute.Pointer,
        prefill_meta: cute.Pointer,
        out_latent: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)

        total_m_tiles = ld_global_cg_i32(Int64(prefill_meta.toint()))
        mt = cta // Int32(self.nt128)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class PrefillFC2M128N128Storage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(PrefillFC2M128N128Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        s_tok = smem_base + Int32(self.s_tok_off)
        s_wt = cute.make_tensor(
            cute.make_ptr(
                Float32,
                smem_base + Int32(self.s_wt_off),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((128,)),
        )

        if mt < total_m_tiles:
            nt = cta - mt * Int32(self.nt128)
            expert = ld_global_cg_i32(Int64(tile_expert.toint()) + Int64(mt) * Int64(4))
            m_start = ld_global_cg_i32(Int64(tile_start.toint()) + Int64(mt) * Int64(4))
            m_cnt = ld_global_cg_i32(Int64(tile_rows.toint()) + Int64(mt) * Int64(4))
            k_live = ld_global_cg_i32(
                Int64(expert_k_live.toint()) + Int64(expert) * Int64(4)
            )

            if k_live > Int32(0):
                if tid < m_cnt:
                    st_shared_u32(
                        s_tok + (tid << Int32(2)),
                        ld_global_cg_i32(
                            Int64(sorted_tok.toint()) + Int64(m_start + tid) * Int64(4)
                        ).to(Uint32),
                    )
                    s_wt[tid] = ld_global_cg_f32(
                        Int64(sorted_wt.toint()) + Int64(m_start + tid) * Int64(4)
                    )
                cute.arch.sync_threads()

                warp = tid >> Int32(5)
                lane = tid & Int32(31)
                q = lane >> Int32(2)
                c = lane & Int32(3)
                warp_m = warp >> Int32(
                    2
                )  # 0..1 (4 x M16 = 64 rows/warp, interleaved: mf*32 + warp_m*16!)
                warp_n = warp & Int32(
                    3
                )  # 0..3 (4 x N8 = 32 cols/warp -> 128 cols total!)
                sf_a_subrow = q + ((c & Int32(1)) << Int32(3))
                l2_pol_w = create_l2_evict_first_policy()
                l2_pol_a = create_l2_evict_normal_policy()

                col_base_cta = nt * Int32(128)
                sr_base = (
                    Int64(w2_s_row.toint())
                    + Int64(expert) * Int64(self.latent_dim)
                    + Int64(col_base_cta + warp_n * Int32(32) + q)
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
                nz_tile_base = Int64(tile_k_nz_mask.toint()) + Int64(
                    mt * Int32(self.inter_local // 32)
                ) * Int64(4)

                # Find first active K64 block (2 x 32-bit nz masks)
                k_blk = Int32(0)
                cur_m_lo = Uint32(0)
                cur_m_hi = Uint32(0)
                while k_blk < k_live and (cur_m_lo | cur_m_hi) == Uint32(0):
                    blk_w = k_blk >> Int32(5)
                    cur_m_lo = ld_global_cg_u32(nz_tile_base + Int64(blk_w) * Int64(4))
                    cur_m_hi = (
                        ld_global_cg_u32(
                            nz_tile_base + Int64(blk_w + Int32(1)) * Int64(4)
                        )
                        if (k_blk + Int32(32)) < k_live
                        else Uint32(0)
                    )
                    if (cur_m_lo | cur_m_hi) == Uint32(0):
                        k_blk += Int32(64)

                if k_blk < k_live:
                    # 256 threads load 128 rows x 64 B of A (2 threads/row, 32 B = 2 x cp.async16 each)!
                    a_row = tid >> Int32(1)
                    a_half = tid & Int32(1)
                    a_valid = a_row < m_cnt
                    a_fp8_row = (
                        Int64(inter_fp8.toint())
                        + Int64(m_start + a_row) * Int64(self.inter_local)
                        + Int64(a_half * Int32(32))
                    )
                    a_sf_row = (
                        Int64(inter_sf.toint())
                        + Int64(m_start + a_row) * Int64(self.inter_local // 32)
                        + Int64(a_half)
                    )
                    a_s_off = a_row * Int32(self.a_stride_b) + a_half * Int32(32)
                    sfa_st_off = (a_row * Int32(2) + a_half) * Int32(4)
                    b_st_lo_off = (
                        warp * Int32(self.b_stride_u32) + lane * Int32(4)
                    ) * Int32(4)
                    b_st_hi_off = (
                        (warp + Int32(8)) * Int32(self.b_stride_u32) + lane * Int32(4)
                    ) * Int32(4)

                    # Prologue: stage first active K64 block into stage 0
                    if a_valid:
                        cp_async4_shared_global_l2hint(
                            smem_base + a_s_off, a_fp8_row + Int64(k_blk), l2_pol_a
                        )
                        cp_async4_shared_global_l2hint(
                            smem_base + a_s_off + Int32(16),
                            a_fp8_row + Int64(k_blk + Int32(16)),
                            l2_pol_a,
                        )
                        st_shared_u32(
                            smem_base + Int32(self.st_sfa_off) + sfa_st_off,
                            ld_global_u8(a_sf_row + Int64(k_blk >> Int32(5))).to(
                                Uint32
                            ),
                        )
                    else:
                        st1_b = smem_base + Int32(self.stage_bytes)
                        st_shared_v4_u32(
                            smem_base + a_s_off,
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                        st_shared_v4_u32(
                            smem_base + a_s_off + Int32(16),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                        st_shared_v4_u32(
                            st1_b + a_s_off, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
                        st_shared_v4_u32(
                            st1_b + a_s_off + Int32(16),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                        st_shared_u32(
                            smem_base + Int32(self.st_sfa_off) + sfa_st_off, Uint32(127)
                        )
                        st_shared_u32(
                            st1_b + Int32(self.st_sfa_off) + sfa_st_off, Uint32(127)
                        )
                    cute.arch.cp_async_commit_group()

                    wm4_lo = (cur_m_lo >> (warp * Int32(4)).to(Uint32)) & Uint32(0xF)
                    wm4_hi = (cur_m_hi >> (warp * Int32(4)).to(Uint32)) & Uint32(0xF)
                    kb_lo = k_blk + warp * Int32(4)
                    kb_hi = kb_lo + Int32(32)
                    en0 = ((wm4_lo & Uint32(1)) != Uint32(0)) and (kb_lo < k_live)
                    en1 = ((wm4_lo & Uint32(2)) != Uint32(0)) and (
                        (kb_lo + Int32(1)) < k_live
                    )
                    en2 = ((wm4_lo & Uint32(4)) != Uint32(0)) and (
                        (kb_lo + Int32(2)) < k_live
                    )
                    en3 = ((wm4_lo & Uint32(8)) != Uint32(0)) and (
                        (kb_lo + Int32(3)) < k_live
                    )
                    en4 = ((wm4_hi & Uint32(1)) != Uint32(0)) and (kb_hi < k_live)
                    en5 = ((wm4_hi & Uint32(2)) != Uint32(0)) and (
                        (kb_hi + Int32(1)) < k_live
                    )
                    en6 = ((wm4_hi & Uint32(4)) != Uint32(0)) and (
                        (kb_hi + Int32(2)) < k_live
                    )
                    en7 = ((wm4_hi & Uint32(8)) != Uint32(0)) and (
                        (kb_hi + Int32(3)) < k_live
                    )
                    r0 = (
                        _warp_load_w2_n128_raw(
                            w2_e_tile + Int64(kb_lo) * Int64(self.row_stride_bytes),
                            lane,
                            l2_pol_w,
                            is_e4m1=self.is_e4m1,
                        )
                        if en0
                        else Uint32(0)
                    )
                    r1 = (
                        _warp_load_w2_n128_raw(
                            w2_e_tile
                            + Int64(kb_lo + Int32(1)) * Int64(self.row_stride_bytes),
                            lane,
                            l2_pol_w,
                            is_e4m1=self.is_e4m1,
                        )
                        if en1
                        else Uint32(0)
                    )
                    r2 = (
                        _warp_load_w2_n128_raw(
                            w2_e_tile
                            + Int64(kb_lo + Int32(2)) * Int64(self.row_stride_bytes),
                            lane,
                            l2_pol_w,
                            is_e4m1=self.is_e4m1,
                        )
                        if en2
                        else Uint32(0)
                    )
                    r3 = (
                        _warp_load_w2_n128_raw(
                            w2_e_tile
                            + Int64(kb_lo + Int32(3)) * Int64(self.row_stride_bytes),
                            lane,
                            l2_pol_w,
                            is_e4m1=self.is_e4m1,
                        )
                        if en3
                        else Uint32(0)
                    )
                    r4 = (
                        _warp_load_w2_n128_raw(
                            w2_e_tile + Int64(kb_hi) * Int64(self.row_stride_bytes),
                            lane,
                            l2_pol_w,
                            is_e4m1=self.is_e4m1,
                        )
                        if en4
                        else Uint32(0)
                    )
                    r5 = (
                        _warp_load_w2_n128_raw(
                            w2_e_tile
                            + Int64(kb_hi + Int32(1)) * Int64(self.row_stride_bytes),
                            lane,
                            l2_pol_w,
                            is_e4m1=self.is_e4m1,
                        )
                        if en5
                        else Uint32(0)
                    )
                    r6 = (
                        _warp_load_w2_n128_raw(
                            w2_e_tile
                            + Int64(kb_hi + Int32(2)) * Int64(self.row_stride_bytes),
                            lane,
                            l2_pol_w,
                            is_e4m1=self.is_e4m1,
                        )
                        if en6
                        else Uint32(0)
                    )
                    r7 = (
                        _warp_load_w2_n128_raw(
                            w2_e_tile
                            + Int64(kb_hi + Int32(3)) * Int64(self.row_stride_bytes),
                            lane,
                            l2_pol_w,
                            is_e4m1=self.is_e4m1,
                        )
                        if en7
                        else Uint32(0)
                    )
                    u0 = (
                        _warp_unpack_w2_n128_raw(r0, lane, is_e4m1=self.is_e4m1)
                        if en0
                        else Uint32(0)
                    )
                    u1 = (
                        _warp_unpack_w2_n128_raw(r1, lane, is_e4m1=self.is_e4m1)
                        if en1
                        else Uint32(0)
                    )
                    u2 = (
                        _warp_unpack_w2_n128_raw(r2, lane, is_e4m1=self.is_e4m1)
                        if en2
                        else Uint32(0)
                    )
                    u3 = (
                        _warp_unpack_w2_n128_raw(r3, lane, is_e4m1=self.is_e4m1)
                        if en3
                        else Uint32(0)
                    )
                    c0, c1, c2, c3 = _transpose_4x4_bytes(u0, u1, u2, u3)
                    st_shared_v4_u32(
                        smem_base + Int32(self.st_b_off) + b_st_lo_off, c0, c1, c2, c3
                    )
                    u4 = (
                        _warp_unpack_w2_n128_raw(r4, lane, is_e4m1=self.is_e4m1)
                        if en4
                        else Uint32(0)
                    )
                    u5 = (
                        _warp_unpack_w2_n128_raw(r5, lane, is_e4m1=self.is_e4m1)
                        if en5
                        else Uint32(0)
                    )
                    u6 = (
                        _warp_unpack_w2_n128_raw(r6, lane, is_e4m1=self.is_e4m1)
                        if en6
                        else Uint32(0)
                    )
                    u7 = (
                        _warp_unpack_w2_n128_raw(r7, lane, is_e4m1=self.is_e4m1)
                        if en7
                        else Uint32(0)
                    )
                    c4, c5, c6, c7 = _transpose_4x4_bytes(u4, u5, u6, u7)
                    st_shared_v4_u32(
                        smem_base + Int32(self.st_b_off) + b_st_hi_off, c4, c5, c6, c7
                    )

                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    # 4 x M16 (interleaved: mf*32 + warp_m*16) x 4 x N8 = 64 FP32 accumulators per warp!
                    acc = cute.make_rmem_tensor(cute.make_layout((4, 4, 4)), Float32)
                    for mf in cutlass.range_constexpr(4):
                        for nf in cutlass.range_constexpr(4):
                            for vi in cutlass.range_constexpr(4):
                                acc[mf, nf, vi] = Float32(0.0)
                    warp_active = (warp_m * Int32(16)) < m_cnt
                    b_w_col = warp_n * Int32(32) + q
                    b_r0_off = (c * Int32(self.b_stride_u32) + b_w_col) * Int32(4)
                    b_r1_off = (
                        (c + Int32(4)) * Int32(self.b_stride_u32) + b_w_col
                    ) * Int32(4)
                    b_r2_off = (
                        (c + Int32(8)) * Int32(self.b_stride_u32) + b_w_col
                    ) * Int32(4)
                    b_r3_off = (
                        (c + Int32(12)) * Int32(self.b_stride_u32) + b_w_col
                    ) * Int32(4)

                    cur_st = Int32(0)
                    while k_blk < k_live:
                        nxt_k = k_blk + Int32(64)
                        nxt_m_lo = Uint32(0)
                        nxt_m_hi = Uint32(0)
                        while nxt_k < k_live and (nxt_m_lo | nxt_m_hi) == Uint32(0):
                            nbw = nxt_k >> Int32(5)
                            nxt_m_lo = ld_global_cg_u32(
                                nz_tile_base + Int64(nbw) * Int64(4)
                            )
                            nxt_m_hi = (
                                ld_global_cg_u32(
                                    nz_tile_base + Int64(nbw + Int32(1)) * Int64(4)
                                )
                                if (nxt_k + Int32(32)) < k_live
                                else Uint32(0)
                            )
                            if (nxt_m_lo | nxt_m_hi) == Uint32(0):
                                nxt_k += Int32(64)
                        has_nxt = nxt_k < k_live
                        st_cur = smem_base + cur_st * Int32(self.stage_bytes)
                        st_nxt = smem_base + (Int32(1) - cur_st) * Int32(
                            self.stage_bytes
                        )

                        # 1. Issue nxt_k A cp.async + ALL 8 coalesced N128 W2_T loads FIRST (64 rows in flight/CTA)!
                        nr0, nr1, nr2, nr3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        nr4, nr5, nr6, nr7 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        nwm4_lo = (nxt_m_lo >> (warp * Int32(4)).to(Uint32)) & Uint32(
                            0xF
                        )
                        nwm4_hi = (nxt_m_hi >> (warp * Int32(4)).to(Uint32)) & Uint32(
                            0xF
                        )
                        nkb_lo = nxt_k + warp * Int32(4)
                        nkb_hi = nkb_lo + Int32(32)
                        nen0 = (
                            has_nxt
                            and ((nwm4_lo & Uint32(1)) != Uint32(0))
                            and (nkb_lo < k_live)
                        )
                        nen1 = (
                            has_nxt
                            and ((nwm4_lo & Uint32(2)) != Uint32(0))
                            and ((nkb_lo + Int32(1)) < k_live)
                        )
                        nen2 = (
                            has_nxt
                            and ((nwm4_lo & Uint32(4)) != Uint32(0))
                            and ((nkb_lo + Int32(2)) < k_live)
                        )
                        nen3 = (
                            has_nxt
                            and ((nwm4_lo & Uint32(8)) != Uint32(0))
                            and ((nkb_lo + Int32(3)) < k_live)
                        )
                        nen4 = (
                            has_nxt
                            and ((nwm4_hi & Uint32(1)) != Uint32(0))
                            and (nkb_hi < k_live)
                        )
                        nen5 = (
                            has_nxt
                            and ((nwm4_hi & Uint32(2)) != Uint32(0))
                            and ((nkb_hi + Int32(1)) < k_live)
                        )
                        nen6 = (
                            has_nxt
                            and ((nwm4_hi & Uint32(4)) != Uint32(0))
                            and ((nkb_hi + Int32(2)) < k_live)
                        )
                        nen7 = (
                            has_nxt
                            and ((nwm4_hi & Uint32(8)) != Uint32(0))
                            and ((nkb_hi + Int32(3)) < k_live)
                        )
                        if has_nxt:
                            if a_valid:
                                cp_async4_shared_global_l2hint(
                                    st_nxt + a_s_off, a_fp8_row + Int64(nxt_k), l2_pol_a
                                )
                                cp_async4_shared_global_l2hint(
                                    st_nxt + a_s_off + Int32(16),
                                    a_fp8_row + Int64(nxt_k + Int32(16)),
                                    l2_pol_a,
                                )
                                st_shared_u32(
                                    st_nxt + Int32(self.st_sfa_off) + sfa_st_off,
                                    ld_global_u8(
                                        a_sf_row + Int64(nxt_k >> Int32(5))
                                    ).to(Uint32),
                                )
                            cute.arch.cp_async_commit_group()
                            if nen0:
                                nr0 = _warp_load_w2_n128_raw(
                                    w2_e_tile
                                    + Int64(nkb_lo) * Int64(self.row_stride_bytes),
                                    lane,
                                    l2_pol_w,
                                    is_e4m1=self.is_e4m1,
                                )
                            if nen1:
                                nr1 = _warp_load_w2_n128_raw(
                                    w2_e_tile
                                    + Int64(nkb_lo + Int32(1))
                                    * Int64(self.row_stride_bytes),
                                    lane,
                                    l2_pol_w,
                                    is_e4m1=self.is_e4m1,
                                )
                            if nen2:
                                nr2 = _warp_load_w2_n128_raw(
                                    w2_e_tile
                                    + Int64(nkb_lo + Int32(2))
                                    * Int64(self.row_stride_bytes),
                                    lane,
                                    l2_pol_w,
                                    is_e4m1=self.is_e4m1,
                                )
                            if nen3:
                                nr3 = _warp_load_w2_n128_raw(
                                    w2_e_tile
                                    + Int64(nkb_lo + Int32(3))
                                    * Int64(self.row_stride_bytes),
                                    lane,
                                    l2_pol_w,
                                    is_e4m1=self.is_e4m1,
                                )
                            if nen4:
                                nr4 = _warp_load_w2_n128_raw(
                                    w2_e_tile
                                    + Int64(nkb_hi) * Int64(self.row_stride_bytes),
                                    lane,
                                    l2_pol_w,
                                    is_e4m1=self.is_e4m1,
                                )
                            if nen5:
                                nr5 = _warp_load_w2_n128_raw(
                                    w2_e_tile
                                    + Int64(nkb_hi + Int32(1))
                                    * Int64(self.row_stride_bytes),
                                    lane,
                                    l2_pol_w,
                                    is_e4m1=self.is_e4m1,
                                )
                            if nen6:
                                nr6 = _warp_load_w2_n128_raw(
                                    w2_e_tile
                                    + Int64(nkb_hi + Int32(2))
                                    * Int64(self.row_stride_bytes),
                                    lane,
                                    l2_pol_w,
                                    is_e4m1=self.is_e4m1,
                                )
                            if nen7:
                                nr7 = _warp_load_w2_n128_raw(
                                    w2_e_tile
                                    + Int64(nkb_hi + Int32(3))
                                    * Int64(self.row_stride_bytes),
                                    lane,
                                    l2_pol_w,
                                    is_e4m1=self.is_e4m1,
                                )

                        # 2. Compute up to 2 x 16 MMAs on st_cur (skipping empty k32 halves!)
                        if warp_active:
                            s_a_c = st_cur + Int32(self.st_a_off)
                            s_sfa_c = st_cur + Int32(self.st_sfa_off)
                            s_b_c = st_cur + Int32(self.st_b_off)
                            if cur_m_lo != Uint32(0):
                                b_r0 = s_b_c + b_r0_off
                                b_r1 = s_b_c + b_r1_off
                                b00, b01 = ld_shared_u32(b_r0), ld_shared_u32(b_r1)
                                b10, b11 = (
                                    ld_shared_u32(b_r0 + Int32(32)),
                                    ld_shared_u32(b_r1 + Int32(32)),
                                )
                                b20, b21 = (
                                    ld_shared_u32(b_r0 + Int32(64)),
                                    ld_shared_u32(b_r1 + Int32(64)),
                                )
                                b30, b31 = (
                                    ld_shared_u32(b_r0 + Int32(96)),
                                    ld_shared_u32(b_r1 + Int32(96)),
                                )
                                for mf in cutlass.range_constexpr(4):
                                    m_tile_base = Int32(mf * 32) + warp_m * Int32(16)
                                    if m_tile_base < m_cnt:
                                        m0 = m_tile_base + q
                                        m1 = m0 + Int32(8)
                                        af0 = ld_shared_u32(
                                            s_a_c
                                            + m0 * Int32(self.a_stride_b)
                                            + c * Int32(4)
                                        )
                                        af1 = ld_shared_u32(
                                            s_a_c
                                            + m1 * Int32(self.a_stride_b)
                                            + c * Int32(4)
                                        )
                                        af2 = ld_shared_u32(
                                            s_a_c
                                            + m0 * Int32(self.a_stride_b)
                                            + Int32(16)
                                            + c * Int32(4)
                                        )
                                        af3 = ld_shared_u32(
                                            s_a_c
                                            + m1 * Int32(self.a_stride_b)
                                            + Int32(16)
                                            + c * Int32(4)
                                        )
                                        sfa = ld_shared_u32(
                                            s_sfa_c
                                            + ((m_tile_base + sf_a_subrow) * Int32(2))
                                            * Int32(4)
                                        )
                                        (
                                            acc[mf, 0, 0],
                                            acc[mf, 0, 1],
                                            acc[mf, 0, 2],
                                            acc[mf, 0, 3],
                                        ) = mxfp8_mma_m16n8k32_f32_e4m3(
                                            acc[mf, 0, 0],
                                            acc[mf, 0, 1],
                                            acc[mf, 0, 2],
                                            acc[mf, 0, 3],
                                            af0,
                                            af1,
                                            af2,
                                            af3,
                                            b00,
                                            b01,
                                            sfa,
                                            sfb0,
                                        )
                                        (
                                            acc[mf, 1, 0],
                                            acc[mf, 1, 1],
                                            acc[mf, 1, 2],
                                            acc[mf, 1, 3],
                                        ) = mxfp8_mma_m16n8k32_f32_e4m3(
                                            acc[mf, 1, 0],
                                            acc[mf, 1, 1],
                                            acc[mf, 1, 2],
                                            acc[mf, 1, 3],
                                            af0,
                                            af1,
                                            af2,
                                            af3,
                                            b10,
                                            b11,
                                            sfa,
                                            sfb1,
                                        )
                                        (
                                            acc[mf, 2, 0],
                                            acc[mf, 2, 1],
                                            acc[mf, 2, 2],
                                            acc[mf, 2, 3],
                                        ) = mxfp8_mma_m16n8k32_f32_e4m3(
                                            acc[mf, 2, 0],
                                            acc[mf, 2, 1],
                                            acc[mf, 2, 2],
                                            acc[mf, 2, 3],
                                            af0,
                                            af1,
                                            af2,
                                            af3,
                                            b20,
                                            b21,
                                            sfa,
                                            sfb2,
                                        )
                                        (
                                            acc[mf, 3, 0],
                                            acc[mf, 3, 1],
                                            acc[mf, 3, 2],
                                            acc[mf, 3, 3],
                                        ) = mxfp8_mma_m16n8k32_f32_e4m3(
                                            acc[mf, 3, 0],
                                            acc[mf, 3, 1],
                                            acc[mf, 3, 2],
                                            acc[mf, 3, 3],
                                            af0,
                                            af1,
                                            af2,
                                            af3,
                                            b30,
                                            b31,
                                            sfa,
                                            sfb3,
                                        )
                            if cur_m_hi != Uint32(0):
                                b_r2 = s_b_c + b_r2_off
                                b_r3 = s_b_c + b_r3_off
                                b00, b01 = ld_shared_u32(b_r2), ld_shared_u32(b_r3)
                                b10, b11 = (
                                    ld_shared_u32(b_r2 + Int32(32)),
                                    ld_shared_u32(b_r3 + Int32(32)),
                                )
                                b20, b21 = (
                                    ld_shared_u32(b_r2 + Int32(64)),
                                    ld_shared_u32(b_r3 + Int32(64)),
                                )
                                b30, b31 = (
                                    ld_shared_u32(b_r2 + Int32(96)),
                                    ld_shared_u32(b_r3 + Int32(96)),
                                )
                                for mf in cutlass.range_constexpr(4):
                                    m_tile_base = Int32(mf * 32) + warp_m * Int32(16)
                                    if m_tile_base < m_cnt:
                                        m0 = m_tile_base + q
                                        m1 = m0 + Int32(8)
                                        af0 = ld_shared_u32(
                                            s_a_c
                                            + m0 * Int32(self.a_stride_b)
                                            + Int32(32)
                                            + c * Int32(4)
                                        )
                                        af1 = ld_shared_u32(
                                            s_a_c
                                            + m1 * Int32(self.a_stride_b)
                                            + Int32(32)
                                            + c * Int32(4)
                                        )
                                        af2 = ld_shared_u32(
                                            s_a_c
                                            + m0 * Int32(self.a_stride_b)
                                            + Int32(48)
                                            + c * Int32(4)
                                        )
                                        af3 = ld_shared_u32(
                                            s_a_c
                                            + m1 * Int32(self.a_stride_b)
                                            + Int32(48)
                                            + c * Int32(4)
                                        )
                                        sfa = ld_shared_u32(
                                            s_sfa_c
                                            + (
                                                (m_tile_base + sf_a_subrow) * Int32(2)
                                                + Int32(1)
                                            )
                                            * Int32(4)
                                        )
                                        (
                                            acc[mf, 0, 0],
                                            acc[mf, 0, 1],
                                            acc[mf, 0, 2],
                                            acc[mf, 0, 3],
                                        ) = mxfp8_mma_m16n8k32_f32_e4m3(
                                            acc[mf, 0, 0],
                                            acc[mf, 0, 1],
                                            acc[mf, 0, 2],
                                            acc[mf, 0, 3],
                                            af0,
                                            af1,
                                            af2,
                                            af3,
                                            b00,
                                            b01,
                                            sfa,
                                            sfb0,
                                        )
                                        (
                                            acc[mf, 1, 0],
                                            acc[mf, 1, 1],
                                            acc[mf, 1, 2],
                                            acc[mf, 1, 3],
                                        ) = mxfp8_mma_m16n8k32_f32_e4m3(
                                            acc[mf, 1, 0],
                                            acc[mf, 1, 1],
                                            acc[mf, 1, 2],
                                            acc[mf, 1, 3],
                                            af0,
                                            af1,
                                            af2,
                                            af3,
                                            b10,
                                            b11,
                                            sfa,
                                            sfb1,
                                        )
                                        (
                                            acc[mf, 2, 0],
                                            acc[mf, 2, 1],
                                            acc[mf, 2, 2],
                                            acc[mf, 2, 3],
                                        ) = mxfp8_mma_m16n8k32_f32_e4m3(
                                            acc[mf, 2, 0],
                                            acc[mf, 2, 1],
                                            acc[mf, 2, 2],
                                            acc[mf, 2, 3],
                                            af0,
                                            af1,
                                            af2,
                                            af3,
                                            b20,
                                            b21,
                                            sfa,
                                            sfb2,
                                        )
                                        (
                                            acc[mf, 3, 0],
                                            acc[mf, 3, 1],
                                            acc[mf, 3, 2],
                                            acc[mf, 3, 3],
                                        ) = mxfp8_mma_m16n8k32_f32_e4m3(
                                            acc[mf, 3, 0],
                                            acc[mf, 3, 1],
                                            acc[mf, 3, 2],
                                            acc[mf, 3, 3],
                                            af0,
                                            af1,
                                            af2,
                                            af3,
                                            b30,
                                            b31,
                                            sfa,
                                            sfb3,
                                        )

                        # 3. Unpack/transpose nxt_k B (lo + hi) into st_nxt + wait cp.async + sync!
                        if has_nxt:
                            nu0 = (
                                _warp_unpack_w2_n128_raw(
                                    nr0, lane, is_e4m1=self.is_e4m1
                                )
                                if nen0
                                else Uint32(0)
                            )
                            nu1 = (
                                _warp_unpack_w2_n128_raw(
                                    nr1, lane, is_e4m1=self.is_e4m1
                                )
                                if nen1
                                else Uint32(0)
                            )
                            nu2 = (
                                _warp_unpack_w2_n128_raw(
                                    nr2, lane, is_e4m1=self.is_e4m1
                                )
                                if nen2
                                else Uint32(0)
                            )
                            nu3 = (
                                _warp_unpack_w2_n128_raw(
                                    nr3, lane, is_e4m1=self.is_e4m1
                                )
                                if nen3
                                else Uint32(0)
                            )
                            nc0, nc1, nc2, nc3 = _transpose_4x4_bytes(
                                nu0, nu1, nu2, nu3
                            )
                            st_shared_v4_u32(
                                st_nxt + Int32(self.st_b_off) + b_st_lo_off,
                                nc0,
                                nc1,
                                nc2,
                                nc3,
                            )
                            nu4 = (
                                _warp_unpack_w2_n128_raw(
                                    nr4, lane, is_e4m1=self.is_e4m1
                                )
                                if nen4
                                else Uint32(0)
                            )
                            nu5 = (
                                _warp_unpack_w2_n128_raw(
                                    nr5, lane, is_e4m1=self.is_e4m1
                                )
                                if nen5
                                else Uint32(0)
                            )
                            nu6 = (
                                _warp_unpack_w2_n128_raw(
                                    nr6, lane, is_e4m1=self.is_e4m1
                                )
                                if nen6
                                else Uint32(0)
                            )
                            nu7 = (
                                _warp_unpack_w2_n128_raw(
                                    nr7, lane, is_e4m1=self.is_e4m1
                                )
                                if nen7
                                else Uint32(0)
                            )
                            nc4, nc5, nc6, nc7 = _transpose_4x4_bytes(
                                nu4, nu5, nu6, nu7
                            )
                            st_shared_v4_u32(
                                st_nxt + Int32(self.st_b_off) + b_st_hi_off,
                                nc4,
                                nc5,
                                nc6,
                                nc7,
                            )
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()

                        cur_st = Int32(1) - cur_st
                        k_blk = nxt_k
                        cur_m_lo = nxt_m_lo
                        cur_m_hi = nxt_m_hi

                    # ---- Coalesced 128-bit red_add_global_v4_bf16x2 epilogue via SMEM (4x fewer atomics!) ----
                    cute.arch.sync_threads()
                    if warp_active:
                        a2_sc = ld_global_nc_f32(
                            Int64(alpha2.toint()) + Int64(expert) * Int64(4)
                        )
                        out_base = Int64(out_latent.toint())
                        wb_b = smem_base + warp * Int32(
                            1280
                        )  # 8 x 1280 = 10,240 B << s_tok_off (40,448)!
                        r0_b = wb_b + q * Int32(80)
                        r1_b = wb_b + (q + Int32(8)) * Int32(80)
                        col_v4 = col_base_cta + warp_n * Int32(32) + c * Int32(8)
                        for mf in cutlass.range_constexpr(4):
                            m_base = Int32(mf * 32) + warp_m * Int32(16)
                            if m_base < m_cnt:
                                er0 = m_base + q
                                er1 = er0 + Int32(8)
                                sc0 = a2_sc * s_wt[er0] if er0 < m_cnt else Float32(0.0)
                                sc1 = a2_sc * s_wt[er1] if er1 < m_cnt else Float32(0.0)
                                st_shared_u32(
                                    r0_b + c * Int32(4),
                                    pack_f32x2_to_bfloat2(
                                        sc0 * acc[mf, 0, 0], sc0 * acc[mf, 0, 1]
                                    ),
                                )
                                st_shared_u32(
                                    r0_b + Int32(16) + c * Int32(4),
                                    pack_f32x2_to_bfloat2(
                                        sc0 * acc[mf, 1, 0], sc0 * acc[mf, 1, 1]
                                    ),
                                )
                                st_shared_u32(
                                    r0_b + Int32(32) + c * Int32(4),
                                    pack_f32x2_to_bfloat2(
                                        sc0 * acc[mf, 2, 0], sc0 * acc[mf, 2, 1]
                                    ),
                                )
                                st_shared_u32(
                                    r0_b + Int32(48) + c * Int32(4),
                                    pack_f32x2_to_bfloat2(
                                        sc0 * acc[mf, 3, 0], sc0 * acc[mf, 3, 1]
                                    ),
                                )
                                st_shared_u32(
                                    r1_b + c * Int32(4),
                                    pack_f32x2_to_bfloat2(
                                        sc1 * acc[mf, 0, 2], sc1 * acc[mf, 0, 3]
                                    ),
                                )
                                st_shared_u32(
                                    r1_b + Int32(16) + c * Int32(4),
                                    pack_f32x2_to_bfloat2(
                                        sc1 * acc[mf, 1, 2], sc1 * acc[mf, 1, 3]
                                    ),
                                )
                                st_shared_u32(
                                    r1_b + Int32(32) + c * Int32(4),
                                    pack_f32x2_to_bfloat2(
                                        sc1 * acc[mf, 2, 2], sc1 * acc[mf, 2, 3]
                                    ),
                                )
                                st_shared_u32(
                                    r1_b + Int32(48) + c * Int32(4),
                                    pack_f32x2_to_bfloat2(
                                        sc1 * acc[mf, 3, 2], sc1 * acc[mf, 3, 3]
                                    ),
                                )
                                cute.arch.sync_warp()
                                if er0 < m_cnt:
                                    tok0 = ld_shared_u32(s_tok + (er0 << Int32(2))).to(
                                        Int32
                                    )
                                    v0, v1, v2, v3 = ld_shared_v4_u32(
                                        r0_b + c * Int32(16)
                                    )
                                    addr0 = out_base + (
                                        Int64(tok0) * Int64(self.latent_dim)
                                        + Int64(col_v4)
                                    ) * Int64(2)
                                    red_add_global_v4_bf16x2(addr0, v0, v1, v2, v3)
                                if er1 < m_cnt:
                                    tok1 = ld_shared_u32(s_tok + (er1 << Int32(2))).to(
                                        Int32
                                    )
                                    v0, v1, v2, v3 = ld_shared_v4_u32(
                                        r1_b + c * Int32(16)
                                    )
                                    addr1 = out_base + (
                                        Int64(tok1) * Int64(self.latent_dim)
                                        + Int64(col_v4)
                                    ) * Int64(2)
                                    red_add_global_v4_bf16x2(addr1, v0, v1, v2, v3)
                                cute.arch.sync_warp()


# ---------------------------------------------------------------------------
# Unified Prefill Scratch Layout & Compiler Entrypoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Mistral5SparsePrefillScratchLayout:
    work_bytes: int
    latent_fp8_off: int
    latent_sf_off: int
    expert_cnt_off: int
    expert_write_cur_off: int
    tile_expert_off: int
    tile_start_off: int
    tile_rows_off: int
    sorted_tok_off: int
    sorted_wt_off: int
    fc1_worklist_off: int
    prefill_meta_off: int
    inter_fp8_off: int
    inter_sf_off: int
    tile_k_nz_mask_off: int


def compute_mistral5_sparse_prefill_scratch_layout(
    *,
    max_tokens: int,
    latent_dim: int = 1536,
    inter_local: int = 1792,
    experts: int = 512,
    top_k: int = 10,
) -> Mistral5SparsePrefillScratchLayout:
    max_pairs = max_tokens * top_k
    max_tiles = max_prefill_m128_tiles(max_tokens, experts=experts, top_k=top_k)
    max_fc1_tasks = max_tiles * (inter_local // 128)

    w = 0
    latent_fp8_off = w
    w = align_up(w + max_tokens * latent_dim, 256)
    latent_sf_off = w
    w = align_up(w + max_tokens * (latent_dim // 32), 256)
    expert_cnt_off = w
    w = align_up(w + experts * 4, 256)
    expert_write_cur_off = w
    w = align_up(w + experts * 4, 256)
    tile_expert_off = w
    w = align_up(w + max_tiles * 4, 256)
    tile_start_off = w
    w = align_up(w + max_tiles * 4, 256)
    tile_rows_off = w
    w = align_up(w + max_tiles * 4, 256)
    sorted_tok_off = w
    w = align_up(w + max_pairs * 4, 256)
    sorted_wt_off = w
    w = align_up(w + max_pairs * 4, 256)
    fc1_worklist_off = w
    w = align_up(w + max_fc1_tasks * 4, 256)
    prefill_meta_off = w
    w = align_up(w + 256, 256)
    inter_fp8_off = w
    w = align_up(w + max_pairs * inter_local, 256)
    inter_sf_off = w
    w = align_up(w + max_pairs * (inter_local // 32), 256)
    tile_k_nz_mask_off = w
    w = align_up(w + max_tiles * (inter_local // 32) * 4, 256)
    return Mistral5SparsePrefillScratchLayout(
        work_bytes=w,
        latent_fp8_off=latent_fp8_off,
        latent_sf_off=latent_sf_off,
        expert_cnt_off=expert_cnt_off,
        expert_write_cur_off=expert_write_cur_off,
        tile_expert_off=tile_expert_off,
        tile_start_off=tile_start_off,
        tile_rows_off=tile_rows_off,
        sorted_tok_off=sorted_tok_off,
        sorted_wt_off=sorted_wt_off,
        fc1_worklist_off=fc1_worklist_off,
        prefill_meta_off=prefill_meta_off,
        inter_fp8_off=inter_fp8_off,
        inter_sf_off=inter_sf_off,
        tile_k_nz_mask_off=tile_k_nz_mask_off,
    )


class _CompiledMistral5SparsePrefillBundle:
    def __init__(self, *, layout, resolved_pack, w2_format, programs):
        self.layout = layout
        self.weight_pack = resolved_pack
        self.w2_format = w2_format
        self.programs = programs


@program_cache(scope="preparation")
def _compile_mistral5_sparse_prefill_cubin(
    device_index: int,
    latent_dim: int,
    inter_local: int,
    experts: int,
    top_k: int,
    max_tokens: int,
    w2_format: str,
    weight_pack: str,
) -> _CompiledMistral5SparsePrefillBundle:
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    layout = compute_mistral5_sparse_prefill_scratch_layout(
        max_tokens=max_tokens,
        latent_dim=latent_dim,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
    )

    def _p(dtype):
        return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16)

    k_qz = Mistral5PrefillQuantZeroKernel(latent_dim=latent_dim, experts=experts)
    k_hist = Mistral5PrefillHistKernel(experts=experts, top_k=top_k)
    k_bkt = Mistral5PrefillBucketBuildKernel(experts=experts)
    k_scat = Mistral5PrefillScatterPairsKernel(experts=experts, top_k=top_k)
    k_fc1 = Mistral5PrefillFC1JaggedCsfKernel(
        latent_dim=latent_dim,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        max_tokens=max_tokens,
        weight_pack=resolved_pack,
    )
    k_fc2 = Mistral5PrefillFC2CompactExM1Kernel(
        latent_dim=latent_dim,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        max_tokens=max_tokens,
        w2_format=w2_format,
    )

    with torch.cuda.device(device_index):
        c_qz = b12x_compile(
            k_qz,
            _p(BFloat16),
            _p(Uint8),
            _p(Uint8),
            _p(BFloat16),
            _p(Int32),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "prefill.m5_sp_qz", 1, (latent_dim, experts)
            ),
            options="--opt-level 3 --ptxas-options=--maxrregcount=48",
        )
        c_hist = b12x_compile(
            k_hist,
            _p(Int32),
            _p(Int32),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "prefill.m5_sp_hist", 1, (experts, top_k)
            ),
            options="--opt-level 3 --ptxas-options=--maxrregcount=32",
        )
        c_bkt = b12x_compile(
            k_bkt,
            _p(Int32),
            _p(Int32),
            _p(Int32),
            _p(Int32),
            _p(Int32),
            _p(Int32),
            _p(Uint32),
            _p(Int32),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("prefill.m5_sp_bkt", 6, (experts,)),
            options="--opt-level 3 --ptxas-options=--maxrregcount=48",
        )
        c_scat = b12x_compile(
            k_scat,
            _p(Int32),
            _p(Float32),
            _p(Int32),
            _p(Int32),
            _p(Float32),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "prefill.m5_sp_scat", 1, (experts, top_k)
            ),
            options="--opt-level 3 --ptxas-options=--maxrregcount=32",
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
            _p(Int32),
            _p(Int32),
            _p(Int32),
            _p(Int32),
            _p(Uint32),
            _p(Int32),
            _p(Uint8),
            _p(Uint8),
            _p(Uint32),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Float32(16.0),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "prefill.m5_sp_fc1",
                10,
                (latent_dim, inter_local, experts, top_k, max_tokens, resolved_pack),
            ),
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={k_fc1.max_rregcount}",
        )
        c_fc2 = b12x_compile(
            k_fc2,
            _p(Uint8),
            _p(Uint8),
            _p(Uint32),
            _p(Uint32),
            _p(Uint8),
            _p(Float32),
            _p(Int32),
            _p(Int32),
            _p(Int32),
            _p(Int32),
            _p(Int32),
            _p(Int32),
            _p(Float32),
            _p(Int32),
            _p(BFloat16),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "prefill.m5_sp_fc2",
                10,
                (latent_dim, inter_local, experts, top_k, max_tokens, w2_format),
            ),
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={k_fc2.max_rregcount}",
        )
        tag_compiled_w4a8_weight_pack(c_fc1, resolved_pack)
        progs = {
            "qz": c_qz,
            "hist": c_hist,
            "bkt": c_bkt,
            "scat": c_scat,
            "fc1": c_fc1,
            "fc2": c_fc2,
        }
        bundle = _CompiledMistral5SparsePrefillBundle(
            layout=layout,
            resolved_pack=resolved_pack,
            w2_format=w2_format,
            programs=progs,
        )
        return attach_programs(bundle, c_qz, c_hist, c_bkt, c_scat, c_fc1, c_fc2)


@program_cache(scope="preparation")
def compile_mistral5_sparse_prefill_experts(
    device_index: int,
    *,
    latent_dim: int = 1536,
    inter_local: int = 1792,
    experts: int = 512,
    top_k: int = 10,
    max_tokens: int = 4096,
    w2_format: str = W2_COMPACT_E4M1,
    weight_pack: str = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
):
    bundle = _compile_mistral5_sparse_prefill_cubin(
        device_index=device_index,
        latent_dim=latent_dim,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        max_tokens=max_tokens,
        w2_format=w2_format,
        weight_pack=weight_pack,
    )
    layout = bundle.layout
    progs = bundle.programs
    nt128 = latent_dim // 128
    n128_max = inter_local // 128

    def _p(t: torch.Tensor, dtype, align: int | None = 16) -> cute.Pointer:
        return make_ptr(
            dtype, int(t.data_ptr()), cute.AddressSpace.gmem, assumed_align=align
        )

    def _off(base_addr: int, off: int, dtype) -> cute.Pointer:
        return make_ptr(
            dtype, base_addr + off, cute.AddressSpace.gmem, assumed_align=16
        )

    def run(
        *,
        latent_bf16: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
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
        work_scratch: torch.Tensor | None = None,
        clamp_scale: float = 16.0,
        stream: int | None = None,
    ) -> None:
        rows = int(latent_bf16.shape[0])
        if rows < 1 or rows > max_tokens:
            raise ValueError(f"rows={rows} outside [1, {max_tokens}]")
        if (
            not latent_bf16.is_contiguous()
            or latent_bf16.dtype != torch.bfloat16
            or latent_bf16.ndim != 2
            or int(latent_bf16.shape[1]) != latent_dim
        ):
            raise ValueError(
                f"latent_bf16 must be contiguous bfloat16 [rows, {latent_dim}], "
                f"got {latent_bf16.dtype} {tuple(latent_bf16.shape)}"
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
        if (
            not topk_ids.is_contiguous()
            or topk_ids.dtype != torch.int32
            or int(topk_ids.numel()) < rows * top_k
            or (
                topk_ids.ndim == 2
                and (int(topk_ids.shape[0]) < rows or int(topk_ids.shape[1]) != top_k)
            )
        ):
            raise ValueError(f"topk_ids must be contiguous int32 [>= {rows}, {top_k}]")
        if (
            not topk_weights.is_contiguous()
            or topk_weights.dtype != torch.float32
            or int(topk_weights.numel()) < rows * top_k
            or (
                topk_weights.ndim == 2
                and (
                    int(topk_weights.shape[0]) < rows
                    or int(topk_weights.shape[1]) != top_k
                )
            )
        ):
            raise ValueError(
                f"topk_weights must be contiguous float32 [>= {rows}, {top_k}]"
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
        if work_scratch is None:
            if latent_bf16.is_cuda and torch.cuda.is_current_stream_capturing():
                raise ValueError(
                    "compile_mistral5_sparse_prefill_experts requires pre-allocated work_scratch during CUDA graph capture"
                )
            work_scratch = torch.empty(
                (layout.work_bytes,), dtype=torch.uint8, device=latent_bf16.device
            )
        elif work_scratch.numel() * work_scratch.element_size() < layout.work_bytes:
            raise ValueError(
                f"work_scratch too small: {work_scratch.numel() * work_scratch.element_size()} < {layout.work_bytes}"
            )
        cu_stream = cuda_stream_from_int_or_current(stream)
        wb = int(work_scratch.data_ptr())
        total_pairs = rows * top_k
        cur_max_tiles = max_prefill_m128_tiles(rows, experts=experts, top_k=top_k)

        lat_fp8 = _off(wb, layout.latent_fp8_off, Uint8)
        lat_sf = _off(wb, layout.latent_sf_off, Uint8)
        ec = _off(wb, layout.expert_cnt_off, Int32)
        ewc = _off(wb, layout.expert_write_cur_off, Int32)
        te = _off(wb, layout.tile_expert_off, Int32)
        ts = _off(wb, layout.tile_start_off, Int32)
        tr = _off(wb, layout.tile_rows_off, Int32)
        stok = _off(wb, layout.sorted_tok_off, Int32)
        swt = _off(wb, layout.sorted_wt_off, Float32)
        wl = _off(wb, layout.fc1_worklist_off, Uint32)
        meta = _off(wb, layout.prefill_meta_off, Int32)
        ifp8 = _off(wb, layout.inter_fp8_off, Uint8)
        isf = _off(wb, layout.inter_sf_off, Uint8)
        nz_m = _off(wb, layout.tile_k_nz_mask_off, Uint32)

        run_compiled(
            progs["qz"],
            (
                _p(latent_bf16, BFloat16),
                lat_fp8,
                lat_sf,
                _p(out_latent, BFloat16),
                ec,
                Int32(rows),
                cu_stream,
            ),
        )
        run_compiled(
            progs["hist"],
            (_p(topk_ids, Int32, align=4), ec, Int32(total_pairs), cu_stream),
        )
        run_compiled(
            progs["bkt"],
            (
                ec,
                _p(expert_k_live, Int32, align=4),
                ewc,
                te,
                ts,
                tr,
                wl,
                meta,
                cu_stream,
            ),
        )
        run_compiled(
            progs["scat"],
            (
                _p(topk_ids, Int32, align=4),
                _p(topk_weights, Float32, align=4),
                ewc,
                stok,
                swt,
                Int32(total_pairs),
                cu_stream,
            ),
        )
        run_compiled(
            progs["fc1"],
            (
                lat_fp8,
                lat_sf,
                _p(w1_rp, Uint32),
                _p(w1_csf, Uint8),
                _p(alpha1, Float32, align=4),
                _p(expert_n128_off, Int32, align=4),
                _p(expert_k_live, Int32, align=4),
                te,
                ts,
                tr,
                stok,
                wl,
                meta,
                ifp8,
                isf,
                nz_m,
                Int64(w1_csf_codes_off),
                Int64(w1_csf_pb_off),
                Int64(w1_csf_off_off),
                Int64(w1_csf_rec_off),
                Float32(clamp_scale),
                Int32(cur_max_tiles * n128_max),
                cu_stream,
            ),
        )
        run_compiled(
            progs["fc2"],
            (
                ifp8,
                isf,
                nz_m,
                _p(w2_t, Uint32),
                _p(w2_s_row, Uint8, align=1),
                _p(alpha2, Float32, align=4),
                _p(expert_k_live, Int32, align=4),
                _p(expert_k_off, Int32, align=4),
                te,
                ts,
                tr,
                stok,
                swt,
                meta,
                _p(out_latent, BFloat16),
                Int32(cur_max_tiles * nt128),
                cu_stream,
            ),
        )

    run.layout = layout
    run.weight_pack = bundle.weight_pack
    run.w2_format = bundle.w2_format
    tag_compiled_w4a8_weight_pack(run, bundle.weight_pack)
    return attach_programs(run, *progs.values())
