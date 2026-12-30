"""Zero-grid-barrier non-cooperative PDL Shortcut Latent MoE routed-local kernels (v3) for Mistral 5.

100% Pure-CuTeDSL (0 `.cu`/`.so`), **0 grid barriers across ALL M=1..128**, designed to execute
on ``side_stream(..., low_priority=True)`` with instant (<2.5 us) SM preemption by main-stream
GDP/SparseMQA/woAr/shared kernels AND automatic 188-SM backfill during PCIe AR56/conv/gdp phases!

Two hardware-rooftop regimes:
  1. **Regime A (``max_tokens <= 8`` — Tiny Decode & Speculative Verify ``w=1..8``):**
     - **K1a (``Mistral5TinyGateDownKernel``)**: 256-CTA 256-thr fused ``gate [512, 5632]`` +
       ``down_proj [1536, 5632]`` (-> BF16 ``latent``) + zero ``out_latent`` (0 atomics @ M=1;
       split_k=2 x 8 warps = 11 K32/warp exact @ M=2..8; ~13.5 us = 95% DRAM rooftop!).
     - **K1b (``Mistral5TinyTopKKernel``)**: ``M``-CTA PDL in-warp Normalized-Sigmoid Top-10.
     - **K2 (``Mistral5TinyFC1InlineCsfKernel``)**: ``fc1_ktg=1`` (0 ``inter.zero_()``, 0 atomic
       ``red_add``!) N64 (M<=2) / N128 (M=3..8) ``fp4_dot4_sum_f32acc`` with **zero-SMEM
       register-inline 1-bit CSF** (1 warp-broadcast ``v4.u32``/K128, 0 ``csf_decomp``!),
       evaluating ``clamped_relu2`` ONCE in epilogue and writing compact FP16 ``inter_f16``.
     - **K3 (``Mistral5TinyFC2InlineCsfKernel``)**: PDL L2-prefetched N256 ``fp4_dot4_sum_f32acc``
       with **zero-SMEM register-inline 1-bit CSF**, zero ``tanh`` (loads pre-activated
       ``inter_f16`` via 128-bit vector loads!), ``scatter_add_bf16x2`` directly into ``out_latent``.

  2. **Regime B (``max_tokens >= 9`` — High-Concurrency Decode & Verify ``M = 16..128``):**
     - **K1a (``Mistral5MidGateDownMxKernel``)**: non-cooperative 1-task-per-CTA ``gate`` +
       ``down_proj`` (-> MXFP8).
     - **K1b + K1c (``Mistral5TinyTopKKernel`` -> PDL -> ``Mistral5MidDedupLptKernel``)**:
       0-barrier Top-10 + O(1) Dedup/LPT worklist.
     - **K2 (``Mistral5MidFC1ExactGridKernel``)**: 1-tile-per-CTA non-cooperative exact-grid
       (``max_possible_groups(M) * n_tiles_fc1`` where ``max_possible_groups(M) = P if P<=E
       else E + (P-E)//G``!) W4A8 QMMA + inline 1-bit CSF + ``clamped_relu2`` -> MXFP8
       (<=80/96 regs = 3-5 CTAs/SM, ~2.5 us/CTA turnover!).
     - **K3 (``Mistral5MidFC2ExactGridKernel``)**: 1-tile-per-CTA non-cooperative exact-grid
       W4A8 QMMA + inline 1-bit CSF -> ``fc2_routes`` (<=80/96 regs!).
     - **K4 (``Mistral5MidReduceLatentKernel``)**: deterministic FP32 weighted sum -> ``out_latent``.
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
from b12x._lib.intrinsics.atomics import (
    cvt_bf16x2_to_f16x2,
    ld_shared_u32,
    scatter_add_bf16x2,
    st_shared_u32,
)
from b12x._lib.intrinsics.conversion import cvt_e8m0_to_f32, pack_f32x2_to_f16x2
from b12x._lib.intrinsics.dot import fp4_dot4_sum_f32acc
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_l2hint,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_cg_i32,
    ld_global_cg_u32,
    ld_global_nc_f32,
    ld_global_nc_u8,
    ld_global_nc_u16_zext_u32,
    ld_global_nc_u32,
    ld_global_nc_u64,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    prefetch_global_l2,
    shared_ptr_to_u32,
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
    e2m1x8_unsplit_nibbles,
    mxfp8_mma_m16n8k32_f32_e2m1_e4m3,
)
from b12x._lib.intrinsics.packed import byte_perm, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.intrinsics.sync import fence_acq_rel_gpu
from b12x._lib.program_cache import program_cache
from b12x._lib.quant.csf_blocks import csf_group_bounds_nc
from b12x._lib.quant.csf_inline import (
    CsfInlineReader,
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
from b12x.comm.pcie._cute_intrinsics import unpack_bf16x2
from b12x.moe._fused_router_topk import (
    _atomic_add_acq_rel_gpu_i32,
    _ld_global_cg_v4_f32,
    _st_relaxed_gpu_i32,
)
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    normalize_w4a8_weight_pack,
    tag_compiled_w4a8_weight_pack,
)

from ._mistral5_moe import (
    M5_ACTIVE_ALL,
    M5_ACTIVE_POSITIONS_I64,
    M5_ACTIVE_VALID_TOKENS_I32,
    M5_ACTIVE_VALID_TOKENS_I64,
    _bf16_gemm_n16_cta,
    _bf16_gemm_n32_cta,
    _bf16_v8_dot_row1,
    _clamped_relu2_accurate,
    _is_row_active,
    _m5_dedup_lpt_cta,
    _m5_router_topk_row_cta,
)
from ._tile_ar import TILE_COLS_128
from ._w4a8_layer import (
    GB202_MID_M_MAX_TOKENS,
    GB202_MID_M_SMEM_LIMIT,
    GB202_SMALL_M_MAX_TOKENS,
    GB202_SMALL_M_SMEM_LIMIT,
    _csf_direct_finish_pair32,
    _csf_get_bounds_warp64,
    _csf_load_bounds_warp64,
    _csf_load_cword_pair32,
    _csf_prefetch_exc0,
    _flat,
    _ld_global_nc_l2_evict_v4_u32_ro,
    _sptr,
    query_persistent_blocks_per_sm,
)
from ._wo_router import _store_mxfp8_n32_4lane


_TINY_MAX_TOKENS = 2


def max_possible_routed_groups(
    max_tokens: int, *, experts: int = 512, top_k: int = 10, max_group_rows: int = 16
) -> int:
    """Exact mathematical upper bound on ``num_groups`` after Dedup/LPT.

    Every non-empty expert contributes at least 1 group; when ``P = max_tokens * top_k > experts``,
    the remaining ``P - experts`` pairs can create at most ``(P - experts) // max_group_rows``
    overflow groups (e.g. 160 @ M=16, 320 @ M=32, 520 @ M=64, 560 @ M=128).
    """
    p = int(max_tokens) * int(top_k)
    e = int(experts)
    g = int(max_group_rows)
    return p if p <= e else (e + (p - e) // g)


# ---------------------------------------------------------------------------
# Zero-SMEM Register-Inline 1-Bit CSF Helper for TinyDecode (4 rows/thread)
# ---------------------------------------------------------------------------


@cute.jit
def _tiny_csf_decode_4rows(
    codes_grp: Int64,
    src_rec_base: Int64,
    vo_base: Int64,
    base_p4: Uint32,
    f_lo: Uint32,
    e_lo: Uint32,
    kt_glob: Int32,
    kt_lane: Int32,
    warp_row_lo: Int32,
    r8: Int32,
    lane: Int32,
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Decode all 4 x 4 K32 UE8M0 scales for a 32-row TinyDecode warp in 1 warp-broadcast v4.u32!"""
    cw0, cw1, cw2, cw3 = ld_global_nc_v4_u32(
        codes_grp + (Int64(kt_glob) << Int64(6)) + Int64(warp_row_lo >> Int32(1))
    )
    sh4 = (r8 << Int32(2)).to(Uint32)
    b0 = byte_perm(base_p4, Uint32(0), Int32(0x0000))
    b1 = byte_perm(base_p4, Uint32(0), Int32(0x1111))
    b2 = byte_perm(base_p4, Uint32(0), Int32(0x2222))
    b3 = byte_perm(base_p4, Uint32(0), Int32(0x3333))
    s0 = b0 + ((_bfe_u32_4bit(cw0, sh4) * Uint32(0x00204081)) & Uint32(0x01010101))
    s1 = b1 + ((_bfe_u32_4bit(cw1, sh4) * Uint32(0x00204081)) & Uint32(0x01010101))
    s2 = b2 + ((_bfe_u32_4bit(cw2, sh4) * Uint32(0x00204081)) & Uint32(0x01010101))
    s3 = b3 + ((_bfe_u32_4bit(cw3, sh4) * Uint32(0x00204081)) & Uint32(0x01010101))

    f_cur = Uint32(cute.arch.shuffle_sync(f_lo, kt_lane))
    e_cur = Uint32(cute.arch.shuffle_sync(e_lo, kt_lane))
    if f_cur < e_cur:
        count = (e_cur - f_cur).to(Int32)
        my_r0 = warp_row_lo + r8
        my_r1 = my_r0 + Int32(8)
        my_r2 = my_r0 + Int32(16)
        my_r3 = my_r0 + Int32(24)
        chunk_base = Int32(0)
        while chunk_base < count:
            idx = chunk_base + lane
            my_pos = Uint32(0)
            my_val = Uint32(0)
            my_hit = Int32(0)
            if idx < count:
                entry = f_cur + idx.to(Uint32)
                my_pos = ld_global_nc_u16_zext_u32(
                    src_rec_base + (entry.to(Int64) << Int64(1))
                )
                my_val = ld_global_nc_u8(vo_base + entry.to(Int64)).to(Uint32)
                if (
                    ((my_pos.to(Int32) >> Int32(2)) ^ warp_row_lo) & Int32(-32)
                ) == Int32(0):
                    my_hit = Int32(1)
            hit_mask = cute.arch.vote_ballot_sync(my_hit != Int32(0)).to(Uint32)
            if hit_mask != Uint32(0):
                my_packed = my_pos | (my_val << Uint32(16))
                while hit_mask != Uint32(0):
                    src_l = _ctz_u32(hit_mask)
                    hit_mask = hit_mask & (hit_mask - Uint32(1))
                    packed = Uint32(cute.arch.shuffle_sync(my_packed, src_l))
                    p_pos = (packed & Uint32(0xFFFF)).to(Int32)
                    p_val = packed >> Uint32(16)
                    erow = p_pos >> Int32(2)
                    ecol = p_pos & Int32(3)
                    sh = (ecol << Int32(3)).to(Uint32)
                    clr = ~(Uint32(0xFF) << sh)
                    ins = p_val << sh
                    s0 = _selp_patch_word_eq(s0, erow, my_r0, clr, ins)
                    s1 = _selp_patch_word_eq(s1, erow, my_r1, clr, ins)
                    s2 = _selp_patch_word_eq(s2, erow, my_r2, clr, ins)
                    s3 = _selp_patch_word_eq(s3, erow, my_r3, clr, ins)
            chunk_base += Int32(32)
    return s0, s1, s2, s3


# ---------------------------------------------------------------------------
# REGIME A (M = 1..8): 0-Barrier Non-Cooperative PDL Chain
# ---------------------------------------------------------------------------


class Mistral5TinyGateDownKernel:
    """512-CTA 128-thr fused gate + down_proj (-> BF16) + zero out_latent (M=1..8, 0 barriers!).

    - ``M == 1``: 512 CTAs x 4 warps = 1 row/warp (0 atomics, 2.72 CTAs/SM -> >92% DRAM rooftop!).
    - ``M = 2..8``: 512 CTAs = 128 N16 tiles (32 gate + 96 down) x 4 split_k x 4 warps (11 K32/warp exact!).
    """

    def __init__(
        self,
        *,
        hidden_size: int = 5632,
        latent_dim: int = 1536,
        experts: int = 512,
        max_tokens: int = 8,
        use_pdl: bool = True,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.latent_dim = int(latent_dim)
        self.experts = int(experts)
        self.max_tokens = int(max_tokens)
        if self.max_tokens > 8:
            raise ValueError(
                f"Mistral5TinyGateDownKernel requires max_tokens <= 8, got {self.max_tokens}"
            )
        self.use_pdl = bool(use_pdl)
        self.threads = 128
        self.n_gate_ctas = self.experts // 4  # 128 (M==1: N4; M>=2: 32 N16 x 4 split_k)
        self.n_down_ctas = (
            self.latent_dim // 4
        )  # 384 (M==1: N4; M>=2: 96 N16 x 4 split_k)
        self.grid_ctas = self.n_gate_ctas + self.n_down_ctas  # 512
        self.smem_bytes = 2048 + 256
        self.smem_words = self.smem_bytes // 4

    @cute.jit
    def __call__(
        self,
        shortcut_in: cute.Pointer,
        gate_w: cute.Pointer,
        down_w: cute.Pointer,
        router_logits: cute.Pointer,
        latent_bf16: cute.Pointer,
        out_latent: cute.Pointer,
        partials: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            shortcut_in,
            gate_w,
            down_w,
            router_logits,
            latent_bf16,
            out_latent,
            partials,
            flags,
            rows,
        ).launch(
            grid=(self.grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=4,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        shortcut_in: cute.Pointer,
        gate_w: cute.Pointer,
        down_w: cute.Pointer,
        router_logits: cute.Pointer,
        latent_bf16: cute.Pointer,
        out_latent: cute.Pointer,
        partials: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # CTA 0..rows-1 zero out_latent [rows, latent_dim] inline (< 0.1 us -> 0 host zero_()!)
        if cta < rows:
            out_lat_base = Int64(out_latent.toint())
            n_v4 = self.latent_dim // 8  # 192
            z_i = tid
            while z_i < Int32(n_v4):
                st_global_v4_u32(
                    out_lat_base + (Int64(cta) * Int64(n_v4) + Int64(z_i)) * Int64(16),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )
                z_i += Int32(self.threads)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class TinyGDStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(TinyGDStorage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        smem_flag = cute.make_tensor(
            cute.make_ptr(
                Int32, smem_base + Int32(2048), cute.AddressSpace.smem, assumed_align=16
            ),
            cute.make_layout((8,)),
        )

        x_base = Int64(shortcut_in.toint())
        w_row_b = Int64(self.hidden_size * 2)
        is_gate = cta < Int32(self.n_gate_ctas)

        if rows == Int32(1):
            # M == 1: 512 CTAs x 4 warps = 1 row/warp (0 atomics, 2.72 CTAs/SM -> >92% DRAM!)
            s_out4 = cute.make_tensor(
                cute.make_ptr(
                    Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                ),
                cute.make_layout((4,)),
            )
            if is_gate:
                e0 = cta * Int32(4)
                a0 = _bf16_v8_dot_row1(
                    x_base,
                    Int64(gate_w.toint()) + Int64(e0 + warp) * w_row_b,
                    lane,
                    in_features=self.hidden_size,
                    group_lanes=32,
                )
                if lane == Int32(0):
                    s_out4[warp] = a0
                cute.arch.sync_threads()
                if tid == Int32(0):
                    st_global_v4_f32(
                        Int64(router_logits.toint()) + Int64(e0) * Int64(4),
                        s_out4[0],
                        s_out4[1],
                        s_out4[2],
                        s_out4[3],
                    )
            else:
                d0 = (cta - Int32(self.n_gate_ctas)) * Int32(4)
                a0 = _bf16_v8_dot_row1(
                    x_base,
                    Int64(down_w.toint()) + Int64(d0 + warp) * w_row_b,
                    lane,
                    in_features=self.hidden_size,
                    group_lanes=32,
                )
                if lane == Int32(0):
                    s_out4[warp] = a0
                cute.arch.sync_threads()
                if tid == Int32(0):
                    st_global_v2_u32(
                        Int64(latent_bf16.toint()) + Int64(d0) * Int64(2),
                        pack_f32x2_to_bfloat2(s_out4[0], s_out4[1]),
                        pack_f32x2_to_bfloat2(s_out4[2], s_out4[3]),
                    )
        else:
            # M = 2..8: 512 CTAs = 128 N16 tiles (32 gate + 96 down) x 4 split_k x 4 warps!
            # 16 K-slices total x 11 K32 = 176 K32 = 5632 EXACT!
            group = lane >> Int32(2)
            quad = lane & Int32(3)
            tile_all = cta >> Int32(2)  # 0..127 (0..31 gate, 32..127 down)
            ks_id = cta & Int32(3)  # 0..3
            local_tile = tile_all if is_gate else (tile_all - Int32(self.experts // 16))
            first_n = local_tile * Int32(16)
            w_base = Int64(gate_w.toint()) if is_gate else Int64(down_w.toint())

            k32_per_w = (self.hidden_size // 32) // 16  # 11 exact for K=5632!
            w_beg = (ks_id * Int32(4) + warp) * Int32(k32_per_w)
            row_a = first_n + group
            row_b = row_a + Int32(8)
            r0 = cutlass.min(group, rows - Int32(1))
            k_col0_b = Int64((w_beg * Int32(32) + quad * Int32(8)) * Int32(2))
            wa_p = w_base + Int64(row_a) * w_row_b + k_col0_b
            wb_p = w_base + Int64(row_b) * w_row_b + k_col0_b
            x0_p = x_base + Int64(r0) * w_row_b + k_col0_b

            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            for ks in cutlass.range_constexpr(k32_per_w):
                kb = Int64(ks * 64)
                wa0, wa1, wa2, wa3 = ld_global_nc_v4_u32(wa_p + kb)
                wb0, wb1, wb2, wb3 = ld_global_nc_v4_u32(wb_p + kb)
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

            # Reduce 4 warps -> partials [128 tiles, 4 splits, 128 floats]
            part_base = Int64(partials.toint())
            if tid < Int32(32):
                r_abs = tid >> Int32(2)  # 0..7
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
                        (Int64(tile_all) * Int64(4) + Int64(ks_id)) * Int64(128)
                        + Int64(be)
                    ) * Int64(4)
                    st_global_v4_f32(part_base + sp_off, s0, s1, s2, s3)
            fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                t_addr = Int64(flags.toint()) + Int64(tile_all) * Int64(128)
                prev_k = _atomic_add_acq_rel_gpu_i32(t_addr, Int32(1))
                if prev_k == Int32(3):
                    _st_relaxed_gpu_i32(t_addr, Int32(0))
                    smem_flag[0] = Int32(1)
                else:
                    smem_flag[0] = Int32(0)
            cute.arch.sync_threads()
            if smem_flag[0] != Int32(0):
                p0_b = part_base + Int64(tile_all) * Int64(4 * 128 * 4)
                if is_gate:
                    if tid < Int32(32):
                        r_abs = tid >> Int32(2)
                        q4 = (tid & Int32(3)) * Int32(4)
                        if r_abs < rows:
                            eo = Int64(r_abs * Int32(16) + q4) * Int64(4)
                            s0, s1, s2, s3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            for sp in cutlass.range_constexpr(4):
                                u0, u1, u2, u3 = _ld_global_cg_v4_f32(
                                    p0_b + Int64(sp * 128 * 4) + eo
                                )
                                s0, s1, s2, s3 = s0 + u0, s1 + u1, s2 + u2, s3 + u3
                            st_global_v4_f32(
                                Int64(router_logits.toint())
                                + (
                                    Int64(r_abs) * Int64(self.experts)
                                    + Int64(first_n + q4)
                                )
                                * Int64(4),
                                s0,
                                s1,
                                s2,
                                s3,
                            )
                else:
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
                                Int64(latent_bf16.toint())
                                + (
                                    Int64(r_abs) * Int64(self.latent_dim)
                                    + Int64(first_n + hn)
                                )
                                * Int64(2),
                                pack_f32x2_to_bfloat2(s0, s1),
                                pack_f32x2_to_bfloat2(s2, s3),
                                pack_f32x2_to_bfloat2(s4, s5),
                                pack_f32x2_to_bfloat2(s6, s7),
                            )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Mistral5TinyTopKKernel:
    """Zero-barrier M-CTA PDL Normalized-Sigmoid Top-10 router."""

    def __init__(
        self,
        *,
        experts: int = 512,
        top_k: int = 10,
        has_bias: bool = True,
        bias_is_bf16: bool = False,
        bias_in_logit_space: bool = True,
        ascending_tie_break: bool = True,
        active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
        use_pdl: bool = True,
    ) -> None:
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.has_bias = bool(has_bias)
        self.bias_is_bf16 = bool(bias_is_bf16)
        self.bias_in_logit_space = bool(bias_in_logit_space)
        self.ascending_tie_break = bool(ascending_tie_break)
        self.active_mode = int(active_mode)
        self.use_pdl = bool(use_pdl)
        self.threads = 128
        self.smem_words = 1024  # 4 KiB

    @cute.jit
    def __call__(
        self,
        router_logits: cute.Pointer,
        router_biases: cute.Pointer,
        valid_or_pos: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        rows: Int32,
        routed_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            router_logits,
            router_biases,
            valid_or_pos,
            topk_ids,
            topk_weights,
            rows,
            routed_scale,
        ).launch(
            grid=(rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        router_logits: cute.Pointer,
        router_biases: cute.Pointer,
        valid_or_pos: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        rows: Int32,
        routed_scale: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class TopKStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(TopKStorage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        _m5_router_topk_row_cta(
            router_logits,
            router_biases,
            topk_ids,
            topk_weights,
            smem_base,
            Int32(bidx),
            rows,
            Int32(tidx),
            routed_scale,
            Int64(valid_or_pos.toint()),
            experts=self.experts,
            top_k=self.top_k,
            num_threads=self.threads,
            has_bias=self.has_bias,
            bias_is_bf16=self.bias_is_bf16,
            bias_in_logit_space=self.bias_in_logit_space,
            ascending_tie_break=self.ascending_tie_break,
            active_mode=self.active_mode,
        )
        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Mistral5TinyFC1InlineCsfKernel:
    """In-CTA K-split <=48-reg non-cooperative TinyDecode FC1 with inline 1-bit CSF + fused clamped_relu2 -> FP16!

    - ``M <= 4``: ``N32 x 4 K-splits`` (128 thr = 4 warps/CTA, 560 CTAs @ M=1 = 2.98 CTAs/SM,
      2,240 warps, ONLY 3 K-tiles/warp & 3-lane CSF bounds load!).
    - ``M = 5..8``: ``N64 x 2 K-splits`` (128 thr = 4 warps/CTA, 2,240 CTAs @ M=8 = 11.9 CTAs/SM,
      ONLY 6 K-tiles/warp & 6-lane CSF bounds load!).
    - Reduces across in-CTA K-splits in 512 B SMEM -> ZERO ``inter.zero_()``, ZERO global atomics,
      evaluates ``clamped_relu2`` ONCE -> compact FP16 ``inter_f16 [rt, inter_local]``!
    """

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        inter_local: int = 1792,
        experts: int = 512,
        top_k: int = 10,
        max_tokens: int = 8,
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        csf_inline: bool = True,
        use_pdl: bool = True,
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
        self.csf_inline = bool(csf_inline)
        self.use_pdl = bool(use_pdl)

        self.num_warps = 4
        self.threads = 128
        self.kt13 = self.latent_dim // 128  # 12 (Flash) or 6 (Nano)
        self.k_splits = 4 if (self.max_tokens <= 4 and self.kt13 % 4 == 0) else 2
        self.n_per_cta = self.num_warps // self.k_splits  # 1 (N32) or 2 (N64)
        self.tile_n = self.n_per_cta * 32  # 32 or 64
        self.n_tiles_sub = self.inter_local // self.tile_n  # 56 or 28
        self.kt_per_warp = self.kt13 // self.k_splits  # 3 or 6
        self.nt13_rp = self.inter_local // 256  # 7
        self.w13_words = self.nt13_rp * self.kt13 * 4096
        self.sfb13_bytes = self.nt13_rp * self.kt13 * 1024
        self.smem_floats = self.num_warps * 32  # 128 floats = 512 B!
        self.max_rregcount = 48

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
        else:
            self.w1_csf_reader = None

    @cute.jit
    def __call__(
        self,
        latent_bf16: cute.Pointer,
        w1_rp: cute.Pointer,
        w1_sfb: cute.Pointer,
        alpha1: cute.Pointer,
        topk_ids: cute.Pointer,
        inter_f16: cute.Pointer,
        rows: Int32,
        clamp_scale: Float32,
        stream: cuda.CUstream,
    ):
        grid_x = rows * Int32(self.top_k * self.n_tiles_sub)
        self.kernel(
            latent_bf16,
            w1_rp,
            w1_sfb,
            alpha1,
            topk_ids,
            inter_f16,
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
        w1_sfb: cute.Pointer,
        alpha1: cute.Pointer,
        topk_ids: cute.Pointer,
        inter_f16: cute.Pointer,
        clamp_scale: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r8 = lane >> Int32(2)  # 0..7 (matches tiny_decode.py:390!)
        cgrp = lane & Int32(3)  # 0..3

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class FC1Storage:
            acc: cute.struct.Align[cute.struct.MemRange[Float32, self.smem_floats], 16]

        storage = smem.allocate(FC1Storage)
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
        sub_tile = cta - rt_idx * Int32(self.n_tiles_sub)
        eid = ld_global_cg_i32(Int64(topk_ids.toint()) + Int64(rt_idx) * Int64(4))

        if eid >= Int32(0) and eid < Int32(self.experts):
            tok = rt_idx // Int32(self.top_k)
            if const_expr(self.k_splits == 4):
                n_sub = Int32(0)
                wk = warp
            else:
                n_sub = warp >> Int32(1)
                wk = warp & Int32(1)
            n8c_glob = sub_tile * Int32(self.n_per_cta) + n_sub
            nt_rp = n8c_glob >> Int32(3)
            n8c = n8c_glob & Int32(7)
            kt_start = wk * Int32(self.kt_per_warp)

            x_base = Int64(latent_bf16.toint()) + Int64(tok) * Int64(
                self.latent_dim * 2
            )
            we_base = Int64(w1_rp.toint()) + Int64(eid) * Int64(self.w13_words * 4)
            word_off = Int64(
                n8c * Int32(128) + r8 * Int32(16) + cgrp * Int32(4)
            ) * Int64(4)

            codes_grp, src_rec_base, vo_base = Int64(0), Int64(0), Int64(0)
            base_p4, f_lo, e_lo = Uint32(0), Uint32(0), Uint32(0)
            srow_base = Int64(0)
            row_group = n8c_glob >> Int32(2)
            warp_row_lo = (n8c_glob & Int32(3)) * Int32(32)
            if const_expr(self.csf_inline):
                st1 = self.w1_csf_reader.plane.storage
                csf_base = Int64(w1_sfb.toint())
                vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
                src_rec_base = csf_base + Int64(st1.source_records)
                base_grp = (
                    csf_base
                    + Int64(st1.bases)
                    + Int64(eid * Int32(st1.rows) + row_group * Int32(128))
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
                    + Int64(st1.codes)
                    + Int64(eid) * Int64(st1.code_bytes)
                    + Int64(row_group) * Int64(128 * st1.columns // 8)
                )
                # Load ONLY the 3 (or 6) column-group bounds owned by this warp!
                if lane < Int32(self.kt_per_warp):
                    f_lo, e_lo = csf_group_bounds_nc(
                        csf_base,
                        eid,
                        row_group * Int32(st1.column_groups) + kt_start + lane,
                        page_bases_off=st1.page_bases,
                        offsets_off=st1.offsets,
                        pages=st1.pages,
                        prefixes=st1.prefixes,
                    )
            else:
                se_base = Int64(w1_sfb.toint()) + Int64(eid) * Int64(self.sfb13_bytes)
                srow_base = se_base + Int64(r8 * Int32(4) + n8c * Int32(128))

            acc0, acc1, acc2, acc3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            for kt_i in cutlass.range_constexpr(self.kt_per_warp):
                kt = kt_start + Int32(kt_i)
                col_tile = nt_rp * Int32(self.kt13) + kt
                tile_word = we_base + Int64(col_tile) * Int64(4096 * 4)
                if const_expr(self.csf_inline):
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
                else:
                    srow = srow_base + Int64(col_tile) * Int64(1024)
                    sv0 = ld_global_nc_u32(srow)
                    sv1 = ld_global_nc_u32(srow + Int64(32))
                    sv2 = ld_global_nc_u32(srow + Int64(64))
                    sv3 = ld_global_nc_u32(srow + Int64(96))

                d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                for k32 in cutlass.range_constexpr(4):
                    if const_expr(self.canonical_presplit):
                        ax_lo = x_base + (
                            Int64(kt * Int32(128))
                            + Int64(k32 * 32)
                            + Int64(cgrp * Int32(4))
                        ) * Int64(2)
                        b0, b1 = ld_global_nc_v2_u32(ax_lo)
                        b2, b3 = ld_global_nc_v2_u32(ax_lo + Int64(32))
                        x0 = cvt_bf16x2_to_f16x2(b0)
                        x1 = cvt_bf16x2_to_f16x2(b1)
                        x2 = cvt_bf16x2_to_f16x2(b2)
                        x3 = cvt_bf16x2_to_f16x2(b3)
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
                        tile_word + Int64(k32 * 4096) + word_off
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

            # Coalesced single-cache-line epilogue: reduce in-CTA K-splits + clamped_relu2 ONCE -> inter_f16!
            n_pairs = self.tile_n // 2  # 16 (N32) or 32 (N64)
            if tid < Int32(n_pairs):
                a1_sc = ld_global_nc_f32(Int64(alpha1.toint()) + Int64(eid) * Int64(4))
                inv_clamp = Float32(1.0) / clamp_scale
                if const_expr(self.k_splits == 4):
                    ch0 = tid * Int32(2)
                    v0 = (
                        s_acc[ch0]
                        + s_acc[ch0 + Int32(32)]
                        + s_acc[ch0 + Int32(64)]
                        + s_acc[ch0 + Int32(96)]
                    )
                    v1 = (
                        s_acc[ch0 + Int32(1)]
                        + s_acc[ch0 + Int32(33)]
                        + s_acc[ch0 + Int32(65)]
                        + s_acc[ch0 + Int32(97)]
                    )
                else:
                    ns_e = tid >> Int32(4)
                    ch0 = (tid & Int32(15)) * Int32(2)
                    b_s = ns_e * Int32(64) + ch0
                    v0 = s_acc[b_s] + s_acc[b_s + Int32(32)]
                    v1 = s_acc[b_s + Int32(1)] + s_acc[b_s + Int32(33)]
                f0 = _clamped_relu2_accurate(
                    a1_sc * v0, clamp_scale, inv_clamp, round_before_square=True
                )
                f1 = _clamped_relu2_accurate(
                    a1_sc * v1, clamp_scale, inv_clamp, round_before_square=True
                )
                ibase = Int64(inter_f16.toint()) + Int64(rt_idx) * Int64(
                    self.inter_local * 2
                )
                st_global_u32(
                    ibase
                    + Int64(sub_tile * Int32(self.tile_n) + tid * Int32(2)) * Int64(2),
                    pack_f32x2_to_f16x2(f0, f1),
                )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Mistral5TinyFC2InlineCsfKernel:
    """Zero-tanh <=48-reg non-cooperative TinyDecode FC2 with inline 1-bit CSF + PDL L2 prefetch!"""

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        inter_local: int = 1792,
        experts: int = 512,
        top_k: int = 10,
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        csf_inline: bool = True,
        use_pdl: bool = True,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.inter_local = int(inter_local)
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.weight_pack = normalize_w4a8_weight_pack(weight_pack)
        self.canonical_presplit = (
            self.weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        )
        self.csf_inline = bool(csf_inline)
        self.use_pdl = bool(use_pdl)

        self.threads = 256
        self.nt2 = self.latent_dim // 256  # 6
        self.kt2 = self.inter_local // 128  # 14
        self.fc2_kt_per_task = 2
        self.fc2_ktg = self.kt2 // self.fc2_kt_per_task  # 7
        self.fc2_per_rt = self.nt2 * self.fc2_ktg  # 42
        self.w2_words = self.nt2 * self.kt2 * 4096
        self.sfb2_bytes = self.nt2 * self.kt2 * 1024
        self.act_smem_words = self.fc2_kt_per_task * 64  # 128 u32 = 512 B!
        self.max_rregcount = 48

        if self.csf_inline:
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
            self.w2_csf_reader = None

    @cute.jit
    def __call__(
        self,
        inter_f16: cute.Pointer,
        w2_rp: cute.Pointer,
        w2_sfb: cute.Pointer,
        alpha2: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        out_latent: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = rows * Int32(self.top_k * self.fc2_per_rt)
        self.kernel(
            inter_f16,
            w2_rp,
            w2_sfb,
            alpha2,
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
        w2_rp: cute.Pointer,
        w2_sfb: cute.Pointer,
        alpha2: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        out_latent: cute.Pointer,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        n8c = tid >> Int32(5)  # 0..7
        lane = tid & Int32(31)
        r8 = lane >> Int32(2)  # 0..7
        cgrp = lane & Int32(3)  # 0..3

        rt_idx = cta // Int32(self.fc2_per_rt)
        rem = cta - rt_idx * Int32(self.fc2_per_rt)
        nt = rem // Int32(self.fc2_ktg)
        ktg = rem - nt * Int32(self.fc2_ktg)

        eid = ld_global_cg_i32(Int64(topk_ids.toint()) + Int64(rt_idx) * Int64(4))
        route_active = (eid >= Int32(0)) and (eid < Int32(self.experts))
        safe_eid = eid if route_active else Int32(0)
        we_base = Int64(w2_rp.toint()) + Int64(safe_eid) * Int64(self.w2_words * 4)
        word_off = Int64(n8c * Int32(128) + r8 * Int32(16) + cgrp * Int32(4)) * Int64(4)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class FC2Storage:
            act_words: cute.struct.Align[
                cute.struct.MemRange[Uint32, self.act_smem_words], 16
            ]

        storage = smem.allocate(FC2Storage)
        act_smem_base = shared_ptr_to_u32(storage.act_words.data_ptr())

        # PDL L2 prefetch of first W2 weight tile while K2 finishes!
        if const_expr(self.use_pdl):
            if route_active:
                kt0 = ktg * Int32(self.fc2_kt_per_task)
                col_tile0 = nt * Int32(self.kt2) + kt0
                tile_word0 = we_base + Int64(col_tile0) * Int64(4096 * 4)
                if (tid & Int32(7)) == Int32(0):
                    for k32 in cutlass.range_constexpr(4):
                        prefetch_global_l2(tile_word0 + Int64(k32 * 4096) + word_off)
            cute.arch.griddepcontrol_wait()

        if route_active:
            # Stage 256 pre-activated FP16 elements (512 B) via 32 x 16B coalesced loads (0 tanh!)
            if tid < Int32(32):
                kt_base_elems = ktg * Int32(self.fc2_kt_per_task * 128)
                g_addr = Int64(inter_f16.toint()) + (
                    Int64(rt_idx) * Int64(self.inter_local)
                    + Int64(kt_base_elems + tid * Int32(8))
                ) * Int64(2)
                v0, v1, v2, v3 = ld_global_v4_u32(g_addr)
                st_shared_v4_u32(act_smem_base + tid * Int32(16), v0, v1, v2, v3)
            cute.arch.sync_threads()

            tok = rt_idx // Int32(self.top_k)
            rw = ld_global_cg_f32(
                Int64(topk_weights.toint()) + Int64(rt_idx) * Int64(4)
            )
            a2_sc = ld_global_nc_f32(Int64(alpha2.toint()) + Int64(safe_eid) * Int64(4))
            scale_out = a2_sc * rw

            codes_grp, src_rec_base, vo_base = Int64(0), Int64(0), Int64(0)
            base_p4, f_lo, e_lo = Uint32(0), Uint32(0), Uint32(0)
            srow_base = Int64(0)
            n8c_glob = nt * Int32(8) + n8c
            row_group = n8c_glob >> Int32(2)
            warp_row_lo = (n8c_glob & Int32(3)) * Int32(32)
            if const_expr(self.csf_inline):
                st2 = self.w2_csf_reader.plane.storage
                csf_base = Int64(w2_sfb.toint())
                vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
                src_rec_base = csf_base + Int64(st2.source_records)
                base_grp = (
                    csf_base
                    + Int64(st2.bases)
                    + Int64(safe_eid * Int32(st2.rows) + row_group * Int32(128))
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
                    + Int64(st2.codes)
                    + Int64(safe_eid) * Int64(st2.code_bytes)
                    + Int64(row_group) * Int64(128 * st2.columns // 8)
                )
                # Load ONLY the 2 column-group bounds owned by this CTA (7x fewer loads!)
                kt0_c = ktg * Int32(self.fc2_kt_per_task)
                if lane < Int32(self.fc2_kt_per_task):
                    f_lo, e_lo = csf_group_bounds_nc(
                        csf_base,
                        safe_eid,
                        row_group * Int32(st2.column_groups) + kt0_c + lane,
                        page_bases_off=st2.page_bases,
                        offsets_off=st2.offsets,
                        pages=st2.pages,
                        prefixes=st2.prefixes,
                    )
            else:
                se_base = Int64(w2_sfb.toint()) + Int64(safe_eid) * Int64(
                    self.sfb2_bytes
                )
                srow_base = se_base + Int64(r8 * Int32(4) + n8c * Int32(128))

            acc0, acc1, acc2, acc3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            for kt_i in cutlass.range_constexpr(self.fc2_kt_per_task):
                kt = ktg * Int32(self.fc2_kt_per_task) + Int32(kt_i)
                col_tile = nt * Int32(self.kt2) + kt
                tile_word = we_base + Int64(col_tile) * Int64(4096 * 4)
                tile_smem_base = act_smem_base + Int32(kt_i * 256)
                if const_expr(self.csf_inline):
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
                else:
                    srow = srow_base + Int64(col_tile) * Int64(1024)
                    sv0 = ld_global_nc_u32(srow)
                    sv1 = ld_global_nc_u32(srow + Int64(32))
                    sv2 = ld_global_nc_u32(srow + Int64(64))
                    sv3 = ld_global_nc_u32(srow + Int64(96))

                d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                for k32 in cutlass.range_constexpr(4):
                    if const_expr(self.canonical_presplit):
                        sm_lo = tile_smem_base + Int32(k32 * 64) + cgrp * Int32(8)
                        x0, x1 = ld_shared_v2_u32(sm_lo)
                        x2, x3 = ld_shared_v2_u32(sm_lo + Int32(32))
                    else:
                        x0, x1, x2, x3 = ld_shared_v4_u32(
                            tile_smem_base + Int32(k32 * 64) + cgrp * Int32(16)
                        )
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(
                        tile_word + Int64(k32 * 4096) + word_off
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

            acc0 = warp_reduce(acc0, lambda a, b: a + b, width=4) * scale_out
            acc1 = warp_reduce(acc1, lambda a, b: a + b, width=4) * scale_out
            acc2 = warp_reduce(acc2, lambda a, b: a + b, width=4) * scale_out
            acc3 = warp_reduce(acc3, lambda a, b: a + b, width=4) * scale_out
            o0 = Float32(cute.arch.shuffle_sync_bfly(acc0, offset=4))
            o1 = Float32(cute.arch.shuffle_sync_bfly(acc1, offset=4))
            o2 = Float32(cute.arch.shuffle_sync_bfly(acc2, offset=4))
            o3 = Float32(cute.arch.shuffle_sync_bfly(acc3, offset=4))
            if cgrp == Int32(0) and ((r8 & Int32(1)) == Int32(0)):
                ob = Int64(out_latent.toint()) + Int64(tok) * Int64(self.latent_dim * 2)
                p2 = nt * Int32(256) + n8c * Int32(32) + r8
                scatter_add_bf16x2(ob + Int64(p2) * Int64(2), acc0, o0)
                scatter_add_bf16x2(ob + Int64(p2 + Int32(8)) * Int64(2), acc1, o1)
                scatter_add_bf16x2(ob + Int64(p2 + Int32(16)) * Int64(2), acc2, o2)
                scatter_add_bf16x2(ob + Int64(p2 + Int32(24)) * Int64(2), acc3, o3)

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# REGIME B (M = 9..128): 0-Barrier Non-Cooperative Exact-Grid PDL Chain
# ---------------------------------------------------------------------------


@cute.jit
def _bf16_smallm_k64_n16_cta(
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
) -> None:
    """Compact 3-stage K64 SMEM BF16 TC GEMM for M=9..16 gate (12,288 B SMEM!)."""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    first_n = n16_tile * Int32(16)
    x_base = Int64(x_ptr.toint())
    w_base = Int64(w_ptr.toint())
    out_base = Int64(out_ptr.toint())
    part_base = Int64(partials_ptr.toint())
    flag_base = Int64(flags_ptr.toint())
    x_row_b = Int64(in_features * 2)
    w_row_b = Int64(in_features * 2)
    l2_pol = create_l2_evict_first_policy()
    m_tiles = (rows + Int32(7)) >> Int32(3)

    total_k64 = in_features // 64
    k_beg = (k_split * Int32(total_k64)) // Int32(split_k)
    k_end = ((k_split + Int32(1)) * Int32(total_k64)) // Int32(split_k)
    n_k = k_end - k_beg
    w_bytes = 2048
    st_stride = 4096
    rl = tid >> Int32(3)
    cp_c16 = tid & Int32(7)
    sw = (rl << Int32(7)) + ((cp_c16 ^ (rl & Int32(7))) << Int32(4))
    g_sw_w = group << Int32(4)

    has_mt1 = rows > Int32(8)
    r_s0 = cutlass.min(group, rows - Int32(1))
    r_s1 = cutlass.min(Int32(8) + group, rows - Int32(1))
    g_sw_x0 = (r_s0 & Int32(7)) << Int32(4)
    g_sw_x1 = (r_s1 & Int32(7)) << Int32(4)

    for pre_s in cutlass.range_constexpr(2):
        if Int32(pre_s) < n_k:
            st_ptr = smem_base + Int32(pre_s * st_stride)
            col_b = Int64((k_beg + Int32(pre_s)) * Int32(128) + (cp_c16 << Int32(4)))
            cp_async4_shared_global_l2hint(
                st_ptr + sw, w_base + Int64(first_n + rl) * w_row_b + col_b, l2_pol
            )
            if rl < rows:
                cp_async4_shared_global_l2hint(
                    st_ptr + Int32(w_bytes) + sw,
                    x_base + Int64(rl) * x_row_b + col_b,
                    l2_pol,
                )
            cute.arch.cp_async_commit_group()

    a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    warp_k = warp & Int32(1)
    warp_m = warp >> Int32(1)
    r_sm = r_s0 if warp_m == Int32(0) else r_s1
    g_sw_xm = g_sw_x0 if warp_m == Int32(0) else g_sw_x1
    active_m = (warp_m == Int32(0)) or has_mt1
    off_base = (warp_k << Int32(6)) + (quad << Int32(4))
    off_w = off_base ^ g_sw_w
    off_x = off_base ^ g_sw_xm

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
            col_b = Int64((k_beg + pf_step) * Int32(128) + (cp_c16 << Int32(4)))
            cp_async4_shared_global_l2hint(
                pf_ptr + sw, w_base + Int64(first_n + rl) * w_row_b + col_b, l2_pol
            )
            if rl < rows:
                cp_async4_shared_global_l2hint(
                    pf_ptr + Int32(w_bytes) + sw,
                    x_base + Int64(rl) * x_row_b + col_b,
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

        if active_m:
            wa0, wa1, wa2, wa3 = ld_shared_v4_u32(cur_ptr + (group << Int32(7)) + off_w)
            wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
                cur_ptr + ((group + Int32(8)) << Int32(7)) + off_w
            )
            x0, x1, x2, x3 = ld_shared_v4_u32(
                cur_ptr + Int32(w_bytes) + (r_sm << Int32(7)) + off_x
            )
            a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                a00, a01, a02, a03, wa0, wb0, wa1, wb1, x0, x1
            )
            a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                a00, a01, a02, a03, wa2, wb2, wa3, wb3, x2, x3
            )
        cute.arch.sync_threads()
        step += Int32(1)
        cur_st += Int32(1)
        if cur_st == Int32(3):
            cur_st = Int32(0)

    ep_smem = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((4 * 128,)),
    )
    r_lo = quad * Int32(2)
    wb_s = warp * Int32(128)
    ep_smem[wb_s + r_lo * Int32(16) + group] = a00
    ep_smem[wb_s + (r_lo + Int32(1)) * Int32(16) + group] = a01
    ep_smem[wb_s + r_lo * Int32(16) + group + Int32(8)] = a02
    ep_smem[wb_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = a03
    cute.arch.sync_threads()

    if tid < Int32(64):
        r_abs = tid >> Int32(2)
        q4 = (tid & Int32(3)) * Int32(4)
        if r_abs < rows:
            mt_c = r_abs >> Int32(3)
            lr = r_abs & Int32(7)
            be = mt_c * Int32(256) + lr * Int32(16) + q4
            sp_off = (
                (Int64(n16_tile) * Int64(split_k) + Int64(k_split)) * Int64(m_tiles)
                + Int64(mt_c)
            ) * Int64(128) + Int64(lr * Int32(16) + q4)
            st_global_v4_f32(
                part_base + sp_off * Int64(4),
                ep_smem[be] + ep_smem[be + Int32(128)],
                ep_smem[be + Int32(1)] + ep_smem[be + Int32(129)],
                ep_smem[be + Int32(2)] + ep_smem[be + Int32(130)],
                ep_smem[be + Int32(3)] + ep_smem[be + Int32(131)],
            )
    fence_acq_rel_gpu()
    cute.arch.sync_threads()
    if tid == Int32(0):
        t_addr = flag_base + Int64(n16_tile) * Int64(128)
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
        sp_stride_b = Int64(m_tiles) * Int64(128 * 4)
        mt_r = warp
        while mt_r < m_tiles:
            lr = lane >> Int32(2)
            q4 = (lane & Int32(3)) * Int32(4)
            r_abs = mt_r * Int32(8) + lr
            if r_abs < rows:
                e_off = Int64(mt_r * Int32(128) + lr * Int32(16) + q4) * Int64(4)
                s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                for sp in cutlass.range_constexpr(split_k):
                    v0, v1, v2, v3 = _ld_global_cg_v4_f32(
                        tile_sp_base + Int64(sp) * sp_stride_b + e_off
                    )
                    s0, s1, s2, s3 = s0 + v0, s1 + v1, s2 + v2, s3 + v3
                st_global_v4_f32(
                    out_base
                    + (Int64(r_abs) * Int64(out_features) + Int64(first_n + q4))
                    * Int64(4),
                    s0,
                    s1,
                    s2,
                    s3,
                )
            mt_r += Int32(4)
        cute.arch.sync_threads()


@cute.jit
def _bf16_smallm_k64_n32_down_cta(
    x_ptr: cute.Pointer,
    w_ptr: cute.Pointer,
    out_fp8_ptr: cute.Pointer,
    out_sf_ptr: cute.Pointer,
    partials_ptr: cute.Pointer,
    flags_ptr: cute.Pointer,
    smem_base: Int32,
    smem_flag: cute.Tensor,
    n32_tile: Int32,
    k_split: Int32,
    tid: Int32,
    rows: Int32,
    *,
    in_features: cutlass.Constexpr[int],
    out_features: cutlass.Constexpr[int],
    split_k: cutlass.Constexpr[int],
) -> None:
    """Compact 2-stage K64 SMEM BF16 TC GEMM for M=9..16 down_proj -> MXFP8."""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    first_n = n32_tile * Int32(32)
    x_base = Int64(x_ptr.toint())
    w_base = Int64(w_ptr.toint())
    out_fp8_base = Int64(out_fp8_ptr.toint())
    out_sf_base = Int64(out_sf_ptr.toint())
    part_base = Int64(partials_ptr.toint())
    flag_base = Int64(flags_ptr.toint())
    x_row_b = Int64(in_features * 2)
    w_row_b = Int64(in_features * 2)
    l2_pol = create_l2_evict_first_policy()
    m_tiles = (rows + Int32(7)) >> Int32(3)

    total_k64 = in_features // 64
    k_beg = (k_split * Int32(total_k64)) // Int32(split_k)
    k_end = ((k_split + Int32(1)) * Int32(total_k64)) // Int32(split_k)
    n_k = k_end - k_beg
    w_bytes = 4096
    st_stride = 6144
    rl = tid >> Int32(3)
    cp_c16 = tid & Int32(7)
    sw = (rl << Int32(7)) + ((cp_c16 ^ (rl & Int32(7))) << Int32(4))
    g_sw_w = group << Int32(4)

    has_mt1 = rows > Int32(8)
    r_s0 = cutlass.min(group, rows - Int32(1))
    r_s1 = cutlass.min(Int32(8) + group, rows - Int32(1))
    g_sw_x0 = (r_s0 & Int32(7)) << Int32(4)
    g_sw_x1 = (r_s1 & Int32(7)) << Int32(4)

    k0_b = Int64(k_beg * Int32(128) + (cp_c16 << Int32(4)))
    cp_async4_shared_global_l2hint(
        smem_base + sw, w_base + Int64(first_n + rl) * w_row_b + k0_b, l2_pol
    )
    cp_async4_shared_global_l2hint(
        smem_base + Int32(2048) + sw,
        w_base + Int64(first_n + Int32(16) + rl) * w_row_b + k0_b,
        l2_pol,
    )
    if rl < rows:
        cp_async4_shared_global_l2hint(
            smem_base + Int32(w_bytes) + sw, x_base + Int64(rl) * x_row_b + k0_b, l2_pol
        )
    cute.arch.cp_async_commit_group()

    warp_k = warp & Int32(1)
    warp_n = warp >> Int32(1)
    n_off_b = warp_n * Int32(2048)
    off_base = (warp_k << Int32(6)) + (quad << Int32(4))
    off_w = off_base ^ g_sw_w
    off_x0 = off_base ^ g_sw_x0
    off_x1 = off_base ^ g_sw_x1

    a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    step = Int32(0)
    cur_st = Int32(0)
    while step < n_k:
        cur_ptr = smem_base + cur_st * Int32(st_stride)
        pf_step = step + Int32(1)
        pf_st = Int32(1) - cur_st
        if pf_step < n_k:
            pf_ptr = smem_base + pf_st * Int32(st_stride)
            kb = Int64((k_beg + pf_step) * Int32(128) + (cp_c16 << Int32(4)))
            cp_async4_shared_global_l2hint(
                pf_ptr + sw, w_base + Int64(first_n + rl) * w_row_b + kb, l2_pol
            )
            cp_async4_shared_global_l2hint(
                pf_ptr + Int32(2048) + sw,
                w_base + Int64(first_n + Int32(16) + rl) * w_row_b + kb,
                l2_pol,
            )
            if rl < rows:
                cp_async4_shared_global_l2hint(
                    pf_ptr + Int32(w_bytes) + sw,
                    x_base + Int64(rl) * x_row_b + kb,
                    l2_pol,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        wa0, wa1, wa2, wa3 = ld_shared_v4_u32(
            cur_ptr + n_off_b + (group << Int32(7)) + off_w
        )
        wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
            cur_ptr + n_off_b + ((group + Int32(8)) << Int32(7)) + off_w
        )
        x0, x1, x2, x3 = ld_shared_v4_u32(
            cur_ptr + Int32(w_bytes) + (r_s0 << Int32(7)) + off_x0
        )
        a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
            a00, a01, a02, a03, wa0, wb0, wa1, wb1, x0, x1
        )
        a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
            a00, a01, a02, a03, wa2, wb2, wa3, wb3, x2, x3
        )
        if has_mt1:
            y0, y1, y2, y3 = ld_shared_v4_u32(
                cur_ptr + Int32(w_bytes) + (r_s1 << Int32(7)) + off_x1
            )
            a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                a10, a11, a12, a13, wa0, wb0, wa1, wb1, y0, y1
            )
            a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                a10, a11, a12, a13, wa2, wb2, wa3, wb3, y2, y3
            )
        cute.arch.sync_threads()
        step += Int32(1)
        cur_st = pf_st

    ep_smem = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((1024,)),
    )
    r_lo = quad * Int32(2)
    c_off = warp_n * Int32(16) + group
    k0_s = warp_k * Int32(256)
    ep_smem[k0_s + r_lo * Int32(32) + c_off] = a00
    ep_smem[k0_s + (r_lo + Int32(1)) * Int32(32) + c_off] = a01
    ep_smem[k0_s + r_lo * Int32(32) + c_off + Int32(8)] = a02
    ep_smem[k0_s + (r_lo + Int32(1)) * Int32(32) + c_off + Int32(8)] = a03
    if has_mt1:
        k1_s = Int32(512) + warp_k * Int32(256)
        ep_smem[k1_s + r_lo * Int32(32) + c_off] = a10
        ep_smem[k1_s + (r_lo + Int32(1)) * Int32(32) + c_off] = a11
        ep_smem[k1_s + r_lo * Int32(32) + c_off + Int32(8)] = a12
        ep_smem[k1_s + (r_lo + Int32(1)) * Int32(32) + c_off + Int32(8)] = a13
    cute.arch.sync_threads()

    r_abs = tid >> Int32(3)
    c4 = (tid & Int32(7)) * Int32(4)
    if r_abs < rows:
        mt_c = r_abs >> Int32(3)
        lr = r_abs & Int32(7)
        be = mt_c * Int32(512) + lr * Int32(32) + c4
        sp_off = (
            (Int64(n32_tile) * Int64(split_k) + Int64(k_split)) * Int64(m_tiles)
            + Int64(mt_c)
        ) * Int64(256) + Int64(lr * Int32(32) + c4)
        st_global_v4_f32(
            part_base + sp_off * Int64(4),
            ep_smem[be] + ep_smem[be + Int32(256)],
            ep_smem[be + Int32(1)] + ep_smem[be + Int32(257)],
            ep_smem[be + Int32(2)] + ep_smem[be + Int32(258)],
            ep_smem[be + Int32(3)] + ep_smem[be + Int32(259)],
        )
    fence_acq_rel_gpu()
    cute.arch.sync_threads()
    if tid == Int32(0):
        t_addr = flag_base + Int64(n32_tile) * Int64(128)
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
        sp_stride_b = Int64(m_tiles) * Int64(256 * 4)
        mt_r = warp
        while mt_r < m_tiles:
            lr = lane >> Int32(2)
            q4 = lane & Int32(3)
            r_abs = mt_r * Int32(8) + lr
            s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            s4, s5, s6, s7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if r_abs < rows:
                e_off0 = Int64(
                    mt_r * Int32(256) + lr * Int32(32) + q4 * Int32(8)
                ) * Int64(4)
                for sp in cutlass.range_constexpr(split_k):
                    v0, v1, v2, v3 = _ld_global_cg_v4_f32(
                        tile_sp_base + Int64(sp) * sp_stride_b + e_off0
                    )
                    v4, v5, v6, v7 = _ld_global_cg_v4_f32(
                        tile_sp_base + Int64(sp) * sp_stride_b + e_off0 + Int64(16)
                    )
                    s0, s1, s2, s3 = s0 + v0, s1 + v1, s2 + v2, s3 + v3
                    s4, s5, s6, s7 = s4 + v4, s5 + v5, s6 + v6, s7 + v7
                s0, s1 = unpack_bf16x2(pack_f32x2_to_bfloat2(s0, s1))
                s2, s3 = unpack_bf16x2(pack_f32x2_to_bfloat2(s2, s3))
                s4, s5 = unpack_bf16x2(pack_f32x2_to_bfloat2(s4, s5))
                s6, s7 = unpack_bf16x2(pack_f32x2_to_bfloat2(s6, s7))
            _store_mxfp8_n32_4lane(
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                out_fp8_base,
                out_sf_base,
                r_abs,
                rows,
                out_features,
                first_n,
                q4,
            )
            mt_r += Int32(4)
        cute.arch.sync_threads()


class Mistral5MidGateDownMxKernel:
    """Zero-barrier non-cooperative 1-task-per-CTA gate + down_proj (-> MXFP8) for M=9..128."""

    def __init__(
        self,
        *,
        hidden_size: int = 5632,
        latent_dim: int = 1536,
        experts: int = 512,
        max_tokens: int = 64,
        use_pdl: bool = True,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.latent_dim = int(latent_dim)
        self.experts = int(experts)
        self.max_tokens = int(max_tokens)
        self.use_pdl = bool(use_pdl)
        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.threads = 128 if self.is_small_m else 256
        self.sk_gate = 4 if self.is_small_m else 2
        self.sk_down = 8 if self.is_small_m else 4
        self.n16_gate = self.experts // 16
        self.n32_down = self.latent_dim // 32
        self.n_gate_tasks = self.n16_gate * self.sk_gate
        self.n_down_tasks = self.n32_down * self.sk_down
        self.grid_ctas = self.n_gate_tasks + self.n_down_tasks
        self.max_rregcount = 64 if self.is_small_m else 80
        work_smem = (
            12_288 if self.is_small_m else (36_864 if self.max_tokens <= 64 else 40_960)
        )
        self.ctrl_offset = align_up(work_smem, 128)
        self.smem_bytes = align_up(self.ctrl_offset + 128, 256)
        self.smem_words = self.smem_bytes // 4

    @cute.jit
    def __call__(
        self,
        shortcut_in: cute.Pointer,
        gate_w: cute.Pointer,
        down_w: cute.Pointer,
        router_logits: cute.Pointer,
        latent_fp8: cute.Pointer,
        latent_sf: cute.Pointer,
        gate_partials: cute.Pointer,
        down_partials: cute.Pointer,
        p1_flags: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            shortcut_in,
            gate_w,
            down_w,
            router_logits,
            latent_fp8,
            latent_sf,
            gate_partials,
            down_partials,
            p1_flags,
            rows,
        ).launch(
            grid=(self.grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        shortcut_in: cute.Pointer,
        gate_w: cute.Pointer,
        down_w: cute.Pointer,
        router_logits: cute.Pointer,
        latent_fp8: cute.Pointer,
        latent_sf: cute.Pointer,
        gate_partials: cute.Pointer,
        down_partials: cute.Pointer,
        p1_flags: cute.Pointer,
        rows: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class MidGDStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(MidGDStorage)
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
        down_flags_ptr = cute.make_ptr(
            Int32,
            Int64(p1_flags.toint()) + Int64((self.n16_gate + 4) * 128),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )

        if cta < Int32(self.n_gate_tasks):
            g_tile = cta // Int32(self.sk_gate)
            g_ks = cta - g_tile * Int32(self.sk_gate)
            if const_expr(self.is_small_m):
                _bf16_smallm_k64_n16_cta(
                    shortcut_in,
                    gate_w,
                    router_logits,
                    gate_partials,
                    p1_flags,
                    smem_base,
                    smem_flag,
                    g_tile,
                    g_ks,
                    tid,
                    rows,
                    in_features=self.hidden_size,
                    out_features=self.experts,
                    split_k=self.sk_gate,
                )
            else:
                _bf16_gemm_n16_cta(
                    shortcut_in,
                    gate_w,
                    router_logits,
                    gate_partials,
                    p1_flags,
                    smem_base,
                    smem_flag,
                    g_tile,
                    g_ks,
                    tid,
                    rows,
                    in_features=self.hidden_size,
                    out_features=self.experts,
                    split_k=self.sk_gate,
                    is_small_m=False,
                    max_tokens=self.max_tokens,
                    out_is_f32=True,
                )
        else:
            d_idx = cta - Int32(self.n_gate_tasks)
            d_tile = d_idx // Int32(self.sk_down)
            d_ks = d_idx - d_tile * Int32(self.sk_down)
            if const_expr(self.is_small_m):
                _bf16_smallm_k64_n32_down_cta(
                    shortcut_in,
                    down_w,
                    latent_fp8,
                    latent_sf,
                    down_partials,
                    down_flags_ptr,
                    smem_base,
                    smem_flag,
                    d_tile,
                    d_ks,
                    tid,
                    rows,
                    in_features=self.hidden_size,
                    out_features=self.latent_dim,
                    split_k=self.sk_down,
                )
            else:
                _bf16_gemm_n32_cta(
                    shortcut_in,
                    down_w,
                    latent_fp8,
                    latent_sf,
                    down_partials,
                    down_flags_ptr,
                    smem_base,
                    smem_flag,
                    d_tile,
                    d_ks,
                    tid,
                    rows,
                    Float32(16.0),
                    Float32(1.0 / 16.0),
                    in_features=self.hidden_size,
                    out_features=self.latent_dim,
                    split_k=self.sk_down,
                    is_small_m=False,
                    max_tokens=self.max_tokens,
                    epilogue_kind=1,
                )
        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Mistral5MidDedupLptKernel:
    """Zero-barrier 1-CTA PDL O(1) Dedup + LPT sorting kernel."""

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
        self.smem_words = 3072  # 12 KiB

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Pointer,
        group_expert: cute.Pointer,
        group_offset: cute.Pointer,
        group_count: cute.Pointer,
        pair_ids: cute.Pointer,
        tok_ids: cute.Pointer,
        route_meta: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            topk_ids,
            group_expert,
            group_offset,
            group_count,
            pair_ids,
            tok_ids,
            route_meta,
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
        group_expert: cute.Pointer,
        group_offset: cute.Pointer,
        group_count: cute.Pointer,
        pair_ids: cute.Pointer,
        tok_ids: cute.Pointer,
        route_meta: cute.Pointer,
        rows: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class DedupStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(DedupStorage)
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
            Int32(tidx),
            experts=self.experts,
            top_k=self.top_k,
            max_group_rows=self.max_group_rows,
            num_threads=self.threads,
            is_small_m=self.is_small_m,
        )
        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Mistral5MidFC1ExactGridKernel:
    """Zero-barrier 1-tile-per-CTA exact-grid W4A8 FC1 with inline 1-bit CSF (<=80/96 regs!)."""

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        inter_local: int = 1792,
        experts: int = 512,
        top_k: int = 10,
        max_tokens: int = 64,
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        csf_inline: bool = True,
        use_pdl: bool = True,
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
        self.csf_inline = bool(csf_inline)
        self.use_pdl = bool(use_pdl)

        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.num_warps = 4 if self.is_small_m else 8
        self.threads = self.num_warps * 32
        self.max_group_rows = 8 if self.is_small_m else 16
        self.max_rregcount = 80 if self.is_small_m else 96

        self.n_tiles_fc1_n256 = self.inter_local // 256
        self.n_tiles_fc1_n128 = self.inter_local // 128  # 14
        self.k_slices_fc1 = self.latent_dim // 128  # 12
        self.max_groups = max_possible_routed_groups(
            self.max_tokens,
            experts=self.experts,
            top_k=self.top_k,
            max_group_rows=self.max_group_rows,
        )
        self.grid_ctas = self.max_groups * self.n_tiles_fc1_n128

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
        else:
            self.w1_csf_reader = None

        # Only needs num_warps * 256 floats (4 KiB SmallM / 8 KiB MidM) + 256 B ids -> 4-6 CTAs/SM!
        self.ctrl_offset = align_up(self.num_warps * 256 * 4, 128)
        self.smem_bytes = align_up(self.ctrl_offset + 256, 256)
        self.smem_words = self.smem_bytes // 4

    @cute.jit
    def __call__(
        self,
        latent_fp8: cute.Pointer,
        latent_sf: cute.Pointer,
        w1_rp: cute.Pointer,
        w1_sfb: cute.Pointer,
        alpha1: cute.Pointer,
        moe_inter_fp8: cute.Pointer,
        moe_inter_sf: cute.Pointer,
        group_expert: cute.Pointer,
        group_offset: cute.Pointer,
        group_count: cute.Pointer,
        pair_ids: cute.Pointer,
        tok_ids: cute.Pointer,
        route_meta: cute.Pointer,
        clamp_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            latent_fp8,
            latent_sf,
            w1_rp,
            w1_sfb,
            alpha1,
            moe_inter_fp8,
            moe_inter_sf,
            group_expert,
            group_offset,
            group_count,
            pair_ids,
            tok_ids,
            route_meta,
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
        w1_sfb: cute.Pointer,
        alpha1: cute.Pointer,
        moe_inter_fp8: cute.Pointer,
        moe_inter_sf: cute.Pointer,
        group_expert: cute.Pointer,
        group_offset: cute.Pointer,
        group_count: cute.Pointer,
        pair_ids: cute.Pointer,
        tok_ids: cute.Pointer,
        route_meta: cute.Pointer,
        clamp_scale: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        num_groups = ld_global_cg_i32(Int64(route_meta.toint()))
        g_idx = cta // Int32(self.n_tiles_fc1_n128)
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class MidFC1Storage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(MidFC1Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        pair_ids_smem = smem_base + Int32(self.ctrl_offset)
        tok_ids_smem = smem_base + Int32(self.ctrl_offset + 64)

        if g_idx < num_groups:
            n128_tile = cta - g_idx * Int32(self.n_tiles_fc1_n128)
            expert = ld_global_cg_i32(
                Int64(group_expert.toint()) + Int64(g_idx) * Int64(4)
            )
            g_off = ld_global_cg_i32(
                Int64(group_offset.toint()) + Int64(g_idx) * Int64(4)
            )
            g_cnt = ld_global_cg_i32(
                Int64(group_count.toint()) + Int64(g_idx) * Int64(4)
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
            pt256 = n128_tile >> Int32(1)
            sub_n128 = n128_tile & Int32(1)
            half_w = w_sub >> Int32(1)
            n32_w = w_sub & Int32(1)
            sub_n64_0 = sub_n128 * Int32(2)
            row_lo_64 = (n32_w * Int32(4) + (lane & Int32(1))) * Int32(8) + q
            w_in_kb = Int64(
                (sub_n64_0 + half_w) * Int32(256) + n32_w * Int32(128) + lane * Int32(4)
            )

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
            w1_sfb_t = _flat(
                cute.make_ptr(
                    Uint32, w1_sfb.toint(), cute.AddressSpace.gmem, assumed_align=4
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
                tile0 = (
                    Int64(expert) * Int64(self.n_tiles_fc1_n256) + Int64(pt256)
                ) * Int64(self.k_slices_fc1)
                b_base0 = tile0 * Int64(4096) + w_in_kb
                w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w1_rp_t, b_base0), l2_pol
                )
                w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w1_rp_t, b_base0 + Int64(1024)), l2_pol
                )

                csf_r0 = half_w * Int32(64) + row_lo_64
                warp_row_lo = w_sub * Int32(32)
                csf_base, vo_base, src_rec_base, codes_grp = (
                    Int64(0),
                    Int64(0),
                    Int64(0),
                    Int64(0),
                )
                base0_bcast, base1_bcast = Uint32(0), Uint32(0)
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
                    csf_base = Int64(w1_sfb.toint())
                    vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
                    src_rec_base = csf_base + Int64(st1.source_records)
                    base_grp = (
                        csf_base
                        + Int64(st1.bases)
                        + Int64(expert * Int32(st1.rows) + n128_tile * Int32(128))
                    )
                    base0_bcast = byte_perm(
                        ld_global_nc_u8(base_grp + Int64(csf_r0)).to(Uint32),
                        Uint32(0),
                        Int32(0x0000),
                    )
                    base1_bcast = byte_perm(
                        ld_global_nc_u8(base_grp + Int64(csf_r0 + Int32(16))).to(
                            Uint32
                        ),
                        Uint32(0),
                        Int32(0x0000),
                    )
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
                        f_lo,
                        e_lo,
                        f_hi,
                        e_hi,
                        Int32(0),
                        column_groups=st1.column_groups,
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
                    sfb0_cur = ld_global_nc_u32(get_ptr_as_int64(w1_sfb_t, sf_w0))
                    sfb1_cur = ld_global_nc_u32(
                        get_ptr_as_int64(w1_sfb_t, sf_w0 + Int64(16))
                    )
                asc_cur = ld_global_cg_u32(sf_row_b) if is_act_row else Uint32(0)

                for k_cur in cutlass.range_constexpr(self.k_slices_fc1):
                    b_cur = (tile0 + Int64(k_cur)) * Int64(4096) + w_in_kb
                    w2_0, w2_1, w2_2, w2_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w1_rp_t, b_cur + Int64(2048)), l2_pol
                    )
                    w3_0, w3_1, w3_2, w3_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w1_rp_t, b_cur + Int64(3072)), l2_pol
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
                        b_nxt = (tile0 + Int64(k_nxt)) * Int64(4096) + w_in_kb
                        w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w1_rp_t, b_nxt), l2_pol
                        )
                        w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w1_rp_t, b_nxt + Int64(1024)), l2_pol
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
                            sfb0_cur = ld_global_nc_u32(
                                get_ptr_as_int64(w1_sfb_t, sf_wn)
                            )
                            sfb1_cur = ld_global_nc_u32(
                                get_ptr_as_int64(w1_sfb_t, sf_wn + Int64(16))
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

                a1_sc = ld_global_nc_f32(
                    Int64(alpha1.toint()) + Int64(expert) * Int64(4)
                )
                inv_clamp = Float32(1.0) / clamp_scale
                col_n32 = n128_tile * Int32(128) + w_sub * Int32(32)
                lr = lane >> Int32(2)
                q4 = lane & Int32(3)
                g_row = r_off + lr
                valid_r = g_row < g_cnt
                eb = wb + lr * Int32(32) + q4 * Int32(8)
                f0 = _clamped_relu2_accurate(
                    a1_sc * ep_smem[eb],
                    clamp_scale,
                    inv_clamp,
                    round_before_square=True,
                )
                f1 = _clamped_relu2_accurate(
                    a1_sc * ep_smem[eb + Int32(1)],
                    clamp_scale,
                    inv_clamp,
                    round_before_square=True,
                )
                f2 = _clamped_relu2_accurate(
                    a1_sc * ep_smem[eb + Int32(2)],
                    clamp_scale,
                    inv_clamp,
                    round_before_square=True,
                )
                f3 = _clamped_relu2_accurate(
                    a1_sc * ep_smem[eb + Int32(3)],
                    clamp_scale,
                    inv_clamp,
                    round_before_square=True,
                )
                f4 = _clamped_relu2_accurate(
                    a1_sc * ep_smem[eb + Int32(4)],
                    clamp_scale,
                    inv_clamp,
                    round_before_square=True,
                )
                f5 = _clamped_relu2_accurate(
                    a1_sc * ep_smem[eb + Int32(5)],
                    clamp_scale,
                    inv_clamp,
                    round_before_square=True,
                )
                f6 = _clamped_relu2_accurate(
                    a1_sc * ep_smem[eb + Int32(6)],
                    clamp_scale,
                    inv_clamp,
                    round_before_square=True,
                )
                f7 = _clamped_relu2_accurate(
                    a1_sc * ep_smem[eb + Int32(7)],
                    clamp_scale,
                    inv_clamp,
                    round_before_square=True,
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
                    Int64(moe_inter_fp8.toint()),
                    Int64(moe_inter_sf.toint()),
                    pair_r if valid_r else Int32(1),
                    (pair_r + Int32(1)) if valid_r else Int32(0),
                    self.inter_local,
                    col_n32,
                    q4,
                )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Mistral5MidFC2ExactGridKernel:
    """Zero-barrier 1-tile-per-CTA exact-grid W4A8 FC2 with inline 1-bit CSF (<=80/96 regs!)."""

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        inter_local: int = 1792,
        experts: int = 512,
        top_k: int = 10,
        max_tokens: int = 64,
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        csf_inline: bool = True,
        use_pdl: bool = True,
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
        self.csf_inline = bool(csf_inline)
        self.use_pdl = bool(use_pdl)

        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.num_warps = 4 if self.is_small_m else 8
        self.threads = self.num_warps * 32
        self.max_group_rows = 8 if self.is_small_m else 16
        self.max_rregcount = 80 if self.is_small_m else 96

        self.n_tiles_fc2_n256 = self.latent_dim // 256
        self.n_tiles_fc2_n128 = self.latent_dim // 128  # 12
        self.k_slices_fc2 = self.inter_local // 128  # 14
        self.max_groups = max_possible_routed_groups(
            self.max_tokens,
            experts=self.experts,
            top_k=self.top_k,
            max_group_rows=self.max_group_rows,
        )
        self.grid_ctas = self.max_groups * self.n_tiles_fc2_n128

        if self.csf_inline:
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
            self.w2_csf_reader = None
        self.smem_words = 64  # Only 256 B SMEM for pair_ids -> max occupancy!

    @cute.jit
    def _store_fc2_warp_bf16(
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
        q = lane >> Int32(2)
        c = lane & Int32(3)
        m0 = r_off + c * Int32(2)
        m1 = m0 + Int32(1)
        v0_lo = a2_scale * acc0
        v0_hi = a2_scale * acc2
        bf0_lo = pack_f32x2_to_bfloat2(
            v0_lo, Float32(cute.arch.shuffle_sync_bfly(v0_lo, offset=4))
        )
        bf0_hi = pack_f32x2_to_bfloat2(
            v0_hi, Float32(cute.arch.shuffle_sync_bfly(v0_hi, offset=4))
        )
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
        bf1_lo = pack_f32x2_to_bfloat2(
            v1_lo, Float32(cute.arch.shuffle_sync_bfly(v1_lo, offset=4))
        )
        bf1_hi = pack_f32x2_to_bfloat2(
            v1_hi, Float32(cute.arch.shuffle_sync_bfly(v1_hi, offset=4))
        )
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
    def __call__(
        self,
        moe_inter_fp8: cute.Pointer,
        moe_inter_sf: cute.Pointer,
        w2_rp: cute.Pointer,
        w2_sfb: cute.Pointer,
        alpha2: cute.Pointer,
        fc2_routes: cute.Pointer,
        group_expert: cute.Pointer,
        group_offset: cute.Pointer,
        group_count: cute.Pointer,
        pair_ids: cute.Pointer,
        route_meta: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            moe_inter_fp8,
            moe_inter_sf,
            w2_rp,
            w2_sfb,
            alpha2,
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
        moe_inter_fp8: cute.Pointer,
        moe_inter_sf: cute.Pointer,
        w2_rp: cute.Pointer,
        w2_sfb: cute.Pointer,
        alpha2: cute.Pointer,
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

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        num_groups = ld_global_cg_i32(Int64(route_meta.toint()))
        g_idx = cta // Int32(self.n_tiles_fc2_n128)
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class MidFC2Storage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(MidFC2Storage)
        pair_ids_smem = shared_ptr_to_u32(storage.words.data_ptr())

        if g_idx < num_groups:
            n128_tile = cta - g_idx * Int32(self.n_tiles_fc2_n128)
            expert = ld_global_cg_i32(
                Int64(group_expert.toint()) + Int64(g_idx) * Int64(4)
            )
            g_off = ld_global_cg_i32(
                Int64(group_offset.toint()) + Int64(g_idx) * Int64(4)
            )
            g_cnt = ld_global_cg_i32(
                Int64(group_count.toint()) + Int64(g_idx) * Int64(4)
            )
            if tid < g_cnt:
                st_shared_u32(
                    pair_ids_smem + (tid << Int32(2)),
                    ld_global_cg_i32(
                        Int64(pair_ids.toint()) + Int64(g_off + tid) * Int64(4)
                    ).to(Uint32),
                )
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
            pt256 = n128_tile >> Int32(1)
            sub_n128 = n128_tile & Int32(1)
            half_w = w_sub >> Int32(1)
            n32_w = w_sub & Int32(1)
            sub_n64_0 = sub_n128 * Int32(2)
            row_lo_64 = (n32_w * Int32(4) + (lane & Int32(1))) * Int32(8) + q
            w_in_kb = Int64(
                (sub_n64_0 + half_w) * Int32(256) + n32_w * Int32(128) + lane * Int32(4)
            )

            moe_inter_fp8_u32 = _flat(
                cute.make_ptr(
                    Uint32,
                    moe_inter_fp8.toint(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
            )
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
                a_pair = (
                    ld_shared_u32(pair_ids_smem + ((r_off + q) << Int32(2))).to(Int32)
                    if is_act_row
                    else Int32(0)
                )
                a_row_w = Int64(a_pair) * Int64(self.inter_local // 4)
                sf_row_b = Int64(moe_inter_sf.toint()) + Int64(a_pair) * Int64(
                    self.inter_local // 32
                )
                tile0 = (
                    Int64(expert) * Int64(self.n_tiles_fc2_n256) + Int64(pt256)
                ) * Int64(self.k_slices_fc2)
                b_base0 = tile0 * Int64(4096) + w_in_kb
                w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp_t, b_base0), l2_pol
                )
                w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                    get_ptr_as_int64(w2_rp_t, b_base0 + Int64(1024)), l2_pol
                )

                csf_r0 = half_w * Int32(64) + row_lo_64
                warp_row_lo = w_sub * Int32(32)
                csf_base, vo_base, src_rec_base, codes_grp = (
                    Int64(0),
                    Int64(0),
                    Int64(0),
                    Int64(0),
                )
                base0_bcast, base1_bcast = Uint32(0), Uint32(0)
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
                    csf_base = Int64(w2_sfb.toint())
                    vo_base = csf_base + ld_global_nc_u64(csf_base).to(Int64)
                    src_rec_base = csf_base + Int64(st2.source_records)
                    base_grp = (
                        csf_base
                        + Int64(st2.bases)
                        + Int64(expert * Int32(st2.rows) + n128_tile * Int32(128))
                    )
                    base0_bcast = byte_perm(
                        ld_global_nc_u8(base_grp + Int64(csf_r0)).to(Uint32),
                        Uint32(0),
                        Int32(0x0000),
                    )
                    base1_bcast = byte_perm(
                        ld_global_nc_u8(base_grp + Int64(csf_r0 + Int32(16))).to(
                            Uint32
                        ),
                        Uint32(0),
                        Int32(0x0000),
                    )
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
                        f_lo,
                        e_lo,
                        f_hi,
                        e_hi,
                        Int32(0),
                        column_groups=st2.column_groups,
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
                    sfb0_cur = ld_global_nc_u32(get_ptr_as_int64(w2_sfb_t, sf_w0))
                    sfb1_cur = ld_global_nc_u32(
                        get_ptr_as_int64(w2_sfb_t, sf_w0 + Int64(16))
                    )
                asc_cur = ld_global_cg_u32(sf_row_b) if is_act_row else Uint32(0)

                for k_cur in cutlass.range_constexpr(self.k_slices_fc2):
                    b_cur = (tile0 + Int64(k_cur)) * Int64(4096) + w_in_kb
                    w2_0, w2_1, w2_2, w2_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w2_rp_t, b_cur + Int64(2048)), l2_pol
                    )
                    w3_0, w3_1, w3_2, w3_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                        get_ptr_as_int64(w2_rp_t, b_cur + Int64(3072)), l2_pol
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
                                Uint32(moe_inter_fp8_u32[aw0]),
                                Uint32(moe_inter_fp8_u32[aw0 + Int64(4)]),
                            )
                            ax0_1, ax2_1 = (
                                Uint32(moe_inter_fp8_u32[aw0 + Int64(8)]),
                                Uint32(moe_inter_fp8_u32[aw0 + Int64(12)]),
                            )
                        else:
                            aw0 = a_row_w + Int64(k_cur * 32) + Int64(c << Int32(1))
                            ax0_0, ax2_0 = (
                                Uint32(moe_inter_fp8_u32[aw0]),
                                Uint32(moe_inter_fp8_u32[aw0 + Int64(1)]),
                            )
                            ax0_1, ax2_1 = (
                                Uint32(moe_inter_fp8_u32[aw0 + Int64(8)]),
                                Uint32(moe_inter_fp8_u32[aw0 + Int64(9)]),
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

                    if const_expr(k_cur + 1 < self.k_slices_fc2):
                        k_nxt = Int32(k_cur + 1)
                        b_nxt = (tile0 + Int64(k_nxt)) * Int64(4096) + w_in_kb
                        w0_0, w0_1, w0_2, w0_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w2_rp_t, b_nxt), l2_pol
                        )
                        w1_0, w1_1, w1_2, w1_3 = _ld_global_nc_l2_evict_v4_u32_ro(
                            get_ptr_as_int64(w2_rp_t, b_nxt + Int64(1024)), l2_pol
                        )
                        if const_expr(self.csf_inline):
                            f_cur, e_cur = _csf_get_bounds_warp64(
                                f_lo,
                                e_lo,
                                f_hi,
                                e_hi,
                                k_nxt,
                                column_groups=self.w2_csf_reader.plane.storage.column_groups,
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
                            sfb0_cur = ld_global_nc_u32(
                                get_ptr_as_int64(w2_sfb_t, sf_wn)
                            )
                            sfb1_cur = ld_global_nc_u32(
                                get_ptr_as_int64(w2_sfb_t, sf_wn + Int64(16))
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
                                Uint32(moe_inter_fp8_u32[aw2]),
                                Uint32(moe_inter_fp8_u32[aw2 + Int64(4)]),
                            )
                            ax0_3, ax2_3 = (
                                Uint32(moe_inter_fp8_u32[aw2 + Int64(8)]),
                                Uint32(moe_inter_fp8_u32[aw2 + Int64(12)]),
                            )
                        else:
                            aw2 = (
                                a_row_w + Int64(k_cur * 32 + 16) + Int64(c << Int32(1))
                            )
                            ax0_2, ax2_2 = (
                                Uint32(moe_inter_fp8_u32[aw2]),
                                Uint32(moe_inter_fp8_u32[aw2 + Int64(1)]),
                            )
                            ax0_3, ax2_3 = (
                                Uint32(moe_inter_fp8_u32[aw2 + Int64(8)]),
                                Uint32(moe_inter_fp8_u32[aw2 + Int64(9)]),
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

                a2_sc = ld_global_nc_f32(
                    Int64(alpha2.toint()) + Int64(expert) * Int64(4)
                )
                fc2_base = Int64(fc2_routes.toint())
                col_n32 = n128_tile * Int32(128) + w_sub * Int32(32)
                self._store_fc2_warp_bf16(
                    fc2_base,
                    pair_ids_smem,
                    col_n32,
                    g_cnt,
                    a2_sc,
                    r_off,
                    a0_0,
                    a0_1,
                    a0_2,
                    a0_3,
                    lane,
                )
                self._store_fc2_warp_bf16(
                    fc2_base,
                    pair_ids_smem,
                    col_n32 + Int32(16),
                    g_cnt,
                    a2_sc,
                    r_off,
                    a1_0,
                    a1_1,
                    a1_2,
                    a1_3,
                    lane,
                )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Mistral5MidReduceLatentKernel:
    """Zero-barrier deterministic FP32 weighted sum of top_k routes -> out_latent BF16."""

    def __init__(
        self,
        *,
        latent_dim: int = 1536,
        top_k: int = 10,
        active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
        use_pdl: bool = True,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.top_k = int(top_k)
        self.active_mode = int(active_mode)
        self.use_pdl = bool(use_pdl)
        self.num_tiles128 = self.latent_dim // TILE_COLS_128  # 12

    @cute.jit
    def __call__(
        self,
        fc2_routes: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        valid_or_pos: cute.Pointer,
        out_latent: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            fc2_routes,
            topk_ids,
            topk_weights,
            valid_or_pos,
            out_latent,
            rows,
        ).launch(
            grid=(rows * Int32(self.num_tiles128), 1, 1),
            block=(32, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        fc2_routes: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        valid_or_pos: cute.Pointer,
        out_latent: cute.Pointer,
        rows: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        rt = Int32(bidx)
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if tid < Int32(16):
            row_r = rt // Int32(self.num_tiles128)
            t_l = rt - row_r * Int32(self.num_tiles128)
            col8 = t_l * Int32(TILE_COLS_128) + tid * Int32(8)
            out_addr = Int64(out_latent.toint()) + (
                Int64(row_r) * Int64(self.latent_dim) + Int64(col8)
            ) * Int64(2)
            if not _is_row_active(
                row_r, rows, Int64(valid_or_pos.toint()), active_mode=self.active_mode
            ):
                st_global_v4_u32(out_addr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            else:
                fc2_base = Int64(fc2_routes.toint())
                ids_base = Int64(topk_ids.toint())
                wts_base = Int64(topk_weights.toint())
                s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                s4, s5, s6, s7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                for k in cutlass.range_constexpr(self.top_k):
                    pair_idx = row_r * Int32(self.top_k) + Int32(k)
                    eid = ld_global_cg_i32(ids_base + Int64(pair_idx) * Int64(4))
                    if eid >= Int32(0):
                        wt = ld_global_cg_f32(wts_base + Int64(pair_idx) * Int64(4))
                        r0, r1, r2, r3 = ld_global_v4_u32(
                            fc2_base
                            + (Int64(pair_idx) * Int64(self.latent_dim) + Int64(col8))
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
                st_global_v4_u32(
                    out_addr,
                    pack_f32x2_to_bfloat2(s0, s1),
                    pack_f32x2_to_bfloat2(s2, s3),
                    pack_f32x2_to_bfloat2(s4, s5),
                    pack_f32x2_to_bfloat2(s6, s7),
                )


# ---------------------------------------------------------------------------
# Unified Scratch Layout & Compiler Entrypoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Mistral5RoutedScratchLayout:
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
    inter_f16_off: int
    moe_inter_fp8_off: int
    moe_inter_sf_off: int
    fc2_routes_off: int


def compute_mistral5_routed_scratch_layout(
    *,
    max_tokens: int,
    latent_dim: int = 1536,
    inter_local: int = 1792,
    experts: int = 512,
    top_k: int = 10,
) -> Mistral5RoutedScratchLayout:
    is_tiny = max_tokens <= _TINY_MAX_TOKENS
    is_small = max_tokens <= GB202_SMALL_M_MAX_TOKENS
    sk_gate = 2 if is_tiny else (4 if is_small else 2)
    sk_down = 2 if is_tiny else (8 if is_small else 4)
    m_tiles = (max_tokens + 7) // 8
    max_pairs = max_tokens * top_k
    max_groups = max_pairs
    n16_gate = experts // 16
    n32_down = latent_dim // 32
    n_flags = (
        (n16_gate + latent_dim // 16 + 16) if is_tiny else (n16_gate + n32_down + 16)
    )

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
    inter_f16_off = w
    w = align_up(w + (max_pairs * inter_local * 2 if is_tiny else 256), 256)
    moe_inter_fp8_off = w
    w = align_up(w + (256 if is_tiny else max_pairs * inter_local), 256)
    moe_inter_sf_off = w
    w = align_up(w + (256 if is_tiny else max_pairs * (inter_local // 32)), 256)
    fc2_routes_off = w
    w = align_up(w + (256 if is_tiny else max_pairs * latent_dim * 2), 256)
    work_bytes = align_up(w, 256)

    return Mistral5RoutedScratchLayout(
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
        inter_f16_off=inter_f16_off,
        moe_inter_fp8_off=moe_inter_fp8_off,
        moe_inter_sf_off=moe_inter_sf_off,
        fc2_routes_off=fc2_routes_off,
    )


def init_mistral5_routed_scratch(
    device: torch.device,
    layout: Mistral5RoutedScratchLayout,
    *,
    sync_only: bool = False,
) -> torch.Tensor:
    nbytes = layout.sync_bytes if sync_only else layout.total_bytes
    return torch.zeros((nbytes,), dtype=torch.uint8, device=device)


# Compat alias for api.py exports
Mistral5RoutedLocalKernel = Mistral5MidFC1ExactGridKernel


class _CompiledMistral5RoutedBundle:
    def __init__(self, *, is_tiny, layout, measured_bpsm, resolved_pack, programs):
        self.is_tiny = is_tiny
        self.layout = layout
        self.measured_blocks_per_sm = measured_bpsm
        self.weight_pack = resolved_pack
        self.programs = programs


@program_cache(scope="preparation")
def _compile_mistral5_routed_cubin(
    device_index: int,
    hidden_size: int,
    latent_dim: int,
    inter_local: int,
    experts: int,
    top_k: int,
    max_tokens: int,
    weight_pack: str,
    csf_inline: bool,
    has_bias: bool,
    bias_is_bf16: bool,
    bias_in_logit_space: bool,
    ascending_tie_break: bool,
    active_mode: int,
    use_pdl: bool,
) -> _CompiledMistral5RoutedBundle:
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    is_tiny = max_tokens <= _TINY_MAX_TOKENS
    layout = compute_mistral5_routed_scratch_layout(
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
            k_gd = Mistral5TinyGateDownKernel(
                hidden_size=hidden_size,
                latent_dim=latent_dim,
                experts=experts,
                max_tokens=max_tokens,
                use_pdl=use_pdl,
            )
            k_fc1 = Mistral5TinyFC1InlineCsfKernel(
                latent_dim=latent_dim,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                max_tokens=max_tokens,
                weight_pack=resolved_pack,
                csf_inline=csf_inline,
                use_pdl=use_pdl,
            )
            k_fc2 = Mistral5TinyFC2InlineCsfKernel(
                latent_dim=latent_dim,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                weight_pack=resolved_pack,
                csf_inline=csf_inline,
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
                _p(Uint8),
                Int32(1),
                Float32(16.0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_tiny_fc1",
                    4,
                    (
                        latent_dim,
                        inter_local,
                        experts,
                        top_k,
                        k_fc1.k_splits,
                        resolved_pack,
                        csf_inline,
                        use_pdl,
                    ),
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k_fc1.max_rregcount}",
            )
            c_fc2 = b12x_compile(
                k_fc2,
                _p(Uint8),
                _p(Uint32),
                _p(Uint8),
                _p(Float32),
                _p(Int32),
                _p(Float32),
                _p(BFloat16),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_tiny_fc2",
                    4,
                    (
                        latent_dim,
                        inter_local,
                        experts,
                        top_k,
                        resolved_pack,
                        csf_inline,
                        use_pdl,
                    ),
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k_fc2.max_rregcount}",
            )
            tag_compiled_w4a8_weight_pack(c_fc1, resolved_pack)
            tag_compiled_w4a8_weight_pack(c_fc2, resolved_pack)
            measured = query_persistent_blocks_per_sm(
                c_fc1, threads=k_fc1.threads, dynamic_smem_bytes=0
            )
            progs = {"gd": c_gd, "topk": c_topk, "fc1": c_fc1, "fc2": c_fc2}
            bundle = _CompiledMistral5RoutedBundle(
                is_tiny=True,
                layout=layout,
                measured_bpsm=measured,
                resolved_pack=resolved_pack,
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
            k_dedup = Mistral5MidDedupLptKernel(
                experts=experts,
                top_k=top_k,
                max_tokens=max_tokens,
                use_pdl=use_pdl,
            )
            k_fc1 = Mistral5MidFC1ExactGridKernel(
                latent_dim=latent_dim,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                max_tokens=max_tokens,
                weight_pack=resolved_pack,
                csf_inline=csf_inline,
                use_pdl=use_pdl,
            )
            k_fc2 = Mistral5MidFC2ExactGridKernel(
                latent_dim=latent_dim,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                max_tokens=max_tokens,
                weight_pack=resolved_pack,
                csf_inline=csf_inline,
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
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_mid_dedup", 3, (experts, top_k, max_tokens, use_pdl)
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
                _p(Uint8),
                _p(Uint8),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                Float32(16.0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_mid_fc1",
                    3,
                    (
                        latent_dim,
                        inter_local,
                        experts,
                        top_k,
                        max_tokens,
                        resolved_pack,
                        csf_inline,
                        use_pdl,
                    ),
                ),
                options=f"--opt-level 3 --ptxas-options=--maxrregcount={k_fc1.max_rregcount}",
            )
            c_fc2 = b12x_compile(
                k_fc2,
                _p(Uint8),
                _p(Uint8),
                _p(Uint32),
                _p(Uint8),
                _p(Float32),
                _p(BFloat16),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                _p(Int32),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "decode.m5_mid_fc2",
                    3,
                    (
                        latent_dim,
                        inter_local,
                        experts,
                        top_k,
                        max_tokens,
                        resolved_pack,
                        csf_inline,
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
            tag_compiled_w4a8_weight_pack(c_fc2, resolved_pack)
            measured = query_persistent_blocks_per_sm(
                c_fc1, threads=k_fc1.threads, dynamic_smem_bytes=0
            )
            progs = {
                "gd": c_gd,
                "topk": c_topk,
                "dedup": c_dedup,
                "fc1": c_fc1,
                "fc2": c_fc2,
                "red": c_red,
            }
            bundle = _CompiledMistral5RoutedBundle(
                is_tiny=False,
                layout=layout,
                measured_bpsm=measured,
                resolved_pack=resolved_pack,
                programs=progs,
            )
            return attach_programs(bundle, c_gd, c_topk, c_dedup, c_fc1, c_fc2, c_red)


@program_cache(scope="preparation")
def compile_mistral5_routed_local_decode(
    device_index: int,
    *,
    hidden_size: int = 5632,
    latent_dim: int = 1536,
    inter_local: int = 1792,
    experts: int = 512,
    top_k: int = 10,
    max_tokens: int = 16,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    csf_inline: bool = True,
    has_bias: bool = True,
    bias_is_bf16: bool = False,
    bias_in_logit_space: bool = True,
    ascending_tie_break: bool = True,
    active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
    reserve_sms: int = 0,
    use_pdl: bool = True,
):
    del (
        reserve_sms
    )  # 0-barrier non-cooperative kernels need zero static SM reservation!
    bundle = _compile_mistral5_routed_cubin(
        device_index=device_index,
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        max_tokens=max_tokens,
        weight_pack=weight_pack,
        csf_inline=csf_inline,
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
        w1_sfb: torch.Tensor,
        alpha1: torch.Tensor,
        w2_rp: torch.Tensor,
        w2_sfb: torch.Tensor,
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
            ("w1_sfb", w1_sfb),
            ("w2_rp", w2_rp),
            ("w2_sfb", w2_sfb),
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
                    f"work_scratch ({work_bytes} B) < {layout.work_bytes} B"
                )
            wb = int(work_scratch.data_ptr())
        cu_stream = cuda_stream_from_int_or_current(stream)
        sb = int(scratch.data_ptr())

        def _p(t: torch.Tensor | None, dtype) -> cute.Pointer:
            return make_ptr(
                dtype,
                sb if t is None else int(t.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )

        logits_p = _off(wb, layout.router_logits_off, Float32)
        tids_p = _off(wb, layout.topk_ids_off, Int32)
        twts_p = _off(wb, layout.topk_weights_off, Float32)
        flags_p = _off(sb, layout.p1_flags_off, Int32)

        if is_tiny:
            lat_bf16_p = _off(wb, layout.latent_bf16_off, BFloat16)
            inter_f16_p = _off(wb, layout.inter_f16_off, Uint8)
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
                    _p(router_biases, Uint8),
                    _p(valid_or_pos, Uint8),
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
                    _p(w1_sfb, Uint8),
                    _p(alpha1, Float32),
                    tids_p,
                    inter_f16_p,
                    Int32(rows),
                    Float32(clamp_scale),
                    cu_stream,
                ),
            )
            run_compiled(
                progs["fc2"],
                (
                    inter_f16_p,
                    _p(w2_rp, Uint32),
                    _p(w2_sfb, Uint8),
                    _p(alpha2, Float32),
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
            mi_fp8_p = _off(wb, layout.moe_inter_fp8_off, Uint8)
            mi_sf_p = _off(wb, layout.moe_inter_sf_off, Uint8)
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
                    _p(router_biases, Uint8),
                    _p(valid_or_pos, Uint8),
                    tids_p,
                    twts_p,
                    Int32(rows),
                    Float32(routed_scale),
                    cu_stream,
                ),
            )
            run_compiled(
                progs["dedup"],
                (tids_p, ge_p, go_p, gc_p, pi_p, ti_p, rm_p, Int32(rows), cu_stream),
            )
            run_compiled(
                progs["fc1"],
                (
                    lat_fp8_p,
                    lat_sf_p,
                    _p(w1_rp, Uint32),
                    _p(w1_sfb, Uint8),
                    _p(alpha1, Float32),
                    mi_fp8_p,
                    mi_sf_p,
                    ge_p,
                    go_p,
                    gc_p,
                    pi_p,
                    ti_p,
                    rm_p,
                    Float32(clamp_scale),
                    cu_stream,
                ),
            )
            run_compiled(
                progs["fc2"],
                (
                    mi_fp8_p,
                    mi_sf_p,
                    _p(w2_rp, Uint32),
                    _p(w2_sfb, Uint8),
                    _p(alpha2, Float32),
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
                    _p(valid_or_pos, Uint8),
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
    tag_compiled_w4a8_weight_pack(run, bundle.weight_pack)
    return attach_programs(run, *progs.values())
