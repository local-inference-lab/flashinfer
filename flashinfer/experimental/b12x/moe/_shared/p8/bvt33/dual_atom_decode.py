# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CuTeDSL SM120 single-launch fused dual-atom BVT33 HYB-E4M3 decode kernel.

Provides:
  - ``Bvt33MaskInactiveRoutesKernel``: lightweight PDL-ordered route filter for
    single-atom external-stream-pool hit/miss overlap (maps experts with negative
    byte offsets to ``-1`` across Regimes 0, 1, and 2).
  - ``Bvt33DualAtomDecodeKernel``: single-launch cooperative-free persistent
    dual-atom decode kernel for ``LCM=2`` ``hyb_n32k64`` (``1 <= M <= 128``):
      * Full 64-bit ``Int64`` byte addressing into multi-tens-of-GiB external pools.
      * Negative-offset sentinel skipping with instant early exit on 100%-hit
        second passes (zero memory writes when ``accumulate_output=True``).
      * Shared ``H128 -> K32_PERM -> MXFP8`` input prep executed ONCE per token.
      * 2x N-tile FC1 parallelism across ``atom in {0, 1} x n32 in [0, I//32)``
        with immortal 8 KiB SMEM LUT pinning.
      * Fused FP32 FC2 accumulation across both atoms + Top-K weighted reduction
        directly into BF16 output (or per-route FP16 output for 3-stage decode).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, Uint64, dsl_user_op
import torch

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import shared_ptr_to_u32
from b12x._lib.intrinsics.sync import (
    fence_acq_rel_gpu,
    ld_global_acquire_i32,
    st_global_release_i32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    current_cuda_stream,
    get_active_sm_count,
    require_min_compute_sms,
)
from b12x.moe._fused_router_topk import (
    _atomic_add_acq_rel_gpu_i32,
    _st_relaxed_gpu_i32,
)
from b12x.moe._shared.p8.bvt32.ops import (
    b3_atomic_add_shared_u32,
    b3_f32x4_to_e4m3x4,
    b3_fabs_f32,
    b3_fmax_f32,
    b3_had64_warp4,
    b3_had128_warp4,
    b3_k32_perm_warp4,
    b3_ld_cs_u32,
    b3_ld_cs_v2_u32,
    b3_ld_cs_v4_u32,
    b3_ld_nc_f16_as_f32,
    b3_ld_nc_f32,
    b3_ld_nc_i32,
    b3_ld_nc_u8,
    b3_ld_nc_v2_u32,
    b3_ld_shared_f32,
    b3_ld_shared_i32,
    b3_pack_f32x2_to_bf16x2,
    b3_pack_f32x2_to_h2_sat,
    b3_pow2_ceil_ue8m0,
    b3_shfl_up_i32,
    b3_shfl_xor_f32,
    b3_st_global_f16_from_f32,
    b3_st_global_i32,
    b3_st_global_u32,
    b3_st_global_u8,
    b3_st_shared_f32,
    b3_st_shared_i32,
    b3_st_shared_u32,
    b3_unpack_bf16x2_to_f32x2,
    b3_unpack_h2_to_f32x2,
)
from b12x.moe._shared.p8.bvt32.runtime import BVT32_ARENA_ALIGNMENT, _fake_ptrs
from b12x.moe._shared.p8.bvt33.kernels_decode import _align4_u32, _n32k64_dec_dispatch
from b12x.moe._shared.p8.bvt33.ops import (
    N32K64_DEFAULT_SBITS_PACKED,
    _p8k_sb_bytes_dyn,
    b3_act_gated,
    b3_act_ungated,
    b33_shfl_idx_u32,
    b33_st_shared_v4_u32,
    b33_ue8m0_to_f32,
    bvt33_load_codebook_smem_v4_n,
)

BVT33_DUAL_ATOM_COMPILE_VERSION = 2
BVT33_DUAL_ATOM_MAX_TOKENS = 128
# Self-resetting 2 KiB persistent sync buffer (128B cache-line padded slots):
#   [0]     epoch (128 B)
#   [128]   entry arrival counter (128 B)
#   [256]   entry sense (128 B)
#   [384]   barrier counters [0..3] (512 B)
#   [896]   barrier senses   [0..3] (512 B)
#   [1408]  reserved (640 B)
BVT33_DUAL_SYNC_WORDS = 512
_SYNC_ENT_CNT_OFF = 128
_SYNC_ENT_SENSE_OFF = 256
_SYNC_CNT_OFF = 384
_SYNC_SENSE_OFF = 896

DUAL_FLAG_ACCUMULATE = 1
DUAL_FLAG_SKIP_NEGATIVE = 2
DUAL_FLAG_PREPACKED_INPUT = 4
DUAL_FLAG_PER_ROUTE_OUT = 8

_SM120_MAX_SMEM_BYTES = 99 * 1024


@dsl_user_op
def b33_ld_global_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    """Coherent 64-bit signed global load for dynamically-updated offset tables."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.s64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _spin_wait_global_eq_i32_dual(
    addr: Int64, expected: Int32, *, loc=None, ip=None
) -> None:
    """Global acquire spin-wait with nanosleep backoff for persistent barriers."""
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
        dual_spin_eq:
            ld.global.cg.s32 seen, [$0];
            setp.ne.s32 wait_p, seen, $1;
            @wait_p nanosleep.u32 64;
            @wait_p bra dual_spin_eq;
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


@cute.jit
def _dual_grid_barrier(
    sync_base: Int64,
    phase_slot: cutlass.Constexpr[int],
    replay_tag: Int32,
    tid: Int32,
    grid_ctas: Int32,
) -> None:
    """Self-resetting monotonic-tag persistent grid barrier (128B-padded slots)."""
    fence_acq_rel_gpu()
    cute.arch.sync_threads()
    if tid == Int32(0):
        c_addr = sync_base + Int64(_SYNC_CNT_OFF + int(phase_slot) * 128)
        s_addr = sync_base + Int64(_SYNC_SENSE_OFF + int(phase_slot) * 128)
        prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
        if prev == grid_ctas - Int32(1):
            _st_relaxed_gpu_i32(c_addr, Int32(0))
            st_global_release_i32(s_addr, replay_tag)
        else:
            _spin_wait_global_eq_i32_dual(s_addr, replay_tag)
    cute.arch.sync_threads()


def init_bvt33_dual_atom_sync(device: torch.device) -> torch.Tensor:
    """Allocate a zero-initialized 2 KiB self-resetting persistent sync buffer."""
    return torch.zeros((BVT33_DUAL_SYNC_WORDS,), dtype=torch.int32, device=device)


def dual_atom_decode_smem_u32(hidden: int, inter: int, lut_entries: int = 4096) -> int:
    """Return exact uint32 SMEM allocation size for ``Bvt33DualAtomDecodeKernel``."""
    lut_u32 = _align4_u32(int(lut_entries) // 2)
    part_u32 = 128
    flag_u32 = 16
    x_sf_u32 = _align4_u32(int(hidden) // 4) + _align4_u32((int(hidden) // 32 + 3) // 4)
    inter_h2_u32 = _align4_u32(int(inter) // 2)
    # 512-entry s_cnt + 512-entry s_off = 1024 uint32s (4096 B) for route compaction
    hist_u32 = 1024
    work_u32 = max(x_sf_u32, inter_h2_u32, hist_u32)
    return lut_u32 + part_u32 + flag_u32 + work_u32


def _bvt33_dual_atom_scratch_layout(
    E: int,
    H: int,
    I: int,
    topk: int,
    tokens: int,
) -> tuple[dict[str, tuple[int, int]], int]:
    """Scratch arena layout for ``Bvt33DualAtomDecodeKernel`` (aligned to 256 B).

    Places ``packed_a`` and ``scale_flat`` at the exact same offsets as
    ``_bvt33_scratch_layout`` so ``scratch_views`` stays 100% compatible with
    3-stage ``TrellisMXPreFfnKernel`` / ``TrellisMXPostFfnKernel``.
    """
    del E
    M = max(1, int(tokens))
    R = M * int(topk)
    offsets: dict[str, tuple[int, int]] = {}
    cur = 0

    def _align_up(n: int) -> int:
        return (int(n) + BVT32_ARENA_ALIGNMENT - 1) & ~(BVT32_ARENA_ALIGNMENT - 1)

    def alloc(name: str, nbytes: int) -> None:
        nonlocal cur
        offsets[name] = (cur, int(nbytes))
        cur = _align_up(cur + max(int(nbytes), 16))

    alloc("packed_a", M * int(H))
    alloc("scale_flat", M * (int(H) // 32))
    alloc("d_act_dual", R * 2 * int(I) * 2)
    alloc("route_output", R * int(H) * 2)
    alloc("d_active_routes", R * 4)
    alloc("d_meta", 16 * 4)
    return offsets, max(cur, BVT32_ARENA_ALIGNMENT)


class Bvt33MaskInactiveRoutesKernel:
    """Filter ``topk_ids`` in-place into scratch, setting routes with negative byte offsets to ``-1``."""

    max_rregcount = 32

    def __init__(self, *, experts: int = 384, use_pdl: bool = True):
        self.experts = int(experts)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        topk_ids_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        out_ids_ptr: cute.Pointer,
        n_routes: Int32,
        stream: cuda.CUstream,
    ):
        if n_routes > Int32(0):
            grid_x = (n_routes + Int32(255)) >> Int32(8)
            self.kernel(
                topk_ids_ptr,
                w1_offs_ptr,
                w2_offs_ptr,
                out_ids_ptr,
                n_routes,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(256, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        topk_ids_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        out_ids_ptr: cute.Pointer,
        n_routes: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        idx = Int32(bidx) * Int32(256) + Int32(tidx)
        if idx < n_routes:
            eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(idx) * Int64(4))
            eff = Int32(-1)
            if eid >= Int32(0) and eid < Int32(self.experts):
                o1 = b33_ld_global_i64(
                    Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8)
                )
                o2 = b33_ld_global_i64(
                    Int64(w2_offs_ptr.toint()) + Int64(eid) * Int64(8)
                )
                if o1 >= Int64(0) and o2 >= Int64(0):
                    eff = eid
            b3_st_global_i32(Int64(out_ids_ptr.toint()) + Int64(idx) * Int64(4), eff)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33DualAtomDecodeKernel:
    """Single-launch cooperative-free persistent dual-atom BVT33 HYB-E4M3 decode kernel."""

    max_rregcount = 128

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 6,
        hidden: int = 4096,
        inter: int = 768,
        apply_h128_in: bool = True,
        apply_h128_mid: bool = True,
        gated: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        sign_xor_mode: str = "hash_msb_d2",
        use_noalloc: bool = True,
        use_pdl: bool = True,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
        max_rregcount: int = 128,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.inter = int(inter)
        if not (1 <= self.experts <= 512):
            raise ValueError(
                f"Bvt33DualAtomDecodeKernel requires 1 <= experts <= 512, "
                f"got {self.experts}"
            )
        if self.topk < 1:
            raise ValueError(
                f"Bvt33DualAtomDecodeKernel requires topk >= 1, got {self.topk}"
            )
        if self.hidden < 128 or self.hidden > 16384 or self.hidden % 128 != 0:
            raise ValueError(
                f"Bvt33DualAtomDecodeKernel requires 128 <= hidden <= 16384 and "
                f"hidden % 128 == 0, got {self.hidden}"
            )
        if self.inter < 64 or self.inter % 64 != 0:
            raise ValueError(
                f"Bvt33DualAtomDecodeKernel requires inter >= 64 and "
                f"inter % 64 == 0, got {self.inter}"
            )
        self.apply_h128_in = bool(apply_h128_in)
        self.apply_h128_mid = bool(apply_h128_mid)
        self.gated = bool(gated)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.sign_xor_mode = str(sign_xor_mode)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.max_rregcount = int(max_rregcount)
        self.threads = 128
        smem_bytes = (
            dual_atom_decode_smem_u32(self.hidden, self.inter, self.lut_entries) * 4
        )
        if smem_bytes > _SM120_MAX_SMEM_BYTES:
            raise ValueError(
                f"Bvt33DualAtomDecodeKernel SMEM {smem_bytes} B exceeds SM120 ceiling "
                f"{_SM120_MAX_SMEM_BYTES} B"
            )
        self.smem_bytes = smem_bytes
        self.target_ctas_per_sm = max(1, min(4, _SM120_MAX_SMEM_BYTES // smem_bytes))

    @cute.jit
    def __call__(
        self,
        x_bf16_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        w1_codes_0_ptr: cute.Pointer,
        w1_offs_0_ptr: cute.Pointer,
        w1_scales_0_ptr: cute.Pointer,
        w2_codes_0_ptr: cute.Pointer,
        w2_offs_0_ptr: cute.Pointer,
        w2_scales_0_ptr: cute.Pointer,
        w1_codes_1_ptr: cute.Pointer,
        w1_offs_1_ptr: cute.Pointer,
        w1_scales_1_ptr: cute.Pointer,
        w2_codes_1_ptr: cute.Pointer,
        w2_offs_1_ptr: cute.Pointer,
        w2_scales_1_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        d_act_dual_ptr: cute.Pointer,
        d_active_routes_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        sync_ptr: cute.Pointer,
        m_tokens: Int32,
        flags: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_bf16_ptr,
            topk_weights_ptr,
            topk_ids_ptr,
            w1_codes_0_ptr,
            w1_offs_0_ptr,
            w1_scales_0_ptr,
            w2_codes_0_ptr,
            w2_offs_0_ptr,
            w2_scales_0_ptr,
            w1_codes_1_ptr,
            w1_offs_1_ptr,
            w1_scales_1_ptr,
            w2_codes_1_ptr,
            w2_offs_1_ptr,
            w2_scales_1_ptr,
            w1_rates_ptr,
            w2_rates_ptr,
            lut_ptr,
            out_ptr,
            packed_a_ptr,
            scale_flat_ptr,
            d_act_dual_ptr,
            d_active_routes_ptr,
            d_meta_ptr,
            sync_ptr,
            m_tokens,
            flags,
            grid_ctas,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x_bf16_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        w1_codes_0_ptr: cute.Pointer,
        w1_offs_0_ptr: cute.Pointer,
        w1_scales_0_ptr: cute.Pointer,
        w2_codes_0_ptr: cute.Pointer,
        w2_offs_0_ptr: cute.Pointer,
        w2_scales_0_ptr: cute.Pointer,
        w1_codes_1_ptr: cute.Pointer,
        w1_offs_1_ptr: cute.Pointer,
        w1_scales_1_ptr: cute.Pointer,
        w2_codes_1_ptr: cute.Pointer,
        w2_offs_1_ptr: cute.Pointer,
        w2_scales_1_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        scale_flat_ptr: cute.Pointer,
        d_act_dual_ptr: cute.Pointer,
        d_active_routes_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        sync_ptr: cute.Pointer,
        m_tokens: Int32,
        flags: Int32,
        grid_ctas: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        lut_u32 = _align4_u32(self.lut_entries // 2)
        smem = cute.arch.alloc_smem(
            Uint32,
            dual_atom_decode_smem_u32(self.hidden, self.inter, self.lut_entries),
            alignment=16,
        )
        s_lut = shared_ptr_to_u32(smem)
        s_part = s_lut + Uint32(lut_u32 * 4)
        s_flag = s_part + Uint32(128 * 4)
        s_work = s_flag + Uint32(16 * 4)
        s_x = s_work
        s_sf_u8 = s_x + Uint32(_align4_u32(self.hidden // 4) * 4)
        s_x_h2 = s_work
        s_cnt = s_work
        s_off = s_cnt + Uint32(512 * 4)

        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        cta = Int32(bidx)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)

        acc_out = flags & Int32(DUAL_FLAG_ACCUMULATE)
        skip_neg = flags & Int32(DUAL_FLAG_SKIP_NEGATIVE)
        prepacked = flags & Int32(DUAL_FLAG_PREPACKED_INPUT)
        per_route_out = flags & Int32(DUAL_FLAG_PER_ROUTE_OUT)

        sync_base = Int64(sync_ptr.toint())
        epoch_addr = sync_base
        ent_cnt_addr = sync_base + Int64(_SYNC_ENT_CNT_OFF)
        ent_sense_addr = sync_base + Int64(_SYNC_ENT_SENSE_OFF)

        # Persistent self-resetting epoch entry: every CTA reads old epoch and
        # arrives on ent_cnt BEFORE CTA 0 can advance epoch at kernel tail.
        if tid == Int32(0):
            ep = ld_global_acquire_i32(epoch_addr)
            rtag = ep + Int32(1)
            b3_st_shared_i32(s_flag, ep)
            b3_st_shared_i32(s_flag + Uint32(4), rtag)
            prev_ent = _atomic_add_acq_rel_gpu_i32(ent_cnt_addr, Int32(1))
            if prev_ent == grid_ctas - Int32(1):
                _st_relaxed_gpu_i32(ent_cnt_addr, Int32(0))
                st_global_release_i32(ent_sense_addr, rtag)
        cute.arch.sync_threads()
        replay_tag = b3_ld_shared_i32(s_flag + Uint32(4))

        n_routes = m_tokens * Int32(self.topk)
        tids_i64 = Int64(topk_ids_ptr.toint())
        twts_i64 = Int64(topk_weights_ptr.toint())
        w1c0_i64 = Int64(w1_codes_0_ptr.toint())
        w1o0_i64 = Int64(w1_offs_0_ptr.toint())
        w1s0_i64 = Int64(w1_scales_0_ptr.toint())
        w2c0_i64 = Int64(w2_codes_0_ptr.toint())
        w2o0_i64 = Int64(w2_offs_0_ptr.toint())
        w2s0_i64 = Int64(w2_scales_0_ptr.toint())
        w1c1_i64 = Int64(w1_codes_1_ptr.toint())
        w1o1_i64 = Int64(w1_offs_1_ptr.toint())
        w1s1_i64 = Int64(w1_scales_1_ptr.toint())
        w2c1_i64 = Int64(w2_codes_1_ptr.toint())
        w2o1_i64 = Int64(w2_offs_1_ptr.toint())
        w2s1_i64 = Int64(w2_scales_1_ptr.toint())
        w1r_i64 = Int64(w1_rates_ptr.toint())
        w2r_i64 = Int64(w2_rates_ptr.toint())
        out_i64 = Int64(out_ptr.toint())
        pa_i64 = Int64(packed_a_ptr.toint())
        sf_i64 = Int64(scale_flat_ptr.toint())
        d_act_i64 = Int64(d_act_dual_ptr.toint())
        d_active_i64 = Int64(d_active_routes_ptr.toint())
        d_meta_i64 = Int64(d_meta_ptr.toint())
        x_i64 = Int64(x_bf16_ptr.toint())

        # Fast uniform active-route check across all CTAs (instant early-exit on 100%-hit Pass 2).
        local_act = Int32(0)
        r_chk = tid
        while r_chk < n_routes:
            eid_c = b3_ld_nc_i32(tids_i64 + Int64(r_chk) * Int64(4))
            if eid_c >= Int32(0) and eid_c < Int32(self.experts):
                if skip_neg == Int32(0):
                    local_act = Int32(1)
                else:
                    c1_0 = b33_ld_global_i64(w1o0_i64 + Int64(eid_c) * Int64(8))
                    c2_0 = b33_ld_global_i64(w2o0_i64 + Int64(eid_c) * Int64(8))
                    c1_1 = b33_ld_global_i64(w1o1_i64 + Int64(eid_c) * Int64(8))
                    c2_1 = b33_ld_global_i64(w2o1_i64 + Int64(eid_c) * Int64(8))
                    if (
                        c1_0 >= Int64(0)
                        and c2_0 >= Int64(0)
                        and c1_1 >= Int64(0)
                        and c2_1 >= Int64(0)
                    ):
                        local_act = Int32(1)
            r_chk = r_chk + Int32(128)
        if tid == Int32(0):
            b3_st_shared_i32(s_flag + Uint32(8), Int32(0))
        cute.arch.sync_threads()
        if local_act != Int32(0):
            b3_st_shared_i32(s_flag + Uint32(8), Int32(1))
        cute.arch.sync_threads()
        any_active = b3_ld_shared_i32(s_flag + Uint32(8))

        if any_active == Int32(0):
            # Zero output only when caller expects fresh output (not accumulate_output=True).
            if per_route_out != Int32(0):
                n_u32_z = n_routes * Int32(self.hidden // 2)
                zi = cta * Int32(128) + tid
                z_step = grid_ctas * Int32(128)
                while zi < n_u32_z:
                    b3_st_global_u32(out_i64 + Int64(zi) * Int64(4), Uint32(0))
                    zi = zi + z_step
            elif acc_out == Int32(0):
                n_u32_z = m_tokens * Int32(self.hidden // 2)
                zi = cta * Int32(128) + tid
                z_step = grid_ctas * Int32(128)
                while zi < n_u32_z:
                    b3_st_global_u32(out_i64 + Int64(zi) * Int64(4), Uint32(0))
                    zi = zi + z_step
            if cta == Int32(0) and tid == Int32(0):
                _spin_wait_global_eq_i32_dual(ent_sense_addr, replay_tag)
                st_global_release_i32(epoch_addr, replay_tag)
        else:
            l2_policy = Uint64(0)
            cached_lut_rate = Int32(-1)
            if cutlass.const_expr(not self.per_rate_lut):
                bvt33_load_codebook_smem_v4_n(
                    s_lut, lut_ptr, Int32(0), tid, 128, self.lut_entries
                )
                cached_lut_rate = Int32(0)

            # Phase 0A: CTA 0 compacts active routes grouped by expert ID for L2 weight reuse.
            if cta == Int32(0):
                for i in cutlass.range_constexpr(4):
                    b3_st_shared_u32(
                        s_cnt + Uint32((tid + Int32(i * 128)) << Int32(2)), Uint32(0)
                    )
                cute.arch.sync_threads()
                r0 = tid
                while r0 < n_routes:
                    eid0 = b3_ld_nc_i32(tids_i64 + Int64(r0) * Int64(4))
                    if eid0 >= Int32(0) and eid0 < Int32(self.experts):
                        ok0 = Int32(1)
                        if skip_neg != Int32(0):
                            o10 = b33_ld_global_i64(w1o0_i64 + Int64(eid0) * Int64(8))
                            o20 = b33_ld_global_i64(w2o0_i64 + Int64(eid0) * Int64(8))
                            o11 = b33_ld_global_i64(w1o1_i64 + Int64(eid0) * Int64(8))
                            o21 = b33_ld_global_i64(w2o1_i64 + Int64(eid0) * Int64(8))
                            if (
                                o10 < Int64(0)
                                or o20 < Int64(0)
                                or o11 < Int64(0)
                                or o21 < Int64(0)
                            ):
                                ok0 = Int32(0)
                        if ok0 != Int32(0):
                            b3_atomic_add_shared_u32(
                                s_cnt + Uint32(eid0 << Int32(2)), Uint32(1)
                            )
                    r0 = r0 + Int32(128)
                cute.arch.sync_threads()
                if tid < Int32(32):
                    running = Int32(0)
                    for blk in cutlass.range_constexpr(16):
                        e_i = Int32(blk * 32) + tid
                        cnt_e = (
                            b3_ld_shared_i32(s_cnt + Uint32(e_i << Int32(2)))
                            if e_i < Int32(self.experts)
                            else Int32(0)
                        )
                        inc = cnt_e
                        for sh in cutlass.range_constexpr(5):
                            nv = b3_shfl_up_i32(inc, 1 << sh)
                            if tid >= Int32(1 << sh):
                                inc = inc + nv
                        exc = running + (inc - cnt_e)
                        if e_i < Int32(self.experts):
                            b3_st_shared_i32(s_off + Uint32(e_i << Int32(2)), exc)
                        tot_blk = Int32(b33_shfl_idx_u32(Uint32(inc), Int32(31)))
                        running = running + tot_blk
                    if tid == Int32(0):
                        b3_st_global_i32(d_meta_i64, running)
                cute.arch.sync_threads()
                r1 = tid
                while r1 < n_routes:
                    eid1 = b3_ld_nc_i32(tids_i64 + Int64(r1) * Int64(4))
                    if eid1 >= Int32(0) and eid1 < Int32(self.experts):
                        ok1 = Int32(1)
                        if skip_neg != Int32(0):
                            o10 = b33_ld_global_i64(w1o0_i64 + Int64(eid1) * Int64(8))
                            o20 = b33_ld_global_i64(w2o0_i64 + Int64(eid1) * Int64(8))
                            o11 = b33_ld_global_i64(w1o1_i64 + Int64(eid1) * Int64(8))
                            o21 = b33_ld_global_i64(w2o1_i64 + Int64(eid1) * Int64(8))
                            if (
                                o10 < Int64(0)
                                or o20 < Int64(0)
                                or o11 < Int64(0)
                                or o21 < Int64(0)
                            ):
                                ok1 = Int32(0)
                        if ok1 != Int32(0):
                            pos = Int32(
                                b3_atomic_add_shared_u32(
                                    s_off + Uint32(eid1 << Int32(2)), Uint32(1)
                                )
                            )
                            b3_st_global_i32(d_active_i64 + Int64(pos) * Int64(4), r1)
                    r1 = r1 + Int32(128)
                cute.arch.sync_threads()

            # Phase 0B: Shared input prep ONCE per token (BF16 -> H128 -> K32_PERM -> MXFP8).
            if prepacked == Int32(0):
                n_h128 = Int32(self.hidden // 128)
                n_prep_warps = m_tokens * n_h128
                wg = cta * Int32(4) + warp
                wg_step = grid_ctas * Int32(4)
                while wg < n_prep_warps:
                    tok_p = wg // n_h128
                    blk_p = wg - tok_p * n_h128
                    col_p = (blk_p << Int32(7)) + (lane << Int32(2))
                    xr0, xr1 = b3_ld_nc_v2_u32(
                        x_i64
                        + (Int64(tok_p) * Int64(self.hidden) + Int64(col_p)) * Int64(2)
                    )
                    xv0, xv1 = b3_unpack_bf16x2_to_f32x2(xr0)
                    xv2, xv3 = b3_unpack_bf16x2_to_f32x2(xr1)
                    if cutlass.const_expr(self.apply_h128_in):
                        xv0, xv1, xv2, xv3 = b3_had128_warp4(xv0, xv1, xv2, xv3, lane)
                    xv0, xv1, xv2, xv3 = b3_k32_perm_warp4(xv0, xv1, xv2, xv3, lane)
                    bmax = b3_fmax_f32(
                        b3_fmax_f32(b3_fabs_f32(xv0), b3_fabs_f32(xv1)),
                        b3_fmax_f32(b3_fabs_f32(xv2), b3_fabs_f32(xv3)),
                    )
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 1))
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 2))
                    bmax = b3_fmax_f32(bmax, b3_shfl_xor_f32(bmax, 4))
                    ue_p, inv_sp = b3_pow2_ceil_ue8m0(bmax)
                    q4_p = b3_f32x4_to_e4m3x4(xv0, xv1, xv2, xv3, inv_sp)
                    b3_st_global_u32(
                        pa_i64 + Int64(tok_p) * Int64(self.hidden) + Int64(col_p),
                        q4_p,
                    )
                    if (lane & Int32(7)) == Int32(0):
                        b3_st_global_u8(
                            sf_i64
                            + Int64(tok_p) * Int64(self.hidden // 32)
                            + Int64((blk_p << Int32(2)) + (lane >> Int32(3))),
                            ue_p,
                        )
                    wg = wg + wg_step

            # Barrier 0: packed_a, scale_flat, d_active_routes, d_meta[0] visible to all CTAs.
            _dual_grid_barrier(sync_base, 0, replay_tag, tid, grid_ctas)

            # Phase 1: Dual-Atom FC1 + SwiGLU/Activation (2x N-tile parallelism).
            n_active = Int32(b3_ld_cs_u32(d_meta_i64))
            n_n32_inter = Int32((self.inter + 31) // 32)
            n_per_route = n_n32_inter + n_n32_inter
            n_fc1_tasks = n_active * n_per_route
            n_k32_fc1 = Int32(self.hidden // 32)
            n_k64_fc1 = Int32((self.hidden + 63) // 64)
            is_up = (warp >> Int32(1)) if cutlass.const_expr(self.gated) else Int32(0)
            k_start_fc1 = (warp & Int32(1)) if cutlass.const_expr(self.gated) else warp
            k_step_fc1 = Int32(2) if cutlass.const_expr(self.gated) else Int32(4)
            w1_rs_stride = Int64(
                (2 * self.inter if cutlass.const_expr(self.gated) else self.inter) * 2
            )

            last_tok = Int32(-1)
            task_fc1 = cta
            while task_fc1 < n_fc1_tasks:
                a_idx = task_fc1 // n_per_route
                rem = task_fc1 - a_idx * n_per_route
                atom = Int32(1) if rem >= n_n32_inter else Int32(0)
                n32_idx = (rem - n_n32_inter) if atom != Int32(0) else rem

                route = Int32(b3_ld_cs_u32(d_active_i64 + Int64(a_idx) * Int64(4)))
                tok = route // Int32(self.topk)
                eid = b3_ld_nc_i32(tids_i64 + Int64(route) * Int64(4))
                rate = Int32(b3_ld_nc_u8(w1r_i64 + Int64(eid)))

                if cutlass.const_expr(self.per_rate_lut):
                    if rate != cached_lut_rate:
                        bvt33_load_codebook_smem_v4_n(
                            s_lut, lut_ptr, rate, tid, 128, self.lut_entries
                        )
                        cached_lut_rate = rate
                        cute.arch.sync_threads()

                if tok != last_tok:
                    a_base = pa_i64 + Int64(tok) * Int64(self.hidden)
                    sf_base = sf_i64 + Int64(tok) * Int64(self.hidden // 32)
                    n_v4 = self.hidden // 16
                    for it in cutlass.range_constexpr((n_v4 + 127) // 128):
                        idx_v = Int32(it * 128) + tid
                        if idx_v < Int32(n_v4):
                            v0, v1, v2, v3 = b3_ld_cs_v4_u32(
                                a_base + Int64(idx_v) * Int64(16)
                            )
                            b33_st_shared_v4_u32(
                                s_x + Uint32(idx_v << Int32(4)), v0, v1, v2, v3
                            )
                    n_sf_u32 = (self.hidden // 32 + 3) // 4
                    for it_sf in cutlass.range_constexpr((n_sf_u32 + 127) // 128):
                        idx_sf = Int32(it_sf * 128) + tid
                        if idx_sf < Int32(n_sf_u32):
                            b3_st_shared_u32(
                                s_sf_u8 + Uint32(idx_sf << Int32(2)),
                                b3_ld_cs_u32(sf_base + Int64(idx_sf) * Int64(4)),
                            )
                    cute.arch.sync_threads()
                    last_tok = tok

                w1c_sel = w1c1_i64 if atom != Int32(0) else w1c0_i64
                w1o_sel = w1o1_i64 if atom != Int32(0) else w1o0_i64
                w1s_sel = w1s1_i64 if atom != Int32(0) else w1s0_i64

                e_off = b33_ld_global_i64(w1o_sel + Int64(eid) * Int64(8))
                w1_base_e = w1c_sel + e_off
                sb64_stride = Int64(n_k64_fc1) * _p8k_sb_bytes_dyn(rate)
                n32_tot = (
                    ((n_n32_inter + n32_idx) if is_up != Int32(0) else n32_idx)
                    if cutlass.const_expr(self.gated)
                    else n32_idx
                )
                base_n32 = w1_base_e + Int64(n32_tot) * sb64_stride
                a0, a1, a2, a3 = _n32k64_dec_dispatch(
                    base_n32,
                    s_x,
                    s_sf_u8,
                    s_lut,
                    k_start_fc1,
                    k_step_fc1,
                    n_k64_fc1,
                    n_k32_fc1,
                    lane,
                    rate,
                    l2_policy,
                    self.use_noalloc,
                    self.lut_entries,
                    self.sign_xor_mode,
                    False,
                    rate_s_bits_packed=self.rate_s_bits_packed,
                )
                a0 = a0 + b3_shfl_xor_f32(a0, 1)
                a0 = a0 + b3_shfl_xor_f32(a0, 2)
                a1 = a1 + b3_shfl_xor_f32(a1, 1)
                a1 = a1 + b3_shfl_xor_f32(a1, 2)
                a2 = a2 + b3_shfl_xor_f32(a2, 1)
                a2 = a2 + b3_shfl_xor_f32(a2, 2)
                a3 = a3 + b3_shfl_xor_f32(a3, 1)
                a3 = a3 + b3_shfl_xor_f32(a3, 2)
                if t_in_4 == Int32(0):
                    p_off = warp * Int32(32) + r_in_8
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
                cute.arch.sync_threads()
                if tid < Int32(32):
                    col = n32_idx * Int32(32) + tid
                    if col < Int32(self.inter):
                        rs_base = w1s_sel + Int64(eid) * w1_rs_stride
                        rsg = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                        if cutlass.const_expr(self.gated):
                            rsu = b3_ld_nc_f16_as_f32(
                                rs_base + Int64(self.inter + col) * Int64(2)
                            )
                            g_val = (
                                b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(32) + tid) << Int32(2))
                                )
                            ) * rsg
                            u_val = (
                                b3_ld_shared_f32(
                                    s_part + Uint32((Int32(64) + tid) << Int32(2))
                                )
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(96) + tid) << Int32(2))
                                )
                            ) * rsu
                            act_v = b3_act_gated(
                                g_val, u_val, self.activation, self.clamp_scale
                            )
                        else:
                            g_val = (
                                b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(32) + tid) << Int32(2))
                                )
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(64) + tid) << Int32(2))
                                )
                                + b3_ld_shared_f32(
                                    s_part + Uint32((Int32(96) + tid) << Int32(2))
                                )
                            ) * rsg
                            act_v = b3_act_ungated(
                                g_val, self.activation, self.clamp_scale
                            )
                        act_dst = d_act_i64 + (
                            (Int64(route) * Int64(2) + Int64(atom)) * Int64(self.inter)
                            + Int64(col)
                        ) * Int64(2)
                        b3_st_global_f16_from_f32(act_dst, act_v)
                cute.arch.sync_threads()
                task_fc1 = task_fc1 + grid_ctas

            # Barrier 1: all dual-atom FC1 activations visible in d_act_dual.
            _dual_grid_barrier(sync_base, 1, replay_tag, tid, grid_ctas)

            # Phase 2: Fused Dual-Atom FC2 (atom0 + atom1 in FP32) + Top-K weighted reduction.
            n_h32 = Int32(self.hidden // 32)
            n_fc2_tasks = m_tokens * n_h32
            n_i128 = Int32(self.inter // 128)
            n_k32_fc2 = Int32(self.inter // 32)
            n_k64_fc2 = Int32((self.inter + 63) // 64)

            task_fc2 = cta
            while task_fc2 < n_fc2_tasks:
                tok = task_fc2 // n_h32
                h32 = task_fc2 - tok * n_h32
                tok_acc = Float32(0.0)
                tok_active = Int32(0)

                k_i = Int32(0)
                while k_i < Int32(self.topk):
                    route = tok * Int32(self.topk) + k_i
                    eid = b3_ld_nc_i32(tids_i64 + Int64(route) * Int64(4))
                    is_active = Int32(0)
                    o2_0 = Int64(-1)
                    o2_1 = Int64(-1)
                    if eid >= Int32(0) and eid < Int32(self.experts):
                        o2_0 = b33_ld_global_i64(w2o0_i64 + Int64(eid) * Int64(8))
                        o2_1 = b33_ld_global_i64(w2o1_i64 + Int64(eid) * Int64(8))
                        if skip_neg == Int32(0):
                            is_active = Int32(1)
                        else:
                            o1_0 = b33_ld_global_i64(w1o0_i64 + Int64(eid) * Int64(8))
                            o1_1 = b33_ld_global_i64(w1o1_i64 + Int64(eid) * Int64(8))
                            if (
                                o1_0 >= Int64(0)
                                and o2_0 >= Int64(0)
                                and o1_1 >= Int64(0)
                                and o2_1 >= Int64(0)
                            ):
                                is_active = Int32(1)

                    if is_active != Int32(0):
                        tok_active = Int32(1)
                        wk = Float32(0.0)
                        if per_route_out == Int32(0):
                            wk = b3_ld_nc_f32(twts_i64 + Int64(route) * Int64(4))
                        rate2 = Int32(b3_ld_nc_u8(w2r_i64 + Int64(eid)))
                        if cutlass.const_expr(self.per_rate_lut):
                            if rate2 != cached_lut_rate:
                                bvt33_load_codebook_smem_v4_n(
                                    s_lut, lut_ptr, rate2, tid, 128, self.lut_entries
                                )
                                cached_lut_rate = rate2
                                cute.arch.sync_threads()

                        sb64_stride2 = Int64(n_k64_fc2) * _p8k_sb_bytes_dyn(rate2)
                        route_val = Float32(0.0)
                        atom_i = Int32(0)
                        while atom_i < Int32(2):
                            act_base = d_act_i64 + (
                                Int64(route) * Int64(2) + Int64(atom_i)
                            ) * Int64(self.inter * 2)

                            # Power-of-two per-route normalization matching Bvt33DecW2FusedH128Kernel.
                            local_max = Float32(0.0)
                            blk_m = warp
                            while blk_m < n_i128:
                                col_m = (blk_m << Int32(7)) + (lane << Int32(2))
                                m0, m1 = b3_ld_cs_v2_u32(
                                    act_base + Int64(col_m) * Int64(2)
                                )
                                fv0, fv1 = b3_unpack_h2_to_f32x2(m0)
                                fv2, fv3 = b3_unpack_h2_to_f32x2(m1)
                                m01 = b3_fmax_f32(b3_fabs_f32(fv0), b3_fabs_f32(fv1))
                                m23 = b3_fmax_f32(b3_fabs_f32(fv2), b3_fabs_f32(fv3))
                                local_max = b3_fmax_f32(
                                    local_max, b3_fmax_f32(m01, m23)
                                )
                                blk_m = blk_m + Int32(4)
                            if cutlass.const_expr((self.inter % 128) == 64):
                                if warp == Int32(0) and lane < Int32(16):
                                    col_mt = (n_i128 << Int32(7)) + (lane << Int32(2))
                                    m0, m1 = b3_ld_cs_v2_u32(
                                        act_base + Int64(col_mt) * Int64(2)
                                    )
                                    fv0, fv1 = b3_unpack_h2_to_f32x2(m0)
                                    fv2, fv3 = b3_unpack_h2_to_f32x2(m1)
                                    m01 = b3_fmax_f32(
                                        b3_fabs_f32(fv0), b3_fabs_f32(fv1)
                                    )
                                    m23 = b3_fmax_f32(
                                        b3_fabs_f32(fv2), b3_fabs_f32(fv3)
                                    )
                                    local_max = b3_fmax_f32(
                                        local_max, b3_fmax_f32(m01, m23)
                                    )
                            local_max = b3_fmax_f32(
                                local_max, b3_shfl_xor_f32(local_max, 16)
                            )
                            local_max = b3_fmax_f32(
                                local_max, b3_shfl_xor_f32(local_max, 8)
                            )
                            local_max = b3_fmax_f32(
                                local_max, b3_shfl_xor_f32(local_max, 4)
                            )
                            local_max = b3_fmax_f32(
                                local_max, b3_shfl_xor_f32(local_max, 2)
                            )
                            local_max = b3_fmax_f32(
                                local_max, b3_shfl_xor_f32(local_max, 1)
                            )
                            if lane == Int32(0):
                                b3_st_shared_f32(
                                    s_part + Uint32(warp << Int32(2)), local_max
                                )
                            cute.arch.sync_threads()
                            raw_amax = b3_fmax_f32(
                                b3_fmax_f32(
                                    b3_ld_shared_f32(s_part),
                                    b3_ld_shared_f32(s_part + Uint32(4)),
                                ),
                                b3_fmax_f32(
                                    b3_ld_shared_f32(s_part + Uint32(8)),
                                    b3_ld_shared_f32(s_part + Uint32(12)),
                                ),
                            )
                            ue_act, inv_s_act = b3_pow2_ceil_ue8m0(
                                raw_amax * Float32(512.0)
                            )
                            s_act = b33_ue8m0_to_f32(ue_act)

                            blk_h = warp
                            while blk_h < n_i128:
                                col_h = (blk_h << Int32(7)) + (lane << Int32(2))
                                h0, h1 = b3_ld_cs_v2_u32(
                                    act_base + Int64(col_h) * Int64(2)
                                )
                                hv0, hv1 = b3_unpack_h2_to_f32x2(h0)
                                hv2, hv3 = b3_unpack_h2_to_f32x2(h1)
                                if cutlass.const_expr(self.apply_h128_mid):
                                    hv0, hv1, hv2, hv3 = b3_had128_warp4(
                                        hv0, hv1, hv2, hv3, lane
                                    )
                                hv0, hv1, hv2, hv3 = b3_k32_perm_warp4(
                                    hv0, hv1, hv2, hv3, lane
                                )
                                hv0 = hv0 * inv_s_act
                                hv1 = hv1 * inv_s_act
                                hv2 = hv2 * inv_s_act
                                hv3 = hv3 * inv_s_act
                                b3_st_shared_u32(
                                    s_x_h2 + Uint32((col_h >> Int32(1)) * Int32(4)),
                                    b3_pack_f32x2_to_h2_sat(hv0, hv1),
                                )
                                b3_st_shared_u32(
                                    s_x_h2
                                    + Uint32(
                                        ((col_h >> Int32(1)) + Int32(1)) * Int32(4)
                                    ),
                                    b3_pack_f32x2_to_h2_sat(hv2, hv3),
                                )
                                blk_h = blk_h + Int32(4)
                            if cutlass.const_expr((self.inter % 128) == 64):
                                if warp == Int32(0):
                                    col_ht = (n_i128 << Int32(7)) + (lane << Int32(2))
                                    hv0 = Float32(0.0)
                                    hv1 = Float32(0.0)
                                    hv2 = Float32(0.0)
                                    hv3 = Float32(0.0)
                                    if lane < Int32(16):
                                        h0, h1 = b3_ld_cs_v2_u32(
                                            act_base + Int64(col_ht) * Int64(2)
                                        )
                                        hv0, hv1 = b3_unpack_h2_to_f32x2(h0)
                                        hv2, hv3 = b3_unpack_h2_to_f32x2(h1)
                                    if cutlass.const_expr(self.apply_h128_mid):
                                        hv0, hv1, hv2, hv3 = b3_had64_warp4(
                                            hv0, hv1, hv2, hv3, lane
                                        )
                                    hv0, hv1, hv2, hv3 = b3_k32_perm_warp4(
                                        hv0, hv1, hv2, hv3, lane
                                    )
                                    hv0 = hv0 * inv_s_act
                                    hv1 = hv1 * inv_s_act
                                    hv2 = hv2 * inv_s_act
                                    hv3 = hv3 * inv_s_act
                                    if lane < Int32(16):
                                        b3_st_shared_u32(
                                            s_x_h2
                                            + Uint32((col_ht >> Int32(1)) * Int32(4)),
                                            b3_pack_f32x2_to_h2_sat(hv0, hv1),
                                        )
                                        b3_st_shared_u32(
                                            s_x_h2
                                            + Uint32(
                                                ((col_ht >> Int32(1)) + Int32(1))
                                                * Int32(4)
                                            ),
                                            b3_pack_f32x2_to_h2_sat(hv2, hv3),
                                        )
                            cute.arch.sync_threads()

                            w2_base_e = (
                                (w2c1_i64 + o2_1)
                                if atom_i != Int32(0)
                                else (w2c0_i64 + o2_0)
                            )
                            w2_rs_base = (
                                w2s1_i64 if atom_i != Int32(0) else w2s0_i64
                            ) + Int64(eid) * Int64(self.hidden * 2)
                            d0, d1, d2, d3 = _n32k64_dec_dispatch(
                                w2_base_e + Int64(h32) * sb64_stride2,
                                s_x_h2,
                                s_x_h2,
                                s_lut,
                                warp,
                                Int32(4),
                                n_k64_fc2,
                                n_k32_fc2,
                                lane,
                                rate2,
                                l2_policy,
                                self.use_noalloc,
                                self.lut_entries,
                                self.sign_xor_mode,
                                True,
                                rate_s_bits_packed=self.rate_s_bits_packed,
                            )
                            d0 = d0 + b3_shfl_xor_f32(d0, 1)
                            d0 = d0 + b3_shfl_xor_f32(d0, 2)
                            d1 = d1 + b3_shfl_xor_f32(d1, 1)
                            d1 = d1 + b3_shfl_xor_f32(d1, 2)
                            d2 = d2 + b3_shfl_xor_f32(d2, 1)
                            d2 = d2 + b3_shfl_xor_f32(d2, 2)
                            d3 = d3 + b3_shfl_xor_f32(d3, 1)
                            d3 = d3 + b3_shfl_xor_f32(d3, 2)
                            if t_in_4 == Int32(0):
                                p2 = warp * Int32(32) + r_in_8
                                b3_st_shared_f32(s_part + Uint32(p2 << Int32(2)), d0)
                                b3_st_shared_f32(
                                    s_part + Uint32((p2 + Int32(8)) << Int32(2)), d1
                                )
                                b3_st_shared_f32(
                                    s_part + Uint32((p2 + Int32(16)) << Int32(2)), d2
                                )
                                b3_st_shared_f32(
                                    s_part + Uint32((p2 + Int32(24)) << Int32(2)), d3
                                )
                            cute.arch.sync_threads()
                            if tid < Int32(32):
                                col_o = h32 * Int32(32) + tid
                                rs2 = (
                                    b3_ld_nc_f16_as_f32(
                                        w2_rs_base + Int64(col_o) * Int64(2)
                                    )
                                    * s_act
                                )
                                val_a = (
                                    b3_ld_shared_f32(s_part + Uint32(tid << Int32(2)))
                                    + b3_ld_shared_f32(
                                        s_part + Uint32((Int32(32) + tid) << Int32(2))
                                    )
                                    + b3_ld_shared_f32(
                                        s_part + Uint32((Int32(64) + tid) << Int32(2))
                                    )
                                    + b3_ld_shared_f32(
                                        s_part + Uint32((Int32(96) + tid) << Int32(2))
                                    )
                                ) * rs2
                                route_val = route_val + val_a
                            cute.arch.sync_threads()
                            atom_i = atom_i + Int32(1)

                        if tid < Int32(32):
                            if per_route_out != Int32(0):
                                col_o = h32 * Int32(32) + tid
                                b3_st_global_f16_from_f32(
                                    out_i64
                                    + (Int64(route) * Int64(self.hidden) + Int64(col_o))
                                    * Int64(2),
                                    route_val,
                                )
                            else:
                                tok_acc = tok_acc + route_val * wk
                    elif per_route_out != Int32(0):
                        if tid < Int32(32):
                            col_o = h32 * Int32(32) + tid
                            b3_st_global_f16_from_f32(
                                out_i64
                                + (Int64(route) * Int64(self.hidden) + Int64(col_o))
                                * Int64(2),
                                Float32(0.0),
                            )
                    k_i = k_i + Int32(1)

                if per_route_out == Int32(0):
                    if tid < Int32(32):
                        b3_st_shared_f32(s_part + Uint32(tid << Int32(2)), tok_acc)
                    cute.arch.sync_threads()
                    if tid < Int32(16):
                        col2 = h32 * Int32(32) + (tid << Int32(1))
                        out_addr = out_i64 + (
                            Int64(tok) * Int64(self.hidden) + Int64(col2)
                        ) * Int64(2)
                        ov0 = b3_ld_shared_f32(
                            s_part + Uint32((tid << Int32(1)) << Int32(2))
                        )
                        ov1 = b3_ld_shared_f32(
                            s_part + Uint32(((tid << Int32(1)) + Int32(1)) << Int32(2))
                        )
                        if acc_out != Int32(0):
                            if tok_active != Int32(0):
                                u_prev = b3_ld_cs_u32(out_addr)
                                e0, e1 = b3_unpack_bf16x2_to_f32x2(u_prev)
                                ov0 = ov0 + e0
                                ov1 = ov1 + e1
                                b3_st_global_u32(
                                    out_addr, b3_pack_f32x2_to_bf16x2(ov0, ov1)
                                )
                        else:
                            b3_st_global_u32(
                                out_addr, b3_pack_f32x2_to_bf16x2(ov0, ov1)
                            )
                cute.arch.sync_threads()
                task_fc2 = task_fc2 + grid_ctas

            if cta == Int32(0) and tid == Int32(0):
                _spin_wait_global_eq_i32_dual(ent_sense_addr, replay_tag)
                st_global_release_i32(epoch_addr, replay_tag)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


def query_dual_atom_blocks_per_sm(
    compiled_program,
    *,
    threads: int = 128,
    dynamic_smem_bytes: int = 0,
    allow_load: bool = False,
    device: torch.device | int | str | None = None,
    stream: object | None = None,
) -> int | None:
    """Query actual ``cuOccupancyMaxActiveBlocksPerMultiprocessor`` for the compiled kernel."""
    from b12x.decode._w4a8_layer import query_persistent_blocks_per_sm

    return query_persistent_blocks_per_sm(
        compiled_program,
        threads=threads,
        dynamic_smem_bytes=dynamic_smem_bytes,
        allow_load=allow_load,
        device=device,
        stream=stream,
    )


@program_cache
def compile_bvt33_mask_inactive_program(
    experts: int,
    use_pdl: bool,
    ordinal: int = 0,
):
    """Compile and cache ``Bvt33MaskInactiveRoutesKernel``."""
    with torch.cuda.device(int(ordinal)):
        stream = current_cuda_stream()
        kern = Bvt33MaskInactiveRoutesKernel(
            experts=int(experts), use_pdl=bool(use_pdl)
        )
        args = _fake_ptrs(4) + (Int32(0), stream)
        return b12x_compile(
            kern,
            *args,
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={kern.max_rregcount}",
            compile_spec=KernelCompileSpec.from_key(
                "bvt33_p8k.mask_inactive",
                BVT33_DUAL_ATOM_COMPILE_VERSION,
                (int(experts), bool(use_pdl)),
            ),
        )


@program_cache
def compile_bvt33_dual_atom_program(
    experts: int,
    topk: int,
    hidden: int,
    inter: int,
    apply_h128_in: bool,
    apply_h128_mid: bool,
    gated: bool,
    activation: str,
    clamp_scale: float,
    lut_entries: int,
    per_rate_lut: bool,
    sign_xor_mode: str,
    use_noalloc: bool,
    use_pdl: bool,
    rate_s_bits_packed: int,
    ordinal: int = 0,
):
    """Compile and cache ``Bvt33DualAtomDecodeKernel``."""
    with torch.cuda.device(int(ordinal)):
        stream = current_cuda_stream()
        kern = Bvt33DualAtomDecodeKernel(
            experts=int(experts),
            topk=int(topk),
            hidden=int(hidden),
            inter=int(inter),
            apply_h128_in=bool(apply_h128_in),
            apply_h128_mid=bool(apply_h128_mid),
            gated=bool(gated),
            activation=str(activation),
            clamp_scale=float(clamp_scale),
            lut_entries=int(lut_entries),
            per_rate_lut=bool(per_rate_lut),
            sign_xor_mode=str(sign_xor_mode),
            use_noalloc=bool(use_noalloc),
            use_pdl=bool(use_pdl),
            rate_s_bits_packed=int(rate_s_bits_packed),
        )
        args = _fake_ptrs(25) + (Int32(0), Int32(0), Int32(1), stream)
        key = (
            int(experts),
            int(topk),
            int(hidden),
            int(inter),
            bool(apply_h128_in),
            bool(apply_h128_mid),
            bool(gated),
            str(activation),
            float(clamp_scale),
            int(lut_entries),
            bool(per_rate_lut),
            str(sign_xor_mode),
            bool(use_noalloc),
            bool(use_pdl),
            int(rate_s_bits_packed),
            int(kern.max_rregcount),
        )
        compiled = b12x_compile(
            kern,
            *args,
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={kern.max_rregcount}",
            compile_spec=KernelCompileSpec.from_key(
                "bvt33_p8k.dual_atom_decode",
                BVT33_DUAL_ATOM_COMPILE_VERSION,
                key,
            ),
        )
        return compiled, kern.target_ctas_per_sm


def launch_bvt33_dual_atom_decode(
    compiled_prog,
    *,
    target_ctas_per_sm: int,
    device: torch.device,
    reserve_sms: int,
    measured_bpsm: int | None,
    ptr_args: tuple,
    m_tokens: int,
    flags: int,
    stream: cuda.CUstream,
) -> int | None:
    """Enforce active-SM co-residency guard and launch ``Bvt33DualAtomDecodeKernel``."""
    eff_stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    bpsm = measured_bpsm
    if bpsm is None and device.type == "cuda" and torch.cuda.is_initialized():
        bpsm = query_dual_atom_blocks_per_sm(
            compiled_prog,
            threads=128,
            dynamic_smem_bytes=0,
            allow_load=True,
            device=device,
            stream=eff_stream,
        )
    if bpsm == 0:
        raise RuntimeError(
            "Bvt33DualAtomDecodeKernel reported 0 active blocks/SM; refusing persistent launch"
        )
    if bpsm is None and device.type == "cuda" and torch.cuda.is_initialized():
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Bvt33DualAtomDecodeKernel occupancy is unmeasured during CUDA graph capture; "
                    "call load_programs() or run one eager warmup launch before capturing"
                )
    active_sms = max(1, int(get_active_sm_count(device, stream=eff_stream)))
    require_min_compute_sms(
        active_sms,
        device=device,
        stream=eff_stream,
        owner="Bvt33DualAtomDecodeKernel",
    )
    usable_sms = max(1, active_sms - int(reserve_sms))
    eff_bpsm = (
        min(int(target_ctas_per_sm), int(bpsm))
        if (bpsm is not None and bpsm > 0)
        else 1
    )
    grid_ctas = max(1, usable_sms * eff_bpsm)
    compiled_prog(
        *ptr_args,
        Int32(m_tokens),
        Int32(flags),
        Int32(grid_ctas),
        stream,
    )
    return bpsm


__all__ = [
    "BVT33_DUAL_ATOM_COMPILE_VERSION",
    "BVT33_DUAL_ATOM_MAX_TOKENS",
    "BVT33_DUAL_SYNC_WORDS",
    "DUAL_FLAG_ACCUMULATE",
    "DUAL_FLAG_PER_ROUTE_OUT",
    "DUAL_FLAG_PREPACKED_INPUT",
    "DUAL_FLAG_SKIP_NEGATIVE",
    "Bvt33DualAtomDecodeKernel",
    "Bvt33MaskInactiveRoutesKernel",
    "_bvt33_dual_atom_scratch_layout",
    "b33_ld_global_i64",
    "compile_bvt33_dual_atom_program",
    "compile_bvt33_mask_inactive_program",
    "dual_atom_decode_smem_u32",
    "init_bvt33_dual_atom_sync",
    "launch_bvt33_dual_atom_decode",
    "query_dual_atom_blocks_per_sm",
]
