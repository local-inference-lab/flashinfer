# SPDX-License-Identifier: Apache-2.0
"""Zero-fence PCIe Relaxed-Ordering (RO=1) Lamport TP16 Island collectives & Kimi epilogues.

Operates over the existing 4-island x 4-lane (6-peer/rank) PCIeIslandRSAllReduce topology
using a dedicated zero-initialized 2-slot Lamport region (`ro_offset`) with zero
`fence.sc.sys` instructions and zero separate flag TLPs:
  - BF16 `+0.0` (`0x0000`) is encoded as `-0.0` (`0x8000`) on publish via
    `st.relaxed.sys.global.v4.u32`; receivers poll `ld.relaxed.sys.global.v4.u32`
    until all 8 BF16 lanes are nonzero and immediately zero the local slot on consume.
  - All FP32 partial/final sums initialize from `+0.0f` and accumulate in exact
    `(0, 1, 2, 3)` lane/island order, preserving bit-exact (`torch.equal`) parity
    with IslandV4 / Triton even for all-zero inputs (`+0.0f + (-0.0f) == +0.0f`).
  - Fused Kimi K3.1 decode epilogues (`norm3584`, `resnorm7168`, `mix7168`) run on
    disjoint CTAs `[ab .. ab + rows - 1]` and consume `final_off` directly via
    per-vector zero-sentinel polling with no GPU-local grid barrier.
"""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import ld_global_v4_u32, st_global_v4_u32
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    cuda_device_context,
    cuda_stream_from_int_or_current,
    cuda_stream_to_int,
    current_cuda_stream,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr

from ._cute_intrinsics import (
    ld_relaxed_gpu_u32,
    ld_relaxed_sys_global_v4_u32,
    pack_f32x2_to_bf16x2,
    st_relaxed_sys_global_v4_u32,
    unpack_bf16x2,
)
from ._island_rs_cute import (
    _ISLAND_SIZE,
    _MAX_WORLD_SIZE,
    _add_rn_f32,
    _atom_acqrel_gpu_add_u32,
    _device_index_context_key,
    _div_full_f32,
    _validate_device_index,
    _fma_rn_f32,
    _mul_rn_f32,
    _pair_tree_dot_fma_f32,
    _store_relaxed_gpu_u32,
    _store_release_gpu_u32,
    _triton_bfly_reduce_8warps,
    _triton_rsqrt_3584,
    _triton_rsqrt_7168,
)
from ._island_slab_layout import (
    RO_HEADER_BYTES,
    ro_region_bytes,
    ro_slot_bytes_for_capacity,
)
from ._island_v4_mix import (
    _even_odd_sum_f32,
    _max_f32,
    _neg_f32,
    _sub_rn_f32,
    _tree_max_f32,
    _triton_bfly_reduce1_warps,
    _triton_bfly_reduce2_warps,
    _triton_exp_f32,
)


@cute.jit
def _publish_bf16_v4(
    address: Int64, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32
) -> None:
    e0 = (
        w0
        | (Uint32((w0 & Uint32(0xFFFF)) == Uint32(0)) << Uint32(15))
        | (Uint32((w0 & Uint32(0xFFFF0000)) == Uint32(0)) << Uint32(31))
    )
    e1 = (
        w1
        | (Uint32((w1 & Uint32(0xFFFF)) == Uint32(0)) << Uint32(15))
        | (Uint32((w1 & Uint32(0xFFFF0000)) == Uint32(0)) << Uint32(31))
    )
    e2 = (
        w2
        | (Uint32((w2 & Uint32(0xFFFF)) == Uint32(0)) << Uint32(15))
        | (Uint32((w2 & Uint32(0xFFFF0000)) == Uint32(0)) << Uint32(31))
    )
    e3 = (
        w3
        | (Uint32((w3 & Uint32(0xFFFF)) == Uint32(0)) << Uint32(15))
        | (Uint32((w3 & Uint32(0xFFFF0000)) == Uint32(0)) << Uint32(31))
    )
    st_relaxed_sys_global_v4_u32(address, e0, e1, e2, e3)


@cute.jit
def _canon_negzero_u32(w: Uint32) -> Uint32:
    """Clear the sign bit of any BF16 -0.0 (0x8000) lane -> +0.0 (0x0000)."""
    m_lo = Uint32((w & Uint32(0xFFFF)) == Uint32(0x8000)) << Uint32(15)
    m_hi = Uint32((w & Uint32(0xFFFF0000)) == Uint32(0x80000000)) << Uint32(31)
    return w ^ (m_lo | m_hi)


@cute.jit
def _wait_v4_nonzero_and_zero(address: Int64):
    w0, w1, w2, w3 = ld_relaxed_sys_global_v4_u32(address)
    while (
        ((w0 & Uint32(0xFFFF)) == Uint32(0))
        | ((w0 & Uint32(0xFFFF0000)) == Uint32(0))
        | ((w1 & Uint32(0xFFFF)) == Uint32(0))
        | ((w1 & Uint32(0xFFFF0000)) == Uint32(0))
        | ((w2 & Uint32(0xFFFF)) == Uint32(0))
        | ((w2 & Uint32(0xFFFF0000)) == Uint32(0))
        | ((w3 & Uint32(0xFFFF)) == Uint32(0))
        | ((w3 & Uint32(0xFFFF0000)) == Uint32(0))
    ):
        w0, w1, w2, w3 = ld_relaxed_sys_global_v4_u32(address)
    st_relaxed_sys_global_v4_u32(address, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
    return (
        _canon_negzero_u32(w0),
        _canon_negzero_u32(w1),
        _canon_negzero_u32(w2),
        _canon_negzero_u32(w3),
    )


@cute.jit
def _ro_enter_slot(
    self_base: Int64, ro_off: Int64, ro_slot_bytes: Int64, sh_gen, tidx: Int32
):
    if tidx == Int32(0):
        sh_gen[0] = ld_relaxed_gpu_u32(self_base + ro_off)
    cute.arch.barrier()
    gen = Uint32(sh_gen[0])
    slot = gen & Uint32(1)
    slot_base = ro_off + Int64(RO_HEADER_BYTES) + Int64(slot) * ro_slot_bytes
    return gen, slot_base


@cute.jit
def _ro_exit_slot(self_base: Int64, ro_off: Int64, gen: Uint32, tidx: Int32) -> None:
    cute.arch.barrier()
    if tidx == Int32(0):
        grid_x = Uint32(cute.arch.grid_dim()[0])
        arr_addr = self_base + ro_off + Int64(4)
        old = _atom_acqrel_gpu_add_u32(arr_addr, Uint32(1))
        if old + Uint32(1) == grid_x:
            _store_relaxed_gpu_u32(arr_addr, Uint32(0))
            _store_release_gpu_u32(self_base + ro_off, gen + Uint32(1))


@cute.jit
def _sum4_bf16_v4_exact(a, b, c, d):
    """Exact rank-ordered FP32 sum initialized from +0.0f (bit-exact with IslandV4)."""
    out = []
    for j in cutlass.range_constexpr(4):
        al, ah = unpack_bf16x2(a[j])
        bl, bh = unpack_bf16x2(b[j])
        cl, ch = unpack_bf16x2(c[j])
        dl, dh = unpack_bf16x2(d[j])
        sl = _add_rn_f32(
            _add_rn_f32(_add_rn_f32(_add_rn_f32(Float32(0.0), al), bl), cl), dl
        )
        sh = _add_rn_f32(
            _add_rn_f32(_add_rn_f32(_add_rn_f32(Float32(0.0), ah), bh), ch), dh
        )
        out.append(pack_f32x2_to_bf16x2(sl, sh))
    return out[0], out[1], out[2], out[3]


@cute.jit
def _add_bf16_v4(a, b):
    out = []
    for j in cutlass.range_constexpr(4):
        al, ah = unpack_bf16x2(a[j])
        bl, bh = unpack_bf16x2(b[j])
        out.append(pack_f32x2_to_bf16x2(_add_rn_f32(al, bl), _add_rn_f32(ah, bh)))
    return out[0], out[1], out[2], out[3]


@cute.jit
def _island_ro_push_full_to_final(
    slabs,
    self_base: Int64,
    inp: cute.Pointer,
    addend: cute.Pointer,
    slot_base: Int64,
    q_v4: Int64,
    qbytes: Int64,
    bidx: Int32,
    tidx: Int32,
    island: cutlass.Constexpr[int],
    lane: cutlass.Constexpr[int],
    ab: Int32,
    threads: cutlass.Constexpr[int],
    has_addend: cutlass.Constexpr[bool],
    publish_self_final: cutlass.Constexpr[bool],
) -> None:
    """Zero-fence 3-phase Sw4 x Cross3 Lamport AllReduce into `self_base + final_off`.

    When `publish_self_final=True`, writes the local rank's own reduced quarter into
    `self_base + final_off` using `_publish_bf16_v4` (nonzero sentinel) so disjoint
    epilogue CTAs can consume all 4 quarters uniformly via `_wait_v4_nonzero_and_zero`
    with zero GPU-local grid barrier.
    """
    s_off = slot_base
    p_off = s_off + Int64(4) * qbytes
    f_off = p_off + Int64(4) * qbytes
    stride = Int64(ab) * Int64(threads)
    start = Int64(bidx) * Int64(threads) + Int64(tidx)
    in_addr = Int64(inp.toint())
    add_addr = Int64(addend.toint())

    # Phase 1: Intra-island Lamport push (3 remote quarters -> 3 intra-switch peers).
    idx = start
    while idx < q_v4:
        for d in cutlass.range_constexpr(1, 4):
            dl = lane ^ d
            peer = island * 4 + dl
            w = ld_global_v4_u32(in_addr + Int64(dl) * qbytes + idx * Int64(16))
            if cutlass.const_expr(has_addend):
                aw = ld_global_v4_u32(add_addr + Int64(dl) * qbytes + idx * Int64(16))
                w = _add_bf16_v4(w, aw)
            _publish_bf16_v4(
                Int64(slabs[peer].toint())
                + s_off
                + Int64(lane) * qbytes
                + idx * Int64(16),
                w[0],
                w[1],
                w[2],
                w[3],
            )
        idx += stride

    # Phase 2: Poll 3 intra-island peers -> FP32 reduce -> push partial to 3 cross-island peers.
    mine_in = in_addr + Int64(lane) * qbytes
    mine_add = add_addr + Int64(lane) * qbytes
    idx = start
    while idx < q_v4:
        ws = []
        for p in cutlass.range_constexpr(4):
            if cutlass.const_expr(p == lane):
                w = ld_global_v4_u32(mine_in + idx * Int64(16))
                if cutlass.const_expr(has_addend):
                    aw = ld_global_v4_u32(mine_add + idx * Int64(16))
                    w = _add_bf16_v4(w, aw)
                ws.append(w)
            else:
                ws.append(
                    _wait_v4_nonzero_and_zero(
                        self_base + s_off + Int64(p) * qbytes + idx * Int64(16)
                    )
                )
        r0, r1, r2, r3 = _sum4_bf16_v4_exact(ws[0], ws[1], ws[2], ws[3])
        for d in cutlass.range_constexpr(1, 4):
            peer = (island ^ d) * 4 + lane
            _publish_bf16_v4(
                Int64(slabs[peer].toint())
                + p_off
                + Int64(island) * qbytes
                + idx * Int64(16),
                r0,
                r1,
                r2,
                r3,
            )
        st_global_v4_u32(
            self_base + p_off + Int64(island) * qbytes + idx * Int64(16),
            r0,
            r1,
            r2,
            r3,
        )
        idx += stride

    # Phase 3: Poll 3 cross-island peers -> FP32 reduce -> push final quarter to 3 intra-island peers.
    idx = start
    while idx < q_v4:
        ws = []
        for isl in cutlass.range_constexpr(4):
            if cutlass.const_expr(isl == island):
                p_self = self_base + p_off + Int64(isl) * qbytes + idx * Int64(16)
                ws.append(ld_global_v4_u32(p_self))
                st_relaxed_sys_global_v4_u32(
                    p_self, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                )
            else:
                ws.append(
                    _wait_v4_nonzero_and_zero(
                        self_base + p_off + Int64(isl) * qbytes + idx * Int64(16)
                    )
                )
        r0, r1, r2, r3 = _sum4_bf16_v4_exact(ws[0], ws[1], ws[2], ws[3])
        for d in cutlass.range_constexpr(1, 4):
            peer = island * 4 + (lane ^ d)
            _publish_bf16_v4(
                Int64(slabs[peer].toint())
                + f_off
                + Int64(lane) * qbytes
                + idx * Int64(16),
                r0,
                r1,
                r2,
                r3,
            )
        if cutlass.const_expr(publish_self_final):
            _publish_bf16_v4(
                self_base + f_off + Int64(lane) * qbytes + idx * Int64(16),
                r0,
                r1,
                r2,
                r3,
            )
        else:
            st_global_v4_u32(
                self_base + f_off + Int64(lane) * qbytes + idx * Int64(16),
                r0,
                r1,
                r2,
                r3,
            )
        idx += stride


# =====================================================================
# 1. Standalone IslandRO AllReduce (decode & medium payloads, 0 fences)
# =====================================================================
class _IslandROAllReduceLaunch:
    def __init__(self, rank: int, threads: int = 256) -> None:
        self._rank = int(rank)
        self._island = self._rank // _ISLAND_SIZE
        self._lane = self._rank % _ISLAND_SIZE
        self._threads = int(threads)

    @cute.jit
    def __call__(
        self,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        s8: cute.Pointer,
        s9: cute.Pointer,
        s10: cute.Pointer,
        s11: cute.Pointer,
        s12: cute.Pointer,
        s13: cute.Pointer,
        s14: cute.Pointer,
        s15: cute.Pointer,
        inp: cute.Pointer,
        out: cute.Pointer,
        ro_off: Int64,
        ro_slot_bytes: Int64,
        q_v4: Int64,
        qbytes: Int64,
        active_blocks: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
            s11,
            s12,
            s13,
            s14,
            s15,
            inp,
            out,
            ro_off,
            ro_slot_bytes,
            q_v4,
            qbytes,
        ).launch(grid=(active_blocks, 1, 1), block=(self._threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        s8: cute.Pointer,
        s9: cute.Pointer,
        s10: cute.Pointer,
        s11: cute.Pointer,
        s12: cute.Pointer,
        s13: cute.Pointer,
        s14: cute.Pointer,
        s15: cute.Pointer,
        inp: cute.Pointer,
        out: cute.Pointer,
        ro_off: Int64,
        ro_slot_bytes: Int64,
        q_v4: Int64,
        qbytes: Int64,
    ) -> None:
        slabs = (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
        tidx = Int32(cute.arch.thread_idx()[0])
        bidx = Int32(cute.arch.block_idx()[0])
        ab = Int32(cute.arch.grid_dim()[0])
        self_base = Int64(slabs[self._rank].toint())
        alloc = cutlass.utils.SmemAllocator()
        sh_gen = alloc.allocate_tensor(Uint32, cute.make_layout((1,)), byte_alignment=4)
        gen, slot_base = _ro_enter_slot(self_base, ro_off, ro_slot_bytes, sh_gen, tidx)

        _island_ro_push_full_to_final(
            slabs,
            self_base,
            inp,
            inp,
            slot_base,
            q_v4,
            qbytes,
            bidx,
            tidx,
            self._island,
            self._lane,
            ab,
            self._threads,
            False,
            False,
        )

        f_off = slot_base + Int64(8) * qbytes
        out_addr = Int64(out.toint())
        stride = Int64(ab) * Int64(self._threads)
        start = Int64(bidx) * Int64(self._threads) + Int64(tidx)
        idx = start
        while idx < q_v4:
            # Own quarter (already stored cleanly without sentinel); zero after read
            # to preserve the all-zero slot invariant across varying payload sizes.
            f_self = self_base + f_off + Int64(self._lane) * qbytes + idx * Int64(16)
            w_own = ld_global_v4_u32(f_self)
            st_relaxed_sys_global_v4_u32(
                f_self, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            )
            st_global_v4_u32(
                out_addr + Int64(self._lane) * qbytes + idx * Int64(16),
                w_own[0],
                w_own[1],
                w_own[2],
                w_own[3],
            )
            for d in cutlass.range_constexpr(1, 4):
                dl = self._lane ^ d
                w0, w1, w2, w3 = _wait_v4_nonzero_and_zero(
                    self_base + f_off + Int64(dl) * qbytes + idx * Int64(16)
                )
                st_global_v4_u32(
                    out_addr + Int64(dl) * qbytes + idx * Int64(16), w0, w1, w2, w3
                )
            idx += stride

        _ro_exit_slot(self_base, ro_off, gen, tidx)


# =====================================================================
# 2. Fused IslandRO + RMSNorm(3584 -> 224), rows=1..64, ZERO fences/barriers!
# =====================================================================
class _IslandRONorm3584Launch:
    def __init__(
        self, rank: int, rows: int, active_blocks: int, epi_ctas: int | None = None
    ) -> None:
        self._rank = int(rank)
        self._island = self._rank // _ISLAND_SIZE
        self._lane = self._rank % _ISLAND_SIZE
        self._rows = int(rows)
        self._ab = int(active_blocks)
        self._epi_ctas = min(self._rows, 32) if epi_ctas is None else int(epi_ctas)
        self._threads = 256

    @cute.jit
    def __call__(
        self,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        s8: cute.Pointer,
        s9: cute.Pointer,
        s10: cute.Pointer,
        s11: cute.Pointer,
        s12: cute.Pointer,
        s13: cute.Pointer,
        s14: cute.Pointer,
        s15: cute.Pointer,
        inp: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        begin_ptr: cute.Pointer,
        ro_off: Int64,
        ro_slot_bytes: Int64,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
            s11,
            s12,
            s13,
            s14,
            s15,
            inp,
            weight,
            out,
            begin_ptr,
            ro_off,
            ro_slot_bytes,
            eps,
        ).launch(
            grid=(self._ab + self._epi_ctas, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        s8: cute.Pointer,
        s9: cute.Pointer,
        s10: cute.Pointer,
        s11: cute.Pointer,
        s12: cute.Pointer,
        s13: cute.Pointer,
        s14: cute.Pointer,
        s15: cute.Pointer,
        inp: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        begin_ptr: cute.Pointer,
        ro_off: Int64,
        ro_slot_bytes: Int64,
        eps: Float32,
    ) -> None:
        slabs = (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
        tidx = Int32(cute.arch.thread_idx()[0])
        bidx = Int32(cute.arch.block_idx()[0])
        self_base = Int64(slabs[self._rank].toint())
        alloc = cutlass.utils.SmemAllocator()
        sh_gen = alloc.allocate_tensor(Uint32, cute.make_layout((1,)), byte_alignment=4)
        sh_red = alloc.allocate_tensor(
            Float32, cute.make_layout((32,)), byte_alignment=16
        )
        # Cache 3584 BF16 = 448 v4 = 1792 u32 in SMEM (7 KiB) so final_off is read & zeroed once.
        sh_row = alloc.allocate_tensor(
            Uint32, cute.make_layout((1792,)), byte_alignment=16
        )

        gen, slot_base = _ro_enter_slot(self_base, ro_off, ro_slot_bytes, sh_gen, tidx)
        qbytes = Int64(self._rows * (3584 // 2))
        q_v4 = Int64(self._rows * (3584 // 32))

        if bidx < Int32(self._ab):
            _island_ro_push_full_to_final(
                slabs,
                self_base,
                inp,
                inp,
                slot_base,
                q_v4,
                qbytes,
                bidx,
                tidx,
                self._island,
                self._lane,
                Int32(self._ab),
                256,
                False,
                True,
            )
        else:
            f_off = slot_base + Int64(8) * qbytes
            # Preload weight slice (28 v4 = 224 BF16) once while waiting for AR!
            wt0, wt1, wt2, wt3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            begin_pack = Int32(0)
            if tidx < Int32(28):
                wt0, wt1, wt2, wt3 = ld_global_v4_u32(
                    Int64(weight.toint()) + Int64(tidx) * Int64(16)
                )
                begin_pack = Int32(cute.arch.load(begin_ptr, Int32)) // Int32(8)
            row = Int64(bidx - Int32(self._ab))
            while row < Int64(self._rows):
                row_addr = self_base + f_off + row * Int64(3584 * 2)
                u = cute.make_rmem_tensor((16,), Float32)
                w0 = _wait_v4_nonzero_and_zero(row_addr + Int64(tidx) * Int64(16))
                for j in cutlass.range_constexpr(4):
                    sh_row[tidx * Int32(4) + Int32(j)] = w0[j]
                    lo, hi = unpack_bf16x2(w0[j])
                    u[j * 2] = lo
                    u[j * 2 + 1] = hi
                for k in cutlass.range_constexpr(8, 16):
                    u[k] = Float32(0.0)
                if tidx < Int32(192):
                    pidx1 = tidx + Int32(256)
                    w1 = _wait_v4_nonzero_and_zero(row_addr + Int64(pidx1) * Int64(16))
                    for j in cutlass.range_constexpr(4):
                        sh_row[pidx1 * Int32(4) + Int32(j)] = w1[j]
                        lo, hi = unpack_bf16x2(w1[j])
                        u[8 + j * 2] = lo
                        u[8 + j * 2 + 1] = hi
                ss = _pair_tree_dot_fma_f32(u, u, 16)
                tot = _triton_bfly_reduce_8warps(ss, sh_red, tidx)
                rstd = _triton_rsqrt_3584(tot, eps)
                if tidx < Int32(28):
                    col_pack = begin_pack + tidx
                    wt = (wt0, wt1, wt2, wt3)
                    ow = []
                    for j in cutlass.range_constexpr(4):
                        xl, xh = unpack_bf16x2(sh_row[col_pack * Int32(4) + Int32(j)])
                        wl, wh = unpack_bf16x2(wt[j])
                        np = pack_f32x2_to_bf16x2(
                            _mul_rn_f32(xl, rstd), _mul_rn_f32(xh, rstd)
                        )
                        nl, nh = unpack_bf16x2(np)
                        ow.append(
                            pack_f32x2_to_bf16x2(
                                _mul_rn_f32(nl, wl), _mul_rn_f32(nh, wh)
                            )
                        )
                    st_global_v4_u32(
                        Int64(out.toint())
                        + (row * Int64(28) + Int64(tidx)) * Int64(16),
                        ow[0],
                        ow[1],
                        ow[2],
                        ow[3],
                    )
                if cutlass.const_expr(self._rows > self._epi_ctas):
                    cute.arch.barrier()
                row += Int64(self._epi_ctas)

        _ro_exit_slot(self_base, ro_off, gen, tidx)


# =====================================================================
# 5. Fused IslandRO + ResAdd + RMSNorm(7168), rows=1..64, ZERO fences/barriers!
# =====================================================================
class _IslandROResNorm7168Launch:
    def __init__(
        self, rank: int, rows: int, active_blocks: int, epi_ctas: int | None = None
    ) -> None:
        self._rank = int(rank)
        self._island = self._rank // _ISLAND_SIZE
        self._lane = self._rank % _ISLAND_SIZE
        self._rows = int(rows)
        self._ab = int(active_blocks)
        self._epi_ctas = min(self._rows, 32) if epi_ctas is None else int(epi_ctas)
        self._threads = 256

    @cute.jit
    def __call__(
        self,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        s8: cute.Pointer,
        s9: cute.Pointer,
        s10: cute.Pointer,
        s11: cute.Pointer,
        s12: cute.Pointer,
        s13: cute.Pointer,
        s14: cute.Pointer,
        s15: cute.Pointer,
        inp: cute.Pointer,
        residual: cute.Pointer,
        weight: cute.Pointer,
        res_out: cute.Pointer,
        norm_out: cute.Pointer,
        ro_off: Int64,
        ro_slot_bytes: Int64,
        res_stride: Int64,
        res_out_stride: Int64,
        norm_out_stride: Int64,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
            s11,
            s12,
            s13,
            s14,
            s15,
            inp,
            residual,
            weight,
            res_out,
            norm_out,
            ro_off,
            ro_slot_bytes,
            res_stride,
            res_out_stride,
            norm_out_stride,
            eps,
        ).launch(
            grid=(self._ab + self._epi_ctas, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        s8: cute.Pointer,
        s9: cute.Pointer,
        s10: cute.Pointer,
        s11: cute.Pointer,
        s12: cute.Pointer,
        s13: cute.Pointer,
        s14: cute.Pointer,
        s15: cute.Pointer,
        inp: cute.Pointer,
        residual: cute.Pointer,
        weight: cute.Pointer,
        res_out: cute.Pointer,
        norm_out: cute.Pointer,
        ro_off: Int64,
        ro_slot_bytes: Int64,
        res_stride: Int64,
        res_out_stride: Int64,
        norm_out_stride: Int64,
        eps: Float32,
    ) -> None:
        slabs = (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
        tidx = Int32(cute.arch.thread_idx()[0])
        bidx = Int32(cute.arch.block_idx()[0])
        self_base = Int64(slabs[self._rank].toint())
        alloc = cutlass.utils.SmemAllocator()
        sh_gen = alloc.allocate_tensor(Uint32, cute.make_layout((1,)), byte_alignment=4)
        sh_red = alloc.allocate_tensor(
            Float32, cute.make_layout((32,)), byte_alignment=16
        )

        gen, slot_base = _ro_enter_slot(self_base, ro_off, ro_slot_bytes, sh_gen, tidx)
        qbytes = Int64(self._rows * (7168 // 2))
        q_v4 = Int64(self._rows * (7168 // 32))

        if bidx < Int32(self._ab):
            _island_ro_push_full_to_final(
                slabs,
                self_base,
                inp,
                inp,
                slot_base,
                q_v4,
                qbytes,
                bidx,
                tidx,
                self._island,
                self._lane,
                Int32(self._ab),
                256,
                False,
                True,
            )
        else:
            f_off = slot_base + Int64(8) * qbytes
            w_addr = Int64(weight.toint())
            # Preload weight once across all rows owned by this persistent CTA!
            wt_w = cute.make_rmem_tensor((16,), Uint32)
            for seg in cutlass.range_constexpr(3):
                pidx = tidx + Int32(seg * 256)
                wv = ld_global_v4_u32(w_addr + Int64(pidx) * Int64(16))
                for j in cutlass.range_constexpr(4):
                    wt_w[seg * 4 + j] = wv[j]
            for j in cutlass.range_constexpr(12, 16):
                wt_w[j] = Uint32(0)
            if tidx < Int32(128):
                pidx = tidx + Int32(768)
                wv = ld_global_v4_u32(w_addr + Int64(pidx) * Int64(16))
                for j in cutlass.range_constexpr(4):
                    wt_w[12 + j] = wv[j]

            row = Int64(bidx - Int32(self._ab))
            while row < Int64(self._rows):
                red_addr = self_base + f_off + row * Int64(7168 * 2)
                res_addr = Int64(residual.toint()) + row * res_stride * Int64(2)
                rout_addr = Int64(res_out.toint()) + row * res_out_stride * Int64(2)
                nout_addr = Int64(norm_out.toint()) + row * norm_out_stride * Int64(2)

                rs_w = cute.make_rmem_tensor((16,), Uint32)
                for seg in cutlass.range_constexpr(3):
                    pidx = tidx + Int32(seg * 256)
                    rv = ld_global_v4_u32(res_addr + Int64(pidx) * Int64(16))
                    for j in cutlass.range_constexpr(4):
                        rs_w[seg * 4 + j] = rv[j]
                for j in cutlass.range_constexpr(12, 16):
                    rs_w[j] = Uint32(0)
                if tidx < Int32(128):
                    pidx = tidx + Int32(768)
                    rv = ld_global_v4_u32(res_addr + Int64(pidx) * Int64(16))
                    for j in cutlass.range_constexpr(4):
                        rs_w[12 + j] = rv[j]

                u = cute.make_rmem_tensor((32,), Float32)
                for seg in cutlass.range_constexpr(3):
                    pidx = tidx + Int32(seg * 256)
                    rd = _wait_v4_nonzero_and_zero(red_addr + Int64(pidx) * Int64(16))
                    pk = []
                    for j in cutlass.range_constexpr(4):
                        rl, rh = unpack_bf16x2(rd[j])
                        sl, sh = unpack_bf16x2(rs_w[seg * 4 + j])
                        p = pack_f32x2_to_bf16x2(
                            _add_rn_f32(sl, rl), _add_rn_f32(sh, rh)
                        )
                        pk.append(p)
                        ul, uh = unpack_bf16x2(p)
                        u[seg * 8 + j * 2] = ul
                        u[seg * 8 + j * 2 + 1] = uh
                    st_global_v4_u32(
                        rout_addr + Int64(pidx) * Int64(16), pk[0], pk[1], pk[2], pk[3]
                    )
                for k in cutlass.range_constexpr(24, 32):
                    u[k] = Float32(0.0)
                if tidx < Int32(128):
                    pidx = tidx + Int32(768)
                    rd = _wait_v4_nonzero_and_zero(red_addr + Int64(pidx) * Int64(16))
                    pk = []
                    for j in cutlass.range_constexpr(4):
                        rl, rh = unpack_bf16x2(rd[j])
                        sl, sh = unpack_bf16x2(rs_w[12 + j])
                        p = pack_f32x2_to_bf16x2(
                            _add_rn_f32(sl, rl), _add_rn_f32(sh, rh)
                        )
                        pk.append(p)
                        ul, uh = unpack_bf16x2(p)
                        u[24 + j * 2] = ul
                        u[24 + j * 2 + 1] = uh
                    st_global_v4_u32(
                        rout_addr + Int64(pidx) * Int64(16), pk[0], pk[1], pk[2], pk[3]
                    )
                ss = _pair_tree_dot_fma_f32(u, u, 32)
                tot = _triton_bfly_reduce_8warps(ss, sh_red, tidx)
                rstd = _triton_rsqrt_7168(tot, eps)

                for seg in cutlass.range_constexpr(3):
                    pidx = tidx + Int32(seg * 256)
                    ow = []
                    for j in cutlass.range_constexpr(4):
                        wl, wh = unpack_bf16x2(wt_w[seg * 4 + j])
                        np = pack_f32x2_to_bf16x2(
                            _mul_rn_f32(u[seg * 8 + j * 2], rstd),
                            _mul_rn_f32(u[seg * 8 + j * 2 + 1], rstd),
                        )
                        nl, nh = unpack_bf16x2(np)
                        ow.append(
                            pack_f32x2_to_bf16x2(
                                _mul_rn_f32(nl, wl), _mul_rn_f32(nh, wh)
                            )
                        )
                    st_global_v4_u32(
                        nout_addr + Int64(pidx) * Int64(16), ow[0], ow[1], ow[2], ow[3]
                    )
                if tidx < Int32(128):
                    pidx = tidx + Int32(768)
                    ow = []
                    for j in cutlass.range_constexpr(4):
                        wl, wh = unpack_bf16x2(wt_w[12 + j])
                        np = pack_f32x2_to_bf16x2(
                            _mul_rn_f32(u[24 + j * 2], rstd),
                            _mul_rn_f32(u[24 + j * 2 + 1], rstd),
                        )
                        nl, nh = unpack_bf16x2(np)
                        ow.append(
                            pack_f32x2_to_bf16x2(
                                _mul_rn_f32(nl, wl), _mul_rn_f32(nh, wh)
                            )
                        )
                    st_global_v4_u32(
                        nout_addr + Int64(pidx) * Int64(16), ow[0], ow[1], ow[2], ow[3]
                    )
                if cutlass.const_expr(self._rows > self._epi_ctas):
                    cute.arch.barrier()
                row += Int64(self._epi_ctas)

        _ro_exit_slot(self_base, ro_off, gen, tidx)


# =====================================================================
# 6. Fused IslandRO + AttnRes _mix + RMSNorm(7168), rows=1..64, ZERO fences/barriers!
# =====================================================================
class _IslandROMix7168Launch:
    """Fused TP16 Zero-Fence Lamport IslandRO AllReduce (+ optional addend) on CTAs [0..ab-1]
    with CONCURRENT committed-block AttnRes mixing on CTAs [ab..ab+rows-1], consuming
    `final_off` directly via per-vector zero-sentinel polling (bit-exact with Triton _reduced_mix)."""

    def __init__(
        self,
        rank: int,
        rows: int,
        active_blocks: int,
        sources: int,
        write: int,
        mode: int,
        aux: bool,
        has_addend: bool,
        epi_ctas: int | None = None,
    ) -> None:
        if mode not in (1, 2):
            raise ValueError(
                f"IslandRO mix7168 requires mode in (1=ADD, 2=REPLACE), got {mode}"
            )
        self._rank = int(rank)
        self._island = self._rank // _ISLAND_SIZE
        self._lane = self._rank % _ISLAND_SIZE
        self._rows = int(rows)
        self._ab = int(active_blocks)
        self._epi_ctas = min(self._rows, 32) if epi_ctas is None else int(epi_ctas)
        self._sources = int(sources)
        self._write = int(write)
        self._mode = int(mode)
        self._aux = bool(aux)
        self._has_addend = bool(has_addend)
        self._tile = 2 if self._sources <= 1 else 4
        self._warps = 4 if self._sources <= 1 else 8
        self._m_threads = self._warps * 32
        self._segs = 8192 // (self._m_threads * 8)
        self._nelem = self._segs * 8
        self._nwords = self._segs * 4

    @cute.jit
    def __call__(
        self,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        s8: cute.Pointer,
        s9: cute.Pointer,
        s10: cute.Pointer,
        s11: cute.Pointer,
        s12: cute.Pointer,
        s13: cute.Pointer,
        s14: cute.Pointer,
        s15: cute.Pointer,
        inp: cute.Pointer,
        addend: cute.Pointer,
        pref: cute.Pointer,
        blocks_t: cute.Pointer,
        score: cute.Pointer,
        norm: cute.Pointer,
        out: cute.Pointer,
        mix_out: cute.Pointer,
        ro_off: Int64,
        ro_slot_bytes: Int64,
        p_s: Int64,
        br_s: Int64,
        b_s: Int64,
        o_s: Int64,
        m_s: Int64,
        eps: Float32,
        oeps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
            s11,
            s12,
            s13,
            s14,
            s15,
            inp,
            addend,
            pref,
            blocks_t,
            score,
            norm,
            out,
            mix_out,
            ro_off,
            ro_slot_bytes,
            p_s,
            br_s,
            b_s,
            o_s,
            m_s,
            eps,
            oeps,
        ).launch(
            grid=(self._ab + self._epi_ctas, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        s0: cute.Pointer,
        s1: cute.Pointer,
        s2: cute.Pointer,
        s3: cute.Pointer,
        s4: cute.Pointer,
        s5: cute.Pointer,
        s6: cute.Pointer,
        s7: cute.Pointer,
        s8: cute.Pointer,
        s9: cute.Pointer,
        s10: cute.Pointer,
        s11: cute.Pointer,
        s12: cute.Pointer,
        s13: cute.Pointer,
        s14: cute.Pointer,
        s15: cute.Pointer,
        inp: cute.Pointer,
        addend: cute.Pointer,
        pref: cute.Pointer,
        blocks_t: cute.Pointer,
        score: cute.Pointer,
        norm: cute.Pointer,
        out: cute.Pointer,
        mix_out: cute.Pointer,
        ro_off: Int64,
        ro_slot_bytes: Int64,
        p_s: Int64,
        br_s: Int64,
        b_s: Int64,
        o_s: Int64,
        m_s: Int64,
        eps: Float32,
        oeps: Float32,
    ) -> None:
        slabs = (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
        tidx = Int32(cute.arch.thread_idx()[0])
        bidx = Int32(cute.arch.block_idx()[0])
        self_base = Int64(slabs[self._rank].toint())
        alloc = cutlass.utils.SmemAllocator()
        sh_gen = alloc.allocate_tensor(Uint32, cute.make_layout((1,)), byte_alignment=4)
        sh_red = alloc.allocate_tensor(
            Float32, cute.make_layout((32,)), byte_alignment=16
        )

        gen, slot_base = _ro_enter_slot(self_base, ro_off, ro_slot_bytes, sh_gen, tidx)
        qbytes = Int64(self._rows * (7168 // 2))
        q_v4 = Int64(self._rows * (7168 // 32))

        if bidx < Int32(self._ab):
            _island_ro_push_full_to_final(
                slabs,
                self_base,
                inp,
                addend,
                slot_base,
                q_v4,
                qbytes,
                bidx,
                tidx,
                self._island,
                self._lane,
                Int32(self._ab),
                256,
                self._has_addend,
                True,
            )
        else:
            f_off = slot_base + Int64(8) * qbytes
            nm_addr = Int64(norm.toint())
            sw = cute.make_rmem_tensor((self._nelem,), Float32)
            for k in cutlass.range_constexpr(self._nelem):
                sw[k] = Float32(0.0)
            if cutlass.const_expr(self._sources > 0):
                if tidx < Int32(self._m_threads):
                    st_t = cute.make_tensor(score, cute.make_layout((Int64(7168),)))
                    for seg in cutlass.range_constexpr(self._segs):
                        pidx = tidx + Int32(seg * self._m_threads)
                        if pidx < Int32(896):
                            for j in cutlass.range_constexpr(8):
                                sw[seg * 8 + j] = st_t[
                                    Int64(pidx) * Int64(8) + Int64(j)
                                ]
            norm_w = cute.make_rmem_tensor((self._nwords,), Uint32)
            for k in cutlass.range_constexpr(self._nwords):
                norm_w[k] = Uint32(0)
            if tidx < Int32(self._m_threads):
                for seg in cutlass.range_constexpr(self._segs):
                    pidx = tidx + Int32(seg * self._m_threads)
                    if pidx < Int32(896):
                        nw = ld_global_v4_u32(nm_addr + Int64(pidx) * Int64(16))
                        for j in cutlass.range_constexpr(4):
                            norm_w[seg * 4 + j] = nw[j]

            row = Int64(bidx - Int32(self._ab))
            while row < Int64(self._rows):
                p_addr = Int64(pref.toint()) + row * p_s * Int64(2)
                d_addr = self_base + f_off + row * Int64(7168 * 2)
                b_base = Int64(blocks_t.toint()) + row * br_s * Int64(2)
                o_addr = Int64(out.toint()) + row * o_s * Int64(2)
                m_addr = Int64(mix_out.toint()) + row * m_s * Int64(2)

                acc = cute.make_rmem_tensor((self._nelem,), Float32)
                for k in cutlass.range_constexpr(self._nelem):
                    acc[k] = Float32(0.0)

                maximum = Float32(-float("inf"))
                total = Float32(0.0)
                last_scores_t = cute.make_rmem_tensor((self._tile,), Float32)
                last_sd_t = cute.make_rmem_tensor((self._tile,), Float32)
                last_sc_t = cute.make_rmem_tensor((self._tile,), Float32)
                for kk in cutlass.range_constexpr(self._tile):
                    last_scores_t[kk] = Float32(-float("inf"))
                    last_sd_t[kk] = Float32(0.0)
                    last_sc_t[kk] = Float32(0.0)
                num_tiles = (self._sources + self._tile) // self._tile
                last_tile = num_tiles - 1

                if cutlass.const_expr(self._sources > 0):
                    for t in cutlass.range_constexpr(last_tile):
                        t_scores = []
                        for kk in cutlass.range_constexpr(self._tile):
                            src_id = t * self._tile + kk
                            rb = cute.make_rmem_tensor((self._nelem,), Float32)
                            for k in cutlass.range_constexpr(self._nelem):
                                rb[k] = Float32(0.0)
                            if tidx < Int32(self._m_threads):
                                s_addr = b_base + Int64(src_id) * b_s * Int64(2)
                                for seg in cutlass.range_constexpr(self._segs):
                                    pidx = tidx + Int32(seg * self._m_threads)
                                    if pidx < Int32(896):
                                        bw = ld_global_v4_u32(
                                            s_addr + Int64(pidx) * Int64(16)
                                        )
                                        for j in cutlass.range_constexpr(4):
                                            vl, vh = unpack_bf16x2(bw[j])
                                            rb[seg * 8 + j * 2] = vl
                                            rb[seg * 8 + j * 2 + 1] = vh
                            ss_l = _pair_tree_dot_fma_f32(rb, rb, self._nelem)
                            sd_l = _pair_tree_dot_fma_f32(rb, sw, self._nelem)
                            ss, sd = _triton_bfly_reduce2_warps(
                                ss_l, sd_l, sh_red, tidx, self._warps
                            )
                            sc_v = _triton_rsqrt_7168(ss, eps)
                            t_scores.append(_mul_rn_f32(sd, sc_v))

                        tile_max = _tree_max_f32(t_scores)
                        peak = _max_f32(maximum, tile_max)
                        rescale = _triton_exp_f32(_sub_rn_f32(maximum, peak))
                        exps = [
                            _triton_exp_f32(_sub_rn_f32(sv, peak)) for sv in t_scores
                        ]
                        total = _fma_rn_f32(total, rescale, _even_odd_sum_f32(exps))
                        if tidx < Int32(self._m_threads):
                            for seg in cutlass.range_constexpr(self._segs):
                                pidx = tidx + Int32(seg * self._m_threads)
                                if pidx < Int32(896):
                                    raw_v = [
                                        cute.make_rmem_tensor((8,), Float32)
                                        for _ in range(self._tile)
                                    ]
                                    for kk in cutlass.range_constexpr(self._tile):
                                        src_id = t * self._tile + kk
                                        s_addr = b_base + Int64(src_id) * b_s * Int64(2)
                                        bw = ld_global_v4_u32(
                                            s_addr + Int64(pidx) * Int64(16)
                                        )
                                        for j in cutlass.range_constexpr(4):
                                            vl, vh = unpack_bf16x2(bw[j])
                                            raw_v[kk][j * 2] = vl
                                            raw_v[kk][j * 2 + 1] = vh
                                    for j in cutlass.range_constexpr(8):
                                        p01 = _fma_rn_f32(
                                            exps[0],
                                            raw_v[0][j],
                                            _mul_rn_f32(exps[1], raw_v[1][j]),
                                        )
                                        p23 = _fma_rn_f32(
                                            exps[2],
                                            raw_v[2][j],
                                            _mul_rn_f32(exps[3], raw_v[3][j]),
                                        )
                                        s_tile = _add_rn_f32(p01, p23)
                                        acc[seg * 8 + j] = _fma_rn_f32(
                                            acc[seg * 8 + j], rescale, s_tile
                                        )
                        maximum = peak

                    for kk in cutlass.range_constexpr(self._tile):
                        src_id = last_tile * self._tile + kk
                        if cutlass.const_expr(src_id < self._sources):
                            rb = cute.make_rmem_tensor((self._nelem,), Float32)
                            for k in cutlass.range_constexpr(self._nelem):
                                rb[k] = Float32(0.0)
                            if tidx < Int32(self._m_threads):
                                s_addr = b_base + Int64(src_id) * b_s * Int64(2)
                                for seg in cutlass.range_constexpr(self._segs):
                                    pidx = tidx + Int32(seg * self._m_threads)
                                    if pidx < Int32(896):
                                        bw = ld_global_v4_u32(
                                            s_addr + Int64(pidx) * Int64(16)
                                        )
                                        for j in cutlass.range_constexpr(4):
                                            vl, vh = unpack_bf16x2(bw[j])
                                            rb[seg * 8 + j * 2] = vl
                                            rb[seg * 8 + j * 2 + 1] = vh
                            ss_l = _pair_tree_dot_fma_f32(rb, rb, self._nelem)
                            sd_l = _pair_tree_dot_fma_f32(rb, sw, self._nelem)
                            ss, sd = _triton_bfly_reduce2_warps(
                                ss_l, sd_l, sh_red, tidx, self._warps
                            )
                            sc_v = _triton_rsqrt_7168(ss, eps)
                            last_scores_t[kk] = _mul_rn_f32(sd, sc_v)
                            last_sd_t[kk] = sd
                            last_sc_t[kk] = sc_v

                pref_w = cute.make_rmem_tensor((self._nwords,), Uint32)
                for k in cutlass.range_constexpr(self._nwords):
                    pref_w[k] = Uint32(0)
                if cutlass.const_expr(self._mode == 1):
                    if tidx < Int32(self._m_threads):
                        for seg in cutlass.range_constexpr(self._segs):
                            pidx = tidx + Int32(seg * self._m_threads)
                            if pidx < Int32(896):
                                pw = ld_global_v4_u32(p_addr + Int64(pidx) * Int64(16))
                                for j in cutlass.range_constexpr(4):
                                    pref_w[seg * 4 + j] = pw[j]

                # ---- ZERO-BARRIER LAMPORT CONSUME OF AR RESULT FROM final_off ----
                cur_f = cute.make_rmem_tensor((self._nelem,), Float32)
                for k in cutlass.range_constexpr(self._nelem):
                    cur_f[k] = Float32(0.0)
                if tidx < Int32(self._m_threads):
                    for seg in cutlass.range_constexpr(self._segs):
                        pidx = tidx + Int32(seg * self._m_threads)
                        if pidx < Int32(896):
                            dw = _wait_v4_nonzero_and_zero(
                                d_addr + Int64(pidx) * Int64(16)
                            )
                            if cutlass.const_expr(self._mode == 2):
                                pk = dw
                            else:
                                pk = []
                                for j in cutlass.range_constexpr(4):
                                    pl, ph = unpack_bf16x2(pref_w[seg * 4 + j])
                                    dl, dh = unpack_bf16x2(dw[j])
                                    pk.append(
                                        pack_f32x2_to_bf16x2(
                                            _add_rn_f32(pl, dl), _add_rn_f32(ph, dh)
                                        )
                                    )
                            st_global_v4_u32(
                                p_addr + Int64(pidx) * Int64(16),
                                pk[0],
                                pk[1],
                                pk[2],
                                pk[3],
                            )
                            if cutlass.const_expr(self._write >= 0):
                                st_global_v4_u32(
                                    b_base
                                    + Int64(self._write) * b_s * Int64(2)
                                    + Int64(pidx) * Int64(16),
                                    pk[0],
                                    pk[1],
                                    pk[2],
                                    pk[3],
                                )
                            for j in cutlass.range_constexpr(4):
                                ul, uh = unpack_bf16x2(pk[j])
                                cur_f[seg * 8 + j * 2] = ul
                                cur_f[seg * 8 + j * 2 + 1] = uh

                mixed = cute.make_rmem_tensor((self._nelem,), Float32)
                for k in cutlass.range_constexpr(self._nelem):
                    mixed[k] = Float32(0.0)

                if cutlass.const_expr(self._sources == 0):
                    for k in cutlass.range_constexpr(self._nelem):
                        mixed[k] = cur_f[k]
                    if cutlass.const_expr(self._aux):
                        if tidx < Int32(self._m_threads):
                            for seg in cutlass.range_constexpr(self._segs):
                                pidx = tidx + Int32(seg * self._m_threads)
                                if pidx < Int32(896):
                                    pk = []
                                    for j in cutlass.range_constexpr(4):
                                        pk.append(
                                            pack_f32x2_to_bf16x2(
                                                mixed[seg * 8 + j * 2],
                                                mixed[seg * 8 + j * 2 + 1],
                                            )
                                        )
                                    st_global_v4_u32(
                                        m_addr + Int64(pidx) * Int64(16),
                                        pk[0],
                                        pk[1],
                                        pk[2],
                                        pk[3],
                                    )
                else:
                    ss_c_l = _pair_tree_dot_fma_f32(cur_f, cur_f, self._nelem)
                    sd_c_l = _pair_tree_dot_fma_f32(cur_f, sw, self._nelem)
                    ss_c, sd_c = _triton_bfly_reduce2_warps(
                        ss_c_l, sd_c_l, sh_red, tidx, self._warps
                    )
                    sc_c = _triton_rsqrt_7168(ss_c, eps)
                    cur_slot = self._sources - last_tile * self._tile
                    last_scores_t[cur_slot] = _mul_rn_f32(sd_c, sc_c)
                    last_sd_t[cur_slot] = sd_c
                    last_sc_t[cur_slot] = sc_c

                    last_scores_list = [last_scores_t[kk] for kk in range(self._tile)]
                    tile_max = _tree_max_f32(last_scores_list)
                    peak = _max_f32(maximum, tile_max)
                    rescale = _triton_exp_f32(_sub_rn_f32(maximum, peak))
                    neg_peak = _neg_f32(peak)
                    valid_in_last = self._sources + 1 - last_tile * self._tile
                    use_fma_score = (self._tile == 2) or (valid_in_last < 4)
                    exps = []
                    for kk in cutlass.range_constexpr(self._tile):
                        src_id = last_tile * self._tile + kk
                        if cutlass.const_expr(src_id > self._sources):
                            exps.append(
                                _triton_exp_f32(
                                    _sub_rn_f32(Float32(-float("inf")), peak)
                                )
                            )
                        elif cutlass.const_expr(use_fma_score):
                            exps.append(
                                _triton_exp_f32(
                                    _fma_rn_f32(last_sd_t[kk], last_sc_t[kk], neg_peak)
                                )
                            )
                        else:
                            exps.append(
                                _triton_exp_f32(_sub_rn_f32(last_scores_t[kk], peak))
                            )
                    total = _fma_rn_f32(total, rescale, _even_odd_sum_f32(exps))

                    if tidx < Int32(self._m_threads):
                        for seg in cutlass.range_constexpr(self._segs):
                            pidx = tidx + Int32(seg * self._m_threads)
                            if pidx < Int32(896):
                                raw_v = [
                                    cute.make_rmem_tensor((8,), Float32)
                                    for _ in range(self._tile)
                                ]
                                for kk in cutlass.range_constexpr(self._tile):
                                    src_id = last_tile * self._tile + kk
                                    if cutlass.const_expr(src_id > self._sources):
                                        for j in cutlass.range_constexpr(8):
                                            raw_v[kk][j] = Float32(0.0)
                                    elif cutlass.const_expr(src_id == self._sources):
                                        for j in cutlass.range_constexpr(8):
                                            raw_v[kk][j] = cur_f[seg * 8 + j]
                                    else:
                                        s_addr = b_base + Int64(src_id) * b_s * Int64(2)
                                        bw = ld_global_v4_u32(
                                            s_addr + Int64(pidx) * Int64(16)
                                        )
                                        for j in cutlass.range_constexpr(4):
                                            vl, vh = unpack_bf16x2(bw[j])
                                            raw_v[kk][j * 2] = vl
                                            raw_v[kk][j * 2 + 1] = vh
                                pk = []
                                for j in cutlass.range_constexpr(4):
                                    s_pair = []
                                    for sub in cutlass.range_constexpr(2):
                                        jj = j * 2 + sub
                                        if cutlass.const_expr(self._tile == 2):
                                            s_tile = _fma_rn_f32(
                                                exps[0],
                                                raw_v[0][jj],
                                                _mul_rn_f32(exps[1], raw_v[1][jj]),
                                            )
                                        else:
                                            p01 = _fma_rn_f32(
                                                exps[0],
                                                raw_v[0][jj],
                                                _mul_rn_f32(exps[1], raw_v[1][jj]),
                                            )
                                            p23 = _fma_rn_f32(
                                                exps[2],
                                                raw_v[2][jj],
                                                _mul_rn_f32(exps[3], raw_v[3][jj]),
                                            )
                                            s_tile = _add_rn_f32(p01, p23)
                                        a_v = _fma_rn_f32(
                                            acc[seg * 8 + jj], rescale, s_tile
                                        )
                                        s_pair.append(_div_full_f32(a_v, total))
                                    p = pack_f32x2_to_bf16x2(s_pair[0], s_pair[1])
                                    pk.append(p)
                                    ml, mh = unpack_bf16x2(p)
                                    mixed[seg * 8 + j * 2] = ml
                                    mixed[seg * 8 + j * 2 + 1] = mh
                                if cutlass.const_expr(self._aux):
                                    st_global_v4_u32(
                                        m_addr + Int64(pidx) * Int64(16),
                                        pk[0],
                                        pk[1],
                                        pk[2],
                                        pk[3],
                                    )

                tot_m = _triton_bfly_reduce1_warps(
                    _pair_tree_dot_fma_f32(mixed, mixed, self._nelem),
                    sh_red,
                    tidx,
                    self._warps,
                )
                rstd = _triton_rsqrt_7168(tot_m, oeps)
                if tidx < Int32(self._m_threads):
                    for seg in cutlass.range_constexpr(self._segs):
                        pidx = tidx + Int32(seg * self._m_threads)
                        if pidx < Int32(896):
                            ow = []
                            for j in cutlass.range_constexpr(4):
                                wl, wh = unpack_bf16x2(norm_w[seg * 4 + j])
                                np_v = pack_f32x2_to_bf16x2(
                                    _mul_rn_f32(mixed[seg * 8 + j * 2], rstd),
                                    _mul_rn_f32(mixed[seg * 8 + j * 2 + 1], rstd),
                                )
                                nl, nh = unpack_bf16x2(np_v)
                                ow.append(
                                    pack_f32x2_to_bf16x2(
                                        _mul_rn_f32(wl, nl), _mul_rn_f32(wh, nh)
                                    )
                                )
                            st_global_v4_u32(
                                o_addr + Int64(pidx) * Int64(16),
                                ow[0],
                                ow[1],
                                ow[2],
                                ow[3],
                            )
                if cutlass.const_expr(self._rows > self._epi_ctas):
                    cute.arch.barrier()
                row += Int64(self._epi_ctas)

        _ro_exit_slot(self_base, ro_off, gen, tidx)


# =====================================================================
# Compiled program_cache launchers
# =====================================================================
def _slab_ptrs_arg(slab_addresses):
    return tuple(
        make_ptr(cutlass.Uint8, int(a), cute.AddressSpace.gmem, assumed_align=256)
        for a in slab_addresses
    )


def _resolve_island_ro_grid(
    rows: int,
    default_ab: int,
    *,
    active_blocks: int | None,
    sm_budget: int | None,
) -> tuple[int, int]:
    """Choose persistent (ab, epi_ctas) fitting within ``sm_budget`` visible SMs."""
    rows_i = int(rows)
    ab = int(default_ab) if active_blocks is None else int(active_blocks)
    epi_ctas = min(rows_i, 32)
    if sm_budget is not None:
        budget = int(sm_budget)
        if budget < 2:
            raise ValueError(
                f"IslandRO fused kernel requires sm_budget >= 2, got {budget}"
            )
        if ab + epi_ctas > budget:
            if active_blocks is None:
                ab = min(ab, max(1, min(16, budget // 2)))
            if ab >= budget:
                ab = max(1, budget - 1)
            epi_ctas = min(rows_i, 32, max(1, budget - ab))
    return ab, epi_ctas


@program_cache(context_key=_device_index_context_key(2))
def get_island_ro_allreduce_launcher(
    rank: int, active_blocks: int, device_index: int, *, threads: int = 256
) -> Callable[..., None]:
    target_device = _validate_device_index(device_index)
    default_ab = int(active_blocks)
    launch = _IslandROAllReduceLaunch(rank, threads=threads)
    slab_ph = make_ptr(cutlass.Uint8, 256, cute.AddressSpace.gmem, assumed_align=256)
    bf_ph = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    with cuda_device_context(target_device):
        raw = b12x_compile(
            launch,
            *(slab_ph for _ in range(_MAX_WORLD_SIZE)),
            bf_ph,
            bf_ph,
            1,
            1,
            1,
            1,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.island_ro_allreduce.bf16",
                2,
                (int(rank), int(threads)),
                labels=("rank", "threads"),
            ),
        )

    def run(
        slab_addresses,
        inp_addr,
        out_addr,
        ro_off,
        ro_slot_bytes,
        num_elems,
        stream=None,
        *,
        active_blocks: int | None = None,
    ):
        elems_i = int(num_elems)
        if elems_i <= 0 or elems_i % 32 != 0:
            raise ValueError(
                f"PCIe island_ro_allreduce requires num_elems % 32 == 0, got {elems_i}"
            )
        if (int(inp_addr) | int(out_addr)) % 16 != 0:
            raise ValueError(
                "PCIe island_ro_allreduce requires 16-byte aligned input and output pointers"
            )
        qbytes = (elems_i * 2) // 4
        if 12 * qbytes > int(ro_slot_bytes):
            raise ValueError(
                f"PCIe island_ro_allreduce payload ({12 * qbytes} B) exceeds ro_slot_bytes ({ro_slot_bytes} B)"
            )
        ab_i = default_ab if active_blocks is None else int(active_blocks)
        if ab_i <= 0:
            raise ValueError(
                f"PCIe island_ro_allreduce requires active_blocks > 0, got {ab_i}"
            )
        q_v4 = qbytes // 16
        with cuda_device_context(target_device):
            launch_stream = cuda_stream_from_int_or_current(
                cuda_stream_to_int(stream), device=target_device
            )
            require_min_compute_sms(
                ab_i,
                device=target_device,
                stream=launch_stream,
                owner="PCIe island_ro_allreduce",
            )
            raw(
                *_slab_ptrs_arg(slab_addresses),
                make_ptr(
                    cutlass.BFloat16,
                    int(inp_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(out_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                int(ro_off),
                int(ro_slot_bytes),
                int(q_v4),
                int(qbytes),
                ab_i,
                launch_stream,
            )

    return attach_programs(run, raw)


@program_cache(context_key=_device_index_context_key(2))
def get_island_ro_norm3584_launcher(
    rank: int,
    rows: int,
    device_index: int,
    *,
    active_blocks: int | None = None,
    sm_budget: int | None = None,
) -> Callable[..., None]:
    target_device = _validate_device_index(device_index)
    default_ab = 8 if int(rows) <= 8 else (16 if int(rows) <= 32 else 24)
    ab, epi_ctas = _resolve_island_ro_grid(
        rows, default_ab, active_blocks=active_blocks, sm_budget=sm_budget
    )
    launch = _IslandRONorm3584Launch(rank, rows, ab, epi_ctas=epi_ctas)
    slab_ph = make_ptr(cutlass.Uint8, 256, cute.AddressSpace.gmem, assumed_align=256)
    bf_ph = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    i32_ph = make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4)
    with cuda_device_context(target_device):
        raw = b12x_compile(
            launch,
            *(slab_ph for _ in range(_MAX_WORLD_SIZE)),
            bf_ph,
            bf_ph,
            bf_ph,
            i32_ph,
            1,
            1,
            Float32(1e-6),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.island_ro_norm3584.bf16",
                3,
                (int(rank), int(rows), int(ab), int(epi_ctas)),
                labels=("rank", "rows", "active_blocks", "epi_ctas"),
            ),
        )

    def run(
        slab_addresses,
        inp_addr,
        weight_addr,
        out_addr,
        begin_addr,
        ro_off,
        ro_slot_bytes,
        eps,
        stream=None,
    ):
        with cuda_device_context(target_device):
            launch_stream = cuda_stream_from_int_or_current(
                cuda_stream_to_int(stream), device=target_device
            )
            require_min_compute_sms(
                int(ab + epi_ctas),
                device=target_device,
                stream=launch_stream,
                owner="PCIe island_ro_norm3584",
            )
            raw(
                *_slab_ptrs_arg(slab_addresses),
                make_ptr(
                    cutlass.BFloat16,
                    int(inp_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(weight_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(out_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.Int32,
                    int(begin_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                int(ro_off),
                int(ro_slot_bytes),
                Float32(float(eps)),
                launch_stream,
            )

    return attach_programs(run, raw)


@program_cache(context_key=_device_index_context_key(2))
def get_island_ro_resnorm7168_launcher(
    rank: int,
    rows: int,
    device_index: int,
    *,
    active_blocks: int | None = None,
    sm_budget: int | None = None,
) -> Callable[..., None]:
    target_device = _validate_device_index(device_index)
    default_ab = 8 if int(rows) <= 4 else (16 if int(rows) <= 16 else 24)
    ab, epi_ctas = _resolve_island_ro_grid(
        rows, default_ab, active_blocks=active_blocks, sm_budget=sm_budget
    )
    launch = _IslandROResNorm7168Launch(rank, rows, ab, epi_ctas=epi_ctas)
    slab_ph = make_ptr(cutlass.Uint8, 256, cute.AddressSpace.gmem, assumed_align=256)
    bf_ph = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    with cuda_device_context(target_device):
        raw = b12x_compile(
            launch,
            *(slab_ph for _ in range(_MAX_WORLD_SIZE)),
            bf_ph,
            bf_ph,
            bf_ph,
            bf_ph,
            bf_ph,
            1,
            1,
            1,
            1,
            1,
            Float32(1e-6),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.island_ro_resnorm7168.bf16",
                3,
                (int(rank), int(rows), int(ab), int(epi_ctas)),
                labels=("rank", "rows", "active_blocks", "epi_ctas"),
            ),
        )

    def run(
        slab_addresses,
        inp_addr,
        res_addr,
        weight_addr,
        rout_addr,
        nout_addr,
        ro_off,
        ro_slot_bytes,
        res_stride,
        res_out_stride,
        norm_out_stride,
        eps,
        stream=None,
    ):
        with cuda_device_context(target_device):
            launch_stream = cuda_stream_from_int_or_current(
                cuda_stream_to_int(stream), device=target_device
            )
            require_min_compute_sms(
                int(ab + epi_ctas),
                device=target_device,
                stream=launch_stream,
                owner="PCIe island_ro_resnorm7168",
            )
            raw(
                *_slab_ptrs_arg(slab_addresses),
                make_ptr(
                    cutlass.BFloat16,
                    int(inp_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(res_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(weight_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(rout_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(nout_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                int(ro_off),
                int(ro_slot_bytes),
                int(res_stride),
                int(res_out_stride),
                int(norm_out_stride),
                Float32(float(eps)),
                launch_stream,
            )

    return attach_programs(run, raw)


@program_cache(context_key=_device_index_context_key(7))
def get_island_ro_mix7168_launcher(
    rank: int,
    rows: int,
    sources: int,
    write: int,
    mode: int,
    aux: bool,
    has_addend: bool,
    device_index: int,
    *,
    active_blocks: int | None = None,
    sm_budget: int | None = None,
) -> Callable[..., None]:
    target_device = _validate_device_index(device_index)
    default_ab = 8 if int(rows) <= 4 else (16 if int(rows) <= 16 else 24)
    ab, epi_ctas = _resolve_island_ro_grid(
        rows, default_ab, active_blocks=active_blocks, sm_budget=sm_budget
    )
    launch = _IslandROMix7168Launch(
        rank, rows, ab, sources, write, mode, aux, has_addend, epi_ctas=epi_ctas
    )
    slab_ph = make_ptr(cutlass.Uint8, 256, cute.AddressSpace.gmem, assumed_align=256)
    bf_ph = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    f32_ph = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    with cuda_device_context(target_device):
        raw = b12x_compile(
            launch,
            *(slab_ph for _ in range(_MAX_WORLD_SIZE)),
            bf_ph,
            bf_ph,
            bf_ph,
            bf_ph,
            f32_ph,
            bf_ph,
            bf_ph,
            bf_ph,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            Float32(1e-6),
            Float32(1e-6),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.island_ro_mix7168.bf16",
                3,
                (
                    int(rank),
                    int(rows),
                    int(ab),
                    int(epi_ctas),
                    int(sources),
                    int(write),
                    int(mode),
                    bool(aux),
                    bool(has_addend),
                ),
                labels=(
                    "rank",
                    "rows",
                    "active_blocks",
                    "epi_ctas",
                    "sources",
                    "write",
                    "mode",
                    "aux",
                    "has_addend",
                ),
            ),
        )

    def run(
        slab_addresses,
        inp_addr,
        add_addr,
        pref_addr,
        blocks_addr,
        score_addr,
        norm_addr,
        out_addr,
        mix_addr,
        ro_off,
        ro_slot_bytes,
        p_s,
        br_s,
        b_s,
        o_s,
        m_s,
        eps,
        output_eps,
        stream=None,
    ):
        with cuda_device_context(target_device):
            launch_stream = cuda_stream_from_int_or_current(
                cuda_stream_to_int(stream), device=target_device
            )
            require_min_compute_sms(
                int(ab + epi_ctas),
                device=target_device,
                stream=launch_stream,
                owner="PCIe island_ro_mix7168",
            )
            raw(
                *_slab_ptrs_arg(slab_addresses),
                make_ptr(
                    cutlass.BFloat16,
                    int(inp_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(add_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(pref_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(blocks_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    int(score_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(norm_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(out_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.BFloat16,
                    int(mix_addr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                int(ro_off),
                int(ro_slot_bytes),
                int(p_s),
                int(br_s),
                int(b_s),
                int(o_s),
                int(m_s),
                Float32(float(eps)),
                Float32(float(output_eps)),
                launch_stream,
            )

    return attach_programs(run, raw)


__all__ = [
    "RO_HEADER_BYTES",
    "ro_slot_bytes_for_capacity",
    "ro_region_bytes",
    "get_island_ro_allreduce_launcher",
    "get_island_ro_norm3584_launcher",
    "get_island_ro_resnorm7168_launcher",
    "get_island_ro_mix7168_launcher",
]
