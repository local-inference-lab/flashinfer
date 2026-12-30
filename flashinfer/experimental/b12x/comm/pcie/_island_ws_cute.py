# SPDX-License-Identifier: Apache-2.0
"""Single-kernel Warp-Specialized PCIe Gen5 RO=1 ReduceScatter & AllGather (TP16).

Eliminates multi-kernel launch serialization and Rendezvous stalls when collectives
overlap with GEMMs or attention on SM120 PCIe Gen5 (Relaxed Ordering enabled):
  - Contiguous per-CTA [cta_lo, cta_hi) partitioning gives 100% race-free per-CTA
    signaling and contiguous BAR1 write-combining bursts.
  - Dedicated warp groups per PCIe peer (3 intra-switch Sw4 + 3 cross-root Cross3)
    run simultaneously over all 6 PCIe links in a single kernel launch.
  - Uses an isolated 2-slot region (`ws_offset`, disjoint from IslandRO Lamport
    all-reduce slots) with zero trailing peer barrier.
  - Bit-exact (`torch.equal`, including `-0.0` in AG and exact `(0,1,2,3)` FP32
    tree reduction in RS) with `_island_copy.py`.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import (
    ld_global_v4_u32,
    st_global_v4_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr

from ._cute_intrinsics import (
    flush_and_store_release_sys_u32 as _flush_and_store_release_sys_u32,
    ld_relaxed_sys_global_v4_u32,
    st_relaxed_sys_global_v4_u32,
)
from ._dcp_cute_common import _fence_acq_rel_sys, _fence_acquire_sys
from ._island_ro_cute import (
    _ro_enter_slot,
    _ro_exit_slot,
    _sum4_bf16_v4_exact,
)
from ._island_rs_cute import (
    _ISLAND_SIZE,
    _load_acquire_sys_u32,
    _store_release_sys_u32,
)
from ._island_slab_layout import (
    RO_HEADER_BYTES,
    WS_FLAG_RESERVE_BYTES,
    ws_region_bytes,
    ws_slot_bytes_for_capacity,
)

WS_MAX_BLOCKS = 64


def _ptr(ty, addr: int, align: int = 16):
    return make_ptr(ty, int(addr), cute.AddressSpace.gmem, assumed_align=align)


class _IslandWarpSpecRS:
    """Asymmetric 2:1 Sw4:Cross3 warp-specialized 16-chunk pipelined ReduceScatter."""

    def __init__(
        self, rank: int, w_sw: int = 2, w_cross: int = 1, num_chunks: int = 16
    ) -> None:
        self._rank = int(rank)
        self._island = self._rank // _ISLAND_SIZE
        self._lane = self._rank % _ISLAND_SIZE
        self._w_sw = int(w_sw)
        self._w_cross = int(w_cross)
        self._t_sw = self._w_sw * 32
        self._t_cross = self._w_cross * 32
        self._sw_total = 3 * self._t_sw
        self._cross_total = 3 * self._t_cross
        self._threads = self._sw_total + self._cross_total
        self._num_chunks = int(num_chunks)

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
        ws_off: Int64,
        ws_slot_bytes: Int64,
        s_v4: Int64,
        sbytes: Int64,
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
            ws_off,
            ws_slot_bytes,
            s_v4,
            sbytes,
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
        ws_off: Int64,
        ws_slot_bytes: Int64,
        s_v4: Int64,
        sbytes: Int64,
    ) -> None:
        slabs = (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
        tidx = Int32(cute.arch.thread_idx()[0])
        bidx = Int32(cute.arch.block_idx()[0])
        ab = Int32(cute.arch.grid_dim()[0])
        self_base = Int64(slabs[self._rank].toint())
        alloc = cutlass.utils.SmemAllocator()
        sh_gen = alloc.allocate_tensor(Uint32, cute.make_layout((1,)), byte_alignment=4)
        gen, slot_base = _ro_enter_slot(self_base, ws_off, ws_slot_bytes, sh_gen, tidx)

        tag = gen + Uint32(1)
        s_off = slot_base
        p_off = slot_base + Int64(16) * sbytes
        flag_base = slot_base + ws_slot_bytes - Int64(WS_FLAG_RESERVE_BYTES)
        in_addr = Int64(inp.toint())
        out_addr = Int64(out.toint())

        lpeers = tuple(self._island * 4 + (self._lane ^ d) for d in (1, 2, 3))
        xpeers = tuple((self._island ^ d) * 4 + self._lane for d in (1, 2, 3))

        is_sw = tidx < Int32(self._sw_total)
        sw_role = tidx // Int32(self._t_sw)
        sw_tid = tidx - sw_role * Int32(self._t_sw)
        cr_local = tidx - Int32(self._sw_total)
        cr_role = cr_local // Int32(self._t_cross)
        cr_tid = cr_local - cr_role * Int32(self._t_cross)

        ts64 = Int64(self._t_sw)
        tc64 = Int64(self._t_cross)
        crtot64 = Int64(self._cross_total)

        cta_v4 = (s_v4 + Int64(ab) - Int64(1)) // Int64(ab)
        cta_lo = Int64(bidx) * cta_v4
        cta_hi = cta_lo + cta_v4
        if cta_hi > s_v4:
            cta_hi = s_v4
        cta_len = cta_hi - cta_lo
        if cta_len < Int64(0):
            cta_len = Int64(0)
        chunk_v4 = (cta_len + Int64(self._num_chunks) - Int64(1)) // Int64(
            self._num_chunks
        )
        mine_own = in_addr + Int64(self._island * 4 + self._lane) * sbytes

        for c in cutlass.range_constexpr(self._num_chunks + 2):
            c_lo = cta_lo + Int64(c) * chunk_v4
            c_hi = c_lo + chunk_v4
            if c_hi > cta_hi:
                c_hi = cta_hi
            pc = c - 1
            p_lo = cta_lo + Int64(pc) * chunk_v4
            p_hi = p_lo + chunk_v4
            if p_hi > cta_hi:
                p_hi = cta_hi
            uc = c - 2
            u_lo = cta_lo + Int64(uc) * chunk_v4
            u_hi = u_lo + chunk_v4
            if u_hi > cta_hi:
                u_hi = cta_hi

            if is_sw:
                if cutlass.const_expr(c < self._num_chunks):
                    for li in cutlass.range_constexpr(3):
                        if sw_role == Int32(li):
                            dl = self._lane ^ (li + 1)
                            lp_base = Int64(slabs[lpeers[li]].toint()) + s_off
                            for ti in cutlass.range_constexpr(4):
                                src_s = in_addr + Int64(ti * 4 + dl) * sbytes
                                dst_s = lp_base + Int64(ti * 4 + self._lane) * sbytes
                                idx = c_lo + Int64(sw_tid)
                                while idx < c_hi:
                                    off = idx * Int64(16)
                                    st_relaxed_sys_global_v4_u32(
                                        dst_s + off, *ld_global_v4_u32(src_s + off)
                                    )
                                    idx += ts64
            else:
                if cutlass.const_expr(1 <= c <= self._num_chunks):
                    for xi in cutlass.range_constexpr(3):
                        if cr_role == Int32(xi):
                            ti = self._island ^ (xi + 1)
                            xpeer = xpeers[xi]
                            mine_in = in_addr + Int64(ti * 4 + self._lane) * sbytes
                            x_dst = (
                                Int64(slabs[xpeer].toint()) + p_off + Int64(xi) * sbytes
                            )
                            idx = p_lo + Int64(cr_tid)
                            while idx < p_hi:
                                off = idx * Int64(16)
                                ws = []
                                for p in cutlass.range_constexpr(4):
                                    if cutlass.const_expr(p == self._lane):
                                        ws.append(ld_global_v4_u32(mine_in + off))
                                    else:
                                        ws.append(
                                            ld_relaxed_sys_global_v4_u32(
                                                self_base
                                                + s_off
                                                + Int64(ti * 4 + p) * sbytes
                                                + off
                                            )
                                        )
                                r0, r1, r2, r3 = _sum4_bf16_v4_exact(
                                    ws[0], ws[1], ws[2], ws[3]
                                )
                                st_relaxed_sys_global_v4_u32(
                                    x_dst + off, r0, r1, r2, r3
                                )
                                idx += tc64
                if cutlass.const_expr(c >= 2):
                    idx = u_lo + Int64(cr_local)
                    while idx < u_hi:
                        off = idx * Int64(16)
                        lws = []
                        for p in cutlass.range_constexpr(4):
                            if cutlass.const_expr(p == self._lane):
                                lws.append(ld_global_v4_u32(mine_own + off))
                            else:
                                lws.append(
                                    ld_relaxed_sys_global_v4_u32(
                                        self_base
                                        + s_off
                                        + Int64(self._island * 4 + p) * sbytes
                                        + off
                                    )
                                )
                        loc_r = _sum4_bf16_v4_exact(lws[0], lws[1], lws[2], lws[3])
                        cws = []
                        for j in cutlass.range_constexpr(4):
                            if cutlass.const_expr(j == self._island):
                                cws.append(loc_r)
                            else:
                                d_j = self._island ^ j
                                cws.append(
                                    ld_relaxed_sys_global_v4_u32(
                                        self_base
                                        + p_off
                                        + Int64(d_j - 1) * sbytes
                                        + off
                                    )
                                )
                        f0, f1, f2, f3 = _sum4_bf16_v4_exact(
                            cws[0], cws[1], cws[2], cws[3]
                        )
                        st_global_v4_u32(out_addr + off, f0, f1, f2, f3)
                        idx += crtot64

            if cutlass.const_expr(c <= self._num_chunks):
                _fence_acq_rel_sys()
                cute.arch.barrier()
                # All active peer lanes (0..2 = lpeers, 3..5 = xpeers) issue their
                # non-posted BAR1 flush, flag publish, and flag poll in lockstep.
                if tidx < Int32(6):
                    need_l = cutlass.const_expr(c < self._num_chunks)
                    need_x = cutlass.const_expr(1 <= c <= self._num_chunks)
                    active = (need_l and tidx < Int32(3)) or (
                        need_x and tidx >= Int32(3)
                    )
                    if active:
                        peer_base = Int64(0)
                        off_f = Int64(0)
                        for li in cutlass.range_constexpr(3):
                            if tidx == Int32(li):
                                peer_base = Int64(slabs[lpeers[li]].toint())
                                off_f = (
                                    (Int64(c) * Int64(WS_MAX_BLOCKS) + Int64(bidx))
                                    * Int64(8)
                                    + Int64(li)
                                ) * Int64(4)
                        for xi in cutlass.range_constexpr(3):
                            if tidx == Int32(3 + xi):
                                peer_base = Int64(slabs[xpeers[xi]].toint())
                                off_f = (
                                    (Int64(pc) * Int64(WS_MAX_BLOCKS) + Int64(bidx))
                                    * Int64(8)
                                    + Int64(4 + xi)
                                ) * Int64(4)
                        flush_off = Int64(65536) + (
                            Int64(bidx) * Int64(6) + Int64(tidx)
                        ) * Int64(128)
                        _flush_and_store_release_sys_u32(
                            peer_base + flag_base + flush_off,
                            peer_base + flag_base + off_f,
                            tag,
                        )
                        f = self_base + flag_base + off_f
                        obs = _load_acquire_sys_u32(f)
                        while Int32(obs - tag) < Int32(0):
                            obs = _load_acquire_sys_u32(f)
                cute.arch.barrier()
                _fence_acquire_sys()

        _ro_exit_slot(self_base, ws_off, gen, tidx)


class _IslandWarpSpecAG:
    """Symmetric 2:2 Cross3:Sw4 warp-specialized 8-chunk pipelined AllGather (bit-exact)."""

    def __init__(self, rank: int, warps_per_peer: int = 2, num_chunks: int = 8) -> None:
        self._rank = int(rank)
        self._island = self._rank // _ISLAND_SIZE
        self._lane = self._rank % _ISLAND_SIZE
        self._wpp = int(warps_per_peer)
        self._tpp = self._wpp * 32
        self._threads = 6 * self._tpp
        self._num_chunks = int(num_chunks)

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
        ws_off: Int64,
        ws_slot_bytes: Int64,
        s_v4: Int64,
        sbytes: Int64,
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
            ws_off,
            ws_slot_bytes,
            s_v4,
            sbytes,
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
        ws_off: Int64,
        ws_slot_bytes: Int64,
        s_v4: Int64,
        sbytes: Int64,
    ) -> None:
        slabs = (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
        tidx = Int32(cute.arch.thread_idx()[0])
        bidx = Int32(cute.arch.block_idx()[0])
        ab = Int32(cute.arch.grid_dim()[0])
        self_base = Int64(slabs[self._rank].toint())
        alloc = cutlass.utils.SmemAllocator()
        sh_gen = alloc.allocate_tensor(Uint32, cute.make_layout((1,)), byte_alignment=4)
        gen, slot_base = _ro_enter_slot(self_base, ws_off, ws_slot_bytes, sh_gen, tidx)

        tag = gen + Uint32(1)
        data_off = slot_base
        flag_base = slot_base + ws_slot_bytes - Int64(WS_FLAG_RESERVE_BYTES)
        in_addr = Int64(inp.toint())
        out_addr = Int64(out.toint())

        xpeers = tuple((self._island ^ d) * 4 + self._lane for d in (1, 2, 3))
        lpeers = tuple(self._island * 4 + (self._lane ^ d) for d in (1, 2, 3))

        role = tidx // Int32(self._tpp)
        rtid = tidx - role * Int32(self._tpp)
        tpp64 = Int64(self._tpp)
        thr64 = Int64(self._threads)

        cta_v4 = (s_v4 + Int64(ab) - Int64(1)) // Int64(ab)
        cta_lo = Int64(bidx) * cta_v4
        cta_hi = cta_lo + cta_v4
        if cta_hi > s_v4:
            cta_hi = s_v4
        cta_len = cta_hi - cta_lo
        if cta_len < Int64(0):
            cta_len = Int64(0)
        chunk_v4 = (cta_len + Int64(self._num_chunks) - Int64(1)) // Int64(
            self._num_chunks
        )

        idx0 = cta_lo + Int64(tidx)
        own_out = out_addr + Int64(self._rank) * sbytes
        while idx0 < cta_hi:
            off = idx0 * Int64(16)
            st_global_v4_u32(own_out + off, *ld_global_v4_u32(in_addr + off))
            idx0 += thr64

        c = Int32(0)
        while c <= Int32(self._num_chunks):
            c_lo = cta_lo + Int64(c) * chunk_v4
            c_hi = c_lo + chunk_v4
            if c_hi > cta_hi:
                c_hi = cta_hi
            pc = c - Int32(1)
            p_lo = cta_lo + Int64(pc) * chunk_v4
            p_hi = p_lo + chunk_v4
            if p_hi > cta_hi:
                p_hi = cta_hi
            has_c = c < Int32(self._num_chunks)
            has_pc = c > Int32(0)

            if role < Int32(3):
                if has_c:
                    for xi in cutlass.range_constexpr(3):
                        if role == Int32(xi):
                            dst_x = (
                                Int64(slabs[xpeers[xi]].toint())
                                + data_off
                                + Int64(self._rank) * sbytes
                            )
                            idx = c_lo + Int64(rtid)
                            while idx < c_hi:
                                off = idx * Int64(16)
                                st_relaxed_sys_global_v4_u32(
                                    dst_x + off, *ld_global_v4_u32(in_addr + off)
                                )
                                idx += tpp64
                if has_pc:
                    for xi in cutlass.range_constexpr(3):
                        if role == Int32(xi):
                            xr = xpeers[xi]
                            src_x = self_base + data_off + Int64(xr) * sbytes
                            dst_o = out_addr + Int64(xr) * sbytes
                            idx = p_lo + Int64(rtid)
                            while idx < p_hi:
                                off = idx * Int64(16)
                                st_global_v4_u32(
                                    dst_o + off,
                                    *ld_relaxed_sys_global_v4_u32(src_x + off),
                                )
                                idx += tpp64
            else:
                for li in cutlass.range_constexpr(3):
                    if role == Int32(3 + li):
                        lp_base = Int64(slabs[lpeers[li]].toint()) + data_off
                        if has_c:
                            dst_own = lp_base + Int64(self._rank) * sbytes
                            idx = c_lo + Int64(rtid)
                            while idx < c_hi:
                                off = idx * Int64(16)
                                st_relaxed_sys_global_v4_u32(
                                    dst_own + off, *ld_global_v4_u32(in_addr + off)
                                )
                                idx += tpp64
                        if has_pc:
                            for xi in cutlass.range_constexpr(3):
                                xr = xpeers[xi]
                                src_x = self_base + data_off + Int64(xr) * sbytes
                                dst_f = lp_base + Int64(xr) * sbytes
                                idx = p_lo + Int64(rtid)
                                while idx < p_hi:
                                    off = idx * Int64(16)
                                    st_relaxed_sys_global_v4_u32(
                                        dst_f + off,
                                        *ld_relaxed_sys_global_v4_u32(src_x + off),
                                    )
                                    idx += tpp64

            _fence_acq_rel_sys()
            cute.arch.barrier()
            # All 6 peer lanes (0..2 = xpeers, 3..5 = lpeers) flush BAR1, publish,
            # and poll in lockstep without per-peer control-flow duplication.
            if tidx < Int32(6):
                active = (has_c and tidx < Int32(3)) or (
                    (has_c or has_pc) and tidx >= Int32(3)
                )
                if active:
                    peer_base = Int64(0)
                    for xi in cutlass.range_constexpr(3):
                        if tidx == Int32(xi):
                            peer_base = Int64(slabs[xpeers[xi]].toint())
                    for li in cutlass.range_constexpr(3):
                        if tidx == Int32(3 + li):
                            peer_base = Int64(slabs[lpeers[li]].toint())
                    is_x = tidx < Int32(3)
                    p_idx = Int64(tidx) if is_x else Int64(tidx - Int32(3))
                    flush_off = Int64(65536) + (
                        Int64(bidx) * Int64(6) + Int64(tidx)
                    ) * Int64(128)
                    if has_c:
                        send_off = (
                            (Int64(c) * Int64(WS_MAX_BLOCKS) + Int64(bidx)) * Int64(12)
                            + (p_idx if is_x else Int64(3) + p_idx)
                        ) * Int64(4)
                        _flush_and_store_release_sys_u32(
                            peer_base + flag_base + flush_off,
                            peer_base + flag_base + send_off,
                            tag,
                        )
                        if has_pc and (not is_x):
                            send_off2 = (
                                (Int64(pc) * Int64(WS_MAX_BLOCKS) + Int64(bidx))
                                * Int64(12)
                                + Int64(6)
                                + p_idx
                            ) * Int64(4)
                            _store_release_sys_u32(
                                peer_base + flag_base + send_off2, tag
                            )
                    else:
                        send_off2 = (
                            (Int64(pc) * Int64(WS_MAX_BLOCKS) + Int64(bidx)) * Int64(12)
                            + Int64(6)
                            + p_idx
                        ) * Int64(4)
                        _flush_and_store_release_sys_u32(
                            peer_base + flag_base + flush_off,
                            peer_base + flag_base + send_off2,
                            tag,
                        )
                    need_wait = (has_c and is_x) or (has_pc and (not is_x))
                    if need_wait:
                        wait_c = Int64(c) if is_x else Int64(pc)
                        wait_slot = p_idx if is_x else Int64(3) + p_idx
                        f1 = (
                            self_base
                            + flag_base
                            + (
                                (wait_c * Int64(WS_MAX_BLOCKS) + Int64(bidx))
                                * Int64(12)
                                + wait_slot
                            )
                            * Int64(4)
                        )
                        obs1 = _load_acquire_sys_u32(f1)
                        while Int32(obs1 - tag) < Int32(0):
                            obs1 = _load_acquire_sys_u32(f1)
                        if has_pc and (not is_x):
                            f2 = (
                                self_base
                                + flag_base
                                + (
                                    (Int64(pc) * Int64(WS_MAX_BLOCKS) + Int64(bidx))
                                    * Int64(12)
                                    + Int64(6)
                                    + p_idx
                                )
                                * Int64(4)
                            )
                            obs2 = _load_acquire_sys_u32(f2)
                            while Int32(obs2 - tag) < Int32(0):
                                obs2 = _load_acquire_sys_u32(f2)
            cute.arch.barrier()
            _fence_acquire_sys()

            if has_pc:
                for li in cutlass.range_constexpr(3):
                    pl = lpeers[li] % 4
                    for isl in cutlass.range_constexpr(4):
                        sr = isl * 4 + pl
                        src_s = self_base + data_off + Int64(sr) * sbytes
                        dst_o = out_addr + Int64(sr) * sbytes
                        idx = p_lo + Int64(tidx)
                        while idx < p_hi:
                            off = idx * Int64(16)
                            st_global_v4_u32(
                                dst_o + off, *ld_relaxed_sys_global_v4_u32(src_s + off)
                            )
                            idx += thr64
            c += Int32(1)

        _ro_exit_slot(self_base, ws_off, gen, tidx)


@program_cache
def get_ws_rs_kernel(rank: int, device_index: int):
    fake = _ptr(Uint32, 16, 16)
    with torch.cuda.device(int(device_index)):
        return b12x_compile(
            _IslandWarpSpecRS(rank, w_sw=2, w_cross=1, num_chunks=8),
            *([fake] * 18),
            Int64(0),
            Int64(0),
            Int64(1),
            Int64(16),
            Int32(32),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.island_ws.rs", 5, (rank, 2, 1, 8)
            ),
        )


@program_cache
def get_ws_ag_kernel(rank: int, device_index: int):
    fake = _ptr(Uint32, 16, 16)
    with torch.cuda.device(int(device_index)):
        return b12x_compile(
            _IslandWarpSpecAG(rank, warps_per_peer=2, num_chunks=4),
            *([fake] * 18),
            Int64(0),
            Int64(0),
            Int64(1),
            Int64(16),
            Int32(32),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.island_ws.ag", 6, (rank, 2, 4)
            ),
        )
