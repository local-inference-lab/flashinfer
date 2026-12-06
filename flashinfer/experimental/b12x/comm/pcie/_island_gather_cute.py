"""Topology-aware XOR-staggered 1-to-1 posted-push PCIe DCP4 column gather."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from b12x._lib.intrinsics.memory import (
    ld_global_cg_v4_u32,
    ld_global_v4_u32,
    st_global_v4_u32,
)
from ._cute_intrinsics import (
    graph_epoch_arrive_serialized,
    ld_relaxed_gpu_u32,
    sync_threads_after_u32,
)
from ._dcp_a2a_cute import (
    _GRAPH_ARRIVED_INDEX,
    _GRAPH_EPOCH_INDEX,
    _MAX_BLOCKS,
)
from ._dcp_cute_common import (
    _FLAG_STRIDE,
    _MAX_RANKS,
    _load_acquire_sys_u32,
    _store_relaxed_sys_u32,
    _threadfence_sys,
)
from ._runtime_gather_cute import SelectedGather


class SwitchPushGather(SelectedGather):
    """One-hop XOR-staggered 1-to-1 posted push across four GPUs with overlapped local copy."""

    def __init__(self, world, rank, row_words, threads, blocks, chunks):
        super().__init__(world, rank, row_words, threads, blocks, chunks, "barrier")
        if world != 4 or threads not in (128, 256, 512) or blocks not in (8, 16):
            raise ValueError(
                "switch push gather requires DCP4 with 8 or 16 128-, 256-, or 512-thread CTAs"
            )

    @cute.jit
    def _flag(self, signal, sender, block, value):
        slot = Int64(value % Uint32(2))
        index = (
            Int64(_MAX_BLOCKS * _MAX_RANKS)
            + (
                (slot * Int64(_MAX_BLOCKS) + Int64(block))
                * Int64(_MAX_RANKS * _FLAG_STRIDE)
            )
            + Int64(sender * _FLAG_STRIDE)
        )
        return signal + index

    @cute.jit
    def _group4_arrive(self, signals, block, tid):
        cute.arch.sync_threads()
        p0, p1, p2 = (self._rank ^ 1, self._rank ^ 2, self._rank ^ 3)
        g0, g1, g2 = Uint32(0), Uint32(0), Uint32(0)
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            own0 = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(p0)
            g0 = Uint32(cute.arch.load(own0, Uint32)) + Uint32(1)
            cute.arch.store(own0, g0)
            _store_relaxed_sys_u32(self._flag(signals[p0], self._rank, block, g0), g0)

            own1 = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(p1)
            g1 = Uint32(cute.arch.load(own1, Uint32)) + Uint32(1)
            cute.arch.store(own1, g1)
            _store_relaxed_sys_u32(self._flag(signals[p1], self._rank, block, g1), g1)

            own2 = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(p2)
            g2 = Uint32(cute.arch.load(own2, Uint32)) + Uint32(1)
            cute.arch.store(own2, g2)
            _store_relaxed_sys_u32(self._flag(signals[p2], self._rank, block, g2), g2)
        return g0, g1, g2

    @cute.jit
    def _group4_wait(self, signals, block, tid, g0, g1, g2) -> None:
        p0, p1, p2 = (self._rank ^ 1, self._rank ^ 2, self._rank ^ 3)
        if Int32(tid) == Int32(0):
            r0 = self._flag(signals[self._rank], p0, block, g0)
            o0 = _load_acquire_sys_u32(r0)
            while o0 != g0:
                o0 = _load_acquire_sys_u32(r0)

            r1 = self._flag(signals[self._rank], p1, block, g1)
            o1 = _load_acquire_sys_u32(r1)
            while o1 != g1:
                o1 = _load_acquire_sys_u32(r1)

            r2 = self._flag(signals[self._rank], p2, block, g2)
            o2 = _load_acquire_sys_u32(r2)
            while o2 != g2:
                o2 = _load_acquire_sys_u32(r2)
        cute.arch.sync_threads()

    @cute.kernel
    def selected(
        self, source, output, selector, stages, signals, rows, stride, offset, counter
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        profile = Uint32(cute.arch.load(selector, Uint32))
        active = Int32(profile & Uint32(0xFFFF))
        if Int32(block) < active:
            generation = ld_relaxed_gpu_u32(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
            )
            generation = sync_threads_after_u32(generation)
            bank = Int64(generation % Uint32(2)) * stride
            local = self._staging_words(stages[self._rank] + bank)
            first = Int32(block) * Int32(self._threads) + Int32(tid)
            step = active * Int32(self._threads)
            packs = Int32(self.row_words // 4)
            total = rows * packs

            # XOR-staggered 1-to-1 posted push: conflict-free full-duplex switch matching.
            for d in cutlass.range_constexpr(1, 4):
                peer = self._rank ^ d
                dest_slot = d - 1
                remote = self._staging_words(stages[peer] + bank)
                index = first
                while index < total:
                    row = index // packs
                    pack = index - row * packs
                    words = ld_global_v4_u32((source + Int64(index) * Int64(4)).toint())
                    dst_pack = (Int64(row) * Int64(3) + Int64(dest_slot)) * Int64(
                        packs
                    ) + Int64(pack)
                    st_global_v4_u32((remote + dst_pack * Int64(4)).toint(), *words)
                    index += step

            # Post remote arrival flags immediately, then overlap own-shard local copy while
            # remote posted writes traverse the PCIe switch.
            g0, g1, g2 = self._group4_arrive(signals, block, tid)

            index = first
            while index < total:
                row = index // packs
                pack = index - row * packs
                words = ld_global_v4_u32((source + Int64(index) * Int64(4)).toint())
                out_pack = (Int64(row) * Int64(4) + Int64(self._rank)) * Int64(
                    packs
                ) + Int64(pack)
                st_global_v4_u32((output + out_pack * Int64(4)).toint(), *words)
                index += step

            self._group4_wait(signals, block, tid, g0, g1, g2)

            for d in cutlass.range_constexpr(1, 4):
                peer = self._rank ^ d
                origin = d - 1
                index = first
                while index < total:
                    row = index // packs
                    pack = index - row * packs
                    recv_pack = (Int64(row) * Int64(3) + Int64(origin)) * Int64(
                        packs
                    ) + Int64(pack)
                    out_pack = (Int64(row) * Int64(4) + Int64(peer)) * Int64(
                        packs
                    ) + Int64(pack)
                    words = ld_global_cg_v4_u32((local + recv_pack * Int64(4)).toint())
                    st_global_v4_u32((output + out_pack * Int64(4)).toint(), *words)
                    index += step

            cute.arch.sync_threads()
            if Int32(tid) == Int32(0):
                graph_epoch_arrive_serialized(
                    (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                    (signals[self._rank] + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                    Uint32(active),
                )


class Topo224PushGather(SelectedGather):
    """Exact-lower-bound (2, 2, 4) PCIe switch-topology-aware DCP8 column gather.

    Logical rank topology: Switch A = {0, 1} (PIX), Switch B = {2, 3} (PIX),
    Switch C = {4, 5, 6, 7} (PIX). Achieves the exact mathematical lower bound
    on all three switch uplinks simultaneously (Sw A = 6S, Sw B = 6S, Sw C = 4S):

    Phase 1 (all 3 uplinks perfectly balanced at 4S egress / 4S ingress):
      - Ranks 0..3: push own shard to p4=r+4 (Sw C), p2=r^2 (peer 2-GPU switch),
        and p1=r^1 (intra-PIX); barrier with p4 and p2.
      - Ranks 4..7: push own shard to p4=r-4 (Sw A/B) ONLY, arrive p4 immediately,
        overlap local output + intra-PIX pushes (r^1, r^2, r^3), wait p4.
    Phase 2:
      - Ranks 4..7: 100% intra-PIX forward of received p4 to (r^1, r^2, r^3),
        intra-PIX 4-GPU barrier, unpack remaining 6 shards (0 uplink bytes!).
      - Ranks 0..3: relay p4 -> p2 (only 2S on Sw A <-> Sw B uplink!), arrive p2
        immediately, overlap intra-PIX forward of p4 and p2 -> p1, wait p2;
        forward received p24=(r^2)+4 -> p1 (1S PIX), intra-PIX barrier p1,
        unpack 4 shards from p1.
    """

    def __init__(self, world, rank, row_words, threads, blocks, chunks):
        super().__init__(world, rank, row_words, threads, blocks, chunks, "barrier")
        if world != 8 or threads not in (128, 256, 512) or blocks not in (8, 16):
            raise ValueError(
                "topo224 push gather requires DCP8 with 8 or 16 128-, 256-, or 512-thread CTAs"
            )
        if rank < 4:
            self._p4 = rank + 4
            self._p2 = rank ^ 2
            self._p1 = rank ^ 1
            self._p24 = self._p2 + 4
            self._final_shards = (
                self._p1,
                self._p1 + 4,
                self._p1 ^ 2,
                (self._p1 ^ 2) + 4,
            )
        else:
            self._p4 = rank - 4
            self._p2 = -1
            self._p1 = -1
            self._p24 = -1
            self._pix_peers = (rank ^ 1, rank ^ 2, rank ^ 3)
            self._final_shards = tuple(
                r for r in range(8) if r != rank and r != self._p4
            )

    @cute.jit
    def _flag(self, signal, sender, block, value):
        slot = Int64(value % Uint32(2))
        index = (
            Int64(_MAX_BLOCKS * _MAX_RANKS)
            + (
                (slot * Int64(_MAX_BLOCKS) + Int64(block))
                * Int64(_MAX_RANKS * _FLAG_STRIDE)
            )
            + Int64(sender * _FLAG_STRIDE)
        )
        return signal + index

    @cute.jit
    def _signal_arrive(self, signals, peer: cutlass.Constexpr, block, tid):
        cute.arch.sync_threads()
        gen = Uint32(0)
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            own = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(peer)
            gen = Uint32(cute.arch.load(own, Uint32)) + Uint32(1)
            cute.arch.store(own, gen)
            _store_relaxed_sys_u32(
                self._flag(signals[peer], self._rank, block, gen), gen
            )
        return gen

    @cute.jit
    def _signal_wait(self, signals, peer: cutlass.Constexpr, block, tid, gen) -> None:
        if Int32(tid) == Int32(0):
            r = self._flag(signals[self._rank], peer, block, gen)
            o = _load_acquire_sys_u32(r)
            while o != gen:
                o = _load_acquire_sys_u32(r)
        cute.arch.sync_threads()

    @cute.jit
    def _pair_barrier(self, signals, peer: cutlass.Constexpr, block, tid) -> None:
        gen = self._signal_arrive(signals, peer, block, tid)
        self._signal_wait(signals, peer, block, tid, gen)

    @cute.jit
    def _dual_barrier(
        self, signals, p0: cutlass.Constexpr, p1: cutlass.Constexpr, block, tid
    ) -> None:
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            own0 = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(p0)
            g0 = Uint32(cute.arch.load(own0, Uint32)) + Uint32(1)
            cute.arch.store(own0, g0)
            _store_relaxed_sys_u32(self._flag(signals[p0], self._rank, block, g0), g0)

            own1 = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(p1)
            g1 = Uint32(cute.arch.load(own1, Uint32)) + Uint32(1)
            cute.arch.store(own1, g1)
            _store_relaxed_sys_u32(self._flag(signals[p1], self._rank, block, g1), g1)

            r0 = self._flag(signals[self._rank], p0, block, g0)
            o0 = _load_acquire_sys_u32(r0)
            while o0 != g0:
                o0 = _load_acquire_sys_u32(r0)

            r1 = self._flag(signals[self._rank], p1, block, g1)
            o1 = _load_acquire_sys_u32(r1)
            while o1 != g1:
                o1 = _load_acquire_sys_u32(r1)
        cute.arch.sync_threads()

    @cute.jit
    def _switch4_barrier(self, signals, block, tid) -> None:
        cute.arch.sync_threads()
        p0, p1, p2 = self._pix_peers
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            own0 = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(p0)
            g0 = Uint32(cute.arch.load(own0, Uint32)) + Uint32(1)
            cute.arch.store(own0, g0)
            _store_relaxed_sys_u32(self._flag(signals[p0], self._rank, block, g0), g0)

            own1 = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(p1)
            g1 = Uint32(cute.arch.load(own1, Uint32)) + Uint32(1)
            cute.arch.store(own1, g1)
            _store_relaxed_sys_u32(self._flag(signals[p1], self._rank, block, g1), g1)

            own2 = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(p2)
            g2 = Uint32(cute.arch.load(own2, Uint32)) + Uint32(1)
            cute.arch.store(own2, g2)
            _store_relaxed_sys_u32(self._flag(signals[p2], self._rank, block, g2), g2)

            r0 = self._flag(signals[self._rank], p0, block, g0)
            o0 = _load_acquire_sys_u32(r0)
            while o0 != g0:
                o0 = _load_acquire_sys_u32(r0)

            r1 = self._flag(signals[self._rank], p1, block, g1)
            o1 = _load_acquire_sys_u32(r1)
            while o1 != g1:
                o1 = _load_acquire_sys_u32(r1)

            r2 = self._flag(signals[self._rank], p2, block, g2)
            o2 = _load_acquire_sys_u32(r2)
            while o2 != g2:
                o2 = _load_acquire_sys_u32(r2)
        cute.arch.sync_threads()

    @cute.kernel
    def selected(
        self, source, output, selector, stages, signals, rows, stride, offset, counter
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        profile = Uint32(cute.arch.load(selector, Uint32))
        active = Int32(profile & Uint32(0xFFFF))
        if Int32(block) < active:
            generation = ld_relaxed_gpu_u32(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
            )
            generation = sync_threads_after_u32(generation)
            bank = Int64(generation % Uint32(2)) * stride
            local = self._staging_words(stages[self._rank] + bank)
            packs = Int32(self.row_words // 4)
            total = rows * packs
            total64 = Int64(total)
            first = Int32(block) * Int32(self._threads) + Int32(tid)
            step = active * Int32(self._threads)

            if cutlass.const_expr(self._rank < 4):
                # Switch A = {0, 1}, Switch B = {2, 3}.
                # Phase 1: Single fused source read pushing simultaneously to p4 (Sw C),
                # p2 (other 2-GPU switch), p1 (intra-PIX), and local output[rank].
                # Issuing all 3 remote targets in one loop overlaps Sw A<->B (2S) and
                # intra-PIX (1S) completely behind Sw C's 4S ingress window!
                rem_p4 = self._staging_words(stages[self._p4] + bank)
                rem_p2 = self._staging_words(stages[self._p2] + bank)
                rem_p1 = self._staging_words(stages[self._p1] + bank)
                s_p4 = self._rank if self._rank < self._p4 else self._rank - 1
                s_p2 = self._rank if self._rank < self._p2 else self._rank - 1
                s_p1 = self._rank if self._rank < self._p1 else self._rank - 1
                p4_base = rem_p4 + Int64(s_p4) * total64 * Int64(4)
                p2_base = rem_p2 + Int64(s_p2) * total64 * Int64(4)
                p1_base = rem_p1 + Int64(s_p1) * total64 * Int64(4)

                idx = first
                while idx < total:
                    row = idx // packs
                    pack = idx - row * packs
                    off = Int64(idx) * Int64(4)
                    words = ld_global_v4_u32((source + off).toint())
                    out_p = (Int64(row) * Int64(8) + Int64(self._rank)) * Int64(
                        packs
                    ) + Int64(pack)
                    st_global_v4_u32((output + out_p * Int64(4)).toint(), *words)
                    st_global_v4_u32((p4_base + off).toint(), *words)
                    st_global_v4_u32((p2_base + off).toint(), *words)
                    st_global_v4_u32((p1_base + off).toint(), *words)
                    idx += step

                self._dual_barrier(signals, self._p4, self._p2, block, tid)

                # Phase 2a+2b (fused): Relay received p4 -> p2 (only 2S on Sw A<->B uplink)
                # while overlapping intra-PIX forwards p4 -> p1 and p2 -> p1 + local outputs!
                in_slot_p4 = self._p4 if self._p4 < self._rank else self._p4 - 1
                in_p4 = local + Int64(in_slot_p4) * total64 * Int64(4)
                dst_p4_on_p2 = self._p4 if self._p4 < self._p2 else self._p4 - 1
                fwd_p4_to_p2 = rem_p2 + Int64(dst_p4_on_p2) * total64 * Int64(4)
                dst_p4_on_p1 = self._p4 if self._p4 < self._p1 else self._p4 - 1
                fwd_p4_to_p1 = rem_p1 + Int64(dst_p4_on_p1) * total64 * Int64(4)

                in_slot_p2 = self._p2 if self._p2 < self._rank else self._p2 - 1
                in_p2 = local + Int64(in_slot_p2) * total64 * Int64(4)
                dst_p2_on_p1 = self._p2 if self._p2 < self._p1 else self._p2 - 1
                fwd_p2_to_p1 = rem_p1 + Int64(dst_p2_on_p1) * total64 * Int64(4)

                idx = first
                while idx < total:
                    row = idx // packs
                    pack = idx - row * packs
                    off = Int64(idx) * Int64(4)
                    w4 = ld_global_cg_v4_u32((in_p4 + off).toint())
                    out_p4 = (Int64(row) * Int64(8) + Int64(self._p4)) * Int64(
                        packs
                    ) + Int64(pack)
                    st_global_v4_u32((output + out_p4 * Int64(4)).toint(), *w4)
                    st_global_v4_u32((fwd_p4_to_p2 + off).toint(), *w4)
                    st_global_v4_u32((fwd_p4_to_p1 + off).toint(), *w4)

                    w2 = ld_global_cg_v4_u32((in_p2 + off).toint())
                    out_p2 = (Int64(row) * Int64(8) + Int64(self._p2)) * Int64(
                        packs
                    ) + Int64(pack)
                    st_global_v4_u32((output + out_p2 * Int64(4)).toint(), *w2)
                    st_global_v4_u32((fwd_p2_to_p1 + off).toint(), *w2)
                    idx += step

                self._pair_barrier(signals, self._p2, block, tid)

                # Phase 2c: Write received p24=(r^2)+4 to output and forward intra-PIX -> p1 (1S).
                in_slot_p24 = self._p24 if self._p24 < self._rank else self._p24 - 1
                in_p24 = local + Int64(in_slot_p24) * total64 * Int64(4)
                dst_p24_on_p1 = self._p24 if self._p24 < self._p1 else self._p24 - 1
                fwd_p24_to_p1 = rem_p1 + Int64(dst_p24_on_p1) * total64 * Int64(4)
                idx = first
                while idx < total:
                    row = idx // packs
                    pack = idx - row * packs
                    off = Int64(idx) * Int64(4)
                    words = ld_global_cg_v4_u32((in_p24 + off).toint())
                    out_p = (Int64(row) * Int64(8) + Int64(self._p24)) * Int64(
                        packs
                    ) + Int64(pack)
                    st_global_v4_u32((output + out_p * Int64(4)).toint(), *words)
                    st_global_v4_u32((fwd_p24_to_p1 + off).toint(), *words)
                    idx += step

                # Barrier 3: 100% intra-PIX sync with p1.
                self._pair_barrier(signals, self._p1, block, tid)

                # Final unpack: 4 shards received intra-PIX from p1.
                for fi in cutlass.range_constexpr(4):
                    src_r = self._final_shards[fi]
                    in_slot = src_r if src_r < self._rank else src_r - 1
                    in_base = local + Int64(in_slot) * total64 * Int64(4)
                    idx = first
                    while idx < total:
                        row = idx // packs
                        pack = idx - row * packs
                        off = Int64(idx) * Int64(4)
                        words = ld_global_cg_v4_u32((in_base + off).toint())
                        out_p = (Int64(row) * Int64(8) + Int64(src_r)) * Int64(
                            packs
                        ) + Int64(pack)
                        st_global_v4_u32((output + out_p * Int64(4)).toint(), *words)
                        idx += step
            else:
                # Switch C = {4, 5, 6, 7} (4-GPU PIX switch).
                # Phase 1: Single fused source read pushing p4 = rank - 4 (exact minimum 4S
                # on Sw C uplink) simultaneously with intra-PIX sw0, sw1, sw2 and output[rank].
                rem_p4 = self._staging_words(stages[self._p4] + bank)
                s_p4 = self._rank if self._rank < self._p4 else self._rank - 1
                p4_base = rem_p4 + Int64(s_p4) * total64 * Int64(4)

                sw0, sw1, sw2 = self._pix_peers
                rem_sw0 = self._staging_words(stages[sw0] + bank)
                rem_sw1 = self._staging_words(stages[sw1] + bank)
                rem_sw2 = self._staging_words(stages[sw2] + bank)
                s_sw0 = self._rank if self._rank < sw0 else self._rank - 1
                s_sw1 = self._rank if self._rank < sw1 else self._rank - 1
                s_sw2 = self._rank if self._rank < sw2 else self._rank - 1
                sw0_base = rem_sw0 + Int64(s_sw0) * total64 * Int64(4)
                sw1_base = rem_sw1 + Int64(s_sw1) * total64 * Int64(4)
                sw2_base = rem_sw2 + Int64(s_sw2) * total64 * Int64(4)

                idx = first
                while idx < total:
                    row = idx // packs
                    pack = idx - row * packs
                    off = Int64(idx) * Int64(4)
                    words = ld_global_v4_u32((source + off).toint())
                    out_p = (Int64(row) * Int64(8) + Int64(self._rank)) * Int64(
                        packs
                    ) + Int64(pack)
                    st_global_v4_u32((output + out_p * Int64(4)).toint(), *words)
                    st_global_v4_u32((p4_base + off).toint(), *words)
                    st_global_v4_u32((sw0_base + off).toint(), *words)
                    st_global_v4_u32((sw1_base + off).toint(), *words)
                    st_global_v4_u32((sw2_base + off).toint(), *words)
                    idx += step

                self._pair_barrier(signals, self._p4, block, tid)

                # Phase 2: 100% intra-PIX forward of received p4 -> sw0, sw1, sw2 (0 uplink bytes!).
                in_slot_p4 = self._p4 if self._p4 < self._rank else self._p4 - 1
                in_p4 = local + Int64(in_slot_p4) * total64 * Int64(4)
                d_sw0 = self._p4 if self._p4 < sw0 else self._p4 - 1
                d_sw1 = self._p4 if self._p4 < sw1 else self._p4 - 1
                d_sw2 = self._p4 if self._p4 < sw2 else self._p4 - 1
                fwd_sw0 = rem_sw0 + Int64(d_sw0) * total64 * Int64(4)
                fwd_sw1 = rem_sw1 + Int64(d_sw1) * total64 * Int64(4)
                fwd_sw2 = rem_sw2 + Int64(d_sw2) * total64 * Int64(4)

                idx = first
                while idx < total:
                    row = idx // packs
                    pack = idx - row * packs
                    off = Int64(idx) * Int64(4)
                    words = ld_global_cg_v4_u32((in_p4 + off).toint())
                    out_p = (Int64(row) * Int64(8) + Int64(self._p4)) * Int64(
                        packs
                    ) + Int64(pack)
                    st_global_v4_u32((output + out_p * Int64(4)).toint(), *words)
                    st_global_v4_u32((fwd_sw0 + off).toint(), *words)
                    st_global_v4_u32((fwd_sw1 + off).toint(), *words)
                    st_global_v4_u32((fwd_sw2 + off).toint(), *words)
                    idx += step

                self._switch4_barrier(signals, block, tid)

                for fi in cutlass.range_constexpr(6):
                    src_r = self._final_shards[fi]
                    in_slot = src_r if src_r < self._rank else src_r - 1
                    in_base = local + Int64(in_slot) * total64 * Int64(4)
                    idx = first
                    while idx < total:
                        row = idx // packs
                        pack = idx - row * packs
                        off = Int64(idx) * Int64(4)
                        words = ld_global_cg_v4_u32((in_base + off).toint())
                        out_p = (Int64(row) * Int64(8) + Int64(src_r)) * Int64(
                            packs
                        ) + Int64(pack)
                        st_global_v4_u32((output + out_p * Int64(4)).toint(), *words)
                        idx += step

            cute.arch.sync_threads()
            if Int32(tid) == Int32(0):
                graph_epoch_arrive_serialized(
                    (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                    (signals[self._rank] + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                    Uint32(active),
                )
