# SPDX-License-Identifier: Apache-2.0
"""Gather four Kimi latent and router pairs and select 16 experts in each row CTA."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as compile_kernel
from b12x._lib.program_cache import program_cache
from b12x._lib.intrinsics.memory import (
    ld_global_cg_v4_u32,
    ld_global_v4_u32,
    st_global_v4_u32,
)
from b12x._lib.utils.device import (
    cuda_device_context,
    current_cuda_stream,
    require_min_compute_sms,
)
from ._cute_intrinsics import (
    graph_epoch_arrive_serialized,
    ld_relaxed_gpu_u32,
    ld_relaxed_sys_global_v4_u32,
    st_relaxed_sys_global_v4_u32,
    sync_threads_after_u32,
)
from ._island_rs_cute import (
    _load_acquire_sys_u32,
)
from ._dcp_a2a_cute import (
    _DCPA2ABase,
    _GRAPH_ARRIVED_INDEX,
    _GRAPH_EPOCH_INDEX,
    _MAX_BLOCKS,
    _SLOT_ALIGNMENT,
    _copy_16b,
    _u32_ptr,
    _u8_ptr,
    _kimi_key_expert,
    _kimi_pack_key,
    _kimi_warp_max_key,
    _f32_ptr,
    _i32_ptr,
)
from ._dcp_cute_common import (
    _FLAG_STRIDE,
    _MAX_RANKS,
    _fence_acq_rel_sys,
    _fence_acquire_sys,
    _store_release_sys_u32,
)


@dsl_user_op
def _u32_to_f32(x: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.bitcast(T.f32(), Uint32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@cute.jit
def _ll22_publish_v4(
    dst_addr: Int64, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, tag: Uint32
) -> None:
    """Zero-fence 64-bit HW-atomic epoch-tagged LL2+2 publish (32 B per 16 B payload)."""
    st_relaxed_sys_global_v4_u32(dst_addr, w0, tag, w1, tag)
    st_relaxed_sys_global_v4_u32(dst_addr + Int64(16), w2, tag, w3, tag)


@cute.jit
def _ll22_wait_v4(src_addr: Int64, tag: Uint32):
    """Zero-fence 64-bit HW-atomic epoch-tagged LL2+2 poll (arbitrary-bit exact, 0 zeroing)."""
    w0, t0, w1, t1 = ld_relaxed_sys_global_v4_u32(src_addr)
    while (t0 != tag) | (t1 != tag):
        w0, t0, w1, t1 = ld_relaxed_sys_global_v4_u32(src_addr)
    w2, t2, w3, t3 = ld_relaxed_sys_global_v4_u32(src_addr + Int64(16))
    while (t2 != tag) | (t3 != tag):
        w2, t2, w3, t3 = ld_relaxed_sys_global_v4_u32(src_addr + Int64(16))
    return w0, w1, w2, w3


class GatherRouterTopK(_DCPA2ABase):
    def __init__(
        self,
        world_size: int,
        rank: int,
        threads: int,
        device_slot_selection: bool,
        rows: int = 4,
        write_logits: bool = True,
    ) -> None:
        super().__init__(world_size, rank, threads, device_slot_selection)
        if world_size != 16:
            raise ValueError(f"island row route requires 16 ranks, got {world_size}")
        if type(rows) is not int or not 1 <= rows <= _MAX_BLOCKS:
            raise ValueError(f"row route requires 1..{_MAX_BLOCKS} rows, got {rows}")
        self._rows = rows
        self._write_logits = bool(write_logits)
        self._island = rank // 4
        self._lane = rank % 4
        self._xs_peers = (self._rank ^ 4, self._rank ^ 8, self._rank ^ 12)
        self._sw_peers = (self._rank ^ 1, self._rank ^ 2, self._rank ^ 3)
        peers = self._xs_peers + self._sw_peers
        if (
            not 0 <= self._rank < _MAX_RANKS
            or len(set(peers)) != 6
            or self._rank in peers
        ):
            raise ValueError(
                f"invalid rank {self._rank} violates diagonal LL2+2 signal slot reservation"
            )

    @cute.jit
    def __call__(
        self,
        first: cute.Pointer,
        second: cute.Pointer,
        out_first: cute.Pointer,
        out_second: cute.Pointer,
        bias: cute.Pointer,
        weights: cute.Pointer,
        ids: cute.Pointer,
        stages: tuple,
        signals: tuple,
        stride: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            first,
            second,
            out_first,
            out_second,
            bias,
            weights,
            ids,
            stages,
            signals,
            stride,
        ).launch(grid=(self._rows, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        first,
        second,
        out_first,
        out_second,
        bias,
        weights,
        ids,
        staging,
        signals,
        stride,
    ):
        tid, _, _ = cute.arch.thread_idx()
        first_packs, second_packs = Int32(28), Int32(14)
        slot_offset = Int64(0)
        if cutlass.const_expr(self._device_slot_selection):
            epoch = ld_relaxed_gpu_u32(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
            )
            epoch = sync_threads_after_u32(epoch)
            slot_offset = (
                Int64(epoch % Uint32(2)) * Int64(stride) * Int64(_SLOT_ALIGNMENT)
            )
        row, _, _ = cute.arch.block_idx()
        # LL2+2 stores 32 B (8 u32 words) per 16 B vector -> 42 * 8 = 336 u32 (1344 B) per shard,
        # which fits exactly inside DcpAllToAll's existing output_bytes (672 * 2 = 1344 B/shard).
        row_stage_words = Int64(row) * Int64(16 * 42 * 8)
        self_stage = (
            self._staging_words(staging[self._rank] + slot_offset) + row_stage_words
        )
        wlane, warp = tid % 32, tid // 32

        smem_alloc = cutlass.utils.SmemAllocator()

        @cute.struct
        class SharedStorage:
            logits_smem: cute.struct.Align[cute.struct.MemRange[Float32, 896], 16]
            unbiased_scores: cute.struct.Align[cute.struct.MemRange[Float32, 896], 16]
            warp_keys: cute.struct.Align[cute.struct.MemRange[Uint64, 128], 16]
            tag_buf: cute.struct.Align[cute.struct.MemRange[Uint32, 4], 16]

        storage = smem_alloc.allocate(SharedStorage)
        logits_smem = storage.logits_smem.get_tensor(
            cute.make_layout((896,), stride=(1,))
        )
        unbiased_scores = storage.unbiased_scores.get_tensor(
            cute.make_layout((896,), stride=(1,))
        )
        warp_keys = storage.warp_keys.get_tensor(cute.make_layout((128,), stride=(1,)))
        tag_buf = storage.tag_buf.get_tensor(cute.make_layout((4,), stride=(1,)))

        # Diagonal self-exclusion invariant: signals[self._rank][:_MAX_BLOCKS*_MAX_RANKS]
        # stores per-(block, peer) pairwise barrier counters indexed by
        # `block * _MAX_RANKS + peer` with `peer != self._rank` for every peer barrier
        # in `_dcp_cute_common` and `_kimi_route_cute`. The diagonal slot
        # `row * _MAX_RANKS + self._rank` is therefore strictly unused by peer barriers
        # and reserved exclusively for this rank's local LL2+2 tag counter.
        xs_peers = self._xs_peers
        sw_peers = self._sw_peers
        if tid == Int32(0):
            cnt_ptr = (
                signals[self._rank] + Int64(row) * Int64(_MAX_RANKS) + Int64(self._rank)
            )
            raw_cnt = Uint32(cute.arch.load(cnt_ptr, Uint32)) + Uint32(1)
            if raw_cnt == Uint32(0x5A3C0000):
                raw_cnt = Uint32(0x5A3C0001)
            cute.arch.store(cnt_ptr, raw_cnt)
            tag_buf[0] = raw_cnt ^ Uint32(0x5A3C0000)
        cute.arch.sync_threads()
        tag = Uint32(tag_buf[0])

        # Zero-fence 64-bit HW-atomic LL2+2 Cross3 -> Switch4 gather (0 fence.sc.sys,
        # 0 remote flag TLPs, 0 DRAM zeroing writebacks, 100% arbitrary-bit exact):
        #   warp 0       : copy own shard -> output + logits_smem
        #   warps 1..3   : LL2+2 publish own shard -> 3 cross-island peers (r^4, r^8, r^12)
        #   warps 4..6   : LL2+2 publish own shard -> 3 intra-switch peers (r^1, r^2, r^3)
        #   warps 7..9   : poll 3 cross-island peers -> immediately unpack + forward to 3 sw_peers
        #   warps 0..6,10..14 : poll remaining 12 shards -> unpack to output + logits_smem
        rem_peers = tuple(
            p
            for p in range(16)
            if p not in (self._rank, xs_peers[0], xs_peers[1], xs_peers[2])
        )

        if warp == Int32(0):
            out_row = Int64(row) * Int64(16) + Int64(self._rank)
            if wlane < first_packs:
                vals = ld_global_v4_u32(
                    (first + Int64(row * first_packs + wlane) * 4).toint()
                )
                st_global_v4_u32(
                    (out_first + (out_row * first_packs + wlane) * 4).toint(), *vals
                )
            if wlane < second_packs:
                vals = ld_global_v4_u32(
                    (second + Int64(row * second_packs + wlane) * 4).toint()
                )
                if cutlass.const_expr(self._write_logits):
                    st_global_v4_u32(
                        (out_second + (out_row * second_packs + wlane) * 4).toint(),
                        *vals,
                    )
                base = Int32(self._rank * 56) + Int32(wlane * 4)
                logits_smem[base + 0] = _u32_to_f32(vals[0])
                logits_smem[base + 1] = _u32_to_f32(vals[1])
                logits_smem[base + 2] = _u32_to_f32(vals[2])
                logits_smem[base + 3] = _u32_to_f32(vals[3])

        for pi in cutlass.range_constexpr(3):
            if warp == Int32(pi + 1):
                peer = xs_peers[pi]
                dst_base = (
                    self._staging_words(staging[peer] + slot_offset)
                    + row_stage_words
                    + Int64(self._rank * 42 * 8)
                )
                if wlane < first_packs:
                    vals = ld_global_v4_u32(
                        (first + Int64(row * first_packs + wlane) * 4).toint()
                    )
                    _ll22_publish_v4(
                        (dst_base + Int64(wlane) * 8).toint(),
                        vals[0],
                        vals[1],
                        vals[2],
                        vals[3],
                        tag,
                    )
                if wlane < second_packs:
                    vals = ld_global_v4_u32(
                        (second + Int64(row * second_packs + wlane) * 4).toint()
                    )
                    _ll22_publish_v4(
                        (dst_base + Int64(first_packs + wlane) * 8).toint(),
                        vals[0],
                        vals[1],
                        vals[2],
                        vals[3],
                        tag,
                    )
            if warp == Int32(pi + 4):
                peer = sw_peers[pi]
                dst_base = (
                    self._staging_words(staging[peer] + slot_offset)
                    + row_stage_words
                    + Int64(self._rank * 42 * 8)
                )
                if wlane < first_packs:
                    vals = ld_global_v4_u32(
                        (first + Int64(row * first_packs + wlane) * 4).toint()
                    )
                    _ll22_publish_v4(
                        (dst_base + Int64(wlane) * 8).toint(),
                        vals[0],
                        vals[1],
                        vals[2],
                        vals[3],
                        tag,
                    )
                if wlane < second_packs:
                    vals = ld_global_v4_u32(
                        (second + Int64(row * second_packs + wlane) * 4).toint()
                    )
                    _ll22_publish_v4(
                        (dst_base + Int64(first_packs + wlane) * 8).toint(),
                        vals[0],
                        vals[1],
                        vals[2],
                        vals[3],
                        tag,
                    )

        # Warps 7..9: poll each cross-island shard -> unpack + immediately forward to 3 sw_peers!
        for si in cutlass.range_constexpr(3):
            if warp == Int32(7 + si):
                sr = xs_peers[si]
                src_base = self_stage + Int64(sr * 42 * 8)
                out_row = Int64(row) * Int64(16) + Int64(sr)
                if wlane < first_packs:
                    v0, v1, v2, v3 = _ll22_wait_v4(
                        (src_base + Int64(wlane) * 8).toint(), tag
                    )
                    for pi in cutlass.range_constexpr(3):
                        swp = sw_peers[pi]
                        dst_base = (
                            self._staging_words(staging[swp] + slot_offset)
                            + row_stage_words
                            + Int64(sr * 42 * 8)
                        )
                        _ll22_publish_v4(
                            (dst_base + Int64(wlane) * 8).toint(),
                            v0,
                            v1,
                            v2,
                            v3,
                            tag,
                        )
                    st_global_v4_u32(
                        (out_first + (out_row * first_packs + wlane) * 4).toint(),
                        v0,
                        v1,
                        v2,
                        v3,
                    )
                if wlane < second_packs:
                    v0, v1, v2, v3 = _ll22_wait_v4(
                        (src_base + Int64(first_packs + wlane) * 8).toint(), tag
                    )
                    for pi in cutlass.range_constexpr(3):
                        swp = sw_peers[pi]
                        dst_base = (
                            self._staging_words(staging[swp] + slot_offset)
                            + row_stage_words
                            + Int64(sr * 42 * 8)
                        )
                        _ll22_publish_v4(
                            (dst_base + Int64(first_packs + wlane) * 8).toint(),
                            v0,
                            v1,
                            v2,
                            v3,
                            tag,
                        )
                    if cutlass.const_expr(self._write_logits):
                        st_global_v4_u32(
                            (out_second + (out_row * second_packs + wlane) * 4).toint(),
                            v0,
                            v1,
                            v2,
                            v3,
                        )
                    base = Int32(sr * 56) + Int32(wlane * 4)
                    logits_smem[base + 0] = _u32_to_f32(v0)
                    logits_smem[base + 1] = _u32_to_f32(v1)
                    logits_smem[base + 2] = _u32_to_f32(v2)
                    logits_smem[base + 3] = _u32_to_f32(v3)

        # Warps 0..6 and 10..14: poll the remaining 12 shards directly via LL2+2 (no barrier!).
        rem_warps = (0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14)
        for idx in cutlass.range_constexpr(12):
            if warp == Int32(rem_warps[idx]):
                peer = rem_peers[idx]
                src_base = self_stage + Int64(peer * 42 * 8)
                out_row = Int64(row) * Int64(16) + Int64(peer)
                if wlane < first_packs:
                    v0, v1, v2, v3 = _ll22_wait_v4(
                        (src_base + Int64(wlane) * 8).toint(), tag
                    )
                    st_global_v4_u32(
                        (out_first + (out_row * first_packs + wlane) * 4).toint(),
                        v0,
                        v1,
                        v2,
                        v3,
                    )
                if wlane < second_packs:
                    v0, v1, v2, v3 = _ll22_wait_v4(
                        (src_base + Int64(first_packs + wlane) * 8).toint(), tag
                    )
                    if cutlass.const_expr(self._write_logits):
                        st_global_v4_u32(
                            (out_second + (out_row * second_packs + wlane) * 4).toint(),
                            v0,
                            v1,
                            v2,
                            v3,
                        )
                    base = Int32(peer * 56) + Int32(wlane * 4)
                    logits_smem[base + 0] = _u32_to_f32(v0)
                    logits_smem[base + 1] = _u32_to_f32(v1)
                    logits_smem[base + 2] = _u32_to_f32(v2)
                    logits_smem[base + 3] = _u32_to_f32(v3)
        cute.arch.sync_threads()
        if cutlass.const_expr(self._device_slot_selection):
            if tid == 0:
                flags = signals[self._rank]
                graph_epoch_arrive_serialized(
                    (flags + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                    (flags + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                    Uint32(self._rows),
                )

        self.select(logits_smem, unbiased_scores, warp_keys, bias, weights, ids)

    @cute.jit
    def select(
        self,
        logits_smem,
        unbiased_scores,
        warp_keys,
        correction_bias,
        output_weights,
        output_ids,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = Int32(tidx) % Int32(32)
        warp = Int32(tidx) // Int32(32)
        if tidx < Int32(256):
            keys = cute.make_rmem_tensor((4,), Uint64)
            for item in cutlass.range_constexpr(4):
                expert = Int32(tidx) + Int32(item * 256)
                key = Uint64(0)
                if expert < Int32(896):
                    router_value = logits_smem[expert]
                    bias = cute.arch.load(correction_bias + Int64(expert), Float32)
                    unbiased = Float32(1.0) / (
                        Float32(1.0) + cute.math.exp(-router_value, fastmath=True)
                    )
                    if not cute.math.isfinite(unbiased):
                        unbiased = Float32(0.0)
                    selection = unbiased + bias
                    if not cute.math.isfinite(selection):
                        if selection > Float32(0.0):
                            selection = Float32(float("inf"))
                        else:
                            selection = Float32(float("-inf"))
                    if selection == Float32(0.0):
                        selection = Float32(0.0)
                    key = _kimi_pack_key(selection, expert)
                    unbiased_scores[expert] = unbiased
                keys[item] = key

            # Packed keys are unique because they include the expert ID. Each warp
            # therefore removes exactly one candidate per selection without a CTA
            # barrier or an active-expert table in shared memory.
            for selected in cutlass.range_constexpr(16):
                # Score keys occupy the unsigned high half; load register elements
                # explicitly in that domain before reducing them.
                thread_key = Uint64(keys[0])
                for item in cutlass.range_constexpr(1, 4):
                    thread_key = cutlass.max(thread_key, Uint64(keys[item]))
                winner = _kimi_warp_max_key(thread_key)
                if lane == Int32(0):
                    warp_keys[warp * Int32(16) + Int32(selected)] = winner
                for item in cutlass.range_constexpr(4):
                    if keys[item] == winner:
                        keys[item] = Uint64(0)
        cute.arch.sync_threads()

        if warp == Int32(0):
            cursor = Int32(0)
            head = Uint64(0)
            if lane < Int32(8):
                head = warp_keys[lane * Int32(16)]
            selected_ids = cute.make_rmem_tensor((16,), Int32)
            selected_weights = cute.make_rmem_tensor((16,), Float32)
            for selected in cutlass.range_constexpr(16):
                winner = _kimi_warp_max_key(head)
                expert = _kimi_key_expert(winner)
                if lane == Int32(0):
                    selected_ids[selected] = expert
                    selected_weights[selected] = unbiased_scores[expert]
                owner_warp = (expert % Int32(256)) // Int32(32)
                if lane == owner_warp:
                    cursor += Int32(1)
                    head = Uint64(0)
                    if cursor < Int32(16):
                        head = warp_keys[lane * Int32(16) + cursor]
            if lane == Int32(0):
                weight_sum = Float32(0.0)
                for selected in cutlass.range_constexpr(16):
                    weight_sum += selected_weights[selected]
                denominator = Float32(1.0)
                if weight_sum > Float32(0.0):
                    denominator = weight_sum
                scale = Float32(1.0) / denominator
                output_offset = Int64(bidx) * Int64(16)
                for selected in cutlass.range_constexpr(16):
                    cute.arch.store(
                        output_weights + output_offset + Int64(selected),
                        selected_weights[selected] * scale,
                    )
                    cute.arch.store(
                        output_ids + output_offset + Int64(selected),
                        selected_ids[selected],
                    )


class GatherRouterTopKTP8(_DCPA2ABase):
    """Fused TP8 latent + router AllGather + Kimi TopK16 (1 CTA per row, 512 threads).

    On dual-switch 8-GPU PCIe topologies with Relaxed Ordering:
      - mode="direct" (1-hop XOR-balanced push): fastest for rows <= 16 (10.3-13.1 us)
      - mode="hier"   (2-hop Switch4 x Pair2):   fastest for rows > 16  (16.0 us @ 32 rows)
    """

    def __init__(
        self,
        rank: int,
        threads: int,
        device_slot_selection: bool,
        rows: int = 4,
        mode: str | None = None,
    ) -> None:
        super().__init__(8, rank, threads, device_slot_selection)
        if type(rows) is not int or not 1 <= rows <= _MAX_BLOCKS:
            raise ValueError(f"row route requires 1..{_MAX_BLOCKS} rows, got {rows}")
        self._rows = rows
        self._mode = ("direct" if rows <= 16 else "hier") if mode is None else mode

    @cute.jit
    def _barrier_peers(self, signals, peers, bidx, tid):
        _fence_acq_rel_sys()
        cute.arch.sync_threads()
        if Int32(tid) == Int32(0):
            self_sig = signals[self._rank]
            base_cnt = self_sig + Int64(bidx) * Int64(_MAX_RANKS)
            for i in cutlass.range_constexpr(len(peers)):
                p = peers[i]
                g = Uint32(cute.arch.load(base_cnt + Int64(p), Uint32)) + Uint32(1)
                cute.arch.store(base_cnt + Int64(p), g)
                slot = Int64(g % Uint32(2))
                ci = Int64(_MAX_BLOCKS * _MAX_RANKS) + (
                    (slot * Int64(_MAX_BLOCKS) + Int64(bidx))
                    * Int64(_MAX_RANKS * _FLAG_STRIDE)
                )
                _store_release_sys_u32(
                    signals[p] + ci + Int64(self._rank * _FLAG_STRIDE), g
                )
            for i in cutlass.range_constexpr(len(peers)):
                p = peers[i]
                g = Uint32(cute.arch.load(base_cnt + Int64(p), Uint32))
                slot = Int64(g % Uint32(2))
                ci = Int64(_MAX_BLOCKS * _MAX_RANKS) + (
                    (slot * Int64(_MAX_BLOCKS) + Int64(bidx))
                    * Int64(_MAX_RANKS * _FLAG_STRIDE)
                )
                addr = Int64((self_sig + ci + Int64(p * _FLAG_STRIDE)).toint())
                obs = _load_acquire_sys_u32(addr)
                while obs != g:
                    obs = _load_acquire_sys_u32(addr)
        cute.arch.sync_threads()
        _fence_acquire_sys()

    @cute.jit
    def __call__(
        self,
        first: cute.Pointer,
        second: cute.Pointer,
        out_first: cute.Pointer,
        out_second: cute.Pointer,
        bias: cute.Pointer,
        weights: cute.Pointer,
        ids: cute.Pointer,
        stages: tuple,
        signals: tuple,
        stride: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            first,
            second,
            out_first,
            out_second,
            bias,
            weights,
            ids,
            stages,
            signals,
            stride,
        ).launch(grid=(self._rows, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        first,
        second,
        out_first,
        out_second,
        bias,
        weights,
        ids,
        staging,
        signals,
        stride,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        first_packs, second_packs = Int32(56), Int32(28)
        slot_offset = Int64(0)
        if cutlass.const_expr(self._device_slot_selection):
            epoch = ld_relaxed_gpu_u32(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
            )
            epoch = sync_threads_after_u32(epoch)
            slot_offset = (
                Int64(epoch % Uint32(2)) * Int64(stride) * Int64(_SLOT_ALIGNMENT)
            )
        row_stage_words = Int64(row) * Int64(8 * 84 * 4)
        self_stage = (
            self._staging_words(staging[self._rank] + slot_offset) + row_stage_words
        )
        wlane, warp = tid % 32, tid // 32

        smem_alloc = cutlass.utils.SmemAllocator()

        @cute.struct
        class SharedStorage:
            logits_smem: cute.struct.Align[cute.struct.MemRange[Float32, 896], 16]
            unbiased_scores: cute.struct.Align[cute.struct.MemRange[Float32, 896], 16]
            warp_keys: cute.struct.Align[cute.struct.MemRange[Uint64, 128], 16]

        storage = smem_alloc.allocate(SharedStorage)
        logits_smem = storage.logits_smem.get_tensor(
            cute.make_layout((896,), stride=(1,))
        )
        unbiased_scores = storage.unbiased_scores.get_tensor(
            cute.make_layout((896,), stride=(1,))
        )
        warp_keys = storage.warp_keys.get_tensor(cute.make_layout((128,), stride=(1,)))

        if cutlass.const_expr(self._mode == "direct"):
            peers = tuple(self._rank ^ d for d in range(1, 8))
            for pi in cutlass.range_constexpr(7):
                if warp == Int32(pi):
                    peer = peers[pi]
                    rem = (
                        self._staging_words(staging[peer] + slot_offset)
                        + row_stage_words
                    )
                    dst_base = rem + Int64(self._rank * 84 * 4)
                    _copy_16b(
                        first + Int64(row * 56 + wlane) * 4,
                        dst_base + Int64(wlane) * 4,
                    )
                    if wlane < Int32(24):
                        p2 = wlane + Int32(32)
                        _copy_16b(
                            first + Int64(row * 56 + p2) * 4,
                            dst_base + Int64(p2) * 4,
                        )
                    if wlane < second_packs:
                        _copy_16b(
                            second + Int64(row * 28 + wlane) * 4,
                            dst_base + Int64(56 + wlane) * 4,
                        )
            if warp == Int32(7):
                out_row = Int64(row) * Int64(8) + Int64(self._rank)
                _copy_16b(
                    first + Int64(row * 56 + wlane) * 4,
                    out_first + (out_row * 56 + wlane) * 4,
                )
                if wlane < Int32(24):
                    p2 = wlane + Int32(32)
                    _copy_16b(
                        first + Int64(row * 56 + p2) * 4,
                        out_first + (out_row * 56 + p2) * 4,
                    )
                if wlane < second_packs:
                    vals = ld_global_v4_u32(
                        (second + Int64(row * 28 + wlane) * 4).toint()
                    )
                    st_global_v4_u32(
                        (out_second + (out_row * 28 + wlane) * 4).toint(), *vals
                    )
                    base = Int32(self._rank * 112) + Int32(wlane * 4)
                    logits_smem[base + 0] = _u32_to_f32(vals[0])
                    logits_smem[base + 1] = _u32_to_f32(vals[1])
                    logits_smem[base + 2] = _u32_to_f32(vals[2])
                    logits_smem[base + 3] = _u32_to_f32(vals[3])

            self._barrier_peers(signals, peers, row, tid)

            for pi in cutlass.range_constexpr(7):
                if warp == Int32(pi):
                    peer = peers[pi]
                    src_base = self_stage + Int64(peer * 84 * 4)
                    out_row = Int64(row) * Int64(8) + Int64(peer)
                    v0 = ld_global_cg_v4_u32((src_base + Int64(wlane) * 4).toint())
                    st_global_v4_u32(
                        (out_first + (out_row * 56 + wlane) * 4).toint(), *v0
                    )
                    if wlane < Int32(24):
                        p2 = wlane + Int32(32)
                        v1 = ld_global_cg_v4_u32((src_base + Int64(p2) * 4).toint())
                        st_global_v4_u32(
                            (out_first + (out_row * 56 + p2) * 4).toint(), *v1
                        )
                    if wlane < second_packs:
                        vals = ld_global_cg_v4_u32(
                            (src_base + Int64(56 + wlane) * 4).toint()
                        )
                        st_global_v4_u32(
                            (out_second + (out_row * 28 + wlane) * 4).toint(), *vals
                        )
                        base = Int32(peer * 112) + Int32(wlane * 4)
                        logits_smem[base + 0] = _u32_to_f32(vals[0])
                        logits_smem[base + 1] = _u32_to_f32(vals[1])
                        logits_smem[base + 2] = _u32_to_f32(vals[2])
                        logits_smem[base + 3] = _u32_to_f32(vals[3])
        else:
            p4 = self._rank ^ 4
            rem4 = self._staging_words(staging[p4] + slot_offset) + row_stage_words
            if warp == Int32(0):
                dst_base = rem4 + Int64(self._rank * 84 * 4)
                out_row = Int64(row) * Int64(8) + Int64(self._rank)
                v0 = ld_global_v4_u32((first + Int64(row * 56 + wlane) * 4).toint())
                st_global_v4_u32((out_first + (out_row * 56 + wlane) * 4).toint(), *v0)
                st_global_v4_u32((dst_base + Int64(wlane) * 4).toint(), *v0)
                if wlane < Int32(24):
                    p2 = wlane + Int32(32)
                    v1 = ld_global_v4_u32((first + Int64(row * 56 + p2) * 4).toint())
                    st_global_v4_u32((out_first + (out_row * 56 + p2) * 4).toint(), *v1)
                    st_global_v4_u32((dst_base + Int64(p2) * 4).toint(), *v1)
                if wlane < second_packs:
                    vals = ld_global_v4_u32(
                        (second + Int64(row * 28 + wlane) * 4).toint()
                    )
                    st_global_v4_u32(
                        (out_second + (out_row * 28 + wlane) * 4).toint(), *vals
                    )
                    st_global_v4_u32((dst_base + Int64(56 + wlane) * 4).toint(), *vals)
                    base = Int32(self._rank * 112) + Int32(wlane * 4)
                    logits_smem[base + 0] = _u32_to_f32(vals[0])
                    logits_smem[base + 1] = _u32_to_f32(vals[1])
                    logits_smem[base + 2] = _u32_to_f32(vals[2])
                    logits_smem[base + 3] = _u32_to_f32(vals[3])
            self._barrier_peers(signals, (p4,), row, tid)

            sw_peers = (self._rank ^ 1, self._rank ^ 2, self._rank ^ 3)
            owned = (self._rank, p4)
            for pi in cutlass.range_constexpr(3):
                peer = sw_peers[pi]
                rem_sw = (
                    self._staging_words(staging[peer] + slot_offset) + row_stage_words
                )
                for si in cutlass.range_constexpr(2):
                    if warp == Int32(pi * 2 + si):
                        sr = owned[si]
                        dst_base = rem_sw + Int64(sr * 84 * 4)
                        if cutlass.const_expr(sr == self._rank):
                            _copy_16b(
                                first + Int64(row * 56 + wlane) * 4,
                                dst_base + Int64(wlane) * 4,
                            )
                            if wlane < Int32(24):
                                p2 = wlane + Int32(32)
                                _copy_16b(
                                    first + Int64(row * 56 + p2) * 4,
                                    dst_base + Int64(p2) * 4,
                                )
                            if wlane < second_packs:
                                _copy_16b(
                                    second + Int64(row * 28 + wlane) * 4,
                                    dst_base + Int64(56 + wlane) * 4,
                                )
                        else:
                            src_base = self_stage + Int64(p4 * 84 * 4)
                            v0 = ld_global_cg_v4_u32(
                                (src_base + Int64(wlane) * 4).toint()
                            )
                            st_global_v4_u32((dst_base + Int64(wlane) * 4).toint(), *v0)
                            if wlane < Int32(24):
                                p2 = wlane + Int32(32)
                                v1 = ld_global_cg_v4_u32(
                                    (src_base + Int64(p2) * 4).toint()
                                )
                                st_global_v4_u32(
                                    (dst_base + Int64(p2) * 4).toint(), *v1
                                )
                            if wlane < second_packs:
                                vals = ld_global_cg_v4_u32(
                                    (src_base + Int64(56 + wlane) * 4).toint()
                                )
                                st_global_v4_u32(
                                    (dst_base + Int64(56 + wlane) * 4).toint(), *vals
                                )
            if warp == Int32(6):
                src_base = self_stage + Int64(p4 * 84 * 4)
                out_row = Int64(row) * Int64(8) + Int64(p4)
                v0 = ld_global_cg_v4_u32((src_base + Int64(wlane) * 4).toint())
                st_global_v4_u32((out_first + (out_row * 56 + wlane) * 4).toint(), *v0)
                if wlane < Int32(24):
                    p2 = wlane + Int32(32)
                    v1 = ld_global_cg_v4_u32((src_base + Int64(p2) * 4).toint())
                    st_global_v4_u32((out_first + (out_row * 56 + p2) * 4).toint(), *v1)
                if wlane < second_packs:
                    vals = ld_global_cg_v4_u32(
                        (src_base + Int64(56 + wlane) * 4).toint()
                    )
                    st_global_v4_u32(
                        (out_second + (out_row * 28 + wlane) * 4).toint(), *vals
                    )
                    base = Int32(p4 * 112) + Int32(wlane * 4)
                    logits_smem[base + 0] = _u32_to_f32(vals[0])
                    logits_smem[base + 1] = _u32_to_f32(vals[1])
                    logits_smem[base + 2] = _u32_to_f32(vals[2])
                    logits_smem[base + 3] = _u32_to_f32(vals[3])
            self._barrier_peers(signals, sw_peers, row, tid)

            rem_peers = tuple(p for p in range(8) if p not in (self._rank, p4))
            for idx in cutlass.range_constexpr(6):
                if warp == Int32(idx):
                    peer = rem_peers[idx]
                    src_base = self_stage + Int64(peer * 84 * 4)
                    out_row = Int64(row) * Int64(8) + Int64(peer)
                    v0 = ld_global_cg_v4_u32((src_base + Int64(wlane) * 4).toint())
                    st_global_v4_u32(
                        (out_first + (out_row * 56 + wlane) * 4).toint(), *v0
                    )
                    if wlane < Int32(24):
                        p2 = wlane + Int32(32)
                        v1 = ld_global_cg_v4_u32((src_base + Int64(p2) * 4).toint())
                        st_global_v4_u32(
                            (out_first + (out_row * 56 + p2) * 4).toint(), *v1
                        )
                    if wlane < second_packs:
                        vals = ld_global_cg_v4_u32(
                            (src_base + Int64(56 + wlane) * 4).toint()
                        )
                        st_global_v4_u32(
                            (out_second + (out_row * 28 + wlane) * 4).toint(), *vals
                        )
                        base = Int32(peer * 112) + Int32(wlane * 4)
                        logits_smem[base + 0] = _u32_to_f32(vals[0])
                        logits_smem[base + 1] = _u32_to_f32(vals[1])
                        logits_smem[base + 2] = _u32_to_f32(vals[2])
                        logits_smem[base + 3] = _u32_to_f32(vals[3])

        cute.arch.sync_threads()
        if cutlass.const_expr(self._device_slot_selection):
            if tid == 0:
                flags = signals[self._rank]
                graph_epoch_arrive_serialized(
                    (flags + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                    (flags + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                    Uint32(self._rows),
                )

        GatherRouterTopK.select(
            self, logits_smem, unbiased_scores, warp_keys, bias, weights, ids
        )


@program_cache
def compile_row_route_tp8(rank, device_slot_selection, rows=4, *, device_index=None):
    rows = int(rows)
    launch = GatherRouterTopKTP8(rank, 512, device_slot_selection, rows=rows)
    words = _u32_ptr(16, align=4)
    with cuda_device_context(device_index):
        raw = compile_kernel(
            launch,
            words,
            words,
            words,
            words,
            _f32_ptr(16),
            _f32_ptr(16),
            _i32_ptr(16),
            (_u8_ptr(16),) * 8,
            (words,) * 8,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.row_gather_kimi_topk_tp8",
                3,
                (rank, device_slot_selection, rows, launch._mode),
                labels=("rank", "device_slot_selection", "rows", "mode"),
            ),
        )

    def run(down, router, bias, latent, logits, weights, ids, stages, signals, delta):
        with cuda_device_context(device_index):
            launch_stream = current_cuda_stream()
            require_min_compute_sms(
                rows,
                device=device_index,
                stream=launch_stream,
                owner="PCIe row_gather_kimi_topk_tp8",
            )
            raw(
                _u32_ptr(down, align=4),
                _u32_ptr(router, align=4),
                _u32_ptr(latent, align=4),
                _u32_ptr(logits, align=4),
                _f32_ptr(bias),
                _f32_ptr(weights),
                _i32_ptr(ids),
                tuple(_u8_ptr(v) for v in stages),
                tuple(_u32_ptr(v, align=4) for v in signals),
                delta,
                launch_stream,
            )

    return attach_programs(run, raw)


@program_cache
def compile_row_route(rank, device_slot_selection, rows=4, *, device_index=None):
    rows = int(rows)
    launch = GatherRouterTopK(16, rank, 512, device_slot_selection, rows=rows)
    words = _u32_ptr(16, align=4)
    with cuda_device_context(device_index):
        raw = compile_kernel(
            launch,
            words,
            words,
            words,
            words,
            _f32_ptr(16),
            _f32_ptr(16),
            _i32_ptr(16),
            (_u8_ptr(16),) * 16,
            (words,) * 16,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.row_gather_kimi_topk",
                14,
                (rank, device_slot_selection, rows),
                labels=("rank", "device_slot_selection", "rows"),
            ),
        )

    def run(down, router, bias, latent, logits, weights, ids, stages, signals, delta):
        with cuda_device_context(device_index):
            launch_stream = current_cuda_stream()
            require_min_compute_sms(
                rows,
                device=device_index,
                stream=launch_stream,
                owner="PCIe row_gather_kimi_topk",
            )
            raw(
                _u32_ptr(down, align=4),
                _u32_ptr(router, align=4),
                _u32_ptr(latent, align=4),
                _u32_ptr(logits, align=4),
                _f32_ptr(bias),
                _f32_ptr(weights),
                _i32_ptr(ids),
                tuple(_u8_ptr(v) for v in stages),
                tuple(_u32_ptr(v, align=4) for v in signals),
                delta,
                launch_stream,
            )

    return attach_programs(run, raw)


@program_cache
def compile_single_row_route(rank, device_slot_selection, *, device_index=None):
    """Compile zero-fence LL2+2 single-row TP16 latent/router gather + Kimi TopK16."""
    launch = GatherRouterTopK(
        16, rank, 512, device_slot_selection, rows=1, write_logits=False
    )
    words = _u32_ptr(16, align=4)
    with cuda_device_context(device_index):
        raw = compile_kernel(
            launch,
            words,
            words,
            words,
            words,
            _f32_ptr(16),
            _f32_ptr(16),
            _i32_ptr(16),
            (_u8_ptr(16),) * 16,
            (words,) * 16,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.row_gather_kimi_topk",
                15,
                (rank, device_slot_selection, 1, False),
                labels=("rank", "device_slot_selection", "rows", "write_logits"),
            ),
        )

    def run(
        local_down_ptr,
        local_router_ptr,
        correction_bias_ptr,
        output_down_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        staging_ptrs,
        signal_ptrs,
        batch,
        first_packs,
        second_packs,
        slot_delta_256b,
    ):
        if int(batch) != 1:
            raise ValueError(
                f"compile_single_row_route requires batch == 1, got {int(batch)}"
            )
        if int(first_packs) != 28 or int(second_packs) != 14:
            raise ValueError(
                "compile_single_row_route requires first_packs == 28 and "
                f"second_packs == 14, got ({int(first_packs)}, {int(second_packs)})"
            )
        with cuda_device_context(device_index):
            launch_stream = current_cuda_stream()
            require_min_compute_sms(
                1,
                device=device_index,
                stream=launch_stream,
                owner="PCIe single_row_gather_kimi_topk",
            )
            raw(
                _u32_ptr(local_down_ptr, align=4),
                _u32_ptr(local_router_ptr, align=4),
                _u32_ptr(output_down_ptr, align=4),
                _u32_ptr(output_down_ptr, align=4),
                _f32_ptr(correction_bias_ptr),
                _f32_ptr(topk_weights_ptr),
                _i32_ptr(topk_ids_ptr),
                tuple(_u8_ptr(v) for v in staging_ptrs),
                tuple(_u32_ptr(v, align=4) for v in signal_ptrs),
                slot_delta_256b,
                launch_stream,
            )

    return attach_programs(run, raw)


def compile_four_row_route(
    rank,
    device_slot_selection,
    fused,
    threads,
    rows=4,
    world_size=16,
    *,
    device_index=None,
):
    """Compile the complete multi-row exchange, including selection and its visible logits."""
    rows = int(rows)
    world_size = int(world_size)
    if fused:
        if threads != 512:
            raise ValueError("one warp per remote rank requires a 512-thread CTA")
        if world_size == 8:
            return compile_row_route_tp8(
                rank, device_slot_selection, rows=rows, device_index=device_index
            )
        return compile_row_route(
            rank, device_slot_selection, rows=rows, device_index=device_index
        )
    from ._dcp_a2a_cute import _get_compiled_all_gather_pair, _get_compiled_kimi_topk16

    with cuda_device_context(device_index):
        gather = _get_compiled_all_gather_pair(
            world_size, rank, threads, device_slot_selection, False
        )
        select = _get_compiled_kimi_topk16(256)
    first_packs = 3584 * 2 // (16 * world_size)
    second_packs = 896 * 4 // (16 * world_size)

    def run(down, router, bias, latent, logits, weights, ids, stages, signals, delta):
        with cuda_device_context(device_index):
            gather(
                down,
                router,
                router,
                latent,
                logits,
                logits,
                stages,
                signals,
                rows,
                first_packs,
                second_packs,
                delta,
            )
            select(logits, bias, weights, ids, rows)

    return attach_programs(run, gather, select)
