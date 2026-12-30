"""CuTe DSL kernels for exact PCIe DCP top-k transport and replicated merge."""

from __future__ import annotations

from b12x._lib.program_cache import program_cache
from collections.abc import Callable, Sequence

from b12x._lib.compile_plan import attach_programs
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint32

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.atomics import (
    ld_shared_i32,
    ld_shared_u32,
    red_add_shared_i32,
    st_global_i32,
    st_shared_i32,
    st_shared_u32,
)
from b12x._lib.intrinsics.memory import (
    ld_global_cg_i32,
    ld_global_cg_u32,
    ld_global_nc_u8,
    ld_global_nc_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import (
    cuda_device_context,
    current_cuda_stream,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr

from ._dcp_cute_common import block_pair_barrier, _membar_sys


_MAX_BLOCKS = 128
_MAX_PEERS = 16


@cute.jit
def _copy_16b(source: cute.Pointer, destination: cute.Pointer) -> None:
    values = ld_global_v4_u32(source.toint())
    st_global_v4_u32(destination.toint(), *values)


@cute.jit
def _candidate_count(local_counts: cute.Pointer, row: Int64, topk: Int32) -> Int32:
    count = Int32(ld_global_nc_u32((local_counts + row).toint()))
    if count < Int32(0):
        count = Int32(0)
    if count > topk:
        count = topk
    return count


@cute.jit
def _copy_candidate(
    local_indices: cute.Pointer,
    local_scores: cute.Pointer,
    source_pack: Int64,
    destination_indices: cute.Pointer,
    destination_scores: cute.Pointer,
    destination_pack: Int64,
) -> None:
    _copy_16b(
        local_indices + source_pack * Int64(4),
        destination_indices + destination_pack * Int64(4),
    )
    _copy_16b(
        local_scores + source_pack * Int64(4),
        destination_scores + destination_pack * Int64(4),
    )


class _TopKOwnerStageLaunch:
    def __init__(
        self,
        world_size: int,
        rank: int,
        topk: int,
        threads: int,
        length_aware: bool = False,
    ) -> None:
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._topk = int(topk)
        self._threads = int(threads)
        self._length_aware = bool(length_aware)

    @cute.jit
    def __call__(
        self,
        local_indices: cute.Pointer,
        local_scores: cute.Pointer,
        local_counts: cute.Pointer,
        candidate0: cute.Pointer,
        candidate1: cute.Pointer,
        candidate2: cute.Pointer,
        candidate3: cute.Pointer,
        candidate4: cute.Pointer,
        candidate5: cute.Pointer,
        candidate6: cute.Pointer,
        candidate7: cute.Pointer,
        candidate8: cute.Pointer,
        candidate9: cute.Pointer,
        candidate10: cute.Pointer,
        candidate11: cute.Pointer,
        candidate12: cute.Pointer,
        candidate13: cute.Pointer,
        candidate14: cute.Pointer,
        candidate15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        rows: Int32,
        candidate_plane_elems: Int64,
        grid_x: Int32,
        wait_for_prior_consumer: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            local_indices,
            local_scores,
            local_counts,
            candidate0,
            candidate1,
            candidate2,
            candidate3,
            candidate4,
            candidate5,
            candidate6,
            candidate7,
            candidate8,
            candidate9,
            candidate10,
            candidate11,
            candidate12,
            candidate13,
            candidate14,
            candidate15,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
            rows,
            candidate_plane_elems,
            wait_for_prior_consumer,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        local_indices: cute.Pointer,
        local_scores: cute.Pointer,
        local_counts: cute.Pointer,
        candidate0: cute.Pointer,
        candidate1: cute.Pointer,
        candidate2: cute.Pointer,
        candidate3: cute.Pointer,
        candidate4: cute.Pointer,
        candidate5: cute.Pointer,
        candidate6: cute.Pointer,
        candidate7: cute.Pointer,
        candidate8: cute.Pointer,
        candidate9: cute.Pointer,
        candidate10: cute.Pointer,
        candidate11: cute.Pointer,
        candidate12: cute.Pointer,
        candidate13: cute.Pointer,
        candidate14: cute.Pointer,
        candidate15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        rows: Int32,
        candidate_plane_elems: Int64,
        wait_for_prior_consumer: Int32,
    ) -> None:
        candidates = (
            candidate0,
            candidate1,
            candidate2,
            candidate3,
            candidate4,
            candidate5,
            candidate6,
            candidate7,
            candidate8,
            candidate9,
            candidate10,
            candidate11,
            candidate12,
            candidate13,
            candidate14,
            candidate15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()

        owner_rows = (Int64(rows) + Int64(self._world_size - 1)) // Int64(
            self._world_size
        )
        packs_per_row = Int64(self._topk // 4)
        owner_packs = owner_rows * packs_per_row
        output_row_packs = Int64(self._world_size) * packs_per_row
        chunk = (owner_packs + Int64(gdim) - Int64(1)) // Int64(gdim)
        begin = Int64(bidx) * chunk
        end = begin + chunk
        if end > owner_packs:
            end = owner_packs

        if wait_for_prior_consumer != Int32(0):
            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )

        candidate_plane_words = candidate_plane_elems
        # Ragged partitions retain fixed owner-row capacity. Dummy rows are
        # initialized locally; producers neither read absent rows nor send them.
        padding_pack = begin + Int64(tidx)
        while padding_pack < end:
            owner_row = padding_pack // packs_per_row
            if Int64(self._rank) * owner_rows + owner_row >= Int64(rows):
                column_pack = padding_pack - owner_row * packs_per_row
                destination = candidates[self._rank]
                peer = Int32(0)
                while peer < Int32(self._world_size):
                    offset = (
                        owner_row * output_row_packs
                        + Int64(peer) * packs_per_row
                        + column_pack
                    )
                    st_global_v4_u32(
                        (destination + offset * Int64(4)).toint(),
                        Uint32(0xFFFFFFFF),
                        Uint32(0xFFFFFFFF),
                        Uint32(0xFFFFFFFF),
                        Uint32(0xFFFFFFFF),
                    )
                    st_global_v4_u32(
                        (
                            destination + candidate_plane_words + offset * Int64(4)
                        ).toint(),
                        Uint32(0xFF800000),
                        Uint32(0xFF800000),
                        Uint32(0xFF800000),
                        Uint32(0xFF800000),
                    )
                    if cutlass.const_expr(self._length_aware):
                        if column_pack == Int64(0):
                            st_global_u32(
                                (
                                    destination
                                    + 2 * candidate_plane_words
                                    + owner_row * Int64(self._world_size)
                                    + Int64(peer)
                                ).toint(),
                                Uint32(0),
                            )
                    peer += Int32(1)
            padding_pack += Int64(self._threads)
        if cutlass.const_expr(self._world_size in (2, 4)):
            # Scalar runtime pointer selection costs TP2/TP4 an occupancy tier.
            # Retain their smaller proven specializations while keeping the
            # remaining path below faithful to CUDA's ``#pragma unroll 1``.
            for unrolled_step in cutlass.range_constexpr(self._world_size):
                unrolled_destination = (self._rank + unrolled_step) % self._world_size
                unrolled_destination_indices = candidates[unrolled_destination]
                unrolled_destination_scores = (
                    unrolled_destination_indices + candidate_plane_words
                )
                unrolled_input_offset = Int64(unrolled_destination) * owner_packs
                unrolled_pack = begin + Int64(tidx)
                while unrolled_pack < end:
                    unrolled_owner_row = unrolled_pack // packs_per_row
                    unrolled_column_pack = (
                        unrolled_pack - unrolled_owner_row * packs_per_row
                    )
                    unrolled_output_offset = (
                        unrolled_owner_row * output_row_packs
                        + Int64(self._rank) * packs_per_row
                        + unrolled_column_pack
                    )
                    source_row = (
                        Int64(unrolled_destination) * owner_rows + unrolled_owner_row
                    )
                    if cutlass.const_expr(self._length_aware):
                        if source_row < Int64(rows):
                            count = _candidate_count(
                                local_counts, source_row, Int32(self._topk)
                            )
                            if unrolled_column_pack == Int64(0):
                                st_global_u32(
                                    (
                                        unrolled_destination_indices
                                        + 2 * candidate_plane_words
                                        + unrolled_owner_row * Int64(self._world_size)
                                        + Int64(self._rank)
                                    ).toint(),
                                    Uint32(count),
                                )
                            if unrolled_column_pack * Int64(4) < Int64(count):
                                _copy_candidate(
                                    local_indices,
                                    local_scores,
                                    unrolled_input_offset + unrolled_pack,
                                    unrolled_destination_indices,
                                    unrolled_destination_scores,
                                    unrolled_output_offset,
                                )
                    else:
                        if source_row < Int64(rows):
                            _copy_candidate(
                                local_indices,
                                local_scores,
                                unrolled_input_offset + unrolled_pack,
                                unrolled_destination_indices,
                                unrolled_destination_scores,
                                unrolled_output_offset,
                            )
                    unrolled_pack += Int64(self._threads)
        else:
            # The candidate pointers remain scalar kernel parameters; select
            # their address at runtime to avoid cloning the payload loop for
            # each peer.
            runtime_step = Int32(0)
            while runtime_step < Int32(self._world_size):
                runtime_destination = (Int32(self._rank) + runtime_step) % Int32(
                    self._world_size
                )
                runtime_destination_address = Int64(candidate0.toint())
                for runtime_peer in cutlass.range_constexpr(1, self._world_size):
                    if runtime_destination == Int32(runtime_peer):
                        runtime_destination_address = Int64(
                            candidates[runtime_peer].toint()
                        )
                runtime_destination_indices = cute.make_ptr(
                    Uint32,
                    runtime_destination_address,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                runtime_destination_scores = (
                    runtime_destination_indices + candidate_plane_words
                )
                runtime_input_offset = Int64(runtime_destination) * owner_packs
                runtime_pack = begin + Int64(tidx)
                while runtime_pack < end:
                    runtime_owner_row = runtime_pack // packs_per_row
                    runtime_column_pack = (
                        runtime_pack - runtime_owner_row * packs_per_row
                    )
                    runtime_output_offset = (
                        runtime_owner_row * output_row_packs
                        + Int64(self._rank) * packs_per_row
                        + runtime_column_pack
                    )
                    source_row = (
                        Int64(runtime_destination) * owner_rows + runtime_owner_row
                    )
                    if cutlass.const_expr(self._length_aware):
                        if source_row < Int64(rows):
                            count = _candidate_count(
                                local_counts, source_row, Int32(self._topk)
                            )
                            if runtime_column_pack == Int64(0):
                                st_global_u32(
                                    (
                                        runtime_destination_indices
                                        + 2 * candidate_plane_words
                                        + runtime_owner_row * Int64(self._world_size)
                                        + Int64(self._rank)
                                    ).toint(),
                                    Uint32(count),
                                )
                            if runtime_column_pack * Int64(4) < Int64(count):
                                _copy_candidate(
                                    local_indices,
                                    local_scores,
                                    runtime_input_offset + runtime_pack,
                                    runtime_destination_indices,
                                    runtime_destination_scores,
                                    runtime_output_offset,
                                )
                    else:
                        if source_row < Int64(rows):
                            _copy_candidate(
                                local_indices,
                                local_scores,
                                runtime_input_offset + runtime_pack,
                                runtime_destination_indices,
                                runtime_destination_scores,
                                runtime_output_offset,
                            )
                    runtime_pack += Int64(self._threads)
                if cutlass.const_expr(self._world_size == 16):
                    if (Int64(rows) > owner_rows) & (
                        Int64(runtime_destination) * owner_rows < Int64(rows)
                    ):
                        # Order this CTA's peer batches before its warps target
                        # another GPU. Single-owner rows use the final peer barrier.
                        cute.arch.sync_threads()
                        if tidx == 0:
                            _membar_sys()
                        cute.arch.sync_threads()
                runtime_step += Int32(1)

        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=self._world_size,
            max_blocks=_MAX_BLOCKS,
        )


def _pad_ptrs(values: Sequence[int], world_size: int) -> tuple[int, ...]:
    if len(values) != world_size:
        raise ValueError("pointer bundle does not match DCP world size")
    padded = [int(value) for value in values]
    padded.extend([padded[-1]] * (_MAX_PEERS - len(padded)))
    return tuple(padded)


@program_cache
def _get_compiled_topk_stage(
    world_size: int,
    rank: int,
    topk: int,
    threads: int,
    length_aware: bool = False,
    device_index: int | None = None,
) -> Callable:
    """Compile and retain one owner top-k staging launcher specialization."""
    launch = _TopKOwnerStageLaunch(world_size, rank, topk, threads, length_aware)
    key = (int(world_size), int(rank), int(topk), int(threads), bool(length_aware))
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch,
        cache_key=key,
    )
    placeholder = make_ptr(
        Uint32,
        16,
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    with cuda_device_context(device_index):
        raw = b12x_compile(
            launch,
            placeholder,
            placeholder,
            placeholder,
            *(placeholder for _ in range(2 * _MAX_PEERS)),
            1,
            1,
            1,
            0,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.dcp_topk.owner_stage",
                8,
                key,
                labels=("world_size", "rank", "topk", "threads", "length_aware"),
            ),
        )

    def run(
        local_indices_ptr: int,
        local_scores_ptr: int,
        local_counts_ptr: int | None,
        candidate_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        rows: int,
        candidate_plane_elems: int,
        blocks: int,
        wait_for_prior_consumer: bool,
    ) -> None:
        """Launch the compiled owner top-k staging kernel with runtime arguments."""
        if length_aware != (local_counts_ptr is not None):
            raise ValueError("candidate counts differ from the compiled DCP top-k mode")
        candidates = _pad_ptrs(candidate_ptrs, world_size)
        signals = _pad_ptrs(signal_ptrs, world_size)
        with cuda_device_context(device_index):
            launch_stream = current_cuda_stream()
            require_min_compute_sms(
                int(blocks),
                device=device_index,
                stream=launch_stream,
                owner="PCIe dcp_topk.owner_stage",
            )
            raw(
                make_ptr(
                    Uint32,
                    int(local_indices_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    int(local_scores_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    16 if local_counts_ptr is None else int(local_counts_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                *(
                    make_ptr(
                        Uint32,
                        ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    for ptr in candidates
                ),
                *(
                    make_ptr(
                        Uint32,
                        ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    )
                    for ptr in signals
                ),
                int(rows),
                int(candidate_plane_elems),
                int(blocks),
                int(bool(wait_for_prior_consumer)),
                launch_stream,
            )

    return attach_programs(run, raw)


@cute.jit
def _ordered_key_u32(bits: Uint32) -> Uint32:
    """Map IEEE-754 float32 bits to an order-preserving unsigned 32-bit key.

    Negative bit patterns (including ``-0.0`` and negative NaNs) flip all bits;
    non-negative bit patterns set bit 31. Unsigned order matches IEEE-754 bit
    order across finite values, signed zeros, infinities, and NaN payloads.
    """
    res = bits | Uint32(0x80000000)
    if (bits & Uint32(0x80000000)) != Uint32(0):
        res = bits ^ Uint32(0xFFFFFFFF)
    return res


@cute.jit
def _maybe_l2g_id(
    id_c: Int32,
    col: Int32,
    group_records: Int32,
    *,
    world_size: int,
    local_topk: int,
    convert_l2g: bool,
) -> Int32:
    """Optionally map a rank-local DCP index to its global interleaved ID.

    When ``convert_l2g`` is ``True``, ``group_records`` must be in
    ``[1, 0x7FFF_FFFF]`` and any local ID whose mapped global index exceeds
    ``0x7FFF_FFFF`` (signed ``int32`` max) is clamped to ``-1`` rather than
    wrapping to a negative index.
    """
    out_id = Int32(-1)
    if id_c >= Int32(0):
        if cutlass.const_expr(convert_l2g):
            safe = Int64(id_c)
            g_recs = Int64(group_records)
            peer = Int64(col // Int32(local_topk))
            grp = safe // g_recs
            rem = safe - grp * g_recs
            gidx = (grp * Int64(world_size) + peer) * g_recs + rem
            if (gidx >= Int64(0)) & (gidx <= Int64(0x7FFF_FFFF)):
                out_id = Int32(gidx)
        else:
            out_id = id_c
    return out_id


@cute.jit
def _cta_bool_prefix_sum(
    pred: cutlass.Boolean,
    s_warp_scan_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    lane_lt_mask: Uint32,
    *,
    num_warps: int,
) -> tuple[Int32, Int32]:
    """Compute ascending-thread exclusive prefix sum and block total for ``pred``.

    All threads in the CTA must execute this routine uniformly. Returns
    ``(exclusive_rank, block_total)`` with identical ``block_total`` on every
    thread. Synchronizes each warp after reading its per-warp offset so back-to-
    back calls can reuse ``s_warp_scan_addr`` without an intra-warp WAR race.
    """
    mask = Uint32(cute.arch.vote_ballot_sync(pred))
    in_warp_excl = Int32(cute.arch.popc(mask & lane_lt_mask))
    warp_total = Int32(cute.arch.popc(mask))
    if cutlass.const_expr(num_warps == 1):
        return in_warp_excl, warp_total

    if lane == Int32(0):
        st_shared_i32(s_warp_scan_addr + (warp_id << Int32(2)), warp_total)
    cute.arch.sync_threads()

    if warp_id == Int32(0):
        w_val = Int32(0)
        if lane < Int32(num_warps):
            w_val = ld_shared_i32(s_warp_scan_addr + (lane << Int32(2)))
        w_incl = w_val
        for shift in cutlass.range_constexpr(4):
            delta = 1 << shift
            prev = cute.arch.shuffle_sync_up(w_incl, offset=delta)
            if lane >= Int32(delta):
                w_incl = w_incl + prev
        if lane < Int32(num_warps):
            st_shared_i32(s_warp_scan_addr + (lane << Int32(2)), w_incl - w_val)
        if lane == Int32(num_warps - 1):
            st_shared_i32(s_warp_scan_addr + Int32(64), w_incl)
    cute.arch.sync_threads()

    warp_offset = ld_shared_i32(s_warp_scan_addr + (warp_id << Int32(2)))
    block_total = ld_shared_i32(s_warp_scan_addr + Int32(64))
    cute.arch.sync_warp()
    return warp_offset + in_warp_excl, block_total


@cute.jit
def _radix_select_bin_warp0(
    s_hist_addr: Int32,
    s_meta_i32_addr: Int32,
    s_meta_u32_addr: Int32,
    warp_id: Int32,
    lane: Int32,
    prefix: Uint32,
    remaining: Int32,
    shift_digit: Int32,
) -> tuple[Uint32, Int32, Int32]:
    """Select the highest radix bin whose suffix count covers ``remaining``.

    Warp 0 evaluates all 256 histogram bins in 32 eight-bin descending chunks
    using an inclusive warp prefix scan, identifies the unique chunk containing
    the cutoff bin, scans its 8 bins descending, and broadcasts
    ``(prefix, remaining, resolved_shift)`` through shared memory.
    """
    if warp_id == Int32(0):
        # Map lane 0 -> bins 248..255 down to lane 31 -> bins 0..7 so a forward
        # shuffle_sync_up computes descending suffix counts from bin 255 -> 0.
        chunk_idx = Int32(31) - lane
        chunk_base = chunk_idx << Int32(3)
        c0 = ld_shared_i32(s_hist_addr + ((chunk_base + Int32(0)) << Int32(2)))
        c1 = ld_shared_i32(s_hist_addr + ((chunk_base + Int32(1)) << Int32(2)))
        c2 = ld_shared_i32(s_hist_addr + ((chunk_base + Int32(2)) << Int32(2)))
        c3 = ld_shared_i32(s_hist_addr + ((chunk_base + Int32(3)) << Int32(2)))
        c4 = ld_shared_i32(s_hist_addr + ((chunk_base + Int32(4)) << Int32(2)))
        c5 = ld_shared_i32(s_hist_addr + ((chunk_base + Int32(5)) << Int32(2)))
        c6 = ld_shared_i32(s_hist_addr + ((chunk_base + Int32(6)) << Int32(2)))
        c7 = ld_shared_i32(s_hist_addr + ((chunk_base + Int32(7)) << Int32(2)))
        bins_c = (c0, c1, c2, c3, c4, c5, c6, c7)
        chunk_sum = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7
        rev_incl = chunk_sum
        for shift in cutlass.range_constexpr(5):
            delta = 1 << shift
            prev = cute.arch.shuffle_sync_up(rev_incl, offset=delta)
            if lane >= Int32(delta):
                rev_incl = rev_incl + prev
        above_chunk = rev_incl - chunk_sum

        if (above_chunk < remaining) & (rev_incl >= remaining):
            running_above = above_chunk
            found = Int32(0)
            best_bin = Int32(0)
            best_cnt = Int32(0)
            best_above = Int32(0)
            for rev in cutlass.range_constexpr(8):
                j = 7 - rev
                cnt = bins_c[j]
                if (found == Int32(0)) & (running_above + cnt >= remaining):
                    found = Int32(1)
                    best_bin = chunk_base + Int32(j)
                    best_cnt = cnt
                    best_above = running_above
                running_above = running_above + cnt
            new_rem = remaining - best_above
            new_prefix = (prefix << Uint32(8)) | Uint32(best_bin)
            new_resolved = Int32(-1)
            if best_cnt == new_rem:
                new_resolved = shift_digit
            st_shared_u32(s_meta_u32_addr, new_prefix)
            st_shared_i32(s_meta_i32_addr + Int32(8), new_rem)
            st_shared_i32(s_meta_i32_addr + Int32(12), new_resolved)
    cute.arch.sync_threads()
    out_prefix = ld_shared_u32(s_meta_u32_addr)
    out_rem = ld_shared_i32(s_meta_i32_addr + Int32(8))
    out_resolved = ld_shared_i32(s_meta_i32_addr + Int32(12))
    return out_prefix, out_rem, out_resolved


class _FusedP2PTopKMergeLaunch:
    """Single-kernel replicated PCIe candidate exchange and bit-exact radix top-k.

    Each CTA owns a clamp-safe strided partition of rows ``bidx, bidx + gdim, ...``
    identical across all ranks. It pushes this rank's ``[topk]`` candidate IDs
    and float32 scores for each assigned row to every rank's active staging slot
    (including its own rank-major slice), synchronizes once per CTA with
    ``block_pair_barrier``, and runs a 4-pass 8-bit MSB radix selection in
    shared memory to write replicated ``out_indices[row, 0..topk-1]`` (and
    optional per-peer valid counts ``out_owner_counts[row, 0..world_size-1]``).
    """

    def __init__(
        self,
        world_size: int,
        rank: int,
        topk: int,
        threads: int,
        convert_l2g: bool,
        emit_owner_counts: bool = False,
    ) -> None:
        if world_size < 2 or world_size > _MAX_PEERS:
            raise ValueError(
                f"world_size must be in [2, {_MAX_PEERS}], got {world_size}"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world_size {world_size}")
        if topk <= 0 or topk % 4 != 0:
            raise ValueError(f"topk must be a positive multiple of 4, got {topk}")
        if threads < max(32, world_size) or threads > 512 or threads % 32 != 0:
            raise ValueError(
                f"threads must be a multiple of 32 in [{max(32, world_size)}, 512], "
                f"got {threads}"
            )
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._topk = int(topk)
        self._threads = int(threads)
        self._warps = self._threads // 32
        self._convert_l2g = bool(convert_l2g)
        self._emit_owner_counts = bool(emit_owner_counts)

    @cute.jit
    def __call__(
        self,
        local_indices: cute.Pointer,
        local_scores: cute.Pointer,
        active: cute.Pointer,
        out_indices: cute.Pointer,
        out_owner_counts: cute.Pointer,
        candidate0: cute.Pointer,
        candidate1: cute.Pointer,
        candidate2: cute.Pointer,
        candidate3: cute.Pointer,
        candidate4: cute.Pointer,
        candidate5: cute.Pointer,
        candidate6: cute.Pointer,
        candidate7: cute.Pointer,
        candidate8: cute.Pointer,
        candidate9: cute.Pointer,
        candidate10: cute.Pointer,
        candidate11: cute.Pointer,
        candidate12: cute.Pointer,
        candidate13: cute.Pointer,
        candidate14: cute.Pointer,
        candidate15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        rows: Int32,
        group_records: Int32,
        candidate_plane_elems: Int64,
        grid_x: Int32,
        wait_for_prior_consumer: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            local_indices,
            local_scores,
            active,
            out_indices,
            out_owner_counts,
            candidate0,
            candidate1,
            candidate2,
            candidate3,
            candidate4,
            candidate5,
            candidate6,
            candidate7,
            candidate8,
            candidate9,
            candidate10,
            candidate11,
            candidate12,
            candidate13,
            candidate14,
            candidate15,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
            rows,
            group_records,
            candidate_plane_elems,
            wait_for_prior_consumer,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        local_indices: cute.Pointer,
        local_scores: cute.Pointer,
        active: cute.Pointer,
        out_indices: cute.Pointer,
        out_owner_counts: cute.Pointer,
        candidate0: cute.Pointer,
        candidate1: cute.Pointer,
        candidate2: cute.Pointer,
        candidate3: cute.Pointer,
        candidate4: cute.Pointer,
        candidate5: cute.Pointer,
        candidate6: cute.Pointer,
        candidate7: cute.Pointer,
        candidate8: cute.Pointer,
        candidate9: cute.Pointer,
        candidate10: cute.Pointer,
        candidate11: cute.Pointer,
        candidate12: cute.Pointer,
        candidate13: cute.Pointer,
        candidate14: cute.Pointer,
        candidate15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        rows: Int32,
        group_records: Int32,
        candidate_plane_elems: Int64,
        wait_for_prior_consumer: Int32,
    ) -> None:
        candidates = (
            candidate0,
            candidate1,
            candidate2,
            candidate3,
            candidate4,
            candidate5,
            candidate6,
            candidate7,
            candidate8,
            candidate9,
            candidate10,
            candidate11,
            candidate12,
            candidate13,
            candidate14,
            candidate15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )

        smem = (
            cutlass.memory.SmemAllocator()
            if hasattr(cutlass, "memory")
            else cutlass.utils.SmemAllocator()
        )
        # Shared buffers are accessed exclusively via explicit shared-memory PTX
        # intrinsics (st_shared_*, ld_shared_*, red_add_shared_i32) so compiler
        # alias analysis cannot hoist loads across shared atomic reductions.
        s_hist = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((256,)),
            byte_alignment=16,
        )
        # s_meta_i32 layout: [0]=total_valid, [1]=total_exc, [2]=remaining,
        # [3]=resolved_shift.
        s_meta_i32 = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((4,)),
            byte_alignment=16,
        )
        # s_meta_u32 layout: [0]=radix prefix.
        s_meta_u32 = smem.allocate_tensor(
            element_type=Uint32,
            layout=cute.make_layout((4,)),
            byte_alignment=16,
        )
        # s_warp_scan layout: [0..15]=warp sums/offsets, [16]=block total.
        s_warp_scan = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((32,)),
            byte_alignment=16,
        )
        s_owner_counts = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((_MAX_PEERS,)),
            byte_alignment=16,
        )

        s_hist_addr = shared_ptr_to_u32(s_hist.iterator)
        s_meta_i32_addr = shared_ptr_to_u32(s_meta_i32.iterator)
        s_meta_u32_addr = shared_ptr_to_u32(s_meta_u32.iterator)
        s_warp_scan_addr = shared_ptr_to_u32(s_warp_scan.iterator)
        s_owner_addr = shared_ptr_to_u32(s_owner_counts.iterator)

        tidx_u, _, _ = cute.arch.thread_idx()
        bidx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        tidx = Int32(tidx_u)
        bidx = Int64(bidx_u)
        gdim = Int64(gdim_u)
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)
        lane_lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)

        # Step 1: optional entry barrier before overwriting the active slot.
        if wait_for_prior_consumer != Int32(0):
            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )

        # Step 2: push this rank's local candidates for every CTA-assigned row
        # to all peers (remote peers first to overlap PCIe transit with local
        # staging writes).
        packs_per_row = Int64(self._topk // 4)
        row_packs = Int64(self._world_size) * packs_per_row
        candidate_plane_words = candidate_plane_elems
        rows_i64 = Int64(rows)

        row = bidx
        while row < rows_i64:
            src_row_pack_base = row * packs_per_row
            dst_row_pack_base = row * row_packs + Int64(self._rank) * packs_per_row
            pack = Int64(tidx)
            while pack < packs_per_row:
                src_word_off = (src_row_pack_base + pack) * Int64(4)
                i0, i1, i2, i3 = ld_global_v4_u32(
                    (local_indices + src_word_off).toint()
                )
                s0, s1, s2, s3 = ld_global_v4_u32((local_scores + src_word_off).toint())
                dst_word_off = (dst_row_pack_base + pack) * Int64(4)
                if cutlass.const_expr(self._world_size <= 4):
                    for step in cutlass.range_constexpr(1, self._world_size):
                        peer = (self._rank + step) % self._world_size
                        dst_idx = candidates[peer] + dst_word_off
                        dst_scr = dst_idx + candidate_plane_words
                        st_global_v4_u32(dst_idx.toint(), i0, i1, i2, i3)
                        st_global_v4_u32(dst_scr.toint(), s0, s1, s2, s3)
                else:
                    step_rt = Int32(1)
                    while step_rt < Int32(self._world_size):
                        peer_rt = (Int32(self._rank) + step_rt) % Int32(
                            self._world_size
                        )
                        peer_addr = Int64(candidate0.toint())
                        for p in cutlass.range_constexpr(1, self._world_size):
                            if peer_rt == Int32(p):
                                peer_addr = Int64(candidates[p].toint())
                        peer_ptr = cute.make_ptr(
                            Uint32,
                            peer_addr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        dst_idx_rt = peer_ptr + dst_word_off
                        dst_scr_rt = dst_idx_rt + candidate_plane_words
                        st_global_v4_u32(dst_idx_rt.toint(), i0, i1, i2, i3)
                        st_global_v4_u32(dst_scr_rt.toint(), s0, s1, s2, s3)
                        step_rt += Int32(1)
                self_dst_idx = candidates[self._rank] + dst_word_off
                self_dst_scr = self_dst_idx + candidate_plane_words
                st_global_v4_u32(self_dst_idx.toint(), i0, i1, i2, i3)
                st_global_v4_u32(self_dst_scr.toint(), s0, s1, s2, s3)
                pack += Int64(self._threads)
            row += gdim

        # Step 3: single mid barrier guaranteeing all world_size * topk
        # candidates for every CTA-owned row are visible in local staging L2.
        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=self._world_size,
            max_blocks=_MAX_BLOCKS,
        )

        # Step 4: bit-exact 4-pass 8-bit MSB radix top-k + optional L2G +
        # optional per-peer valid owner counts over CTA-assigned rows.
        self_cand_base = candidates[self._rank]
        self_scores_base = self_cand_base + candidate_plane_words
        width = Int32(self._world_size * self._topk)
        active_base = Int64(active.toint())
        out_base = Int64(out_indices.toint())
        owner_counts_base = Int64(out_owner_counts.toint())

        row = bidx
        while row < rows_i64:
            out_row_addr = out_base + row * Int64(self._topk) * Int64(4)
            owner_row_addr = owner_counts_base + row * Int64(self._world_size) * Int64(
                4
            )
            active_u32 = ld_global_nc_u8(active_base + row).to(Uint32)
            if active_u32 == Uint32(0):
                k_pad = tidx
                while k_pad < Int32(self._topk):
                    st_global_i32(out_row_addr + (Int64(k_pad) << Int64(2)), Int32(-1))
                    k_pad += Int32(self._threads)
                if cutlass.const_expr(self._emit_owner_counts):
                    if tidx < Int32(self._world_size):
                        st_global_i32(
                            owner_row_addr + (Int64(tidx) << Int64(2)),
                            Int32(0),
                        )
            else:
                row_in_base = row * Int64(self._world_size * self._topk)
                idx_row_addr = Int64((self_cand_base + row_in_base).toint())
                scr_row_addr = Int64((self_scores_base + row_in_base).toint())

                # Zero shared histogram, row counters, and optional owner counts.
                b_zero = tidx
                while b_zero < Int32(256):
                    st_shared_i32(s_hist_addr + (b_zero << Int32(2)), Int32(0))
                    b_zero += Int32(self._threads)
                if tidx < Int32(2):
                    st_shared_i32(s_meta_i32_addr + (tidx << Int32(2)), Int32(0))
                if cutlass.const_expr(self._emit_owner_counts):
                    if tidx < Int32(self._world_size):
                        st_shared_i32(s_owner_addr + (tidx << Int32(2)), Int32(0))
                cute.arch.sync_threads()

                # Pass 0: count valid/exceptional entries and accumulate MSB
                # (bits 31..24) histogram using L2-cached (.cg) loads to bypass
                # stale SM L1 lines for remote peer writes.
                local_valid = Int32(0)
                local_exc = Int32(0)
                col = tidx
                while col < width:
                    col_byte_off = Int64(col) << Int64(2)
                    id_c = ld_global_cg_i32(idx_row_addr + col_byte_off)
                    bits_u32 = Uint32(0xFF800000)
                    if cutlass.const_expr(self._convert_l2g):
                        if id_c >= Int32(0):
                            bits_u32 = ld_global_cg_u32(scr_row_addr + col_byte_off)
                    else:
                        bits_u32 = ld_global_cg_u32(scr_row_addr + col_byte_off)

                    valid_c = id_c >= Int32(0)
                    nonfinite_c = (bits_u32 & Uint32(0x7FFFFFFF)) >= Uint32(0x7F800000)
                    if valid_c:
                        local_valid += Int32(1)
                    if cutlass.const_expr(self._convert_l2g):
                        if valid_c & nonfinite_c:
                            local_exc += Int32(1)
                    else:
                        malformed_c = (id_c < Int32(0)) & (
                            (id_c != Int32(-1)) | (bits_u32 != Uint32(0xFF800000))
                        )
                        if (valid_c & nonfinite_c) | malformed_c:
                            local_exc += Int32(1)

                    key = _ordered_key_u32(bits_u32)
                    digit0 = Int32((key >> Uint32(24)) & Uint32(0xFF))
                    red_add_shared_i32(s_hist_addr + (digit0 << Int32(2)), Int32(1))
                    col += Int32(self._threads)

                # Warp-reduce valid/exceptional counts before updating shared
                # counters to minimize shared-atomic contention.
                for shift in cutlass.range_constexpr(5):
                    offset = 1 << shift
                    local_valid = local_valid + cute.arch.shuffle_sync_bfly(
                        local_valid, offset=offset
                    )
                    local_exc = local_exc + cute.arch.shuffle_sync_bfly(
                        local_exc, offset=offset
                    )
                if lane == Int32(0):
                    if local_valid != Int32(0):
                        red_add_shared_i32(s_meta_i32_addr, local_valid)
                    if local_exc != Int32(0):
                        red_add_shared_i32(s_meta_i32_addr + Int32(4), local_exc)
                cute.arch.sync_threads()

                total_valid = ld_shared_i32(s_meta_i32_addr)
                total_exc = ld_shared_i32(s_meta_i32_addr + Int32(4))

                if (total_valid <= Int32(self._topk)) & (total_exc == Int32(0)):
                    # Case 1: ordinary underfull row -> compact valid entries
                    # in strict ascending column order and pad trailing slots
                    # with -1.
                    emitted = Int32(0)
                    base = Int32(0)
                    while base < width:
                        col_c1 = base + tidx
                        in_bounds_c1 = col_c1 < width
                        id_c1 = Int32(-1)
                        if in_bounds_c1:
                            id_c1 = ld_global_cg_i32(
                                idx_row_addr + (Int64(col_c1) << Int64(2))
                            )
                        valid_c1 = in_bounds_c1 & (id_c1 >= Int32(0))
                        excl_c1, blk_tot_c1 = _cta_bool_prefix_sum(
                            valid_c1,
                            s_warp_scan_addr,
                            warp_id,
                            lane,
                            lane_lt_mask,
                            num_warps=self._warps,
                        )
                        dst_slot_c1 = emitted + excl_c1
                        if valid_c1 & (dst_slot_c1 < Int32(self._topk)):
                            out_id_c1 = _maybe_l2g_id(
                                id_c1,
                                col_c1,
                                group_records,
                                world_size=self._world_size,
                                local_topk=self._topk,
                                convert_l2g=self._convert_l2g,
                            )
                            st_global_i32(
                                out_row_addr + (Int64(dst_slot_c1) << Int64(2)),
                                out_id_c1,
                            )
                            if cutlass.const_expr(self._emit_owner_counts):
                                if out_id_c1 >= Int32(0):
                                    peer_c1 = col_c1 // Int32(self._topk)
                                    red_add_shared_i32(
                                        s_owner_addr + (peer_c1 << Int32(2)),
                                        Int32(1),
                                    )
                        emitted = emitted + blk_tot_c1
                        base += Int32(self._threads)

                    pad_k = emitted + tidx
                    while pad_k < Int32(self._topk):
                        st_global_i32(
                            out_row_addr + (Int64(pad_k) << Int64(2)),
                            Int32(-1),
                        )
                        pad_k += Int32(self._threads)
                    if cutlass.const_expr(self._emit_owner_counts):
                        cute.arch.sync_threads()
                        if tidx < Int32(self._world_size):
                            st_global_i32(
                                owner_row_addr + (Int64(tidx) << Int64(2)),
                                ld_shared_i32(s_owner_addr + (tidx << Int32(2))),
                            )
                else:
                    # Case 2: overfull or exceptional row -> 4-pass 8-bit MSB
                    # radix cutoff search with early exit once bin_count ==
                    # remaining. Width = world_size * topk > topk for all
                    # world_size >= 2.
                    prefix, remaining, resolved_shift = _radix_select_bin_warp0(
                        s_hist_addr,
                        s_meta_i32_addr,
                        s_meta_u32_addr,
                        warp_id,
                        lane,
                        Uint32(0),
                        Int32(self._topk),
                        Int32(24),
                    )

                    for p in cutlass.range_constexpr(1, 4):
                        shift_prefix = 32 - p * 8
                        shift_digit = 32 - (p + 1) * 8
                        if resolved_shift < Int32(0):
                            b_clr = tidx
                            while b_clr < Int32(256):
                                st_shared_i32(
                                    s_hist_addr + (b_clr << Int32(2)),
                                    Int32(0),
                                )
                                b_clr += Int32(self._threads)
                            cute.arch.sync_threads()

                            col_p = tidx
                            while col_p < width:
                                col_byte_p = Int64(col_p) << Int64(2)
                                bits_p = Uint32(0xFF800000)
                                if cutlass.const_expr(self._convert_l2g):
                                    id_p = ld_global_cg_i32(idx_row_addr + col_byte_p)
                                    if id_p >= Int32(0):
                                        bits_p = ld_global_cg_u32(
                                            scr_row_addr + col_byte_p
                                        )
                                else:
                                    bits_p = ld_global_cg_u32(scr_row_addr + col_byte_p)
                                key_p = _ordered_key_u32(bits_p)
                                if (key_p >> Uint32(shift_prefix)) == prefix:
                                    digit_p = Int32(
                                        (key_p >> Uint32(shift_digit)) & Uint32(0xFF)
                                    )
                                    red_add_shared_i32(
                                        s_hist_addr + (digit_p << Int32(2)),
                                        Int32(1),
                                    )
                                col_p += Int32(self._threads)
                            cute.arch.sync_threads()

                            (
                                prefix,
                                remaining,
                                resolved_shift,
                            ) = _radix_select_bin_warp0(
                                s_hist_addr,
                                s_meta_i32_addr,
                                s_meta_u32_addr,
                                warp_id,
                                lane,
                                prefix,
                                remaining,
                                Int32(shift_digit),
                            )

                    cutoff = prefix
                    needed_ties = remaining
                    if resolved_shift >= Int32(0):
                        cutoff = prefix << Uint32(resolved_shift)
                        needed_ties = Int32(self._topk)

                    # Final emit pass: select all keys > cutoff and the first
                    # needed_ties keys == cutoff in strict ascending column
                    # order.
                    emitted = Int32(0)
                    ties_seen = Int32(0)
                    base = Int32(0)
                    while base < width:
                        col_e = base + tidx
                        in_bounds_e = col_e < width
                        id_e = Int32(-1)
                        bits_e = Uint32(0xFF800000)
                        if in_bounds_e:
                            col_byte_e = Int64(col_e) << Int64(2)
                            id_e = ld_global_cg_i32(idx_row_addr + col_byte_e)
                            if cutlass.const_expr(self._convert_l2g):
                                if id_e >= Int32(0):
                                    bits_e = ld_global_cg_u32(scr_row_addr + col_byte_e)
                            else:
                                bits_e = ld_global_cg_u32(scr_row_addr + col_byte_e)
                        key_e = _ordered_key_u32(bits_e)
                        gt = in_bounds_e & (key_e > cutoff)
                        eq = in_bounds_e & (key_e == cutoff)

                        eq_excl, eq_tot = _cta_bool_prefix_sum(
                            eq,
                            s_warp_scan_addr,
                            warp_id,
                            lane,
                            lane_lt_mask,
                            num_warps=self._warps,
                        )
                        eq_self = Int32(0)
                        if eq:
                            eq_self = Int32(1)
                        tie_rank = ties_seen + eq_excl + eq_self
                        accepted = gt | (eq & (tie_rank <= needed_ties))

                        acc_excl, acc_tot = _cta_bool_prefix_sum(
                            accepted,
                            s_warp_scan_addr,
                            warp_id,
                            lane,
                            lane_lt_mask,
                            num_warps=self._warps,
                        )
                        dst_slot_e = emitted + acc_excl
                        if accepted & (dst_slot_e < Int32(self._topk)):
                            out_id_e = _maybe_l2g_id(
                                id_e,
                                col_e,
                                group_records,
                                world_size=self._world_size,
                                local_topk=self._topk,
                                convert_l2g=self._convert_l2g,
                            )
                            st_global_i32(
                                out_row_addr + (Int64(dst_slot_e) << Int64(2)),
                                out_id_e,
                            )
                            if cutlass.const_expr(self._emit_owner_counts):
                                if out_id_e >= Int32(0):
                                    peer_e = col_e // Int32(self._topk)
                                    red_add_shared_i32(
                                        s_owner_addr + (peer_e << Int32(2)),
                                        Int32(1),
                                    )
                        emitted = emitted + acc_tot
                        ties_seen = ties_seen + eq_tot
                        base += Int32(self._threads)

                    if cutlass.const_expr(self._emit_owner_counts):
                        cute.arch.sync_threads()
                        if tidx < Int32(self._world_size):
                            st_global_i32(
                                owner_row_addr + (Int64(tidx) << Int64(2)),
                                ld_shared_i32(s_owner_addr + (tidx << Int32(2))),
                            )

            # Ensure all threads finish shared-memory reads for this row before
            # the persistent loop begins zeroing shared memory for the next row.
            cute.arch.sync_threads()
            row += gdim


@program_cache
def _get_compiled_fused_topk_merge(
    world_size: int,
    rank: int,
    topk: int,
    threads: int,
    convert_l2g: bool,
    emit_owner_counts: bool = False,
    device_index: int = 0,
) -> Callable:
    """Compile and retain one fused replicated PCIe DCP top-k merge launcher."""
    launch = _FusedP2PTopKMergeLaunch(
        world_size=world_size,
        rank=rank,
        topk=topk,
        threads=threads,
        convert_l2g=convert_l2g,
        emit_owner_counts=emit_owner_counts,
    )
    key = (
        int(world_size),
        int(rank),
        int(topk),
        int(threads),
        bool(convert_l2g),
        bool(emit_owner_counts),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch,
        cache_key=key,
    )
    u32_ptr_16 = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=16)
    u32_ptr_4 = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_ptr_1 = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
    with cuda_device_context(device_index):
        raw = b12x_compile(
            launch,
            u32_ptr_16,
            u32_ptr_16,
            u8_ptr_1,
            u32_ptr_4,
            u32_ptr_4,
            *(u32_ptr_16 for _ in range(_MAX_PEERS)),
            *(u32_ptr_4 for _ in range(_MAX_PEERS)),
            1,
            16,
            1,
            1,
            0,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.dcp_topk.fused_merge",
                1,
                key,
                labels=(
                    "world_size",
                    "rank",
                    "topk",
                    "threads",
                    "convert_l2g",
                    "emit_owner_counts",
                ),
            ),
        )

    def run(
        local_indices_ptr: int,
        local_scores_ptr: int,
        active_ptr: int,
        out_indices_ptr: int,
        out_owner_counts_ptr: int | None,
        candidate_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        rows: int,
        group_records: int,
        candidate_plane_elems: int,
        blocks: int,
        wait_for_prior_consumer: bool,
    ) -> None:
        """Launch the compiled fused replicated top-k merge kernel."""
        if emit_owner_counts != (out_owner_counts_ptr is not None):
            raise ValueError(
                "owner_counts_out presence differs from compiled fused top-k mode"
            )
        if convert_l2g and not 1 <= int(group_records) <= 0x7FFF_FFFF:
            raise ValueError(
                f"group_records must be in [1, {0x7FFF_FFFF}] when convert_l2g=True, "
                f"got {group_records!r}"
            )
        candidates = _pad_ptrs(candidate_ptrs, world_size)
        signals = _pad_ptrs(signal_ptrs, world_size)
        with cuda_device_context(device_index):
            launch_stream = current_cuda_stream()
            require_min_compute_sms(
                int(blocks),
                device=device_index,
                stream=launch_stream,
                owner="PCIe dcp_topk.fused_merge",
            )
            raw(
                make_ptr(
                    Uint32,
                    int(local_indices_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint32,
                    int(local_scores_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8,
                    int(active_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=1,
                ),
                make_ptr(
                    Uint32,
                    int(out_indices_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32,
                    16 if out_owner_counts_ptr is None else int(out_owner_counts_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                *(
                    make_ptr(
                        Uint32,
                        ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    for ptr in candidates
                ),
                *(
                    make_ptr(
                        Uint32,
                        ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    )
                    for ptr in signals
                ),
                int(rows),
                int(group_records),
                int(candidate_plane_elems),
                int(blocks),
                int(bool(wait_for_prior_consumer)),
                launch_stream,
            )

    return attach_programs(run, raw)
