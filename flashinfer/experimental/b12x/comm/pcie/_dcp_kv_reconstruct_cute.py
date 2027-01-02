"""CuTe DSL Dynamic-``end_sp`` SM-P2P Active-KV / Index Page Reconstructor.

Persistent CuTe DSL kernel that reads device scalars ``start_sp`` and ``end_sp``
(CUDA-graph safe, zero ``cudaMemcpyAsync``, zero ``Node::Copy(Memory::Peer)``,
and zero transient staging allocations) and loops strictly over the active
superpages ``[start_sp, end_sp)``:

1. Reads rank-local physical pages ``cache[page_table[0, sp]]`` directly from
   ``Memory::Device`` (``KV_PAGES`` / ``INDEX_PAGES`` are never peer-mapped).
2. Issues coalesced 128-bit posted PCIe stores (``st.global.v4.u32``) into each
   remote peer's active ``Memory::Peer`` staging slot and directly uninterleaves
   the local rank's own ``group_bytes`` slices into caller ``dst``.
3. Synchronizes per-CTA across all ``world_size`` DCP peers via
   ``block_pair_barrier`` (system-scope ``fence.acq_rel.sys`` +
   ``st.release.sys`` / ``ld.acquire.sys`` + ``fence.acquire.sys``).
4. Reads received remote peers' chunks from local L2-coherent staging
   (``ld.global.cg.v4.u32``) and uninterleaves them directly into caller ``dst``
   matching AoS KV pages (``planar_index=False``) or MXFP4 planar SoA index
   pages (``[P * 64 B data | P * 4 B scales]``, ``planar_index=True``)
   bit-for-bit.

Staging protocol and barrier invariants:
- **Empty range (``active_sp <= 0``):** exits without executing any barrier.
- **Single-chunk full-slot staging (``0 < active_sp <= full_chunk_sp``, where
  ``full_chunk_sp = shard_capacity // local_page_bytes``):** transfers the
  entire active range in one full-slot chunk (``effective_chunk_sp = active_sp``,
  ``sub_slot_stride = 0``) using one entry ``block_pair_barrier`` and one mid
  ``block_pair_barrier`` (``2`` barriers total).
- **Double-buffered ping-pong staging (``active_sp > full_chunk_sp``,
  ``shard_capacity >= 2 * local_page_bytes``, and
  ``chunk_sp * local_page_bytes <= half_slot_bytes``):** splits each remote
  sender's ``shard_capacity`` slot into two 16-byte-aligned half-slots of
  ``sub_slot_stride = (shard_capacity // 2) & ~15`` bytes. Executes one
  pre-loop entry ``block_pair_barrier`` (ensuring every peer completed all
  chunks on any prior kernel invocation), then alternates
  ``sub_slot = 0, 1, 0, ...`` with only a mid ``block_pair_barrier`` per chunk
  (``1 + N`` barriers for ``N`` chunks). Iteration ``k >= 2`` writes sub-slot
  ``k & 1`` only after every peer completes iteration ``k - 1``'s mid barrier,
  which happens after every peer finishes reading sub-slot ``k & 1`` in
  iteration ``k - 2``.
- **Single-slot multi-chunk fallback (``active_sp > full_chunk_sp`` with
  ``sub_slot_stride == 0``):** when a staging slot fits fewer than two local
  pages (or ``chunk_sp`` exceeds one half-slot), executes an entry
  ``block_pair_barrier`` and a mid ``block_pair_barrier`` on every chunk
  iteration (``2 * N`` barriers for ``N`` chunks).
- **Per-call CTA grid (``grid_x``):** all ranks must pass identical ``grid_x``
  on each call so CTA ``bidx`` owns the same disjoint residue class of 16-byte
  vectors ``v == bidx * threads + tidx (mod grid_x * threads)`` in push and
  uninterleave stages. Serializing calls on a channel guarantees all CTAs of a
  prior call retire before any CTA of the next call reaches its entry barrier.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import (
    ld_global_cg_v4_u32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32_pure,
    st_global_u32,
    st_global_v4_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms
from b12x._lib.utils.pointers import make_ptr

from ._dcp_cute_common import block_pair_barrier, pad_ptrs


_MAX_BLOCKS = 192
_MAX_PEERS = 16


@cute.jit
def _planar_index_in_page_coords(
    in_page_vec16: Int64,
    data_page_vec16: Int64,
    data_group_vec16: Int64,
    scale_group_vec16: Int64,
) -> tuple[Int64, Int64, Int64]:
    """Decode an in-page vec16 offset into ``(cycle, plane_in_grp, grp_stride)``."""
    cycle = Int64(0)
    plane_in_grp = Int64(0)
    grp_stride = Int64(0)
    if in_page_vec16 < data_page_vec16:
        cycle = in_page_vec16 // data_group_vec16
        in_grp = in_page_vec16 - cycle * data_group_vec16
        plane_in_grp = in_grp
        grp_stride = data_group_vec16
    else:
        scale_vec16 = in_page_vec16 - data_page_vec16
        cycle = scale_vec16 // scale_group_vec16
        in_grp = scale_vec16 - cycle * scale_group_vec16
        plane_in_grp = data_page_vec16 + in_grp
        grp_stride = scale_group_vec16
    return cycle, plane_in_grp, grp_stride


@cute.jit
def _planar_index_dst_vec16(
    sp_out_base: Int64,
    global_group: Int64,
    cycles_per_superpage: Int64,
    local_page_vec16: Int64,
    grp_stride: Int64,
    plane_in_grp: Int64,
) -> Int64:
    """Map ``(sp_out_base, global_group)`` to its planar SoA destination vec16 index."""
    out_page_off = global_group // cycles_per_superpage
    out_grp = global_group - out_page_off * cycles_per_superpage
    out_page = sp_out_base + out_page_off
    return out_page * local_page_vec16 + out_grp * grp_stride + plane_in_grp


@cute.jit
def _store_fp8_planar_vec16(
    dst_base: Int64,
    sp_out_base: Int64,
    in_page_vec16: Int64,
    owner: Int64,
    world_size: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
) -> None:
    """Uninterleave one 16 B vector of a 64-record FP8 planar index page (8192 B keys + 256 B scales)."""
    if in_page_vec16 < Int64(512):
        rec = in_page_vec16 >> Int64(3)
        in_rec = in_page_vec16 & Int64(7)
        g_rec = rec * world_size + owner
        out_page = sp_out_base + (g_rec >> Int64(6))
        out_slot = g_rec & Int64(63)
        dst_vec16 = out_page * Int64(528) + (out_slot << Int64(3)) + in_rec
        st_global_v4_u32(dst_base + (dst_vec16 << Int64(4)), v0, v1, v2, v3)
    else:
        base_rec = (in_page_vec16 - Int64(512)) << Int64(2)
        vals = (v0, v1, v2, v3)
        for k in cutlass.range_constexpr(4):
            g_rec = (base_rec + Int64(k)) * world_size + owner
            out_page = sp_out_base + (g_rec >> Int64(6))
            out_slot = g_rec & Int64(63)
            scale_addr = (
                dst_base + out_page * Int64(8448) + Int64(8192) + (out_slot << Int64(2))
            )
            st_global_u32(scale_addr, vals[k])


class _DCPKVReconstructLaunch:
    """CuTe DSL dynamic-``(start_sp, end_sp)`` SM-P2P DCP page reconstructor."""

    def __init__(
        self,
        world_size: int,
        rank: int,
        threads: int = 256,
        bounds_i64: bool = False,
        planar_index: bool | int = False,
    ) -> None:
        if world_size < 2 or world_size > _MAX_PEERS:
            raise ValueError(
                f"world_size must be in [2, {_MAX_PEERS}], got {world_size}"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world_size {world_size}")
        if threads < 32 or threads > 512 or threads % 32 != 0:
            raise ValueError(
                f"threads must be a multiple of 32 in [32, 512], got {threads}"
            )
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._threads = int(threads)
        self._bounds_i64 = bool(bounds_i64)
        if not isinstance(planar_index, (bool, int)):
            raise TypeError(
                f"planar_index must be a bool or int in (0, 1, 2), got {type(planar_index).__name__}"
            )
        planar_mode = int(planar_index)
        if planar_mode not in (0, 1, 2):
            raise ValueError(f"planar_index must be in (0, 1, 2), got {planar_index!r}")
        self._planar_mode = planar_mode
        self._planar_index = self._planar_mode == 1

    @cute.jit
    def __call__(
        self,
        cache: cute.Pointer,
        page_table: cute.Pointer,
        dst: cute.Pointer,
        start_sp: cute.Pointer,
        end_sp: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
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
        max_superpages: Int64,
        num_pages: Int64,
        local_page_bytes: Int64,
        group_bytes: Int64,
        cycles_per_superpage: Int64,
        chunk_sp: Int64,
        shard_capacity: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            cache,
            page_table,
            dst,
            start_sp,
            end_sp,
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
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
            max_superpages,
            num_pages,
            local_page_bytes,
            group_bytes,
            cycles_per_superpage,
            chunk_sp,
            shard_capacity,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        cache: cute.Pointer,
        page_table: cute.Pointer,
        dst: cute.Pointer,
        start_sp: cute.Pointer,
        end_sp: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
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
        max_superpages: Int64,
        num_pages: Int64,
        local_page_bytes: Int64,
        group_bytes: Int64,
        cycles_per_superpage: Int64,
        chunk_sp: Int64,
        shard_capacity: Int64,
    ) -> None:
        stagings = (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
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

        # Read rank-invariant device scalar superpage bounds [s0, e0).
        if cutlass.const_expr(self._bounds_i64):
            s0 = Int64(cute.arch.load(start_sp, Int64))
            e0 = Int64(cute.arch.load(end_sp, Int64))
        else:
            s0 = Int64(cute.arch.load(start_sp, Int32))
            e0 = Int64(cute.arch.load(end_sp, Int32))

        if s0 < Int64(0):
            s0 = Int64(0)
        if s0 > max_superpages:
            s0 = max_superpages
        if e0 < Int64(0):
            e0 = Int64(0)
        if e0 > max_superpages:
            e0 = max_superpages
        active_sp = e0 - s0

        tidx_u, _, _ = cute.arch.thread_idx()
        bidx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        tidx = Int64(tidx_u)
        bidx = Int64(bidx_u)
        gdim = Int64(gdim_u)

        vec_start = bidx * Int64(self._threads) + tidx
        vec_stride = gdim * Int64(self._threads)
        local_page_vec16 = local_page_bytes >> Int64(4)
        group_vec16 = group_bytes >> Int64(4)

        # MXFP4 planar SoA per-page geometry: 68 B/rec = 64 B data + 4 B scale.
        # Host launch guarantees local_page_bytes % 68 == 0,
        # local_recs % cycles_per_superpage == 0, and 16 B alignment of both
        # planes and per-cycle groups, so local_page_vec16 % 17 == 0 and both
        # divisions below are exact.
        data_page_vec16 = Int64(0)
        data_group_vec16 = Int64(0)
        scale_group_vec16 = Int64(0)
        if cutlass.const_expr(self._planar_index):
            scale_page_vec16 = local_page_vec16 // Int64(17)
            data_page_vec16 = scale_page_vec16 * Int64(16)
            data_group_vec16 = data_page_vec16 // cycles_per_superpage
            scale_group_vec16 = (
                local_page_vec16 - data_page_vec16
            ) // cycles_per_superpage

        cache_base = Int64(cache.toint())
        page_table_base = Int64(page_table.toint())
        dst_base = Int64(dst.toint())
        my_stage_base = Int64(stagings[self._rank].toint())

        # Select single-chunk full-slot transfer whenever the entire active
        # window fits inside shard_capacity (2 barriers total). For larger
        # windows, split each remote sender's shard_capacity into two
        # 16-byte-aligned half-slots for double-buffered ping-pong staging
        # (1 + N barriers) when at least two local pages fit and chunk_sp fits
        # within one half-slot; otherwise fall back to single-slot chunking
        # (2 * N barriers).
        full_chunk_sp = shard_capacity // local_page_bytes
        half_slot_bytes = (shard_capacity >> Int64(5)) << Int64(4)
        effective_chunk_sp = chunk_sp
        sub_slot_stride = Int64(0)
        if active_sp > Int64(0):
            if active_sp <= full_chunk_sp:
                effective_chunk_sp = active_sp
                sub_slot_stride = Int64(0)
            elif shard_capacity >= local_page_bytes * Int64(2):
                if chunk_sp * local_page_bytes <= half_slot_bytes:
                    sub_slot_stride = half_slot_bytes

        # Fast exit when active_sp <= 0: skip all barriers without an early
        # return statement (CuTe DSL kernel body must have a single exit).
        if active_sp > Int64(0):
            if sub_slot_stride > Int64(0):
                # Pre-loop entry barrier: guarantees every peer completed all
                # chunks on both sub-slots 0 and 1 of any prior kernel call
                # before this call writes sub-slot 0 or sub-slot 1.
                block_pair_barrier(
                    signals,
                    self_signal=signals[self._rank],
                    rank=self._rank,
                    world_size=self._world_size,
                    max_blocks=_MAX_BLOCKS,
                    nanosleep_ns=1000,
                )

            sub_slot = Int32(0)
            base = Int64(0)
            while base < active_sp:
                rem_sp = active_sp - base
                cur_sp = effective_chunk_sp if rem_sp > effective_chunk_sp else rem_sp
                sp_base = s0 + base
                chunk_vec16 = cur_sp * local_page_vec16
                slot_byte_off = Int64(sub_slot) * sub_slot_stride

                if sub_slot_stride == Int64(0):
                    # Single-slot entry barrier: ensure every peer's matching CTA
                    # finished reading its staging slot from the prior chunk (or
                    # prior kernel call) before we overwrite peer staging.
                    block_pair_barrier(
                        signals,
                        self_signal=signals[self._rank],
                        rank=self._rank,
                        world_size=self._world_size,
                        max_blocks=_MAX_BLOCKS,
                        nanosleep_ns=1000,
                    )

                # Stage 1: read rank-local physical pages via page_table[0, sp],
                # push packed 16-byte vectors via posted PCIe stores into every
                # remote peer's active staging sub-slot, and directly
                # uninterleave our own rank's slices into dst.
                vec_idx = vec_start
                while vec_idx < chunk_vec16:
                    sp_off = vec_idx // local_page_vec16
                    in_page_vec16 = vec_idx - sp_off * local_page_vec16
                    sp = sp_base + sp_off

                    phys = Int32(ld_global_nc_u32(page_table_base + (sp << Int64(2))))
                    v0 = Uint32(0)
                    v1 = Uint32(0)
                    v2 = Uint32(0)
                    v3 = Uint32(0)
                    if phys >= Int32(0):
                        phys_i64 = Int64(phys)
                        if phys_i64 < num_pages:
                            src_addr = (
                                cache_base
                                + phys_i64 * local_page_bytes
                                + (in_page_vec16 << Int64(4))
                            )
                            v0, v1, v2, v3 = ld_global_nc_v4_u32_pure(src_addr)

                    stage_byte_off = slot_byte_off + (vec_idx << Int64(4))
                    if cutlass.const_expr(self._world_size <= 4):
                        for step in cutlass.range_constexpr(1, self._world_size):
                            peer = (self._rank + step) % self._world_size
                            remote_slot = (
                                self._rank if self._rank < peer else (self._rank - 1)
                            )
                            remote_base = (
                                Int64(stagings[peer].toint())
                                + Int64(remote_slot) * shard_capacity
                            )
                            st_global_v4_u32(
                                remote_base + stage_byte_off, v0, v1, v2, v3
                            )
                    else:
                        step_rt = Int32(1)
                        while step_rt < Int32(self._world_size):
                            peer_rt = (Int32(self._rank) + step_rt) % Int32(
                                self._world_size
                            )
                            peer_stage_ptr = Int64(stagings[0].toint())
                            for p in cutlass.range_constexpr(1, self._world_size):
                                if peer_rt == Int32(p):
                                    peer_stage_ptr = Int64(stagings[p].toint())
                            remote_slot = (
                                Int32(self._rank)
                                if Int32(self._rank) < peer_rt
                                else Int32(self._rank - 1)
                            )
                            remote_base = (
                                peer_stage_ptr + Int64(remote_slot) * shard_capacity
                            )
                            st_global_v4_u32(
                                remote_base + stage_byte_off, v0, v1, v2, v3
                            )
                            step_rt += Int32(1)

                    if cutlass.const_expr(self._planar_mode == 2):
                        _store_fp8_planar_vec16(
                            dst_base,
                            sp * Int64(self._world_size),
                            in_page_vec16,
                            Int64(self._rank),
                            Int64(self._world_size),
                            v0,
                            v1,
                            v2,
                            v3,
                        )
                    elif cutlass.const_expr(self._planar_index):
                        cycle, plane_in_grp, grp_stride = _planar_index_in_page_coords(
                            in_page_vec16,
                            data_page_vec16,
                            data_group_vec16,
                            scale_group_vec16,
                        )
                        global_group = cycle * Int64(self._world_size) + Int64(
                            self._rank
                        )
                        own_dst_vec16 = _planar_index_dst_vec16(
                            sp * Int64(self._world_size),
                            global_group,
                            cycles_per_superpage,
                            local_page_vec16,
                            grp_stride,
                            plane_in_grp,
                        )
                        st_global_v4_u32(
                            dst_base + (own_dst_vec16 << Int64(4)),
                            v0,
                            v1,
                            v2,
                            v3,
                        )
                    else:
                        cycle = in_page_vec16 // group_vec16
                        in_group_vec16 = in_page_vec16 - cycle * group_vec16
                        own_dst_vec16 = (
                            (
                                (sp * cycles_per_superpage + cycle)
                                * Int64(self._world_size)
                            )
                            + Int64(self._rank)
                        ) * group_vec16 + in_group_vec16
                        st_global_v4_u32(
                            dst_base + (own_dst_vec16 << Int64(4)),
                            v0,
                            v1,
                            v2,
                            v3,
                        )
                    vec_idx += vec_stride

                # Mid barrier: flush all posted PCIe writes to system scope and
                # acquire remote peers' writes into our local staging sub-slot.
                # Under ping-pong staging, completing iteration k - 1's mid
                # barrier also proves every peer completed reading sub-slot
                # (k & 1) from iteration k - 2 before iteration k reuses it.
                block_pair_barrier(
                    signals,
                    self_signal=signals[self._rank],
                    rank=self._rank,
                    world_size=self._world_size,
                    max_blocks=_MAX_BLOCKS,
                    nanosleep_ns=1000,
                )

                # Stage 2: read every remote peer's received chunk from local
                # L2-coherent staging (ld.global.cg bypasses L1) and uninterleave
                # directly into dst.
                vec_idx = vec_start
                while vec_idx < chunk_vec16:
                    sp_off = vec_idx // local_page_vec16
                    in_page_vec16 = vec_idx - sp_off * local_page_vec16
                    sp = sp_base + sp_off
                    stage_byte_off = slot_byte_off + (vec_idx << Int64(4))

                    if cutlass.const_expr(self._planar_mode == 2):
                        sp_out_base = sp * Int64(self._world_size)
                        step_rt = Int32(1)
                        while step_rt < Int32(self._world_size):
                            peer_rt = (Int32(self._rank) + step_rt) % Int32(
                                self._world_size
                            )
                            local_slot = (
                                peer_rt
                                if peer_rt < Int32(self._rank)
                                else (peer_rt - Int32(1))
                            )
                            peer_stage_base = (
                                my_stage_base + Int64(local_slot) * shard_capacity
                            )
                            v0, v1, v2, v3 = ld_global_cg_v4_u32(
                                peer_stage_base + stage_byte_off
                            )
                            _store_fp8_planar_vec16(
                                dst_base,
                                sp_out_base,
                                in_page_vec16,
                                Int64(peer_rt),
                                Int64(self._world_size),
                                v0,
                                v1,
                                v2,
                                v3,
                            )
                            step_rt += Int32(1)
                    elif cutlass.const_expr(self._planar_index):
                        cycle, plane_in_grp, grp_stride = _planar_index_in_page_coords(
                            in_page_vec16,
                            data_page_vec16,
                            data_group_vec16,
                            scale_group_vec16,
                        )
                        cycle_ws = cycle * Int64(self._world_size)
                        sp_out_base = sp * Int64(self._world_size)

                        if cutlass.const_expr(self._world_size <= 4):
                            for step in cutlass.range_constexpr(1, self._world_size):
                                peer = (self._rank + step) % self._world_size
                                local_slot = peer if peer < self._rank else (peer - 1)
                                peer_stage_base = (
                                    my_stage_base + Int64(local_slot) * shard_capacity
                                )
                                v0, v1, v2, v3 = ld_global_cg_v4_u32(
                                    peer_stage_base + stage_byte_off
                                )
                                peer_dst_vec16 = _planar_index_dst_vec16(
                                    sp_out_base,
                                    cycle_ws + Int64(peer),
                                    cycles_per_superpage,
                                    local_page_vec16,
                                    grp_stride,
                                    plane_in_grp,
                                )
                                st_global_v4_u32(
                                    dst_base + (peer_dst_vec16 << Int64(4)),
                                    v0,
                                    v1,
                                    v2,
                                    v3,
                                )
                        else:
                            step_rt = Int32(1)
                            while step_rt < Int32(self._world_size):
                                peer_rt = (Int32(self._rank) + step_rt) % Int32(
                                    self._world_size
                                )
                                local_slot = (
                                    peer_rt
                                    if peer_rt < Int32(self._rank)
                                    else (peer_rt - Int32(1))
                                )
                                peer_stage_base = (
                                    my_stage_base + Int64(local_slot) * shard_capacity
                                )
                                v0, v1, v2, v3 = ld_global_cg_v4_u32(
                                    peer_stage_base + stage_byte_off
                                )
                                peer_dst_vec16 = _planar_index_dst_vec16(
                                    sp_out_base,
                                    cycle_ws + Int64(peer_rt),
                                    cycles_per_superpage,
                                    local_page_vec16,
                                    grp_stride,
                                    plane_in_grp,
                                )
                                st_global_v4_u32(
                                    dst_base + (peer_dst_vec16 << Int64(4)),
                                    v0,
                                    v1,
                                    v2,
                                    v3,
                                )
                                step_rt += Int32(1)
                    else:
                        cycle = in_page_vec16 // group_vec16
                        in_group_vec16 = in_page_vec16 - cycle * group_vec16
                        dst_cycle_base = (sp * cycles_per_superpage + cycle) * Int64(
                            self._world_size
                        )

                        if cutlass.const_expr(self._world_size <= 4):
                            for step in cutlass.range_constexpr(1, self._world_size):
                                peer = (self._rank + step) % self._world_size
                                local_slot = peer if peer < self._rank else (peer - 1)
                                peer_stage_base = (
                                    my_stage_base + Int64(local_slot) * shard_capacity
                                )
                                v0, v1, v2, v3 = ld_global_cg_v4_u32(
                                    peer_stage_base + stage_byte_off
                                )
                                peer_dst_vec16 = (
                                    dst_cycle_base + Int64(peer)
                                ) * group_vec16 + in_group_vec16
                                st_global_v4_u32(
                                    dst_base + (peer_dst_vec16 << Int64(4)),
                                    v0,
                                    v1,
                                    v2,
                                    v3,
                                )
                        else:
                            step_rt = Int32(1)
                            while step_rt < Int32(self._world_size):
                                peer_rt = (Int32(self._rank) + step_rt) % Int32(
                                    self._world_size
                                )
                                local_slot = (
                                    peer_rt
                                    if peer_rt < Int32(self._rank)
                                    else (peer_rt - Int32(1))
                                )
                                peer_stage_base = (
                                    my_stage_base + Int64(local_slot) * shard_capacity
                                )
                                v0, v1, v2, v3 = ld_global_cg_v4_u32(
                                    peer_stage_base + stage_byte_off
                                )
                                peer_dst_vec16 = (
                                    dst_cycle_base + Int64(peer_rt)
                                ) * group_vec16 + in_group_vec16
                                st_global_v4_u32(
                                    dst_base + (peer_dst_vec16 << Int64(4)),
                                    v0,
                                    v1,
                                    v2,
                                    v3,
                                )
                                step_rt += Int32(1)
                    vec_idx += vec_stride

                sub_slot = sub_slot ^ Int32(1)
                base += cur_sp


@program_cache
def _get_compiled_dcp_kv_reconstruct(
    world_size: int,
    rank: int,
    threads: int = 256,
    bounds_i64: bool = False,
    planar_index: bool | int = False,
    device_index: int = 0,
) -> Callable:
    """Compile and retain one dynamic-``end_sp`` DCP KV reconstruct launcher."""
    del device_index  # keep device-local program handles distinct in @program_cache
    planar_mode = int(planar_index)
    launch = _DCPKVReconstructLaunch(
        world_size=world_size,
        rank=rank,
        threads=threads,
        bounds_i64=bounds_i64,
        planar_index=planar_mode,
    )
    key = (
        int(world_size),
        int(rank),
        int(threads),
        bool(bounds_i64),
        planar_mode,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch,
        cache_key=key,
    )
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    i32_ptr = make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    bounds_dtype = Int64 if bounds_i64 else Int32
    bounds_align = 8 if bounds_i64 else 4
    bounds_ptr = make_ptr(
        bounds_dtype, 16, cute.AddressSpace.gmem, assumed_align=bounds_align
    )
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    sample_page_bytes = (
        8448 if planar_mode == 2 else (8704 if planar_mode == 1 else 18432)
    )
    sample_group_bytes = (
        132 if planar_mode == 2 else (1088 if planar_mode == 1 else 2304)
    )
    sample_cycles = 64 if planar_mode == 2 else 8
    raw = b12x_compile(
        launch,
        u8_ptr,
        i32_ptr,
        u8_ptr,
        bounds_ptr,
        bounds_ptr,
        *(u8_ptr for _ in range(_MAX_PEERS)),
        *(u32_ptr for _ in range(_MAX_PEERS)),
        1,
        1,
        sample_page_bytes,
        sample_group_bytes,
        sample_cycles,
        1,
        8 << 20,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.dcp_kv_reconstruct",
            3,
            key,
            labels=("world_size", "rank", "threads", "bounds_i64", "planar_index"),
        ),
    )

    def run(
        cache_ptr: int,
        page_table_ptr: int,
        dst_ptr: int,
        start_sp_ptr: int,
        end_sp_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        *,
        max_superpages: int,
        num_pages: int,
        local_page_bytes: int,
        group_bytes: int,
        cycles_per_superpage: int,
        chunk_sp: int,
        shard_capacity: int,
        blocks: int,
    ) -> None:
        stagings = pad_ptrs(staging_ptrs, world_size, max_peers=_MAX_PEERS)
        signals = pad_ptrs(signal_ptrs, world_size, max_peers=_MAX_PEERS)
        launch_stream = current_cuda_stream()
        require_min_compute_sms(
            int(blocks),
            stream=launch_stream,
            owner="PCIe dcp_kv_reconstruct",
        )
        raw(
            make_ptr(Uint8, int(cache_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                Int32, int(page_table_ptr), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(Uint8, int(dst_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(
                bounds_dtype,
                int(start_sp_ptr),
                cute.AddressSpace.gmem,
                assumed_align=bounds_align,
            ),
            make_ptr(
                bounds_dtype,
                int(end_sp_ptr),
                cute.AddressSpace.gmem,
                assumed_align=bounds_align,
            ),
            *(
                make_ptr(Uint8, ptr, cute.AddressSpace.gmem, assumed_align=16)
                for ptr in stagings
            ),
            *(
                make_ptr(Uint32, ptr, cute.AddressSpace.gmem, assumed_align=4)
                for ptr in signals
            ),
            int(max_superpages),
            int(num_pages),
            int(local_page_bytes),
            int(group_bytes),
            int(cycles_per_superpage),
            int(chunk_sp),
            int(shard_capacity),
            int(blocks),
            launch_stream,
        )

    return attach_programs(run, raw)


__all__ = [
    "_MAX_BLOCKS",
    "_MAX_PEERS",
    "_M5_LOCAL_PAGE_BYTES",
    "_DCPKVReconstructLaunch",
    "_DCPKVReconstructM5Launch",
    "_get_compiled_dcp_kv_reconstruct",
    "_get_compiled_dcp_kv_reconstruct_m5",
]

from ._dcp_kv_reconstruct_m5_cute import (  # noqa: E402, F401
    _M5_LOCAL_PAGE_BYTES,
    _DCPKVReconstructM5Launch,
    _get_compiled_dcp_kv_reconstruct_m5,
)
