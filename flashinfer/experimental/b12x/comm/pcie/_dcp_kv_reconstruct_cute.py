"""CuTe DSL Dynamic-``end_sp`` SM-P2P Active-KV / Index Page Reconstructor.

Replaces the fixed-``max_superpages`` ``pack -> all_gather_to_dst -> uninterleave``
pipeline with a single persistent CuTe DSL kernel that reads device scalars
``start_sp`` and ``end_sp`` (100% CUDA-graph safe, zero ``cudaMemcpyAsync`` /
zero ``Node::Copy(Memory::Peer)`` / zero transient staging allocations) and loops
strictly over the active superpages ``[start_sp, end_sp)`` in chunks of
``chunk_sp = shard_capacity // local_page_bytes``:

1. Reads rank-local physical pages ``cache[page_table[0, sp]]`` directly from
   ``Memory::Device`` (``KV_PAGES`` / ``INDEX_PAGES`` are never peer-mapped).
2. Issues coalesced 128-bit posted PCIe stores (``st.global.v4.u32``) into each
   remote peer's ``Memory::Peer`` staging slot and directly uninterleaves the
   local rank's own ``group_bytes`` slices into caller ``dst``.
3. Synchronizes per-CTA across all ``world_size`` DCP peers via
   ``block_pair_barrier`` (system-scope ``fence.acq_rel.sys`` +
   ``st.release.sys`` / ``ld.acquire.sys`` + ``fence.acquire.sys``).
4. Reads received remote peers' chunks from local L2-coherent staging
   (``ld.global.cg.v4.u32``) and uninterleaves them directly into caller ``dst``
   matching ``_dcp_uninterleave_pages_kernel`` (AoS, ``planar_index=False``) or
   ``_dcp_uninterleave_index_pages_kernel`` (MXFP4 planar SoA per page
   ``[P * 64 B data | P * 4 B scales]``, ``planar_index=True``) bit-for-bit.

Because every call on a channel launches the same fixed, rank-invariant CTA
count ``grid_x`` and CTA ``bidx`` owns the exact same disjoint residue class of
16-byte vectors ``v == bidx * threads + tidx (mod grid_x * threads)`` in both
Phase 1 (push) and Phase 2 (uninterleave), calling an entry ``block_pair_barrier``
and mid ``block_pair_barrier`` on every chunk iteration makes arbitrary
multi-chunk loops (up to 1M context) and back-to-back CUDA graph replays 100%
race-free using a single symmetric ``Memory::Peer`` staging slab.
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


class _DCPKVReconstructLaunch:
    """CuTe DSL dynamic-``(start_sp, end_sp)`` SM-P2P DCP page reconstructor."""

    def __init__(
        self,
        world_size: int,
        rank: int,
        threads: int = 256,
        bounds_i64: bool = False,
        planar_index: bool = False,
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
        self._planar_index = bool(planar_index)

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

        base = Int64(0)
        while base < active_sp:
            rem_sp = active_sp - base
            cur_sp = chunk_sp if rem_sp > chunk_sp else rem_sp
            sp_base = s0 + base
            chunk_vec16 = cur_sp * local_page_vec16

            # Entry barrier: ensure every peer's matching CTA finished reading
            # its staging slot from the prior chunk (or prior kernel call)
            # before we overwrite peer staging.
            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )

            # Phase 1: read rank-local physical pages via page_table[0, sp],
            # push packed 16-byte vectors via posted PCIe stores into every
            # remote peer's staging slot, and directly uninterleave our own
            # rank's slices into dst.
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

                stage_byte_off = vec_idx << Int64(4)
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
                        st_global_v4_u32(remote_base + stage_byte_off, v0, v1, v2, v3)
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
                        st_global_v4_u32(remote_base + stage_byte_off, v0, v1, v2, v3)
                        step_rt += Int32(1)

                if cutlass.const_expr(self._planar_index):
                    cycle, plane_in_grp, grp_stride = _planar_index_in_page_coords(
                        in_page_vec16,
                        data_page_vec16,
                        data_group_vec16,
                        scale_group_vec16,
                    )
                    global_group = cycle * Int64(self._world_size) + Int64(self._rank)
                    own_dst_vec16 = _planar_index_dst_vec16(
                        sp * Int64(self._world_size),
                        global_group,
                        cycles_per_superpage,
                        local_page_vec16,
                        grp_stride,
                        plane_in_grp,
                    )
                else:
                    cycle = in_page_vec16 // group_vec16
                    in_group_vec16 = in_page_vec16 - cycle * group_vec16
                    own_dst_vec16 = (
                        ((sp * cycles_per_superpage + cycle) * Int64(self._world_size))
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
            # acquire remote peers' writes into our local staging slab.
            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )

            # Phase 2: read every remote peer's received chunk from local
            # L2-coherent staging (ld.global.cg bypasses L1) and uninterleave
            # directly into dst.
            vec_idx = vec_start
            while vec_idx < chunk_vec16:
                sp_off = vec_idx // local_page_vec16
                in_page_vec16 = vec_idx - sp_off * local_page_vec16
                sp = sp_base + sp_off
                stage_byte_off = vec_idx << Int64(4)

                if cutlass.const_expr(self._planar_index):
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

            base += cur_sp


@program_cache
def _get_compiled_dcp_kv_reconstruct(
    world_size: int,
    rank: int,
    threads: int = 256,
    bounds_i64: bool = False,
    planar_index: bool = False,
    device_index: int = 0,
) -> Callable:
    """Compile and retain one dynamic-``end_sp`` DCP KV reconstruct launcher."""
    del device_index  # keep device-local program handles distinct in @program_cache
    launch = _DCPKVReconstructLaunch(
        world_size=world_size,
        rank=rank,
        threads=threads,
        bounds_i64=bounds_i64,
        planar_index=planar_index,
    )
    key = (
        int(world_size),
        int(rank),
        int(threads),
        bool(bounds_i64),
        bool(planar_index),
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
    sample_page_bytes = 8704 if planar_index else 18432
    sample_group_bytes = 1088 if planar_index else 2304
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
        8,
        1,
        8 << 20,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.dcp_kv_reconstruct",
            2,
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


_M5_KEY_VEC16 = 1024        # 16,384 B (64 * 256 B FP8)
_M5_VAL_VEC16 = 1024        # 16,384 B (64 * 256 B FP8)
_M5_KS_VEC16 = 32           #    512 B (64 * 8 B FP32 block-128 scales)
_M5_VS_VEC16 = 32           #    512 B (64 * 8 B FP32 block-128 scales)
_M5_IDX_VEC16 = 528         #  8,448 B (64 * 128 B FP8 + 64 * 4 B FP32 scales planar 32:1)
_M5_TOTAL_VEC16 = 2640      # 42,240 B/local 64-tok page
_M5_LOCAL_PAGE_BYTES = _M5_TOTAL_VEC16 * 16


@cute.jit
def _m5_dst_byte_addr(
    in_p: Int64,
    sp: Int64,
    rank_id: Int64,
    world_size: Int64,
    d_key_base: Int64,
    d_val_base: Int64,
    d_ks_base: Int64,
    d_vs_base: Int64,
    d_idx_base: Int64,
) -> Int64:
    """Map fused Mistral-5 5-plane in-page vec16 offset to its uninterleaved destination address."""
    addr = Int64(0)
    if in_p < Int64(1024):
        cycle = in_p >> Int64(8)
        in_g = in_p & Int64(255)
        dst_v = (((sp << Int64(2)) + cycle) * world_size + rank_id) * Int64(256) + in_g
        addr = d_key_base + (dst_v << Int64(4))
    elif in_p < Int64(2048):
        rel = in_p - Int64(1024)
        cycle = rel >> Int64(8)
        in_g = rel & Int64(255)
        dst_v = (((sp << Int64(2)) + cycle) * world_size + rank_id) * Int64(256) + in_g
        addr = d_val_base + (dst_v << Int64(4))
    elif in_p < Int64(2080):
        rel = in_p - Int64(2048)
        cycle = rel >> Int64(3)
        in_g = rel & Int64(7)
        dst_v = (((sp << Int64(2)) + cycle) * world_size + rank_id) * Int64(8) + in_g
        addr = d_ks_base + (dst_v << Int64(4))
    elif in_p < Int64(2112):
        rel = in_p - Int64(2080)
        cycle = rel >> Int64(3)
        in_g = rel & Int64(7)
        dst_v = (((sp << Int64(2)) + cycle) * world_size + rank_id) * Int64(8) + in_g
        addr = d_vs_base + (dst_v << Int64(4))
    else:
        rel = in_p - Int64(2112)
        if rel < Int64(512):
            cycle = rel >> Int64(7)
            in_g = rel & Int64(127)
            global_group = cycle * world_size + rank_id
            out_page = sp * world_size + (global_group >> Int64(2))
            out_grp = global_group & Int64(3)
            dst_v = out_page * Int64(528) + (out_grp << Int64(7)) + in_g
            addr = d_idx_base + (dst_v << Int64(4))
        else:
            srel = rel - Int64(512)
            cycle = srel >> Int64(2)
            in_g = srel & Int64(3)
            global_group = cycle * world_size + rank_id
            out_page = sp * world_size + (global_group >> Int64(2))
            out_grp = global_group & Int64(3)
            dst_v = out_page * Int64(528) + Int64(512) + (out_grp << Int64(2)) + in_g
            addr = d_idx_base + (dst_v << Int64(4))
    return addr


class _DCPKVReconstructM5Launch:
    """Single-launch 5-plane CuTe DSL SM-P2P DCP reconstructor for Mistral 5 FP8-block128 KV + FP8 planar index."""

    def __init__(
        self,
        world_size: int,
        rank: int,
        threads: int = 256,
        bounds_i64: bool = False,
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

    @cute.jit
    def __call__(
        self,
        c_key: cute.Pointer,
        c_val: cute.Pointer,
        c_ks: cute.Pointer,
        c_vs: cute.Pointer,
        c_idx: cute.Pointer,
        page_table: cute.Pointer,
        d_key: cute.Pointer,
        d_val: cute.Pointer,
        d_ks: cute.Pointer,
        d_vs: cute.Pointer,
        d_idx: cute.Pointer,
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
        chunk_sp: Int64,
        shard_capacity: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            c_key,
            c_val,
            c_ks,
            c_vs,
            c_idx,
            page_table,
            d_key,
            d_val,
            d_ks,
            d_vs,
            d_idx,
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
        c_key: cute.Pointer,
        c_val: cute.Pointer,
        c_ks: cute.Pointer,
        c_vs: cute.Pointer,
        c_idx: cute.Pointer,
        page_table: cute.Pointer,
        d_key: cute.Pointer,
        d_val: cute.Pointer,
        d_ks: cute.Pointer,
        d_vs: cute.Pointer,
        d_idx: cute.Pointer,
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

        c_key_base = Int64(c_key.toint())
        c_val_base = Int64(c_val.toint())
        c_ks_base = Int64(c_ks.toint())
        c_vs_base = Int64(c_vs.toint())
        c_idx_base = Int64(c_idx.toint())
        pt_base = Int64(page_table.toint())
        d_key_base = Int64(d_key.toint())
        d_val_base = Int64(d_val.toint())
        d_ks_base = Int64(d_ks.toint())
        d_vs_base = Int64(d_vs.toint())
        d_idx_base = Int64(d_idx.toint())
        my_stage_base = Int64(stagings[self._rank].toint())

        base = Int64(0)
        while base < active_sp:
            rem_sp = active_sp - base
            cur_sp = chunk_sp if rem_sp > chunk_sp else rem_sp
            sp_base = s0 + base
            chunk_vec16 = cur_sp * Int64(_M5_TOTAL_VEC16)

            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )

            # Phase 1: read all 5 local planes, push posted 128-bit PCIe stores to peers,
            # and uninterleave own rank directly into the 5 linear dst planes.
            vec_idx = vec_start
            while vec_idx < chunk_vec16:
                sp_off = vec_idx // Int64(_M5_TOTAL_VEC16)
                in_p = vec_idx - sp_off * Int64(_M5_TOTAL_VEC16)
                sp = sp_base + sp_off

                phys = Int32(ld_global_nc_u32(pt_base + (sp << Int64(2))))
                v0 = Uint32(0)
                v1 = Uint32(0)
                v2 = Uint32(0)
                v3 = Uint32(0)
                if phys >= Int32(0):
                    phys_i64 = Int64(phys)
                    if phys_i64 < num_pages:
                        src_addr = Int64(0)
                        if in_p < Int64(1024):
                            src_addr = c_key_base + phys_i64 * Int64(16384) + (in_p << Int64(4))
                        elif in_p < Int64(2048):
                            src_addr = c_val_base + phys_i64 * Int64(16384) + ((in_p - Int64(1024)) << Int64(4))
                        elif in_p < Int64(2080):
                            src_addr = c_ks_base + phys_i64 * Int64(512) + ((in_p - Int64(2048)) << Int64(4))
                        elif in_p < Int64(2112):
                            src_addr = c_vs_base + phys_i64 * Int64(512) + ((in_p - Int64(2080)) << Int64(4))
                        else:
                            src_addr = c_idx_base + phys_i64 * Int64(8448) + ((in_p - Int64(2112)) << Int64(4))
                        v0, v1, v2, v3 = ld_global_nc_v4_u32_pure(src_addr)

                stage_byte_off = vec_idx << Int64(4)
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
                        st_global_v4_u32(remote_base + stage_byte_off, v0, v1, v2, v3)
                else:
                    step_rt = Int32(1)
                    while step_rt < Int32(self._world_size):
                        peer_rt = (Int32(self._rank) + step_rt) % Int32(self._world_size)
                        peer_stage_ptr = Int64(stagings[0].toint())
                        for p in cutlass.range_constexpr(1, self._world_size):
                            if peer_rt == Int32(p):
                                peer_stage_ptr = Int64(stagings[p].toint())
                        remote_slot = (
                            Int32(self._rank)
                            if Int32(self._rank) < peer_rt
                            else Int32(self._rank - 1)
                        )
                        remote_base = peer_stage_ptr + Int64(remote_slot) * shard_capacity
                        st_global_v4_u32(remote_base + stage_byte_off, v0, v1, v2, v3)
                        step_rt += Int32(1)

                own_addr = _m5_dst_byte_addr(
                    in_p,
                    sp,
                    Int64(self._rank),
                    Int64(self._world_size),
                    d_key_base,
                    d_val_base,
                    d_ks_base,
                    d_vs_base,
                    d_idx_base,
                )
                st_global_v4_u32(own_addr, v0, v1, v2, v3)
                vec_idx += vec_stride

            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )

            # Phase 2: read received peer chunks from L2-coherent staging and uninterleave into dst planes.
            vec_idx = vec_start
            while vec_idx < chunk_vec16:
                sp_off = vec_idx // Int64(_M5_TOTAL_VEC16)
                in_p = vec_idx - sp_off * Int64(_M5_TOTAL_VEC16)
                sp = sp_base + sp_off
                stage_byte_off = vec_idx << Int64(4)

                if cutlass.const_expr(self._world_size <= 4):
                    for step in cutlass.range_constexpr(1, self._world_size):
                        peer = (self._rank + step) % self._world_size
                        local_slot = peer if peer < self._rank else (peer - 1)
                        peer_stage_base = my_stage_base + Int64(local_slot) * shard_capacity
                        v0, v1, v2, v3 = ld_global_cg_v4_u32(peer_stage_base + stage_byte_off)
                        peer_addr = _m5_dst_byte_addr(
                            in_p,
                            sp,
                            Int64(peer),
                            Int64(self._world_size),
                            d_key_base,
                            d_val_base,
                            d_ks_base,
                            d_vs_base,
                            d_idx_base,
                        )
                        st_global_v4_u32(peer_addr, v0, v1, v2, v3)
                else:
                    step_rt = Int32(1)
                    while step_rt < Int32(self._world_size):
                        peer_rt = (Int32(self._rank) + step_rt) % Int32(self._world_size)
                        local_slot = (
                            peer_rt if peer_rt < Int32(self._rank) else (peer_rt - Int32(1))
                        )
                        peer_stage_base = my_stage_base + Int64(local_slot) * shard_capacity
                        v0, v1, v2, v3 = ld_global_cg_v4_u32(peer_stage_base + stage_byte_off)
                        peer_addr = _m5_dst_byte_addr(
                            in_p,
                            sp,
                            Int64(peer_rt),
                            Int64(self._world_size),
                            d_key_base,
                            d_val_base,
                            d_ks_base,
                            d_vs_base,
                            d_idx_base,
                        )
                        st_global_v4_u32(peer_addr, v0, v1, v2, v3)
                        step_rt += Int32(1)
                vec_idx += vec_stride

            base += cur_sp


@program_cache
def _get_compiled_dcp_kv_reconstruct_m5(
    world_size: int,
    rank: int,
    threads: int = 256,
    bounds_i64: bool = False,
    device_index: int = 0,
) -> Callable:
    """Compile and retain one 5-plane Mistral-5 dynamic-``end_sp`` DCP KV+index reconstruct launcher."""
    del device_index
    launch = _DCPKVReconstructM5Launch(
        world_size=world_size,
        rank=rank,
        threads=threads,
        bounds_i64=bounds_i64,
    )
    key = (int(world_size), int(rank), int(threads), bool(bounds_i64))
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
    raw = b12x_compile(
        launch,
        u8_ptr,
        u8_ptr,
        u8_ptr,
        u8_ptr,
        u8_ptr,
        i32_ptr,
        u8_ptr,
        u8_ptr,
        u8_ptr,
        u8_ptr,
        u8_ptr,
        bounds_ptr,
        bounds_ptr,
        *(u8_ptr for _ in range(_MAX_PEERS)),
        *(u32_ptr for _ in range(_MAX_PEERS)),
        1,
        1,
        1,
        8 << 20,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.dcp_kv_reconstruct_m5",
            1,
            key,
            labels=("world_size", "rank", "threads", "bounds_i64"),
        ),
    )

    def run(
        c_key_ptr: int,
        c_val_ptr: int,
        c_ks_ptr: int,
        c_vs_ptr: int,
        c_idx_ptr: int,
        page_table_ptr: int,
        d_key_ptr: int,
        d_val_ptr: int,
        d_ks_ptr: int,
        d_vs_ptr: int,
        d_idx_ptr: int,
        start_sp_ptr: int,
        end_sp_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        *,
        max_superpages: int,
        num_pages: int,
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
            owner="PCIe dcp_kv_reconstruct_m5",
        )
        raw(
            make_ptr(Uint8, int(c_key_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(c_val_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(c_ks_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(c_vs_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(c_idx_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, int(page_table_ptr), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, int(d_key_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(d_val_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(d_ks_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(d_vs_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(d_idx_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(bounds_dtype, int(start_sp_ptr), cute.AddressSpace.gmem, assumed_align=bounds_align),
            make_ptr(bounds_dtype, int(end_sp_ptr), cute.AddressSpace.gmem, assumed_align=bounds_align),
            *(make_ptr(Uint8, ptr, cute.AddressSpace.gmem, assumed_align=16) for ptr in stagings),
            *(make_ptr(Uint32, ptr, cute.AddressSpace.gmem, assumed_align=4) for ptr in signals),
            int(max_superpages),
            int(num_pages),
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
