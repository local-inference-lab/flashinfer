"""CuTe DSL 5-plane SM-P2P Active-KV + Index Page Reconstructor for Mistral 5.

Single-launch persistent CuTe DSL kernel that reads device scalars ``start_sp``
and ``end_sp`` (CUDA-graph safe, zero ``cudaMemcpyAsync`` / ``Node::Copy``) and
reconstructs all five Mistral 5 DCP planes in one collective pass:
``key`` (16,384 B/page), ``val`` (16,384 B/page), ``ks`` (512 B/page),
``vs`` (512 B/page), and ``idx`` (8,448 B/page FP8 planar 32:1) = 42,240 B/page.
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


_M5_KEY_VEC16 = 1024  # 16,384 B (64 * 256 B FP8)
_M5_VAL_VEC16 = 1024  # 16,384 B (64 * 256 B FP8)
_M5_KS_VEC16 = 32  # 512 B (64 * 8 B FP32 block-128 scales)
_M5_VS_VEC16 = 32  # 512 B (64 * 8 B FP32 block-128 scales)
_M5_IDX_VEC16 = 528  # 8,448 B (64 * 128 B FP8 + 64 * 4 B FP32 scales planar 32:1)
_M5_TOTAL_VEC16 = 2640  # 42,240 B/local 64-tok page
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
                nanosleep_ns=1000,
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
                            src_addr = (
                                c_key_base
                                + phys_i64 * Int64(16384)
                                + (in_p << Int64(4))
                            )
                        elif in_p < Int64(2048):
                            src_addr = (
                                c_val_base
                                + phys_i64 * Int64(16384)
                                + ((in_p - Int64(1024)) << Int64(4))
                            )
                        elif in_p < Int64(2080):
                            src_addr = (
                                c_ks_base
                                + phys_i64 * Int64(512)
                                + ((in_p - Int64(2048)) << Int64(4))
                            )
                        elif in_p < Int64(2112):
                            src_addr = (
                                c_vs_base
                                + phys_i64 * Int64(512)
                                + ((in_p - Int64(2080)) << Int64(4))
                            )
                        else:
                            src_addr = (
                                c_idx_base
                                + phys_i64 * Int64(8448)
                                + ((in_p - Int64(2112)) << Int64(4))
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
                nanosleep_ns=1000,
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
                        peer_stage_base = (
                            my_stage_base + Int64(local_slot) * shard_capacity
                        )
                        v0, v1, v2, v3 = ld_global_cg_v4_u32(
                            peer_stage_base + stage_byte_off
                        )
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
            make_ptr(
                Int32, int(page_table_ptr), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(Uint8, int(d_key_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(d_val_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(d_ks_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(d_vs_ptr), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, int(d_idx_ptr), cute.AddressSpace.gmem, assumed_align=16),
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
            int(chunk_sp),
            int(shard_capacity),
            int(blocks),
            launch_stream,
        )

    return attach_programs(run, raw)


__all__ = [
    "_M5_IDX_VEC16",
    "_M5_KEY_VEC16",
    "_M5_KS_VEC16",
    "_M5_LOCAL_PAGE_BYTES",
    "_M5_TOTAL_VEC16",
    "_M5_VAL_VEC16",
    "_M5_VS_VEC16",
    "_DCPKVReconstructM5Launch",
    "_get_compiled_dcp_kv_reconstruct_m5",
]
