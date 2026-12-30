"""Sort-free deterministic CuTe DSL min-pos hash compactor for DCP selected-KV dedup.

Implements a five-kernel, non-cooperative, clamp-safe, CUDA-graph-safe
open-addressed hash compaction pipeline for 31-bit packed physical keys (up to
``2,097,152`` pages for ``world_size <= 4`` or ``524,288`` pages for
``world_size <= 16``, with ``local_page_records <= 128``):

1. ``_HashClearLaunch``: vectorized 128-bit ``st.global.v4.u32`` initialization of
   ``table[0..H)`` to ``EMPTY_U64 = 0xFFFF_FFFF_FFFF_FFFF`` and ``has_valid[0] = 0``.
2. ``_HashEncodeInsertLaunch``: resolves ``(owner, oob_zero, phys_page, off_in_page)``
   into a non-negative 31-bit key ``key32``, writes ``-1`` to ``pos_to_slot`` and
   ``scratch_indices`` for invalid entries, and inserts ``(uint64(key32) << 32) | i``
   into ``table`` via lock-free ``ld.relaxed.gpu.global.u64``,
   ``atom.global.cas.b64``, and fire-and-forget ``red.global.min.u64`` /
   ``red.global.or.b32`` reductions.
3. ``_HashBlockCountLaunch``: counts canonical representatives per
   ``(owner, chunk_id)`` where ``is_rep(i) = (slot >= 0) && (uint32(table[slot]) == i)``.
   Short-circuits empty tiles (``has_valid[0] == 0``) directly.
4. ``_HashAssignUidsLaunch``: computes owner-contiguous ``rank_offsets[0..W]``,
   ``total_unique``, ``unique_count``, and ``overflow`` from ``block_owner_counts``,
   performs an exact ascending-position intra-chunk exclusive scan per owner, writes
   ``table_uid[slot]`` and canonical 64-bit ``unique_keys[uid]``, and optionally fills
   ``unique_keys[eff_unique..max_unique)`` with ``DCP_DEDUP_INVALID_KEY``.
5. ``_HashRemapScratchLaunch``: maps each valid input position ``i`` via
   ``scratch_indices[i] = table_uid[pos_to_slot[i]]`` (skipping empty tiles).

Determinism, ordering contract, and rank invariance:
Because ``min{j : key_j == key_i}`` depends only on the input sequence and never on
hash bucket layout or CTA scheduling, every rank computes the identical set of
representatives in ascending first-appearance order grouped by owner, producing
owner-contiguous dense ``unique_keys`` (with ``keys_sorted=False``) and bit-exact
materialized KV records for ``PCIeDCPKVGather.gather_dedup``. Callers requiring
globally ascending ``unique_keys`` (such as ``compact_dcp_l20_delta_gpu`` binary
search) use the sort-based compactor (``keys_sorted=True``). Every kernel uses a
persistent grid-stride loop so clamping ``grid_x`` to any positive visible-SM cap
preserves exact output parity.
"""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import (
    ld_global_nc_u32,
    ld_global_nc_u64,
    ld_global_u32,
    st_global_u8,
    st_global_u32,
    st_global_u64,
    st_global_v4_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import (
    cuda_device_context,
    current_cuda_stream,
    get_visible_sm_count,
)
from b12x._lib.utils.pointers import make_ptr

from ._dcp_kv_dedup_compact import (
    DCPDedupCompactResult,
    DCP_DEDUP_INVALID_KEY,
    DCP_DEDUP_U32_INVALID_KEY,
    _HASH_CHUNK_SIZE,
    _INT32_MAX,
    _MAX_HASH_CHUNKS,
    _encode_keys_pytorch,
    _expand_u32_keys_pytorch,
    _validate_encode_inputs,
    _validate_scratch_indices_out,
    can_use_u32_physical_key,
    resolve_u32_key_layout,
)


_HASH_CLEAR_THREADS = 512
_HASH_ENCODE_THREADS = 256
_HASH_REMAP_THREADS = 512
_MAX_HASH_GRID_BLOCKS = 1024
_MAX_STATIC_SMEM_BYTES = 48 * 1024


# =============================================================================
# Inline PTX Helpers
# =============================================================================


@dsl_user_op
def _ld_relaxed_gpu_global_u64(addr: Int64, *, loc=None, ip=None) -> Uint64:
    """Load 64-bit unsigned integer with GPU-scope relaxed single-copy atomicity."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.u64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atomic_cas_global_u64(
    addr: Int64,
    compare: Uint64,
    val: Uint64,
    *,
    loc=None,
    ip=None,
) -> Uint64:
    """Global 64-bit atomic compare-and-swap. Returns the prior value."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint64(compare).ir_value(loc=loc, ip=ip),
                Uint64(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.global.cas.b64 $0, [$1], $2, $3;",
            "=l,l,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _red_min_global_u64(
    addr: Int64,
    val: Uint64,
    *,
    loc=None,
    ip=None,
) -> None:
    """Fire-and-forget global 64-bit unsigned minimum reduction."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(val).ir_value(loc=loc, ip=ip),
        ],
        "red.global.min.u64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _red_or_global_u32(
    addr: Int64,
    val: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Fire-and-forget global 32-bit bitwise OR reduction."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "red.global.or.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# =============================================================================
# Device-Side Bit & Reduction Helpers
# =============================================================================


@cute.jit
def _hash_key32(k: Uint32) -> Uint32:
    """Bijective 32-bit finalizer mixing contiguous physical keys across buckets."""
    h = k ^ (k >> Uint32(16))
    h = h * Uint32(0x85EBCA6B)
    h = h ^ (h >> Uint32(13))
    h = h * Uint32(0xC2B2AE35)
    h = h ^ (h >> Uint32(16))
    return h


@cute.jit
def _expand_u32_key_to_u64(key32: Uint32, *, wide_pages: bool) -> Uint64:
    """Expand a 31-bit packed physical key into canonical 64-bit physical-key layout."""
    k64 = Uint64(key32)
    if cutlass.const_expr(wide_pages):
        owner = (k64 >> Uint64(29)) & Uint64(0x3)
        oob = (k64 >> Uint64(28)) & Uint64(1)
        phys = (k64 >> Uint64(7)) & Uint64(0x1FFFFF)
    else:
        owner = (k64 >> Uint64(27)) & Uint64(0xF)
        oob = (k64 >> Uint64(26)) & Uint64(1)
        phys = (k64 >> Uint64(7)) & Uint64(0x7FFFF)
    off = k64 & Uint64(0x7F)
    return (owner << Uint64(58)) | (oob << Uint64(57)) | (phys << Uint64(10)) | off


@cute.jit
def _warp_sum_i32(val: Int32) -> Int32:
    """Full-warp 32-lane butterfly sum of an ``Int32`` value."""
    v = val
    v = v + cute.arch.shuffle_sync_bfly(v, offset=16)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=8)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=4)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=2)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=1)
    return v


def _hash_table_size(n: int) -> int:
    """Return power-of-two open-addressed table size >= ``max(64, 2 * n)``."""
    target = max(64, 2 * int(n))
    return 1 << (target - 1).bit_length()


def _hash_grid_blocks(
    desired_blocks: int,
    *,
    max_blocks: int | None = None,
) -> int:
    """Clamp a non-cooperative grid launch to ``[1, min(max_blocks, _MAX_HASH_GRID_BLOCKS)]``."""
    blocks = max(1, min(int(desired_blocks), _MAX_HASH_GRID_BLOCKS))
    if max_blocks is not None:
        if (
            isinstance(max_blocks, bool)
            or not isinstance(max_blocks, int)
            or max_blocks <= 0
        ):
            raise ValueError(
                f"max_blocks must be a positive integer, got {max_blocks!r}"
            )
        blocks = min(blocks, int(max_blocks))
    return max(1, blocks)


# =============================================================================
# Kernel 0: Vectorized Hash Table Clear
# =============================================================================


class _HashClearLaunch:
    """Clear ``table[0..H)`` to ``EMPTY_U64`` via 128-bit stores and zero ``has_valid[0]``."""

    def __init__(self, threads: int = _HASH_CLEAR_THREADS) -> None:
        if threads < 32 or threads > 512 or threads % 32 != 0:
            raise ValueError(
                f"threads must be a multiple of 32 in [32, 512], got {threads}"
            )
        self._threads = int(threads)

    @cute.jit
    def __call__(
        self,
        table: cute.Pointer,
        has_valid: cute.Pointer,
        num_v4: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            table,
            has_valid,
            num_v4,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        table: cute.Pointer,
        has_valid: cute.Pointer,
        num_v4: Int64,
    ) -> None:
        tidx_u, _, _ = cute.arch.thread_idx()
        bidx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        tidx = Int32(tidx_u)
        bidx = Int64(bidx_u)
        gdim = Int64(gdim_u)

        table_base = Int64(table.toint())
        has_valid_base = Int64(has_valid.toint())

        if (bidx == Int64(0)) & (tidx == Int32(0)):
            st_global_u32(has_valid_base, Uint32(0))

        fill_u32 = Uint32(0xFFFF_FFFF)
        v_idx = bidx * Int64(self._threads) + Int64(tidx)
        stride = gdim * Int64(self._threads)
        while v_idx < num_v4:
            st_global_v4_u32(
                table_base + (v_idx << Int64(4)),
                fill_u32,
                fill_u32,
                fill_u32,
                fill_u32,
            )
            v_idx += stride


@program_cache
def _get_compiled_hash_clear(
    threads: int = _HASH_CLEAR_THREADS,
    device_index: int = 0,
) -> Callable:
    """Compile and retain the vectorized hash-table clear launcher."""
    launch = _HashClearLaunch(threads=threads)
    key = (int(threads),)
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    u64_ptr = make_ptr(Uint64, 16, cute.AddressSpace.gmem, assumed_align=16)
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    with cuda_device_context(device_index):
        raw = b12x_compile(
            launch,
            u64_ptr,
            u32_ptr,
            32,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.dcp_kv_dedup_hash.clear",
                1,
                key,
                labels=("threads",),
            ),
        )

    def run(
        table_ptr: int,
        has_valid_ptr: int,
        *,
        table_size: int,
        grid_x: int,
    ) -> None:
        with cuda_device_context(device_index):
            raw(
                make_ptr(
                    Uint64, int(table_ptr), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint32, int(has_valid_ptr), cute.AddressSpace.gmem, assumed_align=4
                ),
                int(table_size) >> 1,
                int(grid_x),
                current_cuda_stream(),
            )

    return attach_programs(run, raw)


# =============================================================================
# Kernel 1: Encode Physical Key + Lock-Free CAS/MIN Hash Insert
# =============================================================================


class _HashEncodeInsertLaunch:
    """Encode 31-bit physical keys and insert ``(key32 << 32) | pos`` via CAS + MIN."""

    def __init__(
        self,
        world_size: int,
        u32_wide_pages: bool,
        has_request_ids: bool = False,
        shared_pt_row: bool = False,
        gi_is_i64: bool = False,
        pt_is_i64: bool = False,
        req_is_i64: bool = False,
        threads: int = _HASH_ENCODE_THREADS,
    ) -> None:
        wide, _, oob_bit, owner_shift, _, _ = resolve_u32_key_layout(
            world_size=world_size,
            u32_wide_pages=u32_wide_pages,
        )
        if threads < 32 or threads > 512 or threads % 32 != 0:
            raise ValueError(
                f"threads must be a multiple of 32 in [32, 512], got {threads}"
            )
        self._world_size = int(world_size)
        self._u32_wide_pages = bool(wide)
        self._owner_shift = int(owner_shift)
        self._oob_bit = int(oob_bit)
        self._has_request_ids = bool(has_request_ids)
        self._shared_pt_row = bool(shared_pt_row) and not self._has_request_ids
        self._gi_is_i64 = bool(gi_is_i64)
        self._pt_is_i64 = bool(pt_is_i64)
        self._req_is_i64 = bool(req_is_i64) and self._has_request_ids
        self._threads = int(threads)
        self._warps = self._threads // 32

    @cute.jit
    def __call__(
        self,
        global_indices: cute.Pointer,
        page_table: cute.Pointer,
        request_ids: cute.Pointer,
        table: cute.Pointer,
        pos_to_slot: cute.Pointer,
        scratch_indices: cute.Pointer,
        has_valid: cute.Pointer,
        n_elements: Int32,
        topk: Int32,
        group_records: Int32,
        local_page_records: Int32,
        pt_rows: Int32,
        page_width: Int32,
        pt_row_stride: Int64,
        num_pages: Int64,
        table_size: Int32,
        table_mask: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            global_indices,
            page_table,
            request_ids,
            table,
            pos_to_slot,
            scratch_indices,
            has_valid,
            n_elements,
            topk,
            group_records,
            local_page_records,
            pt_rows,
            page_width,
            pt_row_stride,
            num_pages,
            table_size,
            table_mask,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        global_indices: cute.Pointer,
        page_table: cute.Pointer,
        request_ids: cute.Pointer,
        table: cute.Pointer,
        pos_to_slot: cute.Pointer,
        scratch_indices: cute.Pointer,
        has_valid: cute.Pointer,
        n_elements: Int32,
        topk: Int32,
        group_records: Int32,
        local_page_records: Int32,
        pt_rows: Int32,
        page_width: Int32,
        pt_row_stride: Int64,
        num_pages: Int64,
        table_size: Int32,
        table_mask: Int32,
    ) -> None:
        smem = (
            cutlass.memory.SmemAllocator()
            if hasattr(cutlass, "memory")
            else cutlass.utils.SmemAllocator()
        )
        s_warp_has_valid = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self._warps,)),
            byte_alignment=16,
        )

        tidx_u, _, _ = cute.arch.thread_idx()
        bidx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        tidx = Int32(tidx_u)
        bidx = Int64(bidx_u)
        gdim = Int64(gdim_u)
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)

        if tidx < Int32(self._warps):
            s_warp_has_valid[tidx] = Int32(0)
        cute.arch.sync_threads()

        gi_base = Int64(global_indices.toint())
        pt_base = Int64(page_table.toint())
        req_base = Int64(request_ids.toint())
        table_base = Int64(table.toint())
        pos_to_slot_base = Int64(pos_to_slot.toint())
        scratch_base = Int64(scratch_indices.toint())
        has_valid_base = Int64(has_valid.toint())

        empty_u64 = Uint64(0xFFFF_FFFF_FFFF_FFFF)
        neg1_u32 = Uint32(0xFFFF_FFFF)
        mask_h = Uint32(table_mask)
        n_i64 = Int64(n_elements)
        topk_i64 = Int64(topk)
        pt_rows_i64 = Int64(pt_rows)
        page_width_i64 = Int64(page_width)
        stride = gdim * Int64(self._threads)

        saw_valid = Int32(0)
        i = bidx * Int64(self._threads) + Int64(tidx)
        while i < n_i64:
            if cutlass.const_expr(self._gi_is_i64):
                g_i64 = ld_global_nc_u64(gi_base + (i << Int64(3))).to(Int64)
            else:
                g_i64 = Int64(Int32(ld_global_nc_u32(gi_base + (i << Int64(2)))))

            if g_i64 < Int64(0):
                st_global_u32(pos_to_slot_base + (i << Int64(2)), neg1_u32)
                st_global_u32(scratch_base + (i << Int64(2)), neg1_u32)
            else:
                saw_valid = Int32(1)
                if cutlass.const_expr(self._gi_is_i64):
                    grp_i64 = Int64(group_records)
                    lpr_i64 = Int64(local_page_records)
                    w_i64 = Int64(self._world_size)
                    global_group = g_i64 // grp_i64
                    owner = global_group % w_i64
                    cycle = global_group // w_i64
                    rem = g_i64 - global_group * grp_i64
                    local_rec = cycle * grp_i64 + rem
                    local_page = local_rec // lpr_i64
                    off_in_page = local_rec - local_page * lpr_i64
                else:
                    g_i32 = Int32(g_i64)
                    global_group_i32 = g_i32 // group_records
                    owner_i32 = global_group_i32 % Int32(self._world_size)
                    cycle_i32 = global_group_i32 // Int32(self._world_size)
                    rem_i32 = g_i32 - global_group_i32 * group_records
                    local_rec_i32 = cycle_i32 * group_records + rem_i32
                    local_page_i32 = local_rec_i32 // local_page_records
                    off_i32 = local_rec_i32 - local_page_i32 * local_page_records
                    owner = Int64(owner_i32)
                    local_page = Int64(local_page_i32)
                    off_in_page = Int64(off_i32)

                row = i // topk_i64
                pt_row = Int64(0)
                if cutlass.const_expr(self._has_request_ids):
                    if cutlass.const_expr(self._req_is_i64):
                        pt_row = ld_global_nc_u64(req_base + (row << Int64(3))).to(
                            Int64
                        )
                    else:
                        pt_row = Int64(
                            Int32(ld_global_nc_u32(req_base + (row << Int64(2))))
                        )
                elif cutlass.const_expr(self._shared_pt_row):
                    pt_row = Int64(0)
                else:
                    pt_row = row

                phys_ok = Int32(0)
                safe_phys = Int64(0)
                safe_off = Int64(0)
                if (
                    (pt_row >= Int64(0))
                    & (pt_row < pt_rows_i64)
                    & (local_page >= Int64(0))
                    & (local_page < page_width_i64)
                ):
                    pt_elem = pt_row * pt_row_stride + local_page
                    if cutlass.const_expr(self._pt_is_i64):
                        phys_raw = ld_global_nc_u64(pt_base + (pt_elem << Int64(3))).to(
                            Int64
                        )
                    else:
                        phys_raw = Int64(
                            Int32(ld_global_nc_u32(pt_base + (pt_elem << Int64(2))))
                        )
                    if (phys_raw >= Int64(0)) & (phys_raw < num_pages):
                        phys_ok = Int32(1)
                        safe_phys = phys_raw
                        safe_off = off_in_page

                oob_zero = Int64(1) - Int64(phys_ok)
                key32 = Uint32(
                    Int32(
                        (owner << Int64(self._owner_shift))
                        | (oob_zero << Int64(self._oob_bit))
                        | (safe_phys << Int64(7))
                        | safe_off
                    )
                )

                key64_u = Uint64(key32)
                pos_u32 = Uint32(Int32(i))
                val = (key64_u << Uint64(32)) | Uint64(pos_u32)

                slot_u = _hash_key32(key32) & mask_h
                found_slot = Int32(-1)
                probes = Int32(0)
                done = Int32(0)
                while (done == Int32(0)) & (probes < table_size):
                    slot_addr = table_base + (Int64(slot_u) << Int64(3))
                    cur = _ld_relaxed_gpu_global_u64(slot_addr)
                    if (cur >> Uint64(32)) == key64_u:
                        if Uint32(cur & Uint64(0xFFFF_FFFF)) > pos_u32:
                            _red_min_global_u64(slot_addr, val)
                        found_slot = Int32(slot_u)
                        done = Int32(1)
                    elif cur == empty_u64:
                        old = _atomic_cas_global_u64(slot_addr, empty_u64, val)
                        if old == empty_u64:
                            found_slot = Int32(slot_u)
                            done = Int32(1)
                        elif (old >> Uint64(32)) == key64_u:
                            if Uint32(old & Uint64(0xFFFF_FFFF)) > pos_u32:
                                _red_min_global_u64(slot_addr, val)
                            found_slot = Int32(slot_u)
                            done = Int32(1)
                        else:
                            slot_u = (slot_u + Uint32(1)) & mask_h
                            probes += Int32(1)
                    else:
                        slot_u = (slot_u + Uint32(1)) & mask_h
                        probes += Int32(1)

                st_global_u32(pos_to_slot_base + (i << Int64(2)), Uint32(found_slot))

            i += stride

        warp_valid = Uint32(cute.arch.vote_ballot_sync(saw_valid != Int32(0)))
        if (lane == Int32(0)) & (warp_valid != Uint32(0)):
            s_warp_has_valid[warp_id] = Int32(1)
        cute.arch.sync_threads()
        if tidx == Int32(0):
            block_any = Int32(0)
            w_i = Int32(0)
            while w_i < Int32(self._warps):
                block_any = block_any | s_warp_has_valid[w_i]
                w_i += Int32(1)
            if block_any != Int32(0):
                _red_or_global_u32(has_valid_base, Uint32(1))


@program_cache
def _get_compiled_hash_encode_insert(
    world_size: int,
    u32_wide_pages: bool,
    has_request_ids: bool = False,
    shared_pt_row: bool = False,
    gi_is_i64: bool = False,
    pt_is_i64: bool = False,
    req_is_i64: bool = False,
    threads: int = _HASH_ENCODE_THREADS,
    device_index: int = 0,
) -> Callable:
    """Compile and retain the physical-key encode + lock-free CAS/MIN insert launcher."""
    eff_shared = bool(shared_pt_row) and not bool(has_request_ids)
    eff_req_i64 = bool(req_is_i64) and bool(has_request_ids)
    launch = _HashEncodeInsertLaunch(
        world_size=world_size,
        u32_wide_pages=u32_wide_pages,
        has_request_ids=has_request_ids,
        shared_pt_row=eff_shared,
        gi_is_i64=gi_is_i64,
        pt_is_i64=pt_is_i64,
        req_is_i64=eff_req_i64,
        threads=threads,
    )
    key = (
        int(world_size),
        bool(u32_wide_pages),
        bool(has_request_ids),
        eff_shared,
        bool(gi_is_i64),
        bool(pt_is_i64),
        eff_req_i64,
        int(threads),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u64_ptr = make_ptr(Uint64, 16, cute.AddressSpace.gmem, assumed_align=8)
    with cuda_device_context(device_index):
        raw = b12x_compile(
            launch,
            u64_ptr if gi_is_i64 else u32_ptr,
            u64_ptr if pt_is_i64 else u32_ptr,
            u64_ptr if eff_req_i64 else u32_ptr,
            u64_ptr,
            u32_ptr,
            u32_ptr,
            u32_ptr,
            64,
            64,
            16,
            128,
            1,
            1,
            1,
            64,
            128,
            127,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.dcp_kv_dedup_hash.encode_insert",
                1,
                key,
                labels=(
                    "world_size",
                    "u32_wide_pages",
                    "has_request_ids",
                    "shared_pt_row",
                    "gi_is_i64",
                    "pt_is_i64",
                    "req_is_i64",
                    "threads",
                ),
            ),
        )

    def run(
        global_indices_ptr: int,
        page_table_ptr: int,
        request_ids_ptr: int | None,
        table_ptr: int,
        pos_to_slot_ptr: int,
        scratch_indices_ptr: int,
        has_valid_ptr: int,
        *,
        n_elements: int,
        topk: int,
        group_records: int,
        local_page_records: int,
        pt_rows: int,
        page_width: int,
        pt_row_stride: int,
        num_pages: int,
        table_size: int,
        grid_x: int,
    ) -> None:
        if has_request_ids != (request_ids_ptr is not None):
            raise ValueError(
                "request_ids presence differs from compiled hash insert mode"
            )
        with cuda_device_context(device_index):
            raw(
                make_ptr(
                    Uint64 if gi_is_i64 else Uint32,
                    int(global_indices_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=8 if gi_is_i64 else 4,
                ),
                make_ptr(
                    Uint64 if pt_is_i64 else Uint32,
                    16 if int(page_table_ptr) == 0 else int(page_table_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=8 if pt_is_i64 else 4,
                ),
                make_ptr(
                    Uint64 if eff_req_i64 else Uint32,
                    16 if request_ids_ptr is None else int(request_ids_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=8 if eff_req_i64 else 4,
                ),
                make_ptr(
                    Uint64, int(table_ptr), cute.AddressSpace.gmem, assumed_align=8
                ),
                make_ptr(
                    Uint32,
                    int(pos_to_slot_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32,
                    int(scratch_indices_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32, int(has_valid_ptr), cute.AddressSpace.gmem, assumed_align=4
                ),
                int(n_elements),
                int(topk),
                int(group_records),
                int(local_page_records),
                int(pt_rows),
                int(page_width),
                int(pt_row_stride),
                int(num_pages),
                int(table_size),
                int(table_size) - 1,
                int(grid_x),
                current_cuda_stream(),
            )

    return attach_programs(run, raw)


# =============================================================================
# Kernel 2: Per-Chunk Per-Owner Representative Counter (with Empty-Tile Fast Exit)
# =============================================================================


class _HashBlockCountLaunch:
    """Count min-pos representatives per ``(owner, chunk_id)`` or fast-exit empty tiles."""

    def __init__(
        self,
        world_size: int,
        u32_wide_pages: bool,
        threads: int = _HASH_CHUNK_SIZE,
    ) -> None:
        wide, _, _, owner_shift, owner_mask, _ = resolve_u32_key_layout(
            world_size=world_size,
            u32_wide_pages=u32_wide_pages,
        )
        if threads != _HASH_CHUNK_SIZE:
            raise ValueError(
                f"_HashBlockCountLaunch requires threads == {_HASH_CHUNK_SIZE}, got {threads}"
            )
        self._world_size = int(world_size)
        self._u32_wide_pages = bool(wide)
        self._owner_shift = int(owner_shift)
        self._owner_mask = int(owner_mask)
        self._threads = int(threads)
        self._warps = self._threads // 32
        smem_bytes = self._world_size * self._warps * 4 + 16
        if smem_bytes > _MAX_STATIC_SMEM_BYTES:
            raise ValueError(
                f"hash block-count SMEM ({smem_bytes} B) exceeds limit ({_MAX_STATIC_SMEM_BYTES} B)"
            )

    @cute.jit
    def __call__(
        self,
        table: cute.Pointer,
        pos_to_slot: cute.Pointer,
        has_valid: cute.Pointer,
        block_owner_counts: cute.Pointer,
        unique_count: cute.Pointer,
        total_unique: cute.Pointer,
        rank_offsets: cute.Pointer,
        overflow: cute.Pointer,
        n_elements: Int32,
        num_chunks: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            table,
            pos_to_slot,
            has_valid,
            block_owner_counts,
            unique_count,
            total_unique,
            rank_offsets,
            overflow,
            n_elements,
            num_chunks,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        table: cute.Pointer,
        pos_to_slot: cute.Pointer,
        has_valid: cute.Pointer,
        block_owner_counts: cute.Pointer,
        unique_count: cute.Pointer,
        total_unique: cute.Pointer,
        rank_offsets: cute.Pointer,
        overflow: cute.Pointer,
        n_elements: Int32,
        num_chunks: Int32,
    ) -> None:
        smem = (
            cutlass.memory.SmemAllocator()
            if hasattr(cutlass, "memory")
            else cutlass.utils.SmemAllocator()
        )
        s_warp_owner_counts = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self._world_size * self._warps,)),
            byte_alignment=16,
        )

        tidx_u, _, _ = cute.arch.thread_idx()
        bidx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        tidx = Int32(tidx_u)
        bidx = Int64(bidx_u)
        gdim = Int64(gdim_u)
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)

        has_valid_val = Int32(ld_global_u32(Int64(has_valid.toint())))
        if has_valid_val == Int32(0):
            if bidx == Int64(0):
                if tidx == Int32(0):
                    st_global_u32(Int64(unique_count.toint()), Uint32(0))
                    st_global_u32(Int64(total_unique.toint()), Uint32(0))
                    st_global_u8(Int64(overflow.toint()), Uint8(0))
                if tidx <= Int32(self._world_size):
                    st_global_u32(
                        Int64(rank_offsets.toint()) + (Int64(tidx) << Int64(2)),
                        Uint32(0),
                    )
        else:
            table_base = Int64(table.toint())
            pos_to_slot_base = Int64(pos_to_slot.toint())
            counts_base = Int64(block_owner_counts.toint())
            n_i64 = Int64(n_elements)
            num_chunks_i64 = Int64(num_chunks)

            chunk_id = bidx
            while chunk_id < num_chunks_i64:
                i = chunk_id * Int64(self._threads) + Int64(tidx)
                owner = Int32(-1)
                if i < n_i64:
                    slot = Int32(ld_global_nc_u32(pos_to_slot_base + (i << Int64(2))))
                    if slot >= Int32(0):
                        entry = ld_global_nc_u64(table_base + (Int64(slot) << Int64(3)))
                        if Uint32(entry & Uint64(0xFFFF_FFFF)) == Uint32(Int32(i)):
                            key32 = Uint32(entry >> Uint64(32))
                            owner = Int32(
                                (key32 >> Uint32(self._owner_shift))
                                & Uint32(self._owner_mask)
                            )

                if cutlass.const_expr(self._world_size <= 4):
                    for p in cutlass.range_constexpr(self._world_size):
                        mask_p = Uint32(cute.arch.vote_ballot_sync(owner == Int32(p)))
                        if lane == Int32(0):
                            s_warp_owner_counts[Int32(p * self._warps) + warp_id] = (
                                Int32(cute.arch.popc(mask_p))
                            )
                else:
                    p_rt = Int32(0)
                    while p_rt < Int32(self._world_size):
                        mask_p = Uint32(cute.arch.vote_ballot_sync(owner == p_rt))
                        if lane == Int32(0):
                            s_warp_owner_counts[p_rt * Int32(self._warps) + warp_id] = (
                                Int32(cute.arch.popc(mask_p))
                            )
                        p_rt += Int32(1)
                cute.arch.sync_threads()

                if tidx < Int32(self._world_size):
                    base_w = tidx * Int32(self._warps)
                    total_p = Int32(0)
                    w_i = Int32(0)
                    while w_i < Int32(self._warps):
                        total_p += s_warp_owner_counts[base_w + w_i]
                        w_i += Int32(1)
                    st_global_u32(
                        counts_base
                        + (Int64(tidx) * num_chunks_i64 + chunk_id) * Int64(4),
                        Uint32(total_p),
                    )
                cute.arch.sync_threads()

                chunk_id += gdim


@program_cache
def _get_compiled_hash_block_count(
    world_size: int,
    u32_wide_pages: bool,
    threads: int = _HASH_CHUNK_SIZE,
    device_index: int = 0,
) -> Callable:
    """Compile and retain the per-chunk per-owner representative counting launcher."""
    launch = _HashBlockCountLaunch(
        world_size=world_size,
        u32_wide_pages=u32_wide_pages,
        threads=threads,
    )
    key = (int(world_size), bool(u32_wide_pages), int(threads))
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    u64_ptr = make_ptr(Uint64, 16, cute.AddressSpace.gmem, assumed_align=8)
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
    with cuda_device_context(device_index):
        raw = b12x_compile(
            launch,
            u64_ptr,
            u32_ptr,
            u32_ptr,
            u32_ptr,
            u32_ptr,
            u32_ptr,
            u32_ptr,
            u8_ptr,
            64,
            1,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.dcp_kv_dedup_hash.block_count",
                1,
                key,
                labels=("world_size", "u32_wide_pages", "threads"),
            ),
        )

    def run(
        table_ptr: int,
        pos_to_slot_ptr: int,
        has_valid_ptr: int,
        block_owner_counts_ptr: int,
        unique_count_ptr: int,
        total_unique_ptr: int,
        rank_offsets_ptr: int,
        overflow_ptr: int,
        *,
        n_elements: int,
        num_chunks: int,
        grid_x: int,
    ) -> None:
        with cuda_device_context(device_index):
            raw(
                make_ptr(
                    Uint64, int(table_ptr), cute.AddressSpace.gmem, assumed_align=8
                ),
                make_ptr(
                    Uint32,
                    int(pos_to_slot_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32, int(has_valid_ptr), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Uint32,
                    int(block_owner_counts_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32,
                    int(unique_count_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32,
                    int(total_unique_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32,
                    int(rank_offsets_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint8, int(overflow_ptr), cute.AddressSpace.gmem, assumed_align=1
                ),
                int(n_elements),
                int(num_chunks),
                int(grid_x),
                current_cuda_stream(),
            )

    return attach_programs(run, raw)


# =============================================================================
# Kernel 3: Deterministic Owner-Grouped UID Assignment + Optional Tail Fill
# =============================================================================


class _HashAssignUidsLaunch:
    """Assign deterministic owner-contiguous UIDs, emit ``unique_keys`` & metadata."""

    def __init__(
        self,
        world_size: int,
        u32_wide_pages: bool,
        fill_invalid_tail: bool = True,
        threads: int = _HASH_CHUNK_SIZE,
    ) -> None:
        wide, _, _, owner_shift, owner_mask, _ = resolve_u32_key_layout(
            world_size=world_size,
            u32_wide_pages=u32_wide_pages,
        )
        if threads != _HASH_CHUNK_SIZE:
            raise ValueError(
                f"_HashAssignUidsLaunch requires threads == {_HASH_CHUNK_SIZE}, got {threads}"
            )
        self._world_size = int(world_size)
        self._u32_wide_pages = bool(wide)
        self._owner_shift = int(owner_shift)
        self._owner_mask = int(owner_mask)
        self._fill_invalid_tail = bool(fill_invalid_tail)
        self._threads = int(threads)
        self._warps = self._threads // 32
        smem_bytes = (
            self._world_size * 4
            + (self._world_size + 1) * 4
            + self._world_size * 4
            + self._world_size * self._warps * 4
            + 4 * 4
            + 5 * 16
        )
        if smem_bytes > _MAX_STATIC_SMEM_BYTES:
            raise ValueError(
                f"hash assign-uids SMEM ({smem_bytes} B) exceeds limit ({_MAX_STATIC_SMEM_BYTES} B)"
            )

    @cute.jit
    def __call__(
        self,
        table: cute.Pointer,
        pos_to_slot: cute.Pointer,
        has_valid: cute.Pointer,
        block_owner_counts: cute.Pointer,
        table_uid: cute.Pointer,
        unique_keys: cute.Pointer,
        unique_count: cute.Pointer,
        total_unique: cute.Pointer,
        rank_offsets: cute.Pointer,
        overflow: cute.Pointer,
        n_elements: Int32,
        num_chunks: Int32,
        max_unique: Int32,
        slot_offset: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            table,
            pos_to_slot,
            has_valid,
            block_owner_counts,
            table_uid,
            unique_keys,
            unique_count,
            total_unique,
            rank_offsets,
            overflow,
            n_elements,
            num_chunks,
            max_unique,
            slot_offset,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        table: cute.Pointer,
        pos_to_slot: cute.Pointer,
        has_valid: cute.Pointer,
        block_owner_counts: cute.Pointer,
        table_uid: cute.Pointer,
        unique_keys: cute.Pointer,
        unique_count: cute.Pointer,
        total_unique: cute.Pointer,
        rank_offsets: cute.Pointer,
        overflow: cute.Pointer,
        n_elements: Int32,
        num_chunks: Int32,
        max_unique: Int32,
        slot_offset: Int32,
    ) -> None:
        smem = (
            cutlass.memory.SmemAllocator()
            if hasattr(cutlass, "memory")
            else cutlass.utils.SmemAllocator()
        )
        s_owner_total = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self._world_size,)),
            byte_alignment=16,
        )
        s_rank_offsets = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self._world_size + 1,)),
            byte_alignment=16,
        )
        s_chunk_prefix = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self._world_size,)),
            byte_alignment=16,
        )
        s_warp_owner_counts = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self._world_size * self._warps,)),
            byte_alignment=16,
        )
        s_meta = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((4,)),
            byte_alignment=16,
        )

        tidx_u, _, _ = cute.arch.thread_idx()
        bidx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        tidx = Int32(tidx_u)
        bidx = Int64(bidx_u)
        gdim = Int64(gdim_u)
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)
        lane_lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)

        unique_keys_base = Int64(unique_keys.toint())
        invalid_u64 = Uint64(0x7FFF_FFFF_FFFF_FFFF)
        max_u_i64 = Int64(max_unique)
        stride_o = gdim * Int64(self._threads)

        has_valid_val = Int32(ld_global_u32(Int64(has_valid.toint())))
        if has_valid_val == Int32(0):
            if cutlass.const_expr(self._fill_invalid_tail):
                o_idx = bidx * Int64(self._threads) + Int64(tidx)
                while o_idx < max_u_i64:
                    st_global_u64(unique_keys_base + (o_idx << Int64(3)), invalid_u64)
                    o_idx += stride_o
        else:
            table_base = Int64(table.toint())
            pos_to_slot_base = Int64(pos_to_slot.toint())
            counts_base = Int64(block_owner_counts.toint())
            table_uid_base = Int64(table_uid.toint())
            n_i64 = Int64(n_elements)
            num_chunks_i64 = Int64(num_chunks)
            neg1_u32 = Uint32(0xFFFF_FFFF)

            # Step 1: warp p (p < world_size) sums owner p's total across all chunks
            # and its exclusive prefix strictly before this CTA's initial chunk bidx.
            if warp_id < Int32(self._world_size):
                owner_row_base = counts_base + (
                    Int64(warp_id) * num_chunks_i64
                ) * Int64(4)
                sum_total = Int32(0)
                sum_prefix = Int32(0)
                c = Int64(lane)
                while c < num_chunks_i64:
                    cnt = Int32(ld_global_nc_u32(owner_row_base + (c << Int64(2))))
                    sum_total += cnt
                    if c < bidx:
                        sum_prefix += cnt
                    c += Int64(32)
                sum_total = _warp_sum_i32(sum_total)
                sum_prefix = _warp_sum_i32(sum_prefix)
                if lane == Int32(0):
                    s_owner_total[warp_id] = sum_total
                    s_chunk_prefix[warp_id] = sum_prefix
            cute.arch.sync_threads()

            if tidx == Int32(0):
                running = Int32(0)
                s_rank_offsets[Int32(0)] = Int32(0)
                p_idx = Int32(0)
                while p_idx < Int32(self._world_size):
                    running += s_owner_total[p_idx]
                    s_rank_offsets[p_idx + Int32(1)] = running
                    p_idx += Int32(1)
                total_u = running
                ovf = Int32(0)
                eff_u = total_u
                if total_u > max_unique:
                    ovf = Int32(1)
                    eff_u = Int32(0)
                s_meta[Int32(0)] = total_u
                s_meta[Int32(1)] = eff_u
                s_meta[Int32(2)] = ovf

                if bidx == Int64(0):
                    st_global_u32(Int64(total_unique.toint()), Uint32(total_u))
                    st_global_u32(Int64(unique_count.toint()), Uint32(eff_u))
                    if ovf != Int32(0):
                        st_global_u8(Int64(overflow.toint()), Uint8(1))
                    else:
                        st_global_u8(Int64(overflow.toint()), Uint8(0))
                    rank_offsets_base = Int64(rank_offsets.toint())
                    st_global_u32(rank_offsets_base, Uint32(0))
                    p_w = Int32(0)
                    while p_w < Int32(self._world_size):
                        off_val = Int32(0)
                        if ovf == Int32(0):
                            off_val = s_rank_offsets[p_w + Int32(1)]
                        st_global_u32(
                            rank_offsets_base + (Int64(p_w + Int32(1)) << Int64(2)),
                            Uint32(off_val),
                        )
                        p_w += Int32(1)
            cute.arch.sync_threads()

            eff_u_cta = s_meta[Int32(1)]
            ovf_cta = s_meta[Int32(2)]

            # Step 2: grid-stride loop over logical 512-element chunks.
            chunk_id = bidx
            while chunk_id < num_chunks_i64:
                i = chunk_id * Int64(self._threads) + Int64(tidx)
                slot = Int32(-1)
                owner = Int32(-1)
                key32 = Uint32(0)
                if i < n_i64:
                    slot = Int32(ld_global_nc_u32(pos_to_slot_base + (i << Int64(2))))
                    if slot >= Int32(0):
                        entry = ld_global_nc_u64(table_base + (Int64(slot) << Int64(3)))
                        if Uint32(entry & Uint64(0xFFFF_FFFF)) == Uint32(Int32(i)):
                            key32 = Uint32(entry >> Uint64(32))
                            owner = Int32(
                                (key32 >> Uint32(self._owner_shift))
                                & Uint32(self._owner_mask)
                            )

                in_warp_rank = Int32(0)
                if cutlass.const_expr(self._world_size <= 4):
                    for p in cutlass.range_constexpr(self._world_size):
                        mask_p = Uint32(cute.arch.vote_ballot_sync(owner == Int32(p)))
                        if lane == Int32(0):
                            s_warp_owner_counts[Int32(p * self._warps) + warp_id] = (
                                Int32(cute.arch.popc(mask_p))
                            )
                        if owner == Int32(p):
                            in_warp_rank = Int32(cute.arch.popc(mask_p & lane_lt_mask))
                else:
                    p_rt = Int32(0)
                    while p_rt < Int32(self._world_size):
                        mask_p = Uint32(cute.arch.vote_ballot_sync(owner == p_rt))
                        if lane == Int32(0):
                            s_warp_owner_counts[p_rt * Int32(self._warps) + warp_id] = (
                                Int32(cute.arch.popc(mask_p))
                            )
                        if owner == p_rt:
                            in_warp_rank = Int32(cute.arch.popc(mask_p & lane_lt_mask))
                        p_rt += Int32(1)
                cute.arch.sync_threads()

                if tidx < Int32(self._world_size):
                    w_base = tidx * Int32(self._warps)
                    w_run = Int32(0)
                    w_i = Int32(0)
                    while w_i < Int32(self._warps):
                        wc = s_warp_owner_counts[w_base + w_i]
                        s_warp_owner_counts[w_base + w_i] = w_run
                        w_run += wc
                        w_i += Int32(1)
                cute.arch.sync_threads()

                if owner >= Int32(0):
                    local_rank = (
                        s_warp_owner_counts[owner * Int32(self._warps) + warp_id]
                        + in_warp_rank
                    )
                    uid = s_rank_offsets[owner] + s_chunk_prefix[owner] + local_rank
                    if ovf_cta != Int32(0):
                        st_global_u32(
                            table_uid_base + (Int64(slot) << Int64(2)), neg1_u32
                        )
                    else:
                        st_global_u32(
                            table_uid_base + (Int64(slot) << Int64(2)),
                            Uint32(uid + slot_offset),
                        )
                        if uid < max_unique:
                            key64 = _expand_u32_key_to_u64(
                                key32, wide_pages=self._u32_wide_pages
                            )
                            st_global_u64(
                                unique_keys_base + (Int64(uid) << Int64(3)), key64
                            )
                cute.arch.sync_threads()

                # When grid_x < num_chunks, advance s_chunk_prefix by [chunk_id, next_chunk).
                next_chunk = chunk_id + gdim
                if next_chunk < num_chunks_i64:
                    if warp_id < Int32(self._world_size):
                        owner_row_base = counts_base + (
                            Int64(warp_id) * num_chunks_i64
                        ) * Int64(4)
                        delta_sum = Int32(0)
                        c_d = chunk_id + Int64(lane)
                        while c_d < next_chunk:
                            delta_sum += Int32(
                                ld_global_nc_u32(owner_row_base + (c_d << Int64(2)))
                            )
                            c_d += Int64(32)
                        delta_sum = _warp_sum_i32(delta_sum)
                        if lane == Int32(0):
                            s_chunk_prefix[warp_id] = (
                                s_chunk_prefix[warp_id] + delta_sum
                            )
                    cute.arch.sync_threads()
                chunk_id = next_chunk

            # Step 3: optional invalid-tail fill over [eff_unique, max_unique).
            if cutlass.const_expr(self._fill_invalid_tail):
                o_idx = Int64(eff_u_cta) + bidx * Int64(self._threads) + Int64(tidx)
                while o_idx < max_u_i64:
                    st_global_u64(unique_keys_base + (o_idx << Int64(3)), invalid_u64)
                    o_idx += stride_o


@program_cache
def _get_compiled_hash_assign_uids(
    world_size: int,
    u32_wide_pages: bool,
    fill_invalid_tail: bool = True,
    threads: int = _HASH_CHUNK_SIZE,
    device_index: int = 0,
) -> Callable:
    """Compile and retain the deterministic owner-grouped UID assignment launcher."""
    launch = _HashAssignUidsLaunch(
        world_size=world_size,
        u32_wide_pages=u32_wide_pages,
        fill_invalid_tail=fill_invalid_tail,
        threads=threads,
    )
    key = (
        int(world_size),
        bool(u32_wide_pages),
        bool(fill_invalid_tail),
        int(threads),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    u64_ptr = make_ptr(Uint64, 16, cute.AddressSpace.gmem, assumed_align=8)
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
    with cuda_device_context(device_index):
        raw = b12x_compile(
            launch,
            u64_ptr,
            u32_ptr,
            u32_ptr,
            u32_ptr,
            u32_ptr,
            u64_ptr,
            u32_ptr,
            u32_ptr,
            u32_ptr,
            u8_ptr,
            64,
            1,
            64,
            0,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.dcp_kv_dedup_hash.assign_uids",
                1,
                key,
                labels=(
                    "world_size",
                    "u32_wide_pages",
                    "fill_invalid_tail",
                    "threads",
                ),
            ),
        )

    def run(
        table_ptr: int,
        pos_to_slot_ptr: int,
        has_valid_ptr: int,
        block_owner_counts_ptr: int,
        table_uid_ptr: int,
        unique_keys_ptr: int,
        unique_count_ptr: int,
        total_unique_ptr: int,
        rank_offsets_ptr: int,
        overflow_ptr: int,
        *,
        n_elements: int,
        num_chunks: int,
        max_unique: int,
        slot_offset: int,
        grid_x: int,
    ) -> None:
        with cuda_device_context(device_index):
            raw(
                make_ptr(
                    Uint64, int(table_ptr), cute.AddressSpace.gmem, assumed_align=8
                ),
                make_ptr(
                    Uint32,
                    int(pos_to_slot_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32, int(has_valid_ptr), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Uint32,
                    int(block_owner_counts_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32, int(table_uid_ptr), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Uint64,
                    16 if int(max_unique) == 0 else int(unique_keys_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=8,
                ),
                make_ptr(
                    Uint32,
                    int(unique_count_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32,
                    int(total_unique_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32,
                    int(rank_offsets_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint8, int(overflow_ptr), cute.AddressSpace.gmem, assumed_align=1
                ),
                int(n_elements),
                int(num_chunks),
                int(max_unique),
                int(slot_offset),
                int(grid_x),
                current_cuda_stream(),
            )

    return attach_programs(run, raw)


# =============================================================================
# Kernel 4: Remap Valid Scratch Indices
# =============================================================================


class _HashRemapScratchLaunch:
    """Write ``scratch_indices[i] = table_uid[pos_to_slot[i]]`` for valid entries."""

    def __init__(self, threads: int = _HASH_REMAP_THREADS) -> None:
        if threads < 32 or threads > 512 or threads % 32 != 0:
            raise ValueError(
                f"threads must be a multiple of 32 in [32, 512], got {threads}"
            )
        self._threads = int(threads)

    @cute.jit
    def __call__(
        self,
        pos_to_slot: cute.Pointer,
        table_uid: cute.Pointer,
        has_valid: cute.Pointer,
        scratch_indices: cute.Pointer,
        n_elements: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            pos_to_slot,
            table_uid,
            has_valid,
            scratch_indices,
            n_elements,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        pos_to_slot: cute.Pointer,
        table_uid: cute.Pointer,
        has_valid: cute.Pointer,
        scratch_indices: cute.Pointer,
        n_elements: Int32,
    ) -> None:
        has_valid_val = Int32(ld_global_u32(Int64(has_valid.toint())))
        if has_valid_val != Int32(0):
            tidx_u, _, _ = cute.arch.thread_idx()
            bidx_u, _, _ = cute.arch.block_idx()
            gdim_u, _, _ = cute.arch.grid_dim()
            tidx = Int32(tidx_u)
            bidx = Int64(bidx_u)
            gdim = Int64(gdim_u)

            pos_to_slot_base = Int64(pos_to_slot.toint())
            table_uid_base = Int64(table_uid.toint())
            scratch_base = Int64(scratch_indices.toint())
            n_i64 = Int64(n_elements)
            stride = gdim * Int64(self._threads)

            i = bidx * Int64(self._threads) + Int64(tidx)
            while i < n_i64:
                slot = Int32(ld_global_nc_u32(pos_to_slot_base + (i << Int64(2))))
                if slot >= Int32(0):
                    mapped = ld_global_nc_u32(
                        table_uid_base + (Int64(slot) << Int64(2))
                    )
                    st_global_u32(scratch_base + (i << Int64(2)), mapped)
                i += stride


@program_cache
def _get_compiled_hash_remap_scratch(
    threads: int = _HASH_REMAP_THREADS,
    device_index: int = 0,
) -> Callable:
    """Compile and retain the scratch-index remap launcher."""
    launch = _HashRemapScratchLaunch(threads=threads)
    key = (int(threads),)
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    with cuda_device_context(device_index):
        raw = b12x_compile(
            launch,
            u32_ptr,
            u32_ptr,
            u32_ptr,
            u32_ptr,
            64,
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "comm.pcie.dcp_kv_dedup_hash.remap_scratch",
                1,
                key,
                labels=("threads",),
            ),
        )

    def run(
        pos_to_slot_ptr: int,
        table_uid_ptr: int,
        has_valid_ptr: int,
        scratch_indices_ptr: int,
        *,
        n_elements: int,
        grid_x: int,
    ) -> None:
        with cuda_device_context(device_index):
            raw(
                make_ptr(
                    Uint32,
                    int(pos_to_slot_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Uint32, int(table_uid_ptr), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Uint32, int(has_valid_ptr), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Uint32,
                    int(scratch_indices_ptr),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                int(n_elements),
                int(grid_x),
                current_cuda_stream(),
            )

    return attach_programs(run, raw)


# =============================================================================
# Pure-PyTorch Reference Mirror & Public Entry Points
# =============================================================================


def _validate_hash_int32_bounds(
    *,
    group_records: int,
    local_page_records: int,
    pt_rows: int,
    page_width: int,
    n_elements: int,
) -> None:
    """Validate scalar geometry passed as ``Int32`` parameters to ``_HashEncodeInsertLaunch``."""
    g_rec = int(group_records)
    lp_rec = int(local_page_records)
    if not 1 <= g_rec <= _INT32_MAX:
        raise ValueError(
            f"group_records must be in [1, {_INT32_MAX}], got {group_records}"
        )
    if not 1 <= lp_rec <= _INT32_MAX:
        raise ValueError(
            f"local_page_records must be in [1, {_INT32_MAX}], got {local_page_records}"
        )
    min_pt_rows = 1 if int(n_elements) > 0 else 0
    if not min_pt_rows <= int(pt_rows) <= _INT32_MAX:
        raise ValueError(
            f"page_table rows must be in [{min_pt_rows}, {_INT32_MAX}], got {pt_rows}"
        )
    if not 0 <= int(page_width) <= _INT32_MAX:
        raise ValueError(
            f"page_table width must be in [0, {_INT32_MAX}], got {page_width}"
        )


def _compact_dcp_hash_reference(
    global_indices: torch.Tensor,
    page_table: torch.Tensor,
    *,
    world_size: int,
    group_records: int,
    local_page_records: int,
    request_ids: torch.Tensor | None = None,
    num_pages: int | None = None,
    max_unique: int | None = None,
    slot_offset: int = 0,
    u32_wide_pages: bool | None = None,
    scratch_indices_out: torch.Tensor | None = None,
    fill_invalid_tail: bool = True,
) -> DCPDedupCompactResult:
    """Pure-PyTorch mirror matching the CuTe hash compactor's owner-grouped first-appearance order."""
    fill_tail = bool(fill_invalid_tail)
    rows, topk, pt_rows, page_width = _validate_encode_inputs(
        global_indices,
        page_table,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=request_ids,
        num_pages=num_pages,
    )
    if (max_unique is not None and isinstance(max_unique, bool)) or isinstance(
        slot_offset, bool
    ):
        raise ValueError("max_unique and slot_offset must be non-negative integers")
    w = int(world_size)
    n = rows * topk
    _validate_hash_int32_bounds(
        group_records=group_records,
        local_page_records=local_page_records,
        pt_rows=pt_rows,
        page_width=page_width,
        n_elements=n,
    )
    cap = n if max_unique is None else int(max_unique)
    offset = int(slot_offset)
    if cap < 0 or offset < 0:
        raise ValueError("max_unique and slot_offset must be non-negative")
    if n > _INT32_MAX or offset + cap > _INT32_MAX:
        raise ValueError(
            f"slot_offset + max_unique ({offset} + {cap}) must fit in int32 scratch indices (<= {_INT32_MAX})"
        )
    if not can_use_u32_physical_key(
        world_size=w,
        num_pages=num_pages,
        local_page_records=local_page_records,
        u32_wide_pages=u32_wide_pages,
    ):
        raise ValueError(
            "sort-free hash compaction requires keys that fit in 31-bit int32 layout"
        )
    wide, _, _, owner_shift, owner_mask, _ = resolve_u32_key_layout(
        world_size=w,
        u32_wide_pages=u32_wide_pages,
    )
    device = global_indices.device
    scratch_out = _validate_scratch_indices_out(
        scratch_indices_out,
        rows=rows,
        topk=topk,
        device=device,
        inputs=(global_indices, page_table, request_ids),
    )

    if n == 0:
        scratch_res = (
            scratch_out
            if scratch_out is not None
            else torch.full((rows, topk), -1, dtype=torch.int32, device=device)
        )
        return DCPDedupCompactResult(
            unique_keys=torch.full(
                (cap,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64, device=device
            ),
            unique_count=torch.zeros((1,), dtype=torch.int32, device=device),
            total_unique=torch.zeros((1,), dtype=torch.int32, device=device),
            rank_offsets=torch.zeros((w + 1,), dtype=torch.int32, device=device),
            scratch_indices=scratch_res,
            overflow=torch.zeros((1,), dtype=torch.bool, device=device),
            slot_offset=offset,
            max_unique=cap,
            world_size=w,
            rows=rows,
            topk=topk,
            keys_sorted=False,
            tail_filled=fill_tail,
        )

    keys_u32 = _encode_keys_pytorch(
        global_indices,
        page_table,
        world_size=w,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=request_ids,
        num_pages=num_pages,
        use_u32=True,
        u32_wide_pages=wide,
    )
    valid = (keys_u32 >= 0) & (keys_u32 != DCP_DEDUP_U32_INVALID_KEY)
    if not bool(valid.any()):
        if scratch_out is not None:
            scratch_out.fill_(-1)
            scratch_res = scratch_out
        else:
            scratch_res = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
        return DCPDedupCompactResult(
            unique_keys=torch.full(
                (cap,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64, device=device
            ),
            unique_count=torch.zeros((1,), dtype=torch.int32, device=device),
            total_unique=torch.zeros((1,), dtype=torch.int32, device=device),
            rank_offsets=torch.zeros((w + 1,), dtype=torch.int32, device=device),
            scratch_indices=scratch_res,
            overflow=torch.zeros((1,), dtype=torch.bool, device=device),
            slot_offset=offset,
            max_unique=cap,
            world_size=w,
            rows=rows,
            topk=topk,
            keys_sorted=False,
            tail_filled=fill_tail,
        )

    # Stable sort preserves ascending original position among duplicate keys, so
    # each run head carries the exact minimum first-appearance position rep_pos.
    sorted_keys, orig_pos = torch.sort(keys_u32, dim=0, stable=True)
    is_valid_sorted = (sorted_keys >= 0) & (sorted_keys != DCP_DEDUP_U32_INVALID_KEY)
    if n > 1:
        is_rep = torch.cat(
            (
                is_valid_sorted[:1],
                is_valid_sorted[1:] & (sorted_keys[1:] != sorted_keys[:-1]),
            ),
            dim=0,
        )
    else:
        is_rep = is_valid_sorted

    rep_keys_u32 = sorted_keys[is_rep]
    rep_first_pos = orig_pos[is_rep].to(torch.int64)
    rep_owners = (rep_keys_u32.to(torch.int64) >> owner_shift) & owner_mask

    # Group representatives by owner, ordered by strictly ascending first appearance.
    order_key = (rep_owners << 32) | rep_first_pos
    perm = torch.argsort(order_key, stable=True)
    ordered_u32 = rep_keys_u32[perm]
    ordered_owners = rep_owners[perm]

    total_u_int = int(ordered_u32.numel())
    total_unique = torch.full((1,), total_u_int, dtype=torch.int32, device=device)
    is_overflow = total_u_int > cap
    overflow = torch.full((1,), is_overflow, dtype=torch.bool, device=device)

    unique_keys = torch.full(
        (cap,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64, device=device
    )
    if is_overflow:
        unique_count = torch.zeros((1,), dtype=torch.int32, device=device)
        rank_offsets = torch.zeros((w + 1,), dtype=torch.int32, device=device)
        if scratch_out is not None:
            scratch_out.fill_(-1)
            scratch_res = scratch_out
        else:
            scratch_res = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    else:
        ordered_i64 = _expand_u32_keys_pytorch(
            ordered_u32, world_size=w, u32_wide_pages=wide
        )
        if total_u_int > 0:
            unique_keys[:total_u_int].copy_(ordered_i64)
        rank_counts = torch.stack(
            [(ordered_owners == p).sum(dtype=torch.int32) for p in range(w)],
            dim=0,
        )
        rank_offsets = torch.cat(
            (
                torch.zeros((1,), dtype=torch.int32, device=device),
                torch.cumsum(rank_counts, dim=0, dtype=torch.int32),
            ),
            dim=0,
        )
        unique_count = rank_offsets[-1:].clone()

        inv_perm = torch.empty((total_u_int,), dtype=torch.int64, device=device)
        inv_perm[perm] = torch.arange(total_u_int, dtype=torch.int64, device=device)
        run_id_sorted = torch.cumsum(is_rep.to(torch.int64), dim=0) - 1
        safe_run = run_id_sorted.clamp(0, max(total_u_int - 1, 0))
        uid_sorted = inv_perm[safe_run]
        remap_vals = torch.where(
            is_valid_sorted,
            (uid_sorted + offset).to(torch.int32),
            torch.full_like(uid_sorted, -1, dtype=torch.int32),
        )
        if scratch_out is not None:
            scratch_flat = scratch_out.view(-1)
            scratch_flat.fill_(-1)
            scratch_flat.scatter_(0, orig_pos, remap_vals)
            scratch_res = scratch_out
        else:
            scratch_flat = torch.full((n,), -1, dtype=torch.int32, device=device)
            scratch_flat.scatter_(0, orig_pos, remap_vals)
            scratch_res = scratch_flat.view(rows, topk).contiguous()

    return DCPDedupCompactResult(
        unique_keys=unique_keys,
        unique_count=unique_count,
        total_unique=total_unique,
        rank_offsets=rank_offsets,
        scratch_indices=scratch_res,
        overflow=overflow,
        slot_offset=offset,
        max_unique=cap,
        world_size=w,
        rows=rows,
        topk=topk,
        keys_sorted=False,
        tail_filled=fill_tail,
    )


def compact_dcp_physical_keys_hash_cute(
    global_indices: torch.Tensor,
    page_table: torch.Tensor,
    *,
    world_size: int,
    group_records: int,
    local_page_records: int,
    request_ids: torch.Tensor | None = None,
    num_pages: int | None = None,
    max_unique: int | None = None,
    slot_offset: int = 0,
    u32_wide_pages: bool | None = None,
    scratch_indices_out: torch.Tensor | None = None,
    fill_invalid_tail: bool = True,
    max_blocks: int | None = None,
) -> DCPDedupCompactResult:
    """Compact physical keys using the sort-free deterministic CuTe DSL min-pos hash pipeline."""
    rows, topk, pt_rows, page_width = _validate_encode_inputs(
        global_indices,
        page_table,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=request_ids,
        num_pages=num_pages,
    )
    if (max_unique is not None and isinstance(max_unique, bool)) or isinstance(
        slot_offset, bool
    ):
        raise ValueError("max_unique and slot_offset must be non-negative integers")
    if max_blocks is not None and (
        isinstance(max_blocks, bool)
        or not isinstance(max_blocks, int)
        or max_blocks <= 0
    ):
        raise ValueError(f"max_blocks must be a positive integer, got {max_blocks!r}")
    w = int(world_size)
    n = rows * topk
    _validate_hash_int32_bounds(
        group_records=group_records,
        local_page_records=local_page_records,
        pt_rows=pt_rows,
        page_width=page_width,
        n_elements=n,
    )
    cap = n if max_unique is None else int(max_unique)
    offset = int(slot_offset)
    if cap < 0 or offset < 0:
        raise ValueError("max_unique and slot_offset must be non-negative")
    if n > _INT32_MAX or offset + cap > _INT32_MAX:
        raise ValueError(
            f"slot_offset + max_unique ({offset} + {cap}) must fit in int32 scratch indices (<= {_INT32_MAX})"
        )
    if not can_use_u32_physical_key(
        world_size=w,
        num_pages=num_pages,
        local_page_records=local_page_records,
        u32_wide_pages=u32_wide_pages,
    ):
        raise ValueError(
            "compact_dcp_physical_keys_hash_cute requires keys fitting in 31-bit int32 layout"
        )
    wide, _, _, _, _, _ = resolve_u32_key_layout(
        world_size=w,
        u32_wide_pages=u32_wide_pages,
    )
    num_chunks = (n + _HASH_CHUNK_SIZE - 1) // _HASH_CHUNK_SIZE if n > 0 else 0
    if num_chunks > _MAX_HASH_CHUNKS:
        raise ValueError(
            f"compact_dcp_physical_keys_hash_cute supports at most "
            f"{_MAX_HASH_CHUNKS * _HASH_CHUNK_SIZE} elements ({_MAX_HASH_CHUNKS} chunks), got {n}"
        )

    device = global_indices.device
    scratch_out = _validate_scratch_indices_out(
        scratch_indices_out,
        rows=rows,
        topk=topk,
        device=device,
        inputs=(global_indices, page_table, request_ids),
    )
    fill_tail = bool(fill_invalid_tail)

    if device.type != "cuda" or n == 0:
        return _compact_dcp_hash_reference(
            global_indices,
            page_table,
            world_size=w,
            group_records=group_records,
            local_page_records=local_page_records,
            request_ids=request_ids,
            num_pages=num_pages,
            max_unique=cap,
            slot_offset=offset,
            u32_wide_pages=wide,
            scratch_indices_out=scratch_out,
            fill_invalid_tail=fill_tail,
        )

    with torch.cuda.device(device):
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        visible_sms = max(1, int(get_visible_sm_count(device)))
        block_cap = (
            visible_sms if max_blocks is None else min(visible_sms, int(max_blocks))
        )

        gi_c = global_indices.contiguous()
        pt_c = (
            page_table
            if (page_table.stride(1) == 1 and page_table.stride(0) >= 0)
            else page_table.contiguous()
        )
        req_c = request_ids.contiguous() if request_ids is not None else None
        has_req = req_c is not None
        shared_pt_row = (not has_req) and (pt_rows == 1)
        gi_is_i64 = gi_c.dtype == torch.int64
        pt_is_i64 = pt_c.dtype == torch.int64
        req_is_i64 = has_req and req_c.dtype == torch.int64

        # Resolve all five compiled launchers before submitting Kernel 0 so an
        # unwarmed specialization or frozen resolution fails without recording
        # a partial clear into an active CUDA graph.
        clear_fn = _get_compiled_hash_clear(
            threads=_HASH_CLEAR_THREADS,
            device_index=dev_idx,
        )
        insert_fn = _get_compiled_hash_encode_insert(
            world_size=w,
            u32_wide_pages=wide,
            has_request_ids=has_req,
            shared_pt_row=shared_pt_row,
            gi_is_i64=gi_is_i64,
            pt_is_i64=pt_is_i64,
            req_is_i64=req_is_i64,
            threads=_HASH_ENCODE_THREADS,
            device_index=dev_idx,
        )
        count_fn = _get_compiled_hash_block_count(
            world_size=w,
            u32_wide_pages=wide,
            threads=_HASH_CHUNK_SIZE,
            device_index=dev_idx,
        )
        assign_fn = _get_compiled_hash_assign_uids(
            world_size=w,
            u32_wide_pages=wide,
            fill_invalid_tail=fill_tail,
            threads=_HASH_CHUNK_SIZE,
            device_index=dev_idx,
        )
        remap_fn = _get_compiled_hash_remap_scratch(
            threads=_HASH_REMAP_THREADS,
            device_index=dev_idx,
        )

        table_size = _hash_table_size(n)
        table = torch.empty((table_size,), dtype=torch.int64, device=device)
        table_uid = torch.empty((table_size,), dtype=torch.int32, device=device)
        pos_to_slot = torch.empty((n,), dtype=torch.int32, device=device)
        block_owner_counts = torch.empty(
            (w * num_chunks,), dtype=torch.int32, device=device
        )
        has_valid = torch.empty((1,), dtype=torch.int32, device=device)

        unique_keys = torch.empty((cap,), dtype=torch.int64, device=device)
        unique_count = torch.empty((1,), dtype=torch.int32, device=device)
        total_unique = torch.empty((1,), dtype=torch.int32, device=device)
        rank_offsets = torch.empty((w + 1,), dtype=torch.int32, device=device)
        overflow = torch.empty((1,), dtype=torch.bool, device=device)
        scratch_flat = (
            scratch_out.view(-1)
            if scratch_out is not None
            else torch.empty((n,), dtype=torch.int32, device=device)
        )

        # Kernel 0: clear open-addressed table to EMPTY_U64 and zero has_valid[0].
        num_v4 = table_size >> 1
        grid0 = _hash_grid_blocks(
            (num_v4 + _HASH_CLEAR_THREADS - 1) // _HASH_CLEAR_THREADS,
            max_blocks=block_cap,
        )
        clear_fn(
            table.data_ptr(),
            has_valid.data_ptr(),
            table_size=table_size,
            grid_x=grid0,
        )

        # Kernel 1: encode physical keys and insert (key32 << 32) | pos via CAS + MIN.
        grid1 = _hash_grid_blocks(
            (n + _HASH_ENCODE_THREADS - 1) // _HASH_ENCODE_THREADS,
            max_blocks=block_cap,
        )
        insert_fn(
            gi_c.data_ptr(),
            0 if pt_c.numel() == 0 else pt_c.data_ptr(),
            None if req_c is None else req_c.data_ptr(),
            table.data_ptr(),
            pos_to_slot.data_ptr(),
            scratch_flat.data_ptr(),
            has_valid.data_ptr(),
            n_elements=n,
            topk=topk,
            group_records=int(group_records),
            local_page_records=int(local_page_records),
            pt_rows=pt_rows,
            page_width=page_width,
            pt_row_stride=int(pt_c.stride(0)),
            num_pages=int(num_pages),
            table_size=table_size,
            grid_x=grid1,
        )

        # Kernel 2: count representatives per (owner, chunk_id) with empty-tile fast exit.
        grid2 = _hash_grid_blocks(num_chunks, max_blocks=block_cap)
        count_fn(
            table.data_ptr(),
            pos_to_slot.data_ptr(),
            has_valid.data_ptr(),
            block_owner_counts.data_ptr(),
            unique_count.data_ptr(),
            total_unique.data_ptr(),
            rank_offsets.data_ptr(),
            overflow.data_ptr(),
            n_elements=n,
            num_chunks=num_chunks,
            grid_x=grid2,
        )

        # Kernel 3: deterministic owner-grouped UID assignment + optional invalid-tail fill.
        num_out_chunks = (
            (cap + _HASH_CHUNK_SIZE - 1) // _HASH_CHUNK_SIZE if fill_tail else 1
        )
        grid3 = _hash_grid_blocks(
            max(num_chunks, num_out_chunks, 1),
            max_blocks=block_cap,
        )
        assign_fn(
            table.data_ptr(),
            pos_to_slot.data_ptr(),
            has_valid.data_ptr(),
            block_owner_counts.data_ptr(),
            table_uid.data_ptr(),
            unique_keys.data_ptr(),
            unique_count.data_ptr(),
            total_unique.data_ptr(),
            rank_offsets.data_ptr(),
            overflow.data_ptr(),
            n_elements=n,
            num_chunks=num_chunks,
            max_unique=cap,
            slot_offset=offset,
            grid_x=grid3,
        )

        # Kernel 4: remap valid scratch_indices entries from table_uid[pos_to_slot[i]].
        grid4 = _hash_grid_blocks(
            (n + _HASH_REMAP_THREADS - 1) // _HASH_REMAP_THREADS,
            max_blocks=block_cap,
        )
        remap_fn(
            pos_to_slot.data_ptr(),
            table_uid.data_ptr(),
            has_valid.data_ptr(),
            scratch_flat.data_ptr(),
            n_elements=n,
            grid_x=grid4,
        )

    return DCPDedupCompactResult(
        unique_keys=unique_keys,
        unique_count=unique_count,
        total_unique=total_unique,
        rank_offsets=rank_offsets,
        scratch_indices=(
            scratch_out if scratch_out is not None else scratch_flat.view(rows, topk)
        ),
        overflow=overflow,
        slot_offset=offset,
        max_unique=cap,
        world_size=w,
        rows=rows,
        topk=topk,
        keys_sorted=False,
        tail_filled=fill_tail,
    )


def warmup_dcp_dedup_hash_cute(
    device: torch.device | str,
    *,
    world_size: int = 3,
    has_request_ids: bool = True,
    shared_pt_row: bool | None = None,
    u32_wide_pages: bool | None = None,
    fill_invalid_tail: bool | None = None,
    indices_dtype: torch.dtype = torch.int32,
    page_table_dtype: torch.dtype = torch.int32,
    request_ids_dtype: torch.dtype = torch.int32,
) -> None:
    """Eagerly compile all five sort-free CuTe hash compaction kernels before graph capture."""
    w = int(world_size)
    wide, _, _, _, _, _ = resolve_u32_key_layout(
        world_size=w,
        u32_wide_pages=u32_wide_pages,
    )
    for arg_name, arg_dtype in (
        ("indices_dtype", indices_dtype),
        ("page_table_dtype", page_table_dtype),
        ("request_ids_dtype", request_ids_dtype),
    ):
        if arg_dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"{arg_name} must be torch.int32 or torch.int64, got {arg_dtype!r}"
            )
    dev = torch.device(device)
    if dev.type != "cuda":
        return

    with torch.cuda.device(dev):
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        _get_compiled_hash_clear(
            threads=_HASH_CLEAR_THREADS,
            device_index=dev_idx,
        )
        if has_request_ids:
            shared_variants: tuple[bool, ...] = (False,)
        elif shared_pt_row is None:
            shared_variants = (False, True)
        else:
            shared_variants = (bool(shared_pt_row),)
        for shared_flag in shared_variants:
            _get_compiled_hash_encode_insert(
                world_size=w,
                u32_wide_pages=wide,
                has_request_ids=bool(has_request_ids),
                shared_pt_row=shared_flag,
                gi_is_i64=indices_dtype == torch.int64,
                pt_is_i64=page_table_dtype == torch.int64,
                req_is_i64=(bool(has_request_ids) and request_ids_dtype == torch.int64),
                threads=_HASH_ENCODE_THREADS,
                device_index=dev_idx,
            )
        _get_compiled_hash_block_count(
            world_size=w,
            u32_wide_pages=wide,
            threads=_HASH_CHUNK_SIZE,
            device_index=dev_idx,
        )
        fill_variants: tuple[bool, ...] = (
            (False, True) if fill_invalid_tail is None else (bool(fill_invalid_tail),)
        )
        for fill_flag in fill_variants:
            _get_compiled_hash_assign_uids(
                world_size=w,
                u32_wide_pages=wide,
                fill_invalid_tail=fill_flag,
                threads=_HASH_CHUNK_SIZE,
                device_index=dev_idx,
            )
        _get_compiled_hash_remap_scratch(
            threads=_HASH_REMAP_THREADS,
            device_index=dev_idx,
        )


__all__ = [
    "_HASH_CHUNK_SIZE",
    "_HASH_CLEAR_THREADS",
    "_HASH_ENCODE_THREADS",
    "_HASH_REMAP_THREADS",
    "_HashAssignUidsLaunch",
    "_HashBlockCountLaunch",
    "_HashClearLaunch",
    "_HashEncodeInsertLaunch",
    "_HashRemapScratchLaunch",
    "_MAX_HASH_CHUNKS",
    "_MAX_HASH_GRID_BLOCKS",
    "_compact_dcp_hash_reference",
    "_get_compiled_hash_assign_uids",
    "_get_compiled_hash_block_count",
    "_get_compiled_hash_clear",
    "_get_compiled_hash_encode_insert",
    "_get_compiled_hash_remap_scratch",
    "_hash_grid_blocks",
    "_hash_table_size",
    "compact_dcp_physical_keys_hash_cute",
    "warmup_dcp_dedup_hash_cute",
]
