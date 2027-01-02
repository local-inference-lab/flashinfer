"""Contiguous Per-Rank Packed Sender-Push PCIe transport for DCP selected-KV NVFP4 gather.

Each rank keeps its paged ``KV_PAGES`` strictly rank-local in ``Memory::Device``
(never peer-mapped). For each of the 8 index-source layers (L2, L8, L14, L20,
L24, L28, L32, L36), every rank deterministically partitions each row's ``topk``
selected indices into rank-contiguous slices ``[rank_base[p], rank_base[p] + n_p)``
inside all ranks' active 13.5 MiB ping-pong ``Memory::Peer`` scratch slot
(``27 MiB`` total payload for ``max_rows=96, topk=512``), stages its owned
288 B NVFP4 records through shared memory, and blasts full-warp 32/32-lane
128 B-coalesced posted PCIe stores (``st.global.v4.u32``) per peer, followed by
``block_pair_barrier`` and packed ``scratch_indices[row, k] = row * topk +
rank_base[owner(g)] + ord_in_p`` (or ``-1`` for invalid entries).

The resulting ``[rows, 512, 288]`` uint8 buffer views zero-copy as
``[rows * 8, 64 * 288]`` for ``PreparedCompressedMLA(indexed_page_size=64,
page_table=None)`` with bit-exact ``k = 0..511`` ordering and zero inner MLA
kernel changes.

``PCIeDCPKVGather.gather_dedup`` and the physical-key compaction helpers are
exposed as direct-import APIs from ``b12x.comm.pcie.pcie_dcp_kv_gather`` rather
than ``PreparationSession``-managed surfaces in ``b12x.preparation``.
``PreparationSession`` integration for ``gather_dedup`` is not yet implemented;
callers pre-compile required kernel variants via
``PCIeDCPKVGather.prepare_dedup_kernel()`` before CUDA graph capture.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from b12x._lib.utils.device import cuda_device_context, get_visible_sm_count
from b12x.preparation.types import CollectiveRequirement, Plan, require_prepared

from ._cuda_ipc import CudaRTLibrary
from ._dcp_cute_common import signal_bytes
from ._dcp_kv_dedup_compact import (
    DCPDedupCompactResult,
    DCPL20DeltaCompactResult,
    DCP_DEDUP_INVALID_KEY,
    DCP_DEDUP_MAX_WORLD,
    DCP_DEDUP_OFF_BITS,
    DCP_DEDUP_OFF_MASK,
    DCP_DEDUP_OOB_BIT,
    DCP_DEDUP_OWNER_SHIFT,
    DCP_DEDUP_PAGE_BITS,
    DCP_DEDUP_PAGE_MASK,
    DCP_DEDUP_U32_INVALID_KEY,
    DCP_DEDUP_U32_MAX_OFF,
    DCP_DEDUP_U32_MAX_PAGES,
    DCP_DEDUP_U32_MAX_WORLD,
    DCP_DEDUP_U32_OFF_BITS,
    DCP_DEDUP_U32_OOB_BIT,
    DCP_DEDUP_U32_OWNER_SHIFT,
    DCP_DEDUP_U32_PAGE_BITS,
    DCP_DEDUP_U32_WIDE_MAX_PAGES,
    DCP_DEDUP_U32_WIDE_MAX_WORLD,
    DCP_DEDUP_U32_WIDE_OOB_BIT,
    DCP_DEDUP_U32_WIDE_OWNER_SHIFT,
    DCP_DEDUP_U32_WIDE_PAGE_BITS,
    _tensor_byte_span,
    _tensors_overlap_storage,
    can_use_u32_physical_key,
    compact_dcp_l20_delta_gpu,
    compact_dcp_physical_keys_gpu,
    compact_encoded_dcp_keys_gpu,
    encode_dcp_physical_keys_gpu,
    resolve_u32_key_layout,
    u32_max_pages_for_world_size,
    warmup_dcp_dedup_compact_triton,
)
from ._dcp_kv_dedup_hash_cute import (
    compact_dcp_physical_keys_hash_cute,
    warmup_dcp_dedup_hash_cute,
)
from ._dcp_kv_gather_cute import (
    _MAX_BLOCKS,
    _get_compiled_kv_gather,
    _get_compiled_kv_gather_dedup,
)
from .pcie_dcp_topk import (
    _IPCChannel,
    _tensor_from_cuda_pointer,
)
from .pcie_oneshot import (
    IPC_SLAB_ALIGNMENT,
    PCIeOneshotAllReduce,
    _align_up,
    _cuda_device_index,
    _current_stream_key,
    _device_guard,
    _finish_collective_runtime_setup,
    _ipc_device_scope,
    _is_current_stream_capturing as _raw_is_current_stream_capturing,
    _normalize_device,
    _OwnedSharedBuffer,
)


def _is_current_stream_capturing(device: torch.device) -> bool:
    if device.type != "cuda" or torch.compiler.is_compiling():
        return False
    return bool(_raw_is_current_stream_capturing(device))


def _current_stream_capture_id(device: torch.device) -> int | None:
    """Return the active CUDA stream capture sequence ID, or ``None`` when unavailable."""
    if (
        device.type != "cuda"
        or torch.compiler.is_compiling()
        or not torch.cuda.is_available()
    ):
        return None
    try:
        raw_stream = _current_stream_key(device)
    except Exception:
        return None
    if raw_stream is None:
        return None
    raw_int = int(raw_stream)
    # Reject non-capturable legacy handles (0, 1) and small synthetic integers
    # used by CPU unit tests; permit real driver handles and CU_STREAM_PER_THREAD (2).
    if raw_int != 2 and raw_int < 0x10000:
        return None
    try:
        import cuda.bindings.driver as cuda
    except Exception:
        return None
    try:
        ctx_err, ctx = cuda.cuCtxGetCurrent()
        if ctx_err != cuda.CUresult.CUDA_SUCCESS or ctx is None or int(ctx) == 0:
            return None
    except Exception:
        return None
    query_fn = getattr(cuda, "cuStreamGetCaptureInfo", None) or getattr(
        cuda, "cuStreamGetCaptureInfo_v2", None
    )
    if query_fn is None:
        return None
    try:
        info = query_fn(cuda.CUstream(raw_int))
    except Exception:
        return None
    if not info or len(info) < 3 or info[0] != cuda.CUresult.CUDA_SUCCESS:
        return None
    if info[1] != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
        return None
    return int(info[2])


SUPPORTED_WORLD_SIZES = (2, 3, 4, 6, 8, 9, 16)
NVFP4_LATENT_RECORD_BYTES = 288
DEFAULT_TOPK = 512
DEFAULT_MAX_ROWS = 96
DEFAULT_THREADS = 256
DEFAULT_BLOCK_LIMIT = 188
_SIGNAL_BYTES = signal_bytes(_MAX_BLOCKS)
_BOTH_SLOTS_DIRTY = -1


def _validate_gather_launch_config(
    *, threads: int, block_limit: int, world_size: int
) -> None:
    if (
        isinstance(threads, bool)
        or not isinstance(threads, int)
        or threads < world_size
        or threads < 32
        or threads > 512
        or threads % 32 != 0
    ):
        raise ValueError("threads must be a multiple of 32 in [32, 512]")
    if (
        isinstance(block_limit, bool)
        or not isinstance(block_limit, int)
        or block_limit <= 0
        or block_limit > _MAX_BLOCKS
    ):
        raise ValueError(f"block_limit must be in [1, {_MAX_BLOCKS}]")


_INT32_MAX = 0x7FFF_FFFF


def compute_gather_blocks(*, rows: int, topk: int, block_limit: int) -> int:
    """Compute a rank-invariant CUDA grid size for ``PCIeDCPKVGather``.

    For ``rows >= block_limit``, launches ``block_limit`` CTAs (1+ whole rows per CTA).
    For ``rows < block_limit``, picks an exact integer ``ctas_per_row`` in
    ``[1, min(16, topk // 32)]`` so every row receives an identical CTA count
    (zero uneven tail imbalance) while scaling small-batch (``C=1``, ``rows=1..8``)
    launches across SM120's SMs.
    """
    if rows <= 0:
        raise ValueError("rows must be positive")
    if topk <= 0 or topk % 32 != 0:
        raise ValueError("topk must be a positive multiple of 32")
    if isinstance(block_limit, bool) or not isinstance(block_limit, int):
        raise ValueError("block_limit must be a positive integer")
    limit = int(block_limit)
    if limit <= 0:
        raise ValueError("block_limit must be positive")
    if int(rows) >= limit:
        return limit
    max_cpr = min(16, max(1, int(topk) // 32))
    cpr = min(max_cpr, limit // int(rows))
    return int(rows) * max(1, cpr)


def compute_gather_launch_config(
    *,
    rows: int,
    topk: int,
    threads: int | None = None,
    block_limit: int | None = None,
    max_resident_blocks: int = _MAX_BLOCKS,
    world_size: int = 3,
) -> tuple[int, int]:
    """Select rank-invariant ``(threads, blocks)`` maximizing SM120 occupancy without tail waves.

    When ``threads`` is omitted:
    - Uses ``128`` threads (4 warps/CTA, 16-record 4.6 KiB SMEM tiles) for
      ``rows <= 32``, pairing with up to ``16`` CTAs/row at ``C=1`` (``rows=1..8``)
      to scale ``C=1 P=4`` from ``16`` CTAs to ``64`` CTAs across SM120's 188 SMs.
    - Uses ``256`` threads (8 warps/CTA, 32-record 9.2 KiB SMEM tiles) for
      ``rows > 32`` (e.g., ``rows=48/64/96`` at ``C=16``), with exact integer
      ``ctas_per_row`` (``3/2/1`` -> ``144/128/96`` CTAs) and zero tail imbalance.
    """
    if rows <= 0:
        raise ValueError("rows must be positive")
    if topk <= 0 or topk % 32 != 0:
        raise ValueError("topk must be a positive multiple of 32")
    resident_cap = min(_MAX_BLOCKS, max(1, int(max_resident_blocks)))
    if block_limit is not None and (
        isinstance(block_limit, bool) or not isinstance(block_limit, int)
    ):
        raise ValueError(f"block_limit must be in [1, {_MAX_BLOCKS}]")
    if threads is not None and (
        isinstance(threads, bool) or not isinstance(threads, int)
    ):
        raise ValueError("threads must be a multiple of 32 in [32, 512]")
    requested_block_limit = (
        min(DEFAULT_BLOCK_LIMIT, resident_cap)
        if block_limit is None
        else int(block_limit)
    )
    if threads is None:
        resolved_threads = 128 if int(rows) <= 32 else DEFAULT_THREADS
    else:
        resolved_threads = int(threads)
    _validate_gather_launch_config(
        threads=resolved_threads,
        block_limit=requested_block_limit,
        world_size=int(world_size),
    )
    resolved_block_limit = min(requested_block_limit, resident_cap)
    blocks = compute_gather_blocks(
        rows=int(rows),
        topk=int(topk),
        block_limit=resolved_block_limit,
    )
    return resolved_threads, blocks


def compute_gather_dedup_launch_config(
    *,
    max_unique: int,
    threads: int | None = None,
    block_limit: int | None = None,
    max_resident_blocks: int = _MAX_BLOCKS,
    world_size: int = 3,
) -> tuple[int, int]:
    """Select rank-invariant fixed CUDA-graph ``(threads, blocks)`` for ``gather_dedup``.

    Depends strictly on static ``max_unique`` capacity (zero host-device sync on
    actual ``unique_count``) so every rank launches the exact same CTA count for
    ``block_pair_barrier`` synchronization.
    """
    cap = int(max_unique)
    if cap < 0:
        raise ValueError(f"max_unique must be non-negative, got {max_unique}")
    resident_cap = min(_MAX_BLOCKS, max(1, int(max_resident_blocks)))
    if block_limit is not None and (
        isinstance(block_limit, bool) or not isinstance(block_limit, int)
    ):
        raise ValueError(f"block_limit must be in [1, {_MAX_BLOCKS}]")
    if threads is not None and (
        isinstance(threads, bool) or not isinstance(threads, int)
    ):
        raise ValueError("threads must be a multiple of 32 in [32, 512]")
    requested_block_limit = (
        min(DEFAULT_BLOCK_LIMIT, resident_cap)
        if block_limit is None
        else int(block_limit)
    )
    resolved_threads = 128 if threads is None else int(threads)
    _validate_gather_launch_config(
        threads=resolved_threads,
        block_limit=requested_block_limit,
        world_size=int(world_size),
    )
    resolved_block_limit = min(requested_block_limit, resident_cap)
    if cap == 0:
        blocks = 1
    elif cap <= 1024:
        blocks = min(32, resolved_block_limit)
    elif cap <= 16384:
        blocks = min(64, resolved_block_limit)
    else:
        blocks = min(96, resolved_block_limit)
    return resolved_threads, max(1, blocks)


def kv_gather_dedup_reference(
    unique_keys: torch.Tensor,
    rank_offsets: torch.Tensor,
    unique_count: torch.Tensor,
    rank_latent_caches: Sequence[torch.Tensor],
    *,
    total_slots: int,
    dst_slot_offset: int | torch.Tensor = 0,
    record_bytes: int = NVFP4_LATENT_RECORD_BYTES,
    initial_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-PyTorch reference matching ``_DCPKVGatherDedupLaunch`` bit-for-bit."""
    world_size = len(rank_latent_caches)
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"unsupported world size {world_size}")
    if unique_keys.ndim != 1 or unique_keys.dtype != torch.int64:
        raise ValueError("unique_keys must be 1D int64")
    if (
        rank_offsets.ndim != 1
        or int(rank_offsets.shape[0]) != world_size + 1
        or rank_offsets.dtype != torch.int32
    ):
        raise ValueError(f"rank_offsets must be int32 ({world_size + 1},)")
    if unique_count.numel() != 1 or unique_count.dtype != torch.int32:
        raise ValueError("unique_count must be 1-element int32")
    if total_slots <= 0:
        raise ValueError("total_slots must be positive")
    if record_bytes <= 0 or record_bytes % 16 != 0:
        raise ValueError("record_bytes must be a positive multiple of 16")

    device = unique_keys.device
    if initial_buffer is not None:
        if (
            tuple(initial_buffer.shape) != (int(total_slots), int(record_bytes))
            or initial_buffer.dtype != torch.uint8
        ):
            raise ValueError(
                f"initial_buffer must be uint8 ({total_slots}, {record_bytes})"
            )
        slab = initial_buffer.clone()
    else:
        slab = torch.zeros(
            (int(total_slots), int(record_bytes)), dtype=torch.uint8, device=device
        )

    max_unique = int(unique_keys.shape[0])
    u_total = max(0, min(int(unique_count.reshape(()).item()), max_unique))
    dst_off = (
        int(dst_slot_offset.reshape(()).item())
        if isinstance(dst_slot_offset, torch.Tensor)
        else int(dst_slot_offset)
    )
    dst_off = max(0, dst_off)
    if dst_off >= int(total_slots):
        return slab
    max_end = int(total_slots) - dst_off

    for rank in range(world_size):
        u_start = max(0, min(int(rank_offsets[rank].item()), u_total))
        u_end = max(u_start, min(int(rank_offsets[rank + 1].item()), u_total))
        u_end = min(u_end, max_end)
        u_start = min(u_start, u_end)
        if u_end <= u_start:
            continue

        cache = rank_latent_caches[rank]
        if cache.dtype != torch.uint8:
            raise ValueError(f"rank {rank} latent cache must be uint8")
        if cache.ndim == 2:
            max_recs = int(cache.shape[1]) // int(record_bytes)
            cache_pages = cache[:, : max_recs * int(record_bytes)].view(
                int(cache.shape[0]), max_recs, int(record_bytes)
            )
        elif cache.ndim == 3:
            if int(cache.shape[2]) != int(record_bytes):
                raise ValueError(f"rank {rank} latent cache record_bytes mismatch")
            max_recs = int(cache.shape[1])
            cache_pages = cache
        else:
            raise ValueError(f"rank {rank} latent cache must be 2D or 3D uint8")

        num_pages = int(cache_pages.shape[0])
        keys_slice = unique_keys[u_start:u_end]
        dst_slice = slab[dst_off + u_start : dst_off + u_end]
        dst_slice.zero_()

        valid_k = (keys_slice >= 0) & (keys_slice != DCP_DEDUP_INVALID_KEY)
        safe_k = torch.where(valid_k, keys_slice, torch.zeros_like(keys_slice))
        owner = (safe_k >> DCP_DEDUP_OWNER_SHIFT) & 0x1F
        oob = (safe_k >> DCP_DEDUP_OOB_BIT) & 1
        phys = (safe_k >> DCP_DEDUP_OFF_BITS) & DCP_DEDUP_PAGE_MASK
        off = safe_k & DCP_DEDUP_OFF_MASK
        ok = (
            valid_k
            & (owner == rank)
            & (oob == 0)
            & (phys >= 0)
            & (phys < num_pages)
            & (off >= 0)
            & (off < max_recs)
        )
        if bool(ok.any()):
            dst_slice[ok] = cache_pages[phys[ok], off[ok]]

    return slab


@dataclass(frozen=True)
class _KVGatherLayout:
    signal_bytes: int
    staging0_offset: int
    staging1_offset: int
    payload_bytes: int
    slot_bytes: int
    ping_pong_payload_bytes: int
    slab_bytes: int


def _kv_gather_layout(
    *,
    signal_bytes: int = _SIGNAL_BYTES,
    max_rows: int = DEFAULT_MAX_ROWS,
    topk: int = DEFAULT_TOPK,
    record_bytes: int = NVFP4_LATENT_RECORD_BYTES,
    world_size: int = 3,
) -> _KVGatherLayout:
    """Compute aligned ping-pong ``Memory::Peer`` slab layout for selected KV gather."""
    if signal_bytes <= 0:
        raise ValueError("signal_bytes must be positive")
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"unsupported world size {world_size}")
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    if topk <= 0 or topk % 32 != 0:
        raise ValueError("topk must be a positive multiple of 32")
    if record_bytes <= 0 or record_bytes % 16 != 0:
        raise ValueError("record_bytes must be a positive multiple of 16")

    payload_bytes = int(max_rows) * int(topk) * int(record_bytes)
    slot_bytes = _align_up(payload_bytes, IPC_SLAB_ALIGNMENT)
    staging0_offset = _align_up(int(signal_bytes), IPC_SLAB_ALIGNMENT)
    staging1_offset = staging0_offset + slot_bytes
    return _KVGatherLayout(
        signal_bytes=int(signal_bytes),
        staging0_offset=staging0_offset,
        staging1_offset=staging1_offset,
        payload_bytes=payload_bytes,
        slot_bytes=slot_bytes,
        ping_pong_payload_bytes=2 * slot_bytes,
        slab_bytes=staging1_offset + slot_bytes,
    )


def as_compressed_mla_kv_view(
    gathered_kv: torch.Tensor,
    *,
    indexed_page_size: int = 64,
) -> torch.Tensor:
    """View ``[rows, topk, record_bytes]`` gathered KV as ``[rows * pages, page_bytes]``.

    Produces a zero-copy uint8 tensor directly consumable by
    ``PreparedCompressedMLA(indexed_page_size=64, page_table=None)``.
    """
    if gathered_kv.ndim != 3 or gathered_kv.dtype != torch.uint8:
        raise ValueError("gathered_kv must be uint8 [rows, topk, record_bytes]")
    if not gathered_kv.is_contiguous():
        raise ValueError("gathered_kv must be contiguous")
    rows, topk, record_bytes = (int(v) for v in gathered_kv.shape)
    page_size = int(indexed_page_size)
    if page_size <= 0 or topk % page_size != 0:
        raise ValueError(
            f"topk ({topk}) must be a positive multiple of indexed_page_size ({page_size})"
        )
    return gathered_kv.view(rows * (topk // page_size), page_size * record_bytes)


def kv_gather_reference(
    global_indices: torch.Tensor,
    rank_latent_caches: Sequence[torch.Tensor],
    rank_page_tables: Sequence[torch.Tensor],
    *,
    group_records: int,
    local_page_records: int,
    record_bytes: int = NVFP4_LATENT_RECORD_BYTES,
    request_ids: torch.Tensor | None = None,
    initial_buffer: torch.Tensor | None = None,
    active_ranks: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch Contiguous Per-Rank Packed Sender-Push reference for DCP KV gather.

    Simulates every rank ``r in [0, world_size)`` (or ``active_ranks`` if given)
    reading strictly from its own rank-local ``rank_latent_caches[r]`` and pushing
    its owned records contiguously into ``gathered[row, rank_base[r] : rank_base[r] + n_r]``.

    Returns ``(gathered_kv, scratch_indices)`` where:
    - ``gathered_kv`` is ``uint8 [rows, topk, record_bytes]`` with each rank's
      valid records packed contiguously in ascending ``k`` order inside each row
      and trailing invalid slots ``[sum_p n_p, topk)`` left untouched.
    - ``scratch_indices`` is ``int32 [rows, topk]`` mapping each original slot
      ``(row, k)`` to its packed raw slot ``row * topk + rank_base[owner(g)] + ord_in_p``
      for valid ``global_indices[row, k] >= 0`` and ``-1`` for invalid/padding slots.
    """
    world_size = len(rank_latent_caches)
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"unsupported world size {world_size}")
    if len(rank_page_tables) != world_size:
        raise ValueError("rank_page_tables length must match rank_latent_caches")
    if global_indices.ndim != 2 or global_indices.dtype != torch.int32:
        raise ValueError("global_indices must be int32 [rows, topk]")
    if group_records <= 0 or local_page_records <= 0:
        raise ValueError("group_records and local_page_records must be positive")
    if record_bytes <= 0 or record_bytes % 16 != 0:
        raise ValueError("record_bytes must be a positive multiple of 16")

    rows, topk = (int(v) for v in global_indices.shape)
    device = global_indices.device
    if request_ids is not None:
        if (
            request_ids.ndim != 1
            or int(request_ids.shape[0]) != rows
            or request_ids.dtype != torch.int32
        ):
            raise ValueError(f"request_ids must be int32 ({rows},)")

    if initial_buffer is not None:
        if (
            tuple(initial_buffer.shape) != (rows, topk, record_bytes)
            or initial_buffer.dtype != torch.uint8
        ):
            raise ValueError(
                f"initial_buffer must be uint8 ({rows}, {topk}, {record_bytes})"
            )
        gathered = initial_buffer.clone()
    else:
        gathered = torch.zeros(
            (rows, topk, record_bytes), dtype=torch.uint8, device=device
        )

    ranks_to_run = (
        tuple(range(world_size))
        if active_ranks is None
        else tuple(int(r) for r in active_ranks)
    )
    for r in ranks_to_run:
        if not 0 <= r < world_size:
            raise ValueError(f"invalid active rank {r} for world size {world_size}")

    g_i64 = global_indices.to(torch.int64)
    valid = g_i64 >= 0
    safe_g = torch.where(valid, g_i64, torch.zeros_like(g_i64))
    global_group = torch.div(safe_g, int(group_records), rounding_mode="trunc")
    owners = torch.where(
        valid,
        global_group % world_size,
        torch.full_like(global_group, -1),
    )
    cycle = torch.div(global_group, world_size, rounding_mode="trunc")
    rem = safe_g - global_group * int(group_records)
    local_rec_all = cycle * int(group_records) + rem

    # Compute deterministic rank-contiguous destination slot within each row:
    # rank_base[r, p] = sum_{q < p} count(owners[r, :] == q),
    # ord_in_p[r, k] = count(j < k : owners[r, j] == owners[r, k]).
    per_rank_masks = [owners == p for p in range(world_size)]
    per_rank_counts = torch.stack(
        [m.sum(dim=1, dtype=torch.int64) for m in per_rank_masks], dim=1
    )  # [rows, world_size]
    rank_bases = torch.cumsum(per_rank_counts, dim=1) - per_rank_counts

    scratch_indices = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    packed_col = torch.full((rows, topk), -1, dtype=torch.int64, device=device)
    row_base_slots = (
        torch.arange(rows, dtype=torch.int64, device=device).unsqueeze(1) * topk
    )
    for p in range(world_size):
        mask_p = per_rank_masks[p]
        ord_p = torch.cumsum(mask_p.to(torch.int64), dim=1) - 1
        col_p = rank_bases[:, p : p + 1] + ord_p
        packed_col = torch.where(mask_p, col_p, packed_col)
        scratch_indices = torch.where(
            mask_p,
            (row_base_slots + col_p).to(torch.int32),
            scratch_indices,
        )

    row_ids = (
        torch.arange(rows, dtype=torch.int64, device=device)
        .unsqueeze(1)
        .expand(rows, topk)
    )

    for rank in ranks_to_run:
        cache = rank_latent_caches[rank]
        if cache.dtype != torch.uint8:
            raise ValueError(f"rank {rank} latent cache must be uint8")
        if cache.ndim == 2:
            if int(cache.shape[1]) < int(local_page_records) * int(record_bytes):
                raise ValueError(
                    f"rank {rank} latent cache page stride too small for "
                    f"{local_page_records} x {record_bytes} B"
                )
            cache_pages = cache[:, : int(local_page_records) * int(record_bytes)].view(
                int(cache.shape[0]), int(local_page_records), int(record_bytes)
            )
        elif cache.ndim == 3:
            if int(cache.shape[1]) != int(local_page_records) or int(
                cache.shape[2]
            ) != int(record_bytes):
                raise ValueError(
                    f"rank {rank} 3D latent cache must have shape "
                    f"[num_pages, {local_page_records}, {record_bytes}]"
                )
            cache_pages = cache
        else:
            raise ValueError(f"rank {rank} latent cache must be 2D or 3D")

        pt = rank_page_tables[rank]
        if pt.ndim != 2 or pt.dtype != torch.int32:
            raise ValueError(f"rank {rank} page_table must be int32 2D")
        num_pages = int(cache_pages.shape[0])
        page_width = int(pt.shape[1])
        pt_rows = int(pt.shape[0])

        owned = per_rank_masks[rank]
        if not bool(owned.any()):
            continue

        r_sel = row_ids[owned]
        dst_col = packed_col[owned]
        lrec_sel = local_rec_all[owned]
        if request_ids is not None:
            pt_r = request_ids.to(torch.int64)[r_sel]
        elif pt_rows == 1:
            pt_r = torch.zeros_like(r_sel)
        else:
            pt_r = r_sel

        lpage = torch.div(lrec_sel, int(local_page_records), rounding_mode="trunc")
        off_in_page = lrec_sel - lpage * int(local_page_records)
        in_bounds = (pt_r >= 0) & (pt_r < pt_rows) & (lpage >= 0) & (lpage < page_width)
        # Zero all owned destination slots first so any invalid page-table entry
        # deterministically writes zeros (matching the SMEM-staged kernel).
        gathered[r_sel, dst_col] = 0
        if not bool(in_bounds.any()):
            continue

        r_sel = r_sel[in_bounds]
        dst_col = dst_col[in_bounds]
        pt_r = pt_r[in_bounds]
        lpage = lpage[in_bounds]
        off_in_page = off_in_page[in_bounds]

        phys = pt[pt_r, lpage].to(torch.int64)
        phys_ok = (phys >= 0) & (phys < num_pages)
        if not bool(phys_ok.any()):
            continue

        gathered[r_sel[phys_ok], dst_col[phys_ok]] = cache_pages[
            phys[phys_ok], off_in_page[phys_ok]
        ]

    return gathered, scratch_indices


class PCIeDCPKVGather(_IPCChannel):
    """Sender-Push PCIe gather into ``27 MiB`` ping-pong ``Memory::Peer`` scratch.

    Each rank reads only locally-owned NVFP4 records from its rank-local
    ``latent_cache`` (``Memory::Device``) and pushes coalesced 16 B posted PCIe
    writes into all peers' active ping-pong scratch slot.

    Ping-pong slots strictly alternate ``0 -> 1 -> 0 -> 1`` across consecutive
    calls (matching the 8 index-source layers ``L2, L8, L14, L20, L24, L28, L32,
    L36`` so consumer MLA layers reading slot ``s`` never race with the next
    layer pushing into slot ``s ^ 1``). Inside ``capture()``, the first call in
    the capture context issues an entry ``block_pair_barrier`` so even 1-call or
    odd-call CUDA graphs are safe under back-to-back replay. Once any CUDA graph
    capture has occurred on a channel, subsequent eager calls default to issuing
    an entry ``block_pair_barrier`` (since ``CUDAGraph.replay()`` runs outside
    Python and can leave either ping-pong slot active on a peer's consumer)
    unless ``wait_for_prior_consumer`` is explicitly overridden.
    """

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        signal_ptrs: Sequence[int],
        staging0_ptrs: Sequence[int],
        staging1_ptrs: Sequence[int],
        max_rows: int = DEFAULT_MAX_ROWS,
        topk: int = DEFAULT_TOPK,
        record_bytes: int = NVFP4_LATENT_RECORD_BYTES,
        exchange_group: Optional[ProcessGroup] = None,
        ipc: Optional[CudaRTLibrary] = None,
        owned_buffers: Optional[Sequence[_OwnedSharedBuffer]] = None,
        stream_affine: bool = True,
        max_resident_blocks: int | None = None,
    ) -> None:
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(f"unsupported world size {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world size {world_size}")
        layout = _kv_gather_layout(
            signal_bytes=_SIGNAL_BYTES,
            max_rows=max_rows,
            topk=topk,
            record_bytes=record_bytes,
            world_size=world_size,
        )
        if not (
            len(signal_ptrs) == len(staging0_ptrs) == len(staging1_ptrs) == world_size
        ):
            raise ValueError("signal and staging pointers must match world size")
        signal_ints = tuple(int(ptr) for ptr in signal_ptrs)
        staging0_ints = tuple(int(ptr) for ptr in staging0_ptrs)
        staging1_ints = tuple(int(ptr) for ptr in staging1_ptrs)
        if any(ptr <= 0 or ptr % 4 != 0 for ptr in signal_ints):
            raise ValueError("signal_ptrs must be positive and 4-byte aligned")
        if any(ptr <= 0 or ptr % 16 != 0 for ptr in staging0_ints) or any(
            ptr <= 0 or ptr % 16 != 0 for ptr in staging1_ints
        ):
            raise ValueError("staging pointers must be positive and 16-byte aligned")

        device_obj = _normalize_device(device)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_rows = int(max_rows)
        self.topk = int(topk)
        self.record_bytes = int(record_bytes)
        self._layout = layout
        self._signal_ptrs = signal_ints
        self._staging_ptrs = (staging0_ints, staging1_ints)
        self._next_slot = 0
        self._last_slot: int | None = None
        self._capture_context_depth = 0
        self._capture_calls_in_ctx = 0
        self._captured_calls_in_ctx = 0
        self._active_capture_id: int | None = None
        self._capture_stream: object = None
        self._has_captured = False
        self._prepared_launchers: dict[tuple[int, bool, bool], Callable] = {}
        self._prepared_dedup_launchers: dict[
            tuple[int, bool, bool, bool], Callable
        ] = {}
        if max_resident_blocks is None:
            if device_obj.type == "cuda":
                resolved_resident = get_visible_sm_count(device_obj)
            else:
                resolved_resident = _MAX_BLOCKS
        else:
            resolved_resident = int(max_resident_blocks)
        self._max_resident_blocks = min(_MAX_BLOCKS, max(1, resolved_resident))
        scratch_shape = (self.max_rows, self.topk, self.record_bytes)
        if device_obj.type == "cuda":
            self._scratch_views = tuple(
                _tensor_from_cuda_pointer(
                    slot_ptrs[self.rank],
                    scratch_shape,
                    dtype=torch.uint8,
                    device=device_obj,
                )
                for slot_ptrs in self._staging_ptrs
            )
            slots_contiguous = (
                self._layout.slot_bytes == self._layout.payload_bytes
                and all(
                    self._staging_ptrs[1][r]
                    == self._staging_ptrs[0][r] + self._layout.slot_bytes
                    for r in range(self.world_size)
                )
            )
            self._contiguous_slab_view: torch.Tensor | None = (
                _tensor_from_cuda_pointer(
                    self._staging_ptrs[0][self.rank],
                    (2 * self.max_rows, self.topk, self.record_bytes),
                    dtype=torch.uint8,
                    device=device_obj,
                )
                if slots_contiguous
                else None
            )
        else:
            # CPU construction enables layout, validation, and ping-pong unit tests.
            self._scratch_views = ()
            self._contiguous_slab_view = None
        self._init_channel(
            device=device_obj,
            exchange_group=exchange_group,
            ipc=ipc,
            owned_buffers=owned_buffers,
            stream_affine=stream_affine,
        )

    @property
    def group(self) -> Optional[ProcessGroup]:
        """ProcessGroup alias matching other PCIe collective channels."""
        return self.exchange_group

    @property
    def next_slot(self) -> int:
        """Return the ping-pong buffer slot (0 or 1) to be used by the next call."""
        return self._next_slot

    @property
    def last_slot(self) -> int | None:
        """Return the most recently written ping-pong slot (0 or 1), or ``None`` if unknown."""
        return None if self._last_slot == _BOTH_SLOTS_DIRTY else self._last_slot

    @property
    def slot_bytes(self) -> int:
        """Byte size of a single ping-pong scratch buffer (13.5 MiB for M=96, K=512)."""
        return self._layout.slot_bytes

    @property
    def ping_pong_payload_bytes(self) -> int:
        """Total byte size of both ping-pong buffers (27 MiB for M=96, K=512)."""
        return self._layout.ping_pong_payload_bytes

    @property
    def slab_bytes(self) -> int:
        """Total ``Memory::Peer`` slab bytes including signal header and both slots."""
        return self._layout.slab_bytes

    def _clear_export_views(self) -> None:
        prepared_launchers = getattr(self, "_prepared_launchers", None)
        if prepared_launchers is not None:
            prepared_launchers.clear()
        prepared_dedup_launchers = getattr(self, "_prepared_dedup_launchers", None)
        if prepared_dedup_launchers is not None:
            prepared_dedup_launchers.clear()
        self._scratch_views = ()
        self._contiguous_slab_view = None

    def query_from_runtime(
        self,
        global_indices: torch.Tensor,
        latent_cache: torch.Tensor,
        page_table: torch.Tensor,
        *,
        group_records: int,
        local_page_records: int,
        scratch_indices: torch.Tensor | None = None,
        request_ids: torch.Tensor | None = None,
        threads: int | None = None,
        block_limit: int | None = None,
        slot: int | None = None,
        write_scratch_indices: bool = True,
    ):
        """Return an immutable ``PcieQuery`` describing this DCP KV gather call."""
        from ._owner_preparation import query_from_runtime

        return query_from_runtime(
            self,
            surface="DcpKvGather.gather",
            call={
                "global_indices": global_indices,
                "latent_cache": latent_cache,
                "page_table": page_table,
                "group_records": group_records,
                "local_page_records": local_page_records,
                "scratch_indices": scratch_indices,
                "request_ids": request_ids,
                "threads": threads,
                "block_limit": block_limit,
                "slot": slot,
                "write_scratch_indices": write_scratch_indices,
            },
        )

    def plan(
        self,
        global_indices: torch.Tensor,
        latent_cache: torch.Tensor,
        page_table: torch.Tensor,
        *,
        group_records: int,
        local_page_records: int,
        scratch_indices: torch.Tensor | None = None,
        request_ids: torch.Tensor | None = None,
        threads: int | None = None,
        block_limit: int | None = None,
        slot: int | None = None,
        write_scratch_indices: bool = True,
    ) -> Plan:
        """Declare a ``b12x.preparation.Plan`` for this DCP KV gather channel."""
        from ._owner_preparation import plan

        return plan(
            self.query_from_runtime(
                global_indices,
                latent_cache,
                page_table,
                group_records=group_records,
                local_page_records=local_page_records,
                scratch_indices=scratch_indices,
                request_ids=request_ids,
                threads=threads,
                block_limit=block_limit,
                slot=slot,
                write_scratch_indices=write_scratch_indices,
            ),
            runtime=self,
        )

    def collective(self, *, key: str) -> CollectiveRequirement:
        """Return the ``CollectiveRequirement`` for this channel's process group."""
        from ._owner_preparation import collective

        return collective(self, key=key)

    def prepare(
        self,
        session,
        global_indices: torch.Tensor,
        latent_cache: torch.Tensor,
        page_table: torch.Tensor,
        *,
        name: str,
        group_records: int,
        local_page_records: int,
        scratch_indices: torch.Tensor | None = None,
        request_ids: torch.Tensor | None = None,
        threads: int | None = None,
        block_limit: int | None = None,
        wait_for_prior_consumer: bool | None = None,
        slot: int | None = None,
        write_scratch_indices: bool = True,
        coordinator=None,
    ) -> Plan:
        """Declare and prepare a DCP KV gather plan through ``PreparationSession``."""
        from ._owner_preparation import prepared_call

        declared = self.plan(
            global_indices,
            latent_cache,
            page_table,
            group_records=group_records,
            local_page_records=local_page_records,
            scratch_indices=scratch_indices,
            request_ids=request_ids,
            threads=threads,
            block_limit=block_limit,
            slot=slot,
            write_scratch_indices=write_scratch_indices,
        )
        session.prepare(
            (
                declared.request(
                    name=name,
                    prepare_call=lambda state: prepared_call(
                        state,
                        global_indices=global_indices,
                        latent_cache=latent_cache,
                        page_table=page_table,
                        group_records=group_records,
                        local_page_records=local_page_records,
                        scratch_indices=scratch_indices,
                        request_ids=request_ids,
                        wait_for_prior_consumer=wait_for_prior_consumer,
                        slot=slot,
                        write_scratch_indices=write_scratch_indices,
                    ),
                    collective=self.collective(key=name),
                ),
            ),
            coordinator=coordinator,
        )
        return declared

    def prepare_kernel(
        self,
        *,
        threads: int | None = None,
        has_request_ids: bool = False,
        write_scratch_indices: bool = True,
    ) -> None:
        """Eagerly compile and retain CuTe DSL launchers across program-cache eviction."""
        if threads is None:
            thread_variants: tuple[int, ...] = (128, 256)
        else:
            if (
                isinstance(threads, bool)
                or not isinstance(threads, int)
                or threads < self.world_size
                or threads < 32
                or threads > 512
                or threads % 32 != 0
            ):
                raise ValueError(
                    f"threads must be a multiple of 32 in [{max(32, self.world_size)}, 512], got {threads!r}"
                )
            thread_variants = (threads,)
        if self._closed or self.device.type != "cuda":
            return
        with _device_guard(self.device):
            dev_idx = _cuda_device_index(self.device)
            for t in thread_variants:
                key = (int(t), bool(has_request_ids), bool(write_scratch_indices))
                if key in self._prepared_launchers:
                    continue
                self._prepared_launchers[key] = _get_compiled_kv_gather(
                    world_size=self.world_size,
                    rank=self.rank,
                    topk=self.topk,
                    record_bytes=self.record_bytes,
                    threads=key[0],
                    has_request_ids=key[1],
                    write_scratch_indices=key[2],
                    device_index=dev_idx,
                )

    @classmethod
    def from_exchange_group(
        cls,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_rows: int = DEFAULT_MAX_ROWS,
        topk: int = DEFAULT_TOPK,
        record_bytes: int = NVFP4_LATENT_RECORD_BYTES,
        stream_affine: bool = True,
        ipc=None,
    ) -> "PCIeDCPKVGather":
        """Allocate ``Memory::Peer`` ping-pong scratch via ``ipc`` recording allocator."""
        rank = dist.get_rank(group=exchange_group)
        world_size = dist.get_world_size(group=exchange_group)
        device_obj = _normalize_device(device)
        if device_obj.type != "cuda":
            raise ValueError("DCP KV gather requires a CUDA device")
        target_device = (
            torch.device("cuda", _cuda_device_index(device_obj))
            if device_obj.index is None
            else device_obj
        )
        ipc = CudaRTLibrary() if ipc is None else ipc
        slab: Optional[_OwnedSharedBuffer] = None
        runtime: Optional[PCIeDCPKVGather] = None
        init_error: BaseException | None = None
        with cuda_device_context(target_device):
            try:
                with _ipc_device_scope(target_device, ipc):
                    local_sms = int(get_visible_sm_count(device_obj))
                    gathered_sms = [0] * world_size
                    dist.all_gather_object(
                        gathered_sms, local_sms, group=exchange_group
                    )
                    max_resident_blocks = min(_MAX_BLOCKS, max(1, min(gathered_sms)))
                    layout = _kv_gather_layout(
                        signal_bytes=_SIGNAL_BYTES,
                        max_rows=max_rows,
                        topk=topk,
                        record_bytes=record_bytes,
                        world_size=world_size,
                    )
                    slab = PCIeOneshotAllReduce._allocate_shared_buffer(
                        exchange_group,
                        layout.slab_bytes,
                        zero_fill=True,
                        ipc=ipc,
                    )
                    try:
                        runtime = cls(
                            rank=rank,
                            world_size=world_size,
                            device=device_obj,
                            signal_ptrs=slab.peer_ptrs,
                            staging0_ptrs=tuple(
                                ptr + layout.staging0_offset for ptr in slab.peer_ptrs
                            ),
                            staging1_ptrs=tuple(
                                ptr + layout.staging1_offset for ptr in slab.peer_ptrs
                            ),
                            max_rows=max_rows,
                            topk=topk,
                            record_bytes=record_bytes,
                            exchange_group=exchange_group,
                            ipc=ipc,
                            owned_buffers=[slab],
                            stream_affine=stream_affine,
                            max_resident_blocks=max_resident_blocks,
                        )
                    except Exception as exc:
                        init_error = exc
            except Exception as exc:
                if slab is None:
                    raise
                if init_error is None:
                    init_error = exc

            def detach_shared_ownership() -> None:
                if runtime is not None:
                    runtime._detach_shared_ownership()

            _finish_collective_runtime_setup(
                owner="PCIeDCPKVGather",
                exchange_group=exchange_group,
                ipc=ipc,
                shared=slab,
                local_error=init_error,
                detach_shared_ownership=detach_shared_ownership,
                device=target_device,
            )
            assert runtime is not None
            return runtime

    @classmethod
    def from_process_group(
        cls,
        *,
        process_group: ProcessGroup,
        device: torch.device | int | str,
        max_rows: int = DEFAULT_MAX_ROWS,
        topk: int = DEFAULT_TOPK,
        record_bytes: int = NVFP4_LATENT_RECORD_BYTES,
        stream_affine: bool = True,
        ipc=None,
    ) -> "PCIeDCPKVGather":
        return cls.from_exchange_group(
            exchange_group=process_group,
            device=device,
            max_rows=max_rows,
            topk=topk,
            record_bytes=record_bytes,
            stream_affine=stream_affine,
            ipc=ipc,
        )

    def scratch_view(self, rows: int, *, slot: int) -> torch.Tensor:
        """Return this rank's ``uint8 [rows, topk, record_bytes]`` view for ``slot``.

        ``slot`` is required (``0`` or ``1``) because :meth:`gather` advances
        :attr:`next_slot` before returning: pass ``slot=channel.next_slot`` for
        pre-gather buffer reservation, or ``slot=channel.last_slot`` (or an
        explicit ``0``/``1``) to view a specific ping-pong slot.
        """
        if not 0 < rows <= self.max_rows:
            raise ValueError(f"rows must be in (0, {self.max_rows}]")
        if self._closed or not self._scratch_views:
            raise RuntimeError("scratch_view requires an open CUDA channel")
        if isinstance(slot, bool) or not isinstance(slot, int) or slot not in (0, 1):
            raise ValueError(f"slot must be 0 or 1, got {slot!r}")
        return self._scratch_views[slot][:rows]

    def mla_kv_view(
        self,
        rows: int,
        *,
        slot: int,
        indexed_page_size: int = 64,
    ) -> torch.Tensor:
        """Return zero-copy ``[rows * pages, page_bytes]`` view for ``PreparedCompressedMLA``.

        ``slot`` must be passed explicitly (``0`` or ``1``); see :meth:`scratch_view`.
        """
        return as_compressed_mla_kv_view(
            self.scratch_view(rows, slot=slot),
            indexed_page_size=indexed_page_size,
        )

    @contextmanager
    def capture(self, stream: object = None, *, plan: Plan | None = None):
        """Serialize CUDA graph capture with ping-pong slot alternation.

        The first call inside a capture context, the first recorded call of any
        CUDA graph capture sequence ID (including when multiple graphs are
        recorded inside one context or when no capture ID is available), and
        the first recorded call after an eager call in the same context issue
        an entry ``block_pair_barrier`` so single-call or odd-call graphs
        remain safe across back-to-back replays; subsequent captured calls
        within the same capture sequence alternate slots ``0 <-> 1`` with zero
        extra entry barriers.
        """
        if plan is not None:
            state = require_prepared(plan, "comm.pcie", self.device)
            state.require_runtime(self)
        if self._closed:
            raise RuntimeError("PCIeDCPKVGather is closed")
        if self._capture_context_depth:
            raise RuntimeError(
                "overlapping DCP KV gather capture contexts are not allowed"
            )
        if stream is not None and getattr(stream, "device", None) is not None:
            if _normalize_device(stream.device) != self.device:
                raise ValueError(
                    "PCIeDCPKVGather capture stream must belong to the channel device"
                )
        prev_last_slot = self._last_slot
        self._capture_context_depth = 1
        self._capture_calls_in_ctx = 0
        self._captured_calls_in_ctx = 0
        self._active_capture_id = None
        self._capture_stream = stream
        self._last_slot = (
            _BOTH_SLOTS_DIRTY if prev_last_slot == _BOTH_SLOTS_DIRTY else None
        )
        try:
            yield self
        finally:
            calls_in_ctx = self._capture_calls_in_ctx
            self._capture_context_depth = 0
            self._capture_calls_in_ctx = 0
            self._captured_calls_in_ctx = 0
            self._active_capture_id = None
            self._capture_stream = None
            if calls_in_ctx == 0:
                self._last_slot = prev_last_slot
            else:
                self._last_slot = (
                    _BOTH_SLOTS_DIRTY
                    if (self._last_slot == _BOTH_SLOTS_DIRTY or not self._has_captured)
                    else None
                )

    @contextmanager
    def _capture_prepared(self, state, stream: object = None):
        """Enter capture for a materialized ``_OwnerState`` during session priming."""
        state.require_runtime(self)
        with self.capture(stream=stream):
            yield self

    def _validate_prepared_state(
        self,
        state,
        *,
        rows: int,
        has_request_ids: bool,
        write_scratch_indices: bool,
        group_records: int,
        local_page_records: int,
        threads: int,
        blocks: int,
    ) -> None:
        state.require_runtime(self)
        if state.query.surface != "DcpKvGather.gather":
            raise ValueError(
                f"prepared plan surface {state.query.surface!r} does not match DcpKvGather.gather"
            )
        prepared_call = state.query.call
        if int(prepared_call["rows"]) != int(rows):
            raise ValueError("rows differs from the prepared DCP KV gather plan")
        if bool(prepared_call.get("has_request_ids", False)) != bool(has_request_ids):
            raise ValueError(
                "request_ids presence differs from the prepared DCP KV gather plan"
            )
        if bool(prepared_call.get("write_scratch_indices", True)) != bool(
            write_scratch_indices
        ):
            raise ValueError(
                "write_scratch_indices differs from the prepared DCP KV gather plan"
            )
        if (
            "group_records" in prepared_call
            and int(prepared_call["group_records"]) != int(group_records)
        ) or (
            "local_page_records" in prepared_call
            and int(prepared_call["local_page_records"]) != int(local_page_records)
        ):
            raise ValueError(
                "page record geometry differs from the prepared DCP KV gather plan"
            )
        if int(prepared_call["threads"]) != int(threads) or int(
            prepared_call["blocks"]
        ) != int(blocks):
            raise ValueError(
                "launch geometry differs from the prepared DCP KV gather plan"
            )

    def _run_prepared(
        self,
        state,
        global_indices: torch.Tensor,
        latent_cache: torch.Tensor,
        page_table: torch.Tensor,
        *,
        group_records: int,
        local_page_records: int,
        scratch_indices: torch.Tensor | None = None,
        request_ids: torch.Tensor | None = None,
        threads: int | None = None,
        block_limit: int | None = None,
        wait_for_prior_consumer: bool | None = None,
        slot: int | None = None,
        write_scratch_indices: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Invoke an already-materialized ``_OwnerState`` launcher during session priming."""
        state.require_runtime(self)
        if state.query.surface != "DcpKvGather.gather":
            raise ValueError(
                f"prepared plan surface {state.query.surface!r} does not match DcpKvGather.gather"
            )
        if global_indices.ndim != 2 or global_indices.dtype != torch.int32:
            raise ValueError("global_indices must be int32 [rows, topk]")
        rows = int(global_indices.shape[0])
        prepared_call = state.query.call
        if int(prepared_call["rows"]) != rows:
            raise ValueError("rows differs from the prepared DCP KV gather plan")
        resolved_threads, blocks = compute_gather_launch_config(
            rows=rows,
            topk=self.topk,
            threads=int(prepared_call["threads"]) if threads is None else threads,
            block_limit=(
                int(prepared_call["blocks"]) if block_limit is None else block_limit
            ),
            max_resident_blocks=self._max_resident_blocks,
            world_size=self.world_size,
        )
        self._validate_prepared_state(
            state,
            rows=rows,
            has_request_ids=request_ids is not None,
            write_scratch_indices=bool(write_scratch_indices),
            group_records=int(group_records),
            local_page_records=int(local_page_records),
            threads=resolved_threads,
            blocks=blocks,
        )
        return self.gather(
            global_indices,
            latent_cache,
            page_table,
            group_records=group_records,
            local_page_records=local_page_records,
            scratch_indices=scratch_indices,
            request_ids=request_ids,
            threads=resolved_threads,
            block_limit=blocks,
            wait_for_prior_consumer=wait_for_prior_consumer,
            slot=slot,
            write_scratch_indices=write_scratch_indices,
            launcher=state.launcher(),
        )

    def _plan_slot_and_entry_barrier(
        self,
        *,
        capturing: bool,
        capture_id: int | None = None,
        wait_for_prior_consumer: bool | None,
        slot: int | None = None,
    ) -> tuple[int, bool, int, int | None, int, int, int | None, bool]:
        """Compute ping-pong slot & entry barrier without mutating channel state."""
        if capturing and self._capture_context_depth <= 0:
            raise RuntimeError(
                "DCP KV gather CUDA graph capture requires an active channel.capture() context"
            )
        if slot is not None:
            if (
                isinstance(slot, bool)
                or not isinstance(slot, int)
                or slot not in (0, 1)
            ):
                raise ValueError(f"slot must be 0 or 1, got {slot!r}")
            resolved = slot
            same_as_last = (
                self._last_slot is None
                or self._last_slot == _BOTH_SLOTS_DIRTY
                or self._last_slot == resolved
            )
            next_slot_after = resolved ^ 1
        else:
            resolved = self._next_slot
            same_as_last = (
                self._last_slot == _BOTH_SLOTS_DIRTY or self._last_slot == resolved
            )
            next_slot_after = self._next_slot ^ 1
        # When capturing, a concrete capture sequence ID is required to prove
        # two calls belong to the same CUgraph recording; if capture_id is
        # unavailable (None) or changed, treat the call as a new recording
        # boundary so entry barriers are never suppressed across distinct graphs.
        new_capture_boundary = capturing and (
            capture_id is None or capture_id != self._active_capture_id
        )
        effective_captured_calls = (
            0 if new_capture_boundary else self._captured_calls_in_ctx
        )
        # Latch _has_captured permanently once any real CUDA graph capture runs on
        # this channel; never clear it back to False because subsequent
        # CUDAGraph.replay() calls execute outside Python and can leave either
        # ping-pong slot active on a peer's consumer.
        has_captured_after = self._has_captured or bool(capturing)
        if wait_for_prior_consumer is not None:
            entry_barrier = bool(wait_for_prior_consumer)
        elif self._capture_context_depth > 0:
            if capturing:
                entry_barrier = (
                    effective_captured_calls == 0 or capture_id is None or same_as_last
                )
            else:
                entry_barrier = (
                    self._capture_calls_in_ctx == 0
                    or self._has_captured
                    or same_as_last
                )
        else:
            if self._has_captured:
                entry_barrier = True
            else:
                entry_barrier = same_as_last
        last_slot_after: int | None = (
            _BOTH_SLOTS_DIRTY
            if (self._last_slot == _BOTH_SLOTS_DIRTY and not entry_barrier)
            else resolved
        )
        capture_calls_after = (
            self._capture_calls_in_ctx + 1
            if self._capture_context_depth > 0
            else self._capture_calls_in_ctx
        )
        if self._capture_context_depth > 0 and capturing:
            captured_calls_after = (
                0 if capture_id is None else effective_captured_calls + 1
            )
            active_capture_id_after: int | None = capture_id
        else:
            captured_calls_after = 0
            active_capture_id_after = None
        return (
            resolved,
            entry_barrier,
            next_slot_after,
            last_slot_after,
            capture_calls_after,
            captured_calls_after,
            active_capture_id_after,
            has_captured_after,
        )

    def _validate_no_dedup_staging_overlap(
        self,
        *,
        slot: int,
        contiguous_slab: bool,
        dst_capacity_records: int,
        operands: Sequence[tuple[str, torch.Tensor]],
    ) -> None:
        """Reject any materialized input overlapping the active destination staging slab."""
        dst_views: list[torch.Tensor] = []
        if contiguous_slab:
            if self._contiguous_slab_view is not None:
                dst_views.append(self._contiguous_slab_view)
            dst_views.extend(self._scratch_views)
            dst_base = int(self._staging_ptrs[0][self.rank])
            target_desc = "contiguous staging slab"
        else:
            if slot < len(self._scratch_views):
                dst_views.append(self._scratch_views[slot])
            if self._contiguous_slab_view is not None:
                dst_views.append(
                    self._contiguous_slab_view[
                        slot * self.max_rows : (slot + 1) * self.max_rows
                    ]
                )
            dst_base = int(self._staging_ptrs[slot][self.rank])
            target_desc = f"active staging slot {slot}"
        dst_views = [
            view
            for view in dst_views
            if not (
                hasattr(view, "fake_mode")
                or getattr(view, "is_meta", False)
                or view.device.type == "meta"
                or view.numel() == 0
            )
        ]
        dst_end = dst_base + int(dst_capacity_records) * int(self.record_bytes)

        for label, tensor in operands:
            if (
                hasattr(tensor, "fake_mode")
                or getattr(tensor, "is_meta", False)
                or tensor.device.type == "meta"
                or tensor.numel() == 0
            ):
                continue
            if any(_tensors_overlap_storage(tensor, view) for view in dst_views):
                raise ValueError(f"{label} must not overlap {target_desc}")
            span = _tensor_byte_span(tensor)
            if span is None:
                continue
            data_ptr = int(tensor.data_ptr())
            if data_ptr == 0:
                continue
            offset_bytes = int(tensor.storage_offset()) * int(tensor.element_size())
            t_lo = data_ptr + (span[0] - offset_bytes)
            t_hi = data_ptr + (span[1] - offset_bytes)
            if t_lo < dst_end and dst_base < t_hi:
                raise ValueError(f"{label} must not overlap {target_desc}")

    def gather(
        self,
        global_indices: torch.Tensor,
        latent_cache: torch.Tensor,
        page_table: torch.Tensor,
        *,
        group_records: int,
        local_page_records: int,
        scratch_indices: torch.Tensor | None = None,
        request_ids: torch.Tensor | None = None,
        threads: int | None = None,
        block_limit: int | None = None,
        wait_for_prior_consumer: bool | None = None,
        slot: int | None = None,
        write_scratch_indices: bool = True,
        plan: Plan | None = None,
        launcher=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Push locally-owned NVFP4 records contiguously to all ranks' active scratch slot.

        Args:
            global_indices: ``int32 [rows, topk]`` global selected record IDs (``< 0`` for padding).
            latent_cache: Rank-local ``uint8 [num_pages, page_stride_bytes]`` (or
                ``[num_pages, local_page_records, record_bytes]``) NVFP4 KV pool.
            page_table: ``int32 [pt_rows, page_width]`` local page table.
            group_records: Records per rank interleaving chunk (16 for L20 ratio=1,
                8 for L2/L8/L14 ratio=2).
            local_page_records: Records per local page (128 for L20 ratio=1,
                64 for L2/L8/L14 ratio=2).
            scratch_indices: Optional preallocated ``int32 [rows, topk]`` output for
                packed raw-slot addresses (``row * topk + rank_base[owner] + ord_in_p`` or ``-1``).
                Must be ``None`` when ``write_scratch_indices=False``.
            request_ids: Optional ``int32 [rows]`` request row index into ``page_table``.
            threads: Threads per CTA (multiple of 32 in ``[32, 512]``; ``None``
                auto-selects ``128`` or ``256`` to maximize SM occupancy without tail waves).
            block_limit: Maximum CTAs launched (in ``[1, 192]``; ``None`` defaults to
                ``min(DEFAULT_BLOCK_LIMIT, max_resident_blocks)``).
            wait_for_prior_consumer: Override entry ``block_pair_barrier`` behavior.
            slot: Explicit ping-pong slot (``0`` or ``1``); ``None`` uses ``next_slot``.
            write_scratch_indices: Whether to compute and write ``scratch_indices``
                (default ``True``). When ``False``, returns ``(gathered_kv, None)``.
            plan: Optional ``PreparationSession``-prepared ``Plan``; when supplied,
                executes the prepared launcher without consulting runtime compilation
                caches and defaults omitted ``threads``/``block_limit`` from the plan.
            launcher: Optional compiled/mock launcher override.

        Returns:
            ``(gathered_kv, scratch_indices)`` where ``gathered_kv`` is this rank's
            active ping-pong view ``uint8 [rows, topk, record_bytes]``.
        """
        if plan is not None and launcher is not None:
            raise ValueError("cannot pass both plan and launcher")
        if self._closed:
            raise RuntimeError("PCIeDCPKVGather is closed")
        if (
            global_indices.device != self.device
            or latent_cache.device != self.device
            or page_table.device != self.device
        ):
            raise ValueError("inputs must be on the runtime device")
        if global_indices.ndim != 2 or global_indices.dtype != torch.int32:
            raise ValueError("global_indices must be int32 [rows, topk]")
        if not global_indices.is_contiguous():
            raise ValueError("global_indices must be contiguous")
        rows, topk = (int(v) for v in global_indices.shape)
        if rows <= 0 or rows > self.max_rows:
            raise ValueError(f"rows must be in (0, {self.max_rows}]")
        if topk != self.topk:
            raise ValueError(f"topk {topk} does not match configured topk {self.topk}")

        if (
            group_records <= 0
            or group_records > _INT32_MAX
            or local_page_records <= 0
            or local_page_records > _INT32_MAX
        ):
            raise ValueError(
                f"group_records and local_page_records must be in (0, {_INT32_MAX}]"
            )

        if latent_cache.dtype != torch.uint8:
            raise ValueError("latent_cache must be uint8")
        if latent_cache.ndim == 2:
            if latent_cache.stride(1) != 1:
                raise ValueError("2D latent_cache must have unit inner stride")
            num_pages = int(latent_cache.shape[0])
            page_stride_bytes = int(latent_cache.stride(0))
            min_page_bytes = int(local_page_records) * self.record_bytes
            if int(latent_cache.shape[1]) < min_page_bytes:
                raise ValueError(
                    f"latent_cache page width ({latent_cache.shape[1]}) < "
                    f"local_page_records * record_bytes ({min_page_bytes})"
                )
        elif latent_cache.ndim == 3:
            if (
                int(latent_cache.shape[1]) != int(local_page_records)
                or int(latent_cache.shape[2]) != self.record_bytes
                or not latent_cache.is_contiguous()
            ):
                raise ValueError(
                    f"3D latent_cache must be contiguous [num_pages, "
                    f"{local_page_records}, {self.record_bytes}]"
                )
            num_pages = int(latent_cache.shape[0])
            page_stride_bytes = int(local_page_records) * self.record_bytes
        else:
            raise ValueError("latent_cache must be 2D or 3D uint8")

        if page_stride_bytes % 16 != 0:
            raise ValueError("latent_cache page_stride_bytes must be 16-byte aligned")
        if (
            self.device.type == "cuda"
            and not hasattr(latent_cache, "fake_mode")
            and latent_cache.data_ptr() % 16 != 0
        ):
            raise ValueError("latent_cache base pointer must be 16-byte aligned")

        if (
            page_table.ndim != 2
            or page_table.dtype != torch.int32
            or page_table.stride(1) != 1
            or page_table.stride(0) < 0
        ):
            raise ValueError("page_table must be int32 2D with unit inner stride")
        page_width = int(page_table.shape[1])
        if request_ids is not None:
            if (
                request_ids.device != self.device
                or request_ids.dtype != torch.int32
                or request_ids.shape != (rows,)
                or not request_ids.is_contiguous()
            ):
                raise ValueError(
                    f"request_ids must be contiguous int32 ({rows},) on {self.device}"
                )
            page_row_stride = int(page_table.stride(0))
        else:
            if page_table.shape[0] not in (1, rows):
                raise ValueError(
                    "page_table must have 1 shared row or one row per query when request_ids is None"
                )
            page_row_stride = (
                0 if page_table.shape[0] == 1 else int(page_table.stride(0))
            )

        emit_scratch_indices = bool(write_scratch_indices)
        if not emit_scratch_indices:
            if scratch_indices is not None:
                raise ValueError(
                    "scratch_indices must be None when write_scratch_indices=False"
                )
        elif scratch_indices is None:
            scratch_indices = torch.empty(
                (rows, topk), dtype=torch.int32, device=self.device
            )
        else:
            if (
                scratch_indices.device != self.device
                or scratch_indices.dtype != torch.int32
                or scratch_indices.shape != (rows, topk)
                or not scratch_indices.is_contiguous()
            ):
                raise ValueError(
                    f"scratch_indices must be contiguous int32 ({rows}, {topk}) on {self.device}"
                )

        if not self._scratch_views:
            raise RuntimeError("DCP KV gather scratch views require a CUDA device")

        if self.device.type == "cuda":
            for name, tensor in (
                ("global_indices", global_indices),
                ("page_table", page_table),
                *(
                    (("scratch_indices", scratch_indices),)
                    if scratch_indices is not None
                    else ()
                ),
                *((("request_ids", request_ids),) if request_ids is not None else ()),
            ):
                if not hasattr(tensor, "fake_mode") and tensor.data_ptr() % 4 != 0:
                    raise ValueError(f"{name} base pointer must be 4-byte aligned")

        state = None
        effective_threads = threads
        effective_block_limit = block_limit
        if plan is not None:
            state = require_prepared(plan, "comm.pcie", self.device)
            state.require_runtime(self)
            if state.query.surface != "DcpKvGather.gather":
                raise ValueError(
                    f"prepared plan surface {state.query.surface!r} does not match DcpKvGather.gather"
                )
            prepared_call = state.query.call
            if effective_threads is None:
                effective_threads = int(prepared_call["threads"])
            if effective_block_limit is None:
                effective_block_limit = int(prepared_call["blocks"])

        resolved_threads, blocks = compute_gather_launch_config(
            rows=rows,
            topk=topk,
            threads=effective_threads,
            block_limit=effective_block_limit,
            max_resident_blocks=self._max_resident_blocks,
            world_size=self.world_size,
        )
        if state is not None:
            self._validate_prepared_state(
                state,
                rows=rows,
                has_request_ids=request_ids is not None,
                write_scratch_indices=emit_scratch_indices,
                group_records=int(group_records),
                local_page_records=int(local_page_records),
                threads=resolved_threads,
                blocks=blocks,
            )
            launcher = state.launcher()
        with _device_guard(self.device):
            self._bind_stream()
            capturing = (
                _is_current_stream_capturing(self.device)
                if self.device.type == "cuda"
                else False
            )
            if (
                capturing
                and self._capture_stream is not None
                and self.device.type == "cuda"
            ):
                if _current_stream_key(self.device) != _current_stream_key(
                    self.device, self._capture_stream
                ):
                    raise ValueError(
                        "PCIeDCPKVGather capture stream must match the current CUDA stream"
                    )
            capture_id = _current_stream_capture_id(self.device) if capturing else None
            in_capture = capturing or self._capture_context_depth > 0
            (
                resolved_slot,
                entry_barrier,
                next_slot_after,
                last_slot_after,
                capture_calls_after,
                captured_calls_after,
                active_capture_id_after,
                has_captured_after,
            ) = self._plan_slot_and_entry_barrier(
                capturing=capturing,
                capture_id=capture_id,
                wait_for_prior_consumer=wait_for_prior_consumer,
                slot=slot,
            )

            if launcher is None:
                if self.device.type != "cuda":
                    raise RuntimeError("DCP KV gather launch requires a CUDA device")
                launcher_key = (
                    resolved_threads,
                    request_ids is not None,
                    emit_scratch_indices,
                )
                if launcher_key not in self._prepared_launchers:
                    if in_capture:
                        raise RuntimeError(
                            "PCIeDCPKVGather requires prepare_kernel() before CUDA graph capture"
                        )
                    self.prepare_kernel(
                        threads=resolved_threads,
                        has_request_ids=request_ids is not None,
                        write_scratch_indices=emit_scratch_indices,
                    )
                launcher = self._prepared_launchers[launcher_key]

            launcher(
                global_indices.data_ptr(),
                latent_cache.data_ptr(),
                page_table.data_ptr(),
                None if request_ids is None else request_ids.data_ptr(),
                None if scratch_indices is None else scratch_indices.data_ptr(),
                self._staging_ptrs[resolved_slot],
                self._signal_ptrs,
                rows=rows,
                group_records=int(group_records),
                local_page_records=int(local_page_records),
                page_rows=int(page_table.shape[0]),
                page_width=page_width,
                page_row_stride=page_row_stride,
                page_stride_bytes=page_stride_bytes,
                num_pages=num_pages,
                blocks=blocks,
                wait_for_prior_consumer=entry_barrier,
            )

        # Commit ping-pong slot state transactionally only after launch succeeds.
        self._next_slot = next_slot_after
        self._last_slot = last_slot_after
        self._capture_calls_in_ctx = capture_calls_after
        self._captured_calls_in_ctx = captured_calls_after
        self._active_capture_id = active_capture_id_after
        self._has_captured = has_captured_after
        return self._scratch_views[resolved_slot][:rows], scratch_indices

    def contiguous_slab_view(self) -> torch.Tensor:
        """Return contiguous 2-slot ``uint8 [2 * max_rows, topk, record_bytes]`` view."""
        if self._closed or self._contiguous_slab_view is None:
            raise RuntimeError(
                "contiguous_slab_view requires an open CUDA channel with contiguous ping-pong slots"
            )
        return self._contiguous_slab_view

    def mla_contiguous_slab_view(
        self,
        *,
        indexed_page_size: int = 64,
    ) -> torch.Tensor:
        """Return zero-copy 2-slot ``[2 * max_rows * pages, page_bytes]`` view for L20 carry MLA."""
        return as_compressed_mla_kv_view(
            self.contiguous_slab_view(),
            indexed_page_size=indexed_page_size,
        )

    def prepare_dedup_kernel(
        self,
        *,
        threads: int | None = None,
        dst_offset_from_device: bool = False,
        dst_offset_is_i64: bool = False,
        wait_flag_from_device: bool = False,
    ) -> None:
        """Eagerly compile and retain deduplicated CuTe DSL launchers before graph capture."""
        if threads is None:
            thread_variants: tuple[int, ...] = (128, 256)
        else:
            if (
                isinstance(threads, bool)
                or not isinstance(threads, int)
                or threads < self.world_size
                or threads < 32
                or threads > 512
                or threads % 32 != 0
            ):
                raise ValueError(
                    f"threads must be a multiple of 32 in [{max(32, self.world_size)}, 512], got {threads!r}"
                )
            thread_variants = (threads,)
        if self._closed or self.device.type != "cuda":
            return
        eff_dst_i64 = bool(dst_offset_is_i64) and bool(dst_offset_from_device)
        with _device_guard(self.device):
            dev_idx = _cuda_device_index(self.device)
            for t in thread_variants:
                key = (
                    int(t),
                    bool(dst_offset_from_device),
                    eff_dst_i64,
                    bool(wait_flag_from_device),
                )
                if key in self._prepared_dedup_launchers:
                    continue
                self._prepared_dedup_launchers[key] = _get_compiled_kv_gather_dedup(
                    world_size=self.world_size,
                    rank=self.rank,
                    record_bytes=self.record_bytes,
                    threads=key[0],
                    dst_offset_from_device=key[1],
                    dst_offset_is_i64=key[2],
                    wait_flag_from_device=key[3],
                    device_index=dev_idx,
                )

    def gather_dedup(
        self,
        unique_keys: torch.Tensor,
        rank_offsets: torch.Tensor,
        unique_count: torch.Tensor,
        latent_cache: torch.Tensor,
        *,
        slot: int | None = None,
        dst_slot_offset: int | torch.Tensor = 0,
        wait_for_prior_consumer: bool | torch.Tensor | None = None,
        contiguous_slab: bool = False,
        rows: int | None = None,
        threads: int | None = None,
        block_limit: int | None = None,
        launcher=None,
    ) -> torch.Tensor:
        """Push only deduplicated locally-owned NVFP4 records to all ranks with zero host sync.

        Reads ``u_start = rank_offsets[rank]`` and ``u_end = rank_offsets[rank + 1]``
        directly on device inside a fixed CUDA-graph launch grid, decodes canonical
        ``int64`` physical keys, and blasts 128 B-coalesced ``st.global.v4.u32`` stores
        to ``dst[peer] + (dst_slot_offset + u_start + tile_base) * record_bytes``
        (including this rank's own local copy), followed by ``block_pair_barrier``.

        This method is a direct-import API on ``PCIeDCPKVGather`` rather than a
        ``PreparationSession``-managed surface in ``b12x.preparation``; callers
        pre-compile required kernel variants via :meth:`prepare_dedup_kernel`
        before CUDA graph capture.

        SPMD grid invariant: ``unique_keys.shape[0]`` (``max_unique``) must be
        identical across all participating ranks (along with ``threads`` and
        ``block_limit``) because :func:`compute_gather_dedup_launch_config`
        derives the ``block_pair_barrier`` CTA grid solely from ``max_unique``.
        Mismatched per-rank ``max_unique`` values launch divergent CTA grids and
        deadlock ``block_pair_barrier``.

        Args:
            unique_keys: Contiguous ``int64 [max_unique]`` physical keys
                partitioned into owner-contiguous slices described by
                ``rank_offsets[0 : world_size + 1]``. ``max_unique`` must match
                across all ranks. Slices do not need to be globally sorted
                (``keys_sorted=False`` from the sort-free hash compactor is
                supported), and entries beyond ``unique_count`` need not be
                tail-filled because reads are bounded by ``unique_count`` and
                ``rank_offsets``.
            rank_offsets: Contiguous ``int32 [world_size + 1]`` per-rank slice bounds.
            unique_count: 1-element ``int32`` device total unique count.
            latent_cache: Rank-local ``uint8 [num_pages, page_stride_bytes]`` or
                ``[num_pages, local_page_records, record_bytes]`` NVFP4 KV cache.
            slot: Explicit ping-pong slot (``0`` or ``1``), or ``None`` to alternate
                via ``next_slot`` (must be ``None`` when ``contiguous_slab=True``).
            dst_slot_offset: Non-negative ``int`` or 1-element ``int32``/``int64``
                device tensor giving the flat record offset in the destination buffer.
            wait_for_prior_consumer: Optional ``bool`` or 1-element ``int32``/``bool``
                device tensor controlling the entry ``block_pair_barrier``.
            contiguous_slab: If ``True``, target the contiguous 2-slot slab
                ``[0, 2 * max_rows * topk)`` starting at Slot 0 (for cross-layer L20
                3-zone carry + Slot-0 overflow fallback).
            rows: Optional row count for slicing the returned single-slot view
                (ignored when ``contiguous_slab=True``).
            threads: Optional CTA thread count (multiple of 32 in ``[32, 512]``).
            block_limit: Optional maximum CTA count (in ``[1, 192]``).
            launcher: Optional compiled/mock launcher override.

        Returns:
            This rank's destination view: ``uint8 [rows_or_max_rows, topk, record_bytes]``
            in ping-pong mode or ``uint8 [2 * max_rows, topk, record_bytes]`` when
            ``contiguous_slab=True``.
        """
        if self._closed:
            raise RuntimeError("PCIeDCPKVGather is closed")
        if (
            unique_keys.device != self.device
            or rank_offsets.device != self.device
            or unique_count.device != self.device
            or latent_cache.device != self.device
        ):
            raise ValueError("inputs must be on the runtime device")
        if (
            unique_keys.ndim != 1
            or unique_keys.dtype != torch.int64
            or not unique_keys.is_contiguous()
        ):
            raise ValueError("unique_keys must be contiguous 1D int64")
        if (
            rank_offsets.ndim != 1
            or int(rank_offsets.shape[0]) != self.world_size + 1
            or rank_offsets.dtype != torch.int32
            or not rank_offsets.is_contiguous()
        ):
            raise ValueError(
                f"rank_offsets must be contiguous int32 ({self.world_size + 1},)"
            )
        if (
            unique_count.numel() != 1
            or unique_count.dtype != torch.int32
            or not unique_count.is_contiguous()
        ):
            raise ValueError("unique_count must be contiguous 1-element int32")

        if latent_cache.dtype != torch.uint8:
            raise ValueError("latent_cache must be uint8")
        if latent_cache.ndim == 2:
            if latent_cache.stride(1) != 1:
                raise ValueError("2D latent_cache must have unit inner stride")
            num_pages = int(latent_cache.shape[0])
            page_stride_bytes = int(latent_cache.stride(0))
            if int(latent_cache.shape[1]) < self.record_bytes:
                raise ValueError(
                    f"latent_cache page width ({latent_cache.shape[1]}) < record_bytes ({self.record_bytes})"
                )
            max_records_per_page = int(latent_cache.shape[1]) // self.record_bytes
        elif latent_cache.ndim == 3:
            if (
                int(latent_cache.shape[2]) != self.record_bytes
                or latent_cache.stride(2) != 1
                or latent_cache.stride(1) != self.record_bytes
            ):
                raise ValueError(
                    f"3D latent_cache must have shape [num_pages, local_page_records, {self.record_bytes}] "
                    "with contiguous inner dimensions"
                )
            num_pages = int(latent_cache.shape[0])
            max_records_per_page = int(latent_cache.shape[1])
            page_stride_bytes = int(latent_cache.stride(0))
        else:
            raise ValueError("latent_cache must be 2D or 3D uint8")

        if max_records_per_page <= 0:
            raise ValueError("latent_cache must hold at least 1 record per page")
        if page_stride_bytes % 16 != 0:
            raise ValueError("latent_cache page_stride_bytes must be 16-byte aligned")
        if (
            self.device.type == "cuda"
            and not hasattr(latent_cache, "fake_mode")
            and latent_cache.data_ptr() % 16 != 0
        ):
            raise ValueError("latent_cache base pointer must be 16-byte aligned")

        if isinstance(dst_slot_offset, torch.Tensor):
            if (
                dst_slot_offset.device != self.device
                or dst_slot_offset.numel() != 1
                or dst_slot_offset.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError(
                    "tensor dst_slot_offset must be 1-element int32/int64 on the runtime device"
                )
            dst_off_t = dst_slot_offset.contiguous()
            dst_offset_from_device = True
            dst_offset_is_i64 = dst_off_t.dtype == torch.int64
            dst_offset_scalar = 0
            dst_offset_ptr: int | None = dst_off_t.data_ptr()
        else:
            if (
                isinstance(dst_slot_offset, bool)
                or not isinstance(dst_slot_offset, int)
                or dst_slot_offset < 0
            ):
                raise ValueError(
                    f"dst_slot_offset must be a non-negative int, got {dst_slot_offset!r}"
                )
            dst_off_t = None
            dst_offset_from_device = False
            dst_offset_is_i64 = False
            dst_offset_scalar = dst_slot_offset
            dst_offset_ptr = None

        if isinstance(wait_for_prior_consumer, torch.Tensor):
            if (
                wait_for_prior_consumer.device != self.device
                or wait_for_prior_consumer.numel() != 1
                or wait_for_prior_consumer.dtype not in (torch.int32, torch.bool)
            ):
                raise ValueError(
                    "tensor wait_for_prior_consumer must be 1-element int32/bool on the runtime device"
                )
            wait_flag_from_device = True
            wait_bool_for_plan: bool | None = False
        else:
            wait_flag_from_device = False
            wait_bool_for_plan = wait_for_prior_consumer

        if contiguous_slab:
            if slot is not None:
                raise ValueError("slot must be None when contiguous_slab=True")
            if self._contiguous_slab_view is None:
                raise RuntimeError(
                    "contiguous_slab=True requires an open CUDA channel with contiguous ping-pong slots"
                )
            dst_capacity_records = 2 * self.max_rows * self.topk
        else:
            if not self._scratch_views:
                raise RuntimeError("DCP KV gather scratch views require a CUDA device")
            if rows is not None and not 0 < int(rows) <= self.max_rows:
                raise ValueError(f"rows must be in (0, {self.max_rows}]")
            dst_capacity_records = self.max_rows * self.topk

        if not dst_offset_from_device and dst_offset_scalar > dst_capacity_records:
            raise ValueError(
                f"dst_slot_offset ({dst_offset_scalar}) exceeds destination capacity "
                f"({dst_capacity_records})"
            )

        if self.device.type == "cuda":
            if (
                not hasattr(unique_keys, "fake_mode")
                and unique_keys.data_ptr() % 8 != 0
            ):
                raise ValueError("unique_keys base pointer must be 8-byte aligned")
            if (
                dst_off_t is not None
                and not hasattr(dst_off_t, "fake_mode")
                and dst_off_t.data_ptr() % (8 if dst_offset_is_i64 else 4) != 0
            ):
                align = 8 if dst_offset_is_i64 else 4
                raise ValueError(
                    f"dst_slot_offset base pointer must be {align}-byte aligned"
                )
            for name, tensor in (
                ("rank_offsets", rank_offsets),
                ("unique_count", unique_count),
                *(
                    (("wait_for_prior_consumer", wait_for_prior_consumer),)
                    if wait_flag_from_device
                    and isinstance(wait_for_prior_consumer, torch.Tensor)
                    and wait_for_prior_consumer.dtype == torch.int32
                    else ()
                ),
            ):
                if not hasattr(tensor, "fake_mode") and tensor.data_ptr() % 4 != 0:
                    raise ValueError(f"{name} base pointer must be 4-byte aligned")

        max_unique = int(unique_keys.shape[0])
        resolved_threads, blocks = compute_gather_dedup_launch_config(
            max_unique=max_unique,
            threads=threads,
            block_limit=block_limit,
            max_resident_blocks=self._max_resident_blocks,
            world_size=self.world_size,
        )

        with _device_guard(self.device):
            self._bind_stream()
            capturing = (
                _is_current_stream_capturing(self.device)
                if self.device.type == "cuda"
                else False
            )
            if (
                capturing
                and self._capture_stream is not None
                and self.device.type == "cuda"
            ):
                if _current_stream_key(self.device) != _current_stream_key(
                    self.device, self._capture_stream
                ):
                    raise ValueError(
                        "PCIeDCPKVGather capture stream must match the current CUDA stream"
                    )
            capture_id = _current_stream_capture_id(self.device) if capturing else None
            in_capture = capturing or self._capture_context_depth > 0

            if contiguous_slab:
                if capturing and self._capture_context_depth <= 0:
                    raise RuntimeError(
                        "DCP KV gather CUDA graph capture requires an active channel.capture() context"
                    )
                resolved_slot = 0
                dst_ptrs = self._staging_ptrs[0]
                if wait_flag_from_device:
                    entry_barrier = False
                elif wait_bool_for_plan is not None:
                    entry_barrier = bool(wait_bool_for_plan)
                else:
                    entry_barrier = True
                next_slot_after = self._next_slot
                last_slot_after: int | None = _BOTH_SLOTS_DIRTY
                capture_calls_after = (
                    self._capture_calls_in_ctx + 1
                    if self._capture_context_depth > 0
                    else self._capture_calls_in_ctx
                )
                if self._capture_context_depth > 0 and capturing:
                    new_capture_boundary = (
                        capture_id is None or capture_id != self._active_capture_id
                    )
                    effective_captured_calls = (
                        0 if new_capture_boundary else self._captured_calls_in_ctx
                    )
                    captured_calls_after = (
                        0 if capture_id is None else effective_captured_calls + 1
                    )
                    active_capture_id_after: int | None = capture_id
                else:
                    captured_calls_after = 0
                    active_capture_id_after = None
                has_captured_after = self._has_captured or bool(capturing)
            else:
                (
                    resolved_slot,
                    entry_barrier,
                    next_slot_after,
                    last_slot_after,
                    capture_calls_after,
                    captured_calls_after,
                    active_capture_id_after,
                    has_captured_after,
                ) = self._plan_slot_and_entry_barrier(
                    capturing=capturing,
                    capture_id=capture_id,
                    wait_for_prior_consumer=wait_bool_for_plan,
                    slot=slot,
                )
                if wait_flag_from_device:
                    entry_barrier = False
                dst_ptrs = self._staging_ptrs[resolved_slot]

            dedup_inputs: list[tuple[str, torch.Tensor]] = [
                ("unique_keys", unique_keys),
                ("rank_offsets", rank_offsets),
                ("unique_count", unique_count),
                ("latent_cache", latent_cache),
            ]
            if dst_off_t is not None:
                assert isinstance(dst_slot_offset, torch.Tensor)
                dedup_inputs.append(("dst_slot_offset", dst_slot_offset))
                if dst_off_t is not dst_slot_offset:
                    dedup_inputs.append(("dst_slot_offset", dst_off_t))
            if isinstance(wait_for_prior_consumer, torch.Tensor):
                dedup_inputs.append(
                    ("wait_for_prior_consumer", wait_for_prior_consumer)
                )
            self._validate_no_dedup_staging_overlap(
                slot=resolved_slot,
                contiguous_slab=contiguous_slab,
                dst_capacity_records=dst_capacity_records,
                operands=dedup_inputs,
            )

            if launcher is None:
                if self.device.type != "cuda":
                    raise RuntimeError(
                        "DCP KV gather_dedup launch requires a CUDA device"
                    )
                launcher_key = (
                    resolved_threads,
                    dst_offset_from_device,
                    dst_offset_is_i64,
                    wait_flag_from_device,
                )
                if launcher_key not in self._prepared_dedup_launchers:
                    if in_capture:
                        raise RuntimeError(
                            "PCIeDCPKVGather.gather_dedup requires prepare_dedup_kernel() "
                            "before CUDA graph capture"
                        )
                    self.prepare_dedup_kernel(
                        threads=resolved_threads,
                        dst_offset_from_device=dst_offset_from_device,
                        dst_offset_is_i64=dst_offset_is_i64,
                        wait_flag_from_device=wait_flag_from_device,
                    )
                launcher = self._prepared_dedup_launchers[launcher_key]

            if wait_flag_from_device:
                assert isinstance(wait_for_prior_consumer, torch.Tensor)
                wait_t = (
                    wait_for_prior_consumer.contiguous()
                    if wait_for_prior_consumer.dtype == torch.int32
                    else wait_for_prior_consumer.to(torch.int32).contiguous()
                )
                if (
                    self.device.type == "cuda"
                    and not hasattr(wait_t, "fake_mode")
                    and wait_t.data_ptr() % 4 != 0
                ):
                    raise ValueError(
                        "wait_for_prior_consumer base pointer must be 4-byte aligned"
                    )
                wait_flag_ptr: int | None = wait_t.data_ptr()
            else:
                wait_t = None
                wait_flag_ptr = None

            launcher(
                unique_keys.data_ptr(),
                rank_offsets.data_ptr(),
                unique_count.data_ptr(),
                latent_cache.data_ptr(),
                dst_offset_ptr,
                wait_flag_ptr,
                dst_ptrs,
                self._signal_ptrs,
                max_unique=max_unique,
                dst_slot_offset=dst_offset_scalar,
                dst_capacity_records=dst_capacity_records,
                page_stride_bytes=page_stride_bytes,
                num_pages=num_pages,
                max_records_per_page=max_records_per_page,
                blocks=blocks,
                wait_for_prior_consumer=entry_barrier,
            )

        self._next_slot = next_slot_after
        self._last_slot = last_slot_after
        self._capture_calls_in_ctx = capture_calls_after
        self._captured_calls_in_ctx = captured_calls_after
        self._active_capture_id = active_capture_id_after
        self._has_captured = has_captured_after
        if contiguous_slab:
            assert self._contiguous_slab_view is not None
            return self._contiguous_slab_view
        return (
            self._scratch_views[resolved_slot]
            if rows is None
            else self._scratch_views[resolved_slot][: int(rows)]
        )


__all__ = [
    "DCPDedupCompactResult",
    "DCPL20DeltaCompactResult",
    "DCP_DEDUP_INVALID_KEY",
    "DCP_DEDUP_MAX_WORLD",
    "DCP_DEDUP_OFF_BITS",
    "DCP_DEDUP_OFF_MASK",
    "DCP_DEDUP_OOB_BIT",
    "DCP_DEDUP_OWNER_SHIFT",
    "DCP_DEDUP_PAGE_BITS",
    "DCP_DEDUP_PAGE_MASK",
    "DCP_DEDUP_U32_INVALID_KEY",
    "DCP_DEDUP_U32_MAX_OFF",
    "DCP_DEDUP_U32_MAX_PAGES",
    "DCP_DEDUP_U32_MAX_WORLD",
    "DCP_DEDUP_U32_OFF_BITS",
    "DCP_DEDUP_U32_OOB_BIT",
    "DCP_DEDUP_U32_OWNER_SHIFT",
    "DCP_DEDUP_U32_PAGE_BITS",
    "DCP_DEDUP_U32_WIDE_MAX_PAGES",
    "DCP_DEDUP_U32_WIDE_MAX_WORLD",
    "DCP_DEDUP_U32_WIDE_OOB_BIT",
    "DCP_DEDUP_U32_WIDE_OWNER_SHIFT",
    "DCP_DEDUP_U32_WIDE_PAGE_BITS",
    "DEFAULT_BLOCK_LIMIT",
    "DEFAULT_MAX_ROWS",
    "DEFAULT_THREADS",
    "DEFAULT_TOPK",
    "NVFP4_LATENT_RECORD_BYTES",
    "PCIeDCPKVGather",
    "SUPPORTED_WORLD_SIZES",
    "as_compressed_mla_kv_view",
    "can_use_u32_physical_key",
    "compact_dcp_l20_delta_gpu",
    "compact_dcp_physical_keys_gpu",
    "compact_dcp_physical_keys_hash_cute",
    "compact_encoded_dcp_keys_gpu",
    "compute_gather_blocks",
    "compute_gather_dedup_launch_config",
    "compute_gather_launch_config",
    "encode_dcp_physical_keys_gpu",
    "kv_gather_dedup_reference",
    "kv_gather_reference",
    "resolve_u32_key_layout",
    "u32_max_pages_for_world_size",
    "warmup_dcp_dedup_compact_triton",
    "warmup_dcp_dedup_hash_cute",
]
