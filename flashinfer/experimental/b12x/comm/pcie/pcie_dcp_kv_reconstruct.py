"""Dynamic-``end_sp`` SM-P2P PCIe DCP Active-KV / Index Page Reconstructor.

Provides ``PCIeDCPKVReconstruct``: a zero-DMA, CUDA-graph-safe CuTe DSL P2P
channel that reads rank-local paged KV or index caches via ``page_table[0]``,
exchanges ONLY the live superpage range ``[start_sp, end_sp)`` across DCP peers
using coalesced 128-bit posted PCIe stores (``st.global.v4.u32``) +
``block_pair_barrier``, and uninterleaves all ranks' ``group_bytes`` slices
directly into the linear caller ``dst`` buffer.

Key properties:
- **Zero ``cudaMemcpyAsync`` / zero ``Node::Copy(Memory::Peer)``**
  (``USES_DMA_COPY = False``): safe to execute alongside asynchronous
  host-to-device memory transfers without copy-engine peer edges.
- **Dynamic device-scalar bounds ``[start_sp, end_sp)``**: single persistent
  CUDA-graph-safe launch that executes ``0`` loop iterations and ``0`` barriers
  when ``end_sp <= start_sp``, transfers windows fitting within
  ``shard_capacity // local_page_bytes`` in one full-slot chunk (``2`` barriers),
  and loops over larger windows in double-buffered ping-pong half-slot chunks
  (``sub_slot_stride = (shard_capacity // 2) & ~15``, falling back to
  single-slot staging when ``shard_capacity < 2 * local_page_bytes``) without
  fixed-``max_superpages`` over-transfer or transient staging allocations.
- **Per-call CTA grid override (``blocks``)**: ``reconstruct(..., blocks=...)``
  accepts an optional positive integer CTA count clamped to ``[1, self.blocks]``
  (rank-invariantly bounded by ``min_visible_sms``) so background prefetch calls
  can run with a smaller grid while delta calls use the full channel grid.
- **Disjoint ``Memory::Peer`` slab**: owns its own symmetric staging + signal
  slab allocated via ``ipc``, 100% disjoint from ``DmaAllReduce`` /
  ``prefill_collective``.
- **Retains compiled launchers across ``session.reclaim_programs()``**.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from b12x._lib.utils.device import get_visible_sm_count
from b12x.preparation.types import CollectiveRequirement, Plan, require_prepared

from ._cuda_ipc import CudaRTLibrary
from ._dcp_cute_common import signal_bytes
from ._dcp_kv_reconstruct_cute import (
    _MAX_BLOCKS,
    _get_compiled_dcp_kv_reconstruct,
)
from ._dcp_kv_reconstruct_m5_cute import (
    _M5_LOCAL_PAGE_BYTES,
    _get_compiled_dcp_kv_reconstruct_m5,
)
from .pcie_dcp_topk import _IPCChannel
from .pcie_oneshot import (
    IPC_SLAB_ALIGNMENT,
    PCIeOneshotAllReduce,
    _align_up,
    _broadcast_gather_object,
    _cuda_device_index,
    _current_stream_key,
    _device_guard,
    _finish_collective_runtime_setup,
    _ipc_device_scope,
    _is_current_stream_capturing as _raw_is_current_stream_capturing,
    _normalize_device,
    _OwnedSharedBuffer,
    _require_collective_contract,
    _run_collective_preallocation_setup,
)


def _is_current_stream_capturing(device: torch.device) -> bool:
    """Return True when ``device``'s current CUDA stream is capturing outside torch.compile."""
    if torch.compiler.is_compiling():
        return False
    return bool(_raw_is_current_stream_capturing(device))


SUPPORTED_WORLD_SIZES = (2, 3, 4, 6, 8, 9, 16)
DEFAULT_MAX_SHARD_BYTES = 8 << 20  # 8 MiB/peer slot (455 sp @ 18,432 B r=2 KV)
DEFAULT_THREADS = 256
DEFAULT_BLOCK_LIMIT = 128
SCRATCH_ALIGN = IPC_SLAB_ALIGNMENT
_SIGNAL_BYTES = signal_bytes(_MAX_BLOCKS)
_MXFP4_INDEX_DATA_BYTES_PER_REC = 64
_MXFP4_INDEX_SCALE_BYTES_PER_REC = 4
_MXFP4_INDEX_RECORD_BYTES = (
    _MXFP4_INDEX_DATA_BYTES_PER_REC + _MXFP4_INDEX_SCALE_BYTES_PER_REC
)


def _validate_planar_index_geometry(
    *,
    local_page_bytes: int,
    group_bytes: int,
    cycles_per_superpage: int,
) -> tuple[int, int, int]:
    """Validate MXFP4 planar SoA index-page geometry (64 B data + 4 B scale/rec).

    Returns ``(data_page_bytes, data_group_bytes, scale_group_bytes)``.
    """
    if local_page_bytes % _MXFP4_INDEX_RECORD_BYTES != 0:
        raise ValueError(
            f"planar_index requires local_page_bytes ({local_page_bytes}) to be a "
            f"multiple of {_MXFP4_INDEX_RECORD_BYTES}"
        )
    local_recs = local_page_bytes // _MXFP4_INDEX_RECORD_BYTES
    if local_recs <= 0 or local_recs % cycles_per_superpage != 0:
        raise ValueError(
            f"planar_index requires local_recs ({local_recs}) to be a positive "
            f"multiple of cycles_per_superpage ({cycles_per_superpage})"
        )
    group_recs = local_recs // cycles_per_superpage
    expected_group_bytes = group_recs * _MXFP4_INDEX_RECORD_BYTES
    if group_bytes != expected_group_bytes:
        raise ValueError(
            f"planar_index requires group_bytes ({group_bytes}) == "
            f"group_recs * {_MXFP4_INDEX_RECORD_BYTES} ({expected_group_bytes})"
        )
    data_page_bytes = local_recs * _MXFP4_INDEX_DATA_BYTES_PER_REC
    data_group_bytes = group_recs * _MXFP4_INDEX_DATA_BYTES_PER_REC
    scale_group_bytes = group_recs * _MXFP4_INDEX_SCALE_BYTES_PER_REC
    if data_page_bytes % 16 != 0:
        raise ValueError(
            f"planar_index requires data_page_bytes ({data_page_bytes}) to be a multiple of 16"
        )
    if data_group_bytes % 16 != 0:
        raise ValueError(
            f"planar_index requires data_group_bytes ({data_group_bytes}) to be a multiple of 16"
        )
    if scale_group_bytes % 16 != 0:
        raise ValueError(
            f"planar_index requires scale_group_bytes ({scale_group_bytes}) to be a multiple of 16"
        )
    return data_page_bytes, data_group_bytes, scale_group_bytes


def _validate_launch_config(*, threads: int, blocks: int, world_size: int) -> None:
    if threads < world_size or threads < 32 or threads > 512 or threads % 32 != 0:
        raise ValueError("threads must be a multiple of 32 in [32, 512]")
    if blocks <= 0 or blocks > _MAX_BLOCKS:
        raise ValueError(f"blocks must be in [1, {_MAX_BLOCKS}]")


@dataclass(frozen=True)
class _DCPKVReconstructLayout:
    signal_bytes: int
    staging_offset: int
    shard_capacity: int
    staging_bytes: int
    slab_bytes: int


def _dcp_kv_reconstruct_layout(
    *,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    world_size: int,
    signal_bytes: int = _SIGNAL_BYTES,
) -> _DCPKVReconstructLayout:
    """Compute aligned ``Memory::Peer`` slab layout for ``PCIeDCPKVReconstruct``."""
    if signal_bytes <= 0:
        raise ValueError("signal_bytes must be positive")
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"DCP KV reconstruct supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    if max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be positive")

    shard_capacity = _align_up(int(max_shard_bytes), SCRATCH_ALIGN)
    staging_offset = _align_up(int(signal_bytes), SCRATCH_ALIGN)
    staging_bytes = (int(world_size) - 1) * shard_capacity
    return _DCPKVReconstructLayout(
        signal_bytes=int(signal_bytes),
        staging_offset=staging_offset,
        shard_capacity=shard_capacity,
        staging_bytes=staging_bytes,
        slab_bytes=staging_offset + staging_bytes,
    )


def compute_chunk_superpages(
    *,
    shard_capacity: int,
    local_page_bytes: int,
    max_superpages: int,
) -> int:
    """Return number of superpages per chunk fitting within ``shard_capacity``."""
    if shard_capacity <= 0:
        raise ValueError("shard_capacity must be positive")
    if local_page_bytes <= 0 or local_page_bytes % 16 != 0:
        raise ValueError(
            f"local_page_bytes must be a positive multiple of 16, got {local_page_bytes}"
        )
    if local_page_bytes > shard_capacity:
        raise ValueError(
            f"local_page_bytes ({local_page_bytes}) exceeds shard_capacity ({shard_capacity})"
        )
    if max_superpages <= 0:
        raise ValueError("max_superpages must be positive")
    return min(int(max_superpages), int(shard_capacity) // int(local_page_bytes))


def compute_ping_pong_chunk_geometry(
    shard_capacity: int,
    local_page_bytes: int,
    max_superpages: int,
) -> tuple[int, int]:
    """Return ``(chunk_sp, sub_slot_stride)`` for double-buffered ping-pong staging.

    When ``shard_capacity >= 2 * local_page_bytes``, each remote sender's
    ``shard_capacity`` staging slot is split into two 16-byte-aligned half-slots
    of ``sub_slot_stride = (shard_capacity // 2) & ~15`` bytes and each chunk
    processes ``min(max_superpages, sub_slot_stride // local_page_bytes)``
    superpages. When ``shard_capacity < 2 * local_page_bytes``, falls back to
    single-slot staging with ``sub_slot_stride = 0`` and ``chunk_sp`` from
    :func:`compute_chunk_superpages`.
    """
    single_slot_chunk = compute_chunk_superpages(
        shard_capacity=shard_capacity,
        local_page_bytes=local_page_bytes,
        max_superpages=max_superpages,
    )
    cap = int(shard_capacity)
    lp_bytes = int(local_page_bytes)
    max_sp = int(max_superpages)
    if cap < 2 * lp_bytes:
        return single_slot_chunk, 0
    sub_slot_stride = (cap // 2) & ~15
    chunk_sp = min(max_sp, sub_slot_stride // lp_bytes)
    return chunk_sp, sub_slot_stride


def dcp_kv_reconstruct_reference(
    rank_caches: Sequence[torch.Tensor],
    rank_page_tables: Sequence[torch.Tensor],
    *,
    start_sp: int | torch.Tensor,
    end_sp: int | torch.Tensor,
    max_superpages: int,
    local_page_bytes: int,
    group_bytes: int,
    initial_dst: torch.Tensor | None = None,
    planar_index: bool | int = False,
) -> torch.Tensor:
    """Pure-PyTorch reference matching ``PCIeDCPKVReconstruct.reconstruct`` bit-for-bit.

    Returns a ``uint8`` view of shape ``(max_superpages, cycles, world_size, group_bytes)``
    when ``planar_index=0`` / ``False`` (AoS KV pages), or
    ``(max_superpages * world_size, local_page_bytes)`` when ``planar_index=1`` / ``True``
    (MXFP4 planar SoA index pages) or ``planar_index=2`` (FP8 64-record planar SoA index pages).
    """
    world_size = len(rank_caches)
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"DCP KV reconstruct supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    if len(rank_page_tables) != world_size:
        raise ValueError("rank_page_tables length must match rank_caches")
    max_sp = int(max_superpages)
    if max_sp <= 0:
        raise ValueError("max_superpages must be positive")
    if local_page_bytes <= 0 or local_page_bytes % 16 != 0:
        raise ValueError("local_page_bytes must be a positive multiple of 16")
    if not isinstance(planar_index, (bool, int)):
        raise TypeError(
            f"planar_index must be a bool or int in (0, 1, 2), got {type(planar_index).__name__}"
        )
    planar_mode = int(planar_index)
    if planar_mode not in (0, 1, 2):
        raise ValueError(f"planar_index must be in (0, 1, 2), got {planar_index!r}")
    if planar_mode == 2:
        if local_page_bytes != 64 * 132 or group_bytes != 132:
            raise ValueError(
                "FP8 planar_index=2 requires local_page_bytes=8448 and group_bytes=132"
            )
    elif (
        group_bytes <= 0 or group_bytes % 16 != 0 or local_page_bytes % group_bytes != 0
    ):
        raise ValueError(
            f"group_bytes ({group_bytes}) must be a positive multiple of 16 dividing local_page_bytes ({local_page_bytes})"
        )
    cycles = local_page_bytes // group_bytes
    is_planar_index = planar_mode == 1
    if is_planar_index:
        data_page_bytes, data_group_bytes, scale_group_bytes = (
            _validate_planar_index_geometry(
                local_page_bytes=local_page_bytes,
                group_bytes=group_bytes,
                cycles_per_superpage=cycles,
            )
        )
    for r in range(world_size):
        pt = rank_page_tables[r]
        if pt.ndim not in (1, 2) or (pt.ndim == 2 and pt.shape[0] != 1):
            raise ValueError(
                f"rank {r} page_table must be 1D or 2D with shape (1, width), got {tuple(pt.shape)}"
            )
        if int(pt.shape[-1]) < max_sp:
            raise ValueError(
                f"rank {r} page_table width ({pt.shape[-1]}) must be >= max_superpages ({max_sp})"
            )
    total_dst_bytes = max_sp * world_size * local_page_bytes
    device = rank_caches[0].device

    if initial_dst is not None:
        dst_u8 = initial_dst.contiguous().view(torch.uint8).reshape(-1).clone()
        if int(dst_u8.numel()) < total_dst_bytes:
            raise ValueError(
                f"initial_dst bytes ({dst_u8.numel()}) < required ({total_dst_bytes})"
            )
    else:
        dst_u8 = torch.zeros((total_dst_bytes,), dtype=torch.uint8, device=device)

    s0 = int(start_sp.item()) if isinstance(start_sp, torch.Tensor) else int(start_sp)
    e0 = int(end_sp.item()) if isinstance(end_sp, torch.Tensor) else int(end_sp)
    s0 = max(0, min(max_sp, s0))
    e0 = max(0, min(max_sp, e0))

    if planar_mode == 2:
        # GLM-5.4 FP8 planar unpooled index page: 64 * 128 B FP8 keys + 64 * 4 B FP32 scales.
        data_page_bytes = 64 * 128
        data_group_bytes = 128
        scale_group_bytes = 4
        dst_pages = dst_u8[:total_dst_bytes].view(max_sp * world_size, local_page_bytes)
        if e0 <= s0:
            return dst_pages
        for r in range(world_size):
            cache_flat = rank_caches[r].contiguous().view(torch.uint8).reshape(-1)
            num_pages = int(cache_flat.numel()) // local_page_bytes
            cache_pages = cache_flat[: num_pages * local_page_bytes].view(
                num_pages, local_page_bytes
            )
            pt = rank_page_tables[r]
            pt_row = pt[0] if pt.ndim == 2 else pt
            for sp in range(s0, e0):
                phys = int(pt_row[sp].item())
                valid = 0 <= phys < num_pages
                if valid:
                    src_page = cache_pages[phys]
                    src_data = src_page[:data_page_bytes].view(cycles, data_group_bytes)
                    src_scale = src_page[data_page_bytes:].view(
                        cycles, scale_group_bytes
                    )
                for cycle in range(cycles):
                    global_group = cycle * world_size + r
                    out_page = sp * world_size + (global_group // cycles)
                    out_grp = global_group % cycles
                    dst_data_off = out_grp * data_group_bytes
                    dst_scale_off = data_page_bytes + out_grp * scale_group_bytes
                    if valid:
                        dst_pages[
                            out_page, dst_data_off : dst_data_off + data_group_bytes
                        ].copy_(src_data[cycle])
                        dst_pages[
                            out_page, dst_scale_off : dst_scale_off + scale_group_bytes
                        ].copy_(src_scale[cycle])
                    else:
                        dst_pages[
                            out_page, dst_data_off : dst_data_off + data_group_bytes
                        ].zero_()
                        dst_pages[
                            out_page, dst_scale_off : dst_scale_off + scale_group_bytes
                        ].zero_()
        return dst_pages

    if is_planar_index:
        dst_pages = dst_u8[:total_dst_bytes].view(max_sp * world_size, local_page_bytes)
        if e0 <= s0:
            return dst_pages
        for r in range(world_size):
            cache_flat = rank_caches[r].contiguous().view(torch.uint8).reshape(-1)
            num_pages = int(cache_flat.numel()) // local_page_bytes
            cache_pages = cache_flat[: num_pages * local_page_bytes].view(
                num_pages, local_page_bytes
            )
            pt = rank_page_tables[r]
            pt_row = pt[0] if pt.ndim == 2 else pt
            for sp in range(s0, e0):
                phys = int(pt_row[sp].item())
                valid = 0 <= phys < num_pages
                if valid:
                    src_page = cache_pages[phys]
                    src_data = src_page[:data_page_bytes].view(cycles, data_group_bytes)
                    src_scale = src_page[data_page_bytes:].view(
                        cycles, scale_group_bytes
                    )
                for cycle in range(cycles):
                    global_group = cycle * world_size + r
                    out_page = sp * world_size + (global_group // cycles)
                    out_grp = global_group % cycles
                    dst_data_off = out_grp * data_group_bytes
                    dst_scale_off = data_page_bytes + out_grp * scale_group_bytes
                    if valid:
                        dst_pages[
                            out_page, dst_data_off : dst_data_off + data_group_bytes
                        ].copy_(src_data[cycle])
                        dst_pages[
                            out_page, dst_scale_off : dst_scale_off + scale_group_bytes
                        ].copy_(src_scale[cycle])
                    else:
                        dst_pages[
                            out_page, dst_data_off : dst_data_off + data_group_bytes
                        ].zero_()
                        dst_pages[
                            out_page, dst_scale_off : dst_scale_off + scale_group_bytes
                        ].zero_()
        return dst_pages

    dst_view = dst_u8[:total_dst_bytes].view(max_sp, cycles, world_size, group_bytes)
    if e0 <= s0:
        return dst_view

    for r in range(world_size):
        cache_flat = rank_caches[r].contiguous().view(torch.uint8).reshape(-1)
        num_pages = int(cache_flat.numel()) // local_page_bytes
        cache_pages = cache_flat[: num_pages * local_page_bytes].view(
            num_pages, cycles, group_bytes
        )
        pt = rank_page_tables[r]
        pt_row = pt[0] if pt.ndim == 2 else pt
        for sp in range(s0, e0):
            phys = int(pt_row[sp].item())
            if 0 <= phys < num_pages:
                dst_view[sp, :, r, :].copy_(cache_pages[phys])
            else:
                dst_view[sp, :, r, :].zero_()
    return dst_view


class PCIeDCPKVReconstruct(_IPCChannel):
    """Dynamic-``(start_sp, end_sp)`` CuTe DSL SM-P2P DCP page reconstructor.

    Uses zero ``dma_copy`` / ``cudaMemcpyAsync`` transfers and zero auxiliary
    streams, making it safe alongside asynchronous host-to-device transfers,
    subgroup DCP (e.g. ``TP=4 DCP=2``), and CUDA graph capture/replay up to
    1M context.
    """

    DYNAMIC_DCP_KV_RECONSTRUCT = True
    USES_DMA_COPY = False

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
        signal_ptrs: Sequence[int],
        staging_ptrs: Sequence[int],
        exchange_group: Optional[ProcessGroup] = None,
        ipc: Optional[CudaRTLibrary] = None,
        owned_buffers: Optional[Sequence[_OwnedSharedBuffer]] = None,
        threads: int = DEFAULT_THREADS,
        blocks: int | None = None,
        stream_affine: bool = False,
    ) -> None:
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"DCP KV reconstruct supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world size {world_size}")
        layout = _dcp_kv_reconstruct_layout(
            max_shard_bytes=max_shard_bytes,
            world_size=world_size,
            signal_bytes=_SIGNAL_BYTES,
        )
        if len(signal_ptrs) != world_size or len(staging_ptrs) != world_size:
            raise ValueError("signal and staging pointers must match world size")
        signal_ints = tuple(int(ptr) for ptr in signal_ptrs)
        staging_ints = tuple(int(ptr) for ptr in staging_ptrs)
        if any(ptr <= 0 or ptr % 4 != 0 for ptr in signal_ints):
            raise ValueError("signal_ptrs must be positive and 4-byte aligned")
        if any(ptr <= 0 or ptr % 16 != 0 for ptr in staging_ints):
            raise ValueError("staging_ptrs must be positive and 16-byte aligned")

        device_obj = _normalize_device(device)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_shard_bytes = int(max_shard_bytes)
        self._layout = layout
        self._signal_ptrs = signal_ints
        self._staging_ptrs = staging_ints
        self._threads = int(threads)
        if blocks is None:
            if device_obj.type == "cuda":
                resolved_blocks = min(
                    DEFAULT_BLOCK_LIMIT,
                    max(1, int(get_visible_sm_count(device_obj))),
                )
            else:
                resolved_blocks = DEFAULT_BLOCK_LIMIT
        else:
            resolved_blocks = int(blocks)
        _validate_launch_config(
            threads=self._threads,
            blocks=resolved_blocks,
            world_size=self.world_size,
        )
        self._blocks = resolved_blocks
        self._capture_context_depth = 0
        self._capture_stream: object = None
        self._prepared_launchers: dict[tuple[bool, bool], Callable] = {}
        self._prepared_m5_launchers: dict[bool, Callable] = {}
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
    def shard_capacity(self) -> int:
        """Maximum aligned per-peer staging slot byte capacity."""
        return self._layout.shard_capacity

    @property
    def slab_bytes(self) -> int:
        """Total ``Memory::Peer`` slab bytes including signal header and staging."""
        return self._layout.slab_bytes

    @property
    def blocks(self) -> int:
        """Maximum rank-invariant CTA grid size for race-free per-CTA barriers."""
        return self._blocks

    @property
    def threads(self) -> int:
        """Threads per CTA."""
        return self._threads

    def _resolve_launch_blocks(self, blocks: int | None) -> int:
        """Validate and clamp a per-call CTA grid override into ``[1, self._blocks]``."""
        if blocks is None:
            return self._blocks
        if isinstance(blocks, bool) or not isinstance(blocks, int) or blocks <= 0:
            raise ValueError(f"blocks must be a positive int or None, got {blocks!r}")
        return min(int(blocks), self._blocks)

    def chunk_sp_for(self, *, local_page_bytes: int, max_superpages: int) -> int:
        """Return superpages processed per chunk for ``local_page_bytes``."""
        chunk_sp, _ = compute_ping_pong_chunk_geometry(
            self.shard_capacity,
            local_page_bytes,
            max_superpages,
        )
        return chunk_sp

    @classmethod
    def from_exchange_group(
        cls,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
        ipc=None,
        threads: int = DEFAULT_THREADS,
        block_limit: int | None = None,
        stream_affine: bool = False,
    ) -> "PCIeDCPKVReconstruct":
        """Allocate symmetric ``Memory::Peer`` staging via ``ipc`` recording allocator."""
        rank = dist.get_rank(group=exchange_group)
        world_size = dist.get_world_size(group=exchange_group)
        device_obj = _normalize_device(device)
        if device_obj.type != "cuda":
            raise ValueError("PCIeDCPKVReconstruct requires a CUDA device")
        target_device = (
            torch.device("cuda", _cuda_device_index(device_obj))
            if device_obj.index is None
            else device_obj
        )
        supplied_ipc = ipc
        cap = DEFAULT_BLOCK_LIMIT if block_limit is None else int(block_limit)

        def _prepare():
            prepared_ipc = CudaRTLibrary() if supplied_ipc is None else supplied_ipc
            with _device_guard(device_obj):
                with _ipc_device_scope(target_device, prepared_ipc):
                    local_sms = int(get_visible_sm_count(device_obj))
            _validate_launch_config(
                threads=int(threads),
                blocks=1,
                world_size=world_size,
            )
            layout = _dcp_kv_reconstruct_layout(
                max_shard_bytes=max_shard_bytes,
                world_size=world_size,
                signal_bytes=_SIGNAL_BYTES,
            )
            return prepared_ipc, local_sms, layout

        ipc, local_sms, layout = _run_collective_preallocation_setup(
            owner="PCIeDCPKVReconstruct",
            exchange_group=exchange_group,
            setup=_prepare,
        )
        slab: Optional[_OwnedSharedBuffer] = None
        runtime: Optional[PCIeDCPKVReconstruct] = None
        init_error: BaseException | None = None
        with _device_guard(device_obj):
            gathered_sms = [
                int(v) for v in _broadcast_gather_object(local_sms, exchange_group)
            ]
            fixed_blocks = min(_MAX_BLOCKS, cap, max(1, min(gathered_sms)))
            _require_collective_contract(
                owner="PCIeDCPKVReconstruct",
                exchange_group=exchange_group,
                contract=(
                    world_size,
                    int(max_shard_bytes),
                    int(threads),
                    cap,
                    fixed_blocks,
                    layout.shard_capacity,
                    layout.slab_bytes,
                ),
            )
            _validate_launch_config(
                threads=int(threads),
                blocks=fixed_blocks,
                world_size=world_size,
            )
            try:
                with _ipc_device_scope(target_device, ipc):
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
                            max_shard_bytes=max_shard_bytes,
                            signal_ptrs=slab.peer_ptrs,
                            staging_ptrs=tuple(
                                ptr + layout.staging_offset for ptr in slab.peer_ptrs
                            ),
                            exchange_group=exchange_group,
                            ipc=ipc,
                            owned_buffers=[slab],
                            threads=threads,
                            blocks=fixed_blocks,
                            stream_affine=stream_affine,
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
                owner="PCIeDCPKVReconstruct",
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
        max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
        ipc=None,
        threads: int = DEFAULT_THREADS,
        block_limit: int | None = None,
        stream_affine: bool = False,
    ) -> "PCIeDCPKVReconstruct":
        return cls.from_exchange_group(
            exchange_group=process_group,
            device=device,
            max_shard_bytes=max_shard_bytes,
            ipc=ipc,
            threads=threads,
            block_limit=block_limit,
            stream_affine=stream_affine,
        )

    def query_from_runtime(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        dst: torch.Tensor,
        start_sp: torch.Tensor,
        end_sp: torch.Tensor,
        *,
        max_superpages: int,
        local_page_bytes: int,
        group_bytes: int,
        planar_index: bool | int = False,
    ):
        """Return an immutable ``PcieQuery`` describing this DCP KV reconstruct call."""
        from ._owner_preparation import query_from_runtime

        return query_from_runtime(
            self,
            surface="DcpKvReconstruct.reconstruct",
            call={
                "cache": cache,
                "page_table": page_table,
                "dst": dst,
                "start_sp": start_sp,
                "end_sp": end_sp,
                "max_superpages": max_superpages,
                "local_page_bytes": local_page_bytes,
                "group_bytes": group_bytes,
                "planar_index": planar_index,
            },
        )

    def plan(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        dst: torch.Tensor,
        start_sp: torch.Tensor,
        end_sp: torch.Tensor,
        *,
        max_superpages: int,
        local_page_bytes: int,
        group_bytes: int,
        planar_index: bool | int = False,
    ) -> Plan:
        """Declare a ``b12x.preparation.Plan`` for this DCP KV reconstruct channel."""
        from ._owner_preparation import plan

        return plan(
            self.query_from_runtime(
                cache,
                page_table,
                dst,
                start_sp,
                end_sp,
                max_superpages=max_superpages,
                local_page_bytes=local_page_bytes,
                group_bytes=group_bytes,
                planar_index=planar_index,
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
        cache: torch.Tensor,
        page_table: torch.Tensor,
        dst: torch.Tensor,
        start_sp: torch.Tensor,
        end_sp: torch.Tensor,
        *,
        name: str,
        max_superpages: int,
        local_page_bytes: int,
        group_bytes: int,
        planar_index: bool | int = False,
        blocks: int | None = None,
        coordinator=None,
    ) -> Plan:
        """Declare and prepare a DCP KV reconstruct plan through ``PreparationSession``.

        ``blocks`` governs only the priming call executed during preparation; it is not
        retained in the returned ``Plan``. Callers that require a reduced CTA grid at
        runtime must pass ``blocks`` explicitly to ``reconstruct(..., plan=plan)``.
        """
        from ._owner_preparation import prepared_call

        self._resolve_launch_blocks(blocks)
        declared = self.plan(
            cache,
            page_table,
            dst,
            start_sp,
            end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
            planar_index=planar_index,
        )
        session.prepare(
            (
                declared.request(
                    name=name,
                    prepare_call=lambda state: prepared_call(
                        state,
                        cache=cache,
                        page_table=page_table,
                        dst=dst,
                        start_sp=start_sp,
                        end_sp=end_sp,
                        max_superpages=max_superpages,
                        local_page_bytes=local_page_bytes,
                        group_bytes=group_bytes,
                        planar_index=planar_index,
                        blocks=blocks,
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
        bounds_i64: bool = False,
        planar_index: bool | int = False,
    ) -> None:
        """Eagerly compile and retain the CuTe DSL kernel across program-cache eviction."""
        if not isinstance(planar_index, (bool, int)):
            raise TypeError(
                f"planar_index must be a bool or int in (0, 1, 2), got {type(planar_index).__name__}"
            )
        planar_mode = int(planar_index)
        if planar_mode not in (0, 1, 2):
            raise ValueError(f"planar_index must be in (0, 1, 2), got {planar_index!r}")
        if self._closed or self.device.type != "cuda":
            return
        key = (bool(bounds_i64), planar_mode)
        if key in self._prepared_launchers:
            return
        with _device_guard(self.device):
            self._prepared_launchers[key] = _get_compiled_dcp_kv_reconstruct(
                world_size=self.world_size,
                rank=self.rank,
                threads=self._threads,
                bounds_i64=key[0],
                planar_index=key[1],
                device_index=_cuda_device_index(self.device),
            )

    def _clear_export_views(self) -> None:
        prepared_launchers = getattr(self, "_prepared_launchers", None)
        if prepared_launchers is not None:
            prepared_launchers.clear()
        m5_launchers = getattr(self, "_prepared_m5_launchers", None)
        if m5_launchers is not None:
            m5_launchers.clear()

    @contextmanager
    def capture(self, stream: object = None, *, plan: Plan | None = None):
        """Retain the channel while recording a CUDA graph."""
        if plan is not None:
            state = require_prepared(plan, "comm.pcie", self.device)
            state.require_runtime(self)
        if self._closed:
            raise RuntimeError("PCIeDCPKVReconstruct is closed")
        if self._capture_context_depth:
            raise RuntimeError(
                "overlapping PCIeDCPKVReconstruct capture contexts are not allowed"
            )
        if stream is not None and getattr(stream, "device", None) is not None:
            if _normalize_device(stream.device) != self.device:
                raise ValueError(
                    "PCIeDCPKVReconstruct capture stream must belong to the channel device"
                )
        self._capture_context_depth = 1
        self._capture_stream = stream
        try:
            yield self
        finally:
            self._capture_context_depth = 0
            self._capture_stream = None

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
        bounds_i64: bool,
        planar_index: bool | int,
        max_superpages: int,
        local_page_bytes: int,
        group_bytes: int,
    ) -> None:
        state.require_runtime(self)
        if state.query.surface != "DcpKvReconstruct.reconstruct":
            raise ValueError(
                f"prepared plan surface {state.query.surface!r} does not match DcpKvReconstruct.reconstruct"
            )
        prepared_call = state.query.call
        if bool(prepared_call.get("bounds_i64", False)) != bool(bounds_i64):
            raise ValueError(
                "bounds dtype differs from the prepared DCP KV reconstruct plan"
            )
        if int(prepared_call.get("planar_index", 0)) != int(planar_index):
            raise ValueError(
                "planar_index differs from the prepared DCP KV reconstruct plan"
            )
        if (
            int(prepared_call["max_superpages"]) != int(max_superpages)
            or int(prepared_call["local_page_bytes"]) != int(local_page_bytes)
            or int(prepared_call["group_bytes"]) != int(group_bytes)
        ):
            raise ValueError(
                "superpage geometry differs from the prepared DCP KV reconstruct plan"
            )
        if (
            int(prepared_call["threads"]) != self._threads
            or int(prepared_call["blocks"]) != self._blocks
        ):
            raise ValueError(
                "channel launch geometry differs from the prepared DCP KV reconstruct plan"
            )

    def _run_prepared(
        self,
        state,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        dst: torch.Tensor,
        start_sp: torch.Tensor,
        end_sp: torch.Tensor,
        *,
        max_superpages: int,
        local_page_bytes: int,
        group_bytes: int,
        planar_index: bool | int = False,
        blocks: int | None = None,
    ) -> torch.Tensor:
        """Invoke an already-materialized ``_OwnerState`` launcher during session priming."""
        state.require_runtime(self)
        if start_sp.dtype != end_sp.dtype or start_sp.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                f"start_sp ({start_sp.dtype}) and end_sp ({end_sp.dtype}) must both be int32 or both be int64"
            )
        self._validate_prepared_state(
            state,
            bounds_i64=start_sp.dtype == torch.int64,
            planar_index=int(planar_index),
            max_superpages=int(max_superpages),
            local_page_bytes=int(local_page_bytes),
            group_bytes=int(group_bytes),
        )
        return self.reconstruct(
            cache,
            page_table,
            dst,
            start_sp,
            end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
            planar_index=planar_index,
            blocks=blocks,
            launcher=state.launcher(),
        )

    def reconstruct(
        self,
        cache: torch.Tensor,
        page_table: torch.Tensor,
        dst: torch.Tensor,
        start_sp: torch.Tensor,
        end_sp: torch.Tensor,
        *,
        max_superpages: int,
        local_page_bytes: int,
        group_bytes: int,
        planar_index: bool | int = False,
        blocks: int | None = None,
        plan: Plan | None = None,
        launcher: Callable | None = None,
    ) -> torch.Tensor:
        """Reconstruct active superpages ``[start_sp, end_sp)`` into linear ``dst``.

        Executes a single persistent CUDA-graph-safe CuTe DSL launch that reads
        the device scalars ``start_sp`` and ``end_sp``, clamps both bounds to
        ``[0, max_superpages]``, and selects the staging mode from the clamped
        active count ``active_sp = max(0, end_sp - start_sp)``:
        ``0`` loop iterations and ``0`` barriers when ``active_sp == 0``;
        one full-slot chunk (``2`` barriers) when
        ``0 < active_sp <= shard_capacity // local_page_bytes``;
        double-buffered half-slot ping-pong chunks (``1 + N`` barriers, sized
        by :func:`compute_ping_pong_chunk_geometry`) when
        ``active_sp > shard_capacity // local_page_bytes`` and
        ``shard_capacity >= 2 * local_page_bytes``; and single-slot chunking
        (``2 * N`` barriers) for smaller staging slots.

        When ``blocks`` is provided, it must be a positive ``int`` (non-``bool``)
        and is clamped to ``[1, self.blocks]`` for that launch; when ``None``,
        the launch uses ``self.blocks``.

        When ``planar_index=0`` / ``False`` (default), pages are AoS
        ``[cycles_per_superpage, group_bytes]`` (e.g. NVFP4 latent pages).
        When ``planar_index=1`` / ``True``, pages are MXFP4 planar SoA
        ``[P * 64 B E2M1 data | P * 4 B UE8M0 scales]`` per page.
        When ``planar_index=2``, pages are FP8 64-record planar SoA
        ``[64 * 128 B FP8 keys | 64 * 4 B FP32 scales]`` (8448 B) per page.

        SPMD precondition: all participating ranks must pass identical
        ``max_superpages``, ``local_page_bytes``, ``group_bytes``,
        ``planar_index``, ``blocks``, and ``(start_sp, end_sp)`` values on each
        call. During CUDA graph capture, callers must wrap launches in
        ``with channel.capture(stream=...):`` and either pass a prepared
        ``plan`` or call :meth:`prepare_kernel` for each
        ``(bounds_i64, planar_index)`` variant before capture begins.
        """
        if plan is not None and launcher is not None:
            raise ValueError("cannot pass both plan and launcher")
        if self._closed:
            raise RuntimeError("PCIeDCPKVReconstruct is closed")
        launch_blocks = self._resolve_launch_blocks(blocks)
        for name, tensor in (
            ("cache", cache),
            ("page_table", page_table),
            ("dst", dst),
            ("start_sp", start_sp),
            ("end_sp", end_sp),
        ):
            if tensor.device != self.device:
                raise ValueError(
                    f"{name} device {tensor.device} does not match channel device {self.device}"
                )
            if not tensor.is_contiguous():
                raise ValueError(f"PCIeDCPKVReconstruct requires contiguous {name}")

        if page_table.dtype != torch.int32:
            raise ValueError(f"page_table must be int32, got {page_table.dtype}")
        if page_table.ndim not in (1, 2):
            raise ValueError(
                f"page_table must be 1D or 2D, got shape {tuple(page_table.shape)}"
            )
        if page_table.ndim == 2 and page_table.shape[0] != 1:
            raise ValueError(
                f"2D page_table must have shape (1, width), got {tuple(page_table.shape)}"
            )
        pt_width = int(page_table.shape[-1])
        max_sp = int(max_superpages)
        if max_sp <= 0 or pt_width < max_sp:
            raise ValueError(
                f"page_table width ({pt_width}) must be >= max_superpages ({max_sp}) > 0"
            )

        if start_sp.numel() != 1 or end_sp.numel() != 1:
            raise ValueError("start_sp and end_sp must be 1-element device scalars")
        if start_sp.dtype != end_sp.dtype or start_sp.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                f"start_sp ({start_sp.dtype}) and end_sp ({end_sp.dtype}) must both be int32 or both be int64"
            )
        bounds_i64 = start_sp.dtype == torch.int64

        lp_bytes = int(local_page_bytes)
        g_bytes = int(group_bytes)
        if not isinstance(planar_index, (bool, int)):
            raise TypeError(
                f"planar_index must be a bool or int in (0, 1, 2), got {type(planar_index).__name__}"
            )
        planar_mode = int(planar_index)
        if planar_mode not in (0, 1, 2):
            raise ValueError(f"planar_index must be in (0, 1, 2), got {planar_index!r}")
        if lp_bytes <= 0 or lp_bytes % 16 != 0:
            raise ValueError(
                f"local_page_bytes must be a positive multiple of 16, got {lp_bytes}"
            )
        if planar_mode == 2:
            if lp_bytes != 64 * 132 or g_bytes != 132:
                raise ValueError(
                    f"FP8 planar_index=2 requires local_page_bytes=8448 and group_bytes=132, "
                    f"got ({lp_bytes}, {g_bytes})"
                )
        elif g_bytes <= 0 or g_bytes % 16 != 0 or lp_bytes % g_bytes != 0:
            raise ValueError(
                f"group_bytes ({g_bytes}) must be a positive multiple of 16 dividing local_page_bytes ({lp_bytes})"
            )
        cycles = lp_bytes // g_bytes
        if planar_mode == 1:
            _validate_planar_index_geometry(
                local_page_bytes=lp_bytes,
                group_bytes=g_bytes,
                cycles_per_superpage=cycles,
            )
        chunk_sp, _ = compute_ping_pong_chunk_geometry(
            self.shard_capacity,
            lp_bytes,
            max_sp,
        )

        cache_bytes = int(cache.numel()) * int(cache.element_size())
        if cache_bytes < lp_bytes or cache_bytes % lp_bytes != 0:
            raise ValueError(
                f"cache byte size ({cache_bytes}) must be a positive multiple of local_page_bytes ({lp_bytes})"
            )
        num_pages = cache_bytes // lp_bytes

        dst_bytes = int(dst.numel()) * int(dst.element_size())
        required_dst_bytes = max_sp * self.world_size * lp_bytes
        if dst_bytes < required_dst_bytes:
            raise ValueError(
                f"dst byte size ({dst_bytes}) < required ({required_dst_bytes})"
            )

        cache_ptr = int(cache.data_ptr())
        pt_ptr = int(page_table.data_ptr())
        dst_ptr = int(dst.data_ptr())
        start_ptr = int(start_sp.data_ptr())
        end_ptr = int(end_sp.data_ptr())

        dst_is_real = not hasattr(dst, "fake_mode")
        if dst_is_real and not hasattr(cache, "fake_mode"):
            if (
                cache_ptr < dst_ptr + required_dst_bytes
                and dst_ptr < cache_ptr + cache_bytes
            ):
                raise ValueError("PCIeDCPKVReconstruct dst overlaps cache storage")
        if dst_is_real and not hasattr(page_table, "fake_mode"):
            pt_bytes = int(page_table.numel()) * int(page_table.element_size())
            if pt_ptr < dst_ptr + required_dst_bytes and dst_ptr < pt_ptr + pt_bytes:
                raise ValueError("PCIeDCPKVReconstruct dst overlaps page_table storage")
        if dst_is_real and not hasattr(start_sp, "fake_mode"):
            start_bytes = int(start_sp.numel()) * int(start_sp.element_size())
            if (
                start_ptr < dst_ptr + required_dst_bytes
                and dst_ptr < start_ptr + start_bytes
            ):
                raise ValueError("PCIeDCPKVReconstruct dst overlaps start_sp storage")
        if dst_is_real and not hasattr(end_sp, "fake_mode"):
            end_bytes = int(end_sp.numel()) * int(end_sp.element_size())
            if end_ptr < dst_ptr + required_dst_bytes and dst_ptr < end_ptr + end_bytes:
                raise ValueError("PCIeDCPKVReconstruct dst overlaps end_sp storage")

        if self.device.type == "cuda":
            if (not hasattr(cache, "fake_mode") and cache_ptr % 16 != 0) or (
                dst_is_real and dst_ptr % 16 != 0
            ):
                raise ValueError(
                    "PCIeDCPKVReconstruct requires 16-byte aligned cache and dst pointers"
                )
            if not hasattr(page_table, "fake_mode") and pt_ptr % 4 != 0:
                raise ValueError(
                    "PCIeDCPKVReconstruct requires 4-byte aligned page_table pointer"
                )
            bound_align = 8 if bounds_i64 else 4
            if (
                not hasattr(start_sp, "fake_mode") and start_ptr % bound_align != 0
            ) or (not hasattr(end_sp, "fake_mode") and end_ptr % bound_align != 0):
                raise ValueError(
                    f"PCIeDCPKVReconstruct requires {bound_align}-byte aligned start_sp and end_sp pointers"
                )

        launcher_key = (bounds_i64, planar_mode)
        if plan is not None:
            state = require_prepared(plan, "comm.pcie", self.device)
            self._validate_prepared_state(
                state,
                bounds_i64=bounds_i64,
                planar_index=planar_mode,
                max_superpages=max_sp,
                local_page_bytes=lp_bytes,
                group_bytes=g_bytes,
            )
            launcher = state.launcher()
        with _device_guard(self.device):
            capturing = _is_current_stream_capturing(self.device)
            if capturing and self._capture_context_depth <= 0:
                raise RuntimeError(
                    "PCIeDCPKVReconstruct CUDA graph capture requires channel.capture()"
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
                        "PCIeDCPKVReconstruct capture stream must match the current CUDA stream"
                    )
            in_capture = capturing or self._capture_context_depth > 0

            self._bind_stream()

            if launcher is None:
                if self.device.type != "cuda":
                    raise RuntimeError(
                        "PCIeDCPKVReconstruct launch requires a CUDA device"
                    )
                if launcher_key not in self._prepared_launchers:
                    if in_capture:
                        raise RuntimeError(
                            "PCIeDCPKVReconstruct requires prepare_kernel("
                            f"bounds_i64={bounds_i64}, planar_index={planar_mode}"
                            ") before CUDA graph capture"
                        )
                    self.prepare_kernel(
                        bounds_i64=bounds_i64,
                        planar_index=planar_mode,
                    )
                launcher = self._prepared_launchers[launcher_key]

            launcher(
                cache_ptr,
                pt_ptr,
                dst_ptr,
                start_ptr,
                end_ptr,
                self._staging_ptrs,
                self._signal_ptrs,
                max_superpages=max_sp,
                num_pages=num_pages,
                local_page_bytes=lp_bytes,
                group_bytes=g_bytes,
                cycles_per_superpage=cycles,
                chunk_sp=chunk_sp,
                shard_capacity=self._layout.shard_capacity,
                blocks=launch_blocks,
            )
        return dst

    def prepare_m5_kv_kernel(self, *, bounds_i64: bool = False) -> None:
        """Eagerly compile and retain the 5-plane Mistral-5 CuTe DSL reconstruct launcher."""
        if self._closed or self.device.type != "cuda":
            return
        key = bool(bounds_i64)
        if key in self._prepared_m5_launchers:
            return
        with _device_guard(self.device):
            self._prepared_m5_launchers[key] = _get_compiled_dcp_kv_reconstruct_m5(
                world_size=self.world_size,
                rank=self.rank,
                threads=self._threads,
                bounds_i64=key,
                device_index=_cuda_device_index(self.device),
            )

    def _validate_prepared_m5_kv_state(
        self, state, *, bounds_i64: bool, max_superpages: int
    ) -> None:
        state.require_runtime(self)
        if state.query.surface != "DcpKvReconstruct.reconstruct_m5_kv":
            raise ValueError(
                f"prepared plan surface {state.query.surface!r} does not match DcpKvReconstruct.reconstruct_m5_kv"
            )
        prepared_call = state.query.call
        if bool(prepared_call.get("bounds_i64", False)) != bool(bounds_i64):
            raise ValueError(
                "bounds dtype differs from the prepared Mistral-5 DCP KV reconstruct plan"
            )
        if int(prepared_call["max_superpages"]) != int(max_superpages):
            raise ValueError(
                "max_superpages differs from the prepared Mistral-5 DCP KV reconstruct plan"
            )
        if (
            int(prepared_call["threads"]) != self._threads
            or int(prepared_call["blocks"]) != self._blocks
        ):
            raise ValueError(
                "channel launch geometry differs from the prepared Mistral-5 DCP KV reconstruct plan"
            )

    def _run_prepared_m5_kv(
        self,
        state,
        c_key: torch.Tensor,
        c_val: torch.Tensor,
        c_ks: torch.Tensor,
        c_vs: torch.Tensor,
        c_idx: torch.Tensor,
        page_table: torch.Tensor,
        d_key: torch.Tensor,
        d_val: torch.Tensor,
        d_ks: torch.Tensor,
        d_vs: torch.Tensor,
        d_idx: torch.Tensor,
        start_sp: torch.Tensor,
        end_sp: torch.Tensor,
        *,
        max_superpages: int,
    ) -> torch.Tensor:
        state.require_runtime(self)
        if start_sp.dtype != end_sp.dtype or start_sp.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("start_sp and end_sp must both be int32 or both be int64")
        self._validate_prepared_m5_kv_state(
            state,
            bounds_i64=start_sp.dtype == torch.int64,
            max_superpages=int(max_superpages),
        )
        return self.reconstruct_m5_kv(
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
            max_superpages=max_superpages,
            launcher=state.launcher(),
        )

    def reconstruct_m5_kv(
        self,
        c_key: torch.Tensor,
        c_val: torch.Tensor,
        c_ks: torch.Tensor,
        c_vs: torch.Tensor,
        c_idx: torch.Tensor,
        page_table: torch.Tensor,
        d_key: torch.Tensor,
        d_val: torch.Tensor,
        d_ks: torch.Tensor,
        d_vs: torch.Tensor,
        d_idx: torch.Tensor,
        start_sp: torch.Tensor,
        end_sp: torch.Tensor,
        *,
        max_superpages: int,
        plan: Plan | None = None,
        launcher: Callable | None = None,
    ) -> torch.Tensor:
        """Single-launch 5-plane SM-P2P reconstruct for Mistral 5 FP8-block128 KV + FP8 planar index."""
        if plan is not None and launcher is not None:
            raise ValueError("cannot pass both plan and launcher")
        if self._closed:
            raise RuntimeError("PCIeDCPKVReconstruct is closed")
        in_planes = (
            ("c_key", c_key, 16384),
            ("c_val", c_val, 16384),
            ("c_ks", c_ks, 512),
            ("c_vs", c_vs, 512),
            ("c_idx", c_idx, 8448),
        )
        out_planes = (
            ("d_key", d_key, 16384),
            ("d_val", d_val, 16384),
            ("d_ks", d_ks, 512),
            ("d_vs", d_vs, 512),
            ("d_idx", d_idx, 8448),
        )
        for name, t in (
            *((n, x) for n, x, _ in in_planes),
            ("page_table", page_table),
            *((n, x) for n, x, _ in out_planes),
            ("start_sp", start_sp),
            ("end_sp", end_sp),
        ):
            if t.device != self.device:
                raise ValueError(
                    f"{name} device {t.device} does not match channel device {self.device}"
                )
            if not t.is_contiguous():
                raise ValueError(
                    f"PCIeDCPKVReconstruct.reconstruct_m5_kv requires contiguous {name}"
                )
        if page_table.dtype != torch.int32 or page_table.ndim not in (1, 2):
            raise ValueError(
                f"page_table must be 1D/2D int32, got {page_table.dtype} {tuple(page_table.shape)}"
            )
        if page_table.ndim == 2 and page_table.shape[0] != 1:
            raise ValueError(
                f"2D page_table must have shape (1, width), got {tuple(page_table.shape)}"
            )
        max_sp = int(max_superpages)
        if max_sp <= 0 or int(page_table.shape[-1]) < max_sp:
            raise ValueError(
                f"page_table width ({page_table.shape[-1]}) must be >= max_superpages ({max_sp}) > 0"
            )
        if (
            start_sp.numel() != 1
            or end_sp.numel() != 1
            or start_sp.dtype != end_sp.dtype
            or start_sp.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "start_sp and end_sp must be 1-element int32 or int64 scalars"
            )
        bounds_i64 = start_sp.dtype == torch.int64

        num_pages = int(c_key.numel()) * int(c_key.element_size()) // 16384
        if num_pages <= 0:
            raise ValueError("c_key must contain at least one 16,384-byte page")
        for name, t, per_page in in_planes:
            if int(t.numel()) * int(t.element_size()) != num_pages * per_page:
                raise ValueError(
                    f"{name} byte size mismatch for {num_pages} pages x {per_page} B"
                )
        req_pages = max_sp * self.world_size
        for name, t, per_page in out_planes:
            if int(t.numel()) * int(t.element_size()) < req_pages * per_page:
                raise ValueError(
                    f"{name} too small for {req_pages} output pages x {per_page} B"
                )

        # Reject storage aliasing between output planes and inputs (or other outputs).
        read_extents = [
            (name, t, int(t.data_ptr()), num_pages * per_page)
            for name, t, per_page in in_planes
        ]
        for name, t in (
            ("page_table", page_table),
            ("start_sp", start_sp),
            ("end_sp", end_sp),
        ):
            read_extents.append(
                (name, t, int(t.data_ptr()), int(t.numel()) * int(t.element_size()))
            )
        write_extents = [
            (name, t, int(t.data_ptr()), req_pages * per_page)
            for name, t, per_page in out_planes
        ]
        for d_name, d_t, d_ptr, d_bytes in write_extents:
            if hasattr(d_t, "fake_mode"):
                continue
            for r_name, r_t, r_ptr, r_bytes in read_extents:
                if hasattr(r_t, "fake_mode"):
                    continue
                if r_ptr < d_ptr + d_bytes and d_ptr < r_ptr + r_bytes:
                    raise ValueError(
                        f"PCIeDCPKVReconstruct.reconstruct_m5_kv {d_name} overlaps {r_name} storage"
                    )
        for i, (d_name, d_t, d_ptr, d_bytes) in enumerate(write_extents):
            if hasattr(d_t, "fake_mode"):
                continue
            for o_name, o_t, o_ptr, o_bytes in write_extents[i + 1 :]:
                if hasattr(o_t, "fake_mode"):
                    continue
                if o_ptr < d_ptr + d_bytes and d_ptr < o_ptr + o_bytes:
                    raise ValueError(
                        f"PCIeDCPKVReconstruct.reconstruct_m5_kv {d_name} overlaps {o_name} storage"
                    )

        # Enforce 128-bit alignment on all 10 KV/index planes and scalar alignment on metadata.
        if self.device.type == "cuda":
            for name, t, _ in (*in_planes, *out_planes):
                if not hasattr(t, "fake_mode") and int(t.data_ptr()) % 16 != 0:
                    raise ValueError(
                        f"PCIeDCPKVReconstruct.reconstruct_m5_kv requires 16-byte aligned {name} pointer"
                    )
            if (
                not hasattr(page_table, "fake_mode")
                and int(page_table.data_ptr()) % 4 != 0
            ):
                raise ValueError(
                    "PCIeDCPKVReconstruct.reconstruct_m5_kv requires 4-byte aligned page_table pointer"
                )
            bound_align = 8 if bounds_i64 else 4
            if (
                not hasattr(start_sp, "fake_mode")
                and int(start_sp.data_ptr()) % bound_align != 0
            ) or (
                not hasattr(end_sp, "fake_mode")
                and int(end_sp.data_ptr()) % bound_align != 0
            ):
                raise ValueError(
                    f"PCIeDCPKVReconstruct.reconstruct_m5_kv requires {bound_align}-byte aligned start_sp and end_sp pointers"
                )

        chunk_sp = compute_chunk_superpages(
            shard_capacity=self.shard_capacity,
            local_page_bytes=_M5_LOCAL_PAGE_BYTES,
            max_superpages=max_sp,
        )
        if plan is not None:
            state = require_prepared(plan, "comm.pcie", self.device)
            self._validate_prepared_m5_kv_state(
                state, bounds_i64=bounds_i64, max_superpages=max_sp
            )
            launcher = state.launcher()

        with _device_guard(self.device):
            capturing = _is_current_stream_capturing(self.device)
            if capturing and self._capture_context_depth <= 0:
                raise RuntimeError(
                    "PCIeDCPKVReconstruct CUDA graph capture requires channel.capture()"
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
                        "PCIeDCPKVReconstruct capture stream must match the current CUDA stream"
                    )
            in_capture = capturing or self._capture_context_depth > 0
            self._bind_stream()
            if launcher is None:
                if self.device.type != "cuda":
                    raise RuntimeError(
                        "PCIeDCPKVReconstruct.reconstruct_m5_kv requires a CUDA device"
                    )
                if bounds_i64 not in self._prepared_m5_launchers:
                    if in_capture:
                        raise RuntimeError(
                            f"PCIeDCPKVReconstruct requires prepare_m5_kv_kernel(bounds_i64={bounds_i64}) before CUDA graph capture"
                        )
                    self.prepare_m5_kv_kernel(bounds_i64=bounds_i64)
                launcher = self._prepared_m5_launchers[bounds_i64]
            launcher(
                int(c_key.data_ptr()),
                int(c_val.data_ptr()),
                int(c_ks.data_ptr()),
                int(c_vs.data_ptr()),
                int(c_idx.data_ptr()),
                int(page_table.data_ptr()),
                int(d_key.data_ptr()),
                int(d_val.data_ptr()),
                int(d_ks.data_ptr()),
                int(d_vs.data_ptr()),
                int(d_idx.data_ptr()),
                int(start_sp.data_ptr()),
                int(end_sp.data_ptr()),
                self._staging_ptrs,
                self._signal_ptrs,
                max_superpages=max_sp,
                num_pages=num_pages,
                chunk_sp=chunk_sp,
                shard_capacity=self._layout.shard_capacity,
                blocks=self._blocks,
            )
        return d_idx


__all__ = [
    "DEFAULT_BLOCK_LIMIT",
    "DEFAULT_MAX_SHARD_BYTES",
    "DEFAULT_THREADS",
    "PCIeDCPKVReconstruct",
    "SCRATCH_ALIGN",
    "SUPPORTED_WORLD_SIZES",
    "compute_chunk_superpages",
    "compute_ping_pong_chunk_geometry",
    "dcp_kv_reconstruct_reference",
]
