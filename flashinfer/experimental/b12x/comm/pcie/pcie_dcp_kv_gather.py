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
from ._dcp_kv_gather_cute import _MAX_BLOCKS, _get_compiled_kv_gather
from .pcie_dcp_topk import (
    _IPCChannel,
    _release_failed_allocations,
    _tensor_from_cuda_pointer,
)
from .pcie_oneshot import (
    IPC_SLAB_ALIGNMENT,
    PCIeOneshotAllReduce,
    _align_up,
    _cuda_device_index,
    _current_stream_key,
    _device_guard,
    _is_current_stream_capturing,
    _normalize_device,
    _OwnedSharedBuffer,
)


SUPPORTED_WORLD_SIZES = (2, 3, 4, 6, 8, 9, 16)
NVFP4_LATENT_RECORD_BYTES = 288
DEFAULT_TOPK = 512
DEFAULT_MAX_ROWS = 96
DEFAULT_THREADS = 256
DEFAULT_BLOCK_LIMIT = 188
_SIGNAL_BYTES = signal_bytes(_MAX_BLOCKS)


def _validate_gather_launch_config(
    *, threads: int, block_limit: int, world_size: int
) -> None:
    if threads < world_size or threads < 32 or threads > 512 or threads % 32 != 0:
        raise ValueError("threads must be a multiple of 32 in [32, 512]")
    if block_limit <= 0 or block_limit > _MAX_BLOCKS:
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
    resolved_block_limit = (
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
        block_limit=resolved_block_limit,
        world_size=int(world_size),
    )
    blocks = compute_gather_blocks(
        rows=int(rows),
        topk=int(topk),
        block_limit=resolved_block_limit,
    )
    return resolved_threads, blocks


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

        self._init_channel(
            device=device,
            exchange_group=exchange_group,
            ipc=ipc,
            owned_buffers=owned_buffers,
            stream_affine=stream_affine,
        )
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
        self._capture_stream: object = None
        self._has_captured = False
        self._prepared_launchers: dict[tuple[int, bool, bool], Callable] = {}
        if max_resident_blocks is None:
            if self.device.type == "cuda":
                resolved_resident = get_visible_sm_count(self.device)
            else:
                resolved_resident = _MAX_BLOCKS
        else:
            resolved_resident = int(max_resident_blocks)
        self._max_resident_blocks = min(_MAX_BLOCKS, max(1, resolved_resident))
        scratch_shape = (self.max_rows, self.topk, self.record_bytes)
        if self.device.type == "cuda":
            self._scratch_views = tuple(
                _tensor_from_cuda_pointer(
                    slot_ptrs[self.rank],
                    scratch_shape,
                    dtype=torch.uint8,
                    device=self.device,
                )
                for slot_ptrs in self._staging_ptrs
            )
        else:
            # CPU construction enables layout, validation, and ping-pong unit tests.
            self._scratch_views = ()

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
        return self._last_slot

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

    def _free_ipc_exports(self) -> None:
        self._prepared_launchers.clear()
        self._scratch_views = ()
        super()._free_ipc_exports()

    def close(self) -> None:
        """Release IPC resources; forbidden while inside an active ``capture()`` context."""
        if self._capture_context_depth:
            raise RuntimeError(
                "cannot close PCIeDCPKVGather inside an active capture() context"
            )
        self._prepared_launchers.clear()
        super().close()

    def close_coordinated(self) -> None:
        """Collectively close peer mappings before freeing exported storage."""
        self.close()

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
        if self._closed or self.device.type != "cuda":
            return
        thread_variants = (128, 256) if threads is None else (int(threads),)
        for t in thread_variants:
            if t < self.world_size or t < 32 or t > 512 or t % 32 != 0:
                raise ValueError(
                    f"threads must be a multiple of 32 in [{max(32, self.world_size)}, 512], got {t}"
                )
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
        ipc = CudaRTLibrary() if ipc is None else ipc
        ipc.cudaSetDevice(_cuda_device_index(device_obj))
        local_sms = int(get_visible_sm_count(device_obj))
        gathered_sms = [0] * world_size
        dist.all_gather_object(gathered_sms, local_sms, group=exchange_group)
        max_resident_blocks = min(_MAX_BLOCKS, max(1, min(gathered_sms)))
        layout = _kv_gather_layout(
            signal_bytes=_SIGNAL_BYTES,
            max_rows=max_rows,
            topk=topk,
            record_bytes=record_bytes,
            world_size=world_size,
        )
        owned: list[_OwnedSharedBuffer] = []
        try:
            slab = PCIeOneshotAllReduce._allocate_shared_buffer(
                exchange_group,
                layout.slab_bytes,
                zero_fill=True,
                ipc=ipc,
            )
            owned.append(slab)
            return cls(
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
                owned_buffers=owned,
                stream_affine=stream_affine,
                max_resident_blocks=max_resident_blocks,
            )
        except Exception:
            _release_failed_allocations(owned, ipc)
            raise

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

        The first ``gather()`` inside a capture context issues an entry
        ``block_pair_barrier`` so single-call or odd-call graphs remain safe
        across back-to-back replays; subsequent calls within the same capture
        alternate slots ``0 <-> 1`` with zero extra entry barriers.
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
        self._capture_context_depth = 1
        self._capture_calls_in_ctx = 0
        self._capture_stream = stream
        self._last_slot = None
        try:
            yield self
        finally:
            self._capture_context_depth = 0
            self._capture_calls_in_ctx = 0
            self._capture_stream = None
            self._last_slot = None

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
        wait_for_prior_consumer: bool | None,
        slot: int | None = None,
    ) -> tuple[int, bool, int, int | None, int, bool]:
        """Compute ping-pong slot & entry barrier without mutating channel state."""
        if capturing and self._capture_context_depth <= 0:
            raise RuntimeError(
                "DCP KV gather CUDA graph capture requires an active channel.capture() context"
            )
        if slot is not None:
            resolved = int(slot)
            if resolved not in (0, 1):
                raise ValueError(f"slot must be 0 or 1, got {slot!r}")
            same_as_last = self._last_slot is None or self._last_slot == resolved
            next_slot_after = resolved ^ 1
        else:
            resolved = self._next_slot
            same_as_last = self._last_slot == resolved
            next_slot_after = self._next_slot ^ 1
        # Latch _has_captured permanently once any real CUDA graph capture runs on
        # this channel; never clear it back to False because subsequent
        # CUDAGraph.replay() calls execute outside Python and can leave either
        # ping-pong slot active on a peer's consumer.
        has_captured_after = self._has_captured or bool(capturing)
        if wait_for_prior_consumer is not None:
            entry_barrier = bool(wait_for_prior_consumer)
        elif self._capture_context_depth > 0:
            entry_barrier = self._capture_calls_in_ctx == 0 or same_as_last
        else:
            if self._has_captured:
                entry_barrier = True
            elif slot is not None:
                entry_barrier = same_as_last
            else:
                entry_barrier = False
        capture_calls_after = (
            self._capture_calls_in_ctx + 1
            if self._capture_context_depth > 0
            else self._capture_calls_in_ctx
        )
        return (
            resolved,
            entry_barrier,
            next_slot_after,
            resolved,
            capture_calls_after,
            has_captured_after,
        )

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
            in_capture = capturing or self._capture_context_depth > 0
            (
                resolved_slot,
                entry_barrier,
                next_slot_after,
                last_slot_after,
                capture_calls_after,
                has_captured_after,
            ) = self._plan_slot_and_entry_barrier(
                capturing=capturing,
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
        self._has_captured = has_captured_after
        return self._scratch_views[resolved_slot][:rows], scratch_indices


__all__ = [
    "DEFAULT_BLOCK_LIMIT",
    "DEFAULT_MAX_ROWS",
    "DEFAULT_THREADS",
    "DEFAULT_TOPK",
    "NVFP4_LATENT_RECORD_BYTES",
    "PCIeDCPKVGather",
    "SUPPORTED_WORLD_SIZES",
    "as_compressed_mla_kv_view",
    "compute_gather_blocks",
    "compute_gather_launch_config",
    "kv_gather_reference",
]
