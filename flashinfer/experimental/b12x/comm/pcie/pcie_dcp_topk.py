"""Exact PCIe transport and fused replicated merge for DCP sparse top-k."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from b12x._lib.utils.device import cuda_device_context, get_visible_sm_count
from b12x.preparation.types import Plan, require_prepared

from ._cuda_ipc import CudaRTLibrary
from ._dcp_cute_common import signal_bytes
from ._dcp_topk_cute import _get_compiled_fused_topk_merge
from .pcie_oneshot import (
    _ABANDONED_PCIE_RUNTIME_QUARANTINE,
    IPC_SLAB_ALIGNMENT,
    PCIeOneshotAllReduce,
    _align_up,
    _coordinated_close_channels,
    _cuda_device_index,
    _current_stream_key,
    _device_guard,
    _finish_collective_runtime_setup,
    _ipc_device_scope,
    _is_current_stream_capturing as _raw_is_current_stream_capturing,
    _normalize_device,
    _OwnedSharedBuffer,
    _raise_local_cleanup_errors,
)


def _is_current_stream_capturing(device: torch.device) -> bool:
    """Return True when ``device``'s current CUDA stream is capturing outside torch.compile."""
    if torch.compiler.is_compiling():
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
_MAX_BLOCKS = 128
_SIGNAL_BYTES = signal_bytes(_MAX_BLOCKS)
DEFAULT_FUSED_MAX_ROWS = 16
_BOTH_SLOTS_DIRTY = -1
_INT32_MAX = 0x7FFF_FFFF


def _validate_launch_config(*, threads: int, block_limit: int, world_size: int) -> None:
    if (
        isinstance(threads, bool)
        or not isinstance(threads, int)
        or threads < max(32, world_size)
        or threads > 512
        or threads % 32 != 0
    ):
        raise ValueError("threads must be a multiple of 32 in [32, 512]")
    if (
        isinstance(block_limit, bool)
        or not isinstance(block_limit, int)
        or block_limit <= 0
        or block_limit > 128
    ):
        raise ValueError("block_limit must be in [1, 128]")


def compute_fused_merge_launch_config(
    *,
    rows: int,
    topk: int,
    threads: int | None = None,
    block_limit: int | None = None,
    max_resident_blocks: int = _MAX_BLOCKS,
    world_size: int = 3,
) -> tuple[int, int]:
    """Compute a rank-invariant, clamp-safe ``(threads, blocks)`` grid for fused merge.

    Selects ``256`` threads for ``topk <= 512`` and ``512`` threads for larger
    ``topk`` when ``threads`` is omitted. The CTA count is clamped to
    ``min(rows, max_resident_blocks, block_limit, _MAX_BLOCKS)`` so reduced SM
    partitions remain deadlock-free across all ranks via the persistent row loop.
    """
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError(f"rows must be a positive integer, got {rows!r}")
    if (
        isinstance(topk, bool)
        or not isinstance(topk, int)
        or topk <= 0
        or topk % 4 != 0
    ):
        raise ValueError(f"topk must be a positive multiple of 4, got {topk!r}")
    if (
        isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size not in SUPPORTED_WORLD_SIZES
    ):
        raise ValueError(f"unsupported world size {world_size}")
    if (
        isinstance(max_resident_blocks, bool)
        or not isinstance(max_resident_blocks, int)
        or max_resident_blocks <= 0
    ):
        raise ValueError(
            f"max_resident_blocks must be a positive integer, got {max_resident_blocks!r}"
        )
    resolved_threads = (256 if topk <= 512 else 512) if threads is None else threads
    requested_limit = _MAX_BLOCKS if block_limit is None else block_limit
    _validate_launch_config(
        threads=resolved_threads,
        block_limit=requested_limit,
        world_size=world_size,
    )
    resident_cap = min(_MAX_BLOCKS, max(1, int(max_resident_blocks)))
    effective_limit = min(int(requested_limit), resident_cap)
    blocks = max(1, min(int(rows), effective_limit))
    return int(resolved_threads), int(blocks)


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    """Return ``[lo, hi)`` byte offsets touched by ``tensor`` inside its untyped storage."""
    if tensor.numel() == 0:
        return None
    elem = int(tensor.element_size())
    base = int(tensor.storage_offset()) * elem
    lo = base
    hi = base + elem
    for size, stride in zip(tensor.shape, tensor.stride()):
        if int(size) <= 1 or int(stride) == 0:
            continue
        delta = (int(size) - 1) * int(stride) * elem
        if delta > 0:
            hi += delta
        else:
            lo += delta
    return lo, hi


def _tensors_overlap_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True when ``a`` and ``b`` access overlapping byte ranges on the same device."""
    if a.device != b.device:
        return False
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return False
    stor_a = a.untyped_storage()
    stor_b = b.untyped_storage()
    ptr_a = int(stor_a.data_ptr())
    ptr_b = int(stor_b.data_ptr())
    if ptr_a != 0 and ptr_b != 0:
        a_lo, a_hi = ptr_a + span_a[0], ptr_a + span_a[1]
        b_lo, b_hi = ptr_b + span_b[0], ptr_b + span_b[1]
        return a_lo < b_hi and b_lo < a_hi
    if stor_a._cdata != stor_b._cdata:
        return False
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def _ordered_key_u64(bits_u64: torch.Tensor) -> torch.Tensor:
    """Map IEEE-754 float32 bit words (masked to uint32 in int64) to ordered keys."""
    neg = (bits_u64 & 0x80000000) != 0
    return torch.where(neg, (~bits_u64) & 0xFFFFFFFF, bits_u64 | 0x80000000)


def dcp_topk_fused_merge_reference(
    rank_indices: torch.Tensor,
    rank_scores: torch.Tensor,
    active: torch.Tensor,
    *,
    group_records: int = 0,
    return_owner_counts: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference matching ``_FusedP2PTopKMergeLaunch`` bit-for-bit.

    Args:
        rank_indices: ``int32 [world_size, rows, topk]`` per-rank local or global
            candidate indices.
        rank_scores: ``float32 [world_size, rows, topk]`` candidate scores.
        active: ``bool`` or ``uint8`` ``[rows]`` active-row mask; inactive rows
            emit ``-1`` across all ``topk`` slots and zero owner counts.
        group_records: Interleaved DCP group size in ``[0, 0x7FFF_FFFF]``;
            values ``> 0`` canonicalize negative local IDs to ``(-1, -inf)``
            and map valid local IDs via
            ``((id // group_records) * world_size + peer) * group_records + (id % group_records)``.
            Any local ID whose mapped global index exceeds ``0x7FFF_FFFF``
            (signed ``int32`` max) is clamped to ``-1`` (and excluded from
            ``out_owner_counts``), matching ``_FusedP2PTopKMergeLaunch``.
        return_owner_counts: When ``True``, also return ``int32 [rows, world_size]``
            containing the exact count of valid (``>= 0``) accepted entries
            contributed by each rank ``peer = col // topk``.

    Returns:
        ``out_indices`` (``int32 [rows, topk]``), or
        ``(out_indices, out_owner_counts)`` when ``return_owner_counts=True``.
    """
    if rank_indices.shape != rank_scores.shape or rank_indices.ndim != 3:
        raise ValueError(
            "rank candidates must have matching [world, rows, topk] shapes"
        )
    if rank_indices.dtype != torch.int32:
        raise ValueError("rank_indices must be int32")
    if rank_scores.dtype != torch.float32:
        raise ValueError("rank_scores must be float32")
    if rank_scores.device != rank_indices.device:
        raise ValueError("rank_indices and rank_scores must be on the same device")
    world_size, rows, topk = (int(v) for v in rank_indices.shape)
    if world_size < 2 or rows <= 0 or topk <= 0 or topk % 4 != 0:
        raise ValueError(
            "fused merge requires world_size >= 2, rows > 0, and topk a positive multiple of 4"
        )
    if (
        active.ndim != 1
        or int(active.shape[0]) != rows
        or active.dtype not in (torch.bool, torch.uint8)
        or active.device != rank_indices.device
    ):
        raise ValueError(
            f"active must be bool or uint8 ({rows},) on {rank_indices.device}"
        )
    if (
        isinstance(group_records, bool)
        or not isinstance(group_records, int)
        or group_records < 0
        or group_records > _INT32_MAX
    ):
        raise ValueError(
            f"group_records must be an integer in [0, {_INT32_MAX}], got {group_records!r}"
        )

    dev = rank_indices.device
    width = world_size * topk
    convert_l2g = group_records > 0
    # Arrange candidates in rank-major [rows, world_size * topk] order, matching
    # the staging layout written by Step 2 of _FusedP2PTopKMergeLaunch.
    staged_ids = rank_indices.contiguous().transpose(0, 1).reshape(rows, width)
    staged_bits = (
        rank_scores.contiguous()
        .view(torch.int32)
        .transpose(0, 1)
        .reshape(rows, width)
        .to(torch.int64)
        & 0xFFFFFFFF
    )
    active_flags = active.contiguous()

    out_indices = torch.full((rows, topk), -1, dtype=torch.int32, device=dev)
    out_owner_counts = torch.zeros((rows, world_size), dtype=torch.int32, device=dev)
    cols = torch.arange(width, dtype=torch.int64, device=dev)
    peers = cols // topk

    for row in range(rows):
        if int(active_flags[row].item()) == 0:
            continue
        raw_ids = staged_ids[row].clone()
        row_bits = staged_bits[row].clone()
        raw_valid = raw_ids >= 0
        if convert_l2g:
            row_bits = torch.where(
                raw_valid,
                row_bits,
                torch.full_like(row_bits, 0xFF800000),
            )
            safe = torch.where(
                raw_valid,
                raw_ids.to(torch.int64),
                torch.zeros_like(raw_ids, dtype=torch.int64),
            )
            grp = torch.div(safe, group_records, rounding_mode="trunc")
            rem = safe - grp * group_records
            gidx_i64 = (grp * world_size + peers) * group_records + rem
            in_i32 = raw_valid & (gidx_i64 >= 0) & (gidx_i64 <= _INT32_MAX)
            mapped_ids = torch.where(
                in_i32,
                gidx_i64.clamp(0, _INT32_MAX).to(torch.int32),
                torch.full_like(raw_ids, -1),
            )
            nonfinite = (row_bits & 0x7FFFFFFF) >= 0x7F800000
            total_valid = int(raw_valid.sum().item())
            total_exc = int((raw_valid & nonfinite).sum().item())
        else:
            mapped_ids = torch.where(
                raw_valid,
                raw_ids,
                torch.full_like(raw_ids, -1),
            )
            nonfinite = (row_bits & 0x7FFFFFFF) >= 0x7F800000
            malformed = (raw_ids < 0) & ((raw_ids != -1) | (row_bits != 0xFF800000))
            total_valid = int(raw_valid.sum().item())
            total_exc = int(((raw_valid & nonfinite) | malformed).sum().item())

        if total_valid <= topk and total_exc == 0:
            if total_valid > 0:
                chosen = mapped_ids[raw_valid]
                out_indices[row, :total_valid] = chosen
                if return_owner_counts:
                    valid_emitted = raw_valid & (mapped_ids >= 0)
                    if bool(valid_emitted.any().item()):
                        out_owner_counts[row] = torch.bincount(
                            peers[valid_emitted], minlength=world_size
                        ).to(torch.int32)
            continue

        # 4-pass 8-bit MSB radix cutoff search with early exit.
        keys = _ordered_key_u64(row_bits)
        remaining = topk
        prefix = 0
        resolved_shift = -1
        for p in range(4):
            shift_prefix = 32 - p * 8
            shift_digit = 32 - (p + 1) * 8
            if p == 0:
                match = torch.ones((width,), dtype=torch.bool, device=dev)
            else:
                match = (keys >> shift_prefix) == prefix
            digits = ((keys >> shift_digit) & 0xFF).to(torch.int64)
            hist = torch.bincount(digits[match], minlength=256)
            at_least = torch.flip(
                torch.cumsum(torch.flip(hist, dims=(0,)), dim=0), dims=(0,)
            )
            best_bin = int(
                torch.nonzero(at_least >= remaining, as_tuple=False)[-1].item()
            )
            bin_count = int(hist[best_bin].item())
            above = int((at_least[best_bin] - hist[best_bin]).item())
            remaining -= above
            prefix = (prefix << 8) | best_bin
            if bin_count == remaining:
                resolved_shift = shift_digit
                break

        early_done = resolved_shift >= 0
        cutoff = prefix << (resolved_shift if early_done else 0)
        needed_ties = topk if early_done else remaining
        gt = keys > cutoff
        eq = keys == cutoff
        tie_rank = torch.cumsum(eq.to(torch.int32), dim=0)
        accepted = gt | (eq & (tie_rank <= needed_ties))
        chosen = mapped_ids[accepted]
        out_indices[row, : int(chosen.numel())] = chosen[:topk]
        if return_owner_counts:
            valid_accepted = accepted & (mapped_ids >= 0)
            if bool(valid_accepted.any().item()):
                out_owner_counts[row] = torch.bincount(
                    peers[valid_accepted], minlength=world_size
                ).to(torch.int32)

    if return_owner_counts:
        return out_indices, out_owner_counts
    return out_indices


@dataclass(frozen=True)
class _DoubleBufferLayout:
    signal_bytes: int
    staging0_offset: int
    staging1_offset: int
    slot_bytes: int
    slab_bytes: int
    plane_bytes: int = 0
    counts_bytes: int = 0


def _candidate_staging_layout(
    *,
    signal_bytes: int,
    max_rows: int,
    topk: int,
    world_size: int,
    counted: bool = False,
) -> _DoubleBufferLayout:
    if signal_bytes <= 0:
        raise ValueError("signal_bytes must be positive")
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"unsupported world size {world_size}")
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    if topk <= 0 or topk % 4 != 0:
        raise ValueError("topk must be a positive multiple of 4")

    max_owner_rows = -(-max_rows // world_size)
    plane_bytes = max_owner_rows * world_size * topk * 4
    counts_bytes = max_owner_rows * world_size * 4 if counted else 0
    slot_bytes = _align_up(plane_bytes * 2 + counts_bytes, IPC_SLAB_ALIGNMENT)
    staging0_offset = _align_up(signal_bytes, IPC_SLAB_ALIGNMENT)
    staging1_offset = staging0_offset + slot_bytes
    return _DoubleBufferLayout(
        signal_bytes=signal_bytes,
        staging0_offset=staging0_offset,
        staging1_offset=staging1_offset,
        slot_bytes=slot_bytes,
        slab_bytes=staging1_offset + slot_bytes,
        plane_bytes=plane_bytes,
        counts_bytes=counts_bytes,
    )


def _tensor_from_cuda_pointer(
    pointer: int,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Create a non-owning tensor view over channel-owned CUDA storage."""
    numel = 1
    for extent in shape:
        numel *= int(extent)
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    storage = torch._C._construct_storage_from_data_pointer(
        int(pointer),
        device,
        int(nbytes),
    )
    stride: list[int] = []
    running = 1
    for extent in reversed(shape):
        stride.append(running)
        running *= int(extent)
    return torch._C._construct_CUDA_Tensor_From_Storage_And_Metadata(
        {
            "dtype": dtype,
            "size": tuple(int(value) for value in shape),
            "stride": tuple(reversed(stride)),
            "storage_offset": 0,
        },
        storage,
    )


def owner_stage_reference(
    rank_indices: torch.Tensor,
    rank_scores: torch.Tensor,
    owner_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build one DCP owner's exact row-major candidate planes."""
    if rank_indices.shape != rank_scores.shape or rank_indices.ndim != 3:
        raise ValueError(
            "rank candidates must have matching [world, rows, topk] shapes"
        )
    world_size, rows, _ = rank_indices.shape
    if rows <= 0:
        raise ValueError("rows must be positive")
    if not 0 <= owner_rank < world_size:
        raise ValueError("invalid owner rank")
    owner_rows = -(-rows // world_size)
    start = owner_rank * owner_rows
    valid = max(0, min(owner_rows, rows - start))
    indices = rank_indices.new_full(
        (owner_rows, world_size * rank_indices.shape[2]), -1
    )
    scores = rank_scores.new_full(indices.shape, -float("inf"))
    if valid:
        indices[:valid].copy_(
            rank_indices[:, start : start + valid].transpose(0, 1).flatten(1)
        )
        scores[:valid].copy_(
            rank_scores[:, start : start + valid].transpose(0, 1).flatten(1)
        )
    return indices, scores


class _IPCChannel:
    _closed = True
    _ipc_imports_closed = True
    _ipc_exports_freed = True
    _coordinated_close_complete = True

    def _init_channel(
        self,
        *,
        device: torch.device | int | str,
        exchange_group: Optional[ProcessGroup],
        ipc: Optional[CudaRTLibrary],
        owned_buffers: Optional[Sequence[_OwnedSharedBuffer]],
        stream_affine: bool,
    ) -> None:
        self.device = _normalize_device(device)
        self.exchange_group = exchange_group
        self._ipc = ipc
        self._owned_buffers = list(owned_buffers or ())
        self._stream_affine = bool(stream_affine)
        self._owner_stream_key: Optional[int] = None
        self._closed_ipc_import_indices: set[tuple[int, int]] = set()
        self._closed = False
        self._ipc_imports_closed = False
        self._ipc_exports_freed = False
        self._coordinated_close_complete = False

    def _closed_import_indices(self) -> set[tuple[int, int]]:
        closed = getattr(self, "_closed_ipc_import_indices", None)
        if closed is None:
            closed = set()
            self._closed_ipc_import_indices = closed
        return closed

    def _all_ipc_imports_closed(self, closed: set[tuple[int, int]]) -> bool:
        return all(
            (buffer_index, remote_index) in closed
            for buffer_index, shared in enumerate(self._owned_buffers)
            for remote_index, _ in enumerate(shared.remote_ptrs)
        )

    def _clear_export_views(self) -> None:
        return None

    def _detach_shared_ownership(self) -> None:
        self._clear_export_views()
        owned = getattr(self, "_owned_buffers", None)
        if owned is not None:
            owned.clear()
        self._closed = True
        self._ipc_imports_closed = True
        self._ipc_exports_freed = True
        self._coordinated_close_complete = True

    def _bind_stream(self) -> None:
        if not self._stream_affine or self.device.type != "cuda":
            return
        # CUDA graph capture substitutes a torch-owned capture stream handle
        # for the logical stream.  Keep affinity bound to the caller's eager
        # stream so the same channel can be warmed, captured, and reused.
        if _is_current_stream_capturing(self.device):
            return
        stream_key = _current_stream_key(self.device)
        if stream_key is None:
            return
        if self._owner_stream_key is None:
            self._owner_stream_key = int(stream_key)
        elif self._owner_stream_key != int(stream_key):
            raise RuntimeError(
                f"{type(self).__name__} is stream-affine; create one instance "
                "per CUDA stream"
            )

    def _close_ipc_imports_strict(self) -> None:
        if self._ipc_imports_closed:
            return
        self._closed = True
        failures: list[tuple[str, Exception]] = []
        closed = self._closed_import_indices()
        has_open_imports = any(
            (buffer_index, remote_index) not in closed
            for buffer_index, shared in enumerate(self._owned_buffers)
            for remote_index, _ in enumerate(shared.remote_ptrs)
        )
        if has_open_imports:
            if self._ipc is not None:
                try:
                    with _ipc_device_scope(self.device, self._ipc):
                        for buffer_index, shared in enumerate(self._owned_buffers):
                            for remote_index, ptr in enumerate(shared.remote_ptrs):
                                key = (buffer_index, remote_index)
                                if key in closed:
                                    continue
                                try:
                                    self._ipc.cudaIpcCloseMemHandle(ptr)
                                except Exception as exc:
                                    failures.append((f"CUDA IPC import {ptr}", exc))
                                else:
                                    closed.add(key)
                except Exception as exc:
                    failures.append(("CUDA device scope for IPC import close", exc))
            else:
                failures.append(
                    (
                        "CUDA IPC imports",
                        RuntimeError("CUDA runtime is unavailable for IPC unmap"),
                    )
                )

        if not failures and self._all_ipc_imports_closed(closed):
            self._ipc_imports_closed = True
        if failures:
            _raise_local_cleanup_errors(
                type(self).__name__, "IPC import close", failures
            )

    def _free_ipc_exports_strict(self) -> None:
        if self._ipc_exports_freed:
            return
        self._close_ipc_imports_strict()
        self._clear_export_views()
        failures: list[tuple[str, Exception]] = []
        remaining = list(self._owned_buffers)
        if remaining:
            if self._ipc is not None:
                freed_indices: set[int] = set()
                try:
                    with _ipc_device_scope(self.device, self._ipc):
                        for idx, shared in enumerate(remaining):
                            try:
                                self._ipc.cudaFree(shared.local_ptr)
                            except Exception as exc:
                                failures.append(
                                    (f"CUDA IPC export {shared.local_ptr}", exc)
                                )
                            else:
                                freed_indices.add(idx)
                except Exception as exc:
                    failures.append(("CUDA device scope for IPC export free", exc))
                finally:
                    self._owned_buffers = [
                        shared
                        for idx, shared in enumerate(remaining)
                        if idx not in freed_indices
                    ]
            else:
                failures.append(
                    (
                        "CUDA IPC exports",
                        RuntimeError("CUDA runtime is unavailable for export free"),
                    )
                )
        if not self._owned_buffers and not failures:
            self._ipc_exports_freed = True
        if failures:
            _raise_local_cleanup_errors(
                type(self).__name__, "IPC export free", failures
            )

    def _close_ipc_imports(self) -> None:
        self._close_ipc_imports_strict()

    def _free_ipc_exports(self) -> None:
        self._free_ipc_exports_strict()

    def close(self) -> None:
        """Release IPC resources; forbidden while inside an active ``capture()`` context."""
        if getattr(self, "_capture_context_depth", 0):
            raise RuntimeError(
                f"cannot close {type(self).__name__} inside an active capture() context"
            )
        if getattr(self, "_coordinated_close_complete", False):
            return
        with cuda_device_context(self.device):
            _coordinated_close_channels(
                (self,),
                exchange_group=self.exchange_group,
                device=self.device,
            )

    def close_coordinated(self) -> None:
        """Collectively close peer mappings before freeing exported storage."""
        self.close()

    def __del__(
        self,
        _quarantine: dict[int, object] = _ABANDONED_PCIE_RUNTIME_QUARANTINE,
    ) -> None:
        # Never unmap or free potentially in-flight CUDA IPC resources from GC.
        # Retaining the instance preserves IPC ownership until process exit;
        # explicit close() / close_coordinated() is the only synchronized path.
        if getattr(self, "_coordinated_close_complete", False):
            return
        if getattr(self, "_owned_buffers", ()):
            _quarantine[id(self)] = self


class PCIeDCPTopKOwnerExchange(_IPCChannel):
    """Write exact DCP candidates directly into each row owner's IPC slab.

    Rank r receives the contiguous row partition beginning at
    r*ceil(rows/world_size), with (-1,-inf) padding for missing rows. IDs and
    FP32 score words retain their exact bits and rank-major candidate order.

    Captured calls or explicit graph-view reservation bind one staging slot.
    They must replay serially, with consumers on the capture stream before
    the next call. Use separate instances for independently replayable graphs.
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
        max_rows: int,
        topk: int,
        exchange_group: Optional[ProcessGroup] = None,
        ipc: Optional[CudaRTLibrary] = None,
        owned_buffers: Optional[Sequence[_OwnedSharedBuffer]] = None,
        ext_module=None,
        stream_affine: bool = True,
        counted: bool = False,
        max_resident_blocks: int | None = None,
    ) -> None:
        # Compatibility-only: native extension injection was removed.
        del ext_module
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(f"unsupported world size {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world size {world_size}")
        if max_rows <= 0:
            raise ValueError("max_rows must be positive")
        if topk <= 0 or topk % 4 != 0:
            raise ValueError("topk must be a positive multiple of 4")
        if not (
            len(signal_ptrs) == len(staging0_ptrs) == len(staging1_ptrs) == world_size
        ):
            raise ValueError("signal and staging pointers must match world size")
        if max_resident_blocks is not None and (
            isinstance(max_resident_blocks, bool)
            or not isinstance(max_resident_blocks, int)
            or max_resident_blocks <= 0
        ):
            raise ValueError(
                f"max_resident_blocks must be a positive integer or None, "
                f"got {max_resident_blocks!r}"
            )

        device_obj = _normalize_device(device)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_rows = int(max_rows)
        self.max_owner_rows = -(-self.max_rows // self.world_size)
        self.topk = int(topk)
        self.counted = bool(counted)
        # Keep direct construction rank-invariant when max_resident_blocks is omitted.
        # Clamping to a rank-local visible SM count would diverge launch grids across
        # heterogeneous ranks and deadlock block_pair_barrier; require_min_compute_sms
        # fails closed if an unclamped grid exceeds local SM capacity, while
        # from_exchange_group() negotiates the cross-rank minimum and passes it explicitly.
        resolved_resident = (
            _MAX_BLOCKS if max_resident_blocks is None else int(max_resident_blocks)
        )
        self._max_resident_blocks = min(_MAX_BLOCKS, max(1, resolved_resident))
        self._signal_ptrs = tuple(int(ptr) for ptr in signal_ptrs)
        self._staging_ptrs = (
            tuple(int(ptr) for ptr in staging0_ptrs),
            tuple(int(ptr) for ptr in staging1_ptrs),
        )
        self._candidate_plane_elems = self.max_owner_rows * self.world_size * self.topk
        self._next_slot = 0
        self._last_slot: Optional[int] = None
        self._last_op_was_stage = False
        self._has_captured_graph = False
        self._graph_slot: Optional[int] = None
        self._capture_context_depth = 0
        self._capture_call_count = 0
        self._captured_call_count = 0
        self._active_capture_id: int | None = None
        self._capture_last_slot: Optional[int] = None
        self._capture_had_captured_op = False
        self._capture_prior_was_stage = False
        self._prepared_fused_launchers: dict[tuple[int, bool, bool], Callable] = {}
        candidate_shape = (self.max_owner_rows, self.world_size * self.topk)
        if device_obj.type == "cuda":
            self._candidate_views = tuple(
                (
                    _tensor_from_cuda_pointer(
                        slot_ptrs[self.rank],
                        candidate_shape,
                        dtype=torch.int32,
                        device=device_obj,
                    ),
                    _tensor_from_cuda_pointer(
                        slot_ptrs[self.rank] + self._candidate_plane_elems * 4,
                        candidate_shape,
                        dtype=torch.float32,
                        device=device_obj,
                    ),
                )
                for slot_ptrs in self._staging_ptrs
            )
        else:
            # CPU construction remains useful for validation-only unit tests;
            # no launch is possible until tests install synthetic views.
            self._candidate_views = ()
        self._count_views = ()
        if device_obj.type == "cuda" and self.counted:
            count_shape = (self.max_owner_rows, self.world_size)
            self._count_views = tuple(
                _tensor_from_cuda_pointer(
                    slot_ptrs[self.rank] + 2 * self._candidate_plane_elems * 4,
                    count_shape,
                    dtype=torch.int32,
                    device=device_obj,
                )
                for slot_ptrs in self._staging_ptrs
            )
        self._init_channel(
            device=device_obj,
            exchange_group=exchange_group,
            ipc=ipc,
            owned_buffers=owned_buffers,
            stream_affine=stream_affine,
        )

    def _clear_export_views(self) -> None:
        self._candidate_views = ()
        self._count_views = ()
        prepared_fused = getattr(self, "_prepared_fused_launchers", None)
        if prepared_fused is not None:
            prepared_fused.clear()

    @classmethod
    def from_exchange_group(
        cls,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_rows: int,
        topk: int,
        ext_module=None,
        stream_affine: bool = True,
        ipc=None,
    ) -> "PCIeDCPTopKOwnerExchange":
        """Allocate peer staging through the caller's recording allocator when supplied."""
        rank = dist.get_rank(group=exchange_group)
        world_size = dist.get_world_size(group=exchange_group)
        device_obj = _normalize_device(device)
        if device_obj.type != "cuda":
            raise ValueError("DCP top-k owner exchange requires a CUDA device")
        target_device = (
            torch.device("cuda", _cuda_device_index(device_obj))
            if device_obj.index is None
            else device_obj
        )
        ipc = CudaRTLibrary() if ipc is None else ipc
        slab: Optional[_OwnedSharedBuffer] = None
        runtime: Optional[PCIeDCPTopKOwnerExchange] = None
        init_error: BaseException | None = None
        with cuda_device_context(target_device):
            try:
                with _ipc_device_scope(target_device, ipc):
                    local_sms = int(get_visible_sm_count(device_obj))
                    local_raw = (
                        int(max_rows)
                        if not isinstance(max_rows, bool) and isinstance(max_rows, int)
                        else repr(max_rows),
                        int(topk)
                        if not isinstance(topk, bool) and isinstance(topk, int)
                        else repr(topk),
                        True,
                    )
                    gathered_raw: list[object] = [None] * world_size
                    dist.all_gather_object(
                        gathered_raw, (local_raw, local_sms), group=exchange_group
                    )
                    raw_geoms = [entry[0] for entry in gathered_raw]
                    gathered_sms = [int(entry[1]) for entry in gathered_raw]
                    if len(set(raw_geoms)) != 1:
                        raise ValueError(
                            "PCIeDCPTopKOwnerExchange peer slab geometry contract differs "
                            f"across exchange_group ranks: {raw_geoms!r}"
                        )
                    max_resident_blocks = min(_MAX_BLOCKS, max(1, min(gathered_sms)))
                    layout = _candidate_staging_layout(
                        signal_bytes=_SIGNAL_BYTES,
                        max_rows=max_rows,
                        topk=topk,
                        world_size=world_size,
                        counted=True,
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
                            exchange_group=exchange_group,
                            ipc=ipc,
                            owned_buffers=[slab],
                            ext_module=ext_module,
                            stream_affine=stream_affine,
                            counted=True,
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
                owner="PCIeDCPTopKOwnerExchange",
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
        max_rows: int,
        topk: int,
        ext_module=None,
        stream_affine: bool = True,
        ipc=None,
    ) -> "PCIeDCPTopKOwnerExchange":
        return cls.from_exchange_group(
            exchange_group=process_group,
            device=device,
            max_rows=max_rows,
            topk=topk,
            ext_module=ext_module,
            stream_affine=stream_affine,
            ipc=ipc,
        )

    def stage_candidates(
        self,
        local_indices: torch.Tensor,
        local_scores: torch.Tensor,
        local_counts: torch.Tensor | None = None,
        *,
        plan: Plan,
        threads: int | None = None,
        block_limit: int | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Stage candidates through the session-prepared native launcher.

        All ranks must use the same counted or full-width mode. Counted calls
        clamp each supplied length to [0, topk] and transfer its prefix in
        four-candidate packs, plus the exact clamped count. The final pack may
        contain extra words, and untransferred storage retains earlier data.
        Consumers must mask everything beyond each count before processing.
        Returned views belong to this channel and expire on reuse or close.
        """
        state = require_prepared(plan, "comm.pcie", self.device)
        state.require_runtime(self)
        call = state.query.call
        prepared_threads = int(call["threads"])
        prepared_limit = int(call["block_limit"])
        if int(local_indices.shape[0]) != int(call["rows"]):
            raise ValueError("rows differs from the prepared DCP top-k plan")
        if bool(call.get("length_aware", False)) != (local_counts is not None):
            raise ValueError("candidate counts differ from the prepared DCP top-k plan")
        if threads is not None and int(threads) != prepared_threads:
            raise ValueError("threads differs from the prepared DCP top-k plan")
        if block_limit is not None and int(block_limit) != prepared_limit:
            raise ValueError("block_limit differs from the prepared DCP top-k plan")
        with _device_guard(self.device):
            return self._stage_candidates_on_device(
                local_indices,
                local_scores,
                local_counts,
                launcher=state.launcher(),
                threads=prepared_threads,
                block_limit=prepared_limit,
            )

    def graph_candidate_views(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Reserve stable outputs for serial captured calls without running a kernel.

        Each owner retains ceil(rows/world) slots; rows beyond the input are
        (-1, -inf) padding. Consumers must finish on the same stream before
        another captured call reuses these channel-owned views.
        """
        if not 0 < rows <= self.max_rows:
            raise ValueError("graph rows must fit the owner exchange capacity")
        if self._closed or not self._candidate_views:
            raise RuntimeError("graph candidate views require an open CUDA channel")
        if self._graph_slot is None:
            self._graph_slot = self._next_slot
        owner_rows = -(-rows // self.world_size)
        return tuple(
            view[:owner_rows] for view in self._candidate_views[self._graph_slot]
        )

    def graph_count_views(self, rows: int) -> torch.Tensor:
        """Return the stable per-peer valid counts beside the candidate planes."""
        if not 0 < rows <= self.max_rows:
            raise ValueError("graph rows must fit the owner exchange capacity")
        if self._closed or not self._count_views:
            raise RuntimeError("graph count views require a counted open CUDA channel")
        if self._graph_slot is None:
            self._graph_slot = self._next_slot
        owner_rows = -(-rows // self.world_size)
        return self._count_views[self._graph_slot][:owner_rows]

    @contextmanager
    def capture(self, *, plan: Plan | None = None):
        """Serialize capture for owner staging or fused replicated top-k merge.

        When ``plan`` is supplied, validates the prepared ``stage_candidates``
        plan before entering the capture scope. When omitted, opens a capture
        scope directly for fused replicated top-k merge with ping-pong slot
        alternation.
        """
        if plan is not None:
            state = require_prepared(plan, "comm.pcie", self.device)
            with self._capture_prepared(state):
                yield self
            return
        with self._capture_scope():
            yield self

    @contextmanager
    def _capture_prepared(self, state):
        """Capture a materialized candidate before its owning plan is selected."""
        state.require_runtime(self)
        with self._capture_scope():
            yield self

    @contextmanager
    def _capture_scope(self):
        if self._closed:
            raise RuntimeError("PCIeDCPTopKOwnerExchange is closed")
        if self._capture_context_depth:
            raise RuntimeError("overlapping DCP top-k capture contexts are not allowed")
        self._capture_context_depth = 1
        self._capture_call_count = 0
        self._captured_call_count = 0
        self._active_capture_id = None
        self._capture_last_slot = None
        self._capture_had_captured_op = False
        self._capture_prior_was_stage = False
        try:
            yield self
        finally:
            had_captured_op = self._capture_had_captured_op
            self._capture_context_depth = 0
            self._capture_call_count = 0
            self._captured_call_count = 0
            self._active_capture_id = None
            self._capture_last_slot = None
            self._capture_had_captured_op = False
            self._capture_prior_was_stage = False
            if had_captured_op:
                # Replays execute outside Python and may leave either staging
                # slot active on a peer; force an entry barrier on later eager
                # calls until a fresh capture starts.
                self._last_slot = _BOTH_SLOTS_DIRTY

    def fused_row_capacity(self, max_fused_rows: int = DEFAULT_FUSED_MAX_ROWS) -> int:
        """Return the maximum rows accepted by ``fused_merge`` using existing staging."""
        if (
            isinstance(max_fused_rows, bool)
            or not isinstance(max_fused_rows, int)
            or max_fused_rows <= 0
        ):
            raise ValueError(
                f"max_fused_rows must be a positive integer, got {max_fused_rows!r}"
            )
        return min(int(max_fused_rows), self.max_owner_rows)

    def prepare_fused_merge_kernel(
        self,
        *,
        threads: int | None = None,
        convert_l2g: bool = True,
        emit_owner_counts: bool = False,
    ) -> None:
        """Eagerly compile and retain a fused replicated top-k launcher before capture."""
        resolved_threads = (
            (256 if self.topk <= 512 else 512) if threads is None else threads
        )
        _validate_launch_config(
            threads=resolved_threads,
            block_limit=1,
            world_size=self.world_size,
        )
        if self._closed or self.device.type != "cuda":
            return
        key = (int(resolved_threads), bool(convert_l2g), bool(emit_owner_counts))
        if key in self._prepared_fused_launchers:
            return
        with _device_guard(self.device):
            dev_idx = _cuda_device_index(self.device)
            self._prepared_fused_launchers[key] = _get_compiled_fused_topk_merge(
                world_size=self.world_size,
                rank=self.rank,
                topk=self.topk,
                threads=key[0],
                convert_l2g=key[1],
                emit_owner_counts=key[2],
                device_index=dev_idx,
            )

    def _validate_no_staging_overlap(
        self,
        slot: int,
        operands: Sequence[tuple[str, torch.Tensor]],
    ) -> None:
        """Reject any operand overlapping this rank's active staging slot storage."""
        stage_views: list[torch.Tensor] = []
        if slot < len(self._candidate_views):
            stage_views.extend(self._candidate_views[slot])
        if slot < len(self._count_views):
            stage_views.append(self._count_views[slot])

        slot_base = self._staging_ptrs[slot][self.rank]
        slot_span_bytes = 2 * self._candidate_plane_elems * 4 + (
            self.max_owner_rows * self.world_size * 4 if self.counted else 0
        )
        slot_end = slot_base + slot_span_bytes

        for label, tensor in operands:
            if any(_tensors_overlap_storage(tensor, view) for view in stage_views):
                raise ValueError(f"{label} must not overlap active staging slot {slot}")
            if (
                self.device.type == "cuda"
                and not hasattr(tensor, "fake_mode")
                and tensor.numel() > 0
            ):
                span = _tensor_byte_span(tensor)
                ptr = int(tensor.untyped_storage().data_ptr())
                if span is not None and ptr != 0:
                    t_lo, t_hi = ptr + span[0], ptr + span[1]
                    if t_lo < slot_end and slot_base < t_hi:
                        raise ValueError(
                            f"{label} must not overlap active staging slot {slot}"
                        )

    def _plan_fused_slot_and_entry_barrier(
        self,
        *,
        capturing: bool,
        capture_id: int | None = None,
        wait_for_prior_consumer: bool | None,
        slot: int | None,
    ) -> tuple[
        int,
        bool,
        int,
        int | None,
        int,
        int,
        int | None,
        int | None,
        bool,
        bool,
    ]:
        """Plan ping-pong slot and entry barrier for ``fused_merge`` without mutating state."""
        if capturing and self._capture_context_depth <= 0:
            raise RuntimeError(
                "DCP top-k CUDA graph capture requires an active owner.capture() context"
            )
        if slot is not None:
            if (
                isinstance(slot, bool)
                or not isinstance(slot, int)
                or slot not in (0, 1)
            ):
                raise ValueError(f"slot must be 0 or 1, got {slot!r}")
            resolved_slot = slot
            next_slot_after = resolved_slot ^ 1
        else:
            resolved_slot = self._next_slot
            next_slot_after = self._next_slot ^ 1

        if wait_for_prior_consumer is not None and not isinstance(
            wait_for_prior_consumer, bool
        ):
            raise ValueError(
                f"wait_for_prior_consumer must be a bool or None, got {wait_for_prior_consumer!r}"
            )

        # When capturing, a concrete capture sequence ID is required to prove two
        # calls belong to the same CUgraph recording; if capture_id is unavailable
        # (None) or changed, treat the call as a new recording boundary so entry
        # barriers are never suppressed across distinct graphs.
        new_capture_boundary = capturing and (
            capture_id is None or capture_id != self._active_capture_id
        )
        effective_captured_call_count = (
            0 if new_capture_boundary else self._captured_call_count
        )

        has_captured_after = self._has_captured_graph or bool(capturing)
        if self._capture_context_depth > 0:
            if capturing:
                # First recorded call in a graph capture (including any new
                # capture sequence ID or unavailable capture ID inside the same
                # capture() scope), any call reusing the same slot, or any call
                # immediately following stage_candidates waits for prior consumers
                # so graphs of any call count remain race-free across replays.
                mandatory_wait = (
                    effective_captured_call_count == 0
                    or capture_id is None
                    or resolved_slot == self._capture_last_slot
                    or self._capture_prior_was_stage
                )
            else:
                mandatory_wait = (
                    self._capture_call_count == 0
                    or self._has_captured_graph
                    or resolved_slot == self._graph_slot
                    or resolved_slot == self._last_slot
                    or self._last_slot == _BOTH_SLOTS_DIRTY
                    or self._last_op_was_stage
                    or resolved_slot == self._capture_last_slot
                    or self._capture_prior_was_stage
                )
        else:
            mandatory_wait = (
                self._has_captured_graph
                or resolved_slot == self._graph_slot
                or resolved_slot == self._last_slot
                or self._last_slot == _BOTH_SLOTS_DIRTY
                or self._last_op_was_stage
            )

        if wait_for_prior_consumer is False and mandatory_wait:
            raise ValueError(
                "wait_for_prior_consumer=False is unsafe when a prior consumer barrier is required"
            )
        entry_barrier = mandatory_wait or bool(wait_for_prior_consumer)

        last_slot_after: int | None = (
            _BOTH_SLOTS_DIRTY
            if (self._last_slot == _BOTH_SLOTS_DIRTY and not entry_barrier)
            else resolved_slot
        )
        capture_calls_after = (
            self._capture_call_count + 1
            if self._capture_context_depth > 0
            else self._capture_call_count
        )
        if self._capture_context_depth > 0:
            if capturing:
                captured_calls_after = (
                    0 if capture_id is None else effective_captured_call_count + 1
                )
                active_capture_id_after = capture_id
                capture_had_captured_after = True
            else:
                captured_calls_after = 0
                active_capture_id_after = None
                capture_had_captured_after = self._capture_had_captured_op
            capture_last_slot_after: int | None = resolved_slot
        else:
            captured_calls_after = 0
            active_capture_id_after = None
            capture_last_slot_after = self._capture_last_slot
            capture_had_captured_after = self._capture_had_captured_op
        return (
            resolved_slot,
            entry_barrier,
            next_slot_after,
            last_slot_after,
            capture_calls_after,
            captured_calls_after,
            active_capture_id_after,
            capture_last_slot_after,
            capture_had_captured_after,
            has_captured_after,
        )

    def fused_merge(
        self,
        local_indices: torch.Tensor,
        local_scores: torch.Tensor,
        active: torch.Tensor,
        out: torch.Tensor,
        *,
        group_records: int = 0,
        owner_counts_out: torch.Tensor | None = None,
        plan: Plan | None = None,
        threads: int | None = None,
        block_limit: int | None = None,
        max_fused_rows: int = DEFAULT_FUSED_MAX_ROWS,
        wait_for_prior_consumer: bool | None = None,
        slot: int | None = None,
        launcher=None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Exchange small-batch candidates and compute replicated exact top-k in one kernel.

        Reuses the existing ``staging0`` / ``staging1`` peer slots with zero
        additional peer memory by requiring ``rows <= min(max_fused_rows, max_owner_rows)``.
        Because no downstream kernel reads the staging slot after return, calls
        inside a CUDA graph capture alternate ``staging0`` and ``staging1``
        without pinning ``_graph_slot``.

        When ``group_records > 0``, valid local IDs whose mapped global index
        exceeds ``0x7FFF_FFFF`` (signed ``int32`` max) are clamped to ``-1``
        and excluded from ``owner_counts_out``.
        """
        if self._closed:
            raise RuntimeError("PCIeDCPTopKOwnerExchange is closed")
        if plan is not None:
            raise ValueError(
                "fused_merge does not accept a staging preparation plan; "
                "pre-compile via prepare_fused_merge_kernel() and pass plan=None"
            )
        if (
            isinstance(group_records, bool)
            or not isinstance(group_records, int)
            or group_records < 0
            or group_records > _INT32_MAX
        ):
            raise ValueError(
                f"group_records must be an integer in [0, {_INT32_MAX}], got {group_records!r}"
            )
        row_limit = self.fused_row_capacity(max_fused_rows)

        if (
            local_indices.device != self.device
            or local_scores.device != self.device
            or active.device != self.device
            or out.device != self.device
        ):
            raise ValueError("inputs and output must be on the runtime device")
        if local_indices.dtype != torch.int32:
            raise ValueError("local_indices must be int32")
        if local_scores.dtype != torch.float32:
            raise ValueError("local_scores must be float32")
        if local_indices.shape != local_scores.shape or local_indices.ndim != 2:
            raise ValueError("inputs must have matching [rows, topk] shapes")
        rows, topk = (int(value) for value in local_indices.shape)
        if rows <= 0 or rows > row_limit:
            raise ValueError(
                f"fused_merge rows ({rows}) must be in (0, {row_limit}] "
                f"(max_fused_rows={max_fused_rows}, max_owner_rows={self.max_owner_rows})"
            )
        if topk != self.topk:
            raise ValueError(f"topk {topk} does not match configured topk {self.topk}")
        if (
            active.ndim != 1
            or int(active.shape[0]) != rows
            or active.dtype not in (torch.bool, torch.uint8)
        ):
            raise ValueError(f"active must be bool or uint8 ({rows},) on {self.device}")
        if out.dtype != torch.int32 or tuple(out.shape) != (rows, topk):
            raise ValueError(f"out must be int32 ({rows}, {topk}) on {self.device}")
        if (
            not local_indices.is_contiguous()
            or not local_scores.is_contiguous()
            or not active.is_contiguous()
            or not out.is_contiguous()
        ):
            raise ValueError("inputs and output must be contiguous")

        emit_owner_counts = owner_counts_out is not None
        if emit_owner_counts:
            if (
                owner_counts_out.device != self.device
                or owner_counts_out.dtype != torch.int32
                or tuple(owner_counts_out.shape) != (rows, self.world_size)
                or not owner_counts_out.is_contiguous()
            ):
                raise ValueError(
                    f"owner_counts_out must be contiguous int32 "
                    f"({rows}, {self.world_size}) on {self.device}"
                )

        if self.device.type == "cuda":
            for label, tensor, align in (
                ("local_indices", local_indices, 16),
                ("local_scores", local_scores, 16),
                ("out", out, 4),
                *(
                    (("owner_counts_out", owner_counts_out, 4),)
                    if emit_owner_counts
                    else ()
                ),
            ):
                if (
                    not hasattr(tensor, "fake_mode")
                    and int(tensor.data_ptr()) % align != 0
                ):
                    raise ValueError(
                        f"CUDA fused_merge requires {align}-byte aligned {label} pointer"
                    )

        # Reject storage aliasing between outputs and live inputs or each other.
        live_inputs = (local_indices, local_scores, active)
        if any(_tensors_overlap_storage(out, inp) for inp in live_inputs):
            raise ValueError("out must not overlap input tensors")
        if emit_owner_counts:
            if _tensors_overlap_storage(owner_counts_out, out) or any(
                _tensors_overlap_storage(owner_counts_out, inp) for inp in live_inputs
            ):
                raise ValueError("owner_counts_out must not overlap inputs or out")

        resolved_threads, blocks = compute_fused_merge_launch_config(
            rows=rows,
            topk=topk,
            threads=threads,
            block_limit=block_limit,
            max_resident_blocks=self._max_resident_blocks,
            world_size=self.world_size,
        )
        convert_l2g = group_records > 0
        kernel_group_records = group_records if convert_l2g else 1

        with _device_guard(self.device):
            self._bind_stream()
            capturing = _is_current_stream_capturing(self.device)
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
                capture_last_slot_after,
                capture_had_captured_after,
                has_captured_after,
            ) = self._plan_fused_slot_and_entry_barrier(
                capturing=capturing,
                capture_id=capture_id,
                wait_for_prior_consumer=wait_for_prior_consumer,
                slot=slot,
            )

            staging_inputs: list[tuple[str, torch.Tensor]] = [
                ("local_indices", local_indices),
                ("local_scores", local_scores),
                ("active", active),
            ]
            staging_outputs: list[tuple[str, torch.Tensor]] = [("out", out)]
            if emit_owner_counts:
                assert owner_counts_out is not None
                staging_outputs.append(("owner_counts_out", owner_counts_out))
            self._validate_no_staging_overlap(
                resolved_slot, staging_inputs + staging_outputs
            )
            # Step 4 reads active and writes outputs after the mid-kernel barrier,
            # so neither active nor outputs may alias the inactive ping-pong slot;
            # a faster peer can start the next alternating call without an entry
            # barrier and overwrite that slot before this rank finishes Step 4.
            self._validate_no_staging_overlap(
                resolved_slot ^ 1, [("active", active), *staging_outputs]
            )

            if launcher is None and self.device.type == "cuda":
                key = (resolved_threads, convert_l2g, emit_owner_counts)
                if key not in self._prepared_fused_launchers:
                    if in_capture:
                        raise RuntimeError(
                            "PCIeDCPTopKOwnerExchange.fused_merge requires "
                            "prepare_fused_merge_kernel() before CUDA graph capture"
                        )
                    self.prepare_fused_merge_kernel(
                        threads=resolved_threads,
                        convert_l2g=convert_l2g,
                        emit_owner_counts=emit_owner_counts,
                    )
                launcher = self._prepared_fused_launchers[key]

            self._launch_fused_merge(
                launcher,
                local_indices,
                local_scores,
                active,
                out,
                owner_counts_out=owner_counts_out,
                slot=resolved_slot,
                rows=rows,
                group_records=kernel_group_records,
                convert_l2g=convert_l2g,
                threads=resolved_threads,
                blocks=blocks,
                wait_for_prior_consumer=entry_barrier,
            )

        # Commit ping-pong and capture state transactionally after launch.
        self._next_slot = next_slot_after
        self._last_slot = last_slot_after
        self._last_op_was_stage = False
        self._capture_call_count = capture_calls_after
        self._captured_call_count = captured_calls_after
        self._active_capture_id = active_capture_id_after
        self._capture_last_slot = capture_last_slot_after
        self._capture_had_captured_op = capture_had_captured_after
        if self._capture_context_depth > 0:
            self._capture_prior_was_stage = False
        self._has_captured_graph = has_captured_after

        if emit_owner_counts:
            return out, owner_counts_out
        return out

    def _launch_fused_merge(
        self,
        launcher,
        local_indices: torch.Tensor,
        local_scores: torch.Tensor,
        active: torch.Tensor,
        out: torch.Tensor,
        *,
        owner_counts_out: torch.Tensor | None,
        slot: int,
        rows: int,
        group_records: int,
        convert_l2g: bool,
        threads: int,
        blocks: int,
        wait_for_prior_consumer: bool,
    ) -> None:
        del convert_l2g, threads
        if launcher is None:
            raise RuntimeError("DCP top-k fused merge launch requires a CUDA device")
        with _device_guard(self.device):
            launcher(
                local_indices.data_ptr(),
                local_scores.data_ptr(),
                active.data_ptr(),
                out.data_ptr(),
                None if owner_counts_out is None else owner_counts_out.data_ptr(),
                self._staging_ptrs[slot],
                self._signal_ptrs,
                rows,
                group_records,
                self._candidate_plane_elems,
                blocks,
                wait_for_prior_consumer,
            )

    def _stage_candidates_on_device(
        self,
        local_indices: torch.Tensor,
        local_scores: torch.Tensor,
        local_counts: torch.Tensor | None = None,
        *,
        launcher,
        threads: int,
        block_limit: int,
    ) -> tuple[torch.Tensor, ...]:
        if self._closed:
            raise RuntimeError("PCIeDCPTopKOwnerExchange is closed")
        if local_indices.device != self.device or local_scores.device != self.device:
            raise ValueError("inputs must be on the runtime device")
        if local_indices.dtype != torch.int32:
            raise ValueError("local_indices must be int32")
        if local_scores.dtype != torch.float32:
            raise ValueError("local_scores must be float32")
        if local_indices.shape != local_scores.shape or local_indices.ndim != 2:
            raise ValueError("inputs must have matching [rows, topk] shapes")
        rows, topk = (int(value) for value in local_indices.shape)
        if rows <= 0 or rows > self.max_rows:
            raise ValueError(f"rows must be in (0, {self.max_rows}]")
        if topk != self.topk:
            raise ValueError(f"topk {topk} does not match configured topk {self.topk}")
        if not local_indices.is_contiguous() or not local_scores.is_contiguous():
            raise ValueError("inputs must be contiguous")
        if local_counts is not None:
            if not self.counted:
                raise ValueError("candidate counts require a counted owner exchange")
            if (
                local_counts.device != self.device
                or local_counts.dtype != torch.int32
                or local_counts.shape != (rows,)
                or not local_counts.is_contiguous()
            ):
                raise ValueError(
                    "local_counts must be contiguous int32 row counts on the runtime device"
                )
        _validate_launch_config(
            threads=int(threads),
            block_limit=int(block_limit),
            world_size=self.world_size,
        )
        self._bind_stream()
        owner_packs = (-(-rows // self.world_size)) * (self.topk // 4)
        blocks = max(
            1,
            min(
                int(block_limit),
                self._max_resident_blocks,
                (owner_packs + threads - 1) // threads,
            ),
        )
        capturing = _is_current_stream_capturing(self.device)
        capture_id = _current_stream_capture_id(self.device) if capturing else None
        if capturing:
            if self._capture_context_depth <= 0:
                raise RuntimeError(
                    "DCP top-k CUDA graph capture requires an active "
                    "owner.capture() context"
                )
        graph_slot_after = (
            self._next_slot
            if (capturing and self._graph_slot is None)
            else self._graph_slot
        )
        if graph_slot_after is not None:
            slot = graph_slot_after
            next_slot_after = self._next_slot
            wait_for_prior_consumer = True
        else:
            slot = self._next_slot
            next_slot_after = self._next_slot ^ 1
            wait_for_prior_consumer = (
                self._has_captured_graph
                or self._last_slot == _BOTH_SLOTS_DIRTY
                or slot == self._last_slot
            )
        stage_inputs: list[tuple[str, torch.Tensor]] = [
            ("local_indices", local_indices),
            ("local_scores", local_scores),
        ]
        if local_counts is not None:
            stage_inputs.append(("local_counts", local_counts))
        self._validate_no_staging_overlap(slot, stage_inputs)
        self._launch_stage(
            launcher,
            local_indices,
            local_scores,
            local_counts,
            slot=slot,
            rows=rows,
            threads=int(threads),
            blocks=blocks,
            wait_for_prior_consumer=wait_for_prior_consumer,
        )
        self._graph_slot = graph_slot_after
        self._next_slot = next_slot_after
        self._last_slot = slot
        self._last_op_was_stage = True
        if capturing:
            self._has_captured_graph = True
        if self._capture_context_depth > 0:
            self._capture_call_count += 1
            if capturing:
                self._capture_had_captured_op = True
                if capture_id is not None and capture_id != self._active_capture_id:
                    self._captured_call_count = 1
                    self._active_capture_id = capture_id
                else:
                    self._captured_call_count += 1
            else:
                self._captured_call_count = 0
                self._active_capture_id = None
            self._capture_last_slot = slot
            self._capture_prior_was_stage = True
        candidate_views = self._candidate_views[slot] if self._candidate_views else ()
        if not candidate_views:
            raise RuntimeError("DCP top-k candidate views require a CUDA device")
        owner_rows = -(-rows // self.world_size)
        candidate_indices = candidate_views[0][:owner_rows]
        candidate_scores = candidate_views[1][:owner_rows]
        expected = (owner_rows, self.world_size * self.topk)
        _validate_candidate_view(
            candidate_indices,
            expected=expected,
            dtype=torch.int32,
            device=self.device,
            label="index",
        )
        _validate_candidate_view(
            candidate_scores,
            expected=expected,
            dtype=torch.float32,
            device=self.device,
            label="score",
        )
        if local_counts is not None:
            candidate_counts = self._count_views[slot][:owner_rows]
            _validate_candidate_view(
                candidate_counts,
                expected=(owner_rows, self.world_size),
                dtype=torch.int32,
                device=self.device,
                label="count",
            )
            return candidate_indices, candidate_scores, candidate_counts
        return candidate_indices, candidate_scores

    def _launch_stage(
        self,
        launcher,
        local_indices: torch.Tensor,
        local_scores: torch.Tensor,
        local_counts: torch.Tensor | None = None,
        *,
        slot: int,
        rows: int,
        threads: int,
        blocks: int,
        wait_for_prior_consumer: bool,
    ) -> None:
        with torch.cuda.device(self.device):
            launcher(
                local_indices.data_ptr(),
                local_scores.data_ptr(),
                None if local_counts is None else local_counts.data_ptr(),
                self._staging_ptrs[slot],
                self._signal_ptrs,
                rows,
                self._candidate_plane_elems,
                blocks,
                wait_for_prior_consumer,
            )


def _validate_candidate_view(
    tensor: torch.Tensor,
    *,
    expected: tuple[int, int],
    dtype: torch.dtype,
    device: torch.device,
    label: str,
) -> None:
    if (
        tuple(tensor.shape) != expected
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise RuntimeError(f"channel returned an invalid candidate {label} view")
