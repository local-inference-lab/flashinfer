"""Registered device staging and byte gathering for immutable disk row planes."""

from __future__ import annotations

from dataclasses import dataclass
import sys

import torch


import triton
import triton.language as tl


@triton.jit
def _gather(arena, descriptors, weights, scales, BLOCK: tl.constexpr):
    """Gather disk-read row fragments from GDS bounce ``arena`` into plane buffers.

    Caller contract: ``arena``, ``descriptors``, ``weights``, and ``scales`` are
    16-byte aligned (matching ``_Pointer.data_ptr() == 16``). Fragments whose
    byte offsets and length are 16-byte aligned take the vectorized 128-bit
    ``uint32x4`` path with ``evict_first`` arena loads and write-back stores;
    arbitrary unaligned fragments fall back to byte copies.
    """
    fragment = tl.program_id(0).to(tl.int64)
    source = tl.load(descriptors + fragment * 4)
    dest = tl.load(descriptors + fragment * 4 + 1)
    length = tl.load(descriptors + fragment * 4 + 2)
    plane = tl.load(descriptors + fragment * 4 + 3)
    dst_bytes = tl.where(plane != 0, scales, weights)
    if (
        (source >= 0)
        & (dest >= 0)
        & (length > 0)
        & (((source | dest | length) & 15) == 0)
    ):
        src_u32 = arena.to(tl.pointer_type(tl.uint32)) + tl.multiple_of(source >> 2, 4)
        dst_u32 = dst_bytes.to(tl.pointer_type(tl.uint32)) + tl.multiple_of(
            dest >> 2, 4
        )
        n_vec = length >> 4
        lane = tl.arange(0, 4).to(tl.int64)
        for start in range(0, n_vec, BLOCK):
            vec = start + tl.arange(0, BLOCK).to(tl.int64)
            valid = vec[:, None] < n_vec
            off = vec[:, None] * 4 + lane[None, :]
            data = tl.load(src_u32 + off, valid, 0, eviction_policy="evict_first")
            tl.store(dst_u32 + off, data, valid)
    else:
        for start in range(0, length, BLOCK):
            col = start + tl.arange(0, BLOCK).to(tl.int64)
            valid = col < length
            data = tl.load(arena + source + col, valid, 0)
            tl.store(dst_bytes + dest + col, data, valid)


@dataclass(frozen=True)
class _Pointer:
    dtype: torch.dtype

    def data_ptr(self):
        return 16


def compile_gather(ordinal):
    with torch.cuda.device(ordinal):
        byte, descriptor = _Pointer(torch.uint8), _Pointer(torch.int64)
        return _gather.warmup(
            byte, descriptor, byte, byte, BLOCK=256, num_warps=4, grid=(1,)
        )


class GdsRows:
    def __init__(self, cache, queue_depth):
        from b12x.loader._gds_native import load
        from .disk_table import _tensor_from_pointer

        self.native = None
        self.reader = None
        self.device = cache.device
        self.closed = True
        self._teardown_complete = True
        self.used = False
        self._drain_device = False
        self.done = None
        self.arena = self.descriptors = self.weight = self.scale = self.program = None

        self.native = load()
        self.closed = False
        self._teardown_complete = False
        with torch.cuda.device(cache.device):
            try:
                self.done = torch.cuda.Event()
                self.reader = self.native.create(
                    cache.shard_rows,
                    cache.table_rows,
                    cache.shard_start,
                    cache.shard_end,
                    cache.weight_row_bytes,
                    cache.scale_row_bytes,
                    cache.max_lookups,
                    queue_depth,
                    cache.device.index,
                )
                arena, descriptors, nbytes, capacity, self.batch_count = (
                    self.native.info(self.reader)
                )
                self.arena = _tensor_from_pointer(
                    arena,
                    shape=(nbytes,),
                    dtype=torch.uint8,
                    device=cache.device,
                    nbytes=nbytes,
                )
                self.descriptors = _tensor_from_pointer(
                    descriptors,
                    shape=(capacity, 4),
                    dtype=torch.int64,
                    device=cache.device,
                    nbytes=capacity * 32,
                )
                self.weight = torch.empty(
                    (cache.max_lookups, cache.weight_row_bytes),
                    dtype=torch.uint8,
                    device=cache.device,
                )
                self.scale = (
                    torch.empty(
                        (cache.max_lookups, cache.scale_row_bytes),
                        dtype=torch.uint8,
                        device=cache.device,
                    )
                    if cache.scale_row_bytes
                    else None
                )
                self.program = compile_gather(cache.device.index)
                self.program._init_handles()
                metadata = self.program.metadata
                if (
                    metadata.global_scratch_size
                    or metadata.profile_scratch_size
                    or metadata.num_ctas != 1
                    or metadata.launch_cooperative_grid
                    or metadata.launch_pdl
                ):
                    raise RuntimeError(
                        "GDS byte gather requires a scratch-free ordinary CUDA launch"
                    )
                weight_ptr = self.weight.data_ptr()
                scale_ptr = (
                    self.scale if self.scale is not None else self.weight
                ).data_ptr()
                if (arena | descriptors | weight_ptr | scale_ptr) & 15:
                    raise ValueError(
                        "GDS gather arena, descriptors, and destination planes must be 16-byte aligned"
                    )
                self.native.configure_gather(
                    self.reader,
                    self.program.function,
                    metadata.num_warps * metadata.warp_size,
                    metadata.shared,
                    weight_ptr,
                    scale_ptr,
                )
            except BaseException as exc:
                try:
                    self.close()
                except Exception as close_exc:
                    exc.add_note(f"rollback close failed: {close_exc!r}")
                raise

    def read(self, ids_buffer, count, stream):
        if self.closed:
            raise RuntimeError("GDS row reader is closed")
        with torch.cuda.device(self.device):
            if self.used:
                self.done.synchronize()
                self.used = False
            try:
                self.native.begin(self.reader, ids_buffer, count, stream.cuda_stream)
                with torch.cuda.stream(stream):
                    self.weight[:count].zero_()
                    if self.scale is not None:
                        self.scale[:count].zero_()
                self.native.execute(self.reader, stream.cuda_stream)
                self.done.record(stream)
                self.used = True
            except BaseException as exc:
                self.closed = True
                # Fail closed until either done.record(stream) or stream.synchronize()
                # proves in-flight GPU work can be drained safely before teardown.
                self._drain_device = True
                record_failed = False
                try:
                    self.done.record(stream)
                    self.used = True
                    self._drain_device = False
                except Exception as record_exc:
                    record_failed = True
                    exc.add_note(f"failed to record drain event: {record_exc!r}")
                skip_close = False
                if record_failed:
                    try:
                        stream.synchronize()
                        self._drain_device = False
                        self.used = False
                    except Exception as sync_exc:
                        skip_close = True
                        exc.add_note(f"stream drain failed: {sync_exc!r}")
                if not skip_close:
                    try:
                        self.close()
                    except Exception as close_exc:
                        exc.add_note(f"cleanup close failed: {close_exc!r}")
                raise

    def close(self):
        if self._teardown_complete:
            return
        self.closed = True
        with torch.cuda.device(self.device):
            if self._drain_device:
                torch.cuda.synchronize(self.device)
                self._drain_device = False
                self.used = False
            elif self.used:
                self.done.synchronize()
                self.used = False
            if self.reader is not None:
                self.native.close(self.reader)
                self.reader = None
            self.arena = self.descriptors = self.weight = self.scale = None
            self.program = None
            self._teardown_complete = True

    def __del__(self):
        if (
            getattr(self, "_teardown_complete", True)
            or sys is None
            or sys.is_finalizing()
        ):
            return
        try:
            self.close()
        except Exception:
            pass
