"""Construct exact QSA winners from a radix threshold in one CUDA block.

Indices-only selection returns the live prefix directly when it fits the budget;
its score outputs are unspecified. This mode requires unsegmented input order.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    program_keys,
    record_program,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pointers import make_ptr

_CACHE = {}
register_program_cache(_CACHE)
_TYPES = (Float32, Int32, Int32, Int32, Float32, Float32, Int32)


class StableSelectionKernel:
    def __init__(self, budget, input_order=False, indices_only=False):
        self.budget = int(budget)
        self.input_order = bool(input_order)
        self.indices_only = bool(indices_only)

    @cute.jit
    def __call__(
        self,
        pointers: tuple,
        stride: Int64,
        rows: Int32,
        group_offset: Int32,
        max_ctas: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = cutlass.min(rows, max_ctas)
        self.kernel(pointers, stride, rows, group_offset).launch(
            grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, pointers: tuple, stride: Int64, rows: Int32, group_offset: Int32):
        scores, lengths, prior_ids, eligible, top_values, values, ids = pointers
        bid, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        allocator = cutlass.utils.SmemAllocator()
        minima = allocator.allocate_tensor(
            Float32, cute.make_layout((8,)), byte_alignment=16
        )
        greater_counts = allocator.allocate_tensor(
            Int32, cute.make_layout((8,)), byte_alignment=16
        )
        tie_counts = allocator.allocate_tensor(
            Int32, cute.make_layout((8,)), byte_alignment=16
        )
        live_flags = allocator.allocate_tensor(
            Int32, cute.make_layout((8,)), byte_alignment=16
        )
        threshold = allocator.allocate_tensor(
            Float32, cute.make_layout((1,)), byte_alignment=4
        )
        # Sentinel invariant: merge_lengths[r] == -1 marks an empty group_offset > 0
        # row whose canonical carry buffers must remain untouched. Adaptive strip
        # sizing keeps 1 CTA per row for small batches (rows <= grid_x) while
        # preserving coalesced 32-row strips and cyclic balance on large prefills.
        rows_per = (rows + Int32(gdim) - Int32(1)) // Int32(gdim)
        strip_size = cutlass.min(Int32(32), rows_per)
        strip_stride = Int32(gdim) * strip_size
        strip_base = Int32(bid) * strip_size
        cur_strip = strip_base
        if rows > Int32(gdim):
            any_live = Int32(0)
            chk_strip = strip_base + warp * strip_stride
            while chk_strip < rows:
                chk_r = chk_strip + lane
                if (lane < strip_size) & (chk_r < rows):
                    if lengths[chk_r].to(Int32) >= Int32(0):
                        any_live = Int32(1)
                chk_strip = chk_strip + Int32(8) * strip_stride
            for shift in cutlass.range_constexpr(5):
                any_live = any_live | cute.arch.shuffle_sync_bfly(
                    any_live, offset=16 >> shift
                )
            if lane == Int32(0):
                live_flags[warp] = any_live
            cute.arch.sync_threads()
            cta_live = Int32(0)
            for w in cutlass.range_constexpr(8):
                cta_live = cta_live | live_flags[w]
            cute.arch.sync_threads()
            cur_strip = strip_base if cta_live != Int32(0) else rows
        sub_idx = Int32(0)
        while cur_strip < rows:
            row = cur_strip + sub_idx
            length = lengths[row].to(Int32)
            if length >= Int32(0):
                base = row.to(Int64) * Int64(self.budget)
                score_base = row.to(Int64) * stride
                selected = cutlass.min(length, Int32(self.budget))
                if length <= self.budget:
                    carry = cutlass.min(
                        cutlass.min(eligible[row].to(Int32), group_offset),
                        Int32(self.budget),
                    )
                    for part in cutlass.range_constexpr(self.budget // 256):
                        column = tid + Int32(part * 256)
                        identifier = Int32(-1)
                        value = Float32(-float("inf"))
                        if column < length:
                            identifier = group_offset + column - carry
                            if column < carry:
                                identifier = prior_ids[base + column.to(Int64)].to(
                                    Int32
                                )
                            if cutlass.const_expr(not self.indices_only):
                                value = scores[score_base + column.to(Int64)].to(
                                    Float32
                                )
                        ids[base + column.to(Int64)] = identifier
                        values[base + column.to(Int64)] = value
                else:
                    minimum = Float32(float("inf"))
                    for part in cutlass.range_constexpr(self.budget // 256):
                        column = tid + Int32(part * 256)
                        if column < selected:
                            minimum = cutlass.min(
                                minimum, Float32(top_values[base + column.to(Int64)])
                            )
                        values[base + column.to(Int64)] = Float32(-float("inf"))
                        ids[base + column.to(Int64)] = Int32(-1)
                    for shift in cutlass.range_constexpr(5):
                        minimum = cutlass.min(
                            minimum,
                            cute.arch.shuffle_sync_bfly(minimum, offset=16 >> shift),
                        )
                    if lane == Int32(0):
                        minima[warp] = minimum
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        minimum = Float32(float("inf"))
                        for w in cutlass.range_constexpr(8):
                            minimum = cutlass.min(minimum, Float32(minima[w]))
                        threshold[0] = minimum
                    cute.arch.sync_threads()
                    cutoff = Float32(threshold[0])

                    # Each warp owns a contiguous span so threshold ties retain earlier
                    # input positions while both score scans use coalesced memory loads.
                    tiles = (length + Int32(255)) // Int32(256)
                    span = tiles * Int32(32)
                    start = warp * span
                    ng, nt = Int32(0), Int32(0)
                    for tile in cutlass.range(tiles):
                        column = start + tile * Int32(32) + lane
                        if column < length:
                            value = Float32(scores[score_base + column.to(Int64)])
                            if value > cutoff:
                                ng += Int32(1)
                            if value == cutoff:
                                nt += Int32(1)
                    for shift in cutlass.range_constexpr(5):
                        ng += cute.arch.shuffle_sync_bfly(ng, offset=16 >> shift)
                        nt += cute.arch.shuffle_sync_bfly(nt, offset=16 >> shift)
                    if lane == Int32(0):
                        greater_counts[warp], tie_counts[warp] = ng, nt
                    cute.arch.sync_threads()
                    greater_before, ties_before, total_greater = (
                        Int32(0),
                        Int32(0),
                        Int32(0),
                    )
                    for w in cutlass.range_constexpr(8):
                        count = Int32(greater_counts[w])
                        total_greater += count
                        if Int32(w) < warp:
                            greater_before += count
                            ties_before += Int32(tie_counts[w])
                    need = selected - total_greater
                    carry = cutlass.min(
                        cutlass.min(eligible[row].to(Int32), group_offset),
                        Int32(self.budget),
                    )
                    for tile in cutlass.range(tiles):
                        column = start + tile * Int32(32) + lane
                        value = Float32(-float("inf"))
                        is_greater, is_tie = Int32(0), Int32(0)
                        if column < length:
                            value = Float32(scores[score_base + column.to(Int64)])
                            if value > cutoff:
                                is_greater = Int32(1)
                            if value == cutoff:
                                is_tie = Int32(1)
                        gp, tp = is_greater, is_tie
                        for shift in cutlass.range_constexpr(5):
                            distance = Int32(1 << shift)
                            source_lane = cutlass.max(lane - distance, Int32(0))
                            g = cute.arch.shuffle_sync(gp, source_lane)
                            t = cute.arch.shuffle_sync(tp, source_lane)
                            if lane >= distance:
                                gp += g
                                tp += t
                        tie_rank = ties_before + tp - Int32(1)
                        chosen = (is_greater != Int32(0)) | (
                            (is_tie != Int32(0)) & (tie_rank < need)
                        )
                        if chosen:
                            destination = greater_before + gp - Int32(1)
                            if is_tie != Int32(0):
                                destination = total_greater + tie_rank
                            if cutlass.const_expr(self.input_order):
                                destination = (
                                    greater_before
                                    + gp
                                    + cutlass.min(ties_before + tp, need)
                                    - Int32(1)
                                )
                            global_id = group_offset + column - carry
                            if column < carry:
                                global_id = prior_ids[base + column.to(Int64)].to(Int32)
                            values[base + destination.to(Int64)] = value
                            ids[base + destination.to(Int64)] = global_id
                        greater_before += cute.arch.shuffle_sync(gp, Int32(31))
                        ties_before += cute.arch.shuffle_sync(tp, Int32(31))

                    cute.arch.sync_threads()
            sub_idx = sub_idx + Int32(1)
            if (sub_idx == strip_size) | (cur_strip + sub_idx >= rows):
                sub_idx = Int32(0)
                cur_strip = cur_strip + strip_stride


def compile_stable_selection(budget, device, input_order=False, indices_only=False):
    if indices_only and not input_order:
        raise ValueError(
            "indices-only selection requires input ordering and an unsegmented score row"
        )
    compile_key = (int(budget), bool(input_order), bool(indices_only))
    key = (device, compile_key)
    raw = _CACHE.get(key)
    if raw is None:
        kernel = StableSelectionKernel(budget, input_order, indices_only)
        raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
        pointers = tuple(
            make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=t.width // 8)
            for t in _TYPES
        )
        raw = b12x_compile(
            kernel,
            pointers,
            Int64(1),
            Int32(1),
            Int32(0),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.qsa.stable_selection",
                4,
                compile_key,
            ),
        )
        _CACHE[key] = raw
    return raw


def launch_stable_selection(
    *,
    scores,
    merge_lengths,
    prior_ids,
    eligible_counts,
    topk_values,
    stable_values,
    stable_ids,
    group_offset,
    group_budget,
    prepared=None,
    input_order=False,
    indices_only=False,
    sm_count: int | None = None,
):
    if indices_only and group_offset != 0:
        raise ValueError("indices-only selection does not accept segmented scores")
    device = scores.device.index
    if device is None:
        device = torch.cuda.current_device()
    with torch.cuda.device(device):
        raw = (
            prepared
            if prepared is not None
            else compile_stable_selection(
                group_budget, device, input_order, indices_only
            )
        )
        if compile_only_launches_enabled():
            for key in program_keys(raw):
                record_program(key)
            return raw
        tensors = (
            scores,
            merge_lengths,
            prior_ids,
            eligible_counts,
            topk_values,
            stable_values,
            stable_ids,
        )
        pointers = tuple(
            make_ptr(
                t, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=t.width // 8
            )
            for t, tensor in zip(_TYPES, tensors, strict=True)
        )
        resolved_sm_count = max(
            1, int(get_active_sm_count(scores.device) if sm_count is None else sm_count)
        )
        raw(
            pointers,
            Int64(scores.stride(0)),
            Int32(scores.shape[0]),
            Int32(group_offset),
            Int32(4 * resolved_sm_count),
            current_cuda_stream(),
        )
        return raw
