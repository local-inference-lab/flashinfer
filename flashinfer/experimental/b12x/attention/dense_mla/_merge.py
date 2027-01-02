"""Base-2 split reduction for standalone dense MLA.

Split partials are normalized per split and stored as BF16 (two roundings
between the FP32 accumulators and the merged BF16 output) or as FP32 (one
rounding, at the merged output).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.memory import (
    elem_offset_2d_i64,
    get_ptr_as_int64,
    ld_global_cs_v4_u32,
    ld_global_f32,
    st_global_f32,
    st_global_v2_u32,
    u32_as_f32,
)

from ._math import exp2_approx, log2_approx
from .planner import _MAX_GRID_YZ, _require_exact_bool, _require_exact_int


@dsl_user_op
def _ld_global_cs_v2_u32(
    base_ptr: Int64, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Load 64 bits (2 x uint32) from global memory with streaming (.cs / evict-first) hint."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    v0 = llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)
    v1 = llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)
    return Uint32(v0), Uint32(v1)


class DenseMlaMergeKernel:
    """Merge normalized split partials and emit natural-log LSE."""

    def __init__(
        self,
        num_splits: int,
        value_dim: int,
        *,
        partial_fp32: bool = False,
        attention_sink: bool = False,
    ):
        num_splits = _require_exact_int("num_splits", num_splits)
        value_dim = _require_exact_int("value_dim", value_dim)
        partial_fp32 = _require_exact_bool("partial_fp32", partial_fp32)
        attention_sink = _require_exact_bool("attention_sink", attention_sink)
        if not 1 <= num_splits <= _MAX_GRID_YZ:
            raise ValueError(f"num_splits must be in [1, {_MAX_GRID_YZ}]")
        if value_dim not in (512, 1024):
            raise ValueError("value_dim must be 512 or 1024")
        self.num_splits = num_splits
        self.value_dim = value_dim
        self.partial_fp32 = partial_fp32
        self.has_attn_sink = attention_sink

    def _get_shared_storage_cls(self):
        """Return the per-CTA split-weight storage.

        Dense K3 MLA has a fixed 512-wide value head.  A single four-warp CTA
        owns that whole head, so the split normalization only needs to be
        formed once and broadcast to all 128 output lanes.
        """

        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "weight": cute.struct.Align[
                cute.struct.MemRange[Float32, self.num_splits],
                16,
            ],
            "inverse": cute.struct.Align[
                cute.struct.MemRange[Float32, 1],
                16,
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        attn_sink: cute.Tensor,
        active_splits: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            partial_output,
            partial_lse,
            output,
            final_lse,
            attn_sink,
            active_splits,
        ).launch(
            grid=(output.shape[0], output.shape[1], 1),
            block=[128, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        attn_sink: cute.Tensor,
        active_splits: Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        query, head, _ = cute.arch.block_idx()
        thread = Int32(thread)
        query = Int32(query)
        head = Int32(head)
        warp = thread >> Int32(5)
        dimension = thread * Int32(4)

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = self._get_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        split_weight = storage.weight.get_tensor(
            cute.make_layout((self.num_splits,), stride=(1,))
        )
        inverse_storage = storage.inverse.get_tensor(
            cute.make_layout((1,), stride=(1,))
        )

        # Only one warp reads and normalizes the split LSEs.  The previous
        # four-CTA implementation repeated this serial fold in every output
        # lane (128 copies per head).  Here each lane of warp 0 owns a strided
        # subset, then the warp reductions form the common maximum and sum.
        if warp == Int32(0):
            plse_base = Int64(query) * Int64(partial_lse.stride[0]) + Int64(
                head
            ) * Int64(partial_lse.stride[1])
            merged_max = Float32(-Float32.inf)
            split = lane
            while split < active_splits:
                part_lse = ld_global_f32(
                    get_ptr_as_int64(
                        partial_lse,
                        plse_base + Int64(split) * Int64(partial_lse.stride[2]),
                    )
                )
                if part_lse > merged_max:
                    merged_max = part_lse
                split += Int32(32)
            if cutlass.const_expr(self.has_attn_sink):
                # The learned sink is one extra natural-log logit with a zero
                # value vector; partial LSEs are base-2.
                sink_log2 = Float32(attn_sink[head]) * Float32(1.4426950408889634)
                if sink_log2 > merged_max:
                    merged_max = sink_log2

            for offset in (16, 8, 4, 2, 1):
                other_max = cute.arch.shuffle_sync_bfly(
                    merged_max,
                    offset=offset,
                )
                if other_max > merged_max:
                    merged_max = other_max

            merged_sum = Float32(0.0)
            split = lane
            while split < active_splits:
                part_lse = ld_global_f32(
                    get_ptr_as_int64(
                        partial_lse,
                        plse_base + Int64(split) * Int64(partial_lse.stride[2]),
                    )
                )
                weight = Float32(0.0)
                if part_lse != Float32(-Float32.inf):
                    weight = exp2_approx(part_lse - merged_max)
                split_weight[split] = weight
                merged_sum += weight
                split += Int32(32)

            for offset in (16, 8, 4, 2, 1):
                merged_sum += cute.arch.shuffle_sync_bfly(
                    merged_sum,
                    offset=offset,
                )

            if cutlass.const_expr(self.has_attn_sink):
                if lane == Int32(0):
                    if merged_max != Float32(-Float32.inf):
                        merged_sum += exp2_approx(sink_log2 - merged_max)

            if lane == Int32(0):
                inverse = Float32(0.0)
                lse = Float32(-Float32.inf)
                if merged_sum != Float32(0.0):
                    inverse = Float32(1.0) / merged_sum
                    lse = (merged_max + log2_approx(merged_sum)) * Float32(
                        0.6931471805599453
                    )
                inverse_storage[0] = inverse
                flse_off = elem_offset_2d_i64(final_lse, query, head)
                st_global_f32(get_ptr_as_int64(final_lse, flse_off), lse)

        cute.arch.barrier()

        while dimension < Int32(self.value_dim):
            accumulator = cute.make_rmem_tensor(4, Float32)
            for idx in cutlass.range_constexpr(4):
                accumulator[idx] = Float32(0.0)

            split = Int32(0)
            while split < active_splits:
                weight = Float32(split_weight[split])
                # Capture-static tail splits deliberately leave their partial
                # vectors undefined and publish -inf LSE.  Do not load those
                # vectors: NaN * 0 would otherwise poison the merged output.
                if weight != Float32(0.0):
                    partial_offset = (
                        (Int64(query) * Int64(partial_output.shape[1]) + Int64(head))
                        * Int64(partial_output.shape[2])
                        + Int64(split)
                    ) * Int64(self.value_dim) + Int64(dimension)
                    if cutlass.const_expr(self.partial_fp32):
                        u0, u1, u2, u3 = ld_global_cs_v4_u32(
                            get_ptr_as_int64(partial_output, partial_offset)
                        )
                        accumulator[0] += u32_as_f32(u0) * weight
                        accumulator[1] += u32_as_f32(u1) * weight
                        accumulator[2] += u32_as_f32(u2) * weight
                        accumulator[3] += u32_as_f32(u3) * weight
                    else:
                        packed0, packed1 = _ld_global_cs_v2_u32(
                            get_ptr_as_int64(partial_output, partial_offset)
                        )
                        value0, value1 = bfloat2_to_float2_scaled(
                            packed0,
                            weight,
                        )
                        value2, value3 = bfloat2_to_float2_scaled(
                            packed1,
                            weight,
                        )
                        accumulator[0] += value0
                        accumulator[1] += value1
                        accumulator[2] += value2
                        accumulator[3] += value3
                split += Int32(1)

            inverse = Float32(inverse_storage[0])
            output_offset = (
                Int64(query) * Int64(output.stride[0])
                + Int64(head) * Int64(output.stride[1])
                + Int64(dimension)
            )
            st_global_v2_u32(
                get_ptr_as_int64(output, output_offset),
                pack_f32x2_to_bfloat2(
                    accumulator[0] * inverse,
                    accumulator[1] * inverse,
                ),
                pack_f32x2_to_bfloat2(
                    accumulator[2] * inverse,
                    accumulator[3] * inverse,
                ),
            )
            dimension += Int32(128 * 4)


__all__ = ["DenseMlaMergeKernel"]
