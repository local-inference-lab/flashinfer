"""Split-K tensor-core BF16 router GEMV kernel for small-batch MoE routing."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.compiler import run_compiled
from b12x._lib.intrinsics.memory import get_ptr_as_int64, ld_global_nc_v4_u32_pure
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


class SplitKRouterGemvKernel:
    """Split-K ``m16n8k16`` GEMV writing FP32 ``[splits, rows, N]`` partials."""

    MAX_ROWS = 8

    def __init__(self, n: int, k: int, splits: int):
        self.n, self.k, self.splits = int(n), int(k), int(splits)
        if self.n <= 0 or self.n % 16 != 0:
            raise ValueError(f"n must be a positive multiple of 16, got {self.n}")
        if self.k <= 0 or self.k % 64 != 0:
            raise ValueError(f"k must be a positive multiple of 64, got {self.k}")
        if self.splits <= 0 or (self.k // 64) % self.splits != 0:
            raise ValueError(
                f"splits must be a positive divisor of k // 64 ({self.k // 64}), got {self.splits}"
            )
        self.chunks = (self.k // 64) // self.splits

    @classmethod
    def validate_rows(cls, rows: int) -> None:
        rows_i = int(rows)
        if not 1 <= rows_i <= cls.MAX_ROWS:
            raise ValueError(
                f"SplitKRouterGemvKernel requires 1 <= rows <= {cls.MAX_ROWS}, got {rows_i}"
            )

    @classmethod
    def launch(cls, compiled, x, w, partials, *, stream=None) -> None:
        rows = int(x.shape[0])
        cls.validate_rows(rows)
        cu_stream = current_cuda_stream() if stream is None else stream
        run_compiled(
            compiled,
            (
                make_ptr(BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(BFloat16, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(Float32, partials.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                Int32(rows),
                Int64(x.stride(0)),
                Int64(w.stride(0)),
                cu_stream,
            ),
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w: cute.Pointer,
        partials: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        w_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(_flat(x), _flat(w), _flat(partials), rows, x_stride, w_stride).launch(
            grid=(self.n // 16, self.splits, 1), block=(32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        partials: cute.Tensor,
        rows: Int32,
        x_stride: Int64,
        w_stride: Int64,
    ):
        if rows >= Int32(1) and rows <= Int32(self.MAX_ROWS):
            lane, _, _ = cute.arch.thread_idx()
            bn, split, _ = cute.arch.block_idx()
            lane = Int32(lane)
            group = lane // Int32(4)
            quad = lane % Int32(4)
            first = Int32(bn) * Int32(16)
            row_a = first + group
            row_b = first + group + Int32(8)
            token = cutlass.min(group, rows - Int32(1))
            w_base = get_ptr_as_int64(w, Int64(0))
            x_base = get_ptr_as_int64(x, Int64(0))
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)
            for step in cutlass.range_constexpr(self.chunks):
                chunk = Int32(split) * Int32(self.chunks) + Int32(step)
                offset = Int64(chunk * Int32(128) + quad * Int32(32))
                pa = w_base + Int64(row_a) * w_stride * Int64(2) + offset
                pb = w_base + Int64(row_b) * w_stride * Int64(2) + offset
                px = x_base + Int64(token) * x_stride * Int64(2) + offset
                wa0, wa1, wa2, wa3 = ld_global_nc_v4_u32_pure(pa)
                wa4, wa5, wa6, wa7 = ld_global_nc_v4_u32_pure(pa + Int64(16))
                wb0, wb1, wb2, wb3 = ld_global_nc_v4_u32_pure(pb)
                wb4, wb5, wb6, wb7 = ld_global_nc_v4_u32_pure(pb + Int64(16))
                x0, x1, x2, x3 = ld_global_nc_v4_u32_pure(px)
                x4, x5, x6, x7 = ld_global_nc_v4_u32_pure(px + Int64(16))
                wa = (wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7)
                wb = (wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7)
                xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                for s in cutlass.range_constexpr(4):
                    acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                        acc0,
                        acc1,
                        acc2,
                        acc3,
                        wa[2 * s],
                        wb[2 * s],
                        wa[2 * s + 1],
                        wb[2 * s + 1],
                        xs[2 * s],
                        xs[2 * s + 1],
                    )
            accs = (acc0, acc1, acc2, acc3)
            for e in cutlass.range_constexpr(4):
                feature = first + group + (Int32(8) if e >= 2 else Int32(0))
                row = quad * Int32(2) + Int32(e % 2)
                if row < rows:
                    partials[(Int64(split) * Int64(rows) + Int64(row)) * Int64(self.n) + Int64(feature)] = accs[e]
