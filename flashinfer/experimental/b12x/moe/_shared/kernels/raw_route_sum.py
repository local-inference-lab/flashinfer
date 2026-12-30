"""Fixed-order FP32 FC2 slice reduction into caller-owned BF16 routes."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.conversion import pack_f32x2_to_bf16x2
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_cs_v4_u32,
    st_global_v2_u32,
    u32_as_f32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import cuda_device_context, current_cuda_stream
from b12x._lib.utils.pointers import make_ptr


class _RawRouteSum:
    def __init__(self, hidden, slices):
        self.hidden = int(hidden)
        self.slices = int(slices)
        self.vectorized = self.hidden % 4 == 0

    @cute.jit
    def __call__(
        self,
        parts: cute.Pointer,
        ids: cute.Pointer,
        output: cute.Pointer,
        routes: Int32,
        experts: Int32,
        stream: cuda.CUstream,
    ):
        layout = cute.make_layout((Int64(1) << Int64(50),))
        parts = cute.make_tensor(parts, layout)
        ids = cute.make_tensor(ids, layout)
        output = cute.make_tensor(output, layout)
        if cutlass.const_expr(self.vectorized):
            total_items = Int64(routes) * Int64(self.hidden // 4)
        else:
            total_items = Int64(routes) * Int64(self.hidden)
        self.kernel(parts, ids, output, routes, experts).launch(
            grid=(
                (total_items + Int64(255)) // Int64(256),
                1,
                1,
            ),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        parts: cute.Tensor,
        ids: cute.Tensor,
        output: cute.Tensor,
        routes: Int32,
        experts: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.vectorized):
            vec_idx = Int64(bid) * Int64(256) + Int64(tid)
            vec_cols = Int64(self.hidden // 4)
            total_vecs = Int64(routes) * vec_cols
            if vec_idx < total_vecs:
                route = vec_idx // vec_cols
                expert = ids[route].to(Int64)
                out_addr = get_ptr_as_int64(output, vec_idx * Int64(4))
                if expert >= Int64(0) and expert < Int64(experts):
                    t0 = Float32(0.0)
                    t1 = Float32(0.0)
                    t2 = Float32(0.0)
                    t3 = Float32(0.0)
                    plane_bytes = Int64(routes) * Int64(self.hidden) * Int64(4)
                    base_addr = get_ptr_as_int64(parts, vec_idx * Int64(4))
                    for plane in cutlass.range_constexpr(self.slices):
                        u0, u1, u2, u3 = ld_global_cs_v4_u32(
                            base_addr + Int64(plane) * plane_bytes
                        )
                        t0 = t0 + u32_as_f32(u0)
                        t1 = t1 + u32_as_f32(u1)
                        t2 = t2 + u32_as_f32(u2)
                        t3 = t3 + u32_as_f32(u3)
                    p0 = pack_f32x2_to_bf16x2(t0, t1)
                    p1 = pack_f32x2_to_bf16x2(t2, t3)
                    st_global_v2_u32(out_addr, p0, p1)
                else:
                    st_global_v2_u32(out_addr, Uint32(0), Uint32(0))
        else:
            index = Int64(bid) * Int64(256) + Int64(tid)
            if index < Int64(routes) * Int64(self.hidden):
                route = index // Int64(self.hidden)
                expert = ids[route].to(Int64)
                total = Float32(0.0)
                if expert >= Int64(0) and expert < Int64(experts):
                    for plane in cutlass.range_constexpr(self.slices):
                        offset = Int64(plane) * Int64(routes) * Int64(
                            self.hidden
                        ) + Int64(index)
                        total = total + parts[offset]
                output[index] = total.to(cutlass.BFloat16)


@program_cache
def compile_raw_route_sum(ordinal, hidden, slices, ids_dtype):
    """Retain one reduction launcher for dynamic live route counts."""
    id_type = cutlass.Int32 if ids_dtype == torch.int32 else cutlass.Int64
    id_align = 4 if ids_dtype == torch.int32 else 8
    kernel = _RawRouteSum(hidden, slices)
    parts_align = 16 if kernel.vectorized else 4
    output_align = 8 if kernel.vectorized else 2
    key = int(hidden), int(slices), str(ids_dtype)
    with cuda_device_context(ordinal):

        def pointer(dtype, alignment):
            return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=alignment)

        raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
        raw = b12x_compile(
            kernel,
            pointer(Float32, parts_align),
            pointer(id_type, id_align),
            pointer(cutlass.BFloat16, output_align),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.raw_route_sum", 2, key),
        )

    def run(parts, ids, output, routes, experts):
        if kernel.vectorized and (
            parts.data_ptr() % 16 != 0 or output.data_ptr() % 8 != 0
        ):
            raise ValueError(
                "vectorized raw route sum requires 16-byte aligned parts and "
                "8-byte aligned output"
            )

        def pointer(value, dtype, alignment):
            return make_ptr(
                dtype, value.data_ptr(), cute.AddressSpace.gmem, assumed_align=alignment
            )

        with cuda_device_context(ordinal):
            run_compiled(
                raw,
                (
                    pointer(parts, Float32, parts_align),
                    pointer(ids, id_type, id_align),
                    pointer(output, cutlass.BFloat16, output_align),
                    Int32(routes),
                    Int32(experts),
                    current_cuda_stream(),
                ),
            )

    return attach_programs(run, raw)
