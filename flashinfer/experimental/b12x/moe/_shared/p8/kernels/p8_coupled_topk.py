"""Deterministic FP32 top-k reducer plus final normalized H512 for P8.

One CTA owns a full H512 residual block, performs router-order FP32 summation
using prefetched streaming global loads (`ld.global.cs`) plus 4-byte-aligned
scalar route-weight and route-ID loads (skipping dropped out-of-range expert
IDs before loading partials), stages the inner H128 transform via conflict-free
128-bit shared stores (`st.shared.v4.f32`), computes the outer H4 butterfly
across four warps, and writes coalesced 64-bit BF16x4 vectors (`256 B` = two
full `128 B` cache lines per warp, zero RMW).

For `M64/M128` grouped prefill (`launch_fp16` / `launch_strip_fp16`), `FC2`
scatters compact pre-H128 `FP16` values (`2 B/elem`, cutting `route_output`
GDDR7 write+read traffic and scratch footprint in half). Because `H128` and the
shared diagonal `down_svh` are linear across routes, `_reduce_fp16` accumulates
raw weighted `FP16` routes in deterministic router order (`FP32`) first and
applies `H128` + `down_svh` once after the top-k loop. Outputs are deterministic
across runs and bit-identical between specialized `topk=6` and zero-padded
`topk=8` (rather than zero-ULP-identical to per-route `H128` + `down_svh`).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op

from b12x._lib.intrinsics.atomics import st_shared_v4_f32
from b12x._lib.intrinsics.memory import get_ptr_as_int64, shared_ptr_to_u32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad


@dsl_user_op
def _p8_ld_global_cs_v4_f32(ptr: Int64, *, loc=None, ip=None):
    """Streaming 128-bit FP32 global load (evict-first in L2)."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_ld_global_cs_v2_u32(ptr: Int64, *, loc=None, ip=None):
    """Streaming 64-bit (`4 x FP16`) global load (evict-first in L2)."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_ld_global_ca_v2_u32(ptr: Int64, *, loc=None, ip=None):
    """L2-cached 64-bit (`4 x FP16`) global load for L2-resident strip mode."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.ca.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_ld_global_nc_f16x4_to_f32x4(ptr: Int64, *, loc=None, ip=None):
    """Read-only cached 64-bit (`4 x FP16`) load widened to `FP32`."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 p0, p1;
            .reg .b16 h0, h1, h2, h3;
            ld.global.nc.v2.b32 {p0, p1}, [$4];
            mov.b32 {h0, h1}, p0;
            mov.b32 {h2, h3}, p1;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
            cvt.f32.f16 $2, h2;
            cvt.f32.f16 $3, h3;
        }
        """,
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_unpack_f16x4_to_f32x4(p0: Uint32, p1: Uint32, *, loc=None, ip=None):
    """Widen two packed `FP16x2` words to four `FP32` values."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(p1).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 h0, h1, h2, h3;
            mov.b32 {h0, h1}, $4;
            mov.b32 {h2, h3}, $5;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
            cvt.f32.f16 $2, h2;
            cvt.f32.f16 $3, h3;
        }
        """,
        "=f,=f,=f,=f,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_mul_rn_f32(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None):
    """Exact IEEE-754 round-to-nearest `FP32` product without FMA contraction."""

    res = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "mul.rn.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _p8_ld_shared_v4_f32(addr: Int32, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_ld_global_bf16x4_to_f32x4(ptr: Int64, *, loc=None, ip=None):
    """Coalesced 64-bit (`4 x BF16`) global load widened to `FP32`."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 p0, p1;
            .reg .b32 f0, f1, f2, f3;
            ld.global.v2.b32 {p0, p1}, [$4];
            shl.b32 f0, p0, 16;
            and.b32 f1, p0, 0xffff0000;
            shl.b32 f2, p1, 16;
            and.b32 f3, p1, 0xffff0000;
            mov.b32 $0, f0;
            mov.b32 $1, f1;
            mov.b32 $2, f2;
            mov.b32 $3, f3;
        }
        """,
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_st_global_v2_u32(ptr: Int64, u0: Uint32, u1: Uint32, *, loc=None, ip=None):
    """Coalesced 64-bit (`4 x BF16`) global store (`256 B` = 2 full cache lines per warp)."""

    llvm.inline_asm(
        None,
        [
            Int64(ptr).ir_value(loc=loc, ip=ip),
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class P8CoupledTopKSumKernel:
    threads_per_cta = 128

    def __init__(
        self,
        *,
        topk: int = 8,
        hidden: int = 4096,
        experts: int = 288,
        use_pdl: bool = True,
        accumulate_output: bool = False,
    ):
        if topk <= 0 or hidden <= 0 or hidden % 512 or experts <= 0:
            raise ValueError(
                f"P8 coupled reducer requires positive topk/experts and 512-aligned hidden; "
                f"got topk={topk}, hidden={hidden}, experts={experts}"
            )
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.experts = int(experts)
        self.use_pdl = bool(use_pdl)
        self.accumulate_output = bool(accumulate_output)

    @cute.jit
    def __call__(
        self,
        route_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        active_m: Int32,
        stream: cuda.CUstream,
    ):
        routes = cute.make_tensor(
            route_ptr,
            cute.make_layout(
                (Int64(active_m) * Int64(self.topk * self.hidden),), stride=(1,)
            ),
        )
        weights = cute.make_tensor(
            weight_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.topk),), stride=(1,)),
        )
        topk_ids = cute.make_tensor(
            topk_ids_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.topk),), stride=(1,)),
        )
        output = cute.make_tensor(
            output_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.hidden),), stride=(1,)),
        )
        self.kernel(routes, weights, topk_ids, output, active_m).launch(
            grid=(active_m * Int32(self.hidden // 512), 1, 1),
            block=(self.threads_per_cta, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def launch_strip(
        self,
        route_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        active_m: Int32,
        strip_idx: Int32,
        stream: cuda.CUstream,
    ):
        routes = cute.make_tensor(
            route_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.topk * 512),), stride=(1,)),
        )
        weights = cute.make_tensor(
            weight_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.topk),), stride=(1,)),
        )
        topk_ids = cute.make_tensor(
            topk_ids_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.topk),), stride=(1,)),
        )
        output = cute.make_tensor(
            output_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.hidden),), stride=(1,)),
        )
        self.kernel_strip(
            routes, weights, topk_ids, output, active_m, strip_idx
        ).launch(
            grid=(active_m, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def launch_fp16(
        self,
        route_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        scale_component_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        active_m: Int32,
        p8_intermediate: Int32,
        stream: cuda.CUstream,
    ):
        routes_u32 = cute.make_tensor(
            cute.recast_ptr(route_ptr, dtype=cutlass.Uint32),
            cute.make_layout(
                (Int64(active_m) * Int64(self.topk * (self.hidden // 2)),),
                stride=(1,),
            ),
        )
        weights = cute.make_tensor(
            weight_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.topk),), stride=(1,)),
        )
        topk_ids = cute.make_tensor(
            topk_ids_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.topk),), stride=(1,)),
        )
        scale_component = cute.make_tensor(
            scale_component_ptr,
            cute.make_layout(
                (
                    Int64(self.hidden)
                    + Int64(self.experts * 3) * Int64(p8_intermediate)
                    + Int64(self.hidden),
                ),
                stride=(1,),
            ),
        )
        output = cute.make_tensor(
            output_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.hidden),), stride=(1,)),
        )
        self.kernel_fp16(
            routes_u32,
            weights,
            topk_ids,
            scale_component,
            output,
            active_m,
            p8_intermediate,
        ).launch(
            grid=(active_m * Int32(self.hidden // 512), 1, 1),
            block=(self.threads_per_cta, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def launch_strip_fp16(
        self,
        route_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        scale_component_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        active_m: Int32,
        strip_idx: Int32,
        p8_intermediate: Int32,
        stream: cuda.CUstream,
    ):
        routes_u32 = cute.make_tensor(
            cute.recast_ptr(route_ptr, dtype=cutlass.Uint32),
            cute.make_layout(
                (Int64(active_m) * Int64(self.topk * 256),),
                stride=(1,),
            ),
        )
        weights = cute.make_tensor(
            weight_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.topk),), stride=(1,)),
        )
        topk_ids = cute.make_tensor(
            topk_ids_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.topk),), stride=(1,)),
        )
        scale_component = cute.make_tensor(
            scale_component_ptr,
            cute.make_layout(
                (
                    Int64(self.hidden)
                    + Int64(self.experts * 3) * Int64(p8_intermediate)
                    + Int64(self.hidden),
                ),
                stride=(1,),
            ),
        )
        output = cute.make_tensor(
            output_ptr,
            cute.make_layout((Int64(active_m) * Int64(self.hidden),), stride=(1,)),
        )
        self.kernel_strip_fp16(
            routes_u32,
            weights,
            topk_ids,
            scale_component,
            output,
            active_m,
            strip_idx,
            p8_intermediate,
        ).launch(
            grid=(active_m, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _finish_h512_and_store(
        self,
        output: cute.Tensor,
        smem_base: Int32,
        token: Int32,
        warp: Int32,
        lane: Int32,
        out_block_col: Int32,
        a0: cutlass.Float32,
        a1: cutlass.Float32,
        a2: cutlass.Float32,
        a3: cutlass.Float32,
    ):
        h0, h1, h2, h3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)
        local = warp * Int32(128) + (lane << Int32(2))
        st_shared_v4_f32(smem_base + (local << Int32(2)), h0, h1, h2, h3)
        cute.arch.sync_threads()

        c4_bytes = lane << Int32(4)
        x0_0, x0_1, x0_2, x0_3 = _p8_ld_shared_v4_f32(smem_base + c4_bytes)
        x1_0, x1_1, x1_2, x1_3 = _p8_ld_shared_v4_f32(smem_base + Int32(512) + c4_bytes)
        x2_0, x2_1, x2_2, x2_3 = _p8_ld_shared_v4_f32(
            smem_base + Int32(1024) + c4_bytes
        )
        x3_0, x3_1, x3_2, x3_3 = _p8_ld_shared_v4_f32(
            smem_base + Int32(1536) + c4_bytes
        )

        half = cutlass.Float32(0.5)
        y0 = half * (x0_0 + x1_0 + x2_0 + x3_0)
        y1 = half * (x0_1 + x1_1 + x2_1 + x3_1)
        y2 = half * (x0_2 + x1_2 + x2_2 + x3_2)
        y3 = half * (x0_3 + x1_3 + x2_3 + x3_3)
        if warp == Int32(1):
            y0 = half * (x0_0 - x1_0 + x2_0 - x3_0)
            y1 = half * (x0_1 - x1_1 + x2_1 - x3_1)
            y2 = half * (x0_2 - x1_2 + x2_2 - x3_2)
            y3 = half * (x0_3 - x1_3 + x2_3 - x3_3)
        elif warp == Int32(2):
            y0 = half * (x0_0 + x1_0 - x2_0 - x3_0)
            y1 = half * (x0_1 + x1_1 - x2_1 - x3_1)
            y2 = half * (x0_2 + x1_2 - x2_2 - x3_2)
            y3 = half * (x0_3 + x1_3 - x2_3 - x3_3)
        elif warp == Int32(3):
            y0 = half * (x0_0 - x1_0 - x2_0 + x3_0)
            y1 = half * (x0_1 - x1_1 - x2_1 + x3_1)
            y2 = half * (x0_2 - x1_2 - x2_2 + x3_2)
            y3 = half * (x0_3 - x1_3 - x2_3 + x3_3)

        out_elem = Int64(token) * Int64(self.hidden) + Int64(
            out_block_col + warp * Int32(128) + (lane << Int32(2))
        )
        out_ptr = get_ptr_as_int64(output, out_elem)
        if cutlass.const_expr(self.accumulate_output):
            e0, e1, e2, e3 = _p8_ld_global_bf16x4_to_f32x4(out_ptr)
            y0 = y0 + e0
            y1 = y1 + e1
            y2 = y2 + e2
            y3 = y3 + e3
        u01 = pack_f32x2_to_bfloat2(y0, y1)
        u23 = pack_f32x2_to_bfloat2(y2, y3)
        _p8_st_global_v2_u32(out_ptr, u01, u23)

    @cute.jit
    def _effective_route_weight(
        self,
        weights: cute.Tensor,
        topk_ids: cute.Tensor,
        idx: Int64,
    ) -> cutlass.Float32:
        """Return route weight for valid expert IDs, or 0.0 for dropped out-of-range IDs."""

        eid = topk_ids[idx].to(Int32)
        wk = cutlass.Float32(weights[idx])
        if eid < Int32(0) or eid >= Int32(self.experts):
            wk = cutlass.Float32(0.0)
        return wk

    @cute.jit
    def _reduce_and_store_h512(
        self,
        routes: cute.Tensor,
        weights: cute.Tensor,
        topk_ids: cute.Tensor,
        output: cute.Tensor,
        smem_base: Int32,
        token: Int32,
        warp: Int32,
        lane: Int32,
        route_col: Int32,
        route_row_stride_const: cutlass.Constexpr[int],
        out_block_col: Int32,
    ):
        row0 = Int64(token) * Int64(self.topk)
        r_stride_bytes = Int64(int(route_row_stride_const) * 4)
        r_ptr0 = get_ptr_as_int64(
            routes, row0 * Int64(int(route_row_stride_const)) + Int64(route_col)
        )
        a0 = cutlass.Float32(0.0)
        a1 = cutlass.Float32(0.0)
        a2 = cutlass.Float32(0.0)
        a3 = cutlass.Float32(0.0)
        zero = cutlass.Float32(0.0)
        if cutlass.const_expr(self.topk == 8):
            w0 = self._effective_route_weight(weights, topk_ids, row0)
            w1 = self._effective_route_weight(weights, topk_ids, row0 + Int64(1))
            w2 = self._effective_route_weight(weights, topk_ids, row0 + Int64(2))
            w3 = self._effective_route_weight(weights, topk_ids, row0 + Int64(3))
            w4 = self._effective_route_weight(weights, topk_ids, row0 + Int64(4))
            w5 = self._effective_route_weight(weights, topk_ids, row0 + Int64(5))
            w6 = self._effective_route_weight(weights, topk_ids, row0 + Int64(6))
            w7 = self._effective_route_weight(weights, topk_ids, row0 + Int64(7))
            r0_0, r0_1, r0_2, r0_3 = zero, zero, zero, zero
            if w0 != zero:
                r0_0, r0_1, r0_2, r0_3 = _p8_ld_global_cs_v4_f32(r_ptr0)
            r1_0, r1_1, r1_2, r1_3 = zero, zero, zero, zero
            if w1 != zero:
                r1_0, r1_1, r1_2, r1_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + r_stride_bytes
                )
            r2_0, r2_1, r2_2, r2_3 = zero, zero, zero, zero
            if w2 != zero:
                r2_0, r2_1, r2_2, r2_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + Int64(2) * r_stride_bytes
                )
            r3_0, r3_1, r3_2, r3_3 = zero, zero, zero, zero
            if w3 != zero:
                r3_0, r3_1, r3_2, r3_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + Int64(3) * r_stride_bytes
                )
            r4_0, r4_1, r4_2, r4_3 = zero, zero, zero, zero
            if w4 != zero:
                r4_0, r4_1, r4_2, r4_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + Int64(4) * r_stride_bytes
                )
            r5_0, r5_1, r5_2, r5_3 = zero, zero, zero, zero
            if w5 != zero:
                r5_0, r5_1, r5_2, r5_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + Int64(5) * r_stride_bytes
                )
            r6_0, r6_1, r6_2, r6_3 = zero, zero, zero, zero
            if w6 != zero:
                r6_0, r6_1, r6_2, r6_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + Int64(6) * r_stride_bytes
                )
            r7_0, r7_1, r7_2, r7_3 = zero, zero, zero, zero
            if w7 != zero:
                r7_0, r7_1, r7_2, r7_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + Int64(7) * r_stride_bytes
                )
            for wk, r0, r1, r2, r3 in (
                (w0, r0_0, r0_1, r0_2, r0_3),
                (w1, r1_0, r1_1, r1_2, r1_3),
                (w2, r2_0, r2_1, r2_2, r2_3),
                (w3, r3_0, r3_1, r3_2, r3_3),
                (w4, r4_0, r4_1, r4_2, r4_3),
                (w5, r5_0, r5_1, r5_2, r5_3),
                (w6, r6_0, r6_1, r6_2, r6_3),
                (w7, r7_0, r7_1, r7_2, r7_3),
            ):
                if wk != zero:
                    a0 += wk * r0
                    a1 += wk * r1
                    a2 += wk * r2
                    a3 += wk * r3
        elif cutlass.const_expr(self.topk == 6):
            w0 = self._effective_route_weight(weights, topk_ids, row0)
            w1 = self._effective_route_weight(weights, topk_ids, row0 + Int64(1))
            w2 = self._effective_route_weight(weights, topk_ids, row0 + Int64(2))
            w3 = self._effective_route_weight(weights, topk_ids, row0 + Int64(3))
            w4 = self._effective_route_weight(weights, topk_ids, row0 + Int64(4))
            w5 = self._effective_route_weight(weights, topk_ids, row0 + Int64(5))
            r0_0, r0_1, r0_2, r0_3 = zero, zero, zero, zero
            if w0 != zero:
                r0_0, r0_1, r0_2, r0_3 = _p8_ld_global_cs_v4_f32(r_ptr0)
            r1_0, r1_1, r1_2, r1_3 = zero, zero, zero, zero
            if w1 != zero:
                r1_0, r1_1, r1_2, r1_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + r_stride_bytes
                )
            r2_0, r2_1, r2_2, r2_3 = zero, zero, zero, zero
            if w2 != zero:
                r2_0, r2_1, r2_2, r2_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + Int64(2) * r_stride_bytes
                )
            r3_0, r3_1, r3_2, r3_3 = zero, zero, zero, zero
            if w3 != zero:
                r3_0, r3_1, r3_2, r3_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + Int64(3) * r_stride_bytes
                )
            r4_0, r4_1, r4_2, r4_3 = zero, zero, zero, zero
            if w4 != zero:
                r4_0, r4_1, r4_2, r4_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + Int64(4) * r_stride_bytes
                )
            r5_0, r5_1, r5_2, r5_3 = zero, zero, zero, zero
            if w5 != zero:
                r5_0, r5_1, r5_2, r5_3 = _p8_ld_global_cs_v4_f32(
                    r_ptr0 + Int64(5) * r_stride_bytes
                )
            for wk, r0, r1, r2, r3 in (
                (w0, r0_0, r0_1, r0_2, r0_3),
                (w1, r1_0, r1_1, r1_2, r1_3),
                (w2, r2_0, r2_1, r2_2, r2_3),
                (w3, r3_0, r3_1, r3_2, r3_3),
                (w4, r4_0, r4_1, r4_2, r4_3),
                (w5, r5_0, r5_1, r5_2, r5_3),
            ):
                if wk != zero:
                    a0 += wk * r0
                    a1 += wk * r1
                    a2 += wk * r2
                    a3 += wk * r3
        else:
            for k in cutlass.range_constexpr(self.topk):
                wk = self._effective_route_weight(weights, topk_ids, row0 + Int64(k))
                if wk != zero:
                    r0, r1, r2, r3 = _p8_ld_global_cs_v4_f32(
                        r_ptr0 + Int64(k) * r_stride_bytes
                    )
                    a0 += wk * r0
                    a1 += wk * r1
                    a2 += wk * r2
                    a3 += wk * r3

        self._finish_h512_and_store(
            output, smem_base, token, warp, lane, out_block_col, a0, a1, a2, a3
        )

    @cute.jit
    def _accum_fp16_route_raw(
        self,
        a0: cutlass.Float32,
        a1: cutlass.Float32,
        a2: cutlass.Float32,
        a3: cutlass.Float32,
        wk: cutlass.Float32,
        p0: Uint32,
        p1: Uint32,
    ):
        if wk != cutlass.Float32(0.0):
            x0, x1, x2, x3 = _p8_unpack_f16x4_to_f32x4(p0, p1)
            a0 += wk * x0
            a1 += wk * x1
            a2 += wk * x2
            a3 += wk * x3
        return a0, a1, a2, a3

    @cute.jit
    def _reduce_and_store_h512_fp16(
        self,
        routes_u32: cute.Tensor,
        weights: cute.Tensor,
        topk_ids: cute.Tensor,
        scale_component: cute.Tensor,
        output: cute.Tensor,
        smem_base: Int32,
        token: Int32,
        warp: Int32,
        lane: Int32,
        route_u32_col: Int32,
        route_u32_stride_const: cutlass.Constexpr[int],
        out_block_col: Int32,
        p8_intermediate: Int32,
        l2_resident_const: cutlass.Constexpr[bool],
    ):
        row0 = Int64(token) * Int64(self.topk)
        svh_elem = (
            Int64(self.hidden)
            + Int64(self.experts * 3) * Int64(p8_intermediate)
            + Int64(out_block_col + warp * Int32(128) + (lane << Int32(2)))
        )
        svh0, svh1, svh2, svh3 = _p8_ld_global_nc_f16x4_to_f32x4(
            get_ptr_as_int64(scale_component, svh_elem)
        )

        r_stride_bytes = Int64(int(route_u32_stride_const) * 4)
        r_ptr0 = get_ptr_as_int64(
            routes_u32,
            row0 * Int64(int(route_u32_stride_const)) + Int64(route_u32_col),
        )
        a0 = cutlass.Float32(0.0)
        a1 = cutlass.Float32(0.0)
        a2 = cutlass.Float32(0.0)
        a3 = cutlass.Float32(0.0)
        zero = cutlass.Float32(0.0)
        z_u32 = Uint32(0)
        if cutlass.const_expr(self.topk == 8):
            w0 = self._effective_route_weight(weights, topk_ids, row0)
            w1 = self._effective_route_weight(weights, topk_ids, row0 + Int64(1))
            w2 = self._effective_route_weight(weights, topk_ids, row0 + Int64(2))
            w3 = self._effective_route_weight(weights, topk_ids, row0 + Int64(3))
            w4 = self._effective_route_weight(weights, topk_ids, row0 + Int64(4))
            w5 = self._effective_route_weight(weights, topk_ids, row0 + Int64(5))
            w6 = self._effective_route_weight(weights, topk_ids, row0 + Int64(6))
            w7 = self._effective_route_weight(weights, topk_ids, row0 + Int64(7))
            p0_0, p0_1 = z_u32, z_u32
            p1_0, p1_1 = z_u32, z_u32
            p2_0, p2_1 = z_u32, z_u32
            p3_0, p3_1 = z_u32, z_u32
            p4_0, p4_1 = z_u32, z_u32
            p5_0, p5_1 = z_u32, z_u32
            p6_0, p6_1 = z_u32, z_u32
            p7_0, p7_1 = z_u32, z_u32
            if cutlass.const_expr(l2_resident_const):
                if w0 != zero:
                    p0_0, p0_1 = _p8_ld_global_ca_v2_u32(r_ptr0)
                if w1 != zero:
                    p1_0, p1_1 = _p8_ld_global_ca_v2_u32(r_ptr0 + r_stride_bytes)
                if w2 != zero:
                    p2_0, p2_1 = _p8_ld_global_ca_v2_u32(
                        r_ptr0 + Int64(2) * r_stride_bytes
                    )
                if w3 != zero:
                    p3_0, p3_1 = _p8_ld_global_ca_v2_u32(
                        r_ptr0 + Int64(3) * r_stride_bytes
                    )
                if w4 != zero:
                    p4_0, p4_1 = _p8_ld_global_ca_v2_u32(
                        r_ptr0 + Int64(4) * r_stride_bytes
                    )
                if w5 != zero:
                    p5_0, p5_1 = _p8_ld_global_ca_v2_u32(
                        r_ptr0 + Int64(5) * r_stride_bytes
                    )
                if w6 != zero:
                    p6_0, p6_1 = _p8_ld_global_ca_v2_u32(
                        r_ptr0 + Int64(6) * r_stride_bytes
                    )
                if w7 != zero:
                    p7_0, p7_1 = _p8_ld_global_ca_v2_u32(
                        r_ptr0 + Int64(7) * r_stride_bytes
                    )
            else:
                if w0 != zero:
                    p0_0, p0_1 = _p8_ld_global_cs_v2_u32(r_ptr0)
                if w1 != zero:
                    p1_0, p1_1 = _p8_ld_global_cs_v2_u32(r_ptr0 + r_stride_bytes)
                if w2 != zero:
                    p2_0, p2_1 = _p8_ld_global_cs_v2_u32(
                        r_ptr0 + Int64(2) * r_stride_bytes
                    )
                if w3 != zero:
                    p3_0, p3_1 = _p8_ld_global_cs_v2_u32(
                        r_ptr0 + Int64(3) * r_stride_bytes
                    )
                if w4 != zero:
                    p4_0, p4_1 = _p8_ld_global_cs_v2_u32(
                        r_ptr0 + Int64(4) * r_stride_bytes
                    )
                if w5 != zero:
                    p5_0, p5_1 = _p8_ld_global_cs_v2_u32(
                        r_ptr0 + Int64(5) * r_stride_bytes
                    )
                if w6 != zero:
                    p6_0, p6_1 = _p8_ld_global_cs_v2_u32(
                        r_ptr0 + Int64(6) * r_stride_bytes
                    )
                if w7 != zero:
                    p7_0, p7_1 = _p8_ld_global_cs_v2_u32(
                        r_ptr0 + Int64(7) * r_stride_bytes
                    )
            for wk, p0, p1 in (
                (w0, p0_0, p0_1),
                (w1, p1_0, p1_1),
                (w2, p2_0, p2_1),
                (w3, p3_0, p3_1),
                (w4, p4_0, p4_1),
                (w5, p5_0, p5_1),
                (w6, p6_0, p6_1),
                (w7, p7_0, p7_1),
            ):
                a0, a1, a2, a3 = self._accum_fp16_route_raw(a0, a1, a2, a3, wk, p0, p1)
        elif cutlass.const_expr(self.topk == 6):
            w0 = self._effective_route_weight(weights, topk_ids, row0)
            w1 = self._effective_route_weight(weights, topk_ids, row0 + Int64(1))
            w2 = self._effective_route_weight(weights, topk_ids, row0 + Int64(2))
            w3 = self._effective_route_weight(weights, topk_ids, row0 + Int64(3))
            w4 = self._effective_route_weight(weights, topk_ids, row0 + Int64(4))
            w5 = self._effective_route_weight(weights, topk_ids, row0 + Int64(5))
            p0_0, p0_1 = z_u32, z_u32
            p1_0, p1_1 = z_u32, z_u32
            p2_0, p2_1 = z_u32, z_u32
            p3_0, p3_1 = z_u32, z_u32
            p4_0, p4_1 = z_u32, z_u32
            p5_0, p5_1 = z_u32, z_u32
            if cutlass.const_expr(l2_resident_const):
                if w0 != zero:
                    p0_0, p0_1 = _p8_ld_global_ca_v2_u32(r_ptr0)
                if w1 != zero:
                    p1_0, p1_1 = _p8_ld_global_ca_v2_u32(r_ptr0 + r_stride_bytes)
                if w2 != zero:
                    p2_0, p2_1 = _p8_ld_global_ca_v2_u32(
                        r_ptr0 + Int64(2) * r_stride_bytes
                    )
                if w3 != zero:
                    p3_0, p3_1 = _p8_ld_global_ca_v2_u32(
                        r_ptr0 + Int64(3) * r_stride_bytes
                    )
                if w4 != zero:
                    p4_0, p4_1 = _p8_ld_global_ca_v2_u32(
                        r_ptr0 + Int64(4) * r_stride_bytes
                    )
                if w5 != zero:
                    p5_0, p5_1 = _p8_ld_global_ca_v2_u32(
                        r_ptr0 + Int64(5) * r_stride_bytes
                    )
            else:
                if w0 != zero:
                    p0_0, p0_1 = _p8_ld_global_cs_v2_u32(r_ptr0)
                if w1 != zero:
                    p1_0, p1_1 = _p8_ld_global_cs_v2_u32(r_ptr0 + r_stride_bytes)
                if w2 != zero:
                    p2_0, p2_1 = _p8_ld_global_cs_v2_u32(
                        r_ptr0 + Int64(2) * r_stride_bytes
                    )
                if w3 != zero:
                    p3_0, p3_1 = _p8_ld_global_cs_v2_u32(
                        r_ptr0 + Int64(3) * r_stride_bytes
                    )
                if w4 != zero:
                    p4_0, p4_1 = _p8_ld_global_cs_v2_u32(
                        r_ptr0 + Int64(4) * r_stride_bytes
                    )
                if w5 != zero:
                    p5_0, p5_1 = _p8_ld_global_cs_v2_u32(
                        r_ptr0 + Int64(5) * r_stride_bytes
                    )
            for wk, p0, p1 in (
                (w0, p0_0, p0_1),
                (w1, p1_0, p1_1),
                (w2, p2_0, p2_1),
                (w3, p3_0, p3_1),
                (w4, p4_0, p4_1),
                (w5, p5_0, p5_1),
            ):
                a0, a1, a2, a3 = self._accum_fp16_route_raw(a0, a1, a2, a3, wk, p0, p1)
        else:
            for k in cutlass.range_constexpr(self.topk):
                wk = self._effective_route_weight(weights, topk_ids, row0 + Int64(k))
                if wk != zero:
                    if cutlass.const_expr(l2_resident_const):
                        p0, p1 = _p8_ld_global_ca_v2_u32(
                            r_ptr0 + Int64(k) * r_stride_bytes
                        )
                    else:
                        p0, p1 = _p8_ld_global_cs_v2_u32(
                            r_ptr0 + Int64(k) * r_stride_bytes
                        )
                    a0, a1, a2, a3 = self._accum_fp16_route_raw(
                        a0, a1, a2, a3, wk, p0, p1
                    )

        # Factor H128 and shared diagonal svh out of the topk loop by linearity:
        # sum_k wk * (svh * H128(x_k)) == svh * H128(sum_k wk * x_k).
        a0, a1, a2, a3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)
        a0 = _p8_mul_rn_f32(a0, svh0)
        a1 = _p8_mul_rn_f32(a1, svh1)
        a2 = _p8_mul_rn_f32(a2, svh2)
        a3 = _p8_mul_rn_f32(a3, svh3)
        self._finish_h512_and_store(
            output, smem_base, token, warp, lane, out_block_col, a0, a1, a2, a3
        )

    @cute.kernel
    def kernel(
        self,
        routes: cute.Tensor,
        weights: cute.Tensor,
        topk_ids: cute.Tensor,
        output: cute.Tensor,
        active_m: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        unit = Int32(bidx)
        blocks_per_token = Int32(self.hidden // 512)
        token = unit // blocks_per_token
        block = unit - token * blocks_per_token

        reduced_ptr = cute.arch.alloc_smem(cutlass.Float32, 512, alignment=16)
        smem_base = shared_ptr_to_u32(reduced_ptr)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if token < active_m:
            out_block_col = block * Int32(512)
            col = out_block_col + warp * Int32(128) + (lane << Int32(2))
            self._reduce_and_store_h512(
                routes,
                weights,
                topk_ids,
                output,
                smem_base,
                token,
                warp,
                lane,
                col,
                self.hidden,
                out_block_col,
            )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def kernel_strip(
        self,
        routes: cute.Tensor,
        weights: cute.Tensor,
        topk_ids: cute.Tensor,
        output: cute.Tensor,
        active_m: Int32,
        strip_idx: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        token = Int32(bidx)

        reduced_ptr = cute.arch.alloc_smem(cutlass.Float32, 512, alignment=16)
        smem_base = shared_ptr_to_u32(reduced_ptr)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if token < active_m:
            local = warp * Int32(128) + (lane << Int32(2))
            out_block_col = strip_idx * Int32(512)
            self._reduce_and_store_h512(
                routes,
                weights,
                topk_ids,
                output,
                smem_base,
                token,
                warp,
                lane,
                local,
                512,
                out_block_col,
            )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def kernel_fp16(
        self,
        routes_u32: cute.Tensor,
        weights: cute.Tensor,
        topk_ids: cute.Tensor,
        scale_component: cute.Tensor,
        output: cute.Tensor,
        active_m: Int32,
        p8_intermediate: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        unit = Int32(bidx)
        blocks_per_token = Int32(self.hidden // 512)
        token = unit // blocks_per_token
        block = unit - token * blocks_per_token

        reduced_ptr = cute.arch.alloc_smem(cutlass.Float32, 512, alignment=16)
        smem_base = shared_ptr_to_u32(reduced_ptr)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if token < active_m:
            out_block_col = block * Int32(512)
            u32_col = (
                (out_block_col >> Int32(1)) + warp * Int32(64) + (lane << Int32(1))
            )
            self._reduce_and_store_h512_fp16(
                routes_u32,
                weights,
                topk_ids,
                scale_component,
                output,
                smem_base,
                token,
                warp,
                lane,
                u32_col,
                self.hidden // 2,
                out_block_col,
                p8_intermediate,
                False,
            )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def kernel_strip_fp16(
        self,
        routes_u32: cute.Tensor,
        weights: cute.Tensor,
        topk_ids: cute.Tensor,
        scale_component: cute.Tensor,
        output: cute.Tensor,
        active_m: Int32,
        strip_idx: Int32,
        p8_intermediate: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        token = Int32(bidx)

        reduced_ptr = cute.arch.alloc_smem(cutlass.Float32, 512, alignment=16)
        smem_base = shared_ptr_to_u32(reduced_ptr)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if token < active_m:
            u32_col = warp * Int32(64) + (lane << Int32(1))
            out_block_col = strip_idx * Int32(512)
            self._reduce_and_store_h512_fp16(
                routes_u32,
                weights,
                topk_ids,
                scale_component,
                output,
                smem_base,
                token,
                warp,
                lane,
                u32_col,
                256,
                out_block_col,
                p8_intermediate,
                True,
            )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


__all__ = ["P8CoupledTopKSumKernel"]
