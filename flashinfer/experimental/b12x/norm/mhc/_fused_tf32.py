"""Row-tile mHC projection with full-range BF16 operands.

The row-tile, split-K scheduling follows DeepSeek TileKernels' mHC projection;
SM120 uses compensated mma.sync TF32 with the lagged four-stream contract.
"""

from functools import cache
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.compile_plan import compile_only_launches_enabled
from b12x._lib.compiler import DimKey, KernelCompileSpec, run_compiled, tensor_key
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async_u32_shared_global,
    get_ptr_as_int64,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import tf32_mma_m16n8k8_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits, f32_to_tf32_bits
from b12x._lib.utils.device import current_cuda_stream
from ._kernels import (
    _MHC_PDL,
    _compile_mhc_entry,
    _contract_four,
    _load_mhc_pack as _ld_global_v4_u32_safe,
    _store_mhc_pack as _st_global_v4_u32_safe,
    _tf32_residual_bits,
    _warp_allreduce_sum,
    _warp_quad_allreduce_max,
    _warp_quad_allreduce_sum,
    _warp_column4_allreduce_sum,
)


_FUSED_PDL = os.getenv("B12X_MHC_FUSED_PDL", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


@dsl_user_op
def _ld_global_cs_v4_u32(addr: Int64, *, loc=None, ip=None):
    """Streaming (.cs / evict-first) 128-bit global load with 4B/2B fallbacks."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .pred p16, p4;
            .reg .u64 rem;
            .reg .u32 h0, h1;
            and.b64 rem, $4, 15;
            setp.eq.u64 p16, rem, 0;
            @p16 ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];
            @p16 bra ld_done;
            and.b64 rem, $4, 3;
            setp.eq.u64 p4, rem, 0;
            @!p4 bra ld_b16;
            ld.global.cs.u32 $0, [$4];
            ld.global.cs.u32 $1, [$4+4];
            ld.global.cs.u32 $2, [$4+8];
            ld.global.cs.u32 $3, [$4+12];
            bra ld_done;
        ld_b16:
            ld.global.cs.u16 h0, [$4];
            ld.global.cs.u16 h1, [$4+2];
            bfi.b32 $0, h1, h0, 16, 16;
            ld.global.cs.u16 h0, [$4+4];
            ld.global.cs.u16 h1, [$4+6];
            bfi.b32 $1, h1, h0, 16, 16;
            ld.global.cs.u16 h0, [$4+8];
            ld.global.cs.u16 h1, [$4+10];
            bfi.b32 $2, h1, h0, 16, 16;
            ld.global.cs.u16 h0, [$4+12];
            ld.global.cs.u16 h1, [$4+14];
            bfi.b32 $3, h1, h0, 16, 16;
        ld_done:
        }
        """,
        "=&r,=&r,=&r,=&r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_wb_v4_u32(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Write-back (.wb) 128-bit global store with 4B/2B fallbacks."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p16, p4;
            .reg .u64 rem;
            .reg .u32 hi;
            and.b64 rem, $0, 15;
            setp.eq.u64 p16, rem, 0;
            @p16 st.global.wb.v4.u32 [$0], {$1, $2, $3, $4};
            @p16 bra st_done;
            and.b64 rem, $0, 3;
            setp.eq.u64 p4, rem, 0;
            @!p4 bra st_b16;
            st.global.wb.u32 [$0], $1;
            st.global.wb.u32 [$0+4], $2;
            st.global.wb.u32 [$0+8], $3;
            st.global.wb.u32 [$0+12], $4;
            bra st_done;
        st_b16:
            st.global.wb.u16 [$0], $1;
            shr.u32 hi, $1, 16;
            st.global.wb.u16 [$0+2], hi;
            st.global.wb.u16 [$0+4], $2;
            shr.u32 hi, $2, 16;
            st.global.wb.u16 [$0+6], hi;
            st.global.wb.u16 [$0+8], $3;
            shr.u32 hi, $3, 16;
            st.global.wb.u16 [$0+10], hi;
            st.global.wb.u16 [$0+12], $4;
            shr.u32 hi, $4, 16;
            st.global.wb.u16 [$0+14], hi;
        st_done:
        }
        """,
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_v4_u32(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Streaming (.cs / evict-first) 128-bit global store with 4B/2B fallbacks."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p16, p4;
            .reg .u64 rem;
            .reg .u32 hi;
            and.b64 rem, $0, 15;
            setp.eq.u64 p16, rem, 0;
            @p16 st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};
            @p16 bra st_done;
            and.b64 rem, $0, 3;
            setp.eq.u64 p4, rem, 0;
            @!p4 bra st_b16;
            st.global.cs.u32 [$0], $1;
            st.global.cs.u32 [$0+4], $2;
            st.global.cs.u32 [$0+8], $3;
            st.global.cs.u32 [$0+12], $4;
            bra st_done;
        st_b16:
            st.global.cs.u16 [$0], $1;
            shr.u32 hi, $1, 16;
            st.global.cs.u16 [$0+2], hi;
            st.global.cs.u16 [$0+4], $2;
            shr.u32 hi, $2, 16;
            st.global.cs.u16 [$0+6], hi;
            st.global.cs.u16 [$0+8], $3;
            shr.u32 hi, $3, 16;
            st.global.cs.u16 [$0+10], hi;
            st.global.cs.u16 [$0+12], $4;
            shr.u32 hi, $4, 16;
            st.global.cs.u16 [$0+14], hi;
        st_done:
        }
        """,
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pack_bf16_pair(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _warp_half_allreduce_sum(value: Float32) -> Float32:
    value = _warp_quad_allreduce_sum(value)
    value = Float32(value + cute.arch.shuffle_sync_bfly(value, offset=4))
    value = Float32(value + cute.arch.shuffle_sync_bfly(value, offset=8))
    return value


class _FusedPartial:
    def __init__(self, hidden, pre_only, tile_m, fuse_norm, k_splits=None, lagged=True):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.tile_m = int(tile_m)
        self.lagged = bool(lagged)
        self.fuse_norm = bool(fuse_norm) and self.lagged
        total_steps = self.hidden // 32
        self.splits = total_steps if k_splits is None else int(k_splits)
        if self.tile_m not in (16, 32, 64):
            raise ValueError(f"fused TF32 partial supports tile_m in (16, 32, 64), got {self.tile_m}")
        if self.splits <= 0 or total_steps % self.splits != 0:
            raise ValueError(
                f"fused TF32 k_splits={self.splits} must divide hidden // 32 ({total_steps})"
            )
        self.steps_per_split = total_steps // self.splits
        self.g_steps = (
            4
            if (not self.lagged and self.tile_m == 64 and self.steps_per_split % 4 == 0)
            else 1
        )
        self.num_stages = 2 if self.steps_per_split > 1 else 1
        self.a_stages = self.g_steps if self.g_steps > 1 else self.num_stages
        self.num_warps = 12 if self.tile_m == 64 else 8
        self.num_threads = self.num_warps * 32
        self.load_warps = self.tile_m // 8
        if (24 * 128) % (self.num_threads * 4) != 0:
            raise ValueError("num_threads * 4 must divide 24 * 128")
        self.b_iters = (24 * 128) // (self.num_threads * 4)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x, residual, post, comb, fn, incoming, out, y, partials, tokens
        ).launch(
            grid=((tokens + self.tile_m - 1) // self.tile_m, self.splits, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=_FUSED_PDL,
        )

    @cute.jit
    def load_b(
        self,
        fn_base: Int64,
        fn_aligned: cutlass.Boolean,
        bbase: Uint32,
        hbase: Int32,
        stage: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        stage_off = Uint32(stage) * Uint32(24 * 132 * 4)
        for i in cutlass.range_constexpr(self.b_iters):
            linear = i * (self.num_threads * 4) + tid * 4
            n, k = linear // 128, linear % 128
            src = (
                Int64(n) * Int64(4 * self.hidden)
                + Int64(k // 32) * Int64(self.hidden)
                + Int64(hbase + k % 32)
            )
            dst = bbase + stage_off + Uint32((n * 132 + k) * 4)
            address = fn_base + src * Int64(4)
            if fn_aligned:
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + Uint32(part * 4), address + Int64(part * 4)
                    )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def load_a_and_stats(
        self,
        x_base: Int64,
        res_base: Int64,
        out_base: Int64,
        y_base: Int64,
        abase: Uint32,
        inc0: Float32,
        inc1: Float32,
        inc2: Float32,
        inc3: Float32,
        p0: Float32,
        p1: Float32,
        p2: Float32,
        p3: Float32,
        c_vals: cute.Tensor,
        stats: cute.Tensor,
        tile: Int32,
        hbase: Int32,
        stage: Int32,
        tokens: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        if warp < self.load_warps:
            qrow, qcol = lane // 4, lane % 4
            localrow = warp * 8 + qrow
            row = tile * self.tile_m + localrow
            in_bounds = row < tokens
            h_bytes = Int64(self.hidden * 2)
            h8_bytes = Int64(hbase + qcol * 8) * Int64(2)
            row_res_off = Int64(row) * Int64(4) * h_bytes + h8_bytes
            row_y_off = Int64(row) * h_bytes + h8_bytes
            o0w = cute.make_rmem_tensor((4,), Uint32)
            o1w = cute.make_rmem_tensor((4,), Uint32)
            o2w = cute.make_rmem_tensor((4,), Uint32)
            o3w = cute.make_rmem_tensor((4,), Uint32)
            yw = cute.make_rmem_tensor((4,), Uint32)
            local_sq_r = Float32(0)
            local_sq_y = Float32(0)
            sq_r_e = cute.make_rmem_tensor((8,), Float32)
            sq_y_e = cute.make_rmem_tensor((8,), Float32)
            if const_expr(self.lagged):
                sq_r_e.fill(0.0)
                sq_y_e.fill(0.0)
            if in_bounds:
                r0w = _ld_global_cs_v4_u32(res_base + row_res_off)
                r1w = _ld_global_cs_v4_u32(res_base + row_res_off + h_bytes)
                r2w = _ld_global_cs_v4_u32(res_base + row_res_off + Int64(2) * h_bytes)
                r3w = _ld_global_cs_v4_u32(res_base + row_res_off + Int64(3) * h_bytes)
                if const_expr(not self.pre_only):
                    xw = _ld_global_cs_v4_u32(x_base + row_y_off)
                    for wd in cutlass.range_constexpr(4):
                        xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                        xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))
                        r0_lo = u32_as_f32(r0w[wd] << Uint32(16))
                        r0_hi = u32_as_f32(r0w[wd] & Uint32(0xFFFF0000))
                        r1_lo = u32_as_f32(r1w[wd] << Uint32(16))
                        r1_hi = u32_as_f32(r1w[wd] & Uint32(0xFFFF0000))
                        r2_lo = u32_as_f32(r2w[wd] << Uint32(16))
                        r2_hi = u32_as_f32(r2w[wd] & Uint32(0xFFFF0000))
                        r3_lo = u32_as_f32(r3w[wd] << Uint32(16))
                        r3_hi = u32_as_f32(r3w[wd] & Uint32(0xFFFF0000))
                        o0w[wd] = _pack_bf16_pair(
                            p0 * xv_lo
                            + c_vals[0] * r0_lo
                            + c_vals[4] * r1_lo
                            + c_vals[8] * r2_lo
                            + c_vals[12] * r3_lo,
                            p0 * xv_hi
                            + c_vals[0] * r0_hi
                            + c_vals[4] * r1_hi
                            + c_vals[8] * r2_hi
                            + c_vals[12] * r3_hi,
                        )
                        o1w[wd] = _pack_bf16_pair(
                            p1 * xv_lo
                            + c_vals[1] * r0_lo
                            + c_vals[5] * r1_lo
                            + c_vals[9] * r2_lo
                            + c_vals[13] * r3_lo,
                            p1 * xv_hi
                            + c_vals[1] * r0_hi
                            + c_vals[5] * r1_hi
                            + c_vals[9] * r2_hi
                            + c_vals[13] * r3_hi,
                        )
                        o2w[wd] = _pack_bf16_pair(
                            p2 * xv_lo
                            + c_vals[2] * r0_lo
                            + c_vals[6] * r1_lo
                            + c_vals[10] * r2_lo
                            + c_vals[14] * r3_lo,
                            p2 * xv_hi
                            + c_vals[2] * r0_hi
                            + c_vals[6] * r1_hi
                            + c_vals[10] * r2_hi
                            + c_vals[14] * r3_hi,
                        )
                        o3w[wd] = _pack_bf16_pair(
                            p3 * xv_lo
                            + c_vals[3] * r0_lo
                            + c_vals[7] * r1_lo
                            + c_vals[11] * r2_lo
                            + c_vals[15] * r3_lo,
                            p3 * xv_hi
                            + c_vals[3] * r0_hi
                            + c_vals[7] * r1_hi
                            + c_vals[11] * r2_hi
                            + c_vals[15] * r3_hi,
                        )
                else:
                    for wd in cutlass.range_constexpr(4):
                        o0w[wd] = r0w[wd]
                        o1w[wd] = r1w[wd]
                        o2w[wd] = r2w[wd]
                        o3w[wd] = r3w[wd]
                if const_expr(not self.lagged):
                    _st_global_wb_v4_u32(
                        out_base + row_res_off, o0w[0], o0w[1], o0w[2], o0w[3]
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + h_bytes, o1w[0], o1w[1], o1w[2], o1w[3]
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + Int64(2) * h_bytes,
                        o2w[0],
                        o2w[1],
                        o2w[2],
                        o2w[3],
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + Int64(3) * h_bytes,
                        o3w[0],
                        o3w[1],
                        o3w[2],
                        o3w[3],
                    )
                else:
                    _st_global_cs_v4_u32(
                        out_base + row_res_off, o0w[0], o0w[1], o0w[2], o0w[3]
                    )
                    _st_global_cs_v4_u32(
                        out_base + row_res_off + h_bytes, o1w[0], o1w[1], o1w[2], o1w[3]
                    )
                    _st_global_cs_v4_u32(
                        out_base + row_res_off + Int64(2) * h_bytes,
                        o2w[0],
                        o2w[1],
                        o2w[2],
                        o2w[3],
                    )
                    _st_global_cs_v4_u32(
                        out_base + row_res_off + Int64(3) * h_bytes,
                        o3w[0],
                        o3w[1],
                        o3w[2],
                        o3w[3],
                    )
                for wd in cutlass.range_constexpr(4):
                    r0_lo = u32_as_f32(o0w[wd] << Uint32(16))
                    r0_hi = u32_as_f32(o0w[wd] & Uint32(0xFFFF0000))
                    r1_lo = u32_as_f32(o1w[wd] << Uint32(16))
                    r1_hi = u32_as_f32(o1w[wd] & Uint32(0xFFFF0000))
                    r2_lo = u32_as_f32(o2w[wd] << Uint32(16))
                    r2_hi = u32_as_f32(o2w[wd] & Uint32(0xFFFF0000))
                    r3_lo = u32_as_f32(o3w[wd] << Uint32(16))
                    r3_hi = u32_as_f32(o3w[wd] & Uint32(0xFFFF0000))
                    e_lo = r0_lo * r0_lo + r1_lo * r1_lo + r2_lo * r2_lo + r3_lo * r3_lo
                    e_hi = r0_hi * r0_hi + r1_hi * r1_hi + r2_hi * r2_hi + r3_hi * r3_hi
                    if const_expr(self.lagged):
                        sq_r_e[wd * 2] = e_lo
                        sq_r_e[wd * 2 + 1] = e_hi
                        yw[wd] = _pack_bf16_pair(
                            _contract_four(inc0, inc1, inc2, inc3, r0_lo, r1_lo, r2_lo, r3_lo),
                            _contract_four(inc0, inc1, inc2, inc3, r0_hi, r1_hi, r2_hi, r3_hi),
                        )
                        if const_expr(self.fuse_norm):
                            y_lo = u32_as_f32(yw[wd] << Uint32(16))
                            y_hi = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                            sq_y_e[wd * 2] = y_lo * y_lo
                            sq_y_e[wd * 2 + 1] = y_hi * y_hi
                    else:
                        local_sq_r += e_lo + e_hi
                if const_expr(self.lagged):
                    _st_global_v4_u32_safe(y_base + row_y_off, yw[0], yw[1], yw[2], yw[3])
            else:
                for wd in cutlass.range_constexpr(4):
                    o0w[wd] = Uint32(0)
                    o1w[wd] = Uint32(0)
                    o2w[wd] = Uint32(0)
                    o3w[wd] = Uint32(0)
            a_row_ptr = abase + Uint32(
                (stage * Int32(self.tile_m * 136) + localrow * Int32(136) + qcol * Int32(8))
                * Int32(2)
            )
            st_shared_v4_u32(a_row_ptr, o0w[0], o0w[1], o0w[2], o0w[3])
            st_shared_v4_u32(
                a_row_ptr + Uint32(64), o1w[0], o1w[1], o1w[2], o1w[3]
            )
            st_shared_v4_u32(
                a_row_ptr + Uint32(128), o2w[0], o2w[1], o2w[2], o2w[3]
            )
            st_shared_v4_u32(
                a_row_ptr + Uint32(192), o3w[0], o3w[1], o3w[2], o3w[3]
            )
            if const_expr(self.lagged):
                # Match 32-lane _warp_allreduce_sum butterfly order (1 -> 2 -> 4 -> 8 -> 16)
                # for 0-ULP parity with ReadOnlyFnPartial in split-lagged mode.
                r03 = (sq_r_e[0] + sq_r_e[1]) + (sq_r_e[2] + sq_r_e[3])
                r47 = (sq_r_e[4] + sq_r_e[5]) + (sq_r_e[6] + sq_r_e[7])
                stats[0] += _warp_quad_allreduce_sum(r03 + r47)
                if const_expr(self.fuse_norm):
                    y03 = (sq_y_e[0] + sq_y_e[1]) + (sq_y_e[2] + sq_y_e[3])
                    y47 = (sq_y_e[4] + sq_y_e[5]) + (sq_y_e[6] + sq_y_e[7])
                    stats[1] += _warp_quad_allreduce_sum(y03 + y47)
            else:
                stats[0] += _warp_quad_allreduce_sum(local_sq_r)
                if const_expr(self.fuse_norm):
                    stats[1] += _warp_quad_allreduce_sum(local_sq_y)

    @cute.jit
    def issue_pass_g4(
        self,
        p: int,
        x_base: Int64,
        res_base: Int64,
        r0w: cute.Tensor,
        r1w: cute.Tensor,
        r2w: cute.Tensor,
        r3w: cute.Tensor,
        xw: cute.Tensor,
        tile: Int32,
        ms_hbase: Int32,
        tokens: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        row_pair = Int32(p * 12) + warp
        if row_pair < Int32(32):
            qrow, qcol = lane // 16, lane % 16
            localrow = row_pair * Int32(2) + qrow
            row = tile * Int32(64) + localrow
            if row < tokens:
                h_bytes = Int64(self.hidden * 2)
                h8_bytes = Int64(ms_hbase + qcol * Int32(8)) * Int64(2)
                row_res_off = Int64(row) * Int64(4) * h_bytes + h8_bytes
                v0 = _ld_global_cs_v4_u32(res_base + row_res_off)
                v1 = _ld_global_cs_v4_u32(res_base + row_res_off + h_bytes)
                v2 = _ld_global_cs_v4_u32(
                    res_base + row_res_off + Int64(2) * h_bytes
                )
                v3 = _ld_global_cs_v4_u32(
                    res_base + row_res_off + Int64(3) * h_bytes
                )
                for wd in cutlass.range_constexpr(4):
                    r0w[wd] = v0[wd]
                    r1w[wd] = v1[wd]
                    r2w[wd] = v2[wd]
                    r3w[wd] = v3[wd]
                if const_expr(not self.pre_only):
                    row_y_off = Int64(row) * h_bytes + h8_bytes
                    vx = _ld_global_cs_v4_u32(x_base + row_y_off)
                    for wd in cutlass.range_constexpr(4):
                        xw[wd] = vx[wd]

    @cute.jit
    def finish_pass_g4(
        self,
        p: int,
        r0w: cute.Tensor,
        r1w: cute.Tensor,
        r2w: cute.Tensor,
        r3w: cute.Tensor,
        xw: cute.Tensor,
        out_base: Int64,
        abase: Uint32,
        post: cute.Tensor,
        comb: cute.Tensor,
        stats_g4: cute.Tensor,
        tile: Int32,
        ms_hbase: Int32,
        tokens: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        row_pair = Int32(p * 12) + warp
        if row_pair < Int32(32):
            qrow, qcol = lane // 16, lane % 16
            hbase_lane = qrow * Int32(16)
            sub_s = qcol >> Int32(2)
            sub_q = qcol & Int32(3)
            localrow = row_pair * Int32(2) + qrow
            row = tile * Int32(64) + localrow
            in_bounds = row < tokens
            h_bytes = Int64(self.hidden * 2)
            h8_bytes = Int64(ms_hbase + qcol * Int32(8)) * Int64(2)
            o0w = cute.make_rmem_tensor((4,), Uint32)
            o1w = cute.make_rmem_tensor((4,), Uint32)
            o2w = cute.make_rmem_tensor((4,), Uint32)
            o3w = cute.make_rmem_tensor((4,), Uint32)
            local_sq_r = Float32(0)
            if in_bounds:
                row_res_off = Int64(row) * Int64(4) * h_bytes + h8_bytes
                if const_expr(not self.pre_only):
                    # All 16 lanes in each half-warp share the same row and in_bounds,
                    # so a half-warp mask keeps shfl.sync convergent on odd token counts
                    # without extending p/c register lifetimes past the branch.
                    half_mask = Uint32(0xFFFF) << Uint32(hbase_lane)
                    p_lane = (
                        Float32(post[row, qcol])
                        if qcol < Int32(4)
                        else Float32(0)
                    )
                    c_lane = Float32(
                        comb[row, qcol >> Int32(2), qcol & Int32(3)]
                    )
                    p0 = Float32(cute.arch.shuffle_sync(p_lane, hbase_lane, mask=half_mask))
                    p1 = Float32(cute.arch.shuffle_sync(p_lane, hbase_lane + Int32(1), mask=half_mask))
                    p2 = Float32(cute.arch.shuffle_sync(p_lane, hbase_lane + Int32(2), mask=half_mask))
                    p3 = Float32(cute.arch.shuffle_sync(p_lane, hbase_lane + Int32(3), mask=half_mask))
                    c0 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane, mask=half_mask))
                    c1 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(1), mask=half_mask))
                    c2 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(2), mask=half_mask))
                    c3 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(3), mask=half_mask))
                    c4 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(4), mask=half_mask))
                    c5 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(5), mask=half_mask))
                    c6 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(6), mask=half_mask))
                    c7 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(7), mask=half_mask))
                    c8 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(8), mask=half_mask))
                    c9 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(9), mask=half_mask))
                    c10 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(10), mask=half_mask))
                    c11 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(11), mask=half_mask))
                    c12 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(12), mask=half_mask))
                    c13 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(13), mask=half_mask))
                    c14 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(14), mask=half_mask))
                    c15 = Float32(cute.arch.shuffle_sync(c_lane, hbase_lane + Int32(15), mask=half_mask))
                    for wd in cutlass.range_constexpr(4):
                        xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                        xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))
                        r0_lo = u32_as_f32(r0w[wd] << Uint32(16))
                        r0_hi = u32_as_f32(r0w[wd] & Uint32(0xFFFF0000))
                        r1_lo = u32_as_f32(r1w[wd] << Uint32(16))
                        r1_hi = u32_as_f32(r1w[wd] & Uint32(0xFFFF0000))
                        r2_lo = u32_as_f32(r2w[wd] << Uint32(16))
                        r2_hi = u32_as_f32(r2w[wd] & Uint32(0xFFFF0000))
                        r3_lo = u32_as_f32(r3w[wd] << Uint32(16))
                        r3_hi = u32_as_f32(r3w[wd] & Uint32(0xFFFF0000))
                        o0w[wd] = _pack_bf16_pair(
                            p0 * xv_lo + c0 * r0_lo + c4 * r1_lo + c8 * r2_lo + c12 * r3_lo,
                            p0 * xv_hi + c0 * r0_hi + c4 * r1_hi + c8 * r2_hi + c12 * r3_hi,
                        )
                        o1w[wd] = _pack_bf16_pair(
                            p1 * xv_lo + c1 * r0_lo + c5 * r1_lo + c9 * r2_lo + c13 * r3_lo,
                            p1 * xv_hi + c1 * r0_hi + c5 * r1_hi + c9 * r2_hi + c13 * r3_hi,
                        )
                        o2w[wd] = _pack_bf16_pair(
                            p2 * xv_lo + c2 * r0_lo + c6 * r1_lo + c10 * r2_lo + c14 * r3_lo,
                            p2 * xv_hi + c2 * r0_hi + c6 * r1_hi + c10 * r2_hi + c14 * r3_hi,
                        )
                        o3w[wd] = _pack_bf16_pair(
                            p3 * xv_lo + c3 * r0_lo + c7 * r1_lo + c11 * r2_lo + c15 * r3_lo,
                            p3 * xv_hi + c3 * r0_hi + c7 * r1_hi + c11 * r2_hi + c15 * r3_hi,
                        )
                else:
                    for wd in cutlass.range_constexpr(4):
                        o0w[wd] = r0w[wd]
                        o1w[wd] = r1w[wd]
                        o2w[wd] = r2w[wd]
                        o3w[wd] = r3w[wd]
                _st_global_wb_v4_u32(
                    out_base + row_res_off, o0w[0], o0w[1], o0w[2], o0w[3]
                )
                _st_global_wb_v4_u32(
                    out_base + row_res_off + h_bytes,
                    o1w[0],
                    o1w[1],
                    o1w[2],
                    o1w[3],
                )
                _st_global_wb_v4_u32(
                    out_base + row_res_off + Int64(2) * h_bytes,
                    o2w[0],
                    o2w[1],
                    o2w[2],
                    o2w[3],
                )
                _st_global_wb_v4_u32(
                    out_base + row_res_off + Int64(3) * h_bytes,
                    o3w[0],
                    o3w[1],
                    o3w[2],
                    o3w[3],
                )
                for wd in cutlass.range_constexpr(4):
                    r0_lo = u32_as_f32(o0w[wd] << Uint32(16))
                    r0_hi = u32_as_f32(o0w[wd] & Uint32(0xFFFF0000))
                    r1_lo = u32_as_f32(o1w[wd] << Uint32(16))
                    r1_hi = u32_as_f32(o1w[wd] & Uint32(0xFFFF0000))
                    r2_lo = u32_as_f32(o2w[wd] << Uint32(16))
                    r2_hi = u32_as_f32(o2w[wd] & Uint32(0xFFFF0000))
                    r3_lo = u32_as_f32(o3w[wd] << Uint32(16))
                    r3_hi = u32_as_f32(o3w[wd] & Uint32(0xFFFF0000))
                    e_lo = (
                        r0_lo * r0_lo
                        + r1_lo * r1_lo
                        + r2_lo * r2_lo
                        + r3_lo * r3_lo
                    )
                    e_hi = (
                        r0_hi * r0_hi
                        + r1_hi * r1_hi
                        + r2_hi * r2_hi
                        + r3_hi * r3_hi
                    )
                    local_sq_r += e_lo + e_hi
            else:
                for wd in cutlass.range_constexpr(4):
                    o0w[wd] = Uint32(0)
                    o1w[wd] = Uint32(0)
                    o2w[wd] = Uint32(0)
                    o3w[wd] = Uint32(0)
            a_row_ptr = abase + Uint32(
                (
                    sub_s * Int32(self.tile_m * 136)
                    + localrow * Int32(136)
                    + sub_q * Int32(8)
                )
                * Int32(2)
            )
            st_shared_v4_u32(a_row_ptr, o0w[0], o0w[1], o0w[2], o0w[3])
            st_shared_v4_u32(
                a_row_ptr + Uint32(64), o1w[0], o1w[1], o1w[2], o1w[3]
            )
            st_shared_v4_u32(
                a_row_ptr + Uint32(128), o2w[0], o2w[1], o2w[2], o2w[3]
            )
            st_shared_v4_u32(
                a_row_ptr + Uint32(192), o3w[0], o3w[1], o3w[2], o3w[3]
            )
            stats_g4[p] += _warp_half_allreduce_sum(local_sq_r)

    @cute.jit
    def run_mma(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        total: cute.Tensor,
        hi: cute.Tensor,
        lo: cute.Tensor,
        a_stage: Int32,
        b_stage: Int32,
        warp: Int32,
        sub: Int32,
        row0: Int32,
        row1: Int32,
        mix: Int32,
    ):
        if warp < self.tile_m // 16 * 3:
            for kk in cutlass.range_constexpr(16):
                k0, k1 = kk * 8 + sub, kk * 8 + sub + 4
                a0, a1 = (
                    f32_to_raw_bits(Float32(a[a_stage, row0, k0])),
                    f32_to_raw_bits(Float32(a[a_stage, row1, k0])),
                )
                a2, a3 = (
                    f32_to_raw_bits(Float32(a[a_stage, row0, k1])),
                    f32_to_raw_bits(Float32(a[a_stage, row1, k1])),
                )
                b0, b1 = (
                    Float32(b[b_stage, mix, k0]),
                    Float32(b[b_stage, mix, k1]),
                )
                h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                d0, d1, d2, d3 = tf32_mma_m16n8k8_f32(
                    hi[0], hi[1], hi[2], hi[3], a0, a1, a2, a3, h0, h1
                )
                l0, l1, l2, l3 = tf32_mma_m16n8k8_f32(
                    lo[0],
                    lo[1],
                    lo[2],
                    lo[3],
                    a0,
                    a1,
                    a2,
                    a3,
                    _tf32_residual_bits(b0, h0),
                    _tf32_residual_bits(b1, h1),
                )
                hi[0], hi[1], hi[2], hi[3] = d0, d1, d2, d3
                lo[0], lo[1], lo[2], lo[3] = l0, l1, l2, l3
                if const_expr(kk % 4 == 3):
                    for j in cutlass.range_constexpr(4):
                        total[j] += hi[j] + lo[j]
                        hi[j], lo[j] = Float32(0), Float32(0)

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
    ):
        if const_expr(_FUSED_PDL):
            cute.arch.griddepcontrol_wait()
        tile, split, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout(
                (self.a_stages, self.tile_m, 128),
                stride=(self.tile_m * 136, 136, 1),
            ),
            16,
        )
        b = smem.allocate_tensor(
            Float32,
            cute.make_layout(
                (self.num_stages, 24, 128),
                stride=(24 * 132, 132, 1),
            ),
            16,
        )
        abase = shared_ptr_to_u32(a.iterator)
        bbase = shared_ptr_to_u32(b.iterator)
        fn_base = get_ptr_as_int64(fn, Int64(0))
        fn_aligned = (fn_base & Int64(15)) == Int64(0)
        x_base = get_ptr_as_int64(x, Int64(0))
        res_base = get_ptr_as_int64(residual, Int64(0))
        out_base = get_ptr_as_int64(out, Int64(0))
        y_base = get_ptr_as_int64(y, Int64(0))

        total = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        hi = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        lo = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        total.fill(0.0)
        hi.fill(0.0)
        lo.fill(0.0)
        group, sub = lane // 4, lane % 4
        row0, row1 = (warp // 3) * 16 + group, (warp // 3) * 16 + group + 8
        mix = (warp % 3) * 8 + group
        split_hbase = split * Int32(self.steps_per_split * 32)

        if const_expr(self.g_steps == 4):
            stats_g4 = cute.make_rmem_tensor(cute.make_layout((3,)), Float32)
            stats_g4.fill(0.0)
            r0a = cute.make_rmem_tensor((4,), Uint32)
            r1a = cute.make_rmem_tensor((4,), Uint32)
            r2a = cute.make_rmem_tensor((4,), Uint32)
            r3a = cute.make_rmem_tensor((4,), Uint32)
            xa = cute.make_rmem_tensor((4,), Uint32)
            num_macro = self.steps_per_split // 4
            # Prologue: pre-issue b[0] and pass 0 for macro 0.
            self.load_b(fn_base, fn_aligned, bbase, split_hbase, Int32(0))
            self.issue_pass_g4(
                0, x_base, res_base, r0a, r1a, r2a, r3a, xa, tile, split_hbase, tokens
            )
            for macro in cutlass.range(num_macro):
                ms_hbase = split_hbase + macro * Int32(128)
                r0b = cute.make_rmem_tensor((4,), Uint32)
                r1b = cute.make_rmem_tensor((4,), Uint32)
                r2b = cute.make_rmem_tensor((4,), Uint32)
                r3b = cute.make_rmem_tensor((4,), Uint32)
                xb = cute.make_rmem_tensor((4,), Uint32)
                self.issue_pass_g4(
                    1, x_base, res_base, r0b, r1b, r2b, r3b, xb, tile, ms_hbase, tokens
                )
                self.finish_pass_g4(
                    0, r0a, r1a, r2a, r3a, xa, out_base, abase, post, comb,
                    stats_g4, tile, ms_hbase, tokens,
                )
                self.issue_pass_g4(
                    2, x_base, res_base, r0a, r1a, r2a, r3a, xa, tile, ms_hbase, tokens
                )
                self.finish_pass_g4(
                    1, r0b, r1b, r2b, r3b, xb, out_base, abase, post, comb,
                    stats_g4, tile, ms_hbase, tokens,
                )
                self.finish_pass_g4(
                    2, r0a, r1a, r2a, r3a, xa, out_base, abase, post, comb,
                    stats_g4, tile, ms_hbase, tokens,
                )
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                self.load_b(fn_base, fn_aligned, bbase, ms_hbase + Int32(32), Int32(1))
                self.run_mma(
                    a, b, total, hi, lo, Int32(0), Int32(0), warp, sub, row0, row1, mix
                )
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                self.load_b(fn_base, fn_aligned, bbase, ms_hbase + Int32(64), Int32(0))
                self.run_mma(
                    a, b, total, hi, lo, Int32(1), Int32(1), warp, sub, row0, row1, mix
                )
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                self.load_b(fn_base, fn_aligned, bbase, ms_hbase + Int32(96), Int32(1))
                self.run_mma(
                    a, b, total, hi, lo, Int32(2), Int32(0), warp, sub, row0, row1, mix
                )
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                has_next_macro = macro + Int32(1) < Int32(num_macro)
                if has_next_macro:
                    next_ms_hbase = ms_hbase + Int32(128)
                    self.load_b(fn_base, fn_aligned, bbase, next_ms_hbase, Int32(0))
                    self.issue_pass_g4(
                        0, x_base, res_base, r0a, r1a, r2a, r3a, xa, tile, next_ms_hbase, tokens
                    )
                self.run_mma(
                    a, b, total, hi, lo, Int32(3), Int32(1), warp, sub, row0, row1, mix
                )
                if has_next_macro:
                    cute.arch.sync_threads()

            qrow, qcol = lane // 16, lane % 16
            if qcol == Int32(0):
                for p in cutlass.range_constexpr(3):
                    row_pair = Int32(p * 12) + warp
                    if row_pair < Int32(32):
                        row = tile * Int32(64) + row_pair * Int32(2) + qrow
                        if row < tokens:
                            partials[row, split, 0] = stats_g4[p]
        else:
            # Pre-load incoming / post / comb once per row in the 4-lane quad before the K-loop.
            inc0, inc1, inc2, inc3 = Float32(0), Float32(0), Float32(0), Float32(0)
            p0, p1, p2, p3 = Float32(0), Float32(0), Float32(0), Float32(0)
            c_vals = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
            c_vals.fill(0.0)
            if warp < self.load_warps:
                qrow, qcol = lane // 4, lane % 4
                row = tile * self.tile_m + warp * 8 + qrow
                in_bounds = row < tokens
                qbase = qrow * Int32(4)
                if const_expr(self.lagged):
                    inc_lane = Float32(incoming[row, qcol]) if in_bounds else Float32(0)
                    inc0 = Float32(cute.arch.shuffle_sync(inc_lane, qbase))
                    inc1 = Float32(cute.arch.shuffle_sync(inc_lane, qbase + Int32(1)))
                    inc2 = Float32(cute.arch.shuffle_sync(inc_lane, qbase + Int32(2)))
                    inc3 = Float32(cute.arch.shuffle_sync(inc_lane, qbase + Int32(3)))
                if const_expr(not self.pre_only):
                    p_lane = Float32(post[row, qcol]) if in_bounds else Float32(0)
                    p0 = Float32(cute.arch.shuffle_sync(p_lane, qbase))
                    p1 = Float32(cute.arch.shuffle_sync(p_lane, qbase + Int32(1)))
                    p2 = Float32(cute.arch.shuffle_sync(p_lane, qbase + Int32(2)))
                    p3 = Float32(cute.arch.shuffle_sync(p_lane, qbase + Int32(3)))
                    for sr in cutlass.range_constexpr(4):
                        c_lane = Float32(comb[row, sr, qcol]) if in_bounds else Float32(0)
                        for dc in cutlass.range_constexpr(4):
                            c_vals[sr * 4 + dc] = Float32(
                                cute.arch.shuffle_sync(c_lane, qbase + Int32(dc))
                            )
            stats = cute.make_rmem_tensor(cute.make_layout((2,)), Float32)
            stats.fill(0.0)

            # Prologue: stage 0 (step 0).
            self.load_b(fn_base, fn_aligned, bbase, split_hbase, Int32(0))
            self.load_a_and_stats(
                x_base,
                res_base,
                out_base,
                y_base,
                abase,
                inc0,
                inc1,
                inc2,
                inc3,
                p0,
                p1,
                p2,
                p3,
                c_vals,
                stats,
                tile,
                split_hbase,
                Int32(0),
                tokens,
            )
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if const_expr(self.steps_per_split == 1):
                self.run_mma(
                    a, b, total, hi, lo, Int32(0), Int32(0), warp, sub, row0, row1, mix
                )
            else:
                for step in cutlass.range(self.steps_per_split):
                    cur = step & Int32(1)
                    nxt = cur ^ Int32(1)
                    if step + Int32(1) < Int32(self.steps_per_split):
                        next_hbase = split_hbase + (step + Int32(1)) * Int32(32)
                        self.load_b(fn_base, fn_aligned, bbase, next_hbase, nxt)
                        self.load_a_and_stats(
                            x_base,
                            res_base,
                            out_base,
                            y_base,
                            abase,
                            inc0,
                            inc1,
                            inc2,
                            inc3,
                            p0,
                            p1,
                            p2,
                            p3,
                            c_vals,
                            stats,
                            tile,
                            next_hbase,
                            nxt,
                            tokens,
                        )
                    self.run_mma(
                        a, b, total, hi, lo, cur, cur, warp, sub, row0, row1, mix
                    )
                    if step + Int32(1) < Int32(self.steps_per_split):
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()

            if warp < self.load_warps and (lane % 4) == 0:
                row = tile * self.tile_m + warp * 8 + (lane // 4)
                if row < tokens:
                    partials[row, split, 0] = stats[0]
                    if const_expr(self.fuse_norm):
                        partials[row, split, 25] = stats[1]

        if warp < self.tile_m // 16 * 3:
            n0 = (warp % 3) * 8 + sub * 2
            if tile * self.tile_m + row0 < tokens:
                partials[tile * self.tile_m + row0, split, n0 + 1] = total[0]
                partials[tile * self.tile_m + row0, split, n0 + 2] = total[1]
            if tile * self.tile_m + row1 < tokens:
                partials[tile * self.tile_m + row1, split, n0 + 1] = total[2]
                partials[tile * self.tile_m + row1, split, n0 + 2] = total[3]
        if const_expr(_FUSED_PDL):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class _FusedFinalize:
    def __init__(
        self,
        hidden,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        fuse_norm,
        k_splits=None,
        lagged=True,
    ):
        self.hidden, self.rms_eps, self.hc_eps = hidden, rms_eps, hc_eps
        self.norm_eps, self.sinkhorn_iters = norm_eps, sinkhorn_iters
        self.fuse_norm = bool(fuse_norm)
        self.lagged = bool(lagged)
        total_steps = hidden // 32
        self.splits = total_steps if k_splits is None else int(k_splits)
        if self.splits <= 0 or total_steps % self.splits != 0:
            raise ValueError(
                f"fused TF32 finalize k_splits={self.splits} must divide hidden // 32 ({total_steps})"
            )
        # In lagged mode keep 16 warps (512 threads) so warps 1..15 normalize y
        # concurrently with warp 0 Sinkhorn. In non-lagged mode use 4 warps
        # (128 threads) to maximize concurrent CTAs per SM and hide Sinkhorn
        # latency across resident token blocks while dividing 4096/5120/7168
        # evenly into 4/5/7 vectorized 128-bit packs per thread.
        self.num_warps = 16 if self.lagged else 4
        self.active_warps = min(self.num_warps, self.splits)

    @cute.jit
    def __call__(
        self,
        residual: cute.Tensor,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(residual, partials, scale, bias, norm, y, pre, post, comb).launch(
            grid=(tokens, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=_FUSED_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        residual: cute.Tensor,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
    ):
        if const_expr(_FUSED_PDL):
            cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        warp = tid // 32

        smem = utils.SmemAllocator()
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps, 32), stride=(32, 1)), 16
        )
        pre_smem = smem.allocate_tensor(
            Float32, cute.make_layout((4,), stride=(1,)), 16
        )

        # Phase 1: warps cooperatively reduce splits.
        # In lagged mode when splits divides num_warps evenly, accumulate
        # contiguous blocks [warp * splits_per_warp .. (warp + 1) * splits_per_warp)
        # so the FP32 reduction tree matches split-lagged _SplitFinalize to 0 ULP.
        cols = 26 if const_expr(self.lagged and self.fuse_norm) else 25
        if lane < cols:
            acc = Float32(0)
            if const_expr(self.lagged and self.splits % self.num_warps == 0):
                splits_per_warp = self.splits // self.num_warps
                start = warp * Int32(splits_per_warp)
                for step in cutlass.range_constexpr(splits_per_warp):
                    acc += Float32(partials[row, start + step, lane])
            else:
                s = warp
                while s < Int32(self.splits):
                    acc += Float32(partials[row, s, lane])
                    s += Int32(self.num_warps)
            warp_partials[warp, lane] = acc
        cute.arch.sync_threads()

        # Phase 2: warp 0 finishes Sinkhorn + pre/post/comb.
        # In lagged mode, warps 1..15 normalize y concurrently; in non-lagged
        # mode, warps 1..N-1 preload chunk 0 of residual into registers while
        # warp 0 executes Sinkhorn, hiding memory latency behind Sinkhorn.
        pre_r0 = cute.make_rmem_tensor((4,), Uint32)
        pre_r1 = cute.make_rmem_tensor((4,), Uint32)
        pre_r2 = cute.make_rmem_tensor((4,), Uint32)
        pre_r3 = cute.make_rmem_tensor((4,), Uint32)
        if warp == 0:
            value = Float32(0)
            if lane < 25:
                for w in cutlass.range_constexpr(self.active_warps):
                    value += warp_partials[w, lane]
            square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
            inv = cute.math.rsqrt(
                square / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=True
            )
            prevalue = Float32(cute.arch.shuffle_sync(value, lane + 1))
            postvalue = Float32(cute.arch.shuffle_sync(value, lane + 5))
            cvalue = Float32(cute.arch.shuffle_sync(value, lane + 9))
            if lane < 4:
                pre_val = Float32(1) / (
                    Float32(1)
                    + cute.math.exp(
                        -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                        fastmath=True,
                    )
                ) + Float32(self.hc_eps)
                if const_expr(self.lagged):
                    pre[row, lane] = pre_val
                else:
                    pre_smem[lane] = pre_val
                post[row, lane] = Float32(2) / (
                    Float32(1)
                    + cute.math.exp(
                        -(
                            postvalue * inv * Float32(scale[1])
                            + Float32(bias[lane + 4])
                        ),
                        fastmath=True,
                    )
                )
            if lane < 16:
                cvalue = cvalue * inv * Float32(scale[2]) + Float32(bias[lane + 8])
            rowmax = _warp_quad_allreduce_max(cvalue)
            cvalue = cute.math.exp(cvalue - rowmax, fastmath=True)
            rowsum = _warp_quad_allreduce_sum(cvalue)
            cvalue = cvalue * cute.arch.rcp_approx(rowsum) + Float32(self.hc_eps)
            colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
            cvalue *= cute.arch.rcp_approx(colsum)
            for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
                rowsum = _warp_quad_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(rowsum)
                colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(colsum)
            if lane < 16:
                comb[row, lane // 4, lane % 4] = cvalue
        elif const_expr(not self.lagged):
            if tid < self.hidden // 8:
                h_bytes_pre = Int64(self.hidden * 2)
                raddr_pre = (
                    get_ptr_as_int64(residual, Int64(0))
                    + Int64(row) * Int64(4) * h_bytes_pre
                    + Int64(tid) * Int64(16)
                )
                v0 = _ld_global_cs_v4_u32(raddr_pre)
                v1 = _ld_global_cs_v4_u32(raddr_pre + h_bytes_pre)
                v2 = _ld_global_cs_v4_u32(raddr_pre + Int64(2) * h_bytes_pre)
                v3 = _ld_global_cs_v4_u32(raddr_pre + Int64(3) * h_bytes_pre)
                for wd in cutlass.range_constexpr(4):
                    pre_r0[wd] = v0[wd]
                    pre_r1[wd] = v1[wd]
                    pre_r2[wd] = v2[wd]
                    pre_r3[wd] = v3[wd]
        elif const_expr(self.lagged and self.fuse_norm):
            sq = warp_partials[lane, 25] if lane < self.active_warps else Float32(0)
            square = _warp_allreduce_sum(sq)
            inv = cute.math.rsqrt(
                square / Float32(self.hidden) + Float32(self.norm_eps),
                fastmath=True,
            )
            ntid = tid - 32
            nthreads = (self.num_warps - 1) * 32
            total_packs = self.hidden // 8
            pack_iters = (total_packs + nthreads - 1) // nthreads
            y_row_base = get_ptr_as_int64(y, Int64(0)) + Int64(row) * Int64(
                self.hidden * 2
            )
            norm_base = get_ptr_as_int64(norm, Int64(0))
            norm_aligned = (norm_base & Int64(15)) == Int64(0)
            for chunk in cutlass.range_constexpr(pack_iters):
                pack = chunk * nthreads + ntid
                if pack < total_packs:
                    byte_off = Int64(pack) * Int64(16)
                    yaddr = y_row_base + byte_off
                    yw = _ld_global_v4_u32_safe(yaddr)
                    outw = cute.make_rmem_tensor((4,), Uint32)
                    if norm_aligned:
                        if const_expr(norm.element_type == cutlass.BFloat16):
                            ww = ld_global_v4_u32(norm_base + byte_off)
                            for wd in cutlass.range_constexpr(4):
                                v0 = u32_as_f32(yw[wd] << Uint32(16))
                                v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                w0 = u32_as_f32(ww[wd] << Uint32(16))
                                w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                                outw[wd] = _pack_bf16_pair(
                                    v0 * inv * w0,
                                    v1 * inv * w1,
                                )
                        else:
                            wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                            whi = ld_global_v4_u32(
                                norm_base + Int64(pack) * Int64(32) + Int64(16)
                            )
                            ws = (
                                u32_as_f32(wlo[0]),
                                u32_as_f32(wlo[1]),
                                u32_as_f32(wlo[2]),
                                u32_as_f32(wlo[3]),
                                u32_as_f32(whi[0]),
                                u32_as_f32(whi[1]),
                                u32_as_f32(whi[2]),
                                u32_as_f32(whi[3]),
                            )
                            for wd in cutlass.range_constexpr(4):
                                v0 = u32_as_f32(yw[wd] << Uint32(16))
                                v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                outw[wd] = _pack_bf16_pair(
                                    v0 * inv * ws[wd * 2],
                                    v1 * inv * ws[wd * 2 + 1],
                                )
                    else:
                        col_base = pack * 8
                        for wd in cutlass.range_constexpr(4):
                            v0 = u32_as_f32(yw[wd] << Uint32(16))
                            v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                            w0 = Float32(norm[col_base + wd * 2])
                            w1 = Float32(norm[col_base + wd * 2 + 1])
                            outw[wd] = _pack_bf16_pair(
                                v0 * inv * w0,
                                v1 * inv * w1,
                            )
                    _st_global_v4_u32_safe(yaddr, outw[0], outw[1], outw[2], outw[3])

        if const_expr(not self.lagged):
            cute.arch.sync_threads()
            p0 = Float32(pre_smem[0])
            p1 = Float32(pre_smem[1])
            p2 = Float32(pre_smem[2])
            p3 = Float32(pre_smem[3])
            nthreads = self.num_warps * 32
            total_packs = self.hidden // 8
            pack_iters = (total_packs + nthreads - 1) // nthreads
            h_bytes = Int64(self.hidden * 2)
            res_row_base = get_ptr_as_int64(residual, Int64(0)) + Int64(row) * Int64(4) * h_bytes
            y_row_base = get_ptr_as_int64(y, Int64(0)) + Int64(row) * h_bytes
            yw_buf = cute.make_rmem_tensor((pack_iters, 4), Uint32)
            local_sq_y = Float32(0)
            for chunk in cutlass.range_constexpr(pack_iters):
                pack = chunk * nthreads + tid
                if pack < total_packs:
                    byte_off = Int64(pack) * Int64(16)
                    raddr = res_row_base + byte_off
                    if const_expr(chunk == 0):
                        if warp == 0:
                            v0 = _ld_global_cs_v4_u32(raddr)
                            v1 = _ld_global_cs_v4_u32(raddr + h_bytes)
                            v2 = _ld_global_cs_v4_u32(raddr + Int64(2) * h_bytes)
                            v3 = _ld_global_cs_v4_u32(raddr + Int64(3) * h_bytes)
                            for wd in cutlass.range_constexpr(4):
                                pre_r0[wd] = v0[wd]
                                pre_r1[wd] = v1[wd]
                                pre_r2[wd] = v2[wd]
                                pre_r3[wd] = v3[wd]
                        for wd in cutlass.range_constexpr(4):
                            r0_lo = u32_as_f32(pre_r0[wd] << Uint32(16))
                            r0_hi = u32_as_f32(pre_r0[wd] & Uint32(0xFFFF0000))
                            r1_lo = u32_as_f32(pre_r1[wd] << Uint32(16))
                            r1_hi = u32_as_f32(pre_r1[wd] & Uint32(0xFFFF0000))
                            r2_lo = u32_as_f32(pre_r2[wd] << Uint32(16))
                            r2_hi = u32_as_f32(pre_r2[wd] & Uint32(0xFFFF0000))
                            r3_lo = u32_as_f32(pre_r3[wd] << Uint32(16))
                            r3_hi = u32_as_f32(pre_r3[wd] & Uint32(0xFFFF0000))
                            y_lo = _contract_four(p0, p1, p2, p3, r0_lo, r1_lo, r2_lo, r3_lo)
                            y_hi = _contract_four(p0, p1, p2, p3, r0_hi, r1_hi, r2_hi, r3_hi)
                            packed = _pack_bf16_pair(y_lo, y_hi)
                            yw_buf[chunk, wd] = packed
                            if const_expr(self.fuse_norm):
                                yb_lo = u32_as_f32(packed << Uint32(16))
                                yb_hi = u32_as_f32(packed & Uint32(0xFFFF0000))
                                local_sq_y += yb_lo * yb_lo + yb_hi * yb_hi
                    else:
                        r0w = _ld_global_cs_v4_u32(raddr)
                        r1w = _ld_global_cs_v4_u32(raddr + h_bytes)
                        r2w = _ld_global_cs_v4_u32(raddr + Int64(2) * h_bytes)
                        r3w = _ld_global_cs_v4_u32(raddr + Int64(3) * h_bytes)
                        for wd in cutlass.range_constexpr(4):
                            r0_lo = u32_as_f32(r0w[wd] << Uint32(16))
                            r0_hi = u32_as_f32(r0w[wd] & Uint32(0xFFFF0000))
                            r1_lo = u32_as_f32(r1w[wd] << Uint32(16))
                            r1_hi = u32_as_f32(r1w[wd] & Uint32(0xFFFF0000))
                            r2_lo = u32_as_f32(r2w[wd] << Uint32(16))
                            r2_hi = u32_as_f32(r2w[wd] & Uint32(0xFFFF0000))
                            r3_lo = u32_as_f32(r3w[wd] << Uint32(16))
                            r3_hi = u32_as_f32(r3w[wd] & Uint32(0xFFFF0000))
                            y_lo = _contract_four(p0, p1, p2, p3, r0_lo, r1_lo, r2_lo, r3_lo)
                            y_hi = _contract_four(p0, p1, p2, p3, r0_hi, r1_hi, r2_hi, r3_hi)
                            packed = _pack_bf16_pair(y_lo, y_hi)
                            yw_buf[chunk, wd] = packed
                            if const_expr(self.fuse_norm):
                                yb_lo = u32_as_f32(packed << Uint32(16))
                                yb_hi = u32_as_f32(packed & Uint32(0xFFFF0000))
                                local_sq_y += yb_lo * yb_lo + yb_hi * yb_hi
                    if const_expr(not self.fuse_norm):
                        _st_global_cs_v4_u32(
                            y_row_base + byte_off,
                            yw_buf[chunk, 0],
                            yw_buf[chunk, 1],
                            yw_buf[chunk, 2],
                            yw_buf[chunk, 3],
                        )
            if const_expr(self.fuse_norm):
                w_sq = _warp_allreduce_sum(local_sq_y)
                if lane == 0:
                    warp_partials[warp, 0] = w_sq
                cute.arch.sync_threads()
                if warp == 0:
                    sq = warp_partials[lane, 0] if lane < self.num_warps else Float32(0)
                    total_sq = _warp_allreduce_sum(sq)
                    if lane == 0:
                        warp_partials[0, 0] = cute.math.rsqrt(
                            total_sq / Float32(self.hidden) + Float32(self.norm_eps),
                            fastmath=True,
                        )
                cute.arch.sync_threads()
                inv_y = Float32(warp_partials[0, 0])
                norm_base = get_ptr_as_int64(norm, Int64(0))
                norm_aligned = (norm_base & Int64(15)) == Int64(0)
                for chunk in cutlass.range_constexpr(pack_iters):
                    pack = chunk * nthreads + tid
                    if pack < total_packs:
                        byte_off = Int64(pack) * Int64(16)
                        outw = cute.make_rmem_tensor((4,), Uint32)
                        if norm_aligned:
                            if const_expr(norm.element_type == cutlass.BFloat16):
                                ww = ld_global_v4_u32(norm_base + byte_off)
                                for wd in cutlass.range_constexpr(4):
                                    yw_word = yw_buf[chunk, wd]
                                    v0 = u32_as_f32(yw_word << Uint32(16))
                                    v1 = u32_as_f32(yw_word & Uint32(0xFFFF0000))
                                    w0 = u32_as_f32(ww[wd] << Uint32(16))
                                    w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                                    outw[wd] = _pack_bf16_pair(
                                        v0 * inv_y * w0,
                                        v1 * inv_y * w1,
                                    )
                            else:
                                wlo = ld_global_v4_u32(
                                    norm_base + Int64(pack) * Int64(32)
                                )
                                whi = ld_global_v4_u32(
                                    norm_base + Int64(pack) * Int64(32) + Int64(16)
                                )
                                ws = (
                                    u32_as_f32(wlo[0]),
                                    u32_as_f32(wlo[1]),
                                    u32_as_f32(wlo[2]),
                                    u32_as_f32(wlo[3]),
                                    u32_as_f32(whi[0]),
                                    u32_as_f32(whi[1]),
                                    u32_as_f32(whi[2]),
                                    u32_as_f32(whi[3]),
                                )
                                for wd in cutlass.range_constexpr(4):
                                    yw_word = yw_buf[chunk, wd]
                                    v0 = u32_as_f32(yw_word << Uint32(16))
                                    v1 = u32_as_f32(yw_word & Uint32(0xFFFF0000))
                                    outw[wd] = _pack_bf16_pair(
                                        v0 * inv_y * ws[wd * 2],
                                        v1 * inv_y * ws[wd * 2 + 1],
                                    )
                        else:
                            col_base = pack * 8
                            for wd in cutlass.range_constexpr(4):
                                yw_word = yw_buf[chunk, wd]
                                v0 = u32_as_f32(yw_word << Uint32(16))
                                v1 = u32_as_f32(yw_word & Uint32(0xFFFF0000))
                                w0 = Float32(norm[col_base + wd * 2])
                                w1 = Float32(norm[col_base + wd * 2 + 1])
                                outw[wd] = _pack_bf16_pair(
                                    v0 * inv_y * w0,
                                    v1 * inv_y * w1,
                                )
                        _st_global_cs_v4_u32(
                            y_row_base + byte_off, outw[0], outw[1], outw[2], outw[3]
                        )

        if const_expr(_FUSED_PDL):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@cache
def _partial(hidden, pre_only, tile_m, fuse_norm, k_splits, lagged):
    return _FusedPartial(
        hidden, pre_only, tile_m, fuse_norm, k_splits=k_splits, lagged=lagged
    )


@cache
def _finalize(
    hidden, rms_eps, hc_eps, norm_eps, sinkhorn_iters, fuse_norm, k_splits, lagged
):
    return _FusedFinalize(
        hidden,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        fuse_norm,
        k_splits=k_splits,
        lagged=lagged,
    )


def _compact_tensor(value):
    dtype = cutlass.BFloat16 if value.element_size() == 2 else cutlass.Float32
    if compile_only_launches_enabled() and hasattr(value, "fake_mode"):
        from cutlass.cute.runtime import make_fake_tensor

        return make_fake_tensor(
            dtype,
            (cute.sym_int(32), *value.shape[1:]),
            tuple(value.stride()),
            assumed_align=4,
        )
    from cutlass.cute.runtime import from_dlpack

    tensor = from_dlpack(value.detach(), assumed_align=4)
    tensor = tensor.mark_compact_shape_dynamic(
        mode=0, stride_order=tuple(range(value.ndim))
    )
    tensor.element_type = dtype
    return tensor


def _launch(kernel, family, operands, *, _prepared, constants):
    args = tuple(_compact_tensor(value) for value in operands.values())
    args += (Int32(next(iter(operands.values())).shape[0]), current_cuda_stream())
    if _prepared is not None:
        return run_compiled(_prepared, args)
    key = tuple(
        tensor_key(
            name,
            value,
            dims=(DimKey.dynamic(),) + tuple(DimKey.exact(d) for d in value.shape[1:]),
        )
        for name, value in operands.items()
    ) + tuple(constants)
    return _compile_mhc_entry(
        kernel,
        compile_spec=KernelCompileSpec.from_key(family, 19, key),
        compile_args=args,
        runtime_args=args,
    )


def partial(
    *,
    residual,
    fn,
    partials,
    out,
    pre_mix=None,
    y=None,
    pre_only=False,
    tile_m=16,
    k_splits=None,
    fuse_norm=True,
    lagged=True,
    x=None,
    prev_post=None,
    prev_comb=None,
    fn_bf16=None,
    norm_weight=None,
    _prepared=None,
):
    resolved_splits = residual.shape[-1] // 32 if k_splits is None else int(k_splits)
    # Unused tensors in pre_only or non-lagged modes are bound to valid
    # same-dtype placeholders and guarded by const_expr so they are never read.
    dummy_mix = pre_mix if pre_mix is not None else (partials if pre_only else prev_post)
    dummy_y = y if y is not None else out
    operands = dict(
        x=residual if pre_only else x,
        residual=residual,
        post=dummy_mix if pre_only else prev_post,
        comb=dummy_mix if pre_only else prev_comb,
        fn=fn,
        incoming=dummy_mix,
        out=out,
        y=dummy_y,
        partials=partials,
    )
    return _launch(
        _partial(
            residual.shape[-1],
            pre_only,
            tile_m,
            fuse_norm,
            resolved_splits,
            lagged,
        ),
        "norm.mhc.fused_tf32_partial",
        operands,
        _prepared=_prepared,
        constants=(
            ("pre_only", pre_only),
            ("tile_m", tile_m),
            ("k_splits", resolved_splits),
            ("fuse_norm", fuse_norm),
            ("lagged", lagged),
            ("lagged_bfly32_v3", int(bool(lagged))),
            ("pdl", int(_FUSED_PDL)),
        ),
    )


def finalize(
    *,
    residual,
    partials,
    scale,
    bias,
    y,
    post,
    comb,
    norm_weight,
    pre_mix=None,
    pre_out=None,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    k_splits=None,
    fuse_norm=True,
    lagged=True,
    _prepared=None,
):
    resolved_splits = residual.shape[-1] // 32 if k_splits is None else int(k_splits)
    operands = dict(
        residual=residual,
        partials=partials,
        scale=scale,
        bias=bias,
        norm=norm_weight if fuse_norm else bias,
        y=y,
        pre=pre_out if pre_out is not None else post,
        post=post,
        comb=comb,
    )
    return _launch(
        _finalize(
            residual.shape[-1],
            rms_eps,
            hc_eps,
            norm_eps,
            sinkhorn_iters,
            fuse_norm,
            resolved_splits,
            lagged,
        ),
        "norm.mhc.fused_tf32_finalize",
        operands,
        _prepared=_prepared,
        constants=(
            ("rms_eps", rms_eps),
            ("hc_eps", hc_eps),
            ("norm_eps", norm_eps),
            ("sinkhorn_iters", sinkhorn_iters),
            ("k_splits", resolved_splits),
            ("fuse_norm", fuse_norm),
            ("lagged", lagged),
            ("lagged_bfly32_v3", int(bool(lagged))),
            ("pdl", int(_FUSED_PDL)),
        ),
    )
