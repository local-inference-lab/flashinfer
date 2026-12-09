"""CuTe DSL kernel for vectorized multi-source residual mixing and RMSNorm."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T as _MLIR_T, dsl_user_op

from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_v4_f32,
    ld_global_nc_v4_u32_pure,
    st_global_v4_f32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reduction import warp_reduce


def _fadd(a, b):
    return a + b


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


@dsl_user_op
def _pack_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            _MLIR_T.i32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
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
def _unpack8(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    return (
        u32_as_f32(w0 << Uint32(16)),
        u32_as_f32(w0 & Uint32(0xFFFF0000)),
        u32_as_f32(w1 << Uint32(16)),
        u32_as_f32(w1 & Uint32(0xFFFF0000)),
        u32_as_f32(w2 << Uint32(16)),
        u32_as_f32(w2 & Uint32(0xFFFF0000)),
        u32_as_f32(w3 << Uint32(16)),
        u32_as_f32(w3 & Uint32(0xFFFF0000)),
    )


class VecResidualMixKernel:
    """Single-pass vectorized residual mix with one barrier for all source statistics.

    Requires 16-byte-aligned base pointers and outer byte strides for all BF16
    and FP32 operands. Callers must ensure ``output`` does not alias ``blocks``,
    ``last``, or ``addend``, because source reads use the read-only non-coherent
    cache path (``ld.global.nc``).
    """

    def __init__(
        self,
        d: int,
        s: int,
        has_addend: bool,
        normalize: bool,
        eps: float,
        norm_eps: float,
        output_fp32: bool = False,
    ):
        self.d = int(d)
        self.s = int(s)
        if self.d <= 0 or self.d % 256 != 0 or self.d > 8192:
            raise ValueError(
                f"hidden dimension d must be a positive multiple of 256 and <= 8192, got {self.d}"
            )
        if self.s < 1:
            raise ValueError(f"source count s must be >= 1, got {self.s}")
        self.n_threads = self.d // 8
        self.warps = self.n_threads // 32
        # Each source stores up to 32 warp sums for squared norm and 32 for query dot product.
        self.red_elems = max(self.s * 64, 64)
        self.has_addend = bool(has_addend)
        self.normalize = bool(normalize)
        self.eps = float(eps)
        self.norm_eps = float(norm_eps)
        self.output_fp32 = bool(output_fp32)

    def _smem_cls(self):
        red_elems = self.red_elems

        class Smem:
            pass

        Smem.__annotations__ = {
            "red": cute.struct.Align[cute.struct.MemRange[Float32, red_elems], 16],
        }
        return cute.struct(Smem)

    @cute.jit
    def __call__(
        self,
        blocks: cute.Pointer,
        last: cute.Pointer,
        addend: cute.Pointer,
        queries: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        block_stride: Int64,
        row_stride: Int64,
        last_stride: Int64,
        addend_stride: Int64,
        out_stride: Int64,
        out_row_stride: Int64,
        tokens: Int32,
        query_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(blocks),
            _flat(last),
            _flat(addend),
            _flat(queries),
            _flat(weight),
            _flat(output),
            block_stride,
            row_stride,
            last_stride,
            addend_stride,
            out_stride,
            out_row_stride,
        ).launch(
            grid=(tokens, query_rows, 1), block=(self.n_threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        blocks: cute.Tensor,
        last: cute.Tensor,
        addend: cute.Tensor,
        queries: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        block_stride: Int64,
        row_stride: Int64,
        last_stride: Int64,
        addend_stride: Int64,
        out_stride: Int64,
        out_row_stride: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        token, query, _ = cute.arch.block_idx()
        tid = Int32(tid)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        smem = cutlass.utils.SmemAllocator().allocate(self._smem_cls())
        red = smem.red.get_tensor(cute.make_layout((self.red_elems,)))

        col_b_bf16 = Int64(tid) * Int64(16)
        col_b_f32 = Int64(tid) * Int64(32)

        q_base = (
            get_ptr_as_int64(queries, Int64(0))
            + Int64(query) * Int64(self.d * 4)
            + col_b_f32
        )
        qs = (*ld_global_nc_v4_f32(q_base), *ld_global_nc_v4_f32(q_base + Int64(16)))
        b_base = get_ptr_as_int64(blocks, Int64(0))
        l_base = get_ptr_as_int64(last, Int64(0))
        a_base = get_ptr_as_int64(addend, Int64(0))

        S = self.s
        vals = cute.make_rmem_tensor((S, 8), Float32)
        for s in cutlass.range_constexpr(S):
            if cutlass.const_expr(s < S - 1):
                vs = _unpack8(
                    *ld_global_nc_v4_u32_pure(
                        b_base
                        + (Int64(s) * block_stride + Int64(token) * row_stride)
                        * Int64(2)
                        + col_b_bf16
                    )
                )
            else:
                vs = _unpack8(
                    *ld_global_nc_v4_u32_pure(
                        l_base + Int64(token) * last_stride * Int64(2) + col_b_bf16
                    )
                )
                if cutlass.const_expr(self.has_addend):
                    avs = _unpack8(
                        *ld_global_nc_v4_u32_pure(
                            a_base
                            + Int64(token) * addend_stride * Int64(2)
                            + col_b_bf16
                        )
                    )
                    vs = tuple(vs[i] + avs[i] for i in range(8))
            ss = Float32(0.0)
            dt = Float32(0.0)
            for i in cutlass.range_constexpr(8):
                vals[s, i] = vs[i]
                ss = ss + vs[i] * vs[i]
                dt = dt + qs[i] * vs[i]
            wss = warp_reduce(ss, _fadd)
            wdt = warp_reduce(dt, _fadd)
            if lane == Int32(0):
                red[Int32(s * 64) + warp] = wss
                red[Int32(s * 64 + 32) + warp] = wdt

        cute.arch.sync_threads()

        rstds = cute.make_rmem_tensor((S,), Float32)
        logits = cute.make_rmem_tensor((S,), Float32)
        for s in cutlass.range_constexpr(S):
            tss = Float32(0.0)
            tdt = Float32(0.0)
            for w in cutlass.range_constexpr(self.warps):
                tss = tss + red[Int32(s * 64 + w)]
                tdt = tdt + red[Int32(s * 64 + 32 + w)]
            rstd = cute.math.rsqrt(tss * Float32(1.0 / self.d) + Float32(self.eps))
            rstds[s] = rstd
            logits[s] = tdt * rstd

        peak = logits[0]
        for s in cutlass.range_constexpr(1, S):
            peak = cutlass.max(peak, logits[s])
        probs = cute.make_rmem_tensor((S,), Float32)
        tot_p = Float32(0.0)
        for s in cutlass.range_constexpr(S):
            ep = cute.math.exp(logits[s] - peak)
            probs[s] = ep
            tot_p = tot_p + ep
        inv_sum = Float32(1.0) / tot_p
        if cutlass.const_expr(self.normalize):
            for s in cutlass.range_constexpr(S):
                probs[s] = probs[s] * rstds[s]

        acc = cute.make_rmem_tensor((8,), Float32)
        acc_ss = Float32(0.0)
        for i in cutlass.range_constexpr(8):
            a = Float32(0.0)
            for s in cutlass.range_constexpr(S):
                a = a + probs[s] * vals[s, i]
            a = a * inv_sum
            acc[i] = a
            if cutlass.const_expr(not self.output_fp32):
                acc_ss = acc_ss + a * a

        if cutlass.const_expr(self.output_fp32):
            o_addr = (
                get_ptr_as_int64(output, Int64(0))
                + (Int64(query) * out_stride + Int64(token) * out_row_stride) * Int64(4)
                + col_b_f32
            )
            st_global_v4_f32(o_addr, acc[0], acc[1], acc[2], acc[3])
            st_global_v4_f32(o_addr + Int64(16), acc[4], acc[5], acc[6], acc[7])
        else:
            wass = warp_reduce(acc_ss, _fadd)
            cute.arch.sync_threads()
            if lane == Int32(0):
                red[warp] = wass
            cute.arch.sync_threads()
            tass = Float32(0.0)
            for w in cutlass.range_constexpr(self.warps):
                tass = tass + red[Int32(w)]
            scale = cute.math.rsqrt(tass / Float32(self.d) + Float32(self.norm_eps))

            wt_base = (
                get_ptr_as_int64(weight, Int64(0))
                + Int64(query) * Int64(self.d * 4)
                + col_b_f32
            )
            wt = (
                *ld_global_nc_v4_f32(wt_base),
                *ld_global_nc_v4_f32(wt_base + Int64(16)),
            )
            o_addr = (
                get_ptr_as_int64(output, Int64(0))
                + (Int64(query) * out_stride + Int64(token) * out_row_stride) * Int64(2)
                + col_b_bf16
            )
            st_global_v4_u32(
                o_addr,
                _pack_bf16x2(acc[0] * scale * wt[0], acc[1] * scale * wt[1]),
                _pack_bf16x2(acc[2] * scale * wt[2], acc[3] * scale * wt[3]),
                _pack_bf16x2(acc[4] * scale * wt[4], acc[5] * scale * wt[5]),
                _pack_bf16x2(acc[6] * scale * wt[6], acc[7] * scale * wt[7]),
            )
