"""CuTeDSL multi-stream normalization and residual-injection kernels."""

from __future__ import annotations

from collections.abc import Callable
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as compile_cute
from b12x._lib.compiler import run_compiled
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.reduction import block_reduce, warp_reduce
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import ld_global_v4_u32, st_global_v4_u32, u32_as_f32
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x._lib.program_cache import register_program_cache

_THREADS = 256
_WARPS = _THREADS // 32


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
    """Single-instruction 16-byte-aligned streaming (.cs / evict-first) 128-bit global store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


_LOCK = RLock()
_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_WARMED: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_CACHE, mirrors=(_WARMED,), lock=_LOCK)
_POINTER_DTYPES = {
    torch.bfloat16: BFloat16,
    torch.float32: Float32,
    torch.bool: Boolean,
}


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


@cute.jit
def _sigmoid(value: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + cute.math.exp(-value, fastmath=True))


@cute.jit
def _block_sum(value: Float32, reduction: cute.Tensor) -> Float32:
    return block_reduce(
        warp_reduce(value, _add),
        _add,
        reduction,
        Float32(0.0),
    )


@dsl_user_op
def _float_bits(value: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.bitcast(T.i32(), Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


class _GroupedRmsNorm:
    _PACK_ELEMENTS = 8

    def __init__(
        self,
        streams: int,
        hidden_size: int,
        zero_centered: bool = True,
        fp32_weight: bool = False,
    ) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.fp32_weight = bool(fp32_weight)
        self.vectorized = (self.hidden_size % self._PACK_ELEMENTS) == 0
        self.packs = self.hidden_size // self._PACK_ELEMENTS
        if self.vectorized:
            self.threads = (
                64 if self.packs <= 64 else 128 if self.packs <= 160 else _THREADS
            )
            self.warps = self.threads // 32
            self.pack_items = (self.packs + self.threads - 1) // self.threads
            self.items = (self.hidden_size + self.threads - 1) // self.threads
        else:
            self.threads = _THREADS
            self.warps = _WARPS
            self.pack_items = 0
            self.items = (self.hidden_size + _THREADS - 1) // _THREADS
        self.zero_centered = bool(zero_centered)

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
        rows: Int32,
        state_row_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(state, weight, output, eps, state_row_stride).launch(
            grid=(rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
        state_row_stride: Int64,
    ) -> None:
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        row_i = Int64(row)
        thread_i = Int32(thread)
        base = row_i * Int64(self.hidden_size)
        weight_base = Int64(Int32(row) % Int32(self.streams)) * Int64(self.hidden_size)
        source_base = (row_i // Int64(self.streams)) * state_row_stride + weight_base

        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, self.warps)),
            byte_alignment=16,
        )

        if cutlass.const_expr(self.vectorized):
            state_addr = Int64(state.toint())
            weight_addr = Int64(weight.toint())
            output_addr = Int64(output.toint())
            aligned = (
                ((state_addr | weight_addr | output_addr) & Int64(15)) == Int64(0)
            ) and ((state_row_stride & Int64(7)) == Int64(0))
            if aligned:
                src_row_bytes = state_addr + source_base * Int64(2)
                wt_elem_bytes = 4 if self.fp32_weight else 2
                wt_row_bytes = weight_addr + weight_base * Int64(wt_elem_bytes)
                out_row_bytes = output_addr + base * Int64(2)
                v_vals = cute.make_rmem_tensor(
                    (self.pack_items, self._PACK_ELEMENTS), Float32
                )
                square_sum = Float32(0.0)
                for item in cutlass.range_constexpr(self.pack_items):
                    pack = thread_i + Int32(item * self.threads)
                    if pack < Int32(self.packs):
                        words = ld_global_v4_u32(
                            src_row_bytes + pack.to(Int64) * Int64(16)
                        )
                        for word in cutlass.range_constexpr(4):
                            lo, hi = bfloat2_to_float2_scaled(words[word], Float32(1.0))
                            v_vals[item, word * 2] = lo
                            v_vals[item, word * 2 + 1] = hi
                            square_sum += lo * lo + hi * hi
                total = _block_sum(square_sum, reduction)
                scale = cute.math.rsqrt(
                    total / Float32(self.hidden_size) + eps,
                    fastmath=True,
                )
                for item in cutlass.range_constexpr(self.pack_items):
                    pack = thread_i + Int32(item * self.threads)
                    if pack < Int32(self.packs):
                        byte_off = pack.to(Int64) * Int64(16)
                        out_words = cute.make_rmem_tensor((4,), Uint32)
                        if cutlass.const_expr(self.fp32_weight):
                            w_off = pack.to(Int64) * Int64(32)
                            w_lo = ld_global_v4_u32(wt_row_bytes + w_off)
                            w_hi = ld_global_v4_u32(wt_row_bytes + w_off + Int64(16))
                            ws = (
                                u32_as_f32(w_lo[0]),
                                u32_as_f32(w_lo[1]),
                                u32_as_f32(w_lo[2]),
                                u32_as_f32(w_lo[3]),
                                u32_as_f32(w_hi[0]),
                                u32_as_f32(w_hi[1]),
                                u32_as_f32(w_hi[2]),
                                u32_as_f32(w_hi[3]),
                            )
                            for word in cutlass.range_constexpr(4):
                                gain_lo = ws[word * 2]
                                gain_hi = ws[word * 2 + 1]
                                if cutlass.const_expr(self.zero_centered):
                                    gain_lo += Float32(1.0)
                                    gain_hi += Float32(1.0)
                                out_words[word] = pack_f32x2_to_bfloat2(
                                    v_vals[item, word * 2] * scale * gain_lo,
                                    v_vals[item, word * 2 + 1] * scale * gain_hi,
                                )
                        else:
                            w_words = ld_global_v4_u32(wt_row_bytes + byte_off)
                            for word in cutlass.range_constexpr(4):
                                w_lo, w_hi = bfloat2_to_float2_scaled(
                                    w_words[word], Float32(1.0)
                                )
                                if cutlass.const_expr(self.zero_centered):
                                    w_lo += Float32(1.0)
                                    w_hi += Float32(1.0)
                                out_words[word] = pack_f32x2_to_bfloat2(
                                    v_vals[item, word * 2] * scale * w_lo,
                                    v_vals[item, word * 2 + 1] * scale * w_hi,
                                )
                        st_global_v4_u32(
                            out_row_bytes + byte_off,
                            out_words[0],
                            out_words[1],
                            out_words[2],
                            out_words[3],
                        )
            else:
                values = cute.make_rmem_tensor((self.items,), Float32)
                square_sum = Float32(0.0)
                for item in cutlass.range_constexpr(self.items):
                    column = thread_i + Int32(item * self.threads)
                    value = Float32(0.0)
                    if column < Int32(self.hidden_size):
                        value = Float32(state[source_base + column.to(Int64)])
                    values[item] = value
                    square_sum += value * value

                total = _block_sum(square_sum, reduction)
                scale = cute.math.rsqrt(
                    total / Float32(self.hidden_size) + eps,
                    fastmath=True,
                )
                for item in cutlass.range_constexpr(self.items):
                    column = thread_i + Int32(item * self.threads)
                    if column < Int32(self.hidden_size):
                        learned = Float32(weight[weight_base + column.to(Int64)])
                        output[base + column.to(Int64)] = BFloat16(
                            values[item]
                            * scale
                            * (Float32(1.0 if self.zero_centered else 0.0) + learned)
                        )
        else:
            values = cute.make_rmem_tensor((self.items,), Float32)
            square_sum = Float32(0.0)
            for item in cutlass.range_constexpr(self.items):
                column = thread_i + Int32(item * self.threads)
                value = Float32(0.0)
                if column < Int32(self.hidden_size):
                    value = Float32(state[source_base + column.to(Int64)])
                values[item] = value
                square_sum += value * value

            total = _block_sum(square_sum, reduction)
            scale = cute.math.rsqrt(
                total / Float32(self.hidden_size) + eps,
                fastmath=True,
            )
            for item in cutlass.range_constexpr(self.items):
                column = thread_i + Int32(item * self.threads)
                if column < Int32(self.hidden_size):
                    learned = Float32(weight[weight_base + column.to(Int64)])
                    output[base + column.to(Int64)] = BFloat16(
                        values[item]
                        * scale
                        * (Float32(1.0 if self.zero_centered else 0.0) + learned)
                    )


class _EngramMix:
    """Per-stream normalized-dot gate over the existing multi-stream residual."""

    def __init__(self, streams: int, hidden_size: int, has_mask: bool) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.has_mask = bool(has_mask)
        self.items = (self.hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        projected_kv: cute.Pointer,
        norm_weights: cute.Pointer,
        token_mask: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(state, projected_kv, norm_weights, token_mask, output, eps).launch(
            grid=(rows * Int32(self.streams), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        projected_kv: cute.Pointer,
        norm_weights: cute.Pointer,
        token_mask: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
    ) -> None:
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        token = Int64(row) // Int64(self.streams)
        stream_id = Int64(row) % Int64(self.streams)
        base = Int64(row) * Int64(self.hidden_size)
        key_base = token * Int64(
            (self.streams + 1) * self.hidden_size
        ) + stream_id * Int64(self.hidden_size)
        value_base = token * Int64((self.streams + 1) * self.hidden_size) + Int64(
            self.streams * self.hidden_size
        )
        weight_base = stream_id * Int64(self.hidden_size)
        values = cute.make_rmem_tensor((self.items,), Float32)
        h_square = Float32(0.0)
        k_square = Float32(0.0)
        product = Float32(0.0)
        for item in cutlass.range_constexpr(self.items):
            column = Int32(thread) + Int32(item * _THREADS)
            h = Float32(0.0)
            k = Float32(0.0)
            w = Float32(0.0)
            if column < Int32(self.hidden_size):
                offset = column.to(Int64)
                h = Float32(state[base + offset])
                k = Float32(projected_kv[key_base + offset])
                w = Float32(norm_weights[weight_base + offset])
            values[item] = h
            h_square += h * h
            k_square += k * k
            product += (h * w) * k

        allocator = cutlass.utils.SmemAllocator()
        h_reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((1, _WARPS)), byte_alignment=16
        )
        k_reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((1, _WARPS)), byte_alignment=16
        )
        dot_reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((1, _WARPS)), byte_alignment=16
        )
        gate_storage = allocator.allocate_tensor(
            Float32, cute.make_layout((1,)), byte_alignment=4
        )
        h_total = _block_sum(h_square, h_reduction)
        k_total = _block_sum(k_square, k_reduction)
        dot_total = _block_sum(product, dot_reduction)
        if Int32(thread) == Int32(0):
            rstd = cute.math.rsqrt(
                h_total / Float32(self.hidden_size) + eps, fastmath=True
            ) * cute.math.rsqrt(
                k_total / Float32(self.hidden_size) + eps, fastmath=True
            )
            dot = dot_total * rstd * Float32(self.hidden_size**-0.5)
            magnitude = cute.math.sqrt(
                fmax_f32(fabs_f32(dot), Float32(1.0e-6)), fastmath=True
            )
            # copysign, not sign(dot): +0 must yield sigmoid(+sqrt(1e-6)).
            signed = u32_as_f32(
                (_float_bits(magnitude) & Uint32(0x7FFFFFFF))
                | (_float_bits(dot) & Uint32(0x80000000))
            )
            gate = _sigmoid(signed)
            if cutlass.const_expr(self.has_mask):
                if not token_mask[token]:
                    gate = Float32(0.0)
            gate_storage[0] = gate
        cute.arch.sync_threads()
        gate = Float32(gate_storage[0])
        for item in cutlass.range_constexpr(self.items):
            column = Int32(thread) + Int32(item * _THREADS)
            if column < Int32(self.hidden_size):
                offset = column.to(Int64)
                value = Float32(projected_kv[value_base + offset])
                output[base + offset] = BFloat16(values[item] + gate * value)


class _EngramMixBlocks4:
    """Native CuTe 4-block Engram mix reading ``(b0, b1, b2, b3)`` directly (PF28-3).

    Eliminates intermediate concatenation copies and Triton's double read of
    ``state``. Vectorized 128-bit loads/stores cache ``state`` in compact
    BF16x2 ``Uint32`` registers (12 regs for H=5120 -> 0 B stack!).
    """

    _PACK_ELEMENTS = 8

    def __init__(
        self,
        streams: int,
        hidden_size: int,
        block_out: int,
        has_mask: bool,
        vectorized: bool = True,
    ) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.block_out = int(block_out)
        if 4 * self.block_out != (self.streams + 1) * self.hidden_size:
            raise ValueError(
                f"4 * block_out ({4 * self.block_out}) must equal "
                f"(streams + 1) * hidden_size ({(self.streams + 1) * self.hidden_size})"
            )
        self.has_mask = bool(has_mask)
        self.vectorized = (
            bool(vectorized)
            and (self.hidden_size % self._PACK_ELEMENTS == 0)
            and (self.block_out % self._PACK_ELEMENTS == 0)
        )
        self.packs = self.hidden_size // self._PACK_ELEMENTS
        self.block_packs = self.block_out // self._PACK_ELEMENTS
        self.pack_items = (self.packs + _THREADS - 1) // _THREADS
        self.items = (self.hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        b0: cute.Pointer,
        b1: cute.Pointer,
        b2: cute.Pointer,
        b3: cute.Pointer,
        norm_weights: cute.Pointer,
        token_mask: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            state, b0, b1, b2, b3, norm_weights, token_mask, output, eps
        ).launch(
            grid=(rows * Int32(self.streams), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        b0: cute.Pointer,
        b1: cute.Pointer,
        b2: cute.Pointer,
        b3: cute.Pointer,
        norm_weights: cute.Pointer,
        token_mask: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
    ) -> None:
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        token = Int64(row) // Int64(self.streams)
        stream_id = Int64(row) % Int64(self.streams)

        allocator = cutlass.utils.SmemAllocator()
        h_reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((1, _WARPS)), byte_alignment=16
        )
        k_reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((1, _WARPS)), byte_alignment=16
        )
        dot_reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((1, _WARPS)), byte_alignment=16
        )
        gate_storage = allocator.allocate_tensor(
            Float32, cute.make_layout((1,)), byte_alignment=4
        )

        if cutlass.const_expr(self.vectorized):
            state_addr = Int64(state.toint())
            b0_addr = Int64(b0.toint())
            b1_addr = Int64(b1.toint())
            b2_addr = Int64(b2.toint())
            b3_addr = Int64(b3.toint())
            weight_addr = Int64(norm_weights.toint())
            output_addr = Int64(output.toint())

            state_row_bytes = state_addr + Int64(row) * Int64(self.hidden_size * 2)
            out_row_bytes = output_addr + Int64(row) * Int64(self.hidden_size * 2)
            weight_row_bytes = weight_addr + stream_id * Int64(self.hidden_size * 4)
            blk_row_bytes = token * Int64(self.block_out * 2)

            h_words = cute.make_rmem_tensor((self.pack_items, 4), Uint32)
            h_square = Float32(0.0)
            k_square = Float32(0.0)
            product = Float32(0.0)

            for item in cutlass.range_constexpr(self.pack_items):
                pack = Int32(thread) + Int32(item * _THREADS)
                if pack < Int32(self.packs):
                    p64 = pack.to(Int64)
                    hw = ld_global_v4_u32(state_row_bytes + p64 * Int64(16))
                    h_words[item, 0] = hw[0]
                    h_words[item, 1] = hw[1]
                    h_words[item, 2] = hw[2]
                    h_words[item, 3] = hw[3]

                    g_pack = stream_id * Int64(self.packs) + p64
                    blk_id = g_pack // Int64(self.block_packs)
                    blk_pack = g_pack - blk_id * Int64(self.block_packs)
                    k_ptr = b0_addr
                    if blk_id == Int64(1):
                        k_ptr = b1_addr
                    elif blk_id == Int64(2):
                        k_ptr = b2_addr
                    elif blk_id >= Int64(3):
                        k_ptr = b3_addr
                    kw = ld_global_v4_u32(k_ptr + blk_row_bytes + blk_pack * Int64(16))
                    w_lo = ld_global_v4_u32(weight_row_bytes + p64 * Int64(32))
                    w_hi = ld_global_v4_u32(
                        weight_row_bytes + p64 * Int64(32) + Int64(16)
                    )
                    for wd in cutlass.range_constexpr(4):
                        h0, h1 = bfloat2_to_float2_scaled(hw[wd], Float32(1.0))
                        k0, k1 = bfloat2_to_float2_scaled(kw[wd], Float32(1.0))
                        if cutlass.const_expr(wd < 2):
                            w0 = u32_as_f32(w_lo[wd * 2])
                            w1 = u32_as_f32(w_lo[wd * 2 + 1])
                        else:
                            w0 = u32_as_f32(w_hi[(wd - 2) * 2])
                            w1 = u32_as_f32(w_hi[(wd - 2) * 2 + 1])
                        h_square += h0 * h0 + h1 * h1
                        k_square += k0 * k0 + k1 * k1
                        product += (h0 * w0) * k0 + (h1 * w1) * k1

            h_total = _block_sum(h_square, h_reduction)
            k_total = _block_sum(k_square, k_reduction)
            dot_total = _block_sum(product, dot_reduction)
            if Int32(thread) == Int32(0):
                rstd = cute.math.rsqrt(
                    h_total / Float32(self.hidden_size) + eps, fastmath=True
                ) * cute.math.rsqrt(
                    k_total / Float32(self.hidden_size) + eps, fastmath=True
                )
                dot = dot_total * rstd * Float32(self.hidden_size**-0.5)
                magnitude = cute.math.sqrt(
                    fmax_f32(fabs_f32(dot), Float32(1.0e-6)), fastmath=True
                )
                signed = u32_as_f32(
                    (_float_bits(magnitude) & Uint32(0x7FFFFFFF))
                    | (_float_bits(dot) & Uint32(0x80000000))
                )
                gate = _sigmoid(signed)
                if cutlass.const_expr(self.has_mask):
                    if not token_mask[token]:
                        gate = Float32(0.0)
                gate_storage[0] = gate
            cute.arch.sync_threads()
            gate = Float32(gate_storage[0])

            for item in cutlass.range_constexpr(self.pack_items):
                pack = Int32(thread) + Int32(item * _THREADS)
                if pack < Int32(self.packs):
                    p64 = pack.to(Int64)
                    v_pack = Int64(self.streams * self.packs) + p64
                    v_blk_id = v_pack // Int64(self.block_packs)
                    v_blk_pack = v_pack - v_blk_id * Int64(self.block_packs)
                    v_ptr = b0_addr
                    if v_blk_id == Int64(1):
                        v_ptr = b1_addr
                    elif v_blk_id == Int64(2):
                        v_ptr = b2_addr
                    elif v_blk_id >= Int64(3):
                        v_ptr = b3_addr
                    vw = ld_global_v4_u32(
                        v_ptr + blk_row_bytes + v_blk_pack * Int64(16)
                    )
                    h0_0, h0_1 = bfloat2_to_float2_scaled(
                        h_words[item, 0], Float32(1.0)
                    )
                    v0_0, v0_1 = bfloat2_to_float2_scaled(vw[0], Float32(1.0))
                    o0 = pack_f32x2_to_bfloat2(h0_0 + gate * v0_0, h0_1 + gate * v0_1)
                    h1_0, h1_1 = bfloat2_to_float2_scaled(
                        h_words[item, 1], Float32(1.0)
                    )
                    v1_0, v1_1 = bfloat2_to_float2_scaled(vw[1], Float32(1.0))
                    o1 = pack_f32x2_to_bfloat2(h1_0 + gate * v1_0, h1_1 + gate * v1_1)
                    h2_0, h2_1 = bfloat2_to_float2_scaled(
                        h_words[item, 2], Float32(1.0)
                    )
                    v2_0, v2_1 = bfloat2_to_float2_scaled(vw[2], Float32(1.0))
                    o2 = pack_f32x2_to_bfloat2(h2_0 + gate * v2_0, h2_1 + gate * v2_1)
                    h3_0, h3_1 = bfloat2_to_float2_scaled(
                        h_words[item, 3], Float32(1.0)
                    )
                    v3_0, v3_1 = bfloat2_to_float2_scaled(vw[3], Float32(1.0))
                    o3 = pack_f32x2_to_bfloat2(h3_0 + gate * v3_0, h3_1 + gate * v3_1)
                    st_global_v4_u32(out_row_bytes + p64 * Int64(16), o0, o1, o2, o3)
        else:
            base = Int64(row) * Int64(self.hidden_size)
            weight_base = stream_id * Int64(self.hidden_size)
            blk_row_base = token * Int64(self.block_out)
            values = cute.make_rmem_tensor((self.items,), Float32)
            h_square = Float32(0.0)
            k_square = Float32(0.0)
            product = Float32(0.0)
            for item in cutlass.range_constexpr(self.items):
                column = Int32(thread) + Int32(item * _THREADS)
                h = Float32(0.0)
                k = Float32(0.0)
                w = Float32(0.0)
                if column < Int32(self.hidden_size):
                    offset = column.to(Int64)
                    h = Float32(state[base + offset])
                    w = Float32(norm_weights[weight_base + offset])
                    gcol = stream_id * Int64(self.hidden_size) + offset
                    blk_id = gcol // Int64(self.block_out)
                    blk_col = gcol - blk_id * Int64(self.block_out)
                    if blk_id == Int64(0):
                        k = Float32(b0[blk_row_base + blk_col])
                    elif blk_id == Int64(1):
                        k = Float32(b1[blk_row_base + blk_col])
                    elif blk_id == Int64(2):
                        k = Float32(b2[blk_row_base + blk_col])
                    else:
                        k = Float32(b3[blk_row_base + blk_col])
                values[item] = h
                h_square += h * h
                k_square += k * k
                product += (h * w) * k

            h_total = _block_sum(h_square, h_reduction)
            k_total = _block_sum(k_square, k_reduction)
            dot_total = _block_sum(product, dot_reduction)
            if Int32(thread) == Int32(0):
                rstd = cute.math.rsqrt(
                    h_total / Float32(self.hidden_size) + eps, fastmath=True
                ) * cute.math.rsqrt(
                    k_total / Float32(self.hidden_size) + eps, fastmath=True
                )
                dot = dot_total * rstd * Float32(self.hidden_size**-0.5)
                magnitude = cute.math.sqrt(
                    fmax_f32(fabs_f32(dot), Float32(1.0e-6)), fastmath=True
                )
                signed = u32_as_f32(
                    (_float_bits(magnitude) & Uint32(0x7FFFFFFF))
                    | (_float_bits(dot) & Uint32(0x80000000))
                )
                gate = _sigmoid(signed)
                if cutlass.const_expr(self.has_mask):
                    if not token_mask[token]:
                        gate = Float32(0.0)
                gate_storage[0] = gate
            cute.arch.sync_threads()
            gate = Float32(gate_storage[0])

            for item in cutlass.range_constexpr(self.items):
                column = Int32(thread) + Int32(item * _THREADS)
                if column < Int32(self.hidden_size):
                    offset = column.to(Int64)
                    v_gcol = Int64(self.streams * self.hidden_size) + offset
                    v_blk_id = v_gcol // Int64(self.block_out)
                    v_blk_col = v_gcol - v_blk_id * Int64(self.block_out)
                    value = Float32(0.0)
                    if v_blk_id == Int64(0):
                        value = Float32(b0[blk_row_base + v_blk_col])
                    elif v_blk_id == Int64(1):
                        value = Float32(b1[blk_row_base + v_blk_col])
                    elif v_blk_id == Int64(2):
                        value = Float32(b2[blk_row_base + v_blk_col])
                    else:
                        value = Float32(b3[blk_row_base + v_blk_col])
                    output[base + offset] = BFloat16(values[item] + gate * value)


class _FusedPostEngramMixBlocks4:
    """Prefill-only fused ``MHCPost + EngramMixBlocks4`` CuTeDSL kernel (Wave 30.8 PF30.8-4C).

    One CTA per token processes all 4 residual streams simultaneously:
      1. Computes ``h_bf16[t, s, c] = BF16(prev_post[t, s] * x[t, c]
            + sum_{k=0..3} prev_comb[t, k, s] * prev_res[t, k, c])``
         (bit-identical to ``MHCPost`` before Engram mixing), caching ``h_bf16`` in
         4 separate constexpr-indexed ``rmem_tensor((pack_items, 4), Uint32)`` arrays
         (48 regs for H=5120 -> 0 B CUDA stack).
      2. Streams ``K_0..K_3`` from ``(b0, b1, b2, b3)`` and ``norm_weights`` to
         accumulate all 12 RMSNorm/dot partials, reducing all 12 in 2 barriers
         (400 B SMEM) with threads 0..3 computing all 4 stream gates in parallel.
      3. Reads the shared value vector ``V`` ONCE per pack (eliminating 3/4 redundant
         ``V`` reads vs 4-CTA-per-token ``_EngramMixBlocks4``) and writes all 4
         mixed output streams. Safe even when ``output`` aliases ``prev_res`` because
         Pass 1 completes all reads of ``prev_res[token]`` before Barrier #1.

    Strictly prefill-only; decode ``_EngramMixBlocks4`` is untouched.
    """

    _PACK_ELEMENTS = 8
    _STREAMS = 4

    def __init__(
        self,
        hidden_size: int,
        block_out: int,
        has_mask: bool,
        vectorized: bool = True,
        streams: int = 4,
        threads: int = _THREADS,
        cs_store: bool = False,
    ) -> None:
        self.streams = int(streams)
        if self.streams != self._STREAMS:
            raise ValueError(
                f"_FusedPostEngramMixBlocks4 requires streams={self._STREAMS}, got {self.streams}"
            )
        self.threads = int(threads)
        if self.threads <= 0 or self.threads % 32 != 0:
            raise ValueError(
                f"_FusedPostEngramMixBlocks4 threads must be a positive multiple of 32, got {self.threads}"
            )
        self.warps = self.threads // 32
        self.cs_store = bool(cs_store)
        self.hidden_size = int(hidden_size)
        self.block_out = int(block_out)
        if 4 * self.block_out != (self.streams + 1) * self.hidden_size:
            raise ValueError(
                f"4 * block_out ({4 * self.block_out}) must equal "
                f"(streams + 1) * hidden_size ({(self.streams + 1) * self.hidden_size})"
            )
        self.has_mask = bool(has_mask)
        self.vectorized = (
            bool(vectorized)
            and (self.hidden_size % self._PACK_ELEMENTS == 0)
            and (self.block_out % self._PACK_ELEMENTS == 0)
        )
        self.packs = self.hidden_size // self._PACK_ELEMENTS
        self.block_packs = self.block_out // self._PACK_ELEMENTS
        self.pack_items = (self.packs + self.threads - 1) // self.threads
        self.items = (self.hidden_size + self.threads - 1) // self.threads

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        prev_res: cute.Pointer,
        prev_post: cute.Pointer,
        prev_comb: cute.Pointer,
        b0: cute.Pointer,
        b1: cute.Pointer,
        b2: cute.Pointer,
        b3: cute.Pointer,
        norm_weights: cute.Pointer,
        token_mask: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            x,
            prev_res,
            prev_post,
            prev_comb,
            b0,
            b1,
            b2,
            b3,
            norm_weights,
            token_mask,
            output,
            eps,
        ).launch(
            grid=(rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        prev_res: cute.Pointer,
        prev_post: cute.Pointer,
        prev_comb: cute.Pointer,
        b0: cute.Pointer,
        b1: cute.Pointer,
        b2: cute.Pointer,
        b3: cute.Pointer,
        norm_weights: cute.Pointer,
        token_mask: cute.Pointer,
        output: cute.Pointer,
        eps: Float32,
    ) -> None:
        token_i, _, _ = cute.arch.block_idx()
        thread_i, _, _ = cute.arch.thread_idx()
        token = Int64(token_i)
        thread = Int32(thread_i)
        lane = Int32(cute.arch.lane_idx())
        warp = Int32(cute.arch.warp_idx())

        allocator = cutlass.utils.SmemAllocator()
        red_smem = allocator.allocate_tensor(
            Float32, cute.make_layout((12, self.warps)), byte_alignment=16
        )
        gate_storage = allocator.allocate_tensor(
            Float32, cute.make_layout((4,)), byte_alignment=16
        )

        # Load per-token post (4) and comb (4x4, layout [src_k, dst_s]) scalars once per CTA.
        post_base = token * Int64(4)
        p0 = Float32(prev_post[post_base + Int64(0)])
        p1 = Float32(prev_post[post_base + Int64(1)])
        p2 = Float32(prev_post[post_base + Int64(2)])
        p3 = Float32(prev_post[post_base + Int64(3)])

        comb_base = token * Int64(16)
        c00 = Float32(prev_comb[comb_base + Int64(0)])
        c01 = Float32(prev_comb[comb_base + Int64(1)])
        c02 = Float32(prev_comb[comb_base + Int64(2)])
        c03 = Float32(prev_comb[comb_base + Int64(3)])
        c10 = Float32(prev_comb[comb_base + Int64(4)])
        c11 = Float32(prev_comb[comb_base + Int64(5)])
        c12 = Float32(prev_comb[comb_base + Int64(6)])
        c13 = Float32(prev_comb[comb_base + Int64(7)])
        c20 = Float32(prev_comb[comb_base + Int64(8)])
        c21 = Float32(prev_comb[comb_base + Int64(9)])
        c22 = Float32(prev_comb[comb_base + Int64(10)])
        c23 = Float32(prev_comb[comb_base + Int64(11)])
        c30 = Float32(prev_comb[comb_base + Int64(12)])
        c31 = Float32(prev_comb[comb_base + Int64(13)])
        c32 = Float32(prev_comb[comb_base + Int64(14)])
        c33 = Float32(prev_comb[comb_base + Int64(15)])

        h_sq0 = Float32(0.0)
        h_sq1 = Float32(0.0)
        h_sq2 = Float32(0.0)
        h_sq3 = Float32(0.0)
        k_sq0 = Float32(0.0)
        k_sq1 = Float32(0.0)
        k_sq2 = Float32(0.0)
        k_sq3 = Float32(0.0)
        dot0 = Float32(0.0)
        dot1 = Float32(0.0)
        dot2 = Float32(0.0)
        dot3 = Float32(0.0)

        if cutlass.const_expr(self.vectorized):
            x_addr = Int64(x.toint())
            res_addr = Int64(prev_res.toint())
            b0_addr = Int64(b0.toint())
            b1_addr = Int64(b1.toint())
            b2_addr = Int64(b2.toint())
            b3_addr = Int64(b3.toint())
            weight_addr = Int64(norm_weights.toint())
            output_addr = Int64(output.toint())

            hidden_bytes = Int64(self.hidden_size * 2)
            weight_row_bytes = Int64(self.hidden_size * 4)
            x_row_bytes = x_addr + token * hidden_bytes
            res_tok_bytes = res_addr + token * Int64(4) * hidden_bytes
            out_tok_bytes = output_addr + token * Int64(4) * hidden_bytes
            blk_row_bytes = token * Int64(self.block_out * 2)

            h0_words = cute.make_rmem_tensor((self.pack_items, 4), Uint32)
            h1_words = cute.make_rmem_tensor((self.pack_items, 4), Uint32)
            h2_words = cute.make_rmem_tensor((self.pack_items, 4), Uint32)
            h3_words = cute.make_rmem_tensor((self.pack_items, 4), Uint32)

            for item in cutlass.range_constexpr(self.pack_items):
                pack = thread + Int32(item * self.threads)
                if pack < Int32(self.packs):
                    p64 = pack.to(Int64)
                    p_off = p64 * Int64(16)
                    xw = ld_global_v4_u32(x_row_bytes + p_off)
                    r0w = ld_global_v4_u32(res_tok_bytes + p_off)
                    r1w = ld_global_v4_u32(res_tok_bytes + hidden_bytes + p_off)
                    r2w = ld_global_v4_u32(
                        res_tok_bytes + Int64(2) * hidden_bytes + p_off
                    )
                    r3w = ld_global_v4_u32(
                        res_tok_bytes + Int64(3) * hidden_bytes + p_off
                    )
                    for wd in cutlass.range_constexpr(4):
                        x_0, x_1 = bfloat2_to_float2_scaled(xw[wd], Float32(1.0))
                        r0_0, r0_1 = bfloat2_to_float2_scaled(r0w[wd], Float32(1.0))
                        r1_0, r1_1 = bfloat2_to_float2_scaled(r1w[wd], Float32(1.0))
                        r2_0, r2_1 = bfloat2_to_float2_scaled(r2w[wd], Float32(1.0))
                        r3_0, r3_1 = bfloat2_to_float2_scaled(r3w[wd], Float32(1.0))
                        h0_words[item, wd] = pack_f32x2_to_bfloat2(
                            p0 * x_0
                            + c00 * r0_0
                            + c10 * r1_0
                            + c20 * r2_0
                            + c30 * r3_0,
                            p0 * x_1
                            + c00 * r0_1
                            + c10 * r1_1
                            + c20 * r2_1
                            + c30 * r3_1,
                        )
                        h1_words[item, wd] = pack_f32x2_to_bfloat2(
                            p1 * x_0
                            + c01 * r0_0
                            + c11 * r1_0
                            + c21 * r2_0
                            + c31 * r3_0,
                            p1 * x_1
                            + c01 * r0_1
                            + c11 * r1_1
                            + c21 * r2_1
                            + c31 * r3_1,
                        )
                        h2_words[item, wd] = pack_f32x2_to_bfloat2(
                            p2 * x_0
                            + c02 * r0_0
                            + c12 * r1_0
                            + c22 * r2_0
                            + c32 * r3_0,
                            p2 * x_1
                            + c02 * r0_1
                            + c12 * r1_1
                            + c22 * r2_1
                            + c32 * r3_1,
                        )
                        h3_words[item, wd] = pack_f32x2_to_bfloat2(
                            p3 * x_0
                            + c03 * r0_0
                            + c13 * r1_0
                            + c23 * r2_0
                            + c33 * r3_0,
                            p3 * x_1
                            + c03 * r0_1
                            + c13 * r1_1
                            + c23 * r2_1
                            + c33 * r3_1,
                        )

                    for s_id in cutlass.range_constexpr(4):
                        g_pack = Int64(s_id * self.packs) + p64
                        blk_id = g_pack // Int64(self.block_packs)
                        blk_pack = g_pack - blk_id * Int64(self.block_packs)
                        k_ptr = b0_addr
                        if blk_id == Int64(1):
                            k_ptr = b1_addr
                        elif blk_id == Int64(2):
                            k_ptr = b2_addr
                        elif blk_id >= Int64(3):
                            k_ptr = b3_addr
                        kw = ld_global_v4_u32(
                            k_ptr + blk_row_bytes + blk_pack * Int64(16)
                        )
                        w_base = (
                            weight_addr
                            + Int64(s_id) * weight_row_bytes
                            + p64 * Int64(32)
                        )
                        w_lo = ld_global_v4_u32(w_base)
                        w_hi = ld_global_v4_u32(w_base + Int64(16))
                        for wd in cutlass.range_constexpr(4):
                            if cutlass.const_expr(s_id == 0):
                                hw_wd = h0_words[item, wd]
                            elif cutlass.const_expr(s_id == 1):
                                hw_wd = h1_words[item, wd]
                            elif cutlass.const_expr(s_id == 2):
                                hw_wd = h2_words[item, wd]
                            else:
                                hw_wd = h3_words[item, wd]
                            hh0, hh1 = bfloat2_to_float2_scaled(hw_wd, Float32(1.0))
                            kk0, kk1 = bfloat2_to_float2_scaled(kw[wd], Float32(1.0))
                            if cutlass.const_expr(wd < 2):
                                ww0 = u32_as_f32(w_lo[wd * 2])
                                ww1 = u32_as_f32(w_lo[wd * 2 + 1])
                            else:
                                ww0 = u32_as_f32(w_hi[(wd - 2) * 2])
                                ww1 = u32_as_f32(w_hi[(wd - 2) * 2 + 1])
                            hs_inc = hh0 * hh0 + hh1 * hh1
                            ks_inc = kk0 * kk0 + kk1 * kk1
                            dp_inc = (hh0 * ww0) * kk0 + (hh1 * ww1) * kk1
                            if cutlass.const_expr(s_id == 0):
                                h_sq0 += hs_inc
                                k_sq0 += ks_inc
                                dot0 += dp_inc
                            elif cutlass.const_expr(s_id == 1):
                                h_sq1 += hs_inc
                                k_sq1 += ks_inc
                                dot1 += dp_inc
                            elif cutlass.const_expr(s_id == 2):
                                h_sq2 += hs_inc
                                k_sq2 += ks_inc
                                dot2 += dp_inc
                            else:
                                h_sq3 += hs_inc
                                k_sq3 += ks_inc
                                dot3 += dp_inc

            # 12 warp reductions -> 2-barrier parallel 4-stream gate computation.
            w_h0 = warp_reduce(h_sq0, _add)
            w_h1 = warp_reduce(h_sq1, _add)
            w_h2 = warp_reduce(h_sq2, _add)
            w_h3 = warp_reduce(h_sq3, _add)
            w_k0 = warp_reduce(k_sq0, _add)
            w_k1 = warp_reduce(k_sq1, _add)
            w_k2 = warp_reduce(k_sq2, _add)
            w_k3 = warp_reduce(k_sq3, _add)
            w_d0 = warp_reduce(dot0, _add)
            w_d1 = warp_reduce(dot1, _add)
            w_d2 = warp_reduce(dot2, _add)
            w_d3 = warp_reduce(dot3, _add)
            if lane == Int32(0):
                red_smem[Int32(0), warp] = w_h0
                red_smem[Int32(1), warp] = w_h1
                red_smem[Int32(2), warp] = w_h2
                red_smem[Int32(3), warp] = w_h3
                red_smem[Int32(4), warp] = w_k0
                red_smem[Int32(5), warp] = w_k1
                red_smem[Int32(6), warp] = w_k2
                red_smem[Int32(7), warp] = w_k3
                red_smem[Int32(8), warp] = w_d0
                red_smem[Int32(9), warp] = w_d1
                red_smem[Int32(10), warp] = w_d2
                red_smem[Int32(11), warp] = w_d3
            cute.arch.sync_threads()

            if thread < Int32(4):
                h_tot = Float32(0.0)
                k_tot = Float32(0.0)
                d_tot = Float32(0.0)
                for w_idx in cutlass.range_constexpr(self.warps):
                    h_tot += Float32(red_smem[thread, Int32(w_idx)])
                    k_tot += Float32(red_smem[thread + Int32(4), Int32(w_idx)])
                    d_tot += Float32(red_smem[thread + Int32(8), Int32(w_idx)])
                rstd = cute.math.rsqrt(
                    h_tot / Float32(self.hidden_size) + eps, fastmath=True
                ) * cute.math.rsqrt(
                    k_tot / Float32(self.hidden_size) + eps, fastmath=True
                )
                dot = d_tot * rstd * Float32(self.hidden_size**-0.5)
                magnitude = cute.math.sqrt(
                    fmax_f32(fabs_f32(dot), Float32(1.0e-6)), fastmath=True
                )
                signed = u32_as_f32(
                    (_float_bits(magnitude) & Uint32(0x7FFFFFFF))
                    | (_float_bits(dot) & Uint32(0x80000000))
                )
                gate = _sigmoid(signed)
                if cutlass.const_expr(self.has_mask):
                    if not token_mask[token]:
                        gate = Float32(0.0)
                gate_storage[thread] = gate
            cute.arch.sync_threads()
            g0 = Float32(gate_storage[0])
            g1 = Float32(gate_storage[1])
            g2 = Float32(gate_storage[2])
            g3 = Float32(gate_storage[3])

            # Pass 2: Read shared V ONCE per pack and write all 4 mixed streams.
            for item in cutlass.range_constexpr(self.pack_items):
                pack = thread + Int32(item * self.threads)
                if pack < Int32(self.packs):
                    p64 = pack.to(Int64)
                    p_off = p64 * Int64(16)
                    v_pack = Int64(self.streams * self.packs) + p64
                    v_blk_id = v_pack // Int64(self.block_packs)
                    v_blk_pack = v_pack - v_blk_id * Int64(self.block_packs)
                    v_ptr = b0_addr
                    if v_blk_id == Int64(1):
                        v_ptr = b1_addr
                    elif v_blk_id == Int64(2):
                        v_ptr = b2_addr
                    elif v_blk_id >= Int64(3):
                        v_ptr = b3_addr
                    vw = ld_global_v4_u32(
                        v_ptr + blk_row_bytes + v_blk_pack * Int64(16)
                    )
                    v0_0, v0_1 = bfloat2_to_float2_scaled(vw[0], Float32(1.0))
                    v1_0, v1_1 = bfloat2_to_float2_scaled(vw[1], Float32(1.0))
                    v2_0, v2_1 = bfloat2_to_float2_scaled(vw[2], Float32(1.0))
                    v3_0, v3_1 = bfloat2_to_float2_scaled(vw[3], Float32(1.0))

                    for s_id in cutlass.range_constexpr(4):
                        if cutlass.const_expr(s_id == 0):
                            gs = g0
                            w0 = h0_words[item, 0]
                            w1 = h0_words[item, 1]
                            w2 = h0_words[item, 2]
                            w3 = h0_words[item, 3]
                        elif cutlass.const_expr(s_id == 1):
                            gs = g1
                            w0 = h1_words[item, 0]
                            w1 = h1_words[item, 1]
                            w2 = h1_words[item, 2]
                            w3 = h1_words[item, 3]
                        elif cutlass.const_expr(s_id == 2):
                            gs = g2
                            w0 = h2_words[item, 0]
                            w1 = h2_words[item, 1]
                            w2 = h2_words[item, 2]
                            w3 = h2_words[item, 3]
                        else:
                            gs = g3
                            w0 = h3_words[item, 0]
                            w1 = h3_words[item, 1]
                            w2 = h3_words[item, 2]
                            w3 = h3_words[item, 3]
                        a0, a1 = bfloat2_to_float2_scaled(w0, Float32(1.0))
                        o0 = pack_f32x2_to_bfloat2(a0 + gs * v0_0, a1 + gs * v0_1)
                        b0_, b1_ = bfloat2_to_float2_scaled(w1, Float32(1.0))
                        o1 = pack_f32x2_to_bfloat2(b0_ + gs * v1_0, b1_ + gs * v1_1)
                        c0_, c1_ = bfloat2_to_float2_scaled(w2, Float32(1.0))
                        o2 = pack_f32x2_to_bfloat2(c0_ + gs * v2_0, c1_ + gs * v2_1)
                        d0_, d1_ = bfloat2_to_float2_scaled(w3, Float32(1.0))
                        o3 = pack_f32x2_to_bfloat2(d0_ + gs * v3_0, d1_ + gs * v3_1)
                        if cutlass.const_expr(self.cs_store):
                            _st_global_cs_v4_u32(
                                out_tok_bytes + Int64(s_id) * hidden_bytes + p_off,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                        else:
                            st_global_v4_u32(
                                out_tok_bytes + Int64(s_id) * hidden_bytes + p_off,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
        else:
            hidden64 = Int64(self.hidden_size)
            x_base = token * hidden64
            res_base = token * Int64(4) * hidden64
            blk_row_base = token * Int64(self.block_out)

            h0_vals = cute.make_rmem_tensor((self.items,), Float32)
            h1_vals = cute.make_rmem_tensor((self.items,), Float32)
            h2_vals = cute.make_rmem_tensor((self.items,), Float32)
            h3_vals = cute.make_rmem_tensor((self.items,), Float32)

            for item in cutlass.range_constexpr(self.items):
                column = thread + Int32(item * self.threads)
                if column < Int32(self.hidden_size):
                    col64 = column.to(Int64)
                    xv = Float32(x[x_base + col64])
                    r0 = Float32(prev_res[res_base + col64])
                    r1 = Float32(prev_res[res_base + hidden64 + col64])
                    r2 = Float32(prev_res[res_base + Int64(2) * hidden64 + col64])
                    r3 = Float32(prev_res[res_base + Int64(3) * hidden64 + col64])
                    hv0 = Float32(
                        BFloat16(p0 * xv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3)
                    )
                    hv1 = Float32(
                        BFloat16(p1 * xv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3)
                    )
                    hv2 = Float32(
                        BFloat16(p2 * xv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3)
                    )
                    hv3 = Float32(
                        BFloat16(p3 * xv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3)
                    )
                    h0_vals[item] = hv0
                    h1_vals[item] = hv1
                    h2_vals[item] = hv2
                    h3_vals[item] = hv3

                    for s_id in cutlass.range_constexpr(4):
                        gcol = Int64(s_id) * hidden64 + col64
                        blk_id = gcol // Int64(self.block_out)
                        blk_col = gcol - blk_id * Int64(self.block_out)
                        kv = Float32(0.0)
                        if blk_id == Int64(0):
                            kv = Float32(b0[blk_row_base + blk_col])
                        elif blk_id == Int64(1):
                            kv = Float32(b1[blk_row_base + blk_col])
                        elif blk_id == Int64(2):
                            kv = Float32(b2[blk_row_base + blk_col])
                        else:
                            kv = Float32(b3[blk_row_base + blk_col])
                        wv = Float32(norm_weights[Int64(s_id) * hidden64 + col64])
                        if cutlass.const_expr(s_id == 0):
                            h_sq0 += hv0 * hv0
                            k_sq0 += kv * kv
                            dot0 += (hv0 * wv) * kv
                        elif cutlass.const_expr(s_id == 1):
                            h_sq1 += hv1 * hv1
                            k_sq1 += kv * kv
                            dot1 += (hv1 * wv) * kv
                        elif cutlass.const_expr(s_id == 2):
                            h_sq2 += hv2 * hv2
                            k_sq2 += kv * kv
                            dot2 += (hv2 * wv) * kv
                        else:
                            h_sq3 += hv3 * hv3
                            k_sq3 += kv * kv
                            dot3 += (hv3 * wv) * kv

            w_h0 = warp_reduce(h_sq0, _add)
            w_h1 = warp_reduce(h_sq1, _add)
            w_h2 = warp_reduce(h_sq2, _add)
            w_h3 = warp_reduce(h_sq3, _add)
            w_k0 = warp_reduce(k_sq0, _add)
            w_k1 = warp_reduce(k_sq1, _add)
            w_k2 = warp_reduce(k_sq2, _add)
            w_k3 = warp_reduce(k_sq3, _add)
            w_d0 = warp_reduce(dot0, _add)
            w_d1 = warp_reduce(dot1, _add)
            w_d2 = warp_reduce(dot2, _add)
            w_d3 = warp_reduce(dot3, _add)
            if lane == Int32(0):
                red_smem[Int32(0), warp] = w_h0
                red_smem[Int32(1), warp] = w_h1
                red_smem[Int32(2), warp] = w_h2
                red_smem[Int32(3), warp] = w_h3
                red_smem[Int32(4), warp] = w_k0
                red_smem[Int32(5), warp] = w_k1
                red_smem[Int32(6), warp] = w_k2
                red_smem[Int32(7), warp] = w_k3
                red_smem[Int32(8), warp] = w_d0
                red_smem[Int32(9), warp] = w_d1
                red_smem[Int32(10), warp] = w_d2
                red_smem[Int32(11), warp] = w_d3
            cute.arch.sync_threads()

            if thread < Int32(4):
                h_tot = Float32(0.0)
                k_tot = Float32(0.0)
                d_tot = Float32(0.0)
                for w_idx in cutlass.range_constexpr(self.warps):
                    h_tot += Float32(red_smem[thread, Int32(w_idx)])
                    k_tot += Float32(red_smem[thread + Int32(4), Int32(w_idx)])
                    d_tot += Float32(red_smem[thread + Int32(8), Int32(w_idx)])
                rstd = cute.math.rsqrt(
                    h_tot / Float32(self.hidden_size) + eps, fastmath=True
                ) * cute.math.rsqrt(
                    k_tot / Float32(self.hidden_size) + eps, fastmath=True
                )
                dot = d_tot * rstd * Float32(self.hidden_size**-0.5)
                magnitude = cute.math.sqrt(
                    fmax_f32(fabs_f32(dot), Float32(1.0e-6)), fastmath=True
                )
                signed = u32_as_f32(
                    (_float_bits(magnitude) & Uint32(0x7FFFFFFF))
                    | (_float_bits(dot) & Uint32(0x80000000))
                )
                gate = _sigmoid(signed)
                if cutlass.const_expr(self.has_mask):
                    if not token_mask[token]:
                        gate = Float32(0.0)
                gate_storage[thread] = gate
            cute.arch.sync_threads()
            g0 = Float32(gate_storage[0])
            g1 = Float32(gate_storage[1])
            g2 = Float32(gate_storage[2])
            g3 = Float32(gate_storage[3])

            for item in cutlass.range_constexpr(self.items):
                column = thread + Int32(item * self.threads)
                if column < Int32(self.hidden_size):
                    col64 = column.to(Int64)
                    v_gcol = Int64(self.streams) * hidden64 + col64
                    v_blk_id = v_gcol // Int64(self.block_out)
                    v_blk_col = v_gcol - v_blk_id * Int64(self.block_out)
                    value = Float32(0.0)
                    if v_blk_id == Int64(0):
                        value = Float32(b0[blk_row_base + v_blk_col])
                    elif v_blk_id == Int64(1):
                        value = Float32(b1[blk_row_base + v_blk_col])
                    elif v_blk_id == Int64(2):
                        value = Float32(b2[blk_row_base + v_blk_col])
                    else:
                        value = Float32(b3[blk_row_base + v_blk_col])
                    output[res_base + col64] = BFloat16(h0_vals[item] + g0 * value)
                    output[res_base + hidden64 + col64] = BFloat16(
                        h1_vals[item] + g1 * value
                    )
                    output[res_base + Int64(2) * hidden64 + col64] = BFloat16(
                        h2_vals[item] + g2 * value
                    )
                    output[res_base + Int64(3) * hidden64 + col64] = BFloat16(
                        h3_vals[item] + g3 * value
                    )


class _ScaledSilu:
    def __init__(self, streams: int, lowrank: int) -> None:
        self.streams = int(streams)
        self.lowrank = int(lowrank)

    @cute.jit
    def __call__(
        self,
        projected: cute.Pointer,
        output: cute.Pointer,
        elements: Int32,
        projected_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(projected, output, elements, projected_stride).launch(
            grid=((elements + Int32(_THREADS - 1)) // Int32(_THREADS), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        projected: cute.Pointer,
        output: cute.Pointer,
        elements: Int32,
        projected_stride: Int64,
    ) -> None:
        block, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        offset = Int64(block) * Int64(_THREADS) + Int64(thread)
        if offset < elements.to(Int64):
            source = (offset // Int64(self.lowrank)) * projected_stride + (
                offset % Int64(self.lowrank)
            )
            scaled_bf16 = BFloat16(Float32(projected[source]) / Float32(self.streams))
            scaled = Float32(scaled_bf16)
            output[offset] = BFloat16(scaled * _sigmoid(scaled))


class _Pointwise:
    """Unscaled activation/residual tails with one final destination cast."""

    def __init__(
        self,
        operation: str,
        output_dtype: type,
        width: int = 1,
        limit: float = float("inf"),
        round_silu: bool = False,
        clamp_after_silu: bool = False,
        heads: int = 1,
        gate_stride: int = 0,
        swiglu_alpha: float = 1.0,
        swiglu_beta: float = 0.0,
    ) -> None:
        self.operation = operation
        self.output_dtype = output_dtype
        self.width = int(width)
        self.limit = float(limit)
        self.round_silu = bool(round_silu)
        self.clamp_after_silu = bool(clamp_after_silu)
        self.heads, self.gate_stride = int(heads), int(gate_stride)
        self.swiglu_alpha, self.swiglu_beta = float(swiglu_alpha), float(swiglu_beta)

    @cute.jit
    def __call__(
        self,
        left: cute.Pointer,
        right: cute.Pointer,
        output: cute.Pointer,
        elements: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(left, right, output, elements).launch(
            grid=((elements + Int64(_THREADS - 1)) // Int64(_THREADS), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        left: cute.Pointer,
        right: cute.Pointer,
        output: cute.Pointer,
        elements: Int64,
    ) -> None:
        block, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        offset = Int64(block) * Int64(_THREADS) + Int64(thread)
        if offset < elements:
            if cutlass.const_expr(self.operation == "swiglu"):
                source = (offset // Int64(self.width)) * Int64(2 * self.width)
                source += offset % Int64(self.width)
                gate = Float32(left[source])
                up = Float32(left[source + Int64(self.width)])
                if cutlass.const_expr(not self.clamp_after_silu):
                    if gate > Float32(self.limit):
                        gate = Float32(self.limit)
                if up > Float32(self.limit):
                    up = Float32(self.limit)
                if up < Float32(-self.limit):
                    up = Float32(-self.limit)
                activated = gate * _sigmoid(Float32(self.swiglu_alpha) * gate)
                if cutlass.const_expr(self.clamp_after_silu):
                    if activated > Float32(self.limit):
                        activated = Float32(self.limit)
                if cutlass.const_expr(self.round_silu):
                    activated = Float32(BFloat16(activated))
                value = activated * (up + Float32(self.swiglu_beta))
            elif cutlass.const_expr(self.operation == "add"):
                value = Float32(left[offset]) + Float32(right[offset])
            elif cutlass.const_expr(self.operation == "relu2"):
                activated = Float32(left[offset])
                if activated < Float32(0):
                    activated = Float32(0)
                value = activated * activated
            elif cutlass.const_expr(self.operation == "head_gate"):
                row = offset // Int64(self.width * self.heads)
                head = (offset // Int64(self.width)) % Int64(self.heads)
                gate = BFloat16(
                    _sigmoid(Float32(right[row * Int64(self.gate_stride) + head]))
                )
                value = Float32(left[offset]) * Float32(gate)
            else:
                value = _sigmoid(Float32(left[offset]))
            output[offset] = value.to(self.output_dtype)


class _GateMean:
    def __init__(self, streams: int, hidden_size: int) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.column_blocks = (self.hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        normalized: cute.Pointer,
        logits: cute.Pointer,
        output: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(normalized, logits, output).launch(
            grid=(tokens, self.column_blocks, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        normalized: cute.Pointer,
        logits: cute.Pointer,
        output: cute.Pointer,
    ) -> None:
        token, column_block, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        column = Int32(column_block) * Int32(_THREADS) + Int32(thread)
        if column < Int32(self.hidden_size):
            base = Int64(token) * Int64(self.streams * self.hidden_size)
            total = Float32(0.0)
            for residual_stream in cutlass.range_constexpr(self.streams):
                offset = (
                    base + Int64(residual_stream * self.hidden_size) + column.to(Int64)
                )
                value = BFloat16(normalized[offset])
                gate = BFloat16(_sigmoid(Float32(logits[offset])))
                total += Float32(BFloat16(Float32(value) * Float32(gate)))
            output[Int64(token) * Int64(self.hidden_size) + column.to(Int64)] = (
                BFloat16(total / Float32(self.streams))
            )


class _Combine:
    def __init__(self, streams: int, hidden_size: int) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.column_blocks = (self.hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        combined: cute.Pointer,
        tokens: Int32,
        logit_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(state, block_output, logits, combined, logit_stride).launch(
            grid=(tokens, self.streams, self.column_blocks),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        combined: cute.Pointer,
        logit_stride: Int64,
    ) -> None:
        token, residual_stream, column_block = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        column = Int32(column_block) * Int32(_THREADS) + Int32(thread)
        if column < Int32(self.hidden_size):
            state_offset = (
                Int64(token) * Int64(self.streams) + Int64(residual_stream)
            ) * Int64(self.hidden_size) + column.to(Int64)
            output_offset = Int64(token) * Int64(self.hidden_size) + column.to(Int64)
            logit_offset = Int64(token) * logit_stride + Int64(residual_stream)
            scaled_logit = Float32(logits[logit_offset]) / Float32(self.streams)
            scale = Float32(2.0) * cute.math.rcp(
                Float32(1.0) + cute.math.exp(-scaled_logit, fastmath=True),
                approx=True,
                ftz=True,
            )
            combined[state_offset] = BFloat16(
                cute.math.fma(
                    scale,
                    Float32(block_output[output_offset]),
                    Float32(state[state_offset]),
                )
            )


class _CombineNorm:
    def __init__(
        self,
        streams: int,
        hidden_size: int,
        zero_centered: bool = True,
        fp32_weight: bool = False,
    ) -> None:
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.zero_centered = bool(zero_centered)
        self.fp32_weight = bool(fp32_weight)
        self.items = (self.hidden_size + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        tokens: Int32,
        logit_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            state,
            block_output,
            logits,
            weight,
            combined,
            normalized,
            eps,
            logit_stride,
        ).launch(
            grid=(tokens, self.streams, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        logit_stride: Int64,
    ) -> None:
        token, residual_stream, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        thread_i = Int32(thread)
        state_base = (
            Int64(token) * Int64(self.streams) + Int64(residual_stream)
        ) * Int64(self.hidden_size)
        output_base = Int64(token) * Int64(self.hidden_size)
        weight_base = Int64(residual_stream) * Int64(self.hidden_size)
        logit_offset = Int64(token) * logit_stride + Int64(residual_stream)
        scale = Float32(2.0) * _sigmoid(
            Float32(logits[logit_offset]) / Float32(self.streams)
        )

        rounded = cute.make_rmem_tensor((self.items,), Float32)
        square_sum = Float32(0.0)
        for item in cutlass.range_constexpr(self.items):
            column = thread_i + Int32(item * _THREADS)
            value = BFloat16(0.0)
            if column < Int32(self.hidden_size):
                offset = state_base + column.to(Int64)
                value = BFloat16(
                    Float32(state[offset])
                    + scale * Float32(block_output[output_base + column.to(Int64)])
                )
                combined[offset] = value
            rounded[item] = Float32(value)
            square_sum += Float32(value) * Float32(value)

        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, _WARPS)),
            byte_alignment=16,
        )
        inverse = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1,)),
            byte_alignment=4,
        )
        total = _block_sum(square_sum, reduction)
        if thread_i == Int32(0):
            inverse[0] = cute.math.rsqrt(
                total / Float32(self.hidden_size) + eps,
                fastmath=True,
            )
        cute.arch.sync_threads()
        inv_rms = Float32(inverse[0])
        for item in cutlass.range_constexpr(self.items):
            column = thread_i + Int32(item * _THREADS)
            if column < Int32(self.hidden_size):
                gain = Float32(weight[weight_base + column.to(Int64)])
                if cutlass.const_expr(self.zero_centered):
                    gain += Float32(1.0)
                normalized[state_base + column.to(Int64)] = BFloat16(
                    rounded[item] * inv_rms * gain
                )


class _Fused4StreamPackedCombineNorm:
    """Single-block 4-stream PackedCombineNorm that loads block_output[token] once into registers."""

    _PACK_ELEMENTS = 8
    _THREADS = 256
    _WARPS = _THREADS // 32

    def __init__(
        self,
        streams: int,
        hidden_size: int,
        zero_centered: bool = True,
        fp32_weight: bool = False,
        threads: int = 256,
    ) -> None:
        self._THREADS = int(threads)
        self._WARPS = self._THREADS // 32
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.zero_centered = bool(zero_centered)
        self.fp32_weight = bool(fp32_weight)
        self.packs = self.hidden_size // self._PACK_ELEMENTS
        self.items = (self.packs + self._THREADS - 1) // self._THREADS

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        tokens: Int32,
        logit_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            state,
            block_output,
            logits,
            weight,
            combined,
            normalized,
            eps,
            logit_stride,
        ).launch(grid=(tokens, 1, 1), block=(self._THREADS, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        logit_stride: Int64,
    ) -> None:
        token, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        thread_i = Int32(thread)
        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((1, self._WARPS)), byte_alignment=16
        )

        # Load block_output[token] once into registers and reuse across all 4 residual streams.
        output_base = Int64(block_output.toint()) + Int64(token) * Int64(
            self.hidden_size * 2
        )
        out_f = cute.make_rmem_tensor((self.items, self._PACK_ELEMENTS), Float32)
        for item in cutlass.range_constexpr(self.items):
            pack = thread_i + Int32(item * self._THREADS)
            if pack < Int32(self.packs):
                byte_offset = pack.to(Int64) * Int64(16)
                output_words = ld_global_v4_u32(output_base + byte_offset)
                for word in cutlass.range_constexpr(4):
                    lo, hi = bfloat2_to_float2_scaled(output_words[word], Float32(1.0))
                    out_f[item, word * 2] = lo
                    out_f[item, word * 2 + 1] = hi
            else:
                for e in cutlass.range_constexpr(self._PACK_ELEMENTS):
                    out_f[item, e] = Float32(0.0)

        tok_stream_base = Int64(token) * Int64(self.streams)
        weight_stride_b = Int64(self.hidden_size * (4 if self.fp32_weight else 2))
        row_stride_b = Int64(self.hidden_size * 2)
        lane = thread_i % Int32(32)

        for s in cutlass.range_constexpr(self.streams):
            scale = Float32(0.0)
            if lane == Int32(0):
                logit_offset = Int64(token) * logit_stride + Int64(s)
                scale = Float32(2.0) * _sigmoid(
                    Float32(logits[logit_offset]) / Float32(self.streams)
                )
            scale = Float32(cute.arch.shuffle_sync(scale, Int32(0)))
            stream_off = (tok_stream_base + Int64(s)) * row_stride_b
            state_base = Int64(state.toint()) + stream_off
            combined_base = Int64(combined.toint()) + stream_off
            normalized_base = Int64(normalized.toint()) + stream_off
            weight_base = Int64(weight.toint()) + Int64(s) * weight_stride_b

            rounded = cute.make_rmem_tensor((self.items, self._PACK_ELEMENTS), Float32)
            square_sum = Float32(0.0)
            for item in cutlass.range_constexpr(self.items):
                for e in cutlass.range_constexpr(self._PACK_ELEMENTS):
                    rounded[item, e] = Float32(0.0)
                pack = thread_i + Int32(item * self._THREADS)
                if pack < Int32(self.packs):
                    byte_offset = pack.to(Int64) * Int64(16)
                    state_words = ld_global_v4_u32(state_base + byte_offset)
                    combined_words = cute.make_rmem_tensor((4,), Uint32)
                    for word in cutlass.range_constexpr(4):
                        state_lo, state_hi = bfloat2_to_float2_scaled(
                            state_words[word], Float32(1.0)
                        )
                        e = word * 2
                        combined_words[word] = pack_f32x2_to_bfloat2(
                            state_lo + scale * out_f[item, e],
                            state_hi + scale * out_f[item, e + 1],
                        )
                        v_lo, v_hi = bfloat2_to_float2_scaled(
                            combined_words[word], Float32(1.0)
                        )
                        rounded[item, e] = v_lo
                        rounded[item, e + 1] = v_hi
                    st_global_v4_u32(
                        combined_base + byte_offset,
                        combined_words[0],
                        combined_words[1],
                        combined_words[2],
                        combined_words[3],
                    )
                for e in cutlass.range_constexpr(self._PACK_ELEMENTS):
                    v = rounded[item, e]
                    square_sum += v * v

            total = _block_sum(square_sum, reduction)
            cute.arch.barrier()
            inv_rms = cute.math.rsqrt(
                total / Float32(self.hidden_size) + eps, fastmath=True
            )

            for item in cutlass.range_constexpr(self.items):
                pack = thread_i + Int32(item * self._THREADS)
                if pack < Int32(self.packs):
                    byte_offset = pack.to(Int64) * Int64(16)
                    gains = cute.make_rmem_tensor((self._PACK_ELEMENTS,), Float32)
                    if cutlass.const_expr(self.fp32_weight):
                        for half in cutlass.range_constexpr(2):
                            words = ld_global_v4_u32(
                                weight_base + byte_offset * Int64(2) + Int64(half * 16)
                            )
                            for word in cutlass.range_constexpr(4):
                                gains[half * 4 + word] = u32_as_f32(words[word])
                    else:
                        weight_words = ld_global_v4_u32(weight_base + byte_offset)
                        for word in cutlass.range_constexpr(4):
                            lo, hi = bfloat2_to_float2_scaled(
                                weight_words[word], Float32(1.0)
                            )
                            gains[word * 2], gains[word * 2 + 1] = lo, hi
                    normalized_words = cute.make_rmem_tensor((4,), Uint32)
                    for word in cutlass.range_constexpr(4):
                        e = word * 2
                        w_lo, w_hi = gains[e], gains[e + 1]
                        if cutlass.const_expr(self.zero_centered):
                            w_lo += Float32(1.0)
                            w_hi += Float32(1.0)
                        normalized_words[word] = pack_f32x2_to_bfloat2(
                            rounded[item, e] * inv_rms * w_lo,
                            rounded[item, e + 1] * inv_rms * w_hi,
                        )
                    st_global_v4_u32(
                        normalized_base + byte_offset,
                        normalized_words[0],
                        normalized_words[1],
                        normalized_words[2],
                        normalized_words[3],
                    )


class _PackedCombineNorm:
    _PACK_ELEMENTS = 8
    _THREADS = 256
    _WARPS = _THREADS // 32

    def __init__(
        self,
        streams: int,
        hidden_size: int,
        zero_centered: bool = True,
        fp32_weight: bool = False,
        threads: int = 256,
    ) -> None:
        self._THREADS = int(threads)
        self._WARPS = self._THREADS // 32
        self.streams = int(streams)
        self.hidden_size = int(hidden_size)
        self.zero_centered = bool(zero_centered)
        self.fp32_weight = bool(fp32_weight)
        self.packs = self.hidden_size // self._PACK_ELEMENTS
        self.items = (self.packs + self._THREADS - 1) // self._THREADS

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        tokens: Int32,
        logit_stride: Int64,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            state,
            block_output,
            logits,
            weight,
            combined,
            normalized,
            eps,
            logit_stride,
        ).launch(
            grid=(tokens, self.streams, 1),
            block=(self._THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        block_output: cute.Pointer,
        logits: cute.Pointer,
        weight: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        logit_stride: Int64,
    ) -> None:
        token, residual_stream, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        thread_i = Int32(thread)
        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, self._WARPS)),
            byte_alignment=16,
        )

        lane = thread_i % Int32(32)
        scale = Float32(0.0)
        if lane == Int32(0):
            logit_offset = Int64(token) * logit_stride + Int64(residual_stream)
            scale = Float32(2.0) * _sigmoid(
                Float32(logits[logit_offset]) / Float32(self.streams)
            )
        scale = Float32(cute.arch.shuffle_sync(scale, Int32(0)))

        state_base = Int64(state.toint()) + (
            (Int64(token) * Int64(self.streams) + Int64(residual_stream))
            * Int64(self.hidden_size * 2)
        )
        output_base = Int64(block_output.toint()) + Int64(token) * Int64(
            self.hidden_size * 2
        )
        weight_base = Int64(weight.toint()) + Int64(residual_stream) * Int64(
            self.hidden_size * (4 if self.fp32_weight else 2)
        )
        combined_base = Int64(combined.toint()) + (
            (Int64(token) * Int64(self.streams) + Int64(residual_stream))
            * Int64(self.hidden_size * 2)
        )
        normalized_base = Int64(normalized.toint()) + (
            (Int64(token) * Int64(self.streams) + Int64(residual_stream))
            * Int64(self.hidden_size * 2)
        )

        rounded = cute.make_rmem_tensor((self.items, self._PACK_ELEMENTS), Float32)
        square_sum = Float32(0.0)
        for item in cutlass.range_constexpr(self.items):
            for element in cutlass.range_constexpr(self._PACK_ELEMENTS):
                rounded[item, element] = Float32(0.0)
            pack = thread_i + Int32(item * self._THREADS)
            if pack < Int32(self.packs):
                byte_offset = pack.to(Int64) * Int64(16)
                state_words = ld_global_v4_u32(state_base + byte_offset)
                output_words = ld_global_v4_u32(output_base + byte_offset)
                combined_words = cute.make_rmem_tensor((4,), Uint32)
                for word in cutlass.range_constexpr(4):
                    state_lo, state_hi = bfloat2_to_float2_scaled(
                        state_words[word], Float32(1.0)
                    )
                    output_lo, output_hi = bfloat2_to_float2_scaled(
                        output_words[word], Float32(1.0)
                    )
                    combined_words[word] = pack_f32x2_to_bfloat2(
                        state_lo + scale * output_lo,
                        state_hi + scale * output_hi,
                    )
                    value_lo, value_hi = bfloat2_to_float2_scaled(
                        combined_words[word], Float32(1.0)
                    )
                    element = word * 2
                    rounded[item, element] = value_lo
                    rounded[item, element + 1] = value_hi
                st_global_v4_u32(
                    combined_base + byte_offset,
                    combined_words[0],
                    combined_words[1],
                    combined_words[2],
                    combined_words[3],
                )
            for element in cutlass.range_constexpr(self._PACK_ELEMENTS):
                value = rounded[item, element]
                square_sum += value * value

        total = _block_sum(square_sum, reduction)
        inv_rms = cute.math.rsqrt(
            total / Float32(self.hidden_size) + eps,
            fastmath=True,
        )

        for item in cutlass.range_constexpr(self.items):
            pack = thread_i + Int32(item * self._THREADS)
            if pack < Int32(self.packs):
                byte_offset = pack.to(Int64) * Int64(16)
                gains = cute.make_rmem_tensor((self._PACK_ELEMENTS,), Float32)
                if cutlass.const_expr(self.fp32_weight):
                    for half in cutlass.range_constexpr(2):
                        words = ld_global_v4_u32(
                            weight_base + byte_offset * Int64(2) + Int64(half * 16)
                        )
                        for word in cutlass.range_constexpr(4):
                            gains[half * 4 + word] = u32_as_f32(words[word])
                else:
                    weight_words = ld_global_v4_u32(weight_base + byte_offset)
                    for word in cutlass.range_constexpr(4):
                        lo, hi = bfloat2_to_float2_scaled(
                            weight_words[word], Float32(1.0)
                        )
                        gains[word * 2], gains[word * 2 + 1] = lo, hi
                normalized_words = cute.make_rmem_tensor((4,), Uint32)
                for word in cutlass.range_constexpr(4):
                    element = word * 2
                    weight_lo, weight_hi = gains[element], gains[element + 1]
                    if cutlass.const_expr(self.zero_centered):
                        weight_lo += Float32(1.0)
                        weight_hi += Float32(1.0)
                    normalized_words[word] = pack_f32x2_to_bfloat2(
                        rounded[item, element] * inv_rms * weight_lo,
                        rounded[item, element + 1] * inv_rms * weight_hi,
                    )
                st_global_v4_u32(
                    normalized_base + byte_offset,
                    normalized_words[0],
                    normalized_words[1],
                    normalized_words[2],
                    normalized_words[3],
                )


def _pointer(tensor: torch.Tensor) -> cute.Pointer:
    return make_ptr(
        _POINTER_DTYPES[tensor.dtype],
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=tensor.element_size(),
    )


def _fake_pointer(dtype: torch.dtype = torch.bfloat16) -> cute.Pointer:
    return make_ptr(
        _POINTER_DTYPES[dtype],
        16,
        cute.AddressSpace.gmem,
        assumed_align=1 if dtype == torch.bool else 4 if dtype == torch.float32 else 2,
    )


def _compile(
    key: tuple[object, ...],
    entry: object,
    argument_count: int,
    device: torch.device,
    *,
    has_eps: bool = False,
    runtime_ints: int = 0,
    runtime_int64s: int = 0,
    pointer_dtypes: tuple[torch.dtype, ...] = (),
) -> Callable[..., None]:
    cache_key = (device, key)
    with _LOCK:
        cached = _CACHE.get(cache_key)
        if cached is not None:
            return cached
        with torch.cuda.device(device):
            raise_if_kernel_resolution_frozen(
                "cute.compile",
                target=entry,
                cache_key=key,
            )
            args: list[object] = [
                _fake_pointer(dtype)
                for dtype in (pointer_dtypes or (torch.bfloat16,) * argument_count)
            ]
            if has_eps:
                args.append(Float32(1.0e-6))
            args.extend(Int32(1) for _ in range(runtime_ints))
            args.extend(Int64(1) for _ in range(runtime_int64s))
            args.append(current_cuda_stream())
            compiled = compile_cute(
                entry,
                *args,
                compile_spec=KernelCompileSpec.from_key(
                    "norm.hyperconnection.cute",
                    13,
                    key,
                ),
            )
        _CACHE[cache_key] = compiled
        return compiled


def _run(
    key: tuple[object, ...],
    entry: object,
    tensors: tuple[torch.Tensor, ...],
    *,
    eps: float | None = None,
    runtime_ints: tuple[int, ...] = (),
    runtime_int64s: tuple[int, ...] = (),
) -> None:
    device = tensors[0].device
    cache_key = (device, key)
    with torch.cuda.device(device):
        capturing = torch.cuda.is_current_stream_capturing()
        with _LOCK:
            compiled = _CACHE.get(cache_key)
            warmed = compiled is not None and _WARMED.get(cache_key) is compiled
        if capturing and not warmed:
            raise RuntimeError(
                "HyperConnection CuTe kernels must be compiled and warm-run "
                "before CUDA graph capture"
            )
        if compiled is None:
            compiled = _compile(
                key,
                entry,
                len(tensors),
                device,
                has_eps=eps is not None,
                runtime_ints=len(runtime_ints),
                runtime_int64s=len(runtime_int64s),
                pointer_dtypes=tuple(tensor.dtype for tensor in tensors),
            )
        args: list[object] = [_pointer(tensor) for tensor in tensors]
        if eps is not None:
            args.append(float(eps))
        args.extend(int(value) for value in runtime_ints)
        args.extend(int(value) for value in runtime_int64s)
        args.append(current_cuda_stream())
        run_compiled(compiled, tuple(args))
    if not capturing:
        with _LOCK:
            if _CACHE.get(cache_key) is compiled:
                _WARMED[cache_key] = compiled


def grouped_rmsnorm(
    state: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    *,
    eps: float,
    streams: int,
    hidden_size: int,
    zero_centered: bool = True,
) -> None:
    rows = int(state.shape[0]) * int(streams)
    fp32_weight = weight.dtype == torch.float32
    key = (
        "norm" if zero_centered else "rmsnorm",
        int(streams),
        int(hidden_size),
        str(weight.dtype),
    )
    _run(
        key,
        _GroupedRmsNorm(streams, hidden_size, zero_centered, fp32_weight=fp32_weight),
        (state, weight, output),
        eps=eps,
        runtime_ints=(rows,),
        runtime_int64s=(int(state.stride(0)),),
    )


def scaled_silu(
    projected: torch.Tensor,
    output: torch.Tensor,
    *,
    streams: int,
) -> None:
    elements = int(projected.numel())
    lowrank = int(projected.shape[1])
    key = ("silu", int(streams), lowrank)
    _run(
        key,
        _ScaledSilu(streams, lowrank),
        (projected, output),
        runtime_ints=(elements,),
        runtime_int64s=(int(projected.stride(0)),),
    )


def gate_mean(
    normalized: torch.Tensor,
    logits: torch.Tensor,
    output: torch.Tensor,
    *,
    streams: int,
    hidden_size: int,
) -> None:
    tokens = int(normalized.shape[0])
    key = ("gate", int(streams), int(hidden_size))
    _run(
        key,
        _GateMean(streams, hidden_size),
        (normalized, logits, output),
        runtime_ints=(tokens,),
    )


def combine(
    state: torch.Tensor,
    block_output: torch.Tensor,
    logits: torch.Tensor,
    combined: torch.Tensor,
    *,
    streams: int,
    hidden_size: int,
) -> None:
    tokens = int(state.shape[0])
    key = ("combine", int(streams), int(hidden_size))
    _run(
        key,
        _Combine(streams, hidden_size),
        (state, block_output, logits, combined),
        runtime_ints=(tokens,),
        runtime_int64s=(int(logits.stride(0)),),
    )


def combine_norm(
    state: torch.Tensor,
    block_output: torch.Tensor,
    logits: torch.Tensor,
    weight: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    *,
    eps: float,
    streams: int,
    hidden_size: int,
    zero_centered: bool = True,
) -> None:
    tokens = int(state.shape[0])
    packed = int(hidden_size) % _PackedCombineNorm._PACK_ELEMENTS == 0
    key = (
        "combine_norm_packed" if packed else "combine_norm",
        int(streams),
        int(hidden_size),
        str(weight.dtype),
        bool(zero_centered),
    )
    _run(
        key,
        (
            _PackedCombineNorm(
                streams, hidden_size, zero_centered, weight.dtype == torch.float32
            )
            if packed
            else _CombineNorm(
                streams, hidden_size, zero_centered, weight.dtype == torch.float32
            )
        ),
        (state, block_output, logits, weight, combined, normalized),
        eps=eps,
        runtime_ints=(tokens,),
        runtime_int64s=(int(logits.stride(0)),),
    )


def engram_mix(
    state: torch.Tensor,
    projected_kv: torch.Tensor,
    norm_weights: torch.Tensor,
    token_mask: torch.Tensor | None,
    output: torch.Tensor,
    *,
    eps: float,
    streams: int,
    hidden_size: int,
) -> None:
    key = (
        "engram_mix",
        int(streams),
        int(hidden_size),
        token_mask is not None,
    )
    _run(
        key,
        _EngramMix(streams, hidden_size, token_mask is not None),
        (
            state,
            projected_kv,
            norm_weights,
            state if token_mask is None else token_mask,
            output,
        ),
        eps=eps,
        runtime_ints=(int(state.shape[0]),),
    )


from ._cute_config import (
    supports_engram_mix_blocks4,
    supports_fused_post_engram_mix_blocks4,
)


def _fused_post_engram_launch_params(
    hidden_size: int,
    block_out: int,
    *,
    vectorized: bool | None = None,
    max_tokens: int | None = None,
    threads: int | None = None,
    cs_store: bool | None = None,
) -> tuple[bool, int, bool]:
    hidden_i = int(hidden_size)
    block_out_i = int(block_out)
    pack = _FusedPostEngramMixBlocks4._PACK_ELEMENTS
    can_vec = (hidden_i % pack == 0) and (block_out_i % pack == 0)
    vec = can_vec if vectorized is None else (bool(vectorized) and can_vec)
    use_t320 = bool(
        vec
        and max_tokens is not None
        and int(max_tokens) >= 512
        and (hidden_i // pack) % 320 == 0
    )
    eff_threads = (320 if use_t320 else _THREADS) if threads is None else int(threads)
    eff_cs_store = use_t320 if cs_store is None else bool(cs_store)
    return vec, eff_threads, eff_cs_store


def _validate_fused_post_engram_tensors(
    x: torch.Tensor,
    prev_res: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    norm_weights: torch.Tensor,
    token_mask: torch.Tensor | None,
    output: torch.Tensor,
    *,
    streams: int,
    hidden_size: int,
    expected_block_out: int | None = None,
) -> tuple[int, int]:
    streams_i = int(streams)
    if streams_i != _FusedPostEngramMixBlocks4._STREAMS:
        raise ValueError(
            f"fused_post_engram_mix_blocks4 requires streams=4, got {streams_i}"
        )
    rows = int(x.shape[0])
    resolved_hidden = int(hidden_size)
    if (
        x.ndim != 2
        or int(x.shape[1]) != resolved_hidden
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise ValueError(
            f"x must be contiguous BF16 [M, {resolved_hidden}], got {tuple(x.shape)} {x.dtype}"
        )
    if (
        prev_res.dtype != torch.bfloat16
        or not prev_res.is_contiguous()
        or int(prev_res.numel()) != rows * 4 * resolved_hidden
    ):
        raise ValueError(
            f"prev_res must be contiguous BF16 with shape [M, 4, H] or [M, 4*H], got {tuple(prev_res.shape)} {prev_res.dtype}"
        )
    if (
        output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or int(output.numel()) != rows * 4 * resolved_hidden
    ):
        raise ValueError(
            f"output must be contiguous BF16 with shape [M, 4, H] or [M, 4*H], got {tuple(output.shape)} {output.dtype}"
        )
    if (
        prev_post.shape != (rows, 4)
        or prev_post.dtype != torch.float32
        or not prev_post.is_contiguous()
    ):
        raise ValueError(
            f"prev_post must be contiguous FP32 [{rows}, 4], got {tuple(prev_post.shape)} {prev_post.dtype}"
        )
    if (
        prev_comb.shape != (rows, 4, 4)
        or prev_comb.dtype != torch.float32
        or not prev_comb.is_contiguous()
    ):
        raise ValueError(
            f"prev_comb must be contiguous FP32 [{rows}, 4, 4], got {tuple(prev_comb.shape)} {prev_comb.dtype}"
        )
    if (
        norm_weights.dtype != torch.float32
        or not norm_weights.is_contiguous()
        or int(norm_weights.numel()) != 4 * resolved_hidden
    ):
        raise ValueError(
            f"norm_weights must be contiguous FP32 [4, {resolved_hidden}], got {tuple(norm_weights.shape)} {norm_weights.dtype}"
        )
    if token_mask is not None and (
        token_mask.shape != (rows,)
        or token_mask.dtype != torch.bool
        or not token_mask.is_contiguous()
    ):
        raise ValueError(
            f"token_mask must be contiguous bool [{rows}], got {tuple(token_mask.shape)} {token_mask.dtype}"
        )
    block_out = (
        int(b0.shape[1]) if expected_block_out is None else int(expected_block_out)
    )
    for blk in (b0, b1, b2, b3):
        if (
            blk.shape != (rows, block_out)
            or blk.dtype != torch.bfloat16
            or not blk.is_contiguous()
        ):
            raise ValueError(
                f"engram blocks must be contiguous BF16 [{rows}, {block_out}], got {tuple(blk.shape)} {blk.dtype}"
            )
    return rows, block_out


def _fused_post_engram_mix_blocks4_key(
    hidden_size: int,
    block_out: int,
    has_mask: bool,
    vectorized: bool,
    streams: int = 4,
    threads: int = _THREADS,
    cs_store: bool = False,
) -> tuple[object, ...]:
    base = (
        "fused_post_engram_mix_blocks4",
        int(streams),
        int(hidden_size),
        int(block_out),
        bool(has_mask),
        bool(vectorized),
    )
    if int(threads) != _THREADS or bool(cs_store):
        return base + (("threads", int(threads)), ("cs_store", int(bool(cs_store))))
    return base


def _fused_post_engram_mix_blocks4_pointer_dtypes(
    has_mask: bool,
) -> tuple[torch.dtype, ...]:
    return (
        torch.bfloat16,  # x
        torch.bfloat16,  # prev_res
        torch.float32,  # prev_post
        torch.float32,  # prev_comb
        torch.bfloat16,  # b0
        torch.bfloat16,  # b1
        torch.bfloat16,  # b2
        torch.bfloat16,  # b3
        torch.float32,  # norm_weights
        torch.bool if has_mask else torch.bfloat16,  # token_mask (or dummy)
        torch.bfloat16,  # output
    )


def compile_fused_post_engram_mix_blocks4(
    hidden_size: int,
    has_mask: bool,
    device: torch.device,
    *,
    streams: int = 4,
    block_out: int | None = None,
    vectorized: bool | None = None,
    max_tokens: int | None = None,
    threads: int | None = None,
    cs_store: bool | None = None,
) -> Callable[..., None]:
    streams_i = int(streams)
    hidden_i = int(hidden_size)
    if block_out is None:
        if ((streams_i + 1) * hidden_i) % 4 != 0:
            raise ValueError(
                f"(streams + 1) * hidden_size ({(streams_i + 1) * hidden_i}) must be divisible by 4"
            )
        block_out_i = ((streams_i + 1) * hidden_i) // 4
    else:
        block_out_i = int(block_out)
    vec, eff_threads, eff_cs_store = _fused_post_engram_launch_params(
        hidden_i,
        block_out_i,
        vectorized=vectorized,
        max_tokens=max_tokens,
        threads=threads,
        cs_store=cs_store,
    )
    key = _fused_post_engram_mix_blocks4_key(
        hidden_i,
        block_out_i,
        bool(has_mask),
        vec,
        streams=streams_i,
        threads=eff_threads,
        cs_store=eff_cs_store,
    )
    return _compile(
        key,
        _FusedPostEngramMixBlocks4(
            hidden_i,
            block_out_i,
            bool(has_mask),
            vectorized=vec,
            streams=streams_i,
            threads=eff_threads,
            cs_store=eff_cs_store,
        ),
        11,
        device,
        has_eps=True,
        runtime_ints=1,
        pointer_dtypes=_fused_post_engram_mix_blocks4_pointer_dtypes(bool(has_mask)),
    )


def fused_post_engram_mix_blocks4(
    x: torch.Tensor,
    prev_res: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    norm_weights: torch.Tensor,
    token_mask: torch.Tensor | None,
    output: torch.Tensor,
    *,
    eps: float,
    streams: int = 4,
    hidden_size: int | None = None,
    threads: int | None = None,
    cs_store: bool | None = None,
) -> None:
    """Prefill-only fused ``MHCPost + EngramMixBlocks4`` execution."""
    streams_i = int(streams)
    resolved_hidden = int(x.shape[1]) if hidden_size is None else int(hidden_size)
    rows, block_out = _validate_fused_post_engram_tensors(
        x,
        prev_res,
        prev_post,
        prev_comb,
        b0,
        b1,
        b2,
        b3,
        norm_weights,
        token_mask,
        output,
        streams=streams_i,
        hidden_size=resolved_hidden,
    )
    if rows == 0:
        return
    aligned = all(
        (t.data_ptr() & 15) == 0
        for t in (x, prev_res, b0, b1, b2, b3, norm_weights, output)
    )
    vectorized, eff_threads, eff_cs_store = _fused_post_engram_launch_params(
        resolved_hidden,
        block_out,
        vectorized=aligned,
        max_tokens=rows,
        threads=threads,
        cs_store=cs_store,
    )
    key = _fused_post_engram_mix_blocks4_key(
        resolved_hidden,
        block_out,
        token_mask is not None,
        vectorized,
        streams=streams_i,
        threads=eff_threads,
        cs_store=eff_cs_store,
    )
    _run(
        key,
        _FusedPostEngramMixBlocks4(
            resolved_hidden,
            block_out,
            token_mask is not None,
            vectorized=vectorized,
            streams=streams_i,
            threads=eff_threads,
            cs_store=eff_cs_store,
        ),
        (
            x,
            prev_res,
            prev_post,
            prev_comb,
            b0,
            b1,
            b2,
            b3,
            norm_weights,
            x if token_mask is None else token_mask,
            output,
        ),
        eps=float(eps),
        runtime_ints=(rows,),
    )


@torch.library.custom_op(
    "b12x::hyperconnection_fused_post_engram_mix_blocks4",
    mutates_args=("output",),
)
def _fused_post_engram_mix_blocks4_op(
    x: torch.Tensor,
    prev_res: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    norm_weights: torch.Tensor,
    token_mask: torch.Tensor | None,
    output: torch.Tensor,
    eps: float,
) -> None:
    fused_post_engram_mix_blocks4(
        x,
        prev_res,
        prev_post,
        prev_comb,
        b0,
        b1,
        b2,
        b3,
        norm_weights,
        token_mask,
        output,
        eps=float(eps),
    )


@_fused_post_engram_mix_blocks4_op.register_fake
def _fused_post_engram_mix_blocks4_op_fake(
    x: torch.Tensor,
    prev_res: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    norm_weights: torch.Tensor,
    token_mask: torch.Tensor | None,
    output: torch.Tensor,
    eps: float,
) -> None:
    pass


def engram_mix_blocks4(
    state: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    norm_weights: torch.Tensor,
    token_mask: torch.Tensor | None,
    output: torch.Tensor,
    *,
    eps: float,
    streams: int = 4,
    hidden_size: int | None = None,
) -> None:
    streams = int(streams)
    resolved_hidden = (
        int(state.shape[1]) // streams if hidden_size is None else int(hidden_size)
    )
    block_out = int(b0.shape[1])
    aligned = all(
        (t.data_ptr() & 15) == 0 for t in (state, b0, b1, b2, b3, norm_weights, output)
    )
    vectorized = (
        aligned
        and (resolved_hidden % _EngramMixBlocks4._PACK_ELEMENTS == 0)
        and (block_out % _EngramMixBlocks4._PACK_ELEMENTS == 0)
    )
    key = (
        "engram_mix_blocks4",
        streams,
        resolved_hidden,
        block_out,
        token_mask is not None,
        vectorized,
    )
    _run(
        key,
        _EngramMixBlocks4(
            streams,
            resolved_hidden,
            block_out,
            token_mask is not None,
            vectorized=vectorized,
        ),
        (
            state,
            b0,
            b1,
            b2,
            b3,
            norm_weights,
            state if token_mask is None else token_mask,
            output,
        ),
        eps=eps,
        runtime_ints=(int(state.shape[0]),),
    )


def pointwise(
    operation: str,
    left: torch.Tensor,
    right: torch.Tensor,
    output: torch.Tensor,
    *,
    width: int = 1,
    limit: float = float("inf"),
    round_silu: bool = False,
) -> None:
    key = (
        operation,
        str(left.dtype),
        str(right.dtype),
        str(output.dtype),
        int(width),
        None if limit == float("inf") else float(limit),
        bool(round_silu),
    )
    _run(
        key,
        _Pointwise(operation, _POINTER_DTYPES[output.dtype], width, limit, round_silu),
        (left, right, output),
        runtime_int64s=(int(output.numel()),),
    )


def clear_caches() -> None:
    with _LOCK:
        _CACHE.clear()
        _WARMED.clear()


__all__ = [
    "clear_caches",
    "combine",
    "combine_norm",
    "compile_fused_post_engram_mix_blocks4",
    "engram_mix",
    "engram_mix_blocks4",
    "fused_post_engram_mix_blocks4",
    "gate_mean",
    "grouped_rmsnorm",
    "scaled_silu",
    "supports_engram_mix_blocks4",
    "supports_fused_post_engram_mix_blocks4",
]
