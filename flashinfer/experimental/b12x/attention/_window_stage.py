"""Paired circular-window gather into FP8 staging storage."""

from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.conversion import cvt_f32x4_to_e4m3x4
from b12x._lib.intrinsics.memory import get_ptr_as_int64, st_global_u32, u32_as_f32


@dsl_user_op
def _invalid_row_trap(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cs_u32(base_ptr: Int64, *, loc=None, ip=None) -> Uint32:
    """Load 32 bits from global memory with streaming (.cs) hint."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cs_v2_u32(
    base_ptr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """Load 64 bits (2 x uint32) from global memory with streaming (.cs) hint."""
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
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _canonicalize_e4m3x4_nan(word: Uint32) -> Uint32:
    """Canonicalize packed E4M3FN -NaN (0xff) lanes to +NaN (0x7f) bit-identically to float round-trip."""
    m = word & (word >> Uint32(1))
    m = m & (m >> Uint32(2))
    m = m & (m >> Uint32(4))
    return word ^ ((m & Uint32(0x01010101)) << Uint32(7))


@cute.jit
def _bf16x4_words_to_e4m3x4(w0: Uint32, w1: Uint32) -> Uint32:
    """Unpack 4 BF16 values from two u32 words, clamp to [-448, 448], and pack to E4M3FNx4."""
    f0 = u32_as_f32(w0 << Uint32(16))
    f1 = u32_as_f32(w0 & Uint32(0xFFFF0000))
    f2 = u32_as_f32(w1 << Uint32(16))
    f3 = u32_as_f32(w1 & Uint32(0xFFFF0000))
    f0 = cutlass.select_(f0 < -448.0, Float32(-448), f0)
    f0 = cutlass.select_(f0 > 448.0, Float32(448), f0)
    f1 = cutlass.select_(f1 < -448.0, Float32(-448), f1)
    f1 = cutlass.select_(f1 > 448.0, Float32(448), f1)
    f2 = cutlass.select_(f2 < -448.0, Float32(-448), f2)
    f2 = cutlass.select_(f2 > 448.0, Float32(448), f2)
    f3 = cutlass.select_(f3 < -448.0, Float32(-448), f3)
    f3 = cutlass.select_(f3 > 448.0, Float32(448), f3)
    return cvt_f32x4_to_e4m3x4(f0, f1, f2, f3)


class WindowStageKernel:
    """Stage each row's history and candidates in position order.

    The history holds ``window`` positions, position ``p`` at slot ``p mod window``.
    Output index ``i`` is position ``max(start - lookback, first_position) + i``.
    ``lookback`` defaults to ``window``; a smaller value stages fewer preceding
    positions from a history that retains more than the consumer reads.
    """

    def __init__(
        self, *, heads, dim, capacity, window, first_position=0, lookback=None
    ):
        lookback = window if lookback is None else lookback
        if dim % 4 or min(heads, dim, capacity, window) <= 0:
            raise ValueError(
                "window staging requires positive geometry and head dimensions divisible by four"
            )
        if type(lookback) is not int or not 0 < lookback <= window:
            raise ValueError(
                "window staging looks back over a positive count of at most the history's positions"
            )
        self.heads, self.dim = heads, dim
        self.capacity, self.window = capacity, window
        self.first_position = first_position
        self.lookback = lookback

    @cute.jit
    def __call__(
        self,
        hk: cute.Tensor,
        hv: cute.Tensor,
        key: cute.Tensor,
        value: cute.Tensor,
        ok: cute.Tensor,
        ov: cute.Tensor,
        starts: cute.Tensor,
        states: cute.Tensor,
        offsets: cute.Tensor,
        lengths: cute.Tensor,
        counts: cute.Tensor,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        vectors = rows * self.capacity * self.heads * (self.dim // 4)
        self.kernel(
            hk, hv, key, value, ok, ov, starts, states, offsets, lengths, counts, rows
        ).launch(
            grid=(cute.ceil_div(vectors, 128), 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        hk: cute.Tensor,
        hv: cute.Tensor,
        key: cute.Tensor,
        value: cute.Tensor,
        ok: cute.Tensor,
        ov: cute.Tensor,
        starts: cute.Tensor,
        states: cute.Tensor,
        offsets: cute.Tensor,
        lengths: cute.Tensor,
        counts: cute.Tensor,
        rows: Int32,
    ):
        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        vector = Int64(bx) * 128 + Int64(tx)
        width = self.heads * self.dim
        element = vector * 4
        row = element // (self.capacity * width)
        if row < Int64(rows):
            position = (element // width) % self.capacity
            channel = element % width
            head = channel // self.dim
            col = channel % self.dim
            start = Int64(starts[row])
            state = Int64(states[row])
            state = cutlass.select_(state < 0, state + Int64(hk.shape[0]), state)
            if (state < 0) | (state >= Int64(hk.shape[0])):
                _invalid_row_trap()
            first = cutlass.max(start - self.lookback, Int64(self.first_position))
            absolute = first + position
            k_offset = (
                row * Int64(ok.stride[0])
                + position * Int64(ok.stride[1])
                + head * Int64(ok.stride[2])
                + col
            )
            v_offset = (
                row * Int64(ov.stride[0])
                + position * Int64(ov.stride[1])
                + head * Int64(ov.stride[2])
                + col
            )
            ok_addr = get_ptr_as_int64(ok, 0) + k_offset
            ov_addr = get_ptr_as_int64(ov, 0) + v_offset
            valid = (lengths[row] > 0) & (absolute < start + Int64(counts[row]))
            if not valid:
                st_global_u32(ok_addr, Uint32(0))
                st_global_u32(ov_addr, Uint32(0))
            elif absolute < start:
                ring = absolute % self.window
                ring = cutlass.select_(ring < 0, ring + self.window, ring)
                hk_elem = (
                    state * Int64(hk.stride[0])
                    + ring * Int64(hk.stride[1])
                    + head * Int64(hk.stride[2])
                    + col
                )
                hv_elem = (
                    state * Int64(hv.stride[0])
                    + ring * Int64(hv.stride[1])
                    + head * Int64(hv.stride[2])
                    + col
                )
                if cutlass.const_expr(hk.element_type == cutlass.Float8E4M3FN):
                    hk_addr = get_ptr_as_int64(hk, 0) + hk_elem
                    hv_addr = get_ptr_as_int64(hv, 0) + hv_elem
                    if ((hk_addr | hv_addr) & Int64(3)) == Int64(0):
                        # Stream read-once history with ld.global.cs while keeping
                        # staged ok/ov stores write-back for immediate attention reads.
                        k_pack = _canonicalize_e4m3x4_nan(_ld_global_cs_u32(hk_addr))
                        v_pack = _canonicalize_e4m3x4_nan(_ld_global_cs_u32(hv_addr))
                        st_global_u32(ok_addr, k_pack)
                        st_global_u32(ov_addr, v_pack)
                    else:
                        kvals, vvals = [], []
                        for i in cutlass.range_constexpr(4):
                            k = Float32(BFloat16(hk[state, ring, head, col + i]))
                            v = Float32(BFloat16(hv[state, ring, head, col + i]))
                            k = cutlass.select_(k < -448.0, Float32(-448), k)
                            k = cutlass.select_(k > 448.0, Float32(448), k)
                            v = cutlass.select_(v < -448.0, Float32(-448), v)
                            v = cutlass.select_(v > 448.0, Float32(448), v)
                            kvals.append(k)
                            vvals.append(v)
                        st_global_u32(ok_addr, cvt_f32x4_to_e4m3x4(*kvals))
                        st_global_u32(ov_addr, cvt_f32x4_to_e4m3x4(*vvals))
                else:
                    hk_addr = get_ptr_as_int64(hk, 0) + hk_elem * Int64(2)
                    hv_addr = get_ptr_as_int64(hv, 0) + hv_elem * Int64(2)
                    if ((hk_addr | hv_addr) & Int64(7)) == Int64(0):
                        kw0, kw1 = _ld_global_cs_v2_u32(hk_addr)
                        vw0, vw1 = _ld_global_cs_v2_u32(hv_addr)
                        st_global_u32(ok_addr, _bf16x4_words_to_e4m3x4(kw0, kw1))
                        st_global_u32(ov_addr, _bf16x4_words_to_e4m3x4(vw0, vw1))
                    else:
                        kvals, vvals = [], []
                        for i in cutlass.range_constexpr(4):
                            k = Float32(BFloat16(hk[state, ring, head, col + i]))
                            v = Float32(BFloat16(hv[state, ring, head, col + i]))
                            k = cutlass.select_(k < -448.0, Float32(-448), k)
                            k = cutlass.select_(k > 448.0, Float32(448), k)
                            v = cutlass.select_(v < -448.0, Float32(-448), v)
                            v = cutlass.select_(v > 448.0, Float32(448), v)
                            kvals.append(k)
                            vvals.append(v)
                        st_global_u32(ok_addr, cvt_f32x4_to_e4m3x4(*kvals))
                        st_global_u32(ov_addr, cvt_f32x4_to_e4m3x4(*vvals))
            else:
                current = cutlass.min(
                    cutlass.max(Int64(offsets[row]) + absolute - start, Int64(0)),
                    Int64(key.shape[0]) - 1,
                )
                k_elem = (
                    current * Int64(key.stride[0]) + head * Int64(key.stride[1]) + col
                )
                v_elem = (
                    current * Int64(value.stride[0])
                    + head * Int64(value.stride[1])
                    + col
                )
                k_addr = get_ptr_as_int64(key, 0) + k_elem * Int64(2)
                v_addr = get_ptr_as_int64(value, 0) + v_elem * Int64(2)
                if ((k_addr | v_addr) & Int64(7)) == Int64(0):
                    kw0, kw1 = _ld_global_cs_v2_u32(k_addr)
                    vw0, vw1 = _ld_global_cs_v2_u32(v_addr)
                    st_global_u32(ok_addr, _bf16x4_words_to_e4m3x4(kw0, kw1))
                    st_global_u32(ov_addr, _bf16x4_words_to_e4m3x4(vw0, vw1))
                else:
                    kvals, vvals = [], []
                    for i in cutlass.range_constexpr(4):
                        k = Float32(key[current, head, col + i])
                        v = Float32(value[current, head, col + i])
                        k = cutlass.select_(k < -448.0, Float32(-448), k)
                        k = cutlass.select_(k > 448.0, Float32(448), k)
                        v = cutlass.select_(v < -448.0, Float32(-448), v)
                        v = cutlass.select_(v > 448.0, Float32(448), v)
                        kvals.append(k)
                        vvals.append(v)
                    st_global_u32(ok_addr, cvt_f32x4_to_e4m3x4(*kvals))
                    st_global_u32(ov_addr, cvt_f32x4_to_e4m3x4(*vvals))
