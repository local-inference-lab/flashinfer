"""Procedural NPK to E4M3 decode shared by the monolithic and split P8 kernels.

The state law, its CPU reference and the two window-extraction laws live in
:mod:`b12x.moe._shared.kernels.npk_state_law`; this module keeps the P8
kernels' names and selects the three-word ring extraction, which K5 needs and
which reduces to the two-word funnel at K3 and K4.

The multiplier, mask and xor constants and the 16-bit window state follow
ExLlamaV3's procedural trellis decoder. The procedural NPK law adds the alpha-2
half2 compander followed by a native ties-to-even finite E4M3 conversion,
returned directly in QMMA B-register order. No weight matrix and no runtime
codebook table are materialized.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, Uint64, dsl_user_op

from b12x._lib.intrinsics.atomics import ld_shared_u32
from b12x._lib.intrinsics.constants import _TRELLIS_MASK, _TRELLIS_MCG, _TRELLIS_OR
from b12x._lib.intrinsics.memory import cp_async4_shared_global, get_ptr_as_int64
from b12x._lib.intrinsics.mma import e2m1x8_to_qmma_e2m1x8
from b12x.moe._shared.kernels.npk_state_law import (
    _E2M1_PREGAIN_F32_HEX,
    _PAIR_MIX_MULTIPLIER,
    _PAIR_MIX_OFFSET,
    _npk_projection_tail_ptx,
    _resolve_static_npk_alphabet,
    npk_decode_ring3,
    npk_pair_words_both,
    npk_pair_words_both_4rate,
    npk_pair_words_both_p25,
    packed_decode_npk_to_e4m3x8,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import (
    _w4a8_trellis_pair_words_both as _sqg_pair_words_both,
    _w4a8_trellis_lane_geom,
)
from b12x.moe._shared.kernels.trellis_ring import trellis128_pair_lane_geom


@cute.jit
def _npk_decode_both(
    smem_base, base, ia, ib, s2, bits, alphabet: cutlass.Constexpr[str] = "e4m3"
):
    """Decode one K16 window's E4M3x4 words for both n8 halves.

    The ring law reads the third ring word at K5 and reproduces the two-word
    funnel at K3 and K4; see ``npk_state_law.npk_ring3_windows``.
    """

    return npk_decode_ring3(smem_base, base, ia, ib, s2, bits, alphabet)


@cute.jit
def _npk_pair_words_both(
    smem_base, lane, base0, base1, ia, ib, s2, bits, alphabet: cutlass.Constexpr[str] = "e4m3"
):
    return npk_pair_words_both(smem_base, lane, base0, base1, ia, ib, s2, bits, alphabet)


@cute.jit
def _npk_pair_words_both_p25(
    smem_base, lane, base0, base1, ia, ib, s2, alphabet: cutlass.Constexpr[str] = "e4m3"
):
    return npk_pair_words_both_p25(smem_base, lane, base0, base1, ia, ib, s2, alphabet)


@cute.jit
def w4a8_trellis_pair_words_dispatch(
    smem_base,
    lane,
    base0,
    base1,
    ia,
    ib,
    s2,
    bits,
    lut_addr,
    lut_in_smem=True,
    direct_lut=False,
    alphabet: cutlass.Constexpr[str] = "e4m3",
):
    """Dispatch SQG or table-free NPK using compile-time LUT mode flags."""

    if cutlass.const_expr(not lut_in_smem and not direct_lut):
        return _npk_pair_words_both(smem_base, lane, base0, base1, ia, ib, s2, bits, alphabet)
    return _sqg_pair_words_both(
        smem_base,
        lane,
        base0,
        base1,
        ia,
        ib,
        s2,
        bits,
        lut_addr,
        lut_in_smem,
        direct_lut,
    )


@cute.jit
def w4a8_trellis_pair_words_rate_dispatch(
    smem_base,
    lane,
    base0,
    base1,
    ia,
    ib,
    s2,
    symbol_bits,
    operands_per_symbol,
    alphabet: cutlass.Constexpr[str] = "e4m3",
):
    """Dispatch the table-free decoder for scalar and pair rate descriptors."""

    if cutlass.const_expr(int(operands_per_symbol) == 2):
        return _npk_pair_words_both_p25(smem_base, lane, base0, base1, ia, ib, s2, alphabet)
    return npk_pair_words_both(smem_base, lane, base0, base1, ia, ib, s2, symbol_bits, alphabet)


@cute.jit
def w4a8_trellis_task_lane_geom(lane, rate_code):
    """Ring geometry for one task's 4-rate runtime rate code (0=k2, 1=p25, 2=k3, 3=k4).

    Two-word funnel geometry covers only rate codes 0..3; K5 (rate_code=4) needs
    three-word ring extraction and is rejected for ``per_expert_rates=True``.
    """

    pair = trellis128_pair_lane_geom(lane, 0, 4)
    scalar2 = _w4a8_trellis_lane_geom(lane, 2)
    scalar3 = _w4a8_trellis_lane_geom(lane, 3)
    scalar4 = _w4a8_trellis_lane_geom(lane, 4)
    ia, ib, s2 = scalar3
    if rate_code == Int32(3):
        ia, ib, s2 = scalar4
    if rate_code == Int32(1):
        ia, ib, s2 = pair
    if rate_code == Int32(0):
        ia, ib, s2 = scalar2
    return ia, ib, s2


@cute.jit
def w4a8_trellis_task_tile_u32(rate_code):
    """Stream tile width, in uint32 words, for a 4-rate runtime code (0=k2, 1=p25, 2=k3, 3=k4)."""

    width = Int32(24)
    if rate_code == Int32(0):
        width = Int32(16)
    if rate_code == Int32(1):
        width = Int32(20)
    if rate_code == Int32(3):
        width = Int32(32)
    return width


@dsl_user_op
def packed_decode_npk_k2_fast_to_e4m3x8(
    a, b, s2, alphabet: str = "e4m3", *, loc=None, ip=None
):
    """Single-word K2 procedural-NPK decode to E4M3x8 (30-bit span fits in win_a)."""

    multiplier = f"{_TRELLIS_MCG:#010x}"
    mask = f"{_TRELLIS_MASK:#010x}"
    or_operand = f"{_TRELLIS_OR:#010x}"
    tail_ptx = _npk_projection_tail_ptx(_resolve_static_npk_alphabet(alphabet, is_k4=False))
    asm = f"""
        {{
            .reg .b32 win_a, w0,w1,w2,w3,w4,w5,w6,w7, lo, hi, M;
            .reg .b32 h01,h23,h45,h67;
            .reg .b16 e01,e23,e45,e67;
            shf.r.wrap.b32 win_a, $3, $2, $4;
            mov.b32 M, {multiplier};
            prmt.b32 w7, win_a, 0, 0x4410;
            shl.b32 w6, win_a, 14; shr.u32 w6, w6, 16;
            shr.u32 w5, win_a, 4;  and.b32 w5, w5, 0xffff;
            shl.b32 w4, win_a, 10; shr.u32 w4, w4, 16;
            prmt.b32 w3, win_a, 0, 0x4421;
            shl.b32 w2, win_a, 6;  shr.u32 w2, w2, 16;
            shr.u32 w1, win_a, 12; and.b32 w1, w1, 0xffff;
            shl.b32 w0, win_a, 2;  shr.u32 w0, w0, 16;
            mul.lo.u32 w0, w0, M; lop3.b32 w0, w0, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w1, w1, M; lop3.b32 w1, w1, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w2, w2, M; lop3.b32 w2, w2, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w3, w3, M; lop3.b32 w3, w3, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w4, w4, M; lop3.b32 w4, w4, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w5, w5, M; lop3.b32 w5, w5, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w6, w6, M; lop3.b32 w6, w6, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w7, w7, M; lop3.b32 w7, w7, {mask}, {or_operand}, 0x6a;
            prmt.b32 lo, w0, w1, 0x5410; prmt.b32 hi, w0, w1, 0x7632; add.rn.f16x2 h01, lo, hi;
            prmt.b32 lo, w2, w3, 0x5410; prmt.b32 hi, w2, w3, 0x7632; add.rn.f16x2 h23, lo, hi;
            prmt.b32 lo, w4, w5, 0x5410; prmt.b32 hi, w4, w5, 0x7632; add.rn.f16x2 h45, lo, hi;
            prmt.b32 lo, w6, w7, 0x5410; prmt.b32 hi, w6, w7, 0x7632; add.rn.f16x2 h67, lo, hi;
            {tail_ptx}
            mov.b32 $0, {{e01, e23}};
            mov.b32 $1, {{e45, e67}};
        }}
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,r,r,r",
        has_side_effects=False,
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
def packed_decode_npk_p25_fast_to_e4m3x8(
    a, b, s2, alphabet: str = "e4m3", *, loc=None, ip=None
):
    """Single-word P25 pair-rate procedural-NPK decode to E4M3x8."""

    multiplier = f"{_TRELLIS_MCG:#010x}"
    mask = f"{_TRELLIS_MASK:#010x}"
    or_operand = f"{_TRELLIS_OR:#010x}"
    tail_ptx = _npk_projection_tail_ptx(_resolve_static_npk_alphabet(alphabet, is_k4=False))
    asm = f"""
        {{
            .reg .b32 win_a, w0,w1,w2,w3,w4,w5,w6,w7, lo, hi, M, A, C;
            .reg .b32 h01,h23,h45,h67;
            .reg .b16 e01,e23,e45,e67;
            shf.r.wrap.b32 win_a, $3, $2, $4;
            mov.b32 M, {multiplier};
            mov.b32 A, {_PAIR_MIX_MULTIPLIER};
            mov.b32 C, {_PAIR_MIX_OFFSET};
            prmt.b32 w6, win_a, 0, 0x4410;
            shl.b32 w4, win_a, 11; shr.u32 w4, w4, 16;
            shr.u32 w2, win_a, 10; and.b32 w2, w2, 0xffff;
            shl.b32 w0, win_a, 1;  shr.u32 w0, w0, 16;
            mad.lo.u32 w1, w0, A, C; prmt.b32 w1, w1, 0, 0x4410;
            mad.lo.u32 w3, w2, A, C; and.b32 w3, w3, 0xffff;
            mad.lo.u32 w5, w4, A, C; prmt.b32 w5, w5, 0, 0x4410;
            mad.lo.u32 w7, w6, A, C; and.b32 w7, w7, 0xffff;
            mul.lo.u32 w0, w0, M; lop3.b32 w0, w0, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w1, w1, M; lop3.b32 w1, w1, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w2, w2, M; lop3.b32 w2, w2, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w3, w3, M; lop3.b32 w3, w3, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w4, w4, M; lop3.b32 w4, w4, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w5, w5, M; lop3.b32 w5, w5, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w6, w6, M; lop3.b32 w6, w6, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w7, w7, M; lop3.b32 w7, w7, {mask}, {or_operand}, 0x6a;
            prmt.b32 lo, w0, w1, 0x5410; prmt.b32 hi, w0, w1, 0x7632; add.rn.f16x2 h01, lo, hi;
            prmt.b32 lo, w2, w3, 0x5410; prmt.b32 hi, w2, w3, 0x7632; add.rn.f16x2 h23, lo, hi;
            prmt.b32 lo, w4, w5, 0x5410; prmt.b32 hi, w4, w5, 0x7632; add.rn.f16x2 h45, lo, hi;
            prmt.b32 lo, w6, w7, 0x5410; prmt.b32 hi, w6, w7, 0x7632; add.rn.f16x2 h67, lo, hi;
            {tail_ptx}
            mov.b32 $0, {{e01, e23}};
            mov.b32 $1, {{e45, e67}};
        }}
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,r,r,r",
        has_side_effects=False,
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
def packed_decode_npk_scalar_fast_to_e4m3x8(
    a, b, s2, bits: int, alphabet: str = "e4m3", *, loc=None, ip=None
):
    """Constant-rate K3/K4 procedural-NPK decode to E4M3x8 with shf.r.wrap."""

    bits = int(bits)
    if bits not in (3, 4):
        raise ValueError(
            f"constant-rate fast scalar NPK decode supports K3/K4 only, got K{bits}"
        )
    multiplier = f"{_TRELLIS_MCG:#010x}"
    mask = f"{_TRELLIS_MASK:#010x}"
    or_operand = f"{_TRELLIS_OR:#010x}"
    tail_ptx = _npk_projection_tail_ptx(_resolve_static_npk_alphabet(alphabet, is_k4=(bits == 4)))
    asm = f"""
        {{
            .reg .b32 win_a, win_b, t, _unused;
            .reg .b64 m64;
            .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7, lo, hi, M;
            .reg .b32 h01,h23,h45,h67;
            .reg .b16 e01,e23,e45,e67;
            shf.r.wrap.b32 win_a, $3, $2, $4;
            add.u32 t, $4, {4 * bits};
            mov.b64 m64, {{$3, $2}};
            shr.u64 m64, m64, t;
            mov.b64 {{win_b, _unused}}, m64;
            mov.b32 M, {multiplier};
            and.b32 w7, win_a, 0xffff;
            shr.u32 w6, win_a, {bits};     and.b32 w6, w6, 0xffff;
            shr.u32 w5, win_a, {2 * bits}; and.b32 w5, w5, 0xffff;
            shr.u32 w4, win_a, {3 * bits}; and.b32 w4, w4, 0xffff;
            and.b32 w3, win_b, 0xffff;
            shr.u32 w2, win_b, {bits};     and.b32 w2, w2, 0xffff;
            shr.u32 w1, win_b, {2 * bits}; and.b32 w1, w1, 0xffff;
            shr.u32 w0, win_b, {3 * bits}; and.b32 w0, w0, 0xffff;
            mul.lo.u32 w0, w0, M; lop3.b32 w0, w0, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w1, w1, M; lop3.b32 w1, w1, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w2, w2, M; lop3.b32 w2, w2, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w3, w3, M; lop3.b32 w3, w3, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w4, w4, M; lop3.b32 w4, w4, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w5, w5, M; lop3.b32 w5, w5, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w6, w6, M; lop3.b32 w6, w6, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w7, w7, M; lop3.b32 w7, w7, {mask}, {or_operand}, 0x6a;
            prmt.b32 lo, w0, w1, 0x5410; prmt.b32 hi, w0, w1, 0x7632; add.rn.f16x2 h01, lo, hi;
            prmt.b32 lo, w2, w3, 0x5410; prmt.b32 hi, w2, w3, 0x7632; add.rn.f16x2 h23, lo, hi;
            prmt.b32 lo, w4, w5, 0x5410; prmt.b32 hi, w4, w5, 0x7632; add.rn.f16x2 h45, lo, hi;
            prmt.b32 lo, w6, w7, 0x5410; prmt.b32 hi, w6, w7, 0x7632; add.rn.f16x2 h67, lo, hi;
            {tail_ptx}
            mov.b32 $0, {{e01, e23}};
            mov.b32 $1, {{e45, e67}};
        }}
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,r,r,r",
        has_side_effects=False,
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
def packed_decode_npk_scalar32_fast_to_e4m3x8(
    a, b, s2, s2_b, from_hi, bits: int, alphabet: str = "e4m3", *, loc=None, ip=None
):
    """32-bit-only constant-rate K3/K4 procedural-NPK decode to E4M3x8 (no 64-bit shr.u64)."""

    bits = int(bits)
    if bits not in (3, 4):
        raise ValueError(
            f"constant-rate fast scalar NPK decode supports K3/K4 only, got K{bits}"
        )
    multiplier = f"{_TRELLIS_MCG:#010x}"
    mask = f"{_TRELLIS_MASK:#010x}"
    or_operand = f"{_TRELLIS_OR:#010x}"
    tail_ptx = _npk_projection_tail_ptx(_resolve_static_npk_alphabet(alphabet, is_k4=(bits == 4)))
    w5_extract = (
        "prmt.b32 w5, win_a, 0, 0x4421;"
        if bits == 4
        else f"shr.u32 w5, win_a, {2 * bits}; and.b32 w5, w5, 0xffff;"
    )
    w1_extract = (
        "prmt.b32 w1, win_b, 0, 0x4421;"
        if bits == 4
        else f"shr.u32 w1, win_b, {2 * bits}; and.b32 w1, w1, 0xffff;"
    )
    asm = f"""
        {{
            .reg .pred p_hi;
            .reg .b32 win_a, win_b, lo_w, hi_w;
            .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7, lo, hi, M;
            .reg .b32 h01,h23,h45,h67;
            .reg .b16 e01,e23,e45,e67;
            setp.ne.b32 p_hi, $6, 0;
            selp.b32 lo_w, $2, $3, p_hi;
            selp.b32 hi_w, 0,  $2, p_hi;
            shf.r.wrap.b32 win_a, $3, $2, $4;
            shf.r.wrap.b32 win_b, lo_w, hi_w, $5;
            mov.b32 M, {multiplier};
            prmt.b32 w7, win_a, 0, 0x4410;
            shl.b32 w6, win_a, {16 - bits};     shr.u32 w6, w6, 16;
            {w5_extract}
            shl.b32 w4, win_a, {16 - 3 * bits}; shr.u32 w4, w4, 16;
            prmt.b32 w3, win_b, 0, 0x4410;
            shl.b32 w2, win_b, {16 - bits};     shr.u32 w2, w2, 16;
            {w1_extract}
            shl.b32 w0, win_b, {16 - 3 * bits}; shr.u32 w0, w0, 16;
            mul.lo.u32 w0, w0, M; lop3.b32 w0, w0, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w1, w1, M; lop3.b32 w1, w1, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w2, w2, M; lop3.b32 w2, w2, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w3, w3, M; lop3.b32 w3, w3, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w4, w4, M; lop3.b32 w4, w4, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w5, w5, M; lop3.b32 w5, w5, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w6, w6, M; lop3.b32 w6, w6, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w7, w7, M; lop3.b32 w7, w7, {mask}, {or_operand}, 0x6a;
            prmt.b32 lo, w0, w1, 0x5410; prmt.b32 hi, w0, w1, 0x7632; add.rn.f16x2 h01, lo, hi;
            prmt.b32 lo, w2, w3, 0x5410; prmt.b32 hi, w2, w3, 0x7632; add.rn.f16x2 h23, lo, hi;
            prmt.b32 lo, w4, w5, 0x5410; prmt.b32 hi, w4, w5, 0x7632; add.rn.f16x2 h45, lo, hi;
            prmt.b32 lo, w6, w7, 0x5410; prmt.b32 hi, w6, w7, 0x7632; add.rn.f16x2 h67, lo, hi;
            {tail_ptx}
            mov.b32 $0, {{e01, e23}};
            mov.b32 $1, {{e45, e67}};
        }}
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
            Int32(s2_b).ir_value(loc=loc, ip=ip),
            Int32(from_hi).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,r,r,r,r,r",
        has_side_effects=False,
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
def w4a8_trellis_lane_geom_fixed_rate(lane, rate_code_const: cutlass.Constexpr[int]):
    """Compile-time specialized ring geometry for one rate code (0=k2, 1=p25, 2=k3, 3=k4)."""

    if cutlass.const_expr(int(rate_code_const) == 0):
        return _w4a8_trellis_lane_geom(lane, 2)
    if cutlass.const_expr(int(rate_code_const) == 1):
        return trellis128_pair_lane_geom(lane, 0, 4)
    if cutlass.const_expr(int(rate_code_const) == 2):
        return _w4a8_trellis_lane_geom(lane, 3)
    if cutlass.const_expr(int(rate_code_const) == 3):
        return _w4a8_trellis_lane_geom(lane, 4)
    raise ValueError(
        f"unsupported fixed-rate code {int(rate_code_const)!r}; "
        "expected 0 (k2), 1 (p25), 2 (k3), or 3 (k4)"
    )


@cute.jit
def w4a8_trellis_lane_geom_fast_fixed_rate(
    lane, rate_code_const: cutlass.Constexpr[int]
):
    """Hoisted lane geometry returning (ia, ib, s2, s2_b, from_hi) for 32-bit funnel decode."""

    ia, ib, s2 = w4a8_trellis_lane_geom_fixed_rate(lane, rate_code_const)
    s2_b = s2
    from_hi = Int32(0)
    if cutlass.const_expr(int(rate_code_const) == 2):
        s2_b = s2 + Int32(12)
        if s2_b >= Int32(32):
            from_hi = Int32(1)
    elif cutlass.const_expr(int(rate_code_const) == 3):
        s2_b = s2 + Int32(16)
        if s2_b >= Int32(32):
            from_hi = Int32(1)
    return ia, ib, s2, s2_b, from_hi


@cute.jit
def w4a8_trellis_prefetch_pair_u32(smem_base, base0, base1, ia, ib):
    """Issue all four shared-memory loads of a K32 B pair together to hide MIO latency."""

    a0 = Uint32(ld_shared_u32(smem_base + ((base0 + ia) << Int32(2))))
    b0 = Uint32(ld_shared_u32(smem_base + ((base0 + ib) << Int32(2))))
    a1 = Uint32(ld_shared_u32(smem_base + ((base1 + ia) << Int32(2))))
    b1 = Uint32(ld_shared_u32(smem_base + ((base1 + ib) << Int32(2))))
    return a0, b0, a1, b1


@cute.jit
def w4a8_trellis_decode_prefetched_fixed_rate(
    a0,
    b0,
    a1,
    b1,
    lane,
    s2,
    s2_b,
    from_hi,
    rate_code_const: cutlass.Constexpr[int],
    alphabet: cutlass.Constexpr[str] = "e4m3",
):
    """Decode prefetched shared-memory trellis words into QMMA B-register pairs."""

    if cutlass.const_expr(int(rate_code_const) == 0):
        own_lo, own_hi = packed_decode_npk_k2_fast_to_e4m3x8(a0, b0, s2, str(alphabet))
        send_lo, send_hi = packed_decode_npk_k2_fast_to_e4m3x8(a1, b1, s2, str(alphabet))
    elif cutlass.const_expr(int(rate_code_const) == 1):
        own_lo, own_hi = packed_decode_npk_p25_fast_to_e4m3x8(a0, b0, s2, str(alphabet))
        send_lo, send_hi = packed_decode_npk_p25_fast_to_e4m3x8(a1, b1, s2, str(alphabet))
    elif cutlass.const_expr(int(rate_code_const) == 2):
        own_lo, own_hi = packed_decode_npk_scalar32_fast_to_e4m3x8(
            a0, b0, s2, s2_b, from_hi, 3, str(alphabet)
        )
        send_lo, send_hi = packed_decode_npk_scalar32_fast_to_e4m3x8(
            a1, b1, s2, s2_b, from_hi, 3, str(alphabet)
        )
    elif cutlass.const_expr(int(rate_code_const) == 3):
        own_lo, own_hi = packed_decode_npk_scalar32_fast_to_e4m3x8(
            a0, b0, s2, s2_b, from_hi, 4, str(alphabet)
        )
        send_lo, send_hi = packed_decode_npk_scalar32_fast_to_e4m3x8(
            a1, b1, s2, s2_b, from_hi, 4, str(alphabet)
        )
    else:
        raise ValueError(
            f"unsupported fixed-rate code {int(rate_code_const)!r}; "
            "expected 0 (k2), 1 (p25), 2 (k3), or 3 (k4)"
        )
    peer_lo = Uint32(cute.arch.shuffle_sync_bfly(send_lo, offset=2))
    peer_hi = Uint32(cute.arch.shuffle_sync_bfly(send_hi, offset=2))
    return own_lo, peer_lo, own_hi, peer_hi


def _npk_e2m1x8_tail_ptx() -> str:
    """Bit-exact (0/65536 diffs on SM120) HMUL2+HFMA2+F2FP E2M1x8 packed tail.

    Replaces 8x cvt.f32.f16 + 8x mul.rn.f32 + 12x F2FP (28 heavy ops) with
    4x mul.rn.f16x2(0x3d9a) + 4x fma.rn.f16x2(0x8f78) + 4x cvt.e2m1x2.f16x2 (12 ops).
    """

    return (
        "{\n"
        "                .reg .b32 _c1, _c2, _t0, _t1, _t2, _t3;\n"
        "                .reg .b8 _q0, _q1, _q2, _q3;\n"
        "                mov.b32 _c1, 0x3d9a3d9a;\n"
        "                mov.b32 _c2, 0x8f788f78;\n"
        "                mul.rn.f16x2 _t0, h01, _c1; fma.rn.f16x2 h01, h01, _c2, _t0; cvt.rn.satfinite.e2m1x2.f16x2 _q0, h01;\n"
        "                mul.rn.f16x2 _t1, h23, _c1; fma.rn.f16x2 h23, h23, _c2, _t1; cvt.rn.satfinite.e2m1x2.f16x2 _q1, h23;\n"
        "                mul.rn.f16x2 _t2, h45, _c1; fma.rn.f16x2 h45, h45, _c2, _t2; cvt.rn.satfinite.e2m1x2.f16x2 _q2, h45;\n"
        "                mul.rn.f16x2 _t3, h67, _c1; fma.rn.f16x2 h67, h67, _c2, _t3; cvt.rn.satfinite.e2m1x2.f16x2 _q3, h67;\n"
        "                mov.b32 $0, {_q0, _q1, _q2, _q3};\n"
        "            }"
    )


@dsl_user_op
def packed_decode_npk_k2_fast_to_e2m1x8(a, b, s2, *, loc=None, ip=None):
    """Single-word K2 procedural-NPK decode directly to packed E2M1x8 (1 u32)."""

    multiplier = f"{_TRELLIS_MCG:#010x}"
    mask = f"{_TRELLIS_MASK:#010x}"
    or_operand = f"{_TRELLIS_OR:#010x}"
    tail_ptx = _npk_e2m1x8_tail_ptx()
    asm = f"""
        {{
            .reg .b32 win_a, s2, s4, s6, w0,w1,w2,w3,w4,w5,w6,w7, lo, hi, M;
            .reg .b32 h01,h23,h45,h67;
            shf.r.wrap.b32 win_a, $2, $1, $3;
            mov.b32 M, {multiplier};
            shr.u32 s2, win_a, 2;
            shr.u32 s4, win_a, 4;
            shr.u32 s6, win_a, 6;
            prmt.b32 w7, win_a, 0, 0x4410;
            prmt.b32 w3, win_a, 0, 0x4421;
            prmt.b32 w6, s2,    0, 0x4410;
            prmt.b32 w2, s2,    0, 0x4421;
            prmt.b32 w5, s4,    0, 0x4410;
            prmt.b32 w1, s4,    0, 0x4421;
            prmt.b32 w4, s6,    0, 0x4410;
            prmt.b32 w0, s6,    0, 0x4421;
            mul.lo.u32 w0, w0, M; lop3.b32 w0, w0, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w1, w1, M; lop3.b32 w1, w1, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w2, w2, M; lop3.b32 w2, w2, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w3, w3, M; lop3.b32 w3, w3, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w4, w4, M; lop3.b32 w4, w4, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w5, w5, M; lop3.b32 w5, w5, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w6, w6, M; lop3.b32 w6, w6, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w7, w7, M; lop3.b32 w7, w7, {mask}, {or_operand}, 0x6a;
            prmt.b32 lo, w0, w1, 0x5410; prmt.b32 hi, w0, w1, 0x7632; add.rn.f16x2 h01, lo, hi;
            prmt.b32 lo, w2, w3, 0x5410; prmt.b32 hi, w2, w3, 0x7632; add.rn.f16x2 h23, lo, hi;
            prmt.b32 lo, w4, w5, 0x5410; prmt.b32 hi, w4, w5, 0x7632; add.rn.f16x2 h45, lo, hi;
            prmt.b32 lo, w6, w7, 0x5410; prmt.b32 hi, w6, w7, 0x7632; add.rn.f16x2 h67, lo, hi;
            {tail_ptx}
        }}
    """
    res = llvm.inline_asm(
        T.i32(),
        [
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def packed_decode_npk_p25_fast_to_e2m1x8(a, b, s2, *, loc=None, ip=None):
    """Single-word P25 pair-rate procedural-NPK decode directly to packed E2M1x8 (1 u32)."""

    multiplier = f"{_TRELLIS_MCG:#010x}"
    mask = f"{_TRELLIS_MASK:#010x}"
    or_operand = f"{_TRELLIS_OR:#010x}"
    tail_ptx = _npk_e2m1x8_tail_ptx()
    asm = f"""
        {{
            .reg .b32 win_a, w0,w1,w2,w3,w4,w5,w6,w7, lo, hi, M, A, C;
            .reg .b32 h01,h23,h45,h67;
            shf.r.wrap.b32 win_a, $2, $1, $3;
            mov.b32 M, {multiplier};
            mov.b32 A, {_PAIR_MIX_MULTIPLIER};
            mov.b32 C, {_PAIR_MIX_OFFSET};
            prmt.b32 w6, win_a, 0, 0x4410;
            shl.b32 w4, win_a, 11; shr.u32 w4, w4, 16;
            shr.u32 w2, win_a, 10; and.b32 w2, w2, 0xffff;
            shl.b32 w0, win_a, 1;  shr.u32 w0, w0, 16;
            mad.lo.u32 w1, w0, A, C; prmt.b32 w1, w1, 0, 0x4410;
            mad.lo.u32 w3, w2, A, C; and.b32 w3, w3, 0xffff;
            mad.lo.u32 w5, w4, A, C; prmt.b32 w5, w5, 0, 0x4410;
            mad.lo.u32 w7, w6, A, C; and.b32 w7, w7, 0xffff;
            mul.lo.u32 w0, w0, M; lop3.b32 w0, w0, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w1, w1, M; lop3.b32 w1, w1, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w2, w2, M; lop3.b32 w2, w2, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w3, w3, M; lop3.b32 w3, w3, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w4, w4, M; lop3.b32 w4, w4, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w5, w5, M; lop3.b32 w5, w5, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w6, w6, M; lop3.b32 w6, w6, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w7, w7, M; lop3.b32 w7, w7, {mask}, {or_operand}, 0x6a;
            prmt.b32 lo, w0, w1, 0x5410; prmt.b32 hi, w0, w1, 0x7632; add.rn.f16x2 h01, lo, hi;
            prmt.b32 lo, w2, w3, 0x5410; prmt.b32 hi, w2, w3, 0x7632; add.rn.f16x2 h23, lo, hi;
            prmt.b32 lo, w4, w5, 0x5410; prmt.b32 hi, w4, w5, 0x7632; add.rn.f16x2 h45, lo, hi;
            prmt.b32 lo, w6, w7, 0x5410; prmt.b32 hi, w6, w7, 0x7632; add.rn.f16x2 h67, lo, hi;
            {tail_ptx}
        }}
    """
    res = llvm.inline_asm(
        T.i32(),
        [
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def packed_decode_npk_scalar32_fast_to_e2m1x8(
    a, b, s2, s2_b, from_hi, bits: int, *, loc=None, ip=None
):
    """32-bit-only constant-rate K3/K4 procedural-NPK decode directly to packed E2M1x8 (1 u32)."""

    bits = int(bits)
    multiplier = f"{_TRELLIS_MCG:#010x}"
    mask = f"{_TRELLIS_MASK:#010x}"
    or_operand = f"{_TRELLIS_OR:#010x}"
    tail_ptx = _npk_e2m1x8_tail_ptx()
    w5_extract = (
        "prmt.b32 w5, win_a, 0, 0x4421;"
        if bits == 4
        else f"shr.u32 w5, win_a, {2 * bits}; and.b32 w5, w5, 0xffff;"
    )
    w1_extract = (
        "prmt.b32 w1, win_b, 0, 0x4421;"
        if bits == 4
        else f"shr.u32 w1, win_b, {2 * bits}; and.b32 w1, w1, 0xffff;"
    )
    asm = f"""
        {{
            .reg .pred p_hi;
            .reg .b32 win_a, win_b, lo_w, hi_w;
            .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7, lo, hi, M;
            .reg .b32 h01,h23,h45,h67;
            setp.ne.b32 p_hi, $5, 0;
            selp.b32 lo_w, $1, $2, p_hi;
            selp.b32 hi_w, 0,  $1, p_hi;
            shf.r.wrap.b32 win_a, $2, $1, $3;
            shf.r.wrap.b32 win_b, lo_w, hi_w, $4;
            mov.b32 M, {multiplier};
            prmt.b32 w7, win_a, 0, 0x4410;
            shl.b32 w6, win_a, {16 - bits};     shr.u32 w6, w6, 16;
            {w5_extract}
            shl.b32 w4, win_a, {16 - 3 * bits}; shr.u32 w4, w4, 16;
            prmt.b32 w3, win_b, 0, 0x4410;
            shl.b32 w2, win_b, {16 - bits};     shr.u32 w2, w2, 16;
            {w1_extract}
            shl.b32 w0, win_b, {16 - 3 * bits}; shr.u32 w0, w0, 16;
            mul.lo.u32 w0, w0, M; lop3.b32 w0, w0, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w1, w1, M; lop3.b32 w1, w1, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w2, w2, M; lop3.b32 w2, w2, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w3, w3, M; lop3.b32 w3, w3, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w4, w4, M; lop3.b32 w4, w4, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w5, w5, M; lop3.b32 w5, w5, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w6, w6, M; lop3.b32 w6, w6, {mask}, {or_operand}, 0x6a;
            mul.lo.u32 w7, w7, M; lop3.b32 w7, w7, {mask}, {or_operand}, 0x6a;
            prmt.b32 lo, w0, w1, 0x5410; prmt.b32 hi, w0, w1, 0x7632; add.rn.f16x2 h01, lo, hi;
            prmt.b32 lo, w2, w3, 0x5410; prmt.b32 hi, w2, w3, 0x7632; add.rn.f16x2 h23, lo, hi;
            prmt.b32 lo, w4, w5, 0x5410; prmt.b32 hi, w4, w5, 0x7632; add.rn.f16x2 h45, lo, hi;
            prmt.b32 lo, w6, w7, 0x5410; prmt.b32 hi, w6, w7, 0x7632; add.rn.f16x2 h67, lo, hi;
            {tail_ptx}
        }}
    """
    res = llvm.inline_asm(
        T.i32(),
        [
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
            Int32(s2_b).ir_value(loc=loc, ip=ip),
            Int32(from_hi).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@cute.jit
def w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
    a0,
    b0,
    a1,
    b1,
    lane,
    s2,
    s2_b,
    from_hi,
    rate_code_const: cutlass.Constexpr[int],
):
    """Decode prefetched SMEM trellis words into packed E2M1x8 pair (own_p, peer_p) with 1 shfl."""

    if cutlass.const_expr(int(rate_code_const) == 0):
        own_p = packed_decode_npk_k2_fast_to_e2m1x8(a0, b0, s2)
        send_p = packed_decode_npk_k2_fast_to_e2m1x8(a1, b1, s2)
    elif cutlass.const_expr(int(rate_code_const) == 1):
        own_p = packed_decode_npk_p25_fast_to_e2m1x8(a0, b0, s2)
        send_p = packed_decode_npk_p25_fast_to_e2m1x8(a1, b1, s2)
    elif cutlass.const_expr(int(rate_code_const) == 2):
        own_p = packed_decode_npk_scalar32_fast_to_e2m1x8(a0, b0, s2, s2_b, from_hi, 3)
        send_p = packed_decode_npk_scalar32_fast_to_e2m1x8(a1, b1, s2, s2_b, from_hi, 3)
    else:
        own_p = packed_decode_npk_scalar32_fast_to_e2m1x8(a0, b0, s2, s2_b, from_hi, 4)
        send_p = packed_decode_npk_scalar32_fast_to_e2m1x8(a1, b1, s2, s2_b, from_hi, 4)
    peer_p = Uint32(cute.arch.shuffle_sync_bfly(send_p, offset=2))
    return own_p, peer_p


@cute.jit
def w4a8_trellis_decode_prefetched_fixed_rate_e2m1(
    a0,
    b0,
    a1,
    b1,
    lane,
    s2,
    s2_b,
    from_hi,
    rate_code_const: cutlass.Constexpr[int],
):
    """Decode prefetched SMEM trellis words directly into SM120 QMMA E2M1 B-register pairs."""

    own_p, peer_p = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
        a0, b0, a1, b1, lane, s2, s2_b, from_hi, rate_code_const
    )
    own_lo, own_hi = e2m1x8_to_qmma_e2m1x8(own_p)
    peer_lo, peer_hi = e2m1x8_to_qmma_e2m1x8(peer_p)
    return own_lo, peer_lo, own_hi, peer_hi


@cute.jit
def w4a8_trellis_pair_words_fixed_rate(
    smem_base,
    lane,
    base0,
    base1,
    ia,
    ib,
    s2,
    rate_code_const: cutlass.Constexpr[int],
    alphabet: cutlass.Constexpr[str] = "e4m3",
):
    """Rate-specialized QMMA B-pair decode with zero runtime rate branching."""

    a0 = Uint32(ld_shared_u32(smem_base + ((base0 + ia) << Int32(2))))
    b0 = Uint32(ld_shared_u32(smem_base + ((base0 + ib) << Int32(2))))
    a1 = Uint32(ld_shared_u32(smem_base + ((base1 + ia) << Int32(2))))
    b1 = Uint32(ld_shared_u32(smem_base + ((base1 + ib) << Int32(2))))
    if cutlass.const_expr(int(rate_code_const) == 0):
        e0_lo, e0_hi = packed_decode_npk_k2_fast_to_e4m3x8(a0, b0, s2, str(alphabet))
        e1_lo, e1_hi = packed_decode_npk_k2_fast_to_e4m3x8(a1, b1, s2, str(alphabet))
    elif cutlass.const_expr(int(rate_code_const) == 1):
        e0_lo, e0_hi = packed_decode_npk_p25_fast_to_e4m3x8(a0, b0, s2, str(alphabet))
        e1_lo, e1_hi = packed_decode_npk_p25_fast_to_e4m3x8(a1, b1, s2, str(alphabet))
    elif cutlass.const_expr(int(rate_code_const) == 2):
        e0_lo, e0_hi = packed_decode_npk_scalar_fast_to_e4m3x8(a0, b0, s2, 3, str(alphabet))
        e1_lo, e1_hi = packed_decode_npk_scalar_fast_to_e4m3x8(a1, b1, s2, 3, str(alphabet))
    elif cutlass.const_expr(int(rate_code_const) == 3):
        e0_lo, e0_hi = packed_decode_npk_scalar_fast_to_e4m3x8(a0, b0, s2, 4, str(alphabet))
        e1_lo, e1_hi = packed_decode_npk_scalar_fast_to_e4m3x8(a1, b1, s2, 4, str(alphabet))
    else:
        raise ValueError(
            f"unsupported fixed-rate code {int(rate_code_const)!r}; "
            "expected 0 (k2), 1 (p25), 2 (k3), or 3 (k4)"
        )
    c = lane & Int32(3)
    own_lo, own_hi, send_lo, send_hi = e0_lo, e0_hi, e1_lo, e1_hi
    if c >= Int32(2):
        own_lo, own_hi, send_lo, send_hi = e1_lo, e1_hi, e0_lo, e0_hi
    peer_lo = Uint32(cute.arch.shuffle_sync_bfly(send_lo, offset=2))
    peer_hi = Uint32(cute.arch.shuffle_sync_bfly(send_hi, offset=2))
    return own_lo, peer_lo, own_hi, peer_hi


@dsl_user_op
def _p8_create_l2_evict_first_policy(*, loc=None, ip=None) -> Uint64:
    """Create L2::evict_first cache policy for streaming weight tiles (pure/hoistable)."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [],
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _p8_cp_async4_l2_evict_first(
    smem_addr: Int32, global_addr: Int64, cache_policy: Uint64, *, loc=None, ip=None
):
    """16-byte async global->shared copy with L2::evict_first cache hint."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(global_addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2;",
        "r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def w4a8_stage_trellis_b_tile_fixed_rate(
    tr_u32: cute.Tensor,
    smem_base: Int32,
    tile_base: Int64,
    k16_stride_u32: Int32,
    tile_u32_const: cutlass.Constexpr[int],
    tidx: Int32,
    tcnt: cutlass.Constexpr[int],
    k16_rows: cutlass.Constexpr[int],
):
    """Exact rate-driven cp.async4 staging into compact SMEM (row stride = 8*tile_u32_const).

    Uses L2::evict_first on streaming trellis weights so reusable activations
    (packed_a / intermediate_u32) and route_output remain L2-resident.
    Caller guarantees tile_base..end lies inside tr_u32 (validated on host at load time
    and gated by valid expert_idx + slice < total_slices).
    """

    l2_policy = _p8_create_l2_evict_first_policy()
    span_chunks = 2 * int(tile_u32_const)
    transfers = int(k16_rows) * span_chunks
    if cutlass.const_expr(span_chunks in (40, 48) and transfers > 2048):
        raise ValueError(
            f"fixed-rate magic-divide staging requires transfers <= 2048 for span_chunks={span_chunks}; "
            f"got {transfers}"
        )
    for i in cutlass.range_constexpr((transfers + int(tcnt) - 1) // int(tcnt)):
        idx = tidx + Int32(i * int(tcnt))
        if cutlass.const_expr((i + 1) * int(tcnt) <= transfers):
            if cutlass.const_expr(span_chunks == 32):
                k16_local = idx >> Int32(5)
                chunk = idx & Int32(31)
            elif cutlass.const_expr(span_chunks == 64):
                k16_local = idx >> Int32(6)
                chunk = idx & Int32(63)
            elif cutlass.const_expr(span_chunks == 40):
                k16_local = (idx * Int32(1639)) >> Int32(16)
                chunk = idx - k16_local * Int32(40)
            elif cutlass.const_expr(span_chunks == 48):
                k16_local = (idx * Int32(683)) >> Int32(15)
                chunk = idx - k16_local * Int32(48)
            else:
                k16_local = idx // Int32(span_chunks)
                chunk = idx - k16_local * Int32(span_chunks)
            src = (
                tile_base
                + Int64(k16_local) * Int64(k16_stride_u32)
                + Int64(chunk << Int32(2))
            )
            _p8_cp_async4_l2_evict_first(
                smem_base + (idx << Int32(4)),
                get_ptr_as_int64(tr_u32, src),
                l2_policy,
            )
        elif idx < Int32(transfers):
            if cutlass.const_expr(span_chunks == 32):
                k16_local = idx >> Int32(5)
                chunk = idx & Int32(31)
            elif cutlass.const_expr(span_chunks == 64):
                k16_local = idx >> Int32(6)
                chunk = idx & Int32(63)
            elif cutlass.const_expr(span_chunks == 40):
                k16_local = (idx * Int32(1639)) >> Int32(16)
                chunk = idx - k16_local * Int32(40)
            elif cutlass.const_expr(span_chunks == 48):
                k16_local = (idx * Int32(683)) >> Int32(15)
                chunk = idx - k16_local * Int32(48)
            else:
                k16_local = idx // Int32(span_chunks)
                chunk = idx - k16_local * Int32(span_chunks)
            src = (
                tile_base
                + Int64(k16_local) * Int64(k16_stride_u32)
                + Int64(chunk << Int32(2))
            )
            _p8_cp_async4_l2_evict_first(
                smem_base + (idx << Int32(4)),
                get_ptr_as_int64(tr_u32, src),
                l2_policy,
            )


@cute.jit
def w4a8_trellis_task_pair_words(
    smem_base,
    lane,
    base0,
    base1,
    ia,
    ib,
    s2,
    rate_code,
    allow_k4: cutlass.Constexpr[bool] = False,
    alphabet: cutlass.Constexpr[str] = "e4m3",
):
    """Decode one K32 B pair for one task's 4-rate runtime rate code (0=k2, 1=p25, 2=k3, 3=k4)."""

    return npk_pair_words_both_4rate(
        smem_base, lane, base0, base1, ia, ib, s2, rate_code, alphabet
    )


__all__ = [
    "packed_decode_npk_to_e4m3x8",
    "packed_decode_npk_k2_fast_to_e4m3x8",
    "packed_decode_npk_p25_fast_to_e4m3x8",
    "packed_decode_npk_scalar_fast_to_e4m3x8",
    "packed_decode_npk_scalar32_fast_to_e4m3x8",
    "w4a8_stage_trellis_b_tile_fixed_rate",
    "w4a8_trellis_decode_prefetched_fixed_rate",
    "w4a8_trellis_decode_prefetched_fixed_rate_e2m1",
    "w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed",
    "packed_decode_npk_k2_fast_to_e2m1x8",
    "packed_decode_npk_p25_fast_to_e2m1x8",
    "packed_decode_npk_scalar32_fast_to_e2m1x8",
    "w4a8_trellis_lane_geom_fast_fixed_rate",
    "w4a8_trellis_lane_geom_fixed_rate",
    "w4a8_trellis_pair_words_fixed_rate",
    "w4a8_trellis_prefetch_pair_u32",
    "w4a8_trellis_task_lane_geom",
    "w4a8_trellis_task_pair_words",
    "w4a8_trellis_pair_words_rate_dispatch",
    "w4a8_trellis_pair_words_dispatch",
]
