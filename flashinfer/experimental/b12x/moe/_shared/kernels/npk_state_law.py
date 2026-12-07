"""The procedural-NPK state law, its packed E4M3 decoder, and its CPU reference.

One 16-bit decode window (a t256 ring state) maps to one E4M3 operand byte with
integer arithmetic only: no value table, no shared-memory gather. The law, per
state ``s``:

    w = (s * 0xCBAC1FED) mod 2^32
    x = (w & 0x8FFF8FFF) ^ 0x3B603B60        # PTX lop3, immLut 0x6a
    h = fp16(x & 0xffff) + fp16(x >> 16)     # add.rn.f16x2
    h = h + h                                # alpha-2 compander
    e = cvt.rn.satfinite.e4m3x2.f16x2(h)     # RNE, saturating

The multiplier, mask and or-operand are the same three constants b12x's W4A16
decoder uses (``_lib/intrinsics/trellis.py``
``packed_dequant_trellis_to_half2x4``, ``_lib/intrinsics/constants.py``
``_TRELLIS_MCG``/``_TRELLIS_MASK``/``_TRELLIS_OR``); that decoder widens the
same state law to fp16x2, this one keeps the E4M3 output form the W4A8 QMMA
consumes, so the two share the arithmetic and differ only in the final
conversion.

The law is independent of the trellis rate; what changes with the rate is how a
lane's eight overlapping windows are cut out of the staged t256 ring. Two
extraction laws cover every rate b12x decodes:

``npk_funnel_windows``
    The two-word funnel: the lane's eight-window span (16 + 7*bits bits, so 30
    at K2, 37 at K3, 44 at K4) always fits in the two ring words ``ia``/``ib``.
    This is the same pair ``_w4a8_trellis_window_words`` hands the value-table
    arms, so both codebooks decode the identical windows.

``npk_ring3_windows``
    The K5 three-word ring: at K5 the span is 51 bits and half the lanes start
    deep enough into their first word that it crosses into a third word, which
    the two-word merge cannot see. This law reads the middle ring word too and
    takes each 32-bit window from the 64-bit pair that contains it. Two-word
    lanes reduce to the funnel law exactly (their middle word is their last
    word), so K3 and K4 decode through it unchanged.

``npk_decode_states_reference`` is the same law as a pure-torch CPU reference for
the same 16-bit states, used to pin the device decode bit for bit.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op

from b12x._lib.intrinsics.atomics import ld_shared_u32
from b12x._lib.intrinsics.constants import _TRELLIS_MASK, _TRELLIS_MCG, _TRELLIS_OR
from b12x.moe._shared.kernels.w4a8_trellis_decode import (
    _w4a8_trellis_window_words,
)

from b12x.moe._shared.p8.rates import (
    PAIR_MIX_INCREMENT as _PAIR_MIX_OFFSET,
    PAIR_MIX_MULTIPLIER as _PAIR_MIX_MULTIPLIER,
)

#: Every trellis rate the procedural-NPK law decodes.
NPK_RATES = (2, 3, 4, 5)

# E4M3 finite maximum; ``cvt.rn.satfinite`` clamps to it.
E4M3_MAX = 448.0


# ---------------------------------------------------------------------------
# CPU reference law
# ---------------------------------------------------------------------------


@functools.cache
def _e4m3_positive_grid() -> tuple[torch.Tensor, torch.Tensor]:
    """The 128 non-negative E4M3 values and their payload bytes, ascending."""

    values: list[float] = []
    payloads: list[int] = []
    for exponent in range(16):
        max_mantissa = 6 if exponent == 15 else 7
        for mantissa in range(max_mantissa + 1):
            if exponent == 0:
                value = mantissa * (2.0**-9)
            else:
                value = (1.0 + mantissa / 8.0) * (2.0 ** (exponent - 7))
            values.append(value)
            payloads.append((exponent << 3) | mantissa)
    return (
        torch.tensor(values, dtype=torch.float32),
        torch.tensor(payloads, dtype=torch.int64),
    )


def _e4m3_rne_satfinite(values: torch.Tensor) -> torch.Tensor:
    """Round float32 values to E4M3FN bytes: RNE, saturating, NaN preserved.

    Every input the NPK law produces is a finite fp16 value in [-8, 8], so the
    saturation and NaN arms are unreachable from ``npk_decode_states_reference``;
    they are implemented because ``cvt.rn.satfinite`` defines them.
    """

    grid, payloads = _e4m3_positive_grid()
    grid = grid.to(values.device)
    payloads = payloads.to(values.device)
    nan = torch.isnan(values)
    magnitude = torch.where(nan, torch.zeros_like(values), values.abs())
    clipped = torch.clamp(magnitude, max=E4M3_MAX)
    right = torch.searchsorted(grid, clipped.contiguous(), right=False)
    right = right.clamp(0, grid.numel() - 1)
    left = (right - 1).clamp(min=0)
    left_distance = clipped - grid[left]
    right_distance = grid[right] - clipped
    ties = left_distance == right_distance
    left_even = (payloads[left] & 1) == 0
    choose_left = (left_distance < right_distance) | (ties & left_even)
    payload = torch.where(choose_left, payloads[left], payloads[right])
    payload = payload | torch.where(
        values < 0, torch.full_like(payload, 0x80), torch.zeros_like(payload)
    )
    payload = torch.where(magnitude == 0, torch.zeros_like(payload), payload)
    payload = torch.where(nan, torch.full_like(payload, 0x7F), payload)
    return payload.to(torch.uint8)


def _state_bits(states: torch.Tensor) -> torch.Tensor:
    if states.is_floating_point() or states.is_complex():
        raise TypeError(f"trellis states must be an integer tensor, got {states.dtype}")
    if states.device.type != "cpu":
        raise ValueError(
            f"npk_decode_states_reference is a CPU reference; got {states.device}"
        )
    return states.to(torch.int64) & 0xFFFF


def _half_from_bits(bits: torch.Tensor) -> torch.Tensor:
    """Reinterpret 16-bit patterns held in a wider integer tensor as fp16."""

    signed = bits.to(torch.int64)
    signed = signed - 65536 * (signed >= 32768).to(torch.int64)
    return signed.to(torch.int16).view(torch.float16)


_E2M1_PREGAIN_F32_HEX = "0F3fb33332"  # nextafter(1.4f, 0.0f); breaks exact midpoints toward smaller magnitude
_E2M1_PREGAIN = 1.4
_E2M1_POS_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
SUPPORTED_NPK_ALPHABETS = ("e4m3", "e2m1", "hybrid")


def _resolve_static_npk_alphabet(alphabet: str, *, is_k4: bool = False) -> str:
    alph = str(alphabet)
    if alph == "hybrid":
        return "e4m3" if is_k4 else "e2m1"
    return alph


def _npk_projection_tail_ptx(alphabet: str = "e4m3") -> str:
    """Return PTX converting f16x2 pairs h01..h67 into E4M3x2 pairs e01..e67."""

    if alphabet == "e4m3":
        return (
            "add.rn.f16x2 h01, h01, h01;\n"
            "            add.rn.f16x2 h23, h23, h23;\n"
            "            add.rn.f16x2 h45, h45, h45;\n"
            "            add.rn.f16x2 h67, h67, h67;\n"
            "            cvt.rn.satfinite.e4m3x2.f16x2 e01, h01;\n"
            "            cvt.rn.satfinite.e4m3x2.f16x2 e23, h23;\n"
            "            cvt.rn.satfinite.e4m3x2.f16x2 e45, h45;\n"
            "            cvt.rn.satfinite.e4m3x2.f16x2 e67, h67;"
        )
    if alphabet == "e2m1":
        return (
            "{\n"
            "                .reg .b16 _s0, _s1;\n"
            "                .reg .f32 _f0, _f1, _pg;\n"
            "                .reg .b8 _q;\n"
            f"                mov.f32 _pg, {_E2M1_PREGAIN_F32_HEX};\n"
            "                mov.b32 {_s0, _s1}, h01; cvt.f32.f16 _f0, _s0; cvt.f32.f16 _f1, _s1;\n"
            "                mul.rn.f32 _f0, _f0, _pg; mul.rn.f32 _f1, _f1, _pg;\n"
            "                cvt.rn.satfinite.e2m1x2.f32 _q, _f1, _f0;\n"
            "                cvt.rn.f16x2.e2m1x2 h01, _q;\n"
            "                cvt.rn.satfinite.e4m3x2.f16x2 e01, h01;\n"
            "                mov.b32 {_s0, _s1}, h23; cvt.f32.f16 _f0, _s0; cvt.f32.f16 _f1, _s1;\n"
            "                mul.rn.f32 _f0, _f0, _pg; mul.rn.f32 _f1, _f1, _pg;\n"
            "                cvt.rn.satfinite.e2m1x2.f32 _q, _f1, _f0;\n"
            "                cvt.rn.f16x2.e2m1x2 h23, _q;\n"
            "                cvt.rn.satfinite.e4m3x2.f16x2 e23, h23;\n"
            "                mov.b32 {_s0, _s1}, h45; cvt.f32.f16 _f0, _s0; cvt.f32.f16 _f1, _s1;\n"
            "                mul.rn.f32 _f0, _f0, _pg; mul.rn.f32 _f1, _f1, _pg;\n"
            "                cvt.rn.satfinite.e2m1x2.f32 _q, _f1, _f0;\n"
            "                cvt.rn.f16x2.e2m1x2 h45, _q;\n"
            "                cvt.rn.satfinite.e4m3x2.f16x2 e45, h45;\n"
            "                mov.b32 {_s0, _s1}, h67; cvt.f32.f16 _f0, _s0; cvt.f32.f16 _f1, _s1;\n"
            "                mul.rn.f32 _f0, _f0, _pg; mul.rn.f32 _f1, _f1, _pg;\n"
            "                cvt.rn.satfinite.e2m1x2.f32 _q, _f1, _f0;\n"
            "                cvt.rn.f16x2.e2m1x2 h67, _q;\n"
            "                cvt.rn.satfinite.e4m3x2.f16x2 e67, h67;\n"
            "            }"
        )
    raise ValueError(f"unsupported procedural_npk alphabet {alphabet!r}")


def npk_decode_states_reference(
    states: torch.Tensor, *, alphabet: str = "e4m3"
) -> torch.Tensor:
    """Decode 16-bit trellis states to E4M3FN bytes (CPU, pure torch).

    ``states`` is any integer tensor whose low 16 bits are the decode window
    (``torch.uint16``, ``torch.int16`` or ``torch.int32``); the result is a
    ``torch.uint8`` tensor of the same shape holding raw E4M3 bytes.
    """

    product = (_state_bits(states) * _TRELLIS_MCG) & 0xFFFFFFFF
    word = (product & _TRELLIS_MASK) ^ _TRELLIS_OR
    low = _half_from_bits(word & 0xFFFF)
    high = _half_from_bits((word >> 16) & 0xFFFF)
    combined = low + high
    if alphabet == "e4m3":
        combined = combined + combined
        return _e4m3_rne_satfinite(combined.float())
    if alphabet == "e2m1":
        values = combined.float() * _E2M1_PREGAIN
        grid = torch.tensor(_E2M1_POS_GRID, dtype=torch.float32, device=values.device)
        idx = (values.abs().unsqueeze(-1) - grid).abs().argmin(dim=-1)
        out = torch.copysign(grid[idx], values)
        out = torch.where(out == 0.0, torch.zeros_like(out), out)
        return _e4m3_rne_satfinite(out)
    raise ValueError(f"unsupported procedural_npk alphabet {alphabet!r}")


# ---------------------------------------------------------------------------
# Device decode
# ---------------------------------------------------------------------------


@dsl_user_op
def packed_decode_npk_to_e4m3x8(
    win_a, win_b, bits: int, alphabet: str = "e4m3", *, loc=None, ip=None
):
    """Decode eight sliding-window states to two packed E4M3x4 words.

    ``win_a``/``win_b`` are the two 32-bit funnel windows of one lane's
    eight-weight span. The returned byte order matches
    ``packed_decode_lut_e4m3_to_e4m3x8``: ``$0`` holds weights 0..3 (``win_b``
    at shifts ``3*bits, 2*bits, bits, 0``) and ``$1`` holds weights 4..7
    (``win_a`` at the same shifts).

    Two windows are converted per ``f16x2`` pair: the ``prmt`` pair splits the
    low and high halves of the two post-``lop3`` words so one ``add.rn.f16x2``
    performs both halves' sums and one ``cvt.rn.satfinite.e4m3x2.f16x2``
    converts both weights, halving the conversion count relative to a
    per-weight sequence. The shift schedule is the only rate-dependent part, so
    one body serves K2 through K5.
    """

    bits = int(bits)
    if bits not in NPK_RATES:
        raise ValueError(
            f"procedural_npk decodes K2/K3/K4/K5 streams only, got K{bits}"
        )
    multiplier = f"{_TRELLIS_MCG:#010x}"
    mask = f"{_TRELLIS_MASK:#010x}"
    or_operand = f"{_TRELLIS_OR:#010x}"
    tail_ptx = _npk_projection_tail_ptx(
        _resolve_static_npk_alphabet(alphabet, is_k4=(bits == 4))
    )
    asm = f"""
        {{
            .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7, lo, hi, M;
            .reg .b32 h01,h23,h45,h67;
            .reg .b16 e01,e23,e45,e67;
            mov.b32 M, {multiplier};
            and.b32 w7, $2, 0xffff;
            shr.u32 w6, $2, {bits}; and.b32 w6, w6, 0xffff;
            shr.u32 w5, $2, {2 * bits}; and.b32 w5, w5, 0xffff;
            shr.u32 w4, $2, {3 * bits}; and.b32 w4, w4, 0xffff;
            and.b32 w3, $3, 0xffff;
            shr.u32 w2, $3, {bits}; and.b32 w2, w2, 0xffff;
            shr.u32 w1, $3, {2 * bits}; and.b32 w1, w1, 0xffff;
            shr.u32 w0, $3, {3 * bits}; and.b32 w0, w0, 0xffff;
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
            Uint32(win_a).ir_value(loc=loc, ip=ip),
            Uint32(win_b).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,r,r",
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


# ---------------------------------------------------------------------------
# Window extraction laws
# ---------------------------------------------------------------------------


@dsl_user_op
def packed_decode_npk_pair_to_e4m3x8(win, alphabet: str = "e4m3", *, loc=None, ip=None):
    """Decode one 31-bit pair-rate window to two packed E4M3x4 words.

    ``win`` ends at the lane's final state. Its four states are five bits
    apart. Each state and its fixed bijective mix produce one consecutive
    operand pair.
    """

    multiplier = f"{_TRELLIS_MCG:#010x}"
    mask = f"{_TRELLIS_MASK:#010x}"
    or_operand = f"{_TRELLIS_OR:#010x}"
    tail_ptx = _npk_projection_tail_ptx(
        _resolve_static_npk_alphabet(alphabet, is_k4=False)
    )
    asm = f"""
        {{
            .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7, lo, hi, M, A, C;
            .reg .b32 h01,h23,h45,h67;
            .reg .b32 s0,s1,s2,s3;
            .reg .b16 e01,e23,e45,e67;
            mov.b32 M, {multiplier};
            mov.b32 A, {_PAIR_MIX_MULTIPLIER};
            mov.b32 C, {_PAIR_MIX_OFFSET};
            and.b32 s3, $2, 0xffff;
            shr.u32 s2, $2, 5; and.b32 s2, s2, 0xffff;
            shr.u32 s1, $2, 10; and.b32 s1, s1, 0xffff;
            shr.u32 s0, $2, 15; and.b32 s0, s0, 0xffff;
            mov.b32 w0, s0;
            mul.lo.u32 w1, s0, A; add.u32 w1, w1, C; and.b32 w1, w1, 0xffff;
            mov.b32 w2, s1;
            mul.lo.u32 w3, s1, A; add.u32 w3, w3, C; and.b32 w3, w3, 0xffff;
            mov.b32 w4, s2;
            mul.lo.u32 w5, s2, A; add.u32 w5, w5, C; and.b32 w5, w5, 0xffff;
            mov.b32 w6, s3;
            mul.lo.u32 w7, s3, A; add.u32 w7, w7, C; and.b32 w7, w7, 0xffff;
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
        [Uint32(win).ir_value(loc=loc, ip=ip)],
        asm,
        "=r,=r,r",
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
def npk_funnel_windows(
    smem_base: Int32,
    base_u32: Int32,
    ia: Int32,
    ib: Int32,
    s2: Int32,
    bits: cutlass.Constexpr,
):
    """Two-word funnel extraction (K2, K3, K4, and K5 lanes that fit).

    The merged read is the two ring words the lane's eight-window span touches,
    shifted so ``win_a`` starts at the final window and ``win_b`` four windows
    earlier. This is the pair the value-table arms decode, so both codebooks
    see identical windows.
    """

    return _w4a8_trellis_window_words(smem_base, base_u32, ia, ib, s2, bits)


@cute.jit
def npk_ring3_windows(
    smem_base: Int32,
    base_u32: Int32,
    ia: Int32,
    ib: Int32,
    s2: Int32,
    bits: cutlass.Constexpr,
):
    """Three-word ring extraction for the K5 span, and the funnel below it.

    At K5 a lane's eight overlapping L16 windows span 16 + 7*bits = 51 bits,
    and half the lanes start deep enough into their first ring word that the
    span crosses into a third. Read the middle ring word too and take each
    32-bit window from the 64-bit pair that contains it: ``(mid:last)`` covers
    bits [0, 64) of the 96-bit read and ``(first:mid)`` covers [32, 96). A
    two-word lane keeps ``(first:last)`` as the low pair with a zero top word,
    which reproduces the funnel arithmetic exactly, so K3 and K4 decode through
    this law unchanged.
    """

    if cutlass.const_expr(int(bits) < 5):
        return npk_funnel_windows(smem_base, base_u32, ia, ib, s2, bits)
    a = Uint32(ld_shared_u32(smem_base + ((base_u32 + ia) << Int32(2))))
    b = Uint32(ld_shared_u32(smem_base + ((base_u32 + ib) << Int32(2))))
    ring = Int32(8 * int(bits))
    im = ia + Int32(1)
    im = im - ring * (im >= ring).to(Int32)
    m = Uint32(ld_shared_u32(smem_base + ((base_u32 + im) << Int32(2))))
    top = Uint32(0)
    mid = a
    if ib != im:
        top = a
        mid = m
    lo64 = (Int64(mid) << Int64(32)) | Int64(b)
    hi64 = (Int64(top) << Int64(32)) | Int64(mid)
    win_a = Uint32(lo64 >> Int64(s2))
    t = s2 + Int32(4 * int(bits))
    win_b = Uint32(lo64 >> Int64(t))
    if t >= Int32(32):
        win_b = Uint32(hi64 >> Int64(t - Int32(32)))
    return win_a, win_b


@cute.jit
def npk_decode_ring3(
    smem_base: Int32,
    base_u32: Int32,
    ia: Int32,
    ib: Int32,
    s2: Int32,
    bits: cutlass.Constexpr,
    alphabet: cutlass.Constexpr[str] = "e4m3",
):
    """One K16 window's E4M3x4 words for both n8 halves, ring extraction."""

    win_a, win_b = npk_ring3_windows(smem_base, base_u32, ia, ib, s2, bits)
    return packed_decode_npk_to_e4m3x8(win_a, win_b, int(bits), str(alphabet))


@cute.jit
def _canonicalize_negative_zero_bytes(word: Uint32) -> Uint32:
    """Change E4M3 byte 0x80 to positive zero without touching other signs (3-op SWAR)."""

    lo7 = word & Uint32(0x7F7F7F7F)
    nonzero = lo7 + Uint32(0x7F7F7F7F)
    return word & (nonzero | Uint32(0x7F7F7F7F))


@dsl_user_op
def packed_decode_npk_4rate_to_e4m3x8(
    a, b, s2, rate_code, alphabet: str = "e4m3", *, loc=None, ip=None
):
    """Unified 4-rate ({k2=0, p25=1, k3=2, k4=3}) procedural-NPK decode to E4M3x8.

    Extracts the eight 16-bit states for the task's uniform rate code and shares
    one single NPK state-law body and 3-instruction SWAR -0.0 canonicalization,
    avoiding 4x code duplication and register inflation across per-expert tasks.
    """

    multiplier = f"{_TRELLIS_MCG:#010x}"
    mask = f"{_TRELLIS_MASK:#010x}"
    or_operand = f"{_TRELLIS_OR:#010x}"
    if str(alphabet) == "hybrid":
        tail_ptx = (
            "setp.eq.s32 p_k4, $5, 3;\n"
            "            @p_k4 bra L_TAIL_E4M3;\n"
            f"            {_npk_projection_tail_ptx('e2m1')}\n"
            "            bra L_TAIL_DONE;\n"
            "        L_TAIL_E4M3:\n"
            f"            {_npk_projection_tail_ptx('e4m3')}\n"
            "        L_TAIL_DONE:"
        )
    else:
        tail_ptx = _npk_projection_tail_ptx(str(alphabet))
    asm = f"""
        {{
            .reg .pred p_p25, p_k2, p_k4;
            .reg .b32 win_a, win_b, bits, b2, b3, b4, t, _unused;
            .reg .b64 m64;
            .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7, lo, hi, M, A, C;
            .reg .b32 h01,h23,h45,h67, r0, r1;
            .reg .b16 e01,e23,e45,e67;
            shf.r.wrap.b32 win_a, $3, $2, $4;
            setp.eq.s32 p_p25, $5, 1;
            @p_p25 bra L_P25;
            setp.eq.s32 p_k2, $5, 0;
            add.s32 bits, $5, 1;
            selp.u32 bits, 2, bits, p_k2;
            shl.b32 b4, bits, 2;
            add.u32 t, $4, b4;
            mov.b64 m64, {{$3, $2}};
            shr.u64 m64, m64, t;
            mov.b64 {{win_b, _unused}}, m64;
            add.u32 b2, bits, bits;
            add.u32 b3, b2, bits;
            and.b32 w7, win_a, 0xffff;
            shr.u32 w6, win_a, bits; and.b32 w6, w6, 0xffff;
            shr.u32 w5, win_a, b2;   and.b32 w5, w5, 0xffff;
            shr.u32 w4, win_a, b3;   and.b32 w4, w4, 0xffff;
            and.b32 w3, win_b, 0xffff;
            shr.u32 w2, win_b, bits; and.b32 w2, w2, 0xffff;
            shr.u32 w1, win_b, b2;   and.b32 w1, w1, 0xffff;
            shr.u32 w0, win_b, b3;   and.b32 w0, w0, 0xffff;
            bra L_DECODE;
        L_P25:
            mov.b32 A, {_PAIR_MIX_MULTIPLIER};
            mov.b32 C, {_PAIR_MIX_OFFSET};
            and.b32 w6, win_a, 0xffff;
            shr.u32 w4, win_a, 5;  and.b32 w4, w4, 0xffff;
            shr.u32 w2, win_a, 10; and.b32 w2, w2, 0xffff;
            shr.u32 w0, win_a, 15; and.b32 w0, w0, 0xffff;
            mad.lo.u32 w1, w0, A, C; and.b32 w1, w1, 0xffff;
            mad.lo.u32 w3, w2, A, C; and.b32 w3, w3, 0xffff;
            mad.lo.u32 w5, w4, A, C; and.b32 w5, w5, 0xffff;
            mad.lo.u32 w7, w6, A, C; and.b32 w7, w7, 0xffff;
        L_DECODE:
            mov.b32 M, {multiplier};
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
            mov.b32 r0, {{e01, e23}};
            mov.b32 r1, {{e45, e67}};
            and.b32 lo, r0, 0x7f7f7f7f; add.u32 hi, lo, 0x7f7f7f7f; lop3.b32 $0, r0, hi, 0x7f7f7f7f, 0xe0;
            and.b32 lo, r1, 0x7f7f7f7f; add.u32 hi, lo, 0x7f7f7f7f; lop3.b32 $1, r1, hi, 0x7f7f7f7f, 0xe0;
        }}
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
            Int32(s2).ir_value(loc=loc, ip=ip),
            Int32(rate_code).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,r,r,r,r",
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
def npk_pair_words_both_4rate(
    smem_base: Int32,
    lane: Int32,
    base0_u32: Int32,
    base1_u32: Int32,
    ia: Int32,
    ib: Int32,
    s2: Int32,
    rate_code: Int32,
    alphabet: cutlass.Constexpr[str] = "e4m3",
):
    """Unified 4-rate QMMA B-pair decode with shared smem loads and butterfly."""

    a0 = Uint32(ld_shared_u32(smem_base + ((base0_u32 + ia) << Int32(2))))
    b0 = Uint32(ld_shared_u32(smem_base + ((base0_u32 + ib) << Int32(2))))
    e0_lo, e0_hi = packed_decode_npk_4rate_to_e4m3x8(
        a0, b0, s2, rate_code, str(alphabet)
    )
    a1 = Uint32(ld_shared_u32(smem_base + ((base1_u32 + ia) << Int32(2))))
    b1 = Uint32(ld_shared_u32(smem_base + ((base1_u32 + ib) << Int32(2))))
    e1_lo, e1_hi = packed_decode_npk_4rate_to_e4m3x8(
        a1, b1, s2, rate_code, str(alphabet)
    )
    c = lane & Int32(3)
    own_lo, own_hi, send_lo, send_hi = e0_lo, e0_hi, e1_lo, e1_hi
    if c >= Int32(2):
        own_lo, own_hi, send_lo, send_hi = e1_lo, e1_hi, e0_lo, e0_hi
    peer_lo = Uint32(cute.arch.shuffle_sync_bfly(send_lo, offset=2))
    peer_hi = Uint32(cute.arch.shuffle_sync_bfly(send_hi, offset=2))
    return own_lo, peer_lo, own_hi, peer_hi


@cute.jit
def npk_decode_pair(
    smem_base: Int32,
    base_u32: Int32,
    ia: Int32,
    ib: Int32,
    s2: Int32,
    alphabet: cutlass.Constexpr[str] = "e4m3",
):
    """One lane's eight ``p25`` operands from a two-word ring window."""

    a = Uint32(ld_shared_u32(smem_base + ((base_u32 + ia) << Int32(2))))
    b = Uint32(ld_shared_u32(smem_base + ((base_u32 + ib) << Int32(2))))
    merged = (Int64(a) << Int64(32)) | Int64(b)
    win = Uint32(merged >> Int64(s2))
    low, high = packed_decode_npk_pair_to_e4m3x8(win, str(alphabet))
    return (
        _canonicalize_negative_zero_bytes(low),
        _canonicalize_negative_zero_bytes(high),
    )


@cute.jit
def npk_pair_words_both(
    smem_base: Int32,
    lane: Int32,
    base0_u32: Int32,
    base1_u32: Int32,
    ia: Int32,
    ib: Int32,
    s2: Int32,
    bits: cutlass.Constexpr,
    alphabet: cutlass.Constexpr[str] = "e4m3",
):
    """(b0, b1) QMMA words for both n8 halves of one N16 tile and one K32.

    Same butterfly contract as ``_w4a8_trellis_pair_words``: the two adjacent
    K16 window blocks of the staged K32 are decoded and redistributed across
    the lane quad, pinned by tests/moe/test_w4a8_fragment_probe.py.
    """

    e0_lo, e0_hi = npk_decode_ring3(smem_base, base0_u32, ia, ib, s2, bits, alphabet)
    e1_lo, e1_hi = npk_decode_ring3(smem_base, base1_u32, ia, ib, s2, bits, alphabet)
    c = lane & Int32(3)
    own_lo, own_hi, send_lo, send_hi = e0_lo, e0_hi, e1_lo, e1_hi
    if c >= Int32(2):
        own_lo, own_hi, send_lo, send_hi = e1_lo, e1_hi, e0_lo, e0_hi
    peer_lo = Uint32(cute.arch.shuffle_sync_bfly(send_lo, offset=2))
    peer_hi = Uint32(cute.arch.shuffle_sync_bfly(send_hi, offset=2))
    return own_lo, peer_lo, own_hi, peer_hi


@cute.jit
def npk_pair_words_both_p25(
    smem_base: Int32,
    lane: Int32,
    base0_u32: Int32,
    base1_u32: Int32,
    ia: Int32,
    ib: Int32,
    s2: Int32,
    alphabet: cutlass.Constexpr[str] = "e4m3",
):
    """Pair-rate twin of ``npk_pair_words_both`` with the same butterfly."""

    e0_lo, e0_hi = npk_decode_pair(smem_base, base0_u32, ia, ib, s2, alphabet)
    e1_lo, e1_hi = npk_decode_pair(smem_base, base1_u32, ia, ib, s2, alphabet)
    c = lane & Int32(3)
    own_lo, own_hi, send_lo, send_hi = e0_lo, e0_hi, e1_lo, e1_hi
    if c >= Int32(2):
        own_lo, own_hi, send_lo, send_hi = e1_lo, e1_hi, e0_lo, e0_hi
    peer_lo = Uint32(cute.arch.shuffle_sync_bfly(send_lo, offset=2))
    peer_hi = Uint32(cute.arch.shuffle_sync_bfly(send_hi, offset=2))
    return own_lo, peer_lo, own_hi, peer_hi


__all__ = [
    "E4M3_MAX",
    "NPK_RATES",
    "SUPPORTED_NPK_ALPHABETS",
    "_npk_projection_tail_ptx",
    "_resolve_static_npk_alphabet",
    "npk_decode_pair",
    "npk_decode_ring3",
    "npk_decode_states_reference",
    "npk_funnel_windows",
    "npk_pair_words_both",
    "npk_pair_words_both_4rate",
    "npk_pair_words_both_p25",
    "npk_ring3_windows",
    "packed_decode_npk_4rate_to_e4m3x8",
    "packed_decode_npk_pair_to_e4m3x8",
    "packed_decode_npk_to_e4m3x8",
]
