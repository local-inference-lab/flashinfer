# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 PTX/DSL Ops for BVT v3.3 PAIR8K (E4M3xE4M3 Pair-LUT).

Single-plane circular tail-biting trellis rates {0=R150, 1=R200, 3=R250, 5=R300, 6=R350, 7=R400}
(384, 512, 640, 768, 896, 1024 B/SB) with variable/per-rate SMEM LUTs (16..16384 entries).
ZERO .cu / .so / nvcc / ctypes dependencies!
"""

from __future__ import annotations

from typing import Tuple

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, Uint64, dsl_user_op

from b12x._lib.intrinsics.memory import create_l2_evict_first_policy
from b12x.moe._shared.p8.bvt32.ops import (
    RATE_200,
    RATE_250,
    RATE_300,
    RATE_350,
    RATE_400_RAW,
    b3_clamp10,
    b3_ld_cs_u16,
    b3_ld_cs_u32,
    b3_ld_cs_v2_u32,
    b3_ld_cs_v4_u32,
    b3_prmt,
    b3_shf_r,
    b3_silu_cap10,
    b3_swiglu_cap10,
)

RATE_150 = 0
RATE_500_DUAL2 = 8
RATE_550_DUAL2 = 9
RATE_600_DUAL2 = 10
RATE_450_DUAL2 = 12
DUAL2_RATE_IDS = (RATE_500_DUAL2, RATE_550_DUAL2, RATE_600_DUAL2, RATE_450_DUAL2)
DUAL2_LO_RATE_IDS = (RATE_500_DUAL2, RATE_450_DUAL2)
DUAL2_HI_RATE_IDS = (RATE_550_DUAL2, RATE_600_DUAL2)
# Canonical Vernier dual-plane layout table:
#   rate_id -> (r_hi, r_lo, lo_off_sb_bytes, lo_sfb, lo_scale_f32)
# For hyb_4x32 (K=32 tiles), lo_off = lo_off_sb_bytes // 2.
DUAL2_PLANE_SPEC: dict[int, tuple[int, int, int, int, float]] = {
    RATE_450_DUAL2: (RATE_250, RATE_200, 640, 125, 0.25),
    RATE_500_DUAL2: (RATE_250, RATE_250, 640, 125, 0.25),
    RATE_550_DUAL2: (RATE_300, RATE_250, 768, 124, 0.125),
    RATE_600_DUAL2: (RATE_300, RATE_300, 768, 124, 0.125),
}
P8K_RATE_SB_BYTES = {
    0: 384,
    1: 512,
    3: 640,
    5: 768,
    6: 896,
    7: 1024,
    8: 1280,
    9: 1408,
    10: 1536,
    12: 1152,
}
P8K_RATE_KSTEP = {0: 3, 1: 4, 3: 5, 5: 6, 6: 7, 7: 8}
P8K_RATE_LBITS = {0: 11, 1: 12, 3: 13, 5: 14, 6: 14, 7: 14}
HYB_RATE_LBITS = {0: 12, 1: 13, 3: 14, 5: 15, 6: 16, 7: 16}
HYB_HASH_M = 0x61C86A4D
HYB_HASH_C = 0x85EBCA6B


def is_dual2_rate(rate: int) -> bool:
    """Return True if ``rate`` is a Vernier dual-plane rate id ({8, 9, 10, 12})."""
    return int(rate) in DUAL2_PLANE_SPEC


def dual2_plane_params(
    rate: int, tile_layout: str = "hyb_n32k64"
) -> tuple[int, int, int, int, float]:
    """Return ``(r_hi, r_lo, lo_off_bytes, lo_sfb, lo_scale_f32)`` for any rate id.

    Single-plane rates return ``(rate, rate, 0, 127, 1.0)``.
    """
    r = int(rate)
    spec = DUAL2_PLANE_SPEC.get(r)
    if spec is None:
        return (r, r, 0, 127, 1.0)
    r_hi, r_lo, lo_off_sb, lo_sfb, lo_scale = spec
    lo_off = (lo_off_sb // 2) if str(tile_layout) == "hyb_4x32" else lo_off_sb
    return (r_hi, r_lo, lo_off, lo_sfb, lo_scale)


@cute.jit
def _p8k_sb_bytes_dyn(rate: Int32) -> Int64:
    """Return exact superblock stride (32 * B bytes) for PAIR8K / HYB-N32K64 rate_id."""
    res = Int64(1024)
    if rate == Int32(0):
        res = Int64(384)
    elif rate == Int32(1):
        res = Int64(512)
    elif rate == Int32(3):
        res = Int64(640)
    elif rate == Int32(5):
        res = Int64(768)
    elif rate == Int32(6):
        res = Int64(896)
    elif rate == Int32(8):
        res = Int64(1280)
    elif rate == Int32(9):
        res = Int64(1408)
    elif rate == Int32(10):
        res = Int64(1536)
    elif rate == Int32(12):
        res = Int64(1152)
    return res


_n32k64_sb_bytes_dyn = _p8k_sb_bytes_dyn


# =============================================================================
# 1. SM120 L1::no_allocate + L2::evict_first Streaming Weight Loads (0 R-regs)
# =============================================================================


@dsl_user_op
def b33_ld_na_evict_v4_u32(
    addr: Int64, policy: Uint64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(policy).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        has_side_effects=True,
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
def b33_ld_na_evict_v2_u32(
    addr: Int64, policy: Uint64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(policy).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.b32 {$0, $1}, [$2], $3;",
        "=r,=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def b33_ld_na_evict_u32(addr: Int64, policy: Uint64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint64(policy).ir_value(loc=loc, ip=ip),
            ],
            "ld.global.nc.L1::no_allocate.L2::cache_hint.b32 $0, [$1], $2;",
            "=r,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_ld_na_evict_u16(addr: Int64, policy: Uint64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint64(policy).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .u16 t; ld.global.nc.L1::no_allocate.L2::cache_hint.u16 t, [$1], $2; cvt.u32.u16 $0, t; }",
            "=r,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_ld_shared_u16(addr: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 t; ld.shared.u16 t, [$1]; cvt.u32.u16 $0, t; }",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_st_shared_v2_u32(
    addr: Uint32, v0: Uint32, v1: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Uint32(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b33_ld_nc_v4_u32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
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
def b33_st_shared_v4_u32(
    addr: Uint32, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [Uint32(x).ir_value(loc=loc, ip=ip) for x in (addr, v0, v1, v2, v3)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b33_ld_na_v4_u32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """L1::no_allocate streaming load WITHOUT L2::evict_first (bypasses L1, caches hot experts in L2)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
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
def b33_ld_na_v2_u32(addr: Int64, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    """L1::no_allocate 8B load WITHOUT L2::evict_first."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def b33_ld_na_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """L1::no_allocate 4B load WITHOUT L2::evict_first."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_red_add_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "red.global.add.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b33_red_add_v2_f32(
    addr: Int64, f0: Float32, f1: Float32, *, loc=None, ip=None
) -> None:
    """SM120 native 8B vectorized atomic float2 reduction (REDG.E.ADD.F32x2)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(f0).ir_value(loc=loc, ip=ip),
            Float32(f1).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b33_red_add_v4_f32(
    addr: Int64,
    f0: Float32,
    f1: Float32,
    f2: Float32,
    f3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """SM120 native 16B vectorized atomic float4 reduction (REDG.E.ADD.F32x4)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(f0).ir_value(loc=loc, ip=ip),
            Float32(f1).ir_value(loc=loc, ip=ip),
            Float32(f2).ir_value(loc=loc, ip=ip),
            Float32(f3).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b33_pack_f32x2_to_bf16x2(f0: Float32, f1: Float32, *, loc=None, ip=None) -> Uint32:
    """Pack two FP32 scalars into a single bf16x2 u32 register."""
    return Uint32(
        llvm.inline_asm(
            cutlass._mlir.ir.IntegerType.get_signless(32),
            [
                Float32(f0).ir_value(loc=loc, ip=ip),
                Float32(f1).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_ld_shared_v4_u32(addr: Uint32, *, loc=None, ip=None):
    """16-byte vectorized shared-memory load (ld.shared.v4.u32)."""
    i32 = cutlass._mlir.ir.IntegerType.get_signless(32)
    res = llvm.inline_asm(
        llvm.StructType.get_literal([i32, i32, i32, i32]),
        [Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(i32, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def b33_red_add_v4_bf16x2_16b(
    addr: Int64,
    b0: Uint32,
    b1: Uint32,
    b2: Uint32,
    b3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """SM120 native 16-byte vectorized atomic 8xBF16 reduction (red.relaxed.gpu.global.add.noftz.v4.bf16x2)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Uint32(b2).ir_value(loc=loc, ip=ip),
            Uint32(b3).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.noftz.v4.bf16x2 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# =============================================================================
# 2. Fast SM120 Sign-Bit XOR, Deferred-UE E4M3 Dot, and 4x QMMA (sfb=127)
# =============================================================================


@dsl_user_op
def b33_xor_sign13(p: Uint32, w: Uint32, *, loc=None, ip=None) -> Uint32:
    """Bit-exact L=13 sign flip: p ^ (((w >> 12) & 1) * 0x8080) in 3 IALU ops (0 IMAD)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(p).ir_value(loc=loc, ip=ip), Uint32(w).ir_value(loc=loc, ip=ip)],
            "{ .reg .s32 sh, m; shl.b32 sh, $2, 19; shr.s32 m, sh, 31; lop3.b32 $0, $1, m, 0x8080, 0x78; }",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_xor_sign14(p: Uint32, w: Uint32, *, loc=None, ip=None) -> Uint32:
    """Bit-exact L=14 independent sign flips: bit 12 -> bit 7 (0x0080), bit 13 -> bit 15 (0x8000)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(p).ir_value(loc=loc, ip=ip), Uint32(w).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 t, m; bfe.u32 t, $2, 12, 2; mul.lo.u32 m, t, 0x4080; lop3.b32 $0, $1, m, 0x8080, 0x78; }",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_ue8m0_to_f32(ue: Uint32, *, loc=None, ip=None) -> Float32:
    """Convert UE8M0 uint8 exponent (in u32) to exact FP32 power-of-two (ue << 23)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(ue).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 b; shl.b32 b, $1, 23; mov.b32 $0, b; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_fma_f32(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_e4m3x8_to_h2x4_unscaled(
    u4_lo: Uint32, u4_hi: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Convert 8 E4M3 activations (2x u32) -> 4x half2 pre-scaled by exact 2^-5 (1/32 = 0x2800).

    Prevents FP16 accumulator overflow for high-range E4M3 codebooks (e.g. HYB-E4M3 |w|<=64 or
    worst-case |w|<=448: 4 * (448/32) * 448 = 25,088 < 65,504 FP16 max), while keeping even the
    smallest E4M3 subnormal (2^-9 * 2^-5 = 2^-14) in exact FP16 normal range (0.0 ULP error).
    Callers compensate by multiplying the FP32 loop accumulator by 32.0 once outside the K-loop.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u4_lo).ir_value(loc=loc, ip=ip),
            Uint32(u4_hi).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 a0, a1, a2, a3;
            .reg .b32 h0, h1, h2, h3, sc;
            mov.b32 {a0, a1}, $4;
            mov.b32 {a2, a3}, $5;
            mov.b32 sc, 0x28002800;
            cvt.rn.f16x2.e4m3x2 h0, a0;
            cvt.rn.f16x2.e4m3x2 h1, a1;
            cvt.rn.f16x2.e4m3x2 h2, a2;
            cvt.rn.f16x2.e4m3x2 h3, a3;
            mul.rn.f16x2 $0, h0, sc;
            mul.rn.f16x2 $1, h1, sc;
            mul.rn.f16x2 $2, h2, sc;
            mul.rn.f16x2 $3, h3, sc;
        }
        """,
        "=r,=r,=r,=r,r,r",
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
def b33_e4m3x2x4_dot_h2x4_f32(
    p0: Uint32,
    p1: Uint32,
    p2: Uint32,
    p3: Uint32,
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """Blackwell native cvt.rn.f16x2.e4m3x2 x 4 + overflow-free HFMA2 dot -> FP32.

    Callers pre-scale x0..x3 to |x| <= 14.0 (2^-5 in b33_e4m3x8_to_h2x4_unscaled or
    pow2_ceil(raw_amax * 512.0) in DecW2), bounding every 4-pair f16x2 dot by
    4 * 14.0 * 448.0 = 25,088 < 65,504 (mathematically impossible to overflow FP16)
    while reducing PTX ops from 38 to 11.
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(v).ir_value(loc=loc, ip=ip)
                for v in (p0, p1, p2, p3, x0, x1, x2, x3)
            ],
            """
            {
                .reg .b16 q, h0, h1;
                .reg .b32 w, acc;
                .reg .f32 f0, f1;
                cvt.u16.u32 q, $1; cvt.rn.f16x2.e4m3x2 w, q; mul.rn.f16x2 acc, w, $5;
                cvt.u16.u32 q, $2; cvt.rn.f16x2.e4m3x2 w, q; fma.rn.f16x2 acc, w, $6, acc;
                cvt.u16.u32 q, $3; cvt.rn.f16x2.e4m3x2 w, q; fma.rn.f16x2 acc, w, $7, acc;
                cvt.u16.u32 q, $4; cvt.rn.f16x2.e4m3x2 w, q; fma.rn.f16x2 acc, w, $8, acc;
                mov.b32 {h0, h1}, acc;
                cvt.f32.f16 f0, h0;
                cvt.f32.f16 f1, h1;
                add.f32 $0, f0, f1;
            }
            """,
            "=f,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_mma_4x_e4m3_sfb127(
    d00: Float32,
    d01: Float32,
    d02: Float32,
    d03: Float32,
    d10: Float32,
    d11: Float32,
    d12: Float32,
    d13: Float32,
    d20: Float32,
    d21: Float32,
    d22: Float32,
    d23: Float32,
    d30: Float32,
    d31: Float32,
    d32: Float32,
    d33: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    b20: Uint32,
    b21: Uint32,
    b30: Uint32,
    b31: Uint32,
    sfa: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Fused 4x SM120 block-scaled QMMA (e4m3 x e4m3) with constant UE8M0 sfb=127."""
    asm = """
        {
            .reg .u32 sfb_c;
            mov.u32 sfb_c, 127;
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$0, $1, $2, $3}, {$16, $17, $18, $19}, {$20, $21}, {$0, $1, $2, $3}, {$28}, {0, 0}, {sfb_c}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$4, $5, $6, $7}, {$16, $17, $18, $19}, {$22, $23}, {$4, $5, $6, $7}, {$28}, {0, 0}, {sfb_c}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$8, $9, $10, $11}, {$16, $17, $18, $19}, {$24, $25}, {$8, $9, $10, $11}, {$28}, {0, 0}, {sfb_c}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$12, $13, $14, $15}, {$16, $17, $18, $19}, {$26, $27}, {$12, $13, $14, $15}, {$28}, {0, 0}, {sfb_c}, {0, 0};
        }
        """
    constraints = (
        "=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,"
        "r,r,r,r,r,r,r,r,r,r,r,r,r,"
        "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
    )
    operands = [
        Uint32(v).ir_value(loc=loc, ip=ip)
        for v in (a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31, sfa)
    ] + [
        Float32(v).ir_value(loc=loc, ip=ip)
        for v in (
            d00,
            d01,
            d02,
            d03,
            d10,
            d11,
            d12,
            d13,
            d20,
            d21,
            d22,
            d23,
            d30,
            d31,
            d32,
            d33,
        )
    ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 16),
        operands,
        asm,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(16)
    )


# =============================================================================
# 3. Superblock Loaders (Selectable .cs vs .nc.L1::no_allocate.L2::evict_first)
# =============================================================================


@dsl_user_op
def b33_shfl_xor_u32(
    val: Uint32, mask: cutlass.Constexpr[int] = 1, *, loc=None, ip=None
) -> Uint32:
    """Warp butterfly shuffle (lane ^ mask) for D=32 cross-lane circular ring closure."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_hyb_octant_decode_u16(
    w_raw: Uint32,
    s_lut: Uint32,
    win_mask: cutlass.Constexpr[int],
    shift_r: cutlass.Constexpr[int],
    lut_bits: cutlass.Constexpr[int],
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Ultra-lean 3-reg HYB-E4M3 single-pair decode: 1-IMAD + 1-LDS + D4 swap + sign-XOR."""
    wm = int(win_mask)
    sr = int(shift_r)
    lb = int(lut_bits)
    asm = (
        "{\n"
        "  .reg .u32 t, h, a, sw;\n"
        "  .reg .u16 q;\n"
        "  .reg .pred psw;\n"
        f"  and.b32 t, $1, {wm};\n"
        "  mad.lo.u32 h, t, 0x61C86A4D, 0x85EBCA6B;\n"
        f"  bfe.u32 t, h, {sr}, {lb};\n"
        "  shl.b32 t, t, 1;\n"
        "  add.u32 a, $2, t;\n"
        "  ld.shared.u16 q, [a];\n"
        "  cvt.u32.u16 a, q;\n"
        "  and.b32 t, h, 0x20000000;\n"
        "  setp.ne.u32 psw, t, 0;\n"
        "  prmt.b32 sw, a, 0, 0x7701;\n"
        "  selp.b32 a, sw, a, psw;\n"
        "  shr.u32 t, h, 30;\n"
        "  mul.lo.u32 t, t, 0x4080;\n"
        "  lop3.b32 $0, a, t, 0x8080, 0x78;\n"
        "}"
    )
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(w_raw).ir_value(loc=loc, ip=ip),
                Uint32(s_lut).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_hyb_unpack_2pairs_qmma(
    w0: Uint32,
    w1: Uint32,
    s_lut: Uint32,
    win_mask: cutlass.Constexpr[int],
    shift_r_b: cutlass.Constexpr[int],
    byte_mask: cutlass.Constexpr[int],
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Fused 2-pair HYB-E4M3 -> packed E4M3x4 u32 for QMMA: overlapped 2x LDS, shadow D4 sel+sign, 1 PRMT + 1 LOP3."""
    wm = int(win_mask)
    srb = int(shift_r_b)
    bm = int(byte_mask)
    asm = (
        "{\n"
        "  .reg .u32 h0, h1, t0, t1, p0, p1;\n"
        "  .reg .s32 s0;\n"
        "  .reg .u16 q0, q1;\n"
        f"  and.b32 t0, $1, {wm};\n"
        f"  and.b32 t1, $2, {wm};\n"
        "  mad.lo.u32 h0, t0, 0x61C86A4D, 0x85EBCA6B;\n"
        "  mad.lo.u32 h1, t1, 0x61C86A4D, 0x85EBCA6B;\n"
        f"  shr.u32 t0, h0, {srb}; and.b32 t0, t0, {bm}; add.u32 t0, $3, t0;\n"
        f"  shr.u32 t1, h1, {srb}; and.b32 t1, t1, {bm}; add.u32 t1, $3, t1;\n"
        "  ld.shared.u16 q0, [t0];\n"
        "  ld.shared.u16 q1, [t1];\n"
        "  shl.b32 s0, h0, 2; shr.s32 s0, s0, 31;\n"
        "  lop3.b32 t0, 0x5410, s0, 0x0011, 0x78;\n"
        "  shl.b32 s0, h1, 2; shr.s32 s0, s0, 31;\n"
        "  lop3.b32 t0, t0, s0, 0x1100, 0x78;\n"
        "  shr.u32 h0, h0, 30; mul.lo.u32 t1, h0, 0x4080;\n"
        "  shr.u32 h1, h1, 30; mad.lo.u32 t1, h1, 0x40800000, t1;\n"
        "  cvt.u32.u16 p0, q0;\n"
        "  cvt.u32.u16 p1, q1;\n"
        "  prmt.b32 p0, p0, p1, t0;\n"
        "  lop3.b32 $0, p0, t1, 0x80808080, 0x78;\n"
        "}"
    )
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(w0).ir_value(loc=loc, ip=ip),
                Uint32(w1).ir_value(loc=loc, ip=ip),
                Uint32(s_lut).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_mma_4x_e4m3_sfb125(
    d00: Float32,
    d01: Float32,
    d02: Float32,
    d03: Float32,
    d10: Float32,
    d11: Float32,
    d12: Float32,
    d13: Float32,
    d20: Float32,
    d21: Float32,
    d22: Float32,
    d23: Float32,
    d30: Float32,
    d31: Float32,
    d32: Float32,
    d33: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    b20: Uint32,
    b21: Uint32,
    b30: Uint32,
    b31: Uint32,
    sfa: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Fused 4x SM120 block-scaled QMMA (e4m3 x e4m3) with Vernier UE8M0 sfb=125 (2^-2 = 0.25x)."""
    asm = """
        {
            .reg .u32 sfb_c;
            mov.u32 sfb_c, 125;
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$0, $1, $2, $3}, {$16, $17, $18, $19}, {$20, $21}, {$0, $1, $2, $3}, {$28}, {0, 0}, {sfb_c}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$4, $5, $6, $7}, {$16, $17, $18, $19}, {$22, $23}, {$4, $5, $6, $7}, {$28}, {0, 0}, {sfb_c}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$8, $9, $10, $11}, {$16, $17, $18, $19}, {$24, $25}, {$8, $9, $10, $11}, {$28}, {0, 0}, {sfb_c}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$12, $13, $14, $15}, {$16, $17, $18, $19}, {$26, $27}, {$12, $13, $14, $15}, {$28}, {0, 0}, {sfb_c}, {0, 0};
        }
        """
    constraints = (
        "=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,"
        "r,r,r,r,r,r,r,r,r,r,r,r,r,"
        "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
    )
    operands = [
        Uint32(v).ir_value(loc=loc, ip=ip)
        for v in (a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31, sfa)
    ] + [
        Float32(v).ir_value(loc=loc, ip=ip)
        for v in (
            d00,
            d01,
            d02,
            d03,
            d10,
            d11,
            d12,
            d13,
            d20,
            d21,
            d22,
            d23,
            d30,
            d31,
            d32,
            d33,
        )
    ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 16),
        operands,
        asm,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(16)
    )


@dsl_user_op
def b33_mma_4x_e4m3_sfb124(
    d00: Float32,
    d01: Float32,
    d02: Float32,
    d03: Float32,
    d10: Float32,
    d11: Float32,
    d12: Float32,
    d13: Float32,
    d20: Float32,
    d21: Float32,
    d22: Float32,
    d23: Float32,
    d30: Float32,
    d31: Float32,
    d32: Float32,
    d33: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    b20: Uint32,
    b21: Uint32,
    b30: Uint32,
    b31: Uint32,
    sfa: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Fused 4x SM120 block-scaled QMMA (e4m3 x e4m3) with Vernier UE8M0 sfb=124 (2^-3 = 0.125x)."""
    asm = """
        {
            .reg .u32 sfb_c;
            mov.u32 sfb_c, 124;
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$0, $1, $2, $3}, {$16, $17, $18, $19}, {$20, $21}, {$0, $1, $2, $3}, {$28}, {0, 0}, {sfb_c}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$4, $5, $6, $7}, {$16, $17, $18, $19}, {$22, $23}, {$4, $5, $6, $7}, {$28}, {0, 0}, {sfb_c}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$8, $9, $10, $11}, {$16, $17, $18, $19}, {$24, $25}, {$8, $9, $10, $11}, {$28}, {0, 0}, {sfb_c}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$12, $13, $14, $15}, {$16, $17, $18, $19}, {$26, $27}, {$12, $13, $14, $15}, {$28}, {0, 0}, {sfb_c}, {0, 0};
        }
        """
    constraints = (
        "=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,"
        "r,r,r,r,r,r,r,r,r,r,r,r,r,"
        "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
    )
    operands = [
        Uint32(v).ir_value(loc=loc, ip=ip)
        for v in (a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31, sfa)
    ] + [
        Float32(v).ir_value(loc=loc, ip=ip)
        for v in (
            d00,
            d01,
            d02,
            d03,
            d10,
            d11,
            d12,
            d13,
            d20,
            d21,
            d22,
            d23,
            d30,
            d31,
            d32,
            d33,
        )
    ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 16),
        operands,
        asm,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(16)
    )


@dsl_user_op
def b33_mma_4x_e4m3_sfb_u32(
    d00: Float32,
    d01: Float32,
    d02: Float32,
    d03: Float32,
    d10: Float32,
    d11: Float32,
    d12: Float32,
    d13: Float32,
    d20: Float32,
    d21: Float32,
    d22: Float32,
    d23: Float32,
    d30: Float32,
    d31: Float32,
    d32: Float32,
    d33: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    b20: Uint32,
    b21: Uint32,
    b30: Uint32,
    b31: Uint32,
    sfa: Uint32,
    sfb: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Fused 4x SM120 block-scaled QMMA (e4m3 x e4m3) with dynamic UE8M0 sfb register (127/125/124)."""
    asm = """
        {
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$0, $1, $2, $3}, {$16, $17, $18, $19}, {$20, $21}, {$0, $1, $2, $3}, {$28}, {0, 0}, {$29}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$4, $5, $6, $7}, {$16, $17, $18, $19}, {$22, $23}, {$4, $5, $6, $7}, {$28}, {0, 0}, {$29}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$8, $9, $10, $11}, {$16, $17, $18, $19}, {$24, $25}, {$8, $9, $10, $11}, {$28}, {0, 0}, {$29}, {0, 0};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
            {$12, $13, $14, $15}, {$16, $17, $18, $19}, {$26, $27}, {$12, $13, $14, $15}, {$28}, {0, 0}, {$29}, {0, 0};
        }
        """
    constraints = (
        "=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,=f,"
        "r,r,r,r,r,r,r,r,r,r,r,r,r,r,"
        "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
    )
    operands = [
        Uint32(v).ir_value(loc=loc, ip=ip)
        for v in (a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31, sfa, sfb)
    ] + [
        Float32(v).ir_value(loc=loc, ip=ip)
        for v in (
            d00,
            d01,
            d02,
            d03,
            d10,
            d11,
            d12,
            d13,
            d20,
            d21,
            d22,
            d23,
            d30,
            d31,
            d32,
            d33,
        )
    ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 16),
        operands,
        asm,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(16)
    )


@cute.jit
def b33_mma_4x_e4m3_sfb_const(
    d00: Float32,
    d01: Float32,
    d02: Float32,
    d03: Float32,
    d10: Float32,
    d11: Float32,
    d12: Float32,
    d13: Float32,
    d20: Float32,
    d21: Float32,
    d22: Float32,
    d23: Float32,
    d30: Float32,
    d31: Float32,
    d32: Float32,
    d33: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b00: Uint32,
    b01: Uint32,
    b10: Uint32,
    b11: Uint32,
    b20: Uint32,
    b21: Uint32,
    b30: Uint32,
    b31: Uint32,
    sfa: Uint32,
    sfb_scale: cutlass.Constexpr[int],
):
    """Compile-time specialized 4x QMMA selecting sfb=127 (1.0x), 125 (0.25x), or 124 (0.125x)."""
    if cutlass.const_expr(int(sfb_scale) == 127):
        return b33_mma_4x_e4m3_sfb127(
            d00,
            d01,
            d02,
            d03,
            d10,
            d11,
            d12,
            d13,
            d20,
            d21,
            d22,
            d23,
            d30,
            d31,
            d32,
            d33,
            a0,
            a1,
            a2,
            a3,
            b00,
            b01,
            b10,
            b11,
            b20,
            b21,
            b30,
            b31,
            sfa,
        )
    if cutlass.const_expr(int(sfb_scale) == 125):
        return b33_mma_4x_e4m3_sfb125(
            d00,
            d01,
            d02,
            d03,
            d10,
            d11,
            d12,
            d13,
            d20,
            d21,
            d22,
            d23,
            d30,
            d31,
            d32,
            d33,
            a0,
            a1,
            a2,
            a3,
            b00,
            b01,
            b10,
            b11,
            b20,
            b21,
            b30,
            b31,
            sfa,
        )
    return b33_mma_4x_e4m3_sfb124(
        d00,
        d01,
        d02,
        d03,
        d10,
        d11,
        d12,
        d13,
        d20,
        d21,
        d22,
        d23,
        d30,
        d31,
        d32,
        d33,
        a0,
        a1,
        a2,
        a3,
        b00,
        b01,
        b10,
        b11,
        b20,
        b21,
        b30,
        b31,
        sfa,
    )


@cute.jit
def bvt_load_raw_const(
    sbp: Int64,
    lane: Int32,
    rate: cutlass.Constexpr[int],
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool] = True,
):
    """Issue raw superblock weight loads for one (N16, K128) tile across PAIR8K rates {0,1,3,5,6,7}."""
    r = int(rate)
    l64 = Int64(lane)
    if cutlass.const_expr(use_noalloc):
        if cutlass.const_expr(r == RATE_150):
            a0, b0 = b33_ld_na_evict_v2_u32(sbp + (l64 << Int64(3)), l2_policy)
            m16 = b33_ld_na_evict_u32(sbp + Int64(256) + (l64 << Int64(2)), l2_policy)
            return a0, b0, m16
        elif cutlass.const_expr(r == RATE_200):
            return b33_ld_na_evict_v4_u32(sbp + (l64 << Int64(4)), l2_policy)
        elif cutlass.const_expr(r == RATE_250):
            px, py, pz, pw = b33_ld_na_evict_v4_u32(sbp + (l64 << Int64(4)), l2_policy)
            e = b33_ld_na_evict_u32(sbp + Int64(512) + (l64 << Int64(2)), l2_policy)
            return px, py, pz, pw, e
        elif cutlass.const_expr(r == RATE_300):
            px, py, pz, pw = b33_ld_na_evict_v4_u32(sbp + (l64 << Int64(4)), l2_policy)
            ex, ey = b33_ld_na_evict_v2_u32(
                sbp + Int64(512) + (l64 << Int64(3)), l2_policy
            )
            return px, py, pz, pw, ex, ey
        elif cutlass.const_expr(r == RATE_350):
            px, py, pz, pw = b33_ld_na_evict_v4_u32(sbp + (l64 << Int64(4)), l2_policy)
            ex, ey = b33_ld_na_evict_v2_u32(
                sbp + Int64(512) + (l64 << Int64(3)), l2_policy
            )
            h = b33_ld_na_evict_u32(sbp + Int64(768) + (l64 << Int64(2)), l2_policy)
            return px, py, pz, pw, ex, ey, h
        else:
            px, py, pz, pw = b33_ld_na_evict_v4_u32(sbp + (l64 << Int64(4)), l2_policy)
            qx, qy, qz, qw = b33_ld_na_evict_v4_u32(
                sbp + Int64(512) + (l64 << Int64(4)), l2_policy
            )
            return px, py, pz, pw, qx, qy, qz, qw
    else:
        if cutlass.const_expr(r == RATE_150):
            a0, b0 = b3_ld_cs_v2_u32(sbp + (l64 << Int64(3)))
            m16 = b3_ld_cs_u32(sbp + Int64(256) + (l64 << Int64(2)))
            return a0, b0, m16
        elif cutlass.const_expr(r == RATE_200):
            return b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        elif cutlass.const_expr(r == RATE_250):
            px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
            e = b3_ld_cs_u32(sbp + Int64(512) + (l64 << Int64(2)))
            return px, py, pz, pw, e
        elif cutlass.const_expr(r == RATE_300):
            px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
            ex, ey = b3_ld_cs_v2_u32(sbp + Int64(512) + (l64 << Int64(3)))
            return px, py, pz, pw, ex, ey
        elif cutlass.const_expr(r == RATE_350):
            px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
            ex, ey = b3_ld_cs_v2_u32(sbp + Int64(512) + (l64 << Int64(3)))
            h = b3_ld_cs_u32(sbp + Int64(768) + (l64 << Int64(2)))
            return px, py, pz, pw, ex, ey, h
        else:
            px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
            qx, qy, qz, qw = b3_ld_cs_v4_u32(sbp + Int64(512) + (l64 << Int64(4)))
            return px, py, pz, pw, qx, qy, qz, qw


@cute.jit
def bvt_load_raw_half_const(
    sbp: Int64,
    lane: Int32,
    half: Int32,
    rate: cutlass.Constexpr[int],
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool] = True,
):
    """Load ONLY half (8 rows: 0..7 if half==0 else 8..15) of an (N16, K128) PAIR8K superblock."""
    r = int(rate)
    l64 = Int64(lane)
    h64 = Int64(half)
    if cutlass.const_expr(use_noalloc):
        if cutlass.const_expr(r == RATE_150):
            p0 = b33_ld_na_evict_u32(
                sbp + (l64 << Int64(3)) + (h64 << Int64(2)), l2_policy
            )
            p1 = b33_ld_na_evict_u16(
                sbp + Int64(256) + (l64 << Int64(2)) + (h64 << Int64(1)), l2_policy
            )
            return p0, p1
        elif cutlass.const_expr(r == RATE_200):
            return b33_ld_na_evict_v2_u32(
                sbp + (l64 << Int64(4)) + (h64 << Int64(3)), l2_policy
            )
        elif cutlass.const_expr(r == RATE_250):
            p0, p1 = b33_ld_na_evict_v2_u32(
                sbp + (l64 << Int64(4)) + (h64 << Int64(3)), l2_policy
            )
            e = b33_ld_na_evict_u16(
                sbp + Int64(512) + (l64 << Int64(2)) + (h64 << Int64(1)), l2_policy
            )
            return p0, p1, e
        elif cutlass.const_expr(r == RATE_300):
            p0, p1 = b33_ld_na_evict_v2_u32(
                sbp + (l64 << Int64(4)) + (h64 << Int64(3)), l2_policy
            )
            e = b33_ld_na_evict_u32(
                sbp + Int64(512) + (l64 << Int64(3)) + (h64 << Int64(2)), l2_policy
            )
            return p0, p1, e
        elif cutlass.const_expr(r == RATE_350):
            p0, p1 = b33_ld_na_evict_v2_u32(
                sbp + (l64 << Int64(4)) + (h64 << Int64(3)), l2_policy
            )
            e = b33_ld_na_evict_u32(
                sbp + Int64(512) + (l64 << Int64(3)) + (h64 << Int64(2)), l2_policy
            )
            h = b33_ld_na_evict_u16(
                sbp + Int64(768) + (l64 << Int64(2)) + (h64 << Int64(1)), l2_policy
            )
            return p0, p1, e, h
        else:
            p0, p1 = b33_ld_na_evict_v2_u32(
                sbp + (l64 << Int64(4)) + (h64 << Int64(3)), l2_policy
            )
            q0, q1 = b33_ld_na_evict_v2_u32(
                sbp + Int64(512) + (l64 << Int64(4)) + (h64 << Int64(3)), l2_policy
            )
            return p0, p1, q0, q1
    else:
        if cutlass.const_expr(r == RATE_150):
            p0 = b3_ld_cs_u32(sbp + (l64 << Int64(3)) + (h64 << Int64(2)))
            p1 = b3_ld_cs_u16(sbp + Int64(256) + (l64 << Int64(2)) + (h64 << Int64(1)))
            return p0, p1
        elif cutlass.const_expr(r == RATE_200):
            return b3_ld_cs_v2_u32(sbp + (l64 << Int64(4)) + (h64 << Int64(3)))
        elif cutlass.const_expr(r == RATE_250):
            p0, p1 = b3_ld_cs_v2_u32(sbp + (l64 << Int64(4)) + (h64 << Int64(3)))
            e = b3_ld_cs_u16(sbp + Int64(512) + (l64 << Int64(2)) + (h64 << Int64(1)))
            return p0, p1, e
        elif cutlass.const_expr(r == RATE_300):
            p0, p1 = b3_ld_cs_v2_u32(sbp + (l64 << Int64(4)) + (h64 << Int64(3)))
            e = b3_ld_cs_u32(sbp + Int64(512) + (l64 << Int64(3)) + (h64 << Int64(2)))
            return p0, p1, e
        elif cutlass.const_expr(r == RATE_350):
            p0, p1 = b3_ld_cs_v2_u32(sbp + (l64 << Int64(4)) + (h64 << Int64(3)))
            e = b3_ld_cs_u32(sbp + Int64(512) + (l64 << Int64(3)) + (h64 << Int64(2)))
            h = b3_ld_cs_u16(sbp + Int64(768) + (l64 << Int64(2)) + (h64 << Int64(1)))
            return p0, p1, e, h
        else:
            p0, p1 = b3_ld_cs_v2_u32(sbp + (l64 << Int64(4)) + (h64 << Int64(3)))
            q0, q1 = b3_ld_cs_v2_u32(
                sbp + Int64(512) + (l64 << Int64(4)) + (h64 << Int64(3))
            )
            return p0, p1, q0, q1


# =============================================================================
# 4. Circular Bitstream Window Extraction & 8 KiB Pair-LUT Unpackers
# =============================================================================


@cute.jit
def _p8k_extract_one_row(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    ks: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    hyb_d32: cutlass.Constexpr[bool] = False,
):
    """Return (w_lo, w_step3) for one row's 4 steps in chunk ks (D=16 PAIR8K or D=32 HYB-E4M3)."""
    r_i = int(rate)
    k_i = int(ks)
    a0_w = (
        b33_shfl_xor_u32(a0, 1)
        if cutlass.const_expr(
            bool(hyb_d32) and (k_i == 3 or (r_i == RATE_300 and k_i == 2))
        )
        else a0
    )
    if cutlass.const_expr(r_i == RATE_150):
        if cutlass.const_expr(k_i == 0):
            w_lo = a0
        elif cutlass.const_expr(k_i == 1):
            w_lo = b3_shf_r(a0, a1, 12)
        elif cutlass.const_expr(k_i == 2):
            w_lo = b3_shf_r(a0, a1, 24)
        else:
            w_lo = ((a1 >> Uint32(4)) & Uint32(0xFFF)) | (a0_w << Uint32(12))
        return w_lo, w_lo >> Uint32(9)
    elif cutlass.const_expr(r_i == RATE_200):
        if cutlass.const_expr(k_i == 0):
            w_lo = a0
        elif cutlass.const_expr(k_i == 1):
            w_lo = b3_shf_r(a0, a1, 16)
        elif cutlass.const_expr(k_i == 2):
            w_lo = a1
        else:
            w_lo = b3_shf_r(a1, a0_w, 16)
        return w_lo, w_lo >> Uint32(12)
    elif cutlass.const_expr(r_i == RATE_250):
        if cutlass.const_expr(k_i == 0):
            w_lo = a0
        elif cutlass.const_expr(k_i == 1):
            w_lo = b3_shf_r(a0, a1, 20)
        elif cutlass.const_expr(k_i == 2):
            w_lo = b3_shf_r(a1, a2, 8)
        else:
            w_lo = (a1 >> Uint32(28)) | (a2 << Uint32(4)) | (a0_w << Uint32(20))
        return w_lo, w_lo >> Uint32(15)
    elif cutlass.const_expr(r_i == RATE_300):
        if cutlass.const_expr(bool(hyb_d32)):
            if cutlass.const_expr(k_i == 0):
                return a0, b3_shf_r(a0, a1, 18)
            elif cutlass.const_expr(k_i == 1):
                return b3_shf_r(a0, a1, 24), b3_shf_r(a1, a2, 10)
            elif cutlass.const_expr(k_i == 2):
                return b3_shf_r(a1, a2, 16), b3_shf_r(a2, a0_w, 2)
            else:
                return b3_shf_r(a2, a0_w, 8), b3_shf_r(a2, a0_w, 26)
        else:
            if cutlass.const_expr(k_i == 0):
                w_lo = a0
            elif cutlass.const_expr(k_i == 1):
                w_lo = b3_shf_r(a0, a1, 24)
            elif cutlass.const_expr(k_i == 2):
                w_lo = b3_shf_r(a1, a2, 16)
            else:
                w_lo = b3_shf_r(a2, a0, 8)
            return w_lo, w_lo >> Uint32(18)
    elif cutlass.const_expr(r_i == RATE_350):
        if cutlass.const_expr(k_i == 0):
            return a0, b3_shf_r(a0, a1, 21)
        elif cutlass.const_expr(k_i == 1):
            return b3_shf_r(a0, a1, 28), b3_shf_r(a1, a2, 17)
        elif cutlass.const_expr(k_i == 2):
            return b3_shf_r(a1, a2, 24), a2 >> Uint32(13)
        else:
            if cutlass.const_expr(bool(hyb_d32)):
                w_lo = (a2 >> Uint32(20)) | (a3 << Uint32(12)) | (a0_w << Uint32(28))
                w_s3 = ((a3 >> Uint32(9)) & Uint32(0x7F)) | (
                    (a0_w & Uint32(0x1FF)) << Uint32(7)
                )
            else:
                w_lo = (a2 >> Uint32(20)) | (a3 << Uint32(12))
                w_s3 = ((a3 >> Uint32(9)) & Uint32(0x7F)) | (
                    (a0 & Uint32(0x7F)) << Uint32(7)
                )
            return w_lo, w_s3
    else:
        if cutlass.const_expr(k_i == 0):
            return a0, b3_shf_r(a0, a1, 24)
        elif cutlass.const_expr(k_i == 1):
            return a1, b3_shf_r(a1, a2, 24)
        elif cutlass.const_expr(k_i == 2):
            return a2, b3_shf_r(a2, a3, 24)
        else:
            return a3, b3_shf_r(a3, a0_w, 24)


@cute.jit
def bvt_extract_ks_pair8k_const(
    raw,
    ks: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    """Extract ((w0_lo, w0_s3), (w1_lo, w1_s3)) for both n8 halves."""
    r_i = int(rate)
    hd = str(sign_xor_mode) in ("hyb_octant", "hyb_octant_dual2")
    if cutlass.const_expr(r_i == RATE_150):
        a0, b0, m16 = raw
        a1 = m16 & Uint32(0xFFFF)
        b1 = m16 >> Uint32(16)
        z = Uint32(0)
        return _p8k_extract_one_row(a0, a1, z, z, ks, rate, hd), _p8k_extract_one_row(
            b0, b1, z, z, ks, rate, hd
        )
    elif cutlass.const_expr(r_i == RATE_200):
        a0, a1, b0, b1 = raw
        z = Uint32(0)
        return _p8k_extract_one_row(a0, a1, z, z, ks, rate, hd), _p8k_extract_one_row(
            b0, b1, z, z, ks, rate, hd
        )
    elif cutlass.const_expr(r_i == RATE_250):
        a0, a1, b0, b1, e16 = raw
        a2 = e16 & Uint32(0xFFFF)
        b2 = e16 >> Uint32(16)
        z = Uint32(0)
        return _p8k_extract_one_row(a0, a1, a2, z, ks, rate, hd), _p8k_extract_one_row(
            b0, b1, b2, z, ks, rate, hd
        )
    elif cutlass.const_expr(r_i == RATE_300):
        a0, a1, b0, b1, a2, b2 = raw
        z = Uint32(0)
        return _p8k_extract_one_row(a0, a1, a2, z, ks, rate, hd), _p8k_extract_one_row(
            b0, b1, b2, z, ks, rate, hd
        )
    elif cutlass.const_expr(r_i == RATE_350):
        a0, a1, b0, b1, a2, b2, h16 = raw
        a3 = h16 & Uint32(0xFFFF)
        b3 = h16 >> Uint32(16)
        return _p8k_extract_one_row(a0, a1, a2, a3, ks, rate, hd), _p8k_extract_one_row(
            b0, b1, b2, b3, ks, rate, hd
        )
    else:
        a0, a1, b0, b1, a2, a3, b2, b3 = raw
        return _p8k_extract_one_row(a0, a1, a2, a3, ks, rate, hd), _p8k_extract_one_row(
            b0, b1, b2, b3, ks, rate, hd
        )


@cute.jit
def bvt_extract_ks_half_pair8k_const(
    raw,
    ks: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    """Extract (w_lo, w_s3) for a single n8 half."""
    r_i = int(rate)
    hd = str(sign_xor_mode) in ("hyb_octant", "hyb_octant_dual2")
    z = Uint32(0)
    if cutlass.const_expr(r_i == RATE_150):
        a0, a1 = raw
        return _p8k_extract_one_row(a0, a1, z, z, ks, rate, hd)
    elif cutlass.const_expr(r_i == RATE_200):
        a0, a1 = raw
        return _p8k_extract_one_row(a0, a1, z, z, ks, rate, hd)
    elif cutlass.const_expr(r_i == RATE_250):
        a0, a1, a2 = raw
        return _p8k_extract_one_row(a0, a1, a2, z, ks, rate, hd)
    elif cutlass.const_expr(r_i == RATE_300):
        a0, a1, a2 = raw
        return _p8k_extract_one_row(a0, a1, a2, z, ks, rate, hd)
    elif cutlass.const_expr(r_i == RATE_350):
        a0, a1, a2, a3 = raw
        return _p8k_extract_one_row(a0, a1, a2, a3, ks, rate, hd)
    else:
        a0, a1, a2, a3 = raw
        return _p8k_extract_one_row(a0, a1, a2, a3, ks, rate, hd)


@cute.jit
def _p8k_xor_sign_generic(
    p: Uint32,
    w: Uint32,
    lut_bits: cutlass.Constexpr[int],
    n_sign_bits: cutlass.Constexpr[int],
) -> Uint32:
    """Fold 1 or 2 MSB sign bits above `lut_bits` into E4M3x2 sign bits (0x80 / 0x8000)."""
    if cutlass.const_expr(int(lut_bits) == 12 and int(n_sign_bits) == 1):
        return b33_xor_sign13(p, w)
    if cutlass.const_expr(int(lut_bits) == 12 and int(n_sign_bits) == 2):
        return b33_xor_sign14(p, w)
    b0 = int(lut_bits)
    if cutlass.const_expr(b0 >= 7):
        s0 = (w >> Uint32(b0 - 7)) & Uint32(0x80)
    else:
        s0 = (w << Uint32(7 - b0)) & Uint32(0x80)
    if cutlass.const_expr(int(n_sign_bits) == 1):
        return p ^ (s0 | (s0 << Uint32(8)))
    out = p ^ s0
    b1 = b0 + 1
    if cutlass.const_expr(b1 <= 15):
        s1 = (w << Uint32(15 - b1)) & Uint32(0x8000)
    else:
        s1 = (w >> Uint32(b1 - 15)) & Uint32(0x8000)
    return out ^ s1


@cute.jit
def _p8k_unpack_4pairs(
    w_lo: Uint32,
    w_s3: Uint32,
    s_pair: Uint32,
    rate: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    """Unpack 4 x e4m3x2 u16 pairs via PAIR8K or HYB-E4M3 D4-folded octant LUT."""
    k_step = P8K_RATE_KSTEP[int(rate)]
    if cutlass.const_expr(str(sign_xor_mode) in ("hyb_octant", "hyb_octant_dual2")):
        hyb_l = HYB_RATE_LBITS[int(rate)]
        win_mask = (1 << hyb_l) - 1
        eff_entries = (
            (int(lut_entries) // 2)
            if str(sign_xor_mode) == "hyb_octant_dual2"
            else int(lut_entries)
        )
        lb = eff_entries.bit_length() - 1
        sr = 29 - lb
        p0 = b33_hyb_octant_decode_u16(w_lo, s_pair, win_mask, sr, lb)
        p1 = b33_hyb_octant_decode_u16(w_lo >> Uint32(k_step), s_pair, win_mask, sr, lb)
        p2 = b33_hyb_octant_decode_u16(
            w_lo >> Uint32(k_step * 2), s_pair, win_mask, sr, lb
        )
        p3 = b33_hyb_octant_decode_u16(w_s3, s_pair, win_mask, sr, lb)
        return p0, p1, p2, p3
    l_bits = P8K_RATE_LBITS[int(rate)]
    lut_bits = int(lut_entries).bit_length() - 1
    eff_bits = l_bits if l_bits < lut_bits else lut_bits
    idx_mask = (1 << eff_bits) - 1
    w0 = w_lo
    w1 = w_lo >> Uint32(k_step)
    w2 = w_lo >> Uint32(k_step * 2)
    w3 = w_s3
    p0 = b33_ld_shared_u16(s_pair + ((w0 & Uint32(idx_mask)) << Uint32(1)))
    p1 = b33_ld_shared_u16(s_pair + ((w1 & Uint32(idx_mask)) << Uint32(1)))
    p2 = b33_ld_shared_u16(s_pair + ((w2 & Uint32(idx_mask)) << Uint32(1)))
    p3 = b33_ld_shared_u16(s_pair + ((w3 & Uint32(idx_mask)) << Uint32(1)))
    if cutlass.const_expr(str(sign_xor_mode) == "pair_msb" and l_bits > lut_bits):
        n_sign = 2 if (l_bits - lut_bits) >= 2 else 1
        p0 = _p8k_xor_sign_generic(p0, w0, lut_bits, n_sign)
        p1 = _p8k_xor_sign_generic(p1, w1, lut_bits, n_sign)
        p2 = _p8k_xor_sign_generic(p2, w2, lut_bits, n_sign)
        p3 = _p8k_xor_sign_generic(p3, w3, lut_bits, n_sign)
    return p0, p1, p2, p3


@cute.jit
def bvt_unpack_qmma_pair8k(
    w_pair,
    s_pair: Uint32,
    rate: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    """Unpack 8 e4m3 weights -> (b0, b1) u32 pair for mxfp8_mma_m16n8k32.e4m3.e4m3."""
    if cutlass.const_expr(str(sign_xor_mode) in ("hyb_octant", "hyb_octant_dual2")):
        k_step = P8K_RATE_KSTEP[int(rate)]
        hyb_l = HYB_RATE_LBITS[int(rate)]
        win_mask = (1 << hyb_l) - 1
        eff_entries = (
            (int(lut_entries) // 2)
            if str(sign_xor_mode) == "hyb_octant_dual2"
            else int(lut_entries)
        )
        lb = eff_entries.bit_length() - 1
        srb = 28 - lb
        bm = (eff_entries - 1) << 1
        w_lo = w_pair[0]
        w_s3 = w_pair[1]
        b0 = b33_hyb_unpack_2pairs_qmma(
            w_lo, w_lo >> Uint32(k_step), s_pair, win_mask, srb, bm
        )
        b1 = b33_hyb_unpack_2pairs_qmma(
            w_lo >> Uint32(k_step * 2), w_s3, s_pair, win_mask, srb, bm
        )
        return b0, b1
    p0, p1, p2, p3 = _p8k_unpack_4pairs(
        w_pair[0], w_pair[1], s_pair, rate, lut_entries, sign_xor_mode
    )
    return b3_prmt(p0, p1, Uint32(0x5410)), b3_prmt(p2, p3, Uint32(0x5410))


@cute.jit
def bvt_dot_h2x4_pair8k(
    w_pair,
    s_pair: Uint32,
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
    rate: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
) -> Float32:
    """Direct 4x LDS.U16 -> 4x cvt.rn.f16x2.e4m3x2 -> 4x fma.rn.f16x2 -> FP32 (0 IMAD, 0 PRMT!)."""
    p0, p1, p2, p3 = _p8k_unpack_4pairs(
        w_pair[0], w_pair[1], s_pair, rate, lut_entries, sign_xor_mode
    )
    return b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, x0, x1, x2, x3)


@dsl_user_op
def b3_silu_uncapped(x: Float32, *, loc=None, ip=None) -> Float32:
    """Uncapped FP32 SiLU: x / (1 + exp(-x)) via fast ex2.approx.f32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n\t"
            ".reg .f32 %neg, %e, %den;\n\t"
            "mul.f32 %neg, $1, 0fBFB8AA3B;\n\t"
            "ex2.approx.f32 %e, %neg;\n\t"
            "add.f32 %den, %e, 0f3F800000;\n\t"
            "div.approx.f32 %den, 0f3F800000, %den;\n\t"
            "mul.f32 $0, $1, %den;\n\t"
            "}",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_swiglu_uncapped(g: Float32, u: Float32, *, loc=None, ip=None) -> Float32:
    """Uncapped FP32 SwiGLU: silu(g) * u."""
    return b3_silu_uncapped(g, loc=loc, ip=ip) * Float32(u)


@cute.jit
def b3_act_up(u: Float32, clamp_scale: cutlass.Constexpr[float]) -> Float32:
    """Apply symmetric up-projection clamp when clamp_scale > 0.0."""
    lim = float(clamp_scale)
    if cutlass.const_expr(lim <= 0.0):
        return u
    if cutlass.const_expr(lim == 10.0):
        return b3_clamp10(u)
    hi = Float32(lim)
    lo = Float32(-lim)
    v = u if u < hi else hi
    return v if v > lo else lo


@cute.jit
def b3_act_gate(
    g: Float32,
    activation: cutlass.Constexpr[str],
    clamp_scale: cutlass.Constexpr[float],
) -> Float32:
    """Apply gate nonlinearity (silu or gated_relu2) with optional upper clamp before activation."""
    lim = float(clamp_scale)
    if cutlass.const_expr(str(activation) == "silu"):
        if cutlass.const_expr(lim <= 0.0):
            return b3_silu_uncapped(g)
        if cutlass.const_expr(lim == 10.0):
            return b3_silu_cap10(g)
        hi = Float32(lim)
        gc = g if g < hi else hi
        return b3_silu_uncapped(gc)
    # gated_relu2: max(0, min(g, lim))^2
    gc = g
    if cutlass.const_expr(lim > 0.0):
        hi = Float32(lim)
        gc = gc if gc < hi else hi
    z = Float32(0.0)
    r = gc if gc > z else z
    return r * r


@dsl_user_op
def b3_tanh_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    """Fast SM120 FP32 tanh via hardware MUFU tanh.approx.f32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def b3_act_ungated(
    x: Float32,
    activation: cutlass.Constexpr[str],
    clamp_scale: cutlass.Constexpr[float],
) -> Float32:
    """Ungated activation: clamped_relu2 = relu(c * tanh(x / c))^2 or relu2 = relu(x)^2."""
    lim = float(clamp_scale)
    z = Float32(0.0)
    if cutlass.const_expr(str(activation) == "clamped_relu2" and lim > 0.0):
        v = Float32(lim) * b3_tanh_approx(x * Float32(1.0 / lim))
        r = v if v > z else z
        return r * r
    if cutlass.const_expr(str(activation) == "silu"):
        return b3_silu_uncapped(x)
    r = x if x > z else z
    return r * r


@cute.jit
def b3_act_gated(
    g: Float32,
    u: Float32,
    activation: cutlass.Constexpr[str],
    clamp_scale: cutlass.Constexpr[float],
) -> Float32:
    """Fused gated activation (2 * inter W1): gate_fn(g, clamp_scale) * up_fn(u, clamp_scale).

    Note: ``activation="gated_relu2"`` evaluates gated ``relu2(g) * up_clamp(u)``; ungated
    ``"relu2"`` / ``"clamped_relu2"`` architectures require a single-projection W1 path.
    """
    lim = float(clamp_scale)
    if cutlass.const_expr(str(activation) == "silu" and lim == 10.0):
        return b3_swiglu_cap10(g, u)
    if cutlass.const_expr(str(activation) == "silu" and lim <= 0.0):
        return b3_swiglu_uncapped(g, u)
    return b3_act_gate(g, activation, clamp_scale) * b3_act_up(u, clamp_scale)


@cute.jit
def bvt_load_codebook_smem_v4_n(
    s_pair: Uint32,
    lut_ptr: cute.Pointer,
    lut_row: Int32,
    tid: Int32,
    n_threads: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int],
):
    """Load one codebook LUT row (`lut_entries * 2` B, 16..16384 entries) into 16B-aligned SMEM via v4."""
    n_v4 = int(lut_entries) // 8
    row_bytes = int(lut_entries) * 2
    lut_i64 = Int64(lut_ptr.toint()) + Int64(lut_row) * Int64(row_bytes)
    n_iters = (n_v4 + int(n_threads) - 1) // int(n_threads)
    for ii in cutlass.range_constexpr(n_iters):
        idx = tid + Int32(ii * int(n_threads))
        if cutlass.const_expr(n_v4 % int(n_threads) == 0):
            v0, v1, v2, v3 = b33_ld_nc_v4_u32(lut_i64 + Int64(idx) * Int64(16))
            b33_st_shared_v4_u32(s_pair + Uint32(idx << Int32(4)), v0, v1, v2, v3)
        else:
            if idx < Int32(n_v4):
                v0, v1, v2, v3 = b33_ld_nc_v4_u32(lut_i64 + Int64(idx) * Int64(16))
                b33_st_shared_v4_u32(s_pair + Uint32(idx << Int32(4)), v0, v1, v2, v3)


__all__ = [
    "P8K_RATE_KSTEP",
    "P8K_RATE_LBITS",
    "P8K_RATE_SB_BYTES",
    "RATE_150",
    "RATE_200",
    "RATE_250",
    "RATE_300",
    "RATE_350",
    "RATE_400_RAW",
    "b3_act_gate",
    "b3_act_gated",
    "b3_act_ungated",
    "b3_tanh_approx",
    "b3_act_up",
    "b3_silu_uncapped",
    "b3_swiglu_uncapped",
    "b33_e4m3x2x4_dot_h2x4_f32",
    "b33_e4m3x8_to_h2x4_unscaled",
    "b33_fma_f32",
    "b33_ld_na_evict_u16",
    "b33_ld_na_evict_u32",
    "b33_ld_na_evict_v2_u32",
    "b33_ld_na_evict_v4_u32",
    "b33_ld_na_u32",
    "b33_ld_na_v2_u32",
    "b33_ld_na_v4_u32",
    "b33_ld_nc_v4_u32",
    "b33_ld_shared_u16",
    "b33_mma_4x_e4m3_sfb127",
    "b33_mma_4x_e4m3_sfb125",
    "b33_mma_4x_e4m3_sfb124",
    "b33_mma_4x_e4m3_sfb_const",
    "b33_mma_4x_e4m3_sfb_u32",
    "b33_shfl_xor_u32",
    "b33_hyb_octant_decode_u16",
    "HYB_RATE_LBITS",
    "DUAL2_HI_RATE_IDS",
    "DUAL2_LO_RATE_IDS",
    "DUAL2_PLANE_SPEC",
    "DUAL2_RATE_IDS",
    "RATE_450_DUAL2",
    "RATE_500_DUAL2",
    "RATE_550_DUAL2",
    "RATE_600_DUAL2",
    "_n32k64_sb_bytes_dyn",
    "dual2_plane_params",
    "is_dual2_rate",
    "b33_red_add_f32",
    "b33_red_add_v2_f32",
    "b33_red_add_v4_f32",
    "b33_st_shared_v2_u32",
    "b33_st_shared_v4_u32",
    "b33_ue8m0_to_f32",
    "b33_xor_sign13",
    "b33_xor_sign14",
    "bvt_dot_h2x4_pair8k",
    "bvt_extract_ks_half_pair8k_const",
    "bvt_extract_ks_pair8k_const",
    "bvt_load_codebook_smem_v4_n",
    "bvt_load_raw_const",
    "bvt_load_raw_half_const",
    "bvt_unpack_qmma_pair8k",
    "bvt_ldg_n32k64_raw",
    "bvt_halo_n32k64_const",
    "create_l2_evict_first_policy",
]


# =============================================================================
# 4. Frozen Coalition HYB-8K-D2 / HYB-4K-D4 (4x32) Zero-Shuffle D=64 Ring Ops
# =============================================================================

HYB4X32_RATE_SB32_BYTES = {
    0: 192,
    1: 256,
    3: 320,
    5: 384,
    6: 448,
    7: 512,
    8: 640,
    9: 704,
    10: 768,
    12: 576,
}
HYB4X32_RATE_SBITS = {0: 10, 1: 10, 3: 10, 5: 10, 6: 9, 7: 8}
HYB4X32_RATE_WINBITS = {0: 13, 1: 14, 3: 15, 5: 16, 6: 16, 7: 16}


@cute.jit
def _hyb4x32_sb32_bytes_dyn(rate: Int32) -> Int64:
    """Return exact (N=32, K=32) tile stride (64 * K_STEP bytes) for hyb_4x32 rate_id."""
    res = Int64(512)
    if rate == Int32(0):
        res = Int64(192)
    elif rate == Int32(1):
        res = Int64(256)
    elif rate == Int32(3):
        res = Int64(320)
    elif rate == Int32(5):
        res = Int64(384)
    elif rate == Int32(6):
        res = Int64(448)
    elif rate == Int32(8):
        res = Int64(640)
    elif rate == Int32(9):
        res = Int64(704)
    elif rate == Int32(10):
        res = Int64(768)
    elif rate == Int32(12):
        res = Int64(576)
    return res


@dsl_user_op
def b33_hyb_d2_decode_u16(
    win: Uint32,
    s_lut: Uint32,
    win_mask: cutlass.Constexpr[int],
    sr: cutlass.Constexpr[int],
    lb: cutlass.Constexpr[int],
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """HYB-8K-D2 pair decode: 1 IMAD + quadrant LUT + 2 independent sign bits (ZERO PRMT!)."""
    wm = int(win_mask)
    srb = int(sr) - 1
    bm = ((1 << int(lb)) - 1) << 1
    asm = (
        "{\n"
        "  .reg .u32 h, idx, p, sgn;\n"
        "  .reg .u16 q;\n"
        f"  and.b32 idx, $1, {wm};\n"
        "  mad.lo.u32 h, idx, 0x61C86A4D, 0x85EBCA6B;\n"
        f"  shr.u32 idx, h, {srb}; and.b32 idx, idx, {bm}; add.u32 idx, $2, idx;\n"
        "  ld.shared.u16 q, [idx];\n"
        "  cvt.u32.u16 p, q;\n"
        "  shr.u32 sgn, h, 30; mul.lo.u32 sgn, sgn, 0x4080;\n"
        "  lop3.b32 $0, p, sgn, 0x8080, 0x78;\n"
        "}"
    )
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(win).ir_value(loc=loc, ip=ip),
                Uint32(s_lut).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b33_hyb_d2_unpack_2pairs_qmma(
    w0: Uint32,
    w1: Uint32,
    s_lut: Uint32,
    win_mask: cutlass.Constexpr[int],
    srb: cutlass.Constexpr[int],
    bm: cutlass.Constexpr[int],
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Fused 2-pair HYB-8K-D2 unpack -> 1x u32 (4 E4M3 weights) for QMMA with ZERO PRMT!"""
    wm = int(win_mask)
    srb_i = int(srb)
    bm_i = int(bm)
    asm = (
        "{\n"
        "  .reg .u32 h0, h1, t0, t1, p0;\n"
        "  .reg .u16 q0, q1;\n"
        f"  and.b32 t0, $1, {wm};\n"
        f"  and.b32 t1, $2, {wm};\n"
        "  mad.lo.u32 h0, t0, 0x61C86A4D, 0x85EBCA6B;\n"
        "  mad.lo.u32 h1, t1, 0x61C86A4D, 0x85EBCA6B;\n"
        f"  shr.u32 t0, h0, {srb_i}; and.b32 t0, t0, {bm_i}; add.u32 t0, $3, t0;\n"
        f"  shr.u32 t1, h1, {srb_i}; and.b32 t1, t1, {bm_i}; add.u32 t1, $3, t1;\n"
        "  ld.shared.u16 q0, [t0];\n"
        "  ld.shared.u16 q1, [t1];\n"
        "  prmt.b32 t0, h0, h1, 0x7632;\n"
        "  shr.u32 t1, t0, 7;\n"
        "  lop3.b32 t0, t0, t1, 0x80008000, 0xE4;\n"
        "  mov.b32 p0, {q0, q1};\n"
        "  lop3.b32 $0, p0, t0, 0x80808080, 0x78;\n"
        "}"
    )
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(w0).ir_value(loc=loc, ip=ip),
                Uint32(w1).ir_value(loc=loc, ip=ip),
                Uint32(s_lut).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _ld_u32_ring(
    ring_ptr: Int64,
    idx: Int32,
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool],
    evict_first: cutlass.Constexpr[bool] = True,
) -> Uint32:
    addr = ring_ptr + (Int64(idx) << Int64(2))
    if cutlass.const_expr(use_noalloc and evict_first):
        return b33_ld_na_evict_u32(addr, l2_policy)
    if cutlass.const_expr(use_noalloc):
        return b33_ld_na_u32(addr)
    return b3_ld_cs_u32(addr)


@cute.jit
def _ld_v2_ring(
    ring_ptr: Int64,
    idx: Int32,
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool],
    evict_first: cutlass.Constexpr[bool] = True,
):
    addr = ring_ptr + (Int64(idx) << Int64(2))
    if cutlass.const_expr(use_noalloc and evict_first):
        return b33_ld_na_evict_v2_u32(addr, l2_policy)
    if cutlass.const_expr(use_noalloc):
        return b33_ld_na_v2_u32(addr)
    return b3_ld_cs_v2_u32(addr)


@cute.jit
def _ld_v4_ring(
    ring_ptr: Int64,
    idx: Int32,
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool],
    evict_first: cutlass.Constexpr[bool] = True,
):
    addr = ring_ptr + (Int64(idx) << Int64(2))
    if cutlass.const_expr(use_noalloc and evict_first):
        return b33_ld_na_evict_v4_u32(addr, l2_policy)
    if cutlass.const_expr(use_noalloc):
        return b33_ld_na_v4_u32(addr)
    return b3_ld_cs_v4_u32(addr)


@cute.jit
def bvt_load_slice_4x32_const(
    ring_ptr: Int64,
    t4: Int32,
    rate: cutlass.Constexpr[int],
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool] = True,
):
    """Load one lane's zero-shuffle 16-pair Slice4x32 (<=5 u32 regs) with vectorized LDG.E.64/128."""
    k_step = P8K_RATE_KSTEP[int(rate)]
    s_bits = HYB4X32_RATE_SBITS[int(rate)]
    ring_words = 2 * k_step
    lane_bits = 16 * k_step
    need_bits = 16 * k_step + s_bits
    need_u32 = (need_bits + 31) // 32
    bit_start = t4 * Int32(lane_bits)
    w0 = bit_start >> Int32(5)
    # R400 (k=8, ring_words=16): w0 in {0,4,8,12} is 16B-aligned -> 1x LDG.E.128 + 1x LDG.E.32!
    if cutlass.const_expr(k_step == 8 and need_u32 == 5):
        u0, u1, u2, u3 = _ld_v4_ring(ring_ptr, w0, l2_policy, use_noalloc)
        idx4 = w0 + Int32(4)
        idx4 = (idx4 - Int32(16)) if idx4 >= Int32(16) else idx4
        u4 = _ld_u32_ring(ring_ptr, idx4, l2_policy, use_noalloc)
        return (u0, u1, u2, u3, u4)
    # R200 (k=4, ring_words=8): w0 in {0,2,4,6} is 8B-aligned -> 1x LDG.E.64 + 1x LDG.E.32!
    if cutlass.const_expr(k_step == 4 and need_u32 == 3):
        u0, u1 = _ld_v2_ring(ring_ptr, w0, l2_policy, use_noalloc)
        idx2 = w0 + Int32(2)
        idx2 = (idx2 - Int32(8)) if idx2 >= Int32(8) else idx2
        u2 = _ld_u32_ring(ring_ptr, idx2, l2_policy, use_noalloc)
        return (u0, u1, u2)
    if cutlass.const_expr((lane_bits & 31) == 0):
        out = []
        for i in cutlass.range_constexpr(need_u32):
            idx = w0 + Int32(i)
            idx = (idx - Int32(ring_words)) if idx >= Int32(ring_words) else idx
            out.append(_ld_u32_ring(ring_ptr, idx, l2_policy, use_noalloc))
        return tuple(out)
    else:
        load_u32 = (need_bits + 16 + 31) // 32
        raw = []
        for i in cutlass.range_constexpr(load_u32):
            idx = w0 + Int32(i)
            idx = (idx - Int32(ring_words)) if idx >= Int32(ring_words) else idx
            raw.append(_ld_u32_ring(ring_ptr, idx, l2_policy, use_noalloc))
        shift16 = (t4 & Int32(1)) != Int32(0)
        out = []
        for i in cutlass.range_constexpr(need_u32):
            sh = b3_shf_r(raw[i], raw[i + 1], 16)
            out.append(sh if shift16 else raw[i])
        return tuple(out)


@cute.jit
def _extract_4x32_win(
    sl,
    p_idx: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
) -> Uint32:
    k_step = P8K_RATE_KSTEP[int(rate)]
    win_bits = HYB4X32_RATE_WINBITS[int(rate)]
    bpos = int(p_idx) * k_step
    wi = bpos >> 5
    sh = bpos & 31
    if cutlass.const_expr(sh == 0):
        return sl[wi]
    if cutlass.const_expr(sh + win_bits <= 32):
        return sl[wi] >> Uint32(sh)
    return b3_shf_r(sl[wi], sl[wi + 1], sh)


@cute.jit
def bvt_unpack_4x32_qmma_ni(
    sl,
    s_lut: Uint32,
    ni: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    """Decode row ni (0..3) from Slice4x32 -> (b0, b1) u32 pair for m16n8k32 QMMA."""
    win_bits = HYB4X32_RATE_WINBITS[int(rate)]
    win_mask = (1 << win_bits) - 1
    p0_idx = int(ni) * 4
    w0 = _extract_4x32_win(sl, p0_idx + 0, rate)
    w1 = _extract_4x32_win(sl, p0_idx + 1, rate)
    w2 = _extract_4x32_win(sl, p0_idx + 2, rate)
    w3 = _extract_4x32_win(sl, p0_idx + 3, rate)
    if cutlass.const_expr(str(sign_xor_mode) == "pair_msb_swap"):
        eff_entries = 2048 if int(lut_entries) >= 4096 else int(lut_entries)
        lb = eff_entries.bit_length() - 1
        srb = 28 - lb
        bm = (eff_entries - 1) << 1
        b0 = b33_hyb_unpack_2pairs_qmma(w0, w1, s_lut, win_mask, srb, bm)
        b1 = b33_hyb_unpack_2pairs_qmma(w2, w3, s_lut, win_mask, srb, bm)
        return b0, b1
    else:
        eff_entries = int(lut_entries)
        lb = eff_entries.bit_length() - 1
        srb = 29 - lb
        bm = (eff_entries - 1) << 1
        b0 = b33_hyb_d2_unpack_2pairs_qmma(w0, w1, s_lut, win_mask, srb, bm)
        b1 = b33_hyb_d2_unpack_2pairs_qmma(w2, w3, s_lut, win_mask, srb, bm)
        return b0, b1


@cute.jit
def bvt_dot_4x32_h2x4_ni(
    sl,
    s_lut: Uint32,
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
    ni: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
) -> Float32:
    """Decode row ni (0..3) from Slice4x32 and compute native half2x4 FMA dot -> FP32."""
    win_bits = HYB4X32_RATE_WINBITS[int(rate)]
    win_mask = (1 << win_bits) - 1
    p0_idx = int(ni) * 4
    w0 = _extract_4x32_win(sl, p0_idx + 0, rate)
    w1 = _extract_4x32_win(sl, p0_idx + 1, rate)
    w2 = _extract_4x32_win(sl, p0_idx + 2, rate)
    w3 = _extract_4x32_win(sl, p0_idx + 3, rate)
    if cutlass.const_expr(str(sign_xor_mode) == "pair_msb_swap"):
        eff_entries = 2048 if int(lut_entries) >= 4096 else int(lut_entries)
        lb = eff_entries.bit_length() - 1
        sr = 29 - lb
        p0 = b33_hyb_octant_decode_u16(w0, s_lut, win_mask, sr, lb)
        p1 = b33_hyb_octant_decode_u16(w1, s_lut, win_mask, sr, lb)
        p2 = b33_hyb_octant_decode_u16(w2, s_lut, win_mask, sr, lb)
        p3 = b33_hyb_octant_decode_u16(w3, s_lut, win_mask, sr, lb)
    else:
        eff_entries = int(lut_entries)
        lb = eff_entries.bit_length() - 1
        sr = 30 - lb
        p0 = b33_hyb_d2_decode_u16(w0, s_lut, win_mask, sr, lb)
        p1 = b33_hyb_d2_decode_u16(w1, s_lut, win_mask, sr, lb)
        p2 = b33_hyb_d2_decode_u16(w2, s_lut, win_mask, sr, lb)
        p3 = b33_hyb_d2_decode_u16(w3, s_lut, win_mask, sr, lb)
    return b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, x0, x1, x2, x3)


# =============================================================================
# 6. Frozen-ABI Candidate: Warp-Striped (N32, K64) Superblock (2 x blk_K=32 rings)
#    SB_BYTES = 128 * k_step = {384, 512, 640, 768, 896, 1024} B (128B-aligned)
#    Schedule: rate_ids=[0,1,3,5,6,7], k_step=[3,4,5,6,7,8], s_bits=[11,11,11,10,10,10]
#    Window L = s_bits + k_step = [14, 15, 16, 16, 17, 18] (100% uint32 clean!)
#    sign_xor_mode = "hash_msb_d2" (h[30]->bit 7, h[31]->bit 15 via LOP3 0x78)
# =============================================================================

N32K64_RATE_IDS = (0, 1, 3, 5, 6, 7)
N32K64_RATE_ID_TO_SLOT = {0: 0, 1: 1, 3: 2, 5: 3, 6: 4, 7: 5}
N32K64_RATE_KSTEP = {0: 3, 1: 4, 3: 5, 5: 6, 6: 7, 7: 8}
N32K64_RATE_SBITS_FLAGSHIP = (11, 11, 11, 10, 9, 8)
N32K64_RATE_SBITS_FAST = (11, 11, 10, 10, 9, 8)
N32K64_RATE_SBITS = {0: 11, 1: 11, 3: 11, 5: 10, 6: 9, 7: 8}
N32K64_RATE_WINBITS = {0: 14, 1: 15, 3: 16, 5: 16, 6: 16, 7: 16}
N32K64_RATE_SB_BYTES = {
    0: 384,
    1: 512,
    3: 640,
    5: 768,
    6: 896,
    7: 1024,
    8: 1280,
    9: 1408,
    10: 1536,
    12: 1152,
}


def pack_n32k64_rate_sbits(s_bits) -> int:
    """Pack 6 per-rate s_bits nibbles for rate_ids=(0,1,3,5,6,7) into a 24-bit int.

    Validates each s_bits in [1, 15] and window L = s_bits + k_step <= 18 (16-bit wrap halo + uint32 window).
    """
    seq = tuple(int(x) for x in s_bits)
    if len(seq) != 6:
        raise ValueError(
            f"Expected 6 rate_s_bits entries for {N32K64_RATE_IDS}; got {list(seq)}"
        )
    packed = 0
    for i, sb in enumerate(seq):
        if not (1 <= sb <= 15):
            raise ValueError(f"rate_s_bits[{i}]={sb} out of valid range [1, 15]")
        ks = N32K64_RATE_KSTEP[N32K64_RATE_IDS[i]]
        if sb + ks > 18:
            raise ValueError(
                f"rate_s_bits[{i}]={sb} + k_step={ks} = {sb + ks} exceeds max L=18 window"
            )
        packed |= (sb & 0xF) << (4 * i)
    return packed


def unpack_n32k64_rate_sbits(
    rate_s_bits_packed: int,
) -> tuple[int, int, int, int, int, int]:
    p = int(rate_s_bits_packed)
    return tuple((p >> (4 * i)) & 0xF for i in range(6))


N32K64_DEFAULT_SBITS_PACKED = pack_n32k64_rate_sbits(N32K64_RATE_SBITS_FLAGSHIP)


def n32k64_win_bits(
    rate: int, rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED
) -> int:
    """Return L = s_bits + k_step for a single-plane rate id under the header-driven schedule."""
    r = int(rate)
    slot = N32K64_RATE_ID_TO_SLOT[r]
    sb = (int(rate_s_bits_packed) >> (4 * slot)) & 0xF
    return sb + N32K64_RATE_KSTEP[r]


@dsl_user_op
def b33_shfl_idx_u32(val: Uint32, src_lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(val).ir_value(loc=loc, ip=ip),
                Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def bvt_ldg_n32k64_raw(
    sb_ptr: Int64,
    lane: Int32,
    rate: cutlass.Constexpr[int],
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool] = True,
    evict_first: cutlass.Constexpr[bool] = True,
):
    """Issue raw coalesced LDG.E.128/64/32 weight loads for one (N32, K64) superblock (NO shfl stall).

    When use_noalloc=True and evict_first=False, emits ld.global.nc.L1::no_allocate (bypasses L1,
    keeps hot Zipf experts resident in GB202's 96 MiB L2 across consecutive M16/M128 tiles).
    """
    r = int(rate)
    l64 = Int64(lane)
    if cutlass.const_expr(r == RATE_150):
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1 = b33_ld_na_evict_v2_u32(sb_ptr + (l64 << Int64(3)), l2_policy)
            w2 = b33_ld_na_evict_u32(sb_ptr + Int64(256) + (l64 << Int64(2)), l2_policy)
        elif cutlass.const_expr(use_noalloc):
            w0, w1 = b33_ld_na_v2_u32(sb_ptr + (l64 << Int64(3)))
            w2 = b33_ld_na_u32(sb_ptr + Int64(256) + (l64 << Int64(2)))
        else:
            w0, w1 = b3_ld_cs_v2_u32(sb_ptr + (l64 << Int64(3)))
            w2 = b3_ld_cs_u32(sb_ptr + Int64(256) + (l64 << Int64(2)))
        return (w0, w1, w2)
    elif cutlass.const_expr(r == RATE_200):
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1, w2, w3 = b33_ld_na_evict_v4_u32(
                sb_ptr + (l64 << Int64(4)), l2_policy
            )
        elif cutlass.const_expr(use_noalloc):
            w0, w1, w2, w3 = b33_ld_na_v4_u32(sb_ptr + (l64 << Int64(4)))
        else:
            w0, w1, w2, w3 = b3_ld_cs_v4_u32(sb_ptr + (l64 << Int64(4)))
        return (w0, w1, w2, w3)
    elif cutlass.const_expr(r == RATE_250):
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1, w2, w3 = b33_ld_na_evict_v4_u32(
                sb_ptr + (l64 << Int64(4)), l2_policy
            )
            w4 = b33_ld_na_evict_u32(sb_ptr + Int64(512) + (l64 << Int64(2)), l2_policy)
        elif cutlass.const_expr(use_noalloc):
            w0, w1, w2, w3 = b33_ld_na_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4 = b33_ld_na_u32(sb_ptr + Int64(512) + (l64 << Int64(2)))
        else:
            w0, w1, w2, w3 = b3_ld_cs_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4 = b3_ld_cs_u32(sb_ptr + Int64(512) + (l64 << Int64(2)))
        return (w0, w1, w2, w3, w4)
    elif cutlass.const_expr(r == RATE_300):
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1, w2, w3 = b33_ld_na_evict_v4_u32(
                sb_ptr + (l64 << Int64(4)), l2_policy
            )
            w4, w5 = b33_ld_na_evict_v2_u32(
                sb_ptr + Int64(512) + (l64 << Int64(3)), l2_policy
            )
        elif cutlass.const_expr(use_noalloc):
            w0, w1, w2, w3 = b33_ld_na_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5 = b33_ld_na_v2_u32(sb_ptr + Int64(512) + (l64 << Int64(3)))
        else:
            w0, w1, w2, w3 = b3_ld_cs_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5 = b3_ld_cs_v2_u32(sb_ptr + Int64(512) + (l64 << Int64(3)))
        return (w0, w1, w2, w3, w4, w5)
    elif cutlass.const_expr(r == RATE_350):
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1, w2, w3 = b33_ld_na_evict_v4_u32(
                sb_ptr + (l64 << Int64(4)), l2_policy
            )
            w4, w5 = b33_ld_na_evict_v2_u32(
                sb_ptr + Int64(512) + (l64 << Int64(3)), l2_policy
            )
            w6 = b33_ld_na_evict_u32(sb_ptr + Int64(768) + (l64 << Int64(2)), l2_policy)
        elif cutlass.const_expr(use_noalloc):
            w0, w1, w2, w3 = b33_ld_na_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5 = b33_ld_na_v2_u32(sb_ptr + Int64(512) + (l64 << Int64(3)))
            w6 = b33_ld_na_u32(sb_ptr + Int64(768) + (l64 << Int64(2)))
        else:
            w0, w1, w2, w3 = b3_ld_cs_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5 = b3_ld_cs_v2_u32(sb_ptr + Int64(512) + (l64 << Int64(3)))
            w6 = b3_ld_cs_u32(sb_ptr + Int64(768) + (l64 << Int64(2)))
        return (w0, w1, w2, w3, w4, w5, w6)
    else:
        if cutlass.const_expr(use_noalloc and evict_first):
            w0, w1, w2, w3 = b33_ld_na_evict_v4_u32(
                sb_ptr + (l64 << Int64(4)), l2_policy
            )
            w4, w5, w6, w7 = b33_ld_na_evict_v4_u32(
                sb_ptr + Int64(512) + (l64 << Int64(4)), l2_policy
            )
        elif cutlass.const_expr(use_noalloc):
            w0, w1, w2, w3 = b33_ld_na_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5, w6, w7 = b33_ld_na_v4_u32(sb_ptr + Int64(512) + (l64 << Int64(4)))
        else:
            w0, w1, w2, w3 = b3_ld_cs_v4_u32(sb_ptr + (l64 << Int64(4)))
            w4, w5, w6, w7 = b3_ld_cs_v4_u32(sb_ptr + Int64(512) + (l64 << Int64(4)))
        return (w0, w1, w2, w3, w4, w5, w6, w7)


@cute.jit
def bvt_halo_n32k64_const(
    raw,
    lane: Int32,
    rate: cutlass.Constexpr[int],
):
    """Complete shfl.sync.idx.b32 halo grab on raw LDG tuple -> (sl_a, sl_b)."""
    r = int(rate)
    src_lane = (lane & Int32(0x1C)) | ((lane + Int32(1)) & Int32(3))
    if cutlass.const_expr(r == RATE_150):
        w0, w1, w2 = raw
        ab0 = b3_prmt(w0, w1, Uint32(0x7610))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        a1 = b3_prmt(w1, halo_ab, Uint32(0x5410))
        halo_b = halo_ab >> Uint32(16)
        return (w0, a1), (w1, w2, halo_b)
    elif cutlass.const_expr(r == RATE_200):
        w0, w1, w2, w3 = raw
        ab0 = b3_prmt(w0, w2, Uint32(0x5410))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        halo_a = halo_ab & Uint32(0xFFFF)
        halo_b = halo_ab >> Uint32(16)
        return (w0, w1, halo_a), (w2, w3, halo_b)
    elif cutlass.const_expr(r == RATE_250):
        w0, w1, w2, w3, w4 = raw
        ab0 = b3_prmt(w0, w2, Uint32(0x7610))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        a2 = b3_prmt(w2, halo_ab, Uint32(0x5410))
        halo_b = halo_ab >> Uint32(16)
        return (w0, w1, a2), (w2, w3, w4, halo_b)
    elif cutlass.const_expr(r == RATE_300):
        w0, w1, w2, w3, w4, w5 = raw
        ab0 = b3_prmt(w0, w3, Uint32(0x5410))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        halo_a = halo_ab & Uint32(0xFFFF)
        halo_b = halo_ab >> Uint32(16)
        return (w0, w1, w2, halo_a), (w3, w4, w5, halo_b)
    elif cutlass.const_expr(r == RATE_350):
        w0, w1, w2, w3, w4, w5, w6 = raw
        ab0 = b3_prmt(w0, w3, Uint32(0x7610))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        a3 = b3_prmt(w3, halo_ab, Uint32(0x5410))
        halo_b = halo_ab >> Uint32(16)
        return (w0, w1, w2, a3), (w3, w4, w5, w6, halo_b)
    else:
        w0, w1, w2, w3, w4, w5, w6, w7 = raw
        ab0 = b3_prmt(w0, w4, Uint32(0x5410))
        halo_ab = b33_shfl_idx_u32(ab0, src_lane)
        halo_a = halo_ab & Uint32(0xFFFF)
        halo_b = halo_ab >> Uint32(16)
        return (w0, w1, w2, w3, halo_a), (w4, w5, w6, w7, halo_b)


@cute.jit
def bvt_load_n32k64_const(
    sb_ptr: Int64,
    lane: Int32,
    rate: cutlass.Constexpr[int],
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool] = True,
    evict_first: cutlass.Constexpr[bool] = True,
):
    """Coalesced warp-striped (N32, K64) superblock load + 1 early shfl.sync.idx.b32 halo grab.

    ZERO LDG.U16! Uses 128B-aligned coalesced LDG.E.128 (v4) on R200..R400:
      R150 (384B):  v2 @ [0..255] + u32 @ [256..383]
      R200 (512B):  v4 @ [0..511]
      R250 (640B):  v4 @ [0..511] + u32 @ [512..639]
      R300 (768B):  v4 @ [0..511] + v2  @ [512..767]
      R350 (896B):  v4 @ [0..511] + v2  @ [512..767] + u32 @ [768..895]
      R400 (1024B): v4 @ [0..511] + v4  @ [512..1023]
    Returns (sl_a, sl_b) where sl_a is bit-0 aligned for k32_a and sl_b is bit-0 (even k_step)
    or bit-16 (odd k_step) aligned for independent k32_b.
    """
    raw = bvt_ldg_n32k64_raw(sb_ptr, lane, rate, l2_policy, use_noalloc, evict_first)
    return bvt_halo_n32k64_const(raw, lane, rate)


@cute.jit
def _extract_n32k64_win(
    sl,
    p_idx: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    base_bit: cutlass.Constexpr[int] = 0,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
) -> Uint32:
    """Extract L-bit window (L up to 18) in full uint32 from warp-striped slice tuple."""
    k_step = N32K64_RATE_KSTEP[int(rate)]
    win_bits = n32k64_win_bits(int(rate), int(rate_s_bits_packed))
    bpos = int(base_bit) + int(p_idx) * k_step
    wi = bpos >> 5
    sh = bpos & 31
    if cutlass.const_expr(sh == 0):
        return sl[wi]
    if cutlass.const_expr(sh + win_bits <= 32):
        return sl[wi] >> Uint32(sh)
    return b3_shf_r(sl[wi], sl[wi + 1], sh)


@cute.jit
def bvt_unpack_n32k64_qmma_ni(
    sl,
    s_lut: Uint32,
    ni: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    base_bit: cutlass.Constexpr[int] = 0,
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "hash_msb_d2",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
):
    """Decode row ni (0..3) from N32K64 slice -> (b0, b1) u32 pair for m16n8k32 QMMA."""
    win_bits = n32k64_win_bits(int(rate), int(rate_s_bits_packed))
    win_mask = (1 << win_bits) - 1
    p0_idx = int(ni) * 4
    w0 = _extract_n32k64_win(sl, p0_idx + 0, rate, base_bit, rate_s_bits_packed)
    w1 = _extract_n32k64_win(sl, p0_idx + 1, rate, base_bit, rate_s_bits_packed)
    w2 = _extract_n32k64_win(sl, p0_idx + 2, rate, base_bit, rate_s_bits_packed)
    w3 = _extract_n32k64_win(sl, p0_idx + 3, rate, base_bit, rate_s_bits_packed)
    if cutlass.const_expr(str(sign_xor_mode) == "pair_msb_swap"):
        eff_entries = 2048 if int(lut_entries) >= 4096 else int(lut_entries)
        lb = eff_entries.bit_length() - 1
        srb = 28 - lb
        bm = (eff_entries - 1) << 1
        b0 = b33_hyb_unpack_2pairs_qmma(w0, w1, s_lut, win_mask, srb, bm)
        b1 = b33_hyb_unpack_2pairs_qmma(w2, w3, s_lut, win_mask, srb, bm)
        return b0, b1
    else:
        # Explicit sign_xor_mode == "hash_msb_d2": h[30]->bit 7, h[31]->bit 15 via LOP3 0x78
        eff_entries = int(lut_entries)
        lb = eff_entries.bit_length() - 1
        srb = 29 - lb
        bm = (eff_entries - 1) << 1
        b0 = b33_hyb_d2_unpack_2pairs_qmma(w0, w1, s_lut, win_mask, srb, bm)
        b1 = b33_hyb_d2_unpack_2pairs_qmma(w2, w3, s_lut, win_mask, srb, bm)
        return b0, b1


@cute.jit
def bvt_dot_n32k64_h2x4_ni(
    sl,
    s_lut: Uint32,
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
    ni: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    base_bit: cutlass.Constexpr[int] = 0,
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "hash_msb_d2",
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
) -> Float32:
    """Decode row ni (0..3) from N32K64 slice and compute native half2x4 FMA dot -> FP32."""
    win_bits = n32k64_win_bits(int(rate), int(rate_s_bits_packed))
    win_mask = (1 << win_bits) - 1
    p0_idx = int(ni) * 4
    w0 = _extract_n32k64_win(sl, p0_idx + 0, rate, base_bit, rate_s_bits_packed)
    w1 = _extract_n32k64_win(sl, p0_idx + 1, rate, base_bit, rate_s_bits_packed)
    w2 = _extract_n32k64_win(sl, p0_idx + 2, rate, base_bit, rate_s_bits_packed)
    w3 = _extract_n32k64_win(sl, p0_idx + 3, rate, base_bit, rate_s_bits_packed)
    if cutlass.const_expr(str(sign_xor_mode) == "pair_msb_swap"):
        eff_entries = 2048 if int(lut_entries) >= 4096 else int(lut_entries)
        lb = eff_entries.bit_length() - 1
        sr = 29 - lb
        p0 = b33_hyb_octant_decode_u16(w0, s_lut, win_mask, sr, lb)
        p1 = b33_hyb_octant_decode_u16(w1, s_lut, win_mask, sr, lb)
        p2 = b33_hyb_octant_decode_u16(w2, s_lut, win_mask, sr, lb)
        p3 = b33_hyb_octant_decode_u16(w3, s_lut, win_mask, sr, lb)
    else:
        # Explicit sign_xor_mode == "hash_msb_d2": h[30]->bit 7, h[31]->bit 15 via LOP3 0x78
        eff_entries = int(lut_entries)
        lb = eff_entries.bit_length() - 1
        sr = 30 - lb
        p0 = b33_hyb_d2_decode_u16(w0, s_lut, win_mask, sr, lb)
        p1 = b33_hyb_d2_decode_u16(w1, s_lut, win_mask, sr, lb)
        p2 = b33_hyb_d2_decode_u16(w2, s_lut, win_mask, sr, lb)
        p3 = b33_hyb_d2_decode_u16(w3, s_lut, win_mask, sr, lb)
    return b33_e4m3x2x4_dot_h2x4_f32(p0, p1, p2, p3, x0, x1, x2, x3)
