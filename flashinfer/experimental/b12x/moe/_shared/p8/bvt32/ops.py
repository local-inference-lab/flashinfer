# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 PTX/DSL Ops for BVT v3.2 (Zero-SMEM e2m1 + R400_DUAL2).

Implements the full BVT v3.1/v3.2 rate menu (rates 0..7 bit-identical to BVT v3.1 +
rate 8 = R400_DUAL2 dual-plane W_hi + 0.25*W_lo with sfb=127/125 and 0 extra scale bytes)
in pure CuTeDSL with ZERO .cu/.so/nvcc/ctypes dependencies.

BVT v3.1 format & trellis decode architecture based on Block Vector Trellis (BVT) by
Derek Yates / Eidonix (https://github.com/eidonix-ai/bvt, Apache-2.0).
"""

from __future__ import annotations

from typing import Tuple

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, dsl_user_op

# =============================================================================
# 1. Exact Hardware Constants (Bit-Exact with BVT v3.1 / v3.2 Spec)
# =============================================================================

BVT3_NUM_RATES = 9  # 0..7 = BVT3_175..BVT3_400_RAW, 8 = BVT32_R400_DUAL2
BVT3_MAX_EXPERTS = 512

BVT3_KMIX = 0x9E3779B1
BVT3_KADD = 0x85EBCA6B
BVT3_SIGN_SCATTER = 0x04081020
BVT3_SIGN_SCATTER_N0 = 0x01020408
BVT3_SIGN_SCATTER_N4 = 0x10204080

# Pre-shifted QMMA byte codes: (e2m1_nib << 2)
# Palette: [0, 0.5, 0.5, 1, 1, 1, 1.5, 1.5 | 2, 2, 2, 3, 3, 4, 4, 6]
BVT3_PAL0_LO = 0x08040400
BVT3_PAL0_HI = 0x0C0C0808
BVT3_PAL1_LO = 0x14101010
BVT3_PAL1_HI = 0x1C181814

# Unshifted low-nibble palette (bits [3:0], MSB bit 7 == 0)
BVT3_PAL0_LO_N0 = 0x02010100
BVT3_PAL0_HI_N0 = 0x03030202
BVT3_PAL1_LO_N0 = 0x05040404
BVT3_PAL1_HI_N0 = 0x07060605

# High-nibble palette (bits [7:4], MSB bit 7 == 0)
BVT3_PAL0_LO_N4 = 0x20101000
BVT3_PAL0_HI_N4 = 0x30302020
BVT3_PAL1_LO_N4 = 0x50404040
BVT3_PAL1_HI_N4 = 0x70606050

# Rate metadata: B bits per 8w, sb_bytes = 32 * B per (N=16, K=128)
BVT3_RATE_B = (14, 16, 18, 20, 22, 24, 28, 32, 32)
BVT3_RATE_KSTEP = (7, 8, 9, 10, 11, 12, 14, 0, 8)
BVT3_RATE_L = (12, 13, 13, 14, 15, 16, 16, 0, 13)
BVT3_RATE_SB_BYTES = tuple(b * 32 for b in BVT3_RATE_B)

RATE_175 = 0
RATE_200 = 1
RATE_225 = 2
RATE_250 = 3
RATE_275 = 4
RATE_300 = 5
RATE_350 = 6
RATE_400_RAW = 7
RATE_400_DUAL2 = 8


# =============================================================================
# 2. Low-Level SM120 PTX Primitives (Pure @dsl_user_op)
# =============================================================================


@dsl_user_op
def b3_prmt(lo: Uint32, hi: Uint32, sel: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(lo).ir_value(loc=loc, ip=ip),
                Uint32(hi).ir_value(loc=loc, ip=ip),
                Uint32(sel).ir_value(loc=loc, ip=ip),
            ],
            "prmt.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_pin_r(v: Uint32, lane: Int32, *, loc=None, ip=None) -> Uint32:
    """Pin compile-time constant into R reg (prevents ptxas UDP hoisting MOV R,UR)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(v).ir_value(loc=loc, ip=ip), Int32(lane).ir_value(loc=loc, ip=ip)],
            "lop3.b32 $0, $1, $2, 0, 0xf0;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_shf_r(lo: Uint32, hi: Uint32, sh: int, *, loc=None, ip=None) -> Uint32:
    s = int(sh) & 31
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(lo).ir_value(loc=loc, ip=ip), Uint32(hi).ir_value(loc=loc, ip=ip)],
            f"shf.r.wrap.b32 $0, $1, $2, {s};",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_cs_v4_u32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];",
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
def b3_ld_cs_v2_u32(addr: Int64, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v2.b32 {$0, $1}, [$2];",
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
def b3_ld_cs_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_cs_u16(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 t; ld.global.cs.u16 t, [$1]; cvt.u32.u16 $0, t; }",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_nc_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_nc_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_nc_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_nc_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u8 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_nc_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_nc_f16_as_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; ld.global.nc.b16 h, [$1]; cvt.f32.f16 $0, h; }",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_nc_v2_u32(addr: Int64, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.b32 {$0, $1}, [$2];",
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
def b3_ld_cs_v4_f32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def b3_st_global_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_global_u8(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_global_f16_from_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.rn.f16.f32 h, $1; st.global.b16 [$0], h; }",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_global_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_global_v2_u32(
    addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_global_v4_u32(
    addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_global_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_global_v2_f32(
    addr: Int64, v0: Float32, v1: Float32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_ld_shared_u32(addr: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_shared_i32(addr: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.s32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_shared_i64(addr: Uint32, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Uint32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.s64 $0, [$1];",
            "=l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_shared_f32(addr: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_shared_u8(addr: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u8 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_ld_shared_v2_u32(addr: Uint32, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.b32 {$0, $1}, [$2];",
        "=r,=r,r",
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
def b3_ld_shared_v4_f32(
    addr: Uint32, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def b3_st_shared_u32(addr: Uint32, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_shared_i32(addr: Uint32, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.s32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_shared_i64(addr: Uint32, val: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(addr).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
        "st.shared.s64 [$0], $1;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_shared_f32(addr: Uint32, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_shared_u8(addr: Uint32, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.u8 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_st_shared_v2_f32(
    addr: Uint32, v0: Float32, v1: Float32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Uint32(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.f32 [$0], {$1, $2};",
        "r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_atomic_add_shared_u32(addr: Uint32, val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared.add.u32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_atomic_add_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.global.gpu.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_cp_async_16b_cg(dst: Uint32, src: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_cp_async_16b_cg_zfill0(dst: Uint32, src: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16, 0;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_cp_async_commit(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_cp_async_wait(n_wait: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        f"cp.async.wait_group {int(n_wait)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_bar_sync(bar_id: int, count: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        f"bar.sync {int(bar_id)}, {int(count)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_bar_arrive(bar_id: int, count: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        f"bar.arrive {int(bar_id)}, {int(count)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_warp_sched_fence(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def b3_ldmatrix_x4(
    smem_addr: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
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
def b3_presplit_to_qmma(packed: Uint32, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "shl.b32 $0, $2, 2;\nshr.u32 $1, $2, 2;\nand.b32 $0, $0, 0x3C3C3C3C;\nand.b32 $1, $1, 0x3C3C3C3C;",
        "=&r,=r,r",
        has_side_effects=False,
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
def b3_e2m1x8_dot_h2x4_f32(
    nib8: Uint32,
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """Blackwell native cvt.rn.f16x2.e2m1x2 x 4 + half2 FMA dot product -> FP32 scalar."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(nib8).ir_value(loc=loc, ip=ip),
                Uint32(x0).ir_value(loc=loc, ip=ip),
                Uint32(x1).ir_value(loc=loc, ip=ip),
                Uint32(x2).ir_value(loc=loc, ip=ip),
                Uint32(x3).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b8 q0, q1, q2, q3;
                .reg .b32 w0, w1, w2, w3, acc;
                .reg .b16 h0, h1;
                .reg .f32 f0, f1;
                mov.b32 {q0, q1, q2, q3}, $1;
                cvt.rn.f16x2.e2m1x2 w0, q0;
                cvt.rn.f16x2.e2m1x2 w1, q1;
                cvt.rn.f16x2.e2m1x2 w2, q2;
                cvt.rn.f16x2.e2m1x2 w3, q3;
                mul.rn.f16x2 acc, w0, $2;
                fma.rn.f16x2 acc, w1, $3, acc;
                fma.rn.f16x2 acc, w2, $4, acc;
                fma.rn.f16x2 acc, w3, $5, acc;
                mov.b32 {h0, h1}, acc;
                cvt.f32.f16 f0, h0;
                cvt.f32.f16 f1, h1;
                add.f32 $0, f0, f1;
            }
            """,
            "=f,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_e4m3x4_scale_to_h2x2(
    u4: Uint32, ue8m0: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """Unpack 4x E4M3 + UE8M0 scale byte -> 2x packed half2 (Uint32)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(u4).ir_value(loc=loc, ip=ip), Uint32(ue8m0).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 lo, hi, hs16;
            .reg .b32 h0, h1, sh, sc_bits, hs;
            .reg .f32 sc;
            .reg .pred pz;
            mov.b32 {lo, hi}, $2;
            cvt.rn.f16x2.e4m3x2 h0, lo;
            cvt.rn.f16x2.e4m3x2 h1, hi;
            and.b32 sh, $3, 0xFF;
            setp.eq.u32 pz, sh, 0;
            shl.b32 sc_bits, sh, 23;
            selp.b32 sc_bits, 0, sc_bits, pz;
            mov.b32 sc, sc_bits;
            cvt.rn.f16.f32 hs16, sc;
            mov.b32 hs, {hs16, hs16};
            mul.rn.f16x2 $0, h0, hs;
            mul.rn.f16x2 $1, h1, hs;
        }
        """,
        "=r,=r,r,r",
        has_side_effects=False,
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
def b3_unpack_bf16x2_to_f32x2(
    u: Uint32, *, loc=None, ip=None
) -> Tuple[Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(u).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 lo, hi;
            shl.b32 lo, $2, 16;
            and.b32 hi, $2, 0xFFFF0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def b3_unpack_h2_to_f32x2(u: Uint32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(u).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 h0, h1;
            mov.b32 {h0, h1}, $2;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def b3_pack_f32x2_to_h2(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_pack_f32x2_to_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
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
def b3_f32x4_to_e4m3x4(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    inv_s: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(a0).ir_value(loc=loc, ip=ip),
                Float32(a1).ir_value(loc=loc, ip=ip),
                Float32(a2).ir_value(loc=loc, ip=ip),
                Float32(a3).ir_value(loc=loc, ip=ip),
                Float32(inv_s).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .f32 s0, s1, s2, s3;
                .reg .b16 lo, hi;
                mul.f32 s0, $1, $5;
                mul.f32 s1, $2, $5;
                mul.f32 s2, $3, $5;
                mul.f32 s3, $4, $5;
                cvt.rn.satfinite.e4m3x2.f32 lo, s1, s0;
                cvt.rn.satfinite.e4m3x2.f32 hi, s3, s2;
                mov.b32 $0, {lo, hi};
            }
            """,
            "=r,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_pow2_ceil_ue8m0(
    max_abs: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(max_abs).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .f32 sc, inv_nz;
            .reg .u32 bits, e, inv_bits;
            .reg .pred p0;
            mul.f32 sc, $2, 0f3B124925;
            setp.le.f32 p0, sc, 0f00000000;
            mov.b32 bits, sc;
            add.u32 bits, bits, 0x007FFFFF;
            shr.u32 e, bits, 23;
            max.u32 e, e, 1;
            min.u32 e, e, 254;
            sub.u32 inv_bits, 254, e;
            shl.b32 inv_bits, inv_bits, 23;
            mov.b32 inv_nz, inv_bits;
            selp.u32 $0, 127, e, p0;
            selp.f32 $1, 0f3F800000, inv_nz, p0;
        }
        """,
        "=r,=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def b3_swiglu_cap10(g: Float32, u: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(g).ir_value(loc=loc, ip=ip), Float32(u).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .f32 gc, uc, neg_g, ex, den, sig;
                min.f32 gc, $1, 0f41200000;
                min.f32 uc, $2, 0f41200000;
                max.f32 uc, uc, 0fC1200000;
                mul.f32 neg_g, gc, 0fBFB8AA3B;
                ex2.approx.ftz.f32 ex, neg_g;
                add.f32 den, ex, 0f3F800000;
                rcp.approx.ftz.f32 sig, den;
                mul.f32 sig, gc, sig;
                mul.f32 $0, sig, uc;
            }
            """,
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_silu_cap10(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(g).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .f32 gc, neg_g, ex, den, sig;
                min.f32 gc, $1, 0f41200000;
                mul.f32 neg_g, gc, 0fBFB8AA3B;
                ex2.approx.ftz.f32 ex, neg_g;
                add.f32 den, ex, 0f3F800000;
                rcp.approx.ftz.f32 sig, den;
                mul.f32 $0, gc, sig;
            }
            """,
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_clamp10(u: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(u).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 t; min.f32 t, $1, 0f41200000; max.f32 $0, t, 0fC1200000; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_fabs_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_fmax_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_shfl_xor_f32(v: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(v).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, 0xffffffff;",
            "=f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_shfl_idx_f32(v: Float32, src_lane: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(v).ir_value(loc=loc, ip=ip),
                Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_shfl_up_i32(
    v: Int32, delta: int, membermask: int = 0xFFFFFFFF, *, loc=None, ip=None
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(v).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.up.b32 $0, $1, {int(delta)}, 0, {int(membermask)};",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def b3_mma_4x_sfb_const(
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
    sfb_const: int = 127,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, ...]:
    """Fused 4x SM120 block-scaled QMMA (e4m3 x e2m1) with constant UE8M0 sfb (127 or 125 for R400_DUAL2)."""
    sfb_imm = int(sfb_const)
    asm = f"""
        {{
            .reg .u32 sfb_c;
            mov.u32 sfb_c, {sfb_imm};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
            {{$0, $1, $2, $3}}, {{$16, $17, $18, $19}}, {{$20, $21}}, {{$0, $1, $2, $3}}, {{$28}}, {{0, 0}}, {{sfb_c}}, {{0, 0}};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
            {{$4, $5, $6, $7}}, {{$16, $17, $18, $19}}, {{$22, $23}}, {{$4, $5, $6, $7}}, {{$28}}, {{0, 0}}, {{sfb_c}}, {{0, 0}};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
            {{$8, $9, $10, $11}}, {{$16, $17, $18, $19}}, {{$24, $25}}, {{$8, $9, $10, $11}}, {{$28}}, {{0, 0}}, {{sfb_c}}, {{0, 0}};
            mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
            {{$12, $13, $14, $15}}, {{$16, $17, $18, $19}}, {{$26, $27}}, {{$12, $13, $14, $15}}, {{$28}}, {{0, 0}}, {{sfb_c}}, {{0, 0}};
        }}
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
# 3. Warp Transforms (H128 + K32_PERM)
# =============================================================================


@cute.jit
def b3_had128_warp4(v0: Float32, v1: Float32, v2: Float32, v3: Float32, lane: Int32):
    a0 = v0 + v1
    a1 = v0 - v1
    a2 = v2 + v3
    a3 = v2 - v3
    v0 = a0 + a2
    v1 = a1 + a3
    v2 = a0 - a2
    v3 = a1 - a3
    for mask in cutlass.range_constexpr(5):
        m = 1 << mask
        o0 = b3_shfl_xor_f32(v0, m)
        o1 = b3_shfl_xor_f32(v1, m)
        o2 = b3_shfl_xor_f32(v2, m)
        o3 = b3_shfl_xor_f32(v3, m)
        if (lane & Int32(m)) != Int32(0):
            v0 = o0 - v0
            v1 = o1 - v1
            v2 = o2 - v2
            v3 = o3 - v3
        else:
            v0 = v0 + o0
            v1 = v1 + o1
            v2 = v2 + o2
            v3 = v3 + o3
    inv = Float32(0.08838834764831844)
    return v0 * inv, v1 * inv, v2 * inv, v3 * inv


@cute.jit
def b3_k32_perm_warp4(p0: Float32, p1: Float32, p2: Float32, p3: Float32, lane: Int32):
    block = lane >> Int32(3)
    word = lane & Int32(7)
    src_lo = (
        (block << Int32(3))
        | (word & Int32(4))
        | ((word & Int32(1)) ^ ((word >> Int32(2)) & Int32(1)))
    )
    src_hi = src_lo | Int32(2)
    u0 = b3_shfl_idx_f32(p0, src_lo)
    u1 = b3_shfl_idx_f32(p1, src_lo)
    u2 = b3_shfl_idx_f32(p2, src_lo)
    u3 = b3_shfl_idx_f32(p3, src_lo)
    v0 = b3_shfl_idx_f32(p0, src_hi)
    v1 = b3_shfl_idx_f32(p1, src_hi)
    v2 = b3_shfl_idx_f32(p2, src_hi)
    v3 = b3_shfl_idx_f32(p3, src_hi)
    p0 = u0
    p1 = u1
    p2 = v0
    p3 = v1
    if (word & Int32(2)) != Int32(0):
        p0 = u2
        p1 = u3
        p2 = v2
        p3 = v3
    return p0, p1, p2, p3


# =============================================================================
# 4. Zero-SMEM Korobov-Weyl 1-IMAD + 2-PRMT Unpackers & Super-Block Loader
# =============================================================================


@cute.jit
def bvt3_unpack4_p16_pinned(s_win: Uint32, pal0_lo: Uint32, pal1_lo: Uint32) -> Uint32:
    h = s_win * Uint32(BVT3_KMIX) + Uint32(BVT3_KADD)
    sel = h >> Uint32(16)
    p0 = b3_prmt(pal0_lo, Uint32(BVT3_PAL0_HI), sel)
    p1 = b3_prmt(pal1_lo, Uint32(BVT3_PAL1_HI), sel ^ Uint32(0x8888))
    sgn = ((h >> Uint32(12)) & Uint32(0xF)) * Uint32(BVT3_SIGN_SCATTER)
    return (p0 | p1) | (sgn & Uint32(0x20202020))


@cute.jit
def bvt3_unpack_qmma_const(
    word: Uint32, pal0_lo: Uint32, pal1_lo: Uint32, rate: cutlass.Constexpr[int]
):
    if cutlass.const_expr(int(rate) == RATE_400_RAW):
        lo16 = word & Uint32(0xFFFF)
        hi16 = word >> Uint32(16)
        t0 = b3_prmt(lo16, Uint32(0), Uint32(0x4140))
        t1 = b3_prmt(hi16, Uint32(0), Uint32(0x4140))
        b0 = ((t0 << Uint32(2)) & Uint32(0x003C003C)) | (
            (t0 << Uint32(6)) & Uint32(0x3C003C00)
        )
        b1 = ((t1 << Uint32(2)) & Uint32(0x003C003C)) | (
            (t1 << Uint32(6)) & Uint32(0x3C003C00)
        )
        return b0, b1
    else:
        k_step = BVT3_RATE_KSTEP[int(rate)]
        k_mask = (1 << BVT3_RATE_L[int(rate)]) - 1
        b0 = bvt3_unpack4_p16_pinned(word & Uint32(k_mask), pal0_lo, pal1_lo)
        b1 = bvt3_unpack4_p16_pinned(
            (word >> Uint32(k_step)) & Uint32(k_mask), pal0_lo, pal1_lo
        )
        return b0, b1


@cute.jit
def bvt3_unpack_presplit_const(
    word: Uint32,
    p0_n0: Uint32,
    p1_n0: Uint32,
    p0_n4: Uint32,
    p1_n4: Uint32,
    rate: cutlass.Constexpr[int],
) -> Uint32:
    if cutlass.const_expr(int(rate) == RATE_400_RAW):
        b0, b1 = bvt3_unpack_qmma_const(
            word, Uint32(BVT3_PAL0_LO), Uint32(BVT3_PAL1_LO), RATE_400_RAW
        )
        return ((b0 >> Uint32(2)) & Uint32(0x0F0F0F0F)) | (
            (b1 << Uint32(2)) & Uint32(0xF0F0F0F0)
        )
    else:
        k_step = BVT3_RATE_KSTEP[int(rate)]
        k_mask = (1 << BVT3_RATE_L[int(rate)]) - 1
        h0 = (word & Uint32(k_mask)) * Uint32(BVT3_KMIX) + Uint32(BVT3_KADD)
        h1 = ((word >> Uint32(k_step)) & Uint32(k_mask)) * Uint32(BVT3_KMIX) + Uint32(
            BVT3_KADD
        )
        sel0 = h0 >> Uint32(16)
        sel1 = h1 >> Uint32(16)
        a0 = b3_prmt(p0_n0, Uint32(BVT3_PAL0_HI_N0), sel0)
        a1 = b3_prmt(p1_n0, Uint32(BVT3_PAL1_HI_N0), sel0 ^ Uint32(0x8888))
        b0 = b3_prmt(p0_n4, Uint32(BVT3_PAL0_HI_N4), sel1)
        b1 = b3_prmt(p1_n4, Uint32(BVT3_PAL1_HI_N4), sel1 ^ Uint32(0x8888))
        sgn0 = ((h0 >> Uint32(12)) & Uint32(0xF)) * Uint32(BVT3_SIGN_SCATTER_N0)
        sgn1 = ((h1 >> Uint32(12)) & Uint32(0xF)) * Uint32(BVT3_SIGN_SCATTER_N4)
        mag = (a0 | a1 | b0) | b1
        return (mag | (sgn0 & Uint32(0x08080808))) | (sgn1 & Uint32(0x80808080))


@cute.jit
def bvt3_unpack_seq_nib8_const(
    word: Uint32, p0_n0: Uint32, p1_n0: Uint32, rate: cutlass.Constexpr[int]
) -> Uint32:
    if cutlass.const_expr(int(rate) == RATE_400_RAW):
        return word
    else:
        k_step = BVT3_RATE_KSTEP[int(rate)]
        k_mask = (1 << BVT3_RATE_L[int(rate)]) - 1
        h0 = (word & Uint32(k_mask)) * Uint32(BVT3_KMIX) + Uint32(BVT3_KADD)
        h1 = ((word >> Uint32(k_step)) & Uint32(k_mask)) * Uint32(BVT3_KMIX) + Uint32(
            BVT3_KADD
        )
        sel0 = h0 >> Uint32(16)
        sel1 = h1 >> Uint32(16)
        b0 = (
            b3_prmt(p0_n0, Uint32(BVT3_PAL0_HI_N0), sel0)
            | b3_prmt(p1_n0, Uint32(BVT3_PAL1_HI_N0), sel0 ^ Uint32(0x8888))
            | (
                (((h0 >> Uint32(12)) & Uint32(0xF)) * Uint32(BVT3_SIGN_SCATTER_N0))
                & Uint32(0x08080808)
            )
        )
        b1 = (
            b3_prmt(p0_n0, Uint32(BVT3_PAL0_HI_N0), sel1)
            | b3_prmt(p1_n0, Uint32(BVT3_PAL1_HI_N0), sel1 ^ Uint32(0x8888))
            | (
                (((h1 >> Uint32(12)) & Uint32(0xF)) * Uint32(BVT3_SIGN_SCATTER_N0))
                & Uint32(0x08080808)
            )
        )
        return b3_prmt(b0 | (b0 >> Uint32(4)), b1 | (b1 >> Uint32(4)), Uint32(0x6420))


@cute.jit
def bvt3_load_raw_const(sbp: Int64, lane: Int32, rate: cutlass.Constexpr[int]):
    """Issue ONLY raw ld.global.cs weight loads (ZERO dependent ALU) for max GDDR7 MLP & min regs."""
    r = int(rate)
    l64 = Int64(lane)
    if cutlass.const_expr(r == 0):
        px, py = b3_ld_cs_v2_u32(sbp + (l64 << Int64(3)))
        m = b3_ld_cs_u32(sbp + Int64(256) + (l64 << Int64(2)))
        h = b3_ld_cs_u16(sbp + Int64(384) + (l64 << Int64(1)))
        return px, py, m, h
    elif cutlass.const_expr(r == 1):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        return px, py, pz, pw
    elif cutlass.const_expr(r == 2):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        e = b3_ld_cs_u16(sbp + Int64(512) + (l64 << Int64(1)))
        return px, py, pz, pw, e
    elif cutlass.const_expr(r == 3):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        e = b3_ld_cs_u32(sbp + Int64(512) + (l64 << Int64(2)))
        return px, py, pz, pw, e
    elif cutlass.const_expr(r == 4):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        e16 = b3_ld_cs_u32(sbp + Int64(512) + (l64 << Int64(2)))
        e8 = b3_ld_cs_u16(sbp + Int64(640) + (l64 << Int64(1)))
        return px, py, pz, pw, e16, e8
    elif cutlass.const_expr(r == 5):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        ex, ey = b3_ld_cs_v2_u32(sbp + Int64(512) + (l64 << Int64(3)))
        return px, py, pz, pw, ex, ey
    elif cutlass.const_expr(r == 6):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        ex, ey = b3_ld_cs_v2_u32(sbp + Int64(512) + (l64 << Int64(3)))
        h = b3_ld_cs_u32(sbp + Int64(768) + (l64 << Int64(2)))
        return px, py, pz, pw, ex, ey, h
    else:
        # RATE_400_RAW (7): 1024B raw 4b e2m1
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        qx, qy, qz, qw = b3_ld_cs_v4_u32(sbp + Int64(512) + (l64 << Int64(4)))
        return px, py, pz, pw, qx, qy, qz, qw


@cute.jit
def bvt3_extract_ks_const(
    raw, ks: cutlass.Constexpr[int], rate: cutlass.Constexpr[int]
):
    """Extract (c0_ks, c1_ks) circular bitstream windows on demand for sub-tile ks in 0..3."""
    r = int(rate)
    k = int(ks)
    if cutlass.const_expr(r == 0):
        px, py, m, h = raw
        if cutlass.const_expr(k == 0):
            return px, py
        a1 = (
            (m & Uint32(0xFFFF))
            | ((h & Uint32(0xFF)) << Uint32(16))
            | (px << Uint32(24))
        )
        b1 = (m >> Uint32(16)) | ((h >> Uint32(8)) << Uint32(16)) | (py << Uint32(24))
        if cutlass.const_expr(k == 1):
            return b3_shf_r(px, a1, 14), b3_shf_r(py, b1, 14)
        elif cutlass.const_expr(k == 2):
            return b3_shf_r(px, a1, 28), b3_shf_r(py, b1, 28)
        else:
            return b3_shf_r(a1, px >> Uint32(8), 10), b3_shf_r(b1, py >> Uint32(8), 10)
    elif cutlass.const_expr(r == 1):
        px, py, pz, pw = raw
        if cutlass.const_expr(k == 0):
            return px, pz
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(px, py, 16), b3_shf_r(pz, pw, 16)
        elif cutlass.const_expr(k == 2):
            return py, pw
        else:
            return b3_shf_r(py, px, 16), b3_shf_r(pw, pz, 16)
    elif cutlass.const_expr(r == 2):
        px, py, pz, pw, e = raw
        if cutlass.const_expr(k == 0):
            return px, pz
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(px, py, 18), b3_shf_r(pz, pw, 18)
        a2 = (e & Uint32(0xFF)) | (px << Uint32(8))
        b2 = (e >> Uint32(8)) | (pz << Uint32(8))
        if cutlass.const_expr(k == 2):
            return b3_shf_r(py, a2, 4), b3_shf_r(pw, b2, 4)
        else:
            return b3_shf_r(py, a2, 22), b3_shf_r(pw, b2, 22)
    elif cutlass.const_expr(r == 3):
        px, py, pz, pw, e = raw
        if cutlass.const_expr(k == 0):
            return px, pz
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(px, py, 20), b3_shf_r(pz, pw, 20)
        a2 = (e & Uint32(0xFFFF)) | (px << Uint32(16))
        b2 = (e >> Uint32(16)) | (pz << Uint32(16))
        if cutlass.const_expr(k == 2):
            return b3_shf_r(py, a2, 8), b3_shf_r(pw, b2, 8)
        else:
            return b3_shf_r(py, a2, 28), b3_shf_r(pw, b2, 28)
    elif cutlass.const_expr(r == 4):
        px, py, pz, pw, e16, e8 = raw
        if cutlass.const_expr(k == 0):
            return px, pz
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(px, py, 22), b3_shf_r(pz, pw, 22)
        a2 = (
            (e16 & Uint32(0xFFFF))
            | ((e8 & Uint32(0xFF)) << Uint32(16))
            | (px << Uint32(24))
        )
        b2 = (
            (e16 >> Uint32(16)) | ((e8 >> Uint32(8)) << Uint32(16)) | (pz << Uint32(24))
        )
        if cutlass.const_expr(k == 2):
            return b3_shf_r(py, a2, 12), b3_shf_r(pw, b2, 12)
        else:
            return b3_shf_r(a2, px >> Uint32(8), 2), b3_shf_r(b2, pz >> Uint32(8), 2)
    elif cutlass.const_expr(r == 5):
        px, py, pz, pw, ex, ey = raw
        if cutlass.const_expr(k == 0):
            return px, pz
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(px, py, 24), b3_shf_r(pz, pw, 24)
        elif cutlass.const_expr(k == 2):
            return b3_shf_r(py, ex, 16), b3_shf_r(pw, ey, 16)
        else:
            return b3_shf_r(ex, px, 8), b3_shf_r(ey, pz, 8)
    elif cutlass.const_expr(r == 6):
        px, py, pz, pw, ex, ey, h = raw
        if cutlass.const_expr(k == 0):
            return px, pz
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(px, py, 28), b3_shf_r(pz, pw, 28)
        elif cutlass.const_expr(k == 2):
            return b3_shf_r(py, ex, 24), b3_shf_r(pw, ey, 24)
        else:
            a3 = (h & Uint32(0xFFFF)) | (px << Uint32(16))
            b3 = (h >> Uint32(16)) | (pz << Uint32(16))
            return b3_shf_r(ex, a3, 20), b3_shf_r(ey, b3, 20)
    else:
        px, py, pz, pw, qx, qy, qz, qw = raw
        if cutlass.const_expr(k == 0):
            return px, pz
        elif cutlass.const_expr(k == 1):
            return py, pw
        elif cutlass.const_expr(k == 2):
            return qx, qz
        else:
            return qy, qw


@cute.jit
def bvt3_load_raw_half_const(
    sbp: Int64, lane: Int32, half: Int32, rate: cutlass.Constexpr[int]
):
    """Load ONLY half (8 rows: 0..7 if half==0 else 8..15) of an (N16, K128) superblock."""
    r = int(rate)
    l64 = Int64(lane)
    h64 = Int64(half)
    if cutlass.const_expr(r == 0):
        p = b3_ld_cs_u32(sbp + (l64 << Int64(3)) + (h64 << Int64(2)))
        m = b3_ld_cs_u16(sbp + Int64(256) + (l64 << Int64(2)) + (h64 << Int64(1)))
        h = b3_ld_nc_u8(sbp + Int64(384) + (l64 << Int64(1)) + h64)
        return p, m, h
    elif cutlass.const_expr(r == 1):
        p0, p1 = b3_ld_cs_v2_u32(sbp + (l64 << Int64(4)) + (h64 << Int64(3)))
        return p0, p1
    elif cutlass.const_expr(r == 2):
        p0, p1 = b3_ld_cs_v2_u32(sbp + (l64 << Int64(4)) + (h64 << Int64(3)))
        e = b3_ld_nc_u8(sbp + Int64(512) + (l64 << Int64(1)) + h64)
        return p0, p1, e
    elif cutlass.const_expr(r == 3):
        p0, p1 = b3_ld_cs_v2_u32(sbp + (l64 << Int64(4)) + (h64 << Int64(3)))
        e = b3_ld_cs_u16(sbp + Int64(512) + (l64 << Int64(2)) + (h64 << Int64(1)))
        return p0, p1, e
    elif cutlass.const_expr(r == 4):
        p0, p1 = b3_ld_cs_v2_u32(sbp + (l64 << Int64(4)) + (h64 << Int64(3)))
        e16 = b3_ld_cs_u16(sbp + Int64(512) + (l64 << Int64(2)) + (h64 << Int64(1)))
        e8 = b3_ld_nc_u8(sbp + Int64(640) + (l64 << Int64(1)) + h64)
        return p0, p1, e16, e8
    elif cutlass.const_expr(r == 5):
        p0, p1 = b3_ld_cs_v2_u32(sbp + (l64 << Int64(4)) + (h64 << Int64(3)))
        e = b3_ld_cs_u32(sbp + Int64(512) + (l64 << Int64(3)) + (h64 << Int64(2)))
        return p0, p1, e
    elif cutlass.const_expr(r == 6):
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


@cute.jit
def bvt3_extract_ks_half_const(
    raw, ks: cutlass.Constexpr[int], rate: cutlass.Constexpr[int]
) -> Uint32:
    """Extract single 8-row circular bitstream window for sub-tile ks in 0..3."""
    r = int(rate)
    k = int(ks)
    if cutlass.const_expr(r == 0):
        p, m, h = raw
        if cutlass.const_expr(k == 0):
            return p
        a1 = m | (h << Uint32(16)) | (p << Uint32(24))
        if cutlass.const_expr(k == 1):
            return b3_shf_r(p, a1, 14)
        elif cutlass.const_expr(k == 2):
            return b3_shf_r(p, a1, 28)
        else:
            return b3_shf_r(a1, p >> Uint32(8), 10)
    elif cutlass.const_expr(r == 1):
        p0, p1 = raw
        if cutlass.const_expr(k == 0):
            return p0
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(p0, p1, 16)
        elif cutlass.const_expr(k == 2):
            return p1
        else:
            return b3_shf_r(p1, p0, 16)
    elif cutlass.const_expr(r == 2):
        p0, p1, e = raw
        if cutlass.const_expr(k == 0):
            return p0
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(p0, p1, 18)
        a2 = e | (p0 << Uint32(8))
        if cutlass.const_expr(k == 2):
            return b3_shf_r(p1, a2, 4)
        else:
            return b3_shf_r(p1, a2, 22)
    elif cutlass.const_expr(r == 3):
        p0, p1, e = raw
        if cutlass.const_expr(k == 0):
            return p0
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(p0, p1, 20)
        a2 = e | (p0 << Uint32(16))
        if cutlass.const_expr(k == 2):
            return b3_shf_r(p1, a2, 8)
        else:
            return b3_shf_r(p1, a2, 28)
    elif cutlass.const_expr(r == 4):
        p0, p1, e16, e8 = raw
        if cutlass.const_expr(k == 0):
            return p0
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(p0, p1, 22)
        a2 = e16 | (e8 << Uint32(16)) | (p0 << Uint32(24))
        if cutlass.const_expr(k == 2):
            return b3_shf_r(p1, a2, 12)
        else:
            return b3_shf_r(a2, p0 >> Uint32(8), 2)
    elif cutlass.const_expr(r == 5):
        p0, p1, e = raw
        if cutlass.const_expr(k == 0):
            return p0
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(p0, p1, 24)
        elif cutlass.const_expr(k == 2):
            return b3_shf_r(p1, e, 16)
        else:
            return b3_shf_r(e, p0, 8)
    elif cutlass.const_expr(r == 6):
        p0, p1, e, h = raw
        if cutlass.const_expr(k == 0):
            return p0
        elif cutlass.const_expr(k == 1):
            return b3_shf_r(p0, p1, 28)
        elif cutlass.const_expr(k == 2):
            return b3_shf_r(p1, e, 24)
        else:
            a3 = h | (p0 << Uint32(16))
            return b3_shf_r(e, a3, 20)
    else:
        p0, p1, q0, q1 = raw
        if cutlass.const_expr(k == 0):
            return p0
        elif cutlass.const_expr(k == 1):
            return p1
        elif cutlass.const_expr(k == 2):
            return q0
        else:
            return q1


@cute.jit
def bvt3_load_lane_const(sbp: Int64, lane: Int32, rate: cutlass.Constexpr[int]):
    """Load lane circular bitstream windows (c0_0..3, c1_0..3) for one (N16, K128) superblock (rates 0..7)."""
    r = int(rate)
    l64 = Int64(lane)
    if cutlass.const_expr(r == 0):
        px, py = b3_ld_cs_v2_u32(sbp + (l64 << Int64(3)))
        m = b3_ld_cs_u32(sbp + Int64(256) + (l64 << Int64(2)))
        h = b3_ld_cs_u16(sbp + Int64(384) + (l64 << Int64(1)))
        a0 = px
        a1 = (
            (m & Uint32(0xFFFF))
            | ((h & Uint32(0xFF)) << Uint32(16))
            | (a0 << Uint32(24))
        )
        c00 = a0
        c01 = b3_shf_r(a0, a1, 14)
        c02 = b3_shf_r(a0, a1, 28)
        c03 = b3_shf_r(a1, a0 >> Uint32(8), 10)
        b0 = py
        b1 = (m >> Uint32(16)) | ((h >> Uint32(8)) << Uint32(16)) | (b0 << Uint32(24))
        c10 = b0
        c11 = b3_shf_r(b0, b1, 14)
        c12 = b3_shf_r(b0, b1, 28)
        c13 = b3_shf_r(b1, b0 >> Uint32(8), 10)
        return c00, c01, c02, c03, c10, c11, c12, c13
    elif cutlass.const_expr(r == 1):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        return (
            px,
            b3_shf_r(px, py, 16),
            py,
            b3_shf_r(py, px, 16),
            pz,
            b3_shf_r(pz, pw, 16),
            pw,
            b3_shf_r(pw, pz, 16),
        )
    elif cutlass.const_expr(r == 2):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        e = b3_ld_cs_u16(sbp + Int64(512) + (l64 << Int64(1)))
        a2 = (e & Uint32(0xFF)) | (px << Uint32(8))
        b2 = (e >> Uint32(8)) | (pz << Uint32(8))
        return (
            px,
            b3_shf_r(px, py, 18),
            b3_shf_r(py, a2, 4),
            b3_shf_r(py, a2, 22),
            pz,
            b3_shf_r(pz, pw, 18),
            b3_shf_r(pw, b2, 4),
            b3_shf_r(pw, b2, 22),
        )
    elif cutlass.const_expr(r == 3):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        e = b3_ld_cs_u32(sbp + Int64(512) + (l64 << Int64(2)))
        a2 = (e & Uint32(0xFFFF)) | (px << Uint32(16))
        b2 = (e >> Uint32(16)) | (pz << Uint32(16))
        return (
            px,
            b3_shf_r(px, py, 20),
            b3_shf_r(py, a2, 8),
            b3_shf_r(py, a2, 28),
            pz,
            b3_shf_r(pz, pw, 20),
            b3_shf_r(pw, b2, 8),
            b3_shf_r(pw, b2, 28),
        )
    elif cutlass.const_expr(r == 4):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        e16 = b3_ld_cs_u32(sbp + Int64(512) + (l64 << Int64(2)))
        e8 = b3_ld_cs_u16(sbp + Int64(640) + (l64 << Int64(1)))
        a2 = (
            (e16 & Uint32(0xFFFF))
            | ((e8 & Uint32(0xFF)) << Uint32(16))
            | (px << Uint32(24))
        )
        b2 = (
            (e16 >> Uint32(16)) | ((e8 >> Uint32(8)) << Uint32(16)) | (pz << Uint32(24))
        )
        return (
            px,
            b3_shf_r(px, py, 22),
            b3_shf_r(py, a2, 12),
            b3_shf_r(a2, px >> Uint32(8), 2),
            pz,
            b3_shf_r(pz, pw, 22),
            b3_shf_r(pw, b2, 12),
            b3_shf_r(b2, pz >> Uint32(8), 2),
        )
    elif cutlass.const_expr(r == 5):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        ex, ey = b3_ld_cs_v2_u32(sbp + Int64(512) + (l64 << Int64(3)))
        return (
            px,
            b3_shf_r(px, py, 24),
            b3_shf_r(py, ex, 16),
            b3_shf_r(ex, px, 8),
            pz,
            b3_shf_r(pz, pw, 24),
            b3_shf_r(pw, ey, 16),
            b3_shf_r(ey, pz, 8),
        )
    elif cutlass.const_expr(r == 6):
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        ex, ey = b3_ld_cs_v2_u32(sbp + Int64(512) + (l64 << Int64(3)))
        h = b3_ld_cs_u32(sbp + Int64(768) + (l64 << Int64(2)))
        a3 = (h & Uint32(0xFFFF)) | (px << Uint32(16))
        b3 = (h >> Uint32(16)) | (pz << Uint32(16))
        return (
            px,
            b3_shf_r(px, py, 28),
            b3_shf_r(py, ex, 24),
            b3_shf_r(ex, a3, 20),
            pz,
            b3_shf_r(pz, pw, 28),
            b3_shf_r(pw, ey, 24),
            b3_shf_r(ey, b3, 20),
        )
    else:
        # RATE_400_RAW (7): 1024B raw 4b e2m1
        px, py, pz, pw = b3_ld_cs_v4_u32(sbp + (l64 << Int64(4)))
        qx, qy, qz, qw = b3_ld_cs_v4_u32(sbp + Int64(512) + (l64 << Int64(4)))
        return px, py, qx, qy, pz, pw, qz, qw
