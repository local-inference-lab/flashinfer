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
P8K_RATE_SB_BYTES = {0: 384, 1: 512, 3: 640, 5: 768, 6: 896, 7: 1024}
P8K_RATE_KSTEP = {0: 3, 1: 4, 3: 5, 5: 6, 6: 7, 7: 8}
P8K_RATE_LBITS = {0: 11, 1: 12, 3: 13, 5: 14, 6: 14, 7: 14}


@cute.jit
def _p8k_sb_bytes_dyn(rate: Int32) -> Int64:
    """Return exact superblock stride (32 * B bytes) for PAIR8K single-plane rate_id."""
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
    return res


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
    """Convert 8 unscaled E4M3 activations (2x u32) -> 4x half2 (4 native F2FP ops, 0 hmul2!)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u4_lo).ir_value(loc=loc, ip=ip),
            Uint32(u4_hi).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 a0, a1, a2, a3;
            mov.b32 {a0, a1}, $4;
            mov.b32 {a2, a3}, $5;
            cvt.rn.f16x2.e4m3x2 $0, a0;
            cvt.rn.f16x2.e4m3x2 $1, a1;
            cvt.rn.f16x2.e4m3x2 $2, a2;
            cvt.rn.f16x2.e4m3x2 $3, a3;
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
    """Blackwell native cvt.rn.f16x2.e4m3x2 x 4 directly from 4x u16 pairs + half2 FMA dot -> FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(v).ir_value(loc=loc, ip=ip)
                for v in (p0, p1, p2, p3, x0, x1, x2, x3)
            ],
            """
            {
                .reg .b16 q0, q1, q2, q3;
                .reg .b32 w0, w1, w2, w3, acc;
                .reg .b16 h0, h1;
                .reg .f32 f0, f1;
                cvt.u16.u32 q0, $1;
                cvt.u16.u32 q1, $2;
                cvt.u16.u32 q2, $3;
                cvt.u16.u32 q3, $4;
                cvt.rn.f16x2.e4m3x2 w0, q0;
                cvt.rn.f16x2.e4m3x2 w1, q1;
                cvt.rn.f16x2.e4m3x2 w2, q2;
                cvt.rn.f16x2.e4m3x2 w3, q3;
                mul.rn.f16x2 acc, w0, $5;
                fma.rn.f16x2 acc, w1, $6, acc;
                fma.rn.f16x2 acc, w2, $7, acc;
                fma.rn.f16x2 acc, w3, $8, acc;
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


@cute.jit
def bvt33_load_raw_const(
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
def bvt33_load_raw_half_const(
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
):
    """Return (w_lo, w_step3) for one row's 4 steps in chunk ks (bit-exact circular across all 6 rates)."""
    r_i = int(rate)
    k_i = int(ks)
    if cutlass.const_expr(r_i == RATE_150):
        if cutlass.const_expr(k_i == 0):
            w_lo = a0
        elif cutlass.const_expr(k_i == 1):
            w_lo = b3_shf_r(a0, a1, 12)
        elif cutlass.const_expr(k_i == 2):
            w_lo = b3_shf_r(a0, a1, 24)
        else:
            w_lo = ((a1 >> Uint32(4)) & Uint32(0xFFF)) | (a0 << Uint32(12))
        return w_lo, w_lo >> Uint32(9)
    elif cutlass.const_expr(r_i == RATE_200):
        if cutlass.const_expr(k_i == 0):
            w_lo = a0
        elif cutlass.const_expr(k_i == 1):
            w_lo = b3_shf_r(a0, a1, 16)
        elif cutlass.const_expr(k_i == 2):
            w_lo = a1
        else:
            w_lo = b3_shf_r(a1, a0, 16)
        return w_lo, w_lo >> Uint32(12)
    elif cutlass.const_expr(r_i == RATE_250):
        if cutlass.const_expr(k_i == 0):
            w_lo = a0
        elif cutlass.const_expr(k_i == 1):
            w_lo = b3_shf_r(a0, a1, 20)
        elif cutlass.const_expr(k_i == 2):
            w_lo = b3_shf_r(a1, a2, 8)
        else:
            w_lo = (a1 >> Uint32(28)) | (a2 << Uint32(4)) | (a0 << Uint32(20))
        return w_lo, w_lo >> Uint32(15)
    elif cutlass.const_expr(r_i == RATE_300):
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
            return a3, b3_shf_r(a3, a0, 24)


@cute.jit
def bvt33_extract_ks_pair8k_const(
    raw, ks: cutlass.Constexpr[int], rate: cutlass.Constexpr[int]
):
    """Extract ((w0_lo, w0_s3), (w1_lo, w1_s3)) for both n8 halves."""
    r_i = int(rate)
    if cutlass.const_expr(r_i == RATE_150):
        a0, b0, m16 = raw
        a1 = m16 & Uint32(0xFFFF)
        b1 = m16 >> Uint32(16)
        z = Uint32(0)
        return _p8k_extract_one_row(a0, a1, z, z, ks, rate), _p8k_extract_one_row(
            b0, b1, z, z, ks, rate
        )
    elif cutlass.const_expr(r_i == RATE_200):
        a0, a1, b0, b1 = raw
        z = Uint32(0)
        return _p8k_extract_one_row(a0, a1, z, z, ks, rate), _p8k_extract_one_row(
            b0, b1, z, z, ks, rate
        )
    elif cutlass.const_expr(r_i == RATE_250):
        a0, a1, b0, b1, e16 = raw
        a2 = e16 & Uint32(0xFFFF)
        b2 = e16 >> Uint32(16)
        z = Uint32(0)
        return _p8k_extract_one_row(a0, a1, a2, z, ks, rate), _p8k_extract_one_row(
            b0, b1, b2, z, ks, rate
        )
    elif cutlass.const_expr(r_i == RATE_300):
        a0, a1, b0, b1, a2, b2 = raw
        z = Uint32(0)
        return _p8k_extract_one_row(a0, a1, a2, z, ks, rate), _p8k_extract_one_row(
            b0, b1, b2, z, ks, rate
        )
    elif cutlass.const_expr(r_i == RATE_350):
        a0, a1, b0, b1, a2, b2, h16 = raw
        a3 = h16 & Uint32(0xFFFF)
        b3 = h16 >> Uint32(16)
        return _p8k_extract_one_row(a0, a1, a2, a3, ks, rate), _p8k_extract_one_row(
            b0, b1, b2, b3, ks, rate
        )
    else:
        a0, a1, b0, b1, a2, a3, b2, b3 = raw
        return _p8k_extract_one_row(a0, a1, a2, a3, ks, rate), _p8k_extract_one_row(
            b0, b1, b2, b3, ks, rate
        )


@cute.jit
def bvt33_extract_ks_half_pair8k_const(
    raw, ks: cutlass.Constexpr[int], rate: cutlass.Constexpr[int]
):
    """Extract (w_lo, w_s3) for a single n8 half."""
    r_i = int(rate)
    z = Uint32(0)
    if cutlass.const_expr(r_i == RATE_150):
        a0, a1 = raw
        return _p8k_extract_one_row(a0, a1, z, z, ks, rate)
    elif cutlass.const_expr(r_i == RATE_200):
        a0, a1 = raw
        return _p8k_extract_one_row(a0, a1, z, z, ks, rate)
    elif cutlass.const_expr(r_i == RATE_250):
        a0, a1, a2 = raw
        return _p8k_extract_one_row(a0, a1, a2, z, ks, rate)
    elif cutlass.const_expr(r_i == RATE_300):
        a0, a1, a2 = raw
        return _p8k_extract_one_row(a0, a1, a2, z, ks, rate)
    elif cutlass.const_expr(r_i == RATE_350):
        a0, a1, a2, a3 = raw
        return _p8k_extract_one_row(a0, a1, a2, a3, ks, rate)
    else:
        a0, a1, a2, a3 = raw
        return _p8k_extract_one_row(a0, a1, a2, a3, ks, rate)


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
        # 1-bit pair_msb sign flips BOTH elements in the E4M3x2 pair (0x8080), matching b33_xor_sign13.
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
    """Unpack 4 x e4m3x2 u16 pairs from (w_lo, w_s3) via variable SMEM LUT + optional LOP3 sign XOR.

    Indexes the low ``min(l_bits, log2(lut_entries))`` bits of each trellis state word into
    ``s_pair``; when ``sign_xor_mode == "pair_msb"`` and ``l_bits > log2(lut_entries)``,
    folds up to 2 sign bits immediately above ``log2(lut_entries)`` into E4M3x2 sign bits.
    """
    k_step = P8K_RATE_KSTEP[int(rate)]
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
def bvt33_unpack_qmma_pair8k(
    w_pair,
    s_pair: Uint32,
    rate: cutlass.Constexpr[int],
    lut_entries: cutlass.Constexpr[int] = 4096,
    sign_xor_mode: cutlass.Constexpr[str] = "pair_msb",
):
    """Unpack 8 e4m3 weights -> (b0, b1) u32 pair for mxfp8_mma_m16n8k32.e4m3.e4m3."""
    p0, p1, p2, p3 = _p8k_unpack_4pairs(
        w_pair[0], w_pair[1], s_pair, rate, lut_entries, sign_xor_mode
    )
    return b3_prmt(p0, p1, Uint32(0x5410)), b3_prmt(p2, p3, Uint32(0x5410))


@cute.jit
def bvt33_dot_h2x4_pair8k(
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
def bvt33_load_codebook_smem_v4_n(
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
    "b33_ld_nc_v4_u32",
    "b33_ld_shared_u16",
    "b33_mma_4x_e4m3_sfb127",
    "b33_red_add_f32",
    "b33_st_shared_v2_u32",
    "b33_st_shared_v4_u32",
    "b33_ue8m0_to_f32",
    "b33_xor_sign13",
    "b33_xor_sign14",
    "bvt33_dot_h2x4_pair8k",
    "bvt33_extract_ks_half_pair8k_const",
    "bvt33_extract_ks_pair8k_const",
    "bvt33_load_codebook_smem_v4_n",
    "bvt33_load_raw_const",
    "bvt33_load_raw_half_const",
    "bvt33_unpack_qmma_pair8k",
    "create_l2_evict_first_policy",
]
