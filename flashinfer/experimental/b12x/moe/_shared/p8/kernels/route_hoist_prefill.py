"""Exact full-coupled P8 12-warp warp-specialized adaptive M64/M128 FC1 (`<=47.5 KiB` SMEM).

Each CTA (`12` warps = `384` threads/CTA, `<=168` registers/thread, `min_blocks_per_mp=1`,
`46,592 B` SMEM at K2..K4 and `48,640 B` at K5 fitting inside the default `48 KiB`
per-block static SMEM limit without L1 carveout reconfiguration, zero register or
predicate spills) pairs consecutive M64 physical tiles of each expert into adaptive
M128xN128 super-tiles with dynamic `valid1 == 0` (`M64`) warp rebalancing:
  - For dual-sub-tile (`M128`, `valid1 > 0`) super-tiles, 4 Producer Warps (`warps 8..11`)
    decode `2.375-bpw` procedural NPK `gate` + `up` weights per `K=32` sub-slice while
    8 Consumer Warps (`warps 0..7`, `N16` each) execute `QMMA.SF.16832` on Tensor Cores
    and stage the predicate-free H128 / silu-cap10 / MXFP8 epilogue one `M64` sub-tile
    at a time inside the `45.5 KiB` SMEM footprint.
  - For single-sub-tile (`M64`, `valid1 == 0`) super-tiles, the CTA rebalances to
    8 Producer Warps (`warps 4..11`, doubling procedural NPK decode throughput) and
    4 Consumer Warps (`warps 0..3`, `N32` each), followed by the 8-warp H128 epilogue.
  - Wave-bounded grids with dynamic atomic work-stealing balance mixed `M64`/`M128`
    and `K2..K4` workloads across SMs while retiring CTAs cleanly so concurrent
    secondary CUDA streams (`ConcurrentSharedExpert` and `DmaAllReduce`) co-schedule
    onto SMs without persistent lockout.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op

from b12x._lib.intrinsics.atomics import (
    ld_shared_u32,
    st_shared_u32,
    st_shared_v4_f32,
)
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_zfill,
    cp_async_u32_shared_global_zfill,
    get_ptr_as_int64,
    ld_shared_v2_u32,
    shared_ptr_to_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import (
    e2m1x8_to_qmma_e2m1x8,
    mxfp8_mma_m16n8k32_f32_e2m1,
    mxfp8_mma_m16n8k32_f32_e4m3,
)
from b12x.moe._shared.kernels.trellis_ring import (
    TRELLIS_RATE_P25,
    TrellisRateDescriptor,
    trellis128_pair_lane_geom,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import (
    _w4a8_had128_quad,
    _w4a8_stage_trellis_b_tile_rate,
    _w4a8_trellis_lane_geom,
)
from b12x.moe._shared.p8.kernels.npk_decode import (
    w4a8_stage_trellis_b_tile_fixed_rate,
    w4a8_trellis_decode_prefetched_fixed_rate,
    w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed,
    w4a8_trellis_lane_geom_fast_fixed_rate,
    w4a8_trellis_pair_words_rate_dispatch,
    w4a8_trellis_prefetch_pair_u32,
)
from b12x.moe._shared.p8.kernels.row_alias376_fc1 import (
    P8H128FC1Kernel,
    _p8_pack_f32x2_to_half2,
)


@dsl_user_op
def _p8_bar_sync(bar_id: int, count: int, *, loc=None, ip=None):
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
def _p8_bar_arrive(bar_id: int, count: int, *, loc=None, ip=None):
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
def _p8_atomic_add_global_u32(ptr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [Int64(ptr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "atom.global.gpu.add.u32 $0, [$1], $2;",
        "=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def _p8_f32_as_u32(val: cutlass.Float32, *, loc=None, ip=None) -> Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def _p8_sel_f32_ge16(
    lane: Int32, hi_val: cutlass.Float32, lo_val: cutlass.Float32, *, loc=None, ip=None
) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [
            Int32(lane).ir_value(loc=loc, ip=ip),
            cutlass.Float32(hi_val).ir_value(loc=loc, ip=ip),
            cutlass.Float32(lo_val).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.ge.s32 p, $1, 16; selp.f32 $0, $2, $3, p; }",
        "=f,r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _p8_tid_x(*, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [],
        "mov.u32 $0, %tid.x;",
        "=r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _p8_laneid(*, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [],
        "mov.u32 $0, %laneid;",
        "=r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _p8_ld_global_nc_v2_u32(ptr: Int64, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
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
def _p8_had128_bfly_step(
    h0: cutlass.Float32,
    h1: cutlass.Float32,
    h2: cutlass.Float32,
    h3: cutlass.Float32,
    p0: cutlass.Float32,
    p1: cutlass.Float32,
    p2: cutlass.Float32,
    p3: cutlass.Float32,
    lane: Int32,
    shift_to_sign: int,
    *,
    loc=None,
    ip=None,
):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            cutlass.Float32(h0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(h1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(h2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(h3).ir_value(loc=loc, ip=ip),
            cutlass.Float32(p0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(p1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(p2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(p3).ir_value(loc=loc, ip=ip),
            Int32(lane).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b32 sgn, b0, b1, b2, b3;
            .reg .f32 n0, n1, n2, n3;
            shl.b32 sgn, $12, {int(shift_to_sign)};
            and.b32 sgn, sgn, 0x80000000;
            mov.b32 b0, $4;
            mov.b32 b1, $5;
            mov.b32 b2, $6;
            mov.b32 b3, $7;
            xor.b32 b0, b0, sgn;
            xor.b32 b1, b1, sgn;
            xor.b32 b2, b2, sgn;
            xor.b32 b3, b3, sgn;
            mov.b32 n0, b0;
            mov.b32 n1, b1;
            mov.b32 n2, b2;
            mov.b32 n3, b3;
            add.rn.f32 $0, $8, n0;
            add.rn.f32 $1, $9, n1;
            add.rn.f32 $2, $10, n2;
            add.rn.f32 $3, $11, n3;
        }}
        """,
        "=f,=f,=f,=f,f,f,f,f,f,f,f,f,r",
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


@cute.jit
def _p8_had128_quad_nopred(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    lane: Int32,
):
    s0 = v0 + v1
    d0 = v0 - v1
    s1 = v2 + v3
    d1 = v2 - v3
    h0 = s0 + s1
    h1 = d0 + d1
    h2 = s0 - s1
    h3 = d0 - d1
    for i in cutlass.range_constexpr(5):
        st = 1 << i
        p0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
        p1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
        p2 = cute.arch.shuffle_sync_bfly(h2, offset=st)
        p3 = cute.arch.shuffle_sync_bfly(h3, offset=st)
        h0, h1, h2, h3 = _p8_had128_bfly_step(
            h0, h1, h2, h3, p0, p1, p2, p3, lane, 31 - i
        )
    scale = cutlass.Float32(0.088388347648)
    return h0 * scale, h1 * scale, h2 * scale, h3 * scale


@dsl_user_op
def _p8_laneid_dep(dep: Uint32, *, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [Uint32(dep).ir_value(loc=loc, ip=ip)],
        "mov.u32 $0, %laneid;",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _p8_mul_f32x4_by_f16x4(
    x0: cutlass.Float32,
    x1: cutlass.Float32,
    x2: cutlass.Float32,
    x3: cutlass.Float32,
    p0: Uint32,
    p1: Uint32,
    *,
    loc=None,
    ip=None,
):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            cutlass.Float32(x0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(x1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(x2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(x3).ir_value(loc=loc, ip=ip),
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(p1).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 h0, h1, h2, h3;
            .reg .f32 s0, s1, s2, s3;
            mov.b32 {h0, h1}, $8;
            mov.b32 {h2, h3}, $9;
            cvt.f32.f16 s0, h0;
            cvt.f32.f16 s1, h1;
            cvt.f32.f16 s2, h2;
            cvt.f32.f16 s3, h3;
            mul.f32 $0, $4, s0;
            mul.f32 $1, $5, s1;
            mul.f32 $2, $6, s2;
            mul.f32 $3, $7, s3;
        }
        """,
        "=f,=f,=f,=f,f,f,f,f,r,r",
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
def _p8_unpack_f16x4_to_f32x4(p0: Uint32, p1: Uint32, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Uint32(p0).ir_value(loc=loc, ip=ip), Uint32(p1).ir_value(loc=loc, ip=ip)],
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
def _p8_licm_fence_i32(val: Int32, *, loc=None, ip=None):
    """Zero-instruction opaque value fence preventing LICM across K-loops."""

    res = llvm.inline_asm(
        T.i32(),
        [Int32(val).ir_value(loc=loc, ip=ip)],
        "",
        "=r,0",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _p8_st_shared_v4_u32(
    addr: Int32, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p8_st_shared_v2_u32(addr: Int32, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.u32 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _p8_ld_dec_b_pair(addr: Int32, use_e2m1: cutlass.Constexpr[bool]):
    if cutlass.const_expr(use_e2m1):
        p0, p1 = ld_shared_v2_u32(addr)
        lo0, hi0 = e2m1x8_to_qmma_e2m1x8(p0)
        lo1, hi1 = e2m1x8_to_qmma_e2m1x8(p1)
        return lo0, lo1, hi0, hi1
    return _p8_ld_shared_v4_u32(addr)


@dsl_user_op
def _p8_ld_shared_v4_u32(addr: Int32, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_ld_shared_f16x4_to_f32x4(addr: Int32, *, loc=None, ip=None):
    """Load 4 contiguous shared FP16 values (8 bytes) and widen exactly to FP32."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 p0, p1;
            .reg .b16 h0, h1, h2, h3;
            ld.shared.v2.b32 {p0, p1}, [$4];
            mov.b32 {h0, h1}, p0;
            mov.b32 {h2, h3}, p1;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
            cvt.f32.f16 $2, h2;
            cvt.f32.f16 $3, h3;
        }
        """,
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
def _p8_ld_global_nc_f16x4_to_f32x4(ptr: Int64, *, loc=None, ip=None):
    """Read-only cached 64-bit (`4 x FP16`) global load widened to FP32."""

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
def _p8_fmin_cap10(x: cutlass.Float32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
        "min.f32 $0, $1, 0f41200000;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _p8_fclamp_10(x: cutlass.Float32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        T.f32(),
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 t; min.f32 t, $1, 0f41200000; max.f32 $0, t, 0fc1200000; }",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _p8_ballot_eq_i32_pf(lhs: Int32, rhs: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(lhs).ir_value(loc=loc, ip=ip), Int32(rhs).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.eq.s32 p, $1, $2; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _p8_popc_u32_pf(mask: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(mask).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class P8MixedPartitionKernel:
    """Single-CTA device-side partitioner offloading <=16-row single/tail M64 tiles to M16.

    Scans ``expert_tile_base[0..E]`` in shared memory. Any expert with an odd number
    of M64 tiles whose final tile has ``1 <= valid_rows <= 16`` is a cold-M16 candidate.
    When at least ``cold_threshold`` candidates exist, packs them in LPT rate order
    (``k4 -> k3 -> p25 -> k2``) into unused ``+1/+2`` metadata slots of ``task_expert``
    and ``task_valid_rows``, zeroes their M64 ``task_valid_rows[t * inter_tiles]`` marker
    so the M64/M128 FC1/FC2 kernels skip them, and initializes the M16 work-stealing
    counters in ``task_valid_rows[max_tasks - 3 : max_tasks]``. Otherwise publishes
    ``cold_count = 0`` so M16 FC1/FC2 exit immediately with zero host sync.
    """

    threads_per_cta = 128
    shared_words = 2592
    cold_threshold = 40

    @cute.jit
    def __call__(
        self,
        expert_tile_base: cute.Tensor,
        expert_rate: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            expert_tile_base,
            expert_rate,
            task_expert,
            task_valid_rows,
            intermediate_tiles,
        ).launch(
            grid=(1, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            use_pdl=True,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        expert_tile_base: cute.Tensor,
        expert_rate: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tid & Int32(31)
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        cute.arch.griddepcontrol_wait()
        max_tasks = Int32(task_valid_rows.shape[0])
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        if intermediate_tiles < Int32(6):
            if tid == Int32(0):
                task_valid_rows[max_tasks - Int32(1)] = Int32(0)
        else:
            s_etb = smem_base
            s_bkt = smem_base + Int32(2048)
            s_tlast = smem_base + Int32(4096)
            s_vr = smem_base + Int32(6144)
            s_pos = smem_base + Int32(8192)
            s_total = smem_base + Int32(10240)

            i = tid
            while i <= num_experts:
                st_shared_u32(
                    s_etb + (i << Int32(2)),
                    Uint32(expert_tile_base[i].to(Int32)),
                )
                i += Int32(128)
            cute.arch.sync_threads()

            e = tid
            while e < num_experts:
                b0 = Int32(ld_shared_u32(s_etb + (e << Int32(2))))
                b1 = Int32(ld_shared_u32(s_etb + ((e + Int32(1)) << Int32(2))))
                nt = b1 - b0
                bkt = Int32(4)
                t_last = Int32(0)
                vr = Int32(0)
                if nt == Int32(1):
                    t_last = b1 - Int32(1)
                    vr = task_valid_rows[t_last * intermediate_tiles].to(Int32)
                    if vr > Int32(0) and vr <= Int32(16):
                        rc = Int32(3) - expert_rate[e].to(Int32)
                        if rc < Int32(0):
                            rc = Int32(0)
                        if rc > Int32(3):
                            rc = Int32(3)
                        bkt = rc
                st_shared_u32(s_bkt + (e << Int32(2)), Uint32(bkt))
                st_shared_u32(s_tlast + (e << Int32(2)), Uint32(t_last))
                st_shared_u32(s_vr + (e << Int32(2)), Uint32(vr))
                e += Int32(128)
            cute.arch.sync_threads()

            if warp_idx == Int32(0):
                c0 = Int32(0)
                c1 = Int32(0)
                c2 = Int32(0)
                c3 = Int32(0)
                base = Int32(0)
                while base < num_experts:
                    idx = base + lane
                    bval = Int32(4)
                    if idx < num_experts:
                        bval = Int32(ld_shared_u32(s_bkt + (idx << Int32(2))))
                    c0 += _p8_popc_u32_pf(_p8_ballot_eq_i32_pf(bval, Int32(0)))
                    c1 += _p8_popc_u32_pf(_p8_ballot_eq_i32_pf(bval, Int32(1)))
                    c2 += _p8_popc_u32_pf(_p8_ballot_eq_i32_pf(bval, Int32(2)))
                    c3 += _p8_popc_u32_pf(_p8_ballot_eq_i32_pf(bval, Int32(3)))
                    base += Int32(32)
                total_cold = c0 + c1 + c2 + c3
                if total_cold >= Int32(self.cold_threshold):
                    off0 = Int32(0)
                    off1 = c0
                    off2 = off1 + c1
                    off3 = off2 + c2
                    lane_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
                    base = Int32(0)
                    while base < num_experts:
                        idx = base + lane
                        bval = Int32(4)
                        if idx < num_experts:
                            bval = Int32(ld_shared_u32(s_bkt + (idx << Int32(2))))
                        m0 = _p8_ballot_eq_i32_pf(bval, Int32(0))
                        m1 = _p8_ballot_eq_i32_pf(bval, Int32(1))
                        m2 = _p8_ballot_eq_i32_pf(bval, Int32(2))
                        m3 = _p8_ballot_eq_i32_pf(bval, Int32(3))
                        if bval == Int32(0):
                            st_shared_u32(
                                s_pos + (idx << Int32(2)),
                                Uint32(off0 + _p8_popc_u32_pf(m0 & lane_mask)),
                            )
                        elif bval == Int32(1):
                            st_shared_u32(
                                s_pos + (idx << Int32(2)),
                                Uint32(off1 + _p8_popc_u32_pf(m1 & lane_mask)),
                            )
                        elif bval == Int32(2):
                            st_shared_u32(
                                s_pos + (idx << Int32(2)),
                                Uint32(off2 + _p8_popc_u32_pf(m2 & lane_mask)),
                            )
                        elif bval == Int32(3):
                            st_shared_u32(
                                s_pos + (idx << Int32(2)),
                                Uint32(off3 + _p8_popc_u32_pf(m3 & lane_mask)),
                            )
                        off0 += _p8_popc_u32_pf(m0)
                        off1 += _p8_popc_u32_pf(m1)
                        off2 += _p8_popc_u32_pf(m2)
                        off3 += _p8_popc_u32_pf(m3)
                        base += Int32(32)
                    if lane == Int32(0):
                        st_shared_u32(s_total, Uint32(total_cold))
                        task_valid_rows[max_tasks - Int32(1)] = total_cold
                        task_valid_rows[max_tasks - Int32(2)] = Int32(0)
                        task_valid_rows[max_tasks - Int32(3)] = Int32(0)
                else:
                    if lane == Int32(0):
                        st_shared_u32(s_total, Uint32(0))
                        task_valid_rows[max_tasks - Int32(1)] = Int32(0)
            cute.arch.sync_threads()

            active_cold = Int32(ld_shared_u32(s_total))
            if active_cold > Int32(0):
                e = tid
                while e < num_experts:
                    bval = Int32(ld_shared_u32(s_bkt + (e << Int32(2))))
                    if bval < Int32(4):
                        pos = Int32(ld_shared_u32(s_pos + (e << Int32(2))))
                        t_last = Int32(ld_shared_u32(s_tlast + (e << Int32(2))))
                        vr = Int32(ld_shared_u32(s_vr + (e << Int32(2))))
                        slot_base = pos * intermediate_tiles
                        task_expert[slot_base + Int32(1)] = t_last
                        task_expert[slot_base + Int32(2)] = e
                        task_valid_rows[slot_base + Int32(1)] = vr
                        task_valid_rows[t_last * intermediate_tiles] = Int32(0)
                    e += Int32(128)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


class P8CoupledPrefillFC1Kernel(P8H128FC1Kernel):
    """12-warp warp-specialized (8 QMMA + 4 NPK) M128/N128 FC1 owner (`<=47.5 KiB` SMEM)."""

    p8_row_interleaved = True
    p8_use_pdl = True
    tile_m = 64
    source_tile_m = 64
    mma_m_blocks = 4
    owned_row_groups = 16

    coop_threads = 384
    tasks_per_cta = 0

    def __init__(
        self,
        *,
        trellis_bits: int | TrellisRateDescriptor = 4,
        per_expert_rates: bool = False,
    ) -> None:
        if isinstance(trellis_bits, TrellisRateDescriptor):
            rate = trellis_bits
        else:
            rate = TrellisRateDescriptor.scalar(trellis_bits)
        if rate != TRELLIS_RATE_P25 and not (
            rate.operands_per_symbol == 1 and rate.symbol_bits in (2, 3, 4, 5)
        ):
            raise ValueError(
                "coupled P8 prefill FC1 supports K2, K3, K4, K5 or p25 streams"
            )
        if (
            bool(per_expert_rates)
            and rate.operands_per_symbol == 1
            and rate.symbol_bits == 5
        ):
            raise ValueError(
                "coupled P8 prefill FC1 per-expert rates support only K2, p25, K3, "
                "and K4 (rate codes 0..3); K5 requires a uniform-rate stream"
            )
        super().__init__(full_coupled=True, trellis_bits=rate)
        self.per_expert_rates = bool(per_expert_rates)
        if (self.tile_m, self.owned_n, self.source_tile_m) != (64, 128, 64):
            raise ValueError("coupled P8 prefill FC1 requires M64/N128 physical tiles")

        self.dx2_shared_bytes = max(2 * self.stage_bytes, self.tile_m * 128 * 4)
        self.dx2_shared_words = (self.dx2_shared_bytes + 3) // 4

        # SMEM header [0..4736) (`48,768 B` = `47.625 KiB` at K4 <= 48 KiB default SMEM):
        #   [0..1552):    smem_etb (up to 388 uint32s, supports up to 387 experts)
        #   [1552..3104): smem_super_base (up to 388 uint32s, M128 super-tile prefix sums)
        #   [3104..4656): smem_eorder (up to 388 uint32s, rate-bucketed LPT expert order)
        #   [4656..4736): smem_task_meta (tile0, tile1, expert_idx, output_tile,
        #                 valid0, valid1, m_mask, task_slot, task_tail, gdimz,
        #                 c_ptr_lo/hi, alpha_val, rows_capacity, intermediate_tiles, n_active)
        # 2-stage M128xK64 A [4736..21120): 2 * 8,192 B = 16,384 B (indexed by k64 & 1)
        # 2-stage K128 SFA+SFB [21120..24192): 2 * (512 SFA + 512 gate_SFB + 512 up_SFB)
        #   = 3,072 B (indexed by (k64 >> 1) & 1, staged only on even k64 slices)
        # 2-stage K=32 raw_B [24192..32384 at K4]: 2 * 4,096 B = 8,192 B
        # 2-slot K=32 decoded E4M3 B ring [32384..48768 at K4]: 2 * 8,192 B = 16,384 B
        # Epilogue stages one M64 sub-tile at a time inside [4736..41600):
        #   gate FP16 [16,384 B] + up FP16 [16,384 B] + warp_q [8 * 512 = 4,096 B]
        self.coop_etb_offset = 0
        self.coop_super_offset = 1552
        self.coop_eorder_offset = 3104
        self.coop_task_meta_offset = 4656
        self.coop_epi_offset = 4736
        self.coop_stage_start = 4736

        self.coop_stages = 2
        self.coop_a_bytes = 128 * 64  # 8,192 B
        self.coop_sf_start = (
            self.coop_stage_start + self.coop_stages * self.coop_a_bytes
        )
        self.coop_sfa_bytes = 128 * 4  # 512 B
        self.coop_gate_sfb_offset = self.coop_sfa_bytes  # 512 B
        self.coop_up_sfb_offset = self.coop_gate_sfb_offset + 512  # 1,024 B
        self.coop_sf_bytes = self.coop_up_sfb_offset + 512  # 1,536 B

        self.coop_raw_b_start = (
            self.coop_sf_start + self.coop_stages * self.coop_sf_bytes
        )
        self.coop_b_proj_bytes = (
            64 * rate.tile_u32
        )  # 2,048 B at K4 (`K=32` = 2 K16 rows)
        self.coop_b_stage_bytes = 2 * self.coop_b_proj_bytes  # 4,096 B (gate + up)
        self.coop_dec_b_start = self.coop_raw_b_start + 2 * self.coop_b_stage_bytes
        self.coop_dec_b_slot_bytes = 8192  # 4,096 B gate + 4,096 B up
        self.coop_warp_q_offset = self.coop_epi_offset + 32768
        self.coop_shared_bytes = max(
            self.coop_dec_b_start + 2 * self.coop_dec_b_slot_bytes,
            self.coop_warp_q_offset + 8 * 512,
        )
        self.shared_bytes = self.coop_shared_bytes
        self.shared_words = (self.shared_bytes + 3) // 4
        self.trellis_lut_offset = self.shared_bytes
        self.mixed_partition_kernel = None
        self.cold_m16_kernel = None
        if self.per_expert_rates and not getattr(self, "p8_down_remainder", False):
            from b12x.moe._shared.p8.kernels.policy_m32_fc1 import (
                P8GroupedM16CoupledFC1Kernel,
            )

            class _P8ColdM16FromM64FC1Kernel(P8GroupedM16CoupledFC1Kernel):
                source_tile_m = 64
                p8_cold_m16_from_m64 = True
                p8_use_pdl = True

            self.mixed_partition_kernel = P8MixedPartitionKernel()
            self.cold_m16_kernel = _P8ColdM16FromM64FC1Kernel(
                full_coupled=True,
                trellis_bits=rate,
                per_expert_rates=True,
            )

    @cute.jit
    def _stage_asfa_slice(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        smem_base: Int32,
        p_half: Int32,
        h_tid: Int32,
        my_valid_rows: Int32,
        tok_w0: Int32,
        tok_w1: Int32,
        tok_w2: Int32,
        tok_w3: Int32,
        tok_sf: Int32,
        a_smem0: Int32,
        a_smem1: Int32,
        a_smem2: Int32,
        a_smem3: Int32,
        my_sfb_word_base: Int64,
        k64_slice: Int32,
        stage: Int32,
        csf_bounds=None,
        csf_vo=None,
        csf_base_word=None,
        csf_sec=None,
        csf_row_group=None,
    ):
        a_stage_base = smem_base + Int32(self.coop_stage_start) + (stage << Int32(13))
        if my_valid_rows > Int32(0):
            my_a_base = a_stage_base + (p_half << Int32(12))
            k_word_off = k64_slice << Int32(4)
            is_v0 = tok_w0 & Int32(1)
            src0 = (tok_w0 >> Int32(1)) + k_word_off
            cp_async4_shared_global_zfill(
                my_a_base + a_smem0,
                get_ptr_as_int64(packed_a_u32, src0),
                is_v0,
            )
            if my_valid_rows > Int32(16):
                is_v1 = tok_w1 & Int32(1)
                src1 = (tok_w1 >> Int32(1)) + k_word_off
                cp_async4_shared_global_zfill(
                    my_a_base + a_smem1,
                    get_ptr_as_int64(packed_a_u32, src1),
                    is_v1,
                )
            if my_valid_rows > Int32(32):
                is_v2 = tok_w2 & Int32(1)
                src2 = (tok_w2 >> Int32(1)) + k_word_off
                cp_async4_shared_global_zfill(
                    my_a_base + a_smem2,
                    get_ptr_as_int64(packed_a_u32, src2),
                    is_v2,
                )
            if my_valid_rows > Int32(48):
                is_v3 = tok_w3 & Int32(1)
                src3 = (tok_w3 >> Int32(1)) + k_word_off
                cp_async4_shared_global_zfill(
                    my_a_base + a_smem3,
                    get_ptr_as_int64(packed_a_u32, src3),
                    is_v3,
                )

        if (k64_slice & Int32(1)) == Int32(0):
            k128_idx = k64_slice >> Int32(1)
            sf_base = (
                smem_base
                + Int32(self.coop_sf_start)
                + (k128_idx & Int32(1)) * Int32(self.coop_sf_bytes)
            )
            if my_valid_rows > Int32(0):
                my_sfa_base = sf_base + (p_half << Int32(8))
                is_vsf = tok_sf & Int32(1)
                sf_off = (tok_sf >> Int32(1)) + (k128_idx << Int32(2))
                cp_async_u32_shared_global_zfill(
                    my_sfa_base + (h_tid << Int32(2)),
                    get_ptr_as_int64(scale_storage, sf_off),
                    is_vsf,
                )
            if h_tid < Int32(32):
                if cutlass.const_expr(self.csf_inline):
                    sfb_dst = (
                        sf_base
                        + Int32(self.coop_gate_sfb_offset)
                        + (p_half << Int32(9))
                    )
                    csf_expert = ((my_sfb_word_base >> Int64(32)) & Int64(0xFFFF)).to(
                        Int32
                    )
                    csf_group = (my_sfb_word_base & Int64(0xFFFFFFFF)).to(
                        Int32
                    ) + k128_idx
                    cached_bounds = None
                    if cutlass.const_expr(csf_bounds is not None):
                        bf, be = Uint32(0), Uint32(0)
                        k128_lane = k128_idx & Int32(31)
                        k128_chunk = k128_idx >> Int32(5)
                        for chunk in cutlass.range_constexpr(
                            cute.size(csf_bounds, mode=[0])
                        ):
                            sf = cute.arch.shuffle_sync(csf_bounds[chunk, 0], k128_lane)
                            se = cute.arch.shuffle_sync(csf_bounds[chunk, 1], k128_lane)
                            if k128_chunk == Int32(chunk):
                                bf, be = sf, se
                        cached_bounds = (bf, be)
                    coords = (
                        (csf_sec, csf_row_group, k128_idx)
                        if cutlass.const_expr(
                            csf_sec is not None and csf_row_group is not None
                        )
                        else None
                    )
                    self.csf_reader.stage_compressed(
                        w13_sfb_rp.iterator,
                        csf_expert,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            sfb_dst,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        h_tid,
                        bounds=cached_bounds,
                        value_offset=csf_vo,
                        base_word=csf_base_word,
                        coordinates=coords,
                    )
                else:
                    sfb_k_off = Int64(k128_idx << Int32(8))
                    sfb_dst = (
                        sf_base
                        + Int32(self.coop_gate_sfb_offset)
                        + (p_half << Int32(9))
                        + (h_tid << Int32(4))
                    )
                    cp_async4_shared_global(
                        sfb_dst,
                        get_ptr_as_int64(w13_sfb_rp, my_sfb_word_base + sfb_k_off),
                    )

    @cute.jit
    def _producer_kloop_fixed_rate(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        smem_base: Int32,
        p_half: Int32,
        h_tid: Int32,
        lane: Int32,
        c: Int32,
        pair0: Int32,
        pair1: Int32,
        my_valid_rows: Int32,
        tok_w0: Int32,
        tok_w1: Int32,
        tok_w2: Int32,
        tok_w3: Int32,
        tok_sf: Int32,
        a_smem0: Int32,
        a_smem1: Int32,
        a_smem2: Int32,
        a_smem3: Int32,
        my_b_tile_base: Int64,
        tr_k16_stride: Int32,
        my_sfb_word_base: Int64,
        input_k64_tiles: Int32,
        rate_code_const: cutlass.Constexpr[int],
        tile_u32_const: cutlass.Constexpr[int],
    ):
        # Hoist lane geometry and butterfly offsets ONCE outside the entire 64-slice K-loop
        ia, ib, s2, s2_b, from_hi = w4a8_trellis_lane_geom_fast_fixed_rate(
            lane, rate_code_const
        )
        own_off = Int32(0)
        send_off = Int32(8 * int(tile_u32_const))
        if c >= Int32(2):
            own_off = Int32(8 * int(tile_u32_const))
            send_off = Int32(0)
        b0 = pair0 * Int32(int(tile_u32_const))
        b1 = pair1 * Int32(int(tile_u32_const))
        b0_own = b0 + own_off
        b0_snd = b0 + send_off
        b1_own = b1 + own_off
        b1_snd = b1 + send_off
        lane16 = lane << Int32(4)
        dec_p0 = (pair0 << Int32(9)) + lane16
        dec_p1 = (pair1 << Int32(9)) + lane16

        raw_b0_base = smem_base + Int32(self.coop_raw_b_start)
        raw_b1_base = raw_b0_base + Int32(self.coop_b_stage_bytes)
        my_raw_b0 = raw_b0_base + p_half * Int32(self.coop_b_proj_bytes)
        my_raw_b1 = raw_b1_base + p_half * Int32(self.coop_b_proj_bytes)

        csf_bounds = None
        csf_vo = None
        csf_base_word = None
        csf_sec = None
        csf_row_group = None
        if cutlass.const_expr(self.csf_inline):
            csf_expert = ((my_sfb_word_base >> Int64(32)) & Int64(0xFFFF)).to(Int32)
            csf_row_group = (my_sfb_word_base >> Int64(48)).to(Int32)
            csf_sec = Int32(1) - p_half
            csf_src_exp = csf_expert * Int32(self.csf_reader.plane.sections) + csf_sec
            csf_n_chunks = (self.csf_reader.plane.storage.column_groups + 31) // 32
            csf_bounds = cute.make_rmem_tensor(
                cute.make_layout((csf_n_chunks, 2)), Uint32
            )
            csf_vo = Int64(0)
            csf_base_word = Uint32(0)
            if h_tid < Int32(32):
                csf_vo = self.csf_reader.plane.group_value_offset(
                    w13_sfb_rp.iterator, coherent=self.csf_reader.coherent
                )
                csf_base_word = self.csf_reader.prefetch_row_bases(
                    w13_sfb_rp.iterator, csf_src_exp, csf_row_group, h_tid
                )
                csf_storage_u8 = cute.recast_ptr(
                    w13_sfb_rp.iterator, dtype=cutlass.Uint8
                )
                for chunk in cutlass.range_constexpr(csf_n_chunks):
                    col = h_tid + Int32(chunk * 32)
                    if col < Int32(self.csf_reader.plane.storage.column_groups):
                        grp = (
                            csf_row_group
                            * Int32(self.csf_reader.plane.storage.column_groups)
                            + col
                        )
                        bf, be = self.csf_reader.plane.group_record_bounds(
                            csf_storage_u8,
                            csf_src_exp,
                            grp,
                            coherent=self.csf_reader.coherent,
                        )
                        csf_bounds[chunk, 0] = bf
                        csf_bounds[chunk, 1] = be

        # Prologue G0: asfa[0](k64=0) + raw_b[0](k32=0)
        self._stage_asfa_slice(
            packed_a_u32,
            scale_storage,
            w13_sfb_rp,
            smem_base,
            p_half,
            h_tid,
            my_valid_rows,
            tok_w0,
            tok_w1,
            tok_w2,
            tok_w3,
            tok_sf,
            a_smem0,
            a_smem1,
            a_smem2,
            a_smem3,
            my_sfb_word_base,
            Int32(0),
            Int32(0),
            csf_bounds,
            csf_vo,
            csf_base_word,
            csf_sec,
            csf_row_group,
        )
        w4a8_stage_trellis_b_tile_fixed_rate(
            w13_rp,
            my_raw_b0,
            my_b_tile_base,
            tr_k16_stride,
            tile_u32_const,
            h_tid,
            64,
            2,
        )
        cute.arch.cp_async_commit_group()

        # Prologue G1: asfa[1](k64=1 if >1) + raw_b[1](k32=1)
        if input_k64_tiles > Int32(1):
            self._stage_asfa_slice(
                packed_a_u32,
                scale_storage,
                w13_sfb_rp,
                smem_base,
                p_half,
                h_tid,
                my_valid_rows,
                tok_w0,
                tok_w1,
                tok_w2,
                tok_w3,
                tok_sf,
                a_smem0,
                a_smem1,
                a_smem2,
                a_smem3,
                my_sfb_word_base,
                Int32(1),
                Int32(1),
                csf_bounds,
                csf_vo,
                csf_base_word,
                csf_sec,
                csf_row_group,
            )
        w4a8_stage_trellis_b_tile_fixed_rate(
            w13_rp,
            my_raw_b1,
            my_b_tile_base + Int64(2) * Int64(tr_k16_stride),
            tr_k16_stride,
            tile_u32_const,
            h_tid,
            64,
            2,
        )
        cute.arch.cp_async_commit_group()

        k64_slice = Int32(0)
        while k64_slice < input_k64_tiles:
            # --- Sub-slice kb = 0 ---
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_bar_sync(5, 128)
            if cutlass.const_expr(self.csf_inline):
                if (k64_slice & Int32(1)) == Int32(0) and h_tid < Int32(32):
                    k128_cur = k64_slice >> Int32(1)
                    sfb_dst = (
                        smem_base
                        + Int32(self.coop_sf_start)
                        + (k128_cur & Int32(1)) * Int32(self.coop_sf_bytes)
                        + Int32(self.coop_gate_sfb_offset)
                        + (p_half << Int32(9))
                    )
                    csf_group = (my_sfb_word_base & Int64(0xFFFFFFFF)).to(
                        Int32
                    ) + k128_cur
                    self.csf_reader.expand_compressed(
                        w13_sfb_rp.iterator,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            sfb_dst,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        h_tid,
                        value_offset=csf_vo,
                        base_word=csf_base_word,
                    )

            dec0 = smem_base + Int32(self.coop_dec_b_start)
            if cutlass.const_expr(
                bool(self.per_expert_rates)
                and (
                    str(self.trellis_alphabet) == "e2m1"
                    or (
                        str(self.trellis_alphabet) == "hybrid"
                        and int(rate_code_const) != 3
                    )
                )
            ):
                ga0, gb0, gc0, gd0 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0_base, b0_own, b0_snd, ia, ib
                )
                ga1, gb1, gc1, gd1 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0_base, b1_own, b1_snd, ia, ib
                )
                ua0, ub0, uc0, ud0 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0_base + Int32(self.coop_b_proj_bytes), b0_own, b0_snd, ia, ib
                )
                ua1, ub1, uc1, ud1 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0_base + Int32(self.coop_b_proj_bytes), b1_own, b1_snd, ia, ib
                )
                g0_p0, g0_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    ga0, gb0, gc0, gd0, lane, s2, s2_b, from_hi, rate_code_const
                )
                g1_p0, g1_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    ga1, gb1, gc1, gd1, lane, s2, s2_b, from_hi, rate_code_const
                )
                u0_p0, u0_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    ua0, ub0, uc0, ud0, lane, s2, s2_b, from_hi, rate_code_const
                )
                u1_p0, u1_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    ua1, ub1, uc1, ud1, lane, s2, s2_b, from_hi, rate_code_const
                )
                if k64_slice >= Int32(1):
                    _p8_bar_sync(3, 384)
                _p8_st_shared_v2_u32(dec0 + dec_p0, g0_p0, g0_p1)
                _p8_st_shared_v2_u32(dec0 + dec_p1, g1_p0, g1_p1)
                _p8_st_shared_v2_u32(dec0 + Int32(4096) + dec_p0, u0_p0, u0_p1)
                _p8_st_shared_v2_u32(dec0 + Int32(4096) + dec_p1, u1_p0, u1_p1)
            else:
                if k64_slice >= Int32(1):
                    _p8_bar_sync(3, 384)
                ga0, gb0, gc0, gd0 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0_base, b0_own, b0_snd, ia, ib
                )
                ga1, gb1, gc1, gd1 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0_base, b1_own, b1_snd, ia, ib
                )
                ua0, ub0, uc0, ud0 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0_base + Int32(self.coop_b_proj_bytes), b0_own, b0_snd, ia, ib
                )
                ua1, ub1, uc1, ud1 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0_base + Int32(self.coop_b_proj_bytes), b1_own, b1_snd, ia, ib
                )
                g0_0, g0_1, g0_2, g0_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    ga0,
                    gb0,
                    gc0,
                    gd0,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(dec0 + dec_p0, g0_0, g0_1, g0_2, g0_3)
                g1_0, g1_1, g1_2, g1_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    ga1,
                    gb1,
                    gc1,
                    gd1,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(dec0 + dec_p1, g1_0, g1_1, g1_2, g1_3)
                u0_0, u0_1, u0_2, u0_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    ua0,
                    ub0,
                    uc0,
                    ud0,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(
                    dec0 + Int32(4096) + dec_p0, u0_0, u0_1, u0_2, u0_3
                )
                u1_0, u1_1, u1_2, u1_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    ua1,
                    ub1,
                    uc1,
                    ud1,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(
                    dec0 + Int32(4096) + dec_p1, u1_0, u1_1, u1_2, u1_3
                )
            _p8_bar_arrive(1, 384)

            if k64_slice >= Int32(1):
                _p8_bar_sync(4, 384)
            else:
                _p8_bar_sync(5, 128)

            next_slice = k64_slice + Int32(1)
            if next_slice < input_k64_tiles:
                if k64_slice >= Int32(1):
                    self._stage_asfa_slice(
                        packed_a_u32,
                        scale_storage,
                        w13_sfb_rp,
                        smem_base,
                        p_half,
                        h_tid,
                        my_valid_rows,
                        tok_w0,
                        tok_w1,
                        tok_w2,
                        tok_w3,
                        tok_sf,
                        a_smem0,
                        a_smem1,
                        a_smem2,
                        a_smem3,
                        my_sfb_word_base,
                        next_slice,
                        next_slice & Int32(1),
                        csf_bounds,
                        csf_vo,
                        csf_base_word,
                        csf_sec,
                        csf_row_group,
                    )
                w4a8_stage_trellis_b_tile_fixed_rate(
                    w13_rp,
                    my_raw_b0,
                    my_b_tile_base
                    + Int64(next_slice << Int32(2)) * Int64(tr_k16_stride),
                    tr_k16_stride,
                    tile_u32_const,
                    h_tid,
                    64,
                    2,
                )
            cute.arch.cp_async_commit_group()

            # --- Sub-slice kb = 1 ---
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_bar_sync(5, 128)

            ga0, gb0, gc0, gd0 = w4a8_trellis_prefetch_pair_u32(
                raw_b1_base, b0_own, b0_snd, ia, ib
            )
            ga1, gb1, gc1, gd1 = w4a8_trellis_prefetch_pair_u32(
                raw_b1_base, b1_own, b1_snd, ia, ib
            )
            ua0, ub0, uc0, ud0 = w4a8_trellis_prefetch_pair_u32(
                raw_b1_base + Int32(self.coop_b_proj_bytes), b0_own, b0_snd, ia, ib
            )
            ua1, ub1, uc1, ud1 = w4a8_trellis_prefetch_pair_u32(
                raw_b1_base + Int32(self.coop_b_proj_bytes), b1_own, b1_snd, ia, ib
            )

            dec1 = smem_base + Int32(self.coop_dec_b_start + self.coop_dec_b_slot_bytes)
            if cutlass.const_expr(
                bool(self.per_expert_rates)
                and (
                    str(self.trellis_alphabet) == "e2m1"
                    or (
                        str(self.trellis_alphabet) == "hybrid"
                        and int(rate_code_const) != 3
                    )
                )
            ):
                g0_p0, g0_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    ga0, gb0, gc0, gd0, lane, s2, s2_b, from_hi, rate_code_const
                )
                _p8_st_shared_v2_u32(dec1 + dec_p0, g0_p0, g0_p1)
                g1_p0, g1_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    ga1, gb1, gc1, gd1, lane, s2, s2_b, from_hi, rate_code_const
                )
                _p8_st_shared_v2_u32(dec1 + dec_p1, g1_p0, g1_p1)
                u0_p0, u0_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    ua0, ub0, uc0, ud0, lane, s2, s2_b, from_hi, rate_code_const
                )
                _p8_st_shared_v2_u32(dec1 + Int32(4096) + dec_p0, u0_p0, u0_p1)
                u1_p0, u1_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    ua1, ub1, uc1, ud1, lane, s2, s2_b, from_hi, rate_code_const
                )
                _p8_st_shared_v2_u32(dec1 + Int32(4096) + dec_p1, u1_p0, u1_p1)
            else:
                g0_0, g0_1, g0_2, g0_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    ga0,
                    gb0,
                    gc0,
                    gd0,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(dec1 + dec_p0, g0_0, g0_1, g0_2, g0_3)
                g1_0, g1_1, g1_2, g1_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    ga1,
                    gb1,
                    gc1,
                    gd1,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(dec1 + dec_p1, g1_0, g1_1, g1_2, g1_3)
                u0_0, u0_1, u0_2, u0_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    ua0,
                    ub0,
                    uc0,
                    ud0,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(
                    dec1 + Int32(4096) + dec_p0, u0_0, u0_1, u0_2, u0_3
                )
                u1_0, u1_1, u1_2, u1_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    ua1,
                    ub1,
                    uc1,
                    ud1,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(
                    dec1 + Int32(4096) + dec_p1, u1_0, u1_1, u1_2, u1_3
                )
            _p8_bar_arrive(2, 384)

            _p8_bar_sync(5, 128)
            if next_slice < input_k64_tiles:
                w4a8_stage_trellis_b_tile_fixed_rate(
                    w13_rp,
                    my_raw_b1,
                    my_b_tile_base
                    + Int64((next_slice << Int32(2)) + Int32(2)) * Int64(tr_k16_stride),
                    tr_k16_stride,
                    tile_u32_const,
                    h_tid,
                    64,
                    2,
                )
            cute.arch.cp_async_commit_group()

            k64_slice += Int32(1)

    @cute.jit
    def _producer_kloop_generic(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        smem_base: Int32,
        p_half: Int32,
        h_tid: Int32,
        lane: Int32,
        pair0: Int32,
        pair1: Int32,
        my_valid_rows: Int32,
        tok_w0: Int32,
        tok_w1: Int32,
        tok_w2: Int32,
        tok_w3: Int32,
        tok_sf: Int32,
        a_smem0: Int32,
        a_smem1: Int32,
        a_smem2: Int32,
        a_smem3: Int32,
        my_b_tile_base: Int64,
        tr_k16_stride: Int32,
        my_sfb_word_base: Int64,
        input_k64_tiles: Int32,
    ):
        if cutlass.const_expr(self.trellis_operands_per_symbol == 2):
            ia, ib, s2 = trellis128_pair_lane_geom(lane, 0, 4)
        else:
            ia, ib, s2 = _w4a8_trellis_lane_geom(lane, self.trellis_bits)
        tile_u32 = self.trellis_tile_u32
        b0 = pair0 * Int32(tile_u32)
        b1 = pair1 * Int32(tile_u32)
        lane16 = lane << Int32(4)
        dec_p0 = (pair0 << Int32(9)) + lane16
        dec_p1 = (pair1 << Int32(9)) + lane16

        raw_b0_base = smem_base + Int32(self.coop_raw_b_start)
        raw_b1_base = raw_b0_base + Int32(self.coop_b_stage_bytes)
        my_raw_b0 = raw_b0_base + p_half * Int32(self.coop_b_proj_bytes)
        my_raw_b1 = raw_b1_base + p_half * Int32(self.coop_b_proj_bytes)

        self._stage_asfa_slice(
            packed_a_u32,
            scale_storage,
            w13_sfb_rp,
            smem_base,
            p_half,
            h_tid,
            my_valid_rows,
            tok_w0,
            tok_w1,
            tok_w2,
            tok_w3,
            tok_sf,
            a_smem0,
            a_smem1,
            a_smem2,
            a_smem3,
            my_sfb_word_base,
            Int32(0),
            Int32(0),
        )
        _w4a8_stage_trellis_b_tile_rate(
            w13_rp,
            my_raw_b0,
            my_b_tile_base,
            tr_k16_stride,
            self.trellis_symbol_bits,
            self.trellis_operands_per_symbol,
            h_tid,
            64,
            2,
        )
        cute.arch.cp_async_commit_group()

        if input_k64_tiles > Int32(1):
            self._stage_asfa_slice(
                packed_a_u32,
                scale_storage,
                w13_sfb_rp,
                smem_base,
                p_half,
                h_tid,
                my_valid_rows,
                tok_w0,
                tok_w1,
                tok_w2,
                tok_w3,
                tok_sf,
                a_smem0,
                a_smem1,
                a_smem2,
                a_smem3,
                my_sfb_word_base,
                Int32(1),
                Int32(1),
            )
        _w4a8_stage_trellis_b_tile_rate(
            w13_rp,
            my_raw_b1,
            my_b_tile_base + Int64(2) * Int64(tr_k16_stride),
            tr_k16_stride,
            self.trellis_symbol_bits,
            self.trellis_operands_per_symbol,
            h_tid,
            64,
            2,
        )
        cute.arch.cp_async_commit_group()

        k64_slice = Int32(0)
        while k64_slice < input_k64_tiles:
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_bar_sync(5, 128)
            if cutlass.const_expr(self.csf_inline):
                if (k64_slice & Int32(1)) == Int32(0) and h_tid < Int32(32):
                    k128_cur = k64_slice >> Int32(1)
                    sfb_dst = (
                        smem_base
                        + Int32(self.coop_sf_start)
                        + (k128_cur & Int32(1)) * Int32(self.coop_sf_bytes)
                        + Int32(self.coop_gate_sfb_offset)
                        + (p_half << Int32(9))
                    )
                    csf_group = (my_sfb_word_base & Int64(0xFFFFFFFF)).to(
                        Int32
                    ) + k128_cur
                    self.csf_reader.expand_compressed(
                        w13_sfb_rp.iterator,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            sfb_dst,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        h_tid,
                    )
            if k64_slice >= Int32(1):
                _p8_bar_sync(3, 384)

            dec0 = smem_base + Int32(self.coop_dec_b_start)
            g0_0, g0_1, g0_2, g0_3 = w4a8_trellis_pair_words_rate_dispatch(
                raw_b0_base,
                lane,
                b0,
                b0 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec0 + dec_p0, g0_0, g0_1, g0_2, g0_3)
            g1_0, g1_1, g1_2, g1_3 = w4a8_trellis_pair_words_rate_dispatch(
                raw_b0_base,
                lane,
                b1,
                b1 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec0 + dec_p1, g1_0, g1_1, g1_2, g1_3)
            u0_0, u0_1, u0_2, u0_3 = w4a8_trellis_pair_words_rate_dispatch(
                raw_b0_base + Int32(self.coop_b_proj_bytes),
                lane,
                b0,
                b0 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec0 + Int32(4096) + dec_p0, u0_0, u0_1, u0_2, u0_3)
            u1_0, u1_1, u1_2, u1_3 = w4a8_trellis_pair_words_rate_dispatch(
                raw_b0_base + Int32(self.coop_b_proj_bytes),
                lane,
                b1,
                b1 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec0 + Int32(4096) + dec_p1, u1_0, u1_1, u1_2, u1_3)
            _p8_bar_arrive(1, 384)

            if k64_slice >= Int32(1):
                _p8_bar_sync(4, 384)
            _p8_bar_sync(5, 128)
            next_slice = k64_slice + Int32(1)
            if next_slice < input_k64_tiles:
                if k64_slice >= Int32(1):
                    self._stage_asfa_slice(
                        packed_a_u32,
                        scale_storage,
                        w13_sfb_rp,
                        smem_base,
                        p_half,
                        h_tid,
                        my_valid_rows,
                        tok_w0,
                        tok_w1,
                        tok_w2,
                        tok_w3,
                        tok_sf,
                        a_smem0,
                        a_smem1,
                        a_smem2,
                        a_smem3,
                        my_sfb_word_base,
                        next_slice,
                        next_slice & Int32(1),
                    )
                _w4a8_stage_trellis_b_tile_rate(
                    w13_rp,
                    my_raw_b0,
                    my_b_tile_base
                    + Int64(next_slice << Int32(2)) * Int64(tr_k16_stride),
                    tr_k16_stride,
                    self.trellis_symbol_bits,
                    self.trellis_operands_per_symbol,
                    h_tid,
                    64,
                    2,
                )
            cute.arch.cp_async_commit_group()

            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_bar_sync(5, 128)
            dec1 = smem_base + Int32(self.coop_dec_b_start + self.coop_dec_b_slot_bytes)
            g0_0, g0_1, g0_2, g0_3 = w4a8_trellis_pair_words_rate_dispatch(
                raw_b1_base,
                lane,
                b0,
                b0 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec1 + dec_p0, g0_0, g0_1, g0_2, g0_3)
            g1_0, g1_1, g1_2, g1_3 = w4a8_trellis_pair_words_rate_dispatch(
                raw_b1_base,
                lane,
                b1,
                b1 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec1 + dec_p1, g1_0, g1_1, g1_2, g1_3)
            u0_0, u0_1, u0_2, u0_3 = w4a8_trellis_pair_words_rate_dispatch(
                raw_b1_base + Int32(self.coop_b_proj_bytes),
                lane,
                b0,
                b0 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec1 + Int32(4096) + dec_p0, u0_0, u0_1, u0_2, u0_3)
            u1_0, u1_1, u1_2, u1_3 = w4a8_trellis_pair_words_rate_dispatch(
                raw_b1_base + Int32(self.coop_b_proj_bytes),
                lane,
                b1,
                b1 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec1 + Int32(4096) + dec_p1, u1_0, u1_1, u1_2, u1_3)
            _p8_bar_arrive(2, 384)

            _p8_bar_sync(5, 128)
            if next_slice < input_k64_tiles:
                _w4a8_stage_trellis_b_tile_rate(
                    w13_rp,
                    my_raw_b1,
                    my_b_tile_base
                    + Int64((next_slice << Int32(2)) + Int32(2)) * Int64(tr_k16_stride),
                    tr_k16_stride,
                    self.trellis_symbol_bits,
                    self.trellis_operands_per_symbol,
                    h_tid,
                    64,
                    2,
                )
            cute.arch.cp_async_commit_group()

            k64_slice += Int32(1)

    @cute.jit
    def _producer_run_fc1(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        token_map: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
    ):
        z = _p8_licm_fence_i32(Int32(0))
        meta_base = smem_base + Int32(self.coop_task_meta_offset) + z
        tile0 = Int32(ld_shared_u32(meta_base))
        tile1 = Int32(ld_shared_u32(meta_base + Int32(4)))
        expert_idx = Int32(ld_shared_u32(meta_base + Int32(8)))
        output_tile = Int32(ld_shared_u32(meta_base + Int32(12)))
        valid0 = Int32(ld_shared_u32(meta_base + Int32(16)))
        valid1 = Int32(ld_shared_u32(meta_base + Int32(20)))

        ptid = tid - Int32(256)
        p_warp = warp_idx - Int32(8)
        p_half = p_warp >> Int32(1)
        h_tid = ptid & Int32(63)
        lane = tid & Int32(31)
        c = lane & Int32(3)
        pair0 = p_warp << Int32(1)
        pair1 = pair0 + Int32(1)
        input_k64_tiles = input_k128_tiles << Int32(1)

        my_tile = tile0
        my_valid_rows = valid0
        if p_half != Int32(0):
            my_tile = tile1
            my_valid_rows = valid1
        my_stage_row_base = my_tile * Int32(64)
        words_per_token = input_k128_tiles * Int32(32)

        vec = h_tid & Int32(3)
        base_row = h_tid >> Int32(2)
        vec_words = vec << Int32(2)
        row0 = base_row
        row1 = base_row + Int32(16)
        row2 = base_row + Int32(32)
        row3 = base_row + Int32(48)
        a_smem0 = (row0 << Int32(6)) + ((vec ^ (row0 & Int32(3))) << Int32(4))
        a_smem1 = (row1 << Int32(6)) + ((vec ^ (row1 & Int32(3))) << Int32(4))
        a_smem2 = (row2 << Int32(6)) + ((vec ^ (row2 & Int32(3))) << Int32(4))
        a_smem3 = (row3 << Int32(6)) + ((vec ^ (row3 & Int32(3))) << Int32(4))

        tok_w0 = Int32(0)
        tok_w1 = Int32(0)
        tok_w2 = Int32(0)
        tok_w3 = Int32(0)
        tok_sf = Int32(0)
        if row0 < my_valid_rows:
            tok_w0 = (
                (
                    (
                        token_map[my_stage_row_base + row0].to(Int32)
                        // Int32(self.num_topk)
                    )
                    * words_per_token
                    + vec_words
                )
                << Int32(1)
            ) | Int32(1)
        if row1 < my_valid_rows:
            tok_w1 = (
                (
                    (
                        token_map[my_stage_row_base + row1].to(Int32)
                        // Int32(self.num_topk)
                    )
                    * words_per_token
                    + vec_words
                )
                << Int32(1)
            ) | Int32(1)
        if row2 < my_valid_rows:
            tok_w2 = (
                (
                    (
                        token_map[my_stage_row_base + row2].to(Int32)
                        // Int32(self.num_topk)
                    )
                    * words_per_token
                    + vec_words
                )
                << Int32(1)
            ) | Int32(1)
        if row3 < my_valid_rows:
            tok_w3 = (
                (
                    (
                        token_map[my_stage_row_base + row3].to(Int32)
                        // Int32(self.num_topk)
                    )
                    * words_per_token
                    + vec_words
                )
                << Int32(1)
            ) | Int32(1)
        if h_tid < my_valid_rows:
            tok_sf = (
                (
                    (
                        token_map[my_stage_row_base + h_tid].to(Int32)
                        // Int32(self.num_topk)
                    )
                    * input_k128_tiles
                    * Int32(4)
                )
                << Int32(1)
            ) | Int32(1)

        my_sfb_word_base = Int64(0)
        if h_tid < Int32(32):
            if cutlass.const_expr(self.csf_inline):
                sec_id = Int32(1) - p_half
                base_grp = sec_id * Int32(
                    self.csf_reader.plane.storage.groups
                ) + output_tile * Int32(self.csf_reader.plane.storage.column_groups)
                my_sfb_word_base = (
                    (Int64(output_tile) << Int64(48))
                    | (Int64(expert_idx) << Int64(32))
                    | Int64(base_grp)
                )
            else:
                sfb_tile = output_tile + intermediate_tiles
                if p_half != Int32(0):
                    sfb_tile = output_tile
                my_sfb_word_base = Int64(
                    (expert_idx * packed_w13_tiles + (sfb_tile >> Int32(1)))
                    * input_k128_tiles
                    * Int32(256)
                    + (sfb_tile & Int32(1)) * Int32(128)
                    + (h_tid << Int32(2))
                )

        # Dispatch rate_code ONCE outside the 64-slice K-loop
        if cutlass.const_expr(self.per_expert_rates):
            if cutlass.const_expr(
                self.trellis_operands_per_symbol == 1 and self.trellis_symbol_bits == 5
            ):
                raise ValueError(
                    "coupled P8 prefill FC1 per-expert rates support only K2, p25, K3, "
                    "and K4 (rate codes 0..3); K5 requires a uniform-rate stream"
                )
            expert_u = cute.arch.make_warp_uniform(expert_idx)
            rate_code = cute.arch.make_warp_uniform(expert_rate[expert_u].to(Int32))
            my_stream_base = expert_base[(expert_u << Int32(1)) + p_half].to(Int64)
            if rate_code == Int32(0):
                my_b_tile_base = my_stream_base + Int64(output_tile * Int32(8)) * Int64(
                    16
                )
                tr_k16_stride = intermediate_tiles * Int32(128)
                self._producer_kloop_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    p_half,
                    h_tid,
                    lane,
                    c,
                    pair0,
                    pair1,
                    my_valid_rows,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                    0,
                    16,
                )
            elif rate_code == Int32(1):
                my_b_tile_base = my_stream_base + Int64(output_tile * Int32(8)) * Int64(
                    20
                )
                tr_k16_stride = intermediate_tiles * Int32(160)
                self._producer_kloop_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    p_half,
                    h_tid,
                    lane,
                    c,
                    pair0,
                    pair1,
                    my_valid_rows,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                    1,
                    20,
                )
            elif rate_code == Int32(2):
                my_b_tile_base = my_stream_base + Int64(output_tile * Int32(8)) * Int64(
                    24
                )
                tr_k16_stride = intermediate_tiles * Int32(192)
                self._producer_kloop_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    p_half,
                    h_tid,
                    lane,
                    c,
                    pair0,
                    pair1,
                    my_valid_rows,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                    2,
                    24,
                )
            else:
                my_b_tile_base = my_stream_base + Int64(output_tile * Int32(8)) * Int64(
                    32
                )
                tr_k16_stride = intermediate_tiles * Int32(256)
                self._producer_kloop_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    p_half,
                    h_tid,
                    lane,
                    c,
                    pair0,
                    pair1,
                    my_valid_rows,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                    3,
                    32,
                )
        else:
            tile_u32 = Int32(self.trellis_tile_u32)
            tr_k16_stride = intermediate_tiles * Int32(8) * tile_u32
            tr_eu = Int64(input_k128_tiles * Int32(8)) * Int64(tr_k16_stride)
            tr_half = Int64(0)
            if p_half != Int32(0):
                tr_half = Int64(w13_rp.shape[0]) >> Int64(1)
            my_b_tile_base = (
                Int64(expert_idx) * tr_eu
                + tr_half
                + Int64(output_tile * Int32(8)) * Int64(tile_u32)
            )
            if cutlass.const_expr(
                self.trellis_operands_per_symbol == 1 and self.trellis_bits in (2, 3, 4)
            ):
                rc_const = (
                    0
                    if self.trellis_bits == 2
                    else (2 if self.trellis_bits == 3 else 3)
                )
                self._producer_kloop_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    p_half,
                    h_tid,
                    lane,
                    c,
                    pair0,
                    pair1,
                    my_valid_rows,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                    rc_const,
                    self.trellis_tile_u32,
                )
            else:
                self._producer_kloop_generic(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    p_half,
                    h_tid,
                    lane,
                    pair0,
                    pair1,
                    my_valid_rows,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                )

        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        if input_k64_tiles >= Int32(1):
            _p8_bar_sync(3, 384)
            _p8_bar_sync(4, 384)
        _p8_bar_arrive(6, 384)

    @cute.jit
    def _stage_asfa_slice_m64(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        smem_base: Int32,
        ptid: Int32,
        p_proj: Int32,
        proj_tid: Int32,
        valid0: Int32,
        tok_w0: Int32,
        tok_w1: Int32,
        tok_w2: Int32,
        tok_w3: Int32,
        tok_sf: Int32,
        a_smem0: Int32,
        a_smem1: Int32,
        a_smem2: Int32,
        a_smem3: Int32,
        my_sfb_word_base: Int64,
        k64_slice: Int32,
        stage: Int32,
        csf_bounds=None,
        csf_vo=None,
        csf_base_word=None,
        csf_sec=None,
        csf_row_group=None,
    ):
        a_stage_base = smem_base + Int32(self.coop_stage_start) + (stage << Int32(13))
        if ptid < Int32(64) and valid0 > Int32(0):
            k_word_off = k64_slice << Int32(4)
            is_v0 = tok_w0 & Int32(1)
            src0 = (tok_w0 >> Int32(1)) + k_word_off
            cp_async4_shared_global_zfill(
                a_stage_base + a_smem0,
                get_ptr_as_int64(packed_a_u32, src0),
                is_v0,
            )
            if valid0 > Int32(16):
                is_v1 = tok_w1 & Int32(1)
                src1 = (tok_w1 >> Int32(1)) + k_word_off
                cp_async4_shared_global_zfill(
                    a_stage_base + a_smem1,
                    get_ptr_as_int64(packed_a_u32, src1),
                    is_v1,
                )
            if valid0 > Int32(32):
                is_v2 = tok_w2 & Int32(1)
                src2 = (tok_w2 >> Int32(1)) + k_word_off
                cp_async4_shared_global_zfill(
                    a_stage_base + a_smem2,
                    get_ptr_as_int64(packed_a_u32, src2),
                    is_v2,
                )
            if valid0 > Int32(48):
                is_v3 = tok_w3 & Int32(1)
                src3 = (tok_w3 >> Int32(1)) + k_word_off
                cp_async4_shared_global_zfill(
                    a_stage_base + a_smem3,
                    get_ptr_as_int64(packed_a_u32, src3),
                    is_v3,
                )

        if (k64_slice & Int32(1)) == Int32(0):
            k128_idx = k64_slice >> Int32(1)
            sf_base = (
                smem_base
                + Int32(self.coop_sf_start)
                + (k128_idx & Int32(1)) * Int32(self.coop_sf_bytes)
            )
            if ptid < Int32(64) and valid0 > Int32(0):
                is_vsf = tok_sf & Int32(1)
                sf_off = (tok_sf >> Int32(1)) + (k128_idx << Int32(2))
                cp_async_u32_shared_global_zfill(
                    sf_base + (ptid << Int32(2)),
                    get_ptr_as_int64(scale_storage, sf_off),
                    is_vsf,
                )
            if proj_tid < Int32(32):
                if cutlass.const_expr(self.csf_inline):
                    sfb_dst = (
                        sf_base
                        + Int32(self.coop_gate_sfb_offset)
                        + (p_proj << Int32(9))
                    )
                    csf_expert = ((my_sfb_word_base >> Int64(32)) & Int64(0xFFFF)).to(
                        Int32
                    )
                    csf_group = (my_sfb_word_base & Int64(0xFFFFFFFF)).to(
                        Int32
                    ) + k128_idx
                    cached_bounds = None
                    if cutlass.const_expr(csf_bounds is not None):
                        bf, be = Uint32(0), Uint32(0)
                        k128_lane = k128_idx & Int32(31)
                        k128_chunk = k128_idx >> Int32(5)
                        for chunk in cutlass.range_constexpr(
                            cute.size(csf_bounds, mode=[0])
                        ):
                            sf = cute.arch.shuffle_sync(csf_bounds[chunk, 0], k128_lane)
                            se = cute.arch.shuffle_sync(csf_bounds[chunk, 1], k128_lane)
                            if k128_chunk == Int32(chunk):
                                bf, be = sf, se
                        cached_bounds = (bf, be)
                    coords = (
                        (csf_sec, csf_row_group, k128_idx)
                        if cutlass.const_expr(
                            csf_sec is not None and csf_row_group is not None
                        )
                        else None
                    )
                    self.csf_reader.stage_compressed(
                        w13_sfb_rp.iterator,
                        csf_expert,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            sfb_dst,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        proj_tid,
                        bounds=cached_bounds,
                        value_offset=csf_vo,
                        base_word=csf_base_word,
                        coordinates=coords,
                    )
                else:
                    sfb_k_off = Int64(k128_idx << Int32(8))
                    sfb_dst = (
                        sf_base
                        + Int32(self.coop_gate_sfb_offset)
                        + (p_proj << Int32(9))
                        + (proj_tid << Int32(4))
                    )
                    cp_async4_shared_global(
                        sfb_dst,
                        get_ptr_as_int64(w13_sfb_rp, my_sfb_word_base + sfb_k_off),
                    )

    @cute.jit
    def _producer_kloop_m64_fixed_rate(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        smem_base: Int32,
        ptid: Int32,
        p_proj: Int32,
        proj_tid: Int32,
        lane: Int32,
        c: Int32,
        pair0: Int32,
        pair1: Int32,
        valid0: Int32,
        tok_w0: Int32,
        tok_w1: Int32,
        tok_w2: Int32,
        tok_w3: Int32,
        tok_sf: Int32,
        a_smem0: Int32,
        a_smem1: Int32,
        a_smem2: Int32,
        a_smem3: Int32,
        my_b_tile_base: Int64,
        tr_k16_stride: Int32,
        my_sfb_word_base: Int64,
        input_k64_tiles: Int32,
        rate_code_const: cutlass.Constexpr[int],
        tile_u32_const: cutlass.Constexpr[int],
    ):
        ia, ib, s2, s2_b, from_hi = w4a8_trellis_lane_geom_fast_fixed_rate(
            lane, rate_code_const
        )
        own_off = Int32(0)
        send_off = Int32(8 * int(tile_u32_const))
        if c >= Int32(2):
            own_off = Int32(8 * int(tile_u32_const))
            send_off = Int32(0)
        b0 = pair0 * Int32(int(tile_u32_const))
        b1 = pair1 * Int32(int(tile_u32_const))
        b0_own = b0 + own_off
        b0_snd = b0 + send_off
        b1_own = b1 + own_off
        b1_snd = b1 + send_off
        lane16 = lane << Int32(4)
        my_dec_off = p_proj << Int32(12)
        dec_p0 = my_dec_off + (pair0 << Int32(9)) + lane16
        dec_p1 = my_dec_off + (pair1 << Int32(9)) + lane16

        raw_b0_base = smem_base + Int32(self.coop_raw_b_start)
        raw_b1_base = raw_b0_base + Int32(self.coop_b_stage_bytes)
        my_raw_b0 = raw_b0_base + p_proj * Int32(self.coop_b_proj_bytes)
        my_raw_b1 = raw_b1_base + p_proj * Int32(self.coop_b_proj_bytes)

        csf_bounds = None
        csf_vo = None
        csf_base_word = None
        csf_sec = None
        csf_row_group = None
        if cutlass.const_expr(self.csf_inline):
            csf_expert = ((my_sfb_word_base >> Int64(32)) & Int64(0xFFFF)).to(Int32)
            csf_row_group = (my_sfb_word_base >> Int64(48)).to(Int32)
            csf_sec = Int32(1) - p_proj
            csf_src_exp = csf_expert * Int32(self.csf_reader.plane.sections) + csf_sec
            csf_n_chunks = (self.csf_reader.plane.storage.column_groups + 31) // 32
            csf_bounds = cute.make_rmem_tensor(
                cute.make_layout((csf_n_chunks, 2)), Uint32
            )
            csf_vo = Int64(0)
            csf_base_word = Uint32(0)
            if proj_tid < Int32(32):
                csf_vo = self.csf_reader.plane.group_value_offset(
                    w13_sfb_rp.iterator, coherent=self.csf_reader.coherent
                )
                csf_base_word = self.csf_reader.prefetch_row_bases(
                    w13_sfb_rp.iterator, csf_src_exp, csf_row_group, proj_tid
                )
                csf_storage_u8 = cute.recast_ptr(
                    w13_sfb_rp.iterator, dtype=cutlass.Uint8
                )
                for chunk in cutlass.range_constexpr(csf_n_chunks):
                    col = proj_tid + Int32(chunk * 32)
                    if col < Int32(self.csf_reader.plane.storage.column_groups):
                        grp = (
                            csf_row_group
                            * Int32(self.csf_reader.plane.storage.column_groups)
                            + col
                        )
                        bf, be = self.csf_reader.plane.group_record_bounds(
                            csf_storage_u8,
                            csf_src_exp,
                            grp,
                            coherent=self.csf_reader.coherent,
                        )
                        csf_bounds[chunk, 0] = bf
                        csf_bounds[chunk, 1] = be

        self._stage_asfa_slice_m64(
            packed_a_u32,
            scale_storage,
            w13_sfb_rp,
            smem_base,
            ptid,
            p_proj,
            proj_tid,
            valid0,
            tok_w0,
            tok_w1,
            tok_w2,
            tok_w3,
            tok_sf,
            a_smem0,
            a_smem1,
            a_smem2,
            a_smem3,
            my_sfb_word_base,
            Int32(0),
            Int32(0),
            csf_bounds,
            csf_vo,
            csf_base_word,
            csf_sec,
            csf_row_group,
        )
        w4a8_stage_trellis_b_tile_fixed_rate(
            w13_rp,
            my_raw_b0,
            my_b_tile_base,
            tr_k16_stride,
            tile_u32_const,
            proj_tid,
            128,
            2,
        )
        cute.arch.cp_async_commit_group()

        if input_k64_tiles > Int32(1):
            self._stage_asfa_slice_m64(
                packed_a_u32,
                scale_storage,
                w13_sfb_rp,
                smem_base,
                ptid,
                p_proj,
                proj_tid,
                valid0,
                tok_w0,
                tok_w1,
                tok_w2,
                tok_w3,
                tok_sf,
                a_smem0,
                a_smem1,
                a_smem2,
                a_smem3,
                my_sfb_word_base,
                Int32(1),
                Int32(1),
                csf_bounds,
                csf_vo,
                csf_base_word,
                csf_sec,
                csf_row_group,
            )
        w4a8_stage_trellis_b_tile_fixed_rate(
            w13_rp,
            my_raw_b1,
            my_b_tile_base + Int64(2) * Int64(tr_k16_stride),
            tr_k16_stride,
            tile_u32_const,
            proj_tid,
            128,
            2,
        )
        cute.arch.cp_async_commit_group()

        k64_slice = Int32(0)
        while k64_slice < input_k64_tiles:
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            if p_proj == Int32(0):
                _p8_bar_sync(5, 128)
            else:
                _p8_bar_sync(8, 128)
            if cutlass.const_expr(self.csf_inline):
                if (k64_slice & Int32(1)) == Int32(0) and proj_tid < Int32(32):
                    k128_cur = k64_slice >> Int32(1)
                    sfb_dst = (
                        smem_base
                        + Int32(self.coop_sf_start)
                        + (k128_cur & Int32(1)) * Int32(self.coop_sf_bytes)
                        + Int32(self.coop_gate_sfb_offset)
                        + (p_proj << Int32(9))
                    )
                    csf_group = (my_sfb_word_base & Int64(0xFFFFFFFF)).to(
                        Int32
                    ) + k128_cur
                    self.csf_reader.expand_compressed(
                        w13_sfb_rp.iterator,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            sfb_dst,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        proj_tid,
                        value_offset=csf_vo,
                        base_word=csf_base_word,
                    )

            dec0 = smem_base + Int32(self.coop_dec_b_start)
            if cutlass.const_expr(
                bool(self.per_expert_rates)
                and (
                    str(self.trellis_alphabet) == "e2m1"
                    or (
                        str(self.trellis_alphabet) == "hybrid"
                        and int(rate_code_const) != 3
                    )
                )
            ):
                pa0, pb0, pc0, pd0 = w4a8_trellis_prefetch_pair_u32(
                    my_raw_b0, b0_own, b0_snd, ia, ib
                )
                pa1, pb1, pc1, pd1 = w4a8_trellis_prefetch_pair_u32(
                    my_raw_b0, b1_own, b1_snd, ia, ib
                )
                d0_p0, d0_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    pa0, pb0, pc0, pd0, lane, s2, s2_b, from_hi, rate_code_const
                )
                d1_p0, d1_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    pa1, pb1, pc1, pd1, lane, s2, s2_b, from_hi, rate_code_const
                )
                if k64_slice >= Int32(1):
                    _p8_bar_sync(3, 384)
                _p8_st_shared_v2_u32(dec0 + dec_p0, d0_p0, d0_p1)
                _p8_st_shared_v2_u32(dec0 + dec_p1, d1_p0, d1_p1)
            else:
                if k64_slice >= Int32(1):
                    _p8_bar_sync(3, 384)
                pa0, pb0, pc0, pd0 = w4a8_trellis_prefetch_pair_u32(
                    my_raw_b0, b0_own, b0_snd, ia, ib
                )
                pa1, pb1, pc1, pd1 = w4a8_trellis_prefetch_pair_u32(
                    my_raw_b0, b1_own, b1_snd, ia, ib
                )
                d0_0, d0_1, d0_2, d0_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    pa0,
                    pb0,
                    pc0,
                    pd0,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(dec0 + dec_p0, d0_0, d0_1, d0_2, d0_3)
                d1_0, d1_1, d1_2, d1_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    pa1,
                    pb1,
                    pc1,
                    pd1,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(dec0 + dec_p1, d1_0, d1_1, d1_2, d1_3)
            _p8_bar_arrive(1, 384)

            if k64_slice >= Int32(1):
                _p8_bar_sync(4, 384)
            else:
                if p_proj == Int32(0):
                    _p8_bar_sync(5, 128)
                else:
                    _p8_bar_sync(8, 128)

            next_slice = k64_slice + Int32(1)
            if next_slice < input_k64_tiles:
                if k64_slice >= Int32(1):
                    self._stage_asfa_slice_m64(
                        packed_a_u32,
                        scale_storage,
                        w13_sfb_rp,
                        smem_base,
                        ptid,
                        p_proj,
                        proj_tid,
                        valid0,
                        tok_w0,
                        tok_w1,
                        tok_w2,
                        tok_w3,
                        tok_sf,
                        a_smem0,
                        a_smem1,
                        a_smem2,
                        a_smem3,
                        my_sfb_word_base,
                        next_slice,
                        next_slice & Int32(1),
                        csf_bounds,
                        csf_vo,
                        csf_base_word,
                        csf_sec,
                        csf_row_group,
                    )
                w4a8_stage_trellis_b_tile_fixed_rate(
                    w13_rp,
                    my_raw_b0,
                    my_b_tile_base
                    + Int64(next_slice << Int32(2)) * Int64(tr_k16_stride),
                    tr_k16_stride,
                    tile_u32_const,
                    proj_tid,
                    128,
                    2,
                )
            cute.arch.cp_async_commit_group()

            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            if p_proj == Int32(0):
                _p8_bar_sync(5, 128)
            else:
                _p8_bar_sync(8, 128)

            pa0, pb0, pc0, pd0 = w4a8_trellis_prefetch_pair_u32(
                my_raw_b1, b0_own, b0_snd, ia, ib
            )
            pa1, pb1, pc1, pd1 = w4a8_trellis_prefetch_pair_u32(
                my_raw_b1, b1_own, b1_snd, ia, ib
            )
            dec1 = smem_base + Int32(self.coop_dec_b_start + self.coop_dec_b_slot_bytes)
            if cutlass.const_expr(
                bool(self.per_expert_rates)
                and (
                    str(self.trellis_alphabet) == "e2m1"
                    or (
                        str(self.trellis_alphabet) == "hybrid"
                        and int(rate_code_const) != 3
                    )
                )
            ):
                d0_p0, d0_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    pa0, pb0, pc0, pd0, lane, s2, s2_b, from_hi, rate_code_const
                )
                _p8_st_shared_v2_u32(dec1 + dec_p0, d0_p0, d0_p1)
                d1_p0, d1_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    pa1, pb1, pc1, pd1, lane, s2, s2_b, from_hi, rate_code_const
                )
                _p8_st_shared_v2_u32(dec1 + dec_p1, d1_p0, d1_p1)
            else:
                d0_0, d0_1, d0_2, d0_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    pa0,
                    pb0,
                    pc0,
                    pd0,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(dec1 + dec_p0, d0_0, d0_1, d0_2, d0_3)
                d1_0, d1_1, d1_2, d1_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    pa1,
                    pb1,
                    pc1,
                    pd1,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_st_shared_v4_u32(dec1 + dec_p1, d1_0, d1_1, d1_2, d1_3)
            _p8_bar_arrive(2, 384)

            if p_proj == Int32(0):
                _p8_bar_sync(5, 128)
            else:
                _p8_bar_sync(8, 128)
            if next_slice < input_k64_tiles:
                w4a8_stage_trellis_b_tile_fixed_rate(
                    w13_rp,
                    my_raw_b1,
                    my_b_tile_base
                    + Int64((next_slice << Int32(2)) + Int32(2)) * Int64(tr_k16_stride),
                    tr_k16_stride,
                    tile_u32_const,
                    proj_tid,
                    128,
                    2,
                )
            cute.arch.cp_async_commit_group()

            k64_slice += Int32(1)

    @cute.jit
    def _producer_kloop_m64_generic(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        smem_base: Int32,
        ptid: Int32,
        p_proj: Int32,
        proj_tid: Int32,
        lane: Int32,
        pair0: Int32,
        pair1: Int32,
        valid0: Int32,
        tok_w0: Int32,
        tok_w1: Int32,
        tok_w2: Int32,
        tok_w3: Int32,
        tok_sf: Int32,
        a_smem0: Int32,
        a_smem1: Int32,
        a_smem2: Int32,
        a_smem3: Int32,
        my_b_tile_base: Int64,
        tr_k16_stride: Int32,
        my_sfb_word_base: Int64,
        input_k64_tiles: Int32,
    ):
        if cutlass.const_expr(self.trellis_operands_per_symbol == 2):
            ia, ib, s2 = trellis128_pair_lane_geom(lane, 0, 4)
        else:
            ia, ib, s2 = _w4a8_trellis_lane_geom(lane, self.trellis_bits)
        tile_u32 = self.trellis_tile_u32
        b0 = pair0 * Int32(tile_u32)
        b1 = pair1 * Int32(tile_u32)
        lane16 = lane << Int32(4)
        my_dec_off = p_proj << Int32(12)
        dec_p0 = my_dec_off + (pair0 << Int32(9)) + lane16
        dec_p1 = my_dec_off + (pair1 << Int32(9)) + lane16

        raw_b0_base = smem_base + Int32(self.coop_raw_b_start)
        raw_b1_base = raw_b0_base + Int32(self.coop_b_stage_bytes)
        my_raw_b0 = raw_b0_base + p_proj * Int32(self.coop_b_proj_bytes)
        my_raw_b1 = raw_b1_base + p_proj * Int32(self.coop_b_proj_bytes)

        self._stage_asfa_slice_m64(
            packed_a_u32,
            scale_storage,
            w13_sfb_rp,
            smem_base,
            ptid,
            p_proj,
            proj_tid,
            valid0,
            tok_w0,
            tok_w1,
            tok_w2,
            tok_w3,
            tok_sf,
            a_smem0,
            a_smem1,
            a_smem2,
            a_smem3,
            my_sfb_word_base,
            Int32(0),
            Int32(0),
        )
        if proj_tid < Int32(64):
            _w4a8_stage_trellis_b_tile_rate(
                w13_rp,
                my_raw_b0,
                my_b_tile_base,
                tr_k16_stride,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                proj_tid,
                64,
                2,
            )
        cute.arch.cp_async_commit_group()

        if input_k64_tiles > Int32(1):
            self._stage_asfa_slice_m64(
                packed_a_u32,
                scale_storage,
                w13_sfb_rp,
                smem_base,
                ptid,
                p_proj,
                proj_tid,
                valid0,
                tok_w0,
                tok_w1,
                tok_w2,
                tok_w3,
                tok_sf,
                a_smem0,
                a_smem1,
                a_smem2,
                a_smem3,
                my_sfb_word_base,
                Int32(1),
                Int32(1),
            )
        if proj_tid < Int32(64):
            _w4a8_stage_trellis_b_tile_rate(
                w13_rp,
                my_raw_b1,
                my_b_tile_base + Int64(2) * Int64(tr_k16_stride),
                tr_k16_stride,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                proj_tid,
                64,
                2,
            )
        cute.arch.cp_async_commit_group()

        k64_slice = Int32(0)
        while k64_slice < input_k64_tiles:
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_bar_sync(5, 256)
            if cutlass.const_expr(self.csf_inline):
                if (k64_slice & Int32(1)) == Int32(0) and proj_tid < Int32(32):
                    k128_cur = k64_slice >> Int32(1)
                    sfb_dst = (
                        smem_base
                        + Int32(self.coop_sf_start)
                        + (k128_cur & Int32(1)) * Int32(self.coop_sf_bytes)
                        + Int32(self.coop_gate_sfb_offset)
                        + (p_proj << Int32(9))
                    )
                    csf_group = (my_sfb_word_base & Int64(0xFFFFFFFF)).to(
                        Int32
                    ) + k128_cur
                    self.csf_reader.expand_compressed(
                        w13_sfb_rp.iterator,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            sfb_dst,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        proj_tid,
                    )
            if k64_slice >= Int32(1):
                _p8_bar_sync(3, 384)

            dec0 = smem_base + Int32(self.coop_dec_b_start)
            d0_0, d0_1, d0_2, d0_3 = w4a8_trellis_pair_words_rate_dispatch(
                my_raw_b0,
                lane,
                b0,
                b0 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec0 + dec_p0, d0_0, d0_1, d0_2, d0_3)
            d1_0, d1_1, d1_2, d1_3 = w4a8_trellis_pair_words_rate_dispatch(
                my_raw_b0,
                lane,
                b1,
                b1 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec0 + dec_p1, d1_0, d1_1, d1_2, d1_3)
            _p8_bar_arrive(1, 384)

            if k64_slice >= Int32(1):
                _p8_bar_sync(4, 384)
            _p8_bar_sync(5, 256)
            next_slice = k64_slice + Int32(1)
            if next_slice < input_k64_tiles:
                if k64_slice >= Int32(1):
                    self._stage_asfa_slice_m64(
                        packed_a_u32,
                        scale_storage,
                        w13_sfb_rp,
                        smem_base,
                        ptid,
                        p_proj,
                        proj_tid,
                        valid0,
                        tok_w0,
                        tok_w1,
                        tok_w2,
                        tok_w3,
                        tok_sf,
                        a_smem0,
                        a_smem1,
                        a_smem2,
                        a_smem3,
                        my_sfb_word_base,
                        next_slice,
                        next_slice & Int32(1),
                    )
                if proj_tid < Int32(64):
                    _w4a8_stage_trellis_b_tile_rate(
                        w13_rp,
                        my_raw_b0,
                        my_b_tile_base
                        + Int64(next_slice << Int32(2)) * Int64(tr_k16_stride),
                        tr_k16_stride,
                        self.trellis_symbol_bits,
                        self.trellis_operands_per_symbol,
                        proj_tid,
                        64,
                        2,
                    )
            cute.arch.cp_async_commit_group()

            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_bar_sync(5, 256)
            dec1 = smem_base + Int32(self.coop_dec_b_start + self.coop_dec_b_slot_bytes)
            d0_0, d0_1, d0_2, d0_3 = w4a8_trellis_pair_words_rate_dispatch(
                my_raw_b1,
                lane,
                b0,
                b0 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec1 + dec_p0, d0_0, d0_1, d0_2, d0_3)
            d1_0, d1_1, d1_2, d1_3 = w4a8_trellis_pair_words_rate_dispatch(
                my_raw_b1,
                lane,
                b1,
                b1 + Int32(8 * tile_u32),
                ia,
                ib,
                s2,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                alphabet=self.trellis_alphabet,
            )
            _p8_st_shared_v4_u32(dec1 + dec_p1, d1_0, d1_1, d1_2, d1_3)
            _p8_bar_arrive(2, 384)

            _p8_bar_sync(5, 256)
            if next_slice < input_k64_tiles and proj_tid < Int32(64):
                _w4a8_stage_trellis_b_tile_rate(
                    w13_rp,
                    my_raw_b1,
                    my_b_tile_base
                    + Int64((next_slice << Int32(2)) + Int32(2)) * Int64(tr_k16_stride),
                    tr_k16_stride,
                    self.trellis_symbol_bits,
                    self.trellis_operands_per_symbol,
                    proj_tid,
                    64,
                    2,
                )
            cute.arch.cp_async_commit_group()

            k64_slice += Int32(1)

    @cute.jit
    def _producer_run_fc1_m64(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        token_map: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
    ):
        z = _p8_licm_fence_i32(Int32(0))
        meta_base = smem_base + Int32(self.coop_task_meta_offset) + z
        tile0 = Int32(ld_shared_u32(meta_base))
        expert_idx = Int32(ld_shared_u32(meta_base + Int32(8)))
        output_tile = Int32(ld_shared_u32(meta_base + Int32(12)))
        valid0 = Int32(ld_shared_u32(meta_base + Int32(16)))

        ptid = tid - Int32(128)
        p_warp = warp_idx - Int32(4)
        p_proj = p_warp >> Int32(2)
        sub_warp = p_warp & Int32(3)
        proj_tid = ptid & Int32(127)
        lane = tid & Int32(31)
        c = lane & Int32(3)
        pair0 = sub_warp << Int32(1)
        pair1 = pair0 + Int32(1)
        input_k64_tiles = input_k128_tiles << Int32(1)

        my_stage_row_base = tile0 * Int32(64)
        words_per_token = input_k128_tiles * Int32(32)

        a_smem0 = Int32(0)
        a_smem1 = Int32(0)
        a_smem2 = Int32(0)
        a_smem3 = Int32(0)
        tok_w0 = Int32(0)
        tok_w1 = Int32(0)
        tok_w2 = Int32(0)
        tok_w3 = Int32(0)
        tok_sf = Int32(0)
        if ptid < Int32(64):
            vec = ptid & Int32(3)
            base_row = ptid >> Int32(2)
            vec_words = vec << Int32(2)
            row0 = base_row
            row1 = base_row + Int32(16)
            row2 = base_row + Int32(32)
            row3 = base_row + Int32(48)
            a_smem0 = (row0 << Int32(6)) + ((vec ^ (row0 & Int32(3))) << Int32(4))
            a_smem1 = (row1 << Int32(6)) + ((vec ^ (row1 & Int32(3))) << Int32(4))
            a_smem2 = (row2 << Int32(6)) + ((vec ^ (row2 & Int32(3))) << Int32(4))
            a_smem3 = (row3 << Int32(6)) + ((vec ^ (row3 & Int32(3))) << Int32(4))
            if row0 < valid0:
                tok_w0 = (
                    (
                        (
                            token_map[my_stage_row_base + row0].to(Int32)
                            // Int32(self.num_topk)
                        )
                        * words_per_token
                        + vec_words
                    )
                    << Int32(1)
                ) | Int32(1)
            if row1 < valid0:
                tok_w1 = (
                    (
                        (
                            token_map[my_stage_row_base + row1].to(Int32)
                            // Int32(self.num_topk)
                        )
                        * words_per_token
                        + vec_words
                    )
                    << Int32(1)
                ) | Int32(1)
            if row2 < valid0:
                tok_w2 = (
                    (
                        (
                            token_map[my_stage_row_base + row2].to(Int32)
                            // Int32(self.num_topk)
                        )
                        * words_per_token
                        + vec_words
                    )
                    << Int32(1)
                ) | Int32(1)
            if row3 < valid0:
                tok_w3 = (
                    (
                        (
                            token_map[my_stage_row_base + row3].to(Int32)
                            // Int32(self.num_topk)
                        )
                        * words_per_token
                        + vec_words
                    )
                    << Int32(1)
                ) | Int32(1)
            if ptid < valid0:
                tok_sf = (
                    (
                        (
                            token_map[my_stage_row_base + ptid].to(Int32)
                            // Int32(self.num_topk)
                        )
                        * input_k128_tiles
                        * Int32(4)
                    )
                    << Int32(1)
                ) | Int32(1)

        my_sfb_word_base = Int64(0)
        if proj_tid < Int32(32):
            if cutlass.const_expr(self.csf_inline):
                sec_id = Int32(1) - p_proj
                base_grp = sec_id * Int32(
                    self.csf_reader.plane.storage.groups
                ) + output_tile * Int32(self.csf_reader.plane.storage.column_groups)
                my_sfb_word_base = (
                    (Int64(output_tile) << Int64(48))
                    | (Int64(expert_idx) << Int64(32))
                    | Int64(base_grp)
                )
            else:
                sfb_tile = output_tile + intermediate_tiles
                if p_proj != Int32(0):
                    sfb_tile = output_tile
                my_sfb_word_base = Int64(
                    (expert_idx * packed_w13_tiles + (sfb_tile >> Int32(1)))
                    * input_k128_tiles
                    * Int32(256)
                    + (sfb_tile & Int32(1)) * Int32(128)
                    + (proj_tid << Int32(2))
                )

        if cutlass.const_expr(self.per_expert_rates):
            if cutlass.const_expr(
                self.trellis_operands_per_symbol == 1 and self.trellis_symbol_bits == 5
            ):
                raise ValueError(
                    "coupled P8 prefill FC1 per-expert rates support only K2, p25, K3, "
                    "and K4 (rate codes 0..3); K5 requires a uniform-rate stream"
                )
            expert_u = cute.arch.make_warp_uniform(expert_idx)
            rate_code = cute.arch.make_warp_uniform(expert_rate[expert_u].to(Int32))
            my_stream_base = expert_base[(expert_u << Int32(1)) + p_proj].to(Int64)
            if rate_code == Int32(0):
                my_b_tile_base = my_stream_base + Int64(output_tile * Int32(8)) * Int64(
                    16
                )
                tr_k16_stride = intermediate_tiles * Int32(128)
                self._producer_kloop_m64_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    ptid,
                    p_proj,
                    proj_tid,
                    lane,
                    c,
                    pair0,
                    pair1,
                    valid0,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                    0,
                    16,
                )
            elif rate_code == Int32(1):
                my_b_tile_base = my_stream_base + Int64(output_tile * Int32(8)) * Int64(
                    20
                )
                tr_k16_stride = intermediate_tiles * Int32(160)
                self._producer_kloop_m64_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    ptid,
                    p_proj,
                    proj_tid,
                    lane,
                    c,
                    pair0,
                    pair1,
                    valid0,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                    1,
                    20,
                )
            elif rate_code == Int32(2):
                my_b_tile_base = my_stream_base + Int64(output_tile * Int32(8)) * Int64(
                    24
                )
                tr_k16_stride = intermediate_tiles * Int32(192)
                self._producer_kloop_m64_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    ptid,
                    p_proj,
                    proj_tid,
                    lane,
                    c,
                    pair0,
                    pair1,
                    valid0,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                    2,
                    24,
                )
            else:
                my_b_tile_base = my_stream_base + Int64(output_tile * Int32(8)) * Int64(
                    32
                )
                tr_k16_stride = intermediate_tiles * Int32(256)
                self._producer_kloop_m64_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    ptid,
                    p_proj,
                    proj_tid,
                    lane,
                    c,
                    pair0,
                    pair1,
                    valid0,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                    3,
                    32,
                )
        else:
            tile_u32 = Int32(self.trellis_tile_u32)
            tr_k16_stride = intermediate_tiles * Int32(8) * tile_u32
            tr_eu = Int64(input_k128_tiles * Int32(8)) * Int64(tr_k16_stride)
            tr_half = Int64(0)
            if p_proj != Int32(0):
                tr_half = Int64(w13_rp.shape[0]) >> Int64(1)
            my_b_tile_base = (
                Int64(expert_idx) * tr_eu
                + tr_half
                + Int64(output_tile * Int32(8)) * Int64(tile_u32)
            )
            if cutlass.const_expr(
                self.trellis_operands_per_symbol == 1 and self.trellis_bits in (2, 3, 4)
            ):
                rc_const = (
                    0
                    if self.trellis_bits == 2
                    else (2 if self.trellis_bits == 3 else 3)
                )
                self._producer_kloop_m64_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    ptid,
                    p_proj,
                    proj_tid,
                    lane,
                    c,
                    pair0,
                    pair1,
                    valid0,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                    rc_const,
                    self.trellis_tile_u32,
                )
            else:
                self._producer_kloop_m64_generic(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    smem_base,
                    ptid,
                    p_proj,
                    proj_tid,
                    lane,
                    pair0,
                    pair1,
                    valid0,
                    tok_w0,
                    tok_w1,
                    tok_w2,
                    tok_w3,
                    tok_sf,
                    a_smem0,
                    a_smem1,
                    a_smem2,
                    a_smem3,
                    my_b_tile_base,
                    tr_k16_stride,
                    my_sfb_word_base,
                    input_k64_tiles,
                )

        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        if input_k64_tiles >= Int32(1):
            _p8_bar_sync(3, 384)
            _p8_bar_sync(4, 384)
        _p8_bar_arrive(6, 384)

    @cute.jit
    def _mma_m16_nt(
        self,
        gate_acc,
        up_acc,
        a_lane_ptr: Int32,
        sfa_lane_ptr: Int32,
        scale_shift: Uint32,
        g_lo0: Uint32,
        g_lo1: Uint32,
        g_hi0: Uint32,
        g_hi1: Uint32,
        u_lo0: Uint32,
        u_lo1: Uint32,
        u_hi0: Uint32,
        u_hi1: Uint32,
        gsfb0: Uint32,
        gsfb1: Uint32,
        usfb0: Uint32,
        usfb1: Uint32,
        blk_const: cutlass.Constexpr[int],
        nt_base_const: cutlass.Constexpr[int],
        kb_const: cutlass.Constexpr[int],
        use_e2m1: cutlass.Constexpr[bool] = False,
    ):
        nt0 = int(nt_base_const)
        nt1 = int(nt_base_const) + 1
        blk = int(blk_const)
        asc = ld_shared_u32(sfa_lane_ptr + Int32(blk * 64)) >> scale_shift
        a_lo = a_lane_ptr + Int32(blk * 1024)
        a0, a2 = ld_shared_v2_u32(a_lo)
        a1, a3 = ld_shared_v2_u32(a_lo + Int32(512))

        mma_fn = (
            mxfp8_mma_m16n8k32_f32_e2m1
            if cutlass.const_expr(use_e2m1)
            else mxfp8_mma_m16n8k32_f32_e4m3
        )
        gf0 = gate_acc[blk][nt0]
        r0, r1, r2, r3 = mma_fn(
            gf0[0],
            gf0[1],
            gf0[2],
            gf0[3],
            a0,
            a1,
            a2,
            a3,
            g_lo0,
            g_lo1,
            asc,
            gsfb0,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        gf0[0], gf0[1], gf0[2], gf0[3] = r0, r1, r2, r3

        gf1 = gate_acc[blk][nt1]
        r0, r1, r2, r3 = mma_fn(
            gf1[0],
            gf1[1],
            gf1[2],
            gf1[3],
            a0,
            a1,
            a2,
            a3,
            g_hi0,
            g_hi1,
            asc,
            gsfb1,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        gf1[0], gf1[1], gf1[2], gf1[3] = r0, r1, r2, r3

        uf0 = up_acc[blk][nt0]
        r0, r1, r2, r3 = mma_fn(
            uf0[0],
            uf0[1],
            uf0[2],
            uf0[3],
            a0,
            a1,
            a2,
            a3,
            u_lo0,
            u_lo1,
            asc,
            usfb0,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        uf0[0], uf0[1], uf0[2], uf0[3] = r0, r1, r2, r3

        uf1 = up_acc[blk][nt1]
        r0, r1, r2, r3 = mma_fn(
            uf1[0],
            uf1[1],
            uf1[2],
            uf1[3],
            a0,
            a1,
            a2,
            a3,
            u_hi0,
            u_hi1,
            asc,
            usfb1,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        uf1[0], uf1[1], uf1[2], uf1[3] = r0, r1, r2, r3

    @cute.jit
    def _mma_m64_masked_nt(
        self,
        gate_acc,
        up_acc,
        a_lane_ptr: Int32,
        sfa_lane_ptr: Int32,
        scale_shift: Uint32,
        g_lo0: Uint32,
        g_lo1: Uint32,
        g_hi0: Uint32,
        g_hi1: Uint32,
        u_lo0: Uint32,
        u_lo1: Uint32,
        u_hi0: Uint32,
        u_hi1: Uint32,
        gsfb0: Uint32,
        gsfb1: Uint32,
        usfb0: Uint32,
        usfb1: Uint32,
        m_mask: Int32,
        nt_base_const: cutlass.Constexpr[int],
        kb_const: cutlass.Constexpr[int],
        use_e2m1: cutlass.Constexpr[bool] = False,
    ):
        self._mma_m16_nt(
            gate_acc,
            up_acc,
            a_lane_ptr,
            sfa_lane_ptr,
            scale_shift,
            g_lo0,
            g_lo1,
            g_hi0,
            g_hi1,
            u_lo0,
            u_lo1,
            u_hi0,
            u_hi1,
            gsfb0,
            gsfb1,
            usfb0,
            usfb1,
            0,
            nt_base_const,
            kb_const,
            use_e2m1,
        )
        if (m_mask & Int32(1)) != Int32(0):
            self._mma_m16_nt(
                gate_acc,
                up_acc,
                a_lane_ptr,
                sfa_lane_ptr,
                scale_shift,
                g_lo0,
                g_lo1,
                g_hi0,
                g_hi1,
                u_lo0,
                u_lo1,
                u_hi0,
                u_hi1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                1,
                nt_base_const,
                kb_const,
                use_e2m1,
            )
        if (m_mask & Int32(2)) != Int32(0):
            self._mma_m16_nt(
                gate_acc,
                up_acc,
                a_lane_ptr,
                sfa_lane_ptr,
                scale_shift,
                g_lo0,
                g_lo1,
                g_hi0,
                g_hi1,
                u_lo0,
                u_lo1,
                u_hi0,
                u_hi1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                2,
                nt_base_const,
                kb_const,
                use_e2m1,
            )
        if (m_mask & Int32(4)) != Int32(0):
            self._mma_m16_nt(
                gate_acc,
                up_acc,
                a_lane_ptr,
                sfa_lane_ptr,
                scale_shift,
                g_lo0,
                g_lo1,
                g_hi0,
                g_hi1,
                u_lo0,
                u_lo1,
                u_hi0,
                u_hi1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                3,
                nt_base_const,
                kb_const,
                use_e2m1,
            )

    @cute.jit
    def _consumer_kloop_fc1_m64(
        self,
        gate_acc,
        up_acc,
        smem_u: Int32,
        warp_u: Int32,
        m_mask: Int32,
        dec_b0_u: Int32,
        dec_b1_u: Int32,
        k64_end: Int32,
        use_e2m1: cutlass.Constexpr[bool],
    ):
        k64_slice = cute.arch.make_warp_uniform(Int32(0))
        while k64_slice < k64_end:
            stage_base = cute.arch.make_warp_uniform(
                smem_u
                + Int32(self.coop_stage_start)
                + ((k64_slice & Int32(1)) << Int32(13))
            )
            sf_base = cute.arch.make_warp_uniform(
                smem_u
                + Int32(self.coop_sf_start)
                + ((k64_slice >> Int32(1)) & Int32(1)) * Int32(self.coop_sf_bytes)
            )
            sfa_base_u = sf_base
            sfb_base_u = cute.arch.make_warp_uniform(
                sf_base + Int32(self.coop_gate_sfb_offset) + (warp_u << Int32(7))
            )
            scale_shift = cute.arch.make_warp_uniform(
                Uint32(k64_slice & Int32(1)) * Uint32(16)
            )

            _p8_bar_sync(1, 384)
            ln = _p8_laneid()
            sfb_ptr0 = sfb_base_u + (ln & Int32(28))
            dec_ptr0 = dec_b0_u + (ln << Int32(4))
            gsfb0 = ld_shared_u32(sfb_ptr0) >> scale_shift
            gsfb1 = ld_shared_u32(sfb_ptr0 + Int32(32)) >> scale_shift
            usfb0 = ld_shared_u32(sfb_ptr0 + Int32(512)) >> scale_shift
            usfb1 = ld_shared_u32(sfb_ptr0 + Int32(544)) >> scale_shift
            g0_0, g0_1, g1_0, g1_1 = _p8_ld_dec_b_pair(dec_ptr0, use_e2m1)
            u0_0, u0_1, u1_0, u1_1 = _p8_ld_dec_b_pair(dec_ptr0 + Int32(4096), use_e2m1)
            sfa_ptr0 = sfa_base_u + (ln & Int32(28)) + ((ln & Int32(1)) << Int32(5))
            u_phys0 = ((ln >> Int32(1)) & Int32(1)) ^ ((ln >> Int32(2)) & Int32(3))
            a_ptr0 = (
                stage_base
                + ((ln & Int32(28)) << Int32(4))
                + ((ln & Int32(1)) << Int32(3))
                + (u_phys0 << Int32(4))
            )
            self._mma_m64_masked_nt(
                gate_acc,
                up_acc,
                a_ptr0,
                sfa_ptr0,
                scale_shift,
                g0_0,
                g0_1,
                g1_0,
                g1_1,
                u0_0,
                u0_1,
                u1_0,
                u1_1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                m_mask,
                0,
                0,
                use_e2m1,
            )

            ln = _p8_laneid()
            sfb_ptr0 = sfb_base_u + (ln & Int32(28))
            dec_ptr0 = dec_b0_u + (ln << Int32(4))
            gsfb2 = ld_shared_u32(sfb_ptr0 + Int32(64)) >> scale_shift
            gsfb3 = ld_shared_u32(sfb_ptr0 + Int32(96)) >> scale_shift
            usfb2 = ld_shared_u32(sfb_ptr0 + Int32(576)) >> scale_shift
            usfb3 = ld_shared_u32(sfb_ptr0 + Int32(608)) >> scale_shift
            g2_0, g2_1, g3_0, g3_1 = _p8_ld_dec_b_pair(dec_ptr0 + Int32(512), use_e2m1)
            u2_0, u2_1, u3_0, u3_1 = _p8_ld_dec_b_pair(dec_ptr0 + Int32(4608), use_e2m1)
            sfa_ptr0 = sfa_base_u + (ln & Int32(28)) + ((ln & Int32(1)) << Int32(5))
            u_phys0 = ((ln >> Int32(1)) & Int32(1)) ^ ((ln >> Int32(2)) & Int32(3))
            a_ptr0 = (
                stage_base
                + ((ln & Int32(28)) << Int32(4))
                + ((ln & Int32(1)) << Int32(3))
                + (u_phys0 << Int32(4))
            )
            self._mma_m64_masked_nt(
                gate_acc,
                up_acc,
                a_ptr0,
                sfa_ptr0,
                scale_shift,
                g2_0,
                g2_1,
                g3_0,
                g3_1,
                u2_0,
                u2_1,
                u3_0,
                u3_1,
                gsfb2,
                gsfb3,
                usfb2,
                usfb3,
                m_mask,
                2,
                0,
                use_e2m1,
            )
            _p8_bar_arrive(3, 384)

            _p8_bar_sync(2, 384)
            ln = _p8_laneid()
            sfb_ptr1 = sfb_base_u + (ln & Int32(28))
            dec_ptr1 = dec_b1_u + (ln << Int32(4))
            gsfb0 = ld_shared_u32(sfb_ptr1) >> scale_shift
            gsfb1 = ld_shared_u32(sfb_ptr1 + Int32(32)) >> scale_shift
            usfb0 = ld_shared_u32(sfb_ptr1 + Int32(512)) >> scale_shift
            usfb1 = ld_shared_u32(sfb_ptr1 + Int32(544)) >> scale_shift
            g0_0, g0_1, g1_0, g1_1 = _p8_ld_dec_b_pair(dec_ptr1, use_e2m1)
            u0_0, u0_1, u1_0, u1_1 = _p8_ld_dec_b_pair(dec_ptr1 + Int32(4096), use_e2m1)
            sfa_ptr1 = sfa_base_u + (ln & Int32(28)) + ((ln & Int32(1)) << Int32(5))
            u_phys1 = (Int32(2) + ((ln >> Int32(1)) & Int32(1))) ^ (
                (ln >> Int32(2)) & Int32(3)
            )
            a_ptr1 = (
                stage_base
                + ((ln & Int32(28)) << Int32(4))
                + ((ln & Int32(1)) << Int32(3))
                + (u_phys1 << Int32(4))
            )
            self._mma_m64_masked_nt(
                gate_acc,
                up_acc,
                a_ptr1,
                sfa_ptr1,
                scale_shift,
                g0_0,
                g0_1,
                g1_0,
                g1_1,
                u0_0,
                u0_1,
                u1_0,
                u1_1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                m_mask,
                0,
                1,
                use_e2m1,
            )

            ln = _p8_laneid()
            sfb_ptr1 = sfb_base_u + (ln & Int32(28))
            dec_ptr1 = dec_b1_u + (ln << Int32(4))
            gsfb2 = ld_shared_u32(sfb_ptr1 + Int32(64)) >> scale_shift
            gsfb3 = ld_shared_u32(sfb_ptr1 + Int32(96)) >> scale_shift
            usfb2 = ld_shared_u32(sfb_ptr1 + Int32(576)) >> scale_shift
            usfb3 = ld_shared_u32(sfb_ptr1 + Int32(608)) >> scale_shift
            g2_0, g2_1, g3_0, g3_1 = _p8_ld_dec_b_pair(dec_ptr1 + Int32(512), use_e2m1)
            u2_0, u2_1, u3_0, u3_1 = _p8_ld_dec_b_pair(dec_ptr1 + Int32(4608), use_e2m1)
            sfa_ptr1 = sfa_base_u + (ln & Int32(28)) + ((ln & Int32(1)) << Int32(5))
            u_phys1 = (Int32(2) + ((ln >> Int32(1)) & Int32(1))) ^ (
                (ln >> Int32(2)) & Int32(3)
            )
            a_ptr1 = (
                stage_base
                + ((ln & Int32(28)) << Int32(4))
                + ((ln & Int32(1)) << Int32(3))
                + (u_phys1 << Int32(4))
            )
            self._mma_m64_masked_nt(
                gate_acc,
                up_acc,
                a_ptr1,
                sfa_ptr1,
                scale_shift,
                g2_0,
                g2_1,
                g3_0,
                g3_1,
                u2_0,
                u2_1,
                u3_0,
                u3_1,
                gsfb2,
                gsfb3,
                usfb2,
                usfb3,
                m_mask,
                2,
                1,
                use_e2m1,
            )
            _p8_bar_arrive(4, 384)

            k64_slice = cute.arch.make_warp_uniform(k64_slice + Int32(1))

    @cute.jit
    def _consumer_run_fc1_m64(
        self,
        smem_base: Int32,
        warp_idx: Int32,
        input_k64_tiles: Int32,
    ):
        gate_acc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(4)
        )
        up_acc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(4)
        )
        for blk in cutlass.range_constexpr(4):
            for nt in cutlass.range_constexpr(4):
                gate_acc[blk][nt].fill(0.0)
                up_acc[blk][nt].fill(0.0)

        smem_u = cute.arch.make_warp_uniform(smem_base)
        warp_u = cute.arch.make_warp_uniform(warp_idx)
        m_mask = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(smem_u + Int32(self.coop_task_meta_offset + 24)))
        )
        dec_b0_u = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_dec_b_start) + (warp_u << Int32(10))
        )
        dec_b1_u = cute.arch.make_warp_uniform(
            dec_b0_u + Int32(self.coop_dec_b_slot_bytes)
        )
        k64_end = cute.arch.make_warp_uniform(input_k64_tiles)
        if cutlass.const_expr(
            bool(self.per_expert_rates) and str(self.trellis_alphabet) == "e2m1"
        ):
            self._consumer_kloop_fc1_m64(
                gate_acc,
                up_acc,
                smem_u,
                warp_u,
                m_mask,
                dec_b0_u,
                dec_b1_u,
                k64_end,
                True,
            )
        elif cutlass.const_expr(
            bool(self.per_expert_rates) and str(self.trellis_alphabet) == "hybrid"
        ):
            is_e2m1 = cute.arch.make_warp_uniform(
                Int32(ld_shared_u32(smem_u + Int32(self.coop_task_meta_offset + 64)))
            )
            if is_e2m1 != Int32(0):
                self._consumer_kloop_fc1_m64(
                    gate_acc,
                    up_acc,
                    smem_u,
                    warp_u,
                    m_mask,
                    dec_b0_u,
                    dec_b1_u,
                    k64_end,
                    True,
                )
            else:
                self._consumer_kloop_fc1_m64(
                    gate_acc,
                    up_acc,
                    smem_u,
                    warp_u,
                    m_mask,
                    dec_b0_u,
                    dec_b1_u,
                    k64_end,
                    False,
                )
        else:
            self._consumer_kloop_fc1_m64(
                gate_acc,
                up_acc,
                smem_u,
                warp_u,
                m_mask,
                dec_b0_u,
                dec_b1_u,
                k64_end,
                False,
            )

        _p8_bar_sync(6, 384)
        z = _p8_licm_fence_i32(Int32(0))
        meta_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_task_meta_offset) + z
        )
        valid0 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(16)))
        )
        alpha_value = u32_as_f32(ld_shared_u32(meta_base + Int32(48)))
        epilogue_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_epi_offset)
        )
        up_epilogue_base = cute.arch.make_warp_uniform(epilogue_base + Int32(16384))
        ln_epi = _p8_laneid()
        q_epi = ln_epi >> Int32(2)
        col_base = warp_u * Int32(32) + ((ln_epi & Int32(3)) << Int32(1))

        for blk in cutlass.range_constexpr(4):
            if cutlass.const_expr(blk == 0):
                for nt in cutlass.range_constexpr(4):
                    col = col_base + Int32(nt * 8)
                    local_lo = q_epi
                    local_hi = local_lo + Int32(8)
                    gf = gate_acc[0][nt]
                    uf = up_acc[0][nt]
                    if local_lo < valid0:
                        off_lo = ((local_lo << Int32(7)) + col) << Int32(1)
                        st_shared_u32(
                            epilogue_base + off_lo,
                            _p8_pack_f32x2_to_half2(
                                alpha_value * gf[0], alpha_value * gf[1]
                            ),
                        )
                        st_shared_u32(
                            up_epilogue_base + off_lo,
                            _p8_pack_f32x2_to_half2(
                                alpha_value * uf[0], alpha_value * uf[1]
                            ),
                        )
                    if local_hi < valid0:
                        off_hi = ((local_hi << Int32(7)) + col) << Int32(1)
                        st_shared_u32(
                            epilogue_base + off_hi,
                            _p8_pack_f32x2_to_half2(
                                alpha_value * gf[2], alpha_value * gf[3]
                            ),
                        )
                        st_shared_u32(
                            up_epilogue_base + off_hi,
                            _p8_pack_f32x2_to_half2(
                                alpha_value * uf[2], alpha_value * uf[3]
                            ),
                        )
            else:
                if valid0 > Int32(blk * 16):
                    for nt in cutlass.range_constexpr(4):
                        col = col_base + Int32(nt * 8)
                        local_lo = Int32(blk * 16) + q_epi
                        local_hi = local_lo + Int32(8)
                        gf = gate_acc[blk][nt]
                        uf = up_acc[blk][nt]
                        if local_lo < valid0:
                            off_lo = ((local_lo << Int32(7)) + col) << Int32(1)
                            st_shared_u32(
                                epilogue_base + off_lo,
                                _p8_pack_f32x2_to_half2(
                                    alpha_value * gf[0], alpha_value * gf[1]
                                ),
                            )
                            st_shared_u32(
                                up_epilogue_base + off_lo,
                                _p8_pack_f32x2_to_half2(
                                    alpha_value * uf[0], alpha_value * uf[1]
                                ),
                            )
                        if local_hi < valid0:
                            off_hi = ((local_hi << Int32(7)) + col) << Int32(1)
                            st_shared_u32(
                                epilogue_base + off_hi,
                                _p8_pack_f32x2_to_half2(
                                    alpha_value * gf[2], alpha_value * gf[3]
                                ),
                            )
                            st_shared_u32(
                                up_epilogue_base + off_hi,
                                _p8_pack_f32x2_to_half2(
                                    alpha_value * uf[2], alpha_value * uf[3]
                                ),
                            )

    @cute.jit
    def _mma_m16(
        self,
        gate_acc,
        up_acc,
        a_lane_ptr: Int32,
        sfa_lane_ptr: Int32,
        scale_shift: Uint32,
        g_lo0: Uint32,
        g_lo1: Uint32,
        g_hi0: Uint32,
        g_hi1: Uint32,
        u_lo0: Uint32,
        u_lo1: Uint32,
        u_hi0: Uint32,
        u_hi1: Uint32,
        gsfb0: Uint32,
        gsfb1: Uint32,
        usfb0: Uint32,
        usfb1: Uint32,
        blk_const: cutlass.Constexpr[int],
        kb_const: cutlass.Constexpr[int],
        use_e2m1: cutlass.Constexpr[bool] = False,
    ):
        blk = int(blk_const)
        asc = ld_shared_u32(sfa_lane_ptr + Int32(blk * 64)) >> scale_shift
        a_lo = a_lane_ptr + Int32(blk * 1024)
        a0, a2 = ld_shared_v2_u32(a_lo)
        a1, a3 = ld_shared_v2_u32(a_lo + Int32(512))

        mma_fn = (
            mxfp8_mma_m16n8k32_f32_e2m1
            if cutlass.const_expr(use_e2m1)
            else mxfp8_mma_m16n8k32_f32_e4m3
        )
        gf0 = gate_acc[blk][0]
        g0, g1, g2, g3 = mma_fn(
            gf0[0],
            gf0[1],
            gf0[2],
            gf0[3],
            a0,
            a1,
            a2,
            a3,
            g_lo0,
            g_lo1,
            asc,
            gsfb0,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        gf0[0], gf0[1], gf0[2], gf0[3] = g0, g1, g2, g3

        gf1 = gate_acc[blk][1]
        g0, g1, g2, g3 = mma_fn(
            gf1[0],
            gf1[1],
            gf1[2],
            gf1[3],
            a0,
            a1,
            a2,
            a3,
            g_hi0,
            g_hi1,
            asc,
            gsfb1,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        gf1[0], gf1[1], gf1[2], gf1[3] = g0, g1, g2, g3

        uf0 = up_acc[blk][0]
        u0, u1, u2, u3 = mma_fn(
            uf0[0],
            uf0[1],
            uf0[2],
            uf0[3],
            a0,
            a1,
            a2,
            a3,
            u_lo0,
            u_lo1,
            asc,
            usfb0,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        uf0[0], uf0[1], uf0[2], uf0[3] = u0, u1, u2, u3

        uf1 = up_acc[blk][1]
        u0, u1, u2, u3 = mma_fn(
            uf1[0],
            uf1[1],
            uf1[2],
            uf1[3],
            a0,
            a1,
            a2,
            a3,
            u_hi0,
            u_hi1,
            asc,
            usfb1,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        uf1[0], uf1[1], uf1[2], uf1[3] = u0, u1, u2, u3

    @cute.jit
    def _mma_m32_pair(
        self,
        gate_acc,
        up_acc,
        a_lane_ptr: Int32,
        sfa_lane_ptr: Int32,
        scale_shift: Uint32,
        g_lo0: Uint32,
        g_lo1: Uint32,
        g_hi0: Uint32,
        g_hi1: Uint32,
        u_lo0: Uint32,
        u_lo1: Uint32,
        u_hi0: Uint32,
        u_hi1: Uint32,
        gsfb0: Uint32,
        gsfb1: Uint32,
        usfb0: Uint32,
        usfb1: Uint32,
        blk_base_const: cutlass.Constexpr[int],
        kb_const: cutlass.Constexpr[int],
        use_e2m1: cutlass.Constexpr[bool] = False,
    ):
        for local_blk in cutlass.range_constexpr(2):
            self._mma_m16(
                gate_acc,
                up_acc,
                a_lane_ptr,
                sfa_lane_ptr,
                scale_shift,
                g_lo0,
                g_lo1,
                g_hi0,
                g_hi1,
                u_lo0,
                u_lo1,
                u_hi0,
                u_hi1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                int(blk_base_const) + local_blk,
                kb_const,
                use_e2m1,
            )

    @cute.jit
    def _store_epilogue_m16(
        self,
        gate_acc,
        up_acc,
        epilogue_base: Int32,
        up_epilogue_base: Int32,
        col_base: Int32,
        q: Int32,
        alpha_value: cutlass.Float32,
        row_limit: Int32,
        blk_const: cutlass.Constexpr[int],
        local_row_off_const: cutlass.Constexpr[int],
    ):
        blk = int(blk_const)
        for nt in cutlass.range_constexpr(2):
            col = col_base + Int32(nt * 8)
            local_lo = Int32(int(local_row_off_const)) + q
            local_hi = local_lo + Int32(8)
            gf = gate_acc[blk][nt]
            uf = up_acc[blk][nt]
            if local_lo < row_limit:
                off_lo = ((local_lo << Int32(7)) + col) << Int32(1)
                st_shared_u32(
                    epilogue_base + off_lo,
                    _p8_pack_f32x2_to_half2(alpha_value * gf[0], alpha_value * gf[1]),
                )
                st_shared_u32(
                    up_epilogue_base + off_lo,
                    _p8_pack_f32x2_to_half2(alpha_value * uf[0], alpha_value * uf[1]),
                )
            if local_hi < row_limit:
                off_hi = ((local_hi << Int32(7)) + col) << Int32(1)
                st_shared_u32(
                    epilogue_base + off_hi,
                    _p8_pack_f32x2_to_half2(alpha_value * gf[2], alpha_value * gf[3]),
                )
                st_shared_u32(
                    up_epilogue_base + off_hi,
                    _p8_pack_f32x2_to_half2(alpha_value * uf[2], alpha_value * uf[3]),
                )

    @cute.jit
    def _store_epilogue_m32_pair(
        self,
        gate_acc,
        up_acc,
        epilogue_base: Int32,
        up_epilogue_base: Int32,
        col_base: Int32,
        q: Int32,
        alpha_value: cutlass.Float32,
        row_limit: Int32,
        blk_base_const: cutlass.Constexpr[int],
        local_row_off_const: cutlass.Constexpr[int],
    ):
        for lb in cutlass.range_constexpr(2):
            self._store_epilogue_m16(
                gate_acc,
                up_acc,
                epilogue_base,
                up_epilogue_base,
                col_base,
                q,
                alpha_value,
                row_limit,
                int(blk_base_const) + lb,
                int(local_row_off_const) + lb * 16,
            )

    @cute.jit
    def _coupled_act_fast(self, gate: cutlass.Float32, up: cutlass.Float32):
        g = _p8_fmin_cap10(gate)
        u = _p8_fclamp_10(up)
        sigmoid = cute.arch.rcp_approx(
            cutlass.Float32(1.0) + cute.math.exp(-g, fastmath=False)
        )
        return g * sigmoid * u

    @cute.jit
    def _epilogue_h128_quant_single_tile_8warp(
        self,
        intermediate_u32: cute.Tensor,
        scale_component: cute.Tensor,
        smem_base: Int32,
        warp_idx: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        out_row_base: Int32,
        row_limit: Int32,
    ):
        z = _p8_licm_fence_i32(Int32(0))
        smem_u = cute.arch.make_warp_uniform(smem_base)
        warp_u = cute.arch.make_warp_uniform(warp_idx)
        meta_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_task_meta_offset) + z
        )
        expert_idx = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(8))) + z
        )
        output_tile = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(12))) + z
        )
        rows_cap_u = cute.arch.make_warp_uniform(rows_capacity + z)
        inter_tiles_u = cute.arch.make_warp_uniform(intermediate_tiles)
        out_row_base_u = cute.arch.make_warp_uniform(out_row_base)
        row_limit_u = cute.arch.make_warp_uniform(row_limit)

        lane = _p8_laneid()
        epilogue_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_epi_offset)
        )
        up_epilogue_base = cute.arch.make_warp_uniform(epilogue_base + Int32(16384))
        warp_q_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_warp_q_offset) + (warp_u << Int32(9))
        )
        words_per_row = cute.arch.make_warp_uniform(inter_tiles_u * Int32(32))
        sf_base = cute.arch.make_warp_uniform(rows_cap_u * words_per_row)
        raw_idx = lane << Int32(2)
        atom = lane >> Int32(3)
        proj_slot = atom & Int32(1)
        atom_col_base = (atom >> Int32(1)) * Int32(32) + ((lane & Int32(7)) << Int32(2))

        proj_base = epilogue_base + (proj_slot << Int32(14))

        sc_svh_base = (
            Int32(self.p8_hidden)
            + expert_idx * Int32(3 * self.p8_intermediate)
            + proj_slot * Int32(self.p8_intermediate)
            + output_tile * Int32(128)
            + atom_col_base
        )
        svh0_u0, svh0_u1 = _p8_ld_global_nc_v2_u32(
            get_ptr_as_int64(scale_component, Int64(sc_svh_base))
        )
        svh1_u0, svh1_u1 = _p8_ld_global_nc_v2_u32(
            get_ptr_as_int64(scale_component, Int64(sc_svh_base + Int32(64)))
        )

        sign_base = Int32(
            self.p8_hidden + self.p8_experts * 3 * self.p8_intermediate + self.p8_hidden
        )
        pre0_elem = sign_base + output_tile * Int32(256) + raw_idx
        sn_pre0_u0, sn_pre0_u1 = _p8_ld_global_nc_v2_u32(
            get_ptr_as_int64(scale_component, Int64(pre0_elem))
        )
        sn_pre1_u0, sn_pre1_u1 = _p8_ld_global_nc_v2_u32(
            get_ptr_as_int64(scale_component, Int64(pre0_elem + Int32(128)))
        )

        post0 = (
            Int32(2 * self.p8_intermediate)
            + output_tile * Int32(128)
            + (lane << Int32(1))
            + z
        )
        sn_post0_0 = self._coupled_sign(scale_component, post0)
        sn_post0_1 = self._coupled_sign(scale_component, post0 + Int32(1))
        post1 = post0 + Int32(64)
        sn_post1_0 = self._coupled_sign(scale_component, post1)
        sn_post1_1 = self._coupled_sign(scale_component, post1 + Int32(1))

        suh_idx = (
            Int32(self.p8_hidden + 2 * self.p8_intermediate)
            + expert_idx * Int32(3 * self.p8_intermediate)
            + output_tile * Int32(128)
            + raw_idx
        )
        dsuh_u0, dsuh_u1 = _p8_ld_global_nc_v2_u32(
            get_ptr_as_int64(scale_component, Int64(suh_idx))
        )

        local_row = warp_u
        while local_row < row_limit_u:
            addr0 = proj_base + (((local_row << Int32(7)) + atom_col_base) << Int32(1))
            r0, r1, r2, r3 = _p8_ld_shared_f16x4_to_f32x4(addr0)
            ln_r = _p8_laneid_dep(_p8_f32_as_u32(r0))
            p0, p1, p2, p3 = _p8_had128_quad_nopred(r0, r1, r2, r3, ln_r)
            p0, p1, p2, p3 = _p8_mul_f32x4_by_f16x4(p0, p1, p2, p3, svh0_u0, svh0_u1)
            p0, p1, p2, p3 = _p8_had128_quad_nopred(p0, p1, p2, p3, ln_r)
            p0, p1, p2, p3 = _p8_mul_f32x4_by_f16x4(
                p0, p1, p2, p3, sn_pre0_u0, sn_pre0_u1
            )
            act0 = self._coupled_act_fast(p0, p1) * sn_post0_0
            act1 = self._coupled_act_fast(p2, p3) * sn_post0_1

            addr1 = addr0 + Int32(128)
            r4, r5, r6, r7 = _p8_ld_shared_f16x4_to_f32x4(addr1)
            q0, q1, q2, q3 = _p8_had128_quad_nopred(r4, r5, r6, r7, ln_r)
            q0, q1, q2, q3 = _p8_mul_f32x4_by_f16x4(q0, q1, q2, q3, svh1_u0, svh1_u1)
            q0, q1, q2, q3 = _p8_had128_quad_nopred(q0, q1, q2, q3, ln_r)
            q0, q1, q2, q3 = _p8_mul_f32x4_by_f16x4(
                q0, q1, q2, q3, sn_pre1_u0, sn_pre1_u1
            )
            act2 = self._coupled_act_fast(q0, q1) * sn_post1_0
            act3 = self._coupled_act_fast(q2, q3) * sn_post1_1

            src0 = (ln_r & Int32(15)) << Int32(1)
            src1 = src0 + Int32(1)
            first0 = cute.arch.shuffle_sync(act0, src0)
            first1 = cute.arch.shuffle_sync(act1, src0)
            first2 = cute.arch.shuffle_sync(act0, src1)
            first3 = cute.arch.shuffle_sync(act1, src1)
            second0 = cute.arch.shuffle_sync(act2, src0)
            second1 = cute.arch.shuffle_sync(act3, src0)
            second2 = cute.arch.shuffle_sync(act2, src1)
            second3 = cute.arch.shuffle_sync(act3, src1)
            a0 = _p8_sel_f32_ge16(ln_r, second0, first0)
            a1 = _p8_sel_f32_ge16(ln_r, second1, first1)
            a2 = _p8_sel_f32_ge16(ln_r, second2, first2)
            a3 = _p8_sel_f32_ge16(ln_r, second3, first3)
            a0, a1, a2, a3 = _p8_had128_quad_nopred(a0, a1, a2, a3, ln_r)
            a0, a1, a2, a3 = _p8_mul_f32x4_by_f16x4(a0, a1, a2, a3, dsuh_u0, dsuh_u1)
            a0, a1, a2, a3 = _p8_had128_quad_nopred(a0, a1, a2, a3, ln_r)

            st_shared_v4_f32(warp_q_base + (ln_r << Int32(4)), a0, a1, a2, a3)
            cute.arch.sync_warp()

            ln_q = _p8_laneid_dep(_p8_f32_as_u32(a0))
            block = ln_q >> Int32(3)
            word = ln_q & Int32(7)
            i0 = word << Int32(2)
            pi0 = (
                ((i0 >> Int32(2)) & Int32(2))
                | ((i0 & Int32(4)) ^ ((i0 >> Int32(2)) & Int32(4)))
                | (i0 & Int32(16))
            )
            q_addr = warp_q_base + (((block << Int32(5)) + pi0) << Int32(2))
            u0, u1 = ld_shared_v2_u32(q_addr)
            u2, u3 = ld_shared_v2_u32(q_addr + Int32(32))
            v0 = u32_as_f32(u0)
            v1 = u32_as_f32(u1)
            v2 = u32_as_f32(u2)
            v3 = u32_as_f32(u3)
            block_max = fmax_f32(
                fmax_f32(fabs_f32(v0), fabs_f32(v1)),
                fmax_f32(fabs_f32(v2), fabs_f32(v3)),
            )
            for offset in cutlass.range_constexpr(3):
                other = cute.arch.shuffle_sync_bfly(block_max, offset=1 << offset)
                block_max = fmax_f32(block_max, other)
            _, scale_byte = pow2_ceil_ue8m0(block_max * cutlass.Float32(1.0 / 448.0))
            inv_scale = ue8m0_to_output_scale(scale_byte)
            payload = cvt_f32x4_to_e4m3x4(
                v0 * inv_scale,
                v1 * inv_scale,
                v2 * inv_scale,
                v3 * inv_scale,
            )
            phys_row = cute.arch.make_warp_uniform(out_row_base_u + local_row)
            dst = (
                phys_row * words_per_row
                + output_tile * Int32(32)
                + (block << Int32(3))
                + word
                + z
            )
            intermediate_u32[dst] = payload
            sb0 = scale_byte & Uint32(0xFF)
            sb1 = cute.arch.shuffle_sync(sb0, Int32(8))
            sb2 = cute.arch.shuffle_sync(sb0, Int32(16))
            sb3 = cute.arch.shuffle_sync(sb0, Int32(24))
            if ln_q == Int32(0):
                intermediate_u32[sf_base + output_tile * rows_cap_u + phys_row] = (
                    sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
                )
            cute.arch.sync_warp()
            local_row = cute.arch.make_warp_uniform(local_row + Int32(8))

    @cute.jit
    def _consumer_kloop_fc1(
        self,
        gate_acc,
        up_acc,
        smem_u: Int32,
        warp_u: Int32,
        m_mask: Int32,
        dec_b0_u: Int32,
        dec_b1_u: Int32,
        k64_end: Int32,
        use_e2m1: cutlass.Constexpr[bool],
    ):
        k64_slice = cute.arch.make_warp_uniform(Int32(0))
        while k64_slice < k64_end:
            stage_base = cute.arch.make_warp_uniform(
                smem_u
                + Int32(self.coop_stage_start)
                + ((k64_slice & Int32(1)) << Int32(13))
            )
            sf_base = cute.arch.make_warp_uniform(
                smem_u
                + Int32(self.coop_sf_start)
                + ((k64_slice >> Int32(1)) & Int32(1)) * Int32(self.coop_sf_bytes)
            )
            sfa_base_u = sf_base
            sfb_base_u = cute.arch.make_warp_uniform(
                sf_base + Int32(self.coop_gate_sfb_offset) + (warp_u << Int32(6))
            )
            scale_shift = cute.arch.make_warp_uniform(
                Uint32(k64_slice & Int32(1)) * Uint32(16)
            )

            # kb = 0 (`valid1 > 0` guarantees `valid0 == 64`, so `blk 0..4` are unconditional)
            _p8_bar_sync(1, 384)
            ln = _p8_laneid()
            sfb_ptr0 = sfb_base_u + (ln & Int32(28))
            dec_ptr0 = dec_b0_u + (ln << Int32(4))
            gsfb0 = ld_shared_u32(sfb_ptr0) >> scale_shift
            gsfb1 = ld_shared_u32(sfb_ptr0 + Int32(32)) >> scale_shift
            usfb0 = ld_shared_u32(sfb_ptr0 + Int32(512)) >> scale_shift
            usfb1 = ld_shared_u32(sfb_ptr0 + Int32(544)) >> scale_shift
            g_lo0, g_lo1, g_hi0, g_hi1 = _p8_ld_dec_b_pair(dec_ptr0, use_e2m1)
            u_lo0, u_lo1, u_hi0, u_hi1 = _p8_ld_dec_b_pair(
                dec_ptr0 + Int32(4096), use_e2m1
            )
            sfa_ptr0 = sfa_base_u + (ln & Int32(28)) + ((ln & Int32(1)) << Int32(5))
            u_phys0 = ((ln >> Int32(1)) & Int32(1)) ^ ((ln >> Int32(2)) & Int32(3))
            a_lane_ptr0 = (
                stage_base
                + ((ln & Int32(28)) << Int32(4))
                + ((ln & Int32(1)) << Int32(3))
                + (u_phys0 << Int32(4))
            )
            self._mma_m32_pair(
                gate_acc,
                up_acc,
                a_lane_ptr0,
                sfa_ptr0,
                scale_shift,
                g_lo0,
                g_lo1,
                g_hi0,
                g_hi1,
                u_lo0,
                u_lo1,
                u_hi0,
                u_hi1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                0,
                0,
                use_e2m1,
            )
            self._mma_m32_pair(
                gate_acc,
                up_acc,
                a_lane_ptr0,
                sfa_ptr0,
                scale_shift,
                g_lo0,
                g_lo1,
                g_hi0,
                g_hi1,
                u_lo0,
                u_lo1,
                u_hi0,
                u_hi1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                2,
                0,
                use_e2m1,
            )
            self._mma_m16(
                gate_acc,
                up_acc,
                a_lane_ptr0,
                sfa_ptr0,
                scale_shift,
                g_lo0,
                g_lo1,
                g_hi0,
                g_hi1,
                u_lo0,
                u_lo1,
                u_hi0,
                u_hi1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                4,
                0,
                use_e2m1,
            )
            if (m_mask & Int32(16)) != Int32(0):
                self._mma_m16(
                    gate_acc,
                    up_acc,
                    a_lane_ptr0,
                    sfa_ptr0,
                    scale_shift,
                    g_lo0,
                    g_lo1,
                    g_hi0,
                    g_hi1,
                    u_lo0,
                    u_lo1,
                    u_hi0,
                    u_hi1,
                    gsfb0,
                    gsfb1,
                    usfb0,
                    usfb1,
                    5,
                    0,
                    use_e2m1,
                )
            if (m_mask & Int32(32)) != Int32(0):
                self._mma_m16(
                    gate_acc,
                    up_acc,
                    a_lane_ptr0,
                    sfa_ptr0,
                    scale_shift,
                    g_lo0,
                    g_lo1,
                    g_hi0,
                    g_hi1,
                    u_lo0,
                    u_lo1,
                    u_hi0,
                    u_hi1,
                    gsfb0,
                    gsfb1,
                    usfb0,
                    usfb1,
                    6,
                    0,
                    use_e2m1,
                )
            if (m_mask & Int32(64)) != Int32(0):
                self._mma_m16(
                    gate_acc,
                    up_acc,
                    a_lane_ptr0,
                    sfa_ptr0,
                    scale_shift,
                    g_lo0,
                    g_lo1,
                    g_hi0,
                    g_hi1,
                    u_lo0,
                    u_lo1,
                    u_hi0,
                    u_hi1,
                    gsfb0,
                    gsfb1,
                    usfb0,
                    usfb1,
                    7,
                    0,
                    use_e2m1,
                )
            _p8_bar_arrive(3, 384)

            # kb = 1 (reuses gsfb0..usfb1, sfa_ptr0, and a_lane_ptr0 ^ 32)
            _p8_bar_sync(2, 384)
            ln1 = _p8_laneid()
            dec_ptr1 = dec_b1_u + (ln1 << Int32(4))
            g_lo0, g_lo1, g_hi0, g_hi1 = _p8_ld_dec_b_pair(dec_ptr1, use_e2m1)
            u_lo0, u_lo1, u_hi0, u_hi1 = _p8_ld_dec_b_pair(
                dec_ptr1 + Int32(4096), use_e2m1
            )
            a_lane_ptr1 = a_lane_ptr0 ^ Int32(32)
            self._mma_m32_pair(
                gate_acc,
                up_acc,
                a_lane_ptr1,
                sfa_ptr0,
                scale_shift,
                g_lo0,
                g_lo1,
                g_hi0,
                g_hi1,
                u_lo0,
                u_lo1,
                u_hi0,
                u_hi1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                0,
                1,
                use_e2m1,
            )
            self._mma_m32_pair(
                gate_acc,
                up_acc,
                a_lane_ptr1,
                sfa_ptr0,
                scale_shift,
                g_lo0,
                g_lo1,
                g_hi0,
                g_hi1,
                u_lo0,
                u_lo1,
                u_hi0,
                u_hi1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                2,
                1,
                use_e2m1,
            )
            self._mma_m16(
                gate_acc,
                up_acc,
                a_lane_ptr1,
                sfa_ptr0,
                scale_shift,
                g_lo0,
                g_lo1,
                g_hi0,
                g_hi1,
                u_lo0,
                u_lo1,
                u_hi0,
                u_hi1,
                gsfb0,
                gsfb1,
                usfb0,
                usfb1,
                4,
                1,
                use_e2m1,
            )
            if (m_mask & Int32(16)) != Int32(0):
                self._mma_m16(
                    gate_acc,
                    up_acc,
                    a_lane_ptr1,
                    sfa_ptr0,
                    scale_shift,
                    g_lo0,
                    g_lo1,
                    g_hi0,
                    g_hi1,
                    u_lo0,
                    u_lo1,
                    u_hi0,
                    u_hi1,
                    gsfb0,
                    gsfb1,
                    usfb0,
                    usfb1,
                    5,
                    1,
                    use_e2m1,
                )
            if (m_mask & Int32(32)) != Int32(0):
                self._mma_m16(
                    gate_acc,
                    up_acc,
                    a_lane_ptr1,
                    sfa_ptr0,
                    scale_shift,
                    g_lo0,
                    g_lo1,
                    g_hi0,
                    g_hi1,
                    u_lo0,
                    u_lo1,
                    u_hi0,
                    u_hi1,
                    gsfb0,
                    gsfb1,
                    usfb0,
                    usfb1,
                    6,
                    1,
                    use_e2m1,
                )
            if (m_mask & Int32(64)) != Int32(0):
                self._mma_m16(
                    gate_acc,
                    up_acc,
                    a_lane_ptr1,
                    sfa_ptr0,
                    scale_shift,
                    g_lo0,
                    g_lo1,
                    g_hi0,
                    g_hi1,
                    u_lo0,
                    u_lo1,
                    u_hi0,
                    u_hi1,
                    gsfb0,
                    gsfb1,
                    usfb0,
                    usfb1,
                    7,
                    1,
                    use_e2m1,
                )
            _p8_bar_arrive(4, 384)

            k64_slice = cute.arch.make_warp_uniform(k64_slice + Int32(1))

    @cute.jit
    def _consumer_run_fc1(
        self,
        intermediate_u32: cute.Tensor,
        scale_component: cute.Tensor,
        smem_base: Int32,
        warp_idx: Int32,
        input_k64_tiles: Int32,
    ):
        gate_acc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(2))
            for _blk in range(8)
        )
        up_acc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(2))
            for _blk in range(8)
        )
        for blk in cutlass.range_constexpr(8):
            for nt in cutlass.range_constexpr(2):
                gate_acc[blk][nt].fill(0.0)
                up_acc[blk][nt].fill(0.0)

        smem_u = cute.arch.make_warp_uniform(smem_base)
        warp_u = cute.arch.make_warp_uniform(warp_idx)
        m_mask = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(smem_u + Int32(self.coop_task_meta_offset + 24)))
        )
        dec_b0_u = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_dec_b_start) + (warp_u << Int32(9))
        )
        dec_b1_u = cute.arch.make_warp_uniform(
            dec_b0_u + Int32(self.coop_dec_b_slot_bytes)
        )
        k64_end = cute.arch.make_warp_uniform(input_k64_tiles)
        if cutlass.const_expr(
            bool(self.per_expert_rates) and str(self.trellis_alphabet) == "e2m1"
        ):
            self._consumer_kloop_fc1(
                gate_acc,
                up_acc,
                smem_u,
                warp_u,
                m_mask,
                dec_b0_u,
                dec_b1_u,
                k64_end,
                True,
            )
        elif cutlass.const_expr(
            bool(self.per_expert_rates) and str(self.trellis_alphabet) == "hybrid"
        ):
            is_e2m1 = cute.arch.make_warp_uniform(
                Int32(ld_shared_u32(smem_u + Int32(self.coop_task_meta_offset + 64)))
            )
            if is_e2m1 != Int32(0):
                self._consumer_kloop_fc1(
                    gate_acc,
                    up_acc,
                    smem_u,
                    warp_u,
                    m_mask,
                    dec_b0_u,
                    dec_b1_u,
                    k64_end,
                    True,
                )
            else:
                self._consumer_kloop_fc1(
                    gate_acc,
                    up_acc,
                    smem_u,
                    warp_u,
                    m_mask,
                    dec_b0_u,
                    dec_b1_u,
                    k64_end,
                    False,
                )
        else:
            self._consumer_kloop_fc1(
                gate_acc,
                up_acc,
                smem_u,
                warp_u,
                m_mask,
                dec_b0_u,
                dec_b1_u,
                k64_end,
                False,
            )

        _p8_bar_sync(6, 384)
        z = _p8_licm_fence_i32(Int32(0))
        meta_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_task_meta_offset) + z
        )
        tile0 = cute.arch.make_warp_uniform(Int32(ld_shared_u32(meta_base)))
        tile1 = cute.arch.make_warp_uniform(Int32(ld_shared_u32(meta_base + Int32(4))))
        valid0 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(16)))
        )
        valid1 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(20)))
        )
        alpha_value = u32_as_f32(ld_shared_u32(meta_base + Int32(48)))
        rows_capacity = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(52)))
        )
        intermediate_tiles = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(56)))
        )
        epilogue_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_epi_offset)
        )
        up_epilogue_base = cute.arch.make_warp_uniform(epilogue_base + Int32(16384))
        ln_epi0 = _p8_laneid()
        q_epi = ln_epi0 >> Int32(2)
        col_base = warp_u * Int32(16) + ((ln_epi0 & Int32(3)) << Int32(1))

        # Sub-tile 0 (`valid0 <= 64` rows) staged in `32 KiB` [2560..35328)
        if valid0 > Int32(0):
            self._store_epilogue_m32_pair(
                gate_acc,
                up_acc,
                epilogue_base,
                up_epilogue_base,
                col_base,
                q_epi,
                alpha_value,
                valid0,
                0,
                0,
            )
            if valid0 > Int32(32):
                self._store_epilogue_m32_pair(
                    gate_acc,
                    up_acc,
                    epilogue_base,
                    up_epilogue_base,
                    col_base,
                    q_epi,
                    alpha_value,
                    valid0,
                    2,
                    32,
                )
            _p8_bar_sync(7, 256)
            self._epilogue_h128_quant_single_tile_8warp(
                intermediate_u32,
                scale_component,
                smem_u,
                warp_u,
                rows_capacity,
                intermediate_tiles,
                tile0 * Int32(64),
                valid0,
            )

        # Sub-tile 1 (`valid1 <= 64` rows) reuses the same `32 KiB` [2560..35328)
        if valid1 > Int32(0):
            _p8_bar_sync(7, 256)
            alpha_val1 = u32_as_f32(ld_shared_u32(meta_base + Int32(48)))
            ln_epi1 = _p8_laneid()
            q_epi1 = ln_epi1 >> Int32(2)
            col_base1 = warp_u * Int32(16) + ((ln_epi1 & Int32(3)) << Int32(1))
            self._store_epilogue_m16(
                gate_acc,
                up_acc,
                epilogue_base,
                up_epilogue_base,
                col_base1,
                q_epi1,
                alpha_val1,
                valid1,
                4,
                0,
            )
            if valid1 > Int32(16):
                self._store_epilogue_m16(
                    gate_acc,
                    up_acc,
                    epilogue_base,
                    up_epilogue_base,
                    col_base1,
                    q_epi1,
                    alpha_val1,
                    valid1,
                    5,
                    16,
                )
            if valid1 > Int32(32):
                self._store_epilogue_m16(
                    gate_acc,
                    up_acc,
                    epilogue_base,
                    up_epilogue_base,
                    col_base1,
                    q_epi1,
                    alpha_val1,
                    valid1,
                    6,
                    32,
                )
            if valid1 > Int32(48):
                self._store_epilogue_m16(
                    gate_acc,
                    up_acc,
                    epilogue_base,
                    up_epilogue_base,
                    col_base1,
                    q_epi1,
                    alpha_val1,
                    valid1,
                    7,
                    48,
                )
            _p8_bar_sync(7, 256)
            self._epilogue_h128_quant_single_tile_8warp(
                intermediate_u32,
                scale_component,
                smem_u,
                warp_u,
                rows_capacity,
                intermediate_tiles,
                tile1 * Int32(64),
                valid1,
            )

    @cute.jit
    def __call__(
        self,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        scale_component: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        sm_budget = max_active_clusters
        if sm_budget < Int32(1):
            sm_budget = Int32(1)
        if cutlass.const_expr(self.tasks_per_cta > 0):
            rows_cap = Int32(token_map.shape[0])
            num_e = Int32(expert_tile_base.shape[0] - 1)
            max_m64 = (rows_cap + Int32(63)) >> Int32(6)
            routed_m64 = max_m64
            if max_m64 > num_e:
                routed_m64 = max_m64 - num_e
            max_super = ((routed_m64 + Int32(1)) >> Int32(1)) + num_e
            max_tasks = max_super * intermediate_tiles
            grid_z = (max_tasks + Int32(self.tasks_per_cta - 1)) // Int32(
                self.tasks_per_cta
            )
            max_grid_z = sm_budget * Int32(3)
            if grid_z > max_grid_z:
                grid_z = max_grid_z
            if grid_z < sm_budget:
                grid_z = sm_budget
        else:
            grid_z = sm_budget

        if cutlass.const_expr(
            self.mixed_partition_kernel is not None and self.cold_m16_kernel is not None
        ):
            self.mixed_partition_kernel(
                expert_tile_base,
                expert_rate,
                task_expert,
                task_valid_rows,
                intermediate_tiles,
                stream,
            )

        if cutlass.const_expr(self.shared_bytes > 49152):
            self.kernel(
                cute.recast_tensor(packed_a_storage, cutlass.Uint32),
                scale_storage,
                w13_rp,
                w13_sfb_rp,
                intermediate_u32,
                token_map,
                token_weights,
                task_expert,
                task_valid_rows,
                expert_tile_base,
                alpha,
                input_global_scale,
                trellis_lut,
                expert_rate,
                expert_base,
                scale_component,
                input_k128_tiles,
                intermediate_tiles,
                packed_w13_tiles,
            ).launch(
                grid=(1, 1, grid_z),
                block=[self.coop_threads, 1, 1],
                min_blocks_per_mp=1,
                preferred_smem_carveout=100,
                use_pdl=bool(getattr(self, "p8_use_pdl", False)),
                stream=stream,
            )
        else:
            self.kernel(
                cute.recast_tensor(packed_a_storage, cutlass.Uint32),
                scale_storage,
                w13_rp,
                w13_sfb_rp,
                intermediate_u32,
                token_map,
                token_weights,
                task_expert,
                task_valid_rows,
                expert_tile_base,
                alpha,
                input_global_scale,
                trellis_lut,
                expert_rate,
                expert_base,
                scale_component,
                input_k128_tiles,
                intermediate_tiles,
                packed_w13_tiles,
            ).launch(
                grid=(1, 1, grid_z),
                block=[self.coop_threads, 1, 1],
                min_blocks_per_mp=1,
                use_pdl=bool(getattr(self, "p8_use_pdl", False)),
                stream=stream,
            )

        if cutlass.const_expr(self.cold_m16_kernel is not None):
            self.cold_m16_kernel.p8_intermediate = int(self.p8_intermediate)
            self.cold_m16_kernel.p8_hidden = int(getattr(self, "p8_hidden", 4096))
            self.cold_m16_kernel.p8_experts = int(self.p8_experts)
            self.cold_m16_kernel.num_topk = int(getattr(self, "num_topk", 8))
            self.cold_m16_kernel.csf_inline = bool(getattr(self, "csf_inline", False))
            self.cold_m16_kernel.csf_reader = getattr(self, "csf_reader", None)
            self.cold_m16_kernel.trellis_alphabet = str(
                getattr(self, "trellis_alphabet", "e4m3")
            )
            self.cold_m16_kernel(
                packed_a_storage,
                scale_storage,
                w13_rp,
                w13_sfb_rp,
                intermediate_u32,
                token_map,
                token_weights,
                task_expert,
                task_valid_rows,
                expert_tile_base,
                alpha,
                input_global_scale,
                trellis_lut,
                expert_rate,
                expert_base,
                scale_component,
                input_k128_tiles,
                intermediate_tiles,
                packed_w13_tiles,
                max_active_clusters,
                stream,
            )

    @cute.kernel
    def kernel(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        scale_component: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()
        _, _, gdimz = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        smem_base = cute.arch.make_warp_uniform(
            shared_ptr_to_u32(storage.words.data_ptr())
        )
        num_experts = cute.arch.make_warp_uniform(Int32(expert_tile_base.shape[0] - 1))

        smem_etb_base = smem_base + Int32(self.coop_etb_offset)
        smem_super_base = smem_base + Int32(self.coop_super_offset)
        smem_eorder_base = smem_base + Int32(self.coop_eorder_offset)
        smem_eff_base = smem_base + Int32(self.coop_stage_start)
        if cutlass.const_expr(getattr(self, "p8_use_pdl", False)):
            cute.arch.griddepcontrol_wait()
        e_load = tid
        while e_load <= num_experts:
            st_shared_u32(
                smem_etb_base + (e_load << Int32(2)),
                Uint32(expert_tile_base[e_load].to(Int32)),
            )
            e_load += Int32(384)
        cute.arch.sync_threads()

        # Parallel effective M64 tile count per expert (excludes offloaded cold-M16 odd tails)
        e_eff = tid
        while e_eff < num_experts:
            b0 = Int32(ld_shared_u32(smem_etb_base + (e_eff << Int32(2))))
            b1 = Int32(ld_shared_u32(smem_etb_base + ((e_eff + Int32(1)) << Int32(2))))
            nt = b1 - b0
            if cutlass.const_expr(self.cold_m16_kernel is not None):
                if nt == Int32(1):
                    if task_valid_rows[(b1 - Int32(1)) * intermediate_tiles].to(
                        Int32
                    ) == Int32(0):
                        nt = nt - Int32(1)
            st_shared_u32(smem_eff_base + (e_eff << Int32(2)), Uint32(nt))
            e_eff += Int32(384)
        cute.arch.sync_threads()

        # 1-warp rate-bucketed LPT expert ordering + M128 super-tile prefix scan
        if warp_idx == Int32(0):
            lane = tid & Int32(31)
            out_pos = Int32(0)
            for target_bkt in cutlass.range_constexpr(5):
                e_base = Int32(0)
                while e_base < num_experts:
                    e_idx = e_base + lane
                    match = Int32(0)
                    if e_idx < num_experts:
                        n_m64 = Int32(
                            ld_shared_u32(smem_eff_base + (e_idx << Int32(2)))
                        )
                        bkt = Int32(-1)
                        if n_m64 >= Int32(2):
                            if cutlass.const_expr(self.per_expert_rates):
                                rc = Int32(3) - expert_rate[e_idx].to(Int32)
                                if rc < Int32(0):
                                    rc = Int32(0)
                                if rc > Int32(3):
                                    rc = Int32(3)
                                bkt = rc
                            else:
                                bkt = Int32(0)
                        elif n_m64 == Int32(1):
                            bkt = Int32(4)
                        if bkt == Int32(target_bkt):
                            match = Int32(1)
                    incl = match
                    for sh in cutlass.range_constexpr(5):
                        off = 1 << sh
                        prev = cute.arch.shuffle_sync_up(
                            incl, offset=off, mask_and_clamp=0
                        )
                        if lane >= Int32(off):
                            incl = incl + prev
                    excl = incl - match
                    if match != Int32(0):
                        st_shared_u32(
                            smem_eorder_base + ((out_pos + excl) << Int32(2)),
                            Uint32(e_idx),
                        )
                    out_pos = out_pos + cute.arch.shuffle_sync(incl, Int32(31))
                    e_base += Int32(32)

            n_active = out_pos
            run_acc = Int32(0)
            p_base = Int32(0)
            while p_base < n_active:
                pos = p_base + lane
                c_super = Int32(0)
                if pos < n_active:
                    e_ord = Int32(ld_shared_u32(smem_eorder_base + (pos << Int32(2))))
                    nt = Int32(ld_shared_u32(smem_eff_base + (e_ord << Int32(2))))
                    c_super = (nt + Int32(1)) >> Int32(1)
                incl = c_super
                for sh in cutlass.range_constexpr(5):
                    off = 1 << sh
                    prev = cute.arch.shuffle_sync_up(incl, offset=off, mask_and_clamp=0)
                    if lane >= Int32(off):
                        incl = incl + prev
                excl = incl - c_super
                if pos < n_active:
                    st_shared_u32(
                        smem_super_base + (pos << Int32(2)),
                        Uint32(run_acc + excl),
                    )
                run_acc = run_acc + cute.arch.shuffle_sync(incl, Int32(31))
                p_base += Int32(32)
            if lane == Int32(0):
                st_shared_u32(
                    smem_super_base + (n_active << Int32(2)),
                    Uint32(run_acc),
                )
                meta_init = smem_base + Int32(self.coop_task_meta_offset)
                st_shared_u32(meta_init + Int32(28), Uint32(Int32(bidz)))
                st_shared_u32(
                    meta_init + Int32(32),
                    Uint32(run_acc * intermediate_tiles),
                )
                st_shared_u32(meta_init + Int32(36), Uint32(Int32(gdimz)))
                c_ptr = get_ptr_as_int64(task_expert, Int64(task_expert.shape[0] - 1))
                st_shared_u32(
                    meta_init + Int32(40),
                    Uint32(Int32(c_ptr & Int64(0xFFFFFFFF))),
                )
                st_shared_u32(
                    meta_init + Int32(44),
                    Uint32(Int32((c_ptr >> Int64(32)) & Int64(0xFFFFFFFF))),
                )
                st_shared_u32(
                    meta_init + Int32(52),
                    Uint32(Int32(token_map.shape[0])),
                )
                st_shared_u32(
                    meta_init + Int32(56),
                    Uint32(intermediate_tiles),
                )
                st_shared_u32(
                    meta_init + Int32(60),
                    Uint32(n_active),
                )
        cute.arch.sync_threads()

        input_k128_u = cute.arch.make_warp_uniform(input_k128_tiles)
        inter_tiles_u = cute.arch.make_warp_uniform(intermediate_tiles)
        packed_w13_u = cute.arch.make_warp_uniform(packed_w13_tiles)
        input_k64_tiles = cute.arch.make_warp_uniform(input_k128_u << Int32(1))
        rows_cap_val = cute.arch.make_warp_uniform(Int32(token_map.shape[0]))
        while cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(smem_base + Int32(self.coop_task_meta_offset + 28)))
        ) < cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(smem_base + Int32(self.coop_task_meta_offset + 32)))
        ):
            if _p8_tid_x() == Int32(0):
                z0 = _p8_licm_fence_i32(Int32(0))
                meta_ptr = smem_base + Int32(self.coop_task_meta_offset)
                task_slot = Int32(ld_shared_u32(meta_ptr + Int32(28)))
                output_tile = task_slot % inter_tiles_u
                super_m_tile = task_slot // inter_tiles_u
                lo_e = Int32(0)
                hi_e = Int32(ld_shared_u32(meta_ptr + Int32(60))) + z0
                sb_super = smem_base + Int32(self.coop_super_offset)
                sb_etb = smem_base + Int32(self.coop_etb_offset)
                sb_eorder = smem_base + Int32(self.coop_eorder_offset)
                for _bs in cutlass.range_constexpr(10):
                    mid_e = (lo_e + hi_e) >> Int32(1)
                    mid_val = Int32(ld_shared_u32(sb_super + (mid_e << Int32(2))))
                    if mid_val <= super_m_tile:
                        lo_e = mid_e
                    else:
                        hi_e = mid_e
                expert_idx = Int32(ld_shared_u32(sb_eorder + (lo_e << Int32(2))))
                super_start = Int32(ld_shared_u32(sb_super + (lo_e << Int32(2))))
                local_super = super_m_tile - super_start
                etb_start = Int32(ld_shared_u32(sb_etb + (expert_idx << Int32(2))))
                etb_end = Int32(
                    ld_shared_u32(sb_etb + ((expert_idx + Int32(1)) << Int32(2)))
                )
                tile0 = etb_start + (local_super << Int32(1))
                tile1 = tile0 + Int32(1)
                valid0 = task_valid_rows[(tile0 + z0) * inter_tiles_u].to(Int32)
                if valid0 > Int32(64):
                    valid0 = Int32(64)
                valid1 = Int32(0)
                if tile1 < etb_end:
                    valid1 = task_valid_rows[(tile1 + z0) * inter_tiles_u].to(Int32)
                    if valid1 > Int32(64):
                        valid1 = Int32(64)
                else:
                    tile1 = tile0
                m_mask = Int32(0)
                if valid0 > Int32(16):
                    m_mask = m_mask | Int32(1)
                if valid0 > Int32(32):
                    m_mask = m_mask | Int32(2)
                if valid0 > Int32(48):
                    m_mask = m_mask | Int32(4)
                if valid1 > Int32(0):
                    m_mask = m_mask | Int32(8)
                if valid1 > Int32(16):
                    m_mask = m_mask | Int32(16)
                if valid1 > Int32(32):
                    m_mask = m_mask | Int32(32)
                if valid1 > Int32(48):
                    m_mask = m_mask | Int32(64)
                st_shared_u32(meta_ptr, Uint32(tile0))
                st_shared_u32(meta_ptr + Int32(4), Uint32(tile1))
                st_shared_u32(meta_ptr + Int32(8), Uint32(expert_idx))
                st_shared_u32(meta_ptr + Int32(12), Uint32(output_tile))
                st_shared_u32(meta_ptr + Int32(16), Uint32(valid0))
                st_shared_u32(meta_ptr + Int32(20), Uint32(valid1))
                st_shared_u32(meta_ptr + Int32(24), Uint32(m_mask))
                a_val = alpha[expert_idx].to(cutlass.Float32) * input_global_scale[
                    expert_idx
                ].to(cutlass.Float32)
                st_shared_u32(meta_ptr + Int32(48), _p8_f32_as_u32(a_val))
                if cutlass.const_expr(
                    bool(self.per_expert_rates)
                    and str(self.trellis_alphabet) == "hybrid"
                ):
                    rc_e = expert_rate[expert_idx].to(Int32)
                    is_e2m1_u = Int32(0)
                    if rc_e < Int32(3):
                        is_e2m1_u = Int32(1)
                    st_shared_u32(meta_ptr + Int32(64), Uint32(is_e2m1_u))
            cute.arch.sync_threads()

            has_rows = cute.arch.make_warp_uniform(
                Int32(
                    ld_shared_u32(smem_base + Int32(self.coop_task_meta_offset + 16))
                    | ld_shared_u32(smem_base + Int32(self.coop_task_meta_offset + 20))
                )
            )
            if has_rows != Int32(0):
                valid1_u = cute.arch.make_warp_uniform(
                    Int32(
                        ld_shared_u32(
                            smem_base + Int32(self.coop_task_meta_offset + 20)
                        )
                    )
                )
                if valid1_u == Int32(0):
                    if warp_idx < Int32(4):
                        self._consumer_run_fc1_m64(
                            smem_base,
                            warp_idx,
                            input_k64_tiles,
                        )
                    else:
                        self._producer_run_fc1_m64(
                            packed_a_u32,
                            scale_storage,
                            w13_rp,
                            w13_sfb_rp,
                            token_map,
                            expert_rate,
                            expert_base,
                            smem_base,
                            _p8_tid_x(),
                            warp_idx,
                            input_k128_u,
                            inter_tiles_u,
                            packed_w13_u,
                        )
                    cute.arch.sync_threads()
                    if warp_idx < Int32(8):
                        tile0_u = cute.arch.make_warp_uniform(
                            Int32(
                                ld_shared_u32(
                                    smem_base + Int32(self.coop_task_meta_offset)
                                )
                            )
                        )
                        valid0_u = cute.arch.make_warp_uniform(
                            Int32(
                                ld_shared_u32(
                                    smem_base + Int32(self.coop_task_meta_offset + 16)
                                )
                            )
                        )
                        self._epilogue_h128_quant_single_tile_8warp(
                            intermediate_u32,
                            scale_component,
                            smem_base,
                            warp_idx,
                            rows_cap_val,
                            inter_tiles_u,
                            tile0_u * Int32(64),
                            valid0_u,
                        )
                    cute.arch.sync_threads()
                else:
                    if warp_idx < Int32(8):
                        self._consumer_run_fc1(
                            intermediate_u32,
                            scale_component,
                            smem_base,
                            warp_idx,
                            input_k64_tiles,
                        )
                    else:
                        self._producer_run_fc1(
                            packed_a_u32,
                            scale_storage,
                            w13_rp,
                            w13_sfb_rp,
                            token_map,
                            expert_rate,
                            expert_base,
                            smem_base,
                            _p8_tid_x(),
                            warp_idx,
                            input_k128_u,
                            inter_tiles_u,
                            packed_w13_u,
                        )
                    cute.arch.sync_threads()
            if _p8_tid_x() == Int32(0):
                meta_ptr = smem_base + Int32(self.coop_task_meta_offset)
                gd = Int32(ld_shared_u32(meta_ptr + Int32(36)))
                clo = Int64(ld_shared_u32(meta_ptr + Int32(40))) & Int64(0xFFFFFFFF)
                chi = Int64(ld_shared_u32(meta_ptr + Int32(44))) & Int64(0xFFFFFFFF)
                c_ptr = clo | (chi << Int64(32))
                next_k = Int32(_p8_atomic_add_global_u32(c_ptr, Uint32(1)))
                st_shared_u32(meta_ptr + Int32(28), Uint32(gd + next_k))
            cute.arch.sync_threads()
        if cutlass.const_expr(getattr(self, "p8_use_pdl", False)):
            cute.arch.griddepcontrol_launch_dependents()


class P8CoupledPrefillFC1KernelDX2(P8CoupledPrefillFC1Kernel):
    """D-x2 down-hop remainder diagnostic M64 fallback."""

    p8_down_remainder = True

    @cute.jit
    def __call__(
        self,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        scale_component: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        sm_budget = max_active_clusters
        if sm_budget < Int32(1):
            sm_budget = Int32(1)
        self.kernel_dx2(
            cute.recast_tensor(packed_a_storage, cutlass.Uint32),
            scale_storage,
            w13_rp,
            w13_sfb_rp,
            intermediate_u32,
            token_map,
            token_weights,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            alpha,
            input_global_scale,
            trellis_lut,
            expert_rate,
            expert_base,
            scale_component,
            input_k128_tiles,
            intermediate_tiles,
            packed_w13_tiles,
        ).launch(
            grid=(1, 1, sm_budget),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=1,
            preferred_smem_carveout=100,
            use_pdl=bool(getattr(self, "p8_use_pdl", False)),
            stream=stream,
        )

    @cute.kernel
    def kernel_dx2(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        scale_component: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()
        _, _, gdimz = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.dx2_shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        if cutlass.const_expr(getattr(self, "p8_use_pdl", False)):
            cute.arch.griddepcontrol_wait()
        rows_capacity = Int32(token_map.shape[0])
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        source_m_tiles = expert_tile_base[num_experts].to(Int32)
        task_tail = source_m_tiles * intermediate_tiles
        task_slot = Int32(bidz)
        while task_slot < task_tail:
            output_tile = task_slot % intermediate_tiles
            source_m_tile = task_slot // intermediate_tiles
            meta_slot = source_m_tile * intermediate_tiles + output_tile
            expert_idx = task_expert[meta_slot].to(Int32)
            valid_rows = task_valid_rows[meta_slot].to(Int32)
            if valid_rows > Int32(self.tile_m):
                valid_rows = Int32(self.tile_m)
            if valid_rows > Int32(0):
                self._run_task(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    intermediate_u32,
                    token_map,
                    token_weights,
                    alpha,
                    input_global_scale,
                    trellis_lut,
                    scale_component,
                    smem_base,
                    tid,
                    warp_idx,
                    source_m_tile,
                    Int32(0),
                    expert_idx,
                    output_tile,
                    valid_rows,
                    rows_capacity,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    expert_rate,
                    expert_base,
                )
            task_slot += Int32(gdimz)
        if cutlass.const_expr(getattr(self, "p8_use_pdl", False)):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


__all__ = ["P8CoupledPrefillFC1Kernel", "P8CoupledPrefillFC1KernelDX2"]
