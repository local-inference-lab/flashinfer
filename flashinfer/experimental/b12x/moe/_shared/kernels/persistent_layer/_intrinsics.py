# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SM120 PTX and CuTe DSL intrinsics shared by persistent FFN and full-tail layer megakernels."""

from __future__ import annotations

from typing import Tuple

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.math import fmax_f32


# =============================================================================
# Global Memory Loads / Stores (Streaming, Coherent L2, System Push-v2)
# =============================================================================


@dsl_user_op
def ld_global_ef_v8_u32_ro(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32]:
    """256-bit streaming read-only load (L1::no_allocate, L2::evict_first)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def ld_global_ca_v8_u32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32]:
    """256-bit L1+L2 cached global load."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.ca.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def ld_global_ca_v4_u32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """128-bit L1+L2 cached global load."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.ca.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def ld_global_cg_v4_u32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """128-bit L2-coherent global load (bypasses L1)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def ld_global_cg_v4_f32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32]:
    """128-bit L2-coherent global float4 load."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def ld_global_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """32-bit L2-coherent signed integer load."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_ca_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """32-bit L1+L2 cached unsigned integer load."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.ca.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_cg_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """32-bit L2-coherent unsigned integer load."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_cg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """32-bit L2-coherent float load."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_cg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    """64-bit L2-coherent signed integer load."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.s64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_cg_bf16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Load one L2-coherent BF16 scalar and widen to FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b; ld.global.cg.b16 b, [$1]; cvt.f32.bf16 $0, b; }",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_bf16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Load one read-only BF16 scalar via .nc and widen to FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b; ld.global.nc.b16 b, [$1]; cvt.f32.bf16 $0, b; }",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    """Load 64-bit read-only signed integer via .nc."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s64 $0, [$1];",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Load 32-bit read-only signed integer via .nc."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_u32_ro(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Load 32-bit read-only unsigned integer via .nc."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_u16_zext_u32_ro(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Load 16-bit read-only unsigned integer via .nc, zero-extended to u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u16 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_u8_zext_u32_ro(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Load 8-bit read-only unsigned integer via .nc, zero-extended to u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u8 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_f32_ro(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Load 32-bit read-only float via .nc."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_v4_f32_ro(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Load 128-bit read-only float4 via .nc."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def ld_global_nc_v4_u32_ro(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load 128-bit read-only uint4 via .nc."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def ld_global_cs_v4_u32_ro(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """128-bit streaming read-only load."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def ld_global_cs_u32_ro(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """32-bit streaming read-only load."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.u32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_global_cg_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    """32-bit L2-coherent signed integer store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_cg_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    """32-bit L2-coherent unsigned integer store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_cg_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    """32-bit L2-coherent float store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_cg_i64(addr: Int64, val: Int64, *, loc=None, ip=None) -> None:
    """64-bit L2-coherent signed integer store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int64(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.s64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_cg_v4_u32(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """128-bit L2-coherent uint4 store (bypasses L1, matching __stcg)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_cg_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """128-bit L2-coherent float4 store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v4_u32(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """128-bit global uint4 store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v2_u32(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """64-bit global uint2 store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_bf16_from_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    """Convert float32 to BF16 and store 16 bits to global memory."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; st.global.b16 [$0], b; }",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_relaxed_sys_v4_u32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """System-scope relaxed 128-bit Push-v2 peer inbox load (zero MEMBAR.SYS)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.sys.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def st_relaxed_sys_v4_u32(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """System-scope relaxed 128-bit Push-v2 peer inbox store (zero MEMBAR.SYS)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.sys.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# =============================================================================
# Atomics, Synchronization, Barriers, & Warp-Specialized Ring Ops
# =============================================================================


@dsl_user_op
def atom_add_acq_rel_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    """GPU-scope acquire-release atomic add (u32)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atom_add_acq_rel_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    """GPU-scope acquire-release atomic add (s32)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atom_add_relaxed_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    """GPU-scope relaxed atomic add (u32)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.relaxed.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def red_release_gpu_add_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    """GPU-scope release reduction add (no return value)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "red.release.gpu.global.add.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def red_global_add_u64(addr: Int64, val: Int64, *, loc=None, ip=None) -> None:
    """Relaxed GPU-scope 64-bit integer reduction add (for exact fixed-point sums)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int64(val).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.u64 [$0], $1;",
        "l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def red_global_add_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """128-bit global FP32 vector reduction add."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.v4.f32.add [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_acquire_gpu_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """GPU-scope acquire u32 load."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_relaxed_gpu_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """GPU-scope relaxed u32 load (cheap polling before single acquire)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_release_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    """GPU-scope release u32 store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def spin_wait_ge_u32(addr: Int64, target: Uint32, *, loc=None, ip=None) -> None:
    """Relaxed poll until [*addr] >= target, followed by single acquire fence."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(target).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .u32 v;
            .reg .pred p;
        L_spin_ge:
            ld.relaxed.gpu.global.u32 v, [$0];
            setp.lt.u32 p, v, $1;
            @p bra L_spin_ge;
            fence.acquire.gpu;
        }
        """,
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def spin_wait_ge_pair_u32(
    addr0: Int64,
    target0: Uint32,
    addr1: Int64,
    target1: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Relaxed poll until [*addr0] >= target0 AND [*addr1] >= target1, then acquire."""
    llvm.inline_asm(
        None,
        [
            Int64(addr0).ir_value(loc=loc, ip=ip),
            Uint32(target0).ir_value(loc=loc, ip=ip),
            Int64(addr1).ir_value(loc=loc, ip=ip),
            Uint32(target1).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .u32 v0, v1;
            .reg .pred p0, p1, p;
        L_spin_pair:
            ld.relaxed.gpu.global.u32 v0, [$0];
            ld.relaxed.gpu.global.u32 v1, [$2];
            setp.lt.u32 p0, v0, $1;
            setp.lt.u32 p1, v1, $3;
            or.pred p, p0, p1;
            @p bra L_spin_pair;
            fence.acquire.gpu;
        }
        """,
        "l,r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_acquire_gpu(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.acquire.gpu;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bar_sync_named(bar_id: int, num_threads: int, *, loc=None, ip=None) -> None:
    """Named CTA barrier (e.g. bar.sync 1, 128 for 4 consumer warps)."""
    llvm.inline_asm(
        None,
        [],
        f"bar.sync {int(bar_id)}, {int(num_threads)};",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def opt_barrier_i32x4(
    a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> Tuple[Int32, Int32, Int32, Int32]:
    """Zero-instruction optimization barrier to curb cross-job LICM register bloat."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [
            Int32(a).ir_value(loc=loc, ip=ip),
            Int32(b).ir_value(loc=loc, ip=ip),
            Int32(c).ir_value(loc=loc, ip=ip),
            Int32(d).ir_value(loc=loc, ip=ip),
        ],
        "",
        "=r,=r,=r,=r,0,1,2,3",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def mbar_init_u32(smem_u32: Int32, count: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_u32).ir_value(loc=loc, ip=ip),
            Int32(count).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_arrive_u32(smem_u32: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(smem_u32).ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [$0]; }",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_wait_u32(smem_u32: Int32, parity: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_u32).ir_value(loc=loc, ip=ip),
            Uint32(parity).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p;
        L_mbar_wait:
            mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;
            @!p bra L_mbar_wait;
        }
        """,
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_arrive_u32(mbar_u32: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(mbar_u32).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def evict_first_policy_pure(*, loc=None, ip=None) -> Uint64:
    """Pure L2 evict-first policy descriptor (can be hoisted into uniform UR)."""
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
def cp_async16_u32(dst_u32: Int32, src_addr: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(dst_u32).ir_value(loc=loc, ip=ip),
            Int64(src_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async16_ca_u32(dst_u32: Int32, src_addr: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(dst_u32).ir_value(loc=loc, ip=ip),
            Int64(src_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async16_hint_u32(
    dst_u32: Int32, src_addr: Int64, policy: Uint64, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(dst_u32).ir_value(loc=loc, ip=ip),
            Int64(src_addr).ir_value(loc=loc, ip=ip),
            Uint64(policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2;",
        "r,l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async8_hint_u32(
    dst_u32: Int32, src_addr: Int64, policy: Uint64, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(dst_u32).ir_value(loc=loc, ip=ip),
            Int64(src_addr).ir_value(loc=loc, ip=ip),
            Uint64(policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global.L2::cache_hint [$0], [$1], 8, $2;",
        "r,l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async4_u32(dst_u32: Int32, src_addr: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(dst_u32).ir_value(loc=loc, ip=ip),
            Int64(src_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async4_hint_u32(
    dst_u32: Int32, src_addr: Int64, policy: Uint64, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(dst_u32).ir_value(loc=loc, ip=ip),
            Int64(src_addr).ir_value(loc=loc, ip=ip),
            Uint64(policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global.L2::cache_hint [$0], [$1], 4, $2;",
        "r,l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_commit(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_wait_all(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.wait_all;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_wait_group_1(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "cp.async.wait_group 1;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_cg_f32_ro(addr: Int64, *, loc=None, ip=None) -> Float32:
    """32-bit L2-coherent read-only float load (pure, allows ILP batching across loads)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ldmatrix_x4_u32(
    smem_u32: Int32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load 4 8x8 b16 matrices from shared memory using ldmatrix.x4."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(smem_u32).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def ldmatrix_x2_u32(smem_u32: Int32, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    """Load 2 8x8 b16 matrices from shared memory using ldmatrix.x2."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Int32(smem_u32).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.shared::cta.b16 {$0, $1}, [$2];",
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


# =============================================================================
# Push-v2 -0.0 BF16 Sentinel & BF16x2 Packing/Unpacking
# =============================================================================


@dsl_user_op
def unpack_bf16x2_fast(val: Uint32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    """Exact bit-shift BF16x2 -> (f32_lo, f32_hi) conversion."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(val).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 rlo, rhi;
            shl.b32 rlo, $2, 16;
            and.b32 rhi, $2, 0xffff0000;
            mov.b32 $0, rlo;
            mov.b32 $1, rhi;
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
def pack_bf16x2_rn(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Round two f32 values to packed BF16x2 (lo in bits 0..15, hi in 16..31)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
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
def bf_round_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """Round f32 to BF16 and widen back to f32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; cvt.f32.bf16 $0, b; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def bf16x2_nonzero(u: Uint32) -> Uint32:
    """Map +0.0 BF16 lanes (0x0000) to -0.0 (0x8000); all other lanes unchanged."""
    zero_mask = ~(((u & Uint32(0x7FFF7FFF)) + Uint32(0x7FFF7FFF)) | u) & Uint32(
        0x80008000
    )
    return u | zero_mask


@cute.jit
def pack8_nonzero(
    v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    return (
        bf16x2_nonzero(v0),
        bf16x2_nonzero(v1),
        bf16x2_nonzero(v2),
        bf16x2_nonzero(v3),
    )


@cute.jit
def bf16x2_poszero(u: Uint32) -> Uint32:
    """Canonicalize -0.0 BF16 lanes back to +0.0 (0x0000)."""
    z = (~((u & Uint32(0x7FFF7FFF)) + Uint32(0x7FFF7FFF))) & Uint32(0x80008000)
    return u & (~z)


@cute.jit
def pack8_poszero(
    v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    return (
        bf16x2_poszero(v0),
        bf16x2_poszero(v1),
        bf16x2_poszero(v2),
        bf16x2_poszero(v3),
    )


@cute.jit
def v4_has_zero_bf16(v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32) -> Uint32:
    """Return non-zero Uint32 if any of the 8 packed BF16 lanes equals 0x0000."""
    nx = ((v0 & Uint32(0x7FFF7FFF)) + Uint32(0x7FFF7FFF)) | v0
    ny = ((v1 & Uint32(0x7FFF7FFF)) + Uint32(0x7FFF7FFF)) | v1
    nz = ((v2 & Uint32(0x7FFF7FFF)) + Uint32(0x7FFF7FFF)) | v2
    nw = ((v3 & Uint32(0x7FFF7FFF)) + Uint32(0x7FFF7FFF)) | v3
    return (~(nx & ny & nz & nw)) & Uint32(0x80008000)


# =============================================================================
# Conversion, Quantization, MMA, & Branchless Predication Helpers
# =============================================================================


@dsl_user_op
def cvt_e4m3x2_to_f16x2(packed_lo16: Uint32, *, loc=None, ip=None) -> Uint32:
    """Convert low 16 bits holding 2 E4M3 values into packed f16x2 (SM120)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(packed_lo16).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 lo; cvt.u16.u32 lo, $1; cvt.rn.f16x2.e4m3x2 $0, lo; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_e4m3x4_to_f16x2x2(
    packed_u32: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """Convert 4 packed E4M3 bytes in one u32 into two packed f16x2 u32 words."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(packed_u32).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 lo, hi;
            mov.b32 {lo, hi}, $2;
            cvt.rn.f16x2.e4m3x2 $0, lo;
            cvt.rn.f16x2.e4m3x2 $1, hi;
        }
        """,
        "=r,=r,r",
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
def cvt_f32x4_to_e4m3x4(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None
) -> Uint32:
    """Pack four f32 values into four satfinite E4M3 bytes in one u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b16 lo, hi;
                cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;
                cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;
                mov.b32 $0, {lo, hi};
            }
            """,
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mma_mxf8_mxf8_m16n8k32_imm(
    d0: Float32,
    d1: Float32,
    d2: Float32,
    d3: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    sfa: Uint32,
    sfb: Uint32,
    bid_a: int = 0,
    bid_b: int = 0,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """SM120 block-scaled QMMA E4M3 x E4M3 with compile-time byte selectors."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1, sfa, sfb)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (d0, d1, d2, d3)],
        f"""
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
        {{$0, $1, $2, $3}},
        {{$4, $5, $6, $7}},
        {{$8, $9}},
        {{$0, $1, $2, $3}},
        {{$10}}, {{{int(bid_a)}, 0}},
        {{$11}}, {{{int(bid_b)}, 0}};
        """,
        "=f,=f,=f,=f,r,r,r,r,r,r,r,r,0,1,2,3",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def pow2_ceil_ue8m0_and_inv(
    ratio: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Float32]:
    """Compute power-of-2 ceil UE8M0 byte [0..254] and exact bitwise inverse 2^(127-sf)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(ratio).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .u32 bits, exp, inv_bits;
            .reg .pred p_pos, p_hi, p_lo;
            setp.gt.f32 p_pos, $2, 0f00000000;
            mov.b32 bits, $2;
            add.u32 bits, bits, 0x007fffff;
            shr.u32 exp, bits, 23;
            and.b32 exp, exp, 0xff;
            setp.gt.u32 p_hi, exp, 254;
            selp.u32 exp, 254, exp, p_hi;
            setp.lt.u32 p_lo, exp, 1;
            selp.u32 exp, 1, exp, p_lo;
            selp.u32 $0, exp, 0, p_pos;
            sub.u32 inv_bits, 254, exp;
            shl.b32 inv_bits, inv_bits, 23;
            selp.u32 inv_bits, 0x00400000, inv_bits, p_hi;
            selp.u32 inv_bits, inv_bits, 0, p_pos;
            mov.b32 $1, inv_bits;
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
def ue8m0_to_f32(ue8m0_byte: Uint32, *, loc=None, ip=None) -> Float32:
    """Exact bitwise decode of UE8M0 byte e (0 -> 0.0, else 2^(e - 127))."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(ue8m0_byte).ir_value(loc=loc, ip=ip)],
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
def ue8m0_byte_from_word_to_f32(
    word: Uint32, byte_idx: int, *, loc=None, ip=None
) -> Float32:
    """Extract byte `byte_idx` (0..3) from u32 and decode UE8M0 -> f32."""
    shift = int(byte_idx) * 8
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(word).ir_value(loc=loc, ip=ip)],
            f"{{ .reg .u32 b; shr.u32 b, $1, {shift}; and.b32 b, b, 255; shl.b32 b, b, 23; mov.b32 $0, b; }}",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def selp_u32_eq(
    lhs: Int32, rhs: Int32, val_true: Uint32, val_false: Uint32, *, loc=None, ip=None
) -> Uint32:
    """Branchless predicated select: val_true if lhs == rhs else val_false."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(lhs).ir_value(loc=loc, ip=ip),
                Int32(rhs).ir_value(loc=loc, ip=ip),
                Uint32(val_true).ir_value(loc=loc, ip=ip),
                Uint32(val_false).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.eq.s32 p, $1, $2; selp.b32 $0, $3, $4, p; }",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def selp_i32_eq(
    lhs: Int32, rhs: Int32, val_true: Int32, val_false: Int32, *, loc=None, ip=None
) -> Int32:
    """Branchless predicated select for Int32."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(lhs).ir_value(loc=loc, ip=ip),
                Int32(rhs).ir_value(loc=loc, ip=ip),
                Int32(val_true).ir_value(loc=loc, ip=ip),
                Int32(val_false).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.eq.s32 p, $1, $2; selp.s32 $0, $3, $4, p; }",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def selp_patch_byte_eq(
    old_word: Uint32,
    lhs: Int32,
    rhs: Int32,
    clear_mask: Uint32,
    ins: Uint32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Branchless CSF exception patch: (old & clear_mask) | ins if lhs == rhs else old."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(old_word).ir_value(loc=loc, ip=ip),
                Int32(lhs).ir_value(loc=loc, ip=ip),
                Int32(rhs).ir_value(loc=loc, ip=ip),
                Uint32(clear_mask).ir_value(loc=loc, ip=ip),
                Uint32(ins).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred p;
                .reg .b32 patched;
                setp.eq.s32 p, $2, $3;
                and.b32 patched, $1, $4;
                or.b32 patched, patched, $5;
                selp.b32 $0, patched, $1, p;
            }
            """,
            "=r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def rsqrt_approx_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fast_rcp_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """One Newton-Raphson refined reciprocal (~23-bit IEEE accuracy, 0 div.rn, inf/zero safe)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .f32 r, nx, e, nr;
                .reg .pred is_fin;
                rcp.approx.ftz.f32 r, $1;
                neg.f32 nx, $1;
                fma.rn.f32 e, nx, r, 0f3f800000;
                fma.rn.f32 nr, r, e, r;
                setp.eq.f32 is_fin, nr, nr;
                selp.f32 $0, nr, r, is_fin;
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
def fast_sqrt_nonneg_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """Non-negative fast sqrt (maps NaN/<=0 to 0.0)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p;
                .reg .f32 s;
                setp.gt.f32 p, $1, 0f00000000;
                sqrt.approx.f32 s, $1;
                selp.f32 $0, s, 0f00000000, p;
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
def f32_to_i64_rn(val: Float32, *, loc=None, ip=None) -> Int64:
    """Round float32 to signed 64-bit integer (cvt.rni.s64.f32)."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "cvt.rni.s64.f32 $0, $1;",
            "=l,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def i64_to_f32_rn(val: Int64, *, loc=None, ip=None) -> Float32:
    """Convert signed 64-bit integer to float32 (cvt.rn.f32.s64)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(val).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f32.s64 $0, $1;",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def float_order_key(val: Float32, *, loc=None, ip=None) -> Uint32:
    """Monotonic IEEE-754 float -> u32 key for warp redux.sync.max.u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .u32 bits, mask;
                mov.b32 bits, $1;
                shr.u32 mask, bits, 31;
                mul.lo.u32 mask, mask, 0x7fffffff;
                or.b32 mask, mask, 0x80000000;
                xor.b32 $0, bits, mask;
            }
            """,
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def redux_max_u32(val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "redux.sync.max.u32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def redux_min_u32(val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "redux.sync.min.u32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ffs_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    """1-based index of least-significant set bit (0 if mask == 0), matching __ffs."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(mask).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .u32 rev, lz;
                .reg .pred z;
                setp.eq.u32 z, $1, 0;
                brev.b32 rev, $1;
                clz.b32 lz, rev;
                add.u32 lz, lz, 1;
                selp.u32 $0, 0, lz, z;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def warp_reduce_max_f32(val: Float32) -> Float32:
    v = val
    for shift in cutlass.range_constexpr(5):
        off = 16 >> shift
        v = fmax_f32(v, cute.arch.shuffle_sync_bfly(v, offset=off))
    return v


@cute.jit
def warp_reduce_sum_f32(val: Float32) -> Float32:
    v = val
    for shift in cutlass.range_constexpr(5):
        off = 16 >> shift
        v = v + cute.arch.shuffle_sync_bfly(v, offset=off)
    return v


@cute.jit
def quad_max_f32(val: Float32) -> Float32:
    v = fmax_f32(val, cute.arch.shuffle_sync_bfly(val, offset=1))
    return fmax_f32(v, cute.arch.shuffle_sync_bfly(v, offset=2))


@cute.jit
def quad_sum_f32(val: Float32) -> Float32:
    v = val + cute.arch.shuffle_sync_bfly(val, offset=1)
    return v + cute.arch.shuffle_sync_bfly(v, offset=2)


# =============================================================================
# Phase B Attention-Tail PTX Intrinsics (invRoPE, FP16 wo_a MMA, L2 FP32 Red)
# =============================================================================


@dsl_user_op
def cvt_bf16x2_to_f16x2(packed_bf16x2: Uint32, *, loc=None, ip=None) -> Uint32:
    """Convert packed BF16x2 (lo, hi) -> packed FP16x2 (lo, hi) via exact FP32 intermediates."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(packed_bf16x2).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .u32 lo_u, hi_u;
                .reg .f32 f0, f1;
                shl.b32 lo_u, $1, 16;
                and.b32 hi_u, $1, 0xffff0000;
                mov.b32 f0, lo_u;
                mov.b32 f1, hi_u;
                cvt.rn.f16x2.f32 $0, f1, f0;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f16_mma_m16n8k16_f32(
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """SM120 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
        ],
        (
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{$0, $1, $2, $3}, {$8, $9, $10, $11}, {$12, $13}, {$4, $5, $6, $7};"
        ),
        "=f,=f,=f,=f,f,f,f,f,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def red_global_add_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    """Fire-and-forget GPU-scope relaxed global FP32 atomic add (red.global.add.f32)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_cs_u16_zext_u32_ro(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """16-bit streaming read-only load zero-extended to Uint32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.u16 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_global_cg_bf16_from_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    """Round FP32 to BF16 and store via .cg (L2-coherent)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; st.global.cg.b16 [$0], b; }",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_v2_u32(
    smem_addr: Int32, v0: Uint32, v1: Uint32, *, loc=None, ip=None
) -> None:
    """64-bit shared::cta uint2 store."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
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


@dsl_user_op
def ld_shared_v2_u32(smem_addr: Int32, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    """64-bit shared::cta uint2 load."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.u32 {$0, $1}, [$2];",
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
def read_tid_x_barrier(*, loc=None, ip=None) -> Int32:
    """Read %tid.x with a compiler barrier to break cross-phase LICM live ranges."""
    return Int32(
        llvm.inline_asm(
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
    )


@dsl_user_op
def u32_bits_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    """Bitcast Uint32 IEEE-754 representation to Float32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(bits).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_cs_v2_u32_ro(addr: Int64, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    """64-bit streaming read-only load."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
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
def ld_global_nc_v2_u32_ro(addr: Int64, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    """64-bit read-only L1/L2-cached load via .nc."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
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
def ex2_approx_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """Fast hardware base-2 exponential (`ex2.approx.ftz.f32`)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def e8m0_byte_to_f32(sw_u32: Uint32, byte_idx: cutlass.Constexpr) -> Float32:
    """Decode UE8M0 byte ``byte_idx`` (0..3) packed in ``sw_u32`` to FP32 power-of-2."""
    if cutlass.const_expr(byte_idx == 0):
        bits = (sw_u32 << Uint32(23)) & Uint32(0x7F800000)
    elif cutlass.const_expr(byte_idx == 1):
        bits = (sw_u32 << Uint32(15)) & Uint32(0x7F800000)
    elif cutlass.const_expr(byte_idx == 2):
        bits = (sw_u32 << Uint32(7)) & Uint32(0x7F800000)
    else:
        bits = (sw_u32 >> Uint32(1)) & Uint32(0x7F800000)
    return u32_bits_to_f32(bits)


@dsl_user_op
def f32_to_tf32(val: Float32, *, loc=None, ip=None) -> Uint32:
    """Round FP32 to TF32 bit representation (`cvt.rn.tf32.f32`)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "cvt.rn.tf32.f32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_tf32_lo(val: Float32, hi: Uint32, *, loc=None, ip=None) -> Uint32:
    """Compute low-order residual TF32 representation `cvt.rn.tf32(val - hi)` for 2-pass FP32 precision."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Uint32(hi).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .f32 h, d; mov.b32 h, $2; sub.rn.f32 d, $1, h; cvt.rn.tf32.f32 $0, d; }",
            "=r,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def tf32_mma_m16n8k8_f32(
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """SM120 mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
        ],
        (
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{$0, $1, $2, $3}, {$8, $9, $10, $11}, {$12, $13}, {$4, $5, $6, $7};"
        ),
        "=f,=f,=f,=f,f,f,f,f,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )
