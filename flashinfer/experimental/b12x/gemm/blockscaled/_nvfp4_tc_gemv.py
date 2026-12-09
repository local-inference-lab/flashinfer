"""Single-launch SM120a/SM121a NVFP4 A16 Tensor-Core GEMV for up to 32 BF16 rows.

Streams packed E2M1 weights (`[N, K // 2]` uint8) + F8_128x4 E4M3 block scales
(group=16) directly from global memory without repacking, dequantizes 8 weights
per quarter-step on-the-fly with native SM120a PTX (``cvt.rn.bf16x2.e2m1x2`` +
``cvt.rn.bf16x2.e4m3x2`` + ``mul.bf16x2`` — lossless in BF16 because every
finite E2M1 * E4M3 product is exact in BF16), and contracts against up to
4x8 = 32 BF16 activation rows via ``bf16_mma_m16n8k16_f32``.

Weight chunks of K=256 use 256-bit ``L1::no_allocate.L2::evict_first`` streaming
loads (falling back to 2x128-bit when the weight pointer is only 16-byte
aligned) so single-use weights do not evict live BF16 activations or shared
scale tiles from L1/L2, while activation loads use ``L1::evict_last``.

Two CTA layouts share the same launch/epilogue contract:
- ``n_per_cta in (16, 32)``: 2D warp-tiled K-warp layout (``warps_n = n_per_cta
  // 16`` x ``warps_k``, zero barriers in the K-loop) with 256-bit
  (``chunk_k=256``), 128-bit (``chunk_k=128``), or 64-bit (``chunk_k=64``)
  weight loads. Supports arbitrary ``K % 256 == 0`` (including non-power-of-two
  K such as 5376 = 21 x 256) and uneven ``split_k`` partitioning.
- ``n_per_cta == 64``: 4-N-warp CTA (128 threads, 16 output rows per warp) with
  2-stage bank-conflict-free shared-memory activation staging, cutting L2
  activation traffic 4x and keeping register pressure low across ``M = 1..32``.

The scalar FP32 ``global_scale`` (or its reciprocal when
``alpha_reciprocal=True``) is applied in FP32 in the epilogue before rounding to
BF16, matching ``DenseGemmKernel(weight_only="nvfp4")``.

When ``split_k > 1``, the launch grid is ``(split_k, n_blocks, 1)`` so all
K-splits of an N-tile execute adjacently in L2; FP32 partials are written to
caller-provided workspace scratch with coalesced 128-bit L2-coherent vector
stores/loads and reduced inside the same launch by the last arriving CTA per
N-tile using self-clearing persistent flags, eliminating both a separate
SplitKReduce kernel and per-call flag memsets.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
from b12x._lib.utils.dsmem import (
    device_cluster_launch_supported,
    sm120_dsmem_cluster_feasible,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_noalloc_evict_first_v8_b32,
    ld_global_nc_v4_u32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    zero_u32_async,
)
from b12x._lib.utils.pointers import make_ptr

NVFP4_TC_GEMV_MAX_ROWS = 32
_LANES = 32


def _smem_allocator():
    memory_mod = getattr(cutlass, "memory", None)
    if memory_mod is not None and hasattr(memory_mod, "SmemAllocator"):
        return memory_mod.SmemAllocator()
    return cutlass.utils.SmemAllocator()


def nvfp4_tc_gemv_partials_bytes(
    num_tokens: int, out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    if int(split_k) <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    n_tiles = n_per_cta // 16
    n_blocks = (int(out_features) + n_per_cta - 1) // n_per_cta
    m_tiles = (int(num_tokens) + 7) // 8
    return align_up(
        n_blocks * int(split_k) * n_tiles * m_tiles * 128 * 4,
        SCRATCH_ALIGN_BYTES,
    )


def nvfp4_tc_gemv_flags_bytes(
    out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    if int(split_k) <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    return ((int(out_features) + n_per_cta - 1) // n_per_cta) * 4


def nvfp4_tc_gemv_workspace_bytes(
    num_tokens: int, out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    """Return total caller-owned scratch bytes (256B-aligned partials + flags)."""
    if int(split_k) <= 1:
        return 0
    return nvfp4_tc_gemv_partials_bytes(
        num_tokens, out_features, split_k, n_per_cta
    ) + align_up(
        nvfp4_tc_gemv_flags_bytes(out_features, split_k, n_per_cta),
        SCRATCH_ALIGN_BYTES,
    )


def _uses_strided_k256(
    padded_k: int, split_k: int, mma_warps: int, n_per_cta: int
) -> bool:
    """Return whether K=256 strided warp assignment should handle uneven splits or K."""
    if n_per_cta == 64 or padded_k % 256 != 0:
        return False
    chunks_total = padded_k // 256
    if chunks_total < split_k:
        return False
    if padded_k % (256 * split_k) != 0:
        return True
    chunks_per_split = chunks_total // split_k
    if chunks_per_split % mma_warps == 0:
        return False
    if chunks_per_split < mma_warps:
        return True
    if split_k == 1 and ((padded_k // 128) % mma_warps != 0):
        return True
    return False


def effective_nvfp4_tc_gemv_chunk_k(
    padded_k: int, split_k: int, mma_warps: int, n_per_cta: int = 16
) -> int:
    padded_k = int(padded_k)
    split_k = int(split_k)
    mma_warps = int(mma_warps)
    n_per_cta = int(n_per_cta)
    if n_per_cta == 64:
        if padded_k % (256 * split_k) == 0:
            return 256
        if padded_k % (128 * split_k) == 0:
            return 128
        return 64
    if padded_k % (256 * split_k) == 0:
        chunks_256 = (padded_k // 256) // split_k
        if chunks_256 % mma_warps == 0:
            return 256
    if _uses_strided_k256(padded_k, split_k, mma_warps, n_per_cta):
        return 256
    if padded_k % (128 * split_k) == 0:
        chunks_128 = (padded_k // 128) // split_k
        if chunks_128 % mma_warps == 0:
            return 128
    return 64


def effective_nvfp4_tc_gemv_warps(
    padded_k: int, split_k: int, mma_warps: int, n_per_cta: int = 16
) -> int:
    padded_k = int(padded_k)
    split_k = int(split_k)
    mma_warps = int(mma_warps)
    n_per_cta = int(n_per_cta)
    if n_per_cta == 64:
        return 4
    if _uses_strided_k256(padded_k, split_k, mma_warps, n_per_cta):
        max_warps = 16 // (n_per_cta // 16)
        return min(mma_warps, max_warps)
    chunk_k = effective_nvfp4_tc_gemv_chunk_k(padded_k, split_k, mma_warps, n_per_cta)
    chunks_per_split = (padded_k // chunk_k) // split_k
    w = min(mma_warps, chunks_per_split)
    while chunks_per_split % w != 0:
        w -= 1
    return w


@dsl_user_op
def _e4m3_to_bf16x2_sm120(scale_byte: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 sf;
                .reg .b32 sf_pair;
                shl.b32 sf_pair, $1, 8;
                or.b32 sf_pair, $1, sf_pair;
                cvt.u16.u32 sf, sf_pair;
                cvt.rn.bf16x2.e4m3x2 $0, sf;
            }""",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3x2_to_bf16x2_pair_sm120(scale_u16: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(scale_u16).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 sf;
            .reg .b32 both;
            cvt.u16.u32 sf, $2;
            cvt.rn.bf16x2.e4m3x2 both, sf;
            prmt.b32 $0, both, both, 0x1010;
            prmt.b32 $1, both, both, 0x3232;
        }""",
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
def _e4m3x4_to_bf16x2_quad_sm120(scale_u32: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(scale_u32).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 s01, s23;
            .reg .b32 b01, b23;
            mov.b32 {s01, s23}, $4;
            cvt.rn.bf16x2.e4m3x2 b01, s01;
            cvt.rn.bf16x2.e4m3x2 b23, s23;
            prmt.b32 $0, b01, b01, 0x1010;
            prmt.b32 $1, b01, b01, 0x3232;
            prmt.b32 $2, b23, b23, 0x1010;
            prmt.b32 $3, b23, b23, 0x3232;
        }""",
        "=r,=r,=r,=r,r",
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
def _e2m1x8_scaled_to_bf16x2x4_sm120(
    packed8: Uint32, factors_bf16x2: Uint32, *, loc=None, ip=None
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(packed8).ir_value(loc=loc, ip=ip),
            Uint32(factors_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 t1, t2, t3;
            .reg .b32 v0, v1, v2, v3;
            shr.u32 t1, $4, 8;
            shr.u32 t2, $4, 16;
            shr.u32 t3, $4, 24;
            cvt.u8.u32 b0, $4;
            cvt.u8.u32 b1, t1;
            cvt.u8.u32 b2, t2;
            cvt.u8.u32 b3, t3;
            cvt.rn.bf16x2.e2m1x2 v0, b0;
            cvt.rn.bf16x2.e2m1x2 v1, b1;
            cvt.rn.bf16x2.e2m1x2 v2, b2;
            cvt.rn.bf16x2.e2m1x2 v3, b3;
            mul.bf16x2 $0, v0, $5;
            mul.bf16x2 $1, v1, $5;
            mul.bf16x2 $2, v2, $5;
            mul.bf16x2 $3, v3, $5;
        }""",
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
def _ld_global_nc_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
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
def _ld_global_nc_u16(addr: Int64, *, loc=None, ip=None) -> Uint32:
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
def _ld_global_nc_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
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
def _ld_global_nc_v2_u32(addr: Int64, *, loc=None, ip=None):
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
def _ld_global_nc_evict_last_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::evict_last.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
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
def _ld_global_nc_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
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
def _ld_global_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u8 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u16(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u16 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_noalloc_evict_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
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
def _ld_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_v4_u32(
    addr: Uint32, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Uint32(addr).ir_value(loc=loc, ip=ip),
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
def _ld_shared_v4_u32(addr: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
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
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_shared_v4_f32(
    addr: Uint32,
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
            Uint32(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_f32(addr: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Uint32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=False,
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
def _st_global_wb_v4_f32(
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
        "st.global.wb.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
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
def _atomic_add_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_release_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.release.gpu.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _f8_128x4_offset(row: Int32, g: Int32, k_blocks4: cutlass.Constexpr[int]) -> Int64:
    tile_r = row >> Int32(7)
    tile_k = g >> Int32(2)
    r_in = row & Int32(127)
    return (
        (Int64(tile_r) * Int64(k_blocks4) + Int64(tile_k)) * Int64(32)
        + Int64(r_in & Int32(31))
    ) * Int64(16) + Int64((r_in >> Int32(5)) * Int32(4) + (g & Int32(3)))


@cute.jit
def _load_weight_chunk(
    w_row: Int64,
    w_off: Int64,
    chunk_k: cutlass.Constexpr[int],
    aligned32: cutlass.Constexpr[bool],
    coherent: cutlass.Constexpr[bool] = False,
):
    addr = w_row + w_off
    if cutlass.const_expr(coherent):
        if cutlass.const_expr(chunk_k == 256):
            if cutlass.const_expr(aligned32):
                return _ld_global_noalloc_evict_v8_u32(addr)
            p0, p1, p2, p3 = ld_global_v4_u32(addr)
            p4, p5, p6, p7 = ld_global_v4_u32(addr + Int64(16))
            return (p0, p1, p2, p3, p4, p5, p6, p7)
        if cutlass.const_expr(chunk_k == 128):
            return ld_global_v4_u32(addr)
        return ld_global_v2_u32(addr)
    if cutlass.const_expr(chunk_k == 256):
        if cutlass.const_expr(aligned32):
            return ld_global_nc_noalloc_evict_first_v8_b32(addr)
        p0, p1, p2, p3 = ld_global_nc_v4_u32(addr)
        p4, p5, p6, p7 = ld_global_nc_v4_u32(addr + Int64(16))
        return (p0, p1, p2, p3, p4, p5, p6, p7)
    if cutlass.const_expr(chunk_k == 128):
        return ld_global_nc_v4_u32(addr)
    return _ld_global_nc_v2_u32(addr)


@cute.jit
def _load_scale_chunk(
    s_base: Int64,
    row: Int32,
    g0: Int32,
    k_blocks4: cutlass.Constexpr[int],
    chunk_k: cutlass.Constexpr[int],
    coherent: cutlass.Constexpr[bool] = False,
):
    s_addr = s_base + _f8_128x4_offset(row, g0, k_blocks4)
    if cutlass.const_expr(coherent):
        if cutlass.const_expr(chunk_k == 256):
            return _e4m3x4_to_bf16x2_quad_sm120(_ld_global_u32(s_addr))
        if cutlass.const_expr(chunk_k == 128):
            return _e4m3x2_to_bf16x2_pair_sm120(_ld_global_u16(s_addr))
        return (_e4m3_to_bf16x2_sm120(_ld_global_u8(s_addr)),)
    if cutlass.const_expr(chunk_k == 256):
        return _e4m3x4_to_bf16x2_quad_sm120(_ld_global_nc_u32(s_addr))
    if cutlass.const_expr(chunk_k == 128):
        return _e4m3x2_to_bf16x2_pair_sm120(_ld_global_nc_u16(s_addr))
    return (_e4m3_to_bf16x2_sm120(_ld_global_nc_u8(s_addr)),)


@cute.jit
def _load_scale_k256_addr(
    s_addr: Int64,
    coherent: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(coherent):
        return _e4m3x4_to_bf16x2_quad_sm120(_ld_global_u32(s_addr))
    return _e4m3x4_to_bf16x2_quad_sm120(_ld_global_nc_u32(s_addr))


class NVFP4MultiRowTCGemvKernel:
    """Single-launch SM120a/SM121a NVFP4 A16 Tensor-Core GEMV for M <= 32 (N=16, 32, or 64/CTA)."""

    def __init__(
        self,
        n: int,
        in_features: int,
        padded_k: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 4,
        n_per_cta: int = 16,
        alpha_reciprocal: bool = False,
        use_pdl: bool = False,
        use_dsmem: bool = False,
    ):
        self.n = int(n)
        self.in_features = int(in_features)
        self.k = int(padded_k)
        self.packed_k = self.k // 2
        self.max_m_tiles = int(max_m_tiles)
        self.max_m = self.max_m_tiles * 8
        self.split_k = int(split_k)
        self.n_per_cta = int(n_per_cta)
        self.alpha_reciprocal = bool(alpha_reciprocal)
        self.use_pdl = bool(use_pdl)
        self.use_dsmem = (
            bool(use_dsmem) and (self.split_k > 1) and (self.n_per_cta != 64)
        )
        if self.n_per_cta not in (16, 32, 64):
            raise ValueError(
                f"NVFP4 TC-GEMV requires n_per_cta in (16, 32, 64), got {self.n_per_cta}"
            )
        self.n_tiles = self.n_per_cta // 16
        self.n_blocks = (self.n + self.n_per_cta - 1) // self.n_per_cta
        self.k_blocks4 = (self.k // 16 + 3) // 4
        if self.k % 64 != 0:
            raise ValueError(
                f"NVFP4 TC-GEMV requires padded_k={self.k} divisible by 64"
            )
        if self.k % (64 * self.split_k) != 0 and not (
            self.n_per_cta in (16, 32)
            and self.k % 256 == 0
            and (self.k // 256) >= self.split_k
        ):
            raise ValueError(
                f"NVFP4 TC-GEMV requires padded_k={self.k} divisible by 64*split_k "
                f"(or 256-aligned with padded_k//256 >= split_k={self.split_k})"
            )
        if self.in_features % 8 != 0 or self.in_features > self.k:
            raise ValueError("NVFP4 TC-GEMV requires 8-aligned in_features <= padded_k")
        self.chunk_k = effective_nvfp4_tc_gemv_chunk_k(
            self.k, self.split_k, warps, self.n_per_cta
        )
        self.quarters = self.chunk_k // 32
        self.n_warp_mode = self.n_per_cta == 64
        self.warps_k = effective_nvfp4_tc_gemv_warps(
            self.k, self.split_k, warps, self.n_per_cta
        )
        self.warps_n = 4 if self.n_warp_mode else self.n_tiles
        self.warps = 4 if self.n_warp_mode else (self.warps_n * self.warps_k)
        self.chunks_total = self.k // self.chunk_k
        self.chunks_per_split = self.chunks_total // self.split_k
        self.exact_one_cpw = (not self.n_warp_mode) and (
            self.chunks_total == self.split_k * self.warps_k
        )
        # 2-stage SMEM activation tile for n_warp_mode: [2, quarters, max_m, 4 quads, 4 u32].
        self.stage_u32s = self.quarters * self.max_m * 4 * 4

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        if self.n_warp_mode:
            SharedStorage.__annotations__ = {
                "x_smem": cute.struct.Align[
                    cute.struct.MemRange[Uint32, 2 * self.stage_u32s],
                    16,
                ],
                "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
            }
        else:
            SharedStorage.__annotations__ = {
                "partials": cute.struct.Align[
                    cute.struct.MemRange[
                        Float32,
                        self.warps * _LANES * 4 * self.max_m_tiles,
                    ],
                    16,
                ],
                "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
            }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        global_scale: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        x_t = cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),)))
        out_t = cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),)))
        if cutlass.const_expr(self.split_k > 1):
            grid = (self.split_k, self.n_blocks, 1)
        else:
            grid = (self.n_blocks, 1, 1)
        launch_kwargs = dict(
            grid=grid,
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_kwargs["cluster"] = (self.split_k, 1, 1)
        if cutlass.const_expr(self.n_warp_mode):
            self.kernel_nwarp(
                x_t,
                w_u8,
                s_u8,
                global_scale,
                out_t,
                scratch,
                flags,
                rows,
                x_stride_elems,
            ).launch(**launch_kwargs)
        else:
            self.kernel_kwarp(
                x_t,
                w_u8,
                s_u8,
                global_scale,
                out_t,
                scratch,
                flags,
                rows,
                x_stride_elems,
            ).launch(**launch_kwargs)

    @cute.jit
    def _mma_kwarp_chunk(
        self,
        acc: cute.Tensor,
        wa_row: Int64,
        wb_row: Int64,
        s_base: Int64,
        sa_row: Int64,
        sb_row: Int64,
        row_a: Int32,
        row_b: Int32,
        chunk: Int32,
        x_base: Int64,
        x_row_stride_bytes: Int64,
        group: Int32,
        quad: Int32,
        rows: Int32,
        aligned32: cutlass.Constexpr[bool],
    ):
        k_col = chunk * Int32(self.chunk_k) + quad * Int32(self.chunk_k // 4)
        w_off = Int64(k_col >> Int32(1))
        pa = _load_weight_chunk(wa_row, w_off, self.chunk_k, aligned32, self.use_pdl)
        pb = _load_weight_chunk(wb_row, w_off, self.chunk_k, aligned32, self.use_pdl)
        if cutlass.const_expr(self.chunk_k == 256):
            s_off = Int64(chunk) * Int64(2048)
            sa = _load_scale_k256_addr(sa_row + s_off, self.use_pdl)
            sb = _load_scale_k256_addr(sb_row + s_off, self.use_pdl)
        else:
            g0 = chunk * Int32(self.chunk_k // 16) + quad * Int32(self.chunk_k // 64)
            sa = _load_scale_chunk(
                s_base, row_a, g0, self.k_blocks4, self.chunk_k, self.use_pdl
            )
            sb = _load_scale_chunk(
                s_base, row_b, g0, self.k_blocks4, self.chunk_k, self.use_pdl
            )
        x_off = Int64(k_col) * Int64(2)
        for q in cutlass.range_constexpr(self.quarters):
            wa0, wa1, wa2, wa3 = _e2m1x8_scaled_to_bf16x2x4_sm120(pa[q], sa[q // 2])
            wb0, wb1, wb2, wb3 = _e2m1x8_scaled_to_bf16x2x4_sm120(pb[q], sb[q // 2])
            k_q = k_col + Int32(q * 8)
            q_off = x_off + Int64(q * 16)
            if cutlass.const_expr(self.in_features < self.k):
                if k_q >= Int32(self.in_features):
                    wa0, wa1, wa2, wa3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    wb0, wb1, wb2, wb3 = (
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                token = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                px = x_base + Int64(token) * x_row_stride_bytes + q_off
                x0 = Uint32(0)
                x1 = Uint32(0)
                x2 = Uint32(0)
                x3 = Uint32(0)
                if cutlass.const_expr(self.in_features == self.k) or k_q < Int32(
                    self.in_features
                ):
                    if cutlass.const_expr(self.use_pdl):
                        x0, x1, x2, x3 = ld_global_v4_u32(px)
                    else:
                        x0, x1, x2, x3 = _ld_global_nc_evict_last_v4_u32(px)
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    acc[mt, 0],
                    acc[mt, 1],
                    acc[mt, 2],
                    acc[mt, 3],
                    wa0,
                    wb0,
                    wa1,
                    wb1,
                    x0,
                    x1,
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0,
                    a1,
                    a2,
                    a3,
                    wa2,
                    wb2,
                    wa3,
                    wb3,
                    x2,
                    x3,
                )
                acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.jit
    def _run_nwarp_loop(
        self,
        acc: cute.Tensor,
        x_smem_ptr: Uint32,
        stage_bytes: Uint32,
        split_chunk_base: Int32,
        wa_row: Int64,
        wb_row: Int64,
        s_base: Int64,
        sa_row: Int64,
        sb_row: Int64,
        row_a: Int32,
        row_b: Int32,
        x_base: Int64,
        x_row_stride_bytes: Int64,
        tid: Int32,
        group: Int32,
        quad: Int32,
        rows: Int32,
        aligned32: cutlass.Constexpr[bool],
    ):
        n_threads = self.warps * _LANES
        kv_per_row = self.chunk_k // 8
        total_vecs = self.max_m * kv_per_row
        iters_x = (total_vecs + n_threads - 1) // n_threads
        q_mask = self.quarters - 1
        q_shift = 3 if self.quarters == 8 else 2 if self.quarters == 4 else 1

        for step in cutlass.range(self.chunks_per_split, unroll=1):
            stage = Uint32(step & Int32(1))
            s_off_base = x_smem_ptr + stage * stage_bytes
            chunk = split_chunk_base + step
            k_base = chunk * Int32(self.chunk_k)

            for xi in cutlass.range_constexpr(iters_x):
                vidx = tid + Int32(xi * n_threads)
                if cutlass.const_expr(total_vecs % n_threads == 0) or vidx < Int32(
                    total_vecs
                ):
                    xr = vidx // Int32(kv_per_row)
                    xkv = vidx % Int32(kv_per_row)
                    k_q = k_base + xkv * Int32(8)
                    vx0, vx1, vx2, vx3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if cutlass.const_expr(self.in_features == self.k) or k_q < Int32(
                        self.in_features
                    ):
                        tok = cutlass.min(xr, rows - Int32(1))
                        px = (
                            x_base
                            + Int64(tok) * x_row_stride_bytes
                            + Int64(k_q) * Int64(2)
                        )
                        if cutlass.const_expr(self.use_pdl):
                            vx0, vx1, vx2, vx3 = ld_global_v4_u32(px)
                        else:
                            vx0, vx1, vx2, vx3 = _ld_global_nc_evict_last_v4_u32(px)
                    xqd = xkv >> Int32(q_shift)
                    xq = xkv & Int32(q_mask)
                    sm_off = Uint32(
                        ((xq * Int32(self.max_m) + xr) * Int32(4) + xqd) * Int32(16)
                    )
                    _st_shared_v4_u32(s_off_base + sm_off, vx0, vx1, vx2, vx3)

            k_col = k_base + quad * Int32(self.chunk_k // 4)
            w_off = Int64(k_col >> Int32(1))
            pa = _load_weight_chunk(
                wa_row, w_off, self.chunk_k, aligned32, self.use_pdl
            )
            pb = _load_weight_chunk(
                wb_row, w_off, self.chunk_k, aligned32, self.use_pdl
            )
            if cutlass.const_expr(self.chunk_k == 256):
                s_off = Int64(chunk) * Int64(2048)
                sa = _load_scale_k256_addr(sa_row + s_off, self.use_pdl)
                sb = _load_scale_k256_addr(sb_row + s_off, self.use_pdl)
            else:
                g0 = chunk * Int32(self.chunk_k // 16) + quad * Int32(
                    self.chunk_k // 64
                )
                sa = _load_scale_chunk(
                    s_base, row_a, g0, self.k_blocks4, self.chunk_k, self.use_pdl
                )
                sb = _load_scale_chunk(
                    s_base, row_b, g0, self.k_blocks4, self.chunk_k, self.use_pdl
                )

            cute.arch.sync_threads()

            for q in cutlass.range_constexpr(self.quarters):
                wa0, wa1, wa2, wa3 = _e2m1x8_scaled_to_bf16x2x4_sm120(pa[q], sa[q // 2])
                wb0, wb1, wb2, wb3 = _e2m1x8_scaled_to_bf16x2x4_sm120(pb[q], sb[q // 2])
                if cutlass.const_expr(self.in_features < self.k):
                    k_q = k_col + Int32(q * 8)
                    if k_q >= Int32(self.in_features):
                        wa0, wa1, wa2, wa3 = (
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                        wb0, wb1, wb2, wb3 = (
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    xr = Int32(mt * 8) + group
                    sm_off = Uint32(
                        ((Int32(q) * Int32(self.max_m) + xr) * Int32(4) + quad)
                        * Int32(16)
                    )
                    x0, x1, x2, x3 = _ld_shared_v4_u32(s_off_base + sm_off)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        acc[mt, 0],
                        acc[mt, 1],
                        acc[mt, 2],
                        acc[mt, 3],
                        wa0,
                        wb0,
                        wa1,
                        wb1,
                        x0,
                        x1,
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0,
                        a1,
                        a2,
                        a3,
                        wa2,
                        wb2,
                        wa3,
                        wb3,
                        x2,
                        x3,
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.kernel
    def kernel_nwarp(
        self,
        x: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        global_scale: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.split_k > 1):
            k_split = Int32(bx)
            n_tile = Int32(by)
        else:
            n_tile = Int32(bx)
            k_split = Int32(0)

        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4
        first_n = n_tile * Int32(self.n_per_cta)
        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        x_base = get_ptr_as_int64(x, Int64(0))
        x_row_stride_bytes = x_stride_elems * Int64(2)
        split_chunk_base = k_split * Int32(self.chunks_per_split)

        storage = _smem_allocator().allocate(self._shared_storage_cls())
        x_smem_ptr = shared_ptr_to_u32(storage.x_smem.data_ptr())
        stage_bytes = Uint32(self.stage_u32s * 4)

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        row_a = cutlass.min(first_n + warp * Int32(16) + group, Int32(self.n - 1))
        row_b = cutlass.min(
            first_n + warp * Int32(16) + group + Int32(8), Int32(self.n - 1)
        )
        wa_row = w_base + Int64(row_a) * Int64(self.packed_k)
        wb_row = w_base + Int64(row_b) * Int64(self.packed_k)
        sa_row = s_base + _f8_128x4_offset(row_a, quad * Int32(4), self.k_blocks4)
        sb_row = s_base + _f8_128x4_offset(row_b, quad * Int32(4), self.k_blocks4)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # Coherent loads under consumer PDL prevent ptxas from emitting
        # LDG.E.CONSTANT (ld.global.nc) and hoisting reads above ACQBULK.
        alpha_val = (
            _ld_global_f32(Int64(global_scale.toint()))
            if cutlass.const_expr(self.use_pdl)
            else _ld_global_nc_f32(Int64(global_scale.toint()))
        )
        if cutlass.const_expr(self.alpha_reciprocal):
            alpha_val = Float32(1.0) / alpha_val

        if cutlass.const_expr(self.chunk_k == 256):
            if (w_base & Int64(31)) == Int64(0):
                self._run_nwarp_loop(
                    acc,
                    x_smem_ptr,
                    stage_bytes,
                    split_chunk_base,
                    wa_row,
                    wb_row,
                    s_base,
                    sa_row,
                    sb_row,
                    row_a,
                    row_b,
                    x_base,
                    x_row_stride_bytes,
                    Int32(tid),
                    group,
                    quad,
                    rows,
                    True,
                )
            else:
                self._run_nwarp_loop(
                    acc,
                    x_smem_ptr,
                    stage_bytes,
                    split_chunk_base,
                    wa_row,
                    wb_row,
                    s_base,
                    sa_row,
                    sb_row,
                    row_a,
                    row_b,
                    x_base,
                    x_row_stride_bytes,
                    Int32(tid),
                    group,
                    quad,
                    rows,
                    False,
                )
        else:
            self._run_nwarp_loop(
                acc,
                x_smem_ptr,
                stage_bytes,
                split_chunk_base,
                wa_row,
                wb_row,
                s_base,
                sa_row,
                sb_row,
                row_a,
                row_b,
                x_base,
                x_row_stride_bytes,
                Int32(tid),
                group,
                quad,
                rows,
                False,
            )

        if cutlass.const_expr(self.split_k == 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                for e in cutlass.range_constexpr(4):
                    feature = first_n + warp * Int32(16) + group + (8 if e >= 2 else 0)
                    row = Int32(mt * 8) + quad * 2 + (e % 2)
                    if feature < self.n and row < rows:
                        out[Int64(row) * Int64(self.n) + Int64(feature)] = (
                            acc[mt, e] * alpha_val
                        ).to(BFloat16)
        else:
            tile_elems = self.n_tiles * self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * self.split_k + Int64(k_split)) * tile_elems
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                slot_idx = warp * Int32(self.max_m_tiles) + Int32(mt)
                vaddr = scratch_base + (
                    sbase + Int64((slot_idx * _LANES + lane) * 4)
                ) * Int64(4)
                _st_global_wb_v4_f32(
                    vaddr, acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                )
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(n_tile) * self.split_k * tile_elems
                f_lo = first_n + warp * Int32(16) + group
                f_hi = f_lo + Int32(8)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = warp * Int32(self.max_m_tiles) + Int32(mt)
                    s0 = Float32(0.0)
                    s1 = Float32(0.0)
                    s2 = Float32(0.0)
                    s3 = Float32(0.0)
                    lane_off = Int64((slot_idx * _LANES + lane) * 4)
                    for sp in cutlass.range_constexpr(self.split_k):
                        raddr = scratch_base + (
                            tbase + Int64(sp) * tile_elems + lane_off
                        ) * Int64(4)
                        v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                        s0 = s0 + v0
                        s1 = s1 + v1
                        s2 = s2 + v2
                        s3 = s3 + v3
                    r0 = Int32(mt * 8) + quad * 2
                    r1 = r0 + 1
                    if f_lo < self.n:
                        if r0 < rows:
                            out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = (
                                s0 * alpha_val
                            ).to(BFloat16)
                        if r1 < rows:
                            out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = (
                                s1 * alpha_val
                            ).to(BFloat16)
                    if f_hi < self.n:
                        if r0 < rows:
                            out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = (
                                s2 * alpha_val
                            ).to(BFloat16)
                        if r1 < rows:
                            out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = (
                                s3 * alpha_val
                            ).to(BFloat16)
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))

    @cute.jit
    def _run_kwarp_k_range(
        self,
        acc: cute.Tensor,
        wa_row: Int64,
        wb_row: Int64,
        s_base: Int64,
        sa_row: Int64,
        sb_row: Int64,
        row_a: Int32,
        row_b: Int32,
        k_split: Int32,
        wk: Int32,
        x_base: Int64,
        x_row_stride_bytes: Int64,
        group: Int32,
        quad: Int32,
        rows: Int32,
        aligned32: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(self.exact_one_cpw):
            chunk = k_split * Int32(self.warps_k) + wk
            self._mma_kwarp_chunk(
                acc,
                wa_row,
                wb_row,
                s_base,
                sa_row,
                sb_row,
                row_a,
                row_b,
                chunk,
                x_base,
                x_row_stride_bytes,
                group,
                quad,
                rows,
                aligned32,
            )
        else:
            if cutlass.const_expr(self.split_k == 1):
                start_c = Int32(0)
                end_c = Int32(self.chunks_total)
            else:
                base_c = Int32(self.chunks_total // self.split_k)
                rem_c = Int32(self.chunks_total % self.split_k)
                start_c = k_split * base_c + cutlass.min(k_split, rem_c)
                end_c = start_c + base_c + (Int32(1) if k_split < rem_c else Int32(0))
            chunk = start_c + wk
            while chunk < end_c:
                self._mma_kwarp_chunk(
                    acc,
                    wa_row,
                    wb_row,
                    s_base,
                    sa_row,
                    sb_row,
                    row_a,
                    row_b,
                    chunk,
                    x_base,
                    x_row_stride_bytes,
                    group,
                    quad,
                    rows,
                    aligned32,
                )
                chunk = chunk + Int32(self.warps_k)

    @cute.kernel
    def kernel_kwarp(
        self,
        x: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        global_scale: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.split_k > 1):
            k_split = Int32(bx)
            n_tile = Int32(by)
        else:
            n_tile = Int32(bx)
            k_split = Int32(0)

        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        wn = warp // Int32(self.warps_k)
        wk = warp % Int32(self.warps_k)
        group = lane // 4
        quad = lane % 4

        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        x_base = get_ptr_as_int64(x, Int64(0))
        x_row_stride_bytes = x_stride_elems * Int64(2)

        storage = _smem_allocator().allocate(self._shared_storage_cls())
        p_smem = shared_ptr_to_u32(storage.partials.data_ptr())
        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        alpha_val = (
            _ld_global_f32(Int64(global_scale.toint()))
            if cutlass.const_expr(self.use_pdl)
            else _ld_global_nc_f32(Int64(global_scale.toint()))
        )
        if cutlass.const_expr(self.alpha_reciprocal):
            alpha_val = Float32(1.0) / alpha_val

        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        first_n = n_tile * Int32(self.n_per_cta) + wn * Int32(16)
        row_a = cutlass.min(first_n + group, Int32(self.n - 1))
        row_b = cutlass.min(first_n + group + Int32(8), Int32(self.n - 1))
        wa_row = w_base + Int64(row_a) * Int64(self.packed_k)
        wb_row = w_base + Int64(row_b) * Int64(self.packed_k)
        sa_row = s_base + _f8_128x4_offset(row_a, quad * Int32(4), self.k_blocks4)
        sb_row = s_base + _f8_128x4_offset(row_b, quad * Int32(4), self.k_blocks4)

        if cutlass.const_expr(self.chunk_k == 256):
            if (w_base & Int64(31)) == Int64(0):
                self._run_kwarp_k_range(
                    acc,
                    wa_row,
                    wb_row,
                    s_base,
                    sa_row,
                    sb_row,
                    row_a,
                    row_b,
                    k_split,
                    wk,
                    x_base,
                    x_row_stride_bytes,
                    group,
                    quad,
                    rows,
                    True,
                )
            else:
                self._run_kwarp_k_range(
                    acc,
                    wa_row,
                    wb_row,
                    s_base,
                    sa_row,
                    sb_row,
                    row_a,
                    row_b,
                    k_split,
                    wk,
                    x_base,
                    x_row_stride_bytes,
                    group,
                    quad,
                    rows,
                    False,
                )
        else:
            self._run_kwarp_k_range(
                acc,
                wa_row,
                wb_row,
                s_base,
                sa_row,
                sb_row,
                row_a,
                row_b,
                k_split,
                wk,
                x_base,
                x_row_stride_bytes,
                group,
                quad,
                rows,
                False,
            )

        if cutlass.const_expr(self.warps_k > 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                off = Uint32(
                    (
                        (
                            (wn * Int32(self.max_m_tiles) + Int32(mt))
                            * Int32(self.warps_k)
                            + wk
                        )
                        * _LANES
                        + lane
                    )
                    * 16
                )
                _st_shared_v4_f32(
                    p_smem + off, acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                )
            cute.arch.sync_threads()

        if cutlass.const_expr(self.split_k == 1):
            if wk == Int32(0):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.warps_k > 1):
                        base_w0 = Uint32(
                            (
                                (wn * Int32(self.max_m_tiles) + Int32(mt))
                                * Int32(self.warps_k)
                                * _LANES
                                + lane
                            )
                            * 16
                        )
                        for w_i in cutlass.range_constexpr(self.warps_k):
                            v0, v1, v2, v3 = _ld_shared_v4_f32(
                                p_smem + base_w0 + Uint32(w_i * _LANES * 16)
                            )
                            t0, t1, t2, t3 = t0 + v0, t1 + v1, t2 + v2, t3 + v3
                    f_lo = first_n + group
                    f_hi = f_lo + Int32(8)
                    r0 = Int32(mt * 8) + quad * Int32(2)
                    r1 = r0 + Int32(1)
                    if f_lo < self.n:
                        if r0 < rows:
                            out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = (
                                t0 * alpha_val
                            ).to(BFloat16)
                        if r1 < rows:
                            out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = (
                                t1 * alpha_val
                            ).to(BFloat16)
                    if f_hi < self.n:
                        if r0 < rows:
                            out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = (
                                t2 * alpha_val
                            ).to(BFloat16)
                        if r1 < rows:
                            out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = (
                                t3 * alpha_val
                            ).to(BFloat16)
        elif cutlass.const_expr(self.use_dsmem):
            if wk == Int32(0):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    base_w0 = Uint32(
                        (
                            (wn * Int32(self.max_m_tiles) + Int32(mt))
                            * Int32(self.warps_k)
                            * _LANES
                            + lane
                        )
                        * 16
                    )
                    if cutlass.const_expr(self.warps_k > 1):
                        for w_i in cutlass.range_constexpr(self.warps_k):
                            v0, v1, v2, v3 = _ld_shared_v4_f32(
                                p_smem + base_w0 + Uint32(w_i * _LANES * 16)
                            )
                            t0, t1, t2, t3 = t0 + v0, t1 + v1, t2 + v2, t3 + v3
                    # Store each (wn, mt) reduced partial back to its own disjoint wk=0 slot.
                    _st_shared_v4_f32(p_smem + base_w0, t0, t1, t2, t3)
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if k_split == Int32(0) and wk == Int32(0):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    dsm_off = Int32(p_smem) + (
                        (wn * Int32(self.max_m_tiles) + Int32(mt))
                        * Int32(self.warps_k)
                        * _LANES
                        + lane
                    ) * Int32(16)
                    s0 = Float32(0.0)
                    s1 = Float32(0.0)
                    s2 = Float32(0.0)
                    s3 = Float32(0.0)
                    for sp in cutlass.range_constexpr(self.split_k):
                        v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                        s0 = s0 + v0
                        s1 = s1 + v1
                        s2 = s2 + v2
                        s3 = s3 + v3
                    f_lo = first_n + group
                    f_hi = f_lo + Int32(8)
                    r0 = Int32(mt * 8) + quad * Int32(2)
                    r1 = r0 + Int32(1)
                    if f_lo < self.n:
                        if r0 < rows:
                            out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = (
                                s0 * alpha_val
                            ).to(BFloat16)
                        if r1 < rows:
                            out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = (
                                s1 * alpha_val
                            ).to(BFloat16)
                    if f_hi < self.n:
                        if r0 < rows:
                            out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = (
                                s2 * alpha_val
                            ).to(BFloat16)
                        if r1 < rows:
                            out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = (
                                s3 * alpha_val
                            ).to(BFloat16)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            tile_elems = self.n_tiles * self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * self.split_k + Int64(k_split)) * tile_elems
            if wk == Int32(0):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps_k == 1)
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.warps_k > 1):
                        base_w0 = Uint32(
                            (
                                (wn * Int32(self.max_m_tiles) + Int32(mt))
                                * Int32(self.warps_k)
                                * _LANES
                                + lane
                            )
                            * 16
                        )
                        for w_i in cutlass.range_constexpr(self.warps_k):
                            v0, v1, v2, v3 = _ld_shared_v4_f32(
                                p_smem + base_w0 + Uint32(w_i * _LANES * 16)
                            )
                            t0, t1, t2, t3 = t0 + v0, t1 + v1, t2 + v2, t3 + v3
                    slot_idx = wn * Int32(self.max_m_tiles) + Int32(mt)
                    vaddr = scratch_base + (
                        sbase + Int64((slot_idx * _LANES + lane) * 4)
                    ) * Int64(4)
                    _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(n_tile) * self.split_k * tile_elems
                if wk == Int32(0):
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = wn * Int32(self.max_m_tiles) + Int32(mt)
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                        lane_off = Int64((slot_idx * _LANES + lane) * 4)
                        for sp in cutlass.range_constexpr(self.split_k):
                            raddr = scratch_base + (
                                tbase + Int64(sp) * tile_elems + lane_off
                            ) * Int64(4)
                            v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        f_lo = first_n + group
                        f_hi = f_lo + Int32(8)
                        r0 = Int32(mt * 8) + quad * Int32(2)
                        r1 = r0 + Int32(1)
                        if f_lo < self.n:
                            if r0 < rows:
                                out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = (
                                    s0 * alpha_val
                                ).to(BFloat16)
                            if r1 < rows:
                                out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = (
                                    s1 * alpha_val
                                ).to(BFloat16)
                        if f_hi < self.n:
                            if r0 < rows:
                                out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = (
                                    s2 * alpha_val
                                ).to(BFloat16)
                            if r1 < rows:
                                out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = (
                                    s3 * alpha_val
                                ).to(BFloat16)
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))


def _resolve_dsmem(
    ordinal: int,
    padded_k: int,
    max_m_tiles: int,
    split_k: int,
    eff_warps: int,
    n_per_cta: int,
) -> bool:
    """Return whether split-K should reduce via SM120/SM121 DSMEM clusters.

    DSMEM cluster reduction avoids global-memory partial writes and dirty L2
    writebacks while keeping all K-splits of an N-tile co-scheduled.
    """
    if n_per_cta not in (16, 32):
        return False
    if split_k not in (2, 4, 8):
        return False
    if split_k == 8 and (n_per_cta != 16 or padded_k < 12288):
        return False
    if not device_cluster_launch_supported(ordinal):
        return False
    return sm120_dsmem_cluster_feasible(ordinal, num_splits=split_k)


@program_cache
def _compile_nvfp4_tc_gemv_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int,
    alpha_reciprocal: bool,
    use_pdl: bool,
):
    max_m_tiles = (int(max_rows) + 7) // 8
    n_per_cta = int(n_per_cta)
    chunk_k = effective_nvfp4_tc_gemv_chunk_k(padded_k, split_k, warps, n_per_cta)
    eff_warps = effective_nvfp4_tc_gemv_warps(padded_k, split_k, warps, n_per_cta)
    alpha_reciprocal = bool(alpha_reciprocal)
    use_pdl = bool(use_pdl)
    use_dsmem = _resolve_dsmem(
        ordinal, padded_k, max_m_tiles, split_k, eff_warps, n_per_cta
    )
    kernel = NVFP4MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
        alpha_reciprocal=alpha_reciprocal,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        max_m_tiles,
        int(split_k),
        chunk_k,
        eff_warps,
        n_per_cta,
        alpha_reciprocal,
        use_pdl,
        use_dsmem,
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(in_features),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.nvfp4_tc_gemv", 9, key
            ),
        )

    partials_bytes = nvfp4_tc_gemv_partials_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    flags_bytes = nvfp4_tc_gemv_flags_bytes(n, split_k, n_per_cta)
    required_workspace = nvfp4_tc_gemv_workspace_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )

    def run(source, values, scale_bytes, global_scale, output, scratch, flags, stream):
        cu_stream = cuda_stream_from_int_or_current(stream)
        if split_k > 1 and not use_dsmem:
            if scratch is None:
                raise ValueError(
                    "split_k > 1 requires scratch and flags buffers "
                    "(or a combined workspace)"
                )
            if flags is None:
                scratch_u8 = scratch.view(-1).view(torch.uint8)
                if scratch_u8.numel() < required_workspace:
                    raise ValueError(
                        "split_k > 1 requires scratch and flags buffers "
                        f"(or a combined workspace of {required_workspace} bytes, got {scratch_u8.numel()})"
                    )
                flags = scratch_u8[partials_bytes : partials_bytes + flags_bytes].view(
                    torch.uint32
                )
                zero_u32_async(flags, cu_stream)
        sc_ptr = (
            make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if scratch is not None
            else make_ptr(
                Float32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if flags is not None
            else make_ptr(
                Uint32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8, values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8,
                    scale_bytes.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    global_scale.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    BFloat16,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                cu_stream,
            ),
        )

    run.use_dsmem = use_dsmem
    return attach_programs(run, raw)


def compile_nvfp4_tc_gemv(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int = 16,
    *,
    alpha_reciprocal: bool = False,
    use_pdl: bool | None = None,
):
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_NVFP4_TC_GEMV_PDL")
        if use_pdl is None
        else bool(use_pdl)
    )
    return _compile_nvfp4_tc_gemv_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        alpha_reciprocal,
        resolved_pdl,
    )


compile_nvfp4_tc_gemv.cache_clear = _compile_nvfp4_tc_gemv_cached.cache_clear
compile_nvfp4_tc_gemv.cache_info = _compile_nvfp4_tc_gemv_cached.cache_info
