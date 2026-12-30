"""Prepared V4.1 BF16 rotary transform, without per-query-head RMSNorm."""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.intrinsics.conversion import pack_f32x2_to_bf16x2
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    ld_global_u32,
    ld_global_v4_u32,
    st_global_u32,
    st_global_v4_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import (
    _SM120_SMALL_GRID_PDL_MAX_TOKENS,
    sm120_small_grid_pdl_enabled,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    make_fixed_contract,
)
from b12x.preparation.types import require_prepared


@dataclass(frozen=True, kw_only=True)
class Query:
    max_rows: int
    heads: int
    dim: int
    rope_dim: int = 64
    inverse: bool = False
    ratio: int = 1
    cos_sin_dtype: str = "float32"

    def __post_init__(self):
        if any(
            type(value) is not int or value <= 0
            for value in (
                self.max_rows,
                self.heads,
                self.dim,
                self.rope_dim,
                self.ratio,
            )
        ):
            raise ValueError("rotary dimensions and capacity must be positive integers")
        if self.max_rows >= 2**31 or self.rope_dim > self.dim or self.rope_dim % 2:
            raise ValueError(
                "rotary requires Int32 row capacity and an even bounded rope dimension"
            )
        if type(self.inverse) is not bool or self.cos_sin_dtype not in (
            "bfloat16",
            "float32",
        ):
            raise ValueError("rotary requires a boolean direction and BF16/FP32 table")


TUNING = make_fixed_contract(
    component_id="attention.compressed_sparse_mla.rotate",
    query_type=Query,
    backend="cute",
)


@dsl_user_op
def _ld_global_nc_u32(base_ptr: Int64, *, loc=None, ip=None) -> Uint32:
    """Ordered 32-bit non-coherent global load (cannot hoist past PDL/alignment guards)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_to_f32x2(bf2: Uint32, *, loc=None, ip=None):
    """Exact bit-shift promotion of packed bfloat16x2 to (lo_f32, hi_f32)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(bf2).ir_value(loc=loc, ip=ip)],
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
    f0 = llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)
    f1 = llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)
    return Float32(f0), Float32(f1)


class _Rotate:
    def __init__(self, heads, dim, rope_dim, inverse, ratio, *, use_pdl: bool = False):
        self.heads, self.dim, self.rope_dim = heads, dim, rope_dim
        self.inverse, self.ratio = inverse, ratio
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        pos: cute.Pointer,
        cs: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        sx: Int64,
        sh: Int64,
        sc: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(x, pos, cs, out, rows, sx, sh, sc).launch(
            grid=(rows, self.heads, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        pos: cute.Pointer,
        cs: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        sx: Int64,
        sh: Int64,
        sc: Int64,
    ):
        row, head, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        position = Int64(pos[row])
        if cutlass.const_expr(self.ratio > 1):
            position = (position // Int64(self.ratio)) * Int64(self.ratio)
        nope_dim = self.dim - self.rope_dim
        rope_pairs = self.rope_dim // 2
        x_row_elem = Int64(row) * sx + Int64(head) * sh
        out_row_elem = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(self.dim)
        x_row_addr = Int64(x.toint()) + x_row_elem * Int64(2)
        out_row_addr = Int64(out.toint()) + out_row_elem * Int64(2)

        if position < Int64(0):
            if cutlass.const_expr(self.dim % 8 == 0):
                if (out_row_addr & Int64(15)) == Int64(0):
                    total_vecs = self.dim // 8
                    for item in cutlass.range_constexpr((total_vecs + 127) // 128):
                        vec_idx = tid + item * 128
                        if vec_idx < total_vecs:
                            st_global_v4_u32(
                                out_row_addr + Int64(vec_idx) * Int64(16),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                else:
                    for item in cutlass.range_constexpr((self.dim + 127) // 128):
                        col = tid + item * 128
                        if col < self.dim:
                            out[out_row_elem + Int64(col)] = BFloat16(0.0)
            else:
                for item in cutlass.range_constexpr((self.dim + 127) // 128):
                    col = tid + item * 128
                    if col < self.dim:
                        out[out_row_elem + Int64(col)] = BFloat16(0.0)
        else:
            split_warps = (
                (nope_dim > 0)
                and (nope_dim % 8 == 0)
                and (nope_dim // 8 <= 64)
                and (rope_pairs <= 64)
            )
            cs_row = position * sc
            if cutlass.const_expr(split_warps):
                # Hot path (e.g. dim=512, rope_dim=64 -> 56 NoPE v4 vecs + 32 RoPE pairs):
                # warps 0..1 stream 128-bit NoPE copies while warp 2 rotates all pairs in parallel.
                vec_ok = ((x_row_addr | out_row_addr) & Int64(15)) == Int64(0)
                if vec_ok:
                    nope_vecs = nope_dim // 8
                    if tid < nope_vecs:
                        off_b = Int64(tid) * Int64(16)
                        if cutlass.const_expr(self.use_pdl):
                            w0, w1, w2, w3 = ld_global_v4_u32(x_row_addr + off_b)
                        else:
                            w0, w1, w2, w3 = ld_global_nc_v4_u32(x_row_addr + off_b)
                        st_global_v4_u32(out_row_addr + off_b, w0, w1, w2, w3)
                    elif tid >= 64 and tid < 64 + rope_pairs:
                        p = tid - 64
                        pair_off_b = Int64(nope_dim * 2) + Int64(p) * Int64(4)
                        if cutlass.const_expr(self.use_pdl):
                            pair_bits = ld_global_u32(x_row_addr + pair_off_b)
                        else:
                            pair_bits = _ld_global_nc_u32(x_row_addr + pair_off_b)
                        v_even, v_odd = _bf16x2_to_f32x2(pair_bits)
                        cosine = Float32(cs[cs_row + Int64(p)])
                        sine = Float32(cs[cs_row + Int64(rope_pairs + p)])
                        if cutlass.const_expr(self.inverse):
                            o_even = v_even * cosine + v_odd * sine
                            o_odd = v_odd * cosine - v_even * sine
                        else:
                            o_even = v_even * cosine - v_odd * sine
                            o_odd = v_odd * cosine + v_even * sine
                        st_global_u32(
                            out_row_addr + pair_off_b,
                            pack_f32x2_to_bf16x2(o_even, o_odd),
                        )
                else:
                    for item in cutlass.range_constexpr((nope_dim + 127) // 128):
                        col = tid + item * 128
                        if col < nope_dim:
                            out[out_row_elem + Int64(col)] = x[x_row_elem + Int64(col)]
                    if tid < rope_pairs:
                        p = tid
                        x_pair = x_row_elem + Int64(nope_dim + 2 * p)
                        out_pair = out_row_elem + Int64(nope_dim + 2 * p)
                        v_even = Float32(x[x_pair])
                        v_odd = Float32(x[x_pair + Int64(1)])
                        cosine = Float32(cs[cs_row + Int64(p)])
                        sine = Float32(cs[cs_row + Int64(rope_pairs + p)])
                        if cutlass.const_expr(self.inverse):
                            o_even = v_even * cosine + v_odd * sine
                            o_odd = v_odd * cosine - v_even * sine
                        else:
                            o_even = v_even * cosine - v_odd * sine
                            o_odd = v_odd * cosine + v_even * sine
                        out[out_pair] = BFloat16(o_even)
                        out[out_pair + Int64(1)] = BFloat16(o_odd)
            else:
                if cutlass.const_expr(nope_dim > 0):
                    if cutlass.const_expr(nope_dim % 8 == 0):
                        if ((x_row_addr | out_row_addr) & Int64(15)) == Int64(0):
                            nope_vecs = nope_dim // 8
                            for item in cutlass.range_constexpr(
                                (nope_vecs + 127) // 128
                            ):
                                vec_idx = tid + item * 128
                                if vec_idx < nope_vecs:
                                    off_b = Int64(vec_idx) * Int64(16)
                                    if cutlass.const_expr(self.use_pdl):
                                        w0, w1, w2, w3 = ld_global_v4_u32(
                                            x_row_addr + off_b
                                        )
                                    else:
                                        w0, w1, w2, w3 = ld_global_nc_v4_u32(
                                            x_row_addr + off_b
                                        )
                                    st_global_v4_u32(
                                        out_row_addr + off_b, w0, w1, w2, w3
                                    )
                        else:
                            for item in cutlass.range_constexpr(
                                (nope_dim + 127) // 128
                            ):
                                col = tid + item * 128
                                if col < nope_dim:
                                    out[out_row_elem + Int64(col)] = x[
                                        x_row_elem + Int64(col)
                                    ]
                    else:
                        for item in cutlass.range_constexpr((nope_dim + 127) // 128):
                            col = tid + item * 128
                            if col < nope_dim:
                                out[out_row_elem + Int64(col)] = x[
                                    x_row_elem + Int64(col)
                                ]
                x_rope_addr = x_row_addr + Int64(nope_dim * 2)
                out_rope_addr = out_row_addr + Int64(nope_dim * 2)
                pair_aligned = ((x_rope_addr | out_rope_addr) & Int64(3)) == Int64(0)
                for item in cutlass.range_constexpr((rope_pairs + 127) // 128):
                    p = tid + item * 128
                    if p < rope_pairs:
                        cosine = Float32(cs[cs_row + Int64(p)])
                        sine = Float32(cs[cs_row + Int64(rope_pairs + p)])
                        if pair_aligned:
                            if cutlass.const_expr(self.use_pdl):
                                pair_bits = ld_global_u32(
                                    x_rope_addr + Int64(p) * Int64(4)
                                )
                            else:
                                pair_bits = _ld_global_nc_u32(
                                    x_rope_addr + Int64(p) * Int64(4)
                                )
                            v_even, v_odd = _bf16x2_to_f32x2(pair_bits)
                            if cutlass.const_expr(self.inverse):
                                o_even = v_even * cosine + v_odd * sine
                                o_odd = v_odd * cosine - v_even * sine
                            else:
                                o_even = v_even * cosine - v_odd * sine
                                o_odd = v_odd * cosine + v_even * sine
                            st_global_u32(
                                out_rope_addr + Int64(p) * Int64(4),
                                pack_f32x2_to_bf16x2(o_even, o_odd),
                            )
                        else:
                            x_pair = x_row_elem + Int64(nope_dim + 2 * p)
                            out_pair = out_row_elem + Int64(nope_dim + 2 * p)
                            v_even = Float32(x[x_pair])
                            v_odd = Float32(x[x_pair + Int64(1)])
                            if cutlass.const_expr(self.inverse):
                                o_even = v_even * cosine + v_odd * sine
                                o_odd = v_odd * cosine - v_even * sine
                            else:
                                o_even = v_even * cosine - v_odd * sine
                                o_odd = v_odd * cosine + v_even * sine
                            out[out_pair] = BFloat16(o_even)
                            out[out_pair + Int64(1)] = BFloat16(o_odd)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


def _compile_query_payload(query: Query) -> FrozenMapping:
    payload = dict(TUNING.encode_query(query))
    # compile_rotation depends on max_rows only through the SM120 small-grid
    # PDL threshold (<= _SM120_SMALL_GRID_PDL_MAX_TOKENS vs larger grids).
    payload["max_rows"] = (
        1
        if query.max_rows <= _SM120_SMALL_GRID_PDL_MAX_TOKENS
        else _SM120_SMALL_GRID_PDL_MAX_TOKENS + 1
    )
    return FrozenMapping(payload)


def _rotation_pdl_key(payload, ordinal):
    query = Query(**dict(payload))
    return (sm120_small_grid_pdl_enabled(ordinal, num_tokens=query.max_rows),)


@program_cache(scope="preparation", context_key=_rotation_pdl_key)
def compile_rotation(payload, ordinal):
    query = Query(**dict(payload))
    cs_dtype = getattr(torch, query.cos_sin_dtype)
    use_pdl = sm120_small_grid_pdl_enabled(ordinal, num_tokens=query.max_rows)
    key = (
        query.heads,
        query.dim,
        query.rope_dim,
        query.inverse,
        query.ratio,
        cs_dtype,
        int(use_pdl),
    )
    entry = _Rotate(
        query.heads,
        query.dim,
        query.rope_dim,
        query.inverse,
        query.ratio,
        use_pdl=use_pdl,
    )
    types = (
        BFloat16,
        Int64,
        Float32 if cs_dtype == torch.float32 else BFloat16,
        BFloat16,
    )
    pointers = tuple(
        make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=t.width // 8)
        for t in types
    )
    with torch.cuda.device(ordinal):
        return compile_cute(
            entry,
            *pointers,
            Int32(1),
            Int64(1),
            Int64(1),
            Int64(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.compressed_sparse_mla.rotate", 2, key
            ),
        )


@dataclass(frozen=True)
class _State:
    query: Query
    device: torch.device
    program: object

    def run(self, x, positions, cos_sin_cache, *, out):
        q = self.query
        if x.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
            raise TypeError("rotary input/output must be BF16")
        heads = x.shape[1] if x.ndim == 3 else 1
        if (
            x.ndim not in (2, 3)
            or heads != q.heads
            or x.shape[-1] != q.dim
            or x.shape[0] > q.max_rows
            or x.stride(-1) != 1
            or out.shape != x.shape
            or not out.is_contiguous()
        ):
            raise ValueError("rotary tensors differ from the prepared geometry")
        if (
            positions.dtype != torch.int64
            or positions.shape != (x.shape[0],)
            or not positions.is_contiguous()
        ):
            raise ValueError("rotary positions must be contiguous int64[T]")
        if (
            cos_sin_cache.dtype != getattr(torch, q.cos_sin_dtype)
            or cos_sin_cache.ndim != 2
            or cos_sin_cache.shape[1] < q.rope_dim
            or cos_sin_cache.stride(1) != 1
        ):
            raise ValueError("rotary table differs from the prepared dtype/layout")
        if any(t.device != self.device for t in (x, positions, cos_sin_cache, out)):
            raise ValueError("rotary tensors must share the prepared CUDA device")
        if x.data_ptr() == out.data_ptr():
            raise ValueError("rotary output must not alias its input")
        if x.shape[0]:
            types = (
                BFloat16,
                Int64,
                Float32 if q.cos_sin_dtype == "float32" else BFloat16,
                BFloat16,
            )
            args = tuple(
                make_ptr(
                    t, v.data_ptr(), cute.AddressSpace.gmem, assumed_align=t.width // 8
                )
                for t, v in zip(types, (x, positions, cos_sin_cache, out), strict=True)
            )
            with torch.cuda.device(self.device):
                run_compiled(
                    self.program,
                    (
                        *args,
                        Int32(x.shape[0]),
                        Int64(x.stride(0)),
                        Int64(x.stride(1) if x.ndim == 3 else 0),
                        Int64(cos_sin_cache.stride(0)),
                        current_cuda_stream(),
                    ),
                )
        return out


def plan(query: Query, *, device, invocation=FrozenMapping(), override=None) -> Plan:
    if invocation:
        raise ValueError("rotary invocation is fully described by Query")
    compile_payload = _compile_query_payload(query)

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.attention.compressed_sparse_mla.rotary:compile_rotation",
                compile_payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        program = compile_rotation(compile_payload, detected.ordinal)
        load_programs(program)
        return attach_programs(
            _State(query, torch.device("cuda", detected.ordinal), program), program
        )

    return Plan(
        contract=TUNING,
        query=query,
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )


def rotate(x, positions, cos_sin_cache, *, out, plan):
    """Rotate into caller storage using the admitted direction and group ratio."""
    return require_prepared(plan, TUNING.component_id, x.device).run(
        x,
        positions,
        cos_sin_cache,
        out=out,
    )
