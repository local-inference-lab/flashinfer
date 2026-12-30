"""Fused TrellisMX boundary kernels: one launch for the whole input stage.

The reference input stage is ``bf16 -> cvt.rn fp16 -> H512 -> * gate_up_suh ->
H128 -> E4M3/UE8M0-k32``. As torch ops it requires many small kernel launches
with intermediate tensor materialization; the same arithmetic fits in one CTA
per 512-element chunk, so this module implements it as a single launch with two
output modes selected at launch:

* ``mode="e4m3"`` -- the E4M3 payload (native K32 permutation) plus the UE8M0
  K32 scale bytes, byte-exact to
  ``trellismx_boundary.input_boundary_quantized`` (which was byte-verified
  against the release runtime's own operands). This is the operand pair the
  dynamic kernel's pre-quantized A arm consumes.
* ``mode="fp16"`` -- the same FP32 chain cast once to FP16, bit-exact to
  ``input_boundary(...).to(torch.float16)``, for the unquantized small-M arm.

``fused_output_stage`` is the second kernel: ``outer_h512(down_svh *
h128(reduced))``, bit-exact to the same composition of the torch ops, loading
BF16/FP16/FP32 inputs directly and supporting race-free in-place writes into
``out`` (including ``out is reduced``).

Ordering and rounding belong to the format: FP32 continuity between the H512
and the quantizer, and one correctly-rounded ``div.rn.f32`` by the float32
encoding of sqrt(n) at each Hadamard's end (the release records that a
reciprocal multiply can move an E4M3 tie by one code).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.program_cache import register_program_cache

# The reference ops the kernels below reproduce byte for byte.
from b12x.moe._shared.kernels.trellismx_boundary import (
    K32_PERMUTATION,
    SQRT128_F32,
    SQRT512_F32,
)

__all__ = [
    "BOUNDARY_KERNEL_VERSION",
    "TrellisMxFusedBoundary",
    "TrellisMxFusedOutputStage",
    "clear_boundary_launcher_cache",
    "fused_input_boundary_quantized",
    "fused_input_boundary_fp16",
    "fused_output_stage",
]

#: Compile identity of the boundary kernels. 5: mode-specific minimal kernel
#: signatures (no unused dummy operands) and direct BF16/FP16/FP32 input loads
#: in the output stage.
BOUNDARY_KERNEL_VERSION = 5

_THREADS = 128
#: Values one CTA owns: one H512 block, one `* gate_up_suh` window and one
#: K32 scale group of the quantizer, so no cross-CTA exchange is ever needed.
_CHUNK = 512
_E4M3_MAX = 448.0


@dsl_user_op
def _div_rn_f32(a, b, *, loc=None, ip=None):
    """One IEEE round-to-nearest FP32 division (the declared normalization)."""

    result = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "div.rn.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(result)


@dsl_user_op
def _add_rn_f32(a, b, *, loc=None, ip=None):
    """One IEEE FP32 add that ptxas will not fuse into an FMA."""

    result = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "add.rn.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(result)


@dsl_user_op
def _sub_rn_f32(a, b, *, loc=None, ip=None):
    """One IEEE FP32 subtract, opaque to contraction."""

    result = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "sub.rn.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(result)


@dsl_user_op
def _mul_rn_f32(a, b, *, loc=None, ip=None):
    """One IEEE FP32 multiply, opaque to contraction."""

    result = llvm.inline_asm(
        T.f32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "mul.rn.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(result)


@dsl_user_op
def _ue8m0_exponent_s32(value, *, loc=None, ip=None):
    """``clamp(ceil(log2(v)), -127, 127)`` for finite v >= 0, exactly, from the fp32 bits.

    A normal ``v = 2**e * m`` with ``1 <= m < 2`` gives ``e`` when the mantissa
    field is zero and ``e + 1`` otherwise. Below ``2**-126`` (zero or subnormal,
    ``v = mant * 2**-149``) ``ceil(log2(v))`` is -126 when ``v > 2**-127`` and at
    most -127 otherwise, which the UE8M0 range clamps to -127; ``v = 0`` (an
    ``amax / 448`` that underflowed) also gives -127, as the reference's
    ``ceil(log2(0)).clamp(-127, 127)`` does.

    The input must be finite. Infinity and NaN have undefined results here;
    callers derive ``value`` from a finite FP32 block maximum.
    """

    result = llvm.inline_asm(
        T.i32(),
        [cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 bits, expo, mant, small;
            .reg .pred has_mant, tiny, above;
            mov.b32 bits, $1;
            shr.u32 expo, bits, 23;
            and.b32 expo, expo, 0xff;
            setp.eq.u32 tiny, expo, 0;
            add.s32 expo, expo, -127;
            and.b32 mant, bits, 0x7fffff;
            setp.ne.b32 has_mant, mant, 0;
            selp.s32 $0, 1, 0, has_mant;
            add.s32 $0, $0, expo;
            min.s32 $0, $0, 127;
            setp.gt.u32 above, mant, 0x400000;
            selp.s32 small, -126, -127, above;
            selp.s32 $0, small, $0, tiny;
        }
        """,
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(result)


@dsl_user_op
def _pow2_s32(exponent, *, loc=None, ip=None):
    """``2**exponent`` for an integer exponent in [-149, 127] (exact bits).

    Exponents below -126 give the subnormal ``1 << (exponent + 149)``; in
    particular ``2**-127`` is ``0x00400000``, never zero.
    """

    result = llvm.inline_asm(
        T.f32(),
        [Int32(exponent).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 bits, shift, sub;
            .reg .pred subnormal;
            add.s32 bits, $1, 127;
            shl.b32 bits, bits, 23;
            add.s32 shift, $1, 149;
            shl.b32 sub, 1, shift;
            setp.lt.s32 subnormal, $1, -126;
            selp.b32 bits, sub, bits, subnormal;
            mov.b32 $0, bits;
        }
        """,
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(result)


@dsl_user_op
def _e4m3x2_rn_f32(a, b, *, loc=None, ip=None):
    """Two FP32 values -> two packed E4M3 bytes, RNE + satfinite, one rounding."""

    result = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 packed;
            cvt.rn.satfinite.e4m3x2.f32 packed, $1, $2;
            cvt.u32.u16 $0, packed;
        }
        """,
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(result)


@cute.jit
def _hadamard_shared(
    buf, hidden: cutlass.Constexpr, size: cutlass.Constexpr, tid: Int32
):
    """In-place normalized Sylvester Hadamard of ``size`` on ``buf``.

    Natural order, contiguous ``size``-blocks, one terminal ``div.rn.f32`` by
    the float32 encoding of sqrt(size).
    """

    threads = _THREADS
    stages = int(size).bit_length() - 1
    half = int(size) // 2
    for stage in cutlass.range_constexpr(stages):
        stride = 1 << stage
        for q in cutlass.range_constexpr((int(hidden) // 2) // threads):
            p = tid + Int32(q * threads)
            block = p // Int32(half)
            local = p - block * Int32(half)
            group = local // Int32(stride)
            j = (
                block * Int32(int(size))
                + group * Int32(2 * stride)
                + (local - group * Int32(stride))
            )
            left = buf[j]
            right = buf[j + Int32(stride)]
            buf[j] = _add_rn_f32(left, right)
            buf[j + Int32(stride)] = _sub_rn_f32(left, right)
        cute.arch.sync_threads()
    divisor = SQRT512_F32 if int(size) == 512 else SQRT128_F32
    for q in cutlass.range_constexpr(int(hidden) // threads):
        j = tid + Int32(q * threads)
        buf[j] = _div_rn_f32(buf[j], cutlass.Float32(divisor))
    cute.arch.sync_threads()


@cute.jit
def _quantize_k32_chunk(buf, payload, scales, bidx: Int32, cidx: Int32, tid: Int32):
    """E4M3 payload (native K32 order) and UE8M0 bytes of one 512-value chunk.

    ``buf`` holds the chunk's FP32 values in shared memory; the chunk's 512
    payload bytes and 16 scale bytes go to row ``bidx`` of ``payload`` and
    ``scales``. The scale exponent is the exact finite-FP32 ceiling log2 of
    ``amax / 448`` clamped to ``[-127, 127]``. A block whose quotient is
    subnormal or underflows to zero gets byte 0 and the subnormal scale
    ``2**-127``, and an all-zero block gets byte 127 and scale 1: the divisor
    is never zero. Non-finite quotients are outside the domain.

    Byte-exact to ``trellismx_boundary.quantize_e4m3_ue8m0_k32_codes`` on the
    CPU for every finite value: the reference derives the exponent from the
    quotient's exact FP32 bits rather than evaluating a float32 ``log2``.
    """

    blocks = _CHUNK // 32
    offset = cidx * Int32(_CHUNK)
    # One block per thread where the CTA is wide enough for the chunk, and a
    # strided pass otherwise; `blocks` is 16 here, so this is one iteration.
    for b in cutlass.range_constexpr((blocks + _THREADS - 1) // _THREADS):
        blk = tid + Int32(b * _THREADS)
        if blk < Int32(blocks):
            base = blk * Int32(32)
            amax = cutlass.Float32(0.0)
            for e in cutlass.range_constexpr(32):
                v = buf[base + Int32(e)]
                a = v if v >= cutlass.Float32(0.0) else -v
                amax = a if a > amax else amax
            exponent = _ue8m0_exponent_s32(
                _div_rn_f32(amax, cutlass.Float32(_E4M3_MAX))
            )
            scale = _pow2_s32(exponent)
            if amax <= cutlass.Float32(0.0):
                scale = cutlass.Float32(1.0)
                exponent = Int32(0)
            scales[bidx, cidx * Int32(blocks) + blk] = Uint8(exponent + Int32(127))
            for e in cutlass.range_constexpr(16):
                lo = _div_rn_f32(buf[base + Int32(K32_PERMUTATION[2 * e])], scale)
                hi = _div_rn_f32(buf[base + Int32(K32_PERMUTATION[2 * e + 1])], scale)
                # cvt.rn.satfinite.e4m3x2.f32 writes its first source
                # to the high byte, so pass (hi, lo) to get lo in 0..7.
                word = _e4m3x2_rn_f32(hi, lo)
                payload[bidx, offset + base + Int32(2 * e)] = Uint8(word & Uint32(0xFF))
                payload[bidx, offset + base + Int32(2 * e + 1)] = Uint8(
                    (word >> Uint32(8)) & Uint32(0xFF)
                )


@cute.jit
def _load_and_transform_chunk(
    buf,
    x,
    suh,
    hidden: cutlass.Constexpr,
    bidx: Int32,
    cidx: Int32,
    tid: Int32,
):
    """Load one 512-value chunk and run ``bf16 -> fp16 -> H512 -> * suh -> H128``."""

    offset = cidx * Int32(_CHUNK)
    # `suh` is [hidden] from the reference op and [1, hidden] from the
    # small-M arm's plan; both are the same flat vector.
    suh_flat = cute.make_tensor(suh.iterator, cute.make_layout((hidden,), stride=(1,)))
    for i in cutlass.range_constexpr(_CHUNK // _THREADS):
        j = tid + Int32(i * _THREADS)
        buf[j] = cutlass.Float32(cutlass.Float16(x[bidx, offset + j]))
    cute.arch.sync_threads()
    # H512, then `* gate_up_suh` and the H128: all three are block-local to
    # the 512 values this CTA owns, so the chunk never leaves the CTA.
    _hadamard_shared(buf, _CHUNK, _CHUNK, tid)
    for i in cutlass.range_constexpr(_CHUNK // _THREADS):
        j = tid + Int32(i * _THREADS)
        buf[j] = _mul_rn_f32(buf[j], cutlass.Float32(suh_flat[offset + j]))
    # The H128's first stage pairs values two threads wrote.
    cute.arch.sync_threads()
    _hadamard_shared(buf, _CHUNK, 128, tid)


class TrellisMxFusedBoundary:
    """Input stage: bf16 x [tokens, hidden] -> E4M3/UE8M0 or FP16 operands."""

    def __init__(self, hidden: int, mode: str):
        if hidden % 512:
            raise ValueError(f"hidden must be a multiple of 512, got {hidden}")
        if mode not in ("e4m3", "fp16"):
            raise ValueError(f"unsupported mode {mode!r}; expected 'e4m3' or 'fp16'")
        self.hidden = int(hidden)
        self.mode = str(mode)
        # Part of the compile key (instance state), so a changed kernel never
        # reuses a program compiled from an earlier version.
        self.version = BOUNDARY_KERNEL_VERSION

    @cute.jit
    def __call__(self, x, suh, out0, out1, out2=None, stream=None):
        tokens = cute.size(x, 0)
        chunks = self.hidden // _CHUNK
        # Grid: one CTA per (token, 512-value chunk), so each token launches
        # hidden // 512 CTAs and decode sizes keep the GPU occupied.
        # Mode-specific kernels accept only live output operands:
        #   - mode="e4m3": (x, suh, payload, scales, stream)
        #   - mode="fp16": (x, suh, values, stream)
        # The 6-argument (x, suh, payload, scales, values, stream) signature is
        # also accepted for callers that bind a shared scratch bundle, without
        # passing unused operands to the device kernel.
        if cutlass.const_expr(self.mode == "fp16"):
            if cutlass.const_expr(stream is not None):
                self.kernel_fp16(x, suh, out2).launch(
                    grid=(tokens, chunks, 1),
                    block=[_THREADS, 1, 1],
                    stream=stream,
                )
            else:
                self.kernel_fp16(x, suh, out0).launch(
                    grid=(tokens, chunks, 1),
                    block=[_THREADS, 1, 1],
                    stream=out1,
                )
        else:
            if cutlass.const_expr(stream is not None):
                self.kernel_e4m3(x, suh, out0, out1).launch(
                    grid=(tokens, chunks, 1),
                    block=[_THREADS, 1, 1],
                    stream=stream,
                )
            else:
                self.kernel_e4m3(x, suh, out0, out1).launch(
                    grid=(tokens, chunks, 1),
                    block=[_THREADS, 1, 1],
                    stream=out2,
                )

    @cute.kernel
    def kernel_e4m3(self, x, suh, payload, scales):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, cidx, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(_CHUNK), byte_alignment=16
        )
        _load_and_transform_chunk(
            buf, x, suh, self.hidden, Int32(bidx), Int32(cidx), tid
        )
        _quantize_k32_chunk(buf, payload, scales, bidx, Int32(cidx), tid)

    @cute.kernel
    def kernel_fp16(self, x, suh, values):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, cidx, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        offset = Int32(cidx) * Int32(_CHUNK)
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(_CHUNK), byte_alignment=16
        )
        _load_and_transform_chunk(
            buf, x, suh, self.hidden, Int32(bidx), Int32(cidx), tid
        )
        for i in cutlass.range_constexpr(_CHUNK // _THREADS):
            j = tid + Int32(i * _THREADS)
            values[bidx, offset + j] = cutlass.Float16(buf[j])


class TrellisMxFusedOutputStage:
    """Output stage: reduced [tokens, hidden] -> outer_h512(down_svh * h128).

    Each CTA owns a disjoint ``(token, 512-element chunk)`` slice, loads the
    entire chunk into shared memory before the first ``sync_threads()``, and
    only writes ``out`` after the final Hadamard barrier. In-place execution
    (``out is reduced`` with matching shape, stride, and dtype) is therefore
    race-free.
    """

    def __init__(self, hidden: int, output_dtype: str = "bf16"):
        if hidden % 512:
            raise ValueError(f"hidden must be a multiple of 512, got {hidden}")
        if output_dtype not in ("bf16", "fp16", "fp32"):
            raise ValueError(
                f"unsupported output dtype {output_dtype!r}; expected bf16/fp16/fp32"
            )
        self.hidden = int(hidden)
        self.output_dtype = str(output_dtype)
        self.version = BOUNDARY_KERNEL_VERSION

    @cute.jit
    def __call__(self, reduced, down_svh, out, stream):
        tokens = cute.size(reduced, 0)
        chunks = self.hidden // _CHUNK
        self.kernel(reduced, down_svh, out).launch(
            grid=(tokens, chunks, 1),
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, reduced, down_svh, out):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, cidx, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        offset = Int32(cidx) * Int32(_CHUNK)
        # `down_svh` is [hidden] or [1, hidden]; read it as one flat vector.
        svh_flat = cute.make_tensor(
            down_svh.iterator, cute.make_layout((self.hidden,), stride=(1,))
        )
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(_CHUNK), byte_alignment=16
        )
        # Widen BF16/FP16/FP32 inputs in registers so callers avoid a separate
        # pre-cast buffer allocation and copy.
        for i in cutlass.range_constexpr(_CHUNK // _THREADS):
            j = tid + Int32(i * _THREADS)
            buf[j] = cutlass.Float32(reduced[bidx, offset + j])
        # H128, then `* down_svh`, then the outer H512 over the same chunk.
        # Each Hadamard's first stage pairs values two threads wrote, so a
        # barrier closes every producer before it.
        cute.arch.sync_threads()
        _hadamard_shared(buf, _CHUNK, 128, tid)
        for i in cutlass.range_constexpr(_CHUNK // _THREADS):
            j = tid + Int32(i * _THREADS)
            buf[j] = _mul_rn_f32(buf[j], cutlass.Float32(svh_flat[offset + j]))
        cute.arch.sync_threads()
        _hadamard_shared(buf, _CHUNK, _CHUNK, tid)
        for i in cutlass.range_constexpr(_CHUNK // _THREADS):
            j = tid + Int32(i * _THREADS)
            if cutlass.const_expr(self.output_dtype == "bf16"):
                out[bidx, offset + j] = cutlass.BFloat16(buf[j])
            elif cutlass.const_expr(self.output_dtype == "fp16"):
                out[bidx, offset + j] = cutlass.Float16(buf[j])
            else:
                out[bidx, offset + j] = cutlass.Float32(buf[j])


# ---------------------------------------------------------------------------
# Dispatch helpers
#
# The fused kernels are compiled per (hidden, mode, tokens, device) because the
# token count is a traced shape, and the first call for a key is made eagerly so
# a later call inside a CUDA graph finds a compiled program. The torch reference
# stays the CPU path and the test oracle.
# ---------------------------------------------------------------------------


def _stream(device: torch.device | int | str | None = None):
    from b12x._lib.utils.device import current_cuda_stream

    return current_cuda_stream(device)


_LAUNCHERS: dict[tuple, object] = {}
register_program_cache(_LAUNCHERS)


def clear_boundary_launcher_cache() -> None:
    """Clear compiled boundary kernel launchers cached in this module."""

    _LAUNCHERS.clear()


def _planning() -> bool:
    """Whether a b12x compile factory is describing programs, not compiling them."""

    from b12x._lib.compile_plan import planning

    return planning()


def _cutlass_float_type(dtype: torch.dtype, *, role: str):
    cutlass_type = {
        torch.bfloat16: cutlass.BFloat16,
        torch.float16: cutlass.Float16,
        torch.float32: cutlass.Float32,
    }.get(dtype)
    if cutlass_type is None:
        raise ValueError(f"unsupported {role} dtype {dtype}; expected bf16/fp16/fp32")
    return cutlass_type


def _compile_input(hidden: int, mode: str, m: int, device: torch.device):
    if mode not in ("e4m3", "fp16"):
        raise ValueError(f"unsupported mode {mode!r}; expected 'e4m3' or 'fp16'")
    key = (hidden, mode, m, str(device))
    compiled = _LAUNCHERS.get(key)
    if compiled is not None:
        return compiled
    from cutlass.cute.runtime import make_fake_compact_tensor

    from b12x._lib.compiler import compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream

    # Fake compact tensors, never CUDA allocations: preparation's discovery
    # compiles this in workers that reject CUDA.
    row_major = (1, 0)
    x_fake = make_fake_compact_tensor(
        cutlass.BFloat16, (m, hidden), stride_order=row_major, assumed_align=16
    )
    suh_fake = make_fake_compact_tensor(cutlass.Float16, (hidden,), assumed_align=16)
    # The scope pins the target the program is compiled for: the boundary is
    # specialized per (hidden, mode, m) and launches on that device's stream.
    with torch.cuda.device(device):
        if mode == "e4m3":
            compiled = b12x_compile(
                TrellisMxFusedBoundary(hidden, "e4m3"),
                x_fake,
                suh_fake,
                make_fake_compact_tensor(
                    cutlass.Uint8,
                    (m, hidden),
                    stride_order=row_major,
                    assumed_align=16,
                ),
                make_fake_compact_tensor(
                    cutlass.Uint8,
                    (m, hidden // 32),
                    stride_order=row_major,
                    assumed_align=16,
                ),
                current_cuda_stream(),
            )
        else:
            compiled = b12x_compile(
                TrellisMxFusedBoundary(hidden, "fp16"),
                x_fake,
                suh_fake,
                make_fake_compact_tensor(
                    cutlass.Float16,
                    (m, hidden),
                    stride_order=row_major,
                    assumed_align=16,
                ),
                current_cuda_stream(),
            )
    # A planning pass describes the program instead of compiling it; caching
    # that description would hand the runtime an artifact it must compile.
    if not _planning():
        _LAUNCHERS[key] = compiled
    return compiled


def _compile_output(
    hidden: int,
    m: int,
    device: torch.device,
    dtype: torch.dtype,
    input_dtype: torch.dtype | None = None,
):
    resolved_input_dtype = dtype if input_dtype is None else input_dtype
    key = ("out", hidden, m, str(device), resolved_input_dtype, dtype)
    compiled = _LAUNCHERS.get(key)
    if compiled is not None:
        return compiled
    from cutlass.cute.runtime import make_fake_compact_tensor

    from b12x._lib.compiler import compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream

    row_major = (1, 0)
    input_type = _cutlass_float_type(resolved_input_dtype, role="input")
    output_type = _cutlass_float_type(dtype, role="output")
    output_dtype = {
        torch.bfloat16: "bf16",
        torch.float16: "fp16",
        torch.float32: "fp32",
    }[dtype]
    kernel = TrellisMxFusedOutputStage(hidden, output_dtype)
    # Same rule as the input stage: fake operands, one program per
    # (hidden, m, input dtype, output dtype).
    with torch.cuda.device(device):
        compiled = b12x_compile(
            kernel,
            make_fake_compact_tensor(
                input_type, (m, hidden), stride_order=row_major, assumed_align=16
            ),
            make_fake_compact_tensor(cutlass.Float16, (hidden,), assumed_align=16),
            make_fake_compact_tensor(
                output_type, (m, hidden), stride_order=row_major, assumed_align=16
            ),
            current_cuda_stream(),
        )
    # A planning pass describes the program instead of compiling it; caching
    # that description would hand the runtime an artifact it must compile.
    if not _planning():
        _LAUNCHERS[key] = compiled
    return compiled


def _validate_out_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    shape: tuple[int, int],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if (
        tensor.dtype != dtype
        or tuple(tensor.shape) != shape
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous {dtype} {shape} on {device}; got "
            f"{tensor.dtype} {tuple(tensor.shape)} on {tensor.device}"
        )


def fused_input_boundary_quantized(
    x_bf16: torch.Tensor,
    gate_up_suh: torch.Tensor,
    *,
    hidden_size: int,
    out_payload: torch.Tensor | None = None,
    out_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel's A operands from the fused kernel (torch op on CPU).

    When ``out_payload`` and/or ``out_scales`` are provided, the kernel writes
    directly into those contiguous caller-owned views without allocating
    temporary output tensors.
    """

    from b12x.moe._shared.kernels.trellismx_boundary import (
        input_boundary_quantized,
    )

    hidden = int(hidden_size)
    m = int(x_bf16.shape[0])
    device = x_bf16.device
    if out_payload is not None:
        _validate_out_tensor(
            out_payload,
            name="out_payload",
            shape=(m, hidden),
            dtype=torch.uint8,
            device=device,
        )
    if out_scales is not None:
        _validate_out_tensor(
            out_scales,
            name="out_scales",
            shape=(m, hidden // 32),
            dtype=torch.uint8,
            device=device,
        )
    if device.type != "cuda":
        return input_boundary_quantized(
            x_bf16,
            gate_up_suh,
            hidden_size=hidden,
            out_payload=out_payload,
            out_scales=out_scales,
        )
    compiled = _compile_input(hidden, "e4m3", m, device)
    with torch.cuda.device(device):
        payload = (
            out_payload
            if out_payload is not None
            else torch.empty((m, hidden), dtype=torch.uint8, device=device)
        )
        scales = (
            out_scales
            if out_scales is not None
            else torch.empty((m, hidden // 32), dtype=torch.uint8, device=device)
        )
        compiled(x_bf16, gate_up_suh, payload, scales, _stream(device))
    return payload, scales


def fused_input_boundary_fp16(
    x_bf16: torch.Tensor,
    gate_up_suh: torch.Tensor,
    *,
    hidden_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The unquantized input stage as FP16 values (torch chain on CPU)."""

    from b12x.moe._shared.kernels.trellismx_boundary import input_boundary

    hidden = int(hidden_size)
    m = int(x_bf16.shape[0])
    device = x_bf16.device
    if out is not None:
        _validate_out_tensor(
            out,
            name="out",
            shape=(m, hidden),
            dtype=torch.float16,
            device=device,
        )
    if device.type != "cuda":
        result = input_boundary(x_bf16, gate_up_suh, hidden_size=hidden).to(
            torch.float16
        )
        if out is not None:
            out.copy_(result)
            return out
        return result
    compiled = _compile_input(hidden, "fp16", m, device)
    with torch.cuda.device(device):
        values = (
            out
            if out is not None
            else torch.empty((m, hidden), dtype=torch.float16, device=device)
        )
        compiled(x_bf16, gate_up_suh, values, _stream(device))
    return values


def _check_output_alias(reduced: torch.Tensor, out: torch.Tensor) -> None:
    """Allow exact in-place aliasing (CTA-disjoint); reject partial overlap."""

    if reduced.numel() == 0:
        return
    if out.untyped_storage().data_ptr() != reduced.untyped_storage().data_ptr():
        return
    if (
        out.data_ptr() == reduced.data_ptr()
        and out.dtype == reduced.dtype
        and out.stride() == reduced.stride()
    ):
        return
    in_start = reduced.data_ptr()
    in_end = in_start + reduced.numel() * reduced.element_size()
    out_start = out.data_ptr()
    out_end = out_start + out.numel() * out.element_size()
    if in_start < out_end and out_start < in_end:
        raise ValueError(
            "out cannot partially alias reduced; pass either a disjoint buffer "
            "or the exact reduced tensor for in-place execution"
        )


def fused_output_stage(
    reduced: torch.Tensor,
    down_svh: torch.Tensor,
    *,
    hidden_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``outer_h512(down_svh * h128(reduced))`` -> ``out.dtype`` (or ``reduced.dtype``).

    On CUDA, ``reduced`` is loaded directly in BF16, FP16, or FP32 and widened
    to FP32 in registers inside the kernel. When ``out`` is provided, results
    are written directly into ``out``; passing ``out=reduced`` executes
    in-place without temporary allocations or extra copies.
    """

    from b12x.moe._shared.kernels.trellismx_boundary import (
        h128_normalized,
        h512_normalized,
    )

    hidden = int(hidden_size)
    m = int(reduced.shape[0])
    device = reduced.device
    out_dtype = reduced.dtype if out is None else out.dtype
    _cutlass_float_type(reduced.dtype, role="input")
    _cutlass_float_type(out_dtype, role="output")
    if out is not None:
        _validate_out_tensor(
            out,
            name="out",
            shape=(m, hidden),
            dtype=out_dtype,
            device=device,
        )
        _check_output_alias(reduced, out)
    if device.type != "cuda":
        staged = h512_normalized(
            h128_normalized(reduced.to(torch.float32)) * down_svh.to(torch.float32)
        ).to(out_dtype)
        if out is not None:
            out.copy_(staged)
            return out
        return staged
    with torch.cuda.device(device):
        reduced_in = reduced if reduced.is_contiguous() else reduced.contiguous()
        svh_in = down_svh if down_svh.is_contiguous() else down_svh.contiguous()
        compiled = _compile_output(
            hidden, m, device, out_dtype, input_dtype=reduced_in.dtype
        )
        target = (
            out
            if out is not None
            else torch.empty((m, hidden), dtype=out_dtype, device=device)
        )
        compiled(reduced_in, svh_in, target, _stream(device))
    return target
