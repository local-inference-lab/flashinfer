"""In-tree CuTeDSL blockwise Hadamard-128 transform for EXL3 dense linears."""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cutlass_dsl import Int32, Int64

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v2_u32,
    ld_global_v2_u32,
    st_global_v2_u32,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import (
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
    unpack_bf16x2,
    unpack_f16x2,
)

_WARPS_PER_CTA = 4
_THREADS_PER_CTA = _WARPS_PER_CTA * 32
_HAD128_RSQRT = 0.08838834764831845
_HAD128_DTYPES = ("fp16", "bf16")


def _normalize_had128_dtype(dtype_name: str) -> str:
    resolved = str(dtype_name).lower()
    if resolved not in _HAD128_DTYPES:
        raise ValueError(
            f"had128 dtype must be one of {_HAD128_DTYPES}, got {dtype_name!r}"
        )
    return resolved


def _torch_had128_dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.float16:
        return "fp16"
    if dtype == torch.bfloat16:
        return "bf16"
    raise TypeError(f"had_r_128 expects fp16 or bf16 tensors, got {dtype}")


def _cutlass_had128_dtype(dtype_name: str):
    return cutlass.BFloat16 if dtype_name == "bf16" else cutlass.Float16


@dataclass(frozen=True)
class W4A16Hadamard128CompileResult:
    compiled: object
    input_dtype: str = "fp16"
    output_dtype: str = "fp16"
    device: int | None = None


class W4A16Hadamard128Kernel:
    """Apply block-128 normalized FWHT to FP16/BF16 rows with optional FP16 pre/post scales."""

    def __init__(
        self,
        *,
        has_pre_scale: bool,
        has_post_scale: bool,
        input_dtype: str = "fp16",
        output_dtype: str = "fp16",
    ):
        self.has_pre_scale = bool(has_pre_scale)
        self.has_post_scale = bool(has_post_scale)
        self.input_dtype = _normalize_had128_dtype(input_dtype)
        self.output_dtype = _normalize_had128_dtype(output_dtype)
        self.input_is_bf16 = self.input_dtype == "bf16"
        self.output_is_bf16 = self.output_dtype == "bf16"

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        pre_ptr: cute.Pointer,
        post_ptr: cute.Pointer,
        rows: Int32,
        blocks_per_row: Int32,
        scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        total_blocks = rows * blocks_per_row
        grid_x = (total_blocks + Int32(_WARPS_PER_CTA - 1)) // Int32(_WARPS_PER_CTA)
        self.kernel(
            x_ptr,
            out_ptr,
            pre_ptr,
            post_ptr,
            total_blocks,
            blocks_per_row,
            scale,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[_THREADS_PER_CTA, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        pre_ptr: cute.Pointer,
        post_ptr: cute.Pointer,
        total_blocks: Int32,
        blocks_per_row: Int32,
        scale: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        blk_idx = Int32(bidx) * Int32(_WARPS_PER_CTA) + warp
        if blk_idx < total_blocks:
            blk_in_row = blk_idx % blocks_per_row
            col_bytes = (blk_in_row * Int32(128) + lane * Int32(4)) * Int32(2)
            elem_byte_off = (
                Int64(blk_idx) * Int64(128) + Int64(lane) * Int64(4)
            ) * Int64(2)

            x_base = Int64(x_ptr.toint())
            out_base = Int64(out_ptr.toint())
            xw0, xw1 = ld_global_v2_u32(x_base + elem_byte_off)
            if cutlass.const_expr(self.input_is_bf16):
                v0, v1 = unpack_bf16x2(xw0)
                v2, v3 = unpack_bf16x2(xw1)
            else:
                v0, v1 = unpack_f16x2(xw0)
                v2, v3 = unpack_f16x2(xw1)

            if cutlass.const_expr(self.has_pre_scale):
                pw0, pw1 = ld_global_nc_v2_u32(
                    Int64(pre_ptr.toint()) + Int64(col_bytes)
                )
                p0, p1 = unpack_f16x2(pw0)
                p2, p3 = unpack_f16x2(pw1)
                v0 = v0 * p0
                v1 = v1 * p1
                v2 = v2 * p2
                v3 = v3 * p3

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
                q0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
                q1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
                q2 = cute.arch.shuffle_sync_bfly(h2, offset=st)
                q3 = cute.arch.shuffle_sync_bfly(h3, offset=st)
                if (lane & Int32(st)) != Int32(0):
                    h0 = q0 - h0
                    h1 = q1 - h1
                    h2 = q2 - h2
                    h3 = q3 - h3
                else:
                    h0 = q0 + h0
                    h1 = q1 + h1
                    h2 = q2 + h2
                    h3 = q3 + h3

            rs = cutlass.Float32(_HAD128_RSQRT) * scale
            o0 = h0 * rs
            o1 = h1 * rs
            o2 = h2 * rs
            o3 = h3 * rs

            if cutlass.const_expr(self.has_post_scale):
                sw0, sw1 = ld_global_nc_v2_u32(
                    Int64(post_ptr.toint()) + Int64(col_bytes)
                )
                sp0, sp1 = unpack_f16x2(sw0)
                sp2, sp3 = unpack_f16x2(sw1)
                o0 = o0 * sp0
                o1 = o1 * sp1
                o2 = o2 * sp2
                o3 = o3 * sp3

            if cutlass.const_expr(self.output_is_bf16):
                ow0 = pack_f32x2_to_bf16x2(o0, o1)
                ow1 = pack_f32x2_to_bf16x2(o2, o3)
            else:
                ow0 = pack_f32x2_to_f16x2(o0, o1)
                ow1 = pack_f32x2_to_f16x2(o2, o3)
            st_global_v2_u32(out_base + elem_byte_off, ow0, ow1)


_HAD128_CACHE: dict[tuple, W4A16Hadamard128CompileResult] = {}
register_program_cache(_HAD128_CACHE)


def compile_w4a16_hadamard128(
    *,
    has_pre_scale: bool,
    has_post_scale: bool,
    input_dtype: str = "fp16",
    output_dtype: str = "fp16",
) -> W4A16Hadamard128CompileResult:
    """Compile and cache one in-tree block-128 Hadamard specialization."""
    has_pre = bool(has_pre_scale)
    has_post = bool(has_post_scale)
    in_dtype = _normalize_had128_dtype(input_dtype)
    out_dtype = _normalize_had128_dtype(output_dtype)
    device = int(torch.cuda.current_device()) if torch.cuda.is_available() else None
    compile_key = ("w4a16_hadamard128", has_pre, has_post, in_dtype, out_dtype)
    cache_key = (device, compile_key)
    cached = _HAD128_CACHE.get(cache_key)
    if cached is not None:
        return attach_programs(cached, cached.compiled)

    kernel = W4A16Hadamard128Kernel(
        has_pre_scale=has_pre,
        has_post_scale=has_post,
        input_dtype=in_dtype,
        output_dtype=out_dtype,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    x_fake_ptr = make_ptr(
        _cutlass_had128_dtype(in_dtype), 8, cute.AddressSpace.gmem, assumed_align=8
    )
    out_fake_ptr = make_ptr(
        _cutlass_had128_dtype(out_dtype), 8, cute.AddressSpace.gmem, assumed_align=8
    )
    scale_fake_ptr = make_ptr(
        cutlass.Float16, 8, cute.AddressSpace.gmem, assumed_align=8
    )
    compiled = b12x_compile(
        kernel,
        x_fake_ptr,
        out_fake_ptr,
        scale_fake_ptr,
        scale_fake_ptr,
        Int32(1),
        Int32(1),
        cutlass.Float32(1.0),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a16.hadamard128",
            4,
            compile_key,
        ),
    )
    result = W4A16Hadamard128CompileResult(
        compiled=compiled,
        input_dtype=in_dtype,
        output_dtype=out_dtype,
        device=device,
    )
    attach_programs(result, compiled)
    _HAD128_CACHE[cache_key] = result
    return result


def make_in_tree_hadamard_128(
    *,
    pre_launcher: W4A16Hadamard128CompileResult | None = None,
    post_launcher: W4A16Hadamard128CompileResult | None = None,
):
    """Return a callable matching ``exllamav3_ext.had_r_128(x, out, pre, post, scale)``."""

    def had_r_128(
        x: torch.Tensor,
        out: torch.Tensor,
        pre_scale: torch.Tensor | None,
        post_scale: torch.Tensor | None,
        scale: float = 1.0,
    ) -> None:
        if x.ndim != 2 or out.shape != x.shape:
            raise ValueError(
                f"had_r_128 expects matching rank-2 tensors, got {tuple(x.shape)} and {tuple(out.shape)}"
            )
        in_dtype = _torch_had128_dtype_name(x.dtype)
        out_dtype = _torch_had128_dtype_name(out.dtype)
        if (
            not x.is_cuda
            or not out.is_cuda
            or not x.is_contiguous()
            or not out.is_contiguous()
        ):
            raise ValueError("had_r_128 expects contiguous CUDA tensors")
        if out.device != x.device:
            raise ValueError(f"had_r_128 expects out on {x.device}, got {out.device}")
        rows, cols = int(x.shape[0]), int(x.shape[1])
        if cols <= 0 or cols % 128 != 0:
            raise ValueError(f"had_r_128 requires width divisible by 128, got {cols}")
        if rows == 0:
            return
        if int(x.data_ptr()) % 8 != 0 or int(out.data_ptr()) % 8 != 0:
            raise ValueError("had_r_128 requires 8-byte-aligned x and out")

        has_pre = pre_scale is not None
        has_post = post_scale is not None
        for label, tensor in (("pre_scale", pre_scale), ("post_scale", post_scale)):
            if tensor is None:
                continue
            if (
                tensor.dtype != torch.float16
                or tensor.device != x.device
                or tuple(tensor.shape) != (cols,)
                or not tensor.is_contiguous()
                or int(tensor.data_ptr()) % 8 != 0
            ):
                raise ValueError(
                    f"had_r_128 {label} must be contiguous 8-byte-aligned fp16[{cols}] on {x.device}"
                )

        with torch.cuda.device(x.device):
            if (
                has_pre
                and not has_post
                and pre_launcher is not None
                and pre_launcher.device in (None, x.device.index)
                and pre_launcher.input_dtype == in_dtype
                and pre_launcher.output_dtype == out_dtype
            ):
                launcher = pre_launcher
            elif (
                has_post
                and not has_pre
                and post_launcher is not None
                and post_launcher.device in (None, x.device.index)
                and post_launcher.input_dtype == in_dtype
                and post_launcher.output_dtype == out_dtype
            ):
                launcher = post_launcher
            else:
                launcher = compile_w4a16_hadamard128(
                    has_pre_scale=has_pre,
                    has_post_scale=has_post,
                    input_dtype=in_dtype,
                    output_dtype=out_dtype,
                )

            dummy_addr = x.data_ptr()
            pre_addr = dummy_addr if pre_scale is None else pre_scale.data_ptr()
            post_addr = dummy_addr if post_scale is None else post_scale.data_ptr()
            launcher.compiled(
                make_ptr(
                    _cutlass_had128_dtype(in_dtype),
                    x.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=8,
                ),
                make_ptr(
                    _cutlass_had128_dtype(out_dtype),
                    out.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=8,
                ),
                make_ptr(
                    cutlass.Float16, pre_addr, cute.AddressSpace.gmem, assumed_align=8
                ),
                make_ptr(
                    cutlass.Float16, post_addr, cute.AddressSpace.gmem, assumed_align=8
                ),
                Int32(rows),
                Int32(cols // 128),
                cutlass.Float32(float(scale)),
                current_cuda_stream(),
            )

    had_r_128._b12x_supports_bf16_io = True
    had_r_128._b12x_in_tree_hadamard_128 = True
    return had_r_128
