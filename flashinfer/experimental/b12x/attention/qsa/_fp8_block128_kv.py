"""Per-128 power-of-two FP8 E4M3FN paged KV cache writer.

Quantizes BF16/FP16 ``[tokens, kv_heads, head_dim]`` keys and values into
caller-owned paged ``float8_e4m3fn`` caches and per-128 ``float32`` upward
power-of-two scales at indexed flat page slots. Negative or out-of-range
slots are skipped so padded batches execute without host synchronization.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    launch_triton,
    register_native_triton_jit,
)
from b12x._lib.utils.device import cuda_device_context

from ..paged._selected_forward_config import (
    is_page_token_head_layout as _is_page_token_head_layout,
)

_FP8_BLOCK128_GROUP = 128
_FP8_E4M3_MAX = 448.0
_FP32_MAX = float(torch.finfo(torch.float32).max)


@triton.jit
def _max_propagate_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit(
    do_not_specialize=[
        "k_scale_page_stride",
        "k_scale_tok_stride",
        "k_scale_head_stride",
        "v_scale_page_stride",
        "v_scale_tok_stride",
        "v_scale_head_stride",
        "page_size",
        "total_slots",
        "amax_floor",
    ]
)
def _write_fp8_block128_kv_kernel(
    key_ptr,
    value_ptr,
    key_cache_u8_ptr,
    value_cache_u8_ptr,
    key_scales_ptr,
    value_scales_ptr,
    slots_ptr,
    key_tok_stride,
    key_head_stride,
    value_tok_stride,
    value_head_stride,
    k_cache_page_stride,
    k_cache_tok_stride,
    k_cache_head_stride,
    v_cache_page_stride,
    v_cache_tok_stride,
    v_cache_head_stride,
    k_scale_page_stride,
    k_scale_tok_stride,
    k_scale_head_stride,
    v_scale_page_stride,
    v_scale_tok_stride,
    v_scale_head_stride,
    page_size,
    total_slots,
    amax_floor,
    HEAD_DIM: tl.constexpr,
    GROUP: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + token).to(tl.int64)
    total_slots_i64 = total_slots.to(tl.int64)
    if slot < 0 or slot >= total_slots_i64:
        return

    page_size_i64 = page_size.to(tl.int64)
    page = slot // page_size_i64
    page_off = slot - page * page_size_i64
    cols = tl.arange(0, GROUP)
    amax_floor_f32 = amax_floor.to(tl.float32)

    k_src_base = key_ptr + token * key_tok_stride + kv_head * key_head_stride
    k_dst_base = (
        key_cache_u8_ptr
        + page * k_cache_page_stride
        + page_off * k_cache_tok_stride
        + kv_head * k_cache_head_stride
    )
    k_scale_base = (
        key_scales_ptr
        + page * k_scale_page_stride
        + page_off * k_scale_tok_stride
        + kv_head * k_scale_head_stride
    )
    for group in tl.static_range(HEAD_DIM // GROUP):
        x = tl.load(
            k_src_base + group * GROUP + cols, eviction_policy="evict_first"
        ).to(tl.float32)
        amax = tl.maximum(
            tl.reduce(tl.abs(x), axis=0, combine_fn=_max_propagate_nan),
            amax_floor_f32,
            propagate_nan=tl.PropagateNan.ALL,
        )
        scale = amax / 448.0
        tl.static_assert(scale.dtype == tl.float32)
        scale_bits = scale.to(tl.uint32, bitcast=True)
        rounded = ((scale_bits + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
        scale = tl.where(scale == scale, rounded, scale)
        quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        quant = tl.clamp(
            x * quant_scale, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL
        ).to(tl.float8e4nv)
        tl.store(
            k_dst_base + group * GROUP + cols,
            quant.to(tl.uint8, bitcast=True),
            eviction_policy="evict_first",
        )
        tl.store(k_scale_base + group, scale)

    v_src_base = value_ptr + token * value_tok_stride + kv_head * value_head_stride
    v_dst_base = (
        value_cache_u8_ptr
        + page * v_cache_page_stride
        + page_off * v_cache_tok_stride
        + kv_head * v_cache_head_stride
    )
    v_scale_base = (
        value_scales_ptr
        + page * v_scale_page_stride
        + page_off * v_scale_tok_stride
        + kv_head * v_scale_head_stride
    )
    for group in tl.static_range(HEAD_DIM // GROUP):
        x = tl.load(
            v_src_base + group * GROUP + cols, eviction_policy="evict_first"
        ).to(tl.float32)
        amax = tl.maximum(
            tl.reduce(tl.abs(x), axis=0, combine_fn=_max_propagate_nan),
            amax_floor_f32,
            propagate_nan=tl.PropagateNan.ALL,
        )
        scale = amax / 448.0
        tl.static_assert(scale.dtype == tl.float32)
        scale_bits = scale.to(tl.uint32, bitcast=True)
        rounded = ((scale_bits + 0x7FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
        scale = tl.where(scale == scale, rounded, scale)
        quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        quant = tl.clamp(
            x * quant_scale, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL
        ).to(tl.float8e4nv)
        tl.store(
            v_dst_base + group * GROUP + cols,
            quant.to(tl.uint8, bitcast=True),
            eviction_policy="evict_first",
        )
        tl.store(v_scale_base + group, scale)


register_native_triton_jit(_max_propagate_nan, _write_fp8_block128_kv_kernel)


def _kernel_args(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    slots: torch.Tensor,
    scale_floor: float,
) -> tuple[tuple[int, int], tuple[object, ...], dict[str, object]]:
    num_tokens, kv_heads, head_dim = map(int, key.shape)
    num_pages, page_size = int(key_cache.shape[0]), int(key_cache.shape[1])
    grid = (num_tokens, kv_heads)
    args = (
        key,
        value,
        key_cache.view(torch.uint8),
        value_cache.view(torch.uint8),
        key_scales,
        value_scales,
        slots,
        int(key.stride(0)),
        int(key.stride(1)),
        int(value.stride(0)),
        int(value.stride(1)),
        int(key_cache.stride(0)),
        int(key_cache.stride(1)),
        int(key_cache.stride(2)),
        int(value_cache.stride(0)),
        int(value_cache.stride(1)),
        int(value_cache.stride(2)),
        int(key_scales.stride(0)),
        int(key_scales.stride(1)),
        int(key_scales.stride(2)),
        int(value_scales.stride(0)),
        int(value_scales.stride(1)),
        int(value_scales.stride(2)),
        page_size,
        num_pages * page_size,
        _FP8_E4M3_MAX * float(scale_floor),
    )
    kwargs: dict[str, object] = {
        "HEAD_DIM": head_dim,
        "GROUP": _FP8_BLOCK128_GROUP,
        "num_warps": 1,
    }
    return grid, args, kwargs


@torch.library.custom_op(
    "b12x::write_fp8_block128_kv",
    mutates_args=("key_cache", "value_cache", "key_scales", "value_scales"),
)
def _write_fp8_block128_kv_op(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    slots: torch.Tensor,
    scale_floor: float,
) -> None:
    tensors = (key, value, key_cache, value_cache, key_scales, value_scales, slots)
    device = key.device
    if any(tensor.device != device for tensor in tensors):
        raise ValueError("all write_fp8_block128_kv tensors must share one device")
    if device.type != "cuda":
        raise ValueError("write_fp8_block128_kv requires CUDA tensors")
    if int(key.shape[0]) == 0:
        return
    grid, args, kwargs = _kernel_args(
        key,
        value,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        slots,
        scale_floor,
    )
    with cuda_device_context(device):
        _write_fp8_block128_kv_kernel[grid](*args, **kwargs)


@_write_fp8_block128_kv_op.register_fake
def _write_fp8_block128_kv_fake(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    slots: torch.Tensor,
    scale_floor: float,
) -> None:
    del scale_floor
    tensors = (key, value, key_cache, value_cache, key_scales, value_scales, slots)
    device = key.device
    if any(tensor.device != device for tensor in tensors):
        raise ValueError("all write_fp8_block128_kv tensors must share one device")


def write_fp8_block128_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    slots: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Quantize BF16/FP16 K/V rows into per-128 power-of-two FP8 paged caches.

    Parameters
    ----------
    key, value : torch.Tensor
        CUDA BF16 or FP16 tensors of shape ``[tokens, kv_heads, head_dim]`` with
        unit inner stride and ``head_dim % 128 == 0``.
    key_cache, value_cache : torch.Tensor
        CUDA ``torch.float8_e4m3fn`` caches of shape
        ``[pages, page_size, kv_heads, head_dim]`` with unit inner stride and
        non-overlapping outer strides.
    key_scales, value_scales : torch.Tensor
        CUDA ``torch.float32`` scale caches of shape
        ``[pages, page_size, kv_heads, head_dim // 128]`` with unit inner stride
        and non-overlapping outer strides.
    slots : torch.Tensor
        Contiguous CUDA ``int32`` or ``int64`` flat slot mapping of shape
        ``[tokens]`` holding ``page * page_size + offset``. Negative or
        out-of-range slots are skipped without writing.
    scale_floor : float, default 0.0
        Finite non-negative minimum scale floor satisfying
        ``448.0 * scale_floor <= torch.finfo(torch.float32).max``, applied
        before upward power-of-two rounding (``amax_floor = 448.0 * scale_floor``).
    """
    scale_floor_f = float(scale_floor)
    if (
        not math.isfinite(scale_floor_f)
        or scale_floor_f < 0.0
        or _FP8_E4M3_MAX * scale_floor_f > _FP32_MAX
    ):
        raise ValueError(
            "scale_floor must be finite, non-negative, and satisfy "
            f"448.0 * scale_floor <= {_FP32_MAX}, got {scale_floor!r}"
        )
    if key.ndim != 3 or value.ndim != 3:
        raise ValueError("key and value must have shape [tokens, kv_heads, head_dim]")
    if tuple(key.shape) != tuple(value.shape):
        raise ValueError(
            f"key and value shapes must match, got {tuple(key.shape)} and {tuple(value.shape)}"
        )
    if key.dtype not in (torch.bfloat16, torch.float16) or value.dtype != key.dtype:
        raise TypeError(
            f"key and value must have matching BF16/FP16 dtype, got {key.dtype} and {value.dtype}"
        )
    if int(key.stride(-1)) != 1 or int(value.stride(-1)) != 1:
        raise ValueError("key and value must have unit inner stride")

    num_tokens, kv_heads, head_dim = map(int, key.shape)
    if kv_heads <= 0 or head_dim <= 0 or head_dim % _FP8_BLOCK128_GROUP != 0:
        raise ValueError(
            f"kv_heads must be positive and head_dim must be a positive multiple of {_FP8_BLOCK128_GROUP}, "
            f"got kv_heads={kv_heads}, head_dim={head_dim}"
        )

    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            "key_cache and value_cache must have shape [pages, page_size, kv_heads, head_dim]"
        )
    if tuple(key_cache.shape) != tuple(value_cache.shape):
        raise ValueError("key_cache and value_cache shapes must match")
    pages, page_size, cache_kv_heads, cache_dim = map(int, key_cache.shape)
    if (
        pages <= 0
        or page_size <= 0
        or cache_kv_heads != kv_heads
        or cache_dim != head_dim
    ):
        raise ValueError(
            f"cache shape {tuple(key_cache.shape)} does not match key shape {tuple(key.shape)}"
        )
    if (
        key_cache.dtype != torch.float8_e4m3fn
        or value_cache.dtype != torch.float8_e4m3fn
    ):
        raise TypeError("key_cache and value_cache must be torch.float8_e4m3fn")
    if not (
        _is_page_token_head_layout(key_cache)
        and _is_page_token_head_layout(value_cache)
    ):
        raise ValueError(
            "key_cache and value_cache must have unit inner stride and non-overlapping rows"
        )

    expected_scale_shape = (pages, page_size, kv_heads, head_dim // _FP8_BLOCK128_GROUP)
    for scales, name in ((key_scales, "key_scales"), (value_scales, "value_scales")):
        if scales.dtype != torch.float32:
            raise TypeError(f"{name} must be torch.float32, got {scales.dtype}")
        if tuple(scales.shape) != expected_scale_shape:
            raise ValueError(
                f"{name} must have shape {expected_scale_shape}, got {tuple(scales.shape)}"
            )
        if not _is_page_token_head_layout(scales):
            raise ValueError(
                f"{name} must have unit inner stride and non-overlapping rows"
            )

    if slots.ndim != 1 or int(slots.shape[0]) != num_tokens:
        raise ValueError(
            f"slots must have shape ({num_tokens},), got {tuple(slots.shape)}"
        )
    if slots.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"slots must be int32 or int64, got {slots.dtype}")
    if not slots.is_contiguous():
        raise ValueError("slots must be contiguous")

    tensors = (key, value, key_cache, value_cache, key_scales, value_scales, slots)
    device = key.device
    if any(tensor.device != device for tensor in tensors):
        raise ValueError("all write_fp8_block128_kv tensors must share one device")

    if compile_only_launches_enabled():
        if num_tokens == 0:
            return
        grid, args, kwargs = _kernel_args(
            key,
            value,
            key_cache,
            value_cache,
            key_scales,
            value_scales,
            slots,
            scale_floor_f,
        )
        with cuda_device_context(device):
            launch_triton(_write_fp8_block128_kv_kernel, grid, *args, **kwargs)
        return

    if not key.is_cuda:
        raise ValueError("write_fp8_block128_kv requires CUDA tensors")
    if num_tokens == 0:
        return
    _write_fp8_block128_kv_op(
        key,
        value,
        key_cache,
        value_cache,
        key_scales,
        value_scales,
        slots,
        scale_floor_f,
    )


__all__ = ["write_fp8_block128_kv"]
