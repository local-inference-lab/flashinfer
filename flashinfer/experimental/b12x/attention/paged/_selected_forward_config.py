"""Static geometry shared by selected-position paged-forward entries."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

HEAD_DIM = 256
MIN_SELECTION_WIDTH = 2048
SELECTION_WIDTH = 2051
MAX_SPLITS = 64


def is_page_token_head_layout(tensor: torch.Tensor) -> bool:
    """Accept a 4D [pages, page_size, kv_heads, dim] tensor with non-overlapping strides."""
    if tensor.ndim != 4 or int(tensor.stride(3)) != 1:
        return False
    _, page_size, kv_heads, inner_dim = map(int, tensor.shape)
    page_stride, token_stride, head_stride, _ = map(int, tensor.stride())
    if min(page_stride, token_stride, head_stride) <= 0:
        return False
    token_span = (kv_heads - 1) * head_stride + inner_dim
    page_span = (page_size - 1) * token_stride + token_span
    return (
        head_stride >= inner_dim
        and token_stride >= token_span
        and page_stride >= page_span
    )


__all__ = [
    "HEAD_DIM",
    "MAX_SPLITS",
    "MIN_SELECTION_WIDTH",
    "SELECTION_WIDTH",
    "is_page_token_head_layout",
]
