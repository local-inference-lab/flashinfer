"""Shared byte-layout helpers for caller-owned scratch buffers."""

from __future__ import annotations

from dataclasses import dataclass

import torch

SCRATCH_ALIGN_BYTES = 1024


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    return ((int(value) + alignment - 1) // alignment) * alignment


def dtype_nbytes(dtype: torch.dtype) -> int:
    return int(dtype.itemsize)


def shape_numel(shape: tuple[int, ...]) -> int:
    numel = 1
    for dim in shape:
        numel *= int(dim)
    return numel


def materialize_scratch_view(
    scratch: torch.Tensor,
    *,
    offset_bytes: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, int]:
    offset_bytes = align_up(offset_bytes, max(SCRATCH_ALIGN_BYTES, dtype_nbytes(dtype)))
    nbytes = shape_numel(shape) * dtype_nbytes(dtype)
    view_bytes = scratch.narrow(0, offset_bytes, nbytes)
    typed_view = view_bytes.view(dtype).view(shape)
    return typed_view, offset_bytes + nbytes


def materialize_scratch_strided_view(
    scratch: torch.Tensor,
    *,
    offset_bytes: int,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, int]:
    offset_bytes = align_up(offset_bytes, max(SCRATCH_ALIGN_BYTES, dtype_nbytes(dtype)))
    nbytes = shape_numel(shape) * dtype_nbytes(dtype)
    view_bytes = scratch.narrow(0, offset_bytes, nbytes)
    typed_storage = view_bytes.view(dtype)
    return typed_storage.as_strided(shape, stride), offset_bytes + nbytes


def ceil_div(x: int, y: int) -> int:
    return (int(x) + int(y) - 1) // int(y)


# ---------------------------------------------------------------------------
# WO-projection arena layout.
#
# Carved from b12x/attention/workspace.py @ 906d63d0: the WO projections share
# a serving arena with attention, so the byte layout lived there upstream.
# Both gemm.wo_projection and the attention workspace need it, which makes
# _lib its home under the import-topology rule (op dirs and group _shared
# trees may not import across groups).  The arena alignment (1024) matches
# SCRATCH_ALIGN_BYTES, so the materialize helpers above are drop-ins for the
# upstream _materialize_arena_view/_materialize_arena_strided_view.
# ---------------------------------------------------------------------------

WO_MXFP8_SCALE_VEC_SIZE = 32
WO_MXFP8_SCALE_ROW_TILE = 128
WO_MXFP8_SCALE_K_TILE = 4


@dataclass(frozen=True, kw_only=True)
class WOProjectionArenaLayout:
    nbytes: int = 0
    x_q_values_offset_bytes: int = 0
    x_q_scale_rows_offset_bytes: int = 0
    x_q_scale_mma_offset_bytes: int = 0
    tmp_offset_bytes: int = 0
    tmp_q_values_offset_bytes: int = 0
    tmp_q_scale_rows_offset_bytes: int = 0
    tmp_q_scale_mma_offset_bytes: int = 0
    output_offset_bytes: int = 0


def check_wo_mxfp8_k(k: int) -> None:
    if int(k) <= 0 or int(k) % 128 != 0:
        raise ValueError(
            f"WO MXFP8 dense-GEMM K must be a positive multiple of 128, got {k}"
        )


def wo_mxfp8_scale_physical_shape(
    *,
    m: int,
    k: int,
    num_groups: int,
) -> tuple[int, int, int, int, int, int]:
    sf_k = int(k) // WO_MXFP8_SCALE_VEC_SIZE
    return (
        int(num_groups),
        ceil_div(int(m), WO_MXFP8_SCALE_ROW_TILE),
        ceil_div(sf_k, WO_MXFP8_SCALE_K_TILE),
        32,
        4,
        4,
    )


def wo_mxfp8_row_storage_shapes(
    *,
    tokens: int,
    groups: int,
    group_width: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, int, int, int, int, int]]:
    """Return contiguous base shapes ``(values, scale_rows, scale_mma)`` for WO MXFP8 rows."""
    tokens, groups, group_width = int(tokens), int(groups), int(group_width)
    if tokens <= 0 or groups <= 0 or group_width <= 0:
        raise ValueError(
            "WO MXFP8 input storage requires positive tokens, groups, and group_width"
        )
    check_wo_mxfp8_k(group_width)
    values_shape = (
        (tokens, group_width) if groups == 1 else (groups, tokens, group_width)
    )
    scale_rows_shape = (groups, tokens, group_width // WO_MXFP8_SCALE_VEC_SIZE)
    scale_mma_shape = wo_mxfp8_scale_physical_shape(
        m=tokens, k=group_width, num_groups=groups
    )
    return values_shape, scale_rows_shape, scale_mma_shape


def wo_mxfp8_row_views_from_bases(
    values_base: torch.Tensor,
    scale_rows_base: torch.Tensor,
    scale_physical_base: torch.Tensor,
    *,
    m: int,
    k: int,
    num_groups: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rebuild canonical dense-GEMM MXFP8 views ``(values, scale_rows, scale_mma)`` from contiguous bases."""
    if num_groups == 1:
        values = values_base
    else:
        values = values_base.as_strided((m, k, num_groups), (k, 1, m * k))
    scale_rows = scale_rows_base.view(torch.float8_e8m0fnu)
    scale_mma = scale_physical_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    return values, scale_rows, scale_mma


def layout_wo_projection(
    *,
    offset_bytes: int,
    tokens: int,
    groups: int,
    group_width: int,
    rank: int,
    hidden: int,
    include_x_q: bool = True,
    quantize_c: bool = False,
    include_scale_rows: bool = True,
    alias_tmp_q: bool = False,
) -> WOProjectionArenaLayout:
    tokens = max(int(tokens), 1)
    groups = int(groups)
    group_width = int(group_width)
    rank = int(rank)
    hidden = int(hidden)
    if groups <= 0 or group_width <= 0 or rank <= 0 or hidden <= 0:
        raise ValueError(
            "WO projection arena requires positive groups, group_width, rank, and hidden"
        )
    check_wo_mxfp8_k(group_width)
    check_wo_mxfp8_k(rank * groups)

    start = int(offset_bytes)
    base = align_up(start, SCRATCH_ALIGN_BYTES)
    cursor = base

    if include_x_q:
        x_q_values_offset_bytes = cursor
        cursor += tokens * group_width * groups * dtype_nbytes(torch.float8_e4m3fn)
        cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)

        x_q_scale_rows_offset_bytes = cursor
        if include_scale_rows:
            cursor += (
                groups
                * tokens
                * (group_width // WO_MXFP8_SCALE_VEC_SIZE)
                * dtype_nbytes(torch.float8_e8m0fnu)
            )
            cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)

        x_q_scale_mma_offset_bytes = cursor
        cursor += shape_numel(
            wo_mxfp8_scale_physical_shape(
                m=tokens,
                k=group_width,
                num_groups=groups,
            )
        ) * dtype_nbytes(torch.uint8)
        cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)
    else:
        x_q_values_offset_bytes = 0
        x_q_scale_rows_offset_bytes = 0
        x_q_scale_mma_offset_bytes = 0
    x_q_end = cursor

    tmp_q_width = rank * groups
    if quantize_c:
        # Stage-1 ordinary_a reads x_q and writes tmp_q directly in its epilogue;
        # BF16 tmp is never written or read, so omit tmp completely while keeping
        # x_q and tmp_q strictly disjoint.
        tmp_offset_bytes = cursor
        tmp_q_cursor = cursor
    elif alias_tmp_q:
        # Stage-1 ordinary_a reads x_q and writes BF16 tmp; x_q is dead before
        # quantize_b writes tmp_q, so tmp_q safely aliases over dead x_q while
        # BF16 tmp sits strictly past max(x_q_end, tmp_q_end).
        tmp_q_cursor = base
    else:
        tmp_offset_bytes = cursor
        cursor += tokens * rank * groups * dtype_nbytes(torch.bfloat16)
        cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)
        tmp_q_cursor = cursor

    tmp_q_values_offset_bytes = tmp_q_cursor
    tmp_q_cursor += tokens * tmp_q_width * dtype_nbytes(torch.float8_e4m3fn)
    tmp_q_cursor = align_up(tmp_q_cursor, SCRATCH_ALIGN_BYTES)

    tmp_q_scale_rows_offset_bytes = tmp_q_cursor
    if include_scale_rows:
        tmp_q_cursor += (
            tokens
            * (tmp_q_width // WO_MXFP8_SCALE_VEC_SIZE)
            * dtype_nbytes(torch.float8_e8m0fnu)
        )
        tmp_q_cursor = align_up(tmp_q_cursor, SCRATCH_ALIGN_BYTES)

    tmp_q_scale_mma_offset_bytes = tmp_q_cursor
    tmp_q_cursor += shape_numel(
        wo_mxfp8_scale_physical_shape(
            m=tokens,
            k=tmp_q_width,
            num_groups=1,
        )
    ) * dtype_nbytes(torch.uint8)
    tmp_q_cursor = align_up(tmp_q_cursor, SCRATCH_ALIGN_BYTES)

    if quantize_c or not alias_tmp_q:
        cursor = tmp_q_cursor
    else:
        cursor = max(x_q_end, tmp_q_cursor)
        tmp_offset_bytes = cursor
        cursor += tokens * rank * groups * dtype_nbytes(torch.bfloat16)
        cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)

    output_offset_bytes = cursor
    cursor += tokens * hidden * dtype_nbytes(torch.bfloat16)

    return WOProjectionArenaLayout(
        nbytes=max(0, int(cursor) - start),
        x_q_values_offset_bytes=x_q_values_offset_bytes,
        x_q_scale_rows_offset_bytes=x_q_scale_rows_offset_bytes,
        x_q_scale_mma_offset_bytes=x_q_scale_mma_offset_bytes,
        tmp_offset_bytes=tmp_offset_bytes,
        tmp_q_values_offset_bytes=tmp_q_values_offset_bytes,
        tmp_q_scale_rows_offset_bytes=tmp_q_scale_rows_offset_bytes,
        tmp_q_scale_mma_offset_bytes=tmp_q_scale_mma_offset_bytes,
        output_offset_bytes=output_offset_bytes,
    )
