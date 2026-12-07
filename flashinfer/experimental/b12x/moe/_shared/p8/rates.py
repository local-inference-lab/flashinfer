"""Rate identities shared by the P8 planner, runtime and compiler."""

from __future__ import annotations

import math
from typing import Mapping, NamedTuple, Sequence

import torch

RATE_CODE = {"k2": 0, "p25": 1, "k3": 2, "k4": 3, "k5": 4}
RATE_TILE_U32 = {"k2": 16, "p25": 20, "k3": 24, "k4": 32, "k5": 40}
PER_EXPERT_SCHEMA = "glm53-p8-coupled-h512-h128-tp4-rank-per-expert.v1"
PER_EXPERT_SCHEMA_V2 = "trellismx-p8-coupled-per-expert-rank.v2"
PER_EXPERT_SCHEMAS = (PER_EXPERT_SCHEMA, PER_EXPERT_SCHEMA_V2)
CSF_ROW_BASE_ENCODING = "ue8m0-row-base-offset1-u32-exceptions.v1"
CSF_ROW_BASE_ACCEPTED = frozenset(
    {
        CSF_ROW_BASE_ENCODING,
        "ue8m0-row-base-offset1-u24-exceptions.v1",
    }
)
PAIR_MIX_MULTIPLIER = 1664525
PAIR_MIX_INCREMENT = 1013904223


def normalize_rate_set(value) -> tuple[str, ...]:
    """Validate and canonically order a P8 rate set."""

    if isinstance(value, str):
        names = value.split(",")
    elif isinstance(value, (tuple, list)):
        names = tuple(value)
    else:
        raise TypeError(f"a P8 rate set must be a string or sequence; got {value!r}")
    if not names:
        raise ValueError("a P8 rate set cannot be empty")
    for name in names:
        if not isinstance(name, str) or name not in RATE_CODE:
            raise ValueError(
                f"a P8 rate must be one of {list(RATE_CODE)}; got {name!r}"
            )
    rate_set = tuple(sorted(set(names), key=RATE_CODE.get))
    if len(rate_set) != len(names):
        raise ValueError(f"a P8 rate set cannot repeat a rate; got {value!r}")
    return rate_set


def rate_set_bits(rate_set: tuple[str, ...]) -> int | None:
    """The scalar bit width of a one-member scalar rate set, else ``None``."""

    if rate_set == ("k2",):
        return 2
    if rate_set == ("k3",):
        return 3
    if rate_set == ("k4",):
        return 4
    if rate_set == ("k5",):
        return 5
    return None


def max_tile_u32(rate_set: tuple[str, ...]) -> int:
    """The staging tile width every member of a rate set fits."""

    return max(RATE_TILE_U32[name] for name in rate_set)


def decode_row_base_csf_plane(
    row_base: torch.Tensor,
    bitplane: torch.Tensor,
    exceptions: torch.Tensor,
    exc_index: torch.Tensor,
    *,
    shape: Sequence[int],
) -> torch.Tensor:
    """Expand a lossless row-base + 1-bit delta + uint32 exception UE8M0 plane.

    Implements ``ue8m0-row-base-offset1-u32-exceptions.v1`` bit-exactly on CPU
    or CUDA without allocating floating-point temporaries.
    """
    target = tuple(int(dim) for dim in shape)
    if len(target) < 2:
        raise ValueError(f"row-base CSF target shape must be at least 2D; got {target}")
    cols = target[-1]
    rows = math.prod(target[:-1])
    if row_base.dtype != torch.uint8 or tuple(row_base.shape) != (rows,):
        raise ValueError(
            f"row_base expected uint8 {(rows,)}, got {row_base.dtype} {tuple(row_base.shape)}"
        )
    packed_cols = (cols + 7) // 8
    if bitplane.dtype != torch.uint8 or tuple(bitplane.shape) != (rows, packed_cols):
        raise ValueError(
            f"bitplane expected uint8 {(rows, packed_cols)}, got {bitplane.dtype} {tuple(bitplane.shape)}"
        )
    if exceptions.dtype != torch.uint8 or exceptions.ndim != 1:
        raise ValueError(
            f"exceptions expected 1D uint8, got {exceptions.dtype} {tuple(exceptions.shape)}"
        )
    if exc_index.dtype not in (torch.uint32, torch.int32, torch.int64) or tuple(
        exc_index.shape
    ) != tuple(exceptions.shape):
        raise ValueError(
            f"exc_index expected 1D uint32/int32/int64 matching exceptions; got {exc_index.dtype} {tuple(exc_index.shape)}"
        )
    dev = row_base.device
    shifts = torch.arange(8, dtype=torch.uint8, device=dev)
    unpacked = ((bitplane.to(dev)[..., None] >> shifts) & 1).reshape(rows, -1)[:, :cols]
    out = (
        (row_base.to(torch.int16).unsqueeze(-1) + unpacked.to(torch.int16))
        .to(torch.uint8)
        .contiguous()
    )
    if exceptions.numel():
        flat_idx = exc_index.to(device=dev, dtype=torch.int64)
        if int(flat_idx.min().item()) < 0 or int(flat_idx.max().item()) >= rows * cols:
            raise ValueError("row-base CSF exception index out of bounds")
        if flat_idx.numel() > 1 and bool((flat_idx[1:] <= flat_idx[:-1]).any()):
            raise ValueError(
                "row-base CSF exception indices must be strictly increasing"
            )
        out.reshape(-1)[flat_idx] = exceptions.to(dev)
    return out.reshape(target).contiguous()


def pack_per_expert_streams_cpu(
    w13_banks: Mapping[str, torch.Tensor],
    w2_banks: Mapping[str, torch.Tensor],
    expert_rate_u8: torch.Tensor,
    expert_slot_u16: torch.Tensor,
    *,
    rate_set: tuple[str, ...],
    hidden: int,
    intermediate: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack per-expert rate banks into flat int32 streams and per-expert u32 base offsets.

    Zero padding bytes are inserted between rates: each ``k2`` expert occupies
    16 uint32/tile, ``p25`` 20, ``k3`` 24, and ``k4`` 32. Returns
    ``(w13_stream, w2_stream, expert_rate_i32, w13_expert_base, w2_expert_base)``.
    """
    experts = int(expert_rate_u8.shape[0])
    slots_i32 = expert_slot_u16.detach().cpu().to(torch.int32)
    rates_i32 = expert_rate_u8.detach().cpu().to(torch.int32)

    def _bank_u32(bank: torch.Tensor) -> torch.Tensor:
        return bank.detach().cpu().contiguous().view(torch.int32).reshape(-1)

    w13_parts = [_bank_u32(w13_banks[name]) for name in rate_set if name in w13_banks]
    w2_parts = [_bank_u32(w2_banks[name]) for name in rate_set if name in w2_banks]
    w13_stream = torch.cat(w13_parts).contiguous()
    w2_stream = torch.cat(w2_parts).contiguous()

    w13_base = torch.empty((2, experts), dtype=torch.int32)
    w2_base = torch.empty((experts,), dtype=torch.int32)

    w13_bank_start = 0
    w2_bank_start = 0
    for name in rate_set:
        code = RATE_CODE[name]
        count = int((rates_i32 == code).sum().item())
        tile = RATE_TILE_U32[name]
        w13_half_expert = (hidden // 16) * (intermediate // 16) * tile
        w2_expert = (intermediate // 16) * (hidden // 16) * tile
        for expert in range(experts):
            if int(rates_i32[expert]) != code:
                continue
            slot = int(slots_i32[expert])
            w13_base[0, expert] = w13_bank_start + slot * w13_half_expert
            w13_base[1, expert] = w13_bank_start + (count + slot) * w13_half_expert
            w2_base[expert] = w2_bank_start + slot * w2_expert
        w13_bank_start += 2 * count * w13_half_expert
        w2_bank_start += count * w2_expert

    if w13_bank_start != int(w13_stream.numel()) or w2_bank_start != int(
        w2_stream.numel()
    ):
        raise RuntimeError(
            f"per-expert stream size mismatch: expected ({w13_bank_start}, {w2_bank_start}), "
            f"got ({int(w13_stream.numel())}, {int(w2_stream.numel())})"
        )
    return w13_stream, w2_stream, rates_i32, w13_base, w2_base


def pack_row_base_csf_to_block_payload(
    row_base: torch.Tensor,
    bitplane: torch.Tensor,
    exceptions: torch.Tensor,
    exc_index: torch.Tensor,
    *,
    experts: int,
    rows: int,
    columns: int,
    group_rows: int | None = None,
    device: torch.device | str = "cuda",
    clamp_max: int = 247,
):
    """Repack a ``ue8m0-row-base-offset1-u32-exceptions.v1`` plane directly into a
    resident CUDA :class:`CsfBlockPayload` (``destination=3``, 1-bit row-major,
    3-byte group records) without allocating a dense UE8M0 scale matrix.

    ``rows`` is the per-expert row count (``2 * intermediate`` for W13,
    ``hidden`` for W2). When ``group_rows`` partitions ``rows`` (e.g.
    ``group_rows=intermediate`` for W13), the payload stores ``sections = rows //
    group_rows`` independent row sections per expert so section 0 is ``up``
    (``[:intermediate]``) and section 1 is ``gate`` (``[intermediate:]``).
    """
    from b12x._lib.quant.csf_blocks import (
        BlockStorageLayout,
        CsfBlockPayload,
        _align16,
    )

    experts = int(experts)
    rows = int(rows)
    columns = int(columns)
    sec_rows = rows if group_rows is None else int(group_rows)
    if (
        experts <= 0
        or rows <= 0
        or columns <= 0
        or sec_rows <= 0
        or rows % sec_rows != 0
        or sec_rows % 128 != 0
        or columns % 4 != 0
    ):
        raise ValueError(
            "pack_row_base_csf_to_block_payload requires 128-aligned section rows and "
            f"4-aligned columns; got experts={experts}, rows={rows}, columns={columns}, "
            f"group_rows={group_rows}"
        )
    total_rows = experts * rows
    packed_cols = (columns + 7) // 8
    if row_base.dtype != torch.uint8 or tuple(row_base.shape) != (total_rows,):
        raise ValueError(
            f"row_base expected uint8 {(total_rows,)}, got {row_base.dtype} {tuple(row_base.shape)}"
        )
    if bitplane.dtype != torch.uint8 or tuple(bitplane.shape) != (
        total_rows,
        packed_cols,
    ):
        raise ValueError(
            f"bitplane expected uint8 {(total_rows, packed_cols)}, got {bitplane.dtype} {tuple(bitplane.shape)}"
        )
    if exceptions.dtype != torch.uint8 or exceptions.ndim != 1:
        raise ValueError(
            f"exceptions expected 1D uint8, got {exceptions.dtype} {tuple(exceptions.shape)}"
        )
    if exc_index.dtype not in (torch.uint32, torch.int32, torch.int64) or tuple(
        exc_index.shape
    ) != tuple(exceptions.shape):
        raise ValueError(
            f"exc_index expected 1D uint32/int32/int64 matching exceptions; got {exc_index.dtype} {tuple(exc_index.shape)}"
        )

    dev = torch.device(device)
    sections = rows // sec_rows
    num_sec_experts = experts * sections
    cg = columns // 4
    rg_count = sec_rows // 128
    groups = rg_count * cg
    pages = (groups + 31) // 32
    layout = BlockStorageLayout(
        sec_rows, columns, num_sec_experts, "mxfp4", group_records=True
    )

    rb_gpu = row_base.to(device=dev, dtype=torch.uint8, non_blocking=True).contiguous()
    bp_gpu = bitplane.to(device=dev, dtype=torch.uint8, non_blocking=True).contiguous()
    exc_gpu = exceptions.to(
        device=dev, dtype=torch.uint8, non_blocking=True
    ).contiguous()
    idx_gpu = exc_index.to(
        device=dev, dtype=torch.int64, non_blocking=True
    ).contiguous()

    if clamp_max < 255:
        if int(rb_gpu.max().item()) >= clamp_max:
            rb_gpu = rb_gpu.clamp(max=clamp_max - 1)
        if exc_gpu.numel() > 0:
            exc_gpu = exc_gpu.clamp(max=clamp_max)

    n_exc = int(exc_gpu.numel())
    if n_exc * 3 >= 1 << 32:
        raise ValueError("CSF exception arena must be smaller than 4 GiB")

    total_groups = num_sec_experts * groups
    if n_exc > 0:
        if (
            int(idx_gpu.min().item()) < 0
            or int(idx_gpu.max().item()) >= total_rows * columns
        ):
            raise ValueError("row-base CSF exception index out of bounds")
        row_global = idx_gpu // columns
        col = idx_gpu % columns
        e = row_global // rows
        r_in_e = row_global % rows
        sec = r_in_e // sec_rows
        r = r_in_e % sec_rows
        src_expert = e * sections + sec
        rg = r // 128
        cg_idx = col // 4
        grp = rg * cg + cg_idx
        key = src_expert * groups + grp
        pos = ((r - rg * 128) * 4 + (col - cg_idx * 4)).to(torch.int32)
        order = torch.argsort(key, stable=True)
        key_sorted = key[order]
        pos_sorted = pos[order].to(torch.uint16)
        val_sorted = exc_gpu[order]
        counts = torch.bincount(key_sorted, minlength=total_groups).to(torch.int64)
    else:
        pos_sorted = torch.empty((0,), dtype=torch.uint16, device=dev)
        val_sorted = torch.empty((0,), dtype=torch.uint8, device=dev)
        counts = torch.zeros((total_groups,), dtype=torch.int64, device=dev)

    prefix = torch.empty((total_groups + 1,), dtype=torch.int64, device=dev)
    prefix[0] = 0
    torch.cumsum(counts, dim=0, out=prefix[1:])

    storage = torch.zeros(
        (_align16(layout.source_records + 3 * n_exc),), dtype=torch.uint8, device=dev
    )
    values_offset = layout.source_records + 2 * n_exc
    storage[:8].view(torch.int64).fill_(values_offset)

    # 1. Row bases: exact 1:1 copy (L * sec_rows == experts * rows)
    storage[layout.bases : layout.bases + total_rows].copy_(rb_gpu)

    # 2. Native destination=3 1-bit codes: [L, rg_count, cg, 128, 4 bits] -> [L, rg_count, cg, 64 bytes]
    #    Each byte of `bp_gpu` holds 2 adjacent 4-bit column-groups (low nibble = even cg, high nibble = odd cg).
    nibbles = torch.stack((bp_gpu & 0x0F, bp_gpu >> 4), dim=-1).reshape(
        num_sec_experts, rg_count, 128, packed_cols * 2
    )[:, :, :, :cg]
    # Permute to [L, rg_count, cg, 64, 2] and pack 2 adjacent rows (even row -> low nibble, odd row -> high nibble)
    nib_grp = nibbles.permute(0, 1, 3, 2).reshape(num_sec_experts, rg_count, cg, 64, 2)
    packed_codes = (nib_grp[..., 0] | (nib_grp[..., 1] << 4)).contiguous().reshape(-1)
    storage[layout.codes : layout.codes + layout.experts * layout.code_bytes].copy_(
        packed_codes
    )

    # 3. Page bases [L, pages] uint32 and page-relative group offsets [L, groups + pages] uint16
    p_mat = prefix[:-1].reshape(num_sec_experts, groups)
    p_end = prefix[1:].reshape(num_sec_experts, groups)
    page_idx = torch.arange(pages, device=dev, dtype=torch.int64) * 32
    page_bases = p_mat[:, page_idx]  # [L, pages]
    storage[layout.page_bases : layout.page_bases + num_sec_experts * pages * 4].view(
        torch.uint32
    ).copy_(page_bases.to(torch.uint32).reshape(-1))

    # Build [L, groups + pages] uint16 offsets (each page of <=32 groups has len+1 entries)
    offsets_i32 = torch.empty(
        (num_sec_experts, groups + pages), dtype=torch.int32, device=dev
    )
    g_ids = torch.arange(groups, device=dev, dtype=torch.int64)
    g_pages = g_ids // 32
    g_dst = g_ids + g_pages
    rel_starts = p_mat - page_bases[:, g_pages]
    offsets_i32[:, g_dst] = rel_starts.to(torch.int32)
    # Closing sentinel at the end of every page
    last_g_per_page = torch.clamp(page_idx + 31, max=groups - 1)
    closing_dst = (
        last_g_per_page + torch.arange(pages, device=dev, dtype=torch.int64) + 1
    )
    rel_ends = p_end[:, last_g_per_page] - page_bases
    offsets_i32[:, closing_dst] = rel_ends.to(torch.int32)
    storage[
        layout.offsets : layout.offsets + num_sec_experts * (groups + pages) * 2
    ].view(torch.uint16).copy_(offsets_i32.to(torch.uint16).reshape(-1))

    # 4. Compact 3-byte exception records (uint16 positions + uint8 values)
    if n_exc > 0:
        storage[layout.source_records : layout.source_records + 2 * n_exc].view(
            torch.uint16
        ).copy_(pos_sorted)
        storage[values_offset : values_offset + n_exc].copy_(val_sorted)

    return CsfBlockPayload(
        storage,
        sec_rows,
        columns,
        num_sec_experts,
        "mxfp4",
        True,
        3,
        3,
        sections,
    )


class CsfInlineGeometry(NamedTuple):
    """Named 11-field geometry tuple consumed by :class:`CsfInlineReader`."""

    plane_rows: int
    plane_columns: int
    bits: int
    layout: int
    rows: int
    columns: int
    experts: int
    groups: int
    shared: int
    destination: int
    sections: int


def csf_inline_geometry(
    *,
    experts: int,
    section_rows: int,
    columns: int,
    sections: int = 1,
) -> CsfInlineGeometry:
    """Return the named :class:`CsfInlineReader` geometry for P8 inline CSF."""
    return CsfInlineGeometry(
        plane_rows=int(section_rows),
        plane_columns=int(columns),
        bits=1,
        layout=9,
        rows=int(section_rows),
        columns=int(columns),
        experts=int(experts),
        groups=1,
        shared=1,
        destination=3,
        sections=int(sections),
    )


__all__ = [
    "CSF_ROW_BASE_ACCEPTED",
    "CSF_ROW_BASE_ENCODING",
    "CsfInlineGeometry",
    "PAIR_MIX_INCREMENT",
    "PAIR_MIX_MULTIPLIER",
    "PER_EXPERT_SCHEMA",
    "PER_EXPERT_SCHEMA_V2",
    "PER_EXPERT_SCHEMAS",
    "RATE_CODE",
    "RATE_TILE_U32",
    "csf_inline_geometry",
    "decode_row_base_csf_plane",
    "max_tile_u32",
    "normalize_rate_set",
    "pack_per_expert_streams_cpu",
    "pack_row_base_csf_to_block_payload",
    "rate_set_bits",
]
