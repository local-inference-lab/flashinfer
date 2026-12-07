"""Rate identities shared by the P8 planner, runtime and compiler."""

from __future__ import annotations

import hashlib
import math
from typing import Mapping, NamedTuple, Sequence

import torch

RATE_CODE = {"k2": 0, "p25": 1, "k3": 2, "k4": 3, "k5": 4}
RATE_TILE_U32 = {"k2": 16, "p25": 20, "k3": 24, "k4": 32, "k5": 40}
PER_EXPERT_SCHEMA = "glm53-p8-coupled-h512-h128-tp4-rank-per-expert.v1"
PER_EXPERT_SCHEMA_V2 = "trellismx-p8-coupled-per-expert-rank.v2"
PER_EXPERT_SCHEMAS = (PER_EXPERT_SCHEMA, PER_EXPERT_SCHEMA_V2)
SUPPORTED_ALPHABETS = frozenset({"e4m3", "e2m1", "hybrid"})
COMPANDER_SCALE_BY_ALPHABET = {"e4m3": 2.0, "e2m1": 1.4, "hybrid": 2.0}
CSF_ROW_BASE_ENCODING = "ue8m0-row-base-offset1-u32-exceptions.v1"
CSF_ROW_BASE_ACCEPTED = frozenset(
    {
        CSF_ROW_BASE_ENCODING,
        "ue8m0-row-base-offset1-u24-exceptions.v1",
    }
)
PAIR_MIX_MULTIPLIER = 1664525
PAIR_MIX_INCREMENT = 1013904223


def validate_alphabet_and_compander(
    metadata: Mapping[str, object], *, law: str
) -> tuple[str, float]:
    """Validate declared TrellisMX alphabet and its paired compander scale."""

    if "alphabet" not in metadata:
        raise ValueError("TrellisMX metadata is missing required field 'alphabet'")
    raw_alphabet = metadata["alphabet"]
    if not isinstance(raw_alphabet, str):
        raise ValueError(
            f"TrellisMX metadata 'alphabet' must be a string; got {raw_alphabet!r}"
        )
    alphabet = raw_alphabet.strip()
    if alphabet not in SUPPORTED_ALPHABETS:
        raise ValueError(
            f"TrellisMX alphabet must be one of {sorted(SUPPORTED_ALPHABETS)!r}; "
            f"got {alphabet!r}"
        )
    expected_compander = COMPANDER_SCALE_BY_ALPHABET[alphabet]
    if "compander_scale" in metadata:
        raw_compander = metadata["compander_scale"]
        if isinstance(raw_compander, bool):
            raise ValueError(
                f"TrellisMX metadata 'compander_scale' must be a number; got {raw_compander!r}"
            )
        try:
            compander = float(raw_compander)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"TrellisMX metadata 'compander_scale' must be a number; got {raw_compander!r}"
            ) from exc
        if compander != expected_compander:
            raise ValueError(
                f"TrellisMX compander_scale must be {expected_compander} for "
                f"alphabet {alphabet!r}; got {compander!r} (a different compander "
                "is a different law)"
            )
    elif law == "procedural-mcg-alpha2" and alphabet == "e4m3":
        compander = expected_compander
    else:
        raise ValueError(
            "TrellisMX metadata is missing required field 'compander_scale'; "
            f"law {law!r} with alphabet {alphabet!r} does not imply it"
        )
    return alphabet, compander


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


def _validate_row_base_csf_exc_index(flat_idx: torch.Tensor, limit: int) -> None:
    """Validate that 1D exception indices lie in ``[0, limit)`` and strictly increase."""

    if flat_idx.numel() == 0:
        return
    if int(flat_idx.min().item()) < 0 or int(flat_idx.max().item()) >= limit:
        raise ValueError("row-base CSF exception index out of bounds")
    if flat_idx.numel() > 1 and bool((flat_idx[1:] <= flat_idx[:-1]).any()):
        raise ValueError("row-base CSF exception indices must be strictly increasing")


def _validate_row_base_csf_inputs(
    row_base: torch.Tensor,
    bitplane: torch.Tensor,
    exceptions: torch.Tensor,
    exc_index: torch.Tensor,
    *,
    rows: int,
    cols: int,
) -> int:
    """Validate row-base CSF tensor dtypes and shapes; return ``packed_cols``."""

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
    return packed_cols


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
    _validate_row_base_csf_inputs(
        row_base, bitplane, exceptions, exc_index, rows=rows, cols=cols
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
        _validate_row_base_csf_exc_index(flat_idx, rows * cols)
        out.reshape(-1)[flat_idx] = exceptions.to(dev)
    return out.reshape(target).contiguous()


def sha256_row_base_csf_plane(
    row_base: torch.Tensor,
    bitplane: torch.Tensor,
    exceptions: torch.Tensor,
    exc_index: torch.Tensor,
    *,
    shape: Sequence[int],
    chunk_rows: int = 4096,
) -> str:
    """Compute the SHA-256 digest of a row-base CSF plane's logical UE8M0 bytes in bounded chunks."""

    target = tuple(int(dim) for dim in shape)
    if len(target) < 2:
        raise ValueError(f"row-base CSF target shape must be at least 2D; got {target}")
    cols = target[-1]
    rows = math.prod(target[:-1])
    _validate_row_base_csf_inputs(
        row_base, bitplane, exceptions, exc_index, rows=rows, cols=cols
    )
    rb_cpu = row_base.detach().cpu().contiguous()
    bp_cpu = bitplane.detach().cpu().contiguous()
    exc_cpu = exceptions.detach().cpu().contiguous()
    flat_idx = exc_index.detach().cpu().to(dtype=torch.int64).contiguous()
    _validate_row_base_csf_exc_index(flat_idx, rows * cols)
    shifts = torch.arange(8, dtype=torch.uint8)
    hasher = hashlib.sha256()
    step = max(1, int(chunk_rows))
    n_exc = int(flat_idx.numel())
    exc_pos = 0
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        unpacked = ((bp_cpu[r0:r1, :, None] >> shifts) & 1).reshape(r1 - r0, -1)[
            :, :cols
        ]
        block = (
            (rb_cpu[r0:r1].to(torch.int16).unsqueeze(-1) + unpacked.to(torch.int16))
            .to(torch.uint8)
            .contiguous()
        )
        if exc_pos < n_exc:
            elem_start = r0 * cols
            elem_end = r1 * cols
            end_pos = (
                int(
                    torch.searchsorted(flat_idx[exc_pos:], elem_end, right=False).item()
                )
                + exc_pos
            )
            if end_pos > exc_pos:
                sub_idx = flat_idx[exc_pos:end_pos] - elem_start
                block.reshape(-1)[sub_idx] = exc_cpu[exc_pos:end_pos]
                exc_pos = end_pos
        hasher.update(memoryview(block.numpy()))
    return hasher.hexdigest()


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

    w13_base = torch.empty((2, experts), dtype=torch.int64)
    w2_base = torch.empty((experts,), dtype=torch.int64)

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


def per_expert_assignment_sha256(
    expert_rate: torch.Tensor,
    w13_expert_base: torch.Tensor,
    w2_expert_base: torch.Tensor,
) -> str:
    """Canonical SHA-256 digest of a per-expert rate and stream-base assignment.

    Accepts ``w13_expert_base`` either in ``[2, E]`` layout or interleaved
    ``[2 * E]`` upload layout (``[gate_0, up_0, gate_1, up_1, ...]``).
    """
    if expert_rate.ndim != 1 or expert_rate.is_floating_point():
        raise ValueError(
            f"expert_rate must be a 1D integer tensor; got {expert_rate.dtype} {tuple(expert_rate.shape)}"
        )
    rate_cpu = expert_rate.detach().to(device="cpu", dtype=torch.int32).contiguous()
    experts = int(rate_cpu.shape[0])
    if w13_expert_base.is_floating_point():
        raise ValueError(
            f"w13_expert_base must be an integer tensor; got {w13_expert_base.dtype}"
        )
    if w13_expert_base.ndim == 2 and tuple(w13_expert_base.shape) == (2, experts):
        w13_flat = (
            w13_expert_base.detach()
            .transpose(0, 1)
            .reshape(-1)
            .to(device="cpu", dtype=torch.int64)
            .contiguous()
        )
    elif w13_expert_base.ndim == 1 and int(w13_expert_base.shape[0]) == 2 * experts:
        w13_flat = (
            w13_expert_base.detach().to(device="cpu", dtype=torch.int64).contiguous()
        )
    else:
        raise ValueError(
            f"w13_expert_base must have shape {(2, experts)} or {(2 * experts,)}; "
            f"got {tuple(w13_expert_base.shape)}"
        )
    if (
        w2_expert_base.ndim != 1
        or int(w2_expert_base.shape[0]) != experts
        or w2_expert_base.is_floating_point()
    ):
        raise ValueError(
            f"w2_expert_base must be an integer tensor of shape {(experts,)}; "
            f"got {w2_expert_base.dtype} {tuple(w2_expert_base.shape)}"
        )
    w2_cpu = w2_expert_base.detach().to(device="cpu", dtype=torch.int64).contiguous()
    hasher = hashlib.sha256()
    hasher.update(f"p8-assignment-v1:{experts}:".encode())
    hasher.update(memoryview(rate_cpu.numpy().astype("<i4", copy=False)))
    hasher.update(memoryview(w13_flat.numpy().astype("<i8", copy=False)))
    hasher.update(memoryview(w2_cpu.numpy().astype("<i8", copy=False)))
    return hasher.hexdigest()


def expert_rate_sha256(expert_rate: torch.Tensor) -> str:
    """Canonical SHA-256 digest of an immutable per-expert rate-code table."""
    if expert_rate.ndim != 1 or expert_rate.is_floating_point():
        raise ValueError(
            f"expert_rate must be a 1-D integer tensor; got {expert_rate.dtype} {tuple(expert_rate.shape)}"
        )
    rate_cpu = expert_rate.detach().to(device="cpu", dtype=torch.int32).contiguous()
    hasher = hashlib.sha256()
    hasher.update(f"p8-expert-rate-v1:{int(rate_cpu.shape[0])}:".encode())
    hasher.update(memoryview(rate_cpu.numpy().astype("<i4", copy=False)))
    return hasher.hexdigest()


def uniform_rate_assignment_sha256(
    *,
    experts: int,
    hidden: int,
    intermediate: int,
    trellis_bits: int,
) -> str:
    """Canonical SHA-256 digest of a uniform-rate expert assignment."""
    name = f"k{int(trellis_bits)}"
    if name not in RATE_CODE:
        raise ValueError(f"unsupported uniform trellis_bits={trellis_bits}")
    experts = int(experts)
    tile = RATE_TILE_U32[name]
    rate = torch.full((experts,), RATE_CODE[name], dtype=torch.int32)
    w13_half_expert = (int(hidden) // 16) * (int(intermediate) // 16) * tile
    w13_half = experts * w13_half_expert
    w13_base = torch.empty((2, experts), dtype=torch.int64)
    w13_base[0] = torch.arange(experts, dtype=torch.int64) * w13_half_expert
    w13_base[1] = w13_base[0] + w13_half
    w2_base = torch.arange(experts, dtype=torch.int64) * (
        (int(intermediate) // 16) * (int(hidden) // 16) * tile
    )
    return per_expert_assignment_sha256(rate, w13_base, w2_base)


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
    packed_cols = _validate_row_base_csf_inputs(
        row_base, bitplane, exceptions, exc_index, rows=total_rows, cols=columns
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
        saturated = rb_gpu >= clamp_max
        if bool(saturated.any()):
            bp_gpu = torch.where(saturated[:, None], torch.zeros_like(bp_gpu), bp_gpu)
            rb_gpu = rb_gpu.clamp(max=clamp_max)
        if exc_gpu.numel() > 0:
            exc_gpu = exc_gpu.clamp(max=clamp_max)

    n_exc = int(exc_gpu.numel())
    if n_exc * 3 >= 1 << 32:
        raise ValueError("CSF exception arena must be smaller than 4 GiB")

    total_groups = num_sec_experts * groups
    if n_exc > 0:
        _validate_row_base_csf_exc_index(idx_gpu, total_rows * columns)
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


def validate_csf_block_payload_storage(
    storage: torch.Tensor,
    *,
    experts: int,
    section_rows: int,
    columns: int,
    sections: int = 1,
) -> tuple[object, int, int]:
    """Validate flat ``destination=3`` 1-bit CSF payload storage header and bounds.

    Returns ``(layout, values_offset, n_exc)``.
    """
    from b12x._lib.quant.csf_blocks import BlockStorageLayout

    experts = int(experts)
    section_rows = int(section_rows)
    columns = int(columns)
    sections = int(sections)
    if (
        experts <= 0
        or section_rows <= 0
        or columns <= 0
        or sections <= 0
        or section_rows % 128 != 0
        or columns % 4 != 0
    ):
        raise ValueError(
            "CSF block payload requires 128-aligned section_rows and 4-aligned columns; "
            f"got experts={experts}, section_rows={section_rows}, columns={columns}, sections={sections}"
        )
    if (
        not isinstance(storage, torch.Tensor)
        or storage.dtype != torch.uint8
        or storage.ndim != 1
        or not storage.is_contiguous()
    ):
        raise ValueError("CSF block payload storage must be 1D contiguous uint8")
    num_sec_experts = experts * sections
    layout = BlockStorageLayout(
        section_rows, columns, num_sec_experts, "mxfp4", group_records=True
    )
    if storage.numel() < layout.source_records:
        raise ValueError(
            f"CSF block payload storage too short ({storage.numel()} < {layout.source_records})"
        )
    values_offset = int(storage[:8].view(torch.int64).item())
    if (
        values_offset < layout.source_records
        or (values_offset - layout.source_records) % 2 != 0
    ):
        raise ValueError(
            f"CSF block payload has invalid values_offset={values_offset} "
            f"(source_records={layout.source_records})"
        )
    n_exc = (values_offset - layout.source_records) // 2
    if values_offset + n_exc > storage.numel():
        raise ValueError(
            f"CSF block payload exception region exceeds storage "
            f"({values_offset + n_exc} > {storage.numel()})"
        )
    return layout, values_offset, n_exc


def decode_csf_block_payload_expert_chunk(
    storage: torch.Tensor,
    *,
    experts: int,
    section_rows: int,
    columns: int,
    sections: int = 1,
    expert_start: int,
    expert_end: int,
    validated: tuple[object, int, int] | None = None,
) -> torch.Tensor:
    """Decode logical UE8M0 scales for ``[expert_start, expert_end)`` from ``destination=3`` CSF storage."""

    if validated is None:
        layout, values_offset, n_exc = validate_csf_block_payload_storage(
            storage,
            experts=experts,
            section_rows=section_rows,
            columns=columns,
            sections=sections,
        )
    else:
        layout, values_offset, n_exc = validated
    e0 = int(expert_start)
    e1 = int(expert_end)
    if not (0 <= e0 < e1 <= int(experts)):
        raise ValueError(
            f"CSF decode expert slice [{e0}, {e1}) out of range for experts={experts}"
        )
    dev = storage.device
    s0 = e0 * int(sections)
    s1 = e1 * int(sections)
    chunk_se = s1 - s0
    rg_count = int(section_rows) // 128
    cg = int(columns) // 4
    groups = rg_count * cg
    pages = (groups + 31) // 32

    bases = storage[
        layout.bases + s0 * section_rows : layout.bases + s1 * section_rows
    ].reshape(chunk_se, section_rows)
    code_bytes = storage[
        layout.codes + s0 * layout.code_bytes : layout.codes + s1 * layout.code_bytes
    ].reshape(chunk_se, rg_count, cg, 64)
    lo = code_bytes & 0x0F
    hi = code_bytes >> 4
    nib_grp = torch.stack((lo, hi), dim=-1).reshape(chunk_se, rg_count, cg, 128)
    nibbles = nib_grp.permute(0, 1, 3, 2)
    shifts = torch.arange(4, dtype=torch.uint8, device=dev)
    deltas = ((nibbles[..., None] >> shifts) & 1).reshape(
        chunk_se, section_rows, columns
    )
    out_i16 = bases.to(torch.int16).unsqueeze(-1) + deltas.to(torch.int16)
    if int(out_i16.max().item()) > 255:
        raise ValueError("CSF block payload decoded scale overflows uint8")
    out = out_i16.to(torch.uint8)

    page_bases = (
        storage[layout.page_bases + s0 * pages * 4 : layout.page_bases + s1 * pages * 4]
        .view(torch.uint32)
        .reshape(chunk_se, pages)
        .to(torch.int64)
    )
    offsets = (
        storage[
            layout.offsets + s0 * (groups + pages) * 2 : layout.offsets
            + s1 * (groups + pages) * 2
        ]
        .view(torch.uint16)
        .reshape(chunk_se, groups + pages)
        .to(torch.int64)
    )
    g_ids = torch.arange(groups, device=dev, dtype=torch.int64)
    g_pages = g_ids // 32
    g_slot = g_ids + g_pages
    pb = page_bases[:, g_pages]
    starts = pb + offsets[:, g_slot]
    ends = pb + offsets[:, g_slot + 1]
    if (
        bool((ends < starts).any())
        or bool((starts < 0).any())
        or bool((ends > n_exc).any())
    ):
        raise ValueError("CSF block payload group exception offsets out of bounds")
    counts = ends - starts
    chunk_exc = int(counts.sum().item())
    if chunk_exc > 0:
        flat_starts = starts.reshape(-1)
        flat_counts = counts.reshape(-1)
        nz = flat_counts.nonzero(as_tuple=False).squeeze(-1)
        nz_starts = flat_starts[nz]
        nz_counts = flat_counts[nz]
        group_of_exc = torch.repeat_interleave(nz, nz_counts)
        cum = torch.cumsum(nz_counts, dim=0)
        group_base_exc = cum - nz_counts
        within = torch.arange(
            chunk_exc, device=dev, dtype=torch.int64
        ) - torch.repeat_interleave(group_base_exc, nz_counts)
        rec_idx = torch.repeat_interleave(nz_starts, nz_counts) + within
        pos_all = storage[
            layout.source_records : layout.source_records + 2 * n_exc
        ].view(torch.int16)
        val_all = storage[values_offset : values_offset + n_exc]
        exc_pos = pos_all[rec_idx].to(torch.int64) & 0xFFFF
        if int(exc_pos.max().item()) >= 512:
            raise ValueError("CSF block payload exception position out of bounds")
        exc_val = val_all[rec_idx]
        se_local = group_of_exc // groups
        grp = group_of_exc % groups
        rg = grp // cg
        cg_idx = grp % cg
        r = rg * 128 + (exc_pos // 4)
        c = cg_idx * 4 + (exc_pos % 4)
        out[se_local, r, c] = exc_val
    return out.reshape(
        e1 - e0, int(sections) * int(section_rows), int(columns)
    ).contiguous()


def decode_csf_block_payload_storage(
    storage: torch.Tensor,
    *,
    experts: int,
    section_rows: int,
    columns: int,
    sections: int = 1,
    chunk_experts: int = 16,
) -> torch.Tensor:
    """Decode an entire ``destination=3`` CSF payload storage into ``uint8 [E, sections*section_rows, columns]``."""

    validated = validate_csf_block_payload_storage(
        storage,
        experts=experts,
        section_rows=section_rows,
        columns=columns,
        sections=sections,
    )
    out = torch.empty(
        (int(experts), int(sections) * int(section_rows), int(columns)),
        dtype=torch.uint8,
        device=storage.device,
    )
    step = max(1, int(chunk_experts))
    for e0 in range(0, int(experts), step):
        e1 = min(int(experts), e0 + step)
        out[e0:e1].copy_(
            decode_csf_block_payload_expert_chunk(
                storage,
                experts=experts,
                section_rows=section_rows,
                columns=columns,
                sections=sections,
                expert_start=e0,
                expert_end=e1,
                validated=validated,
            )
        )
    return out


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
    "COMPANDER_SCALE_BY_ALPHABET",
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
    "SUPPORTED_ALPHABETS",
    "csf_inline_geometry",
    "decode_csf_block_payload_expert_chunk",
    "decode_csf_block_payload_storage",
    "decode_row_base_csf_plane",
    "expert_rate_sha256",
    "max_tile_u32",
    "normalize_rate_set",
    "pack_per_expert_streams_cpu",
    "pack_row_base_csf_to_block_payload",
    "rate_set_bits",
    "sha256_row_base_csf_plane",
    "validate_alphabet_and_compander",
    "validate_csf_block_payload_storage",
]
