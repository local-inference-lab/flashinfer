"""Rate identities shared by the P8 planner, runtime and compiler."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch

RATE_CODE = {"k2": 0, "p25": 1, "k3": 2, "k4": 3, "k5": 4}
RATE_NAME = tuple(RATE_CODE)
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


__all__ = [
    "CSF_ROW_BASE_ACCEPTED",
    "CSF_ROW_BASE_ENCODING",
    "PAIR_MIX_INCREMENT",
    "PAIR_MIX_MULTIPLIER",
    "PER_EXPERT_SCHEMA",
    "PER_EXPERT_SCHEMA_V2",
    "PER_EXPERT_SCHEMAS",
    "RATE_CODE",
    "RATE_NAME",
    "RATE_TILE_U32",
    "decode_row_base_csf_plane",
    "max_tile_u32",
    "normalize_rate_set",
    "pack_per_expert_streams_cpu",
    "rate_set_bits",
]
