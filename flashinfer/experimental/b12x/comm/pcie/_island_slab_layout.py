# SPDX-License-Identifier: Apache-2.0
"""Shared slab layout and environment-policy helpers for TP16 PCIe island collectives.

All TP16 island transports (`PCIeIslandRSAllReduce`, `_island_copy`, `island_row`,
`_island_ro_cute`, and `_island_ws_cute`) share one communicator-owned IPC slab per
rank. Keeping every offset and region size in one pure-Python module guarantees that
transient staging regions and persistent flag/epoch counters never drift or overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os

ISLAND_SLAB_ALIGNMENT = 256
ISLAND_SIZE = 4
MAX_ISLANDS = 4
MAX_WORLD_SIZE = ISLAND_SIZE * MAX_ISLANDS
MAX_BLOCKS = 64

# Header counters precede three arrival-flag regions (one 128 B cache line per CTA/peer).
ACTIVE_EPOCH_OFFSET = MAX_BLOCKS * 4
RS_ARRIVED = ((ACTIVE_EPOCH_OFFSET + MAX_BLOCKS * 4 + 255) // 256) * 256
XS_ARRIVED = RS_ARRIVED + MAX_BLOCKS * ISLAND_SIZE * 128
AG_ARRIVED = XS_ARRIVED + MAX_BLOCKS * ISLAND_SIZE * 128
HEADER_BYTES = AG_ARRIVED + MAX_BLOCKS * ISLAND_SIZE * 128

# Copy-scratch header:
# - Bytes [0..255]: rendezvous counters & single-writer arrival words (252: unread flush word).
# - Bytes [256..4095]: dedicated persistent epoch/per-CTA flags for _A2A4x4Bulk
#   (_A2A_EPOCH_OFF=256, _A2A_ARRIVED_OFF=260, _A2A_HOP1_FLAGS_OFF=512..2047,
#    _A2A_HOP2_FLAGS_OFF=2048..3583).
COPY_FLAG_BYTES = 4096
A2A_EPOCH_OFF = 256
A2A_ARRIVED_OFF = 260
A2A_HOP1_FLAGS_OFF = 512
A2A_HOP2_FLAGS_OFF = 2048

# First 256 bytes of the dedicated RO / WS slab regions hold two u32 counters:
#   +0: epoch   (slot = epoch & 1)
#   +4: arrived (grid-exit CTA arrival count)
RO_HEADER_BYTES = 256
WS_FLAG_RESERVE_BYTES = 128 * 1024

_DISABLED_ENV_VALUES = frozenset({"0", "false", "no", "off"})


def align_up(value: int, alignment: int = ISLAND_SLAB_ALIGNMENT) -> int:
    return (int(value) + alignment - 1) // alignment * alignment


def island_env_flag(name: str, *, default: bool = False) -> bool:
    """Resolve an island collective boolean env flag with unified polarity."""
    raw = os.getenv(name)
    if raw is None:
        return bool(default)
    cleaned = raw.strip().lower()
    if cleaned == "":
        return bool(default)
    return cleaned not in _DISABLED_ENV_VALUES


def copy_scratch_bytes(quarter_words: int) -> int:
    quarter_words_i = int(quarter_words)
    packet_words = quarter_words_i // 4
    # 10 packet_words (stage + inbox) + 4 quarter_words (assembled)
    # + 256 B alignment slack + 2 quarter_words (isolated 2-bank A2A4x4Bulk staging).
    return COPY_FLAG_BYTES + (10 * packet_words + 6 * quarter_words_i) * 4 + 256


def ro_slot_bytes_for_capacity() -> int:
    """Return per-slot byte budget for the zero-initialized 2-slot Lamport RO region.

    Dedicated strictly to IslandRO AllReduce / fused decode epilogues (`elems <= 64 * 7168`):
    `12 * 224 KiB = 2,688 KiB`. Isolated from Warp-Spec RS/AG (`ws_offset`) so Lamport
    zero-sentinels are never disturbed by non-zero RS/AG traffic on the same runtime.
    """
    need = 12 * 64 * (7168 // 2)
    return align_up(need)


def ro_region_bytes() -> int:
    return RO_HEADER_BYTES + 2 * ro_slot_bytes_for_capacity()


def ws_slot_bytes_for_capacity(quarter_capacity_pairs: int) -> int:
    """Per-slot byte budget for the isolated 2-slot Warp-Spec RS/AG region.

    Needs 19 * max_sbytes (16 stage + 3 cross partials for RS; 16 shards for AG)
    plus 128 KiB per-CTA chunk flags.
    """
    max_sbytes = int(quarter_capacity_pairs)
    need = 19 * max_sbytes + WS_FLAG_RESERVE_BYTES
    return align_up(need)


def ws_region_bytes(quarter_capacity_pairs: int) -> int:
    return RO_HEADER_BYTES + 2 * ws_slot_bytes_for_capacity(quarter_capacity_pairs)


def ws_region_from_final(final_offset: int, quarter_capacity: int) -> tuple[int, int]:
    """Compute `(ws_offset, ws_slot_bytes)` directly without building the full layout."""
    qcap = int(quarter_capacity)
    copy_base = align_up(int(final_offset) + qcap * 32)
    ro_offset = align_up(copy_base + copy_scratch_bytes(qcap))
    ws_offset = align_up(ro_offset + ro_region_bytes())
    return ws_offset, ws_slot_bytes_for_capacity(qcap)


def a2a_off_for_quarter_capacity(quarter_capacity: int) -> int:
    """Compute `_A2A4x4Bulk` staging offset relative to `copy_base`."""
    qcap = int(quarter_capacity)
    quarter_bytes = qcap * 4
    packet_bytes = quarter_bytes // 4
    assembled = COPY_FLAG_BYTES + 10 * packet_bytes
    return align_up(assembled + 4 * quarter_bytes)


@dataclass(frozen=True)
class IslandSlabLayout:
    """Complete disjoint byte layout of one TP16 island communicator slab."""

    quarter_capacity: int
    quarter_bytes: int
    vector_bytes: int
    stage_offset: int
    part_offset: int
    final_offset: int
    copy_base: int
    flag_bytes: int
    copy_scratch_size: int
    packet_bytes: int
    stage_in_copy: int
    inbox_in_copy: int
    assembled_in_copy: int
    a2a_off_in_copy: int
    ro_offset: int
    ro_slot_bytes: int
    ro_bytes: int
    ws_offset: int
    ws_slot_bytes: int
    ws_bytes: int
    slab_bytes: int

    def row_cross_offset(self, parity: int) -> int:
        """Byte offset of `island_row` cross-island staging for `parity in (0, 1)`.

        Starts strictly past `flag_bytes` (`COPY_FLAG_BYTES = 4096`) so cross-island
        BF16 partials never overlap rendezvous counters `[0, 256)` or `_A2A4x4Bulk`
        persistent epoch/CTA flags `[256, 3584)`.
        """
        return (
            self.copy_base
            + self.flag_bytes
            + (int(parity) & 1) * self.quarter_capacity * 12
        )


@lru_cache(maxsize=64)
def island_slab_layout_from_final(
    final_offset: int,
    quarter_capacity: int,
    *,
    stage_offset: int = 0,
    part_offset: int = 0,
) -> IslandSlabLayout:
    """Derive copy-scratch, RO, WS, and total slab offsets from `(final_offset, quarter_capacity)`."""
    qcap = int(quarter_capacity)
    if qcap <= 0 or qcap % 8 != 0:
        raise ValueError(
            f"quarter_capacity must be a positive multiple of 8, got {qcap}"
        )
    final_i = int(final_offset)
    quarter_bytes = qcap * 4
    vector_bytes = quarter_bytes * ISLAND_SIZE
    copy_base = align_up(final_i + 2 * vector_bytes)
    copy_scratch_size = copy_scratch_bytes(qcap)
    packet_bytes = quarter_bytes // 4
    stage_in_copy = COPY_FLAG_BYTES
    inbox_in_copy = stage_in_copy + 6 * packet_bytes
    assembled_in_copy = inbox_in_copy + 4 * packet_bytes
    a2a_off_in_copy = align_up(assembled_in_copy + 4 * quarter_bytes)
    ro_offset = align_up(copy_base + copy_scratch_size)
    ro_slot_bytes = ro_slot_bytes_for_capacity()
    ro_bytes = ro_region_bytes()
    ws_offset = align_up(ro_offset + ro_bytes)
    ws_slot_bytes = ws_slot_bytes_for_capacity(qcap)
    ws_bytes = ws_region_bytes(qcap)
    slab_bytes = ws_offset + ws_bytes
    return IslandSlabLayout(
        quarter_capacity=qcap,
        quarter_bytes=quarter_bytes,
        vector_bytes=vector_bytes,
        stage_offset=int(stage_offset),
        part_offset=int(part_offset),
        final_offset=final_i,
        copy_base=copy_base,
        flag_bytes=COPY_FLAG_BYTES,
        copy_scratch_size=copy_scratch_size,
        packet_bytes=packet_bytes,
        stage_in_copy=stage_in_copy,
        inbox_in_copy=inbox_in_copy,
        assembled_in_copy=assembled_in_copy,
        a2a_off_in_copy=a2a_off_in_copy,
        ro_offset=ro_offset,
        ro_slot_bytes=ro_slot_bytes,
        ro_bytes=ro_bytes,
        ws_offset=ws_offset,
        ws_slot_bytes=ws_slot_bytes,
        ws_bytes=ws_bytes,
        slab_bytes=slab_bytes,
    )


@lru_cache(maxsize=64)
def island_slab_layout(
    quarter_capacity: int, *, header_bytes: int = HEADER_BYTES
) -> IslandSlabLayout:
    """Compute the full TP16 island slab layout for `quarter_capacity` BF16x2 pairs."""
    qcap = int(quarter_capacity)
    quarter_bytes = qcap * 4
    vector_bytes = quarter_bytes * ISLAND_SIZE
    stage_offset = align_up(header_bytes)
    part_offset = align_up(stage_offset + 2 * vector_bytes)
    final_offset = align_up(part_offset + 2 * quarter_bytes)
    return island_slab_layout_from_final(
        final_offset,
        qcap,
        stage_offset=stage_offset,
        part_offset=part_offset,
    )


def island_slab_layout_for_max_elements(max_elements: int) -> IslandSlabLayout:
    """Compute the full TP16 island slab layout for `max_elements` BF16 values."""
    elems = int(max_elements)
    if elems <= 0 or elems % 2 != 0:
        raise ValueError("max_elements must be a positive even count")
    max_pairs = elems // 2
    quarter_capacity = align_up((max_pairs + ISLAND_SIZE - 1) // ISLAND_SIZE, 8)
    return island_slab_layout(quarter_capacity)


__all__ = [
    "A2A_ARRIVED_OFF",
    "A2A_EPOCH_OFF",
    "A2A_HOP1_FLAGS_OFF",
    "A2A_HOP2_FLAGS_OFF",
    "ACTIVE_EPOCH_OFFSET",
    "AG_ARRIVED",
    "COPY_FLAG_BYTES",
    "HEADER_BYTES",
    "ISLAND_SIZE",
    "ISLAND_SLAB_ALIGNMENT",
    "IslandSlabLayout",
    "MAX_BLOCKS",
    "MAX_ISLANDS",
    "MAX_WORLD_SIZE",
    "RO_HEADER_BYTES",
    "RS_ARRIVED",
    "WS_FLAG_RESERVE_BYTES",
    "XS_ARRIVED",
    "a2a_off_for_quarter_capacity",
    "align_up",
    "copy_scratch_bytes",
    "island_env_flag",
    "island_slab_layout",
    "island_slab_layout_for_max_elements",
    "island_slab_layout_from_final",
    "ro_region_bytes",
    "ro_slot_bytes_for_capacity",
    "ws_region_bytes",
    "ws_region_from_final",
    "ws_slot_bytes_for_capacity",
]
