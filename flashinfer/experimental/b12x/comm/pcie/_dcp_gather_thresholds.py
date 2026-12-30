"""Shared protocol size thresholds and pull-plane selection for PCIe DCP AllGatherHeads."""

from __future__ import annotations

# Minimum per-rank payload (bytes) for SM-issued peer-read pull plane on TP3.
_GATHER_PULL_MIN_BYTES = 4096

# Minimum per-rank payload in 16-byte packs (and bytes) for switch-aware 2-hop gather.
_GATHER_TWOHOP_MIN_PACKS = 4096
_GATHER_TWOHOP_MIN_BYTES = _GATHER_TWOHOP_MIN_PACKS * 16


def _gather_pull_enabled(world_size: int) -> bool:
    """Select the pull data plane for the generic (non-TP2) head gather.

    On asymmetric host-bridge PCIe fabrics (TP3 NODE topology), SM-issued peer
    reads outperform staggered posted peer writes for payloads >= 4 KiB per rank;
    smaller payloads remain on the lower-latency push plane.
    """
    return int(world_size) == 3
