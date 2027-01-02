"""Pure-Python PCIe oneshot plain transport classifications.

Kept as a zero-dependency leaf module so CuTe kernel files can share transport
predicates with host preparation and tuning without pulling ``b12x.preparation``
or collective tuning modules into CuTe compile-cache closures.
"""

from __future__ import annotations

import os

_PAYLOAD_READY_TRANSPORTS = frozenset(
    (
        "remote_push_full",
        "remote_push_rsag",
        "tp8_island2_oneshot",
        "tp8_island2_rsag",
        "tp8_topo224_rsag",
    )
)

_FP32_ADDEND_TRANSPORTS = (
    "remote_push_full",
    "remote_push_rsag",
)

_TAGGED_PLAIN_TRANSPORTS = frozenset(
    (
        "remote_push_ll",
        "remote_push_simple",
        "tp2_remote_push",
        "tp2_remote_push_simple",
        "tp2_remote_push_stream",
    )
)


def _is_tagged_plain_transport(transport: object) -> bool:
    return str(transport) in _TAGGED_PLAIN_TRANSPORTS


def pcie_fp32_addend_enabled() -> bool:
    """Return True when opt-in FP32 wire transport for fused PCIe input addends is enabled.

    Controlled by ``B12X_PCIE_FP32_ADDEND`` (default ``0`` / opt-in). Eliminates
    rank-local ``add.rn.bf16x2`` rounding of ``routed + shared`` before cross-rank
    FP32 reduction on supported Lamport remote-push transports.
    """
    raw = os.environ.get("B12X_PCIE_FP32_ADDEND", "0").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"invalid B12X_PCIE_FP32_ADDEND={raw!r}; expected one of 0/1/false/true/no/yes/off/on"
    )
