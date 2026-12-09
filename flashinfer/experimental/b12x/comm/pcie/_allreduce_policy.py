"""Preparation-time crossovers for the BF16 PCIe transports."""

import os

# Graph replay measurements on SM120 GPUs with 188 SMs per device.
TP4_ONESHOT_MAX_BYTES = 24 * 1024
TP4_RSAG_MAX_BYTES = 2 * 1024 * 1024
BF16_TWOSHOT_MIN_BYTES = 64 * 1024
BF16_TWOSHOT_MAX_BYTES = 2 * 1024 * 1024
BF16_TWOSHOT_TP3_MIN_BYTES = 256 * 1024
BF16_TWOSHOT_TP3_MAX_BYTES = 4 * 1024 * 1024


def bf16_twoshot_tp3_enabled() -> bool:
    """Return True when lossless PCIeTwoShotBF16 is enabled for TP3 (>=256 KiB..4 MiB)."""
    raw = os.getenv("B12X_PCIE_BF16_TWOSHOT_TP3", "1").strip().lower()
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    raise ValueError(f"unrecognized B12X_PCIE_BF16_TWOSHOT_TP3 value: {raw!r}")


def tp3_bf16_uses_twoshot(nbytes: int, *, max_size: int | None = None) -> bool:
    """Return True when TP3 BF16 all-reduce uses lossless PCIeTwoShotBF16 for ``nbytes``."""
    cap = (
        BF16_TWOSHOT_TP3_MAX_BYTES
        if max_size is None
        else min(int(max_size), BF16_TWOSHOT_TP3_MAX_BYTES)
    )
    return bf16_twoshot_tp3_enabled() and BF16_TWOSHOT_TP3_MIN_BYTES <= nbytes <= cap


def tp4_bf16_transport(
    nbytes: int, *, payload_ready: bool, twoshot_available: bool
) -> str:
    """Choose among transports whose storage and alias contracts are satisfied."""
    if payload_ready:
        if nbytes <= TP4_ONESHOT_MAX_BYTES:
            return "remote_push_full"
        if twoshot_available and nbytes > TP4_RSAG_MAX_BYTES:
            return "twoshot"
        return "remote_push_rsag"
    if twoshot_available and nbytes >= BF16_TWOSHOT_MIN_BYTES:
        return "twoshot"
    return "pull"
