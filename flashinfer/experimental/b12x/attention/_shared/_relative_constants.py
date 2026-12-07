"""Host-safe SM120 constants and split-budget helpers for paged/relative attention."""

from __future__ import annotations

SMEM_LIMIT = 99 * 1024


def default_max_splits(
    num_reqs: int,
    num_kv_heads: int,
    num_sms: int = 188,
    cap: int = 32,
    *,
    head_splits: int = 1,
) -> int:
    """Split budget that fits in one wave on SM120 without oversubscribing."""
    ctas = max(int(num_reqs) * int(num_kv_heads) * int(head_splits), 1)
    return int(max(1, min(cap, num_sms // ctas)))


__all__ = ["SMEM_LIMIT", "default_max_splits"]
