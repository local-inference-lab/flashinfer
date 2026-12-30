"""Public surface for caller-owned prepared RoCE runtimes."""

from __future__ import annotations
from ._cute_intrinsics import (
    GPU_WAKE_SLEEP_NS,
    HOST_POLL_SLEEP_NS,
    PACK_BYTES,
)
from ._preparation import plan, query_from_runtime
from ._proxy import ABI_VERSION as PROXY_ABI_VERSION, ProxyBackend
from ._tuning import RoceQuery
from .roce_oneshot import (
    API_VERSION,
    DEFAULT_MAX_GATHER_BYTES,
    DEFAULT_MAX_SIZE,
    SUPPORTED_DTYPES,
    SUPPORTED_WORLD_SIZES,
    RoceOneshotAllReduce as AllReduce,
    default_gid_index,
    discover_hcas,
    is_supported,
)

__all__ = [
    "API_VERSION",
    "PROXY_ABI_VERSION",
    "AllReduce",
    "DEFAULT_MAX_GATHER_BYTES",
    "DEFAULT_MAX_SIZE",
    "GPU_WAKE_SLEEP_NS",
    "HOST_POLL_SLEEP_NS",
    "PACK_BYTES",
    "ProxyBackend",
    "SUPPORTED_DTYPES",
    "SUPPORTED_WORLD_SIZES",
    "RoceQuery",
    "plan",
    "query_from_runtime",
    "default_gid_index",
    "discover_hcas",
    "is_supported",
]
