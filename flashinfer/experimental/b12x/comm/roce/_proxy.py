"""Build and bind the RDMA proxy shared library (``_roce_proxy.c``).

The proxy is plain C over libibverbs.  It is compiled once per source hash
with the host C compiler into the b12x cache directory, so the package stays
pure Python for packaging purposes while the RDMA posting loop runs without
the interpreter on its critical path.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import shutil
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

_SOURCE = Path(__file__).with_name("_roce_proxy.c")
_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None

BLOB_STRUCT_ERR = "roce proxy blob size mismatch"
# Region layout, doorbell protocol and connection blob of ``_roce_proxy.c``; native runtimes vendor
# the same file.
ABI_VERSION = 15
# Reliable queue pairs per rail (``ROCE_MAX_LANES``): consecutive chunks of one peer and rail use
# separate lanes.
MAX_LANES = 4


def _validate_traffic_class(traffic_class: int) -> int:
    """Validate an explicit IP DSCP/ECN byte for RoCE queue pairs."""
    if isinstance(traffic_class, bool) or not isinstance(traffic_class, int):
        raise ValueError("traffic_class must be an integer from 0 to 255")
    if not 0 <= traffic_class <= 255:
        raise ValueError("traffic_class must be an integer from 0 to 255")
    return traffic_class


@runtime_checkable
class ProxyBackend(Protocol):
    """Pluggable RDMA proxy adapter contract consumed by ``RoceOneshotAllReduce``."""

    ABI_VERSION: int
    MAX_LANES: int
    Layout: type[Any]
    Proxy: type[Any]

    def load(self) -> Any: ...


def _traffic_class() -> int:
    """IP DSCP/ECN byte for every RoCE queue pair, resolved once at setup."""
    for name in ("B12X_ROCE_TRAFFIC_CLASS", "NCCL_IB_TC"):
        raw = os.getenv(name)
        if raw is not None:
            try:
                value = int(raw, 0)
            except ValueError:
                raise ValueError(f"{name} must be an integer from 0 to 255") from None
            if not 0 <= value <= 255:
                raise ValueError(f"{name} must be an integer from 0 to 255")
            return value
    return 0


def _cache_dir() -> Path:
    """Directory for the compiled proxy library: ``B12X_ROCE_CACHE_DIR``, else ``<XDG cache>/b12x/roce``."""
    override = os.getenv("B12X_ROCE_CACHE_DIR")
    if override:
        return Path(override)
    root = os.getenv("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return Path(root) / "b12x" / "roce"


def _compiler() -> str:
    """Host C compiler used to build the proxy (``CC``, gcc, cc, or clang)."""
    for candidate in (os.getenv("CC"), "gcc", "cc", "clang"):
        if candidate and shutil.which(candidate):
            return candidate
    raise RuntimeError(
        "b12x.comm.roce needs a C compiler (gcc/cc/clang) and libibverbs headers "
        "to build its RDMA proxy"
    )


def _build() -> Path:
    """Compile the proxy source into the cache directory keyed by source hash; returns the .so path."""
    source = _SOURCE.read_bytes()
    digest = hashlib.sha256(source).hexdigest()[:16]
    cache = _cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"roce_proxy-{digest}.so"
    if target.exists():
        return target
    tmp = cache / f".roce_proxy-{digest}-{os.getpid()}.so"
    cmd = [
        _compiler(),
        "-O2",
        "-std=gnu11",
        "-shared",
        "-fPIC",
        "-o",
        str(tmp),
        str(_SOURCE),
        "-libverbs",
        "-lpthread",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                "failed to build the b12x RoCE proxy: "
                + " ".join(cmd)
                + "\n"
                + proc.stderr
            )
        os.replace(tmp, target)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
    return target


def load() -> ctypes.CDLL:
    """Return the bound proxy library, building it on first use."""

    global _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        lib = ctypes.CDLL(str(_build()), use_errno=True)
        u64 = ctypes.c_uint64
        p = ctypes.c_void_p
        lib.roce_abi_version.restype = ctypes.c_int
        lib.roce_abi_version.argtypes = []
        lib.roce_layout.restype = ctypes.c_int
        lib.roce_layout.argtypes = [ctypes.c_int, u64, u64, u64, ctypes.POINTER(u64)]
        lib.roce_blob_bytes.restype = u64
        lib.roce_blob_bytes.argtypes = []
        lib.roce_create.restype = p
        lib.roce_create.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            p,
            u64,
            u64,
            u64,
            u64,
            ctypes.c_char_p,
            u64,
        ]
        lib.roce_create_with_gids.restype = p
        lib.roce_create_with_gids.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            p,
            u64,
            u64,
            u64,
            u64,
            ctypes.c_char_p,
            u64,
        ]
        lib.roce_enable_ring.restype = ctypes.c_int
        lib.roce_enable_ring.argtypes = [p]
        lib.roce_enable_ring_open.restype = ctypes.c_int
        lib.roce_enable_ring_open.argtypes = [p]
        lib.roce_local_blob.restype = ctypes.c_int
        lib.roce_local_blob.argtypes = [p, p, u64]
        lib.roce_connect.restype = ctypes.c_int
        lib.roce_connect.argtypes = [
            p,
            p,
            u64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
        ]
        lib.roce_set_relay.restype = ctypes.c_int
        lib.roce_set_relay.argtypes = [p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        lib.roce_start.restype = ctypes.c_int
        lib.roce_start.argtypes = [p]
        lib.roce_stop.restype = None
        lib.roce_stop.argtypes = [p]
        lib.roce_failed.restype = ctypes.c_int
        lib.roce_failed.argtypes = [p]
        lib.roce_error.restype = ctypes.c_char_p
        lib.roce_error.argtypes = [p]
        lib.roce_stat.restype = u64
        lib.roce_stat.argtypes = [p, ctypes.c_int]
        lib.roce_hca_stat.restype = u64
        lib.roce_hca_stat.argtypes = [p, ctypes.c_int, ctypes.c_int]
        lib.roce_destroy.restype = None
        lib.roce_destroy.argtypes = [p]
        if lib.roce_abi_version() != ABI_VERSION:
            raise RuntimeError("unexpected b12x RoCE proxy ABI version")
        _LIB = lib
        return lib


def _neighbor_ranks(rank: int, world: int, *, ring_open: bool) -> set[int]:
    """``_routes.neighbor_ranks``, reached through the package or, when this module is loaded from its
    file alone (the native validator does), from the sibling file."""
    try:
        from ._routes import neighbor_ranks
    except ImportError:
        import importlib.util
        import sys

        path = Path(__file__).with_name("_routes.py")
        spec = importlib.util.spec_from_file_location("_roce_routes_standalone", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclasses in the module resolve it by name
        spec.loader.exec_module(module)
        neighbor_ranks = module.neighbor_ranks
    return neighbor_ranks(rank, world, ring_open=ring_open)


class Layout:
    """Byte offsets of the pinned region shared by the kernels and the proxy."""

    __slots__ = (
        "recv_off",
        "flag_off",
        "send_off",
        "ctrl_off",
        "total_bytes",
        "flag_stride",
        "slots",
        "pipe_send_off",
        "pipe_recv_off",
        "pipe_flag_off",
        "shard_cap",
        "max_chunks",
        "pipe_bytes",
        "varlen_recv_off",
        "varlen_flag_off",
        "varlen_bytes",
        "varlen_max_chunks",
    )

    def __init__(
        self,
        world_size: int,
        slot_bytes: int,
        pipe_bytes: int = 0,
        varlen_bytes: int = 0,
    ) -> None:
        """Ask the proxy library for the layout of ``world_size`` one-shot slots, a two-shot
        area and a variable-length all-gather area of ``varlen_bytes`` per rank and slot."""
        out = (ctypes.c_uint64 * 17)()
        if (
            load().roce_layout(
                int(world_size),
                int(slot_bytes),
                int(pipe_bytes),
                int(varlen_bytes),
                out,
            )
            != 0
        ):
            raise ValueError(
                f"unsupported RoCE geometry: world_size={world_size} slot_bytes={slot_bytes} "
                f"pipe_bytes={pipe_bytes} varlen_bytes={varlen_bytes} (2..16 ranks, sizes "
                "multiples of 4096, at most 4 GiB of variable-length capacity)"
            )
        (
            self.recv_off,
            self.flag_off,
            self.send_off,
            self.ctrl_off,
            self.total_bytes,
            self.flag_stride,
            self.slots,
            self.pipe_send_off,
            self.pipe_recv_off,
            self.pipe_flag_off,
            self.shard_cap,
            self.max_chunks,
            self.pipe_bytes,
            self.varlen_recv_off,
            self.varlen_flag_off,
            self.varlen_bytes,
            self.varlen_max_chunks,
        ) = (int(v) for v in out)


class Proxy:
    """Owns one RDMA proxy context for one rank."""

    def __init__(
        self,
        *,
        world_size: int,
        rank: int,
        hca_names: tuple[str, ...],
        gid_index: int | Sequence[int],
        region_ptr: int,
        region_bytes: int,
        slot_bytes: int,
        pipe_bytes: int = 0,
        varlen_bytes: int = 0,
        ring: bool = False,
        ring_open: bool = False,
        lanes: int = 1,
        traffic_class: int | None = None,
    ) -> None:
        """Create the proxy context: open the HCAs, register the pinned region, create the queue pairs.

        ``gid_index`` is either a uniform GID index applied to every HCA or a per-HCA sequence
        aligned with ``hca_names``. ``lanes`` (1..``MAX_LANES``) reliable queue pairs connect each
        rail; every rank must use the same count, which ``connect`` checks against every peer's
        blob. ``traffic_class``, when provided, sets the IP DSCP/ECN byte explicitly instead of
        reading environment variables.
        """
        if not 1 <= int(lanes) <= MAX_LANES:
            raise ValueError(f"lanes must be 1..{MAX_LANES}, got {lanes}")
        if isinstance(gid_index, int) and not isinstance(gid_index, bool):
            gid_indices = (int(gid_index),) * len(hca_names)
        elif isinstance(gid_index, Sequence) and not isinstance(
            gid_index, (str, bytes)
        ):
            gid_indices = tuple(int(g) for g in gid_index)
            if len(gid_indices) != len(hca_names):
                raise ValueError(
                    f"gid_index has {len(gid_indices)} entries for {len(hca_names)} HCAs"
                )
        else:
            raise TypeError(
                "gid_index must be an int or a sequence of ints aligned with hca_names"
            )
        self.traffic_class = (
            _traffic_class()
            if traffic_class is None
            else _validate_traffic_class(traffic_class)
        )
        self._lib = load()
        names = (ctypes.c_char_p * len(hca_names))(*[n.encode() for n in hca_names])
        gids = (ctypes.c_int * len(gid_indices))(*gid_indices)
        err = ctypes.create_string_buffer(512)
        self._ctx = self._lib.roce_create_with_gids(
            int(world_size),
            int(rank),
            names,
            len(hca_names),
            gids,
            self.traffic_class,
            int(lanes),
            ctypes.c_void_p(int(region_ptr)),
            int(region_bytes),
            int(slot_bytes),
            int(pipe_bytes),
            int(varlen_bytes),
            err,
            len(err),
        )
        if not self._ctx:
            raise RuntimeError(
                f"RoCE proxy setup failed: {err.value.decode(errors='replace')}"
            )
        self.ring = bool(ring)
        self.ring_open = bool(ring_open)
        enable = (
            self._lib.roce_enable_ring_open if ring_open else self._lib.roce_enable_ring
        )
        if (ring or ring_open) and enable(self._ctx) != 0:
            message = self.error()
            self.close()
            raise RuntimeError(f"RoCE ring setup failed: {message}")
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.hca_names = tuple(hca_names)
        self.gid_indices = gid_indices
        self.lanes = int(lanes)

    def _require_open(self):
        ctx = self._ctx
        if ctx is None:
            raise RuntimeError("RoCE proxy is closed")
        return ctx

    def local_blob(self) -> bytes:
        """Serialized connection record (region address, keys, queue-pair numbers) to send to every peer."""
        ctx = self._require_open()
        n = int(self._lib.roce_blob_bytes())
        buf = ctypes.create_string_buffer(n)
        if self._lib.roce_local_blob(ctx, buf, n) != 0:
            raise RuntimeError(BLOB_STRUCT_ERR)
        return buf.raw

    def connect(self, blobs: list[bytes], routes: list[list[tuple[int, int]]]) -> None:
        """Connect the queue pairs from every rank's ``local_blob``, in rank order.

        ``routes[peer]`` lists, per rail, the ``(local HCA index, peer HCA index)`` link that carries
        it (see ``_routes.plan_routes``); the entry for this rank is ignored.
        """
        ctx = self._require_open()
        n = int(self._lib.roce_blob_bytes())
        if len(blobs) != self.world_size or any(len(b) != n for b in blobs):
            raise RuntimeError(BLOB_STRUCT_ERR)
        if len(routes) != self.world_size:
            raise RuntimeError("RoCE routes must list every rank")
        rails = max(len(r) for r in routes)
        flat = []
        for peer, rail_links in enumerate(routes):
            ring_open = getattr(self, "ring_open", False)
            neighbors = _neighbor_ranks(
                self.rank, self.world_size, ring_open=ring_open
            ) | {self.rank}
            relayed = (
                getattr(self, "ring", False) or ring_open
            ) and peer not in neighbors
            if relayed and rail_links:
                raise RuntimeError("ring routes must leave non-neighbors unconnected")
            if peer != self.rank and not relayed and len(rail_links) != rails:
                raise RuntimeError(
                    f"RoCE routes to rank {peer} have {len(rail_links)} rails, expected {rails}"
                )
            for k in range(rails):
                flat.extend(
                    rail_links[k] if peer != self.rank and not relayed else (0, 0)
                )
        table = (ctypes.c_int32 * len(flat))(*flat)
        joined = b"".join(blobs)
        buf = ctypes.create_string_buffer(joined, len(joined))
        if self._lib.roce_connect(ctx, buf, len(joined), table, rails) != 0:
            raise RuntimeError(f"RoCE queue-pair connect failed: {self.error()}")

    def set_relay(self, plan: list[int]) -> None:
        """Relay two-shot all-gather chunks per ``plan`` (``_routes.relay_plan``); after ``connect``,
        before ``start``.

        ``plan[p]`` is the rank that forwards this rank's chunks to rank ``p`` (-1: sent directly) and
        ``plan[world + s]`` the rank this rank forwards rank ``s``'s chunks to (-1: none).
        """
        ctx = self._require_open()
        table = (ctypes.c_int32 * len(plan))(*(int(v) for v in plan))
        if self._lib.roce_set_relay(ctx, table, len(plan)) != 0:
            raise RuntimeError(f"RoCE all-gather relay setup failed: {self.error()}")

    def start(self) -> None:
        """Start the proxy thread; a restart resumes from the last posted sequence."""
        ctx = self._require_open()
        if self._lib.roce_start(ctx) != 0:
            raise RuntimeError(f"RoCE proxy thread failed to start: {self.error()}")

    def stop(self) -> None:
        """Stop the proxy thread; ``start`` resumes from the last posted op."""
        ctx = self._require_open()
        self._lib.roce_stop(ctx)

    def failed(self) -> bool:
        """True once the proxy thread has stopped on an error."""
        ctx = self._require_open()
        return bool(self._lib.roce_failed(ctx))

    def error(self) -> str:
        """The proxy's last error message, empty when none."""
        ctx = self._require_open()
        raw = self._lib.roce_error(ctx)
        return raw.decode(errors="replace") if raw else ""

    def stats(self) -> dict[str, int | list[int]]:
        """Counters: ops posted, RDMA writes completed, last posted sequence, relayed chunks."""
        ctx = self._require_open()
        return {
            "ops_posted": int(self._lib.roce_stat(ctx, 0)),
            "ring_forwarded": int(self._lib.roce_stat(ctx, 3)),
            "relay": bool(self._lib.roce_stat(ctx, 6)),
            "relay_forwarded": int(self._lib.roce_stat(ctx, 5)),
            "connected_peers": int(self._lib.roce_stat(ctx, 4)),
            "writes_completed": int(self._lib.roce_stat(ctx, 1)),
            "last_seq": int(self._lib.roce_stat(ctx, 2)),
            "writes_completed_per_hca": [
                int(self._lib.roce_hca_stat(ctx, hca, 0))
                for hca in range(len(self.hca_names))
            ],
            "bytes_posted_per_hca": [
                int(self._lib.roce_hca_stat(ctx, hca, 1))
                for hca in range(len(self.hca_names))
            ],
        }

    def close(self) -> None:
        """Stop the thread and release the RDMA resources."""
        ctx, self._ctx = self._ctx, None
        if ctx:
            self._lib.roce_destroy(ctx)

    def __del__(self) -> None:  # pragma: no cover - defensive teardown
        """Release the RDMA resources if ``close`` was never called."""
        with contextlib.suppress(Exception):
            self.close()


__all__ = [
    "ABI_VERSION",
    "BLOB_STRUCT_ERR",
    "MAX_LANES",
    "Layout",
    "Proxy",
    "ProxyBackend",
    "load",
]
