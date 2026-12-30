"""Validated, file-backed CuTe artifacts for preparation peer transfers."""

from __future__ import annotations

import hashlib
import os
import platform
import stat
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path

import _flashinfer_filelock as filelock

from b12x._lib.cache_integrity import (
    _fsync_directory,
    _mkdir_durable,
    atomic_write_bytes,
)

_HEX_CHARS = frozenset("0123456789abcdef")
_CUTE_ARTIFACT_COMPAT_VERSION = "b12x_cute_artifact_compat_v1"
_ELF_MAGIC = b"\x7fELF"
_OBJECT_HEADER_PREFIX_BYTES = 56
_COFF_VALID_MACHINES = frozenset((0x8664, 0xAA64, 0x014C))
# Microsoft PE/COFF ANON_OBJECT_HEADER_BIGOBJ ClassID GUID:
# {D1BAA1C7-BAEE-4ba9-AF20-FAF66AA4DCB8}
_COFF_BIGOBJ_CLASS_ID = (
    b"\xc7\xa1\xba\xd1\xee\xba\xa9\x4b\xaf\x20\xfa\xf6\x6a\xa4\xdc\xb8"
)


def is_valid_cute_key(key: object) -> bool:
    """Return True when ``key`` is a canonical 64-character lowercase SHA-256 hex digest."""
    return (
        isinstance(key, str)
        and len(key) == 64
        and all(char in _HEX_CHARS for char in key)
    )


def _is_valid_coff_prefix(prefix: bytes, total_size: int) -> bool:
    if total_size < 20 or len(prefix) < 20:
        return False
    machine = int.from_bytes(prefix[0:2], "little")
    opt_header_size = int.from_bytes(prefix[16:18], "little")
    if machine in _COFF_VALID_MACHINES and opt_header_size == 0:
        return True
    if total_size >= 56 and len(prefix) >= 28 and prefix[0:4] == b"\x00\x00\xff\xff":
        version = int.from_bytes(prefix[4:6], "little")
        bigobj_machine = int.from_bytes(prefix[6:8], "little")
        return (
            version >= 2
            and bigobj_machine in _COFF_VALID_MACHINES
            and prefix[12:28] == _COFF_BIGOBJ_CLASS_ID
        )
    return False


def _is_linux() -> bool:
    return sys.platform.startswith("linux")


def _is_windows() -> bool:
    return os.name == "nt"


def _is_valid_object_prefix(prefix: bytes, total_size: int) -> bool:
    if total_size <= 0:
        return False
    if _is_linux():
        return total_size >= 16 and len(prefix) >= 4 and prefix[:4] == _ELF_MAGIC
    if _is_windows():
        return _is_valid_coff_prefix(prefix, total_size)
    return len(prefix) > 0


def is_valid_object_bytes(data: object) -> bool:
    """Validate that ``data`` is a non-empty native relocatable object payload."""
    if not isinstance(data, (bytes, bytearray)):
        return False
    return _is_valid_object_prefix(bytes(data[:_OBJECT_HEADER_PREFIX_BYTES]), len(data))


def _resolve_device_ordinal(device: object) -> tuple[bool, int | None]:
    """Resolve a device descriptor to ``(valid, ordinal)`` without probing unrelated GPUs."""
    if device is None:
        return True, None
    if type(device) is int:
        if device < 0:
            return False, None
        return True, device
    if hasattr(device, "ordinal"):
        ordinal = device.ordinal
        if ordinal is None:
            return False, None
        if type(ordinal) is int and ordinal >= 0:
            return True, ordinal
        return False, None
    if hasattr(device, "type") and hasattr(device, "index"):
        if device.type != "cuda":
            return False, None
        index = device.index
        if index is None:
            return True, None
        if type(index) is int and index >= 0:
            return True, index
        return False, None
    raise TypeError(
        f"unsupported device descriptor for CuTe artifact cache: {device!r}"
    )


def cute_artifact_compatibility_key(device: object = None) -> str | None:
    """Return a fail-closed compatibility digest for sharing CuTe ``.o`` artifacts.

    Returns ``None`` when the CuTe disk cache is disabled or the target CUDA
    architecture and effective SM count cannot be determined. Peers may exchange
    ``.o`` files only when their compatibility digests match exactly.
    """
    from b12x._lib.compiler import (
        _cute_compile_disk_cache_enabled,
        _device_arch_key,
        _runtime_toolchain_key,
    )

    if not _cute_compile_disk_cache_enabled():
        return None
    valid, ordinal = _resolve_device_ordinal(device)
    if not valid:
        return None
    device_arch = _device_arch_key(ordinal)
    if device_arch is None:
        return None
    payload = (
        _CUTE_ARTIFACT_COMPAT_VERSION,
        sys.platform,
        platform.machine(),
        device_arch,
        _runtime_toolchain_key(),
    )
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def _collect_record_cute_keys(records: Mapping[object, object], out: set[str]) -> None:
    for record in records.values():
        if not isinstance(record, Mapping):
            continue
        programs = record.get("programs")
        if not isinstance(programs, Iterable) or isinstance(programs, (str, bytes)):
            continue
        for entry in programs:
            if (
                isinstance(entry, (tuple, list))
                and len(entry) == 2
                and entry[0] == "cute"
                and is_valid_cute_key(entry[1])
            ):
                out.add(entry[1])


def extract_cute_program_keys(source: object) -> tuple[str, ...]:
    """Extract sorted unique valid 64-hex CuTe cache keys from preparation artifacts.

    Accepts ``SelectionCache`` record mappings, ``TuningRequirement`` or
    ``TuningCacheRequirement`` objects, iterables of those objects, or raw keys.
    """
    keys: set[str] = set()
    if source is None:
        return ()
    if isinstance(source, str):
        return (source,) if is_valid_cute_key(source) else ()
    if isinstance(source, Mapping):
        _collect_record_cute_keys(source, keys)
        return tuple(sorted(keys))
    if hasattr(source, "cute_programs") or hasattr(source, "records"):
        items: Iterable[object] = (source,)
    elif isinstance(source, Iterable) and not isinstance(source, (bytes, bytearray)):
        items = source
    else:
        return ()

    for item in items:
        if isinstance(item, str):
            if is_valid_cute_key(item):
                keys.add(item)
        elif isinstance(item, Mapping):
            _collect_record_cute_keys(item, keys)
        elif hasattr(item, "cute_programs"):
            programs = getattr(item, "cute_programs", ())
            if isinstance(programs, Iterable) and not isinstance(
                programs, (str, bytes, bytearray)
            ):
                for key in programs:
                    if is_valid_cute_key(key):
                        keys.add(key)
        elif hasattr(item, "records"):
            records = getattr(item, "records", None)
            if isinstance(records, Mapping):
                _collect_record_cute_keys(records, keys)
    return tuple(sorted(keys))


def _ensure_parent_dir(directory: Path) -> None:
    if _is_windows():
        directory.mkdir(parents=True, exist_ok=True)
    else:
        _mkdir_durable(directory)


class CuTeArtifactCache:
    """Single-file atomic ``.o`` cache interface aligned with ``b12x._lib.compiler``."""

    def __init__(self, root: Path | None = None):
        if root is None:
            from b12x._lib.compiler import _cute_compile_cache_dir

            root = _cute_compile_cache_dir()
        self.root = Path(root)

    def path(self, key: str, suffix: str = ".o") -> Path:
        if not is_valid_cute_key(key) or suffix not in (".o", ".lock"):
            raise ValueError("invalid CuTe artifact path")
        return self.root / key[:2] / (key + suffix)

    def size(self, key: str) -> int | None:
        """Return byte size of a valid cached ``.o`` object, or ``None`` if absent or corrupt."""
        if not is_valid_cute_key(key):
            return None
        object_path = self.path(key, ".o")
        try:
            with object_path.open("rb") as stream:
                stat_result = os.fstat(stream.fileno())
                if not stat.S_ISREG(stat_result.st_mode) or stat_result.st_size <= 0:
                    return None
                prefix = stream.read(_OBJECT_HEADER_PREFIX_BYTES)
        except OSError:
            return None
        if not _is_valid_object_prefix(prefix, int(stat_result.st_size)):
            return None
        return int(stat_result.st_size)

    def has(self, key: str) -> bool:
        return self.size(key) is not None

    def read(self, key: str) -> bytes | None:
        """Read and validate a cached ``.o`` object for peer transfer."""
        if not is_valid_cute_key(key):
            return None
        object_path = self.path(key, ".o")
        try:
            data = object_path.read_bytes()
        except OSError:
            return None
        if not is_valid_object_bytes(data):
            return None
        return data

    def _publish_locked(
        self,
        key: str,
        data: bytes,
        expected_sha256: str | None,
        commit: Callable[[Path], None],
    ) -> bool:
        if not is_valid_cute_key(key) or not is_valid_object_bytes(data):
            return False
        payload = bytes(data)
        if expected_sha256 is not None:
            if (
                not isinstance(expected_sha256, str)
                or hashlib.sha256(payload).hexdigest() != expected_sha256
            ):
                return False
        object_path = self.path(key, ".o")
        lock_path = self.path(key, ".lock")
        _ensure_parent_dir(object_path.parent)
        with lock_path.open("a") as lock:
            try:
                filelock.lock(lock.fileno(), blocking=False)
            except BlockingIOError:
                return self.has(key)
            try:
                if self.has(key):
                    return True
                commit(object_path)
                return True
            finally:
                filelock.unlock(lock.fileno())

    def publish_bytes(
        self,
        key: str,
        data: bytes,
        *,
        expected_sha256: str | None = None,
    ) -> bool:
        """Durably publish validated ``.o`` bytes without waiting on an active compiler."""
        if not isinstance(data, (bytes, bytearray)):
            return False
        payload = bytes(data)
        return self._publish_locked(
            key,
            payload,
            expected_sha256,
            lambda object_path: atomic_write_bytes(object_path, payload),
        )

    @contextmanager
    def stage(self, key: str):
        directory = self.path(key, ".o").parent
        _ensure_parent_dir(directory)
        with tempfile.TemporaryDirectory(dir=directory, prefix=".peer-") as temporary:
            yield Path(temporary)

    def publish(
        self,
        key: str,
        staged: Path,
        *,
        expected_sha256: str | None = None,
    ) -> bool:
        """Publish a staged ``.o`` file without waiting for an active local compiler."""
        if not is_valid_cute_key(key):
            return False
        staged_path = Path(staged) / (key + ".o")
        try:
            data = staged_path.read_bytes()
        except OSError:
            return False

        def commit(object_path: Path) -> None:
            mode = "r+b" if _is_windows() else "rb"
            with staged_path.open(mode) as stream:
                os.fsync(stream.fileno())
            os.replace(staged_path, object_path)
            _fsync_directory(object_path.parent)

        return self._publish_locked(key, data, expected_sha256, commit)
