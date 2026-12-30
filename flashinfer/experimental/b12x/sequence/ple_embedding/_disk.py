"""PLE hashing/decoding over shared batch-bounded io_uring row storage."""

from __future__ import annotations

from contextlib import suppress
import sys
from typing import TYPE_CHECKING

import torch

from .._shared.disk_table import DiskRowCache

if TYPE_CHECKING:
    from ._contracts import Binding, TableLayout


class DiskTable:
    """Own PLE file sources and decode a compact batch cache outside graphs."""

    def __init__(
        self, layout: TableLayout, shard_rows: int, *, queue_depth: int = 64
    ) -> None:
        from ._contracts import TableLayout

        if not isinstance(layout, TableLayout):
            raise TypeError("layout must be TableLayout")
        if layout.caps.table_memory != "io_uring":
            raise ValueError("DiskTable requires table_memory='io_uring'")
        self.layout = layout
        self._closed = True
        self._teardown_complete = True
        self._cache: DiskRowCache | None = None
        self.weight: torch.Tensor | None = None
        self.weight_host: torch.Tensor | None = None
        self.weight_scale: torch.Tensor | None = None
        self.weight_scale_host: torch.Tensor | None = None
        cache = DiskRowCache(
            device=layout.caps.device,
            max_lookups=layout.caps.max_tokens * layout.head_count,
            table_rows=layout.padded_vocab_size,
            shard_start=layout.shard_start,
            shard_end=layout.shard_end,
            shard_rows=shard_rows,
            weight_row_bytes=layout.weight_shape[1] * layout.weight_dtype.itemsize,
            scale_row_bytes=(
                layout.head_dim // 16
                if layout.caps.quant_mode == "nvfp4_group16"
                else 0
            ),
            queue_depth=queue_depth,
        )
        try:
            self.weight = cache.weight.view(layout.weight_dtype)
            self.weight_host = (
                cache.weight_host.view(layout.weight_dtype)
                if cache.weight_host is not None
                else None
            )
            self.weight_scale = (
                cache.scale.view(torch.float8_e4m3fn)
                if cache.scale is not None
                else None
            )
            self.weight_scale_host = (
                cache.scale_host.view(torch.float8_e4m3fn)
                if cache.scale_host is not None
                else None
            )
        except BaseException as exc:
            try:
                cache.close()
            except Exception as cleanup_exc:
                exc.add_note(f"rollback close failed: {cleanup_exc!r}")
            self.weight = None
            self.weight_host = None
            self.weight_scale = None
            self.weight_scale_host = None
            raise
        self._cache = cache
        self._closed = False
        self._teardown_complete = False

    def _require_cache(self) -> DiskRowCache:
        cache = getattr(self, "_cache", None)
        if getattr(self, "_closed", True) or cache is None:
            raise RuntimeError("disk PLE table is closed")
        return cache

    def close(self) -> None:
        if getattr(self, "_teardown_complete", getattr(self, "_closed", True)):
            return
        cache = getattr(self, "_cache", None)
        lock = getattr(cache, "_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            if getattr(self, "_teardown_complete", getattr(self, "_closed", True)):
                return
            if (
                cache is not None
                and getattr(cache, "_transaction_thread", None) is not None
            ):
                raise RuntimeError("cannot close a disk row cache during a transaction")
            self._closed = True
            if cache is not None:
                try:
                    cache.close()
                except BaseException:
                    if getattr(cache, "weight", None) is None:
                        self.weight = None
                        self.weight_host = None
                    if getattr(cache, "scale", None) is None:
                        self.weight_scale = None
                        self.weight_scale_host = None
                    raise
            self.weight = None
            self.weight_host = None
            self.weight_scale = None
            self.weight_scale_host = None
            self._cache = None
            self._teardown_complete = True
        finally:
            if lock is not None:
                lock.release()

    def __enter__(self) -> DiskTable:
        self._require_cache()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.close()
        return False

    def __del__(self) -> None:
        if (
            getattr(self, "_teardown_complete", getattr(self, "_closed", True))
            or sys is None
            or sys.is_finalizing()
        ):
            return
        with suppress(Exception):
            self.close()

    def add_shard(
        self, shard_index: int, path: str, offset: int, *, scale: bool = False
    ) -> None:
        cache = self._require_cache()
        cache.add_shard(shard_index, path, offset, scale=scale)

    def _require_complete(self) -> None:
        cache = self._require_cache()
        cache.require_complete()

    def _freeze(self) -> None:
        cache = self._require_cache()
        cache.freeze()

    def stats(self) -> dict[str, int | float]:
        cache = self._require_cache()
        return cache.stats()

    def _run(self, binding: Binding, *, state, token_count: int) -> None:
        cache = self._require_cache()
        layout = self.layout
        with cache.transaction():
            state.hash_state.run(binding._hash_binding, token_count=token_count)
            cache.read_rows(binding._ids, token_count * layout.head_count)
            if token_count:
                weight_scale = (
                    self.weight_scale if cache.scale_row_bytes else binding.weight_scale
                )
                state.run_lookup(
                    self.weight,
                    weight_scale,
                    binding.weight_scale_2,
                    binding._ids,
                    binding.num_tokens,
                    binding.out,
                    token_count=token_count,
                )
