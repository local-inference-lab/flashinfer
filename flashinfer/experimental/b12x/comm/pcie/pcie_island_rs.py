"""TP16 BF16 island all-reduce with prepared SM and copy-engine transports."""

from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from typing import Optional, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from b12x._lib.utils.device import get_visible_sm_count
from b12x.preparation.types import Plan, require_prepared

from ._island_rs_cute import (
    GROUP_TIMING_FIELDS,
    HEADER_BYTES,
    MAX_BLOCKS,
    island_rs_peers,
)
from ._island_slab_layout import (
    ISLAND_SIZE as _ISLAND_SIZE,
    ISLAND_SLAB_ALIGNMENT as _ALIGNMENT,
    align_up as _align_up,
    island_env_flag,
    island_slab_layout_for_max_elements,
)
from ._cuda_ipc import CudaRTLibrary, cuda_runtime_device
from .pcie_oneshot import (
    PCIeOneshotAllReduce,
    _coordinated_close_channels,
    _finish_collective_runtime_setup,
    _normalize_device,
    _raise_local_cleanup_errors,
    _run_collective_preallocation_setup,
)


SUPPORTED_WORLD_SIZES = (16,)
SUPPORTED_BLOCKS = (1, 2, 4, 8, 16, 32, 64)


def _validate_output_overlap(inp, out):
    # Exact alias keeps each CTA's writes within its consumed input slice.
    # Shifted overlap can overwrite another CTA's inputs before it reads them.
    if (
        out is not None
        and inp.device == out.device
        and inp.data_ptr() != out.data_ptr()
        and inp.data_ptr() < out.data_ptr() + out.nbytes
        and out.data_ptr() < inp.data_ptr() + inp.nbytes
    ):
        raise ValueError(
            "island reduce-scatter permits exact in-place output or disjoint storage, not partial overlap"
        )


def _validate_disjoint_output(inp, out):
    if (
        out is not None
        and inp.device == out.device
        and inp.data_ptr() < out.data_ptr() + out.nbytes
        and out.data_ptr() < inp.data_ptr() + inp.nbytes
    ):
        raise ValueError("island collective requires disjoint input and output storage")


def _threads_from_env() -> int:
    # Default CUDA thread count for the TP16 equal-quarter launch.
    raw = os.getenv("B12X_PCIE_ISLAND_RS_THREADS", "512")
    threads = int(raw)
    if not 32 <= threads <= 1024 or threads % 32:
        raise ValueError(
            "B12X_PCIE_ISLAND_RS_THREADS must be a multiple of 32 in [32, 1024]"
        )
    return threads


def _wait_nanosleep_cycles_from_env() -> int:
    cycles = int(os.getenv("B12X_PCIE_ISLAND_RS_NANOSLEEP_CYCLES", "24"))
    if not 0 <= cycles <= 1024:
        raise ValueError("B12X_PCIE_ISLAND_RS_NANOSLEEP_CYCLES must be in [0, 1024]")
    return cycles


def _pick_blocks(elements: int) -> int:
    """Return the default launch geometry for a BF16 element count."""

    if elements <= 4096:
        return 8
    return 16


# Route every aligned multiple of 128 BF16 elements (including 1x3584 and 1x7168)
# through equal-quarter ownership so PCIe RO=1 all-push and fused V4 kernels apply.
CROSSOVER_ELEMENTS = 0
PREFERRED_ALIGNMENT_ELEMENTS = 128


class PCIeIslandRSAllReduce:
    """Equal-quarter BF16 TP16 all-reduce with no leader hotspot.

    Every rank owns one quarter of the vector and reaches six peers: the three
    other lanes of its four-GPU island, and the same lane in the three other
    islands. Peer degree is bounded at six, and no rank carries the whole
    vector on behalf of the others.
    """

    _ipc_imports_closed = False
    _ipc_exports_freed = False
    _coordinated_close_complete = False
    _close_collective_failed = False
    _closed = False

    def __init__(
        self,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_elements: int,
        blocks: Optional[int] = None,
        ipc: object = None,
    ) -> None:
        """Allocate an ordered channel with a fixed physical CUDA grid.

        Automatic grids use at most 64 CTAs and fit one CTA per SM on every
        participating device; preparation tunes their active participation.
        Explicit ``blocks`` retains full participation unless the prepared
        call also declares ``active_blocks``. ``ipc`` supplies the shared slab
        allocator used by the hierarchical runtime.
        """
        self._slab_ptrs: tuple[int, ...] = ()
        self._local_ptr = 0
        self._remote_ptrs: list[int] = []
        self._closed_remote_indices: set[int] = set()
        self._ipc_imports_closed = True
        self._ipc_exports_freed = True
        self._coordinated_close_complete = True
        self._close_collective_failed = False
        self._closed = True
        self._group_timing_records = None
        self._packet_transport = None
        self.group = exchange_group
        self.rank = dist.get_rank(group=exchange_group)
        self.world_size = dist.get_world_size(group=exchange_group)
        self.device = _normalize_device(device)
        if self.world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"island reduce-scatter requires TP16, got TP{self.world_size}"
            )
        if self.device.type != "cuda":
            raise ValueError("island reduce-scatter requires a CUDA device")
        if blocks is not None and blocks not in SUPPORTED_BLOCKS:
            raise ValueError(f"blocks must be one of {SUPPORTED_BLOCKS}")
        if max_elements <= 0 or max_elements % 2:
            raise ValueError("max_elements must be a positive even count")

        self.max_elements = int(max_elements)
        self.blocks_override = blocks is not None
        sms = _run_collective_preallocation_setup(
            owner="PCIe island reduce-scatter capability query",
            exchange_group=self.group,
            setup=lambda: int(get_visible_sm_count(self.device)),
        )
        limits = [None] * self.world_size
        dist.all_gather_object(limits, (sms, blocks), group=self.group)
        if len({requested for _, requested in limits}) != 1:
            raise ValueError("island ranks must request the same physical grid")
        resident_limit = min(int(sms) for sms, _ in limits)
        automatic = min(MAX_BLOCKS, 1 << (resident_limit.bit_length() - 1))
        self.blocks = automatic if blocks is None else int(blocks)
        if self.blocks > resident_limit:
            raise ValueError(
                "island physical grid must fit one CTA per SM on every rank"
            )
        self.threads = _threads_from_env()
        self.threads_override = "B12X_PCIE_ISLAND_RS_THREADS" in os.environ
        self.wait_nanosleep_cycles = _wait_nanosleep_cycles_from_env()
        self.ro_allreduce_enabled = island_env_flag(
            "B12X_PCIE_ISLAND_RO_ALLREDUCE", default=False
        )
        self.ro_fused_enabled = island_env_flag(
            "B12X_PCIE_ISLAND_RO_FUSED", default=False
        )
        self.a2a_bulk_enabled = island_env_flag(
            "B12X_PCIE_ISLAND_A2A_BULK", default=False
        )
        self.default_sm_budget = min(int(self.blocks), int(sms))

        # Quarter stride in BF16x2 words. Every transient region has two slots
        # selected by the device generation so a rank cannot overwrite data a
        # slower peer is still consuming from the preceding invocation.
        layout = island_slab_layout_for_max_elements(self.max_elements)
        self.quarter_capacity = layout.quarter_capacity
        self.stage_offset = layout.stage_offset
        self.part_offset = layout.part_offset
        self.final_offset = layout.final_offset
        self.copy_base = layout.copy_base
        self.a2a_off_in_copy = layout.a2a_off_in_copy
        self.ro_offset = layout.ro_offset
        self.ro_slot_bytes = layout.ro_slot_bytes
        self.ws_offset = layout.ws_offset
        self.ws_slot_bytes = layout.ws_slot_bytes
        self.slab_bytes = layout.slab_bytes

        self._ipc = CudaRTLibrary() if ipc is None else ipc
        self._mapped_peers = island_rs_peers(self.rank, self.world_size)

        with self._cuda_runtime_device():
            shared = PCIeOneshotAllReduce._allocate_shared_buffer(
                exchange_group,
                self.slab_bytes,
                zero_fill=True,
                ipc=self._ipc,
                peer_ranks=self._mapped_peers,
            )
            self._local_ptr = shared.local_ptr
            self._remote_ptrs = list(shared.remote_ptrs)
            self._slab_ptrs = shared.peer_ptrs

            # The native launcher is resolved and retained by the prepared plan;
            # construction allocates only the actual communicator-owned slabs.
            init_error: BaseException | None = None

            def detach_shared_ownership() -> None:
                self._slab_ptrs = ()
                self._remote_ptrs.clear()
                self._local_ptr = 0

            _finish_collective_runtime_setup(
                owner="PCIe island reduce-scatter",
                exchange_group=exchange_group,
                ipc=self._ipc,
                shared=shared,
                local_error=init_error,
                detach_shared_ownership=detach_shared_ownership,
            )
            self._closed_remote_indices = set()
            self._ipc_imports_closed = False
            self._ipc_exports_freed = False
            self._coordinated_close_complete = False
            self._close_collective_failed = False
            self._closed = False

    @property
    def mapped_peer_count(self) -> int:
        closed = getattr(self, "_closed_remote_indices", ())
        return sum(1 for index in range(len(self._remote_ptrs)) if index not in closed)

    def _cuda_runtime_device(self):
        ipc = getattr(self, "_ipc", None)
        if ipc is None or not hasattr(ipc, "cudaSetDevice"):
            return nullcontext()
        return cuda_runtime_device(self.device, ipc)

    @property
    def mapped_peers(self) -> tuple[int, ...]:
        """Group ranks whose CUDA IPC allocations are mapped by this rank."""

        return self._mapped_peers

    def should_allreduce(self, inp: torch.Tensor) -> bool:
        return (
            not self._closed
            and inp.device == self.device
            and inp.dtype == torch.bfloat16
            and inp.is_contiguous()
            and 0 < inp.numel() <= self.max_elements
            and inp.numel() % 2 == 0
            and inp.data_ptr() % 4 == 0
        )

    def should_reduce_scatter(self, inp: torch.Tensor) -> bool:
        if not self.should_allreduce(inp) or inp.ndim < 1:
            return False
        if (
            inp.shape[0] % self.world_size != 0
            or inp.numel() % (self.world_size * 2) != 0
        ):
            return False
        shard_pairs = inp.numel() // (2 * self.world_size)
        return shard_pairs <= self.quarter_capacity // 4

    def should_all_gather(self, inp: torch.Tensor) -> bool:
        if (
            self._closed
            or inp.device != self.device
            or inp.dtype != torch.bfloat16
            or not inp.is_contiguous()
            or inp.ndim < 1
            or inp.numel() <= 0
            or inp.numel() % 2 != 0
            or inp.data_ptr() % 4 != 0
        ):
            return False
        total_elems = inp.numel() * self.world_size
        shard_pairs = inp.numel() // 2
        return (
            total_elems <= self.max_elements
            and shard_pairs <= self.quarter_capacity // 4
        )

    def should_row_to_col_all_to_all(self, inp: torch.Tensor) -> bool:
        if (
            self._closed
            or inp.device != self.device
            or inp.dtype != torch.bfloat16
            or not inp.is_contiguous()
            or inp.ndim != 2
            or inp.shape[0] <= 0
            or inp.shape[1] <= 0
            or inp.shape[1] % (self.world_size * 2) != 0
            or inp.data_ptr() % 4 != 0
        ):
            return False
        return inp.numel() * 2 <= 2 * self.quarter_capacity * 4

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
        blocks: Optional[int] = None,
        active_blocks: Optional[int] = None,
        stream: object = None,
        channel_id: Optional[str] = None,
    ) -> torch.Tensor:
        del channel_id
        state = require_prepared(plan, "comm.pcie", self.device)
        state.require_runtime(self)
        if not self.should_allreduce(inp):
            raise ValueError(
                "input does not satisfy island reduce-scatter requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if tuple(inp.shape) != tuple(state.query.call["inp"]["shape"]):
            raise ValueError("input shape differs from the prepared island plan")
        if out is None:
            out = torch.empty_like(inp)
        if (
            out.dtype != inp.dtype
            or out.device != inp.device
            or out.shape != inp.shape
            or not out.is_contiguous()
            or out.data_ptr() % 4 != 0
        ):
            raise ValueError("output must match input and be 4-byte aligned")
        _validate_output_overlap(inp, out)
        selected = int(state.query.call["blocks"])
        if blocks is not None and int(blocks) != selected:
            raise ValueError("blocks differs from the prepared island plan")
        if selected not in SUPPORTED_BLOCKS or selected > MAX_BLOCKS:
            raise ValueError(f"blocks must be one of {SUPPORTED_BLOCKS}")
        participating = int(state.query.call["active_blocks"])
        if active_blocks is not None and int(active_blocks) != participating:
            raise ValueError("active_blocks differs from the prepared island plan")
        return self._run_prepared(
            state.launcher(), inp, out, selected, stream, active_blocks=participating
        )

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
        stream: object = None,
        channel_id: Optional[str] = None,
    ) -> torch.Tensor:
        del channel_id
        state = require_prepared(plan, "comm.pcie", self.device)
        state.require_runtime(self)
        if state.query.surface != "PCIeIslandRSAllReduce.reduce_scatter":
            raise ValueError("plan is not prepared for island reduce_scatter")
        if not self.should_reduce_scatter(inp):
            raise ValueError(
                "input does not satisfy island reduce_scatter requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if tuple(inp.shape) != tuple(state.query.call["inp"]["shape"]):
            raise ValueError("input shape differs from the prepared island plan")
        expected_shape = (inp.shape[0] // self.world_size, *inp.shape[1:])
        if out is None:
            out = torch.empty(expected_shape, dtype=inp.dtype, device=inp.device)
        if (
            out.dtype != inp.dtype
            or out.device != inp.device
            or tuple(out.shape) != expected_shape
            or not out.is_contiguous()
            or out.data_ptr() % 4 != 0
        ):
            raise ValueError(
                "reduce_scatter output must match shard shape and be 4-byte aligned"
            )
        _validate_disjoint_output(inp, out)
        return self._run_prepared(
            state.launcher(),
            inp,
            out,
            int(state.query.call["blocks"]),
            stream,
            active_blocks=int(state.query.call["active_blocks"]),
        )

    def all_gather(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
        stream: object = None,
        channel_id: Optional[str] = None,
    ) -> torch.Tensor:
        del channel_id
        state = require_prepared(plan, "comm.pcie", self.device)
        state.require_runtime(self)
        if state.query.surface != "PCIeIslandRSAllReduce.all_gather":
            raise ValueError("plan is not prepared for island all_gather")
        if not self.should_all_gather(inp):
            raise ValueError(
                "input does not satisfy island all_gather requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if tuple(inp.shape) != tuple(state.query.call["inp"]["shape"]):
            raise ValueError("input shape differs from the prepared island plan")
        expected_shape = (self.world_size, *inp.shape)
        if out is None:
            out = torch.empty(expected_shape, dtype=inp.dtype, device=inp.device)
        if (
            out.dtype != inp.dtype
            or out.device != inp.device
            or tuple(out.shape) != expected_shape
            or not out.is_contiguous()
            or out.data_ptr() % 4 != 0
        ):
            raise ValueError(
                "all_gather output must match [world, *shard] and be 4-byte aligned"
            )
        _validate_disjoint_output(inp, out)
        return self._run_prepared(
            state.launcher(),
            inp,
            out,
            int(state.query.call["blocks"]),
            stream,
            active_blocks=int(state.query.call["active_blocks"]),
        )

    def row_to_col_all_to_all(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan,
        out: Optional[torch.Tensor] = None,
        stream: object = None,
        channel_id: Optional[str] = None,
    ) -> torch.Tensor:
        del channel_id
        state = require_prepared(plan, "comm.pcie", self.device)
        state.require_runtime(self)
        if state.query.surface != "PCIeIslandRSAllReduce.row_to_col_all_to_all":
            raise ValueError("plan is not prepared for island row_to_col_all_to_all")
        if not self.should_row_to_col_all_to_all(inp):
            raise ValueError(
                "input does not satisfy island row_to_col_all_to_all requirements "
                f"(shape={tuple(inp.shape)}, dtype={inp.dtype})"
            )
        if tuple(inp.shape) != tuple(state.query.call["inp"]["shape"]):
            raise ValueError("input shape differs from the prepared island plan")
        st, full_c = inp.shape
        c = full_c // self.world_size
        expected_shape = (st * self.world_size, c)
        if out is None:
            out = torch.empty(expected_shape, dtype=inp.dtype, device=inp.device)
        if (
            out.dtype != inp.dtype
            or out.device != inp.device
            or tuple(out.shape) != expected_shape
            or not out.is_contiguous()
            or out.data_ptr() % 4 != 0
        ):
            raise ValueError(
                "row_to_col_all_to_all output must match [world * st, c] and be 4-byte aligned"
            )
        _validate_disjoint_output(inp, out)
        return self._run_prepared_a2a(
            state.launcher(),
            inp,
            out,
            st,
            c,
            int(state.query.call["blocks"]),
            stream,
            active_blocks=int(state.query.call["active_blocks"]),
        )

    def _run_prepared_a2a(
        self, launcher, inp, out, st, c, blocks, stream, *, active_blocks=None
    ):
        a2a_kwargs = (
            {"a2a_off": self.a2a_off_in_copy}
            if getattr(launcher, "_accepts_a2a_off", False) is True
            and hasattr(self, "a2a_off_in_copy")
            else {}
        )
        with torch.cuda.device(self.device):
            launcher(
                self._slab_ptrs,
                inp.data_ptr(),
                out.data_ptr(),
                self.stage_offset,
                self.part_offset,
                self.final_offset,
                self.quarter_capacity,
                st,
                c,
                blocks,
                stream,
                active_blocks=active_blocks,
                **a2a_kwargs,
            )
        return out

    def packet_transport(self):
        from ._island_copy import PacketTransport

        if self._packet_transport is None:
            self._packet_transport = PacketTransport(self.device, self._ipc)
        return self._packet_transport

    def _run_prepared(self, launcher, inp, out, blocks, stream, *, active_blocks=None):
        """Invoke an already-prepared native launcher after caller validation."""
        records = self._group_timing_records
        inp_ptr = int(inp.data_ptr())
        out_ptr = int(out.data_ptr())
        if getattr(launcher, "_is_island_ro_allreduce", False) is True:
            if records is not None:
                raise ValueError(
                    "IslandRO all_reduce does not support bind_group_timing; "
                    "disable B12X_PCIE_ISLAND_RO_ALLREDUCE or clear group timing "
                    "uniformly across all ranks to avoid wire-protocol mismatch"
                )
            # Collective invariant: all 16 ranks must provide uniformly aligned
            # (all 16B-aligned or all non-16B-aligned) operands so every rank
            # executes the same wire protocol (IslandRO vs IslandRS fallback).
            if (inp_ptr | out_ptr) % 16 == 0:
                with torch.cuda.device(self.device):
                    launcher(
                        self._slab_ptrs,
                        inp_ptr,
                        out_ptr,
                        self.ro_offset,
                        self.ro_slot_bytes,
                        inp.numel(),
                        stream=stream,
                        active_blocks=blocks
                        if active_blocks is None
                        else active_blocks,
                    )
                return out
            launcher = launcher._island_rs_fallback
        ws_kwargs = (
            {"ws_offset": self.ws_offset, "ws_slot_bytes": self.ws_slot_bytes}
            if getattr(launcher, "_accepts_ws_region", False) is True
            and hasattr(self, "ws_offset")
            and hasattr(self, "ws_slot_bytes")
            else {}
        )
        with torch.cuda.device(self.device):
            launcher(
                self._slab_ptrs,
                inp_ptr,
                out_ptr,
                self.stage_offset,
                self.part_offset,
                self.final_offset,
                self.quarter_capacity,
                inp.numel(),
                blocks,
                stream,
                active_blocks=active_blocks,
                timing_address=0 if records is None else records.data_ptr(),
                timing_calls=0 if records is None else records.shape[0],
                timing_blocks=0 if records is None else records.shape[1],
                timing_slices=0 if records is None else records.shape[3],
                **ws_kwargs,
            )
        return out

    def bind_group_timing(self, records: torch.Tensor) -> None:
        """Retain caller-owned diagnostic records shaped as calls, CTAs, groups, slices, fields."""
        if (
            records.device != self.device
            or records.dtype != torch.int64
            or not records.is_contiguous()
            or records.ndim != 5
            or records.shape[2] != 4
            or records.shape[4] != len(GROUP_TIMING_FIELDS)
            or not 1 <= records.shape[0] <= 0x7FFFFFFF
            or not 1 <= records.shape[1] <= self.blocks
            or not 1 <= records.shape[3] <= 0x7FFFFFFF
        ):
            raise ValueError(
                "group timing records require contiguous device int64 storage with shape [calls, CTAs, 4, slices, 16]"
            )
        self._group_timing_records = records

    def prepare_channels(self, channel_ids: Sequence[str]) -> None:
        """Accept owner names for the single ordered collective channel."""

        del channel_ids

    def for_stream(
        self,
        stream: object = None,
        *,
        channel_id: Optional[str] = None,
    ) -> "PCIeIslandRSAllReduce":
        # Binding is validated at launch through the explicit stream argument.
        # Owner names are accepted because this runtime has one serialized
        # channel rather than per-owner storage.
        del channel_id
        if stream is not None and not hasattr(stream, "cuda_stream"):
            int(stream)
        return self

    @contextmanager
    def capture(
        self,
        stream: object = None,
        *,
        channel_id: Optional[str] = None,
    ):
        self.for_stream(stream, channel_id=channel_id)
        if stream is None:
            yield self
        else:
            torch_stream = (
                stream
                if hasattr(stream, "cuda_stream")
                else torch.cuda.ExternalStream(int(stream), device=self.device)
            )
            with torch.cuda.stream(torch_stream):
                yield self

    def register_graph_buffers(self) -> None:
        return None

    def _closed_import_indices(self) -> set[int]:
        closed = getattr(self, "_closed_remote_indices", None)
        if closed is None:
            closed = set()
            self._closed_remote_indices = closed
        return closed

    def _close_ipc_imports_strict(self) -> None:
        if self._ipc_imports_closed:
            return
        self._closed = True
        self._slab_ptrs = ()
        self._group_timing_records = None
        failures: list[tuple[str, Exception]] = []
        closed = self._closed_import_indices()
        has_open_imports = any(
            index not in closed for index in range(len(self._remote_ptrs))
        )
        if has_open_imports:
            try:
                with self._cuda_runtime_device():
                    for index, ptr in enumerate(self._remote_ptrs):
                        if index in closed:
                            continue
                        try:
                            self._ipc.cudaIpcCloseMemHandle(ptr)
                        except Exception as exc:
                            failures.append((f"CUDA IPC import {ptr}", exc))
                        else:
                            closed.add(index)
                    if not failures and len(closed) >= len(self._remote_ptrs):
                        self._remote_ptrs.clear()
                        closed.clear()
                        self._ipc_imports_closed = True
            except Exception as exc:
                failures.append((f"CUDA device {self.device}", exc))
        else:
            self._remote_ptrs.clear()
            closed.clear()
            self._ipc_imports_closed = True
        if failures:
            _raise_local_cleanup_errors(
                "PCIe island reduce-scatter", "IPC import close", failures
            )

    def _free_ipc_exports_strict(self) -> None:
        if self._ipc_exports_freed:
            return
        self._close_ipc_imports_strict()
        failures: list[tuple[str, Exception]] = []
        if self._local_ptr:
            try:
                with self._cuda_runtime_device():
                    try:
                        self._ipc.cudaFree(self._local_ptr)
                    except Exception as exc:
                        failures.append((f"CUDA IPC export {self._local_ptr}", exc))
                    else:
                        self._local_ptr = 0
                        self._ipc_exports_freed = True
            except Exception as exc:
                failures.append((f"CUDA device {self.device}", exc))
        else:
            self._ipc_exports_freed = True
        if failures:
            _raise_local_cleanup_errors(
                "PCIe island reduce-scatter", "IPC export free", failures
            )

    def _close_packet_transport(self) -> None:
        transport = getattr(self, "_packet_transport", None)
        if transport is None:
            return
        transport.close()
        self._packet_transport = None

    def close(self) -> None:
        if getattr(self, "_coordinated_close_complete", False):
            self._close_packet_transport()
            return
        if getattr(self, "_close_collective_failed", False):
            return
        sync_ok = False
        primary: BaseException | None = None
        try:
            # Drain on-device work before entering the collective protocol so
            # _packet_transport teardown is strictly gated on a confirmed drain
            # and pre-barrier sync failures remain retryable without poisoning
            # _close_collective_failed.
            if self.device.type == "cuda":
                with self._cuda_runtime_device():
                    torch.cuda.synchronize(self.device)
            sync_ok = True
            self._group_timing_records = None
            try:
                _coordinated_close_channels(
                    (self,),
                    exchange_group=self.group,
                    device=self.device,
                )
            except BaseException as exc:
                if not (
                    isinstance(exc, RuntimeError)
                    and str(exc).startswith("coordinated PCIe close failed during ")
                ):
                    self._closed = True
                    self._close_collective_failed = True
                raise
        except BaseException as exc:
            primary = exc
            raise
        finally:
            if sync_ok:
                try:
                    self._close_packet_transport()
                except BaseException as transport_exc:
                    if primary is not None:
                        primary.add_note(
                            f"packet transport close failed: {transport_exc!r}"
                        )
                    else:
                        raise

    def __enter__(self) -> "PCIeIslandRSAllReduce":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def __del__(self) -> None:
        # Never enter distributed barriers from asymmetric interpreter
        # teardown. Explicit/context-manager close owns coordinated release.
        return None


__all__ = [
    "CROSSOVER_ELEMENTS",
    "PCIeIslandRSAllReduce",
    "PREFERRED_ALIGNMENT_ELEMENTS",
    "SUPPORTED_WORLD_SIZES",
]
