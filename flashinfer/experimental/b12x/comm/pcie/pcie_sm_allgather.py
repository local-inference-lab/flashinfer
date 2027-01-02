"""SM-P2P PCIe ``all_gather_to_dst`` runtime (zero ``cudaMemcpyAsync`` / zero ``Node::Copy``).

Provides a drop-in ``all_gather_to_dst(src, *, plan=None, out=None)`` transport
for callers (such as Decode Context Parallelism active-KV reconstruction running
alongside asynchronous host-to-device memory transfers) that cannot emit
``Node::Copy(Memory::Peer)`` edges on the CUDA copy engine.

All peer data movement uses CuTe DSL SM posted 128-bit PCIe stores and
``block_pair_barrier`` system-scope release/acquire fences over a single
symmetric ``Memory::Peer`` staging slab of size
``signal_bytes + (world_size - 1) * shard_capacity``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from b12x._lib.utils.device import get_visible_sm_count
from b12x.preparation.types import CollectiveRequirement, Plan, require_prepared

from ._cuda_ipc import CudaRTLibrary
from ._dcp_cute_common import signal_bytes
from ._sm_allgather_cute import _MAX_BLOCKS, _get_compiled_sm_p2p_all_gather
from .pcie_dcp_topk import _IPCChannel
from .pcie_oneshot import (
    IPC_SLAB_ALIGNMENT,
    PCIeOneshotAllReduce,
    _align_up,
    _broadcast_gather_object,
    _cuda_device_index,
    _current_stream_key,
    _device_guard,
    _finish_collective_runtime_setup,
    _ipc_device_scope,
    _is_current_stream_capturing,
    _normalize_device,
    _OwnedSharedBuffer,
    _require_collective_contract,
    _run_collective_preallocation_setup,
)


SUPPORTED_WORLD_SIZES = (2, 3, 4, 6, 8, 9, 16)
DEFAULT_THREADS = 256
DEFAULT_BLOCK_LIMIT = 128
SCRATCH_ALIGN = IPC_SLAB_ALIGNMENT
_SIGNAL_BYTES = signal_bytes(_MAX_BLOCKS)


def _validate_launch_config(*, threads: int, blocks: int, world_size: int) -> None:
    if threads < world_size or threads < 32 or threads > 512 or threads % 32 != 0:
        raise ValueError("threads must be a multiple of 32 in [32, 512]")
    if blocks <= 0 or blocks > _MAX_BLOCKS:
        raise ValueError(f"blocks must be in [1, {_MAX_BLOCKS}]")


@dataclass(frozen=True)
class _SmAllGatherLayout:
    signal_bytes: int
    staging_offset: int
    shard_capacity: int
    staging_bytes: int
    slab_bytes: int


def _sm_allgather_layout(
    *,
    max_bytes: int,
    world_size: int,
    signal_bytes: int = _SIGNAL_BYTES,
) -> _SmAllGatherLayout:
    """Compute aligned ``Memory::Peer`` slab layout for SM-P2P AllGather.

    ``max_bytes`` is the total gathered payload across all ranks (matching
    ``PCIeDmaAllReduce``), so ``shard_capacity`` is
    ``align_up(ceil(max_bytes / world_size), SCRATCH_ALIGN)``.
    """
    if signal_bytes <= 0:
        raise ValueError("signal_bytes must be positive")
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"SM-P2P AllGather supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    shard_capacity = _align_up(
        (int(max_bytes) + int(world_size) - 1) // int(world_size),
        SCRATCH_ALIGN,
    )
    staging_offset = _align_up(int(signal_bytes), SCRATCH_ALIGN)
    staging_bytes = (int(world_size) - 1) * shard_capacity
    return _SmAllGatherLayout(
        signal_bytes=int(signal_bytes),
        staging_offset=staging_offset,
        shard_capacity=shard_capacity,
        staging_bytes=staging_bytes,
        slab_bytes=staging_offset + staging_bytes,
    )


def sm_all_gather_reference(
    rank_inputs: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Pure-PyTorch reference matching ``PCIeSmP2PAllGather.all_gather_to_dst`` byte-for-byte."""
    world_size = len(rank_inputs)
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"SM-P2P AllGather supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    first = rank_inputs[0]
    if not first.is_contiguous():
        raise ValueError("rank inputs must be contiguous")
    shard_bytes = int(first.numel()) * int(first.element_size())
    if shard_bytes <= 0 or shard_bytes % 16 != 0:
        raise ValueError(
            f"shard byte size ({shard_bytes}) must be a positive multiple of 16"
        )
    for idx, tensor in enumerate(rank_inputs[1:], start=1):
        if tensor.shape != first.shape or tensor.dtype != first.dtype:
            raise ValueError(
                f"rank {idx} input shape/dtype ({tuple(tensor.shape)}, {tensor.dtype}) "
                f"does not match rank 0 ({tuple(first.shape)}, {first.dtype})"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"rank {idx} input must be contiguous")
    return torch.stack(list(rank_inputs), dim=0).contiguous()


class PCIeSmP2PAllGather(_IPCChannel):
    """Barrier-safe SM-P2P ``all_gather_to_dst`` channel over ``Memory::Peer`` staging.

    Uses zero ``dma_copy`` / ``cudaMemcpyAsync`` transfers and zero auxiliary
    streams, making it safe to run alongside asynchronous host-to-device memory
    transfers and under CUDA graph capture/replay.

    Defaults to ``stream_affine=True`` to prevent concurrent multi-stream
    launches from racing on the single staging slab and monotonic barrier flags.
    Callers that pass ``stream_affine=False`` must strictly serialize
    consecutive calls across streams via CUDA events or synchronization.
    """

    SM_P2P_ALL_GATHER = True
    USES_DMA_COPY = False

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        max_bytes: int,
        signal_ptrs: Sequence[int],
        staging_ptrs: Sequence[int],
        exchange_group: Optional[ProcessGroup] = None,
        ipc: Optional[CudaRTLibrary] = None,
        owned_buffers: Optional[Sequence[_OwnedSharedBuffer]] = None,
        threads: int = DEFAULT_THREADS,
        blocks: int | None = None,
        stream_affine: bool = True,
    ) -> None:
        """Initialize an SM-P2P all-gather channel over pre-exchanged peer pointers.

        ``max_bytes`` is the total gathered payload across all ranks (matching
        ``PCIeDmaAllReduce``), giving
        ``shard_capacity = align_up(ceil(max_bytes / world_size), SCRATCH_ALIGN)``.

        Note:
            Both ``blocks`` and ``threads`` must match across all ranks on
            direct construction (including on heterogeneous GPUs or asymmetric
            CUDA Green Context partitions). On CUDA devices, ``blocks`` must be
            passed explicitly; use :meth:`from_exchange_group` to validate the
            collective contract and negotiate the minimum SM count across ranks
            automatically.
        """
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"SM-P2P AllGather supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world size {world_size}")
        layout = _sm_allgather_layout(
            max_bytes=max_bytes,
            world_size=world_size,
            signal_bytes=_SIGNAL_BYTES,
        )
        if len(signal_ptrs) != world_size or len(staging_ptrs) != world_size:
            raise ValueError("signal and staging pointers must match world size")

        device_obj = _normalize_device(device)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_bytes = int(max_bytes)
        self._layout = layout
        self._signal_ptrs = tuple(int(ptr) for ptr in signal_ptrs)
        self._staging_ptrs = tuple(int(ptr) for ptr in staging_ptrs)
        self._threads = int(threads)
        if blocks is None:
            if device_obj.type == "cuda":
                raise ValueError(
                    "PCIeSmP2PAllGather requires an explicit rank-agreed `blocks` "
                    "on CUDA devices; use from_exchange_group() to negotiate the "
                    "minimum SM count across ranks automatically"
                )
            resolved_blocks = DEFAULT_BLOCK_LIMIT
        else:
            resolved_blocks = int(blocks)
        _validate_launch_config(
            threads=self._threads,
            blocks=resolved_blocks,
            world_size=self.world_size,
        )
        self._blocks = resolved_blocks
        self._capture_context_depth = 0
        self._capture_stream: object = None
        self._prepared_launcher = None
        self._prepared_gated_launcher = None
        self._init_channel(
            device=device_obj,
            exchange_group=exchange_group,
            ipc=ipc,
            owned_buffers=owned_buffers,
            stream_affine=stream_affine,
        )

    @property
    def group(self) -> Optional[ProcessGroup]:
        """ProcessGroup alias matching ``PCIeDmaAllReduce.group``."""
        return self.exchange_group

    @property
    def shard_capacity(self) -> int:
        """Maximum aligned per-rank shard byte capacity."""
        return self._layout.shard_capacity

    @property
    def slab_bytes(self) -> int:
        """Total ``Memory::Peer`` slab bytes including signal header and staging."""
        return self._layout.slab_bytes

    @property
    def blocks(self) -> int:
        """Fixed rank-invariant CTA grid size for race-free per-CTA barriers."""
        return self._blocks

    @property
    def threads(self) -> int:
        """Threads per CTA."""
        return self._threads

    @classmethod
    def from_exchange_group(
        cls,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_bytes: int,
        ipc=None,
        threads: int = DEFAULT_THREADS,
        block_limit: int | None = None,
        stream_affine: bool = True,
    ) -> "PCIeSmP2PAllGather":
        """Allocate symmetric ``Memory::Peer`` staging via ``ipc`` recording allocator."""
        rank = dist.get_rank(group=exchange_group)
        world_size = dist.get_world_size(group=exchange_group)
        device_obj = _normalize_device(device)
        if device_obj.type != "cuda":
            raise ValueError("SM-P2P AllGather requires a CUDA device")
        target_device = (
            torch.device("cuda", _cuda_device_index(device_obj))
            if device_obj.index is None
            else device_obj
        )
        supplied_ipc = ipc
        cap = DEFAULT_BLOCK_LIMIT if block_limit is None else int(block_limit)

        def _prepare():
            prepared_ipc = CudaRTLibrary() if supplied_ipc is None else supplied_ipc
            with _device_guard(device_obj):
                with _ipc_device_scope(target_device, prepared_ipc):
                    local_sms = int(get_visible_sm_count(device_obj))
            return prepared_ipc, local_sms

        ipc, local_sms = _run_collective_preallocation_setup(
            owner="PCIeSmP2PAllGather",
            exchange_group=exchange_group,
            setup=_prepare,
        )
        slab: Optional[_OwnedSharedBuffer] = None
        runtime: Optional[PCIeSmP2PAllGather] = None
        init_error: BaseException | None = None
        with _device_guard(device_obj):
            _require_collective_contract(
                owner="PCIeSmP2PAllGather",
                exchange_group=exchange_group,
                contract=(int(max_bytes), int(threads), cap),
            )
            gathered_sms = [
                int(v) for v in _broadcast_gather_object(local_sms, exchange_group)
            ]
            fixed_blocks = min(_MAX_BLOCKS, cap, max(1, min(gathered_sms)))
            _validate_launch_config(
                threads=int(threads),
                blocks=fixed_blocks,
                world_size=world_size,
            )
            layout = _sm_allgather_layout(
                max_bytes=max_bytes,
                world_size=world_size,
                signal_bytes=_SIGNAL_BYTES,
            )
            try:
                with _ipc_device_scope(target_device, ipc):
                    slab = PCIeOneshotAllReduce._allocate_shared_buffer(
                        exchange_group,
                        layout.slab_bytes,
                        zero_fill=True,
                        ipc=ipc,
                    )
                    try:
                        runtime = cls(
                            rank=rank,
                            world_size=world_size,
                            device=device_obj,
                            max_bytes=max_bytes,
                            signal_ptrs=slab.peer_ptrs,
                            staging_ptrs=tuple(
                                ptr + layout.staging_offset for ptr in slab.peer_ptrs
                            ),
                            exchange_group=exchange_group,
                            ipc=ipc,
                            owned_buffers=[slab],
                            threads=threads,
                            blocks=fixed_blocks,
                            stream_affine=stream_affine,
                        )
                    except Exception as exc:
                        init_error = exc
            except Exception as exc:
                if slab is None:
                    raise
                if init_error is None:
                    init_error = exc

            def detach_shared_ownership() -> None:
                if runtime is not None:
                    runtime._detach_shared_ownership()

            _finish_collective_runtime_setup(
                owner="PCIeSmP2PAllGather",
                exchange_group=exchange_group,
                ipc=ipc,
                shared=slab,
                local_error=init_error,
                detach_shared_ownership=detach_shared_ownership,
                device=target_device,
            )
            assert runtime is not None
            return runtime

    @classmethod
    def from_process_group(
        cls,
        *,
        process_group: ProcessGroup,
        device: torch.device | int | str,
        max_bytes: int,
        ipc=None,
        threads: int = DEFAULT_THREADS,
        block_limit: int | None = None,
        stream_affine: bool = True,
    ) -> "PCIeSmP2PAllGather":
        return cls.from_exchange_group(
            exchange_group=process_group,
            device=device,
            max_bytes=max_bytes,
            ipc=ipc,
            threads=threads,
            block_limit=block_limit,
            stream_affine=stream_affine,
        )

    def query_from_runtime(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        has_gate: bool = False,
    ):
        """Return an immutable ``PcieQuery`` describing this SM-P2P all-gather call."""
        from ._owner_preparation import query_from_runtime

        call: dict[str, object] = {"inp": inp, "out": out}
        if bool(has_gate) or gate is not None:
            call["has_gate"] = True
            if gate is not None:
                call["gate"] = gate
        return query_from_runtime(
            self,
            surface="SmP2PAllGather.all_gather_to_dst",
            call=call,
        )

    def plan(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        has_gate: bool = False,
    ) -> Plan:
        """Declare a ``b12x.preparation.Plan`` for this SM-P2P all-gather channel."""
        from ._owner_preparation import plan

        return plan(
            self.query_from_runtime(inp, out=out, gate=gate, has_gate=has_gate),
            runtime=self,
        )

    def collective(self, *, key: str) -> CollectiveRequirement:
        """Return the ``CollectiveRequirement`` for this channel's process group."""
        from ._owner_preparation import collective

        return collective(self, key=key)

    def prepare(
        self,
        session,
        inp: torch.Tensor,
        *,
        name: str,
        out: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        has_gate: bool = False,
        coordinator=None,
    ) -> Plan:
        """Declare and prepare an SM-P2P all-gather plan through ``PreparationSession``."""
        from ._owner_preparation import prepared_call

        declared = self.plan(inp, out=out, gate=gate, has_gate=has_gate)
        session.prepare(
            (
                declared.request(
                    name=name,
                    prepare_call=lambda state: prepared_call(
                        state, inp=inp, out=out, gate=gate
                    ),
                    collective=self.collective(key=name),
                ),
            ),
            coordinator=coordinator,
        )
        return declared

    def prepare_kernel(self, *, has_gate: bool = False) -> None:
        """Eagerly compile and retain the CuTe DSL kernel across program-cache eviction."""
        if self._closed or self.device.type != "cuda":
            return
        gated = bool(has_gate)
        if gated:
            if self._prepared_gated_launcher is not None:
                return
            with _device_guard(self.device):
                self._prepared_gated_launcher = _get_compiled_sm_p2p_all_gather(
                    world_size=self.world_size,
                    rank=self.rank,
                    threads=self._threads,
                    has_gate=True,
                    device_index=_cuda_device_index(self.device),
                )
            return
        if self._prepared_launcher is not None:
            return
        with _device_guard(self.device):
            self._prepared_launcher = _get_compiled_sm_p2p_all_gather(
                world_size=self.world_size,
                rank=self.rank,
                threads=self._threads,
                has_gate=False,
                device_index=_cuda_device_index(self.device),
            )

    def _clear_export_views(self) -> None:
        self._prepared_launcher = None
        self._prepared_gated_launcher = None

    @contextmanager
    def capture(self, stream: object = None, *, plan: Plan | None = None):
        """Retain the SM-P2P channel while recording a CUDA graph."""
        if plan is not None:
            state = require_prepared(plan, "comm.pcie", self.device)
            state.require_runtime(self)
        if self._closed:
            raise RuntimeError("PCIeSmP2PAllGather is closed")
        if self._capture_context_depth:
            raise RuntimeError(
                "overlapping PCIeSmP2PAllGather capture contexts are not allowed"
            )
        if stream is not None and getattr(stream, "device", None) is not None:
            if _normalize_device(stream.device) != self.device:
                raise ValueError(
                    "PCIeSmP2PAllGather capture stream must belong to the channel device"
                )
        self._capture_context_depth = 1
        self._capture_stream = stream
        try:
            yield self
        finally:
            self._capture_context_depth = 0
            self._capture_stream = None

    @contextmanager
    def _capture_prepared(self, state, stream: object = None):
        """Enter capture for a materialized ``_OwnerState`` during session priming."""
        state.require_runtime(self)
        with self.capture(stream=stream):
            yield self

    def _validate_prepared_state(
        self, state, *, shard_bytes: int, has_gate: bool = False
    ) -> None:
        state.require_runtime(self)
        if state.query.surface != "SmP2PAllGather.all_gather_to_dst":
            raise ValueError(
                f"prepared plan surface {state.query.surface!r} does not match SmP2PAllGather.all_gather_to_dst"
            )
        prepared_call = state.query.call
        if int(prepared_call["shard_bytes"]) != int(shard_bytes):
            raise ValueError(
                "input shard_bytes differs from the prepared SM-P2P all-gather plan"
            )
        if bool(prepared_call.get("has_gate", False)) != bool(has_gate):
            raise ValueError(
                "gate presence differs from the prepared SM-P2P all-gather plan"
            )
        if (
            int(prepared_call["threads"]) != self._threads
            or int(prepared_call["blocks"]) != self._blocks
        ):
            raise ValueError(
                "channel launch geometry differs from the prepared SM-P2P all-gather plan"
            )

    def _run_prepared(
        self,
        state,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Invoke an already-materialized ``_OwnerState`` launcher during session priming."""
        self._validate_prepared_state(
            state,
            shard_bytes=int(inp.numel()) * int(inp.element_size()),
            has_gate=gate is not None,
        )
        return self.all_gather_to_dst(
            inp, out=out, gate=gate, launcher=state.launcher()
        )

    def should_all_gather(self, inp: torch.Tensor) -> bool:
        """Return True if ``inp`` satisfies SM-P2P all-gather alignment and capacity bounds."""
        if self._closed:
            return False
        if inp.device != self.device or not inp.is_contiguous():
            return False
        if self.device.type == "cuda" and not hasattr(inp, "fake_mode"):
            if int(inp.data_ptr()) % 16 != 0:
                return False
        shard_bytes = int(inp.numel()) * int(inp.element_size())
        return (
            shard_bytes > 0
            and shard_bytes % 16 == 0
            and shard_bytes <= self.shard_capacity
        )

    def all_gather_to_dst(
        self,
        inp: torch.Tensor,
        *,
        plan: Plan | None = None,
        out: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        launcher=None,
    ) -> torch.Tensor:
        """All-gather ``inp`` across all ranks directly into ``out`` using SM-P2P stores.

        Produces identical byte-for-byte results to ``PCIeDmaAllReduce.all_gather_to_dst``
        (``out[r] == rank_r.inp`` for ``r in [0, world_size)``) with zero ``dma_copy``
        or ``cudaMemcpyAsync`` calls.

        When ``gate`` is supplied, it must be a contiguous 1-element ``int32``
        scalar on ``self.device``; all participating ranks MUST supply identical
        ``gate[0] != 0`` truth values (SPMD invariant: when ``gate[0] == 0`` the
        collective exits early without executing peer barriers, so divergent
        values across ranks deadlock).

        When ``plan`` is supplied, executes the ``PreparationSession``-prepared
        launcher without touching runtime compilation caches. When ``plan`` is
        omitted, falls back to the direct :meth:`prepare_kernel` launcher. When
        ``stream_affine=False``, callers must strictly serialize consecutive
        calls across streams via CUDA events or synchronization.
        """
        if plan is not None and launcher is not None:
            raise ValueError("cannot pass both plan and launcher")
        if self._closed:
            raise RuntimeError("PCIeSmP2PAllGather is closed")
        if inp.device != self.device:
            raise ValueError(
                f"input device {inp.device} does not match channel device {self.device}"
            )
        if not inp.is_contiguous():
            raise ValueError("SM-P2P all_gather_to_dst requires contiguous input")
        shard_bytes = int(inp.numel()) * int(inp.element_size())
        if shard_bytes <= 0 or shard_bytes % 16 != 0:
            raise ValueError(
                f"SM-P2P all_gather_to_dst requires positive 16-byte aligned shard bytes, got {shard_bytes}"
            )
        if shard_bytes > self.shard_capacity:
            raise ValueError(
                f"input shard bytes ({shard_bytes}) exceeds channel shard_capacity ({self.shard_capacity})"
            )
        has_gate = gate is not None
        gate_ptr = 0
        if has_gate:
            if gate.device != self.device:
                raise ValueError(
                    f"gate device {gate.device} does not match channel device {self.device}"
                )
            if (
                gate.dtype != torch.int32
                or gate.numel() != 1
                or not gate.is_contiguous()
            ):
                raise ValueError(
                    "SM-P2P all_gather_to_dst gate must be a 1-element contiguous int32 tensor"
                )
            gate_ptr = int(gate.data_ptr())
            if (
                self.device.type == "cuda"
                and not hasattr(gate, "fake_mode")
                and gate_ptr % 4 != 0
            ):
                raise ValueError("SM-P2P all_gather_to_dst gate must be 4-byte aligned")
        if plan is not None:
            state = require_prepared(plan, "comm.pcie", self.device)
            self._validate_prepared_state(
                state, shard_bytes=shard_bytes, has_gate=has_gate
            )
            launcher = state.launcher()

        with _device_guard(self.device):
            capturing = _is_current_stream_capturing(self.device)
            if capturing and not self._capture_context_depth:
                raise RuntimeError(
                    "PCIeSmP2PAllGather CUDA graph capture requires channel.capture()"
                )
            if (
                capturing
                and self._capture_stream is not None
                and self.device.type == "cuda"
            ):
                if _current_stream_key(self.device) != _current_stream_key(
                    self.device, self._capture_stream
                ):
                    raise ValueError(
                        "PCIeSmP2PAllGather capture stream must match the current CUDA stream"
                    )
            in_capture = capturing or self._capture_context_depth > 0

            expected_shape = (self.world_size, *inp.shape)
            if out is None:
                if in_capture:
                    raise ValueError(
                        "PCIeSmP2PAllGather requires a pre-allocated out tensor during CUDA graph capture"
                    )
                out = torch.empty(expected_shape, dtype=inp.dtype, device=inp.device)
            else:
                if out.device != self.device:
                    raise ValueError(
                        f"output device {out.device} does not match channel device {self.device}"
                    )
                if not out.is_contiguous():
                    raise ValueError(
                        "SM-P2P all_gather_to_dst requires contiguous output"
                    )
                if out.dtype != inp.dtype:
                    raise ValueError(
                        f"output dtype {out.dtype} does not match input dtype {inp.dtype}"
                    )
                if tuple(out.shape) != expected_shape:
                    raise ValueError(
                        f"output shape {tuple(out.shape)} does not match expected {expected_shape}"
                    )

            if not hasattr(inp, "fake_mode") and not hasattr(out, "fake_mode"):
                src_ptr = int(inp.data_ptr())
                dst_ptr = int(out.data_ptr())
                out_bytes = self.world_size * shard_bytes
                if src_ptr < dst_ptr + out_bytes and dst_ptr < src_ptr + shard_bytes:
                    raise ValueError(
                        "SM-P2P all_gather_to_dst output overlaps input storage"
                    )
                if self.device.type == "cuda":
                    if src_ptr % 16 != 0 or dst_ptr % 16 != 0:
                        raise ValueError(
                            "SM-P2P all_gather_to_dst requires 16-byte aligned src and dst pointers"
                        )
            else:
                src_ptr = int(inp.data_ptr())
                dst_ptr = int(out.data_ptr())
            if (
                has_gate
                and not hasattr(gate, "fake_mode")
                and not hasattr(out, "fake_mode")
            ):
                out_bytes = self.world_size * shard_bytes
                if gate_ptr < dst_ptr + out_bytes and dst_ptr < gate_ptr + 4:
                    raise ValueError(
                        "SM-P2P all_gather_to_dst output overlaps gate storage"
                    )

            self._bind_stream()

            if launcher is None:
                if self.device.type != "cuda":
                    raise RuntimeError(
                        "SM-P2P all_gather_to_dst launch requires a CUDA device"
                    )
                if has_gate:
                    if self._prepared_gated_launcher is None:
                        if in_capture:
                            raise RuntimeError(
                                "PCIeSmP2PAllGather requires prepare_kernel(has_gate=True) before CUDA graph capture"
                            )
                        self.prepare_kernel(has_gate=True)
                    launcher = self._prepared_gated_launcher
                else:
                    if self._prepared_launcher is None:
                        if in_capture:
                            raise RuntimeError(
                                "PCIeSmP2PAllGather requires prepare_kernel() before CUDA graph capture"
                            )
                        self.prepare_kernel(has_gate=False)
                    launcher = self._prepared_launcher

            if has_gate:
                launcher(
                    src_ptr,
                    dst_ptr,
                    self._staging_ptrs,
                    self._signal_ptrs,
                    shard_bytes=shard_bytes,
                    shard_capacity=self._layout.shard_capacity,
                    blocks=self._blocks,
                    gate_ptr=gate_ptr,
                )
            else:
                launcher(
                    src_ptr,
                    dst_ptr,
                    self._staging_ptrs,
                    self._signal_ptrs,
                    shard_bytes=shard_bytes,
                    shard_capacity=self._layout.shard_capacity,
                    blocks=self._blocks,
                )
        return out


__all__ = [
    "DEFAULT_BLOCK_LIMIT",
    "DEFAULT_THREADS",
    "PCIeSmP2PAllGather",
    "SCRATCH_ALIGN",
    "SUPPORTED_WORLD_SIZES",
    "sm_all_gather_reference",
]
