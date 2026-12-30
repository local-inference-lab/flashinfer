"""Prepared ownership for fixed PCIe collective runtimes.

The declarations deliberately retain the caller-created IPC runtime and process
 group.  They only compile/load its already-selected native specialization;
there is no topology discovery or transport selection here.
"""

from __future__ import annotations

from dataclasses import dataclass

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import (
    CollectiveRequirement,
    FixedMemoryRequirements,
    FrozenMapping,
    MemoryRequirements,
    PersistentMemory,
    Plan,
    PreparedCall,
)

from ._tuning import PcieConfig, PcieQuery, TUNING

_COMPONENT = "comm.pcie"


def _runtime_device(runtime):
    device = getattr(runtime, "device", None)
    if device is None:
        raise ValueError("PCIe runtime must expose its CUDA device")
    return device


def _runtime_slab_bytes(runtime) -> int:
    if hasattr(runtime, "slab_bytes"):
        return int(runtime.slab_bytes)
    layout = getattr(runtime, "_layout", None)
    if layout is not None and hasattr(layout, "bytes"):
        return int(layout.bytes)
    if layout is not None and hasattr(layout, "slab_bytes"):
        return int(layout.slab_bytes)
    if runtime.__class__.__name__ == "PCIeVocabParallelArgmax":
        from ._vocab_argmax_cute import SLAB_BYTES

        return int(SLAB_BYTES)
    if runtime.__class__.__name__ == "PCIeDCPTopKOwnerExchange":
        from .pcie_dcp_topk import _SIGNAL_BYTES, _candidate_staging_layout

        layout = _candidate_staging_layout(
            signal_bytes=_SIGNAL_BYTES,
            max_rows=runtime.max_rows,
            topk=runtime.topk,
            world_size=runtime.world_size,
            counted=runtime.counted,
        )
        return int(layout.slab_bytes)
    raise ValueError("PCIe runtime does not expose its IPC slab capacity")


_ISLAND_ROW_SHARD_SURFACES = (
    "PCIeIslandRSAllReduce.reduce_scatter",
    "PCIeIslandRSAllReduce.all_gather",
    "PCIeIslandRSAllReduce.row_to_col_all_to_all",
)


def _surface_for_runtime(runtime) -> str:
    name = runtime.__class__.__name__
    return {
        "PCIeDCPTopKOwnerExchange": "DcpTopKOwnerExchange.stage_candidates",
        "PCIeSmP2PAllGather": "SmP2PAllGather.all_gather_to_dst",
        "PCIeWireMxfp8RSAG": "WireMxfp8RSAG.rs_rmsnorm_mxfp8_ag",
        "PCIeDCPKVGather": "DcpKvGather.gather",
        "PCIeDCPKVReconstruct": "DcpKvReconstruct.reconstruct",
        "PCIeVocabParallelArgmax": "VocabParallelArgmax.fused_add_argmax",
        "PCIeHierarchicalAllReduce": "PCIeHierarchicalAllReduce.all_reduce",
        "PCIeIslandRSAllReduce": "PCIeIslandRSAllReduce.all_reduce",
    }.get(name, "")


def _surfaces_for_runtime(runtime) -> tuple[str, ...]:
    primary = _surface_for_runtime(runtime)
    if not primary:
        return ()
    if primary == "PCIeIslandRSAllReduce.all_reduce":
        return (primary, *_ISLAND_ROW_SHARD_SURFACES)
    if primary == "DcpKvReconstruct.reconstruct":
        return (primary, "DcpKvReconstruct.reconstruct_m5_kv")
    return (primary,)


def _alignment(tensor):
    pointer = tensor.data_ptr()
    return min(256, pointer & -pointer) if pointer else 256


def _tensor_call(tensor):
    return FrozenMapping(
        {
            "dtype": str(tensor.dtype),
            "shape": tuple(int(size) for size in tensor.shape),
            "stride": tuple(int(stride) for stride in tensor.stride()),
            "alignment": _alignment(tensor),
        }
    )


def query_from_runtime(
    runtime, *, surface: str | None = None, call=FrozenMapping()
) -> PcieQuery:
    """Snapshot an existing runtime's immutable native specialization."""
    surface = surface or _surface_for_runtime(runtime)
    if not surface:
        raise TypeError("unsupported PCIe runtime owner")
    raw = dict(call)
    controls = {}
    if surface == "DcpTopKOwnerExchange.stage_candidates":
        indices, scores = raw["local_indices"], raw["local_scores"]
        controls = {
            "topk": int(runtime.topk),
            "threads": int(raw.get("threads", 512)),
            "block_limit": int(raw.get("block_limit", 128)),
            "indices": _tensor_call(indices),
            "scores": _tensor_call(scores),
            "rows": int(indices.shape[0]),
            "length_aware": raw.get("local_counts") is not None,
        }
        if raw.get("local_counts") is not None:
            controls["counts"] = _tensor_call(raw["local_counts"])
        setup = {
            "max_rows": int(runtime.max_rows),
            "max_owner_rows": int(runtime.max_owner_rows),
            "candidate_plane_elems": int(runtime._candidate_plane_elems),
            "slab_bytes": _runtime_slab_bytes(runtime),
            "slots": 2,
        }
    elif surface == "SmP2PAllGather.all_gather_to_dst":
        import torch

        inp, out = raw["inp"], raw.get("out")
        gate = raw.get("gate")
        runtime_device = getattr(runtime, "device", None)
        if runtime_device is not None and inp.device != runtime_device:
            raise ValueError(
                f"input device {inp.device} does not match channel device {runtime_device}"
            )
        if not inp.is_contiguous():
            raise ValueError("SM-P2P all_gather_to_dst requires contiguous input")
        shard_bytes = int(inp.numel()) * int(inp.element_size())
        if shard_bytes <= 0 or shard_bytes % 16 != 0:
            raise ValueError(
                f"SM-P2P all_gather_to_dst requires positive 16-byte aligned shard bytes, got {shard_bytes}"
            )
        if shard_bytes > int(runtime.shard_capacity):
            raise ValueError(
                f"input shard bytes ({shard_bytes}) exceeds channel shard_capacity ({runtime.shard_capacity})"
            )
        if (
            runtime_device is not None
            and runtime_device.type == "cuda"
            and not hasattr(inp, "fake_mode")
            and int(inp.data_ptr()) % 16 != 0
        ):
            raise ValueError(
                "SM-P2P all_gather_to_dst requires 16-byte aligned src and dst pointers"
            )
        if out is not None:
            if runtime_device is not None and out.device != runtime_device:
                raise ValueError(
                    f"output device {out.device} does not match channel device {runtime_device}"
                )
            expected_shape = (
                int(runtime.world_size),
                *tuple(int(s) for s in inp.shape),
            )
            if (
                not out.is_contiguous()
                or out.dtype != inp.dtype
                or tuple(int(s) for s in out.shape) != expected_shape
            ):
                raise ValueError(
                    f"SM-P2P all_gather_to_dst output must be contiguous {inp.dtype} {expected_shape}"
                )
            if not hasattr(inp, "fake_mode") and not hasattr(out, "fake_mode"):
                src_ptr = int(inp.data_ptr())
                dst_ptr = int(out.data_ptr())
                out_bytes = int(runtime.world_size) * shard_bytes
                if src_ptr < dst_ptr + out_bytes and dst_ptr < src_ptr + shard_bytes:
                    raise ValueError(
                        "SM-P2P all_gather_to_dst output overlaps input storage"
                    )
                if runtime_device is not None and runtime_device.type == "cuda":
                    if dst_ptr % 16 != 0:
                        raise ValueError(
                            "SM-P2P all_gather_to_dst requires 16-byte aligned src and dst pointers"
                        )
        has_gate = bool(raw.get("has_gate", False)) or gate is not None
        if gate is not None:
            if runtime_device is not None and gate.device != runtime_device:
                raise ValueError(
                    f"gate device {gate.device} does not match channel device {runtime_device}"
                )
            if (
                gate.dtype != torch.int32
                or int(gate.numel()) != 1
                or not gate.is_contiguous()
            ):
                raise ValueError(
                    "SM-P2P all_gather_to_dst gate must be a 1-element contiguous int32 tensor"
                )
            if not hasattr(gate, "fake_mode"):
                gate_ptr = int(gate.data_ptr())
                if (
                    runtime_device is not None
                    and runtime_device.type == "cuda"
                    and gate_ptr % 4 != 0
                ):
                    raise ValueError(
                        "SM-P2P all_gather_to_dst gate must be 4-byte aligned"
                    )
                if out is not None and not hasattr(out, "fake_mode"):
                    dst_ptr = int(out.data_ptr())
                    out_bytes = int(runtime.world_size) * shard_bytes
                    if gate_ptr < dst_ptr + out_bytes and dst_ptr < gate_ptr + 4:
                        raise ValueError(
                            "SM-P2P all_gather_to_dst output overlaps gate storage"
                        )
        controls = {
            "threads": int(runtime.threads),
            "blocks": int(runtime.blocks),
            "shard_bytes": shard_bytes,
            "inp": _tensor_call(inp),
            "output": None if out is None else _tensor_call(out),
        }
        if has_gate:
            controls["has_gate"] = True
        setup = {
            "max_bytes": int(runtime.max_bytes),
            "shard_capacity": int(runtime.shard_capacity),
            "slab_bytes": _runtime_slab_bytes(runtime),
        }
    elif surface == "WireMxfp8RSAG.rs_rmsnorm_mxfp8_ag":
        import torch

        inp = raw["inp"]
        norm_weight = raw["norm_weight"]
        residual = raw.get("residual")
        out_values = raw.get("out_values")
        out_scale_rows = raw.get("out_scale_rows")
        out_scale_mma = raw.get("out_scale_mma")
        residual_out = raw.get("residual_out")
        write_scale_rows = bool(raw.get("write_scale_rows", True))
        write_scale_mma = bool(raw.get("write_scale_mma", True))
        zero_centered = bool(raw.get("zero_centered", False))
        release_dependents = bool(raw.get("release_dependents", False))
        if not write_scale_rows and not write_scale_mma:
            raise ValueError(
                "at least one of write_scale_rows or write_scale_mma must be True"
            )
        if inp.device != runtime.device:
            raise ValueError(
                f"inp device {inp.device} does not match runtime device {runtime.device}"
            )
        if inp.ndim != 2 or int(inp.shape[1]) != int(runtime.row_elems):
            raise ValueError(
                f"inp must have shape [M, {runtime.row_elems}], got {tuple(inp.shape)}"
            )
        if inp.dtype != torch.bfloat16 or not inp.is_contiguous():
            raise ValueError("inp must be contiguous bfloat16")
        rows = int(inp.shape[0])
        if rows <= 0 or rows > int(runtime.max_rows) or rows % int(runtime.world_size):
            raise ValueError(
                f"rows must be a positive multiple of {runtime.world_size} <= {runtime.max_rows}, got {rows}"
            )
        if (
            norm_weight.device != runtime.device
            or tuple(norm_weight.shape) != (int(runtime.row_elems),)
            or norm_weight.dtype != torch.bfloat16
            or not norm_weight.is_contiguous()
        ):
            raise ValueError(
                f"norm_weight must be contiguous bfloat16 of shape ({runtime.row_elems},)"
            )
        shard_rows = rows // int(runtime.world_size)
        if residual is not None:
            if (
                residual.device != runtime.device
                or residual.dtype != torch.bfloat16
                or not residual.is_contiguous()
                or tuple(residual.shape)
                not in (
                    (shard_rows, int(runtime.row_elems)),
                    (rows, int(runtime.row_elems)),
                )
            ):
                raise ValueError(
                    f"residual must be contiguous bfloat16 of shape "
                    f"({shard_rows}, {runtime.row_elems}) or ({rows}, {runtime.row_elems})"
                )
        if residual_out is not None:
            if (
                residual_out.device != runtime.device
                or residual_out.dtype != torch.bfloat16
                or not residual_out.is_contiguous()
                or tuple(residual_out.shape) != (shard_rows, int(runtime.row_elems))
            ):
                raise ValueError(
                    f"residual_out must be contiguous bfloat16 of shape ({shard_rows}, {runtime.row_elems})"
                )
        blocks = runtime._resolve_blocks(shard_rows, grid_x=raw.get("grid_x"))
        controls = {
            "rows": rows,
            "row_elems": int(runtime.row_elems),
            "rs_wire": str(runtime.rs_wire),
            "has_residual": residual is not None,
            "write_residual_out": residual_out is not None,
            "write_scale_rows": write_scale_rows,
            "write_scale_mma": write_scale_mma,
            "zero_centered": zero_centered,
            "threads": int(runtime.threads),
            "pairwise": bool(runtime.pairwise),
            "release_dependents": release_dependents,
            "blocks": int(blocks),
            "inp": _tensor_call(inp),
            "norm_weight": _tensor_call(norm_weight),
            "residual": None if residual is None else _tensor_call(residual),
            "out_values": None if out_values is None else _tensor_call(out_values),
            "out_scale_rows": (
                None if out_scale_rows is None else _tensor_call(out_scale_rows)
            ),
            "out_scale_mma": (
                None if out_scale_mma is None else _tensor_call(out_scale_mma)
            ),
            "residual_out": (
                None if residual_out is None else _tensor_call(residual_out)
            ),
        }
        setup = {
            "max_rows": int(runtime.max_rows),
            "row_elems": int(runtime.row_elems),
            "rs_wire": str(runtime.rs_wire),
            "pairwise": bool(runtime.pairwise),
            "threads": int(runtime.threads),
            "slab_bytes": _runtime_slab_bytes(runtime),
        }
    elif surface == "DcpKvGather.gather":
        from .pcie_dcp_kv_gather import compute_gather_launch_config

        global_indices = raw["global_indices"]
        latent_cache = raw["latent_cache"]
        page_table = raw["page_table"]
        request_ids = raw.get("request_ids")
        scratch_indices = raw.get("scratch_indices")
        rows = int(global_indices.shape[0])
        if rows <= 0 or rows > int(runtime.max_rows):
            raise ValueError(f"rows must be in (0, {runtime.max_rows}]")
        if int(global_indices.shape[1]) != int(runtime.topk):
            raise ValueError(
                f"topk {global_indices.shape[1]} does not match configured topk {runtime.topk}"
            )
        write_scratch_indices = bool(raw.get("write_scratch_indices", True))
        if not write_scratch_indices and scratch_indices is not None:
            raise ValueError(
                "scratch_indices must be None when write_scratch_indices=False"
            )
        has_request_ids = request_ids is not None
        resolved_threads, blocks = compute_gather_launch_config(
            rows=rows,
            topk=int(runtime.topk),
            threads=raw.get("threads"),
            block_limit=raw.get("block_limit"),
            max_resident_blocks=int(runtime._max_resident_blocks),
            world_size=int(runtime.world_size),
        )
        controls = {
            "topk": int(runtime.topk),
            "record_bytes": int(runtime.record_bytes),
            "rows": rows,
            "threads": int(resolved_threads),
            "blocks": int(blocks),
            "has_request_ids": has_request_ids,
            "write_scratch_indices": write_scratch_indices,
            "group_records": int(raw["group_records"]),
            "local_page_records": int(raw["local_page_records"]),
            "global_indices": _tensor_call(global_indices),
            "latent_cache": _tensor_call(latent_cache),
            "page_table": _tensor_call(page_table),
        }
        if has_request_ids:
            controls["request_ids"] = _tensor_call(request_ids)
        if scratch_indices is not None:
            controls["scratch_indices"] = _tensor_call(scratch_indices)
        if raw.get("slot") is not None:
            raw_slot = raw["slot"]
            if (
                isinstance(raw_slot, bool)
                or not isinstance(raw_slot, int)
                or raw_slot not in (0, 1)
            ):
                raise ValueError(f"slot must be 0 or 1, got {raw_slot!r}")
            controls["slot"] = raw_slot
        setup = {
            "max_rows": int(runtime.max_rows),
            "topk": int(runtime.topk),
            "record_bytes": int(runtime.record_bytes),
            "max_resident_blocks": int(runtime._max_resident_blocks),
            "slot_bytes": int(runtime.slot_bytes),
            "slab_bytes": _runtime_slab_bytes(runtime),
            "slots": 2,
        }
    elif surface == "DcpKvReconstruct.reconstruct":
        import torch

        from .pcie_dcp_kv_reconstruct import (
            _validate_planar_index_geometry,
            compute_chunk_superpages,
        )

        cache = raw["cache"]
        page_table = raw["page_table"]
        dst = raw["dst"]
        start_sp = raw["start_sp"]
        end_sp = raw["end_sp"]
        if start_sp.dtype != end_sp.dtype or start_sp.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                f"start_sp ({start_sp.dtype}) and end_sp ({end_sp.dtype}) must both be int32 or both be int64"
            )
        bounds_i64 = start_sp.dtype == torch.int64
        raw_planar = raw.get("planar_index", 0)
        if not isinstance(raw_planar, (bool, int)):
            raise TypeError(
                f"planar_index must be bool or int, got {type(raw_planar).__name__}"
            )
        planar_index = int(raw_planar)
        if planar_index not in (0, 1, 2):
            raise ValueError(f"planar_index must be in (0, 1, 2), got {planar_index}")
        max_superpages = int(raw["max_superpages"])
        local_page_bytes = int(raw["local_page_bytes"])
        group_bytes = int(raw["group_bytes"])
        if local_page_bytes <= 0 or local_page_bytes % 16 != 0:
            raise ValueError(
                f"local_page_bytes must be a positive multiple of 16, got {local_page_bytes}"
            )
        if planar_index == 2:
            if local_page_bytes != 64 * 132 or group_bytes != 132:
                raise ValueError(
                    "FP8 planar_index=2 requires local_page_bytes=8448 and group_bytes=132"
                )
        elif (
            group_bytes <= 0
            or group_bytes % 16 != 0
            or local_page_bytes % group_bytes != 0
        ):
            raise ValueError(
                f"group_bytes ({group_bytes}) must be a positive multiple of 16 dividing local_page_bytes ({local_page_bytes})"
            )
        if planar_index == 1:
            _validate_planar_index_geometry(
                local_page_bytes=local_page_bytes,
                group_bytes=group_bytes,
                cycles_per_superpage=local_page_bytes // group_bytes,
            )
        compute_chunk_superpages(
            shard_capacity=int(runtime.shard_capacity),
            local_page_bytes=local_page_bytes,
            max_superpages=max_superpages,
        )
        controls = {
            "threads": int(runtime.threads),
            "blocks": int(runtime.blocks),
            "bounds_i64": bounds_i64,
            "planar_index": planar_index,
            "max_superpages": max_superpages,
            "local_page_bytes": local_page_bytes,
            "group_bytes": group_bytes,
            "cache": _tensor_call(cache),
            "page_table": _tensor_call(page_table),
            "dst": _tensor_call(dst),
            "start_sp": _tensor_call(start_sp),
            "end_sp": _tensor_call(end_sp),
        }
        setup = {
            "max_shard_bytes": int(runtime.max_shard_bytes),
            "shard_capacity": int(runtime.shard_capacity),
            "slab_bytes": _runtime_slab_bytes(runtime),
        }
    elif surface == "DcpKvReconstruct.reconstruct_m5_kv":
        import torch

        from ._dcp_kv_reconstruct_m5_cute import _M5_LOCAL_PAGE_BYTES
        from .pcie_dcp_kv_reconstruct import compute_chunk_superpages

        start_sp = raw["start_sp"]
        end_sp = raw["end_sp"]
        if start_sp.dtype != end_sp.dtype or start_sp.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("start_sp and end_sp must both be int32 or both be int64")
        bounds_i64 = start_sp.dtype == torch.int64
        max_superpages = int(raw["max_superpages"])
        compute_chunk_superpages(
            shard_capacity=int(runtime.shard_capacity),
            local_page_bytes=_M5_LOCAL_PAGE_BYTES,
            max_superpages=max_superpages,
        )
        controls = {
            "threads": int(runtime.threads),
            "blocks": int(runtime.blocks),
            "bounds_i64": bounds_i64,
            "max_superpages": max_superpages,
            "c_key": _tensor_call(raw["c_key"]),
            "c_val": _tensor_call(raw["c_val"]),
            "c_ks": _tensor_call(raw["c_ks"]),
            "c_vs": _tensor_call(raw["c_vs"]),
            "c_idx": _tensor_call(raw["c_idx"]),
            "page_table": _tensor_call(raw["page_table"]),
            "d_key": _tensor_call(raw["d_key"]),
            "d_val": _tensor_call(raw["d_val"]),
            "d_ks": _tensor_call(raw["d_ks"]),
            "d_vs": _tensor_call(raw["d_vs"]),
            "d_idx": _tensor_call(raw["d_idx"]),
            "start_sp": _tensor_call(start_sp),
            "end_sp": _tensor_call(end_sp),
        }
        setup = {
            "max_shard_bytes": int(runtime.max_shard_bytes),
            "shard_capacity": int(runtime.shard_capacity),
            "slab_bytes": _runtime_slab_bytes(runtime),
        }
    elif surface == "VocabParallelArgmax.fused_add_argmax":
        base, bias = raw["base"], raw["bias"]
        controls = {
            "wait_nanosleep_cycles": int(runtime.wait_nanosleep_cycles),
            "base": _tensor_call(base),
            "bias": _tensor_call(bias),
            "batch": int(base.shape[0]),
            "output": None if raw.get("out") is None else _tensor_call(raw["out"]),
        }
        setup = {
            "local_vocab_size": int(runtime.local_vocab_size),
            "max_batch_size": int(runtime.max_batch_size),
            "slab_bytes": _runtime_slab_bytes(runtime),
            "peer_ranks": tuple(_selected_peers(runtime)),
        }
    elif surface == "PCIeHierarchicalAllReduce.all_reduce":
        inp, out = raw["inp"], raw.get("out")
        from .pcie_hierarchical import _pick_blocks

        blocks = (
            int(raw["blocks"])
            if raw.get("blocks") is not None
            else (
                runtime.blocks
                if runtime.blocks is not None
                else _pick_blocks(inp.numel())
            )
        )
        vectorized = bool(
            runtime.vectorized_bf16x2
            and out is not None
            and inp.numel() <= runtime.vectorized_bf16x2_max_elements
            and _alignment(inp) >= 4
            and _alignment(out) >= 4
        )
        controls = {
            "threads": int(runtime.threads),
            "wait_nanosleep_cycles": int(runtime.wait_nanosleep_cycles),
            "double_buffered": bool(runtime.double_buffered),
            "deferred_consumption": bool(runtime.deferred_consumption),
            "vectorized": vectorized,
            "blocks": blocks,
            "inp": _tensor_call(inp),
            "output": None if out is None else _tensor_call(out),
        }
        setup = {
            "max_elements": int(runtime.max_elements),
            "slab_bytes": _runtime_slab_bytes(runtime),
            "peer_ranks": tuple(_selected_peers(runtime)),
        }
    elif surface == "PCIeIslandRSAllReduce.all_reduce":
        inp, out = raw["inp"], raw.get("out")
        from .pcie_island_rs import _pick_blocks, _validate_output_overlap

        _validate_output_overlap(inp, out)

        blocks = int(runtime.blocks)
        if raw.get("blocks") is not None and int(raw["blocks"]) != blocks:
            raise ValueError(
                "the island owner's physical grid cannot change between calls"
            )
        blocks_override = runtime.blocks_override or raw.get("blocks") is not None
        active = raw.get("active_blocks")
        if active is None:
            active = (
                blocks if blocks_override else min(blocks, _pick_blocks(inp.numel()))
            )
        ro_allreduce = (
            bool(raw["island_ro_allreduce"])
            if raw.get("island_ro_allreduce") is not None
            else bool(getattr(runtime, "ro_allreduce_enabled", False))
        )
        controls = {
            "threads": int(runtime.threads),
            "wait_nanosleep_cycles": int(runtime.wait_nanosleep_cycles),
            "blocks": blocks,
            "active_blocks": int(active),
            "inplace": out is not None and out.data_ptr() == inp.data_ptr(),
            "cross_island_rsag": False,
            "local_push": False,
            "cross_island_push": False,
            "island_ro_allreduce": ro_allreduce,
            "inp": _tensor_call(inp),
            "output": None if out is None else _tensor_call(out),
        }
        setup = {
            "max_elements": int(runtime.max_elements),
            "threads_override": bool(getattr(runtime, "threads_override", False)),
            "blocks_override": bool(blocks_override),
            "active_blocks_override": raw.get("active_blocks") is not None,
            "quarter_capacity": int(runtime.quarter_capacity),
            "stage_offset": int(runtime.stage_offset),
            "part_offset": int(runtime.part_offset),
            "final_offset": int(runtime.final_offset),
            "slab_bytes": _runtime_slab_bytes(runtime),
            "peer_ranks": tuple(runtime.mapped_peers),
        }
    elif surface in _ISLAND_ROW_SHARD_SURFACES:
        inp, out = raw["inp"], raw.get("out")
        from .pcie_island_rs import _validate_disjoint_output

        _validate_disjoint_output(inp, out)
        blocks = int(runtime.blocks)
        if raw.get("blocks") is not None and int(raw["blocks"]) != blocks:
            raise ValueError(
                "the island owner's physical grid cannot change between calls"
            )
        threads = (
            int(raw["threads"])
            if raw.get("threads") is not None
            else (
                int(runtime.threads)
                if getattr(runtime, "threads_override", False)
                else 1024
            )
        )
        # Sixteen active CTAs saturate PCIe while preserving SM capacity for overlapped GEMMs.
        transport = str(raw.get("transport", "sm_local"))
        if transport not in ("sm_local", "ce_local", "ws_ro"):
            raise ValueError(f"unsupported island row-shard transport {transport!r}")
        if (
            transport != "sm_local"
            and surface == "PCIeIslandRSAllReduce.row_to_col_all_to_all"
        ):
            raise ValueError(
                f"{transport} transport is not supported for row_to_col_all_to_all"
            )
        active = raw.get("active_blocks")
        if active is None:
            active = min(blocks, 32 if transport == "ws_ro" else 16)
        controls = {
            "threads": threads,
            "blocks": blocks,
            "active_blocks": int(active),
            "inp": _tensor_call(inp),
            "output": None if out is None else _tensor_call(out),
        }
        if transport != "sm_local":
            controls["transport"] = transport
        if surface == "PCIeIslandRSAllReduce.row_to_col_all_to_all":
            controls["a2a_bulk"] = (
                bool(raw["a2a_bulk"])
                if raw.get("a2a_bulk") is not None
                else bool(getattr(runtime, "a2a_bulk_enabled", False))
            )
        setup = {
            "max_elements": int(runtime.max_elements),
            "quarter_capacity": int(runtime.quarter_capacity),
            "stage_offset": int(runtime.stage_offset),
            "part_offset": int(runtime.part_offset),
            "final_offset": int(runtime.final_offset),
            "slab_bytes": _runtime_slab_bytes(runtime),
            "peer_ranks": tuple(runtime.mapped_peers),
        }
    else:
        raise ValueError(f"unsupported PCIe owner surface {surface!r}")
    return PcieQuery(
        surface=surface,
        world_size=int(runtime.world_size),
        rank=int(runtime.rank),
        topology="pcie_ipc",
        call=FrozenMapping(controls),
        setup=FrozenMapping(setup),
    )


def _selected_peers(runtime):
    if hasattr(runtime, "mapped_peers"):
        return runtime.mapped_peers
    if runtime.__class__.__name__ == "PCIeHierarchicalAllReduce":
        from .pcie_hierarchical import _selected_peers
    else:
        from .pcie_vocab_argmax import _selected_peers
    return _selected_peers(runtime.rank, runtime.world_size)


@program_cache(scope="preparation")
def compile_owner_surface(query_payload, ordinal):
    """Resolve the exact existing CuTe getter from metadata-only query data."""
    import torch

    query = PcieQuery(**dict(query_payload))
    call = query.call
    with torch.cuda.device(ordinal):
        if query.surface == "DcpTopKOwnerExchange.stage_candidates":
            from ._dcp_topk_cute import _get_compiled_topk_stage

            return _get_compiled_topk_stage(
                query.world_size,
                query.rank,
                call["topk"],
                call["threads"],
                length_aware=call.get("length_aware", False),
            )
        if query.surface == "SmP2PAllGather.all_gather_to_dst":
            from ._sm_allgather_cute import _get_compiled_sm_p2p_all_gather

            return _get_compiled_sm_p2p_all_gather(
                world_size=query.world_size,
                rank=query.rank,
                threads=int(call["threads"]),
                has_gate=bool(call.get("has_gate", False)),
                device_index=ordinal,
            )
        if query.surface == "WireMxfp8RSAG.rs_rmsnorm_mxfp8_ag":
            from ._wire_mxfp8_cute import get_wire_mxfp8_rsag_launcher

            return get_wire_mxfp8_rsag_launcher(
                world_size=query.world_size,
                rank=query.rank,
                rs_wire=str(call["rs_wire"]),
                row_elems=int(call["row_elems"]),
                has_residual=bool(call["has_residual"]),
                write_residual_out=bool(call["write_residual_out"]),
                write_scale_rows=bool(call["write_scale_rows"]),
                write_scale_mma=bool(call["write_scale_mma"]),
                zero_centered=bool(call["zero_centered"]),
                threads=int(call["threads"]),
                pairwise=bool(call["pairwise"]),
                release_dependents=bool(call["release_dependents"]),
                device=ordinal,
            )
        if query.surface == "DcpKvGather.gather":
            from ._dcp_kv_gather_cute import _get_compiled_kv_gather

            return _get_compiled_kv_gather(
                world_size=query.world_size,
                rank=query.rank,
                topk=int(call["topk"]),
                record_bytes=int(call["record_bytes"]),
                threads=int(call["threads"]),
                has_request_ids=bool(call.get("has_request_ids", False)),
                write_scratch_indices=bool(call.get("write_scratch_indices", True)),
                device_index=ordinal,
            )
        if query.surface == "DcpKvReconstruct.reconstruct":
            from ._dcp_kv_reconstruct_cute import _get_compiled_dcp_kv_reconstruct

            return _get_compiled_dcp_kv_reconstruct(
                world_size=query.world_size,
                rank=query.rank,
                threads=int(call["threads"]),
                bounds_i64=bool(call.get("bounds_i64", False)),
                planar_index=int(call.get("planar_index", 0)),
                device_index=ordinal,
            )
        if query.surface == "DcpKvReconstruct.reconstruct_m5_kv":
            from ._dcp_kv_reconstruct_m5_cute import _get_compiled_dcp_kv_reconstruct_m5

            return _get_compiled_dcp_kv_reconstruct_m5(
                world_size=query.world_size,
                rank=query.rank,
                threads=int(call["threads"]),
                bounds_i64=bool(call.get("bounds_i64", False)),
                device_index=ordinal,
            )
        if query.surface == "VocabParallelArgmax.fused_add_argmax":
            from ._vocab_argmax_cute import get_vocab_argmax_launcher

            return get_vocab_argmax_launcher(
                query.world_size,
                query.rank,
                ordinal,
                wait_nanosleep_cycles=call["wait_nanosleep_cycles"],
            )
        if query.surface == "PCIeHierarchicalAllReduce.all_reduce":
            from ._hierarchical_cute import get_hierarchical_launcher

            vectorized = bool(call["vectorized"])
            launcher = get_hierarchical_launcher(
                query.world_size,
                query.rank,
                ordinal,
                threads=(112 if vectorized else call["threads"]),
                wait_nanosleep_cycles=call["wait_nanosleep_cycles"],
                double_buffered=call["double_buffered"],
                deferred_consumption=call["deferred_consumption"],
                vectorized_bf16x2=vectorized,
            )
            return (None, launcher) if vectorized else (launcher, None)
        if query.surface == "PCIeIslandRSAllReduce.all_reduce":
            from math import prod
            from b12x._lib.compile_plan import attach_programs
            from ._island_rs_cute import get_island_rs_launcher

            if call.get("cross_island_dma", False):
                from ._island_copy import get_packet_programs

                return get_packet_programs(query.rank, call["threads"], ordinal)
            rs_launcher = get_island_rs_launcher(
                query.world_size,
                query.rank,
                ordinal,
                threads=call["threads"],
                wait_nanosleep_cycles=call["wait_nanosleep_cycles"],
                cross_island_rsag=call.get("cross_island_rsag", False),
                local_push=call.get("local_push", False),
                cross_island_push=call.get("cross_island_push", False),
            )
            if (
                call.get("local_push", False)
                and call.get("cross_island_push", False)
                and not call.get("cross_island_rsag", False)
                and int(call["threads"]) == 256
                and bool(call.get("island_ro_allreduce", False))
            ):
                from ._island_ro_cute import (
                    get_island_ro_allreduce_launcher,
                    ro_slot_bytes_for_capacity,
                )

                elems = prod(call["inp"]["shape"])
                inp_align = int(call["inp"]["alignment"])
                out_call = call.get("output")
                out_align = (
                    inp_align if out_call is None else int(out_call["alignment"])
                )
                qcap = query.setup.get("quarter_capacity")
                active_b = int(call.get("active_blocks") or call["blocks"])
                if (
                    qcap is not None
                    and elems > 0
                    and elems % 32 == 0
                    and elems <= 64 * 7168
                    and inp_align % 16 == 0
                    and out_align % 16 == 0
                    and 12 * ((elems * 2) // 4) <= ro_slot_bytes_for_capacity()
                ):
                    ro_launcher = get_island_ro_allreduce_launcher(
                        query.rank, active_b, ordinal, threads=256
                    )

                    def _run_ro(
                        slab_ptrs,
                        inp_addr,
                        out_addr,
                        ro_off,
                        ro_slot_bytes,
                        num_elems,
                        stream=None,
                        *,
                        active_blocks=None,
                    ):
                        return ro_launcher(
                            slab_ptrs,
                            inp_addr,
                            out_addr,
                            ro_off,
                            ro_slot_bytes,
                            num_elems,
                            stream=stream,
                            active_blocks=active_blocks,
                        )

                    _run_ro._is_island_ro_allreduce = True
                    _run_ro._island_rs_fallback = rs_launcher
                    return attach_programs(_run_ro, ro_launcher, rs_launcher)
            return rs_launcher
        if query.surface == "PCIeIslandRSAllReduce.reduce_scatter":
            from ._island_copy import get_reduce_scatter_programs

            return get_reduce_scatter_programs(
                query.rank,
                call["threads"],
                ordinal,
                transport=call.get("transport", "sm_local"),
            )
        if query.surface == "PCIeIslandRSAllReduce.all_gather":
            from ._island_copy import get_all_gather_programs

            return get_all_gather_programs(
                query.rank,
                call["threads"],
                ordinal,
                transport=call.get("transport", "sm_local"),
            )
        if query.surface == "PCIeIslandRSAllReduce.row_to_col_all_to_all":
            from ._island_copy import get_row_to_col_all_to_all_programs

            return get_row_to_col_all_to_all_programs(
                query.rank,
                call["threads"],
                ordinal,
                a2a_bulk=bool(call.get("a2a_bulk", False)),
            )
    raise ValueError(f"unsupported PCIe owner surface {query.surface!r}")


@dataclass(frozen=True)
class _OwnerState:
    query: PcieQuery
    runtime: object
    launchers: object

    @property
    def __b12x_dependencies__(self):
        return (self.launchers,)

    def require_runtime(self, runtime):
        if runtime is not self.runtime:
            raise ValueError("PCIe plan belongs to a different native runtime owner")
        if (runtime.rank, runtime.world_size, _runtime_device(runtime)) != (
            self.query.rank,
            self.query.world_size,
            _runtime_device(self.runtime),
        ):
            raise ValueError("PCIe runtime identity differs from preparation")

    def launcher(self, *, vectorized=False):
        if self.query.surface == "PCIeHierarchicalAllReduce.all_reduce":
            launcher = self.launchers[1] if vectorized else self.launchers[0]
            if launcher is None:
                raise ValueError(
                    "prepared hierarchy does not include the BF16x2 variant"
                )
            return launcher
        return self.launchers


def plan(
    query: PcieQuery,
    *,
    runtime,
    invocation=FrozenMapping(),
    override: PcieConfig | None = None,
) -> Plan:
    """Declare one fixed existing PCIe runtime specialization."""
    if not isinstance(query, PcieQuery):
        raise TypeError("query must be PcieQuery")
    TUNING.validate_query(query, None)
    if invocation:
        raise ValueError("PCIe invocation semantics belong in PcieQuery")
    if query.surface not in _surfaces_for_runtime(runtime):
        raise ValueError("query surface does not match the existing PCIe runtime owner")
    if (int(runtime.rank), int(runtime.world_size)) != (query.rank, query.world_size):
        raise ValueError("query does not match the existing PCIe runtime owner")
    if (
        query.surface.startswith("PCIeIslandRSAllReduce.")
        and query.call["blocks"] != runtime.blocks
    ):
        raise ValueError("query differs from the island owner's fixed physical grid")
    if query.surface in (
        "SmP2PAllGather.all_gather_to_dst",
        "DcpKvReconstruct.reconstruct",
        "DcpKvReconstruct.reconstruct_m5_kv",
    ) and (
        int(query.call["blocks"]) != int(runtime.blocks)
        or int(query.call["threads"]) != int(runtime.threads)
    ):
        raise ValueError(
            "query launch geometry differs from the SM-P2P owner's fixed grid"
        )
    if query.surface == "DcpKvGather.gather" and (
        int(query.call["topk"]) != int(runtime.topk)
        or int(query.call["record_bytes"]) != int(runtime.record_bytes)
    ):
        raise ValueError("query geometry differs from the DCP KV gather owner")
    if query.surface == "WireMxfp8RSAG.rs_rmsnorm_mxfp8_ag" and (
        int(query.call["row_elems"]) != int(runtime.row_elems)
        or str(query.call["rs_wire"]) != str(runtime.rs_wire)
    ):
        raise ValueError("query geometry differs from the WireMxfp8RSAG owner")

    slab = int(query.setup["slab_bytes"])
    memory = FixedMemoryRequirements(
        MemoryRequirements(
            persistent=(
                PersistentMemory(
                    ("comm.pcie", _surface_for_runtime(runtime), id(runtime), "slab"),
                    slab,
                    slab,
                ),
            )
        )
    )

    def materialize(selection, device):
        from ._island_copy import PacketPrograms

        programs = compile_owner_surface(TUNING.encode_query(query), device.ordinal)
        if isinstance(programs, PacketPrograms):
            programs = programs.bind(runtime.packet_transport())
        load_programs(programs)
        return _OwnerState(query, runtime, programs)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=_runtime_device(runtime),
        _compile_jobs=lambda _config, device: (
            CompileJob.create(
                "b12x.comm.pcie._owner_preparation:compile_owner_surface",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=memory,
        _materialize=materialize,
    )


def collective(runtime, *, key: str) -> CollectiveRequirement:
    import torch.distributed as dist

    group = getattr(runtime, "group", None) or getattr(runtime, "exchange_group", None)
    if group is None:
        raise ValueError("PCIe runtime has no established process group")
    world_size = getattr(runtime, "world_size", None)
    if world_size is None:
        raise ValueError("PCIe runtime must expose its world_size")
    ranks = tuple(int(rank) for rank in dist.get_process_group_ranks(group))
    if len(ranks) != int(world_size):
        raise ValueError(
            f"PCIe runtime process group size ({len(ranks)}) must match "
            f"runtime world_size ({int(world_size)})"
        )
    return CollectiveRequirement(key=key, ranks=ranks)


def prepared_call(state, **actual):
    """Build a priming call that invokes the materialized native owner state."""
    runtime, query = state.runtime, state.query
    if query.surface == "DcpTopKOwnerExchange.stage_candidates":
        if bool(query.call.get("length_aware", False)) != (
            actual.get("local_counts") is not None
        ):
            raise ValueError("candidate counts differ from the prepared DCP top-k plan")

        def run():
            return runtime._stage_candidates_on_device(
                actual["local_indices"],
                actual["local_scores"],
                actual.get("local_counts"),
                launcher=state.launcher(),
                threads=query.call["threads"],
                block_limit=query.call["block_limit"],
            )

        return PreparedCall(
            run=run,
            capture_safe=True,
            capture_context=lambda: runtime._capture_prepared(state),
        )
    if query.surface == "SmP2PAllGather.all_gather_to_dst":
        inp = actual["inp"]
        out = actual.get("out")
        gate = actual.get("gate")
        has_gate = bool(query.call.get("has_gate", False))
        if not inp.is_contiguous():
            raise ValueError("SM-P2P all_gather_to_dst requires contiguous input")
        shard_bytes = int(inp.numel()) * int(inp.element_size())
        if not has_gate and gate is not None:
            runtime._validate_prepared_state(
                state, shard_bytes=shard_bytes, has_gate=True
            )
        runtime._validate_prepared_state(
            state, shard_bytes=shard_bytes, has_gate=has_gate
        )
        synthetic_gate: list[object] = []

        def _produce_gate() -> None:
            if not synthetic_gate:
                import torch

                synthetic_gate.append(
                    torch.ones((1,), dtype=torch.int32, device=inp.device)
                )

        def _restore_gate() -> None:
            synthetic_gate.clear()

        def _run():
            run_gate = gate
            if has_gate and run_gate is None:
                if not synthetic_gate:
                    _produce_gate()
                run_gate = synthetic_gate[0]
            return runtime._run_prepared(state, inp, out=out, gate=run_gate)

        if out is None and not hasattr(inp, "fake_mode"):
            import torch

            out = torch.empty(
                (runtime.world_size, *inp.shape),
                dtype=inp.dtype,
                device=inp.device,
            )
        return PreparedCall(
            run=_run,
            output=out,
            produce=_produce_gate if (has_gate and gate is None) else None,
            restore=_restore_gate if (has_gate and gate is None) else None,
            capture_safe=True,
            capture_context=lambda: runtime._capture_prepared(state),
        )
    if query.surface == "WireMxfp8RSAG.rs_rmsnorm_mxfp8_ag":
        import torch

        from .pcie_wire_mxfp8 import scale_mma_num_bytes

        inp = actual["inp"]
        norm_weight = actual["norm_weight"]
        residual = actual.get("residual")
        eps = float(actual.get("eps", 1e-6))
        rows = int(inp.shape[0])
        if int(query.call["rows"]) != rows:
            raise ValueError(
                f"runtime rows ({rows}) differs from prepared rows ({query.call['rows']})"
            )
        shard_rows = rows // int(runtime.world_size)
        groups_k = int(runtime.row_elems) // 32
        write_scale_rows = bool(
            actual.get("write_scale_rows", query.call["write_scale_rows"])
        )
        write_scale_mma = bool(
            actual.get("write_scale_mma", query.call["write_scale_mma"])
        )
        zero_centered = bool(actual.get("zero_centered", query.call["zero_centered"]))
        release_dependents = bool(
            actual.get("release_dependents", query.call["release_dependents"])
        )
        grid_x_arg = actual.get("grid_x")
        blocks = runtime._resolve_blocks(
            shard_rows,
            grid_x=int(query.call["blocks"]) if grid_x_arg is None else grid_x_arg,
        )
        residual_out = actual.get("residual_out")
        write_residual_out = (
            bool(query.call["write_residual_out"]) if residual_out is None else True
        )
        runtime._validate_prepared_state(
            state,
            rows=rows,
            has_residual=residual is not None,
            write_residual_out=write_residual_out,
            write_scale_rows=write_scale_rows,
            write_scale_mma=write_scale_mma,
            zero_centered=zero_centered,
            release_dependents=release_dependents,
            blocks=blocks,
        )
        out_scale_rows = actual.get("out_scale_rows")
        if not write_scale_rows and out_scale_rows is not None:
            raise ValueError(
                "out_scale_rows must be None when write_scale_rows is False"
            )
        out_scale_mma = actual.get("out_scale_mma")
        if not write_scale_mma and out_scale_mma is not None:
            raise ValueError("out_scale_mma must be None when write_scale_mma is False")
        out_values = actual.get("out_values")
        if out_values is None:
            out_values = torch.empty(
                (rows, int(runtime.row_elems)),
                dtype=torch.float8_e4m3fn,
                device=runtime.device,
            )
        if write_scale_rows and out_scale_rows is None:
            out_scale_rows = torch.empty(
                (rows, groups_k), dtype=torch.uint8, device=runtime.device
            )
        if write_scale_mma and out_scale_mma is None:
            out_scale_mma = torch.empty(
                (scale_mma_num_bytes(rows, int(runtime.row_elems)),),
                dtype=torch.uint8,
                device=runtime.device,
            )
        if write_residual_out and residual_out is None:
            residual_out = torch.empty(
                (shard_rows, int(runtime.row_elems)),
                dtype=torch.bfloat16,
                device=runtime.device,
            )
        return PreparedCall(
            run=lambda: runtime._run_prepared(
                state,
                inp,
                norm_weight,
                eps=eps,
                residual=residual,
                out_values=out_values,
                out_scale_rows=out_scale_rows,
                out_scale_mma=out_scale_mma,
                residual_out=residual_out,
            ),
            output=out_values,
            capture_safe=True,
            capture_context=lambda: runtime._capture_prepared(state),
        )
    if query.surface == "DcpKvGather.gather":
        import torch

        from .pcie_dcp_kv_gather import compute_gather_launch_config

        global_indices = actual["global_indices"]
        latent_cache = actual["latent_cache"]
        page_table = actual["page_table"]
        request_ids = actual.get("request_ids")
        if global_indices.ndim != 2 or global_indices.dtype != torch.int32:
            raise ValueError("global_indices must be int32 [rows, topk]")
        rows = int(global_indices.shape[0])
        if int(query.call["rows"]) != rows:
            raise ValueError("rows differs from the prepared DCP KV gather plan")
        write_scratch_indices = bool(
            actual.get(
                "write_scratch_indices",
                query.call.get("write_scratch_indices", True),
            )
        )
        group_records = int(actual.get("group_records", query.call["group_records"]))
        local_page_records = int(
            actual.get("local_page_records", query.call["local_page_records"])
        )
        threads_arg = actual.get("threads")
        block_limit_arg = actual.get("block_limit")
        resolved_threads, blocks = compute_gather_launch_config(
            rows=rows,
            topk=int(runtime.topk),
            threads=int(query.call["threads"]) if threads_arg is None else threads_arg,
            block_limit=(
                int(query.call["blocks"])
                if block_limit_arg is None
                else block_limit_arg
            ),
            max_resident_blocks=int(runtime._max_resident_blocks),
            world_size=int(runtime.world_size),
        )
        runtime._validate_prepared_state(
            state,
            rows=rows,
            has_request_ids=request_ids is not None,
            write_scratch_indices=write_scratch_indices,
            group_records=group_records,
            local_page_records=local_page_records,
            threads=resolved_threads,
            blocks=blocks,
        )
        scratch_indices = actual.get("scratch_indices")
        if not write_scratch_indices and scratch_indices is not None:
            raise ValueError(
                "scratch_indices must be None when write_scratch_indices=False"
            )
        if write_scratch_indices and scratch_indices is None:
            scratch_indices = torch.empty(
                tuple(global_indices.shape),
                dtype=torch.int32,
                device=runtime.device,
            )
        slot = actual.get("slot", query.call.get("slot"))
        wait_for_prior_consumer = actual.get("wait_for_prior_consumer")
        return PreparedCall(
            run=lambda: runtime._run_prepared(
                state,
                global_indices,
                latent_cache,
                page_table,
                group_records=group_records,
                local_page_records=local_page_records,
                scratch_indices=scratch_indices,
                request_ids=request_ids,
                threads=resolved_threads,
                block_limit=blocks,
                wait_for_prior_consumer=wait_for_prior_consumer,
                slot=slot,
                write_scratch_indices=write_scratch_indices,
            )[1],
            output=scratch_indices,
            capture_safe=True,
            capture_context=lambda: runtime._capture_prepared(state),
        )
    if query.surface == "DcpKvReconstruct.reconstruct":
        import torch

        cache = actual["cache"]
        page_table = actual["page_table"]
        dst = actual["dst"]
        start_sp = actual["start_sp"]
        end_sp = actual["end_sp"]
        if start_sp.dtype != end_sp.dtype or start_sp.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                f"start_sp ({start_sp.dtype}) and end_sp ({end_sp.dtype}) must both be int32 or both be int64"
            )
        bounds_i64 = start_sp.dtype == torch.int64
        max_superpages = int(actual.get("max_superpages", query.call["max_superpages"]))
        local_page_bytes = int(
            actual.get("local_page_bytes", query.call["local_page_bytes"])
        )
        group_bytes = int(actual.get("group_bytes", query.call["group_bytes"]))
        raw_planar = actual.get("planar_index", query.call.get("planar_index", 0))
        if not isinstance(raw_planar, (bool, int)):
            raise TypeError(
                f"planar_index must be bool or int, got {type(raw_planar).__name__}"
            )
        planar_index = int(raw_planar)
        blocks = actual.get("blocks", query.call.get("blocks"))
        runtime._validate_prepared_state(
            state,
            bounds_i64=bounds_i64,
            planar_index=planar_index,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
        )
        return PreparedCall(
            run=lambda: runtime._run_prepared(
                state,
                cache,
                page_table,
                dst,
                start_sp,
                end_sp,
                max_superpages=max_superpages,
                local_page_bytes=local_page_bytes,
                group_bytes=group_bytes,
                planar_index=planar_index,
                blocks=blocks,
            ),
            output=dst,
            capture_safe=True,
            capture_context=lambda: runtime._capture_prepared(state),
        )
    if query.surface == "DcpKvReconstruct.reconstruct_m5_kv":
        import torch

        c_key = actual["c_key"]
        c_val = actual["c_val"]
        c_ks = actual["c_ks"]
        c_vs = actual["c_vs"]
        c_idx = actual["c_idx"]
        page_table = actual["page_table"]
        d_key = actual["d_key"]
        d_val = actual["d_val"]
        d_ks = actual["d_ks"]
        d_vs = actual["d_vs"]
        d_idx = actual["d_idx"]
        start_sp = actual["start_sp"]
        end_sp = actual["end_sp"]
        if start_sp.dtype != end_sp.dtype or start_sp.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("start_sp and end_sp must both be int32 or both be int64")
        bounds_i64 = start_sp.dtype == torch.int64
        max_superpages = int(actual.get("max_superpages", query.call["max_superpages"]))
        runtime._validate_prepared_m5_kv_state(
            state, bounds_i64=bounds_i64, max_superpages=max_superpages
        )
        return PreparedCall(
            run=lambda: runtime._run_prepared_m5_kv(
                state,
                c_key,
                c_val,
                c_ks,
                c_vs,
                c_idx,
                page_table,
                d_key,
                d_val,
                d_ks,
                d_vs,
                d_idx,
                start_sp,
                end_sp,
                max_superpages=max_superpages,
            ),
            output=d_idx,
            capture_safe=True,
            capture_context=lambda: runtime._capture_prepared(state),
        )
    if query.surface == "VocabParallelArgmax.fused_add_argmax":
        out = actual.get("out")
        if out is None:
            import torch

            out = torch.empty(
                actual["base"].shape[0], dtype=torch.int64, device=runtime.device
            )
        return PreparedCall(
            run=lambda: runtime._run_prepared(
                state.launcher(), actual["base"], actual["bias"], out
            ),
            output=out,
            capture_safe=True,
        )
    if query.surface == "PCIeHierarchicalAllReduce.all_reduce":
        out = actual.get("out")
        if out is None:
            import torch

            out = torch.empty_like(actual["inp"])
        return PreparedCall(
            run=lambda: runtime._run_prepared(
                state.launcher(vectorized=query.call["vectorized"]),
                actual["inp"],
                out,
                query.call["blocks"],
            ),
            output=out,
            capture_safe=True,
        )
    if query.surface == "PCIeIslandRSAllReduce.all_reduce":
        from .pcie_island_rs import _validate_output_overlap

        out = actual.get("out")
        if out is None:
            import torch

            out = torch.empty_like(actual["inp"])
        _validate_output_overlap(actual["inp"], out)
        return PreparedCall(
            run=lambda: runtime._run_prepared(
                state.launcher(),
                actual["inp"],
                out,
                query.call["blocks"],
                actual.get("stream"),
                active_blocks=query.call["active_blocks"],
            ),
            output=out,
            capture_safe=True,
        )
    if query.surface == "PCIeIslandRSAllReduce.reduce_scatter":
        from .pcie_island_rs import _validate_disjoint_output

        inp = actual["inp"]
        out = actual.get("out")
        if out is None:
            import torch

            out = torch.empty(
                (inp.shape[0] // runtime.world_size, *inp.shape[1:]),
                dtype=inp.dtype,
                device=inp.device,
            )
        _validate_disjoint_output(inp, out)
        return PreparedCall(
            run=lambda: runtime._run_prepared(
                state.launcher(),
                inp,
                out,
                query.call["blocks"],
                actual.get("stream"),
                active_blocks=query.call["active_blocks"],
            ),
            output=out,
            capture_safe=True,
        )
    if query.surface == "PCIeIslandRSAllReduce.all_gather":
        from .pcie_island_rs import _validate_disjoint_output

        inp = actual["inp"]
        out = actual.get("out")
        if out is None:
            import torch

            out = torch.empty(
                (runtime.world_size, *inp.shape),
                dtype=inp.dtype,
                device=inp.device,
            )
        _validate_disjoint_output(inp, out)
        return PreparedCall(
            run=lambda: runtime._run_prepared(
                state.launcher(),
                inp,
                out,
                query.call["blocks"],
                actual.get("stream"),
                active_blocks=query.call["active_blocks"],
            ),
            output=out,
            capture_safe=True,
        )
    if query.surface == "PCIeIslandRSAllReduce.row_to_col_all_to_all":
        from .pcie_island_rs import _validate_disjoint_output

        inp = actual["inp"]
        st, full_c = inp.shape
        c = full_c // runtime.world_size
        out = actual.get("out")
        if out is None:
            import torch

            out = torch.empty(
                (st * runtime.world_size, c),
                dtype=inp.dtype,
                device=inp.device,
            )
        _validate_disjoint_output(inp, out)
        return PreparedCall(
            run=lambda: runtime._run_prepared_a2a(
                state.launcher(),
                inp,
                out,
                st,
                c,
                query.call["blocks"],
                actual.get("stream"),
                active_blocks=query.call["active_blocks"],
            ),
            output=out,
            capture_safe=True,
        )
    raise ValueError(f"unsupported PCIe owner surface {query.surface!r}")


__all__ = ["collective", "plan", "prepared_call", "query_from_runtime"]
