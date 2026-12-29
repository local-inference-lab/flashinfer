"""Public prepared island-RS and TP8-RO fused row-reduction contracts."""

from __future__ import annotations

import torch

from b12x._lib.utils.device import (
    active_sm_count_limit,
    cuda_stream_to_int,
    get_visible_sm_count,
)

_TORCH_CURRENT_STREAM = torch.cuda.current_stream

from ._island_ro_cute import (
    get_island_ro_mix7168_launcher,
    get_island_ro_norm3584_launcher,
    get_island_ro_resnorm7168_launcher,
)
from ._island_rs_cute import (
    get_island_norm3584_launcher,
    get_island_resnorm7168_launcher,
)
from ._island_v4_mix import get_island_mix7168_launcher
from ._island_v4_wide import (
    MAX_BLOCKS as ISLAND_WIDE_MAX_BLOCKS,
    get_island_mix7168_wide_launcher,
    get_island_norm3584_wide_launcher,
    get_island_resnorm7168_wide_launcher,
)
from ._tp8_ro_fused_cute import (
    get_tp8_ro_mix7168_launcher,
    get_tp8_ro_norm3584_launcher,
    get_tp8_ro_resnorm7168_launcher,
)


def supports_island_fused_rows(
    owner,
    rows: int,
    *,
    mix_active_blocks: int | None = None,
) -> bool:
    """Return True when ``owner`` has enough blocks to cover all ``rows`` safely."""
    rows_i = int(rows)
    blocks_i = int(getattr(owner, "blocks", 0))
    if not 1 <= rows_i <= ISLAND_WIDE_MAX_BLOCKS:
        return False
    if rows_i <= 32:
        if mix_active_blocks is not None:
            return blocks_i >= int(mix_active_blocks) + rows_i
        return blocks_i >= rows_i
    return rows_i <= blocks_i <= ISLAND_WIDE_MAX_BLOCKS


def _resolve_raw_stream(device_index: int, stream) -> int:
    """Resolve the raw CUDA stream handle matching ``device._active_green_ctx_sm_count``."""
    raw_stream = cuda_stream_to_int(stream)
    if raw_stream is not None:
        return int(raw_stream)
    try:
        if torch.cuda.current_stream is not _TORCH_CURRENT_STREAM:
            return int(torch.cuda.current_stream(int(device_index)).cuda_stream)
        if torch.cuda.is_initialized():
            if hasattr(torch._C, "_cuda_getCurrentRawStream"):
                return int(torch._C._cuda_getCurrentRawStream(int(device_index)))
            return int(torch.cuda.current_stream(int(device_index)).cuda_stream)
    except Exception:
        return 0
    return 0


def _use_island_ro_fused(
    owner,
    device_index: int,
    *,
    max_rows: int,
    rows: int,
    stream=None,
    use_ro_fused: bool | None = None,
) -> int | None:
    enabled = (
        bool(getattr(owner, "ro_fused_enabled", False))
        if use_ro_fused is None
        else bool(use_ro_fused)
    )
    if (
        not enabled
        or int(rows) > int(max_rows)
        or int(getattr(owner, "ro_offset", 0)) <= 0
        or int(getattr(owner, "ro_slot_bytes", 0)) <= 0
    ):
        return None
    dev_i = int(device_index)
    limit = active_sm_count_limit(dev_i)
    raw_stream = _resolve_raw_stream(dev_i, stream)
    if raw_stream == 0 and limit is None and hasattr(owner, "default_sm_budget"):
        sm_budget = min(int(owner.blocks), int(owner.default_sm_budget))
    else:
        # Non-default stream (explicit or active green-context current_stream)
        # or process-wide active_sm_count_limit: query live visible SM count
        # rather than caching recycled raw stream handles or stale defaults.
        sm_budget = min(
            int(owner.blocks),
            int(get_visible_sm_count(dev_i, stream=stream)),
        )
        if limit is not None:
            sm_budget = min(sm_budget, int(limit))
    return sm_budget if sm_budget >= 2 else None


def run_island_norm3584(
    owner,
    source,
    weight,
    out,
    begin,
    *,
    rows: int,
    eps: float,
    stream=None,
) -> None:
    """Run fused island-RS + 3584-col RMSNorm, enforcing ``owner.blocks >= rows``."""
    rows_i = int(rows)
    blocks_i = int(owner.blocks)
    if not supports_island_fused_rows(owner, rows_i):
        raise ValueError(
            f"island norm3584 requires owner.blocks >= rows within [1, {ISLAND_WIDE_MAX_BLOCKS}] "
            f"(got blocks={blocks_i}, rows={rows_i})"
        )
    device_index = owner.device.index or 0
    ro_sm_budget = _use_island_ro_fused(
        owner, device_index, max_rows=32, rows=rows_i, stream=stream
    )
    if ro_sm_budget is not None:
        launcher = get_island_ro_norm3584_launcher(
            owner.rank, rows_i, device_index, sm_budget=ro_sm_budget
        )
        launcher(
            owner._slab_ptrs,
            source.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            begin.data_ptr(),
            owner.ro_offset,
            owner.ro_slot_bytes,
            float(eps),
            stream=stream,
        )
        return
    if rows_i <= 32:
        launcher = get_island_norm3584_launcher(
            owner.rank, rows_i, device_index, blocks=blocks_i
        )
    else:
        launcher = get_island_norm3584_wide_launcher(
            owner.rank, rows_i, device_index, blocks=blocks_i
        )
    launcher(
        owner._slab_ptrs,
        source.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        begin.data_ptr(),
        owner.stage_offset,
        owner.part_offset,
        owner.final_offset,
        owner.quarter_capacity,
        float(eps),
        blocks_i,
        stream=stream,
    )


def run_island_mix7168(
    owner,
    source,
    add_tensor,
    prefix,
    blocks_tensor,
    score,
    norm,
    out,
    tap,
    *,
    rows: int,
    sources: int,
    write: int,
    mode: int,
    has_mixture: bool,
    has_addend: bool,
    eps: float,
    output_eps: float,
    stream=None,
) -> None:
    """Run fused island-RS + 7168-col residual mix, enforcing ``owner.blocks >= rows``."""
    rows_i = int(rows)
    blocks_i = int(owner.blocks)
    if not supports_island_fused_rows(owner, rows_i, mix_active_blocks=8):
        raise ValueError(
            f"island mix7168 requires valid owner.blocks for rows={rows_i} "
            f"(got blocks={blocks_i})"
        )
    device_index = owner.device.index or 0
    ro_sm_budget = (
        _use_island_ro_fused(
            owner, device_index, max_rows=24, rows=rows_i, stream=stream
        )
        if int(mode) in (1, 2)
        else None
    )
    if ro_sm_budget is not None:
        launcher = get_island_ro_mix7168_launcher(
            owner.rank,
            rows_i,
            int(sources),
            int(write),
            int(mode),
            bool(has_mixture),
            bool(has_addend),
            device_index,
            sm_budget=ro_sm_budget,
        )
        launcher(
            owner._slab_ptrs,
            source.data_ptr(),
            add_tensor.data_ptr(),
            prefix.data_ptr(),
            blocks_tensor.data_ptr(),
            score.data_ptr(),
            norm.data_ptr(),
            out.data_ptr(),
            tap.data_ptr(),
            owner.ro_offset,
            owner.ro_slot_bytes,
            prefix.stride(0),
            blocks_tensor.stride(0),
            blocks_tensor.stride(1),
            out.stride(0),
            tap.stride(0),
            float(eps),
            float(output_eps),
            stream=stream,
        )
        return
    if rows_i <= 32:
        launcher = get_island_mix7168_launcher(
            owner.rank,
            rows_i,
            int(sources),
            int(write),
            int(mode),
            bool(has_mixture),
            bool(has_addend),
            device_index,
            blocks=blocks_i,
        )
    else:
        launcher = get_island_mix7168_wide_launcher(
            owner.rank,
            rows_i,
            int(sources),
            int(write),
            int(mode),
            bool(has_mixture),
            bool(has_addend),
            device_index,
            blocks=blocks_i,
        )
    launcher(
        owner._slab_ptrs,
        source.data_ptr(),
        add_tensor.data_ptr(),
        prefix.data_ptr(),
        blocks_tensor.data_ptr(),
        score.data_ptr(),
        norm.data_ptr(),
        out.data_ptr(),
        tap.data_ptr(),
        owner.stage_offset,
        owner.part_offset,
        owner.final_offset,
        owner.quarter_capacity,
        prefix.stride(0),
        blocks_tensor.stride(0),
        blocks_tensor.stride(1),
        out.stride(0),
        tap.stride(0),
        float(eps),
        float(output_eps),
        blocks_i,
        stream=stream,
    )


def run_island_resnorm7168(
    owner,
    source,
    residual,
    weight,
    residual_out,
    norm_out,
    *,
    rows: int,
    eps: float,
    stream=None,
) -> None:
    """Run fused island-RS + 7168-col residual RMSNorm, enforcing ``owner.blocks >= rows``."""
    rows_i = int(rows)
    blocks_i = int(owner.blocks)
    if not supports_island_fused_rows(owner, rows_i):
        raise ValueError(
            f"island resnorm7168 requires owner.blocks >= rows within [1, {ISLAND_WIDE_MAX_BLOCKS}] "
            f"(got blocks={blocks_i}, rows={rows_i})"
        )
    device_index = owner.device.index or 0
    ro_sm_budget = _use_island_ro_fused(
        owner, device_index, max_rows=24, rows=rows_i, stream=stream
    )
    if ro_sm_budget is not None:
        launcher = get_island_ro_resnorm7168_launcher(
            owner.rank, rows_i, device_index, sm_budget=ro_sm_budget
        )
        launcher(
            owner._slab_ptrs,
            source.data_ptr(),
            residual.data_ptr(),
            weight.data_ptr(),
            residual_out.data_ptr(),
            norm_out.data_ptr(),
            owner.ro_offset,
            owner.ro_slot_bytes,
            residual.stride(0),
            residual_out.stride(0),
            norm_out.stride(0),
            float(eps),
            stream=stream,
        )
        return
    if rows_i <= 32:
        launcher = get_island_resnorm7168_launcher(
            owner.rank, rows_i, device_index, blocks=blocks_i
        )
    else:
        launcher = get_island_resnorm7168_wide_launcher(
            owner.rank, rows_i, device_index, blocks=blocks_i
        )
    launcher(
        owner._slab_ptrs,
        source.data_ptr(),
        residual.data_ptr(),
        weight.data_ptr(),
        residual_out.data_ptr(),
        norm_out.data_ptr(),
        owner.stage_offset,
        owner.part_offset,
        owner.final_offset,
        owner.quarter_capacity,
        residual.stride(0),
        residual_out.stride(0),
        norm_out.stride(0),
        float(eps),
        blocks_i,
        stream=stream,
    )


__all__ = [
    "ISLAND_WIDE_MAX_BLOCKS",
    "supports_island_fused_rows",
    "run_island_norm3584",
    "run_island_mix7168",
    "run_island_resnorm7168",
    "get_tp8_ro_norm3584_launcher",
    "get_tp8_ro_mix7168_launcher",
    "get_tp8_ro_resnorm7168_launcher",
]
