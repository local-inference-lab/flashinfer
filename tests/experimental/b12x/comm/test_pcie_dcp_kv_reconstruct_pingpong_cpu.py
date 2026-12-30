"""CPU unit and trace tests for ping-pong staging and per-call ``blocks`` override in ``PCIeDCPKVReconstruct``."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from b12x.comm import pcie
from b12x.comm.pcie import _owner_preparation as owner_prep
from b12x.comm.pcie import pcie_dcp_kv_reconstruct as recon_mod
from b12x.comm.pcie._dcp_kv_reconstruct_cute import (
    _DCPKVReconstructLaunch,
    _get_compiled_dcp_kv_reconstruct,
)
from b12x.comm.pcie.pcie_dcp_kv_reconstruct import (
    DEFAULT_BLOCK_LIMIT,
    DEFAULT_MAX_SHARD_BYTES,
    DEFAULT_THREADS,
    PCIeDCPKVReconstruct,
    _dcp_kv_reconstruct_layout,
    compute_chunk_superpages,
    compute_ping_pong_chunk_geometry,
    dcp_kv_reconstruct_reference,
)
from b12x.preparation import DetectedDevice, DeviceIdentity


_CPU_DEVICE_SPEC = DetectedDevice(0, DeviceIdentity("nvidia", (12, 0), 188, "SM120"))


def _make_cpu_channel(
    *,
    rank: int = 0,
    world_size: int = 3,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    blocks: int = DEFAULT_BLOCK_LIMIT,
    threads: int = DEFAULT_THREADS,
    exchange_group=None,
) -> PCIeDCPKVReconstruct:
    layout = _dcp_kv_reconstruct_layout(
        max_shard_bytes=max_shard_bytes, world_size=world_size
    )
    sig_ptrs = tuple(0x1000_0000 + r * 0x0400_0000 for r in range(world_size))
    stg_ptrs = tuple(ptr + layout.staging_offset for ptr in sig_ptrs)
    return PCIeDCPKVReconstruct(
        rank=rank,
        world_size=world_size,
        device="cpu",
        max_shard_bytes=max_shard_bytes,
        signal_ptrs=sig_ptrs,
        staging_ptrs=stg_ptrs,
        exchange_group=exchange_group,
        blocks=blocks,
        threads=threads,
    )


def _planar_index_dst_vec16(
    vec_idx: torch.Tensor,
    *,
    sp_base: int,
    r_id: int,
    world_size: int,
    local_page_vec16: int,
    cycles_per_superpage: int,
) -> torch.Tensor:
    """Match ``_planar_index_in_page_coords`` and ``_planar_index_dst_vec16`` in ``_DCPKVReconstructLaunch``."""
    scale_page_vec16 = local_page_vec16 // 17
    data_page_vec16 = scale_page_vec16 * 16
    data_group_vec16 = data_page_vec16 // cycles_per_superpage
    scale_group_vec16 = (local_page_vec16 - data_page_vec16) // cycles_per_superpage

    sp_off = vec_idx // local_page_vec16
    in_page_vec16 = vec_idx - sp_off * local_page_vec16
    sp = sp_base + sp_off

    is_data = in_page_vec16 < data_page_vec16
    cycle_data = in_page_vec16 // data_group_vec16
    in_grp_data = in_page_vec16 - cycle_data * data_group_vec16

    scale_vec16 = in_page_vec16 - data_page_vec16
    cycle_scale = scale_vec16 // scale_group_vec16
    in_grp_scale = scale_vec16 - cycle_scale * scale_group_vec16

    cycle = torch.where(is_data, cycle_data, cycle_scale)
    plane_in_grp = torch.where(is_data, in_grp_data, data_page_vec16 + in_grp_scale)
    grp_stride = torch.where(is_data, data_group_vec16, scale_group_vec16)

    global_group = cycle * world_size + r_id
    out_page_off = global_group // cycles_per_superpage
    out_grp = global_group - out_page_off * cycles_per_superpage
    out_page = sp * world_size + out_page_off
    return out_page * local_page_vec16 + out_grp * grp_stride + plane_in_grp


def _kernel_staging_mode(
    shard_capacity: int,
    local_page_bytes: int,
    chunk_sp: int,
    active_sp: int,
) -> tuple[int, int]:
    """Exact kernel-side ``(effective_chunk_sp, sub_slot_stride)`` selection."""
    full_chunk_sp = shard_capacity // local_page_bytes
    half_slot_bytes = (shard_capacity >> 5) << 4
    if active_sp <= 0:
        return chunk_sp, 0
    if active_sp <= full_chunk_sp:
        return active_sp, 0
    if shard_capacity >= local_page_bytes * 2 and (
        chunk_sp * local_page_bytes <= half_slot_bytes
    ):
        return chunk_sp, half_slot_bytes
    return chunk_sp, 0


def _simulate_ping_pong_kernel(
    channels: list[PCIeDCPKVReconstruct],
    staging_slabs: list[torch.Tensor],
    rank_caches: list[torch.Tensor],
    rank_page_tables: list[torch.Tensor],
    rank_dsts: list[torch.Tensor],
    start_sp: torch.Tensor,
    end_sp: torch.Tensor,
    *,
    max_superpages: int,
    local_page_bytes: int,
    group_bytes: int,
    planar_index: bool = False,
    blocks: int | None = None,
    prior_cta_epochs: list[list[int]] | None = None,
) -> dict[str, object]:
    """Simulate ``_DCPKVReconstructLaunch.kernel`` with ping-pong sub-slots and hazard checks.

    Models per-CTA signal epochs across variable ``blocks`` calls, tracks
    staging sub-slot ownership to assert zero RAW/WAR hazards (including when a
    fast rank enters chunk ``k + 1`` push while a slow rank is still completing
    chunk ``k`` uninterleave on the opposite sub-slot), and returns a detailed
    execution trace.
    """
    world_size = len(channels)
    recorded: list[dict] = []

    def _make_recorder(r: int):
        def _launcher(
            cache_ptr,
            page_table_ptr,
            dst_ptr,
            start_sp_ptr,
            end_sp_ptr,
            stg_ptrs,
            sig_ptrs,
            *,
            max_superpages: int,
            num_pages: int,
            local_page_bytes: int,
            group_bytes: int,
            cycles_per_superpage: int,
            chunk_sp: int,
            shard_capacity: int,
            blocks: int,
        ):
            recorded.append(
                {
                    "rank": r,
                    "num_pages": num_pages,
                    "max_superpages": max_superpages,
                    "local_page_bytes": local_page_bytes,
                    "group_bytes": group_bytes,
                    "cycles_per_superpage": cycles_per_superpage,
                    "chunk_sp": chunk_sp,
                    "shard_capacity": shard_capacity,
                    "blocks": blocks,
                }
            )

        return _launcher

    for r in range(world_size):
        ret = channels[r].reconstruct(
            rank_caches[r],
            rank_page_tables[r],
            rank_dsts[r],
            start_sp,
            end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
            planar_index=planar_index,
            blocks=blocks,
            launcher=_make_recorder(r),
        )
        assert ret is rank_dsts[r]

    first = recorded[0]
    for rec in recorded[1:]:
        for k in (
            "max_superpages",
            "local_page_bytes",
            "group_bytes",
            "cycles_per_superpage",
            "chunk_sp",
            "shard_capacity",
            "blocks",
        ):
            assert rec[k] == first[k], f"rank-divergent {k}: {rec[k]} vs {first[k]}"

    s0 = max(0, min(max_superpages, int(start_sp.item())))
    e0 = max(0, min(max_superpages, int(end_sp.item())))
    active_sp = max(0, e0 - s0)
    cycles = first["cycles_per_superpage"]
    chunk_sp = first["chunk_sp"]
    shard_capacity = first["shard_capacity"]
    launch_blocks = first["blocks"]
    local_page_vec16 = local_page_bytes >> 4
    total_dst_bytes = max_superpages * world_size * local_page_bytes
    effective_chunk_sp, sub_slot_stride = _kernel_staging_mode(
        shard_capacity, local_page_bytes, chunk_sp, active_sp
    )

    max_channel_blocks = max(ch.blocks for ch in channels)
    if prior_cta_epochs is None:
        cta_epochs = [[0] * max_channel_blocks for _ in range(world_size)]
    else:
        cta_epochs = prior_cta_epochs

    trace: list[tuple[str, int | None]] = []
    chunk_sizes: list[int] = []
    sub_slots_used: list[int] = []
    barriers_executed = 0

    # Track unread sub-slots on each receiver rank to detect WAR races if a
    # sender overwrites a sub-slot whose prior consumer has not finished reading.
    pending_reads: dict[tuple[int, int, int], int] = {}

    def _barrier(label: str, slot_idx: int | None) -> None:
        nonlocal barriers_executed
        for r in range(world_size):
            for bidx in range(launch_blocks):
                cta_epochs[r][bidx] += 1
        for bidx in range(launch_blocks):
            vals = {cta_epochs[r][bidx] for r in range(world_size)}
            assert len(vals) == 1, f"CTA {bidx} barrier epoch diverged: {vals}"
        barriers_executed += 1
        trace.append((label, slot_idx))

    if active_sp > 0:
        if sub_slot_stride > 0:
            _barrier("pre_loop_entry_barrier", None)

        sub_slot = 0
        base = 0
        # Keep deferred Stage-2 reads from chunk k - 1 when testing staggered
        # overlap: under ping-pong, rank 0 may push chunk k into sub_slot (k & 1)
        # before rank 1 finishes reading chunk k - 1 from sub_slot ((k - 1) & 1).
        deferred_stage2: list[tuple[int, int, int, int]] = []

        def _run_stage2(r: int, sp_base_s2: int, cur_sp_s2: int, slot_s2: int) -> None:
            dst_u8 = rank_dsts[r].contiguous().view(torch.uint8).reshape(-1)
            nbytes_s2 = cur_sp_s2 * local_page_bytes
            chunk_v16 = cur_sp_s2 * local_page_vec16
            v_idx = torch.arange(chunk_v16, dtype=torch.int64)
            slot_off = slot_s2 * sub_slot_stride
            for step in range(1, world_size):
                peer = (r + step) % world_size
                local_slot = peer if peer < r else (peer - 1)
                off = local_slot * shard_capacity + slot_off
                assert off % 16 == 0
                assert off + nbytes_s2 <= (local_slot + 1) * shard_capacity
                key = (r, local_slot, slot_s2)
                assert pending_reads.get(key, 0) == 1, (
                    f"RAW/missing-write hazard on {key}"
                )
                if planar_index:
                    dst_vec16_view = dst_u8[:total_dst_bytes].view(-1, 16)
                    peer_dst_idx = _planar_index_dst_vec16(
                        v_idx,
                        sp_base=sp_base_s2,
                        r_id=peer,
                        world_size=world_size,
                        local_page_vec16=local_page_vec16,
                        cycles_per_superpage=cycles,
                    )
                    received_vec16 = staging_slabs[r][off : off + nbytes_s2].view(
                        chunk_v16, 16
                    )
                    dst_vec16_view[peer_dst_idx] = received_vec16
                else:
                    dst_view = dst_u8[:total_dst_bytes].view(
                        max_superpages, cycles, world_size, group_bytes
                    )
                    received = staging_slabs[r][off : off + nbytes_s2].view(
                        cur_sp_s2, cycles, group_bytes
                    )
                    dst_view[sp_base_s2 : sp_base_s2 + cur_sp_s2, :, peer, :].copy_(
                        received
                    )
                pending_reads[key] = 0

        while base < active_sp:
            cur_sp = min(effective_chunk_sp, active_sp - base)
            chunk_sizes.append(cur_sp)
            sub_slots_used.append(sub_slot if sub_slot_stride > 0 else 0)
            sp_base = s0 + base
            chunk_vec16 = cur_sp * local_page_vec16
            vec_idx = torch.arange(chunk_vec16, dtype=torch.int64)
            slot_byte_off = sub_slot * sub_slot_stride

            if sub_slot_stride == 0:
                _barrier("single_slot_entry_barrier", 0)

            # Stage 1: rank 0 pushes into the current sub-slot BEFORE any
            # deferred Stage-2 reads from the opposite sub-slot complete on
            # slow peers (r > 0), proving overlap without WAR hazards.
            for rec in recorded:
                r = rec["rank"]
                if r > 0 and deferred_stage2:
                    # Slow peer r must finish its own prior Stage 2 before its
                    # own Stage 1 of the next chunk (program order on rank r).
                    remaining = []
                    for item in deferred_stage2:
                        if item[0] == r:
                            _run_stage2(*item)
                        else:
                            remaining.append(item)
                    deferred_stage2 = remaining

                cache_u8 = rank_caches[r].contiguous().view(torch.uint8).reshape(-1)
                num_pages = rec["num_pages"]
                pt = rank_page_tables[r]
                pt_row = pt[0] if pt.ndim == 2 else pt
                dst_u8 = rank_dsts[r].contiguous().view(torch.uint8).reshape(-1)

                packed = torch.zeros((cur_sp, local_page_bytes), dtype=torch.uint8)
                for sp_off in range(cur_sp):
                    sp = sp_base + sp_off
                    phys = int(pt_row[sp].item())
                    if 0 <= phys < num_pages:
                        page = cache_u8[
                            phys * local_page_bytes : (phys + 1) * local_page_bytes
                        ]
                        packed[sp_off].copy_(page)
                flat_packed = packed.reshape(-1)
                nbytes = int(flat_packed.numel())
                if sub_slot_stride > 0:
                    assert nbytes <= sub_slot_stride
                    assert slot_byte_off + nbytes <= shard_capacity
                else:
                    assert nbytes <= shard_capacity

                for step in range(1, world_size):
                    peer = (r + step) % world_size
                    remote_slot = r if r < peer else (r - 1)
                    off = remote_slot * shard_capacity + slot_byte_off
                    assert off % 16 == 0
                    assert off + nbytes <= (remote_slot + 1) * shard_capacity
                    slot_key = (
                        peer,
                        remote_slot,
                        sub_slot if sub_slot_stride > 0 else 0,
                    )
                    assert pending_reads.get(slot_key, 0) == 0, (
                        f"WAR hazard: overwriting unread staging slot {slot_key}"
                    )
                    staging_slabs[peer][off : off + nbytes].copy_(flat_packed)
                    pending_reads[slot_key] = 1

                if planar_index:
                    dst_vec16_view = dst_u8[:total_dst_bytes].view(-1, 16)
                    own_dst_idx = _planar_index_dst_vec16(
                        vec_idx,
                        sp_base=sp_base,
                        r_id=r,
                        world_size=world_size,
                        local_page_vec16=local_page_vec16,
                        cycles_per_superpage=cycles,
                    )
                    dst_vec16_view[own_dst_idx] = flat_packed.view(chunk_vec16, 16)
                else:
                    dst_view = dst_u8[:total_dst_bytes].view(
                        max_superpages, cycles, world_size, group_bytes
                    )
                    dst_view[sp_base : sp_base + cur_sp, :, r, :].copy_(
                        packed.view(cur_sp, cycles, group_bytes)
                    )

            trace.append(("stage1_push", sub_slot if sub_slot_stride > 0 else 0))

            # Every rank reaches mid_barrier only after completing its own
            # prior Stage-2 and current Stage-1.
            assert deferred_stage2 == []
            _barrier("mid_barrier", sub_slot if sub_slot_stride > 0 else 0)

            # Stage 2: run rank 0 immediately; under ping-pong defer r > 0 until
            # the next chunk's Stage 1 (or loop exit) to test staggered overlap.
            slot_id = sub_slot if sub_slot_stride > 0 else 0
            _run_stage2(0, sp_base, cur_sp, slot_id)
            if sub_slot_stride > 0 and base + cur_sp < active_sp:
                for r in range(1, world_size):
                    deferred_stage2.append((r, sp_base, cur_sp, slot_id))
            else:
                for r in range(1, world_size):
                    _run_stage2(r, sp_base, cur_sp, slot_id)
            trace.append(("stage2_uninterleave", slot_id))

            sub_slot ^= 1
            base += cur_sp

        assert deferred_stage2 == []
        assert all(v == 0 for v in pending_reads.values())

    return {
        "launch_blocks": launch_blocks,
        "chunk_sp": chunk_sp,
        "sub_slot_stride": sub_slot_stride,
        "chunk_sizes": chunk_sizes,
        "sub_slots_used": sub_slots_used,
        "barriers_executed": barriers_executed,
        "trace": trace,
        "cta_epochs": cta_epochs,
    }


def test_compute_ping_pong_chunk_geometry_ds41_sizes_and_alignment():
    """Verify exact ping-pong chunk geometry for ratio-1/2 latent and planar index pages."""
    cap_8m = DEFAULT_MAX_SHARD_BYTES
    expected_half = 4 << 20

    # Ratio-2 latent (64 * 288 = 18,432 B): 4 MiB // 18,432 = 227 sp/sub-slot.
    assert compute_ping_pong_chunk_geometry(cap_8m, 64 * 288, 2730) == (
        227,
        expected_half,
    )
    # Ratio-1 latent (128 * 288 = 36,864 B): 4 MiB // 36,864 = 113 sp/sub-slot.
    assert compute_ping_pong_chunk_geometry(cap_8m, 128 * 288, 683) == (
        113,
        expected_half,
    )
    # Ratio-2 planar index (64 * 68 = 4,352 B): 4 MiB // 4,352 = 963 sp/sub-slot.
    assert compute_ping_pong_chunk_geometry(cap_8m, 64 * 68, 2730) == (
        963,
        expected_half,
    )
    # Ratio-1 planar index (128 * 68 = 8,704 B): 4 MiB // 8,704 = 481 sp/sub-slot.
    assert compute_ping_pong_chunk_geometry(cap_8m, 128 * 68, 683) == (
        481,
        expected_half,
    )

    # Keyword arguments and max_superpages clamping.
    assert compute_ping_pong_chunk_geometry(
        shard_capacity=cap_8m, local_page_bytes=64 * 288, max_superpages=50
    ) == (50, expected_half)

    # compute_chunk_superpages returns full single-slot superpage capacity.
    assert (
        compute_chunk_superpages(
            shard_capacity=cap_8m, local_page_bytes=64 * 288, max_superpages=2730
        )
        == 455
    )
    assert (
        compute_chunk_superpages(
            shard_capacity=cap_8m, local_page_bytes=64 * 68, max_superpages=2730
        )
        == 1927
    )

    # 16-byte alignment when shard_capacity // 2 is not a multiple of 16.
    for lp in (16, 64, 4352, 18432):
        for cap in (
            2 * lp,
            2 * lp + 1,
            2 * lp + 15,
            2 * lp + 16,
            2 * lp + 31,
            3 * lp + 17,
        ):
            chunk_sp, stride = compute_ping_pong_chunk_geometry(cap, lp, 100)
            full_sp = cap // lp
            assert stride == ((cap // 2) & ~15)
            assert stride % 16 == 0
            assert stride >= lp
            assert 2 * stride <= cap
            assert chunk_sp >= 1
            assert chunk_sp * lp <= stride
            assert _kernel_staging_mode(cap, lp, chunk_sp, full_sp) == (full_sp, 0)
            assert _kernel_staging_mode(cap, lp, chunk_sp, full_sp + 1) == (
                chunk_sp,
                stride,
            )


def test_compute_ping_pong_chunk_geometry_tiny_buffer_single_slot_fallback():
    """Verify shard_capacity < 2 * local_page_bytes falls back to single-slot staging."""
    for lp in (16, 4096, 4352, 8704, 18432, 36864):
        for cap in (lp, lp + 15, lp + 16, 2 * lp - 16, 2 * lp - 1):
            if cap < lp or cap >= 2 * lp:
                continue
            chunk_sp, stride = compute_ping_pong_chunk_geometry(cap, lp, 32)
            assert stride == 0
            assert chunk_sp == compute_chunk_superpages(
                shard_capacity=cap, local_page_bytes=lp, max_superpages=32
            )
            assert chunk_sp == 1
            assert _kernel_staging_mode(cap, lp, chunk_sp, 2) == (1, 0)

    # Validation errors match compute_chunk_superpages.
    with pytest.raises(ValueError, match="shard_capacity"):
        compute_ping_pong_chunk_geometry(0, 16, 4)
    with pytest.raises(ValueError, match="local_page_bytes"):
        compute_ping_pong_chunk_geometry(4096, 12, 4)
    with pytest.raises(ValueError, match="exceeds shard_capacity"):
        compute_ping_pong_chunk_geometry(1024, 4096, 4)
    with pytest.raises(ValueError, match="max_superpages"):
        compute_ping_pong_chunk_geometry(4096, 16, 0)

    # Channel helper reflects ping-pong and tiny single-slot geometry.
    ch_8m = _make_cpu_channel(max_shard_bytes=DEFAULT_MAX_SHARD_BYTES)
    assert ch_8m.chunk_sp_for(local_page_bytes=64 * 288, max_superpages=2730) == 227
    assert ch_8m.chunk_sp_for(local_page_bytes=64 * 68, max_superpages=2730) == 963

    # Note _dcp_kv_reconstruct_layout aligns shard_capacity up to SCRATCH_ALIGN;
    # choose lp > shard_capacity // 2 so single-slot fallback activates on the channel.
    ch_tiny = _make_cpu_channel(max_shard_bytes=18432)
    lp_tiny = ch_tiny.shard_capacity
    assert ch_tiny.chunk_sp_for(local_page_bytes=lp_tiny, max_superpages=10) == 1
    assert compute_ping_pong_chunk_geometry(ch_tiny.shard_capacity, lp_tiny, 10) == (
        1,
        0,
    )

    # Kernel safety guard: active_sp <= 455 uses single full-slot chunk (2 barriers);
    # active_sp >= 456 activates double-buffered half-slot ping-pong when chunk_sp fits.
    assert _kernel_staging_mode(DEFAULT_MAX_SHARD_BYTES, 64 * 288, 227, 455) == (
        455,
        0,
    )
    assert _kernel_staging_mode(DEFAULT_MAX_SHARD_BYTES, 64 * 288, 227, 456) == (
        227,
        4 << 20,
    )
    assert _kernel_staging_mode(DEFAULT_MAX_SHARD_BYTES, 64 * 288, 455, 456) == (
        455,
        0,
    )


def test_blocks_override_validation_clamping_and_prepared_calls(monkeypatch):
    """Validate dynamic per-call blocks override on direct, plan-backed, and _run_prepared calls."""
    ch = _make_cpu_channel(rank=1, world_size=3, blocks=64, exchange_group=object())
    cache = torch.zeros((4, 4096), dtype=torch.uint8)
    pt = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    dst = torch.zeros((4 * 3 * 4096,), dtype=torch.uint8)
    s0 = torch.tensor([0], dtype=torch.int32)
    e0 = torch.tensor([2], dtype=torch.int32)

    seen_blocks: list[int] = []

    def recording_launcher(*_args, **kwargs):
        seen_blocks.append(kwargs["blocks"])

    # Direct calls: None -> channel default, smaller -> exact, larger -> clamped to self._blocks.
    for req_blocks, expected_blocks in (
        (None, 64),
        (1, 1),
        (16, 16),
        (64, 64),
        (65, 64),
        (128, 64),
        (10_000, 64),
    ):
        ch.reconstruct(
            cache,
            pt,
            dst,
            s0,
            e0,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            blocks=req_blocks,
            launcher=recording_launcher,
        )
        assert seen_blocks[-1] == expected_blocks

    # Invalid blocks inputs fail closed before invoking the launcher.
    before_invalid = len(seen_blocks)
    for bad_blocks in (True, False, 0, -1, -16, 16.0, "16"):
        with pytest.raises(ValueError, match="blocks must be a positive int or None"):
            ch.reconstruct(
                cache,
                pt,
                dst,
                s0,
                e0,
                max_superpages=4,
                local_page_bytes=4096,
                group_bytes=512,
                blocks=bad_blocks,  # type: ignore[arg-type]
                launcher=recording_launcher,
            )
    assert len(seen_blocks) == before_invalid

    # Prepared plan call path: one prepared plan serves both full-grid and small-grid calls.
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _grp: [0, 1, 2])
    plan_launcher = Mock(__b12x_programs__=())
    monkeypatch.setattr(owner_prep, "compile_owner_surface", lambda *a: plan_launcher)
    monkeypatch.setattr(owner_prep, "load_programs", lambda x: x)

    declared = ch.plan(
        cache,
        pt,
        dst,
        s0,
        e0,
        max_superpages=4,
        local_page_bytes=4096,
        group_bytes=512,
    )
    state = declared._materialize(None, _CPU_DEVICE_SPEC)
    monkeypatch.setattr(recon_mod, "require_prepared", lambda _p, _k, _d: state)

    ch.reconstruct(
        cache,
        pt,
        dst,
        s0,
        e0,
        max_superpages=4,
        local_page_bytes=4096,
        group_bytes=512,
        blocks=16,
        plan=declared,
    )
    assert plan_launcher.call_args.kwargs["blocks"] == 16

    ch.reconstruct(
        cache,
        pt,
        dst,
        s0,
        e0,
        max_superpages=4,
        local_page_bytes=4096,
        group_bytes=512,
        blocks=256,
        plan=declared,
    )
    assert plan_launcher.call_args.kwargs["blocks"] == 64

    ch.reconstruct(
        cache,
        pt,
        dst,
        s0,
        e0,
        max_superpages=4,
        local_page_bytes=4096,
        group_bytes=512,
        plan=declared,
    )
    assert plan_launcher.call_args.kwargs["blocks"] == 64

    # _run_prepared also forwards and clamps blocks cleanly.
    ch._run_prepared(
        state,
        cache,
        pt,
        dst,
        s0,
        e0,
        max_superpages=4,
        local_page_bytes=4096,
        group_bytes=512,
        blocks=12,
    )
    assert plan_launcher.call_args.kwargs["blocks"] == 12


def test_compile_spec_version_and_kernel_has_single_exit(monkeypatch):
    """Verify compile_spec schema version and AST invariants on _DCPKVReconstructLaunch."""
    from b12x.comm.pcie import _dcp_kv_reconstruct_cute as cute_mod

    specs = []

    def fake_compile(_launch, *_args, compile_spec=None, **_kwargs):
        specs.append(compile_spec)
        return lambda *_a: None

    monkeypatch.setattr(cute_mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(cute_mod, "current_cuda_stream", lambda: 0)
    _get_compiled_dcp_kv_reconstruct.cache_clear()
    try:
        _get_compiled_dcp_kv_reconstruct(
            world_size=3, rank=0, threads=256, bounds_i64=False, planar_index=False
        )
    finally:
        _get_compiled_dcp_kv_reconstruct.cache_clear()

    assert len(specs) == 1
    assert '"comm.pcie.dcp_kv_reconstruct"' in specs[0].json_key
    assert ",3," in specs[0].json_key or "3" in str(specs[0].version)

    # Confirm AST invariants: zero early returns, required PTX intrinsics, 3 world_size<=4 gates.
    pcie_dir = Path(pcie.__file__).resolve().parent
    src = (pcie_dir / "_dcp_kv_reconstruct_cute.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="_dcp_kv_reconstruct_cute.py")
    assert "while base < active_sp:" in src
    assert "sub_slot = sub_slot ^ Int32(1)" in src
    assert src.count("if cutlass.const_expr(self._world_size <= 4):") == 3
    for cls_node in ast.walk(tree):
        if (
            isinstance(cls_node, ast.ClassDef)
            and cls_node.name == "_DCPKVReconstructLaunch"
        ):
            for fn_node in cls_node.body:
                if isinstance(fn_node, ast.FunctionDef) and fn_node.name == "kernel":
                    assert [
                        n for n in ast.walk(fn_node) if isinstance(n, ast.Return)
                    ] == []


@pytest.mark.parametrize("world_size", (2, 3, 4))
@pytest.mark.parametrize(
    "planar_index,local_page_bytes,group_bytes",
    [
        (False, 64 * 288, 8 * 288),
        (False, 128 * 288, 16 * 288),
        (True, 64 * 68, 8 * 68),
        (True, 128 * 68, 16 * 68),
    ],
)
@pytest.mark.parametrize("bounds_dtype", (torch.int32, torch.int64))
def test_ping_pong_multi_chunk_trace_and_bit_exact_parity(
    world_size: int,
    planar_index: bool,
    local_page_bytes: int,
    group_bytes: int,
    bounds_dtype: torch.dtype,
):
    """Simulate multi-chunk ping-pong execution with staggered overlap and check bit-exact parity."""
    torch.manual_seed(9000 + world_size * 53 + local_page_bytes)
    max_superpages = 15
    num_pages = 20
    # 4 local pages per shard -> 2 half-slots of 2 pages each -> ping-pong with chunk_sp=2.
    max_shard_bytes = 4 * local_page_bytes
    layout = _dcp_kv_reconstruct_layout(
        max_shard_bytes=max_shard_bytes, world_size=world_size
    )
    staging_slabs = [
        torch.zeros(layout.staging_bytes, dtype=torch.uint8) for _ in range(world_size)
    ]
    staging_ptrs = tuple(int(s.data_ptr()) for s in staging_slabs)
    signal_ptrs = tuple(0x3000_0000 + r * 0x0010_0000 for r in range(world_size))
    channels = [
        PCIeDCPKVReconstruct(
            rank=r,
            world_size=world_size,
            device="cpu",
            max_shard_bytes=max_shard_bytes,
            signal_ptrs=signal_ptrs,
            staging_ptrs=staging_ptrs,
            blocks=32,
            threads=128,
        )
        for r in range(world_size)
    ]
    rank_caches = [
        torch.randint(0, 256, (num_pages, local_page_bytes), dtype=torch.uint8)
        for _ in range(world_size)
    ]
    rank_page_tables = []
    for _ in range(world_size):
        perm = torch.randperm(num_pages, dtype=torch.int32)[:max_superpages]
        perm[4] = -1
        rank_page_tables.append(perm.unsqueeze(0).contiguous())

    # Carry CTA barrier epochs across consecutive calls with alternating blocks=16 / blocks=32
    # and empty, 1-chunk, 2-chunk, 3-chunk, and 6-chunk windows.
    cta_epochs = [[0] * 32 for _ in range(world_size)]
    scenarios = [
        (0, 0, 16),  # empty -> 0 barriers
        (7, 7, 32),  # empty mid-range -> 0 barriers
        (9, 3, 16),  # inverted empty -> 0 barriers
        (-4, -1, 16),  # clamped empty -> 0 barriers
        (0, 1, 16),  # 1 chunk -> 1 + 1 = 2 barriers
        (0, 4, 32),  # 2 chunks -> 1 + 2 = 3 barriers, sub-slots [0, 1]
        (1, 7, 16),  # 3 chunks -> 1 + 3 = 4 barriers, sub-slots [0, 1, 0]
        (2, 13, 64),  # 6 chunks (blocks clamped 64->32) -> 1 + 6 = 7 barriers
        (0, 15, None),  # full range -> default blocks=32
    ]

    for s_val, e_val, req_blocks in scenarios:
        sentinel = torch.full(
            (max_superpages * world_size * local_page_bytes,),
            0x5A,
            dtype=torch.uint8,
        )
        rank_dsts = [sentinel.clone() for _ in range(world_size)]
        start_sp = torch.tensor([s_val], dtype=bounds_dtype)
        end_sp = torch.tensor([e_val], dtype=bounds_dtype)

        stats = _simulate_ping_pong_kernel(
            channels,
            staging_slabs,
            rank_caches,
            rank_page_tables,
            rank_dsts,
            start_sp,
            end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
            planar_index=planar_index,
            blocks=req_blocks,
            prior_cta_epochs=cta_epochs,
        )
        expected_blocks = 32 if req_blocks is None else min(req_blocks, 32)
        assert stats["launch_blocks"] == expected_blocks

        s_clamped = max(0, min(max_superpages, s_val))
        e_clamped = max(0, min(max_superpages, e_val))
        active = max(0, e_clamped - s_clamped)
        full_chunk_sp = layout.shard_capacity // local_page_bytes
        n_chunks = len(stats["chunk_sizes"])
        if active == 0:
            assert n_chunks == 0
            assert stats["sub_slot_stride"] == 0
            assert stats["barriers_executed"] == 0
            assert stats["trace"] == []
        elif active <= full_chunk_sp:
            # Single-chunk full-slot path: 1 chunk and 2 barriers (zero ping-pong split).
            assert n_chunks == 1
            assert stats["chunk_sizes"] == [active]
            assert stats["sub_slot_stride"] == 0
            assert stats["barriers_executed"] == 2
            assert stats["sub_slots_used"] == [0]
            assert stats["trace"][0] == ("single_slot_entry_barrier", 0)
        else:
            # Multi-chunk ping-pong path: 1 pre-loop entry barrier + 1 mid barrier per half-slot.
            assert stats["sub_slot_stride"] == ((layout.shard_capacity // 2) & ~15)
            assert stats["sub_slot_stride"] > 0
            assert sum(stats["chunk_sizes"]) == active
            assert stats["barriers_executed"] == 1 + n_chunks
            assert stats["sub_slots_used"] == [i & 1 for i in range(n_chunks)]
            assert stats["trace"][0] == ("pre_loop_entry_barrier", None)
            assert all(ev[0] != "single_slot_entry_barrier" for ev in stats["trace"])

        expected = dcp_kv_reconstruct_reference(
            rank_caches,
            rank_page_tables,
            start_sp=start_sp,
            end_sp=end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
            initial_dst=sentinel,
            planar_index=planar_index,
        ).reshape(-1)
        for r in range(world_size):
            assert torch.equal(rank_dsts[r], expected)


def test_tiny_single_slot_fallback_simulation_barriers_and_parity():
    """Verify tiny shard_capacity < 2 * local_page_bytes uses single-slot 2*N barriers and is bit-exact."""
    torch.manual_seed(20261226)
    world_size = 3
    # Choose local_page_bytes == shard_capacity (after SCRATCH_ALIGN) so 1 page fits per slot.
    probe_layout = _dcp_kv_reconstruct_layout(
        max_shard_bytes=18432, world_size=world_size
    )
    local_page_bytes = probe_layout.shard_capacity
    group_bytes = local_page_bytes // 8
    assert local_page_bytes % 16 == 0 and group_bytes % 16 == 0
    max_superpages = 5
    num_pages = 8

    staging_slabs = [
        torch.zeros(probe_layout.staging_bytes, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    staging_ptrs = tuple(int(s.data_ptr()) for s in staging_slabs)
    signal_ptrs = tuple(0x4000_0000 + r * 0x0010_0000 for r in range(world_size))
    channels = [
        PCIeDCPKVReconstruct(
            rank=r,
            world_size=world_size,
            device="cpu",
            max_shard_bytes=18432,
            signal_ptrs=signal_ptrs,
            staging_ptrs=staging_ptrs,
            blocks=16,
            threads=128,
        )
        for r in range(world_size)
    ]
    rank_caches = [
        torch.randint(0, 256, (num_pages, local_page_bytes), dtype=torch.uint8)
        for _ in range(world_size)
    ]
    rank_page_tables = [
        torch.randperm(num_pages, dtype=torch.int32)[:max_superpages]
        .unsqueeze(0)
        .contiguous()
        for _ in range(world_size)
    ]

    # Empty range still runs 0 barriers in single-slot fallback.
    sentinel = torch.full(
        (max_superpages * world_size * local_page_bytes,), 0xC3, dtype=torch.uint8
    )
    empty_dsts = [sentinel.clone() for _ in range(world_size)]
    empty_stats = _simulate_ping_pong_kernel(
        channels,
        staging_slabs,
        rank_caches,
        rank_page_tables,
        empty_dsts,
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        max_superpages=max_superpages,
        local_page_bytes=local_page_bytes,
        group_bytes=group_bytes,
    )
    assert empty_stats["sub_slot_stride"] == 0
    assert empty_stats["barriers_executed"] == 0
    for r in range(world_size):
        assert torch.equal(empty_dsts[r], sentinel)

    # Active 4-superpage range runs 4 chunks x 2 barriers = 8 barriers on sub-slot 0.
    active_dsts = [sentinel.clone() for _ in range(world_size)]
    stats = _simulate_ping_pong_kernel(
        channels,
        staging_slabs,
        rank_caches,
        rank_page_tables,
        active_dsts,
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([5], dtype=torch.int32),
        max_superpages=max_superpages,
        local_page_bytes=local_page_bytes,
        group_bytes=group_bytes,
        blocks=8,
    )
    assert stats["sub_slot_stride"] == 0
    assert stats["chunk_sp"] == 1
    assert stats["chunk_sizes"] == [1, 1, 1, 1]
    assert stats["sub_slots_used"] == [0, 0, 0, 0]
    assert stats["barriers_executed"] == 8
    assert stats["launch_blocks"] == 8
    assert all(ev[0] != "pre_loop_entry_barrier" for ev in stats["trace"])

    expected = dcp_kv_reconstruct_reference(
        rank_caches,
        rank_page_tables,
        start_sp=1,
        end_sp=5,
        max_superpages=max_superpages,
        local_page_bytes=local_page_bytes,
        group_bytes=group_bytes,
        initial_dst=sentinel,
    ).reshape(-1)
    for r in range(world_size):
        assert torch.equal(active_dsts[r], expected)


def test_reconstruct_rejects_bounds_dst_overlap_prepare_blocks_and_compile_guard(
    monkeypatch,
):
    """Verify bounds-vs-dst overlap rejection, prepare(blocks=...) forwarding, and compile guard."""
    ch = _make_cpu_channel(rank=0, world_size=3, blocks=64, exchange_group=object())
    cache = torch.zeros((4, 4096), dtype=torch.uint8)
    pt = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    dst = torch.zeros((4 * 3 * 4096,), dtype=torch.uint8)
    s0 = torch.tensor([0], dtype=torch.int32)
    e0 = torch.tensor([2], dtype=torch.int32)

    # 1. dst overlapping start_sp or end_sp fails closed (both int32 and int64 bounds).
    with pytest.raises(ValueError, match="overlaps start_sp"):
        ch.reconstruct(
            cache,
            pt,
            dst,
            dst[:4].view(torch.int32),
            e0,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            launcher=lambda *a, **kw: None,
        )
    with pytest.raises(ValueError, match="overlaps end_sp"):
        ch.reconstruct(
            cache,
            pt,
            dst,
            s0,
            dst[16:20].view(torch.int32),
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            launcher=lambda *a, **kw: None,
        )
    with pytest.raises(ValueError, match="overlaps end_sp"):
        ch.reconstruct(
            cache,
            pt,
            dst,
            torch.tensor([0], dtype=torch.int64),
            dst[32:40].view(torch.int64),
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            launcher=lambda *a, **kw: None,
        )

    # 2. prepare() validates blocks and forwards blocks into prepared_call -> _run_prepared.
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _grp: [0, 1, 2])
    plan_launcher = Mock(__b12x_programs__=())
    monkeypatch.setattr(owner_prep, "compile_owner_surface", lambda *a: plan_launcher)
    monkeypatch.setattr(owner_prep, "load_programs", lambda x: x)

    class _FakeSession:
        def __init__(self):
            self.requests = []

        def prepare(self, requests, coordinator=None):
            del coordinator
            for req in requests:
                self.requests.append(req)
                state = req.plan._materialize(None, _CPU_DEVICE_SPEC)
                call = req.prepare_call(state)
                call.run()

    session = _FakeSession()
    for bad_blocks in (0, -4, True, False, 8.5):
        with pytest.raises(ValueError, match="blocks must be a positive int or None"):
            ch.prepare(
                session,
                cache,
                pt,
                dst,
                s0,
                e0,
                name="bad",
                max_superpages=4,
                local_page_bytes=4096,
                group_bytes=512,
                blocks=bad_blocks,  # type: ignore[arg-type]
            )

    ch.prepare(
        session,
        cache,
        pt,
        dst,
        s0,
        e0,
        name="prefetch_16",
        max_superpages=4,
        local_page_bytes=4096,
        group_bytes=512,
        blocks=16,
    )
    assert plan_launcher.call_args.kwargs["blocks"] == 16

    ch.prepare(
        session,
        cache,
        pt,
        dst,
        s0,
        e0,
        name="clamped_256",
        max_superpages=4,
        local_page_bytes=4096,
        group_bytes=512,
        blocks=256,
    )
    assert plan_launcher.call_args.kwargs["blocks"] == 64

    # 3. _is_current_stream_capturing short-circuits under torch.compiler.is_compiling().
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        recon_mod,
        "_raw_is_current_stream_capturing",
        lambda _dev: (_ for _ in ()).throw(
            AssertionError("must not query CUDA during compile")
        ),
    )
    assert recon_mod._is_current_stream_capturing(torch.device("cuda", 0)) is False


@pytest.mark.parametrize("world_size", (3, 8))
@pytest.mark.parametrize("planar_index", (False, True))
@pytest.mark.parametrize("bounds_i64", (False, True))
def test_dcp_kv_reconstruct_cute_kernel_compiles_offline_sm120a_without_gpu(
    world_size: int,
    planar_index: bool,
    bounds_i64: bool,
):
    """Compile _DCPKVReconstructLaunch offline for sm_120a across world_size, planar_index, bounds_i64."""
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int32, Int64, Uint8, Uint32

    from b12x._lib.utils.pointers import make_ptr
    from b12x.comm.pcie._dcp_kv_reconstruct_cute import _MAX_PEERS

    launch = _DCPKVReconstructLaunch(
        world_size=world_size,
        rank=1,
        threads=256,
        bounds_i64=bounds_i64,
        planar_index=planar_index,
    )
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    i32_ptr = make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
    bounds_dtype = Int64 if bounds_i64 else Int32
    bounds_ptr = make_ptr(
        bounds_dtype,
        16,
        cute.AddressSpace.gmem,
        assumed_align=8 if bounds_i64 else 4,
    )
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    sample_page_bytes = 8704 if planar_index else 18432
    sample_group_bytes = 1088 if planar_index else 2304

    compiled = cute.compile(
        launch,
        u8_ptr,
        i32_ptr,
        u8_ptr,
        bounds_ptr,
        bounds_ptr,
        *(u8_ptr for _ in range(_MAX_PEERS)),
        *(u32_ptr for _ in range(_MAX_PEERS)),
        1,
        1,
        sample_page_bytes,
        sample_group_bytes,
        8,
        1,
        8 << 20,
        1,
        cuda.CUstream(0),
        options="--gpu-arch sm_120a --opt-level 3",
        no_jit_engine=True,
    )
    assert compiled is not None
