"""CPU-only unit & multi-CTA simulation tests for deduplicated PCIeDCPKVGather."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import torch

from b12x.comm.pcie import _dcp_kv_gather_cute as gather_cute_mod
from b12x.comm.pcie._dcp_kv_gather_cute import (
    _DCPKVGatherDedupLaunch,
    _get_compiled_kv_gather_dedup,
)
from b12x.comm.pcie.pcie_dcp_kv_gather import (
    DCP_DEDUP_INVALID_KEY,
    DCP_DEDUP_OFF_BITS,
    DCP_DEDUP_OFF_MASK,
    DCP_DEDUP_OOB_BIT,
    DCP_DEDUP_OWNER_SHIFT,
    DCP_DEDUP_PAGE_MASK,
    DCP_DEDUP_U32_INVALID_KEY,
    DCP_DEDUP_U32_MAX_OFF,
    DCP_DEDUP_U32_MAX_PAGES,
    DCP_DEDUP_U32_OWNER_SHIFT,
    DCP_DEDUP_U32_WIDE_MAX_PAGES,
    DCP_DEDUP_U32_WIDE_OOB_BIT,
    DCP_DEDUP_U32_WIDE_OWNER_SHIFT,
    NVFP4_LATENT_RECORD_BYTES,
    PCIeDCPKVGather,
    as_compressed_mla_kv_view,
    can_use_u32_physical_key,
    compact_dcp_l20_delta_gpu,
    compact_dcp_physical_keys_gpu,
    compact_dcp_physical_keys_hash_cute,
    compact_encoded_dcp_keys_gpu,
    compute_gather_dedup_launch_config,
    encode_dcp_physical_keys_gpu,
    kv_gather_dedup_reference,
    kv_gather_reference,
    resolve_u32_key_layout,
    u32_max_pages_for_world_size,
    warmup_dcp_dedup_hash_cute,
)


def _materialize_mla_view(
    mla_kv_view: torch.Tensor,
    scratch_indices: torch.Tensor,
    *,
    indexed_page_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    rec_bytes = int(mla_kv_view.shape[1]) // indexed_page_size
    paged = mla_kv_view.contiguous().view(
        int(mla_kv_view.shape[0]), indexed_page_size, rec_bytes
    )
    rows, topk = (int(v) for v in scratch_indices.shape)
    out = torch.zeros((rows, topk, rec_bytes), dtype=torch.uint8)
    idx = scratch_indices.to(torch.int64)
    valid = idx >= 0
    if bool(valid.any()):
        v = idx[valid]
        out[valid] = paged[v // indexed_page_size, v % indexed_page_size]
    return out, valid


def _make_shared_prefix_fixture(
    *,
    world_size: int,
    num_requests: int,
    shared_pages: int,
    private_pages: int,
    local_page_records: int,
    record_bytes: int = NVFP4_LATENT_RECORD_BYTES,
    seed: int = 101,
) -> tuple[torch.Tensor, list[torch.Tensor], int]:
    """Create replicated superpage page_table with shared prefix + disjoint private pages."""
    page_width = shared_pages + private_pages
    total_pages = shared_pages + num_requests * private_pages + 2
    pt = torch.full((num_requests, page_width), -1, dtype=torch.int32)
    for req in range(num_requests):
        for p in range(shared_pages):
            pt[req, p] = p
        for p in range(private_pages):
            pt[req, shared_pages + p] = shared_pages + req * private_pages + p
    gen = torch.Generator().manual_seed(seed)
    caches = [
        torch.randint(
            1,
            255,
            (total_pages, local_page_records, record_bytes),
            generator=gen,
            dtype=torch.uint8,
        )
        for _ in range(world_size)
    ]
    return pt, caches, total_pages


def _simulate_dedup_kernel_cpu(
    unique_keys: torch.Tensor,
    rank_offsets: torch.Tensor,
    unique_count: torch.Tensor,
    rank_caches: list[torch.Tensor],
    *,
    total_slots: int,
    dst_slot_offset: int,
    record_bytes: int,
    blocks: int,
    threads: int,
    initial_fill: int = 0xCC,
) -> tuple[list[torch.Tensor], list[int]]:
    """Faithfully simulate _DCPKVGatherDedupLaunch CTA slicing, key decode, SMEM tiles & barrier."""
    world_size = len(rank_caches)
    max_unique = int(unique_keys.shape[0])
    target_tile_bytes = 9216 if threads >= 256 else 4608
    max_tile_recs = 32 if threads >= 256 else 16
    tile_recs_max = max(1, min(max_tile_recs, target_tile_bytes // record_bytes))

    peer_slabs = [
        torch.full((total_slots, record_bytes), initial_fill, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    peer_write_counts = [
        torch.zeros((total_slots,), dtype=torch.int32) for _ in range(world_size)
    ]
    barrier_arrivals = [0] * world_size

    u_total = max(0, min(int(unique_count.reshape(()).item()), max_unique))
    dst_off = max(0, int(dst_slot_offset))

    for self_rank in range(world_size):
        cache = rank_caches[self_rank]
        if cache.ndim == 2:
            max_recs = int(cache.shape[1]) // record_bytes
            cache_pages = cache[:, : max_recs * record_bytes].view(
                int(cache.shape[0]), max_recs, record_bytes
            )
        else:
            max_recs = int(cache.shape[1])
            cache_pages = cache
        num_pages = int(cache_pages.shape[0])

        u_start = max(0, min(int(rank_offsets[self_rank].item()), u_total))
        u_end = max(u_start, min(int(rank_offsets[self_rank + 1].item()), u_total))
        if dst_off >= total_slots:
            u_end = u_start
        else:
            max_end = total_slots - dst_off
            u_end = min(u_end, max_end)
            u_start = min(u_start, u_end)
        n_self = u_end - u_start

        for bidx in range(blocks):
            ord_start = 0
            ord_end = 0
            if n_self > 0:
                per_cta_raw = (n_self + blocks - 1) // blocks
                per_cta = ((per_cta_raw + 3) // 4) * 4
                ord_start = min(n_self, bidx * per_cta)
                ord_end = min(n_self, ord_start + per_cta)

            tile_base = ord_start
            while tile_base < ord_end:
                tile_recs = min(tile_recs_max, ord_end - tile_base)
                s_tile = torch.zeros((tile_recs, record_bytes), dtype=torch.uint8)
                for i in range(tile_recs):
                    key = int(unique_keys[u_start + tile_base + i].item())
                    if 0 <= key < DCP_DEDUP_INVALID_KEY:
                        owner = (key >> DCP_DEDUP_OWNER_SHIFT) & 0x1F
                        oob = (key >> DCP_DEDUP_OOB_BIT) & 1
                        if owner == self_rank and oob == 0:
                            phys = (key >> DCP_DEDUP_OFF_BITS) & DCP_DEDUP_PAGE_MASK
                            off = key & DCP_DEDUP_OFF_MASK
                            if 0 <= phys < num_pages and 0 <= off < max_recs:
                                s_tile[i].copy_(cache_pages[phys, off])

                dst0 = dst_off + u_start + tile_base
                dst1 = dst0 + tile_recs
                for step in range(1, world_size):
                    peer = (self_rank + step) % world_size
                    peer_slabs[peer][dst0:dst1].copy_(s_tile)
                    peer_write_counts[peer][dst0:dst1] += 1
                peer_slabs[self_rank][dst0:dst1].copy_(s_tile)
                peer_write_counts[self_rank][dst0:dst1] += 1
                tile_base += tile_recs

            # Every CTA unconditionally hits final block_pair_barrier.
            barrier_arrivals[self_rank] += 1

    # Verify zero write races across all (rank, bidx) pairs on every peer buffer.
    for peer in range(world_size):
        assert int(peer_write_counts[peer].max().item()) <= 1
    return peer_slabs, barrier_arrivals


def test_u32_and_i64_compaction_bit_exact_parity():
    """Verify 31-bit int32 fast path and 64-bit int64 compaction produce identical outputs."""
    world_size = 3
    rows, topk = 12, 64
    group_records, local_page_records = 16, 128
    pt, caches, num_pages = _make_shared_prefix_fixture(
        world_size=world_size,
        num_requests=4,
        shared_pages=2,
        private_pages=1,
        local_page_records=local_page_records,
        seed=42,
    )
    # Inject unallocated physical page (-1) and out-of-range page (>= num_pages).
    pt[1, 2] = -1
    pt[2, 2] = num_pages + 5

    gen = torch.Generator().manual_seed(99)
    global_recs = (2 + 1) * world_size * local_page_records
    shared = torch.randperm(
        2 * world_size * local_page_records, generator=gen, dtype=torch.int32
    )[:40]
    gi = torch.empty((rows, topk), dtype=torch.int32)
    for r in range(rows):
        priv = (
            2 * world_size * local_page_records
            + torch.randperm(
                world_size * local_page_records, generator=gen, dtype=torch.int32
            )[:24]
        )
        gi[r] = torch.cat((shared, priv))
    gi[0, :8] = -1
    gi[5, :] = -1  # all-invalid row
    gi[3, 0] = global_recs + 500  # OOB local_page -> oob_zero=1
    req_ids = torch.tensor(
        [0, 0, 0, 1, 1, 2, 2, 2, 3, 3, -1, 7], dtype=torch.int32
    )  # includes neg & pos OOB

    assert can_use_u32_physical_key(
        world_size=world_size,
        num_pages=num_pages,
        local_page_records=local_page_records,
    )
    res_u32 = compact_dcp_physical_keys_gpu(
        gi,
        pt,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_ids,
        num_pages=num_pages,
        slot_offset=64,
        prefer_u32=True,
    )
    res_i64 = compact_dcp_physical_keys_gpu(
        gi,
        pt,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_ids,
        num_pages=num_pages,
        slot_offset=64,
        prefer_u32=False,
    )
    assert torch.equal(res_u32.unique_keys, res_i64.unique_keys)
    assert torch.equal(res_u32.unique_count, res_i64.unique_count)
    assert torch.equal(res_u32.total_unique, res_i64.total_unique)
    assert torch.equal(res_u32.rank_offsets, res_i64.rank_offsets)
    assert torch.equal(res_u32.scratch_indices, res_i64.scratch_indices)
    assert torch.equal(res_u32.overflow, res_i64.overflow)
    assert not bool(res_u32.overflow.item())
    assert int(res_u32.unique_count.item()) < rows * topk

    # Verify overflow handling when max_unique < total_unique.
    over = compact_dcp_physical_keys_gpu(
        gi,
        pt,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_ids,
        num_pages=num_pages,
        max_unique=8,
        prefer_u32=True,
    )
    assert bool(over.overflow.item()) is True
    assert int(over.unique_count.item()) == 0
    assert int(over.total_unique.item()) == int(res_u32.total_unique.item())
    assert over.rank_offsets.tolist() == [0, 0, 0, 0]
    assert bool((over.unique_keys == DCP_DEDUP_INVALID_KEY).all())
    assert bool((over.scratch_indices == -1).all())


@pytest.mark.parametrize("empty_rank", [None, 0, 1, 2, "all"])
def test_dedup_kernel_simulation_matches_baseline_and_handles_empty_ranks(empty_rank):
    """Simulate _DCPKVGatherDedupLaunch across CTAs & ranks, verifying 0.0 parity & barrier safety."""
    world_size = 3
    rows, topk = 8, 64
    group_records, local_page_records = 8, 64
    pt, caches, num_pages = _make_shared_prefix_fixture(
        world_size=world_size,
        num_requests=4,
        shared_pages=2,
        private_pages=1,
        local_page_records=local_page_records,
        seed=2026,
    )
    pt[0, 0] = -1  # OOB zero record in shared prefix
    rank_pts = [pt.clone() for _ in range(world_size)]
    req_ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, -1], dtype=torch.int32)

    gen = torch.Generator().manual_seed(777)
    max_g = 3 * world_size * local_page_records
    gi = torch.randint(0, max_g, (rows, topk), generator=gen, dtype=torch.int32)
    gi[1, :10] = -1
    if empty_rank == "all":
        gi.fill_(-1)
    elif empty_rank is not None:
        owners = (gi.clamp_min(0) // group_records) % world_size
        gi = torch.where(owners == empty_rank, torch.full_like(gi, -1), gi)

    plan = compact_dcp_physical_keys_gpu(
        gi,
        pt,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_ids,
        num_pages=num_pages,
        prefer_u32=True,
    )
    if empty_rank == "all":
        assert plan.rank_offsets.tolist() == [0, 0, 0, 0]
    elif empty_rank is not None:
        assert int(plan.rank_offsets[empty_rank].item()) == int(
            plan.rank_offsets[empty_rank + 1].item()
        )

    threads, blocks = compute_gather_dedup_launch_config(
        max_unique=rows * topk, world_size=world_size
    )
    peer_slabs, arrivals = _simulate_dedup_kernel_cpu(
        plan.unique_keys,
        plan.rank_offsets,
        plan.unique_count,
        caches,
        total_slots=rows * topk,
        dst_slot_offset=0,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
        blocks=blocks,
        threads=threads,
        initial_fill=0xCC,
    )
    # CRITICAL: every rank's every CTA must arrive at block_pair_barrier even if u_end == u_start!
    assert arrivals == [blocks] * world_size

    ref_dedup_slab = kv_gather_dedup_reference(
        plan.unique_keys,
        plan.rank_offsets,
        plan.unique_count,
        caches,
        total_slots=rows * topk,
        dst_slot_offset=0,
        initial_buffer=torch.full(
            (rows * topk, NVFP4_LATENT_RECORD_BYTES), 0xCC, dtype=torch.uint8
        ),
    )
    for r in range(world_size):
        assert torch.equal(peer_slabs[r], ref_dedup_slab)

    # Compare materialized MLA rows bit-for-bit against baseline kv_gather_reference!
    base_kv, base_idx = kv_gather_reference(
        gi,
        caches,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_ids,
    )
    base_mat, base_valid = _materialize_mla_view(
        as_compressed_mla_kv_view(base_kv, indexed_page_size=64), base_idx
    )
    dedup_mla = as_compressed_mla_kv_view(
        peer_slabs[0].view(rows, topk, NVFP4_LATENT_RECORD_BYTES), indexed_page_size=64
    )
    dedup_mat, dedup_valid = _materialize_mla_view(dedup_mla, plan.scratch_indices)
    assert torch.equal(dedup_valid, base_valid)
    assert torch.equal(dedup_mat, base_mat)


def test_l20_carry_3zone_and_overflow_fallback_bit_exact():
    """Verify single-sort L20 carry delta + 3-zone slab + Slot-0 overflow fallback parity."""
    world_size = 3
    rows, topk = 8, 64
    slot_cap = rows * topk  # 512
    base_offset = slot_cap  # 512 (Slot 1)
    base_cap = 256
    delta_cap = 128
    delta0_offset = base_offset + base_cap  # 768
    delta1_offset = delta0_offset + delta_cap  # 896
    total_slots = 2 * slot_cap  # 1024
    group_records, local_page_records = 16, 128

    pt, caches, num_pages = _make_shared_prefix_fixture(
        world_size=world_size,
        num_requests=4,
        shared_pages=2,
        private_pages=1,
        local_page_records=local_page_records,
        seed=515,
    )
    rank_pts = [pt.clone() for _ in range(world_size)]
    req_ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int32)
    gen = torch.Generator().manual_seed(616)

    # L20 base: 48 shared + 4*8 private = 80 unique (<= base_cap=256).
    shared_pool = torch.randperm(
        2 * world_size * local_page_records, generator=gen, dtype=torch.int32
    )
    l20_shared = shared_pool[:48]
    l20_gi = torch.empty((rows, topk), dtype=torch.int32)
    l24_gi = torch.empty((rows, topk), dtype=torch.int32)  # partial overlap (carry hit)
    l28_gi = l20_gi.clone()  # 100% overlap -> 0 misses!
    l32_gi = torch.empty(
        (rows, topk), dtype=torch.int32
    )  # > delta_cap misses -> Slot-0 fallback!
    for req in range(4):
        p0 = 2 * world_size * local_page_records + torch.arange(16, dtype=torch.int32)
        row20 = torch.cat((l20_shared, p0))
        l20_gi[2 * req] = row20
        l20_gi[2 * req + 1] = row20

        # L24 keeps 40 of L20's shared + 8 new shared + 16 private (8 new)
        p24 = 2 * world_size * local_page_records + torch.arange(
            8, 24, dtype=torch.int32
        )
        row24 = torch.cat((l20_shared[:40], shared_pool[48:56], p24))
        l24_gi[2 * req] = row24
        l24_gi[2 * req + 1] = row24

        # L32 selects 40 unique private + 24 disjoint shared -> 4*40 + 24 = 184 misses > 128!
        p32 = 2 * world_size * local_page_records + torch.arange(
            24, 64, dtype=torch.int32
        )
        row32 = torch.cat((shared_pool[56:80], p32))
        l32_gi[2 * req] = row32
        l32_gi[2 * req + 1] = row32
    l28_gi = l20_gi.clone()
    l24_gi[0, -1] = -1

    # Step 0: L20 base into Zone B [512, 768)
    base_plan = compact_dcp_physical_keys_gpu(
        l20_gi,
        pt,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_ids,
        num_pages=num_pages,
        max_unique=slot_cap,
        slot_offset=base_offset,
    )
    carry_valid = (base_plan.total_unique <= base_cap) & (~base_plan.overflow)
    assert bool(carry_valid.item()) is True
    base_unique_keys = base_plan.unique_keys[:base_cap].contiguous()
    base_count = base_plan.unique_count

    slab = torch.full((total_slots, NVFP4_LATENT_RECORD_BYTES), 0xDD, dtype=torch.uint8)
    slab = kv_gather_dedup_reference(
        base_plan.unique_keys,
        base_plan.rank_offsets,
        base_plan.unique_count,
        caches,
        total_slots=total_slots,
        dst_slot_offset=base_offset,
        initial_buffer=slab,
    )

    for layer_name, gi, delta_off, exp_carry, exp_zero_xfer in (
        ("L24_partial_carry", l24_gi, delta0_offset, True, False),
        ("L28_full_hit_zero_xfer", l28_gi, delta1_offset, True, True),
        ("L32_delta_overflow_fallback", l32_gi, delta0_offset, False, False),
    ):
        dres = compact_dcp_l20_delta_gpu(
            gi,
            pt,
            base_unique_keys,
            base_count,
            carry_valid,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            base_offset=base_offset,
            delta_offset=delta_off,
            delta_cap=delta_cap,
            fallback_offset=0,
            slot_capacity=slot_cap,
            request_ids=req_ids,
            num_pages=num_pages,
        )
        assert bool(dres.used_carry.item()) is exp_carry, layer_name
        if exp_zero_xfer:
            assert int(dres.active_unique_count.item()) == 0
            assert dres.active_rank_offsets.tolist() == [0, 0, 0, 0]
        if not exp_carry:
            assert bool(dres.delta_overflow.item()) is True
            assert int(dres.active_dst_offset.item()) == 0
        else:
            assert int(dres.active_dst_offset.item()) == delta_off

        slab = kv_gather_dedup_reference(
            dres.active_unique_keys,
            dres.active_rank_offsets,
            dres.active_unique_count,
            caches,
            total_slots=total_slots,
            dst_slot_offset=dres.active_dst_offset,
            initial_buffer=slab,
        )
        mla_slab = as_compressed_mla_kv_view(
            slab.view(2 * rows, topk, NVFP4_LATENT_RECORD_BYTES), indexed_page_size=64
        )
        got_mat, got_valid = _materialize_mla_view(mla_slab, dres.scratch_indices)

        base_kv, base_idx = kv_gather_reference(
            gi,
            caches,
            rank_pts,
            group_records=group_records,
            local_page_records=local_page_records,
            request_ids=req_ids,
        )
        exp_mat, exp_valid = _materialize_mla_view(
            as_compressed_mla_kv_view(base_kv, indexed_page_size=64), base_idx
        )
        assert torch.equal(got_valid, exp_valid), layer_name
        assert torch.equal(got_mat, exp_mat), layer_name


def test_gather_dedup_channel_contract_slots_contiguous_slab_and_validation():
    """Verify PCIeDCPKVGather.gather_dedup contract, slot alternation, and device-offset forwarding."""
    sig = inspect.signature(PCIeDCPKVGather.gather_dedup)
    for param in (
        "unique_keys",
        "rank_offsets",
        "unique_count",
        "latent_cache",
        "slot",
        "dst_slot_offset",
        "wait_for_prior_consumer",
        "contiguous_slab",
    ):
        assert param in sig.parameters

    ch = PCIeDCPKVGather(
        rank=1,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(
            0x10000 + 8 * 64 * 288,
            0x20000 + 8 * 64 * 288,
            0x30000 + 8 * 64 * 288,
        ),
        max_rows=8,
        topk=64,
        record_bytes=288,
    )
    ch._scratch_views = (
        torch.zeros((8, 64, 288), dtype=torch.uint8),
        torch.zeros((8, 64, 288), dtype=torch.uint8),
    )
    ch._contiguous_slab_view = torch.zeros((16, 64, 288), dtype=torch.uint8)

    u_keys = torch.full((512,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64)
    r_offs = torch.tensor([0, 0, 0, 0], dtype=torch.int32)
    u_cnt = torch.tensor([0], dtype=torch.int32)
    cache = torch.zeros((4, 64 * 288), dtype=torch.uint8)

    calls: list[tuple[tuple, dict]] = []
    mock_launcher = lambda *a, **kw: calls.append((a, kw))

    # 1. Standard ping-pong slot=1 (matching dcp.py call signature).
    out1 = ch.gather_dedup(
        u_keys,
        r_offs,
        u_cnt,
        cache,
        slot=1,
        dst_slot_offset=0,
        launcher=mock_launcher,
    )
    assert out1.data_ptr() == ch._scratch_views[1].data_ptr()
    assert ch.last_slot == 1
    assert ch.next_slot == 0
    assert calls[-1][0][4] is None  # scalar dst_slot_offset -> ptr=None
    assert calls[-1][0][6] == ch._staging_ptrs[1]
    assert calls[-1][1]["dst_capacity_records"] == 8 * 64

    # 2. Contiguous 2-slot slab mode with device-tensor dst_slot_offset & wait flag.
    dst_off_t = torch.tensor([512], dtype=torch.int32)
    wait_t = torch.tensor([1], dtype=torch.int32)
    out_slab = ch.gather_dedup(
        u_keys,
        r_offs,
        u_cnt,
        cache,
        dst_slot_offset=dst_off_t,
        wait_for_prior_consumer=wait_t,
        contiguous_slab=True,
        launcher=mock_launcher,
    )
    assert out_slab.data_ptr() == ch._contiguous_slab_view.data_ptr()
    assert calls[-1][0][4] == dst_off_t.data_ptr()
    assert calls[-1][0][5] == wait_t.data_ptr()
    assert calls[-1][0][6] == ch._staging_ptrs[0]
    assert calls[-1][1]["dst_capacity_records"] == 16 * 64

    # Rejects explicit slot with contiguous_slab=True.
    with pytest.raises(ValueError, match="slot must be None"):
        ch.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            cache,
            slot=0,
            contiguous_slab=True,
            launcher=mock_launcher,
        )


def test_dedup_launcher_enforces_min_compute_sms_and_ast_hygiene(monkeypatch):
    """Verify _get_compiled_kv_gather_dedup calls require_min_compute_sms and zero-DMA AST hygiene."""
    recorded_sms: list[tuple[int, str]] = []
    monkeypatch.setattr(gather_cute_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        gather_cute_mod, "b12x_compile", lambda *_a, **_kw: (lambda *_ca: None)
    )
    monkeypatch.setattr(
        gather_cute_mod,
        "require_min_compute_sms",
        lambda min_sms, *, device=None, stream=None, owner="": recorded_sms.append(
            (int(min_sms), str(owner))
        ),
    )
    _get_compiled_kv_gather_dedup.cache_clear()
    try:
        run = _get_compiled_kv_gather_dedup(
            world_size=3, rank=0, record_bytes=288, threads=128
        )
        run(
            0x1000,
            0x2000,
            0x3000,
            0x4000,
            None,
            None,
            (0x10000, 0x20000, 0x30000),
            (0x40000, 0x50000, 0x60000),
            max_unique=512,
            dst_slot_offset=0,
            dst_capacity_records=512,
            page_stride_bytes=128 * 288,
            num_pages=4,
            max_records_per_page=128,
            blocks=32,
            wait_for_prior_consumer=False,
        )
        assert recorded_sms == [(32, "PCIe dcp_kv_gather.dedup_sender_push")]
    finally:
        _get_compiled_kv_gather_dedup.cache_clear()

    # Check zero-DMA & PDL AST guard across all four files.
    pcie_dir = Path(gather_cute_mod.__file__).resolve().parent
    for fname in (
        "pcie_dcp_kv_gather.py",
        "_dcp_kv_gather_cute.py",
        "_dcp_kv_dedup_compact.py",
        "_dcp_kv_dedup_hash_cute.py",
    ):
        src = (pcie_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in ("cudaMemcpyAsync", "dma_copy", "DmaKernels")
            elif isinstance(node, ast.Attribute):
                assert node.attr not in ("cudaMemcpyAsync", "dma_copy")
            elif isinstance(node, ast.keyword) and node.arg == "wait_pdl":
                assert not (
                    isinstance(node.value, ast.Constant) and node.value.value is False
                )

    # Verify _DCPKVGatherDedupLaunch kernel unconditionally ends with block_pair_barrier.
    k_src = inspect.getsource(_DCPKVGatherDedupLaunch.kernel)
    assert "block_pair_barrier(" in k_src
    assert "0x7FFF_FFFF_FFFF_FFFF" in k_src

    # Verify encode + compact_encoded roundtrip for empty N=0 edge case.
    empty_gi = torch.empty((0, 64), dtype=torch.int32)
    empty_pt = torch.empty((0, 4), dtype=torch.int32)
    empty_keys = encode_dcp_physical_keys_gpu(
        empty_gi,
        empty_pt,
        world_size=3,
        group_records=16,
        local_page_records=128,
        num_pages=4,
        use_u32=True,
    )
    assert empty_keys.shape == (0,)
    empty_res = compact_encoded_dcp_keys_gpu(
        empty_keys, rows=0, topk=64, world_size=3, max_unique=64
    )
    assert int(empty_res.unique_count.item()) == 0
    assert empty_res.rank_offsets.tolist() == [0, 0, 0, 0]


def test_whole_slab_gather_requires_entry_barrier_on_next_ping_pong_gather():
    """Contiguous whole-slab gather marks both slots dirty until an entry barrier drains them."""
    ch = PCIeDCPKVGather(
        rank=0,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(
            0x10000 + 8 * 64 * 288,
            0x20000 + 8 * 64 * 288,
            0x30000 + 8 * 64 * 288,
        ),
        max_rows=8,
        topk=64,
        record_bytes=288,
    )
    ch._scratch_views = (
        torch.zeros((8, 64, 288), dtype=torch.uint8),
        torch.zeros((8, 64, 288), dtype=torch.uint8),
    )
    ch._contiguous_slab_view = torch.zeros((16, 64, 288), dtype=torch.uint8)

    u_keys = torch.full((512,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64)
    r_offs = torch.tensor([0, 0, 0, 0], dtype=torch.int32)
    u_cnt = torch.tensor([0], dtype=torch.int32)
    cache = torch.zeros((4, 64 * 288), dtype=torch.uint8)
    gi = torch.full((4, 64), -1, dtype=torch.int32)
    pt = torch.zeros((1, 4), dtype=torch.int32)

    dedup_calls: list[dict] = []
    gather_calls: list[dict] = []

    def mock_dedup_launcher(*_a, **kw):
        dedup_calls.append(dict(kw))

    def mock_gather_launcher(*_a, **kw):
        gather_calls.append(dict(kw))

    # 1. Eager: contiguous whole-slab gather -> automatic gather() must wait on entry.
    ch.gather_dedup(
        u_keys,
        r_offs,
        u_cnt,
        cache,
        contiguous_slab=True,
        launcher=mock_dedup_launcher,
    )
    assert ch.last_slot is None
    assert ch.next_slot == 0
    assert dedup_calls[-1]["wait_for_prior_consumer"] is True

    ch.gather(
        gi,
        cache,
        pt,
        group_records=16,
        local_page_records=64,
        launcher=mock_gather_launcher,
    )
    assert gather_calls[-1]["wait_for_prior_consumer"] is True
    assert ch.last_slot == 0
    assert ch.next_slot == 1

    # After the entry barrier drained both slots and only slot 0 was written, slot 1 is clean.
    ch.gather(
        gi,
        cache,
        pt,
        group_records=16,
        local_page_records=64,
        launcher=mock_gather_launcher,
    )
    assert gather_calls[-1]["wait_for_prior_consumer"] is False
    assert ch.last_slot == 1

    # 2. Eager: contiguous whole-slab gather -> automatic gather_dedup() must wait on entry.
    ch.gather_dedup(
        u_keys,
        r_offs,
        u_cnt,
        cache,
        contiguous_slab=True,
        launcher=mock_dedup_launcher,
    )
    assert ch.last_slot is None
    ch.gather_dedup(
        u_keys,
        r_offs,
        u_cnt,
        cache,
        launcher=mock_dedup_launcher,
    )
    assert dedup_calls[-1]["wait_for_prior_consumer"] is True
    assert ch.last_slot == 0

    # 3. Suppressed barrier after whole-slab gather keeps both slots dirty for the next call.
    ch.gather_dedup(
        u_keys,
        r_offs,
        u_cnt,
        cache,
        contiguous_slab=True,
        launcher=mock_dedup_launcher,
    )
    ch.gather_dedup(
        u_keys,
        r_offs,
        u_cnt,
        cache,
        wait_for_prior_consumer=False,
        launcher=mock_dedup_launcher,
    )
    assert dedup_calls[-1]["wait_for_prior_consumer"] is False
    assert ch.last_slot is None
    ch.gather(
        gi,
        cache,
        pt,
        group_records=16,
        local_page_records=64,
        launcher=mock_gather_launcher,
    )
    assert gather_calls[-1]["wait_for_prior_consumer"] is True

    # 4. Inside capture(): whole-slab gather -> automatic gather() still requires entry barrier.
    ch._next_slot = 0
    with ch.capture():
        ch.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            cache,
            contiguous_slab=True,
            launcher=mock_dedup_launcher,
        )
        assert ch.last_slot is None
        ch.gather(
            gi,
            cache,
            pt,
            group_records=16,
            local_page_records=64,
            launcher=mock_gather_launcher,
        )
        assert gather_calls[-1]["wait_for_prior_consumer"] is True
        assert ch.last_slot == 0
        ch.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            cache,
            contiguous_slab=True,
            launcher=mock_dedup_launcher,
        )
        ch.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            cache,
            launcher=mock_dedup_launcher,
        )
        assert dedup_calls[-1]["wait_for_prior_consumer"] is True


def test_explicit_block_limit_clamps_to_negotiated_resident_cap():
    """Explicit block_limit is validated first and clamped to negotiated max_resident_blocks."""
    from b12x.comm.pcie.pcie_dcp_kv_gather import compute_gather_launch_config

    assert compute_gather_dedup_launch_config(
        max_unique=32768,
        max_resident_blocks=48,
        block_limit=96,
    ) == (128, 48)
    assert compute_gather_launch_config(
        rows=64,
        topk=512,
        max_resident_blocks=48,
        block_limit=96,
    ) == (256, 48)

    for bad_limit in (0, -1, 193, True):
        with pytest.raises(ValueError, match="block_limit"):
            compute_gather_dedup_launch_config(
                max_unique=32768,
                max_resident_blocks=48,
                block_limit=bad_limit,
            )
        with pytest.raises(ValueError, match="block_limit"):
            compute_gather_launch_config(
                rows=64,
                topk=512,
                max_resident_blocks=48,
                block_limit=bad_limit,
            )

    ch = PCIeDCPKVGather(
        rank=0,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(
            0x10000 + 64 * 512 * 288,
            0x20000 + 64 * 512 * 288,
            0x30000 + 64 * 512 * 288,
        ),
        max_rows=64,
        topk=512,
        record_bytes=288,
        max_resident_blocks=48,
    )
    ch._scratch_views = (
        torch.zeros((64, 512, 288), dtype=torch.uint8),
        torch.zeros((64, 512, 288), dtype=torch.uint8),
    )
    seen_blocks: list[int] = []
    ch.gather_dedup(
        torch.full((32768,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64),
        torch.zeros((4,), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        torch.zeros((2, 128 * 288), dtype=torch.uint8),
        block_limit=96,
        launcher=lambda *_a, **kw: seen_blocks.append(int(kw["blocks"])),
    )
    assert seen_blocks == [48]


def test_encoder_validates_out_and_rejects_storage_aliasing_on_cpu():
    """Physical-key encoder validates out shape/dtype/contiguity/device and rejects aliasing."""
    gi = torch.zeros((4, 512), dtype=torch.int32)
    pt = torch.ones((1, 2048), dtype=torch.int32)
    req = torch.zeros((4,), dtype=torch.int32)

    # Aliasing page_table, global_indices, or request_ids fails closed.
    with pytest.raises(ValueError, match="alias"):
        encode_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            num_pages=2,
            use_u32=True,
            out=pt.view(-1),
        )
    with pytest.raises(ValueError, match="alias"):
        encode_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            num_pages=2,
            use_u32=True,
            out=gi.view(-1),
        )
    shared = torch.zeros((4096,), dtype=torch.int32)
    req_slice = shared[100:104]
    out_overlap_req = shared[102 : 102 + 2048]
    with pytest.raises(ValueError, match="alias"):
        encode_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            request_ids=req_slice,
            num_pages=2,
            use_u32=True,
            out=out_overlap_req,
        )

    # Disjoint slice of the same underlying storage succeeds.
    out_disjoint = shared[2048:4096]
    encoded = encode_dcp_physical_keys_gpu(
        gi,
        pt,
        world_size=3,
        group_records=16,
        local_page_records=128,
        request_ids=req_slice,
        num_pages=2,
        use_u32=True,
        out=out_disjoint,
    )
    assert encoded is out_disjoint

    # CPU path rejects wrong dtype (silent int64 -> int32 truncation), shape, and strided out.
    gi_owner1 = torch.full((2, 4), 16, dtype=torch.int32)
    pt_small = torch.zeros((1, 4), dtype=torch.int32)
    with pytest.raises(ValueError, match="out must be contiguous"):
        encode_dcp_physical_keys_gpu(
            gi_owner1,
            pt_small,
            world_size=3,
            group_records=16,
            local_page_records=128,
            num_pages=2,
            use_u32=False,
            out=torch.empty((8,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="out must be contiguous"):
        encode_dcp_physical_keys_gpu(
            gi_owner1,
            pt_small,
            world_size=3,
            group_records=16,
            local_page_records=128,
            num_pages=2,
            use_u32=False,
            out=torch.empty((2, 4), dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="out must be contiguous"):
        encode_dcp_physical_keys_gpu(
            gi_owner1,
            pt_small,
            world_size=3,
            group_records=16,
            local_page_records=128,
            num_pages=2,
            use_u32=False,
            out=torch.empty((16,), dtype=torch.int64)[::2],
        )


def test_compaction_canonicalizes_invalid_keys_and_enforces_l20_and_int32_abi():
    """Compaction rejects negative/out-of-world keys, invalid L20 metadata, and int32 overflow."""
    from b12x.comm.pcie import _dcp_kv_dedup_compact as compact_mod

    # 1. Negative int32 keys and owners >= world_size map to invalid sentinel before sorting.
    # Public raw-key APIs default to the standard 4-bit owner / 19-bit page layout
    # (u32_wide_pages=False); explicit u32_wide_pages=True selects the 2-bit owner /
    # 21-bit page layout for world_size <= 4.
    bad_u32_std = torch.cat(
        (
            torch.tensor(
                [
                    -1,
                    -(1 << 31),
                    3 << DCP_DEDUP_U32_OWNER_SHIFT,
                    15 << DCP_DEDUP_U32_OWNER_SHIFT,
                ],
                dtype=torch.int32,
            ),
            torch.zeros((8192,), dtype=torch.int32),
        )
    )
    res_u32_std = compact_encoded_dcp_keys_gpu(
        bad_u32_std,
        rows=1,
        topk=bad_u32_std.numel(),
        world_size=3,
        max_unique=64,
    )
    assert res_u32_std.keys_sorted is True
    assert res_u32_std.tail_filled is True
    assert int(res_u32_std.unique_count.item()) == 1
    assert int(res_u32_std.total_unique.item()) == 1
    assert res_u32_std.rank_offsets.tolist() == [0, 1, 1, 1]
    assert res_u32_std.scratch_indices[0, :4].tolist() == [-1, -1, -1, -1]
    assert bool((res_u32_std.scratch_indices[0, 4:] == 0).all())

    # Pre-encoded 19-bit key 0x08000000 (owner=1, phys=0, off=0) uses 19-bit decoding by default.
    std_owner1 = torch.tensor([0x08000000], dtype=torch.int32)
    res_std_owner1 = compact_encoded_dcp_keys_gpu(
        std_owner1,
        rows=1,
        topk=1,
        world_size=3,
        max_unique=4,
    )
    assert res_std_owner1.rank_offsets.tolist() == [0, 0, 1, 1]
    assert int(res_std_owner1.unique_keys[0].item()) == (1 << DCP_DEDUP_OWNER_SHIFT)

    bad_u32_wide = torch.cat(
        (
            torch.tensor(
                [
                    -1,
                    -(1 << 31),
                    3 << DCP_DEDUP_U32_WIDE_OWNER_SHIFT,
                    DCP_DEDUP_U32_INVALID_KEY,
                ],
                dtype=torch.int32,
            ),
            torch.zeros((8192,), dtype=torch.int32),
        )
    )
    res_u32_wide = compact_encoded_dcp_keys_gpu(
        bad_u32_wide,
        rows=1,
        topk=bad_u32_wide.numel(),
        world_size=3,
        max_unique=64,
        u32_wide_pages=True,
    )
    assert int(res_u32_wide.unique_count.item()) == 1
    assert int(res_u32_wide.total_unique.item()) == 1
    assert res_u32_wide.rank_offsets.tolist() == [0, 1, 1, 1]
    assert res_u32_wide.scratch_indices[0, :4].tolist() == [-1, -1, -1, -1]
    assert bool((res_u32_wide.scratch_indices[0, 4:] == 0).all())

    # 2. Same rule for int64 keys (negative keys and owner >= world_size).
    bad_i64 = torch.tensor(
        [
            -1,
            -(1 << 63),
            3 << DCP_DEDUP_OWNER_SHIFT,
            (31 << DCP_DEDUP_OWNER_SHIFT) | 7,
            0,
            (2 << DCP_DEDUP_OWNER_SHIFT) | 5,
            DCP_DEDUP_INVALID_KEY,
        ],
        dtype=torch.int64,
    )
    res_i64 = compact_encoded_dcp_keys_gpu(
        bad_i64, rows=1, topk=bad_i64.numel(), world_size=3, max_unique=16
    )
    assert int(res_i64.unique_count.item()) == 2
    assert res_i64.rank_offsets.tolist() == [0, 1, 1, 2]
    assert res_i64.scratch_indices[0].tolist() == [-1, -1, -1, -1, 0, 1, -1]

    # Boundary world_size=16 (int32) and world_size=32 (int64) retain highest valid owner.
    res_w16 = compact_encoded_dcp_keys_gpu(
        torch.tensor([-1, 15 << 27, 0x7FFFFFFF], dtype=torch.int32),
        rows=1,
        topk=3,
        world_size=16,
        max_unique=8,
    )
    assert int(res_w16.unique_count.item()) == 1
    assert res_w16.rank_offsets[-2:].tolist() == [0, 1]
    res_w32 = compact_encoded_dcp_keys_gpu(
        torch.tensor(
            [-1, 31 << DCP_DEDUP_OWNER_SHIFT, DCP_DEDUP_INVALID_KEY], dtype=torch.int64
        ),
        rows=1,
        topk=3,
        world_size=32,
        max_unique=8,
    )
    assert int(res_w32.unique_count.item()) == 1
    assert res_w32.rank_offsets[-2:].tolist() == [0, 1]

    # 3. Static compaction int32 scratch-index ABI bounds.
    with pytest.raises(ValueError, match="int32"):
        compact_encoded_dcp_keys_gpu(
            torch.zeros((4,), dtype=torch.int32),
            rows=1,
            topk=4,
            world_size=3,
            max_unique=4,
            slot_offset=0x7FFF_FFFE,
        )

    gi = torch.zeros((2, 4), dtype=torch.int32)
    pt = torch.zeros((1, 4), dtype=torch.int32)
    base_keys = torch.full((8,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64)
    good_cnt = torch.zeros((1,), dtype=torch.int32)
    good_carry = torch.ones((1,), dtype=torch.bool)

    # 4. L20 metadata numel & dtype validation.
    for bad_cnt in (
        torch.empty((0,), dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int64),
    ):
        with pytest.raises(ValueError, match="base_count"):
            compact_dcp_l20_delta_gpu(
                gi,
                pt,
                base_keys,
                bad_cnt,
                good_carry,
                world_size=3,
                group_records=16,
                local_page_records=128,
                base_offset=8,
                delta_offset=16,
                delta_cap=8,
                fallback_offset=0,
                slot_capacity=8,
            )
    for bad_carry in (
        torch.empty((0,), dtype=torch.bool),
        torch.ones((2,), dtype=torch.bool),
        torch.ones((1,), dtype=torch.int32),
    ):
        with pytest.raises(ValueError, match="carry_valid"):
            compact_dcp_l20_delta_gpu(
                gi,
                pt,
                base_keys,
                good_cnt,
                bad_carry,
                world_size=3,
                group_records=16,
                local_page_records=128,
                base_offset=8,
                delta_offset=16,
                delta_cap=8,
                fallback_offset=0,
                slot_capacity=8,
            )

    # 0D scalar metadata tensors succeed and produce (1,) outputs.
    scalar_res = compact_dcp_l20_delta_gpu(
        gi,
        pt,
        base_keys,
        torch.tensor(0, dtype=torch.int32),
        torch.tensor(True, dtype=torch.bool),
        world_size=3,
        group_records=16,
        local_page_records=128,
        base_offset=8,
        delta_offset=16,
        delta_cap=8,
        fallback_offset=0,
        slot_capacity=8,
    )
    assert scalar_res.used_carry.shape == (1,)
    assert scalar_res.active_dst_offset.shape == (1,)
    assert int(scalar_res.active_dst_offset.item()) == 16

    # L20 static scratch-index ABI bounds fail closed.
    for kw in (
        dict(base_offset=-1, delta_offset=16, fallback_offset=0),
        dict(base_offset=0x7FFF_FFFA, delta_offset=16, fallback_offset=0),
        dict(base_offset=8, delta_offset=0x7FFF_FFFA, fallback_offset=0),
        dict(base_offset=8, delta_offset=16, fallback_offset=0x7FFF_FFFA),
    ):
        with pytest.raises(ValueError):
            compact_dcp_l20_delta_gpu(
                gi,
                pt,
                base_keys,
                good_cnt,
                good_carry,
                world_size=3,
                group_records=16,
                local_page_records=128,
                delta_cap=8,
                slot_capacity=8,
                **kw,
            )

    # 5. L20 fallback uses capture-safe torch.full (zero torch.tensor calls in module).
    compact_src = Path(compact_mod.__file__).resolve().read_text(encoding="utf-8")
    tree = ast.parse(compact_src, filename="_dcp_kv_dedup_compact.py")
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "torch"
        ):
            assert node.func.attr != "tensor", (
                "capture-unsafe torch.tensor() call found"
            )


def test_triton_compaction_cuda_device_guards_and_i64_dst_offset_preservation(
    monkeypatch: pytest.MonkeyPatch,
):
    """CUDA compaction/warmup guard torch.cuda.device and gather_dedup preserves 64-bit offsets."""
    from contextlib import contextmanager
    from b12x.comm.pcie import _dcp_kv_dedup_compact as compact_mod

    # 1. Verify torch.cuda.device guard across encode, compact, l20_delta, and warmup.
    src = Path(compact_mod.__file__).resolve().read_text(encoding="utf-8")
    for fn_name in (
        "encode_dcp_physical_keys_gpu",
        "compact_encoded_dcp_keys_gpu",
        "compact_dcp_l20_delta_gpu",
        "warmup_dcp_dedup_compact_triton",
    ):
        fn_src = inspect.getsource(getattr(compact_mod, fn_name))
        assert "with torch.cuda.device(" in fn_src, f"{fn_name} missing device guard"

    guard_events: list[str] = []

    @contextmanager
    def _spy_device(dev):
        guard_events.append(f"enter:{dev}")
        try:
            yield
        finally:
            guard_events.append(f"exit:{dev}")

    monkeypatch.setattr(torch.cuda, "device", _spy_device)
    monkeypatch.setattr(
        compact_mod,
        "compact_dcp_physical_keys_gpu",
        lambda *_a, **_kw: guard_events.append("compact_keys"),
    )
    monkeypatch.setattr(
        compact_mod,
        "compact_dcp_l20_delta_gpu",
        lambda *_a, **_kw: guard_events.append("compact_l20"),
    )
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, dtype=None, device=None: torch.empty(shape, dtype=dtype),
    )
    monkeypatch.setattr(
        torch,
        "ones",
        lambda shape, dtype=None, device=None: torch.empty(shape, dtype=dtype),
    )
    monkeypatch.setattr(
        torch,
        "full",
        lambda shape, fill_value, dtype=None, device=None: torch.empty(
            shape, dtype=dtype
        ),
    )
    compact_mod.warmup_dcp_dedup_compact_triton(
        "cuda:1",
        rows=4,
        topk=64,
        l20_base_cap=64,
        l20_delta_cap=64,
    )
    assert guard_events == [
        "enter:cuda:1",
        "compact_keys",
        "compact_l20",
        "exit:cuda:1",
    ]

    # 2. Device int64 dst_slot_offset preserves full 64-bit value (no int32 truncation).
    ch = PCIeDCPKVGather(
        rank=0,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(
            0x10000 + 8 * 64 * 288,
            0x20000 + 8 * 64 * 288,
            0x30000 + 8 * 64 * 288,
        ),
        max_rows=8,
        topk=64,
        record_bytes=288,
    )
    ch._scratch_views = (
        torch.zeros((8, 64, 288), dtype=torch.uint8),
        torch.zeros((8, 64, 288), dtype=torch.uint8),
    )
    huge_off = torch.tensor([1 << 32], dtype=torch.int64)
    seen_ptrs: list[int | None] = []
    ch.gather_dedup(
        torch.full((512,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64),
        torch.zeros((4,), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        torch.zeros((2, 64 * 288), dtype=torch.uint8),
        dst_slot_offset=huge_off,
        launcher=lambda *a, **_kw: seen_ptrs.append(a[4]),
    )
    assert seen_ptrs == [huge_off.data_ptr()]

    # Kernel and compiler specialize 64-bit device offset loads cleanly.
    launch_i64 = _DCPKVGatherDedupLaunch(
        world_size=3,
        rank=0,
        dst_offset_from_device=True,
        dst_offset_is_i64=True,
    )
    assert launch_i64._dst_offset_is_i64 is True
    kernel_src = inspect.getsource(_DCPKVGatherDedupLaunch.kernel)
    assert "self._dst_offset_is_i64" in kernel_src
    assert "ld_global_nc_u64" in kernel_src

    # Reference matches 64-bit bounds check without wrapping 2**32 to 0.
    init_buf = torch.full((16, 288), 0xAB, dtype=torch.uint8)
    ref_out = kv_gather_dedup_reference(
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0, 1, 1, 1], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        [torch.full((2, 64, 288), 0x11, dtype=torch.uint8) for _ in range(3)],
        total_slots=16,
        dst_slot_offset=huge_off,
        initial_buffer=init_buf,
    )
    assert torch.equal(ref_out, init_buf)


def test_capture_preserves_both_slots_dirty_across_empty_aborted_and_dry_run_contexts():
    """capture() preserves both-slots-dirty state across empty, aborted, and dry-run contexts."""
    ch = PCIeDCPKVGather(
        rank=0,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(
            0x10000 + 8 * 64 * 288,
            0x20000 + 8 * 64 * 288,
            0x30000 + 8 * 64 * 288,
        ),
        max_rows=8,
        topk=64,
        record_bytes=288,
    )
    ch._scratch_views = (
        torch.zeros((8, 64, 288), dtype=torch.uint8),
        torch.zeros((8, 64, 288), dtype=torch.uint8),
    )
    ch._contiguous_slab_view = torch.zeros((16, 64, 288), dtype=torch.uint8)

    u_keys = torch.full((512,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64)
    r_offs = torch.tensor([0, 0, 0, 0], dtype=torch.int32)
    u_cnt = torch.tensor([0], dtype=torch.int32)
    cache = torch.zeros((4, 64 * 288), dtype=torch.uint8)
    gi = torch.full((4, 64), -1, dtype=torch.int32)
    pt = torch.zeros((1, 4), dtype=torch.int32)

    dedup_calls: list[dict] = []
    gather_calls: list[dict] = []

    def mock_dedup(*_a, **kw):
        dedup_calls.append(dict(kw))

    def mock_gather(*_a, **kw):
        gather_calls.append(dict(kw))

    # (a) Empty / zero-call capture() after contiguous_slab=True preserves both-slots-dirty.
    ch.gather_dedup(
        u_keys, r_offs, u_cnt, cache, contiguous_slab=True, launcher=mock_dedup
    )
    assert ch.last_slot is None
    with ch.capture():
        assert ch.last_slot is None
    assert ch.last_slot is None
    ch.gather(
        gi, cache, pt, group_records=16, local_page_records=64, launcher=mock_gather
    )
    assert gather_calls[-1]["wait_for_prior_consumer"] is True
    assert ch.last_slot == 0

    # Empty capture() after a clean single-slot eager gather restores prev_last_slot.
    with ch.capture():
        assert ch.last_slot is None
    assert ch.last_slot == 0
    ch.gather(
        gi, cache, pt, group_records=16, local_page_records=64, launcher=mock_gather
    )
    assert gather_calls[-1]["wait_for_prior_consumer"] is False
    assert ch.last_slot == 1

    # (b) Aborted capture() raising ValueError after contiguous_slab=True preserves both-slots-dirty.
    ch.gather_dedup(
        u_keys, r_offs, u_cnt, cache, contiguous_slab=True, launcher=mock_dedup
    )
    with pytest.raises(ValueError, match="abort capture"):
        with ch.capture():
            raise ValueError("abort capture")
    assert ch.last_slot is None
    ch.gather_dedup(u_keys, r_offs, u_cnt, cache, launcher=mock_dedup)
    assert dedup_calls[-1]["wait_for_prior_consumer"] is True

    # (c1) capture() with wait_for_prior_consumer=False on call 0 keeps both slots dirty
    # for call 1 inside the context and on exit if no draining call ran.
    ch.gather_dedup(
        u_keys, r_offs, u_cnt, cache, contiguous_slab=True, launcher=mock_dedup
    )
    with ch.capture():
        ch.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            cache,
            wait_for_prior_consumer=False,
            launcher=mock_dedup,
        )
        assert dedup_calls[-1]["wait_for_prior_consumer"] is False
        assert ch.last_slot is None
        ch.gather(
            gi, cache, pt, group_records=16, local_page_records=64, launcher=mock_gather
        )
        assert gather_calls[-1]["wait_for_prior_consumer"] is True

    ch.gather_dedup(
        u_keys, r_offs, u_cnt, cache, contiguous_slab=True, launcher=mock_dedup
    )
    with ch.capture():
        ch.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            cache,
            wait_for_prior_consumer=False,
            launcher=mock_dedup,
        )
        assert dedup_calls[-1]["wait_for_prior_consumer"] is False
    assert ch.last_slot is None
    ch.gather(
        gi, cache, pt, group_records=16, local_page_records=64, launcher=mock_gather
    )
    assert gather_calls[-1]["wait_for_prior_consumer"] is True

    # (c2) Non-capturing launcher= dry run inside capture() leaves _has_captured=False,
    # so exit conservatively marks both slots dirty for the next eager call.
    ch.gather_dedup(
        u_keys, r_offs, u_cnt, cache, contiguous_slab=True, launcher=mock_dedup
    )
    with ch.capture():
        ch.gather(
            gi, cache, pt, group_records=16, local_page_records=64, launcher=mock_gather
        )
        assert gather_calls[-1]["wait_for_prior_consumer"] is True
    assert ch._has_captured is False
    assert ch.last_slot is None
    ch.gather(
        gi, cache, pt, group_records=16, local_page_records=64, launcher=mock_gather
    )
    assert gather_calls[-1]["wait_for_prior_consumer"] is True


def test_l20_delta_slices_base_keys_and_rejects_overlapping_base_delta_slots():
    """L20 delta slices base_unique_keys[:base_count] before searchsorted and requires disjoint base/delta slots."""
    # page_table=[[0]], group_records=16, local_page_records=128 -> g in [0, 15] encodes to key == g.
    pt = torch.zeros((1, 4), dtype=torch.int32)
    base_keys = torch.tensor([1, 2, 0, 0], dtype=torch.int64)
    base_count = torch.tensor([2], dtype=torch.int32)
    carry_valid = torch.tensor([True], dtype=torch.bool)

    # Probe key 2 (present at base index 1), key 0 (only in trailing stale entries past base_count),
    # and key 3 (absent from base).
    gi = torch.tensor([[2, 0, 3, -1]], dtype=torch.int32)
    res = compact_dcp_l20_delta_gpu(
        gi,
        pt,
        base_keys,
        base_count,
        carry_valid,
        world_size=3,
        group_records=16,
        local_page_records=128,
        base_offset=10,
        delta_offset=20,
        delta_cap=4,
        fallback_offset=0,
        slot_capacity=4,
    )
    assert bool(res.used_carry.item()) is True
    assert int(res.total_miss_unique.item()) == 2  # keys 0 and 3
    # Key 2 hits at base_offset + 1 == 11; sorted misses are [0, 3] -> slots 20 and 21.
    assert res.scratch_indices[0].tolist() == [11, 20, 21, -1]
    assert res.active_unique_keys[:2].tolist() == [0, 3]

    # base_count == 0 and negative base_count clamp cleanly to zero active base keys.
    for empty_cnt in (0, -5):
        res_empty = compact_dcp_l20_delta_gpu(
            gi,
            pt,
            base_keys,
            torch.tensor([empty_cnt], dtype=torch.int32),
            carry_valid,
            world_size=3,
            group_records=16,
            local_page_records=128,
            base_offset=10,
            delta_offset=20,
            delta_cap=4,
            fallback_offset=0,
            slot_capacity=4,
        )
        assert bool(res_empty.used_carry.item()) is True
        assert int(res_empty.total_miss_unique.item()) == 3
        assert res_empty.scratch_indices[0].tolist() == [21, 20, 22, -1]

    # Overlapping [base_offset, base_offset + base_cap) and [delta_offset, delta_offset + delta_cap)
    # are rejected to prevent hit and miss slot collisions.
    for b_off, d_off in ((4, 4), (4, 7), (7, 4), (5, 3)):
        with pytest.raises(ValueError, match="overlaps"):
            compact_dcp_l20_delta_gpu(
                gi,
                pt,
                base_keys,
                base_count,
                carry_valid,
                world_size=3,
                group_records=16,
                local_page_records=128,
                base_offset=b_off,
                delta_offset=d_off,
                delta_cap=4,
                fallback_offset=0,
                slot_capacity=4,
            )

    # Adjacent disjoint ranges succeed in either order.
    for b_off, d_off in ((4, 8), (8, 4)):
        res_adj = compact_dcp_l20_delta_gpu(
            gi,
            pt,
            base_keys,
            base_count,
            carry_valid,
            world_size=3,
            group_records=16,
            local_page_records=128,
            base_offset=b_off,
            delta_offset=d_off,
            delta_cap=4,
            fallback_offset=0,
            slot_capacity=4,
        )
        assert int(res_adj.scratch_indices[0, 0].item()) == b_off + 1


def test_probe_base_keys_midpoint_avoids_signed_int32_overflow():
    """_probe_base_keys computes midpoint as lo + ((hi - lo) >> 1) without signed int32 overflow."""
    from b12x.comm.pcie import _dcp_kv_dedup_compact as compact_mod

    probe_src = inspect.getsource(compact_mod._probe_base_keys.fn)
    assert "lo + ((hi - lo) >> 1)" in probe_src
    assert "(lo + hi) >> 1" not in probe_src
    assert "(lo + hi) // 2" not in probe_src

    # Verify exact signed int32 arithmetic over large base counts >= 2**30.
    for n in (1 << 30, 1_500_000_000):
        steps = max(1, n.bit_length())
        for target in (0, n // 2, n - 1, n):
            lo = torch.tensor([0], dtype=torch.int32)
            hi = torch.tensor([n], dtype=torch.int32)
            for _ in range(steps):
                mid = lo + ((hi - lo) >> 1)
                mid_val = int(mid.item())
                assert 0 <= mid_val <= n, f"overflowed mid={mid_val} for n={n}"
                if mid_val < n and mid_val < target:
                    lo = mid + 1
                else:
                    hi = mid
            assert int(lo.item()) == target


def test_gather_launch_config_rejects_bool_and_float_block_limit():
    """Launch config validators require strict int (rejecting bool and float) for block_limit and threads."""
    from b12x.comm.pcie.pcie_dcp_kv_gather import (
        _validate_gather_launch_config,
        compute_gather_blocks,
        compute_gather_launch_config,
    )

    for bad_limit in (True, False, 192.5, 1.9, 16.0, "16"):
        with pytest.raises(ValueError, match="block_limit"):
            _validate_gather_launch_config(
                threads=128,
                block_limit=bad_limit,
                world_size=3,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="block_limit"):
            compute_gather_launch_config(
                rows=64,
                topk=512,
                block_limit=bad_limit,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="block_limit"):
            compute_gather_dedup_launch_config(
                max_unique=1024,
                block_limit=bad_limit,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="block_limit"):
            compute_gather_blocks(
                rows=64,
                topk=512,
                block_limit=bad_limit,  # type: ignore[arg-type]
            )

    for bad_threads in (True, False, 128.0, 128.5):
        with pytest.raises(ValueError, match="threads"):
            _validate_gather_launch_config(
                threads=bad_threads,
                block_limit=32,
                world_size=3,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="threads"):
            compute_gather_launch_config(
                rows=64,
                topk=512,
                threads=bad_threads,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="threads"):
            compute_gather_dedup_launch_config(
                max_unique=1024,
                threads=bad_threads,  # type: ignore[arg-type]
            )


def test_warmup_shared_pt_row_and_gather_dedup_wait_cast_inside_device_guard(
    monkeypatch: pytest.MonkeyPatch,
):
    """warmup validates rows and warms SHARED_PT_ROW=True; gather_dedup casts bool wait flag inside _device_guard."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from b12x.comm.pcie import _dcp_kv_dedup_compact as compact_mod
    from b12x.comm.pcie import pcie_dcp_kv_gather as gather_mod

    # 1. warmup_dcp_dedup_compact_triton rejects non-positive, bool, and float rows.
    for bad_rows in (0, -1, True, False, 2.5):
        with pytest.raises(ValueError, match="rows"):
            compact_mod.warmup_dcp_dedup_compact_triton(
                "cpu",
                rows=bad_rows,  # type: ignore[arg-type]
            )

    # 2. warmup_dcp_dedup_compact_triton with has_request_ids=False and rows > 1 warms
    # both pt_rows == rows (SHARED_PT_ROW=False) and pt_rows == 1 (SHARED_PT_ROW=True).
    warm_calls: list[tuple[tuple[int, ...], bool]] = []
    guard_stack: list[str] = []

    @contextmanager
    def _spy_cuda_device(dev):
        guard_stack.append(str(dev))
        try:
            yield
        finally:
            guard_stack.pop()

    def _spy_compact(gi, pt, **kw):
        assert guard_stack == ["cuda:1"]
        warm_calls.append(
            (tuple(int(d) for d in pt.shape), kw["request_ids"] is not None)
        )

    monkeypatch.setattr(torch.cuda, "device", _spy_cuda_device)
    monkeypatch.setattr(compact_mod, "compact_dcp_physical_keys_gpu", _spy_compact)
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, dtype=None, device=None: torch.empty(shape, dtype=dtype),
    )

    compact_mod.warmup_dcp_dedup_compact_triton(
        "cuda:1", rows=4, topk=64, has_request_ids=False
    )
    assert warm_calls == [((4, 1), False), ((1, 1), False)]

    warm_calls.clear()
    compact_mod.warmup_dcp_dedup_compact_triton(
        "cuda:1", rows=1, topk=64, has_request_ids=False
    )
    assert warm_calls == [((1, 1), False)]

    warm_calls.clear()
    compact_mod.warmup_dcp_dedup_compact_triton(
        "cuda:1", rows=4, topk=64, has_request_ids=True
    )
    assert warm_calls == [((4, 1), True)]

    # 3. gather_dedup materializes bool wait_for_prior_consumer.to(torch.int32) inside
    # _device_guard(self.device) strictly after _bind_stream() and capture-stream validation.
    ch = PCIeDCPKVGather(
        rank=0,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(
            0x10000 + 8 * 64 * 288,
            0x20000 + 8 * 64 * 288,
            0x30000 + 8 * 64 * 288,
        ),
        max_rows=8,
        topk=64,
        record_bytes=288,
        stream_affine=False,
    )
    target_dev = torch.device("cuda", 1)
    ch.device = target_dev
    ch._scratch_views = (
        torch.zeros((8, 64, 288), dtype=torch.uint8),
        torch.zeros((8, 64, 288), dtype=torch.uint8),
    )

    events: list[tuple[str, object]] = []
    active_dev: list[torch.device] = []

    @contextmanager
    def _spy_device_guard(dev):
        active_dev.append(dev)
        events.append(("guard_enter", dev))
        try:
            yield
        finally:
            active_dev.pop()
            events.append(("guard_exit", dev))

    stream_state = {"capturing": True, "current": 100}
    monkeypatch.setattr(gather_mod, "_device_guard", _spy_device_guard)
    monkeypatch.setattr(
        gather_mod,
        "_is_current_stream_capturing",
        lambda _dev: (
            events.append(("is_capturing", active_dev[-1] if active_dev else None)),
            stream_state["capturing"],
        )[1],
    )
    monkeypatch.setattr(
        gather_mod,
        "_current_stream_key",
        lambda _dev, stream=None: stream_state["current"]
        if stream is None
        else int(stream.cuda_stream),
    )
    monkeypatch.setattr(
        ch,
        "_bind_stream",
        lambda: events.append(("bind_stream", active_dev[-1] if active_dev else None)),
    )

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, t: torch.Tensor):
            return torch.Tensor._make_subclass(cls, t, require_grad=False)

        @property
        def device(self):
            return target_dev

        @property
        def fake_mode(self):
            return True

        def to(self, *args, **kwargs):
            if args and args[0] == torch.int32:
                events.append(("wait_to_int32", active_dev[-1] if active_dev else None))
                return _FakeCudaTensor(
                    torch.Tensor.to(self.as_subclass(torch.Tensor), torch.int32)
                )
            return super().to(*args, **kwargs)

    u_keys = _FakeCudaTensor(
        torch.full((512,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64)
    )
    r_offs = _FakeCudaTensor(torch.zeros((4,), dtype=torch.int32))
    u_cnt = _FakeCudaTensor(torch.zeros((1,), dtype=torch.int32))
    cache = _FakeCudaTensor(torch.zeros((2, 64 * 288), dtype=torch.uint8))
    wait_bool = _FakeCudaTensor(torch.ones((1,), dtype=torch.bool))

    cap_stream = SimpleNamespace(device=target_dev, cuda_stream=200)
    with ch.capture(stream=cap_stream):
        # Stream mismatch raises ValueError before wait_bool.to(torch.int32) is ever invoked.
        with pytest.raises(ValueError, match="current CUDA stream"):
            ch.gather_dedup(
                u_keys,
                r_offs,
                u_cnt,
                cache,
                wait_for_prior_consumer=wait_bool,
                launcher=lambda *a, **kw: events.append(
                    ("launcher", active_dev[-1] if active_dev else None)
                ),
            )
        assert not any(ev[0] == "wait_to_int32" for ev in events)
        assert not any(ev[0] == "launcher" for ev in events)

        # Matching capture stream runs wait_bool.to(torch.int32) inside _device_guard
        # after bind_stream and capture validation, before launcher.
        events.clear()
        stream_state["current"] = 200
        ch.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            cache,
            wait_for_prior_consumer=wait_bool,
            launcher=lambda *a, **kw: events.append(
                ("launcher", active_dev[-1] if active_dev else None)
            ),
        )
        assert events == [
            ("guard_enter", target_dev),
            ("bind_stream", target_dev),
            ("is_capturing", target_dev),
            ("wait_to_int32", target_dev),
            ("launcher", target_dev),
            ("guard_exit", target_dev),
        ]


def test_capture_mixed_eager_and_captured_gathers_emit_entry_barriers(
    monkeypatch: pytest.MonkeyPatch,
):
    """An eager gather inside capture() does not suppress the entry barrier on the first captured gather."""
    from contextlib import contextmanager
    from b12x.comm.pcie import pcie_dcp_kv_gather as gather_mod

    target_dev = torch.device("cuda", 0)

    def _make_cuda_channel() -> PCIeDCPKVGather:
        ch = PCIeDCPKVGather(
            rank=0,
            world_size=3,
            device="cpu",
            signal_ptrs=(0x1000, 0x2000, 0x3000),
            staging0_ptrs=(0x10000, 0x20000, 0x30000),
            staging1_ptrs=(
                0x10000 + 8 * 64 * 288,
                0x20000 + 8 * 64 * 288,
                0x30000 + 8 * 64 * 288,
            ),
            max_rows=8,
            topk=64,
            record_bytes=288,
            stream_affine=False,
        )
        ch.device = target_dev
        ch._scratch_views = (
            torch.zeros((8, 64, 288), dtype=torch.uint8),
            torch.zeros((8, 64, 288), dtype=torch.uint8),
        )
        return ch

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, t: torch.Tensor):
            return torch.Tensor._make_subclass(cls, t, require_grad=False)

        @property
        def device(self):
            return target_dev

        @property
        def fake_mode(self):
            return True

    cap_state = {"capturing": False}

    @contextmanager
    def _noop_guard(_dev):
        yield

    monkeypatch.setattr(gather_mod, "_device_guard", _noop_guard)
    monkeypatch.setattr(
        gather_mod, "_is_current_stream_capturing", lambda _dev: cap_state["capturing"]
    )
    monkeypatch.setattr(
        gather_mod,
        "_current_stream_capture_id",
        lambda _dev: 101 if cap_state["capturing"] else None,
    )

    gi = _FakeCudaTensor(torch.full((4, 64), -1, dtype=torch.int32))
    cache = _FakeCudaTensor(torch.zeros((2, 64 * 288), dtype=torch.uint8))
    pt = _FakeCudaTensor(torch.zeros((1, 4), dtype=torch.int32))
    si = _FakeCudaTensor(torch.zeros((4, 64), dtype=torch.int32))
    u_keys = _FakeCudaTensor(
        torch.full((512,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64)
    )
    r_offs = _FakeCudaTensor(torch.zeros((4,), dtype=torch.int32))
    u_cnt = _FakeCudaTensor(torch.zeros((1,), dtype=torch.int32))

    # 1. gather(): eager call inside capture() followed by two captured calls -> [True, True, False].
    ch = _make_cuda_channel()
    barriers: list[bool] = []
    with ch.capture():
        cap_state["capturing"] = False
        ch.gather(
            gi,
            cache,
            pt,
            group_records=16,
            local_page_records=64,
            scratch_indices=si,
            launcher=lambda *a, **kw: barriers.append(kw["wait_for_prior_consumer"]),
        )
        assert ch._captured_calls_in_ctx == 0
        assert ch._has_captured is False

        cap_state["capturing"] = True
        ch.gather(
            gi,
            cache,
            pt,
            group_records=16,
            local_page_records=64,
            scratch_indices=si,
            launcher=lambda *a, **kw: barriers.append(kw["wait_for_prior_consumer"]),
        )
        assert ch._captured_calls_in_ctx == 1
        assert ch._has_captured is True

        ch.gather(
            gi,
            cache,
            pt,
            group_records=16,
            local_page_records=64,
            scratch_indices=si,
            launcher=lambda *a, **kw: barriers.append(kw["wait_for_prior_consumer"]),
        )
        assert ch._captured_calls_in_ctx == 2

        # Intervening eager call after capture resets captured streak and issues an entry barrier;
        # the next captured call also issues an entry barrier.
        cap_state["capturing"] = False
        ch.gather(
            gi,
            cache,
            pt,
            group_records=16,
            local_page_records=64,
            scratch_indices=si,
            launcher=lambda *a, **kw: barriers.append(kw["wait_for_prior_consumer"]),
        )
        assert ch._captured_calls_in_ctx == 0

        cap_state["capturing"] = True
        ch.gather(
            gi,
            cache,
            pt,
            group_records=16,
            local_page_records=64,
            scratch_indices=si,
            launcher=lambda *a, **kw: barriers.append(kw["wait_for_prior_consumer"]),
        )
    assert barriers[:2] == [True, True]
    assert barriers == [True, True, False, True, True]

    # 2. gather_dedup(): eager call inside capture() followed by captured calls -> [True, True, False].
    ch_dedup = _make_cuda_channel()
    dedup_barriers: list[bool] = []
    with ch_dedup.capture():
        cap_state["capturing"] = False
        ch_dedup.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            cache,
            launcher=lambda *a, **kw: dedup_barriers.append(
                kw["wait_for_prior_consumer"]
            ),
        )
        cap_state["capturing"] = True
        ch_dedup.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            cache,
            launcher=lambda *a, **kw: dedup_barriers.append(
                kw["wait_for_prior_consumer"]
            ),
        )
        ch_dedup.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            cache,
            launcher=lambda *a, **kw: dedup_barriers.append(
                kw["wait_for_prior_consumer"]
            ),
        )
    assert dedup_barriers[:2] == [True, True]
    assert dedup_barriers == [True, True, False]


def test_strict_int_validation_slot_dst_offset_and_prepare_threads():
    """slot, scalar dst_slot_offset, and prepare_* threads require strict int values even on CPU."""
    ch = PCIeDCPKVGather(
        rank=0,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(
            0x10000 + 8 * 64 * 288,
            0x20000 + 8 * 64 * 288,
            0x30000 + 8 * 64 * 288,
        ),
        max_rows=8,
        topk=64,
        record_bytes=288,
    )
    ch._scratch_views = (
        torch.zeros((8, 64, 288), dtype=torch.uint8),
        torch.zeros((8, 64, 288), dtype=torch.uint8),
    )

    gi = torch.full((4, 64), -1, dtype=torch.int32)
    cache = torch.zeros((2, 64 * 288), dtype=torch.uint8)
    pt = torch.zeros((1, 4), dtype=torch.int32)
    u_keys = torch.full((512,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64)
    r_offs = torch.zeros((4,), dtype=torch.int32)
    u_cnt = torch.zeros((1,), dtype=torch.int32)

    # 1. Explicit slot rejects bool, float, string, and out-of-range ints across gather,
    #    gather_dedup, and query_from_runtime.
    for bad_slot in (True, False, 0.0, 1.0, 0.5, "0", -1, 2):
        with pytest.raises(ValueError, match="slot"):
            ch.gather(
                gi,
                cache,
                pt,
                group_records=16,
                local_page_records=64,
                slot=bad_slot,  # type: ignore[arg-type]
                launcher=lambda *a, **kw: None,
            )
        with pytest.raises(ValueError, match="slot"):
            ch.gather_dedup(
                u_keys,
                r_offs,
                u_cnt,
                cache,
                slot=bad_slot,  # type: ignore[arg-type]
                launcher=lambda *a, **kw: None,
            )
        with pytest.raises(ValueError, match="slot"):
            ch.query_from_runtime(
                gi,
                cache,
                pt,
                group_records=16,
                local_page_records=64,
                slot=bad_slot,  # type: ignore[arg-type]
            )

    # 2. Scalar dst_slot_offset rejects bool, float, string, and negative ints.
    for bad_offset in (True, False, 0.0, 1.5, -1, "0"):
        with pytest.raises(ValueError, match="dst_slot_offset"):
            ch.gather_dedup(
                u_keys,
                r_offs,
                u_cnt,
                cache,
                dst_slot_offset=bad_offset,  # type: ignore[arg-type]
                launcher=lambda *a, **kw: None,
            )

    # 3. prepare_kernel and prepare_dedup_kernel validate threads before CPU early return.
    for bad_threads in (True, False, 128.0, 128.5, "128", 0, 16, 48, 544):
        with pytest.raises(ValueError, match="threads"):
            ch.prepare_kernel(threads=bad_threads)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="threads"):
            ch.prepare_dedup_kernel(threads=bad_threads)  # type: ignore[arg-type]

    # Valid threads remain clean no-ops on CPU.
    ch.prepare_kernel(threads=None)
    ch.prepare_kernel(threads=128)
    ch.prepare_dedup_kernel(threads=None)
    ch.prepare_dedup_kernel(threads=256)


def test_warmup_dcp_dedup_compact_triton_optional_input_dtypes(
    monkeypatch: pytest.MonkeyPatch,
):
    """warmup_dcp_dedup_compact_triton validates and forwards optional int32/int64 input dtypes."""
    from contextlib import contextmanager
    from b12x.comm.pcie import _dcp_kv_dedup_compact as compact_mod

    # 1. Invalid dtypes are rejected even on CPU.
    for kw_name in ("indices_dtype", "page_table_dtype", "request_ids_dtype"):
        for bad_dtype in (torch.float32, torch.int16, torch.bool, "int32", None):
            with pytest.raises(ValueError, match=kw_name):
                compact_mod.warmup_dcp_dedup_compact_triton(
                    "cpu",
                    rows=4,
                    **{kw_name: bad_dtype},  # type: ignore[arg-type]
                )

    @contextmanager
    def _noop_cuda_device(_dev):
        yield

    compact_dtypes: list[
        tuple[torch.dtype, torch.dtype, torch.dtype | None, tuple[int, ...]]
    ] = []
    l20_dtypes: list[tuple[torch.dtype, torch.dtype, torch.dtype | None]] = []

    def _spy_compact(gi, pt, **kw):
        req = kw["request_ids"]
        compact_dtypes.append(
            (
                gi.dtype,
                pt.dtype,
                None if req is None else req.dtype,
                tuple(int(d) for d in pt.shape),
            )
        )

    def _spy_l20(gi, pt, *_a, **kw):
        req = kw["request_ids"]
        l20_dtypes.append((gi.dtype, pt.dtype, None if req is None else req.dtype))

    monkeypatch.setattr(torch.cuda, "device", _noop_cuda_device)
    monkeypatch.setattr(compact_mod, "compact_dcp_physical_keys_gpu", _spy_compact)
    monkeypatch.setattr(compact_mod, "compact_dcp_l20_delta_gpu", _spy_l20)
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, dtype=None, device=None: torch.empty(shape, dtype=dtype),
    )
    monkeypatch.setattr(
        torch,
        "ones",
        lambda shape, dtype=None, device=None: torch.empty(shape, dtype=dtype),
    )
    monkeypatch.setattr(
        torch,
        "full",
        lambda shape, fill_value, dtype=None, device=None: torch.empty(
            shape, dtype=dtype
        ),
    )

    # 2. Default dtypes stay int32 for backward compatibility.
    compact_mod.warmup_dcp_dedup_compact_triton(
        "cuda:0", rows=4, topk=64, l20_base_cap=64, l20_delta_cap=64
    )
    assert compact_dtypes == [(torch.int32, torch.int32, torch.int32, (4, 1))]
    assert l20_dtypes == [(torch.int32, torch.int32, torch.int32)]

    # 3. Explicit int64 dtypes warm both standard and L20 delta paths (and shared pt_rows=1).
    compact_dtypes.clear()
    l20_dtypes.clear()
    compact_mod.warmup_dcp_dedup_compact_triton(
        "cuda:0",
        rows=4,
        topk=64,
        has_request_ids=True,
        l20_base_cap=64,
        l20_delta_cap=64,
        indices_dtype=torch.int64,
        page_table_dtype=torch.int64,
        request_ids_dtype=torch.int64,
    )
    assert compact_dtypes == [(torch.int64, torch.int64, torch.int64, (4, 1))]
    assert l20_dtypes == [(torch.int64, torch.int64, torch.int64)]

    compact_dtypes.clear()
    l20_dtypes.clear()
    compact_mod.warmup_dcp_dedup_compact_triton(
        "cuda:0",
        rows=4,
        topk=64,
        has_request_ids=False,
        indices_dtype=torch.int64,
        page_table_dtype=torch.int64,
    )
    assert compact_dtypes == [
        (torch.int64, torch.int64, None, (4, 1)),
        (torch.int64, torch.int64, None, (1, 1)),
    ]


def test_u32_wide_pages_21bit_capacity_and_bit_exact_parity():
    """Verify 21-bit wide-page u32 layout for world_size <= 4 and bit-exact parity with int64."""
    # Capacity checks: world_size <= 4 supports 2,097,152 pages (covering 904,838-page pools);
    # world_size in 5..16 retains the 524,288-page layout.
    for w in (1, 2, 3, 4):
        assert u32_max_pages_for_world_size(w) == DCP_DEDUP_U32_WIDE_MAX_PAGES
        assert (
            can_use_u32_physical_key(
                world_size=w, num_pages=904_838, local_page_records=128
            )
            is True
        )
        assert (
            can_use_u32_physical_key(
                world_size=w,
                num_pages=DCP_DEDUP_U32_WIDE_MAX_PAGES,
                local_page_records=128,
            )
            is True
        )
        assert (
            can_use_u32_physical_key(
                world_size=w,
                num_pages=DCP_DEDUP_U32_WIDE_MAX_PAGES + 1,
                local_page_records=128,
            )
            is False
        )
        assert (
            can_use_u32_physical_key(
                world_size=w,
                num_pages=DCP_DEDUP_U32_MAX_PAGES + 1,
                local_page_records=128,
                u32_wide_pages=False,
            )
            is False
        )
        assert (
            can_use_u32_physical_key(
                world_size=w,
                num_pages=904_838,
                local_page_records=DCP_DEDUP_U32_MAX_OFF + 1,
            )
            is False
        )

    for w in (5, 8, 16):
        assert u32_max_pages_for_world_size(w) == DCP_DEDUP_U32_MAX_PAGES
        assert (
            can_use_u32_physical_key(
                world_size=w, num_pages=DCP_DEDUP_U32_MAX_PAGES, local_page_records=128
            )
            is True
        )
        assert (
            can_use_u32_physical_key(
                world_size=w,
                num_pages=DCP_DEDUP_U32_MAX_PAGES + 1,
                local_page_records=128,
            )
            is False
        )
        assert (
            can_use_u32_physical_key(
                world_size=w, num_pages=100, local_page_records=128, u32_wide_pages=True
            )
            is False
        )
        with pytest.raises(ValueError, match="wide-page"):
            resolve_u32_key_layout(world_size=w, u32_wide_pages=True)

    # Boundary bit encoding at world_size=4, owner=3: max non-OOB key == 0x6FFF_FFFF,
    # max OOB key == 0x7000_0000, both strictly below INT32_MAX (0x7FFF_FFFF).
    max_page = DCP_DEDUP_U32_WIDE_MAX_PAGES - 1  # 2,097,151
    pt_w4 = torch.tensor([[max_page, -1, 904_837, 0]], dtype=torch.int32)
    # group_records=16, local_page_records=128, world_size=4:
    # owner=3, local_page=0, off=127 -> cycle=7, rem=15, global_group = 7*4 + 3 = 31 -> g = 31*16 + 15 = 511.
    # owner=3, local_page=1, off=0 -> cycle=8, rem=0, global_group = 8*4 + 3 = 35 -> g = 35*16 = 560 (pt[0,1] == -1 -> OOB).
    # owner=3, local_page=2, off=5 -> cycle=16, rem=5, global_group = 16*4 + 3 = 67 -> g = 67*16 + 5 = 1077 (phys=904_837).
    gi_w4 = torch.tensor([[511, 560, 1077, -1]], dtype=torch.int32)
    # Default encode_dcp_physical_keys_gpu keeps standard 19-bit layout (rejecting >524,288 pages).
    with pytest.raises(ValueError, match="use_u32=True requires"):
        encode_dcp_physical_keys_gpu(
            gi_w4,
            pt_w4,
            world_size=4,
            group_records=16,
            local_page_records=128,
            num_pages=DCP_DEDUP_U32_WIDE_MAX_PAGES,
            use_u32=True,
        )

    k32_w4 = encode_dcp_physical_keys_gpu(
        gi_w4,
        pt_w4,
        world_size=4,
        group_records=16,
        local_page_records=128,
        num_pages=DCP_DEDUP_U32_WIDE_MAX_PAGES,
        use_u32=True,
        u32_wide_pages=True,
    )
    assert k32_w4.tolist() == [
        0x6FFF_FFFF,
        (3 << DCP_DEDUP_U32_WIDE_OWNER_SHIFT) | (1 << DCP_DEDUP_U32_WIDE_OOB_BIT),
        (3 << DCP_DEDUP_U32_WIDE_OWNER_SHIFT) | (904_837 << 7) | 5,
        DCP_DEDUP_U32_INVALID_KEY,
    ]
    assert k32_w4[1].item() == 0x7000_0000

    # Bit-exact parity between 21-bit wide u32 and int64 compaction for world_size=3 and 4
    # with physical page IDs spanning > 524,288 up to 2,097,151.
    for w in (3, 4):
        rows, topk = 6, 32
        pt = torch.tensor(
            [
                [0, 524_288, 904_837, max_page],
                [524_288, -1, 904_837, DCP_DEDUP_U32_WIDE_MAX_PAGES],
                [904_837, max_page, 123_456, 777_777],
            ],
            dtype=torch.int32,
        )
        req = torch.tensor([0, 0, 1, 1, 2, -1], dtype=torch.int32)
        gen = torch.Generator().manual_seed(1200 + w)
        gi = torch.randint(
            0, 4 * w * 128, (rows, topk), generator=gen, dtype=torch.int32
        )
        gi[0, :4] = -1
        gi[3, 0] = 5 * w * 128  # OOB local_page

        res_u32 = compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=w,
            group_records=16,
            local_page_records=128,
            request_ids=req,
            num_pages=DCP_DEDUP_U32_WIDE_MAX_PAGES,
            slot_offset=32,
            prefer_u32=True,
        )
        res_i64 = compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=w,
            group_records=16,
            local_page_records=128,
            request_ids=req,
            num_pages=DCP_DEDUP_U32_WIDE_MAX_PAGES,
            slot_offset=32,
            prefer_u32=False,
        )
        assert torch.equal(res_u32.unique_keys, res_i64.unique_keys)
        assert torch.equal(res_u32.unique_count, res_i64.unique_count)
        assert torch.equal(res_u32.total_unique, res_i64.total_unique)
        assert torch.equal(res_u32.rank_offsets, res_i64.rank_offsets)
        assert torch.equal(res_u32.scratch_indices, res_i64.scratch_indices)
        assert torch.equal(res_u32.overflow, res_i64.overflow)

        # Explicit two-step encode -> compact_encoded roundtrip with u32_wide_pages=True.
        enc = encode_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=w,
            group_records=16,
            local_page_records=128,
            request_ids=req,
            num_pages=DCP_DEDUP_U32_WIDE_MAX_PAGES,
            use_u32=True,
            u32_wide_pages=True,
        )
        res_2step = compact_encoded_dcp_keys_gpu(
            enc,
            rows=rows,
            topk=topk,
            world_size=w,
            max_unique=rows * topk,
            slot_offset=32,
            u32_wide_pages=True,
        )
        assert torch.equal(res_2step.unique_keys, res_i64.unique_keys)
        assert torch.equal(res_2step.scratch_indices, res_i64.scratch_indices)
        assert torch.equal(res_2step.rank_offsets, res_i64.rank_offsets)

    # L20 delta with 904,838 pages at world_size=3 matches int64 baseline.
    pt_l20 = torch.tensor([[904_837, 524_288, 12, -1]], dtype=torch.int32)
    gi_base = torch.tensor([[0, 16, 32, 3 * 128 + 1]], dtype=torch.int32)
    gi_cur = torch.tensor([[0, 16, 2 * 3 * 128 + 5, -1]], dtype=torch.int32)
    base_plan = compact_dcp_physical_keys_gpu(
        gi_base,
        pt_l20,
        world_size=3,
        group_records=16,
        local_page_records=128,
        num_pages=904_838,
        max_unique=8,
        slot_offset=8,
    )
    d_u32 = compact_dcp_l20_delta_gpu(
        gi_cur,
        pt_l20,
        base_plan.unique_keys,
        base_plan.unique_count,
        torch.tensor([True], dtype=torch.bool),
        world_size=3,
        group_records=16,
        local_page_records=128,
        base_offset=8,
        delta_offset=16,
        delta_cap=4,
        fallback_offset=0,
        slot_capacity=8,
        num_pages=904_838,
        prefer_u32=True,
    )
    d_i64 = compact_dcp_l20_delta_gpu(
        gi_cur,
        pt_l20,
        base_plan.unique_keys,
        base_plan.unique_count,
        torch.tensor([True], dtype=torch.bool),
        world_size=3,
        group_records=16,
        local_page_records=128,
        base_offset=8,
        delta_offset=16,
        delta_cap=4,
        fallback_offset=0,
        slot_capacity=8,
        num_pages=904_838,
        prefer_u32=False,
    )
    assert torch.equal(d_u32.active_unique_keys, d_i64.active_unique_keys)
    assert torch.equal(d_u32.scratch_indices, d_i64.scratch_indices)
    assert torch.equal(d_u32.active_rank_offsets, d_i64.active_rank_offsets)


def test_scratch_indices_out_fill_tail_and_skip_canonicalize(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify scratch_indices_out aliasing/in-place writes, fill_invalid_tail, and _skip_canonicalize."""
    from b12x.comm.pcie import _dcp_kv_dedup_compact as compact_mod

    rows, topk = 4, 16
    pt = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32)
    req = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    gen = torch.Generator().manual_seed(321)
    gi = torch.randint(0, 2 * 3 * 128, (rows, topk), generator=gen, dtype=torch.int32)
    gi[0, :3] = -1

    # 1. Preallocated scratch_indices_out writes directly in-place on both sorted & sort-free paths.
    for sort_free in (False, True):
        out_buf = torch.full((rows, topk), 999, dtype=torch.int32)
        res = compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            request_ids=req,
            num_pages=16,
            slot_offset=12,
            scratch_indices_out=out_buf,
            fill_invalid_tail=False,
            sort_free=sort_free,
        )
        assert res.scratch_indices is out_buf
        assert out_buf[0, :3].tolist() == [-1, -1, -1]
        assert bool((out_buf[0, 3:] >= 12).all())

        # Overflow writes -1 directly into scratch_indices_out.
        out_ovf = torch.full((rows, topk), 777, dtype=torch.int32)
        res_ovf = compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            request_ids=req,
            num_pages=16,
            max_unique=2,
            scratch_indices_out=out_ovf,
            sort_free=sort_free,
        )
        assert res_ovf.scratch_indices is out_ovf
        assert bool(res_ovf.overflow.item()) is True
        assert bool((out_ovf == -1).all())

    # Empty N=0 preserves scratch_indices_out identity.
    empty_out = torch.empty((0, topk), dtype=torch.int32)
    res_empty = compact_dcp_physical_keys_gpu(
        torch.empty((0, topk), dtype=torch.int32),
        torch.empty((0, 2), dtype=torch.int32),
        world_size=3,
        group_records=16,
        local_page_records=128,
        num_pages=16,
        max_unique=16,
        scratch_indices_out=empty_out,
        sort_free=True,
    )
    assert res_empty.scratch_indices is empty_out

    # 2. Validation rejects wrong shape/dtype/stride and aliasing with inputs,
    # while accepting a disjoint slice of the same underlying storage.
    with pytest.raises(ValueError, match="scratch_indices_out"):
        compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            request_ids=req,
            num_pages=16,
            scratch_indices_out=torch.empty((rows, topk), dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="scratch_indices_out"):
        compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            request_ids=req,
            num_pages=16,
            scratch_indices_out=torch.empty((rows * topk,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="scratch_indices_out"):
        compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            request_ids=req,
            num_pages=16,
            scratch_indices_out=torch.empty((rows, topk * 2), dtype=torch.int32)[
                :, ::2
            ],
        )
    with pytest.raises(ValueError, match="alias"):
        compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            request_ids=req,
            num_pages=16,
            scratch_indices_out=gi,
        )
    shared = torch.zeros((256,), dtype=torch.int32)
    req_s = shared[0:rows]
    overlap_out = shared[rows - 1 : rows - 1 + rows * topk].view(rows, topk)
    with pytest.raises(ValueError, match="alias"):
        compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            request_ids=req_s,
            num_pages=16,
            scratch_indices_out=overlap_out,
        )
    keys_s = shared[0 : rows * topk]
    with pytest.raises(ValueError, match="alias"):
        compact_encoded_dcp_keys_gpu(
            keys_s,
            rows=rows,
            topk=topk,
            world_size=3,
            max_unique=rows * topk,
            scratch_indices_out=keys_s.view(rows, topk),
        )
    disjoint_out = shared[128 : 128 + rows * topk].view(rows, topk)
    res_disjoint = compact_dcp_physical_keys_gpu(
        gi,
        pt,
        world_size=3,
        group_records=16,
        local_page_records=128,
        request_ids=req_s,
        num_pages=16,
        scratch_indices_out=disjoint_out,
        sort_free=True,
    )
    assert res_disjoint.scratch_indices is disjoint_out

    # 3. compact_dcp_physical_keys_gpu skips redundant _canonicalize_packed_keys,
    # whereas direct public compact_encoded_dcp_keys_gpu still invokes it by default.
    canon_calls: list[int] = []
    orig_canon = compact_mod._canonicalize_packed_keys

    def _spy_canon(*args, **kwargs):
        canon_calls.append(1)
        return orig_canon(*args, **kwargs)

    monkeypatch.setattr(compact_mod, "_canonicalize_packed_keys", _spy_canon)
    compact_dcp_physical_keys_gpu(
        gi,
        pt,
        world_size=3,
        group_records=16,
        local_page_records=128,
        request_ids=req,
        num_pages=16,
        sort_free=False,
    )
    assert canon_calls == []

    enc = encode_dcp_physical_keys_gpu(
        gi,
        pt,
        world_size=3,
        group_records=16,
        local_page_records=128,
        request_ids=req,
        num_pages=16,
        use_u32=True,
    )
    compact_encoded_dcp_keys_gpu(
        enc, rows=rows, topk=topk, world_size=3, max_unique=rows * topk
    )
    assert canon_calls == [1]

    # 4. Triton compaction kernels guard tail-fill behind FILL_INVALID_TAIL.
    for kname in ("_compact_single_cta_kernel", "_compact_pass2_scatter_kernel"):
        k_src = inspect.getsource(getattr(compact_mod, kname).fn)
        assert "FILL_INVALID_TAIL: tl.constexpr" in k_src
        assert "if FILL_INVALID_TAIL:" in k_src


@pytest.mark.parametrize("world_size", [2, 3, 4, 8])
@pytest.mark.parametrize("empty_rank", [None, 0, "last", "all"])
def test_sort_free_hash_compactor_bit_exact_kv_and_ordering_invariants(
    world_size: int, empty_rank: int | str | None
):
    """Verify sort-free hash compaction matches baseline KV bit-for-bit and preserves invariants."""
    rows, topk = 8, 64
    group_records, local_page_records = 8, 64
    pt, caches, num_pages = _make_shared_prefix_fixture(
        world_size=world_size,
        num_requests=4,
        shared_pages=2,
        private_pages=1,
        local_page_records=local_page_records,
        seed=4040 + world_size,
    )
    pt[0, 0] = -1
    pt[1, 2] = num_pages + 3
    rank_pts = [pt.clone() for _ in range(world_size)]
    req_ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, -1], dtype=torch.int32)

    gen = torch.Generator().manual_seed(9090 + world_size)
    max_g = 3 * world_size * local_page_records
    gi = torch.randint(0, max_g, (rows, topk), generator=gen, dtype=torch.int32)
    gi[0, :6] = -1
    gi[2, 5] = max_g + 123  # OOB local_page -> oob_zero=1
    if empty_rank == "all":
        gi.fill_(-1)
    elif empty_rank is not None:
        drop_rank = world_size - 1 if empty_rank == "last" else int(empty_rank)
        owners = (gi.clamp_min(0) // group_records) % world_size
        gi = torch.where(owners == drop_rank, torch.full_like(gi, -1), gi)

    plan_hash = compact_dcp_physical_keys_gpu(
        gi,
        pt,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_ids,
        num_pages=num_pages,
        sort_free=True,
    )
    plan_sorted = compact_dcp_physical_keys_gpu(
        gi,
        pt,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_ids,
        num_pages=num_pages,
        sort_free=False,
    )
    # Exact same per-rank counts, total unique keys, and overflow status.
    assert torch.equal(plan_hash.unique_count, plan_sorted.unique_count)
    assert torch.equal(plan_hash.total_unique, plan_sorted.total_unique)
    assert torch.equal(plan_hash.rank_offsets, plan_sorted.rank_offsets)
    assert torch.equal(plan_hash.overflow, plan_sorted.overflow)

    # Verify strict owner-contiguous slices and ascending first-appearance order per owner.
    u_cnt = int(plan_hash.unique_count.item())
    flat_gi = gi.reshape(-1)
    flat_keys_i64 = encode_dcp_physical_keys_gpu(
        gi,
        pt,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_ids,
        num_pages=num_pages,
        use_u32=False,
    )
    first_pos_of: dict[int, int] = {}
    for pos, k_val in enumerate(flat_keys_i64.tolist()):
        if k_val != DCP_DEDUP_INVALID_KEY and k_val not in first_pos_of:
            first_pos_of[k_val] = pos
    for r in range(world_size):
        u0 = int(plan_hash.rank_offsets[r].item())
        u1 = int(plan_hash.rank_offsets[r + 1].item())
        assert 0 <= u0 <= u1 <= u_cnt
        slice_keys = plan_hash.unique_keys[u0:u1].tolist()
        for k_val in slice_keys:
            assert ((k_val >> DCP_DEDUP_OWNER_SHIFT) & 0x1F) == r
        first_positions = [first_pos_of[k_val] for k_val in slice_keys]
        assert first_positions == sorted(first_positions)
    assert bool((plan_hash.unique_keys[u_cnt:] == DCP_DEDUP_INVALID_KEY).all())

    # Materialized KV matches baseline kv_gather_reference bit-for-bit.
    slab = kv_gather_dedup_reference(
        plan_hash.unique_keys,
        plan_hash.rank_offsets,
        plan_hash.unique_count,
        caches,
        total_slots=rows * topk,
        dst_slot_offset=0,
    )
    dedup_mla = as_compressed_mla_kv_view(
        slab.view(rows, topk, NVFP4_LATENT_RECORD_BYTES), indexed_page_size=64
    )
    got_mat, got_valid = _materialize_mla_view(dedup_mla, plan_hash.scratch_indices)

    base_kv, base_idx = kv_gather_reference(
        gi,
        caches,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_ids,
    )
    exp_mat, exp_valid = _materialize_mla_view(
        as_compressed_mla_kv_view(base_kv, indexed_page_size=64), base_idx
    )
    assert torch.equal(got_valid, exp_valid)
    assert torch.equal(got_mat, exp_mat)


def test_sort_free_hash_edge_cases_and_fallbacks():
    """Verify sort-free edge cases: SHARED_PT_ROW, num_pages=0, int64 inputs, max_unique=0, fallbacks."""
    # 1. SHARED_PT_ROW (pt_rows == 1) + int64 inputs + slot_offset > 0.
    pt_shared = torch.tensor([[3, 7, -1, 1]], dtype=torch.int64)
    gi_i64 = torch.tensor(
        [[0, 16, 32, 0, -1, 3 * 128 + 5], [32, 16, 4 * 128 + 1, 7, 7, -5]],
        dtype=torch.int64,
    )
    res_hash = compact_dcp_physical_keys_gpu(
        gi_i64,
        pt_shared,
        world_size=3,
        group_records=16,
        local_page_records=128,
        num_pages=16,
        slot_offset=100,
        sort_free=True,
    )
    assert not bool(res_hash.overflow.item())
    # Reconstruct every valid position via unique_keys[scratch_indices - slot_offset].
    exp_keys = encode_dcp_physical_keys_gpu(
        gi_i64,
        pt_shared,
        world_size=3,
        group_records=16,
        local_page_records=128,
        num_pages=16,
        use_u32=False,
    ).view_as(gi_i64)
    for r in range(gi_i64.shape[0]):
        for c in range(gi_i64.shape[1]):
            si = int(res_hash.scratch_indices[r, c].item())
            if int(gi_i64[r, c].item()) < 0:
                assert si == -1
            else:
                assert int(res_hash.unique_keys[si - 100].item()) == int(
                    exp_keys[r, c].item()
                )

    # 2. num_pages=0 maps all valid entries to owner's oob_zero=1 key (1 unique per present owner).
    res_p0 = compact_dcp_physical_keys_gpu(
        gi_i64,
        pt_shared,
        world_size=3,
        group_records=16,
        local_page_records=128,
        num_pages=0,
        sort_free=True,
    )
    assert int(res_p0.unique_count.item()) == 3
    assert res_p0.rank_offsets.tolist() == [0, 1, 2, 3]
    for r in range(3):
        assert int(res_p0.unique_keys[r].item()) == (
            (r << DCP_DEDUP_OWNER_SHIFT) | (1 << DCP_DEDUP_OOB_BIT)
        )

    # 3. max_unique == 0 overflows cleanly when valid entries exist, and succeeds on empty tile.
    res_cap0 = compact_dcp_physical_keys_gpu(
        gi_i64,
        pt_shared,
        world_size=3,
        group_records=16,
        local_page_records=128,
        num_pages=16,
        max_unique=0,
        sort_free=True,
    )
    assert bool(res_cap0.overflow.item()) is True
    assert int(res_cap0.unique_count.item()) == 0
    assert int(res_cap0.total_unique.item()) == int(res_hash.total_unique.item())
    assert res_cap0.rank_offsets.tolist() == [0, 0, 0, 0]
    assert bool((res_cap0.scratch_indices == -1).all())

    res_cap0_empty = compact_dcp_physical_keys_gpu(
        torch.full((2, 6), -1, dtype=torch.int32),
        pt_shared.to(torch.int32),
        world_size=3,
        group_records=16,
        local_page_records=128,
        num_pages=16,
        max_unique=0,
        sort_free=True,
    )
    assert bool(res_cap0_empty.overflow.item()) is False
    assert int(res_cap0_empty.unique_count.item()) == 0
    assert int(res_cap0_empty.total_unique.item()) == 0

    # 4. Graceful fallback to sorted path when prefer_u32=False, num_pages > max_pages, or n == 0.
    res_fb_i64 = compact_dcp_physical_keys_gpu(
        gi_i64,
        pt_shared,
        world_size=3,
        group_records=16,
        local_page_records=128,
        num_pages=16,
        prefer_u32=False,
        sort_free=True,
    )
    res_sorted_i64 = compact_dcp_physical_keys_gpu(
        gi_i64,
        pt_shared,
        world_size=3,
        group_records=16,
        local_page_records=128,
        num_pages=16,
        prefer_u32=False,
        sort_free=False,
    )
    assert torch.equal(res_fb_i64.unique_keys, res_sorted_i64.unique_keys)
    assert torch.equal(res_fb_i64.scratch_indices, res_sorted_i64.scratch_indices)

    res_fb_big_pages = compact_dcp_physical_keys_gpu(
        gi_i64,
        pt_shared,
        world_size=3,
        group_records=16,
        local_page_records=128,
        num_pages=DCP_DEDUP_U32_WIDE_MAX_PAGES + 1,
        prefer_u32=True,
        sort_free=True,
    )
    assert int(res_fb_big_pages.unique_count.item()) == int(
        res_hash.unique_count.item()
    )

    # Direct hash entry point rejects oversized num_pages and oversized chunk counts.
    with pytest.raises(ValueError, match="31-bit"):
        compact_dcp_physical_keys_hash_cute(
            gi_i64,
            pt_shared,
            world_size=3,
            group_records=16,
            local_page_records=128,
            num_pages=DCP_DEDUP_U32_WIDE_MAX_PAGES + 1,
        )


def _simulate_hash_five_kernels_cpu(
    global_indices: torch.Tensor,
    page_table: torch.Tensor,
    *,
    world_size: int,
    group_records: int,
    local_page_records: int,
    request_ids: torch.Tensor | None,
    num_pages: int,
    max_unique: int,
    slot_offset: int,
    u32_wide_pages: bool,
    fill_invalid_tail: bool,
    max_blocks: int,
    insert_order: str = "reversed",
):
    """Faithful multi-CTA CPU simulation of the 5-kernel CuTe hash pipeline under clamped grids."""
    from b12x.comm.pcie._dcp_kv_dedup_hash_cute import (
        _HASH_CHUNK_SIZE,
        _hash_grid_blocks,
        _hash_table_size,
    )

    def _hash32(k: int) -> int:
        h = (k ^ (k >> 16)) & 0xFFFF_FFFF
        h = (h * 0x85EBCA6B) & 0xFFFF_FFFF
        h = (h ^ (h >> 13)) & 0xFFFF_FFFF
        h = (h * 0xC2B2AE35) & 0xFFFF_FFFF
        h = (h ^ (h >> 16)) & 0xFFFF_FFFF
        return h

    def _expand_u32(k32: int) -> int:
        if u32_wide_pages:
            owner = (k32 >> 29) & 0x3
            oob = (k32 >> 28) & 1
            phys = (k32 >> 7) & 0x1FFFFF
        else:
            owner = (k32 >> 27) & 0xF
            oob = (k32 >> 26) & 1
            phys = (k32 >> 7) & 0x7FFFF
        off = k32 & 0x7F
        return (owner << 58) | (oob << 57) | (phys << 10) | off

    rows, topk = (int(v) for v in global_indices.shape)
    pt_rows, page_width = (int(v) for v in page_table.shape)
    n = rows * topk
    table_size = _hash_table_size(n)
    table_mask = table_size - 1
    num_chunks = (n + _HASH_CHUNK_SIZE - 1) // _HASH_CHUNK_SIZE
    owner_shift = 29 if u32_wide_pages else 27
    owner_mask = 0x3 if u32_wide_pages else 0xF
    oob_bit = 28 if u32_wide_pages else 26
    empty_u64 = 0xFFFF_FFFF_FFFF_FFFF

    # Kernel 0: _HashClearLaunch
    table = [empty_u64] * table_size
    has_valid = 0
    table_uid = [0x12345678] * table_size  # intentionally uninitialized sentinel
    pos_to_slot = [-99] * n
    scratch = [0x22222222] * n
    block_owner_counts = [0x33333333] * (world_size * num_chunks)
    unique_keys = [0x44444444] * max_unique
    unique_count = -1
    total_unique = -1
    rank_offsets = [-1] * (world_size + 1)
    overflow = False

    # Kernel 1: _HashEncodeInsertLaunch with adversarial thread scheduling order.
    positions = list(range(n))
    if insert_order == "reversed":
        positions.reverse()
    elif insert_order == "shuffled":
        gen = torch.Generator().manual_seed(777)
        positions = torch.randperm(n, generator=gen).tolist()

    gi_flat = global_indices.reshape(-1).tolist()
    req_list = None if request_ids is None else request_ids.tolist()
    pt_list = page_table.tolist()

    for i in positions:
        g = int(gi_flat[i])
        if g < 0:
            pos_to_slot[i] = -1
            scratch[i] = -1
            continue
        has_valid |= 1
        gg = g // group_records
        owner = gg % world_size
        local_rec = (gg // world_size) * group_records + (g - gg * group_records)
        local_page = local_rec // local_page_records
        off_in_page = local_rec - local_page * local_page_records
        row = i // topk
        if req_list is not None:
            pt_row = int(req_list[row])
        elif pt_rows == 1:
            pt_row = 0
        else:
            pt_row = row
        phys_ok = False
        safe_phys = 0
        safe_off = 0
        if 0 <= pt_row < pt_rows and 0 <= local_page < page_width:
            phys_raw = int(pt_list[pt_row][local_page])
            if 0 <= phys_raw < num_pages:
                phys_ok = True
                safe_phys = phys_raw
                safe_off = off_in_page
        oob_zero = 0 if phys_ok else 1
        key32 = (
            (owner << owner_shift) | (oob_zero << oob_bit) | (safe_phys << 7) | safe_off
        )
        val = (key32 << 32) | i

        slot = _hash32(key32) & table_mask
        found = -1
        for _ in range(table_size):
            cur = table[slot]
            if cur == empty_u64:
                table[slot] = val
                found = slot
                break
            if (cur >> 32) == key32:
                if (cur & 0xFFFF_FFFF) > i:
                    table[slot] = min(cur, val)
                found = slot
                break
            slot = (slot + 1) & table_mask
        assert found >= 0
        pos_to_slot[i] = found

    # Kernel 2: _HashBlockCountLaunch under clamped grid2 <= max_blocks
    grid2 = _hash_grid_blocks(num_chunks, max_blocks=max_blocks)
    if has_valid == 0:
        unique_count = 0
        total_unique = 0
        overflow = False
        rank_offsets = [0] * (world_size + 1)
    else:
        for bidx in range(grid2):
            chunk_id = bidx
            while chunk_id < num_chunks:
                counts = [0] * world_size
                for tidx in range(_HASH_CHUNK_SIZE):
                    i = chunk_id * _HASH_CHUNK_SIZE + tidx
                    if i >= n:
                        continue
                    s = pos_to_slot[i]
                    if s >= 0 and (table[s] & 0xFFFF_FFFF) == i:
                        k32 = table[s] >> 32
                        own = (k32 >> owner_shift) & owner_mask
                        counts[own] += 1
                for p in range(world_size):
                    block_owner_counts[p * num_chunks + chunk_id] = counts[p]
                chunk_id += grid2

    # Kernel 3: _HashAssignUidsLaunch under clamped grid3 <= max_blocks
    num_out_chunks = (
        (max_unique + _HASH_CHUNK_SIZE - 1) // _HASH_CHUNK_SIZE
        if fill_invalid_tail
        else 1
    )
    grid3 = _hash_grid_blocks(max(num_chunks, num_out_chunks, 1), max_blocks=max_blocks)
    if has_valid == 0:
        if fill_invalid_tail:
            for bidx in range(grid3):
                for tidx in range(_HASH_CHUNK_SIZE):
                    o_idx = bidx * _HASH_CHUNK_SIZE + tidx
                    while o_idx < max_unique:
                        unique_keys[o_idx] = DCP_DEDUP_INVALID_KEY
                        o_idx += grid3 * _HASH_CHUNK_SIZE
    else:
        for bidx in range(grid3):
            owner_total = [
                sum(block_owner_counts[p * num_chunks + c] for c in range(num_chunks))
                for p in range(world_size)
            ]
            chunk_prefix = [
                sum(
                    block_owner_counts[p * num_chunks + c]
                    for c in range(min(bidx, num_chunks))
                )
                for p in range(world_size)
            ]
            s_rank_offsets = [0]
            for p in range(world_size):
                s_rank_offsets.append(s_rank_offsets[-1] + owner_total[p])
            total_u = s_rank_offsets[-1]
            ovf = total_u > max_unique
            eff_u = 0 if ovf else total_u
            if bidx == 0:
                total_unique = total_u
                unique_count = eff_u
                overflow = ovf
                rank_offsets = [0] * (world_size + 1) if ovf else list(s_rank_offsets)

            chunk_id = bidx
            while chunk_id < num_chunks:
                local_seen = [0] * world_size
                for tidx in range(_HASH_CHUNK_SIZE):
                    i = chunk_id * _HASH_CHUNK_SIZE + tidx
                    if i >= n:
                        continue
                    s = pos_to_slot[i]
                    if s >= 0 and (table[s] & 0xFFFF_FFFF) == i:
                        k32 = table[s] >> 32
                        own = (k32 >> owner_shift) & owner_mask
                        uid = s_rank_offsets[own] + chunk_prefix[own] + local_seen[own]
                        local_seen[own] += 1
                        if ovf:
                            table_uid[s] = -1
                        else:
                            table_uid[s] = uid + slot_offset
                            if uid < max_unique:
                                unique_keys[uid] = _expand_u32(k32)
                next_chunk = chunk_id + grid3
                if next_chunk < num_chunks:
                    for p in range(world_size):
                        chunk_prefix[p] += sum(
                            block_owner_counts[p * num_chunks + c]
                            for c in range(chunk_id, next_chunk)
                        )
                chunk_id = next_chunk

            if fill_invalid_tail:
                for tidx in range(_HASH_CHUNK_SIZE):
                    o_idx = eff_u + bidx * _HASH_CHUNK_SIZE + tidx
                    while o_idx < max_unique:
                        unique_keys[o_idx] = DCP_DEDUP_INVALID_KEY
                        o_idx += grid3 * _HASH_CHUNK_SIZE

    # Kernel 4: _HashRemapScratchLaunch under clamped grid4 <= max_blocks
    grid4 = _hash_grid_blocks(
        (n + _HASH_CHUNK_SIZE - 1) // _HASH_CHUNK_SIZE, max_blocks=max_blocks
    )
    if has_valid != 0:
        for bidx in range(grid4):
            for tidx in range(_HASH_CHUNK_SIZE):
                i = bidx * _HASH_CHUNK_SIZE + tidx
                while i < n:
                    s = pos_to_slot[i]
                    if s >= 0:
                        scratch[i] = table_uid[s]
                    i += grid4 * _HASH_CHUNK_SIZE

    return {
        "unique_keys": torch.tensor(unique_keys, dtype=torch.int64),
        "unique_count": torch.tensor([unique_count], dtype=torch.int32),
        "total_unique": torch.tensor([total_unique], dtype=torch.int32),
        "rank_offsets": torch.tensor(rank_offsets, dtype=torch.int32),
        "scratch_indices": torch.tensor(scratch, dtype=torch.int32).view(rows, topk),
        "overflow": torch.tensor([overflow], dtype=torch.bool),
    }


@pytest.mark.parametrize("max_blocks", [1, 2, 3, 188])
@pytest.mark.parametrize("insert_order", ["reversed", "shuffled"])
def test_sort_free_hash_five_kernel_simulation_clamped_grids_and_order_invariance(
    max_blocks: int, insert_order: str
):
    """Simulate all 5 CuTe hash kernels under clamped grids and adversarial thread order."""
    from b12x.comm.pcie._dcp_kv_dedup_hash_cute import _compact_dcp_hash_reference

    # Multi-chunk case: 20 rows x 64 topk = 1,280 elements -> 3 chunks (tests delta prefix advance!).
    world_size = 3
    rows, topk = 20, 64
    pt = torch.tensor(
        [
            [0, 524_288, 904_837, -1],
            [0, 524_288, 700_000, 904_837],
            [904_837, 1_500_000, 2_097_151, 524_288],
        ],
        dtype=torch.int32,
    )
    req = torch.tensor([i % 3 for i in range(rows)], dtype=torch.int32)
    req[-1] = -1
    gen = torch.Generator().manual_seed(202612)
    gi = torch.randint(
        0, 4 * world_size * 128, (rows, topk), generator=gen, dtype=torch.int32
    )
    gi[0, :10] = -1
    gi[7, :] = -1
    gi[12, 3] = 5 * world_size * 128

    for max_u, fill_tail, all_empty in (
        (rows * topk + 512, True, False),  # cap > n tests extra tail-fill chunks
        (rows * topk, False, False),
        (16, True, False),  # overflow case
        (0, True, False),  # zero-capacity overflow
        (rows * topk, True, True),  # empty-tile fast exit with tail fill
        (rows * topk, False, True),  # empty-tile fast exit without tail fill
    ):
        gi_case = torch.full_like(gi, -1) if all_empty else gi
        sim = _simulate_hash_five_kernels_cpu(
            gi_case,
            pt,
            world_size=world_size,
            group_records=16,
            local_page_records=128,
            request_ids=req,
            num_pages=DCP_DEDUP_U32_WIDE_MAX_PAGES,
            max_unique=max_u,
            slot_offset=64,
            u32_wide_pages=True,
            fill_invalid_tail=fill_tail,
            max_blocks=max_blocks,
            insert_order=insert_order,
        )
        ref = _compact_dcp_hash_reference(
            gi_case,
            pt,
            world_size=world_size,
            group_records=16,
            local_page_records=128,
            request_ids=req,
            num_pages=DCP_DEDUP_U32_WIDE_MAX_PAGES,
            max_unique=max_u,
            slot_offset=64,
            u32_wide_pages=True,
            fill_invalid_tail=fill_tail,
        )
        assert torch.equal(sim["unique_count"], ref.unique_count)
        assert torch.equal(sim["total_unique"], ref.total_unique)
        assert torch.equal(sim["rank_offsets"], ref.rank_offsets)
        assert torch.equal(sim["scratch_indices"], ref.scratch_indices)
        assert torch.equal(sim["overflow"], ref.overflow)
        eff_u = int(ref.unique_count.item())
        if eff_u > 0:
            assert torch.equal(sim["unique_keys"][:eff_u], ref.unique_keys[:eff_u])
        if fill_tail:
            assert torch.equal(sim["unique_keys"], ref.unique_keys)


def test_sort_free_hash_cute_launchers_warmup_and_scf_ast_hygiene(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify CuTe hash launch classes, mock compile wiring, warmup guards, and SCF AST hygiene."""
    from contextlib import contextmanager
    from b12x.comm.pcie import _dcp_kv_dedup_hash_cute as hash_mod

    # 1. All 5 CuTe launch classes instantiate cleanly across TP=2/3/4 (wide) and TP=8/16 (std).
    hash_mod._HashClearLaunch(threads=512)
    hash_mod._HashRemapScratchLaunch(threads=512)
    for w, wide in (
        (2, True),
        (3, True),
        (4, True),
        (3, False),
        (8, False),
        (16, False),
    ):
        hash_mod._HashEncodeInsertLaunch(
            world_size=w,
            u32_wide_pages=wide,
            has_request_ids=True,
            gi_is_i64=True,
            pt_is_i64=True,
            req_is_i64=True,
        )
        hash_mod._HashEncodeInsertLaunch(
            world_size=w,
            u32_wide_pages=wide,
            has_request_ids=False,
            shared_pt_row=True,
        )
        hash_mod._HashBlockCountLaunch(world_size=w, u32_wide_pages=wide)
        hash_mod._HashAssignUidsLaunch(
            world_size=w, u32_wide_pages=wide, fill_invalid_tail=True
        )
        hash_mod._HashAssignUidsLaunch(
            world_size=w, u32_wide_pages=wide, fill_invalid_tail=False
        )

    # Grid clamp helper enforces positive integer bounds and caps at _MAX_HASH_GRID_BLOCKS.
    assert hash_mod._hash_grid_blocks(2048) == hash_mod._MAX_HASH_GRID_BLOCKS
    assert hash_mod._hash_grid_blocks(192, max_blocks=32) == 32
    assert hash_mod._hash_grid_blocks(0, max_blocks=32) == 1
    for bad_mb in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError, match="max_blocks"):
            hash_mod._hash_grid_blocks(16, max_blocks=bad_mb)  # type: ignore[arg-type]

    # 2. Mock b12x_compile wiring across all 5 compiled launchers and warmup_dcp_dedup_hash_cute.
    compiled_specs: list[str] = []
    guard_events: list[str] = []

    @contextmanager
    def _spy_device(dev):
        guard_events.append(f"enter:{dev}")
        try:
            yield
        finally:
            guard_events.append(f"exit:{dev}")

    monkeypatch.setattr(hash_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        hash_mod,
        "b12x_compile",
        lambda _launch, *_a, compile_spec=None, **_kw: (
            compiled_specs.append(compile_spec.kernel_id),
            (lambda *_ca: None),
        )[1],
    )
    monkeypatch.setattr(torch.cuda, "device", _spy_device)

    orig_cache_fns = (
        hash_mod._get_compiled_hash_clear,
        hash_mod._get_compiled_hash_encode_insert,
        hash_mod._get_compiled_hash_block_count,
        hash_mod._get_compiled_hash_assign_uids,
        hash_mod._get_compiled_hash_remap_scratch,
    )
    for cache_fn in orig_cache_fns:
        cache_fn.cache_clear()

    try:
        # CPU warmup validates args and returns cleanly without compiling.
        warmup_dcp_dedup_hash_cute("cpu", world_size=3)
        assert compiled_specs == []

        with pytest.raises(ValueError, match="indices_dtype"):
            warmup_dcp_dedup_hash_cute("cpu", world_size=3, indices_dtype=torch.float32)
        with pytest.raises(ValueError, match="wide-page"):
            warmup_dcp_dedup_hash_cute("cpu", world_size=8, u32_wide_pages=True)

        # CUDA warmup compiles all 5 kernels inside torch.cuda.device guard.
        warmup_dcp_dedup_hash_cute(
            "cuda:1",
            world_size=3,
            has_request_ids=False,
            fill_invalid_tail=None,
        )
        assert guard_events == ["enter:cuda:1", "exit:cuda:1"]
        assert compiled_specs == [
            "comm.pcie.dcp_kv_dedup_hash.clear",
            "comm.pcie.dcp_kv_dedup_hash.encode_insert",  # shared_pt_row=False
            "comm.pcie.dcp_kv_dedup_hash.encode_insert",  # shared_pt_row=True
            "comm.pcie.dcp_kv_dedup_hash.block_count",
            "comm.pcie.dcp_kv_dedup_hash.assign_uids",  # fill_invalid_tail=False
            "comm.pcie.dcp_kv_dedup_hash.assign_uids",  # fill_invalid_tail=True
            "comm.pcie.dcp_kv_dedup_hash.remap_scratch",
        ]

        # Verify CUDA launch orchestration clamps all 5 grids to visible_sms / max_blocks
        # and writes directly into preallocated scratch_indices_out.
        target_dev = torch.device("cuda", 1)
        launched_grids: list[tuple[str, int]] = []

        class _FakeCudaTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, t: torch.Tensor):
                return torch.Tensor._make_subclass(cls, t, require_grad=False)

            @property
            def device(self):
                return target_dev

            def contiguous(self, *args, **kwargs):
                return self

            def view(self, *shape):
                return _FakeCudaTensor(
                    torch.Tensor.view(self.as_subclass(torch.Tensor), *shape)
                )

        orig_empty = torch.empty
        monkeypatch.setattr(
            torch,
            "empty",
            lambda shape, dtype=None, device=None: (
                _FakeCudaTensor(orig_empty(shape, dtype=dtype))
                if device == target_dev
                else orig_empty(shape, dtype=dtype, device=device)
            ),
        )
        monkeypatch.setattr(hash_mod, "get_visible_sm_count", lambda _dev: 24)
        monkeypatch.setattr(
            hash_mod,
            "_get_compiled_hash_clear",
            lambda **_kw: (
                lambda *a, grid_x, **_k: launched_grids.append(("clear", grid_x))
            ),
        )
        monkeypatch.setattr(
            hash_mod,
            "_get_compiled_hash_encode_insert",
            lambda **_kw: (
                lambda *a, grid_x, **_k: launched_grids.append(("insert", grid_x))
            ),
        )
        monkeypatch.setattr(
            hash_mod,
            "_get_compiled_hash_block_count",
            lambda **_kw: (
                lambda *a, grid_x, **_k: launched_grids.append(("count", grid_x))
            ),
        )
        monkeypatch.setattr(
            hash_mod,
            "_get_compiled_hash_assign_uids",
            lambda **_kw: (
                lambda *a, grid_x, **_k: launched_grids.append(("assign", grid_x))
            ),
        )
        monkeypatch.setattr(
            hash_mod,
            "_get_compiled_hash_remap_scratch",
            lambda **_kw: (
                lambda *a, grid_x, **_k: launched_grids.append(("remap", grid_x))
            ),
        )

        gi_fake = _FakeCudaTensor(orig_empty((96, 512), dtype=torch.int32))
        pt_fake = _FakeCudaTensor(orig_empty((1, 16), dtype=torch.int32))
        si_fake = _FakeCudaTensor(orig_empty((96, 512), dtype=torch.int32))
        guard_events.clear()
        cuda_res = compact_dcp_physical_keys_hash_cute(
            gi_fake,
            pt_fake,
            world_size=3,
            group_records=16,
            local_page_records=128,
            num_pages=904_838,
            scratch_indices_out=si_fake,
            fill_invalid_tail=False,
        )
        assert guard_events == ["enter:cuda:1", "exit:cuda:1"]
        assert cuda_res.scratch_indices is si_fake
        assert [name for name, _ in launched_grids] == [
            "clear",
            "insert",
            "count",
            "assign",
            "remap",
        ]
        assert all(1 <= gx <= 24 for _, gx in launched_grids)
    finally:
        for cache_fn in orig_cache_fns:
            cache_fn.cache_clear()

    # 3. AST hygiene on _dcp_kv_dedup_hash_cute.py:
    # - Zero capture-unsafe torch.tensor() calls.
    # - torch.cuda.device guard in both CUDA entry points.
    # - Zero break/continue/return statements inside @cute.kernel methods (SCF-safe).
    hash_src = Path(hash_mod.__file__).resolve().read_text(encoding="utf-8")
    tree = ast.parse(hash_src, filename="_dcp_kv_dedup_hash_cute.py")
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "torch"
        ):
            assert node.func.attr != "tensor", (
                "capture-unsafe torch.tensor() call found"
            )

    for fn_name in (
        "compact_dcp_physical_keys_hash_cute",
        "warmup_dcp_dedup_hash_cute",
    ):
        assert "with torch.cuda.device(" in inspect.getsource(
            getattr(hash_mod, fn_name)
        )

    kernel_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            is_cute_kernel = any(
                isinstance(dec, ast.Attribute)
                and dec.attr == "kernel"
                and isinstance(dec.value, ast.Name)
                and dec.value.id == "cute"
                for dec in node.decorator_list
            )
            if is_cute_kernel:
                kernel_count += 1
                for sub in ast.walk(node):
                    assert not isinstance(sub, (ast.Break, ast.Continue, ast.Return)), (
                        f"SCF-unsafe {type(sub).__name__} in @cute.kernel {node.name}"
                    )
    assert kernel_count == 5


def test_hash_compactor_contract_fields_preresolve_int32_bounds_and_warmup(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify keys_sorted/tail_filled flags, pre-Kernel-0 resolution, int32 bounds, and rows=1 warmup."""
    from contextlib import contextmanager
    from b12x.comm.pcie import _dcp_kv_dedup_compact as compact_mod
    from b12x.comm.pcie import _dcp_kv_dedup_hash_cute as hash_mod

    gi = torch.tensor([[0, 16, 32, -1]], dtype=torch.int32)
    pt = torch.tensor([[0, 1]], dtype=torch.int32)

    # 1. keys_sorted and tail_filled accurately report ordering and tail-fill contracts.
    for fill_tail in (False, True):
        res_sorted = compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            num_pages=4,
            fill_invalid_tail=fill_tail,
            sort_free=False,
        )
        assert res_sorted.keys_sorted is True
        assert res_sorted.tail_filled is fill_tail

        res_hash = compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=3,
            group_records=16,
            local_page_records=128,
            num_pages=4,
            fill_invalid_tail=fill_tail,
            sort_free=True,
        )
        assert res_hash.keys_sorted is False
        assert res_hash.tail_filled is fill_tail

    # 2. Integer narrowing validation rejects out-of-int32 group_records and empty pt_rows when n > 0.
    with pytest.raises(ValueError, match="group_records"):
        compact_dcp_physical_keys_hash_cute(
            gi,
            pt,
            world_size=3,
            group_records=(1 << 31),
            local_page_records=128,
            num_pages=4,
        )
    with pytest.raises(ValueError, match="page_table rows"):
        compact_dcp_physical_keys_hash_cute(
            gi,
            torch.empty((0, 2), dtype=torch.int32),
            world_size=3,
            group_records=16,
            local_page_records=128,
            request_ids=torch.tensor([-1], dtype=torch.int32),
            num_pages=4,
        )

    # 3. All 5 hash launchers resolve before Kernel 0 (_HashClearLaunch) is submitted.
    target_dev = torch.device("cuda", 0)
    launched_ops: list[str] = []

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, t: torch.Tensor):
            return torch.Tensor._make_subclass(cls, t, require_grad=False)

        @property
        def device(self):
            return target_dev

        def contiguous(self, *args, **kwargs):
            return self

    @contextmanager
    def _noop_cuda_device(_dev):
        yield

    monkeypatch.setattr(torch.cuda, "device", _noop_cuda_device)
    monkeypatch.setattr(hash_mod, "get_visible_sm_count", lambda _dev: 32)
    monkeypatch.setattr(
        hash_mod,
        "_get_compiled_hash_clear",
        lambda **_kw: (lambda *_a, **_k: launched_ops.append("clear")),
    )
    monkeypatch.setattr(
        hash_mod,
        "_get_compiled_hash_encode_insert",
        lambda **_kw: (lambda *_a, **_k: launched_ops.append("insert")),
    )
    monkeypatch.setattr(
        hash_mod,
        "_get_compiled_hash_block_count",
        lambda **_kw: (lambda *_a, **_k: launched_ops.append("count")),
    )

    def _fail_assign(**_kw):
        raise RuntimeError("frozen assign resolution")

    monkeypatch.setattr(hash_mod, "_get_compiled_hash_assign_uids", _fail_assign)
    monkeypatch.setattr(
        hash_mod,
        "_get_compiled_hash_remap_scratch",
        lambda **_kw: (lambda *_a, **_k: launched_ops.append("remap")),
    )

    gi_fake = _FakeCudaTensor(torch.zeros((2, 4), dtype=torch.int32))
    pt_fake = _FakeCudaTensor(torch.zeros((1, 2), dtype=torch.int32))
    with pytest.raises(RuntimeError, match="frozen assign resolution"):
        compact_dcp_physical_keys_hash_cute(
            gi_fake,
            pt_fake,
            world_size=3,
            group_records=16,
            local_page_records=128,
            num_pages=4,
        )
    assert launched_ops == []

    # 4. warmup_dcp_dedup_compact_triton with sort_free=True and rows=1 invokes
    # warmup_dcp_dedup_hash_cute(..., shared_pt_row=None) so shared_pt_row=False is warmed.
    warm_hash_calls: list[dict] = []
    monkeypatch.setattr(
        hash_mod,
        "warmup_dcp_dedup_hash_cute",
        lambda dev, **kw: warm_hash_calls.append({"device": dev, **kw}),
    )
    monkeypatch.setattr(
        compact_mod, "compact_dcp_physical_keys_gpu", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, dtype=None, device=None: torch.empty(shape, dtype=dtype),
    )
    compact_mod.warmup_dcp_dedup_compact_triton(
        "cuda:0",
        rows=1,
        topk=64,
        world_size=3,
        has_request_ids=False,
        sort_free=True,
        fill_invalid_tail=False,
    )
    assert len(warm_hash_calls) == 1
    assert warm_hash_calls[0]["shared_pt_row"] is None
    assert warm_hash_calls[0]["has_request_ids"] is False
    assert warm_hash_calls[0]["fill_invalid_tail"] is False


@pytest.mark.parametrize(
    "world_size,u32_wide_pages",
    [(3, True), (8, False)],
)
def test_sort_free_hash_five_kernels_compile_offline_sm120a_and_emit_expected_ptx(
    tmp_path: Path,
    world_size: int,
    u32_wide_pages: bool,
):
    """Compile all 5 CuTe hash kernels offline for sm_120a and inspect emitted PTX."""
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Uint8, Uint32, Uint64

    from b12x._lib.utils.pointers import make_ptr
    from b12x.comm.pcie._dcp_kv_dedup_hash_cute import (
        _HashAssignUidsLaunch,
        _HashBlockCountLaunch,
        _HashClearLaunch,
        _HashEncodeInsertLaunch,
        _HashRemapScratchLaunch,
    )

    u64_ptr = make_ptr(Uint64, 16, cute.AddressSpace.gmem, assumed_align=16)
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
    stream = cuda.CUstream(0)
    opts = f"--gpu-arch sm_120a --opt-level 3 --keep-ptx --dump-dir {tmp_path}"

    c_clear = cute.compile(
        _HashClearLaunch(),
        u64_ptr,
        u32_ptr,
        32,
        1,
        stream,
        options=opts,
        no_jit_engine=True,
    )
    assert c_clear is not None and c_clear.artifacts.PTX

    c_insert = cute.compile(
        _HashEncodeInsertLaunch(
            world_size=world_size,
            u32_wide_pages=u32_wide_pages,
            has_request_ids=True,
        ),
        u32_ptr,
        u32_ptr,
        u32_ptr,
        u64_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        64,
        64,
        16,
        128,
        1,
        1,
        1,
        64,
        128,
        127,
        1,
        stream,
        options=opts,
        no_jit_engine=True,
    )
    insert_ptx = c_insert.artifacts.PTX
    assert insert_ptx is not None
    assert "ld.relaxed.gpu.global.u64" in insert_ptx
    assert "atom.global.cas.b64" in insert_ptx
    assert "red.global.min.u64" in insert_ptx
    assert "red.global.or.b32" in insert_ptx
    assert "ld.global.cg.u64" not in insert_ptx
    assert "ld.global.nc.u64" not in insert_ptx
    assert "atom.global.min.u64" not in insert_ptx
    assert "atom.global.or.b32" not in insert_ptx

    c_count = cute.compile(
        _HashBlockCountLaunch(world_size=world_size, u32_wide_pages=u32_wide_pages),
        u64_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        u8_ptr,
        64,
        1,
        1,
        stream,
        options=opts,
        no_jit_engine=True,
    )
    assert c_count is not None and c_count.artifacts.PTX

    c_assign = cute.compile(
        _HashAssignUidsLaunch(
            world_size=world_size,
            u32_wide_pages=u32_wide_pages,
            fill_invalid_tail=True,
        ),
        u64_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        u64_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        u8_ptr,
        64,
        1,
        64,
        0,
        1,
        stream,
        options=opts,
        no_jit_engine=True,
    )
    assert c_assign is not None and c_assign.artifacts.PTX

    c_remap = cute.compile(
        _HashRemapScratchLaunch(),
        u32_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        64,
        1,
        stream,
        options=opts,
        no_jit_engine=True,
    )
    assert c_remap is not None and c_remap.artifacts.PTX


@pytest.mark.parametrize(
    "gi_is_i64,pt_is_i64,req_is_i64,has_request_ids",
    [
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, True),
        (True, True, True, True),
    ],
)
def test_sort_free_hash_encode_insert_i64_variants_compile_offline_sm120a(
    tmp_path: Path,
    gi_is_i64: bool,
    pt_is_i64: bool,
    req_is_i64: bool,
    has_request_ids: bool,
):
    """Compile _HashEncodeInsertLaunch int64 input specializations offline for sm_120a."""
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Uint32, Uint64

    from b12x._lib.utils.pointers import make_ptr
    from b12x.comm.pcie._dcp_kv_dedup_hash_cute import _HashEncodeInsertLaunch

    u64_ptr = make_ptr(Uint64, 16, cute.AddressSpace.gmem, assumed_align=8)
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    stream = cuda.CUstream(0)
    opts = f"--gpu-arch sm_120a --opt-level 3 --keep-ptx --dump-dir {tmp_path}"
    eff_req_i64 = req_is_i64 and has_request_ids

    compiled = cute.compile(
        _HashEncodeInsertLaunch(
            world_size=3,
            u32_wide_pages=True,
            has_request_ids=has_request_ids,
            gi_is_i64=gi_is_i64,
            pt_is_i64=pt_is_i64,
            req_is_i64=eff_req_i64,
        ),
        u64_ptr if gi_is_i64 else u32_ptr,
        u64_ptr if pt_is_i64 else u32_ptr,
        u64_ptr if eff_req_i64 else u32_ptr,
        u64_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        64,
        64,
        16,
        128,
        1,
        1,
        1,
        64,
        128,
        127,
        1,
        stream,
        options=opts,
        no_jit_engine=True,
    )
    ptx = compiled.artifacts.PTX
    assert ptx is not None
    assert "ld.global.nc.u64" in ptx
    assert "ld.relaxed.gpu.global.u64" in ptx
    assert "atom.global.cas.b64" in ptx
    assert "red.global.min.u64" in ptx
    assert "red.global.or.b32" in ptx
    assert "ld.global.cg.u64" not in ptx


@pytest.mark.parametrize(
    "world_size,rank,threads,dst_offset_from_device,dst_offset_is_i64,wait_flag_from_device",
    [
        (3, 0, 128, False, False, False),
        (3, 1, 256, True, False, False),
        (3, 2, 128, True, True, True),
        (4, 3, 128, False, False, True),
    ],
)
def test_dcp_kv_gather_dedup_kernel_compiles_offline_sm120a_and_emits_expected_ptx(
    tmp_path: Path,
    world_size: int,
    rank: int,
    threads: int,
    dst_offset_from_device: bool,
    dst_offset_is_i64: bool,
    wait_flag_from_device: bool,
):
    """Compile _DCPKVGatherDedupLaunch offline for sm_120a across scalar/device offset & wait modes."""
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Uint8, Uint32, Uint64

    from b12x._lib.utils.pointers import make_ptr

    eff_dst_i64 = dst_offset_is_i64 and dst_offset_from_device
    u64_ptr = make_ptr(Uint64, 16, cute.AddressSpace.gmem, assumed_align=8)
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    stream = cuda.CUstream(0)
    opts = f"--gpu-arch sm_120a --opt-level 3 --keep-ptx --dump-dir {tmp_path}"

    compiled = cute.compile(
        _DCPKVGatherDedupLaunch(
            world_size=world_size,
            rank=rank,
            record_bytes=NVFP4_LATENT_RECORD_BYTES,
            threads=threads,
            dst_offset_from_device=dst_offset_from_device,
            dst_offset_is_i64=eff_dst_i64,
            wait_flag_from_device=wait_flag_from_device,
        ),
        u64_ptr,
        u32_ptr,
        u32_ptr,
        u8_ptr,
        u64_ptr if eff_dst_i64 else u32_ptr,
        u32_ptr,
        *(u8_ptr for _ in range(gather_cute_mod._MAX_PEERS)),
        *(u32_ptr for _ in range(gather_cute_mod._MAX_PEERS)),
        1,
        0,
        1,
        128 * NVFP4_LATENT_RECORD_BYTES,
        1,
        128,
        1,
        0,
        stream,
        options=opts,
        no_jit_engine=True,
    )
    ptx = compiled.artifacts.PTX
    assert ptx is not None
    # Key/metadata reads, SMEM-staged 128 B-coalesced transfers, and system-scope barriers.
    assert "ld.global.nc.u64" in ptx
    assert "ld.global.nc.u32" in ptx
    assert "ld.global.nc.v4.u32" in ptx
    assert "st.shared.v4.u32" in ptx
    assert "ld.shared.v4.u32" in ptx
    assert "st.global.v4.u32" in ptx
    assert "fence.acq_rel.sys" in ptx
    assert "st.release.sys.global.u32" in ptx
    assert "ld.acquire.sys.global.u32" in ptx
    assert "fence.acquire.sys" in ptx
    expected_u64_loads = 1 + int(eff_dst_i64)
    expected_u32_loads = (
        3 + int(dst_offset_from_device and not eff_dst_i64) + int(wait_flag_from_device)
    )
    assert ptx.count("ld.global.nc.u64") >= expected_u64_loads
    assert ptx.count("ld.global.nc.u32") >= expected_u32_loads


def test_warmup_dcp_dedup_compact_triton_handles_l20_carry_when_max_unique_below_rows_topk(
    monkeypatch: pytest.MonkeyPatch,
):
    """warmup_dcp_dedup_compact_triton sizes L20 slot_capacity >= max(rows*topk, max_unique, l20_delta_cap)."""
    from contextlib import contextmanager
    from b12x.comm.pcie import _dcp_kv_dedup_compact as compact_mod

    @contextmanager
    def _noop_cuda_device(_dev):
        yield

    orig_zeros = torch.zeros
    orig_ones = torch.ones
    orig_full = torch.full
    monkeypatch.setattr(torch.cuda, "device", _noop_cuda_device)
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, dtype=None, device=None: orig_zeros(shape, dtype=dtype),
    )
    monkeypatch.setattr(
        torch,
        "ones",
        lambda shape, dtype=None, device=None: orig_ones(shape, dtype=dtype),
    )
    monkeypatch.setattr(
        torch,
        "full",
        lambda shape, fill_value, dtype=None, device=None: orig_full(
            shape, fill_value, dtype=dtype
        ),
    )
    monkeypatch.setattr(
        compact_mod, "compact_dcp_physical_keys_gpu", lambda *_a, **_kw: None
    )

    real_l20_delta = compact_mod.compact_dcp_l20_delta_gpu
    captured_l20_calls: list[dict[str, int]] = []

    def _recording_l20_delta(*args, **kwargs):
        captured_l20_calls.append(
            {
                "base_offset": int(kwargs["base_offset"]),
                "delta_offset": int(kwargs["delta_offset"]),
                "delta_cap": int(kwargs["delta_cap"]),
                "fallback_offset": int(kwargs["fallback_offset"]),
                "slot_capacity": int(kwargs["slot_capacity"]),
            }
        )
        # Execute real CPU validation & compaction to verify all invariants hold.
        return real_l20_delta(*args, **kwargs)

    monkeypatch.setattr(compact_mod, "compact_dcp_l20_delta_gpu", _recording_l20_delta)

    # Case 1: max_unique (128) < rows * topk (512) and l20_delta_cap (192) > max_unique.
    compact_mod.warmup_dcp_dedup_compact_triton(
        "cuda:0",
        rows=8,
        topk=64,
        world_size=3,
        max_unique=128,
        l20_base_cap=256,
        l20_delta_cap=192,
    )
    # Case 2: l20_delta_cap (768) exceeds both rows * topk (256) and max_unique (512).
    compact_mod.warmup_dcp_dedup_compact_triton(
        "cuda:0",
        rows=4,
        topk=64,
        world_size=3,
        max_unique=512,
        l20_base_cap=256,
        l20_delta_cap=768,
    )

    assert captured_l20_calls == [
        {
            "base_offset": 512,
            "delta_offset": 512 + 256,
            "delta_cap": 192,
            "fallback_offset": 0,
            "slot_capacity": 512,
        },
        {
            "base_offset": 768,
            "delta_offset": 768 + 256,
            "delta_cap": 768,
            "fallback_offset": 0,
            "slot_capacity": 768,
        },
    ]


def test_capture_distinct_graph_ids_and_missing_capture_id_force_entry_barriers(
    monkeypatch: pytest.MonkeyPatch,
):
    """Distinct CUDA graph capture IDs or unavailable capture IDs force entry barriers."""
    from contextlib import contextmanager
    from b12x.comm.pcie import pcie_dcp_kv_gather as gather_mod

    target_dev = torch.device("cuda", 0)

    # Without CUDA GPUs visible, capture-ID lookup degrades cleanly to None.
    assert gather_mod._current_stream_capture_id(target_dev) is None

    def _make_cuda_channel() -> PCIeDCPKVGather:
        ch = PCIeDCPKVGather(
            rank=0,
            world_size=3,
            device="cpu",
            signal_ptrs=(0x1000, 0x2000, 0x3000),
            staging0_ptrs=(0x10000, 0x20000, 0x30000),
            staging1_ptrs=(
                0x10000 + 8 * 64 * 288,
                0x20000 + 8 * 64 * 288,
                0x30000 + 8 * 64 * 288,
            ),
            max_rows=8,
            topk=64,
            record_bytes=288,
            stream_affine=False,
        )
        ch.device = target_dev
        ch._scratch_views = (
            torch.zeros((8, 64, 288), dtype=torch.uint8),
            torch.zeros((8, 64, 288), dtype=torch.uint8),
        )
        ch._contiguous_slab_view = torch.zeros((16, 64, 288), dtype=torch.uint8)
        return ch

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, t: torch.Tensor):
            return torch.Tensor._make_subclass(cls, t, require_grad=False)

        @property
        def device(self):
            return target_dev

        @property
        def fake_mode(self):
            return True

    cap_state: dict[str, object] = {"capturing": True, "capture_id": 101}

    @contextmanager
    def _noop_guard(_dev):
        yield

    monkeypatch.setattr(gather_mod, "_device_guard", _noop_guard)
    monkeypatch.setattr(
        gather_mod,
        "_is_current_stream_capturing",
        lambda _dev: bool(cap_state["capturing"]),
    )
    monkeypatch.setattr(
        gather_mod,
        "_current_stream_capture_id",
        lambda _dev: cap_state["capture_id"] if cap_state["capturing"] else None,
    )

    gi = _FakeCudaTensor(torch.full((4, 64), -1, dtype=torch.int32))
    cache = _FakeCudaTensor(torch.zeros((2, 64 * 288), dtype=torch.uint8))
    pt = _FakeCudaTensor(torch.zeros((1, 4), dtype=torch.int32))
    si = _FakeCudaTensor(torch.zeros((4, 64), dtype=torch.int32))
    u_keys = _FakeCudaTensor(
        torch.full((512,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64)
    )
    r_offs = _FakeCudaTensor(torch.zeros((4,), dtype=torch.int32))
    u_cnt = _FakeCudaTensor(torch.zeros((1,), dtype=torch.int32))

    def _invoke(ch: PCIeDCPKVGather, mode: str, launcher):
        if mode == "gather":
            ch.gather(
                gi,
                cache,
                pt,
                group_records=16,
                local_page_records=64,
                scratch_indices=si,
                launcher=launcher,
            )
        else:
            ch.gather_dedup(u_keys, r_offs, u_cnt, cache, launcher=launcher)

    for mode in ("gather", "gather_dedup"):
        # 1. Two distinct graph capture IDs inside one capture() scope:
        # Graph A (101): slot 0 wait=True, slot 1 wait=False.
        # Failed launch on Graph B (202): must not mutate _active_capture_id or slot state.
        # Graph B (202): slot 0 (alternating from slot 1) forces wait=True, then slot 1 wait=False.
        ch = _make_cuda_channel()
        recorded: list[tuple[int, bool]] = []

        def _rec(*a, **kw):
            dst_ptrs = a[5] if mode == "gather" else a[6]
            slot_idx = 0 if dst_ptrs == ch._staging_ptrs[0] else 1
            recorded.append((slot_idx, bool(kw["wait_for_prior_consumer"])))

        def _fail(*_a, **_kw):
            raise RuntimeError("simulated launch failure")

        with ch.capture():
            cap_state["capturing"] = True
            cap_state["capture_id"] = 101
            _invoke(ch, mode, _rec)
            assert ch._captured_calls_in_ctx == 1
            assert ch._active_capture_id == 101

            _invoke(ch, mode, _rec)
            assert ch._captured_calls_in_ctx == 2
            assert ch._active_capture_id == 101
            assert ch.next_slot == 0
            assert ch.last_slot == 1

            cap_state["capture_id"] = 202
            with pytest.raises(RuntimeError, match="simulated launch failure"):
                _invoke(ch, mode, _fail)
            assert ch._captured_calls_in_ctx == 2
            assert ch._active_capture_id == 101
            assert ch.next_slot == 0
            assert ch.last_slot == 1

            _invoke(ch, mode, _rec)
            assert ch._captured_calls_in_ctx == 1
            assert ch._active_capture_id == 202
            assert ch.last_slot == 0

            _invoke(ch, mode, _rec)
            assert ch._captured_calls_in_ctx == 2
            assert ch._active_capture_id == 202
            assert ch.last_slot == 1

        assert ch._active_capture_id is None
        assert ch._captured_calls_in_ctx == 0
        assert recorded == [(0, True), (1, False), (0, True), (1, False)]

        # 2. capture_id=None forces entry_barrier=True on every call and keeps
        # _captured_calls_in_ctx == 0 (both None -> None and 101 -> None -> None).
        ch_none = _make_cuda_channel()
        none_recorded: list[tuple[int, bool]] = []

        def _rec_none(*a, **kw):
            dst_ptrs = a[5] if mode == "gather" else a[6]
            slot_idx = 0 if dst_ptrs == ch_none._staging_ptrs[0] else 1
            none_recorded.append((slot_idx, bool(kw["wait_for_prior_consumer"])))

        with ch_none.capture():
            cap_state["capturing"] = True
            cap_state["capture_id"] = None
            _invoke(ch_none, mode, _rec_none)
            assert ch_none._captured_calls_in_ctx == 0
            assert ch_none._active_capture_id is None

            _invoke(ch_none, mode, _rec_none)
            assert ch_none._captured_calls_in_ctx == 0
            assert ch_none._active_capture_id is None

            cap_state["capture_id"] = 303
            _invoke(ch_none, mode, _rec_none)
            assert ch_none._captured_calls_in_ctx == 1
            assert ch_none._active_capture_id == 303

            cap_state["capture_id"] = None
            _invoke(ch_none, mode, _rec_none)
            assert ch_none._captured_calls_in_ctx == 0
            assert ch_none._active_capture_id is None

            _invoke(ch_none, mode, _rec_none)
            assert ch_none._captured_calls_in_ctx == 0
            assert ch_none._active_capture_id is None

            # Eager call inside capture() resets _active_capture_id to None.
            cap_state["capture_id"] = 404
            _invoke(ch_none, mode, _rec_none)
            assert ch_none._active_capture_id == 404
            cap_state["capturing"] = False
            _invoke(ch_none, mode, _rec_none)
            assert ch_none._active_capture_id is None
            assert ch_none._captured_calls_in_ctx == 0

        assert none_recorded == [
            (0, True),
            (1, True),
            (0, True),
            (1, True),
            (0, True),
            (1, True),
            (0, True),
        ]


def test_gather_dedup_rejects_destination_staging_storage_overlap():
    """gather_dedup rejects any materialized read-only input overlapping the destination slab."""
    max_rows, topk, record_bytes = 8, 64, 288
    slot_bytes = max_rows * topk * record_bytes

    backing = torch.zeros((2 * max_rows, topk, record_bytes), dtype=torch.uint8)
    slot0_buf = backing[:max_rows]
    slot1_buf = backing[max_rows:]
    slot0_ptr = int(slot0_buf.data_ptr())
    slot1_ptr = int(slot1_buf.data_ptr())
    assert slot1_ptr == slot0_ptr + slot_bytes

    ch = PCIeDCPKVGather(
        rank=1,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, slot0_ptr, 0x30000),
        staging1_ptrs=(0x10000 + slot_bytes, slot1_ptr, 0x30000 + slot_bytes),
        max_rows=max_rows,
        topk=topk,
        record_bytes=record_bytes,
    )
    ch._scratch_views = (slot0_buf, slot1_buf)
    ch._contiguous_slab_view = backing

    u_keys = torch.full((512,), DCP_DEDUP_INVALID_KEY, dtype=torch.int64)
    r_offs = torch.zeros((4,), dtype=torch.int32)
    u_cnt = torch.zeros((1,), dtype=torch.int32)
    cache = torch.zeros((2, 64 * record_bytes), dtype=torch.uint8)
    dst_off_i32 = torch.zeros((1,), dtype=torch.int32)
    wait_i32 = torch.zeros((1,), dtype=torch.int32)

    calls: list[dict] = []
    mock_launcher = lambda *_a, **kw: calls.append(dict(kw))

    def _alias_variants(slab_view: torch.Tensor) -> list[tuple[str, dict]]:
        flat_u8 = slab_view.reshape(-1)
        return [
            (
                "unique_keys",
                {
                    "unique_keys": flat_u8[: 512 * 8].view(torch.int64),
                },
            ),
            (
                "rank_offsets",
                {
                    "rank_offsets": flat_u8[64 : 64 + 4 * 4].view(torch.int32),
                },
            ),
            (
                "unique_count",
                {
                    "unique_count": flat_u8[128 : 128 + 4].view(torch.int32),
                },
            ),
            (
                "latent_cache",
                {
                    "latent_cache": slab_view[:2].reshape(2, 64 * record_bytes),
                },
            ),
            (
                "latent_cache",
                {
                    "latent_cache": slab_view[:2],
                },
            ),
            (
                "dst_slot_offset",
                {
                    "dst_slot_offset": flat_u8[256 : 256 + 4].view(torch.int32),
                },
            ),
            (
                "dst_slot_offset",
                {
                    "dst_slot_offset": flat_u8[256 : 256 + 8].view(torch.int64),
                },
            ),
            (
                "wait_for_prior_consumer",
                {
                    "wait_for_prior_consumer": flat_u8[512 : 512 + 4].view(torch.int32),
                },
            ),
            (
                "wait_for_prior_consumer",
                {
                    "wait_for_prior_consumer": flat_u8[512 : 512 + 1].view(torch.bool),
                },
            ),
        ]

    # 1. Ping-pong mode: aliasing active slot 0 or active slot 1 raises ValueError
    # without invoking launcher or mutating slot state; inactive slot is allowed.
    for target_slot, active_view, inactive_view in (
        (0, slot0_buf, slot1_buf),
        (1, slot1_buf, slot0_buf),
    ):
        prev_next, prev_last = ch.next_slot, ch.last_slot
        for label, overrides in _alias_variants(active_view):
            kwargs = {
                "unique_keys": u_keys,
                "rank_offsets": r_offs,
                "unique_count": u_cnt,
                "latent_cache": cache,
                "dst_slot_offset": dst_off_i32,
                "wait_for_prior_consumer": wait_i32,
                **overrides,
            }
            calls.clear()
            with pytest.raises(
                ValueError,
                match=f"{label} must not overlap active staging slot {target_slot}",
            ):
                ch.gather_dedup(
                    kwargs["unique_keys"],
                    kwargs["rank_offsets"],
                    kwargs["unique_count"],
                    kwargs["latent_cache"],
                    slot=target_slot,
                    dst_slot_offset=kwargs["dst_slot_offset"],
                    wait_for_prior_consumer=kwargs["wait_for_prior_consumer"],
                    launcher=mock_launcher,
                )
            assert calls == []
            assert ch.next_slot == prev_next
            assert ch.last_slot == prev_last

        # Aliasing the inactive ping-pong slot succeeds.
        calls.clear()
        ch.gather_dedup(
            inactive_view.reshape(-1)[: 512 * 8].view(torch.int64),
            r_offs,
            u_cnt,
            cache,
            slot=target_slot,
            launcher=mock_launcher,
        )
        assert len(calls) == 1

    # 2. Strided 2D latent_cache starting in slot 0 whose page 1 lands inside slot 1
    # is rejected when targeting slot 1 (tests strided span coverage).
    strided_cross_slot_cache = torch.as_strided(
        backing.reshape(-1),
        size=(2, 64 * record_bytes),
        stride=(slot_bytes, 1),
    )
    calls.clear()
    with pytest.raises(
        ValueError, match="latent_cache must not overlap active staging slot 1"
    ):
        ch.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            strided_cross_slot_cache,
            slot=1,
            launcher=mock_launcher,
        )
    assert calls == []

    # 3. contiguous_slab=True covers BOTH slot 0 and slot 1 (2 * max_rows * topk * record_bytes).
    for region_view in (slot0_buf, slot1_buf):
        prev_next, prev_last = ch.next_slot, ch.last_slot
        for label, overrides in _alias_variants(region_view):
            kwargs = {
                "unique_keys": u_keys,
                "rank_offsets": r_offs,
                "unique_count": u_cnt,
                "latent_cache": cache,
                "dst_slot_offset": dst_off_i32,
                "wait_for_prior_consumer": wait_i32,
                **overrides,
            }
            calls.clear()
            with pytest.raises(
                ValueError, match=f"{label} must not overlap contiguous staging slab"
            ):
                ch.gather_dedup(
                    kwargs["unique_keys"],
                    kwargs["rank_offsets"],
                    kwargs["unique_count"],
                    kwargs["latent_cache"],
                    dst_slot_offset=kwargs["dst_slot_offset"],
                    wait_for_prior_consumer=kwargs["wait_for_prior_consumer"],
                    contiguous_slab=True,
                    launcher=mock_launcher,
                )
            assert calls == []
            assert ch.next_slot == prev_next
            assert ch.last_slot == prev_last

    # 4. Physical address overlap check catches disjoint-storage pointer aliasing
    # (independent of _scratch_views) while allowing adjacent non-overlapping ranges
    # and empty zero-element slices.
    raw_region = torch.zeros((3 * slot_bytes,), dtype=torch.uint8)
    raw_base = int(raw_region.data_ptr())
    ch_ptr = PCIeDCPKVGather(
        rank=0,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(raw_base + slot_bytes, 0x20000, 0x30000),
        staging1_ptrs=(
            raw_base + 2 * slot_bytes,
            0x20000 + slot_bytes,
            0x30000 + slot_bytes,
        ),
        max_rows=max_rows,
        topk=topk,
        record_bytes=record_bytes,
    )
    # Give _scratch_views an unrelated backing so only the physical-pointer check can fire.
    ch_ptr._scratch_views = (
        torch.zeros((max_rows, topk, record_bytes), dtype=torch.uint8),
        torch.zeros((max_rows, topk, record_bytes), dtype=torch.uint8),
    )
    ch_ptr._contiguous_slab_view = torch.zeros(
        (2 * max_rows, topk, record_bytes), dtype=torch.uint8
    )

    # Adjacent before [raw_base + slot_bytes, ...) succeeds (t_hi == dst_base).
    calls.clear()
    ch_ptr.gather_dedup(
        raw_region[slot_bytes - 512 * 8 : slot_bytes].view(torch.int64),
        r_offs,
        u_cnt,
        cache,
        slot=0,
        launcher=mock_launcher,
    )
    assert len(calls) == 1

    # Strided 2D latent_cache starting before dst_base whose page 1 enters slot 0 fails.
    strided_into_raw_slot0 = torch.as_strided(
        raw_region,
        size=(2, 64 * record_bytes),
        stride=(slot_bytes, 1),
    )
    with pytest.raises(
        ValueError, match="latent_cache must not overlap active staging slot 0"
    ):
        ch_ptr.gather_dedup(
            u_keys,
            r_offs,
            u_cnt,
            strided_into_raw_slot0,
            slot=0,
            launcher=mock_launcher,
        )

    # Pointer inside slot 1 fails under contiguous_slab=True.
    with pytest.raises(
        ValueError, match="unique_count must not overlap contiguous staging slab"
    ):
        ch_ptr.gather_dedup(
            u_keys,
            r_offs,
            raw_region[2 * slot_bytes : 2 * slot_bytes + 4].view(torch.int32),
            cache,
            contiguous_slab=True,
            launcher=mock_launcher,
        )

    # Empty 0-element unique_keys sliced at dst_base is allowed (non-empty guard).
    calls.clear()
    ch_ptr.gather_dedup(
        raw_region[slot_bytes:slot_bytes].view(torch.int64),
        r_offs,
        u_cnt,
        cache,
        slot=0,
        launcher=mock_launcher,
    )
    assert len(calls) == 1


def _assert_compact_gpu_matches_cpu_ref(
    gpu_res,
    ref_res,
    *,
    fill_invalid_tail: bool,
) -> None:
    """Compare GPU DCPDedupCompactResult fields bit-for-bit against CPU reference."""
    assert gpu_res.keys_sorted == ref_res.keys_sorted
    assert gpu_res.tail_filled == ref_res.tail_filled
    assert torch.equal(gpu_res.unique_count.cpu(), ref_res.unique_count)
    assert torch.equal(gpu_res.total_unique.cpu(), ref_res.total_unique)
    assert torch.equal(gpu_res.rank_offsets.cpu(), ref_res.rank_offsets)
    assert torch.equal(gpu_res.overflow.cpu(), ref_res.overflow)
    assert torch.equal(gpu_res.scratch_indices.cpu(), ref_res.scratch_indices)
    u_cnt = int(ref_res.unique_count.item())
    if fill_invalid_tail:
        assert torch.equal(gpu_res.unique_keys.cpu(), ref_res.unique_keys)
    else:
        assert torch.equal(
            gpu_res.unique_keys[:u_cnt].cpu(), ref_res.unique_keys[:u_cnt]
        )


def _assert_l20_delta_gpu_matches_cpu_ref(gpu_res, ref_res) -> None:
    """Compare GPU DCPL20DeltaCompactResult fields bit-for-bit against CPU reference."""
    assert torch.equal(gpu_res.active_unique_keys.cpu(), ref_res.active_unique_keys)
    assert torch.equal(gpu_res.active_rank_offsets.cpu(), ref_res.active_rank_offsets)
    assert torch.equal(gpu_res.active_unique_count.cpu(), ref_res.active_unique_count)
    assert torch.equal(gpu_res.active_dst_offset.cpu(), ref_res.active_dst_offset)
    assert torch.equal(gpu_res.scratch_indices.cpu(), ref_res.scratch_indices)
    assert torch.equal(gpu_res.used_carry.cpu(), ref_res.used_carry)
    assert torch.equal(gpu_res.delta_overflow.cpu(), ref_res.delta_overflow)
    assert torch.equal(gpu_res.total_all_unique.cpu(), ref_res.total_all_unique)
    assert torch.equal(gpu_res.total_miss_unique.cpu(), ref_res.total_miss_unique)


def _make_cuda_compaction_inputs(
    *,
    rows: int,
    topk: int,
    world_size: int,
    group_records: int = 16,
    local_page_records: int = 128,
    seed: int = 777,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build deterministic shared-prefix, OOB, and invalid-row inputs for compaction parity."""
    num_requests = 4
    shared_pages = 2
    private_pages = 1
    pt, _, num_pages = _make_shared_prefix_fixture(
        world_size=world_size,
        num_requests=num_requests,
        shared_pages=shared_pages,
        private_pages=private_pages,
        local_page_records=local_page_records,
        seed=seed,
    )
    pt[1, shared_pages] = -1
    pt[2, shared_pages] = num_pages + 3

    gen = torch.Generator().manual_seed(seed + 19)
    shared_recs = shared_pages * world_size * local_page_records
    priv_recs = private_pages * world_size * local_page_records
    shared_pool = torch.randperm(shared_recs, generator=gen, dtype=torch.int32)[
        : min(topk // 2, shared_recs)
    ]
    gi = torch.empty((rows, topk), dtype=torch.int32)
    for r in range(rows):
        n_shared = int(shared_pool.numel())
        n_priv = topk - n_shared
        priv_vals = shared_recs + torch.randint(
            0, priv_recs, (n_priv,), generator=gen, dtype=torch.int32
        )
        gi[r, :n_shared] = shared_pool
        gi[r, n_shared:] = priv_vals
    if rows >= 1:
        gi[0, : min(8, topk)] = -1
    if rows >= 3:
        gi[2, 0] = shared_recs + priv_recs + 500
    if rows >= 6:
        gi[5, :] = -1
    req_ids = torch.arange(rows, dtype=torch.int32) % num_requests
    if rows >= 4:
        req_ids[-2] = -1
        req_ids[-1] = num_requests + 2
    return gi, pt, req_ids, num_pages


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_compact_dcp_physical_keys_single_multi_cta_and_sort_free_parity():
    """Verify GPU Triton+CUB (single/multi-CTA) and CuTe hash compaction against CPU references."""
    device = torch.device("cuda", 0)
    group_records, local_page_records = 16, 128

    # 1. Single-CTA (N=4096 <= 8192) and Multi-CTA (N=12288 > 8192) across
    #    sort_free=False (u32 wide, u32 standard, int64) and sort_free=True (CuTe hash).
    cases = [
        (8, 512, 3, True, False, True),
        (8, 512, 3, True, False, False),
        (8, 512, 8, True, False, True),
        (8, 512, 3, False, False, True),
        (24, 512, 3, True, False, True),
        (24, 512, 3, True, False, False),
        (24, 512, 3, False, False, True),
        (8, 512, 3, True, True, True),
        (8, 512, 3, True, True, False),
        (8, 512, 8, True, True, True),
        (24, 512, 3, True, True, True),
        (24, 512, 3, True, True, False),
    ]
    for idx, (rows, topk, world_size, prefer_u32, sort_free, fill_tail) in enumerate(
        cases
    ):
        gi, pt, req_ids, num_pages = _make_cuda_compaction_inputs(
            rows=rows,
            topk=topk,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            seed=1000 + idx,
        )
        ref = compact_dcp_physical_keys_gpu(
            gi,
            pt,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            request_ids=req_ids,
            num_pages=num_pages,
            slot_offset=64,
            prefer_u32=prefer_u32,
            fill_invalid_tail=fill_tail,
            sort_free=sort_free,
        )
        got = compact_dcp_physical_keys_gpu(
            gi.to(device),
            pt.to(device),
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            request_ids=req_ids.to(device),
            num_pages=num_pages,
            slot_offset=64,
            prefer_u32=prefer_u32,
            fill_invalid_tail=fill_tail,
            sort_free=sort_free,
        )
        _assert_compact_gpu_matches_cpu_ref(got, ref, fill_invalid_tail=fill_tail)

    # 2. Sort-free CuTe hash with int64 inputs and reduced-grid clamp (max_blocks=4).
    gi_h, pt_h, req_h, num_pages_h = _make_cuda_compaction_inputs(
        rows=8,
        topk=512,
        world_size=3,
        group_records=group_records,
        local_page_records=local_page_records,
        seed=2025,
    )
    ref_i64_hash = compact_dcp_physical_keys_hash_cute(
        gi_h.to(torch.int64),
        pt_h.to(torch.int64),
        world_size=3,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_h.to(torch.int64),
        num_pages=num_pages_h,
        slot_offset=32,
    )
    got_i64_hash = compact_dcp_physical_keys_hash_cute(
        gi_h.to(device=device, dtype=torch.int64),
        pt_h.to(device=device, dtype=torch.int64),
        world_size=3,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_h.to(device=device, dtype=torch.int64),
        num_pages=num_pages_h,
        slot_offset=32,
        max_blocks=4,
    )
    _assert_compact_gpu_matches_cpu_ref(
        got_i64_hash, ref_i64_hash, fill_invalid_tail=True
    )

    # 3. Empty tiles (all-invalid rows and zero-row inputs) across single-CTA,
    #    multi-CTA, and sort-free paths.
    for rows, topk in ((4, 64), (24, 512), (0, 64)):
        gi_empty = torch.full((rows, topk), -1, dtype=torch.int32)
        pt_empty = torch.zeros((max(rows, 1), 2), dtype=torch.int32)
        for sort_free in (False, True):
            ref_e = compact_dcp_physical_keys_gpu(
                gi_empty,
                pt_empty,
                world_size=3,
                group_records=group_records,
                local_page_records=local_page_records,
                num_pages=8,
                sort_free=sort_free,
            )
            got_e = compact_dcp_physical_keys_gpu(
                gi_empty.to(device),
                pt_empty.to(device),
                world_size=3,
                group_records=group_records,
                local_page_records=local_page_records,
                num_pages=8,
                sort_free=sort_free,
            )
            _assert_compact_gpu_matches_cpu_ref(got_e, ref_e, fill_invalid_tail=True)
            assert int(got_e.unique_count.item()) == 0
            assert not bool(got_e.overflow.item())

    # 4. Overflow (max_unique < total_unique) across single-CTA, multi-CTA, and sort-free.
    for rows, topk in ((8, 512), (24, 512)):
        gi_ov, pt_ov, req_ov, num_pages_ov = _make_cuda_compaction_inputs(
            rows=rows,
            topk=topk,
            world_size=3,
            group_records=group_records,
            local_page_records=local_page_records,
            seed=3000 + rows,
        )
        for sort_free in (False, True):
            ref_ov = compact_dcp_physical_keys_gpu(
                gi_ov,
                pt_ov,
                world_size=3,
                group_records=group_records,
                local_page_records=local_page_records,
                request_ids=req_ov,
                num_pages=num_pages_ov,
                max_unique=8,
                sort_free=sort_free,
            )
            got_ov = compact_dcp_physical_keys_gpu(
                gi_ov.to(device),
                pt_ov.to(device),
                world_size=3,
                group_records=group_records,
                local_page_records=local_page_records,
                request_ids=req_ov.to(device),
                num_pages=num_pages_ov,
                max_unique=8,
                sort_free=sort_free,
            )
            _assert_compact_gpu_matches_cpu_ref(got_ov, ref_ov, fill_invalid_tail=True)
            assert bool(got_ov.overflow.item()) is True
            assert int(got_ov.unique_count.item()) == 0
            assert int(got_ov.total_unique.item()) > 8
            assert bool((got_ov.scratch_indices == -1).all().item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "rows,topk,sort_free",
    [
        (8, 512, False),
        (24, 512, False),
        (8, 512, True),
        (24, 512, True),
    ],
)
def test_cuda_compact_dcp_physical_keys_graph_capture_and_replay(
    rows: int,
    topk: int,
    sort_free: bool,
):
    """Capture and replay compact_dcp_physical_keys_gpu across normal, empty, and overflow inputs."""
    from b12x.comm.pcie.pcie_dcp_kv_gather import warmup_dcp_dedup_compact_triton

    device = torch.device("cuda", 0)
    world_size = 3
    group_records, local_page_records = 16, 128
    gi_a, pt_cpu, req_cpu, num_pages = _make_cuda_compaction_inputs(
        rows=rows,
        topk=topk,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        seed=4000 + rows + int(sort_free),
    )
    # Tight shared input that fits comfortably inside cap=192, plus full input that overflows cap=192.
    cap = 192
    gi_small_a = gi_a.clone()
    gi_small_a[:, :] = gi_a[:1, :64].repeat(rows, topk // 64)
    gi_small_b = gi_a.clone()
    gi_small_b[:, :] = gi_a[1:2, :96].repeat(rows, (topk + 95) // 96)[:, :topk]
    gi_small_b[0, :] = -1
    gi_all_invalid = torch.full_like(gi_a, -1)

    warmup_dcp_dedup_compact_triton(
        device,
        rows=rows,
        topk=topk,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        num_pages=num_pages,
        has_request_ids=True,
        max_unique=cap,
        sort_free=sort_free,
    )

    gi_dev = gi_small_a.to(device)
    pt_dev = pt_cpu.to(device)
    req_dev = req_cpu.to(device)
    scratch_dev = torch.empty((rows, topk), dtype=torch.int32, device=device)

    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        res_dev = compact_dcp_physical_keys_gpu(
            gi_dev,
            pt_dev,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            request_ids=req_dev,
            num_pages=num_pages,
            max_unique=cap,
            slot_offset=32,
            scratch_indices_out=scratch_dev,
            sort_free=sort_free,
        )

    for gi_step in (gi_small_a, gi_all_invalid, gi_a, gi_small_b):
        gi_dev.copy_(gi_step)
        graph.replay()
        torch.cuda.synchronize(device)
        ref = compact_dcp_physical_keys_gpu(
            gi_step,
            pt_cpu,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            request_ids=req_cpu,
            num_pages=num_pages,
            max_unique=cap,
            slot_offset=32,
            sort_free=sort_free,
        )
        _assert_compact_gpu_matches_cpu_ref(res_dev, ref, fill_invalid_tail=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_compact_dcp_l20_delta_parity_warmup_and_graph_replay():
    """Verify GPU compact_dcp_l20_delta_gpu parity, warmup with max_unique < rows*topk, and graph replay."""
    from b12x.comm.pcie.pcie_dcp_kv_gather import warmup_dcp_dedup_compact_triton

    device = torch.device("cuda", 0)
    world_size = 3
    rows, topk = 8, 64
    group_records, local_page_records = 16, 128
    base_cap = 256
    delta_cap = 48
    slot_cap = rows * topk
    base_off = slot_cap
    delta_off = slot_cap + base_cap

    gi_base, pt_cpu, req_cpu, num_pages = _make_cuda_compaction_inputs(
        rows=rows,
        topk=topk,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        seed=5050,
    )
    # Compress base indices so total unique fits inside base_cap.
    gi_base = gi_base[:, :24].repeat(1, 3)[:, :topk].contiguous()
    gi_carry_hit = gi_base.clone()
    gi_carry_hit[:, -4:] = gi_base[:, :4] + 16
    gi_overflow = _make_cuda_compaction_inputs(
        rows=rows,
        topk=topk,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        seed=6060,
    )[0]

    # Exercise warmup_dcp_dedup_compact_triton with max_unique < rows * topk.
    warmup_dcp_dedup_compact_triton(
        device,
        rows=rows,
        topk=topk,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        num_pages=num_pages,
        has_request_ids=True,
        max_unique=base_cap,
        l20_base_cap=base_cap,
        l20_delta_cap=delta_cap,
    )

    base_ref = compact_dcp_physical_keys_gpu(
        gi_base,
        pt_cpu,
        world_size=world_size,
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=req_cpu,
        num_pages=num_pages,
        max_unique=base_cap,
        slot_offset=base_off,
        sort_free=False,
    )
    assert not bool(base_ref.overflow.item())

    # 1. Eager parity for carry hit, delta overflow fallback, and carry_valid=False
    #    across both prefer_u32=True and prefer_u32=False.
    for prefer_u32 in (True, False):
        for gi_cur, carry_flag, expect_carry, expect_ov in (
            (gi_carry_hit, True, True, False),
            (gi_overflow, True, False, True),
            (gi_carry_hit, False, False, False),
        ):
            carry_t = torch.tensor([carry_flag], dtype=torch.bool)
            ref = compact_dcp_l20_delta_gpu(
                gi_cur,
                pt_cpu,
                base_ref.unique_keys,
                base_ref.unique_count,
                carry_t,
                world_size=world_size,
                group_records=group_records,
                local_page_records=local_page_records,
                base_offset=base_off,
                delta_offset=delta_off,
                delta_cap=delta_cap,
                fallback_offset=0,
                slot_capacity=slot_cap,
                request_ids=req_cpu,
                num_pages=num_pages,
                prefer_u32=prefer_u32,
            )
            got = compact_dcp_l20_delta_gpu(
                gi_cur.to(device),
                pt_cpu.to(device),
                base_ref.unique_keys.to(device),
                base_ref.unique_count.to(device),
                carry_t.to(device),
                world_size=world_size,
                group_records=group_records,
                local_page_records=local_page_records,
                base_offset=base_off,
                delta_offset=delta_off,
                delta_cap=delta_cap,
                fallback_offset=0,
                slot_capacity=slot_cap,
                request_ids=req_cpu.to(device),
                num_pages=num_pages,
                prefer_u32=prefer_u32,
            )
            _assert_l20_delta_gpu_matches_cpu_ref(got, ref)
            assert bool(got.used_carry.item()) is expect_carry
            assert bool(got.delta_overflow.item()) is expect_ov

    # 2. CUDA graph capture + replay toggling carry-active, delta-overflow, and carry-invalid.
    gi_dev = gi_carry_hit.to(device)
    pt_dev = pt_cpu.to(device)
    req_dev = req_cpu.to(device)
    base_keys_dev = base_ref.unique_keys.to(device)
    base_cnt_dev = base_ref.unique_count.to(device)
    carry_dev = torch.tensor([True], dtype=torch.bool, device=device)

    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        res_dev = compact_dcp_l20_delta_gpu(
            gi_dev,
            pt_dev,
            base_keys_dev,
            base_cnt_dev,
            carry_dev,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            base_offset=base_off,
            delta_offset=delta_off,
            delta_cap=delta_cap,
            fallback_offset=0,
            slot_capacity=slot_cap,
            request_ids=req_dev,
            num_pages=num_pages,
            prefer_u32=True,
        )

    for gi_step, carry_flag in (
        (gi_carry_hit, True),
        (gi_overflow, True),
        (gi_carry_hit, False),
        (gi_carry_hit, True),
    ):
        gi_dev.copy_(gi_step)
        carry_dev.fill_(carry_flag)
        graph.replay()
        torch.cuda.synchronize(device)
        ref = compact_dcp_l20_delta_gpu(
            gi_step,
            pt_cpu,
            base_ref.unique_keys,
            base_ref.unique_count,
            torch.tensor([carry_flag], dtype=torch.bool),
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            base_offset=base_off,
            delta_offset=delta_off,
            delta_cap=delta_cap,
            fallback_offset=0,
            slot_capacity=slot_cap,
            request_ids=req_cpu,
            num_pages=num_pages,
            prefer_u32=True,
        )
        _assert_l20_delta_gpu_matches_cpu_ref(res_dev, ref)
