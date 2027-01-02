"""CPU-only unit & multi-CTA simulation tests for Contiguous Per-Rank Packed PCIeDCPKVGather."""

from __future__ import annotations

import ast
import ctypes
import inspect

import pytest
import torch

from b12x.comm.pcie._dcp_kv_gather_cute import (
    _DCPKVGatherLaunch,
    _MAX_BLOCKS,
    _flush_tile_all_peers,
    _store_tile_to_dst,
)
from b12x.comm.pcie.pcie_dcp_kv_gather import (
    DEFAULT_BLOCK_LIMIT,
    DEFAULT_MAX_ROWS,
    DEFAULT_TOPK,
    NVFP4_LATENT_RECORD_BYTES,
    PCIeDCPKVGather,
    _SIGNAL_BYTES,
    _kv_gather_layout,
    as_compressed_mla_kv_view,
    compute_gather_blocks,
    compute_gather_launch_config,
    kv_gather_reference,
)


def test_peer_storage_27mib_ping_pong_layout_math():
    layout = _kv_gather_layout(
        signal_bytes=_SIGNAL_BYTES,
        max_rows=DEFAULT_MAX_ROWS,
        topk=DEFAULT_TOPK,
        record_bytes=NVFP4_LATENT_RECORD_BYTES,
        world_size=3,
    )
    # 96 * 512 * 288 B = 14,155,776 B = exactly 13.5 MiB per ping-pong slot.
    expected_slot = 96 * 512 * 288
    assert expected_slot == 14_155_776
    assert layout.payload_bytes == expected_slot
    assert layout.slot_bytes == expected_slot
    # Two ping-pong buffers = exactly 27.0 MiB!
    assert layout.ping_pong_payload_bytes == 27 * 1024 * 1024
    assert layout.staging0_offset % 256 == 0
    assert layout.staging1_offset % 256 == 0
    assert layout.staging1_offset - layout.staging0_offset == layout.slot_bytes
    assert layout.slab_bytes == layout.staging1_offset + layout.slot_bytes

    ch = PCIeDCPKVGather(
        rank=0,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(0x100000, 0x200000, 0x300000),
        max_rows=96,
        topk=512,
        record_bytes=288,
    )
    assert ch.slot_bytes == 14_155_776
    assert ch.ping_pong_payload_bytes == 27 * 1024 * 1024
    assert ch.slab_bytes == layout.slab_bytes
    assert ch.next_slot == 0


def _build_sharded_kv_fixture(
    *,
    world_size: int,
    num_requests: int,
    global_records_per_req: int,
    group_records: int,
    local_page_records: int,
    record_bytes: int = 288,
    seed: int = 123,
):
    """Build monolithic global KV ground truth + exact rank-sharded paged KV caches."""
    gen = torch.Generator().manual_seed(seed)
    global_kv = torch.randint(
        0,
        256,
        (num_requests, global_records_per_req, record_bytes),
        generator=gen,
        dtype=torch.uint8,
    )

    max_local_records = (
        ((global_records_per_req + group_records - 1) // group_records + world_size - 1)
        // world_size
    ) * group_records
    pages_per_req = (max_local_records + local_page_records - 1) // local_page_records
    total_pages = num_requests * pages_per_req + 4

    rank_caches = []
    rank_page_tables = []
    for rank in range(world_size):
        cache = torch.zeros(
            (total_pages, local_page_records, record_bytes), dtype=torch.uint8
        )
        perm_pages = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
        pt = torch.full((num_requests, pages_per_req), -1, dtype=torch.int32)
        cursor = 0
        for req in range(num_requests):
            for lp in range(pages_per_req):
                pt[req, lp] = perm_pages[cursor]
                cursor += 1
            for g in range(global_records_per_req):
                gg = g // group_records
                if (gg % world_size) == rank:
                    local_rec = (gg // world_size) * group_records + (g % group_records)
                    lp = local_rec // local_page_records
                    off = local_rec % local_page_records
                    phys = int(pt[req, lp].item())
                    cache[phys, off] = global_kv[req, g]
        rank_caches.append(cache)
        rank_page_tables.append(pt)

    return global_kv, rank_caches, rank_page_tables


def _simulate_contiguous_packed_kernel_cpu(
    global_indices: torch.Tensor,
    rank_caches: list[torch.Tensor],
    rank_pts: list[torch.Tensor],
    *,
    group_records: int,
    local_page_records: int,
    record_bytes: int,
    blocks: int,
    threads: int,
    request_ids: torch.Tensor | None = None,
    initial_fill: int = 0xCC,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Faithfully simulate _DCPKVGatherLaunch CTA split, prefix scan, SMEM tiles & P2P push.

    Also tracks exact per-record write counts across ALL (rank, bidx) pairs to prove
    100% disjointness (zero write races across ranks or sibling CTAs sharing a row).
    """
    world_size = len(rank_caches)
    rows, topk = (int(v) for v in global_indices.shape)
    n_chunks = topk // 32
    target_tile_bytes = 9216 if threads >= 256 else 4608
    max_tile_recs = 32 if threads >= 256 else 16
    tile_recs_max = max(1, min(max_tile_recs, target_tile_bytes // record_bytes))

    # Each rank owns its destination scratch buffer and scratch_indices buffer.
    peer_scratches = [
        torch.full((rows, topk, record_bytes), initial_fill, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    peer_write_counts = [
        torch.zeros((rows, topk), dtype=torch.int32) for _ in range(world_size)
    ]
    rank_scratch_indices = [
        torch.full((rows, topk), -999, dtype=torch.int32) for _ in range(world_size)
    ]
    si_write_counts = [
        torch.zeros((rows, topk), dtype=torch.int32) for _ in range(world_size)
    ]

    for self_rank in range(world_size):
        cache = rank_caches[self_rank]
        if cache.ndim == 2:
            cache_pages = cache[:, : local_page_records * record_bytes].view(
                cache.shape[0], local_page_records, record_bytes
            )
        else:
            cache_pages = cache
        num_pages = int(cache_pages.shape[0])
        pt = rank_pts[self_rank]
        page_width = int(pt.shape[1])
        pt_rows = int(pt.shape[0])

        for bidx in range(blocks):
            # Exact CTA-uniform row assignment from _DCPKVGatherLaunch.kernel.
            if blocks <= rows:
                row_cur = bidx
                row_step = blocks
                row_end = rows
                sub_cta = 0
                cpr_for_row = 1
            else:
                base_cpr = blocks // rows
                rem = blocks - base_cpr * rows
                big_ctas = rem * (base_cpr + 1)
                if bidx < big_ctas:
                    cpr_for_row = base_cpr + 1
                    row_cur = bidx // cpr_for_row
                    sub_cta = bidx - row_cur * cpr_for_row
                else:
                    adj = bidx - big_ctas
                    row_cur = rem + adj // base_cpr
                    sub_cta = adj - (row_cur - rem) * base_cpr
                    cpr_for_row = base_cpr
                row_step = 1
                row_end = row_cur + 1

            while row_cur < row_end:
                gi_row = global_indices[row_cur].tolist()

                # Phase 0a: per-chunk counts via 32-lane warp ballot/popc.
                s_chunk_counts = [0] * (world_size * n_chunks)
                for c in range(n_chunks):
                    for p in range(world_size):
                        cnt = 0
                        for lane in range(32):
                            g = gi_row[c * 32 + lane]
                            if g >= 0 and ((g // group_records) % world_size) == p:
                                cnt += 1
                        s_chunk_counts[p * n_chunks + c] = cnt

                # Phase 0b: per-rank exclusive chunk prefix + cross-rank base.
                s_rank_count = [0] * world_size
                for p in range(world_size):
                    running = 0
                    for c in range(n_chunks):
                        cnt = s_chunk_counts[p * n_chunks + c]
                        s_chunk_counts[p * n_chunks + c] = running
                        running += cnt
                    s_rank_count[p] = running
                s_rank_base = [0] * world_size
                r_base = 0
                for p in range(world_size):
                    s_rank_base[p] = r_base
                    r_base += s_rank_count[p]

                # Phase 0c: compact s_owned_g + write scratch_indices on sub_cta == 0.
                s_owned_g = [-1] * topk
                for c in range(n_chunks):
                    masks = [0] * world_size
                    for lane in range(32):
                        g = gi_row[c * 32 + lane]
                        if g >= 0:
                            ow = (g // group_records) % world_size
                            masks[ow] |= 1 << lane
                    for lane in range(32):
                        k = c * 32 + lane
                        g = gi_row[k]
                        ow = (g // group_records) % world_size if g >= 0 else -1
                        lane_lt = (1 << lane) - 1
                        out_slot = -1
                        if ow >= 0:
                            in_c = (masks[ow] & lane_lt).bit_count()
                            ord_p = s_chunk_counts[ow * n_chunks + c] + in_c
                            out_slot = row_cur * topk + s_rank_base[ow] + ord_p
                            if ow == self_rank:
                                s_owned_g[ord_p] = g
                        if sub_cta == 0:
                            rank_scratch_indices[self_rank][row_cur, k] = out_slot
                            si_write_counts[self_rank][row_cur, k] += 1

                # Phase 1: 4-record aligned disjoint slice + SMEM tile burst to all peers.
                n_self = s_rank_count[self_rank]
                self_base = s_rank_base[self_rank]
                if cpr_for_row == 1:
                    ord_start = 0
                    ord_end = n_self
                else:
                    per_cta_raw = (n_self + cpr_for_row - 1) // cpr_for_row
                    per_cta = ((per_cta_raw + 3) // 4) * 4
                    ord_start = min(n_self, sub_cta * per_cta)
                    ord_end = min(n_self, ord_start + per_cta)

                if request_ids is not None:
                    pt_row = int(request_ids[row_cur].item())
                elif pt_rows == 1:
                    pt_row = 0
                else:
                    pt_row = row_cur

                tile_base = ord_start
                while tile_base < ord_end:
                    tile_recs = min(tile_recs_max, ord_end - tile_base)
                    s_tile = torch.zeros((tile_recs, record_bytes), dtype=torch.uint8)
                    for i in range(tile_recs):
                        if 0 <= pt_row < pt_rows:
                            g_rec = s_owned_g[tile_base + i]
                            gg = g_rec // group_records
                            local_rec = (gg // world_size) * group_records + (
                                g_rec - gg * group_records
                            )
                            lp = local_rec // local_page_records
                            off = local_rec - lp * local_page_records
                            if 0 <= lp < page_width:
                                phys = int(pt[pt_row, lp].item())
                                if 0 <= phys < num_pages:
                                    s_tile[i].copy_(cache_pages[phys, off])

                    dst_col0 = self_base + tile_base
                    dst_col1 = dst_col0 + tile_recs
                    for step in range(1, world_size):
                        peer = (self_rank + step) % world_size
                        peer_scratches[peer][row_cur, dst_col0:dst_col1].copy_(s_tile)
                        peer_write_counts[peer][row_cur, dst_col0:dst_col1] += 1
                    peer_scratches[self_rank][row_cur, dst_col0:dst_col1].copy_(s_tile)
                    peer_write_counts[self_rank][row_cur, dst_col0:dst_col1] += 1

                    tile_base += tile_recs

                row_cur += row_step

    # Verify strict single-writer race-freedom across EVERY rank & CTA!
    valid_counts_per_row = (global_indices >= 0).sum(dim=1)
    for r in range(world_size):
        assert torch.all(si_write_counts[r] == 1)
        for row_i in range(rows):
            nv = int(valid_counts_per_row[row_i].item())
            assert torch.all(peer_write_counts[r][row_i, :nv] == 1)
            assert torch.all(peer_write_counts[r][row_i, nv:] == 0)
            assert torch.all(peer_scratches[r][row_i, nv:] == initial_fill)

    return peer_scratches, rank_scratch_indices


@pytest.mark.parametrize(
    "ratio,group_records,local_page_records",
    [
        (1, 16, 128),  # L20, L24, L28, L32, L36 (ratio=1, GROUP_TOKENS=16)
        (2, 8, 64),  # L2, L8, L14 (ratio=2, GROUP_TOKENS=16)
    ],
)
@pytest.mark.parametrize("rows", [1, 2, 6, 16, 48, 96])
def test_kv_gather_reference_exact_byte_parity_dcp3(
    ratio: int,
    group_records: int,
    local_page_records: int,
    rows: int,
):
    world_size = 3
    topk = 512
    record_bytes = NVFP4_LATENT_RECORD_BYTES
    num_requests = 1 if rows == 1 else max(1, (rows + 5) // 6)
    global_records_per_req = 768 // ratio

    global_kv, rank_caches_3d, rank_pts = _build_sharded_kv_fixture(
        world_size=world_size,
        num_requests=num_requests,
        global_records_per_req=global_records_per_req,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        seed=1000 + rows * 7 + ratio,
    )
    rank_caches_2d = [
        c.view(c.shape[0], local_page_records * record_bytes) for c in rank_caches_3d
    ]

    gen = torch.Generator().manual_seed(2000 + rows * 13 + ratio)
    request_ids = (torch.arange(rows, dtype=torch.int32) * num_requests) // rows
    global_indices = torch.full((rows, topk), -1, dtype=torch.int32)
    for r in range(rows):
        if rows >= 16 and r == rows - 1:
            n_valid = 0
        elif r % 3 == 0:
            n_valid = min(topk, global_records_per_req)
        else:
            n_valid = min(topk, 17 + (r * 37) % (global_records_per_req - 17))
        if n_valid > 0:
            picks = torch.randint(
                0, global_records_per_req, (n_valid,), generator=gen, dtype=torch.int32
            )
            global_indices[r, :n_valid] = picks

    gathered, scratch_indices = kv_gather_reference(
        global_indices,
        rank_caches_2d,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        request_ids=request_ids,
    )
    assert gathered.shape == (rows, topk, record_bytes)
    assert gathered.dtype == torch.uint8
    assert scratch_indices.shape == (rows, topk)
    assert scratch_indices.dtype == torch.int32

    mla_kv = as_compressed_mla_kv_view(gathered, indexed_page_size=64)
    assert mla_kv.shape == (rows * 8, 64 * record_bytes)
    assert mla_kv.data_ptr() == gathered.data_ptr()

    # Exact byte-for-byte check for EVERY (row, k) slot + contiguous per-rank packing check!
    for r in range(rows):
        req = int(request_ids[r].item())
        per_rank_slots: list[list[int]] = [[] for _ in range(world_size)]
        for k in range(topk):
            g = int(global_indices[r, k].item())
            s = int(scratch_indices[r, k].item())
            if g < 0:
                assert s == -1
            else:
                owner = (g // group_records) % world_size
                per_rank_slots[owner].append(s - r * topk)
                page = s // 64
                off = s % 64
                actual = mla_kv[page, off * record_bytes : (off + 1) * record_bytes]
                expected = global_kv[req, g]
                assert torch.equal(actual, expected)
        # Verify each rank owns one contiguous ascending slice with zero holes!
        cursor = 0
        for p in range(world_size):
            n_p = len(per_rank_slots[p])
            assert per_rank_slots[p] == list(range(cursor, cursor + n_p))
            cursor += n_p


@pytest.mark.parametrize("world_size", (2, 3, 4))
@pytest.mark.parametrize("rows", (1, 4, 8, 16, 48, 64))
def test_contiguous_packed_kernel_cpu_simulation_bit_exact(
    world_size: int,
    rows: int,
):
    """Simulate _DCPKVGatherLaunch across ws=2,3,4 and rows=1..64 with multi-CTA splits."""
    topk = 512
    record_bytes = NVFP4_LATENT_RECORD_BYTES
    group_records, local_page_records = 16, 128
    num_requests = max(1, min(rows, 8))
    global_records_per_req = 128 * world_size * 2

    global_kv, rank_caches_3d, rank_pts = _build_sharded_kv_fixture(
        world_size=world_size,
        num_requests=num_requests,
        global_records_per_req=global_records_per_req,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        seed=5000 + world_size * 101 + rows,
    )
    rank_caches_2d = [
        c.view(c.shape[0], local_page_records * record_bytes) for c in rank_caches_3d
    ]

    gen = torch.Generator().manual_seed(6000 + world_size * 53 + rows)
    request_ids = (torch.arange(rows, dtype=torch.int32) * num_requests) // rows
    global_indices = torch.randint(
        0, global_records_per_req, (rows, topk), generator=gen, dtype=torch.int32
    )
    # Inject sparse interleaved -1 invalid slots across every row.
    invalid_mask = torch.rand((rows, topk), generator=gen) < 0.15
    global_indices[invalid_mask] = -1
    if rows >= 4:
        # Row 0: all-invalid (-1) edge case.
        global_indices[0, :] = -1
        # Row 1: skewed single-rank ownership (all 512 owned by rank 0 -> n_0=512, others=0).
        r0_vals = torch.randint(
            0,
            global_records_per_req // (group_records * world_size),
            (topk,),
            generator=gen,
            dtype=torch.int32,
        ) * (group_records * world_size) + torch.randint(
            0, group_records, (topk,), generator=gen, dtype=torch.int32
        )
        global_indices[1, :] = r0_vals
        # Row 2: skewed ownership to last rank (n_{W-1}=512, others=0).
        rlast_vals = (
            torch.randint(
                0,
                global_records_per_req // (group_records * world_size),
                (topk,),
                generator=gen,
                dtype=torch.int32,
            )
            * (group_records * world_size)
            + (world_size - 1) * group_records
            + torch.randint(0, group_records, (topk,), generator=gen, dtype=torch.int32)
        )
        global_indices[2, :] = rlast_vals

    threads, blocks = compute_gather_launch_config(
        rows=rows, topk=topk, max_resident_blocks=188, world_size=world_size
    )
    peer_scratches, rank_sis = _simulate_contiguous_packed_kernel_cpu(
        global_indices,
        rank_caches_2d,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        blocks=blocks,
        threads=threads,
        request_ids=request_ids,
        initial_fill=0xCC,
    )

    sentinel = torch.full((rows, topk, record_bytes), 0xCC, dtype=torch.uint8)
    ref_kv, ref_idx = kv_gather_reference(
        global_indices,
        rank_caches_2d,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        request_ids=request_ids,
        initial_buffer=sentinel,
    )

    for rank in range(world_size):
        assert torch.equal(rank_sis[rank], ref_idx)
        assert torch.equal(peer_scratches[rank], ref_kv)
        flat_kv = peer_scratches[rank].view(rows * topk, record_bytes)
        for r in range(rows):
            req = int(request_ids[r].item())
            for k in range(topk):
                g = int(global_indices[r, k].item())
                s = int(rank_sis[rank][r, k].item())
                if g < 0:
                    assert s == -1
                else:
                    assert torch.equal(flat_kv[s], global_kv[req, g])


@pytest.mark.parametrize(
    "world_size,rows,blocks,threads",
    [
        (3, 3, 10, 128),  # uneven multi-CTA split (rows=3, blocks=10 -> 4/3/3 CTAs)
        (3, 16, 6, 256),  # grid_x < rows striding (blocks=6 < rows=16)
        (8, 4, 32, 128),  # world_size > 4 generic loop + multi-CTA-per-row
        (3, 4, 32, 128),  # skewed + all-invalid + unallocated phys=-1 page
    ],
)
def test_contiguous_packed_kernel_edge_cases_uneven_grid_and_skew(
    world_size: int,
    rows: int,
    blocks: int,
    threads: int,
):
    """Cover uneven grid_x > rows, grid_x < rows, ws=8, and unallocated phys_page=-1."""
    topk = 512
    record_bytes = NVFP4_LATENT_RECORD_BYTES
    group_records, local_page_records = 8, 64
    global_records_per_req = 64 * world_size * 2

    global_kv, rank_caches, rank_pts = _build_sharded_kv_fixture(
        world_size=world_size,
        num_requests=rows,
        global_records_per_req=global_records_per_req,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        seed=9000 + world_size * 17 + rows + blocks,
    )
    # Inject an unallocated physical page (-1) on rank 0, row 0, page 0.
    rank_pts[0][0, 0] = -1

    gen = torch.Generator().manual_seed(9500 + blocks)
    global_indices = torch.randint(
        0, global_records_per_req, (rows, topk), generator=gen, dtype=torch.int32
    )
    global_indices[0, 123:250] = -1
    if rows >= 2:
        global_indices[-1, :] = -1  # all-invalid row

    peer_scratches, rank_sis = _simulate_contiguous_packed_kernel_cpu(
        global_indices,
        rank_caches,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        blocks=blocks,
        threads=threads,
        request_ids=None,
        initial_fill=0xAB,
    )
    sentinel = torch.full((rows, topk, record_bytes), 0xAB, dtype=torch.uint8)
    ref_kv, ref_idx = kv_gather_reference(
        global_indices,
        rank_caches,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=record_bytes,
        initial_buffer=sentinel,
    )
    for r in range(world_size):
        assert torch.equal(rank_sis[r], ref_idx)
        assert torch.equal(peer_scratches[r], ref_kv)


def test_sender_push_rank_isolation_never_reads_peer_kv_pages():
    """Verify each rank reads ONLY its own local KV cache and pushes its contiguous slice."""
    world_size = 3
    rows, topk = 8, 512
    group_records, local_page_records = 16, 128
    global_kv, rank_caches, rank_pts = _build_sharded_kv_fixture(
        world_size=world_size,
        num_requests=rows,
        global_records_per_req=768,
        group_records=group_records,
        local_page_records=local_page_records,
        seed=777,
    )
    gen = torch.Generator().manual_seed(888)
    global_indices = torch.randint(
        0, 768, (rows, topk), generator=gen, dtype=torch.int32
    )
    global_indices[:, 400:] = -1

    peer_scratch = [
        torch.full((rows, topk, NVFP4_LATENT_RECORD_BYTES), 0xAA, dtype=torch.uint8)
        for _ in range(world_size)
    ]
    poison = torch.full_like(rank_caches[0], 0x55)
    for sender in range(world_size):
        isolated_caches = [
            rank_caches[sender] if r == sender else poison for r in range(world_size)
        ]
        for dst_rank in range(world_size):
            pushed, _ = kv_gather_reference(
                global_indices,
                isolated_caches,
                rank_pts,
                group_records=group_records,
                local_page_records=local_page_records,
                initial_buffer=peer_scratch[dst_rank],
                active_ranks=(sender,),
            )
            peer_scratch[dst_rank] = pushed

    sentinel = torch.full(
        (rows, topk, NVFP4_LATENT_RECORD_BYTES), 0xAA, dtype=torch.uint8
    )
    ref_kv, ref_idx = kv_gather_reference(
        global_indices,
        rank_caches,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        initial_buffer=sentinel,
    )
    for dst_rank in range(world_size):
        assert torch.equal(peer_scratch[dst_rank], ref_kv)
        # Trailing 112 invalid padding slots per row were NEVER written!
        assert torch.all(peer_scratch[dst_rank][:, 400:] == 0xAA)
        flat = peer_scratch[dst_rank].view(rows * topk, NVFP4_LATENT_RECORD_BYTES)
        for r in range(rows):
            for k in range(400):
                g = int(global_indices[r, k].item())
                s = int(ref_idx[r, k].item())
                assert torch.equal(flat[s], global_kv[r, g])
            assert torch.all(ref_idx[r, 400:] == -1)


def test_ping_pong_alternation_capture_and_scratch_indices_out():
    staging0 = (0x100000, 0x200000, 0x300000)
    staging1 = (0x400000, 0x500000, 0x600000)
    signals = (0x1000, 0x2000, 0x3000)
    ch = PCIeDCPKVGather(
        rank=1,
        world_size=3,
        device="cpu",
        signal_ptrs=signals,
        staging0_ptrs=staging0,
        staging1_ptrs=staging1,
        max_rows=96,
        topk=512,
        record_bytes=288,
    )
    ch._scratch_views = (
        torch.zeros((96, 512, 288), dtype=torch.uint8),
        torch.zeros((96, 512, 288), dtype=torch.uint8),
    )

    recorded: list[dict] = []

    def mock_launcher(
        global_indices_ptr,
        latent_cache_ptr,
        page_table_ptr,
        request_ids_ptr,
        scratch_indices_ptr,
        dst_ptrs,
        signal_ptrs,
        **kwargs,
    ):
        recorded.append(
            {
                "dst_ptrs": tuple(dst_ptrs),
                "signal_ptrs": tuple(signal_ptrs),
                "request_ids_ptr": request_ids_ptr,
                "scratch_indices_ptr": scratch_indices_ptr,
                **kwargs,
            }
        )

    rows = 12
    global_indices = torch.zeros((rows, 512), dtype=torch.int32)
    latent_cache = torch.zeros((4, 128 * 288), dtype=torch.uint8)
    page_table = torch.zeros((1, 4), dtype=torch.int32)

    # Eager mode: 4 calls strictly alternate 0 -> 1 -> 0 -> 1 with entry_barrier=False.
    for step in range(4):
        expected_slot = step & 1
        assert ch.next_slot == expected_slot
        out_kv, out_idx = ch.gather(
            global_indices,
            latent_cache,
            page_table,
            group_records=16,
            local_page_records=128,
            launcher=mock_launcher,
        )
        assert out_kv.data_ptr() == ch._scratch_views[expected_slot].data_ptr()
        assert out_idx.shape == (rows, 512)
        assert recorded[-1]["dst_ptrs"] == (
            staging0 if expected_slot == 0 else staging1
        )
        assert recorded[-1]["wait_for_prior_consumer"] is False
        assert recorded[-1]["page_row_stride"] == 0

    # Caller-provided scratch_indices reuse and write_scratch_indices=False mode.
    caller_si = torch.empty((rows, 512), dtype=torch.int32)
    _, returned_si = ch.gather(
        global_indices,
        latent_cache,
        page_table,
        group_records=16,
        local_page_records=128,
        scratch_indices=caller_si,
        launcher=mock_launcher,
    )
    assert returned_si is caller_si
    assert recorded[-1]["scratch_indices_ptr"] == caller_si.data_ptr()
    assert ch.last_slot == 0

    out_kv_no_si, out_si_none = ch.gather(
        global_indices,
        latent_cache,
        page_table,
        group_records=16,
        local_page_records=128,
        write_scratch_indices=False,
        launcher=mock_launcher,
    )
    assert out_kv_no_si.shape == (rows, 512, 288)
    assert out_si_none is None
    assert recorded[-1]["scratch_indices_ptr"] is None
    assert ch.last_slot == 1

    with pytest.raises(
        ValueError, match="must be None when write_scratch_indices=False"
    ):
        ch.gather(
            global_indices,
            latent_cache,
            page_table,
            group_records=16,
            local_page_records=128,
            scratch_indices=caller_si,
            write_scratch_indices=False,
            launcher=mock_launcher,
        )

    # Capture mode across all 8 DS-V4.1 index-source layers:
    recorded.clear()
    ch._next_slot = 0
    with ch.capture():
        assert ch.last_slot is None
        with pytest.raises(RuntimeError, match="overlapping"):
            with ch.capture():
                pass
        for layer_idx in range(8):
            expected_slot = layer_idx & 1
            ch.gather(
                global_indices,
                latent_cache,
                page_table,
                group_records=8 if layer_idx < 3 else 16,
                local_page_records=64 if layer_idx < 3 else 128,
                launcher=mock_launcher,
            )
            assert ch.last_slot == expected_slot
            assert recorded[-1]["dst_ptrs"] == (
                staging0 if expected_slot == 0 else staging1
            )
            assert recorded[-1]["wait_for_prior_consumer"] is (layer_idx == 0)
    assert ch.last_slot is None


def test_cute_kernel_structure_no_early_return_and_grid_invariance():
    for rows in (1, 4, 6, 16, 48, 96):
        b = compute_gather_blocks(rows=rows, topk=512, block_limit=64)
        assert 1 <= b <= 64

    launch_128 = _DCPKVGatherLaunch(
        world_size=3,
        rank=0,
        topk=512,
        record_bytes=288,
        threads=128,
        has_request_ids=True,
        write_scratch_indices=True,
    )
    assert launch_128._vec16_per_record == 18
    assert launch_128._tile_recs == 16

    launch_256 = _DCPKVGatherLaunch(
        world_size=3,
        rank=0,
        topk=512,
        record_bytes=288,
        threads=256,
        has_request_ids=True,
        write_scratch_indices=True,
    )
    assert launch_256._tile_recs == 32

    # Oversized SMEM configurations fail closed in __init__.
    with pytest.raises(ValueError, match="SMEM"):
        _DCPKVGatherLaunch(
            world_size=16,
            rank=0,
            topk=8192,
            record_bytes=288,
            threads=256,
        )

    src = inspect.getsource(_DCPKVGatherLaunch.kernel)
    helper_src = inspect.getsource(_flush_tile_all_peers)
    store_src = inspect.getsource(_store_tile_to_dst)
    assert "ld_global_nc_v4_u32" in src
    assert "st_shared_v4_u32" in src
    assert "_flush_tile_all_peers" in src
    assert "_store_tile_to_dst" in helper_src
    assert "ld_shared_v4_u32" in store_src
    assert "st_global_v4_u32" in store_src
    assert "block_pair_barrier" in src
    assert "vote_ballot_sync" in src
    assert _MAX_BLOCKS == 192
    assert DEFAULT_BLOCK_LIMIT == 188

    # AST guard: zero early returns inside @cute.kernel and zero wait_pdl=False / use_pdl=True.
    kernel_tree = ast.parse(inspect.getsource(_DCPKVGatherLaunch))
    for node in ast.walk(kernel_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "kernel":
            returns = [n for n in ast.walk(node) if isinstance(n, ast.Return)]
            assert returns == [], "kernel must contain zero early return statements"
        if isinstance(node, ast.keyword) and node.arg == "wait_pdl":
            assert not (
                isinstance(node.value, ast.Constant) and node.value.value is False
            )
        if isinstance(node, ast.keyword) and node.arg == "use_pdl":
            assert isinstance(node.value, ast.Constant) and node.value.value is False


def test_sm120_adaptive_launch_config_and_sm_clamping():
    # Low-rows (C=1, rows=1..8) scale up to 16 CTAs/row across SM120's 188 SMs!
    assert compute_gather_launch_config(rows=1, topk=512, max_resident_blocks=188) == (
        128,
        16,
    )
    assert compute_gather_launch_config(rows=4, topk=512, max_resident_blocks=188) == (
        128,
        64,
    )
    assert compute_gather_launch_config(rows=5, topk=512, max_resident_blocks=188) == (
        128,
        80,
    )
    assert compute_gather_launch_config(rows=8, topk=512, max_resident_blocks=188) == (
        128,
        128,
    )
    assert compute_gather_launch_config(rows=16, topk=512, max_resident_blocks=188) == (
        128,
        176,
    )
    assert compute_gather_launch_config(rows=32, topk=512, max_resident_blocks=188) == (
        128,
        160,
    )
    # Large batches switch to 256 threads (32-rec 9.2 KiB tiles) with balanced integer cpr.
    assert compute_gather_launch_config(rows=48, topk=512, max_resident_blocks=188) == (
        256,
        144,
    )
    assert compute_gather_launch_config(rows=64, topk=512, max_resident_blocks=188) == (
        256,
        128,
    )
    assert compute_gather_launch_config(rows=96, topk=512, max_resident_blocks=188) == (
        256,
        96,
    )

    # Smaller SM count clamps cleanly so cooperative block_pair_barrier stays resident.
    assert compute_gather_launch_config(rows=64, topk=512, max_resident_blocks=48) == (
        256,
        48,
    )

    # Explicit overrides remain strictly honored for backward compatibility.
    assert compute_gather_launch_config(
        rows=64, topk=512, threads=256, block_limit=64, max_resident_blocks=188
    ) == (256, 64)


def test_lazy_api_exports_and_zero_dma_ast_guard():
    from pathlib import Path
    from b12x.comm import pcie

    assert pcie.DcpKvGather is PCIeDCPKVGather
    assert pcie.as_compressed_mla_kv_view is as_compressed_mla_kv_view
    assert pcie.kv_gather_reference is kv_gather_reference

    pcie_dir = Path(pcie.__file__).resolve().parent
    for fname in ("pcie_dcp_kv_gather.py", "_dcp_kv_gather_cute.py"):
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
                ), f"{fname} must never pass wait_pdl=False"
            elif isinstance(node, ast.keyword) and node.arg == "use_pdl":
                assert (
                    isinstance(node.value, ast.Constant) and node.value.value is False
                ), f"{fname} must not enable use_pdl without a PDL wait"


def test_positive_oob_request_ids_bounds_parity_and_page_rows_forwarding():
    """Verify request_ids >= page_table.shape[0] zeroes slots in reference and passes page_rows to kernel."""
    src = inspect.getsource(_DCPKVGatherLaunch.kernel)
    assert "(pt_row >= Int64(0)) & (pt_row < Int64(page_rows))" in src

    torch.manual_seed(77)
    world_size = 3
    rows, topk = 4, 64
    num_pages, local_page_records, group_records, rec_bytes = 4, 64, 8, 288
    pt_rows, page_width = 2, 4

    rank_caches = [
        torch.randint(
            1, 255, (num_pages, local_page_records, rec_bytes), dtype=torch.uint8
        )
        for _ in range(world_size)
    ]
    rank_pts = [
        torch.arange(pt_rows * page_width, dtype=torch.int32).view(pt_rows, page_width)
        % num_pages
        for _ in range(world_size)
    ]
    global_indices = torch.arange(rows * topk, dtype=torch.int32).view(rows, topk) % 128
    # Row 0 valid (0), Row 1 negative OOB (-1), Row 2 valid (1), Row 3 positive OOB (>= pt_rows=2).
    request_ids = torch.tensor([0, -1, 1, 5], dtype=torch.int32)
    poison = torch.full((rows, topk, rec_bytes), 0xAB, dtype=torch.uint8)

    gathered, scratch_idx = kv_gather_reference(
        global_indices,
        rank_caches,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=rec_bytes,
        request_ids=request_ids,
        initial_buffer=poison,
    )
    # Valid rows copy non-zero records; both negative and positive-OOB request_ids deterministically zero!
    assert int(gathered[0].sum().item()) > 0
    assert torch.all(gathered[1] == 0)
    assert int(gathered[2].sum().item()) > 0
    assert torch.all(gathered[3] == 0)
    assert scratch_idx.shape == (rows, topk)

    # Verify gather() forwards page_rows=int(page_table.shape[0]) to launcher.
    ch = PCIeDCPKVGather(
        rank=0,
        world_size=3,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x100000, 0x200000, 0x300000),
        staging1_ptrs=(0x400000, 0x500000, 0x600000),
        max_rows=16,
        topk=topk,
        record_bytes=rec_bytes,
    )
    ch._scratch_views = (
        torch.zeros((16, topk, rec_bytes), dtype=torch.uint8),
        torch.zeros((16, topk, rec_bytes), dtype=torch.uint8),
    )
    seen = []
    ch.gather(
        global_indices,
        rank_caches[0],
        rank_pts[0],
        group_records=group_records,
        local_page_records=local_page_records,
        request_ids=request_ids,
        launcher=lambda *a, **kw: seen.append(kw),
    )
    assert len(seen) == 1
    assert seen[0]["page_rows"] == pt_rows
    assert seen[0]["page_width"] == page_width


def test_prepare_kernel_retains_launchers_across_eviction_and_frozen_guard(monkeypatch):
    """Verify prepare_kernel() retains launchers across evict_unretained + frozen guard and capture fails closed if unprepared."""
    import contextlib
    from b12x._lib.program_cache import evict_unretained
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.comm.pcie import _dcp_kv_gather_cute as cute_mod
    from b12x.comm.pcie import pcie_dcp_kv_gather as mod

    compile_specs = []
    launched = []

    def fake_b12x_compile(launch, *args, compile_spec=None, **kwargs):
        compile_specs.append((launch._threads, launch._has_request_ids, compile_spec))

        def raw(*call_args):
            launched.append(call_args)

        return raw

    monkeypatch.setattr(cute_mod, "b12x_compile", fake_b12x_compile)
    monkeypatch.setattr(cute_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(cute_mod, "require_min_compute_sms", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "_device_guard", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(mod, "_is_current_stream_capturing", lambda _dev: False)

    cute_mod._get_compiled_kv_gather.cache_clear()
    try:
        ch = PCIeDCPKVGather(
            rank=0,
            world_size=3,
            device="cpu",
            signal_ptrs=(0x1000, 0x2000, 0x3000),
            staging0_ptrs=(0x100000, 0x200000, 0x300000),
            staging1_ptrs=(0x400000, 0x500000, 0x600000),
            max_rows=96,
            topk=512,
            record_bytes=288,
            stream_affine=False,
        )
        ch.device = torch.device("cuda", 0)
        ch._scratch_views = (
            torch.zeros((96, 512, 288), dtype=torch.uint8),
            torch.zeros((96, 512, 288), dtype=torch.uint8),
        )

        class _FakeCudaTensor:
            def __init__(self, shape, dtype, ptr, strides=None):
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = dtype
                self.device = ch.device
                self._ptr = ptr
                self._strides = strides
                self.fake_mode = True

            def is_contiguous(self):
                return True

            def stride(self, dim):
                if self._strides is not None:
                    return self._strides[dim]
                s = 1
                for d in self.shape[dim + 1 :]:
                    s *= d
                return s

            def data_ptr(self):
                return self._ptr

        gi = _FakeCudaTensor((4, 512), torch.int32, 0x10000)
        lc = _FakeCudaTensor((4, 128 * 288), torch.uint8, 0x20000)
        pt = _FakeCudaTensor((1, 4), torch.int32, 0x30000)
        si = _FakeCudaTensor((4, 512), torch.int32, 0x40000)

        # Unprepared launcher fails closed inside capture() without compiling or mutating slot state.
        slot_before = ch.next_slot
        with ch.capture():
            with pytest.raises(RuntimeError, match="prepare_kernel"):
                ch.gather(
                    gi,
                    lc,
                    pt,
                    group_records=16,
                    local_page_records=128,
                    scratch_indices=si,
                )
        assert compile_specs == []
        assert ch.next_slot == slot_before

        # prepare_kernel(threads=None) prepares both adaptive 128 & 256 thread widths.
        ch.prepare_kernel(
            threads=None, has_request_ids=False, write_scratch_indices=True
        )
        assert len(compile_specs) == 2
        assert {(128, False, True), (256, False, True)} <= set(ch._prepared_launchers)

        # Evict global cache and freeze kernel resolution: idempotent prepare_kernel() + gather() succeed!
        evict_unretained(frozenset())
        with kernel_resolution_guard("frozen"):
            ch.prepare_kernel(
                threads=None, has_request_ids=False, write_scratch_indices=True
            )
            assert len(compile_specs) == 2
            with ch.capture():
                ch.gather(
                    gi,
                    lc,
                    pt,
                    group_records=16,
                    local_page_records=128,
                    scratch_indices=si,
                )
            assert len(launched) == 1
        assert len(compile_specs) == 2

        # close_coordinated() enforces capture guard and clears _prepared_launchers.
        with ch.capture():
            with pytest.raises(RuntimeError, match="cannot close"):
                ch.close_coordinated()
        ch.close_coordinated()
        assert ch._prepared_launchers == {}
        assert ch._closed is True
    finally:
        cute_mod._get_compiled_kv_gather.cache_clear()


def test_transactional_slot_post_capture_barrier_alignment_and_lifecycle_errors(
    monkeypatch,
):
    """Verify transactional ping-pong slot commit, post-capture eager barrier, alignment, close, and from_exchange_group."""
    from types import SimpleNamespace
    from b12x.comm.pcie import pcie_dcp_kv_gather as mod

    # 1. Pointer alignment validation in __init__.
    with pytest.raises(ValueError, match="signal_ptrs"):
        PCIeDCPKVGather(
            rank=0,
            world_size=2,
            device="cpu",
            signal_ptrs=(0x1002, 0x2000),
            staging0_ptrs=(0x10000, 0x20000),
            staging1_ptrs=(0x30000, 0x40000),
        )
    with pytest.raises(ValueError, match="staging pointers"):
        PCIeDCPKVGather(
            rank=0,
            world_size=2,
            device="cpu",
            signal_ptrs=(0x1000, 0x2000),
            staging0_ptrs=(0x10008, 0x20000),
            staging1_ptrs=(0x30000, 0x40000),
        )

    # 2. Missing _scratch_views fails BEFORE launcher is called and does not mutate slot state.
    ch_no_views = PCIeDCPKVGather(
        rank=0,
        world_size=2,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000),
        staging0_ptrs=(0x10000, 0x20000),
        staging1_ptrs=(0x30000, 0x40000),
        max_rows=8,
        topk=64,
    )
    gi = torch.zeros((4, 64), dtype=torch.int32)
    lc = torch.zeros((2, 64 * 288), dtype=torch.uint8)
    pt = torch.zeros((1, 2), dtype=torch.int32)
    launcher_called = []
    with pytest.raises(RuntimeError, match="scratch views"):
        ch_no_views.gather(
            gi,
            lc,
            pt,
            group_records=8,
            local_page_records=64,
            launcher=lambda *a, **kw: launcher_called.append(True),
        )
    assert launcher_called == []
    assert ch_no_views.next_slot == 0
    assert ch_no_views._last_slot is None

    # 3. Failing launcher leaves next_slot / _last_slot completely unchanged (transactional commit).
    ch = ch_no_views
    ch._scratch_views = (
        torch.zeros((8, 64, 288), dtype=torch.uint8),
        torch.zeros((8, 64, 288), dtype=torch.uint8),
    )

    def boom(*a, **kw):
        raise RuntimeError("injected launcher failure")

    with pytest.raises(RuntimeError, match="injected launcher failure"):
        ch.gather(gi, lc, pt, group_records=8, local_page_records=64, launcher=boom)
    assert ch.next_slot == 0
    assert ch._last_slot is None

    # 4. Empty or non-capturing capture() block does NOT permanently latch _has_captured;
    # once an actual CUDA graph capture (capturing=True) runs, _has_captured latches
    # permanently so EVERY subsequent eager call (both slot=None and explicit slot=)
    # emits an entry barrier (closing the CUDAGraph.replay() -> eager WAR data race).
    barriers = []
    with ch.capture(stream=None):
        with pytest.raises(RuntimeError, match="cannot close"):
            ch.close()
        with pytest.raises(RuntimeError, match="cannot close"):
            ch.close_coordinated()
    assert ch._has_captured is False

    # Simulate real CUDA graph capture on a CUDA-device channel by mocking capture state.
    import contextlib

    cuda_ch = PCIeDCPKVGather(
        rank=0,
        world_size=2,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000),
        staging0_ptrs=(0x10000, 0x20000),
        staging1_ptrs=(0x30000, 0x40000),
        max_rows=8,
        topk=64,
        stream_affine=False,
    )
    cuda_ch.device = torch.device("cuda", 0)
    cuda_ch._scratch_views = (
        torch.zeros((8, 64, 288), dtype=torch.uint8),
        torch.zeros((8, 64, 288), dtype=torch.uint8),
    )

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, ptr):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = cuda_ch.device
            self._ptr = ptr
            self.fake_mode = True

        def is_contiguous(self):
            return True

        def stride(self, dim):
            s = 1
            for d in self.shape[dim + 1 :]:
                s *= d
            return s

        def data_ptr(self):
            return self._ptr

    gi_c = _FakeCudaTensor((4, 64), torch.int32, 0x10000)
    lc_c = _FakeCudaTensor((2, 64 * 288), torch.uint8, 0x20000)
    pt_c = _FakeCudaTensor((1, 2), torch.int32, 0x30000)
    si_c = _FakeCudaTensor((4, 64), torch.int32, 0x40000)

    cap_flag = {"capturing": True}
    monkeypatch.setattr(mod, "_device_guard", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(
        mod, "_is_current_stream_capturing", lambda _d: cap_flag["capturing"]
    )

    # Capture a 1-call graph on slot 0 (latches _has_captured=True on commit).
    with cuda_ch.capture(stream=None):
        cuda_ch.gather(
            gi_c,
            lc_c,
            pt_c,
            group_records=8,
            local_page_records=64,
            scratch_indices=si_c,
            launcher=lambda *a, **kw: barriers.append(
                ("capture", kw["wait_for_prior_consumer"])
            ),
        )
    assert cuda_ch._has_captured is True

    # Eager calls after capture: eager1, simulated g.replay(), eager2 (slot=None),
    # explicit slot=0, explicit slot=1, explicit override wait_for_prior_consumer=False,
    # then another eager call with default wait_for_prior_consumer=None.
    cap_flag["capturing"] = False
    for label, extra_kw in (
        ("eager1", {}),
        ("eager2_after_replay", {}),
        ("explicit_slot0", {"slot": 0}),
        ("explicit_slot1", {"slot": 1}),
        ("explicit_override_false", {"wait_for_prior_consumer": False}),
        ("eager_after_override", {}),
    ):
        cuda_ch.gather(
            gi_c,
            lc_c,
            pt_c,
            group_records=8,
            local_page_records=64,
            scratch_indices=si_c,
            launcher=lambda *a, _lbl=label, **kw: barriers.append(
                (_lbl, kw["wait_for_prior_consumer"])
            ),
            **extra_kw,
        )
    assert cuda_ch._has_captured is True
    assert barriers == [
        ("capture", True),
        ("eager1", True),
        ("eager2_after_replay", True),
        ("explicit_slot0", True),
        ("explicit_slot1", True),
        ("explicit_override_false", False),
        ("eager_after_override", True),
    ]

    # 5. capture(stream=...) device validation and closed-channel rejection.
    with pytest.raises(ValueError, match="channel device"):
        with ch.capture(
            stream=SimpleNamespace(device=torch.device("cuda", 0), cuda_stream=1)
        ):
            pass
    ch.close()
    with pytest.raises(RuntimeError, match="closed"):
        with ch.capture():
            pass

    # 6. from_exchange_group rejects non-CUDA devices and cleans up allocations on failure.
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)
    with pytest.raises(ValueError, match="requires a CUDA device"):
        PCIeDCPKVGather.from_exchange_group(exchange_group=object(), device="cpu")

    freed = []

    class FailingIPC:
        def cudaSetDevice(self, dev: int):
            pass

        def cudaIpcCloseMemHandle(self, ptr: int):
            freed.append(("close", ptr))

        def cudaFree(self, ptr: int):
            freed.append(("free", ptr))

    monkeypatch.setattr(mod, "get_visible_sm_count", lambda _d: 64)
    monkeypatch.setattr(
        "torch.distributed.all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)),
    )
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_oneshot._broadcast_gather_object",
        lambda local_obj, group=None: [local_obj, ()],
    )
    monkeypatch.setattr(
        mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(
            lambda group, size, *, zero_fill, ipc: mod._OwnedSharedBuffer(
                local_ptr=0x10000,
                peer_ptrs=(0x10000, 0x20000),
                remote_ptrs=(0x20000,),
                nbytes=size,
            )
        ),
    )
    monkeypatch.setattr(
        mod,
        "_tensor_from_cuda_pointer",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("view fail")),
    )
    with pytest.raises(RuntimeError, match="view fail"):
        PCIeDCPKVGather.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 0),
            ipc=FailingIPC(),
        )
    assert ("close", 0x20000) in freed
    assert ("free", 0x10000) in freed


def test_capture_accepts_dedicated_non_current_cuda_stream_and_validates_on_launch(
    monkeypatch,
):
    """Verify capture(stream=cap_stream) accepts a non-current stream at entry and checks match during capture."""
    import contextlib
    from types import SimpleNamespace
    from b12x.comm.pcie import pcie_dcp_kv_gather as mod

    ch = PCIeDCPKVGather(
        rank=0,
        world_size=2,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000),
        staging0_ptrs=(0x10000, 0x20000),
        staging1_ptrs=(0x30000, 0x40000),
        max_rows=8,
        topk=64,
        stream_affine=False,
    )
    ch.device = torch.device("cuda", 1)
    ch._scratch_views = (
        torch.zeros((8, 64, 288), dtype=torch.uint8),
        torch.zeros((8, 64, 288), dtype=torch.uint8),
    )

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, ptr):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = ch.device
            self._ptr = ptr
            self.fake_mode = True

        def is_contiguous(self):
            return True

        def stride(self, dim):
            s = 1
            for d in self.shape[dim + 1 :]:
                s *= d
            return s

        def data_ptr(self):
            return self._ptr

    gi = _FakeCudaTensor((4, 64), torch.int32, 0x10000)
    lc = _FakeCudaTensor((2, 64 * 288), torch.uint8, 0x20000)
    pt = _FakeCudaTensor((1, 2), torch.int32, 0x30000)
    si = _FakeCudaTensor((4, 64), torch.int32, 0x40000)

    current_stream_id = {"id": 100}
    monkeypatch.setattr(mod, "_device_guard", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(
        mod,
        "_current_stream_key",
        lambda _dev, stream=None: current_stream_id["id"]
        if stream is None
        else int(stream.cuda_stream),
    )

    # Wrong device still rejected at capture() entry.
    with pytest.raises(ValueError, match="channel device"):
        with ch.capture(
            stream=SimpleNamespace(device=torch.device("cuda", 0), cuda_stream=200)
        ):
            pass

    # Dedicated non-current stream (200 != pre-capture current 100) is accepted at capture() entry!
    cap_stream = SimpleNamespace(device=torch.device("cuda", 1), cuda_stream=200)
    launched = []
    with ch.capture(stream=cap_stream) as ctx:
        assert ctx is ch
        assert ch._capture_stream is cap_stream
        # While capturing on a different stream (100 != 200), gather() fails closed without mutating slot.
        monkeypatch.setattr(mod, "_is_current_stream_capturing", lambda _d: True)
        with pytest.raises(ValueError, match="current CUDA stream"):
            ch.gather(
                gi,
                lc,
                pt,
                group_records=8,
                local_page_records=64,
                scratch_indices=si,
                launcher=lambda *a, **kw: launched.append(kw),
            )
        assert launched == []
        assert ch.next_slot == 0

        # Once cap_stream becomes current inside torch.cuda.graph(..., stream=cap_stream), gather() succeeds.
        current_stream_id["id"] = 200
        ch.gather(
            gi,
            lc,
            pt,
            group_records=8,
            local_page_records=64,
            scratch_indices=si,
            launcher=lambda *a, **kw: launched.append(kw),
        )
        assert len(launched) == 1
        assert ch.next_slot == 1
    assert ch._capture_stream is None


def test_scratch_view_and_mla_kv_view_require_explicit_slot():
    """Verify scratch_view() and mla_kv_view() require explicit slot=0/1 and expose last_slot."""
    ch = PCIeDCPKVGather(
        rank=0,
        world_size=2,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000),
        staging0_ptrs=(0x10000, 0x20000),
        staging1_ptrs=(0x30000, 0x40000),
        max_rows=16,
        topk=512,
        record_bytes=288,
    )
    buf0 = torch.full((16, 512, 288), 0x11, dtype=torch.uint8)
    buf1 = torch.full((16, 512, 288), 0x22, dtype=torch.uint8)
    ch._scratch_views = (buf0, buf1)

    # Omitting slot raises TypeError instead of silently reading the flipped _next_slot.
    with pytest.raises(TypeError):
        ch.scratch_view(4)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ch.mla_kv_view(4)  # type: ignore[call-arg]

    for bad_slot in (None, True, False, -1, 2):
        with pytest.raises(ValueError, match="slot must be 0 or 1"):
            ch.scratch_view(4, slot=bad_slot)  # type: ignore[arg-type]

    v0 = ch.scratch_view(4, slot=0)
    v1 = ch.scratch_view(4, slot=1)
    assert v0.data_ptr() == buf0.data_ptr()
    assert v1.data_ptr() == buf1.data_ptr()
    assert v0.shape == (4, 512, 288)
    assert v1.shape == (4, 512, 288)

    m0 = ch.mla_kv_view(4, slot=0, indexed_page_size=64)
    m1 = ch.mla_kv_view(4, slot=1, indexed_page_size=64)
    assert m0.data_ptr() == buf0.data_ptr()
    assert m1.data_ptr() == buf1.data_ptr()
    assert m0.shape == (4 * 8, 64 * 288)
    assert m1.shape == (4 * 8, 64 * 288)

    # After gather(), next_slot advances to 1 while last_slot identifies slot 0.
    assert ch.last_slot is None
    gi = torch.zeros((4, 512), dtype=torch.int32)
    lc = torch.zeros((2, 64 * 288), dtype=torch.uint8)
    pt = torch.zeros((1, 2), dtype=torch.int32)
    out_kv, _ = ch.gather(
        gi,
        lc,
        pt,
        group_records=8,
        local_page_records=64,
        launcher=lambda *a, **kw: None,
    )
    assert ch.last_slot == 0
    assert ch.next_slot == 1
    assert ch.scratch_view(4, slot=ch.last_slot).data_ptr() == out_kv.data_ptr()
    assert ch.mla_kv_view(4, slot=ch.last_slot).data_ptr() == out_kv.data_ptr()


def test_gather_wraps_bind_stream_and_capture_check_inside_device_guard(monkeypatch):
    """Verify _bind_stream(), _is_current_stream_capturing, and launcher run inside _device_guard."""
    import contextlib
    from b12x.comm.pcie import pcie_dcp_kv_gather as mod
    from b12x.comm.pcie import pcie_dcp_topk as topk_mod

    ch = PCIeDCPKVGather(
        rank=0,
        world_size=2,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000),
        staging0_ptrs=(0x10000, 0x20000),
        staging1_ptrs=(0x30000, 0x40000),
        max_rows=8,
        topk=64,
        stream_affine=True,
    )
    ch.device = torch.device("cuda", 1)
    ch._scratch_views = (
        torch.zeros((8, 64, 288), dtype=torch.uint8),
        torch.zeros((8, 64, 288), dtype=torch.uint8),
    )

    active_devices: list[torch.device] = []
    observed: list[tuple[str, torch.device | None]] = []

    @contextlib.contextmanager
    def recording_guard(dev):
        active_devices.append(dev)
        try:
            yield
        finally:
            active_devices.pop()

    orig_bind = ch._bind_stream

    def recording_bind():
        observed.append(("bind_stream", active_devices[-1] if active_devices else None))
        orig_bind()

    def recording_is_capturing(dev):
        observed.append(
            ("is_capturing", active_devices[-1] if active_devices else None)
        )
        assert dev == ch.device
        return False

    monkeypatch.setattr(mod, "_device_guard", recording_guard)
    monkeypatch.setattr(mod, "_is_current_stream_capturing", recording_is_capturing)
    monkeypatch.setattr(topk_mod, "_is_current_stream_capturing", lambda _d: False)
    monkeypatch.setattr(topk_mod, "_current_stream_key", lambda _d: 42)
    monkeypatch.setattr(ch, "_bind_stream", recording_bind)

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, ptr):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = ch.device
            self._ptr = ptr
            self.fake_mode = True

        def is_contiguous(self):
            return True

        def stride(self, dim):
            s = 1
            for d in self.shape[dim + 1 :]:
                s *= d
            return s

        def data_ptr(self):
            return self._ptr

    gi = _FakeCudaTensor((4, 64), torch.int32, 0x10000)
    lc = _FakeCudaTensor((2, 64 * 288), torch.uint8, 0x20000)
    pt = _FakeCudaTensor((1, 2), torch.int32, 0x30000)
    si = _FakeCudaTensor((4, 64), torch.int32, 0x40000)

    ch.gather(
        gi,
        lc,
        pt,
        group_records=8,
        local_page_records=64,
        scratch_indices=si,
        launcher=lambda *a, **kw: observed.append(
            ("launcher", active_devices[-1] if active_devices else None)
        ),
    )
    assert observed == [
        ("bind_stream", torch.device("cuda", 1)),
        ("is_capturing", torch.device("cuda", 1)),
        ("launcher", torch.device("cuda", 1)),
    ]


def test_compiled_kv_gather_enforces_min_compute_sms_and_device_index_cache(
    monkeypatch,
):
    """Exercise the 48-arg run(...) wrapper, require_min_compute_sms gate, and device_index separation."""
    from b12x._lib.utils import device as device_utils
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from b12x.comm.pcie import _dcp_kv_gather_cute as cute_mod

    recorded: list[tuple[object, ...]] = []
    compile_specs: list[object] = []
    active_sms = {"value": 128}

    def fake_compile(_launch, *_args, compile_spec=None, **_kwargs):
        compile_specs.append(compile_spec)

        def raw(*call_args):
            recorded.append(call_args)

        return raw

    from contextlib import nullcontext

    monkeypatch.setattr(cute_mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(cute_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev=None: nullcontext())
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda _dev=None: (torch.device("cuda", 0), 0),
    )
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda _dev=None, stream=None, available_sms=None: (
            int(available_sms) if available_sms is not None else active_sms["value"]
        ),
    )

    cute_mod._get_compiled_kv_gather.cache_clear()
    try:
        run0 = cute_mod._get_compiled_kv_gather(
            world_size=3,
            rank=0,
            topk=512,
            record_bytes=288,
            threads=128,
            has_request_ids=False,
            write_scratch_indices=True,
            device_index=0,
        )
        run1 = cute_mod._get_compiled_kv_gather(
            world_size=3,
            rank=0,
            topk=512,
            record_bytes=288,
            threads=128,
            has_request_ids=False,
            write_scratch_indices=True,
            device_index=1,
        )
        assert run0 is not run1
        assert len(compile_specs) == 2
        assert compile_specs[0].hash_key == compile_specs[1].hash_key

        with track_capture_min_compute_sms() as tracker:
            run0(
                0x10000,
                0x20000,
                0x30000,
                None,
                0x40000,
                (0x50000, 0x60000, 0x70000),
                (0x80000, 0x90000, 0xA0000),
                rows=4,
                group_records=16,
                local_page_records=128,
                page_rows=1,
                page_width=4,
                page_row_stride=0,
                page_stride_bytes=128 * 288,
                num_pages=4,
                blocks=64,
                wait_for_prior_consumer=True,
            )
        assert tracker["min_compute_sms"] == 64
        # 5 tensor ptrs + 16 dst + 16 signal + 10 scalars + 1 stream = 48 args
        assert len(recorded) == 1
        assert len(recorded[0]) == 48
        assert recorded[0][37:47] == (4, 16, 128, 1, 4, 0, 128 * 288, 4, 64, 1)

        active_sms["value"] = 63
        with pytest.raises(ValueError, match="co-resident SMs"):
            run0(
                0x10000,
                0x20000,
                0x30000,
                None,
                0x40000,
                (0x50000, 0x60000, 0x70000),
                (0x80000, 0x90000, 0xA0000),
                rows=4,
                group_records=16,
                local_page_records=128,
                page_rows=1,
                page_width=4,
                page_row_stride=0,
                page_stride_bytes=128 * 288,
                num_pages=4,
                blocks=64,
                wait_for_prior_consumer=True,
            )
    finally:
        cute_mod._get_compiled_kv_gather.cache_clear()

    # INT32_MAX overflow guard on group_records / local_page_records in gather().
    ch = PCIeDCPKVGather(
        rank=0,
        world_size=2,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000),
        staging0_ptrs=(0x10000, 0x20000),
        staging1_ptrs=(0x30000, 0x40000),
        max_rows=8,
        topk=64,
    )
    ch._scratch_views = (
        torch.zeros((8, 64, 288), dtype=torch.uint8),
        torch.zeros((8, 64, 288), dtype=torch.uint8),
    )
    gi = torch.zeros((4, 64), dtype=torch.int32)
    lc = torch.zeros((2, 64 * 288), dtype=torch.uint8)
    pt = torch.zeros((1, 2), dtype=torch.int32)
    with pytest.raises(ValueError, match="group_records and local_page_records"):
        ch.gather(
            gi,
            lc,
            pt,
            group_records=0x8000_0000,
            local_page_records=64,
            launcher=lambda *a, **kw: None,
        )


def test_kv_gather_padded_stride_2d_latent_cache_parity():
    """Verify 2D latent_cache with stride(0) > shape(1) matches 3D reference and forwards stride."""
    world_size = 3
    rows, topk = 4, 64
    group_records, local_page_records, rec_bytes = 8, 64, 288
    global_kv, rank_caches_3d, rank_pts = _build_sharded_kv_fixture(
        world_size=world_size,
        num_requests=rows,
        global_records_per_req=64 * world_size * 2,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=rec_bytes,
        seed=31415,
    )
    page_bytes = local_page_records * rec_bytes
    padded_stride = page_bytes + 512  # 16-byte aligned outer stride > shape(1)
    rank_caches_padded_2d = []
    for c3d in rank_caches_3d:
        backing = torch.full((c3d.shape[0], padded_stride), 0xEE, dtype=torch.uint8)
        backing[:, :page_bytes].copy_(c3d.view(c3d.shape[0], page_bytes))
        strided_view = backing[:, :page_bytes]
        assert strided_view.stride(0) == padded_stride
        assert strided_view.shape == (c3d.shape[0], page_bytes)
        rank_caches_padded_2d.append(strided_view)

    gen = torch.Generator().manual_seed(27182)
    global_indices = torch.randint(
        0, 64 * world_size * 2, (rows, topk), generator=gen, dtype=torch.int32
    )
    ref_3d, idx_3d = kv_gather_reference(
        global_indices,
        rank_caches_3d,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=rec_bytes,
    )
    ref_2d, idx_2d = kv_gather_reference(
        global_indices,
        rank_caches_padded_2d,
        rank_pts,
        group_records=group_records,
        local_page_records=local_page_records,
        record_bytes=rec_bytes,
    )
    assert torch.equal(ref_2d, ref_3d)
    assert torch.equal(idx_2d, idx_3d)

    ch = PCIeDCPKVGather(
        rank=0,
        world_size=world_size,
        device="cpu",
        signal_ptrs=(0x1000, 0x2000, 0x3000),
        staging0_ptrs=(0x10000, 0x20000, 0x30000),
        staging1_ptrs=(0x40000, 0x50000, 0x60000),
        max_rows=16,
        topk=topk,
        record_bytes=rec_bytes,
    )
    ch._scratch_views = (
        torch.zeros((16, topk, rec_bytes), dtype=torch.uint8),
        torch.zeros((16, topk, rec_bytes), dtype=torch.uint8),
    )
    seen = []
    ch.gather(
        global_indices,
        rank_caches_padded_2d[0],
        rank_pts[0],
        group_records=group_records,
        local_page_records=local_page_records,
        launcher=lambda *a, **kw: seen.append(kw),
    )
    assert len(seen) == 1
    assert seen[0]["page_stride_bytes"] == padded_stride


def test_allocate_shared_buffer_syncs_stream0_and_fails_closed_without_sync(
    monkeypatch,
):
    """Verify _allocate_shared_buffer orders cudaMemset -> sync -> handle export and fails closed without sync."""
    from b12x.comm.pcie._cuda_ipc import CudaRTLibrary
    from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce

    assert any(
        spec.name == "cudaStreamSynchronize" for spec in CudaRTLibrary._FUNCTIONS
    )
    assert hasattr(CudaRTLibrary, "cudaStreamSynchronize")

    # Verify CudaRTLibrary.cudaStreamSynchronize defaults to stream 0 (NULL void*).
    sync_calls: list[object] = []
    lib_stub = object.__new__(CudaRTLibrary)
    lib_stub.funcs = {
        "cudaStreamSynchronize": lambda s: (sync_calls.append(s), 0)[1],
        "cudaGetErrorString": lambda _code: b"ok",
    }
    lib_stub.cudaStreamSynchronize()
    assert len(sync_calls) == 1
    assert isinstance(sync_calls[0], ctypes.c_void_p)
    assert sync_calls[0].value is None

    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_oneshot._broadcast_gather_object",
        lambda local_object, group: (
            [local_object, ()]
            if isinstance(local_object, tuple)
            else [local_object, b"remote"]
        ),
    )

    events_stream: list[tuple] = []

    class StreamSyncIPC:
        def cudaMalloc(self, size):
            events_stream.append(("cudaMalloc", size))
            return 0x10000

        def cudaMemset(self, ptr, value, size):
            events_stream.append(("cudaMemset", ptr, value, size))

        def cudaStreamSynchronize(self, stream=0):
            events_stream.append(("cudaStreamSynchronize", stream))

        def cudaIpcGetMemHandleBytes(self, ptr):
            events_stream.append(("cudaIpcGetMemHandleBytes", ptr))
            return b"local"

        def cudaIpcOpenMemHandleBytes(self, handle):
            return 0x20000

        def cudaIpcCloseMemHandle(self, ptr):
            pass

        def cudaFree(self, ptr):
            pass

    PCIeOneshotAllReduce._allocate_shared_buffer(
        object(), 4096, zero_fill=True, ipc=StreamSyncIPC()
    )
    assert events_stream[:4] == [
        ("cudaMalloc", 4096),
        ("cudaMemset", 0x10000, 0, 4096),
        ("cudaStreamSynchronize", 0),
        ("cudaIpcGetMemHandleBytes", 0x10000),
    ]

    events_dev: list[tuple] = []

    class DeviceSyncIPC:
        def cudaMalloc(self, size):
            events_dev.append(("cudaMalloc", size))
            return 0x30000

        def cudaMemset(self, ptr, value, size):
            events_dev.append(("cudaMemset", ptr, value, size))

        def cudaDeviceSynchronize(self):
            events_dev.append(("cudaDeviceSynchronize",))

        def cudaIpcGetMemHandleBytes(self, ptr):
            events_dev.append(("cudaIpcGetMemHandleBytes", ptr))
            return b"local"

        def cudaIpcOpenMemHandleBytes(self, handle):
            return 0x40000

        def cudaIpcCloseMemHandle(self, ptr):
            pass

        def cudaFree(self, ptr):
            pass

    PCIeOneshotAllReduce._allocate_shared_buffer(
        object(), 4096, zero_fill=True, ipc=DeviceSyncIPC()
    )
    assert events_dev[:4] == [
        ("cudaMalloc", 4096),
        ("cudaMemset", 0x30000, 0, 4096),
        ("cudaDeviceSynchronize",),
        ("cudaIpcGetMemHandleBytes", 0x30000),
    ]

    freed: list[int] = []

    class NoSyncIPC:
        def cudaMalloc(self, size):
            return 0x50000

        def cudaMemset(self, ptr, value, size):
            pass

        def cudaIpcGetMemHandleBytes(self, ptr):
            raise AssertionError(
                "must not export handle without synchronizing zero_fill"
            )

        def cudaFree(self, ptr):
            freed.append(ptr)

    with pytest.raises(
        RuntimeError, match="cudaStreamSynchronize|cudaDeviceSynchronize"
    ) as exc_info:
        PCIeOneshotAllReduce._allocate_shared_buffer(
            object(), 4096, zero_fill=True, ipc=NoSyncIPC()
        )
    assert isinstance(exc_info.value.__cause__, AttributeError)
    assert freed == [0x50000]
