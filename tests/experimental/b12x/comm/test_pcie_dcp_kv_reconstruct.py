"""CPU unit and contract tests for dynamic-``end_sp`` ``PCIeDCPKVReconstruct``."""

from __future__ import annotations

import ast
import ctypes
from pathlib import Path

import pytest
import torch

from b12x.comm import pcie
from b12x.comm.pcie._dcp_cute_common import signal_bytes
from b12x.comm.pcie._dcp_kv_reconstruct_cute import (
    _DCPKVReconstructLaunch,
    _MAX_BLOCKS,
    _get_compiled_dcp_kv_reconstruct,
)
from b12x.comm.pcie.pcie_dcp_kv_reconstruct import (
    DEFAULT_BLOCK_LIMIT,
    DEFAULT_MAX_SHARD_BYTES,
    DEFAULT_THREADS,
    PCIeDCPKVReconstruct,
    SCRATCH_ALIGN,
    SUPPORTED_WORLD_SIZES,
    _dcp_kv_reconstruct_layout,
    _validate_planar_index_geometry,
    compute_chunk_superpages,
    dcp_kv_reconstruct_reference,
)


def _cpu_channel(
    *,
    rank: int = 0,
    world_size: int = 3,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    blocks: int = DEFAULT_BLOCK_LIMIT,
    threads: int = DEFAULT_THREADS,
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
    """Exact Phase 1 / Phase 2 vec16 destination mapping from ``_DCPKVReconstructLaunch.kernel``."""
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


def _simulate_kernel_multi_rank(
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
) -> dict[str, list[int]]:
    """Simulate the exact CuTe DSL chunk loop, barrier epochs, and vector math on CPU."""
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
                    "cache_ptr": cache_ptr,
                    "page_table_ptr": page_table_ptr,
                    "dst_ptr": dst_ptr,
                    "start_sp_ptr": start_sp_ptr,
                    "end_sp_ptr": end_sp_ptr,
                    "stg_ptrs": tuple(stg_ptrs),
                    "sig_ptrs": tuple(sig_ptrs),
                    "max_superpages": max_superpages,
                    "num_pages": num_pages,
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
            launcher=_make_recorder(r),
        )
        assert ret is rank_dsts[r]

    # Verify rank-invariant kernel arguments.
    first = recorded[0]
    for rec in recorded[1:]:
        assert rec["max_superpages"] == first["max_superpages"]
        assert rec["local_page_bytes"] == first["local_page_bytes"]
        assert rec["group_bytes"] == first["group_bytes"]
        assert rec["cycles_per_superpage"] == first["cycles_per_superpage"]
        assert rec["chunk_sp"] == first["chunk_sp"]
        assert rec["shard_capacity"] == first["shard_capacity"]
        assert rec["blocks"] == first["blocks"]

    s0 = max(0, min(max_superpages, int(start_sp.item())))
    e0 = max(0, min(max_superpages, int(end_sp.item())))
    active_sp = max(0, e0 - s0)
    cycles = first["cycles_per_superpage"]
    chunk_sp = first["chunk_sp"]
    shard_capacity = first["shard_capacity"]
    local_page_vec16 = local_page_bytes >> 4
    total_dst_bytes = max_superpages * world_size * local_page_bytes

    # Track monotonic barrier epochs and chunk counts across every chunk iteration.
    epochs_per_rank = [0] * world_size
    chunk_sizes: list[int] = []
    full_chunk_sp = shard_capacity // local_page_bytes
    half_slot_bytes = (shard_capacity >> 5) << 4
    if active_sp > 0 and active_sp <= full_chunk_sp:
        effective_chunk_sp = active_sp
        ping_pong = False
        sub_slot_stride = 0
    elif (
        active_sp > 0
        and shard_capacity >= 2 * local_page_bytes
        and chunk_sp * local_page_bytes <= half_slot_bytes
    ):
        effective_chunk_sp = chunk_sp
        ping_pong = True
        sub_slot_stride = half_slot_bytes
    else:
        effective_chunk_sp = chunk_sp
        ping_pong = False
        sub_slot_stride = 0

    if active_sp > 0 and ping_pong:
        # Single pre-loop entry block_pair_barrier for ping-pong staging.
        for r in range(world_size):
            epochs_per_rank[r] += 1
        assert len(set(epochs_per_rank)) == 1

    base = 0
    sub_slot = 0
    while base < active_sp:
        cur_sp = min(effective_chunk_sp, active_sp - base)
        chunk_sizes.append(cur_sp)
        sp_base = s0 + base
        chunk_vec16 = cur_sp * local_page_vec16
        vec_idx = torch.arange(chunk_vec16, dtype=torch.int64)
        slot_byte_off = sub_slot * sub_slot_stride

        if not ping_pong:
            # Entry block_pair_barrier per chunk for single-slot fallback.
            for r in range(world_size):
                epochs_per_rank[r] += 1
            assert len(set(epochs_per_rank)) == 1

        # Phase 1: each rank reads cache[page_table[0, sp]], pushes packed bytes
        # to every remote peer's staging slot, and uninterleaves own rank into dst.
        for rec in recorded:
            r = rec["rank"]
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
            assert nbytes <= (sub_slot_stride if ping_pong else shard_capacity)

            for step in range(1, world_size):
                peer = (r + step) % world_size
                remote_slot = r if r < peer else (r - 1)
                off = remote_slot * shard_capacity + slot_byte_off
                staging_slabs[peer][off : off + nbytes].copy_(flat_packed)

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

        # Mid block_pair_barrier (slot = epoch % 2).
        for r in range(world_size):
            epochs_per_rank[r] += 1
        assert len(set(epochs_per_rank)) == 1

        # Phase 2: each rank reads remote peers from local staging and uninterleaves into dst.
        for rec in recorded:
            r = rec["rank"]
            dst_u8 = rank_dsts[r].contiguous().view(torch.uint8).reshape(-1)
            nbytes = cur_sp * local_page_bytes
            for step in range(1, world_size):
                peer = (r + step) % world_size
                local_slot = peer if peer < r else (peer - 1)
                off = local_slot * shard_capacity + slot_byte_off
                if planar_index:
                    dst_vec16_view = dst_u8[:total_dst_bytes].view(-1, 16)
                    peer_dst_idx = _planar_index_dst_vec16(
                        vec_idx,
                        sp_base=sp_base,
                        r_id=peer,
                        world_size=world_size,
                        local_page_vec16=local_page_vec16,
                        cycles_per_superpage=cycles,
                    )
                    received_vec16 = staging_slabs[r][off : off + nbytes].view(
                        chunk_vec16, 16
                    )
                    dst_vec16_view[peer_dst_idx] = received_vec16
                else:
                    dst_view = dst_u8[:total_dst_bytes].view(
                        max_superpages, cycles, world_size, group_bytes
                    )
                    received = staging_slabs[r][off : off + nbytes].view(
                        cur_sp, cycles, group_bytes
                    )
                    dst_view[sp_base : sp_base + cur_sp, :, peer, :].copy_(received)

        if ping_pong:
            sub_slot ^= 1
        base += cur_sp

    return {
        "epochs_per_rank": epochs_per_rank,
        "chunk_sizes": chunk_sizes,
        "ping_pong": ping_pong,
    }


def test_lazy_api_exports_dcp_kv_reconstruct():
    assert pcie.DcpKvReconstruct is PCIeDCPKVReconstruct
    assert pcie.dcp_kv_reconstruct_reference is dcp_kv_reconstruct_reference
    assert PCIeDCPKVReconstruct.DYNAMIC_DCP_KV_RECONSTRUCT is True
    assert PCIeDCPKVReconstruct.USES_DMA_COPY is False


def test_dcp_kv_reconstruct_source_has_zero_dma_copy_and_zero_wait_pdl_false():
    pcie_dir = Path(pcie.__file__).resolve().parent
    for fname in ("pcie_dcp_kv_reconstruct.py", "_dcp_kv_reconstruct_cute.py"):
        src = (pcie_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in ("cudaMemcpyAsync", "dma_copy", "DmaKernels")
            elif isinstance(node, ast.Attribute):
                assert node.attr not in ("cudaMemcpyAsync", "dma_copy")
            elif isinstance(node, ast.keyword):
                if node.arg == "wait_pdl":
                    assert not (
                        isinstance(node.value, ast.Constant)
                        and node.value.value is False
                    ), f"{fname} must never pass wait_pdl=False"
                if node.arg == "use_pdl":
                    assert (
                        isinstance(node.value, ast.Constant)
                        and node.value.value is False
                    ), f"{fname} must not enable use_pdl without a PDL wait"
        if fname == "_dcp_kv_reconstruct_cute.py":
            assert "block_pair_barrier" in src
            assert "ld_global_cg_v4_u32" in src
            assert "st_global_v4_u32" in src
            assert "while base < active_sp:" in src
            # Guard against cutlass 4.8.1 UNSUP_EARLY_EXIT: kernel must have zero returns.
            for cls_node in ast.walk(tree):
                if (
                    isinstance(cls_node, ast.ClassDef)
                    and cls_node.name == "_DCPKVReconstructLaunch"
                ):
                    for fn_node in cls_node.body:
                        if (
                            isinstance(fn_node, ast.FunctionDef)
                            and fn_node.name == "kernel"
                        ):
                            returns = [
                                n
                                for n in ast.walk(fn_node)
                                if isinstance(n, ast.Return)
                            ]
                            assert returns == [], (
                                "_DCPKVReconstructLaunch.kernel must have zero early returns"
                            )


@pytest.mark.parametrize("world_size", SUPPORTED_WORLD_SIZES)
def test_dcp_kv_reconstruct_layout_and_ds41_chunk_math(world_size: int):
    layout = _dcp_kv_reconstruct_layout(
        max_shard_bytes=DEFAULT_MAX_SHARD_BYTES, world_size=world_size
    )
    assert layout.shard_capacity == 8 << 20
    assert layout.shard_capacity % SCRATCH_ALIGN == 0
    assert layout.staging_offset >= signal_bytes(_MAX_BLOCKS)
    assert layout.staging_offset % SCRATCH_ALIGN == 0
    assert layout.staging_bytes == (world_size - 1) * layout.shard_capacity
    assert layout.slab_bytes == layout.staging_offset + layout.staging_bytes

    # DeepSeek-V4.1 exact chunk_sp for all 4 page geometries at 8 MiB/peer slot:
    # r=2 KV (18,432 B/sp): 455 sp/chunk -> 1 chunk for end_sp <= 455, 2 for 456, 6 for 2730.
    assert (
        compute_chunk_superpages(
            shard_capacity=layout.shard_capacity,
            local_page_bytes=64 * 288,
            max_superpages=2730,
        )
        == 455
    )
    # r=1 KV (36,864 B/sp): 227 sp/chunk.
    assert (
        compute_chunk_superpages(
            shard_capacity=layout.shard_capacity,
            local_page_bytes=128 * 288,
            max_superpages=683,
        )
        == 227
    )
    # r=2 Index (4,352 B/sp): 1927 sp/chunk.
    assert (
        compute_chunk_superpages(
            shard_capacity=layout.shard_capacity,
            local_page_bytes=64 * 68,
            max_superpages=2730,
        )
        == 1927
    )
    # r=1 Index (8,704 B/sp): 963 sp/chunk (clamped to max_superpages=683).
    assert (
        compute_chunk_superpages(
            shard_capacity=layout.shard_capacity,
            local_page_bytes=128 * 68,
            max_superpages=683,
        )
        == 683
    )


@pytest.mark.parametrize(
    "end_sp,expected_chunks",
    [
        (0, []),
        (1, [1]),
        (11, [11]),
        (43, [43]),
        (455, [455]),
        (456, [455, 1]),
        (2730, [455, 455, 455, 455, 455, 455]),
    ],
)
def test_ds41_r2_kv_end_sp_chunk_progression_and_epochs(
    end_sp: int, expected_chunks: list[int]
):
    """Verify exact chunk splits and barrier epoch counts across end_sp in {0,1,11,43,455,456,2730}."""
    chunk_sp = compute_chunk_superpages(
        shard_capacity=DEFAULT_MAX_SHARD_BYTES,
        local_page_bytes=64 * 288,
        max_superpages=2730,
    )
    assert chunk_sp == 455
    chunks = []
    epochs = 0
    base = 0
    while base < end_sp:
        cur = min(chunk_sp, end_sp - base)
        chunks.append(cur)
        epochs += 2  # entry barrier + mid barrier
        base += cur
    assert chunks == expected_chunks
    assert epochs == 2 * len(expected_chunks)


@pytest.mark.parametrize("dcp_degree", (2, 3, 4))
@pytest.mark.parametrize(
    "local_page_bytes,group_bytes",
    [
        (64 * 288, 8 * 288),  # r=2 KV (18432 B, 2304 B/group)
        (128 * 288, 16 * 288),  # r=1 KV (36864 B, 4608 B/group)
        (64 * 68, 8 * 68),  # r=2 Index (4352 B, 544 B/group)
        (128 * 68, 16 * 68),  # r=1 Index (8704 B, 1088 B/group)
    ],
)
@pytest.mark.parametrize("bounds_dtype", (torch.int32, torch.int64))
def test_dcp_kv_reconstruct_multi_rank_bit_exact_all_geometries(
    dcp_degree: int,
    local_page_bytes: int,
    group_bytes: int,
    bounds_dtype: torch.dtype,
):
    """Bit-exact multi-chunk reconstruction across DCP=2,3,4, KV/Idx, r=1/2, int32/int64."""
    torch.manual_seed(1000 + dcp_degree * 31 + local_page_bytes)
    max_superpages = 17
    num_pages = 24
    # Deliberately choose a shard capacity holding 3 superpages so multi-chunk looping runs.
    max_shard_bytes = 3 * local_page_bytes
    layout = _dcp_kv_reconstruct_layout(
        max_shard_bytes=max_shard_bytes, world_size=dcp_degree
    )
    staging_slabs = [
        torch.zeros(layout.staging_bytes, dtype=torch.uint8) for _ in range(dcp_degree)
    ]
    staging_ptrs = tuple(int(s.data_ptr()) for s in staging_slabs)
    signal_ptrs = tuple(0x2000_0000 + r * 0x0010_0000 for r in range(dcp_degree))

    channels = [
        PCIeDCPKVReconstruct(
            rank=r,
            world_size=dcp_degree,
            device="cpu",
            max_shard_bytes=max_shard_bytes,
            signal_ptrs=signal_ptrs,
            staging_ptrs=staging_ptrs,
            blocks=16,
            threads=128,
        )
        for r in range(dcp_degree)
    ]

    rank_caches = [
        torch.randint(0, 256, (num_pages, local_page_bytes), dtype=torch.uint8)
        for _ in range(dcp_degree)
    ]
    rank_page_tables = []
    for r in range(dcp_degree):
        perm = torch.randperm(num_pages, dtype=torch.int32)[:max_superpages]
        # Inject one unallocated page (-1) to verify safe zeroing without OOB reads.
        perm[5] = -1
        rank_page_tables.append(perm.unsqueeze(0).contiguous())

    # Test empty (0 chunks), single-chunk (1, 3), multi-chunk (11), and dynamic Half-B window (6..15).
    for s_val, e_val in ((0, 0), (0, 1), (0, 3), (0, 11), (6, 15), (9, 4)):
        sentinel = torch.full(
            (max_superpages * dcp_degree * local_page_bytes,),
            0xA5,
            dtype=torch.uint8,
        )
        rank_dsts = [sentinel.clone() for _ in range(dcp_degree)]
        start_sp = torch.tensor([s_val], dtype=bounds_dtype)
        end_sp = torch.tensor([e_val], dtype=bounds_dtype)

        stats = _simulate_kernel_multi_rank(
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
        )
        expected = dcp_kv_reconstruct_reference(
            rank_caches,
            rank_page_tables,
            start_sp=start_sp,
            end_sp=end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
            initial_dst=sentinel,
        ).reshape(-1)

        active = max(0, min(max_superpages, e_val) - max(0, min(max_superpages, s_val)))
        if active == 0:
            assert stats["chunk_sizes"] == []
            assert stats["epochs_per_rank"] == [0] * dcp_degree
        else:
            assert sum(stats["chunk_sizes"]) == active
            expected_epochs = (
                1 + len(stats["chunk_sizes"])
                if stats["ping_pong"]
                else 2 * len(stats["chunk_sizes"])
            )
            assert stats["epochs_per_rank"] == [expected_epochs] * dcp_degree

        for r in range(dcp_degree):
            assert torch.equal(rank_dsts[r], expected)


def test_tp4_dcp2_subgroups_are_independent_and_bit_exact():
    """Verify TP=4 DCP=2 subgroups ({0,1} and {2,3}) reconstruct independently using subgroup-local ranks."""
    torch.manual_seed(2026)
    local_page_bytes = 64 * 288
    group_bytes = 8 * 288
    max_superpages = 8
    num_pages = 12
    max_shard_bytes = 4 * local_page_bytes

    for subgroup_idx, global_ranks in enumerate(((0, 1), (2, 3))):
        layout = _dcp_kv_reconstruct_layout(
            max_shard_bytes=max_shard_bytes, world_size=2
        )
        slabs = [torch.zeros(layout.staging_bytes, dtype=torch.uint8) for _ in range(2)]
        stg_ptrs = tuple(int(s.data_ptr()) for s in slabs)
        sig_ptrs = tuple(
            0x3000_0000 + (subgroup_idx * 2 + local_r) * 0x0010_0000
            for local_r in range(2)
        )
        channels = [
            PCIeDCPKVReconstruct(
                rank=local_r,
                world_size=2,
                device="cpu",
                max_shard_bytes=max_shard_bytes,
                signal_ptrs=sig_ptrs,
                staging_ptrs=stg_ptrs,
                blocks=8,
                threads=128,
            )
            for local_r, _global_r in enumerate(global_ranks)
        ]
        caches = [
            torch.randint(0, 256, (num_pages, local_page_bytes), dtype=torch.uint8)
            for _ in range(2)
        ]
        pts = [
            torch.arange(max_superpages, dtype=torch.int32).unsqueeze(0).contiguous()
            for _ in range(2)
        ]
        dsts = [
            torch.zeros(max_superpages * 2 * local_page_bytes, dtype=torch.uint8)
            for _ in range(2)
        ]
        start_sp = torch.tensor([0], dtype=torch.int32)
        end_sp = torch.tensor([6], dtype=torch.int32)
        stats = _simulate_kernel_multi_rank(
            channels,
            slabs,
            caches,
            pts,
            dsts,
            start_sp,
            end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
        )
        assert stats["chunk_sizes"] == [2, 2, 2]
        assert stats["epochs_per_rank"] == [4, 4]
        expected = dcp_kv_reconstruct_reference(
            caches,
            pts,
            start_sp=0,
            end_sp=6,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
        ).reshape(-1)
        assert torch.equal(dsts[0], expected)
        assert torch.equal(dsts[1], expected)


def test_dcp_kv_reconstruct_constructor_validation_and_lifecycle():
    launch = _DCPKVReconstructLaunch(
        world_size=3, rank=2, threads=256, bounds_i64=False
    )
    assert launch._world_size == 3
    assert launch._rank == 2
    assert launch._threads == 256
    assert launch._bounds_i64 is False
    assert launch._planar_index is False

    planar_launch = _DCPKVReconstructLaunch(
        world_size=3, rank=2, threads=256, bounds_i64=True, planar_index=True
    )
    assert planar_launch._bounds_i64 is True
    assert planar_launch._planar_index is True

    with pytest.raises(ValueError, match="world_size"):
        _DCPKVReconstructLaunch(world_size=1, rank=0)
    with pytest.raises(ValueError, match="invalid rank"):
        _DCPKVReconstructLaunch(world_size=3, rank=3)
    with pytest.raises(ValueError, match="threads"):
        _DCPKVReconstructLaunch(world_size=3, rank=0, threads=48)

    ch = _cpu_channel(rank=0, world_size=3, max_shard_bytes=64 * 1024)
    cache = torch.zeros((4, 4096), dtype=torch.uint8)
    pt = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    dst = torch.zeros((4 * 3 * 4096,), dtype=torch.uint8)
    s0 = torch.tensor([0], dtype=torch.int32)
    e0 = torch.tensor([2], dtype=torch.int32)

    # Multi-row 2D page_table rejected (must be 1D or shape (1, width)).
    with pytest.raises(ValueError, match="2D page_table must have shape"):
        ch.reconstruct(
            cache,
            torch.zeros((2, 4), dtype=torch.int32),
            dst,
            s0,
            e0,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            launcher=lambda *a, **kw: None,
        )
    with pytest.raises(ValueError, match="shape \\(1, width\\)"):
        dcp_kv_reconstruct_reference(
            [cache, cache, cache],
            [torch.zeros((2, 4), dtype=torch.int32) for _ in range(3)],
            start_sp=0,
            end_sp=2,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
        )

    # Mismatched start/end dtypes rejected.
    with pytest.raises(ValueError, match="must both be int32 or both be int64"):
        ch.reconstruct(
            cache,
            pt,
            dst,
            s0,
            e0.to(torch.int64),
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            launcher=lambda *a, **kw: None,
        )

    # Non-16B-aligned group_bytes rejected.
    with pytest.raises(ValueError, match="group_bytes"):
        ch.reconstruct(
            cache,
            pt,
            dst,
            s0,
            e0,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=12,
            launcher=lambda *a, **kw: None,
        )

    # Overlap rejected (both cache and page_table).
    with pytest.raises(ValueError, match="overlaps cache"):
        ch.reconstruct(
            dst[: 4 * 4096].view(4, 4096),
            pt,
            dst,
            s0,
            e0,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            launcher=lambda *a, **kw: None,
        )
    with pytest.raises(ValueError, match="overlaps page_table"):
        ch.reconstruct(
            cache,
            dst[:16].view(torch.int32).unsqueeze(0),
            dst,
            s0,
            e0,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            launcher=lambda *a, **kw: None,
        )

    # Reference validates max_superpages > 0 and page_table width even when e0 <= s0.
    with pytest.raises(ValueError, match="max_superpages"):
        dcp_kv_reconstruct_reference(
            [cache, cache, cache],
            [pt, pt, pt],
            start_sp=0,
            end_sp=0,
            max_superpages=0,
            local_page_bytes=4096,
            group_bytes=512,
        )
    for planar in (False, True):
        lp = 64 * 68 if planar else 4096
        gb = 8 * 68 if planar else 512
        c_buf = torch.zeros((2, lp), dtype=torch.uint8)
        with pytest.raises(ValueError, match="page_table width"):
            dcp_kv_reconstruct_reference(
                [c_buf, c_buf, c_buf],
                [torch.zeros((1, 2), dtype=torch.int32) for _ in range(3)],
                start_sp=0,
                end_sp=0,
                max_superpages=4,
                local_page_bytes=lp,
                group_bytes=gb,
                planar_index=planar,
            )

    # Capture nesting guard & close guard.
    with ch.capture(stream=None) as ctx:
        assert ctx is ch
        with pytest.raises(RuntimeError, match="overlapping"):
            with ch.capture():
                pass
    ch.close()
    with pytest.raises(RuntimeError, match="closed"):
        ch.reconstruct(
            cache,
            pt,
            dst,
            s0,
            e0,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            launcher=lambda *a, **kw: None,
        )


def test_dcp_kv_reconstruct_retains_prepared_launcher(monkeypatch):
    """Verify prepare_kernel retains compiled launchers in self._prepared_launchers across cache eviction."""
    compile_calls = []

    def fake_compile(
        *, world_size, rank, threads, bounds_i64, planar_index=False, device_index=0
    ):
        fn = lambda *a, **kw: (bounds_i64, planar_index, device_index)
        compile_calls.append(
            (world_size, rank, threads, bounds_i64, planar_index, device_index, fn)
        )
        return fn

    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_kv_reconstruct._get_compiled_dcp_kv_reconstruct",
        fake_compile,
    )
    ch = _cpu_channel(rank=1, world_size=3)
    # Emulate CUDA device check path via monkeypatched device guard without touching CUDA.
    import contextlib

    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_dcp_kv_reconstruct._device_guard",
        lambda _dev: contextlib.nullcontext(),
    )
    ch.device = torch.device("cuda", 0)
    ch.prepare_kernel(bounds_i64=False, planar_index=False)
    ch.prepare_kernel(bounds_i64=False, planar_index=True)
    ch.prepare_kernel(bounds_i64=True, planar_index=False)
    ch.prepare_kernel(bounds_i64=True, planar_index=True)
    # Idempotent repeat calls must not recompile.
    ch.prepare_kernel(bounds_i64=False, planar_index=False)
    ch.prepare_kernel(bounds_i64=True, planar_index=True)
    assert len(compile_calls) == 4
    expected_keys = [(False, False), (False, True), (True, False), (True, True)]
    for idx, key in enumerate(expected_keys):
        assert ch._prepared_launchers[key] is compile_calls[idx][-1]
        assert ch._prepared_launchers[key]() == (*key, 0)
    assert len({id(ch._prepared_launchers[k]) for k in expected_keys}) == 4


def test_dcp_kv_reconstruct_compiled_launcher_enforces_min_compute_sms(monkeypatch):
    """Exercise the 46-arg run(...) wrapper and require_min_compute_sms residency gate."""
    from b12x._lib.utils import device as device_utils
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from b12x.comm.pcie import _dcp_kv_reconstruct_cute as cute_mod

    recorded: list[tuple[object, ...]] = []
    active_sms = {"value": 128}

    def fake_compile(*_args, **_kwargs):
        def raw(*call_args):
            recorded.append(call_args)

        return raw

    monkeypatch.setattr(cute_mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(cute_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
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

    _get_compiled_dcp_kv_reconstruct.cache_clear()
    try:
        run = _get_compiled_dcp_kv_reconstruct(
            world_size=3,
            rank=1,
            threads=256,
            bounds_i64=False,
            planar_index=True,
            device_index=0,
        )
        with track_capture_min_compute_sms() as tracker:
            run(
                0x10000,
                0x20000,
                0x30000,
                0x40000,
                0x40004,
                (0x50000, 0x60000, 0x70000),
                (0x80000, 0x90000, 0xA0000),
                max_superpages=16,
                num_pages=24,
                local_page_bytes=4352,
                group_bytes=544,
                cycles_per_superpage=8,
                chunk_sp=4,
                shard_capacity=65536,
                blocks=64,
            )
        assert tracker["min_compute_sms"] == 64
        # 5 tensor ptrs + 16 staging + 16 signal + 8 scalars + 1 stream = 46 args
        assert len(recorded) == 1
        assert len(recorded[0]) == 46
        assert recorded[0][37:45] == (16, 24, 4352, 544, 8, 4, 65536, 64)

        active_sms["value"] = 63
        with pytest.raises(ValueError, match="co-resident SMs"):
            run(
                0x10000,
                0x20000,
                0x30000,
                0x40000,
                0x40004,
                (0x50000, 0x60000, 0x70000),
                (0x80000, 0x90000, 0xA0000),
                max_superpages=16,
                num_pages=24,
                local_page_bytes=4352,
                group_bytes=544,
                cycles_per_superpage=8,
                chunk_sp=4,
                shard_capacity=65536,
                blocks=64,
            )
    finally:
        _get_compiled_dcp_kv_reconstruct.cache_clear()


def test_dcp_kv_reconstruct_frozen_guard_eviction_and_device_index_cache(monkeypatch):
    """Verify frozen-resolution guard, real evict_unretained(), and device_index cache separation."""
    import contextlib
    from b12x._lib.program_cache import evict_unretained
    from b12x._lib.runtime_control import (
        KernelResolutionFrozenError,
        kernel_resolution_guard,
    )
    from b12x.comm.pcie import _dcp_kv_reconstruct_cute as cute_mod
    from b12x.comm.pcie import pcie_dcp_kv_reconstruct as mod

    compile_specs = []
    launched = []

    def fake_b12x_compile(launch, *args, compile_spec=None, **kwargs):
        compile_specs.append(compile_spec)

        def raw(*call_args):
            launched.append(call_args)

        return raw

    monkeypatch.setattr(cute_mod, "b12x_compile", fake_b12x_compile)
    monkeypatch.setattr(cute_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(cute_mod, "require_min_compute_sms", lambda *a, **kw: None)
    monkeypatch.setattr(mod, "_device_guard", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(mod, "_is_current_stream_capturing", lambda _dev: False)

    _get_compiled_dcp_kv_reconstruct.cache_clear()
    try:
        # Cold miss under frozen guard must raise KernelResolutionFrozenError.
        with kernel_resolution_guard("frozen"):
            with pytest.raises(KernelResolutionFrozenError):
                _get_compiled_dcp_kv_reconstruct(
                    world_size=2,
                    rank=0,
                    threads=256,
                    bounds_i64=False,
                    planar_index=False,
                    device_index=0,
                )
        assert compile_specs == []

        # TP=4 DCP=2 subgroups: cuda:0 and cuda:2 share local rank=0, world_size=2
        # and must not alias in @program_cache while sharing arch-scoped compile_spec.
        ch0 = _cpu_channel(rank=0, world_size=2, max_shard_bytes=64 * 1024, blocks=16)
        ch0.device = torch.device("cuda", 0)
        ch2 = _cpu_channel(rank=0, world_size=2, max_shard_bytes=64 * 1024, blocks=16)
        ch2.device = torch.device("cuda", 2)

        ch0.prepare_kernel(bounds_i64=False, planar_index=False)
        ch2.prepare_kernel(bounds_i64=False, planar_index=False)
        assert len(compile_specs) == 2
        assert (
            ch0._prepared_launchers[(False, False)]
            is not ch2._prepared_launchers[(False, False)]
        )
        assert '"device_index"' not in compile_specs[0].json_key
        assert compile_specs[0].hash_key == compile_specs[1].hash_key

        # Warm @program_cache hit succeeds under frozen guard.
        with kernel_resolution_guard("frozen"):
            hit = _get_compiled_dcp_kv_reconstruct(
                world_size=2,
                rank=0,
                threads=256,
                bounds_i64=False,
                planar_index=False,
                device_index=0,
            )
            assert hit is ch0._prepared_launchers[(False, False)]

        # Real evict_unretained() evicts global cache, while ch0 retains its launcher.
        retained = ch0._prepared_launchers[(False, False)]
        evict_unretained(frozenset())

        class _FakeCudaBuf:
            def __init__(self, shape, dtype, device, ptr):
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = dtype
                self.device = device
                self._ptr = ptr
                self.fake_mode = True

            def is_contiguous(self):
                return True

            def numel(self):
                n = 1
                for dim in self.shape:
                    n *= dim
                return n

            def element_size(self):
                return torch.tensor([], dtype=self.dtype).element_size()

            def data_ptr(self):
                return self._ptr

        cache = _FakeCudaBuf((2, 4096), torch.uint8, ch0.device, 0x10000)
        pt = _FakeCudaBuf((1, 4), torch.int32, ch0.device, 0x20000)
        dst = _FakeCudaBuf((8, 4096), torch.uint8, ch0.device, 0x30000)
        s0 = _FakeCudaBuf((1,), torch.int32, ch0.device, 0x40000)
        e0 = _FakeCudaBuf((1,), torch.int32, ch0.device, 0x40004)

        with kernel_resolution_guard("frozen"):
            # Idempotent prepare_kernel() does not recompile.
            ch0.prepare_kernel(bounds_i64=False, planar_index=False)
            assert ch0._prepared_launchers[(False, False)] is retained
            with ch0.capture():
                ret = ch0.reconstruct(
                    cache,
                    pt,
                    dst,
                    s0,
                    e0,
                    max_superpages=4,
                    local_page_bytes=4096,
                    group_bytes=512,
                )
            assert ret is dst
            assert len(launched) == 1
        assert len(compile_specs) == 2
    finally:
        _get_compiled_dcp_kv_reconstruct.cache_clear()


def test_dcp_kv_reconstruct_capture_guards_and_close_lifecycle(monkeypatch):
    """Verify capture(stream=...), unprepared-during-capture rejection, close guards, and _device_guard."""
    import contextlib
    from types import SimpleNamespace
    from b12x.comm.pcie import pcie_dcp_kv_reconstruct as mod

    ch = _cpu_channel(rank=0, world_size=2, max_shard_bytes=64 * 1024, blocks=16)
    ch.device = torch.device("cuda", 1)

    active_devices: list[torch.device] = []
    observed: list[tuple[str, torch.device | None]] = []
    compile_calls: list[dict] = []
    stream_state = {"capturing": False, "id": 100}

    @contextlib.contextmanager
    def recording_guard(dev):
        active_devices.append(dev)
        try:
            yield
        finally:
            active_devices.pop()

    def recording_is_capturing(dev):
        observed.append(
            ("is_capturing", active_devices[-1] if active_devices else None)
        )
        assert dev == ch.device
        return stream_state["capturing"]

    monkeypatch.setattr(mod, "_device_guard", recording_guard)
    monkeypatch.setattr(mod, "_is_current_stream_capturing", recording_is_capturing)
    monkeypatch.setattr(
        mod,
        "_current_stream_key",
        lambda _dev, stream=None: stream_state["id"]
        if stream is None
        else int(stream.cuda_stream),
    )
    monkeypatch.setattr(
        mod,
        "_get_compiled_dcp_kv_reconstruct",
        lambda **kw: compile_calls.append(kw) or (lambda *a, **kw2: None),
    )

    class _FakeCudaBuf:
        def __init__(self, shape, dtype, ptr):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = ch.device
            self._ptr = ptr
            self.fake_mode = True

        def is_contiguous(self):
            return True

        def numel(self):
            n = 1
            for dim in self.shape:
                n *= dim
            return n

        def element_size(self):
            return torch.tensor([], dtype=self.dtype).element_size()

        def data_ptr(self):
            return self._ptr

    cache = _FakeCudaBuf((2, 4096), torch.uint8, 0x10000)
    pt = _FakeCudaBuf((1, 4), torch.int32, 0x20000)
    dst = _FakeCudaBuf((8, 4096), torch.uint8, 0x30000)
    s0 = _FakeCudaBuf((1,), torch.int32, 0x40000)
    e0 = _FakeCudaBuf((1,), torch.int32, 0x40004)

    # 1. Active capture without channel.capture() fails closed inside _device_guard.
    stream_state["capturing"] = True
    with pytest.raises(RuntimeError, match="requires channel.capture"):
        ch.reconstruct(
            cache,
            pt,
            dst,
            s0,
            e0,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
        )
    assert observed[-1] == ("is_capturing", torch.device("cuda", 1))
    assert compile_calls == []

    # 2. Unprepared variant inside channel.capture() fails closed without compiling.
    stream_state["capturing"] = False
    with ch.capture():
        with pytest.raises(RuntimeError, match="prepare_kernel"):
            ch.reconstruct(
                cache,
                pt,
                dst,
                s0,
                e0,
                max_superpages=4,
                local_page_bytes=4096,
                group_bytes=512,
            )
        # 3. close() and close_coordinated() inside capture() fail closed.
        with pytest.raises(RuntimeError, match="cannot close"):
            ch.close()
        with pytest.raises(RuntimeError, match="cannot close"):
            ch.close_coordinated()
    assert compile_calls == []

    # 4. capture(stream=...) checks device at entry and enforces stream identity during capture.
    with pytest.raises(ValueError, match="channel device"):
        with ch.capture(
            stream=SimpleNamespace(device=torch.device("cuda", 0), cuda_stream=100)
        ):
            pass

    ch._prepared_launchers[(False, False)] = lambda *a, **kw: observed.append(
        ("launcher", active_devices[-1] if active_devices else None)
    )
    comm_stream = SimpleNamespace(device=torch.device("cuda", 1), cuda_stream=200)
    with ch.capture(stream=comm_stream):
        assert ch._capture_stream is comm_stream
        stream_state["capturing"] = True
        stream_state["id"] = 100
        with pytest.raises(ValueError, match="current CUDA stream"):
            ch.reconstruct(
                cache,
                pt,
                dst,
                s0,
                e0,
                max_superpages=4,
                local_page_bytes=4096,
                group_bytes=512,
            )
        stream_state["id"] = 200
        observed.clear()
        ret = ch.reconstruct(
            cache,
            pt,
            dst,
            s0,
            e0,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
        )
        assert ret is dst
        assert observed == [
            ("is_capturing", torch.device("cuda", 1)),
            ("launcher", torch.device("cuda", 1)),
        ]
    assert ch._capture_stream is None

    # 5. Unprepared planar_index=1 fails closed during capture even when AoS was prepared.
    p_cache = _FakeCudaBuf((2, 64 * 68), torch.uint8, 0x10000)
    p_dst = _FakeCudaBuf((8, 64 * 68), torch.uint8, 0x30000)
    with ch.capture():
        with pytest.raises(RuntimeError, match="planar_index=1"):
            ch.reconstruct(
                p_cache,
                pt,
                p_dst,
                s0,
                e0,
                max_superpages=4,
                local_page_bytes=64 * 68,
                group_bytes=8 * 68,
                planar_index=True,
            )
    assert compile_calls == []

    # 6. close_coordinated() clears retained launchers.
    ch.close_coordinated()
    assert ch._prepared_launchers == {}
    assert ch._closed is True


def test_planar_index_cache_key_separation(monkeypatch):
    """Verify _get_compiled_dcp_kv_reconstruct separates planar_index=0/1/2 in cache and compile_spec."""
    from b12x.comm.pcie import _dcp_kv_reconstruct_cute as cute_mod

    recorded_specs: list[tuple[int, object]] = []

    def fake_b12x_compile(launch, *args, compile_spec=None, **kwargs):
        recorded_specs.append((launch._planar_mode, compile_spec))

        def raw(*_a, **_kw):
            return launch._planar_mode

        return raw

    monkeypatch.setattr(cute_mod, "b12x_compile", fake_b12x_compile)
    monkeypatch.setattr(cute_mod, "current_cuda_stream", lambda: 0)
    # Clear only our cached function's entries so monkeypatched compile executes cleanly.
    _get_compiled_dcp_kv_reconstruct.cache_clear()
    try:
        fn_aos = _get_compiled_dcp_kv_reconstruct(
            world_size=3, rank=1, threads=256, bounds_i64=False, planar_index=False
        )
        fn_planar = _get_compiled_dcp_kv_reconstruct(
            world_size=3, rank=1, threads=256, bounds_i64=False, planar_index=True
        )
        fn_fp8_128 = _get_compiled_dcp_kv_reconstruct(
            world_size=9, rank=1, threads=256, bounds_i64=False, planar_index=2
        )
        # Repeated lookups hit @program_cache without recompiling.
        assert (
            _get_compiled_dcp_kv_reconstruct(
                world_size=3, rank=1, threads=256, bounds_i64=False, planar_index=0
            )
            is fn_aos
        )
        assert (
            _get_compiled_dcp_kv_reconstruct(
                world_size=3, rank=1, threads=256, bounds_i64=False, planar_index=1
            )
            is fn_planar
        )
        assert (
            _get_compiled_dcp_kv_reconstruct(
                world_size=9, rank=1, threads=256, bounds_i64=False, planar_index=2
            )
            is fn_fp8_128
        )
    finally:
        _get_compiled_dcp_kv_reconstruct.cache_clear()

    assert fn_aos is not fn_planar
    assert fn_planar is not fn_fp8_128
    assert len(recorded_specs) == 3
    assert recorded_specs[0][0] == 0
    assert recorded_specs[1][0] == 1
    assert recorded_specs[2][0] == 2
    spec_aos = recorded_specs[0][1]
    spec_planar = recorded_specs[1][1]
    spec_fp8_128 = recorded_specs[2][1]
    assert len({spec_aos.hash_key, spec_planar.hash_key, spec_fp8_128.hash_key}) == 3
    assert '"planar_index",0' in spec_aos.json_key
    assert '"planar_index",1' in spec_planar.json_key
    assert '"planar_index",2' in spec_fp8_128.json_key


@pytest.mark.parametrize("world_size", (2, 3, 4))
@pytest.mark.parametrize("local_recs", (64, 128))
def test_planar_index_vec16_mapping_is_bijection(world_size: int, local_recs: int):
    """Verify Phase 1 + Phase 2 planar vec16 mapping covers all active dst vec16s 1-to-1."""
    cycles = 8
    local_page_vec16 = (local_recs * 68) // 16
    sp_base = 3
    cur_sp = 5
    vec_idx = torch.arange(cur_sp * local_page_vec16, dtype=torch.int64)
    all_dst = torch.cat(
        [
            _planar_index_dst_vec16(
                vec_idx,
                sp_base=sp_base,
                r_id=r,
                world_size=world_size,
                local_page_vec16=local_page_vec16,
                cycles_per_superpage=cycles,
            )
            for r in range(world_size)
        ]
    )
    expected = torch.arange(
        sp_base * world_size * local_page_vec16,
        (sp_base + cur_sp) * world_size * local_page_vec16,
        dtype=torch.int64,
    )
    assert torch.equal(torch.sort(all_dst).values, expected)


def test_planar_index_geometry_validation():
    """Validate host-side geometry checks for planar_index=True (64 B data + 4 B scale/rec)."""
    # Valid MXFP4 geometries: r=1 (P=128), r=2 (P=64), and smaller aligned P=32.
    assert _validate_planar_index_geometry(
        local_page_bytes=128 * 68, group_bytes=16 * 68, cycles_per_superpage=8
    ) == (128 * 64, 16 * 64, 16 * 4)
    assert _validate_planar_index_geometry(
        local_page_bytes=64 * 68, group_bytes=8 * 68, cycles_per_superpage=8
    ) == (64 * 64, 8 * 64, 8 * 4)
    assert _validate_planar_index_geometry(
        local_page_bytes=32 * 68, group_bytes=4 * 68, cycles_per_superpage=8
    ) == (32 * 64, 4 * 64, 4 * 4)

    # Reject scale_group_bytes not divisible by 16 (group_recs=2 -> 8 B scales/cycle).
    with pytest.raises(ValueError, match="scale_group_bytes"):
        _validate_planar_index_geometry(
            local_page_bytes=16 * 68, group_bytes=2 * 68, cycles_per_superpage=8
        )

    ch = _cpu_channel(rank=0, world_size=3, max_shard_bytes=128 * 1024)
    pt = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    s0 = torch.tensor([0], dtype=torch.int32)
    e0 = torch.tensor([2], dtype=torch.int32)

    invalid_cases = [
        # NVFP4 latent page (288 B/rec) accidentally passed with planar_index=True.
        (64 * 288, 8 * 288, "multiple of 68"),
        # Generic 4096 B page not a multiple of 68.
        (4096, 512, "multiple of 68"),
        # cycles=17 divides 4352 (64*68) with 16B-aligned group_bytes=256, but 64 % 17 != 0.
        (64 * 68, 256, "local_recs"),
        # cycles=17 divides 8704 (128*68) with 16B-aligned group_bytes=512, but 128 % 17 != 0.
        (128 * 68, 512, "local_recs"),
        # group_recs=2 -> group_bytes=136 not a multiple of 16.
        (16 * 68, 2 * 68, "group_bytes"),
    ]
    for lp_bytes, g_bytes, err_match in invalid_cases:
        cache = torch.zeros((4, lp_bytes), dtype=torch.uint8)
        dst = torch.zeros((4 * 3 * lp_bytes,), dtype=torch.uint8)
        with pytest.raises(ValueError, match=err_match):
            ch.reconstruct(
                cache,
                pt,
                dst,
                s0,
                e0,
                max_superpages=4,
                local_page_bytes=lp_bytes,
                group_bytes=g_bytes,
                planar_index=True,
                launcher=lambda *a, **kw: None,
            )
        with pytest.raises(ValueError, match=err_match):
            dcp_kv_reconstruct_reference(
                [cache, cache, cache],
                [pt, pt, pt],
                start_sp=0,
                end_sp=2,
                max_superpages=4,
                local_page_bytes=lp_bytes,
                group_bytes=g_bytes,
                planar_index=True,
            )


def _pr1_uninterleave_index_pages_i32_oracle(
    rank_caches: list[torch.Tensor],
    rank_page_tables: list[torch.Tensor],
    *,
    start_sp: int,
    end_sp: int,
    max_superpages: int,
    local_recs: int,
    cycles_per_superpage: int,
    initial_dst: torch.Tensor,
) -> torch.Tensor:
    """Direct CPU reference matching planar SoA MXFP4 index-page uninterleaving (int32 units)."""
    world_size = len(rank_caches)
    local_page_bytes = local_recs * 68
    group_recs = local_recs // cycles_per_superpage
    page_i32 = local_page_bytes // 4
    page_data_i32 = (local_recs * 64) // 4
    data_group_i32 = (group_recs * 64) // 4
    scale_group_i32 = (group_recs * 4) // 4

    dst_u8 = initial_dst.clone().contiguous().view(torch.uint8).reshape(-1)
    dst_i32 = dst_u8.view(torch.int32)
    s0 = max(0, min(max_superpages, start_sp))
    e0 = max(0, min(max_superpages, end_sp))

    for sp in range(s0, e0):
        for r in range(world_size):
            cache_u8 = rank_caches[r].contiguous().view(torch.uint8).reshape(-1)
            num_pages = int(cache_u8.numel()) // local_page_bytes
            cache_i32 = cache_u8[: num_pages * local_page_bytes].view(torch.int32)
            pt = rank_page_tables[r]
            pt_row = pt[0] if pt.ndim == 2 else pt
            phys = int(pt_row[sp].item())
            if 0 <= phys < num_pages:
                src_page_i32 = cache_i32[phys * page_i32 : (phys + 1) * page_i32]
            else:
                src_page_i32 = torch.zeros((page_i32,), dtype=torch.int32)
            for cycle in range(cycles_per_superpage):
                global_group = cycle * world_size + r
                out_page = sp * world_size + (global_group // cycles_per_superpage)
                out_grp = global_group % cycles_per_superpage
                dst_page_base = out_page * page_i32
                src_data_off = cycle * data_group_i32
                dst_data_off = dst_page_base + out_grp * data_group_i32
                dst_i32[dst_data_off : dst_data_off + data_group_i32].copy_(
                    src_page_i32[src_data_off : src_data_off + data_group_i32]
                )
                src_scale_off = page_data_i32 + cycle * scale_group_i32
                dst_scale_off = (
                    dst_page_base + page_data_i32 + out_grp * scale_group_i32
                )
                dst_i32[dst_scale_off : dst_scale_off + scale_group_i32].copy_(
                    src_page_i32[src_scale_off : src_scale_off + scale_group_i32]
                )
    return dst_u8


@pytest.mark.parametrize("dcp_degree", (2, 3, 4))
@pytest.mark.parametrize(
    "ratio,local_recs,cycles_per_superpage",
    [
        (1, 128, 8),  # r=1 MXFP4 Index: 8704 B/page (512 data + 32 scale vec16)
        (2, 64, 8),  # r=2 MXFP4 Index: 4352 B/page (256 data + 16 scale vec16)
    ],
)
@pytest.mark.parametrize("bounds_dtype", (torch.int32, torch.int64))
def test_planar_index_mxfp4_multi_rank_bit_exact_oracle(
    dcp_degree: int,
    ratio: int,
    local_recs: int,
    cycles_per_superpage: int,
    bounds_dtype: torch.dtype,
):
    """Bit-exact Phase 1 + Phase 2 planar SoA oracle for MXFP4 index pages (r=1/r=2, world=2/3/4).

    Builds a linear global token sequence ``[N, 64 B data]`` + ``[N, 4 B scale]``,
    forward-shards tokens across DCP ranks into permuted physical planar pages,
    runs the exact Phase 1 + Phase 2 vec16 kernel simulation, and checks bit-exact
    parity against:
      1. Ground-truth linear planar pages from the original token stream,
      2. ``dcp_kv_reconstruct_reference(..., planar_index=True)``, and
      3. PR #1's ``_dcp_uninterleave_index_pages_kernel`` int32 oracle.
    """
    torch.manual_seed(4200 + dcp_degree * 97 + ratio * 13)
    local_page_bytes = local_recs * 68
    group_recs = local_recs // cycles_per_superpage
    group_bytes = group_recs * 68
    data_page_bytes = local_recs * 64
    scale_page_bytes = local_recs * 4
    max_superpages = 17
    num_pages = 24
    total_global_pages = max_superpages * dcp_degree
    total_tokens = total_global_pages * local_recs

    # Ground-truth linear token stream with distinct E2M1 data and UE8M0 scale planes.
    gt_data = torch.randint(0, 256, (total_tokens, 64), dtype=torch.uint8)
    gt_scale = torch.randint(0, 256, (total_tokens, 4), dtype=torch.uint8)

    # Permute physical pages per rank and inject one unallocated (-1) entry.
    rank_page_tables = []
    for r in range(dcp_degree):
        perm = torch.randperm(num_pages, dtype=torch.int32)[:max_superpages]
        perm[5] = -1
        rank_page_tables.append(perm.unsqueeze(0).contiguous())

    # Forward DCP cyclic sharding into rank-local planar physical pages.
    rank_caches = [
        torch.full((num_pages, local_page_bytes), 0xEE, dtype=torch.uint8)
        for _ in range(dcp_degree)
    ]
    # Also construct expected linear planar pages with -1 physical pages masked to zero.
    gt_linear_pages = torch.zeros(
        (total_global_pages, local_page_bytes), dtype=torch.uint8
    )
    for out_page in range(total_global_pages):
        sp = out_page // dcp_degree
        out_page_off = out_page % dcp_degree
        for out_grp in range(cycles_per_superpage):
            global_group = out_page_off * cycles_per_superpage + out_grp
            r = global_group % dcp_degree
            cycle = global_group // dcp_degree
            phys = int(rank_page_tables[r][0, sp].item())
            tok_start = out_page * local_recs + out_grp * group_recs
            tok_end = tok_start + group_recs
            if 0 <= phys < num_pages:
                local_data_off = cycle * group_recs * 64
                local_scale_off = data_page_bytes + cycle * group_recs * 4
                rank_caches[r][
                    phys, local_data_off : local_data_off + group_recs * 64
                ].copy_(gt_data[tok_start:tok_end].reshape(-1))
                rank_caches[r][
                    phys, local_scale_off : local_scale_off + group_recs * 4
                ].copy_(gt_scale[tok_start:tok_end].reshape(-1))

                dst_data_off = out_grp * group_recs * 64
                dst_scale_off = data_page_bytes + out_grp * group_recs * 4
                gt_linear_pages[
                    out_page, dst_data_off : dst_data_off + group_recs * 64
                ].copy_(gt_data[tok_start:tok_end].reshape(-1))
                gt_linear_pages[
                    out_page, dst_scale_off : dst_scale_off + group_recs * 4
                ].copy_(gt_scale[tok_start:tok_end].reshape(-1))

    # Deliberately choose shard_capacity holding 3 superpages to exercise multi-chunk looping.
    max_shard_bytes = 3 * local_page_bytes
    layout = _dcp_kv_reconstruct_layout(
        max_shard_bytes=max_shard_bytes, world_size=dcp_degree
    )
    staging_slabs = [
        torch.zeros(layout.staging_bytes, dtype=torch.uint8) for _ in range(dcp_degree)
    ]
    staging_ptrs = tuple(int(s.data_ptr()) for s in staging_slabs)
    signal_ptrs = tuple(0x2100_0000 + r * 0x0010_0000 for r in range(dcp_degree))
    channels = [
        PCIeDCPKVReconstruct(
            rank=r,
            world_size=dcp_degree,
            device="cpu",
            max_shard_bytes=max_shard_bytes,
            signal_ptrs=signal_ptrs,
            staging_ptrs=staging_ptrs,
            blocks=16,
            threads=128,
        )
        for r in range(dcp_degree)
    ]

    for s_val, e_val in ((0, 0), (0, 1), (0, 3), (0, 11), (6, 15), (9, 4)):
        sentinel = torch.full(
            (total_global_pages * local_page_bytes,),
            0xA5,
            dtype=torch.uint8,
        )
        rank_dsts = [sentinel.clone() for _ in range(dcp_degree)]
        start_sp = torch.tensor([s_val], dtype=bounds_dtype)
        end_sp = torch.tensor([e_val], dtype=bounds_dtype)

        stats = _simulate_kernel_multi_rank(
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
            planar_index=True,
        )
        expected_ref = dcp_kv_reconstruct_reference(
            rank_caches,
            rank_page_tables,
            start_sp=start_sp,
            end_sp=end_sp,
            max_superpages=max_superpages,
            local_page_bytes=local_page_bytes,
            group_bytes=group_bytes,
            initial_dst=sentinel,
            planar_index=True,
        )
        assert expected_ref.shape == (total_global_pages, local_page_bytes)
        expected_pr1 = _pr1_uninterleave_index_pages_i32_oracle(
            rank_caches,
            rank_page_tables,
            start_sp=s_val,
            end_sp=e_val,
            max_superpages=max_superpages,
            local_recs=local_recs,
            cycles_per_superpage=cycles_per_superpage,
            initial_dst=sentinel,
        )

        # Build ground-truth expected buffer (active global pages + untouched sentinel outside).
        expected_gt_pages = sentinel.clone().view(total_global_pages, local_page_bytes)
        s0 = max(0, min(max_superpages, s_val))
        e0 = max(0, min(max_superpages, e_val))
        if e0 > s0:
            expected_gt_pages[s0 * dcp_degree : e0 * dcp_degree].copy_(
                gt_linear_pages[s0 * dcp_degree : e0 * dcp_degree]
            )
        expected_gt = expected_gt_pages.reshape(-1)

        assert torch.equal(expected_ref.reshape(-1), expected_gt)
        assert torch.equal(expected_pr1, expected_gt)
        for r in range(dcp_degree):
            assert torch.equal(rank_dsts[r], expected_gt)
            # Explicitly check data plane and scale plane slice boundaries on active pages.
            if e0 > s0:
                got_pages = rank_dsts[r].view(total_global_pages, local_page_bytes)
                assert torch.equal(
                    got_pages[s0 * dcp_degree : e0 * dcp_degree, :data_page_bytes],
                    gt_linear_pages[
                        s0 * dcp_degree : e0 * dcp_degree, :data_page_bytes
                    ],
                )
                assert torch.equal(
                    got_pages[
                        s0 * dcp_degree : e0 * dcp_degree,
                        data_page_bytes : data_page_bytes + scale_page_bytes,
                    ],
                    gt_linear_pages[
                        s0 * dcp_degree : e0 * dcp_degree,
                        data_page_bytes : data_page_bytes + scale_page_bytes,
                    ],
                )

        active = max(0, e0 - s0)
        if active == 0:
            assert stats["chunk_sizes"] == []
            assert stats["epochs_per_rank"] == [0] * dcp_degree
        else:
            assert sum(stats["chunk_sizes"]) == active
            expected_epochs = (
                1 + len(stats["chunk_sizes"])
                if stats["ping_pong"]
                else 2 * len(stats["chunk_sizes"])
            )
            assert stats["epochs_per_rank"] == [expected_epochs] * dcp_degree

    # Negative regression check: AoS (planar_index=False) scrambles planar MXFP4 index pages.
    aos_out = dcp_kv_reconstruct_reference(
        rank_caches,
        rank_page_tables,
        start_sp=0,
        end_sp=3,
        max_superpages=max_superpages,
        local_page_bytes=local_page_bytes,
        group_bytes=group_bytes,
        planar_index=False,
    ).reshape(-1)
    planar_out = dcp_kv_reconstruct_reference(
        rank_caches,
        rank_page_tables,
        start_sp=0,
        end_sp=3,
        max_superpages=max_superpages,
        local_page_bytes=local_page_bytes,
        group_bytes=group_bytes,
        planar_index=True,
    ).reshape(-1)
    assert not torch.equal(aos_out, planar_out)


def test_allocate_shared_buffer_syncs_stream0_after_zero_fill_before_ipc_export(
    monkeypatch,
):
    """Verify _allocate_shared_buffer synchronizes Stream 0 after cudaMemset before IPC handle export."""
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

    events: list[tuple] = []

    class RecordingIPC:
        def cudaMalloc(self, size):
            events.append(("cudaMalloc", size))
            return 0x10000

        def cudaMemset(self, ptr, value, size):
            events.append(("cudaMemset", ptr, value, size))

        def cudaStreamSynchronize(self, stream=0):
            events.append(("cudaStreamSynchronize", stream))

        def cudaIpcGetMemHandleBytes(self, ptr):
            events.append(("cudaIpcGetMemHandleBytes", ptr))
            return b"local"

        def cudaIpcOpenMemHandleBytes(self, handle):
            events.append(("cudaIpcOpenMemHandleBytes", handle))
            return 0x20000

        def cudaIpcCloseMemHandle(self, ptr):
            events.append(("cudaIpcCloseMemHandle", ptr))

        def cudaFree(self, ptr):
            events.append(("cudaFree", ptr))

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

    buf = PCIeOneshotAllReduce._allocate_shared_buffer(
        object(), 4096, zero_fill=True, ipc=RecordingIPC()
    )
    assert buf.local_ptr == 0x10000
    assert events[:4] == [
        ("cudaMalloc", 4096),
        ("cudaMemset", 0x10000, 0, 4096),
        ("cudaStreamSynchronize", 0),
        ("cudaIpcGetMemHandleBytes", 0x10000),
    ]

    # Fallback to cudaDeviceSynchronize for custom VMM / recording-allocator IPC adapters.
    dev_events: list[tuple] = []

    class DeviceSyncIPC:
        def cudaMalloc(self, size):
            dev_events.append(("cudaMalloc", size))
            return 0x30000

        def cudaMemset(self, ptr, value, size):
            dev_events.append(("cudaMemset", ptr, value, size))

        def cudaDeviceSynchronize(self):
            dev_events.append(("cudaDeviceSynchronize",))

        def cudaIpcGetMemHandleBytes(self, ptr):
            dev_events.append(("cudaIpcGetMemHandleBytes", ptr))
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
    assert dev_events[:4] == [
        ("cudaMalloc", 4096),
        ("cudaMemset", 0x30000, 0, 4096),
        ("cudaDeviceSynchronize",),
        ("cudaIpcGetMemHandleBytes", 0x30000),
    ]

    # Fail closed if an IPC adapter defines neither sync method when zero_fill=True.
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


def test_from_exchange_group_resolves_unspecified_cuda_device_index(monkeypatch):
    """Verify device='cuda' (index None) resolves via torch.cuda.current_device(), not hardcoded 0."""
    import contextlib
    from b12x.comm.pcie import pcie_dcp_kv_reconstruct as recon_mod
    from b12x.comm.pcie.pcie_oneshot import _OwnedSharedBuffer

    set_devices: list[int] = []

    class FakeIPC:
        def cudaSetDevice(self, dev: int):
            set_devices.append(dev)

    monkeypatch.setattr(recon_mod, "_device_guard", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr("torch.cuda.current_device", lambda: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 1)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 3)
    monkeypatch.setattr(recon_mod, "get_visible_sm_count", lambda _dev: 188)

    def fake_broadcast_gather(local_obj, _group):
        return [local_obj, local_obj, local_obj]

    monkeypatch.setattr(recon_mod, "_broadcast_gather_object", fake_broadcast_gather)
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_oneshot._broadcast_gather_object",
        fake_broadcast_gather,
    )
    monkeypatch.setattr(
        recon_mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(
            lambda group, size, *, zero_fill, ipc: _OwnedSharedBuffer(
                local_ptr=0x1000,
                peer_ptrs=(0x1000, 0x2000, 0x3000),
                remote_ptrs=(0x1000, 0x3000),
                nbytes=size,
            )
        ),
    )
    # Bypass _normalize_device filling index so we test _cuda_device_index directly too.
    monkeypatch.setattr(recon_mod, "_normalize_device", lambda _d: torch.device("cuda"))
    ch = PCIeDCPKVReconstruct.from_exchange_group(
        exchange_group=object(),
        device="cuda",
        ipc=FakeIPC(),
    )
    assert set_devices == [2, 2]
    assert ch.rank == 1
    assert ch.world_size == 3


@pytest.mark.parametrize(
    "mismatch_field", ("max_shard_bytes", "threads", "block_limit")
)
def test_from_exchange_group_validates_collective_contract(
    monkeypatch, mismatch_field: str
):
    """Verify divergent max_shard_bytes, threads, or block_limit fails closed before IPC allocation."""
    import contextlib
    from b12x.comm.pcie import pcie_dcp_kv_reconstruct as recon_mod

    alloc_called = []

    class FakeIPC:
        def cudaSetDevice(self, dev: int):
            pass

    monkeypatch.setattr(recon_mod, "_device_guard", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr("torch.distributed.get_rank", lambda group=None: 0)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group=None: 3)
    monkeypatch.setattr(recon_mod, "get_visible_sm_count", lambda _dev: 170)
    monkeypatch.setattr(
        recon_mod.PCIeOneshotAllReduce,
        "_allocate_shared_buffer",
        staticmethod(lambda *a, **kw: alloc_called.append((a, kw))),
    )

    def make_peer_contract(local_contract):
        ws, msb, threads, cap, fixed_blocks, shard_cap, slab_bytes = local_contract
        if mismatch_field == "max_shard_bytes":
            return (
                ws,
                msb * 2,
                threads,
                cap,
                fixed_blocks,
                shard_cap * 2,
                slab_bytes + shard_cap * 2,
            )
        if mismatch_field == "threads":
            return (ws, msb, 128, cap, fixed_blocks, shard_cap, slab_bytes)
        return (ws, msb, threads, 64, 64, shard_cap, slab_bytes)

    def fake_broadcast_gather(local_obj, _group):
        if isinstance(local_obj, int):
            return [170, 96, 140]
        if local_obj == ():
            return [(), (), ()]
        return [local_obj, make_peer_contract(local_obj), local_obj]

    monkeypatch.setattr(recon_mod, "_broadcast_gather_object", fake_broadcast_gather)
    monkeypatch.setattr(
        "b12x.comm.pcie.pcie_oneshot._broadcast_gather_object",
        fake_broadcast_gather,
    )

    with pytest.raises(RuntimeError, match="contract differs"):
        PCIeDCPKVReconstruct.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 0),
            max_shard_bytes=DEFAULT_MAX_SHARD_BYTES,
            threads=256,
            block_limit=128,
            ipc=FakeIPC(),
        )
    assert alloc_called == []


def test_reconstruct_world_size_gt4_uses_runtime_loop_and_alignment_validation():
    """Verify world_size > 4 gates constexpr unrolling and validates pointer alignment and page_table width."""
    pcie_dir = Path(pcie.__file__).resolve().parent
    src = (pcie_dir / "_dcp_kv_reconstruct_cute.py").read_text(encoding="utf-8")
    assert src.count("if cutlass.const_expr(self._world_size <= 4):") == 3
    assert "step_rt = Int32(1)" in src

    # world_size=8 kernel specialization constructs cleanly.
    launch8 = _DCPKVReconstructLaunch(
        world_size=8, rank=3, threads=256, bounds_i64=False, planar_index=True
    )
    assert launch8._world_size == 8

    # Misaligned signal_ptrs / staging_ptrs fail closed in __init__.
    with pytest.raises(ValueError, match="signal_ptrs"):
        PCIeDCPKVReconstruct(
            rank=0,
            world_size=2,
            device="cpu",
            signal_ptrs=(0x1002, 0x2000),
            staging_ptrs=(0x3000, 0x4000),
        )
    with pytest.raises(ValueError, match="staging_ptrs"):
        PCIeDCPKVReconstruct(
            rank=0,
            world_size=2,
            device="cpu",
            signal_ptrs=(0x1000, 0x2000),
            staging_ptrs=(0x3008, 0x4000),
        )

    # Misaligned CUDA tensor pointers fail closed in reconstruct().
    ch = _cpu_channel(rank=0, world_size=2)
    ch.device = torch.device("cuda", 0)

    class _FakeCudaBuf:
        def __init__(self, shape, dtype, ptr):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = ch.device
            self._ptr = ptr

        def is_contiguous(self):
            return True

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self):
            return torch.tensor([], dtype=self.dtype).element_size()

        def data_ptr(self):
            return self._ptr

    ok_cache = _FakeCudaBuf((2, 4096), torch.uint8, 0x10000)
    ok_pt = _FakeCudaBuf((1, 4), torch.int32, 0x20000)
    ok_dst = _FakeCudaBuf((8, 4096), torch.uint8, 0x30000)
    ok_s0 = _FakeCudaBuf((1,), torch.int32, 0x40000)
    ok_e0 = _FakeCudaBuf((1,), torch.int32, 0x40004)
    with pytest.raises(ValueError, match="page_table pointer"):
        ch.reconstruct(
            ok_cache,
            _FakeCudaBuf((1, 4), torch.int32, 0x20002),
            ok_dst,
            ok_s0,
            ok_e0,
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            launcher=lambda *a, **kw: None,
        )
    with pytest.raises(ValueError, match="start_sp and end_sp pointers"):
        ch.reconstruct(
            ok_cache,
            ok_pt,
            ok_dst,
            _FakeCudaBuf((1,), torch.int64, 0x40004),
            _FakeCudaBuf((1,), torch.int64, 0x40008),
            max_superpages=4,
            local_page_bytes=4096,
            group_bytes=512,
            launcher=lambda *a, **kw: None,
        )

    # dcp_kv_reconstruct_reference validates pt.shape[-1] >= max_superpages for AoS and planar_index.
    caches = [torch.zeros((2, 64 * 68), dtype=torch.uint8) for _ in range(2)]
    short_pts = [torch.zeros((1, 2), dtype=torch.int32) for _ in range(2)]
    for planar in (False, True):
        with pytest.raises(ValueError, match="page_table width"):
            dcp_kv_reconstruct_reference(
                caches,
                short_pts,
                start_sp=0,
                end_sp=2,
                max_superpages=4,
                local_page_bytes=64 * 68,
                group_bytes=8 * 68,
                planar_index=planar,
            )


def test_planar_index_2_fp8_128_tp9_reference_and_validation():
    """Verify planar_index=2 (64-record 8448-byte FP8 index pages) at world_size=9."""
    assert 9 in SUPPORTED_WORLD_SIZES
    world_size = 9
    local_page_bytes = 64 * 132
    group_bytes = 132

    caches = [
        torch.zeros((2, local_page_bytes), dtype=torch.uint8) for _ in range(world_size)
    ]
    for r in range(world_size):
        page_data = torch.arange(64 * 128, dtype=torch.int64).reshape(64, 128)
        caches[r][0, : 64 * 128] = (
            ((page_data + r * 7) % 251).to(torch.uint8).reshape(-1)
        )
        scale_data = torch.arange(64 * 4, dtype=torch.int64).reshape(64, 4)
        caches[r][0, 64 * 128 :] = (
            ((scale_data + r * 13) % 241).to(torch.uint8).reshape(-1)
        )
    page_tables = [torch.tensor([[0]], dtype=torch.int32) for _ in range(world_size)]

    with pytest.raises(ValueError, match="planar_index=2"):
        dcp_kv_reconstruct_reference(
            caches,
            page_tables,
            start_sp=0,
            end_sp=1,
            max_superpages=1,
            local_page_bytes=64 * 68,
            group_bytes=8 * 68,
            planar_index=2,
        )

    out = dcp_kv_reconstruct_reference(
        caches,
        page_tables,
        start_sp=0,
        end_sp=1,
        max_superpages=1,
        local_page_bytes=local_page_bytes,
        group_bytes=group_bytes,
        planar_index=2,
    )
    assert out.shape == (world_size, local_page_bytes)
    for rec in range(64):
        for r in range(world_size):
            g_rec = rec * world_size + r
            out_p, out_r = divmod(g_rec, 64)
            expected_data = caches[r][0, rec * 128 : (rec + 1) * 128]
            actual_data = out[out_p, out_r * 128 : (out_r + 1) * 128]
            assert torch.equal(actual_data, expected_data)
            expected_scale = caches[r][0, 64 * 128 + rec * 4 : 64 * 128 + (rec + 1) * 4]
            actual_scale = out[out_p, 64 * 128 + out_r * 4 : 64 * 128 + (out_r + 1) * 4]
            assert torch.equal(actual_scale, expected_scale)

    # Out-of-range and wrong-type planar_index values fail closed across all entry points.
    from b12x.comm.pcie._dcp_kv_reconstruct_cute import _DCPKVReconstructLaunch
    from b12x.comm.pcie.pcie_dcp_kv_reconstruct import PCIeDCPKVReconstruct

    for bad in (-1, 3):
        with pytest.raises(ValueError, match="planar_index must be in"):
            _DCPKVReconstructLaunch(world_size=9, rank=0, planar_index=bad)
        with pytest.raises(ValueError, match="planar_index must be in"):
            dcp_kv_reconstruct_reference(
                caches,
                page_tables,
                start_sp=0,
                end_sp=1,
                max_superpages=1,
                local_page_bytes=local_page_bytes,
                group_bytes=group_bytes,
                planar_index=bad,
            )
        ch = object.__new__(PCIeDCPKVReconstruct)
        ch._closed = False
        ch.device = torch.device("cpu")
        with pytest.raises(ValueError, match="planar_index must be in"):
            ch.prepare_kernel(planar_index=bad)
    with pytest.raises(TypeError, match="planar_index must be a bool or int"):
        _DCPKVReconstructLaunch(world_size=9, rank=0, planar_index="2")  # type: ignore[arg-type]
