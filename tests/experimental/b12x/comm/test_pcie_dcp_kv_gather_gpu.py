"""Opt-in multi-GPU SM12x functional & CUDAGraph parity tests for PCIeDCPKVGather."""

from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cuda.bindings import runtime as cudart

from b12x.comm.pcie.pcie_dcp_kv_gather import (
    NVFP4_LATENT_RECORD_BYTES,
    PCIeDCPKVGather,
    as_compressed_mla_kv_view,
    compact_dcp_l20_delta_gpu,
    compact_dcp_physical_keys_gpu,
    kv_gather_dedup_reference,
    kv_gather_reference,
    warmup_dcp_dedup_compact_triton,
)


pytestmark = pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_DCP_KV_GATHER_TEST") != "1"
    or torch.cuda.device_count() < 2,
    reason="set B12X_RUN_PCIE_DCP_KV_GATHER_TEST=1 on >= 2 CUDA GPUs to run GPU tests",
)


def _cuda_graph_node_counts(graph: torch.cuda.CUDAGraph) -> tuple[int, int]:
    """Return ``(kernel_nodes, memcpy_nodes)`` for a retained CUDA graph."""
    graph_handle = graph.raw_cuda_graph()
    result, _, num_nodes = cudart.cudaGraphGetNodes(graph_handle)
    assert result == cudart.cudaError_t.cudaSuccess
    result, nodes, returned_nodes = cudart.cudaGraphGetNodes(graph_handle, num_nodes)
    assert result == cudart.cudaError_t.cudaSuccess
    assert returned_nodes == num_nodes
    kernel_type = cudart.cudaGraphNodeType.cudaGraphNodeTypeKernel
    memcpy_type = cudart.cudaGraphNodeType.cudaGraphNodeTypeMemcpy
    kernel_count = 0
    memcpy_count = 0
    for node in nodes[:num_nodes]:
        result, node_type = cudart.cudaGraphNodeGetType(node)
        assert result == cudart.cudaError_t.cudaSuccess
        kernel_count += node_type == kernel_type
        memcpy_count += node_type == memcpy_type
    return kernel_count, memcpy_count


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _build_deterministic_sharded_fixture(
    *,
    world_size: int,
    num_requests: int,
    global_records_per_req: int,
    group_records: int,
    local_page_records: int,
    record_bytes: int = NVFP4_LATENT_RECORD_BYTES,
    seed: int = 123,
):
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
    for r in range(world_size):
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
                if (gg % world_size) == r:
                    local_rec = (gg // world_size) * group_records + (g % group_records)
                    lp = local_rec // local_page_records
                    off = local_rec % local_page_records
                    phys = int(pt[req, lp].item())
                    cache[phys, off] = global_kv[req, g]
        rank_caches.append(cache)
        rank_page_tables.append(pt)
    return global_kv, rank_caches, rank_page_tables


def _dcp_kv_gather_gpu_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    channel = None
    try:
        topk = 512
        max_rows = 32
        rec_bytes = NVFP4_LATENT_RECORD_BYTES
        channel = PCIeDCPKVGather.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_rows=max_rows,
            topk=topk,
            record_bytes=rec_bytes,
        )
        channel.prepare_kernel(has_request_ids=False, write_scratch_indices=True)
        channel.prepare_kernel(has_request_ids=True, write_scratch_indices=True)

        # 1. Eager parity across ratio=1 & ratio=2, request_ids (incl. neg/pos OOB),
        # phys == -1, skewed ownership, all-invalid rows, and padded-stride 2D cache.
        for ratio, group_records, local_page_records in ((1, 16, 128), (2, 8, 64)):
            rows = 8
            num_requests = 4
            global_recs = local_page_records * world_size * 2
            _, rank_caches_3d, rank_pts = _build_deterministic_sharded_fixture(
                world_size=world_size,
                num_requests=num_requests,
                global_records_per_req=global_recs,
                group_records=group_records,
                local_page_records=local_page_records,
                record_bytes=rec_bytes,
                seed=500 + ratio * 17,
            )
            # Inject an unallocated physical page (-1) on rank 0, req 0, page 0.
            rank_pts[0][0, 0] = -1

            gen = torch.Generator().manual_seed(900 + ratio)
            global_indices_cpu = torch.randint(
                0, global_recs, (rows, topk), generator=gen, dtype=torch.int32
            )
            global_indices_cpu[0, :] = -1  # all-invalid row
            # Row 1: skewed ownership (all owned by rank 0).
            global_indices_cpu[1, :] = torch.randint(
                0,
                global_recs // (group_records * world_size),
                (topk,),
                generator=gen,
                dtype=torch.int32,
            ) * (group_records * world_size) + torch.randint(
                0, group_records, (topk,), generator=gen, dtype=torch.int32
            )
            # Row 6 negative OOB (-1), Row 7 positive OOB (>= num_requests).
            request_ids_cpu = torch.tensor(
                [0, 1, 2, 3, 0, 1, -1, num_requests + 3], dtype=torch.int32
            )

            # Build padded-stride 2D latent_cache (stride(0) > shape(1)).
            page_bytes = local_page_records * rec_bytes
            padded_stride = page_bytes + 512
            rank_caches_2d = []
            for c3d in rank_caches_3d:
                backing = torch.full(
                    (c3d.shape[0], padded_stride), 0xEE, dtype=torch.uint8
                )
                backing[:, :page_bytes].copy_(c3d.view(c3d.shape[0], page_bytes))
                rank_caches_2d.append(backing[:, :page_bytes])

            cache_dev_backing = torch.full(
                (rank_caches_3d[rank].shape[0], padded_stride),
                0xEE,
                dtype=torch.uint8,
                device=device,
            )
            cache_dev_backing[:, :page_bytes].copy_(
                rank_caches_3d[rank].view(-1, page_bytes).to(device)
            )
            cache_dev = cache_dev_backing[:, :page_bytes]
            pt_dev = rank_pts[rank].to(device)
            gi_dev = global_indices_cpu.to(device)
            req_dev = request_ids_cpu.to(device)

            # Poison destination slot before gather so untouched trailing invalid slots are verified.
            slot = channel.next_slot
            channel.scratch_view(rows, slot=slot).fill_(0xCC)
            sentinel = torch.full((rows, topk, rec_bytes), 0xCC, dtype=torch.uint8)
            torch.cuda.synchronize(device)
            dist.barrier()
            gathered_kv, scratch_idx = channel.gather(
                gi_dev,
                cache_dev,
                pt_dev,
                group_records=group_records,
                local_page_records=local_page_records,
                request_ids=req_dev,
            )
            torch.cuda.synchronize(device)
            assert channel.last_slot == slot
            assert scratch_idx is not None
            mla_view = as_compressed_mla_kv_view(gathered_kv, indexed_page_size=64)
            assert mla_view.data_ptr() == gathered_kv.data_ptr()

            ref_kv, ref_idx = kv_gather_reference(
                global_indices_cpu,
                rank_caches_2d,
                rank_pts,
                group_records=group_records,
                local_page_records=local_page_records,
                record_bytes=rec_bytes,
                request_ids=request_ids_cpu,
                initial_buffer=sentinel,
            )
            assert torch.equal(scratch_idx.cpu(), ref_idx)
            assert torch.equal(gathered_kv.cpu(), ref_kv)

        # 2. CUDA graph capture/replay interleaved with eager calls under a delayed
        # consumer on rank 0 (regression test for post-replay WAR ping-pong safety).
        rows = 4
        group_records, local_page_records = 16, 128
        global_recs = local_page_records * world_size * 2
        _, rank_caches_a, rank_pts_a = _build_deterministic_sharded_fixture(
            world_size=world_size,
            num_requests=1,
            global_records_per_req=global_recs,
            group_records=group_records,
            local_page_records=local_page_records,
            record_bytes=rec_bytes,
            seed=2026,
        )
        cache_a_dev = rank_caches_a[rank].to(device)
        pt_a_dev = rank_pts_a[rank].to(device)

        gen_g = torch.Generator().manual_seed(3030)
        gi_graph_cpu = torch.randint(
            0, global_recs, (rows, topk), generator=gen_g, dtype=torch.int32
        )
        gi_eager_cpu = torch.randint(
            0, global_recs, (rows, topk), generator=gen_g, dtype=torch.int32
        )
        gi_graph_dev = gi_graph_cpu.to(device)
        gi_eager_dev = gi_eager_cpu.to(device)
        si_graph_dev = torch.empty((rows, topk), dtype=torch.int32, device=device)
        consumed_graph = torch.empty(
            (rows, topk, rec_bytes), dtype=torch.uint8, device=device
        )

        ref_graph_kv, ref_graph_idx = kv_gather_reference(
            gi_graph_cpu,
            rank_caches_a,
            rank_pts_a,
            group_records=group_records,
            local_page_records=local_page_records,
            record_bytes=rec_bytes,
        )
        ref_eager_kv, ref_eager_idx = kv_gather_reference(
            gi_eager_cpu,
            rank_caches_a,
            rank_pts_a,
            group_records=group_records,
            local_page_records=local_page_records,
            record_bytes=rec_bytes,
        )

        # 2a. Pure gather() graph: prove exact 1 kernel node and 0 memcpy/DMA nodes.
        comm_stream = torch.cuda.Stream(device=device)
        pure_graph = torch.cuda.CUDAGraph(keep_graph=True)
        torch.cuda.synchronize(device)
        dist.barrier()
        with channel.capture(stream=comm_stream):
            with torch.cuda.graph(pure_graph, stream=comm_stream):
                channel.gather(
                    gi_graph_dev,
                    cache_a_dev,
                    pt_a_dev,
                    group_records=group_records,
                    local_page_records=local_page_records,
                    scratch_indices=si_graph_dev,
                )
        pure_kernels, pure_memcpys = _cuda_graph_node_counts(pure_graph)
        assert pure_kernels == 1
        assert pure_memcpys == 0
        pure_graph.reset()

        # 2b. Capture a 1-call graph + delayed consumer on rank 0.
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        torch.cuda.synchronize(device)
        dist.barrier()
        with channel.capture(stream=comm_stream):
            with torch.cuda.graph(graph, stream=comm_stream):
                g_kv, _ = channel.gather(
                    gi_graph_dev,
                    cache_a_dev,
                    pt_a_dev,
                    group_records=group_records,
                    local_page_records=local_page_records,
                    scratch_indices=si_graph_dev,
                )
                if rank == 0:
                    torch.cuda._sleep(20_000_000)
                consumed_graph.copy_(g_kv)

        kernel_nodes, _ = _cuda_graph_node_counts(graph)
        assert kernel_nodes >= 1 + int(rank == 0)

        # Interleave: eager1 -> graph.replay() -> eager2 (exact Blocker #1 WAR trace!).
        for _cycle in range(3):
            eager1_kv, eager1_idx = channel.gather(
                gi_eager_dev,
                cache_a_dev,
                pt_a_dev,
                group_records=group_records,
                local_page_records=local_page_records,
            )
            assert eager1_idx is not None
            eager1_snap = eager1_kv.clone()

            consumed_graph.zero_()
            graph.replay()
            graph_snap = consumed_graph.clone()

            eager2_kv, eager2_idx = channel.gather(
                gi_eager_dev,
                cache_a_dev,
                pt_a_dev,
                group_records=group_records,
                local_page_records=local_page_records,
            )
            assert eager2_idx is not None
            eager2_snap = eager2_kv.clone()

            torch.cuda.synchronize(device)
            assert torch.equal(eager1_idx.cpu(), ref_eager_idx)
            assert torch.equal(eager1_snap.cpu(), ref_eager_kv)
            assert torch.equal(si_graph_dev.cpu(), ref_graph_idx)
            assert torch.equal(graph_snap.cpu(), ref_graph_kv)
            assert torch.equal(eager2_idx.cpu(), ref_eager_idx)
            assert torch.equal(eager2_snap.cpu(), ref_eager_kv)
    finally:
        if channel is not None:
            channel.close()
        dist.destroy_process_group()


def test_pcie_dcp_kv_gather_multigpu_eager_and_interleaved_graph_replay():
    """Run multi-GPU PCIeDCPKVGather parity & replay->eager WAR safety verification."""
    world_size = min(torch.cuda.device_count(), 3)
    port = _free_port()
    mp.spawn(
        _dcp_kv_gather_gpu_worker,
        args=(world_size, port),
        nprocs=world_size,
        join=True,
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


def _build_replicated_page_table_fixture(
    *,
    world_size: int,
    num_requests: int,
    shared_pages: int,
    private_pages: int,
    local_page_records: int,
    record_bytes: int = NVFP4_LATENT_RECORD_BYTES,
    seed: int = 2027,
) -> tuple[torch.Tensor, list[torch.Tensor], int]:
    """Create a replicated superpage page_table and per-rank local caches for dedup gather."""
    page_width = shared_pages + private_pages
    total_pages = shared_pages + num_requests * private_pages + 4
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


def _dcp_kv_gather_dedup_gpu_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    channel = None
    try:
        topk = 512
        max_rows = 16
        rec_bytes = NVFP4_LATENT_RECORD_BYTES
        group_records = 16
        local_page_records = 128
        channel = PCIeDCPKVGather.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_rows=max_rows,
            topk=topk,
            record_bytes=rec_bytes,
        )
        # Pre-compile all dedup kernel variants exercised below.
        channel.prepare_dedup_kernel(
            dst_offset_from_device=False, wait_flag_from_device=False
        )
        channel.prepare_dedup_kernel(
            dst_offset_from_device=True,
            dst_offset_is_i64=False,
            wait_flag_from_device=False,
        )
        channel.prepare_dedup_kernel(
            dst_offset_from_device=True,
            dst_offset_is_i64=True,
            wait_flag_from_device=True,
        )

        rows = 8
        num_requests = 4
        shared_pages = 2
        private_pages = 1
        pt_cpu, rank_caches_cpu, num_pages = _build_replicated_page_table_fixture(
            world_size=world_size,
            num_requests=num_requests,
            shared_pages=shared_pages,
            private_pages=private_pages,
            local_page_records=local_page_records,
            record_bytes=rec_bytes,
            seed=7001,
        )
        pt_cpu[1, shared_pages] = -1  # unallocated page -> deterministic zero record
        rank_pts_cpu = [pt_cpu for _ in range(world_size)]
        cache_dev = rank_caches_cpu[rank].to(device)
        pt_dev = pt_cpu.to(device)

        gen = torch.Generator().manual_seed(7002)
        shared_recs = shared_pages * world_size * local_page_records
        priv_recs = private_pages * world_size * local_page_records
        shared_sel = torch.randperm(shared_recs, generator=gen, dtype=torch.int32)[:384]
        gi_cpu = torch.empty((rows, topk), dtype=torch.int32)
        for r in range(rows):
            priv_sel = shared_recs + torch.randint(
                0, priv_recs, (topk - 384,), generator=gen, dtype=torch.int32
            )
            gi_cpu[r, :384] = shared_sel
            gi_cpu[r, 384:] = priv_sel
        gi_cpu[0, :] = -1  # all-invalid row
        # Row 1: skewed ownership (all owned by rank 0).
        gi_cpu[1, :] = torch.randint(
            0,
            shared_recs // (group_records * world_size),
            (topk,),
            generator=gen,
            dtype=torch.int32,
        ) * (group_records * world_size) + torch.randint(
            0, group_records, (topk,), generator=gen, dtype=torch.int32
        )
        gi_cpu[2, 0] = shared_recs + priv_recs + 256  # OOB local_page -> zero record
        req_cpu = torch.tensor(
            [0, 1, 2, 3, 0, 1, -1, num_requests + 1], dtype=torch.int32
        )
        gi_dev = gi_cpu.to(device)
        req_dev = req_cpu.to(device)

        ref_kv_full, ref_idx_full = kv_gather_reference(
            gi_cpu,
            rank_caches_cpu,
            rank_pts_cpu,
            group_records=group_records,
            local_page_records=local_page_records,
            record_bytes=rec_bytes,
            request_ids=req_cpu,
        )
        ref_mla = as_compressed_mla_kv_view(ref_kv_full, indexed_page_size=64)
        ref_mat, ref_valid = _materialize_mla_view(ref_mla, ref_idx_full)

        # 1. Eager parity for both sort_free=False (Triton+CUB) and sort_free=True (CuTe hash).
        for sort_free in (False, True):
            comp = compact_dcp_physical_keys_gpu(
                gi_dev,
                pt_dev,
                world_size=world_size,
                group_records=group_records,
                local_page_records=local_page_records,
                request_ids=req_dev,
                num_pages=num_pages,
                sort_free=sort_free,
            )
            slot = channel.next_slot
            channel.scratch_view(rows, slot=slot).fill_(0xCC)
            sentinel = torch.full((rows * topk, rec_bytes), 0xCC, dtype=torch.uint8)
            torch.cuda.synchronize(device)
            dist.barrier()
            gathered_kv = channel.gather_dedup(
                comp.unique_keys,
                comp.rank_offsets,
                comp.unique_count,
                cache_dev,
                rows=rows,
            )
            torch.cuda.synchronize(device)
            assert channel.last_slot == slot

            ref_dedup_slab = kv_gather_dedup_reference(
                comp.unique_keys.cpu(),
                comp.rank_offsets.cpu(),
                comp.unique_count.cpu(),
                rank_caches_cpu,
                total_slots=rows * topk,
                dst_slot_offset=0,
                record_bytes=rec_bytes,
                initial_buffer=sentinel,
            )
            assert torch.equal(gathered_kv.cpu().view(-1, rec_bytes), ref_dedup_slab)

            mla_view = as_compressed_mla_kv_view(gathered_kv, indexed_page_size=64)
            got_mat, got_valid = _materialize_mla_view(
                mla_view.cpu(), comp.scratch_indices.cpu()
            )
            assert torch.equal(got_valid, ref_valid)
            assert torch.equal(got_mat[got_valid], ref_mat[ref_valid])

        # 2. Contiguous 2-slot L20 carry delta + device int32/int64 dst_slot_offset & device wait flag.
        slot_cap = max_rows * topk
        base_cap = rows * topk // 2
        delta_cap = rows * topk // 2
        base_off = slot_cap
        delta_off = slot_cap + base_cap

        gi_l20_cpu = gi_cpu.clone()
        gi_l20_cpu[:, 128:] = gi_l20_cpu[:, :128].repeat(1, 3)
        gi_l20_dev = gi_l20_cpu.to(device)
        gi_l24_cpu = gi_l20_cpu.clone()
        gi_l24_cpu[2:, :32] = shared_recs + torch.randint(
            0, priv_recs, (rows - 2, 32), generator=gen, dtype=torch.int32
        )
        gi_l24_dev = gi_l24_cpu.to(device)

        base_comp = compact_dcp_physical_keys_gpu(
            gi_l20_dev,
            pt_dev,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            request_ids=req_dev,
            num_pages=num_pages,
            max_unique=base_cap,
            slot_offset=base_off,
            sort_free=False,
        )
        assert not bool(base_comp.overflow.item())
        base_off_i64 = torch.tensor([base_off], dtype=torch.int64, device=device)
        wait_on = torch.tensor([1], dtype=torch.int32, device=device)
        channel.contiguous_slab_view().fill_(0xAA)
        torch.cuda.synchronize(device)
        dist.barrier()
        slab_after_base = channel.gather_dedup(
            base_comp.unique_keys,
            base_comp.rank_offsets,
            base_comp.unique_count,
            cache_dev,
            dst_slot_offset=base_off_i64,
            wait_for_prior_consumer=wait_on,
            contiguous_slab=True,
        )
        carry_valid = (~base_comp.overflow).contiguous()
        delta_comp = compact_dcp_l20_delta_gpu(
            gi_l24_dev,
            pt_dev,
            base_comp.unique_keys,
            base_comp.unique_count,
            carry_valid,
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
        )
        assert bool(delta_comp.used_carry.item()) is True
        slab_after_delta = channel.gather_dedup(
            delta_comp.active_unique_keys,
            delta_comp.active_rank_offsets,
            delta_comp.active_unique_count,
            cache_dev,
            dst_slot_offset=delta_comp.active_dst_offset,
            wait_for_prior_consumer=True,
            contiguous_slab=True,
        )
        torch.cuda.synchronize(device)
        assert slab_after_delta.data_ptr() == slab_after_base.data_ptr()

        ref_l24_full, ref_l24_idx = kv_gather_reference(
            gi_l24_cpu,
            rank_caches_cpu,
            rank_pts_cpu,
            group_records=group_records,
            local_page_records=local_page_records,
            record_bytes=rec_bytes,
            request_ids=req_cpu,
        )
        ref_l24_mat, ref_l24_valid = _materialize_mla_view(
            as_compressed_mla_kv_view(ref_l24_full, indexed_page_size=64), ref_l24_idx
        )
        got_l24_mat, got_l24_valid = _materialize_mla_view(
            channel.mla_contiguous_slab_view(indexed_page_size=64).cpu(),
            delta_comp.scratch_indices.cpu(),
        )
        assert torch.equal(got_l24_valid, ref_l24_valid)
        assert torch.equal(got_l24_mat[got_l24_valid], ref_l24_mat[ref_l24_valid])

        # 3. CUDA graph capture & replay of sort-free compaction + gather_dedup with
        #    delayed consumer on rank 0 interleaved with eager calls.
        warmup_dcp_dedup_compact_triton(
            device,
            rows=rows,
            topk=topk,
            world_size=world_size,
            group_records=group_records,
            local_page_records=local_page_records,
            num_pages=num_pages,
            has_request_ids=True,
            sort_free=True,
        )
        gi_graph_dev = gi_cpu.clone().to(device)
        scratch_graph_dev = torch.empty((rows, topk), dtype=torch.int32, device=device)
        consumed_graph = torch.empty(
            (rows, topk, rec_bytes), dtype=torch.uint8, device=device
        )
        comm_stream = torch.cuda.Stream(device=device)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize(device)
        dist.barrier()
        with channel.capture(stream=comm_stream):
            with torch.cuda.graph(graph, stream=comm_stream):
                g_comp = compact_dcp_physical_keys_gpu(
                    gi_graph_dev,
                    pt_dev,
                    world_size=world_size,
                    group_records=group_records,
                    local_page_records=local_page_records,
                    request_ids=req_dev,
                    num_pages=num_pages,
                    scratch_indices_out=scratch_graph_dev,
                    sort_free=True,
                )
                g_kv = channel.gather_dedup(
                    g_comp.unique_keys,
                    g_comp.rank_offsets,
                    g_comp.unique_count,
                    cache_dev,
                    rows=rows,
                )
                if rank == 0:
                    torch.cuda._sleep(10_000_000)
                consumed_graph.copy_(g_kv)

        for gi_replay_cpu, expected_mat, expected_valid in (
            (gi_cpu, ref_mat, ref_valid),
            (gi_l24_cpu, ref_l24_mat, ref_l24_valid),
        ):
            gi_graph_dev.copy_(gi_replay_cpu)
            consumed_graph.zero_()
            graph.replay()
            graph_kv_snap = consumed_graph.clone()
            graph_idx_snap = scratch_graph_dev.clone()

            # Interleaved eager call immediately after graph replay.
            e_comp = compact_dcp_physical_keys_gpu(
                gi_dev,
                pt_dev,
                world_size=world_size,
                group_records=group_records,
                local_page_records=local_page_records,
                request_ids=req_dev,
                num_pages=num_pages,
                sort_free=True,
            )
            e_kv = channel.gather_dedup(
                e_comp.unique_keys,
                e_comp.rank_offsets,
                e_comp.unique_count,
                cache_dev,
                rows=rows,
            )
            e_kv_snap = e_kv.clone()
            torch.cuda.synchronize(device)

            got_g_mat, got_g_valid = _materialize_mla_view(
                as_compressed_mla_kv_view(graph_kv_snap.cpu(), indexed_page_size=64),
                graph_idx_snap.cpu(),
            )
            assert torch.equal(got_g_valid, expected_valid)
            assert torch.equal(got_g_mat[got_g_valid], expected_mat[expected_valid])

            got_e_mat, got_e_valid = _materialize_mla_view(
                as_compressed_mla_kv_view(e_kv_snap.cpu(), indexed_page_size=64),
                e_comp.scratch_indices.cpu(),
            )
            assert torch.equal(got_e_valid, ref_valid)
            assert torch.equal(got_e_mat[got_e_valid], ref_mat[ref_valid])
    finally:
        if channel is not None:
            channel.close()
        dist.destroy_process_group()


def test_pcie_dcp_kv_gather_dedup_multigpu_eager_and_graph_replay():
    """Run multi-GPU PCIeDCPKVGather.gather_dedup parity & graph replay verification."""
    world_size = min(torch.cuda.device_count(), 3)
    port = _free_port()
    mp.spawn(
        _dcp_kv_gather_dedup_gpu_worker,
        args=(world_size, port),
        nprocs=world_size,
        join=True,
    )
