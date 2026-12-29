"""Opt-in multi-GPU SM12x functional & CUDAGraph parity tests for PCIeDCPKVReconstruct."""

from __future__ import annotations

from datetime import timedelta
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cuda.bindings import runtime as cudart

from b12x.comm import pcie
from b12x.comm.pcie.pcie_dcp_kv_reconstruct import (
    PCIeDCPKVReconstruct,
    dcp_kv_reconstruct_reference,
)

from ..conftest import require_b12x


pytestmark = pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_DCP_KV_RECONSTRUCT_TEST") != "1",
    reason="set B12X_RUN_PCIE_DCP_KV_RECONSTRUCT_TEST=1 to run multi-GPU SM12x tests",
)


def _cuda_graph_node_counts(graph: torch.cuda.CUDAGraph) -> tuple[int, int]:
    """Return ``(kernel_nodes, memcpy_nodes)`` for a retained CUDA graph."""
    raw_graph = graph.raw_cuda_graph()
    err, _, num_nodes = cudart.cudaGraphGetNodes(raw_graph)
    assert err == cudart.cudaError_t.cudaSuccess
    err, nodes, ret_nodes = cudart.cudaGraphGetNodes(raw_graph, num_nodes)
    assert err == cudart.cudaError_t.cudaSuccess
    assert ret_nodes == num_nodes
    kernel_type = cudart.cudaGraphNodeType.cudaGraphNodeTypeKernel
    memcpy_type = cudart.cudaGraphNodeType.cudaGraphNodeTypeMemcpy
    kernel_count = 0
    memcpy_count = 0
    for node in nodes[:num_nodes]:
        err, ntype = cudart.cudaGraphNodeGetType(node)
        assert err == cudart.cudaError_t.cudaSuccess
        kernel_count += ntype == kernel_type
        memcpy_count += ntype == memcpy_type
    return kernel_count, memcpy_count


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _dcp_kv_reconstruct_multigpu_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    channel = None
    try:
        # Use a compact shard holding 3 AoS KV superpages (55,296 B) to exercise multi-chunk loops.
        kv_lp = 64 * 288
        kv_gb = 8 * 288
        idx_lp = 64 * 68
        idx_gb = 8 * 68
        max_sp = 10
        num_pages = 16
        channel = PCIeDCPKVReconstruct.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_shard_bytes=3 * kv_lp,
            block_limit=32,
        )
        for bounds_i64 in (False, True):
            for planar in (False, True, 2):
                channel.prepare_kernel(bounds_i64=bounds_i64, planar_index=planar)

        # Deterministic per-rank data so every rank can compute the exact reference locally.
        for planar, lp, gb in (
            (False, kv_lp, kv_gb),
            (True, idx_lp, idx_gb),
            (2, 64 * 132, 132),
        ):
            rank_caches_cpu = []
            rank_pts_cpu = []
            for r in range(world_size):
                gen = torch.Generator().manual_seed(
                    7000 + r * 31 + (100 if planar else 0)
                )
                rank_caches_cpu.append(
                    torch.randint(
                        0, 256, (num_pages, lp), dtype=torch.uint8, generator=gen
                    )
                )
                perm = torch.randperm(num_pages, dtype=torch.int32, generator=gen)[
                    :max_sp
                ]
                perm[3] = -1
                rank_pts_cpu.append(perm.unsqueeze(0).contiguous())

            cache_dev = rank_caches_cpu[rank].to(device)
            pt_dev = rank_pts_cpu[rank].to(device)
            sentinel_cpu = torch.full(
                (max_sp * world_size * lp,), 0xA5, dtype=torch.uint8
            )

            for bounds_dtype in (torch.int32, torch.int64):
                # Eager parity across empty, single-chunk, multi-chunk, offset, and clamped windows.
                for s_val, e_val in ((0, 0), (0, 2), (0, 8), (4, 9), (-2, max_sp + 3)):
                    for blk in (None, 16):
                        dst_dev = sentinel_cpu.to(device)
                        s_dev = torch.tensor([s_val], dtype=bounds_dtype, device=device)
                        e_dev = torch.tensor([e_val], dtype=bounds_dtype, device=device)
                        channel.reconstruct(
                            cache_dev,
                            pt_dev,
                            dst_dev,
                            s_dev,
                            e_dev,
                            max_superpages=max_sp,
                            local_page_bytes=lp,
                            group_bytes=gb,
                            planar_index=planar,
                            blocks=blk,
                        )
                        torch.cuda.synchronize(device)
                        expected = dcp_kv_reconstruct_reference(
                            rank_caches_cpu,
                            rank_pts_cpu,
                            start_sp=s_val,
                            end_sp=e_val,
                            max_superpages=max_sp,
                            local_page_bytes=lp,
                            group_bytes=gb,
                            initial_dst=sentinel_cpu,
                            planar_index=planar,
                        ).reshape(-1)
                        assert torch.equal(dst_dev.cpu(), expected)

                # Dedicated-stream CUDA graph capture + dynamic bounds replay parity + zero memcpy nodes.
                comm_stream = torch.cuda.Stream(device=device)
                g_dst = sentinel_cpu.to(device)
                g_s = torch.tensor([0], dtype=bounds_dtype, device=device)
                g_e = torch.tensor([5], dtype=bounds_dtype, device=device)
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with channel.capture(stream=comm_stream):
                    with torch.cuda.graph(graph, stream=comm_stream):
                        channel.reconstruct(
                            cache_dev,
                            pt_dev,
                            g_dst,
                            g_s,
                            g_e,
                            max_superpages=max_sp,
                            local_page_bytes=lp,
                            group_bytes=gb,
                            planar_index=planar,
                        )
                kernel_nodes, memcpy_nodes = _cuda_graph_node_counts(graph)
                assert memcpy_nodes == 0
                assert kernel_nodes == 1

                for s_val, e_val in ((0, 0), (0, 7), (2, 10)):
                    g_dst.fill_(0xA5)
                    g_s.fill_(s_val)
                    g_e.fill_(e_val)
                    graph.replay()
                    torch.cuda.synchronize(device)
                    expected = dcp_kv_reconstruct_reference(
                        rank_caches_cpu,
                        rank_pts_cpu,
                        start_sp=s_val,
                        end_sp=e_val,
                        max_superpages=max_sp,
                        local_page_bytes=lp,
                        group_bytes=gb,
                        initial_dst=sentinel_cpu,
                        planar_index=planar,
                    ).reshape(-1)
                    assert torch.equal(g_dst.cpu(), expected)
                graph.reset()
    finally:
        if channel is not None:
            channel.close()
        dist.destroy_process_group()


def test_dcp_kv_reconstruct_multigpu_aos_planar_and_cuda_graph():
    """Multi-GPU SM12x AoS + MXFP4 planar SoA + int32/int64 CUDAGraph parity test."""
    require_b12x()
    if not pcie.is_supported():
        pytest.skip("SM12x PCIe collectives are not supported on this device")
    if torch.cuda.device_count() < 2:
        pytest.skip("requires >= 2 CUDA GPUs for multi-GPU PCIeDCPKVReconstruct")

    world_size = min(torch.cuda.device_count(), 3)
    port = _free_port()
    mp.spawn(
        _dcp_kv_reconstruct_multigpu_worker,
        args=(world_size, port),
        nprocs=world_size,
        join=True,
    )
