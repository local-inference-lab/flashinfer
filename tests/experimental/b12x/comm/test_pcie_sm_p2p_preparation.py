"""Preparation contract and multi-GPU CUDA graph tests for SM-P2P PCIe collectives."""

from __future__ import annotations

import os
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.comm import pcie
from b12x.comm.pcie import (
    _owner_preparation as owner_prep,
    pcie_dcp_kv_gather as kv_gather_mod,
    pcie_dcp_kv_reconstruct as kv_recon_mod,
    pcie_sm_allgather as sm_ag_mod,
)
from b12x.comm.pcie.pcie_dcp_kv_gather import (
    PCIeDCPKVGather,
    kv_gather_reference,
)
from b12x.comm.pcie.pcie_dcp_kv_reconstruct import (
    PCIeDCPKVReconstruct,
    dcp_kv_reconstruct_reference,
)
from b12x.comm.pcie.pcie_sm_allgather import (
    PCIeSmP2PAllGather,
    sm_all_gather_reference,
)
from b12x.preparation import (
    CollectiveRequirement,
    DetectedDevice,
    DeviceIdentity,
    PreparationSession,
)
from b12x.preparation.types import _Prepared, require_prepared as _real_require_prepared


CPU_DEVICE_SPEC = DetectedDevice(0, DeviceIdentity("nvidia", (12, 0), 188, "SM120"))


def _cpu_require_prepared(plan, component_id, device=None):
    return _real_require_prepared(
        plan,
        component_id,
        None if device is not None and torch.device(device).type == "cpu" else device,
    )


class _RecordingSession:
    """In-process session double that materializes, primes, and installs a plan on CPU."""

    def __init__(self) -> None:
        self.requests = []
        self.coordinators = []

    def prepare(self, requests, *, coordinator=None):
        self.coordinators.append(coordinator)
        for req in requests:
            self.requests.append(req)
            plan = req.plan
            config = plan.contract.default_config(plan.query, CPU_DEVICE_SPEC.identity)
            jobs = plan._compile_jobs(config, CPU_DEVICE_SPEC)
            assert len(jobs) == 1
            assert (
                jobs[0].factory
                == "b12x.comm.pcie._owner_preparation:compile_owner_surface"
            )
            state = plan._materialize(SimpleNamespace(config=config), CPU_DEVICE_SPEC)
            call = req.prepare_call(state)
            assert call.capture_safe is True
            assert call.capture_context is not None
            with call.capture_context():
                call.run()
            plan._install(
                _Prepared(
                    state=state,
                    selection=SimpleNamespace(config=config),
                    programs=frozenset(),
                    retained=None,
                    owners=call.owners,
                    closers=(),
                    device=CPU_DEVICE_SPEC,
                )
            )


def _make_cpu_sm_allgather(rank: int = 0, world_size: int = 4, max_bytes: int = 4096):
    return PCIeSmP2PAllGather(
        rank=rank,
        world_size=world_size,
        device="cpu",
        max_bytes=max_bytes,
        signal_ptrs=[0x1000 + i * 0x1000 for i in range(world_size)],
        staging_ptrs=[0x10000 + i * 0x10000 for i in range(world_size)],
        exchange_group=SimpleNamespace(tag="pg"),
        threads=256,
        blocks=32,
    )


def _make_cpu_kv_gather(rank: int = 0, world_size: int = 3, max_rows: int = 16):
    ch = PCIeDCPKVGather(
        rank=rank,
        world_size=world_size,
        device="cpu",
        signal_ptrs=[0x1000 + i * 0x1000 for i in range(world_size)],
        staging0_ptrs=[0x10000 + i * 0x100000 for i in range(world_size)],
        staging1_ptrs=[0x80000 + i * 0x100000 for i in range(world_size)],
        max_rows=max_rows,
        topk=512,
        record_bytes=288,
        exchange_group=SimpleNamespace(tag="pg"),
        max_resident_blocks=64,
    )
    ch._scratch_views = (
        torch.zeros((max_rows, 512, 288), dtype=torch.uint8),
        torch.zeros((max_rows, 512, 288), dtype=torch.uint8),
    )
    return ch


def _make_cpu_kv_reconstruct(rank: int = 0, world_size: int = 4):
    return PCIeDCPKVReconstruct(
        rank=rank,
        world_size=world_size,
        device="cpu",
        max_shard_bytes=1 << 20,
        signal_ptrs=[0x1000 + i * 0x1000 for i in range(world_size)],
        staging_ptrs=[0x10000 + i * 0x100000 for i in range(world_size)],
        exchange_group=SimpleNamespace(tag="pg"),
        threads=256,
        blocks=32,
    )


def test_sm_allgather_preparation_lifecycle_and_validation(monkeypatch):
    ch = _make_cpu_sm_allgather(rank=1, world_size=4, max_bytes=4096)
    other = _make_cpu_sm_allgather(rank=0, world_size=4, max_bytes=4096)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2, 3])
    launcher = Mock(__b12x_programs__=())
    monkeypatch.setattr(owner_prep, "compile_owner_surface", lambda *a: launcher)
    monkeypatch.setattr(owner_prep, "load_programs", lambda x: x)
    monkeypatch.setattr(sm_ag_mod, "require_prepared", _cpu_require_prepared)

    inp = torch.zeros((4, 16), dtype=torch.int32)
    out = torch.zeros((4, 4, 16), dtype=torch.int32)

    q_top = pcie.query_from_runtime(
        ch, surface="SmP2PAllGather.all_gather_to_dst", call={"inp": inp, "out": out}
    )
    q_method = ch.query_from_runtime(inp, out=out)
    assert q_top == q_method
    assert q_top.surface == "SmP2PAllGather.all_gather_to_dst"
    assert q_top.call["shard_bytes"] == 256
    assert q_top.call["threads"] == 256
    assert q_top.call["blocks"] == 32
    assert q_top.setup["slab_bytes"] == ch.slab_bytes

    req = ch.collective(key="ag-test")
    assert req == CollectiveRequirement(key="ag-test", ranks=(0, 1, 2, 3))
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0])
    with pytest.raises(ValueError, match="process group size"):
        ch.collective(key="ag-bad-pg")
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2, 3])

    declared = pcie.plan(q_top, runtime=ch)
    mem = declared.memory_requirements()
    assert mem.scratch_nbytes == 0
    assert len(mem.persistent) == 1
    assert mem.persistent[0].required_nbytes == ch.slab_bytes
    assert mem.persistent[0].resident_nbytes == ch.slab_bytes

    session = _RecordingSession()
    prepared = ch.prepare(session, inp, out=out, name="ag-test")
    assert len(session.requests) == 1
    assert session.requests[0].collective == req
    assert launcher.call_count == 1

    with kernel_resolution_guard("prepared replay"):
        with ch.capture(plan=prepared):
            res = ch.all_gather_to_dst(inp, out=out, plan=prepared)
    assert res is out
    assert launcher.call_count == 2
    assert ch._prepared_launcher is None

    with pytest.raises(ValueError, match="cannot pass both plan and launcher"):
        ch.all_gather_to_dst(inp, out=out, plan=prepared, launcher=launcher)
    with pytest.raises(ValueError, match="different native runtime owner"):
        other.all_gather_to_dst(inp, out=out, plan=prepared)
    with pytest.raises(ValueError, match="different native runtime owner"):
        with other.capture(plan=prepared):
            pass
    wrong_inp = torch.zeros((2, 16), dtype=torch.int32)
    wrong_out = torch.zeros((4, 2, 16), dtype=torch.int32)
    with pytest.raises(ValueError, match="shard_bytes differs"):
        ch.all_gather_to_dst(wrong_inp, out=wrong_out, plan=prepared)


def test_dcp_kv_gather_preparation_lifecycle_and_validation(monkeypatch):
    ch = _make_cpu_kv_gather(rank=0, world_size=3, max_rows=16)
    other = _make_cpu_kv_gather(rank=1, world_size=3, max_rows=16)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2])
    launcher = Mock(__b12x_programs__=())
    monkeypatch.setattr(owner_prep, "compile_owner_surface", lambda *a: launcher)
    monkeypatch.setattr(owner_prep, "load_programs", lambda x: x)
    monkeypatch.setattr(kv_gather_mod, "require_prepared", _cpu_require_prepared)

    rows = 4
    global_indices = torch.zeros((rows, 512), dtype=torch.int32)
    latent_cache = torch.zeros((4, 64 * 288), dtype=torch.uint8)
    page_table = torch.zeros((1, 8), dtype=torch.int32)
    scratch_indices = torch.zeros((rows, 512), dtype=torch.int32)
    request_ids = torch.zeros((rows,), dtype=torch.int32)

    q_top = pcie.query_from_runtime(
        ch,
        surface="DcpKvGather.gather",
        call={
            "global_indices": global_indices,
            "latent_cache": latent_cache,
            "page_table": page_table,
            "group_records": 8,
            "local_page_records": 64,
            "scratch_indices": scratch_indices,
            "slot": 0,
        },
    )
    q_method = ch.query_from_runtime(
        global_indices,
        latent_cache,
        page_table,
        group_records=8,
        local_page_records=64,
        scratch_indices=scratch_indices,
        slot=0,
    )
    assert q_top == q_method
    assert q_top.surface == "DcpKvGather.gather"
    assert q_top.call["threads"] == 128
    assert q_top.call["blocks"] == 64
    assert q_top.call["has_request_ids"] is False
    assert q_top.call["write_scratch_indices"] is True
    assert ch.group is ch.exchange_group
    req = ch.collective(key="kvg")
    assert req == CollectiveRequirement(key="kvg", ranks=(0, 1, 2))

    declared = pcie.plan(q_top, runtime=ch)
    mem = declared.memory_requirements()
    assert mem.scratch_nbytes == 0
    assert len(mem.persistent) == 1
    assert mem.persistent[0].required_nbytes == ch.slab_bytes
    assert mem.persistent[0].resident_nbytes == ch.slab_bytes

    session = _RecordingSession()
    prepared = ch.prepare(
        session,
        global_indices,
        latent_cache,
        page_table,
        name="kvg",
        group_records=8,
        local_page_records=64,
        scratch_indices=scratch_indices,
        slot=0,
    )
    assert len(session.requests) == 1
    assert session.requests[0].collective == req
    assert launcher.call_count == 1

    with kernel_resolution_guard("prepared replay"):
        with ch.capture(plan=prepared):
            kv_view, idx_out = ch.gather(
                global_indices,
                latent_cache,
                page_table,
                group_records=8,
                local_page_records=64,
                scratch_indices=scratch_indices,
                slot=0,
                plan=prepared,
            )
    assert kv_view.shape == (rows, 512, 288)
    assert idx_out is scratch_indices
    assert launcher.call_count == 2
    assert not ch._prepared_launchers

    with pytest.raises(ValueError, match="cannot pass both plan and launcher"):
        ch.gather(
            global_indices,
            latent_cache,
            page_table,
            group_records=8,
            local_page_records=64,
            scratch_indices=scratch_indices,
            plan=prepared,
            launcher=launcher,
        )
    with pytest.raises(ValueError, match="different native runtime owner"):
        other.gather(
            global_indices,
            latent_cache,
            page_table,
            group_records=8,
            local_page_records=64,
            scratch_indices=scratch_indices,
            plan=prepared,
        )
    with pytest.raises(ValueError, match="request_ids presence differs"):
        ch.gather(
            global_indices,
            latent_cache,
            page_table,
            group_records=8,
            local_page_records=64,
            scratch_indices=scratch_indices,
            request_ids=request_ids,
            plan=prepared,
        )
    with pytest.raises(ValueError, match="write_scratch_indices differs"):
        ch.gather(
            global_indices,
            latent_cache,
            page_table,
            group_records=8,
            local_page_records=64,
            write_scratch_indices=False,
            plan=prepared,
        )
    with pytest.raises(ValueError, match="rows differs"):
        ch.gather(
            torch.zeros((2, 512), dtype=torch.int32),
            latent_cache,
            page_table,
            group_records=8,
            local_page_records=64,
            plan=prepared,
        )


def test_dcp_kv_reconstruct_preparation_lifecycle_and_validation(monkeypatch):
    ch = _make_cpu_kv_reconstruct(rank=2, world_size=4)
    other = _make_cpu_kv_reconstruct(rank=0, world_size=4)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: [0, 1, 2, 3])
    launcher = Mock(__b12x_programs__=())
    monkeypatch.setattr(owner_prep, "compile_owner_surface", lambda *a: launcher)
    monkeypatch.setattr(owner_prep, "load_programs", lambda x: x)
    monkeypatch.setattr(kv_recon_mod, "require_prepared", _cpu_require_prepared)

    max_sp = 4
    lp_bytes = 18432
    g_bytes = 2304
    cache = torch.zeros((6, lp_bytes), dtype=torch.uint8)
    page_table = torch.zeros((1, max_sp), dtype=torch.int32)
    dst = torch.zeros((max_sp * 4, lp_bytes), dtype=torch.uint8)
    start_sp = torch.tensor([0], dtype=torch.int32)
    end_sp = torch.tensor([2], dtype=torch.int32)

    q_top = pcie.query_from_runtime(
        ch,
        surface="DcpKvReconstruct.reconstruct",
        call={
            "cache": cache,
            "page_table": page_table,
            "dst": dst,
            "start_sp": start_sp,
            "end_sp": end_sp,
            "max_superpages": max_sp,
            "local_page_bytes": lp_bytes,
            "group_bytes": g_bytes,
            "planar_index": False,
        },
    )
    q_method = ch.query_from_runtime(
        cache,
        page_table,
        dst,
        start_sp,
        end_sp,
        max_superpages=max_sp,
        local_page_bytes=lp_bytes,
        group_bytes=g_bytes,
        planar_index=False,
    )
    assert q_top == q_method
    assert q_top.surface == "DcpKvReconstruct.reconstruct"
    assert q_top.call["bounds_i64"] is False
    assert q_top.call["planar_index"] is False
    req = ch.collective(key="recon")
    assert req == CollectiveRequirement(key="recon", ranks=(0, 1, 2, 3))

    declared = pcie.plan(q_top, runtime=ch)
    mem = declared.memory_requirements()
    assert mem.scratch_nbytes == 0
    assert len(mem.persistent) == 1
    assert mem.persistent[0].required_nbytes == ch.slab_bytes
    assert mem.persistent[0].resident_nbytes == ch.slab_bytes

    session = _RecordingSession()
    prepared = ch.prepare(
        session,
        cache,
        page_table,
        dst,
        start_sp,
        end_sp,
        name="recon",
        max_superpages=max_sp,
        local_page_bytes=lp_bytes,
        group_bytes=g_bytes,
        planar_index=False,
    )
    assert len(session.requests) == 1
    assert session.requests[0].collective == req
    assert launcher.call_count == 1

    with kernel_resolution_guard("prepared replay"):
        with ch.capture(plan=prepared):
            res = ch.reconstruct(
                cache,
                page_table,
                dst,
                start_sp,
                end_sp,
                max_superpages=max_sp,
                local_page_bytes=lp_bytes,
                group_bytes=g_bytes,
                planar_index=False,
                plan=prepared,
            )
    assert res is dst
    assert launcher.call_count == 2
    assert not ch._prepared_launchers

    with pytest.raises(ValueError, match="cannot pass both plan and launcher"):
        ch.reconstruct(
            cache,
            page_table,
            dst,
            start_sp,
            end_sp,
            max_superpages=max_sp,
            local_page_bytes=lp_bytes,
            group_bytes=g_bytes,
            plan=prepared,
            launcher=launcher,
        )
    with pytest.raises(ValueError, match="different native runtime owner"):
        other.reconstruct(
            cache,
            page_table,
            dst,
            start_sp,
            end_sp,
            max_superpages=max_sp,
            local_page_bytes=lp_bytes,
            group_bytes=g_bytes,
            plan=prepared,
        )
    with pytest.raises(ValueError, match="bounds dtype differs"):
        ch.reconstruct(
            cache,
            page_table,
            dst,
            start_sp.to(torch.int64),
            end_sp.to(torch.int64),
            max_superpages=max_sp,
            local_page_bytes=lp_bytes,
            group_bytes=g_bytes,
            plan=prepared,
        )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gpu_worker(rank: int, world_size: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    group = dist.group.WORLD
    ranks = tuple(range(world_size))

    def barrier(key, req_ranks):
        assert tuple(req_ranks) == ranks
        with torch.cuda.device(device):
            dist.barrier(group=group, device_ids=[rank])

    session = PreparationSession(
        device=device,
        autotune=False,
        compile_workers=1,
        collective_barrier=barrier,
    )
    coordinator = lambda state: (
        state.ready_collectives[0].key if state.ready_collectives else None
    )

    sm_ag = PCIeSmP2PAllGather.from_exchange_group(
        exchange_group=group,
        device=device,
        max_bytes=world_size * 4096,
    )
    kv_g = PCIeDCPKVGather.from_exchange_group(
        exchange_group=group,
        device=device,
        max_rows=8,
        topk=512,
        record_bytes=288,
    )
    kv_r = PCIeDCPKVReconstruct.from_exchange_group(
        exchange_group=group,
        device=device,
        max_shard_bytes=1 << 20,
    )
    try:
        # 1. Prepare SmP2PAllGather
        ag_src = torch.full((4, 32), rank + 1, dtype=torch.int32, device=device)
        ag_out = torch.zeros((world_size, 4, 32), dtype=torch.int32, device=device)
        ag_plan = sm_ag.prepare(
            session, ag_src, out=ag_out, name="sm-ag", coordinator=coordinator
        )

        # 2. Prepare PCIeDCPKVGather (generate deterministic CPU inputs so reference matches GPU exactly)
        rows = 4
        all_caches_cpu = []
        for r in range(world_size):
            gen = torch.Generator(device="cpu").manual_seed(200 + r)
            all_caches_cpu.append(
                torch.randint(0, 256, (4, 64 * 288), dtype=torch.uint8, generator=gen)
            )
        all_pts_cpu = [
            torch.tensor([[0, 1, 2, 3]], dtype=torch.int32) for _ in range(world_size)
        ]
        gen_idx = torch.Generator(device="cpu").manual_seed(101)
        g_idx_cpu = torch.randint(
            0, 128, (rows, 512), dtype=torch.int32, generator=gen_idx
        )
        g_idx = g_idx_cpu.to(device)
        latent_cache = all_caches_cpu[rank].to(device)
        page_table = all_pts_cpu[rank].to(device)
        scratch_idx = torch.empty((rows, 512), dtype=torch.int32, device=device)
        kvg_plan = kv_g.prepare(
            session,
            g_idx,
            latent_cache,
            page_table,
            name="kv-gather",
            group_records=8,
            local_page_records=64,
            scratch_indices=scratch_idx,
            slot=0,
            coordinator=coordinator,
        )

        # 3. Prepare PCIeDCPKVReconstruct
        max_sp = 4
        lp_bytes = 64 * 288
        g_bytes = 8 * 288
        recon_dst = torch.zeros(
            (max_sp * world_size, lp_bytes), dtype=torch.uint8, device=device
        )
        start_sp = torch.tensor([0], dtype=torch.int32, device=device)
        end_sp = torch.tensor([3], dtype=torch.int32, device=device)
        kvr_plan = kv_r.prepare(
            session,
            latent_cache,
            page_table,
            recon_dst,
            start_sp,
            end_sp,
            name="kv-recon",
            max_superpages=max_sp,
            local_page_bytes=lp_bytes,
            group_bytes=g_bytes,
            planar_index=False,
            coordinator=coordinator,
        )

        session.freeze()

        # Verify no ad-hoc prepare_kernel was invoked.
        assert sm_ag._prepared_launcher is None
        assert not kv_g._prepared_launchers
        assert not kv_r._prepared_launchers

        # Capture and replay all three prepared SM-P2P collectives inside CUDA graphs.
        ag_graph = torch.cuda.CUDAGraph()
        kvg_graph = torch.cuda.CUDAGraph()
        kvr_graph = torch.cuda.CUDAGraph()
        kvg_copy = torch.empty((rows, 512, 288), dtype=torch.uint8, device=device)

        dist.barrier(group=group, device_ids=[rank])
        with session.capture():
            with sm_ag.capture(plan=ag_plan), torch.cuda.graph(ag_graph):
                sm_ag.all_gather_to_dst(ag_src, out=ag_out, plan=ag_plan)
            with kv_g.capture(plan=kvg_plan), torch.cuda.graph(kvg_graph):
                gathered, _ = kv_g.gather(
                    g_idx,
                    latent_cache,
                    page_table,
                    group_records=8,
                    local_page_records=64,
                    scratch_indices=scratch_idx,
                    slot=0,
                    plan=kvg_plan,
                )
                kvg_copy.copy_(gathered)
            with kv_r.capture(plan=kvr_plan), torch.cuda.graph(kvr_graph):
                kv_r.reconstruct(
                    latent_cache,
                    page_table,
                    recon_dst,
                    start_sp,
                    end_sp,
                    max_superpages=max_sp,
                    local_page_bytes=lp_bytes,
                    group_bytes=g_bytes,
                    planar_index=False,
                    plan=kvr_plan,
                )

        # Replay SmP2PAllGather with fresh payload and compare to reference.
        ag_src.fill_(100 + rank)
        ag_out.zero_()
        ag_graph.replay()
        torch.cuda.synchronize(device)
        expected_ag = sm_all_gather_reference(
            [
                torch.full((4, 32), 100 + r, dtype=torch.int32, device=device)
                for r in range(world_size)
            ]
        )
        assert torch.equal(ag_out, expected_ag)

        # Replay PCIeDCPKVGather and compare bit-exactly to reference.
        kvg_copy.zero_()
        scratch_idx.fill_(-9)
        kvg_graph.replay()
        torch.cuda.synchronize(device)
        ref_kvg, ref_sidx = kv_gather_reference(
            g_idx_cpu,
            all_caches_cpu,
            all_pts_cpu,
            group_records=8,
            local_page_records=64,
        )
        assert torch.equal(kvg_copy.cpu(), ref_kvg)
        assert torch.equal(scratch_idx.cpu(), ref_sidx)

        # Replay PCIeDCPKVReconstruct with updated dynamic bounds and compare bit-exactly.
        recon_dst.zero_()
        start_sp.fill_(1)
        end_sp.fill_(3)
        kvr_graph.replay()
        torch.cuda.synchronize(device)
        ref_recon = dcp_kv_reconstruct_reference(
            all_caches_cpu,
            all_pts_cpu,
            start_sp=1,
            end_sp=3,
            max_superpages=max_sp,
            local_page_bytes=lp_bytes,
            group_bytes=g_bytes,
            planar_index=False,
        ).reshape(max_sp * world_size, lp_bytes)
        assert torch.equal(recon_dst.cpu(), ref_recon)
    finally:
        kv_r.close()
        kv_g.close()
        sm_ag.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.getenv("B12X_RUN_PCIE_SM_P2P_PREP_GPU_TEST") != "1"
    or torch.cuda.device_count() < 2,
    reason="set B12X_RUN_PCIE_SM_P2P_PREP_GPU_TEST=1 on >= 2 CUDA GPUs",
)
def test_sm_p2p_collectives_preparation_session_cuda_graph_gpu():
    port = _free_port()
    mp.spawn(_gpu_worker, args=(2, port), nprocs=2, join=True)
