"""TP=3 live GPU verification for Wave 31.5 clean-port PCIe collective features."""

from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 3,
    reason="requires at least 3 CUDA GPUs for TP=3 Wave 31.5 collective verification",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _drive(session, requests):
    job = session.begin(requests)
    allowed = {}
    state = None
    try:
        while True:
            error = None
            try:
                if state is None or not state.done:
                    state = job.advance(**allowed)
            except Exception as failure:
                error = str(failure)
            values = [None] * dist.get_world_size()
            dist.all_gather_object(values, (error, state))
            if any(value[0] is not None for value in values):
                raise RuntimeError(str([value[0] for value in values]))
            states = [value[1] for value in values]
            if all(item.done for item in states):
                return job.result()
            allowed = {}
            if all(item.ready_collective_tuning is not None for item in states):
                allowed = {
                    "collective_tuning": tuple(
                        item.ready_collective_tuning for item in states
                    )
                }
            elif all(item.ready_collectives for item in states):
                pending = tuple(item.ready_collectives[0] for item in states)
                assert all(item == pending[0] for item in pending)
                allowed = {"collective_key": pending[0].key}
    except BaseException:
        job.close()
        raise


def _tp3_wave315_worker(rank: int, world_size: int, port: int) -> None:
    from b12x.comm.pcie import _dma_preparation as dma_prep
    from b12x.comm.pcie import _oneshot_preparation as os_prep
    from b12x.comm.pcie import _twoshot_preparation as ts_prep
    from b12x.comm.pcie._dma_kernels import supports_stream_mem_ops
    from b12x.comm.pcie._twoshot_bf16_cute import get_twoshot_bf16_allreduce_launcher
    from b12x.comm.pcie.pcie_dma import (
        PCIeDmaAllReduce,
        supports_segmented_all_gather,
    )
    from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce
    from b12x.comm.pcie.pcie_twoshot_bf16 import PCIeTwoShotBF16
    from b12x.preparation import (
        CollectiveRequirement,
        PreparationSession,
        PreparedCall,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # 1. DmaAllReduce(all_reduce_capable=False) skips AR PeerStorage + supports TP=3 1-hop AG/RS.
        assert supports_segmented_all_gather()
        assert isinstance(supports_stream_mem_ops(rank), bool)

        dma = PCIeDmaAllReduce(
            exchange_group=dist.group.WORLD,
            device=device,
            max_bytes=24 << 20,
            all_reduce_capable=False,
        )
        try:
            assert dma.all_reduce_capable is False
            assert dma._use_ag_1hop is None
            assert dma._use_rs_1hop is None
            assert dma._resolve_ag_1hop((256, 256, 256)) is (world_size == 3)
            assert dma._resolve_rs_1hop() is (world_size == 3)
            assert dma._use_ag_phase_lock is None
            assert dma.half_slot_all_reduce is True
            assert dma._use_sym_ag_fast == 1
            assert dma._scratch_slots == world_size - 1
            assert (
                dma.should_allreduce(
                    torch.empty(
                        (world_size * 16, 128), dtype=torch.bfloat16, device=device
                    )
                )
                is True
            )

            # Prepare DMA plans for AG, RS, and segmented/scratch AG.
            shard_rows, cols = 64, 512
            ag_inp = torch.empty(
                (shard_rows, cols), dtype=torch.bfloat16, device=device
            )
            ag_out = torch.empty(
                (world_size, shard_rows, cols), dtype=torch.bfloat16, device=device
            )
            rs_inp = torch.empty(
                (world_size * shard_rows, cols), dtype=torch.bfloat16, device=device
            )
            rs_out = torch.empty(
                (shard_rows, cols), dtype=torch.bfloat16, device=device
            )

            with PreparationSession(device=device, autotune=False) as session:
                dma_plan = dma_prep.plan(
                    dma_prep.query_from_metadata(
                        dma,
                        shape=(world_size * shard_rows, cols),
                        dtype=torch.bfloat16,
                    ),
                    runtime=dma,
                )
                _drive(
                    session,
                    (
                        dma_plan.request(
                            name="dma-tp3",
                            collective=CollectiveRequirement(
                                key="dma-tp3", ranks=(0, 1, 2)
                            ),
                            prepare_call=lambda st: PreparedCall(
                                run=lambda: st.run_all_gather(ag_inp, out=ag_out),
                                output=ag_out,
                            ),
                        ),
                    ),
                )
                ag_plan = dma_plan
                rs_plan = dma_plan

                # 1a. TP=3 1-hop all_gather + all_gather_to_dst (zero-SM copy).
                gen = torch.Generator(device=device).manual_seed(100 + rank)
                ag_inp.copy_(
                    torch.randn((shard_rows, cols), generator=gen, device=device).to(
                        torch.bfloat16
                    )
                )
                ref_shards = [None] * world_size
                dist.all_gather_object(ref_shards, ag_inp.cpu())
                ref_ag = torch.stack(ref_shards, dim=0).to(device)

                ag_out.zero_()
                dma.all_gather(ag_inp, plan=ag_plan, out=ag_out)
                torch.cuda.synchronize(device)
                assert torch.equal(ag_out, ref_ag)

                ag_out.zero_()
                dma.all_gather_to_dst(ag_inp, plan=ag_plan, out=ag_out)
                torch.cuda.synchronize(device)
                assert torch.equal(ag_out, ref_ag)

                # 1b. Zero-copy all_gather_to_scratch + release_all_gather_scratch.
                with dma.all_gather_scratch_views(ag_inp, plan=ag_plan) as views:
                    assert len(views) == world_size
                    assert views[rank].data_ptr() == ag_inp.data_ptr()
                    torch.cuda.synchronize(device)
                    for r in range(world_size):
                        assert torch.equal(views[r], ref_ag[r])

                # 1c. Segmented zero-copy all_gather_segments_to_scratch with variable active bytes.
                seg0 = ag_inp[:24].contiguous()
                seg1 = ag_inp[24:48].contiguous()
                active_rows = (48, 32, 48)
                active_bytes = tuple(
                    r_rows * cols * ag_inp.element_size() for r_rows in active_rows
                )
                my_rows = active_rows[rank]
                local_segs = (seg0, seg1[: max(0, my_rows - 24)].contiguous())
                views = dma.all_gather_segments_to_scratch(
                    local_segs,
                    shard_shape=(shard_rows, cols),
                    dtype=torch.bfloat16,
                    plan=ag_plan,
                    shard_bytes_per_rank=active_bytes,
                    local_view=ag_inp,
                )
                torch.cuda.synchronize(device)
                for r in range(world_size):
                    assert torch.equal(
                        views[r][: active_rows[r]], ref_ag[r][: active_rows[r]]
                    )
                dma.release_all_gather_scratch(plan=ag_plan)
                torch.cuda.synchronize(device)

                # 1d. TP=3 1-hop reduce_scatter (fused dma_add3) full + piece_slice=(0,2)/(1,2).
                gen_rs = torch.Generator(device=device).manual_seed(200 + rank)
                rs_inp.copy_(
                    (
                        torch.randn(
                            (world_size * shard_rows, cols),
                            generator=gen_rs,
                            device=device,
                        )
                        * 0.25
                    ).to(torch.bfloat16)
                )
                all_rs = [None] * world_size
                dist.all_gather_object(all_rs, rs_inp.cpu().float())
                ref_rs = (
                    sum(all_rs)[rank * shard_rows : (rank + 1) * shard_rows]
                    .to(torch.bfloat16)
                    .to(device)
                )

                rs_out.zero_()
                dma.reduce_scatter(rs_inp, plan=rs_plan, out=rs_out)
                torch.cuda.synchronize(device)
                torch.testing.assert_close(rs_out, ref_rs, atol=2e-2, rtol=2e-2)

                rs_sliced = torch.zeros_like(rs_out)
                dma.reduce_scatter(
                    rs_inp, plan=rs_plan, out=rs_sliced, piece_slice=(0, 2)
                )
                dma.reduce_scatter(
                    rs_inp, plan=rs_plan, out=rs_sliced, piece_slice=(1, 2)
                )
                torch.cuda.synchronize(device)
                torch.testing.assert_close(rs_sliced, ref_rs, atol=2e-2, rtol=2e-2)
        finally:
            dma.close()

        # 2. PCIeTwoShotBF16 lazy=True + twoshot_pull & twoshot_push parity on TP=3.
        ts_rows, ts_cols = 128, 512
        ts = PCIeTwoShotBF16.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_rows=ts_rows,
            row_elems=ts_cols,
            lazy=True,
        )
        try:
            assert ts._allocated is False
            ts_inp = (
                torch.randn(
                    (ts_rows, ts_cols),
                    generator=torch.Generator(device=device).manual_seed(300 + rank),
                    device=device,
                )
                * 0.25
            ).to(torch.bfloat16)
            ts_out = torch.empty_like(ts_inp)
            all_ts = [None] * world_size
            dist.all_gather_object(all_ts, ts_inp.cpu().float())
            ref_ts = sum(all_ts).to(torch.bfloat16).to(device)

            with PreparationSession(device=device, autotune=False) as session:
                pull_plan = ts_prep.plan(
                    ts_prep.query_from_runtime(
                        ts,
                        surface="PCIeTwoShotBF16.all_reduce",
                        call={
                            "inp": ts_inp,
                            "out": ts_out,
                            "transport": "pull",
                            "threads": 256,
                            "block_limit": 16,
                        },
                    ),
                    runtime=ts,
                )
                push_plan = ts_prep.plan(
                    ts_prep.query_from_runtime(
                        ts,
                        surface="PCIeTwoShotBF16.all_reduce",
                        call={
                            "inp": ts_inp,
                            "out": ts_out,
                            "transport": "push",
                            "threads": 256,
                            "block_limit": 16,
                        },
                    ),
                    runtime=ts,
                )
                _drive(
                    session,
                    (
                        pull_plan.request(
                            name="ts-pull",
                            collective=CollectiveRequirement(
                                key="ts-pull", ranks=(0, 1, 2)
                            ),
                            prepare_call=lambda st: ts_prep.prepared_call(
                                st, payload=ts_inp, out=ts_out
                            ),
                        ),
                        push_plan.request(
                            name="ts-push",
                            collective=CollectiveRequirement(
                                key="ts-push", ranks=(0, 1, 2)
                            ),
                            prepare_call=lambda st: ts_prep.prepared_call(
                                st, payload=ts_inp, out=ts_out
                            ),
                        ),
                    ),
                )
                assert ts._allocated is True
                ts_out.zero_()
                ts.all_reduce(
                    ts_inp,
                    out=ts_out,
                    plan=pull_plan,
                    threads=256,
                    block_limit=16,
                )
                torch.cuda.synchronize(device)
                torch.testing.assert_close(ts_out, ref_ts, atol=2e-2, rtol=2e-2)

                ts_out.zero_()
                ts.all_reduce(
                    ts_inp,
                    out=ts_out,
                    plan=push_plan,
                    threads=256,
                    block_limit=16,
                )
                torch.cuda.synchronize(device)
                torch.testing.assert_close(ts_out, ref_ts, atol=2e-2, rtol=2e-2)

                # Verify skip_rank=2 pull specialization directly on live TP=3 GPUs.
                skip_launcher = get_twoshot_bf16_allreduce_launcher(
                    world_size,
                    rank,
                    False,
                    0,
                    256,
                    ts_cols,
                    rank,
                    skip_rank=2,
                )
                skip_rows = ts_rows // 2
                skip_inp = ts_inp[:skip_rows].contiguous()
                skip_out = torch.zeros_like(skip_inp)
                total_packs = skip_inp.numel() // 8
                active_reducers = world_size - 1
                shard_packs = (total_packs + active_reducers - 1) // active_reducers
                assert shard_packs <= ts._pack_stride
                slot = ts._slot % 2
                ts._slot += 1
                skip_launcher(
                    skip_inp.data_ptr(),
                    ts._staging_ptrs[slot],
                    ts._signal_ptrs,
                    skip_out.data_ptr(),
                    rank,
                    ts._reduced_offset,
                    ts._slot_bytes,
                    shard_packs,
                    total_packs,
                    16,
                )
                torch.cuda.synchronize(device)
                torch.testing.assert_close(
                    skip_out, ref_ts[:skip_rows], atol=2e-2, rtol=2e-2
                )
            ts.release_storage()
            assert ts._allocated is False
        finally:
            ts.close()

        # 3. PCIeOneshotAllReduce trimmed live_rows parity on TP=3.
        max_rows, os_cols = 64, 512
        os_rt = PCIeOneshotAllReduce.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_size=max_rows * os_cols * 2,
        )
        try:
            os_inp = (
                torch.randn(
                    (max_rows, os_cols),
                    generator=torch.Generator(device=device).manual_seed(400 + rank),
                    device=device,
                )
                * 0.25
            ).to(torch.bfloat16)
            os_out = torch.full_like(os_inp, 7.5)
            live_rows = torch.tensor([4], dtype=torch.int32, device=device)

            all_os = [None] * world_size
            dist.all_gather_object(all_os, os_inp.cpu().float())
            ref_os = sum(all_os).to(torch.bfloat16).to(device)

            with PreparationSession(device=device, autotune=False) as session:
                os_query = os_prep.query_from_runtime(
                    os_rt,
                    surface="OneshotAllReduce.all_reduce",
                    call={"inp": os_inp, "out": os_out, "has_live_rows": True},
                )
                os_plan = os_prep.plan(os_query, runtime=os_rt)

                def _prep_trimmed(st):
                    st.bind_input(os_inp)
                    return PreparedCall(
                        run=lambda: st.run_plain(os_inp, os_out, live_rows=live_rows),
                        output=os_out,
                    )

                _drive(
                    session,
                    (
                        os_plan.request(
                            name="os-trimmed",
                            collective=CollectiveRequirement(
                                key="os-trimmed", ranks=(0, 1, 2)
                            ),
                            prepare_call=_prep_trimmed,
                        ),
                    ),
                )
                os_out.fill_(7.5)
                os_rt.all_reduce(os_inp, out=os_out, live_rows=live_rows, plan=os_plan)
                torch.cuda.synchronize(device)
                torch.testing.assert_close(os_out[:4], ref_os[:4], atol=2e-2, rtol=2e-2)
                assert torch.equal(os_out[4:], torch.full_like(os_out[4:], 7.5))
        finally:
            os_rt.close()

        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_pcie_tp3_wave315_clean_port_gpu() -> None:
    mp.spawn(
        _tp3_wave315_worker,
        args=(3, _free_port()),
        nprocs=3,
        join=True,
    )
