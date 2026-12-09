"""Multi-GPU TP=3 verification for PCIeDCPA2A (pull/push) and PCIeTwoShotBF16."""

from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 3,
    reason="requires at least 3 CUDA GPUs for TP=3 collective verification",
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


def _prepare_dcp_plan(session, channel, operation, call, tag, *, extra_call=None):
    from b12x.comm.pcie import _dcp_preparation as dcp_prep
    from b12x.preparation import CollectiveRequirement, PreparedCall

    query_call = dict(call)
    if extra_call:
        query_call.update(extra_call)
    query = dcp_prep.query_from_runtime(
        channel,
        surface=f"DcpAllToAll.{operation}",
        call=query_call,
    )
    plan = dcp_prep.plan(query, runtime=channel)
    name = f"{operation}-{tag}"
    _drive(
        session,
        (
            plan.request(
                name=name,
                collective=CollectiveRequirement(
                    key=name,
                    ranks=tuple(range(channel.world_size)),
                ),
                prepare_call=lambda state, call=call: PreparedCall(
                    run=lambda: state.run(**call), output=call["out"]
                ),
            ),
        ),
    )
    return plan


def _tp3_worker(rank: int, world_size: int, port: int) -> None:
    from b12x.comm.pcie import _twoshot_preparation as ts_prep
    from b12x.comm.pcie._oneshot_preparation import _prepare_plain_call
    from b12x.comm.pcie.pcie_allreduce import PCIeAllReduce
    from b12x.comm.pcie.pcie_dcp_a2a import PCIeDCPA2A, lse_reduce_scatter_reference
    from b12x.preparation import (
        CollectiveRequirement,
        PreparationSession,
        autotune_effort,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # 1. PCIeDCPA2A at TP=3: lse_reduce_scatter + all_gather_heads (pull & push + graph).
        total_heads = 24
        head_dim = 512
        max_batch = 64
        local_heads = total_heads // world_size

        dcp = PCIeDCPA2A.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_batch_size=max_batch,
            total_heads=total_heads,
            head_dim=head_dim,
            query_head_dim=head_dim,
        )
        session = PreparationSession(device=device)
        try:
            lse_call = dict(
                partial_output=torch.zeros(
                    max_batch,
                    total_heads,
                    head_dim,
                    dtype=torch.bfloat16,
                    device=device,
                ),
                partial_lse=torch.zeros(
                    max_batch, total_heads, dtype=torch.float32, device=device
                ),
                out=torch.empty(
                    max_batch,
                    local_heads,
                    head_dim,
                    dtype=torch.bfloat16,
                    device=device,
                ),
            )
            lse_plan = _prepare_dcp_plan(
                session, dcp, "lse_reduce_scatter", lse_call, "lse"
            )

            for batch in (1, 16, 48, 64):
                for natural_log in (False, True):
                    all_out = []
                    all_lse = []
                    for r in range(world_size):
                        g = torch.Generator(device="cpu").manual_seed(
                            1000 + batch * 10 + r
                        )
                        all_out.append(
                            torch.randn(
                                batch,
                                total_heads,
                                head_dim,
                                generator=g,
                                dtype=torch.float32,
                            ).to(device=device, dtype=torch.bfloat16)
                        )
                        all_lse.append(
                            torch.randn(
                                batch, total_heads, generator=g, dtype=torch.float32
                            ).to(device=device)
                        )
                    out = torch.empty(
                        batch,
                        local_heads,
                        head_dim,
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    dcp.lse_reduce_scatter(
                        all_out[rank],
                        all_lse[rank],
                        out=out,
                        is_lse_base_on_e=natural_log,
                        plan=lse_plan,
                    )
                    torch.cuda.synchronize()
                    ref = lse_reduce_scatter_reference(
                        torch.stack(all_out, dim=0),
                        torch.stack(all_lse, dim=0),
                        rank,
                        is_lse_base_on_e=natural_log,
                    )
                    assert (out.float() - ref.float()).abs().max().item() <= 2e-2

            # Toggle pull ("1") and default staggered push ("0") within the same
            # PreparationSession to exercise compile_dcp_surface context_key and capture pinning.
            for mode in ("1", "0"):
                os.environ["B12X_PCIE_DCP_GATHER_PULL"] = mode
                gather_call = dict(
                    local_input=torch.zeros(
                        max_batch,
                        local_heads,
                        head_dim,
                        dtype=torch.bfloat16,
                        device=device,
                    ),
                    out=torch.empty(
                        max_batch,
                        total_heads,
                        head_dim,
                        dtype=torch.bfloat16,
                        device=device,
                    ),
                )
                gather_plan = _prepare_dcp_plan(
                    session,
                    dcp,
                    "all_gather_heads",
                    gather_call,
                    f"mode-{mode}",
                    extra_call={"threads": 256},
                )
                # Flip env after preparation to prove capture checks pinned query metadata.
                os.environ["B12X_PCIE_DCP_GATHER_PULL"] = "0" if mode == "1" else "1"
                for batch in (1, 2, 16, 48, 64):
                    all_q = [
                        torch.randn(
                            batch,
                            local_heads,
                            head_dim,
                            generator=torch.Generator(device="cpu").manual_seed(
                                2000 + batch * 10 + r
                            ),
                            dtype=torch.float32,
                        ).to(device=device, dtype=torch.bfloat16)
                        for r in range(world_size)
                    ]
                    out = torch.empty(
                        batch,
                        total_heads,
                        head_dim,
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    dcp.all_gather_heads(all_q[rank], out=out, plan=gather_plan)
                    torch.cuda.synchronize()
                    assert torch.equal(out, torch.cat(all_q, dim=1))

                batch = 32
                all_q = [
                    torch.randn(
                        batch,
                        local_heads,
                        head_dim,
                        generator=torch.Generator(device="cpu").manual_seed(3000 + r),
                        dtype=torch.float32,
                    ).to(device=device, dtype=torch.bfloat16)
                    for r in range(world_size)
                ]
                local_q = all_q[rank].clone()
                out = torch.empty(
                    batch, total_heads, head_dim, device=device, dtype=torch.bfloat16
                )
                dcp.all_gather_heads(local_q, out=out, plan=gather_plan)
                torch.cuda.synchronize()
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    dcp.all_gather_heads(local_q, out=out, plan=gather_plan)
                for step in range(4):
                    out.zero_()
                    local_q.copy_(all_q[rank] * (step + 1))
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(
                        out, torch.cat([q * (step + 1) for q in all_q], dim=1)
                    )
                dist.barrier()
            os.environ.pop("B12X_PCIE_DCP_GATHER_PULL", None)
        finally:
            session.close()
            dcp.close()

        # 2. PCIeAllReduce + lossless PCIeTwoShotBF16 at TP=3 (64 KiB fallback + 256 KiB..4 MiB).
        ar = PCIeAllReduce.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_size=8 << 20,
            single_channel=True,
        )
        ar_session = PreparationSession(device=device)

        def _prep_ar(inp_t, out_t, tag):
            with autotune_effort("off"):
                plan = ar.plan(inp_t, out=out_t)
            name = f"ar-{tag}"

            def prime(state, inp_t=inp_t, out_t=out_t):
                if state.query.surface.startswith("PCIeTwoShotBF16."):
                    return ts_prep.prepared_call(state, payload=inp_t, out=out_t)
                return _prepare_plain_call(state, inp=inp_t, out=out_t)

            with autotune_effort("off"):
                _drive(
                    ar_session,
                    (
                        plan.request(
                            name=name,
                            collective=CollectiveRequirement(
                                key=name, ranks=tuple(range(world_size))
                            ),
                            prepare_call=prime,
                        ),
                    ),
                )
            return plan

        try:
            assert ar._bf16_twoshot is not None
            assert ar._bf16_twoshot.max_rows == (4 << 20) // 16
            for nbytes, expect_twoshot in (
                (64 << 10, False),
                (256 << 10, True),
                (1 << 20, True),
                (4 << 20, True),
            ):
                numel = nbytes // 2
                all_x = [
                    torch.randn(
                        numel,
                        generator=torch.Generator(device="cpu").manual_seed(
                            4000 + nbytes + r
                        ),
                        dtype=torch.float32,
                    ).to(device=device, dtype=torch.bfloat16)
                    for r in range(world_size)
                ]
                ref = sum(x.float() for x in all_x).to(torch.bfloat16)

                inp = all_x[rank].clone()
                out = torch.empty_like(inp)
                assert ar._use_bf16_twoshot(inp, out) is expect_twoshot
                oop_plan = _prep_ar(inp, out, f"oop-{nbytes}")
                ar.all_reduce(inp, out=out, plan=oop_plan)
                torch.cuda.synchronize()
                assert torch.equal(out, ref)

                buf = all_x[rank].clone()
                assert ar._use_bf16_twoshot(buf, buf) is expect_twoshot
                ip_plan = _prep_ar(buf, buf, f"ip-{nbytes}")
                buf.copy_(all_x[rank])
                ar.all_reduce(buf, out=buf, plan=ip_plan)
                torch.cuda.synchronize()
                assert torch.equal(buf, ref)

                if nbytes == (1 << 20):
                    gbuf = all_x[rank].clone()
                    gplan = _prep_ar(gbuf, gbuf, "graph-1m")
                    ar.all_reduce(gbuf, out=gbuf, plan=gplan)
                    torch.cuda.synchronize()
                    dist.barrier()
                    graph = torch.cuda.CUDAGraph()
                    with ar.capture(), torch.cuda.graph(graph):
                        ar.all_reduce(gbuf, out=gbuf, plan=gplan)
                    for step in range(4):
                        gbuf.copy_(all_x[rank] * (step + 1))
                        graph.replay()
                        torch.cuda.synchronize()
                        gref = sum((x * (step + 1)).float() for x in all_x).to(
                            torch.bfloat16
                        )
                        assert torch.equal(gbuf, gref)
                    dist.barrier()
        finally:
            ar_session.close()
            ar.close()
    finally:
        dist.destroy_process_group()


def test_pcie_tp3_dcp_and_twoshot_bf16_gpu() -> None:
    port = _free_port()
    mp.spawn(_tp3_worker, args=(3, port), nprocs=3, join=True)
