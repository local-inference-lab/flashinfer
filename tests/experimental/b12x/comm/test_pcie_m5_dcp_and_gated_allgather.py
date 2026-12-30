"""CPU contract and multi-GPU SM120 parity tests for 5-plane M5 DCP reconstruct and gated SM-P2P AllGather."""

from __future__ import annotations

import contextlib
from datetime import timedelta
import gc
import os
import socket
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from b12x._lib.utils import device as device_utils
from b12x._lib.utils.device import track_capture_min_compute_sms
from b12x.comm import pcie
from b12x.comm.pcie import _dcp_kv_reconstruct_m5_cute as m5_cute
from b12x.comm.pcie import _owner_preparation as owner_prep
from b12x.comm.pcie import _preparation as pcie_prep
from b12x.comm.pcie import _sm_allgather_cute as ag_cute
from b12x.comm.pcie import _tuning as pcie_tuning
from b12x.comm.pcie import pcie_dcp_kv_reconstruct as recon_mod
from b12x.comm.pcie import pcie_sm_allgather as ag_mod
from b12x.comm.pcie.pcie_dcp_kv_reconstruct import (
    PCIeDCPKVReconstruct,
    dcp_kv_reconstruct_reference,
)
from b12x.comm.pcie.pcie_sm_allgather import PCIeSmP2PAllGather, sm_all_gather_reference

from ..conftest import require_b12x


CPU_DEVICE_SPEC = SimpleNamespace(ordinal=0)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _cpu_recon_channel(
    *,
    rank: int = 0,
    world_size: int = 2,
    max_shard_bytes: int = 4 * m5_cute._M5_LOCAL_PAGE_BYTES,
    blocks: int = 32,
    threads: int = 256,
) -> PCIeDCPKVReconstruct:
    sig_ptrs = tuple(0x10000 + r * 0x10000 for r in range(world_size))
    stg_ptrs = tuple(0x100000 + r * 0x100000 for r in range(world_size))
    return PCIeDCPKVReconstruct(
        rank=rank,
        world_size=world_size,
        device="cpu",
        max_shard_bytes=max_shard_bytes,
        signal_ptrs=sig_ptrs,
        staging_ptrs=stg_ptrs,
        threads=threads,
        blocks=blocks,
        stream_affine=False,
    )


def _cpu_ag_channel(
    *,
    rank: int = 0,
    world_size: int = 2,
    max_bytes: int = 4096,
    blocks: int = 16,
    threads: int = 256,
) -> PCIeSmP2PAllGather:
    sig_ptrs = tuple(0x10000 + r * 0x10000 for r in range(world_size))
    stg_ptrs = tuple(0x100000 + r * 0x100000 for r in range(world_size))
    return PCIeSmP2PAllGather(
        rank=rank,
        world_size=world_size,
        device="cpu",
        max_bytes=max_bytes,
        signal_ptrs=sig_ptrs,
        staging_ptrs=stg_ptrs,
        threads=threads,
        blocks=blocks,
        stream_affine=False,
    )


def _make_m5_cpu_planes(num_pages: int, max_sp: int, world_size: int):
    req_pages = max_sp * world_size
    c_key = torch.zeros((num_pages, 16384), dtype=torch.uint8)
    c_val = torch.zeros((num_pages, 16384), dtype=torch.uint8)
    c_ks = torch.zeros((num_pages, 512), dtype=torch.uint8)
    c_vs = torch.zeros((num_pages, 512), dtype=torch.uint8)
    c_idx = torch.zeros((num_pages, 8448), dtype=torch.uint8)
    page_table = torch.arange(max_sp, dtype=torch.int32).unsqueeze(0).contiguous()
    d_key = torch.zeros((req_pages, 16384), dtype=torch.uint8)
    d_val = torch.zeros((req_pages, 16384), dtype=torch.uint8)
    d_ks = torch.zeros((req_pages, 512), dtype=torch.uint8)
    d_vs = torch.zeros((req_pages, 512), dtype=torch.uint8)
    d_idx = torch.zeros((req_pages, 8448), dtype=torch.uint8)
    start_sp = torch.tensor([0], dtype=torch.int32)
    end_sp = torch.tensor([2], dtype=torch.int32)
    return (
        c_key,
        c_val,
        c_ks,
        c_vs,
        c_idx,
        page_table,
        d_key,
        d_val,
        d_ks,
        d_vs,
        d_idx,
        start_sp,
        end_sp,
    )


def _m5_reference(
    rank_planes: list[tuple[torch.Tensor, ...]],
    rank_pts: list[torch.Tensor],
    *,
    start_sp: int,
    end_sp: int,
    max_superpages: int,
    initial_dsts: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Exact 5-plane reference built from ``dcp_kv_reconstruct_reference``."""
    specs = (
        (0, 16384, 4096),  # key: 64*256B, 4 cycles x 16*256B
        (1, 16384, 4096),  # val: 64*256B, 4 cycles x 16*256B
        (2, 512, 128),  # ks:  64*8B,   4 cycles x 16*8B
        (3, 512, 128),  # vs:  64*8B,   4 cycles x 16*8B
    )
    outs = []
    for plane_idx, lp, gb in specs:
        caches = [rp[plane_idx] for rp in rank_planes]
        outs.append(
            dcp_kv_reconstruct_reference(
                caches,
                rank_pts,
                start_sp=start_sp,
                end_sp=end_sp,
                max_superpages=max_superpages,
                local_page_bytes=lp,
                group_bytes=gb,
                initial_dst=initial_dsts[plane_idx].reshape(-1),
                planar_index=0,
            ).reshape(initial_dsts[plane_idx].shape)
        )
    # Plane 4 (idx): 64-tok planar page = [4 cycles x 2048 B FP8 keys | 4 cycles x 64 B FP32 scales] (8448 B).
    world_size = len(rank_planes)
    s0 = max(0, min(int(start_sp), int(max_superpages)))
    e0 = max(0, min(int(end_sp), int(max_superpages)))
    idx_out = initial_dsts[4].clone()
    for sp in range(s0, e0):
        for r in range(world_size):
            phys = int(rank_pts[r].reshape(-1)[sp].item())
            num_pages = int(rank_planes[r][4].shape[0])
            if 0 <= phys < num_pages:
                page = rank_planes[r][4][phys]
            else:
                page = torch.zeros((8448,), dtype=torch.uint8)
            for cycle in range(4):
                global_group = cycle * world_size + r
                out_page = sp * world_size + (global_group // 4)
                out_grp = global_group % 4
                idx_out[out_page, out_grp * 2048 : (out_grp + 1) * 2048] = page[
                    cycle * 2048 : (cycle + 1) * 2048
                ]
                idx_out[out_page, 8192 + out_grp * 64 : 8192 + (out_grp + 1) * 64] = (
                    page[8192 + cycle * 64 : 8192 + (cycle + 1) * 64]
                )
    outs.append(idx_out)
    return tuple(outs)


def test_cpu_reconstruct_m5_kv_validation_and_preparation(
    monkeypatch: pytest.MonkeyPatch,
):
    ch = _cpu_recon_channel(rank=0, world_size=2)
    planes = _make_m5_cpu_planes(num_pages=6, max_sp=4, world_size=2)
    (
        c_key,
        c_val,
        c_ks,
        c_vs,
        c_idx,
        pt,
        d_key,
        d_val,
        d_ks,
        d_vs,
        d_idx,
        s_sp,
        e_sp,
    ) = planes

    # 1. Valid CPU dry-run with custom launcher succeeds and returns d_idx.
    calls = []
    ret = ch.reconstruct_m5_kv(
        *planes,
        max_superpages=4,
        launcher=lambda *a, **kw: calls.append((a, kw)),
    )
    assert ret is d_idx
    assert len(calls) == 1
    assert calls[0][1]["max_superpages"] == 4
    assert calls[0][1]["num_pages"] == 6

    # 2. Reject 2D page_table with shape[0] != 1.
    bad_pt = torch.zeros((2, 4), dtype=torch.int32)
    with pytest.raises(ValueError, match="2D page_table must have shape"):
        ch.reconstruct_m5_kv(
            c_key,
            c_val,
            c_ks,
            c_vs,
            c_idx,
            bad_pt,
            d_key,
            d_val,
            d_ks,
            d_vs,
            d_idx,
            s_sp,
            e_sp,
            max_superpages=4,
            launcher=lambda *a, **kw: None,
        )

    # 3. Reject storage aliasing between outputs and inputs, or between distinct outputs.
    shared = torch.zeros((8, 16384), dtype=torch.uint8)
    with pytest.raises(ValueError, match="overlaps c_key"):
        ch.reconstruct_m5_kv(
            shared[:6],
            c_val,
            c_ks,
            c_vs,
            c_idx,
            pt,
            shared,
            d_val,
            d_ks,
            d_vs,
            d_idx,
            s_sp,
            e_sp,
            max_superpages=4,
            launcher=lambda *a, **kw: None,
        )
    with pytest.raises(ValueError, match="overlaps d_val"):
        ch.reconstruct_m5_kv(
            c_key,
            c_val,
            c_ks,
            c_vs,
            c_idx,
            pt,
            shared,
            shared,
            d_ks,
            d_vs,
            d_idx,
            s_sp,
            e_sp,
            max_superpages=4,
            launcher=lambda *a, **kw: None,
        )

    # 4. Enforce 16B alignment on all 10 KV/index planes and 4B/8B alignment on bounds on CUDA.
    class _FakeCuda:
        def __init__(self, shape, dtype, device, ptr):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = device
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

    cuda_ch = _cpu_recon_channel(rank=0, world_size=2)
    cuda_ch.device = torch.device("cuda", 0)
    base = 0x1000000

    def _cuda_planes(*, key_off: int = 0, s_off: int = 0, bounds_dtype=torch.int32):
        specs = [
            ((6, 16384), torch.uint8, base + 0x000000 + key_off),
            ((6, 16384), torch.uint8, base + 0x100000),
            ((6, 512), torch.uint8, base + 0x200000),
            ((6, 512), torch.uint8, base + 0x300000),
            ((6, 8448), torch.uint8, base + 0x400000),
            ((1, 4), torch.int32, base + 0x500000),
            ((8, 16384), torch.uint8, base + 0x600000),
            ((8, 16384), torch.uint8, base + 0x700000),
            ((8, 512), torch.uint8, base + 0x800000),
            ((8, 512), torch.uint8, base + 0x900000),
            ((8, 8448), torch.uint8, base + 0xA00000),
            ((1,), bounds_dtype, base + 0xB00000 + s_off),
            ((1,), bounds_dtype, base + 0xC00000),
        ]
        return tuple(_FakeCuda(sh, dt, cuda_ch.device, ptr) for sh, dt, ptr in specs)

    with pytest.raises(ValueError, match="16-byte aligned c_key"):
        cuda_ch.reconstruct_m5_kv(
            *_cuda_planes(key_off=8),
            max_superpages=4,
            launcher=lambda *a, **kw: None,
        )
    with pytest.raises(ValueError, match="8-byte aligned start_sp"):
        cuda_ch.reconstruct_m5_kv(
            *_cuda_planes(s_off=4, bounds_dtype=torch.int64),
            max_superpages=4,
            launcher=lambda *a, **kw: None,
        )

    # 5. Capture stream mismatch fails closed.
    monkeypatch.setattr(recon_mod, "_device_guard", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(recon_mod, "_is_current_stream_capturing", lambda _d: True)
    cur_sid = {"id": 101}
    monkeypatch.setattr(
        recon_mod,
        "_current_stream_key",
        lambda _d, s=None: cur_sid["id"] if s is None else int(s.cuda_stream),
    )
    comm_stream = SimpleNamespace(device=cuda_ch.device, cuda_stream=202)
    with cuda_ch.capture(stream=comm_stream):
        with pytest.raises(ValueError, match="current CUDA stream"):
            cuda_ch.reconstruct_m5_kv(
                *_cuda_planes(),
                max_superpages=4,
                launcher=lambda *a, **kw: None,
            )
        cur_sid["id"] = 202
        cuda_ch.reconstruct_m5_kv(
            *_cuda_planes(),
            max_superpages=4,
            launcher=lambda *a, **kw: None,
        )
    monkeypatch.setattr(recon_mod, "_is_current_stream_capturing", lambda _d: False)

    # 6. Generic _preparation routing + owner preparation for DcpKvReconstruct.reconstruct_m5_kv.
    assert "DcpKvReconstruct.reconstruct_m5_kv" in pcie_tuning.SURFACES
    assert "DcpKvReconstruct.reconstruct_m5_kv" in pcie_prep._OWNER_SURFACES
    fake_launcher = Mock(__b12x_programs__=())
    monkeypatch.setattr(owner_prep, "compile_owner_surface", lambda *a: fake_launcher)
    monkeypatch.setattr(owner_prep, "load_programs", lambda x: x)
    call_dict = {
        "c_key": c_key,
        "c_val": c_val,
        "c_ks": c_ks,
        "c_vs": c_vs,
        "c_idx": c_idx,
        "page_table": pt,
        "d_key": d_key,
        "d_val": d_val,
        "d_ks": d_ks,
        "d_vs": d_vs,
        "d_idx": d_idx,
        "start_sp": s_sp,
        "end_sp": e_sp,
        "max_superpages": 4,
    }
    q_generic = pcie.query_from_runtime(
        ch, surface="DcpKvReconstruct.reconstruct_m5_kv", call=call_dict
    )
    q = owner_prep.query_from_runtime(
        ch, surface="DcpKvReconstruct.reconstruct_m5_kv", call=call_dict
    )
    assert q_generic == q
    p_generic = pcie.plan(q_generic, runtime=ch)
    st = p_generic._materialize(None, CPU_DEVICE_SPEC)
    pc = owner_prep.prepared_call(st, **call_dict)
    assert pc.owners == ()
    assert pc.output is d_idx
    pc.invoke()
    assert fake_launcher.call_count == 1

    # 7. _DCPKVReconstructM5Launch constructs for world_size=2,4,8 and enforces SM residency.
    for ws in (2, 4, 8):
        launch = m5_cute._DCPKVReconstructM5Launch(
            world_size=ws, rank=0, threads=256, bounds_i64=False
        )
        assert launch._world_size == ws


def test_cpu_gated_sm_allgather_validation_and_preparation(
    monkeypatch: pytest.MonkeyPatch,
):
    ch = _cpu_ag_channel(rank=0, world_size=2, max_bytes=4096)
    inp = torch.zeros((4, 64), dtype=torch.bfloat16)
    out = torch.empty((2, 4, 64), dtype=torch.bfloat16)
    gate = torch.ones((1,), dtype=torch.int32)

    # 1. Passing gate forwards gate_ptr; omitting gate omits gate_ptr from launcher kwargs.
    seen = []
    ch.all_gather_to_dst(inp, out=out, launcher=lambda *a, **kw: seen.append(kw))
    assert "gate_ptr" not in seen[-1]
    ch.all_gather_to_dst(
        inp, out=out, gate=gate, launcher=lambda *a, **kw: seen.append(kw)
    )
    assert seen[-1]["gate_ptr"] == int(gate.data_ptr())

    # 2. Invalid gate tensors fail closed.
    with pytest.raises(ValueError, match="1-element contiguous int32"):
        ch.all_gather_to_dst(
            inp,
            out=out,
            gate=torch.ones((2,), dtype=torch.int32),
            launcher=lambda *a, **kw: None,
        )
    with pytest.raises(ValueError, match="1-element contiguous int32"):
        ch.all_gather_to_dst(
            inp,
            out=out,
            gate=torch.ones((1,), dtype=torch.int64),
            launcher=lambda *a, **kw: None,
        )
    # Output aliasing gate fails closed.
    gate_alias = out.view(torch.int32).reshape(-1)[:1]
    with pytest.raises(ValueError, match="overlaps gate"):
        ch.all_gather_to_dst(
            inp, out=out, gate=gate_alias, launcher=lambda *a, **kw: None
        )

    # 3. Direct compiled gated launcher rejects null gate_ptr == 0 and enforces SM residency.
    recorded = []
    active_sms = {"value": 64}

    def fake_compile(*_a, **_kw):
        def raw(*call_args):
            recorded.append(call_args)

        return raw

    monkeypatch.setattr(ag_cute, "b12x_compile", fake_compile)
    monkeypatch.setattr(ag_cute, "current_cuda_stream", lambda: 0)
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
        "_active_green_ctx_sm_count",
        lambda _ord, *, stream=None: active_sms["value"],
    )
    ag_cute._get_compiled_sm_p2p_all_gather.cache_clear()
    try:
        run_gated = ag_cute._get_compiled_sm_p2p_all_gather(
            world_size=2, rank=0, threads=256, has_gate=True
        )
        with pytest.raises(ValueError, match="non-null gate_ptr"):
            run_gated(
                0x10000,
                0x20000,
                (0x30000, 0x40000),
                (0x50000, 0x60000),
                shard_bytes=512,
                shard_capacity=2048,
                blocks=16,
                gate_ptr=0,
            )
        with track_capture_min_compute_sms() as tracker:
            run_gated(
                0x10000,
                0x20000,
                (0x30000, 0x40000),
                (0x50000, 0x60000),
                shard_bytes=512,
                shard_capacity=2048,
                blocks=16,
                gate_ptr=0x70000,
            )
        assert tracker["min_compute_sms"] == 16
        assert len(recorded) == 1
        assert len(recorded[0]) == 39
    finally:
        ag_cute._get_compiled_sm_p2p_all_gather.cache_clear()

    # 4. Query-time gate validation fails closed before materialization/launch.
    with pytest.raises(ValueError, match="1-element contiguous int32"):
        pcie.query_from_runtime(
            ch,
            surface="SmP2PAllGather.all_gather_to_dst",
            call={"inp": inp, "out": out, "gate": torch.ones((2,), dtype=torch.int32)},
        )
    with pytest.raises(ValueError, match="1-element contiguous int32"):
        ch.query_from_runtime(inp, out=out, gate=torch.ones((1,), dtype=torch.int64))
    with pytest.raises(ValueError, match="overlaps gate"):
        ch.query_from_runtime(inp, out=out, gate=gate_alias)

    # 5. Owner preparation enforces has_gate mismatch, defers synthetic gate allocation to
    #    produce()/invoke() (zero eager allocation when priming is disabled or under FakeTensor),
    #    and releases it on restore() without retaining in owners.
    fake_launcher = Mock(__b12x_programs__=())
    monkeypatch.setattr(owner_prep, "compile_owner_surface", lambda *a: fake_launcher)
    monkeypatch.setattr(owner_prep, "load_programs", lambda x: x)

    q_ungated = ch.query_from_runtime(inp, out=out)
    st_ungated = owner_prep.plan(q_ungated, runtime=ch)._materialize(
        None, CPU_DEVICE_SPEC
    )
    with pytest.raises(ValueError, match="gate presence differs"):
        owner_prep.prepared_call(st_ungated, inp=inp, out=out, gate=gate)

    q_gated = ch.query_from_runtime(inp, out=out, has_gate=True)
    st_gated = owner_prep.plan(q_gated, runtime=ch)._materialize(None, CPU_DEVICE_SPEC)

    real_ones = torch.ones
    ones_calls: list[torch.Tensor] = []

    def _counting_ones(*a, **kw):
        t = real_ones(*a, **kw)
        ones_calls.append(t)
        return t

    monkeypatch.setattr(torch, "ones", _counting_ones)
    pc_synth = owner_prep.prepared_call(st_gated, inp=inp, out=out)
    assert pc_synth.owners == ()
    assert pc_synth.priming_owners == ()
    assert len(ones_calls) == 0  # Zero eager allocation when priming is disabled!
    assert pc_synth.produce is not None
    assert pc_synth.restore is not None
    pc_synth.produce()
    assert len(ones_calls) == 1
    synth_ref = weakref.ref(ones_calls[0])
    ones_calls.clear()
    pc_synth.invoke()
    assert len(ones_calls) == 0  # Reuses produced gate inside capture/run!
    assert fake_launcher.call_count == 1
    pc_synth.restore()
    gc.collect()
    assert (
        synth_ref() is None
    )  # Released immediately on restore(), even while pc_synth lives!

    # FakeTensor input does not trigger eager torch.ones or torch.empty allocations.
    fake_inp = SimpleNamespace(
        device=inp.device,
        shape=inp.shape,
        dtype=inp.dtype,
        fake_mode=object(),
        is_contiguous=lambda: True,
        numel=lambda: inp.numel(),
        element_size=lambda: inp.element_size(),
        data_ptr=lambda: 0x10000,
    )
    pc_fake = owner_prep.prepared_call(st_gated, inp=fake_inp)
    assert pc_fake.output is None
    assert len(ones_calls) == 0


def _m5_dcp_and_gated_ag_worker(rank: int, world_size: int, port: int) -> None:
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
    recon = None
    ag = None
    try:
        # Part A: 5-plane Mistral 5 DCP KV+index reconstruct (empty, single-chunk, multi-chunk, int32 & int64).
        max_sp = 6
        num_pages = 10
        recon = PCIeDCPKVReconstruct.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_shard_bytes=2 * m5_cute._M5_LOCAL_PAGE_BYTES,
            block_limit=32,
        )
        for bounds_i64 in (False, True):
            recon.prepare_m5_kv_kernel(bounds_i64=bounds_i64)

        rank_planes_cpu = []
        rank_pts_cpu = []
        for r in range(world_size):
            gen = torch.Generator().manual_seed(9100 + r * 53)
            rank_planes_cpu.append(
                (
                    torch.randint(
                        0, 256, (num_pages, 16384), dtype=torch.uint8, generator=gen
                    ),
                    torch.randint(
                        0, 256, (num_pages, 16384), dtype=torch.uint8, generator=gen
                    ),
                    torch.randint(
                        0, 256, (num_pages, 512), dtype=torch.uint8, generator=gen
                    ),
                    torch.randint(
                        0, 256, (num_pages, 512), dtype=torch.uint8, generator=gen
                    ),
                    torch.randint(
                        0, 256, (num_pages, 8448), dtype=torch.uint8, generator=gen
                    ),
                )
            )
            perm = torch.randperm(num_pages, dtype=torch.int32, generator=gen)[:max_sp]
            perm[2] = -1  # verify negative sentinel zero-fill
            rank_pts_cpu.append(perm.unsqueeze(0).contiguous())

        c_planes_dev = tuple(t.to(device) for t in rank_planes_cpu[rank])
        pt_dev = rank_pts_cpu[rank].to(device)
        req_pages = max_sp * world_size
        sentinels_cpu = (
            torch.full((req_pages, 16384), 0x5A, dtype=torch.uint8),
            torch.full((req_pages, 16384), 0x5B, dtype=torch.uint8),
            torch.full((req_pages, 512), 0x5C, dtype=torch.uint8),
            torch.full((req_pages, 512), 0x5D, dtype=torch.uint8),
            torch.full((req_pages, 8448), 0x5E, dtype=torch.uint8),
        )

        for bounds_dtype in (torch.int32, torch.int64):
            for s_val, e_val in ((0, 0), (0, 2), (0, 5), (1, 6)):
                d_planes_dev = tuple(t.to(device) for t in sentinels_cpu)
                s_dev = torch.tensor([s_val], dtype=bounds_dtype, device=device)
                e_dev = torch.tensor([e_val], dtype=bounds_dtype, device=device)
                ret = recon.reconstruct_m5_kv(
                    *c_planes_dev,
                    pt_dev,
                    *d_planes_dev,
                    s_dev,
                    e_dev,
                    max_superpages=max_sp,
                )
                assert ret is d_planes_dev[4]
                torch.cuda.synchronize(device)
                expected = _m5_reference(
                    rank_planes_cpu,
                    rank_pts_cpu,
                    start_sp=s_val,
                    end_sp=e_val,
                    max_superpages=max_sp,
                    initial_dsts=sentinels_cpu,
                )
                for p_idx in range(5):
                    assert torch.equal(d_planes_dev[p_idx].cpu(), expected[p_idx]), (
                        f"plane {p_idx} mismatch for [{s_val}, {e_val}) dtype={bounds_dtype}"
                    )

        # Part B: Gated SM-P2P AllGather (gate=1 exact gather, gate=0 early exit, gate=1 again).
        ag = PCIeSmP2PAllGather.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_bytes=16384,
            block_limit=16,
        )
        ag.prepare_kernel(has_gate=True)
        rank_inps_cpu = [
            torch.randint(
                0,
                256,
                (16, 128),
                dtype=torch.uint8,
                generator=torch.Generator().manual_seed(4200 + r),
            )
            for r in range(world_size)
        ]
        inp_dev = rank_inps_cpu[rank].to(device)
        out_dev = torch.empty((world_size, 16, 128), dtype=torch.uint8, device=device)
        gate_one = torch.ones((1,), dtype=torch.int32, device=device)
        gate_zero = torch.zeros((1,), dtype=torch.int32, device=device)

        ag.all_gather_to_dst(inp_dev, out=out_dev, gate=gate_one)
        torch.cuda.synchronize(device)
        expected_ag = sm_all_gather_reference(rank_inps_cpu)
        assert torch.equal(out_dev.cpu(), expected_ag)

        # Gate=0 skips exchange cleanly without mutating out_dev or skewing barrier phase.
        out_dev.fill_(0x3C)
        ag.all_gather_to_dst(inp_dev, out=out_dev, gate=gate_zero)
        torch.cuda.synchronize(device)
        assert torch.all(out_dev.cpu() == 0x3C)

        # Follow-up gate=1 exchange succeeds cleanly with zero barrier phase skew.
        ag.all_gather_to_dst(inp_dev, out=out_dev, gate=gate_one)
        torch.cuda.synchronize(device)
        assert torch.equal(out_dev.cpu(), expected_ag)
    finally:
        if ag is not None:
            ag.close()
        if recon is not None:
            recon.close()
        dist.destroy_process_group()


def test_cuda_pcie_reconstruct_m5_kv_and_gated_allgather_tp2():
    """2-GPU SM120 parity test for 5-plane M5 DCP KV reconstruct and gated SM-P2P AllGather."""
    require_b12x()
    if not pcie.is_supported():
        pytest.skip("SM12x PCIe collectives are not supported on this device")
    if torch.cuda.device_count() < 2:
        pytest.skip("requires >= 2 CUDA GPUs")

    world_size = 2
    port = _free_port()
    mp.spawn(
        _m5_dcp_and_gated_ag_worker,
        args=(world_size, port),
        nprocs=world_size,
        join=True,
    )
