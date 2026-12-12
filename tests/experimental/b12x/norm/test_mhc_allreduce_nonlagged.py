"""CUDA tests for two-kernel PDL fused Lamport AllReduce + non-lagged mHC post_pre.

Includes:
1. Single-GPU multi-rank Lamport buffer simulation covering ``M`` in ``{1, 4, 5, 8, 16,
   32, 64, 128}``, ``H`` in ``{4096, 5120, 7168}``, ``world_size`` in ``{2, 4}``,
   optional BF16 ``input_addend``, BF16/FP32 ``norm_weight`` (aligned and unaligned),
   unaligned ``fn``, adversarial ``+0.0/-0.0`` inputs, Lamport slot zero-clear and epoch
   advancement, and 50-iteration CUDA-graph replay.
2. Live multi-GPU ``B12X_RUN_PCIE_ONESHOT_TEST=1`` verification over a real
   ``PCIeOneshotAllReducePool`` channel, including interleaved standalone
   ``OneshotAllReduce`` and fused non-lagged mHC calls inside a captured CUDA graph.
"""

from __future__ import annotations

import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from b12x._lib.compile_plan import load_programs
from b12x.comm.pcie import AllReduce as PCIeAllReduce
from b12x.comm.pcie._oneshot_cute import (
    _MAX_RANKS,
    _PLAIN_GRAPH_ARRIVED_OFFSET,
    _PLAIN_GRAPH_EPOCH_OFFSET,
)
from b12x.preparation import PreparationSession, PreparedCall
from b12x.norm.mhc import (
    NONLAGGED_AR_MHC_MAX_TOKENS,
    NONLAGGED_AR_MHC_PARTIAL_COLS,
    compile_nonlagged_allreduce_mhc,
    nonlagged_ar_mhc_partials_shape,
    nonlagged_ar_mhc_tile_and_splits,
    oneshot_channel_sentinel_params,
    supports_nonlagged_allreduce_mhc,
)


def test_nonlagged_allreduce_mhc_public_api():
    from b12x.norm import mhc
    from b12x.norm.mhc import _fused_ar_nonlagged

    public_names = (
        "NONLAGGED_AR_MHC_MAX_TOKENS",
        "NONLAGGED_AR_MHC_PARTIAL_COLS",
        "compile_nonlagged_allreduce_mhc",
        "nonlagged_ar_mhc_partials_shape",
        "nonlagged_ar_mhc_tile_and_splits",
        "oneshot_channel_sentinel_params",
        "supports_nonlagged_allreduce_mhc",
    )
    listed = set(dir(mhc))
    for name in public_names:
        assert name in mhc.META.entry_points
        assert name in mhc.__all__
        assert name in listed
        assert getattr(mhc, name) is getattr(_fused_ar_nonlagged, name)

    assert NONLAGGED_AR_MHC_MAX_TOKENS == 128
    assert NONLAGGED_AR_MHC_PARTIAL_COLS == 25
    assert nonlagged_ar_mhc_tile_and_splits(4, 4096, 188) == (16, 128)
    assert nonlagged_ar_mhc_partials_shape(4, 4096, 188) == (4, 25, 128)
    assert (
        supports_nonlagged_allreduce_mhc(
            torch.device("cpu"), 4, 4096, torch.bfloat16, 2
        )
        is False
    )


def _sm120_required(device: torch.device | None = None):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from flashinfer.utils import is_sm12x_supported

    target = torch.device("cuda:0") if device is None else device
    if not is_sm12x_supported(target):
        pytest.skip(f"SM12x required for fused non-lagged AllReduce + mHC on {target}")


def _encode_lamport_bf16(tensor: torch.Tensor) -> torch.Tensor:
    i16 = tensor.contiguous().view(torch.int16)
    encoded = torch.where(i16 == 0, torch.full_like(i16, -32768), i16)
    return encoded.view(torch.uint8).reshape(-1)


def _sinkhorn_reference(logits: torch.Tensor, eps: float, iters: int) -> torch.Tensor:
    x = logits.float()
    x = torch.exp(x - x.amax(dim=-1, keepdim=True))
    x = x / x.sum(dim=-1, keepdim=True) + eps
    x = x / (x.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        x = x / (x.sum(dim=-1, keepdim=True) + eps)
        x = x / (x.sum(dim=-2, keepdim=True) + eps)
    return x


def _nonlagged_reference(
    rank_inputs: list[torch.Tensor],
    rank_addends: list[torch.Tensor | None],
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
):
    acc = None
    for x_r, add_r in zip(rank_inputs, rank_addends, strict=True):
        val = (
            (x_r.float() + add_r.float()).to(torch.bfloat16).float()
            if add_r is not None
            else x_r.float()
        )
        acc = val if acc is None else (acc + val)
    x_sum = acc.to(torch.bfloat16)
    res_out = (
        prev_post.float()[:, :, None] * x_sum.float()[:, None, :]
        + torch.einsum("mij,mih->mjh", prev_comb.float(), residual.float())
    ).to(torch.bfloat16)
    rf = res_out.float().reshape(res_out.shape[0], -1)
    inv_rms = torch.rsqrt((rf * rf).mean(dim=-1, keepdim=True) + rms_eps)
    proj = (rf @ fn.float().t()) * inv_rms
    pre = torch.sigmoid(proj[:, :4] * scale[0] + bias[:4]) + hc_eps
    post = 2.0 * torch.sigmoid(proj[:, 4:8] * scale[1] + bias[4:8])
    comb = _sinkhorn_reference(
        (proj[:, 8:] * scale[2] + bias[8:]).view(-1, 4, 4), hc_eps, sinkhorn_iters
    )
    y_pre = torch.einsum("mi,mih->mh", pre, res_out.float()).to(torch.bfloat16)
    yf = y_pre.float()
    inv_y = torch.rsqrt((yf * yf).mean(dim=-1, keepdim=True) + norm_eps)
    y = (yf * inv_y * norm_weight.float()).to(torch.bfloat16)
    return res_out, post, comb, y


@pytest.mark.parametrize("tokens", [1, 4, 5, 8, 16, 32, 64, 128])
@pytest.mark.parametrize("has_addend", [False, True])
def test_nonlagged_allreduce_mhc_simulated_tp2(tokens: int, has_addend: bool):
    _sm120_required()
    dev = torch.device("cuda:0")
    hidden = 4096
    world_size = 2
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    assert supports_nonlagged_allreduce_mhc(
        dev, tokens, hidden, torch.bfloat16, world_size
    )

    torch.manual_seed(100 + tokens + (1000 if has_addend else 0))
    x0 = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=dev) * 0.25
    x1 = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=dev) * 0.25
    x0[0, :8] = 0.0
    x1[0, :8] = -0.0
    add0 = (
        torch.randn(tokens, hidden, dtype=torch.bfloat16, device=dev) * 0.25
        if has_addend
        else None
    )
    add1 = (
        torch.randn(tokens, hidden, dtype=torch.bfloat16, device=dev) * 0.25
        if has_addend
        else None
    )
    residual = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=dev) * 0.25
    prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=dev) * 2.0
    prev_comb = torch.softmax(
        torch.randn(tokens, 4, 4, dtype=torch.float32, device=dev), dim=-1
    )
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=dev) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
    bias = torch.randn(24, dtype=torch.float32, device=dev) * 0.05
    norm_w = (
        torch.randn(hidden, dtype=torch.bfloat16, device=dev) * 0.1 + 1.0
    ).contiguous()

    packs = hidden // 8
    shard_packs = tokens * packs + 32
    region_packs = 64
    slot_bytes = (region_packs + world_size * shard_packs) * 16
    rank_slots = [
        [torch.zeros(slot_bytes, dtype=torch.uint8, device=dev) for _ in range(2)]
        for _ in range(world_size)
    ]
    peer_tbl = torch.zeros(2 * _MAX_RANKS, dtype=torch.uint64, device=dev)
    for slot in range(2):
        for r in range(world_size):
            peer_tbl[slot * _MAX_RANKS + r] = rank_slots[r][slot].data_ptr()
    sig_buf = torch.zeros(
        max(_PLAIN_GRAPH_EPOCH_OFFSET, _PLAIN_GRAPH_ARRIVED_OFFSET) + 64,
        dtype=torch.uint8,
        device=dev,
    )
    sig_tbl = torch.zeros(_MAX_RANKS, dtype=torch.uint64, device=dev)
    sig_tbl[0] = sig_buf.data_ptr()

    x1_eff = (x1.float() + add1.float()).to(torch.bfloat16) if has_addend else x1
    in_off = (region_packs + 1 * shard_packs) * 16
    rank_slots[0][0][in_off : in_off + tokens * hidden * 2].copy_(
        _encode_lamport_bf16(x1_eff)
    )

    runner = compile_nonlagged_allreduce_mhc(
        0,
        hidden,
        world_size,
        0,
        tokens,
        1e-6,
        1e-6,
        1e-5,
        20,
        torch.bfloat16,
        has_allreduce=True,
        has_addend=has_addend,
        device_slot_selection=True,
        slot_bias=0,
        release_dependents=True,
    )
    load_programs(runner)

    partials = torch.empty(
        nonlagged_ar_mhc_partials_shape(tokens, hidden, sm_count),
        dtype=torch.float32,
        device=dev,
    )
    out = torch.empty_like(residual)
    post_out = torch.empty(tokens, 4, dtype=torch.float32, device=dev)
    comb_out = torch.empty(tokens, 4, 4, dtype=torch.float32, device=dev)
    y = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)

    runner(
        peer_tbl.data_ptr(),
        sig_tbl.data_ptr(),
        x0,
        residual,
        prev_post,
        prev_comb,
        fn,
        scale,
        bias,
        norm_w,
        partials,
        out,
        post_out,
        comb_out,
        y,
        shard_packs=shard_packs,
        payload_ready_region_packs=region_packs,
        input_addend=add0,
    )
    torch.cuda.synchronize()

    # Incoming sentinel slot cleared and epoch incremented.
    assert (
        int(rank_slots[0][0][in_off : in_off + tokens * hidden * 2].max().item()) == 0
    )
    epoch = (
        sig_buf[_PLAIN_GRAPH_EPOCH_OFFSET : _PLAIN_GRAPH_EPOCH_OFFSET + 4]
        .view(torch.uint32)
        .item()
    )
    assert epoch == 1

    # Rank 1 received rank 0's exact Lamport-encoded payload.
    x0_eff = (x0.float() + add0.float()).to(torch.bfloat16) if has_addend else x0
    push_off = (region_packs + 0 * shard_packs) * 16
    assert torch.equal(
        rank_slots[1][0][push_off : push_off + tokens * hidden * 2],
        _encode_lamport_bf16(x0_eff),
    )

    ref_out, ref_post, ref_comb, ref_y = _nonlagged_reference(
        [x0, x1],
        [add0, add1],
        residual,
        prev_post,
        prev_comb,
        fn,
        scale,
        bias,
        norm_w,
        rms_eps=1e-6,
        hc_eps=1e-6,
        norm_eps=1e-5,
        sinkhorn_iters=20,
    )
    torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=8e-3)
    torch.testing.assert_close(post_out, ref_post, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(comb_out, ref_comb, rtol=1e-3, atol=1e-3)
    y_cos = torch.nn.functional.cosine_similarity(
        y.float().flatten(), ref_y.float().flatten(), dim=0
    ).item()
    assert y_cos > 0.9999
    torch.testing.assert_close(y.float(), ref_y.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("world_size", [2, 4])
def test_nonlagged_allreduce_mhc_geometries_and_unaligned_weights(
    hidden: int, norm_dtype: torch.dtype, world_size: int
):
    _sm120_required()
    dev = torch.device("cuda:0")
    tokens = 8
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    assert supports_nonlagged_allreduce_mhc(dev, tokens, hidden, norm_dtype, world_size)

    torch.manual_seed(777 + hidden + world_size)
    xs = [
        torch.randn(tokens, hidden, dtype=torch.bfloat16, device=dev) * 0.2
        for _ in range(world_size)
    ]
    residual = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=dev) * 0.2
    prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=dev) * 2.0
    prev_comb = torch.softmax(
        torch.randn(tokens, 4, 4, dtype=torch.float32, device=dev), dim=-1
    )
    # Intentionally misalign fn and norm_weight by 1 element to cover scalar fallback paths.
    fn_backing = (
        torch.randn(24 * 4 * hidden + 1, dtype=torch.float32, device=dev) * 0.02
    )
    fn = fn_backing[1:].view(24, 4 * hidden)
    norm_backing = torch.randn(hidden + 1, dtype=norm_dtype, device=dev) * 0.1 + 1.0
    norm_w = norm_backing[1:]
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
    bias = torch.randn(24, dtype=torch.float32, device=dev) * 0.05

    packs = hidden // 8
    shard_packs = tokens * packs + 16
    region_packs = 64
    slot_bytes = (region_packs + world_size * shard_packs) * 16
    rank_slots = [
        torch.zeros(slot_bytes, dtype=torch.uint8, device=dev)
        for _ in range(world_size)
    ]
    peer_tbl = torch.zeros(_MAX_RANKS, dtype=torch.uint64, device=dev)
    for r in range(world_size):
        peer_tbl[r] = rank_slots[r].data_ptr()
    for peer in range(1, world_size):
        off = (region_packs + peer * shard_packs) * 16
        rank_slots[0][off : off + tokens * hidden * 2].copy_(
            _encode_lamport_bf16(xs[peer])
        )

    runner = compile_nonlagged_allreduce_mhc(
        0,
        hidden,
        world_size,
        0,
        tokens,
        1e-6,
        1e-6,
        1e-5,
        20,
        norm_dtype,
        has_allreduce=True,
        has_addend=False,
        device_slot_selection=False,
        slot_bias=0,
        release_dependents=False,
    )
    partials = torch.empty(
        nonlagged_ar_mhc_partials_shape(tokens, hidden, sm_count),
        dtype=torch.float32,
        device=dev,
    )
    out = torch.empty_like(residual)
    post_out = torch.empty(tokens, 4, dtype=torch.float32, device=dev)
    comb_out = torch.empty(tokens, 4, 4, dtype=torch.float32, device=dev)
    y = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)

    runner(
        peer_tbl.data_ptr(),
        0,
        xs[0],
        residual,
        prev_post,
        prev_comb,
        fn,
        scale,
        bias,
        norm_w,
        partials,
        out,
        post_out,
        comb_out,
        y,
        shard_packs=shard_packs,
        payload_ready_region_packs=region_packs,
    )
    torch.cuda.synchronize()

    ref_out, ref_post, ref_comb, ref_y = _nonlagged_reference(
        xs,
        [None] * world_size,
        residual,
        prev_post,
        prev_comb,
        fn,
        scale,
        bias,
        norm_w,
        rms_eps=1e-6,
        hc_eps=1e-6,
        norm_eps=1e-5,
        sinkhorn_iters=20,
    )
    torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=8e-3)
    torch.testing.assert_close(post_out, ref_post, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(comb_out, ref_comb, rtol=1e-3, atol=1e-3)
    y_cos = torch.nn.functional.cosine_similarity(
        y.float().flatten(), ref_y.float().flatten(), dim=0
    ).item()
    assert y_cos > 0.9999
    torch.testing.assert_close(y.float(), ref_y.float(), rtol=2e-2, atol=2e-2)


def test_nonlagged_allreduce_mhc_cuda_graph_replay():
    _sm120_required()
    dev = torch.device("cuda:0")
    hidden = 4096
    tokens = 4
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count

    runner = compile_nonlagged_allreduce_mhc(
        0,
        hidden,
        2,
        0,
        NONLAGGED_AR_MHC_MAX_TOKENS,
        1e-6,
        1e-6,
        1e-5,
        20,
        torch.bfloat16,
        has_allreduce=False,
        has_addend=True,
        device_slot_selection=False,
        release_dependents=True,
    )
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=dev) * 0.25
    addend = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=dev) * 0.25
    residual = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=dev) * 0.25
    prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=dev) * 2.0
    prev_comb = torch.softmax(
        torch.randn(tokens, 4, 4, dtype=torch.float32, device=dev), dim=-1
    )
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=dev) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
    bias = torch.randn(24, dtype=torch.float32, device=dev) * 0.05
    norm_w = torch.ones(hidden, dtype=torch.bfloat16, device=dev)
    partials = torch.empty(
        nonlagged_ar_mhc_partials_shape(NONLAGGED_AR_MHC_MAX_TOKENS, hidden, sm_count),
        dtype=torch.float32,
        device=dev,
    )
    out = torch.empty_like(residual)
    post_out = torch.empty(tokens, 4, dtype=torch.float32, device=dev)
    comb_out = torch.empty(tokens, 4, 4, dtype=torch.float32, device=dev)
    y = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)

    for _ in range(3):
        runner(
            0,
            0,
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            scale,
            bias,
            norm_w,
            partials,
            out,
            post_out,
            comb_out,
            y,
            shard_packs=0,
            input_addend=addend,
        )
    torch.cuda.synchronize()
    expected_out = out.clone()
    expected_y = y.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner(
            0,
            0,
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            scale,
            bias,
            norm_w,
            partials,
            out,
            post_out,
            comb_out,
            y,
            shard_packs=0,
            input_addend=addend,
        )
    out.zero_()
    y.zero_()
    for _ in range(50):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected_out)
    assert torch.equal(y, expected_y)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _live_tp_worker(rank: int, world_size: int, port: int):
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    rt = None
    try:
        rt = PCIeAllReduce.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=dev,
            single_channel=True,
            max_size=4 * 1024 * 1024,
            eager_buffer_bytes=4 * 1024 * 1024,
        )
        channel = rt.for_stream()
        sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
        hidden = 4096
        tokens = 4

        torch.manual_seed(42)
        all_x = [
            torch.randn(tokens, hidden, dtype=torch.bfloat16, device=dev) * 0.25
            for _ in range(world_size)
        ]
        all_add = [
            torch.randn(tokens, hidden, dtype=torch.bfloat16, device=dev) * 0.25
            for _ in range(world_size)
        ]
        residual = (
            torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=dev) * 0.25
        )
        prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=dev) * 2.0
        prev_comb = torch.softmax(
            torch.randn(tokens, 4, 4, dtype=torch.float32, device=dev), dim=-1
        )
        fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=dev) * 0.02
        scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
        bias = torch.randn(24, dtype=torch.float32, device=dev) * 0.05
        norm_w = (
            torch.randn(hidden, dtype=torch.bfloat16, device=dev) * 0.1 + 1.0
        ).contiguous()

        ar_out = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)
        ar_plan = rt.plan(all_x[rank], out=ar_out)
        sess = PreparationSession(device=dev, autotune=False)

        def _prep_ar(st):
            st.bind_input(all_x[rank])
            return PreparedCall(
                run=lambda: st.run_plain(all_x[rank], ar_out), owners=(rt,)
            )

        dist.barrier()
        sess.prepare(
            (
                ar_plan.request(
                    name="ar_plain",
                    prepare_call=_prep_ar,
                ),
            )
        )

        runners = {}
        for has_add in (False, True):
            for dev_sel, sb in ((False, 0), (True, 0), (True, 1)):
                r = compile_nonlagged_allreduce_mhc(
                    rank,
                    hidden,
                    world_size,
                    rank,
                    tokens,
                    1e-6,
                    1e-6,
                    1e-5,
                    20,
                    torch.bfloat16,
                    has_allreduce=True,
                    has_addend=has_add,
                    device_slot_selection=dev_sel,
                    slot_bias=sb,
                    release_dependents=True,
                )
                load_programs(r)
                runners[(has_add, dev_sel, sb)] = r

        partials = torch.empty(
            nonlagged_ar_mhc_partials_shape(tokens, hidden, sm_count),
            dtype=torch.float32,
            device=dev,
        )
        out_plain = torch.empty_like(residual)
        post_plain = torch.empty(tokens, 4, dtype=torch.float32, device=dev)
        comb_plain = torch.empty(tokens, 4, 4, dtype=torch.float32, device=dev)
        y_plain = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)

        out_add = torch.empty_like(residual)
        post_add = torch.empty(tokens, 4, dtype=torch.float32, device=dev)
        comb_add = torch.empty(tokens, 4, 4, dtype=torch.float32, device=dev)
        y_add = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)

        def step():
            # 1) Fused without addend
            p_addr, s_addr, sp, rp, dsel, sb = oneshot_channel_sentinel_params(channel)
            runners[(False, dsel, sb if dsel else 0)](
                p_addr,
                s_addr,
                all_x[rank],
                residual,
                prev_post,
                prev_comb,
                fn,
                scale,
                bias,
                norm_w,
                partials,
                out_plain,
                post_plain,
                comb_plain,
                y_plain,
                shard_packs=sp,
                payload_ready_region_packs=rp,
            )
            # 2) Interleaved standalone OneshotAllReduce on same channel
            rt.all_reduce(all_x[rank], out=ar_out, plan=ar_plan)
            # 3) Fused with addend
            p_addr, s_addr, sp, rp, dsel, sb = oneshot_channel_sentinel_params(channel)
            runners[(True, dsel, sb if dsel else 0)](
                p_addr,
                s_addr,
                all_x[rank],
                residual,
                prev_post,
                prev_comb,
                fn,
                scale,
                bias,
                norm_w,
                partials,
                out_add,
                post_add,
                comb_add,
                y_add,
                shard_packs=sp,
                payload_ready_region_packs=rp,
                input_addend=all_add[rank],
            )

        # Eager warmup + parity
        dist.barrier()
        for _ in range(3):
            step()
        torch.cuda.synchronize()

        ref_p = _nonlagged_reference(
            all_x,
            [None] * world_size,
            residual,
            prev_post,
            prev_comb,
            fn,
            scale,
            bias,
            norm_w,
            rms_eps=1e-6,
            hc_eps=1e-6,
            norm_eps=1e-5,
            sinkhorn_iters=20,
        )
        ref_a = _nonlagged_reference(
            all_x,
            all_add,
            residual,
            prev_post,
            prev_comb,
            fn,
            scale,
            bias,
            norm_w,
            rms_eps=1e-6,
            hc_eps=1e-6,
            norm_eps=1e-5,
            sinkhorn_iters=20,
        )
        torch.testing.assert_close(out_plain, ref_p[0], rtol=1e-2, atol=8e-3)
        torch.testing.assert_close(out_add, ref_a[0], rtol=1e-2, atol=8e-3)
        assert (
            torch.nn.functional.cosine_similarity(
                y_plain.float().flatten(), ref_p[3].float().flatten(), dim=0
            ).item()
            > 0.9999
        )
        torch.testing.assert_close(
            y_plain.float(), ref_p[3].float(), rtol=2e-2, atol=2e-2
        )
        assert (
            torch.nn.functional.cosine_similarity(
                y_add.float().flatten(), ref_a[3].float().flatten(), dim=0
            ).item()
            > 0.9999
        )
        torch.testing.assert_close(
            y_add.float(), ref_a[3].float(), rtol=2e-2, atol=2e-2
        )

        # CUDA graph capture + 20 replays across alternating Lamport slots
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        dist.barrier()
        out_plain.zero_()
        y_plain.zero_()
        out_add.zero_()
        y_add.zero_()
        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_plain, ref_p[0], rtol=1e-2, atol=8e-3)
        torch.testing.assert_close(out_add, ref_a[0], rtol=1e-2, atol=8e-3)
        torch.testing.assert_close(
            y_plain.float(), ref_p[3].float(), rtol=2e-2, atol=2e-2
        )
        assert (
            torch.nn.functional.cosine_similarity(
                y_add.float().flatten(), ref_a[3].float().flatten(), dim=0
            ).item()
            > 0.9999
        )
        torch.testing.assert_close(
            y_add.float(), ref_a[3].float(), rtol=2e-2, atol=2e-2
        )
    finally:
        if rt is not None:
            rt.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("B12X_RUN_PCIE_ONESHOT_TEST") != "1",
    reason="Set B12X_RUN_PCIE_ONESHOT_TEST=1 on a multi-GPU SM120 host to run live TP test",
)
def test_nonlagged_allreduce_mhc_live_pcie_tp2():
    _sm120_required(torch.device("cuda:0"))
    if torch.cuda.device_count() < 2:
        pytest.skip("At least 2 CUDA GPUs required")
    _sm120_required(torch.device("cuda:1"))
    port = _find_free_port()
    mp.spawn(_live_tp_worker, args=(2, port), nprocs=2, join=True)


def test_compile_and_partial_kernel_reject_invalid_geometry() -> None:
    """Public compile_nonlagged_allreduce_mhc and kernel constructors fail closed on bad geometry."""
    from b12x.norm.mhc import compile_nonlagged_allreduce_mhc
    from b12x.norm.mhc._fused_ar_nonlagged import (
        AllReduceMhcNonLaggedPartialKernel,
        NonLaggedGramFinalizeKernel,
    )

    # Invalid hidden sizes (not in NONLAGGED_AR_MHC_HIDDEN_SIZES or not divisible by 32).
    with pytest.raises(ValueError, match="hidden"):
        AllReduceMhcNonLaggedPartialKernel(
            4100, world_size=2, rank=0, tile_m=16, splits=4
        )
    with pytest.raises(ValueError, match="hidden"):
        NonLaggedGramFinalizeKernel(4100, 4, 1e-5, 1e-5, 1e-5, 20, True)
    with pytest.raises(ValueError, match="hidden"):
        compile_nonlagged_allreduce_mhc(
            0, 4100, 2, 0, 16, 1e-5, 1e-5, 1e-5, 20, torch.bfloat16
        )

    # Invalid world_size when has_allreduce=True and has_allreduce=False.
    with pytest.raises(ValueError, match="world_size"):
        AllReduceMhcNonLaggedPartialKernel(
            4096, world_size=5, rank=0, tile_m=16, splits=4
        )
    with pytest.raises(ValueError, match="world_size"):
        compile_nonlagged_allreduce_mhc(
            0, 4096, 5, 0, 16, 1e-5, 1e-5, 1e-5, 20, torch.bfloat16
        )
    with pytest.raises(ValueError, match="world_size"):
        AllReduceMhcNonLaggedPartialKernel(
            4096, world_size=0, rank=0, tile_m=16, splits=4, has_allreduce=False
        )
    # Valid non-allreduce single-rank configuration constructs cleanly.
    kernel = AllReduceMhcNonLaggedPartialKernel(
        4096, world_size=1, rank=0, tile_m=16, splits=4, has_allreduce=False
    )
    assert kernel.world_size == 1
    assert kernel.rank == 0

    # Invalid rank out of [0, world_size).
    for bad_rank in (-1, 2):
        with pytest.raises(ValueError, match="rank"):
            AllReduceMhcNonLaggedPartialKernel(
                4096, world_size=2, rank=bad_rank, tile_m=16, splits=4
            )
        with pytest.raises(ValueError, match="rank"):
            compile_nonlagged_allreduce_mhc(
                0, 4096, 2, bad_rank, 16, 1e-5, 1e-5, 1e-5, 20, torch.bfloat16
            )

    # Invalid splits, sinkhorn_iters, max_tokens, or norm_dtype.
    for bad_splits in (-1, 0, 3):
        with pytest.raises(ValueError, match="splits"):
            AllReduceMhcNonLaggedPartialKernel(
                4096, world_size=2, rank=0, tile_m=16, splits=bad_splits
            )
        with pytest.raises(ValueError, match="splits"):
            NonLaggedGramFinalizeKernel(4096, bad_splits, 1e-5, 1e-5, 1e-5, 20, True)
    for bad_iters in (-1, 0):
        with pytest.raises(ValueError, match="sinkhorn_iters"):
            NonLaggedGramFinalizeKernel(4096, 4, 1e-5, 1e-5, 1e-5, bad_iters, True)
        with pytest.raises(ValueError, match="sinkhorn_iters"):
            compile_nonlagged_allreduce_mhc(
                0, 4096, 2, 0, 16, 1e-5, 1e-5, 1e-5, bad_iters, torch.bfloat16
            )
    for bad_tokens in (0, 129):
        with pytest.raises(ValueError, match="max_tokens"):
            compile_nonlagged_allreduce_mhc(
                0, 4096, 2, 0, bad_tokens, 1e-5, 1e-5, 1e-5, 20, torch.bfloat16
            )
    with pytest.raises(ValueError, match="norm_dtype"):
        compile_nonlagged_allreduce_mhc(
            0, 4096, 2, 0, 16, 1e-5, 1e-5, 1e-5, 20, torch.float16
        )


def test_nonlagged_rmsnorm_cancellation_matches_bf16_oracle():
    """Near-canceling residual streams must not erase the RMSNorm denominator."""
    _sm120_required()
    device = torch.device("cuda:0")
    hidden = 4096
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    runner = compile_nonlagged_allreduce_mhc(
        0,
        hidden,
        1,
        0,
        1,
        1e-6,
        0.0,
        1e-6,
        20,
        torch.bfloat16,
        has_allreduce=False,
        has_addend=False,
        device_slot_selection=False,
    )
    x = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
    residual = torch.zeros((1, 4, hidden), dtype=torch.bfloat16, device=device)
    residual[0, 0, :] = 256.0
    residual[0, 1, :] = -256.0
    residual[0, 1, 0] = -255.0
    prev_post = torch.zeros((1, 4), dtype=torch.float32, device=device)
    prev_comb = (
        torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).contiguous()
    )
    fn = torch.zeros((24, 4 * hidden), dtype=torch.float32, device=device)
    scale = torch.zeros((3,), dtype=torch.float32, device=device)
    bias = torch.zeros((24,), dtype=torch.float32, device=device)
    norm_weight = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    partials = torch.empty(
        nonlagged_ar_mhc_partials_shape(1, hidden, sm_count),
        dtype=torch.float32,
        device=device,
    )
    out = torch.empty_like(residual)
    post_out = torch.empty((1, 4), dtype=torch.float32, device=device)
    comb_out = torch.empty((1, 4, 4), dtype=torch.float32, device=device)
    y = torch.empty((1, hidden), dtype=torch.bfloat16, device=device)

    runner(
        0,
        0,
        x,
        residual,
        prev_post,
        prev_comb,
        fn,
        scale,
        bias,
        norm_weight,
        partials,
        out,
        post_out,
        comb_out,
        y,
        shard_packs=hidden // 8,
    )
    torch.cuda.synchronize(device)

    ref_res, ref_post, ref_comb, ref_y = _nonlagged_reference(
        [x],
        [None],
        residual,
        prev_post,
        prev_comb,
        fn,
        scale,
        bias,
        norm_weight,
        rms_eps=1e-6,
        hc_eps=0.0,
        norm_eps=1e-6,
        sinkhorn_iters=20,
    )
    assert abs(float(ref_y[0, 0].item()) - 63.5) <= 0.5
    torch.testing.assert_close(y, ref_y, rtol=1e-2, atol=0.5)
    assert abs(float(y[0, 0].item()) - 63.5) <= 0.5


def test_nonlagged_workspace_dtype_device_stream_and_sm_budget_guards(monkeypatch):
    """Launcher rejects BF16 workspace, wrong-device stream, and undersized SM budget before launch."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from b12x.norm.mhc import _fused_ar_nonlagged as mod

    compile_nonlagged_allreduce_mhc.cache_clear()

    launched = []
    stream_devices_seen = []
    active_device = [0]

    @contextmanager
    def fake_device_ctx(ordinal: int):
        prev = active_device[0]
        active_device[0] = int(ordinal)
        try:
            yield
        finally:
            active_device[0] = prev

    def fake_compile(kernel, *args, **kwargs):
        return SimpleNamespace(kernel=kernel)

    def fake_run_compiled(compiled, args):
        launched.append((active_device[0], compiled.kernel, args[-1]))

    def fake_stream_resolve(stream_int):
        stream_devices_seen.append((active_device[0], stream_int))
        return ("stream", active_device[0], stream_int)

    monkeypatch.setattr(mod.torch.cuda, "device", fake_device_ctx)
    monkeypatch.setattr(mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(mod, "run_compiled", fake_run_compiled)
    monkeypatch.setattr(mod, "cuda_stream_from_int_or_current", fake_stream_resolve)
    monkeypatch.setattr(
        mod, "current_cuda_stream", lambda: ("compile_stream", active_device[0])
    )
    monkeypatch.setattr(mod, "attach_programs", lambda fn, *progs: fn)
    monkeypatch.setattr(
        mod,
        "_available_sm_count",
        lambda dev, *, stream=None, available_sms=None: (
            128 if available_sms is None else available_sms
        ),
    )
    monkeypatch.setattr(mod.torch.cuda, "get_device_capability", lambda dev: (12, 0))

    # Green Context / low SM budget rejected at eligibility and compile time.
    assert (
        supports_nonlagged_allreduce_mhc(
            torch.device("cuda", 1), 1, 4096, torch.bfloat16, 2, available_sms=8
        )
        is False
    )
    with pytest.raises(ValueError, match="available SMs"):
        compile_nonlagged_allreduce_mhc.__wrapped__(
            1, 4096, 2, 1, 1, 1e-6, 1e-6, 1e-5, 20, torch.bfloat16, available_sms=8
        )

    runner = compile_nonlagged_allreduce_mhc.__wrapped__(
        1, 4096, 2, 1, 1, 1e-6, 1e-6, 1e-5, 20, torch.bfloat16, available_sms=128
    )

    class _FakeTensor:
        def __init__(self, shape, dtype, device, ptr=0x1000, contig=True):
            self.shape = shape
            self.dtype = dtype
            self.device = torch.device(device)
            self._ptr = ptr
            self._contig = contig

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def data_ptr(self):
            return self._ptr

        def is_contiguous(self):
            return self._contig

    dev1 = torch.device("cuda", 1)
    hidden = 4096
    splits = 128
    req = 1 * NONLAGGED_AR_MHC_PARTIAL_COLS * splits
    t_x = _FakeTensor((1, hidden), torch.bfloat16, dev1)
    t_res = _FakeTensor((1, 4, hidden), torch.bfloat16, dev1)
    t_pp = _FakeTensor((1, 4), torch.float32, dev1)
    t_pc = _FakeTensor((1, 4, 4), torch.float32, dev1)
    t_fn = _FakeTensor((24, 4 * hidden), torch.float32, dev1)
    t_sc = _FakeTensor((3,), torch.float32, dev1)
    t_bi = _FakeTensor((24,), torch.float32, dev1)
    t_nw = _FakeTensor((hidden,), torch.bfloat16, dev1)
    t_out = _FakeTensor((1, 4, hidden), torch.bfloat16, dev1)
    t_po = _FakeTensor((1, 4), torch.float32, dev1)
    t_co = _FakeTensor((1, 4, 4), torch.float32, dev1)
    t_y = _FakeTensor((1, hidden), torch.bfloat16, dev1)

    # Aligned BF16 partials with the required element count must fail before launch.
    bad_bf16_partials = _FakeTensor((req,), torch.bfloat16, dev1, ptr=0x2000)
    with pytest.raises(ValueError, match="contiguous torch.float32 partials"):
        runner(
            0x1000,
            0x2000,
            t_x,
            t_res,
            t_pp,
            t_pc,
            t_fn,
            t_sc,
            t_bi,
            t_nw,
            bad_bf16_partials,
            t_out,
            t_po,
            t_co,
            t_y,
            shard_packs=hidden // 8,
        )
    assert launched == []

    good_partials = _FakeTensor((req,), torch.float32, dev1, ptr=0x2000)

    # Correctly shaped contiguous BF16 post_out, non-contiguous comb_out, and
    # undersized y must fail before launching either kernel.
    bad_bf16_post_out = _FakeTensor((1, 4), torch.bfloat16, dev1, ptr=0x3000)
    with pytest.raises(ValueError, match="contiguous torch.float32 post_out"):
        runner(
            0x1000,
            0x2000,
            t_x,
            t_res,
            t_pp,
            t_pc,
            t_fn,
            t_sc,
            t_bi,
            t_nw,
            good_partials,
            t_out,
            bad_bf16_post_out,
            t_co,
            t_y,
            shard_packs=hidden // 8,
        )
    assert launched == []

    bad_noncontig_comb_out = _FakeTensor(
        (1, 4, 4), torch.float32, dev1, ptr=0x3000, contig=False
    )
    with pytest.raises(ValueError, match="contiguous torch.float32 comb_out"):
        runner(
            0x1000,
            0x2000,
            t_x,
            t_res,
            t_pp,
            t_pc,
            t_fn,
            t_sc,
            t_bi,
            t_nw,
            good_partials,
            t_out,
            t_po,
            bad_noncontig_comb_out,
            t_y,
            shard_packs=hidden // 8,
        )
    assert launched == []

    bad_short_y = _FakeTensor((1, hidden - 8), torch.bfloat16, dev1, ptr=0x3000)
    with pytest.raises(ValueError, match="requires y with at least"):
        runner(
            0x1000,
            0x2000,
            t_x,
            t_res,
            t_pp,
            t_pc,
            t_fn,
            t_sc,
            t_bi,
            t_nw,
            good_partials,
            t_out,
            t_po,
            t_co,
            bad_short_y,
            shard_packs=hidden // 8,
        )
    assert launched == []

    # Explicit stream on GPU 0 is rejected for a launcher compiled for GPU 1.
    wrong_stream = SimpleNamespace(device=torch.device("cuda", 0), cuda_stream=0xDEAD)
    with pytest.raises(ValueError, match="got stream on cuda:0"):
        runner(
            0x1000,
            0x2000,
            t_x,
            t_res,
            t_pp,
            t_pc,
            t_fn,
            t_sc,
            t_bi,
            t_nw,
            good_partials,
            t_out,
            t_po,
            t_co,
            t_y,
            shard_packs=hidden // 8,
            stream=wrong_stream,
        )
    assert launched == []

    # Runtime Green Context stream with 8 SMs is rejected before peer wait.
    monkeypatch.setattr(
        mod, "_available_sm_count", lambda dev, *, stream=None, available_sms=None: 8
    )
    with pytest.raises(ValueError, match="exceeds stream SM budget"):
        runner(
            0x1000,
            0x2000,
            t_x,
            t_res,
            t_pp,
            t_pc,
            t_fn,
            t_sc,
            t_bi,
            t_nw,
            good_partials,
            t_out,
            t_po,
            t_co,
            t_y,
            shard_packs=hidden // 8,
        )
    assert launched == []

    # Invoking the GPU 1 launcher while GPU 0 is current resolves the stream under device 1
    # and records the spin-barrier CTA floor for CUDA graph capture.
    from b12x._lib.utils.device import track_capture_min_compute_sms

    monkeypatch.setattr(
        mod, "_available_sm_count", lambda dev, *, stream=None, available_sms=None: 128
    )
    active_device[0] = 0
    with track_capture_min_compute_sms() as captured:
        runner(
            0x1000,
            0x2000,
            t_x,
            t_res,
            t_pp,
            t_pc,
            t_fn,
            t_sc,
            t_bi,
            t_nw,
            good_partials,
            t_out,
            t_po,
            t_co,
            t_y,
            shard_packs=hidden // 8,
        )
    assert captured["min_compute_sms"] == splits
    assert stream_devices_seen == [(1, None)]
    assert [dev for dev, _, _ in launched] == [1, 1]
    assert active_device[0] == 0


def test_nonlagged_cross_device_current_stream_cuda():
    """Launcher compiled for GPU 1 runs cleanly while GPU 0 and a nondefault stream are current."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires >= 2 CUDA devices")
    _sm120_required(torch.device("cuda:1"))
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    hidden = 4096
    sm_count = torch.cuda.get_device_properties(dev1).multi_processor_count
    runner = compile_nonlagged_allreduce_mhc(
        1,
        hidden,
        1,
        0,
        1,
        1e-6,
        1e-6,
        1e-5,
        20,
        torch.bfloat16,
        has_allreduce=False,
        has_addend=False,
        device_slot_selection=False,
    )
    with torch.cuda.device(dev1):
        gen = torch.Generator(device="cpu").manual_seed(1764)
        x = (torch.randn((1, hidden), generator=gen, dtype=torch.bfloat16) * 0.2).to(
            dev1
        )
        residual = (
            torch.randn((1, 4, hidden), generator=gen, dtype=torch.bfloat16) * 0.2
        ).to(dev1)
        prev_post = torch.softmax(torch.randn((1, 4), generator=gen), dim=-1).to(dev1)
        prev_comb = torch.softmax(torch.randn((1, 4, 4), generator=gen), dim=-1).to(
            dev1
        )
        fn = (torch.randn((24, 4 * hidden), generator=gen) * 0.02).to(dev1)
        scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev1)
        bias = (torch.randn((24,), generator=gen) * 0.05).to(dev1)
        norm_weight = (
            torch.randn((hidden,), generator=gen, dtype=torch.bfloat16) * 0.1 + 1.0
        ).to(dev1)
        partials = torch.empty(
            nonlagged_ar_mhc_partials_shape(1, hidden, sm_count),
            dtype=torch.float32,
            device=dev1,
        )
        out = torch.empty_like(residual)
        post_out = torch.empty((1, 4), dtype=torch.float32, device=dev1)
        comb_out = torch.empty((1, 4, 4), dtype=torch.float32, device=dev1)
        y = torch.empty((1, hidden), dtype=torch.bfloat16, device=dev1)

    nondefault_s0 = torch.cuda.Stream(device=dev0)
    with torch.cuda.device(dev0), torch.cuda.stream(nondefault_s0):
        with pytest.raises(ValueError, match="got stream on cuda:0"):
            runner(
                0,
                0,
                x,
                residual,
                prev_post,
                prev_comb,
                fn,
                scale,
                bias,
                norm_weight,
                partials,
                out,
                post_out,
                comb_out,
                y,
                shard_packs=hidden // 8,
                stream=nondefault_s0,
            )
        runner(
            0,
            0,
            x,
            residual,
            prev_post,
            prev_comb,
            fn,
            scale,
            bias,
            norm_weight,
            partials,
            out,
            post_out,
            comb_out,
            y,
            shard_packs=hidden // 8,
        )
    torch.cuda.synchronize(dev1)
    ref_res, ref_post, ref_comb, ref_y = _nonlagged_reference(
        [x],
        [None],
        residual,
        prev_post,
        prev_comb,
        fn,
        scale,
        bias,
        norm_weight,
        rms_eps=1e-6,
        hc_eps=1e-6,
        norm_eps=1e-5,
        sinkhorn_iters=20,
    )
    torch.testing.assert_close(out, ref_res, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(y, ref_y, rtol=2e-2, atol=2e-2)
