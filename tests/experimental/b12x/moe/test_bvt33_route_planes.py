# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Two calls over complementary BVT v3.3 route masks, each with its own FP16 route plane."""

from __future__ import annotations

import os
from contextlib import nullcontext

import pytest
import torch

from b12x.moe._shared.p8.bvt33 import runtime as bvt33_rt
from b12x.moe._shared.p8.bvt33.lut import build_canonical_hyb8k_d2_u16
from b12x.moe._shared.p8.bvt33.ops import N32K64_RATE_IDS, N32K64_RATE_SB_BYTES
from tests.experimental.b12x.moe.test_bvt33_tuning import _make_synthetic_bvt33_runtime

E, H, I, K = 16, 512, 128, 6
CPU = torch.device("cpu")


def _hyb_e4m3_runtime(device, *, experts):
    """Made-up HYB-E4M3 weights that use all six rates and the published table."""
    rng = torch.Generator().manual_seed(1006)
    rates = [N32K64_RATE_IDS[e % len(N32K64_RATE_IDS)] for e in range(experts)]
    tensors = {
        "codebook_lut_u16": torch.from_numpy(build_canonical_hyb8k_d2_u16().copy())
    }
    for name, rows, cols in (("w1", 2 * I, H), ("w2", H, I)):
        sizes = [(rows // 32) * (cols // 64) * N32K64_RATE_SB_BYTES[r] for r in rates]
        ends = torch.tensor(sizes).cumsum(0)
        tensors[f"{name}_codes"] = torch.randint(
            0, 256, (int(ends[-1]),), dtype=torch.uint8, generator=rng
        )
        tensors[f"{name}_expert_offsets"] = ends - torch.tensor(sizes)
        tensors[f"{name}_expert_rates"] = torch.tensor(rates, dtype=torch.uint8)
        scales = 0.0015 + 0.001 * torch.rand((experts, rows), generator=rng)
        tensors[f"{name}_row_scales"] = scales.half()
    meta = {
        "num_experts": str(experts),
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": "0,1,3,5,6,7",
        "rate_k_step": "3,4,5,6,7,8",
        "rate_s_bits": "11,11,11,10,9,8",
    }
    return bvt33_rt.Bvt33Pair8kNativeTPMoE(
        {name: t.to(device) for name, t in tensors.items()},
        meta,
        layer=0,
        tp_rank=0,
        world_size=1,
        device=device,
        topk=K,
        hidden=H,
        intermediate=I,
    )


def _runtime(weights, device, experts):
    if weights == "hyb_e4m3":
        return _hyb_e4m3_runtime(device, experts=experts)
    return _make_synthetic_bvt33_runtime(device, E=experts, H=H, I=I, K=K)


def _cpu_runtime(monkeypatch, weights="pair8k"):
    calls = []

    class Programs:
        ws_fc1 = object()

        def select_w1_n16(self, blocks, sms, device):
            return self.dec_w1_n16  # the real selector's choice off CUDA

        def __getattr__(self, name):
            return lambda *args: calls.append((name, args))

    monkeypatch.setattr(bvt33_rt, "compile_bvt33_programs", lambda *a, **kw: Programs())
    monkeypatch.setattr(bvt33_rt, "current_cuda_stream", lambda: "stream")
    monkeypatch.setattr(bvt33_rt, "_ptr", lambda t: t.data_ptr())
    monkeypatch.setattr(bvt33_rt, "_ptr_addr", int)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    return _runtime(weights, CPU, E), calls


def _planes(rows, device="cpu"):
    # A test allocation can start on any 8-byte boundary, so align each plane by hand.
    raw = torch.zeros((2, rows * K * H + 8), dtype=torch.float16, device=device)
    return [
        row[(-row.data_ptr() % 16) // 2 :][: rows * K * H].view(rows, K, H)
        for row in raw
    ]


@pytest.mark.parametrize("weights_format", ["pair8k", "hyb_e4m3"])
@pytest.mark.parametrize("rows", [2, 8, 16])
def test_each_call_writes_its_own_plane_and_the_input_is_packed_once(
    monkeypatch, rows, weights_format
):
    rt, calls = _cpu_runtime(monkeypatch, weights_format)
    x = torch.zeros((rows, H), dtype=torch.bfloat16)
    ids = torch.zeros((rows, K), dtype=torch.int32)
    weights = torch.ones((rows, K))
    out = torch.zeros((rows, H), dtype=torch.bfloat16)
    scratch = torch.zeros(rt.scratch_specs(CPU, rows)[0].nbytes, dtype=torch.uint8)

    rt(x, weights, ids, out, scratch=scratch)
    single = list(calls)
    calls.clear()

    ready, late = _planes(rows)
    result, fp16 = rt.run_routed_fc1_fc2(
        weights, ids, scratch=scratch, x=x, prepacked_input=False, route_output=ready
    )
    assert fp16 and result is ready
    result, _ = rt.run_routed_fc1_fc2(weights, ids, scratch=scratch, route_output=late)
    assert result is late
    rt.reduce_routes(late, ids, weights, out)

    names = [name for name, _ in calls]
    assert names.count("prep_a") == 1 and names[0] == "prep_a"
    assert names.count("reduce_topk") == 1 and names[-1] == "reduce_topk"
    for plane in (ready, late):
        assert any(plane.data_ptr() in args for _, args in calls[:-1])
    # Only the route plane differs from the reduction of a single call.
    assert single[-1][0] == "reduce_topk"
    assert [str(a) for a in calls[-1][1][1:]] == [str(a) for a in single[-1][1][1:]]


def test_unusable_planes_are_refused(monkeypatch):
    rt, calls = _cpu_runtime(monkeypatch)
    ids = torch.zeros((2, K), dtype=torch.int32)
    scratch = torch.zeros(rt.scratch_specs(CPU, 2)[0].nbytes, dtype=torch.uint8)
    good, _ = _planes(2)
    inside = (
        scratch[(-scratch.data_ptr()) % 16 :][: good.nbytes]
        .view(torch.float16)
        .view(2, K, H)
    )
    for plane, message in (
        (good[:1], "shape"),
        (good.float(), "FP16"),
        (inside, "overlap scratch"),
    ):
        with pytest.raises(ValueError, match=message):
            rt.run_routed_fc1_fc2(None, ids, scratch=scratch, route_output=plane)
    with pytest.raises(ValueError, match="needs x"):
        rt.run_routed_fc1_fc2(None, ids, scratch=scratch, prepacked_input=False)
    with pytest.raises(ValueError, match="topk_weights"):
        rt.reduce_routes(
            good, ids, torch.ones((2, 1)), torch.zeros((2, H), dtype=torch.bfloat16)
        )
    assert not calls


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU",
)
@pytest.mark.parametrize("rows", [2, 4, 8, 16])
@pytest.mark.parametrize("weights_format", ["pair8k", "hyb_e4m3"])
def test_two_masked_calls_match_one_call_cuda(rows, weights_format):
    dev = torch.device("cuda:0")
    rt = _runtime(weights_format, dev, 32)
    rng = torch.Generator().manual_seed(927)
    x = (torch.randn((rows, H), generator=rng) * 0.2).bfloat16().to(dev)
    ids = torch.rand((rows, 32), generator=rng).topk(K).indices.int().to(dev)
    weights = torch.rand((rows, K), generator=rng).softmax(-1).to(dev)
    is_ready = (torch.rand((rows, K), generator=rng) < 0.7).to(dev)
    scratch = torch.empty(
        rt.scratch_specs(dev, rows)[0].nbytes, dtype=torch.uint8, device=dev
    )

    scratch.fill_(0x7F)
    expected = rt(x, weights, ids, scratch=scratch).clone()
    scratch.fill_(0x5A)
    ready, late = _planes(rows, dev)
    none = torch.full_like(ids, -1)
    rt.run_routed_fc1_fc2(
        weights,
        torch.where(is_ready, ids, none),
        scratch=scratch,
        x=x,
        prepacked_input=False,
        route_output=ready,
    )
    rt.run_routed_fc1_fc2(
        weights, torch.where(is_ready, none, ids), scratch=scratch, route_output=late
    )
    late.view(torch.int16)[is_ready] = ready.view(torch.int16)[is_ready]
    out = torch.empty_like(x)
    rt.reduce_routes(late, ids, weights, out)
    assert is_ready.any() and not is_ready.all()
    assert torch.isfinite(expected).all() and expected.any(dim=1).all()
    assert torch.equal(out, expected)
