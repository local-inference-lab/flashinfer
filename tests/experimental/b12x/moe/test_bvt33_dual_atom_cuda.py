# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120/SM121 CUDA tests for BVT33 external stream pool and dual-atom decode kernel."""

from __future__ import annotations

import subprocess

import pytest
import torch

from b12x.moe._shared.p8.bvt33 import (
    Bvt33DualAtomDecodeKernel,
    Bvt33Pair8kMultiAtomTPMoE,
    Bvt33Pair8kNativeTPMoE,
    bvt33_capacity_scratch_nbytes,
)
from b12x.moe._shared.p8.bvt33.lut import CODEC_CONTRACT_PAIR_E4M3_V1
from b12x.moe._shared.p8.bvt33.ops import N32K64_RATE_SB_BYTES

BVT33_RATES = (0, 1, 3, 5, 6, 7)


def _is_sm12x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 12


def _bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    au = a.to(torch.bfloat16).view(torch.uint16).to(torch.int32)
    bu = b.to(torch.bfloat16).view(torch.uint16).to(torch.int32)
    # Ordered integer mapping for IEEE-754 sign-magnitude BF16 values.
    ao = torch.where((au & 0x8000) != 0, 0x8000 - (au & 0x7FFF), au + 0x8000)
    bo = torch.where((bu & 0x8000) != 0, 0x8000 - (bu & 0x7FFF), bu + 0x8000)
    return int((ao - bo).abs().max().item())


def _build_synthetic_n32k64_atom_payload(
    *,
    experts: int,
    hidden: int,
    inter_local: int,
    rates: list[int],
    seed: int,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n_k64_w1 = hidden // 64
    n_n32_w1 = (2 * inter_local) // 32
    n_k64_w2 = inter_local // 64
    n_n32_w2 = hidden // 32
    w1_chunks, w2_chunks = [], []
    w1_offs, w2_offs = [], []
    c1, c2 = 0, 0
    for r in rates:
        sb = N32K64_RATE_SB_BYTES[r]
        nb1 = n_n32_w1 * n_k64_w1 * sb
        nb2 = n_n32_w2 * n_k64_w2 * sb
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), generator=g, dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), generator=g, dtype=torch.uint8))
        c1 += nb1
        c2 += nb2
    return {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w1_row_scales": (
            torch.rand((experts, 2 * inter_local), generator=g, dtype=torch.float32)
            * 0.08
            + 0.01
        ).to(torch.float16),
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": (
            torch.rand((experts, hidden), generator=g, dtype=torch.float32) * 0.08
            + 0.01
        ).to(torch.float16),
    }


def _meta_n32k64(
    *,
    experts: int,
    hidden: int,
    inter_local: int,
    tp_rank: int = 0,
    world_size: int = 2,
) -> dict[str, str]:
    return {
        "schema": "bvt33-pair8k-e4m3-tp2.v1",
        "codec_contract": CODEC_CONTRACT_PAIR_E4M3_V1,
        "activation": "silu",
        "gated": "1",
        "sign_xor_mode": "hash_msb_d2",
        "tile_layout": "hyb_n32k64",
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter_local),
        "tp_size": str(world_size),
        "rank": str(tp_rank),
        "layer": "0",
    }


@pytest.mark.skipif(not _is_sm12x(), reason="Requires SM120/SM121 GPU")
def test_bvt33_external_pool_64bit_offsets_gt_4gib():
    """Verify 64-bit byte offsets > 4 GiB into an external pool match resident 0-ULP."""
    dev = torch.device("cuda", torch.cuda.current_device())
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    pool_bytes = (1 << 32) + 64 * 1024 * 1024  # 4.0625 GiB
    if free_bytes < pool_bytes + 2 * 1024**3:
        pytest.skip(f"Need >= 6.1 GiB free VRAM for >4 GiB pool test, got {free_bytes}")

    experts, hidden, inter_local, topk = 12, 1024, 256, 4
    rates = [BVT33_RATES[e % len(BVT33_RATES)] for e in range(experts)]
    payload = _build_synthetic_n32k64_atom_payload(
        experts=experts,
        hidden=hidden,
        inter_local=inter_local,
        rates=rates,
        seed=7001,
    )
    meta = _meta_n32k64(experts=experts, hidden=hidden, inter_local=inter_local)

    rt_res = Bvt33Pair8kNativeTPMoE(
        payload,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter_local,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        use_pdl=True,
    )
    rt_ext = Bvt33Pair8kNativeTPMoE(
        {
            "w1_expert_rates": payload["w1_expert_rates"],
            "w2_expert_rates": payload["w2_expert_rates"],
            "w1_row_scales": payload["w1_row_scales"],
            "w2_row_scales": payload["w2_row_scales"],
        },
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter_local,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        use_pdl=True,
        external_stream_pool=True,
    )

    pool = torch.empty((pool_bytes,), dtype=torch.uint8, device=dev)
    try:
        base_gt_4g = (1 << 32) + 4096
        w1_nbytes = int(payload["w1_codes"].numel())
        w2_nbytes = int(payload["w2_codes"].numel())
        w2_base = ((base_gt_4g + w1_nbytes + 4095) // 4096) * 4096
        assert w2_base + w2_nbytes <= pool_bytes
        pool[base_gt_4g : base_gt_4g + w1_nbytes].copy_(payload["w1_codes"])
        pool[w2_base : w2_base + w2_nbytes].copy_(payload["w2_codes"])

        rt_ext.bind_external_stream_pool(pool)
        rt_ext.w1_expert_offsets.copy_(
            payload["w1_expert_offsets"].to(dev) + base_gt_4g
        )
        rt_ext.w2_expert_offsets.copy_(payload["w2_expert_offsets"].to(dev) + w2_base)
        assert int(rt_ext.w1_expert_offsets.min().item()) > (1 << 32)

        for m, force_regime in ((1, 0), (16, 1), (160, 2)):
            g = torch.Generator(device=dev).manual_seed(9000 + m)
            x = torch.randn((m, hidden), generator=g, dtype=torch.bfloat16, device=dev)
            ids = torch.stack(
                [
                    torch.randperm(experts, generator=g, device=dev)[:topk]
                    for _ in range(m)
                ]
            ).to(torch.int32)
            wts = torch.softmax(
                torch.randn((m, topk), generator=g, dtype=torch.float32, device=dev),
                dim=-1,
            )
            scr_res = torch.empty(
                (bvt33_capacity_scratch_nbytes(rt_res.program_spec, m),),
                dtype=torch.uint8,
                device=dev,
            )
            scr_ext = torch.empty(
                (bvt33_capacity_scratch_nbytes(rt_ext.program_spec, m),),
                dtype=torch.uint8,
                device=dev,
            )
            y_res = rt_res(x, wts, ids, scratch=scr_res, force_regime=force_regime)
            y_ext = rt_ext(x, wts, ids, scratch=scr_ext, force_regime=force_regime)
            torch.cuda.synchronize(dev)
            if force_regime < 2:
                assert torch.equal(y_res, y_ext), (
                    f"Non-zero diff at M={m}, regime={force_regime}"
                )
            else:
                assert _bf16_max_ulp(y_res, y_ext) <= 2
    finally:
        del pool
        torch.cuda.empty_cache()


@pytest.mark.skipif(not _is_sm12x(), reason="Requires SM120/SM121 GPU")
def test_bvt33_dual_atom_kernel_parity_and_prefill():
    """Verify single-launch dual-atom kernel parity across M=1..128 + prefill M=256."""
    dev = torch.device("cuda", torch.cuda.current_device())
    experts, hidden, inter_local, topk = 18, 1024, 256, 6
    rates = [BVT33_RATES[e % len(BVT33_RATES)] for e in range(experts)]
    p0 = _build_synthetic_n32k64_atom_payload(
        experts=experts, hidden=hidden, inter_local=inter_local, rates=rates, seed=101
    )
    p1 = _build_synthetic_n32k64_atom_payload(
        experts=experts, hidden=hidden, inter_local=inter_local, rates=rates, seed=202
    )
    assert not torch.equal(p0["w1_row_scales"], p1["w1_row_scales"])
    assert not torch.equal(p0["w2_row_scales"], p1["w2_row_scales"])

    m0 = _meta_n32k64(
        experts=experts, hidden=hidden, inter_local=inter_local, tp_rank=0
    )
    m1 = _meta_n32k64(
        experts=experts, hidden=hidden, inter_local=inter_local, tp_rank=1
    )

    a0 = Bvt33Pair8kNativeTPMoE(
        p0,
        m0,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter_local,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        use_pdl=True,
    )
    a1 = Bvt33Pair8kNativeTPMoE(
        p1,
        m1,
        layer=0,
        tp_rank=1,
        world_size=2,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter_local,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        use_pdl=True,
    )
    multi = Bvt33Pair8kMultiAtomTPMoE([a0, a1])

    max_m = 256
    scratch_dual = torch.empty(
        (multi.scratch_specs(dev, max_m)[0].nbytes,), dtype=torch.uint8, device=dev
    )
    scratch_ref = torch.empty(
        (bvt33_capacity_scratch_nbytes(a0.program_spec, max_m),),
        dtype=torch.uint8,
        device=dev,
    )

    for m in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        g = torch.Generator(device=dev).manual_seed(5000 + m)
        x = (
            torch.randn((m, hidden), generator=g, dtype=torch.bfloat16, device=dev)
            * 0.5
        )
        ids = torch.stack(
            [torch.randperm(experts, generator=g, device=dev)[:topk] for _ in range(m)]
        ).to(torch.int32)
        wts = torch.softmax(
            torch.randn((m, topk), generator=g, dtype=torch.float32, device=dev), dim=-1
        )

        y_ref = (
            a0(x, wts, ids, scratch=scratch_ref).float()
            + a1(x, wts, ids, scratch=scratch_ref).float()
        ).to(torch.bfloat16)
        y_multi = multi(x, wts, ids, scratch=scratch_dual)
        torch.cuda.synchronize(dev)
        cos = float(
            torch.nn.functional.cosine_similarity(
                y_multi.float().flatten(), y_ref.float().flatten(), dim=0
            ).item()
        )
        mean_abs = float((y_multi.float() - y_ref.float()).abs().mean().item())
        max_abs = float((y_multi.float() - y_ref.float()).abs().max().item())
        assert cos >= 0.99998 and mean_abs <= 1e-2 and max_abs <= 0.25, (
            f"Multi-atom mismatch at M={m}: cos={cos:.6f}, mean_abs={mean_abs:.5f}, max_abs={max_abs:.5f}"
        )

    # Verify explicit config.arm="m16_4w" at M=4 bypasses dual-atom and matches dual-atom output.
    from b12x.moe._shared.p8.bvt33.tuning import Bvt33LaunchConfig

    g4 = torch.Generator(device=dev).manual_seed(5004)
    x4 = torch.randn((4, hidden), generator=g4, dtype=torch.bfloat16, device=dev) * 0.5
    ids4 = torch.stack(
        [torch.randperm(experts, generator=g4, device=dev)[:topk] for _ in range(4)]
    ).to(torch.int32)
    wts4 = torch.softmax(
        torch.randn((4, topk), generator=g4, dtype=torch.float32, device=dev), dim=-1
    )
    y_dual_4 = multi(
        x4, wts4, ids4, scratch=scratch_dual, config=Bvt33LaunchConfig(arm="dec_n16")
    )
    cfg_m16_4 = Bvt33LaunchConfig(arm="m16_4w")
    y_m16_4 = multi(x4, wts4, ids4, scratch=scratch_dual, config=cfg_m16_4)
    y_m16_4_ref = (
        a0(x4, wts4, ids4, scratch=scratch_ref, config=cfg_m16_4).float()
        + a1(x4, wts4, ids4, scratch=scratch_ref, config=cfg_m16_4).float()
    ).to(torch.bfloat16)
    torch.cuda.synchronize(dev)
    cos_m16_ref = float(
        torch.nn.functional.cosine_similarity(
            y_m16_4.float().flatten(), y_m16_4_ref.float().flatten(), dim=0
        ).item()
    )
    assert cos_m16_ref >= 0.99998, (
        f"Explicit m16_4w vs per-atom m16_4w ref mismatch at M=4: cos={cos_m16_ref:.6f}"
    )
    cos_arm = float(
        torch.nn.functional.cosine_similarity(
            y_dual_4.float().flatten(), y_m16_4.float().flatten(), dim=0
        ).item()
    )
    assert cos_arm >= 0.999, (
        f"Explicit m16_4w vs dual-atom mismatch at M=4: cos={cos_arm:.6f}"
    )

    # Verify M=0 empty batch and zero-allocation M=8 run_routed_fc1_fc2 fallback on CUDA.
    empty_ids = torch.empty((0, topk), dtype=torch.int32, device=dev)
    empty_wts = torch.empty((0, topk), dtype=torch.float32, device=dev)
    r0_empty, fp16_e = multi.run_routed_fc1_fc2(
        empty_wts, empty_ids, scratch=scratch_dual
    )
    assert (
        r0_empty.shape == (0, topk, hidden)
        and r0_empty.dtype == torch.float16
        and fp16_e
    )

    m8 = 8
    g8 = torch.Generator(device=dev).manual_seed(5008)
    x8 = torch.randn((m8, hidden), generator=g8, dtype=torch.bfloat16, device=dev) * 0.5
    ids8 = torch.stack(
        [torch.randperm(experts, generator=g8, device=dev)[:topk] for _ in range(m8)]
    ).to(torch.int32)
    wts8 = torch.softmax(
        torch.randn((m8, topk), generator=g8, dtype=torch.float32, device=dev), dim=-1
    )
    # Prepack input into scratch_dual using a0's prep_a, then compare per-route sum.
    a0._run_chunk(
        x8,
        ids8,
        None,
        None,
        scratch=scratch_dual,
        prepacked_input=False,
        per_route_out=True,
    )
    r_fb, is_fp16 = multi.run_routed_fc1_fc2(
        wts8, ids8, scratch=scratch_dual, prepacked_input=True
    )
    torch.cuda.synchronize(dev)
    assert is_fp16 is True
    assert r_fb.shape == (m8, topk, hidden) and r_fb.dtype == torch.float16
    s_lo = scratch_dual.data_ptr()
    s_hi = s_lo + scratch_dual.numel()
    assert s_lo <= r_fb.data_ptr() < s_hi
    y_from_routes = (r_fb.float() * wts8.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    y_ref8 = (
        a0(x8, wts8, ids8, scratch=scratch_ref).float()
        + a1(x8, wts8, ids8, scratch=scratch_ref).float()
    ).to(torch.bfloat16)
    cos_r = float(
        torch.nn.functional.cosine_similarity(
            y_from_routes.float().flatten(), y_ref8.float().flatten(), dim=0
        ).item()
    )
    assert cos_r >= 0.99998, (
        f"Zero-alloc run_routed_fc1_fc2 M=8 mismatch: cos={cos_r:.6f}"
    )

    # Verify per_route_out=True with topk_weights=None and R=96 > 64 (past 256B d_meta tail)
    # executes cleanly on exact-sized dual-atom scratch without OOB weight loads.
    from b12x.moe._shared.p8.bvt33.dual_atom_decode import (
        _bvt33_dual_atom_scratch_layout,
    )

    m16 = 16
    multi16 = Bvt33Pair8kMultiAtomTPMoE([a0, a1], dual_atom_max_m=m16)
    offs16, exact_dual_nb = _bvt33_dual_atom_scratch_layout(
        experts, hidden, inter_local, topk, m16
    )
    scratch_exact = torch.empty((exact_dual_nb,), dtype=torch.uint8, device=dev)
    ro_off16, ro_nb16 = offs16["route_output"]
    route_buf16 = (
        scratch_exact[ro_off16 : ro_off16 + ro_nb16]
        .view(torch.float16)
        .view(m16, topk, hidden)
    )
    g16 = torch.Generator(device=dev).manual_seed(5016)
    x16 = (
        torch.randn((m16, hidden), generator=g16, dtype=torch.bfloat16, device=dev)
        * 0.5
    )
    ids16 = torch.stack(
        [torch.randperm(experts, generator=g16, device=dev)[:topk] for _ in range(m16)]
    ).to(torch.int32)
    wts16 = torch.softmax(
        torch.randn((m16, topk), generator=g16, dtype=torch.float32, device=dev), dim=-1
    )
    r16 = multi16._launch_dual_atom(
        x16,
        None,
        ids16,
        route_buf16,
        scratch=scratch_exact,
        prepacked_input=False,
        per_route_out=True,
    )
    torch.cuda.synchronize(dev)
    assert r16.shape == (m16, topk, hidden)
    y16_from_routes = (r16.float() * wts16.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    y16_dual_ref = multi16(
        x16, wts16, ids16, scratch=scratch_exact, force_dual_atom=True
    )
    torch.cuda.synchronize(dev)
    cos_dual_16 = float(
        torch.nn.functional.cosine_similarity(
            y16_from_routes.float().flatten(), y16_dual_ref.float().flatten(), dim=0
        ).item()
    )
    assert cos_dual_16 >= 0.99998, (
        f"Dual-atom per_route_out topk_weights=None R=96 vs dual-atom mismatch: "
        f"cos={cos_dual_16:.6f}"
    )
    y16_ref = (
        a0(x16, wts16, ids16, scratch=scratch_ref).float()
        + a1(x16, wts16, ids16, scratch=scratch_ref).float()
    ).to(torch.bfloat16)
    cos_16 = float(
        torch.nn.functional.cosine_similarity(
            y16_from_routes.float().flatten(), y16_ref.float().flatten(), dim=0
        ).item()
    )
    assert cos_16 >= 0.999, (
        f"Dual-atom per_route_out topk_weights=None R=96 vs single-atom mismatch: "
        f"cos={cos_16:.6f}"
    )


@pytest.mark.skipif(not _is_sm12x(), reason="Requires SM120/SM121 GPU")
def test_bvt33_dual_atom_hit_miss_two_pass_and_early_exit():
    """Verify two-pass hit/miss overlap and 100%-hit early-exit zero-write preservation."""
    dev = torch.device("cuda", torch.cuda.current_device())
    experts, hidden, inter_local, topk = 18, 1024, 256, 6
    rates = [BVT33_RATES[e % len(BVT33_RATES)] for e in range(experts)]
    p0 = _build_synthetic_n32k64_atom_payload(
        experts=experts, hidden=hidden, inter_local=inter_local, rates=rates, seed=303
    )
    p1 = _build_synthetic_n32k64_atom_payload(
        experts=experts, hidden=hidden, inter_local=inter_local, rates=rates, seed=404
    )
    m0 = _meta_n32k64(
        experts=experts, hidden=hidden, inter_local=inter_local, tp_rank=0
    )
    m1 = _meta_n32k64(
        experts=experts, hidden=hidden, inter_local=inter_local, tp_rank=1
    )

    a0 = Bvt33Pair8kNativeTPMoE(
        {
            "w1_expert_rates": p0["w1_expert_rates"],
            "w2_expert_rates": p0["w2_expert_rates"],
            "w1_row_scales": p0["w1_row_scales"],
            "w2_row_scales": p0["w2_row_scales"],
        },
        m0,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter_local,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        use_pdl=True,
        external_stream_pool=True,
    )
    a1 = Bvt33Pair8kNativeTPMoE(
        {
            "w1_expert_rates": p1["w1_expert_rates"],
            "w2_expert_rates": p1["w2_expert_rates"],
            "w1_row_scales": p1["w1_row_scales"],
            "w2_row_scales": p1["w2_row_scales"],
        },
        m1,
        layer=0,
        tp_rank=1,
        world_size=2,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter_local,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        use_pdl=True,
        external_stream_pool=True,
    )
    multi = Bvt33Pair8kMultiAtomTPMoE([a0, a1])

    # Pack [atom0_w1 | atom0_w2 | atom1_w1 | atom1_w2] per expert in a single pool slab.
    n_k64_w1 = hidden // 64
    n_n32_w1 = (2 * inter_local) // 32
    n_k64_w2 = inter_local // 64
    n_n32_w2 = hidden // 32
    pool_chunks: list[torch.Tensor] = []
    full_w1_0, full_w2_0, full_w1_1, full_w2_1 = [], [], [], []
    cur = 0
    for e in range(experts):
        sb = N32K64_RATE_SB_BYTES[rates[e]]
        nb1 = n_n32_w1 * n_k64_w1 * sb
        nb2 = n_n32_w2 * n_k64_w2 * sb
        o1_0 = int(p0["w1_expert_offsets"][e].item())
        o2_0 = int(p0["w2_expert_offsets"][e].item())
        o1_1 = int(p1["w1_expert_offsets"][e].item())
        o2_1 = int(p1["w2_expert_offsets"][e].item())
        full_w1_0.append(cur)
        full_w2_0.append(cur + nb1)
        full_w1_1.append(cur + nb1 + nb2)
        full_w2_1.append(cur + 2 * nb1 + nb2)
        pool_chunks.extend(
            [
                p0["w1_codes"][o1_0 : o1_0 + nb1],
                p0["w2_codes"][o2_0 : o2_0 + nb2],
                p1["w1_codes"][o1_1 : o1_1 + nb1],
                p1["w2_codes"][o2_1 : o2_1 + nb2],
            ]
        )
        cur += 2 * (nb1 + nb2)
    pool = torch.cat(pool_chunks).to(dev).contiguous()
    multi.bind_external_stream_pool(pool)

    w1_0_t = torch.tensor(full_w1_0, dtype=torch.int64, device=dev)
    w2_0_t = torch.tensor(full_w2_0, dtype=torch.int64, device=dev)
    w1_1_t = torch.tensor(full_w1_1, dtype=torch.int64, device=dev)
    w2_1_t = torch.tensor(full_w2_1, dtype=torch.int64, device=dev)

    m = 4
    g = torch.Generator(device=dev).manual_seed(777)
    x = torch.randn((m, hidden), generator=g, dtype=torch.bfloat16, device=dev) * 0.5
    ids = torch.stack(
        [torch.randperm(experts, generator=g, device=dev)[:topk] for _ in range(m)]
    ).to(torch.int32)
    wts = torch.softmax(
        torch.randn((m, topk), generator=g, dtype=torch.float32, device=dev), dim=-1
    )
    scratch = torch.empty(
        (multi.scratch_specs(dev, m)[0].nbytes,), dtype=torch.uint8, device=dev
    )

    # Single-pass reference (all experts resident).
    a0.w1_expert_offsets.copy_(w1_0_t)
    a0.w2_expert_offsets.copy_(w2_0_t)
    a1.w1_expert_offsets.copy_(w1_1_t)
    a1.w2_expert_offsets.copy_(w2_1_t)
    y_single = multi(x, wts, ids, scratch=scratch, skip_negative_offsets=True)

    # 100%-hit Pass 2 early-exit: all offsets = -1, accumulate_output=True -> bit-exact preservation.
    sentinel_out = y_single.clone()
    a0.w1_expert_offsets.fill_(-1)
    a0.w2_expert_offsets.fill_(-1)
    a1.w1_expert_offsets.fill_(-1)
    a1.w2_expert_offsets.fill_(-1)
    multi(
        x,
        wts,
        ids,
        sentinel_out,
        scratch=scratch,
        accumulate_output=True,
        skip_negative_offsets=True,
    )
    torch.cuda.synchronize(dev)
    assert torch.equal(sentinel_out, y_single)

    # Empty n_routes=0 launch of Bvt33MaskInactiveRoutesKernel must be a safe no-op.
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe._shared.p8.bvt33.dual_atom_decode import (
        compile_bvt33_mask_inactive_program,
    )
    from b12x.moe._shared.p8.bvt33.runtime import _ptr
    from cutlass.cutlass_dsl import Int32

    mask_prog = compile_bvt33_mask_inactive_program(experts, True, ordinal=dev.index)
    out_ids_empty = torch.full((4,), 99, dtype=torch.int32, device=dev)
    mask_prog(
        _ptr(ids),
        _ptr(a0.w1_expert_offsets),
        _ptr(a0.w2_expert_offsets),
        _ptr(out_ids_empty),
        Int32(0),
        current_cuda_stream(),
    )
    torch.cuda.synchronize(dev)
    assert bool((out_ids_empty == 99).all())

    # Two-pass split: even experts = Pass 1 hits, odd experts = Pass 2 misses.
    hit_mask = (torch.arange(experts, device=dev) % 2) == 0
    neg = torch.full((experts,), -1, dtype=torch.int64, device=dev)

    a0.w1_expert_offsets.copy_(torch.where(hit_mask, w1_0_t, neg))
    a0.w2_expert_offsets.copy_(torch.where(hit_mask, w2_0_t, neg))
    a1.w1_expert_offsets.copy_(torch.where(hit_mask, w1_1_t, neg))
    a1.w2_expert_offsets.copy_(torch.where(hit_mask, w2_1_t, neg))
    y_two = torch.empty((m, hidden), dtype=torch.bfloat16, device=dev)
    multi(
        x,
        wts,
        ids,
        y_two,
        scratch=scratch,
        accumulate_output=False,
        skip_negative_offsets=True,
    )

    a0.w1_expert_offsets.copy_(torch.where(~hit_mask, w1_0_t, neg))
    a0.w2_expert_offsets.copy_(torch.where(~hit_mask, w2_0_t, neg))
    a1.w1_expert_offsets.copy_(torch.where(~hit_mask, w1_1_t, neg))
    a1.w2_expert_offsets.copy_(torch.where(~hit_mask, w2_1_t, neg))
    multi(
        x,
        wts,
        ids,
        y_two,
        scratch=scratch,
        accumulate_output=True,
        skip_negative_offsets=True,
    )
    torch.cuda.synchronize(dev)
    cos_two = float(
        torch.nn.functional.cosine_similarity(
            y_two.float().flatten(), y_single.float().flatten(), dim=0
        ).item()
    )
    mean_two = float((y_two.float() - y_single.float()).abs().mean().item())
    max_two = float((y_two.float() - y_single.float()).abs().max().item())
    assert cos_two >= 0.99995 and mean_two <= 1e-2 and max_two <= 0.25, (
        f"Two-pass hit/miss mismatch: cos={cos_two:.6f}, mean={mean_two:.5f}, max={max_two:.5f}"
    )


@pytest.mark.skipif(not _is_sm12x(), reason="Requires SM120/SM121 GPU")
def test_bvt33_dual_atom_zero_spills_cuobjdump(tmp_path, monkeypatch):
    """Verify Bvt33DualAtomDecodeKernel compiles with 0 B stack frame / 0 spills."""
    import b12x._lib.compiler as b12x_comp
    from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe._shared.p8.bvt32.runtime import _fake_ptrs
    from cutlass.cutlass_dsl import Int32
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    cache_dir = tmp_path / "bvt33_dual_atom_cubin"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()
    try:
        kern = Bvt33DualAtomDecodeKernel(
            experts=384,
            topk=6,
            hidden=4096,
            inter=768,
            apply_h128_in=True,
            apply_h128_mid=True,
            gated=True,
            activation="silu",
            clamp_scale=10.0,
            lut_entries=4096,
            per_rate_lut=False,
            sign_xor_mode="hash_msb_d2",
            use_noalloc=True,
            use_pdl=True,
        )
        args = _fake_ptrs(25) + (Int32(0), Int32(0), Int32(1), current_cuda_stream())
        b12x_compile(
            kern,
            *args,
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={kern.max_rregcount}",
            compile_spec=KernelCompileSpec.from_key(
                "tests.bvt33_dual_atom_zero_spills", 1, (384, 6, 4096, 768)
            ),
        )
        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) >= 1
        cubin_count = 0
        for obj in objs:
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
                cubin_count += 1
                cubin_path = tmp_path / f"{obj.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
                assert "STACK:0" in res, f"Unexpected stack spill in {obj.name}:\n{res}"
        assert cubin_count >= 1
    finally:
        b12x_comp.clear_compile_cache()
