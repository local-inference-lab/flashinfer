# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for BVT33 external stream pool, multi-atom runtime, and world_size=1 Pre/Post-FFN."""

from __future__ import annotations

import pathlib

import pytest
import torch

from b12x.decode import (
    DecodeLayerQuery,
    TUNING as DECODE_TUNING,
    TrellisMXPostFfnKernel,
    TrellisMXPreFfnKernel,
    compute_trellismx_decode_scratch_layout,
)
from b12x.decode._tile_ar import validate_decode_geometry
from b12x.moe._shared.p8.bvt33 import (
    BVT33_MULTI_ATOM_PROGRAM_FACTORY,
    BVT33_PROGRAM_FACTORY,
    Bvt33DualAtomDecodeKernel,
    Bvt33Pair8kMultiAtomTPMoE,
    Bvt33Pair8kNativeTPMoE,
    bvt33_capacity_scratch_nbytes,
)
from b12x.moe._shared.p8.bvt33.dual_atom_decode import (
    BVT33_DUAL_SYNC_WORDS,
    _bvt33_dual_atom_scratch_layout,
    dual_atom_decode_smem_u32,
)
from b12x.moe._shared.p8.bvt33.lut import CODEC_CONTRACT_PAIR_E4M3_V1
from b12x.moe._shared.p8.bvt33.ops import N32K64_RATE_SB_BYTES
from b12x.moe._shared.p8.bvt33.runtime import _bvt33_scratch_layout
from b12x.moe.fused_moe import ExecutionCapacity, plan_execution
from b12x.moe.fused_moe.trellismx_p8 import (
    Bvt33Pair8kMultiAtomTPMoE as ReexportedMultiAtom,
    bvt33_attachment,
    prepare_bvt33_external_experts,
    trellismx_p8_attachment,
)

BVT33_RATES = (0, 1, 3, 5, 6, 7)


def _make_cpu_bvt33_atom(
    *,
    experts: int = 16,
    hidden: int = 512,
    inter_local: int = 256,
    topk: int = 4,
    external_stream_pool: bool = True,
    tile_layout: str = "hyb_n32k64",
    sign_xor_mode: str = "hash_msb_d2",
    tp_rank: int = 0,
    world_size: int = 2,
    rates: list[int] | None = None,
    scale_seed: int = 100,
    include_codes_when_external: bool = False,
) -> tuple[Bvt33Pair8kNativeTPMoE, dict[str, str]]:
    g = torch.Generator().manual_seed(scale_seed)
    rate_list = (
        list(rates)
        if rates is not None
        else [BVT33_RATES[e % len(BVT33_RATES)] for e in range(experts)]
    )
    tensors: dict[str, torch.Tensor] = {
        "w1_expert_rates": torch.tensor(rate_list, dtype=torch.uint8),
        "w2_expert_rates": torch.tensor(rate_list, dtype=torch.uint8),
        "w1_row_scales": (
            torch.rand((experts, 2 * inter_local), generator=g, dtype=torch.float32)
            * 0.1
            + 0.01
        ).to(torch.float16),
        "w2_row_scales": (
            torch.rand((experts, hidden), generator=g, dtype=torch.float32) * 0.1 + 0.01
        ).to(torch.float16),
    }
    if not external_stream_pool or include_codes_when_external:
        n_k64_w1 = hidden // 64
        n_n32_w1 = (2 * inter_local) // 32
        n_k64_w2 = inter_local // 64
        n_n32_w2 = hidden // 32
        w1_offs, w2_offs = [], []
        c1, c2 = 0, 0
        for r in rate_list:
            sb = N32K64_RATE_SB_BYTES[r]
            w1_offs.append(c1)
            w2_offs.append(c2)
            c1 += n_n32_w1 * n_k64_w1 * sb
            c2 += n_n32_w2 * n_k64_w2 * sb
        tensors["w1_codes"] = torch.zeros((max(c1, 16),), dtype=torch.uint8)
        tensors["w2_codes"] = torch.zeros((max(c2, 16),), dtype=torch.uint8)
        tensors["w1_expert_offsets"] = torch.tensor(w1_offs, dtype=torch.int64)
        tensors["w2_expert_offsets"] = torch.tensor(w2_offs, dtype=torch.int64)
    meta = {
        "schema": "bvt33-pair8k-e4m3-tp2.v1",
        "codec_contract": CODEC_CONTRACT_PAIR_E4M3_V1,
        "activation": "silu",
        "gated": "1",
        "sign_xor_mode": sign_xor_mode,
        "tile_layout": tile_layout,
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter_local),
        "tp_size": str(world_size),
        "rank": str(tp_rank),
        "layer": "0",
    }
    rt = Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=tp_rank,
        world_size=world_size,
        device=torch.device("cpu"),
        topk=topk,
        hidden=hidden,
        intermediate=inter_local,
        tile_layout=tile_layout,
        sign_xor_mode=sign_xor_mode,
        external_stream_pool=external_stream_pool,
    )
    return rt, meta


def test_bvt33_pure_cutedsl_dual_atom_file_hygiene():
    bvt_dir = (
        pathlib.Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/moe/_shared/p8/bvt33"
    )
    dual_file = bvt_dir / "dual_atom_decode.py"
    assert dual_file.is_file()
    txt = dual_file.read_text()
    assert "import ctypes" not in txt and "from ctypes" not in txt
    assert "load_inline" not in txt
    assert "b33_ld_global_i64" in txt
    assert "require_min_compute_sms" in txt
    assert ReexportedMultiAtom is Bvt33Pair8kMultiAtomTPMoE


def test_bvt33_single_atom_external_stream_pool_contract():
    rt, meta = _make_cpu_bvt33_atom(external_stream_pool=True)
    assert rt.is_external_stream_pool is True
    assert rt.external_stream_pool is True
    assert rt.program_spec.external_stream_pool is True
    assert rt.num_atoms == 1
    assert rt.hidden_size == 512
    assert rt.inter_local == 256
    assert rt.total_inter == 256
    assert rt.num_experts == 16
    assert rt.lut_u16.dtype == torch.uint16
    assert rt.lut_u16.numel() == 4096

    # Default offsets initialized to -1 (inactive sentinel) in int64.
    assert rt.w1_expert_offsets.dtype == torch.int64
    assert rt.w2_expert_offsets.dtype == torch.int64
    assert bool((rt.w1_expert_offsets == -1).all())
    assert bool((rt.w2_expert_offsets == -1).all())

    # resident_nbytes excludes external pool (constant before & after binding 16 MiB slab).
    base_resident = rt.resident_nbytes
    assert "w1_codes" not in rt.persistent_tensors
    assert "w2_codes" not in rt.persistent_tensors
    pool = torch.empty((16 * 1024 * 1024,), dtype=torch.uint8)
    rt.bind_external_stream_pool(pool)
    assert rt.w1_codes.data_ptr() == pool.data_ptr()
    assert rt.w2_codes.data_ptr() == pool.data_ptr()
    assert rt.w1_codes.numel() == pool.numel()
    assert rt.resident_nbytes == base_resident

    # 64-bit offsets > 4 GiB stored without truncation.
    off_gt_4g = (1 << 32) + 4096
    off_65g = (65 << 30) - 4096
    rt.w1_expert_offsets[0] = off_gt_4g
    rt.w2_expert_offsets[0] = off_65g
    assert int(rt.w1_expert_offsets[0].item()) == off_gt_4g
    assert int(rt.w2_expert_offsets[0].item()) == off_65g

    # Resident runtime rejects bind_external_stream_pool.
    rt_res, _ = _make_cpu_bvt33_atom(external_stream_pool=False)
    assert rt_res.is_external_stream_pool is False
    assert "w1_codes" in rt_res.persistent_tensors
    with pytest.raises(ValueError, match="external_stream_pool=True"):
        rt_res.bind_external_stream_pool(pool)

    # Rejects odd-sized or non-contiguous pools.
    with pytest.raises(ValueError, match="even-sized"):
        rt.bind_external_stream_pool(torch.empty((17,), dtype=torch.uint8))
    with pytest.raises(ValueError, match="contiguous"):
        rt.bind_external_stream_pool(torch.empty((32, 32), dtype=torch.uint8).t())

    # Resident scratch layout untouched (no d_masked_ids when include_masked_ids=False).
    offs_res, req_res = _bvt33_scratch_layout(16, 512, 256, 4, 16)
    offs_ext, req_ext = _bvt33_scratch_layout(
        16, 512, 256, 4, 16, include_masked_ids=True
    )
    assert "d_masked_ids" not in offs_res
    assert "d_masked_ids" in offs_ext
    assert req_ext > req_res

    # External attachment C=1
    prepared = prepare_bvt33_external_experts(rt, meta, top_k=4)
    att = bvt33_attachment(prepared)
    assert att is not None
    assert att is trellismx_p8_attachment(prepared)
    assert att.runtime is rt
    assert att.resident_nbytes == rt.resident_nbytes
    assert att.programs[0] == BVT33_PROGRAM_FACTORY
    att.check_runtime()
    # Mutating offsets in-place and rebinding pool keeps attachment valid.
    rt.w1_expert_offsets.fill_(-1)
    rt.w1_expert_offsets[1] = off_gt_4g
    rt.bind_external_stream_pool(torch.empty((8 * 1024 * 1024,), dtype=torch.uint8))
    att.check_runtime()


def test_bvt33_multi_atom_contract_and_external_attachment():
    a0, _ = _make_cpu_bvt33_atom(
        experts=384,
        hidden=4096,
        inter_local=768,
        topk=6,
        external_stream_pool=True,
        tp_rank=0,
        world_size=2,
        scale_seed=11,
    )
    a1, _ = _make_cpu_bvt33_atom(
        experts=384,
        hidden=4096,
        inter_local=768,
        topk=6,
        external_stream_pool=True,
        tp_rank=1,
        world_size=2,
        scale_seed=22,
    )
    assert not torch.equal(a0.w1_row_scales, a1.w1_row_scales)
    assert not torch.equal(a0.w2_row_scales, a1.w2_row_scales)
    assert torch.equal(a0.w1_expert_rates, a1.w1_expert_rates)

    multi = Bvt33Pair8kMultiAtomTPMoE([a0, a1])
    assert multi.num_atoms == 2
    assert multi.atoms == (a0, a1)
    assert multi.hidden_size == 4096
    assert multi.inter_local == 768
    assert multi.total_inter == 1536
    assert multi.intermediate == 1536
    assert multi.num_experts == 384
    assert multi.topk == 6
    assert multi.is_external_stream_pool is True
    assert multi.w1_offsets_atoms == (a0.w1_expert_offsets, a1.w1_expert_offsets)
    assert multi.w2_offsets_atoms == (a0.w2_expert_offsets, a1.w2_expert_offsets)
    assert multi.w1_scales_atoms == (a0.w1_row_scales, a1.w1_row_scales)
    assert multi.w2_scales_atoms == (a0.w2_row_scales, a1.w2_row_scales)
    assert multi.lut_u16.dtype == torch.uint16
    assert multi.lut_u16.numel() == 4096
    assert multi._dual_sync_buf.shape == (BVT33_DUAL_SYNC_WORDS,)
    assert bool((multi._dual_sync_buf == 0).all())

    # SM120 SMEM ceiling for DS-4.1 geometry.
    smem_bytes = dual_atom_decode_smem_u32(4096, 768, 4096) * 4
    assert smem_bytes <= 99 * 1024
    kern = Bvt33DualAtomDecodeKernel(
        experts=384, topk=6, hidden=4096, inter=768, sign_xor_mode="hash_msb_d2"
    )
    assert kern.smem_bytes == smem_bytes
    assert kern.target_ctas_per_sm >= 4

    # Zero-copy external pool bind updates BOTH atoms and does not inflate resident_nbytes.
    res_before = multi.resident_nbytes
    pool = torch.empty((32 * 1024 * 1024,), dtype=torch.uint8)
    multi.bind_external_stream_pool(pool)
    assert a0.w1_codes.data_ptr() == pool.data_ptr()
    assert a0.w2_codes.data_ptr() == pool.data_ptr()
    assert a1.w1_codes.data_ptr() == pool.data_ptr()
    assert a1.w2_codes.data_ptr() == pool.data_ptr()
    assert multi.resident_nbytes == res_before

    # Scratch sizing covers both dual-atom decode and single-atom prefill.
    spec = multi.program_spec
    assert spec.num_atoms == 2
    assert spec.intermediate == 768
    assert spec.external_stream_pool is True
    specs_pos = multi.scratch_specs(torch.device("cpu"), 16)
    specs_kw = multi.scratch_specs(torch.device("cpu"), max_tokens=16)
    specs_tok = multi.scratch_specs(torch.device("cpu"), tokens=16)
    assert specs_pos[0].nbytes == specs_kw[0].nbytes == specs_tok[0].nbytes
    assert specs_pos[0].nbytes == bvt33_capacity_scratch_nbytes(spec, 16)
    dual_offs, dual_req = _bvt33_dual_atom_scratch_layout(384, 4096, 768, 6, 16)
    assert specs_pos[0].nbytes >= dual_req
    # Verify non-overlapping dual-atom scratch regions.
    spans = sorted((off, off + nb, name) for name, (off, nb) in dual_offs.items())
    for (_, end_prev, _), (start_cur, _, _) in zip(spans, spans[1:]):
        assert start_cur >= end_prev
        assert start_cur % 256 == 0

    scratch = torch.empty((specs_pos[0].nbytes,), dtype=torch.uint8)
    views = multi.scratch_views(16, scratch)
    assert tuple(views["packed_a"].shape) == (16, 4096)
    assert tuple(views["scale_flat"].shape) == (16, 4096 // 32)
    assert tuple(views["route_output"].shape) == (16, 6, 4096)
    assert views["p8_input_mode"] == "bvt32_h128"
    assert views["fp16_route_output"] is True

    # Attachment + planning contract without CUDA execution.
    prepared = prepare_bvt33_external_experts(multi, top_k=6, routed_scaling_factor=1.0)
    att = bvt33_attachment(prepared)
    assert att is not None
    assert att is trellismx_p8_attachment(prepared)
    assert att.runtime is multi
    assert att.contract.intermediate_size == 1536
    assert att.contract.hidden_size == 4096
    assert att.contract.num_experts == 384
    assert att.contract.top_k == 6
    assert att.resident_nbytes == multi.resident_nbytes
    assert att.programs[0] == BVT33_MULTI_ATOM_PROGRAM_FACTORY
    att.check_runtime()

    # Single-atom Bvt33Pair8kMultiAtomTPMoE([a0]) works cleanly with prepare_bvt33_external_experts.
    multi1 = Bvt33Pair8kMultiAtomTPMoE([a0])
    assert multi1.num_atoms == 1
    assert multi1.w1_expert_offsets is a0.w1_expert_offsets
    assert multi1.w2_expert_offsets is a0.w2_expert_offsets
    prep_m1 = prepare_bvt33_external_experts(multi1, top_k=6)
    att_m1 = bvt33_attachment(prep_m1)
    assert att_m1 is not None
    assert att_m1.runtime is multi1
    assert att_m1.programs[0] == BVT33_MULTI_ATOM_PROGRAM_FACTORY
    att_m1.check_runtime()

    # In-place 64-bit offsets update (C=2 contiguous atom layout).
    base_gt_4g = (1 << 32) + 8192
    w1_nb = 3686400
    atom_nb = w1_nb + 1843200
    multi.w1_offsets_atoms[0][5] = base_gt_4g
    multi.w2_offsets_atoms[0][5] = base_gt_4g + w1_nb
    multi.w1_offsets_atoms[1][5] = base_gt_4g + atom_nb
    multi.w2_offsets_atoms[1][5] = base_gt_4g + atom_nb + w1_nb
    assert int(a0.w1_expert_offsets[5].item()) == base_gt_4g
    assert int(a1.w2_expert_offsets[5].item()) == base_gt_4g + atom_nb + w1_nb
    att.check_runtime()

    # plan_execution builds a valid Plan with BVT33_MULTI_ATOM_PROGRAM_FACTORY compile job
    # and populates num_atoms, external_stream_pool, and dual_atom_max_m on Bvt33Query.
    plan = plan_execution(
        experts=prepared, capacity=ExecutionCapacity(max_tokens=16, top_k=6)
    )
    assert plan is not None
    assert plan.query.intermediate_size == 1536
    assert plan.query.num_atoms == 2
    assert plan.query.external_stream_pool is True
    assert plan.query.dual_atom_max_m == 4

    # Distinct declaration keys: dual-atom (num_atoms=2, inter_local=768) vs single-atom
    # resident (num_atoms=1, intermediate=1536) and external_stream_pool=True vs False.
    from b12x.moe._shared.p8.bvt33.tuning import BVT33_TUNING

    a_single_res, meta_single_res = _make_cpu_bvt33_atom(
        experts=384,
        hidden=4096,
        inter_local=1536,
        topk=6,
        external_stream_pool=False,
        world_size=1,
    )
    a_single_ext, _ = _make_cpu_bvt33_atom(
        experts=384,
        hidden=4096,
        inter_local=1536,
        topk=6,
        external_stream_pool=True,
        world_size=1,
    )
    from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_bvt32_experts

    plan_res = plan_execution(
        experts=prepare_trellismx_bvt32_experts(a_single_res, meta_single_res, top_k=6),
        capacity=ExecutionCapacity(max_tokens=16, top_k=6),
    )
    plan_ext = plan_execution(
        experts=prepare_bvt33_external_experts(a_single_ext, top_k=6),
        capacity=ExecutionCapacity(max_tokens=16, top_k=6),
    )
    enc_multi = BVT33_TUNING.encode_query(plan.query)
    enc_res = BVT33_TUNING.encode_query(plan_res.query)
    enc_ext = BVT33_TUNING.encode_query(plan_ext.query)
    assert enc_multi != enc_res
    assert enc_multi != enc_ext
    assert enc_res != enc_ext


def test_bvt33_multi_atom_rejects_mismatched_atoms():
    a0, _ = _make_cpu_bvt33_atom(external_stream_pool=True, rates=[1] * 16)
    a1_diff_rates, _ = _make_cpu_bvt33_atom(external_stream_pool=True, rates=[3] * 16)
    with pytest.raises(ValueError, match="w1_expert_rates"):
        Bvt33Pair8kMultiAtomTPMoE([a0, a1_diff_rates])

    a1_diff_inter, _ = _make_cpu_bvt33_atom(
        external_stream_pool=True, inter_local=128, rates=[1] * 16
    )
    with pytest.raises(ValueError, match="intermediate"):
        Bvt33Pair8kMultiAtomTPMoE([a0, a1_diff_inter])

    a1_res, _ = _make_cpu_bvt33_atom(external_stream_pool=False, rates=[1] * 16)
    with pytest.raises(ValueError, match="external_stream_pool"):
        Bvt33Pair8kMultiAtomTPMoE([a0, a1_res])

    with pytest.raises(ValueError, match="external_stream_pool=True"):
        prepare_bvt33_external_experts(a1_res, top_k=4)

    with pytest.raises(ValueError, match="top_k"):
        prepare_bvt33_external_experts(a0, top_k=6)

    with pytest.raises(ValueError, match="routed_scaling_factor"):
        prepare_bvt33_external_experts(a0, top_k=4, routed_scaling_factor=2.5)
    with pytest.raises(ValueError, match="routed_scaling_factor"):
        prepare_bvt33_external_experts(a0, top_k=4, routed_scaling_factor=float("nan"))


def test_bvt33_dual_atom_kernel_geometry_validation():
    for kwargs, match in (
        ({"experts": 0}, "experts"),
        ({"experts": 513}, "experts"),
        ({"topk": 0}, "topk"),
        ({"hidden": 64}, "hidden"),
        ({"hidden": 192}, "hidden"),
        ({"hidden": 16512}, "hidden"),
        ({"inter": 32}, "inter"),
        ({"inter": 96}, "inter"),
    ):
        with pytest.raises(ValueError, match=match):
            Bvt33DualAtomDecodeKernel(**kwargs)


def test_bvt33_multi_atom_honors_config_arm_m0_and_zero_alloc_route_fallback(
    monkeypatch,
):
    from b12x.moe._shared.p8.bvt33.tuning import Bvt33LaunchConfig

    a0, _ = _make_cpu_bvt33_atom(
        experts=16, hidden=512, inter_local=256, topk=4, external_stream_pool=True
    )
    a1, _ = _make_cpu_bvt33_atom(
        experts=16, hidden=512, inter_local=256, topk=4, external_stream_pool=True
    )
    multi = Bvt33Pair8kMultiAtomTPMoE([a0, a1], dual_atom_max_m=4)

    # Empty batch M=0 returns empty FP16 view without launching any kernels.
    empty_ids = torch.empty((0, 4), dtype=torch.int32)
    empty_wts = torch.empty((0, 4), dtype=torch.float32)
    tiny_scratch = torch.empty((256,), dtype=torch.uint8)
    r_single, is_fp16_s = a0.run_routed_fc1_fc2(
        empty_wts, empty_ids, scratch=tiny_scratch
    )
    assert r_single.shape == (0, 4, 512) and r_single.dtype == torch.float16
    assert is_fp16_s is True
    r_multi, is_fp16_m = multi.run_routed_fc1_fc2(
        empty_wts, empty_ids, scratch=tiny_scratch
    )
    assert r_multi.shape == (0, 4, 512) and r_multi.dtype == torch.float16
    assert is_fp16_m is True

    # Explicit config.arm overrides dual-atom dispatch even when 1 <= M <= dual_atom_max_m.
    events: list[str] = []

    def fake_dual(*args, **kwargs):
        events.append("dual")
        return args[3]

    def fake_atom_call(idx):
        def _fn(*args, **kwargs):
            events.append(f"atom{idx}:{kwargs.get('config')}")
            return args[3]

        return _fn

    monkeypatch.setattr(multi, "_launch_dual_atom", fake_dual)
    monkeypatch.setattr(a0, "_run_chunk", fake_atom_call(0))
    monkeypatch.setattr(a1, "_run_chunk", fake_atom_call(1))

    m = 4
    x = torch.zeros((m, 512), dtype=torch.bfloat16)
    ids = torch.zeros((m, 4), dtype=torch.int32)
    wts = torch.full((m, 4), 0.25, dtype=torch.float32)
    out = torch.empty((m, 512), dtype=torch.bfloat16)
    scratch = torch.empty(
        (multi.scratch_specs(torch.device("cpu"), 8)[0].nbytes,), dtype=torch.uint8
    )

    for cfg in (None, Bvt33LaunchConfig(arm="auto"), Bvt33LaunchConfig(arm="dec_n16")):
        events.clear()
        multi(x, wts, ids, out, scratch=scratch, config=cfg)
        assert events == ["dual"]

    for cfg in (Bvt33LaunchConfig(arm="m16_4w"), Bvt33LaunchConfig(arm="m16_8w")):
        events.clear()
        multi(x, wts, ids, out, scratch=scratch, config=cfg)
        assert len(events) == 2
        assert events[0].startswith("atom0:") and events[1].startswith("atom1:")

    # Verify M * topk > 128 disables dual-atom in lockstep with _is_dual_atom_decode_eligible.
    a0_k6, _ = _make_cpu_bvt33_atom(
        experts=16, hidden=512, inter_local=256, topk=6, external_stream_pool=True
    )
    a1_k6, _ = _make_cpu_bvt33_atom(
        experts=16, hidden=512, inter_local=256, topk=6, external_stream_pool=True
    )
    multi_k6 = Bvt33Pair8kMultiAtomTPMoE([a0_k6, a1_k6], dual_atom_max_m=32)
    assert multi_k6._can_use_dual_atom_kernel(21) is True  # 21 * 6 = 126 <= 128
    assert multi_k6._can_use_dual_atom_kernel(22) is False  # 22 * 6 = 132 > 128
    with pytest.raises(ValueError, match="M \\* topk <= 128"):
        multi_k6(
            torch.zeros((22, 512), dtype=torch.bfloat16),
            torch.full((22, 6), 1.0 / 6.0, dtype=torch.float32),
            torch.zeros((22, 6), dtype=torch.int32),
            torch.empty((22, 512), dtype=torch.bfloat16),
            scratch=torch.empty(
                (multi_k6.scratch_specs(torch.device("cpu"), 22)[0].nbytes,),
                dtype=torch.uint8,
            ),
            force_dual_atom=True,
        )

    # _launch_dual_atom must fail closed when topk_weights=None and per_route_out=False.
    monkeypatch.setattr(
        multi_k6, "_require_dual_program", lambda _spec: (object(), 1, ())
    )
    with pytest.raises(ValueError, match="topk_weights"):
        multi_k6._launch_dual_atom(
            x,
            None,
            torch.zeros((m, 6), dtype=torch.int32),
            out,
            scratch=torch.empty(
                (multi_k6.scratch_specs(torch.device("cpu"), m)[0].nbytes,),
                dtype=torch.uint8,
            ),
            per_route_out=False,
        )

    # Fallback run_routed_fc1_fc2 writes directly into scratch without dynamic allocation.
    m_fb = 6
    ids_fb = torch.zeros((m_fb, 4), dtype=torch.int32)
    wts_fb = torch.full((m_fb, 4), 0.25, dtype=torch.float32)
    scratch_fb = torch.empty(
        (multi.scratch_specs(torch.device("cpu"), m_fb)[0].nbytes,), dtype=torch.uint8
    )

    def fake_a0_chunk(*args, **kwargs):
        out_buf = args[3]
        assert out_buf is not None
        out_buf.fill_(1.5)
        return out_buf

    def fake_a1_routed(*args, **kwargs):
        return torch.full((m_fb, 4, 512), 2.0, dtype=torch.float16), True

    monkeypatch.setattr(a0, "_run_chunk", fake_a0_chunk)
    monkeypatch.setattr(a1, "run_routed_fc1_fc2", fake_a1_routed)
    route_out, fp16_flag = multi.run_routed_fc1_fc2(wts_fb, ids_fb, scratch=scratch_fb)
    assert fp16_flag is True
    assert route_out.shape == (m_fb, 4, 512) and route_out.dtype == torch.float16
    s_lo = scratch_fb.data_ptr()
    s_hi = s_lo + scratch_fb.numel()
    assert s_lo <= route_out.data_ptr() < s_hi
    assert float(route_out[0, 0, 0].item()) == pytest.approx(3.5)


def test_trellismx_p8_does_not_eagerly_import_bvt33_runtime():
    import subprocess
    import sys

    code = (
        "import sys; "
        "import b12x.moe.fused_moe.trellismx_p8 as m; "
        "assert 'b12x.moe._shared.p8.bvt33.runtime' not in sys.modules; "
        "cls = getattr(m, 'Bvt33Pair8kMultiAtomTPMoE'); "
        "assert cls.__name__ == 'Bvt33Pair8kMultiAtomTPMoE'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_trellismx_pre_post_ffn_world_size_1_bf16_norm_contracts():
    validate_decode_geometry(
        backend="trellismx_p8",
        hidden_size=4096,
        experts=384,
        top_k=6,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=768,
        world_size=1,
        rank=0,
        max_tokens=16,
        p8_input_mode="bf16_norm",
    )
    pre = TrellisMXPreFfnKernel(
        hidden_size=4096,
        experts=384,
        top_k=6,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=768,
        world_size=1,
        rank=0,
        max_tokens=16,
        p8_input_mode="bf16_norm",
    )
    post = TrellisMXPostFfnKernel(
        hidden_size=4096,
        experts=384,
        top_k=6,
        local_groups=2,
        rank_dim=1024,
        shared_inter=768,
        world_size=1,
        rank=0,
        max_tokens=16,
        direct_bf16_output=True,
    )
    assert pre.transport == "bypass"
    assert pre.p8_input_mode == "bf16_norm"
    assert post.transport == "bypass"
    assert post.direct_bf16_output is True

    layout_pre = pre.scratch_layout()
    layout_post = post.scratch_layout()
    assert layout_pre == layout_post
    layout_fn = compute_trellismx_decode_scratch_layout(
        max_tokens=16,
        hidden_size=4096,
        experts=384,
        top_k=6,
        local_groups=2,
        rank_dim=1024,
        shared_inter=768,
    )
    assert layout_pre == layout_fn

    scratch = torch.zeros((layout_pre.total_bytes,), dtype=torch.uint8)
    ffn_view = layout_pre.ffn_norm_view(scratch, rows=4, hidden_size=4096)
    assert ffn_view.dtype == torch.bfloat16
    assert tuple(ffn_view.shape) == (4, 4096)
    assert ffn_view.data_ptr() == scratch.data_ptr() + layout_pre.y_ffn_norm_off

    q = DecodeLayerQuery(
        backend="trellismx_p8",
        hidden_size=4096,
        experts=384,
        top_k=6,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=768,
        world_size=1,
        rank=0,
        max_tokens=16,
        p8_input_mode="bf16_norm",
        direct_bf16_output=True,
    )
    DECODE_TUNING.validate_query(q, None)
    assert DECODE_TUNING.query_schema_version == 25
    cfg = DECODE_TUNING.default_config(q, None)
    assert cfg.transport == "bypass"
    DECODE_TUNING.validate_config(q, cfg, None)

    for bad_backend in ("w4a8", "w4a8_ffn", "bvt33", "bvt33_ffn"):
        with pytest.raises(ValueError, match="direct_bf16_output"):
            DECODE_TUNING.validate_query(
                DecodeLayerQuery(
                    backend=bad_backend,
                    hidden_size=4096,
                    inter_local=576,
                    experts=384,
                    top_k=6,
                    local_groups=2,
                    rank_dim=1024,
                    group_width=4096,
                    shared_inter=768,
                    world_size=1,
                    rank=0,
                    max_tokens=16,
                    direct_bf16_output=True,
                ),
                None,
            )
