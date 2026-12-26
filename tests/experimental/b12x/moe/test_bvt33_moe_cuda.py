# SPDX-License-Identifier: Apache-2.0
"""Unit and SM120/SM121 CUDA tests for Pure-CuTeDSL BVT v3.3 PAIR8K MoE runtime."""

from __future__ import annotations

import pathlib

import pytest
import torch

from b12x.moe._shared.p8.bvt33.ops import P8K_RATE_SB_BYTES
from b12x.moe._shared.p8.bvt33.lut import (
    CODEC_CONTRACT_PAIR_E4M3_V1,
    PAIR8K_RESERVED_RATE_IDS,
    build_canonical_pair8k_u16,
    codebook_lut_sha256,
    pair8k_lut_sha256,
    validate_codebook_lut_u16,
    validate_pair8k_lut_u16,
)
from b12x.moe._shared.p8.bvt33.runtime import (
    Bvt33Pair8kNativeTPMoE,
    Bvt33ProgramSpec,
    _bvt33_scratch_layout,
    bvt33_capacity_scratch_nbytes,
    compile_bvt33_programs,
)
from b12x.moe.fused_moe.trellismx_p8 import (
    prepare_trellismx_bvt32_experts,
    trellismx_p8_attachment,
)

BVT33_RATES = (0, 1, 3, 5, 6, 7)


def _is_sm12x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 12


def _make_synthetic_bvt33_runtime(
    *,
    experts: int = 10,
    hidden: int = 512,
    inter: int = 256,
    topk: int = 4,
    device: torch.device,
    use_pdl: bool = False,
    activation: str = "silu",
    swiglu_limit: float = 10.0,
    sign_xor_mode: str = "pair_msb",
    lut_tensor: torch.Tensor | None = None,
    rates_list: list[int] | None = None,
    regime1_max_m: int = 1024,
    deterministic_prefill: bool = False,
    dec_w1_pre_expand_x: bool = False,
) -> tuple[Bvt33Pair8kNativeTPMoE, dict[str, str]]:
    """Build a compact mixed-rate BVT v3.3 PAIR8K runtime covering all 5 rates."""
    torch.manual_seed(4321)
    n_k128_w1 = hidden // 128
    n_n16_w1 = (2 * inter) // 16
    n_k128_w2 = inter // 128
    n_n16_w2 = hidden // 16

    rates = (
        list(rates_list)
        if rates_list is not None
        else [BVT33_RATES[e % len(BVT33_RATES)] for e in range(experts)]
    )
    w1_chunks, w2_chunks = [], []
    w1_offs, w2_offs = [], []
    c1, c2 = 0, 0
    for r in rates:
        sb = P8K_RATE_SB_BYTES[r]
        nb1 = n_n16_w1 * n_k128_w1 * sb
        nb2 = n_n16_w2 * n_k128_w2 * sb
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), dtype=torch.uint8))
        c1 += nb1
        c2 += nb2

    tensors = {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w1_row_scales": torch.ones((experts, 2 * inter), dtype=torch.float16) * 0.05,
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16) * 0.05,
    }
    if lut_tensor is not None:
        tensors["codebook_lut_u16"] = lut_tensor
    meta = {
        "schema": "bvt33-pair8k-e4m3-tp2.v1",
        "codec_contract": CODEC_CONTRACT_PAIR_E4M3_V1,
        "activation": activation,
        "sign_xor_mode": sign_xor_mode,
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=device,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        activation=activation,
        swiglu_limit=swiglu_limit,
        sign_xor_mode=sign_xor_mode,
        use_pdl=use_pdl,
        dec_w1_pre_expand_x=dec_w1_pre_expand_x,
        regime1_max_m=regime1_max_m,
        deterministic_prefill=deterministic_prefill,
    )
    return rt, meta


def test_bvt33_pure_cutedsl_and_canonical_lut():
    bvt_dir = (
        pathlib.Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/moe/_shared/p8/bvt33"
    )
    assert bvt_dir.is_dir()
    for p in bvt_dir.iterdir():
        assert p.suffix not in (".cu", ".cuh", ".so", ".cpp", ".o")
        if p.suffix == ".py":
            txt = p.read_text()
            assert "import ctypes" not in txt and "from ctypes" not in txt
            assert "load_inline" not in txt

    lut = build_canonical_pair8k_u16()
    assert lut.shape == (4096,)
    assert lut.nbytes == 8192


def test_bvt33_contracts_bounds_alphabet_and_scratch_guards(monkeypatch):
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt_mod

    cpu = torch.device("cpu")

    def _min_tensors(experts: int = 8, hidden: int = 512, inter: int = 256):
        return {
            "w1_codes": torch.zeros((64,), dtype=torch.uint8),
            "w1_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
            "w1_expert_rates": torch.ones((experts,), dtype=torch.uint8),
            "w1_row_scales": torch.ones((experts, 2 * inter), dtype=torch.float16),
            "w2_codes": torch.zeros((64,), dtype=torch.uint8),
            "w2_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
            "w2_expert_rates": torch.ones((experts,), dtype=torch.uint8),
            "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16),
        }

    # Static SMEM / geometry / swiglu_limit validation.
    for kwargs, match in (
        (
            {"experts": 513, "hidden": 512, "inter": 256, "swiglu_limit": 10.0},
            "experts <= 512",
        ),
        (
            {"experts": 8, "hidden": 8320, "inter": 256, "swiglu_limit": 10.0},
            "hidden <= 8192",
        ),
        (
            {"experts": 8, "hidden": 576, "inter": 256, "swiglu_limit": 10.0},
            "hidden % 128 == 0",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 4224, "swiglu_limit": 10.0},
            "intermediate <= 4096",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 192, "swiglu_limit": 10.0},
            "intermediate % 128 == 0",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 256, "swiglu_limit": -1.0},
            r"swiglu_limit >= 0.0",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            Bvt33Pair8kNativeTPMoE(
                _min_tensors(kwargs["experts"], kwargs["hidden"], kwargs["inter"]),
                {"num_experts": str(kwargs["experts"])},
                layer=0,
                tp_rank=0,
                world_size=2,
                device=cpu,
                topk=4,
                hidden=kwargs["hidden"],
                intermediate=kwargs["inter"],
                swiglu_limit=kwargs["swiglu_limit"],
            )

    # Prepared bundle stamps e4m3 alphabet consistently and passes check_owner.
    rt = Bvt33Pair8kNativeTPMoE(
        _min_tensors(8, 512, 256),
        {"num_experts": "8", "tp_size": "2", "rank": "0", "layer": "0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=4,
        hidden=512,
        intermediate=256,
        regime1_max_m=256,
    )
    bundle = prepare_trellismx_bvt32_experts(
        rt, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=4
    )
    att = trellismx_p8_attachment(bundle)
    assert att is not None and att.runtime is rt
    assert att.contract.alphabet == "e4m3"
    assert bundle._impl.representation.value.trellis_alphabet == "e4m3"

    # _bvt33_scratch_layout respects custom regime1_max_m and rejects OOB scratch_views / force_regime=1.
    offs_small, _ = _bvt33_scratch_layout(8, 512, 256, 4, 512, regime1_max_m=256)
    offs_large, _ = _bvt33_scratch_layout(8, 512, 256, 4, 512, regime1_max_m=512)
    assert offs_small["route_output"][1] == 256 * 4 * 512 * 2
    assert offs_large["route_output"][1] == 512 * 4 * 512 * 2

    dummy_scratch = torch.empty(
        bvt33_capacity_scratch_nbytes(rt.program_spec, 512), dtype=torch.uint8
    )
    with pytest.raises(ValueError, match="regime1_max_m"):
        rt.scratch_views(512, dummy_scratch)

    with pytest.raises(ValueError, match="regime1_max_m"):
        rt._run_chunk(
            torch.zeros((512, 512), dtype=torch.bfloat16),
            torch.zeros((512, 4), dtype=torch.int32),
            torch.ones((512, 4), dtype=torch.float32),
            None,
            scratch=dummy_scratch,
            prepacked_input=False,
            per_route_out=False,
            force_regime=1,
        )

    with pytest.raises(ValueError, match="does not support per_route_out"):
        rt._run_chunk(
            torch.zeros((512, 512), dtype=torch.bfloat16),
            torch.zeros((512, 4), dtype=torch.int32),
            None,
            None,
            scratch=dummy_scratch,
            prepacked_input=False,
            per_route_out=True,
            force_regime=2,
        )

    # compile_bvt33_programs forwards ordinal and gates need_prefill on spec.regime1_max_m.
    seen: list[tuple[bool, int]] = []
    monkeypatch.setattr(
        bvt33_rt_mod,
        "_compile_bvt33_bundle",
        lambda *args, **kwargs: (
            seen.append((bool(kwargs["need_prefill"]), int(kwargs["ordinal"]))),
            object(),
        )[1],
    )
    spec = Bvt33ProgramSpec(
        experts=10, hidden=512, intermediate=256, topk=4, regime1_max_m=1024
    )
    compile_bvt33_programs(spec, 512, ordinal=2)
    compile_bvt33_programs(spec, 1024, ordinal=2)
    compile_bvt33_programs(spec, 1025, ordinal=3)
    assert seen == [(False, 2), (False, 2), (True, 3)]


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("use_pdl", [False, True])
def test_bvt33_all_regimes_parity_and_scatter_cuda(use_pdl: bool):
    dev = torch.device("cuda:0")
    rt, meta = _make_synthetic_bvt33_runtime(
        device=dev, use_pdl=use_pdl, regime1_max_m=256
    )
    experts = prepare_trellismx_bvt32_experts(rt, meta, top_k=4)
    att = trellismx_p8_attachment(experts)
    assert att is not None and att.contract.alphabet == "e4m3"

    max_m = 384
    progs = compile_bvt33_programs(rt.program_spec, max_m, 0)
    rt.install_compiled_programs(progs, max_m, None)
    scratch = torch.empty(
        bvt33_capacity_scratch_nbytes(rt.program_spec, max_m),
        dtype=torch.uint8,
        device=dev,
    )

    # Regime 0 (M=4) vs Regime 1 parity + invalid -1 routes + skip_zero_scatter.
    torch.manual_seed(120 + int(use_pdl))
    x4 = torch.randn((4, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids4 = torch.randint(0, 10, (4, 4), dtype=torch.int32, device=dev)
    ids4[-1, -1] = -1
    w4 = torch.softmax(torch.randn((4, 4), dtype=torch.float32, device=dev), dim=-1)
    w4[-1, -1] = 0.0

    out_r0 = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    out_r1 = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
    rt._run_chunk(
        x4,
        ids4,
        w4,
        out_r0,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=0,
    )
    rt._run_chunk(
        x4,
        ids4,
        w4,
        out_r1,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=1,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_r0).all() and torch.isfinite(out_r1).all()
    cos01 = torch.nn.functional.cosine_similarity(
        out_r0.float().flatten(), out_r1.float().flatten(), dim=0
    ).item()
    assert cos01 > 0.998, f"BVT33 R0 vs R1 mismatch: {cos01}"

    # Regime 1 vs Regime 2 fused FP32 scatter parity at M=256 + skip_zero_scatter on Regime 2 (M=384).
    x256 = torch.randn((256, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids256 = torch.randint(0, 10, (256, 4), dtype=torch.int32, device=dev)
    ids256[-1, -1] = -1
    w256 = torch.softmax(torch.randn((256, 4), dtype=torch.float32, device=dev), dim=-1)
    w256[-1, -1] = 0.0
    out_m256_r1 = torch.empty((256, 512), dtype=torch.bfloat16, device=dev)
    out_m256_r2 = torch.empty((256, 512), dtype=torch.bfloat16, device=dev)
    rt._run_chunk(
        x256,
        ids256,
        w256,
        out_m256_r1,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=1,
    )
    rt._run_chunk(
        x256,
        ids256,
        w256,
        out_m256_r2,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=2,
    )
    torch.cuda.synchronize()
    cos12 = torch.nn.functional.cosine_similarity(
        out_m256_r1.float().flatten(), out_m256_r2.float().flatten(), dim=0
    ).item()
    assert cos12 > 0.999, f"BVT33 R1 vs R2 mismatch: {cos12}"

    # Regime 2 skip_zero_scatter=True at M=384 (> regime1_max_m=256)
    x384 = torch.randn((384, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids384 = torch.randint(0, 10, (384, 4), dtype=torch.int32, device=dev)
    w384 = torch.softmax(torch.randn((384, 4), dtype=torch.float32, device=dev), dim=-1)
    out_r2 = torch.empty((384, 512), dtype=torch.bfloat16, device=dev)
    rt(x384, w384, ids384, out_r2, scratch=scratch)
    base = torch.randn((384, 512), dtype=torch.bfloat16, device=dev) * 0.5
    out_r2_acc = base.clone()
    rt(x384, w384, ids384, out_r2_acc, scratch=scratch, skip_zero_scatter=True)
    torch.cuda.synchronize()
    expected = (base.float() + out_r2.float()).to(torch.bfloat16)
    assert (out_r2_acc.float() - expected.float()).abs().max().item() <= 5e-2


def test_bvt33_lut_validation_reserved_rates_cache_key_and_host_guards():
    import numpy as np
    from torch._subclasses.fake_tensor import FakeTensorMode

    cpu = torch.device("cpu")
    base_lut = build_canonical_pair8k_u16().copy()
    assert validate_pair8k_lut_u16(base_lut).shape == (4096,)

    # Reject bad shape/dtype and OCP FP8 E4M3 NaN/Inf bytes (0x7F / 0xFF).
    with pytest.raises(ValueError, match=r"uint16\[4096\]"):
        validate_pair8k_lut_u16(np.zeros((1024,), dtype=np.uint16))
    bad_lo = base_lut.copy()
    bad_lo[0] = np.uint16(0x007F)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_pair8k_lut_u16(bad_lo)
    bad_hi = base_lut.copy()
    bad_hi[3] = np.uint16(0xFF00)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_pair8k_lut_u16(bad_hi)

    def _base_tensors(rate: int = 1, lut_np=None):
        t = {
            "w1_codes": torch.zeros((64,), dtype=torch.uint8),
            "w1_expert_offsets": torch.zeros((8,), dtype=torch.int64),
            "w1_expert_rates": torch.full((8,), rate, dtype=torch.uint8),
            "w1_row_scales": torch.ones((8, 512), dtype=torch.float16),
            "w2_codes": torch.zeros((64,), dtype=torch.uint8),
            "w2_expert_offsets": torch.zeros((8,), dtype=torch.int64),
            "w2_expert_rates": torch.full((8,), rate, dtype=torch.uint8),
            "w2_row_scales": torch.ones((8, 512), dtype=torch.float16),
        }
        if lut_np is not None:
            t["pair8k_lut_u16"] = torch.from_numpy(lut_np.copy())
        return t

    # Fail closed on every reserved and unknown rate_id.
    for bad_rate in (*sorted(PAIR8K_RESERVED_RATE_IDS), 99):
        with pytest.raises(ValueError, match="unsupported PAIR8K rate_id"):
            Bvt33Pair8kNativeTPMoE(
                _base_tensors(rate=bad_rate),
                {"num_experts": "8"},
                layer=0,
                tp_rank=0,
                world_size=2,
                device=cpu,
                topk=4,
                hidden=512,
                intermediate=256,
            )

    # Distinct LUT or metadata produces distinct TrellisMxP8Contract computation digest.
    alt_lut = base_lut.copy()
    alt_lut[0] = np.uint16(0x0000)
    assert pair8k_lut_sha256(alt_lut) != pair8k_lut_sha256(base_lut)
    rt_a = Bvt33Pair8kNativeTPMoE(
        _base_tensors(1, base_lut),
        {"num_experts": "8", "tp_size": "2", "rank": "0", "layer": "0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=4,
        hidden=512,
        intermediate=256,
        swiglu_limit=0.0,
    )
    rt_b = Bvt33Pair8kNativeTPMoE(
        _base_tensors(1, alt_lut),
        {"num_experts": "8", "tp_size": "2", "rank": "0", "layer": "0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=4,
        hidden=512,
        intermediate=256,
        swiglu_limit=0.0,
    )
    att_a = trellismx_p8_attachment(
        prepare_trellismx_bvt32_experts(
            rt_a, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=4
        )
    )
    att_b = trellismx_p8_attachment(
        prepare_trellismx_bvt32_experts(
            rt_b, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=4
        )
    )
    assert att_a is not None and att_b is not None
    assert att_a.contract.computation() != att_b.contract.computation()
    assert att_a.contract.swiglu_limit == 0.0
    assert att_a.contract.w2_output_h512_fused is False

    # Host guards: M == 0 early return, invalid reserve_sms, FakeTensorMode M == 0.
    dummy_scratch = torch.empty((1024,), dtype=torch.uint8)
    out0 = rt_a(
        torch.empty((0, 512), dtype=torch.bfloat16),
        torch.empty((0, 4), dtype=torch.float32),
        torch.empty((0, 4), dtype=torch.int32),
        scratch=dummy_scratch,
    )
    assert out0.shape == (0, 512)
    with pytest.raises(ValueError, match="reserve_sms"):
        rt_a(
            torch.empty((0, 512), dtype=torch.bfloat16),
            torch.empty((0, 4), dtype=torch.float32),
            torch.empty((0, 4), dtype=torch.int32),
            scratch=dummy_scratch,
            reserve_sms=-1,
        )
    with FakeTensorMode(allow_non_fake_inputs=True):
        fx = torch.empty((0, 512), dtype=torch.bfloat16)
        fw = torch.empty((0, 4), dtype=torch.float32)
        fi = torch.empty((0, 4), dtype=torch.int32)
        fout = rt_a(fx, fw, fi, scratch=dummy_scratch)
        assert fout.shape == (0, 512)


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_sm_portability_40sms_reserve_sms_and_glm54_unclamped_cuda():
    from b12x._lib.utils.device import limit_active_sm_count

    dev = torch.device("cuda:0")
    # 1. SM-portability (full SMs vs limit_active_sm_count(40)) + reserve_sms=16 with ONE compiled bundle.
    rt, _meta = _make_synthetic_bvt33_runtime(
        device=dev, use_pdl=True, regime1_max_m=256
    )
    max_m = 384
    progs = compile_bvt33_programs(rt.program_spec, max_m, 0)
    rt.install_compiled_programs(progs, max_m, None)
    scratch = torch.empty(
        bvt33_capacity_scratch_nbytes(rt.program_spec, max_m),
        dtype=torch.uint8,
        device=dev,
    )
    torch.manual_seed(777)
    for m_tok, force_reg in ((4, 0), (64, 1), (320, 2)):
        x = torch.randn((m_tok, 512), dtype=torch.bfloat16, device=dev) * 0.25
        ids = torch.randint(0, 10, (m_tok, 4), dtype=torch.int32, device=dev)
        wts = torch.softmax(
            torch.randn((m_tok, 4), dtype=torch.float32, device=dev), dim=-1
        )
        out_full = torch.empty((m_tok, 512), dtype=torch.bfloat16, device=dev)
        out_resv = torch.empty((m_tok, 512), dtype=torch.bfloat16, device=dev)
        out_sm40 = torch.empty((m_tok, 512), dtype=torch.bfloat16, device=dev)
        rt(x, wts, ids, out_full, scratch=scratch, force_regime=force_reg)
        rt(
            x,
            wts,
            ids,
            out_resv,
            scratch=scratch,
            reserve_sms=16,
            force_regime=force_reg,
        )
        with limit_active_sm_count(40, device=dev):
            rt(x, wts, ids, out_sm40, scratch=scratch, force_regime=force_reg)
        torch.cuda.synchronize()
        assert torch.isfinite(out_resv).all() and torch.isfinite(out_sm40).all()
        cos_resv = torch.nn.functional.cosine_similarity(
            out_full.float().flatten(), out_resv.float().flatten(), dim=0
        ).item()
        cos_sm40 = torch.nn.functional.cosine_similarity(
            out_full.float().flatten(), out_sm40.float().flatten(), dim=0
        ).item()
        assert cos_resv > 0.9999, f"reserve_sms=16 mismatch reg={force_reg}: {cos_resv}"
        assert cos_sm40 > 0.9999, f"sm=40 mismatch reg={force_reg}: {cos_sm40}"

    # 2. GLM-5.4 shape (H=6144, I=640, swiglu_limit=0.0 unclamped) across Regimes 0/1/2.
    rt_glm, meta_glm = _make_synthetic_bvt33_runtime(
        experts=8,
        hidden=6144,
        inter=640,
        topk=4,
        device=dev,
        use_pdl=True,
        swiglu_limit=0.0,
        regime1_max_m=128,
    )
    bundle_glm = prepare_trellismx_bvt32_experts(rt_glm, meta_glm, top_k=4)
    assert bundle_glm.plan.activation.swiglu_limit == 0.0
    progs_glm = compile_bvt33_programs(rt_glm.program_spec, 192, 0)
    rt_glm.install_compiled_programs(progs_glm, 192, None)
    scratch_glm = torch.empty(
        bvt33_capacity_scratch_nbytes(rt_glm.program_spec, 192),
        dtype=torch.uint8,
        device=dev,
    )
    x_glm = torch.randn((16, 6144), dtype=torch.bfloat16, device=dev) * 1.5
    ids_glm = torch.randint(0, 8, (16, 4), dtype=torch.int32, device=dev)
    wts_glm = torch.softmax(
        torch.randn((16, 4), dtype=torch.float32, device=dev), dim=-1
    )
    g0 = torch.empty((16, 6144), dtype=torch.bfloat16, device=dev)
    g1 = torch.empty((16, 6144), dtype=torch.bfloat16, device=dev)
    g2 = torch.empty((16, 6144), dtype=torch.bfloat16, device=dev)
    rt_glm(x_glm, wts_glm, ids_glm, g0, scratch=scratch_glm, force_regime=0)
    rt_glm(x_glm, wts_glm, ids_glm, g1, scratch=scratch_glm, force_regime=1)
    rt_glm(x_glm, wts_glm, ids_glm, g2, scratch=scratch_glm, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(g0).all()
        and torch.isfinite(g1).all()
        and torch.isfinite(g2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            g0.float().flatten(), g1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            g1.float().flatten(), g2.float().flatten(), dim=0
        ).item()
        > 0.998
    )


def test_bvt33_general_codebook_contracts_cpu():
    """Verify bvt_pair_e4m3_v1 CPU contracts: R150, variable & per-rate LUTs, activation, cache keys."""
    import numpy as np

    # 1. Variable power-of-2 lut_entries (16..16384) and per-rate 2D [num_luts, lut_entries] validation.
    base_lut = build_canonical_pair8k_u16()
    arr2d, n_luts, n_ent = validate_codebook_lut_u16(
        base_lut, active_rate_ids=(0, 1, 3, 5, 6, 7)
    )
    assert arr2d.shape == (1, 4096) and n_luts == 1 and n_ent == 4096

    lut_256 = np.ascontiguousarray(base_lut[:256])
    a256, nl, ne = validate_codebook_lut_u16(lut_256, active_rate_ids=(0, 1, 7))
    assert a256.shape == (1, 256) and nl == 1 and ne == 256

    lut_16k = np.ascontiguousarray(np.tile(base_lut, 4))
    a16k, nl, ne = validate_codebook_lut_u16(lut_16k, active_rate_ids=(0, 7))
    assert a16k.shape == (1, 16384) and nl == 1 and ne == 16384

    per_rate = np.zeros((8, 4096), dtype=np.uint16)
    for rid in (0, 1, 3, 5, 6, 7):
        per_rate[rid] = np.roll(base_lut, rid * 17)
    apr, nl, ne = validate_codebook_lut_u16(
        per_rate, active_rate_ids=(0, 1, 3, 5, 6, 7)
    )
    assert apr.shape == (8, 4096) and nl == 8 and ne == 4096

    # Fail-closed checks: non-power-of-2, out-of-range, short num_luts, NaN byte on active row
    with pytest.raises(ValueError, match="power of 2"):
        validate_codebook_lut_u16(np.zeros((300,), dtype=np.uint16))
    with pytest.raises(ValueError, match="power of 2"):
        validate_codebook_lut_u16(np.zeros((32768,), dtype=np.uint16))
    with pytest.raises(ValueError, match="num_luts"):
        validate_codebook_lut_u16(per_rate[:6], active_rate_ids=(0, 7))
    bad_row = per_rate.copy()
    bad_row[7, 42] = np.uint16(0x007F)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_codebook_lut_u16(bad_row, active_rate_ids=(0, 7))

    # 2. Cache-key identity distinguishes lut_entries, num_luts, sign_xor_mode, activation, clamp_scale, lut_sha256.
    cpu = torch.device("cpu")
    rt1, meta1 = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=512,
        inter=256,
        topk=2,
        device=cpu,
        activation="silu",
        swiglu_limit=10.0,
        lut_tensor=torch.from_numpy(lut_256.copy()),
        sign_xor_mode="none",
    )
    rt2, meta2 = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=512,
        inter=256,
        topk=2,
        device=cpu,
        activation="relu2",
        swiglu_limit=16.0,
        lut_tensor=torch.from_numpy(per_rate.copy()),
        sign_xor_mode="pair_msb",
    )
    b1 = prepare_trellismx_bvt32_experts(rt1, meta1, top_k=2)
    b2 = prepare_trellismx_bvt32_experts(rt2, meta2, top_k=2)
    c1 = trellismx_p8_attachment(b1).contract.computation()
    c2 = trellismx_p8_attachment(b2).contract.computation()
    assert c1["codec_contract"] == CODEC_CONTRACT_PAIR_E4M3_V1
    assert (
        c1["lut_entries"] == 256
        and c1["num_luts"] == 1
        and c1["sign_xor_mode"] == "none"
    )
    assert (
        c2["lut_entries"] == 4096
        and c2["num_luts"] == 8
        and c2["sign_xor_mode"] == "pair_msb"
    )
    assert c2["activation"] == "relu2" and c2["swiglu_limit"] == 16.0
    assert c1["lut_sha256"] != c2["lut_sha256"]

    # 3. plan_execution + _TrellisMxP8State.bind() propagate non-10.0 swiglu_limit and activation end-to-end.
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe.trellismx_p8 import (
        P8LaunchConfig,
        _P8Scratch,
        _TrellisMxP8State,
        _scratch_specs,
    )

    for act_name, lim_val in (("silu", 0.0), ("relu2", 16.0)):
        rt_p, meta_p = _make_synthetic_bvt33_runtime(
            experts=6,
            hidden=512,
            inter=256,
            topk=2,
            device=cpu,
            activation=act_name,
            swiglu_limit=lim_val,
        )
        bundle_p = prepare_trellismx_bvt32_experts(rt_p, meta_p, top_k=2)
        plan_p = fused_moe.plan_execution(
            experts=bundle_p,
            capacity=fused_moe.ExecutionCapacity(max_tokens=4, top_k=2),
        )
        assert plan_p.query.activation == act_name
        assert plan_p.query.swiglu_limit == lim_val
        specs_p = _scratch_specs(cpu, rt_p.program_spec, 4, None)
        state_p = _TrellisMxP8State(
            experts=bundle_p,
            max_tokens=4,
            config=P8LaunchConfig(rp2_stride=16),
            scratch=_P8Scratch(specs_p),
        )
        arena_p = torch.zeros(specs_p[0].nbytes, dtype=torch.uint8)
        binding_p = state_p.bind(
            a=torch.zeros((4, 512), dtype=torch.bfloat16),
            topk_ids=torch.zeros((4, 2), dtype=torch.int32),
            topk_weights=torch.full((4, 2), 0.5, dtype=torch.float32),
            scratch=(arena_p,),
        )
        assert binding_p.swiglu_limit == lim_val


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt33_coalition_spec_r150_per_rate_lut_variable_size_relu2_cuda():
    """SM120/SM121 cross-regime verification for R150, per-rate LUTs, lut_entries in {256, 16384}, sign_xor=none, relu2+cap16, and 0x7F scratch poisoning."""
    import numpy as np

    dev = torch.device("cuda:0")
    base_lut = build_canonical_pair8k_u16()

    # Case A: Per-rate [8, 4096] LUT + ALL 6 rates {0=R150, 1, 3, 5, 6, 7} + relu2 + clamp_scale=16.0 + 0x7F scratch poisoning.
    per_rate = np.zeros((8, 4096), dtype=np.uint16)
    for rid in (0, 1, 3, 5, 6, 7):
        per_rate[rid] = np.roll(base_lut, rid * 31)
    rt_pr, _ = _make_synthetic_bvt33_runtime(
        experts=12,
        hidden=512,
        inter=256,
        topk=4,
        device=dev,
        activation="relu2",
        swiglu_limit=16.0,
        sign_xor_mode="pair_msb",
        lut_tensor=torch.from_numpy(per_rate.copy()),
        use_pdl=True,
        regime1_max_m=128,
    )
    progs_pr = compile_bvt33_programs(rt_pr.program_spec, 192, 0)
    rt_pr.install_compiled_programs(progs_pr, 192, None)
    scratch_pr = torch.full(
        (bvt33_capacity_scratch_nbytes(rt_pr.program_spec, 192),),
        0x7F,
        dtype=torch.uint8,
        device=dev,
    )
    torch.manual_seed(2026)
    x = torch.randn((16, 512), dtype=torch.bfloat16, device=dev) * 0.5
    ids = torch.randint(0, 12, (16, 4), dtype=torch.int32, device=dev)
    wts = torch.softmax(torch.randn((16, 4), dtype=torch.float32, device=dev), dim=-1)
    y0 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    y1 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    y2 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    rt_pr(x, wts, ids, y0, scratch=scratch_pr, force_regime=0)
    scratch_pr.fill_(0x7F)
    rt_pr(x, wts, ids, y1, scratch=scratch_pr, force_regime=1)
    scratch_pr.fill_(0x7F)
    rt_pr(x, wts, ids, y2, scratch=scratch_pr, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(y0).all()
        and torch.isfinite(y1).all()
        and torch.isfinite(y2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            y0.float().flatten(), y1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            y1.float().flatten(), y2.float().flatten(), dim=0
        ).item()
        > 0.998
    )

    # Case B: Pure R150 (rate_id=0, B=12, 384 B/SB) + 256-entry LUT + sign_xor_mode="none"
    lut_256 = np.ascontiguousarray(base_lut[:256])
    rt_r150, _ = _make_synthetic_bvt33_runtime(
        experts=8,
        hidden=512,
        inter=256,
        topk=4,
        device=dev,
        activation="silu",
        swiglu_limit=0.0,
        sign_xor_mode="none",
        lut_tensor=torch.from_numpy(lut_256.copy()),
        rates_list=[0] * 8,
        use_pdl=True,
        regime1_max_m=128,
    )
    progs_r150 = compile_bvt33_programs(rt_r150.program_spec, 192, 0)
    rt_r150.install_compiled_programs(progs_r150, 192, None)
    scratch_r150 = torch.full(
        (bvt33_capacity_scratch_nbytes(rt_r150.program_spec, 192),),
        0x7F,
        dtype=torch.uint8,
        device=dev,
    )
    ids8 = torch.randint(0, 8, (16, 4), dtype=torch.int32, device=dev)
    r0 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    r1 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    r2 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    rt_r150(x, wts, ids8, r0, scratch=scratch_r150, force_regime=0)
    rt_r150(x, wts, ids8, r1, scratch=scratch_r150, force_regime=1)
    rt_r150(x, wts, ids8, r2, scratch=scratch_r150, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(r0).all()
        and torch.isfinite(r1).all()
        and torch.isfinite(r2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            r0.float().flatten(), r1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            r1.float().flatten(), r2.float().flatten(), dim=0
        ).item()
        > 0.998
    )

    # Case C: 16384-entry (32 KiB) LUT + sign_xor_mode="none" (exact direct 14-bit LUT lookup across R300/R350/R400)
    lut_16k = np.ascontiguousarray(
        np.concatenate([np.roll(base_lut, k * 13) for k in range(4)])
    )
    rt_16k, _ = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=512,
        inter=256,
        topk=2,
        device=dev,
        activation="silu",
        swiglu_limit=10.0,
        sign_xor_mode="none",
        lut_tensor=torch.from_numpy(lut_16k.copy()),
        rates_list=[0, 1, 3, 5, 6, 7],
        use_pdl=True,
        regime1_max_m=128,
    )
    progs_16k = compile_bvt33_programs(rt_16k.program_spec, 192, 0)
    rt_16k.install_compiled_programs(progs_16k, 192, None)
    scratch_16k = torch.empty(
        bvt33_capacity_scratch_nbytes(rt_16k.program_spec, 192),
        dtype=torch.uint8,
        device=dev,
    )
    ids6 = torch.randint(0, 6, (16, 2), dtype=torch.int32, device=dev)
    wts2 = torch.softmax(torch.randn((16, 2), dtype=torch.float32, device=dev), dim=-1)
    q0 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    q1 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    q2 = torch.empty((16, 512), dtype=torch.bfloat16, device=dev)
    rt_16k(x, wts2, ids6, q0, scratch=scratch_16k, force_regime=0)
    rt_16k(x, wts2, ids6, q1, scratch=scratch_16k, force_regime=1)
    rt_16k(x, wts2, ids6, q2, scratch=scratch_16k, force_regime=2)
    torch.cuda.synchronize()
    assert (
        torch.isfinite(q0).all()
        and torch.isfinite(q1).all()
        and torch.isfinite(q2).all()
    )
    assert (
        torch.nn.functional.cosine_similarity(
            q0.float().flatten(), q1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
    assert (
        torch.nn.functional.cosine_similarity(
            q1.float().flatten(), q2.float().flatten(), dim=0
        ).item()
        > 0.998
    )

    # Case D: hidden % 512 != 0 (hidden=640) with dec_w1_pre_expand_x=True (verifies no tail truncation in DecW1N16)
    rt_h640, _ = _make_synthetic_bvt33_runtime(
        experts=6,
        hidden=640,
        inter=256,
        topk=4,
        device=dev,
        activation="silu",
        swiglu_limit=0.0,
        dec_w1_pre_expand_x=True,
        use_pdl=True,
        regime1_max_m=128,
    )
    progs_h640 = compile_bvt33_programs(rt_h640.program_spec, 64, 0)
    rt_h640.install_compiled_programs(progs_h640, 64, None)
    scratch_h640 = torch.empty(
        bvt33_capacity_scratch_nbytes(rt_h640.program_spec, 64),
        dtype=torch.uint8,
        device=dev,
    )
    # R = 6 * 4 = 24 > 16 triggers DecW1N16 (pre_expand_x=True) in Regime 0
    x640 = torch.randn((6, 640), dtype=torch.bfloat16, device=dev) * 0.5
    ids640 = torch.randint(0, 6, (6, 4), dtype=torch.int32, device=dev)
    wts640 = torch.softmax(torch.randn((6, 4), dtype=torch.float32, device=dev), dim=-1)
    h0 = torch.empty((6, 640), dtype=torch.bfloat16, device=dev)
    h1 = torch.empty((6, 640), dtype=torch.bfloat16, device=dev)
    rt_h640(x640, wts640, ids640, h0, scratch=scratch_h640, force_regime=0)
    rt_h640(x640, wts640, ids640, h1, scratch=scratch_h640, force_regime=1)
    torch.cuda.synchronize()
    assert torch.isfinite(h0).all() and torch.isfinite(h1).all()
    assert (
        torch.nn.functional.cosine_similarity(
            h0.float().flatten(), h1.float().flatten(), dim=0
        ).item()
        > 0.998
    )
