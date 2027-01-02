# SPDX-License-Identifier: Apache-2.0
"""Unit and SM120/SM121 CUDA tests for Pure-CuTeDSL BVT v3.3 PAIR8K MoE runtime."""

from __future__ import annotations

import pathlib

import pytest
import torch

from b12x.moe._shared.p8.bvt.ops import P8K_RATE_SB_BYTES
from b12x.moe._shared.p8.bvt.lut import (
    CODEC_CONTRACT_PAIR_E4M3_V1,
    PAIR8K_RESERVED_RATE_IDS,
    build_canonical_pair8k_u16,
    codebook_lut_sha256,
    validate_codebook_lut_u16,
)
from b12x.moe._shared.p8.bvt.runtime import (
    BvtNativeTPMoE,
    BvtProgramSpec,
    _bvt_scratch_layout,
    bvt_capacity_scratch_nbytes,
    compile_bvt_programs,
)
from b12x.moe.fused_moe.trellismx_p8 import (
    prepare_trellismx_bvt32_experts,
    trellismx_p8_attachment,
)

BVT_RATES = (0, 1, 3, 5, 6, 7)


def _is_sm12x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 12


def _make_synthetic_bvt_runtime(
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
) -> tuple[BvtNativeTPMoE, dict[str, str]]:
    """Build a compact mixed-rate BVT v3.3 PAIR8K runtime covering all 5 rates."""
    torch.manual_seed(4321)
    n_k128_w1 = hidden // 128
    n_n16_w1 = (2 * inter) // 16
    n_k128_w2 = inter // 128
    n_n16_w2 = hidden // 16

    rates = (
        list(rates_list)
        if rates_list is not None
        else [BVT_RATES[e % len(BVT_RATES)] for e in range(experts)]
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
        "schema": "bvt-pair8k-e4m3-tp2.v1",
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
    rt = BvtNativeTPMoE(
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


def test_bvt_pure_cutedsl_and_canonical_lut():
    bvt_dir = (
        pathlib.Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/moe/_shared/p8/bvt"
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


def test_bvt_contracts_bounds_alphabet_and_scratch_guards(monkeypatch):
    import b12x.moe._shared.p8.bvt.runtime as bvt_rt_mod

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
            BvtNativeTPMoE(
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
    rt = BvtNativeTPMoE(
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

    # _bvt_scratch_layout respects custom regime1_max_m and rejects OOB scratch_views / force_regime=1.
    offs_small, _ = _bvt_scratch_layout(8, 512, 256, 4, 512, regime1_max_m=256)
    offs_large, _ = _bvt_scratch_layout(8, 512, 256, 4, 512, regime1_max_m=512)
    assert offs_small["route_output"][1] == 256 * 4 * 512 * 2
    assert offs_large["route_output"][1] == 512 * 4 * 512 * 2

    dummy_scratch = torch.empty(
        bvt_capacity_scratch_nbytes(rt.program_spec, 512), dtype=torch.uint8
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

    # compile_bvt_programs forwards ordinal and gates need_prefill on spec.regime1_max_m.
    seen: list[tuple[bool, int]] = []
    monkeypatch.setattr(
        bvt_rt_mod,
        "_compile_bvt_bundle",
        lambda *args, **kwargs: (
            seen.append((bool(kwargs["need_prefill"]), int(kwargs["ordinal"]))),
            object(),
        )[1],
    )
    spec = BvtProgramSpec(
        experts=10, hidden=512, intermediate=256, topk=4, regime1_max_m=1024
    )
    compile_bvt_programs(spec, 512, ordinal=2)
    compile_bvt_programs(spec, 1024, ordinal=2)
    compile_bvt_programs(spec, 1025, ordinal=3)
    assert seen == [(False, 2), (False, 2), (True, 3)]


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("use_pdl", [False, True])
def test_bvt_all_regimes_parity_and_scatter_cuda(use_pdl: bool):
    dev = torch.device("cuda:0")
    rt, meta = _make_synthetic_bvt_runtime(
        device=dev, use_pdl=use_pdl, regime1_max_m=256
    )
    experts = prepare_trellismx_bvt32_experts(rt, meta, top_k=4)
    att = trellismx_p8_attachment(experts)
    assert att is not None and att.contract.alphabet == "e4m3"

    max_m = 384
    progs = compile_bvt_programs(rt.program_spec, max_m, 0)
    rt.install_compiled_programs(progs, max_m, None)
    scratch = torch.empty(
        bvt_capacity_scratch_nbytes(rt.program_spec, max_m),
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
    assert cos01 > 0.998, f"BVT R0 vs R1 mismatch: {cos01}"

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
    assert cos12 > 0.999, f"BVT R1 vs R2 mismatch: {cos12}"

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


def test_bvt_lut_validation_reserved_rates_cache_key_and_host_guards():
    import numpy as np
    from torch._subclasses.fake_tensor import FakeTensorMode

    cpu = torch.device("cpu")
    base_lut = build_canonical_pair8k_u16().copy()
    arr_base, n_luts_base, n_ent_base = validate_codebook_lut_u16(base_lut)
    assert arr_base.shape == (1, 4096) and n_luts_base == 1 and n_ent_base == 4096

    # Reject bad shape/dtype and OCP FP8 E4M3 NaN/Inf bytes (0x7F / 0xFF).
    with pytest.raises(ValueError, match="power of 2"):
        validate_codebook_lut_u16(np.zeros((1000,), dtype=np.uint16))
    bad_lo = base_lut.copy()
    bad_lo[0] = np.uint16(0x007F)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_codebook_lut_u16(bad_lo)
    bad_hi = base_lut.copy()
    bad_hi[3] = np.uint16(0xFF00)
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_codebook_lut_u16(bad_hi)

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
            BvtNativeTPMoE(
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
    assert codebook_lut_sha256(alt_lut) != codebook_lut_sha256(base_lut)
    rt_a = BvtNativeTPMoE(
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
    rt_b = BvtNativeTPMoE(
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
        # M > 0 guard path must not dereference FakeTensor data_ptr() on x/out/scratch/routing.
        fx_nz = torch.empty((4, 512), dtype=torch.bfloat16)
        fw_nz = torch.empty((4, 4), dtype=torch.float32)
        fi_nz = torch.empty((4, 4), dtype=torch.int32)
        fout_nz = torch.empty((4, 512), dtype=torch.bfloat16)
        fscratch_nz = torch.empty((4096,), dtype=torch.uint8)
        rt_a._validate_real_storage_guards(fx_nz, fi_nz, fw_nz, fout_nz, fscratch_nz)

    # Real-storage scratch overlap guards cover x, topk_ids, topk_weights, and output.
    arena = torch.zeros((4096,), dtype=torch.uint8)
    x_ok = torch.zeros((2, 512), dtype=torch.bfloat16)
    ids_ok = torch.zeros((2, 4), dtype=torch.int32)
    wts_ok = torch.zeros((2, 4), dtype=torch.float32)
    out_ok = torch.zeros((2, 512), dtype=torch.bfloat16)
    x_alias = arena[: 2 * 512 * 2].view(torch.bfloat16).view(2, 512)
    with pytest.raises(ValueError, match="input x.*alias scratch"):
        rt_a._validate_real_storage_guards(x_alias, ids_ok, wts_ok, out_ok, arena)
    ids_alias = arena[: 2 * 4 * 4].view(torch.int32).view(2, 4)
    with pytest.raises(ValueError, match="topk_ids.*alias scratch"):
        rt_a._validate_real_storage_guards(x_ok, ids_alias, wts_ok, out_ok, arena)
    wts_alias = arena[: 2 * 4 * 4].view(torch.float32).view(2, 4)
    with pytest.raises(ValueError, match="topk_weights.*alias scratch"):
        rt_a._validate_real_storage_guards(x_ok, ids_ok, wts_alias, out_ok, arena)
    out_alias = arena[: 2 * 512 * 2].view(torch.bfloat16).view(2, 512)
    with pytest.raises(ValueError, match="output.*alias scratch"):
        rt_a._validate_real_storage_guards(x_ok, ids_ok, wts_ok, out_alias, arena)


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt_sm_portability_40sms_reserve_sms_and_glm54_unclamped_cuda(monkeypatch):
    import b12x.moe._shared.p8.bvt.runtime as bvt_rt
    from b12x._lib.utils.device import get_active_sm_count, limit_active_sm_count

    dev = torch.device("cuda:0")
    # 1. SM-portability (full SMs vs limit_active_sm_count(40)) + reserve_sms=16 with ONE compiled bundle.
    rt, _meta = _make_synthetic_bvt_runtime(device=dev, use_pdl=True, regime1_max_m=256)
    max_m = 384
    progs = compile_bvt_programs(rt.program_spec, max_m, 0)
    rt.install_compiled_programs(progs, max_m, None)
    compile_calls = 0
    orig_compile = bvt_rt.b12x_compile

    def _counting_compile(*args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(*args, **kwargs)

    monkeypatch.setattr(bvt_rt, "b12x_compile", _counting_compile)
    scratch = torch.empty(
        bvt_capacity_scratch_nbytes(rt.program_spec, max_m),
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
    # Zero recompilations across reserve_sms and limit_active_sm_count(40).
    assert compile_calls == 0
    assert compile_bvt_programs(rt.program_spec, max_m, 0) is progs
    # reserve_sms >= active_sms raises ValueError (matches effective_cooperative_sms).
    active_sms = get_active_sm_count(dev)
    x_sm = torch.randn((4, 512), dtype=torch.bfloat16, device=dev) * 0.25
    ids_sm = torch.randint(0, 10, (4, 4), dtype=torch.int32, device=dev)
    wts_sm = torch.softmax(torch.randn((4, 4), dtype=torch.float32, device=dev), dim=-1)
    with pytest.raises(ValueError, match="reserve_sms"):
        rt(x_sm, wts_sm, ids_sm, scratch=scratch, reserve_sms=active_sms)
    # Stage-2 persistent decode entry forwards reserve_sms cleanly.
    route_buf, is_fp16 = rt.run_routed_fc1_fc2(
        wts_sm, ids_sm, scratch=scratch, reserve_sms=16, prepacked_input=True
    )
    torch.cuda.synchronize()
    assert is_fp16 is True and route_buf.shape == (4, 4, 512)

    # 2. GLM-5.4 shape (H=6144, I=640, swiglu_limit=0.0 unclamped) across Regimes 0/1/2.
    rt_glm, meta_glm = _make_synthetic_bvt_runtime(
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
    progs_glm = compile_bvt_programs(rt_glm.program_spec, 192, 0)
    rt_glm.install_compiled_programs(progs_glm, 192, None)
    scratch_glm = torch.empty(
        bvt_capacity_scratch_nbytes(rt_glm.program_spec, 192),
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


def test_bvt_general_codebook_contracts_cpu():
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
    rt1, meta1 = _make_synthetic_bvt_runtime(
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
    rt2, meta2 = _make_synthetic_bvt_runtime(
        experts=6,
        hidden=512,
        inter=256,
        topk=2,
        device=cpu,
        activation="gated_relu2",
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
    assert c2["activation"] == "gated_relu2" and c2["swiglu_limit"] == 16.0
    assert c1["lut_sha256"] != c2["lut_sha256"]

    # BVT-scoped gated_relu2 stays out of shared MoE activation sets so non-BVT
    # MoE paths fail closed instead of silently running SiLU; relu2 stays ungated and rejected by Bvt.
    from b12x.moe._shared.kernels.activations import (
        GATED_MOE_ACTIVATIONS,
        SUPPORTED_MOE_ACTIVATIONS,
        is_gated_moe_activation,
        normalize_moe_activation,
    )
    from b12x.moe._shared.p8.bvt.lut import GATED_RELU2

    assert GATED_RELU2 not in SUPPORTED_MOE_ACTIVATIONS
    assert GATED_RELU2 not in GATED_MOE_ACTIVATIONS
    with pytest.raises(ValueError, match="unsupported activation"):
        normalize_moe_activation(GATED_RELU2)
    with pytest.raises(ValueError, match="unsupported activation"):
        is_gated_moe_activation(GATED_RELU2)
    assert is_gated_moe_activation("relu2") is False
    with pytest.raises(ValueError, match="gated_relu2"):
        _make_synthetic_bvt_runtime(
            experts=6, hidden=512, inter=256, topk=2, device=cpu, activation="relu2"
        )

    # Distinct active rate subsets produce distinct rate_set and contract digests.
    rt_r0, meta_r0 = _make_synthetic_bvt_runtime(
        experts=4, hidden=512, inter=128, topk=2, device=cpu, rates_list=[0, 0, 1, 1]
    )
    rt_r7, meta_r7 = _make_synthetic_bvt_runtime(
        experts=4, hidden=512, inter=128, topk=2, device=cpu, rates_list=[5, 5, 7, 7]
    )
    assert rt_r0.rate_set == ("r150", "r200")
    assert rt_r7.rate_set == ("r300", "r400")
    assert (
        trellismx_p8_attachment(
            prepare_trellismx_bvt32_experts(rt_r0, meta_r0, top_k=2)
        ).contract.computation()
        != trellismx_p8_attachment(
            prepare_trellismx_bvt32_experts(rt_r7, meta_r7, top_k=2)
        ).contract.computation()
    )

    # Inactive reserved 2D LUT row (row 2) with 0x7F/0xFF is allowed when inactive; active row is rejected.
    per_rate_unused_nan = per_rate.copy()
    per_rate_unused_nan[2, 0] = np.uint16(0x007F)
    rt_unused, _ = _make_synthetic_bvt_runtime(
        experts=6,
        hidden=512,
        inter=128,
        topk=2,
        device=cpu,
        lut_tensor=torch.from_numpy(per_rate_unused_nan),
        rates_list=[0, 1, 3, 5, 6, 7],
    )
    assert len(rt_unused.codebook_lut_sha256) == 64

    # Fail-closed metadata & config guards: w2_output_h512_fused, regime0_max_r > 128, activation conflict, bad metadata['lut'].
    base_t = {
        "w1_codes": rt_r0.w1_codes,
        "w1_expert_offsets": rt_r0.w1_expert_offsets,
        "w1_expert_rates": rt_r0.w1_expert_rates,
        "w1_row_scales": rt_r0.w1_row_scales,
        "w2_codes": rt_r0.w2_codes,
        "w2_expert_offsets": rt_r0.w2_expert_offsets,
        "w2_expert_rates": rt_r0.w2_expert_rates,
        "w2_row_scales": rt_r0.w2_row_scales,
    }
    with pytest.raises(ValueError, match="w2_output_h512_fused"):
        BvtNativeTPMoE(
            base_t,
            {**meta_r0, "w2_output_h512_fused": "1"},
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
        )
    with pytest.raises(ValueError, match="regime0_max_r"):
        BvtNativeTPMoE(
            base_t,
            meta_r0,
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
            regime0_max_r=129,
        )
    with pytest.raises(ValueError, match="activation conflict"):
        BvtNativeTPMoE(
            base_t,
            {**meta_r0, "activation": "silu"},
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
            activation="gated_relu2",
        )
    with pytest.raises(ValueError, match=r"metadata\['lut'\]"):
        BvtNativeTPMoE(
            base_t,
            {**meta_r0, "lut": "[1, 2, 3]"},
            layer=0,
            tp_rank=0,
            world_size=2,
            device=cpu,
            topk=2,
            hidden=512,
            intermediate=128,
        )

    # 3. plan_execution + _TrellisMxP8State.bind() propagate non-10.0 swiglu_limit and activation end-to-end.
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe.trellismx_p8 import (
        P8LaunchConfig,
        _P8Scratch,
        _TrellisMxP8State,
        _scratch_specs,
    )

    for act_name, lim_val in (("silu", 0.0), ("gated_relu2", 16.0)):
        rt_p, meta_p = _make_synthetic_bvt_runtime(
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
            config=P8LaunchConfig.serving(),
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
def test_bvt_coalition_spec_r150_per_rate_lut_variable_size_gated_relu2_cuda():
    """SM120/SM121 cross-regime verification for R150, per-rate LUTs, lut_entries in {256, 16384}, sign_xor=none, gated_relu2+cap16, hidden%512!=0, and 0x7F scratch poisoning."""
    import numpy as np

    dev = torch.device("cuda:0")
    base_lut = build_canonical_pair8k_u16()

    # Case A: Per-rate [8, 4096] LUT + ALL 6 rates {0=R150, 1, 3, 5, 6, 7} + relu2 + clamp_scale=16.0 + 0x7F scratch poisoning.
    per_rate = np.zeros((8, 4096), dtype=np.uint16)
    for rid in (0, 1, 3, 5, 6, 7):
        per_rate[rid] = np.roll(base_lut, rid * 31)
    rt_pr, _ = _make_synthetic_bvt_runtime(
        experts=12,
        hidden=512,
        inter=256,
        topk=4,
        device=dev,
        activation="gated_relu2",
        swiglu_limit=16.0,
        sign_xor_mode="pair_msb",
        lut_tensor=torch.from_numpy(per_rate.copy()),
        use_pdl=True,
        regime1_max_m=128,
    )
    progs_pr = compile_bvt_programs(rt_pr.program_spec, 192, 0)
    rt_pr.install_compiled_programs(progs_pr, 192, None)
    scratch_pr = torch.full(
        (bvt_capacity_scratch_nbytes(rt_pr.program_spec, 192),),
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
    rt_r150, _ = _make_synthetic_bvt_runtime(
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
    progs_r150 = compile_bvt_programs(rt_r150.program_spec, 192, 0)
    rt_r150.install_compiled_programs(progs_r150, 192, None)
    scratch_r150 = torch.full(
        (bvt_capacity_scratch_nbytes(rt_r150.program_spec, 192),),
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
    rt_16k, _ = _make_synthetic_bvt_runtime(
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
    progs_16k = compile_bvt_programs(rt_16k.program_spec, 192, 0)
    rt_16k.install_compiled_programs(progs_16k, 192, None)
    scratch_16k = torch.empty(
        bvt_capacity_scratch_nbytes(rt_16k.program_spec, 192),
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

    # Case D: hidden % 512 != 0 (hidden=640) across BOTH dec_w1_pre_expand_x=False (DecW1N8 R=8 & DecW1N16 R=24)
    # and dec_w1_pre_expand_x=True (DecW1N16 R=24), verifying 16B LUT SMEM alignment and zero tail truncation.
    for pre_expand in (False, True):
        rt_h640, _ = _make_synthetic_bvt_runtime(
            experts=6,
            hidden=640,
            inter=256,
            topk=4,
            device=dev,
            activation="silu",
            swiglu_limit=0.0,
            dec_w1_pre_expand_x=pre_expand,
            use_pdl=True,
            regime1_max_m=128,
        )
        progs_h640 = compile_bvt_programs(rt_h640.program_spec, 64, 0)
        rt_h640.install_compiled_programs(progs_h640, 64, None)
        scratch_h640 = torch.empty(
            bvt_capacity_scratch_nbytes(rt_h640.program_spec, 64),
            dtype=torch.uint8,
            device=dev,
        )
        # M=2 (R=8 <= 16 -> DecW1N8) and M=6 (R=24 > 16 -> DecW1N16)
        for m_h640 in (2, 6):
            x640 = torch.randn((m_h640, 640), dtype=torch.bfloat16, device=dev) * 0.5
            ids640 = torch.randint(0, 6, (m_h640, 4), dtype=torch.int32, device=dev)
            wts640 = torch.softmax(
                torch.randn((m_h640, 4), dtype=torch.float32, device=dev), dim=-1
            )
            h0 = torch.empty((m_h640, 640), dtype=torch.bfloat16, device=dev)
            h1 = torch.empty((m_h640, 640), dtype=torch.bfloat16, device=dev)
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


def _e4m3_byte_to_f32_table():
    import numpy as np

    tbl = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0xF and man == 0x7:
            tbl[b] = np.nan
        elif exp == 0:
            tbl[b] = s * (man / 8.0) * (2.0**-6)
        else:
            tbl[b] = s * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return tbl


def _h128_matrix_f32():
    import math
    import numpy as np

    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(128.0)


def _decode_bvt_expert_matrix_py(
    codes_u8,
    offset: int,
    rate: int,
    row_scales_f16,
    lut_2d_u16,
    *,
    rows: int,
    cols: int,
    sign_xor_mode: str,
):
    """Independent pure-Python/NumPy golden decoder for a BVT PAIR8K expert weight matrix."""
    import numpy as np
    from b12x.moe._shared.p8.bvt.ops import (
        P8K_RATE_KSTEP,
        P8K_RATE_LBITS,
        P8K_RATE_SB_BYTES,
    )

    e4m3_tbl = _e4m3_byte_to_f32_table()
    sb_bytes = P8K_RATE_SB_BYTES[rate]
    k_step = P8K_RATE_KSTEP[rate]
    l_bits = P8K_RATE_LBITS[rate]
    num_luts, lut_entries = lut_2d_u16.shape
    lut_row = lut_2d_u16[0 if num_luts == 1 else rate]
    lut_bits = int(lut_entries).bit_length() - 1
    eff_bits = min(l_bits, lut_bits)
    idx_mask = (1 << eff_bits) - 1
    do_sign = sign_xor_mode == "pair_msb" and l_bits > lut_bits
    n_sign = 2 if (l_bits - lut_bits) >= 2 else 1

    def _u32(buf, pos):
        return int(np.frombuffer(buf[pos : pos + 4], dtype=np.uint32)[0])

    def _u16(buf, pos):
        return int(np.frombuffer(buf[pos : pos + 2], dtype=np.uint16)[0])

    def _shf_r(lo, hi, s):
        return ((lo >> s) | ((hi << (32 - s)) & 0xFFFFFFFF)) & 0xFFFFFFFF

    def _xor_sign(p, w):
        if not do_sign:
            return p
        b0 = lut_bits
        s0 = ((w >> (b0 - 7)) if b0 >= 7 else (w << (7 - b0))) & 0x80
        if n_sign == 1:
            return p ^ (s0 | (s0 << 8))
        b1 = b0 + 1
        s1 = ((w << (15 - b1)) if b1 <= 15 else (w >> (b1 - 15))) & 0x8000
        return p ^ s0 ^ s1

    n_n16 = rows // 16
    n_k128 = cols // 128
    out = np.zeros((rows, cols), dtype=np.float32)
    raw_bytes = codes_u8.detach().cpu().numpy().tobytes()
    scales = row_scales_f16.detach().cpu().numpy().astype(np.float32)

    for n16 in range(n_n16):
        for k128 in range(n_k128):
            sbp = offset + (n16 * n_k128 + k128) * sb_bytes
            for half in (0, 1):
                for lane in range(32):
                    r_in_8 = lane >> 2
                    t_in_4 = lane & 3
                    row_idx = n16 * 16 + half * 8 + r_in_8
                    # Load raw half words matching bvt_load_raw_half_const
                    if rate == 0:
                        a0 = _u32(raw_bytes, sbp + lane * 8 + half * 4)
                        a1 = _u16(raw_bytes, sbp + 256 + lane * 4 + half * 2)
                        a2 = a3 = 0
                    elif rate == 1:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = a3 = 0
                    elif rate == 3:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u16(raw_bytes, sbp + 512 + lane * 4 + half * 2)
                        a3 = 0
                    elif rate == 5:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u32(raw_bytes, sbp + 512 + lane * 8 + half * 4)
                        a3 = 0
                    elif rate == 6:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u32(raw_bytes, sbp + 512 + lane * 8 + half * 4)
                        a3 = _u16(raw_bytes, sbp + 768 + lane * 4 + half * 2)
                    else:
                        a0 = _u32(raw_bytes, sbp + lane * 16 + half * 8)
                        a1 = _u32(raw_bytes, sbp + lane * 16 + half * 8 + 4)
                        a2 = _u32(raw_bytes, sbp + 512 + lane * 16 + half * 8)
                        a3 = _u32(raw_bytes, sbp + 512 + lane * 16 + half * 8 + 4)

                    for ks in range(4):
                        if rate == 0:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 12)
                            elif ks == 2:
                                w_lo = _shf_r(a0, a1, 24)
                            else:
                                w_lo = ((a1 >> 4) & 0xFFF) | ((a0 << 12) & 0xFFFFFFFF)
                            w_s3 = w_lo >> 9
                        elif rate == 1:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 16)
                            elif ks == 2:
                                w_lo = a1
                            else:
                                w_lo = _shf_r(a1, a0, 16)
                            w_s3 = w_lo >> 12
                        elif rate == 3:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 20)
                            elif ks == 2:
                                w_lo = _shf_r(a1, a2, 8)
                            else:
                                w_lo = (
                                    (a1 >> 28)
                                    | ((a2 << 4) & 0xFFFFFFFF)
                                    | ((a0 << 20) & 0xFFFFFFFF)
                                )
                            w_s3 = w_lo >> 15
                        elif rate == 5:
                            if ks == 0:
                                w_lo = a0
                            elif ks == 1:
                                w_lo = _shf_r(a0, a1, 24)
                            elif ks == 2:
                                w_lo = _shf_r(a1, a2, 16)
                            else:
                                w_lo = _shf_r(a2, a0, 8)
                            w_s3 = w_lo >> 18
                        elif rate == 6:
                            if ks == 0:
                                w_lo, w_s3 = a0, _shf_r(a0, a1, 21)
                            elif ks == 1:
                                w_lo, w_s3 = _shf_r(a0, a1, 28), _shf_r(a1, a2, 17)
                            elif ks == 2:
                                w_lo, w_s3 = _shf_r(a1, a2, 24), a2 >> 13
                            else:
                                w_lo = (a2 >> 20) | ((a3 << 12) & 0xFFFFFFFF)
                                w_s3 = ((a3 >> 9) & 0x7F) | ((a0 & 0x7F) << 7)
                        else:
                            if ks == 0:
                                w_lo, w_s3 = a0, _shf_r(a0, a1, 24)
                            elif ks == 1:
                                w_lo, w_s3 = a1, _shf_r(a1, a2, 24)
                            elif ks == 2:
                                w_lo, w_s3 = a2, _shf_r(a2, a3, 24)
                            else:
                                w_lo, w_s3 = a3, _shf_r(a3, a0, 24)

                        ws = (w_lo, w_lo >> k_step, w_lo >> (2 * k_step), w_s3)
                        pairs = [_xor_sign(int(lut_row[w & idx_mask]), w) for w in ws]
                        k32 = k128 * 4 + ks
                        xb_lo = k32 * 32 + t_in_4 * 4
                        xb_hi = xb_lo + 16
                        out[row_idx, xb_lo + 0] = e4m3_tbl[pairs[0] & 0xFF]
                        out[row_idx, xb_lo + 1] = e4m3_tbl[(pairs[0] >> 8) & 0xFF]
                        out[row_idx, xb_lo + 2] = e4m3_tbl[pairs[1] & 0xFF]
                        out[row_idx, xb_lo + 3] = e4m3_tbl[(pairs[1] >> 8) & 0xFF]
                        out[row_idx, xb_hi + 0] = e4m3_tbl[pairs[2] & 0xFF]
                        out[row_idx, xb_hi + 1] = e4m3_tbl[(pairs[2] >> 8) & 0xFF]
                        out[row_idx, xb_hi + 2] = e4m3_tbl[pairs[3] & 0xFF]
                        out[row_idx, xb_hi + 3] = e4m3_tbl[(pairs[3] >> 8) & 0xFF]

    return out * scales[:, None]


def _k32_perm_128(arr):
    import numpy as np

    v = arr.reshape(*arr.shape[:-1], 32, 4)
    out = np.empty_like(v)
    for lane in range(32):
        block = lane >> 3
        word = lane & 7
        src_lo = (block << 3) | (word & 4) | ((word & 1) ^ ((word >> 2) & 1))
        src_hi = src_lo | 2
        if (word & 2) == 0:
            out[..., lane, 0] = v[..., src_lo, 0]
            out[..., lane, 1] = v[..., src_lo, 1]
            out[..., lane, 2] = v[..., src_hi, 0]
            out[..., lane, 3] = v[..., src_hi, 1]
        else:
            out[..., lane, 0] = v[..., src_lo, 2]
            out[..., lane, 1] = v[..., src_lo, 3]
            out[..., lane, 2] = v[..., src_hi, 2]
            out[..., lane, 3] = v[..., src_hi, 3]
    return out.reshape(arr.shape)


def _golden_bvt_forward_py(rt: BvtNativeTPMoE, x_bf16, topk_weights, topk_ids):
    """Independent Python/NumPy golden forward reference for BvtNativeTPMoE."""
    import numpy as np

    h128 = _h128_matrix_f32()
    x = x_bf16.detach().cpu().float().numpy()
    if rt.apply_h128_in:
        x = (x.reshape(x.shape[0], -1, 128) @ h128).reshape(x.shape)
    x = _k32_perm_128(x.reshape(x.shape[0], -1, 128)).reshape(x.shape)

    lut_2d = (
        rt.pair8k_lut_u8.detach()
        .cpu()
        .numpy()
        .view(np.uint16)
        .reshape(rt.num_luts, rt.lut_entries)
    )
    w1_rates = rt.w1_expert_rates.detach().cpu().numpy()
    w2_rates = rt.w2_expert_rates.detach().cpu().numpy()
    w1_offs = rt.w1_expert_offsets.detach().cpu().numpy()
    w2_offs = rt.w2_expert_offsets.detach().cpu().numpy()

    ids = topk_ids.detach().cpu().numpy()
    wts = topk_weights.detach().cpu().float().numpy()
    active_e = sorted({int(e) for e in ids.ravel() if 0 <= int(e) < rt.experts})
    w1_mats = {
        e: _decode_bvt_expert_matrix_py(
            rt.w1_codes,
            int(w1_offs[e]),
            int(w1_rates[e]),
            rt.w1_row_scales[e],
            lut_2d,
            rows=2 * rt.intermediate,
            cols=rt.hidden,
            sign_xor_mode=rt.sign_xor_mode,
        )
        for e in active_e
    }
    w2_mats = {
        e: _decode_bvt_expert_matrix_py(
            rt.w2_codes,
            int(w2_offs[e]),
            int(w2_rates[e]),
            rt.w2_row_scales[e],
            lut_2d,
            rows=rt.hidden,
            cols=rt.intermediate,
            sign_xor_mode=rt.sign_xor_mode,
        )
        for e in active_e
    }

    M = x.shape[0]
    out = np.zeros((M, rt.hidden), dtype=np.float32)
    lim = float(rt.clamp_scale)
    for m in range(M):
        for k in range(rt.topk):
            e = int(ids[m, k])
            if e < 0 or e >= rt.experts:
                continue
            gu = w1_mats[e] @ x[m]
            g = gu[: rt.intermediate]
            u = gu[rt.intermediate :]
            if lim > 0.0:
                gc = np.minimum(g, lim)
                uc = np.clip(u, -lim, lim)
            else:
                gc = g
                uc = u
            if rt.activation == "silu":
                act = (gc / (1.0 + np.exp(-gc))) * uc
            else:
                r = np.maximum(gc, 0.0)
                act = (r * r) * uc
            if rt.apply_h128_mid:
                act = (act.reshape(-1, 128) @ h128).reshape(-1)
            act = _k32_perm_128(act.reshape(-1, 128)).reshape(-1)
            y = w2_mats[e] @ act
            out[m] += float(wts[m, k]) * y
    return torch.from_numpy(out)


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt_golden_python_reference_cuda():
    """Verify all 3 GPU regimes against an independent Python/NumPy golden decoder across rates, LUT sizes, sign_xor modes, and activations."""
    import numpy as np

    dev = torch.device("cuda:0")
    base_lut = build_canonical_pair8k_u16()

    # Covers 1-bit pair_msb sign-XOR across lut_entries in {1024 (R150), 2048 (R200), 4096 (R250), 8192 (R300/350/400)},
    # 2-bit pair_msb sign-XOR, sign_xor_mode="none" (lut_entries=256), per-rate 2D LUT, silu (cap0 & cap10), and gated_relu2 (cap16).
    per_rate_1k = np.zeros((8, 1024), dtype=np.uint16)
    for rid in (0, 1, 3, 5, 6, 7):
        per_rate_1k[rid] = np.roll(base_lut, rid * 53)[:1024]

    cases = [
        (
            "all6_lut4096_silu0",
            base_lut.copy(),
            [0, 1, 3, 5, 6, 7],
            "pair_msb",
            "silu",
            0.0,
        ),
        (
            "r150_lut1024_1bit_xor",
            base_lut[:1024].copy(),
            [0, 0, 1, 3, 5, 7],
            "pair_msb",
            "silu",
            10.0,
        ),
        (
            "r200_lut2048_1bit_xor",
            base_lut[:2048].copy(),
            [1, 1, 3, 5, 6, 7],
            "pair_msb",
            "silu",
            0.0,
        ),
        (
            "r300_lut8192_1bit_xor",
            np.tile(base_lut, 2).copy(),
            [0, 1, 3, 5, 6, 7],
            "pair_msb",
            "silu",
            10.0,
        ),
        (
            "per_rate_1k_gated_relu2",
            per_rate_1k,
            [0, 1, 3, 5, 6, 7],
            "pair_msb",
            "gated_relu2",
            16.0,
        ),
        (
            "lut256_none_silu0",
            base_lut[:256].copy(),
            [0, 1, 3, 5, 6, 7],
            "none",
            "silu",
            0.0,
        ),
    ]

    for name, lut_np, rates, xor_mode, act_name, lim in cases:
        rt, _ = _make_synthetic_bvt_runtime(
            experts=6,
            hidden=512,
            inter=128,
            topk=2,
            device=dev,
            activation=act_name,
            swiglu_limit=lim,
            sign_xor_mode=xor_mode,
            lut_tensor=torch.from_numpy(lut_np.copy()),
            rates_list=rates,
            use_pdl=True,
            regime1_max_m=128,
        )
        progs = compile_bvt_programs(rt.program_spec, 16, 0)
        rt.install_compiled_programs(progs, 16, None)
        scratch = torch.empty(
            bvt_capacity_scratch_nbytes(rt.program_spec, 16),
            dtype=torch.uint8,
            device=dev,
        )
        torch.manual_seed(9001)
        x = torch.randn((4, 512), dtype=torch.bfloat16, device=dev) * 0.5
        ids = torch.tensor(
            [[0, 1], [2, 3], [4, 5], [0, 5]], dtype=torch.int32, device=dev
        )
        wts = torch.tensor(
            [[0.6, 0.4], [0.3, 0.7], [0.5, 0.5], [0.8, 0.2]],
            dtype=torch.float32,
            device=dev,
        )
        ref = _golden_bvt_forward_py(rt, x, wts, ids)
        assert torch.isfinite(ref).all(), f"{name}: non-finite golden ref"
        for reg in (0, 1, 2):
            out = torch.empty((4, 512), dtype=torch.bfloat16, device=dev)
            rt(x, wts, ids, out, scratch=scratch, force_regime=reg)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all(), f"{name} reg={reg}: non-finite output"
            cos = torch.nn.functional.cosine_similarity(
                out.cpu().float().flatten(), ref.flatten(), dim=0
            ).item()
            assert cos > 0.995, f"{name} reg={reg} golden mismatch: cos={cos:.6f}"


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt_hyb_e4m3_regime0_fp16_overflow_guard_cuda():
    """Regression test: HYB-E4M3 (|w|<=64) Regime 0 DecW1/DecW2 must never FP16-overflow to NaN/Inf.

    Verifies pre-scaling E4M3 activations by 2^-5 in b33_e4m3x8_to_h2x4_unscaled, power-of-two
    per-route normalization of s_x_h2 in BvtDecW2FusedH128Kernel, and BVT4-008 dual-FP32 dot +
    saturated FP16 stores remain finite and closely match Regime 1 across extreme outliers.
    """
    from b12x.moe._shared.p8.bvt.lut import build_canonical_hyb8k_d2_u16
    from b12x.moe._shared.p8.bvt.ops import N32K64_RATE_SB_BYTES

    dev = torch.device("cuda:0")
    lut_hyb = torch.from_numpy(build_canonical_hyb8k_d2_u16().copy())
    hidden, inter, experts, topk = 512, 256, 8, 4
    w1_rows = 2 * inter
    n_k64_w1, n_n32_w1 = hidden // 64, w1_rows // 32
    n_k64_w2, n_n32_w2 = inter // 64, hidden // 32
    rates = [BVT_RATES[e % len(BVT_RATES)] for e in range(experts)]
    torch.manual_seed(44800)
    w1_chunks, w2_chunks, w1_offs, w2_offs = [], [], [], []
    c1 = c2 = 0
    for r in rates:
        sb = N32K64_RATE_SB_BYTES[r]
        nb1, nb2 = n_n32_w1 * n_k64_w1 * sb, n_n32_w2 * n_k64_w2 * sb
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
        "w1_row_scales": torch.full((experts, w1_rows), 0.01, dtype=torch.float16),
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": torch.full((experts, hidden), 0.01, dtype=torch.float16),
        "codebook_lut_u16": lut_hyb,
    }
    meta = {
        "codebook": "bvt-pair8k-e4m3",
        "alphabet": "e4m3",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": "0,1,3,5,6,7",
        "rate_k_step": "3,4,5,6,7,8",
        "rate_s_bits": "11,11,11,10,9,8",
        "gated": "1",
        "activation": "silu",
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = BvtNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=True,
        activation="silu",
        swiglu_limit=0.0,
        regime1_max_m=128,
        use_pdl=True,
    )
    progs = compile_bvt_programs(rt.program_spec, 16, 0)
    rt.install_compiled_programs(progs, 16, None)
    scratch = torch.empty(
        bvt_capacity_scratch_nbytes(rt.program_spec, 16),
        dtype=torch.uint8,
        device=dev,
    )
    # 1) Single-channel outlier per 128-block -> all 32 lanes quantize to E4M3=+-448
    amp = 1.74 * (128.0**0.5)
    for m_tok in (1, 2, 5, 6):
        x = torch.zeros((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        x[:, 0::128] = amp
        ids = torch.randint(0, experts, (m_tok, topk), dtype=torch.int32, device=dev)
        wts = torch.full((m_tok, topk), 1.0 / topk, dtype=torch.float32, device=dev)
        y0 = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        y1 = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=dev)
        rt(x, wts, ids, y0, scratch=scratch, force_regime=0)
        rt(x, wts, ids, y1, scratch=scratch, force_regime=1)
        torch.cuda.synchronize()
        assert torch.isfinite(y0).all(), (
            f"Regime 0 non-finite on E4M3=448 outlier at M={m_tok}"
        )
        assert torch.isfinite(y1).all(), (
            f"Regime 1 non-finite on E4M3=448 outlier at M={m_tok}"
        )
        cos = torch.nn.functional.cosine_similarity(
            y0.float().flatten(), y1.float().flatten(), dim=0
        ).item()
        assert cos > 0.99, (
            f"Regime 0 vs 1 drift on E4M3=448 outlier at M={m_tok}: cos={cos:.6f}"
        )
    # 2) Large uncapped SwiGLU activation stressing DecW2 s_x_h2 power-of-two normalization
    x_big = torch.randn((2, hidden), dtype=torch.bfloat16, device=dev) * 25.0
    ids2 = torch.randint(0, experts, (2, topk), dtype=torch.int32, device=dev)
    wts2 = torch.full((2, topk), 1.0 / topk, dtype=torch.float32, device=dev)
    y0_b = torch.empty((2, hidden), dtype=torch.bfloat16, device=dev)
    y1_b = torch.empty((2, hidden), dtype=torch.bfloat16, device=dev)
    rt(x_big, wts2, ids2, y0_b, scratch=scratch, force_regime=0)
    rt(x_big, wts2, ids2, y1_b, scratch=scratch, force_regime=1)
    torch.cuda.synchronize()
    assert torch.isfinite(y0_b).all() and torch.isfinite(y1_b).all()
    assert (
        torch.nn.functional.cosine_similarity(
            y0_b.float().flatten(), y1_b.float().flatten(), dim=0
        ).item()
        > 0.99
    )


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt_hyb_e4m3_tail64_i576_e4m3_448_and_ws_f32_chunk2048_cuda():
    """Verify HYB-E4M3 I_local=576 tail-64 (BVT4-009/010), worst-case E4M3=448 LUT HFMA2 dot, and 2048-token ws_f32 L2 chunking."""
    from b12x.moe._shared.p8.bvt.lut import build_canonical_hyb8k_d2_u16
    from b12x.moe._shared.p8.bvt.ops import N32K64_RATE_SB_BYTES
    from b12x.moe._shared.p8.bvt.tuning import BvtLaunchConfig
    from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_bvt32_experts

    dev = torch.device("cuda:0")
    # 1) I_local=576 (TP=4 tail-64: 576 % 128 == 64) across all 3 regimes + planner wrapper
    lut_hyb = torch.from_numpy(build_canonical_hyb8k_d2_u16().copy())
    hidden, inter, experts, topk = 512, 576, 8, 4
    w1_rows = 2 * inter
    n_k64_w1, n_n32_w1 = hidden // 64, w1_rows // 32
    n_k64_w2, n_n32_w2 = inter // 64, hidden // 32
    rates = [BVT_RATES[e % len(BVT_RATES)] for e in range(experts)]
    torch.manual_seed(57600)
    w1_chunks, w2_chunks, w1_offs, w2_offs = [], [], [], []
    c1 = c2 = 0
    for r in rates:
        sb = N32K64_RATE_SB_BYTES[r]
        nb1, nb2 = n_n32_w1 * n_k64_w1 * sb, n_n32_w2 * n_k64_w2 * sb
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
        "w1_row_scales": torch.full((experts, w1_rows), 0.01, dtype=torch.float16),
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": torch.full((experts, hidden), 0.01, dtype=torch.float16),
        "codebook_lut_u16": lut_hyb,
    }
    meta = {
        "codebook": "bvt-pair8k-e4m3",
        "alphabet": "e4m3",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": "hash_msb_d2",
        "rate_ids": "[0, 1, 3, 5, 6, 7]",
        "rate_k_step": "[3, 4, 5, 6, 7, 8]",
        "rate_s_bits": "[11, 11, 11, 10, 9, 8]",
        "gated": "1",
        "activation": "silu",
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "4",
        "rank": "0",
        "layer": "0",
    }
    rt = BvtNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=4,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=True,
        activation="silu",
        swiglu_limit=0.0,
        regime1_max_m=128,
        use_pdl=True,
    )
    assert rt.use_noalloc is True and rt.m16_w1_4w_min_m == 48
    # BVT4-010: planner wrapper must accept hyb_n32k64 I_local=576 (% 64 == 0)
    prep = prepare_trellismx_bvt32_experts(rt, meta, top_k=topk)
    assert trellismx_p8_attachment(prep).contract.intermediate_size == inter

    for m_tok in (1, 6, 32, 160):
        x = torch.randn((m_tok, hidden), dtype=torch.bfloat16, device=dev) * 0.25
        ids = torch.randint(0, experts, (m_tok, topk), dtype=torch.int32, device=dev)
        wts = torch.softmax(
            torch.randn((m_tok, topk), dtype=torch.float32, device=dev), dim=-1
        )
        if m_tok <= 6:
            nb = rt.scratch_specs(dev, m_tok)[0].nbytes
            sc = torch.empty((nb,), dtype=torch.uint8, device=dev)
            y0 = rt(x, wts, ids, scratch=sc, force_regime=0)
            y1 = rt(x, wts, ids, scratch=sc, force_regime=1)
            torch.cuda.synchronize()
            assert torch.isfinite(y0).all() and torch.isfinite(y1).all()
            cos = torch.nn.functional.cosine_similarity(
                y0.float().flatten(), y1.float().flatten(), dim=0
            ).item()
            assert cos > 0.995, f"I=576 M={m_tok} R0 vs R1 cos={cos:.6f}"
        elif m_tok == 32:
            nb = rt.scratch_specs(dev, m_tok)[0].nbytes
            sc = torch.empty((nb,), dtype=torch.uint8, device=dev)
            y4 = rt(
                x,
                wts,
                ids,
                scratch=sc,
                config=BvtLaunchConfig(arm="m16_4w", use_noalloc=True),
            )
            y8 = rt(
                x,
                wts,
                ids,
                scratch=sc,
                config=BvtLaunchConfig(arm="m16_8w", use_noalloc=True),
            )
            torch.cuda.synchronize()
            assert torch.isfinite(y4).all() and torch.isfinite(y8).all()
            cos = torch.nn.functional.cosine_similarity(
                y4.float().flatten(), y8.float().flatten(), dim=0
            ).item()
            assert cos > 0.999, f"I=576 M=32 4W vs 8W cos={cos:.6f}"
        else:
            cfg_f32 = BvtLaunchConfig(arm="ws_f32", use_noalloc=True)
            cfg_fp16 = BvtLaunchConfig(arm="ws_fp16", use_noalloc=True)
            cfg_m16 = BvtLaunchConfig(arm="m16_4w", use_noalloc=True)
            nb = max(
                rt.scratch_specs(dev, m_tok, config=c)[0].nbytes
                for c in (cfg_f32, cfg_fp16, cfg_m16)
            )
            sc = torch.empty((nb,), dtype=torch.uint8, device=dev)
            y_f32 = rt(x, wts, ids, scratch=sc, config=cfg_f32)
            y_fp16 = rt(x, wts, ids, scratch=sc, config=cfg_fp16)
            y_m16 = rt(x, wts, ids, scratch=sc, config=cfg_m16)
            torch.cuda.synchronize()
            assert torch.isfinite(y_f32).all() and torch.isfinite(y_fp16).all()
            assert torch.equal(y_m16, y_fp16)
            rel = float(
                (y_f32.float() - y_fp16.float()).norm()
                / y_fp16.float().norm().clamp(min=1e-6)
            )
            cos_ws = torch.nn.functional.cosine_similarity(
                y_f32.float().flatten(), y_fp16.float().flatten(), dim=0
            ).item()
            assert rel < 6e-3 and cos_ws > 0.9999, (
                f"I=576 M=160 ws_f32 vs ws_fp16 rel_l2={rel:.6f} cos={cos_ws:.6f}"
            )

    # 2) Worst-case E4M3=448.0 LUT (0x7E7E) + extreme activation -> HFMA2 dot bounded by 25,088 < 65,504 (0 NaN/Inf!)
    # Use row_scale=1e-3 so output stays within FP16 route_out range (~4096) while LUT stays at full +-448.0!
    lut_448 = torch.full((4096,), 0x7E7E, dtype=torch.uint16)
    tensors_448 = {
        **tensors,
        "codebook_lut_u16": lut_448,
        "w1_row_scales": torch.full((experts, w1_rows), 1e-3, dtype=torch.float16),
        "w2_row_scales": torch.full((experts, hidden), 1e-3, dtype=torch.float16),
    }
    rt_448 = BvtNativeTPMoE(
        tensors_448,
        meta,
        layer=0,
        tp_rank=0,
        world_size=4,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=True,
        activation="silu",
        swiglu_limit=0.0,
        regime1_max_m=128,
        use_pdl=True,
    )
    sc448 = torch.empty(
        (rt_448.scratch_specs(dev, 4)[0].nbytes,), dtype=torch.uint8, device=dev
    )
    x_ext = torch.zeros((4, hidden), dtype=torch.bfloat16, device=dev)
    x_ext[:, 0::128] = 1.74 * (128.0**0.5)
    ids4 = torch.randint(0, experts, (4, topk), dtype=torch.int32, device=dev)
    wts4 = torch.full((4, topk), 1.0 / topk, dtype=torch.float32, device=dev)
    y0_448 = rt_448(x_ext, wts4, ids4, scratch=sc448, force_regime=0)
    y1_448 = rt_448(x_ext, wts4, ids4, scratch=sc448, force_regime=1)
    torch.cuda.synchronize()
    assert torch.isfinite(y0_448).all(), (
        "HFMA2 Regime 0 produced NaN/Inf on E4M3=448 LUT!"
    )
    assert torch.isfinite(y1_448).all(), "Regime 1 produced NaN/Inf on E4M3=448 LUT!"
    cos_448 = torch.nn.functional.cosine_similarity(
        y0_448.float().flatten(), y1_448.float().flatten(), dim=0
    ).item()
    assert cos_448 > 0.995, f"E4M3=448 LUT R0 vs R1 mismatch: cos={cos_448:.6f}"

    # 3) Win 3: 2048-token L2-resident ws_f32 prefill chunking at M=4096 (2 chunks, reduced scratch) vs ws_fp16
    M_big = 4096
    cfg_f32 = BvtLaunchConfig(arm="ws_f32", use_noalloc=True)
    cfg_fp16 = BvtLaunchConfig(arm="ws_fp16", use_noalloc=True)
    nb_f32_2048 = rt.scratch_specs(dev, 2048, config=cfg_f32)[0].nbytes
    nb_f32_4096 = rt.scratch_specs(dev, M_big, config=cfg_f32)[0].nbytes
    assert nb_f32_4096 == nb_f32_2048, (
        f"ws_f32 scratch should cap at 2048 tokens: {nb_f32_4096} != {nb_f32_2048}"
    )
    nb_fp16_4096 = rt.scratch_specs(dev, M_big, config=cfg_fp16)[0].nbytes
    sc_f32 = torch.empty((nb_f32_4096,), dtype=torch.uint8, device=dev)
    sc_fp16 = torch.empty((nb_fp16_4096,), dtype=torch.uint8, device=dev)
    x_big = torch.randn((M_big, hidden), dtype=torch.bfloat16, device=dev) * 0.25
    ids_big = torch.randint(0, experts, (M_big, topk), dtype=torch.int32, device=dev)
    wts_big = torch.softmax(
        torch.randn((M_big, topk), dtype=torch.float32, device=dev), dim=-1
    )
    y_chunk = rt(x_big, wts_big, ids_big, scratch=sc_f32, config=cfg_f32)
    y_ref = rt(x_big, wts_big, ids_big, scratch=sc_fp16, config=cfg_fp16)
    torch.cuda.synchronize()
    assert torch.isfinite(y_chunk).all() and torch.isfinite(y_ref).all()
    rel_big = float(
        (y_chunk.float() - y_ref.float()).norm() / y_ref.float().norm().clamp(min=1e-6)
    )
    cos_big = torch.nn.functional.cosine_similarity(
        y_chunk.float().flatten(), y_ref.float().flatten(), dim=0
    ).item()
    assert rel_big < 6e-3 and cos_big > 0.9999, (
        f"ws_f32 2048-chunk M=4096 vs ws_fp16 rel_l2={rel_big:.6f} cos={cos_big:.6f}"
    )


def _build_distinct_dual2_lut_u16():
    """Build a valid 4096-entry [P1_4K_D4 | P2_4K_D4] LUT with two distinct 2048-entry halves."""
    import numpy as np
    from b12x.moe._shared.p8.bvt.lut import build_canonical_hyb8k_d2_u16

    base = build_canonical_hyb8k_d2_u16().copy()
    p1 = base[:2048].copy()
    p2 = np.roll(base[2048:4096], 137).copy()
    return np.concatenate([p1, p2], axis=0).astype(np.uint16)


def _decode_hyb_n32k64_plane_py(
    raw_bytes,
    *,
    n_n32: int,
    n_k64: int,
    sb_bytes: int,
    plane_off: int,
    plane_rate: int,
    lut_u16,
    sign_xor_mode: str,
    rate_s_bits_packed: int,
):
    """Independent pure-NumPy single-plane HYB-N32K64 decoder (matches bvt ops.py verbatim)."""
    import numpy as np
    from b12x.moe._shared.p8.bvt.ops import (
        N32K64_RATE_KSTEP,
        N32K64_RATE_SB_BYTES,
        n32k64_win_bits,
    )

    e4m3_tbl = _e4m3_byte_to_f32_table()
    k_step = N32K64_RATE_KSTEP[plane_rate]
    win_bits = n32k64_win_bits(plane_rate, rate_s_bits_packed)
    win_mask = np.uint32((1 << win_bits) - 1)
    n_words = N32K64_RATE_SB_BYTES[plane_rate] // 128
    bb_hi = 16 if (k_step & 1) != 0 else 0

    sb_all = raw_bytes.view(np.uint32).reshape(n_n32, n_k64, sb_bytes // 4)
    w_off = plane_off // 4
    sb_u32 = sb_all[:, :, w_off : w_off + n_words * 32]
    lane_w = np.empty((n_n32, n_k64, 32, n_words), dtype=np.uint32)
    if n_words == 3:
        lane_w[:, :, :, 0:2] = sb_u32[:, :, 0:64].reshape(n_n32, n_k64, 32, 2)
        lane_w[:, :, :, 2] = sb_u32[:, :, 64:96]
    elif n_words == 4:
        lane_w[:, :, :, 0:4] = sb_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
    elif n_words == 5:
        lane_w[:, :, :, 0:4] = sb_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4] = sb_u32[:, :, 128:160]
    elif n_words == 6:
        lane_w[:, :, :, 0:4] = sb_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:6] = sb_u32[:, :, 128:192].reshape(n_n32, n_k64, 32, 2)
    elif n_words == 7:
        lane_w[:, :, :, 0:4] = sb_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:6] = sb_u32[:, :, 128:192].reshape(n_n32, n_k64, 32, 2)
        lane_w[:, :, :, 6] = sb_u32[:, :, 192:224]
    else:
        lane_w[:, :, :, 0:4] = sb_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:8] = sb_u32[:, :, 128:256].reshape(n_n32, n_k64, 32, 4)

    lanes = np.arange(32, dtype=np.int64)
    src_lanes = (lanes & 0x1C) | ((lanes + 1) & 3)
    if n_words == 3:
        w0, w1, w2 = lane_w[..., 0], lane_w[..., 1], lane_w[..., 2]
        ab0 = (w0 & 0xFFFF) | ((w1 >> 16) << 16)
        halo_ab = ab0[:, :, src_lanes]
        a1 = (w1 & 0xFFFF) | ((halo_ab & 0xFFFF) << 16)
        sl_a = [w0, a1]
        sl_b = [w1, w2, halo_ab >> 16]
    elif n_words == 4:
        w0, w1, w2, w3 = (lane_w[..., i] for i in range(4))
        ab0 = (w0 & 0xFFFF) | ((w2 & 0xFFFF) << 16)
        halo_ab = ab0[:, :, src_lanes]
        sl_a = [w0, w1, halo_ab & 0xFFFF]
        sl_b = [w2, w3, halo_ab >> 16]
    elif n_words == 5:
        w0, w1, w2, w3, w4 = (lane_w[..., i] for i in range(5))
        ab0 = (w0 & 0xFFFF) | ((w2 >> 16) << 16)
        halo_ab = ab0[:, :, src_lanes]
        a2 = (w2 & 0xFFFF) | ((halo_ab & 0xFFFF) << 16)
        sl_a = [w0, w1, a2]
        sl_b = [w2, w3, w4, halo_ab >> 16]
    elif n_words == 6:
        w0, w1, w2, w3, w4, w5 = (lane_w[..., i] for i in range(6))
        ab0 = (w0 & 0xFFFF) | ((w3 & 0xFFFF) << 16)
        halo_ab = ab0[:, :, src_lanes]
        sl_a = [w0, w1, w2, halo_ab & 0xFFFF]
        sl_b = [w3, w4, w5, halo_ab >> 16]
    elif n_words == 7:
        w0, w1, w2, w3, w4, w5, w6 = (lane_w[..., i] for i in range(7))
        ab0 = (w0 & 0xFFFF) | ((w3 >> 16) << 16)
        halo_ab = ab0[:, :, src_lanes]
        a3 = (w3 & 0xFFFF) | ((halo_ab & 0xFFFF) << 16)
        sl_a = [w0, w1, w2, a3]
        sl_b = [w3, w4, w5, w6, halo_ab >> 16]
    else:
        w0, w1, w2, w3, w4, w5, w6, w7 = (lane_w[..., i] for i in range(8))
        ab0 = (w0 & 0xFFFF) | ((w4 & 0xFFFF) << 16)
        halo_ab = ab0[:, :, src_lanes]
        sl_a = [w0, w1, w2, w3, halo_ab & 0xFFFF]
        sl_b = [w4, w5, w6, w7, halo_ab >> 16]

    def _decode_slice(sl, base_bit):
        out_blk = np.empty((n_n32, n_k64, 32, 32), dtype=np.float32)
        lut_n = len(lut_u16)
        for ni in range(4):
            for pi in range(4):
                p_idx = ni * 4 + pi
                bpos = base_bit + p_idx * k_step
                wi = bpos >> 5
                sh = bpos & 31
                if sh == 0:
                    win = sl[wi]
                elif sh + win_bits <= 32:
                    win = sl[wi] >> np.uint32(sh)
                else:
                    win = (sl[wi] >> np.uint32(sh)) | (sl[wi + 1] << np.uint32(32 - sh))
                idx = (win & win_mask).astype(np.uint64)
                h = (
                    (idx * np.uint64(0x61C86A4D) + np.uint64(0x85EBCA6B))
                    & np.uint64(0xFFFFFFFF)
                ).astype(np.uint32)
                if sign_xor_mode == "pair_msb_swap":
                    eff_n = 2048 if lut_n >= 4096 else lut_n
                    lb = eff_n.bit_length() - 1
                    sr = 29 - lb
                    lut_idx = (h >> np.uint32(sr)) & np.uint32(eff_n - 1)
                    q = lut_u16[lut_idx].astype(np.uint32)
                    swap = (h & np.uint32(0x20000000)) != 0
                    q_sw = ((q & 0xFF) << 8) | (q >> 8)
                    q = np.where(swap, q_sw, q)
                else:
                    lb = lut_n.bit_length() - 1
                    sr = 30 - lb
                    lut_idx = (h >> np.uint32(sr)) & np.uint32(lut_n - 1)
                    q = lut_u16[lut_idx].astype(np.uint32)
                sgn0 = ((h >> np.uint32(30)) & np.uint32(1)) << np.uint32(7)
                sgn1 = ((h >> np.uint32(31)) & np.uint32(1)) << np.uint32(7)
                b0 = ((q & np.uint32(0xFF)) ^ sgn0).astype(np.uint8)
                b1 = (((q >> np.uint32(8)) & np.uint32(0xFF)) ^ sgn1).astype(np.uint8)
                f0_rt = e4m3_tbl[b0].reshape(n_n32, n_k64, 8, 4)
                f1_rt = e4m3_tbl[b1].reshape(n_n32, n_k64, 8, 4)
                row_slice = slice(ni * 8, (ni + 1) * 8)
                half_off = (pi // 2) * 16
                sub_off = (pi % 2) * 2
                for t4 in range(4):
                    c_base = half_off + t4 * 4 + sub_off
                    out_blk[:, :, row_slice, c_base] = f0_rt[:, :, :, t4]
                    out_blk[:, :, row_slice, c_base + 1] = f1_rt[:, :, :, t4]
        return out_blk

    full = np.concatenate([_decode_slice(sl_a, 0), _decode_slice(sl_b, bb_hi)], axis=-1)
    return full.transpose(0, 2, 1, 3).reshape(n_n32 * 32, n_k64 * 64)


def _decode_hyb_n32k64_matrix_py(
    codes_u8,
    offset: int,
    rate: int,
    row_scales_f16,
    lut_u16,
    *,
    rows: int,
    cols: int,
    sign_xor_mode: str,
    rate_s_bits_packed: int,
):
    """Exact pure-NumPy decoder for single-plane & dual-plane {8,9,10,12} HYB-N32K64 matrices."""
    import numpy as np
    from b12x.moe._shared.p8.bvt.ops import (
        N32K64_RATE_SB_BYTES,
        dual2_plane_params,
        is_dual2_rate,
    )

    sb_bytes = N32K64_RATE_SB_BYTES[rate]
    n_n32 = rows // 32
    n_k64 = cols // 64
    raw_bytes = (
        codes_u8.detach().cpu().numpy()[offset : offset + n_n32 * n_k64 * sb_bytes]
    )
    r_hi, r_lo, lo_off, _, lo_scale = dual2_plane_params(rate, "hyb_n32k64")
    mat = _decode_hyb_n32k64_plane_py(
        raw_bytes,
        n_n32=n_n32,
        n_k64=n_k64,
        sb_bytes=sb_bytes,
        plane_off=0,
        plane_rate=r_hi,
        lut_u16=lut_u16[:2048] if sign_xor_mode == "pair_msb_swap" else lut_u16,
        sign_xor_mode=sign_xor_mode,
        rate_s_bits_packed=rate_s_bits_packed,
    )
    if is_dual2_rate(rate):
        mat_lo = _decode_hyb_n32k64_plane_py(
            raw_bytes,
            n_n32=n_n32,
            n_k64=n_k64,
            sb_bytes=sb_bytes,
            plane_off=lo_off,
            plane_rate=r_lo,
            lut_u16=lut_u16[2048:4096],
            sign_xor_mode=sign_xor_mode,
            rate_s_bits_packed=rate_s_bits_packed,
        )
        mat = mat + np.float32(lo_scale) * mat_lo
    scales = row_scales_f16.detach().cpu().float().numpy().reshape(rows, 1)
    return mat * scales


def _quantize_mxfp8_f32_np(arr):
    t = torch.from_numpy(arr.copy()).to(torch.float32)
    orig = t.shape
    blocks = t.reshape(-1, 32)
    amax = blocks.abs().amax(dim=-1)
    req = (amax / 448.0).clamp(min=2.0**-126)
    exp = torch.ceil(torch.log2(req)).to(torch.int32).clamp(-126, 127)
    sf = torch.where(amax == 0, torch.full_like(exp, 127), exp + 127)
    scale = torch.pow(2.0, (sf - 127).to(torch.float32)).unsqueeze(-1)
    q = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.to(torch.float32) * scale).reshape(orig).numpy()


def _golden_hyb_n32k64_forward_py(
    rt: BvtNativeTPMoE,
    x_bf16: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    quantize_mid: bool = True,
) -> torch.Tensor:
    """Exact FP32 golden forward reference for hyb_n32k64 (supports per-matrix xor/LUT, dual2, gated/ungated)."""
    import numpy as np

    h128 = _h128_matrix_f32()
    x = x_bf16.detach().cpu().float().numpy()
    if rt.apply_h128_in:
        x = (x.reshape(x.shape[0], -1, 128) @ h128).reshape(x.shape)
    x = _k32_perm_128(x.reshape(x.shape[0], -1, 128)).reshape(x.shape)
    x = _quantize_mxfp8_f32_np(x)

    w1_lut = rt.pair8k_lut_u8.detach().cpu().numpy().view(np.uint16).reshape(-1)
    w2_lut = rt.w2_lut_u8.detach().cpu().numpy().view(np.uint16).reshape(-1)
    w1_rates = rt.w1_expert_rates.detach().cpu().numpy()
    w2_rates = rt.w2_expert_rates.detach().cpu().numpy()
    w1_offs = rt.w1_expert_offsets.detach().cpu().numpy()
    w2_offs = rt.w2_expert_offsets.detach().cpu().numpy()
    ids = topk_ids.detach().cpu().numpy()
    wts = topk_weights.detach().cpu().float().numpy()
    active_e = sorted({int(e) for e in ids.ravel() if 0 <= int(e) < rt.experts})
    w1_rows = (2 * rt.intermediate) if rt.gated else rt.intermediate
    w1_mats = {
        e: _decode_hyb_n32k64_matrix_py(
            rt.w1_codes,
            int(w1_offs[e]),
            int(w1_rates[e]),
            rt.w1_row_scales[e],
            w1_lut,
            rows=w1_rows,
            cols=rt.hidden,
            sign_xor_mode=rt.w1_sign_xor_mode,
            rate_s_bits_packed=rt.rate_s_bits_packed,
        )
        for e in active_e
    }
    w2_mats = {
        e: _decode_hyb_n32k64_matrix_py(
            rt.w2_codes,
            int(w2_offs[e]),
            int(w2_rates[e]),
            rt.w2_row_scales[e],
            w2_lut,
            rows=rt.hidden,
            cols=rt.intermediate,
            sign_xor_mode=rt.w2_sign_xor_mode,
            rate_s_bits_packed=rt.rate_s_bits_packed,
        )
        for e in active_e
    }
    M = x.shape[0]
    out = np.zeros((M, rt.hidden), dtype=np.float32)
    lim = float(rt.clamp_scale)
    for m in range(M):
        for k in range(rt.topk):
            e = int(ids[m, k])
            if e < 0 or e >= rt.experts:
                continue
            gu = w1_mats[e] @ x[m]
            if rt.gated:
                g = gu[: rt.intermediate]
                u = gu[rt.intermediate :]
                if lim > 0.0:
                    g = np.minimum(g, lim)
                    u = np.clip(u, -lim, lim)
                if rt.activation == "silu":
                    act = (g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))) * u
                else:
                    r = np.maximum(g, 0.0)
                    act = (r * r) * u
            else:
                if rt.activation == "clamped_relu2" and lim > 0.0:
                    r = np.maximum(lim * np.tanh(gu / lim), 0.0)
                else:
                    r = np.maximum(gu, 0.0)
                act = r * r
            if rt.apply_h128_mid:
                act = (act.reshape(-1, 128) @ h128).reshape(-1)
            act = _k32_perm_128(act.reshape(-1, 128)).reshape(-1)
            if quantize_mid:
                act = _quantize_mxfp8_f32_np(act)
            out[m] += float(wts[m, k]) * (w2_mats[e] @ act)
    return torch.from_numpy(out)


def _make_hyb_n32k64_runtime(
    *,
    w1_rates: list[int],
    w2_rates: list[int],
    w1_sign_xor_mode: str,
    w2_sign_xor_mode: str,
    w1_lut_u16,
    w2_lut_u16=None,
    hidden: int = 512,
    inter: int = 256,
    topk: int = 2,
    gated: bool = True,
    activation: str = "silu",
    swiglu_limit: float = 0.0,
    device: torch.device | str = "cpu",
    seed: int = 41000,
):
    from b12x.moe._shared.p8.bvt.ops import N32K64_RATE_SB_BYTES

    assert len(w1_rates) == len(w2_rates)
    experts = len(w1_rates)
    w1_rows = (2 * inter) if gated else inter
    n_k64_w1, n_n32_w1 = hidden // 64, w1_rows // 32
    n_k64_w2, n_n32_w2 = inter // 64, hidden // 32
    g = torch.Generator(device="cpu").manual_seed(seed)
    w1_chunks, w2_chunks, w1_offs, w2_offs = [], [], [], []
    c1 = c2 = 0
    for r1, r2 in zip(w1_rates, w2_rates):
        nb1 = n_n32_w1 * n_k64_w1 * N32K64_RATE_SB_BYTES.get(r1, 1024)
        nb2 = n_n32_w2 * n_k64_w2 * N32K64_RATE_SB_BYTES.get(r2, 1024)
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), generator=g, dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), generator=g, dtype=torch.uint8))
        c1 += nb1
        c2 += nb2
    tensors = {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(w1_rates, dtype=torch.uint8),
        "w1_row_scales": (
            0.004 + 0.003 * torch.rand((experts, w1_rows), generator=g)
        ).to(torch.float16),
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(w2_rates, dtype=torch.uint8),
        "w2_row_scales": (
            0.004 + 0.003 * torch.rand((experts, hidden), generator=g)
        ).to(torch.float16),
        "codebook_lut_u16": torch.as_tensor(w1_lut_u16, dtype=torch.uint16),
    }
    meta = {
        "codebook": "bvt-pair8k-e4m3",
        "alphabet": "e4m3",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": w1_sign_xor_mode,
        "rate_ids": "0,1,3,5,6,7",
        "rate_k_step": "3,4,5,6,7,8",
        "rate_s_bits": "11,11,11,10,9,8",
        "gated": "1" if gated else "0",
        "activation": activation,
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    return BvtNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=torch.device(device),
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=gated,
        activation=activation,
        swiglu_limit=swiglu_limit,
        w1_sign_xor_mode=w1_sign_xor_mode,
        w2_sign_xor_mode=w2_sign_xor_mode,
        w2_codebook_lut_u16=w2_lut_u16,
        regime1_max_m=128,
        use_pdl=True,
    )


def test_bvt_bvt4_dual2_alphabet_and_per_matrix_contract_cpu():
    """Verify BVT v4 dual-plane rate alphabet {8,9,10,12}, reserved {2,4,11}, per-matrix xor/LUT, and fail-closed checks."""
    from b12x.moe._shared.p8.bvt.lut import (
        PAIR8K_DUAL2_RATE_IDS,
        PAIR8K_RESERVED_RATE_IDS,
        build_canonical_hyb8k_d2_u16,
    )
    from b12x.moe._shared.p8.bvt.ops import (
        N32K64_RATE_SB_BYTES,
        P8K_RATE_SB_BYTES,
        RATE_450_DUAL2,
        RATE_500_DUAL2,
        RATE_550_DUAL2,
        RATE_600_DUAL2,
        dual2_plane_params,
    )
    from b12x.moe._shared.p8.bvt.runtime import _bvt_bundle_key

    assert PAIR8K_DUAL2_RATE_IDS == frozenset({8, 9, 10, 12})
    assert PAIR8K_RESERVED_RATE_IDS == frozenset({2, 4, 11})
    assert P8K_RATE_SB_BYTES[RATE_550_DUAL2] == 1408
    assert P8K_RATE_SB_BYTES[RATE_600_DUAL2] == 1536
    assert N32K64_RATE_SB_BYTES[RATE_550_DUAL2] == 1408
    assert N32K64_RATE_SB_BYTES[RATE_600_DUAL2] == 1536
    assert dual2_plane_params(RATE_450_DUAL2, "hyb_n32k64") == (3, 1, 640, 125, 0.25)
    assert dual2_plane_params(RATE_500_DUAL2, "hyb_n32k64") == (3, 3, 640, 125, 0.25)
    assert dual2_plane_params(RATE_550_DUAL2, "hyb_n32k64") == (5, 3, 768, 124, 0.125)
    assert dual2_plane_params(RATE_600_DUAL2, "hyb_n32k64") == (5, 5, 768, 124, 0.125)
    assert dual2_plane_params(RATE_550_DUAL2, "hyb_4x32") == (5, 3, 384, 124, 0.125)
    assert dual2_plane_params(RATE_600_DUAL2, "hyb_4x32") == (5, 5, 384, 124, 0.125)

    lut_d2 = build_canonical_hyb8k_d2_u16().copy()
    lut_dual = _build_distinct_dual2_lut_u16()

    # Valid 4.10 bpw mixed runtime (distinct W2 LUT) vs shared LUT
    rt_mixed = _make_hyb_n32k64_runtime(
        w1_rates=[7, 7, 7, 7],
        w2_rates=[7, 12, 8, 7],
        w1_sign_xor_mode="hash_msb_d2",
        w2_sign_xor_mode="pair_msb_swap",
        w1_lut_u16=lut_d2,
        w2_lut_u16=lut_dual,
    )
    assert rt_mixed.w1_sign_xor_mode == "hash_msb_d2"
    assert rt_mixed.w2_sign_xor_mode == "pair_msb_swap"
    assert rt_mixed.allow_dual2_w1 is False
    assert rt_mixed.allow_dual2_hi_w1 is False
    assert rt_mixed.allow_dual2_w2 is True
    assert rt_mixed.allow_dual2_hi_w2 is False
    assert "w2_lut_u16" in rt_mixed.persistent_tensors
    assert rt_mixed.w2_codebook_lut_u16.data_ptr() == rt_mixed.w2_lut_u16.data_ptr()

    rt_shared = _make_hyb_n32k64_runtime(
        w1_rates=[7, 7, 7, 7],
        w2_rates=[7, 12, 8, 7],
        w1_sign_xor_mode="hash_msb_d2",
        w2_sign_xor_mode="pair_msb_swap",
        w1_lut_u16=lut_dual,
        w2_lut_u16=None,
    )
    assert "w2_lut_u16" not in rt_shared.persistent_tensors
    assert rt_mixed.resident_nbytes - rt_shared.resident_nbytes == 8192

    rt_hi = _make_hyb_n32k64_runtime(
        w1_rates=[7, 7, 7, 7],
        w2_rates=[7, 9, 10, 8],
        w1_sign_xor_mode="hash_msb_d2",
        w2_sign_xor_mode="pair_msb_swap",
        w1_lut_u16=lut_d2,
        w2_lut_u16=lut_dual,
    )
    assert rt_hi.allow_dual2_w2 is True and rt_hi.allow_dual2_hi_w2 is True
    assert _bvt_bundle_key(rt_mixed.program_spec, 0) != _bvt_bundle_key(
        rt_hi.program_spec, 0
    )

    # Fail-closed: dual2 in W1 with hash_msb_d2, dual2 in W2 with hash_msb_d2, short LUT, reserved {2,4,11}
    for bad_d2 in (8, 9, 10, 12):
        with pytest.raises(ValueError, match="w1_expert_rates"):
            _make_hyb_n32k64_runtime(
                w1_rates=[bad_d2, 7],
                w2_rates=[8, 12],
                w1_sign_xor_mode="hash_msb_d2",
                w2_sign_xor_mode="pair_msb_swap",
                w1_lut_u16=lut_d2,
                w2_lut_u16=lut_dual,
            )
        with pytest.raises(ValueError, match="w2_expert_rates"):
            _make_hyb_n32k64_runtime(
                w1_rates=[8, 12],
                w2_rates=[bad_d2, 7],
                w1_sign_xor_mode="pair_msb_swap",
                w2_sign_xor_mode="hash_msb_d2",
                w1_lut_u16=lut_dual,
                w2_lut_u16=lut_d2,
            )
    with pytest.raises(ValueError, match="lut_entries >= 4096"):
        _make_hyb_n32k64_runtime(
            w1_rates=[7, 7],
            w2_rates=[8, 12],
            w1_sign_xor_mode="hash_msb_d2",
            w2_sign_xor_mode="pair_msb_swap",
            w1_lut_u16=lut_d2,
            w2_lut_u16=lut_dual[:2048],
        )
    for reserved in (2, 4, 11):
        with pytest.raises(ValueError, match="reserved"):
            _make_hyb_n32k64_runtime(
                w1_rates=[7, 7],
                w2_rates=[reserved, 7],
                w1_sign_xor_mode="pair_msb_swap",
                w2_sign_xor_mode="pair_msb_swap",
                w1_lut_u16=lut_dual,
            )


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt_hyb_n32k64_mixed_410bpw_dual_lut_cuda():
    """Verify gated-SiLU 4.10 bpw mixed MoE (W1=hash_msb_d2 R400 + W2=pair_msb_swap {R400,R450,R500}, distinct LUTs) across M=1,2,4,16,128,320."""
    from b12x.moe._shared.p8.bvt.lut import build_canonical_hyb8k_d2_u16

    dev = torch.device("cuda:0")
    lut_w1 = build_canonical_hyb8k_d2_u16().copy()
    lut_w2 = _build_distinct_dual2_lut_u16()
    rt = _make_hyb_n32k64_runtime(
        w1_rates=[7, 7, 7, 7, 7, 7],
        w2_rates=[7, 12, 8, 7, 12, 8],
        w1_sign_xor_mode="hash_msb_d2",
        w2_sign_xor_mode="pair_msb_swap",
        w1_lut_u16=lut_w1,
        w2_lut_u16=lut_w2,
        hidden=512,
        inter=256,
        topk=2,
        gated=True,
        activation="silu",
        swiglu_limit=10.0,
        device=dev,
        seed=41041,
    )
    assert rt.allow_dual2_w1 is False and rt.allow_dual2_w2 is True
    assert rt.allow_dual2_hi_w2 is False
    progs = compile_bvt_programs(rt.program_spec, 320, 0, force_prefill=True)
    rt.install_compiled_programs(progs, 320, None)
    scratch = torch.empty(
        bvt_capacity_scratch_nbytes(rt.program_spec, 320),
        dtype=torch.uint8,
        device=dev,
    )
    eff_r0_max_r = (
        min(rt.regime0_max_r, 24)
        if ((rt.n_sms <= 64) or (getattr(rt, "_device_cc", None) == (12, 1)))
        else rt.regime0_max_r
    )
    for m_tok in (1, 2, 4, 16, 128, 320):
        torch.manual_seed(4100 + m_tok)
        x = torch.randn((m_tok, 512), dtype=torch.bfloat16, device=dev) * 0.35
        ids = torch.stack(
            [(torch.arange(m_tok, device=dev) * 2 + k) % 6 for k in range(2)],
            dim=-1,
        ).to(torch.int32)
        wts = torch.softmax(
            torch.randn((m_tok, 2), dtype=torch.float32, device=dev), dim=-1
        )
        out = rt(x, wts, ids, scratch=scratch)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"4.10 bpw mixed M={m_tok} non-finite"
        in_regime0 = m_tok * 2 <= eff_r0_max_r
        ref = _golden_hyb_n32k64_forward_py(
            rt, x, wts, ids, quantize_mid=(not in_regime0)
        )
        cos = torch.nn.functional.cosine_similarity(
            out.cpu().double().flatten(), ref.double().flatten(), dim=0
        ).item()
        min_cos = 0.99999 if in_regime0 else 0.99998
        assert cos >= min_cos, f"4.10 bpw mixed M={m_tok}: cos={cos:.7f} < {min_cos}"


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("gated,activation", [(True, "silu"), (False, "clamped_relu2")])
def test_bvt_hyb_n32k64_r550_r600_sfb124_gated_and_ungated_cuda(
    gated: bool, activation: str
):
    """Verify R550_DUAL2 (9) and R600_DUAL2 (10) (sfb=124 = 0.125x) across gated-SiLU and ungated M=1,4,16,128,320."""
    dev = torch.device("cuda:0")
    lut_dual = _build_distinct_dual2_lut_u16()
    rt = _make_hyb_n32k64_runtime(
        w1_rates=[5, 8, 9, 10, 12, 9],
        w2_rates=[7, 12, 8, 9, 10, 10],
        w1_sign_xor_mode="pair_msb_swap",
        w2_sign_xor_mode="pair_msb_swap",
        w1_lut_u16=lut_dual,
        w2_lut_u16=None,
        hidden=512,
        inter=256,
        topk=2,
        gated=gated,
        activation=activation,
        swiglu_limit=10.0,
        device=dev,
        seed=55600 + (1 if gated else 2),
    )
    assert rt.allow_dual2_w1 is True and rt.allow_dual2_hi_w1 is True
    assert rt.allow_dual2_w2 is True and rt.allow_dual2_hi_w2 is True
    progs = compile_bvt_programs(rt.program_spec, 320, 0, force_prefill=True)
    rt.install_compiled_programs(progs, 320, None)
    scratch = torch.empty(
        bvt_capacity_scratch_nbytes(rt.program_spec, 320),
        dtype=torch.uint8,
        device=dev,
    )
    eff_r0_max_r = (
        min(rt.regime0_max_r, 24)
        if ((rt.n_sms <= 64) or (getattr(rt, "_device_cc", None) == (12, 1)))
        else rt.regime0_max_r
    )
    for m_tok in (1, 4, 16, 128, 320):
        torch.manual_seed(5560 + m_tok + (0 if gated else 100))
        x = torch.randn((m_tok, 512), dtype=torch.bfloat16, device=dev) * 0.35
        ids = torch.stack(
            [(torch.arange(m_tok, device=dev) * 2 + k) % 6 for k in range(2)],
            dim=-1,
        ).to(torch.int32)
        wts = torch.softmax(
            torch.randn((m_tok, 2), dtype=torch.float32, device=dev), dim=-1
        )
        out = rt(x, wts, ids, scratch=scratch)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), (
            f"R550/R600 gated={gated} M={m_tok} non-finite"
        )
        in_regime0 = m_tok * 2 <= eff_r0_max_r
        ref = _golden_hyb_n32k64_forward_py(
            rt, x, wts, ids, quantize_mid=(not in_regime0)
        )
        cos = torch.nn.functional.cosine_similarity(
            out.cpu().double().flatten(), ref.double().flatten(), dim=0
        ).item()
        min_cos = 0.99999 if in_regime0 else 0.99998
        assert cos >= min_cos, (
            f"R550/R600 gated={gated} M={m_tok}: cos={cos:.7f} < {min_cos}"
        )
