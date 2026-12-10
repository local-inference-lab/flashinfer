"""Wave 32.3 GPU verification for clean-ported b12x GEMM & bf16_gemv improvements."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes
from b12x._lib.dense_gemm.compile import _get_compiled_prefill_128x256_swiglu_quant
from b12x._lib.dense_gemm.execution import dense_gemm
from b12x.gemm import bf16_gemv, wo_projection
from b12x.gemm._shared.wo_mxfp8 import (
    dequantize_mxfp8_rows_torch,
    quantize_mxfp8_rows_torch,
    quantize_wo_projection_weights_mxfp8_torch,
)
from b12x.gemm.bf16_gemv._tuning import GemvConfig, TUNING as BF16_TUNING
from b12x.gemm.blockscaled._epilogues import swiglu_down_streamk_bytes
from b12x.gemm.wo_projection._tuning import WoProjectionConfig
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.device import DeviceIdentity
from b12x.testing.reference.helpers import require_b12x

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _quantize_mxfp8_operand(x: torch.Tensor):
    """Quantize BF16 [M, K] -> (values [M, K, 1] fp8, scale_mma, scale_rows)."""
    q = quantize_mxfp8_rows_torch(x, retain_scale_rows=True)
    return q.values.unsqueeze(-1), q.scale_mma, q.scale_rows


def _mxfp8_reference(a_vals, a_rows, b_vals, b_rows) -> torch.Tensor:
    a_fp = dequantize_mxfp8_rows_torch(a_vals.squeeze(-1), a_rows).float()
    b_fp = dequantize_mxfp8_rows_torch(b_vals.squeeze(-1), b_rows).float()
    return (a_fp @ b_fp.T).to(torch.bfloat16)


@cuda_required
@pytest.mark.parametrize("with_out", [False, True])
@pytest.mark.parametrize("with_workspace", [False, True])
def test_bf16_gemv_persistent_flags_custom_ops(with_out: bool, with_workspace: bool):
    """Verify persistent_flags bypass ops across all 4 (out, workspace) combinations."""
    torch.manual_seed(32301)
    m, n, k = 8, 32, 5120
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") / k**0.5).bfloat16()
    out = torch.empty(m, n, device="cuda", dtype=torch.float32) if with_out else None
    ws = (
        torch.empty(1 << 20, device="cuda", dtype=torch.uint8)
        if with_workspace
        else None
    )
    flags = torch.zeros(1024, device="cuda", dtype=torch.uint32)

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as sess:
        decl = bf16_gemv.plan(
            bf16_gemv.query_from_call(x, w, out=out, output_dtype=torch.float32),
            override=GemvConfig(backend="tc", split_k=4),
        )
        sess.prepare(
            (
                decl.request(
                    name="bf16_flags",
                    prepare_call=lambda s: PreparedCall(
                        run=lambda: s.run(x, w, out=out, workspace=ws, flags=flags)
                    ),
                ),
            )
        )
        res = bf16_gemv.mm(
            x,
            w,
            plan=decl,
            out=out,
            output_dtype=torch.float32,
            workspace=ws,
            flags=flags,
        )
    ref = x.float() @ w.float().T
    torch.testing.assert_close(res, ref, rtol=1e-3, atol=1e-3)
    if with_out:
        assert res.data_ptr() == out.data_ptr()


def test_bf16_gemv_smalln_prefer_tc_up_to_m8_on_sm120():
    """SM120 small-N (N<=64, K>=4096) prefers TC-GEMV cleanly up to M=8 without env vars."""
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    for m in (4, 6, 8):
        q = bf16_gemv.GemvQuery(
            source_dtype="bfloat16",
            weight_dtype="bfloat16",
            max_rows=m,
            in_features=5120,
            out_features=32,
            source_contiguous=True,
            source_aligned=True,
            weight_contiguous=True,
            weight_aligned=True,
            output_dtype="bfloat16",
            autotune_effort="default",
        )
        sm120_default = BF16_TUNING.default_config(q, sm120)
        assert sm120_default.backend == "tc"
        sm120_choices = {c for _, c in BF16_TUNING.choices(q, sm120)}
        assert sm120_default in sm120_choices
        assert all(c.backend != "simt" for c in sm120_choices)
        # Low-SM GB10 preserves simt default membership cleanly.
        gb10_default = BF16_TUNING.default_config(q, gb10)
        gb10_choices = {c for _, c in BF16_TUNING.choices(q, gb10)}
        assert gb10_default in gb10_choices


@cuda_required
@pytest.mark.parametrize("tile", [(64, 64, 64, 2, 2), (64, 128, 64, 4, 2)])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_bf16_prefill_direct_vec_matches_reference(tile, out_dtype):
    """Bf16PrefillKernel direct_fp32_acc + coalesced vec_epilogue matches FP32 reference."""
    torch.manual_seed(32302)
    m, n, k = 513, 384, 5120
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") / k**0.5).bfloat16()
    out = torch.empty(m, n, device="cuda", dtype=out_dtype)
    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as sess:
        decl = bf16_gemv.plan(
            bf16_gemv.query_from_call(x, w, out=out),
            override=GemvConfig(backend="prefill", prefill_tile=tile),
        )
        sess.prepare(
            (
                decl.request(
                    name="bf16_pf",
                    prepare_call=lambda s: PreparedCall(
                        run=lambda: s.run(x, w, out=out)
                    ),
                ),
            )
        )
        res = bf16_gemv.mm(x, w, out=out, plan=decl)
    ref = (x.float() @ w.float().T).to(out_dtype)
    tol = 2e-4 if out_dtype == torch.float32 else 1.5e-2
    torch.testing.assert_close(res, ref, rtol=tol, atol=tol)


@cuda_required
@pytest.mark.parametrize(
    "atom_241,use_sk", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize(
    "m,n,k",
    [
        # 1-wave Stream-K tail: (640/128)*(4096/256) = 5*16 = 80 tiles (< 188)
        (640, 4096, 5120),
        # 2-wave Stream-K tail: (1536/128)*(4096/256) = 12*16 = 192 tiles (rem=4)
        (1536, 4096, 5120),
        # Multi-wave + odd M boundary
        (1029, 2560, 5120),
    ],
)
def test_prefill_128x256_v15_dp_and_streamk_parity(atom_241, use_sk, m, n, k):
    """Verify 288t Prefill128x256 v1.5 (421 DP, 241 DP, 241 reverse-segment SK)."""
    require_b12x()
    torch.manual_seed(32303 + m)
    a_bf = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 4
    b_bf = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 4
    a_vals, a_mma, a_rows = _quantize_mxfp8_operand(a_bf)
    b_vals, b_mma, b_rows = _quantize_mxfp8_operand(b_bf)
    ref = _mxfp8_reference(a_vals, a_rows, b_vals, b_rows)

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    sk_bytes = streamk_required_bytes(m, n, 1, k, sm_count)
    ws = (
        torch.empty(sk_bytes, device="cuda", dtype=torch.uint8)
        if (use_sk and sk_bytes > 0)
        else None
    )
    out = dense_gemm(
        (a_vals, a_mma),
        (b_vals, b_mma),
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        mma_tiler_mn=(128, 256),
        load_path="tma",
        swap_ab=False,
        expected_m=m,
        _split_k_workspace=ws,
        _tile_k_override=64,
        _prefill_atom_241_override=atom_241,
        _prefill_streamk_override=use_sk,
    )[:, :, 0]
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() >= 0.9999


@cuda_required
@pytest.mark.parametrize(
    "atom_241,use_sk", [(False, False), (True, False), (True, True)]
)
def test_prefill_128x256_quantize_c_coalesced_parity(atom_241, use_sk):
    """Verify coalesced 128B .cs quantize_c epilogue on Prefill128x256 (DP & Stream-K)."""
    require_b12x()
    torch.manual_seed(32304)
    m, n, k = 640, 2048, 5120
    a_bf = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 4
    b_bf = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 4
    a_vals, a_mma, a_rows = _quantize_mxfp8_operand(a_bf)
    b_vals, b_mma, b_rows = _quantize_mxfp8_operand(b_bf)
    ref_bf = _mxfp8_reference(a_vals, a_rows, b_vals, b_rows)
    ref_q = quantize_mxfp8_rows_torch(ref_bf, retain_scale_rows=True)
    ref_deq = dequantize_mxfp8_rows_torch(ref_q.values, ref_q.scale_rows).float()

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    sk_bytes = streamk_required_bytes(m, n, 1, k, sm_count)
    ws = (
        torch.empty(sk_bytes, device="cuda", dtype=torch.uint8)
        if (use_sk and sk_bytes > 0)
        else None
    )
    qv = torch.empty((m, n), device="cuda", dtype=torch.float8_e4m3fn)
    qsr = torch.empty((m, n // 32), device="cuda", dtype=torch.float8_e8m0fnu)
    m_tiles = (m + 127) // 128
    k_tiles = (n + 127) // 128
    qsm_phys = torch.empty(
        (m_tiles, k_tiles, 32, 4, 4), device="cuda", dtype=torch.uint8
    )
    qsm_view = qsm_phys.view(torch.float8_e8m0fnu).permute(2, 3, 0, 4, 1).unsqueeze(-1)

    dense_gemm(
        (a_vals, a_mma),
        (b_vals, b_mma),
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        mma_tiler_mn=(128, 256),
        load_path="tma",
        swap_ab=False,
        expected_m=m,
        _quantized_c=(qv, qsr, qsm_view),
        _split_k_workspace=ws,
        _tile_k_override=64,
        _prefill_atom_241_override=atom_241,
        _prefill_streamk_override=use_sk,
    )
    actual_deq = dequantize_mxfp8_rows_torch(qv, qsr.unsqueeze(0)).float()
    cos = F.cosine_similarity(actual_deq.flatten(), ref_deq.flatten(), dim=0)
    assert cos.item() >= 0.9995


@cuda_required
@pytest.mark.parametrize(
    "atom_241,use_sk", [(False, False), (True, False), (True, True)]
)
def test_prefill_128x256_swiglu_quant_single_bar_parity(atom_241, use_sk):
    """Verify 288t Prefill128x256SwiGLUQuantKernel (single-barrier epilogue, DP & SK)."""
    require_b12x()
    torch.manual_seed(32305)
    m, n_half, k = 640, 1024, 5120
    a_bf = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 4
    b_bf = torch.randn(2 * n_half, k, device="cuda", dtype=torch.bfloat16) / 4
    a_vals, a_mma, a_rows = _quantize_mxfp8_operand(a_bf)
    b_vals, b_mma, b_rows = _quantize_mxfp8_operand(b_bf)

    # B is standard sh_up layout: [gate (n_half rows), up (n_half rows)]
    a_fp = dequantize_mxfp8_rows_torch(a_vals.squeeze(-1), a_rows).float()
    b_fp = dequantize_mxfp8_rows_torch(b_vals.squeeze(-1), b_rows).float()
    raw = a_fp @ b_fp.T  # [m, 2 * n_half]
    gate = raw[:, :n_half]
    up = raw[:, n_half:]
    ref_swiglu = (F.silu(gate) * up).to(torch.bfloat16)
    ref_q = quantize_mxfp8_rows_torch(ref_swiglu, retain_scale_rows=True)
    ref_deq = dequantize_mxfp8_rows_torch(ref_q.values, ref_q.scale_rows).float()

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    runner = _get_compiled_prefill_128x256_swiglu_quant(
        n_half=n_half,
        k=k,
        sm_count=sm_count,
        alpha_is_one=True,
        write_scale_rows=True,
        atom_shape_241=atom_241,
        use_streamk=use_sk,
    )
    qv = torch.empty((m, n_half), device="cuda", dtype=torch.float8_e4m3fn)
    qsr = torch.empty((m, n_half // 32), device="cuda", dtype=torch.float8_e8m0fnu)
    m_tiles = (m + 127) // 128
    k_tiles = (n_half + 127) // 128
    qsm_phys = torch.empty(
        (m_tiles, k_tiles, 32, 4, 4), device="cuda", dtype=torch.uint8
    )

    sk_bytes = swiglu_down_streamk_bytes(m, n_half, k, sm_count)
    assert sk_bytes > 0
    ws = torch.empty(sk_bytes, device="cuda", dtype=torch.uint8) if use_sk else None

    runner(
        a_vals.squeeze(-1),
        b_vals.squeeze(-1),
        a_mma,
        b_mma,
        qv,
        qsm_phys,
        quant_c_scale_rows_gpu=qsr,
        streamk_workspace_gpu=ws,
    )
    actual_deq = dequantize_mxfp8_rows_torch(qv, qsr.unsqueeze(0)).float()
    cos = F.cosine_similarity(actual_deq.flatten(), ref_deq.flatten(), dim=0)
    assert cos.item() >= 0.999


@cuda_required
def test_wo_projection_prefill_streamk_end_to_end():
    """Verify WO projection with _WOScratchWithStreamK and v15_241_sk on GPU."""
    from b12x.gemm.wo_projection._preparation import _WOScratchWithStreamK

    require_b12x()
    torch.manual_seed(32306)
    # groups=4, gw=2048, rank=512 -> inner=2048 so both wo_a and wo_b have K>=2048 (k_tiles=32)
    m, groups, gw, rank, hidden = 640, 4, 2048, 512, 5120
    inner = groups * rank
    x = torch.randn(m, groups, gw, device="cuda", dtype=torch.bfloat16) / 4
    w_a_bf = (
        torch.randn(groups, rank, gw, device="cuda", dtype=torch.bfloat16) / gw**0.5
    )
    w_b_bf = (
        torch.randn(hidden, inner, device="cuda", dtype=torch.bfloat16) / inner**0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a_bf, w_b_bf)

    cfg = WoProjectionConfig(
        wo_a_mma_tiler_mn=(128, 256),
        wo_a_tile_k=64,
        wo_a_prefill_variant="v15_241_sk",
        wo_b_mma_tiler_mn=(128, 256),
        wo_b_tile_k=64,
        wo_b_prefill_variant="v15_241_sk",
    )
    caps = wo_projection.Caps(
        device="cuda",
        max_tokens=m,
        groups=groups,
        group_width=gw,
        rank=rank,
        hidden=hidden,
        dtype=torch.bfloat16,
    )
    specs = ()
    scratch_state_holder = []

    def _prepare(state):
        nonlocal specs
        scratch_state_holder.append(state._scratch_state)
        specs = state._scratch_state.scratch_specs()
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in specs
        )
        binding = state.bind(scratch=scratch, source_tgd=x, weights=weights)
        return PreparedCall(run=lambda: state.run(binding))

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as sess:
        decl = wo_projection.plan(caps, override=cfg)
        sess.prepare((decl.request(name="wo_sk", prepare_call=_prepare),))
        assert isinstance(scratch_state_holder[0], _WOScratchWithStreamK)
        assert scratch_state_holder[0].sk_nbytes > 0
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in specs
        )
        binding = wo_projection.bind(
            decl, scratch=scratch, source_tgd=x, weights=weights
        )
        res = wo_projection.run(binding=binding, plan=decl)

    mid = torch.einsum("mgd,grd->mgr", x.float(), w_a_bf.float()).reshape(m, inner)
    ref = (mid @ w_b_bf.float().T).to(torch.bfloat16)
    cos = F.cosine_similarity(res.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() >= 0.995
