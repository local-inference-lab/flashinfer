"""Regression tests for H24 MLA attn_sink overflow/empty-row NaN and all-masked (-1) row LSE."""

from __future__ import annotations

import math

import pytest
import torch

_SM_SCALE = 1.0 / math.sqrt(512.0)
_LOG2_E = 1.0 / math.log(2.0)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")
    major, _ = torch.cuda.get_device_capability(device)
    if major != 12:
        pytest.skip(f"SM120 required, got SM{major}x")
    torch.cuda.set_device(device)
    return device


def _make_dsv41_caches(device, gen, *, swa_len: int, idx_len: int, page_size: int = 64):
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )

    n_swa = max(((swa_len + page_size - 1) // page_size) * page_size, page_size)
    swa_kv = (torch.randn((n_swa, 512), device=device, generator=gen) * 0.25).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    n_idx = max(((idx_len + page_size - 1) // page_size) * page_size, page_size)
    idx_kv = (torch.randn((n_idx, 512), device=device, generator=gen) * 0.25).bfloat16()
    idx_cache = pack_deepseek_v41_cache_reference(
        idx_kv, page_size=page_size, cache_kind="indexed"
    )
    return swa_cache, idx_cache


def _build_stress_sink(device: torch.device) -> torch.Tensor:
    """24-head sink mixing -inf, huge positive (+100 -> exp2(sink-gmax) > 2^128), and normal."""
    sink = torch.full((24,), 0.5, dtype=torch.float32, device=device)
    sink[0:8] = float("-inf")
    sink[8:16] = 100.0
    return sink


def _check_stress_sink_lse(
    lse_base2: torch.Tensor,
    sink: torch.Tensor,
    *,
    empty_rows: tuple[int, ...],
    valid_row: int,
) -> None:
    assert not torch.isnan(lse_base2).any(), f"NaN in LSE: {lse_base2}"
    for r in empty_rows:
        # Heads 0..7: empty/all-masked row + sink=-inf -> exact -inf (never NaN).
        assert torch.isneginf(lse_base2[r, 0:8]).all(), (
            f"row {r} heads 0..7 expected -inf, got {lse_base2[r, 0:8]}"
        )
        # Heads 8..15: empty/all-masked row + sink=+100 -> exact 100*log2(e).
        expected_hi = sink[8:16] * _LOG2_E
        assert torch.allclose(lse_base2[r, 8:16], expected_hi, atol=1e-2, rtol=1e-4), (
            f"row {r} heads 8..15 expected {expected_hi}, got {lse_base2[r, 8:16]}"
        )
        # Heads 16..23: empty/all-masked row + sink=0.5 -> exact 0.5*log2(e).
        expected_norm = sink[16:24] * _LOG2_E
        assert torch.allclose(
            lse_base2[r, 16:24], expected_norm, atol=1e-2, rtol=1e-4
        ), f"row {r} heads 16..23 expected {expected_norm}, got {lse_base2[r, 16:24]}"

    # Valid row: all heads must be finite (no +inf overflow on heads 8..15).
    assert torch.isfinite(lse_base2[valid_row]).all(), (
        f"valid row {valid_row} LSE non-finite: {lse_base2[valid_row]}"
    )
    # Huge sink dominates valid scores -> lse ~= 100 * log2(e).
    assert torch.allclose(
        lse_base2[valid_row, 8:16], sink[8:16] * _LOG2_E, atol=1e-1, rtol=1e-3
    )


def test_h24_single_pass_attn_sink_overflow_and_neg_inf_empty_row() -> None:
    """All 4 H24 single-pass epilogues must handle sink=-inf on empty rows and sink-gmax >= 90."""
    from b12x.attention._shared.mla.h24_decode import run_h24_decode
    from b12x.attention._shared.mla.h24_prefill import run_h24_prefill
    from b12x.gemm._shared.wo_mxfp8 import empty_mxfp8_rows_for_dense_gemm

    device = _require_sm120()
    page_size = 64
    rows = 4
    gen = torch.Generator(device=device).manual_seed(4101)
    swa_cache, idx_cache = _make_dsv41_caches(
        device, gen, swa_len=64, idx_len=64, page_size=page_size
    )
    q = (torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25).bfloat16()
    sink = _build_stress_sink(device)

    # Row 0: empty (len=0); Row 1: all -1 indices with len=64; Rows 2..3: valid.
    swa_indices = (
        torch.arange(64, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .repeat(rows, 1)
        .contiguous()
    )
    swa_indices[1].fill_(-1)
    idx_indices = (
        torch.arange(64, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .repeat(rows, 1)
        .contiguous()
    )
    idx_indices[1].fill_(-1)
    swa_lengths = torch.tensor([0, 64, 64, 64], device=device, dtype=torch.int32)
    idx_lengths = torch.tensor([0, 64, 64, 64], device=device, dtype=torch.int32)

    # 1. H24 decode single-pass (s7_epilogue_h24).
    out_dec, lse_dec = run_h24_decode(
        q,
        swa_cache,
        swa_indices,
        swa_lengths,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        indexed_k_cache=idx_cache,
        indexed_indices=idx_indices,
        indexed_topk_lengths=idx_lengths,
        indexed_page_size=page_size,
        attn_sink=sink,
        return_lse=True,
        lse_scale="base2",
        num_splits=1,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_dec).all()
    assert (out_dec[0] == 0).all()
    assert (out_dec[1] == 0).all()
    assert out_dec[2, 8:16].float().abs().max().item() <= 1e-4
    _check_stress_sink_lse(lse_dec, sink, empty_rows=(0, 1), valid_row=2)

    # 2. H24 prefill single-pass BF16 (_s7_epilogue_h24_contig).
    out_pre, lse_pre = run_h24_prefill(
        q,
        swa_cache,
        swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        num_splits=1,
        use_v2=True,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_pre).all()
    assert (out_pre[0] == 0).all()
    assert (out_pre[1] == 0).all()
    assert out_pre[2, 8:16].float().abs().max().item() <= 1e-4
    _check_stress_sink_lse(lse_pre, sink, empty_rows=(0, 1), valid_row=2)

    # 3. H24 prefill single-pass fused MXFP8 inv-RoPE (_s7_epilogue_mxfp8_inv_rope_h24).
    groups, hpg = 3, 8
    theta = torch.randn((rows, 32), device=device, dtype=torch.float32, generator=gen)
    inv_angles = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).contiguous()
    xq_inv = empty_mxfp8_rows_for_dense_gemm(
        rows, hpg * 512, num_groups=groups, device=device
    )
    _, _, lse_inv = run_h24_prefill(
        q,
        swa_cache,
        swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        out_mxfp8_values=xq_inv.values,
        out_mxfp8_scale_mma=xq_inv.scale_mma,
        inv_rope_angles=inv_angles,
        mxfp8_heads_per_group=hpg,
        num_splits=1,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(xq_inv.values.float()).all()
    _check_stress_sink_lse(lse_inv, sink, empty_rows=(0, 1), valid_row=2)

    # 4. H24 prefill single-pass fused MXFP8 WO (_s7_epilogue_mxfp8_wo_h24, empty fast-exit disabled).
    positions = torch.arange(rows, device=device, dtype=torch.int64)
    xq_wo = empty_mxfp8_rows_for_dense_gemm(
        rows, hpg * 512, num_groups=groups, device=device
    )
    lse_wo = torch.empty((rows, 24), dtype=torch.float32, device=device)
    _, ret_lse_wo = run_h24_prefill(
        q,
        swa_cache,
        swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        lse_out=lse_wo,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        mxfp8_wo_out=xq_wo,
        positions=positions,
        cos_sin_cache=inv_angles,
        mxfp8_heads_per_group=hpg,
        num_splits=1,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(xq_wo.values.float()).all()
    _check_stress_sink_lse(ret_lse_wo, sink, empty_rows=(0, 1), valid_row=2)


def test_mla_all_minus_one_rows_emit_neg_inf_lse_when_sink_is_none() -> None:
    """All-(-1) rows with section_len > 0 & attn_sink=None must emit O=0 and LSE=-inf (not -6.37e28)."""
    from b12x.attention._shared.mla.h24_decode import run_h24_decode
    from b12x.attention._shared.mla.h24_prefill import run_h24_prefill
    from b12x.attention._shared.mla.prefill import run_unified_prefill
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    device = _require_sm120()
    page_size = 64
    rows = 4
    gen = torch.Generator(device=device).manual_seed(4102)
    swa_cache, idx_cache = _make_dsv41_caches(
        device, gen, swa_len=128, idx_len=128, page_size=page_size
    )
    q24 = (torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25).bfloat16()

    swa_indices = (
        torch.arange(128, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .repeat(rows, 1)
        .contiguous()
    )
    idx_indices = (
        torch.arange(128, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .repeat(rows, 1)
        .contiguous()
    )
    # Row 0: empty (len=0); Row 1: all -1 with len=128; Row 2: first half -1, second half valid; Row 3: all valid.
    swa_indices[1].fill_(-1)
    idx_indices[1].fill_(-1)
    swa_indices[2, :64].fill_(-1)
    idx_indices[2, :64].fill_(-1)
    swa_lengths = torch.tensor([0, 128, 128, 128], device=device, dtype=torch.int32)
    idx_lengths = torch.tensor([0, 128, 128, 128], device=device, dtype=torch.int32)

    # 1. H24 decode single-pass (num_splits=1) and split-K (num_splits=4).
    out_d1, lse_d1 = run_h24_decode(
        q24,
        swa_cache,
        swa_indices,
        swa_lengths,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        indexed_k_cache=idx_cache,
        indexed_indices=idx_indices,
        indexed_topk_lengths=idx_lengths,
        indexed_page_size=page_size,
        attn_sink=None,
        return_lse=True,
        lse_scale="base2",
        num_splits=1,
    )
    out_d4, lse_d4 = run_h24_decode(
        q24,
        swa_cache,
        swa_indices,
        swa_lengths,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        indexed_k_cache=idx_cache,
        indexed_indices=idx_indices,
        indexed_topk_lengths=idx_lengths,
        indexed_page_size=page_size,
        attn_sink=None,
        return_lse=True,
        lse_scale="base2",
        num_splits=4,
    )
    torch.cuda.synchronize(device)
    for tag, out, lse in (
        ("h24_dec_s1", out_d1, lse_d1),
        ("h24_dec_s4", out_d4, lse_d4),
    ):
        assert (out[0] == 0).all() and (out[1] == 0).all(), (
            f"{tag}: non-zero empty/masked O"
        )
        assert torch.isneginf(lse[0]).all(), f"{tag}: row 0 LSE {lse[0]}"
        assert torch.isneginf(lse[1]).all(), f"{tag}: all-(-1) row 1 LSE {lse[1]}"
        assert torch.isfinite(lse[2:]).all(), f"{tag}: valid rows non-finite LSE"
    # Half-(-1) row 2 split-K merge must match single-pass closely.
    assert (out_d4[2].float() - out_d1[2].float()).abs().max().item() <= 2e-2
    assert (lse_d4[2] - lse_d1[2]).abs().max().item() <= 5e-3

    # 2. H24 prefill single-pass (num_splits=1) and split-K (num_splits=4).
    for splits in (1, 4):
        out_p, lse_p = run_h24_prefill(
            q24,
            swa_cache,
            swa_indices,
            sm_scale=_SM_SCALE,
            page_block_size=page_size,
            topk_length=swa_lengths,
            attn_sink=None,
            extra_kv_cache=idx_cache,
            extra_indices=idx_indices,
            extra_topk_length=idx_lengths,
            extra_page_block_size=page_size,
            num_splits=splits,
        )
        torch.cuda.synchronize(device)
        assert (out_p[0] == 0).all() and (out_p[1] == 0).all()
        assert torch.isneginf(lse_p[0]).all()
        assert torch.isneginf(lse_p[1]).all(), (
            f"h24_prefill splits={splits}: all-(-1) row 1 leaked LSE {lse_p[1]}"
        )
        assert torch.isfinite(lse_p[2:]).all()

    # 3. Non-H24 prefill_mg path (use_h24=False, mg_enabled=True).
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    out_mg, lse_mg = run_unified_prefill(
        q=q24,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=None,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        traits_override=traits,
        mg_enabled=True,
        use_h24=False,
    )
    torch.cuda.synchronize(device)
    assert (out_mg[0] == 0).all() and (out_mg[1] == 0).all()
    assert torch.isneginf(lse_mg[0]).all()
    assert torch.isneginf(lse_mg[1]).all(), (
        f"prefill_mg: all-(-1) row 1 leaked LSE {lse_mg[1]}"
    )
    assert torch.isfinite(lse_mg[2:]).all()

    # 4. Non-H24 decode_math path (16 heads -> decode_math.py).
    from b12x.attention._shared.mla.kernel import run_unified_decode
    from .test_mla_h24_native import _make_decode_workspace

    q16 = q24[:, :16, :].contiguous()
    ws = _make_decode_workspace(rows, 16, 4, device)
    out_dm, lse_dm = run_unified_decode(
        q_all=q16,
        swa_k_cache=swa_cache,
        swa_indices=swa_indices,
        swa_topk_lengths=swa_lengths,
        workspace=ws,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        indexed_k_cache=idx_cache,
        indexed_indices=idx_indices,
        indexed_topk_lengths=idx_lengths,
        indexed_page_size=page_size,
        attn_sink=None,
        return_lse=True,
        traits_override=traits,
    )
    torch.cuda.synchronize(device)
    assert (out_dm[0] == 0).all() and (out_dm[1] == 0).all()
    assert torch.isneginf(lse_dm[0]).all()
    assert torch.isneginf(lse_dm[1]).all(), (
        f"decode_math: all-(-1) row 1 leaked LSE {lse_dm[1]}"
    )
    assert torch.isfinite(lse_dm[2:]).all()


def test_mla_selected_nan_propagates_to_o_and_lse_with_finite_sink() -> None:
    """Selected-NaN rows must propagate NaN to both O and LSE even when attn_sink is finite."""
    from b12x.attention._shared.mla.h24_decode import run_h24_decode
    from b12x.attention._shared.mla.h24_prefill import run_h24_prefill
    from b12x.attention._shared.mla.prefill import run_unified_prefill
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )
    from b12x.gemm._shared.wo_mxfp8 import empty_mxfp8_rows_for_dense_gemm

    device = _require_sm120()
    page_size = 64
    rows = 4
    gen = torch.Generator(device=device).manual_seed(4103)
    swa_cache, idx_cache = _make_dsv41_caches(
        device, gen, swa_len=64, idx_len=64, page_size=page_size
    )
    q = (torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25).bfloat16()
    # Row 0 has a NaN query element so every selected KV score is NaN (gmax=-1e30, gsum=NaN),
    # exercising both the (gsum != gsum) row-validity guard and the NaN-preserving LSE sink fold.
    q[0, :, 0] = float("nan")

    swa_indices = (
        torch.arange(64, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .repeat(rows, 1)
        .contiguous()
    )
    idx_indices = (
        torch.arange(64, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .repeat(rows, 1)
        .contiguous()
    )
    # Row 0: valid indices + NaN scores; Row 1: all -1 indices (masked); Row 2: valid finite; Row 3: empty.
    swa_indices[1].fill_(-1)
    idx_indices[1].fill_(-1)
    swa_lengths = torch.tensor([64, 64, 64, 0], device=device, dtype=torch.int32)
    idx_lengths = torch.tensor([64, 64, 64, 0], device=device, dtype=torch.int32)

    finite_sink = torch.full((24,), 0.5, dtype=torch.float32, device=device)
    expected_sink_lse = finite_sink * _LOG2_E

    for sink in (finite_sink, None):
        tag = "finite_sink" if sink is not None else "no_sink"

        # 1. H24 decode single-pass (s7_epilogue_h24).
        out_dec, lse_dec = run_h24_decode(
            q,
            swa_cache,
            swa_indices,
            swa_lengths,
            sm_scale=_SM_SCALE,
            swa_page_size=page_size,
            indexed_k_cache=idx_cache,
            indexed_indices=idx_indices,
            indexed_topk_lengths=idx_lengths,
            indexed_page_size=page_size,
            attn_sink=sink,
            return_lse=True,
            lse_scale="base2",
            num_splits=1,
        )
        torch.cuda.synchronize(device)
        assert torch.isnan(out_dec[0]).all(), f"h24_decode ({tag}): row 0 O not NaN"
        assert torch.isnan(lse_dec[0]).all(), (
            f"h24_decode ({tag}): row 0 LSE swallowed NaN -> {lse_dec[0]}"
        )
        assert torch.isfinite(out_dec[2]).all() and torch.isfinite(lse_dec[2]).all()
        if sink is not None:
            assert torch.allclose(lse_dec[1], expected_sink_lse, atol=1e-2, rtol=1e-4)
            assert torch.allclose(lse_dec[3], expected_sink_lse, atol=1e-2, rtol=1e-4)
        else:
            assert torch.isneginf(lse_dec[1]).all() and torch.isneginf(lse_dec[3]).all()

        # 2. H24 prefill single-pass BF16 (_s7_epilogue_h24_contig).
        out_pre, lse_pre = run_h24_prefill(
            q,
            swa_cache,
            swa_indices,
            sm_scale=_SM_SCALE,
            page_block_size=page_size,
            topk_length=swa_lengths,
            attn_sink=sink,
            extra_kv_cache=idx_cache,
            extra_indices=idx_indices,
            extra_topk_length=idx_lengths,
            extra_page_block_size=page_size,
            num_splits=1,
            use_v2=True,
        )
        torch.cuda.synchronize(device)
        assert torch.isnan(out_pre[0]).all(), f"h24_prefill ({tag}): row 0 O not NaN"
        assert torch.isnan(lse_pre[0]).all(), (
            f"h24_prefill ({tag}): row 0 LSE swallowed NaN -> {lse_pre[0]}"
        )
        assert torch.isfinite(out_pre[2]).all() and torch.isfinite(lse_pre[2]).all()

        # 3. H24 prefill single-pass fused MXFP8 inv-RoPE (_s7_epilogue_mxfp8_inv_rope_h24).
        groups, hpg = 3, 8
        theta = torch.randn(
            (rows, 32), device=device, dtype=torch.float32, generator=gen
        )
        inv_angles = torch.cat(
            [torch.cos(theta), torch.sin(theta)], dim=-1
        ).contiguous()
        xq_inv = empty_mxfp8_rows_for_dense_gemm(
            rows, hpg * 512, num_groups=groups, device=device
        )
        _, _, lse_inv = run_h24_prefill(
            q,
            swa_cache,
            swa_indices,
            sm_scale=_SM_SCALE,
            page_block_size=page_size,
            topk_length=swa_lengths,
            attn_sink=sink,
            extra_kv_cache=idx_cache,
            extra_indices=idx_indices,
            extra_topk_length=idx_lengths,
            extra_page_block_size=page_size,
            out_mxfp8_values=xq_inv.values,
            out_mxfp8_scale_mma=xq_inv.scale_mma,
            inv_rope_angles=inv_angles,
            mxfp8_heads_per_group=hpg,
            num_splits=1,
        )
        torch.cuda.synchronize(device)
        assert torch.isnan(lse_inv[0]).all(), (
            f"h24_prefill_inv_rope ({tag}): row 0 LSE swallowed NaN -> {lse_inv[0]}"
        )
        assert torch.isfinite(lse_inv[2]).all()

        # 4. H24 prefill single-pass fused MXFP8 WO (_s7_epilogue_mxfp8_wo_h24).
        positions = torch.arange(rows, device=device, dtype=torch.int64)
        xq_wo = empty_mxfp8_rows_for_dense_gemm(
            rows, hpg * 512, num_groups=groups, device=device
        )
        lse_wo = torch.empty((rows, 24), dtype=torch.float32, device=device)
        _, ret_lse_wo = run_h24_prefill(
            q,
            swa_cache,
            swa_indices,
            sm_scale=_SM_SCALE,
            page_block_size=page_size,
            topk_length=swa_lengths,
            attn_sink=sink,
            lse_out=lse_wo,
            extra_kv_cache=idx_cache,
            extra_indices=idx_indices,
            extra_topk_length=idx_lengths,
            extra_page_block_size=page_size,
            mxfp8_wo_out=xq_wo,
            positions=positions,
            cos_sin_cache=inv_angles,
            mxfp8_heads_per_group=hpg,
            num_splits=1,
        )
        torch.cuda.synchronize(device)
        assert torch.isnan(ret_lse_wo[0]).all(), (
            f"h24_prefill_wo ({tag}): row 0 LSE swallowed NaN -> {ret_lse_wo[0]}"
        )
        assert torch.isfinite(ret_lse_wo[2]).all()

        # 5. Non-H24 prefill_mg path (_s7_write_lse in prefill_mg.py).
        traits = make_unified_traits(
            ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
        )
        out_mg, lse_mg = run_unified_prefill(
            q=q,
            kv_cache=swa_cache,
            topk_indices=swa_indices,
            sm_scale=_SM_SCALE,
            page_block_size=page_size,
            topk_length=swa_lengths,
            attn_sink=sink,
            extra_kv_cache=idx_cache,
            extra_indices=idx_indices,
            extra_topk_length=idx_lengths,
            extra_page_block_size=page_size,
            traits_override=traits,
            mg_enabled=True,
            use_h24=False,
        )
        torch.cuda.synchronize(device)
        assert torch.isnan(out_mg[0]).all(), f"prefill_mg ({tag}): row 0 O not NaN"
        assert torch.isnan(lse_mg[0]).all(), (
            f"prefill_mg ({tag}): row 0 LSE swallowed NaN -> {lse_mg[0]}"
        )
        assert torch.isfinite(out_mg[2]).all() and torch.isfinite(lse_mg[2]).all()

        # 6. Non-H24 single-pass decode_math path (s7_write_base2_lse in decode_math.py).
        q16 = q[:, :16, :].contiguous()
        sink16 = sink[:16].contiguous() if sink is not None else None
        out_dm, lse_dm = run_unified_prefill(
            q=q16,
            kv_cache=swa_cache,
            topk_indices=swa_indices,
            sm_scale=_SM_SCALE,
            page_block_size=page_size,
            topk_length=swa_lengths,
            attn_sink=sink16,
            extra_kv_cache=idx_cache,
            extra_indices=idx_indices,
            extra_topk_length=idx_lengths,
            extra_page_block_size=page_size,
            traits_override=traits,
            mg_enabled=False,
            use_h24=False,
        )
        torch.cuda.synchronize(device)
        assert torch.isnan(out_dm[0]).all(), f"decode_math ({tag}): row 0 O not NaN"
        assert torch.isnan(lse_dm[0]).all(), (
            f"decode_math ({tag}): row 0 LSE swallowed NaN -> {lse_dm[0]}"
        )
        assert torch.isfinite(out_dm[2]).all() and torch.isfinite(lse_dm[2]).all()

    # Also verify NaN attn_sink propagates NaN to both O and LSE on a valid finite row.
    nan_sink = finite_sink.clone()
    nan_sink[8:16] = float("nan")
    out_ns, lse_ns = run_h24_decode(
        q,
        swa_cache,
        swa_indices,
        swa_lengths,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        indexed_k_cache=idx_cache,
        indexed_indices=idx_indices,
        indexed_topk_lengths=idx_lengths,
        indexed_page_size=page_size,
        attn_sink=nan_sink,
        return_lse=True,
        lse_scale="base2",
        num_splits=1,
    )
    torch.cuda.synchronize(device)
    assert torch.isnan(out_ns[2, 8:16]).all() and torch.isnan(lse_ns[2, 8:16]).all()
    assert torch.isfinite(out_ns[2, 0:8]).all() and torch.isfinite(lse_ns[2, 0:8]).all()
    assert (
        torch.isfinite(out_ns[2, 16:24]).all()
        and torch.isfinite(lse_ns[2, 16:24]).all()
    )
