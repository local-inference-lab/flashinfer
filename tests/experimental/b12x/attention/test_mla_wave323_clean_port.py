"""Contract and GPU parity tests for Wave 32 -> 32.3 MLA clean port."""

from __future__ import annotations

import math

import pytest
import torch

from tests.experimental.b12x.conftest import require_b12x as require_sm120


@pytest.mark.parametrize("swa32_pipe", [False, True])
@torch.inference_mode()
def test_mla_dsv41_prefill_swa32_ksplit_and_idx_interleave32_gpu_parity(
    swa32_pipe: bool,
) -> None:
    """DSV4.1 BF16 MG prefill with swa32_ksplit + idx_interleave_32 matches reference."""
    device = require_sm120()
    from b12x.attention._shared.mla.compressed_reference import (
        compressed_sparse_mla_reference,
        pack_deepseek_v41_cache_reference,
    )
    from b12x.attention._shared.mla.prefill_mg import (
        UnifiedPrefillMGKernel,
        run_unified_prefill_mg,
    )
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    from b12x.attention._shared.mla.smem_mg import make_smem_layout_mg

    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3
    )
    layout = make_smem_layout_mg(traits, 2)
    # Verify Wave 32/32.1 kernel gating invariants on UnifiedPrefillMGKernel.
    k_probe = UnifiedPrefillMGKernel(
        traits,
        layout,
        page_block_size=64,
        num_tiles=8,
        replicate_h=2,
        num_heads=32,
        q_stride=(32 * 512, 512, 1),
        indices_stride0=192,
        output_stride=(32 * 512, 512, 1),
        out_lse_stride=(32, 1),
        has_sink=False,
        topk=192,
        has_extra=True,
        pbs_extra=64,
        num_main_tiles=3,
        extra_topk=320,
        extra_indices_stride0=320,
        swa32_pipe=swa32_pipe,
        contig_pv=True,
        swa32_ksplit=True,
        idx_interleave_32=True,
    )
    assert k_probe.swa32_ksplit is bool(swa32_pipe)
    assert k_probe.idx_interleave_32 is True

    num_tokens, heads, page_size = 12, 32, 64
    swa_width, idx_width = 192, 320  # >= 3 SWA32 sub-tiles & 5 indexed tiles
    gen = torch.Generator(device=device).manual_seed(3210)
    group_scales = torch.linspace(0.05, 0.6, 32, device=device).repeat_interleave(16)
    swa_kv = (
        torch.randn((swa_width, 512), device=device, generator=gen) * group_scales
    ).bfloat16()
    idx_kv = (
        torch.randn((idx_width, 512), device=device, generator=gen)
        * group_scales.flip(0)
    ).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    idx_cache = pack_deepseek_v41_cache_reference(
        idx_kv, page_size=page_size, cache_kind="indexed"
    )
    q = (
        torch.randn((num_tokens, heads, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    sm_scale = 512**-0.5

    swa_indices = torch.arange(swa_width, device=device, dtype=torch.int32).repeat(
        num_tokens, 1
    )
    idx_indices = torch.arange(idx_width, device=device, dtype=torch.int32).repeat(
        num_tokens, 1
    )
    # Mix full-valid rows, partial/odd rows, suffix -1 padding, and an empty row to hit
    # both fast-path (all 32 valid) and fallback arms in swa32_ksplit and idx_interleave_32.
    swa_lengths = torch.full((num_tokens,), swa_width, device=device, dtype=torch.int32)
    idx_lengths = torch.full((num_tokens,), idx_width, device=device, dtype=torch.int32)
    swa_lengths[0] = 0
    idx_lengths[0] = 0
    swa_lengths[1] = 75
    idx_lengths[1] = 141
    idx_indices[2, 50:] = -1
    swa_indices[3, 40:] = -1

    out = torch.empty_like(q)
    out_mg, lse_mg = run_unified_prefill_mg(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        topk_length=swa_lengths,
        sm_scale=sm_scale,
        page_block_size=page_size,
        model_type=ModelType.DSV41,
        compute_mode=ComputeMode.BF16,
        mg_n_hg=2,
        output=out,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        traits_override=traits,
        swa32_pipe=swa32_pipe,
    )
    torch.cuda.synchronize(device)

    ref_out, ref_lse = compressed_sparse_mla_reference(
        q,
        swa_cache,
        swa_indices,
        swa_lengths,
        extra_k_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_lengths=idx_lengths,
        swa_page_size=page_size,
        extra_page_size=page_size,
        cache_format="deepseek_v41",
        sm_scale=sm_scale,
        return_lse=True,
    )
    # Verify exact zero row and tight numerical parity on active rows (BF16 MMA precision).
    assert torch.all(out_mg[0] == 0)
    torch.testing.assert_close(out_mg[1:], ref_out[1:], atol=0.035, rtol=0.035)
    torch.testing.assert_close(
        lse_mg[1:] * math.log(2.0), ref_lse[1:], atol=0.025, rtol=0.01
    )


@torch.inference_mode()
def test_mla_dsv41_prefill_mg_strided_output_empty_odd_row_gpu() -> None:
    """DSV4.1 BF16 MG prefill with output_stride_row % 8 == 4 handles empty odd rows without trapping."""
    device = require_sm120()
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )
    from b12x.attention._shared.mla.prefill_mg import run_unified_prefill_mg
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3
    )
    num_tokens, heads, page_size = 6, 32, 64
    swa_width, idx_width = 128, 128
    gen = torch.Generator(device=device).manual_seed(3440)
    swa_kv = (
        torch.randn((swa_width, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    idx_kv = (
        torch.randn((idx_width, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    idx_cache = pack_deepseek_v41_cache_reference(
        idx_kv, page_size=page_size, cache_kind="indexed"
    )
    q = (
        torch.randn((num_tokens, heads, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    sm_scale = 512**-0.5

    swa_indices = torch.arange(swa_width, device=device, dtype=torch.int32).repeat(
        num_tokens, 1
    )
    idx_indices = torch.arange(idx_width, device=device, dtype=torch.int32).repeat(
        num_tokens, 1
    )
    swa_lengths = torch.full((num_tokens,), swa_width, device=device, dtype=torch.int32)
    idx_lengths = torch.full((num_tokens,), idx_width, device=device, dtype=torch.int32)
    # Row 1 is an odd empty row so token_idx * output_stride_row is only 8B-aligned when row_stride % 8 == 4.
    swa_lengths[1] = 0
    idx_lengths[1] = 0
    swa_lengths[3] = 0
    idx_lengths[3] = 0

    out_contig = torch.empty(
        (num_tokens, heads, 512), device=device, dtype=torch.bfloat16
    )
    out_contig, lse_contig = run_unified_prefill_mg(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        topk_length=swa_lengths,
        sm_scale=sm_scale,
        page_block_size=page_size,
        model_type=ModelType.DSV41,
        compute_mode=ComputeMode.BF16,
        mg_n_hg=2,
        output=out_contig,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        traits_override=traits,
    )

    row_stride = heads * 512 + 4
    backing = torch.full(
        (num_tokens, row_stride), 123, device=device, dtype=torch.bfloat16
    )
    out_strided = backing.as_strided((num_tokens, heads, 512), (row_stride, 512, 1))
    out_strided, lse_strided = run_unified_prefill_mg(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        topk_length=swa_lengths,
        sm_scale=sm_scale,
        page_block_size=page_size,
        model_type=ModelType.DSV41,
        compute_mode=ComputeMode.BF16,
        mg_n_hg=2,
        output=out_strided,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        traits_override=traits,
    )
    torch.cuda.synchronize(device)

    assert torch.all(out_strided[1] == 0)
    assert torch.all(out_strided[3] == 0)
    assert torch.equal(out_strided, out_contig)
    assert torch.equal(lse_strided, lse_contig)
    assert (backing[:, heads * 512 :] == 123).all()
