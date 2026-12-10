"""Contract and GPU parity tests for Wave 32 -> 32.3 Attention clean port (DSA & MLA)."""

from __future__ import annotations

import math

import pytest
import torch

from tests.experimental.b12x.conftest import require_b12x as require_sm120


def test_dsa_wave323_sm120_defaults_stack_gates_and_p1_splits(monkeypatch) -> None:
    """Verify Wave 32-32.3 DSA clean SM120 defaults, #849 stack gate, and P1_SPLITS_M8."""
    from b12x.attention.dsa_indexer._mxfp4_tuning import (
        multiquery_ctas,
        multiquery_q_tile,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.attention.dsa_indexer.fused_indexer import (
        DSAFusedIndexerKernel,
        KV_LAYOUT_PAGED,
    )
    from b12x.attention.dsa_indexer.hierarchical_fused import (
        dsa_hier_merge_p1_splits,
        dsa_hier_merge_p1_splits_m8,
    )
    from b12x.attention.dsa_indexer.mxfp4 import (
        MultiQueryFusedMXFP4,
        dsa_cand_fast_lookup_enabled,
        dsa_mq_exact_nwave_enabled,
        dsa_mq_kload_opt_enabled,
    )

    assert dsa_cand_fast_lookup_enabled() is True
    assert dsa_mq_exact_nwave_enabled() is True
    assert dsa_mq_kload_opt_enabled() is True
    assert TUNING.candidate_contract_version >= 16

    # P1_SPLITS_M8=16 must not be clobbered even if B12X_DSA_HIER_MERGE_P1_SPLITS=4 is set.
    monkeypatch.setenv("B12X_DSA_HIER_MERGE_P1_SPLITS", "4")
    assert dsa_hier_merge_p1_splits() == 4
    assert dsa_hier_merge_p1_splits_m8() == 16

    # Wave 32 exact_nwave: q_tile=11 restricted to 1-wave rows <= 11 * sms.
    assert multiquery_q_tile(2048, 32, width=131072, sms=188) == 11
    assert multiquery_ctas(2048, 131072, 188, 11) == 1
    assert multiquery_q_tile(3072, 32, width=131072, sms=188) == 9
    assert multiquery_ctas(3072, 131072, 188, 9) == 1
    assert multiquery_q_tile(6144, 32, width=131072, sms=188) == 9

    # Wave 32 (#849): k_prefetch gated to q_tile >= 10 or (q_tile >= 8, ctas == 1, not PDL).
    assert (
        MultiQueryFusedMXFP4(32, 128, ctas=1, q_tile=11, use_pdl=True).k_prefetch
        is True
    )
    assert (
        MultiQueryFusedMXFP4(32, 128, ctas=1, q_tile=10, use_pdl=True).k_prefetch
        is True
    )
    assert (
        MultiQueryFusedMXFP4(32, 128, ctas=1, q_tile=9, use_pdl=False).k_prefetch
        is True
    )
    assert (
        MultiQueryFusedMXFP4(32, 128, ctas=1, q_tile=9, use_pdl=True).k_prefetch
        is False
    )
    assert (
        MultiQueryFusedMXFP4(32, 128, ctas=2, q_tile=9, use_pdl=False).k_prefetch
        is False
    )
    assert (
        MultiQueryFusedMXFP4(32, 128, ctas=1, q_tile=8, use_pdl=True).k_prefetch
        is False
    )

    # DSAFusedIndexerKernel enables cand_fast_lookup cleanly without leaking callables.
    k = DSAFusedIndexerKernel(
        num_heads_static=32,
        topk=512,
        kv_layout=KV_LAYOUT_PAGED,
        ctas_per_group=4,
        num_sms=188,
        merge_threshold=0,
        max_seq_capacity=4096,
        k_quant_page_stride=128 * 68,
        mxfp4=True,
        candidates=True,
        page_size=128,
        score_width=4096,
        ordered_output=True,
    )
    assert k.mxfp4_scorer.cand_fast_lookup is True
    for name, val in k.constructor_config:
        assert not callable(val), f"callable {name!r} leaked into constructor_config"


@pytest.mark.parametrize("pattern", ["uniform_blk8", "scattered_partial"])
@torch.inference_mode()
def test_dsa_cand_fast_lookup_gpu_parity(pattern: str) -> None:
    """cand_fast_lookup=True matches cand_fast_lookup=False bit-for-bit on uniform and scattered candidates."""
    device = require_sm120()
    from b12x.attention.dsa_indexer.mxfp4 import prepare_fused_mxfp4
    from tests.experimental.b12x.attention.test_mxfp4_multiquery import (
        _make_mxfp4_inputs,
    )
    import b12x.attention.dsa_indexer.mxfp4 as mxfp4_mod

    rows, heads, page_size, page_width = 8, 32, 128, 64
    width_kv = page_size * page_width
    max_cand = 2048
    q_mxfp4, q_scales, qw, pool = _make_mxfp4_inputs(
        rows=rows,
        heads=heads,
        width=width_kv,
        page_size=page_size,
        pool_pages=page_width,
        seed=3231,
        device=device,
    )
    gen = torch.Generator(device=device).manual_seed(3232)
    pt = (
        torch.randperm(page_width, device=device, generator=gen, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    cache_lengths = torch.full((rows,), width_kv, dtype=torch.int32, device=device)
    active_width = torch.tensor([width_kv], dtype=torch.int32, device=device)

    if pattern == "uniform_blk8":
        # Sorted 8-token candidate blocks matching Layer 22 hierarchical output.
        num_blks = max_cand // 8
        blks = torch.sort(
            torch.randperm(
                width_kv // 8, device=device, generator=gen, dtype=torch.int32
            )[:num_blks]
        ).values
        cand_row = (
            blks.unsqueeze(-1) * 8 + torch.arange(8, device=device, dtype=torch.int32)
        ).reshape(-1)
        cand_idx = cand_row.unsqueeze(0).repeat(rows, 1).contiguous()
        cand_len = torch.full((rows,), max_cand, dtype=torch.int32, device=device)
        cand_len[0] = max_cand - 13
    else:
        # Scattered cross-page candidates with invalid sentinels and out-of-range entries.
        cand_idx = torch.randint(
            -5,
            width_kv + 5,
            (rows, max_cand),
            device=device,
            generator=gen,
            dtype=torch.int32,
        )
        cand_len = torch.randint(
            600, max_cand + 1, (rows,), device=device, generator=gen, dtype=torch.int32
        )

    out_i_fast = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_v_fast = torch.empty((rows, 512), dtype=torch.float32, device=device)
    out_i_base = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_v_base = torch.empty((rows, 512), dtype=torch.float32, device=device)

    # Fast lookup ON (SM120 default)
    run_fast = prepare_fused_mxfp4(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=qw,
        index_k_cache=pool,
        page_table=pt,
        cache_lengths=cache_lengths,
        active_width=active_width,
        candidate_indices=cand_idx,
        candidate_lengths=cand_len,
        output_indices=out_i_fast,
        output_scores=out_v_fast,
        page_size=page_size,
        ctas_per_row=4,
    )
    run_fast()
    # Baseline OFF via monkeypatch
    orig = mxfp4_mod.dsa_cand_fast_lookup_enabled
    try:
        mxfp4_mod.dsa_cand_fast_lookup_enabled = lambda: False
        run_base = prepare_fused_mxfp4(
            q_mxfp4=q_mxfp4,
            q_scales=q_scales,
            query_weights=qw,
            index_k_cache=pool,
            page_table=pt,
            cache_lengths=cache_lengths,
            active_width=active_width,
            candidate_indices=cand_idx,
            candidate_lengths=cand_len,
            output_indices=out_i_base,
            output_scores=out_v_base,
            page_size=page_size,
            ctas_per_row=4,
        )
        run_base()
    finally:
        mxfp4_mod.dsa_cand_fast_lookup_enabled = orig

    torch.cuda.synchronize(device)
    # Scores must match bit-for-bit; multi-CTA scheduling may break exact BF16 ties
    # at the 512th cutoff differently, so verify exact sorted scores and exact index
    # sets strictly above the cutoff.
    fast_sv = torch.sort(out_v_fast, dim=-1, descending=True).values
    base_sv = torch.sort(out_v_base, dim=-1, descending=True).values
    torch.testing.assert_close(fast_sv, base_sv, rtol=0.0, atol=0.0)
    for r in range(rows):
        cutoff = float(base_sv[r, -1].item())
        fast_strict = set(out_i_fast[r][out_v_fast[r] > cutoff].tolist())
        base_strict = set(out_i_base[r][out_v_base[r] > cutoff].tolist())
        assert fast_strict == base_strict


@torch.inference_mode()
def test_dsa_exact_nwave_q11_kload_opt_pack4b_gpu_parity() -> None:
    """MultiQueryFusedMXFP4 q_tile=11 + exact_nwave + kload_opt + pack4b matches baseline bit-for-bit."""
    device = require_sm120()
    import cuda.bindings.driver as cuda
    from b12x.attention.dsa_indexer.mxfp4 import (
        MultiQueryFusedMXFP4,
        _ptr,
        multiquery_scratch_shapes,
    )
    from cutlass import BFloat16, Float32, Int32, Int64, Uint16, Uint8
    from tests.experimental.b12x.attention.test_mxfp4_multiquery import (
        _make_mxfp4_inputs,
    )

    # Choose rows=63, sm_count=6, q_tile=11, ctas=1 -> target_groups=6,
    # heavy_groups=3 (q=11), light_groups=3 (q=10) -> exercises exact_nwave variable q_tile,
    # pack4b carry, and cross-tile k_prefetch software pipelining!
    rows, heads, page_size, page_width = 63, 32, 128, 32
    width = page_size * page_width
    q_mxfp4, q_scales, qw, pool = _make_mxfp4_inputs(
        rows=rows,
        heads=heads,
        width=width,
        page_size=page_size,
        pool_pages=page_width,
        seed=3201,
        device=device,
    )
    pt = (
        torch.arange(page_width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .contiguous()
    )
    cache_lengths = torch.linspace(1536, width, rows, device=device).to(torch.int32)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)
    req_meta = torch.zeros((1,), dtype=torch.int32, device=device)

    def _run_mq(**kw):
        obj = MultiQueryFusedMXFP4(
            heads,
            page_size,
            ctas=1,
            q_tile=11,
            use_pdl=False,
            specialize_pool_vec_aligned=True,
            sm_count=6,
            **kw,
        )
        out_i = torch.empty((rows, 512), dtype=torch.int32, device=device)
        out_v = torch.empty((rows, 512), dtype=torch.float32, device=device)
        shapes = multiquery_scratch_shapes(rows, 1)
        scratch = {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, (dtype, shape) in shapes.items()
        }
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        obj.local(
            _ptr(q_mxfp4, Uint8),
            _ptr(q_scales, Uint8),
            _ptr(qw, BFloat16),
            _ptr(pool, Uint8),
            _ptr(pt, Int32),
            _ptr(req_meta, Int32),
            _ptr(cache_lengths, Int32),
            _ptr(active_width, Int32),
            _ptr(out_i, Int32),
            _ptr(out_v, Float32),
            _ptr(scratch["partial_indices"], Int32),
            _ptr(scratch["partial_values"], Uint16),
            _ptr(scratch["partial_counts"], Int32),
            _ptr(scratch["merge_state"], Int32),
            Int32(rows),
            Int32(width),
            Int32(page_width),
            Int64(0),
            Int64(pool.stride(0)),
            Int64(pool.shape[0]),
            Int32(0),
            Int32(1),
            stream,
        )
        torch.cuda.synchronize(device)
        return out_i, out_v

    opt_i, opt_v = _run_mq(exact_nwave=True, kload_opt=True, pack4b=True, carry5b=False)
    ref_i, ref_v = _run_mq(
        exact_nwave=False, kload_opt=False, pack4b=False, carry5b=True
    )
    # MultiQueryFusedMXFP4 emits unordered top-512; compare sorted scores bit-for-bit
    # and strictly-above-cutoff index sets.
    opt_sv = torch.sort(opt_v, dim=-1, descending=True).values
    ref_sv = torch.sort(ref_v, dim=-1, descending=True).values
    torch.testing.assert_close(opt_sv, ref_sv, rtol=0.0, atol=0.0)
    for r in range(rows):
        cutoff = float(ref_sv[r, -1].item())
        opt_strict = set(opt_i[r][opt_v[r] > cutoff].tolist())
        ref_strict = set(ref_i[r][ref_v[r] > cutoff].tolist())
        assert opt_strict == ref_strict
        assert len(set(opt_i[r].tolist())) == 512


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
