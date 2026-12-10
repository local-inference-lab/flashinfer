"""GPU parity & contract tests for DSA Indexer Wave 30.8-30.10 SM120 defaults."""

from __future__ import annotations

import pytest
import torch


def _apply_q_rope_ref(q: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    out = q.clone()
    tail = out[..., 64:128].float()
    even = tail[..., 0::2]
    odd = tail[..., 1::2]
    cos = angles[:, :32].unsqueeze(1)
    sin = angles[:, 32:64].unsqueeze(1)
    rot_e = even * cos - odd * sin
    rot_o = odd * cos + even * sin
    rot = torch.empty_like(tail)
    rot[..., 0::2] = rot_e
    rot[..., 1::2] = rot_o
    out[..., 64:128] = rot.bfloat16()
    return out


def test_dsa_compact_smem_v2_budget_and_sm120_defaults() -> None:
    """Verify compact_smem_v2 fits <= 49,152 B (2 CTAs/SM) and all Wave 30.8-30.10 defaults are ON."""
    from b12x.attention.dsa_indexer.fused_indexer import (
        DSAFusedIndexerKernel,
        KV_LAYOUT_PAGED,
        _fused_indexer_shared_storage_cls,
        dsa_fused_indexer_compact_smem_enabled,
    )
    from b12x.attention.dsa_indexer.hierarchical_fused import (
        MultiQueryHierarchicalMXFP4,
        dsa_hier_merge_ballot_emit_enabled,
        dsa_hier_merge_p1_splits,
        dsa_hier_merge_p1_splits_m8,
        dsa_hier_merge_split2_enabled,
        dsa_hier_port_w309_enabled,
    )
    from b12x.attention.dsa_indexer.mxfp4 import (
        MultiQueryFusedMXFP4,
        compute_discrete_waterfill_alloc,
        dsa_decode_port_w309_enabled,
        dsa_indexer_min_keys_per_cta,
        dsa_mq_carry5b_enabled,
        dsa_mq_const_evict_enabled,
        dsa_mq_cut_f32_enabled,
        dsa_mq_exact_2wave_enabled,
        dsa_mq_fast_index_enabled,
        dsa_mq_fast_merge2_enabled,
        dsa_mq_hoist_qs_enabled,
        dsa_mq_nat_align_enabled,
        dsa_mq_pack4b_enabled,
        dsa_mq_prune_dead_batch2_enabled,
        dsa_mq_specialize_enabled,
        dsa_small_group_long_ctx_uncap_enabled,
        dsa_straggler_balance_enabled,
    )

    assert dsa_fused_indexer_compact_smem_enabled() is True
    assert dsa_indexer_min_keys_per_cta() == 512
    assert dsa_straggler_balance_enabled() is True
    assert dsa_small_group_long_ctx_uncap_enabled() is True
    assert dsa_mq_hoist_qs_enabled() is True
    assert dsa_mq_specialize_enabled() is True
    assert dsa_mq_carry5b_enabled() is True
    assert dsa_mq_pack4b_enabled() is True
    assert dsa_mq_cut_f32_enabled() is True
    assert dsa_mq_const_evict_enabled() is True
    assert dsa_mq_nat_align_enabled() is True
    assert dsa_mq_fast_index_enabled() is True
    assert dsa_mq_prune_dead_batch2_enabled() is True
    assert dsa_mq_exact_2wave_enabled() is True
    assert dsa_mq_fast_merge2_enabled() is True
    assert dsa_decode_port_w309_enabled() is True
    assert dsa_hier_port_w309_enabled() is True
    assert dsa_hier_merge_split2_enabled() is True
    assert dsa_hier_merge_ballot_emit_enabled() is True
    assert dsa_hier_merge_p1_splits() == 4
    assert dsa_hier_merge_p1_splits_m8() == 16

    # Verify compact_smem_v2 SMEM size is 31.1-33.3 KiB << 49,152 B (unlocking 2 CTAs/SM).
    k = DSAFusedIndexerKernel(
        num_heads_static=32,
        topk=512,
        kv_layout=KV_LAYOUT_PAGED,
        ctas_per_group=4,
        num_sms=188,
        merge_threshold=0,
        max_seq_capacity=32768,
        k_quant_page_stride=128 * 68,
        mxfp4=True,
        mxfp4_aligned_q=True,
        page_size=128,
        score_width=32768,
        ordered_output=True,
        mxfp4_compact_shared=True,
    )
    assert k.mxfp4_compact_smem_v2 is True
    storage = k._get_shared_storage_cls()
    smem_bytes = int(storage.size_in_bytes())
    assert 30000 <= smem_bytes <= 49152, (
        f"compact_smem_v2 SMEM={smem_bytes} B > 49,152 B"
    )

    # Verify MultiQueryFusedMXFP4 and MultiQueryHierarchicalMXFP4 pick up all W30.9 defaults.
    mq_prefill = MultiQueryFusedMXFP4(32, 128, ctas=2, q_tile=9)
    assert mq_prefill.carry5b is True
    assert mq_prefill.cut_f32 is True
    assert mq_prefill.const_evict_false is True
    assert mq_prefill.fast_index is True
    assert mq_prefill.fast_merge2 is True

    mq_decode = MultiQueryFusedMXFP4(32, 128, ctas=16, q_tile=4)
    assert mq_decode.decode_port_w309 is True
    assert mq_decode.carry5b is True
    assert mq_decode.cut_f32 is True

    mq_hier = MultiQueryHierarchicalMXFP4(32, 128, ctas=16, q_tile=6)
    assert mq_hier.hier_port_w309 is True
    assert mq_hier.cut_f32 is True
    assert mq_hier.split2 is True
    assert mq_hier.ballot_emit is True

    # Verify discrete waterfill straggler allocator gives heavy stragglers strictly more CTAs
    # and cuts max tiles/CTA from uniform ceil(64/11)=6 down to 3!
    tiles = [64, 16, 16, 16]
    alloc = compute_discrete_waterfill_alloc([6, 6, 6, 6], tiles, [32, 32, 32, 32], 44)
    assert sum(alloc) <= 44
    assert alloc[0] > max(alloc[1:])
    assert max((t + a - 1) // a for t, a in zip(tiles, alloc)) <= 3


def test_dsa_quantize_q_mxfp4_fused_rope_bit_exact() -> None:
    """Fused Q-RoPE inside quantize_q_mxfp4 matches explicit RoPE + quantize_q_mxfp4 bit-for-bit."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention import dsa_indexer
    from b12x.preparation import PreparationSession, PreparedCall
    from tests.experimental.b12x.attention.test_mxfp4_multiquery import (
        _make_mxfp4_inputs,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    rows, heads, page_size, page_width = 64, 32, 128, 32
    width = page_size * page_width
    q_mxfp4_d, q_scales_d, qw_d, pool_d = _make_mxfp4_inputs(
        rows=rows,
        heads=heads,
        width=width,
        page_size=page_size,
        pool_pages=page_width,
        seed=3098,
        device=device,
    )
    pt_d = (
        torch.arange(page_width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .contiguous()
    )
    cl_d = torch.full((rows,), width, dtype=torch.int32, device=device)
    out_i_d = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_v_d = torch.empty((rows, 512), dtype=torch.float32, device=device)
    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=page_width,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
        mode="decode",
    )
    args_d = dict(
        q_mxfp4=q_mxfp4_d,
        q_scales=q_scales_d,
        query_weights=qw_d,
        index_k_cache=pool_d,
        page_table=pt_d,
        cache_lengths=cl_d,
        active_width=torch.tensor([width], dtype=torch.int32, device=device),
        output_indices=out_i_d,
        output_scores=out_v_d,
    )
    plan = dsa_indexer.plan(
        caps, invocation=dsa_indexer.invocation_from_tensors(caps, **args_d)
    )

    gen = torch.Generator(device=device).manual_seed(3099)
    q = (torch.randn((rows, heads, 128), device=device, generator=gen) * 0.5).bfloat16()
    theta = torch.randn((rows, 32), device=device, dtype=torch.float32, generator=gen)
    angles = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).contiguous()
    q_fp4_fused = torch.empty((rows, heads, 64), dtype=torch.uint8, device=device)
    q_sc_fused = torch.empty((rows, heads, 4), dtype=torch.uint8, device=device)
    q_fp4_ref = torch.empty_like(q_fp4_fused)
    q_sc_ref = torch.empty_like(q_sc_fused)

    def _prepare(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = state.bind(scratch=scratch, **args_d)
        return PreparedCall(run=lambda: state.run(b), owners=(b, scratch))

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare((plan.request(name="q_rope_mxfp4", prepare_call=_prepare),))
        dsa_indexer.quantize_q_mxfp4(
            plan, q, q_mxfp4=q_fp4_fused, q_scales=q_sc_fused, angles=angles
        )
        q_rot = _apply_q_rope_ref(q, angles)
        dsa_indexer.quantize_q_mxfp4(plan, q_rot, q_mxfp4=q_fp4_ref, q_scales=q_sc_ref)
    torch.cuda.synchronize(device)

    assert torch.equal(q_fp4_fused, q_fp4_ref)
    assert torch.equal(q_sc_fused, q_sc_ref)


@pytest.mark.parametrize(
    "rows,hierarchical",
    [(1, False), (6, False), (6, True), (48, False), (256, False), (256, True)],
)
def test_dsa_indexer_prefill_and_decode_wave315_parity(
    rows: int, hierarchical: bool
) -> None:
    """Verify exact top-512 & hierarchical top-2048 parity across decode (compact_smem_v2, decode_port_w309) and prefill (carry5b, cut_f32, fast_index)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention import dsa_indexer
    from b12x.preparation import PreparationSession, PreparedCall
    from tests.experimental.b12x.attention.test_mxfp4_multiquery import (
        _assert_hierarchical_exact,
        _assert_topk512_exact,
        _make_mxfp4_inputs,
        _reference_scores,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    heads, page_size, page_width = 32, 128, 32  # width = 4096
    width = page_size * page_width
    q_mxfp4, q_scales, query_weights, pool = _make_mxfp4_inputs(
        rows=rows,
        heads=heads,
        width=width,
        page_size=page_size,
        pool_pages=page_width,
        seed=3150 + rows * 7 + int(hierarchical),
        device=device,
    )
    page_table = (
        torch.arange(page_width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .contiguous()
    )
    cache_lengths = (
        torch.linspace(min(512, width), width, rows, device=device)
        .to(torch.int32)
        .contiguous()
    )
    active_width = torch.tensor([width], dtype=torch.int32, device=device)
    out_i = torch.empty((rows, 512), dtype=torch.int32, device=device)
    out_v = torch.empty((rows, 512), dtype=torch.float32, device=device)
    extra = {}
    if hierarchical:
        extra["candidate_output"] = torch.empty(
            (rows, 16384), dtype=torch.int32, device=device
        )
        extra["candidate_output_lengths"] = torch.empty(
            (rows,), dtype=torch.int32, device=device
        )

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=page_width,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
        mode="decode" if rows <= 48 else "prefill",
        candidate_topk_blocks=2048 if hierarchical else 0,
    )
    tensors = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=query_weights,
        index_k_cache=pool,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_i,
        output_scores=out_v,
        **extra,
    )
    plan = dsa_indexer.plan(
        caps, invocation=dsa_indexer.invocation_from_tensors(caps, **tensors)
    )
    retained = []

    def _prepare(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        scratch.fill_(0xA5)
        b = state.bind(scratch=scratch, **tensors)
        retained.append((state, b, scratch))
        return PreparedCall(run=lambda: state.run(b), owners=(b, scratch))

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare((plan.request(name="dsa_w315", prepare_call=_prepare),))
        state, _, scratch = retained[0]
        persistent_ms = None
        if rows == 1:
            ms_n = dsa_indexer.merge_state_numel(plan, device=device)
            if ms_n > 0:
                persistent_ms = torch.zeros((ms_n,), dtype=torch.int32, device=device)
        binding = dsa_indexer.bind(
            plan,
            scratch=scratch,
            persistent_merge_state=persistent_ms,
            **tensors,
        )
        # Run twice to verify self_reset & repeated replay cleanliness!
        dsa_indexer.run(binding)
        dsa_indexer.run(binding)
    torch.cuda.synchronize(device)

    sample = list(range(min(rows, 8))) + ([rows - 1] if rows > 8 else [])
    ref = _reference_scores(
        q_mxfp4[sample],
        q_scales[sample],
        query_weights[sample],
        pool,
        page_table,
        cache_lengths[sample],
        width,
        page_size,
        width=width,
    )
    _assert_topk512_exact(out_i[sample], out_v[sample], ref)
    if hierarchical:
        _assert_hierarchical_exact(
            extra["candidate_output"][sample],
            extra["candidate_output_lengths"][sample],
            ref,
            cache_lengths[sample],
            width,
        )
