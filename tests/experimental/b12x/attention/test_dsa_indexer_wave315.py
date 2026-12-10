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
        persistent_merge_state=(rows == 1),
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
        ms = None
        if rows == 1 and state.merge_state_numel > 0:
            ms = torch.zeros(
                (state.merge_state_numel,), dtype=torch.int32, device=device
            )
        b = state.bind(scratch=scratch, persistent_merge_state=ms, **tensors)
        retained.append((state, b, scratch, ms))
        return PreparedCall(run=lambda: state.run(b), owners=(b, scratch, ms))

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare((plan.request(name="dsa_w315", prepare_call=_prepare),))
        state, _, scratch, _ = retained[0]
        ms_n = dsa_indexer.merge_state_numel(plan, device=device)
        persistent_ms = None
        if rows == 1:
            assert ms_n > 0
            assert state.programs.facts["constructor"]["self_reset"] is True
            assert state.programs.reset is None
            persistent_ms = torch.zeros((ms_n,), dtype=torch.int32, device=device)
        elif (
            state.multiquery_dense is not None
            or state.multiquery_hierarchical is not None
        ):
            # MultiQuery dense and hierarchical do not use cooperative merge state.
            assert ms_n == 0
        binding = dsa_indexer.bind(
            plan,
            scratch=scratch,
            persistent_merge_state=persistent_ms,
            **tensors,
        )
        # Run twice with poisoned scratch between runs to verify self_reset & replay cleanliness.
        dsa_indexer.run(binding)
        scratch.fill_(0xA5)
        dsa_indexer.run(binding)
    torch.cuda.synchronize(device)
    if persistent_ms is not None:
        assert int(persistent_ms.count_nonzero().item()) == 0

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


def test_dsa_mxfp4_persistent_merge_state_lifecycle_and_alignment() -> None:
    """Verify persistent_merge_state prepare/bind validation and quantizer alignment checks."""
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer import mxfp4 as mxfp4_mod

    with pytest.raises(ValueError, match="persistent_merge_state"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=1,
            max_page_table_width=32,
            topk=512,
            cache_format="fp8",
            persistent_merge_state=True,
        )

    # Alignment checks on CPU/CUDA via _quantize_q_mxfp4 and _quantize_write_index_k_mxfp4.
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    q_buf = torch.empty((1 * 32 * 128 + 1,), dtype=torch.bfloat16, device=dev)
    q_unaligned = q_buf[1:].view(1, 32, 128)
    q_aligned = torch.empty((1, 32, 128), dtype=torch.bfloat16, device=dev)
    q_fp4_aligned = torch.empty((1, 32, 64), dtype=torch.uint8, device=dev)
    q_sc_aligned = torch.empty((1, 32, 4), dtype=torch.uint8, device=dev)
    with pytest.raises(ValueError, match="16-byte alignment"):
        mxfp4_mod._quantize_q_mxfp4(
            q_unaligned, q_mxfp4=q_fp4_aligned, q_scales=q_sc_aligned, launcher=None
        )
    fp4_buf = torch.empty((1 * 32 * 64 + 1,), dtype=torch.uint8, device=dev)
    with pytest.raises(ValueError, match="4-byte alignment"):
        mxfp4_mod._quantize_q_mxfp4(
            q_aligned,
            q_mxfp4=fp4_buf[1:].view(1, 32, 64),
            q_scales=q_sc_aligned,
            launcher=None,
        )
    sc_buf = torch.empty((1 * 32 * 4 + 1,), dtype=torch.uint8, device=dev)
    with pytest.raises(ValueError, match="4-byte alignment"):
        mxfp4_mod._quantize_q_mxfp4(
            q_aligned,
            q_mxfp4=q_fp4_aligned,
            q_scales=sc_buf[1:].view(1, 32, 4),
            launcher=None,
        )
    ang_buf = torch.empty((65,), dtype=torch.float32, device=dev)
    with pytest.raises(ValueError, match="16-byte alignment"):
        mxfp4_mod._quantize_q_mxfp4(
            q_aligned,
            q_mxfp4=q_fp4_aligned,
            q_scales=q_sc_aligned,
            angles=ang_buf[1:].view(1, 64),
            launcher=None,
        )
    k_buf = torch.empty((129,), dtype=torch.bfloat16, device=dev)
    slots = torch.zeros((1,), dtype=torch.int64, device=dev)
    pool = torch.empty(
        (1, mxfp4_mod.index_mxfp4_page_bytes(64)), dtype=torch.uint8, device=dev
    )
    with pytest.raises(ValueError, match="16-byte alignment"):
        mxfp4_mod._quantize_write_index_k_mxfp4(
            k_buf[1:].view(1, 128),
            index_k_cache=pool,
            slot_mapping=slots,
            page_size=64,
            launcher=None,
        )

    if not torch.cuda.is_available():
        return

    from b12x.preparation import PreparationSession, PreparedCall
    from tests.experimental.b12x.attention.test_mxfp4_multiquery import (
        _make_mxfp4_inputs,
    )

    rows, heads, page_size, page_width = 1, 32, 128, 32
    width = page_size * page_width
    q_mxfp4, q_scales, qw, k_pool = _make_mxfp4_inputs(
        rows=rows,
        heads=heads,
        width=width,
        page_size=page_size,
        pool_pages=page_width,
        seed=3159,
        device=dev,
    )
    pt = (
        torch.arange(page_width, dtype=torch.int32, device=dev)
        .unsqueeze(0)
        .contiguous()
    )
    cl = torch.full((rows,), width, dtype=torch.int32, device=dev)
    aw = torch.tensor([width], dtype=torch.int32, device=dev)
    out_i = torch.empty((rows, 512), dtype=torch.int32, device=dev)
    out_v = torch.empty((rows, 512), dtype=torch.float32, device=dev)
    tensors = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=qw,
        index_k_cache=k_pool,
        page_table=pt,
        cache_lengths=cl,
        active_width=aw,
        output_indices=out_i,
        output_scores=out_v,
    )

    # Plan WITHOUT persistent_merge_state: passing persistent_merge_state to bind() must raise.
    caps_no = dsa_indexer.Caps(
        device=dev,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=page_width,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
        mode="decode",
        persistent_merge_state=False,
    )
    plan_no = dsa_indexer.plan(
        caps_no, invocation=dsa_indexer.invocation_from_tensors(caps_no, **tensors)
    )
    # Plan WITH persistent_merge_state: omitting persistent_merge_state in bind() must raise.
    caps_yes = dsa_indexer.Caps(
        device=dev,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=page_width,
        topk=512,
        page_size=page_size,
        cache_format="mxfp4",
        mode="decode",
        persistent_merge_state=True,
    )
    plan_yes = dsa_indexer.plan(
        caps_yes, invocation=dsa_indexer.invocation_from_tensors(caps_yes, **tensors)
    )

    scratches = {}

    def _make_prep(tag, need_ms):
        def _prep(state):
            (spec,) = state.layout.scratch_specs()
            sc = torch.empty(spec.shape, dtype=spec.dtype, device=dev)
            ms = (
                torch.zeros((state.merge_state_numel,), dtype=torch.int32, device=dev)
                if need_ms and state.merge_state_numel > 0
                else None
            )
            b = state.bind(scratch=sc, persistent_merge_state=ms, **tensors)
            scratches[tag] = (sc, ms)
            return PreparedCall(run=lambda: state.run(b), owners=(b, sc, ms))

        return _prep

    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        session.prepare(
            (
                plan_no.request(name="no_pms", prepare_call=_make_prep("no", False)),
                plan_yes.request(name="yes_pms", prepare_call=_make_prep("yes", True)),
            )
        )
        ms_buf = torch.zeros(
            (dsa_indexer.merge_state_numel(plan_yes, device=dev),),
            dtype=torch.int32,
            device=dev,
        )
        with pytest.raises(ValueError, match="persistent_merge_state"):
            dsa_indexer.bind(
                plan_no,
                scratch=scratches["no"][0],
                persistent_merge_state=ms_buf,
                **tensors,
            )
        with pytest.raises(ValueError, match="persistent_merge_state"):
            dsa_indexer.bind(
                plan_yes,
                scratch=scratches["yes"][0],
                persistent_merge_state=None,
                **tensors,
            )
