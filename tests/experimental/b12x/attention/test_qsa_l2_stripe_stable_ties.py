"""Tests for QSA chunk-0 L2 striping and race-free stable-tie row_topk."""

from __future__ import annotations

import pytest
import torch

from b12x.attention import qsa
from b12x.attention.dsa_indexer.tiled_topk import run_row_topk
from b12x.attention.qsa import _contract
from b12x.preparation import PreparationSession
from b12x.preparation.types import PreparedCall

from tests.experimental.b12x.conftest import require_b12x


@pytest.mark.parametrize(
    "rows,width,topk,mode",
    [
        (288, 4096, 512, "boundary_ties"),
        (288, 8192, 512, "overflow_ties"),
        (2048, 4096, 512, "boundary_ties"),
        (288, 4096, 2048, "boundary_ties_2048"),
    ],
)
def test_row_topk_stable_ties_matches_lowest_index_reference(
    rows: int, width: int, topk: int, mode: str
):
    device = require_b12x()
    torch.manual_seed(17 + rows + width + topk)
    logits = torch.zeros((rows, width), dtype=torch.float32, device=device)
    if mode == "boundary_ties":
        # 700 exact ties (< _TOPK512_SMEM_CANDIDATES=1024) so full-length rows
        # stay in radix round 3 and exercise race-free s_cand0 tie ranking.
        logits[:, :300] = torch.linspace(2.0, 5.0, 300, device=device)
        logits[:, 300:1000] = 1.0
        logits[:, 1000:] = torch.linspace(-2.0, 0.5, width - 1000, device=device)
    elif mode == "boundary_ties_2048":
        # 1600 exact ties (1024 < 1600 <= 8192) to exercise the multi-iteration
        # `while ti < tie_count:` rank loop in round 3 for topk=2048.
        logits[:, :1000] = torch.linspace(2.0, 5.0, 1000, device=device)
        logits[:, 1000:2600] = 1.0
        logits[:, 2600:] = torch.linspace(-2.0, 0.5, width - 2600, device=device)
    else:
        # Trigger _exact_overflow_fallback (>smem_candidate_capacity identical values).
        logits[:, :200] = 3.0
        logits[:, 200:] = 1.0
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    lengths[0] = topk // 2
    lengths[1] = 0
    lengths[-1] = topk + 37

    first_sorted_ids = None
    first_sorted_vals = None
    for _ in range(5):
        vals, ids = run_row_topk(
            row_logits=logits,
            lengths=lengths,
            topk=topk,
            stable_ties=True,
        )
        torch.cuda.synchronize(device)
        sorted_ids = ids.sort(dim=1).values
        sorted_vals = vals.sort(dim=1, descending=True).values
        if first_sorted_ids is None:
            first_sorted_ids = sorted_ids.clone()
            first_sorted_vals = sorted_vals.clone()
        else:
            assert torch.equal(sorted_ids, first_sorted_ids)
            assert torch.equal(sorted_vals, first_sorted_vals)

    for r in (0, 1, 2, rows // 2, rows - 1):
        ell = int(lengths[r].item())
        got_ids = ids[r].cpu()
        got_vals = vals[r].cpu()
        if ell <= topk:
            valid = got_ids[:ell].sort().values
            assert torch.equal(valid, torch.arange(ell, dtype=torch.int32))
            assert torch.all(got_ids[ell:] == -1)
        else:
            row_cpu = logits[r, :ell].cpu()
            ref_idx = torch.argsort(row_cpu, descending=True, stable=True)[:topk].to(
                torch.int32
            )
            assert torch.equal(got_ids.sort().values, ref_idx.sort().values)
            torch.testing.assert_close(
                got_vals.sort(descending=True).values,
                row_cpu[ref_idx.long()].sort(descending=True).values,
                atol=0.0,
                rtol=0.0,
            )


def test_support_kernel_key_distinguishes_reuse_and_skip_flags():
    pytest.importorskip("triton")
    from b12x.attention.qsa import _kernels

    tiled_keys = {
        _kernels._support_kernel_key(
            _kernels._score_representatives_tiled_kernel,
            {
                "GROUP_COUNT": 4096,
                "TILE_ROWS": 16,
                "BLOCK_G": 64,
                "GROUP_TILES": 4,
                "GROUP_OFFSET": 4096,
                "REUSE_ELIGIBLE": reuse,
                "SKIP_EMPTY_MERGE": skip,
            },
        )
        for reuse in (False, True)
        for skip in (False, True)
    }
    assert len(tiled_keys) == 4

    scalar_keys = {
        _kernels._support_kernel_key(
            _kernels._score_representatives_kernel,
            {
                "GROUP_COUNT": 4096,
                "GROUP_OFFSET": 4096,
                "SKIP_EMPTY_MERGE": skip,
            },
        )
        for skip in (False, True)
    }
    assert len(scalar_keys) == 2

    carry_keys = {
        _kernels._support_kernel_key(
            _kernels._stage_topk_carry_kernel,
            {
                "GROUP_OFFSET": 4096,
                "SKIP_EMPTY_MERGE": skip,
            },
        )
        for skip in (False, True)
    }
    assert len(carry_keys) == 2


def test_supports_chunk0_stripe_predicate():
    assert _contract._supports_chunk0_stripe(
        group_offset=0, dcp_size=1, chunk_rows=2048, group_count=4096
    )
    assert not _contract._supports_chunk0_stripe(
        group_offset=4096, dcp_size=1, chunk_rows=2048, group_count=4096
    )
    assert not _contract._supports_chunk0_stripe(
        group_offset=0, dcp_size=2, chunk_rows=2048, group_count=4096
    )
    assert not _contract._supports_chunk0_stripe(
        group_offset=0, dcp_size=1, chunk_rows=2047, group_count=4096
    )
    assert not _contract._supports_chunk0_stripe(
        group_offset=0, dcp_size=1, chunk_rows=2048, group_count=4095
    )


def test_qsa_chunk0_l2_stripe_matches_canonical_under_frozen_session():
    device = require_b12x()
    torch.manual_seed(91)
    # Trigger stripe_chunk0_stable: chunk_rows=2048 >= 2048, group_count >= 4096,
    # non-multiple of 288 (2048 % 288 = 32), plus an empty trailing chunk.
    rows = 2048
    max_seq_len = 32768
    m_page = 64
    c_page = 16
    n_m_pages = max_seq_len // m_page
    n_c_pages = max_seq_len // (4 * c_page)
    caps = qsa.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=rows,
        max_seq_len=max_seq_len,
        num_main_cache_pages=n_m_pages,
        num_compressed_cache_pages=n_c_pages,
        main_page_size=m_page,
        compressed_page_size=c_page,
        score_workspace_bytes=rows * (4096 + 512) * 4,
    )
    declaration = qsa.plan(
        caps,
        invocation=qsa.invocation_from_descriptors(
            caps, operands=dict(_contract._canonical_abi(caps))
        ),
    )
    main_k = torch.zeros(
        (n_m_pages, m_page, caps.kv_heads, caps.head_dim),
        dtype=caps.kv_dtype,
        device=device,
    )
    main_v = torch.zeros_like(main_k)
    main_table = torch.arange(n_m_pages, dtype=torch.int32, device=device).unsqueeze(0)
    compressed = (
        torch.randint(
            -2,
            3,
            (n_c_pages, c_page, caps.index_head_dim),
            device=device,
        ).to(torch.bfloat16)
        * 0.25
    )
    comp_table = torch.arange(n_c_pages, dtype=torch.int32, device=device).unsqueeze(0)
    raw_ring = torch.zeros(
        (1, caps.raw_ring_capacity, caps.index_head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    raw_tags = torch.full(
        (1, caps.raw_ring_capacity), -1, dtype=torch.int64, device=device
    )
    raw_rope = torch.full(
        (1, caps.raw_ring_capacity, caps.position_axes),
        -1,
        dtype=torch.int64,
        device=device,
    )
    raw_interval = torch.tensor([0], dtype=torch.int64, device=device)
    slot_ids = torch.zeros((1,), dtype=torch.int64, device=device)
    q_weight = torch.zeros((caps.index_head_dim,), dtype=torch.float32, device=device)
    k_weight = torch.zeros_like(q_weight)
    rope_cos = torch.ones(
        (max_seq_len, caps.index_rotary_dim // 2), dtype=torch.float32, device=device
    )
    rope_sin = torch.zeros_like(rope_cos)
    output = torch.zeros(
        (rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device
    )
    selected = torch.full(
        (rows, caps.selection_width), -77, dtype=torch.int32, device=device
    )
    bkw = dict(
        main_k_cache=main_k,
        main_v_cache=main_v,
        k_descale=None,
        v_descale=None,
        main_block_table=main_table,
        compressed_k_cache=compressed,
        compressed_block_table=comp_table,
        raw_k_ring=raw_ring,
        raw_logical_positions=raw_tags,
        raw_rope_positions=raw_rope,
        raw_interval_start_positions=raw_interval,
        raw_state_slot_ids=slot_ids,
        index_q_norm_weight=q_weight,
        index_k_norm_weight=k_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        output=output,
        selected_positions=selected,
    )
    active = rows - 64
    index_query = (
        torch.randint(
            -2, 3, (rows, caps.index_heads, caps.index_head_dim), device=device
        ).to(torch.bfloat16)
        * 0.25
    )
    raw_index_key = torch.zeros(
        (rows, caps.index_head_dim), dtype=torch.bfloat16, device=device
    )
    request_ids = torch.zeros((rows,), dtype=torch.int64, device=device)
    request_ids[active:] = -1
    query_positions = torch.arange(
        14336, 14336 + rows, dtype=torch.int64, device=device
    )
    query_positions[active:] = -1
    rope_positions = (
        query_positions[:, None].expand(rows, caps.position_axes).contiguous()
    )
    sequence_lengths = torch.tensor([16384], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, active], dtype=torch.int32, device=device)
    num_accepted = torch.tensor([1], dtype=torch.int32, device=device)
    is_prefilling = torch.tensor([True], dtype=torch.bool, device=device)
    dummy_query = torch.zeros_like(output)
    dyn = dict(
        index_query=index_query,
        raw_index_key=raw_index_key,
        request_ids=request_ids,
        query_positions=query_positions,
        rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted,
        is_prefilling=is_prefilling,
    )
    pspec = {}

    def prepare_call(state):
        spec = state.scratch_specs()[0]
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        b = state.bind_for_preparation(scratch=sc, **bkw)
        pspec["spec"] = spec
        return PreparedCall(
            run=lambda: state.run_for_preparation(b, query=dummy_query, **dyn),
            reset=lambda: None,
            restore=lambda: None,
            owners=(sc, b, dyn),
        )

    with PreparationSession(device=device, autotune=False) as session:
        result = session.prepare(
            (declaration.request(name="qsa-stripe", prepare_call=prepare_call),)
        )
        try:
            sc = torch.empty(
                pspec["spec"].shape, dtype=pspec["spec"].dtype, device=device
            )
            binding = qsa.bind(declaration, scratch=sc, **bkw)
            assert binding.state.score_chunk_groups >= 4096
            assert binding.state.num_score_chunks >= 2

            session.freeze()

            binding.scratch.fill_(173)
            binding.selected_positions.fill_(-77)
            qsa.run(
                binding,
                query=dummy_query,
                selection_only=True,
                groups_only=False,
                **dyn,
            )
            torch.cuda.synchronize(device)
            ref_ids = binding.topk_group_ids.clone()
            ref_vals = binding.topk_values.clone()

            binding.scratch.fill_(173)
            binding.selected_positions.fill_(-77)
            qsa.run(
                binding, query=dummy_query, selection_only=True, groups_only=True, **dyn
            )
            torch.cuda.synchronize(device)
            assert torch.all(binding.selected_positions == -77)
            assert torch.equal(binding.topk_group_ids, ref_ids)
            torch.testing.assert_close(
                binding.topk_values,
                ref_vals,
                atol=0.0,
                rtol=0.0,
            )
        finally:
            result.close()


def test_qsa_chunk0_l2_stripe_multichunk_carry_ties_exact_under_frozen_session():
    """Verify chunk-0 L2 striping preserves canonical order across multi-chunk carry folds.

    Chunk 0 places 400 exact-tied groups (IDs 100..499) strictly above chunk 0's
    threshold. Chunk 1 then adds 300 higher-scoring groups, promoting those 400
    carried ties to the final top-512 cutoff (need = 112 -> IDs 100..211).
    """
    device = require_b12x()
    rows = 2048
    max_seq_len = 32768
    m_page = 64
    c_page = 16
    n_m_pages = max_seq_len // m_page
    n_c_pages = max_seq_len // (4 * c_page)
    caps = qsa.Caps(
        device=device,
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=rows,
        max_seq_len=max_seq_len,
        num_main_cache_pages=n_m_pages,
        num_compressed_cache_pages=n_c_pages,
        main_page_size=m_page,
        compressed_page_size=c_page,
        score_workspace_bytes=rows * (4096 + 512) * 4,
    )
    declaration = qsa.plan(
        caps,
        invocation=qsa.invocation_from_descriptors(
            caps, operands=dict(_contract._canonical_abi(caps))
        ),
    )
    main_k = torch.zeros(
        (n_m_pages, m_page, caps.kv_heads, caps.head_dim),
        dtype=caps.kv_dtype,
        device=device,
    )
    main_v = torch.zeros_like(main_k)
    main_table = torch.arange(n_m_pages, dtype=torch.int32, device=device).unsqueeze(0)
    compressed_init = torch.zeros(
        (n_c_pages, c_page, caps.index_head_dim), dtype=torch.bfloat16, device=device
    )
    flat_compressed = compressed_init.view(-1, caps.index_head_dim)
    # Chunk 0: 100 high (5.0), 400 exact ties (2.0), 12 cutoff (1.0), rest 0.0.
    flat_compressed[0:100] = 5.0
    flat_compressed[100:500] = 2.0
    flat_compressed[500:512] = 1.0
    # Chunk 1: 300 higher-scoring groups (10.0) promote chunk-0's 2.0 ties to cutoff.
    flat_compressed[4096:4396] = 10.0
    compressed = compressed_init.clone()
    comp_table = torch.arange(n_c_pages, dtype=torch.int32, device=device).unsqueeze(0)
    raw_ring = torch.zeros(
        (1, caps.raw_ring_capacity, caps.index_head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    raw_tags = torch.full(
        (1, caps.raw_ring_capacity), -1, dtype=torch.int64, device=device
    )
    raw_rope = torch.full(
        (1, caps.raw_ring_capacity, caps.position_axes),
        -1,
        dtype=torch.int64,
        device=device,
    )
    raw_interval = torch.tensor([0], dtype=torch.int64, device=device)
    slot_ids = torch.zeros((1,), dtype=torch.int64, device=device)
    q_weight = torch.zeros((caps.index_head_dim,), dtype=torch.float32, device=device)
    k_weight = torch.zeros_like(q_weight)
    rope_cos = torch.ones(
        (max_seq_len, caps.index_rotary_dim // 2), dtype=torch.float32, device=device
    )
    rope_sin = torch.zeros_like(rope_cos)
    output = torch.zeros(
        (rows, caps.q_heads, caps.head_dim), dtype=torch.bfloat16, device=device
    )
    selected = torch.full(
        (rows, caps.selection_width), -77, dtype=torch.int32, device=device
    )
    bkw = dict(
        main_k_cache=main_k,
        main_v_cache=main_v,
        k_descale=None,
        v_descale=None,
        main_block_table=main_table,
        compressed_k_cache=compressed,
        compressed_block_table=comp_table,
        raw_k_ring=raw_ring,
        raw_logical_positions=raw_tags,
        raw_rope_positions=raw_rope,
        raw_interval_start_positions=raw_interval,
        raw_state_slot_ids=slot_ids,
        index_q_norm_weight=q_weight,
        index_k_norm_weight=k_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        output=output,
        selected_positions=selected,
    )
    active = rows - 64
    index_query = torch.ones(
        (rows, caps.index_heads, caps.index_head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    raw_index_key = torch.zeros(
        (rows, caps.index_head_dim), dtype=torch.bfloat16, device=device
    )
    request_ids = torch.zeros((rows,), dtype=torch.int64, device=device)
    request_ids[active:] = -1
    query_positions = torch.arange(
        22528, 22528 + rows, dtype=torch.int64, device=device
    )
    query_positions[active:] = -1
    rope_positions = (
        query_positions[:, None].expand(rows, caps.position_axes).contiguous()
    )
    # 24576 // 4 = 6144 eligible groups > 4096 so chunk 1 has live groups on every active row.
    sequence_lengths = torch.tensor([24576], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, active], dtype=torch.int32, device=device)
    num_accepted = torch.tensor([1], dtype=torch.int32, device=device)
    is_prefilling = torch.tensor([True], dtype=torch.bool, device=device)
    dummy_query = torch.zeros_like(output)
    dyn = dict(
        index_query=index_query,
        raw_index_key=raw_index_key,
        request_ids=request_ids,
        query_positions=query_positions,
        rope_positions=rope_positions,
        sequence_lengths=sequence_lengths,
        query_start_loc=query_start_loc,
        num_accepted_tokens=num_accepted,
        is_prefilling=is_prefilling,
    )
    pspec = {}

    def _reset_mutable_state() -> None:
        compressed.copy_(compressed_init)
        raw_ring.zero_()
        raw_tags.fill_(-1)
        raw_rope.fill_(-1)
        raw_interval.zero_()

    def prepare_call(state):
        spec = state.scratch_specs()[0]
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        b = state.bind_for_preparation(scratch=sc, **bkw)
        pspec["spec"] = spec
        return PreparedCall(
            run=lambda: state.run_for_preparation(b, query=dummy_query, **dyn),
            reset=_reset_mutable_state,
            restore=_reset_mutable_state,
            owners=(sc, b, dyn),
        )

    with PreparationSession(device=device, autotune=False) as session:
        result = session.prepare(
            (declaration.request(name="qsa-stripe-carry", prepare_call=prepare_call),)
        )
        try:
            sc = torch.empty(
                pspec["spec"].shape, dtype=pspec["spec"].dtype, device=device
            )
            binding = qsa.bind(declaration, scratch=sc, **bkw)
            assert binding.state.score_chunk_groups == 4096
            assert binding.state.num_score_chunks >= 2

            session.freeze()

            _reset_mutable_state()
            binding.scratch.fill_(173)
            binding.selected_positions.fill_(-77)
            qsa.run(
                binding,
                query=dummy_query,
                selection_only=True,
                groups_only=False,
                **dyn,
            )
            torch.cuda.synchronize(device)
            ref_ids = binding.topk_group_ids.clone()
            ref_vals = binding.topk_values.clone()
            expected_ties = torch.arange(100, 212, dtype=torch.int32, device=device)
            assert torch.equal(ref_ids[0, 400:512], expected_ties)

            for _ in range(5):
                _reset_mutable_state()
                binding.scratch.fill_(173)
                binding.selected_positions.fill_(-77)
                qsa.run(
                    binding,
                    query=dummy_query,
                    selection_only=True,
                    groups_only=True,
                    **dyn,
                )
                torch.cuda.synchronize(device)
                assert torch.all(binding.selected_positions == -77)
                assert torch.equal(binding.topk_group_ids, ref_ids)
                torch.testing.assert_close(
                    binding.topk_values,
                    ref_vals,
                    atol=0.0,
                    rtol=0.0,
                )
        finally:
            result.close()
