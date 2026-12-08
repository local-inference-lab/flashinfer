"""Tests for QSA persistent empty-chunk fast-skip, ordering, and groups_only guards."""

from types import SimpleNamespace

import pytest
import torch
from b12x.attention.dsa_indexer import tiled_topk
from b12x.attention.dsa_indexer.tiled_topk import DSATiledTopkKernel
from b12x.attention.qsa import _contract, _kernels
from b12x.attention.qsa._kernels import (
    launch_score_representatives,
    launch_score_representatives_tiled,
    launch_stabilize_topk,
    launch_stage_topk_carry,
    launch_topk_groups,
)

from tests.experimental.b12x.conftest import require_b12x


def test_groups_only_validation_guards():
    dummy_kwargs = dict(
        query=None,
        index_query=None,
        raw_index_key=None,
        request_ids=None,
        query_positions=None,
        rope_positions=None,
        sequence_lengths=None,
        query_start_loc=None,
        num_accepted_tokens=None,
        is_prefilling=None,
    )
    with pytest.raises(ValueError, match="groups_only requires selection_only"):
        _contract._run(object(), **dummy_kwargs, selection_only=False, groups_only=True)
    with pytest.raises(ValueError, match="groups_only requires selection_only"):
        _contract._run(
            object(),
            **dummy_kwargs,
            selection_only=True,
            cache_only=True,
            groups_only=True,
        )

    fake_binding = object.__new__(_contract.Binding)
    object.__setattr__(fake_binding, "plan", object.__new__(_contract.Plan))
    object.__setattr__(
        fake_binding, "state", SimpleNamespace(caps=SimpleNamespace(dcp_size=1))
    )
    object.__setattr__(fake_binding, "draft_selection", None)
    object.__setattr__(fake_binding, "selection_stream", None)
    with pytest.raises(ValueError, match="groups_only requires selection_only=True"):
        _contract.run(
            fake_binding,
            query=None,
            request_ids=None,
            query_positions=None,
            selection_only=False,
            groups_only=True,
        )

    object.__setattr__(fake_binding, "draft_selection", object())
    with pytest.raises(ValueError, match="draft_selection"):
        _contract.run(
            fake_binding,
            query=None,
            request_ids=None,
            query_positions=None,
            selection_only=True,
            groups_only=True,
        )


def test_tiled_topk_skip_negative_lengths_rejects_extent_splits():
    with pytest.raises(
        ValueError, match="skip_negative_lengths requires extent_splits"
    ):
        DSATiledTopkKernel(extent_splits=2, skip_negative_lengths=True)


def test_empty_chunk_opt_in_flags_and_sm_count_forwarding(monkeypatch):
    launched = []

    def fake_launch(kernel, grid, *args, **kwargs):
        launched.append((kernel, grid, kwargs))

    sm_calls = []

    def fail_if_sm_queried(device):
        sm_calls.append(device)
        return 12

    monkeypatch.setattr(_kernels, "_launch_triton", fake_launch)
    monkeypatch.setattr(_kernels, "get_active_sm_count", fail_if_sm_queried)

    prior_values = torch.zeros((4, 512), dtype=torch.float32)
    eligible = torch.zeros((4,), dtype=torch.int32)
    scores = torch.zeros((4, 1024), dtype=torch.float32)

    launch_stage_topk_carry(
        prior_values=prior_values,
        eligible_counts=eligible,
        scores=scores,
        group_offset=256,
        group_budget=512,
    )
    assert launched[-1][2]["SKIP_EMPTY_MERGE"] is False
    assert sm_calls == []

    launch_stage_topk_carry(
        prior_values=prior_values,
        eligible_counts=eligible,
        scores=scores,
        group_offset=256,
        group_budget=512,
        skip_empty_merge=True,
        sm_count=16,
    )
    assert launched[-1][2]["SKIP_EMPTY_MERGE"] is True
    assert sm_calls == []

    caps = SimpleNamespace(
        max_groups=1024,
        group_budget=512,
        index_heads=1,
        index_head_dim=64,
        compress_ratio=4,
        compressed_page_size=8,
    )
    prepared_query = torch.zeros((4, 1, 64), dtype=torch.bfloat16)
    positions = torch.zeros((4,), dtype=torch.int32)
    request_ids = torch.zeros((4,), dtype=torch.int32)
    seq_lens = torch.zeros((1,), dtype=torch.int32)
    cache = torch.zeros((1, 8, 64), dtype=torch.bfloat16)
    block_table = torch.zeros((1, 1), dtype=torch.int32)
    merge_lengths = torch.zeros((4,), dtype=torch.int32)

    launch_score_representatives(
        prepared_query=prepared_query,
        query_positions=positions,
        request_ids=request_ids,
        sequence_lengths=seq_lens,
        compressed_cache=cache,
        compressed_block_table=block_table,
        scores=scores,
        eligible_counts=eligible,
        merge_lengths=merge_lengths,
        group_offset=256,
        group_count=256,
        caps=caps,
        skip_empty_merge=True,
        sm_count=16,
    )
    assert launched[-1][2]["SKIP_EMPTY_MERGE"] is True
    assert sm_calls == []

    # group_offset == 0 and reuse_eligible=False must not probe get_active_sm_count.
    launch_score_representatives_tiled(
        prepared_query=prepared_query,
        query_positions=positions,
        request_ids=request_ids,
        sequence_lengths=seq_lens,
        compressed_cache=cache,
        compressed_block_table=block_table,
        scores=scores,
        eligible_counts=eligible,
        merge_lengths=merge_lengths,
        group_offset=0,
        group_count=256,
        caps=caps,
        reuse_eligible=False,
        skip_empty_merge=False,
    )
    launch_score_representatives_tiled(
        prepared_query=prepared_query,
        query_positions=positions,
        request_ids=request_ids,
        sequence_lengths=seq_lens,
        compressed_cache=cache,
        compressed_block_table=block_table,
        scores=scores,
        eligible_counts=eligible,
        merge_lengths=merge_lengths,
        group_offset=256,
        group_count=256,
        caps=caps,
        reuse_eligible=False,
        skip_empty_merge=True,
    )
    assert sm_calls == []


def test_run_row_topk_skips_sm_probe_when_skip_negative_lengths_false(monkeypatch):
    def fail_sm(_device):
        raise AssertionError("get_active_sm_count should not be called")

    monkeypatch.setattr(tiled_topk, "get_active_sm_count", fail_sm)
    monkeypatch.setattr(tiled_topk, "_to_kernel_tensor", lambda *a, **kw: None)
    monkeypatch.setattr(tiled_topk, "current_cuda_stream", lambda: None)
    captured = {}

    def fake_launch(_kernel, *, compile_spec, compile_args, runtime_args):
        captured["max_ctas"] = runtime_args[-2]
        return object()

    monkeypatch.setattr(tiled_topk, "b12x_launch", fake_launch)
    monkeypatch.setattr(tiled_topk, "_build_row_topk_kernel", lambda *a, **kw: object())
    monkeypatch.setattr(tiled_topk, "_flat_tensor_compile_key", lambda *a, **kw: ())
    monkeypatch.setattr(tiled_topk, "_tensor_compile_key", lambda *a, **kw: ())

    logits = torch.zeros((4, 1024), dtype=torch.float32)
    lengths = torch.full((4,), 1024, dtype=torch.int32)
    tiled_topk.run_row_topk(
        row_logits=logits,
        lengths=lengths,
        topk=512,
        skip_negative_lengths=False,
    )
    assert int(captured["max_ctas"]) == 1


def test_run_prepared_selection_only_groups_only_passes_none_query(monkeypatch):
    seen = {}

    def fake_decode_impl(query, *args, **kwargs):
        seen["query"] = query
        seen["groups_only"] = kwargs.get("groups_only")

    monkeypatch.setattr(_contract, "_qsa_decode_impl", fake_decode_impl)
    monkeypatch.setattr(_contract, "_check_tensor", lambda *a, **kw: None)
    monkeypatch.setattr(_contract, "_require_runtime_abi", lambda *a, **kw: None)
    monkeypatch.setattr(
        _contract, "_require_mutation_alias_contract", lambda *a, **kw: None
    )

    dummy_tensor = torch.zeros((1,), dtype=torch.int32)
    index_query = SimpleNamespace(
        device=SimpleNamespace(type="cuda"),
        shape=(1, 1, 64),
        ndim=3,
        stride=lambda d: (64, 64, 1)[d],
    )
    raw_index_key = SimpleNamespace(
        shape=(1, 64),
        ndim=2,
        stride=lambda d: (64, 1)[d],
    )
    rope_positions = torch.zeros((1, 1), dtype=torch.int64)
    fake_layout = SimpleNamespace(
        prepared_query_offset_bytes=0,
        score_offset_bytes=0,
        eligible_counts_offset_bytes=0,
        merge_lengths_offset_bytes=0,
        topk_values_offset_bytes=0,
        topk_indices_offset_bytes=0,
        topk_values_b_offset_bytes=0,
        topk_indices_b_offset_bytes=0,
        topk_offset_bytes=0,
        partial_output_offset_bytes=0,
        partial_lse_offset_bytes=0,
        output_lse_offset_bytes=0,
    )
    fake_caps = SimpleNamespace(
        device=torch.device("cpu"),
        max_batch=1,
        max_q_rows=1,
        max_seq_len=64,
        max_speculative_tokens=0,
        compress_ratio=4,
        budget=2048,
        index_heads=1,
        index_head_dim=64,
        index_rotary_dim=64,
        position_axes=1,
        q_heads=1,
        head_dim=64,
        mrope_sections=None,
        mrope_interleaved=False,
        rms_norm_eps=1e-6,
        dcp_size=1,
        dcp_rank=0,
        cp_kv_cache_interleave_size=1,
        attention_splits=0,
    )
    fake_state = SimpleNamespace(
        abi=None,
        caps=fake_caps,
        config=SimpleNamespace(sparse_gqa_direct_kv_warps=4),
        score_chunk_groups=16,
        score_workspace_width=528,
        num_score_chunks=1,
        max_split_row_product=1,
        workspace_q_rows=1,
        _layout=fake_layout,
    )
    fake_binding = object.__new__(_contract.Binding)
    for k, v in dict(
        state=fake_state,
        plan=SimpleNamespace(handle=1),
        scratch=dummy_tensor,
        main_k_cache=dummy_tensor,
        main_v_cache=dummy_tensor,
        k_descale=None,
        v_descale=None,
        main_block_table=dummy_tensor,
        compressed_k_cache=dummy_tensor,
        compressed_block_table=dummy_tensor,
        raw_k_ring=dummy_tensor,
        raw_logical_positions=dummy_tensor,
        raw_rope_positions=dummy_tensor,
        raw_interval_start_positions=dummy_tensor,
        raw_state_slot_ids=dummy_tensor,
        index_q_norm_weight=dummy_tensor,
        index_k_norm_weight=dummy_tensor,
        rope_cos=dummy_tensor,
        rope_sin=dummy_tensor,
        output=dummy_tensor,
        selected_positions=dummy_tensor,
    ).items():
        object.__setattr__(fake_binding, k, v)
    _contract._run(
        fake_binding,
        query=dummy_tensor,
        index_query=index_query,
        raw_index_key=raw_index_key,
        request_ids=dummy_tensor,
        query_positions=dummy_tensor,
        rope_positions=rope_positions,
        sequence_lengths=dummy_tensor,
        query_start_loc=dummy_tensor,
        num_accepted_tokens=dummy_tensor,
        is_prefilling=dummy_tensor,
        selection_only=True,
        programs=SimpleNamespace(support={}),
        groups_only=True,
    )
    assert seen["query"] is None
    assert seen["groups_only"] is True


@pytest.mark.parametrize("rows", [1, 8, 33, 257, 1025])
@pytest.mark.parametrize("all_empty", [True, False])
def test_qsa_empty_chunk_fast_skip_preserves_canonical_carry_and_order(rows, all_empty):
    device = require_b12x()

    torch.manual_seed(13 + rows)
    budget = 512
    group_offset = 4096
    group_count = 1024
    stride = budget + group_count

    # Seed canonical chunk-0 carry values with exact descending (score, -group_id) order.
    raw_carry_values = (
        torch.rand((rows, budget), dtype=torch.float32, device=device) * 4.0
    )
    # Introduce exact ties on row 0 to exercise deterministic lower-group-ID tie breaking.
    raw_carry_values[0, :16] = 1.25
    carry_values, order = torch.sort(raw_carry_values, dim=1, descending=True)
    carry_ids = order.to(torch.int32)
    carry_values = carry_values.contiguous()
    carry_ids = carry_ids.contiguous()

    # Exercise boundary eligible counts: 0, group_offset - 1, group_offset, group_offset + 1, active.
    if all_empty:
        eligible_counts = torch.full(
            (rows,), group_offset - 1, dtype=torch.int32, device=device
        )
        if rows >= 2:
            eligible_counts[0] = 0
            eligible_counts[1] = group_offset
    else:
        eligible_counts = torch.full(
            (rows,), group_offset - 1, dtype=torch.int32, device=device
        )
        eligible_counts[0] = group_offset + 1
        eligible_counts[::5] = group_offset + 128
        if rows >= 4:
            eligible_counts[1] = 0
            eligible_counts[2] = group_offset

    # First verify chunk 0 (group_offset=0) emits canonical descending (score, -group_id) order
    # without pre-sorting outputs.
    chunk0_scores = torch.full(
        (rows, stride), -float("inf"), dtype=torch.float32, device=device
    )
    chunk0_scores[:, :budget] = raw_carry_values
    chunk0_lengths = torch.full((rows,), budget, dtype=torch.int32, device=device)
    chunk0_eligible = torch.full((rows,), budget, dtype=torch.int32, device=device)
    radix_vals = torch.full(
        (rows, budget), -float("inf"), dtype=torch.float32, device=device
    )
    radix_ids = torch.full((rows, budget), -1, dtype=torch.int32, device=device)
    stable_vals = torch.empty_like(carry_values)
    stable_ids = torch.empty_like(carry_ids)
    dummy = torch.zeros((rows, 8), dtype=torch.int32, device=device)
    dummy_f = torch.zeros((rows,), dtype=torch.float32, device=device)
    chunk0_out_vals = torch.empty_like(carry_values)
    chunk0_out_ids = torch.empty_like(carry_ids)

    launch_topk_groups(
        scores=chunk0_scores,
        eligible_counts=chunk0_lengths,
        topk_values=radix_vals,
        topk_group_ids=radix_ids,
        group_budget=budget,
        skip_negative_lengths=False,
    )
    launch_stabilize_topk(
        scores=chunk0_scores,
        merge_lengths=chunk0_lengths,
        prior_ids=chunk0_out_ids,
        eligible_counts=chunk0_eligible,
        topk_values=chunk0_out_vals,
        topk_group_ids=chunk0_out_ids,
        radix_topk_values=radix_vals,
        tie_counts=dummy,
        greater_counts=dummy,
        stable_values=stable_vals,
        stable_ids=stable_ids,
        thresholds=dummy_f,
        greater_totals=dummy[:, 0],
        group_offset=0,
        group_budget=budget,
    )
    torch.cuda.synchronize(device)
    # Row 0 ties (value 1.25 at groups 0..15) must appear in ascending group_id order.
    row0_vals = chunk0_out_vals[0]
    assert torch.all(row0_vals[:-1] >= row0_vals[1:])
    assert torch.equal(chunk0_out_vals, carry_values)

    # Now exercise group_offset > 0 empty-chunk fast-skip with merge_lengths == -1 sentinel.
    scores = torch.full(
        (rows, stride), -float("inf"), dtype=torch.float32, device=device
    )
    new_scores = torch.rand((rows, 128), dtype=torch.float32, device=device) * 4.0 + 2.0
    if not all_empty:
        scores[0, budget : budget + 1] = new_scores[0, :1]
        scores[::5, budget : budget + 128] = new_scores[::5]

    out_vals = carry_values.clone()
    out_ids = carry_ids.clone()
    radix_vals.fill_(-float("inf"))
    radix_ids.fill_(-1)

    launch_stage_topk_carry(
        prior_values=out_vals,
        eligible_counts=eligible_counts,
        scores=scores,
        group_offset=group_offset,
        group_budget=budget,
        skip_empty_merge=True,
    )
    chunk_eligible = (eligible_counts - group_offset).clamp(0, group_count)
    merge_lengths = torch.where(
        chunk_eligible > 0, budget + chunk_eligible, torch.full_like(chunk_eligible, -1)
    )
    launch_topk_groups(
        scores=scores,
        eligible_counts=merge_lengths,
        topk_values=radix_vals,
        topk_group_ids=radix_ids,
        group_budget=budget,
        skip_negative_lengths=True,
    )
    launch_stabilize_topk(
        scores=scores,
        merge_lengths=merge_lengths,
        prior_ids=out_ids,
        eligible_counts=eligible_counts,
        topk_values=out_vals,
        topk_group_ids=out_ids,
        radix_topk_values=radix_vals,
        tie_counts=dummy,
        greater_counts=dummy,
        stable_values=stable_vals,
        stable_ids=stable_ids,
        thresholds=dummy_f,
        greater_totals=dummy[:, 0],
        group_offset=group_offset,
        group_budget=budget,
    )
    torch.cuda.synchronize(device)

    empty_mask = chunk_eligible == 0
    if empty_mask.any():
        torch.testing.assert_close(
            out_vals[empty_mask], carry_values[empty_mask], atol=0.0, rtol=0.0
        )
        assert torch.equal(out_ids[empty_mask], carry_ids[empty_mask])

    if not all_empty:
        active_indices = torch.nonzero(~empty_mask, as_tuple=False).flatten().tolist()
        for r in active_indices:
            n_new = int(chunk_eligible[r].item())
            cand_vals = torch.cat([carry_values[r], scores[r, budget : budget + n_new]])
            cand_ids = torch.cat(
                [
                    carry_ids[r],
                    torch.arange(
                        group_offset,
                        group_offset + n_new,
                        dtype=torch.int32,
                        device=device,
                    ),
                ]
            )
            # Verify exact descending (score, -group_id) order without pre-sorting outputs.
            score_bits = cand_vals.view(torch.uint32).to(torch.int64) & 0xFFFFFFFF
            id_key = 0xFFFFFFFF - (cand_ids.to(torch.int64) & 0xFFFFFFFF)
            keys = (score_bits << 32) | id_key
            _, ref_idx = torch.topk(keys, budget, largest=True, sorted=True)
            torch.testing.assert_close(
                out_vals[r], cand_vals[ref_idx], atol=0.0, rtol=0.0
            )
            assert torch.equal(out_ids[r], cand_ids[ref_idx])


def test_score_representatives_tiled_sentinel_and_persistent_stepping():
    device = require_b12x()
    torch.manual_seed(41)

    rows = 65
    budget = 512
    group_offset = 256
    group_count = 128
    max_groups = group_offset + group_count
    page_size = 16
    head_dim = 64
    index_heads = 2
    compress_ratio = 4
    num_pages = max_groups // page_size

    caps = SimpleNamespace(
        max_groups=max_groups,
        group_budget=budget,
        index_heads=index_heads,
        index_head_dim=head_dim,
        compress_ratio=compress_ratio,
        compressed_page_size=page_size,
    )
    prepared_query = torch.randn(
        (rows, index_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    compressed_cache = torch.randn(
        (num_pages, page_size, head_dim), dtype=torch.bfloat16, device=device
    )
    block_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .contiguous()
    )
    sequence_lengths = torch.tensor(
        [max_groups * compress_ratio], dtype=torch.int32, device=device
    )

    request_ids = torch.zeros((rows,), dtype=torch.int32, device=device)
    eligible_counts = torch.full((rows,), 200, dtype=torch.int32, device=device)
    # Mix invalid requests (-1), empty 0 < eligible <= group_offset, and active rows.
    request_ids[0::7] = -1
    eligible_counts[0::7] = 0
    eligible_counts[1::7] = group_offset
    eligible_counts[2::7] = group_offset + 1
    eligible_counts[3::7] = group_offset + 64
    eligible_counts[4::7] = max_groups
    query_positions = (eligible_counts * compress_ratio - 1).clamp(min=0)

    scores = torch.full(
        (rows, budget + group_count), -float("inf"), dtype=torch.float32, device=device
    )
    merge_lengths = torch.full((rows,), -99, dtype=torch.int32, device=device)

    launch_score_representatives_tiled(
        prepared_query=prepared_query,
        query_positions=query_positions,
        request_ids=request_ids,
        sequence_lengths=sequence_lengths,
        compressed_cache=compressed_cache,
        compressed_block_table=block_table,
        scores=scores,
        eligible_counts=eligible_counts,
        merge_lengths=merge_lengths,
        group_offset=group_offset,
        group_count=group_count,
        caps=caps,
        reuse_eligible=True,
        skip_empty_merge=True,
        sm_count=1,
    )
    torch.cuda.synchronize(device)

    carry = eligible_counts.clamp(max=group_offset).clamp(max=budget)
    chunk_elig = (eligible_counts - group_offset).clamp(0, group_count)
    expected_merge = torch.where(
        chunk_elig > 0, carry + chunk_elig, torch.full_like(chunk_elig, -1)
    )
    assert torch.equal(merge_lengths, expected_merge)

    # Verify active-row scores against the scalar FP32 scorer.
    ref_scores = torch.full_like(scores, -float("inf"))
    ref_eligible = torch.empty_like(eligible_counts)
    ref_merge = torch.empty_like(merge_lengths)
    launch_score_representatives(
        prepared_query=prepared_query,
        query_positions=query_positions,
        request_ids=request_ids,
        sequence_lengths=sequence_lengths,
        compressed_cache=compressed_cache,
        compressed_block_table=block_table,
        scores=ref_scores,
        eligible_counts=ref_eligible,
        merge_lengths=ref_merge,
        group_offset=group_offset,
        group_count=group_count,
        caps=caps,
        skip_empty_merge=True,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(ref_merge, expected_merge)
    for r in range(rows):
        n_new = int(chunk_elig[r].item())
        if n_new > 0:
            c = int(carry[r].item())
            torch.testing.assert_close(
                scores[r, c : c + n_new],
                ref_scores[r, c : c + n_new],
                atol=1e-2,
                rtol=1e-2,
            )


@pytest.mark.parametrize("skip_empty_merge", [False, True])
def test_stage_carry_and_scalar_scorer_preserve_intermediate_rows(skip_empty_merge):
    device = require_b12x()
    torch.manual_seed(53)

    rows = 8
    budget = 512
    group_offset = 256
    group_count = 128
    max_groups = group_offset + group_count
    page_size = 16
    head_dim = 64
    index_heads = 1
    compress_ratio = 4
    num_pages = max_groups // page_size

    caps = SimpleNamespace(
        max_groups=max_groups,
        group_budget=budget,
        index_heads=index_heads,
        index_head_dim=head_dim,
        compress_ratio=compress_ratio,
        compressed_page_size=page_size,
    )
    prepared_query = torch.randn(
        (rows, index_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    compressed_cache = torch.randn(
        (num_pages, page_size, head_dim), dtype=torch.bfloat16, device=device
    )
    block_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .contiguous()
    )
    sequence_lengths = torch.tensor(
        [max_groups * compress_ratio], dtype=torch.int32, device=device
    )
    request_ids = torch.zeros((rows,), dtype=torch.int32, device=device)
    # Cover 0 < eligible <= group_offset (carry < budget, empty chunk 1).
    eligible_counts = torch.tensor(
        [0, 17, 128, 250, 256, 257, 300, 384], dtype=torch.int32, device=device
    )
    query_positions = (eligible_counts * compress_ratio - 1).clamp(min=0)

    carry_values = torch.full(
        (rows, budget), -float("inf"), dtype=torch.float32, device=device
    )
    carry_ids = torch.full((rows, budget), -1, dtype=torch.int32, device=device)
    for r in range(rows):
        c = min(int(eligible_counts[r].item()), group_offset, budget)
        if c > 0:
            vals = torch.linspace(2.0, 0.5, c, dtype=torch.float32, device=device)
            carry_values[r, :c] = vals
            carry_ids[r, :c] = torch.arange(c, dtype=torch.int32, device=device)

    # Poison scores scratch to catch any missing carry staging.
    scores = torch.full(
        (rows, budget + group_count), 999.0, dtype=torch.float32, device=device
    )
    merge_lengths = torch.empty((rows,), dtype=torch.int32, device=device)
    out_vals = carry_values.clone()
    out_ids = carry_ids.clone()
    radix_vals = torch.full_like(out_vals, -float("inf"))
    radix_ids = torch.full_like(out_ids, -1)
    stable_vals = torch.empty_like(out_vals)
    stable_ids = torch.empty_like(out_ids)
    dummy = torch.zeros((rows, 8), dtype=torch.int32, device=device)
    dummy_f = torch.zeros((rows,), dtype=torch.float32, device=device)

    launch_stage_topk_carry(
        prior_values=out_vals,
        eligible_counts=eligible_counts,
        scores=scores,
        group_offset=group_offset,
        group_budget=budget,
        skip_empty_merge=skip_empty_merge,
    )
    launch_score_representatives(
        prepared_query=prepared_query,
        query_positions=query_positions,
        request_ids=request_ids,
        sequence_lengths=sequence_lengths,
        compressed_cache=compressed_cache,
        compressed_block_table=block_table,
        scores=scores,
        eligible_counts=eligible_counts,
        merge_lengths=merge_lengths,
        group_offset=group_offset,
        group_count=group_count,
        caps=caps,
        skip_empty_merge=skip_empty_merge,
    )
    launch_topk_groups(
        scores=scores,
        eligible_counts=merge_lengths,
        topk_values=radix_vals,
        topk_group_ids=radix_ids,
        group_budget=budget,
        skip_negative_lengths=skip_empty_merge,
    )
    launch_stabilize_topk(
        scores=scores,
        merge_lengths=merge_lengths,
        prior_ids=out_ids,
        eligible_counts=eligible_counts,
        topk_values=out_vals,
        topk_group_ids=out_ids,
        radix_topk_values=radix_vals,
        tie_counts=dummy,
        greater_counts=dummy,
        stable_values=stable_vals,
        stable_ids=stable_ids,
        thresholds=dummy_f,
        greater_totals=dummy[:, 0],
        group_offset=group_offset,
        group_budget=budget,
    )
    torch.cuda.synchronize(device)

    # All rows with eligible <= group_offset must retain their exact carry values/IDs.
    empty_rows = eligible_counts <= group_offset
    torch.testing.assert_close(
        out_vals[empty_rows], carry_values[empty_rows], atol=0.0, rtol=0.0
    )
    assert torch.equal(out_ids[empty_rows], carry_ids[empty_rows])


def test_qsa_run_groups_only_skips_position_expansion_and_matches_selection():
    from b12x.attention import qsa
    from b12x.preparation import PreparationSession
    from b12x.preparation.types import PreparedCall

    device = require_b12x()
    torch.manual_seed(71)
    caps = qsa.Caps(
        device=device,
        max_batch=2,
        max_raw_state_slots=2,
        max_q_rows=4,
        max_seq_len=4096,
        num_main_cache_pages=64,
        num_compressed_cache_pages=64,
        main_page_size=64,
        compressed_page_size=16,
        score_workspace_bytes=4 * (512 + 256) * 4,
    )
    declaration = qsa.plan(
        caps,
        invocation=qsa.invocation_from_descriptors(
            caps, operands=dict(_contract._canonical_abi(caps))
        ),
    )
    main_k = torch.zeros(
        (
            caps.num_main_cache_pages,
            caps.main_page_size,
            caps.kv_heads,
            caps.head_dim,
        ),
        dtype=caps.kv_dtype,
        device=device,
    )
    main_v = torch.zeros_like(main_k)
    main_table = (
        torch.arange(64, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(caps.max_batch, -1)
        .contiguous()
    )
    compressed = torch.randn(
        (
            caps.num_compressed_cache_pages,
            caps.compressed_page_size,
            caps.index_head_dim,
        ),
        dtype=torch.bfloat16,
        device=device,
    )
    compressed_table = (
        torch.arange(64, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(caps.max_batch, -1)
        .contiguous()
    )
    raw_ring = torch.zeros(
        (caps.max_raw_state_slots, caps.raw_ring_capacity, caps.index_head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    raw_tags = torch.full(
        (caps.max_raw_state_slots, caps.raw_ring_capacity),
        -1,
        dtype=torch.int64,
        device=device,
    )
    raw_rope = torch.full(
        (caps.max_raw_state_slots, caps.raw_ring_capacity, caps.position_axes),
        -1,
        dtype=torch.int64,
        device=device,
    )
    raw_interval = torch.tensor([4093, 399], dtype=torch.int64, device=device)
    slot_ids = torch.arange(caps.max_batch, dtype=torch.int64, device=device)
    q_weight = torch.zeros((caps.index_head_dim,), dtype=torch.float32, device=device)
    k_weight = torch.zeros_like(q_weight)
    rope_cos = torch.ones(
        (caps.max_seq_len, caps.index_rotary_dim // 2),
        dtype=torch.float32,
        device=device,
    )
    rope_sin = torch.zeros_like(rope_cos)
    output = torch.zeros(
        (caps.max_q_rows, caps.q_heads, caps.head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    selected = torch.full(
        (caps.max_q_rows, caps.selection_width), -77, dtype=torch.int32, device=device
    )
    binding_kwargs = dict(
        main_k_cache=main_k,
        main_v_cache=main_v,
        k_descale=None,
        v_descale=None,
        main_block_table=main_table,
        compressed_k_cache=compressed,
        compressed_block_table=compressed_table,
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
    index_query = torch.randn(
        (caps.max_q_rows, caps.index_heads, caps.index_head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    raw_index_key = torch.zeros(
        (caps.max_q_rows, caps.index_head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    # Row 0 (req 0) spans all 4 chunks, row 1 (req 1) stops in chunk 0, rows 2-3 pad.
    request_ids = torch.tensor([0, 1, -1, -1], dtype=torch.int64, device=device)
    query_positions = torch.tensor(
        [4094, 400, -1, -1], dtype=torch.int64, device=device
    )
    rope_positions = (
        query_positions[:, None]
        .expand(caps.max_q_rows, caps.position_axes)
        .contiguous()
    )
    sequence_lengths = torch.tensor([4095, 401], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    num_accepted = torch.tensor([1, 1], dtype=torch.int32, device=device)
    is_prefilling = torch.tensor([False, False], dtype=torch.bool, device=device)
    dummy_query = torch.zeros_like(output)

    dynamic = dict(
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

    prepared_spec = {}

    def prepare_call(state):
        spec = state.scratch_specs()[0]
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        b = state.bind_for_preparation(scratch=scratch, **binding_kwargs)
        prepared_spec["spec"] = spec
        return PreparedCall(
            run=lambda: state.run_for_preparation(b, query=dummy_query, **dynamic),
            reset=lambda: None,
            restore=lambda: None,
            owners=(scratch, b, dynamic),
        )

    with PreparationSession(device=device, autotune=False) as session:
        result = session.prepare(
            (declaration.request(name="qsa-groups-only", prepare_call=prepare_call),)
        )
        try:
            spec = prepared_spec["spec"]
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            binding = qsa.bind(declaration, scratch=scratch, **binding_kwargs)
            assert binding.state.num_score_chunks == 4

            init_compressed = compressed.clone()
            init_ring = raw_ring.clone()
            init_tags = raw_tags.clone()
            init_rope = raw_rope.clone()
            init_interval = raw_interval.clone()

            def reset_state():
                compressed.copy_(init_compressed)
                raw_ring.copy_(init_ring)
                raw_tags.copy_(init_tags)
                raw_rope.copy_(init_rope)
                raw_interval.copy_(init_interval)
                binding.scratch.fill_(173)
                binding.selected_positions.fill_(-77)

            reset_state()
            qsa.run(
                binding,
                query=dummy_query,
                selection_only=True,
                groups_only=False,
                **dynamic,
            )
            torch.cuda.synchronize(device)
            ref_ids = binding.topk_group_ids.clone()
            ref_vals = binding.topk_values.clone()
            assert not torch.all(binding.selected_positions == -77)

            reset_state()
            qsa.run(
                binding,
                query=dummy_query,
                selection_only=True,
                groups_only=True,
                **dynamic,
            )
            torch.cuda.synchronize(device)
            assert torch.all(binding.selected_positions == -77)
            assert torch.equal(binding.topk_group_ids, ref_ids)
            torch.testing.assert_close(
                binding.topk_values, ref_vals, atol=0.0, rtol=0.0
            )
        finally:
            result.close()


def test_support_kernel_key_distinguishes_reuse_and_skip_flags() -> None:
    from flashinfer.experimental.b12x.attention.qsa._kernels import (
        _score_representatives_tiled_kernel,
        _stage_topk_carry_kernel,
        _support_kernel_key,
    )

    base = {
        "GROUP_COUNT": 4096,
        "TILE_ROWS": 128,
        "BLOCK_G": 64,
        "GROUP_TILES": 64,
        "GROUP_OFFSET": 4096,
    }
    k00 = _support_kernel_key(
        _score_representatives_tiled_kernel,
        {**base, "REUSE_ELIGIBLE": False, "SKIP_EMPTY_MERGE": False},
    )
    k11 = _support_kernel_key(
        _score_representatives_tiled_kernel,
        {**base, "REUSE_ELIGIBLE": True, "SKIP_EMPTY_MERGE": True},
    )
    assert k00 != k11
    c0 = _support_kernel_key(
        _stage_topk_carry_kernel,
        {"GROUP_OFFSET": 4096, "SKIP_EMPTY_MERGE": False},
    )
    c1 = _support_kernel_key(
        _stage_topk_carry_kernel,
        {"GROUP_OFFSET": 4096, "SKIP_EMPTY_MERGE": True},
    )
    assert c0 != c1
