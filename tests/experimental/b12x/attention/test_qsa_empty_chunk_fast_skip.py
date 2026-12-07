"""Tests for QSA persistent empty-chunk fast-skip, ordering, and groups_only guards."""

from types import SimpleNamespace

import pytest
import torch
from b12x.attention.dsa_indexer.tiled_topk import DSATiledTopkKernel
from b12x.attention.qsa import _contract
from b12x.attention.qsa._kernels import (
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
    raw_carry_values = torch.rand((rows, budget), dtype=torch.float32, device=device) * 4.0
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
