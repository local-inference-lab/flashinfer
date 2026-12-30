"""Regression tests for request_id and sequence-length bounds in pooled selection."""

from __future__ import annotations

import pytest
import torch

from b12x.attention import sparse_mla
from b12x.preparation import PreparationSession, PreparedCall
from tests.experimental.b12x.attention.test_glm_next_mla import (
    _pooled_selection_reference,
)
from tests.experimental.b12x.conftest import require_b12x


@torch.inference_mode()
@pytest.mark.parametrize("planned", [False, True])
def test_pooled_selection_guards_out_of_range_request_ids_and_positions(
    planned: bool,
) -> None:
    require_b12x()
    device = torch.device("cuda", 0)
    pool_size = 4
    pool_topk = 8
    block_size = 64
    block_stride_rows = 64
    num_cache_blocks = 32
    max_num_blocks = 8
    num_requests = 2
    rows = 5
    output_width = pool_topk * pool_size + pool_size - 1

    # Allocate a guard region around block_table by slicing a tight interior view
    # filled with valid-looking page IDs outside the live request range.
    backing = torch.full(
        (num_requests + 4, max_num_blocks), 7, dtype=torch.int32, device=device
    )
    block_table = backing[2 : 2 + num_requests]
    block_table[0] = torch.arange(max_num_blocks, dtype=torch.int32, device=device)
    block_table[1] = torch.arange(
        max_num_blocks, 2 * max_num_blocks, dtype=torch.int32, device=device
    )

    pool_indices = torch.full((rows, pool_topk), -1, dtype=torch.int32, device=device)
    for row in range(rows):
        pool_indices[row, :4] = torch.tensor(
            [0, 2, 16, 17], dtype=torch.int32, device=device
        )

    # Row 0: valid request 0
    # Row 1: sentinel padded request_id = -1 with non-negative position 0
    # Row 2: sentinel padded request_id = -1 with long position 512
    # Row 3: out-of-range request_id = num_requests (would read backing[4] == 7)
    # Row 4: valid request 1 with negative last_token_position = -2 (empty/inactive)
    request_ids = torch.tensor(
        [0, -1, -1, num_requests, 1], dtype=torch.int32, device=device
    )
    last_token_positions = torch.tensor(
        [130, 0, 512, 130, -2], dtype=torch.int64, device=device
    )

    output = torch.full((rows, output_width), 999, dtype=torch.int32, device=device)
    active_counts = torch.full((rows,), 999, dtype=torch.int32, device=device)

    plan = None
    if planned:
        plan = sparse_mla.plan_pooled_selection(
            device=device,
            max_rows=rows,
            page_size=block_size,
            max_page_table_width=max_num_blocks,
            num_cache_blocks=num_cache_blocks,
            pool_size=pool_size,
            pool_topk=pool_topk,
            block_stride_rows=block_stride_rows,
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            request = plan.request(
                name="pooled_selection_bounds",
                prepare_call=lambda state: PreparedCall(
                    run=lambda: state.run(
                        pool_indices,
                        last_token_positions,
                        request_ids,
                        block_table,
                        output,
                        active_counts,
                        pool_size=pool_size,
                        block_size=block_size,
                        block_stride_rows=block_stride_rows,
                        num_cache_blocks=num_cache_blocks,
                    )
                ),
            )
            session.prepare((request,))
            sparse_mla.expand_pooled_topk_to_physical_slots(
                pool_indices,
                last_token_positions,
                request_ids,
                block_table,
                output,
                active_counts,
                pool_size=pool_size,
                block_size=block_size,
                block_stride_rows=block_stride_rows,
                num_cache_blocks=num_cache_blocks,
                plan=plan,
            )
    else:
        sparse_mla.expand_pooled_topk_to_physical_slots(
            pool_indices,
            last_token_positions,
            request_ids,
            block_table,
            output,
            active_counts,
            pool_size=pool_size,
            block_size=block_size,
            block_stride_rows=block_stride_rows,
            num_cache_blocks=num_cache_blocks,
        )
    torch.cuda.synchronize(device)

    expected_row0, expected_count0 = _pooled_selection_reference(
        pool_indices[:1],
        last_token_positions[:1],
        request_ids[:1],
        block_table,
        pool_size=pool_size,
        block_size=block_size,
        block_stride_rows=block_stride_rows,
        num_cache_blocks=num_cache_blocks,
    )
    torch.testing.assert_close(output[:1], expected_row0, rtol=0, atol=0)
    torch.testing.assert_close(active_counts[:1], expected_count0, rtol=0, atol=0)

    # Rows 1, 2, 3 have invalid request_ids: must output all -1 and active_count == 0
    # without reading backing[1] or backing[4] (which hold valid page ID 7).
    assert torch.equal(
        output[1:4],
        torch.full((3, output_width), -1, dtype=torch.int32, device=device),
    )
    assert torch.equal(
        active_counts[1:4],
        torch.zeros((3,), dtype=torch.int32, device=device),
    )

    # Row 4 has negative last_token_position (-2): clamped to 0 active tokens.
    assert torch.equal(
        output[4],
        torch.full((output_width,), -1, dtype=torch.int32, device=device),
    )
    assert int(active_counts[4].item()) == 0
