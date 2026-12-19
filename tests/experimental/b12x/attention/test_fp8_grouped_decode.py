"""Contract, parity, and CUDA-graph tests for grouped planar-FP8 decode DSA indexing."""

from __future__ import annotations

import pytest
import torch

from ..conftest import require_b12x
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer.fp8_grouped_decode import (
    fp8_grouped_decode_carry_slots,
    fp8_grouped_decode_num_ctas,
    run_fp8_grouped_decode,
    supports_fp8_grouped_decode,
)
from b12x.attention.dsa_indexer.paged import index_topk_fp8
from b12x.attention.dsa_indexer.reference import (
    pack_index_k_cache_reference,
    paged_decode_logits_reference,
)
from b12x.attention.dsa_indexer.scratch import (
    B12XIndexerPagedScratchCaps,
    B12XIndexerScratchCaps,
    INDEXER_PAGED_ROUTE_AUTO,
    INDEXER_PAGED_ROUTE_FUSED,
    INDEXER_PAGED_ROUTE_GROUPED,
    INDEXER_PAGED_ROUTE_TILED,
    INDEXER_SOURCE_LAYOUT_PAGED,
    plan_indexer_paged_scratch,
    plan_indexer_scratch,
)
from b12x.preparation import PreparationSession, PreparedCall, require_prepared

_PAGE_SIZE = 64
_HEAD_DIM = 128
_PAGE_BYTES = _PAGE_SIZE * (_HEAD_DIM + 4)


def _cpu_fp8_inputs(
    *,
    q_rows: int = 8,
    num_requests: int = 2,
    heads: int = 4,
    width_pages: int = 16,
    topk: int = 64,
    with_request_ids: bool = False,
    with_active_width: bool = True,
    with_output_scores: bool = True,
) -> dict[str, torch.Tensor]:
    pt_rows = num_requests if with_request_ids else q_rows
    inputs: dict[str, torch.Tensor] = {
        "q_fp8": torch.empty((q_rows, heads, _HEAD_DIM), dtype=torch.float8_e4m3fn),
        "query_weights": torch.empty((q_rows, heads), dtype=torch.float32),
        "index_k_cache": torch.empty((32, _PAGE_BYTES), dtype=torch.uint8),
        "page_table": torch.zeros((pt_rows, width_pages), dtype=torch.int32),
        "cache_lengths": torch.full((q_rows,), 64, dtype=torch.int32),
        "output_indices": torch.empty((q_rows, topk), dtype=torch.int32),
    }
    if with_active_width:
        inputs["active_width"] = torch.full(
            (1,), width_pages * _PAGE_SIZE, dtype=torch.int32
        )
    if with_output_scores:
        inputs["output_scores"] = torch.empty((q_rows, topk), dtype=torch.float32)
    if with_request_ids:
        inputs["request_ids"] = torch.arange(q_rows, dtype=torch.int32) % max(
            1, num_requests
        )
    return inputs


# ---------------------------------------------------------------------------
# CPU-only contract, routing, scratch, cache-key, and validation tests
# ---------------------------------------------------------------------------


def test_request_ids_none_preserves_legacy_route_and_zero_grouped_scratch() -> None:
    caps_legacy = B12XIndexerPagedScratchCaps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=8,
        max_page_table_width=32,
        topk=512,
        mode="decode",
        route=INDEXER_PAGED_ROUTE_AUTO,
    )
    plan_legacy = plan_indexer_paged_scratch(caps_legacy)
    assert plan_legacy.layout.route != INDEXER_PAGED_ROUTE_GROUPED
    assert plan_legacy.layout.grouped_carry_pairs_elements == 0
    assert plan_legacy.layout.grouped_split_counts_elements == 0
    assert plan_legacy.layout.grouped_meta_words == 0

    storage = torch.empty(plan_legacy.scratch_specs()[0].shape, dtype=torch.uint8)
    binding = plan_legacy.bind(
        scratch=storage,
        real_page_table=torch.zeros((8, 32), dtype=torch.int32),
        cache_seqlens_int32=torch.full((8,), 64, dtype=torch.int32),
    )
    assert binding.request_ids is None
    assert binding.scratch.grouped_carry_pairs is None
    assert binding.scratch.grouped_split_counts is None
    assert binding.scratch.grouped_group_meta is None

    pub_caps = dsa_indexer.Caps(
        device="cpu", num_q_heads=4, max_q_rows=8, max_page_table_width=32, topk=512
    )
    inputs = _cpu_fp8_inputs(q_rows=8, heads=4, width_pages=32, topk=512)
    inv = dsa_indexer.invocation_from_tensors(pub_caps, **inputs)
    assert "request_ids" not in inv["operands"]


def test_auto_and_explicit_grouped_route_selection_and_seqlen_independent_scratch() -> (
    None
):
    for route in (INDEXER_PAGED_ROUTE_AUTO, INDEXER_PAGED_ROUTE_GROUPED):
        short_plan = plan_indexer_paged_scratch(
            B12XIndexerPagedScratchCaps(
                device="cpu",
                num_q_heads=4,
                max_q_rows=16,
                max_page_table_width=32,
                topk=2048,
                mode="decode",
                route=route,
                has_request_ids=True,
                k_cache_row_stride=_PAGE_BYTES,
                k_cache_alignment=16,
                q_fp8_alignment=16,
            )
        )
        long_plan = plan_indexer_paged_scratch(
            B12XIndexerPagedScratchCaps(
                device="cpu",
                num_q_heads=4,
                max_q_rows=16,
                max_page_table_width=2048,
                topk=2048,
                mode="decode",
                route=route,
                has_request_ids=True,
                k_cache_row_stride=_PAGE_BYTES,
                k_cache_alignment=16,
                q_fp8_alignment=16,
            )
        )
        assert short_plan.layout.route == INDEXER_PAGED_ROUTE_GROUPED
        assert long_plan.layout.route == INDEXER_PAGED_ROUTE_GROUPED
        assert short_plan.layout.tile_logits_elements == 0
        assert long_plan.layout.tile_logits_elements == 0
        assert short_plan.layout.fused_pack_elements == 0
        assert short_plan.layout.grouped_carry_pairs_elements > 0
        assert short_plan.layout.grouped_split_counts_elements > 0
        assert short_plan.layout.grouped_meta_words > 0
        assert short_plan.scratch_specs()[0].shape == long_plan.scratch_specs()[0].shape


def test_grouped_binding_accepts_request_table_row_count_distinct_from_q_rows() -> None:
    scratch_plan = plan_indexer_scratch(
        B12XIndexerScratchCaps(
            device="cpu",
            source_layout=INDEXER_SOURCE_LAYOUT_PAGED,
            num_q_heads=4,
            max_q_rows=16,
            max_page_table_width=64,
            topk=512,
            mode="decode",
            route=INDEXER_PAGED_ROUTE_AUTO,
            has_request_ids=True,
            k_cache_row_stride=_PAGE_BYTES,
            k_cache_alignment=16,
            q_fp8_alignment=16,
        )
    )
    assert scratch_plan.layout.route == INDEXER_PAGED_ROUTE_GROUPED
    storage = torch.empty(scratch_plan.scratch_specs()[0].shape, dtype=torch.uint8)

    # Fewer requests than query rows (2 requests x 8 speculative queries).
    req_ids = torch.tensor([0] * 8 + [1] * 8, dtype=torch.int32)
    binding_compact = scratch_plan.bind(
        scratch=storage,
        real_page_table=torch.zeros((2, 64), dtype=torch.int32),
        cache_seqlens_int32=torch.full((16,), 128, dtype=torch.int32),
        request_ids=req_ids,
    )
    assert binding_compact.route == INDEXER_PAGED_ROUTE_GROUPED
    assert binding_compact.request_ids is req_ids

    # Larger request pool than max_q_rows (64 request rows, 4 active queries).
    binding_pool = scratch_plan.bind(
        scratch=storage,
        real_page_table=torch.zeros((64, 64), dtype=torch.int32),
        cache_seqlens_int32=torch.full((4,), 128, dtype=torch.int32),
        request_ids=torch.tensor([10, 10, 55, -1], dtype=torch.int32),
    )
    assert binding_pool.route == INDEXER_PAGED_ROUTE_GROUPED

    with pytest.raises(ValueError, match="requires request_ids"):
        scratch_plan.bind(
            scratch=storage,
            real_page_table=torch.zeros((4, 64), dtype=torch.int32),
            cache_seqlens_int32=torch.full((4,), 128, dtype=torch.int32),
        )


def test_grouped_route_validation_rejects_ineligible_plans() -> None:
    # Explicit paged_grouped without request_ids in invocation metadata.
    caps_explicit = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=8,
        max_page_table_width=16,
        topk=64,
        route="paged_grouped",
    )
    with pytest.raises(ValueError, match="requires request_ids"):
        dsa_indexer.plan(
            caps_explicit,
            invocation=dsa_indexer.invocation_from_tensors(
                caps_explicit, **_cpu_fp8_inputs(with_request_ids=False)
            ),
        )

    # Explicit non-grouped route combined with request_ids.
    for non_grouped in (INDEXER_PAGED_ROUTE_FUSED, INDEXER_PAGED_ROUTE_TILED):
        caps_bad_route = dsa_indexer.Caps(
            device="cpu",
            num_q_heads=4,
            max_q_rows=8,
            max_page_table_width=16,
            topk=64,
            route=non_grouped,
        )
        with pytest.raises(ValueError, match="unsupported on route"):
            dsa_indexer.plan(
                caps_bad_route,
                invocation=dsa_indexer.invocation_from_tensors(
                    caps_bad_route, **_cpu_fp8_inputs(with_request_ids=True)
                ),
            )

    # Prefill mode rejects paged_grouped and request_ids.
    with pytest.raises(ValueError, match="decode-only"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=4,
            max_q_rows=8,
            max_page_table_width=16,
            topk=64,
            mode="prefill",
            route="paged_grouped",
        )
    caps_prefill = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=8,
        max_page_table_width=16,
        topk=64,
        mode="prefill",
    )
    with pytest.raises(ValueError, match="decode-only"):
        dsa_indexer.plan(
            caps_prefill,
            invocation=dsa_indexer.invocation_from_tensors(
                caps_prefill, **_cpu_fp8_inputs(with_request_ids=True)
            ),
        )

    # Physical-slot output, head count > 14, topk > 2048, and MSA score_mode.
    with pytest.raises(ValueError, match="logical"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=4,
            max_q_rows=8,
            max_page_table_width=16,
            topk=64,
            output_index_space="physical",
            route="paged_grouped",
        )
    with pytest.raises(ValueError, match="num_q_heads"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=16,
            max_q_rows=8,
            max_page_table_width=16,
            topk=64,
            route="paged_grouped",
        )
    with pytest.raises(ValueError, match="topk"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=4,
            max_q_rows=8,
            max_page_table_width=16,
            topk=4096,
            route="paged_grouped",
        )
    with pytest.raises(ValueError, match="MXFP4 route"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=4,
            max_q_rows=8,
            max_page_table_width=16,
            topk=512,
            cache_format="mxfp4",
            route="paged_grouped",
        )

    # Auto route with ineligible physical output + request_ids fails closed.
    caps_phys = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=8,
        max_page_table_width=16,
        topk=64,
        output_index_space="physical",
    )
    with pytest.raises(ValueError, match="logical"):
        dsa_indexer.plan(
            caps_phys,
            invocation=dsa_indexer.invocation_from_tensors(
                caps_phys, **_cpu_fp8_inputs(with_request_ids=True)
            ),
        )

    # Misaligned K-cache row stride fails closed.
    assert not supports_fp8_grouped_decode(
        num_heads=4,
        head_dim=128,
        page_size=64,
        topk=512,
        has_request_ids=True,
        k_cache_row_stride=_PAGE_BYTES + 4,
    )
    caps_auto = dsa_indexer.Caps(
        device="cpu", num_q_heads=4, max_q_rows=8, max_page_table_width=16, topk=64
    )
    bad_inputs = _cpu_fp8_inputs(with_request_ids=True)
    bad_inputs["request_ids"] = bad_inputs["request_ids"].to(torch.int64)
    with pytest.raises(ValueError, match="int32"):
        dsa_indexer.plan(
            caps_auto,
            invocation=dsa_indexer.invocation_from_tensors(caps_auto, **bad_inputs),
        )
    bad_rows = _cpu_fp8_inputs(with_request_ids=True)
    bad_rows["request_ids"] = torch.zeros((4,), dtype=torch.int32)
    with pytest.raises(ValueError, match="must match q_fp8"):
        dsa_indexer.plan(
            caps_auto,
            invocation=dsa_indexer.invocation_from_tensors(caps_auto, **bad_rows),
        )


def test_grouped_invocation_cache_key_ignores_pool_size_and_tracks_request_ids() -> (
    None
):
    caps = dsa_indexer.Caps(
        device="cpu", num_q_heads=4, max_q_rows=8, max_page_table_width=16, topk=64
    )
    grouped_a = _cpu_fp8_inputs(with_request_ids=True)
    inv_a = dsa_indexer.invocation_from_tensors(caps, **grouped_a)
    grouped_b = dict(grouped_a)
    grouped_b["index_k_cache"] = torch.empty((128, _PAGE_BYTES), dtype=torch.uint8)
    inv_b = dsa_indexer.invocation_from_tensors(caps, **grouped_b)
    assert inv_a == inv_b

    ungrouped = _cpu_fp8_inputs(with_request_ids=False)
    inv_ungrouped = dsa_indexer.invocation_from_tensors(caps, **ungrouped)
    assert inv_a != inv_ungrouped
    assert inv_a["operands"]["request_ids"] is not None
    assert "request_ids" not in inv_ungrouped["operands"]


# ---------------------------------------------------------------------------
# GPU parity, edge-case, PreparationSession, and CUDA-graph replay tests
# ---------------------------------------------------------------------------


def _make_fp8_problem(
    *,
    request_ids: list[int],
    seqlens: list[int],
    num_requests: int,
    num_heads: int,
    width_pages: int,
    device: torch.device,
    seed: int = 0,
    zero_scores: bool = False,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    q_rows = len(request_ids)
    total_pages = max(1, num_requests * width_pages + 4)

    if zero_scores:
        q_fp8 = torch.zeros(
            (q_rows, num_heads, _HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
        )
        weights = torch.zeros((q_rows, num_heads), dtype=torch.float32, device=device)
    else:
        q_f32 = torch.randn(
            (q_rows, num_heads, _HEAD_DIM),
            generator=gen,
            device=device,
            dtype=torch.float32,
        )
        q_fp8 = q_f32.to(torch.float8_e4m3fn)
        weights = (
            torch.rand((q_rows, num_heads), generator=gen, device=device) * 0.5 + 0.1
        ).to(torch.float32)

    k_raw = torch.randn(
        (total_pages * _PAGE_SIZE, _HEAD_DIM),
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    index_k_cache = pack_index_k_cache_reference(k_raw, page_size=_PAGE_SIZE)

    perm = torch.randperm(total_pages, generator=gen, device=device, dtype=torch.int32)
    page_table = perm[: num_requests * width_pages].view(num_requests, width_pages)
    if not page_table.is_contiguous():
        page_table = page_table.contiguous()

    return {
        "q_fp8": q_fp8,
        "weights": weights,
        "index_k_cache": index_k_cache,
        "page_table": page_table,
        "request_ids": torch.tensor(request_ids, dtype=torch.int32, device=device),
        "seqlens": torch.tensor(seqlens, dtype=torch.int32, device=device),
    }


def _assert_grouped_matches_reference(
    *,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_ids: torch.Tensor,
    seqlens: torch.Tensor,
    out_indices: torch.Tensor,
    out_scores: torch.Tensor | None,
    topk: int,
    active_width: int | None = None,
) -> None:
    num_requests = int(page_table.shape[0])
    width_tokens = int(page_table.shape[1]) * _PAGE_SIZE
    eff_bound = (
        width_tokens
        if active_width is None
        else min(width_tokens, max(0, active_width))
    )

    req_list = request_ids.cpu().tolist()
    seq_list = seqlens.cpu().tolist()
    got_idx = out_indices.cpu()
    got_sc = None if out_scores is None else out_scores.cpu()

    live_rows = [r for r, rid in enumerate(req_list) if 0 <= rid < num_requests]
    for r, rid in enumerate(req_list):
        if rid < 0 or rid >= num_requests:
            assert torch.all(got_idx[r] == -1), (
                f"row {r} padding indices: {got_idx[r][:8]}"
            )
            if got_sc is not None:
                assert torch.all(got_sc[r] == float("-inf")), f"row {r} padding scores"

    if not live_rows:
        return

    live_t = torch.tensor(live_rows, dtype=torch.long, device=q_fp8.device)
    live_rids = torch.tensor(
        [req_list[r] for r in live_rows], dtype=torch.int32, device=q_fp8.device
    )
    live_lens = torch.tensor(
        [min(max(seq_list[r], 0), eff_bound) for r in live_rows],
        dtype=torch.int32,
        device=q_fp8.device,
    )
    ref_logits = paged_decode_logits_reference(
        q_fp8=q_fp8.index_select(0, live_t),
        weights=weights.index_select(0, live_t),
        index_k_cache=index_k_cache,
        real_page_table=page_table,
        query_row_to_batch=live_rids,
        seqlens_per_query=live_lens,
        page_size=_PAGE_SIZE,
    ).cpu()

    for pos_in_live, r in enumerate(live_rows):
        sl = min(max(seq_list[r], 0), eff_bound)
        row_idx = got_idx[r]
        if sl == 0:
            assert torch.all(row_idx == -1), f"row {r} expected all -1 for sl=0"
            if got_sc is not None:
                assert torch.all(got_sc[r] == float("-inf"))
            continue

        expected_valid = min(sl, topk)
        valid_mask = row_idx >= 0
        assert int(valid_mask.sum().item()) == expected_valid, (
            f"row {r} (sl={sl}, topk={topk}): expected {expected_valid} valid indices, "
            f"got {int(valid_mask.sum().item())}"
        )
        valid_idx = row_idx[valid_mask]
        assert int(valid_idx.min().item()) >= 0
        assert int(valid_idx.max().item()) < sl
        assert int(torch.unique(valid_idx).numel()) == expected_valid, (
            f"row {r}: duplicate indices returned"
        )
        if expected_valid < topk and got_sc is not None:
            assert torch.all(got_sc[r][~valid_mask] == float("-inf"))

        ref_row = ref_logits[pos_in_live, :sl]
        ref_topk_vals, _ = torch.topk(ref_row, expected_valid)
        got_ref_vals = ref_row[valid_idx.to(torch.long)]
        got_ref_sorted, _ = torch.sort(got_ref_vals, descending=True)
        # Verify exact 1.0000 recall: sorted scores of selected indices match reference top-k.
        torch.testing.assert_close(got_ref_sorted, ref_topk_vals, rtol=1e-3, atol=1e-3)
        if got_sc is not None:
            torch.testing.assert_close(
                got_sc[r][valid_mask], got_ref_vals, rtol=1e-3, atol=1e-3
            )


@pytest.mark.parametrize(
    ("num_requests", "queries_per_req", "num_heads", "width_pages", "topk"),
    [
        # Short context (< topk, triggers no-trim + padding)
        (2, 4, 4, 4, 512),
        # Exact kv_len == topk boundary
        (2, 3, 4, 8, 512),
        # Medium context (splits > 1, trim + merge kernel)
        (2, 4, 4, 128, 2048),
        # >8 queries per group (exercises q_hi_local arm) and num_heads > 4 (SMEM weights)
        (2, 12, 8, 128, 1024),
        # >16 queries sharing one request_id (splits into multiple 16-query tiles)
        (1, 20, 4, 96, 512),
        # High concurrency (many groups -> splits == 1, direct write & multi-wave persistent loop)
        (32, 2, 4, 32, 512),
    ],
)
def test_fp8_grouped_decode_gpu_parity_matrix(
    num_requests: int,
    queries_per_req: int,
    num_heads: int,
    width_pages: int,
    topk: int,
) -> None:
    device = torch.device(require_b12x().type, torch.cuda.current_device())
    request_ids = [req for req in range(num_requests) for _ in range(queries_per_req)]
    max_tokens = width_pages * _PAGE_SIZE
    seqlens = [
        max(1, max_tokens - (i * 37) % max(1, max_tokens // 3))
        for i in range(len(request_ids))
    ]
    prob = _make_fp8_problem(
        request_ids=request_ids,
        seqlens=seqlens,
        num_requests=num_requests,
        num_heads=num_heads,
        width_pages=width_pages,
        device=device,
        seed=100 + num_requests * 13 + queries_per_req,
    )
    q_rows = len(request_ids)
    out_i = torch.full((q_rows, topk), -999, dtype=torch.int32, device=device)
    out_s = torch.full((q_rows, topk), float("nan"), dtype=torch.float32, device=device)
    run_fp8_grouped_decode(
        q_bytes=prob["q_fp8"].view(torch.uint8),
        weights=prob["weights"],
        index_k_cache=prob["index_k_cache"],
        page_table=prob["page_table"],
        request_ids=prob["request_ids"],
        seqlens=prob["seqlens"],
        active_width=None,
        topk=topk,
        out_indices=out_i,
        out_scores=out_s,
    )
    _assert_grouped_matches_reference(
        q_fp8=prob["q_fp8"],
        weights=prob["weights"],
        index_k_cache=prob["index_k_cache"],
        page_table=prob["page_table"],
        request_ids=prob["request_ids"],
        seqlens=prob["seqlens"],
        out_indices=out_i,
        out_scores=out_s,
        topk=topk,
    )


def test_fp8_grouped_decode_edge_cases_interleaved_zero_len_padding_and_ties() -> None:
    device = torch.device(require_b12x().type, torch.cuda.current_device())

    # 1. Interleaved out-of-order request_ids + -1 padding + out-of-range id + kv_len == 0.
    request_ids = [2, 0, 2, -1, 0, 99, 1, 2, -1, 1]
    seqlens = [6000, 0, 4200, 3000, 512, 1000, 0, 300, 128, 7000]
    topk = 1024
    prob = _make_fp8_problem(
        request_ids=request_ids,
        seqlens=seqlens,
        num_requests=3,
        num_heads=4,
        width_pages=128,
        device=device,
        seed=2026,
    )
    out_i = torch.full((len(request_ids), topk), -999, dtype=torch.int32, device=device)
    out_s = torch.full(
        (len(request_ids), topk), float("nan"), dtype=torch.float32, device=device
    )
    run_fp8_grouped_decode(
        q_bytes=prob["q_fp8"].view(torch.uint8),
        weights=prob["weights"],
        index_k_cache=prob["index_k_cache"],
        page_table=prob["page_table"],
        request_ids=prob["request_ids"],
        seqlens=prob["seqlens"],
        active_width=None,
        topk=topk,
        out_indices=out_i,
        out_scores=out_s,
    )
    _assert_grouped_matches_reference(
        q_fp8=prob["q_fp8"],
        weights=prob["weights"],
        index_k_cache=prob["index_k_cache"],
        page_table=prob["page_table"],
        request_ids=prob["request_ids"],
        seqlens=prob["seqlens"],
        out_indices=out_i,
        out_scores=out_s,
        topk=topk,
    )

    # 2. Dynamic active_width clamp (strictly smaller than seqlens) and active_width == 0.
    for aw_val in (1500, 0):
        aw = torch.tensor([aw_val], dtype=torch.int32, device=device)
        out_i.fill_(-999)
        out_s.fill_(float("nan"))
        run_fp8_grouped_decode(
            q_bytes=prob["q_fp8"].view(torch.uint8),
            weights=prob["weights"],
            index_k_cache=prob["index_k_cache"],
            page_table=prob["page_table"],
            request_ids=prob["request_ids"],
            seqlens=prob["seqlens"],
            active_width=aw,
            topk=topk,
            out_indices=out_i,
            out_scores=out_s,
        )
        _assert_grouped_matches_reference(
            q_fp8=prob["q_fp8"],
            weights=prob["weights"],
            index_k_cache=prob["index_k_cache"],
            page_table=prob["page_table"],
            request_ids=prob["request_ids"],
            seqlens=prob["seqlens"],
            out_indices=out_i,
            out_scores=out_s,
            topk=topk,
            active_width=aw_val,
        )

    # 3. All -1 padding rows overwrite sentinel values cleanly.
    all_pad = _make_fp8_problem(
        request_ids=[-1, -1, -1, -1],
        seqlens=[512, 512, 512, 512],
        num_requests=2,
        num_heads=4,
        width_pages=16,
        device=device,
        seed=77,
    )
    pad_i = torch.full((4, 256), -999, dtype=torch.int32, device=device)
    pad_s = torch.full((4, 256), float("nan"), dtype=torch.float32, device=device)
    run_fp8_grouped_decode(
        q_bytes=all_pad["q_fp8"].view(torch.uint8),
        weights=all_pad["weights"],
        index_k_cache=all_pad["index_k_cache"],
        page_table=all_pad["page_table"],
        request_ids=all_pad["request_ids"],
        seqlens=all_pad["seqlens"],
        active_width=None,
        topk=256,
        out_indices=pad_i,
        out_scores=pad_s,
    )
    assert torch.all(pad_i == -1)
    assert torch.all(pad_s == float("-inf"))

    # 4. All-zero score tie fallback (exceeds _MERGE_SMEM_CAP=3072 across splits > 1).
    tie_prob = _make_fp8_problem(
        request_ids=[0, 0, 0, 0],
        seqlens=[16384, 16384, 16384, 16384],
        num_requests=1,
        num_heads=4,
        width_pages=256,
        device=device,
        seed=88,
        zero_scores=True,
    )
    tie_i = torch.full((4, 2048), -999, dtype=torch.int32, device=device)
    tie_s = torch.full((4, 2048), float("nan"), dtype=torch.float32, device=device)
    run_fp8_grouped_decode(
        q_bytes=tie_prob["q_fp8"].view(torch.uint8),
        weights=tie_prob["weights"],
        index_k_cache=tie_prob["index_k_cache"],
        page_table=tie_prob["page_table"],
        request_ids=tie_prob["request_ids"],
        seqlens=tie_prob["seqlens"],
        active_width=None,
        topk=2048,
        out_indices=tie_i,
        out_scores=tie_s,
    )
    for r in range(4):
        row = tie_i[r].cpu()
        assert int(row.min().item()) >= 0
        assert int(row.max().item()) < 16384
        assert int(torch.unique(row).numel()) == 2048
        assert torch.all(tie_s[r].cpu() == 0.0)


def test_fp8_grouped_decode_matches_stock_index_topk_fp8() -> None:
    device = torch.device(require_b12x().type, torch.cuda.current_device())
    num_requests, queries_per_req, num_heads, width_pages, topk = 4, 4, 4, 128, 2048
    request_ids = [req for req in range(num_requests) for _ in range(queries_per_req)]
    q_rows = len(request_ids)
    seqlens = [width_pages * _PAGE_SIZE - 13 * i for i in range(q_rows)]
    prob = _make_fp8_problem(
        request_ids=request_ids,
        seqlens=seqlens,
        num_requests=num_requests,
        num_heads=num_heads,
        width_pages=width_pages,
        device=device,
        seed=31415,
    )
    expanded_pt = (
        prob["page_table"]
        .index_select(0, prob["request_ids"].to(torch.long))
        .contiguous()
    )

    # Stock ungrouped plan (request_ids=None) vs grouped plan (request_ids=...).
    stock_scratch_plan = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device=device,
            num_q_heads=num_heads,
            max_q_rows=q_rows,
            max_page_table_width=width_pages,
            topk=topk,
            mode="decode",
        )
    )
    assert stock_scratch_plan.layout.route != INDEXER_PAGED_ROUTE_GROUPED
    stock_storage = torch.empty(
        stock_scratch_plan.scratch_specs()[0].shape, dtype=torch.uint8, device=device
    )
    stock_binding = stock_scratch_plan.bind(
        scratch=stock_storage,
        real_page_table=expanded_pt,
        cache_seqlens_int32=prob["seqlens"],
    )
    stock_i = torch.empty((q_rows, topk), dtype=torch.int32, device=device)
    stock_s = torch.empty((q_rows, topk), dtype=torch.float32, device=device)
    index_topk_fp8(
        q_fp8=prob["q_fp8"],
        weights=prob["weights"],
        index_k_cache=prob["index_k_cache"],
        binding=stock_binding,
        topk=topk,
        expected_num_q_heads=num_heads,
        out_indices=stock_i,
        out_scores=stock_s,
    )

    grouped_scratch_plan = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device=device,
            num_q_heads=num_heads,
            max_q_rows=q_rows,
            max_page_table_width=width_pages,
            topk=topk,
            mode="decode",
            has_request_ids=True,
        )
    )
    assert grouped_scratch_plan.layout.route == INDEXER_PAGED_ROUTE_GROUPED
    grouped_storage = torch.empty(
        grouped_scratch_plan.scratch_specs()[0].shape, dtype=torch.uint8, device=device
    )
    grouped_binding = grouped_scratch_plan.bind(
        scratch=grouped_storage,
        real_page_table=prob["page_table"],
        cache_seqlens_int32=prob["seqlens"],
        request_ids=prob["request_ids"],
    )
    grouped_i = torch.empty((q_rows, topk), dtype=torch.int32, device=device)
    grouped_s = torch.empty((q_rows, topk), dtype=torch.float32, device=device)
    index_topk_fp8(
        q_fp8=prob["q_fp8"],
        weights=prob["weights"],
        index_k_cache=prob["index_k_cache"],
        binding=grouped_binding,
        topk=topk,
        expected_num_q_heads=num_heads,
        out_indices=grouped_i,
        out_scores=grouped_s,
    )

    for r in range(q_rows):
        s_sorted, _ = torch.sort(stock_s[r], descending=True)
        g_sorted, _ = torch.sort(grouped_s[r], descending=True)
        torch.testing.assert_close(g_sorted, s_sorted, rtol=1e-3, atol=1e-3)
        assert int(torch.unique(grouped_i[r]).numel()) == topk


@pytest.mark.parametrize("route", ["auto", "paged_grouped"])
def test_preparation_session_and_cuda_graph_dynamic_replay(route: str) -> None:
    device = torch.device(require_b12x().type, torch.cuda.current_device())
    max_requests = 4
    queries_per_req = 8
    max_q_rows = max_requests * queries_per_req
    num_heads = 4
    width_pages = 128
    topk = 2048

    prob_b4 = _make_fp8_problem(
        request_ids=[r for r in range(max_requests) for _ in range(queries_per_req)],
        seqlens=[width_pages * _PAGE_SIZE - 25 * i for i in range(max_q_rows)],
        num_requests=max_requests,
        num_heads=num_heads,
        width_pages=width_pages,
        device=device,
        seed=404,
    )
    active_width = torch.tensor(
        [width_pages * _PAGE_SIZE], dtype=torch.int32, device=device
    )
    out_indices = torch.full((max_q_rows, topk), -999, dtype=torch.int32, device=device)
    out_scores = torch.full(
        (max_q_rows, topk), float("nan"), dtype=torch.float32, device=device
    )

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=num_heads,
        max_q_rows=max_q_rows,
        max_page_table_width=width_pages,
        topk=topk,
        mode="decode",
        route=route,
    )
    invocation = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=prob_b4["q_fp8"],
        query_weights=prob_b4["weights"],
        index_k_cache=prob_b4["index_k_cache"],
        page_table=prob_b4["page_table"],
        cache_lengths=prob_b4["seqlens"],
        active_width=active_width,
        output_indices=out_indices,
        output_scores=out_scores,
        request_ids=prob_b4["request_ids"],
    )
    plan = dsa_indexer.plan(caps, invocation=invocation)

    def _make_call(state):
        prep_scratch = torch.empty(
            state.layout.scratch_specs()[0].shape, dtype=torch.uint8, device=device
        )
        prep_runtime = state.bind(
            scratch=prep_scratch,
            real_page_table=prob_b4["page_table"],
            cache_seqlens_int32=prob_b4["seqlens"],
            active_width=active_width,
            expected_num_q_heads=num_heads,
            shared_page_table=False,
            output_physical_slots=False,
            request_ids=prob_b4["request_ids"],
        )
        return PreparedCall(
            run=lambda: state.run(
                prep_runtime,
                q_fp8=prob_b4["q_fp8"],
                query_weights=prob_b4["weights"],
                index_k_cache=prob_b4["index_k_cache"],
                output_indices=out_indices,
                output_scores=out_scores,
            ),
        )

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (plan.request(name=f"fp8_grouped_{route}", prepare_call=_make_call),)
        )
        assert plan.prepared is not None
        prepared_state = require_prepared(plan, "attention.dsa_indexer", device)
        assert prepared_state.layout.layout.route == INDEXER_PAGED_ROUTE_GROUPED
        assert set(prepared_state.launchers) == {
            "grouped_build",
            "grouped_score",
            "grouped_merge",
        }

        specs = dsa_indexer.scratch_specs(plan, device=device)
        scratch = torch.empty(specs[0].shape, dtype=torch.uint8, device=device)

        # Bind contract validation on prepared grouped plan.
        with pytest.raises(ValueError, match="request_ids presence"):
            dsa_indexer.bind(
                plan,
                scratch=scratch,
                q_fp8=prob_b4["q_fp8"],
                query_weights=prob_b4["weights"],
                index_k_cache=prob_b4["index_k_cache"],
                page_table=prob_b4["page_table"],
                cache_lengths=prob_b4["seqlens"],
                active_width=active_width,
                output_indices=out_indices,
                output_scores=out_scores,
            )
        with pytest.raises(ValueError, match="query_start_loc"):
            dsa_indexer.bind(
                plan,
                scratch=scratch,
                q_fp8=prob_b4["q_fp8"],
                query_weights=prob_b4["weights"],
                index_k_cache=prob_b4["index_k_cache"],
                page_table=prob_b4["page_table"],
                cache_lengths=prob_b4["seqlens"],
                active_width=active_width,
                output_indices=out_indices,
                output_scores=out_scores,
                request_ids=prob_b4["request_ids"],
                query_start_loc=torch.zeros(
                    (max_requests + 1,), dtype=torch.int32, device=device
                ),
            )

        binding = dsa_indexer.bind(
            plan,
            scratch=scratch,
            q_fp8=prob_b4["q_fp8"],
            query_weights=prob_b4["weights"],
            index_k_cache=prob_b4["index_k_cache"],
            page_table=prob_b4["page_table"],
            cache_lengths=prob_b4["seqlens"],
            active_width=active_width,
            output_indices=out_indices,
            output_scores=out_scores,
            request_ids=prob_b4["request_ids"],
        )

        # Prepared replay must never consult the compiler cache.
        with kernel_resolution_guard("frozen"):
            dsa_indexer.run(binding)
        torch.cuda.synchronize(device)
        _assert_grouped_matches_reference(
            q_fp8=prob_b4["q_fp8"],
            weights=prob_b4["weights"],
            index_k_cache=prob_b4["index_k_cache"],
            page_table=prob_b4["page_table"],
            request_ids=prob_b4["request_ids"],
            seqlens=prob_b4["seqlens"],
            out_indices=out_indices,
            out_scores=out_scores,
            topk=topk,
        )

        # Also verify binding with output_scores=None and smaller live q_rows < max_q_rows.
        sub_rows = 6
        sub_indices = torch.full(
            (sub_rows, topk), -999, dtype=torch.int32, device=device
        )
        sub_binding = dsa_indexer.bind(
            plan,
            scratch=scratch,
            q_fp8=prob_b4["q_fp8"][:sub_rows].contiguous(),
            query_weights=prob_b4["weights"][:sub_rows].contiguous(),
            index_k_cache=prob_b4["index_k_cache"],
            page_table=prob_b4["page_table"],
            cache_lengths=prob_b4["seqlens"][:sub_rows].contiguous(),
            active_width=active_width,
            output_indices=sub_indices,
            output_scores=None,
            request_ids=prob_b4["request_ids"][:sub_rows].contiguous(),
        )
        with kernel_resolution_guard("frozen"):
            dsa_indexer.run(sub_binding)
        torch.cuda.synchronize(device)
        _assert_grouped_matches_reference(
            q_fp8=prob_b4["q_fp8"][:sub_rows],
            weights=prob_b4["weights"][:sub_rows],
            index_k_cache=prob_b4["index_k_cache"],
            page_table=prob_b4["page_table"],
            request_ids=prob_b4["request_ids"][:sub_rows],
            seqlens=prob_b4["seqlens"][:sub_rows],
            out_indices=sub_indices,
            out_scores=None,
            topk=topk,
        )

        # Capture CUDA graph at B=4 (32 rows), replay dynamically with B=1 (8 active + 24 padded)
        # and with all-padded rows, prefilling outputs with sentinels before every replay.
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph), kernel_resolution_guard("frozen"):
                dsa_indexer.run(binding)

            # Replay 1: B=1 active request (request 2, 8 tokens) + 24 padding rows (-1).
            prob_b1 = _make_fp8_problem(
                request_ids=[2] * 8 + [-1] * (max_q_rows - 8),
                seqlens=[5000 - 17 * i for i in range(8)] + [0] * (max_q_rows - 8),
                num_requests=max_requests,
                num_heads=num_heads,
                width_pages=width_pages,
                device=device,
                seed=909,
            )
            prob_b4["q_fp8"].copy_(prob_b1["q_fp8"])
            prob_b4["weights"].copy_(prob_b1["weights"])
            prob_b4["index_k_cache"].copy_(prob_b1["index_k_cache"])
            prob_b4["page_table"].copy_(prob_b1["page_table"])
            prob_b4["request_ids"].copy_(prob_b1["request_ids"])
            prob_b4["seqlens"].copy_(prob_b1["seqlens"])
            active_width.fill_(6400)
            out_indices.fill_(-999)
            out_scores.fill_(float("nan"))

            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.any(out_indices == -999)
            assert not torch.any(torch.isnan(out_scores))
            _assert_grouped_matches_reference(
                q_fp8=prob_b4["q_fp8"],
                weights=prob_b4["weights"],
                index_k_cache=prob_b4["index_k_cache"],
                page_table=prob_b4["page_table"],
                request_ids=prob_b4["request_ids"],
                seqlens=prob_b4["seqlens"],
                out_indices=out_indices,
                out_scores=out_scores,
                topk=topk,
                active_width=6400,
            )

            # Replay 2: all rows padded (-1).
            prob_b4["request_ids"].fill_(-1)
            out_indices.fill_(-999)
            out_scores.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.all(out_indices == -1)
            assert torch.all(out_scores == float("-inf"))
        finally:
            graph.reset()


def test_fp8_grouped_decode_max_heads_h14_topk2048_cuda_graph_parity() -> None:
    """Verify upper SMEM bound (H=14, topk=2048, carry_slots=16) under CUDA-graph replay."""
    device = torch.device(require_b12x().type, torch.cuda.current_device())
    num_heads = 14
    topk = 2048
    max_requests = 2
    queries_per_req = 8
    max_q_rows = max_requests * queries_per_req
    width_pages = 128

    prob_full = _make_fp8_problem(
        request_ids=[r for r in range(max_requests) for _ in range(queries_per_req)],
        seqlens=[width_pages * _PAGE_SIZE - 19 * i for i in range(max_q_rows)],
        num_requests=max_requests,
        num_heads=num_heads,
        width_pages=width_pages,
        device=device,
        seed=1414,
    )
    active_width = torch.tensor(
        [width_pages * _PAGE_SIZE], dtype=torch.int32, device=device
    )
    out_indices = torch.full((max_q_rows, topk), -999, dtype=torch.int32, device=device)
    out_scores = torch.full(
        (max_q_rows, topk), float("nan"), dtype=torch.float32, device=device
    )

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=num_heads,
        max_q_rows=max_q_rows,
        max_page_table_width=width_pages,
        topk=topk,
        mode="decode",
        route="paged_grouped",
    )
    invocation = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=prob_full["q_fp8"],
        query_weights=prob_full["weights"],
        index_k_cache=prob_full["index_k_cache"],
        page_table=prob_full["page_table"],
        cache_lengths=prob_full["seqlens"],
        active_width=active_width,
        output_indices=out_indices,
        output_scores=out_scores,
        request_ids=prob_full["request_ids"],
    )
    plan = dsa_indexer.plan(caps, invocation=invocation)

    def _make_call(state):
        prep_scratch = torch.empty(
            state.layout.scratch_specs()[0].shape, dtype=torch.uint8, device=device
        )
        prep_runtime = state.bind(
            scratch=prep_scratch,
            real_page_table=prob_full["page_table"],
            cache_seqlens_int32=prob_full["seqlens"],
            active_width=active_width,
            expected_num_q_heads=num_heads,
            shared_page_table=False,
            output_physical_slots=False,
            request_ids=prob_full["request_ids"],
        )
        return PreparedCall(
            run=lambda: state.run(
                prep_runtime,
                q_fp8=prob_full["q_fp8"],
                query_weights=prob_full["weights"],
                index_k_cache=prob_full["index_k_cache"],
                output_indices=out_indices,
                output_scores=out_scores,
            ),
        )

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (plan.request(name="fp8_grouped_h14", prepare_call=_make_call),)
        )
        specs = dsa_indexer.scratch_specs(plan, device=device)
        scratch = torch.empty(specs[0].shape, dtype=torch.uint8, device=device)
        binding = dsa_indexer.bind(
            plan,
            scratch=scratch,
            q_fp8=prob_full["q_fp8"],
            query_weights=prob_full["weights"],
            index_k_cache=prob_full["index_k_cache"],
            page_table=prob_full["page_table"],
            cache_lengths=prob_full["seqlens"],
            active_width=active_width,
            output_indices=out_indices,
            output_scores=out_scores,
            request_ids=prob_full["request_ids"],
        )

        # Warmup and capture CUDA graph at B=2 (16 live rows).
        with kernel_resolution_guard("frozen"):
            dsa_indexer.run(binding)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph), kernel_resolution_guard("frozen"):
                dsa_indexer.run(binding)

            # Replay 1: B=2 full batch with sentinel prefill.
            out_indices.fill_(-999)
            out_scores.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.any(out_indices == -999)
            assert not torch.any(torch.isnan(out_scores))
            _assert_grouped_matches_reference(
                q_fp8=prob_full["q_fp8"],
                weights=prob_full["weights"],
                index_k_cache=prob_full["index_k_cache"],
                page_table=prob_full["page_table"],
                request_ids=prob_full["request_ids"],
                seqlens=prob_full["seqlens"],
                out_indices=out_indices,
                out_scores=out_scores,
                topk=topk,
            )

            # Replay 2: shrink live batch to B=1 (8 live rows + 8 padded rows).
            rids_b1 = [0] * queries_per_req + [-1] * queries_per_req
            sl_b1 = [4096 - 17 * i for i in range(queries_per_req)] + [
                0
            ] * queries_per_req
            prob_full["request_ids"].copy_(
                torch.tensor(rids_b1, dtype=torch.int32, device=device)
            )
            prob_full["seqlens"].copy_(
                torch.tensor(sl_b1, dtype=torch.int32, device=device)
            )
            out_indices.fill_(-999)
            out_scores.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.any(out_indices == -999)
            assert not torch.any(torch.isnan(out_scores))
            _assert_grouped_matches_reference(
                q_fp8=prob_full["q_fp8"],
                weights=prob_full["weights"],
                index_k_cache=prob_full["index_k_cache"],
                page_table=prob_full["page_table"],
                request_ids=prob_full["request_ids"],
                seqlens=prob_full["seqlens"],
                out_indices=out_indices,
                out_scores=out_scores,
                topk=topk,
            )
        finally:
            graph.reset()


def test_grouped_helper_bounds_and_cta_sizing() -> None:
    assert fp8_grouped_decode_carry_slots(1) == 1
    assert fp8_grouped_decode_carry_slots(16) == 16
    assert fp8_grouped_decode_carry_slots(128) == 16
    assert (
        fp8_grouped_decode_num_ctas(max_q_rows=1, device="cpu", available_sms=48) == 24
    )
    assert (
        fp8_grouped_decode_num_ctas(max_q_rows=4, device="cpu", available_sms=48) == 48
    )
