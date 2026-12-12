# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM120 tests for 4-warp QK^T parallelization in _SelectedPositionPagedForwardKernel."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from b12x.attention.paged._selected_forward_config import SELECTION_WIDTH
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x


def test_selected_forward_qk_n_warps_gated_on_fp8_kv():
    """4-warp QK^T and shared KV SMEM gating across FP8, BF16, and NVFP4."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x.attention.paged._selected_forward import (
        _SelectedPositionPagedForwardKernel,
    )

    common = dict(
        q_heads=12,
        kv_heads=1,
        direct_output=True,
        return_lse=False,
        page_size=64,
        key_strides=(64 * 256, 256, 256),
        value_strides=(64 * 256, 256, 256),
    )
    nvfp4_strides = dict(
        key_scale_strides=(64 * 16, 16, 16),
        value_scale_strides=(64 * 16, 16, 16),
    )
    for kvw, exp_qkn, exp_share in ((1, 1, False), (2, 4, True), (4, 4, True)):
        k_fp8 = _SelectedPositionPagedForwardKernel(
            kv_is_fp8=True, kv_warps=kvw, **common
        )
        assert (k_fp8.qk_n_warps, k_fp8.share_kv_smem) == (exp_qkn, exp_share)
    for kvw, exp_qkn, exp_share in ((1, 1, False), (2, 4, False), (4, 4, True)):
        k_fp4 = _SelectedPositionPagedForwardKernel(
            kv_is_fp8=False, kv_is_nvfp4=True, kv_warps=kvw, **common, **nvfp4_strides
        )
        assert (k_fp4.qk_n_warps, k_fp4.share_kv_smem) == (exp_qkn, exp_share)
    for kvw, exp_qkn, exp_share in ((1, 1, False), (2, 1, False), (4, 4, True)):
        k_bf16 = _SelectedPositionPagedForwardKernel(
            kv_is_fp8=False, kv_warps=kvw, **common
        )
        assert (k_bf16.qk_n_warps, k_bf16.share_kv_smem) == (exp_qkn, exp_share)


def _reference_selected_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    softmax_scale: float,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact float32 reference for selected-position paged GQA."""
    rows, q_heads, head_dim = q.shape
    _, page_size, kv_heads, _ = k_cache.shape
    heads_per_kv = q_heads // kv_heads
    k_scale = float(k_descale[0].item()) if k_descale is not None else 1.0
    v_scale = float(v_descale[0].item()) if v_descale is not None else 1.0
    ref_out = torch.zeros_like(q, dtype=torch.float32)
    ref_lse = torch.full(
        (rows, q_heads), float("-inf"), device=q.device, dtype=torch.float32
    )
    for r in range(rows):
        req_id = int(request_ids[r].item())
        if req_id < 0 or req_id >= block_table.shape[0]:
            continue
        q_pos = int(query_positions[r].item())
        sel = selected_positions[r]
        valid_pos = sel[(sel >= 0) & (sel <= q_pos)].long()
        if valid_pos.numel() == 0:
            continue
        pages = block_table[req_id, valid_pos // page_size].long()
        offsets = valid_pos % page_size
        for kv_h in range(kv_heads):
            k_sel = k_cache[pages, offsets, kv_h].float() * k_scale
            v_sel = v_cache[pages, offsets, kv_h].float() * v_scale
            for local_h in range(heads_per_kv):
                h = kv_h * heads_per_kv + local_h
                logits = (k_sel @ q[r, h].float()) * softmax_scale
                lse = torch.logsumexp(logits, dim=0)
                probs = torch.softmax(logits, dim=0)
                ref_out[r, h] = probs @ v_sel
                ref_lse[r, h] = lse
    return ref_out.bfloat16(), ref_lse


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("q_heads,kv_warps", [(12, 2), (24, 2), (12, 4), (24, 4)])
def test_selected_forward_4warp_qk_direct_and_split_parity(
    q_heads: int, kv_warps: int, kv_dtype: torch.dtype
):
    """FP8 4-warp QK^T and BF16 1-N-warp non-regression path match exact FP32 reference
    and kv_warps=1 across odd/unaligned lengths, empty/all-masked tiles, split+merge,
    and 2x CUDA graph replay.
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    from b12x.attention.paged._selected_forward import (
        launch_selected_paged_gqa_direct,
        launch_sparse_gqa_merge,
        launch_sparse_gqa_split,
    )

    torch.manual_seed(42 + q_heads * 7 + kv_warps)
    rows, kv_heads, head_dim = 9, 1, 256
    page_size = 64
    pages_per_req = (SELECTION_WIDTH + page_size - 1) // page_size
    num_pages = 2 * pages_per_req
    is_fp8 = kv_dtype == torch.float8_e4m3fn

    q = torch.randn(rows, q_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.5
    k_bf16 = (
        torch.randn(
            num_pages,
            page_size,
            kv_heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.5
    )
    v_bf16 = (
        torch.randn(
            num_pages,
            page_size,
            kv_heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.5
    )
    k_cache = k_bf16.to(kv_dtype)
    v_cache = v_bf16.to(kv_dtype)
    k_descale = (
        torch.tensor([0.5], device=device, dtype=torch.float32) if is_fp8 else None
    )
    v_descale = (
        torch.tensor([2.0], device=device, dtype=torch.float32) if is_fp8 else None
    )

    block_table = torch.arange(num_pages, device=device, dtype=torch.int32).view(
        2, pages_per_req
    )
    req_ids = torch.tensor(
        [0, 1, -1, 0, 1, 0, 1, 0, 1], device=device, dtype=torch.int32
    )
    q_pos = torch.tensor(
        [900, 1200, 500, 10, 500, 500, 500, SELECTION_WIDTH, 500],
        device=device,
        dtype=torch.int64,
    )
    sel_pos = torch.full((rows, SELECTION_WIDTH), -1, device=device, dtype=torch.int32)
    # Row 0: 900 valid positions (non-multiple of tile_n)
    sel_pos[0, :900] = torch.arange(900, device=device, dtype=torch.int32)
    # Row 1: tile 0 (0..63) all masked (-1), valid positions start at column 64
    sel_pos[1, 64:1064] = torch.arange(1000, device=device, dtype=torch.int32)
    # Row 2: invalid request_id (-1) -> must output 0.0 and lse = -inf
    # Row 3: 1 valid position
    sel_pos[3, 0] = 7
    # Row 4: 31 valid positions (odd, partial single tile_n=32)
    sel_pos[4, :31] = torch.arange(31, device=device, dtype=torch.int32)
    # Row 5: 33 valid positions (odd, crosses tile_n=32 by 1)
    sel_pos[5, :33] = torch.arange(33, device=device, dtype=torch.int32)
    # Row 6: valid request_id but 0 valid selected positions -> 0.0 and lse = -inf
    # Row 7: full SELECTION_WIDTH valid positions
    sel_pos[7, :SELECTION_WIDTH] = torch.arange(
        SELECTION_WIDTH, device=device, dtype=torch.int32
    )
    # Row 8: active ONLY in N-warp 3 columns (cols 24 and 56), so N-warp 0 sees -inf
    # on every tile and local row_sum == 0.0 at finalize().
    sel_pos[8, 24] = 11
    sel_pos[8, 56] = 19

    scale = 1.0 / math.sqrt(head_dim)
    ref_out, ref_lse = _reference_selected_attention(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=block_table,
        request_ids=req_ids,
        selected_positions=sel_pos,
        query_positions=q_pos,
        softmax_scale=scale,
        k_descale=k_descale,
        v_descale=v_descale,
    )

    out_1w = torch.empty_like(q)
    lse_1w = torch.empty(rows, q_heads, device=device, dtype=torch.float32)
    launch_selected_paged_gqa_direct(
        query=q,
        key_cache=k_cache,
        value_cache=v_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        block_table=block_table,
        request_ids=req_ids,
        selected_positions=sel_pos,
        query_positions=q_pos,
        output=out_1w,
        output_lse=lse_1w,
        softmax_scale=scale,
        kv_warps=1,
    )

    out_4w = torch.empty_like(q)
    lse_4w = torch.empty(rows, q_heads, device=device, dtype=torch.float32)
    launch_selected_paged_gqa_direct(
        query=q,
        key_cache=k_cache,
        value_cache=v_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        block_table=block_table,
        request_ids=req_ids,
        selected_positions=sel_pos,
        query_positions=q_pos,
        output=out_4w,
        output_lse=lse_4w,
        softmax_scale=scale,
        kv_warps=kv_warps,
    )
    torch.cuda.synchronize(device)

    valid_rows = [0, 1, 3, 4, 5, 7, 8]
    torch.testing.assert_close(out_4w, ref_out, rtol=0.02, atol=0.01)
    torch.testing.assert_close(out_4w, out_1w, rtol=0.01, atol=0.008)
    torch.testing.assert_close(
        lse_4w[valid_rows], ref_lse[valid_rows], rtol=1e-3, atol=2e-3
    )
    torch.testing.assert_close(
        lse_4w[valid_rows], lse_1w[valid_rows], rtol=1e-4, atol=1e-3
    )
    for empty_row in (2, 6):
        assert torch.all(out_4w[empty_row] == 0.0)
        assert torch.all(torch.isneginf(lse_4w[empty_row]))

    # Verify split + merge path for kv_warps=2 (used by QSA decode/verify).
    if kv_warps == 2:
        splits = 8
        po = torch.empty(
            rows, splits, q_heads, head_dim, device=device, dtype=torch.float32
        )
        pl = torch.empty(rows, splits, q_heads, device=device, dtype=torch.float32)
        out_sp = torch.empty_like(q)
        lse_sp = torch.empty(rows, q_heads, device=device, dtype=torch.float32)
        launch_sparse_gqa_split(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            k_descale=k_descale,
            v_descale=v_descale,
            block_table=block_table,
            request_ids=req_ids,
            selected_positions=sel_pos,
            query_positions=q_pos,
            partial_output=po,
            partial_lse=pl,
            softmax_scale=scale,
            splits=splits,
        )
        launch_sparse_gqa_merge(
            partial_output=po,
            partial_lse=pl,
            output=out_sp,
            output_lse=lse_sp,
            rows=rows,
            splits=splits,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_sp, ref_out, rtol=0.02, atol=0.01)
        torch.testing.assert_close(
            lse_sp[valid_rows], ref_lse[valid_rows], rtol=1e-3, atol=2e-3
        )
        for empty_row in (2, 6):
            assert torch.all(out_sp[empty_row] == 0.0)
            assert torch.all(torch.isneginf(lse_sp[empty_row]))

    # CUDA graph capture + 2x replay with mutated input, poisoned outputs, zero allocs.
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            launch_selected_paged_gqa_direct(
                query=q,
                key_cache=k_cache,
                value_cache=v_cache,
                k_descale=k_descale,
                v_descale=v_descale,
                block_table=block_table,
                request_ids=req_ids,
                selected_positions=sel_pos,
                query_positions=q_pos,
                output=out_4w,
                output_lse=lse_4w,
                softmax_scale=scale,
                kv_warps=kv_warps,
            )
        for _ in range(2):
            q.neg_()
            ref_mut, ref_lse_mut = _reference_selected_attention(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                block_table=block_table,
                request_ids=req_ids,
                selected_positions=sel_pos,
                query_positions=q_pos,
                softmax_scale=scale,
                k_descale=k_descale,
                v_descale=v_descale,
            )
            out_4w.fill_(float("nan"))
            lse_4w.fill_(float("nan"))
            torch.cuda.synchronize(device)
            allocated = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated
            torch.testing.assert_close(out_4w, ref_mut, rtol=0.02, atol=0.01)
            torch.testing.assert_close(
                lse_4w[valid_rows], ref_lse_mut[valid_rows], rtol=1e-3, atol=2e-3
            )
            for empty_row in (2, 6):
                assert torch.all(out_4w[empty_row] == 0.0)
                assert torch.all(torch.isneginf(lse_4w[empty_row]))
    finally:
        graph.reset()


@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_qsa_4warp_qk_long_context_16k_graph_replay(kv_dtype: torch.dtype, tmp_path):
    """End-to-end 16K-context QSA prefill (M=129 > split_row_limit -> direct 4-warp QK^T)
    with FP8 and BF16 KV caches: needle retrieval, FP32 reference parity, and 2x graph replay.
    """
    pytest.importorskip("triton")
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    from b12x.attention import qsa

    torch.manual_seed(314)
    M, batch, ctx, page_size = 129, 1, 16384, 64
    table_w = ctx // page_size
    hist_pages = table_w - 3
    hist_len = hist_pages * page_size
    num_pages = table_w + 1
    is_fp8 = kv_dtype == torch.float8_e4m3fn

    req = qsa.cache_requirements(
        main_page_size=page_size,
        kv_heads=1,
        head_dim=256,
        position_axes=3,
        max_speculative_tokens=0,
        kv_dtype=kv_dtype,
    )
    caps = qsa.Caps(
        device=device,
        max_batch=batch,
        max_raw_state_slots=batch + 1,
        max_q_rows=M,
        max_seq_len=ctx,
        num_main_cache_pages=num_pages,
        num_compressed_cache_pages=num_pages,
        main_page_size=page_size,
        compressed_page_size=page_size // 4,
        max_speculative_tokens=0,
        q_heads=12,
        kv_heads=1,
        position_axes=3,
        mrope_sections=(11, 11, 10),
        mrope_interleaved=True,
        rms_norm_eps=1e-6,
        kv_dtype=kv_dtype,
    )

    k_bf16 = (
        torch.randn((num_pages, page_size, 1, 256), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    v_bf16 = (
        torch.randn((num_pages, page_size, 1, 256), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    needle_pos = 10000
    needle_page, needle_off = needle_pos // page_size, needle_pos % page_size
    needle_vec = torch.zeros(256, dtype=torch.bfloat16, device=device)
    needle_vec[:16] = 2.0
    k_bf16[needle_page, needle_off, 0] = needle_vec
    v_bf16[needle_page, needle_off, 0] = needle_vec * 0.5
    main_k = k_bf16.to(kv_dtype)
    main_v = v_bf16.to(kv_dtype)

    comp_k = (
        torch.randn(
            (num_pages, *req.compressed_page_shape), dtype=torch.bfloat16, device=device
        )
        * 0.1
    )
    comp_k[needle_page, needle_off // 4] = 4.0
    raw_k = torch.zeros(
        (batch + 1, *req.raw_k_ring_shape), dtype=torch.bfloat16, device=device
    )
    raw_pos = torch.full(
        (batch + 1, *req.raw_logical_positions_shape),
        -1,
        dtype=torch.int64,
        device=device,
    )
    raw_rope = torch.full(
        (batch + 1, *req.raw_rope_positions_shape), -1, dtype=torch.int64, device=device
    )
    raw_start = torch.full((batch + 1,), -1, dtype=torch.int64, device=device)
    main_bt = torch.arange(table_w, dtype=torch.int32, device=device).unsqueeze(0)
    comp_bt = main_bt.clone()
    raw_slots = torch.zeros(batch, dtype=torch.int64, device=device)
    iq_norm = torch.ones(128, dtype=torch.float32, device=device)
    ik_norm = torch.ones(128, dtype=torch.float32, device=device)
    cos = torch.ones(ctx, 32, dtype=torch.bfloat16, device=device)
    sin = torch.zeros(ctx, 32, dtype=torch.bfloat16, device=device)
    q_in = needle_vec.view(1, 1, 256).expand(M, 12, 256).contiguous()
    iq = torch.ones(M, 4, 128, dtype=torch.bfloat16, device=device)
    ik = torch.zeros(M, 128, dtype=torch.bfloat16, device=device)
    out = torch.empty_like(q_in)
    sel_out = torch.full((M, req.selection_width), -1, dtype=torch.int32, device=device)
    req_ids = torch.zeros(M, dtype=torch.int64, device=device)
    q_pos = hist_len + torch.arange(M, dtype=torch.int64, device=device)
    rope_pos = q_pos[:, None].expand(M, 3).contiguous()
    qsl = torch.tensor([0, M], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([hist_len + M], dtype=torch.int32, device=device)
    acc = torch.tensor([1], dtype=torch.int32, device=device)
    pref = torch.tensor([True], dtype=torch.bool, device=device)
    descale = torch.ones(1, dtype=torch.float32, device=device) if is_fp8 else None

    binding_kw = dict(
        main_k_cache=main_k,
        main_v_cache=main_v,
        compressed_k_cache=comp_k,
        raw_k_ring=raw_k,
        raw_logical_positions=raw_pos,
        raw_rope_positions=raw_rope,
        raw_interval_start_positions=raw_start,
        main_block_table=main_bt,
        compressed_block_table=comp_bt,
        raw_state_slot_ids=raw_slots,
        index_q_norm_weight=iq_norm,
        index_k_norm_weight=ik_norm,
        rope_cos=cos,
        rope_sin=sin,
        output=out,
        selected_positions=sel_out,
        k_descale=descale,
        v_descale=descale,
    )
    inv = qsa.invocation_from_tensors(
        caps,
        request_ids=req_ids,
        rope_positions=rope_pos,
        index_query=iq,
        raw_index_key=ik,
        **{
            k: binding_kw[k]
            for k in binding_kw
            if k not in ("output", "selected_positions", "k_descale", "v_descale")
        },
    )
    plan = qsa.plan(caps, invocation=inv)
    dyn = dict(
        query=q_in,
        index_query=iq,
        raw_index_key=ik,
        request_ids=req_ids,
        query_positions=q_pos,
        rope_positions=rope_pos,
        sequence_lengths=seq_lens,
        query_start_loc=qsl,
        num_accepted_tokens=acc,
        is_prefilling=pref,
    )
    with PreparationSession(
        device=device, compile_workers=1, autotune=False, cache_dir=tmp_path
    ) as sess:

        def prep(mat):
            scr = {
                s.name: torch.empty(s.nbytes, dtype=torch.uint8, device=device)
                for s in mat.scratch_specs()
            }
            b = mat.bind_for_preparation(scratch=scr, **binding_kw)
            return PreparedCall(run=lambda: mat.run_for_preparation(b, **dyn))

        sess.prepare((plan.request(name=f"qsa_4warp_{kv_dtype}", prepare_call=prep),))
        scr = {
            s.name: torch.empty(s.nbytes, dtype=torch.uint8, device=device)
            for s in plan.scratch_specs()
        }
        binding = qsa.bind(plan, scratch=scr, **binding_kw)
        raw_k.zero_()
        raw_pos.fill_(-1)
        raw_rope.fill_(-1)
        raw_start.fill_(-1)
        qsa.run(binding, **dyn)
        torch.cuda.synchronize(device)
        eager_out = out.clone()
        eager_sel = sel_out.clone()

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                qsa.run(binding, **dyn)
            for _ in range(2):
                raw_k.zero_()
                raw_pos.fill_(-1)
                raw_rope.fill_(-1)
                raw_start.fill_(-1)
                out.fill_(float("nan"))
                sel_out.fill_(-99)
                torch.cuda.synchronize(device)
                allocated = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert torch.equal(sel_out, eager_sel)
                assert torch.equal(out, eager_out)
        finally:
            graph.reset()

    assert torch.isfinite(eager_out).all() and torch.count_nonzero(eager_out)
    assert (eager_sel == needle_pos).any()
    # Verify selected-position attention output matches exact FP32 reference on sampled rows.
    sample_rows = [0, 63, 64, M - 1]
    ref_sample, _ = _reference_selected_attention(
        q=q_in[sample_rows],
        k_cache=main_k,
        v_cache=main_v,
        block_table=main_bt,
        request_ids=req_ids[sample_rows],
        selected_positions=eager_sel[sample_rows],
        query_positions=q_pos[sample_rows],
        softmax_scale=256**-0.5,
        k_descale=descale,
        v_descale=descale,
    )
    cos_sim = F.cosine_similarity(
        eager_out[sample_rows].float().flatten(), ref_sample.float().flatten(), dim=0
    ).item()
    assert cos_sim > 0.999, f"cosine similarity too low: {cos_sim}"
    torch.testing.assert_close(eager_out[sample_rows], ref_sample, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("kv_warps", [2, 4])
def test_selected_forward_shared_kv_smem_distinct_kv_strides_parity(
    kv_dtype: torch.dtype, kv_warps: int
):
    """Shared KV SMEM and overlapped V loads preserve parity with distinct K/V strides."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    from b12x.attention.paged._selected_forward import (
        launch_selected_paged_gqa_direct,
    )

    torch.manual_seed(777 + kv_warps)
    rows, q_heads, kv_heads, head_dim, page_size = 8, 16, 1, 256, 64
    pages = (SELECTION_WIDTH + page_size - 1) // page_size
    is_fp8 = kv_dtype == torch.float8_e4m3fn

    q = torch.randn(rows, q_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.4
    # Distinct page/token strides for K vs V (extra padded token slot in V) so
    # shared_cache_strides is False and value_bases is exercised directly.
    k_cache = (
        torch.randn(
            pages, page_size, kv_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        * 0.4
    ).to(kv_dtype)
    v_backing = (
        torch.randn(
            pages,
            page_size + 4,
            kv_heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.4
    ).to(kv_dtype)
    v_cache = v_backing[:, :page_size]
    assert k_cache.stride() != v_cache.stride()

    k_descale = (
        torch.tensor([0.75], device=device, dtype=torch.float32) if is_fp8 else None
    )
    v_descale = (
        torch.tensor([1.25], device=device, dtype=torch.float32) if is_fp8 else None
    )
    block_table = torch.arange(pages, device=device, dtype=torch.int32).unsqueeze(0)
    req_ids = torch.zeros(rows, device=device, dtype=torch.int32)
    q_pos = torch.tensor(
        [63, 64, 129, 500, 1024, 1500, 2050, 2051], device=device, dtype=torch.int64
    )
    sel_pos = torch.full((rows, SELECTION_WIDTH), -1, device=device, dtype=torch.int32)
    for r in range(rows):
        n_valid = min(int(q_pos[r].item()) + 1, SELECTION_WIDTH)
        sel_pos[r, :n_valid] = torch.arange(n_valid, device=device, dtype=torch.int32)

    scale = 1.0 / math.sqrt(head_dim)
    ref_out, ref_lse = _reference_selected_attention(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=block_table,
        request_ids=req_ids,
        selected_positions=sel_pos,
        query_positions=q_pos,
        softmax_scale=scale,
        k_descale=k_descale,
        v_descale=v_descale,
    )

    out = torch.full_like(q, float("nan"))
    lse = torch.full((rows, q_heads), float("nan"), device=device, dtype=torch.float32)
    launch_selected_paged_gqa_direct(
        query=q,
        key_cache=k_cache,
        value_cache=v_cache,
        k_descale=k_descale,
        v_descale=v_descale,
        block_table=block_table,
        request_ids=req_ids,
        selected_positions=sel_pos,
        query_positions=q_pos,
        output=out,
        output_lse=lse,
        softmax_scale=scale,
        kv_warps=kv_warps,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    torch.testing.assert_close(out.float(), ref_out.float(), rtol=2e-2, atol=2.5e-2)
    torch.testing.assert_close(lse, ref_lse, rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("kv_warps", [2, 4])
@pytest.mark.parametrize("distinct_strides", [False, True])
def test_selected_forward_nvfp4_kv_warps_parity(kv_warps: int, distinct_strides: bool):
    """NVFP4 selected-position forward matches FP32 reference for kv_warps in (2, 4)."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    from b12x.attention.paged._selected_forward import (
        launch_selected_paged_gqa_direct,
    )

    torch.manual_seed(900 + kv_warps * 10 + int(distinct_strides))
    rows, q_heads, kv_heads, head_dim, page_size = 8, 16, 1, 256, 64
    pages = (SELECTION_WIDTH + page_size - 1) // page_size

    # E2M1 lookup table for exact NVFP4 nibble dequantization in FP32.
    e2m1 = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=device,
        dtype=torch.float32,
    )

    def _dequant_nvfp4_block16(
        packed: torch.Tensor, scales_u8: torch.Tensor
    ) -> torch.Tensor:
        lo = (packed & 0x0F).to(torch.long)
        hi = ((packed >> 4) & 0x0F).to(torch.long)
        vals = torch.stack((e2m1[lo], e2m1[hi]), dim=-1).reshape(
            *packed.shape[:-1], head_dim
        )
        scales = scales_u8.view(torch.float8_e4m3fn).to(torch.float32)
        return (
            vals.view(*packed.shape[:-1], head_dim // 16, 16) * scales.unsqueeze(-1)
        ).reshape(*packed.shape[:-1], head_dim)

    q = torch.randn(rows, q_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    k_packed = torch.randint(
        0,
        256,
        (pages, page_size, kv_heads, head_dim // 2),
        device=device,
        dtype=torch.uint8,
    )
    v_pages = page_size + (4 if distinct_strides else 0)
    v_packed_full = torch.randint(
        0,
        256,
        (pages, v_pages, kv_heads, head_dim // 2),
        device=device,
        dtype=torch.uint8,
    )
    v_packed = v_packed_full[:, :page_size]
    # Finite positive float8_e4m3fn scales (0.125 .. 1.0).
    scale_choices = torch.tensor(
        [0.125, 0.25, 0.5, 1.0], device=device, dtype=torch.float8_e4m3fn
    ).view(torch.uint8)
    k_scales = scale_choices[
        torch.randint(
            0,
            len(scale_choices),
            (pages, page_size, kv_heads, head_dim // 16),
            device=device,
        )
    ]
    v_scales_full = scale_choices[
        torch.randint(
            0,
            len(scale_choices),
            (pages, v_pages, kv_heads, head_dim // 16),
            device=device,
        )
    ]
    v_scales = v_scales_full[:, :page_size]
    if distinct_strides:
        assert k_packed.stride() != v_packed.stride()
        assert k_scales.stride() != v_scales.stride()

    block_table = torch.arange(pages, device=device, dtype=torch.int32).unsqueeze(0)
    request_ids = torch.zeros(rows, device=device, dtype=torch.int32)
    total_tokens = pages * page_size
    query_positions = torch.arange(
        total_tokens - rows, total_tokens, device=device, dtype=torch.int64
    )
    selected_positions = torch.randint(
        0,
        total_tokens - rows,
        (rows, SELECTION_WIDTH),
        device=device,
        dtype=torch.int32,
    )
    selected_positions[:, -13:] = -1

    softmax_scale = head_dim**-0.5
    out = torch.full_like(q, float("nan"))
    lse = torch.full((rows, q_heads), float("nan"), device=device, dtype=torch.float32)

    launch_selected_paged_gqa_direct(
        query=q,
        key_cache=k_packed,
        value_cache=v_packed,
        k_descale=None,
        v_descale=None,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected_positions,
        query_positions=query_positions,
        output=out,
        output_lse=lse,
        softmax_scale=softmax_scale,
        kv_warps=kv_warps,
        key_scales=k_scales,
        value_scales=v_scales,
    )
    torch.cuda.synchronize()

    k_bf16 = _dequant_nvfp4_block16(k_packed, k_scales).to(torch.bfloat16)
    v_bf16 = _dequant_nvfp4_block16(v_packed, v_scales).to(torch.bfloat16)
    ref_out, ref_lse = _reference_selected_attention(
        q=q,
        k_cache=k_bf16,
        v_cache=v_bf16,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected_positions,
        query_positions=query_positions,
        softmax_scale=softmax_scale,
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    torch.testing.assert_close(out.float(), ref_out.float(), rtol=2e-2, atol=2.5e-2)
    torch.testing.assert_close(lse, ref_lse, rtol=2e-2, atol=2.5e-2)
