"""Contract and GPU parity tests for Wave 32 -> 32.3 DSA Indexer clean port."""

from __future__ import annotations

import pytest
import torch

from tests.experimental.b12x.conftest import require_b12x as require_sm120


def test_dsa_wave323_sm120_defaults_stack_gates_and_p1_splits() -> None:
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
            _ptr(scratch["state"], Int32),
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


@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize(
    "q_start_loc",
    [
        [0, 4, 8, 12, 16, 20, 22],  # trailing padded rows: query_start_loc[-1] < rows
        [2, 5, 9, 13, 17, 21, 24],  # leading padded rows: query_start_loc[0] != 0
    ],
)
@torch.inference_mode()
def test_dsa_weighted_split_fallback_padded_query_start_loc_gpu_parity(
    hierarchical: bool, q_start_loc: list[int]
) -> None:
    """Regression test: weighted_split=True with launch_ctas % ctas != 0 and padded
    query_start_loc falls back safely without negative-index OOB or dropped trailing rows.
    """
    device = require_sm120()
    import cuda.bindings.driver as cuda
    from cutlass import BFloat16, Float32, Int32, Int64, Uint16, Uint8
    from b12x.attention.dsa_indexer.hierarchical_fused import (
        MultiQueryHierarchicalMXFP4,
        multiquery_hierarchical_scratch_shapes,
    )
    from b12x.attention.dsa_indexer.mxfp4 import (
        MultiQueryFusedMXFP4,
        _ptr,
        multiquery_scratch_shapes,
    )
    from tests.experimental.b12x.attention.test_mxfp4_multiquery import (
        _assert_hierarchical_exact,
        _assert_topk512_exact,
        _make_mxfp4_inputs,
        _reference_scores,
    )

    # rows=24, q_tile=4 -> 6 groups; launch_ctas=188, ctas=48 -> 188 % 48 == 44 != 0
    # and ceil(24 / 4) = 6 > 188 // 48 = 3.
    rows, heads, page_size, page_width = 24, 32, 128, 32
    q_tile, ctas, launch_ctas = 4, 48, 188
    num_requests = len(q_start_loc) - 1
    width = page_size * page_width
    pool_pages = page_width * 2
    q_mxfp4, q_scales, qw, pool = _make_mxfp4_inputs(
        rows=rows,
        heads=heads,
        width=width,
        page_size=page_size,
        pool_pages=pool_pages,
        seed=3241 + int(hierarchical) * 17 + q_start_loc[0],
        device=device,
    )
    gen = torch.Generator(device=device).manual_seed(3242 + int(hierarchical))
    pt = torch.stack(
        [
            torch.randperm(pool_pages, device=device, generator=gen, dtype=torch.int32)[
                :page_width
            ]
            for _ in range(num_requests)
        ]
    ).contiguous()
    cache_lengths = torch.linspace(1024, width, rows, device=device).to(torch.int32)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)
    req_meta = torch.tensor(q_start_loc, dtype=torch.int32, device=device)
    out_i = torch.full((rows, 512), -7, dtype=torch.int32, device=device)
    out_v = torch.full((rows, 512), 123.0, dtype=torch.float32, device=device)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)

    if hierarchical:
        obj = MultiQueryHierarchicalMXFP4(
            heads,
            page_size,
            ctas=ctas,
            q_tile=q_tile,
            use_pdl=False,
            weighted_split=True,
            launch_ctas=launch_ctas,
        )
        shapes = multiquery_hierarchical_scratch_shapes(rows, ctas, width)
        scratch = {}
        for name, (dtype, shape) in shapes.items():
            buf = torch.empty(shape, dtype=dtype, device=device)
            buf.view(torch.uint8).fill_(0xA5)
            scratch[name] = buf
        cand_out = torch.full((rows, 16384), -7, dtype=torch.int32, device=device)
        cand_len = torch.full((rows,), -7, dtype=torch.int32, device=device)
        block_stride = scratch["block_values_u16"].stride(0)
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
            _ptr(scratch["block_values_u16"], Uint16),
            _ptr(scratch["state"], Int32),
            Int32(rows),
            Int32(width),
            Int32(page_width),
            Int64(pt.stride(0)),
            Int64(pool.stride(0)),
            Int64(pool.shape[0]),
            Int64(block_stride),
            Int32(2),
            Int32(num_requests),
            stream,
        )
        obj.merge_expand(
            _ptr(cache_lengths, Int32),
            _ptr(active_width, Int32),
            _ptr(out_i, Int32),
            _ptr(out_v, Float32),
            _ptr(scratch["partial_indices"], Int32),
            _ptr(scratch["partial_values"], Uint16),
            _ptr(scratch["partial_counts"], Int32),
            _ptr(scratch["block_values_u16"], Uint16),
            _ptr(cand_out, Int32),
            _ptr(cand_len, Int32),
            Int32(rows),
            Int32(width),
            Int64(block_stride),
            stream,
        )
    else:
        obj = MultiQueryFusedMXFP4(
            heads,
            page_size,
            ctas=ctas,
            q_tile=q_tile,
            use_pdl=False,
            weighted_split=True,
            launch_ctas=launch_ctas,
        )
        shapes = multiquery_scratch_shapes(rows, ctas)
        scratch = {}
        for name, (dtype, shape) in shapes.items():
            buf = torch.empty(shape, dtype=dtype, device=device)
            buf.view(torch.uint8).fill_(0xA5)
            scratch[name] = buf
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
            _ptr(scratch["state"], Int32),
            Int32(rows),
            Int32(width),
            Int32(page_width),
            Int64(pt.stride(0)),
            Int64(pool.stride(0)),
            Int64(pool.shape[0]),
            Int32(2),
            Int32(num_requests),
            stream,
        )
        obj.merge(
            _ptr(out_i, Int32),
            _ptr(out_v, Float32),
            _ptr(scratch["partial_indices"], Int32),
            _ptr(scratch["partial_values"], Uint16),
            _ptr(scratch["partial_counts"], Int32),
            Int32(rows),
            stream,
        )
    torch.cuda.synchronize(device)

    # Check every valid row (including trailing valid rows past (188//48)*q_tile = 12)
    # against exact reference scores.
    valid_rows = list(range(q_start_loc[0], q_start_loc[-1]))
    per_row_pt = []
    for r in valid_rows:
        req = 0
        while req + 1 < num_requests and q_start_loc[req + 1] <= r:
            req += 1
        per_row_pt.append(pt[req])
    pt_valid = torch.stack(per_row_pt).contiguous()
    ref = _reference_scores(
        q_mxfp4[valid_rows],
        q_scales[valid_rows],
        qw[valid_rows],
        pool,
        pt_valid,
        cache_lengths[valid_rows],
        width,
        page_size,
        width=width,
    )
    _assert_topk512_exact(out_i[valid_rows], out_v[valid_rows], ref)
    if hierarchical:
        _assert_hierarchical_exact(
            cand_out[valid_rows],
            cand_len[valid_rows],
            ref,
            cache_lengths[valid_rows],
            width,
        )
    # Verify padded rows produced clean sentinel outputs (no OOB / garbage).
    padded_rows = [r for r in range(rows) if r not in valid_rows]
    assert padded_rows
    for r in padded_rows:
        assert bool((out_i[r] == -1).all().item())


def test_request_aligned_and_weighted_grid_reject_single_query_per_request() -> None:
    """Standard 1-query/request batched decode (rows == num_requests) must not
    activate request_aligned q_tile=6 or weighted_split, while speculative
    multi-query batches (num_requests < rows <= num_requests * 6) still do.
    """
    from types import SimpleNamespace

    from b12x.attention.dsa_indexer._mxfp4_preparation import _query_request_aligned
    from b12x.attention.dsa_indexer._mxfp4_tuning import multiquery_q_tile
    from b12x.attention.dsa_indexer.mxfp4 import weighted_multiquery_grid

    for batch in (16, 48):
        q = SimpleNamespace(
            max_q_rows=batch,
            operands={"query_start_loc": {"shape": (batch + 1,)}},
        )
        assert _query_request_aligned(q) is False
        assert (
            multiquery_q_tile(
                batch,
                64,
                width=32768,
                hierarchical=False,
                sms=188,
                num_requests=batch,
                request_aligned=True,
            )
            == 4
        )
        assert weighted_multiquery_grid(batch, 32768, 188, 6, batch, 3) == (
            False,
            3,
            0,
        )

    # Multi-query speculative batch (48 rows across 8 requests -> 6 q/req) stays active.
    q_spec = SimpleNamespace(
        max_q_rows=48,
        operands={"query_start_loc": {"shape": (9,)}},
    )
    assert _query_request_aligned(q_spec) is True
    assert (
        multiquery_q_tile(
            48,
            64,
            width=32768,
            hierarchical=False,
            sms=188,
            num_requests=8,
            request_aligned=True,
        )
        == 6
    )
    ws, max_req_ctas, launch_ctas = weighted_multiquery_grid(48, 32768, 188, 6, 8, 23)
    assert ws is True
    assert max_req_ctas >= 23
    assert launch_ctas == 188


@pytest.mark.parametrize("hierarchical", [False, True])
@torch.inference_mode()
def test_dsa_single_query_per_request_batched_decode_gpu_parity(
    hierarchical: bool,
) -> None:
    """Standard 1-query/request batched decode (rows == num_requests with query_start_loc)
    packs queries onto q_tile=4 without request-aligned over-launch and matches reference.
    """
    device = require_sm120()
    from b12x.attention import dsa_indexer as dsa
    from b12x.preparation import PreparationSession, PreparedCall
    from tests.experimental.b12x.attention.test_mxfp4_multiquery import (
        _assert_hierarchical_exact,
        _assert_topk512_exact,
        _make_mxfp4_inputs,
        _reference_scores,
    )

    rows, heads, page_size, page_width = 16, 64, 64, 32
    width = page_size * page_width
    pool_pages = page_width * 4
    q_mxfp4, q_scales, qw, pool = _make_mxfp4_inputs(
        rows=rows,
        heads=heads,
        width=width,
        page_size=page_size,
        pool_pages=pool_pages,
        seed=3301 + int(hierarchical) * 19,
        device=device,
    )
    gen = torch.Generator(device=device).manual_seed(3302 + int(hierarchical))
    pt = torch.stack(
        [
            torch.randperm(pool_pages, device=device, generator=gen, dtype=torch.int32)[
                :page_width
            ]
            for _ in range(rows)
        ]
    ).contiguous()
    qsl = torch.arange(0, rows + 1, dtype=torch.int32, device=device)
    cache_lengths = torch.linspace(1024, width, rows, device=device).to(torch.int32)
    active_width = torch.tensor([width], dtype=torch.int32, device=device)
    out_i = torch.full((rows, 512), -7, dtype=torch.int32, device=device)
    out_v = torch.full((rows, 512), 123.0, dtype=torch.float32, device=device)
    tensors = dict(
        q_mxfp4=q_mxfp4,
        q_scales=q_scales,
        query_weights=qw,
        index_k_cache=pool,
        page_table=pt,
        query_start_loc=qsl,
        cache_lengths=cache_lengths,
        active_width=active_width,
        output_indices=out_i,
        output_scores=out_v,
    )
    if hierarchical:
        cand_out = torch.full((rows, 16384), -7, dtype=torch.int32, device=device)
        cand_len = torch.full((rows,), -7, dtype=torch.int32, device=device)
        tensors["candidate_output"] = cand_out
        tensors["candidate_output_lengths"] = cand_len

    caps = dsa.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_page_table_width=page_width,
        topk=512,
        mode="decode",
        max_batch=rows,
        page_size=page_size,
        cache_format="mxfp4",
        candidate_topk_blocks=2048 if hierarchical else 0,
    )
    plan = dsa.plan(caps, invocation=dsa.invocation_from_tensors(caps, **tensors))
    holder: dict = {}

    def _prep(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        scratch.view(torch.uint8).fill_(0xA5)
        binding = state.bind(scratch=scratch, **tensors)
        holder["state"] = state
        holder["binding"] = binding
        return PreparedCall(run=lambda: state.run(binding), owners=(binding, scratch))

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (plan.request(name=f"r1_batch_{hierarchical}", prepare_call=_prep),)
        )
        holder["state"].run(holder["binding"])
    torch.cuda.synchronize(device)

    ref = _reference_scores(
        q_mxfp4, q_scales, qw, pool, pt, cache_lengths, width, page_size, width=width
    )
    _assert_topk512_exact(out_i, out_v, ref)
    if hierarchical:
        _assert_hierarchical_exact(cand_out, cand_len, ref, cache_lengths, width)
