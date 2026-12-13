# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 GPU regression tests for read-side KV masking and bounds with 0xFF-poisoned pages.

Verifies that reclaimed KV cache pages containing arbitrary non-finite bit patterns
(``0xFF`` — FP8 E4M3FN ``-NaN``, BF16 ``-NaN``, FP32 ``NaN`` scale, NVFP4 ``0xFF``
data + E4M3 ``-NaN`` scale) outside the valid token range never leak NaNs or trigger
out-of-bounds page-table / index reads across:

1. ``dsa_indexer.paged._gather_shared_paged_supertile_kernel`` source-bounded
   CTA/lane guard against ``max_seqlen`` and ``page_table_width * page_size``
   (tail slots past ``bound`` are never visited or zero-filled).
2. ``_shared.mla.prefill_mg.s2_qk_rope_regs_mg_glm`` warp-uniform
   ``valid_count`` bound past ``topk_length`` and record-0 clamping on negative
   indices (matching ``_dsv4_rope_base_off``).
3. ``paged.forward_paged`` + ``paged.merge`` ``regular_decode_graph`` split-KV
   merge with infinite attention sinks (``+inf`` / ``-inf``) and ``0xFF`` KV tails.
4. ``paged.forward_paged`` MSA block-sparse ``page_size=64`` with unsorted
   ``q2k_indices`` placing a partial final block before ``last_j``.
5. ``paged.forward_extend_generic`` windowed extend with unaligned window start,
   tight ``page_table``, and ``0xFF`` KV bytes outside ``[window_start, cache_seqlens)``.
6. Newer SM120 KV readers (``paged_decode`` NVFP4 with private tails,
   ``paged_nvfp4`` prefill, and native ``H24`` MLA prefill) with ``0xFF`` tails.

Standing memory-safety verification:
  Because bit-equality between ``0x00`` and ``0xFF`` tails only verifies value
  masking, freedom from out-of-bounds ``mPageTable`` / ``real_page_table`` /
  ``topk_indices`` reads on the tight-allocation cases MUST be verified locally
  under ``PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck``::

      PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck \\
          pytest -q tests/experimental/b12x/attention/test_kv_read_masking_0xff.py
"""

from __future__ import annotations

import math

import pytest
import torch

from b12x.attention import paged, paged_decode, paged_nvfp4
from b12x.attention.paged._scratch import variant_key
from b12x.attention.paged.forward_extend_generic import (
    PagedForwardKernel as ExtendForwardKernel,
)
from b12x.attention.paged.reference import paged_attention_reference
from b12x.attention._shared.mla.compressed_reference import (
    pack_deepseek_v41_cache_reference,
)
from b12x.attention._shared.mla.prefill import run_unified_prefill
from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference
from b12x.attention._shared.mla.traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    make_unified_traits,
)
from b12x.attention.dsa_indexer.contiguous_kernel import run_contiguous_logits_kernel
from b12x.attention.dsa_indexer.paged import (
    PAGED_INDEX_PAGE_SIZE,
    _PAGED_INDEX_CACHE_DATA_BYTES,
    _prepare_shared_paged_supertile,
    index_topk_fp8,
)
from b12x.attention.dsa_indexer.scratch import (
    B12XIndexerPagedScratchCaps,
    plan_indexer_paged_scratch,
)
from b12x.preparation import PreparationSession, PreparedCall, require_prepared

requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM120+ CUDA GPU",
)


def test_dsa_indexer_shared_paged_supertile_shrinks_host_grid_to_page_table_extent() -> (
    None
):
    """Host grid must shrink to max(chunk_tokens, q_rows) instead of supertile_tokens."""
    captured_grids: list[tuple[int, int, int]] = []

    class _RecordingLauncher:
        def __getitem__(self, grid):
            def _call(*_args):
                captured_grids.append(grid)

            return _call

    class _StubScratch:
        def get_indexer_gather_outputs(self, *, row_count: int):
            return (
                torch.empty((row_count, 128), dtype=torch.uint8),
                torch.empty((row_count, 4), dtype=torch.uint8),
            )

        def get_indexer_contiguous_lengths(self, *, row_count: int):
            return torch.empty((row_count,), dtype=torch.int32)

        def get_paged_indexer_runtime_lengths(self, *, row_count: int):
            return torch.empty((row_count,), dtype=torch.int32)

    cache = torch.empty((4, 64 * 132), dtype=torch.uint8)
    page_table = torch.zeros((8, 2), dtype=torch.int32)
    seqlens = torch.full((8,), 128, dtype=torch.int32)
    _prepare_shared_paged_supertile(
        index_k_cache=cache,
        real_page_table=page_table,
        seqlens_per_query=seqlens,
        max_seqlen=None,
        scratch=_StubScratch(),
        q_rows=8,
        page_table_width=2,  # 128 tokens -> 1 CTA, not 512/128 = 4 CTAs
        page_begin=0,
        supertile_tokens=512,
        launcher=_RecordingLauncher(),
    )
    assert captured_grids == [(1, 1, 1)]


@requires_sm120
@torch.inference_mode()
def test_dsa_indexer_shared_paged_supertile_masks_0xff_tail_past_bound() -> None:
    """Shared paged supertile gather must skip tail slots >= max_seqlen without zero-filling."""
    device = torch.device("cuda")
    page_size = PAGED_INDEX_PAGE_SIZE  # 64
    q_rows = 1024
    seqlen = 135  # 2 full pages + 7 valid tokens in page 2; slots [7..63] are tail
    table_w = math.ceil(seqlen / page_size)  # tight page table: 3 pages
    assert table_w == 3
    num_pages = 8
    page_stride = _PAGED_INDEX_CACHE_DATA_BYTES + page_size * 4
    cache = torch.zeros((num_pages, page_stride), dtype=torch.uint8, device=device)

    valid_fp8 = torch.full(
        (page_size, 128), 0.25, dtype=torch.float8_e4m3fn, device=device
    ).view(torch.uint8)
    valid_scale = (
        torch.ones((page_size,), dtype=torch.float32, device=device)
        .view(torch.uint8)
        .view(page_size, 4)
    )
    for p in (0, 1, 2):
        cache[p, :_PAGED_INDEX_CACHE_DATA_BYTES] = valid_fp8.reshape(-1)
        cache[p, _PAGED_INDEX_CACHE_DATA_BYTES:] = valid_scale.reshape(-1)

    # Tight 1x3 shared page table (stride 0 across rows) to verify under memcheck
    # that tail lanes past page_table_width=3 / seqlen=135 never read OOB.
    base_table = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    real_page_table = base_table.expand(q_rows, table_w)
    seqlens = torch.full((q_rows,), seqlen, dtype=torch.int32, device=device)
    max_seqlen = torch.tensor([seqlen], dtype=torch.int32, device=device)
    q_fp8 = torch.full(
        (q_rows, 32, 128), 0.25, dtype=torch.float8_e4m3fn, device=device
    )
    weights = torch.ones((q_rows, 32), dtype=torch.float32, device=device)

    caps = B12XIndexerPagedScratchCaps(
        device=device,
        num_q_heads=32,
        max_q_rows=q_rows,
        max_page_table_width=table_w,
        topk=512,
        paged_tile_logits_k_rows=512,
        mode="prefill",
        shared_page_table=True,
        route="packed_contiguous",
    )
    plan = plan_indexer_paged_scratch(caps)
    bufs = [
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    ]
    binding = plan.bind(
        scratch=bufs,
        real_page_table=real_page_table,
        cache_seqlens_int32=seqlens,
        active_width=max_seqlen,
    )

    tail_start = seqlen % page_size
    sentinel_byte = 0xA5

    def _run_with_tail_byte(
        byte_val: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cache[2, tail_start * 128 : _PAGED_INDEX_CACHE_DATA_BYTES] = byte_val
        cache[2, _PAGED_INDEX_CACHE_DATA_BYTES + tail_start * 4 :] = byte_val
        cache[3:, :] = byte_val

        # Pre-fill gather scratch with a non-zero sentinel to prove tail lanes
        # >= max_seqlen are neither visited nor zero-filled by the gather kernel.
        raw_kq, raw_ks = binding.scratch.get_indexer_gather_outputs(row_count=512)
        raw_kq.fill_(sentinel_byte)
        raw_ks.fill_(sentinel_byte)

        kq, ks, k_start, k_end = _prepare_shared_paged_supertile(
            index_k_cache=cache,
            real_page_table=base_table[0],
            seqlens_per_query=seqlens,
            q_rows=q_rows,
            page_table_width=table_w,
            page_begin=0,
            supertile_tokens=512,
            scratch=binding.scratch,
            max_seqlen=max_seqlen,
        )
        torch.cuda.synchronize()
        # Tail slots >= seqlen must retain the untouched sentinel (no zero-fill).
        assert torch.all(kq.view(torch.uint8)[seqlen:] == sentinel_byte)
        assert torch.all(ks.view(torch.uint8).view(512, 4)[seqlen:] == sentinel_byte)
        kq_live = kq[:seqlen].clone()
        ks_live = ks[:seqlen].clone()

        # Poison all scratch (including gather outputs and tile_logits) with 0xFF
        # before end-to-end scoring + top-k to prove uninitialized tail slots
        # never contaminate valid logits or top-k outputs.
        tl = torch.empty((q_rows * 512,), dtype=torch.float32, device=device)
        tl.view(torch.uint8).fill_(byte_val)
        run_contiguous_logits_kernel(
            q_fp8=q_fp8,
            weights=weights,
            k_quant=kq,
            k_scale=ks,
            k_start=k_start,
            k_end=k_end,
            tile_logits=tl,
            tile_k_offset=0,
            tile_num_k_tiles=1,
            prefill_block_k=512,
        )
        tl_live = tl.view(q_rows, 512)[:, :seqlen].clone()

        for buf in bufs:
            buf.view(torch.uint8).fill_(byte_val)
        out_indices = torch.empty((q_rows, 512), dtype=torch.int32, device=device)
        out_scores = torch.empty((q_rows, 512), dtype=torch.float32, device=device)
        index_topk_fp8(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=cache,
            binding=binding,
            topk=512,
            out_indices=out_indices,
            out_scores=out_scores,
        )
        torch.cuda.synchronize()
        return kq_live, ks_live, tl_live, out_indices.clone(), out_scores.clone()

    kq_zero, ks_zero, tl_zero, idx_zero, sc_zero = _run_with_tail_byte(0x00)
    kq_ff, ks_ff, tl_ff, idx_ff, sc_ff = _run_with_tail_byte(0xFF)

    assert not torch.isnan(kq_ff.float()).any()
    assert not torch.isnan(ks_ff).any()
    assert not torch.isnan(tl_ff).any()
    assert not torch.isnan(sc_ff).any()
    assert torch.equal(kq_zero.view(torch.uint8), kq_ff.view(torch.uint8))
    assert torch.equal(ks_zero, ks_ff)
    assert torch.equal(tl_zero, tl_ff)
    assert torch.equal(idx_zero, idx_ff)
    assert torch.equal(sc_zero, sc_ff)


@requires_sm120
@pytest.mark.parametrize(
    ("scale_format", "fp8_rope"),
    [
        pytest.param(ScaleFormat.ARBITRARY_FP32, False, id="fp8-bf16rope"),
        pytest.param(ScaleFormat.NVFP4_E4M3, False, id="nvfp4-bf16rope"),
        pytest.param(ScaleFormat.NVFP4_E4M3, True, id="nvfp4-fp8rope"),
    ],
)
@torch.inference_mode()
def test_glm_nsa_prefill_mg_ignores_stale_oob_indices_and_0xff_record0(
    scale_format: ScaleFormat, fp8_rope: bool
) -> None:
    """s2_qk_rope_regs_mg_glm must bound index reads to valid_count and ignore record 0."""
    device = torch.device("cuda")
    ps = 64
    num_pages = 4
    num_records = num_pages * ps
    compute_mode = (
        ComputeMode.FP8
        if scale_format == ScaleFormat.ARBITRARY_FP32
        else ComputeMode.BF16
    )
    traits = make_unified_traits(
        ModelType.GLM_NSA, compute_mode, scale_format, fp8_rope=fp8_rope
    )
    gen = torch.Generator(device=device).manual_seed(20261212)
    latent = (
        torch.randn((num_records, 512), device=device, generator=gen) * 0.2
    ).bfloat16()
    rope = (
        torch.randn((num_records, 64), device=device, generator=gen) * 0.2
    ).bfloat16()

    kv_cache = torch.zeros(
        (num_pages, ps, traits.kv_gmem_stride), dtype=torch.uint8, device=device
    )
    if scale_format == ScaleFormat.ARBITRARY_FP32:
        kv_cache.copy_(pack_mla_kv_cache_reference(latent, rope).view_as(kv_cache))
    elif fp8_rope:
        from b12x.attention._shared.mla.kv_cache import (
            concat_and_cache_nvfp4_mla_fp8_rope,
        )

        slots = torch.arange(num_records, dtype=torch.int64, device=device)
        concat_and_cache_nvfp4_mla_fp8_rope(
            latent, rope, kv_cache, slots, per_token_scale=False
        )
    else:
        from b12x._lib.intrinsics.reference import pack_grouped_fp4_values
        from b12x.testing.reference.helpers import ref_fp4_quant

        quantized, scales = ref_fp4_quant(latent.float(), 1.0, block_size=16)
        recs = kv_cache.view(num_records, traits.kv_gmem_stride)
        recs[:, :256].copy_(pack_grouped_fp4_values(quantized.unsqueeze(0)).squeeze(-1))
        recs[:, 256:288].copy_(scales.to(torch.float8_e4m3fn).view(torch.uint8))
        recs[:, 304:432].copy_(rope.view(torch.uint8))

    rows, topk, live_len = 4, 512, 13
    q = (torch.randn((rows, 64, 576), device=device, generator=gen) * 0.2).bfloat16()
    topk_lengths = torch.full((rows,), live_len, dtype=torch.int32, device=device)

    clean_indices = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    clean_indices[:, :live_len] = torch.arange(
        1, live_len + 1, dtype=torch.int32, device=device
    )
    # Include a genuine -1 slot inside [0, live_len) alongside the partial
    # boundary warp tail [13..15] and skipped trailing warps [16..63] so both
    # warp-uniform bounding and negative-index record-0 clamping are exercised.
    clean_indices[:, 3] = -1

    # Baseline: -1 padding + 0x00 in physical record 0 and unused slots
    kv_cache[0, 0, :] = 0x00
    kv_cache[0, live_len + 1 :, :] = 0x00
    kv_cache[1:, :, :] = 0x00
    out_clean, lse_clean = run_unified_prefill(
        q=q,
        kv_cache=kv_cache,
        topk_indices=clean_indices,
        topk_length=topk_lengths,
        sm_scale=1.0 / math.sqrt(576.0),
        traits_override=traits,
        page_block_size=ps,
    )
    torch.cuda.synchronize()

    # Poisoned: stale huge positive OOB indices past live_len + 0xFF in record 0 & unused slots
    stale_indices = clean_indices.clone()
    stale_indices[:, live_len:] = 999_999_999
    kv_cache[0, 0, :] = 0xFF
    kv_cache[0, live_len + 1 :, :] = 0xFF
    kv_cache[1:, :, :] = 0xFF
    out_poison, lse_poison = run_unified_prefill(
        q=q,
        kv_cache=kv_cache,
        topk_indices=stale_indices,
        topk_length=topk_lengths,
        sm_scale=1.0 / math.sqrt(576.0),
        traits_override=traits,
        page_block_size=ps,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out_poison).all()
    assert torch.isfinite(lse_poison).all()
    assert torch.equal(out_clean, out_poison)
    assert torch.equal(lse_clean, lse_poison)


@requires_sm120
@pytest.mark.parametrize("sink_val", [float("inf"), float("-inf"), 0.5])
@torch.inference_mode()
def test_paged_regular_decode_graph_merge_infinite_sink_and_0xff_tails(
    sink_val: float,
) -> None:
    """regular_decode_graph split-KV merge must remain NaN-free with +/-inf sinks and 0xFF tails."""
    device = torch.device("cuda")
    q_heads, kv_heads, dim, page_size = 8, 1, 128, 128
    batch, num_pages, table_w = 1, 64, 64
    gen = torch.Generator(device=device).manual_seed(123)
    q = (torch.randn((1, q_heads, dim), device=device, generator=gen) * 0.2).bfloat16()
    k = (
        torch.randn((num_pages, page_size, kv_heads, dim), device=device, generator=gen)
        * 0.2
    ).bfloat16()
    v = (
        torch.randn((num_pages, page_size, kv_heads, dim), device=device, generator=gen)
        * 0.2
    ).bfloat16()
    out = torch.empty_like(q)
    table = torch.arange(table_w, dtype=torch.int32, device=device).view(1, table_w)
    seqlen = num_pages * page_size - 7
    lengths = torch.tensor([seqlen], dtype=torch.int32, device=device)
    cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    sink = torch.full((q_heads,), sink_val, dtype=torch.float32, device=device)

    caps = paged.Caps(
        device=device,
        mode="decode",
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim_qk=dim,
        head_dim_vo=dim,
        page_size=page_size,
        max_total_q=1,
        max_batch=batch,
        max_page_table_width=table_w,
        max_work_items=1024,
        max_partial_rows=4096,
        num_cache_pages=num_pages,
        use_cuda_graph=True,
    )
    inv = paged.invocation_from_tensors(
        caps,
        q=q,
        k_cache=k,
        v_cache=v,
        output=out,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        attention_sink_bias=sink,
        window_left=-1,
    )
    plan = paged.plan(caps, invocation=inv)
    scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    ]
    args = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        attention_sink_bias=sink,
        output=out,
        scratch=scratch,
        window_left=-1,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:

        def prep(state):
            b = state.bind(**args)
            return PreparedCall(
                run=lambda: state.run(b), output=out, owners=(scratch, b)
            )

        session.prepare(
            (plan.request(name=f"reg-dec-sink-{sink_val}", prepare_call=prep),)
        )

    binding = paged.bind(plan, **args)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        paged.run(binding=binding, plan=plan)

    tail_off = seqlen % page_size
    k.view(torch.uint8)[num_pages - 1, tail_off:] = 0x00
    v.view(torch.uint8)[num_pages - 1, tail_off:] = 0x00
    out.fill_(1.0)
    g.replay()
    torch.cuda.synchronize()
    out_zero = out.clone()

    k.view(torch.uint8)[num_pages - 1, tail_off:] = 0xFF
    v.view(torch.uint8)[num_pages - 1, tail_off:] = 0xFF
    out.fill_(1.0)
    g.replay()
    torch.cuda.synchronize()
    out_ff = out.clone()

    assert torch.isfinite(out_ff).all()
    assert torch.equal(out_zero, out_ff)
    if math.isinf(sink_val) and sink_val > 0:
        assert torch.all(out_ff == 0.0)


@requires_sm120
@torch.inference_mode()
def test_paged_msa_ps64_unsorted_partial_block_and_0xff_tails() -> None:
    """MSA block-sparse page_size=64 with unsorted q2k_indices must clamp OOB subpage & mask 0xFF."""
    device = torch.device("cuda")
    hq, hkv, d, ps = 16, 1, 128, 64
    table_w = 5  # 269 tokens => pages 0..4; block 2 owns only page 4 (page 5 is OOB!)
    num_pages = 6
    gen = torch.Generator(device=device).manual_seed(555)
    q = (torch.randn((1, hq, d), device=device, generator=gen) * 0.2).bfloat16()
    k = (torch.randn((num_pages, ps, hkv, d), device=device, generator=gen) * 0.2).to(
        torch.float8_e4m3fn
    )
    v = (torch.randn((num_pages, ps, hkv, d), device=device, generator=gen) * 0.2).to(
        torch.float8_e4m3fn
    )
    out = torch.empty_like(q)
    table = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.int32, device=device)
    lengths = torch.tensor([269], dtype=torch.int32, device=device)
    cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    q2k = torch.full((hkv, 1, 16), -1, dtype=torch.int32, device=device)
    q2k[0, 0, 0] = 2  # partial last block placed before last_j!
    q2k[0, 0, 1] = 1
    q2k[0, 0, 2] = 0
    ones = torch.ones((1,), dtype=torch.float32, device=device)

    caps = paged.Caps(
        device=device,
        mode="decode",
        dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=ps,
        max_total_q=1,
        max_batch=1,
        max_page_table_width=table_w,
        max_work_items=256,
        max_partial_rows=256,
        num_cache_pages=num_pages,
        use_cuda_graph=False,
        msa_block_sparse=True,
    )
    inv = paged.invocation_from_tensors(
        caps,
        q=q,
        k_cache=k,
        v_cache=v,
        output=out,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        q2k_indices=q2k,
        k_descale=ones,
        v_descale=ones,
        window_left=-1,
    )
    plan = paged.plan(caps, invocation=inv)
    scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    ]
    args = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        output=out,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        q2k_indices=q2k,
        k_descale=ones,
        v_descale=ones,
        scratch=scratch,
        window_left=-1,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:

        def prep(state):
            b = state.bind(**args)
            return PreparedCall(
                run=lambda: state.run(b), output=out, owners=(scratch, b)
            )

        session.prepare((plan.request(name="msa-ps64-unsorted", prepare_call=prep),))

    binding = paged.bind(plan, **args)

    def _run_with(byte_val: int) -> torch.Tensor:
        k.view(torch.uint8)[4, 13:] = byte_val
        v.view(torch.uint8)[4, 13:] = byte_val
        k.view(torch.uint8)[5] = byte_val
        v.view(torch.uint8)[5] = byte_val
        out.zero_()
        paged.run(binding=binding, plan=plan)
        torch.cuda.synchronize()
        return out.clone()

    out_zero = _run_with(0x00)
    out_ff = _run_with(0xFF)
    assert torch.isfinite(out_ff).all()
    assert torch.equal(out_zero, out_ff)


@requires_sm120
@pytest.mark.parametrize(
    "kv_dtype",
    [
        pytest.param(torch.bfloat16, id="bf16"),
        pytest.param(torch.float8_e4m3fn, id="fp8"),
    ],
)
@torch.inference_mode()
def test_paged_extend_generic_unaligned_window_tight_page_table_and_0xff_kv(
    kv_dtype: torch.dtype,
) -> None:
    """forward_extend_generic non-TMA cp.async must skip mPageTable for rows >= valid_rows.

    Pair with ``PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck``
    to verify zero out-of-bounds ``mPageTable`` reads on the tight ``table_w`` allocation.
    """
    device = torch.device("cuda")
    hq, hkv, d, ps = 8, 1, 128, 64
    group_size = hq // hkv
    q_len = 16
    cache_len = 250  # ceil(250 / 64) = 4 pages; slots [58..63] of page 3 are tail
    window_left = 123  # request window_start = 250 - 16 - 123 = 111 (mid-page 1)
    table_w = math.ceil(cache_len / ps)
    assert table_w == 4
    num_pages = table_w + 1  # extra unmapped page 4 for poisoning
    gen = torch.Generator(device=device).manual_seed(777)

    q = (torch.randn((q_len, hq, d), device=device, generator=gen) * 0.2).bfloat16()
    k = (torch.randn((num_pages, ps, hkv, d), device=device, generator=gen) * 0.2).to(
        kv_dtype
    )
    v = (torch.randn((num_pages, ps, hkv, d), device=device, generator=gen) * 0.2).to(
        kv_dtype
    )
    out = torch.empty_like(q)
    table = torch.arange(table_w, dtype=torch.int32, device=device).view(1, table_w)
    lengths = torch.tensor([cache_len], dtype=torch.int32, device=device)
    cu = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    descale = (
        torch.ones((1, hkv), dtype=torch.float32, device=device)
        if kv_dtype == torch.float8_e4m3fn
        else None
    )

    caps = paged.Caps(
        device=device,
        mode="extend",
        dtype=torch.bfloat16,
        kv_dtype=kv_dtype,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=ps,
        max_total_q=q_len,
        max_batch=1,
        max_page_table_width=table_w,
        max_work_items=256,
        max_partial_rows=0,
        num_cache_pages=num_pages,
        use_cuda_graph=False,
        copy_runtime_metadata=False,
    )
    inv = {
        **dict(
            paged.invocation_from_tensors(
                caps,
                q=q,
                k_cache=k,
                v_cache=v,
                output=out,
                page_table=table,
                cache_seqlens=lengths,
                cu_seqlens_q=cu,
                k_descale=descale,
                v_descale=descale,
            )
        ),
        "window_left": window_left,
    }
    declaration = paged.plan(caps, invocation=inv)
    scratch = [
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in declaration.scratch_specs()
    ]
    args = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        output=out,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        k_descale=descale,
        v_descale=descale,
        scratch=scratch,
        window_left=window_left,
    )

    req_name = f"extend-win-0xff-{kv_dtype}"
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:

        def prep(state):
            b = state.bind(**args)
            return PreparedCall(
                run=lambda: state.run(b), output=out, owners=(scratch, b)
            )

        result = session.prepare(
            (declaration.request(name=req_name, prepare_call=prep),)
        )
        try:
            plan = result.plans[req_name]
            binding = paged.bind(plan, **args)
            state = require_prepared(plan, "attention.gqa")
            launchers = state.programs[variant_key(binding)]
            kernel, traits = launchers.forward_kernel, launchers.traits

            # Confirm execution hits forward_extend_generic's non-TMA cp.async path
            # with an unaligned window start whose tail tile crosses past table_w.
            assert isinstance(kernel, ExtendForwardKernel)
            assert not binding.scratch.plan.split_kv
            assert not kernel.use_paged_k_tma
            assert not kernel.use_paged_v_tma
            assert not kernel.use_kv_repack

            packed_qo_len = q_len * group_size
            last_packed_start = (
                (packed_qo_len - 1) // traits.cta_tile_q
            ) * traits.cta_tile_q
            last_tile_first_q = last_packed_start // group_size
            last_tile_window_start = max(
                0, cache_len - q_len + last_tile_first_q - window_left
            )
            step = kernel.stage_tile_rows
            assert last_tile_window_start % ps != 0
            num_tiles = (cache_len - last_tile_window_start + step - 1) // step
            last_tile_base = last_tile_window_start + (num_tiles - 1) * step
            assert last_tile_base < cache_len
            assert last_tile_base + step > table_w * ps

            window_start = max(0, cache_len - q_len - window_left)
            assert window_start % ps != 0

            def _poison_outside_window(byte_val: int) -> None:
                k_u8 = k.view(torch.uint8)
                v_u8 = v.view(torch.uint8)
                for pos in range(window_start):
                    p = int(table[0, pos // ps])
                    k_u8[p, pos % ps] = byte_val
                    v_u8[p, pos % ps] = byte_val
                tail_page = int(table[0, (cache_len - 1) // ps])
                tail_off = cache_len % ps
                if tail_off != 0:
                    k_u8[tail_page, tail_off:] = byte_val
                    v_u8[tail_page, tail_off:] = byte_val
                k_u8[table_w:] = byte_val
                v_u8[table_w:] = byte_val

            def _run_with(byte_val: int) -> torch.Tensor:
                _poison_outside_window(byte_val)
                out.zero_()
                paged.run(binding=binding, plan=plan)
                torch.cuda.synchronize()
                return out.clone()

            out_zero = _run_with(0x00)
            ref, _ = paged_attention_reference(
                q,
                k,
                v,
                table,
                lengths,
                cu,
                k_descale=descale,
                v_descale=descale,
                causal=True,
                window_left=window_left,
            )
            max_err = (out_zero - ref).abs().float().max().item()
            assert max_err <= (0.03 if kv_dtype == torch.float8_e4m3fn else 0.02)

            out_ff = _run_with(0xFF)
            assert torch.isfinite(out_ff).all()
            assert torch.equal(out_zero, out_ff)
        finally:
            result.close()


@requires_sm120
@torch.inference_mode()
def test_nvfp4_and_h24_mla_0xff_reclaimed_page_tails() -> None:
    """Verify NVFP4 paged_decode (with private tails), paged_nvfp4, and H24 MLA against 0xFF tails."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(909)

    # 1. paged_decode NVFP4 with private tail page + page_size=64 + D=256
    hq, hkv, d, ps, batch, table_w = 24, 4, 256, 64, 2, 4
    num_pages = batch * table_w + 2
    kc = torch.randint(
        0, 16, (num_pages, ps, hkv, d // 2), dtype=torch.uint8, device=device
    )
    ks = torch.full(
        (num_pages, ps, hkv, d // 16), 0x38, dtype=torch.uint8, device=device
    )
    vc = torch.randint(
        0, 16, (num_pages, ps, hkv, d // 2), dtype=torch.uint8, device=device
    )
    vs = torch.full(
        (num_pages, ps, hkv, d // 16), 0x38, dtype=torch.uint8, device=device
    )
    tk = torch.randint(
        0, 16, (batch, ps, hkv, d // 2), dtype=torch.uint8, device=device
    )
    tks = torch.full((batch, ps, hkv, d // 16), 0x38, dtype=torch.uint8, device=device)
    tv = torch.randint(
        0, 16, (batch, ps, hkv, d // 2), dtype=torch.uint8, device=device
    )
    tvs = torch.full((batch, ps, hkv, d // 16), 0x38, dtype=torch.uint8, device=device)
    q = (torch.randn((batch, hq, d), device=device, generator=gen) * 0.1).bfloat16()
    out = torch.empty_like(q)
    table = torch.arange(batch * table_w, dtype=torch.int32, device=device).view(
        batch, table_w
    )
    lengths = torch.tensor([ps + 7, ps * 2 + 13], dtype=torch.int32, device=device)
    cu = torch.arange(batch + 1, dtype=torch.int32, device=device)

    caps_dec = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=ps,
        max_batch=batch,
        max_q_per_req=1,
        window_left=-1,
        has_sinks=False,
        causal=True,
        kv_dtype="nvfp4_4o6k",
        tail_pages_per_request=1,
    )
    plan_dec = paged_decode.plan(caps_dec)
    scratch_dec = [
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in plan_dec.scratch_specs()
    ]
    args_dec = dict(
        q=q,
        k_cache=kc,
        k_scales=ks,
        v_cache=vc,
        v_scales=vs,
        page_table=table,
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        output=out,
        scratch=scratch_dec,
        tail_k_cache=tk,
        tail_k_scales=tks,
        tail_v_cache=tv,
        tail_v_scales=tvs,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:

        def prep_dec(state):
            b = state.bind(plan=plan_dec, **args_dec)
            return PreparedCall(
                run=lambda: state.run(b), output=out, owners=(scratch_dec, b)
            )

        session.prepare(
            (plan_dec.request(name="nvfp4-dec-0xff", prepare_call=prep_dec),)
        )

    bind_dec = paged_decode.bind(plan_dec, **args_dec)

    def _fill_dec(bval: int) -> torch.Tensor:
        for r in range(batch):
            L = int(lengths[r])
            lp, off = (L - 1) // ps, L - ((L - 1) // ps) * ps
            p = int(table[r, lp])
            for t in (kc, ks, vc, vs):
                t[p, off:] = bval
            for t in (tk, tks, tv, tvs):
                t[r, off:] = bval
            for col in range(lp + 1, table_w):
                up = int(table[r, col])
                for t in (kc, ks, vc, vs):
                    t[up] = bval
        out.zero_()
        paged_decode.run(bind_dec)
        torch.cuda.synchronize()
        return out.clone()

    dec_zero = _fill_dec(0x00)
    dec_ff = _fill_dec(0xFF)
    assert torch.isfinite(dec_ff).all()
    assert torch.equal(dec_zero, dec_ff)

    # 2. paged_nvfp4 prefill with window_left=100 + page_size=64 + D=128
    hq2, hkv2, d2, qlen2, win2 = 16, 2, 128, 37, 100
    kc2 = torch.randint(
        0, 16, (num_pages, ps, hkv2, d2 // 2), dtype=torch.uint8, device=device
    )
    ks2 = torch.full(
        (num_pages, ps, hkv2, d2 // 16), 0x38, dtype=torch.uint8, device=device
    )
    vc2 = torch.randint(
        0, 16, (num_pages, ps, hkv2, d2 // 2), dtype=torch.uint8, device=device
    )
    vs2 = torch.full(
        (num_pages, ps, hkv2, d2 // 16), 0x38, dtype=torch.uint8, device=device
    )
    q2 = (
        torch.randn((batch * qlen2, hq2, d2), device=device, generator=gen) * 0.1
    ).bfloat16()
    out2 = torch.empty_like(q2)
    lengths2 = torch.tensor([ps + 13, ps * 2 + 29], dtype=torch.int32, device=device)
    cu2 = torch.arange(batch + 1, dtype=torch.int32, device=device) * qlen2
    caps_pf = paged_nvfp4.Caps(
        device=device,
        kv_format="nvfp4_4o6k",
        num_q_heads=hq2,
        num_kv_heads=hkv2,
        head_dim_qk=d2,
        head_dim_vo=d2,
        page_size=ps,
        max_batch=batch,
        max_q_per_req=qlen2,
        window_left=win2,
        causal=True,
        has_sinks=False,
    )
    plan_pf = paged_nvfp4.plan(caps_pf)
    scratch_pf = [
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in plan_pf.scratch_specs()
    ]
    args_pf = dict(
        q=q2,
        k_cache=kc2,
        k_scales=ks2,
        v_cache=vc2,
        v_scales=vs2,
        page_table=table,
        cache_seqlens=lengths2,
        cu_seqlens_q=cu2,
        output=out2,
        scratch=scratch_pf,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:

        def prep_pf(state):
            b = state.bind(plan=plan_pf, **args_pf)
            return PreparedCall(
                run=lambda: state.run(b), output=out2, owners=(scratch_pf, b)
            )

        session.prepare((plan_pf.request(name="nvfp4-pf-0xff", prepare_call=prep_pf),))

    bind_pf = paged_nvfp4.bind(plan_pf, **args_pf)

    def _fill_pf(bval: int) -> torch.Tensor:
        for r in range(batch):
            L = int(lengths2[r])
            lp, off = (L - 1) // ps, L - ((L - 1) // ps) * ps
            p = int(table[r, lp])
            for t in (kc2, ks2, vc2, vs2):
                t[p, off:] = bval
            for col in range(lp + 1, table_w):
                up = int(table[r, col])
                for t in (kc2, ks2, vc2, vs2):
                    t[up] = bval
            wlo = max(0, L - qlen2 - win2)
            for pos in range(wlo):
                wp, woff = int(table[r, pos // ps]), pos % ps
                for t in (kc2, ks2, vc2, vs2):
                    t[wp, woff] = bval
        out2.zero_()
        paged_nvfp4.run(bind_pf)
        torch.cuda.synchronize()
        return out2.clone()

    pf_zero = _fill_pf(0x00)
    pf_ff = _fill_pf(0xFF)
    assert torch.isfinite(pf_ff).all()
    assert torch.equal(pf_zero, pf_ff)

    # 3. Native SM120 H24 MLA prefill (split & single-pass) with 0xFF in slot 0 & unused slots
    traits_h24 = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    for rows in (32, 136):
        swa_cache = pack_deepseek_v41_cache_reference(
            (torch.randn((256, 512), device=device, generator=gen) * 0.2).bfloat16(),
            page_size=ps,
            cache_kind="swa",
        )
        idx_cache = pack_deepseek_v41_cache_reference(
            (torch.randn((512, 512), device=device, generator=gen) * 0.2).bfloat16(),
            page_size=ps,
            cache_kind="indexed",
        )
        qh = (
            torch.randn((rows, 24, 512), device=device, generator=gen) * 0.2
        ).bfloat16()
        sink_h = (
            torch.randn((24,), device=device, dtype=torch.float32, generator=gen) * 0.1
        )
        swa_idx = torch.full((rows, 128), -1, dtype=torch.int32, device=device)
        swa_idx[:, :37] = torch.arange(1, 38, dtype=torch.int32, device=device)
        swa_len = torch.full((rows,), 37, dtype=torch.int32, device=device)
        idx_idx = torch.full((rows, 256), -1, dtype=torch.int32, device=device)
        idx_idx[:, :73] = torch.arange(1, 74, dtype=torch.int32, device=device)
        idx_len = torch.full((rows,), 73, dtype=torch.int32, device=device)

        def _run_h24(bval: int) -> torch.Tensor:
            s = swa_cache.view(-1, 528)
            i = idx_cache.view(-1, 288)
            s[0] = bval
            s[38:] = bval
            i[0] = bval
            i[74:] = bval
            o, _ = run_unified_prefill(
                q=qh,
                kv_cache=swa_cache,
                topk_indices=swa_idx,
                topk_length=swa_len,
                extra_kv_cache=idx_cache,
                extra_indices=idx_idx,
                extra_topk_length=idx_len,
                attn_sink=sink_h,
                sm_scale=1.0 / math.sqrt(512.0),
                traits_override=traits_h24,
                page_block_size=ps,
                extra_page_block_size=ps,
                use_h24=True,
            )
            torch.cuda.synchronize()
            return o.clone()

        h24_zero = _run_h24(0x00)
        h24_ff = _run_h24(0xFF)
        assert torch.isfinite(h24_ff).all()
        assert torch.equal(h24_zero, h24_ff)
