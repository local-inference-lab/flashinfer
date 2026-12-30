from __future__ import annotations

import math

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from benchmarks.experimental.b12x.benchmark_paged_attention import (
    _capture_backend_graph,
    _make_uniform_paged_inputs,
    _quantize_paged_kv_cache_global_e4m3,
)
from b12x.attention.paged.reference import paged_attention_reference
from b12x.attention.paged._forward import _build_extend_forward_kernel
from b12x.attention.paged.traits import select_paged_forward_traits_from_plan
from b12x.attention._shared.contiguous.api import clear_attention_caches
from b12x.attention.paged._forward import paged_attention_forward
from b12x.attention.paged._scratch import (
    B12XPagedAttentionScratchCaps,
    plan_paged_attention_scratch,
)
from b12x.attention.paged.planner import create_paged_plan

from b12x.testing.reference.helpers import require_b12x
from b12x.testing.reference.paged_attention_helpers import quantize_paged_kv_cache_e4m3
from .test_attention_paged_planner import _make_inputs


_ALLOCATOR_COUNTERS = (
    "allocation.all.allocated",
    "allocation.all.freed",
    "segment.all.allocated",
    "segment.all.freed",
    "num_alloc_retries",
    "num_ooms",
)


def _allocator_counters(device: torch.device) -> dict[str, int]:
    stats = torch.cuda.memory_stats(device)
    return {name: int(stats.get(name, 0)) for name in _ALLOCATOR_COUNTERS}


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    a_f = a.to(torch.float32).reshape(-1)
    b_f = b.to(torch.float32).reshape(-1)
    return torch.nn.functional.cosine_similarity(a_f, b_f, dim=0).item()


class _PagedScratchHarness:
    def __init__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        mode: str,
    ) -> None:
        self.q = q
        self.k_cache = k_cache
        self.v_cache = v_cache
        self.mode = mode
        self.plan = None
        self._scratch_plan = None
        self._scratch = None
        self._prepare_kwargs = {}
        self._page_table = None
        self._cache_seqlens = None
        self._cu_seqlens_q = None

    def prepare(
        self,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        **kwargs,
    ) -> None:
        self.plan = create_paged_plan(
            self.q,
            self.k_cache,
            self.v_cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            mode=self.mode,
            **kwargs,
        )
        self._scratch_plan = plan_paged_attention_scratch(
            B12XPagedAttentionScratchCaps(
                device=self.q.device,
                mode=self.mode,
                dtype=self.q.dtype,
                kv_dtype=self.k_cache.dtype,
                num_q_heads=self.q.shape[1],
                num_kv_heads=self.k_cache.shape[2],
                head_dim_qk=self.q.shape[2],
                head_dim_vo=self.v_cache.shape[3],
                page_size=self.k_cache.shape[1],
                max_total_q=self.plan.total_q,
                max_batch=page_table.shape[0],
                max_page_table_width=page_table.shape[1],
                max_work_items=max(self.plan.new_batch_size, 1),
                max_partial_rows=self.plan.total_num_partial_rows,
                num_cache_pages=self.k_cache.shape[0],
            )
        )
        self._scratch = tuple(
            torch.empty(shape, dtype=dtype, device=self.q.device)
            for shape, dtype in self._scratch_plan.shapes_and_dtypes()
        )
        self._prepare_kwargs = dict(kwargs)
        self._page_table = page_table
        self._cache_seqlens = cache_seqlens
        self._cu_seqlens_q = cu_seqlens_q

    def run(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        output: torch.Tensor,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
        attention_sink_bias: torch.Tensor | None = None,
        relative_attention_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._scratch_plan is not None
        assert self._scratch is not None
        binding = self._scratch_plan.bind(
            scratch=self._scratch,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            output=output,
            page_table=self._page_table,
            cache_seqlens=self._cache_seqlens,
            cu_seqlens_q=self._cu_seqlens_q,
            active_total_q=q.shape[0],
            k_descale=k_descale,
            v_descale=v_descale,
            attention_sink_bias=attention_sink_bias,
            relative_attention_bias=relative_attention_bias,
            **self._prepare_kwargs,
        )
        self.plan = binding.scratch.plan
        return paged_attention_forward(binding=binding)


def _make_workspace(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    mode: str,
) -> _PagedScratchHarness:
    return _PagedScratchHarness(q, k_cache, v_cache, mode=mode)


def _run_decode_graph_check(
    *,
    batch: int = 8,
    cache_seqlen: int,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    (
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        capture_page_table,
        capture_cache_seqlens,
        cu_seqlens_q,
    ) = _make_uniform_paged_inputs(
        batch=batch,
        q_seqlen=1,
        cache_seqlen=cache_seqlen,
        capture_cache_seqlen=None,
        page_size=64,
        q_heads=8,
        kv_heads=1,
        head_dim=256,
        dtype=torch.bfloat16,
        seed=1,
    )
    k_fp8, v_fp8, k_descale, v_descale, k_scale, v_scale = (
        _quantize_paged_kv_cache_global_e4m3(
            k_cache,
            v_cache,
            batch=batch,
            kv_heads=1,
        )
    )
    backend = _capture_backend_graph(
        q=q,
        k_cache=k_fp8,
        v_cache=v_fp8,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        capture_page_table=capture_page_table,
        capture_cache_seqlens=capture_cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        fixed_split_pages=None,
        k_descale=k_descale,
        v_descale=v_descale,
        warmup=1,
        graph_ctas_per_sm=None,
        window_left=-1,
    )
    backend.graph.replay()
    torch.cuda.synchronize()
    reference, _ = paged_attention_reference(
        q,
        k_fp8,
        v_fp8,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        k_descale=k_descale,
        v_descale=v_descale,
        causal=True,
    )
    return backend.output, reference, backend.plan_desc


def _run_decode_reference_check(
    *,
    batch: int = 8,
    cache_seqlen: int,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    (
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        capture_page_table,
        capture_cache_seqlens,
        cu_seqlens_q,
    ) = _make_uniform_paged_inputs(
        batch=batch,
        q_seqlen=1,
        cache_seqlen=cache_seqlen,
        capture_cache_seqlen=None,
        page_size=64,
        q_heads=8,
        kv_heads=1,
        head_dim=256,
        dtype=torch.bfloat16,
        seed=1,
    )
    k_fp8, v_fp8, k_descale, v_descale, _k_scale, _v_scale = (
        _quantize_paged_kv_cache_global_e4m3(
            k_cache,
            v_cache,
            batch=batch,
            kv_heads=1,
        )
    )
    backend = _capture_backend_graph(
        q=q,
        k_cache=k_fp8,
        v_cache=v_fp8,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        capture_page_table=capture_page_table,
        capture_cache_seqlens=capture_cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        fixed_split_pages=None,
        k_descale=k_descale,
        v_descale=v_descale,
        warmup=1,
        graph_ctas_per_sm=None,
        window_left=-1,
    )
    backend.graph.replay()
    torch.cuda.synchronize()
    ref_out, _ref_lse = paged_attention_reference(
        q,
        k_fp8,
        v_fp8,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        k_descale=k_descale,
        v_descale=v_descale,
        causal=True,
    )
    return backend.output, ref_out, backend.plan_desc


@torch.inference_mode()
def test_paged_forward_matches_reference_decode_short_context() -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[1, 1, 1],
        cache_seqlens=[64, 128, 192],
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="decode")
    workspace.prepare(page_table, cache_seqlens, cu_seqlens_q)
    output, lse_base2 = workspace.run(
        q,
        k_cache,
        v_cache,
        output=torch.empty_like(q),
    )
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.03
    assert (lse_natural - ref_lse).abs().max().item() <= 0.05
    assert _cosine_similarity(output, ref_out) >= 0.99999


@torch.inference_mode()
def test_qwen38_gqa6_head_dim256_decode_matches_reference() -> None:
    """Qwen3.8 full-attention geometry must avoid the H128 GQA6 row fast path."""
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[1],
        cache_seqlens=[128],
        q_heads=24,
        kv_heads=4,
        head_dim_qk=256,
        head_dim_vo=256,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="decode")
    workspace.prepare(
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        disable_split_kv=True,
    )
    output, _lse = workspace.run(
        q,
        k_cache,
        v_cache,
        output=torch.empty_like(q),
    )
    torch.cuda.synchronize()

    ref_out, _ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
    )
    assert (output - ref_out).abs().max().item() <= 0.03
    assert _cosine_similarity(output, ref_out) >= 0.99999


@torch.inference_mode()
def test_paged_forward_matches_reference_decode_dense_page128() -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[1, 1],
        cache_seqlens=[200, 384],
        page_size=128,
        q_heads=64,
        kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="decode")
    workspace.prepare(page_table, cache_seqlens, cu_seqlens_q)
    assert workspace.plan.page_size == 128
    assert workspace.plan.msa_block_sparse is False
    output, lse_base2 = workspace.run(
        q,
        k_cache,
        v_cache,
        output=torch.empty_like(q),
    )
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.03
    assert (lse_natural - ref_lse).abs().max().item() <= 0.05
    assert _cosine_similarity(output, ref_out) >= 0.99999


@torch.inference_mode()
def test_paged_forward_matches_reference_fp8_decode_short_context_batch8() -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[1, 1, 1, 1, 1, 1, 1, 1],
        cache_seqlens=[64, 64, 64, 64, 64, 64, 64, 64],
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    k_fp8, v_fp8, k_descale, v_descale = quantize_paged_kv_cache_e4m3(
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
    )
    workspace = _make_workspace(q, k_fp8, v_fp8, mode="decode")
    workspace.prepare(page_table, cache_seqlens, cu_seqlens_q)
    output, lse_base2 = workspace.run(
        q,
        k_fp8,
        v_fp8,
        output=torch.empty_like(q),
        k_descale=k_descale,
        v_descale=v_descale,
    )
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_fp8,
        v_fp8,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        k_descale=k_descale,
        v_descale=v_descale,
        causal=True,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.05
    assert (lse_natural - ref_lse).abs().max().item() <= 0.08
    assert _cosine_similarity(output, ref_out) >= 0.999


@torch.inference_mode()
def test_paged_forward_matches_reference_decode_with_sliding_window_and_sink() -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[1, 1, 1],
        cache_seqlens=[128, 192, 256],
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    window_left = 80
    attention_sink_bias = torch.linspace(
        -0.2, 0.2, q.shape[1], dtype=torch.float32, device=q.device
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="decode")
    workspace.prepare(page_table, cache_seqlens, cu_seqlens_q, window_left=window_left)
    output, lse_base2 = workspace.run(
        q,
        k_cache,
        v_cache,
        output=torch.empty_like(q),
        attention_sink_bias=attention_sink_bias,
    )
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
        window_left=window_left,
        attention_sink_bias=attention_sink_bias,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.03
    assert (lse_natural - ref_lse).abs().max().item() <= 0.05
    assert _cosine_similarity(output, ref_out) >= 0.99999


@torch.inference_mode()
def test_paged_forward_matches_reference_decode_with_relative_bias() -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[1, 1, 1],
        cache_seqlens=[128, 256, 384],
        page_size=128,
        q_heads=8,
        kv_heads=1,
        head_dim_qk=128,
        head_dim_vo=128,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    relative_attention_bias = torch.randn(
        q.shape[0],
        q.shape[1],
        1024,
        dtype=q.dtype,
        device=q.device,
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="decode")
    workspace.prepare(page_table, cache_seqlens, cu_seqlens_q)
    output, lse_base2 = workspace.run(
        q,
        k_cache,
        v_cache,
        output=torch.empty_like(q),
        relative_attention_bias=relative_attention_bias,
    )
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
        relative_attention_bias=relative_attention_bias,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.03
    assert (lse_natural - ref_lse).abs().max().item() <= 0.05
    assert _cosine_similarity(output, ref_out) >= 0.99999


@pytest.mark.parametrize("relative_extent", [1, 96, 1024])
@torch.inference_mode()
def test_paged_forward_extend_biases_only_keys_within_the_extent(
    relative_extent: int,
) -> None:
    """Unwindowed extend skips key fragments at or beyond the extent from
    every row; the contexts span many such fragments and the biased band."""
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[40, 24, 1],
        cache_seqlens=[1200, 700, 97],
        page_size=128,
        q_heads=12,
        kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    relative_attention_bias = (
        torch.randn(q.shape[0], q.shape[1], relative_extent, device=q.device) * 2.0
    ).to(q.dtype)
    workspace = _make_workspace(q, k_cache, v_cache, mode="extend")
    workspace.prepare(page_table, cache_seqlens, cu_seqlens_q)
    output, _ = workspace.run(
        q,
        k_cache,
        v_cache,
        output=torch.empty_like(q),
        relative_attention_bias=relative_attention_bias,
    )
    torch.cuda.synchronize()

    ref_out, _ = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
        relative_attention_bias=relative_attention_bias,
    )
    plain_out, _ = paged_attention_reference(
        q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, causal=True
    )
    assert (output - ref_out).abs().max().item() <= 0.03
    assert (output - plain_out).abs().max().item() > 0.1


@pytest.mark.parametrize(("mode", "q_seqlen"), [("decode", 1), ("extend", 6)])
@torch.inference_mode()
def test_paged_forward_large_relative_bias_is_numerically_stable(
    mode: str,
    q_seqlen: int,
) -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[q_seqlen],
        cache_seqlens=[222],
        page_size=128,
        q_heads=8,
        kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    combined_cache = torch.empty(
        k_cache.shape[0],
        2,
        *k_cache.shape[1:],
        dtype=k_cache.dtype,
        device=k_cache.device,
    )
    combined_cache[:, 0].copy_(k_cache)
    combined_cache[:, 1].copy_(v_cache)
    k_cache, v_cache = combined_cache.unbind(dim=1)

    bias_generator = torch.Generator(device=q.device).manual_seed(17)
    relative_attention_bias = (
        torch.randn(
            q.shape[0],
            q.shape[1],
            512,
            dtype=torch.float32,
            device=q.device,
            generator=bias_generator,
        )
        .mul_(1.0e9)
        .to(q.dtype)
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode=mode)
    workspace.prepare(
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        disable_split_kv=True,
        window_left=511,
    )
    output, lse_base2 = workspace.run(
        q,
        k_cache,
        v_cache,
        output=torch.empty_like(q),
        relative_attention_bias=relative_attention_bias,
    )
    torch.cuda.synchronize()

    ref_out, _ = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
        window_left=511,
        relative_attention_bias=relative_attention_bias,
    )
    assert torch.isfinite(output).all().item()
    assert torch.isfinite(lse_base2).all().item()
    torch.testing.assert_close(
        output.to(torch.float32),
        ref_out.to(torch.float32),
        atol=3e-2,
        rtol=3e-2,
    )
    assert _cosine_similarity(output, ref_out) >= 0.99999


@pytest.mark.parametrize(
    ("kv_heads", "window_left", "relative_extent"),
    [
        (1, -1, 1024),
        (2, 511, 512),
    ],
)
@torch.inference_mode()
def test_paged_forward_decode_graph_replays_with_relative_bias(
    kv_heads: int,
    window_left: int,
    relative_extent: int,
) -> None:
    require_b12x()
    clear_attention_caches()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[1],
        cache_seqlens=[384],
        page_size=128,
        q_heads=8,
        kv_heads=kv_heads,
        head_dim_qk=128,
        head_dim_vo=128,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    max_page_table_width = 8192
    capture_page_table = torch.empty(
        (1, max_page_table_width),
        dtype=page_table.dtype,
        device=page_table.device,
    )
    capture_page_table.copy_(page_table[:, -1:])
    capture_page_table[:, : page_table.shape[1]].copy_(page_table)
    page_table = capture_page_table
    relative_attention_bias = torch.randn(
        1,
        q.shape[1],
        relative_extent,
        dtype=q.dtype,
        device=q.device,
    )
    scratch_plan = plan_paged_attention_scratch(
        B12XPagedAttentionScratchCaps(
            device=q.device,
            mode="decode",
            dtype=q.dtype,
            kv_dtype=k_cache.dtype,
            num_q_heads=q.shape[1],
            num_kv_heads=k_cache.shape[2],
            head_dim_qk=q.shape[2],
            head_dim_vo=v_cache.shape[3],
            page_size=k_cache.shape[1],
            max_total_q=1,
            max_batch=1,
            max_page_table_width=max_page_table_width,
            max_work_items=512,
            max_partial_rows=0,
            num_cache_pages=max_page_table_width,
            use_cuda_graph=True,
            copy_runtime_metadata=True,
        )
    )
    scratch_plan.prepare_decode_graph_replay_state(
        batch=1,
        total_q_capacity=1,
        max_page_table_width=max_page_table_width,
        max_cache_page_count=max_page_table_width,
        window_left=window_left,
    )
    (scratch_spec,) = scratch_plan.scratch_specs()
    scratch = torch.empty(
        scratch_spec.shape,
        dtype=scratch_spec.dtype,
        device=scratch_spec.device,
    )
    output = torch.empty_like(q)

    def bind():
        return scratch_plan.bind(
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            output=output,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            disable_split_kv=True,
            window_left=window_left,
            active_total_q=1,
            relative_attention_bias=relative_attention_bias,
        )

    bind().run()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        binding = bind()
        binding.run()

    for cache_seqlen in range(1, 385):
        cache_seqlens.fill_(cache_seqlen)
        graph.replay()
    torch.cuda.synchronize()

    ref_out, _ = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
        window_left=window_left,
        relative_attention_bias=relative_attention_bias,
    )
    assert binding.scratch.plan.split_kv is False
    assert torch.allclose(
        output.to(torch.float32),
        ref_out.to(torch.float32),
        atol=3e-2,
        rtol=3e-2,
    )
    assert _cosine_similarity(output, ref_out) >= 0.99999


@torch.inference_mode()
def test_paged_forward_matches_reference_decode_mimo_gqa_shape_with_sliding_window_and_sink() -> (
    None
):
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[1, 1, 1],
        cache_seqlens=[128, 192, 256],
        q_heads=64,
        kv_heads=8,
        head_dim_qk=192,
        head_dim_vo=128,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    window_left = 80
    attention_sink_bias = torch.linspace(
        -0.2, 0.2, q.shape[1], dtype=torch.float32, device=q.device
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="decode")
    workspace.prepare(page_table, cache_seqlens, cu_seqlens_q, window_left=window_left)
    output, lse_base2 = workspace.run(
        q,
        k_cache,
        v_cache,
        output=torch.empty(
            q.shape[0], q.shape[1], v_cache.shape[3], dtype=q.dtype, device=q.device
        ),
        attention_sink_bias=attention_sink_bias,
    )
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
        window_left=window_left,
        attention_sink_bias=attention_sink_bias,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.02
    assert (lse_natural - ref_lse).abs().max().item() <= 0.03
    assert _cosine_similarity(output, ref_out) >= 0.9999


@torch.inference_mode()
def test_paged_forward_attention_sink_affects_denominator_only() -> None:
    require_b12x()
    q_heads = 8
    kv_heads = 1
    head_dim = 256
    page_size = 64
    q = torch.zeros((1, q_heads, head_dim), dtype=torch.bfloat16, device="cuda")
    k_cache = torch.zeros(
        (1, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda"
    )
    v_cache = torch.zeros(
        (1, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda"
    )
    v_cache[:, 0, :, :].fill_(1.0)
    page_table = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    cache_seqlens = torch.ones((1,), dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    attention_sink_bias = torch.full(
        (q_heads,), math.log(3.0), dtype=torch.float32, device="cuda"
    )

    workspace = _make_workspace(q, k_cache, v_cache, mode="decode")
    workspace.prepare(page_table, cache_seqlens, cu_seqlens_q)
    output, lse_base2 = workspace.run(
        q,
        k_cache,
        v_cache,
        output=torch.empty_like(q),
        attention_sink_bias=attention_sink_bias,
    )
    torch.cuda.synchronize()

    expected_output = torch.full_like(output, 0.25)
    expected_lse = torch.full(
        (1, q_heads), math.log(4.0), dtype=torch.float32, device="cuda"
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - expected_output).abs().max().item() <= 0.002
    assert (lse_natural - expected_lse).abs().max().item() <= 0.002


@torch.inference_mode()
def test_paged_forward_native_fp8_qkv_matches_reference_fp8_decode_short_context_batch8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_b12x()
    monkeypatch.setenv("B12X_TURBO_ATTN", "1")
    output, ref_out, _plan_desc = _run_decode_reference_check(cache_seqlen=64)
    assert (output - ref_out).abs().max().item() <= 0.02
    assert _cosine_similarity(output, ref_out) >= 0.995


@torch.inference_mode()
def test_paged_forward_matches_reference_without_split_bf16_extend() -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[6, 5],
        cache_seqlens=[64, 64],
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="extend")
    workspace.prepare(
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        disable_split_kv=True,
    )
    output, lse_base2 = workspace.run(q, k_cache, v_cache, output=torch.empty_like(q))
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.03
    assert (lse_natural - ref_lse).abs().max().item() <= 0.05
    assert _cosine_similarity(output, ref_out) >= 0.99999


@torch.inference_mode()
def test_paged_forward_bf16_extend_dual_tma_tail_matches_reference() -> None:
    """Replay the one-stage BF16 K/V TMA specialization as a serving graph."""
    require_b12x()
    device = torch.device("cuda")
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[4],
        cache_seqlens=[4096],
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="extend")
    workspace.prepare(
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        disable_split_kv=True,
    )

    traits = select_paged_forward_traits_from_plan(workspace.plan)
    kernel = _build_extend_forward_kernel(
        traits,
        False,
        False,
        workspace.plan.window_left,
        False,
        False,
        False,
        False,
        int(workspace.plan.page_size),
        False,
    )
    assert traits.cta_tile_q == 16
    assert traits.cta_tile_kv == 64
    assert traits.num_warps_q == 1
    assert traits.num_warps_kv == 4
    assert kernel.num_stages == 1
    assert kernel.use_paged_k_tma is True
    assert kernel.use_paged_v_tma is True
    assert kernel.use_paged_kv_tma_fp8_raw_issue is False

    scenario_q = (
        q.clone(),
        q.float().mul(-0.75).add(0.03125).to(torch.bfloat16),
    )
    scenario_k = (
        k_cache.clone(),
        k_cache.float().mul(0.5).add(0.015625).to(torch.bfloat16),
    )
    scenario_v = (
        v_cache.clone(),
        v_cache.float().mul(-0.5).add(0.0625).to(torch.bfloat16),
    )
    assert not torch.equal(scenario_q[0], scenario_q[1])
    assert not torch.equal(scenario_k[0], scenario_k[1])
    assert not torch.equal(scenario_v[0], scenario_v[1])

    metadata = {
        "page_table": page_table,
        "cache_seqlens": cache_seqlens,
        "cu_seqlens_q": cu_seqlens_q,
    }
    metadata_snapshots = {name: tensor.clone() for name, tensor in metadata.items()}

    def install_scenario(index: int) -> None:
        q.copy_(scenario_q[index])
        k_cache.copy_(scenario_k[index])
        v_cache.copy_(scenario_v[index])

    output = torch.empty_like(q)
    assert workspace._scratch_plan is not None
    assert workspace._scratch is not None
    binding = workspace._scratch_plan.bind(
        scratch=workspace._scratch,
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        active_total_q=q.shape[0],
        disable_split_kv=True,
    )
    workspace.plan = binding.scratch.plan

    def run_bound() -> tuple[torch.Tensor, torch.Tensor]:
        return paged_attention_forward(binding=binding)

    install_scenario(0)
    warm_output, warm_lse = run_bound()
    torch.cuda.synchronize(device)
    assert warm_output.data_ptr() == output.data_ptr()
    assert bool(torch.isfinite(warm_lse).all().item())

    with kernel_resolution_guard(
        "BF16 paged dual-TMA serving replay must use the warmed specialization"
    ):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_output, captured_lse = run_bound()

    assert captured_output.data_ptr() == output.data_ptr()
    assert captured_lse.data_ptr() == warm_lse.data_ptr()
    stable_tensors = {
        "q": q,
        "k_cache": k_cache,
        "v_cache": v_cache,
        **metadata,
        "output": output,
        "lse": captured_lse,
        **{
            f"scratch_{index}": tensor
            for index, tensor in enumerate(workspace._scratch)
        },
    }
    stable_addresses = {
        name: tensor.data_ptr() for name, tensor in stable_tensors.items()
    }

    scenario_outputs: list[torch.Tensor] = []
    for index in range(2):
        install_scenario(index)
        ref_out, ref_lse = paged_attention_reference(
            q,
            k_cache,
            v_cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            causal=True,
        )
        torch.cuda.synchronize(device)

        output.fill_(float("nan"))
        captured_lse.fill_(float("nan"))
        torch.cuda.synchronize(device)
        allocator_before = _allocator_counters(device)
        graph.replay()
        torch.cuda.synchronize(device)
        allocator_after = _allocator_counters(device)

        assert allocator_after == allocator_before
        assert {
            name: tensor.data_ptr() for name, tensor in stable_tensors.items()
        } == stable_addresses
        assert bool(torch.isfinite(output).all().item())
        assert bool(torch.isfinite(captured_lse).all().item())
        assert bool((output != 0).any().item())
        torch.testing.assert_close(q, scenario_q[index], rtol=0.0, atol=0.0)
        torch.testing.assert_close(k_cache, scenario_k[index], rtol=0.0, atol=0.0)
        torch.testing.assert_close(v_cache, scenario_v[index], rtol=0.0, atol=0.0)
        for name, tensor in metadata.items():
            torch.testing.assert_close(
                tensor,
                metadata_snapshots[name],
                rtol=0.0,
                atol=0.0,
            )

        lse_natural = captured_lse * math.log(2.0)
        assert (output - ref_out).abs().max().item() <= 0.03
        assert (lse_natural - ref_lse).abs().max().item() <= 0.05
        assert _cosine_similarity(output, ref_out) >= 0.99999
        scenario_outputs.append(output.clone())

    assert not torch.equal(scenario_outputs[0], scenario_outputs[1])


@torch.inference_mode()
def test_paged_forward_matches_reference_extend_dense_page128() -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[6, 5],
        cache_seqlens=[256, 384],
        page_size=128,
        q_heads=64,
        kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="extend")
    workspace.prepare(
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        disable_split_kv=True,
    )
    assert workspace.plan.page_size == 128
    assert workspace.plan.msa_block_sparse is False
    output, lse_base2 = workspace.run(q, k_cache, v_cache, output=torch.empty_like(q))
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.03
    assert (lse_natural - ref_lse).abs().max().item() <= 0.05
    assert _cosine_similarity(output, ref_out) >= 0.99999


@torch.inference_mode()
def test_paged_extend_dense_page128_compile_key_uses_fixed_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_b12x()
    clear_attention_caches()

    import b12x.attention.paged._forward as paged_api

    forward_specs: list[str] = []

    def fake_launch(
        _func,
        *,
        compile_spec,
        compile_args,
        runtime_args,
        compile_kwargs=None,
    ):
        if compile_spec.kernel_id == "attention.paged.forward":
            forward_specs.append(repr(compile_spec))

    monkeypatch.setattr(paged_api, "b12x_launch", fake_launch)

    batch = 4
    page_size = 128
    page_table_width = 4
    num_cache_pages = 64
    max_total_q = 64
    q_heads = 16
    kv_heads = 1
    head_dim = 128
    device = torch.device("cuda")
    dtype = torch.bfloat16

    def make_kv_cache(pages: int) -> tuple[torch.Tensor, torch.Tensor]:
        k_cache = torch.empty(
            pages,
            page_size,
            kv_heads,
            head_dim,
            dtype=dtype,
            device=device,
        )
        v_cache = torch.empty_like(k_cache)
        return k_cache, v_cache

    scratch_plan = plan_paged_attention_scratch(
        B12XPagedAttentionScratchCaps(
            device=device,
            mode="extend",
            dtype=dtype,
            kv_dtype=dtype,
            num_q_heads=q_heads,
            num_kv_heads=kv_heads,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            page_size=page_size,
            max_total_q=max_total_q,
            max_batch=batch,
            max_page_table_width=page_table_width,
            max_work_items=128,
            max_partial_rows=0,
            num_cache_pages=num_cache_pages,
        )
    )
    scratch = tuple(
        torch.empty(shape, dtype=scratch_dtype, device=device)
        for shape, scratch_dtype in scratch_plan.shapes_and_dtypes()
    )

    def make_metadata(
        q_lens: list[int],
        cache_lens: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        total_q = sum(q_lens)
        q = torch.randn(total_q, q_heads, head_dim, dtype=dtype, device=device)
        page_table = torch.empty(
            batch, page_table_width, dtype=torch.int32, device=device
        )
        for req_idx, cache_len in enumerate(cache_lens):
            req_pages = math.ceil(cache_len / page_size)
            assert req_pages <= page_table_width
            page_ids = torch.arange(
                req_idx * page_table_width,
                req_idx * page_table_width + req_pages,
                dtype=torch.int32,
                device=device,
            )
            page_table[req_idx, :req_pages] = page_ids
            page_table[req_idx, req_pages:] = page_ids[-1]
        cache_seqlens = torch.tensor(cache_lens, dtype=torch.int32, device=device)
        cu_seqlens_q = torch.tensor(
            [0, *torch.tensor(q_lens, dtype=torch.int32).cumsum(0).tolist()],
            dtype=torch.int32,
            device=device,
        )
        return q, page_table, cache_seqlens, cu_seqlens_q

    for k_cache, v_cache in (
        make_kv_cache(num_cache_pages),
        make_kv_cache(num_cache_pages + 32),
    ):
        for q_lens, cache_lens in (
            ([3, 2, 1, 4], [129, 130, 131, 132]),
            ([16, 8, 4, 1], [400, 401, 402, 403]),
        ):
            q, page_table, cache_seqlens, cu_seqlens_q = make_metadata(
                q_lens,
                cache_lens,
            )
            output = torch.empty_like(q)
            binding = scratch_plan.bind(
                scratch=scratch,
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                output=output,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                active_total_q=q.shape[0],
            )
            paged_attention_forward(binding=binding)

    assert len(forward_specs) == 4
    assert len(set(forward_specs)) == 1


@torch.inference_mode()
def test_paged_forward_matches_reference_extend_with_sliding_window_and_sink() -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[6, 5],
        cache_seqlens=[320, 384],
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    window_left = 96
    attention_sink_bias = torch.linspace(
        0.1, -0.1, q.shape[1], dtype=torch.float32, device=q.device
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="extend")
    workspace.prepare(
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        disable_split_kv=True,
        window_left=window_left,
    )
    output, lse_base2 = workspace.run(
        q,
        k_cache,
        v_cache,
        output=torch.empty_like(q),
        attention_sink_bias=attention_sink_bias,
    )
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
        window_left=window_left,
        attention_sink_bias=attention_sink_bias,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.03
    assert (lse_natural - ref_lse).abs().max().item() <= 0.05
    assert _cosine_similarity(output, ref_out) >= 0.99999


@torch.inference_mode()
def test_paged_forward_matches_reference_extend_with_relative_bias() -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[6, 5],
        cache_seqlens=[320, 384],
        page_size=128,
        q_heads=8,
        kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    window_left = 511
    relative_attention_bias = torch.randn(
        q.shape[0],
        q.shape[1],
        512,
        dtype=q.dtype,
        device=q.device,
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="extend")
    workspace.prepare(
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        disable_split_kv=True,
        window_left=window_left,
    )
    output, lse_base2 = workspace.run(
        q,
        k_cache,
        v_cache,
        output=torch.empty_like(q),
        relative_attention_bias=relative_attention_bias,
    )
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
        window_left=window_left,
        relative_attention_bias=relative_attention_bias,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.03
    assert (lse_natural - ref_lse).abs().max().item() <= 0.05
    assert _cosine_similarity(output, ref_out) >= 0.99999


@torch.inference_mode()
def test_paged_forward_matches_reference_with_fp8_kv_extend() -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[6, 5],
        cache_seqlens=[2048, 4096],
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    k_fp8, v_fp8, k_descale, v_descale = quantize_paged_kv_cache_e4m3(
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
    )
    workspace = _make_workspace(q, k_fp8, v_fp8, mode="extend")
    workspace.prepare(page_table, cache_seqlens, cu_seqlens_q)
    assert workspace.plan.split_kv is True
    output, lse_base2 = workspace.run(
        q,
        k_fp8,
        v_fp8,
        output=torch.empty_like(q),
        k_descale=k_descale,
        v_descale=v_descale,
    )
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_fp8,
        v_fp8,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        k_descale=k_descale,
        v_descale=v_descale,
        causal=True,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.05
    assert (lse_natural - ref_lse).abs().max().item() <= 0.08
    assert _cosine_similarity(output, ref_out) >= 0.999


@torch.inference_mode()
def test_paged_forward_matches_reference_with_split_fp8_decode() -> None:
    require_b12x()
    output, reference, plan_desc = _run_decode_graph_check(cache_seqlen=512)
    assert plan_desc.endswith(",split")
    assert (output - reference).abs().max().item() <= 0.01
    assert _cosine_similarity(output, reference) >= 0.999


@torch.inference_mode()
def test_paged_forward_native_fp8_qkv_matches_reference_with_split_fp8_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_b12x()
    monkeypatch.setenv("B12X_TURBO_ATTN", "1")
    output, ref_out, plan_desc = _run_decode_reference_check(cache_seqlen=8192)
    assert plan_desc.endswith(",split")
    assert (output - ref_out).abs().max().item() <= 0.01
    assert _cosine_similarity(output, ref_out) >= 0.995


@torch.inference_mode()
def test_paged_forward_matches_reference_with_bf16_kv_extend() -> None:
    require_b12x()
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[6, 5],
        cache_seqlens=[2048, 4096],
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="extend")
    workspace.prepare(page_table, cache_seqlens, cu_seqlens_q)
    assert workspace.plan.split_kv is True
    output, lse_base2 = workspace.run(q, k_cache, v_cache, output=torch.empty_like(q))
    torch.cuda.synchronize()

    ref_out, ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
    )
    lse_natural = lse_base2 * math.log(2.0)
    assert (output - ref_out).abs().max().item() <= 0.03
    assert (lse_natural - ref_lse).abs().max().item() <= 0.05
    assert _cosine_similarity(output, ref_out) >= 0.99999


@torch.inference_mode()
@pytest.mark.parametrize(
    "kv_dtype",
    [torch.bfloat16, torch.float8_e4m3fn],
)
def test_qwen38_full_prefill_terminal_v_copy_matches_reference(
    kv_dtype: torch.dtype,
) -> None:
    """Full prefill must drain a terminal partial V tile before its PV MMA."""
    require_b12x()
    q_len = 256
    batch = 8
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = _make_inputs(
        q_seqlens=[q_len] * batch,
        cache_seqlens=[q_len] * batch,
        q_heads=24,
        kv_heads=4,
        head_dim_qk=256,
        head_dim_vo=256,
        dtype=torch.bfloat16,
        kv_dtype=kv_dtype,
    )
    workspace = _make_workspace(q, k_cache, v_cache, mode="extend")
    workspace.prepare(page_table, cache_seqlens, cu_seqlens_q)
    assert workspace.plan.split_kv is False
    descale = (
        torch.ones(batch, dtype=torch.float32, device=q.device)
        if kv_dtype == torch.float8_e4m3fn
        else None
    )

    ref_out, _ref_lse = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        k_descale=descale,
        v_descale=descale,
        causal=True,
    )
    output = torch.empty_like(q)
    for _ in range(3):
        output.fill_(float("nan"))
        workspace.run(
            q,
            k_cache,
            v_cache,
            output=output,
            k_descale=descale,
            v_descale=descale,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(output).all()
        assert (output - ref_out).abs().max().item() <= 0.05
        assert _cosine_similarity(output, ref_out) >= 0.999


@torch.inference_mode()
@pytest.mark.parametrize(
    (
        "q_dtype",
        "kv_dtype",
        "hq",
        "hkv",
        "dim",
        "page_size",
        "window_left",
        "sink_kind",
        "use_schedule",
    ),
    [
        (torch.bfloat16, torch.bfloat16, 16, 2, 128, 128, -1, "none", False),
        (torch.bfloat16, torch.float8_e4m3fn, 16, 2, 128, 128, -1, "none", False),
        (torch.bfloat16, torch.float8_e4m3fn, 16, 2, 128, 128, -1, "none", True),
        (torch.bfloat16, torch.bfloat16, 24, 4, 256, 64, -1, "none", False),
        (torch.bfloat16, torch.float8_e4m3fn, 24, 4, 256, 64, -1, "none", True),
        (
            torch.bfloat16,
            torch.float8_e4m3fn,
            16,
            2,
            128,
            128,
            511,
            "head_pos_inf",
            False,
        ),
        (torch.bfloat16, torch.float8_e4m3fn, 16, 2, 128, 128, -1, "row_pos_inf", True),
    ],
)
def test_paged_extend_split_kv_graph_replay_matches_reference(
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    hq: int,
    hkv: int,
    dim: int,
    page_size: int,
    window_left: int,
    sink_kind: str,
    use_schedule: bool,
) -> None:
    """Adaptive split-KV extend replays dynamically across changing Q and cache lengths."""
    from b12x.attention import paged
    from b12x.attention.paged.schedule import PrefillSchedule, schedule_nbytes
    from b12x.preparation import PreparationSession, PreparedCall

    require_b12x()
    device = torch.device("cuda")
    torch.manual_seed(918)
    max_batch, max_total_q = 3, 256
    max_pages = 6144 // page_size
    total_pages = max_batch * max_pages

    k_raw = (torch.randn((total_pages, page_size, hkv, dim), device=device) * 0.25).to(
        q_dtype
    )
    v_raw = (torch.randn((total_pages, page_size, hkv, dim), device=device) * 0.25).to(
        q_dtype
    )
    extra: dict[str, torch.Tensor] = {}
    if kv_dtype == torch.float8_e4m3fn:
        k_cache = k_raw.to(torch.float8_e4m3fn)
        v_cache = v_raw.to(torch.float8_e4m3fn)
        k_descale = torch.full((max_batch,), 1.25, dtype=torch.float32, device=device)
        v_descale = torch.full((max_batch,), 0.85, dtype=torch.float32, device=device)
        extra.update(k_descale=k_descale, v_descale=v_descale)
    else:
        k_cache, v_cache = k_raw, v_raw
        k_descale = v_descale = None

    q = (torch.randn((max_total_q, hq, dim), device=device) * 0.25).to(q_dtype)
    output = torch.empty_like(q)
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        max_batch, max_pages
    )
    cache_seqlens = torch.full(
        (max_batch,), max_pages * page_size, dtype=torch.int32, device=device
    )
    cu_seqlens_q = torch.tensor(
        [0, 1, 2, max_total_q], dtype=torch.int32, device=device
    )

    sinks: torch.Tensor | None = None
    if sink_kind == "head_pos_inf":
        sinks = torch.randn((hq,), dtype=torch.float32, device=device) * 0.5
        sinks[0] = float("inf")
        sinks[1] = float("-inf")
        extra["attention_sink_bias"] = sinks
    elif sink_kind == "row_pos_inf":
        sinks = torch.randn((max_total_q, hq), dtype=torch.float32, device=device) * 0.5
        sinks[0, 3] = float("inf")
        sinks[1, 4] = float("-inf")
        extra["attention_sink_bias"] = sinks

    graph_ctas_per_sm: int | None = None
    capacity = paged.extend_graph_capacity(
        device=device,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=dim,
        head_dim_vo=dim,
        page_size=page_size,
        batch=max_batch,
        total_q_capacity=max_total_q,
        max_cache_page_count=max_pages,
        window_left=window_left,
    )
    if not capacity.split_kv:
        # On smaller SM counts (e.g. 48-SM GB10), unsplit Q tiles for
        # (hq=24, hkv=4, dim=256, max_total_q=256) already saturate a 2-CTA/SM
        # wave (26 Q-tile work items >= 24 wave slots), so default planning
        # declines split-KV. Request the minimal residency that opens a split wave.
        from b12x._lib.utils.device import get_active_sm_count

        active_sms = max(int(get_active_sm_count(device)), 1)
        gqa_group_size = hq // hkv
        total_num_qo_tiles = (
            (max_total_q * gqa_group_size + capacity.cta_tile_q - 1)
            // capacity.cta_tile_q
            + max_batch
            - 1
        )
        graph_ctas_per_sm = (
            (total_num_qo_tiles + 1) * hkv + active_sms - 1
        ) // active_sms
        capacity = paged.extend_graph_capacity(
            device=device,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_qk=dim,
            head_dim_vo=dim,
            page_size=page_size,
            batch=max_batch,
            total_q_capacity=max_total_q,
            max_cache_page_count=max_pages,
            window_left=window_left,
            graph_ctas_per_sm=graph_ctas_per_sm,
        )
    assert capacity.split_kv is True
    assert capacity.max_partial_rows >= max_total_q

    caps = paged.Caps(
        device=device,
        mode="extend",
        dtype=q_dtype,
        kv_dtype=kv_dtype,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=dim,
        head_dim_vo=dim,
        page_size=page_size,
        max_total_q=max_total_q,
        max_batch=max_batch,
        max_page_table_width=max_pages,
        num_cache_pages=total_pages,
        max_work_items=capacity.max_work_items,
        max_partial_rows=capacity.max_partial_rows,
        use_cuda_graph=True,
        copy_runtime_metadata=False,
    )
    arguments = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        **extra,
    )
    invocation = dict(
        paged.invocation_from_tensors(caps, **arguments),
        window_left=window_left,
    )
    if graph_ctas_per_sm is not None:
        invocation["graph_ctas_per_sm"] = graph_ctas_per_sm
    plan = paged.plan(caps, invocation=invocation)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        scratch_bufs: list[torch.Tensor] = []

        def prepare_call(state):
            nonlocal scratch_bufs
            scratch_bufs = [
                torch.empty(spec.shape, dtype=spec.dtype, device=device)
                for spec in state.scratch_plan.scratch_specs()
            ]
            b = state.bind(scratch=scratch_bufs, **arguments, window_left=window_left)
            return PreparedCall(run=lambda: state.run(b), owners=(scratch_bufs, b))

        session.prepare((plan.request(name="extend_split", prepare_call=prepare_call),))
        assert plan.prepared.state.scratch_plan.plan.split_kv is True
        scratch_bufs = [
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in plan.scratch_specs()
        ]
        sched = PrefillSchedule.from_plan(plan) if use_schedule else None
        sched_storage = (
            torch.zeros(schedule_nbytes(caps), dtype=torch.uint8, device=device)
            if use_schedule
            else None
        )

        def run():
            ext_kwargs = {}
            if sched is not None and sched_storage is not None:
                sched.update(sched_storage, cache_seqlens, cu_seqlens_q)
                ext_kwargs["external_schedule"] = sched.bind(sched_storage)
            paged.run(
                binding=paged.bind(
                    plan,
                    scratch=scratch_bufs,
                    **arguments,
                    window_left=window_left,
                    **ext_kwargs,
                ),
                plan=plan,
            )

        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        torch.cuda.synchronize()

        for q_lens, c_lens in (
            ([29, 0, 0], [5000, 0, 0]),
            ([128, 64, 37], [4096, 1025, 2049]),
            ([16, 0, 19], [0, 0, 3100]),
            ([0, 0, 0], [0, 0, 0]),
            ([256, 0, 0], [6000, 0, 0]),
        ):
            boundaries = [0]
            for ql in q_lens:
                boundaries.append(boundaries[-1] + ql)
            cu_seqlens_q.copy_(
                torch.tensor(boundaries, dtype=torch.int32, device=device)
            )
            cache_seqlens.copy_(torch.tensor(c_lens, dtype=torch.int32, device=device))
            for buf in scratch_bufs:
                buf.fill_(0x5A)
            if sched_storage is not None:
                sched_storage.fill_(0x5A)
            output.fill_(float("nan"))
            allocs = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocs
            active_rows = boundaries[-1]
            if active_rows == 0:
                assert torch.isnan(output).all()
                continue
            if sinks is not None and sinks.ndim == 2:
                ref_out = torch.zeros_like(output[:active_rows])
                repeat = hq // hkv
                for req_idx, (ql, cl) in enumerate(zip(q_lens, c_lens, strict=True)):
                    if ql == 0 or cl == 0:
                        continue
                    qs = boundaries[req_idx]
                    qe = boundaries[req_idx + 1]
                    pos = torch.arange(cl, device=device)
                    pids = page_table[req_idx, pos // page_size].long()
                    k_seq = k_cache[pids, pos % page_size].float()
                    v_seq = v_cache[pids, pos % page_size].float()
                    if k_descale is not None:
                        k_seq = k_seq * k_descale[req_idx].float()
                    if v_descale is not None:
                        v_seq = v_seq * v_descale[req_idx].float()
                    k_seq = k_seq.repeat_interleave(repeat, dim=1)
                    v_seq = v_seq.repeat_interleave(repeat, dim=1)
                    scores = torch.einsum("qhd,khd->qhk", q[qs:qe].float(), k_seq) / (
                        dim**0.5
                    )
                    q_pos = torch.arange(cl - ql, cl, device=device)[:, None]
                    mask = pos[None, :] > q_pos
                    if window_left >= 0:
                        mask = mask | (pos[None, :] < q_pos - window_left)
                    scores = scores.masked_fill(mask[:, None, :], float("-inf"))
                    s_col = sinks[qs:qe].float().unsqueeze(-1)
                    probs = torch.cat((scores, s_col), dim=-1).softmax(dim=-1)[..., :-1]
                    probs = torch.where(
                        torch.isposinf(s_col), torch.zeros_like(probs), probs
                    )
                    probs = torch.nan_to_num(probs, nan=0.0)
                    ref_out[qs:qe] = torch.einsum("qhk,khd->qhd", probs, v_seq).to(
                        q_dtype
                    )
            else:
                ref_out, _ = paged_attention_reference(
                    q[:active_rows],
                    k_cache,
                    v_cache,
                    page_table,
                    cache_seqlens,
                    cu_seqlens_q,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    window_left=window_left,
                    attention_sink_bias=sinks,
                    causal=True,
                )
                # Zero-cache rows produce zero output under split-KV merge.
                row_off = 0
                for ql, cl in zip(q_lens, c_lens, strict=True):
                    if ql > 0 and cl == 0:
                        ref_out[row_off : row_off + ql].zero_()
                    row_off += ql
            actual = output[:active_rows]
            assert torch.isfinite(actual).all()
            if sink_kind == "head_pos_inf":
                assert actual[:, 0].abs().max().item() == 0.0
            elif sink_kind == "row_pos_inf" and q_lens[0] > 0:
                assert actual[0, 3].abs().max().item() == 0.0
            tol = 0.05 if kv_dtype == torch.float8_e4m3fn else 0.025
            assert (actual - ref_out).abs().max().item() <= tol
            if ref_out.float().norm().item() > 1e-4:
                assert _cosine_similarity(actual, ref_out) >= 0.999
        graph.reset()


@pytest.mark.cpu_only
def test_paged_extend_graph_capacity_split_kv_sm_threshold_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default extend split-KV requires wave_work_items > total_num_qo_tiles."""
    from b12x.attention.paged import planner as paged_planner

    device = torch.device("cuda", 0)
    common = dict(
        device=device,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        num_q_heads=24,
        num_kv_heads=4,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=64,
        batch=3,
        total_q_capacity=256,
        max_cache_page_count=96,
        window_left=-1,
    )

    # 26 Q-tile work items (cta_tile_q=64): at 48 SMs and default residency 2,
    # wave_work_items=(48*2)//4=24 <= 26 so default planning stays unsplit.
    monkeypatch.setattr(paged_planner, "_resolve_active_sm_count", lambda _dev: 48)
    cap_48_default = paged_planner.plan_extend_graph_capacity(**common)
    assert cap_48_default.cta_tile_q == 64
    assert cap_48_default.split_kv is False
    assert cap_48_default.max_partial_rows == 0
    assert cap_48_default.max_work_items == 26

    # Explicit graph_ctas_per_sm=3 raises wave_work_items=(48*3)//4=36 > 26.
    cap_48_r3 = paged_planner.plan_extend_graph_capacity(**common, graph_ctas_per_sm=3)
    assert cap_48_r3.split_kv is True
    assert cap_48_r3.max_partial_rows >= 256
    assert cap_48_r3.max_work_items == 36

    # At 54 SMs (and 170-SM SM120), default residency 2 gives wave_work_items > 26.
    for sm_count, expected_wave in ((54, 27), (170, 85)):
        monkeypatch.setattr(
            paged_planner, "_resolve_active_sm_count", lambda _dev, s=sm_count: s
        )
        cap = paged_planner.plan_extend_graph_capacity(**common)
        assert cap.split_kv is True
        assert cap.max_partial_rows >= 256
        assert cap.max_work_items == expected_wave
