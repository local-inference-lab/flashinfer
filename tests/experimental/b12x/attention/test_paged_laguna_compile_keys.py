"""Regression tests for Laguna analytic verify/decode forward compile keys."""

from __future__ import annotations

import json

import pytest
import torch

import b12x.attention.paged._forward as paged_forward_mod
import b12x.attention.paged.planner as paged_planner_mod
import b12x.attention.paged.traits as paged_traits_mod
import b12x.attention.paged.workspace as paged_workspace_mod
from b12x.attention._shared.contiguous.api import clear_attention_caches
from b12x.attention.paged._forward import paged_attention_forward
from b12x.attention.paged._scratch import (
    B12XPagedAttentionScratchCaps,
    plan_paged_attention_scratch,
)
from b12x.attention.paged.planner import (
    plan_decode_graph_capacity,
    plan_verify_graph_capacity,
)
from b12x.attention.paged.reference import paged_attention_reference
from b12x.testing.reference.helpers import require_b12x


class _CudaCapabilityProxy:
    def __init__(self, real_cuda, capability: tuple[int, int]):
        self._real = real_cuda
        self._cap = capability

    def __getattr__(self, name: str):
        if name == "get_device_capability":
            return lambda _device=None: self._cap
        return getattr(self._real, name)


class _TorchCapabilityProxy:
    def __init__(self, real_torch, capability: tuple[int, int]):
        self._real = real_torch
        self.cuda = _CudaCapabilityProxy(real_torch.cuda, capability)

    def __getattr__(self, name: str):
        return getattr(self._real, name)


def test_laguna_verify_forward_compile_key_distinguishes_batch_and_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-batch Laguna verify graphs must not collide on attention.paged.forward."""
    require_b12x()
    clear_attention_caches()
    device = torch.device("cuda")

    proxy = _TorchCapabilityProxy(torch, (12, 0))
    monkeypatch.setattr(paged_planner_mod, "torch", proxy)
    monkeypatch.setattr(paged_traits_mod, "torch", proxy)
    monkeypatch.setattr(paged_workspace_mod, "torch", proxy)

    captured_specs: dict[int, tuple[object, tuple]] = {}
    current_batch = 0

    def fake_launch(
        func,
        *,
        compile_spec,
        compile_args,
        runtime_args,
        compile_kwargs=None,
    ):
        if compile_spec.kernel_id == "attention.paged.forward":
            captured_specs[current_batch] = (
                compile_spec,
                (
                    getattr(func, "analytic_verify_batch", None),
                    getattr(func, "analytic_verify_max_chunks", None),
                ),
            )

    monkeypatch.setattr(paged_forward_mod, "b12x_launch", fake_launch)

    page_size = 128
    head_dim = 128
    pages_per_req = 64
    q_len = 8

    for batch in (1, 2, 4, 8):
        current_batch = batch
        total_pages = batch * pages_per_req
        total_q = batch * q_len
        q = torch.empty((total_q, 24, head_dim), dtype=torch.bfloat16, device=device)
        k_cache = torch.empty(
            (total_pages, page_size, 4, head_dim),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        v_cache = torch.empty_like(k_cache)
        page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
            batch, pages_per_req
        )
        cache_seqlens = torch.full(
            (batch,), pages_per_req * page_size, dtype=torch.int32, device=device
        )
        cu_seqlens_q = torch.arange(
            0, total_q + 1, q_len, dtype=torch.int32, device=device
        )
        descale = torch.ones((batch,), dtype=torch.float32, device=device)

        vc = plan_verify_graph_capacity(
            device=device,
            q_dtype=q.dtype,
            kv_dtype=k_cache.dtype,
            num_q_heads=24,
            num_kv_heads=4,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            page_size=page_size,
            batch=batch,
            query_len=q_len,
            max_cache_page_count=pages_per_req,
            window_left=-1,
        )
        sp = plan_paged_attention_scratch(
            B12XPagedAttentionScratchCaps(
                device=device,
                mode="verify",
                dtype=q.dtype,
                kv_dtype=k_cache.dtype,
                num_q_heads=24,
                num_kv_heads=4,
                head_dim_qk=head_dim,
                head_dim_vo=head_dim,
                page_size=page_size,
                max_total_q=total_q,
                max_batch=batch,
                max_page_table_width=pages_per_req,
                max_work_items=vc.max_work_items,
                max_partial_rows=vc.max_partial_rows,
                num_cache_pages=total_pages,
                use_cuda_graph=True,
            )
        )
        sp.prepare_graph_replay_state(
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            active_total_q=total_q,
            window_left=-1,
        )
        scratch = torch.empty(sp.layout.nbytes, dtype=torch.uint8, device=device)
        out = torch.empty_like(q)
        binding = sp.bind(
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            active_total_q=total_q,
            window_left=-1,
            k_descale=descale,
            v_descale=descale,
        )
        paged_attention_forward(binding=binding)

    assert set(captured_specs) == {1, 2, 4, 8}
    for batch, (_spec, (k_batch, k_chunks)) in captured_specs.items():
        assert k_batch == batch
        assert k_chunks is not None and k_chunks >= 1
    spec_keys = {spec.hash_key for spec, _ in captured_specs.values()}
    assert len(spec_keys) == 4


def test_laguna_decode_analytic_forward_compile_key_includes_batch_and_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Analytic Laguna decode graphs record batch and total_chunks in kernel_policy."""
    require_b12x()
    clear_attention_caches()
    device = torch.device("cuda")

    proxy = _TorchCapabilityProxy(torch, (12, 0))
    monkeypatch.setattr(paged_planner_mod, "torch", proxy)
    monkeypatch.setattr(paged_traits_mod, "torch", proxy)
    monkeypatch.setattr(paged_workspace_mod, "torch", proxy)

    captured_policies: dict[int, tuple] = {}
    current_batch = 0

    def fake_launch(
        _func,
        *,
        compile_spec,
        compile_args,
        runtime_args,
        compile_kwargs=None,
    ):
        if compile_spec.kernel_id == "attention.paged.forward":
            # kernel_policy is element 1 of compile_spec.key
            captured_policies[current_batch] = tuple(
                dict(json.loads(compile_spec.json_key)["facts"])["kernel_policy"]
            )

    monkeypatch.setattr(paged_forward_mod, "b12x_launch", fake_launch)

    page_size = 128
    head_dim = 128
    pages_per_req = 64

    for batch in (1, 2, 4):
        current_batch = batch
        total_pages = batch * pages_per_req
        q = torch.empty((batch, 24, head_dim), dtype=torch.bfloat16, device=device)
        k_cache = torch.empty(
            (total_pages, page_size, 4, head_dim),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        v_cache = torch.empty_like(k_cache)
        page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
            batch, pages_per_req
        )
        cache_seqlens = torch.full(
            (batch,), pages_per_req * page_size, dtype=torch.int32, device=device
        )
        cu_seqlens_q = torch.arange(0, batch + 1, 1, dtype=torch.int32, device=device)
        descale = torch.ones((batch,), dtype=torch.float32, device=device)

        dc = plan_decode_graph_capacity(
            device=device,
            q_dtype=q.dtype,
            kv_dtype=k_cache.dtype,
            num_q_heads=24,
            num_kv_heads=4,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            page_size=page_size,
            batch=batch,
            max_cache_page_count=pages_per_req,
            window_left=-1,
        )
        sp = plan_paged_attention_scratch(
            B12XPagedAttentionScratchCaps(
                device=device,
                mode="decode",
                dtype=q.dtype,
                kv_dtype=k_cache.dtype,
                num_q_heads=24,
                num_kv_heads=4,
                head_dim_qk=head_dim,
                head_dim_vo=head_dim,
                page_size=page_size,
                max_total_q=batch,
                max_batch=batch,
                max_page_table_width=pages_per_req,
                max_work_items=dc.max_work_items,
                max_partial_rows=dc.max_partial_rows,
                num_cache_pages=total_pages,
                use_cuda_graph=True,
            )
        )
        sp.prepare_decode_graph_replay_state(
            batch=batch,
            max_page_table_width=pages_per_req,
            max_cache_page_count=pages_per_req,
            window_left=-1,
        )
        scratch = torch.empty(sp.layout.nbytes, dtype=torch.uint8, device=device)
        out = torch.empty_like(q)
        binding = sp.bind(
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            active_total_q=batch,
            window_left=-1,
            k_descale=descale,
            v_descale=descale,
        )
        paged_attention_forward(binding=binding)

    assert len(set(captured_policies.values())) == 3


@torch.inference_mode()
def test_laguna_verify_multi_batch_shared_cache_matches_reference() -> None:
    """Running Laguna verify B=2 then B=4 without clearing caches must stay accurate."""
    require_b12x()
    device = torch.device("cuda")
    if not paged_planner_mod._is_laguna_fp8_gqa6_analytic_verify_graph(
        device=device,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=24,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        batch=2,
        query_len=8,
        window_left=-1,
    ):
        pytest.skip("device does not enable native Laguna page-128 verify")

    clear_attention_caches()
    page_size = 128
    head_dim = 128
    pages_per_req = 64
    max_ctx = pages_per_req * page_size
    q_len = 8

    for batch in (2, 4):
        torch.manual_seed(17 + batch)
        total_pages = batch * pages_per_req
        total_q = batch * q_len
        q = torch.randn(
            (total_q, 24, head_dim), dtype=torch.bfloat16, device=device
        ).mul_(0.25)
        k_cache = (
            torch.randn(
                (total_pages, page_size, 4, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            .mul_(0.25)
            .to(torch.float8_e4m3fn)
        )
        v_cache = (
            torch.randn(
                (total_pages, page_size, 4, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            .mul_(0.25)
            .to(torch.float8_e4m3fn)
        )
        page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
            batch, pages_per_req
        )
        cache_seqlens = torch.full((batch,), max_ctx, dtype=torch.int32, device=device)
        cu_seqlens_q = torch.arange(
            0, total_q + 1, q_len, dtype=torch.int32, device=device
        )
        descale = torch.ones((batch,), dtype=torch.float32, device=device)

        vc = plan_verify_graph_capacity(
            device=device,
            q_dtype=q.dtype,
            kv_dtype=k_cache.dtype,
            num_q_heads=24,
            num_kv_heads=4,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            page_size=page_size,
            batch=batch,
            query_len=q_len,
            max_cache_page_count=pages_per_req,
            window_left=-1,
        )
        sp = plan_paged_attention_scratch(
            B12XPagedAttentionScratchCaps(
                device=device,
                mode="verify",
                dtype=q.dtype,
                kv_dtype=k_cache.dtype,
                num_q_heads=24,
                num_kv_heads=4,
                head_dim_qk=head_dim,
                head_dim_vo=head_dim,
                page_size=page_size,
                max_total_q=total_q,
                max_batch=batch,
                max_page_table_width=pages_per_req,
                max_work_items=vc.max_work_items,
                max_partial_rows=vc.max_partial_rows,
                num_cache_pages=total_pages,
                use_cuda_graph=True,
            )
        )
        sp.prepare_graph_replay_state(
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            active_total_q=total_q,
            window_left=-1,
        )
        scratch = torch.empty(sp.layout.nbytes, dtype=torch.uint8, device=device)
        out = torch.full_like(q, float("nan"))

        def run():
            binding = sp.bind(
                scratch=scratch,
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                output=out,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                active_total_q=total_q,
                window_left=-1,
                k_descale=descale,
                v_descale=descale,
            )
            paged_attention_forward(binding=binding)

        run()
        torch.cuda.synchronize()
        out.fill_(float("nan"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        graph.replay()
        torch.cuda.synchronize()
        graph.reset()

        ref, _ = paged_attention_reference(
            q,
            k_cache,
            v_cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            k_descale=descale,
            v_descale=descale,
            causal=True,
            window_left=-1,
        )
        assert torch.isfinite(out).all()
        for r in range(batch):
            cos = torch.nn.functional.cosine_similarity(
                out[r * q_len : (r + 1) * q_len].float().flatten(),
                ref[r * q_len : (r + 1) * q_len].float().flatten(),
                dim=0,
            ).item()
            assert cos >= 0.999
