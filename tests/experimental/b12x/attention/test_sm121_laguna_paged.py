"""CPU contract and CUDA-graph GPU parity tests for SM121 Laguna page-128 FP8 paths."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.attention.paged._scratch import (
    B12XPagedAttentionScratchCaps,
    plan_paged_attention_scratch,
)
from b12x.attention.paged.planner import (
    plan_decode_graph_capacity,
    plan_extend_graph_capacity,
    plan_verify_graph_capacity,
)
from b12x.attention.paged.reference import paged_attention_reference
from b12x.attention.paged.traits import select_paged_forward_traits_from_plan
from b12x.attention.paged.workspace import PagedAttentionWorkspace
from b12x.testing.reference.helpers import require_b12x


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.float().reshape(-1), b.float().reshape(-1), dim=0
    ).item()


@pytest.mark.parametrize("capability", [(12, 1), (12, 0), (10, 0)])
def test_sm121_laguna_page128_traits_and_planner_contracts(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
) -> None:
    is_sm12x = capability in ((12, 0), (12, 1))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(
            shared_memory_per_multiprocessor=102400,
            shared_memory_per_block_optin=101376,
            multi_processor_count=48,
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda _device: capability,
    )
    dev = torch.device("cuda", 0)

    # 1. traits.py:386 — Extend windowed GQA9 (Hq=36, Hkv=4, window=511)
    ext_win_traits = select_paged_forward_traits_from_plan(
        SimpleNamespace(
            mode="extend",
            enable_cuda_graph=True,
            split_kv=False,
            msa_block_sparse=False,
            window_left=511,
            page_size=128,
            cta_tile_q=128,
            head_dim_qk=128,
            head_dim_vo=128,
            num_q_heads=36,
            num_kv_heads=4,
            gqa_group_size=9,
            dtype=torch.bfloat16,
            kv_dtype=torch.float8_e4m3fn,
            device=dev,
        )
    )
    if is_sm12x:
        assert ext_win_traits.num_mma_kv == 2
        assert ext_win_traits.num_ctas_per_sm == 2
    else:
        assert ext_win_traits.num_mma_kv != 2

    # 2. planner.py:490 & traits.py:414 — Extend full GQA6 (Hq=24, Hkv=4, window=-1)
    ec = plan_extend_graph_capacity(
        device=dev,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=24,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        batch=1,
        total_q_capacity=512,
        max_cache_page_count=64,
        window_left=-1,
    )
    assert ec.cta_tile_q == (64 if is_sm12x else 128)
    ext_full_traits = select_paged_forward_traits_from_plan(
        SimpleNamespace(
            mode="extend",
            enable_cuda_graph=True,
            split_kv=False,
            msa_block_sparse=False,
            window_left=-1,
            page_size=128,
            cta_tile_q=64,
            head_dim_qk=128,
            head_dim_vo=128,
            num_q_heads=24,
            num_kv_heads=4,
            gqa_group_size=6,
            dtype=torch.bfloat16,
            kv_dtype=torch.float8_e4m3fn,
            device=dev,
        )
    )
    if is_sm12x:
        assert ext_full_traits.num_mma_kv == 2
    else:
        assert ext_full_traits.num_mma_kv != 2

    # 3. planner.py:273 & traits.py:471 — Decode GQA9 one-wave chunk budget + 128-row KV traits
    dc_gqa9 = plan_decode_graph_capacity(
        device=dev,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=36,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        batch=1,
        max_cache_page_count=256,
        window_left=-1,
    )
    assert dc_gqa9.max_chunks_per_request == (12 if is_sm12x else 24)
    assert dc_gqa9.max_work_items == (12 if is_sm12x else 24)
    dec_gqa9_traits = select_paged_forward_traits_from_plan(
        SimpleNamespace(
            mode="decode",
            enable_cuda_graph=True,
            split_kv=True,
            msa_block_sparse=False,
            window_left=-1,
            page_size=128,
            cta_tile_q=16,
            head_dim_qk=128,
            head_dim_vo=128,
            num_q_heads=36,
            num_kv_heads=4,
            gqa_group_size=9,
            dtype=torch.bfloat16,
            kv_dtype=torch.float8_e4m3fn,
            device=dev,
        )
    )
    if is_sm12x:
        assert dec_gqa9_traits.num_mma_kv == 2
        assert dec_gqa9_traits.cta_tile_kv == 128
        assert dec_gqa9_traits.num_ctas_per_sm == 2
    else:
        assert dec_gqa9_traits.num_mma_kv != 2

    # 4. planner.py:430 — Decode GQA6 analytic graph capacity (short cache distinguishes 16 vs 8)
    dc_gqa6 = plan_decode_graph_capacity(
        device=dev,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=24,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        batch=1,
        max_cache_page_count=8,
        window_left=-1,
    )
    assert dc_gqa6.max_work_items == (16 if is_sm12x else 8)

    # 5. traits.py:462 — Decode GQA6 opt-in B12X_PAGED_LAGUNA_DECODE_N128=1
    monkeypatch.setenv("B12X_PAGED_LAGUNA_DECODE_N128", "1")
    dec_gqa6_n128_traits = select_paged_forward_traits_from_plan(
        SimpleNamespace(
            mode="decode",
            enable_cuda_graph=True,
            split_kv=True,
            msa_block_sparse=False,
            window_left=-1,
            page_size=128,
            cta_tile_q=16,
            head_dim_qk=128,
            head_dim_vo=128,
            num_q_heads=24,
            num_kv_heads=4,
            gqa_group_size=6,
            dtype=torch.bfloat16,
            kv_dtype=torch.float8_e4m3fn,
            device=dev,
        )
    )
    if is_sm12x:
        assert dec_gqa6_n128_traits.num_mma_kv == 2
        assert dec_gqa6_n128_traits.cta_tile_kv == 128
    else:
        assert dec_gqa6_n128_traits.num_mma_kv != 2
    monkeypatch.delenv("B12X_PAGED_LAGUNA_DECODE_N128", raising=False)

    # 6. planner.py:461, traits.py:489, workspace.py:1029 — Verify GQA6 q=8 analytic path
    vc_b1 = plan_verify_graph_capacity(
        device=dev,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=24,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        batch=1,
        query_len=8,
        max_cache_page_count=64,
        window_left=-1,
    )
    vc_b4 = plan_verify_graph_capacity(
        device=dev,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=24,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        batch=4,
        query_len=8,
        max_cache_page_count=64,
        window_left=-1,
    )
    if is_sm12x:
        assert (vc_b1.max_work_items, vc_b1.max_partial_rows) == (12, 96)
        assert (vc_b4.max_work_items, vc_b4.max_partial_rows) == (24, 192)
    else:
        assert (vc_b1.max_work_items, vc_b1.max_partial_rows) != (12, 96)

    verify_plan_stub = SimpleNamespace(
        mode="verify",
        enable_cuda_graph=True,
        split_kv=True,
        msa_block_sparse=False,
        window_left=-1,
        page_size=128,
        cta_tile_q=64,
        head_dim_qk=128,
        head_dim_vo=128,
        num_q_heads=24,
        num_kv_heads=4,
        gqa_group_size=6,
        dtype=torch.bfloat16,
        kv_dtype=torch.float8_e4m3fn,
        device=dev,
        page_table_shape=(4, 64),
        total_q=32,
        num_qo_tiles=4,
    )
    ver_traits = select_paged_forward_traits_from_plan(verify_plan_stub)
    if is_sm12x:
        assert ver_traits.num_mma_kv == 4
        assert ver_traits.cta_tile_kv == 64
    else:
        assert ver_traits.cta_tile_kv != 64

    ws_stub = PagedAttentionWorkspace.__new__(PagedAttentionWorkspace)
    ws_stub._plan = verify_plan_stub
    ws_stub.mode = "verify"
    ws_stub.use_cuda_graph = True
    ws_stub.device = dev
    assert ws_stub._uses_laguna_verify_analytic_schedule() is is_sm12x


@torch.inference_mode()
def test_sm121_laguna_fp8_page128_verify_multi_batch_shared_cache_cuda_graph() -> None:
    """Sequential B=1,2,4,8 Laguna verify graphs share compile cache cleanly without corruption."""
    require_b12x()
    from b12x.attention.paged._forward import (
        clear_paged_caches,
        paged_attention_forward,
    )

    clear_paged_caches()
    device = torch.device("cuda")
    page_size = 128
    head_dim = 128
    q_len = 8
    pages_per_req = 64
    max_ctx = pages_per_req * page_size

    # Run B=1, 2, 4, 8 sequentially WITHOUT clearing caches between buckets.
    for batch in (1, 2, 4, 8):
        torch.manual_seed(200 + batch)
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
        traits = select_paged_forward_traits_from_plan(sp._plan)
        assert sp._plan.cta_tile_q == 64
        assert traits.cta_tile_kv == 64
        assert traits.num_mma_kv == 4

        scratch = torch.empty(sp.layout.nbytes, dtype=torch.uint8, device=device)
        out = torch.full_like(q, float("nan"))

        def run(
            _sp=sp,
            _scratch=scratch,
            _q=q,
            _k=k_cache,
            _v=v_cache,
            _out=out,
            _pt=page_table,
            _cs=cache_seqlens,
            _cu=cu_seqlens_q,
            _tq=total_q,
            _d=descale,
        ) -> None:
            binding = _sp.bind(
                scratch=_scratch,
                q=_q,
                k_cache=_k,
                v_cache=_v,
                output=_out,
                page_table=_pt,
                cache_seqlens=_cs,
                cu_seqlens_q=_cu,
                active_total_q=_tq,
                window_left=-1,
                k_descale=_d,
                v_descale=_d,
            )
            paged_attention_forward(binding=binding)

        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        try:
            for ctx in (2048, max_ctx):
                cache_seqlens.fill_(ctx)
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                expected, _ = paged_attention_reference(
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
                for req in range(batch):
                    req_out = out[req * q_len : (req + 1) * q_len]
                    req_exp = expected[req * q_len : (req + 1) * q_len]
                    assert (req_out - req_exp).abs().max().item() <= 0.01
                    assert _cosine_similarity(req_out, req_exp) >= 0.999
        finally:
            graph.reset()


@torch.inference_mode()
@pytest.mark.parametrize(
    ("num_q_heads", "window_left", "expected_cta_tile_q"),
    [(36, 511, 128), (24, -1, 64)],
)
def test_sm121_laguna_fp8_page128_extend_replays_under_cuda_graph(
    num_q_heads: int,
    window_left: int,
    expected_cta_tile_q: int,
) -> None:
    require_b12x()
    from b12x.attention.paged._forward import (
        clear_paged_caches,
        paged_attention_forward,
    )

    clear_paged_caches()
    device = torch.device("cuda")
    torch.manual_seed(300 + num_q_heads)

    page_size = 128
    head_dim = 128
    q_len = 512
    num_pages = 32
    max_ctx = num_pages * page_size

    q = torch.randn(
        (q_len, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
    ).mul_(0.25)
    k_cache = (
        torch.randn(
            (num_pages, page_size, 4, head_dim), dtype=torch.bfloat16, device=device
        )
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
    )
    v_cache = (
        torch.randn(
            (num_pages, page_size, 4, head_dim), dtype=torch.bfloat16, device=device
        )
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
    )
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.tensor([max_ctx], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    descale = torch.ones((1,), dtype=torch.float32, device=device)

    ec = plan_extend_graph_capacity(
        device=device,
        q_dtype=q.dtype,
        kv_dtype=k_cache.dtype,
        num_q_heads=num_q_heads,
        num_kv_heads=4,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        batch=1,
        total_q_capacity=q_len,
        max_cache_page_count=num_pages,
        window_left=window_left,
    )
    cache_seqlens.fill_(ec.representative_cache_seqlen)
    sp = plan_paged_attention_scratch(
        B12XPagedAttentionScratchCaps(
            device=device,
            mode="extend",
            dtype=q.dtype,
            kv_dtype=k_cache.dtype,
            num_q_heads=num_q_heads,
            num_kv_heads=4,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            page_size=page_size,
            max_total_q=q_len,
            max_batch=1,
            max_page_table_width=num_pages,
            max_work_items=ec.max_work_items,
            max_partial_rows=0,
            num_cache_pages=num_pages,
            use_cuda_graph=True,
        )
    )
    sp.prepare_graph_replay_state(
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        active_total_q=q_len,
        window_left=window_left,
    )
    traits = select_paged_forward_traits_from_plan(sp._plan)
    assert sp._plan.cta_tile_q == expected_cta_tile_q
    assert traits.num_mma_kv == 2

    scratch = torch.empty(sp.layout.nbytes, dtype=torch.uint8, device=device)
    out = torch.full_like(q, float("nan"))

    def run() -> None:
        binding = sp.bind(
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            active_total_q=q_len,
            window_left=window_left,
            k_descale=descale,
            v_descale=descale,
        )
        paged_attention_forward(binding=binding)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    try:
        for ctx in (q_len, 2048):
            cache_seqlens.fill_(ctx)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            expected, _ = paged_attention_reference(
                q,
                k_cache,
                v_cache,
                page_table,
                cache_seqlens,
                cu_seqlens_q,
                k_descale=descale,
                v_descale=descale,
                causal=True,
                window_left=window_left,
            )
            assert torch.isfinite(out).all()
            assert (out - expected).abs().max().item() <= 0.01
            assert _cosine_similarity(out, expected) >= 0.999
    finally:
        graph.reset()


@torch.inference_mode()
@pytest.mark.parametrize(
    ("num_q_heads", "window_left"),
    [(36, -1), (36, 511), (24, -1)],
)
def test_sm121_laguna_fp8_page128_decode_replays_under_cuda_graph(
    num_q_heads: int,
    window_left: int,
) -> None:
    require_b12x()
    from b12x.attention.paged._forward import (
        clear_paged_caches,
        paged_attention_forward,
    )

    clear_paged_caches()
    device = torch.device("cuda")
    torch.manual_seed(400 + num_q_heads + (1 if window_left >= 0 else 0))

    page_size = 128
    head_dim = 128
    num_pages = 64
    max_ctx = num_pages * page_size

    q = torch.randn(
        (1, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
    ).mul_(0.25)
    k_cache = (
        torch.randn(
            (num_pages, page_size, 4, head_dim), dtype=torch.bfloat16, device=device
        )
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
    )
    v_cache = (
        torch.randn(
            (num_pages, page_size, 4, head_dim), dtype=torch.bfloat16, device=device
        )
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
    )
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.tensor([max_ctx], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    descale = torch.ones((1,), dtype=torch.float32, device=device)

    dc = plan_decode_graph_capacity(
        device=device,
        q_dtype=q.dtype,
        kv_dtype=k_cache.dtype,
        num_q_heads=num_q_heads,
        num_kv_heads=4,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        batch=1,
        max_cache_page_count=num_pages,
        window_left=window_left,
    )
    sp = plan_paged_attention_scratch(
        B12XPagedAttentionScratchCaps(
            device=device,
            mode="decode",
            dtype=q.dtype,
            kv_dtype=k_cache.dtype,
            num_q_heads=num_q_heads,
            num_kv_heads=4,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            page_size=page_size,
            max_total_q=1,
            max_batch=1,
            max_page_table_width=num_pages,
            max_work_items=dc.max_work_items,
            max_partial_rows=dc.max_partial_rows,
            num_cache_pages=num_pages,
            use_cuda_graph=True,
        )
    )
    sp.prepare_decode_graph_replay_state(
        batch=1,
        max_page_table_width=num_pages,
        max_cache_page_count=num_pages,
        window_left=window_left,
    )
    traits = select_paged_forward_traits_from_plan(sp._plan)
    assert sp._plan.cta_tile_q == 16
    if num_q_heads == 36:
        assert traits.cta_tile_kv == 128
        assert traits.num_mma_kv == 2

    scratch = torch.empty(sp.layout.nbytes, dtype=torch.uint8, device=device)
    out = torch.full_like(q, float("nan"))
    cache_seqlens.fill_(min(max_ctx, dc.worst_page_count * page_size))

    def run() -> None:
        binding = sp.bind(
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            active_total_q=1,
            window_left=window_left,
            k_descale=descale,
            v_descale=descale,
        )
        paged_attention_forward(binding=binding)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    try:
        for ctx in (512, 4096):
            cache_seqlens.fill_(ctx)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            expected, _ = paged_attention_reference(
                q,
                k_cache,
                v_cache,
                page_table,
                cache_seqlens,
                cu_seqlens_q,
                k_descale=descale,
                v_descale=descale,
                causal=True,
                window_left=window_left,
            )
            assert torch.isfinite(out).all()
            assert (out - expected).abs().max().item() <= 0.01
            assert _cosine_similarity(out, expected) >= 0.999
    finally:
        graph.reset()
