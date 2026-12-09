# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 unit tests for b12x kernels supporting looped Inkling 2."""

from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)

CAPABILITY = torch.cuda.get_device_capability()
if CAPABILITY not in ((12, 0), (12, 1)):
    pytest.skip(
        f"requires SM120/SM121, found SM{CAPABILITY[0]}{CAPABILITY[1]}",
        allow_module_level=True,
    )


def test_small_k16_gemm_and_tc_gemv_bias():
    from b12x.gemm import bf16_gemv
    from b12x.preparation import PreparationSession, PreparedCall

    torch.manual_seed(1)
    x = torch.randn((32, 16), dtype=torch.bfloat16, device="cuda") * 0.5
    w = torch.randn((1024, 16), dtype=torch.bfloat16, device="cuda") * 0.5
    out = torch.empty((32, 1024), dtype=torch.bfloat16, device="cuda")

    x2 = torch.randn((4, 1024), dtype=torch.bfloat16, device="cuda") * 0.2
    w2 = torch.randn((256, 1024), dtype=torch.bfloat16, device="cuda") * 0.2
    b2 = torch.randn((256,), dtype=torch.bfloat16, device="cuda") * 0.1
    out2 = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda")

    with PreparationSession(
        device="cuda", autotune=False, compile_workers=2
    ) as session:
        p1 = bf16_gemv.plan(
            bf16_gemv.query_from_call(x, w, out=out),
            override=bf16_gemv.GemvConfig(backend="tc", split_k=1),
        )
        p2 = bf16_gemv.plan(
            bf16_gemv.query_from_call(x2, w2, bias=b2, out=out2),
            override=bf16_gemv.GemvConfig(backend="tc", split_k=2),
        )
        session.prepare(
            (
                p1.request(
                    name="small_k16",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(x, w, out=out),
                    ),
                ),
                p2.request(
                    name="tc_gemv_bias",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(x2, w2, out=out2, bias=b2),
                    ),
                ),
            )
        )
        bf16_gemv.mm(x, w, plan=p1, out=out)
        bf16_gemv.mm(x2, w2, plan=p2, bias=b2, out=out2)

    ref = (x.float() @ w.float().T).to(torch.bfloat16)
    assert (out.float() - ref.float()).abs().max().item() < 5e-2
    ref2 = (x2.float() @ w2.float().T + b2.float()).to(torch.bfloat16)
    assert (out2.float() - ref2.float()).abs().max().item() < 5e-2


def test_splitk_router_gemv_matches_reference():
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64
    from b12x._lib.compiler import compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr
    from b12x.moe._inkling2_splitk_router import SplitKRouterGemvKernel

    torch.manual_seed(2)
    tokens, k, n, splits = 4, 2304, 128, 6
    x = torch.randn((tokens, k), dtype=torch.bfloat16, device="cuda") * 0.25
    w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.25
    partials = torch.empty((splits, tokens, n), dtype=torch.float32, device="cuda")

    kernel = SplitKRouterGemvKernel(n, k, splits)
    compiled = b12x_compile(
        kernel,
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int32(tokens),
        Int64(k),
        Int64(k),
        current_cuda_stream(),
    )
    kernel.launch(compiled, x, w, partials)
    out = partials.sum(dim=0)
    ref = x.float() @ w.float().T
    assert (out - ref).abs().max().item() < 5e-2


def test_inkling2_residual_mix_matches_reference():
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64
    from b12x._lib.compiler import compile as b12x_compile, run_compiled
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr
    from b12x.norm.inkling2_residual import VecResidualMixKernel

    torch.manual_seed(5)
    tokens, sources, hidden = 4, 4, 2304
    eps = 1e-6
    blocks = (
        torch.randn((sources - 1, tokens, hidden), dtype=torch.bfloat16, device="cuda")
        * 0.5
    )
    last = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
    addend = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.25
    queries = torch.randn((1, hidden), dtype=torch.float32, device="cuda") * 0.5
    weight = torch.randn((1, hidden), dtype=torch.float32, device="cuda") * 0.5 + 1.0
    out = torch.empty((1, tokens, hidden), dtype=torch.bfloat16, device="cuda")

    kernel = VecResidualMixKernel(
        hidden, sources, has_addend=True, normalize=True, eps=eps, norm_eps=eps
    )
    compiled = b12x_compile(
        kernel,
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int64(blocks.stride(0)),
        Int64(blocks.stride(1)),
        Int64(last.stride(0)),
        Int64(addend.stride(0)),
        Int64(out.stride(0)),
        Int64(out.stride(1)),
        Int32(tokens),
        Int32(1),
        current_cuda_stream(),
    )
    run_compiled(
        compiled,
        (
            make_ptr(
                BFloat16, blocks.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, last.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, addend.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Float32, queries.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Float32, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            Int64(blocks.stride(0)),
            Int64(blocks.stride(1)),
            Int64(last.stride(0)),
            Int64(addend.stride(0)),
            Int64(out.stride(0)),
            Int64(out.stride(1)),
            Int32(tokens),
            Int32(1),
            current_cuda_stream(),
        ),
    )

    stack = torch.cat(
        [blocks.float(), (last.float() + addend.float()).unsqueeze(0)], dim=0
    )
    rstd = torch.rsqrt(stack.square().mean(dim=-1, keepdim=True) + eps)
    logits = torch.einsum("sth,h->st", stack * rstd, queries[0])
    probs = torch.softmax(logits, dim=0)
    mixed = torch.einsum("st,sth->th", probs, stack * rstd)
    out_rstd = torch.rsqrt(mixed.square().mean(dim=-1, keepdim=True) + eps)
    ref = (mixed * out_rstd * weight[0]).to(torch.bfloat16)
    assert (out[0].float() - ref.float()).abs().max().item() < 5e-2


def test_relative_prefill_and_decode_attention_match_reference():
    from b12x.attention import relative_decode, relative_prefill
    from b12x.preparation import PreparationSession, PreparedCall

    torch.manual_seed(3)
    heads, kv_heads, dim, window = 32, 4, 128, 1024
    scale = dim**-0.5

    seq = 128
    q = torch.randn((seq, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    k = torch.randn((seq, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    v = torch.randn((seq, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    rel = torch.randn((seq, heads, window), dtype=torch.bfloat16, device="cuda") * 0.05
    gate = torch.randn((seq, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    sink = torch.randn((seq, heads), dtype=torch.bfloat16, device="cuda") * 0.1
    out = torch.zeros_like(q)

    k_fp8 = k.to(torch.float8_e4m3fn)
    v_fp8 = v.to(torch.float8_e4m3fn)
    k_pages = k_fp8.view(1, seq, kv_heads, dim).contiguous()
    v_pages = v_fp8.view(1, seq, kv_heads, dim).contiguous()
    page_table = torch.tensor([[0]], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, seq], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([seq], dtype=torch.int32, device="cuda")

    ring_k = torch.zeros(
        (2, window, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda"
    )
    ring_v = torch.zeros(
        (2, window, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda"
    )
    ring_k[1, :seq] = k_fp8
    ring_v[1, :seq] = v_fp8
    qd = torch.randn((1, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    kd = torch.randn((1, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    vd = torch.randn((1, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    reld = torch.randn((1, heads, window), dtype=torch.bfloat16, device="cuda") * 0.05
    gated_d = torch.randn((1, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    sink_d = torch.randn((1, heads), dtype=torch.bfloat16, device="cuda") * 0.1
    out_d = torch.zeros_like(qd)
    state_rows = torch.tensor([1], dtype=torch.int64, device="cuda")
    starts = torch.tensor([seq], dtype=torch.int64, device="cuda")
    d_cu = torch.tensor([0, 1], dtype=torch.int32, device="cuda")

    with PreparationSession(
        device="cuda", autotune=False, compile_workers=2
    ) as session:
        p_plan = relative_prefill.plan(
            relative_prefill.Caps(
                device="cuda",
                num_q_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=dim,
                page_size=seq,
                rel_extent=window,
                max_batch=1,
                max_total_q=seq,
                window_left=-1,
            )
        )
        d_plan = relative_decode.plan(
            relative_decode.Caps(
                device="cuda",
                num_q_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=dim,
                is_window=True,
                commit_ring=True,
                page_or_window=window,
                window_left=window - 1,
                rel_extent=window,
                max_batch=1,
                max_q_per_req=1,
                max_total_q=1,
            )
        )

        def _prep_prefill(state):
            from b12x.attention.relative_prefill._preparation import scratch_specs

            sc = [
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in scratch_specs(state.query, state.config, q.device)
            ]
            b = state.bind(
                plan=p_plan,
                scratch=sc,
                q=q,
                k_cache=k_pages,
                v_cache=v_pages,
                page_table=page_table,
                lengths=lengths,
                cu_seqlens_q=cu,
                bias=rel,
                gate=gate,
                sink=sink,
                gated=out,
                softmax_scale=scale,
            )
            return PreparedCall(run=lambda: state.run(b), output=out, owners=(*sc, b))

        def _prep_decode(state):
            from b12x.attention.relative_decode._preparation import scratch_specs

            sc = [
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in scratch_specs(state.query, state.config, qd.device)
            ]
            b = state.bind(
                plan=d_plan,
                scratch=sc,
                q=qd,
                new_k=kd,
                new_v=vd,
                k_cache=ring_k,
                v_cache=ring_v,
                starts=starts,
                cu_seqlens_q=d_cu,
                bias=reld,
                gate=gated_d,
                sink=sink_d,
                gated=out_d,
                state_rows=state_rows,
                softmax_scale=scale,
            )
            return PreparedCall(run=lambda: state.run(b), output=out_d, owners=(*sc, b))

        session.prepare(
            (
                p_plan.request(name="relative_prefill", prepare_call=_prep_prefill),
                d_plan.request(name="relative_decode", prepare_call=_prep_decode),
            )
        )
        p_scratch = [
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in p_plan.scratch_specs()
        ]
        d_scratch = [
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in d_plan.scratch_specs()
        ]
        p_bind = relative_prefill.bind(
            p_plan,
            scratch=p_scratch,
            q=q,
            k_cache=k_pages,
            v_cache=v_pages,
            page_table=page_table,
            lengths=lengths,
            cu_seqlens_q=cu,
            bias=rel,
            gate=gate,
            sink=sink,
            gated=out,
            softmax_scale=scale,
        )
        d_bind = relative_decode.bind(
            d_plan,
            scratch=d_scratch,
            q=qd,
            new_k=kd,
            new_v=vd,
            k_cache=ring_k,
            v_cache=ring_v,
            starts=starts,
            cu_seqlens_q=d_cu,
            bias=reld,
            gate=gated_d,
            sink=sink_d,
            gated=out_d,
            state_rows=state_rows,
            softmax_scale=scale,
        )
        relative_prefill.run(p_bind)
        relative_decode.run(d_bind)

    kf = k_fp8.float().repeat_interleave(heads // kv_heads, dim=1)
    vf = v_fp8.float().repeat_interleave(heads // kv_heads, dim=1)
    scores = torch.einsum("ihd,jhd->hij", q.float(), kf) * scale
    rows = torch.arange(seq, device="cuda")
    dist = rows[:, None] - rows[None, :]
    inside = (dist >= 0) & (dist < window)
    bias = (
        rel.float()
        .permute(1, 0, 2)
        .gather(2, dist.clamp(0, window - 1).expand(heads, seq, seq))
    )
    scores = scores + torch.where(inside, bias, 0.0)
    scores = scores.masked_fill(dist < 0, float("-inf"))
    logits = torch.cat([scores, sink.float().t().unsqueeze(-1)], dim=-1)
    probs = torch.softmax(logits, dim=-1)[..., :-1]
    ref = (torch.einsum("hij,jhd->ihd", probs, vf) * torch.sigmoid(gate.float())).to(
        torch.bfloat16
    )
    assert (out.float() - ref.float()).abs().max().item() < 2e-2
    assert torch.isfinite(out_d).all()
    assert torch.equal(
        ring_k[1, seq].view(torch.uint8),
        kd[0].to(torch.float8_e4m3fn).view(torch.uint8),
    )


@pytest.mark.parametrize("window_left", [-1, 1023])
def test_relative_prefill_causal_invariance_across_16_token_boundaries(window_left):
    """Partial final 16-row warps must match full warps bitwise for every prefix length."""
    from b12x.attention import relative_prefill
    from b12x.attention.relative_prefill._preparation import scratch_specs
    from b12x.preparation import PreparationSession, PreparedCall

    torch.manual_seed(7)
    heads, kv_heads, dim, page_size, rel_extent, max_len = 24, 8, 128, 128, 1024, 128
    scale = dim**-0.5
    window_size = (window_left + 1) if window_left >= 0 else 0

    q_full = (
        torch.randn((max_len, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    )
    k_full = (
        torch.randn((max_len, kv_heads, dim), dtype=torch.bfloat16, device="cuda")
        * 0.25
    ).to(torch.float8_e4m3fn)
    v_full = (
        torch.randn((max_len, kv_heads, dim), dtype=torch.bfloat16, device="cuda")
        * 0.25
    ).to(torch.float8_e4m3fn)
    bias_full = (
        torch.randn((max_len, heads, rel_extent), dtype=torch.bfloat16, device="cuda")
        * 1.5
    )
    gate_full = (
        torch.randn((max_len, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    )
    sink_full = torch.randn((max_len, heads), dtype=torch.bfloat16, device="cuda") * 0.1

    if window_left < 0:
        k_cache = torch.zeros(
            (2, page_size, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda"
        )
        v_cache = torch.zeros(
            (2, page_size, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda"
        )
        page_table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    else:
        k_cache = torch.zeros(
            (1, window_size + max_len, kv_heads, dim),
            dtype=torch.float8_e4m3fn,
            device="cuda",
        )
        v_cache = torch.zeros(
            (1, window_size + max_len, kv_heads, dim),
            dtype=torch.float8_e4m3fn,
            device="cuda",
        )
        page_table = torch.empty((1, 1), dtype=torch.int32, device="cuda")

    q_buf = torch.zeros_like(q_full)
    bias_buf = torch.zeros_like(bias_full)
    gate_buf = torch.zeros_like(gate_full)
    sink_buf = torch.zeros_like(sink_full)
    out_buf = torch.zeros_like(q_full)
    cu_buf = torch.tensor([0, max_len], dtype=torch.int32, device="cuda")
    len_buf = torch.tensor([max_len], dtype=torch.int32, device="cuda")

    with PreparationSession(
        device="cuda", autotune=False, compile_workers=2
    ) as session:
        p_plan = relative_prefill.plan(
            relative_prefill.Caps(
                device="cuda",
                num_q_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=dim,
                page_size=page_size,
                rel_extent=rel_extent,
                max_batch=1,
                max_total_q=max_len,
                window_left=window_left,
            )
        )

        def _prep(state):
            sc = [
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in scratch_specs(state.query, state.config, q_buf.device)
            ]
            b = state.bind(
                plan=p_plan,
                scratch=sc,
                q=q_buf,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=page_table,
                lengths=len_buf,
                cu_seqlens_q=cu_buf,
                bias=bias_buf,
                gate=gate_buf,
                sink=sink_buf,
                gated=out_buf,
                softmax_scale=scale,
            )
            return PreparedCall(
                run=lambda: state.run(b), output=out_buf, owners=(*sc, b)
            )

        session.prepare(
            (p_plan.request(name=f"causal_{window_left}", prepare_call=_prep),)
        )
        sc = [
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in p_plan.scratch_specs()
        ]
        binding = relative_prefill.bind(
            p_plan,
            scratch=sc,
            q=q_buf,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            lengths=len_buf,
            cu_seqlens_q=cu_buf,
            bias=bias_buf,
            gate=gate_buf,
            sink=sink_buf,
            gated=out_buf,
            softmax_scale=scale,
        )

        outputs = {}
        for seq_len in (63, 64, 79, 80, 95, 96, 106, 111, 112, 118, 127, 128):
            q_buf.zero_()
            q_buf[:seq_len] = q_full[:seq_len]
            bias_buf.zero_()
            bias_buf[:seq_len] = bias_full[:seq_len]
            gate_buf.zero_()
            gate_buf[:seq_len] = gate_full[:seq_len]
            sink_buf.zero_()
            sink_buf[:seq_len] = sink_full[:seq_len]
            k_cache.zero_()
            v_cache.zero_()
            if window_left < 0:
                k_cache[0, :seq_len] = k_full[:seq_len]
                v_cache[0, :seq_len] = v_full[:seq_len]
            else:
                k_cache[0, window_size : window_size + seq_len] = k_full[:seq_len]
                v_cache[0, window_size : window_size + seq_len] = v_full[:seq_len]
            cu_buf[0] = 0
            cu_buf[1] = seq_len
            len_buf[0] = seq_len
            out_buf.zero_()
            relative_prefill.run(binding)
            outputs[seq_len] = out_buf[:seq_len].clone()

    for short_len, long_len in (
        (63, 64),
        (79, 80),
        (95, 96),
        (106, 118),
        (111, 112),
        (127, 128),
    ):
        assert torch.equal(outputs[short_len], outputs[long_len][:short_len]), (
            f"window_left={window_left}: causal drift between L={short_len} and L={long_len}"
        )


def test_inkling2_residual_mix_large_source_count_and_validation():
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64
    from b12x._lib.compiler import compile as b12x_compile, run_compiled
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr
    from b12x.norm.inkling2_residual import VecResidualMixKernel

    for bad_d in (0, -256, 128, 384, 8448):
        with pytest.raises(ValueError):
            VecResidualMixKernel(
                bad_d, 4, has_addend=False, normalize=True, eps=1e-6, norm_eps=1e-6
            )
    for bad_s in (0, -1):
        with pytest.raises(ValueError):
            VecResidualMixKernel(
                256, bad_s, has_addend=False, normalize=True, eps=1e-6, norm_eps=1e-6
            )

    torch.manual_seed(11)
    tokens, sources, hidden = 4, 12, 2304
    eps = 1e-6
    blocks = (
        torch.randn((sources - 1, tokens, hidden), dtype=torch.bfloat16, device="cuda")
        * 0.5
    )
    last = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
    addend = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.25
    queries = torch.randn((2, hidden), dtype=torch.float32, device="cuda") * 0.5
    weight = torch.randn((2, hidden), dtype=torch.float32, device="cuda") * 0.5 + 1.0
    out = torch.empty((2, tokens, hidden), dtype=torch.bfloat16, device="cuda")

    kernel = VecResidualMixKernel(
        hidden, sources, has_addend=True, normalize=True, eps=eps, norm_eps=eps
    )
    compiled = b12x_compile(
        kernel,
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int64(blocks.stride(0)),
        Int64(blocks.stride(1)),
        Int64(last.stride(0)),
        Int64(addend.stride(0)),
        Int64(out.stride(0)),
        Int64(out.stride(1)),
        Int32(tokens),
        Int32(2),
        current_cuda_stream(),
    )
    run_compiled(
        compiled,
        (
            make_ptr(
                BFloat16, blocks.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, last.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, addend.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Float32, queries.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Float32, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            Int64(blocks.stride(0)),
            Int64(blocks.stride(1)),
            Int64(last.stride(0)),
            Int64(addend.stride(0)),
            Int64(out.stride(0)),
            Int64(out.stride(1)),
            Int32(tokens),
            Int32(2),
            current_cuda_stream(),
        ),
    )

    stack = torch.cat(
        [blocks.float(), (last.float() + addend.float()).unsqueeze(0)], dim=0
    )
    rstd = torch.rsqrt(stack.square().mean(dim=-1, keepdim=True) + eps)
    for qi in range(2):
        logits = torch.einsum("sth,h->st", stack * rstd, queries[qi])
        probs = torch.softmax(logits, dim=0)
        mixed = torch.einsum("st,sth->th", probs, stack * rstd)
        out_rstd = torch.rsqrt(mixed.square().mean(dim=-1, keepdim=True) + eps)
        ref = (mixed * out_rstd * weight[qi]).to(torch.bfloat16)
        assert (out[qi].float() - ref.float()).abs().max().item() < 5e-2


def test_splitk_router_gemv_validation():
    from b12x.moe._inkling2_splitk_router import SplitKRouterGemvKernel

    for bad_n in (0, -16, 8, 24):
        with pytest.raises(ValueError):
            SplitKRouterGemvKernel(bad_n, 2304, 6)
    for bad_k in (0, -64, 32, 100):
        with pytest.raises(ValueError):
            SplitKRouterGemvKernel(128, bad_k, 1)
    for bad_splits in (0, -1, 5, 8, 64):
        with pytest.raises(ValueError):
            SplitKRouterGemvKernel(128, 2304, bad_splits)
    for bad_rows in (-1, 0, 9):
        with pytest.raises(ValueError):
            SplitKRouterGemvKernel.validate_rows(bad_rows)
    for good_rows in (1, 4, 8):
        SplitKRouterGemvKernel.validate_rows(good_rows)

    n, k, splits, rows = 128, 2304, 6, 4
    kernel = SplitKRouterGemvKernel(n, k, splits)
    x = torch.empty((rows, k), dtype=torch.bfloat16, device="cuda")
    w = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
    partials = torch.empty((splits, rows, n), dtype=torch.float32, device="cuda")

    # CPU tensor rejection.
    with pytest.raises(ValueError, match="CUDA"):
        kernel.launch(None, x.cpu(), w, partials)
    with pytest.raises(ValueError, match="CUDA"):
        kernel.launch(None, x, w.cpu(), partials)
    with pytest.raises(ValueError, match="CUDA"):
        kernel.launch(None, x, w, partials.cpu())

    # Dtype rejection.
    with pytest.raises(ValueError, match="dtype"):
        kernel.launch(None, x.float(), w, partials)
    with pytest.raises(ValueError, match="dtype"):
        kernel.launch(None, x, w.float(), partials)
    with pytest.raises(ValueError, match="dtype"):
        kernel.launch(None, x, w, partials.to(torch.bfloat16))

    # Shape and rows rejection (including reused [splits, MAX_ROWS, n] partials with rows < MAX_ROWS).
    with pytest.raises(ValueError, match="2-D"):
        kernel.launch(None, x.unsqueeze(0), w, partials)
    with pytest.raises(ValueError, match="rows"):
        kernel.launch(
            None,
            torch.empty(
                (SplitKRouterGemvKernel.MAX_ROWS + 1, k),
                dtype=torch.bfloat16,
                device="cuda",
            ),
            w,
            torch.empty(
                (splits, SplitKRouterGemvKernel.MAX_ROWS + 1, n),
                dtype=torch.float32,
                device="cuda",
            ),
        )
    with pytest.raises(ValueError, match="shape"):
        kernel.launch(
            None,
            torch.empty((rows, k - 64), dtype=torch.bfloat16, device="cuda"),
            w,
            partials,
        )
    with pytest.raises(ValueError, match="shape"):
        kernel.launch(
            None,
            x,
            torch.empty((n + 16, k), dtype=torch.bfloat16, device="cuda"),
            partials,
        )
    reused_partials = torch.empty(
        (splits, SplitKRouterGemvKernel.MAX_ROWS, n), dtype=torch.float32, device="cuda"
    )
    with pytest.raises(ValueError, match="partials must have shape"):
        kernel.launch(None, x, w, reused_partials)
    with pytest.raises(ValueError, match="partials must have shape"):
        kernel.launch(
            None,
            x,
            w,
            torch.empty((splits - 1, rows, n), dtype=torch.float32, device="cuda"),
        )

    # Contiguity and unit inner-stride rejection.
    with pytest.raises(ValueError, match="inner stride"):
        kernel.launch(
            None,
            torch.empty((k, rows), dtype=torch.bfloat16, device="cuda").t(),
            w,
            partials,
        )
    with pytest.raises(ValueError, match="inner stride"):
        kernel.launch(
            None,
            x,
            torch.empty((k, n), dtype=torch.bfloat16, device="cuda").t(),
            partials,
        )
    with pytest.raises(ValueError, match="contiguous"):
        kernel.launch(
            None,
            x,
            w,
            torch.empty(
                (splits, n, rows), dtype=torch.float32, device="cuda"
            ).transpose(1, 2),
        )

    # 16-byte base-pointer alignment rejection (with aligned row strides).
    x_misaligned_ptr = torch.empty((rows, k + 8), dtype=torch.bfloat16, device="cuda")[
        :, 1 : 1 + k
    ]
    with pytest.raises(ValueError, match="16-byte aligned"):
        kernel.launch(None, x_misaligned_ptr, w, partials)
    w_misaligned_ptr = torch.empty((n, k + 8), dtype=torch.bfloat16, device="cuda")[
        :, 1 : 1 + k
    ]
    with pytest.raises(ValueError, match="16-byte aligned"):
        kernel.launch(None, x, w_misaligned_ptr, partials)
    p_misaligned_ptr = torch.empty(
        splits * rows * n + 1, dtype=torch.float32, device="cuda"
    )[1:].view(splits, rows, n)
    with pytest.raises(ValueError, match="16-byte aligned"):
        kernel.launch(None, x, w, p_misaligned_ptr)

    # 16-byte row-stride alignment rejection (with 16-byte aligned base pointers).
    x_misaligned_stride = torch.empty(
        (rows, k + 2), dtype=torch.bfloat16, device="cuda"
    )[:, :k]
    with pytest.raises(ValueError, match="row stride"):
        kernel.launch(None, x_misaligned_stride, w, partials)
    w_misaligned_stride = torch.empty((n, k + 2), dtype=torch.bfloat16, device="cuda")[
        :, :k
    ]
    with pytest.raises(ValueError, match="row stride"):
        kernel.launch(None, x, w_misaligned_stride, partials)


def test_relative_decode_contract_validation():
    from b12x.attention import relative_decode
    from b12x.attention.relative_decode._tuning import (
        RelativeDecodeConfig,
        RelativeDecodeQuery,
        _validate_config,
        validate_query,
    )

    # Ring commit where window_left + max_q_per_req > page_or_window would race across split-KV CTAs.
    bad_query = RelativeDecodeQuery(
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        is_window=True,
        commit_ring=True,
        page_or_window=1024,
        window_left=1023,
        rel_extent=1024,
        max_batch=1,
        max_q_per_req=2,
        max_total_q=2,
        sm_count=188,
    )
    with pytest.raises(ValueError, match="window_left \\+ max_q_per_req"):
        validate_query(bad_query)
    assert not relative_decode.supports(
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        is_window=True,
        commit_ring=True,
        page_or_window=1024,
        window_left=1023,
        rel_extent=1024,
        max_q_per_req=2,
    )

    # Padded ring (1152 >= 1023 + 16) and uncommitted staged verify stay valid.
    assert relative_decode.supports(
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        is_window=True,
        commit_ring=True,
        page_or_window=1152,
        window_left=1023,
        rel_extent=1024,
        max_q_per_req=16,
    )
    assert relative_decode.supports(
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        is_window=True,
        commit_ring=False,
        page_or_window=1024,
        window_left=1023,
        rel_extent=1024,
        max_q_per_req=4,
    )

    valid_query = RelativeDecodeQuery(
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        is_window=True,
        commit_ring=True,
        page_or_window=1024,
        window_left=1023,
        rel_extent=1024,
        max_batch=1,
        max_q_per_req=1,
        max_total_q=1,
        sm_count=188,
    )
    for bad_cfg in (
        RelativeDecodeConfig(
            split_kv=False,
            max_splits=1,
            stage_rows=16,
            num_stages=0,
            num_consumer_warps=1,
            min_tiles_per_split=2,
        ),
        RelativeDecodeConfig(
            split_kv=False,
            max_splits=1,
            stage_rows=16,
            num_stages=4,
            num_consumer_warps=1,
            min_tiles_per_split=0,
        ),
        RelativeDecodeConfig(
            split_kv=False,
            max_splits=1,
            stage_rows=32,
            num_stages=4,
            num_consumer_warps=1,
            min_tiles_per_split=2,
        ),
        RelativeDecodeConfig(
            split_kv=True,
            max_splits=64,
            stage_rows=16,
            num_stages=4,
            num_consumer_warps=1,
            min_tiles_per_split=2,
        ),
    ):
        with pytest.raises(ValueError):
            _validate_config(valid_query, bad_cfg)


def test_relative_prefill_gqa4_and_config_validation():
    from b12x.attention import relative_prefill
    from b12x.attention.relative_prefill._tuning import (
        RelativePrefillConfig,
        RelativePrefillQuery,
        _default_config,
        _validate_config,
    )

    for window_left, max_total_q in (
        (-1, 64),
        (-1, 128),
        (-1, 2048),
        (1023, 512),
        (1023, 1024),
        (1023, 2048),
    ):
        assert relative_prefill.supports(
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            page_size=128,
            rel_extent=1024,
            max_total_q=max_total_q,
            window_left=window_left,
        )
        q = RelativePrefillQuery(
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            page_size=128,
            rel_extent=1024,
            max_batch=1,
            max_total_q=max_total_q,
            sm_count=188,
            window_left=window_left,
        )
        cfg = _default_config(q)
        _validate_config(q, cfg)

    win_q = RelativePrefillQuery(
        num_q_heads=24,
        num_kv_heads=8,
        head_dim=128,
        page_size=128,
        rel_extent=1024,
        max_batch=1,
        max_total_q=128,
        sm_count=188,
        window_left=1023,
    )
    for bad_cfg in (
        RelativePrefillConfig(
            q_tile_tokens=16,
            grouped=False,
            stage_rows=64,
            bn_sub=64,
            num_stages=3,
            split_kv=True,
            max_splits=2,
            min_stages_per_split=4,
        ),
        RelativePrefillConfig(
            q_tile_tokens=16,
            grouped=False,
            stage_rows=64,
            bn_sub=64,
            num_stages=0,
            split_kv=False,
            max_splits=1,
            min_stages_per_split=4,
        ),
        RelativePrefillConfig(
            q_tile_tokens=16,
            grouped=False,
            stage_rows=64,
            bn_sub=64,
            num_stages=3,
            split_kv=False,
            max_splits=1,
            min_stages_per_split=0,
        ),
        RelativePrefillConfig(
            q_tile_tokens=16,
            grouped=False,
            stage_rows=32,
            bn_sub=32,
            num_stages=3,
            split_kv=False,
            max_splits=1,
            min_stages_per_split=4,
        ),
    ):
        with pytest.raises(ValueError):
            _validate_config(win_q, bad_cfg)


def test_relative_attention_bind_validation():
    from b12x.attention import relative_decode, relative_prefill
    from b12x.preparation import PreparationSession, PreparedCall

    heads, kv_heads, dim, window, seq = 24, 8, 128, 1024, 64
    q = torch.zeros((seq, heads, dim), dtype=torch.bfloat16, device="cuda")
    gate = torch.zeros_like(q)
    gated = torch.zeros_like(q)
    bias = torch.zeros((seq, heads, window), dtype=torch.bfloat16, device="cuda")
    sink = torch.zeros((heads,), dtype=torch.bfloat16, device="cuda")
    k_staged = torch.zeros(
        (1, window + seq, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda"
    )
    v_staged = torch.zeros_like(k_staged)
    pt = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    lengths = torch.tensor([seq], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, seq], dtype=torch.int32, device="cuda")

    qd = torch.zeros((2, heads, dim), dtype=torch.bfloat16, device="cuda")
    kd = torch.zeros((2, kv_heads, dim), dtype=torch.bfloat16, device="cuda")
    vd = torch.zeros_like(kd)
    gd = torch.zeros_like(qd)
    od = torch.zeros_like(qd)
    bd = torch.zeros((2, heads, window), dtype=torch.bfloat16, device="cuda")
    ring_k = torch.zeros(
        (2, window, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda"
    )
    ring_v = torch.zeros_like(ring_k)
    sk = torch.zeros(
        (1, window + 2, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda"
    )
    sv = torch.zeros_like(sk)
    sr = torch.tensor([1], dtype=torch.int64, device="cuda")
    st = torch.tensor([16], dtype=torch.int64, device="cuda")
    dcu = torch.tensor([0, 2], dtype=torch.int32, device="cuda")

    with PreparationSession(
        device="cuda", autotune=False, compile_workers=2
    ) as session:
        p_plan = relative_prefill.plan(
            relative_prefill.Caps(
                device="cuda",
                num_q_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=dim,
                page_size=128,
                rel_extent=window,
                max_batch=1,
                max_total_q=seq,
                window_left=window - 1,
            )
        )
        d_plan = relative_decode.plan(
            relative_decode.Caps(
                device="cuda",
                num_q_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=dim,
                is_window=True,
                commit_ring=False,
                page_or_window=window,
                window_left=window - 1,
                rel_extent=window,
                max_batch=1,
                max_q_per_req=2,
                max_total_q=2,
            )
        )

        def _prep_p(state):
            b = state.bind(
                plan=p_plan,
                scratch=(),
                q=q,
                k_cache=k_staged,
                v_cache=v_staged,
                page_table=pt,
                lengths=lengths,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=gated,
            )
            return PreparedCall(run=lambda: state.run(b), output=gated, owners=(b,))

        def _prep_d(state):
            from b12x.attention.relative_decode._preparation import scratch_specs

            sc = [
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in scratch_specs(state.query, state.config, qd.device)
            ]
            b = state.bind(
                plan=d_plan,
                scratch=sc,
                q=qd,
                new_k=kd,
                new_v=vd,
                k_cache=ring_k,
                v_cache=ring_v,
                staged_k=sk,
                staged_v=sv,
                starts=st,
                cu_seqlens_q=dcu,
                bias=bd,
                gate=gd,
                sink=sink,
                gated=od,
                state_rows=sr,
            )
            return PreparedCall(run=lambda: state.run(b), output=od, owners=(*sc, b))

        session.prepare(
            (
                p_plan.request(name="bind_val_p", prepare_call=_prep_p),
                d_plan.request(name="bind_val_d", prepare_call=_prep_d),
            )
        )
        d_sc = [
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in d_plan.scratch_specs()
        ]

        # Wrong dtype
        with pytest.raises(ValueError, match="dtype"):
            relative_prefill.bind(
                p_plan,
                scratch=(),
                q=q.float(),
                k_cache=k_staged,
                v_cache=v_staged,
                page_table=pt,
                lengths=lengths,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=gated,
            )
        # Undersized staged window k_cache
        with pytest.raises(ValueError, match="staged k_cache"):
            relative_prefill.bind(
                p_plan,
                scratch=(),
                q=q,
                k_cache=k_staged[:, :window],
                v_cache=v_staged[:, :window],
                page_table=pt,
                lengths=lengths,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=gated,
            )
        # Short bias extent
        with pytest.raises(ValueError, match="bias"):
            relative_prefill.bind(
                p_plan,
                scratch=(),
                q=q,
                k_cache=k_staged,
                v_cache=v_staged,
                page_table=pt,
                lengths=lengths,
                cu_seqlens_q=cu,
                bias=bias[:, :, :64].contiguous(),
                gate=gate,
                sink=sink,
                gated=gated,
            )
        # Wrong 1-D sink length
        with pytest.raises(ValueError, match="sink"):
            relative_prefill.bind(
                p_plan,
                scratch=(),
                q=q,
                k_cache=k_staged,
                v_cache=v_staged,
                page_table=pt,
                lengths=lengths,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink[: heads - 1],
                gated=gated,
            )
        # Wrong 2-D sink rows
        with pytest.raises(ValueError, match="sink"):
            relative_decode.bind(
                d_plan,
                scratch=d_sc,
                q=qd,
                new_k=kd,
                new_v=vd,
                k_cache=ring_k,
                v_cache=ring_v,
                staged_k=sk,
                staged_v=sv,
                starts=st,
                cu_seqlens_q=dcu,
                bias=bd,
                gate=gd,
                sink=torch.zeros((3, heads), dtype=torch.bfloat16, device="cuda"),
                gated=od,
                state_rows=sr,
            )
        # Undersized staged_k
        with pytest.raises(ValueError, match="staged_k"):
            relative_decode.bind(
                d_plan,
                scratch=d_sc,
                q=qd,
                new_k=kd,
                new_v=vd,
                k_cache=ring_k,
                v_cache=ring_v,
                staged_k=sk[:, :window],
                staged_v=sv[:, :window],
                starts=st,
                cu_seqlens_q=dcu,
                bias=bd,
                gate=gd,
                sink=sink,
                gated=od,
                state_rows=sr,
            )
        # Wrong new_k shape
        with pytest.raises(ValueError, match="new_k"):
            relative_decode.bind(
                d_plan,
                scratch=d_sc,
                q=qd,
                new_k=kd[:1],
                new_v=vd,
                k_cache=ring_k,
                v_cache=ring_v,
                staged_k=sk,
                staged_v=sv,
                starts=st,
                cu_seqlens_q=dcu,
                bias=bd,
                gate=gd,
                sink=sink,
                gated=od,
                state_rows=sr,
            )


def _relative_prefill_reference(
    q, k_fp8, v_fp8, rel, gate, sink, scale, window_left=-1
):
    seq, heads, _ = q.shape
    kv_heads = k_fp8.shape[1]
    kf = k_fp8.float().repeat_interleave(heads // kv_heads, dim=1)
    vf = v_fp8.float().repeat_interleave(heads // kv_heads, dim=1)
    scores = torch.einsum("ihd,jhd->hij", q.float(), kf) * scale
    rows = torch.arange(seq, device=q.device)
    dist = rows[:, None] - rows[None, :]
    rel_extent = rel.shape[2]
    inside = (dist >= 0) & (dist < rel_extent)
    bias = (
        rel.float()
        .permute(1, 0, 2)
        .gather(2, dist.clamp(0, rel_extent - 1).expand(heads, seq, seq))
    )
    scores = scores + torch.where(inside, bias, 0.0)
    mask = dist < 0
    if window_left >= 0:
        mask = mask | (dist > window_left)
    scores = scores.masked_fill(mask, float("-inf"))
    sink_2d = sink.unsqueeze(0).expand(seq, heads) if sink.ndim == 1 else sink
    logits = torch.cat([scores, sink_2d.float().t().unsqueeze(-1)], dim=-1)
    probs = torch.softmax(logits, dim=-1)[..., :-1]
    return (torch.einsum("hij,jhd->ihd", probs, vf) * torch.sigmoid(gate.float())).to(
        torch.bfloat16
    )


@pytest.mark.parametrize(
    ("window_left", "split_kv"),
    [(-1, False), (-1, True), (1023, False)],
)
def test_relative_prefill_sink_1d_and_2d_oracle(window_left, split_kv):
    """1-D [Hq] and 2-D [T, Hq] sinks must match the FP32 oracle with zero OOB reads for q_row >= 1."""
    from b12x.attention import relative_prefill
    from b12x.attention.relative_prefill._tuning import RelativePrefillConfig
    from b12x.preparation import PreparationSession, PreparedCall

    torch.manual_seed(17 + int(split_kv) + max(0, window_left))
    heads, kv_heads, dim, rel_extent, seq = 24, 8, 128, 1024, 128
    scale = dim**-0.5
    window_size = (window_left + 1) if window_left >= 0 else 0

    q = torch.randn((seq, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    k_fp8 = (
        torch.randn((seq, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    ).to(torch.float8_e4m3fn)
    v_fp8 = (
        torch.randn((seq, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    ).to(torch.float8_e4m3fn)
    rel = (
        torch.randn((seq, heads, rel_extent), dtype=torch.bfloat16, device="cuda") * 0.1
    )
    gate = torch.randn((seq, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    # Place 1-D sink inside a larger poisoned buffer so any OOB read past row 0 produces NaN/huge drift.
    sink_backing = torch.full((seq, heads), 1e4, dtype=torch.bfloat16, device="cuda")
    sink_1d = torch.randn((heads,), dtype=torch.bfloat16, device="cuda") * 0.8
    sink_backing[0].copy_(sink_1d)
    sink_1d_view = sink_backing[0]
    sink_2d = torch.randn((seq, heads), dtype=torch.bfloat16, device="cuda") * 0.8

    if window_left < 0:
        k_cache = k_fp8.view(1, seq, kv_heads, dim).contiguous()
        v_cache = v_fp8.view(1, seq, kv_heads, dim).contiguous()
        page_table = torch.tensor([[0]], dtype=torch.int32, device="cuda")
    else:
        k_cache = torch.zeros(
            (1, window_size + seq, kv_heads, dim),
            dtype=torch.float8_e4m3fn,
            device="cuda",
        )
        v_cache = torch.zeros_like(k_cache)
        k_cache[0, window_size : window_size + seq] = k_fp8
        v_cache[0, window_size : window_size + seq] = v_fp8
        page_table = torch.zeros((1, 1), dtype=torch.int32, device="cuda")

    lengths = torch.tensor([seq], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, seq], dtype=torch.int32, device="cuda")
    out_1d = torch.empty_like(q)
    out_2d = torch.empty_like(q)

    override = RelativePrefillConfig(
        q_tile_tokens=64 if window_left < 0 else 16,
        grouped=window_left < 0,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=split_kv,
        max_splits=2 if split_kv else 1,
        min_stages_per_split=1,
    )

    with PreparationSession(
        device="cuda", autotune=False, compile_workers=2
    ) as session:
        p_plan = relative_prefill.plan(
            relative_prefill.Caps(
                device="cuda",
                num_q_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=dim,
                page_size=seq,
                rel_extent=rel_extent,
                max_batch=1,
                max_total_q=seq,
                window_left=window_left,
            ),
            override=override,
        )

        def _prep(state):
            from b12x.attention.relative_prefill._preparation import scratch_specs

            sc = [
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in scratch_specs(state.query, state.config, q.device)
            ]
            b = state.bind(
                plan=p_plan,
                scratch=sc,
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=page_table,
                lengths=lengths,
                cu_seqlens_q=cu,
                bias=rel,
                gate=gate,
                sink=sink_1d_view,
                gated=out_1d,
                softmax_scale=scale,
            )
            return PreparedCall(
                run=lambda: state.run(b), output=out_1d, owners=(*sc, b)
            )

        session.prepare(
            (
                p_plan.request(
                    name=f"prefill_sink_{window_left}_{split_kv}", prepare_call=_prep
                ),
            )
        )
        sc = [
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in p_plan.scratch_specs()
        ]
        b1 = relative_prefill.bind(
            p_plan,
            scratch=sc,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            lengths=lengths,
            cu_seqlens_q=cu,
            bias=rel,
            gate=gate,
            sink=sink_1d_view,
            gated=out_1d,
            softmax_scale=scale,
        )
        b2 = relative_prefill.bind(
            p_plan,
            scratch=sc,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            lengths=lengths,
            cu_seqlens_q=cu,
            bias=rel,
            gate=gate,
            sink=sink_2d,
            gated=out_2d,
            softmax_scale=scale,
        )
        relative_prefill.run(b1)
        relative_prefill.run(b2)

    ref_1d = _relative_prefill_reference(
        q, k_fp8, v_fp8, rel, gate, sink_1d, scale, window_left=window_left
    )
    ref_2d = _relative_prefill_reference(
        q, k_fp8, v_fp8, rel, gate, sink_2d, scale, window_left=window_left
    )
    assert (out_1d.float() - ref_1d.float()).abs().max().item() < 2.5e-2
    assert (out_2d.float() - ref_2d.float()).abs().max().item() < 2.5e-2


def _relative_decode_reference(
    *,
    q,
    new_k,
    new_v,
    k_cache_before,
    v_cache_before,
    starts,
    cu_seqlens_q,
    bias,
    gate,
    sink,
    scale,
    is_window,
    page_or_window,
    window_left,
    state_rows=None,
    page_table=None,
):
    total_q, heads, dim = q.shape
    kv_heads = new_k.shape[1]
    group = heads // kv_heads
    rel_extent = bias.shape[2]
    new_k_fp8 = new_k.to(torch.float8_e4m3fn).float()
    new_v_fp8 = new_v.to(torch.float8_e4m3fn).float()
    out = torch.zeros((total_q, heads, dim), dtype=torch.bfloat16, device=q.device)

    for r in range(starts.shape[0]):
        q_start = int(cu_seqlens_q[r].item())
        q_end = int(cu_seqlens_q[r + 1].item())
        qo_len = q_end - q_start
        start = int(starts[r].item())
        for t_loc in range(qo_len):
            q_row = q_start + t_loc
            q_pos = start + t_loc
            k_lo = max(0, q_pos - window_left) if is_window else 0
            positions = list(range(k_lo, q_pos + 1))
            ks = []
            vs = []
            for pos in positions:
                if pos < start:
                    if is_window:
                        srow = int(state_rows[r].item())
                        slot = pos % page_or_window
                        ks.append(k_cache_before[srow, slot].float())
                        vs.append(v_cache_before[srow, slot].float())
                    else:
                        pid = int(page_table[r, pos // page_or_window].item())
                        poff = pos % page_or_window
                        ks.append(k_cache_before[pid, poff].float())
                        vs.append(v_cache_before[pid, poff].float())
                else:
                    ks.append(new_k_fp8[q_start + (pos - start)])
                    vs.append(new_v_fp8[q_start + (pos - start)])
            k_mat = torch.stack(ks, dim=0).repeat_interleave(group, dim=1)  # [L, Hq, D]
            v_mat = torch.stack(vs, dim=0).repeat_interleave(group, dim=1)
            scores = torch.einsum("hd,lhd->hl", q[q_row].float(), k_mat) * scale
            pos_t = torch.tensor(positions, device=q.device, dtype=torch.int64)
            dist = q_pos - pos_t
            inside = (dist >= 0) & (dist < rel_extent)
            b_row = (
                bias[q_row]
                .float()
                .gather(1, dist.clamp(0, rel_extent - 1).unsqueeze(0).expand(heads, -1))
            )
            scores = scores + torch.where(inside.unsqueeze(0), b_row, 0.0)
            sink_vec = sink.float() if sink.ndim == 1 else sink[q_row].float()
            logits = torch.cat([scores, sink_vec.unsqueeze(-1)], dim=-1)
            probs = torch.softmax(logits, dim=-1)[..., :-1]
            attn = torch.einsum("hl,lhd->hd", probs, v_mat)
            out[q_row] = (attn * torch.sigmoid(gate[q_row].float())).to(torch.bfloat16)
    return out


@pytest.mark.parametrize(
    ("mode", "split_kv", "sink_1d"),
    [
        ("window_commit_single", False, False),
        ("window_commit_single", True, True),
        ("window_commit_verify", True, False),
        ("window_commit_verify", True, True),
        ("window_staged_verify", False, True),
        ("paged_verify", True, False),
        ("paged_verify", True, True),
    ],
)
def test_relative_decode_fp32_oracle_modes(mode, split_kv, sink_1d):
    """FP32 oracle verification across windowed commit, staged verify, paged KV, split-KV, and 1-D/2-D sink."""
    from b12x.attention import relative_decode
    from b12x.attention.relative_decode._tuning import RelativeDecodeConfig
    from b12x.preparation import PreparationSession, PreparedCall

    torch.manual_seed(31 + hash((mode, split_kv, sink_1d)) % 1000)
    heads, kv_heads, dim, rel_extent = 32, 4, 128, 1024
    scale = dim**-0.5

    if mode == "window_commit_single":
        is_window, commit_ring, page_or_window, window_left = True, True, 1024, 1023
        qo_lens = [1, 1]
        max_q_per_req = 1
        starts_list = [1030, 145]
    elif mode == "window_commit_verify":
        is_window, commit_ring, page_or_window, window_left = True, True, 1152, 1023
        qo_lens = [4, 3]
        max_q_per_req = 4
        starts_list = [1200, 180]
    elif mode == "window_staged_verify":
        is_window, commit_ring, page_or_window, window_left = True, False, 1024, 1023
        qo_lens = [3, 2]
        max_q_per_req = 4
        starts_list = [210, 95]
    else:
        is_window, commit_ring, page_or_window, window_left = False, False, 64, -1
        qo_lens = [4, 2]
        max_q_per_req = 4
        starts_list = [200, 130]

    batch = len(qo_lens)
    total_q = sum(qo_lens)
    cu_list = [0]
    for ql in qo_lens:
        cu_list.append(cu_list[-1] + ql)

    q = torch.randn((total_q, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    new_k = (
        torch.randn((total_q, kv_heads, dim), dtype=torch.bfloat16, device="cuda")
        * 0.25
    )
    new_v = (
        torch.randn((total_q, kv_heads, dim), dtype=torch.bfloat16, device="cuda")
        * 0.25
    )
    bias = (
        torch.randn((total_q, heads, rel_extent), dtype=torch.bfloat16, device="cuda")
        * 0.08
    )
    gate = (
        torch.randn((total_q, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    )
    if sink_1d:
        sink_backing = torch.full(
            (max(total_q, 2), heads), 1e4, dtype=torch.bfloat16, device="cuda"
        )
        sink_vals = torch.randn((heads,), dtype=torch.bfloat16, device="cuda") * 0.8
        sink_backing[0].copy_(sink_vals)
        sink = sink_backing[0]
    else:
        sink = torch.randn((total_q, heads), dtype=torch.bfloat16, device="cuda") * 0.8
    out = torch.empty_like(q)
    starts = torch.tensor(starts_list, dtype=torch.int64, device="cuda")
    cu = torch.tensor(cu_list, dtype=torch.int32, device="cuda")

    state_rows = None
    page_table = None
    staged_k = None
    staged_v = None
    if is_window:
        k_cache = (
            torch.randn(
                (batch + 1, page_or_window, kv_heads, dim),
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.25
        ).to(torch.float8_e4m3fn)
        v_cache = (
            torch.randn(
                (batch + 1, page_or_window, kv_heads, dim),
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.25
        ).to(torch.float8_e4m3fn)
        state_rows = torch.arange(1, batch + 1, dtype=torch.int64, device="cuda")
        if not commit_ring:
            staged_k = torch.zeros(
                (batch, page_or_window + max_q_per_req, kv_heads, dim),
                dtype=torch.float8_e4m3fn,
                device="cuda",
            )
            staged_v = torch.zeros_like(staged_k)
    else:
        max_pages = 8
        num_pages = batch * max_pages
        k_cache = (
            torch.randn(
                (num_pages, page_or_window, kv_heads, dim),
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.25
        ).to(torch.float8_e4m3fn)
        v_cache = (
            torch.randn(
                (num_pages, page_or_window, kv_heads, dim),
                dtype=torch.bfloat16,
                device="cuda",
            )
            * 0.25
        ).to(torch.float8_e4m3fn)
        page_table = (
            torch.arange(num_pages, dtype=torch.int32, device="cuda")
            .view(batch, max_pages)
            .contiguous()
        )

    k_cache_before = k_cache.clone()
    v_cache_before = v_cache.clone()
    row_groups = (heads // kv_heads * max_q_per_req + 15) // 16
    override = RelativeDecodeConfig(
        split_kv=split_kv,
        max_splits=4 if split_kv else 1,
        stage_rows=16,
        num_stages=4,
        num_consumer_warps=max(2, row_groups),
        min_tiles_per_split=2,
    )

    with PreparationSession(
        device="cuda", autotune=False, compile_workers=2
    ) as session:
        d_plan = relative_decode.plan(
            relative_decode.Caps(
                device="cuda",
                num_q_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=dim,
                is_window=is_window,
                commit_ring=commit_ring,
                page_or_window=page_or_window,
                window_left=window_left,
                rel_extent=rel_extent,
                max_batch=batch,
                max_q_per_req=max_q_per_req,
                max_total_q=total_q,
            ),
            override=override,
        )

        def _prep(state):
            from b12x.attention.relative_decode._preparation import scratch_specs

            sc = [
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in scratch_specs(state.query, state.config, q.device)
            ]
            # Prime against scratch copies of the caches so preparation does not mutate k_cache/v_cache.
            kc_tmp = k_cache_before.clone()
            vc_tmp = v_cache_before.clone()
            b = state.bind(
                plan=d_plan,
                scratch=sc,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=kc_tmp,
                v_cache=vc_tmp,
                staged_k=staged_k,
                staged_v=staged_v,
                page_table=page_table,
                state_rows=state_rows,
                starts=starts,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out,
                softmax_scale=scale,
            )
            return PreparedCall(
                run=lambda: state.run(b), output=out, owners=(*sc, kc_tmp, vc_tmp, b)
            )

        session.prepare(
            (
                d_plan.request(
                    name=f"decode_{mode}_{split_kv}_{sink_1d}", prepare_call=_prep
                ),
            )
        )
        sc = [
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in d_plan.scratch_specs()
        ]
        binding = relative_decode.bind(
            d_plan,
            scratch=sc,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache,
            v_cache=v_cache,
            staged_k=staged_k,
            staged_v=staged_v,
            page_table=page_table,
            state_rows=state_rows,
            starts=starts,
            cu_seqlens_q=cu,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out,
            softmax_scale=scale,
        )
        relative_decode.run(binding)

    ref = _relative_decode_reference(
        q=q,
        new_k=new_k,
        new_v=new_v,
        k_cache_before=k_cache_before,
        v_cache_before=v_cache_before,
        starts=starts,
        cu_seqlens_q=cu,
        bias=bias,
        gate=gate,
        sink=sink,
        scale=scale,
        is_window=is_window,
        page_or_window=page_or_window,
        window_left=window_left,
        state_rows=state_rows,
        page_table=page_table,
    )
    assert torch.isfinite(out).all()
    assert (out.float() - ref.float()).abs().max().item() < 2.5e-2

    # Verify fused KV cache writes.
    new_k_u8 = new_k.to(torch.float8_e4m3fn).view(torch.uint8)
    new_v_u8 = new_v.to(torch.float8_e4m3fn).view(torch.uint8)
    for r, ql in enumerate(qo_lens):
        q_start = cu_list[r]
        start = starts_list[r]
        for tok in range(ql):
            if is_window and commit_ring:
                srow = int(state_rows[r].item())
                slot = (start + tok) % page_or_window
                assert torch.equal(
                    k_cache[srow, slot].view(torch.uint8), new_k_u8[q_start + tok]
                )
                assert torch.equal(
                    v_cache[srow, slot].view(torch.uint8), new_v_u8[q_start + tok]
                )
            elif is_window and not commit_ring:
                assert torch.equal(
                    staged_k[r, page_or_window + tok].view(torch.uint8),
                    new_k_u8[q_start + tok],
                )
                assert torch.equal(
                    staged_v[r, page_or_window + tok].view(torch.uint8),
                    new_v_u8[q_start + tok],
                )
            else:
                pid = int(page_table[r, (start + tok) // page_or_window].item())
                poff = (start + tok) % page_or_window
                assert torch.equal(
                    k_cache[pid, poff].view(torch.uint8), new_k_u8[q_start + tok]
                )
                assert torch.equal(
                    v_cache[pid, poff].view(torch.uint8), new_v_u8[q_start + tok]
                )
    if is_window and not commit_ring:
        assert torch.equal(k_cache.view(torch.uint8), k_cache_before.view(torch.uint8))
        assert torch.equal(v_cache.view(torch.uint8), v_cache_before.view(torch.uint8))


@pytest.mark.parametrize("split_kv", [False, True])
def test_relative_decode_state_row_zero_commit_and_inactive_guard(split_kv):
    """Active state_row == 0 commits KV updates matching FP32 oracle; inactive qo_len == 0 does not mutate row 0."""
    from b12x.attention import relative_decode
    from b12x.attention.relative_decode._preparation import scratch_specs
    from b12x.attention.relative_decode._tuning import RelativeDecodeConfig
    from b12x.preparation import PreparationSession, PreparedCall

    torch.manual_seed(47 + int(split_kv))
    heads, kv_heads, dim, window, rel_extent = 32, 4, 128, 1024, 1024
    scale = dim**-0.5

    q = torch.randn((2, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    new_k = torch.randn((2, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    new_v = torch.randn((2, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    bias = (
        torch.randn((2, heads, rel_extent), dtype=torch.bfloat16, device="cuda") * 0.08
    )
    gate = torch.randn((2, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    sink = torch.randn((2, heads), dtype=torch.bfloat16, device="cuda") * 0.8
    out_active = torch.empty_like(q)
    out_inactive = torch.empty_like(q)

    k_cache_init = (
        torch.randn((2, window, kv_heads, dim), dtype=torch.bfloat16, device="cuda")
        * 0.25
    ).to(torch.float8_e4m3fn)
    v_cache_init = (
        torch.randn((2, window, kv_heads, dim), dtype=torch.bfloat16, device="cuda")
        * 0.25
    ).to(torch.float8_e4m3fn)
    k_cache_active = k_cache_init.clone()
    v_cache_active = v_cache_init.clone()
    k_cache_inactive = k_cache_init.clone()
    v_cache_inactive = v_cache_init.clone()

    state_rows = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    starts = torch.tensor([1030, 145], dtype=torch.int64, device="cuda")
    cu_active = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    # Request 0 targets state_row == 0 with qo_len == 0 (inactive); request 1 is active on row 1.
    cu_inactive = torch.tensor([0, 0, 1], dtype=torch.int32, device="cuda")

    override = RelativeDecodeConfig(
        split_kv=split_kv,
        max_splits=4 if split_kv else 1,
        stage_rows=16,
        num_stages=4,
        num_consumer_warps=2,
        min_tiles_per_split=2,
    )

    with PreparationSession(
        device="cuda", autotune=False, compile_workers=2
    ) as session:
        d_plan = relative_decode.plan(
            relative_decode.Caps(
                device="cuda",
                num_q_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=dim,
                is_window=True,
                commit_ring=True,
                page_or_window=window,
                window_left=window - 1,
                rel_extent=rel_extent,
                max_batch=2,
                max_q_per_req=1,
                max_total_q=2,
            ),
            override=override,
        )

        def _prep(state):
            sc = [
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in scratch_specs(state.query, state.config, q.device)
            ]
            kc_tmp = k_cache_init.clone()
            vc_tmp = v_cache_init.clone()
            b = state.bind(
                plan=d_plan,
                scratch=sc,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=kc_tmp,
                v_cache=vc_tmp,
                state_rows=state_rows,
                starts=starts,
                cu_seqlens_q=cu_active,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out_active,
                softmax_scale=scale,
            )
            return PreparedCall(
                run=lambda: state.run(b),
                output=out_active,
                owners=(*sc, kc_tmp, vc_tmp, b),
            )

        session.prepare(
            (d_plan.request(name=f"decode_row0_{split_kv}", prepare_call=_prep),)
        )
        sc = [
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in d_plan.scratch_specs()
        ]

        b_active = relative_decode.bind(
            d_plan,
            scratch=sc,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache_active,
            v_cache=v_cache_active,
            state_rows=state_rows,
            starts=starts,
            cu_seqlens_q=cu_active,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_active,
            softmax_scale=scale,
        )
        relative_decode.run(b_active)

        b_inactive = relative_decode.bind(
            d_plan,
            scratch=sc,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache_inactive,
            v_cache=v_cache_inactive,
            state_rows=state_rows,
            starts=starts,
            cu_seqlens_q=cu_inactive,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_inactive,
            softmax_scale=scale,
        )
        relative_decode.run(b_inactive)

    ref_active = _relative_decode_reference(
        q=q,
        new_k=new_k,
        new_v=new_v,
        k_cache_before=k_cache_init,
        v_cache_before=v_cache_init,
        starts=starts,
        cu_seqlens_q=cu_active,
        bias=bias,
        gate=gate,
        sink=sink,
        scale=scale,
        is_window=True,
        page_or_window=window,
        window_left=window - 1,
        state_rows=state_rows,
    )
    assert torch.isfinite(out_active).all()
    assert (out_active.float() - ref_active.float()).abs().max().item() < 2.5e-2

    new_k_u8 = new_k.to(torch.float8_e4m3fn).view(torch.uint8)
    new_v_u8 = new_v.to(torch.float8_e4m3fn).view(torch.uint8)
    for r, srow in enumerate((0, 1)):
        slot = int(starts[r].item()) % window
        assert torch.equal(k_cache_active[srow, slot].view(torch.uint8), new_k_u8[r])
        assert torch.equal(v_cache_active[srow, slot].view(torch.uint8), new_v_u8[r])

    # Inactive request on state_row == 0 must leave row 0 untouched while row 1 commits.
    assert torch.equal(
        k_cache_inactive[0].view(torch.uint8), k_cache_init[0].view(torch.uint8)
    )
    assert torch.equal(
        v_cache_inactive[0].view(torch.uint8), v_cache_init[0].view(torch.uint8)
    )
    slot1 = int(starts[1].item()) % window
    assert torch.equal(k_cache_inactive[1, slot1].view(torch.uint8), new_k_u8[0])
    assert torch.equal(v_cache_inactive[1, slot1].view(torch.uint8), new_v_u8[0])
    ref_inactive = _relative_decode_reference(
        q=q,
        new_k=new_k,
        new_v=new_v,
        k_cache_before=k_cache_init,
        v_cache_before=v_cache_init,
        starts=starts,
        cu_seqlens_q=cu_inactive,
        bias=bias,
        gate=gate,
        sink=sink,
        scale=scale,
        is_window=True,
        page_or_window=window,
        window_left=window - 1,
        state_rows=state_rows,
    )
    assert (
        out_inactive[:1].float() - ref_inactive[:1].float()
    ).abs().max().item() < 2.5e-2
    assert torch.equal(out_inactive[1:], torch.zeros_like(out_inactive[1:]))


@pytest.mark.parametrize(
    ("tokens", "sources", "has_addend", "streams", "normalize", "hidden", "padded_out"),
    [
        (4, 1, False, 1, True, 2304, False),
        (1, 2, True, 1, True, 2304, False),
        (8, 5, True, 1, True, 2304, False),
        (32, 8, True, 3, True, 2304, True),
        (64, 4, False, 3, True, 2304, False),
        (8, 4, False, 1, False, 2304, False),
        (8, 2, False, 3, True, 256, False),
        (8, 4, True, 1, True, 4608, True),
    ],
)
def test_inkling2_residual_mix_fp32_matches_reference(
    tokens, sources, has_addend, streams, normalize, hidden, padded_out
):
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64
    from b12x._lib.compiler import compile as b12x_compile, run_compiled
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr
    from b12x.norm.inkling2_residual import VecResidualMixKernel

    torch.manual_seed(17 + tokens + sources * 7 + streams * 13 + hidden)
    eps = 1e-6
    blocks = (
        torch.randn(
            (max(1, sources - 1), tokens, hidden), dtype=torch.bfloat16, device="cuda"
        )
        * 0.5
    )
    last = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
    addend = (
        torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.25
        if has_addend
        else last
    )
    queries = torch.randn((streams, hidden), dtype=torch.float32, device="cuda") * (
        hidden**-0.5
    )
    weight = torch.empty((streams, hidden), dtype=torch.float32, device="cuda").fill_(
        float("nan")
    )
    if padded_out:
        out_backing = torch.empty(
            (streams, tokens + 2, hidden + 64), dtype=torch.float32, device="cuda"
        )
        out = out_backing[:, :tokens, :hidden]
    else:
        out = torch.empty((streams, tokens, hidden), dtype=torch.float32, device="cuda")

    kernel = VecResidualMixKernel(
        hidden,
        sources,
        has_addend=has_addend,
        normalize=normalize,
        eps=eps,
        norm_eps=eps,
        output_fp32=True,
    )
    compiled = b12x_compile(
        kernel,
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int64(blocks.stride(0)),
        Int64(blocks.stride(1)),
        Int64(last.stride(0)),
        Int64(addend.stride(0)),
        Int64(out.stride(0)),
        Int64(out.stride(1)),
        Int32(tokens),
        Int32(streams),
        current_cuda_stream(),
    )
    run_compiled(
        compiled,
        (
            make_ptr(
                BFloat16, blocks.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, last.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                BFloat16, addend.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Float32, queries.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Float32, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(Float32, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            Int64(blocks.stride(0)),
            Int64(blocks.stride(1)),
            Int64(last.stride(0)),
            Int64(addend.stride(0)),
            Int64(out.stride(0)),
            Int64(out.stride(1)),
            Int32(tokens),
            Int32(streams),
            current_cuda_stream(),
        ),
    )
    torch.cuda.synchronize()

    # FP32 reference: RMS-normalized keys for query dot products; normalized or raw values per `normalize`.
    src_list = [blocks[i].float() for i in range(sources - 1)]
    last_f = last.float() + addend.float() if has_addend else last.float()
    src_list.append(last_f)
    stacked = torch.stack(src_list, dim=0)  # [S, T, D]
    rms = torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
    key = stacked * rms
    val = key if normalize else stacked
    logits = torch.einsum("std,qd->qts", key, queries)
    probs = torch.softmax(logits, dim=-1)
    ref = torch.einsum("qts,std->qtd", probs, val)

    assert torch.isfinite(out).all(), (
        "output_fp32 must not read NaN-filled norm weight buffer"
    )
    max_diff = (out - ref).abs().max().item()
    assert max_diff < 5e-6, f"max_diff={max_diff}"
