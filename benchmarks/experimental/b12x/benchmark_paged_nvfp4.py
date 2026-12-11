#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reproducible SM120/SM121 microbenchmark for b12x paged NVFP4 (nvfp4_4o6k) vs FP8 baselines.

Reproduces all 17 rows (KV write, decode, and prefill/extend) comparing
``nvfp4_4o6k`` (``paged_kv_write``, ``paged_decode``, and standalone
``paged_nvfp4`` prefill) against FP8 baselines using multi-step CUDA graph replay:

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \\
        python benchmarks/experimental/b12x/benchmark_paged_nvfp4.py
"""

from __future__ import annotations

import argparse

import torch

from b12x.attention import paged, paged_decode, paged_kv_write, paged_nvfp4
from b12x.preparation import PreparationSession, PreparedCall

PAGE_SIZE = 128
HEAD_DIM = 128

KV_WRITE_SHAPES = (
    # (tokens, hkv)
    (1, 8),
    (16, 8),
    (64, 8),
    (8192, 8),
)

DECODE_SHAPES = (
    # (batch, ctx, hq, hkv)
    (1, 65536, 16, 8),
    (1, 131072, 16, 8),
    (4, 65536, 16, 8),
    (4, 131072, 16, 8),
    (8, 65536, 16, 8),
    (8, 131072, 16, 8),
    (16, 65536, 16, 8),
    (16, 131072, 16, 8),
)

PREFILL_SHAPES = (
    # (hq, hkv, ctx, qlen)
    (16, 8, 0, 2048),
    (16, 8, 32768, 2048),
    (16, 8, 65536, 2048),
    (24, 8, 0, 8192),
    (24, 8, 57344, 8192),
)


def _prepare(plan, device: torch.device):
    session = PreparationSession(device=device, autotune=False, compile_workers=0)
    session.__enter__()
    session.prepare(
        (
            plan.request(
                name="bench", prepare_call=lambda _st: PreparedCall(run=lambda: None)
            ),
        ),
        autotune=False,
    )
    return session, plan


def _alloc_scratch(plan, device: torch.device) -> list[torch.Tensor]:
    return [
        torch.empty(tuple(spec.shape), dtype=spec.dtype, device=device)
        for spec in plan.scratch_specs()
    ]


def _bench_graph_ms(fn, *, steps: int, repeats: int = 7) -> float:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(steps):
            fn()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    for i in range(repeats):
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.cuda.synchronize()
    graph.reset()
    times = sorted(s.elapsed_time(e) / steps for s, e in zip(starts, ends, strict=True))
    return times[repeats // 2]


def bench_kv_write(device: torch.device, *, steps: int) -> None:
    print("\n=== KV Write (multi-step CUDA graph) ===")
    print(f"{'Shape':<24} {'FP8 (us)':>10} {'NVFP4 (us)':>12} {'Speedup':>9}")
    max_t = max(t for t, _ in KV_WRITE_SHAPES)
    hkv = KV_WRITE_SHAPES[0][1]
    pages = (max_t + PAGE_SIZE - 1) // PAGE_SIZE + 2

    fp8_sess, fp8_plan = _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=hkv,
                head_dim_k=HEAD_DIM,
                head_dim_v=HEAD_DIM,
                page_size=PAGE_SIZE,
                kv_dtype=torch.float8_e4m3fn,
            )
        ),
        device,
    )
    nv4_sess, nv4_plan = _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=hkv,
                head_dim_k=HEAD_DIM,
                head_dim_v=HEAD_DIM,
                page_size=PAGE_SIZE,
                kv_dtype="nvfp4_4o6k",
            )
        ),
        device,
    )
    try:
        k_fp8 = torch.zeros(
            (pages, PAGE_SIZE, hkv, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
        )
        v_fp8 = torch.zeros_like(k_fp8)
        one = torch.ones((1,), dtype=torch.float32, device=device)

        k_nv4 = torch.zeros(
            (pages, PAGE_SIZE, hkv, HEAD_DIM // 2), dtype=torch.uint8, device=device
        )
        v_nv4 = torch.zeros_like(k_nv4)
        ks_nv4 = torch.zeros(
            (pages, PAGE_SIZE, hkv, HEAD_DIM // 16), dtype=torch.uint8, device=device
        )
        vs_nv4 = torch.zeros_like(ks_nv4)

        for tokens, n_kv in KV_WRITE_SHAPES:
            key = torch.randn(
                (tokens, n_kv, HEAD_DIM), dtype=torch.bfloat16, device=device
            )
            val = torch.randn(
                (tokens, n_kv, HEAD_DIM), dtype=torch.bfloat16, device=device
            )
            slots = torch.arange(tokens, dtype=torch.int64, device=device)
            fp8_us = (
                _bench_graph_ms(
                    lambda: paged_kv_write.run(
                        fp8_plan,
                        key=key,
                        value=val,
                        k_cache=k_fp8,
                        v_cache=v_fp8,
                        slot_mapping=slots,
                        k_scale=one,
                        v_scale=one,
                    ),
                    steps=steps,
                )
                * 1e3
            )
            nv4_us = (
                _bench_graph_ms(
                    lambda: paged_kv_write.run(
                        nv4_plan,
                        key=key,
                        value=val,
                        k_cache=k_nv4,
                        k_scales=ks_nv4,
                        v_cache=v_nv4,
                        v_scales=vs_nv4,
                        slot_mapping=slots,
                    ),
                    steps=steps,
                )
                * 1e3
            )
            print(
                f"T={tokens}, Hkv={n_kv}, D={HEAD_DIM:<9} {fp8_us:>10.2f} {nv4_us:>12.2f} {fp8_us / nv4_us:>8.2f}x"
            )
    finally:
        fp8_sess.close()
        nv4_sess.close()


def bench_decode(device: torch.device, *, steps: int) -> None:
    print("\n=== Decode (multi-step CUDA graph, row sinks + dense relbias) ===")
    print(
        f"{'Shape':<28} {'FP8 (ms)':>10} {'NVFP4 (ms)':>11} {'Speedup':>9} {'NVFP4 GB/s':>12}"
    )
    for batch, ctx, hq, hkv in DECODE_SHAPES:
        pages_per_req = ctx // PAGE_SIZE
        total_pages = batch * pages_per_req
        q = (
            torch.randn((batch, hq, HEAD_DIM), dtype=torch.bfloat16, device=device)
            * 0.5
        )
        out_fp8 = torch.empty_like(q)
        out_nv4 = torch.empty_like(q)
        pt = torch.arange(total_pages, dtype=torch.int32, device=device).view(
            batch, pages_per_req
        )
        seqlens = torch.full((batch,), ctx, dtype=torch.int32, device=device)
        cu = torch.arange(batch + 1, dtype=torch.int32, device=device)
        sinks = torch.zeros((batch, hq), dtype=torch.float32, device=device)
        rel = torch.zeros((batch, hq, 1024), dtype=torch.bfloat16, device=device)
        one = torch.ones((1,), dtype=torch.float32, device=device)

        fp8_sess, fp8_plan = _prepare(
            paged_decode.plan(
                paged_decode.Caps(
                    device=device,
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    head_dim_qk=HEAD_DIM,
                    head_dim_vo=HEAD_DIM,
                    page_size=PAGE_SIZE,
                    max_batch=batch,
                    max_q_per_req=1,
                    kv_dtype=torch.float8_e4m3fn,
                    has_sinks=True,
                    sink_layout="row",
                    has_relative_bias=True,
                )
            ),
            device,
        )
        try:
            k_fp8 = torch.zeros(
                (total_pages, PAGE_SIZE, hkv, HEAD_DIM),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            v_fp8 = torch.zeros_like(k_fp8)
            fp8_scratch = _alloc_scratch(fp8_plan, device)
            fp8_binding = paged_decode.bind(
                fp8_plan,
                scratch=fp8_scratch,
                q=q,
                k_cache=k_fp8,
                v_cache=v_fp8,
                output=out_fp8,
                page_table=pt,
                cache_seqlens=seqlens,
                cu_seqlens_q=cu,
                attention_sink_bias=sinks,
                relative_attention_bias=rel,
                k_descale=one,
                v_descale=one,
            )
            fp8_ms = _bench_graph_ms(
                lambda b=fp8_binding: paged_decode.run(b), steps=steps
            )
            del k_fp8, v_fp8, fp8_scratch, fp8_binding
        finally:
            fp8_sess.close()
        torch.cuda.empty_cache()

        nv4_sess, nv4_plan = _prepare(
            paged_decode.plan(
                paged_decode.Caps(
                    device=device,
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    head_dim_qk=HEAD_DIM,
                    head_dim_vo=HEAD_DIM,
                    page_size=PAGE_SIZE,
                    max_batch=batch,
                    max_q_per_req=1,
                    kv_dtype="nvfp4_4o6k",
                    has_sinks=True,
                    sink_layout="row",
                    has_relative_bias=True,
                )
            ),
            device,
        )
        try:
            k_nv4 = torch.zeros(
                (total_pages, PAGE_SIZE, hkv, HEAD_DIM // 2),
                dtype=torch.uint8,
                device=device,
            )
            v_nv4 = torch.zeros_like(k_nv4)
            ks_nv4 = torch.zeros(
                (total_pages, PAGE_SIZE, hkv, HEAD_DIM // 16),
                dtype=torch.uint8,
                device=device,
            )
            vs_nv4 = torch.zeros_like(ks_nv4)
            nv4_scratch = _alloc_scratch(nv4_plan, device)
            nv4_binding = paged_decode.bind(
                nv4_plan,
                scratch=nv4_scratch,
                q=q,
                k_cache=k_nv4,
                k_scales=ks_nv4,
                v_cache=v_nv4,
                v_scales=vs_nv4,
                output=out_nv4,
                page_table=pt,
                cache_seqlens=seqlens,
                cu_seqlens_q=cu,
                attention_sink_bias=sinks,
                relative_attention_bias=rel,
            )
            nv4_ms = _bench_graph_ms(
                lambda b=nv4_binding: paged_decode.run(b), steps=steps
            )
            bytes_read = 2 * batch * ctx * hkv * (HEAD_DIM // 2 + HEAD_DIM // 16)
            gbps = (bytes_read / (nv4_ms * 1e-3)) / 1e9
            del k_nv4, v_nv4, ks_nv4, vs_nv4, nv4_scratch, nv4_binding
        finally:
            nv4_sess.close()
        torch.cuda.empty_cache()

        label = f"B={batch}, ctx={ctx // 1024}K, {hq}Q/{hkv}KV"
        print(
            f"{label:<28} {fp8_ms:>10.4f} {nv4_ms:>11.4f} {fp8_ms / nv4_ms:>8.2f}x {gbps:>12.1f}"
        )


def bench_prefill(device: torch.device, *, steps: int) -> None:
    print(
        "\n=== Prefill / Extend (multi-step CUDA graph, row sinks + factored relbias) ==="
    )
    print(f"{'Shape':<28} {'FP8 (ms/TF)':>16} {'NVFP4 (ms/TF)':>17} {'Speedup':>9}")
    for hq, hkv, ctx, qlen in PREFILL_SHAPES:
        sl = ctx + qlen
        npages = sl // PAGE_SIZE
        q = torch.randn((qlen, hq, HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.5
        out_fp8 = torch.empty_like(q)
        out_nv4 = torch.empty_like(q)
        pt = torch.arange(npages, dtype=torch.int32, device=device).view(1, npages)
        seqlens = torch.tensor([sl], dtype=torch.int32, device=device)
        cu = torch.tensor([0, qlen], dtype=torch.int32, device=device)
        sinks = torch.zeros((qlen, hq), dtype=torch.float32, device=device)
        rf = torch.zeros((qlen, hq, 16), dtype=torch.bfloat16, device=device)
        rp = torch.zeros((1024, 16), dtype=torch.bfloat16, device=device)
        flops = 4.0 * hq * qlen * (sl - qlen / 2.0) * HEAD_DIM

        geometry = dict(
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_qk=HEAD_DIM,
            head_dim_vo=HEAD_DIM,
            page_size=PAGE_SIZE,
        )
        capacity = paged.extend_graph_capacity(
            device=device,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.float8_e4m3fn,
            batch=1,
            max_cache_page_count=npages,
            window_left=-1,
            total_q_capacity=qlen,
            **geometry,
        )
        fp8_caps = paged.Caps(
            device=device,
            mode="extend",
            dtype=torch.bfloat16,
            kv_dtype=torch.float8_e4m3fn,
            max_total_q=qlen,
            max_batch=1,
            max_page_table_width=npages,
            num_cache_pages=npages,
            max_work_items=capacity.max_work_items,
            max_partial_rows=capacity.max_partial_rows,
            use_cuda_graph=True,
            copy_runtime_metadata=False,
            **geometry,
        )
        k_fp8 = torch.zeros(
            (npages, PAGE_SIZE, hkv, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
        )
        v_fp8 = torch.zeros_like(k_fp8)
        one = torch.ones((1,), dtype=torch.float32, device=device)
        fp8_args = dict(
            q=q,
            k_cache=k_fp8,
            v_cache=v_fp8,
            output=out_fp8,
            page_table=pt,
            cache_seqlens=seqlens,
            cu_seqlens_q=cu,
            attention_sink_bias=sinks,
            relative_bias_factors=rf,
            relative_bias_projection=rp,
            k_descale=one,
            v_descale=one,
        )
        fp8_plan = paged.plan(
            fp8_caps,
            invocation=dict(
                paged.invocation_from_tensors(fp8_caps, **fp8_args), window_left=-1
            ),
        )
        fp8_sess = PreparationSession(device=device, autotune=False, compile_workers=0)
        fp8_sess.__enter__()
        try:

            def _fp8_prep(state):
                sc = [
                    torch.empty(s.shape, dtype=s.dtype, device=device)
                    for s in state.scratch_plan.scratch_specs()
                ]
                bd = state.bind(scratch=sc, **fp8_args, window_left=-1)
                return PreparedCall(run=lambda: state.run(bd), owners=(sc, bd))

            fp8_sess.prepare(
                (fp8_plan.request(name="fp8_ext", prepare_call=_fp8_prep),),
                autotune=False,
            )
            fp8_scratch = _alloc_scratch(fp8_plan, device)
            fp8_binding = paged.bind(
                fp8_plan, scratch=fp8_scratch, **fp8_args, window_left=-1
            )
            fp8_ms = _bench_graph_ms(
                lambda b=fp8_binding: paged.run(binding=b), steps=steps
            )
            fp8_tf = flops / (fp8_ms * 1e-3) / 1e12
            del k_fp8, v_fp8, fp8_scratch, fp8_binding, fp8_plan
        finally:
            fp8_sess.close()
        torch.cuda.empty_cache()

        nv4_sess, nv4_plan = _prepare(
            paged_nvfp4.plan(
                paged_nvfp4.Caps(
                    device=device,
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    head_dim_qk=HEAD_DIM,
                    head_dim_vo=HEAD_DIM,
                    page_size=PAGE_SIZE,
                    max_batch=1,
                    max_q_per_req=qlen,
                    has_sinks=True,
                    sink_layout="row",
                    has_factored_relative_bias=True,
                )
            ),
            device,
        )
        try:
            k_nv4 = torch.zeros(
                (npages, PAGE_SIZE, hkv, HEAD_DIM // 2),
                dtype=torch.uint8,
                device=device,
            )
            v_nv4 = torch.zeros_like(k_nv4)
            ks_nv4 = torch.zeros(
                (npages, PAGE_SIZE, hkv, HEAD_DIM // 16),
                dtype=torch.uint8,
                device=device,
            )
            vs_nv4 = torch.zeros_like(ks_nv4)
            nv4_scratch = _alloc_scratch(nv4_plan, device)
            nv4_binding = paged_nvfp4.bind(
                nv4_plan,
                scratch=nv4_scratch,
                q=q,
                k_cache=k_nv4,
                k_scales=ks_nv4,
                v_cache=v_nv4,
                v_scales=vs_nv4,
                output=out_nv4,
                page_table=pt,
                cache_seqlens=seqlens,
                cu_seqlens_q=cu,
                attention_sink_bias=sinks,
                relative_bias_factors=rf,
                relative_bias_projection=rp,
            )
            nv4_ms = _bench_graph_ms(
                lambda b=nv4_binding: paged_nvfp4.run(b), steps=steps
            )
            nv4_tf = flops / (nv4_ms * 1e-3) / 1e12
            del k_nv4, v_nv4, ks_nv4, vs_nv4, nv4_scratch, nv4_binding
        finally:
            nv4_sess.close()
        torch.cuda.empty_cache()

        label = f"{hq}Q/{hkv}KV, ctx={ctx // 1024}K, Q={qlen}"
        print(
            f"{label:<28} {fp8_ms:>7.3f} / {fp8_tf:>5.1f}  "
            f"{nv4_ms:>7.3f} / {nv4_tf:>5.1f}  {fp8_ms / nv4_ms:>8.2f}x"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ops",
        default="kv_write,decode,prefill",
        help="Comma-separated subset of ops to benchmark (kv_write,decode,prefill).",
    )
    parser.add_argument("--kv-steps", type=int, default=40)
    parser.add_argument("--decode-steps", type=int, default=10)
    parser.add_argument("--prefill-steps", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    print(
        f"Device: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs)"
    )
    selected = {item.strip() for item in args.ops.split(",") if item.strip()}
    if "kv_write" in selected:
        bench_kv_write(device, steps=args.kv_steps)
    if "decode" in selected:
        bench_decode(device, steps=args.decode_steps)
    if "prefill" in selected:
        bench_prefill(device, steps=args.prefill_steps)


if __name__ == "__main__":
    main()
