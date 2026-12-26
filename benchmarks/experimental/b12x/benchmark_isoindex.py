# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isoindex)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reproducible SM120/SM121 latency and recall benchmark for b12x.attention.isoindex."""

from __future__ import annotations

import argparse
import statistics

import torch

from b12x.attention import isoindex
from b12x.attention.isoindex._tuning import D_IDX, PAGE_SIZE_GROUPS
from b12x.attention.isoindex.reference import exact_relu_index_scores
from b12x.preparation import PreparationSession


def _bench_case(
    *,
    variant: str,
    num_index_heads: int,
    group_size: int,
    budget_groups: int,
    lsb_bits: int,
    signed_weights: bool,
    batch: int,
    n_groups: int,
    warmup: int,
    iters: int,
) -> tuple[float, float, float, float]:
    dev = torch.device("cuda:0")
    n_pages = (n_groups + PAGE_SIZE_GROUPS - 1) // PAGE_SIZE_GROUPS
    torch.manual_seed(42)

    caps = isoindex.Caps(
        device=dev,
        variant=variant,
        num_index_heads=num_index_heads,
        group_size=group_size,
        budget_groups=budget_groups,
        lsb_bits=lsb_bits,
        max_batch=batch,
        max_groups=n_groups,
        signed_weights=signed_weights,
    )
    plan = isoindex.plan(caps)
    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        prepared_plan = session.prepare(
            (plan.request(name="bench", prepare_call=plan._benchmark_call),)
        ).plans["bench"]

    k_comp = torch.randn((n_groups, D_IDX), device=dev, dtype=torch.bfloat16)
    iq = torch.randn((batch, num_index_heads, D_IDX), device=dev, dtype=torch.bfloat16)
    hw = (
        torch.randn((batch, num_index_heads), device=dev, dtype=torch.float32) * 0.25
        + 0.5
        if signed_weights
        else None
    )
    gauge = isoindex.IsoIndexGauge.identity(dev)
    pool = isoindex.IsoIndexPagedPool.allocate(n_pages, lsb_bits, dev)
    slots = torch.arange(n_groups, device=dev, dtype=torch.int32)
    isoindex.pack_groups(
        prepared_plan,
        pool=pool,
        gauge=gauge,
        k_in=k_comp,
        slot_mapping=slots,
        from_raw=False,
    )

    bt = (
        torch.arange(n_pages, device=dev, dtype=torch.int32)
        .unsqueeze(0)
        .expand(batch, -1)
        .contiguous()
    )
    seq_tokens = n_groups * group_size
    qpos = torch.full((batch,), seq_tokens - 1, device=dev, dtype=torch.int64)
    seqlens = torch.full((batch,), seq_tokens, device=dev, dtype=torch.int32)
    out_width = (
        budget_groups * group_size + (group_size - 1)
        if variant == "qsa"
        else budget_groups
    )
    out = torch.full((batch, out_width), -1, device=dev, dtype=torch.int32)
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in prepared_plan.prepared.state.scratch_specs()
    )
    binding = isoindex.bind(
        prepared_plan,
        scratch=scratch,
        pool=pool,
        gauge=gauge,
        index_query=iq,
        head_weights=hw,
        comp_block_table=bt,
        query_positions=qpos,
        sequence_lengths=seqlens,
        selected_positions=out,
    )

    # Capture CUDA graph for steady-state replay timing
    graph = torch.cuda.CUDAGraph()
    isoindex.run(binding)
    torch.cuda.synchronize(dev)
    with torch.cuda.graph(graph):
        isoindex.run(binding)
    torch.cuda.synchronize(dev)

    # Recall verification against exact FP32 ReLU reference
    ref_scores = exact_relu_index_scores(iq, k_comp, head_weights=hw)
    recalls = []
    for b in range(batch):
        ref_top = set(torch.topk(ref_scores[b], budget_groups).indices.tolist())
        if variant == "qsa":
            got_groups = {int(x) // group_size for x in out[b].tolist() if int(x) >= 0}
        else:
            got_groups = {int(x) for x in out[b].tolist() if int(x) >= 0}
        recalls.append(len(ref_top & got_groups) / float(budget_groups))
    mean_recall = statistics.mean(recalls)

    l2_flush = torch.empty(16 * 1024 * 1024, dtype=torch.int32, device=dev)  # 64 MiB

    def _time_fn(fn) -> float:
        for _ in range(warmup):
            l2_flush.zero_()
            fn()
        torch.cuda.synchronize(dev)
        times = []
        for _ in range(iters):
            l2_flush.zero_()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize(dev)
            times.append(ev0.elapsed_time(ev1))
        return statistics.median(times)

    iso_ms = _time_fn(graph.replay)

    def _ref_run() -> None:
        scores = exact_relu_index_scores(iq, k_comp, head_weights=hw)
        torch.topk(scores, budget_groups, dim=-1)

    ref_ms = _time_fn(_ref_run)
    speedup = ref_ms / iso_ms if iso_ms > 0 else 0.0
    return iso_ms, ref_ms, speedup, mean_recall


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark b12x.attention.isoindex")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(
        f"Device: {props.name} (SM{props.major}{props.minor}, "
        f"{props.multi_processor_count} SMs)"
    )
    print(
        f"{'Case':<28} {'Groups':>7} {'B':>3} {'IsoIndex ms':>12} "
        f"{'Ref ms':>10} {'Speedup':>9} {'Recall':>8}"
    )
    cases = [
        ("qsa-h4-g4-lsb2", "qsa", 4, 4, 512, 2, False, 1, 8192),
        ("qsa-h4-g4-lsb2", "qsa", 4, 4, 512, 2, False, 8, 8192),
        ("qsa-h4-g4-lsb2", "qsa", 4, 4, 512, 2, False, 1, 32768),
        ("qsa-h4-g4-lsb4", "qsa", 4, 4, 512, 4, False, 1, 32768),
        ("dsa-h64-g1-lsb4", "dsa", 64, 1, 2048, 4, True, 1, 32768),
        ("dsa-h64-g1-lsb4", "dsa", 64, 1, 2048, 4, True, 1, 131072),
    ]
    for label, variant, heads, gsize, budget, lsb, signed, batch, n_groups in cases:
        iso_ms, ref_ms, speedup, recall = _bench_case(
            variant=variant,
            num_index_heads=heads,
            group_size=gsize,
            budget_groups=budget,
            lsb_bits=lsb,
            signed_weights=signed,
            batch=batch,
            n_groups=n_groups,
            warmup=args.warmup,
            iters=args.iters,
        )
        print(
            f"{label:<28} {n_groups:>7} {batch:>3} {iso_ms:>12.3f} "
            f"{ref_ms:>10.3f} {speedup:>8.2f}x {recall:>8.4f}"
        )


if __name__ == "__main__":
    main()
