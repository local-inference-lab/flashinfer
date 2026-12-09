"""Cold-L2 CUDA-graphed microbenchmark for b12x route_topk.

Measures prepared ``b12x.moe._shared.routing.route_topk`` latency across
single-shape and 40-layer mixed-expert configurations, verifying bit-exact
selection parity before timing.

Example:
  python -m benchmarks.experimental.b12x.benchmark_route_topk \
      --tokens 8 --top-k 8 22 --experts 256 384 512 --mix-40-layers
"""

from __future__ import annotations

import argparse
import statistics

import torch

from b12x.moe._shared import routing


def _reference_ids(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    num_experts = logits.shape[1]
    order = (
        logits.float().flip(1).argsort(dim=1, descending=True, stable=True)[:, :top_k]
    )
    return (num_experts - 1 - order).to(torch.int32)


def _measure_graph_ms(
    fn,
    *,
    evict_buf: torch.Tensor,
    warmup: int,
    iters: int,
    repeats: int,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()

    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        per_iter = []
        for _ in range(iters):
            evict_buf.zero_()
            start.record()
            graph.replay()
            end.record()
            torch.cuda.synchronize()
            per_iter.append(start.elapsed_time(end))
        samples.append(statistics.median(per_iter))
    graph.reset()
    return statistics.median(samples)


def _make_layer(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn(
        (num_tokens, num_experts), device=device, dtype=dtype, generator=gen
    )
    topk_logits = torch.empty((num_tokens, top_k), device=device, dtype=torch.float32)
    topk_ids = torch.empty((num_tokens, top_k), device=device, dtype=torch.int32)
    topk_weights = torch.empty((num_tokens, top_k), device=device, dtype=torch.float32)
    return logits, topk_logits, topk_ids, topk_weights


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--top-k", type=int, nargs="+", default=[8, 16, 22])
    parser.add_argument("--experts", type=int, nargs="+", default=[256, 384, 512])
    parser.add_argument(
        "--score-func", choices=("softmax", "sigmoid"), default="softmax"
    )
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--l2-flush-mib", type=int, default=128)
    parser.add_argument(
        "--mix-40-layers",
        action="store_true",
        help="Also time 40 layers: 16x E=256 + 6x each of E in {320, 384, 448, 512}.",
    )
    args = parser.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    props = torch.cuda.get_device_properties(device)
    print(
        f"Device: {props.name} (SM{props.major}{props.minor}), "
        f"M={args.tokens}, score_func={args.score_func}, dtype={args.dtype}"
    )
    evict_buf = torch.empty(
        (args.l2_flush_mib * 1024 * 1024 // 4,), device=device, dtype=torch.int32
    )

    for top_k in args.top_k:
        for num_experts in args.experts:
            logits, topk_logits, topk_ids, topk_weights = _make_layer(
                args.tokens, num_experts, top_k, device=device, dtype=dtype, seed=17
            )

            def run_single(l=logits, tl=topk_logits, ti=topk_ids, tw=topk_weights):
                routing.route_topk(
                    l, tl, ti, tw, renormalize=True, score_func=args.score_func
                )

            run_single()
            torch.cuda.synchronize()
            assert torch.equal(topk_ids, _reference_ids(logits, top_k))
            ms = _measure_graph_ms(
                run_single,
                evict_buf=evict_buf,
                warmup=args.warmup,
                iters=args.iters,
                repeats=args.repeats,
            )
            print(
                f"single M={args.tokens:3d} E={num_experts:4d} K={top_k:2d}: {ms * 1e3:7.2f} us ({ms:.4f} ms)"
            )

        if args.mix_40_layers:
            expert_schedule = [256] * 16 + [320] * 6 + [384] * 6 + [448] * 6 + [512] * 6
            layers = [
                _make_layer(
                    args.tokens, e, top_k, device=device, dtype=dtype, seed=100 + i
                )
                for i, e in enumerate(expert_schedule)
            ]

            def run_40(ls=layers):
                for l, tl, ti, tw in ls:
                    routing.route_topk(
                        l, tl, ti, tw, renormalize=True, score_func=args.score_func
                    )

            run_40()
            torch.cuda.synchronize()
            for l, _, ti, _ in layers:
                assert torch.equal(ti, _reference_ids(l, top_k))
            ms = _measure_graph_ms(
                run_40,
                evict_buf=evict_buf,
                warmup=args.warmup,
                iters=args.iters,
                repeats=args.repeats,
            )
            print(
                f"mix40  M={args.tokens:3d} E=16x256+24x(320..512) K={top_k:2d}: "
                f"{ms * 1e3:7.2f} us ({ms:.4f} ms)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
