"""CPU compile-job dedup and SM12x CUDA single-cubin parity tests for short_conv."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import detect_device
from b12x.sequence import short_conv
from b12x.sequence.short_conv._tuning import ShortConvConfig


def _caps(
    *,
    channels: int = 256,
    max_seqs: int = 2,
    max_tokens: int = 8,
    max_state_slots: int = 16,
    max_speculative_tokens: int = 3,
    device: str | torch.device = "cuda:0",
) -> short_conv.Caps:
    return short_conv.Caps(
        device=device,
        mode="decode",
        channels=channels,
        kernel_size=4,
        dilation=1,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_state_slots,
        max_speculative_tokens=max_speculative_tokens,
    )


def test_cute_compile_jobs_deduplicate_across_multi_seq_capacities_and_slots() -> None:
    detected = SimpleNamespace(ordinal=0)
    cute_cfg = ShortConvConfig(backend="cute", block_c=128, token_block=1, num_warps=0)

    # All multi-seq buckets (max_seqs >= 2, max_tokens >= max_spec + 1) and slot pool
    # sizes share ONE identical hashable CompileJob for backend="cute".
    multi_jobs = {
        short_conv.plan(
            _caps(
                max_seqs=b,
                max_tokens=b * 4,
                max_state_slots=slots,
                max_speculative_tokens=3,
            )
        )._compile_jobs(cute_cfg, detected)
        for b, slots in ((2, 8), (4, 32), (8, 128), (16, 1024), (64, 16384))
    }
    assert len(multi_jobs) == 1

    # Single-seq (max_seqs == 1) keeps its dedicated single_seq/spec_prefetch_x cubin,
    # while still deduplicating across max_tokens >= max_spec + 1 and max_state_slots.
    single_jobs = {
        short_conv.plan(
            _caps(
                max_seqs=1,
                max_tokens=mt,
                max_state_slots=slots,
                max_speculative_tokens=3,
            )
        )._compile_jobs(cute_cfg, detected)
        for mt, slots in ((4, 8), (8, 64), (16, 4096))
    }
    assert len(single_jobs) == 1
    assert single_jobs != multi_jobs

    # Smaller max_tokens (< max_spec + 1) changes max_q_len and stays distinct.
    narrow_job = short_conv.plan(
        _caps(max_seqs=1, max_tokens=2, max_state_slots=8, max_speculative_tokens=3)
    )._compile_jobs(cute_cfg, detected)
    assert narrow_job not in single_jobs


def test_short_conv_triton_kernel_signatures_have_no_capacity_constexprs() -> None:
    from b12x.sequence import _short_conv as kernels

    assert "MAX_TOKENS" not in kernels._request_ids_kernel.arg_names
    assert "STATE_CAPACITY" not in kernels._update_state_kernel.arg_names

    spec_params = {
        p.name: p for p in kernels._speculative_decode_short_conv_kernel.params
    }
    for name in ("state_capacity", "max_seqs", "max_tokens"):
        assert name in spec_params
        assert not spec_params[name].is_constexpr
        assert spec_params[name].do_not_specialize

    prep_params = {p.name: p for p in kernels._prepare_history_kernel.params}
    assert "state_capacity" in prep_params
    assert not prep_params["state_capacity"].is_constexpr
    assert prep_params["state_capacity"].do_not_specialize

    tiled_params = {p.name: p for p in kernels._short_conv_tiled_kernel.params}
    assert "max_tokens" in tiled_params
    assert not tiled_params["max_tokens"].is_constexpr
    assert tiled_params["max_tokens"].do_not_specialize


def test_triton_compile_jobs_deduplicate_across_capacities_modes_and_slots() -> None:
    detected = SimpleNamespace(ordinal=0)

    def _plan_jobs(
        *,
        mode: str,
        cfg: ShortConvConfig,
        buckets: tuple[tuple[int, int, int], ...],
        max_spec: int = 0,
        channels: int = 256,
    ) -> set[tuple]:
        return {
            short_conv.plan(
                short_conv.Caps(
                    device="cuda:0",
                    mode=mode,
                    channels=channels,
                    kernel_size=4,
                    dilation=1,
                    max_tokens=max_tokens,
                    max_seqs=max_seqs,
                    max_state_slots=slots,
                    max_speculative_tokens=max_spec,
                )
            )._compile_jobs(cfg, detected)
            for max_seqs, max_tokens, slots in buckets
        }

    prefill_tiled_cfg = ShortConvConfig(
        backend="triton", block_c=128, token_block=32, num_warps=4
    )
    prefill_untiled_cfg = ShortConvConfig(
        backend="triton", block_c=128, token_block=1, num_warps=4
    )
    mixed_tiled_cfg = ShortConvConfig(
        backend="triton", block_c=128, token_block=16, num_warps=4
    )
    decode_cfg = ShortConvConfig(
        backend="triton", block_c=128, token_block=1, num_warps=4
    )

    prefill_buckets = ((1, 19, 8), (4, 256, 64), (16, 2048, 256), (32, 8192, 1024))
    decode_buckets = ((1, 4, 8), (2, 8, 32), (8, 32, 128), (32, 128, 1024))

    prefill_tiled = _plan_jobs(
        mode="prefill", cfg=prefill_tiled_cfg, buckets=prefill_buckets
    )
    prefill_untiled = _plan_jobs(
        mode="prefill", cfg=prefill_untiled_cfg, buckets=prefill_buckets
    )
    mixed_tiled = _plan_jobs(
        mode="mixed", cfg=mixed_tiled_cfg, buckets=prefill_buckets, max_spec=3
    )
    decode_spec = _plan_jobs(
        mode="decode", cfg=decode_cfg, buckets=decode_buckets, max_spec=3
    )
    decode_plain = _plan_jobs(
        mode="decode", cfg=decode_cfg, buckets=decode_buckets, max_spec=0
    )

    assert len(prefill_tiled) == 1
    assert len(prefill_untiled) == 1
    assert len(mixed_tiled) == 1
    assert len(decode_spec) == 1
    assert len(decode_plain) == 1
    # Distinct modes / configs / speculative counts stay distinct compile keys.
    assert (
        len(prefill_tiled | prefill_untiled | mixed_tiled | decode_spec | decode_plain)
        == 5
    )


def _require_sm12x_gpu() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _ = torch.cuda.get_device_capability()
    if major != 12:
        pytest.skip(f"SM12x required; got SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def test_short_conv_cute_single_cubin_parity_padded_tail_and_cuda_graph_cuda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Multi-seq buckets (B=2..16, M=8..64, including padded trailing rows where
    num_tokens < max_tokens) share ONE compiled CuTe cubin (.o) with exact FP32
    reference parity and CUDAGraph replay.
    """
    dev = _require_sm12x_gpu()
    import b12x._lib.compiler as b12x_comp
    from b12x._lib.program_cache import PreparationProgramCache
    from tests.experimental.b12x.sequence.test_short_conv_tuning_gpu import (
        _fp32_reference,
    )

    cache_dir = tmp_path / "short_conv_dedup"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()

    detected = detect_device(dev)
    cute_cfg = ShortConvConfig(backend="cute", block_c=128, token_block=1, num_warps=0)
    channels, kernel_size, dilation, max_spec = 256, 4, 1, 3
    cap = dilation * (kernel_size - 1) + max_spec

    # (max_seqs, max_tokens, live_seqs, live_tokens, max_state_slots)
    cases = [
        (2, 8, 2, 8, 8),
        (4, 16, 3, 10, 32),  # padded tail: 6 trailing output rows must be zeroed!
        (8, 32, 6, 21, 128),  # padded tail: 11 trailing output rows must be zeroed!
        (16, 64, 12, 42, 256),
    ]

    compiled_progs = []
    try:
        with PreparationProgramCache().activate():
            for idx, (max_seqs, max_tokens, live_seqs, live_tokens, slots) in enumerate(
                cases
            ):
                torch.manual_seed(900 + idx)
                # Partition live_tokens across live_seqs (each 1..4 tokens).
                lengths = [live_tokens // live_seqs] * live_seqs
                for r in range(live_tokens % live_seqs):
                    lengths[r] += 1
                qsl = [0]
                for length in lengths:
                    qsl.append(qsl[-1] + length)
                while len(qsl) < max_seqs + 1:
                    qsl.append(qsl[-1])

                args = dict(
                    x=torch.randn(
                        (max_tokens, channels), dtype=torch.bfloat16, device=dev
                    )
                    * 0.5,
                    conv_weight=torch.randn(
                        (channels, kernel_size), dtype=torch.bfloat16, device=dev
                    )
                    * 0.25,
                    conv_state=torch.randn(
                        (slots, channels, cap), dtype=torch.bfloat16, device=dev
                    )
                    * 0.5,
                    out=torch.full(
                        (max_tokens, channels),
                        float("nan"),
                        dtype=torch.bfloat16,
                        device=dev,
                    ),
                    query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=dev),
                    state_slot_ids=torch.arange(
                        max_seqs, dtype=torch.int64, device=dev
                    ),
                    state_is_fresh=torch.zeros(max_seqs, dtype=torch.bool, device=dev),
                    num_accepted_tokens=torch.ones(
                        max_seqs, dtype=torch.int32, device=dev
                    ),
                    num_seqs=torch.tensor([live_seqs], dtype=torch.int32, device=dev),
                    num_tokens=torch.tensor(
                        [live_tokens], dtype=torch.int32, device=dev
                    ),
                )
                prior_state = args["conv_state"].clone()
                expected_out, expected_state = _fp32_reference(
                    args["x"],
                    args["conv_weight"],
                    prior_state,
                    args["query_start_loc"],
                    args["state_slot_ids"],
                    args["state_is_fresh"],
                    args["num_accepted_tokens"],
                    None,
                    live_seqs,
                    mode="decode",
                    dilation=dilation,
                    max_speculative_tokens=max_spec,
                    round_before_silu=True,
                )
                caps = _caps(
                    channels=channels,
                    max_seqs=max_seqs,
                    max_tokens=max_tokens,
                    max_state_slots=slots,
                    max_speculative_tokens=max_spec,
                    device=dev,
                )
                p = short_conv.plan(
                    caps,
                    invocation=short_conv.invocation_from_tensors(**args),
                    override=cute_cfg,
                )
                st = p._materialize(SimpleNamespace(config=cute_cfg), detected)
                compiled_progs.append(st.programs[0])
                scratch = {
                    sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                    for sp in p.scratch_specs()
                }
                binding = st.bind(plan=p, scratch=scratch, **args)

                st.run(binding)
                torch.cuda.synchronize()
                assert torch.isfinite(args["out"]).all()
                torch.testing.assert_close(
                    args["out"], expected_out, atol=2e-2, rtol=2e-2
                )
                torch.testing.assert_close(
                    args["conv_state"], expected_state, atol=0.0, rtol=0.0
                )
                if live_tokens < max_tokens:
                    assert bool((args["out"][live_tokens:] == 0).all())

                # Verify CUDAGraph capture & replay with NaN-poisoned output on largest bucket.
                if idx == len(cases) - 1:
                    args["conv_state"].copy_(prior_state)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        st.run(binding)
                    args["conv_state"].copy_(prior_state)
                    args["out"].fill_(float("nan"))
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(args["out"]).all()
                    torch.testing.assert_close(
                        args["out"], expected_out, atol=2e-2, rtol=2e-2
                    )
                    torch.testing.assert_close(
                        args["conv_state"], expected_state, atol=0.0, rtol=0.0
                    )
                    assert bool((args["out"][live_tokens:] == 0).all())

            assert len({id(prog) for prog in compiled_progs}) == 1
            assert len(list(cache_dir.rglob("*.o"))) == 1
    finally:
        b12x_comp.clear_compile_cache()


def test_short_conv_triton_single_cubin_parity_padded_tail_and_cuda_graph_cuda() -> (
    None
):
    """Prefill tiled, mixed tiled, and speculative-decode Triton pipelines each share
    one compiled program tuple across distinct capacity buckets (including non-tile-multiple
    max_tokens and padded tails where num_tokens < max_tokens) with exact FP32 reference
    parity and CUDAGraph replay.
    """
    dev = _require_sm12x_gpu()
    from b12x._lib.program_cache import PreparationProgramCache
    from tests.experimental.b12x.sequence.test_short_conv_tuning_gpu import (
        _fp32_reference,
    )

    detected = detect_device(dev)
    channels, kernel_size, dilation = 256, 4, 1

    scenarios = [
        (
            "prefill",
            0,
            ShortConvConfig(backend="triton", block_c=128, token_block=32, num_warps=4),
            [
                # Non-multiple-of-32 max_tokens and padded tails.
                (1, 19, 1, 13, 8),
                (2, 73, 2, 50, 32),
                (4, 256, 3, 180, 128),
                (8, 512, 6, 390, 256),
            ],
        ),
        (
            "decode",
            3,
            ShortConvConfig(backend="triton", block_c=128, token_block=1, num_warps=4),
            [
                (1, 4, 1, 3, 8),
                (4, 16, 3, 10, 32),
                (8, 32, 6, 21, 128),
            ],
        ),
        (
            "mixed",
            3,
            ShortConvConfig(backend="triton", block_c=128, token_block=16, num_warps=4),
            [
                (2, 37, 2, 29, 16),
                (6, 144, 5, 110, 64),
            ],
        ),
    ]

    with PreparationProgramCache().activate():
        for mode, max_spec, cfg, cases in scenarios:
            cap = dilation * (kernel_size - 1) + max_spec
            compiled_tuples: list[tuple[int, ...]] = []
            for idx, (max_seqs, max_tokens, live_seqs, live_tokens, slots) in enumerate(
                cases
            ):
                torch.manual_seed(1100 + idx)
                if mode == "decode":
                    lengths = [live_tokens // live_seqs] * live_seqs
                    for r in range(live_tokens % live_seqs):
                        lengths[r] += 1
                    request_is_prefill = None
                elif mode == "mixed":
                    # First half decode (len <= max_spec + 1), remainder prefill.
                    n_dec = max(1, live_seqs // 2)
                    n_pre = live_seqs - n_dec
                    dec_len = min(max_spec + 1, max(1, live_tokens // (live_seqs * 2)))
                    lengths = [dec_len] * n_dec
                    rem = live_tokens - dec_len * n_dec
                    pre_base = rem // n_pre
                    for r in range(n_pre):
                        lengths.append(pre_base + (1 if r < rem % n_pre else 0))
                    prefill_flags = (
                        [False] * n_dec
                        + [True] * n_pre
                        + [True] * (max_seqs - live_seqs)
                    )
                    request_is_prefill = torch.tensor(
                        prefill_flags, dtype=torch.bool, device=dev
                    )
                else:
                    lengths = [live_tokens // live_seqs] * live_seqs
                    for r in range(live_tokens % live_seqs):
                        lengths[r] += 1
                    request_is_prefill = None

                qsl = [0]
                for length in lengths:
                    qsl.append(qsl[-1] + length)
                while len(qsl) < max_seqs + 1:
                    qsl.append(qsl[-1])

                args = dict(
                    x=torch.randn(
                        (max_tokens, channels), dtype=torch.bfloat16, device=dev
                    )
                    * 0.5,
                    conv_weight=torch.randn(
                        (channels, kernel_size), dtype=torch.bfloat16, device=dev
                    )
                    * 0.25,
                    conv_state=torch.randn(
                        (slots, channels, cap), dtype=torch.bfloat16, device=dev
                    )
                    * 0.5,
                    out=torch.full(
                        (max_tokens, channels),
                        float("nan"),
                        dtype=torch.bfloat16,
                        device=dev,
                    ),
                    query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=dev),
                    state_slot_ids=torch.arange(
                        max_seqs, dtype=torch.int64, device=dev
                    ),
                    state_is_fresh=torch.zeros(max_seqs, dtype=torch.bool, device=dev),
                    num_accepted_tokens=torch.ones(
                        max_seqs, dtype=torch.int32, device=dev
                    ),
                    num_seqs=torch.tensor([live_seqs], dtype=torch.int32, device=dev),
                    num_tokens=torch.tensor(
                        [live_tokens], dtype=torch.int32, device=dev
                    ),
                )
                if request_is_prefill is not None:
                    args["request_is_prefill"] = request_is_prefill

                prior_state = args["conv_state"].clone()
                expected_out, expected_state = _fp32_reference(
                    args["x"],
                    args["conv_weight"],
                    prior_state,
                    args["query_start_loc"],
                    args["state_slot_ids"],
                    args["state_is_fresh"],
                    args["num_accepted_tokens"],
                    request_is_prefill,
                    live_seqs,
                    mode=mode,
                    dilation=dilation,
                    max_speculative_tokens=max_spec,
                    round_before_silu=True,
                )
                caps = short_conv.Caps(
                    device=dev,
                    mode=mode,
                    channels=channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    max_tokens=max_tokens,
                    max_seqs=max_seqs,
                    max_state_slots=slots,
                    max_speculative_tokens=max_spec,
                )
                p = short_conv.plan(
                    caps,
                    invocation=short_conv.invocation_from_tensors(**args),
                    override=cfg,
                )
                st = p._materialize(SimpleNamespace(config=cfg), detected)
                compiled_tuples.append(tuple(id(prog) for prog in st.programs))
                scratch = {
                    sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                    for sp in p.scratch_specs()
                }
                binding = st.bind(plan=p, scratch=scratch, **args)

                st.run(binding)
                torch.cuda.synchronize()
                assert torch.isfinite(args["out"]).all()
                torch.testing.assert_close(
                    args["out"], expected_out, atol=2e-2, rtol=2e-2
                )
                torch.testing.assert_close(
                    args["conv_state"], expected_state, atol=0.0, rtol=0.0
                )
                if live_tokens < max_tokens:
                    assert bool((args["out"][live_tokens:] == 0).all())

                if idx == len(cases) - 1:
                    args["conv_state"].copy_(prior_state)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        st.run(binding)
                    args["conv_state"].copy_(prior_state)
                    args["out"].fill_(float("nan"))
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(args["out"]).all()
                    torch.testing.assert_close(
                        args["out"], expected_out, atol=2e-2, rtol=2e-2
                    )
                    torch.testing.assert_close(
                        args["conv_state"], expected_state, atol=0.0, rtol=0.0
                    )
                    assert bool((args["out"][live_tokens:] == 0).all())

            # Every capacity bucket in this scenario shares the exact same compiled kernels.
            assert len(set(compiled_tuples)) == 1
