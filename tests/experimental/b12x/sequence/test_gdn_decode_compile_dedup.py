"""Compile-key deduplication and multi-capacity parity tests for GDN/KDA decode."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    PreparedCall,
    PreparationSession,
)
from b12x.sequence import gdn_decode as gdn
from b12x.sequence.gdn_decode import _kernels, _preparation
from b12x.sequence.gdn_decode._tuning import GdnConfig, TUNING
from b12x.testing.reference.helpers import require_b12x


@pytest.mark.parametrize(
    ("decay_mode", "key_heads", "value_heads", "gate_activation", "recover"),
    [
        ("scalar_gdn", 8, 24, "silu", False),
        ("kda", 8, 8, "sigmoid", False),
        ("kda", 8, 8, "sigmoid", True),
    ],
)
def test_compile_jobs_dedup_across_capacities(
    decay_mode: str,
    key_heads: int,
    value_heads: int,
    gate_activation: str,
    recover: bool,
) -> None:
    """All (max_tokens, max_seqs, max_state_slots) buckets share one CompileJob."""
    device = DetectedDevice(0, DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"))
    cfg = GdnConfig(
        backend="cute" if decay_mode == "scalar_gdn" else "triton", recurrent_block_v=32
    )
    buckets = (
        (1, 1, 16),
        (4, 2, 32),
        (8, 4, 64),
        (16, 8, 128),
        (64, 16, 256),
        (128, 32, 512),
    )

    jobs_by_bucket = []
    for mt, mr, ms in buckets:
        caps = gdn.Caps(
            device="cuda:0",
            max_tokens=mt,
            max_seqs=mr,
            max_state_slots=ms,
            key_heads=key_heads,
            value_heads=value_heads,
            state_index_columns=4,
            state_dtype=torch.float32,
            gate_activation=gate_activation,
            decay_mode=decay_mode,
            recover_speculative_state=recover,
        )
        plan = gdn.plan(caps, override=cfg)
        assert plan.query.max_tokens == mt
        assert plan.query.max_seqs == mr
        assert plan.query.max_state_slots == ms
        jobs = plan._compile_jobs(cfg, device)
        assert len(jobs) == 1
        jobs_by_bucket.append(jobs[0])

    assert len(set(jobs_by_bucket)) == 1
    payload = jobs_by_bucket[0].args[0]
    assert isinstance(payload, FrozenMapping)
    assert payload["max_tokens"] == 1
    assert payload["max_seqs"] == 1
    assert payload["max_state_slots"] == 1


def test_kda_triton_kernel_removes_dead_max_seqs_constexpr() -> None:
    """_packed_sequential_kda_decode_kernel must not declare dead MAX_SEQS constexpr."""
    assert "MAX_SEQS" not in _kernels._packed_sequential_kda_decode_kernel.arg_names


def test_cute_compile_specs_and_launch_grid_use_live_capacities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CuTe Qwen recurrent and gated RMSNorm share cubins and compute runtime grids."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x._lib.compile_plan import ProgramKey
    from b12x.sequence.gdn_decode import _cute_kernels

    compiled_specs: list[tuple[str, int, str]] = []
    raw_calls: list[tuple[str, tuple]] = []

    def _fake_compile(kernel, *args, compile_spec=None, **kwargs):
        del kernel, args, kwargs
        compiled_specs.append(
            (compile_spec.kernel_id, compile_spec.version, compile_spec.hash_key)
        )

        def _raw(*call_args):
            raw_calls.append((compile_spec.kernel_id, call_args))

        _raw.__b12x_programs__ = (ProgramKey("cute", compile_spec.hash_key),)
        return _raw

    monkeypatch.setattr(_cute_kernels, "b12x_compile", _fake_compile)
    monkeypatch.setattr(_cute_kernels, "_fake_pointer", lambda *_a, **_kw: 0)
    monkeypatch.setattr(_cute_kernels, "_pointer", lambda t, _dt: id(t))
    monkeypatch.setattr(_cute_kernels, "current_cuda_stream", lambda: "stream")
    monkeypatch.setattr(
        _cute_kernels, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
    )
    monkeypatch.setattr(_cute_kernels, "Binding", SimpleNamespace)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())

    def _fake_binding(max_seqs: int, max_tokens: int):
        caps = SimpleNamespace(
            max_seqs=max_seqs,
            max_tokens=max_tokens,
            state_index_columns=4,
            key_heads=8,
            value_heads=24,
            key_head_dim=128,
            value_head_dim=128,
            qk_l2norm=True,
            null_state_index=0,
            gate_activation="silu",
        )
        state = SimpleNamespace(
            dtype=torch.bfloat16,
            stride=lambda: (24 * 128 * 128, 128 * 128, 128, 1),
        )
        return SimpleNamespace(
            _state=SimpleNamespace(caps=caps),
            output=SimpleNamespace(device=torch.device("cuda", 0)),
            recurrent_state=state,
            state_indices=SimpleNamespace(dtype=torch.int32),
            A_log=SimpleNamespace(dtype=torch.float32),
            dt_bias=SimpleNamespace(dtype=torch.bfloat16),
            norm_weight=SimpleNamespace(dtype=torch.bfloat16),
        )

    _cute_kernels.clear_packed_recurrent_qwen_cache()
    try:
        k_small, rec_small = _cute_kernels._compile(_fake_binding(2, 8), use_pdl=True)
        k_large, rec_large = _cute_kernels._compile(
            _fake_binding(32, 128), use_pdl=True
        )
        assert k_small == k_large
        assert rec_small is rec_large

        nk_small, norm_small = _cute_kernels._compile_norm_tensors(
            device_index=0,
            max_tokens=4,
            value_heads=24,
            gate_activation="silu",
            norm_weight_dtype=torch.bfloat16,
            norm_fp32=False,
            use_pdl=True,
        )
        nk_large, norm_large = _cute_kernels._compile_norm_tensors(
            device_index=0,
            max_tokens=128,
            value_heads=24,
            gate_activation="silu",
            norm_weight_dtype=torch.bfloat16,
            norm_fp32=False,
            use_pdl=True,
        )
        assert nk_small == nk_large
        assert norm_small is norm_large

        assert [(kid, ver) for kid, ver, _ in compiled_specs] == [
            ("sequence.gdn_decode.packed_recurrent_qwen", 6),
            ("sequence.gdn_decode.gated_rmsnorm", 4),
        ]

        # Launch recurrent with two different sequence capacities -> live (max_seqs, work_ctas).
        for n_seqs in (2, 32):
            rec_small(
                torch.empty((n_seqs, 5120), dtype=torch.bfloat16),
                torch.empty((n_seqs, 24), dtype=torch.bfloat16),
                torch.empty((n_seqs, 24), dtype=torch.bfloat16),
                torch.empty((24,), dtype=torch.float32),
                torch.empty((24,), dtype=torch.bfloat16),
                torch.empty((4, 24, 128, 128), dtype=torch.bfloat16),
                torch.empty((n_seqs + 1,), dtype=torch.int32),
                torch.empty((n_seqs,), dtype=torch.int32),
                torch.empty((n_seqs, 4), dtype=torch.int32),
                torch.empty((1,), dtype=torch.int32),
                torch.empty((n_seqs, 24, 128), dtype=torch.bfloat16),
                0.08838834764831845,
            )

        rec_calls = [
            args
            for kid, args in raw_calls
            if kid == "sequence.gdn_decode.packed_recurrent_qwen"
        ]
        assert len(rec_calls) == 2
        # args[-3] = max_seqs, args[-2] = work_ctas, args[-1] = stream
        assert rec_calls[0][-3] == 2
        assert rec_calls[0][-2] == min(
            _cute_kernels._MAX_WORK_CTAS,
            2 * 24 * (128 // _cute_kernels._VALUE_ROWS_PER_CTA),
        )
        assert rec_calls[1][-3] == 32
        assert rec_calls[1][-2] == min(
            _cute_kernels._MAX_WORK_CTAS,
            32 * 24 * (128 // _cute_kernels._VALUE_ROWS_PER_CTA),
        )

        # Launch gated RMSNorm with two different token capacities -> live (token_capacity, grid_ctas).
        for n_toks in (4, 128):
            out = torch.empty((n_toks, 24, 128), dtype=torch.bfloat16)
            z = torch.empty((n_toks, 24, 128), dtype=torch.bfloat16)
            w = torch.empty((128,), dtype=torch.bfloat16)
            nt = torch.empty((1,), dtype=torch.int32)
            norm_small(out, z, w, nt, 1e-6)

        norm_calls = [
            args
            for kid, args in raw_calls
            if kid == "sequence.gdn_decode.gated_rmsnorm"
        ]
        assert len(norm_calls) == 2
        # args[4] = token_capacity, args[-2] = grid_ctas, args[-1] = stream
        assert norm_calls[0][4] == 4
        assert norm_calls[0][-2] == min(
            _cute_kernels._NORM_MAX_CTAS,
            (4 * 24 + _cute_kernels._NORM_WARPS_PER_CTA - 1)
            // _cute_kernels._NORM_WARPS_PER_CTA,
        )
        assert norm_calls[1][4] == 128
        assert norm_calls[1][-2] == min(
            _cute_kernels._NORM_MAX_CTAS,
            (128 * 24 + _cute_kernels._NORM_WARPS_PER_CTA - 1)
            // _cute_kernels._NORM_WARPS_PER_CTA,
        )
    finally:
        _cute_kernels.clear_packed_recurrent_qwen_cache()


def _make_tensors(
    device: torch.device,
    caps: gdn.Caps,
    lengths: tuple[int, ...],
    seed: int,
    *,
    over_live_seqs: bool = False,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    m, n, slots = caps.max_tokens, caps.max_seqs, caps.max_state_slots
    h, cols = caps.value_heads, caps.state_index_columns
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    live_tokens = starts[-1]
    starts_padded = starts + [live_tokens] * (n + 1 - len(starts))
    state_indices = torch.zeros((n, cols), dtype=torch.int32)
    next_slot = 1
    for i in range(n):
        for c in range(cols):
            state_indices[i, c] = next_slot % slots
            if state_indices[i, c] == 0:
                state_indices[i, c] = 1
            next_slot += 1

    common = dict(
        mixed_qkv=(torch.randn((m, caps.packed_qkv_width), generator=gen) * 0.25)
        .to(torch.bfloat16)
        .to(device),
        z=(torch.randn((m, h, 128), generator=gen) * 0.5).to(torch.bfloat16).to(device),
        A_log=(-torch.rand((h,), generator=gen) * 2.0).to(torch.float32).to(device),
        norm_weight=(torch.randn((128,), generator=gen) * 0.25 + 1.0)
        .to(torch.bfloat16)
        .to(device),
        recurrent_state=(torch.randn((slots, h, 128, 128), generator=gen) * 0.1)
        .to(caps.state_dtype)
        .to(device),
        query_start_loc=torch.tensor(starts_padded, dtype=torch.int32, device=device),
        num_accepted_tokens=torch.ones((n,), dtype=torch.int32, device=device),
        state_indices=state_indices.to(device),
        num_seqs=torch.tensor(
            [n + 5 if over_live_seqs else len(lengths)],
            dtype=torch.int32,
            device=device,
        ),
        num_tokens=torch.tensor([live_tokens], dtype=torch.int32, device=device),
        output=torch.empty((m, h, 128), dtype=torch.bfloat16, device=device),
    )
    if caps.is_kda:
        common["raw_g"] = (
            (torch.randn((m, h, 128), generator=gen) * 0.5)
            .to(torch.bfloat16)
            .to(device)
        )
        common["raw_beta"] = (
            (torch.randn((m, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
        )
        common["dt_bias"] = (
            (torch.randn((h, 128), generator=gen) * 0.2).to(torch.float32).to(device)
        )
    else:
        common["a"] = (
            (torch.randn((m, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
        )
        common["b"] = (
            (torch.randn((m, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
        )
        common["dt_bias"] = (
            (torch.randn((h,), generator=gen) * 0.2).to(torch.bfloat16).to(device)
        )
    return common


@torch.inference_mode()
def test_shared_cubin_multi_capacity_qwen_and_kda_parity_and_cuda_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multiple (max_tokens, max_seqs, max_state_slots) buckets share cubins and match reference."""
    device = require_b12x()
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x._lib.compiler import clear_compile_cache
    from b12x.sequence.gdn_decode import _cute_kernels

    cache_dir = tmp_path / "gdn_decode_dedup_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))

    clear_compile_cache()
    _preparation.compile_decode.cache_clear()
    _cute_kernels.clear_packed_recurrent_qwen_cache()

    qwen_buckets = (
        ("q_s1", 4, 1, 8, (2,), False),
        ("q_s4", 16, 4, 32, (3, 1, 2), False),
        ("q_s12", 48, 12, 64, (2, 1, 3, 2, 1, 1, 2, 1, 1, 2, 1, 2), True),
    )

    session = PreparationSession(device=device, autotune=False, compile_workers=1)
    result = None
    try:
        qwen_data = {}
        requests = []
        for name, mt, mr, ms, lengths, over_live in qwen_buckets:
            caps = gdn.Caps(
                device=device,
                max_tokens=mt,
                max_seqs=mr,
                max_state_slots=ms,
                key_heads=4,
                value_heads=12,
                state_index_columns=4,
                state_dtype=torch.bfloat16,
                gate_activation="silu",
                decay_mode="scalar_gdn",
                null_state_index=0,
            )
            tensors = _make_tensors(
                device, caps, lengths, seed=100 + mt, over_live_seqs=over_live
            )
            inv = gdn.invocation_from_tensors(caps, **tensors)
            decl = gdn.plan(caps, invocation=inv)
            scratch = torch.empty(
                decl.memory_requirements().scratch_nbytes,
                dtype=torch.uint8,
                device=device,
            )
            qwen_data[name] = (caps, tensors, scratch)

            def _make_pc(t=tensors, sc=scratch):
                def _pc(state):
                    init_s = t["recurrent_state"].clone()
                    b = state.bind(scratch=sc, **t)
                    return PreparedCall(
                        run=lambda: state.run(b),
                        restore=lambda: t["recurrent_state"].copy_(init_s),
                    )

                return _pc

            requests.append(decl.request(name=name, prepare_call=_make_pc()))

        result = session.prepare(tuple(requests))

        # All 3 Qwen buckets share 1 recurrent + 1 norm CuTe cubin = 2 .o files (vs 6 before).
        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) == 2, f"expected 2 compiled CuTe objects, found {len(objs)}"

        for name, mt, mr, ms, lengths, over_live in qwen_buckets:
            caps, tensors, scratch = qwen_data[name]
            init_state = tensors["recurrent_state"].clone()
            ref_state = init_state.clone()
            # Reference takes live_seqs clamped to max_seqs.
            ref_num_seqs = tensors["num_seqs"].clamp(max=mr)
            expected = gdn.reference.decode(
                mixed_qkv=tensors["mixed_qkv"],
                a=tensors["a"],
                b=tensors["b"],
                z=tensors["z"],
                A_log=tensors["A_log"],
                dt_bias=tensors["dt_bias"],
                norm_weight=tensors["norm_weight"],
                recurrent_state=ref_state,
                query_start_loc=tensors["query_start_loc"],
                num_accepted_tokens=tensors["num_accepted_tokens"],
                state_indices=tensors["state_indices"],
                num_seqs=ref_num_seqs,
                num_tokens=tensors["num_tokens"],
                key_heads=caps.key_heads,
                value_heads=caps.value_heads,
                gate_activation=caps.gate_activation,
                qk_l2norm=caps.qk_l2norm,
                null_state_index=caps.null_state_index,
                eps=1.0e-6,
            )

            binding = gdn.bind(result.plans[name], scratch=scratch, **tensors)
            graph = torch.cuda.CUDAGraph()
            try:
                gdn.run(binding, eps=1.0e-6)
                tensors["recurrent_state"].copy_(init_state)
                with session.capture(), torch.cuda.graph(graph):
                    gdn.run(binding, eps=1.0e-6)
                tensors["recurrent_state"].copy_(init_state)
                tensors["output"].fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(
                    tensors["output"], expected, rtol=1e-2, atol=2e-2
                )
                torch.testing.assert_close(
                    tensors["recurrent_state"], ref_state, rtol=1e-2, atol=1e-2
                )
            finally:
                graph.reset()
    finally:
        if result is not None:
            result.close()
        session.close()

    # Now verify non-recovery KDA Triton buckets also share one compiled kernel and match reference.
    kda_buckets = (
        ("k_s1", 4, 1, 8, (2,)),
        ("k_s4", 16, 4, 32, (3, 1, 2)),
        ("k_s8", 32, 8, 64, (2, 1, 3, 2, 1)),
    )
    session_kda = PreparationSession(device=device, autotune=False, compile_workers=1)
    result_kda = None
    try:
        kda_data = {}
        kda_reqs = []
        for name, mt, mr, ms, lengths in kda_buckets:
            caps = gdn.Caps(
                device=device,
                max_tokens=mt,
                max_seqs=mr,
                max_state_slots=ms,
                key_heads=4,
                value_heads=4,
                state_index_columns=4,
                state_dtype=torch.float32,
                gate_activation="sigmoid",
                decay_mode="kda",
                null_state_index=0,
            )
            tensors = _make_tensors(device, caps, lengths, seed=500 + mt)
            inv = gdn.invocation_from_tensors(caps, **tensors)
            decl = gdn.plan(caps, invocation=inv)
            scratch = torch.empty(
                decl.memory_requirements().scratch_nbytes,
                dtype=torch.uint8,
                device=device,
            )
            kda_data[name] = (caps, tensors, scratch)

            def _make_pc_kda(t=tensors, sc=scratch):
                def _pc(state):
                    init_s = t["recurrent_state"].clone()
                    b = state.bind_kda(scratch=sc, **t)
                    return PreparedCall(
                        run=lambda: state.run(b),
                        restore=lambda: t["recurrent_state"].copy_(init_s),
                    )

                return _pc

            kda_reqs.append(decl.request(name=name, prepare_call=_make_pc_kda()))

        result_kda = session_kda.prepare(tuple(kda_reqs))
        for name, mt, mr, ms, lengths in kda_buckets:
            caps, tensors, scratch = kda_data[name]
            init_state = tensors["recurrent_state"].clone()
            ref_state = init_state.clone()
            expected = gdn.reference.decode_kda(
                mixed_qkv=tensors["mixed_qkv"],
                raw_g=tensors["raw_g"],
                raw_beta=tensors["raw_beta"],
                z=tensors["z"],
                A_log=tensors["A_log"],
                dt_bias=tensors["dt_bias"],
                norm_weight=tensors["norm_weight"],
                recurrent_state=ref_state,
                query_start_loc=tensors["query_start_loc"],
                num_accepted_tokens=tensors["num_accepted_tokens"],
                state_indices=tensors["state_indices"],
                num_seqs=tensors["num_seqs"],
                num_tokens=tensors["num_tokens"],
                heads=caps.value_heads,
                qk_l2norm=caps.qk_l2norm,
                null_state_index=caps.null_state_index,
                eps=1.0e-6,
            )

            binding = gdn.bind_kda(result_kda.plans[name], scratch=scratch, **tensors)
            graph = torch.cuda.CUDAGraph()
            try:
                gdn.run_kda(binding, eps=1.0e-6)
                tensors["recurrent_state"].copy_(init_state)
                with session_kda.capture(), torch.cuda.graph(graph):
                    gdn.run_kda(binding, eps=1.0e-6)
                tensors["recurrent_state"].copy_(init_state)
                tensors["output"].fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(
                    tensors["output"], expected, rtol=1e-2, atol=2e-2
                )
                torch.testing.assert_close(
                    tensors["recurrent_state"], ref_state, rtol=1e-4, atol=1e-4
                )
            finally:
                graph.reset()
    finally:
        if result_kda is not None:
            result_kda.close()
        session_kda.close()
        clear_compile_cache()
        _preparation.compile_decode.cache_clear()
        _cute_kernels.clear_packed_recurrent_qwen_cache()
