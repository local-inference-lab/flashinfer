"""Compile-key deduplication and multi-capacity parity tests for MLA compression."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import mla_compress as op
from b12x.attention.mla_compress import _impl, _preparation
from b12x.attention.mla_compress.reference import streaming_reference
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    PreparedCall,
    PreparationSession,
)
from b12x.testing.reference.helpers import require_b12x


@pytest.mark.parametrize("ratio", [1, 2])
def test_compile_jobs_dedup_across_capacities(ratio: int) -> None:
    """Capacities share one CompileJob per (ratio, small-grid PDL regime)."""
    device = DetectedDevice(0, DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"))

    small_buckets = (
        (1, 1, 1),
        (2, 1, 8),
        (8, 2, 16),
        (16, 4, 64),
        (64, 16, 128),
        (256, 32, 256),
    )
    large_buckets = (
        (257, 16, 64),
        (512, 32, 128),
        (2048, 64, 512),
        (8192, 128, 1024),
    )

    small_jobs = {
        op.plan(
            op.Caps(
                device="cuda:0",
                max_tokens=mt,
                max_requests=mr,
                max_states=ms,
                ratio=ratio,
            )
        )._compile_jobs(None, device)
        for mt, mr, ms in small_buckets
    }
    large_jobs = {
        op.plan(
            op.Caps(
                device="cuda:0",
                max_tokens=mt,
                max_requests=mr,
                max_states=ms,
                ratio=ratio,
            )
        )._compile_jobs(None, device)
        for mt, mr, ms in large_buckets
    }

    assert len(small_jobs) == 1
    assert len(large_jobs) == 1
    assert small_jobs != large_jobs

    small_payload = next(iter(small_jobs))[0].args[0]
    large_payload = next(iter(large_jobs))[0].args[0]
    assert small_payload["ratio"] == ratio
    assert small_payload["max_tokens"] == 1
    assert small_payload["max_requests"] == 1
    assert small_payload["max_states"] == 1
    assert large_payload["ratio"] == ratio
    assert large_payload["max_tokens"] == 257
    assert large_payload["max_requests"] == 1
    assert large_payload["max_states"] == 1


def test_compile_specs_ignore_capacities_and_merge_when_pdl_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KernelCompileSpec depends only on (ratio, int(use_pdl)), never on capacities."""
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x._lib.compile_plan import ProgramKey
    from b12x._lib.utils import pdl as pdl_mod
    from b12x.attention.mla_compress import _cute

    recorded: list[tuple[str, int, tuple[object, ...], str]] = []

    def _fake_compile_cute(entry, *args, compile_spec=None, **kwargs):
        del entry, args, kwargs
        facts = tuple(json.loads(compile_spec.json_key)["facts"])
        recorded.append(
            (
                compile_spec.kernel_id,
                compile_spec.version,
                facts,
                compile_spec.hash_key,
            )
        )
        return SimpleNamespace(
            spec=compile_spec,
            __b12x_programs__=(ProgramKey("cute", compile_spec.hash_key),),
        )

    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 121)
    monkeypatch.setattr(_cute, "compile_cute", _fake_compile_cute)
    monkeypatch.setattr(_cute, "make_ptr", lambda *a, **kw: 0)
    monkeypatch.setattr(_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        _cute, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())

    _cute.compile_compress.cache_clear()
    _cute._compile_compress_no_commit.cache_clear()
    try:
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
        _cute.compile_compress(2, 8, 2, 4, 0)
        _cute.compile_compress(2, 64, 16, 128, 0)
        _cute.compile_compress(2, 512, 32, 256, 0)

        full_keys = [
            k for kid, _v, k, _h in recorded if kid == "attention.mla_compress.cute"
        ]
        full_hashes = [
            h for kid, _v, _k, h in recorded if kid == "attention.mla_compress.cute"
        ]
        nc_keys = [
            k
            for kid, _v, k, _h in recorded
            if kid == "attention.mla_compress.cute_no_commit"
        ]
        # 8 and 64 both resolve use_pdl=True -> identical spec key (2, 1); 512 -> (2, 0).
        assert full_keys == [(2, 1), (2, 1), (2, 0)]
        assert full_hashes[0] == full_hashes[1] != full_hashes[2]
        # _compile_compress_no_commit is canonicalized by PDL regime, so 8 and 64 hit cache.
        assert nc_keys == [(2, 1), (2, 0)]

        recorded.clear()
        _cute.compile_compress.cache_clear()
        _cute._compile_compress_no_commit.cache_clear()
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
        _cute.compile_compress(1, 16, 4, 8, 0)
        _cute.compile_compress(1, 2048, 64, 512, 0)
        assert [(kid, v, k) for kid, v, k, _h in recorded] == [
            ("attention.mla_compress.cute", 6, (1, 0)),
            ("attention.mla_compress.cute", 6, (1, 0)),
        ]
        assert recorded[0][3] == recorded[1][3]
    finally:
        _cute.compile_compress.cache_clear()
        _cute._compile_compress_no_commit.cache_clear()


def test_state_run_passes_live_capacities_including_int64_max_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_State.run forwards live (max_tokens, max_requests, max_states) as Int32/Int32/Int64."""
    cutlass = pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x._lib import compiler as compiler_mod
    from b12x._lib.utils import device as device_mod
    from b12x.attention.mla_compress import _cute

    launched: list[tuple[object, tuple]] = []

    monkeypatch.setattr(
        compiler_mod, "run_compiled", lambda prog, args: launched.append((prog, args))
    )
    monkeypatch.setattr(
        _cute, "run_compiled", lambda prog, args: launched.append((prog, args))
    )
    monkeypatch.setattr(device_mod, "current_cuda_stream", lambda: "stream")
    monkeypatch.setattr(_cute, "current_cuda_stream", lambda: "stream")
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: nullcontext())

    large_max_states = (2**31) + 77
    caps_r2 = op.Caps(
        device="cuda:0",
        max_tokens=33,
        max_requests=5,
        max_states=large_max_states,
        ratio=2,
    )
    pair = _cute._CompiledCompressPair("full-prog", "nc-prog")
    state_r2 = _impl._State(caps_r2, pair)
    binding_r2 = SimpleNamespace(
        _state=state_r2,
        _pointers=("p0",),
        val_row_stride=1024,
        gate_row_stride=1024,
        out="out",
        emitted="emitted",
        emitted_slots="eslots",
    )

    state_r2.run(binding_r2, skip_commit=False)
    state_r2.run(binding_r2, skip_commit=True)

    caps_r1 = op.Caps(
        device="cuda:0",
        max_tokens=19,
        max_requests=3,
        max_states=large_max_states,
        ratio=1,
    )
    state_r1 = _impl._State(caps_r1, "r1-prog")
    binding_r1 = SimpleNamespace(
        _state=state_r1,
        _pointers=("p0",),
        val_row_stride=640,
        gate_row_stride=640,
        out="out",
        emitted="emitted",
        emitted_slots="eslots",
    )
    state_r1.run(binding_r1)

    assert [prog for prog, _ in launched] == ["full-prog", "nc-prog", "r1-prog"]
    for (_, args), (mt, mr, ms) in zip(
        launched,
        (
            (33, 5, large_max_states),
            (33, 5, large_max_states),
            (19, 3, large_max_states),
        ),
        strict=True,
    ):
        assert isinstance(args[-4], cutlass.Int32) and int(args[-4]) == mt
        assert isinstance(args[-3], cutlass.Int32) and int(args[-3]) == mr
        assert isinstance(args[-2], cutlass.Int64) and int(args[-2]) == ms
        assert args[-1] == "stream"


def _make_owned(device: torch.device, caps: op.Caps) -> dict[str, torch.Tensor]:
    owned: dict[str, torch.Tensor] = dict(
        values=torch.empty(
            (caps.max_tokens, 512),
            dtype=torch.float32 if caps.ratio == 2 else torch.bfloat16,
            device=device,
        ),
        weight=torch.linspace(-1.1, 1.3, 512, device=device),
        query_start_loc=torch.zeros(
            caps.max_requests + 1, dtype=torch.int32, device=device
        ),
        positions=torch.zeros(caps.max_requests, dtype=torch.int64, device=device),
        state_ids=torch.full(
            (caps.max_requests,), -1, dtype=torch.int64, device=device
        ),
        destination_slots=torch.arange(
            caps.max_tokens, dtype=torch.int64, device=device
        )
        + 2**35,
        live_counts=torch.zeros(2, dtype=torch.int32, device=device),
        out=torch.empty((caps.max_tokens, 512), dtype=torch.bfloat16, device=device),
        emitted=torch.empty(caps.max_tokens, dtype=torch.bool, device=device),
        emitted_slots=torch.empty(caps.max_tokens, dtype=torch.int64, device=device),
    )
    if caps.ratio == 2:
        owned.update(
            gates=torch.empty(
                (caps.max_tokens, 512), dtype=torch.float32, device=device
            ),
            pending_values=torch.zeros(
                (caps.max_states, 512), dtype=torch.float32, device=device
            ),
            pending_gates=torch.zeros(
                (caps.max_states, 512), dtype=torch.float32, device=device
            ),
            pending_position=torch.full(
                (caps.max_states,), -1, dtype=torch.int64, device=device
            ),
        )
    return owned


def _fill_step(
    binding: op.Binding,
    lengths: list[int],
    positions: list[int],
    ids: list[int],
    seed: int,
) -> dict[str, object]:
    caps = binding._state.caps
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    n = starts[-1]
    binding.query_start_loc.copy_(
        torch.tensor(
            starts + [n] * (caps.max_requests + 1 - len(starts)),
            dtype=torch.int32,
            device=caps.device,
        )
    )
    binding.positions.copy_(
        torch.tensor(
            positions + [-1] * (caps.max_requests - len(positions)),
            dtype=torch.int64,
            device=caps.device,
        )
    )
    binding.state_ids.copy_(
        torch.tensor(
            ids + [-1] * (caps.max_requests - len(ids)),
            dtype=torch.int64,
            device=caps.device,
        )
    )
    binding.live_counts.copy_(
        torch.tensor([n, len(lengths)], dtype=torch.int32, device=caps.device)
    )
    gen = torch.Generator().manual_seed(seed)
    values = torch.randn((caps.max_tokens, 512), generator=gen).to(binding.values.dtype)
    binding.values.copy_(values)
    gates = None
    if binding.gates is not None:
        gates = torch.randn((caps.max_tokens, 512), generator=gen) * 20
        gates[:, ::2] *= -1
        binding.gates.copy_(gates)
    return dict(
        values=values,
        gates=gates,
        weight=binding.weight.cpu(),
        starts=starts,
        positions=positions,
        state_ids=ids,
        slots=binding.destination_slots.cpu(),
        ratio=caps.ratio,
    )


@torch.inference_mode()
def test_shared_cubin_multi_capacity_parity_and_cuda_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multiple capacity buckets share cubins per (ratio, PDL regime) and match reference."""
    device = require_b12x()
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x._lib.compiler import clear_compile_cache
    from b12x.attention.mla_compress import _cute

    cache_dir = tmp_path / "mla_compress_dedup_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))

    clear_compile_cache()
    _preparation.compile_mla_compress.cache_clear()
    _cute.compile_compress.cache_clear()
    _cute._compile_compress_no_commit.cache_clear()

    specs = (
        ("r2_s1", 2, 8, 2, 4),
        ("r2_s2", 2, 64, 8, 16),
        ("r2_l1", 2, 512, 16, 32),
        ("r2_l2", 2, 1024, 32, 64),
        ("r1_s1", 1, 8, 2, 4),
        ("r1_s2", 1, 64, 8, 16),
    )

    owned_by_name: dict[str, dict[str, torch.Tensor]] = {}
    requests = []
    for name, ratio, mt, mr, ms in specs:
        caps = op.Caps(
            device=device, max_tokens=mt, max_requests=mr, max_states=ms, ratio=ratio
        )
        owned = _make_owned(device, caps)
        owned_by_name[name] = owned

        def _make_prepare_call(owned_map=owned):
            def _prepare_call(state):
                binding = state.bind(**owned_map)
                return PreparedCall(run=lambda: state.run(binding))

            return _prepare_call

        requests.append(
            op.plan(caps).request(name=name, prepare_call=_make_prepare_call())
        )

    session = PreparationSession(device=device, autotune=False, compile_workers=1)
    result = None
    try:
        result = session.prepare(tuple(requests))

        # 4 ratio-2 buckets across 2 PDL regimes -> at most 4 .o files (2 full + 2 no_commit);
        # 2 ratio-1 small-grid buckets -> 1 .o file. Total <= 5 (vs 10 before deduplication).
        objs = sorted(cache_dir.rglob("*.o"))
        assert 1 <= len(objs) <= 5, f"expected <= 5 compiled objects, found {len(objs)}"

        # Verify numerical parity across all buckets (including padded NaN tails,
        # out-of-range state_id >= max_states, skip_commit, and CUDA graph replay).
        for idx, (name, ratio, mt, mr, ms) in enumerate(specs):
            plan = result.plans[name]
            owned = owned_by_name[name]
            if ratio == 2:
                owned["pending_position"].fill_(-1)
            binding = op.bind(plan, **owned)

            ref_state: dict[int, tuple] = {}
            steps = (
                ([3, 1], [0, 0], [0, ms - 1]),
                # Include an out-of-range state_id == ms to test runtime Int64 max_states guard.
                ([2, 1], [3, 1], [0, ms]),
            )
            graph = torch.cuda.CUDAGraph()
            try:
                _fill_step(binding, [2], [0], [0], 1000 + idx)
                op.run(binding)
                if ratio == 2:
                    owned["pending_position"].fill_(-1)
                with session.capture(), torch.cuda.graph(graph):
                    op.run(binding)

                for step_i, (lengths, positions, ids) in enumerate(steps):
                    kwargs = _fill_step(
                        binding, lengths, positions, ids, 2000 + idx * 10 + step_i
                    )
                    # Reference rejects out-of-range state_id by passing -1.
                    ref_ids = [sid if 0 <= sid < ms else -1 for sid in ids]
                    expected = streaming_reference(
                        **{**kwargs, "state_ids": ref_ids}, state=ref_state
                    )
                    # Poison all output rows (including padded tail [nt, max_tokens)).
                    binding.out.fill_(float("nan"))
                    binding.emitted.fill_(True)
                    binding.emitted_slots.fill_(77)
                    graph.replay()
                    torch.cuda.synchronize(device)
                    torch.testing.assert_close(
                        binding.out.cpu(), expected[0], rtol=0.012, atol=0.016
                    )
                    torch.testing.assert_close(
                        binding.emitted.cpu(), expected[1], rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        binding.emitted_slots.cpu(), expected[2], rtol=0, atol=0
                    )
            finally:
                graph.reset()

            if ratio == 2:
                # Also verify skip_commit=True uses live capacities and preserves pending_position.
                owned["pending_position"].fill_(-1)
                kwargs = _fill_step(binding, [3, 1], [0, 0], [0, 1], 3000 + idx)
                expected = streaming_reference(**kwargs, state={})
                binding.out.fill_(float("nan"))
                binding.emitted.fill_(True)
                binding.emitted_slots.fill_(99)
                op.run(binding, skip_commit=True)
                torch.cuda.synchronize(device)
                torch.testing.assert_close(
                    binding.out.cpu(), expected[0], rtol=0.012, atol=0.016
                )
                torch.testing.assert_close(
                    binding.emitted.cpu(), expected[1], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    binding.emitted_slots.cpu(), expected[2], rtol=0, atol=0
                )
                assert torch.all(owned["pending_position"] == -1)
    finally:
        if result is not None:
            result.close()
        session.close()
        clear_compile_cache()
        _preparation.compile_mla_compress.cache_clear()
        _cute.compile_compress.cache_clear()
        _cute._compile_compress_no_commit.cache_clear()
