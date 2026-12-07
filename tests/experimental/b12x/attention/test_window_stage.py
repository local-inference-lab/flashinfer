"""Validation, compile-spec keying, and GPU refcheck for window staging."""

from contextlib import nullcontext

import pytest
import torch

pytest.importorskip("cutlass")
pytest.importorskip("cuda.bindings.driver")

from b12x.attention._window_stage import WindowStageKernel
from b12x.attention.paged import (
    _window_contract,
    compile_window_stage,
    run_window_stage,
)
from b12x.testing.reference.helpers import require_b12x


def test_lookback_defaults_to_the_history_length():
    kernel = WindowStageKernel(heads=2, dim=128, capacity=8, window=1152)
    assert kernel.lookback == kernel.window == 1152


def test_lookback_may_be_shorter_than_the_history():
    kernel = WindowStageKernel(heads=2, dim=128, capacity=8, window=1152, lookback=1024)
    assert (kernel.window, kernel.lookback) == (1152, 1024)


@pytest.mark.parametrize("lookback", [0, -1, 1153, 1024.0, True, False])
def test_lookback_outside_the_history_is_rejected(lookback):
    with pytest.raises(ValueError):
        WindowStageKernel(heads=2, dim=128, capacity=8, window=1152, lookback=lookback)


def test_compile_window_stage_keys_compile_spec_by_effective_lookback(monkeypatch):
    captured = []

    def fake_compile_kernel(kernel, *args, compile_spec=None, **kwargs):
        captured.append((kernel, compile_spec))
        return compile_spec

    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    monkeypatch.setattr(_window_contract, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(_window_contract, "compile_kernel", fake_compile_kernel)

    common = dict(
        heads=2,
        dim=128,
        capacity=1160,
        window=1152,
        history_dtype="float8_e4m3fn",
        first_position=5,
        device_ordinal=0,
    )
    spec_default = compile_window_stage(**common)
    spec_full = compile_window_stage(**common, lookback=1152)
    spec_short = compile_window_stage(**common, lookback=1024)

    assert spec_default.version == 3
    assert spec_default == spec_full
    assert spec_default.hash_key == spec_full.hash_key
    assert spec_default.json_key == spec_full.json_key
    assert spec_short != spec_default
    assert spec_short.hash_key != spec_default.hash_key
    assert spec_short.json_key != spec_default.json_key
    assert [kernel.lookback for kernel, _ in captured] == [1152, 1152, 1024]

    with pytest.raises(ValueError):
        compile_window_stage(**common, lookback=0)
    assert len(captured) == 3


def _reference_window_stage(
    hk: torch.Tensor,
    hv: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    starts: torch.Tensor,
    states: torch.Tensor,
    offsets: torch.Tensor,
    lengths: torch.Tensor,
    counts: torch.Tensor,
    *,
    capacity: int,
    window: int,
    first_position: int,
    lookback: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = starts.numel()
    num_states, _, heads, dim = hk.shape
    device = hk.device
    positions = torch.arange(capacity, device=device, dtype=torch.int64)
    hk_f32 = hk.to(torch.bfloat16).float()
    hv_f32 = hv.to(torch.bfloat16).float()
    key_f32 = key.float()
    value_f32 = value.float()
    out_k = torch.zeros(
        (rows, capacity, heads, dim), device=device, dtype=torch.float32
    )
    out_v = torch.zeros_like(out_k)

    for row in range(rows):
        if int(lengths[row]) <= 0:
            continue
        start = int(starts[row])
        state = int(states[row])
        if state < 0:
            state += num_states
        offset = int(offsets[row])
        count = int(counts[row])
        first = max(start - lookback, first_position)
        absolute = first + positions
        valid = absolute < start + count
        from_history = valid & (absolute < start)
        from_candidate = valid & (absolute >= start)
        if from_history.any():
            ring = torch.remainder(absolute[from_history], window)
            out_k[row, from_history] = hk_f32[state, ring]
            out_v[row, from_history] = hv_f32[state, ring]
        if from_candidate.any():
            cand = (offset + absolute[from_candidate] - start).clamp(
                0, key.shape[0] - 1
            )
            out_k[row, from_candidate] = key_f32[cand]
            out_v[row, from_candidate] = value_f32[cand]

    return (
        out_k.clamp(-448.0, 448.0).to(torch.float8_e4m3fn),
        out_v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn),
    )


@pytest.mark.parametrize(
    ("history_dtype", "lookback"),
    [
        ("float8_e4m3fn", None),
        ("float8_e4m3fn", 1024),
        ("bfloat16", 1024),
    ],
)
def test_window_stage_gpu_matches_reference(history_dtype, lookback):
    device = require_b12x()
    torch.manual_seed(112)

    heads, dim = 2, 128
    window, capacity, first_position = 1152, 1160, 5
    effective_lookback = window if lookback is None else lookback
    num_states = 4

    hist_torch_dtype = (
        torch.float8_e4m3fn if history_dtype == "float8_e4m3fn" else torch.bfloat16
    )
    hk = (torch.randn(num_states, window, heads, dim, device=device) * 2.0).to(
        hist_torch_dtype
    )
    hv = (torch.randn(num_states, window, heads, dim, device=device) * 2.0).to(
        hist_torch_dtype
    )

    # Row 0: ring wraparound (start > window) with BF16 candidates and tail zeros.
    # Row 1: start < first_position + lookback clamping to first_position.
    # Row 2: exact boundary start == first_position + lookback with negative state index.
    # Row 3: zero-length row must zero all output positions.
    counts = torch.tensor([5, 4, 3, 4], device=device, dtype=torch.int32)
    offsets = torch.tensor([0, 5, 9, 12], device=device, dtype=torch.int32)
    lengths = torch.tensor([1, 1, 1, 0], device=device, dtype=torch.int32)
    starts = torch.tensor(
        [window + 300, 20, first_position + effective_lookback, window + 50],
        device=device,
        dtype=torch.int64,
    )
    states = torch.tensor([0, 2, -1, 1], device=device, dtype=torch.int64)

    total_candidates = int(counts.sum().item())
    key = (torch.randn(total_candidates, heads, dim, device=device) * 2.0).bfloat16()
    value = (torch.randn(total_candidates, heads, dim, device=device) * 2.0).bfloat16()

    # Pre-fill outputs with non-zero values to verify tail and zero-length zeroing.
    ok = torch.full((starts.numel(), capacity, heads, dim), 1.5, device=device).to(
        torch.float8_e4m3fn
    )
    ov = torch.full_like(ok.float(), -2.5).to(torch.float8_e4m3fn)

    program = compile_window_stage(
        heads=heads,
        dim=dim,
        capacity=capacity,
        window=window,
        history_dtype=history_dtype,
        first_position=first_position,
        device_ordinal=device.index or 0,
        lookback=lookback,
    )
    run_window_stage(
        program,
        (hk, hv, key, value, ok, ov, starts, states, offsets, lengths, counts),
        history_dtype=history_dtype,
    )
    torch.cuda.synchronize(device)

    ref_k, ref_v = _reference_window_stage(
        hk,
        hv,
        key,
        value,
        starts,
        states,
        offsets,
        lengths,
        counts,
        capacity=capacity,
        window=window,
        first_position=first_position,
        lookback=effective_lookback,
    )
    torch.testing.assert_close(ok.float(), ref_k.float(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(ov.float(), ref_v.float(), atol=0.0, rtol=0.0)
