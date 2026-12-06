"""Tests for SM121 L2 window budget and ring-indexed GDN prefill hooks."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.sequence import gdn_prefill
from b12x.sequence._shared.delta_prefill import _cute_kernels
from b12x.sequence._shared.delta_prefill.workspace import (
    CHUNK_TOKENS,
    WINDOW_BYTES_BUDGET,
    default_window_tiles,
)
from b12x.sequence.gdn_prefill._tuning import TUNING, GdnPrefillQuery
from b12x.testing.delta_prefill_cases import PrefillCase, make_inputs

from tests.experimental.b12x.conftest import require_b12x


def test_sm121_window_budget_is_bounded_and_preserves_sm120():
    query = GdnPrefillQuery(
        key_heads=16,
        value_heads=32,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        intermediate_dtype="bfloat16",
        qk_l2norm=True,
        checkpoint_export=True,
        max_tokens=8192,
        max_seqs=16,
        max_state_slots=64,
        null_state_index=0,
    )
    sm120 = DeviceIdentity("nvidia", (12, 0), 148, "synthetic SM120")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "synthetic SM121")

    cfg_120 = TUNING.default_config(query, sm120)
    cfg_121 = TUNING.default_config(query, sm121)

    expected_sm120 = default_window_tiles(
        query.heads,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=WINDOW_BYTES_BUDGET,
    )
    expected_sm121 = default_window_tiles(
        query.heads, query.max_tokens, query.max_seqs, window_bytes_budget=9 << 20
    )
    assert cfg_120.window_tiles == expected_sm120
    assert cfg_121.window_tiles == expected_sm121
    assert cfg_121.window_tiles < cfg_120.window_tiles


def test_ring_qkv_rejects_kda_and_run_prefill_validates_out_events():
    kda_binding = SimpleNamespace(
        _state=SimpleNamespace(caps=SimpleNamespace(is_gdn=False), max_windows=2),
        output=SimpleNamespace(device=torch.device("cpu")),
    )
    with pytest.raises(ValueError, match="ring_qkv is only supported for GDN prefill"):
        _cute_kernels._compile_prepare(kda_binding, ring_qkv=True)
    with pytest.raises(ValueError, match="ring_qkv is only supported for GDN prefill"):
        _cute_kernels._compile_recurrence(kda_binding, ring_qkv=True)

    resources = SimpleNamespace(events=[None] * 5, out_events=[None])
    with pytest.raises(ValueError, match="output event capacity is insufficient"):
        _cute_kernels.run_prefill(
            kda_binding,
            programs=(None, None, None),
            resources=resources,
            lower_bound=-1e9,
            scale=1.0,
            eps=1e-6,
            on_window_output=lambda _b, _w: None,
        )


def test_ring_qkv_and_ring_out_match_linear_prefill_bit_exact():
    device = require_b12x()

    torch.manual_seed(7)
    # Ragged multi-sequence lengths with partial tails (<16 tokens) and >=3
    # windows on both SM120 (36 MiB budget -> 83 tiles/window) and SM121.
    case = PrefillCase(
        recipe="gdn",
        lengths=(907, 1341, 525, 419),
        key_heads=16,
        value_heads=32,
    )
    values = make_inputs(case, device=device)
    args = dict(values)
    args["a"], args["b"] = args.pop("raw_g"), args.pop("raw_beta")

    tokens = int(args["q"].shape[0])
    key_heads = int(args["q"].shape[1])
    value_heads = int(args["v"].shape[1])
    head_dim = int(args["q"].shape[2])

    caps = gdn_prefill.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=int(args["cu_seqlens"].numel() - 1),
        max_state_slots=int(args["recurrent_state"].shape[0]),
        key_heads=key_heads,
        value_heads=value_heads,
        head_dim=head_dim,
        model_dtype=torch.bfloat16,
        state_dtype=args["recurrent_state"].dtype,
        intermediate_dtype=torch.bfloat16,
        qk_l2norm=True,
        checkpoint_export=True,
        null_state_index=0,
    )

    state_lin = args["recurrent_state"].clone()
    out_lin = torch.empty_like(args["output"])
    lin_args = dict(args, recurrent_state=state_lin, output=out_lin)

    plan = gdn_prefill.plan(
        caps, invocation=gdn_prefill.invocation_from_tensors(**lin_args)
    )
    saved = {}

    def prepare(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = state.bind(scratch=scratch, **lin_args)
        saved["binding"] = binding
        saved["scratch"] = scratch
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((plan.request(name="linear", prepare_call=prepare),))
        state = plan.prepared.state
        assert state.layout.max_windows >= 3
        state.run(saved["binding"])
        torch.cuda.synchronize(device)

        window_tiles = int(state.layout.window_tiles)
        ring_tokens = 2 * window_tiles * CHUNK_TOKENS
        q_ring = torch.empty(
            (ring_tokens, key_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        k_ring = torch.empty(
            (ring_tokens, key_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        v_ring = torch.empty(
            (ring_tokens, value_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        out_ring = torch.empty(
            (ring_tokens, value_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        out_reconstructed = torch.zeros_like(out_lin)
        state_ring = args["recurrent_state"].clone()

        binding_ring = replace(
            saved["binding"],
            q=q_ring,
            k=k_ring,
            v=v_ring,
            output=out_ring,
            recurrent_state=state_ring,
        )
        _cute_kernels.prewarm_binding(binding_ring, ring_qkv=True, ring_out=True)
        prologue, prepare_ring, recurrence_ring = _cute_kernels.compile_binding(
            binding_ring, ring_qkv=True, ring_out=True
        )

        cu = args["cu_seqlens"]
        chunk_offsets = torch.arange(CHUNK_TOKENS, device=device, dtype=torch.int64)

        def _window_token_map(b, window: int):
            t0 = window * window_tiles
            t1 = min(t0 + window_tiles, int(b.pos_seq.numel()))
            tile_count = t1 - t0
            ring_base = (window & 1) * window_tiles
            seqs = b.pos_seq[t0:t1].to(torch.int64)
            locals_ = b.pos_local[t0:t1].to(torch.int64)
            valid_tile = seqs >= 0
            safe_seqs = seqs.clamp_min(0)
            seq_start = cu[safe_seqs].to(torch.int64)
            seq_end = cu[safe_seqs + 1].to(torch.int64)
            src_tok = (
                seq_start[:, None]
                + locals_[:, None] * CHUNK_TOKENS
                + chunk_offsets[None, :]
            )
            dst_tok = (
                ring_base + torch.arange(tile_count, device=device, dtype=torch.int64)
            )[:, None] * CHUNK_TOKENS + chunk_offsets[None, :]
            valid = valid_tile[:, None] & (src_tok < seq_end[:, None])
            return src_tok[valid], dst_tok[valid]

        def on_window_prepare(b, window: int) -> None:
            src_idx, dst_idx = _window_token_map(b, window)
            if src_idx.numel() > 0:
                q_ring[dst_idx] = args["q"][src_idx]
                k_ring[dst_idx] = args["k"][src_idx]
                v_ring[dst_idx] = args["v"][src_idx]

        def on_window_output(b, window: int) -> None:
            src_idx, dst_idx = _window_token_map(b, window)
            if src_idx.numel() > 0:
                out_reconstructed[src_idx] = out_ring[dst_idx]

        resources = _cute_kernels._side_resources(device, state.layout.max_windows)
        _cute_kernels.run_prefill(
            binding_ring,
            programs=(prologue, prepare_ring, recurrence_ring),
            resources=resources,
            lower_bound=-1e9,
            scale=1.0 / math.sqrt(head_dim),
            eps=1e-6,
            on_window_prepare=on_window_prepare,
            on_window_output=on_window_output,
        )
        torch.cuda.synchronize(device)

    torch.testing.assert_close(out_reconstructed, out_lin, atol=0.0, rtol=0.0)
    torch.testing.assert_close(state_ring, state_lin, atol=0.0, rtol=0.0)
