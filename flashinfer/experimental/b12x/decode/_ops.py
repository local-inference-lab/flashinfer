"""Thin torch/runtime dispatch helpers for ``b12x.decode`` (zero global mutable state)."""

from __future__ import annotations

import torch

from b12x.preparation.types import Plan, require_prepared

from ._preparation import PreparedDecodeState
from ._tile_ar import (
    decode_channel_sentinel_params,
    resolve_tile_ar_transport,
    tile_ar_bank_geometry,
)
from ._trellismx_layer import init_trellismx_decode_scratch
from ._w4a8_layer import configure_l2_persistence, init_w4a8_decode_scratch


def run_w4a8_decode_layer(
    plan: Plan,
    *,
    scratch: torch.Tensor,
    channel=None,
    **kwargs,
) -> None:
    """Execute a prepared ``Plan`` for ``W4A8DecodeLayerKernel`` or ``W4A8DecodeFfnKernel``."""
    state: PreparedDecodeState = require_prepared(plan, "moe.decode")
    if state.query.backend not in ("w4a8", "w4a8_ffn"):
        raise ValueError(
            f"run_w4a8_decode_layer requires backend 'w4a8' or 'w4a8_ffn', got {state.query.backend!r}"
        )
    if channel is not None and state.query.world_size > 1:
        peer_tbl, sig_tbl, shard_packs, region_packs, _, _ = (
            decode_channel_sentinel_params(channel)
        )
        transport, _ = resolve_tile_ar_transport(
            state.query.max_tokens,
            state.query.world_size,
            wire_mode=state.query.wire_mode,
            transport_override=(
                None
                if state.config.transport in ("auto", "bypass")
                else state.config.transport
            ),
        )
        _, bank_stride, ag_off = tile_ar_bank_geometry(
            state.query.max_tokens,
            state.query.hidden_size,
            shard_packs,
            two_shot=(transport == "rsag"),
        )
        kwargs.setdefault("peer_table_address", peer_tbl)
        kwargs.setdefault("signal_table_address", sig_tbl)
        kwargs.setdefault("shard_packs", shard_packs)
        kwargs.setdefault("region_packs", region_packs)
        kwargs.setdefault("bank_stride_packs", bank_stride)
        kwargs.setdefault("ag_off_packs", ag_off)
    state.runner(scratch=scratch, **kwargs)


def run_trellismx_decode_layer(
    plan: Plan,
    *,
    p8_moe,
    p8_scratch: torch.Tensor,
    scratch: torch.Tensor,
    resid_in: torch.Tensor,
    resid_out: torch.Tensor,
    channel=None,
    p8_config=None,
    pre_kwargs: dict[str, object],
    post_kwargs: dict[str, object],
) -> None:
    """Execute a prepared 3-stage PDL TrellisMX P8 persistent decode layer."""
    state: PreparedDecodeState = require_prepared(plan, "moe.decode")
    if state.query.backend != "trellismx_p8" or state.post_runner is None:
        raise ValueError(
            "run_trellismx_decode_layer requires a prepared 'trellismx_p8' plan"
        )
    m = int(resid_in.shape[0])
    views = p8_moe.scratch_views(m, p8_scratch, config=p8_config)
    ipc_kwargs: dict[str, object] = {}
    if channel is not None and state.query.world_size > 1:
        peer_tbl, sig_tbl, shard_packs, region_packs, _, _ = (
            decode_channel_sentinel_params(channel)
        )
        transport, _ = resolve_tile_ar_transport(
            state.query.max_tokens,
            state.query.world_size,
            wire_mode=state.query.wire_mode,
            transport_override=(
                None
                if state.config.transport in ("auto", "bypass")
                else state.config.transport
            ),
        )
        _, bank_stride, ag_off = tile_ar_bank_geometry(
            state.query.max_tokens,
            state.query.hidden_size,
            shard_packs,
            two_shot=(transport == "rsag"),
        )
        ipc_kwargs = {
            "peer_table_address": peer_tbl,
            "signal_table_address": sig_tbl,
            "shard_packs": shard_packs,
            "region_packs": region_packs,
            "bank_stride_packs": bank_stride,
            "ag_off_packs": ag_off,
        }

    # Stage 1 (PDL): WO + Attn-AR + Post-Attn mHC + Router + Shared FC1 + P8 Input Boundary.
    topk_weights, topk_ids = state.runner(
        resid_in=resid_in,
        gate_up_suh=views["gate_up_suh"],
        p8_packed_a=views["packed_a"],
        p8_scale_flat=views["scale_flat"],
        scratch=scratch,
        **ipc_kwargs,
        **pre_kwargs,
    )
    # Stage 2 (PDL): P8NativeTPMoE routed FC1 + FC2 (prepacked_input=True, mode_flags=6).
    route_output, _ = p8_moe.run_routed_fc1_fc2(
        topk_weights,
        topk_ids,
        scratch=p8_scratch,
        config=p8_config,
        prepacked_input=True,
    )
    # Stage 3 (PDL): P8CoupledTopKSum + outer_h512 + Shared Down + ffn.fn + MLP-AR + Epilogue.
    state.post_runner(
        route_output=route_output,
        down_svh=views["down_svh"],
        resid_out=resid_out,
        scratch=scratch,
        rows=m,
        **ipc_kwargs,
        **post_kwargs,
    )


__all__ = [
    "configure_l2_persistence",
    "init_trellismx_decode_scratch",
    "init_w4a8_decode_scratch",
    "run_trellismx_decode_layer",
    "run_w4a8_decode_layer",
]
