"""Thin torch/runtime dispatch helpers for ``b12x.decode`` (zero global mutable state)."""

from __future__ import annotations

import functools

import torch

from b12x.preparation.types import Plan, require_prepared

from ._preparation import PreparedDecodeState
from ._tile_ar import (
    LAMPORT_NUM_BANKS,
    commit_decode_channel_eager_slots,
    encode_slot_mode,
    peek_decode_channel_sentinel_params,
    resolve_tile_ar_transport,
    tile_ar_bank_geometry,
)
from ._trellismx_layer import init_trellismx_decode_scratch
from ._w4a8_layer import configure_l2_persistence, init_w4a8_decode_scratch


@functools.lru_cache(maxsize=128)
def _cached_tile_ar_geometry(
    world_size: int,
    max_tokens: int,
    hidden_size: int,
    shard_packs: int,
    wire_mode: str,
    config_transport: str,
    kind: str = "attn",
) -> tuple[str, int, int, int]:
    """Pure functional cache for static tile-AR transport & Lamport bank geometry."""
    transport, _ = resolve_tile_ar_transport(
        max_tokens,
        world_size,
        wire_mode=wire_mode,
        transport_override=(None if config_transport == "bypass" else config_transport),
        kind=kind,
    )
    num_banks, bank_stride, ag_off = tile_ar_bank_geometry(
        max_tokens,
        hidden_size,
        shard_packs,
        two_shot=(transport == "rsag"),
    )
    return transport, num_banks, bank_stride, ag_off


def _peek_sentinel_params(
    channel,
    *,
    capturing: bool | None = None,
    slot_offset: int = 0,
) -> tuple[int, int, int, int, bool, int]:
    """Read channel sentinel params without mutating ``state.eager_slot``."""
    return peek_decode_channel_sentinel_params(
        channel, capturing=capturing, slot_offset=slot_offset
    )


def _resolve_channel_ipc_kwargs(
    state: PreparedDecodeState,
    channel,
    *,
    dual_ar: bool,
    capturing: bool | None = None,
    slot_offset: int = 0,
) -> tuple[dict[str, int], bool]:
    """Resolve live Lamport sentinel & bank geometry kwargs for one persistent launch.

    Pure read-only resolver (does not advance ``state.eager_slot``). Returns
    ``(ipc_kwargs, device_slot_selection)`` and validates bank separation so
    eager dual-AR launches and multi-bank PDL launches never silently alias buffers.
    """
    peer_tbl, sig_tbl, shard_packs, region_packs, dev_slot, slot_bias = (
        _peek_sentinel_params(channel, capturing=capturing, slot_offset=slot_offset)
    )
    ar_kind = "mlp" if state.query.backend == "w4a8_ffn" else "attn"
    _, num_banks, bank_stride, ag_off = _cached_tile_ar_geometry(
        state.query.world_size,
        state.query.max_tokens,
        state.query.hidden_size,
        shard_packs,
        state.query.wire_mode,
        state.config.transport,
        ar_kind,
    )
    compiled_num_banks = int(state.runner.kernel.num_banks)
    if state.post_runner is not None:
        post_num_banks = int(state.post_runner.kernel.num_banks)
        if post_num_banks != compiled_num_banks:
            raise ValueError(
                f"compiled TrellisMX pre/post num_banks mismatch: {compiled_num_banks} vs {post_num_banks}"
            )
    if bank_stride > 0 and compiled_num_banks != num_banks:
        raise ValueError(
            f"compiled decode plan num_banks={compiled_num_banks} does not match "
            f"runtime PCIe Lamport channel num_banks={num_banks} (shard_packs={shard_packs})"
        )
    if (not dev_slot) and dual_ar and (bank_stride == 0 or compiled_num_banks < 2):
        raise ValueError(
            "eager single-launch dual-AR W4A8 decode requires multi-bank PCIe Lamport "
            "capacity (num_banks >= 2 and bank_stride_packs > 0) to prevent Attn-AR / MLP-AR "
            "buffer aliasing; allocate a larger PCIeOneshotAllReduce buffer or capture inside a CUDA graph"
        )
    if state.config.use_pdl and (
        compiled_num_banks < LAMPORT_NUM_BANKS
        or (num_banks < LAMPORT_NUM_BANKS and bank_stride == 0)
    ):
        raise ValueError(
            f"PDL-enabled decode expects {LAMPORT_NUM_BANKS}-bank PCIe Lamport separation "
            f"(got compiled num_banks={compiled_num_banks}, channel num_banks={num_banks}, "
            f"shard_packs={shard_packs}); enlarge the PCIeOneshotAllReduce buffer or disable use_pdl "
            f"via DecodeLayerConfig(transport={state.config.transport!r}, use_pdl=False)"
        )
    ipc_kwargs = {
        "peer_table_address": peer_tbl,
        "signal_table_address": sig_tbl,
        "shard_packs": shard_packs,
        "region_packs": region_packs,
        "bank_stride_packs": bank_stride,
        "ag_off_packs": ag_off,
        "slot_mode": encode_slot_mode(dev_slot, slot_bias),
    }
    return ipc_kwargs, dev_slot


def _merge_validated_ipc_kwargs(
    target: dict[str, object],
    ipc_kwargs: dict[str, int],
    *,
    label: str,
) -> dict[str, object]:
    """Reject caller-supplied IPC kwargs that conflict with validated channel parameters."""
    merged = dict(target)
    for key, value in ipc_kwargs.items():
        if key in merged and merged[key] != value:
            raise ValueError(
                f"{label} received caller IPC override {key}={merged[key]!r} "
                f"conflicting with validated channel value {value!r}"
            )
        merged[key] = value
    return merged


def _channel_is_capturing(channel) -> bool:
    """Query stream capture state once per host dispatch."""
    from b12x.comm.pcie.pcie_oneshot import _is_current_stream_capturing

    return bool(_is_current_stream_capturing(channel.device))


def run_w4a8_decode_layer(
    plan: Plan,
    *,
    scratch: torch.Tensor,
    resid_in: torch.Tensor,
    channel=None,
    **kwargs,
) -> None:
    """Execute a prepared ``Plan`` for ``W4A8DecodeLayerKernel`` or ``W4A8DecodeFfnKernel``."""
    state: PreparedDecodeState = require_prepared(plan, "moe.decode")
    if state.query.backend not in ("w4a8", "w4a8_ffn"):
        raise ValueError(
            f"run_w4a8_decode_layer requires backend 'w4a8' or 'w4a8_ffn', got {state.query.backend!r}"
        )
    use_channel = channel is not None and state.query.world_size > 1
    is_capturing = _channel_is_capturing(channel) if use_channel else False
    if use_channel:
        dual_ar = state.query.backend == "w4a8"
        ipc_kwargs, _ = _resolve_channel_ipc_kwargs(
            state, channel, dual_ar=dual_ar, capturing=is_capturing, slot_offset=0
        )
        kwargs = _merge_validated_ipc_kwargs(
            kwargs, ipc_kwargs, label="run_w4a8_decode_layer"
        )
    state.runner(resid_in=resid_in, scratch=scratch, **kwargs)
    if use_channel and int(resid_in.shape[0]) > 0:
        commit_decode_channel_eager_slots(channel, capturing=is_capturing, count=1)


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
    use_channel = channel is not None and state.query.world_size > 1
    is_capturing = _channel_is_capturing(channel) if use_channel else False
    if use_channel:
        pre_ipc, dev_slot = _resolve_channel_ipc_kwargs(
            state, channel, dual_ar=False, capturing=is_capturing, slot_offset=0
        )
        # In eager mode (device_slot_selection=False), Stage 1 (Attn-AR) and Stage 3 (MLP-AR)
        # each consume one Lamport epoch/slot, so peek Stage 3 at slot_offset=1 without
        # mutating state.eager_slot until each stage actually launches.
        if dev_slot:
            post_ipc = pre_ipc
        else:
            post_ipc, _ = _resolve_channel_ipc_kwargs(
                state, channel, dual_ar=False, capturing=is_capturing, slot_offset=1
            )
        eff_pre_kwargs = _merge_validated_ipc_kwargs(
            pre_kwargs, pre_ipc, label="run_trellismx_decode_layer(pre)"
        )
        eff_post_kwargs = _merge_validated_ipc_kwargs(
            post_kwargs, post_ipc, label="run_trellismx_decode_layer(post)"
        )
    else:
        eff_pre_kwargs = pre_kwargs
        eff_post_kwargs = post_kwargs
    if m > state.runner.kernel.max_tokens or m > state.post_runner.kernel.max_tokens:
        max_cap = min(
            state.runner.kernel.max_tokens, state.post_runner.kernel.max_tokens
        )
        raise ValueError(
            f"TrellisMX decode rows {m} exceeds compiled max_tokens {max_cap}"
        )
    scratch_bytes = scratch.numel() * scratch.element_size()
    req_bytes = max(
        state.runner.layout.total_bytes, state.post_runner.layout.total_bytes
    )
    if m > 0 and scratch_bytes < req_bytes:
        raise ValueError(
            f"TrellisMX decode scratch buffer too small: {scratch_bytes} B < "
            f"required {req_bytes} B"
        )
    views = p8_moe.scratch_views(m, p8_scratch, config=p8_config)
    should_commit = use_channel and m > 0

    # Stage 1 (PDL): WO + Attn-AR + Post-Attn mHC + Router + Shared FC1 + P8 Input Boundary.
    topk_weights, topk_ids = state.runner(
        resid_in=resid_in,
        gate_up_suh=views["gate_up_suh"],
        p8_packed_a=views["packed_a"],
        p8_scale_flat=views["scale_flat"],
        scratch=scratch,
        **eff_pre_kwargs,
    )
    if should_commit:
        commit_decode_channel_eager_slots(channel, capturing=is_capturing, count=1)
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
        **eff_post_kwargs,
    )
    if should_commit:
        commit_decode_channel_eager_slots(channel, capturing=is_capturing, count=1)


__all__ = [
    "configure_l2_persistence",
    "init_trellismx_decode_scratch",
    "init_w4a8_decode_scratch",
    "run_trellismx_decode_layer",
    "run_w4a8_decode_layer",
]
