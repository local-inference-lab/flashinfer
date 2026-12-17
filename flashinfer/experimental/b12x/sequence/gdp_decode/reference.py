"""Token-serial FP32 reference implementations for Gated DeltaProduct (GDP) decode.

The reference follows Mistral's GDP recurrence with K = 128, V = 64, equal
query/key/value head counts, H Householder updates per token, FP32 log-decay,
and strictly FP32 post-sigmoid beta. State tensors use ``[slot, head, 64, 128]``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .._shared.kda_math import l2_normalize

KEY_HEAD_DIM = 128
VALUE_HEAD_DIM = 64


def gdp_log_decay(
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    decay_lower_bound: float | None = None,
) -> torch.Tensor:
    """Compute per-token per-head FP32 log-decay ``-exp(A_log) * softplus(a + dt_bias)``."""
    x = a.float() + dt_bias.float()
    softplus = F.softplus(x, beta=1.0, threshold=20.0)
    log_decay = -torch.exp(A_log.float()) * softplus
    if decay_lower_bound is not None:
        log_decay = log_decay.clamp_min(float(decay_lower_bound))
    return log_decay


def gdp_beta(b: torch.Tensor) -> torch.Tensor:
    """Compute strictly FP32 update gates ``sigmoid(b)`` without BF16 rounding."""
    return torch.sigmoid(b.float())


def _is_null_slot(slot: int, null_state_index: int | None) -> bool:
    return slot < 0 or (null_state_index is not None and slot == null_state_index)


def _scalar_int(value: torch.Tensor | int) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("device scalar tensor must contain exactly one element")
        return int(value.item())
    return int(value)


def gdp_decode_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_seqs: torch.Tensor | int,
    num_tokens: torch.Tensor | int,
    *,
    final_state_indices: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    scale: float | None = None,
    eps: float = 1e-6,
    qk_l2norm: bool = True,
    fused_gate: bool = True,
    decay_lower_bound: float | None = None,
    null_state_index: int | None = None,
    disable_state_update: bool = False,
) -> torch.Tensor:
    """Apply exact token-serial FP32 GDP recurrence over packed decode or verify windows.

    Args:
        q: ``[T, heads, 128]`` BF16 queries.
        k: ``[T, heads, H, 128]`` BF16 keys.
        v: ``[T, heads, H, 64]`` BF16 values.
        a: ``[T, heads]`` decay logits (when ``fused_gate=True``) or FP32 log-decays
            (when ``fused_gate=False``).
        b: ``[T, heads, H]`` beta logits (when ``fused_gate=True``) or FP32 post-sigmoid
            update gates (when ``fused_gate=False``).
        A_log: ``[heads]`` log-decay rate parameter when ``fused_gate=True``.
        dt_bias: ``[heads]`` decay bias parameter when ``fused_gate=True``.
        recurrent_state: ``[slots, heads, 64, 128]`` FP32 state pool, updated in place
            unless ``disable_state_update=True``.
        query_start_loc: ``[S + 1]`` int32 cumulative token offsets.
        state_indices: ``[S]`` source state slot indices; negative entries or
            ``null_state_index`` mark padding requests whose outputs are zeroed and
            whose states are not touched.
        num_seqs: Live request count scalar.
        num_tokens: Live token count scalar.
        final_state_indices: Optional ``[S]`` destination state slots; defaults to
            ``state_indices``.
        output: Optional ``[T, heads, 64]`` BF16 output buffer.
        scale: Query scale; defaults to ``128**-0.5``.
        eps: L2-normalization epsilon; defaults to ``1e-6``.
        qk_l2norm: Whether to apply L2 normalization to ``q`` and ``k``.
        fused_gate: Whether ``a`` and ``b`` are raw logits or precomputed ``(g, beta)``.
        decay_lower_bound: Optional minimum clamp on log-decay.
        null_state_index: Optional nonnegative null-slot sentinel in addition to ``< 0``.
        disable_state_update: When True, leaves ``recurrent_state`` untouched.

    Returns:
        BF16 output tensor of shape ``[T, heads, 64]``.
    """
    scale_val = KEY_HEAD_DIM**-0.5 if scale is None else float(scale)
    if not math.isfinite(scale_val) or scale_val <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale_val}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps}")
    if output is None:
        output = torch.zeros(
            (q.shape[0], q.shape[1], VALUE_HEAD_DIM),
            dtype=q.dtype,
            device=q.device,
        )
    if final_state_indices is None:
        final_state_indices = state_indices

    live_seqs = max(0, min(_scalar_int(num_seqs), int(state_indices.numel())))
    live_tokens = max(0, min(_scalar_int(num_tokens), int(q.shape[0])))
    num_householder = int(k.shape[2])

    if fused_gate:
        if A_log is None or dt_bias is None:
            raise ValueError("fused_gate=True requires A_log and dt_bias")
        log_decay_all = gdp_log_decay(
            a[:live_tokens],
            A_log,
            dt_bias,
            decay_lower_bound=decay_lower_bound,
        )
        beta_all = gdp_beta(b[:live_tokens])
    else:
        log_decay_all = a[:live_tokens].float()
        if decay_lower_bound is not None:
            log_decay_all = log_decay_all.clamp_min(float(decay_lower_bound))
        beta_all = b[:live_tokens].float()

    alpha_all = torch.exp(log_decay_all)
    q_norm = (
        l2_normalize(q[:live_tokens], eps) if qk_l2norm else q[:live_tokens].float()
    ) * scale_val
    k_norm = (
        l2_normalize(k[:live_tokens], eps) if qk_l2norm else k[:live_tokens].float()
    )
    v_f32 = v[:live_tokens].float()

    for req in range(live_seqs):
        start = int(query_start_loc[req].item())
        end = int(query_start_loc[req + 1].item())
        src_slot = int(state_indices[req].item())
        dst_slot = int(final_state_indices[req].item())
        if _is_null_slot(src_slot, null_state_index):
            if end > start:
                output[start:end].zero_()
            continue
        state = recurrent_state[src_slot].float().clone()
        for tok in range(start, end):
            state = state * alpha_all[tok, :, None, None]
            for h in range(num_householder):
                k_th = k_norm[tok, :, h, :]
                v_th = v_f32[tok, :, h, :]
                beta_th = beta_all[tok, :, h]
                pred = torch.einsum("hvk,hk->hv", state, k_th)
                delta = (v_th - pred) * beta_th[:, None]
                state = state + delta[:, :, None] * k_th[:, None, :]
            out_t = torch.einsum("hvk,hk->hv", state, q_norm[tok])
            output[tok] = out_t.to(output.dtype)
        if not disable_state_update and not _is_null_slot(dst_slot, null_state_index):
            recurrent_state[dst_slot].copy_(state)
    return output


def gdp_verify_and_commit_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    accepted_lens: torch.Tensor,
    num_seqs: torch.Tensor | int,
    num_tokens: torch.Tensor | int,
    *,
    final_state_indices: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    scale: float | None = None,
    eps: float = 1e-6,
    qk_l2norm: bool = True,
    fused_gate: bool = True,
    decay_lower_bound: float | None = None,
    null_state_index: int | None = None,
) -> torch.Tensor:
    """Reference for speculative verify followed by partial-acceptance commit.

    Computes outputs for all verified tokens in each request window, then commits
    only the first ``accepted_lens[r]`` token transitions into the destination
    state slot.
    """
    if final_state_indices is None:
        final_state_indices = state_indices
    state_before = recurrent_state.clone()
    out = gdp_decode_reference(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state_before,
        query_start_loc,
        state_indices,
        num_seqs,
        num_tokens,
        final_state_indices=final_state_indices,
        output=output,
        scale=scale,
        eps=eps,
        qk_l2norm=qk_l2norm,
        fused_gate=fused_gate,
        decay_lower_bound=decay_lower_bound,
        null_state_index=null_state_index,
        disable_state_update=True,
    )
    live_seqs = max(0, min(_scalar_int(num_seqs), int(state_indices.numel())))
    for req in range(live_seqs):
        start = int(query_start_loc[req].item())
        end = int(query_start_loc[req + 1].item())
        acc = max(0, min(int(accepted_lens[req].item()), end - start))
        src_slot = int(state_indices[req].item())
        dst_slot = int(final_state_indices[req].item())
        if _is_null_slot(src_slot, null_state_index) or _is_null_slot(
            dst_slot, null_state_index
        ):
            continue
        if acc == 0:
            if dst_slot != src_slot:
                recurrent_state[dst_slot].copy_(recurrent_state[src_slot])
            continue
        sub_qsl = torch.tensor([start, start + acc], dtype=torch.int32, device=q.device)
        sub_src = state_indices[req : req + 1]
        sub_dst = final_state_indices[req : req + 1]
        gdp_decode_reference(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            recurrent_state,
            sub_qsl,
            sub_src,
            1,
            num_tokens,
            final_state_indices=sub_dst,
            scale=scale,
            eps=eps,
            qk_l2norm=qk_l2norm,
            fused_gate=fused_gate,
            decay_lower_bound=decay_lower_bound,
            null_state_index=null_state_index,
            disable_state_update=False,
        )
    return out


__all__ = [
    "KEY_HEAD_DIM",
    "VALUE_HEAD_DIM",
    "gdp_beta",
    "gdp_decode_reference",
    "gdp_log_decay",
    "gdp_verify_and_commit_reference",
]
