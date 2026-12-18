"""Sequential FP32 oracle and chunk-algebra mirror for Gated DeltaProduct (GDP) prefill.

The sequential recurrence ``recurrent_gdp`` matches Mistral's ``gdp.py`` and
``gdp_log_decay.py`` with K = 128, V = 64, equal query/key/value head counts,
H Householder updates per token, FP32 log-decay, and strictly FP32 beta.
``chunk_mirror`` mirrors the 16-token WY chunk algebra used by the SM120
CuTe-DSL prefill kernels for standalone algebraic verification.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .._shared.kda_math import l2_normalize

KEY_HEAD_DIM = 128
VALUE_HEAD_DIM = 64
CHUNK_TOKENS = 16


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


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _is_null_slot(slot: int, null_state_index: int | None) -> bool:
    return slot < 0 or (null_state_index is not None and slot == null_state_index)


def _scalar_int(value: torch.Tensor | int) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("device scalar tensor must contain exactly one element")
        return int(value.item())
    return int(value)


def _validate_checkpoint_offset(checkpoint_offset: int, seq_len: int) -> int:
    if isinstance(checkpoint_offset, bool) or not isinstance(checkpoint_offset, int):
        raise TypeError("checkpoint_offset must be an integer")
    offset = int(checkpoint_offset)
    if offset < 0 or offset > seq_len:
        raise ValueError(
            f"checkpoint_offset ({offset}) must satisfy 0 <= checkpoint_offset <= seq_len ({seq_len})"
        )
    if offset > 0 and offset % CHUNK_TOKENS != 0:
        raise ValueError(
            f"checkpoint_offset ({offset}) is not a multiple of {CHUNK_TOKENS}"
        )
    return offset


def recurrent_gdp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    *,
    initial_state: torch.Tensor,
    checkpoint_offset: int = 0,
    scale: float | None = None,
    eps: float = 1e-6,
    qk_l2norm: bool = True,
    fused_gate: bool = True,
    decay_lower_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Single-sequence token-serial FP32 GDP oracle.

    Returns ``(output [T, heads, 64] bf16, final_state [heads, 64, 128] fp32, checkpoint)``.
    A ``checkpoint_offset`` of ``0`` disables checkpoint export (negatives are
    rejected; note this differs from sibling ``gdn_prefill``/``kda_prefill``
    references, which use ``-1`` for disabled and ``0`` to clone initial state);
    positive offsets must be chunk-aligned multiples of ``CHUNK_TOKENS`` within
    ``[1, T]``.
    """
    scale_val = KEY_HEAD_DIM**-0.5 if scale is None else float(scale)
    num_tokens, heads, _ = q.shape
    cp_offset = _validate_checkpoint_offset(checkpoint_offset, num_tokens)
    num_householder = k.shape[2]
    state = initial_state.float().clone()
    output = torch.empty(
        (num_tokens, heads, VALUE_HEAD_DIM), dtype=q.dtype, device=q.device
    )
    checkpoint: torch.Tensor | None = None
    if num_tokens == 0:
        return output, state, checkpoint

    if fused_gate:
        if A_log is None or dt_bias is None:
            raise ValueError("fused_gate=True requires A_log and dt_bias")
        log_decay = gdp_log_decay(
            a, A_log, dt_bias, decay_lower_bound=decay_lower_bound
        )
        beta = gdp_beta(b)
    else:
        log_decay = a.float()
        if decay_lower_bound is not None:
            log_decay = log_decay.clamp_min(float(decay_lower_bound))
        beta = b.float()

    alpha = torch.exp(log_decay)
    q_norm = (l2_normalize(q, eps) if qk_l2norm else q.float()) * scale_val
    k_norm = l2_normalize(k, eps) if qk_l2norm else k.float()
    v_f32 = v.float()

    for t in range(num_tokens):
        state = state * alpha[t, :, None, None]
        for h in range(num_householder):
            k_th = k_norm[t, :, h, :]
            v_th = v_f32[t, :, h, :]
            beta_th = beta[t, :, h]
            pred = torch.einsum("hvk,hk->hv", state, k_th)
            delta = (v_th - pred) * beta_th[:, None]
            state = state + delta[:, :, None] * k_th[:, None, :]
        output[t] = torch.einsum("hvk,hk->hv", state, q_norm[t]).to(q.dtype)
        if cp_offset > 0 and t + 1 == cp_offset:
            checkpoint = state.clone()
    return output, state, checkpoint


def chunk_mirror(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    *,
    initial_state: torch.Tensor,
    checkpoint_offset: int = 0,
    scale: float | None = None,
    eps: float = 1e-6,
    qk_l2norm: bool = True,
    fused_gate: bool = True,
    decay_lower_bound: float | None = None,
    bf16_mma: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """16-token WY chunk-algebra mirror for GDP prefill.

    Uses the same ``checkpoint_offset`` contract as :func:`recurrent_gdp`
    (``0`` disables export; negatives are rejected).
    """
    scale_val = KEY_HEAD_DIM**-0.5 if scale is None else float(scale)
    num_tokens, heads, _ = q.shape
    cp_offset = _validate_checkpoint_offset(checkpoint_offset, num_tokens)
    H = k.shape[2]
    M = CHUNK_TOKENS * H
    state = initial_state.float().clone()
    output = torch.empty(
        (num_tokens, heads, VALUE_HEAD_DIM), dtype=q.dtype, device=q.device
    )
    checkpoint: torch.Tensor | None = None
    if num_tokens == 0:
        return output, state, checkpoint

    if fused_gate:
        if A_log is None or dt_bias is None:
            raise ValueError("fused_gate=True requires A_log and dt_bias")
        log_decay_all = gdp_log_decay(
            a, A_log, dt_bias, decay_lower_bound=decay_lower_bound
        )
        beta_all = gdp_beta(b)
    else:
        log_decay_all = a.float()
        if decay_lower_bound is not None:
            log_decay_all = log_decay_all.clamp_min(float(decay_lower_bound))
        beta_all = b.float()

    q_all = (l2_normalize(q, eps) if qk_l2norm else q.float()) * scale_val
    k_all = l2_normalize(k, eps) if qk_l2norm else k.float()
    v_all = v.float()

    eye_m = torch.eye(M, dtype=torch.float32, device=q.device)
    sub_idx = torch.arange(M, device=q.device)
    sub_tok = sub_idx // H

    for start in range(0, num_tokens, CHUNK_TOKENS):
        end = min(start + CHUNK_TOKENS, num_tokens)
        rows = end - start

        q_hat = torch.zeros((heads, CHUNK_TOKENS, KEY_HEAD_DIM), device=q.device)
        q_hat[:, :rows] = q_all[start:end].transpose(0, 1)
        k_hat = torch.zeros((heads, M, KEY_HEAD_DIM), device=q.device)
        k_hat[:, : rows * H] = (
            k_all[start:end].transpose(0, 1).reshape(heads, rows * H, KEY_HEAD_DIM)
        )
        v_chunk = torch.zeros((heads, M, VALUE_HEAD_DIM), device=q.device)
        v_chunk[:, : rows * H] = (
            v_all[start:end].transpose(0, 1).reshape(heads, rows * H, VALUE_HEAD_DIM)
        )
        g_chunk = torch.zeros((heads, CHUNK_TOKENS), device=q.device)
        g_chunk[:, :rows] = log_decay_all[start:end].transpose(0, 1)
        beta_chunk = torch.zeros((heads, M), device=q.device)
        beta_chunk[:, : rows * H] = (
            beta_all[start:end].transpose(0, 1).reshape(heads, rows * H)
        )

        # Prefix and suffix cumulative decays.
        prefix = torch.cumsum(g_chunk, dim=-1)
        suffix = torch.zeros_like(g_chunk)
        running = torch.zeros(heads, device=q.device)
        for t in range(CHUNK_TOKENS - 1, -1, -1):
            suffix[:, t] = running
            running = running + g_chunk[:, t]
        lam = torch.exp(prefix)
        lam_r = torch.exp(suffix)
        lambda_c = lam[:, -1]

        # Pairwise token decay gamma[h, t_i, t_j] = exp(sum_{t_j < tau <= t_i} g[tau]).
        gamma_tok = torch.ones((heads, CHUNK_TOKENS, CHUNK_TOKENS), device=q.device)
        for tj in range(CHUNK_TOKENS):
            acc = torch.zeros(heads, device=q.device)
            for ti in range(tj + 1, CHUNK_TOKENS):
                acc = acc + g_chunk[:, ti]
                gamma_tok[:, ti, tj] = torch.exp(acc)

        q_op = _bf16(q_hat) if bf16_mma else q_hat
        k_op = _bf16(k_hat) if bf16_mma else k_hat

        kk = k_op @ k_op.transpose(-1, -2)
        gamma_sub = gamma_tok[:, sub_tok[:, None], sub_tok[None, :]]
        L = torch.tril(beta_chunk[:, :, None] * kk * gamma_sub, diagonal=-1)
        inv = torch.linalg.solve_triangular(
            eye_m + L, eye_m.expand(heads, M, M), upper=False, unitriangular=True
        )
        inv_op = _bf16(inv) if bf16_mma else inv

        qk = q_op @ k_op.transpose(-1, -2)
        tok_idx = torch.arange(CHUNK_TOKENS, device=q.device)
        causal_qk = sub_tok[None, :] <= tok_idx[:, None]
        gamma_qk = gamma_tok[:, tok_idx[:, None], sub_tok[None, :]]
        mqk = torch.where(causal_qk[None, :, :], qk * gamma_qk, torch.zeros_like(qk))
        mqk_op = _bf16(mqk) if bf16_mma else mqk

        shadow = _bf16(state) if bf16_mma else state
        lam_sub = lam[:, sub_tok]
        lam_r_sub = lam_r[:, sub_tok]

        # Phase A
        pred = (k_op @ shadow.transpose(-1, -2)) * lam_sub[:, :, None]
        v_prime = (v_chunk - pred) * beta_chunk[:, :, None]
        v_prime_op = _bf16(v_prime) if bf16_mma else v_prime

        # Phase B
        u = inv_op @ v_prime_op
        u_op = _bf16(u) if bf16_mma else u

        # Phase C
        out_tile = (q_op @ shadow.transpose(-1, -2)) * lam[:, :, None] + mqk_op @ u_op
        output[start:end] = out_tile[:, :rows, :].transpose(0, 1).to(q.dtype)

        # Phase D
        u_r = u * lam_r_sub[:, :, None]
        u_r_op = _bf16(u_r) if bf16_mma else u_r
        state = state * lambda_c[:, None, None] + u_r_op.transpose(-1, -2) @ k_op

        if cp_offset > 0 and end == cp_offset:
            checkpoint = state.clone()

    return output, state, checkpoint


def prefill_gdp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    recurrent_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    num_seqs: torch.Tensor | int,
    num_tokens: torch.Tensor | int,
    *,
    final_state_indices: torch.Tensor | None = None,
    checkpoint_state_indices: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    scale: float | None = None,
    eps: float = 1e-6,
    qk_l2norm: bool = True,
    fused_gate: bool = True,
    decay_lower_bound: float | None = None,
    null_state_index: int | None = None,
) -> torch.Tensor:
    """Apply the sequential FP32 GDP oracle across packed varlen sequences."""
    scale_val = KEY_HEAD_DIM**-0.5 if scale is None else float(scale)
    if not math.isfinite(scale_val) or scale_val <= 0.0:
        raise ValueError("scale must be finite and positive")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")
    if final_state_indices is None:
        final_state_indices = initial_state_indices
    if output is None:
        output = torch.zeros(
            (q.shape[0], q.shape[1], VALUE_HEAD_DIM), dtype=q.dtype, device=q.device
        )
    live_seqs = max(0, min(_scalar_int(num_seqs), int(cu_seqlens.numel()) - 1))
    live_tokens = max(0, min(_scalar_int(num_tokens), int(q.shape[0])))
    del live_tokens

    for seq in range(live_seqs):
        start = int(cu_seqlens[seq].item())
        end = int(cu_seqlens[seq + 1].item())
        init_slot = int(initial_state_indices[seq].item())
        final_slot = int(final_state_indices[seq].item())
        cp_slot = (
            -1
            if checkpoint_state_indices is None
            else int(checkpoint_state_indices[seq].item())
        )
        cp_off = (
            0 if checkpoint_offsets is None else int(checkpoint_offsets[seq].item())
        )
        init_state = (
            torch.zeros_like(recurrent_state[0])
            if _is_null_slot(init_slot, null_state_index)
            else recurrent_state[init_slot]
        )
        out_seq, final_state, saved_cp = recurrent_gdp(
            q[start:end],
            k[start:end],
            v[start:end],
            a[start:end],
            b[start:end],
            A_log,
            dt_bias,
            initial_state=init_state,
            checkpoint_offset=cp_off,
            scale=scale_val,
            eps=eps,
            qk_l2norm=qk_l2norm,
            fused_gate=fused_gate,
            decay_lower_bound=decay_lower_bound,
        )
        if end > start:
            output[start:end] = out_seq
        if saved_cp is not None and not _is_null_slot(cp_slot, null_state_index):
            recurrent_state[cp_slot].copy_(saved_cp)
        if not _is_null_slot(final_slot, null_state_index):
            recurrent_state[final_slot].copy_(final_state)
    return output


__all__ = [
    "CHUNK_TOKENS",
    "KEY_HEAD_DIM",
    "VALUE_HEAD_DIM",
    "chunk_mirror",
    "gdp_beta",
    "gdp_log_decay",
    "prefill_gdp",
    "recurrent_gdp",
]
