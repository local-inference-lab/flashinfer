"""Hy4.1-flash compressed MLA: FP16 latent KV records and absorbed attention.

Import path (recipe helper, not in the package ``META.entry_points`` yet):
``from b12x.attention.compressed_sparse_mla import hy41``.  Public API:
``hy41_latent_attention``, ``hy41_latent_attention_reference``,
``hy41_mla_reference``, ``pack_hy41_mla_cache_reference``,
``unpack_hy41_mla_cache_reference``, ``hy41_page_nbytes``, ``absorb_query``,
``expand_value``, ``apply_linear_gate`` (plus the geometry constants).

Hy4.1-flash differs from DeepSeek V4.1 in three ways this module encodes:

- The KV cache stores an **unquantized FP16** 576-dim latent per token
  (512-dim ``kv_a_layernorm(kv_pass)`` followed by the 64-dim decoupled RoPE
  key), 1152 bytes per token and no scale region. ``hy41_page_nbytes`` is
  ``page_size * 1152``.
- Each sparse layer has its own head count (32 on the 12 sparse layers, 64 on
  the 30 sliding layers in the published checkpoint) and a 256-dim key/value
  head (192 noPE + 64 RoPE) expanded from the 512-dim latent by the FP16
  ``kv_b_proj``.
- Attention output is scaled elementwise by ``sigmoid(linear_gate(x))`` per
  (head, dim) before ``o_proj``, and the attention carries a learned per-head
  sink.

Sparse attention runs in the absorbed latent space: each query's 192-dim noPE
slice is projected through ``kv_b_proj``'s key half into the 512-dim latent
basis (``absorb_query``), scored against the latent plus the 64-dim RoPE dot,
online-softmax-accumulated over the selected latent rows, and expanded back to
256-dim values through ``kv_b_proj``'s value half (``expand_value``). The
Triton kernel ``hy41_latent_attention_kernel`` implements the per-(row, head
tile) online softmax over a flat cache with explicit per-row selected indices;
cache
paging, top-k selection, ``kv_b_proj`` absorption, the gate, and the output
projection are recipe-side operations.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .._shared.mla.compressed_reference import (
    HY41_NOPE_DIM,
    HY41_RECORD_BYTES,
    HY41_RECORD_DIM,
    HY41_ROPE_DIM,
    hy41_page_nbytes,
    pack_hy41_mla_cache_reference,
    unpack_hy41_mla_cache_reference,
)

KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 192
QK_ROPE_HEAD_DIM = 64
HEAD_DIM = 256  # 192 noPE + 64 RoPE per query/value head
V_HEAD_DIM = 256

__all__ = [
    "HEAD_DIM",
    "HY41_NOPE_DIM",
    "HY41_RECORD_BYTES",
    "HY41_RECORD_DIM",
    "HY41_ROPE_DIM",
    "KV_LORA_RANK",
    "QK_NOPE_HEAD_DIM",
    "QK_ROPE_HEAD_DIM",
    "V_HEAD_DIM",
    "absorb_query",
    "apply_linear_gate",
    "expand_value",
    "hy41_latent_attention",
    "hy41_latent_attention_reference",
    "hy41_mla_reference",
    "hy41_page_nbytes",
    "pack_hy41_mla_cache_reference",
    "unpack_hy41_mla_cache_reference",
]


def _kv_b_proj_parts(
    kv_b_proj: torch.Tensor, heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    expected = heads * (QK_NOPE_HEAD_DIM + V_HEAD_DIM)
    if kv_b_proj.shape != (expected, KV_LORA_RANK):
        raise ValueError(
            f"kv_b_proj must be [{expected}, {KV_LORA_RANK}] for {heads} heads, "
            f"got {tuple(kv_b_proj.shape)}"
        )
    parts = kv_b_proj.float().view(heads, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
    return parts[:, :QK_NOPE_HEAD_DIM, :], parts[:, QK_NOPE_HEAD_DIM:, :]


def absorb_query(q_nope: torch.Tensor, kv_b_proj: torch.Tensor) -> torch.Tensor:
    """Project ``[rows, heads, 192]`` noPE queries into the 512-dim latent basis."""
    if q_nope.ndim != 3 or q_nope.shape[2] != QK_NOPE_HEAD_DIM:
        raise ValueError(f"q_nope must be [rows, heads, {QK_NOPE_HEAD_DIM}]")
    wk, _ = _kv_b_proj_parts(kv_b_proj, int(q_nope.shape[1]))
    return torch.einsum("rhd,hdk->rhk", q_nope.float(), wk)


def expand_value(latent_out: torch.Tensor, kv_b_proj: torch.Tensor) -> torch.Tensor:
    """Expand ``[rows, heads, 512]`` latent accumulation into ``[rows, heads, 256]`` values."""
    if latent_out.ndim != 3 or latent_out.shape[2] != KV_LORA_RANK:
        raise ValueError(f"latent_out must be [rows, heads, {KV_LORA_RANK}]")
    _, wv = _kv_b_proj_parts(kv_b_proj, int(latent_out.shape[1]))
    return torch.einsum("rhk,hvk->rhv", latent_out.float(), wv)


def apply_linear_gate(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Elementwise ``attn * sigmoid(gate)`` per (head, dim); shapes match."""
    if attn_output.shape != gate.shape or attn_output.ndim != 3:
        raise ValueError("attn_output and gate must both be [rows, heads, v_head_dim]")
    return attn_output.float() * torch.sigmoid(gate.float())


@triton.jit
def hy41_latent_attention_kernel(
    Q_ABS,  # float32 [rows, heads, 512]
    Q_ROPE,  # float32 [rows, heads, 64]
    KV_LATENT,  # float16 [slots, 512]
    KV_ROPE,  # float16 [slots, 64]
    INDICES,  # int32 [rows, topk] physical slot ids, -1 padding
    TOPK_STRIDE,  # int32 topk row width
    LENGTHS,  # int32 [rows]
    SINK,  # float32 [heads]
    OUT,  # float32 [rows, heads, 512]
    heads,
    num_slots,
    sm_scale,
    HAS_SINK: tl.constexpr,
    D_KV: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr = 16,
    BLOCK_T: tl.constexpr = 16,
):
    """Online-softmax absorbed attention over selected FP16 latent rows.

    One program handles ``BLOCK_H`` query heads of one row on grid
    ``(rows, cdiv(heads, BLOCK_H))``: each tile of ``BLOCK_T`` selected KV
    records is loaded once and reused across the head tile via ``tl.dot``,
    instead of every head CTA re-fetching the same records.
    """
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h < heads
    d_kv = tl.arange(0, D_KV)
    d_rope = tl.arange(0, D_ROPE)
    q_abs = tl.load(
        Q_ABS + (row * heads + h[:, None]) * D_KV + d_kv[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    q_rope = tl.load(
        Q_ROPE + (row * heads + h[:, None]) * D_ROPE + d_rope[None, :],
        mask=h_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    length = tl.load(LENGTHS + row).to(tl.int32)
    length = tl.minimum(tl.maximum(length, 0), TOPK_STRIDE)
    if HAS_SINK:
        sink = tl.load(SINK + h, mask=h_mask, other=0.0).to(tl.float32)
        m = sink
        l = tl.exp(sink - m)
    else:
        # Loop-carried `m`/`l` must be rank-1 (BLOCK_H,) so their entry type
        # matches the scf.yield type from `tl.max(scores, axis=1)`.
        m = tl.full((BLOCK_H,), -1.0e30, dtype=tl.float32)
        l = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, D_KV), dtype=tl.float32)
    for i0 in range(0, length, BLOCK_T):
        i = i0 + tl.arange(0, BLOCK_T)
        i_mask = i < length
        slot = tl.load(INDICES + row * TOPK_STRIDE + i, mask=i_mask, other=-1).to(
            tl.int64
        )
        slot_valid = i_mask & (slot >= 0) & (slot < num_slots)
        slot_safe = tl.where(slot_valid, slot, 0)
        lat = tl.load(
            KV_LATENT + slot_safe[:, None] * D_KV + d_kv[None, :],
            mask=slot_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        rope = tl.load(
            KV_ROPE + slot_safe[:, None] * D_ROPE + d_rope[None, :],
            mask=slot_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.dot(q_abs, tl.trans(lat), input_precision="ieee")
        scores += tl.dot(q_rope, tl.trans(rope), input_precision="ieee")
        scores = tl.where(slot_valid[None, :], scores * sm_scale, float("-inf"))
        m_new = tl.maximum(m, tl.max(scores, axis=1))
        alpha = tl.exp(m - m_new)
        p = tl.where(slot_valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, lat, input_precision="ieee")
        m = m_new
    out = acc / tl.where(l > 0, l, 1.0)[:, None]
    tl.store(
        OUT + (row * heads + h[:, None]) * D_KV + d_kv[None, :],
        out,
        mask=h_mask[:, None],
    )


def hy41_latent_attention(
    q_abs: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    kv_rope: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    sm_scale: float,
) -> torch.Tensor:
    """Run absorbed Hy4.1 sparse attention; returns FP32 ``[rows, heads, 512]`` latent output.

    ``indices`` are physical slot ids into the flat ``kv_latent``/``kv_rope``
    caches (``page_id * page_size + slot_offset``); ``lengths`` bound each row.
    ``sink`` is the per-head learned sink ``[heads]`` (optional).
    """
    if q_abs.ndim != 3 or q_abs.shape[2] != KV_LORA_RANK:
        raise ValueError(f"q_abs must be [rows, heads, {KV_LORA_RANK}]")
    rows, heads = int(q_abs.shape[0]), int(q_abs.shape[1])
    if tuple(q_rope.shape) != (rows, heads, QK_ROPE_HEAD_DIM):
        raise ValueError(f"q_rope must be [rows, heads, {QK_ROPE_HEAD_DIM}]")
    if (
        kv_latent.ndim != 2
        or kv_latent.shape[1] != KV_LORA_RANK
        or kv_latent.dtype != torch.float16
    ):
        raise ValueError("kv_latent must be float16 [slots, 512]")
    if (
        kv_rope.ndim != 2
        or kv_rope.shape[1] != QK_ROPE_HEAD_DIM
        or kv_rope.dtype != torch.float16
    ):
        raise ValueError("kv_rope must be float16 [slots, 64]")
    if int(kv_latent.shape[0]) != int(kv_rope.shape[0]):
        raise ValueError("kv_latent and kv_rope slot counts must match")
    if indices.ndim != 2 or indices.dtype != torch.int32:
        raise ValueError("indices must be int32 [rows, topk]")
    if int(indices.shape[0]) != rows:
        raise ValueError("indices rows must match q_abs rows")
    if tuple(lengths.shape) != (rows,) or lengths.dtype != torch.int32:
        raise ValueError("lengths must be int32 [rows]")
    if sink is not None and (
        tuple(sink.shape) != (heads,) or sink.dtype != torch.float32
    ):
        raise ValueError("sink must be float32 [heads]")
    out = torch.empty(
        (rows, heads, KV_LORA_RANK), dtype=torch.float32, device=q_abs.device
    )
    if rows and heads:
        block_h = 16
        hy41_latent_attention_kernel[(rows, triton.cdiv(heads, block_h))](
            q_abs.contiguous(),
            q_rope.contiguous(),
            kv_latent.contiguous(),
            kv_rope.contiguous(),
            indices.contiguous(),
            int(indices.shape[1]),
            lengths.contiguous(),
            sink.contiguous() if sink is not None else q_abs,
            out,
            heads,
            int(kv_latent.shape[0]),
            float(sm_scale),
            HAS_SINK=sink is not None,
            D_KV=KV_LORA_RANK,
            D_ROPE=QK_ROPE_HEAD_DIM,
            BLOCK_H=block_h,
            num_warps=8,
        )
    return out


def hy41_latent_attention_reference(
    q_abs: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    kv_rope: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    sm_scale: float,
) -> torch.Tensor:
    """Pure-torch oracle for ``hy41_latent_attention``."""
    rows, heads = int(q_abs.shape[0]), int(q_abs.shape[1])
    out = torch.zeros(
        (rows, heads, KV_LORA_RANK), dtype=torch.float32, device=q_abs.device
    )
    num_slots = int(kv_latent.shape[0])
    topk_width = int(indices.shape[1])
    for row in range(rows):
        limit = max(0, min(int(lengths[row].item()), topk_width))
        slots = [
            int(s) for s in indices[row, :limit].tolist() if 0 <= int(s) < num_slots
        ]
        for head in range(heads):
            if not slots:
                if sink is not None:
                    out[row, head].zero_()
                continue
            idx = torch.tensor(slots, dtype=torch.int64, device=q_abs.device)
            lat = kv_latent[idx].float()
            rope = kv_rope[idx].float()
            scores = (
                q_abs[row, head].float() @ lat.t()
                + q_rope[row, head].float() @ rope.t()
            ) * sm_scale
            if sink is not None:
                allscores = torch.cat((scores, sink[head].float().view(1)), dim=0)
                weights = torch.softmax(allscores, dim=0)[:-1]
            else:
                weights = torch.softmax(scores, dim=0)
            out[row, head] = weights @ lat
    return out


def hy41_mla_reference(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    kv_rope: torch.Tensor,
    kv_b_proj: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    sm_scale: float,
) -> torch.Tensor:
    """Endpoint oracle: absorb ``q_nope``, attend over the latent cache, expand to values."""
    q_abs = absorb_query(q_nope, kv_b_proj)
    latent_out = hy41_latent_attention_reference(
        q_abs, q_rope, kv_latent, kv_rope, indices, lengths, sink, sm_scale=sm_scale
    )
    return expand_value(latent_out, kv_b_proj)
