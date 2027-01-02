"""Hy4.1-flash compressed indexer: kpool-4 gated key pooling and top-2048 group selection.

Hy4.1 pools every four tokens into one 128-dim compressed key before indexer
scoring (``compressed_indexer_compress_ratio = 4``). For each group the
128-dim ``token_key_projection`` outputs pass through a gated pool::

    values = tokens @ value_proj.T                  # [groups, 4, 128]
    gates  = tokens @ gate_proj.T + position_bias   # [groups, 4, 128]
    pooled = sum_4 softmax(gates, dim=4) * values   # [groups, 128]
    k      = RMSNorm(pooled) * key_norm_weight

in FP32, matching the reference ``HYV4FlashKeyCompressor``. Query scoring uses
16 heads x 128 dims::

    score[row, g] = sum_h w[row, h] * relu(q[row, h] · k[g]) * (128 ** -0.5)

with ``w = head_weight_projection(hidden) * (16 ** -0.5) * (128 ** -0.5)``.
Selection recalls ``topk=2048`` tokens as ``511`` complete prior groups of 4
(the query's own group is always included in full) plus the query's own causal
group tokens.

The Triton kernels run on CUDA and under ``TRITON_INTERPRET=1`` for CPU parity;
paging of the pooled keys into the b12x index cache is recipe-side and not yet
wired into the paged indexer. Every selection step is on-device (no host syncs)
so it is CUDA-graph safe.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

INDEX_HEADS = 16
INDEX_HEAD_DIM = 128
INDEX_KPOOL = 4
INDEX_TOPK = 2048
INDEX_GROUP_TOPK = 512

__all__ = [
    "INDEX_GROUP_TOPK",
    "INDEX_HEAD_DIM",
    "INDEX_HEADS",
    "INDEX_KPOOL",
    "INDEX_TOPK",
    "compressed_indexer_scores",
    "gated_pool_keys",
    "gated_pool_keys_reference",
    "scale_head_weights",
    "select_compressed_indices",
]


@triton.jit
def _gated_pool_kernel(
    TOKEN_KEYS,  # float32 [tokens, 128] (token_key_projection + token_key_norm output)
    VALUE_PROJ,  # float32 [128, 128]
    GATE_PROJ,  # float32 [128, 128]
    POSITION_BIAS,  # float32 [kpool, 128]
    NORM_WEIGHT,  # float32 [128] or unused when HAS_NORM=False
    OUT,  # float32 [groups, 128]
    tokens,
    KPOOL: tl.constexpr,
    M_BLOCK: tl.constexpr,
    DIM: tl.constexpr,
    BK: tl.constexpr,
    EPS: tl.constexpr,
    HAS_NORM: tl.constexpr,
):
    """One program per group: gated softmax pooling over ``KPOOL`` tokens, then RMSNorm.

    The projections are tiled ``[M_BLOCK, DIM] @ [DIM, DIM]`` ``tl.dot``s so
    each 128x128 FP32 projection is read once per group (staged in tiles, never
    held live in registers) instead of being reloaded per pooling slot.
    """
    group = tl.program_id(0).to(tl.int64)
    m = tl.arange(0, M_BLOCK)
    d = tl.arange(0, DIM)
    base = group * KPOOL
    t = base + m
    live = (m < KPOOL) & (t < tokens)
    row = tl.where(live, t, tokens - 1)
    values = tl.zeros((M_BLOCK, DIM), dtype=tl.float32)
    gates = tl.zeros((M_BLOCK, DIM), dtype=tl.float32)
    for k0 in tl.static_range(0, DIM, BK):
        kk = k0 + tl.arange(0, BK)
        a = tl.load(
            TOKEN_KEYS + row[:, None] * DIM + kk[None, :],
            mask=live[:, None],
            other=0.0,
        ).to(tl.float32)
        # PROJ[n, k]: loaded transposed as [BK, DIM] for the dot.
        vp = tl.load(VALUE_PROJ + d[None, :] * DIM + kk[:, None]).to(tl.float32)
        gp = tl.load(GATE_PROJ + d[None, :] * DIM + kk[:, None]).to(tl.float32)
        values = tl.dot(a, vp, values, input_precision="ieee")
        gates = tl.dot(a, gp, gates, input_precision="ieee")
    gates = gates + tl.load(
        POSITION_BIAS + m[:, None] * DIM + d[None, :],
        mask=(m < KPOOL)[:, None],
        other=0.0,
    ).to(tl.float32)
    # Softmax over the KPOOL axis per dim; padded rows (m >= KPOOL) are excluded.
    gates = tl.where((m < KPOOL)[:, None], gates, -1.0e30)
    mx = tl.max(gates, axis=0)
    e = tl.exp(gates - mx[None, :])
    e = e / tl.sum(e, axis=0)[None, :]
    pooled = tl.sum(e * values, axis=0)
    if HAS_NORM:
        w = tl.load(NORM_WEIGHT + d).to(tl.float32)
        var = tl.sum(pooled * pooled, axis=0) / DIM
        pooled = pooled * tl.rsqrt(var + EPS) * w
    tl.store(OUT + group * DIM + d, pooled)


def gated_pool_keys(
    token_keys: torch.Tensor,
    value_proj: torch.Tensor,
    gate_proj: torch.Tensor,
    position_bias: torch.Tensor,
    norm_weight: torch.Tensor | None,
    *,
    eps: float = 1e-5,
    kpool: int = INDEX_KPOOL,
) -> torch.Tensor:
    """Pool ``[tokens, 128]`` token keys into ``[ceil(tokens/kpool), 128]`` FP32 group keys.

    Tail tokens beyond ``tokens`` are zero-filled (the reference's incomplete
    group is masked out by selection), matching ``prepare_compression_groups``.
    """
    if type(kpool) is not int or not 1 <= kpool <= 16:
        raise ValueError("kpool must be an integer in [1, 16]")
    if token_keys.ndim != 2 or token_keys.shape[1] != INDEX_HEAD_DIM:
        raise ValueError(f"token_keys must be [tokens, {INDEX_HEAD_DIM}]")
    for name, matrix in (("value_proj", value_proj), ("gate_proj", gate_proj)):
        if tuple(matrix.shape) != (INDEX_HEAD_DIM, INDEX_HEAD_DIM):
            raise ValueError(f"{name} must be [{INDEX_HEAD_DIM}, {INDEX_HEAD_DIM}]")
    if tuple(position_bias.shape) != (kpool, INDEX_HEAD_DIM):
        raise ValueError(f"position_bias must be [{kpool}, {INDEX_HEAD_DIM}]")
    if norm_weight is not None and tuple(norm_weight.shape) != (INDEX_HEAD_DIM,):
        raise ValueError(f"norm_weight must be [{INDEX_HEAD_DIM}]")
    tokens = int(token_keys.shape[0])
    groups = (tokens + kpool - 1) // kpool
    out = torch.zeros(
        (groups, INDEX_HEAD_DIM), dtype=torch.float32, device=token_keys.device
    )
    if groups:
        _gated_pool_kernel[(groups,)](
            token_keys.float().contiguous(),
            value_proj.float().contiguous(),
            gate_proj.float().contiguous(),
            position_bias.float().contiguous(),
            norm_weight.float().contiguous()
            if norm_weight is not None
            else position_bias,
            out,
            tokens,
            KPOOL=kpool,
            M_BLOCK=max(16, triton.next_power_of_2(kpool)),
            DIM=INDEX_HEAD_DIM,
            BK=32,
            EPS=float(eps),
            HAS_NORM=norm_weight is not None,
            num_warps=8,
        )
    return out


def gated_pool_keys_reference(
    token_keys: torch.Tensor,
    value_proj: torch.Tensor,
    gate_proj: torch.Tensor,
    position_bias: torch.Tensor,
    norm_weight: torch.Tensor | None,
    *,
    eps: float = 1e-5,
    kpool: int = INDEX_KPOOL,
) -> torch.Tensor:
    """Pure-torch oracle for :func:`gated_pool_keys`."""
    tokens = int(token_keys.shape[0])
    groups = (tokens + kpool - 1) // kpool
    padded = torch.zeros(
        (groups * kpool, INDEX_HEAD_DIM), dtype=torch.float32, device=token_keys.device
    )
    padded[:tokens] = token_keys.float()
    grouped = padded.view(groups, kpool, INDEX_HEAD_DIM)
    values = grouped @ value_proj.float().t()
    gates = grouped @ gate_proj.float().t() + position_bias.float().unsqueeze(0)
    pooled = (values * gates.softmax(dim=1)).sum(dim=1)
    if norm_weight is not None:
        pooled = (
            pooled
            * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + eps)
            * norm_weight.float()
        )
    return pooled


@triton.jit
def _compressed_scores_kernel(
    Q,  # float32 [rows, 16, 128]
    WEIGHTS,  # float32 [rows, 16] = head_weight_projection * 16**-0.5 * 128**-0.5
    K_GROUPS,  # float32 [groups, 128]
    OUT,  # float32 [rows, groups]
    groups,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_G: tl.constexpr = 64,
):
    """score[row, g] = sum_h weights[row, h] * relu(q[row, h] . k[g]).

    One program scores ``BLOCK_G`` groups for one row, loading the
    ``[HEADS, DIM]`` query and the ``HEADS`` weights once per CTA, on grid
    ``(rows, cdiv(groups, BLOCK_G))`` (gridDim.y stays <= 1024 at 256K).
    """
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64) * BLOCK_G + tl.arange(0, BLOCK_G)
    g_mask = g < groups
    d = tl.arange(0, DIM)
    h = tl.arange(0, HEADS)
    q = tl.load(Q + row * HEADS * DIM + h[:, None] * DIM + d[None, :]).to(tl.float32)
    w = tl.load(WEIGHTS + row * HEADS + h).to(tl.float32)
    k = tl.load(
        K_GROUPS + g[:, None] * DIM + d[None, :], mask=g_mask[:, None], other=0.0
    ).to(tl.float32)
    dots = tl.dot(q, tl.trans(k), input_precision="ieee")
    total = tl.sum(w[:, None] * tl.maximum(dots, 0.0), axis=0)
    tl.store(OUT + row * groups + g, total, mask=g_mask)


def compressed_indexer_scores(
    q: torch.Tensor,
    head_weights: torch.Tensor,
    k_groups: torch.Tensor,
) -> torch.Tensor:
    """Score ``[rows, 16, 128]`` queries against ``[groups, 128]`` pooled keys.

    ``head_weights`` is the per-(row, head) weight including the ``16**-0.5``
    and ``128**-0.5`` scaling (see :func:`scale_head_weights`).
    """
    if q.ndim != 3 or q.shape[1:] != (INDEX_HEADS, INDEX_HEAD_DIM):
        raise ValueError(f"q must be [rows, {INDEX_HEADS}, {INDEX_HEAD_DIM}]")
    rows = int(q.shape[0])
    if tuple(head_weights.shape) != (rows, INDEX_HEADS):
        raise ValueError(f"head_weights must be [{rows}, {INDEX_HEADS}]")
    if k_groups.ndim != 2 or k_groups.shape[1] != INDEX_HEAD_DIM:
        raise ValueError(f"k_groups must be [groups, {INDEX_HEAD_DIM}]")
    groups = int(k_groups.shape[0])
    out = torch.empty((rows, groups), dtype=torch.float32, device=q.device)
    if rows and groups:
        block_g = 64
        _compressed_scores_kernel[(rows, triton.cdiv(groups, block_g))](
            q.float().contiguous(),
            head_weights.float().contiguous(),
            k_groups.float().contiguous(),
            out,
            groups,
            HEADS=INDEX_HEADS,
            DIM=INDEX_HEAD_DIM,
            BLOCK_G=block_g,
            num_warps=4,
        )
    return out


def scale_head_weights(head_weight_projection: torch.Tensor) -> torch.Tensor:
    """Apply the reference's ``n_heads**-0.5 * head_dim**-0.5`` weight scaling."""
    return head_weight_projection.float() * (INDEX_HEADS**-0.5) * (INDEX_HEAD_DIM**-0.5)


def select_compressed_indices(
    scores: torch.Tensor,
    query_positions: torch.Tensor,
    *,
    topk: int = INDEX_TOPK,
    group_size: int = INDEX_KPOOL,
) -> torch.Tensor:
    """Select group-expanded top-``topk`` token indices per query row.

    Mirrors the reference ``select_compression_indices``: the query's own
    (possibly incomplete) group is always included in full, and the remaining
    ``topk - group_size`` budget recalls complete prior groups, expanded to
    their ``group_size`` token ranks. Returns int64 ``[rows, topk]`` with
    ``-1`` padding for unavailable slots.

    Fully on-device: a single masked batched ``topk`` plus one broadcast
    gather, so there are no per-row host syncs and the call is safe under
    ``torch.cuda.graph`` capture.
    """
    if scores.ndim != 2:
        raise ValueError("scores must be rank-2 [rows, groups]")
    rows, groups = (int(v) for v in scores.shape)
    if tuple(query_positions.shape) != (rows,):
        raise ValueError("query_positions must be [rows]")
    if topk % group_size:
        raise ValueError("topk must be divisible by group_size")
    if topk < group_size:
        raise ValueError("topk must be at least group_size")
    device = scores.device
    prior_budget = topk - group_size
    prior_groups = prior_budget // group_size
    offsets = torch.arange(group_size, dtype=torch.int64, device=device)
    result = torch.full((rows, topk), -1, dtype=torch.int64, device=device)
    if rows == 0:
        return result

    positions = query_positions.to(device=device, dtype=torch.int64)
    # Validate on CPU tensors only: a CUDA data-dependent check would be a host
    # sync (and illegal under graph capture). A negative CUDA position yields
    # an all-(-1) row instead of an OOB recall.
    if device.type != "cuda" and bool((positions < 0).any().item()):
        raise ValueError("query_positions must be non-negative")
    valid_pos = positions >= 0
    positions = positions.clamp_min(0)
    own_group = positions // group_size
    own_count = torch.where(valid_pos, positions % group_size + 1, 0)

    # Prior complete groups live in [0, own_group); mask the rest to -inf.
    g_idx = torch.arange(groups, dtype=torch.int64, device=device)
    k_prior = min(prior_groups, groups)
    # Chunk over rows so the [chunk, groups] bool + FP32 temporaries stay
    # bounded (a full [1024, 65536] mask + FP32 copy is ~320 MB).
    chunk_rows = max(1, (1 << 24) // max(groups, 1))
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        n = stop - start
        visible = g_idx[None, :] < own_group[start:stop, None]
        masked = (
            scores[start:stop].to(torch.float32).masked_fill(~visible, float("-inf"))
        )

        prior_part = torch.full((n, prior_budget), -1, dtype=torch.int64, device=device)
        if k_prior > 0:
            _, picked = torch.topk(masked, k_prior, dim=-1)
            # Group id (not the score) decides validity, so a genuine -inf score
            # still recalls its group exactly like the reference slice topk.
            valid = picked < own_group[start:stop, None]
            # Sorted ascending by group id so recalled token ranks are ordered;
            # invalid picks are pushed past every real group id and stay -1.
            key = torch.where(valid, picked, torch.full_like(picked, groups))
            key = key.sort(dim=-1).values
            key_valid = key < groups
            expanded = key[:, :, None] * group_size + offsets[None, None, :]
            expanded = torch.where(
                key_valid[:, :, None], expanded, torch.full_like(expanded, -1)
            )
            prior_part[:, : k_prior * group_size] = expanded.reshape(
                n, k_prior * group_size
            )

        result[start:stop, :prior_budget] = prior_part
        own_tokens = own_group[start:stop, None] * group_size + offsets[None, :]
        own_valid = offsets[None, :] < own_count[start:stop, None]
        result[start:stop, prior_budget:] = torch.where(
            own_valid, own_tokens, result[start:stop, prior_budget:]
        )
    return result
