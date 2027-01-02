"""Triton hashing and K=4 MUL1 trellis row gather for Hy4-style n-gram tables.

Import path (recipe helper, not in the package ``META.entry_points`` yet):
``from b12x.sequence.engram import _ngram``.  Public API: ``ngram_hash`` and
``ngram_dequant``.

The table file (``ngram_embedding.safetensors``, ExLlamaV3
``exl3_ngram_trellis``) stores one 25-int16 ring per 96-dim head row: word 0 is
the FP16 ring scale and words 1..24 are the tail-biting bitstream whose 4-bit
symbols index the MUL1 codebook (``0x83DCD12D``). Each decoder layer supplies
its own head offsets, head moduli (vocabulary sizes), and two n-gram
multipliers; hashes cover orders 2 and 3 (8 heads each) for 16 heads per layer.
The kernel decodes looked-up rows to BF16 and adds the per-head bias.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

NGRAM_HEAD_DIM = 96
NGRAM_HEADS = 16
NGRAM_WORDS = 25
NGRAM_K = 4
NGRAM_HEAD_BLOCK = 16
# Triton @jit kernels may only read module globals that are constexpr objects.
NGRAM_MUL1 = tl.constexpr(0x83DCD12D)


@triton.jit(do_not_specialize=["tokens"])
def _ngram_hash_kernel(
    TOKENS,
    MULTIPLIERS,
    OFFSETS,
    SIZES,
    HASHES,
    tokens,
    HEADS: tl.constexpr,
):
    """One program per token: bigram (heads 0-7) and trigram (heads 8-15) XOR-mod hashes."""
    t = tl.program_id(0).to(tl.int64)
    live = t < tokens
    base = t * 3
    v0 = tl.load(TOKENS + base + 0, mask=live, other=0).to(tl.int64)
    v1 = tl.load(TOKENS + base + 1, mask=live, other=0).to(tl.int64)
    v2 = tl.load(TOKENS + base + 2, mask=live, other=0).to(tl.int64)
    m0 = tl.load(MULTIPLIERS + 0).to(tl.int64)
    m1 = tl.load(MULTIPLIERS + 1).to(tl.int64)
    m2 = tl.load(MULTIPLIERS + 2).to(tl.int64)
    bigram = (v0 * m0) ^ (v1 * m1)
    trigram = bigram ^ (v2 * m2)
    h = tl.arange(0, HEADS)
    mixed = tl.where(h < 8, bigram, trigram)
    size = tl.load(SIZES + h).to(tl.int64)
    size = tl.where(size > 0, size, 1)
    offset = tl.load(OFFSETS + h).to(tl.int64)
    rem = mixed % size
    rem = tl.where(rem < 0, rem + size, rem)
    tl.store(HASHES + t * HEADS + h, rem + offset, mask=live)


@triton.jit(do_not_specialize=["tokens", "rows", "shard_start", "shard_end"])
def _ngram_dequant_kernel(
    TABLE,
    HASHES,
    BIAS,
    OUT,
    tokens,
    rows,
    shard_start,
    shard_end,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    DIM_PAD: tl.constexpr,
    WORDS: tl.constexpr,
):
    """One program per (token, head): gather a ring, decode 96 MUL1 values, add bias."""
    t = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    i = tl.arange(0, DIM_PAD)
    live = t < tokens
    dim_mask = i < DIM
    row = tl.load(HASHES + t * HEADS + head, mask=live, other=-1).to(tl.int64)
    local = live & (row >= shard_start) & (row < shard_end) & (row < rows)
    # Word 0 is the FP16 ring scale; words 1..24 are the tail-biting bitstream.
    scale_bits = tl.load(TABLE + row * WORDS, mask=local, other=0).to(tl.uint16)
    scale = scale_bits.to(tl.float16, bitcast=True).to(tl.float32)
    # Tail-biting ring: element i stacks, as its 16-bit state, the 4-bit symbols
    # at positions i, i-1, i-2, i-3 (nibble j lands at bits j*4..j*4+3).  Each
    # 4-bit symbol lies inside one 16-bit word, so this is four vector gathers
    # instead of sixteen 32-wide broadcast-reductions over the whole ring (which
    # materialised a (DIM_PAD, 32) int64 tensor per iteration).
    state = tl.zeros((DIM_PAD,), dtype=tl.int32)
    for j in tl.static_range(4):
        pos = i - j
        pos = tl.where(pos < 0, pos + DIM, pos)
        stream_pos = (pos >> 2) + 1
        nibble_shift = (pos & 3) * 4
        word = tl.load(
            TABLE + row * WORDS + stream_pos, mask=local & dim_mask, other=0
        ).to(tl.uint32)
        nibble = (word >> nibble_shift) & 0xF
        state |= nibble.to(tl.int32) << (j * 4)
    prod = state.to(tl.uint32) * tl.full((DIM_PAD,), NGRAM_MUL1, tl.uint32)
    bsum = (
        (prod & 0xFF)
        + ((prod >> 8) & 0xFF)
        + ((prod >> 16) & 0xFF)
        + ((prod >> 24) & 0xFF)
    ).to(tl.float32)
    hval = bsum + 1024.0
    k_inv = tl.full((), 0x1EEE, tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    k_bias = tl.full((), 0xC931, tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    code = (hval * k_inv + k_bias).to(tl.float16).to(tl.float32)
    bias = tl.load(BIAS + head * DIM + i, mask=dim_mask, other=0.0).to(tl.float32)
    value = tl.where(local, code * scale + bias, 0.0)
    tl.store(
        OUT + t * HEADS * DIM + head * DIM + i, value.to(tl.bfloat16), mask=dim_mask
    )


def ngram_hash(
    tokens: torch.Tensor,
    multipliers: torch.Tensor,
    offsets: torch.Tensor,
    sizes: torch.Tensor,
    *,
    pad_id: int,
) -> torch.Tensor:
    """Return global table row ids ``[tokens, 16]`` for shifted token windows.

    ``pad_id`` is the padding token id written into ``tokens`` by the caller
    (``build_ngram_windows``); hashing treats it like any other vocabulary id,
    so it is validated as a non-negative token id and otherwise only carried in
    the signature for the caller's contract. Head moduli ``sizes`` must be
    positive (zero/negative moduli are clamped to 1 on-device so a malformed
    declaration cannot trigger undefined remainder-by-zero).
    """
    if tokens.ndim != 2 or tokens.shape[1] != 3 or tokens.dtype != torch.int64:
        raise ValueError("tokens must be int64 [tokens, 3]")
    if (
        multipliers.numel() != 3
        or offsets.numel() != NGRAM_HEADS
        or sizes.numel() != NGRAM_HEADS
    ):
        raise ValueError("n-gram hash requires 3 multipliers and 16 offsets/sizes")
    if type(pad_id) is not int or pad_id < 0:
        raise ValueError("pad_id must be a non-negative integer token id")
    for name, tensor in (
        ("multipliers", multipliers),
        ("offsets", offsets),
        ("sizes", sizes),
    ):
        if tensor.dtype != torch.int64:
            raise TypeError(f"{name} must be int64")
    count = int(tokens.shape[0])
    out = torch.empty((count, NGRAM_HEADS), dtype=torch.int64, device=tokens.device)
    if count:
        _ngram_hash_kernel[(count,)](
            tokens.contiguous(),
            multipliers.contiguous(),
            offsets.contiguous(),
            sizes.contiguous(),
            out,
            count,
            HEADS=NGRAM_HEADS,
            num_warps=1,
        )
    return out


def ngram_dequant(
    table: torch.Tensor,
    hashes: torch.Tensor,
    bias: torch.Tensor,
    *,
    row_start: int,
    row_end: int,
    table_rows: int,
) -> torch.Tensor:
    """Decode ``[tokens, 16]`` row ids from a K=4 trellis table into BF16 ``[tokens, 1536]``."""
    if table.ndim != 2 or table.shape[1] != NGRAM_WORDS or table.dtype != torch.int16:
        raise ValueError("table must be int16 [rows, 25]")
    if (
        hashes.ndim != 2
        or hashes.shape[1] != NGRAM_HEADS
        or hashes.dtype != torch.int64
    ):
        raise ValueError("hashes must be int64 [tokens, 16]")
    if tuple(bias.shape) != (NGRAM_HEADS, NGRAM_HEAD_DIM):
        raise ValueError(f"bias must be [16, 96], got {tuple(bias.shape)}")
    if bias.dtype != torch.float16:
        raise TypeError("bias must be float16 [16, 96]")
    if not 0 <= row_start <= row_end <= table_rows or row_end > int(table.shape[0]):
        raise ValueError("row shard bounds exceed the table")
    if table.device != hashes.device:
        raise ValueError(
            f"table ({table.device}) and hashes ({hashes.device}) must be on the same device"
        )
    if bias.device != table.device:
        raise ValueError(
            f"bias ({bias.device}) and table ({table.device}) must be on the same device"
        )
    count = int(hashes.shape[0])
    out = torch.empty(
        (count, NGRAM_HEADS * NGRAM_HEAD_DIM),
        dtype=torch.bfloat16,
        device=hashes.device,
    )
    if count:
        _ngram_dequant_kernel[(count, NGRAM_HEADS)](
            table.contiguous(),
            hashes.contiguous(),
            bias.contiguous(),
            out,
            count,
            table_rows,
            int(row_start),
            int(row_end),
            HEADS=NGRAM_HEADS,
            DIM=NGRAM_HEAD_DIM,
            DIM_PAD=128,
            WORDS=NGRAM_WORDS,
            num_warps=2,
        )
    return out
