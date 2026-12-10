"""Minor GPU metadata and local FP8 gather; no full-table dequantization."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import attach_programs
from ..ple_hash._kernels import _request_ids_kernel, _source_token

_HASH_VEC_BLOCK_T = 128
_HASH_VEC_NUM_HEADS = 24


@triton.jit
def _compress(ids, token_mask, token_map, num_tokens, compressed, V: tl.constexpr):
    i = tl.program_id(0)
    live = i < tl.load(num_tokens)
    raw = tl.load(ids + i, live, 0).to(tl.int64)
    # Token IDs outside the vocabulary compress to the excluded marker instead
    # of indexing past the token map.
    in_vocab = (raw >= 0) & (raw < V)
    included = tl.load(token_mask + i, live, 0)
    value = tl.load(token_map + raw, live & in_vocab & included, -1)
    tl.store(compressed + i, value)


@triton.jit
def _hash_legacy(
    compressed,
    starts,
    slots,
    history,
    num_tokens,
    request_ids,
    multipliers,
    primes,
    offsets,
    hashes,
    PAD: tl.constexpr,
):
    t, head = tl.program_id(0), tl.program_id(1)
    req = tl.load(request_ids + t)
    live = (t < tl.load(num_tokens)) & (req >= 0)
    start = tl.load(starts + req, live, 0)
    slot = tl.load(slots + req, live, 0)
    blocked = tl.full((), False, tl.int1)
    mixed = tl.full((), 0, tl.int64)
    order = head // 8 + 2
    for lag in tl.static_range(4):
        source = _source_token(
            compressed, history, start, slot, t - start, -lag, -1, live, MAX_ORDER=4
        )
        blocked |= source == -1
        value = tl.where(blocked, PAD, source).to(tl.int64)
        multiplier = tl.load(multipliers + lag)
        mixed ^= tl.where(lag < order, value * multiplier, 0)
    prime = tl.load(primes + head)
    remainder = mixed % prime
    remainder = tl.where(remainder < 0, remainder + prime, remainder)
    result = remainder + tl.load(offsets + head)
    tl.store(hashes + t.to(tl.int64) * 24 + head, tl.where(live, result, -1))


@triton.jit(do_not_specialize=["total_tokens"])
def _hash_vec(
    compressed,
    starts,
    slots,
    history,
    num_tokens,
    request_ids,
    multipliers,
    primes,
    offsets,
    hashes,
    total_tokens,
    PAD: tl.constexpr,
    BLOCK_T: tl.constexpr = _HASH_VEC_BLOCK_T,
    NUM_HEADS: tl.constexpr = _HASH_VEC_NUM_HEADS,
):
    """Vectorized BLOCK_T=128 Engram XOR-mod hashing (bit-exact with _hash_legacy).

    Computes ``mixed_order2``, ``mixed_order3``, ``mixed_order4`` once per token instead of
    24x, reducing 442K 1-thread CTAs (T=18432, 24 heads) to 144 4-warp CTAs.
    """
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    in_bounds = t < total_tokens
    nt = tl.load(num_tokens)
    req = tl.load(request_ids + t, mask=in_bounds, other=-1)
    live = in_bounds & (t < nt) & (req >= 0)
    start = tl.load(starts + req, mask=live, other=0)
    slot = tl.load(slots + req, mask=live, other=0)
    q_rel = t - start

    blocked = tl.full((BLOCK_T,), False, tl.int1)
    m0 = tl.load(multipliers + 0)
    m1 = tl.load(multipliers + 1)
    m2 = tl.load(multipliers + 2)
    m3 = tl.load(multipliers + 3)

    s0 = _source_token(
        compressed, history, start, slot, q_rel, 0, -1, live, MAX_ORDER=4
    )
    blocked = blocked | (s0 == -1)
    v0 = tl.where(blocked, PAD, s0).to(tl.int64)

    s1 = _source_token(
        compressed, history, start, slot, q_rel, -1, -1, live, MAX_ORDER=4
    )
    blocked = blocked | (s1 == -1)
    v1 = tl.where(blocked, PAD, s1).to(tl.int64)

    s2 = _source_token(
        compressed, history, start, slot, q_rel, -2, -1, live, MAX_ORDER=4
    )
    blocked = blocked | (s2 == -1)
    v2 = tl.where(blocked, PAD, s2).to(tl.int64)

    s3 = _source_token(
        compressed, history, start, slot, q_rel, -3, -1, live, MAX_ORDER=4
    )
    blocked = blocked | (s3 == -1)
    v3 = tl.where(blocked, PAD, s3).to(tl.int64)

    mixed_order2 = (v0 * m0) ^ (v1 * m1)
    mixed_order3 = mixed_order2 ^ (v2 * m2)
    mixed_order4 = mixed_order3 ^ (v3 * m3)

    t64 = t.to(tl.int64) * NUM_HEADS
    for h in tl.static_range(NUM_HEADS):
        mixed = mixed_order2 if h < 8 else (mixed_order3 if h < 16 else mixed_order4)
        prime = tl.load(primes + h)
        remainder = mixed % prime
        remainder = tl.where(remainder < 0, remainder + prime, remainder)
        result = remainder + tl.load(offsets + h)
        tl.store(hashes + t64 + h, tl.where(live, result, -1), mask=in_bounds)


class _VecHashLauncher:
    """Grid-remapping carrier for compiled ``_hash_vec`` compatible with b12x compile_plan."""

    def __init__(self, compiled, *, block_t: int = _HASH_VEC_BLOCK_T):
        self._compiled = compiled
        self._block_t = int(block_t)
        attach_programs(self, compiled)

    def __getitem__(self, grid):
        tokens = int(grid[0]) if isinstance(grid, (tuple, list)) else int(grid)
        if tokens <= 0:
            return lambda *args, **kwargs: None
        vec_grid = ((tokens + self._block_t - 1) // self._block_t, 1, 1)
        launcher = self._compiled[vec_grid]

        def _run(*args, **kwargs):
            if len(args) == 11:
                return launcher(*args[:10], tokens, **kwargs)
            if len(args) == 10:
                return launcher(*args, tokens, **kwargs)
            return launcher(*args, **kwargs)

        return _run

    def __getattr__(self, name):
        return getattr(self._compiled, name)


class _HashDispatcher:
    """Dispatch ``_hash`` to vectorized ``_hash_vec`` with legacy 2D grid compatibility."""

    def warmup(self, *args, **kwargs):
        kw = dict(kwargs)
        grid = kw.pop("grid", (1, _HASH_VEC_NUM_HEADS, 1))
        tokens = int(grid[0]) if isinstance(grid, (tuple, list)) else int(grid)
        kw.pop("num_warps", None)
        pad_id = kw.pop("PAD", args[10] if len(args) > 10 else 2)
        block_t = int(kw.pop("BLOCK_T", _HASH_VEC_BLOCK_T))
        num_heads = int(kw.pop("NUM_HEADS", _HASH_VEC_NUM_HEADS))
        vec_grid = ((max(tokens, 1) + block_t - 1) // block_t, 1, 1)
        compiled = _hash_vec.warmup(
            *args[:10],
            tokens,
            PAD=pad_id,
            BLOCK_T=block_t,
            NUM_HEADS=num_heads,
            num_warps=4,
            grid=vec_grid,
            **kw,
        )
        return _VecHashLauncher(compiled, block_t=block_t)

    def __getitem__(self, grid):
        tokens = int(grid[0]) if isinstance(grid, (tuple, list)) else int(grid)
        if tokens <= 0:
            return lambda *args, **kwargs: None
        vec_grid = ((tokens + _HASH_VEC_BLOCK_T - 1) // _HASH_VEC_BLOCK_T, 1, 1)

        def _launch(*args, **kwargs):
            kw = dict(kwargs)
            kw.pop("num_warps", None)
            pad_id = kw.pop("PAD", args[10] if len(args) > 10 else 2)
            block_t = int(kw.pop("BLOCK_T", _HASH_VEC_BLOCK_T))
            num_heads = int(kw.pop("NUM_HEADS", _HASH_VEC_NUM_HEADS))
            return _hash_vec[vec_grid](
                *args[:10],
                tokens,
                PAD=pad_id,
                BLOCK_T=block_t,
                NUM_HEADS=num_heads,
                num_warps=4,
                **kw,
            )

        return _launch

    def __getattr__(self, name):
        return getattr(_hash_vec, name)


_hash = _HashDispatcher()


@triton.jit(do_not_specialize=["prepared_tokens"])
def _lookup(
    weight,
    scales,
    hashes,
    num_tokens,
    out,
    prepared_tokens,
    T: tl.constexpr,
    ROWS: tl.constexpr,
    START: tl.constexpr,
    END: tl.constexpr,
    COMPACT: tl.constexpr,
    RESIDENT_SCALES: tl.constexpr,
):
    t, head = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, 256)
    nt = tl.load(num_tokens)
    live = (t < nt) & (t < prepared_tokens) & (nt >= 0) & (nt <= T)
    row = tl.load(hashes + t.to(tl.int64) * 24 + head, live, -1).to(tl.int64)
    local = live & (row >= START) & (row < END) & (row < ROWS)
    if COMPACT:
        local_row = t.to(tl.int64) * 24 + head
    else:
        local_row = tl.where(local, row - tl.full((), START, tl.int64), 0)
    quant = tl.load(weight + local_row * 256 + col.to(tl.int64), local, 0.0).to(
        tl.float32
    )
    scale_row = local_row
    if RESIDENT_SCALES:
        scale_row = tl.where(local, row - tl.full((), START, tl.int64), 0)
    exponent = tl.load(
        scales + scale_row * 8 + (col // 32).to(tl.int64), local, 127
    ).to(tl.uint32)
    # E8M0 byte zero is 2^-127, not floating point zero; 255 is NaN.
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exponent == 0, 2.0**-127, scale)
    scale = tl.where(exponent == 255, float("nan"), scale)
    result = (quant * scale).to(tl.bfloat16)
    tl.store(out + t.to(tl.int64) * 6144 + head * 256 + col, tl.where(local, result, 0))


@torch.library.custom_op(
    "b12x::engram_hash", mutates_args=("hashes", "compressed", "request_ids")
)
def hash_op(
    plan_handle: int,
    ids: torch.Tensor,
    token_mask: torch.Tensor,
    starts: torch.Tensor,
    slots: torch.Tensor,
    history: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    hashes: torch.Tensor,
    compressed: torch.Tensor,
    request_ids: torch.Tensor,
    prepared_tokens: int,
) -> None:
    from b12x.preparation.types import plan_from_handle, require_prepared

    state = require_prepared(
        plan_from_handle(plan_handle), "sequence.engram", ids.device
    )
    state.run(
        type(
            "_Binding",
            (),
            {
                "token_ids": ids,
                "token_mask": token_mask,
                "query_start_loc": starts,
                "request_slots": slots,
                "committed_history": history,
                "num_seqs": num_seqs,
                "num_tokens": num_tokens,
                "hash_ids": hashes,
                "compressed": compressed,
                "request_ids": request_ids,
            },
        )(),
        prepared_tokens,
    )


@hash_op.register_fake
def _hash_fake(*args, **kwargs):
    return None


@torch.library.custom_op("b12x::engram_lookup", mutates_args=("out",))
def lookup_op(
    plan_handle: int,
    weight: torch.Tensor,
    scale_bytes: torch.Tensor,
    hashes: torch.Tensor,
    num_tokens: torch.Tensor,
    out: torch.Tensor,
    prepared_tokens: int,
    clear_tail: bool,
) -> None:
    from b12x.preparation.types import plan_from_handle, require_prepared

    state = require_prepared(
        plan_from_handle(plan_handle), "sequence.engram", weight.device
    )
    state.run_lookup(
        type(
            "_Binding",
            (),
            {
                "weight": weight,
                "scale_bytes": scale_bytes,
                "hash_ids": hashes,
                "num_tokens": num_tokens,
                "out": out,
            },
        )(),
        prepared_tokens,
        clear_tail=clear_tail,
    )


@lookup_op.register_fake
def _lookup_fake(*args, **kwargs):
    return None
