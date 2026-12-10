"""Wave 32.3 GPU verification for vectorized Engram XOR-mod hashing."""

from __future__ import annotations

import pytest
import torch

from b12x.sequence.engram._kernels import _hash, _hash_legacy

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@cuda_required
@pytest.mark.parametrize("total_tokens", [1, 17, 127, 128, 129, 513])
def test_engram_hash_vec_bit_exact_with_legacy(total_tokens: int):
    """Vectorized BLOCK_T=128 _hash_vec is bit-exact with _hash_legacy."""
    torch.manual_seed(32331 + total_tokens)
    num_reqs = 5
    live_tokens = max(1, total_tokens - (total_tokens // 7))
    compressed = torch.randint(
        -1, 50000, (total_tokens,), device="cuda", dtype=torch.int32
    )
    starts = torch.linspace(0, max(0, total_tokens - 1), num_reqs, device="cuda").to(
        torch.int32
    )
    slots = torch.arange(num_reqs, device="cuda", dtype=torch.int32)
    history = torch.randint(-1, 50000, (num_reqs, 4), device="cuda", dtype=torch.int32)
    num_tokens = torch.tensor([live_tokens], device="cuda", dtype=torch.int32)
    req_ids = torch.randint(
        -1, num_reqs, (total_tokens,), device="cuda", dtype=torch.int32
    )
    multipliers = torch.tensor(
        [1000003, 1000033, 1000037, 1000039], device="cuda", dtype=torch.int64
    )
    primes = torch.tensor(
        [
            1009,
            1013,
            1019,
            1021,
            1031,
            1033,
            1039,
            1049,
            1051,
            1061,
            1063,
            1069,
            1087,
            1091,
            1093,
            1097,
            1103,
            1109,
            1117,
            1123,
            1129,
            1151,
            1153,
            1163,
        ],
        device="cuda",
        dtype=torch.int64,
    )
    offsets = torch.cumsum(primes, dim=0) - primes

    out_vec = torch.full((total_tokens, 24), -99, device="cuda", dtype=torch.int64)
    out_leg = torch.full((total_tokens, 24), -99, device="cuda", dtype=torch.int64)

    _hash[(total_tokens, 24)](
        compressed,
        starts,
        slots,
        history,
        num_tokens,
        req_ids,
        multipliers,
        primes,
        offsets,
        out_vec,
        PAD=0,
    )
    _hash_legacy[(total_tokens, 24)](
        compressed,
        starts,
        slots,
        history,
        num_tokens,
        req_ids,
        multipliers,
        primes,
        offsets,
        out_leg,
        PAD=0,
    )
    assert torch.equal(out_vec, out_leg)
