"""Hy4.1 n-gram tables: 2-order x 8-head x 96-dim hashing and K=4 MUL1 trellis dequant on CPU."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from b12x.sequence.engram import _ngram


def _pack_rows(states: torch.Tensor, scales: torch.Tensor, k: int = 4) -> torch.Tensor:
    rows, dim = states.shape
    bits = (states.to(torch.int64) & ((1 << k) - 1)).unsqueeze(-1) >> torch.arange(k)
    bits = (bits & 1).reshape(rows, dim * k // 16, 16)
    words = (bits << torch.arange(16)).sum(-1)
    words = (words & 0xFFFF).to(torch.uint16).view(torch.int16)
    scale_words = scales.to(torch.float16).view(torch.int16).unsqueeze(1)
    return torch.cat((scale_words, words), dim=1).contiguous()


def _codebook() -> torch.Tensor:
    states = torch.arange(65536, dtype=torch.int64)
    prod = (states * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (
        (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    ).float()
    h = 1024.0 + bsum
    k_inv = torch.tensor([0x1EEE], dtype=torch.uint16).view(torch.float16).item()
    k_bias = torch.tensor([0xC931], dtype=torch.uint16).view(torch.float16).item()
    return (h * k_inv + k_bias).to(torch.float16)


def _hash_case():
    multipliers = torch.tensor([3, 5, 7], dtype=torch.int64)
    sizes = torch.tensor([101 + h for h in range(16)], dtype=torch.int64)
    offsets = torch.tensor([1000 * h for h in range(16)], dtype=torch.int64)
    tokens = torch.tensor(
        [[9, 120002, 120002], [11, 9, 120002], [13, 11, 9]], dtype=torch.int64
    )
    hashes = _ngram.ngram_hash(tokens, multipliers, offsets, sizes, pad_id=120002)
    for t, (a, b, c) in enumerate(tokens.tolist()):
        bigram = (a * 3) ^ (b * 5)
        trigram = bigram ^ (c * 7)
        for h in range(8):
            assert hashes[t, h].item() == bigram % sizes[h].item() + offsets[h].item()
            assert (
                hashes[t, 8 + h].item()
                == trigram % sizes[8 + h].item() + offsets[8 + h].item()
            )


def test_ngram_hash_rejects_bad_shapes():
    multipliers = torch.tensor([3, 5, 7], dtype=torch.int64)
    sizes = torch.ones(16, dtype=torch.int64)
    offsets = torch.zeros(16, dtype=torch.int64)
    tokens = torch.zeros((2, 2), dtype=torch.int64)
    try:
        _ngram.ngram_hash(tokens, multipliers, offsets, sizes, pad_id=0)
    except ValueError as exc:
        assert "tokens must be" in str(exc)
    else:
        raise AssertionError("expected shape error")


def _dequant_case():
    _hash_case()
    gen = torch.Generator().manual_seed(3)
    rows = 256
    symbols = torch.randint(0, 16, (rows, 96), generator=gen)
    states = torch.zeros((rows, 96), dtype=torch.int64)
    for j in range(4):
        states |= torch.roll(symbols, j, dims=1) << (j * 4)
    scales = (torch.rand(rows, generator=gen) * 0.1 + 0.01).to(torch.float16)
    table = _pack_rows(states, scales)
    bias = (torch.randn(16, 96, generator=gen) * 0.1).to(torch.float16)
    hashes = torch.randint(0, rows, (3, 16), generator=gen, dtype=torch.int64)
    out = _ngram.ngram_dequant(
        table, hashes, bias, row_start=0, row_end=rows, table_rows=rows
    )
    codebook = _codebook()
    for t in range(3):
        for h in range(16):
            row = hashes[t, h].item()
            expected = (
                codebook[states[row]].float() * scales[row].float() + bias[h].float()
            ).to(torch.bfloat16)
            got = out[t, h * 96 : (h + 1) * 96]
            assert (got.float() - expected.float()).abs().max().item() <= 0.02
    sharded = _ngram.ngram_dequant(
        table, hashes, bias, row_start=64, row_end=128, table_rows=rows
    )
    for t in range(3):
        for h in range(16):
            row = hashes[t, h].item()
            if not 64 <= row < 128:
                assert torch.count_nonzero(sharded[t, h * 96 : (h + 1) * 96]) == 0


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1",
    reason="offline PTX compilation is unavailable under TRITON_INTERPRET=1",
)
def test_ngram_dequant_compiles_offline_sm120():
    """Real Triton compilation for ``_ngram_dequant_kernel`` (interpreter cannot catch spills)."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    src = ASTSource(
        fn=_ngram._ngram_dequant_kernel,
        signature={
            "TABLE": "*i16",
            "HASHES": "*i64",
            "BIAS": "*fp16",
            "OUT": "*bf16",
            "tokens": "i32",
            "rows": "i32",
            "shard_start": "i32",
            "shard_end": "i32",
        },
        constexprs=dict(
            HEADS=_ngram.NGRAM_HEADS,
            DIM=_ngram.NGRAM_HEAD_DIM,
            DIM_PAD=128,
            WORDS=_ngram.NGRAM_WORDS,
        ),
    )
    compiled = triton.compile(
        src, target=GPUTarget("cuda", 120, 32), options={"num_warps": 2}
    )
    ptx = compiled.asm.get("ptx", "")
    assert ptx, "expected PTX"
    # No local-memory spill: the pre-fix 16-iteration broadcast-reduction over the
    # ring materialised a (DIM_PAD, 32) int64 tensor per iteration and spilled.
    assert ".local" not in ptx, (
        "expected no local-memory spill in _ngram_dequant_kernel"
    )


def test_ngram_dequant_parity_cpu_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--case"],
        env=env,
        text=True,
        capture_output=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CASE_OK" in result.stdout


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--case":
    _dequant_case()
    print("CASE_OK", flush=True)


def test_ngram_dequant_rejects_bad_bias_shape_and_device():
    """The bias guards: shape -> ValueError, off-device -> ValueError (both before launch)."""
    from b12x.sequence.engram import _ngram

    table = torch.zeros((4, _ngram.NGRAM_WORDS), dtype=torch.int16)
    hashes = torch.zeros((2, _ngram.NGRAM_HEADS), dtype=torch.int64)
    try:
        _ngram.ngram_dequant(
            table,
            hashes,
            torch.zeros((8, 96), dtype=torch.float16),
            row_start=0,
            row_end=4,
            table_rows=4,
        )
    except ValueError as exc:
        assert "bias must be [16, 96]" in str(exc)
    else:
        raise AssertionError("expected ValueError for a bad bias shape")
    # An off-device bias is rejected before any kernel launch.
    off = torch.zeros(
        (_ngram.NGRAM_HEADS, _ngram.NGRAM_HEAD_DIM), dtype=torch.float16, device="meta"
    )
    try:
        _ngram.ngram_dequant(table, hashes, off, row_start=0, row_end=4, table_rows=4)
    except ValueError as exc:
        assert "same device" in str(exc)
    else:
        raise AssertionError("expected ValueError for an off-device bias")
