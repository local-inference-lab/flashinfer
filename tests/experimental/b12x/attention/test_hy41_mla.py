"""Hy4.1-flash MLA: FP16 latent record, traits, absorbed attention, and kpool indexer (CPU)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import triton

from b12x.attention._shared.mla import compressed_reference as crefs
from b12x.attention._shared.mla import traits
from b12x.attention.compressed_sparse_mla import hy41 as mla
from b12x.attention.dsa_indexer import hy41_kpool as kpool


def test_hy41_traits_and_query_head_dim():
    model_type, compute, scale = traits.infer_model_type(256, torch.float16)
    assert (model_type, compute, scale) == (
        traits.ModelType.HY41,
        traits.ComputeMode.BF16,
        traits.ScaleFormat.FP16_RECORD,
    )
    assert traits.infer_model_type(512, torch.uint8) == (
        traits.ModelType.DSV4,
        traits.ComputeMode.FP8,
        traits.ScaleFormat.UE8M0_BYTE,
    )
    with pytest.raises(ValueError, match="requires q_head_dim=256"):
        traits.infer_model_type(512, torch.float16, model_type=traits.ModelType.HY41)
    t = traits.make_unified_traits(
        traits.ModelType.HY41, traits.ComputeMode.BF16, traits.ScaleFormat.FP16_RECORD
    )
    assert (t.d_nope, t.d_rope, t.d_v) == (512, 64, 512)
    assert t.kv_gmem_stride == 1152 and t.kv_smem_stride == 1168
    assert t.rope_gmem_offset == 1024 and t.rope_payload_bytes == 128
    assert t.num_scales == 0 and t.scale_format == traits.ScaleFormat.FP16_RECORD
    with pytest.raises(ValueError, match="FP16_RECORD"):
        traits.make_unified_traits(
            traits.ModelType.HY41,
            traits.ComputeMode.BF16,
            traits.ScaleFormat.UE8M0_BYTE,
        )
    with pytest.raises(ValueError, match="FP8 re-encoding"):
        traits.make_unified_traits(
            traits.ModelType.HY41,
            traits.ComputeMode.BF16,
            traits.ScaleFormat.FP16_RECORD,
            fp8_rope=True,
        )
    with pytest.raises(ValueError, match="ComputeMode.BF16"):
        traits.make_unified_traits(
            traits.ModelType.HY41,
            traits.ComputeMode.FP8,
            traits.ScaleFormat.FP16_RECORD,
        )
    assert (
        traits.resolve_unplanned_traits(256, torch.float16, 1152).model_type
        == traits.ModelType.HY41
    )
    with pytest.raises(ValueError, match="FP16 cache record width"):
        traits.resolve_unplanned_traits(256, torch.float16, 1168)
    with pytest.raises(ValueError, match="unsupported q_head_dim"):
        traits.infer_model_type(192, torch.float16)


def test_hy41_fp16_record_pack_unpack_roundtrip():
    assert crefs.hy41_page_nbytes(16) == 16 * 1152
    assert (mla.HY41_NOPE_DIM, mla.HY41_ROPE_DIM, mla.HEAD_DIM, mla.V_HEAD_DIM) == (
        512,
        64,
        256,
        256,
    )
    assert mla.HY41_RECORD_DIM == 576 and mla.HY41_RECORD_BYTES == 1152
    gen = torch.Generator().manual_seed(11)
    tokens = 37
    latent = (torch.randn(tokens, 512, generator=gen) / 3).to(torch.float16)
    rope = (torch.randn(tokens, 64, generator=gen) / 3).to(torch.float16)
    cache = crefs.pack_hy41_mla_cache_reference(latent, rope, page_size=16)
    assert cache.shape == (3, 16 * 1152) and cache.dtype == torch.uint8
    idx = torch.arange(tokens, dtype=torch.int64)
    got_latent, got_rope = crefs.unpack_hy41_mla_cache_reference(
        cache, idx, page_size=16
    )
    assert got_latent.dtype == torch.float16 and got_latent.shape == (tokens, 512)
    torch.testing.assert_close(got_latent, latent, rtol=0, atol=0)
    torch.testing.assert_close(got_rope, rope, rtol=0, atol=0)
    # Padding tail of the last page is zero.
    _, tail = crefs.unpack_hy41_mla_cache_reference(
        cache, torch.tensor([37], dtype=torch.int64), page_size=16
    )
    assert torch.count_nonzero(tail) == 0
    with pytest.raises(ValueError, match="num_pages must be an integer"):
        crefs.pack_hy41_mla_cache_reference(latent, rope, page_size=16, num_pages=True)
    with pytest.raises(ValueError, match="same device"):
        crefs.unpack_hy41_mla_cache_reference(
            cache, torch.tensor([0], dtype=torch.int64, device="meta"), page_size=16
        )


def test_hy41_absorption_matches_materialized_attention():
    gen = torch.Generator().manual_seed(12)
    rows, heads, slots = 2, 32, 6
    q_nope = torch.randn(rows, heads, 192, generator=gen) / 8
    q_rope = torch.randn(rows, heads, 64, generator=gen) / 8
    kv_b = torch.randn(heads * 448, 512, generator=gen) / 32
    latent = torch.randn(slots, 512, generator=gen) / 3
    rope = torch.randn(slots, 64, generator=gen) / 3
    sm = 1.0 / (256**0.5)
    # Absorbed path.
    q_abs = mla.absorb_query(q_nope, kv_b)
    assert q_abs.shape == (rows, heads, 512)
    scores_abs = (q_abs @ latent.t() + q_rope @ rope.t()) * sm
    weights = torch.softmax(scores_abs, dim=-1)
    latent_out = weights @ latent
    out_absorbed = mla.expand_value(latent_out, kv_b)
    # Materialized path: expand latent -> k_nope/v via kv_b_proj and attend in 256 dims.
    expanded = (latent @ kv_b.float().t()).view(slots, heads, 448).permute(1, 0, 2)
    k_nope, v = expanded[..., :192], expanded[..., 192:]
    scores_full = (
        torch.einsum("rhd,hsd->rhs", q_nope, k_nope)
        + torch.einsum("rhd,sd->rhs", q_rope, rope)
    ) * sm
    out_full = torch.einsum("rhs,hsv->rhv", torch.softmax(scores_full, dim=-1), v)
    assert (out_absorbed - out_full).abs().max().item() < 2e-4


def test_hy41_linear_gate_is_elementwise():
    gen = torch.Generator().manual_seed(13)
    attn = torch.randn(2, 32, 256, generator=gen)
    gate = torch.randn(2, 32, 256, generator=gen)
    out = mla.apply_linear_gate(attn, gate)
    torch.testing.assert_close(out, attn * torch.sigmoid(gate), rtol=0, atol=0)
    with pytest.raises(ValueError, match="must both be"):
        mla.apply_linear_gate(attn, gate[:, :16])


def test_hy41_absorb_query_rejects_bad_shapes():
    with pytest.raises(ValueError, match="q_nope must be"):
        mla.absorb_query(torch.zeros(2, 32, 128), torch.zeros(32 * 448, 512))
    with pytest.raises(ValueError, match="kv_b_proj must be"):
        mla.absorb_query(torch.zeros(2, 32, 192), torch.zeros(32 * 448 + 1, 512))


def _mla_case():
    gen = torch.Generator().manual_seed(14)
    # widths > 16 exercise the second BLOCK_T=16 KV tile and the partial tail
    rows, heads, slots = 3, 32, 40
    q_abs = torch.randn(rows, heads, 512, generator=gen) / 8
    q_rope = torch.randn(rows, heads, 64, generator=gen) / 8
    latent = (torch.randn(slots, 512, generator=gen) / 3).to(torch.float16)
    rope = (torch.randn(slots, 64, generator=gen) / 3).to(torch.float16)
    indices = torch.full((rows, 20), -1, dtype=torch.int32)
    for row in range(rows):
        indices[row, :19] = torch.randint(
            0, slots, (19,), generator=gen, dtype=torch.int32
        )
    lengths = torch.tensor([19, 0, 19], dtype=torch.int32)
    sink = torch.randn(heads, generator=gen)
    sm = 256**-0.5
    for use_sink in (True, False):
        out = mla.hy41_latent_attention(
            q_abs,
            q_rope,
            latent,
            rope,
            indices,
            lengths,
            sink if use_sink else None,
            sm_scale=sm,
        )
        ref = mla.hy41_latent_attention_reference(
            q_abs,
            q_rope,
            latent,
            rope,
            indices,
            lengths,
            sink if use_sink else None,
            sm_scale=sm,
        )
        assert (out - ref).abs().max().item() < 2e-5
        if not use_sink:
            assert torch.count_nonzero(out[1]) == 0
    # Empty selection with a sink returns the zero latent accumulation (sink only).
    out_sink = mla.hy41_latent_attention(
        q_abs, q_rope, latent, rope, indices, lengths, sink, sm_scale=sm
    )
    assert torch.isfinite(out_sink).all()


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1",
    reason="offline PTX compilation is unavailable under TRITON_INTERPRET=1",
)
def test_hy41_latent_attention_compiles_offline_sm120_both_sink_paths():
    """Both ``HAS_SINK`` paths must survive real Triton compilation.

    ``TRITON_INTERPRET`` stores scalars as ``(1,)`` numpy arrays and never type-checks
    ``scf.for`` loop-carried variables, so an interpreter-only parity test cannot catch a
    rank mismatch between the loop entry and ``scf.yield`` (e.g. 0-D ``m``/``l`` under
    ``HAS_SINK=False``).
    """
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    sig = {
        "Q_ABS": "*fp32",
        "Q_ROPE": "*fp32",
        "KV_LATENT": "*fp16",
        "KV_ROPE": "*fp16",
        "INDICES": "*i32",
        "TOPK_STRIDE": "i32",
        "LENGTHS": "*i32",
        "SINK": "*fp32",
        "OUT": "*fp32",
        "heads": "i32",
        "num_slots": "i32",
        "sm_scale": "fp32",
    }
    for has_sink in (True, False):
        src = ASTSource(
            fn=mla.hy41_latent_attention_kernel,
            signature=sig,
            constexprs=dict(
                HAS_SINK=has_sink,
                D_KV=mla.KV_LORA_RANK,
                D_ROPE=mla.QK_ROPE_HEAD_DIM,
                BLOCK_H=16,
                BLOCK_T=16,
            ),
        )
        compiled = triton.compile(
            src, target=GPUTarget("cuda", 120, 32), options={"num_warps": 8}
        )
        # PTX-level no-spill check only: Triton must not emit a ``.local``
        # allocation in the generated PTX. This does NOT certify the final cubin:
        # ptxas may still spill at the SASS level (the SM121 cubin audit reports
        # ~1.8 KiB stack / ~274 STL for this kernel at BLOCK_H=16, while numerics
        # still pass). Register-budget tuning (maxnreg / tiling) is a follow-up
        # if decode latency warrants it.
        ptx = compiled.asm.get("ptx", "")
        assert ptx, "expected PTX"
        assert ".local" not in ptx, "expected no PTX-level local-memory allocation"


def test_hy41_latent_attention_parity_cpu_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--mla-case"],
        env=env,
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CASE_OK" in result.stdout


def _kpool_case():
    gen = torch.Generator().manual_seed(15)
    tokens = 10  # 2 full groups + an incomplete tail group
    token_keys = torch.randn(tokens, 128, generator=gen) / 4
    value_proj = torch.randn(128, 128, generator=gen) / 16
    gate_proj = torch.randn(128, 128, generator=gen) / 16
    position_bias = torch.randn(4, 128, generator=gen) / 4
    norm = torch.randn(128, generator=gen) * 0.1 + 1
    got = kpool.gated_pool_keys(token_keys, value_proj, gate_proj, position_bias, norm)
    ref = kpool.gated_pool_keys_reference(
        token_keys, value_proj, gate_proj, position_bias, norm
    )
    assert got.shape == (3, 128)
    assert (got - ref).abs().max().item() < 1e-5
    got0 = kpool.gated_pool_keys(token_keys, value_proj, gate_proj, position_bias, None)
    ref0 = kpool.gated_pool_keys_reference(
        token_keys, value_proj, gate_proj, position_bias, None
    )
    assert (got0 - ref0).abs().max().item() < 1e-5
    q = torch.randn(3, 16, 128, generator=gen) / 4
    hw = kpool.scale_head_weights(torch.randn(3, 16, generator=gen) / 4)
    # > 64 groups exercises the BLOCK_G=64 tiling and its partial tail store
    k_groups = torch.randn(70, 128, generator=gen) / 4
    scores = kpool.compressed_indexer_scores(q, hw, k_groups)
    ref_scores = (hw[:, :, None] * torch.einsum("rhd,gd->rhg", q, k_groups).relu()).sum(
        1
    )
    assert (scores - ref_scores).abs().max().item() < 1e-6


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1",
    reason="offline PTX compilation is unavailable under TRITON_INTERPRET=1",
)
def test_hy41_compressed_scores_compiles_offline_sm120():
    """Real Triton compilation for the tiled ``_compressed_scores_kernel``."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    src = ASTSource(
        fn=kpool._compressed_scores_kernel,
        signature={
            "Q": "*fp32",
            "WEIGHTS": "*fp32",
            "K_GROUPS": "*fp32",
            "OUT": "*fp32",
            "groups": "i32",
        },
        constexprs=dict(HEADS=kpool.INDEX_HEADS, DIM=kpool.INDEX_HEAD_DIM, BLOCK_G=64),
    )
    compiled = triton.compile(
        src, target=GPUTarget("cuda", 120, 32), options={"num_warps": 4}
    )
    ptx = compiled.asm.get("ptx", "")
    assert ptx, "expected PTX"
    assert ".local" not in ptx, (
        "expected no local-memory spill in _compressed_scores_kernel"
    )


def test_hy41_kpool_parity_cpu_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--kpool-case"],
        env=env,
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CASE_OK" in result.stdout


def test_hy41_select_compressed_indices_own_group_and_budget():
    scores = torch.randn(2, 20, generator=torch.Generator().manual_seed(16))
    idx = kpool.select_compressed_indices(
        scores, torch.tensor([7, 4]), topk=12, group_size=4
    )
    assert idx.dtype == torch.int64 and idx.shape == (2, 12)
    # Row 0: pos 7 -> own group 1 tokens 4..7 (always), 2 prior groups (4..7? no prior=1) -> tokens 0..3 then own 4..7.
    assert idx[0, :4].tolist() == [0, 1, 2, 3]
    assert idx[0, 8:12].tolist() == [4, 5, 6, 7]
    assert idx[0, 4:8].tolist() == [-1, -1, -1, -1]
    # Row 1: pos 4 -> own group 1 token 4 only; prior group 0 tokens 0..3.
    assert idx[1, :4].tolist() == [0, 1, 2, 3]
    assert idx[1, 8:12].tolist() == [4, -1, -1, -1]
    with pytest.raises(ValueError, match="topk must be divisible"):
        kpool.select_compressed_indices(
            scores, torch.tensor([1, 2]), topk=10, group_size=4
        )
    with pytest.raises(ValueError, match="non-negative"):
        kpool.select_compressed_indices(
            scores, torch.tensor([-1, 2]), topk=12, group_size=4
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--mla-case":
        _mla_case()
        print("CASE_OK", flush=True)
    elif len(sys.argv) > 1 and sys.argv[1] == "--kpool-case":
        _kpool_case()
        print("CASE_OK", flush=True)
