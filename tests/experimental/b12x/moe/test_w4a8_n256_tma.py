"""Structural verification for W4A8 N256 1D TMA bulk-copy staging and Wave 31.5 defaults."""

from __future__ import annotations

import torch

from b12x.moe._shared.kernels.silu import MoEDynamicKernelSilu
from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel


def test_w4a8_n256_tma_defaults_and_kernel_flags() -> None:
    p1_n256 = W4A8MaterializedPhase1Kernel(source_tile_m=128, n64_repacked=False)
    p2_n256 = W4A8MaterializedPhase2Kernel(source_tile_m=128, n64_repacked=False)
    assert p1_n256.use_tma_b is True
    assert p2_n256.use_tma_b is True
    assert p1_n256.l2_multitile is True
    assert p1_n256.p1_group_n == 12
    assert p2_n256.p2_group_n == 8
    assert p1_n256.tma_intermediate is True
    assert p2_n256.tma_intermediate is True
    assert p1_n256.ldmatrix_fused_mma is True
    assert p2_n256.ldmatrix_fused_mma is True
    assert p1_n256.ldsm_pingpong is True
    assert p2_n256.ldsm_pingpong is True
    assert p1_n256.k128_bid is True
    assert p2_n256.k128_bid is True
    assert p1_n256.k128_bid_min_m == 16
    assert p2_n256.k128_bid_min_m == 16
    assert p1_n256.hoist_a_gather is True
    assert p1_n256._use_tma_sfb is True
    assert p1_n256.fine_m_ladder is True
    assert p2_n256.fine_m_ladder is True
    assert p1_n256.csf_inline_branchless is True
    assert p2_n256.csf_inline_branchless is True

    # SMEM offsets & stage strides must be 16B-aligned for TMA bulk g2s, mbar 8B-aligned,
    # and total SMEM must fit 2 CTAs/SM (<= 49 KiB on SM120 100 KiB SMEM).
    assert p1_n256.gate_b_offset % 16 == 0
    assert p1_n256.up_b_offset % 16 == 0
    assert p1_n256.stage_bytes % 16 == 0
    assert p1_n256.mbar_offset % 8 == 0
    assert p1_n256.shared_words * 4 <= 49 * 1024

    assert p2_n256.b_storage_offset % 16 == 0
    assert p2_n256.b_stage_bytes % 16 == 0
    assert p2_n256.mbar_offset % 8 == 0
    assert p2_n256.shared_words * 4 <= 49 * 1024

    # Explicit opt-out disables N256 TMA without disturbing n64_repacked TMA.
    assert (
        W4A8MaterializedPhase1Kernel(
            source_tile_m=128, n64_repacked=False, n256_tma_b=False
        ).use_tma_b
        is False
    )
    assert (
        W4A8MaterializedPhase2Kernel(
            source_tile_m=128, n64_repacked=False, n256_tma_b=False
        ).use_tma_b
        is False
    )
    assert (
        W4A8MaterializedPhase1Kernel(
            source_tile_m=128, n64_repacked=True, n256_tma_b=False
        ).use_tma_b
        is True
    )
    assert (
        W4A8MaterializedPhase2Kernel(
            source_tile_m=128, n64_repacked=True, n256_tma_b=False
        ).use_tma_b
        is True
    )

    # Non-M128, trellis, and direct-route kernels never enable TMA B.
    assert (
        W4A8MaterializedPhase1Kernel(source_tile_m=64, n64_repacked=False).use_tma_b
        is False
    )
    assert (
        W4A8MaterializedPhase1Kernel(source_tile_m=16, n64_repacked=False).use_tma_b
        is False
    )
    assert (
        W4A8MaterializedPhase1Kernel(
            source_tile_m=128, n64_repacked=False, trellis_bits=2
        ).use_tma_b
        is False
    )
    assert (
        W4A8MaterializedPhase2Kernel(source_tile_m=64, n64_repacked=False).use_tma_b
        is False
    )
    assert (
        W4A8MaterializedPhase2Kernel(
            source_tile_m=1,
            n64_repacked=False,
            direct_routes=True,
            fused_topk=8,
            deterministic_output=True,
        ).use_tma_b
        is False
    )


def test_w4a8_n256_tma_phase1_exact_byte_equivalence() -> None:
    """Verify Phase 1 (tile_n=64) 2x1024B TMA bulk spans match per-thread cp.async exactly."""
    num_tiles = 3
    weights = torch.arange(num_tiles * 4096, dtype=torch.int32)
    tile_n = 64
    stage_chunk_count = tile_n // 32  # 2

    for tile_idx in range(num_tiles):
        tile_word_base = tile_idx * 4096
        for k_half in (0, 1):
            for packed_half in range(4):
                ref_smem = torch.full((512,), -1, dtype=torch.int32)
                for idx in range(2 * stage_chunk_count * 32):
                    lane = idx & 31
                    kc = idx >> 5
                    chunk = kc % stage_chunk_count
                    kb = kc // stage_chunk_count + k_half * 2
                    src_word = (
                        tile_word_base
                        + kb * (8 * 32 * 4)
                        + (packed_half * stage_chunk_count + chunk) * (32 * 4)
                        + lane * 4
                    )
                    dst_word = idx * 4
                    ref_smem[dst_word : dst_word + 4] = weights[src_word : src_word + 4]

                tma_smem = torch.full((512,), -2, dtype=torch.int32)
                src_word_k0 = tile_word_base + k_half * 2048 + packed_half * 256
                assert (src_word_k0 * 4) % 16 == 0
                assert ((src_word_k0 + 1024) * 4) % 16 == 0
                tma_smem[0:256] = weights[src_word_k0 : src_word_k0 + 256]
                tma_smem[256:512] = weights[src_word_k0 + 1024 : src_word_k0 + 1280]

                assert torch.equal(tma_smem, ref_smem)
                assert tma_smem.numel() * 4 * 2 == 4096


def test_w4a8_n256_tma_phase2_exact_byte_equivalence() -> None:
    """Verify Phase 2 (tile_n=128) 2x2048B TMA bulk spans match per-thread cp.async exactly."""
    num_tiles = 3
    weights = torch.arange(num_tiles * 4096, dtype=torch.int32)
    tile_n = 128
    n32_chunks = tile_n // 32  # 4

    for b_tile in range(num_tiles):
        b_word_base = b_tile * 4096
        for k_half in (0, 1):
            for output_tile_parity in (0, 1):
                packed_n32 = output_tile_parity * n32_chunks
                ref_smem = torch.full((1024,), -1, dtype=torch.int32)
                for idx in range(2 * n32_chunks * 32):
                    lane = idx & 31
                    kc = idx >> 5
                    chunk = kc % n32_chunks
                    kb = kc // n32_chunks
                    source_kb = k_half * 2 + kb
                    src_word = (
                        b_word_base
                        + source_kb * (8 * 32 * 4)
                        + (packed_n32 + chunk) * (32 * 4)
                        + lane * 4
                    )
                    dst_word = idx * 4
                    ref_smem[dst_word : dst_word + 4] = weights[src_word : src_word + 4]

                tma_smem = torch.full((1024,), -2, dtype=torch.int32)
                src_word_k0 = b_word_base + k_half * 2048 + packed_n32 * 128
                assert (src_word_k0 * 4) % 16 == 0
                assert ((src_word_k0 + 1024) * 4) % 16 == 0
                tma_smem[0:512] = weights[src_word_k0 : src_word_k0 + 512]
                tma_smem[512:1024] = weights[src_word_k0 + 1024 : src_word_k0 + 1536]

                assert torch.equal(tma_smem, ref_smem)
                assert tma_smem.numel() * 4 == 4096


def test_dynamic_kernel_propagates_w4a8_wave315_options() -> None:
    k_on = MoEDynamicKernelSilu(
        32,
        (128, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        w4a8_n256_tma=True,
        w4a8_l2_multitile=True,
        w4a8_p1_group_n=12,
        w4a8_p2_group_n=8,
        share_input_across_experts=True,
        materialize_intermediate=True,
    )
    assert k_on.materialized_phase1_kernel.use_tma_b is True
    assert k_on.materialized_phase2_kernel.use_tma_b is True
    assert k_on.materialized_phase1_kernel.l2_multitile is True
    assert k_on.materialized_phase1_kernel.p1_group_n == 12
    assert k_on.materialized_phase2_kernel.p2_group_n == 8

    k_off = MoEDynamicKernelSilu(
        32,
        (128, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        w4a8_n256_tma=False,
        w4a8_l2_multitile=False,
        share_input_across_experts=True,
        materialize_intermediate=True,
    )
    assert k_off.materialized_phase1_kernel.use_tma_b is False
    assert k_off.materialized_phase2_kernel.use_tma_b is False
    assert k_off.materialized_phase1_kernel.l2_multitile is False
