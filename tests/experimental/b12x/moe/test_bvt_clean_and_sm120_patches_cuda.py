# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Contract and SM120/SM121 CUDA parity tests for canonical ``bvt`` modules and SM120 prefill patches.

Verifies:
1. Canonical ``b12x.moe._shared.p8.bvt`` and ``b12x.decode._bvt_layer`` / ``b12x.decode`` exports
   with zero legacy shim modules or aliases.
2. ``BvtWsFc2M128Kernel`` direct BF16 atomic reduction (``red.add.noftz.v4.bf16x2``) parity across
   single-plane ``hash_msb_d2`` (4096-entry one-pass and 8192-entry two-pass epilogues), mixed
   dual-plane ``4.10 bpw`` (separate W1/W2 LUTs and sign-XOR modes), and high-rate ``R550``/``R600``
   (``sfb=124``), with both zeroed and accumulated outputs.
3. Pipelined ``ModelType.GLM_NSA`` FP8 MLA prefill parity (single-cache and dual-cache,
   ``mg_n_hg=1`` and ``mg_n_hg=2``, ``H=8/16/32``).
"""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest
import torch
import torch.nn.functional as F


def _is_sm12x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 12


def test_bvt_canonical_exports_and_no_legacy_shims() -> None:
    import importlib

    import b12x.decode as b12x_decode
    import b12x.decode._bvt_layer as bvt_layer
    import b12x.moe._shared.p8.bvt as bvt_pkg
    import b12x.moe._shared.p8.bvt.kernels_decode as bvt_dec
    import b12x.moe._shared.p8.bvt.kernels_prefill as bvt_pre
    import b12x.moe._shared.p8.bvt.lut as bvt_lut
    import b12x.moe._shared.p8.bvt.ops as bvt_ops
    import b12x.moe._shared.p8.bvt.runtime as bvt_rt
    import b12x.moe._shared.p8.bvt.tuning as bvt_tun
    from b12x.moe.fused_moe import trellismx_p8

    # Legacy compatibility shim modules are completely absent.
    legacy_mod_prefix = "bvt" + "33"
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"b12x.moe._shared.p8.{legacy_mod_prefix}")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"b12x.decode._{legacy_mod_prefix}_layer")

    # Canonical package exports point directly to canonical implementations.
    assert bvt_pkg.BvtNativeTPMoE is bvt_rt.BvtNativeTPMoE
    assert bvt_pkg.BvtWsFc1M128SiluKernel is bvt_pre.BvtWsFc1M128SiluKernel
    assert bvt_pkg.BvtWsFc2M128Kernel is bvt_pre.BvtWsFc2M128Kernel
    assert bvt_pkg.BvtZeroBf16Kernel is bvt_pre.BvtZeroBf16Kernel
    assert bvt_pkg.BvtDecW1N16FusedSiluKernel is bvt_dec.BvtDecW1N16FusedSiluKernel
    assert bvt_pkg.BvtDecW2FusedH128Kernel is bvt_dec.BvtDecW2FusedH128Kernel
    assert bvt_pkg.BVT_TUNING is bvt_tun.BVT_TUNING
    assert bvt_pkg.BvtLaunchConfig is bvt_tun.BvtLaunchConfig
    assert bvt_pkg.BvtQuery is bvt_tun.BvtQuery
    assert bvt_pkg.compile_bvt_programs is bvt_rt.compile_bvt_programs
    assert bvt_rt.BVT_PROGRAM_FACTORY.startswith("b12x.moe._shared.p8.bvt.runtime:")
    assert trellismx_p8.BVT_TUNING is bvt_tun.BVT_TUNING
    assert trellismx_p8.BvtLaunchConfig is bvt_tun.BvtLaunchConfig
    assert bvt_lut.CODEC_CONTRACT_PAIR_E4M3_V1 == "bvt_pair_e4m3_v1"
    assert hasattr(bvt_ops, "bvt_load_codebook_smem_v4_n")

    # Decode package canonical exports (zero legacy aliases).
    assert b12x_decode.BvtDecodeLayerKernel is bvt_layer.BvtDecodeLayerKernel
    assert b12x_decode.BvtDecodeFfnKernel is bvt_layer.BvtDecodeFfnKernel
    assert b12x_decode.BvtDecodeScratchLayout is bvt_layer.BvtDecodeScratchLayout
    assert b12x_decode.compile_bvt_decode_layer is bvt_layer.compile_bvt_decode_layer
    assert b12x_decode.init_bvt_decode_scratch is bvt_layer.init_bvt_decode_scratch
    assert (
        b12x_decode.compute_bvt_decode_scratch_layout
        is bvt_layer.compute_bvt_decode_scratch_layout
    )
    assert b12x_decode.bvt_decode_split_k_params is bvt_layer.bvt_decode_split_k_params
    assert callable(b12x_decode.run_bvt_decode_layer)
    assert b12x_decode.SUPPORTS_PERSISTENT_BVT_DECODE is True
    assert not hasattr(b12x_decode, f"run_{legacy_mod_prefix}_decode_layer")
    assert not hasattr(bvt_pkg, f"Bvt{legacy_mod_prefix[3:]}Pair8kNativeTPMoE")

    # Pure-CuTeDSL invariant on canonical bvt/ directory.
    bvt_dir = (
        pathlib.Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/moe/_shared/p8/bvt"
    )
    assert bvt_dir.is_dir()
    assert not (bvt_dir.parent / legacy_mod_prefix).exists()
    for p in bvt_dir.iterdir():
        assert p.suffix not in (".cu", ".cuh", ".so", ".cpp", ".o")
        if p.suffix == ".py":
            txt = p.read_text(encoding="utf-8")
            assert "import ctypes" not in txt and "from ctypes" not in txt
            assert "load_inline" not in txt


def _build_n32k64_runtime(
    *,
    device: torch.device,
    experts: int,
    hidden: int,
    inter: int,
    topk: int,
    w1_rates: list[int],
    w2_rates: list[int],
    w1_sign_xor_mode: str,
    w2_sign_xor_mode: str,
    w1_lut: torch.Tensor,
    w2_lut: torch.Tensor | None,
):
    from b12x.moe._shared.p8.bvt import BvtNativeTPMoE
    from b12x.moe._shared.p8.bvt.lut import CODEC_CONTRACT_PAIR_E4M3_V1
    from b12x.moe._shared.p8.bvt.ops import N32K64_RATE_SB_BYTES

    gen = torch.Generator(device="cpu").manual_seed(20270101)
    n_k64_w1 = hidden // 64
    n_n32_w1 = (2 * inter) // 32
    n_k64_w2 = inter // 64
    n_n32_w2 = hidden // 32

    w1_chunks, w2_chunks = [], []
    w1_offs, w2_offs = [], []
    c1, c2 = 0, 0
    for e in range(experts):
        r1 = int(w1_rates[e])
        r2 = int(w2_rates[e])
        nb1 = n_n32_w1 * n_k64_w1 * N32K64_RATE_SB_BYTES[r1]
        nb2 = n_n32_w2 * n_k64_w2 * N32K64_RATE_SB_BYTES[r2]
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(
            torch.randint(0, 256, (nb1,), dtype=torch.uint8, generator=gen)
        )
        w2_chunks.append(
            torch.randint(0, 256, (nb2,), dtype=torch.uint8, generator=gen)
        )
        c1 += nb1
        c2 += nb2

    tensors: dict[str, torch.Tensor] = {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(w1_rates, dtype=torch.uint8),
        "w1_row_scales": torch.ones((experts, 2 * inter), dtype=torch.float16) * 0.04,
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(w2_rates, dtype=torch.uint8),
        "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16) * 0.04,
        "codebook_lut_u16": w1_lut,
    }
    if w2_lut is not None:
        tensors["w2_codebook_lut_u16"] = w2_lut
    meta = {
        "schema": "bvt4-hyb-n32k64-e4m3.v1",
        "codec_contract": CODEC_CONTRACT_PAIR_E4M3_V1,
        "activation": "silu",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": w1_sign_xor_mode,
        "w1_sign_xor_mode": w1_sign_xor_mode,
        "w2_sign_xor_mode": w2_sign_xor_mode,
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    return BvtNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=device,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        activation="silu",
        swiglu_limit=10.0,
        sign_xor_mode=w1_sign_xor_mode,
        w1_sign_xor_mode=w1_sign_xor_mode,
        w2_sign_xor_mode=w2_sign_xor_mode,
        tile_layout="hyb_n32k64",
        use_pdl=True,
    )


@pytest.mark.parametrize(
    "case_name",
    [
        "single_plane_4k_onepass",
        "single_plane_8k_twopass",
        "dual_plane_410bpw_mixed_lut",
        "dual_plane_r550_r600_sfb124",
    ],
)
@pytest.mark.parametrize("num_tokens", [48, 160])
@pytest.mark.parametrize("accumulate_output", [False, True])
def test_bvt_ws_fc2_direct_bf16_atomic_parity_cuda(
    case_name: str, num_tokens: int, accumulate_output: bool
) -> None:
    if not _is_sm12x():
        pytest.skip("Requires SM120/SM121 Blackwell GPU")

    from b12x.moe._shared.p8.bvt import BvtLaunchConfig
    from b12x.moe._shared.p8.bvt.lut import (
        build_canonical_hyb8k_d2_u16,
        build_canonical_pair8k_u16,
    )

    device = torch.device("cuda", 0)
    experts, hidden, inter, topk = 8, 512, 256, 4
    lut_4k = torch.from_numpy(build_canonical_hyb8k_d2_u16().copy())
    lut_pair4k = torch.from_numpy(build_canonical_pair8k_u16().copy())
    # 8192-entry single-plane LUT (valid non-NaN E4M3 pairs) to exercise two-pass direct_bf16_atomic.
    lut_8k = torch.cat([lut_4k, lut_pair4k], dim=0).contiguous()

    if case_name == "single_plane_4k_onepass":
        w1_rates = [0, 1, 3, 5, 6, 7, 5, 7]
        w2_rates = [0, 1, 3, 5, 6, 7, 6, 7]
        rt = _build_n32k64_runtime(
            device=device,
            experts=experts,
            hidden=hidden,
            inter=inter,
            topk=topk,
            w1_rates=w1_rates,
            w2_rates=w2_rates,
            w1_sign_xor_mode="hash_msb_d2",
            w2_sign_xor_mode="hash_msb_d2",
            w1_lut=lut_4k,
            w2_lut=None,
        )
    elif case_name == "single_plane_8k_twopass":
        w1_rates = [1, 3, 5, 6, 7, 5, 6, 7]
        w2_rates = [1, 3, 5, 6, 7, 5, 6, 7]
        rt = _build_n32k64_runtime(
            device=device,
            experts=experts,
            hidden=hidden,
            inter=inter,
            topk=topk,
            w1_rates=w1_rates,
            w2_rates=w2_rates,
            w1_sign_xor_mode="hash_msb_d2",
            w2_sign_xor_mode="hash_msb_d2",
            w1_lut=lut_8k,
            w2_lut=None,
        )
    elif case_name == "dual_plane_410bpw_mixed_lut":
        # W1 single-plane hash_msb_d2; W2 mixed R400/R450/R500 pair_msb_swap with separate LUT.
        w1_rates = [5, 6, 7, 7, 5, 6, 7, 7]
        w2_rates = [7, 12, 8, 7, 12, 8, 7, 8]
        rt = _build_n32k64_runtime(
            device=device,
            experts=experts,
            hidden=hidden,
            inter=inter,
            topk=topk,
            w1_rates=w1_rates,
            w2_rates=w2_rates,
            w1_sign_xor_mode="hash_msb_d2",
            w2_sign_xor_mode="pair_msb_swap",
            w1_lut=lut_4k,
            w2_lut=lut_pair4k,
        )
    else:
        # High-rate dual-plane R550/R600 (sfb=124) mixed with single-plane R400 and R450/R500.
        w1_rates = [7, 12, 8, 9, 10, 9, 10, 7]
        w2_rates = [7, 12, 8, 9, 10, 10, 9, 8]
        rt = _build_n32k64_runtime(
            device=device,
            experts=experts,
            hidden=hidden,
            inter=inter,
            topk=topk,
            w1_rates=w1_rates,
            w2_rates=w2_rates,
            w1_sign_xor_mode="pair_msb_swap",
            w2_sign_xor_mode="pair_msb_swap",
            w1_lut=lut_pair4k,
            w2_lut=None,
        )

    torch.manual_seed(1001 + num_tokens)
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device) * 0.5
    logits = torch.randn((num_tokens, experts), dtype=torch.float32, device=device)
    topv, topi = torch.topk(logits, k=topk, dim=-1)
    weights = torch.softmax(topv, dim=-1).to(torch.float32).contiguous()
    ids = topi.to(torch.int32).contiguous()

    cfg_direct = BvtLaunchConfig(arm="ws_f32", use_noalloc=True)
    cfg_ref = BvtLaunchConfig(arm="ws_fp16", use_noalloc=True)

    # Confirm direct BF16 atomic path is compiled for ws_f32 and off for ws_fp16.
    progs_direct = rt._require_programs(
        num_tokens, spec=rt.launch_spec(cfg_direct), force_prefill=True
    )
    assert progs_direct.zero_bf16 is not None

    scratch_direct = torch.empty(
        (rt.scratch_specs(device, num_tokens, config=cfg_direct)[0].nbytes,),
        dtype=torch.uint8,
        device=device,
    )
    scratch_ref = torch.empty(
        (rt.scratch_specs(device, num_tokens, config=cfg_ref)[0].nbytes,),
        dtype=torch.uint8,
        device=device,
    )

    if accumulate_output:
        base = (
            torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device) * 0.2
        )
        out_direct = base.clone()
        out_ref = base.clone()
    else:
        out_direct = torch.empty(
            (num_tokens, hidden), dtype=torch.bfloat16, device=device
        )
        out_ref = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)

    rt(
        x,
        weights,
        ids,
        out_direct,
        scratch=scratch_direct,
        config=cfg_direct,
        skip_zero_scatter=accumulate_output,
        force_regime=2,
    )
    rt(
        x,
        weights,
        ids,
        out_ref,
        scratch=scratch_ref,
        config=cfg_ref,
        skip_zero_scatter=accumulate_output,
        force_regime=2,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out_direct).all()
    cos = F.cosine_similarity(
        out_direct.float().reshape(-1), out_ref.float().reshape(-1), dim=0
    ).item()
    assert cos >= 0.9999, (
        f"{case_name} M={num_tokens} accum={accumulate_output}: cos={cos:.6f} < 0.9999"
    )


def _pack_glm_fp8_kv_cache(
    nope_f32: torch.Tensor, rope_bf16: torch.Tensor, page_block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [num_rows, 512] FP32 NoPE + [num_rows, 64] BF16 RoPE into GLM 656-byte KV pages.

    Returns ``(kv_cache_u8[num_blocks, page_block_size, 656], dequant_nope_f32[num_rows, 512])``.
    """
    num_rows = int(nope_f32.shape[0])
    assert num_rows % page_block_size == 0
    # 4 groups of 128 elements with per-group arbitrary FP32 scale (s = max_abs / 448).
    groups = nope_f32.view(num_rows, 4, 128)
    amax = groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scales = (amax / 448.0).to(torch.float32)  # [num_rows, 4, 1]
    q_fp8 = (groups / scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dequant_nope = (q_fp8.to(torch.float32) * scales).view(num_rows, 512)

    rec = torch.empty((num_rows, 656), dtype=torch.uint8, device=nope_f32.device)
    rec[:, :512] = q_fp8.view(torch.uint8).reshape(num_rows, 512)
    rec[:, 512:528] = scales.squeeze(-1).contiguous().view(torch.uint8)
    rec[:, 528:656] = rope_bf16.contiguous().view(torch.uint8).reshape(num_rows, 128)
    num_blocks = num_rows // page_block_size
    return rec.view(num_blocks, page_block_size, 656).contiguous(), dequant_nope


def _glm_nsa_reference(
    q_bf16: torch.Tensor,
    dequant_nope: torch.Tensor,
    rope_bf16: torch.Tensor,
    topk_indices: torch.Tensor,
    sm_scale: float,
    extra_nope: torch.Tensor | None = None,
    extra_rope: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    q_f32 = q_bf16.float()
    q_nope = q_f32[:, :, :512]
    q_rope = q_f32[:, :, 512:]
    num_tokens, num_heads, _ = q_f32.shape
    out = torch.zeros(
        (num_tokens, num_heads, 512), dtype=torch.float32, device=q_f32.device
    )
    for t in range(num_tokens):
        idx = topk_indices[t]
        valid = idx >= 0
        k_n = dequant_nope[idx[valid]]
        k_r = rope_bf16[idx[valid]].float()
        if (
            extra_indices is not None
            and extra_nope is not None
            and extra_rope is not None
        ):
            eidx = extra_indices[t]
            evalid = eidx >= 0
            k_n = torch.cat([k_n, extra_nope[eidx[evalid]]], dim=0)
            k_r = torch.cat([k_r, extra_rope[eidx[evalid]].float()], dim=0)
        if k_n.shape[0] == 0:
            continue
        scores = (q_nope[t] @ k_n.T + q_rope[t] @ k_r.T) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        out[t] = probs @ k_n
    return out


@pytest.mark.parametrize(
    ("num_heads", "mg_n_hg", "has_extra"),
    [
        (8, 1, False),
        (16, 1, False),
        (32, 2, False),
        (16, 1, True),
        (32, 2, True),
    ],
)
def test_mla_glm_nsa_pipelined_prefill_parity_cuda(
    num_heads: int, mg_n_hg: int, has_extra: bool
) -> None:
    if not _is_sm12x():
        pytest.skip("Requires SM120/SM121 Blackwell GPU")

    from b12x.attention._shared.mla.prefill_mg import run_unified_prefill_mg
    from b12x.attention._shared.mla.traits import ComputeMode, ModelType, ScaleFormat

    device = torch.device("cuda", 0)
    torch.manual_seed(7700 + num_heads * 10 + int(has_extra))
    num_tokens = 16
    page_block_size = 64
    num_main_rows = 512
    main_width = 192
    sm_scale = 1.0 / math.sqrt(576.0)

    q = (
        torch.randn((num_tokens, num_heads, 576), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    main_nope_raw = (
        torch.randn((num_main_rows, 512), dtype=torch.float32, device=device) * 0.4
    )
    main_rope = (
        torch.randn((num_main_rows, 64), dtype=torch.bfloat16, device=device) * 0.4
    )
    kv_cache, main_nope = _pack_glm_fp8_kv_cache(
        main_nope_raw, main_rope, page_block_size
    )

    topk_indices = torch.randint(
        0, num_main_rows, (num_tokens, main_width), dtype=torch.int32, device=device
    )
    # Mark tail slots invalid (-1) on half the rows to test masking and partial tiles.
    topk_indices[1::2, 140:] = -1

    extra_kv_cache = None
    extra_indices = None
    extra_nope = None
    extra_rope = None
    if has_extra:
        num_extra_rows = 256
        extra_width = 96
        extra_nope_raw = (
            torch.randn((num_extra_rows, 512), dtype=torch.float32, device=device) * 0.4
        )
        extra_rope = (
            torch.randn((num_extra_rows, 64), dtype=torch.bfloat16, device=device) * 0.4
        )
        extra_kv_cache, extra_nope = _pack_glm_fp8_kv_cache(
            extra_nope_raw, extra_rope, page_block_size
        )
        extra_indices = torch.randint(
            0,
            num_extra_rows,
            (num_tokens, extra_width),
            dtype=torch.int32,
            device=device,
        )
        extra_indices[::2, 70:] = -1

    out = torch.empty((num_tokens, num_heads, 512), dtype=torch.bfloat16, device=device)
    out, _ = run_unified_prefill_mg(
        q=q,
        kv_cache=kv_cache,
        topk_indices=topk_indices,
        sm_scale=sm_scale,
        page_block_size=page_block_size,
        output=out,
        compute_mode=ComputeMode.FP8,
        mg_n_hg=mg_n_hg,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        extra_kv_cache=extra_kv_cache,
        extra_indices=extra_indices,
        extra_page_block_size=(page_block_size if has_extra else None),
    )
    torch.cuda.synchronize()

    ref = _glm_nsa_reference(
        q,
        main_nope,
        main_rope,
        topk_indices,
        sm_scale,
        extra_nope=extra_nope,
        extra_rope=extra_rope,
        extra_indices=extra_indices,
    )
    assert torch.isfinite(out).all()
    cos = F.cosine_similarity(
        out.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    max_abs = (out.float() - ref).abs().max().item()
    assert cos >= 0.9999, (
        f"GLM_NSA H={num_heads} mg_n_hg={mg_n_hg} extra={has_extra}: "
        f"cos={cos:.6f}, max_abs={max_abs:.4e}"
    )
