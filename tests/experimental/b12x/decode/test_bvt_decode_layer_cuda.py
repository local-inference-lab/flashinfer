# SPDX-License-Identifier: Apache-2.0
"""Comprehensive numerical parity, tail-64, variant, CUDA-graph & 2-GPU P2P tests for BVT decode.

Authors / Contributors:
    Derek Yates, Brandon M. Music, Jeremy Blankenship,
    Peter Charles Seelman, Martin Vit
"""

from __future__ import annotations

import importlib
import os
import pathlib
import socket
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import b12x.decode as b12x_decode
from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce
from b12x.decode import (
    BvtDecodeFfnKernel,
    BvtDecodeLayerKernel,
    BvtDecodeScratchLayout,
    DecodeLayerQuery,
    EPILOGUE_COLLAPSE_FINAL_NORM,
    EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    EPILOGUE_POST_ONLY,
    SUPPORTS_PERSISTENT_BVT_DECODE,
    compile_bvt_decode_layer,
    compile_trellismx_decode_post_ffn,
    compile_trellismx_decode_pre_ffn,
    compute_bvt_decode_scratch_layout,
    decode_channel_sentinel_params,
    init_bvt_decode_scratch,
    init_trellismx_decode_scratch,
    is_supported,
    mhc_fn_sinkhorn_reference,
    mhc_post_contract_norm_reference,
    plan_decode_layer,
    resolve_tile_ar_transport,
    run_bvt_decode_layer,
    tile_ar_bank_geometry,
)
from b12x.moe._shared.p8.bvt import BvtNativeTPMoE
from b12x.moe._shared.p8.bvt.lut import build_canonical_hyb8k_d2_u16
from b12x.moe._shared.p8.bvt.ops import (
    N32K64_DEFAULT_SBITS_PACKED,
    N32K64_RATE_IDS,
    N32K64_RATE_KSTEP,
    N32K64_RATE_SB_BYTES,
    n32k64_win_bits,
)


# ---------------------------------------------------------------------------
# Environment Helpers
# ---------------------------------------------------------------------------


def _require_sm120(min_gpus: int = 1) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if torch.cuda.device_count() < min_gpus:
        pytest.skip(f"Requires >= {min_gpus} GPUs, found {torch.cuda.device_count()}")
    major, _ = torch.cuda.get_device_capability(0)
    if major != 12:
        pytest.skip(f"Requires SM120+ Blackwell GPU, found SM{major}x")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# Exact Pure-PyTorch / NumPy Reference for HYB-E4M3 (hyb_n32k64) & Decode Layer
# ---------------------------------------------------------------------------

_E4M3_BYTE_TO_F32 = (
    torch.arange(256, dtype=torch.uint8)
    .view(torch.float8_e4m3fn)
    .to(torch.float32)
    .numpy()
)


def _hadamard_matrix_f32(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(float(n))).astype(np.float32)


_H128 = _hadamard_matrix_f32(128)
_H64 = _hadamard_matrix_f32(64)


def _k32_perm_128(x_128: np.ndarray) -> np.ndarray:
    """Exact K32_PERM matching b3_k32_perm_warp4 & _mhc_norm.py bvt_h128_k32perm_mxfp8_warp8."""
    v = x_128.reshape(*x_128.shape[:-1], 32, 4)
    out = np.empty_like(v)
    for lane in range(32):
        block = lane >> 3
        word = lane & 7
        src_lo = (block << 3) | (word & 4) | ((word & 1) ^ ((word >> 2) & 1))
        src_hi = src_lo | 2
        if (word & 2) == 0:
            out[..., lane, 0] = v[..., src_lo, 0]
            out[..., lane, 1] = v[..., src_lo, 1]
            out[..., lane, 2] = v[..., src_hi, 0]
            out[..., lane, 3] = v[..., src_hi, 1]
        else:
            out[..., lane, 0] = v[..., src_lo, 2]
            out[..., lane, 1] = v[..., src_lo, 3]
            out[..., lane, 2] = v[..., src_hi, 2]
            out[..., lane, 3] = v[..., src_hi, 3]
    return out.reshape(x_128.shape)


def _decode_bvt_hyb_n32k64_plane_py(
    raw_bytes: np.ndarray,
    *,
    n_n32: int,
    n_k64: int,
    sb_bytes: int,
    plane_off: int,
    plane_rate: int,
    lut_u16: np.ndarray,
    sign_xor_mode: str,
    rate_s_bits_packed: int,
) -> np.ndarray:
    k_step = N32K64_RATE_KSTEP[plane_rate]
    win_bits = n32k64_win_bits(plane_rate, rate_s_bits_packed)
    win_mask = np.uint32((1 << win_bits) - 1)
    n_words = N32K64_RATE_SB_BYTES[plane_rate] // 128  # uint32 words per lane (3..8)
    bb_hi = 16 if (k_step & 1) != 0 else 0

    sb_all = raw_bytes.view(np.uint32).reshape(n_n32, n_k64, sb_bytes // 4)
    w_off = plane_off // 4
    sb_u32 = sb_all[:, :, w_off : w_off + n_words * 32]
    lane_w = np.empty((n_n32, n_k64, 32, n_words), dtype=np.uint32)
    if n_words == 3:
        lane_w[:, :, :, 0:2] = sb_u32[:, :, 0:64].reshape(n_n32, n_k64, 32, 2)
        lane_w[:, :, :, 2] = sb_u32[:, :, 64:96]
    elif n_words == 4:
        lane_w[:, :, :, 0:4] = sb_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
    elif n_words == 5:
        lane_w[:, :, :, 0:4] = sb_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4] = sb_u32[:, :, 128:160]
    elif n_words == 6:
        lane_w[:, :, :, 0:4] = sb_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:6] = sb_u32[:, :, 128:192].reshape(n_n32, n_k64, 32, 2)
    elif n_words == 7:
        lane_w[:, :, :, 0:4] = sb_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:6] = sb_u32[:, :, 128:192].reshape(n_n32, n_k64, 32, 2)
        lane_w[:, :, :, 6] = sb_u32[:, :, 192:224]
    else:
        lane_w[:, :, :, 0:4] = sb_u32[:, :, 0:128].reshape(n_n32, n_k64, 32, 4)
        lane_w[:, :, :, 4:8] = sb_u32[:, :, 128:256].reshape(n_n32, n_k64, 32, 4)

    lanes = np.arange(32, dtype=np.int64)
    src_lanes = (lanes & 0x1C) | ((lanes + 1) & 3)

    # Halo assembly matching bvt_halo_n32k64_const verbatim!
    if n_words == 3:
        w0, w1, w2 = lane_w[..., 0], lane_w[..., 1], lane_w[..., 2]
        ab0 = (w0 & 0xFFFF) | ((w1 >> 16) << 16)
        halo_ab = ab0[:, :, src_lanes]
        a1 = (w1 & 0xFFFF) | ((halo_ab & 0xFFFF) << 16)
        halo_b = halo_ab >> 16
        sl_a = [w0, a1]
        sl_b = [w1, w2, halo_b]
    elif n_words == 4:
        w0, w1, w2, w3 = (lane_w[..., i] for i in range(4))
        ab0 = (w0 & 0xFFFF) | ((w2 & 0xFFFF) << 16)
        halo_ab = ab0[:, :, src_lanes]
        sl_a = [w0, w1, halo_ab & 0xFFFF]
        sl_b = [w2, w3, halo_ab >> 16]
    elif n_words == 5:
        w0, w1, w2, w3, w4 = (lane_w[..., i] for i in range(5))
        ab0 = (w0 & 0xFFFF) | ((w2 >> 16) << 16)
        halo_ab = ab0[:, :, src_lanes]
        a2 = (w2 & 0xFFFF) | ((halo_ab & 0xFFFF) << 16)
        sl_a = [w0, w1, a2]
        sl_b = [w2, w3, w4, halo_ab >> 16]
    elif n_words == 6:
        w0, w1, w2, w3, w4, w5 = (lane_w[..., i] for i in range(6))
        ab0 = (w0 & 0xFFFF) | ((w3 & 0xFFFF) << 16)
        halo_ab = ab0[:, :, src_lanes]
        sl_a = [w0, w1, w2, halo_ab & 0xFFFF]
        sl_b = [w3, w4, w5, halo_ab >> 16]
    elif n_words == 7:
        w0, w1, w2, w3, w4, w5, w6 = (lane_w[..., i] for i in range(7))
        ab0 = (w0 & 0xFFFF) | ((w3 >> 16) << 16)
        halo_ab = ab0[:, :, src_lanes]
        a3 = (w3 & 0xFFFF) | ((halo_ab & 0xFFFF) << 16)
        sl_a = [w0, w1, w2, a3]
        sl_b = [w3, w4, w5, w6, halo_ab >> 16]
    else:
        w0, w1, w2, w3, w4, w5, w6, w7 = (lane_w[..., i] for i in range(8))
        ab0 = (w0 & 0xFFFF) | ((w4 & 0xFFFF) << 16)
        halo_ab = ab0[:, :, src_lanes]
        sl_a = [w0, w1, w2, w3, halo_ab & 0xFFFF]
        sl_b = [w4, w5, w6, w7, halo_ab >> 16]

    def _decode_slice(sl: list[np.ndarray], base_bit: int) -> np.ndarray:
        out_blk = np.empty((n_n32, n_k64, 32, 32), dtype=np.float32)
        lut_entries = len(lut_u16)
        for ni in range(4):
            for pi in range(4):
                p_idx = ni * 4 + pi
                bpos = base_bit + p_idx * k_step
                wi = bpos >> 5
                sh = bpos & 31
                if sh == 0:
                    win = sl[wi]
                elif sh + win_bits <= 32:
                    win = sl[wi] >> np.uint32(sh)
                else:
                    win = (sl[wi] >> np.uint32(sh)) | (sl[wi + 1] << np.uint32(32 - sh))
                idx = (win & win_mask).astype(np.uint64)
                h = (
                    (idx * np.uint64(0x61C86A4D) + np.uint64(0x85EBCA6B))
                    & np.uint64(0xFFFFFFFF)
                ).astype(np.uint32)
                if sign_xor_mode == "pair_msb_swap":
                    eff_entries = 2048 if lut_entries >= 4096 else lut_entries
                    lb = eff_entries.bit_length() - 1
                    sr = 29 - lb
                    lut_idx = (h >> np.uint32(sr)) & np.uint32(eff_entries - 1)
                    q = lut_u16[lut_idx].astype(np.uint32)
                    swap = (h & np.uint32(0x20000000)) != 0
                    q_sw = ((q & 0xFF) << 8) | (q >> 8)
                    q = np.where(swap, q_sw, q)
                else:
                    lb = lut_entries.bit_length() - 1
                    sr = 30 - lb
                    lut_idx = (h >> np.uint32(sr)) & np.uint32(lut_entries - 1)
                    q = lut_u16[lut_idx].astype(np.uint32)
                sgn0 = ((h >> np.uint32(30)) & np.uint32(1)) << np.uint32(7)
                sgn1 = ((h >> np.uint32(31)) & np.uint32(1)) << np.uint32(7)
                b0 = ((q & np.uint32(0xFF)) ^ sgn0).astype(np.uint8)
                b1 = (((q >> np.uint32(8)) & np.uint32(0xFF)) ^ sgn1).astype(np.uint8)
                f0 = _E4M3_BYTE_TO_F32[b0]
                f1 = _E4M3_BYTE_TO_F32[b1]
                f0_rt = f0.reshape(n_n32, n_k64, 8, 4)
                f1_rt = f1.reshape(n_n32, n_k64, 8, 4)
                row_slice = slice(ni * 8, (ni + 1) * 8)
                half_off = (pi // 2) * 16
                sub_off = (pi % 2) * 2
                for t4 in range(4):
                    c_base = half_off + t4 * 4 + sub_off
                    out_blk[:, :, row_slice, c_base] = f0_rt[:, :, :, t4]
                    out_blk[:, :, row_slice, c_base + 1] = f1_rt[:, :, :, t4]
        return out_blk

    a_blk = _decode_slice(sl_a, 0)
    b_blk = _decode_slice(sl_b, bb_hi)
    full = np.concatenate([a_blk, b_blk], axis=-1)
    return full.transpose(0, 2, 1, 3).reshape(n_n32 * 32, n_k64 * 64)


def _decode_bvt_hyb_n32k64_expert_py(
    codes_u8: torch.Tensor,
    offset: int,
    rate: int,
    row_scales_f16: torch.Tensor,
    lut_u16: np.ndarray,
    *,
    rows: int,
    cols: int,
    sign_xor_mode: str = "hash_msb_d2",
    rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
) -> np.ndarray:
    """Exact bit-accurate NumPy decoder for single-plane & Vernier dual-plane {8,9,10,12} HYB-N32K64."""
    from b12x.moe._shared.p8.bvt.ops import dual2_plane_params, is_dual2_rate

    sb_bytes = N32K64_RATE_SB_BYTES[rate]
    n_n32 = rows // 32
    n_k64 = cols // 64
    raw_bytes = (
        codes_u8.detach().cpu().numpy()[offset : offset + n_n32 * n_k64 * sb_bytes]
    )
    r_hi, r_lo, lo_off, _, lo_scale = dual2_plane_params(rate, "hyb_n32k64")
    mat = _decode_bvt_hyb_n32k64_plane_py(
        raw_bytes,
        n_n32=n_n32,
        n_k64=n_k64,
        sb_bytes=sb_bytes,
        plane_off=0,
        plane_rate=r_hi,
        lut_u16=lut_u16[:2048] if sign_xor_mode == "pair_msb_swap" else lut_u16,
        sign_xor_mode=sign_xor_mode,
        rate_s_bits_packed=rate_s_bits_packed,
    )
    if is_dual2_rate(rate):
        mat_lo = _decode_bvt_hyb_n32k64_plane_py(
            raw_bytes,
            n_n32=n_n32,
            n_k64=n_k64,
            sb_bytes=sb_bytes,
            plane_off=lo_off,
            plane_rate=r_lo,
            lut_u16=lut_u16[2048:4096],
            sign_xor_mode=sign_xor_mode,
            rate_s_bits_packed=rate_s_bits_packed,
        )
        mat = mat + np.float32(lo_scale) * mat_lo
    scales = row_scales_f16.detach().cpu().float().numpy().reshape(rows, 1)
    return mat * scales


def _quantize_mxfp8_linear_weight(w_f32: torch.Tensor):
    """Quantize [N, K] FP32 weight -> (w_e4m3_u8 [N, K], sf_mma_u8, deq_f32 [N, K])."""
    n, k = w_f32.shape
    device = w_f32.device
    blocks = w_f32.reshape(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    req = (amax / 448.0).clamp(min=2.0**-126)
    exp = torch.ceil(torch.log2(req)).to(torch.int32).clamp(-126, 127)
    sf_u8 = torch.where(amax == 0, torch.full_like(exp, 127), exp + 127).to(torch.uint8)
    scale = torch.pow(2.0, (sf_u8.to(torch.int32) - 127).to(torch.float32)).unsqueeze(
        -1
    )
    q_f8 = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w_u8 = q_f8.view(torch.uint8).reshape(n, k).contiguous()
    deq = (q_f8.to(torch.float32) * scale).reshape(n, k)

    k_sf = k // 32
    n_pad = ((n + 127) // 128) * 128
    k_pad = ((k_sf + 3) // 4) * 4
    sf_pad = torch.full((n_pad, k_pad), 127, dtype=torch.uint8, device=device)
    sf_pad[:n, :k_sf] = sf_u8
    sf_mma = (
        sf_pad.reshape(n_pad // 128, 4, 32, k_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )
    return w_u8, sf_mma, deq


def _quantize_mxfp8_activations_ref(x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    blocks = x.to(torch.float32).reshape(-1, 32)
    amax = blocks.abs().amax(dim=-1)
    req = (amax / 448.0).clamp(min=2.0**-126)
    exp = torch.ceil(torch.log2(req)).to(torch.int32).clamp(-126, 127)
    sf_byte = torch.where(amax == 0, torch.full_like(exp, 127), exp + 127)
    scale = torch.pow(2.0, (sf_byte - 127).to(torch.float32)).unsqueeze(-1)
    q_f8 = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q_f8.to(torch.float32) * scale).reshape(orig_shape)


def _inv_rope_ref(
    attn_out: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    local_groups: int,
    group_width: int,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
) -> torch.Tensor:
    m = attn_out.shape[0]
    heads_per_group = group_width // head_dim
    x = (
        attn_out.to(torch.float32)
        .reshape(m, local_groups, heads_per_group, head_dim)
        .clone()
    )
    half = rope_dim // 2
    cs = cos_sin[positions]
    cos_v = cs[:, :half].reshape(m, 1, 1, half)
    sin_v = cs[:, half : 2 * half].reshape(m, 1, 1, half)
    x_rope = x[..., nope_dim:]
    x0 = x_rope[..., 0::2]
    x1 = x_rope[..., 1::2]
    out = x.clone()
    out[..., nope_dim::2] = x0 * cos_v + x1 * sin_v
    out[..., nope_dim + 1 :: 2] = x1 * cos_v - x0 * sin_v
    return (
        out.to(torch.bfloat16).to(torch.float32).reshape(m, local_groups, group_width)
    )


def _router_topk_ref(
    y_norm: torch.Tensor,
    router_w: torch.Tensor,
    *,
    top_k: int,
    score_func: str = "sigmoid",
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    correction_bias: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = y_norm.to(torch.float32) @ router_w.to(torch.float32).T
    if score_func == "sigmoid":
        scores = torch.sigmoid(logits)
    elif score_func == "softmax":
        scores = torch.softmax(logits, dim=-1)
    else:
        raise ValueError(score_func)
    keys = scores.clone()
    if correction_bias is not None:
        keys = keys + correction_bias.to(torch.float32).unsqueeze(0)
    m, e = scores.shape
    topk_ids = torch.full((m, top_k), -1, dtype=torch.int32, device=y_norm.device)
    topk_w = torch.zeros((m, top_k), dtype=torch.float32, device=y_norm.device)
    valid_m = int(num_valid_tokens.item()) if num_valid_tokens is not None else m
    for r in range(min(m, valid_m)):
        order = sorted(
            range(e), key=lambda idx: (float(keys[r, idx].item()), idx), reverse=True
        )
        chosen = order[:top_k]
        ids_r = torch.tensor(chosen, dtype=torch.int32, device=y_norm.device)
        if score_func == "softmax":
            sel = logits[r, ids_r.to(torch.int64)]
            w_r = torch.softmax(sel, dim=-1) if renormalize else sel
        else:
            w_r = scores[r, ids_r.to(torch.int64)]
            if renormalize:
                w_r = w_r / (w_r.sum() + 1e-20)
        topk_ids[r] = ids_r
        topk_w[r] = w_r * routed_scaling_factor
    return topk_ids, topk_w


_DECODED_EXPERT_CACHE: dict[tuple, np.ndarray] = {}


def _get_decoded_expert_cached(
    codes_u8: torch.Tensor,
    offset: int,
    rate: int,
    row_scales_f16: torch.Tensor,
    lut_u16: np.ndarray,
    *,
    rows: int,
    cols: int,
    sign_xor_mode: str,
) -> np.ndarray:
    key = (
        int(codes_u8.data_ptr()),
        int(row_scales_f16.data_ptr()),
        int(lut_u16.ctypes.data),
        int(offset),
        int(rate),
        int(rows),
        int(cols),
        str(sign_xor_mode),
    )
    mat = _DECODED_EXPERT_CACHE.get(key)
    if mat is None:
        mat = _decode_bvt_hyb_n32k64_expert_py(
            codes_u8,
            offset,
            rate,
            row_scales_f16,
            lut_u16,
            rows=rows,
            cols=cols,
            sign_xor_mode=sign_xor_mode,
        )
        if len(_DECODED_EXPERT_CACHE) > 256:
            _DECODED_EXPERT_CACHE.clear()
        _DECODED_EXPERT_CACHE[key] = mat
    return mat


def _bvt_moe_py_ref(
    y_ffn_norm: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    bvt_tensors: dict[str, torch.Tensor],
    *,
    hidden_size: int,
    inter_local: int,
    apply_h128_in: bool = True,
    apply_h128_mid: bool = True,
    swiglu_limit: float | None = 10.0,
    sign_xor_mode: str = "hash_msb_d2",
    w1_sign_xor_mode: str | None = None,
    w2_sign_xor_mode: str | None = None,
) -> torch.Tensor:
    """Exact pure-PyTorch/NumPy HYB-E4M3 BVT MoE reference (matches H128/H64 + K32_PERM + MXFP8)."""
    device = y_ffn_norm.device
    m = int(y_ffn_norm.shape[0])
    top_k = int(topk_ids.shape[1])
    x = y_ffn_norm.detach().cpu().float().numpy()
    if apply_h128_in:
        x = (x.reshape(m, -1, 128) @ _H128).reshape(m, hidden_size)
    x = _k32_perm_128(x.reshape(m, -1, 128)).reshape(m, hidden_size)
    x_q = _quantize_mxfp8_activations_ref(torch.from_numpy(x)).numpy()

    w1_xor = sign_xor_mode if w1_sign_xor_mode is None else w1_sign_xor_mode
    w2_xor = sign_xor_mode if w2_sign_xor_mode is None else w2_sign_xor_mode
    lut_u16 = bvt_tensors["lut_u16"].detach().cpu().numpy().view(np.uint16)
    w2_lut_u16 = (
        bvt_tensors["w2_lut_u16"].detach().cpu().numpy().view(np.uint16)
        if "w2_lut_u16" in bvt_tensors and bvt_tensors["w2_lut_u16"] is not None
        else lut_u16
    )
    w1_offs = bvt_tensors["w1_offsets"].detach().cpu().numpy()
    w1_rates = bvt_tensors["w1_rates"].detach().cpu().numpy()
    w2_offs = bvt_tensors["w2_offsets"].detach().cpu().numpy()
    w2_rates = bvt_tensors["w2_rates"].detach().cpu().numpy()
    ids_np = topk_ids.detach().cpu().numpy()
    wts_np = topk_w.detach().cpu().float().numpy()

    active = sorted({int(e) for e in ids_np.ravel() if e >= 0})
    w1_mats = {
        e: _get_decoded_expert_cached(
            bvt_tensors["w1_codes"],
            int(w1_offs[e]),
            int(w1_rates[e]),
            bvt_tensors["w1_scales"][e],
            lut_u16,
            rows=2 * inter_local,
            cols=hidden_size,
            sign_xor_mode=w1_xor,
        )
        for e in active
    }
    w2_mats = {
        e: _get_decoded_expert_cached(
            bvt_tensors["w2_codes"],
            int(w2_offs[e]),
            int(w2_rates[e]),
            bvt_tensors["w2_scales"][e],
            w2_lut_u16,
            rows=hidden_size,
            cols=inter_local,
            sign_xor_mode=w2_xor,
        )
        for e in active
    }

    out = np.zeros((m, hidden_size), dtype=np.float32)
    lim = 0.0 if swiglu_limit is None else float(swiglu_limit)
    full_128 = (inter_local // 128) * 128
    has_tail64 = (inter_local % 128) == 64

    for r in range(m):
        for k_idx in range(top_k):
            e = int(ids_np[r, k_idx])
            wk = float(wts_np[r, k_idx])
            if e < 0 or wk == 0.0:
                continue
            gu = w1_mats[e] @ x_q[r]
            g = gu[:inter_local]
            u = gu[inter_local:]
            if lim > 0.0:
                g = np.minimum(g, lim)
                u = np.clip(u, -lim, lim)
            g_clip = np.clip(g, -40.0, 40.0)
            act = (g / (1.0 + np.exp(-g_clip))) * u
            if apply_h128_mid:
                act_h = np.empty_like(act)
                if full_128 > 0:
                    act_h[:full_128] = (
                        act[:full_128].reshape(-1, 128) @ _H128
                    ).reshape(-1)
                if has_tail64:
                    act_h[full_128:] = act[full_128:] @ _H64
                act = act_h
            # K32_PERM over padded 128-element chunks (zero-padded tail64)
            inter_pad = ((inter_local + 127) // 128) * 128
            act_pad = np.zeros((inter_pad,), dtype=np.float32)
            act_pad[:inter_local] = act
            act_perm = _k32_perm_128(act_pad.reshape(-1, 128)).reshape(-1)[:inter_local]
            act_q = _quantize_mxfp8_activations_ref(torch.from_numpy(act_perm)).numpy()
            y = w2_mats[e] @ act_q
            # Cast per-route FC2 to bf16 before weighted combine (matches fc2_routes bf16 buffer)
            y_bf16 = torch.from_numpy(y).to(torch.bfloat16).float().numpy()
            out[r] += wk * y_bf16
    return (
        torch.from_numpy(out).to(device=device, dtype=torch.bfloat16).to(torch.float32)
    )


def _full_bvt_layer_fp32_reference(
    *,
    attn_outs_all: list[torch.Tensor],
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    wo_a_deq_all: list[torch.Tensor],
    wo_b_deq_all: list[torch.Tensor],
    bvt_tensors_all: list[dict[str, torch.Tensor]],
    resid_in: torch.Tensor,
    attn_fn: torch.Tensor,
    attn_scale: torch.Tensor,
    attn_bias: torch.Tensor,
    ffn_norm_w: torch.Tensor,
    ffn_fn: torch.Tensor,
    ffn_scale: torch.Tensor,
    ffn_bias: torch.Tensor,
    next_norm_w: torch.Tensor,
    router_w: torch.Tensor,
    correction_bias: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    sh_gu_deq_all: list[torch.Tensor] | None,
    sh_down_deq_all: list[torch.Tensor] | None,
    hidden_size: int,
    inter_local: int,
    local_groups: int,
    rank_dim: int,
    group_width: int,
    top_k: int,
    apply_h128_in: bool = True,
    apply_h128_mid: bool = True,
    swiglu_limit: float | None = 10.0,
    sign_xor_mode: str = "hash_msb_d2",
    w1_sign_xor_mode: str | None = None,
    w2_sign_xor_mode: str | None = None,
    routed_scaling_factor: float = 1.0,
    epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
    write_stream_mean: bool = False,
    ffn_only: bool = False,
    use_mhc: bool = True,
    max_tokens: int = 16,
) -> dict[str, torch.Tensor | None]:
    m = resid_in.shape[0]
    world_size = len(bvt_tensors_all)
    device = resid_in.device

    if ffn_only:
        resid_mid = resid_in
        y_ffn_norm = attn_out_norm = attn_outs_all[0]
    else:
        use_midm_wo_a = max_tokens > 16
        wo_sum = torch.zeros((m, hidden_size), dtype=torch.float32, device=device)
        for r in range(world_size):
            x_att = _inv_rope_ref(
                attn_outs_all[r],
                positions,
                cos_sin,
                local_groups=local_groups,
                group_width=group_width,
            )
            if use_midm_wo_a:
                x_att = _quantize_mxfp8_activations_ref(x_att)
            wo_tmp_parts = []
            for g in range(local_groups):
                wo_g = x_att[:, g, :] @ wo_a_deq_all[r][g].T
                wo_tmp_parts.append(_quantize_mxfp8_activations_ref(wo_g))
            wo_tmp_q = torch.cat(wo_tmp_parts, dim=-1)
            wo_local = (
                (wo_tmp_q @ wo_b_deq_all[r].T).to(torch.bfloat16).to(torch.float32)
            )
            wo_sum = wo_sum + wo_local
        wo_ar = wo_sum.to(torch.bfloat16)

        attn_pre, attn_post, attn_comb = mhc_fn_sinkhorn_reference(
            resid_in, attn_fn, attn_scale, attn_bias
        )
        attn_mhc = mhc_post_contract_norm_reference(
            wo_ar,
            resid_in,
            attn_post,
            attn_comb,
            attn_pre,
            ffn_norm_w,
            epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        )
        resid_mid = attn_mhc["resid_out"]
        y_ffn_norm = attn_mhc["y_norm"]

    if use_mhc:
        next_pre, ffn_post, ffn_comb = mhc_fn_sinkhorn_reference(
            resid_mid, ffn_fn, ffn_scale, ffn_bias
        )
    else:
        next_pre = ffn_post = ffn_comb = None

    topk_ids, topk_w = _router_topk_ref(
        y_ffn_norm,
        router_w,
        top_k=top_k,
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=routed_scaling_factor,
        correction_bias=correction_bias,
        num_valid_tokens=num_valid_tokens,
    )

    y_q_f32 = _quantize_mxfp8_activations_ref(y_ffn_norm)
    mlp_sum = torch.zeros((m, hidden_size), dtype=torch.float32, device=device)
    for r in range(world_size):
        local_mlp = _bvt_moe_py_ref(
            y_ffn_norm,
            topk_ids,
            topk_w,
            bvt_tensors_all[r],
            hidden_size=hidden_size,
            inter_local=inter_local,
            apply_h128_in=apply_h128_in,
            apply_h128_mid=apply_h128_mid,
            swiglu_limit=swiglu_limit,
            sign_xor_mode=sign_xor_mode,
            w1_sign_xor_mode=w1_sign_xor_mode,
            w2_sign_xor_mode=w2_sign_xor_mode,
        )
        if sh_gu_deq_all is not None and sh_down_deq_all is not None:
            i_sh = sh_down_deq_all[r].shape[1]
            sh_gu = y_q_f32 @ sh_gu_deq_all[r].T
            sh_gate = sh_gu[:, :i_sh]
            sh_up = sh_gu[:, i_sh:]
            sh_act = _quantize_mxfp8_activations_ref(
                sh_gate * torch.sigmoid(sh_gate) * sh_up
            )
            sh_out = (
                (sh_act @ sh_down_deq_all[r].T).to(torch.bfloat16).to(torch.float32)
            )
            local_mlp = (local_mlp + sh_out).to(torch.bfloat16).to(torch.float32)
        mlp_sum = mlp_sum + local_mlp
    mlp_ar = mlp_sum.to(torch.bfloat16)

    if not use_mhc:
        resid_out = (resid_mid.to(torch.float32) + mlp_ar.to(torch.float32)).to(
            torch.bfloat16
        )
        next_y_norm = None
        if epilogue_mode != EPILOGUE_POST_ONLY:
            y_f32 = resid_out.to(torch.float32)
            rstd = torch.rsqrt((y_f32 * y_f32).mean(dim=-1, keepdim=True) + 1e-6)
            next_y_norm = (y_f32 * rstd * next_norm_w.to(torch.float32)).to(
                torch.bfloat16
            )
        return {
            "resid_out": resid_out,
            "next_y_norm": next_y_norm,
            "next_pre_mix": None,
            "stream_mean": None,
            "head_hidden": None,
            "topk_ids": topk_ids,
            "topk_w": topk_w,
            "y_ffn_norm": y_ffn_norm,
        }

    ffn_ref = mhc_post_contract_norm_reference(
        mlp_ar,
        resid_mid,
        ffn_post,
        ffn_comb,
        next_pre,
        next_norm_w,
        epilogue_mode=epilogue_mode,
        write_stream_mean=write_stream_mean,
    )
    return {
        "resid_out": ffn_ref["resid_out"],
        "next_y_norm": ffn_ref["y_norm"],
        "next_pre_mix": next_pre,
        "stream_mean": ffn_ref["stream_mean"],
        "head_hidden": ffn_ref["head_hidden"],
        "topk_ids": topk_ids,
        "topk_w": topk_w,
        "y_ffn_norm": y_ffn_norm,
    }


def _make_synthetic_bvt_weights(
    *,
    experts: int,
    hidden_size: int,
    inter_local: int,
    device: torch.device,
    seed: int,
    sign_xor_mode: str = "hash_msb_d2",
    apply_h128_in: bool = True,
    apply_h128_mid: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Build deterministic mixed-rate (all 6 rates) HYB-E4M3 hyb_n32k64 tensors."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    lut_np = build_canonical_hyb8k_d2_u16().copy()
    lut_u16 = torch.from_numpy(lut_np).to(device=device)

    n_n32_w1 = (2 * inter_local) // 32
    n_k64_w1 = hidden_size // 64
    n_n32_w2 = hidden_size // 32
    n_k64_w2 = inter_local // 64
    rates = [N32K64_RATE_IDS[e % len(N32K64_RATE_IDS)] for e in range(experts)]

    w1_chunks, w2_chunks = [], []
    w1_offs, w2_offs = [], []
    c1 = c2 = 0
    for r in rates:
        sb = N32K64_RATE_SB_BYTES[r]
        nb1 = n_n32_w1 * n_k64_w1 * sb
        nb2 = n_n32_w2 * n_k64_w2 * sb
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), generator=g, dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), generator=g, dtype=torch.uint8))
        c1 += nb1
        c2 += nb2

    w1_scales = (
        (0.0015 + 0.001 * torch.rand((experts, 2 * inter_local), generator=g))
        .to(torch.float16)
        .to(device)
    )
    w2_scales = (
        (0.0015 + 0.001 * torch.rand((experts, hidden_size), generator=g))
        .to(torch.float16)
        .to(device)
    )
    tensors = {
        "w1_codes": torch.cat(w1_chunks).to(device),
        "w1_offsets": torch.tensor(w1_offs, dtype=torch.int64, device=device),
        "w1_rates": torch.tensor(rates, dtype=torch.uint8, device=device),
        "w1_scales": w1_scales,
        "w2_codes": torch.cat(w2_chunks).to(device),
        "w2_offsets": torch.tensor(w2_offs, dtype=torch.int64, device=device),
        "w2_rates": torch.tensor(rates, dtype=torch.uint8, device=device),
        "w2_scales": w2_scales,
        "lut_u16": lut_u16,
    }
    meta = {
        "codebook": "bvt-pair8k-e4m3",
        "alphabet": "e4m3",
        "tile_layout": "hyb_n32k64",
        "sign_xor_mode": sign_xor_mode,
        "rate_ids": "0,1,3,5,6,7",
        "rate_k_step": "3,4,5,6,7,8",
        "rate_s_bits": "11,11,11,10,9,8",
        "gated": "1",
        "activation": "silu",
        "apply_h128_in": "1" if apply_h128_in else "0",
        "apply_h128_mid": "1" if apply_h128_mid else "0",
        "num_experts": str(experts),
        "hidden_size": str(hidden_size),
        "local_intermediate_size": str(inter_local),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    return tensors, meta


def _build_layer_inputs(
    *,
    rank: int,
    m: int,
    hidden_size: int,
    inter_local: int,
    experts: int,
    local_groups: int,
    rank_dim: int,
    group_width: int,
    shared_inter: int,
    device: torch.device,
    sign_xor_mode: str = "hash_msb_d2",
    apply_h128_in: bool = True,
    apply_h128_mid: bool = True,
    has_valid_tokens: bool = False,
    valid_tokens_val: int | None = None,
    duplicate_rows: bool = False,
):
    g_shared = torch.Generator(device=device).manual_seed(42420 + m)
    g_rank = torch.Generator(device=device).manual_seed(90010 + rank * 131 + m)

    resid_in = (
        torch.randn((m, 4, hidden_size), generator=g_shared, device=device) * 0.25
    ).to(torch.bfloat16)
    if duplicate_rows and m > 1:
        resid_in[1:] = resid_in[0:1]
    positions = torch.randint(
        0, 64, (m,), generator=g_shared, device=device, dtype=torch.int64
    )
    if duplicate_rows and m > 1:
        positions[1:] = positions[0]
    cos_sin = (
        torch.randn((128, 64), generator=g_shared, device=device, dtype=torch.float32)
        * 0.5
    )
    attn_fn = (
        torch.randn((24, 4 * hidden_size), generator=g_shared, device=device) * 0.05
    )
    attn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    attn_bias = torch.randn((24,), generator=g_shared, device=device) * 0.1
    ffn_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=g_shared, device=device) * 0.1
    ).to(torch.bfloat16)
    ffn_fn = (
        torch.randn((24, 4 * hidden_size), generator=g_shared, device=device) * 0.05
    )
    ffn_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    ffn_bias = torch.randn((24,), generator=g_shared, device=device) * 0.1
    next_norm_w = (
        1.0 + torch.randn((hidden_size,), generator=g_shared, device=device) * 0.1
    ).to(torch.bfloat16)
    router_w = (
        torch.randn((experts, hidden_size), generator=g_shared, device=device) * 0.008
    ).to(torch.bfloat16)
    # Deterministic well-separated bias over 12 experts covering all 6 rates (0,1,3,5,6,7) x2,
    # while router_w still differentiates scores & weights per token cleanly without 1e-4 tie-flips.
    base_bias = torch.full((experts,), -2.0, dtype=torch.float32, device=device)
    for e_i in range(min(experts, 12)):
        base_bias[e_i] = 2.0 - 0.22 * float(e_i)
    correction_bias = base_bias
    nvt_v = m if valid_tokens_val is None else valid_tokens_val
    num_valid_tokens = (
        torch.tensor([nvt_v], dtype=torch.int32, device=device)
        if has_valid_tokens
        else None
    )

    attn_out = (
        torch.randn((m, local_groups * group_width), generator=g_rank, device=device)
        * 0.25
    ).to(torch.bfloat16)
    if duplicate_rows and m > 1:
        attn_out[1:] = attn_out[0:1]

    wo_a_w_l, wo_a_s_l, wo_a_dq_l = [], [], []
    for _ in range(local_groups):
        qw, sw, dq = _quantize_mxfp8_linear_weight(
            torch.randn((rank_dim, group_width), generator=g_rank, device=device) * 0.05
        )
        wo_a_w_l.append(qw)
        wo_a_s_l.append(sw)
        wo_a_dq_l.append(dq)
    wo_a_w = torch.stack(wo_a_w_l, dim=0).contiguous()
    wo_a_s = torch.stack(wo_a_s_l, dim=0).contiguous()
    wo_a_deq = torch.stack(wo_a_dq_l, dim=0).contiguous()
    wo_b_w, wo_b_s, wo_b_deq = _quantize_mxfp8_linear_weight(
        torch.randn(
            (hidden_size, local_groups * rank_dim), generator=g_rank, device=device
        )
        * 0.05
    )

    sh_gu_w = sh_gu_s = sh_gu_deq = sh_down_w = sh_down_s = sh_down_deq = None
    if shared_inter > 0:
        sh_gu_w, sh_gu_s, sh_gu_deq = _quantize_mxfp8_linear_weight(
            torch.randn(
                (2 * shared_inter, hidden_size), generator=g_rank, device=device
            )
            * 0.04
        )
        sh_down_w, sh_down_s, sh_down_deq = _quantize_mxfp8_linear_weight(
            torch.randn((hidden_size, shared_inter), generator=g_rank, device=device)
            * 0.04
        )

    bvt_tensors, bvt_meta = _make_synthetic_bvt_weights(
        experts=experts,
        hidden_size=hidden_size,
        inter_local=inter_local,
        device=device,
        seed=55500 + rank * 79 + inter_local,
        sign_xor_mode=sign_xor_mode,
        apply_h128_in=apply_h128_in,
        apply_h128_mid=apply_h128_mid,
    )

    return dict(
        attn_out=attn_out,
        resid_in=resid_in,
        positions=positions,
        cos_sin=cos_sin,
        wo_a_w=wo_a_w,
        wo_a_s=wo_a_s,
        wo_a_deq=wo_a_deq,
        wo_b_w=wo_b_w,
        wo_b_s=wo_b_s,
        wo_b_deq=wo_b_deq,
        attn_fn=attn_fn,
        attn_scale=attn_scale,
        attn_bias=attn_bias,
        ffn_norm_w=ffn_norm_w,
        ffn_fn=ffn_fn,
        ffn_scale=ffn_scale,
        ffn_bias=ffn_bias,
        next_norm_w=next_norm_w,
        router_w=router_w,
        correction_bias=correction_bias,
        num_valid_tokens=num_valid_tokens,
        sh_gu_w=sh_gu_w,
        sh_gu_s=sh_gu_s,
        sh_gu_deq=sh_gu_deq,
        sh_down_w=sh_down_w,
        sh_down_s=sh_down_s,
        sh_down_deq=sh_down_deq,
        bvt_tensors=bvt_tensors,
        bvt_meta=bvt_meta,
    )


def _assert_close_cos(
    actual: torch.Tensor,
    ref: torch.Tensor,
    *,
    label: str,
    min_cos: float = 0.999,
    max_rel_l2: float | None = None,
) -> None:
    a = actual.to(torch.float32).reshape(-1)
    b = ref.to(torch.float32).reshape(-1)
    assert torch.isfinite(a).all(), f"{label}: non-finite values"
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    rel_l2 = (a - b).norm().item() / max(b.norm().item(), 1e-6)
    max_diff = (a - b).abs().max().item()
    if max_rel_l2 is None:
        max_rel_l2 = max(0.05, 3.0 * ((2.0 * max(1.0 - min_cos, 0.0)) ** 0.5))
    assert cos >= min_cos and rel_l2 <= max_rel_l2, (
        f"{label}: cos={cos:.6f} (min={min_cos}), rel_l2={rel_l2:.5f} "
        f"(max={max_rel_l2:.5f}), max_diff={max_diff:.5f}"
    )


def _alloc_outputs(
    m: int,
    hidden_size: int,
    device: torch.device,
    *,
    write_stream_mean: bool = False,
    head_hidden: bool = False,
):
    n_pad = ((m + 127) // 128) * 128
    k_pad = ((hidden_size // 32 + 3) // 4) * 4
    return dict(
        resid_out=torch.empty((m, 4, hidden_size), dtype=torch.bfloat16, device=device),
        next_pre_mix=torch.empty((m, 4), dtype=torch.float32, device=device),
        next_y_norm=torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device),
        next_y_fp8=torch.empty((m, hidden_size), dtype=torch.uint8, device=device),
        next_y_sf_rows=torch.empty(
            (m, hidden_size // 32), dtype=torch.uint8, device=device
        ),
        next_y_sf_mma=torch.empty((n_pad * k_pad,), dtype=torch.uint8, device=device),
        stream_mean=torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        if write_stream_mean
        else None,
        head_hidden=torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        if head_hidden
        else None,
    )


def _verify_next_mxfp8(next_y_norm, next_y_fp8, next_y_sf_rows, *, label: str) -> None:
    """Verify emitted next_y_fp8 + next_y_sf_rows dequantizes closely to next_y_norm."""
    m, h = next_y_norm.shape
    fp8_f32 = (
        next_y_fp8.view(torch.float8_e4m3fn).to(torch.float32).reshape(m, h // 32, 32)
    )
    scale = torch.pow(
        2.0, (next_y_sf_rows.to(torch.int32) - 127).to(torch.float32)
    ).unsqueeze(-1)
    deq = (fp8_f32 * scale).reshape(m, h)
    _assert_close_cos(deq, next_y_norm, label=f"{label} next_y_fp8_deq", min_cos=0.998)


# ---------------------------------------------------------------------------
# 1. CPU API Contract, Scratch Layout, Planner & Pure-CuTeDSL Hygiene Tests
# ---------------------------------------------------------------------------


def test_bvt_decode_public_exports_and_pure_cutedsl_hygiene():
    assert SUPPORTS_PERSISTENT_BVT_DECODE is True
    for sym in (
        "BvtDecodeLayerKernel",
        "BvtDecodeFfnKernel",
        "BvtDecodeScratchLayout",
        "compile_bvt_decode_layer",
        "init_bvt_decode_scratch",
        "compute_bvt_decode_scratch_layout",
        "run_bvt_decode_layer",
    ):
        assert hasattr(b12x_decode, sym), f"Missing b12x.decode.{sym}"

    # Verify CompileJob factory string resolution (PR-HBR-1 contract!)
    fn = b12x_decode.compile_bvt_decode_layer
    mod = importlib.import_module(fn.__module__)
    assert getattr(mod, fn.__qualname__) is fn

    # Verify 100% pure CuTeDSL + Python in b12x/decode (no .cu/.so/.o, no ctypes, no INT8 PoC)
    decode_dir = (
        pathlib.Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/decode"
    )
    assert decode_dir.is_dir()
    for p in decode_dir.iterdir():
        assert p.suffix not in (".cu", ".cuh", ".so", ".cpp", ".o"), (
            f"Forbidden binary/C++ file {p}"
        )
        if p.suffix == ".py":
            txt = p.read_text()
            assert (
                ("bvt5" + "_int8") not in txt
                and ("bvt_pair" + "_int8") not in txt
                and ("kernels" + "_int8") not in txt
            )
            assert "load_inline" not in txt


def test_bvt_decode_is_supported_scratch_layout_and_planner():
    _require_sm120(1)
    # Valid SM120 configs (TP=1,2,3,4; TP=2 I=1152; TP=4 I=576 tail-64)
    for ws, inter_l, lg, mt in [
        (1, 1152, 4, 16),
        (2, 1152, 4, 16),
        (2, 1152, 4, 128),
        (3, 768, 3, 64),
        (4, 576, 2, 16),
        (4, 576, 2, 128),
    ]:
        for backend in ("bvt", "bvt_ffn"):
            assert is_supported(
                0,
                hidden_size=5120,
                inter_local=inter_l,
                experts=384,
                top_k=6,
                local_groups=lg,
                rank_dim=1024,
                group_width=4096,
                world_size=ws,
                max_tokens=mt,
                backend=backend,
            )

            k = BvtDecodeLayerKernel(
                hidden_size=5120,
                inter_local=inter_l,
                experts=384,
                top_k=6,
                local_groups=lg,
                rank_dim=1024,
                group_width=4096,
                world_size=ws,
                rank=0,
                max_tokens=mt,
                ffn_only=(backend == "bvt_ffn"),
            )
            layout = k.scratch_layout()
            assert isinstance(layout, BvtDecodeScratchLayout)
            assert layout.sync_bytes > 0 and layout.work_bytes > 0
            assert layout.total_bytes == layout.sync_bytes + layout.work_bytes
            assert layout.sync_bytes % 256 == 0 and layout.work_bytes % 256 == 0
            for sync_field in (
                "sync_cnt_off",
                "sync_sense_off",
                "sync_tree_off",
                "epoch_word_off",
                "wo_splitk_flags_off",
                "wo_tile_ready_off",
                "fn0_arrive_off",
                "fn1_arrive_off",
                "router_counter_off",
                "sh_fc1_splitk_flags_off",
                "fc1_splitk_flags_off",
                "fc2_tile_arrive_off",
                "mlp_tile_pushed_off",
                "ffn_dag_ctrl_off",
                "fc1_exp_cnt_off",
                "fc1_exp_sense_off",
            ):
                off = getattr(layout, sync_field)
                assert 0 <= off < layout.sync_bytes, (
                    f"{sync_field}={off} >= sync_bytes={layout.sync_bytes}"
                )

            # Check init_bvt_decode_scratch zeroes [0..sync_bytes) without touching work
            buf = torch.full((layout.total_bytes,), 0xAB, dtype=torch.uint8)
            init_bvt_decode_scratch(buf, layout)
            assert (buf[: layout.sync_bytes] == 0).all()
            assert (buf[layout.sync_bytes :] == 0xAB).all()

            q = DecodeLayerQuery(
                hidden_size=5120,
                inter_local=inter_l,
                experts=384,
                top_k=6,
                local_groups=lg,
                rank_dim=1024,
                group_width=4096,
                world_size=ws,
                max_tokens=mt,
                backend=backend,
            )
            plan = plan_decode_layer(q)
            assert plan.query.backend == backend
            assert plan.component_id == "moe.decode"
            assert plan.contract is not None

    # Invalid configs must be cleanly rejected
    assert not is_supported(
        0,
        hidden_size=5120,
        inter_local=96,
        world_size=2,
        max_tokens=16,
        backend="bvt",
    )
    assert not is_supported(
        0,
        hidden_size=5120,
        inter_local=1152,
        world_size=2,
        max_tokens=256,
        backend="bvt",
    )
    assert not is_supported(
        0,
        hidden_size=5120,
        inter_local=1152,
        world_size=8,
        max_tokens=16,
        backend="bvt",
    )


# ---------------------------------------------------------------------------
# 2. CUDA Parity: SmallM (M=1,2,4,8,16 + Dual-Row + 4W-QMMA) & MidM (M=17,32,64,128)
#    for BOTH TP=2 (I_local=1152) AND TP=4 (I_local=576 tail-64)!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "inter_local,local_groups,max_tokens,batch_sizes",
    [
        (1152, 4, 16, [1, 2, 4, 8, 16]),  # TP=2 SmallM
        (576, 4, 16, [1, 2, 4, 8, 16]),  # TP=4 tail-64 SmallM
        (1152, 4, 128, [17, 32, 64, 128]),  # TP=2 MidM
        (576, 4, 128, [17, 32, 64, 128]),  # TP=4 tail-64 MidM
    ],
)
def test_bvt_decode_layer_parity_smallm_midm_tp2_tp4_cuda(
    inter_local: int,
    local_groups: int,
    max_tokens: int,
    batch_sizes: list[int],
):
    _require_sm120(1)
    dev = torch.device("cuda:0")
    hidden_size = 5120
    experts = 384
    top_k = 6

    runner = compile_bvt_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=1024,
        group_width=4096,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        swiglu_limit=10.0,
        has_valid_tokens=True,
    )
    scratch = torch.empty((runner.layout.total_bytes,), dtype=torch.uint8, device=dev)

    # Also build 3-stage PDL reference runners on I=1152 & I=576 for direct cross-check!
    pre_runner = compile_trellismx_decode_pre_ffn(
        0,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=1024,
        group_width=4096,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        p8_input_mode="bvt32_h128",
        has_valid_tokens=True,
    )
    post_runner = compile_trellismx_decode_post_ffn(
        0,
        hidden_size=hidden_size,
        local_groups=local_groups,
        rank_dim=1024,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        fp16_route_output=True,
        v9_direct_fp16=True,
    )
    t_scratch = torch.empty(
        (pre_runner.layout.total_bytes,), dtype=torch.uint8, device=dev
    )

    # Build one shared BVT weight set (all 6 rates) per geometry
    bvt_tensors, bvt_meta = _make_synthetic_bvt_weights(
        experts=experts,
        hidden_size=hidden_size,
        inter_local=inter_local,
        device=dev,
        seed=77000 + inter_local,
    )
    p8_tensors = {
        "w1_codes": bvt_tensors["w1_codes"],
        "w1_expert_offsets": bvt_tensors["w1_offsets"],
        "w1_expert_rates": bvt_tensors["w1_rates"],
        "w1_row_scales": bvt_tensors["w1_scales"],
        "w2_codes": bvt_tensors["w2_codes"],
        "w2_expert_offsets": bvt_tensors["w2_offsets"],
        "w2_expert_rates": bvt_tensors["w2_rates"],
        "w2_row_scales": bvt_tensors["w2_scales"],
        "codebook_lut_u16": bvt_tensors["lut_u16"],
    }
    bvt_moe = BvtNativeTPMoE(
        p8_tensors,
        bvt_meta,
        layer=0,
        tp_rank=0,
        world_size=1,
        device=dev,
        topk=top_k,
        hidden=hidden_size,
        intermediate=inter_local,
        swiglu_limit=10.0,
    )

    for m in batch_sizes:
        # Also test forced duplicate-token routing at M=2 (g_cnt=2 dual-row) & M=4 (g_cnt=4 4W-QMMA)
        dup_modes = [False, True] if (max_tokens <= 16 and m in (2, 4)) else [False]
        for dup in dup_modes:
            d = _build_layer_inputs(
                rank=0,
                m=m,
                hidden_size=hidden_size,
                inter_local=inter_local,
                experts=experts,
                local_groups=local_groups,
                rank_dim=1024,
                group_width=4096,
                shared_inter=0,
                device=dev,
                has_valid_tokens=True,
                duplicate_rows=dup,
            )
            d["bvt_tensors"] = bvt_tensors
            init_bvt_decode_scratch(scratch, runner.layout)
            out = _alloc_outputs(m, hidden_size, dev)

            runner(
                attn_out=d["attn_out"],
                resid_in=d["resid_in"],
                resid_out=out["resid_out"],
                w1_codes=bvt_tensors["w1_codes"],
                w1_offsets=bvt_tensors["w1_offsets"],
                w1_rates=bvt_tensors["w1_rates"],
                w1_scales=bvt_tensors["w1_scales"],
                w2_codes=bvt_tensors["w2_codes"],
                w2_offsets=bvt_tensors["w2_offsets"],
                w2_rates=bvt_tensors["w2_rates"],
                w2_scales=bvt_tensors["w2_scales"],
                lut_u16=bvt_tensors["lut_u16"],
                router_w=d["router_w"],
                scratch=scratch,
                positions=d["positions"],
                cos_sin=d["cos_sin"],
                wo_a_w=d["wo_a_w"],
                wo_a_s=d["wo_a_s"],
                wo_b_w=d["wo_b_w"],
                wo_b_s=d["wo_b_s"],
                attn_fn=d["attn_fn"],
                attn_scale=d["attn_scale"],
                attn_bias=d["attn_bias"],
                ffn_norm_w=d["ffn_norm_w"],
                ffn_fn=d["ffn_fn"],
                ffn_scale=d["ffn_scale"],
                ffn_bias=d["ffn_bias"],
                next_norm_w=d["next_norm_w"],
                correction_bias=d["correction_bias"],
                num_valid_tokens=d["num_valid_tokens"],
                next_y_norm=out["next_y_norm"],
                next_y_fp8=out["next_y_fp8"],
                next_y_sf_rows=out["next_y_sf_rows"],
                next_y_sf_mma=out["next_y_sf_mma"],
                next_pre_mix=out["next_pre_mix"],
            )
            torch.cuda.synchronize(dev)

            lbl = f"I={inter_local} mt={max_tokens} M={m} dup={dup}"
            _verify_next_mxfp8(
                out["next_y_norm"], out["next_y_fp8"], out["next_y_sf_rows"], label=lbl
            )

            # 1) Compare against independent pure-PyTorch FP32 reference (on small/representative M to stay fast)
            if m in (1, 2, 4, 16, 17, 32):
                ref = _full_bvt_layer_fp32_reference(
                    attn_outs_all=[d["attn_out"]],
                    positions=d["positions"],
                    cos_sin=d["cos_sin"],
                    wo_a_deq_all=[d["wo_a_deq"]],
                    wo_b_deq_all=[d["wo_b_deq"]],
                    bvt_tensors_all=[bvt_tensors],
                    resid_in=d["resid_in"],
                    attn_fn=d["attn_fn"],
                    attn_scale=d["attn_scale"],
                    attn_bias=d["attn_bias"],
                    ffn_norm_w=d["ffn_norm_w"],
                    ffn_fn=d["ffn_fn"],
                    ffn_scale=d["ffn_scale"],
                    ffn_bias=d["ffn_bias"],
                    next_norm_w=d["next_norm_w"],
                    router_w=d["router_w"],
                    correction_bias=d["correction_bias"],
                    num_valid_tokens=d["num_valid_tokens"],
                    sh_gu_deq_all=None,
                    sh_down_deq_all=None,
                    hidden_size=hidden_size,
                    inter_local=inter_local,
                    local_groups=local_groups,
                    rank_dim=1024,
                    group_width=4096,
                    top_k=top_k,
                    swiglu_limit=10.0,
                    epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                    max_tokens=max_tokens,
                )
                _assert_close_cos(
                    out["resid_out"],
                    ref["resid_out"],
                    label=f"{lbl} vs PyTorch resid_out",
                    min_cos=0.999,
                )
                _assert_close_cos(
                    out["next_y_norm"],
                    ref["next_y_norm"],
                    label=f"{lbl} vs PyTorch next_y_norm",
                    min_cos=0.999,
                )
                _assert_close_cos(
                    out["next_pre_mix"],
                    ref["next_pre_mix"],
                    label=f"{lbl} vs PyTorch next_pre_mix",
                    min_cos=0.9995,
                )

            # 2) Compare against 3-stage PDL (trellismx_p8 + BvtNativeTPMoE + v9_direct_fp16)
            init_trellismx_decode_scratch(t_scratch, pre_runner.layout)
            p8_scratch = torch.empty(
                (bvt_moe.scratch_specs(dev, m)[0].nbytes,),
                dtype=torch.uint8,
                device=dev,
            )
            views = bvt_moe.scratch_views(m, p8_scratch)
            t_out = _alloc_outputs(m, hidden_size, dev)
            tw, ti = pre_runner(
                attn_out=d["attn_out"],
                resid_in=d["resid_in"],
                wo_a_w=d["wo_a_w"],
                wo_a_s=d["wo_a_s"],
                wo_b_w=d["wo_b_w"],
                wo_b_s=d["wo_b_s"],
                attn_fn=d["attn_fn"],
                attn_scale=d["attn_scale"],
                attn_bias=d["attn_bias"],
                ffn_norm_w=d["ffn_norm_w"],
                router_w=d["router_w"],
                gate_up_suh=views["gate_up_suh"],
                p8_packed_a=views["packed_a"],
                p8_scale_flat=views["scale_flat"],
                scratch=t_scratch,
                positions=d["positions"],
                cos_sin=d["cos_sin"],
                correction_bias=d["correction_bias"],
                num_valid_tokens=d["num_valid_tokens"],
            )
            ro, _ = bvt_moe.run_routed_fc1_fc2(
                tw, ti, scratch=p8_scratch, prepacked_input=True
            )
            post_runner(
                route_output=ro,
                down_svh=views["down_svh"],
                resid_out=t_out["resid_out"],
                scratch=t_scratch,
                rows=m,
                ffn_fn=d["ffn_fn"],
                ffn_scale=d["ffn_scale"],
                ffn_bias=d["ffn_bias"],
                next_norm_w=d["next_norm_w"],
                next_y_norm=t_out["next_y_norm"],
                next_y_fp8=t_out["next_y_fp8"],
                next_y_sf_rows=t_out["next_y_sf_rows"],
                next_y_sf_mma=t_out["next_y_sf_mma"],
                next_pre_mix=t_out["next_pre_mix"],
            )
            torch.cuda.synchronize(dev)
            # MidM uses MXFP8 WO-A (matching W4A8) while TrellisMXPreFfnKernel uses BF16 WO-A -> 0.996 threshold on MidM
            min_3stg = 0.999 if max_tokens <= 16 else 0.995
            _assert_close_cos(
                out["resid_out"],
                t_out["resid_out"],
                label=f"{lbl} vs 3Stage resid_out",
                min_cos=min_3stg,
            )
            _assert_close_cos(
                out["next_y_norm"],
                t_out["next_y_norm"],
                label=f"{lbl} vs 3Stage next_y_norm",
                min_cos=min_3stg,
            )


# ---------------------------------------------------------------------------
# 3. Variant Matrix: apply_h128_mid=False, swiglu_limit=None, pair_msb_swap,
#    shared_inter=256, epilogue_mode=3 (stream_mean + head_hidden), ffn_only=True
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cfg",
    [
        dict(
            name="no_h128_mid_nolimit",
            apply_h128_mid=False,
            swiglu_limit=None,
            sign_xor_mode="hash_msb_d2",
            shared_inter=0,
            epilogue_mode=EPILOGUE_POST_ONLY,
            write_stream_mean=False,
            ffn_only=False,
        ),
        dict(
            name="pair_msb_swap",
            apply_h128_mid=True,
            swiglu_limit=10.0,
            sign_xor_mode="pair_msb_swap",
            shared_inter=0,
            epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
            write_stream_mean=False,
            ffn_only=False,
        ),
        dict(
            name="shared_256_collapse_mean",
            apply_h128_mid=True,
            swiglu_limit=10.0,
            sign_xor_mode="hash_msb_d2",
            shared_inter=256,
            epilogue_mode=EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
            write_stream_mean=True,
            ffn_only=False,
        ),
        dict(
            name="ffn_only_i576",
            inter_local=576,
            apply_h128_mid=True,
            swiglu_limit=None,
            sign_xor_mode="hash_msb_d2",
            shared_inter=0,
            epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
            write_stream_mean=False,
            ffn_only=True,
        ),
    ],
)
def test_bvt_decode_variants_cuda(cfg: dict):
    _require_sm120(1)
    dev = torch.device("cuda:0")
    hidden_size = 5120
    inter_local = cfg.get("inter_local", 1152)
    experts = 32
    top_k = 6
    m = 20
    max_tokens = 32  # MidM compiles in ~9s each!

    runner = compile_bvt_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        top_k=top_k,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=cfg["shared_inter"],
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        sign_xor_mode=cfg["sign_xor_mode"],
        apply_h128_in=True,
        apply_h128_mid=cfg["apply_h128_mid"],
        epilogue_mode=cfg["epilogue_mode"],
        write_stream_mean=cfg["write_stream_mean"],
        swiglu_limit=cfg["swiglu_limit"],
        ffn_only=cfg["ffn_only"],
    )
    d = _build_layer_inputs(
        rank=0,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=experts,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=cfg["shared_inter"],
        device=dev,
        sign_xor_mode=cfg["sign_xor_mode"],
        apply_h128_mid=cfg["apply_h128_mid"],
    )
    scratch = torch.empty((runner.layout.total_bytes,), dtype=torch.uint8, device=dev)
    init_bvt_decode_scratch(scratch, runner.layout)
    need_hh = cfg["epilogue_mode"] == EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED
    out = _alloc_outputs(
        m,
        hidden_size,
        dev,
        write_stream_mean=cfg["write_stream_mean"],
        head_hidden=need_hh,
    )
    attn_in = (
        (torch.randn((m, hidden_size), device=dev) * 0.25).to(torch.bfloat16)
        if cfg["ffn_only"]
        else d["attn_out"]
    )
    bt = d["bvt_tensors"]
    runner(
        attn_out=attn_in,
        resid_in=d["resid_in"],
        resid_out=out["resid_out"],
        w1_codes=bt["w1_codes"],
        w1_offsets=bt["w1_offsets"],
        w1_rates=bt["w1_rates"],
        w1_scales=bt["w1_scales"],
        w2_codes=bt["w2_codes"],
        w2_offsets=bt["w2_offsets"],
        w2_rates=bt["w2_rates"],
        w2_scales=bt["w2_scales"],
        lut_u16=bt["lut_u16"],
        router_w=d["router_w"],
        scratch=scratch,
        positions=None if cfg["ffn_only"] else d["positions"],
        cos_sin=None if cfg["ffn_only"] else d["cos_sin"],
        wo_a_w=None if cfg["ffn_only"] else d["wo_a_w"],
        wo_a_s=None if cfg["ffn_only"] else d["wo_a_s"],
        wo_b_w=None if cfg["ffn_only"] else d["wo_b_w"],
        wo_b_s=None if cfg["ffn_only"] else d["wo_b_s"],
        attn_fn=None if cfg["ffn_only"] else d["attn_fn"],
        attn_scale=None if cfg["ffn_only"] else d["attn_scale"],
        attn_bias=None if cfg["ffn_only"] else d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        next_norm_w=d["next_norm_w"],
        correction_bias=d["correction_bias"],
        sh_gu_w=d["sh_gu_w"],
        sh_gu_s=d["sh_gu_s"],
        sh_down_w=d["sh_down_w"],
        sh_down_s=d["sh_down_s"],
        next_y_norm=out["next_y_norm"],
        next_y_fp8=out["next_y_fp8"],
        next_y_sf_rows=out["next_y_sf_rows"],
        next_y_sf_mma=out["next_y_sf_mma"],
        next_pre_mix=out["next_pre_mix"],
        stream_mean=out["stream_mean"],
        head_hidden=out["head_hidden"],
    )
    torch.cuda.synchronize(dev)

    ref = _full_bvt_layer_fp32_reference(
        attn_outs_all=[attn_in],
        positions=d["positions"],
        cos_sin=d["cos_sin"],
        wo_a_deq_all=[d["wo_a_deq"]],
        wo_b_deq_all=[d["wo_b_deq"]],
        bvt_tensors_all=[bt],
        resid_in=d["resid_in"],
        attn_fn=d["attn_fn"],
        attn_scale=d["attn_scale"],
        attn_bias=d["attn_bias"],
        ffn_norm_w=d["ffn_norm_w"],
        ffn_fn=d["ffn_fn"],
        ffn_scale=d["ffn_scale"],
        ffn_bias=d["ffn_bias"],
        next_norm_w=d["next_norm_w"],
        router_w=d["router_w"],
        correction_bias=d["correction_bias"],
        num_valid_tokens=None,
        sh_gu_deq_all=[d["sh_gu_deq"]] if d["sh_gu_deq"] is not None else None,
        sh_down_deq_all=[d["sh_down_deq"]] if d["sh_down_deq"] is not None else None,
        hidden_size=hidden_size,
        inter_local=inter_local,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        top_k=top_k,
        apply_h128_mid=cfg["apply_h128_mid"],
        swiglu_limit=cfg["swiglu_limit"],
        sign_xor_mode=cfg["sign_xor_mode"],
        epilogue_mode=cfg["epilogue_mode"],
        write_stream_mean=cfg["write_stream_mean"],
        ffn_only=cfg["ffn_only"],
        max_tokens=max_tokens,
    )
    name = cfg["name"]
    _assert_close_cos(
        out["resid_out"], ref["resid_out"], label=f"{name} resid_out", min_cos=0.999
    )
    if cfg["epilogue_mode"] != EPILOGUE_POST_ONLY:
        _assert_close_cos(
            out["next_y_norm"],
            ref["next_y_norm"],
            label=f"{name} next_y_norm",
            min_cos=0.999,
        )
    if cfg["write_stream_mean"]:
        _assert_close_cos(
            out["stream_mean"],
            ref["stream_mean"],
            label=f"{name} stream_mean",
            min_cos=0.999,
        )
    if need_hh:
        _assert_close_cos(
            out["head_hidden"],
            ref["head_hidden"],
            label=f"{name} head_hidden",
            min_cos=0.999,
        )


# ---------------------------------------------------------------------------
# 4. CUDA Graph Capture & Deterministic Replay with Changing num_valid_tokens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "max_tokens,m,valid_seq", [(16, 16, [16, 5, 1, 12, 16]), (128, 32, [32, 19, 4, 32])]
)
def test_bvt_decode_cuda_graph_dynamic_valid_tokens(
    max_tokens: int, m: int, valid_seq: list[int]
):
    _require_sm120(1)
    dev = torch.device("cuda:0")
    hidden_size = 5120
    inter_local = 1152

    runner = compile_bvt_decode_layer(
        0,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=384,
        top_k=6,
        local_groups=4,
        rank_dim=1024,
        group_width=4096,
        world_size=1,
        rank=0,
        max_tokens=max_tokens,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        swiglu_limit=10.0,
        has_valid_tokens=True,
    )
    d = _build_layer_inputs(
        rank=0,
        m=m,
        hidden_size=hidden_size,
        inter_local=inter_local,
        experts=384,
        local_groups=4,
        rank_dim=1024,
        group_width=4096,
        shared_inter=0,
        device=dev,
        has_valid_tokens=True,
    )
    bt = d["bvt_tensors"]
    scratch = torch.empty((runner.layout.total_bytes,), dtype=torch.uint8, device=dev)
    init_bvt_decode_scratch(scratch, runner.layout)
    out = _alloc_outputs(m, hidden_size, dev)

    def _launch(stream=None):
        runner(
            attn_out=d["attn_out"],
            resid_in=d["resid_in"],
            resid_out=out["resid_out"],
            w1_codes=bt["w1_codes"],
            w1_offsets=bt["w1_offsets"],
            w1_rates=bt["w1_rates"],
            w1_scales=bt["w1_scales"],
            w2_codes=bt["w2_codes"],
            w2_offsets=bt["w2_offsets"],
            w2_rates=bt["w2_rates"],
            w2_scales=bt["w2_scales"],
            lut_u16=bt["lut_u16"],
            router_w=d["router_w"],
            scratch=scratch,
            positions=d["positions"],
            cos_sin=d["cos_sin"],
            wo_a_w=d["wo_a_w"],
            wo_a_s=d["wo_a_s"],
            wo_b_w=d["wo_b_w"],
            wo_b_s=d["wo_b_s"],
            attn_fn=d["attn_fn"],
            attn_scale=d["attn_scale"],
            attn_bias=d["attn_bias"],
            ffn_norm_w=d["ffn_norm_w"],
            ffn_fn=d["ffn_fn"],
            ffn_scale=d["ffn_scale"],
            ffn_bias=d["ffn_bias"],
            next_norm_w=d["next_norm_w"],
            correction_bias=d["correction_bias"],
            num_valid_tokens=d["num_valid_tokens"],
            next_y_norm=out["next_y_norm"],
            next_y_fp8=out["next_y_fp8"],
            next_y_sf_rows=out["next_y_sf_rows"],
            next_y_sf_mma=out["next_y_sf_mma"],
            next_pre_mix=out["next_pre_mix"],
            stream=stream,
        )

    # Eager warmup (ensures occupancy cached before graph capture)
    _launch()
    torch.cuda.synchronize(dev)

    stream = torch.cuda.Stream(device=dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            _launch(stream=stream)
    stream.synchronize()

    # Replay across changing num_valid_tokens (in-place update, zero host sync inside graph!)
    snapshots = {}
    for nv in valid_seq:
        d["num_valid_tokens"].fill_(nv)
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        assert torch.isfinite(out["resid_out"]).all()
        assert torch.isfinite(out["next_y_norm"]).all()

        # Verify against eager execution for the same num_valid_tokens
        ref_out = _alloc_outputs(m, hidden_size, dev)
        ref_scratch = torch.empty(
            (runner.layout.total_bytes,), dtype=torch.uint8, device=dev
        )
        init_bvt_decode_scratch(ref_scratch, runner.layout)
        runner(
            attn_out=d["attn_out"],
            resid_in=d["resid_in"],
            resid_out=ref_out["resid_out"],
            w1_codes=bt["w1_codes"],
            w1_offsets=bt["w1_offsets"],
            w1_rates=bt["w1_rates"],
            w1_scales=bt["w1_scales"],
            w2_codes=bt["w2_codes"],
            w2_offsets=bt["w2_offsets"],
            w2_rates=bt["w2_rates"],
            w2_scales=bt["w2_scales"],
            lut_u16=bt["lut_u16"],
            router_w=d["router_w"],
            scratch=ref_scratch,
            positions=d["positions"],
            cos_sin=d["cos_sin"],
            wo_a_w=d["wo_a_w"],
            wo_a_s=d["wo_a_s"],
            wo_b_w=d["wo_b_w"],
            wo_b_s=d["wo_b_s"],
            attn_fn=d["attn_fn"],
            attn_scale=d["attn_scale"],
            attn_bias=d["attn_bias"],
            ffn_norm_w=d["ffn_norm_w"],
            ffn_fn=d["ffn_fn"],
            ffn_scale=d["ffn_scale"],
            ffn_bias=d["ffn_bias"],
            next_norm_w=d["next_norm_w"],
            correction_bias=d["correction_bias"],
            num_valid_tokens=d["num_valid_tokens"],
            next_y_norm=ref_out["next_y_norm"],
            next_y_fp8=ref_out["next_y_fp8"],
            next_y_sf_rows=ref_out["next_y_sf_rows"],
            next_y_sf_mma=ref_out["next_y_sf_mma"],
            next_pre_mix=ref_out["next_pre_mix"],
        )
        torch.cuda.synchronize(dev)
        assert torch.equal(
            out["resid_out"][:nv].view(torch.uint16),
            ref_out["resid_out"][:nv].view(torch.uint16),
        )
        assert torch.equal(
            out["next_y_norm"][:nv].view(torch.uint16),
            ref_out["next_y_norm"][:nv].view(torch.uint16),
        )
        if nv in snapshots:
            assert torch.equal(out["resid_out"][:nv].view(torch.uint16), snapshots[nv])
        else:
            snapshots[nv] = out["resid_out"][:nv].view(torch.uint16).clone()


# ---------------------------------------------------------------------------
# 5. Real 2-GPU P2P (oneshot & rsag): Cross-Rank 0-ULP Bit Identity +
#    Multi-Rank PyTorch Parity + 50-Iter CUDA-Graph Replay Stability
# ---------------------------------------------------------------------------


def _bvt_tp2_worker(rank: int, port: int, cases: list[tuple[int, int, str]], err_queue):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=300),
        )
        pg = dist.group.WORLD
        channel = PCIeOneshotAllReduce.from_process_group(
            process_group=pg, device=device, max_size=8 * 1024 * 1024
        )
        peer_tbl, sig_tbl, shard_packs, region_packs, dev_slot, slot_bias = (
            decode_channel_sentinel_params(channel, capturing=True)
        )
        hidden_size = 5120
        inter_local = 1152
        experts = 384
        top_k = 6
        local_groups = 4
        bvt_tensors, _ = _make_synthetic_bvt_weights(
            experts=experts,
            hidden_size=hidden_size,
            inter_local=inter_local,
            device=device,
            seed=88000 + rank * 97,
        )

        for max_tokens, m, transport in cases:
            two_shot = transport == "rsag"
            eff_wire = "bf16"
            num_banks, bank_stride, ag_off = tile_ar_bank_geometry(
                max_tokens, hidden_size, shard_packs, two_shot=two_shot
            )
            runner = compile_bvt_decode_layer(
                rank,
                hidden_size=hidden_size,
                inter_local=inter_local,
                experts=experts,
                top_k=top_k,
                local_groups=local_groups,
                rank_dim=1024,
                group_width=4096,
                world_size=2,
                rank=rank,
                max_tokens=max_tokens,
                transport=transport,
                mlp_transport=transport,
                wire_mode=eff_wire,
                epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                swiglu_limit=10.0,
                has_valid_tokens=True,
                device_slot_selection=dev_slot,
                slot_bias=slot_bias,
                num_banks=num_banks,
            )
            d = _build_layer_inputs(
                rank=rank,
                m=m,
                hidden_size=hidden_size,
                inter_local=inter_local,
                experts=experts,
                local_groups=local_groups,
                rank_dim=1024,
                group_width=4096,
                shared_inter=0,
                device=device,
                has_valid_tokens=True,
            )
            d["bvt_tensors"] = bvt_tensors
            scratch = torch.empty(
                (runner.layout.total_bytes,), dtype=torch.uint8, device=device
            )
            init_bvt_decode_scratch(scratch, runner.layout)
            out = _alloc_outputs(m, hidden_size, device)

            def _launch(stream=None):
                runner(
                    attn_out=d["attn_out"],
                    resid_in=d["resid_in"],
                    resid_out=out["resid_out"],
                    w1_codes=bvt_tensors["w1_codes"],
                    w1_offsets=bvt_tensors["w1_offsets"],
                    w1_rates=bvt_tensors["w1_rates"],
                    w1_scales=bvt_tensors["w1_scales"],
                    w2_codes=bvt_tensors["w2_codes"],
                    w2_offsets=bvt_tensors["w2_offsets"],
                    w2_rates=bvt_tensors["w2_rates"],
                    w2_scales=bvt_tensors["w2_scales"],
                    lut_u16=bvt_tensors["lut_u16"],
                    router_w=d["router_w"],
                    scratch=scratch,
                    positions=d["positions"],
                    cos_sin=d["cos_sin"],
                    wo_a_w=d["wo_a_w"],
                    wo_a_s=d["wo_a_s"],
                    wo_b_w=d["wo_b_w"],
                    wo_b_s=d["wo_b_s"],
                    attn_fn=d["attn_fn"],
                    attn_scale=d["attn_scale"],
                    attn_bias=d["attn_bias"],
                    ffn_norm_w=d["ffn_norm_w"],
                    ffn_fn=d["ffn_fn"],
                    ffn_scale=d["ffn_scale"],
                    ffn_bias=d["ffn_bias"],
                    next_norm_w=d["next_norm_w"],
                    correction_bias=d["correction_bias"],
                    num_valid_tokens=d["num_valid_tokens"],
                    next_y_norm=out["next_y_norm"],
                    next_y_fp8=out["next_y_fp8"],
                    next_y_sf_rows=out["next_y_sf_rows"],
                    next_y_sf_mma=out["next_y_sf_mma"],
                    next_pre_mix=out["next_pre_mix"],
                    peer_table_address=int(peer_tbl),
                    signal_table_address=int(sig_tbl),
                    shard_packs=int(shard_packs),
                    region_packs=int(region_packs),
                    bank_stride_packs=int(bank_stride),
                    ag_off_packs=int(ag_off),
                    stream=stream,
                )

            _launch()
            torch.cuda.synchronize(device)
            dist.barrier()

            # 1) Cross-rank 0-ULP bit identity across Rank 0 and Rank 1!
            all_res = [torch.empty_like(out["resid_out"]) for _ in range(2)]
            all_yn = [torch.empty_like(out["next_y_norm"]) for _ in range(2)]
            all_fp8 = [torch.empty_like(out["next_y_fp8"]) for _ in range(2)]
            dist.all_gather(all_res, out["resid_out"])
            dist.all_gather(all_yn, out["next_y_norm"])
            dist.all_gather(all_fp8, out["next_y_fp8"])
            assert torch.equal(
                all_res[0].view(torch.uint16), all_res[1].view(torch.uint16)
            ), f"TP2 {transport} M={m} resid_out cross-rank bit mismatch"
            assert torch.equal(
                all_yn[0].view(torch.uint16), all_yn[1].view(torch.uint16)
            ), f"TP2 {transport} M={m} next_y_norm cross-rank bit mismatch"
            assert torch.equal(all_fp8[0], all_fp8[1]), (
                f"TP2 {transport} M={m} next_y_fp8 cross-rank bit mismatch"
            )

            # 2) Multi-rank exact PyTorch reference parity on Rank 0 for representative M
            if m in (1, 16, 32):
                attn_all = [torch.empty_like(d["attn_out"]) for _ in range(2)]
                wo_a_all = [torch.empty_like(d["wo_a_deq"]) for _ in range(2)]
                wo_b_all = [torch.empty_like(d["wo_b_deq"]) for _ in range(2)]
                dist.all_gather(attn_all, d["attn_out"])
                dist.all_gather(wo_a_all, d["wo_a_deq"])
                dist.all_gather(wo_b_all, d["wo_b_deq"])
                if rank == 0:
                    bt1, _ = _make_synthetic_bvt_weights(
                        experts=experts,
                        hidden_size=hidden_size,
                        inter_local=inter_local,
                        device=device,
                        seed=88000 + 1 * 97,
                    )
                    ref = _full_bvt_layer_fp32_reference(
                        attn_outs_all=attn_all,
                        positions=d["positions"],
                        cos_sin=d["cos_sin"],
                        wo_a_deq_all=wo_a_all,
                        wo_b_deq_all=wo_b_all,
                        bvt_tensors_all=[bvt_tensors, bt1],
                        resid_in=d["resid_in"],
                        attn_fn=d["attn_fn"],
                        attn_scale=d["attn_scale"],
                        attn_bias=d["attn_bias"],
                        ffn_norm_w=d["ffn_norm_w"],
                        ffn_fn=d["ffn_fn"],
                        ffn_scale=d["ffn_scale"],
                        ffn_bias=d["ffn_bias"],
                        next_norm_w=d["next_norm_w"],
                        router_w=d["router_w"],
                        correction_bias=d["correction_bias"],
                        num_valid_tokens=d["num_valid_tokens"],
                        sh_gu_deq_all=None,
                        sh_down_deq_all=None,
                        hidden_size=hidden_size,
                        inter_local=inter_local,
                        local_groups=local_groups,
                        rank_dim=1024,
                        group_width=4096,
                        top_k=top_k,
                        swiglu_limit=10.0,
                        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                        max_tokens=max_tokens,
                    )
                    _assert_close_cos(
                        out["resid_out"],
                        ref["resid_out"],
                        label=f"TP2 {transport} M={m} resid_out",
                        min_cos=0.999,
                    )
                    _assert_close_cos(
                        out["next_y_norm"],
                        ref["next_y_norm"],
                        label=f"TP2 {transport} M={m} next_y_norm",
                        min_cos=0.999,
                    )
                dist.barrier()

            # 3) 50-iteration CUDA-graph replay bit-exact stability check
            if m in (1, 16, 32):
                stream = torch.cuda.Stream(device=device)
                exp_res = out["resid_out"].view(torch.uint16).clone()
                exp_yn = out["next_y_norm"].view(torch.uint16).clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream):
                    with torch.cuda.graph(graph, stream=stream):
                        _launch(stream=stream)
                stream.synchronize()
                dist.barrier()
                for _ in range(50):
                    with torch.cuda.stream(stream):
                        graph.replay()
                stream.synchronize()
                dist.barrier()
                assert torch.equal(out["resid_out"].view(torch.uint16), exp_res), (
                    f"TP2 {transport} M={m} CUDA-graph 50-iter replay drift in resid_out"
                )
                assert torch.equal(out["next_y_norm"].view(torch.uint16), exp_yn), (
                    f"TP2 {transport} M={m} CUDA-graph 50-iter replay drift in next_y_norm"
                )

        channel.close()
        dist.destroy_process_group()
    except BaseException:  # pragma: no cover
        import traceback

        err_queue.put((rank, traceback.format_exc()))
        raise


def test_bvt_decode_multi_gpu_tp2_oneshot_and_rsag_cuda():
    """Real 2-GPU P2P test covering both oneshot (SmallM) and rsag (MidM) + CUDA-graph replay."""
    _require_sm120(2)
    cases = [
        (16, 1, "oneshot"),
        (16, 4, "oneshot"),
        (16, 16, "oneshot"),
        (128, 32, "rsag"),
        (128, 64, "rsag"),
        (128, 128, "rsag"),
    ]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    try:
        mp.spawn(_bvt_tp2_worker, args=(port, cases, q), nprocs=2, join=True)
    except Exception:
        while not q.empty():
            r, tb = q.get()
            print(f"\n--- Worker rank {r} traceback ---\n{tb}")
        raise


def _make_dual2_decode_bvt_weights(
    *,
    experts: int,
    hidden_size: int,
    inter_local: int,
    w1_rate_cycle: tuple[int, ...],
    w2_rate_cycle: tuple[int, ...],
    w1_lut_np: np.ndarray,
    w2_lut_np: np.ndarray | None,
    device: torch.device,
    seed: int,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_n32_w1 = (2 * inter_local) // 32
    n_k64_w1 = hidden_size // 64
    n_n32_w2 = hidden_size // 32
    n_k64_w2 = inter_local // 64
    w1_rates = [w1_rate_cycle[e % len(w1_rate_cycle)] for e in range(experts)]
    w2_rates = [w2_rate_cycle[e % len(w2_rate_cycle)] for e in range(experts)]
    w1_chunks, w2_chunks, w1_offs, w2_offs = [], [], [], []
    c1 = c2 = 0
    for r1, r2 in zip(w1_rates, w2_rates):
        nb1 = n_n32_w1 * n_k64_w1 * N32K64_RATE_SB_BYTES[r1]
        nb2 = n_n32_w2 * n_k64_w2 * N32K64_RATE_SB_BYTES[r2]
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), generator=g, dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), generator=g, dtype=torch.uint8))
        c1 += nb1
        c2 += nb2
    w1_scales = (
        (0.0015 + 0.001 * torch.rand((experts, 2 * inter_local), generator=g))
        .to(torch.float16)
        .to(device)
    )
    w2_scales = (
        (0.0015 + 0.001 * torch.rand((experts, hidden_size), generator=g))
        .to(torch.float16)
        .to(device)
    )
    lut_u16 = torch.from_numpy(w1_lut_np.copy()).to(device=device)
    w2_lut_u16 = (
        torch.from_numpy(w2_lut_np.copy()).to(device=device)
        if w2_lut_np is not None
        else None
    )
    return {
        "w1_codes": torch.cat(w1_chunks).to(device),
        "w1_offsets": torch.tensor(w1_offs, dtype=torch.int64, device=device),
        "w1_rates": torch.tensor(w1_rates, dtype=torch.uint8, device=device),
        "w1_scales": w1_scales,
        "w2_codes": torch.cat(w2_chunks).to(device),
        "w2_offsets": torch.tensor(w2_offs, dtype=torch.int64, device=device),
        "w2_rates": torch.tensor(w2_rates, dtype=torch.uint8, device=device),
        "w2_scales": w2_scales,
        "lut_u16": lut_u16,
        "w2_lut_u16": w2_lut_u16,
    }


def test_bvt_decode_layer_bvt4_dual2_mixed_and_hi_cuda():
    """Verify persistent decode megakernel on 4.10 bpw mixed (W1=hash_msb_d2 / W2=pair_msb_swap {R400,R450,R500} + distinct w2_lut_u16) and {R550,R600} (sfb=124)."""
    _require_sm120(1)
    device = torch.device("cuda:0")
    hidden_size, inter_local, experts, top_k = 1024, 576, 16, 4
    local_groups, rank_dim, group_width = 2, 256, 1024

    # Fail-closed guard: allow_dual2_w2=True requires w2_sign_xor_mode='pair_msb_swap'
    with pytest.raises(ValueError, match="allow_dual2_w2"):
        compile_bvt_decode_layer(
            0,
            hidden_size=hidden_size,
            inter_local=inter_local,
            experts=experts,
            top_k=top_k,
            local_groups=local_groups,
            rank_dim=rank_dim,
            group_width=group_width,
            world_size=1,
            rank=0,
            max_tokens=16,
            w1_sign_xor_mode="hash_msb_d2",
            w2_sign_xor_mode="hash_msb_d2",
            allow_dual2_w2=True,
        )

    lut_d2 = build_canonical_hyb8k_d2_u16().copy()
    lut_dual = np.concatenate(
        [lut_d2[:2048], np.roll(lut_d2[2048:4096], 173)], axis=0
    ).astype(np.uint16)

    configs = [
        (
            "mixed_410bpw_smallm",
            16,
            (1, 2, 4, 16),
            "hash_msb_d2",
            "pair_msb_swap",
            False,
            True,
            False,
            False,
            (7, 7, 7, 7),
            (7, 12, 8, 12),
            lut_d2,
            lut_dual,
        ),
        (
            "mixed_410bpw_midm",
            32,
            (24,),
            "hash_msb_d2",
            "pair_msb_swap",
            False,
            True,
            False,
            False,
            (7, 7, 7, 7),
            (7, 12, 8, 12),
            lut_d2,
            lut_dual,
        ),
        (
            "r550_r600_sfb124_smallm",
            16,
            (1, 2, 4, 16),
            "pair_msb_swap",
            "pair_msb_swap",
            True,
            True,
            True,
            True,
            (5, 8, 9, 10),
            (12, 8, 9, 10),
            lut_dual,
            None,
        ),
    ]

    for (
        label,
        max_tokens,
        m_list,
        w1_xor,
        w2_xor,
        d2_w1,
        d2_w2,
        d2_hi_w1,
        d2_hi_w2,
        w1_rc,
        w2_rc,
        w1_lut,
        w2_lut,
    ) in configs:
        runner = compile_bvt_decode_layer(
            0,
            hidden_size=hidden_size,
            inter_local=inter_local,
            experts=experts,
            top_k=top_k,
            local_groups=local_groups,
            rank_dim=rank_dim,
            group_width=group_width,
            shared_inter=0,
            world_size=1,
            rank=0,
            max_tokens=max_tokens,
            w1_sign_xor_mode=w1_xor,
            w2_sign_xor_mode=w2_xor,
            allow_dual2_w1=d2_w1,
            allow_dual2_w2=d2_w2,
            allow_dual2_hi_w1=d2_hi_w1,
            allow_dual2_hi_w2=d2_hi_w2,
            swiglu_limit=10.0,
        )
        scratch = torch.empty(
            (runner.layout.total_bytes,), dtype=torch.uint8, device=device
        )
        init_bvt_decode_scratch(scratch, runner.layout)
        bt = _make_dual2_decode_bvt_weights(
            experts=experts,
            hidden_size=hidden_size,
            inter_local=inter_local,
            w1_rate_cycle=w1_rc,
            w2_rate_cycle=w2_rc,
            w1_lut_np=w1_lut,
            w2_lut_np=w2_lut,
            device=device,
            seed=77000 + max_tokens + (100 if d2_hi_w2 else 0),
        )
        for m in m_list:
            d = _build_layer_inputs(
                rank=0,
                m=m,
                hidden_size=hidden_size,
                inter_local=inter_local,
                experts=experts,
                local_groups=local_groups,
                rank_dim=rank_dim,
                group_width=group_width,
                shared_inter=0,
                device=device,
                duplicate_rows=(m in (2, 4)),
            )
            out = _alloc_outputs(m, hidden_size, device)
            runner(
                attn_out=d["attn_out"],
                resid_in=d["resid_in"],
                resid_out=out["resid_out"],
                w1_codes=bt["w1_codes"],
                w1_offsets=bt["w1_offsets"],
                w1_rates=bt["w1_rates"],
                w1_scales=bt["w1_scales"],
                w2_codes=bt["w2_codes"],
                w2_offsets=bt["w2_offsets"],
                w2_rates=bt["w2_rates"],
                w2_scales=bt["w2_scales"],
                lut_u16=bt["lut_u16"],
                w2_lut_u16=bt["w2_lut_u16"],
                router_w=d["router_w"],
                scratch=scratch,
                positions=d["positions"],
                cos_sin=d["cos_sin"],
                wo_a_w=d["wo_a_w"],
                wo_a_s=d["wo_a_s"],
                wo_b_w=d["wo_b_w"],
                wo_b_s=d["wo_b_s"],
                attn_fn=d["attn_fn"],
                attn_scale=d["attn_scale"],
                attn_bias=d["attn_bias"],
                ffn_norm_w=d["ffn_norm_w"],
                ffn_fn=d["ffn_fn"],
                ffn_scale=d["ffn_scale"],
                ffn_bias=d["ffn_bias"],
                next_norm_w=d["next_norm_w"],
                correction_bias=d["correction_bias"],
                next_y_norm=out["next_y_norm"],
                next_y_fp8=out["next_y_fp8"],
                next_y_sf_rows=out["next_y_sf_rows"],
                next_y_sf_mma=out["next_y_sf_mma"],
                next_pre_mix=out["next_pre_mix"],
            )
            torch.cuda.synchronize(device)
            ref = _full_bvt_layer_fp32_reference(
                attn_outs_all=[d["attn_out"]],
                positions=d["positions"],
                cos_sin=d["cos_sin"],
                wo_a_deq_all=[d["wo_a_deq"]],
                wo_b_deq_all=[d["wo_b_deq"]],
                bvt_tensors_all=[bt],
                resid_in=d["resid_in"],
                attn_fn=d["attn_fn"],
                attn_scale=d["attn_scale"],
                attn_bias=d["attn_bias"],
                ffn_norm_w=d["ffn_norm_w"],
                ffn_fn=d["ffn_fn"],
                ffn_scale=d["ffn_scale"],
                ffn_bias=d["ffn_bias"],
                next_norm_w=d["next_norm_w"],
                router_w=d["router_w"],
                correction_bias=d["correction_bias"],
                num_valid_tokens=None,
                sh_gu_deq_all=None,
                sh_down_deq_all=None,
                hidden_size=hidden_size,
                inter_local=inter_local,
                local_groups=local_groups,
                rank_dim=rank_dim,
                group_width=group_width,
                top_k=top_k,
                swiglu_limit=10.0,
                w1_sign_xor_mode=w1_xor,
                w2_sign_xor_mode=w2_xor,
                epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                max_tokens=max_tokens,
            )
            _assert_close_cos(
                out["resid_out"],
                ref["resid_out"],
                label=f"{label} M={m} resid_out",
                min_cos=0.99999,
            )
            _assert_close_cos(
                out["next_y_norm"],
                ref["next_y_norm"],
                label=f"{label} M={m} next_y_norm",
                min_cos=0.99999,
            )


def test_bvt_decode_ffn_no_mhc_glm54_parity_cuda():
    """Verify BvtDecodeFfnKernel (use_mhc=False) on GLM-5.4 shape (H=6144, I=512, E=256, K=8, sh=512)."""
    _require_sm120(1)
    dev = torch.device("cuda:0")
    hidden_size, inter_local, experts, top_k, shared_inter = 6144, 512, 256, 8, 512

    # Fail-closed guards
    with pytest.raises(ValueError, match="use_mhc=False requires ffn_only=True"):
        compile_bvt_decode_layer(
            0,
            hidden_size=hidden_size,
            inter_local=inter_local,
            experts=experts,
            top_k=top_k,
            shared_inter=shared_inter,
            world_size=1,
            rank=0,
            max_tokens=16,
            ffn_only=False,
            use_mhc=False,
        )
    with pytest.raises(ValueError, match="write_stream_mean=True"):
        compile_bvt_decode_layer(
            0,
            hidden_size=hidden_size,
            inter_local=inter_local,
            experts=experts,
            top_k=top_k,
            shared_inter=shared_inter,
            world_size=1,
            rank=0,
            max_tokens=16,
            ffn_only=True,
            use_mhc=False,
            write_stream_mean=True,
        )

    bt, _ = _make_synthetic_bvt_weights(
        experts=experts,
        hidden_size=hidden_size,
        inter_local=inter_local,
        device=dev,
        seed=54001,
    )
    g = torch.Generator(device="cpu").manual_seed(54002)
    router_w = (torch.randn((experts, hidden_size), generator=g) * 0.05).to(
        device=dev, dtype=torch.bfloat16
    )
    correction_bias = (torch.randn((experts,), generator=g) * 0.02).to(
        device=dev, dtype=torch.float32
    )
    next_norm_w = (1.0 + 0.1 * torch.randn((hidden_size,), generator=g)).to(
        device=dev, dtype=torch.bfloat16
    )
    sh_gu_w, sh_gu_s, sh_gu_deq = _quantize_mxfp8_linear_weight(
        (torch.randn((2 * shared_inter, hidden_size), generator=g) * 0.03).to(dev)
    )
    sh_down_w, sh_down_s, sh_down_deq = _quantize_mxfp8_linear_weight(
        (torch.randn((hidden_size, shared_inter), generator=g) * 0.03).to(dev)
    )

    for label, max_tokens, ep_mode, m_list in [
        ("glm54_smallm_fused_norm", 16, EPILOGUE_FUSED_NEXT_PRE_ATTN, (1, 4, 6, 16)),
        ("glm54_midm_post_only", 32, EPILOGUE_POST_ONLY, (6, 20)),
    ]:
        runner = compile_bvt_decode_layer(
            0,
            hidden_size=hidden_size,
            inter_local=inter_local,
            experts=experts,
            top_k=top_k,
            shared_inter=shared_inter,
            world_size=1,
            rank=0,
            max_tokens=max_tokens,
            tile_layout="hyb_n32k64",
            sign_xor_mode="hash_msb_d2",
            apply_h128_in=True,
            apply_h128_mid=True,
            epilogue_mode=ep_mode,
            score_func="sigmoid",
            renormalize=True,
            has_correction_bias=True,
            swiglu_limit=None,
            ffn_only=True,
            use_mhc=False,
        )
        scratch = torch.empty(
            (runner.layout.total_bytes,), dtype=torch.uint8, device=dev
        )
        init_bvt_decode_scratch(scratch, runner.layout)
        for m in m_list:
            gm = torch.Generator(device="cpu").manual_seed(54100 + m)
            attn_in = (torch.randn((m, hidden_size), generator=gm) * 0.25).to(
                device=dev, dtype=torch.bfloat16
            )
            resid_in = (torch.randn((m, hidden_size), generator=gm) * 0.25).to(
                device=dev, dtype=torch.bfloat16
            )
            resid_out = torch.empty_like(resid_in)
            out = _alloc_outputs(m, hidden_size, dev)
            runner(
                attn_out=attn_in,
                resid_in=resid_in,
                resid_out=resid_out,
                w1_codes=bt["w1_codes"],
                w1_offsets=bt["w1_offsets"],
                w1_rates=bt["w1_rates"],
                w1_scales=bt["w1_scales"],
                w2_codes=bt["w2_codes"],
                w2_offsets=bt["w2_offsets"],
                w2_rates=bt["w2_rates"],
                w2_scales=bt["w2_scales"],
                lut_u16=bt["lut_u16"],
                router_w=router_w,
                correction_bias=correction_bias,
                sh_gu_w=sh_gu_w,
                sh_gu_s=sh_gu_s,
                sh_down_w=sh_down_w,
                sh_down_s=sh_down_s,
                next_norm_w=(next_norm_w if ep_mode != EPILOGUE_POST_ONLY else None),
                next_y_norm=(
                    out["next_y_norm"] if ep_mode != EPILOGUE_POST_ONLY else None
                ),
                next_y_fp8=(
                    out["next_y_fp8"] if ep_mode != EPILOGUE_POST_ONLY else None
                ),
                next_y_sf_rows=(
                    out["next_y_sf_rows"] if ep_mode != EPILOGUE_POST_ONLY else None
                ),
                next_y_sf_mma=(
                    out["next_y_sf_mma"] if ep_mode != EPILOGUE_POST_ONLY else None
                ),
                scratch=scratch,
                routed_scaling_factor=2.5,
            )
            torch.cuda.synchronize(dev)
            ref = _full_bvt_layer_fp32_reference(
                attn_outs_all=[attn_in],
                positions=None,
                cos_sin=None,
                wo_a_deq_all=None,
                wo_b_deq_all=None,
                bvt_tensors_all=[bt],
                resid_in=resid_in,
                attn_fn=None,
                attn_scale=None,
                attn_bias=None,
                ffn_norm_w=None,
                ffn_fn=None,
                ffn_scale=None,
                ffn_bias=None,
                next_norm_w=next_norm_w,
                router_w=router_w,
                correction_bias=correction_bias,
                num_valid_tokens=None,
                sh_gu_deq_all=[sh_gu_deq],
                sh_down_deq_all=[sh_down_deq],
                hidden_size=hidden_size,
                inter_local=inter_local,
                local_groups=1,
                rank_dim=1024,
                group_width=4096,
                top_k=top_k,
                swiglu_limit=None,
                routed_scaling_factor=2.5,
                epilogue_mode=ep_mode,
                ffn_only=True,
                use_mhc=False,
                max_tokens=max_tokens,
            )
            _assert_close_cos(
                resid_out,
                ref["resid_out"],
                label=f"{label} M={m} resid_out",
                min_cos=0.99999,
            )
            if ep_mode != EPILOGUE_POST_ONLY:
                _assert_close_cos(
                    out["next_y_norm"],
                    ref["next_y_norm"],
                    label=f"{label} M={m} next_y_norm",
                    min_cos=0.99999,
                )


def _bvt_glm54_tp4_worker(rank: int, port: int, err_queue) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=4,
            timeout=timedelta(seconds=300),
        )
        pg = dist.group.WORLD
        channel = PCIeOneshotAllReduce.from_process_group(
            process_group=pg, device=device, max_size=8 * 1024 * 1024
        )
        peer_tbl, sig_tbl, shard_packs, region_packs, dev_slot, slot_bias = (
            decode_channel_sentinel_params(channel, capturing=True)
        )
        hidden_size, inter_local, experts, top_k, shared_inter = 6144, 512, 256, 8, 512
        max_tokens = 16
        num_banks, bank_stride, ag_off = tile_ar_bank_geometry(
            max_tokens, hidden_size, shard_packs, two_shot=False
        )
        if rank != 0:
            dist.barrier()
        runner = compile_bvt_decode_layer(
            rank,
            hidden_size=hidden_size,
            inter_local=inter_local,
            experts=experts,
            top_k=top_k,
            shared_inter=shared_inter,
            world_size=4,
            rank=rank,
            max_tokens=max_tokens,
            transport="oneshot",
            mlp_transport="oneshot",
            epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
            score_func="sigmoid",
            renormalize=True,
            has_correction_bias=True,
            swiglu_limit=None,
            device_slot_selection=dev_slot,
            slot_bias=slot_bias,
            num_banks=num_banks,
            ffn_only=True,
            use_mhc=False,
        )
        if rank == 0:
            dist.barrier()

        bt, _ = _make_synthetic_bvt_weights(
            experts=experts,
            hidden_size=hidden_size,
            inter_local=inter_local,
            device=device,
            seed=94000 + rank * 71,
        )
        g_shared = torch.Generator(device="cpu").manual_seed(94100)
        router_w = (torch.randn((experts, hidden_size), generator=g_shared) * 0.05).to(
            device=device, dtype=torch.bfloat16
        )
        correction_bias = (torch.randn((experts,), generator=g_shared) * 0.02).to(
            device=device, dtype=torch.float32
        )
        next_norm_w = (1.0 + 0.1 * torch.randn((hidden_size,), generator=g_shared)).to(
            device=device, dtype=torch.bfloat16
        )
        g_rank = torch.Generator(device="cpu").manual_seed(94200 + rank * 31)
        sh_gu_w, sh_gu_s, sh_gu_deq = _quantize_mxfp8_linear_weight(
            (torch.randn((2 * shared_inter, hidden_size), generator=g_rank) * 0.03).to(
                device
            )
        )
        sh_down_w, sh_down_s, sh_down_deq = _quantize_mxfp8_linear_weight(
            (torch.randn((hidden_size, shared_inter), generator=g_rank) * 0.03).to(
                device
            )
        )
        scratch = torch.empty(
            (runner.layout.total_bytes,), dtype=torch.uint8, device=device
        )
        init_bvt_decode_scratch(scratch, runner.layout)

        for m in (1, 4, 6, 16):
            gm = torch.Generator(device="cpu").manual_seed(94300 + m)
            attn_in = (torch.randn((m, hidden_size), generator=gm) * 0.25).to(
                device=device, dtype=torch.bfloat16
            )
            resid_in = (torch.randn((m, hidden_size), generator=gm) * 0.25).to(
                device=device, dtype=torch.bfloat16
            )
            resid_out = torch.empty_like(resid_in)
            out = _alloc_outputs(m, hidden_size, device)

            def _launch(stream=None):
                runner(
                    attn_out=attn_in,
                    resid_in=resid_in,
                    resid_out=resid_out,
                    w1_codes=bt["w1_codes"],
                    w1_offsets=bt["w1_offsets"],
                    w1_rates=bt["w1_rates"],
                    w1_scales=bt["w1_scales"],
                    w2_codes=bt["w2_codes"],
                    w2_offsets=bt["w2_offsets"],
                    w2_rates=bt["w2_rates"],
                    w2_scales=bt["w2_scales"],
                    lut_u16=bt["lut_u16"],
                    router_w=router_w,
                    correction_bias=correction_bias,
                    sh_gu_w=sh_gu_w,
                    sh_gu_s=sh_gu_s,
                    sh_down_w=sh_down_w,
                    sh_down_s=sh_down_s,
                    next_norm_w=next_norm_w,
                    next_y_norm=out["next_y_norm"],
                    next_y_fp8=out["next_y_fp8"],
                    next_y_sf_rows=out["next_y_sf_rows"],
                    next_y_sf_mma=out["next_y_sf_mma"],
                    scratch=scratch,
                    routed_scaling_factor=2.5,
                    peer_table_address=int(peer_tbl),
                    signal_table_address=int(sig_tbl),
                    shard_packs=int(shard_packs),
                    region_packs=int(region_packs),
                    bank_stride_packs=int(bank_stride),
                    ag_off_packs=int(ag_off),
                    stream=stream,
                )

            _launch()
            torch.cuda.synchronize(device)
            dist.barrier()

            all_res = [torch.empty_like(resid_out) for _ in range(4)]
            all_yn = [torch.empty_like(out["next_y_norm"]) for _ in range(4)]
            all_fp8 = [torch.empty_like(out["next_y_fp8"]) for _ in range(4)]
            dist.all_gather(all_res, resid_out)
            dist.all_gather(all_yn, out["next_y_norm"])
            dist.all_gather(all_fp8, out["next_y_fp8"])
            for r in range(1, 4):
                assert torch.equal(
                    all_res[0].view(torch.uint16), all_res[r].view(torch.uint16)
                ), f"TP4 GLM54 M={m} resid_out rank 0 vs {r} mismatch"
                assert torch.equal(
                    all_yn[0].view(torch.uint16), all_yn[r].view(torch.uint16)
                ), f"TP4 GLM54 M={m} next_y_norm rank 0 vs {r} mismatch"
                assert torch.equal(all_fp8[0], all_fp8[r]), (
                    f"TP4 GLM54 M={m} next_y_fp8 rank 0 vs {r} mismatch"
                )

            if m in (1, 6):
                sh_gu_all = [torch.empty_like(sh_gu_deq) for _ in range(4)]
                sh_dn_all = [torch.empty_like(sh_down_deq) for _ in range(4)]
                dist.all_gather(sh_gu_all, sh_gu_deq)
                dist.all_gather(sh_dn_all, sh_down_deq)
                if rank == 0:
                    bt_all = [bt] + [
                        _make_synthetic_bvt_weights(
                            experts=experts,
                            hidden_size=hidden_size,
                            inter_local=inter_local,
                            device=device,
                            seed=94000 + r * 71,
                        )[0]
                        for r in range(1, 4)
                    ]
                    ref = _full_bvt_layer_fp32_reference(
                        attn_outs_all=[attn_in] * 4,
                        positions=None,
                        cos_sin=None,
                        wo_a_deq_all=None,
                        wo_b_deq_all=None,
                        bvt_tensors_all=bt_all,
                        resid_in=resid_in,
                        attn_fn=None,
                        attn_scale=None,
                        attn_bias=None,
                        ffn_norm_w=None,
                        ffn_fn=None,
                        ffn_scale=None,
                        ffn_bias=None,
                        next_norm_w=next_norm_w,
                        router_w=router_w,
                        correction_bias=correction_bias,
                        num_valid_tokens=None,
                        sh_gu_deq_all=sh_gu_all,
                        sh_down_deq_all=sh_dn_all,
                        hidden_size=hidden_size,
                        inter_local=inter_local,
                        local_groups=1,
                        rank_dim=1024,
                        group_width=4096,
                        top_k=top_k,
                        swiglu_limit=None,
                        routed_scaling_factor=2.5,
                        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                        ffn_only=True,
                        use_mhc=False,
                        max_tokens=max_tokens,
                    )
                    _assert_close_cos(
                        resid_out,
                        ref["resid_out"],
                        label=f"TP4 GLM54 M={m} resid_out",
                        min_cos=0.9999,
                    )
                    _assert_close_cos(
                        out["next_y_norm"],
                        ref["next_y_norm"],
                        label=f"TP4 GLM54 M={m} next_y_norm",
                        min_cos=0.9999,
                    )
                dist.barrier()

            if m == 6:
                stream = torch.cuda.Stream(device=device)
                exp_res = resid_out.view(torch.uint16).clone()
                exp_yn = out["next_y_norm"].view(torch.uint16).clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream):
                    with torch.cuda.graph(graph, stream=stream):
                        _launch(stream=stream)
                stream.synchronize()
                dist.barrier()
                for _ in range(50):
                    with torch.cuda.stream(stream):
                        graph.replay()
                stream.synchronize()
                dist.barrier()
                assert torch.equal(resid_out.view(torch.uint16), exp_res), (
                    "TP4 GLM54 M=6 CUDA-graph 50-iter replay drift in resid_out"
                )
                assert torch.equal(out["next_y_norm"].view(torch.uint16), exp_yn), (
                    "TP4 GLM54 M=6 CUDA-graph 50-iter replay drift in next_y_norm"
                )

        channel.close()
        dist.destroy_process_group()
    except BaseException:  # pragma: no cover
        import traceback

        err_queue.put((rank, traceback.format_exc()))
        raise


def test_bvt_decode_ffn_no_mhc_glm54_tp4_p2p_cuda():
    """Real 4-GPU TP=4 P2P parity & CUDA-graph test for GLM-5.4 BvtDecodeFfnKernel (use_mhc=False)."""
    _require_sm120(4)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    try:
        mp.spawn(_bvt_glm54_tp4_worker, args=(port, q), nprocs=4, join=True)
    except Exception:
        while not q.empty():
            r, tb = q.get()
            print(f"\n--- Worker rank {r} traceback ---\n{tb}")
        raise
