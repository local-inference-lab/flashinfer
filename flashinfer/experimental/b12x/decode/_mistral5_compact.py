"""GPU online packer and metadata for Unified Static-Dead + Dynamic-ReLU2 Compact-Sparse MoE.

Converts logical MXFP4 routed expert weights ``(w1, s1, w2, s2)`` on GPU during model loading
(zero offline checkpoint conversion, zero FP8 bloat) into a single unified VRAM representation
shared across Tiny Decode (M=1..8), Mid Decode (M=9..128), and Prefill (M>=129):

  1. **Jagged W1 (MXFP4 + 1-bit CSF):**
     Prunes statically dead W2 columns (where every row of W2 column k has ``(nibble & 0x7) == 0``),
     compacts live W1 rows per expert padded to a multiple of 128 (``K_pad128[e]``), concatenates
     all ``Total_N128`` tiles as virtual 128-row experts, and encodes their scales via unmodified
     ``encode_csf_source`` + ``prepare_csf_payload(destination=2, group_rows=128)``.

  2. **Transposed K-major W2_T (6-bit E4M1 or 5-bit E3M1, zero block scales):**
     Stores ONLY live K rows contiguously per expert (``[Total_K_live, row_u32s]``) with a single
     per-row UE8M0 power-of-two scale ``w2_s_row[E, latent_dim]`` (clamped to ``[0, 254]``).
       - ``e4m1`` (6-bit: 1s+4e+1m): 96 B per N128 tile (3 planes x 8 u32). Exact across 15 normal
         exponent octaves (``e_max - e_min <= 14``, plus exact subnormal ``ef == 0`` with ``m == 0``
         and ``e_max <= 262``), unpacking directly to native FP8 E4M3 with 0 LUTs, 0 branches, and
         0 reachable NaNs. Non-zero entries below ``s_row - 7`` underflow to 0 and are counted in
         ``w2_underflow_count``.
       - ``e3m1`` (5-bit: 1s+3e+1m): 80 B per N128 tile (16 mag u32 + 4 sign u32). Exact across 7
         normal exponent octaves (``e_max - e_min <= 6``, plus subnormal ``ef == 0`` with ``m == 0``,
         provided ``e_max <= 254``), unpacking directly to native FP8 E4M3 via ``0x10204080`` sign
         broadcast with 0 LUTs and 0 branches. Entries below ``s_row - 7`` underflow to 0
         (``w2_underflow_count``) and entries with ``ef > 7`` (``e_max > 254``) clamp to ``ef = 7``
         (``w2_overflow_count``). ``W2_COMPACT_AUTO`` selects ``e3m1`` only when both the global
         dead fraction is below ``W2_COMPACT_AUTO_DEAD_THRESHOLD`` and every non-zero row fits
         within E3M1's exponent dynamic range (``e_max - e_min <= 7`` and ``e_max <= 254``);
         otherwise it falls back to ``e4m1``.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import torch

from b12x._lib.quant._csf_prepare import prepare_csf_payload
from b12x._lib.quant.csf_blocks import BlockStorageLayout
from b12x._lib.quant.csf_encode import encode_csf_source
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    apply_w4a8_canonical_lane_u32,
    apply_w4a8_nibble_split_u32,
    normalize_w4a8_weight_pack,
)

W2_COMPACT_E4M1 = "e4m1"
W2_COMPACT_E3M1 = "e3m1"
W2_COMPACT_AUTO = "auto"
W2_COMPACT_AUTO_DEAD_THRESHOLD = 0.10


@dataclass(frozen=True)
class Mistral5CompactMoEWeights:
    """Unified VRAM-resident jagged W1 (MXFP4+CSF) + K-major W2_T (E4M1/E3M1) expert weights."""

    experts: int
    latent_dim: int
    inter_local: int
    total_n128: int
    total_k_live: int
    w2_format: str
    weight_pack: str
    # Jagged W1 [total_n128, latent_dim // 128, 4, 4, 32, 4] int32 + unmodified 1-bit CSF payload
    w1_rp: torch.Tensor
    w1_csf_storage: torch.Tensor
    w1_csf_codes_off: int
    w1_csf_pb_off: int
    w1_csf_off_off: int
    w1_csf_rec_off: int
    w1_csf_pages: int
    w1_csf_prefixes: int
    w1_csf_code_bytes: int
    # Per-expert jagged index tables
    expert_n128_off: torch.Tensor  # int32 [E + 1]
    expert_k_live: torch.Tensor  # int32 [E]
    expert_k_off: torch.Tensor  # int32 [E + 1]
    # Transposed K-major W2_T [total_k_live, row_u32s] int32 + per-row UE8M0 scale [E, latent_dim] uint8
    w2_t: torch.Tensor
    w2_s_row: torch.Tensor
    # Expert global scales
    alpha1: torch.Tensor
    alpha2: torch.Tensor
    dead_frac: float = 0.0
    w2_underflow_count: int = 0
    w2_overflow_count: int = 0

    @property
    def row_u32s(self) -> int:
        n128 = self.latent_dim // 128
        return n128 * (24 if self.w2_format == W2_COMPACT_E4M1 else 20)

    def nbytes(self) -> int:
        tensors = (
            self.w1_rp,
            self.w1_csf_storage,
            self.expert_n128_off,
            self.expert_k_live,
            self.expert_k_off,
            self.w2_t,
            self.w2_s_row,
            self.alpha1,
            self.alpha2,
        )
        return sum(int(t.numel() * t.element_size()) for t in tensors)


def repack_w1_n128_flat(
    w1_flat: torch.Tensor,
    *,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    allocate=None,
) -> torch.Tensor:
    """Repack flat ``[T_n128, 128, K//2]`` uint8 MXFP4 into lane-major N128/K128 int32 tiles.

    Output shape: ``[T_n128, K // 128, 4, 4, 32, 4]`` int32 (2048 int32 words per N128 x K128 tile),
    matching the exact ``(k32=4, n8c=4, r8=8, cgrp=4, n8i=4)`` lane layout of ``repack_w4a8_weights``.
    """
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    if (
        w1_flat.ndim != 3
        or w1_flat.dtype != torch.uint8
        or int(w1_flat.shape[1]) != 128
    ):
        raise ValueError(
            f"Expected [T_n128, 128, K//2] uint8, got {w1_flat.dtype} {tuple(w1_flat.shape)}"
        )
    t_n128 = int(w1_flat.shape[0])
    k = int(w1_flat.shape[2]) * 2
    if k % 128 != 0:
        raise ValueError(f"K={k} must be divisible by 128")
    k_tiles = k // 128

    alloc = torch.empty if allocate is None else allocate
    out = alloc(
        (t_n128, k_tiles, 4, 4, 32, 4), dtype=torch.int32, device=w1_flat.device
    )
    chunk = max(1, min(t_n128, 512))
    for t0 in range(0, t_n128, chunk):
        t1 = min(t_n128, t0 + chunk)
        b_u32 = (
            w1_flat[t0:t1].contiguous().view(torch.int32).reshape(t1 - t0, 128, k // 8)
        )
        # [chunk, n8c=4, n8i=4, r8=8, k_tiles, k32=4, cgrp=4]
        b = b_u32.reshape(t1 - t0, 4, 4, 8, k_tiles, 4, 4)
        # -> [chunk, k_tiles, k32=4, n8c=4, r8=8, cgrp=4, n8i=4]
        b_perm = b.permute(0, 4, 5, 1, 3, 6, 2)
        if resolved_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT:
            b_perm = apply_w4a8_canonical_lane_u32(b_perm)
            b_perm = apply_w4a8_nibble_split_u32(b_perm)
        out[t0:t1].copy_(b_perm.reshape(t1 - t0, k_tiles, 4, 4, 32, 4))
    return out


def _pack_w2_expert_e4m1(
    mag_live: torch.Tensor,
    sgn_live: torch.Tensor,
    sb_live: torch.Tensor,
    mag_exp_lut: torch.Tensor,
    mag_m_lut: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Encode one expert's live W2 ``[H, K_live]`` into 6-bit E4M1 ``[K_live, (H//128)*24]`` int32 + ``s_row[H]``.

    Returns ``(packed, s_row, underflow_count, overflow_count)`` where
    ``underflow_count`` counts non-zero weights with ``ef < 0`` (zeroed) and
    ``overflow_count`` counts non-zero weights with ``ef > 15`` (clamped to 15).
    """
    h, k_live = int(mag_live.shape[0]), int(mag_live.shape[1])
    device = mag_live.device
    n128 = h // 128
    if k_live == 0:
        return (
            torch.empty((0, n128 * 24), dtype=torch.int32, device=device),
            torch.full((h,), 127, dtype=torch.uint8, device=device),
            0,
            0,
        )

    nz = mag_live != 0
    ew = mag_exp_lut[mag_live.long()] + sb_live.to(torch.int16)
    m_bit = mag_m_lut[mag_live.long()]
    e_max = torch.where(nz, ew, torch.full_like(ew, -10000)).max(dim=1).values
    row_has_nz = nz.any(dim=1)
    s_row = torch.where(
        row_has_nz,
        (e_max - 8).clamp(0, 254),
        torch.full_like(e_max, 127),
    ).to(torch.uint8)

    ef = ew - s_row.to(torch.int16).unsqueeze(1) + 7  # [H, K_live]
    underflow_count = int((nz & (ef < 0)).sum().item())
    overflow_count = int((nz & (ef > 15)).sum().item())
    sgn_u8 = sgn_live.to(torch.uint8)
    # Normal range ef in [1..15] (clamp >15 to 15)
    ef_clamped = ef.clamp(0, 15).to(torch.uint8)
    normal_code = (sgn_u8 << 5) | (ef_clamped << 1) | m_bit
    # Subnormal ef == 0: m==0 -> exact 1.0*2^-7 (code = (sgn<<5)|1); m==1 -> nearest 1.0*2^-6 (code = (sgn<<5)|2)
    sub_code = (sgn_u8 << 5) | torch.where(
        m_bit == 0, torch.ones_like(m_bit), torch.full_like(m_bit, 2)
    )
    code6 = torch.where(
        nz & (ef >= 1),
        normal_code,
        torch.where(nz & (ef == 0), sub_code, torch.zeros_like(m_bit)),
    )  # [H, K_live] uint8, values in 0..63, canonical 0x00 for zero!

    # Transpose to K-major [K_live, N128, 4, 32]
    ct = code6.transpose(0, 1).contiguous().reshape(k_live, n128, 4, 32)
    c0, c1, c2, c3 = ct[:, :, 0, :], ct[:, :, 1, :], ct[:, :, 2, :], ct[:, :, 3, :]
    p0 = ((c0 << 2) & 0xFC) | (c3 & 0x03)
    p1 = ((c1 << 2) & 0xFC) | ((c3 >> 2) & 0x03)
    p2 = ((c2 << 2) & 0xFC) | ((c3 >> 4) & 0x03)
    planes = torch.stack(
        (p0, p1, p2), dim=2
    ).contiguous()  # [K_live, N128, 3, 32] uint8
    return (
        planes.view(torch.int32).reshape(k_live, n128 * 24),
        s_row,
        underflow_count,
        overflow_count,
    )


def _pack_w2_expert_e3m1(
    mag_live: torch.Tensor,
    sgn_live: torch.Tensor,
    sb_live: torch.Tensor,
    mag_exp_lut: torch.Tensor,
    mag_m_lut: torch.Tensor,
    bit_shifts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Encode one expert's live W2 ``[H, K_live]`` into 5-bit E3M1 ``[K_live, (H//128)*20]`` int32 + ``s_row[H]``.

    Returns ``(packed, s_row, underflow_count, overflow_count)`` where
    ``underflow_count`` counts non-zero weights with ``ef < 0`` (zeroed) and
    ``overflow_count`` counts non-zero weights with ``ef > 7`` (clamped to 7,
    reachable when ``e_max > 254``).
    """
    h, k_live = int(mag_live.shape[0]), int(mag_live.shape[1])
    device = mag_live.device
    n128 = h // 128
    if k_live == 0:
        return (
            torch.empty((0, n128 * 20), dtype=torch.int32, device=device),
            torch.full((h,), 127, dtype=torch.uint8, device=device),
            0,
            0,
        )

    nz = mag_live != 0
    ew = mag_exp_lut[mag_live.long()] + sb_live.to(torch.int16)
    m_bit = mag_m_lut[mag_live.long()]
    e_max = torch.where(nz, ew, torch.full_like(ew, -10000)).max(dim=1).values
    row_has_nz = nz.any(dim=1)
    s_row = torch.where(
        row_has_nz,
        e_max.clamp(0, 254),
        torch.full_like(e_max, 127),
    ).to(torch.uint8)

    ef = ew - s_row.to(torch.int16).unsqueeze(1) + 7  # [H, K_live]
    underflow_count = int((nz & (ef < 0)).sum().item())
    overflow_count = int((nz & (ef > 7)).sum().item())
    ef_clamped = ef.clamp(0, 7).to(torch.uint8)
    normal_mag = (ef_clamped << 1) | m_bit
    sub_mag = torch.where(m_bit == 0, torch.ones_like(m_bit), torch.full_like(m_bit, 2))
    mag4 = torch.where(
        nz & (ef >= 1),
        normal_mag,
        torch.where(nz & (ef == 0), sub_mag, torch.zeros_like(m_bit)),
    )  # [H, K_live] uint8 in 0..15
    sgn1 = torch.where(mag4 != 0, sgn_live.to(torch.uint8), torch.zeros_like(mag4))

    # Transpose to K-major
    mt = mag4.transpose(0, 1).contiguous().reshape(k_live, n128, 16, 2, 4)
    mag_bytes = (mt[:, :, :, 0, :] & 0x0F) | ((mt[:, :, :, 1, :] & 0x0F) << 4)
    mag_i32 = mag_bytes.contiguous().view(torch.int32).reshape(k_live, n128, 16)

    st = sgn1.transpose(0, 1).contiguous().reshape(k_live, n128, 4, 32).to(torch.int64)
    sgn_u32 = (st << bit_shifts).sum(dim=-1)  # [K_live, N128, 4] int64 in [0, 2^32-1]
    sgn_i32 = torch.where(sgn_u32 >= 0x80000000, sgn_u32 - 0x100000000, sgn_u32).to(
        torch.int32
    )

    packed = (
        torch.cat((mag_i32, sgn_i32), dim=2).contiguous().reshape(k_live, n128 * 20)
    )
    return packed, s_row, underflow_count, overflow_count


def unpack_w2_compact_to_f32(
    w2_t: torch.Tensor,
    w2_s_row: torch.Tensor,
    expert_k_off: torch.Tensor,
    expert_id: int,
    *,
    w2_format: str,
    latent_dim: int,
) -> torch.Tensor:
    """Reference GPU unpacker returning ``[latent_dim, K_live]`` float32 for bit-exact verification."""
    k0 = int(expert_k_off[expert_id].item())
    k1 = int(expert_k_off[expert_id + 1].item())
    k_live = k1 - k0
    device = w2_t.device
    if k_live == 0:
        return torch.empty((latent_dim, 0), dtype=torch.float32, device=device)

    n128 = latent_dim // 128
    rows_i32 = w2_t[k0:k1].contiguous()
    if w2_format == W2_COMPACT_E4M1:
        p = (
            rows_i32.reshape(k_live, n128, 3, 8)
            .view(torch.uint8)
            .reshape(k_live, n128, 3, 32)
        )
        p0, p1, p2 = p[:, :, 0, :], p[:, :, 1, :], p[:, :, 2, :]
        fp8_0 = p0 & 0xFC
        fp8_1 = p1 & 0xFC
        fp8_2 = p2 & 0xFC
        fp8_3 = ((p0 & 0x03) << 2) | ((p1 & 0x03) << 4) | ((p2 & 0x03) << 6)
        fp8 = (
            torch.stack((fp8_0, fp8_1, fp8_2, fp8_3), dim=2)
            .contiguous()
            .reshape(k_live, latent_dim)
        )
    elif w2_format == W2_COMPACT_E3M1:
        blk = rows_i32.reshape(k_live, n128, 20)
        mag_u8 = (
            blk[:, :, :16].contiguous().view(torch.uint8).reshape(k_live, n128, 16, 4)
        )
        sgn_u32 = blk[:, :, 16:].to(torch.int64) & 0xFFFFFFFF  # [K_live, N128, 4]
        bits = torch.arange(32, dtype=torch.int64, device=device)
        sgn_bits = (
            ((sgn_u32.unsqueeze(-1) >> bits) & 1)
            .to(torch.uint8)
            .reshape(k_live, n128, 16, 2, 4)
        )
        fp8_lo = ((mag_u8 & 0x0F) << 2) | (sgn_bits[:, :, :, 0, :] << 7)
        fp8_hi = ((mag_u8 & 0xF0) >> 2) | (sgn_bits[:, :, :, 1, :] << 7)
        fp8 = (
            torch.stack((fp8_lo, fp8_hi), dim=3)
            .contiguous()
            .reshape(k_live, latent_dim)
        )
    else:
        raise ValueError(f"Unsupported w2_format: {w2_format!r}")

    f_mat = (
        fp8.view(torch.float8_e4m3fn).float().transpose(0, 1).contiguous()
    )  # [H, K_live]
    scale = torch.pow(2.0, w2_s_row[expert_id].float() - 127.0).unsqueeze(1)
    return f_mat * scale


def pack_mistral5_compact_moe(
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    alpha1: torch.Tensor,
    alpha2: torch.Tensor,
    *,
    w2_format: str = W2_COMPACT_AUTO,
    weight_pack: str = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    allocate=None,
    group=None,
    strict: bool = False,
) -> Mistral5CompactMoEWeights:
    """Pack logical MXFP4 experts on GPU into unified jagged W1 (MXFP4+CSF) + K-major W2_T (E4M1/E3M1)."""
    if w1.ndim != 3 or w2.ndim != 3 or s1.ndim != 3 or s2.ndim != 3:
        raise ValueError("Expected 3D tensors (w1, s1, w2, s2)")
    device = w1.device
    if device.type != "cuda":
        raise ValueError("pack_mistral5_compact_moe requires CUDA tensors")
    experts, inter_local, h_half = (int(d) for d in w1.shape)
    latent_dim = h_half * 2
    if experts <= 0 or experts > 512:
        raise ValueError(
            f"pack_mistral5_compact_moe requires 1 <= experts <= 512, got {experts}"
        )
    if inter_local <= 0 or inter_local > 4096 or inter_local % 128 != 0:
        raise ValueError(
            f"pack_mistral5_compact_moe requires inter_local in [128, 4096] divisible by 128, got {inter_local}"
        )
    if latent_dim <= 0 or latent_dim % 128 != 0:
        raise ValueError(f"latent_dim={latent_dim} must be a positive multiple of 128")
    if (
        tuple(s1.shape) != (experts, inter_local, latent_dim // 32)
        or tuple(w2.shape) != (experts, latent_dim, inter_local // 2)
        or tuple(s2.shape) != (experts, latent_dim, inter_local // 32)
    ):
        raise ValueError("Mismatched (w1, s1, w2, s2) shapes")

    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    alloc = torch.empty if allocate is None else allocate

    # Step 1: Detect live W2 columns per expert (chunked over 64 experts for tiny transient VRAM)
    live_mask = torch.empty((experts, inter_local), dtype=torch.bool, device=device)
    for e0 in range(0, experts, 64):
        e1 = min(experts, e0 + 64)
        w2c = w2[e0:e1]
        lo_nz = (w2c & 0x07) != 0
        hi_nz = ((w2c >> 4) & 0x07) != 0
        col_nz = (
            torch.stack((lo_nz, hi_nz), dim=-1)
            .reshape(e1 - e0, latent_dim, inter_local)
            .any(dim=1)
        )
        live_mask[e0:e1] = col_nz

    k_live_i32 = live_mask.sum(dim=1, dtype=torch.int32)
    k_pad128_i32 = ((k_live_i32 + 127) // 128) * 128
    n128_per_e = k_pad128_i32 // 128

    expert_k_off = alloc((experts + 1,), dtype=torch.int32, device=device)
    expert_k_off[0].zero_()
    torch.cumsum(k_live_i32, dim=0, dtype=torch.int32, out=expert_k_off[1:])

    expert_n128_off = alloc((experts + 1,), dtype=torch.int32, device=device)
    expert_n128_off[0].zero_()
    torch.cumsum(n128_per_e, dim=0, dtype=torch.int32, out=expert_n128_off[1:])

    expert_k_live = alloc((experts,), dtype=torch.int32, device=device)
    expert_k_live.copy_(k_live_i32)

    total_k_live = int(expert_k_off[-1].item())
    total_n128 = int(expert_n128_off[-1].item())
    dead_frac = 1.0 - float(total_k_live) / float(experts * inter_local)

    mag_exp_lut = torch.tensor(
        [-1000, -1, 0, 0, 1, 1, 2, 2], dtype=torch.int16, device=device
    )
    mag_m_lut = torch.tensor([0, 0, 0, 1, 0, 1, 0, 1], dtype=torch.uint8, device=device)
    bit_shifts = torch.arange(32, dtype=torch.int64, device=device)

    if w2_format == W2_COMPACT_AUTO:
        # Measure per-row exponent span and peak exponent across all experts so E3M1
        # is selected only when every non-zero row fits within E3M1's dynamic range
        # (max(ew) - min(ew) <= 7 and max(ew) <= 254).
        local_max_span = 0
        local_max_e = 0
        for e0 in range(0, experts, 64):
            e1 = min(experts, e0 + 64)
            w2c = w2[e0:e1]
            mag_c = torch.stack((w2c & 0x07, (w2c >> 4) & 0x07), dim=-1).reshape(
                e1 - e0, latent_dim, inter_local
            )
            nz_c = mag_c != 0
            sb_c = s2[e0:e1].repeat_interleave(32, dim=2)
            ew_c = mag_exp_lut[mag_c.long()] + sb_c.to(torch.int16)
            e_hi = (
                torch.where(nz_c, ew_c, torch.full_like(ew_c, -10000)).max(dim=2).values
            )
            e_lo = (
                torch.where(nz_c, ew_c, torch.full_like(ew_c, 10000)).min(dim=2).values
            )
            row_nz = nz_c.any(dim=2)
            if bool(row_nz.any().item()):
                span_c = int((e_hi[row_nz] - e_lo[row_nz]).max().item())
                peak_c = int(e_hi[row_nz].max().item())
                if span_c > local_max_span:
                    local_max_span = span_c
                if peak_c > local_max_e:
                    local_max_e = peak_c
        global_dead_frac = dead_frac
        global_max_span = local_max_span
        global_max_e = local_max_e
        if group is not None:
            import torch.distributed as dist

            counts = torch.tensor(
                [total_k_live, experts * inter_local], dtype=torch.int64, device=device
            )
            dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=group)
            c_live, c_tot = int(counts[0].item()), int(counts[1].item())
            del counts
            dr = torch.tensor(
                [local_max_span, local_max_e], dtype=torch.int64, device=device
            )
            dist.all_reduce(dr, op=dist.ReduceOp.MAX, group=group)
            global_max_span, global_max_e = int(dr[0].item()), int(dr[1].item())
            del dr
            torch.cuda.synchronize(device)
            global_dead_frac = 1.0 - float(c_live) / float(max(c_tot, 1))
        e3m1_fits = global_max_span <= 7 and global_max_e <= 254
        resolved_fmt = (
            W2_COMPACT_E3M1
            if (global_dead_frac < W2_COMPACT_AUTO_DEAD_THRESHOLD and e3m1_fits)
            else W2_COMPACT_E4M1
        )
    elif w2_format in (W2_COMPACT_E4M1, W2_COMPACT_E3M1):
        resolved_fmt = w2_format
    else:
        raise ValueError(f"Unsupported w2_format: {w2_format!r}")

    # Step 2: Compact live W1 rows into flat [total_n128, 128, H//2] + s1_flat [total_n128, 128, H//32]
    w1_flat = torch.zeros((total_n128 * 128, h_half), dtype=torch.uint8, device=device)
    s1_flat = torch.full(
        (total_n128 * 128, latent_dim // 32), 127, dtype=torch.uint8, device=device
    )
    k_live_cpu = k_live_i32.cpu().tolist()
    n128_off_cpu = expert_n128_off.cpu().tolist()
    k_off_cpu = expert_k_off.cpu().tolist()

    for e in range(experts):
        kl = k_live_cpu[e]
        if kl == 0:
            continue
        r0 = n128_off_cpu[e] * 128
        if kl == inter_local:
            w1_flat[r0 : r0 + kl].copy_(w1[e])
            s1_flat[r0 : r0 + kl].copy_(s1[e])
        else:
            idx = live_mask[e].nonzero(as_tuple=False).squeeze(-1)
            w1_flat[r0 : r0 + kl].copy_(w1[e].index_select(0, idx))
            s1_flat[r0 : r0 + kl].copy_(s1[e].index_select(0, idx))

    w1_rp = repack_w1_n128_flat(
        w1_flat.view(total_n128, 128, h_half),
        weight_pack=resolved_pack,
        allocate=allocate,
    )
    del w1_flat

    # Encode jagged W1 scales with unmodified 1-bit CSF (destination=2, group_rows=128)
    s1_3d = s1_flat.view(total_n128, 128, latent_dim // 32).contiguous()
    csf_source = encode_csf_source(s1_3d, quantization="mxfp4")
    del s1_flat, s1_3d
    clamp_table = torch.arange(256, device=device).clamp_max_(247).to(torch.uint8)
    csf_payload = prepare_csf_payload(
        csf_source,
        destination=2,
        rotation=0,
        group_rows=128,
        value_table=clamp_table,
        allocate=allocate,
    )
    del csf_source
    layout = BlockStorageLayout(128, latent_dim // 32, total_n128, "mxfp4", True)

    # Step 3: Pack transposed K-major W2_T (E4M1 or E3M1) + per-row UE8M0 S_row
    n128 = latent_dim // 128
    row_u32s = n128 * (24 if resolved_fmt == W2_COMPACT_E4M1 else 20)
    w2_t = alloc((total_k_live, row_u32s), dtype=torch.int32, device=device)
    w2_s_row = alloc((experts, latent_dim), dtype=torch.uint8, device=device)

    total_w2_underflow = 0
    total_w2_overflow = 0
    for e in range(experts):
        kl = k_live_cpu[e]
        k0 = k_off_cpu[e]
        if kl == 0:
            w2_s_row[e].fill_(127)
            continue
        w2e = w2[e]  # [H, I//2]
        mag_all = torch.stack((w2e & 0x07, (w2e >> 4) & 0x07), dim=-1).reshape(
            latent_dim, inter_local
        )
        sgn_all = torch.stack(((w2e & 0x08) != 0, (w2e & 0x80) != 0), dim=-1).reshape(
            latent_dim, inter_local
        )
        sb_all = s2[e].repeat_interleave(32, dim=1)  # [H, I]
        if kl == inter_local:
            mag_live, sgn_live, sb_live = mag_all, sgn_all, sb_all
        else:
            idx = live_mask[e].nonzero(as_tuple=False).squeeze(-1)
            mag_live = mag_all.index_select(1, idx)
            sgn_live = sgn_all.index_select(1, idx)
            sb_live = sb_all.index_select(1, idx)
        if resolved_fmt == W2_COMPACT_E4M1:
            packed_e, sr_e, uf_e, of_e = _pack_w2_expert_e4m1(
                mag_live, sgn_live, sb_live, mag_exp_lut, mag_m_lut
            )
        else:
            packed_e, sr_e, uf_e, of_e = _pack_w2_expert_e3m1(
                mag_live, sgn_live, sb_live, mag_exp_lut, mag_m_lut, bit_shifts
            )
        total_w2_underflow += uf_e
        total_w2_overflow += of_e
        w2_t[k0 : k0 + kl].copy_(packed_e)
        w2_s_row[e].copy_(sr_e)

    if total_w2_underflow > 0 or total_w2_overflow > 0:
        msg = (
            f"pack_mistral5_compact_moe ({resolved_fmt}): out-of-range W2 exponents detected "
            f"(underflow_zeroed={total_w2_underflow}, overflow_clamped={total_w2_overflow})"
        )
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    a1_out = alloc((experts,), dtype=torch.float32, device=device)
    a1_out.copy_(alpha1.float())
    a2_out = alloc((experts,), dtype=torch.float32, device=device)
    a2_out.copy_(alpha2.float())

    return Mistral5CompactMoEWeights(
        experts=experts,
        latent_dim=latent_dim,
        inter_local=inter_local,
        total_n128=total_n128,
        total_k_live=total_k_live,
        w2_format=resolved_fmt,
        weight_pack=resolved_pack,
        w1_rp=w1_rp,
        w1_csf_storage=csf_payload.storage,
        w1_csf_codes_off=int(layout.codes),
        w1_csf_pb_off=int(layout.page_bases),
        w1_csf_off_off=int(layout.offsets),
        w1_csf_rec_off=int(layout.source_records),
        w1_csf_pages=int(layout.pages),
        w1_csf_prefixes=int(layout.prefixes),
        w1_csf_code_bytes=int(layout.code_bytes),
        expert_n128_off=expert_n128_off,
        expert_k_live=expert_k_live,
        expert_k_off=expert_k_off,
        w2_t=w2_t,
        w2_s_row=w2_s_row,
        alpha1=a1_out,
        alpha2=a2_out,
        dead_frac=dead_frac,
        w2_underflow_count=total_w2_underflow,
        w2_overflow_count=total_w2_overflow,
    )
