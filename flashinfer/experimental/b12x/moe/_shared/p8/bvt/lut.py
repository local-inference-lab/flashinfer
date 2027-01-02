# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Self-contained canonical PAIR8K lookup table builder and bvt_pair_e4m3_v1 contract validation."""

from __future__ import annotations

import functools
import hashlib
import math
from typing import Iterable

import numpy as np
import torch

_BVT3_KMIX = 0xCB622CEC
_BVT3_KADD = 0x85EBCA6B

CODEC_CONTRACT_PAIR_E4M3_V1 = "bvt_pair_e4m3_v1"
# BVT-scoped gated ReLU^2 activation (kept out of shared MoE activation sets
# so non-BVT MoE kernels fail closed instead of falling through to SiLU).
GATED_RELU2 = "gated_relu2"
MIN_LUT_ENTRIES = 16
MAX_LUT_ENTRIES = 16384
MAX_LUT_BYTES = MAX_LUT_ENTRIES * 2  # 32 KiB
TILE_LAYOUTS: frozenset[str] = frozenset({"n16k128", "hyb_4x32", "hyb_n32k64"})
SIGN_XOR_MODES: frozenset[str] = frozenset(
    {
        "pair_msb",
        "pair_msb_swap",
        "none",
        "hyb_octant",
        "hyb_octant_dual2",
        "hash_msb_d2",
    }
)
SUPPORTED_ACTIVATIONS: frozenset[str] = frozenset(
    {"silu", GATED_RELU2, "clamped_relu2"}
)

PAIR8K_RATE_ID_NAMES: dict[int, str] = {
    0: "r150",
    1: "r200",
    2: "r225",
    3: "r250",
    4: "r275",
    5: "r300",
    6: "r350",
    7: "r400",
    8: "r500_dual2",
    9: "r550_dual2",
    10: "r600_dual2",
    11: "r175",
    12: "r450_dual2",
}
PAIR8K_SUPPORTED_RATE_IDS: frozenset[int] = frozenset({0, 1, 3, 5, 6, 7})
PAIR8K_DUAL2_RATE_IDS: frozenset[int] = frozenset({8, 9, 10, 12})
PAIR8K_RESERVED_RATE_IDS: frozenset[int] = frozenset({2, 4, 11})


@functools.lru_cache(maxsize=1)
def build_canonical_pair8k_u16() -> np.ndarray:
    """Return bit-exact deterministic canonical 4096-entry uint16 E4M3xE4M3 pair table (8 KiB)."""
    vals, codes = [], []
    for code in range(127):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        v = (
            (man / 8.0) * (2.0**-6)
            if exp == 0
            else (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        )
        vals.append(v)
        codes.append(code)
    e4m3_vals = np.array(vals, dtype=np.float64)
    e4m3_codes = np.array(codes, dtype=np.uint8)

    i = np.arange(128, dtype=np.float64)
    u = (i + 0.5) / 128.0
    q = (math.sqrt(2.0) * torch.erfinv(torch.tensor(u, dtype=torch.float64))).numpy()
    q = q / np.sqrt(np.mean(q**2)) * 2.2
    idx = np.argmin(np.abs(e4m3_vals[None, :] - q[:, None]), axis=1)
    pal_u8 = e4m3_codes[idx].astype(np.uint8)

    s12 = np.arange(4096, dtype=np.uint32)
    h12 = (
        (s12.astype(np.uint64) * np.uint64(_BVT3_KMIX) + np.uint64(_BVT3_KADD))
        & np.uint64(0xFFFFFFFF)
    ).astype(np.uint32)
    b0 = (h12 >> np.uint32(16)) & np.uint32(0xFF)
    b1 = (h12 >> np.uint32(24)) & np.uint32(0xFF)
    m0, s0 = b0 & 0x7F, (b0 >> 7).astype(np.uint8)
    m1, s1 = b1 & 0x7F, (b1 >> 7).astype(np.uint8)

    c0 = (pal_u8[m0] | (s0 << 7)).astype(np.uint16)
    c1 = (pal_u8[m1] | (s1 << 7)).astype(np.uint16)
    pair_u16 = (c0 | (c1 << np.uint16(8))).astype(np.uint16)
    pair_u16.setflags(write=False)
    return pair_u16


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def validate_codebook_lut_u16(
    lut: torch.Tensor | np.ndarray,
    *,
    active_rate_ids: Iterable[int] | None = None,
) -> tuple[np.ndarray, int, int]:
    """Validate a 1D `[lut_entries]` or 2D `[num_luts, lut_entries]` uint16 E4M3x2 codebook LUT.

    Returns ``(arr_2d_u16, num_luts, lut_entries)`` where ``arr_2d_u16`` is contiguous
    ``uint16[num_luts, lut_entries]``. Fails closed on bad dtype/shape, non-power-of-two
    ``lut_entries`` outside ``[16, 16384]`` (``32 B .. 32 KiB``), insufficient ``num_luts``
    for ``active_rate_ids``, or any OCP FP8 E4M3 NaN/Inf byte (``0x7F``/``0xFF``) in any active row.
    """
    if isinstance(lut, torch.Tensor):
        raw = np.ascontiguousarray(lut.detach().cpu().numpy())
    else:
        raw = np.ascontiguousarray(lut)

    if raw.dtype == np.uint16:
        if raw.ndim == 1:
            num_luts, lut_entries = 1, int(raw.shape[0])
            arr2d = raw.reshape(1, lut_entries)
        elif raw.ndim == 2:
            num_luts, lut_entries = int(raw.shape[0]), int(raw.shape[1])
            arr2d = raw
        else:
            raise ValueError(
                "codebook_lut_u16 must be 1D [lut_entries] or 2D [num_luts, lut_entries] uint16; "
                f"got shape={raw.shape}"
            )
    elif raw.dtype == np.uint8:
        if raw.ndim == 1 and int(raw.shape[0]) % 2 == 0:
            num_luts, lut_entries = 1, int(raw.shape[0]) // 2
            arr2d = raw.view(np.uint16).reshape(1, lut_entries)
        elif raw.ndim == 2 and int(raw.shape[1]) % 2 == 0:
            num_luts, lut_entries = int(raw.shape[0]), int(raw.shape[1]) // 2
            arr2d = raw.view(np.uint16).reshape(num_luts, lut_entries)
        else:
            raise ValueError(
                "codebook_lut_u8 must have even last dimension (2 * lut_entries); "
                f"got shape={raw.shape}"
            )
    else:
        raise ValueError(
            f"codebook_lut_u16 must have dtype uint16 (or uint8 byte view); got dtype={raw.dtype}"
        )

    if num_luts < 1:
        raise ValueError(f"codebook_lut_u16 requires num_luts >= 1; got {num_luts}")
    if (
        not _is_power_of_two(lut_entries)
        or lut_entries < MIN_LUT_ENTRIES
        or lut_entries > MAX_LUT_ENTRIES
    ):
        raise ValueError(
            f"codebook_lut_u16 lut_entries must be a power of 2 in [{MIN_LUT_ENTRIES}, {MAX_LUT_ENTRIES}] "
            f"(32 B .. 32 KiB); got {lut_entries}"
        )

    active_rows: list[int]
    if active_rate_ids is not None:
        rate_list = sorted({int(r) for r in active_rate_ids})
        if num_luts > 1 and rate_list and max(rate_list) >= num_luts:
            raise ValueError(
                f"Per-rate codebook_lut_u16 has num_luts={num_luts}, which is too small for "
                f"max active rate_id={max(rate_list)} (requires max_active_rate_id < num_luts)"
            )
        active_rows = [0] if num_luts == 1 else rate_list
    else:
        active_rows = list(range(num_luts))

    for row in active_rows:
        row_bytes = arr2d[row].view(np.uint8)
        if bool(((row_bytes & np.uint8(0x7F)) == np.uint8(0x7F)).any()):
            raise ValueError(
                f"codebook_lut_u16 row {row} contains forbidden OCP FP8 E4M3 NaN/Inf byte (0x7F or 0xFF)"
            )
    return arr2d, num_luts, lut_entries


def codebook_lut_sha256(
    lut: torch.Tensor | np.ndarray,
    *,
    active_rate_ids: Iterable[int] | None = None,
) -> str:
    """Return canonical SHA-256 hex digest of a validated codebook LUT."""
    arr2d, _, _ = validate_codebook_lut_u16(lut, active_rate_ids=active_rate_ids)
    return hashlib.sha256(arr2d.tobytes()).hexdigest()


def validate_pair8k_expert_rates(
    rates: torch.Tensor | np.ndarray,
    *,
    label: str = "expert_rates",
    allow_dual2: bool = False,
) -> tuple[int, ...]:
    """Fail closed if any expert declares a reserved/unimplemented/unknown rate_id.

    Returns sorted unique active rate IDs.
    """
    arr = (
        rates.detach().cpu().numpy()
        if isinstance(rates, torch.Tensor)
        else np.asarray(rates)
    )
    unique_ids = tuple(sorted(int(r) for r in np.unique(arr)))
    allowed = (
        PAIR8K_SUPPORTED_RATE_IDS | PAIR8K_DUAL2_RATE_IDS
        if allow_dual2
        else PAIR8K_SUPPORTED_RATE_IDS
    )
    bad = [r for r in unique_ids if r not in allowed]
    if bad:
        detail = ", ".join(
            f"{r} ({PAIR8K_RATE_ID_NAMES[r]}, reserved/unimplemented)"
            if r in PAIR8K_RESERVED_RATE_IDS
            else (
                f"{r} ({PAIR8K_RATE_ID_NAMES[r]}, dual-plane requires pair_msb_swap/hyb_octant_dual2)"
                if r in PAIR8K_DUAL2_RATE_IDS
                else f"{r} (unknown)"
            )
            for r in bad
        )
        raise ValueError(
            f"{label} contains unsupported PAIR8K rate_id(s): {detail}; "
            f"supported single-plane IDs are {sorted(PAIR8K_SUPPORTED_RATE_IDS)}"
        )
    return unique_ids


@functools.lru_cache(maxsize=4)
def build_canonical_hyb_e4m3_octant_u16(
    n_entries: int = 2048, target_rms: float = 2.2
) -> np.ndarray:
    """Return bit-exact deterministic HYB-E4M3 fundamental-octant (0 <= w0 <= w1) R2 E4M3x2 LUT."""
    vals, codes = [], []
    for code in range(127):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        v = (
            (man / 8.0) * (2.0**-6)
            if exp == 0
            else (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        )
        vals.append(v)
        codes.append(code)
    e4m3_vals = np.array(vals, dtype=np.float64)
    e4m3_codes = np.array(codes, dtype=np.uint8)

    g = 1.32471795724474602596
    idx = np.arange(1, int(n_entries) + 1, dtype=np.float64)
    eps = 0.5 / (float(n_entries) + 1.0)
    u1 = np.clip((0.5 + idx / g) % 1.0, eps, 1.0 - eps)
    u2 = np.clip((0.5 + idx / (g * g)) % 1.0, eps, 1.0 - eps)
    x = (math.sqrt(2.0) * torch.erfinv(torch.tensor(u1, dtype=torch.float64))).numpy()
    y = (math.sqrt(2.0) * torch.erfinv(torch.tensor(u2, dtype=torch.float64))).numpy()
    pts = np.stack([np.minimum(x, y), np.maximum(x, y)], axis=1)
    pts = pts / np.sqrt(np.mean(pts**2)) * float(target_rms)
    flat = np.abs(pts.reshape(-1))
    s_idx = np.argmin(np.abs(e4m3_vals[None, :] - flat[:, None]), axis=1)
    c_u8 = e4m3_codes[s_idx].reshape(int(n_entries), 2).astype(np.uint8)
    u16 = (
        c_u8[:, 0].astype(np.uint16) | (c_u8[:, 1].astype(np.uint16) << np.uint16(8))
    ).astype(np.uint16)
    u16.setflags(write=False)
    return u16


@functools.lru_cache(maxsize=8)
def build_canonical_hyb_e4m3_u16(
    n_entries: int = 4096,
    *,
    is_d4: bool = False,
    sigma: float = 16.0,
) -> np.ndarray:
    """Return bit-exact deterministic R2-polar E4M3x2 LUT for HYB-8K-D2 (is_d4=False) or HYB-4K-D4 (is_d4=True)."""
    vals, codes = [], []
    for code in range(127):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        v = (
            (man / 8.0) * (2.0**-6)
            if exp == 0
            else (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        )
        vals.append(v)
        codes.append(code)
    e4m3_vals = np.array(vals, dtype=np.float64)

    g = 1.32471795724474602596
    a1, a2 = 1.0 / g, 1.0 / (g * g)
    k = np.arange(1, int(n_entries) + 1, dtype=np.float64)
    u_r = np.clip((0.5 + k * a1) % 1.0, 0.5 / n_entries, 1.0 - 0.5 / n_entries)
    u_t = (0.5 + k * a2) % 1.0
    r = float(sigma) * np.sqrt(-2.0 * np.log(1.0 - u_r))
    theta = ((math.pi / 4.0) if is_d4 else (math.pi / 2.0)) * u_t
    w0 = r * np.sin(theta)
    w1 = r * np.cos(theta)
    if is_d4:
        w0, w1 = np.minimum(w0, w1), np.maximum(w0, w1)

    def _snap(x: np.ndarray) -> np.ndarray:
        xc = np.clip(x, 0.0, e4m3_vals[-1])
        idx = np.clip(np.searchsorted(e4m3_vals, xc), 0, 126)
        prev = np.maximum(idx - 1, 0)
        return np.where(
            np.abs(xc - e4m3_vals[prev]) <= np.abs(e4m3_vals[idx] - xc), prev, idx
        ).astype(np.uint8)

    c0 = _snap(w0)
    c1 = _snap(w1)
    if is_d4:
        c0, c1 = np.minimum(c0, c1), np.maximum(c0, c1)
    perm = np.argsort(
        (
            (np.arange(int(n_entries), dtype=np.uint64) * np.uint64(0xCB622CEC))
            & np.uint64(0xFFFFFFFF)
        )
    )
    c0, c1 = c0[perm], c1[perm]
    out = (c0.astype(np.uint16) | (c1.astype(np.uint16) << np.uint16(8))).astype(
        np.uint16
    )
    out.setflags(write=False)
    return out


def build_canonical_hyb8k_d2_u16(
    n_entries: int = 4096, sigma: float = 16.0
) -> np.ndarray:
    return build_canonical_hyb_e4m3_u16(n_entries=n_entries, is_d4=False, sigma=sigma)
