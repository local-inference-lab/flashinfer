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

_BVT3_KMIX = 0x9E3779B1
_BVT3_KADD = 0x85EBCA6B

CODEC_CONTRACT_PAIR_E4M3_V1 = "bvt_pair_e4m3_v1"
MIN_LUT_ENTRIES = 16
MAX_LUT_ENTRIES = 16384
MAX_LUT_BYTES = MAX_LUT_ENTRIES * 2  # 32 KiB
SIGN_XOR_MODES: frozenset[str] = frozenset({"pair_msb", "none"})
SUPPORTED_ACTIVATIONS: frozenset[str] = frozenset({"silu", "relu2"})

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
}
PAIR8K_SUPPORTED_RATE_IDS: frozenset[int] = frozenset({0, 1, 3, 5, 6, 7})
PAIR8K_RESERVED_RATE_IDS: frozenset[int] = frozenset({2, 4, 8, 9, 10, 11})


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


def validate_pair8k_lut_u16(lut: torch.Tensor | np.ndarray) -> np.ndarray:
    """Validate a canonical 8 KiB single-table PAIR8K LUT (`uint16[4096]`, zero E4M3 NaN/Inf)."""
    arr2d, num_luts, lut_entries = validate_codebook_lut_u16(lut)
    if num_luts != 1 or lut_entries != 4096:
        raise ValueError(
            f"pair8k_lut_u16 must be uint16[4096] (or uint8[8192]); got shape=({num_luts}, {lut_entries})"
        )
    return arr2d[0]


def codebook_lut_sha256(lut: torch.Tensor | np.ndarray) -> str:
    """Return canonical SHA-256 hex digest of a validated codebook LUT."""
    arr2d, _, _ = validate_codebook_lut_u16(lut)
    return hashlib.sha256(arr2d.tobytes()).hexdigest()


pair8k_lut_sha256 = codebook_lut_sha256


def validate_pair8k_expert_rates(
    rates: torch.Tensor | np.ndarray, *, label: str = "expert_rates"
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
    bad = [r for r in unique_ids if r not in PAIR8K_SUPPORTED_RATE_IDS]
    if bad:
        detail = ", ".join(
            f"{r} ({PAIR8K_RATE_ID_NAMES[r]}, reserved/unimplemented)"
            if r in PAIR8K_RESERVED_RATE_IDS
            else f"{r} (unknown)"
            for r in bad
        )
        raise ValueError(
            f"{label} contains unsupported PAIR8K rate_id(s): {detail}; "
            f"supported single-plane IDs are {sorted(PAIR8K_SUPPORTED_RATE_IDS)}"
        )
    return unique_ids
