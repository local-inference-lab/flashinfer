# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Self-contained canonical 8 KiB (4096 x uint16) E4M3xE4M3 PAIR8K lookup table builder."""

from __future__ import annotations

import functools
import hashlib
import math

import numpy as np
import torch

_BVT3_KMIX = 0x9E3779B1
_BVT3_KADD = 0x85EBCA6B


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
}
PAIR8K_SUPPORTED_RATE_IDS: frozenset[int] = frozenset({1, 3, 5, 6, 7})
PAIR8K_RESERVED_RATE_IDS: frozenset[int] = frozenset({0, 2, 4, 8, 9, 10})


def validate_pair8k_lut_u16(lut: torch.Tensor | np.ndarray) -> np.ndarray:
    """Validate an 8 KiB PAIR8K lookup table (`uint16[4096]`, zero OCP FP8 E4M3 NaN/Inf bytes)."""
    if isinstance(lut, torch.Tensor):
        if lut.dtype == torch.uint16 and tuple(lut.shape) == (4096,):
            arr = np.ascontiguousarray(lut.detach().cpu().numpy(), dtype=np.uint16)
        elif lut.dtype == torch.uint8 and tuple(lut.shape) == (8192,):
            arr = np.ascontiguousarray(lut.detach().cpu().numpy(), dtype=np.uint8).view(
                np.uint16
            )
        else:
            raise ValueError(
                "pair8k_lut_u16 must be uint16[4096] (or uint8[8192]); "
                f"got dtype={lut.dtype}, shape={tuple(lut.shape)}"
            )
    else:
        raw = np.ascontiguousarray(lut)
        if raw.dtype == np.uint16 and raw.shape == (4096,):
            arr = raw
        elif raw.dtype == np.uint8 and raw.shape == (8192,):
            arr = raw.view(np.uint16)
        else:
            raise ValueError(
                "pair8k_lut_u16 must be uint16[4096] (or uint8[8192]); "
                f"got dtype={raw.dtype}, shape={raw.shape}"
            )
    raw_bytes = arr.view(np.uint8)
    if bool(((raw_bytes & np.uint8(0x7F)) == np.uint8(0x7F)).any()):
        raise ValueError(
            "pair8k_lut_u16 contains forbidden OCP FP8 E4M3 NaN/Inf byte (0x7F or 0xFF)"
        )
    return arr


def pair8k_lut_sha256(lut: torch.Tensor | np.ndarray) -> str:
    """Return canonical SHA-256 hex digest of a validated 8 KiB PAIR8K lookup table."""
    arr = validate_pair8k_lut_u16(lut)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def validate_pair8k_expert_rates(
    rates: torch.Tensor | np.ndarray, *, label: str = "expert_rates"
) -> None:
    """Fail closed if any expert declares an unimplemented, reserved, or unknown PAIR8K rate_id."""
    arr = (
        rates.detach().cpu().numpy()
        if isinstance(rates, torch.Tensor)
        else np.asarray(rates)
    )
    unique_ids = sorted(int(r) for r in np.unique(arr))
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
