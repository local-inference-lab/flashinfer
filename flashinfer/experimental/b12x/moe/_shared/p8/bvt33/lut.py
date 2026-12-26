# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Self-contained canonical 8 KiB (4096 x uint16) E4M3xE4M3 PAIR8K lookup table builder."""

from __future__ import annotations

import functools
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
