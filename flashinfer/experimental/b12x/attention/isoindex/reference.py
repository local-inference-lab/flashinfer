# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isoindex)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch tables, Bures-Wasserstein gauge, and FP32 reference for IsoIndex."""

from __future__ import annotations

from contextlib import nullcontext
import functools
import math
from dataclasses import dataclass

import torch

COARSE_EDGE = 0.981599


@functools.cache
def _cached_nested_tables_cpu(
    lsb_bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.device("cpu"):

        def _cdf(x):
            return torch.special.ndtr(x)

        def _ppf(p):
            return torch.special.ndtri(p)

        def _pdf(x):
            return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

        edges = [-10.0, -COARSE_EDGE, 0.0, COARSE_EDGE, 10.0]
        k_levels = 1 << lsb_bits
        all_c, all_t = [], []
        for b in range(4):
            lo = torch.tensor(edges[b], dtype=torch.float64)
            hi = torch.tensor(edges[b + 1], dtype=torch.float64)
            qs = torch.linspace(
                _cdf(lo).item(), _cdf(hi).item(), k_levels + 1, dtype=torch.float64
            )
            t = _ppf(qs[1:-1].clamp(1e-12, 1.0 - 1e-12))
            c = torch.zeros(k_levels, dtype=torch.float64)
            for _ in range(60):
                bounds = torch.cat([lo.unsqueeze(0), t, hi.unsqueeze(0)])
                a, bb = bounds[:-1], bounds[1:]
                mass = (_cdf(bb) - _cdf(a)).clamp(min=1e-15)
                c = (_pdf(a) - _pdf(bb)) / mass
                t = 0.5 * (c[:-1] + c[1:])
            all_c.append(c)
            all_t.append(t)
        lut = torch.stack(all_c, dim=0).reshape(-1).to(dtype=torch.float32).contiguous()
        sub_t = torch.stack(all_t, dim=0).to(dtype=torch.float32).contiguous()
        return lut, sub_t


def compute_nested_tables_cpu(
    lsb_bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute conditional Lloyd-Max centroids and thresholds on CPU (zero CUDA allocs)."""
    if lsb_bits not in (2, 4):
        raise ValueError(f"lsb_bits must be 2 or 4, got {lsb_bits}")
    lut, sub_t = _cached_nested_tables_cpu(lsb_bits)
    return lut.clone(), sub_t.clone()


def compute_nested_tables(
    lsb_bits: int,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute conditional Lloyd-Max centroids and thresholds inside the 4 coarse bins."""
    lut, sub_t = compute_nested_tables_cpu(lsb_bits)
    return (
        lut.to(device=device, dtype=torch.float32).contiguous(),
        sub_t.to(device=device, dtype=torch.float32).contiguous(),
    )


def make_rademacher_128(
    device: torch.device | str = "cpu",
    seed: int = 2026,
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return (
        (
            torch.randint(0, 2, (128,), generator=g, device="cpu", dtype=torch.int8) * 2
            - 1
        )
        .float()
        .to(device)
        .contiguous()
    )


@dataclass(frozen=True)
class IsoIndexGauge:
    """Per-layer Mean-Centered Block Bures-Wasserstein gauge (33 KiB/layer)."""

    mu_k_nope: torch.Tensor  # [64] f32
    gq_rope: torch.Tensor  # [64] f32
    gk_rope: torch.Tensor  # [64] f32
    GQ_nope: torch.Tensor  # [64, 64] f32 (strictly symmetric SPD)
    GK_nope: torch.Tensor  # [64, 64] f32 (strictly symmetric SPD)
    rad128: torch.Tensor  # [128] f32

    def __post_init__(self) -> None:
        dev0 = self.mu_k_nope.device
        for nm, t, shp in (
            ("mu_k_nope", self.mu_k_nope, (64,)),
            ("gq_rope", self.gq_rope, (64,)),
            ("gk_rope", self.gk_rope, (64,)),
            ("GQ_nope", self.GQ_nope, (64, 64)),
            ("GK_nope", self.GK_nope, (64, 64)),
            ("rad128", self.rad128, (128,)),
        ):
            if t.dtype != torch.float32:
                raise ValueError(f"IsoIndexGauge.{nm} must be float32, got {t.dtype}")
            if t.device != dev0:
                raise ValueError(f"IsoIndexGauge.{nm} device ({t.device}) != {dev0}")
            if tuple(t.shape) != shp:
                raise ValueError(f"IsoIndexGauge.{nm} shape {tuple(t.shape)} != {shp}")
            if not t.is_contiguous():
                raise ValueError(f"IsoIndexGauge.{nm} must be contiguous")
        if (self.GQ_nope.data_ptr() % 16) != 0 or (self.GK_nope.data_ptr() % 16) != 0:
            raise ValueError(
                "IsoIndexGauge.GQ_nope and GK_nope must be 16-byte aligned"
            )
        dev_ctx = (
            torch.cuda.device(dev0)
            if (dev0.type == "cuda" and torch.cuda.is_available())
            else nullcontext()
        )
        with dev_ctx:
            capturing = (
                self.GQ_nope.is_cuda or self.GK_nope.is_cuda
            ) and torch.cuda.is_current_stream_capturing()
            if not capturing:
                if not torch.equal(
                    self.GQ_nope.view(torch.int32),
                    self.GQ_nope.T.contiguous().view(torch.int32),
                ):
                    raise ValueError("IsoIndexGauge.GQ_nope must be bitwise symmetric")
                if not torch.equal(
                    self.GK_nope.view(torch.int32),
                    self.GK_nope.T.contiguous().view(torch.int32),
                ):
                    raise ValueError("IsoIndexGauge.GK_nope must be bitwise symmetric")

    @classmethod
    def identity(
        cls,
        device: torch.device | str = "cpu",
        *,
        seed: int = 2026,
    ) -> "IsoIndexGauge":
        """Zero-calibration identity gauge for training-free bring-up and parity tests."""
        dev = torch.device(device)
        eye = torch.eye(64, device=dev, dtype=torch.float32).contiguous()
        return cls(
            mu_k_nope=torch.zeros((64,), device=dev, dtype=torch.float32),
            gq_rope=torch.ones((64,), device=dev, dtype=torch.float32),
            gk_rope=torch.ones((64,), device=dev, dtype=torch.float32),
            GQ_nope=eye,
            GK_nope=eye.clone(),
            rad128=make_rademacher_128(dev, seed=seed),
        )

    def to(self, device: torch.device | str) -> "IsoIndexGauge":
        dev = torch.device(device)
        return IsoIndexGauge(
            mu_k_nope=self.mu_k_nope.to(dev).contiguous(),
            gq_rope=self.gq_rope.to(dev).contiguous(),
            gk_rope=self.gk_rope.to(dev).contiguous(),
            GQ_nope=self.GQ_nope.to(dev).contiguous(),
            GK_nope=self.GK_nope.to(dev).contiguous(),
            rad128=self.rad128.to(dev).contiguous(),
        )


@torch.no_grad()
def fit_centered_bures_gauge(
    q_fit: torch.Tensor,
    k_fit: torch.Tensor,
    *,
    reg_frac: float = 1e-4,
    seed: int = 2026,
) -> IsoIndexGauge:
    """Fit Mean-Centered Block Bures-Wasserstein dual gauge on ``[64 RoPE; 64 NoPE]``."""
    dev = k_fit.device
    qf = q_fit.reshape(-1, 128).double()
    kf = k_fit.reshape(-1, 128).double()

    mu_k_nope = kf[:, 64:].mean(dim=0)
    kf_cen = kf.clone()
    kf_cen[:, 64:] = kf_cen[:, 64:] - mu_k_nope.unsqueeze(0)

    q_r2 = qf[:, :64].pow(2).mean(dim=0)
    k_r2 = kf_cen[:, :64].pow(2).mean(dim=0)
    q_pair = 0.5 * (q_r2[:32] + q_r2[32:]) + 1e-8
    k_pair = 0.5 * (k_r2[:32] + k_r2[32:]) + 1e-8
    gk_rope = (q_pair / k_pair).pow(0.25)
    gk_rope = torch.cat([gk_rope, gk_rope], dim=0)
    gq_rope = 1.0 / gk_rope

    qn = qf[:, 64:]
    kn = kf_cen[:, 64:]
    sig_q = (qn.T @ qn) / qn.shape[0]
    sig_k = (kn.T @ kn) / kn.shape[0]
    eye = torch.eye(64, device=dev, dtype=torch.float64)
    sig_q = sig_q + (reg_frac * torch.trace(sig_q) / 64.0) * eye
    sig_k = sig_k + (reg_frac * torch.trace(sig_k) / 64.0) * eye

    ek, uk = torch.linalg.eigh(sig_k)
    ek = ek.clamp(min=1e-12)
    sk_half = uk @ torch.diag(ek.sqrt()) @ uk.T
    sk_invh = uk @ torch.diag(ek.rsqrt()) @ uk.T
    mid = sk_half @ sig_q @ sk_half
    mid = 0.5 * (mid + mid.T)
    em, um = torch.linalg.eigh(mid)
    em = em.clamp(min=1e-12)
    mid_half = um @ torch.diag(em.sqrt()) @ um.T
    m_bw = sk_invh @ mid_half @ sk_invh
    m_bw = 0.5 * (m_bw + m_bw.T)

    eb, ub = torch.linalg.eigh(m_bw)
    eb = eb.clamp(min=1e-12)
    gk_nope = ub @ torch.diag(eb.sqrt()) @ ub.T
    gq_nope = ub @ torch.diag(eb.rsqrt()) @ ub.T
    gk_nope = (0.5 * (gk_nope + gk_nope.T)).float().contiguous()
    gq_nope = (0.5 * (gq_nope + gq_nope.T)).float().contiguous()

    return IsoIndexGauge(
        mu_k_nope=mu_k_nope.float().contiguous(),
        gq_rope=gq_rope.float().contiguous(),
        gk_rope=gk_rope.float().contiguous(),
        GQ_nope=gq_nope,
        GK_nope=gk_nope,
        rad128=make_rademacher_128(dev, seed=seed),
    )


def exact_relu_index_scores(
    index_query: torch.Tensor,
    index_keys: torch.Tensor,
    *,
    head_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent FP32 ReLU sparse-indexer reference scores ``[B, G]``.

    Args:
        index_query: ``[B, H_idx, 128]`` queries.
        index_keys: ``[G, 128]`` compressed group keys.
        head_weights: Optional ``[B, H_idx]`` per-head weights (defaults to 1.0).
    """
    qf = index_query.to(torch.float32)
    kf = index_keys.to(torch.float32)
    dots = torch.relu(torch.einsum("bhd,gd->bhg", qf, kf))
    if head_weights is not None:
        dots = dots * head_weights.to(torch.float32).unsqueeze(-1)
    return dots.sum(dim=1)


__all__ = [
    "COARSE_EDGE",
    "IsoIndexGauge",
    "compute_nested_tables",
    "compute_nested_tables_cpu",
    "exact_relu_index_scores",
    "fit_centered_bures_gauge",
    "make_rademacher_128",
]
