"""Bit-exact lossless BF12 dense + CSR outlier weight container and codec."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

BF12_TILE_N = 16
BF12_CHUNK_K = 128
BF12_CHUNK_BYTES = 3072
BF12_MAX_K = 65535
BF12_LUT_SIZE = 16
BF12_OUTLIER_CODE = 15
MAX_SINGLE_LAUNCH_M = 128
VALID_SCHEDULES: tuple[tuple[int, int, int], ...] = (
    (24, 1, 2),
    (8, 1, 4),
    (3, 4, 2),
    (2, 4, 2),
    (1, 6, 1),
)


def select_schedule(max_rows: int) -> tuple[int, int, int]:
    """Return ``(warps_per_n, n_groups, smem_m_tiles)`` for ``max_rows``."""
    rows = min(int(max_rows), MAX_SINGLE_LAUNCH_M)
    if rows <= 16:
        return VALID_SCHEDULES[0]
    if rows <= 32:
        return VALID_SCHEDULES[1]
    if rows <= 64:
        return VALID_SCHEDULES[2]
    if rows <= 96:
        return VALID_SCHEDULES[3]
    return VALID_SCHEDULES[4]


_MAX_INT32 = (1 << 31) - 1


def _normalize_exp_lut(exp_lut: Sequence[int] | torch.Tensor) -> tuple[int, ...]:
    if isinstance(exp_lut, torch.Tensor):
        if exp_lut.ndim != 1 or exp_lut.numel() != BF12_LUT_SIZE:
            raise ValueError(
                f"exp_lut tensor must have shape ({BF12_LUT_SIZE},), got {tuple(exp_lut.shape)}"
            )
        values = tuple(int(v) for v in exp_lut.detach().cpu().tolist())
    else:
        values = tuple(int(v) for v in exp_lut)
    if len(values) != BF12_LUT_SIZE:
        raise ValueError(f"exp_lut must have length {BF12_LUT_SIZE}, got {len(values)}")
    for idx, entry in enumerate(values):
        if not 0 <= entry <= 255:
            raise ValueError(f"exp_lut[{idx}] must be in [0, 255], got {entry}")
    if values[BF12_OUTLIER_CODE] != 0:
        raise ValueError(
            f"exp_lut[{BF12_OUTLIER_CODE}] must be 0 for zero/outlier slot decoding, "
            f"got {values[BF12_OUTLIER_CODE]}"
        )
    return values


def pack_exp_lut_u32(
    exp_lut: Sequence[int] | torch.Tensor,
) -> tuple[int, int, int, int]:
    """Pack a 16-byte exponent lookup table into four little-endian uint32 words."""
    values = _normalize_exp_lut(exp_lut)
    return (
        values[0] | (values[1] << 8) | (values[2] << 16) | (values[3] << 24),
        values[4] | (values[5] << 8) | (values[6] << 16) | (values[7] << 24),
        values[8] | (values[9] << 8) | (values[10] << 16) | (values[11] << 24),
        values[12] | (values[13] << 8) | (values[14] << 16) | (values[15] << 24),
    )


def validate_weight_geometry(out_features: int, in_features: int) -> tuple[int, int]:
    """Validate `(N, K)` constraints for BF12 + CSR storage and kernel execution."""
    n = int(out_features)
    k = int(in_features)
    if n <= 0 or n % BF12_TILE_N != 0:
        raise ValueError(
            f"out_features (N) must be positive and divisible by {BF12_TILE_N}, got {n}"
        )
    if k <= 0 or k % BF12_CHUNK_K != 0 or k > BF12_MAX_K:
        raise ValueError(
            f"in_features (K) must be positive, divisible by {BF12_CHUNK_K}, "
            f"and <= {BF12_MAX_K}, got {k}"
        )
    return n, k


@dataclass(frozen=True)
class BF12CSRWeight:
    """Lossless packed BF12 dense + CSR outlier representation of a BF16 weight.

    Layout of ``packed_dense`` (``uint8 [N // 16, K // 128, 3072]``) per
    ``16 x 128`` tile, arranged for three 256-bit ``ld.global.nc`` warp loads:

    - bytes ``[0, 1024)``: ``sm_lo`` (rows ``0..7`` sign+mantissa, 8 groups x 4 quads x 32 B)
    - bytes ``[1024, 2048)``: ``sm_hi`` (rows ``8..15`` sign+mantissa, 8 groups x 4 quads x 32 B)
    - bytes ``[2048, 3072)``: ``exp_lh`` (packed 4-bit exponent codes, 8 groups x 4 quads x (16 B lo | 16 B hi))

    CSR outlier arrays store elements whose BF16 exponent is not in ``exp_lut[:15]``
    (excluding ``+0.0``, which decodes directly from ``code == 15, sm == 0``):

    - ``csr_row_ptr``: ``int32 [N + 1]`` row offsets
    - ``csr_col_val``: ``uint32 [nnz]`` packed as ``(bf16_bits << 16) | col_idx``
    """

    packed_dense: torch.Tensor
    csr_row_ptr: torch.Tensor
    csr_col_val: torch.Tensor
    exp_lut: tuple[int, ...]
    out_features: int
    in_features: int

    def __post_init__(self) -> None:
        n, k = validate_weight_geometry(self.out_features, self.in_features)
        lut = _normalize_exp_lut(self.exp_lut)
        object.__setattr__(self, "out_features", n)
        object.__setattr__(self, "in_features", k)
        object.__setattr__(self, "exp_lut", lut)

        if not isinstance(self.packed_dense, torch.Tensor):
            raise TypeError("packed_dense must be a torch.Tensor")
        if not isinstance(self.csr_row_ptr, torch.Tensor):
            raise TypeError("csr_row_ptr must be a torch.Tensor")
        if not isinstance(self.csr_col_val, torch.Tensor):
            raise TypeError("csr_col_val must be a torch.Tensor")

        expected_packed_shape = (n // BF12_TILE_N, k // BF12_CHUNK_K, BF12_CHUNK_BYTES)
        if self.packed_dense.dtype != torch.uint8:
            raise ValueError(
                f"packed_dense must have dtype uint8, got {self.packed_dense.dtype}"
            )
        if tuple(self.packed_dense.shape) != expected_packed_shape:
            raise ValueError(
                f"packed_dense shape must be {expected_packed_shape}, "
                f"got {tuple(self.packed_dense.shape)}"
            )
        if not self.packed_dense.is_contiguous():
            raise ValueError("packed_dense must be contiguous")

        if self.csr_row_ptr.dtype != torch.int32:
            raise ValueError(
                f"csr_row_ptr must have dtype int32, got {self.csr_row_ptr.dtype}"
            )
        if tuple(self.csr_row_ptr.shape) != (n + 1,):
            raise ValueError(
                f"csr_row_ptr shape must be {(n + 1,)}, got {tuple(self.csr_row_ptr.shape)}"
            )
        if not self.csr_row_ptr.is_contiguous():
            raise ValueError("csr_row_ptr must be contiguous")
        if self.csr_row_ptr.device != self.packed_dense.device:
            raise ValueError(
                "csr_row_ptr must reside on the same device as packed_dense"
            )

        if self.csr_col_val.dtype != torch.uint32:
            raise ValueError(
                f"csr_col_val must have dtype uint32, got {self.csr_col_val.dtype}"
            )
        if self.csr_col_val.ndim != 1:
            raise ValueError(
                f"csr_col_val must be 1-D, got shape {tuple(self.csr_col_val.shape)}"
            )
        if not self.csr_col_val.is_contiguous():
            raise ValueError("csr_col_val must be contiguous")
        if self.csr_col_val.device != self.packed_dense.device:
            raise ValueError(
                "csr_col_val must reside on the same device as packed_dense"
            )
        if self.csr_col_val.numel() > _MAX_INT32:
            raise ValueError(
                f"csr_col_val length exceeds int32 row_ptr capacity: {self.csr_col_val.numel()}"
            )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def device(self) -> torch.device:
        return self.packed_dense.device

    @property
    def nnz(self) -> int:
        return int(self.csr_col_val.numel())

    @property
    def total_bytes(self) -> int:
        return (
            int(self.packed_dense.numel())
            + int(self.csr_row_ptr.numel()) * 4
            + int(self.csr_col_val.numel()) * 4
        )

    @property
    def lut_u32(self) -> tuple[int, int, int, int]:
        return pack_exp_lut_u32(self.exp_lut)

    def tensors(self) -> dict[str, torch.Tensor]:
        """Return plain tensor storage dictionary for external serializers."""
        return {
            "packed_dense": self.packed_dense,
            "csr_row_ptr": self.csr_row_ptr,
            "csr_col_val": self.csr_col_val,
        }

    def metadata(self) -> dict[str, object]:
        """Return JSON-serializable weight metadata."""
        return {
            "exp_lut": list(self.exp_lut),
            "out_features": self.out_features,
            "in_features": self.in_features,
        }

    @classmethod
    def from_tensors(
        cls,
        packed_dense: torch.Tensor,
        csr_row_ptr: torch.Tensor,
        csr_col_val: torch.Tensor,
        *,
        exp_lut: Sequence[int] | torch.Tensor,
        out_features: int | None = None,
        in_features: int | None = None,
    ) -> "BF12CSRWeight":
        """Reconstruct a :class:`BF12CSRWeight` from raw tensors and exponent LUT."""
        if packed_dense.ndim != 3:
            raise ValueError(
                f"packed_dense must be 3-D, got shape {tuple(packed_dense.shape)}"
            )
        inferred_n = int(packed_dense.shape[0]) * BF12_TILE_N
        inferred_k = int(packed_dense.shape[1]) * BF12_CHUNK_K
        return cls(
            packed_dense=packed_dense,
            csr_row_ptr=csr_row_ptr,
            csr_col_val=csr_col_val,
            exp_lut=_normalize_exp_lut(exp_lut),
            out_features=inferred_n if out_features is None else int(out_features),
            in_features=inferred_k if in_features is None else int(in_features),
        )

    def to(self, device: torch.device | str) -> "BF12CSRWeight":
        """Return a copy with storage tensors placed on ``device``."""
        target = torch.device(device)
        return BF12CSRWeight(
            packed_dense=self.packed_dense.to(target),
            csr_row_ptr=self.csr_row_ptr.to(target),
            csr_col_val=self.csr_col_val.to(target),
            exp_lut=self.exp_lut,
            out_features=self.out_features,
            in_features=self.in_features,
        )


@torch.no_grad()
def pack_bf12_csr_weight(weight: torch.Tensor) -> BF12CSRWeight:
    """Losslessly pack a contiguous ``[N, K]`` BF16 weight into BF12 + CSR format.

    Preserves every 16-bit BF16 pattern bit-for-bit on round-trip through
    :func:`unpack_bf12_csr_weight`, including ``+0.0``, ``-0.0``, subnormals,
    normals, infinities, and NaN payloads.
    """
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    if weight.dtype != torch.bfloat16:
        raise ValueError(f"weight must have dtype bfloat16, got {weight.dtype}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D [N, K], got shape {tuple(weight.shape)}")
    if not weight.is_contiguous():
        raise ValueError("weight must be contiguous")

    n, k = validate_weight_geometry(weight.shape[0], weight.shape[1])
    device = weight.device

    u16 = weight.view(torch.uint16).to(torch.int32)
    exps = (u16 >> 7) & 0xFF
    pos_zero = u16 == 0

    # Code 15 with sm == 0 always decodes to +0.0 (exp_lut[15] == 0), so +0.0
    # never needs a LUT slot or a CSR entry.  Non-+0.0 exponent-0 values
    # (-0.0 and subnormals) remain counted at exponent 0.
    counts = torch.bincount(exps.flatten(), minlength=256)
    counts[0] = counts[0] - pos_zero.sum()
    _, top_idx = torch.sort(counts, descending=True, stable=True)
    top15 = torch.sort(top_idx[:15]).values.to(torch.uint8)

    lut = torch.zeros(BF12_LUT_SIZE, dtype=torch.uint8, device=device)
    lut[:15] = top15
    lut[BF12_OUTLIER_CODE] = 0

    inv = torch.full((256,), BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
    inv[top15.to(torch.int64)] = torch.arange(15, dtype=torch.uint8, device=device)

    codes = inv[exps]
    outlier_code = torch.tensor(BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
    codes = torch.where(pos_zero, outlier_code, codes)
    is_outlier = (codes == BF12_OUTLIER_CODE) & (~pos_zero)

    sign = ((u16 >> 15) & 1).to(torch.uint8)
    mant = (u16 & 0x7F).to(torch.uint8)
    sm = torch.where(is_outlier, torch.zeros_like(mant), (sign << 7) | mant)
    exp_packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()

    out_rows, out_cols = torch.nonzero(is_outlier, as_tuple=True)
    if out_rows.numel() > _MAX_INT32:
        raise ValueError(
            f"outlier count {out_rows.numel()} exceeds int32 CSR row_ptr capacity"
        )
    if out_rows.numel() > 0:
        out_vals = u16[out_rows, out_cols].to(torch.int64)
        col_val = (
            ((out_vals << 16) | out_cols.to(torch.int64)).to(torch.uint32).contiguous()
        )
        row_counts = torch.bincount(out_rows, minlength=n)
        row_ptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
        row_ptr[1:] = torch.cumsum(row_counts, dim=0).to(torch.int32)
    else:
        col_val = torch.empty((0,), dtype=torch.uint32, device=device)
        row_ptr = torch.zeros(n + 1, dtype=torch.int32, device=device)

    nt = n // BF12_TILE_N
    kc = k // BF12_CHUNK_K
    sm_t = sm.view(nt, 2, 8, kc, 4, 32).permute(0, 3, 1, 2, 4, 5).contiguous()
    sm_lo = sm_t[:, :, 0].reshape(nt, kc, 1024)
    sm_hi = sm_t[:, :, 1].reshape(nt, kc, 1024)
    exp_lh = (
        exp_packed.view(nt, 2, 8, kc, 4, 16)
        .permute(0, 3, 2, 4, 1, 5)
        .contiguous()
        .reshape(nt, kc, 1024)
    )
    packed_dense = torch.cat([sm_lo, sm_hi, exp_lh], dim=-1).contiguous()

    exp_lut = tuple(int(v) for v in lut.cpu().tolist())
    return BF12CSRWeight(
        packed_dense=packed_dense,
        csr_row_ptr=row_ptr,
        csr_col_val=col_val,
        exp_lut=exp_lut,
        out_features=n,
        in_features=k,
    )


@torch.no_grad()
def unpack_bf12_csr_weight(weight: BF12CSRWeight) -> torch.Tensor:
    """Reconstruct the bit-exact ``[N, K]`` BF16 weight matrix from ``weight``."""
    if not isinstance(weight, BF12CSRWeight):
        raise TypeError("weight must be a BF12CSRWeight")

    n, k = weight.shape
    nt = n // BF12_TILE_N
    kc = k // BF12_CHUNK_K
    device = weight.device

    sm_lo = weight.packed_dense[:, :, :1024].reshape(nt, kc, 1, 8, 4, 32)
    sm_hi = weight.packed_dense[:, :, 1024:2048].reshape(nt, kc, 1, 8, 4, 32)
    sm = (
        torch.cat([sm_lo, sm_hi], dim=2)
        .permute(0, 2, 3, 1, 4, 5)
        .contiguous()
        .reshape(n, k)
    )

    exp_lh = (
        weight.packed_dense[:, :, 2048:]
        .reshape(nt, kc, 8, 4, 2, 16)
        .permute(0, 4, 2, 1, 3, 5)
        .contiguous()
        .reshape(n, k // 2)
    )

    codes = torch.empty((n, k), dtype=torch.uint8, device=device)
    codes[:, 0::2] = exp_lh & 0x0F
    codes[:, 1::2] = (exp_lh >> 4) & 0x0F

    lut_tensor = torch.tensor(weight.exp_lut, dtype=torch.uint8, device=device)
    exps = lut_tensor[codes.to(torch.int64)].to(torch.int32)
    sm_i = sm.to(torch.int32)
    u16 = (((sm_i & 0x80) << 8) | (exps << 7) | (sm_i & 0x7F)).to(torch.uint16)

    if weight.nnz > 0:
        row_counts = (weight.csr_row_ptr[1:] - weight.csr_row_ptr[:-1]).to(torch.int64)
        out_rows = torch.repeat_interleave(
            torch.arange(n, device=device, dtype=torch.int64), row_counts
        )
        cv = weight.csr_col_val.to(torch.int64)
        out_cols = cv & 0xFFFF
        out_vals = ((cv >> 16) & 0xFFFF).to(torch.uint16)
        u16.view(torch.int16)[out_rows, out_cols] = out_vals.view(torch.int16)

    return u16.view(torch.bfloat16)


__all__ = [
    "BF12CSRWeight",
    "BF12_CHUNK_BYTES",
    "BF12_CHUNK_K",
    "BF12_LUT_SIZE",
    "BF12_MAX_K",
    "BF12_OUTLIER_CODE",
    "BF12_TILE_N",
    "pack_bf12_csr_weight",
    "pack_exp_lut_u32",
    "unpack_bf12_csr_weight",
    "validate_weight_geometry",
]
