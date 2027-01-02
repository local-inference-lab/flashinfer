"""Triton execution of independent (pre-only, no combine) hyper-connections.

Hy4.1-flash uses four-stream hyper-connections whose checkpoint stores only the
pre-mix projection (``2 * hc_mult`` columns: ``pre`` then ``post``), two scales,
and a separate four-column ``hc_head`` collapse. There is no Sinkhorn combine
matrix and no post scatter, so the three-scale 24-column ``mhc`` kernels do not
apply. These kernels implement the exact reference equations in FP32 with BF16
state boundaries:

    mixes = fn @ flat(x) * rsqrt(mean(flat(x)^2) + rms_eps)
    pre   = sigmoid(mixes[:4] * scale[0] + base[:4]) + hc_eps
    post  = magnitude * sigmoid(mixes[4:] * scale[1] + base[4:]) + hc_eps
    y     = sum_j pre_j * x_j

The kernels are Triton (run on any b12x device and under ``TRITON_INTERPRET=1``
for CPU numerical tests) and allocate every output.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._alias import overlaps

IHC_MULT = 4
IHC_MIXES = 2 * IHC_MULT
IHC_HEAD_MIXES = IHC_MULT
IHC_MIX_SPLITS = 8
IHC_MIX_PART_COLS = 8  # power of two >= max MIXES (8)


@triton.jit
def _ihc_mix_kernel(
    X,
    FN,
    SCALE,
    BASE,
    OUT,
    H: tl.constexpr,
    MIXES: tl.constexpr,
    MIX_BLOCK: tl.constexpr,
    HAS_POST: tl.constexpr,
    RMS_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    MAGNITUDE: tl.constexpr,
    BK: tl.constexpr,
):
    """Per-token mix projection and gate computation; one program per token."""
    token = tl.program_id(0).to(tl.int64)
    width = 4 * H
    x_base = token * width
    mix_rows = tl.arange(0, MIX_BLOCK)
    mix_mask = mix_rows < MIXES
    acc = tl.zeros((MIX_BLOCK,), dtype=tl.float32)
    sq = tl.zeros((1,), dtype=tl.float32)
    for k0 in range(0, width, BK):
        offs = k0 + tl.arange(0, BK)
        mask = offs < width
        xv = tl.load(X + x_base + offs, mask=mask, other=0.0).to(tl.float32)
        sq += tl.sum(xv * xv, axis=0)
        fnv = tl.load(
            FN + mix_rows[:, None] * width + offs[None, :],
            mask=mix_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(fnv * xv[None, :], axis=1)
    inv = tl.rsqrt(sq / width + RMS_EPS)
    mixes = acc * inv
    is_post = (mix_rows >= 4) & mix_mask
    scale_index = tl.where(HAS_POST & is_post, 1, 0)
    s = tl.load(SCALE + scale_index, mask=mix_mask, other=0.0).to(tl.float32)
    b = tl.load(BASE + mix_rows, mask=mix_mask, other=0.0).to(tl.float32)
    gate = tl.sigmoid(mixes * s + b)
    post = tl.where(HAS_POST & is_post, gate * MAGNITUDE, gate)
    tl.store(OUT + token * MIXES + mix_rows, post + HC_EPS, mask=mix_mask)


@triton.jit
def _ihc_mix_splitk_kernel(
    X,
    FN,
    PART,
    SQ,
    H: tl.constexpr,
    MIXES: tl.constexpr,
    PART_COLS: tl.constexpr,
    SPLITS: tl.constexpr,
    BK: tl.constexpr,
):
    """Mask-axis split-K mix projection; one program per (token, split)."""
    token = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    width = 4 * H
    chunk = (width + SPLITS - 1) // SPLITS
    k_lo = split * chunk
    k_hi = tl.minimum(k_lo + chunk, width)
    mix_rows = tl.arange(0, PART_COLS)
    mix_mask = mix_rows < MIXES
    acc = tl.zeros((PART_COLS,), dtype=tl.float32)
    sq = tl.zeros((1,), dtype=tl.float32)
    for k0 in range(k_lo, k_hi, BK):
        offs = k0 + tl.arange(0, BK)
        mask = offs < k_hi
        xv = tl.load(X + token * width + offs, mask=mask, other=0.0).to(tl.float32)
        sq += tl.sum(xv * xv, axis=0)
        fnv = tl.load(
            FN + mix_rows[:, None] * width + offs[None, :],
            mask=mix_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(fnv * xv[None, :], axis=1)
    tl.store(PART + (token * SPLITS + split) * PART_COLS + mix_rows, acc)
    tl.store(SQ + token * SPLITS + split, tl.sum(sq))


@triton.jit
def _ihc_mix_merge_kernel(
    PART,
    SQ,
    SCALE,
    BASE,
    OUT,
    H: tl.constexpr,
    MIXES: tl.constexpr,
    PART_COLS: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_POST: tl.constexpr,
    RMS_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    MAGNITUDE: tl.constexpr,
):
    """Sum split-K partials and apply rms norm, scales, bias, and sigmoid."""
    token = tl.program_id(0).to(tl.int64)
    width = 4 * H
    mix_rows = tl.arange(0, PART_COLS)
    mix_mask = mix_rows < MIXES
    acc = tl.zeros((PART_COLS,), dtype=tl.float32)
    sq = tl.zeros((1,), dtype=tl.float32)
    for split in range(0, SPLITS):
        acc += tl.load(PART + (token * SPLITS + split) * PART_COLS + mix_rows)
        sq += tl.load(SQ + token * SPLITS + split)
    inv = tl.rsqrt(sq / width + RMS_EPS)
    mixes = acc * inv
    is_post = (mix_rows >= 4) & mix_mask
    scale_index = tl.where(HAS_POST & is_post, 1, 0)
    s = tl.load(SCALE + scale_index, mask=mix_mask, other=0.0).to(tl.float32)
    b = tl.load(BASE + mix_rows, mask=mix_mask, other=0.0).to(tl.float32)
    gate = tl.sigmoid(mixes * s + b)
    post = tl.where(HAS_POST & is_post, gate * MAGNITUDE, gate)
    tl.store(OUT + token * MIXES + mix_rows, post + HC_EPS, mask=mix_mask)


@triton.jit
def _ihc_apply_kernel(
    X,
    PRE,
    OUT,
    GS,
    H: tl.constexpr,
    BH: tl.constexpr,
):
    """Collapse four streams with the per-token pre gates (first four columns).

    ``GS`` is the gate-row stride (``gates.shape[1]``), which is 8 for layer
    gates and 4 for the ``hc_head`` collapse gates.
    """
    token = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    offs = tile * BH + tl.arange(0, BH)
    mask = offs < H
    p0 = tl.load(PRE + token * GS + 0).to(tl.float32)
    p1 = tl.load(PRE + token * GS + 1).to(tl.float32)
    p2 = tl.load(PRE + token * GS + 2).to(tl.float32)
    p3 = tl.load(PRE + token * GS + 3).to(tl.float32)
    base = token * 4 * H
    r0 = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    r1 = tl.load(X + base + H + offs, mask=mask, other=0.0).to(tl.float32)
    r2 = tl.load(X + base + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
    r3 = tl.load(X + base + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)
    y = p0 * r0 + p1 * r1 + p2 * r2 + p3 * r3
    tl.store(OUT + token * H + offs, y.to(tl.bfloat16), mask=mask)


def ihc_mix(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    magnitude: float = 2.0,
    has_post: bool = True,
):
    """Return per-token gates ``[tokens, 2*hc_mult]`` (pre then post) for four-stream ``x``.

    With ``has_post=False`` ``fn`` has ``hc_mult`` rows, ``scale`` one entry, and
    the returned gates are the ``hc_head`` collapse weights: sigmoid without the
    post ``magnitude`` scaling.  ``hc_eps`` is added inside the kernel in both
    modes (it is not left to the caller), so pass ``0.0`` to get the raw
    sigmoid.
    """
    if x.ndim != 3 or x.shape[1] != IHC_MULT:
        raise ValueError(f"x must be [tokens, 4, hidden], got {tuple(x.shape)}")
    tokens, _, hidden = (int(v) for v in x.shape)
    mixes = IHC_MIXES if has_post else IHC_HEAD_MIXES
    if tuple(fn.shape) != (mixes, IHC_MULT * hidden):
        raise ValueError(
            f"fn must be [{mixes}, {IHC_MULT * hidden}], got {tuple(fn.shape)}"
        )
    if (
        fn.dtype != torch.float32
        or scale.dtype != torch.float32
        or base.dtype != torch.float32
    ):
        raise TypeError("ihc fn, scale, and base must be FP32")
    if scale.numel() != (2 if has_post else 1):
        raise ValueError(f"scale must hold {2 if has_post else 1} entries")
    if base.numel() != mixes:
        raise ValueError(f"base must hold {mixes} entries")
    for name, tensor in (("fn", fn), ("scale", scale), ("base", base)):
        if tensor.device != x.device:
            raise ValueError(
                f"{name} ({tensor.device}) and x ({x.device}) must be on the same device"
            )
    if not (
        x.is_contiguous()
        and fn.is_contiguous()
        and scale.is_contiguous()
        and base.is_contiguous()
    ):
        raise ValueError("ihc operands must be contiguous")
    out = torch.empty((tokens, mixes), dtype=torch.float32, device=x.device)
    width = IHC_MULT * hidden
    bk = min(1024, triton.next_power_of_2(width))
    if tokens:
        if tokens == 1:
            # Decode: one token, one CTA, no split-K partials or merge launch.
            _ihc_mix_kernel[(1,)](
                x,
                fn,
                scale,
                base,
                out,
                H=hidden,
                MIXES=mixes,
                MIX_BLOCK=IHC_MIX_PART_COLS,
                HAS_POST=has_post,
                RMS_EPS=float(rms_eps),
                HC_EPS=float(hc_eps),
                MAGNITUDE=float(magnitude),
                BK=bk,
                num_warps=4,
            )
            return out
        part = torch.empty(
            (tokens, IHC_MIX_SPLITS, IHC_MIX_PART_COLS),
            dtype=torch.float32,
            device=x.device,
        )
        sq = torch.empty((tokens, IHC_MIX_SPLITS), dtype=torch.float32, device=x.device)
        _ihc_mix_splitk_kernel[(tokens, IHC_MIX_SPLITS)](
            x,
            fn,
            part,
            sq,
            H=hidden,
            MIXES=mixes,
            PART_COLS=IHC_MIX_PART_COLS,
            SPLITS=IHC_MIX_SPLITS,
            BK=bk,
            num_warps=4,
        )
        _ihc_mix_merge_kernel[(tokens,)](
            part,
            sq,
            scale,
            base,
            out,
            H=hidden,
            MIXES=mixes,
            PART_COLS=IHC_MIX_PART_COLS,
            SPLITS=IHC_MIX_SPLITS,
            HAS_POST=has_post,
            RMS_EPS=float(rms_eps),
            HC_EPS=float(hc_eps),
            MAGNITUDE=float(magnitude),
            num_warps=1,
        )
    return out


def ihc_apply(x: torch.Tensor, gates: torch.Tensor, out: torch.Tensor | None = None):
    """Collapse ``x`` with the first four gate columns into BF16 ``[tokens, hidden]``."""
    if x.ndim != 3 or x.shape[1] != IHC_MULT:
        raise ValueError(f"x must be [tokens, 4, hidden], got {tuple(x.shape)}")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    tokens, _, hidden = (int(v) for v in x.shape)
    if gates.ndim != 2 or gates.shape[0] != tokens or gates.shape[1] < IHC_MULT:
        raise ValueError("gates must be [tokens, >=4]")
    if gates.dtype != torch.float32:
        raise TypeError("gates must be FP32")
    if gates.stride(0) != gates.shape[1] or not gates.is_contiguous():
        raise ValueError("gates must be contiguous")
    if gates.device != x.device:
        raise ValueError(
            f"gates ({gates.device}) and x ({x.device}) must be on the same device"
        )
    if out is None:
        out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=x.device)
    elif tuple(out.shape) != (tokens, hidden) or out.dtype != torch.bfloat16:
        raise ValueError("out must be BF16 [tokens, hidden]")
    elif not out.is_contiguous():
        raise ValueError("out must be contiguous")
    elif out.device != x.device:
        raise ValueError(
            f"out ({out.device}) and x ({x.device}) must be on the same device"
        )
    else:
        if overlaps(x, out) or overlaps(gates, out):
            raise ValueError("out must not alias x or gates")
    bh = min(1024, triton.next_power_of_2(hidden))
    if tokens:
        _ihc_apply_kernel[(tokens, triton.cdiv(hidden, bh))](
            x,
            gates,
            out,
            gates.shape[1],
            H=hidden,
            BH=bh,
            num_warps=4,
        )
    return out


def ihc_head_collapse(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    hc_eps: float,
    rms_eps: float = 1e-5,
):
    """Return the four ``hc_head`` collapse weights ``[tokens, 4]`` (sigmoid + ``hc_eps``)."""
    return ihc_mix(x, fn, scale, base, rms_eps=rms_eps, hc_eps=hc_eps, has_post=False)
