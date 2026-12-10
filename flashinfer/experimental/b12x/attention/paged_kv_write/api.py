"""Standalone preparation and execution of paged K/V cache writes."""

from dataclasses import dataclass

import torch

from b12x._lib.gating import default_is_supported
from b12x.preparation import Plan
from b12x.preparation.types import plan_from_handle, require_prepared

from . import META


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static cache geometry; token capacity comes from the bound slot map."""

    device: torch.device | str
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int
    page_size: int
    kv_dtype: torch.dtype | str = torch.bfloat16
    caller_owned_placeholders: bool = False


def plan(caps: Caps, *, invocation=None, override=None) -> Plan:
    """Declare a writer; a preparation session compiles and primes its launch."""
    from ._preparation import make_plan

    return make_plan(caps, invocation=invocation, override=override)


def run(
    plan: Plan,
    *,
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    dummy_scale: torch.Tensor | None = None,
) -> None:
    """Write BF16 rows to caller-owned paged caches without allocating.

    Sources are ``[T, Hkv, Dk/Dv]`` with unit inner strides.  BF16 and FP8
    caches are ``[pages, page_size, Hkv, Dk/Dv]`` with 16-byte aligned
    addresses and outer byte strides.  ``kv_dtype`` in ``("nvfp4_4o6k",
    "nvfp4_4o6kv")`` caches are packed ``uint8``
    ``[pages, page_size, Hkv, Dk//2 or Dv//2]`` (8-byte aligned) paired with
    ``k_scales``/``v_scales`` block-16 E4M3 scales
    ``[pages, page_size, Hkv, Dk//16 or Dv//16]`` (byte-aligned, ``uint8``
    or ``float8_e4m3fn``).  Nonoverlapping strided views are supported.
    ``slot_mapping`` is contiguous int64 ``[T]`` containing
    ``page * page_size + offset``. Negative and out-of-capacity destinations
    are skipped; live destinations must be distinct. Padded source rows must
    still have valid storage. Source and destination storage must not overlap,
    and K/V destination elements must be disjoint.

    FP8 caches store saturating E4M3 ``x / scale`` with one device float32
    scale per K/V cache. Scales must be finite and positive. Their values and
    slot mappings may change between replays. BF16 copies preserve every bit.
    NVFP4 caches quantize each 16-channel block without a global scale tensor:
    ``"nvfp4_4o6k"`` uses 4-or-6 L1 MAE selection for K and ``max / 6`` for V,
    while ``"nvfp4_4o6kv"`` applies 4-or-6 L1 MAE selection to both K and V.
    Device metadata values are caller invariants and are not read on the host.
    Registered mutating operators (``b12x::paged_kv_write`` for 2-tensor
    BF16/FP8 caches, ``b12x::paged_kv_write_scaled`` for 4-tensor NVFP4
    caches) retain cache writes under full-graph compilation.
    """
    if k_scales is not None or v_scales is not None:
        if k_scales is None or v_scales is None:
            raise ValueError("NVFP4 KV writes require both k_scales and v_scales")
        if k_scale is not None or v_scale is not None:
            raise ValueError(
                "NVFP4 KV writes use k_scales/v_scales, not per-tensor k_scale/v_scale"
            )
        _write_scaled_op(
            plan.handle,
            key,
            value,
            k_cache,
            k_scales,
            v_cache,
            v_scales,
            slot_mapping,
        )
        return
    _write_op(
        plan.handle,
        key,
        value,
        k_cache,
        v_cache,
        slot_mapping,
        k_scale,
        v_scale,
        dummy_scale,
    )


@torch.library.custom_op("b12x::paged_kv_write", mutates_args=("k_cache", "v_cache"))
def _write_op(
    plan_handle: int,
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    dummy_scale: torch.Tensor | None,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, "attention.paged_kv_write", key.device).run(
        key=key,
        value=value,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_mapping=slot_mapping,
        k_scale=k_scale,
        v_scale=v_scale,
        dummy_scale=dummy_scale,
    )


@_write_op.register_fake
def _write_fake(
    plan_handle: int,
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    dummy_scale: torch.Tensor | None,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::paged_kv_write_scaled",
    mutates_args=("k_cache", "k_scales", "v_cache", "v_scales"),
)
def _write_scaled_op(
    plan_handle: int,
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, "attention.paged_kv_write", key.device).run(
        key=key,
        value=value,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_mapping=slot_mapping,
        k_scales=k_scales,
        v_scales=v_scales,
    )


@_write_scaled_op.register_fake
def _write_scaled_fake(
    plan_handle: int,
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    pass


def check_layout(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    rank: int,
    align: int = 16,
) -> None:
    """Validate tensor device, rank, inner contiguity, and outer-stride byte alignment."""
    from ._preparation import _check_layout

    _check_layout(name, tensor, device=device, rank=rank, align=align)


def is_supported(device=None):
    return default_is_supported(device, requires=META.requires)


def clear_caches():
    """Compiled programs are owned by preparation sessions."""


__all__ = [
    "Caps",
    "Plan",
    "check_layout",
    "plan",
    "run",
    "is_supported",
    "clear_caches",
]
