"""Typed checkpoint tensor bundles accepted by fused-MoE preparation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import torch

from b12x._lib.quant.block_codec import block_codec

if TYPE_CHECKING:
    from b12x.loader._csf_source import CsfSource
    from ._impl import B12XFP4ExpertWeights
    from .planning import WeightPlan


class WeightEncoding(str, Enum):
    """Numeric encoding of prepared weight elements."""

    FP4_E2M1 = "fp4_e2m1"
    FP6_E2M3 = "fp6_e2m3"
    FP8_E4M3 = "fp8_e4m3"
    TRELLIS = "trellis"
    IQ2_XS = "iq2_xs"
    IQ2_XXS = "iq2_xxs"
    Q8_0 = "q8_0"
    NRV1 = "nrv1"
    NRV2 = "nrv2"


class ScaleEncoding(str, Enum):
    """Scale encoding consumed with the prepared weights."""

    E4M3_K16 = "e4m3_k16"
    E4M3_K32 = "e4m3_k32"
    E8M0_K32 = "e8m0_k32"
    E8M0_K32_E4M3_RESIDUAL = "e8m0_k32_x_e4m3_k16_residual"
    TRELLIS_SCALES = "trellis_scales"
    IQ2_XS = "iq2_xs"
    IQ2_XXS = "iq2_xxs"
    Q8_0 = "q8_0"
    NRV1_G128 = "nrv1_g128"
    NRV2_G16 = "nrv2_g16"
    NRV2_G32 = "nrv2_g32"
    NRV2_G64 = "nrv2_g64"
    NRV2_G128 = "nrv2_g128"


class WeightPacking(str, Enum):
    """In-memory packing or zero-copy view exposed after preparation."""

    SOURCE_NATIVE = "source_native"
    MMA_VIEW = "mma_view"
    MMA_PACKED = "mma_packed"
    QMMA_REPACKED = "qmma_repacked"
    TRELLIS_NATIVE = "trellis_native"
    IQ2_XS_COMPACT = "iq2_xs_compact"
    IQ2_XXS_COMPACT = "iq2_xxs_compact"
    Q8_0_COMPACT = "q8_0_compact"
    NRV1_COMPACT = "nrv1_compact"
    NRV2_COMPACT = "nrv2_compact"


@dataclass(frozen=True, kw_only=True)
class PreparedWeightFormat:
    """Numeric and physical contract produced by weight preparation."""

    weights: WeightEncoding
    scales: ScaleEncoding
    packing: WeightPacking
    available_packings: frozenset[WeightPacking]

    def __post_init__(self) -> None:
        object.__setattr__(self, "weights", WeightEncoding(self.weights))
        object.__setattr__(self, "scales", ScaleEncoding(self.scales))
        object.__setattr__(self, "packing", WeightPacking(self.packing))
        available = frozenset(WeightPacking(value) for value in self.available_packings)
        if self.packing not in available:
            raise ValueError("packing must be present in available_packings")
        object.__setattr__(self, "available_packings", available)


@dataclass(frozen=True)
class ScaleFactors:
    """One scale boundary represented as vectors times optional gains."""

    vectors: torch.Tensor
    gains: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.vectors, torch.Tensor):
            raise TypeError("ScaleFactors.vectors must be a torch.Tensor")
        if self.gains is not None and not isinstance(self.gains, torch.Tensor):
            raise TypeError("ScaleFactors.gains must be a torch.Tensor or None")


@dataclass(frozen=True)
class TrellisWeights:
    """Container-independent layer-local trellis tensors.

    ``codes`` is the rank-local ``[I_local/32, payload_bytes]`` uint8 payload.
    Its physical row stride may include padding outside the logical columns.
    ``rate`` is a view selected from the single model-level uint8 rate tensor;
    it is never copied merely to give each layer its own rate parameter.
    CPU payloads may be prepared onto an explicitly selected CUDA device.
    Row padding is removed and checked by the checkpoint adapter, not by the
    execution planner. All scale vectors and gains retain FP16 storage.
    """

    codes: torch.Tensor
    rate: torch.Tensor
    input_scales: ScaleFactors
    intermediate_scales: ScaleFactors
    output_scales: ScaleFactors
    expert_sign_patterns: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.codes, torch.Tensor):
            raise TypeError("TrellisWeights.codes must be a torch.Tensor")
        if not isinstance(self.rate, torch.Tensor):
            raise TypeError("TrellisWeights.rate must be a torch.Tensor")
        for name in (
            "input_scales",
            "intermediate_scales",
            "output_scales",
        ):
            if not isinstance(getattr(self, name), ScaleFactors):
                raise TypeError(f"TrellisWeights.{name} must be ScaleFactors")
        if self.expert_sign_patterns is not None and not isinstance(
            self.expert_sign_patterns, torch.Tensor
        ):
            raise TypeError(
                "TrellisWeights.expert_sign_patterns must be a tensor or None"
            )


@dataclass(frozen=True)
class BlockQuantWeights:
    """Raw uint8[E,N,K/block_weights,block_bytes] checkpoint blocks.

    Codec identity must match PackedSource; w13 uses its projection order.
    """

    w13: torch.Tensor
    w2: torch.Tensor
    codec: str = "iq2_xs"

    def __post_init__(self) -> None:
        spec = block_codec(self.codec)
        for name in ("w13", "w2"):
            tensor = getattr(self, name)
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8:
                raise TypeError(f"IQ2XSWeights.{name} must be a uint8 tensor")
            if tensor.ndim != 4 or tensor.shape[-1] != spec.block_bytes:
                raise ValueError(
                    f"{self.codec} {name} must have shape [E,N,K/{spec.block_weights},{spec.block_bytes}]"
                )


IQ2XSWeights = BlockQuantWeights


def _aligned_nrv2_a4_plane(tensor: torch.Tensor) -> torch.Tensor:
    """Retain aligned owned storage or copy a compact A4 source plane."""
    if (
        not tensor.is_contiguous()
        or tensor.storage_offset() != 0
        or tensor.data_ptr() % 16 != 0
    ):
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor


def _validate_nrv_optional_globals(owner_name: str, owner: object) -> None:
    for name in (
        "w13_prefill_global",
        "w2_prefill_global",
        "a1_gscale",
        "a2_gscale",
        "w13_global_scale",
        "w2_global_scale",
    ):
        value = getattr(owner, name)
        if value is not None:
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{owner_name}.{name} must be a torch.Tensor or None")
            if value.dtype != torch.float32:
                raise TypeError(f"{owner_name}.{name} must have dtype torch.float32")
            if value.ndim > 1:
                raise ValueError(f"{owner_name}.{name} must be 0-D or 1-D")


@dataclass(frozen=True)
class NRV1Weights:
    """Compact PRQ1 (NRV1 dual32) seeds and signed E4M3 scales for both expert projections.

    Seeds use uint16[E,N,K/16]. Scales use E4M3[E,N,K/128]. Preparation
    preserves signed scale values. Optional positive FP32 ``w13_global_scale``
    and ``w2_global_scale`` tensors (scalar or ``[E]``) apply a per-expert
    output weight multiplier in FP32.
    """

    w13_seeds: torch.Tensor
    w13_scales: torch.Tensor
    w2_seeds: torch.Tensor
    w2_scales: torch.Tensor
    w13_prefill_global: torch.Tensor | None = None
    w2_prefill_global: torch.Tensor | None = None
    a1_gscale: torch.Tensor | None = None
    a2_gscale: torch.Tensor | None = None
    w13_global_scale: torch.Tensor | None = None
    w2_global_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        for name in ("w13_seeds", "w2_seeds", "w13_scales", "w2_scales"):
            tensor = getattr(self, name)
            dtype = torch.uint16 if name.endswith("seeds") else torch.float8_e4m3fn
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
                raise TypeError(f"NRV1Weights.{name} must be a {dtype} tensor")
            if tensor.ndim != 3:
                raise ValueError(f"NRV1Weights.{name} must have three dimensions")
        _validate_nrv_optional_globals("NRV1Weights", self)


@dataclass(frozen=True)
class NRV2Weights:
    """Compact NRV2 seeds and signed E4M3 scales for both expert projections.

    Seeds use uint16[E,N,K/8]. Scales use E4M3[E,N,ceil(K/G)], where
    PackedSource declares G. Preparation preserves signed scale values.
    Optional positive FP32 ``w13_global_scale`` and ``w2_global_scale`` tensors
    (scalar or ``[E]``) apply a per-expert weight multiplier across both A16
    and A4 paths. Optional W2-s prefill globals and reciprocal activation
    global scales are consumed by A4 prefill and ignored by A16 decode.
    """

    w13_seeds: torch.Tensor
    w13_scales: torch.Tensor
    w2_seeds: torch.Tensor
    w2_scales: torch.Tensor
    w13_prefill_global: torch.Tensor | None = None
    w2_prefill_global: torch.Tensor | None = None
    a1_gscale: torch.Tensor | None = None
    a2_gscale: torch.Tensor | None = None
    w13_global_scale: torch.Tensor | None = None
    w2_global_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        for name in ("w13_seeds", "w2_seeds", "w13_scales", "w2_scales"):
            tensor = getattr(self, name)
            dtype = torch.uint16 if name.endswith("seeds") else torch.float8_e4m3fn
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
                raise TypeError(f"NRV2Weights.{name} must be a {dtype} tensor")
            if tensor.ndim != 3:
                raise ValueError(f"NRV2Weights.{name} must have three dimensions")
        _validate_nrv_optional_globals("NRV2Weights", self)


@dataclass(frozen=True)
class PackedWeights:
    """Ordinary packed MoE checkpoint tensors, without runtime policy fields.

    ``w13_global_scales`` accepts a scalar, [E], or [E,2] gains in the
    physical half order declared by ``w13_layout``. Paired gains require
    NVFP4 A4 dynamic execution and remain distinct through FC1 activation.
    Activation scales are optional source metadata. A16 preparation uses unit
    scales; ModelOpt NVFP4 A4/A8 preparation requires both scale tensors.
    Raw MXFP8 sources may omit ``w13_global_scales``/``w2_global_scales``; the
    W8A8-MX expert then runs with unit per-expert alphas.
    ``immutable_input_scales`` promises that input scale values remain unchanged
    throughout prepared bindings and graph replay; reprepare after mutation.
    """

    w13: torch.Tensor
    w2: torch.Tensor
    w13_block_scales: torch.Tensor
    w2_block_scales: torch.Tensor
    w13_global_scales: torch.Tensor | None = None
    w2_global_scales: torch.Tensor | None = None
    input_scale: torch.Tensor | None = None
    intermediate_scale: torch.Tensor | None = None
    immutable_input_scales: bool = False

    def __post_init__(self) -> None:
        if type(self.immutable_input_scales) is not bool:
            raise TypeError("immutable_input_scales must be boolean")
        for name in (
            "w13",
            "w2",
            "w13_block_scales",
            "w2_block_scales",
        ):
            if not isinstance(getattr(self, name), torch.Tensor):
                raise TypeError(f"PackedWeights.{name} must be a torch.Tensor")
        for name in (
            "w13_global_scales",
            "w2_global_scales",
            "input_scale",
            "intermediate_scale",
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, torch.Tensor):
                raise TypeError(f"PackedWeights.{name} must be a tensor or None")


@dataclass(frozen=True)
class CsfBlockPlanes:
    """Rank-local lossless FP4 scale blocks, one CPU plane per expert."""

    planes: tuple

    def __post_init__(self):
        from b12x.loader._csf_blocks import CsfBlockPlane

        if not self.planes or any(
            not isinstance(p, CsfBlockPlane) for p in self.planes
        ):
            raise TypeError("CSF blocks require a nonempty tuple of CPU scale planes")
        first = self.planes[0]
        for plane in self.planes:
            plane.validate()
            if (plane.rows, plane.columns, plane.quantization) != (
                first.rows,
                first.columns,
                first.quantization,
            ):
                raise ValueError(
                    "CSF expert scale planes must have matching geometry and quantization"
                )


@dataclass(frozen=True)
class Nvfp4CsfWeights:
    """Native NVFP4 weights with compressed E4M3 scales and shared scratch.

    FC1 weights and compressed rows use up/gate order. Scale planes use
    the lossless 32x2 checkpoint encoding.
    The packed bundle's block-scale tensors are caller-owned expansion
    buffers. Their contents are overwritten before each expert invocation.
    Separate concurrent execution streams require separate buffers.
    """

    packed: PackedWeights
    w13_scales: CsfBlockPlanes | CsfSource
    w2_scales: CsfBlockPlanes | CsfSource


@dataclass(frozen=True)
class Mxfp4CsfWeights:
    """MXFP4-CSF nibbles, one-bit byte offsets and caller-owned scale buffers.

    Scale planes use the lossless 32x2 checkpoint encoding.
    Buffers may be shared only by serialized layer executions on one CUDA
    stream. Concurrent model execution lanes require separate buffers.
    Routed experts expand into native scale layouts before compute at every
    token capacity, including compact W4A8 layouts.
    """

    w13: torch.Tensor
    w2: torch.Tensor
    w13_scales: CsfBlockPlanes | CsfSource
    w2_scales: CsfBlockPlanes | CsfSource
    w13_scale_scratch: torch.Tensor
    w2_scale_scratch: torch.Tensor


@dataclass(frozen=True, kw_only=True)
class PreparedExperts:
    """Prepared expert tensors owned by a canonical weight plan."""

    plan: "WeightPlan"
    _impl: "B12XFP4ExpertWeights"

    def __post_init__(self) -> None:
        from ._impl import B12XFP4ExpertWeights
        from .planning import WeightPlan

        if not isinstance(self.plan, WeightPlan):
            raise TypeError("plan must be a canonical WeightPlan")
        if not isinstance(self._impl, B12XFP4ExpertWeights):
            raise TypeError("_impl must be prepared B12X expert weights")
        if self._impl.plan != self.plan._impl:
            raise ValueError("prepared experts do not match the canonical plan")

    @property
    def num_experts(self) -> int:
        return self._impl.num_experts

    @property
    def hidden_size(self) -> int:
        return self._impl.hidden_size

    @property
    def intermediate_size(self) -> int:
        return self._impl.intermediate_size

    @property
    def device(self) -> torch.device:
        return self._impl.w1_fp4.device

    @property
    def has_csf_blocks(self) -> bool:
        decoder = self._impl.nvfp4_csf
        return decoder is not None and decoder.first.geometry[3] in range(4, 10)

    @property
    def w1_fp4(self) -> torch.Tensor:
        return self._impl.w1_fp4

    @property
    def w2_fp4(self) -> torch.Tensor:
        return self._impl.w2_fp4

    @property
    def w1_blockscale(self) -> torch.Tensor:
        return self._impl.w1_blockscale

    @property
    def w2_blockscale(self) -> torch.Tensor:
        return self._impl.w2_blockscale

    @property
    def w1_alphas(self):
        return self._impl.w1_alphas

    @property
    def w2_alphas(self):
        return self._impl.w2_alphas

    @property
    def a1_gscale(self):
        return self._impl.a1_gscale

    @property
    def a2_gscale(self):
        return self._impl.a2_gscale

    @property
    def representation(self):
        return self._impl.representation

    @property
    def nvfp4_csf(self):
        return self._impl.nvfp4_csf

    @property
    def transforms(self):
        return self._impl.plan.transforms

    def release_weight_views(self) -> None:
        """Release cached view wrappers for this prepared expert bundle."""
        from ._binding_ops import release_weight_views

        release_weight_views(self._impl)


__all__ = [
    "CsfBlockPlanes",
    "Nvfp4CsfWeights",
    "Mxfp4CsfWeights",
    "PackedWeights",
    "IQ2XSWeights",
    "BlockQuantWeights",
    "NRV1Weights",
    "NRV2Weights",
    "PreparedExperts",
    "PreparedWeightFormat",
    "ScaleEncoding",
    "ScaleFactors",
    "TrellisWeights",
    "WeightEncoding",
    "WeightPacking",
]
