"""Compact NRV2 seed and signed-scale preparation for fused BF16 MoE."""

from __future__ import annotations

import torch

from .prepare import PreparedW4A16MoeWeights, _make_workspace


SCALE_GROUPS = (16, 32, 64, 128)


def _e4m3_has_nan(scales: torch.Tensor) -> bool:
    """True if any float8_e4m3fn element is NaN (0x7F or 0xFF)."""
    return bool(((scales.view(torch.uint8) & 0x7F) == 0x7F).any().item())


def pack_nrv2_matrix(
    seeds: torch.Tensor, scales: torch.Tensor, *, group_size: int, allocate=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair output rows r/r+8 and retain two uint16 seeds per K16 word.

    The packed planes are uint32[E,K/16,N/16,8,2] seeds and
    uint8[E,K/G,N/16,8,2] scales. Each seed still represents eight weights.
    """
    _validate_nrv2_matrix(seeds, scales, group_size=group_size)
    e, n, k8 = seeds.shape
    k = k8 * 8
    seeds = seeds.contiguous()
    if seeds.storage_offset() % 2:
        seeds = seeds.clone()
    words = seeds.view(torch.int32).permute(0, 2, 1)
    words = words.reshape(e, k // 16, n // 16, 2, 8).transpose(-2, -1).contiguous()
    metadata = scales.view(torch.uint8).permute(0, 2, 1)
    metadata = (
        metadata.reshape(e, k // group_size, n // 16, 2, 8)
        .transpose(-2, -1)
        .contiguous()
    )
    flat_words = words.reshape(-1)
    flat_metadata = metadata.reshape(-1)
    if allocate is not None:
        out_words = allocate(
            flat_words.shape, dtype=flat_words.dtype, device=flat_words.device
        )
        out_words.copy_(flat_words)
        out_metadata = allocate(
            flat_metadata.shape, dtype=flat_metadata.dtype, device=flat_metadata.device
        )
        out_metadata.copy_(flat_metadata)
        return out_words, out_metadata
    return flat_words, flat_metadata


def _validate_nrv2_matrix(seeds, scales, *, group_size):
    if type(group_size) is not int or group_size not in SCALE_GROUPS:
        raise ValueError(f"NRV2 scale group must be one of {SCALE_GROUPS}")
    if seeds.dtype != torch.uint16 or seeds.ndim != 3:
        raise ValueError("NRV2 seeds must be uint16 [E,N,K/8]")
    e, n, k8 = seeds.shape
    k = k8 * 8
    if min(e, n, k) <= 0 or n % 16 or k % 128:
        raise ValueError(
            "NRV2 requires positive dimensions, N divisible by 16 and K by 128"
        )
    if scales.dtype != torch.float8_e4m3fn or tuple(scales.shape) != (
        e,
        n,
        k // group_size,
    ):
        raise ValueError("NRV2 scales must be signed E4M3 [E,N,K/G]")
    if scales.device != seeds.device:
        raise ValueError("NRV2 seeds and scales must share one device")
    if _e4m3_has_nan(scales):
        raise ValueError("NRV2 scales must be finite")


def _validate_nrv1_matrix(seeds, scales, *, group_size: int = 128):
    if type(group_size) is not int or group_size != 128:
        raise ValueError("NRV1 scale group must be 128")
    if seeds.dtype != torch.uint16 or seeds.ndim != 3:
        raise ValueError("NRV1 seeds must be uint16 [E,N,K/16]")
    e, n, k16 = seeds.shape
    k = k16 * 16
    if min(e, n, k) <= 0 or n % 16 or k % 128:
        raise ValueError(
            "NRV1 requires positive dimensions, N divisible by 16 and K by 128"
        )
    if scales.dtype != torch.float8_e4m3fn or tuple(scales.shape) != (
        e,
        n,
        k // group_size,
    ):
        raise ValueError("NRV1 scales must be signed E4M3 [E,N,K/128]")
    if scales.device != seeds.device:
        raise ValueError("NRV1 seeds and scales must share one device")
    if _e4m3_has_nan(scales):
        raise ValueError("NRV1 scales must be finite")


def pack_nrv1_matrix(
    seeds: torch.Tensor, scales: torch.Tensor, *, group_size: int = 128, allocate=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair output rows r/r+8 with one uint16 dual32 seed per K16 chunk.

    The packed planes are uint32[E,K/16,N/16,8] seeds (low 16 bits for row r,
    high 16 bits for row r+8) and uint8[E,K/128,N/16,8,2] scales. Each uint16
    seed expands to 16 FP4 weights via dual32.
    """
    _validate_nrv1_matrix(seeds, scales, group_size=group_size)
    e, n, k16 = seeds.shape
    k = k16 * 16
    words = (
        seeds.permute(0, 2, 1)
        .reshape(e, k16, n // 16, 2, 8)
        .transpose(-2, -1)
        .contiguous()
        .view(torch.int32)
    )
    metadata = scales.view(torch.uint8).permute(0, 2, 1)
    metadata = (
        metadata.reshape(e, k // group_size, n // 16, 2, 8)
        .transpose(-2, -1)
        .contiguous()
    )
    flat_words = words.reshape(-1)
    flat_metadata = metadata.reshape(-1)
    if allocate is not None:
        out_words = allocate(
            flat_words.shape, dtype=flat_words.dtype, device=flat_words.device
        )
        out_words.copy_(flat_words)
        out_metadata = allocate(
            flat_metadata.shape, dtype=flat_metadata.dtype, device=flat_metadata.device
        )
        out_metadata.copy_(flat_metadata)
        return out_words, out_metadata
    return flat_words, flat_metadata


def _prepare_nrv_global_scale(
    tensor: torch.Tensor | None,
    num_experts: int,
    device: torch.device,
    family: str,
    name: str,
    allocate=None,
) -> torch.Tensor:
    alloc = torch.empty if allocate is None else allocate
    with torch.inference_mode(False):
        out = alloc((num_experts,), dtype=torch.float32, device=device)
        if tensor is None:
            return out.fill_(1.0)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{family} {name} must be a torch.Tensor or None")
        if tensor.device != device:
            raise ValueError(f"{family} {name} must share the weight device")
        if tensor.dtype != torch.float32:
            raise TypeError(f"{family} {name} must have dtype torch.float32")
        if tensor.ndim > 1:
            raise ValueError(f"{family} {name} must be 0-D or 1-D")
        flat = tensor.reshape(-1)
        if flat.numel() not in (1, num_experts):
            raise ValueError(
                f"{family} {name} must have 1 or {num_experts} elements, got {flat.numel()}"
            )
        if not bool((torch.isfinite(flat) & (flat > 0)).all().item()):
            raise ValueError(f"{family} {name} must be finite and strictly positive")
        if flat.numel() == 1:
            out.copy_(flat.expand(num_experts))
        else:
            out.copy_(flat)
        return out


def prepare_nrv1_moe_weights(
    w13_seeds: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_seeds: torch.Tensor,
    w2_scales: torch.Tensor,
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    activation: str,
    group_size: int = 128,
    w13_layout: str = "w13",
    w13_global_scale: torch.Tensor | None = None,
    w2_global_scale: torch.Tensor | None = None,
    allocate=None,
) -> PreparedW4A16MoeWeights:
    """Prepare non-gated PRQ1 (NRV1 dual32) ReLU2 experts without weight expansion."""
    if activation != "relu2" or w13_layout not in {"w13", "w31"}:
        raise ValueError(
            "NRV1 supports non-gated ReLU2 experts with w13/w31 source order"
        )
    if (
        min(hidden_size, intermediate_size, num_experts) <= 0
        or hidden_size % 128
        or intermediate_size % 128
    ):
        raise ValueError(
            "NRV1 fused MoE requires positive geometry and H/I divisible by 128"
        )
    if not w13_seeds.is_cuda or any(
        t.device != w13_seeds.device for t in (w13_scales, w2_seeds, w2_scales)
    ):
        raise ValueError("NRV1 preparation requires tensors on one CUDA device")
    if tuple(w13_seeds.shape) != (
        num_experts,
        intermediate_size,
        hidden_size // 16,
    ) or tuple(w2_seeds.shape) != (num_experts, hidden_size, intermediate_size // 16):
        raise ValueError("NRV1 expert projection dimensions do not match")
    q13, s13 = pack_nrv1_matrix(
        w13_seeds, w13_scales, group_size=group_size, allocate=allocate
    )
    q2, s2 = pack_nrv1_matrix(
        w2_seeds, w2_scales, group_size=group_size, allocate=allocate
    )
    if w13_global_scale is None and w2_global_scale is None:
        with torch.inference_mode(False):
            unit = (torch.empty if allocate is None else allocate)(
                (num_experts,), dtype=torch.float32, device=w13_seeds.device
            ).fill_(1)
        w13_gs = unit
        w2_gs = unit
    else:
        w13_gs = _prepare_nrv_global_scale(
            w13_global_scale,
            num_experts,
            w13_seeds.device,
            "NRV1",
            "w13_global_scale",
            allocate=allocate,
        )
        w2_gs = _prepare_nrv_global_scale(
            w2_global_scale,
            num_experts,
            w13_seeds.device,
            "NRV1",
            "w2_global_scale",
            allocate=allocate,
        )
    return PreparedW4A16MoeWeights(
        w13=q13,
        w13_scale=s13,
        w13_global_scale=w13_gs,
        w2=q2,
        w2_scale=s2,
        w2_global_scale=w2_gs,
        workspace=_make_workspace(w13_seeds.device),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        is_gated=False,
        params_dtype=torch.bfloat16,
        fc1_tile_n=64,
        fc2_tile_n=64,
        source_format="nrv1",
        w13_layout="packed",
        weight_layout="nrv1",
        scale_format=f"nrv1_g{group_size}",
    )


def prepare_nrv2_moe_weights(
    w13_seeds: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_seeds: torch.Tensor,
    w2_scales: torch.Tensor,
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    activation: str,
    group_size: int = 128,
    w13_layout: str = "w13",
    activation_mode: str = "a16",
    w13_global_scale: torch.Tensor | None = None,
    w2_global_scale: torch.Tensor | None = None,
    allocate=None,
) -> PreparedW4A16MoeWeights:
    """Prepare non-gated ReLU2 experts without expanding the weight matrices."""
    if activation != "relu2" or w13_layout not in {"w13", "w31"}:
        raise ValueError(
            "NRV2 supports non-gated ReLU2 experts with w13/w31 source order"
        )
    if (
        min(hidden_size, intermediate_size, num_experts) <= 0
        or hidden_size % 128
        or intermediate_size % 128
    ):
        raise ValueError(
            "NRV2 fused MoE requires positive geometry and H/I divisible by 128"
        )
    if not w13_seeds.is_cuda or any(
        t.device != w13_seeds.device for t in (w13_scales, w2_seeds, w2_scales)
    ):
        raise ValueError("NRV2 preparation requires tensors on one CUDA device")
    if tuple(w13_seeds.shape) != (
        num_experts,
        intermediate_size,
        hidden_size // 8,
    ) or tuple(w2_seeds.shape) != (num_experts, hidden_size, intermediate_size // 8):
        raise ValueError("NRV2 expert projection dimensions do not match")
    if activation_mode not in {"a16", "a4"}:
        raise ValueError("NRV2 activation_mode must be a16 or a4")
    if activation_mode == "a4":
        if group_size != 128:
            raise ValueError("NRV2 A4 requires G128")
        _validate_nrv2_matrix(w13_seeds, w13_scales, group_size=group_size)
        _validate_nrv2_matrix(w2_seeds, w2_scales, group_size=group_size)
        if allocate is not None:
            q13_u16 = allocate(
                w13_seeds.shape, dtype=w13_seeds.dtype, device=w13_seeds.device
            )
            q13_u16.copy_(w13_seeds)
            q2_u16 = allocate(
                w2_seeds.shape, dtype=w2_seeds.dtype, device=w2_seeds.device
            )
            q2_u16.copy_(w2_seeds)
            s13_fp8 = allocate(
                w13_scales.shape, dtype=w13_scales.dtype, device=w13_scales.device
            )
            s13_fp8.copy_(w13_scales)
            s2_fp8 = allocate(
                w2_scales.shape, dtype=w2_scales.dtype, device=w2_scales.device
            )
            s2_fp8.copy_(w2_scales)
            q13 = q13_u16.view(torch.int32)
            q2 = q2_u16.view(torch.int32)
            s13 = s13_fp8.view(torch.uint8)
            s2 = s2_fp8.view(torch.uint8)
        else:
            from b12x.moe.fused_moe.weights import _aligned_nrv2_a4_plane

            # Contiguous offset views can still violate reinterpretation/alignment.
            q13 = _aligned_nrv2_a4_plane(w13_seeds).view(torch.int32)
            q2 = _aligned_nrv2_a4_plane(w2_seeds).view(torch.int32)
            s13 = _aligned_nrv2_a4_plane(w13_scales).view(torch.uint8)
            s2 = _aligned_nrv2_a4_plane(w2_scales).view(torch.uint8)
    else:
        q13, s13 = pack_nrv2_matrix(
            w13_seeds, w13_scales, group_size=group_size, allocate=allocate
        )
        q2, s2 = pack_nrv2_matrix(
            w2_seeds, w2_scales, group_size=group_size, allocate=allocate
        )
    if w13_global_scale is None and w2_global_scale is None:
        with torch.inference_mode(False):
            unit = (torch.empty if allocate is None else allocate)(
                (num_experts,), dtype=torch.float32, device=w13_seeds.device
            ).fill_(1)
        w13_gs = unit
        w2_gs = unit
    else:
        w13_gs = _prepare_nrv_global_scale(
            w13_global_scale,
            num_experts,
            w13_seeds.device,
            "NRV2",
            "w13_global_scale",
            allocate=allocate,
        )
        w2_gs = _prepare_nrv_global_scale(
            w2_global_scale,
            num_experts,
            w13_seeds.device,
            "NRV2",
            "w2_global_scale",
            allocate=allocate,
        )
    return PreparedW4A16MoeWeights(
        w13=q13,
        w13_scale=s13,
        w13_global_scale=w13_gs,
        w2=q2,
        w2_scale=s2,
        w2_global_scale=w2_gs,
        workspace=_make_workspace(w13_seeds.device),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        is_gated=False,
        params_dtype=torch.bfloat16,
        fc1_tile_n=64,
        fc2_tile_n=64,
        source_format="nrv2",
        w13_layout="packed",
        weight_layout="nrv2",
        # A4 planes stay row-major; A16 M1 reads them in place (nrv2_r128).
        scale_format="nrv2_r128" if activation_mode == "a4" else f"nrv2_g{group_size}",
    )
