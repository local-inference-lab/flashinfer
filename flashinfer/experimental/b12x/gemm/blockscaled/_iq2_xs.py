"""Lossless dense block-quantized storage prepared from safetensors block payloads."""

from dataclasses import dataclass

import torch

from b12x._lib.quant.block_codec import block_codec


@dataclass(frozen=True)
class BlockQuantLinearWeight:
    """Encoded tiles and codec-specific metadata, in bytes.

    XS metadata is [ceil(N/128),K/256,1280]; XXS bases are [K/256,N,2].
    Q8_0 uses [N/B,K/32,B,32] payload tiles and [K/32,N,2] bases.
    NRV2 (PRQ2) stores ``[N/B, K/256, B, 64]`` uint8 seed tiles and
    ``[K/256, N, 256/G]`` signed E4M3 scale bytes (G in {16, 32, 64, 128}).
    NRV3 (PRQ3) stores ``[N/B, K/256, B, 96]`` uint8 packed 12-bit seed tiles
    and ``[K/256, N, 256/G]`` signed E4M3 scale bytes (G in {16, 32, 64, 128}).

    The [N,K/4] descriptor byte view stores [N/B,K/256,B,64] tiles,
    where B is 128 for N divisible by 128, and 8 otherwise.
    Each XS metadata tile holds 128 FP16 block bases followed by eight planes
    of 128 packed scale pairs. Only the final XS N metadata tile is padded.
    Tensors are owned by this object and must remain unmodified during use.
    """

    values: torch.Tensor
    metadata: torch.Tensor
    in_features: int
    out_features: int
    codec: str = "iq2_xs"
    global_scale: torch.Tensor | None = None

    @property
    def padded_in_features(self) -> int:
        return self.in_features


IQ2XSLinearWeight = BlockQuantLinearWeight


def pack_iq2_xs_weight(
    blocks: torch.Tensor, *, codec: str = "iq2_xs", allocate=None
) -> BlockQuantLinearWeight:
    """Retile raw blocks without expanding their packed numeric encoding."""
    from ._a16 import _check_tensor

    spec = block_codec(codec)
    if blocks.device.type != "cuda":
        raise ValueError("IQ2_XS weights must be on CUDA")
    _check_tensor("IQ2_XS blocks", blocks, blocks.device, torch.uint8)
    if (
        blocks.ndim != 3
        or blocks.shape[-1] != spec.block_bytes
        or min(blocks.shape) <= 0
    ):
        raise ValueError(
            f"{codec.upper()} blocks must have positive shape [N,K/{spec.block_weights},{spec.block_bytes}]"
        )
    n, kb, _ = blocks.shape
    if n % 8:
        raise ValueError("IQ2_XS dense weights require N divisible by 8")
    with torch.cuda.device(blocks.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("IQ2_XS weight packing must precede CUDA graph capture")
    bases = blocks[..., :2].contiguous()
    if not torch.isfinite(bases.view(torch.float16)).all().item():
        raise ValueError("IQ2_XS block bases must be finite")
    return _retile_dense_blocks(blocks, bases, spec, codec=codec, allocate=allocate)


def _retile_dense_blocks(blocks, bases, spec, *, codec, allocate=None):
    n, kb, _ = blocks.shape
    if not spec.subscale_bytes:
        # Compact block-major bases: no N-tail padding in resident storage.
        if allocate is None:
            metadata = bases.permute(1, 0, 2).contiguous()
        else:
            metadata = allocate((kb, n, 2), dtype=torch.uint8, device=blocks.device)
            metadata.copy_(bases.permute(1, 0, 2))
    else:
        nt = (n + 127) // 128
        metadata = (
            torch.zeros((nt, kb, 1280), dtype=torch.uint8, device=blocks.device)
            if allocate is None
            else allocate(
                (nt, kb, 1280), dtype=torch.uint8, device=blocks.device
            ).zero_()
        )
        # Row padding is confined to metadata, preserving the descriptor matrix.
        base_rows = torch.zeros(
            (nt * 128, kb, 2), dtype=torch.uint8, device=blocks.device
        )
        scale_rows = torch.zeros(
            (nt * 128, kb, 8), dtype=torch.uint8, device=blocks.device
        )
        base_rows[:n].copy_(bases)
        scale_rows[:n].copy_(blocks[..., 66:])
        metadata[..., :256].copy_(
            base_rows.view(nt, 128, kb, 2).permute(0, 2, 1, 3).reshape(nt, kb, 256)
        )
        metadata[..., 256:].copy_(
            scale_rows.view(nt, 128, kb, 8).permute(0, 2, 3, 1).reshape(nt, kb, 1024)
        )
    tile_n = 128 if n % 128 == 0 else 8
    tiles = (
        blocks[..., 2 : 2 + spec.payload_bytes]
        .reshape(n // tile_n, tile_n, kb, spec.payload_bytes)
        .permute(0, 2, 1, 3)
    )
    if allocate is None:
        values = tiles.contiguous().view(n, kb * spec.payload_bytes)
    else:
        values = allocate(
            (n, kb * spec.payload_bytes), dtype=torch.uint8, device=blocks.device
        )
        values.view(n // tile_n, kb, tile_n, spec.payload_bytes).copy_(tiles)
    return BlockQuantLinearWeight(values, metadata, kb * spec.block_weights, n, codec)


def _own_storage(tensor: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` when it owns exactly its storage, else a compact copy."""
    if tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size():
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def _e4m3_has_nan(scales: torch.Tensor) -> bool:
    """True if any float8_e4m3fn element is NaN (0x7F or 0xFF)."""
    return bool(((scales.view(torch.uint8) & 0x7F) == 0x7F).any().item())


def _check_prq_group_size(group_size: int, family: str) -> int:
    if type(group_size) is not int or group_size not in (16, 32, 64, 128):
        raise ValueError(
            f"{family} group_size must be one of (16, 32, 64, 128), got {group_size!r}"
        )
    return group_size


def _prepare_prq_global_scale(
    global_scale: torch.Tensor | None,
    device: torch.device,
    family: str,
    *,
    allocate=None,
) -> torch.Tensor | None:
    if global_scale is None:
        return None
    if not isinstance(global_scale, torch.Tensor) or global_scale.device != device:
        raise ValueError(f"{family} global_scale must be a tensor on {device}")
    if global_scale.dtype != torch.float32:
        raise ValueError(
            f"{family} global_scale must have dtype torch.float32, got {global_scale.dtype}"
        )
    if global_scale.ndim > 1 or global_scale.numel() != 1:
        raise ValueError(f"{family} global_scale must be a scalar or 1-element tensor")
    flat = global_scale.reshape(1)
    if not bool((torch.isfinite(flat) & (flat > 0)).all().item()):
        raise ValueError(f"{family} global_scale must be finite and strictly positive")
    if allocate is None:
        return flat.clone(memory_format=torch.contiguous_format)
    out = allocate((1,), dtype=torch.float32, device=device)
    out.copy_(flat)
    return out


def pack_nrv2_weight(
    seeds: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    global_scale: torch.Tensor | None = None,
    allocate=None,
) -> BlockQuantLinearWeight:
    """Retile NRV2 (PRQ2) seeds and signed E4M3 scales without dequantization."""
    from ._a16 import _check_tensor

    group_size = _check_prq_group_size(group_size, "NRV2")
    codec = "nrv2" if group_size == 128 else f"nrv2_g{group_size}"
    if seeds.device.type != "cuda":
        raise ValueError("NRV2 weights must be on CUDA")
    _check_tensor("NRV2 seeds", seeds, seeds.device, torch.uint16)
    if scales is None:
        raise ValueError("NRV2 requires signed E4M3 scales")
    _check_tensor("NRV2 scales", scales, seeds.device, torch.float8_e4m3fn)
    if seeds.ndim != 2 or min(seeds.shape) <= 0:
        raise ValueError("NRV2 seeds must have positive shape [N,K/8]")
    n, seed_k = seeds.shape
    k = seed_k * 8
    if n % 8 or k % 256:
        raise ValueError("NRV2 dense weights require N8 and K256 alignment")
    if scales.shape != (n, k // group_size):
        raise ValueError(
            f"NRV2 G{group_size} scales must have shape [N,K/{group_size}]"
        )
    with torch.cuda.device(seeds.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("NRV2 weight packing must precede CUDA graph capture")
    if _e4m3_has_nan(scales):
        raise ValueError("NRV2 scales must be finite")
    prepared_global_scale = _prepare_prq_global_scale(
        global_scale, seeds.device, "NRV2", allocate=allocate
    )
    scales_per_block = 256 // group_size
    tile_n = 128 if n % 128 == 0 else 8
    tiles = (
        seeds.view(torch.uint8)
        .reshape(n // tile_n, tile_n, k // 256, 64)
        .permute(0, 2, 1, 3)
    )
    meta_src = (
        scales.view(torch.uint8).reshape(n, k // 256, scales_per_block).permute(1, 0, 2)
    )
    if allocate is None:
        values = _own_storage(tiles.contiguous()).view(n, k // 4)
        metadata = _own_storage(meta_src.contiguous())
    else:
        values = allocate((n, k // 4), dtype=torch.uint8, device=seeds.device)
        values.view(n // tile_n, k // 256, tile_n, 64).copy_(tiles)
        metadata = allocate(
            (k // 256, n, scales_per_block), dtype=torch.uint8, device=seeds.device
        )
        metadata.copy_(meta_src)
    return BlockQuantLinearWeight(
        values, metadata, k, n, codec, global_scale=prepared_global_scale
    )


def pack_nrv3_weight(
    seeds: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    global_scale: torch.Tensor | None = None,
    allocate=None,
) -> BlockQuantLinearWeight:
    """Retile NRV3 (PRQ3) packed 12-bit seeds and signed E4M3 scales without dequantization."""
    from ._a16 import _check_tensor

    group_size = _check_prq_group_size(group_size, "NRV3")
    codec = f"nrv3_g{group_size}"
    if seeds.device.type != "cuda":
        raise ValueError("NRV3 weights must be on CUDA")
    if seeds.dtype not in (torch.int32, torch.uint32):
        raise ValueError(
            f"NRV3 seeds must have dtype int32 or uint32, got {seeds.dtype}"
        )
    _check_tensor("NRV3 seeds", seeds, seeds.device)
    if scales is None:
        raise ValueError("NRV3 requires signed E4M3 scales")
    _check_tensor("NRV3 scales", scales, seeds.device, torch.float8_e4m3fn)
    if seeds.ndim != 2 or min(seeds.shape) <= 0:
        raise ValueError("NRV3 seeds must have positive shape [N,3*K/32]")
    n, seed_words = seeds.shape
    if n % 8 or seed_words % 24:
        raise ValueError("NRV3 dense weights require N8 and K256 alignment")
    k = (seed_words // 24) * 256
    if scales.shape != (n, k // group_size):
        raise ValueError(
            f"NRV3 G{group_size} scales must have shape [N,K/{group_size}]"
        )
    with torch.cuda.device(seeds.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("NRV3 weight packing must precede CUDA graph capture")
    if _e4m3_has_nan(scales):
        raise ValueError("NRV3 scales must be finite")
    prepared_global_scale = _prepare_prq_global_scale(
        global_scale, seeds.device, "NRV3", allocate=allocate
    )
    scales_per_block = 256 // group_size
    tile_n = 128 if n % 128 == 0 else 8
    tiles = (
        seeds.view(torch.uint8)
        .reshape(n // tile_n, tile_n, k // 256, 96)
        .permute(0, 2, 1, 3)
    )
    meta_src = (
        scales.view(torch.uint8).reshape(n, k // 256, scales_per_block).permute(1, 0, 2)
    )
    storage_k = (k * 3) // 8
    if allocate is None:
        values = _own_storage(tiles.contiguous()).view(n, storage_k)
        metadata = _own_storage(meta_src.contiguous())
    else:
        values = allocate((n, storage_k), dtype=torch.uint8, device=seeds.device)
        values.view(n // tile_n, k // 256, tile_n, 96).copy_(tiles)
        metadata = allocate(
            (k // 256, n, scales_per_block), dtype=torch.uint8, device=seeds.device
        )
        metadata.copy_(meta_src)
    return BlockQuantLinearWeight(
        values, metadata, k, n, codec, global_scale=prepared_global_scale
    )
