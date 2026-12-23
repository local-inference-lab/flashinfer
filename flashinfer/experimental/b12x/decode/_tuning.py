"""Tuning contract and query/config types for ``b12x.decode`` (``moe.decode``)."""

from __future__ import annotations

from dataclasses import dataclass

from b12x.preparation import FrozenMapping
from b12x.preparation.tuning import Knob, ParameterBinding, TuningContract

from ._tile_ar import _SUPPORTED_WIRE_MODES, resolve_tile_ar_transport


@dataclass(frozen=True, kw_only=True)
class DecodeLayerQuery:
    """Immutable specialization query for persistent SM120 post-attention decode."""

    backend: str = "w4a8"  # "w4a8" | "w4a8_ffn" | "trellismx_p8"
    hidden_size: int = 5120
    inter_local: int = 576
    experts: int = 384
    top_k: int = 6
    local_groups: int = 2
    rank_dim: int = 1024
    group_width: int = 4096
    shared_inter: int = 0
    world_size: int = 4
    rank: int = 0
    max_tokens: int = 16
    weight_pack: str = "canonical_presplit"
    csf_inline: bool = False
    wire_mode: str = "bf16"
    epilogue_mode: int = 0
    has_attn_fn: bool = True
    run_ffn_fn: bool = True
    write_stream_mean: bool = False
    has_token_scale: bool = False
    fuse_inv_rope: bool = True
    fn_is_bf16: bool = False
    norm_is_bf16: bool = True
    score_func: str = "sigmoid"
    renormalize: bool = True
    has_correction_bias: bool = True
    has_image_bias: bool = False
    has_valid_tokens: bool = False
    bias_is_bf16: bool = False
    emit_next_mxfp8: bool = True
    p8_input_mode: str = "1plane"
    rp2_stride: int = 0
    fp16_route_output: bool = False
    rms_eps: float = 1e-20
    hc_eps: float = 1e-6
    norm_eps: float = 1e-6
    sinkhorn_iters: int = 20
    swiglu_limit: float | None = None


@dataclass(frozen=True, kw_only=True)
class DecodeLayerConfig:
    """Tunable execution policy for SM120 persistent decode layers."""

    transport: str  # "bypass" (world_size==1) | "oneshot" | "rsag"
    use_pdl: bool = True


def _default_config(query: DecodeLayerQuery, _device=None) -> DecodeLayerConfig:
    transport, _ = resolve_tile_ar_transport(
        query.max_tokens,
        query.world_size,
        kind=("mlp" if query.backend == "w4a8_ffn" else "attn"),
    )
    return DecodeLayerConfig(
        transport=transport,
        use_pdl=True,
    )


def _encode_query(query: DecodeLayerQuery) -> dict[str, object]:
    return {name: getattr(query, name) for name in query.__dataclass_fields__}


def _encode_config(config: DecodeLayerConfig) -> dict[str, object]:
    return {
        "transport": str(config.transport),
        "use_pdl": bool(config.use_pdl),
    }


def _decode_config(payload: FrozenMapping) -> DecodeLayerConfig:
    return DecodeLayerConfig(
        transport=str(payload["transport"]),
        use_pdl=bool(payload["use_pdl"]),
    )


def validate_decode_geometry(
    *,
    backend: str | None,
    hidden_size: int,
    inter_local: int = 576,
    experts: int = 384,
    top_k: int = 6,
    local_groups: int = 2,
    rank_dim: int = 1024,
    group_width: int = 4096,
    shared_inter: int = 0,
    world_size: int = 4,
    rank: int | None = None,
    max_tokens: int = 16,
    fuse_inv_rope: bool = True,
    head_dim: int = 512,
    nope_dim: int | None = None,
    rope_dim: int | None = None,
    has_attn_fn: bool = True,
    p8_input_mode: str = "1plane",
    rp2_stride: int = 0,
    check_wo: bool = True,
) -> None:
    """Shared backend-aware geometry validator used by planning, ``is_supported``, and direct kernels."""
    if backend is not None and backend not in ("w4a8", "w4a8_ffn", "trellismx_p8"):
        raise ValueError(f"unsupported decode backend {backend!r}")
    ws = int(world_size)
    if ws not in (1, 2, 3, 4):
        raise ValueError(f"unsupported world_size {ws}")
    if rank is not None and not 0 <= int(rank) < ws:
        raise ValueError(f"rank {rank} out of [0, {ws})")
    h = int(hidden_size)
    if h <= 0 or h % 256 != 0:
        raise ValueError(f"hidden_size must be a multiple of 256, got {h}")
    if backend == "trellismx_p8" and h % 512 != 0:
        raise ValueError(
            f"trellismx_p8 backend requires hidden_size % 512 == 0, got {h}"
        )
    if backend != "trellismx_p8":
        inter = int(inter_local)
        if inter < 64 or inter % 64 != 0:
            raise ValueError(f"inter_local must be a multiple of 64 >= 64, got {inter}")
    e = int(experts)
    if e < 1:
        raise ValueError(f"experts must be >= 1, got {e}")
    tk = int(top_k)
    max_tk = min(32, e)
    if not 1 <= tk <= max_tk:
        raise ValueError(f"top_k must be in [1, {max_tk}] (experts={e}), got {tk}")
    mt = int(max_tokens)
    if mt <= 0 or mt > 128:
        raise ValueError(f"max_tokens must be in [1, 128], got {mt}")
    sh = int(shared_inter)
    if sh < 0 or (sh > 0 and sh % 64 != 0):
        raise ValueError(f"shared_inter must be 0 or a multiple of 64 >= 64, got {sh}")
    if check_wo and backend != "w4a8_ffn":
        if int(local_groups) <= 0:
            raise ValueError(f"local_groups must be >= 1, got {local_groups}")
        if int(rank_dim) < 128 or int(rank_dim) % 128 != 0:
            raise ValueError(
                f"rank_dim must be a positive multiple of 128, got {rank_dim}"
            )
        if int(group_width) < 128 or int(group_width) % 128 != 0:
            raise ValueError(
                f"group_width must be a positive multiple of 128, got {group_width}"
            )
        if fuse_inv_rope:
            hd = int(head_dim)
            if hd <= 0:
                raise ValueError(f"fuse_inv_rope=True requires head_dim > 0, got {hd}")
            if nope_dim is not None or rope_dim is not None:
                nd = 0 if nope_dim is None else int(nope_dim)
                rd = 0 if rope_dim is None else int(rope_dim)
                if nd < 0 or rd < 0 or (rd % 2 != 0) or (nd + rd != hd):
                    raise ValueError(
                        f"fuse_inv_rope=True requires head_dim > 0, nope_dim >= 0, "
                        f"rope_dim >= 0 (even), and nope_dim + rope_dim == head_dim, "
                        f"got head_dim={hd}, nope_dim={nd}, rope_dim={rd}"
                    )
                if (nd % 8 != 0) or (rd % 8 != 0):
                    raise ValueError(
                        f"fuse_inv_rope=True requires nope_dim and rope_dim to be "
                        f"multiples of 8 for 16B-aligned vectorized rotation, "
                        f"got nope_dim={nd}, rope_dim={rd}"
                    )
            elif hd % 8 != 0:
                raise ValueError(
                    f"fuse_inv_rope=True requires head_dim % 8 == 0, got {hd}"
                )
            if int(group_width) % hd != 0:
                raise ValueError(
                    f"fuse_inv_rope=True requires group_width % head_dim ({hd}) == 0, "
                    f"got {group_width}"
                )
    if backend == "trellismx_p8":
        if not has_attn_fn:
            raise ValueError("trellismx_p8 backend requires has_attn_fn=True")
        if p8_input_mode not in ("1plane", "rp2"):
            raise ValueError(f"unsupported p8_input_mode {p8_input_mode!r}")
        if p8_input_mode == "rp2" and int(rp2_stride) < mt:
            raise ValueError(
                f"p8_input_mode='rp2' requires rp2_stride >= max_tokens ({mt}) "
                f"to avoid plane overlap, got {rp2_stride}"
            )


def _validate_query(query: DecodeLayerQuery, _device=None) -> None:
    if not isinstance(query, DecodeLayerQuery):
        raise TypeError("query must be DecodeLayerQuery")
    if query.wire_mode not in _SUPPORTED_WIRE_MODES:
        raise ValueError(
            f"invalid wire_mode {query.wire_mode!r}; expected one of {_SUPPORTED_WIRE_MODES}"
        )
    validate_decode_geometry(
        backend=query.backend,
        hidden_size=query.hidden_size,
        inter_local=query.inter_local,
        experts=query.experts,
        top_k=query.top_k,
        local_groups=query.local_groups,
        rank_dim=query.rank_dim,
        group_width=query.group_width,
        shared_inter=query.shared_inter,
        world_size=query.world_size,
        rank=query.rank,
        max_tokens=query.max_tokens,
        fuse_inv_rope=query.fuse_inv_rope,
        head_dim=512,
        nope_dim=448,
        rope_dim=64,
        has_attn_fn=query.has_attn_fn,
        p8_input_mode=query.p8_input_mode,
        rp2_stride=query.rp2_stride,
    )


def _validate_config(
    query: DecodeLayerQuery, config: DecodeLayerConfig, _device=None
) -> None:
    if not isinstance(config, DecodeLayerConfig):
        raise TypeError("config must be DecodeLayerConfig")
    valid_transports = _parameters(query)["transport"]
    if config.transport not in valid_transports:
        raise ValueError(
            f"invalid decode transport {config.transport!r} for world_size={query.world_size}; "
            f"expected one of {valid_transports}"
        )
    if not isinstance(config.use_pdl, bool):
        raise TypeError("config.use_pdl must be bool")


def _parameters(query: DecodeLayerQuery, _device=None) -> dict[str, tuple[object, ...]]:
    transports = ("bypass",) if query.world_size == 1 else ("oneshot", "rsag")
    return {
        "transport": transports,
        "use_pdl": (True, False),
    }


TUNING = TuningContract(
    component_id="moe.decode",
    query_schema_version=23,
    config_schema_version=23,
    query_fields=frozenset(DecodeLayerQuery.__dataclass_fields__),
    config_fields=frozenset(DecodeLayerConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=_encode_config,
    decode_config=_decode_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="transport", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="use_pdl", values=(True, False), binding=ParameterBinding.COMPILE),
    ),
    parameters=_parameters,
)


__all__ = [
    "DecodeLayerConfig",
    "DecodeLayerQuery",
    "TUNING",
    "validate_decode_geometry",
]
