"""Tuning contract and query/config types for ``b12x.decode`` (``moe.decode``)."""

from __future__ import annotations

from dataclasses import dataclass

from b12x.preparation import FrozenMapping
from b12x.preparation.tuning import Knob, ParameterBinding, TuningContract

from ._tile_ar import _SUPPORTED_WIRE_MODES, resolve_tile_ar_transport


@dataclass(frozen=True, kw_only=True)
class DecodeLayerQuery:
    """Immutable specialization query for persistent SM120 post-attention decode."""

    backend: str = "w4a8"  # "w4a8" | "w4a8_ffn" | "trellismx_p8" | "bvt" | "bvt_ffn"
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
    use_mhc: bool = True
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
    direct_bf16_output: bool = False
    rms_eps: float = 1e-20
    hc_eps: float = 1e-6
    norm_eps: float = 1e-6
    sinkhorn_iters: int = 20
    swiglu_limit: float | None = None
    tile_layout: str = "hyb_n32k64"
    sign_xor_mode: str = "hash_msb_d2"
    w1_sign_xor_mode: str | None = None
    w2_sign_xor_mode: str | None = None
    allow_dual2_w1: bool = False
    allow_dual2_w2: bool = False
    allow_dual2_hi_w1: bool = False
    allow_dual2_hi_w2: bool = False
    lut_entries: int = 4096
    apply_h128_in: bool = True
    apply_h128_mid: bool = True
    rate_k_step: tuple[int, ...] = (3, 4, 5, 6, 7, 8)
    rate_s_bits: tuple[int, ...] = (11, 11, 11, 10, 9, 8)


@dataclass(frozen=True, kw_only=True)
class DecodeLayerConfig:
    """Tunable execution policy for SM120 persistent decode layers."""

    transport: str  # "bypass" (world_size==1) | "oneshot" | "rsag"
    use_pdl: bool = True


def _default_config(query: DecodeLayerQuery, _device=None) -> DecodeLayerConfig:
    transport, _ = resolve_tile_ar_transport(
        query.max_tokens,
        query.world_size,
        kind=("mlp" if query.backend in ("w4a8_ffn", "bvt_ffn") else "attn"),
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


from ._tile_ar import validate_decode_geometry  # noqa: E402


def _validate_query(query: DecodeLayerQuery, _device=None) -> None:
    if not isinstance(query, DecodeLayerQuery):
        raise TypeError("query must be DecodeLayerQuery")
    if query.backend not in ("w4a8", "w4a8_ffn", "trellismx_p8", "bvt", "bvt_ffn"):
        raise ValueError(
            "DecodeLayerQuery requires concrete backend in "
            f"('w4a8', 'w4a8_ffn', 'trellismx_p8', 'bvt', 'bvt_ffn'), got {query.backend!r}"
        )
    if isinstance(query.rank, bool) or not isinstance(query.rank, int):
        raise ValueError(
            f"DecodeLayerQuery requires concrete integer rank, got {query.rank!r}"
        )
    if query.wire_mode not in _SUPPORTED_WIRE_MODES:
        raise ValueError(
            f"invalid wire_mode {query.wire_mode!r}; expected one of {_SUPPORTED_WIRE_MODES}"
        )
    if not query.use_mhc and query.backend != "bvt_ffn":
        raise ValueError(
            f"DecodeLayerQuery use_mhc=False requires backend='bvt_ffn', got {query.backend!r}"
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
    if (
        query.backend == "trellismx_p8"
        and query.p8_input_mode == "bvt32_h128"
        and not query.fp16_route_output
    ):
        raise ValueError("p8_input_mode='bvt32_h128' requires fp16_route_output=True")
    if query.direct_bf16_output and query.backend != "trellismx_p8":
        raise ValueError(
            "DecodeLayerQuery direct_bf16_output=True is only supported for "
            f"backend='trellismx_p8', got {query.backend!r}"
        )
    if query.backend in ("bvt", "bvt_ffn"):
        if str(query.tile_layout) != "hyb_n32k64":
            raise ValueError(
                "DecodeLayerQuery backend='bvt'/'bvt_ffn' requires "
                f"tile_layout='hyb_n32k64', got {query.tile_layout!r}"
            )
        if str(query.sign_xor_mode) not in ("hash_msb_d2", "pair_msb_swap"):
            raise ValueError(
                "DecodeLayerQuery backend='bvt'/'bvt_ffn' requires "
                "sign_xor_mode in ('hash_msb_d2', 'pair_msb_swap'), "
                f"got {query.sign_xor_mode!r}"
            )
        eff_w1_xor = str(
            query.sign_xor_mode
            if query.w1_sign_xor_mode is None
            else query.w1_sign_xor_mode
        )
        eff_w2_xor = str(
            query.sign_xor_mode
            if query.w2_sign_xor_mode is None
            else query.w2_sign_xor_mode
        )
        if eff_w1_xor not in ("hash_msb_d2", "pair_msb_swap"):
            raise ValueError(
                "DecodeLayerQuery backend='bvt'/'bvt_ffn' requires "
                "w1_sign_xor_mode in ('hash_msb_d2', 'pair_msb_swap'), "
                f"got {eff_w1_xor!r}"
            )
        if eff_w2_xor not in ("hash_msb_d2", "pair_msb_swap"):
            raise ValueError(
                "DecodeLayerQuery backend='bvt'/'bvt_ffn' requires "
                "w2_sign_xor_mode in ('hash_msb_d2', 'pair_msb_swap'), "
                f"got {eff_w2_xor!r}"
            )
        if (query.allow_dual2_w1 or query.allow_dual2_hi_w1) and (
            eff_w1_xor != "pair_msb_swap"
        ):
            raise ValueError(
                "DecodeLayerQuery allow_dual2_w1=True requires "
                f"w1_sign_xor_mode='pair_msb_swap', got {eff_w1_xor!r}"
            )
        if (query.allow_dual2_w2 or query.allow_dual2_hi_w2) and (
            eff_w2_xor != "pair_msb_swap"
        ):
            raise ValueError(
                "DecodeLayerQuery allow_dual2_w2=True requires "
                f"w2_sign_xor_mode='pair_msb_swap', got {eff_w2_xor!r}"
            )
        if int(query.lut_entries) != 4096:
            raise ValueError(
                "DecodeLayerQuery backend='bvt'/'bvt_ffn' requires "
                f"lut_entries=4096, got {query.lut_entries!r}"
            )
        ks_tuple = tuple(int(x) for x in query.rate_k_step)
        if ks_tuple != (3, 4, 5, 6, 7, 8):
            raise ValueError(
                "DecodeLayerQuery backend='bvt'/'bvt_ffn' requires "
                f"rate_k_step=(3, 4, 5, 6, 7, 8), got {ks_tuple!r}"
            )
        sb_tuple = tuple(int(x) for x in query.rate_s_bits)
        if len(sb_tuple) != 6:
            raise ValueError(
                "DecodeLayerQuery backend='bvt'/'bvt_ffn' requires "
                f"6 rate_s_bits entries, got {list(sb_tuple)}"
            )
        for idx, (sb, ks) in enumerate(zip(sb_tuple, ks_tuple)):
            if not (1 <= sb <= 15):
                raise ValueError(f"rate_s_bits[{idx}]={sb} out of valid range [1, 15]")
            if sb + ks > 18:
                raise ValueError(
                    f"rate_s_bits[{idx}]={sb} + k_step={ks} = {sb + ks} "
                    "exceeds max L=18 window"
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
    query_schema_version=26,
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
