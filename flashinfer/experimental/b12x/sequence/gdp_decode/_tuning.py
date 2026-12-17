"""Configuration and tuning contract for Gated DeltaProduct (GDP) decode."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    TuningContract,
)

BACKEND = "cutedsl"
KEY_HEAD_DIM = 128
VALUE_HEAD_DIM = 64
MAX_HOUSEHOLDER = 4
MAX_WIDTH = 8
BLOCK_V_CHOICES = (8, 16, 32)


@dataclass(frozen=True, kw_only=True)
class GdpDecodeQuery:
    heads: int
    num_householder: int
    max_seqs: int
    max_tokens: int
    max_width: int
    max_state_slots: int = 1
    qk_l2norm: bool = True
    fused_gate: bool = True
    recover_speculative_state: bool = False
    null_state_index: int | None = None
    a_dtype: str = "bfloat16"
    b_dtype: str = "bfloat16"
    a_log_dtype: str = "float32"
    dt_bias_dtype: str = "float32"
    state_indices_dtype: str = "int32"

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, kw_only=True)
class GdpDecodeConfig:
    backend: str = BACKEND
    block_v: int = 16

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "GdpDecodeConfig":
        expected = {"backend", "block_v"}
        if set(payload) != expected:
            raise ValueError("GDP decode configs require exactly backend and block_v")
        backend = payload["backend"]
        if not isinstance(backend, str):
            raise TypeError("GDP decode backend must be a string")
        block_v = payload["block_v"]
        if isinstance(block_v, bool) or not isinstance(block_v, int):
            raise TypeError("GDP decode block_v must be an integer")
        return cls(backend=backend, block_v=block_v)


def _default_config(
    query: GdpDecodeQuery,
    device: DeviceIdentity | None,
) -> GdpDecodeConfig:
    # V = 64 rows split into 4 CTAs/head at block_v=16 (4 warps/CTA, matching
    # 1 + H = 4 parallel Q/K normalizations for H = 3). For tiny single-request
    # grids where 8 CTAs/head still fits inside a single wave, block_v=8 doubles
    # SM occupancy.
    sm_count = getattr(device, "sm_count", 0) or 0
    if (
        sm_count >= 128
        and query.max_seqs == 1
        and query.max_width == 1
        and not query.recover_speculative_state
        and query.heads * (VALUE_HEAD_DIM // 8) <= sm_count + 16
    ):
        return GdpDecodeConfig(backend=BACKEND, block_v=8)
    return GdpDecodeConfig(backend=BACKEND, block_v=16)


def _validate_query(query: GdpDecodeQuery, _device: DeviceIdentity | None) -> None:
    if not isinstance(query, GdpDecodeQuery):
        raise TypeError("query must be GdpDecodeQuery")
    for name in (
        "heads",
        "num_householder",
        "max_seqs",
        "max_tokens",
        "max_width",
        "max_state_slots",
    ):
        value = getattr(query, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"GDP decode {name} must be a positive integer")
    if query.num_householder > MAX_HOUSEHOLDER:
        raise ValueError(
            f"GDP decode supports num_householder in 1..{MAX_HOUSEHOLDER}, got {query.num_householder}"
        )
    if query.max_width > MAX_WIDTH:
        raise ValueError(
            f"GDP decode supports max_width in 1..{MAX_WIDTH}, got {query.max_width}"
        )
    if query.max_tokens > query.max_seqs * query.max_width:
        raise ValueError(
            f"GDP decode max_tokens ({query.max_tokens}) exceeds max_seqs * max_width "
            f"({query.max_seqs} * {query.max_width})"
        )
    max_tiles_v = VALUE_HEAD_DIM // min(BLOCK_V_CHOICES)
    if query.max_seqs * query.heads * max_tiles_v > (1 << 31) - 1:
        raise ValueError(
            f"GDP decode grid size exceeds CUDA gridDim.x limit: "
            f"max_seqs={query.max_seqs}, heads={query.heads}"
        )
    for flag in ("qk_l2norm", "fused_gate", "recover_speculative_state"):
        if type(getattr(query, flag)) is not bool:
            raise TypeError(f"GDP decode {flag} must be boolean")
    if query.fused_gate:
        for name in ("a_dtype", "b_dtype", "a_log_dtype", "dt_bias_dtype"):
            if getattr(query, name) not in ("bfloat16", "float32"):
                raise ValueError(
                    f"GDP decode {name} must be bfloat16 or float32, got {getattr(query, name)!r}"
                )
    else:
        for name in ("a_dtype", "b_dtype"):
            if getattr(query, name) != "float32":
                raise ValueError(
                    f"GDP decode with fused_gate=False requires float32 {name}, got {getattr(query, name)!r}"
                )
    if query.state_indices_dtype not in ("int32", "int64"):
        raise ValueError(
            f"GDP decode state_indices_dtype must be int32 or int64, got {query.state_indices_dtype!r}"
        )
    if query.null_state_index is not None and (
        type(query.null_state_index) is not int
        or not -(1 << 63) <= query.null_state_index < (1 << 63)
    ):
        raise ValueError("GDP decode null_state_index must fit signed int64")


def _validate_config(
    query: GdpDecodeQuery,
    config: GdpDecodeConfig,
    _device: DeviceIdentity | None,
) -> None:
    del query
    if not isinstance(config, GdpDecodeConfig):
        raise TypeError("config must be GdpDecodeConfig")
    if config.backend != BACKEND:
        raise ValueError(f"unsupported GDP decode backend {config.backend!r}")
    if config.block_v not in BLOCK_V_CHOICES:
        raise ValueError(
            f"GDP decode block_v must be one of {BLOCK_V_CHOICES}, got {config.block_v}"
        )


def _tuning_parameters(query: GdpDecodeQuery, device: DeviceIdentity | None):
    del query, device
    return {"backend": (BACKEND,), "block_v": BLOCK_V_CHOICES}


_KEY_FIELDS = frozenset(GdpDecodeQuery.__dataclass_fields__) - {"max_state_slots"}


def _encode_query(query: GdpDecodeQuery) -> dict[str, object]:
    return {
        name: value for name, value in query.to_dict().items() if name in _KEY_FIELDS
    }


TUNING = TuningContract(
    component_id="sequence.gdp_decode",
    query_schema_version=22,
    config_schema_version=22,
    query_fields=_KEY_FIELDS,
    config_fields=frozenset({"backend", "block_v"}),
    encode_query=_encode_query,
    encode_config=asdict,
    decode_config=GdpDecodeConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="backend", values=(BACKEND,), binding=ParameterBinding.COMPILE),
        Knob(name="block_v", values=BLOCK_V_CHOICES, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=1,
    parameters=_tuning_parameters,
)

__all__ = [
    "BACKEND",
    "BLOCK_V_CHOICES",
    "GdpDecodeConfig",
    "GdpDecodeQuery",
    "KEY_HEAD_DIM",
    "MAX_HOUSEHOLDER",
    "MAX_WIDTH",
    "TUNING",
    "VALUE_HEAD_DIM",
]
