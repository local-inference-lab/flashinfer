"""Configuration and tuning contract for Gated DeltaProduct (GDP) decode."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import AutotuneEffort, capture_autotune_effort

BACKEND = "cutedsl"
KEY_HEAD_DIM = 128
VALUE_HEAD_DIM = 64
MAX_HOUSEHOLDER = 4
MAX_WIDTH = 8
BLOCK_V_CHOICES = (8, 16, 32, 64)
ROWS_PER_THREAD_CHOICES = (1, 2)
_KEY_LANES = 8
_SM121_BLOCK_V32_MIN_HOUSEHOLDER = 3
_SM121_BLOCK_V32_MIN_WIDTH = 6
_VALID_AUTOTUNE_EFFORTS = frozenset(e.value for e in AutotuneEffort)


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
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        if isinstance(self.autotune_effort, AutotuneEffort):
            object.__setattr__(self, "autotune_effort", self.autotune_effort.value)

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, kw_only=True)
class GdpDecodeConfig:
    backend: str = BACKEND
    block_v: int = 16
    rows_per_thread: int = 1
    use_pdl: bool = False

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "GdpDecodeConfig":
        expected = {"backend", "block_v", "rows_per_thread", "use_pdl"}
        if set(payload) != expected:
            raise ValueError(
                "GDP decode configs require exactly backend, block_v, rows_per_thread, and use_pdl"
            )
        backend = payload["backend"]
        if not isinstance(backend, str):
            raise TypeError("GDP decode backend must be a string")
        block_v = payload["block_v"]
        if type(block_v) is not int:
            raise TypeError("GDP decode block_v must be an integer")
        rows_per_thread = payload["rows_per_thread"]
        if type(rows_per_thread) is not int:
            raise TypeError("GDP decode rows_per_thread must be an integer")
        use_pdl = payload["use_pdl"]
        if type(use_pdl) is not bool:
            raise TypeError("GDP decode use_pdl must be boolean")
        return cls(
            backend=backend,
            block_v=block_v,
            rows_per_thread=rows_per_thread,
            use_pdl=use_pdl,
        )


def _device_identity(device: DeviceIdentity | None):
    return getattr(device, "identity", device)


def _device_sm_count(device: DeviceIdentity | None) -> int:
    ident = _device_identity(device)
    sm_count = getattr(ident, "sm_count", 0)
    return sm_count if type(sm_count) is int and sm_count > 0 else 0


def _supports_pdl(device: DeviceIdentity | None) -> bool:
    ident = _device_identity(device)
    return ident is None or ident.compute_capability[0] >= 9


def _tile_geometry_valid(block_v: int, rows_per_thread: int) -> bool:
    if block_v not in BLOCK_V_CHOICES or rows_per_thread not in ROWS_PER_THREAD_CHOICES:
        return False
    if block_v % rows_per_thread != 0:
        return False
    threads = (block_v // rows_per_thread) * _KEY_LANES
    return 64 <= threads <= 512 and threads % 32 == 0


def _default_config(
    query: GdpDecodeQuery,
    device: DeviceIdentity | None,
) -> GdpDecodeConfig:
    # V = 64 rows split across 64 // block_v CTAs per (request, head).
    # On SM90+, enable PDL by default so consecutive GDP launches overlap.
    # On SM121 (48 SMs), wide windows (max_width >= 6, or max_width >= 4 for
    # single-request wave-cliff shapes where block_v=16 exceeds sm_count while
    # block_v=32 fits in one wave) with H >= 3 promote to block_v=32 to halve
    # redundant Q/K normalization and gate work. On high-SM GPUs, tiny single-
    # request non-recovery decode (w=1) keeps block_v=8 for SM occupancy.
    use_pdl = _supports_pdl(device)
    ident = _device_identity(device)
    sm_count = _device_sm_count(device)
    if (
        ident is not None
        and ident.compute_capability == (12, 1)
        and query.num_householder >= _SM121_BLOCK_V32_MIN_HOUSEHOLDER
        and (
            query.max_width >= _SM121_BLOCK_V32_MIN_WIDTH
            or (
                query.max_seqs == 1
                and query.max_width >= 4
                and sm_count > 0
                and query.heads * (VALUE_HEAD_DIM // 16) > sm_count
                and query.heads * (VALUE_HEAD_DIM // 32) <= sm_count
            )
        )
    ):
        return GdpDecodeConfig(
            backend=BACKEND, block_v=32, rows_per_thread=1, use_pdl=use_pdl
        )
    if (
        sm_count >= 128
        and query.max_seqs == 1
        and query.max_width == 1
        and not query.recover_speculative_state
        and query.heads * (VALUE_HEAD_DIM // 8) <= sm_count + 16
    ):
        return GdpDecodeConfig(
            backend=BACKEND, block_v=8, rows_per_thread=1, use_pdl=use_pdl
        )
    return GdpDecodeConfig(
        backend=BACKEND, block_v=16, rows_per_thread=1, use_pdl=use_pdl
    )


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
    if (
        not isinstance(query.autotune_effort, str)
        or query.autotune_effort not in _VALID_AUTOTUNE_EFFORTS
    ):
        raise ValueError(
            f"GDP decode autotune_effort must be one of {sorted(_VALID_AUTOTUNE_EFFORTS)}, "
            f"got {query.autotune_effort!r}"
        )


def _validate_config(
    query: GdpDecodeQuery,
    config: GdpDecodeConfig,
    device: DeviceIdentity | None,
) -> None:
    del query
    if not isinstance(config, GdpDecodeConfig):
        raise TypeError("config must be GdpDecodeConfig")
    if config.backend != BACKEND:
        raise ValueError(f"unsupported GDP decode backend {config.backend!r}")
    if type(config.block_v) is not int or type(config.rows_per_thread) is not int:
        raise TypeError("GDP decode block_v and rows_per_thread must be integers")
    if type(config.use_pdl) is not bool:
        raise TypeError("GDP decode use_pdl must be boolean")
    if not _tile_geometry_valid(config.block_v, config.rows_per_thread):
        raise ValueError(
            f"invalid GDP decode geometry: block_v={config.block_v}, "
            f"rows_per_thread={config.rows_per_thread}"
        )
    if config.use_pdl and not _supports_pdl(device):
        raise ValueError("GDP decode PDL requires compute capability >= 9.0")


_KNOBS = (
    Knob(name="backend", values=(BACKEND,), binding=ParameterBinding.COMPILE),
    Knob(name="block_v", values=BLOCK_V_CHOICES, binding=ParameterBinding.COMPILE),
    Knob(
        name="rows_per_thread",
        values=ROWS_PER_THREAD_CHOICES,
        binding=ParameterBinding.COMPILE,
    ),
    Knob(name="use_pdl", values=(True, False), binding=ParameterBinding.COMPILE),
)


def _tuning_parameters(
    query: GdpDecodeQuery, device: DeviceIdentity | None
) -> ParameterSpace:
    _validate_query(query, device)
    effort = AutotuneEffort(query.autotune_effort)
    default = _default_config(query, device)
    pdl_values = (True, False) if _supports_pdl(device) else (False,)
    default_pairs = {
        (8, 1),
        (16, 1),
        (32, 1),
        (32, 2),
        (64, 2),
        (default.block_v, default.rows_per_thread),
    }
    default_pdl = default.use_pdl

    def _is_legal(assignment) -> bool:
        return _tile_geometry_valid(
            int(assignment["block_v"]), int(assignment["rows_per_thread"])
        )

    def _is_default_efficient(assignment) -> bool:
        return (
            bool(assignment["use_pdl"]) == default_pdl
            and (int(assignment["block_v"]), int(assignment["rows_per_thread"]))
            in default_pairs
        )

    return ParameterSpace.create(
        _KNOBS,
        values={
            "backend": (BACKEND,),
            "block_v": BLOCK_V_CHOICES,
            "rows_per_thread": ROWS_PER_THREAD_CHOICES,
            "use_pdl": pdl_values,
        },
        predicates=(_is_legal,),
        efficiency_predicates=(_is_default_efficient,),
        autotune_effort=effort,
    )


_KEY_FIELDS = frozenset(GdpDecodeQuery.__dataclass_fields__) - {"max_state_slots"}


def _encode_query(query: GdpDecodeQuery) -> dict[str, object]:
    return {
        name: value for name, value in query.to_dict().items() if name in _KEY_FIELDS
    }


TUNING = TuningContract(
    component_id="sequence.gdp_decode",
    query_schema_version=23,
    config_schema_version=23,
    query_fields=_KEY_FIELDS,
    config_fields=frozenset({"backend", "block_v", "rows_per_thread", "use_pdl"}),
    encode_query=_encode_query,
    encode_config=asdict,
    decode_config=GdpDecodeConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=_KNOBS,
    candidate_contract_version=2,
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
    "ROWS_PER_THREAD_CHOICES",
    "TUNING",
    "VALUE_HEAD_DIM",
]
