# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tuning contract and configuration space for standalone paged NVFP4 prefill."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import capture_autotune_effort

from .._shared._relative_constants import SMEM_LIMIT

HEAD_DIMS = ((128, 128),)
KV_FORMATS = ("nvfp4_4o6k",)
PAGE_SIZES = (128,)
SINK_LAYOUTS = ("head", "row")
STAGE_CHOICES = (2, 3, 4)
SMEM_HEADROOM_BYTES = 2048


@dataclass(frozen=True, kw_only=True)
class PagedNVFP4Query:
    """Geometry and feature contract for one paged NVFP4 prefill family."""

    kv_format: str
    num_q_heads: int
    num_kv_heads: int
    head_dim_qk: int
    head_dim_vo: int
    page_size: int
    max_batch: int
    max_q_per_req: int
    window_left: int
    causal: bool
    has_sinks: bool
    sink_layout: str = "head"
    has_factored_relative_bias: bool = False
    caller_owned_placeholders: bool = False
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    @property
    def group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def max_total_q(self) -> int:
        return self.max_batch * self.max_q_per_req


@dataclass(frozen=True, kw_only=True)
class PagedNVFP4Config:
    """Prefill stage ring knobs."""

    stage_rows: int = 32
    num_stages: int = 4

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "PagedNVFP4Config":
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"paged_nvfp4 config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _stage_bytes(query: PagedNVFP4Query, stage_rows: int, num_stages: int) -> int:
    # Swizzled E4M3 K + V stages (1 byte/elem each) dequantized once by producer warps.
    return num_stages * stage_rows * (query.head_dim_qk + query.head_dim_vo)


def validate_query(query: PagedNVFP4Query) -> None:
    if not isinstance(query, PagedNVFP4Query):
        raise TypeError("query must be PagedNVFP4Query")
    if query.kv_format not in KV_FORMATS:
        raise ValueError(
            f"kv_format must be one of {KV_FORMATS}, got {query.kv_format!r}"
        )
    if (query.head_dim_qk, query.head_dim_vo) not in HEAD_DIMS:
        raise ValueError(f"head dims must be one of {HEAD_DIMS}")
    if query.page_size not in PAGE_SIZES:
        raise ValueError(f"page_size must be one of {PAGE_SIZES}")
    if not query.causal:
        raise ValueError("paged_nvfp4 prefill currently supports causal=True only")
    if (
        query.num_kv_heads <= 0
        or query.num_q_heads <= 0
        or query.num_q_heads % query.num_kv_heads
    ):
        raise ValueError("num_q_heads must be a positive multiple of num_kv_heads")
    if query.max_batch <= 0 or query.max_q_per_req <= 0:
        raise ValueError("max_batch and max_q_per_req must be positive")
    if query.window_left < -1:
        raise ValueError("window_left must be -1 or nonnegative")
    if query.sink_layout not in SINK_LAYOUTS:
        raise ValueError(f"sink_layout must be one of {SINK_LAYOUTS}")
    if query.sink_layout == "row" and not query.has_sinks:
        raise ValueError("sink_layout='row' requires has_sinks=True")


def default_config(query: PagedNVFP4Query, device=None) -> PagedNVFP4Config:
    del device
    stages = 4
    while (
        stages > 2
        and _stage_bytes(query, 32, stages) + SMEM_HEADROOM_BYTES > SMEM_LIMIT
    ):
        stages -= 1
    return PagedNVFP4Config(stage_rows=32, num_stages=stages)


def validate_config(
    query: PagedNVFP4Query, config: PagedNVFP4Config, device=None
) -> None:
    del device
    if not isinstance(config, PagedNVFP4Config):
        raise TypeError("config must be PagedNVFP4Config")
    if config.stage_rows != 32:
        raise ValueError("paged_nvfp4 prefill requires stage_rows == 32")
    if (
        config.num_stages not in STAGE_CHOICES
        or _stage_bytes(query, config.stage_rows, config.num_stages)
        + SMEM_HEADROOM_BYTES
        > SMEM_LIMIT
    ):
        raise ValueError("stage ring exceeds shared memory limit")


def _validate_query(query, device):
    del device
    validate_query(query)


def _parameters(query: PagedNVFP4Query, device):
    default_stages = default_config(query, device).num_stages
    return ParameterSpace.create(
        TUNING.knobs,
        values={"num_stages": STAGE_CHOICES},
        predicates=(
            lambda p: _stage_bytes(query, 32, p["num_stages"]) + SMEM_HEADROOM_BYTES
            <= SMEM_LIMIT,
        ),
        efficiency_predicates=(lambda p: p["num_stages"] == default_stages,),
        autotune_effort=query.autotune_effort,
    )


def _materialize(query: PagedNVFP4Query, device, choice):
    base = default_config(query, device)
    return PagedNVFP4Config(**{**base.to_dict(), **dict(choice)})


TUNING = TuningContract(
    component_id="attention.paged_nvfp4",
    query_schema_version=3,
    config_schema_version=2,
    query_fields=frozenset(f.name for f in fields(PagedNVFP4Query)),
    config_fields=frozenset(f.name for f in fields(PagedNVFP4Config)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: PagedNVFP4Config(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(Knob(name="num_stages", values=None, binding=ParameterBinding.COMPILE),),
    candidate_contract_version=2,
    parameters=_parameters,
    materialize=_materialize,
)
