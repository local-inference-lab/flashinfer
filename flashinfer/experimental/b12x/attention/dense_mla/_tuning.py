"""Configuration contract for dense MLA planning."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from b12x.preparation._efficiency import (
    capture_autotune_effort,
    powers_of_two,
)
from typing import Mapping

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)

from .planner import Budget, choose_num_splits


@dataclass(frozen=True, kw_only=True)
class DenseMlaQuery:
    mode: str
    q_dtype: str
    kv_dtype: str
    num_q_heads: int
    qk_head_dim: int
    v_head_dim: int
    page_size: int
    query_rows: int
    max_batch: int
    cache_tokens: int
    physical_record_width: int
    window_size: int | None
    use_cuda_graph: bool
    max_page_table_width: int
    num_cache_pages: int
    abi: FrozenMapping
    causal: bool = True
    partial_dtype: str = "bfloat16"
    max_splits: int | None = None
    max_partial_rows: int | None = None
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "q_dtype": self.q_dtype,
            "kv_dtype": self.kv_dtype,
            "num_q_heads": self.num_q_heads,
            "qk_head_dim": self.qk_head_dim,
            "v_head_dim": self.v_head_dim,
            "page_size": self.page_size,
            "query_rows": self.query_rows,
            "max_batch": self.max_batch,
            "cache_tokens": self.cache_tokens,
            "physical_record_width": self.physical_record_width,
            "window_size": self.window_size,
            "causal": self.causal,
            "use_cuda_graph": self.use_cuda_graph,
            "max_page_table_width": self.max_page_table_width,
            "num_cache_pages": self.num_cache_pages,
            "abi": self.abi.to_dict(),
            "partial_dtype": self.partial_dtype,
            "max_splits": self.max_splits,
            "max_partial_rows": self.max_partial_rows,
            "autotune_effort": self.autotune_effort,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "DenseMlaQuery":
        if set(payload) != set(cls.__dataclass_fields__):
            raise ValueError("dense MLA queries require complete capacity metadata")
        values = dict(payload)
        values["abi"] = FrozenMapping(values["abi"])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class DenseMlaConfig:
    max_splits: int

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "DenseMlaConfig":
        if set(payload) != {"max_splits"}:
            raise ValueError("dense MLA configs require exactly max_splits")
        value = payload["max_splits"]
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("dense MLA max_splits must be an integer")
        return cls(max_splits=value)


def _query_tile(query: DenseMlaQuery) -> int:
    if query.mode == "decode" or query.max_batch != 1 or query.window_size is not None:
        return 1
    if query.kv_dtype == "float8_e4m3fn" and query.query_rows >= 3:
        return 4
    return 2


_SM121_L2_OVERFLOW_BYTES = 20 * 1024 * 1024
_SM121_L2_SPLIT_BYTES = 12 * 1024 * 1024
_SM121_L2_SCRATCH_CAP_BYTES = 128 * 1024 * 1024
_SM121_MAX_L2_SPLITS = 24


def _sm121_l2_min_splits(
    query: DenseMlaQuery,
    *,
    max_attended_tokens: int,
    device: DeviceIdentity | None,
) -> int:
    """Keep each split-K wave resident in SM121 L2 across batched head tiles.

    The dense MLA forward grid launches `(query_tiles, head_tiles, splits)`, so
    all head tiles of a split iterate over the union of active requests' KV
    slices before advancing to the next split. On 48-SM GB10 (24 MiB L2), when
    batched decode/verify active KV exceeds ~20 MiB and `choose_num_splits`
    falls back to 1-3 splits, every head tile re-reads evicted KV from LPDDR5x.
    Targeting <= 12 MiB of KV per split restores L2 reuse across head tiles
    while bounding default partial-output scratch and honoring caller budgets.
    """
    if (
        getattr(device, "compute_capability", None) != (12, 1)
        or device.sm_count <= 0
        or query.mode == "extend"
        or query.max_batch < 2
    ):
        return 1
    kv_elem_bytes = 1 if query.kv_dtype == "float8_e4m3fn" else 2
    effective_kv_tokens = min(
        query.max_batch * max_attended_tokens,
        query.num_cache_pages * query.page_size,
    )
    active_kv_bytes = (
        effective_kv_tokens * query.physical_record_width * kv_elem_bytes
    )
    if active_kv_bytes <= _SM121_L2_OVERFLOW_BYTES:
        return 1
    l2_splits = (
        active_kv_bytes + _SM121_L2_SPLIT_BYTES - 1
    ) // _SM121_L2_SPLIT_BYTES
    partial_elem_bytes = 4 if query.partial_dtype == "float32" else 2
    bytes_per_split = max(
        1,
        query.query_rows
        * query.num_q_heads
        * (query.v_head_dim + 1)
        * partial_elem_bytes,
    )
    scratch_limited = max(1, _SM121_L2_SCRATCH_CAP_BYTES // bytes_per_split)
    max_attended_chunks = max(1, (max_attended_tokens + 63) // 64)
    return min(
        l2_splits,
        _SM121_MAX_L2_SPLITS,
        scratch_limited,
        max_attended_chunks,
        _split_capacity(query),
    )


def _default_config(
    query: DenseMlaQuery,
    device: DeviceIdentity | None,
) -> DenseMlaConfig:
    max_attended_tokens = query.cache_tokens
    if query.window_size is not None:
        max_attended_tokens = min(
            query.cache_tokens,
            query.window_size
            + query.page_size
            - 1
            + (0 if query.causal else query.query_rows),
        )
    splits = choose_num_splits(
        max_cache_tokens=max_attended_tokens,
        max_total_q=query.query_rows,
        num_q_heads=query.num_q_heads,
        query_tile=_query_tile(query),
        sm_count=1 if device is None else device.sm_count,
        budget=Budget(
            max_splits=query.max_splits, max_partial_rows=query.max_partial_rows
        ),
    )
    splits = max(
        splits,
        _sm121_l2_min_splits(
            query,
            max_attended_tokens=max_attended_tokens,
            device=device,
        ),
    )
    return DenseMlaConfig(max_splits=splits)


def _validate_query(query: DenseMlaQuery, _device: DeviceIdentity | None) -> None:
    if not isinstance(query, DenseMlaQuery):
        raise TypeError("query must be DenseMlaQuery")
    Budget(max_splits=query.max_splits, max_partial_rows=query.max_partial_rows)


def _split_capacity(query: DenseMlaQuery) -> int:
    capacity = max(1, (query.cache_tokens + 63) // 64)
    if query.max_splits is not None:
        capacity = min(capacity, int(query.max_splits))
    if query.max_partial_rows is not None:
        # One split writes the final output directly, without partial rows.
        capacity = min(
            capacity, max(1, int(query.max_partial_rows) // max(1, query.query_rows))
        )
    return capacity


def _validate_config(
    query: DenseMlaQuery,
    config: DenseMlaConfig,
    _device: DeviceIdentity | None,
) -> None:
    if not isinstance(config, DenseMlaConfig):
        raise TypeError("config must be DenseMlaConfig")
    if config.max_splits <= 0:
        raise ValueError("dense MLA max_splits must be positive")
    max_chunks = max(1, (query.cache_tokens + 63) // 64)
    if config.max_splits > max_chunks:
        raise ValueError("dense MLA max_splits cannot exceed the cache chunk count")
    if config.max_splits > _split_capacity(query):
        raise ValueError("dense MLA max_splits exceeds the caller scratch budget")


def _tuning_parameters(query: DenseMlaQuery, device: DeviceIdentity | None):
    capacity = _split_capacity(query)
    splits = set(powers_of_two(capacity))
    divisor = 1
    while divisor <= capacity:
        quotient = (capacity + divisor - 1) // divisor
        splits.add(quotient)
        if quotient == 1:
            break
        divisor = (capacity - 1) // (quotient - 1) + 1
    splits.add(_default_config(query, device).max_splits)
    return ParameterSpace.create(
        TUNING.knobs,
        values={"max_splits": range(1, capacity + 1)},
        autotune_effort=query.autotune_effort,
        efficiency_predicates=(lambda p: p["max_splits"] in splits,),
    )


TUNING = TuningContract(
    component_id="attention.mla",
    query_schema_version=24,
    config_schema_version=23,
    query_fields=frozenset(
        {
            "mode",
            "q_dtype",
            "kv_dtype",
            "num_q_heads",
            "qk_head_dim",
            "v_head_dim",
            "page_size",
            "query_rows",
            "max_batch",
            "cache_tokens",
            "physical_record_width",
            "window_size",
            "causal",
            "use_cuda_graph",
            "max_page_table_width",
            "num_cache_pages",
            "abi",
            "partial_dtype",
            "max_splits",
            "max_partial_rows",
            "autotune_effort",
        }
    ),
    config_fields=frozenset({"max_splits"}),
    encode_query=DenseMlaQuery.to_dict,
    encode_config=asdict,
    decode_config=DenseMlaConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(Knob(name="max_splits", values=None, binding=ParameterBinding.COMPILE),),
    candidate_contract_version=5,
    parameters=_tuning_parameters,
)


__all__ = ["DenseMlaConfig", "DenseMlaQuery", "TUNING"]
