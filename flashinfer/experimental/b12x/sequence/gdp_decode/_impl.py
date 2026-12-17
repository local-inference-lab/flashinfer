"""Capacity planning, binding, and dispatch for Gated DeltaProduct (GDP) decode."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from b12x._lib.scratch import ScratchBufferSpec, scratch_buffer_spec, scratch_tensor
from b12x.preparation import Plan
from b12x.preparation.types import require_prepared

from .._shared.tensors import (
    canonical_device,
    overlaps,
    positive,
    require_paged_recurrent_state,
    require_row_contiguous,
    require_tensor,
)
from ._ops import (
    gdp_decode_commit_out,
    gdp_decode_multi_layer_commit_out,
    gdp_decode_out,
    gdp_verify_out,
)
from ._tuning import (
    BLOCK_V_CHOICES,
    GdpDecodeConfig,
    KEY_HEAD_DIM,
    MAX_HOUSEHOLDER,
    MAX_WIDTH,
    VALUE_HEAD_DIM,
)

_CUDA_MAX_GRID_X = (1 << 31) - 1
_MAX_TILES_V = VALUE_HEAD_DIM // min(BLOCK_V_CHOICES)


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static geometry, precision, and planned capacity of GDP decode."""

    device: torch.device | str
    max_tokens: int
    max_seqs: int
    max_state_slots: int
    heads: int
    num_householder: int = 3
    key_head_dim: int = KEY_HEAD_DIM
    value_head_dim: int = VALUE_HEAD_DIM
    max_width: int = 1
    model_dtype: torch.dtype = torch.bfloat16
    state_dtype: torch.dtype = torch.float32
    qk_l2norm: bool = True
    fused_gate: bool = True
    null_state_index: int | None = None
    recover_speculative_state: bool = False

    def __post_init__(self) -> None:
        device = canonical_device(self.device)
        if device.type != "cuda":
            raise ValueError(f"GDP decode requires a CUDA device, got {device}")
        object.__setattr__(self, "device", device)
        for name in (
            "max_tokens",
            "max_seqs",
            "max_state_slots",
            "heads",
            "num_householder",
            "max_width",
        ):
            object.__setattr__(self, name, positive(name, getattr(self, name)))
        if self.num_householder > MAX_HOUSEHOLDER:
            raise ValueError(
                f"GDP decode supports num_householder in 1..{MAX_HOUSEHOLDER}, got {self.num_householder}"
            )
        if self.max_width > MAX_WIDTH:
            raise ValueError(
                f"GDP decode supports max_width in 1..{MAX_WIDTH}, got {self.max_width}"
            )
        if self.max_tokens > self.max_seqs * self.max_width:
            raise ValueError(
                f"max_tokens ({self.max_tokens}) must not exceed max_seqs * max_width "
                f"({self.max_seqs} * {self.max_width})"
            )
        if self.max_seqs * self.heads * _MAX_TILES_V > _CUDA_MAX_GRID_X:
            raise ValueError(
                f"GDP decode grid size exceeds CUDA gridDim.x limit ({_CUDA_MAX_GRID_X}): "
                f"max_seqs={self.max_seqs}, heads={self.heads}"
            )
        if (
            int(self.key_head_dim) != KEY_HEAD_DIM
            or int(self.value_head_dim) != VALUE_HEAD_DIM
        ):
            raise ValueError(
                f"GDP decode requires key_head_dim={KEY_HEAD_DIM} and "
                f"value_head_dim={VALUE_HEAD_DIM}, got {self.key_head_dim}/{self.value_head_dim}"
            )
        object.__setattr__(self, "key_head_dim", KEY_HEAD_DIM)
        object.__setattr__(self, "value_head_dim", VALUE_HEAD_DIM)
        if self.model_dtype != torch.bfloat16:
            raise TypeError(
                f"model_dtype must be torch.bfloat16, got {self.model_dtype}"
            )
        if self.state_dtype != torch.float32:
            raise TypeError(
                f"state_dtype must be torch.float32, got {self.state_dtype}"
            )
        object.__setattr__(self, "qk_l2norm", bool(self.qk_l2norm))
        object.__setattr__(self, "fused_gate", bool(self.fused_gate))
        object.__setattr__(
            self, "recover_speculative_state", bool(self.recover_speculative_state)
        )
        if self.null_state_index is not None:
            if isinstance(self.null_state_index, bool):
                raise TypeError("null_state_index must be an integer or None")
            null = int(self.null_state_index)
            if not -(1 << 63) <= null < (1 << 63):
                raise ValueError("null_state_index must fit signed int64")
            object.__setattr__(self, "null_state_index", null)


@dataclass(frozen=True)
class _Layout:
    """Immutable GDP decode geometry and caller-owned scratch contract."""

    caps: Caps
    config: GdpDecodeConfig
    _scratch_specs: tuple[ScratchBufferSpec, ...]

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return self._scratch_specs

    def shapes_and_dtypes(self) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        return tuple((spec.shape, spec.dtype) for spec in self._scratch_specs)

    def output_shape(self, tokens: int | None = None) -> tuple[int, int, int]:
        live_tokens = self.caps.max_tokens if tokens is None else int(tokens)
        if live_tokens < 0 or live_tokens > self.caps.max_tokens:
            raise ValueError(
                f"tokens={live_tokens} exceeds capacity {self.caps.max_tokens}"
            )
        return (live_tokens, self.caps.heads, VALUE_HEAD_DIM)


def _scratch_layout(caps: Caps, *, config: GdpDecodeConfig) -> _Layout:
    spec = scratch_buffer_spec("gdp_decode", nbytes=0, device=caps.device)
    return _Layout(caps=caps, config=config, _scratch_specs=(spec,))


@dataclass(frozen=True)
class Binding:
    """Caller-owned GDP decode or speculative-verify tensors."""

    _state: _Layout
    scratch: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    A_log: torch.Tensor | None
    dt_bias: torch.Tensor | None
    recurrent_state: torch.Tensor
    query_start_loc: torch.Tensor
    state_indices: torch.Tensor
    final_state_indices: torch.Tensor
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor
    output: torch.Tensor
    delta_cache: torch.Tensor | None = None
    k_cache: torch.Tensor | None = None
    decay_cache: torch.Tensor | None = None
    plan: Plan | None = None


@dataclass(frozen=True)
class CommitBinding:
    """Caller-owned tensors for single-layer accepted-prefix GDP state commit."""

    _state: _Layout
    plan: Plan
    scratch: torch.Tensor
    recurrent_state: torch.Tensor
    delta_cache: torch.Tensor
    k_cache: torch.Tensor
    decay_cache: torch.Tensor
    source_state_indices: torch.Tensor
    final_state_indices: torch.Tensor
    accepted_lens: torch.Tensor
    num_seqs: torch.Tensor
    boundary_state_indices: torch.Tensor | None
    boundary_lens: torch.Tensor | None
    batch: int


@dataclass(frozen=True)
class MultiLayerCommitBinding:
    """Caller-owned address tables and stacked records for multi-layer GDP commit."""

    _state: _Layout
    plan: Plan
    scratch: torch.Tensor
    state_base_addrs: torch.Tensor
    state_slot_strides: torch.Tensor
    delta_cache: torch.Tensor
    k_cache: torch.Tensor
    decay_cache: torch.Tensor
    source_state_indices: torch.Tensor
    final_state_indices: torch.Tensor
    accepted_lens: torch.Tensor
    num_seqs: torch.Tensor
    boundary_state_indices: torch.Tensor | None
    boundary_lens: torch.Tensor | None
    batch: int
    layers: int


def _require_1d_indices(
    name: str,
    tensor: torch.Tensor,
    *,
    length: int,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
) -> None:
    require_tensor(
        name,
        tensor,
        shape=(length,),
        device=device,
        dtypes=dtypes,
        contiguous=False,
    )
    if tensor.stride(0) <= 0:
        raise ValueError(f"{name} must have positive stride, got {tensor.stride(0)}")


def _require_record_caches(
    caps: Caps,
    *,
    seq_capacity: int,
    delta_cache: torch.Tensor | None,
    k_cache: torch.Tensor | None,
    decay_cache: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if delta_cache is None or k_cache is None or decay_cache is None:
        raise ValueError(
            "GDP speculative recovery requires delta_cache, k_cache, and decay_cache"
        )
    if delta_cache.ndim != 5:
        raise ValueError(
            f"delta_cache must be 5D [rows, heads, max_width, H, 64], got {tuple(delta_cache.shape)}"
        )
    rows = positive("record rows", delta_cache.shape[0])
    if rows < seq_capacity:
        raise ValueError(
            f"record rows ({rows}) must be at least bound seq_capacity ({seq_capacity})"
        )
    require_row_contiguous(
        "delta_cache",
        delta_cache,
        shape=(rows, caps.heads, caps.max_width, caps.num_householder, VALUE_HEAD_DIM),
        device=caps.device,
        dtypes=(torch.float32,),
    )
    require_row_contiguous(
        "k_cache",
        k_cache,
        shape=(rows, caps.heads, caps.max_width, caps.num_householder, KEY_HEAD_DIM),
        device=caps.device,
        dtypes=(torch.float32,),
    )
    require_row_contiguous(
        "decay_cache",
        decay_cache,
        shape=(rows, caps.heads, caps.max_width),
        device=caps.device,
        dtypes=(torch.float32,),
    )
    return delta_cache, k_cache, decay_cache


def _bind(
    layout: _Layout,
    *,
    _plan: Plan | None = None,
    scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    final_state_indices: torch.Tensor | None = None,
    delta_cache: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    decay_cache: torch.Tensor | None = None,
) -> Binding:
    if not isinstance(layout, _Layout):
        raise TypeError("GDP decode binding requires its materialized layout")
    caps = layout.caps
    device = caps.device
    h_count = caps.num_householder
    scratch_storage = scratch_tensor(
        scratch, layout.scratch_specs(), owner="GDP decode"
    )

    if q.ndim != 3:
        raise ValueError(f"q must be 3D [T, heads, 128], got {tuple(q.shape)}")
    token_capacity = positive("q token capacity", q.shape[0])
    if token_capacity > caps.max_tokens:
        raise ValueError(
            f"q token capacity ({token_capacity}) exceeds planned max_tokens ({caps.max_tokens})"
        )
    if state_indices.ndim != 1:
        raise ValueError(
            f"state_indices must be 1D [S], got {tuple(state_indices.shape)}"
        )
    seq_capacity = positive("state_indices sequence capacity", state_indices.shape[0])
    if seq_capacity > caps.max_seqs:
        raise ValueError(
            f"state_indices capacity ({seq_capacity}) exceeds planned max_seqs ({caps.max_seqs})"
        )
    if token_capacity > seq_capacity * caps.max_width:
        raise ValueError(
            f"token capacity ({token_capacity}) exceeds seq_capacity * max_width "
            f"({seq_capacity} * {caps.max_width})"
        )

    require_row_contiguous(
        "q",
        q,
        shape=(token_capacity, caps.heads, KEY_HEAD_DIM),
        device=device,
        dtypes=(torch.bfloat16,),
    )
    require_row_contiguous(
        "k",
        k,
        shape=(token_capacity, caps.heads, h_count, KEY_HEAD_DIM),
        device=device,
        dtypes=(torch.bfloat16,),
    )
    require_row_contiguous(
        "v",
        v,
        shape=(token_capacity, caps.heads, h_count, VALUE_HEAD_DIM),
        device=device,
        dtypes=(torch.bfloat16,),
    )
    if caps.fused_gate:
        require_row_contiguous(
            "a",
            a,
            shape=(token_capacity, caps.heads),
            device=device,
            dtypes=(torch.bfloat16, torch.float32),
        )
        require_row_contiguous(
            "b",
            b,
            shape=(token_capacity, caps.heads, h_count),
            device=device,
            dtypes=(torch.bfloat16, torch.float32),
        )
        if A_log is None or dt_bias is None:
            raise ValueError("fused_gate=True requires A_log and dt_bias")
        for name, tensor in (("A_log", A_log), ("dt_bias", dt_bias)):
            require_tensor(
                name,
                tensor,
                shape=(caps.heads,),
                device=device,
                dtypes=(torch.bfloat16, torch.float32),
            )
    else:
        require_row_contiguous(
            "a",
            a,
            shape=(token_capacity, caps.heads),
            device=device,
            dtypes=(torch.float32,),
        )
        require_row_contiguous(
            "b",
            b,
            shape=(token_capacity, caps.heads, h_count),
            device=device,
            dtypes=(torch.float32,),
        )

    require_paged_recurrent_state(
        recurrent_state,
        shape=(caps.max_state_slots, caps.heads, VALUE_HEAD_DIM, KEY_HEAD_DIM),
        device=device,
        dtype=torch.float32,
    )
    require_tensor(
        "query_start_loc",
        query_start_loc,
        shape=(seq_capacity + 1,),
        device=device,
        dtypes=(torch.int32,),
    )
    _require_1d_indices(
        "state_indices",
        state_indices,
        length=seq_capacity,
        device=device,
        dtypes=(torch.int32, torch.int64),
    )
    if final_state_indices is None:
        final_state_indices = state_indices
    else:
        _require_1d_indices(
            "final_state_indices",
            final_state_indices,
            length=seq_capacity,
            device=device,
            dtypes=(state_indices.dtype,),
        )
    for name, tensor in (("num_seqs", num_seqs), ("num_tokens", num_tokens)):
        require_tensor(name, tensor, shape=(1,), device=device, dtypes=(torch.int32,))
    require_row_contiguous(
        "output",
        output,
        shape=(token_capacity, caps.heads, VALUE_HEAD_DIM),
        device=device,
        dtypes=(torch.bfloat16,),
    )

    mutable: list[tuple[str, torch.Tensor]] = [("output", output)]
    read_only: list[tuple[str, torch.Tensor]] = [
        ("q", q),
        ("k", k),
        ("v", v),
        ("a", a),
        ("b", b),
        ("query_start_loc", query_start_loc),
        ("state_indices", state_indices),
        ("final_state_indices", final_state_indices),
        ("num_seqs", num_seqs),
        ("num_tokens", num_tokens),
    ]
    if A_log is not None:
        read_only.append(("A_log", A_log))
    if dt_bias is not None:
        read_only.append(("dt_bias", dt_bias))

    if caps.recover_speculative_state:
        delta_cache, k_cache, decay_cache = _require_record_caches(
            caps,
            seq_capacity=seq_capacity,
            delta_cache=delta_cache,
            k_cache=k_cache,
            decay_cache=decay_cache,
        )
        read_only.append(("recurrent_state", recurrent_state))
        mutable.extend(
            (
                ("delta_cache", delta_cache),
                ("k_cache", k_cache),
                ("decay_cache", decay_cache),
            )
        )
    else:
        if any(x is not None for x in (delta_cache, k_cache, decay_cache)):
            raise ValueError(
                "record caches require Caps.recover_speculative_state=True"
            )
        mutable.append(("recurrent_state", recurrent_state))

    for i, (left_name, left) in enumerate(mutable):
        for right_name, right in mutable[i + 1 :]:
            if overlaps(left, right):
                raise ValueError(
                    f"mutable buffers {left_name} and {right_name} must not overlap"
                )
        for right_name, right in read_only:
            if overlaps(left, right):
                raise ValueError(
                    f"mutable buffer {left_name} must not overlap read-only tensor {right_name}"
                )

    return Binding(
        _state=layout,
        plan=_plan,
        scratch=scratch_storage,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        final_state_indices=final_state_indices,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
        delta_cache=delta_cache,
        k_cache=k_cache,
        decay_cache=decay_cache,
    )


def _bind_commit(
    layout: _Layout,
    *,
    _plan: Plan,
    scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    recurrent_state: torch.Tensor,
    delta_cache: torch.Tensor,
    k_cache: torch.Tensor,
    decay_cache: torch.Tensor,
    source_state_indices: torch.Tensor,
    accepted_lens: torch.Tensor,
    num_seqs: torch.Tensor,
    final_state_indices: torch.Tensor | None = None,
    boundary_state_indices: torch.Tensor | None = None,
    boundary_lens: torch.Tensor | None = None,
    index_dtype: torch.dtype,
) -> CommitBinding:
    caps = layout.caps
    if not caps.recover_speculative_state:
        raise ValueError("GDP commit requires Caps.recover_speculative_state=True")
    device = caps.device
    scratch_storage = scratch_tensor(
        scratch, layout.scratch_specs(), owner="GDP commit"
    )
    if source_state_indices.ndim != 1:
        raise ValueError("source_state_indices must be 1D")
    batch = positive("batch", source_state_indices.shape[0])
    if batch > caps.max_seqs:
        raise ValueError(f"batch ({batch}) exceeds planned max_seqs ({caps.max_seqs})")
    _require_1d_indices(
        "source_state_indices",
        source_state_indices,
        length=batch,
        device=device,
        dtypes=(index_dtype,),
    )
    if final_state_indices is None:
        final_state_indices = source_state_indices
    else:
        _require_1d_indices(
            "final_state_indices",
            final_state_indices,
            length=batch,
            device=device,
            dtypes=(index_dtype,),
        )
    require_tensor(
        "accepted_lens",
        accepted_lens,
        shape=(batch,),
        device=device,
        dtypes=(torch.int32,),
    )
    require_tensor(
        "num_seqs", num_seqs, shape=(1,), device=device, dtypes=(torch.int32,)
    )
    if (boundary_state_indices is None) != (boundary_lens is None):
        raise ValueError(
            "boundary_state_indices and boundary_lens must be provided together"
        )
    if boundary_state_indices is not None and boundary_lens is not None:
        _require_1d_indices(
            "boundary_state_indices",
            boundary_state_indices,
            length=batch,
            device=device,
            dtypes=(index_dtype,),
        )
        require_tensor(
            "boundary_lens",
            boundary_lens,
            shape=(batch,),
            device=device,
            dtypes=(torch.int32,),
        )
    require_paged_recurrent_state(
        recurrent_state,
        shape=(caps.max_state_slots, caps.heads, VALUE_HEAD_DIM, KEY_HEAD_DIM),
        device=device,
        dtype=torch.float32,
    )
    delta_cache, k_cache, decay_cache = _require_record_caches(
        caps,
        seq_capacity=batch,
        delta_cache=delta_cache,
        k_cache=k_cache,
        decay_cache=decay_cache,
    )
    for name, ro in (
        ("delta_cache", delta_cache),
        ("k_cache", k_cache),
        ("decay_cache", decay_cache),
        ("source_state_indices", source_state_indices),
        ("final_state_indices", final_state_indices),
        ("accepted_lens", accepted_lens),
        ("num_seqs", num_seqs),
    ):
        if overlaps(recurrent_state, ro):
            raise ValueError(f"recurrent_state must not overlap {name}")
    return CommitBinding(
        _state=layout,
        plan=_plan,
        scratch=scratch_storage,
        recurrent_state=recurrent_state,
        delta_cache=delta_cache,
        k_cache=k_cache,
        decay_cache=decay_cache,
        source_state_indices=source_state_indices,
        final_state_indices=final_state_indices,
        accepted_lens=accepted_lens,
        num_seqs=num_seqs,
        boundary_state_indices=boundary_state_indices,
        boundary_lens=boundary_lens,
        batch=batch,
    )


def _bind_multi_layer_commit(
    layout: _Layout,
    *,
    _plan: Plan,
    scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    state_base_addrs: torch.Tensor,
    state_slot_strides: torch.Tensor,
    delta_cache: torch.Tensor,
    k_cache: torch.Tensor,
    decay_cache: torch.Tensor,
    source_state_indices: torch.Tensor,
    accepted_lens: torch.Tensor,
    num_seqs: torch.Tensor,
    final_state_indices: torch.Tensor | None = None,
    boundary_state_indices: torch.Tensor | None = None,
    boundary_lens: torch.Tensor | None = None,
    index_dtype: torch.dtype,
) -> MultiLayerCommitBinding:
    caps = layout.caps
    if not caps.recover_speculative_state:
        raise ValueError(
            "GDP multi-layer commit requires Caps.recover_speculative_state=True"
        )
    device = caps.device
    scratch_storage = scratch_tensor(
        scratch, layout.scratch_specs(), owner="GDP multi-layer commit"
    )
    if state_base_addrs.ndim != 1:
        raise ValueError("state_base_addrs must be 1D [layers]")
    layers = positive("layers", state_base_addrs.shape[0])
    require_tensor(
        "state_base_addrs",
        state_base_addrs,
        shape=(layers,),
        device=device,
        dtypes=(torch.int64,),
    )
    require_tensor(
        "state_slot_strides",
        state_slot_strides,
        shape=(layers,),
        device=device,
        dtypes=(torch.int64,),
    )
    if source_state_indices.ndim != 1:
        raise ValueError("source_state_indices must be 1D [batch]")
    batch = positive("batch", source_state_indices.shape[0])
    if batch > caps.max_seqs:
        raise ValueError(f"batch ({batch}) exceeds planned max_seqs ({caps.max_seqs})")
    tiles_v = VALUE_HEAD_DIM // layout.config.block_v
    if batch * layers * caps.heads * tiles_v > _CUDA_MAX_GRID_X:
        raise ValueError(
            f"GDP multi-layer commit grid size exceeds CUDA gridDim.x limit "
            f"({_CUDA_MAX_GRID_X}): batch={batch}, layers={layers}, "
            f"heads={caps.heads}, tiles_v={tiles_v}"
        )
    _require_1d_indices(
        "source_state_indices",
        source_state_indices,
        length=batch,
        device=device,
        dtypes=(index_dtype,),
    )
    if final_state_indices is None:
        final_state_indices = source_state_indices
    else:
        _require_1d_indices(
            "final_state_indices",
            final_state_indices,
            length=batch,
            device=device,
            dtypes=(index_dtype,),
        )
    require_tensor(
        "accepted_lens",
        accepted_lens,
        shape=(batch,),
        device=device,
        dtypes=(torch.int32,),
    )
    require_tensor(
        "num_seqs", num_seqs, shape=(1,), device=device, dtypes=(torch.int32,)
    )
    if (boundary_state_indices is None) != (boundary_lens is None):
        raise ValueError(
            "boundary_state_indices and boundary_lens must be provided together"
        )
    if boundary_state_indices is not None and boundary_lens is not None:
        _require_1d_indices(
            "boundary_state_indices",
            boundary_state_indices,
            length=batch,
            device=device,
            dtypes=(index_dtype,),
        )
        require_tensor(
            "boundary_lens",
            boundary_lens,
            shape=(batch,),
            device=device,
            dtypes=(torch.int32,),
        )
    if delta_cache.ndim != 6:
        raise ValueError(
            "multi-layer delta_cache must be 6D [layers, rows, heads, max_width, H, 64]"
        )
    rows = positive("record rows", delta_cache.shape[1])
    if rows < batch:
        raise ValueError(f"record rows ({rows}) must be at least batch ({batch})")
    for name, tensor, tail in (
        (
            "delta_cache",
            delta_cache,
            (caps.heads, caps.max_width, caps.num_householder, VALUE_HEAD_DIM),
        ),
        (
            "k_cache",
            k_cache,
            (caps.heads, caps.max_width, caps.num_householder, KEY_HEAD_DIM),
        ),
        ("decay_cache", decay_cache, (caps.heads, caps.max_width)),
    ):
        require_tensor(
            name,
            tensor,
            shape=(layers, rows, *tail),
            device=device,
            dtypes=(torch.float32,),
            contiguous=False,
        )
        expected_inner = []
        stride = 1
        for dim in reversed(tail):
            expected_inner.append(stride)
            stride *= dim
        expected_inner.reverse()
        if tuple(tensor.stride()[2:]) != tuple(expected_inner):
            raise ValueError(f"{name} inner dimensions must be contiguous")
        if tensor.stride(1) < stride or tensor.stride(0) < rows * tensor.stride(1):
            raise ValueError(f"{name} layer/row slices must not overlap")
    return MultiLayerCommitBinding(
        _state=layout,
        plan=_plan,
        scratch=scratch_storage,
        state_base_addrs=state_base_addrs,
        state_slot_strides=state_slot_strides,
        delta_cache=delta_cache,
        k_cache=k_cache,
        decay_cache=decay_cache,
        source_state_indices=source_state_indices,
        final_state_indices=final_state_indices,
        accepted_lens=accepted_lens,
        num_seqs=num_seqs,
        boundary_state_indices=boundary_state_indices,
        boundary_lens=boundary_lens,
        batch=batch,
        layers=layers,
    )


def _check_run_scalars(
    scale: float | None, eps: float, decay_lower_bound: float | None
) -> tuple[float, float, float | None]:
    scale_val = KEY_HEAD_DIM**-0.5 if scale is None else float(scale)
    if not math.isfinite(scale_val) or scale_val <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale_val}")
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps_val}")
    lb_val = None if decay_lower_bound is None else float(decay_lower_bound)
    if lb_val is not None and (not math.isfinite(lb_val) or lb_val > 0.0):
        raise ValueError(
            f"decay_lower_bound must be finite and non-positive, got {lb_val}"
        )
    return scale_val, eps_val, lb_val


def bind(plan: Plan, **kwargs) -> Binding:
    """Bind caller tensors to a prepared GDP decode plan."""
    state = require_prepared(plan, "sequence.gdp_decode")
    return state.bind(_plan=plan, **kwargs)


def run(
    binding: Binding,
    *,
    scale: float | None = None,
    eps: float = 1e-6,
    decay_lower_bound: float | None = None,
) -> torch.Tensor:
    """Run prepared GDP decode or speculative verification; CUDA-graph capture safe."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be gdp_decode.Binding")
    state = require_prepared(binding.plan, "sequence.gdp_decode", binding.output.device)
    state._check_binding(binding)
    scale_val, eps_val, lb_val = _check_run_scalars(scale, eps, decay_lower_bound)
    if binding._state.caps.recover_speculative_state:
        assert (
            binding.delta_cache is not None
            and binding.k_cache is not None
            and binding.decay_cache is not None
        )
        gdp_verify_out(
            binding.scratch,
            binding.q,
            binding.k,
            binding.v,
            binding.a,
            binding.b,
            binding.A_log,
            binding.dt_bias,
            binding.recurrent_state,
            binding.query_start_loc,
            binding.state_indices,
            binding.num_seqs,
            binding.num_tokens,
            binding.output,
            binding.delta_cache,
            binding.k_cache,
            binding.decay_cache,
            binding.plan.handle,
            scale_val,
            eps_val,
            lb_val,
        )
    else:
        gdp_decode_out(
            binding.scratch,
            binding.q,
            binding.k,
            binding.v,
            binding.a,
            binding.b,
            binding.A_log,
            binding.dt_bias,
            binding.recurrent_state,
            binding.query_start_loc,
            binding.state_indices,
            binding.final_state_indices,
            binding.num_seqs,
            binding.num_tokens,
            binding.output,
            binding.plan.handle,
            scale_val,
            eps_val,
            lb_val,
        )
    return binding.output


def bind_commit(plan: Plan, **kwargs) -> CommitBinding:
    """Bind caller tensors for single-layer accepted-prefix GDP state commit."""
    state = require_prepared(plan, "sequence.gdp_decode")
    return state.bind_commit(_plan=plan, **kwargs)


def run_commit(binding: CommitBinding) -> None:
    """Replay accepted verification records for one GDP layer; CUDA-graph safe."""
    if not isinstance(binding, CommitBinding):
        raise TypeError("binding must be gdp_decode.CommitBinding")
    state = require_prepared(
        binding.plan, "sequence.gdp_decode", binding.recurrent_state.device
    )
    if binding._state is not state.layout:
        raise ValueError("commit binding belongs to another prepared GDP decode layout")
    gdp_decode_commit_out(
        binding.scratch,
        binding.recurrent_state,
        binding.delta_cache,
        binding.k_cache,
        binding.decay_cache,
        binding.source_state_indices,
        binding.accepted_lens,
        binding.num_seqs,
        binding.final_state_indices,
        binding.boundary_state_indices,
        binding.boundary_lens,
        binding.plan.handle,
    )


def bind_multi_layer_commit(plan: Plan, **kwargs) -> MultiLayerCommitBinding:
    """Bind caller address tables and stacked records for multi-layer GDP commit."""
    state = require_prepared(plan, "sequence.gdp_decode")
    return state.bind_multi_layer_commit(_plan=plan, **kwargs)


def run_multi_layer_commit(binding: MultiLayerCommitBinding) -> None:
    """Replay accepted verification records across all GDP layers in one launch."""
    if not isinstance(binding, MultiLayerCommitBinding):
        raise TypeError("binding must be gdp_decode.MultiLayerCommitBinding")
    state = require_prepared(
        binding.plan, "sequence.gdp_decode", binding.delta_cache.device
    )
    if binding._state is not state.layout:
        raise ValueError("commit binding belongs to another prepared GDP decode layout")
    gdp_decode_multi_layer_commit_out(
        binding.scratch,
        binding.state_base_addrs,
        binding.state_slot_strides,
        binding.delta_cache,
        binding.k_cache,
        binding.decay_cache,
        binding.source_state_indices,
        binding.accepted_lens,
        binding.num_seqs,
        binding.final_state_indices,
        binding.boundary_state_indices,
        binding.boundary_lens,
        binding.plan.handle,
    )


__all__ = [
    "Binding",
    "Caps",
    "CommitBinding",
    "MultiLayerCommitBinding",
    "bind",
    "bind_commit",
    "bind_multi_layer_commit",
    "run",
    "run_commit",
    "run_multi_layer_commit",
]
