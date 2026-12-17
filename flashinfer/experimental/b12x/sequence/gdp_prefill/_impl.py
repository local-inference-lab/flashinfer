"""Planned contract for chunked Gated DeltaProduct (GDP) prefill: caps, plan, bind, run."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from b12x._lib.scratch import ScratchBufferSpec, scratch_buffer_spec, scratch_tensor
from b12x._lib.scratch_layout import (
    SCRATCH_ALIGN_BYTES,
    align_up,
    dtype_nbytes,
    materialize_scratch_view,
)
from b12x.preparation import FrozenMapping, Plan
from b12x.preparation.types import require_prepared

from .._shared.tensors import (
    canonical_device,
    overlaps,
    positive,
    require_paged_recurrent_state,
    require_row_contiguous,
    require_tensor,
)
from ._ops import gdp_prefill_out
from ._tuning import (
    CHUNK_TOKENS,
    GdpPrefillConfig,
    KEY_HEAD_DIM,
    MAX_HOUSEHOLDER,
    RecordLayout,
    SM12X_SHARED_MEMORY_LIMIT,
    VALUE_HEAD_DIM,
    V_SPLIT_CHOICES,
    tiles_capacity,
)


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static geometry, precision, and planned capacity of GDP prefill."""

    device: torch.device | str
    max_tokens: int
    max_seqs: int
    max_state_slots: int
    heads: int
    num_householder: int = 3
    key_head_dim: int = KEY_HEAD_DIM
    value_head_dim: int = VALUE_HEAD_DIM
    model_dtype: torch.dtype = torch.bfloat16
    state_dtype: torch.dtype = torch.float32
    qk_l2norm: bool = True
    fused_gate: bool = True
    checkpoint_export: bool = False
    null_state_index: int | None = None
    chunk_tokens: int = CHUNK_TOKENS

    def __post_init__(self) -> None:
        device = canonical_device(self.device)
        if device.type != "cuda":
            raise ValueError(f"GDP prefill requires a CUDA device, got {device}")
        object.__setattr__(self, "device", device)
        for name in (
            "max_tokens",
            "max_seqs",
            "max_state_slots",
            "heads",
            "num_householder",
        ):
            object.__setattr__(self, name, positive(name, getattr(self, name)))
        if self.num_householder > MAX_HOUSEHOLDER:
            raise ValueError(
                f"GDP prefill supports num_householder in 1..{MAX_HOUSEHOLDER}, got {self.num_householder}"
            )
        if self.max_seqs > 4096:
            raise ValueError("GDP prefill max_seqs must be at most 4096")
        if (
            int(self.key_head_dim) != KEY_HEAD_DIM
            or int(self.value_head_dim) != VALUE_HEAD_DIM
        ):
            raise ValueError(
                f"GDP prefill requires key_head_dim={KEY_HEAD_DIM} and "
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
        if self.chunk_tokens != CHUNK_TOKENS:
            raise ValueError(
                f"chunk_tokens must be {CHUNK_TOKENS}, got {self.chunk_tokens}"
            )
        object.__setattr__(self, "qk_l2norm", bool(self.qk_l2norm))
        object.__setattr__(self, "fused_gate", bool(self.fused_gate))
        object.__setattr__(self, "checkpoint_export", bool(self.checkpoint_export))
        if self.null_state_index is not None:
            if isinstance(self.null_state_index, bool):
                raise TypeError("null_state_index must be an integer or None")
            null = int(self.null_state_index)
            if not -(1 << 63) <= null < (1 << 63):
                raise ValueError("null_state_index must fit signed int64")
            object.__setattr__(self, "null_state_index", null)
        prologue_smem = (
            4 * self.max_seqs + 16 * (self.tiles_capacity + 2) + 4 * 257 + 256
        )
        if prologue_smem > SM12X_SHARED_MEMORY_LIMIT:
            raise ValueError(
                f"GDP prefill prologue requires ~{prologue_smem} shared-memory bytes "
                f"for max_tokens={self.max_tokens}, max_seqs={self.max_seqs}; "
                f"SM12x permits {SM12X_SHARED_MEMORY_LIMIT}"
            )

    @property
    def tiles_capacity(self) -> int:
        """Upper bound on packed 16-token chunk tiles across ``max_seqs`` sequences."""
        return tiles_capacity(self.max_tokens, self.max_seqs)


@dataclass(frozen=True)
class _Layout:
    """Fixed launch geometry and caller-owned scratch layout for one GDP prefill plan."""

    caps: Caps
    v_split: int
    stages: int
    window_tiles: int
    max_windows: int
    record_bytes: int
    offsets: Mapping[str, int]
    _scratch_specs: tuple[ScratchBufferSpec, ...]

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return self._scratch_specs

    def shapes_and_dtypes(self) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        return tuple((spec.shape, spec.dtype) for spec in self._scratch_specs)

    @property
    def recurrence_rows(self) -> int:
        """Grid rows of one recurrence launch: max sequences one window can intersect."""
        return min(self.caps.max_seqs, self.window_tiles)

    def launched_windows(
        self, max_live_tokens: int | None, max_live_seqs: int | None
    ) -> int:
        """Number of windows to launch for a run bounded by the given live counts."""
        if max_live_tokens is None and max_live_seqs is None:
            return self.max_windows
        tokens = (
            self.caps.max_tokens if max_live_tokens is None else int(max_live_tokens)
        )
        seqs = self.caps.max_seqs if max_live_seqs is None else int(max_live_seqs)
        if tokens < 0 or tokens > self.caps.max_tokens:
            raise ValueError(
                f"max_live_tokens={tokens} exceeds capacity {self.caps.max_tokens}"
            )
        if seqs < 0 or seqs > self.caps.max_seqs:
            raise ValueError(
                f"max_live_seqs={seqs} exceeds capacity {self.caps.max_seqs}"
            )
        tiles = tiles_capacity(tokens, seqs)
        return max(1, min(self.max_windows, -(-tiles // self.window_tiles)))

    def output_shape(self, tokens: int | None = None) -> tuple[int, int, int]:
        live_tokens = self.caps.max_tokens if tokens is None else int(tokens)
        if live_tokens < 0 or live_tokens > self.caps.max_tokens:
            raise ValueError(
                f"tokens={live_tokens} exceeds capacity {self.caps.max_tokens}"
            )
        return (live_tokens, self.caps.heads, VALUE_HEAD_DIM)


def _materialize_layout(caps: Caps, config: GdpPrefillConfig) -> _Layout:
    if config.v_split not in V_SPLIT_CHOICES:
        raise ValueError(
            f"v_split must be one of {V_SPLIT_CHOICES}, got {config.v_split}"
        )
    tiles = caps.tiles_capacity
    heads = caps.heads
    rec = RecordLayout.for_householder(caps.num_householder)
    window_tiles = max(1, min(int(config.window_tiles), tiles))
    max_windows = -(-tiles // window_tiles)
    window_records = window_tiles * heads
    regions = (
        ("band_base", tiles + 2, torch.int32),
        ("sorted_seq", caps.max_seqs, torch.int32),
        ("rank_of", caps.max_seqs, torch.int32),
        ("pos_seq", tiles, torch.int32),
        ("pos_local", tiles, torch.int32),
        ("window_table", 2 * max_windows, torch.int32),
        ("ws", window_records * rec.record_bytes, torch.uint8),
    )
    offsets: dict[str, int] = {}
    cursor = 0
    for name, elements, dtype in regions:
        cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)
        offsets[name] = cursor
        cursor += elements * dtype_nbytes(dtype)
    spec = scratch_buffer_spec("gdp_prefill", nbytes=cursor, device=caps.device)
    return _Layout(
        caps=caps,
        v_split=int(config.v_split),
        stages=int(config.stages),
        window_tiles=window_tiles,
        max_windows=max_windows,
        record_bytes=rec.record_bytes,
        offsets=offsets,
        _scratch_specs=(spec,),
    )


@dataclass(frozen=True)
class Binding:
    """Caller-owned tensors and scratch views for one GDP prefill invocation."""

    _state: _Layout
    scratch: torch.Tensor
    band_base: torch.Tensor
    sorted_seq: torch.Tensor
    rank_of: torch.Tensor
    pos_seq: torch.Tensor
    pos_local: torch.Tensor
    window_table: torch.Tensor
    ws: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    A_log: torch.Tensor | None
    dt_bias: torch.Tensor | None
    recurrent_state: torch.Tensor
    cu_seqlens: torch.Tensor
    initial_state_indices: torch.Tensor
    final_state_indices: torch.Tensor
    checkpoint_state_indices: torch.Tensor | None
    checkpoint_offsets: torch.Tensor | None
    num_seqs: torch.Tensor
    num_tokens: torch.Tensor
    output: torch.Tensor
    token_capacity: int
    seq_capacity: int
    plan: Plan | None = None


def _record_view(
    storage: torch.Tensor,
    layout: _Layout,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    view, _ = materialize_scratch_view(
        storage, offset_bytes=layout.offsets[name], shape=shape, dtype=dtype
    )
    return view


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
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    final_state_indices: torch.Tensor | None = None,
    checkpoint_state_indices: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
) -> Binding:
    """Bind caller tensors to a materialized GDP prefill layout without launching work."""
    if not isinstance(layout, _Layout):
        raise TypeError("GDP prefill binding requires its materialized layout")
    caps = layout.caps
    device = caps.device
    heads = caps.heads
    h_count = caps.num_householder
    tiles = caps.tiles_capacity
    storage = scratch_tensor(scratch, layout.scratch_specs(), owner="GDP prefill")

    if q.ndim != 3:
        raise ValueError(f"q must be 3D [T, heads, 128], got {tuple(q.shape)}")
    token_capacity = positive("q token capacity", q.shape[0])
    if token_capacity > caps.max_tokens:
        raise ValueError(
            f"q token capacity ({token_capacity}) exceeds planned max_tokens ({caps.max_tokens})"
        )
    if cu_seqlens.ndim != 1:
        raise ValueError(f"cu_seqlens must be 1D [S+1], got {tuple(cu_seqlens.shape)}")
    seq_capacity = int(cu_seqlens.numel()) - 1
    if seq_capacity < 1 or seq_capacity > caps.max_seqs:
        raise ValueError(
            f"cu_seqlens must hold 2..{caps.max_seqs + 1} entries, got {cu_seqlens.numel()}"
        )

    require_row_contiguous(
        "q",
        q,
        shape=(token_capacity, heads, KEY_HEAD_DIM),
        device=device,
        dtypes=(torch.bfloat16,),
    )
    require_row_contiguous(
        "k",
        k,
        shape=(token_capacity, heads, h_count, KEY_HEAD_DIM),
        device=device,
        dtypes=(torch.bfloat16,),
    )
    require_row_contiguous(
        "v",
        v,
        shape=(token_capacity, heads, h_count, VALUE_HEAD_DIM),
        device=device,
        dtypes=(torch.bfloat16,),
    )
    if caps.fused_gate:
        require_row_contiguous(
            "a",
            a,
            shape=(token_capacity, heads),
            device=device,
            dtypes=(torch.bfloat16, torch.float32),
        )
        require_row_contiguous(
            "b",
            b,
            shape=(token_capacity, heads, h_count),
            device=device,
            dtypes=(torch.bfloat16, torch.float32),
        )
        if A_log is None or dt_bias is None:
            raise ValueError("fused_gate=True requires A_log and dt_bias")
        for name, tensor in (("A_log", A_log), ("dt_bias", dt_bias)):
            require_tensor(
                name,
                tensor,
                shape=(heads,),
                device=device,
                dtypes=(torch.bfloat16, torch.float32),
            )
    else:
        require_row_contiguous(
            "a",
            a,
            shape=(token_capacity, heads),
            device=device,
            dtypes=(torch.float32,),
        )
        require_row_contiguous(
            "b",
            b,
            shape=(token_capacity, heads, h_count),
            device=device,
            dtypes=(torch.float32,),
        )

    require_paged_recurrent_state(
        recurrent_state,
        shape=(caps.max_state_slots, heads, VALUE_HEAD_DIM, KEY_HEAD_DIM),
        device=device,
        dtype=torch.float32,
    )
    require_tensor(
        "cu_seqlens",
        cu_seqlens,
        shape=(seq_capacity + 1,),
        device=device,
        dtypes=(torch.int32,),
    )
    _require_1d_indices(
        "initial_state_indices",
        initial_state_indices,
        length=seq_capacity,
        device=device,
        dtypes=(torch.int32, torch.int64),
    )
    if final_state_indices is None:
        final_state_indices = initial_state_indices
    else:
        _require_1d_indices(
            "final_state_indices",
            final_state_indices,
            length=seq_capacity,
            device=device,
            dtypes=(initial_state_indices.dtype,),
        )
    if caps.checkpoint_export:
        if checkpoint_state_indices is None or checkpoint_offsets is None:
            raise ValueError(
                "checkpoint_export=True requires checkpoint_state_indices and checkpoint_offsets"
            )
        _require_1d_indices(
            "checkpoint_state_indices",
            checkpoint_state_indices,
            length=seq_capacity,
            device=device,
            dtypes=(initial_state_indices.dtype,),
        )
        require_tensor(
            "checkpoint_offsets",
            checkpoint_offsets,
            shape=(seq_capacity,),
            device=device,
            dtypes=(torch.int32,),
        )
    elif checkpoint_state_indices is not None or checkpoint_offsets is not None:
        # Validate optional checkpoint buffers when supplied with checkpoint_export=False.
        if checkpoint_state_indices is not None:
            _require_1d_indices(
                "checkpoint_state_indices",
                checkpoint_state_indices,
                length=seq_capacity,
                device=device,
                dtypes=(initial_state_indices.dtype,),
            )
        if checkpoint_offsets is not None:
            require_tensor(
                "checkpoint_offsets",
                checkpoint_offsets,
                shape=(seq_capacity,),
                device=device,
                dtypes=(torch.int32,),
            )

    for name, tensor in (("num_seqs", num_seqs), ("num_tokens", num_tokens)):
        require_tensor(name, tensor, shape=(1,), device=device, dtypes=(torch.int32,))
    require_row_contiguous(
        "output",
        output,
        shape=(token_capacity, heads, VALUE_HEAD_DIM),
        device=device,
        dtypes=(torch.bfloat16,),
    )

    views = {
        "band_base": _record_view(
            storage, layout, "band_base", (tiles + 2,), torch.int32
        ),
        "sorted_seq": _record_view(
            storage, layout, "sorted_seq", (caps.max_seqs,), torch.int32
        ),
        "rank_of": _record_view(
            storage, layout, "rank_of", (caps.max_seqs,), torch.int32
        ),
        "pos_seq": _record_view(storage, layout, "pos_seq", (tiles,), torch.int32),
        "pos_local": _record_view(storage, layout, "pos_local", (tiles,), torch.int32),
        "window_table": _record_view(
            storage, layout, "window_table", (layout.max_windows, 2), torch.int32
        ),
        "ws": _record_view(
            storage,
            layout,
            "ws",
            (layout.window_tiles, heads, layout.record_bytes),
            torch.uint8,
        ),
    }

    mutable = (
        ("scratch", storage),
        ("recurrent_state", recurrent_state),
        ("output", output),
    )
    read_only: list[tuple[str, torch.Tensor]] = [
        ("q", q),
        ("k", k),
        ("v", v),
        ("a", a),
        ("b", b),
        ("cu_seqlens", cu_seqlens),
        ("initial_state_indices", initial_state_indices),
        ("final_state_indices", final_state_indices),
        ("num_seqs", num_seqs),
        ("num_tokens", num_tokens),
    ]
    if A_log is not None:
        read_only.append(("A_log", A_log))
    if dt_bias is not None:
        read_only.append(("dt_bias", dt_bias))
    if checkpoint_state_indices is not None:
        read_only.append(("checkpoint_state_indices", checkpoint_state_indices))
    if checkpoint_offsets is not None:
        read_only.append(("checkpoint_offsets", checkpoint_offsets))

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
        scratch=storage,
        **views,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
        initial_state_indices=initial_state_indices,
        final_state_indices=final_state_indices,
        checkpoint_state_indices=checkpoint_state_indices,
        checkpoint_offsets=checkpoint_offsets,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
        token_capacity=token_capacity,
        seq_capacity=seq_capacity,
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


def plan(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: GdpPrefillConfig | None = None,
) -> Plan:
    """Declare GDP prefill without compiling or allocating GPU storage."""
    from ._preparation import make_plan

    if not isinstance(caps, Caps):
        raise TypeError("caps must be gdp_prefill.Caps")
    return make_plan(caps, invocation=invocation, override=override)


def bind(plan: Plan, **kwargs) -> Binding:
    """Bind caller tensors to a prepared GDP prefill plan."""
    state = require_prepared(plan, "sequence.gdp_prefill")
    return state.bind(_plan=plan, **kwargs)


def run(
    binding: Binding,
    *,
    scale: float | None = None,
    eps: float = 1e-6,
    decay_lower_bound: float | None = None,
    max_live_tokens: int | None = None,
    max_live_seqs: int | None = None,
) -> torch.Tensor:
    """Run prepared chunked WY GDP prefill; CUDA-graph capture safe.

    ``max_live_tokens`` and ``max_live_seqs`` are optional host-side upper
    bounds on the device counts that limit how many windows are launched. A
    sequence spanning multiple windows keeps its running state in its final
    state slot between windows, so its final slot must be non-null. Zero-length
    sequences copy initial state to final state; a null initial slot supplies
    zero state, and null destinations remain untouched.
    """
    if not isinstance(binding, Binding):
        raise TypeError("binding must be gdp_prefill.Binding")
    state = require_prepared(
        binding.plan, "sequence.gdp_prefill", binding.output.device
    )
    state._check(binding)
    scale_val, eps_val, lb_val = _check_run_scalars(scale, eps, decay_lower_bound)
    state.layout.launched_windows(max_live_tokens, max_live_seqs)
    gdp_prefill_out(
        binding.scratch,
        binding.q,
        binding.k,
        binding.v,
        binding.a,
        binding.b,
        binding.A_log,
        binding.dt_bias,
        binding.recurrent_state,
        binding.cu_seqlens,
        binding.initial_state_indices,
        binding.final_state_indices,
        binding.checkpoint_state_indices,
        binding.checkpoint_offsets,
        binding.num_seqs,
        binding.num_tokens,
        binding.output,
        binding.plan.handle,
        scale_val,
        eps_val,
        lb_val,
        max_live_tokens,
        max_live_seqs,
    )
    return binding.output


__all__ = [
    "Binding",
    "Caps",
    "Plan",
    "bind",
    "plan",
    "run",
]
