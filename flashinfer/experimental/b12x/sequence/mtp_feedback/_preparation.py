"""Complete capacity-shaped MTP projection and normalization preparation."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import torch
from torch.fx.experimental.symbolic_shapes import (
    statically_known_false,
    statically_known_true,
)

from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.compile_plan import load_programs
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from b12x.preparation._efficiency import AutotuneEffort
from b12x.preparation._tracing import safe_data_ptr
from ._cute_prefill_config import (
    TMA_ALIGNMENT_BYTES,
    projection_capacity_rows,
    select_prefill_tile_config,
)
from ._impl import (
    Caps,
    _bind,
    _is_symbolic_storage,
    _materialize_layout,
    _require_disjoint_buffers,
    _require_tensor,
    _scratch_nbytes,
    _validate_eps,
)
from ._tuning import MtpFeedbackConfig, MtpFeedbackQuery, TUNING


def _alignment(tensor):
    pointer = safe_data_ptr(tensor)
    return min(16, pointer & -pointer) if pointer else 16


def invocation_from_tensors(
    *, token_embedding, multi_state, token_norm_weight, state_norm_weight, **unused
):
    return FrozenMapping(
        {
            "input_alignments": tuple(
                _alignment(tensor)
                for tensor in (
                    token_embedding,
                    multi_state,
                    token_norm_weight,
                    state_norm_weight,
                )
            )
        }
    )


@dataclass(frozen=True)
class _CompilePointer:
    dtype: torch.dtype
    alignment: int

    def data_ptr(self):
        return self.alignment


_CANONICAL_MAX_TOKENS_CANDIDATES = (
    1,
    8,
    16,
    32,
    64,
    96,
    256,
    272,
    288,
    1024,
    1040,
    1056,
)


def _select_projection_tile_pair(
    max_tokens: int, streams: int, hidden_size: int
) -> tuple[tuple[int, int, int, int, int, int], tuple[int, int, int, int, int, int]]:
    token_rows, state_rows = projection_capacity_rows(
        max_tokens=max_tokens,
        streams=streams,
        hidden_size=hidden_size,
    )
    return (
        select_prefill_tile_config(token_rows, hidden_size),
        select_prefill_tile_config(state_rows, hidden_size),
    )


def _canonical_compile_max_tokens(query: MtpFeedbackQuery) -> int:
    """Map ``query.max_tokens`` to a canonical representative sharing both CuTe tile configs."""
    target = _select_projection_tile_pair(
        query.max_tokens, query.streams, query.hidden_size
    )
    for candidate in _CANONICAL_MAX_TOKENS_CANDIDATES:
        if (
            _select_projection_tile_pair(candidate, query.streams, query.hidden_size)
            == target
        ):
            return candidate
    return query.max_tokens


def _compile_query_payload(query: MtpFeedbackQuery) -> FrozenMapping:
    """Canonicalize ``max_tokens`` and strip ``autotune_effort`` from CompileJob keys."""
    payload = TUNING.encode_query(query)
    payload.pop("autotune_effort", None)
    payload["max_tokens"] = _canonical_compile_max_tokens(query)
    return FrozenMapping(payload)


@program_cache(scope="preparation")
def _compile_token_norm(
    hidden_size: int,
    embedding_alignment: int,
    token_weight_alignment: int,
    norm_block_h: int,
    norm_num_warps: int,
    ordinal: int,
):
    from . import _kernels

    device = torch.device("cuda", ordinal)
    embedding = _CompilePointer(torch.bfloat16, embedding_alignment)
    token_weight = _CompilePointer(torch.bfloat16, token_weight_alignment)
    with torch.cuda.device(device):
        return _kernels._token_norm_kernel.warmup(
            embedding,
            token_weight,
            torch.bfloat16,
            1e-6,
            HIDDEN_SIZE=hidden_size,
            BLOCK_H=norm_block_h,
            num_warps=norm_num_warps,
            num_stages=1,
            grid=(1,),
        )


@program_cache(scope="preparation")
def _compile_state_partial_sum(
    hidden_size: int,
    multi_state_alignment: int,
    norm_block_h: int,
    norm_num_warps: int,
    ordinal: int,
):
    from . import _kernels

    device = torch.device("cuda", ordinal)
    multi_state = _CompilePointer(torch.bfloat16, multi_state_alignment)
    with torch.cuda.device(device):
        return _kernels._state_partial_sum_kernel.warmup(
            multi_state,
            torch.float32,
            HIDDEN_SIZE=hidden_size,
            BLOCK_H=norm_block_h,
            num_warps=norm_num_warps,
            num_stages=1,
            grid=(1,),
        )


@program_cache(scope="preparation")
def _compile_state_norm(
    streams: int,
    hidden_size: int,
    multi_state_alignment: int,
    state_weight_alignment: int,
    norm_block_s: int,
    norm_block_h: int,
    norm_num_warps: int,
    ordinal: int,
):
    from . import _kernels

    device = torch.device("cuda", ordinal)
    multi_state = _CompilePointer(torch.bfloat16, multi_state_alignment)
    state_weight = _CompilePointer(torch.bfloat16, state_weight_alignment)
    with torch.cuda.device(device):
        return _kernels._state_norm_kernel.warmup(
            multi_state,
            torch.float32,
            state_weight,
            torch.bfloat16,
            1e-6,
            STREAMS=streams,
            HIDDEN_SIZE=hidden_size,
            BLOCK_S=norm_block_s,
            BLOCK_H=norm_block_h,
            num_warps=norm_num_warps,
            num_stages=1,
            grid=(1, streams),
        )


@program_cache(scope="preparation")
def compile_feedback(query_payload, config_payload, ordinal):
    from ._cute_prefill import compile_mtp_prefill_capacity

    payload = dict(query_payload)
    payload.setdefault("autotune_effort", AutotuneEffort.DEFAULT.value)
    query = MtpFeedbackQuery(**payload)
    config = MtpFeedbackConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    device = torch.device("cuda", ordinal)
    caps = Caps(
        device=device,
        max_tokens=query.max_tokens,
        hidden_size=query.hidden_size,
        streams=query.streams,
    )
    layout = _materialize_layout(caps, config)
    emb_align, state_align, token_w_align, state_w_align = query.input_alignments
    with torch.cuda.device(device):
        projections = compile_mtp_prefill_capacity(
            layout.token_projection_rows,
            layout.state_projection_rows,
            caps.hidden_size,
            device=device,
            streams=caps.streams,
        )
        token_norm = _compile_token_norm(
            caps.hidden_size,
            emb_align,
            token_w_align,
            config.norm_block_h,
            config.norm_num_warps,
            ordinal,
        )
        partial = _compile_state_partial_sum(
            caps.hidden_size,
            state_align,
            config.norm_block_h,
            config.norm_num_warps,
            ordinal,
        )
        state_norm = _compile_state_norm(
            caps.streams,
            caps.hidden_size,
            state_align,
            state_w_align,
            config.norm_block_s,
            config.norm_block_h,
            config.norm_num_warps,
            ordinal,
        )
        return {
            "projections": projections,
            "token_norm": token_norm,
            "partial": partial,
            "state_norm": state_norm,
        }


def validate_static_tensors(
    query: MtpFeedbackQuery | None,
    device: torch.device,
    token_embedding: torch.Tensor,
    multi_state: torch.Tensor,
    token_norm_weight: torch.Tensor,
    state_norm_weight: torch.Tensor,
    embedding_fc_weight: torch.Tensor,
    hidden_fc_weight: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    *,
    eps: float,
    allow_meta: bool = False,
) -> int | torch.SymInt:
    if not isinstance(eps, torch.SymFloat):
        _validate_eps(eps)
    expected_dtype = torch.bfloat16
    if not isinstance(token_embedding, torch.Tensor):
        raise TypeError(
            "token_embedding must be a torch.Tensor, got "
            f"{type(token_embedding).__name__}"
        )
    if token_embedding.layout != torch.strided:
        raise ValueError(
            f"token_embedding must have strided layout, got {token_embedding.layout}"
        )
    if token_embedding.ndim != 2:
        raise ValueError(
            "token_embedding must have shape [tokens, hidden], got "
            f"{tuple(token_embedding.shape)}"
        )
    tokens = token_embedding.shape[0]
    if query is not None:
        in_range = (tokens >= 0) & (tokens <= query.max_tokens)
        if statically_known_false(in_range):
            raise ValueError(f"tokens={tokens} must be in [0, {query.max_tokens}]")
        if not statically_known_true(in_range):
            torch._check(
                in_range,
                lambda: f"tokens={tokens} must be in [0, {query.max_tokens}]",
            )
        hidden_size = query.hidden_size
        streams = query.streams
        required_scratch = max(
            _scratch_nbytes(
                max_tokens=query.max_tokens,
                streams=query.streams,
                hidden_size=query.hidden_size,
                dtype=expected_dtype,
            )[-1],
            1,
        )
    else:
        if statically_known_false(tokens >= 0):
            raise ValueError(f"tokens={tokens} must be nonnegative")
        if not statically_known_true(tokens >= 0):
            torch._check(tokens >= 0, lambda: f"tokens={tokens} must be nonnegative")
        if not isinstance(multi_state, torch.Tensor):
            raise TypeError(
                f"multi_state must be a torch.Tensor, got {type(multi_state).__name__}"
            )
        if multi_state.layout != torch.strided:
            raise ValueError(
                f"multi_state must have strided layout, got {multi_state.layout}"
            )
        if multi_state.ndim != 3:
            raise ValueError(
                "multi_state must have shape [tokens, streams, hidden], got "
                f"{tuple(multi_state.shape)}"
            )
        hidden_size = token_embedding.shape[1]
        streams = multi_state.shape[1]
        required_scratch = 1
    expected_shapes = {
        "token_embedding": (tokens, hidden_size),
        "multi_state": (tokens, streams, hidden_size),
        "token_norm_weight": (hidden_size,),
        "state_norm_weight": (streams * hidden_size,),
        "embedding_fc_weight": (hidden_size, hidden_size),
        "hidden_fc_weight": (hidden_size, hidden_size),
        "output": (tokens, streams, hidden_size),
    }
    bf16_tensors = {
        "token_embedding": token_embedding,
        "multi_state": multi_state,
        "token_norm_weight": token_norm_weight,
        "state_norm_weight": state_norm_weight,
        "embedding_fc_weight": embedding_fc_weight,
        "hidden_fc_weight": hidden_fc_weight,
        "output": output,
    }
    for name, shape in expected_shapes.items():
        _require_tensor(
            name,
            bf16_tensors[name],
            shape=shape,
            dtype=expected_dtype,
            device=device,
            allow_meta=allow_meta,
        )
    if not isinstance(scratch, torch.Tensor):
        raise TypeError(f"scratch must be a torch.Tensor, got {type(scratch).__name__}")
    if scratch.layout != torch.strided:
        raise ValueError(f"scratch must have strided layout, got {scratch.layout}")
    if scratch.dtype != torch.uint8:
        raise TypeError(
            f"mtp_feedback scratch must have dtype torch.uint8, got {scratch.dtype}"
        )
    if not (allow_meta and scratch.device.type == "meta"):
        if scratch.device != device:
            raise ValueError(
                f"mtp_feedback scratch device {scratch.device} does not match {device}"
            )
    scratch_ok = scratch.numel() >= required_scratch
    if statically_known_false(scratch_ok):
        raise ValueError(
            f"mtp_feedback scratch has {scratch.numel()} bytes, requires "
            f"{required_scratch}"
        )
    if not statically_known_true(scratch_ok):
        torch._check(
            scratch_ok,
            lambda: (
                f"mtp_feedback scratch has {scratch.numel()} bytes, requires "
                f"{required_scratch}"
            ),
        )
    if not scratch.is_contiguous():
        raise ValueError("mtp_feedback scratch must be contiguous")
    return tokens


@dataclass(frozen=True)
class _MtpState:
    query: MtpFeedbackQuery
    layout: object
    programs: object

    def validate_static_tensors(
        self,
        token_embedding: torch.Tensor,
        multi_state: torch.Tensor,
        token_norm_weight: torch.Tensor,
        state_norm_weight: torch.Tensor,
        embedding_fc_weight: torch.Tensor,
        hidden_fc_weight: torch.Tensor,
        scratch: torch.Tensor,
        output: torch.Tensor,
        *,
        eps: float,
        allow_meta: bool = False,
    ) -> int | torch.SymInt:
        return validate_static_tensors(
            self.query,
            self.layout.caps.device,
            token_embedding,
            multi_state,
            token_norm_weight,
            state_norm_weight,
            embedding_fc_weight,
            hidden_fc_weight,
            scratch,
            output,
            eps=eps,
            allow_meta=allow_meta,
        )

    def _check(self, tensors):
        for tensor, alignment in zip(tensors, self.query.input_alignments):
            if (
                tensor.device != self.layout.caps.device
                or tensor.dtype != torch.bfloat16
            ):
                raise ValueError("MTP input dtype/device differs from preparation")
            if (
                tensor.numel()
                and not _is_symbolic_storage(tensor)
                and _alignment(tensor) < alignment
            ):
                raise ValueError("MTP input alignment differs from preparation")

    def bind(self, **kwargs):
        binding = _bind(self.layout, **kwargs)
        self._check(
            (
                binding.token_embedding,
                binding.multi_state,
                binding.token_norm_weight,
                binding.state_norm_weight,
            )
        )
        return binding

    def run(self, binding, *, eps=1e-6):
        if binding._state is not self.layout:
            raise ValueError("binding belongs to another prepared MTP layout")
        self.run_tensors(
            binding.token_embedding,
            binding.multi_state,
            binding.token_norm_weight,
            binding.state_norm_weight,
            binding.embedding_fc_weight,
            binding.hidden_fc_weight,
            binding.scratch,
            binding.output,
            eps=eps,
        )
        return binding.output

    def run_tensors(
        self,
        token_embedding,
        multi_state,
        token_norm_weight,
        state_norm_weight,
        embedding_fc_weight,
        hidden_fc_weight,
        scratch,
        output,
        *,
        eps,
    ):
        from ._kernels import _launch_mtp_feedback

        eps_value = _validate_eps(eps)
        tokens = self.validate_static_tensors(
            token_embedding,
            multi_state,
            token_norm_weight,
            state_norm_weight,
            embedding_fc_weight,
            hidden_fc_weight,
            scratch,
            output,
            eps=eps_value,
            allow_meta=False,
        )
        self._check(
            (token_embedding, multi_state, token_norm_weight, state_norm_weight)
        )
        for name, tensor in (
            ("scratch", scratch),
            ("embedding_fc_weight", embedding_fc_weight),
            ("hidden_fc_weight", hidden_fc_weight),
            ("output", output),
        ):
            ptr = safe_data_ptr(tensor)
            if tensor.numel() and ptr is not None and ptr % TMA_ALIGNMENT_BYTES != 0:
                raise ValueError(
                    f"MTP {name} must start at a {TMA_ALIGNMENT_BYTES}-byte aligned "
                    f"address; got {ptr}"
                )
        _require_disjoint_buffers(
            mutable=(("scratch", scratch), ("output", output)),
            read_only=(
                ("token_embedding", token_embedding),
                ("multi_state", multi_state),
                ("token_norm_weight", token_norm_weight),
                ("state_norm_weight", state_norm_weight),
                ("embedding_fc_weight", embedding_fc_weight),
                ("hidden_fc_weight", hidden_fc_weight),
            ),
        )
        if tokens == 0:
            return
        with torch.cuda.device(self.layout.caps.device):
            _launch_mtp_feedback(
                token_embedding,
                multi_state,
                token_norm_weight,
                state_norm_weight,
                embedding_fc_weight,
                hidden_fc_weight,
                scratch.reshape(-1),
                output,
                eps_value,
                self,
            )


def make_plan(caps, *, invocation, override):
    invocation = FrozenMapping(invocation)
    if set(invocation) - {"input_alignments"}:
        raise ValueError("unknown MTP invocation metadata")
    query = MtpFeedbackQuery(
        dtype=str(caps.dtype).removeprefix("torch."),
        max_tokens=caps.max_tokens,
        hidden_size=caps.hidden_size,
        streams=caps.streams,
        **dict(invocation),
    )
    layouts = {}

    def layout(config):
        if config not in layouts:
            layouts[config] = _materialize_layout(caps, config)
        return layouts[config]

    compile_payload = _compile_query_payload(query)

    def compile_jobs(config, device):
        return (
            CompileJob.create(
                "b12x.sequence.mtp_feedback._preparation:compile_feedback",
                compile_payload,
                FrozenMapping(config.to_dict()),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        return MemoryRequirements(scratch=layout(config).scratch_specs())

    def materialize(selection, device):
        ordinal = getattr(device, "ordinal", None)
        if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
            raise ValueError(
                f"MTP materialize requires a valid CUDA device ordinal, got {ordinal!r}"
            )
        if ordinal != caps.device.index:
            raise ValueError(
                f"MTP materialize device ordinal {ordinal} does not match "
                f"plan device {caps.device}"
            )
        target_device = torch.device("cuda", ordinal)
        live_layout = layout(selection.config)
        with torch.cuda.device(target_device):
            programs = compile_feedback(
                compile_payload,
                FrozenMapping(selection.config.to_dict()),
                ordinal,
            )
            load_programs(programs)
        if "projections" in programs:
            token_proj, state_proj = programs["projections"]
            programs = {
                **programs,
                "projections": (
                    token_proj.for_rows(live_layout.token_projection_rows),
                    state_proj.for_rows(live_layout.state_projection_rows),
                ),
            }
        return _MtpState(query, live_layout, MappingProxyType(programs))

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )
