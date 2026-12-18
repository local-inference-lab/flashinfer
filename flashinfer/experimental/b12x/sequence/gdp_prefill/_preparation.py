"""PreparationSession lowering and resolved prepared state for GDP prefill."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from ._impl import (
    Binding,
    Caps,
    _Layout,
    _bind,
    _check_run_scalars,
    _materialize_layout,
)
from ._tuning import GdpPrefillConfig, GdpPrefillQuery, TUNING

_INVOCATION_FIELDS = frozenset(
    ("a_dtype", "b_dtype", "a_log_dtype", "dt_bias_dtype", "state_indices_dtype")
)


def invocation_from_tensors(
    *,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state_indices: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    **unused,
) -> FrozenMapping:
    """Extract parameter and index dtypes that specialize GDP prefill kernels."""
    del unused
    return FrozenMapping(
        {
            "a_dtype": str(a.dtype).removeprefix("torch."),
            "b_dtype": str(b.dtype).removeprefix("torch."),
            "a_log_dtype": (
                "float32" if A_log is None else str(A_log.dtype).removeprefix("torch.")
            ),
            "dt_bias_dtype": (
                "float32"
                if dt_bias is None
                else str(dt_bias.dtype).removeprefix("torch.")
            ),
            "state_indices_dtype": str(initial_state_indices.dtype).removeprefix(
                "torch."
            ),
        }
    )


def _query_from_caps(caps: Caps, invocation: FrozenMapping) -> GdpPrefillQuery:
    if set(invocation) - _INVOCATION_FIELDS:
        raise ValueError("unknown GDP prefill invocation metadata")
    defaults = {
        "a_dtype": "bfloat16" if caps.fused_gate else "float32",
        "b_dtype": "bfloat16" if caps.fused_gate else "float32",
        "a_log_dtype": "float32",
        "dt_bias_dtype": "float32",
        "state_indices_dtype": "int32",
    }
    defaults.update(dict(invocation))
    return GdpPrefillQuery(
        heads=caps.heads,
        num_householder=caps.num_householder,
        max_tokens=caps.max_tokens,
        max_seqs=caps.max_seqs,
        max_state_slots=caps.max_state_slots,
        qk_l2norm=caps.qk_l2norm,
        fused_gate=caps.fused_gate,
        checkpoint_export=caps.checkpoint_export,
        null_state_index=caps.null_state_index,
        **defaults,
    )


def _caps_from_query(query: GdpPrefillQuery, ordinal: int) -> Caps:
    return Caps(
        device=torch.device("cuda", ordinal),
        max_tokens=query.max_tokens,
        max_seqs=query.max_seqs,
        max_state_slots=query.max_state_slots,
        heads=query.heads,
        num_householder=query.num_householder,
        qk_l2norm=query.qk_l2norm,
        fused_gate=query.fused_gate,
        checkpoint_export=query.checkpoint_export,
        null_state_index=query.null_state_index,
    )


def _gdp_prefill_pdl_context_key(query_payload, config_payload, ordinal: int) -> bool:
    del query_payload, config_payload
    from ._cute_kernels import _pdl_enabled

    return _pdl_enabled(ordinal)


@program_cache(scope="preparation", context_key=_gdp_prefill_pdl_context_key)
def compile_prefill(query_payload, config_payload, ordinal: int):
    from ._cute_kernels import compile_prefill_kernels

    query = GdpPrefillQuery(**dict(query_payload))
    config = GdpPrefillConfig.from_config(FrozenMapping(config_payload))
    caps = _caps_from_query(query, ordinal)
    layout = _materialize_layout(caps, config)
    with torch.cuda.device(ordinal):
        return compile_prefill_kernels(layout, query, ordinal)


@dataclass(frozen=True)
class _GdpPrefillState:
    query: GdpPrefillQuery
    layout: _Layout
    programs: tuple

    @property
    def __b12x_dependencies__(self):
        return (self.programs,)

    def _check(self, binding: Binding) -> None:
        if binding._state is not self.layout:
            raise ValueError("GDP prefill binding belongs to another prepared layout")
        q = self.query
        if str(binding.a.dtype).removeprefix("torch.") != q.a_dtype:
            raise ValueError(
                f"GDP prefill a dtype {binding.a.dtype} differs from prepared {q.a_dtype}"
            )
        if str(binding.b.dtype).removeprefix("torch.") != q.b_dtype:
            raise ValueError(
                f"GDP prefill b dtype {binding.b.dtype} differs from prepared {q.b_dtype}"
            )
        if q.fused_gate:
            if (
                binding.A_log is None
                or str(binding.A_log.dtype).removeprefix("torch.") != q.a_log_dtype
            ):
                raise ValueError("GDP prefill A_log dtype differs from preparation")
            if (
                binding.dt_bias is None
                or str(binding.dt_bias.dtype).removeprefix("torch.") != q.dt_bias_dtype
            ):
                raise ValueError("GDP prefill dt_bias dtype differs from preparation")
        if (
            str(binding.initial_state_indices.dtype).removeprefix("torch.")
            != q.state_indices_dtype
        ):
            raise ValueError(
                f"GDP prefill state_indices dtype {binding.initial_state_indices.dtype} "
                f"differs from prepared {q.state_indices_dtype}"
            )

    def bind(self, **kwargs) -> Binding:
        binding = _bind(self.layout, **kwargs)
        self._check(binding)
        return binding

    def run(
        self,
        binding: Binding,
        *,
        scale: float | None = None,
        eps: float = 1e-6,
        decay_lower_bound: float | None = None,
        max_live_tokens: int | None = None,
        max_live_seqs: int | None = None,
    ) -> torch.Tensor:
        from ._cute_kernels import run_prefill

        self._check(binding)
        scale_val, eps_val, lb_val = _check_run_scalars(scale, eps, decay_lower_bound)
        windows = self.layout.launched_windows(max_live_tokens, max_live_seqs)
        run_prefill(
            binding,
            programs=self.programs,
            scale=scale_val,
            eps=eps_val,
            decay_lower_bound=lb_val,
            windows=windows,
        )
        return binding.output


def make_plan(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: GdpPrefillConfig | None = None,
) -> Plan:
    invocation = FrozenMapping(invocation)
    query = _query_from_caps(caps, invocation)

    def compile_jobs(config, device):
        del device
        return (
            CompileJob.create(
                "b12x.sequence.gdp_prefill._preparation:compile_prefill",
                query.to_dict(),
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del device
        layout = _materialize_layout(caps, config)
        return MemoryRequirements(scratch=layout.scratch_specs())

    def materialize(selection, device):
        config = selection.config
        layout = _materialize_layout(caps, config)
        programs = compile_prefill(
            query.to_dict(), TUNING.encode_config(config), device.ordinal
        )
        load_programs(programs)
        return _GdpPrefillState(query=query, layout=layout, programs=programs)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        shared=False,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )


__all__ = ["compile_prefill", "invocation_from_tensors", "make_plan"]
