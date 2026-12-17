"""Compiler-visible mutation boundaries for prepared GDP decode and commit."""

from __future__ import annotations

import torch

from b12x.preparation.types import plan_from_handle, require_prepared


@torch.library.custom_op(
    "b12x::gdp_decode",
    mutates_args=("recurrent_state", "output"),
)
def gdp_decode_out(
    scratch: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    final_state_indices: torch.Tensor | None,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    scale: float,
    eps: float,
    decay_lower_bound: float | None,
) -> None:
    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "sequence.gdp_decode", q.device)
    binding = state.bind(
        _plan=plan,
        scratch=scratch,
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
    )
    state.run(
        binding,
        scale=scale,
        eps=eps,
        decay_lower_bound=decay_lower_bound,
    )


@gdp_decode_out.register_fake
def _fake_decode(
    scratch,
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    recurrent_state,
    query_start_loc,
    state_indices,
    final_state_indices,
    num_seqs,
    num_tokens,
    output,
    plan_handle,
    scale,
    eps,
    decay_lower_bound,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::gdp_verify",
    mutates_args=("output", "delta_cache", "k_cache", "decay_cache"),
)
def gdp_verify_out(
    scratch: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    recurrent_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    num_tokens: torch.Tensor,
    output: torch.Tensor,
    delta_cache: torch.Tensor,
    k_cache: torch.Tensor,
    decay_cache: torch.Tensor,
    plan_handle: int,
    scale: float,
    eps: float,
    decay_lower_bound: float | None,
) -> None:
    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "sequence.gdp_decode", q.device)
    binding = state.bind(
        _plan=plan,
        scratch=scratch,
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
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
        delta_cache=delta_cache,
        k_cache=k_cache,
        decay_cache=decay_cache,
    )
    state.run(
        binding,
        scale=scale,
        eps=eps,
        decay_lower_bound=decay_lower_bound,
    )


@gdp_verify_out.register_fake
def _fake_verify(
    scratch,
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    recurrent_state,
    query_start_loc,
    state_indices,
    num_seqs,
    num_tokens,
    output,
    delta_cache,
    k_cache,
    decay_cache,
    plan_handle,
    scale,
    eps,
    decay_lower_bound,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::gdp_decode_commit",
    mutates_args=("recurrent_state",),
)
def gdp_decode_commit_out(
    scratch: torch.Tensor,
    recurrent_state: torch.Tensor,
    delta_cache: torch.Tensor,
    k_cache: torch.Tensor,
    decay_cache: torch.Tensor,
    source_state_indices: torch.Tensor,
    accepted_lens: torch.Tensor,
    num_seqs: torch.Tensor,
    final_state_indices: torch.Tensor | None,
    boundary_state_indices: torch.Tensor | None,
    boundary_lens: torch.Tensor | None,
    plan_handle: int,
) -> None:
    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "sequence.gdp_decode", recurrent_state.device)
    binding = state.bind_commit(
        _plan=plan,
        scratch=scratch,
        recurrent_state=recurrent_state,
        delta_cache=delta_cache,
        k_cache=k_cache,
        decay_cache=decay_cache,
        source_state_indices=source_state_indices,
        accepted_lens=accepted_lens,
        num_seqs=num_seqs,
        final_state_indices=final_state_indices,
        boundary_state_indices=boundary_state_indices,
        boundary_lens=boundary_lens,
    )
    state.run_commit(binding)


@gdp_decode_commit_out.register_fake
def _fake_commit(
    scratch,
    recurrent_state,
    delta_cache,
    k_cache,
    decay_cache,
    source_state_indices,
    accepted_lens,
    num_seqs,
    final_state_indices,
    boundary_state_indices,
    boundary_lens,
    plan_handle,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::gdp_decode_multi_layer_commit",
    mutates_args="unknown",
)
def gdp_decode_multi_layer_commit_out(
    scratch: torch.Tensor,
    state_base_addrs: torch.Tensor,
    state_slot_strides: torch.Tensor,
    delta_cache: torch.Tensor,
    k_cache: torch.Tensor,
    decay_cache: torch.Tensor,
    source_state_indices: torch.Tensor,
    accepted_lens: torch.Tensor,
    num_seqs: torch.Tensor,
    final_state_indices: torch.Tensor | None,
    boundary_state_indices: torch.Tensor | None,
    boundary_lens: torch.Tensor | None,
    plan_handle: int,
) -> None:
    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "sequence.gdp_decode", delta_cache.device)
    binding = state.bind_multi_layer_commit(
        _plan=plan,
        scratch=scratch,
        state_base_addrs=state_base_addrs,
        state_slot_strides=state_slot_strides,
        delta_cache=delta_cache,
        k_cache=k_cache,
        decay_cache=decay_cache,
        source_state_indices=source_state_indices,
        accepted_lens=accepted_lens,
        num_seqs=num_seqs,
        final_state_indices=final_state_indices,
        boundary_state_indices=boundary_state_indices,
        boundary_lens=boundary_lens,
    )
    state.run_multi_layer_commit(binding)


@gdp_decode_multi_layer_commit_out.register_fake
def _fake_multi_commit(
    scratch,
    state_base_addrs,
    state_slot_strides,
    delta_cache,
    k_cache,
    decay_cache,
    source_state_indices,
    accepted_lens,
    num_seqs,
    final_state_indices,
    boundary_state_indices,
    boundary_lens,
    plan_handle,
) -> None:
    pass


__all__ = [
    "gdp_decode_commit_out",
    "gdp_decode_multi_layer_commit_out",
    "gdp_decode_out",
    "gdp_verify_out",
]
