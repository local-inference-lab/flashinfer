"""Fixed native compilation and materialization for MLA compression."""

from __future__ import annotations

import torch

from b12x._lib.program_cache import program_cache
from b12x._lib.utils.pdl import (
    _SM120_SMALL_GRID_PDL_MAX_TOKENS,
    sm120_small_grid_pdl_enabled,
)
from ._tuning import MlaCompressQuery, TUNING
from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from ._impl import Caps, _State


def _canonical_pdl_tokens(max_tokens: int) -> int:
    return (
        1
        if max_tokens <= _SM120_SMALL_GRID_PDL_MAX_TOKENS
        else _SM120_SMALL_GRID_PDL_MAX_TOKENS + 1
    )


def _compile_query_payload(query: MlaCompressQuery) -> FrozenMapping:
    """Canonicalize capacity fields that are passed as runtime launch arguments."""
    payload = dict(TUNING.encode_query(query))
    payload["max_tokens"] = _canonical_pdl_tokens(query.max_tokens)
    payload["max_requests"] = 1
    payload["max_states"] = 1
    return FrozenMapping(payload)


def _mla_compress_pdl_key(query_payload, device_ordinal):
    q = MlaCompressQuery(**dict(query_payload))
    return (sm120_small_grid_pdl_enabled(device_ordinal, num_tokens=q.max_tokens),)


@program_cache(scope="preparation", context_key=_mla_compress_pdl_key)
def compile_mla_compress(query_payload, device_ordinal):
    from ._cute import compile_compress

    q = MlaCompressQuery(**dict(query_payload))
    return compile_compress(
        q.ratio, _canonical_pdl_tokens(q.max_tokens), 1, 1, device_ordinal
    )


def make_plan(caps: Caps, *, invocation=FrozenMapping(), override=None):
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("MLA compression has no invocation metadata")
    query = MlaCompressQuery(
        ratio=caps.ratio,
        max_tokens=caps.max_tokens,
        max_requests=caps.max_requests,
        max_states=caps.max_states,
        head_dim=caps.head_dim,
    )
    compile_payload = _compile_query_payload(query)

    def jobs(config, device):
        del config, device
        return (
            CompileJob.create(
                "b12x.attention.mla_compress._preparation:compile_mla_compress",
                compile_payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, device):
        del config, device
        return MemoryRequirements()

    def materialize(selection, device):
        del selection
        ordinal = getattr(device, "ordinal", None)
        if type(ordinal) is not int or ordinal < 0:
            raise ValueError(
                f"MLA compression materialize requires a valid CUDA ordinal, got {ordinal!r}"
            )
        if caps.device.index != ordinal:
            raise ValueError(
                f"MLA compression plan targets {caps.device}, not cuda:{ordinal}"
            )
        with torch.cuda.device(ordinal):
            compiled = compile_mla_compress(compile_payload, ordinal)
            load_programs(compiled)
        return _State(caps, compiled)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=caps.device,
    )
