"""Metadata compilation and retained execution for unquantized embedding lookup."""

from b12x._lib.program_cache import program_cache
from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from ._tuning import EmbeddingQuery, TUNING


def query_from_call(weight, ids, *, out, num_rows=None):
    from .api import _check_tensors, _weight_width

    _check_tensors(weight, ids, out, num_rows)
    return EmbeddingQuery(
        max_rows=ids.numel(),
        table_rows=weight.shape[0],
        width=_weight_width(weight),
        row_stride=weight.stride(0),
        weight_dtype=str(weight.dtype).removeprefix("torch."),
        id_dtype=str(ids.dtype).removeprefix("torch."),
        device_count=num_rows is not None,
    )


def _compile_query_payload(query: EmbeddingQuery) -> FrozenMapping:
    """Canonicalize runtime capacity and table-geometry fields ignored by ``compile_embedding``."""
    payload = TUNING.encode_query(query)
    payload["max_rows"] = 1
    payload["table_rows"] = 1
    payload["row_stride"] = (
        query.width // 32 * 34 if query.weight_dtype == "uint8" else query.width
    )
    payload["device_count"] = False
    return FrozenMapping(payload)


@program_cache(scope="preparation")
def compile_lookup(payload, ordinal):
    from ._kernel import compile_embedding

    query = EmbeddingQuery(**dict(payload))
    return compile_embedding(
        query.width,
        getattr(torch, query.weight_dtype),
        getattr(torch, query.id_dtype),
        ordinal,
    )


@dataclass(frozen=True)
class _EmbeddingState:
    query: EmbeddingQuery
    device: torch.device
    program: object
    types: tuple

    def run(self, weight, ids, *, out, num_rows=None):
        from .api import _check_tensors, _weight_width
        from ._kernel import launch

        _check_tensors(weight, ids, out, num_rows)
        q = self.query
        if (
            weight.device != self.device
            or (weight.shape[0] > q.table_rows or _weight_width(weight) != q.width)
            or weight.stride(0) != q.row_stride
            or ids.numel() > q.max_rows
            or weight.dtype != getattr(torch, q.weight_dtype)
            or ids.dtype != getattr(torch, q.id_dtype)
            or (num_rows is not None) != q.device_count
        ):
            raise ValueError(
                f"embedding tensors differ from prepared query {q}: "
                f"weight={tuple(weight.shape)}/{weight.stride()}/{weight.dtype}/{weight.device}, "
                f"ids={tuple(ids.shape)}/{ids.dtype}, device_count={num_rows is not None}"
            )
        launch(weight, ids, out, num_rows, prepared=(self.program, self.types))
        return out


def plan(query: EmbeddingQuery, *, device, invocation=FrozenMapping(), override=None):
    if invocation:
        raise ValueError("embedding invocation is fully described by EmbeddingQuery")

    compile_payload = _compile_query_payload(query)

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.sequence.embedding._preparation:compile_lookup",
                compile_payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        compiled = compile_lookup(compile_payload, detected.ordinal)
        load_programs(compiled)
        return attach_programs(
            _EmbeddingState(
                query,
                torch.device("cuda", detected.ordinal),
                compiled.raw,
                compiled.types,
            ),
            compiled,
        )

    return Plan(
        contract=TUNING,
        query=query,
        override=override,
        _device=device,
        shared=True,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )
