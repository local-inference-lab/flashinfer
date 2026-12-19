"""Prepared plan, binding, and custom-op wrappers for BF12 + CSR GEMV."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan, PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared

from ._kernel import (
    compile_bf12_csr_gemv,
    normalize_output_dtype,
)
from ._tuning import BF12CSRGemvConfig, BF12CSRGemvQuery, TUNING
from ._weight import (
    BF12_CHUNK_BYTES,
    BF12_CHUNK_K,
    BF12_TILE_N,
    BF12CSRWeight,
    pack_exp_lut_u32,
)


def query_from_call(
    x: torch.Tensor,
    weight: BF12CSRWeight,
    *,
    out: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    specialize_lut: bool = True,
) -> BF12CSRGemvQuery:
    """Capture geometry and output dtype without performing GPU work."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if not isinstance(weight, BF12CSRWeight):
        raise TypeError("weight must be a BF12CSRWeight")
    if x.ndim != 2 or x.shape[1] != weight.in_features:
        raise ValueError("BF12 + CSR GEMV requires x[M, K] matching weight.in_features")
    if weight.device != x.device:
        raise ValueError("x and weight must share a device")
    if out is not None:
        if output_dtype is not None:
            _, req_dtype = normalize_output_dtype(output_dtype)
            if out.dtype != req_dtype:
                raise ValueError("output_dtype disagrees with caller-owned out")
        dtype_name, _ = normalize_output_dtype(out.dtype)
    else:
        dtype_name, _ = normalize_output_dtype(output_dtype)
    query = BF12CSRGemvQuery(
        max_rows=max(1, int(x.shape[0])),
        in_features=weight.in_features,
        out_features=weight.out_features,
        output_dtype=dtype_name,
        exp_lut=weight.exp_lut if specialize_lut else None,
    )
    TUNING.validate_query(query, None)
    return query


@program_cache(scope="preparation")
def compile_gemv(query_payload, config_payload, ordinal):
    """Compile the selected BF12 + CSR GEMV schedule and retain its launcher."""
    query = BF12CSRGemvQuery(**dict(query_payload))
    config = BF12CSRGemvConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    launcher = compile_bf12_csr_gemv(
        query.out_features,
        query.in_features,
        query.max_rows,
        query.output_dtype,
        exp_lut=query.exp_lut,
        schedule=(config.warps_per_n, config.n_groups, config.smem_m_tiles),
        device=ordinal,
    )
    return {"gemv": launcher}


@dataclass(frozen=True)
class _BF12CSRGemvCallBinding:
    """Per-call binding holding optional fixed operands for zero-overhead replay."""

    state: "_BF12CSRGemvExecutionState"
    x: torch.Tensor | None = None
    weight: BF12CSRWeight | None = None
    out: torch.Tensor | None = None

    def run(
        self,
        x: torch.Tensor | None = None,
        weight: BF12CSRWeight | None = None,
        *,
        out: torch.Tensor | None = None,
        cuda_stream: object | None = None,
    ) -> torch.Tensor:
        src = self.x if x is None else x
        rhs = self.weight if weight is None else weight
        if src is None or rhs is None:
            raise ValueError("bound BF12 + CSR GEMV call requires x and weight")
        return self.state.run(
            src,
            rhs,
            out=self.out if out is None else out,
            cuda_stream=cuda_stream,
        )


@dataclass(frozen=True)
class _BF12CSRGemvExecutionState:
    query: BF12CSRGemvQuery
    device: torch.device
    launcher: object
    expected_lut_u32: tuple[int, int, int, int] | None = None

    def bind(
        self,
        x: torch.Tensor | None = None,
        weight: BF12CSRWeight | None = None,
        *,
        out: torch.Tensor | None = None,
    ) -> _BF12CSRGemvCallBinding:
        return _BF12CSRGemvCallBinding(state=self, x=x, weight=weight, out=out)

    def prepare_call(
        self,
        x: torch.Tensor,
        weight: BF12CSRWeight,
        *,
        out: torch.Tensor | None = None,
    ) -> PreparedCall:
        binding = self.bind(x, weight, out=out)
        return PreparedCall(run=binding.run, output=out, owners=(binding,))

    def run_raw(
        self,
        x: torch.Tensor,
        packed_dense: torch.Tensor,
        csr_row_ptr: torch.Tensor,
        csr_col_val: torch.Tensor,
        lut0: int,
        lut1: int,
        lut2: int,
        lut3: int,
        *,
        out: torch.Tensor | None = None,
        cuda_stream: object | None = None,
    ) -> torch.Tensor:
        query = self.query
        if (
            self.expected_lut_u32 is not None
            and (
                int(lut0) & 0xFFFFFFFF,
                int(lut1) & 0xFFFFFFFF,
                int(lut2) & 0xFFFFFFFF,
                int(lut3) & 0xFFFFFFFF,
            )
            != self.expected_lut_u32
        ):
            raise ValueError("weight exp_lut differs from LUT-specialized preparation")
        if x.device != self.device:
            raise ValueError("x device differs from the prepared device")
        if (
            packed_dense.device != self.device
            or csr_row_ptr.device != self.device
            or csr_col_val.device != self.device
        ):
            raise ValueError("weight tensors differ from the prepared device")
        if x.dtype != torch.bfloat16 or x.ndim != 2 or not x.is_contiguous():
            raise ValueError("x must be contiguous 2-D bfloat16")
        if x.shape[1] != query.in_features or x.shape[0] > query.max_rows:
            raise ValueError("x shape exceeds its declared preparation geometry")
        if x.numel() > 0 and x.data_ptr() % 16 != 0:
            raise ValueError("x must be 16-byte aligned")

        expected_packed = (
            query.out_features // BF12_TILE_N,
            query.in_features // BF12_CHUNK_K,
            BF12_CHUNK_BYTES,
        )
        if (
            packed_dense.dtype != torch.uint8
            or tuple(packed_dense.shape) != expected_packed
            or not packed_dense.is_contiguous()
            or packed_dense.data_ptr() % 32 != 0
        ):
            raise ValueError(
                "packed_dense must be contiguous 32-byte-aligned uint8 matching preparation"
            )
        if (
            csr_row_ptr.dtype != torch.int32
            or tuple(csr_row_ptr.shape) != (query.out_features + 1,)
            or not csr_row_ptr.is_contiguous()
            or csr_row_ptr.data_ptr() % 4 != 0
        ):
            raise ValueError(
                "csr_row_ptr must be contiguous int32 [N + 1] matching preparation"
            )
        if (
            csr_col_val.dtype != torch.uint32
            or csr_col_val.ndim != 1
            or not csr_col_val.is_contiguous()
            or (csr_col_val.numel() > 0 and csr_col_val.data_ptr() % 4 != 0)
        ):
            raise ValueError("csr_col_val must be contiguous 1-D uint32")

        expected_dtype = getattr(torch, query.output_dtype)
        if out is None:
            out = torch.empty(
                (x.shape[0], query.out_features),
                dtype=expected_dtype,
                device=self.device,
            )
        else:
            if (
                out.device != self.device
                or out.dtype != expected_dtype
                or tuple(out.shape) != (x.shape[0], query.out_features)
                or not out.is_contiguous()
                or (out.numel() > 0 and out.data_ptr() % 16 != 0)
            ):
                raise ValueError(
                    "out must be contiguous 16-byte-aligned storage matching preparation"
                )
        if x.shape[0] == 0:
            return out
        return self.launcher(
            x,
            packed_dense,
            csr_row_ptr,
            csr_col_val,
            out,
            lut0,
            lut1,
            lut2,
            lut3,
            cuda_stream=cuda_stream,
        )

    def run(
        self,
        x: torch.Tensor,
        weight: BF12CSRWeight,
        *,
        out: torch.Tensor | None = None,
        cuda_stream: object | None = None,
    ) -> torch.Tensor:
        if not isinstance(weight, BF12CSRWeight):
            raise TypeError("weight must be a BF12CSRWeight")
        if weight.shape != (self.query.out_features, self.query.in_features):
            raise ValueError("weight geometry differs from preparation")
        lut0, lut1, lut2, lut3 = weight.lut_u32
        return self.run_raw(
            x,
            weight.packed_dense,
            weight.csr_row_ptr,
            weight.csr_col_val,
            lut0,
            lut1,
            lut2,
            lut3,
            out=out,
            cuda_stream=cuda_stream,
        )


def plan(
    query: BF12CSRGemvQuery,
    *,
    invocation=FrozenMapping(),
    override=None,
) -> Plan:
    """Declare a prepared BF12 + CSR GEMV plan for ``PreparationSession``."""
    if not isinstance(query, BF12CSRGemvQuery):
        raise TypeError("BF12 + CSR GEMV plan requires BF12CSRGemvQuery")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("BF12 + CSR GEMV has no invocation metadata")
    TUNING.validate_query(query, None)
    compile_query = TUNING.encode_query(replace(query, autotune_effort="default"))

    def compile_jobs(config, device):
        del device
        return (
            CompileJob.create(
                "b12x.gemm.bf12_csr_gemv._preparation:compile_gemv",
                compile_query,
                TUNING.encode_config(config),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, device):
        programs = compile_gemv(
            compile_query,
            TUNING.encode_config(selection.config),
            device.ordinal,
        )
        load_programs(programs)
        return attach_programs(
            _BF12CSRGemvExecutionState(
                query=query,
                device=torch.device("cuda", device.ordinal),
                launcher=programs["gemv"],
                expected_lut_u32=(
                    None if query.exp_lut is None else pack_exp_lut_u32(query.exp_lut)
                ),
            ),
            programs,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        shared=True,
        _compile_jobs=compile_jobs,
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
    )


@torch.library.custom_op("b12x::bf12_csr_gemv", mutates_args=())
def bf12_csr_gemv_op(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    state = require_prepared(
        plan_from_handle(plan_handle), "gemm.bf12_csr_gemv", x.device
    )
    if output_dtype != getattr(torch, state.query.output_dtype):
        raise ValueError("output_dtype differs from preparation")
    return state.run_raw(
        x, packed_dense, csr_row_ptr, csr_col_val, lut0, lut1, lut2, lut3
    )


@bf12_csr_gemv_op.register_fake
def _bf12_csr_gemv_op_fake(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    del csr_row_ptr, csr_col_val, lut0, lut1, lut2, lut3, plan_handle
    n = int(packed_dense.shape[0]) * BF12_TILE_N
    return x.new_empty((x.shape[0], n), dtype=output_dtype)


@torch.library.custom_op("b12x::bf12_csr_gemv_out", mutates_args=("out",))
def bf12_csr_gemv_out_op(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
) -> None:
    state = require_prepared(
        plan_from_handle(plan_handle), "gemm.bf12_csr_gemv", x.device
    )
    state.run_raw(
        x, packed_dense, csr_row_ptr, csr_col_val, lut0, lut1, lut2, lut3, out=out
    )


@bf12_csr_gemv_out_op.register_fake
def _bf12_csr_gemv_out_op_fake(
    x: torch.Tensor,
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    out: torch.Tensor,
    lut0: int,
    lut1: int,
    lut2: int,
    lut3: int,
    plan_handle: int,
) -> None:
    del (
        x,
        packed_dense,
        csr_row_ptr,
        csr_col_val,
        out,
        lut0,
        lut1,
        lut2,
        lut3,
        plan_handle,
    )


__all__ = [
    "bf12_csr_gemv_op",
    "bf12_csr_gemv_out_op",
    "compile_gemv",
    "plan",
    "query_from_call",
]
