"""Public surface for gemm.bf12_csr_gemv."""

from __future__ import annotations

import torch

from ..._lib.gating import default_is_supported
from ...preparation import Plan
from ...preparation.types import require_prepared
from . import META
from ._kernel import (
    normalize_output_dtype,
    MAX_SINGLE_LAUNCH_M,
    compile_bf12_csr_gemv,
    select_schedule,
    validate_gemv_inputs,
)
from ._preparation import (
    bf12_csr_gemv_op,  # noqa: F401
    bf12_csr_gemv_out_op,  # noqa: F401
    compile_gemv,
    plan,
    query_from_call,
)
from ._tuning import BF12CSRGemvConfig, BF12CSRGemvQuery
from ._weight import (
    BF12CSRWeight,
    pack_bf12_csr_weight,
    unpack_bf12_csr_weight,
)


def bind(
    plan: Plan,
    x: torch.Tensor | None = None,
    weight: BF12CSRWeight | None = None,
    *,
    out: torch.Tensor | None = None,
):
    """Create a per-call replay binding from a prepared ``Plan``."""
    device = x.device if x is not None else (out.device if out is not None else None)
    state = require_prepared(plan, "gemm.bf12_csr_gemv", device)
    return state.bind(x, weight, out=out)


def mm(
    x: torch.Tensor,
    weight: BF12CSRWeight,
    *,
    plan: Plan,
    out: torch.Tensor | None = None,
    output_dtype: torch.dtype | str | None = None,
) -> torch.Tensor:
    """Execute a prepared BF12 + CSR GEMV through the ``torch.ops.b12x`` boundary."""
    if not isinstance(weight, BF12CSRWeight):
        raise TypeError("weight must be a BF12CSRWeight")
    normalized_dtype = (
        None if output_dtype is None else normalize_output_dtype(output_dtype)[1]
    )
    resolved_dtype = (
        getattr(torch, plan.query.output_dtype)
        if normalized_dtype is None
        else normalized_dtype
    )
    lut0, lut1, lut2, lut3 = weight.lut_u32
    if out is None:
        return torch.ops.b12x.bf12_csr_gemv(
            x,
            weight.packed_dense,
            weight.csr_row_ptr,
            weight.csr_col_val,
            lut0,
            lut1,
            lut2,
            lut3,
            plan.handle,
            resolved_dtype,
        )
    if normalized_dtype is not None and out.dtype != normalized_dtype:
        raise ValueError("output_dtype disagrees with caller-owned out")
    torch.ops.b12x.bf12_csr_gemv_out(
        x,
        weight.packed_dense,
        weight.csr_row_ptr,
        weight.csr_col_val,
        out,
        lut0,
        lut1,
        lut2,
        lut3,
        plan.handle,
    )
    return out


def bf12_csr_gemv(
    x: torch.Tensor,
    weight: BF12CSRWeight,
    *,
    out: torch.Tensor | None = None,
    output_dtype: torch.dtype | str | None = None,
    plan: Plan | None = None,
    schedule: tuple[int, int, int] | None = None,
    specialize_lut: bool = True,
    cuda_stream: object | None = None,
) -> torch.Tensor:
    """Run bit-exact lossless BF12 + CSR Tensor-Core GEMV: ``out = x @ weight.T``.

    Handles ``M == 0`` as an immediate no-op, ``M = 1..128`` in a single launch,
    and ``M > 128`` by tiling rows in chunks of 128 using the cached 128-row kernel
    without steady-state GPU allocations when ``out`` is caller-owned.
    """
    if plan is not None:
        if schedule is not None or cuda_stream is not None:
            raise ValueError(
                "schedule and cuda_stream cannot be combined with a prepared plan"
            )
        return mm(x, weight, plan=plan, out=out, output_dtype=output_dtype)

    resolved_dtype, dtype_name = validate_gemv_inputs(
        x, weight, out=out, output_dtype=output_dtype
    )
    rows = int(x.shape[0])
    if out is None:
        out = torch.empty(
            (rows, weight.out_features),
            dtype=resolved_dtype,
            device=x.device,
        )
    if rows == 0:
        return out

    launcher = compile_bf12_csr_gemv(
        weight.out_features,
        weight.in_features,
        min(rows, MAX_SINGLE_LAUNCH_M),
        dtype_name,
        exp_lut=weight.exp_lut if specialize_lut else None,
        schedule=schedule,
        device=x.device,
    )
    lut0, lut1, lut2, lut3 = weight.lut_u32
    return launcher(
        x,
        weight.packed_dense,
        weight.csr_row_ptr,
        weight.csr_col_val,
        out,
        lut0,
        lut1,
        lut2,
        lut3,
        cuda_stream=cuda_stream,
    )


def is_supported(device=None) -> bool:
    """Return True on SM120/SM121 when CuTe-DSL is available."""
    return default_is_supported(device, requires=META.requires)


def clear_caches() -> None:
    """Clear compiled BF12 + CSR GEMV program caches."""
    compile_bf12_csr_gemv.cache_clear()
    compile_gemv.cache_clear()


__all__ = [
    "BF12CSRGemvConfig",
    "BF12CSRGemvQuery",
    "BF12CSRWeight",
    "MAX_SINGLE_LAUNCH_M",
    "Plan",
    "bf12_csr_gemv",
    "bind",
    "clear_caches",
    "compile_bf12_csr_gemv",
    "is_supported",
    "mm",
    "pack_bf12_csr_weight",
    "plan",
    "query_from_call",
    "select_schedule",
    "unpack_bf12_csr_weight",
]
