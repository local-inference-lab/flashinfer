# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch compiler custom op boundary for prepared PCIeWireMxfp8RSAG."""

from __future__ import annotations

import torch

from b12x.preparation.types import (
    Plan,
    plan_from_handle,
    require_prepared,
    validate_fake_plan_handle,
)


def _coerce_float_arg(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, not bool")
    if isinstance(value, torch.SymFloat):
        return value
    if isinstance(value, torch.SymInt):
        return torch.sym_float(value)
    return float(value)


@torch.library.custom_op(
    "b12x::pcie_wire_mxfp8_rsag",
    mutates_args=(
        "out_values",
        "out_scale_rows",
        "out_scale_mma",
        "residual_out",
    ),
)
def pcie_wire_mxfp8_rsag_op(
    plan_handle: int,
    inp: torch.Tensor,
    norm_weight: torch.Tensor,
    out_values: torch.Tensor,
    out_scale_rows: torch.Tensor | None,
    out_scale_mma: torch.Tensor | None,
    residual: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    eps: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "comm.pcie", inp.device)
    state.runtime._run_prepared(
        state,
        inp,
        norm_weight,
        eps=eps,
        residual=residual,
        out_values=out_values,
        out_scale_rows=out_scale_rows,
        out_scale_mma=out_scale_mma,
        residual_out=residual_out,
    )


@pcie_wire_mxfp8_rsag_op.register_fake
def _pcie_wire_mxfp8_rsag_fake(
    plan_handle: int,
    inp: torch.Tensor,
    norm_weight: torch.Tensor,
    out_values: torch.Tensor,
    out_scale_rows: torch.Tensor | None,
    out_scale_mma: torch.Tensor | None,
    residual: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    eps: float,
) -> None:
    plan = validate_fake_plan_handle(
        plan_handle, "comm.pcie", op_name="pcie_wire_mxfp8_rsag"
    )
    if plan is not None:
        surface = getattr(plan.query, "surface", None)
        if surface != "WireMxfp8RSAG.rs_rmsnorm_mxfp8_ag":
            raise ValueError(
                f"pcie_wire_mxfp8_rsag requires a WireMxfp8RSAG.rs_rmsnorm_mxfp8_ag Plan, "
                f"got {surface!r}"
            )
        call = plan.query.call
        if bool(call["write_scale_rows"]):
            if out_scale_rows is None:
                raise ValueError("prepared plan requires preallocated out_scale_rows")
        elif out_scale_rows is not None:
            raise ValueError(
                "out_scale_rows must be None when write_scale_rows is False"
            )
        if bool(call["write_scale_mma"]):
            if out_scale_mma is None:
                raise ValueError("prepared plan requires preallocated out_scale_mma")
        elif out_scale_mma is not None:
            raise ValueError("out_scale_mma must be None when write_scale_mma is False")


def run_wire_mxfp8_rsag(
    plan: Plan,
    inp: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    out_values: torch.Tensor,
    out_scale_rows: torch.Tensor | None = None,
    out_scale_mma: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> None:
    """Execute a prepared PCIeWireMxfp8RSAG plan through its AOT custom op."""
    pcie_wire_mxfp8_rsag_op(
        plan.handle,
        inp,
        norm_weight,
        out_values,
        out_scale_rows,
        out_scale_mma,
        residual,
        residual_out,
        _coerce_float_arg("eps", eps),
    )
