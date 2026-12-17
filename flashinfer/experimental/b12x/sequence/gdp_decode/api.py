"""Public surface for :mod:`b12x.sequence.gdp_decode`."""

from __future__ import annotations

from b12x.preparation import Plan

from ..._lib.gating import default_is_supported
from . import reference
from ._cute_kernels import clear_caches
from ._impl import (
    Binding,
    Caps,
    CommitBinding,
    MultiLayerCommitBinding,
    bind,
    bind_commit,
    bind_multi_layer_commit,
    run,
    run_commit,
    run_multi_layer_commit,
)
from ._ops import (
    gdp_decode_commit_out,
    gdp_decode_multi_layer_commit_out,
    gdp_decode_out,
    gdp_verify_out,
)
from ._preparation import invocation_from_tensors, plan
from ._tuning import GdpDecodeConfig, GdpDecodeQuery


def is_supported(device=None) -> bool:
    """True when SM120/SM121 CuTe-DSL GDP decode kernels can run on ``device``."""
    return default_is_supported(device)


__all__ = [
    "Binding",
    "Caps",
    "CommitBinding",
    "GdpDecodeConfig",
    "GdpDecodeQuery",
    "MultiLayerCommitBinding",
    "Plan",
    "bind",
    "bind_commit",
    "bind_multi_layer_commit",
    "clear_caches",
    "gdp_decode_commit_out",
    "gdp_decode_multi_layer_commit_out",
    "gdp_decode_out",
    "gdp_verify_out",
    "invocation_from_tensors",
    "is_supported",
    "plan",
    "reference",
    "run",
    "run_commit",
    "run_multi_layer_commit",
]
