"""Public surface for :mod:`b12x.sequence.gdp_prefill`."""

from __future__ import annotations

from ..._lib.gating import default_is_supported
from . import reference
from ._cute_kernels import clear_caches
from ._impl import Binding, Caps, Plan, bind, plan, run
from ._ops import gdp_prefill_out
from ._preparation import invocation_from_tensors
from ._tuning import GdpPrefillConfig, GdpPrefillQuery


def is_supported(device=None) -> bool:
    """True when SM12x CuTe-DSL GDP prefill kernels can run on ``device``."""
    return default_is_supported(device)


__all__ = [
    "Binding",
    "Caps",
    "GdpPrefillConfig",
    "GdpPrefillQuery",
    "Plan",
    "bind",
    "clear_caches",
    "gdp_prefill_out",
    "invocation_from_tensors",
    "is_supported",
    "plan",
    "reference",
    "run",
]
