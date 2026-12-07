"""Construction options of the in-tree P8 runtime (:class:`P8NativeTPMoE`).

The runtime resolves every kernel, schedule, and storage choice once at
construction from one immutable :class:`P8RuntimeOptions` object without
reading process environment variables.

:data:`GLM53_SERVING_OPTIONS` and :data:`GLM53_PER_EXPERT_SERVING_OPTIONS`
declare the GLM-5.3 Flash serving defaults (``down_remainder="rp2"``,
``down_remainder_phases="both"``, ``epi_par=True``,
``rp2_direct_max_tokens=16``, ``rp2_skip_input_clear=True``,
``small_m_scheduler=True``, ``fc1_tile_n=128``, ``prefill_chunk_tokens=0``,
``grid_policy=True``, and ``fc1_broadcast_a=True``).

The launch geometry (direct and grouped tile, carrier stride, FC1 pipeline
depth, and warp count) is not an option: it is the per-call
:class:`b12x.moe._shared.p8.launch.P8LaunchConfig` a prepared plan races, whose
serving value reproduces the GLM-5.3 Flash defaults.

The resident-grid cap has one meaning per owner. ``grid_policy`` is what a
launch configuration's ``mac=0`` selects: the measured per-row-count capacity.
``mac_override`` pins a cap, and a pin wins over any raced cap, so a race never
changes it (``TrellisMxP8Query.mac_pin`` keeps such a runtime's race off the
cap axis).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import UnionType
from typing import Union, get_args, get_origin, get_type_hints

__all__ = [
    "DOWN_REMAINDER_MODES",
    "P8RuntimeOptions",
    "GLM53_SERVING_OPTIONS",
    "GLM53_PER_EXPERT_SERVING_OPTIONS",
]

#: Supported ``down_remainder`` modes: ``"none"`` (disabled), ``"dx2"``
#: (two-term carrier at the FC2 input), ``"rp"`` (row-packed remainder at the
#: down hop of the direct kernels), and ``"rp2"`` (row-packed remainder at both
#: hops).
DOWN_REMAINDER_MODES = ("none", "dx2", "rp", "rp2")
_PHASES = ("both", "fc1", "fc2")


@dataclass(frozen=True, kw_only=True)
class P8RuntimeOptions:
    """Every behavior setting of the P8 runtime; the defaults are the serving configuration."""

    #: Down-hop remainder carrier mode.
    down_remainder: str = "rp2"
    #: Phase selection for the ``"dx2"`` carrier; read only with ``"dx2"``.
    down_remainder_phases: str = "both"
    #: Largest token count kept on the direct RP2 kernels; 16 is the floor.
    rp2_direct_max_tokens: int = 16
    #: Leave the input carrier uninitialized where the direct RP2 prologue
    #: overwrites every byte it reads.
    rp2_skip_input_clear: bool = True
    #: Parallel small-M FC1 epilogue.
    epi_par: bool = True
    small_m_scheduler: bool = True
    fc1_tile_n: int = 128
    prefill_chunk_tokens: int = 0
    #: Measured direct/grouped launch capacities selected when a launch
    #: configuration specifies ``mac=0``.
    grid_policy: bool = True
    #: Broadcast the single A row in the direct FC1 owner.
    fc1_broadcast_a: bool = True
    force_materialized: bool | None = None
    #: Pinned grouped-owner tile M; zero keeps the row-count tile policy.
    grouped_tile_m: int = 0
    #: A pinned resident-grid cap; wins over the raced configuration's ``mac``.
    mac_override: int | None = None
    deterministic_output: bool = True
    debug_capture: bool = False
    compact_scale_storage: bool = False
    compact_input_storage: bool = False
    csf_inline_scales: bool = False

    def __post_init__(self) -> None:
        for name, allowed in _OPTION_FIELD_TYPES.items():
            value = getattr(self, name)
            if type(value) not in allowed:
                expected = " or ".join(
                    "None" if t is type(None) else t.__name__ for t in allowed
                )
                raise TypeError(f"P8 option {name} must be {expected}; got {value!r}")
        if self.down_remainder not in DOWN_REMAINDER_MODES:
            raise ValueError(
                f"down_remainder must be one of {DOWN_REMAINDER_MODES}; "
                f"got {self.down_remainder!r}"
            )
        if self.down_remainder_phases not in _PHASES:
            raise ValueError(
                f"down_remainder_phases must be one of {_PHASES}; "
                f"got {self.down_remainder_phases!r}"
            )
        if self.grouped_tile_m not in (0, 32, 64):
            raise ValueError(
                f"grouped_tile_m must be one of (0, 32, 64); "
                f"got {self.grouped_tile_m!r}"
            )


def _allowed_types(annotation: object) -> tuple[type, ...]:
    if get_origin(annotation) in (Union, UnionType):
        return get_args(annotation)
    return (annotation,)  # type: ignore[return-value]


_OPTION_FIELD_TYPES: dict[str, tuple[type, ...]] = {
    name: _allowed_types(hint)
    for name, hint in get_type_hints(P8RuntimeOptions).items()
}


#: The GLM-5.3 Flash serving configuration (uniform K4).
GLM53_SERVING_OPTIONS = P8RuntimeOptions()

#: The serving configuration for four-rate per-expert ({k2,p25,k3,k4}) TrellisMX
#: releases: RP2 direct small-M decode (M<=16) with compact scale/input storage
#: and grouped M32/M64 owners above M=16.
GLM53_PER_EXPERT_SERVING_OPTIONS = replace(
    GLM53_SERVING_OPTIONS,
    compact_scale_storage=True,
    compact_input_storage=True,
)
