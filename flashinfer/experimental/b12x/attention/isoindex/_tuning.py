# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isoindex)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Any-Slipper tuning contract and geometry helpers for IsoIndex (QSA & DSA64)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import capture_autotune_effort

D_IDX = 128
D_IDX_ROT = 64
PAGE_SIZE_GROUPS = 32  # 32 groups/page (128 tok/page at group_size=4)
HIST_BINS = 1024

VARIANTS = ("qsa", "dsa")
LSB_BITS = (2, 4)
P1_WAVE_MULTS = (2, 3, 4, 6)
FLT_WAVE_MULTS = (2, 4, 6)
REF_WAVE_MULTS = (4, 8, 12)
_DEFAULT_P1_WAVE_MULTS = (2, 3, 6)
_DEFAULT_REF_WAVE_MULTS = (4, 8)
DSA_HEAD_COUNTS = (4, 16, 32, 64)
DSA_BUDGET_GROUPS = (512, 2048)


def plane_specs(
    num_pages: int,
    lsb_bits: int = 4,
) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    """Return the 3 contiguous page-major plane specs for ``IsoIndexPagedPool``.

    Compatible directly with Helios opaque ``PAGED_LATENT`` cache regions.
    """
    if num_pages <= 0:
        raise ValueError(f"num_pages must be positive, got {num_pages}")
    if lsb_bits not in LSB_BITS:
        raise ValueError(f"lsb_bits must be one of {LSB_BITS}, got {lsb_bits}")
    lsb_bytes = 64 if lsb_bits == 4 else 32
    return (
        ("msb_u8", (num_pages, PAGE_SIZE_GROUPS, 32), "uint8"),
        ("lsb_u8", (num_pages, PAGE_SIZE_GROUPS, lsb_bytes), "uint8"),
        ("scale_s2", (num_pages, PAGE_SIZE_GROUPS), "float16"),
    )


def bytes_per_page(lsb_bits: int = 4) -> int:
    """Return exact packed bytes per 32-group page across all 3 indexer planes."""
    elem_sizes = {"uint8": 1, "float16": 2}
    total = 0
    for _, shape, dt in plane_specs(1, lsb_bits):
        n = 1
        for dim in shape:
            n *= dim
        total += n * elem_sizes[dt]
    return total


@dataclass(frozen=True, kw_only=True)
class IsoIndexQuery:
    """Geometry and contract for one prepared IsoIndex sparse selector family."""

    variant: str = "qsa"
    num_index_heads: int = 4
    group_size: int = 4
    budget_groups: int = 512
    lsb_bits: int = 4
    max_batch: int = 16
    max_groups: int = 32768
    signed_weights: bool = False
    apply_norm_rope: bool = False
    include_pack: bool = True
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    @property
    def selection_width(self) -> int:
        return self.budget_groups * self.group_size + (self.group_size - 1)


@dataclass(frozen=True, kw_only=True)
class IsoIndexConfig:
    """Tunable wave multipliers and kernel variants for IsoIndex selection."""

    p1_wave_mult: int = 6
    flt_wave_mult: int = 6
    ref_wave_mult: int = 8
    pass1_quad: bool = False
    filter_vec4: bool = False
    refine_cache_nc: bool = False

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "IsoIndexConfig":
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"isoindex config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_query(query: IsoIndexQuery) -> None:
    if not isinstance(query, IsoIndexQuery):
        raise TypeError("query must be IsoIndexQuery")
    if query.variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {query.variant!r}")
    if query.lsb_bits not in LSB_BITS:
        raise ValueError(f"lsb_bits must be one of {LSB_BITS}, got {query.lsb_bits}")
    if query.max_batch <= 0 or query.max_groups <= 0:
        raise ValueError("max_batch and max_groups must be positive")
    if query.budget_groups <= 0:
        raise ValueError("budget_groups must be positive")
    if not isinstance(query.signed_weights, bool):
        raise TypeError("signed_weights must be bool")
    if not isinstance(query.apply_norm_rope, bool):
        raise TypeError("apply_norm_rope must be bool")
    if not isinstance(query.include_pack, bool):
        raise TypeError("include_pack must be bool")

    if query.variant == "qsa":
        if query.num_index_heads != 4:
            raise ValueError(
                f"QSA IsoIndex requires num_index_heads == 4, got {query.num_index_heads}"
            )
        if query.group_size != 4:
            raise ValueError(
                f"QSA IsoIndex requires group_size == 4, got {query.group_size}"
            )
        if query.budget_groups != 512:
            raise ValueError(
                f"QSA IsoIndex requires budget_groups == 512, got {query.budget_groups}"
            )
        if query.signed_weights:
            raise ValueError(
                "QSA IsoIndex does not support signed_weights=True; use variant='dsa'"
            )
    else:
        if query.num_index_heads not in DSA_HEAD_COUNTS:
            raise ValueError(
                f"DSA IsoIndex requires num_index_heads in {DSA_HEAD_COUNTS}, got {query.num_index_heads}"
            )
        if query.group_size not in (1, 4):
            raise ValueError(
                f"DSA IsoIndex requires group_size in (1, 4), got {query.group_size}"
            )
        if query.budget_groups not in DSA_BUDGET_GROUPS:
            raise ValueError(
                f"DSA IsoIndex requires budget_groups in {DSA_BUDGET_GROUPS}, got {query.budget_groups}"
            )
        if query.apply_norm_rope:
            raise ValueError(
                "DSA IsoIndex expects post-norm/RoPE queries (apply_norm_rope=False)"
            )


def _stage_bounds(
    *,
    variant: str,
    batch: int,
    max_groups: int,
    config: IsoIndexConfig,
    num_index_heads: int = 4,
    lsb_bits: int = 4,
) -> tuple[int, int, int, int, int]:
    """Return ``(p1_cap, p1_batch, flt_cap, ref_cap, batch)`` for one launch."""
    b = max(1, int(batch))
    g = max(1, int(max_groups))
    if variant == "qsa":
        if config.pass1_quad:
            p1_cap = max(1, (g + 127) // 128)
            p1_batch = max(1, (b + 3) // 4)
        else:
            p1_cap = max(1, (g + 63) // 64)
            p1_batch = b
        flt_span = 1024 if config.filter_vec4 else 256
        flt_cap = max(1, (g + flt_span - 1) // flt_span)
        ref_span = 32
    else:
        p1_cap = max(1, (g + 127) // 128)
        p1_batch = b
        flt_cap = max(1, (g + 1023) // 1024)
        ref_span = 64 if (int(num_index_heads) >= 32 and int(lsb_bits) == 2) else 16
    ref_cap = max(1, (g + ref_span - 1) // ref_span)
    return p1_cap, p1_batch, flt_cap, ref_cap, b


def resolve_ctas(
    *,
    variant: str,
    batch: int,
    max_groups: int,
    num_sms: int,
    config: IsoIndexConfig,
    num_index_heads: int = 4,
    lsb_bits: int = 4,
) -> tuple[int, int, int]:
    """Resolve ``(ctas_p1, ctas_flt, ctas_ref)`` from active SM count and ``config``."""
    p1_cap, p1_batch, flt_cap, ref_cap, b = _stage_bounds(
        variant=variant,
        batch=batch,
        max_groups=max_groups,
        config=config,
        num_index_heads=num_index_heads,
        lsb_bits=lsb_bits,
    )
    sms = max(1, int(num_sms))
    ctas_p1 = min(p1_cap, max(1, (config.p1_wave_mult * sms) // p1_batch))
    ctas_flt = min(flt_cap, max(1, (config.flt_wave_mult * sms) // b))
    ctas_ref = min(ref_cap, max(1, (config.ref_wave_mult * sms) // b))
    return ctas_p1, ctas_flt, ctas_ref


def default_config(query: IsoIndexQuery, device=None) -> IsoIndexConfig:
    del device
    validate_query(query)
    if query.variant == "qsa":
        return IsoIndexConfig(
            p1_wave_mult=6,
            flt_wave_mult=6,
            ref_wave_mult=8,
            pass1_quad=False,
            filter_vec4=False,
            refine_cache_nc=False,
        )
    return IsoIndexConfig(
        p1_wave_mult=3,
        flt_wave_mult=2,
        ref_wave_mult=8,
        pass1_quad=False,
        filter_vec4=False,
        refine_cache_nc=False,
    )


def validate_config(
    query: IsoIndexQuery,
    config: IsoIndexConfig,
    device=None,
) -> None:
    del device
    validate_query(query)
    if not isinstance(config, IsoIndexConfig):
        raise TypeError("config must be IsoIndexConfig")
    if config.p1_wave_mult not in P1_WAVE_MULTS:
        raise ValueError(f"p1_wave_mult must be in {P1_WAVE_MULTS}")
    if config.flt_wave_mult not in FLT_WAVE_MULTS:
        raise ValueError(f"flt_wave_mult must be in {FLT_WAVE_MULTS}")
    if config.ref_wave_mult not in REF_WAVE_MULTS:
        raise ValueError(f"ref_wave_mult must be in {REF_WAVE_MULTS}")
    for flag in (config.pass1_quad, config.filter_vec4, config.refine_cache_nc):
        if not isinstance(flag, bool):
            raise TypeError("IsoIndexConfig boolean flags must be bool")
    if query.variant == "dsa" and (
        config.pass1_quad or config.filter_vec4 or config.refine_cache_nc
    ):
        raise ValueError(
            "pass1_quad, filter_vec4, and refine_cache_nc apply to variant='qsa' only"
        )
    if config.pass1_quad and query.max_batch < 4:
        raise ValueError("pass1_quad=True requires max_batch >= 4")


def _validate_query(query, device):
    del device
    validate_query(query)


def _device_sm_count(device) -> int | None:
    sm_count = getattr(device, "sm_count", None)
    if sm_count is None:
        identity = getattr(device, "identity", None)
        sm_count = getattr(identity, "sm_count", None)
    if isinstance(sm_count, bool) or not isinstance(sm_count, int) or sm_count <= 0:
        return None
    return sm_count


def _canonical_wave_mult(
    wave_mult: int,
    sms: int,
    cap_max: int,
    batch_divisor_max: int,
) -> int | None:
    """Collapse wave multipliers that saturate ``cap(g)`` for all legal runtime ``(b, g)``.

    For every ``1 <= b <= max_batch`` and ``1 <= g <= max_groups``,
    ``cap(g) <= cap_max`` and ``batch_divisor(b) <= batch_divisor_max``.
    Therefore ``wave_mult * sms >= cap_max * batch_divisor_max`` implies
    ``(wave_mult * sms) // batch_divisor(b) >= cap(g)`` for every legal runtime
    launch, so ``resolve_ctas`` always clamps to ``cap(g)``.
    """
    if wave_mult * sms >= cap_max * batch_divisor_max:
        return None
    return wave_mult


def _equivalence_key(
    query: IsoIndexQuery,
    device,
    config: IsoIndexConfig,
) -> tuple[object, ...]:
    sms = _device_sm_count(device)
    if sms is None:
        p1_key: int | None = config.p1_wave_mult
        flt_key: int | None = config.flt_wave_mult
        ref_key: int | None = config.ref_wave_mult
    else:
        p1_cap, p1_batch, flt_cap, ref_cap, b = _stage_bounds(
            variant=query.variant,
            batch=query.max_batch,
            max_groups=query.max_groups,
            config=config,
            num_index_heads=query.num_index_heads,
            lsb_bits=query.lsb_bits,
        )
        p1_key = _canonical_wave_mult(config.p1_wave_mult, sms, p1_cap, p1_batch)
        flt_key = _canonical_wave_mult(config.flt_wave_mult, sms, flt_cap, b)
        ref_key = _canonical_wave_mult(config.ref_wave_mult, sms, ref_cap, b)
    return (
        p1_key,
        flt_key,
        ref_key,
        config.pass1_quad,
        config.filter_vec4,
        config.refine_cache_nc,
    )


def _prioritized_values(
    domain: tuple[int, ...],
    default_value: int,
    preferred: tuple[int, ...],
) -> tuple[int, ...]:
    """Order ``default_value`` first, then default-effort values, then audit-only values.

    Keeping default-effort values ahead of audit-only values ensures every
    equivalence class reachable under ``default`` effort selects the same
    canonical representative under both ``default`` and ``audit`` efforts, and
    that ``default_config`` always represents its own equivalence class.
    """
    preferred_set = frozenset(preferred)
    return (
        default_value,
        *(v for v in domain if v != default_value and v in preferred_set),
        *(v for v in domain if v != default_value and v not in preferred_set),
    )


def _parameters(query: IsoIndexQuery, device):
    validate_query(query)
    default = default_config(query, device)
    is_qsa = query.variant == "qsa"
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "p1_wave_mult": _prioritized_values(
                P1_WAVE_MULTS, default.p1_wave_mult, _DEFAULT_P1_WAVE_MULTS
            ),
            "flt_wave_mult": _prioritized_values(
                FLT_WAVE_MULTS, default.flt_wave_mult, (default.flt_wave_mult,)
            ),
            "ref_wave_mult": _prioritized_values(
                REF_WAVE_MULTS, default.ref_wave_mult, _DEFAULT_REF_WAVE_MULTS
            ),
            "pass1_quad": (False, True),
            "filter_vec4": (False, True),
            "refine_cache_nc": (False, True),
        },
        predicates=(
            lambda p: (is_qsa and query.max_batch >= 4) or not p["pass1_quad"],
            lambda p: is_qsa or not p["filter_vec4"],
            lambda p: is_qsa or not p["refine_cache_nc"],
        ),
        efficiency_predicates=(
            # At default effort keep flt_wave_mult pinned to default while racing
            # Pass-1/Refine wave multipliers and QSA kernel variants (quad/vec4/nc).
            lambda p: p["flt_wave_mult"] == default.flt_wave_mult,
            lambda p: p["p1_wave_mult"] in _DEFAULT_P1_WAVE_MULTS,
            lambda p: p["ref_wave_mult"] in _DEFAULT_REF_WAVE_MULTS,
        ),
        autotune_effort=query.autotune_effort,
    )


def _materialize(query: IsoIndexQuery, device, choice) -> IsoIndexConfig:
    base = default_config(query, device)
    return IsoIndexConfig(
        p1_wave_mult=choice.get("p1_wave_mult", base.p1_wave_mult),
        flt_wave_mult=choice.get("flt_wave_mult", base.flt_wave_mult),
        ref_wave_mult=choice.get("ref_wave_mult", base.ref_wave_mult),
        pass1_quad=choice.get("pass1_quad", base.pass1_quad),
        filter_vec4=choice.get("filter_vec4", base.filter_vec4),
        refine_cache_nc=choice.get("refine_cache_nc", base.refine_cache_nc),
    )


TUNING = TuningContract(
    component_id="attention.isoindex",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(f.name for f in fields(IsoIndexQuery)),
    config_fields=frozenset(f.name for f in fields(IsoIndexConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: IsoIndexConfig(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(
            name="p1_wave_mult", values=P1_WAVE_MULTS, binding=ParameterBinding.RUNTIME
        ),
        Knob(
            name="flt_wave_mult",
            values=FLT_WAVE_MULTS,
            binding=ParameterBinding.RUNTIME,
        ),
        Knob(
            name="ref_wave_mult",
            values=REF_WAVE_MULTS,
            binding=ParameterBinding.RUNTIME,
        ),
        Knob(name="pass1_quad", values=(False, True), binding=ParameterBinding.COMPILE),
        Knob(
            name="filter_vec4", values=(False, True), binding=ParameterBinding.COMPILE
        ),
        Knob(
            name="refine_cache_nc",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
    ),
    candidate_contract_version=2,
    parameters=_parameters,
    materialize=_materialize,
    equivalence_key=_equivalence_key,
)

ISOINDEX_TUNING = TUNING

__all__ = [
    "DSA_HEAD_COUNTS",
    "D_IDX",
    "D_IDX_ROT",
    "FLT_WAVE_MULTS",
    "HIST_BINS",
    "ISOINDEX_TUNING",
    "LSB_BITS",
    "P1_WAVE_MULTS",
    "PAGE_SIZE_GROUPS",
    "REF_WAVE_MULTS",
    "TUNING",
    "VARIANTS",
    "IsoIndexConfig",
    "IsoIndexQuery",
    "bytes_per_page",
    "default_config",
    "plane_specs",
    "resolve_ctas",
    "validate_config",
    "validate_query",
]
