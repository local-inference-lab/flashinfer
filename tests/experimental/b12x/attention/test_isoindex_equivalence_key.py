# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Equivalence-key soundness and deduplication tests for ``attention.isoindex``."""

from __future__ import annotations

import itertools
import subprocess
import sys

import pytest

from b12x.attention.isoindex._tuning import (
    FLT_WAVE_MULTS,
    ISOINDEX_TUNING,
    LSB_BITS,
    P1_WAVE_MULTS,
    REF_WAVE_MULTS,
    IsoIndexConfig,
    IsoIndexQuery,
    _equivalence_key,
    default_config,
    resolve_ctas,
    validate_config,
)
from b12x.preparation import DetectedDevice, DeviceIdentity


def _identity(sm_count: int, cc: tuple[int, int] | None = None) -> DeviceIdentity:
    cap = cc if cc is not None else ((12, 1) if sm_count <= 48 else (12, 0))
    name = "NVIDIA GB10" if cap == (12, 1) else "NVIDIA GeForce RTX 5090"
    return DeviceIdentity("nvidia", cap, sm_count, name)


def _detected(sm_count: int, cc: tuple[int, int] | None = None) -> DetectedDevice:
    return DetectedDevice(0, _identity(sm_count, cc))


def _sampled_groups(max_groups: int) -> tuple[int, ...]:
    """Cover small boundaries, span edges (32/64/128/256/1024), and ``max_groups``."""
    pts = {1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025}
    pts.update(
        max(1, min(max_groups, max_groups // d)) for d in (1, 2, 3, 4, 8, 16, 32, 64)
    )
    pts.add(max_groups)
    return tuple(sorted(g for g in pts if 1 <= g <= max_groups))


@pytest.mark.parametrize("sm_count", [1, 16, 40, 44, 48, 170, 188])
@pytest.mark.parametrize("max_batch", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("max_groups", [64, 512, 4096, 8192, 16384, 32768])
@pytest.mark.parametrize(
    ("variant", "heads", "group_size", "budget", "lsb_bits", "signed"),
    [
        ("qsa", 4, 4, 512, 4, False),
        ("qsa", 4, 4, 512, 2, False),
        ("dsa", 4, 4, 512, 4, False),
        ("dsa", 64, 1, 2048, 2, True),
    ],
)
def test_isoindex_equivalence_key_sound_for_all_runtime_batch_and_groups(
    sm_count: int,
    max_batch: int,
    max_groups: int,
    variant: str,
    heads: int,
    group_size: int,
    budget: int,
    lsb_bits: int,
    signed: bool,
) -> None:
    """Configs with equal equivalence_key must resolve identical CTAs for all (b, g)."""
    dev = _identity(sm_count)
    query = IsoIndexQuery(
        variant=variant,
        num_index_heads=heads,
        group_size=group_size,
        budget_groups=budget,
        lsb_bits=lsb_bits,
        max_batch=max_batch,
        max_groups=max_groups,
        signed_weights=signed,
        autotune_effort="audit",
    )
    by_key: dict[tuple[object, ...], list[IsoIndexConfig]] = {}
    for p1, flt, ref, quad, vec4, nc in itertools.product(
        P1_WAVE_MULTS,
        FLT_WAVE_MULTS,
        REF_WAVE_MULTS,
        (False, True),
        (False, True),
        (False, True),
    ):
        cfg = IsoIndexConfig(
            p1_wave_mult=p1,
            flt_wave_mult=flt,
            ref_wave_mult=ref,
            pass1_quad=quad,
            filter_vec4=vec4,
            refine_cache_nc=nc,
        )
        try:
            validate_config(query, cfg, dev)
        except ValueError:
            continue
        key = _equivalence_key(query, dev, cfg)
        by_key.setdefault(key, []).append(cfg)

    groups_sample = _sampled_groups(max_groups)
    for configs in by_key.values():
        if len(configs) <= 1:
            continue
        rep = configs[0]
        for other in configs[1:]:
            assert other.pass1_quad == rep.pass1_quad
            assert other.filter_vec4 == rep.filter_vec4
            assert other.refine_cache_nc == rep.refine_cache_nc
            for b in range(1, max_batch + 1):
                for g in groups_sample:
                    assert resolve_ctas(
                        variant=variant,
                        batch=b,
                        max_groups=g,
                        num_sms=sm_count,
                        config=rep,
                        num_index_heads=heads,
                        lsb_bits=lsb_bits,
                    ) == resolve_ctas(
                        variant=variant,
                        batch=b,
                        max_groups=g,
                        num_sms=sm_count,
                        config=other,
                        num_index_heads=heads,
                        lsb_bits=lsb_bits,
                    )


@pytest.mark.parametrize(
    ("variant", "max_batch", "max_groups", "sm_count", "effort", "expected_count"),
    [
        # SM121 (48 SMs)
        ("dsa", 1, 4096, 48, "default", 2),
        ("dsa", 1, 4096, 48, "audit", 2),
        ("dsa", 1, 16384, 48, "default", 4),
        ("dsa", 1, 16384, 48, "audit", 6),
        ("qsa", 1, 4096, 48, "default", 4),
        ("qsa", 1, 4096, 48, "audit", 4),
        ("qsa", 4, 8192, 48, "default", 32),
        ("qsa", 4, 8192, 48, "audit", 90),
        ("qsa", 16, 32768, 48, "default", 48),
        ("qsa", 16, 32768, 48, "audit", 288),
        # SM120 (170 SMs)
        ("dsa", 1, 4096, 170, "default", 1),
        ("dsa", 1, 4096, 170, "audit", 1),
        ("qsa", 1, 4096, 170, "default", 4),
        ("qsa", 1, 4096, 170, "audit", 4),
        ("qsa", 4, 8192, 170, "default", 32),
        ("qsa", 4, 8192, 170, "audit", 32),
    ],
)
def test_isoindex_candidate_deduplication_counts(
    variant: str,
    max_batch: int,
    max_groups: int,
    sm_count: int,
    effort: str,
    expected_count: int,
) -> None:
    query = IsoIndexQuery(
        variant=variant,
        max_batch=max_batch,
        max_groups=max_groups,
        autotune_effort=effort,
    )
    for dev in (_identity(sm_count), _detected(sm_count)):
        plan = ISOINDEX_TUNING.eligible_plan(query, dev)
        assert len(plan.candidates) == expected_count
        configs = tuple(cfg for _, cfg in plan.candidates)
        assert default_config(query, dev) in configs
        # Verify audit retains the full legal domain in ParameterSpace.knobs.
        if effort == "audit":
            domains = {k.name: set(k.values) for k in plan.space.knobs}
            assert domains["p1_wave_mult"] == set(P1_WAVE_MULTS)
            assert domains["flt_wave_mult"] == set(FLT_WAVE_MULTS)
            assert domains["ref_wave_mult"] == set(REF_WAVE_MULTS)


def test_isoindex_equivalence_key_does_not_collapse_when_device_unknown() -> None:
    query = IsoIndexQuery(
        variant="qsa",
        max_batch=1,
        max_groups=4096,
        autotune_effort="audit",
    )
    for dev in (None, DetectedDevice(None, None)):
        plan = ISOINDEX_TUNING.eligible_plan(query, dev)
        # 4 * 3 * 3 * 1 (pass1_quad=False for max_batch=1) * 2 * 2 = 144.
        assert len(plan.candidates) == 144
        assert default_config(query, dev) in tuple(cfg for _, cfg in plan.candidates)


def test_isoindex_equivalence_key_does_not_collapse_unsaturating_multipliers() -> None:
    """Multipliers that can diverge at smaller runtime batch must remain distinct."""
    # With sm_count=48, max_batch=16, max_groups=4096, dsa:
    # p1_cap = 32, p1_batch = 16 -> p1_cap * p1_batch = 512 > 6 * 48 = 288.
    # At b=16: mult=2 -> 6 CTAs, mult=3 -> 9 CTAs (distinct).
    # Even if two multipliers both floored to 1 at huge batch, at b=1 they diverge.
    dev = _identity(48)
    query = IsoIndexQuery(
        variant="dsa",
        max_batch=128,
        max_groups=4096,
        autotune_effort="audit",
    )
    c2 = IsoIndexConfig(p1_wave_mult=2, flt_wave_mult=2, ref_wave_mult=4)
    c3 = IsoIndexConfig(p1_wave_mult=3, flt_wave_mult=2, ref_wave_mult=4)
    assert _equivalence_key(query, dev, c2) != _equivalence_key(query, dev, c3)
    # At b=128: (2*48)//128=0 -> 1, (3*48)//128=1 -> 1, but at b=16 they diverge (6 vs 9).
    assert resolve_ctas(
        variant="dsa", batch=16, max_groups=4096, num_sms=48, config=c2
    ) != resolve_ctas(variant="dsa", batch=16, max_groups=4096, num_sms=48, config=c3)


@pytest.mark.parametrize("sm_count", [40, 48, 170, 188])
@pytest.mark.parametrize("max_batch", [1, 4, 16])
@pytest.mark.parametrize("max_groups", [512, 4096, 8192, 16384, 32768])
@pytest.mark.parametrize("variant", ["qsa", "dsa"])
def test_isoindex_effort_monotonicity_with_equivalence_key(
    sm_count: int,
    max_batch: int,
    max_groups: int,
    variant: str,
) -> None:
    dev = _detected(sm_count)
    by_effort = {}
    for effort in ("off", "default", "audit"):
        q = IsoIndexQuery(
            variant=variant,
            max_batch=max_batch,
            max_groups=max_groups,
            autotune_effort=effort,
        )
        cands = tuple(cfg for _, cfg in ISOINDEX_TUNING.choices(q, dev))
        assert default_config(q, dev) in cands
        by_effort[effort] = set(cands)
    assert by_effort["off"] <= by_effort["default"] <= by_effort["audit"]


def test_isoindex_tuning_import_remains_cutlass_free() -> None:
    script = (
        "import sys; "
        "sys.modules['cutlass'] = None; "
        "from b12x.attention.isoindex._tuning import ISOINDEX_TUNING, IsoIndexQuery; "
        "from b12x.preparation import DeviceIdentity; "
        "dev = DeviceIdentity('nvidia', (12, 1), 48, 'NVIDIA GB10'); "
        "q = IsoIndexQuery(variant='qsa', max_batch=1, max_groups=4096, autotune_effort='default'); "
        "assert len(ISOINDEX_TUNING.eligible_plan(q, dev).candidates) == 4; "
        "assert len(ISOINDEX_TUNING.source_fingerprint) == 64"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (proc.stderr, proc.stdout)
