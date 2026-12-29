# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isoindex)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 IsoIndex two-pass 2-bit sparse attention indexer (QSA and DSA64).

Ported from Antonio Fiumano (@repne)'s ``repne/isoindex`` (Apache-2.0): mean-centered Bures-Wasserstein
gauge, 2+2b (16.5 B/tok) or 2+4b (24.5 B/tok) paged indexer KV pool matching
``b12x``'s 32-group (128-token) compressed page geometry, and pure-CuTeDSL
6-kernel QSA / 7-kernel DSA64 Stage-1 selection + Radix Top-K pipelines.

All workspace storage, device-scoped compilation, and wave/variant selection
are managed through :mod:`b12x.preparation` and :data:`ISOINDEX_TUNING`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="isoindex",
    group="attention",
    api_style="planned",
    entry_points=(
        "Binding",
        "Caps",
        "D_IDX",
        "ISOINDEX_TUNING",
        "IsoIndexConfig",
        "IsoIndexGauge",
        "IsoIndexPagedPool",
        "IsoIndexQuery",
        "PAGE_SIZE_GROUPS",
        "Plan",
        "bind",
        "clear_caches",
        "fit_centered_bures_gauge",
        "is_supported",
        "pack_groups",
        "plan",
        "plane_specs",
        "run",
        "supports",
    ),
    dtypes=("isoindex_2p2b", "isoindex_2p4b"),
    provenance=Provenance(
        repo="https://github.com/repne/isoindex",
        commit="b806670",
        paths=("flashinfer/experimental/b12x/attention/isoindex/",),
    ),
    test_path="tests/experimental/b12x/attention/test_isoindex.py",
    since="1.4.0",
    recipes=("qsa", "dsa"),
    notes=(
        "Pure-CuTeDSL SM120/SM121 two-pass 2-bit sparse attention indexer for "
        "QSA (H=4, K=512) and signed-weight DSA64 (H=64, K=2048) with "
        "Any-Slipper TuningContract over wave multipliers and QSA kernel variants."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        D_IDX,
        ISOINDEX_TUNING,
        PAGE_SIZE_GROUPS,
        Binding,
        Caps,
        IsoIndexConfig,
        IsoIndexGauge,
        IsoIndexPagedPool,
        IsoIndexQuery,
        Plan,
        bind,
        clear_caches,
        fit_centered_bures_gauge,
        is_supported,
        pack_groups,
        plan,
        plane_specs,
        run,
        supports,
    )

install_lazy_api(globals(), META)
