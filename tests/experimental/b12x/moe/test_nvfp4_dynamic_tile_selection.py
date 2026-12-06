from __future__ import annotations

import pytest


def test_gb10_dynamic_nvfp4_caps_tile_m_at_64(monkeypatch: pytest.MonkeyPatch) -> None:
    impl = pytest.importorskip("b12x.moe.fused_moe._impl")
    monkeypatch.setattr(impl, "_dynamic_tile_mn_override", lambda: None)
    select = impl._select_dynamic_tile_mn

    # SM121 (GB10) caps gated NVFP4 at M64 while SM120 still escalates to M128.
    assert select(
        8192 * 10,
        640,
        "nvfp4",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 1),
    ) == (64, 128)
    assert select(
        8192 * 10,
        640,
        "nvfp4",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 0),
    ) == (128, 128)

    # Lower NVFP4 density boundaries remain unchanged on SM121.
    assert select(
        14 * 512,
        640,
        "nvfp4",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 1),
    ) == (16, 128)
    assert select(
        35 * 512,
        640,
        "nvfp4",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 1),
    ) == (32, 128)
    assert select(
        36 * 512,
        640,
        "nvfp4",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 1),
    ) == (64, 128)

    # Mid-atom gate-boundary guard still downgrades capped M64 to M32 when
    # separate_w13_halves is false, and keeps M64 when separate_w13_halves is true.
    assert select(
        96 * 512,
        192,
        "nvfp4",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 1),
        separate_w13_halves=False,
    ) == (32, 128)
    assert select(
        96 * 512,
        192,
        "nvfp4",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 1),
        separate_w13_halves=True,
    ) == (64, 128)

    # Ungated relu2, w4a8_mx, non-NVFP4, and explicit planned_tile_m are untouched.
    assert select(
        8192 * 10,
        640,
        "nvfp4",
        num_experts=512,
        activation="relu2",
        compute_capability=(12, 1),
    ) == (128, 128)
    assert select(
        8192 * 6,
        1024,
        "w4a8_mx",
        num_experts=256,
        activation="silu",
        compute_capability=(12, 1),
    ) == (32, 128)
    assert select(
        8192 * 10,
        640,
        "w8a8_mx",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 1),
    ) == (128, 128)
    assert select(
        8192 * 10,
        640,
        "w6a8_mx",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 1),
    ) == (128, 128)
    assert select(
        8192 * 10,
        640,
        "nvfp4",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 1),
        planned_tile_m=128,
    ) == (128, 128)

    # Implicit device capability lookup resolves SM121 vs SM120 identically.
    monkeypatch.setattr(impl, "_current_compute_capability", lambda: (12, 1))
    assert select(
        8192 * 10,
        640,
        "nvfp4",
        num_experts=512,
        activation="silu",
    ) == (64, 128)
    monkeypatch.setattr(impl, "_current_compute_capability", lambda: (12, 0))
    assert select(
        8192 * 10,
        640,
        "nvfp4",
        num_experts=512,
        activation="silu",
    ) == (128, 128)
