"""SM121 compact W4A8-MX default search pruning, audit reachability, and arch isolation."""

from __future__ import annotations

from dataclasses import replace

import pytest

from b12x.moe.fused_moe._tuning import (
    TUNING,
    validate_moe_decode_config,
)
from b12x.preparation import FrozenMapping
from b12x.preparation.types import DeviceIdentity
from tests.experimental.b12x.moe.test_sm121_w4a8_mx_m128_defaults import _make_query

_SM121 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA GB10",
    compute_capability=(12, 1),
    sm_count=48,
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    compute_capability=(12, 0),
    sm_count=188,
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA B300",
    compute_capability=(10, 3),
    sm_count=148,
)


def test_sm121_compact_w4a8_candidate_contract_version() -> None:
    assert TUNING.candidate_contract_version == 95


@pytest.mark.parametrize(
    "num_experts,hidden_size,intermediate_size,top_k",
    (
        (128, 4096, 1536, 8),
        (128, 4096, 768, 8),
        (256, 7168, 2048, 8),
    ),
)
@pytest.mark.parametrize("num_tokens", (128, 256, 512, 1024, 2048, 4096))
@pytest.mark.parametrize("prequantized_input", (False, True))
def test_sm121_compact_w4a8_preserves_defaults_and_effort_hierarchy(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    prequantized_input: bool,
) -> None:
    q_def = _make_query(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        prequantized_input=prequantized_input,
        autotune_effort="default",
    )
    default_cfg = TUNING.default_config(q_def, _SM121)
    validate_moe_decode_config(q_def, default_cfg, _SM121)

    off_set = {
        c for _, c in TUNING.choices(replace(q_def, autotune_effort="off"), _SM121)
    }
    def_set = {c for _, c in TUNING.choices(q_def, _SM121)}
    aud_set = {
        c for _, c in TUNING.choices(replace(q_def, autotune_effort="audit"), _SM121)
    }

    assert off_set == {default_cfg}
    assert default_cfg in def_set
    assert off_set <= def_set <= aud_set

    if num_tokens >= 128 and default_cfg.dynamic_tile_m in {32, 128}:
        def_tiles = {c.dynamic_tile_m for c in def_set if c.backend == "dynamic"}
        assert 16 not in def_tiles
        assert 64 not in def_tiles
        if num_tokens > 2048 and default_cfg.dynamic_tile_m == 128:
            assert def_tiles == {128}
        assert all(
            not c.split_phase_pdl
            for c in def_set
            if c.backend == "dynamic" and c.dynamic_tile_m == 128
        )
        # Audit effort restores all legal tiles.
        aud_tiles = {c.dynamic_tile_m for c in aud_set if c.backend == "dynamic"}
        expected_aud = {32, 64, 128} if prequantized_input else {16, 32, 64, 128}
        assert expected_aud <= aud_tiles


def test_sm121_compact_w4a8_reduces_m4096_prequant_candidates_to_8() -> None:
    q = _make_query(
        num_experts=128,
        hidden_size=4096,
        intermediate_size=1536,
        top_k=8,
        num_tokens=4096,
        prequantized_input=True,
        autotune_effort="default",
    )
    def_cands = [c for _, c in TUNING.choices(q, _SM121)]
    aud_cands = [
        c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), _SM121)
    ]
    assert len(def_cands) == 8
    assert len(aud_cands) > len(def_cands)
    assert {c.dynamic_tile_m for c in def_cands} == {128}
    assert all(not c.split_phase_pdl for c in def_cands)


def test_sm121_compact_w4a8_respects_pinned_tile_control() -> None:
    q = _make_query(
        num_experts=128,
        hidden_size=4096,
        intermediate_size=1536,
        top_k=8,
        num_tokens=4096,
        prequantized_input=True,
        autotune_effort="default",
        controls=FrozenMapping({"dynamic_tile_mn": (64, 128)}),
    )
    def_cands = [c for _, c in TUNING.choices(q, _SM121)]
    assert def_cands
    assert 64 in {c.dynamic_tile_m for c in def_cands}


@pytest.mark.parametrize("device", (_SM120, _SM103))
def test_non_sm121_defaults_and_choices_unaffected(device: DeviceIdentity) -> None:
    q = _make_query(
        num_experts=128,
        hidden_size=4096,
        intermediate_size=1536,
        top_k=8,
        num_tokens=4096,
        prequantized_input=True,
        autotune_effort="default",
    )
    default_cfg = TUNING.default_config(q, device)
    choices = {c for _, c in TUNING.choices(q, device)}
    assert default_cfg in choices
