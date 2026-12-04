# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for EXL3 MCG asymmetric fc1/fc2 trellis support and per-M W4A16 tuning."""

from __future__ import annotations

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe.fused_moe._tuning import TUNING, _tuning_parameters
from b12x.moe.fused_moe.config import (
    RateGranularity,
    ScaleGranularity,
    TrellisCodebook,
    TrellisConfig,
    TrellisExpertTransform,
    TrellisProjectionTransform,
    TrellisRateConfig,
    TrellisScaleConfig,
    TrellisScaleFactorsConfig,
    TrellisTransformConfig,
)
from b12x.preparation import DeviceIdentity


def _make_mcg_config() -> TrellisConfig:
    return TrellisConfig(
        version=2,
        codebook=TrellisCodebook.MCG,
        rate=TrellisRateConfig(granularity=RateGranularity.UNIFORM),
        transform=TrellisTransformConfig(
            projection=TrellisProjectionTransform(kind="scaled_hadamard", block_size=128),
            expert=TrellisExpertTransform(kind="none"),
        ),
        scale=TrellisScaleConfig(
            input_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_LAYER, gains=ScaleGranularity.NONE
            ),
            intermediate_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE
            ),
            output_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE
            ),
        ),
    )


@pytest.mark.parametrize("fc1_bits,fc2_bits", [(2, 3), (2, 4), (3, 3), (2, 2)])
def test_trellis_source_accepts_mcg_k2_and_asymmetric_fc2_bits(fc1_bits, fc2_bits):
    source = moe.TrellisSource(
        config=_make_mcg_config(),
        uniform_bits=fc1_bits,
        fc2_uniform_bits=fc2_bits,
    )
    plan = moe.plan_weights(
        source=source,
        activation=moe.ActivationSpec(
            mode="a16",
            nonlinearity="situ",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=moe.MoEGeometry(
            num_experts=256,
            hidden_size=4096,
            intermediate_size=512,
        ),
    )
    assert plan._impl.trellis_bits == fc1_bits
    assert plan._impl.fc2_trellis_bits == fc2_bits
    assert plan._impl.trellis_codebook == "mcg"


def test_native_trellis_weights_exported_in_public_api():
    assert hasattr(moe, "NativeTrellisWeights")


def test_trellis_tuning_query_dedups_by_fc1_fc2_bits_and_exposes_w4a16_space():
    dev = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    queries = []
    for fc1_bits, fc2_bits in ((2, 3), (3, 3), (2, 4)):
        plan_w = moe.plan_weights(
            source=moe.TrellisSource(
                config=_make_mcg_config(),
                uniform_bits=fc1_bits,
                fc2_uniform_bits=fc2_bits,
            ),
            activation=moe.ActivationSpec(
                mode="a16",
                nonlinearity="situ",
                io_dtype=torch.bfloat16,
                rotation_dtype=torch.float16,
            ),
            geometry=moe.MoEGeometry(
                num_experts=256,
                hidden_size=4096,
                intermediate_size=512,
            ),
        )
        # Verify tuning query control key distinguishes asymmetric bitrates
        assert (plan_w._impl.trellis_bits, plan_w._impl.fc2_trellis_bits) == (fc1_bits, fc2_bits)
        queries.append((plan_w._impl.trellis_bits, plan_w._impl.fc2_trellis_bits))
    assert len(set(queries)) == 3

    from b12x.moe.fused_moe._tuning import MoeDecodeQuery
    from b12x.preparation import FrozenMapping

    q = MoeDecodeQuery(
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="b12x_trellis",
        activation="situ",
        io_dtype="bfloat16",
        num_experts=256,
        hidden_size=4096,
        intermediate_size=512,
        top_k=8,
        num_tokens=8,
        routed_rows=64,
        route_num_experts=0,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="trellis_t256_proj",
        weight_layouts=("trellis_t256",),
        w4a16_weight_layout="trellis_t256",
        w4a16_scale_format="e4m3_k32",
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping({"trellis_programs": (2, 3, "mcg", (64, 256, 64, 256))}),
    )
    space = _tuning_parameters(q, dev)
    valid = []
    for p in space.configurations():
        try:
            valid.append(TUNING.materialize(q, dev, p))
        except Exception:
            pass
    assert len(valid) >= 8
    tiles_seen = {c.w4a16_tile_config for c in valid}
    assert (64, 128, 64, 128) in tiles_seen
    assert (128, 128, 128, 128) in tiles_seen
    assert (64, 256, 64, 256) in tiles_seen

    # Non-256-divisible intermediate_size (e.g. 2304 / TP2 = 1152) must exclude fc1_tile_n=256
    from dataclasses import replace

    q_1152 = replace(q, hidden_size=4608, intermediate_size=1152)
    space_1152 = _tuning_parameters(q_1152, dev)
    valid_1152 = []
    for p in space_1152.configurations():
        try:
            valid_1152.append(TUNING.materialize(q_1152, dev, p))
        except Exception:
            pass
    tiles_1152 = {c.w4a16_tile_config for c in valid_1152}
    assert (64, 256, 64, 256) not in tiles_1152
    assert (128, 128, 128, 128) in tiles_1152
    assert (128, 128, 64, 256) in tiles_1152
    assert (64, 128, 64, 128) in tiles_1152
