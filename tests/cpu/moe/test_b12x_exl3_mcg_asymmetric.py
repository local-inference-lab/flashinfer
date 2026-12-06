# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for EXL3 MCG asymmetric fc1/fc2 trellis support, MXFP8 prefill contracts, and per-M W4A16 tuning."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe._shared.kernels.exl3_mcg_mxfp8 import (
    carve_exl3_mcg_mxfp8_buffers,
    exl3_mcg_mxfp8_eligible,
    exl3_mcg_mxfp8_geometry,
    exl3_mcg_mxfp8_scratch_nbytes,
    run_exl3_mcg_mxfp8_prefill,
)
from b12x.moe.fused_moe._preparation import (
    ExecutionCapacity,
    RoutingSpec,
    _control_snapshot,
    _lower_caps,
    _query,
)
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    _tuning_parameters,
)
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
from b12x.moe.fused_moe.trellis import prepare_trellis_weights
from b12x.preparation import DeviceIdentity, FrozenMapping


def _make_mcg_config(
    *,
    input_vectors: ScaleGranularity = ScaleGranularity.PER_LAYER,
    input_gains: ScaleGranularity = ScaleGranularity.NONE,
) -> TrellisConfig:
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
                vectors=input_vectors, gains=input_gains
            ),
            intermediate_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE
            ),
            output_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE
            ),
        ),
    )


def _make_plan(
    *,
    fc1_bits: int = 2,
    fc2_bits: int | None = 3,
    input_vectors: ScaleGranularity = ScaleGranularity.PER_LAYER,
    input_gains: ScaleGranularity = ScaleGranularity.NONE,
):
    return moe.plan_weights(
        source=moe.TrellisSource(
            config=_make_mcg_config(
                input_vectors=input_vectors, input_gains=input_gains
            ),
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


@pytest.mark.parametrize("fc1_bits,fc2_bits", [(2, 3), (2, 4), (3, 3), (2, 2)])
def test_trellis_source_accepts_mcg_k2_and_asymmetric_fc2_bits(fc1_bits, fc2_bits):
    plan = _make_plan(fc1_bits=fc1_bits, fc2_bits=fc2_bits)
    assert plan._impl.trellis_bits == fc1_bits
    assert plan._impl.fc2_trellis_bits == fc2_bits
    assert plan._impl.trellis_codebook == "mcg"
    assert plan._impl.trellis_shared_input_scales is True


def test_trellis_shared_input_scales_tracks_config_granularity():
    shared_plan = _make_plan(
        input_vectors=ScaleGranularity.PER_LAYER,
        input_gains=ScaleGranularity.NONE,
    )
    per_expert_plan = _make_plan(
        input_vectors=ScaleGranularity.PER_EXPERT,
        input_gains=ScaleGranularity.NONE,
    )
    assert shared_plan._impl.trellis_shared_input_scales is True
    assert per_expert_plan._impl.trellis_shared_input_scales is False


def test_native_trellis_weights_exported_and_validated():
    assert hasattr(moe, "NativeTrellisWeights")
    t = torch.zeros(4, dtype=torch.int16)
    f = torch.zeros(4, dtype=torch.float16)
    weights = moe.NativeTrellisWeights(
        w13=t,
        w2=t,
        gate_suh=f,
        up_suh=f,
        intermediate_rotations=f,
        down_svh=f,
    )
    assert weights.w13 is t
    assert weights.down_svh is f

    with pytest.raises(TypeError, match="w13"):
        moe.NativeTrellisWeights(
            w13="not-a-tensor",  # type: ignore[arg-type]
            w2=t,
            gate_suh=f,
            up_suh=f,
            intermediate_rotations=f,
            down_svh=f,
        )
    with pytest.raises(TypeError, match="down_svh"):
        moe.NativeTrellisWeights(
            w13=t,
            w2=t,
            gate_suh=f,
            up_suh=f,
            intermediate_rotations=f,
            down_svh=None,  # type: ignore[arg-type]
        )


def test_prepare_trellis_weights_rejects_asymmetric_fc2_uniform_bits():
    source = moe.TrellisSource(
        config=_make_mcg_config(),
        uniform_bits=2,
        fc2_uniform_bits=3,
    )
    t = torch.zeros((1, 1), dtype=torch.uint8)
    r = torch.zeros((1,), dtype=torch.uint8)
    sf = moe.ScaleFactors(vectors=torch.zeros(1, dtype=torch.float16))
    weights = moe.TrellisWeights(
        codes=t,
        rate=r,
        input_scales=sf,
        intermediate_scales=sf,
        output_scales=sf,
    )
    with pytest.raises(NotImplementedError, match="NativeTrellisWeights"):
        prepare_trellis_weights(
            source,
            weights,
            activation="situ",
            params_dtype=torch.bfloat16,
            num_experts=1,
            hidden_size=128,
            intermediate_size=128,
        )


def test_query_propagates_trellis_programs_and_lower_caps_w4a16_cap_guard():
    controls = _control_snapshot()
    assert "exl3_mcg_mxfp8_prefill" in controls

    shared_plan = _make_plan(fc1_bits=2, fc2_bits=3)
    experts = SimpleNamespace(
        plan=shared_plan,
        num_experts=256,
        hidden_size=4096,
        intermediate_size=512,
        device=torch.device("cpu"),
        _impl=SimpleNamespace(w1_alphas=torch.ones(256)),
    )
    capacity = ExecutionCapacity(max_tokens=512, top_k=8)
    routing = RoutingSpec()
    q = _query(
        experts,  # type: ignore[arg-type]
        capacity,
        512,
        routing,
        controls,
        FrozenMapping({}),
    )
    assert q.controls["trellis_programs"] == (
        2,
        3,
        "mcg",
        shared_plan._impl.trellis_tile_config,
    )
    cfg = MoeDecodeConfig(
        backend="w4a16",
        route_planner="packed",
        max_active_clusters=None,
    )
    caps_shared = _lower_caps(q, cfg, shared_plan._impl, torch.device("cpu"))
    assert caps_shared.exl3_mcg_mxfp8_prefill is bool(
        controls["exl3_mcg_mxfp8_prefill"]
    )
    assert caps_shared.exl3_mcg_mxfp8_cap_w4a16 is True

    # Per-expert input scales or partial routed experts must NOT enable the 255-token W4A16 cap.
    per_expert_plan = _make_plan(
        fc1_bits=2,
        fc2_bits=3,
        input_vectors=ScaleGranularity.PER_EXPERT,
    )
    caps_per_expert = _lower_caps(q, cfg, per_expert_plan._impl, torch.device("cpu"))
    assert caps_per_expert.exl3_mcg_mxfp8_cap_w4a16 is False

    q_partial = replace(q, route_num_experts=128)
    caps_partial = _lower_caps(q_partial, cfg, shared_plan._impl, torch.device("cpu"))
    assert caps_partial.exl3_mcg_mxfp8_cap_w4a16 is False


def test_trellis_tuning_query_dedups_by_fc1_fc2_bits_and_exposes_w4a16_space():
    dev = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    queries = []
    for fc1_bits, fc2_bits in ((2, 3), (3, 3), (2, 4)):
        plan_w = _make_plan(fc1_bits=fc1_bits, fc2_bits=fc2_bits)
        assert (plan_w._impl.trellis_bits, plan_w._impl.fc2_trellis_bits) == (
            fc1_bits,
            fc2_bits,
        )
        queries.append((plan_w._impl.trellis_bits, plan_w._impl.fc2_trellis_bits))
    assert len(set(queries)) == 3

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
        controls=FrozenMapping(
            {"trellis_programs": (2, 3, "mcg", (64, 256, 64, 256))}
        ),
    )
    space = _tuning_parameters(q, dev)
    valid = []
    for p in space.configurations():
        try:
            valid.append(TUNING.materialize(q, dev, p))
        except ValueError:
            pass
    assert len(valid) >= 8
    tiles_seen = {c.w4a16_tile_config for c in valid}
    assert (64, 128, 64, 128) in tiles_seen
    assert (128, 128, 128, 128) in tiles_seen
    assert (64, 256, 64, 256) in tiles_seen

    # 2-bit lut_e4m3 on either fc1 or fc2 must exclude the W4A16 tile-config search space;
    # 3-bit lut_e4m3 on both retains it.
    q_fc2_2b = replace(
        q,
        controls=FrozenMapping(
            {"trellis_programs": (3, 2, "lut_e4m3", (64, 256, 64, 256))}
        ),
    )
    tiles_fc2_2b = set()
    for p in _tuning_parameters(q_fc2_2b, dev).configurations():
        try:
            tiles_fc2_2b.add(TUNING.materialize(q_fc2_2b, dev, p).w4a16_tile_config)
        except ValueError:
            pass
    assert tiles_fc2_2b == {None}

    q_3b_lut = replace(
        q,
        controls=FrozenMapping(
            {"trellis_programs": (3, 3, "lut_e4m3", (64, 256, 64, 256))}
        ),
    )
    tiles_3b_lut = set()
    for p in _tuning_parameters(q_3b_lut, dev).configurations():
        try:
            tiles_3b_lut.add(TUNING.materialize(q_3b_lut, dev, p).w4a16_tile_config)
        except ValueError:
            pass
    assert (64, 256, 64, 256) in tiles_3b_lut

    # Non-256-divisible intermediate_size (e.g. 2304 / TP2 = 1152) must exclude fc1_tile_n=256
    q_1152 = replace(q, hidden_size=4608, intermediate_size=1152)
    space_1152 = _tuning_parameters(q_1152, dev)
    valid_1152 = []
    for p in space_1152.configurations():
        try:
            valid_1152.append(TUNING.materialize(q_1152, dev, p))
        except ValueError:
            pass
    tiles_1152 = {c.w4a16_tile_config for c in valid_1152}
    assert (64, 256, 64, 256) not in tiles_1152
    assert (128, 128, 128, 128) in tiles_1152
    assert (128, 128, 64, 256) in tiles_1152
    assert (64, 128, 64, 128) in tiles_1152


def test_exl3_mcg_mxfp8_eligibility_and_buffer_carving():
    base = dict(
        quant_mode="w4a16",
        full_rotation=True,
        trellis_codebook="mcg",
        intermediate_hadamard=False,
        projection_mixed_trellis=False,
        trellis_pair_kinds=None,
        trellis_bits=2,
        fc2_trellis_bits=3,
        activation="situ",
        hidden_size=4608,
        intermediate_size=1152,
        capacity_tokens=512,
        raw_routes=False,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        dtype=torch.bfloat16,
        enabled=True,
    )
    assert exl3_mcg_mxfp8_eligible(**base) is True
    assert exl3_mcg_mxfp8_eligible(**{**base, "enabled": False}) is False
    assert exl3_mcg_mxfp8_eligible(**{**base, "fc2_trellis_bits": 4}) is True
    assert exl3_mcg_mxfp8_eligible(**{**base, "fc2_trellis_bits": 5}) is False
    assert exl3_mcg_mxfp8_eligible(**{**base, "dtype": torch.float16}) is False
    assert exl3_mcg_mxfp8_eligible(**{**base, "hidden_size": 4000}) is False
    assert exl3_mcg_mxfp8_eligible(**{**base, "capacity_tokens": 255}) is False
    assert exl3_mcg_mxfp8_eligible(**{**base, "capacity_tokens": 256}) is True

    phys_tiles, rows_padded, max_tasks = exl3_mcg_mxfp8_geometry(
        max_tokens=256,
        num_experts=64,
        intermediate_size=256,
        top_k=4,
    )
    assert phys_tiles == 64 + (256 * 4 + 63) // 64
    assert rows_padded == phys_tiles * 64
    assert max_tasks == phys_tiles * (256 // 128)
    nbytes = exl3_mcg_mxfp8_scratch_nbytes(
        max_tokens=256,
        num_experts=64,
        hidden_size=1024,
        intermediate_size=256,
        top_k=4,
    )
    assert nbytes > 0
    scratch = torch.empty(nbytes, dtype=torch.uint8)
    ones = torch.ones(1, dtype=torch.float32)
    bufs = carve_exl3_mcg_mxfp8_buffers(
        scratch,
        ones=ones,
        max_tokens=256,
        num_experts=64,
        hidden_size=1024,
        intermediate_size=256,
        top_k=4,
    )
    assert bufs.phys_tiles == phys_tiles
    assert bufs.rows_padded == rows_padded
    assert bufs.max_tasks == max_tasks
    base_ptr = scratch.data_ptr()
    # Verify non-overlapping storage ranges for all distinct top-level carved regions.
    tensors = [
        bufs.x_rot,
        bufs.packed_a,
        bufs.scale_flat,
        bufs.intermediate_u32,
        bufs.ctrl_zero_region,
        bufs.dummy_w13,
        bufs.dummy_w2,
    ]
    ranges = sorted(
        (t.data_ptr() - base_ptr, t.data_ptr() - base_ptr + t.numel() * t.element_size())
        for t in tensors
    )
    for (s0, e0), (s1, e1) in zip(ranges, ranges[1:]):
        assert e0 <= s1, f"overlapping carved buffers: {(s0, e0)} vs {(s1, e1)}"
    assert ranges[-1][1] <= nbytes

    # Verify sub-views inside ctrl_zero_region stay inside its bounds and do not overlap.
    ctrl_start = bufs.ctrl_zero_region.data_ptr() - base_ptr
    ctrl_end = ctrl_start + bufs.ctrl_zero_region.numel()
    ctrl_subs = sorted(
        (t.data_ptr() - base_ptr, t.data_ptr() - base_ptr + t.numel() * t.element_size())
        for t in (
            bufs.barrier_count,
            bufs.barrier_epoch,
            bufs.token_map,
            bufs.token_weights,
            bufs.sentinel_u32,
        )
    )
    assert ctrl_subs[0][0] >= ctrl_start and ctrl_subs[-1][1] <= ctrl_end
    for (s0, e0), (s1, e1) in zip(ctrl_subs, ctrl_subs[1:]):
        assert e0 <= s1, f"overlapping ctrl sub-buffers: {(s0, e0)} vs {(s1, e1)}"

    with pytest.raises(RuntimeError, match="too small"):
        carve_exl3_mcg_mxfp8_buffers(
            scratch[:-1],
            ones=ones,
            max_tokens=256,
            num_experts=64,
            hidden_size=1024,
            intermediate_size=256,
            top_k=4,
        )

    # Non-BF16 output must raise TypeError rather than silently leaving output unpopulated.
    with pytest.raises(TypeError, match="bfloat16"):
        run_exl3_mcg_mxfp8_prefill(
            launches=SimpleNamespace(),  # type: ignore[arg-type]
            buffers=bufs,
            x=torch.zeros((256, 1024), dtype=torch.bfloat16),
            w13_flat=torch.zeros(1, dtype=torch.int32),
            w2_flat=torch.zeros(1, dtype=torch.int32),
            gate_suh=torch.zeros(1024, dtype=torch.bfloat16),
            intermediate_rotations=torch.zeros(1, dtype=torch.bfloat16),
            down_svh=torch.zeros(1024, dtype=torch.bfloat16),
            topk_ids=torch.zeros(256 * 4, dtype=torch.int32),
            topk_weights=torch.zeros(256 * 4, dtype=torch.float32),
            output=torch.zeros((256, 1024), dtype=torch.float32),
        )

    # Zero-token prefill returns output immediately without touching CUDA streams or kernels.
    empty_out = torch.zeros((0, 1024), dtype=torch.bfloat16)
    got_empty = run_exl3_mcg_mxfp8_prefill(
        launches=SimpleNamespace(),  # type: ignore[arg-type]
        buffers=bufs,
        x=torch.zeros((0, 1024), dtype=torch.bfloat16),
        w13_flat=torch.zeros(1, dtype=torch.int32),
        w2_flat=torch.zeros(1, dtype=torch.int32),
        gate_suh=torch.zeros(1024, dtype=torch.bfloat16),
        intermediate_rotations=torch.zeros(1, dtype=torch.bfloat16),
        down_svh=torch.zeros(1024, dtype=torch.bfloat16),
        topk_ids=torch.zeros(0, dtype=torch.int32),
        topk_weights=torch.zeros(0, dtype=torch.float32),
        output=empty_out,
    )
    assert got_empty is empty_out


def test_dynamic_kernel_backend_rejects_monolithic_mcg_and_asymmetric_fc2() -> None:
    from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend

    with pytest.raises(ValueError, match="split-materialized"):
        MoEDynamicKernelBackend(
            sf_vec_size=32,
            mma_tiler_mn=(16, 128),
            quant_recipe="w4a8_trellis",
            w4a8_repacked=True,
            trellis_bits=3,
            trellis_codebook="mcg",
            materialize_intermediate=False,
        )

    with pytest.raises(ValueError, match="asymmetric fc2_trellis_bits"):
        MoEDynamicKernelBackend(
            sf_vec_size=32,
            mma_tiler_mn=(16, 128),
            quant_recipe="w4a8_trellis",
            w4a8_repacked=True,
            trellis_bits=3,
            fc2_trellis_bits=2,
            trellis_codebook="lut_e4m3",
            materialize_intermediate=False,
        )


def test_trellis_codebook_bounds_and_non_trellis_shared_scales_guard() -> None:
    from b12x.moe._shared.trellis_codebooks import validate_codebook_bits

    with pytest.raises(ValueError, match="2\\.\\.6"):
        validate_codebook_bits("mcg", 7)

    nvfp4_plan = moe.plan_weights(
        source=moe.PackedSource(format=moe.PackedSourceFormat.MODELOPT_NVFP4),
        activation=moe.ActivationSpec(
            mode="a4",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
        ),
        geometry=moe.MoEGeometry(
            num_experts=8,
            hidden_size=512,
            intermediate_size=256,
        ),
    )
    with pytest.raises(ValueError, match="trellis source format"):
        replace(nvfp4_plan._impl, trellis_shared_input_scales=True)
