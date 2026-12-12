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


def test_query_propagates_trellis_programs_and_lower_caps_w4a16_cap_guard(
    monkeypatch: pytest.MonkeyPatch,
):
    from b12x.moe.fused_moe._impl import plan_b12x_fp4_moe_weights, plan_tp_moe_scratch
    from b12x.moe.fused_moe._preparation import _weight_payload, variant_for

    controls = _control_snapshot()
    assert "exl3_mcg_mxfp8_prefill" in controls
    assert "exl3_mcg_mxfp8_cap_w4a16" in controls
    # Default preparation retains full W4A16 fallback capacity unless opted in.
    assert controls["exl3_mcg_mxfp8_cap_w4a16"] is False

    shared_plan = _make_plan(fc1_bits=2, fc2_bits=3)
    suh_shared = torch.ones(4096, dtype=torch.float16)
    shared_rep = SimpleNamespace(
        gate_suh=suh_shared,
        up_suh=suh_shared,
        trellis=SimpleNamespace(shared_gate_up_suh=True),
    )
    experts = SimpleNamespace(
        plan=shared_plan,
        num_experts=256,
        hidden_size=4096,
        intermediate_size=512,
        device=torch.device("cpu"),
        _impl=SimpleNamespace(
            w1_alphas=torch.ones(256),
            representation_for=lambda mode: shared_rep if mode == "w4a16" else None,
        ),
    )
    capacity = ExecutionCapacity(max_tokens=2048, top_k=8)
    routing = RoutingSpec()
    q_default = _query(
        experts,  # type: ignore[arg-type]
        capacity,
        2048,
        routing,
        controls,
        FrozenMapping({}),
    )
    assert q_default.controls["trellis_programs"] == (
        2,
        3,
        "mcg",
        shared_plan._impl.trellis_tile_config,
        "uniform",
    )
    cfg = MoeDecodeConfig(
        backend="w4a16",
        route_planner="packed",
        max_active_clusters=None,
    )
    caps_default = _lower_caps(q_default, cfg, shared_plan._impl, torch.device("cpu"))
    assert caps_default.exl3_mcg_mxfp8_prefill is bool(
        controls["exl3_mcg_mxfp8_prefill"]
    )
    assert caps_default.exl3_mcg_mxfp8_cap_w4a16 is False

    # Weight payload carries trellis_shared_input_scales so compile-side reconstruction and
    # materialize-side plan_tp_moe_scratch always resolve the exact same fallback capacity.
    w_payload = _weight_payload(experts)  # type: ignore[arg-type]
    assert w_payload["trellis_shared_input_scales"] is True
    w_args = dict(w_payload)
    w_args["params_dtype"] = getattr(
        torch, str(w_args["params_dtype"]).removeprefix("torch.")
    )
    reconstructed_plan = plan_b12x_fp4_moe_weights(**w_args)
    assert reconstructed_plan.trellis_shared_input_scales is True

    opt_in_controls = FrozenMapping(
        {**controls.to_dict(), "exl3_mcg_mxfp8_cap_w4a16": True}
    )
    q_opt_in = _query(
        experts,  # type: ignore[arg-type]
        capacity,
        2048,
        routing,
        opt_in_controls,
        FrozenMapping({}),
    )
    assert q_opt_in.controls["exl3_mcg_mxfp8_cap_w4a16"] is True
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(
            major=12,
            minor=1,
            multi_processor_count=48,
            shared_memory_per_block_optin=101376,
        ),
    )
    caps_compile = _lower_caps(
        q_opt_in, cfg, reconstructed_plan, torch.device("cuda", 0)
    )
    caps_mat = _lower_caps(
        q_opt_in, cfg, shared_plan._impl, torch.device("cuda", 0)
    )
    assert caps_compile.exl3_mcg_mxfp8_cap_w4a16 is True
    assert caps_mat.exl3_mcg_mxfp8_cap_w4a16 is True
    scratch_compile = plan_tp_moe_scratch(caps_compile, prewarm_launches=False)
    scratch_mat = plan_tp_moe_scratch(caps_mat, prewarm_launches=False)
    assert (
        scratch_compile._core_workspace_plan.routed_rows
        == scratch_mat._core_workspace_plan.routed_rows
        == 255 * 8
    )
    # An unlisted small batch (M=128) served through the 2048-token capacity variant fits
    # the capped 255-token W4A16 arena and route-packer capacity identically.
    selected_variant = variant_for({2048: scratch_mat}, 128)
    assert selected_variant is scratch_mat
    assert 128 * 8 <= selected_variant._core_workspace_plan.routed_rows

    # Distinct [2, H] gate/up input scales must disable the 255-token cap even under opt-in.
    distinct_rep = SimpleNamespace(
        gate_suh=torch.ones(4096, dtype=torch.float16),
        up_suh=torch.full((4096,), 2.0, dtype=torch.float16),
        trellis=SimpleNamespace(shared_gate_up_suh=False),
    )
    experts_distinct = SimpleNamespace(
        plan=shared_plan,
        num_experts=256,
        hidden_size=4096,
        intermediate_size=512,
        device=torch.device("cpu"),
        _impl=SimpleNamespace(
            w1_alphas=torch.ones(256),
            representation_for=lambda mode: distinct_rep if mode == "w4a16" else None,
        ),
    )
    q_distinct = _query(
        experts_distinct,  # type: ignore[arg-type]
        capacity,
        2048,
        routing,
        opt_in_controls,
        FrozenMapping({}),
    )
    assert q_distinct.controls["exl3_mcg_mxfp8_cap_w4a16"] is False
    assert (
        _lower_caps(
            q_distinct, cfg, shared_plan._impl, torch.device("cpu")
        ).exl3_mcg_mxfp8_cap_w4a16
        is False
    )

    # Per-expert input scales or partial routed experts must NOT enable the 255-token W4A16 cap.
    per_expert_plan = _make_plan(
        fc1_bits=2,
        fc2_bits=3,
        input_vectors=ScaleGranularity.PER_EXPERT,
    )
    caps_per_expert = _lower_caps(q_opt_in, cfg, per_expert_plan._impl, torch.device("cpu"))
    assert caps_per_expert.exl3_mcg_mxfp8_cap_w4a16 is False

    q_partial = replace(q_opt_in, route_num_experts=128)
    caps_partial = _lower_caps(q_partial, cfg, shared_plan._impl, torch.device("cpu"))
    assert caps_partial.exl3_mcg_mxfp8_cap_w4a16 is False


def test_trellis_tuning_query_dedups_by_fc1_fc2_bits_and_exposes_w4a16_space():
    import json
    from b12x.moe.fused_moe._preparation import _weight_payload

    dev = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    controls = _control_snapshot()
    capacity = ExecutionCapacity(max_tokens=8, top_k=8)
    routing = RoutingSpec()
    encoded_queries = []
    weight_keys = []
    for fc1_bits, fc2_bits in ((2, 3), (3, 3), (2, 4)):
        plan_w = _make_plan(fc1_bits=fc1_bits, fc2_bits=fc2_bits)
        experts = SimpleNamespace(
            plan=plan_w,
            num_experts=256,
            hidden_size=4096,
            intermediate_size=512,
            device=torch.device("cpu"),
            _impl=SimpleNamespace(w1_alphas=torch.ones(256)),
        )
        q_layer = _query(
            experts,  # type: ignore[arg-type]
            capacity,
            8,
            routing,
            controls,
            FrozenMapping({}),
        )
        assert q_layer.controls["trellis_programs"][:2] == (fc1_bits, fc2_bits)
        encoded_queries.append(
            json.dumps(TUNING.encode_query(q_layer), sort_keys=True)
        )
        wp = _weight_payload(experts)  # type: ignore[arg-type]
        weight_keys.append((wp["trellis_bits"], wp["fc2_trellis_bits"]))
    assert len(set(encoded_queries)) == 3
    assert weight_keys == [(2, 3), (3, 3), (2, 4)]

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
    # Odd multiples of 128 (H % 256 == 128) must fall back to W4A16 to avoid Phase-2 floor(H/256) truncation.
    assert exl3_mcg_mxfp8_eligible(**{**base, "hidden_size": 384, "intermediate_size": 384}) is False
    assert exl3_mcg_mxfp8_eligible(**{**base, "capacity_tokens": 255}) is False
    assert exl3_mcg_mxfp8_eligible(**{**base, "capacity_tokens": 256}) is True
    from b12x.moe._shared.kernels.exl3_mcg_mxfp8 import compile_exl3_mcg_mxfp8_prefill

    with pytest.raises(ValueError, match="divisible by 256"):
        compile_exl3_mcg_mxfp8_prefill(
            num_experts=4,
            hidden_size=384,
            intermediate_size=384,
            top_k=2,
            fc1_bits=2,
            fc2_bits=3,
            activation="situ",
            broadcast_svh=True,
            ids_dtype=torch.int32,
            device=torch.device("cpu"),
        )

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

    # Verify zeroed sub-views stay inside ctrl_zero_region and write-before-read
    # token_map / token_weights sit after ctrl_zero_region without overlapping dummy_w13.
    ctrl_start = bufs.ctrl_zero_region.data_ptr() - base_ptr
    ctrl_end = ctrl_start + bufs.ctrl_zero_region.numel()
    zero_subs = sorted(
        (t.data_ptr() - base_ptr, t.data_ptr() - base_ptr + t.numel() * t.element_size())
        for t in (
            bufs.barrier_count,
            bufs.barrier_epoch,
            bufs.sentinel_u32,
        )
    )
    assert zero_subs[0][0] >= ctrl_start and zero_subs[-1][1] <= ctrl_end
    for (s0, e0), (s1, e1) in zip(zero_subs, zero_subs[1:]):
        assert e0 <= s1, f"overlapping zeroed ctrl sub-buffers: {(s0, e0)} vs {(s1, e1)}"
    routing_subs = sorted(
        (t.data_ptr() - base_ptr, t.data_ptr() - base_ptr + t.numel() * t.element_size())
        for t in (bufs.token_map, bufs.token_weights)
    )
    dummy_start = bufs.dummy_w13.data_ptr() - base_ptr
    assert routing_subs[0][0] >= ctrl_end and routing_subs[-1][1] <= dummy_start
    assert routing_subs[0][1] <= routing_subs[1][0]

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


def _make_cpu_mcg_experts(
    *,
    num_experts: int = 8,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    shared_suh: bool = True,
    fc1_bits: int = 2,
    fc2_bits: int = 3,
):
    from b12x.moe._shared.kernels.w4a16.prepare import (
        PreparedW4A16MoeWeights,
        TrellisWeightState,
    )
    from b12x.moe.fused_moe._impl import (
        B12XFP4ExpertWeights,
        PreparedWeightLayout,
        _PreparedWeightRepresentation,
    )

    plan = moe.plan_weights(
        source=moe.TrellisSource(
            config=_make_mcg_config(),
            uniform_bits=fc1_bits,
            fc2_uniform_bits=fc2_bits,
        ),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="situ", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    k_tiles = hidden_size // 16
    n_tiles = intermediate_size // 16
    w13 = torch.zeros(
        (2, num_experts, k_tiles, n_tiles, 16 * fc1_bits), dtype=torch.int16
    ).reshape(-1)
    w2 = torch.zeros(
        (num_experts, n_tiles, k_tiles, 16 * fc2_bits), dtype=torch.int16
    ).reshape(-1)
    gate_suh = torch.ones((hidden_size,), dtype=torch.float16)
    up_suh = (
        gate_suh
        if shared_suh
        else torch.full((hidden_size,), 2.0, dtype=torch.float16)
    )
    intermediate_rotations = torch.ones(
        (num_experts, 3, intermediate_size), dtype=torch.float16
    )
    down_svh = torch.ones((hidden_size,), dtype=torch.float16)
    dummy_scale = torch.ones((num_experts,), dtype=torch.float32)
    trellis_state = TrellisWeightState(
        codebook="mcg",
        bits=fc1_bits,
        fc2_bits=fc2_bits,
        gate_suh=gate_suh,
        up_suh=up_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
        intermediate_hadamard=False,
        tile_config=plan._impl.trellis_tile_config,
        shared_gate_up_suh=shared_suh,
    )
    tile_cfg = plan._impl.trellis_tile_config or (64, 256, 64, 256)
    value = PreparedW4A16MoeWeights(
        w13=w13,
        w13_scale=torch.ones(1, dtype=torch.uint8),
        w13_global_scale=dummy_scale,
        w2=w2,
        w2_scale=torch.ones(1, dtype=torch.uint8),
        w2_global_scale=dummy_scale,
        workspace=torch.empty(0, dtype=torch.uint8),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        is_gated=True,
        params_dtype=torch.bfloat16,
        fc1_tile_n=tile_cfg[1],
        fc2_tile_n=tile_cfg[3],
        source_format="b12x_trellis",
        w13_layout="trellis_t256_proj",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        trellis=trellis_state,
    )
    rep = _PreparedWeightRepresentation(
        quant_mode="w4a16",
        layout=PreparedWeightLayout.TRELLIS_NATIVE,
        value=value,
    )
    unit_input = torch.ones((), dtype=torch.float32)
    impl = B12XFP4ExpertWeights(
        plan=plan._impl,
        a1_gscale=unit_input,
        w1_fp4=value.w13,
        w1_blockscale=value.w13_scale,
        w1_alphas=value.w13_global_scale,
        a2_gscale=unit_input,
        w2_fp4=value.w2,
        w2_blockscale=value.w2_scale,
        w2_alphas=value.w2_global_scale,
        representation=rep,
    )
    return plan, SimpleNamespace(_impl=impl, plan=plan)


def test_exl3_mcg_mxfp8_bind_validation_and_w4a16_fallback_across_255_256() -> None:
    from b12x.moe._shared.kernels.exl3_mcg_mxfp8 import Exl3McgMxfp8Launches
    from b12x.moe.fused_moe._impl import TPMoEScratchCaps, plan_tp_moe_scratch

    E, H, I, top_k = 8, 256, 256, 2
    plan, experts_shared = _make_cpu_mcg_experts(
        num_experts=E, hidden_size=H, intermediate_size=I, shared_suh=True
    )
    _, experts_distinct = _make_cpu_mcg_experts(
        num_experts=E, hidden_size=H, intermediate_size=I, shared_suh=False
    )
    caps = TPMoEScratchCaps(
        max_tokens=256,
        num_topk=top_k,
        device=torch.device("cpu"),
        weight_plan=plan._impl,
        quant_mode="w4a16",
        decode_config=MoeDecodeConfig(
            backend="w4a16", route_planner="packed", max_active_clusters=None
        ),
        exl3_mcg_mxfp8_prefill=True,
    )
    dummy_launch = Exl3McgMxfp8Launches(
        input_rot=None,
        dynamic_moe=None,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        top_k=top_k,
        fc1_bits=2,
        fc2_bits=3,
        activation="situ",
        broadcast_svh=True,
        ids_dtype=torch.int32,
        reserve_sms=0,
    )
    scratch_plan = replace(
        plan_tp_moe_scratch(caps, prewarm_launches=False),
        _exl3_mcg_mxfp8_launches=((torch.int32, True, dummy_launch),),
        _prewarmed_fused_launches=(
            (256, SimpleNamespace(broadcast_suh=True)),
        ),
        _prewarmed_topk_sum_launches=(
            (torch.int32, False, SimpleNamespace(broadcast_svh=True)),
        ),
    )
    buf = torch.empty(scratch_plan._scratch_specs[0].nbytes, dtype=torch.uint8)
    scratch = {"tp_moe.scratch": buf}

    a256 = torch.zeros((256, H), dtype=torch.bfloat16)
    ids256 = torch.zeros((256, top_k), dtype=torch.int32)
    wts256 = torch.ones((256, top_k), dtype=torch.float32)
    out256 = torch.zeros((256, H), dtype=torch.bfloat16)

    # Valid MXFP8 fast bind at M=256 with shared suh and BF16 output.
    b_mxfp8 = scratch_plan.bind(
        a=a256,
        experts=experts_shared._impl,
        topk_weights=wts256,
        topk_ids=ids256,
        scratch=scratch,
        output=out256,
    )
    assert b_mxfp8.implementation == "exl3_mcg_mxfp8"
    assert tuple(b_mxfp8.output.shape) == (256, H)

    # Validation guards on MXFP8 fast bind (Blocker 1):
    with pytest.raises(TypeError, match="float32"):
        scratch_plan.bind(
            a=a256,
            experts=experts_shared._impl,
            topk_weights=wts256.to(torch.bfloat16),
            topk_ids=ids256,
            scratch=scratch,
            output=out256,
        )
    with pytest.raises(TypeError, match="int32 or int64"):
        scratch_plan.bind(
            a=a256,
            experts=experts_shared._impl,
            topk_weights=wts256,
            topk_ids=ids256.to(torch.int16),
            scratch=scratch,
            output=out256,
        )
    with pytest.raises(ValueError, match="output"):
        scratch_plan.bind(
            a=a256,
            experts=experts_shared._impl,
            topk_weights=wts256,
            topk_ids=ids256,
            scratch=scratch,
            output=out256[:-1],  # short BF16 buffer must fail, not OOB write!
        )
    with pytest.raises(ValueError, match="contiguous"):
        scratch_plan.bind(
            a=a256,
            experts=experts_shared._impl,
            topk_weights=wts256,
            topk_ids=ids256.t().contiguous().t(),
            scratch=scratch,
            output=out256,
        )
    with pytest.raises(ValueError, match="shape mismatch"):
        scratch_plan.bind(
            a=a256,
            experts=experts_shared._impl,
            topk_weights=wts256[:-1],
            topk_ids=ids256,
            scratch=scratch,
            output=out256,
        )

    # Blocker 2: Distinct [2, H] input scales AND shared-scales FP32 / omitted output must
    # both succeed cleanly across M=255 and M=256 via full-capacity W4A16 fallback!
    for m in (255, 256):
        am = a256[:m]
        idsm = ids256[:m]
        wtsm = wts256[:m]
        b_distinct = scratch_plan.bind(
            a=am,
            experts=experts_distinct._impl,
            topk_weights=wtsm,
            topk_ids=idsm,
            scratch=scratch,
            output=torch.zeros((m, H), dtype=torch.bfloat16),
        )
        assert b_distinct.implementation == "w4a16"
        b_fp32 = scratch_plan.bind(
            a=am,
            experts=experts_shared._impl,
            topk_weights=wtsm,
            topk_ids=idsm,
            scratch=scratch,
            output=torch.zeros((m, H), dtype=torch.float32),
        )
        assert b_fp32.implementation == "w4a16"
        b_none = scratch_plan.bind(
            a=am,
            experts=experts_shared._impl,
            topk_weights=wtsm,
            topk_ids=idsm,
            scratch=scratch,
            output=None,
        )
        assert b_none.implementation == "w4a16"


def test_p8_uniform_k5_procedural_npk_constructor_works_and_k5_mcg_rejected() -> None:
    from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
    from b12x.moe._shared.p8.kernels.route_hoist_dynamic import P8DynamicKernelBackend

    # Blocker 4: P8 uniform K5 procedural_npk must still construct cleanly.
    p8_k5 = P8DynamicKernelBackend(
        16,
        (64, 128),
        activation="silu",
        quant_recipe="w4a8_trellis",
        w4a8_repacked=True,
        num_topk=4,
        trellis_rate_set=("k5",),
        trellis_codebook="procedural_npk",
        trellis_scaled=True,
        materialize_intermediate=True,
        share_input_across_experts=True,
        p8_full_coupled=True,
        p8_scale_sandwich=True,
        deterministic_output=True,
    )
    assert p8_k5.trellis_bits == 5
    assert p8_k5.fc2_trellis_bits == 5

    # Non-procedural_npk codebooks must still reject K5 on either FC1 or FC2.
    with pytest.raises(ValueError, match="procedural_npk"):
        MoEDynamicKernelBackend(
            16,
            (64, 128),
            activation="silu",
            quant_recipe="w4a8_trellis",
            w4a8_repacked=True,
            num_topk=4,
            trellis_bits=3,
            fc2_trellis_bits=5,
            trellis_codebook="mcg",
            materialize_intermediate=True,
            share_input_across_experts=True,
        )


def test_trellismx_rejects_asymmetric_fc2_and_native_carrier_rejects_intermediate_hadamard() -> None:
    from b12x.moe.fused_moe.weights import NativeTrellisWeights

    # Should-Fix 1: trellismx rejects unequal fc2_uniform_bits.
    cfg_npk = TrellisConfig(
        version=2,
        codebook=TrellisCodebook.PROCEDURAL_NPK,
        rate=TrellisRateConfig(granularity=RateGranularity.UNIFORM),
        transform=TrellisTransformConfig(
            projection=TrellisProjectionTransform(kind="scaled_hadamard", block_size=128),
            expert=TrellisExpertTransform(kind="none"),
        ),
        scale=TrellisScaleConfig(
            input_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT,
                gains=ScaleGranularity.NONE,
            ),
            intermediate_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT,
                gains=ScaleGranularity.NONE,
            ),
            output_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT,
                gains=ScaleGranularity.NONE,
            ),
        ),
    )
    with pytest.raises(ValueError, match="equal FC1 and FC2"):
        moe.TrellisSource(
            config=cfg_npk,
            uniform_bits=3,
            fc2_uniform_bits=4,
            source_format="trellismx",
        )

    # Should-Fix 2: NativeTrellisWeights is rejected on intermediate_hadamard plans.
    cfg_lut = TrellisConfig(
        version=2,
        codebook=TrellisCodebook.LUT_E4M3,
        rate=TrellisRateConfig(granularity=RateGranularity.UNIFORM),
        transform=TrellisTransformConfig(
            projection=TrellisProjectionTransform(kind="scaled_hadamard", block_size=128),
            expert=TrellisExpertTransform(
                kind="intermediate_hadamard",
                pre_block_size=512,
                post_block_size=128,
            ),
        ),
        scale=TrellisScaleConfig(
            input_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_LAYER,
                gains=ScaleGranularity.NONE,
            ),
            intermediate_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT,
                gains=ScaleGranularity.NONE,
            ),
            output_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT,
                gains=ScaleGranularity.NONE,
            ),
        ),
    )
    plan_ih = moe.plan_weights(
        source=moe.TrellisSource(config=cfg_lut, uniform_bits=3),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=2, hidden_size=512, intermediate_size=512),
    )
    native = NativeTrellisWeights(
        w13=torch.zeros((2, 64, 32, 48), dtype=torch.int16),
        w2=torch.zeros((2, 32, 32, 48), dtype=torch.int16),
        gate_suh=torch.ones(512, dtype=torch.float16),
        up_suh=torch.ones(512, dtype=torch.float16),
        intermediate_rotations=torch.ones((2, 3, 512), dtype=torch.float16),
        down_svh=torch.ones(512, dtype=torch.float16),
    )
    with pytest.raises(ValueError, match="intermediate_hadamard"):
        moe.prepare_weights(
            plan=plan_ih, weights=native, device=torch.device("cpu")
        )


def test_exl3_mcg_mxfp8_respects_green_context_sm_partition_explicit_stream_and_no_extra_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    from b12x.moe._shared.kernels import exl3_mcg_mxfp8 as mxfp8_mod
    from b12x.moe._shared.kernels.exl3_mcg_mxfp8 import Exl3McgMxfp8Launches

    E, H, I, top_k, M = 4, 256, 256, 2, 256
    nbytes = exl3_mcg_mxfp8_scratch_nbytes(
        max_tokens=M, num_experts=E, hidden_size=H, intermediate_size=I, top_k=top_k
    )
    scratch = torch.empty(nbytes, dtype=torch.uint8)
    bufs = carve_exl3_mcg_mxfp8_buffers(
        scratch,
        ones=torch.ones(E, dtype=torch.float32),
        max_tokens=M,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        top_k=top_k,
    )

    # Blocker 5 + Should-Fix 4 + Simplification 1:
    # Simulate a 20-SM Green Context partition (smaller than a 48-SM device) with reserve_sms=4
    # AND an explicit non-default stream; verify active_mac == 16, ctrl_zero_region zeroes on
    # the supplied stream, and output is NOT zeroed by the Python wrapper.
    recorded: dict[str, object] = {}
    stream_events: list[int] = []

    def fake_eff_sms(device, reserve_sms=0, stream=None, *, available_sms=None):
        recorded["eff_reserve"] = reserve_sms
        recorded["eff_stream"] = int(stream) if stream is not None else None
        return 20 - int(reserve_sms)

    class _FakeExtStream:
        def __init__(self, raw, device=None):
            self.raw = raw

    @contextlib.contextmanager
    def fake_cuda_stream(st):
        stream_events.append(st.raw)
        yield
        stream_events.append(-st.raw)

    orig_zero = bufs.ctrl_zero_region.zero_

    def tracked_ctrl_zero():
        recorded["ctrl_zero_active_streams"] = list(stream_events)
        return orig_zero()

    def fake_input_rot(x_p, suh_p, out_p, m_arg, st):
        recorded["rot_stream"] = int(st)

    def fake_dynamic_moe(*args):
        recorded["mac"] = args[-4]
        recorded["dyn_stream"] = int(args[-3])

    monkeypatch.setattr(mxfp8_mod, "effective_cooperative_sms", fake_eff_sms)
    monkeypatch.setattr(torch.cuda, "ExternalStream", _FakeExtStream)
    monkeypatch.setattr(torch.cuda, "stream", fake_cuda_stream)
    monkeypatch.setattr(bufs.ctrl_zero_region, "zero_", tracked_ctrl_zero)

    # Sentinel value in output must remain untouched by Python wrapper (dynamic kernel clears it).
    output = torch.full((M, H), 3.25, dtype=torch.bfloat16)
    launches = Exl3McgMxfp8Launches(
        input_rot=fake_input_rot,
        dynamic_moe=fake_dynamic_moe,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        top_k=top_k,
        fc1_bits=2,
        fc2_bits=3,
        activation="situ",
        broadcast_svh=True,
        ids_dtype=torch.int32,
        reserve_sms=4,
    )
    w13_u32 = E * 2 * (H // 16) * (I // 16) * 8 * 2
    w2_u32 = E * (I // 16) * (H // 16) * 8 * 3
    run_exl3_mcg_mxfp8_prefill(
        launches,
        bufs,
        x=torch.zeros((M, H), dtype=torch.bfloat16),
        w13_flat=torch.zeros(w13_u32, dtype=torch.int32),
        w2_flat=torch.zeros(w2_u32, dtype=torch.int32),
        gate_suh=torch.zeros(H, dtype=torch.float16),
        intermediate_rotations=torch.zeros((E, 3 * I), dtype=torch.float16),
        down_svh=torch.zeros(H, dtype=torch.float16),
        topk_ids=torch.zeros(M * top_k, dtype=torch.int32),
        topk_weights=torch.ones(M * top_k, dtype=torch.float32),
        output=output,
        stream=0x1234,
    )
    assert recorded["eff_reserve"] == 4
    assert recorded["eff_stream"] == 0x1234
    assert recorded["mac"] == 16  # 20-SM partition - 4 reserve (NOT stale 48!)
    assert recorded["ctrl_zero_active_streams"] == [0x1234]
    assert recorded["rot_stream"] == 0x1234
    assert recorded["dyn_stream"] == 0x1234
    assert torch.all(output == 3.25)  # no redundant Python output.zero_()


def test_workspace_pool_reuse_checks_block_size_and_pipeline_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe.fused_moe import _impl as impl_mod
    from b12x.moe.fused_moe._impl import (
        TPMoEScratchCaps,
        TPMoEWorkspacePool,
        materialize_tp_moe_arena_workspaces,
    )

    plan = moe.plan_weights(
        source=moe.TrellisSource(
            config=_make_mcg_config(), uniform_bits=2, fc2_uniform_bits=3
        ),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="situ", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=8, hidden_size=256, intermediate_size=256),
    )
    prewarm_calls: list[dict[str, object]] = []

    def fake_prewarm(ws, **kwargs):
        ws.planned_scale_format = kwargs["scale_format"]
        prewarm_calls.append({"block_size_m": ws.route_block_size_m, **kwargs})

    monkeypatch.setattr(impl_mod, "_prewarm_w4a16_planned_launches", fake_prewarm)
    pool = TPMoEWorkspacePool()

    def run_mat(*, block_size_m: int, stages: int, fc1_stages: int):
        cfg = MoeDecodeConfig(
            backend="w4a16",
            route_planner="packed",
            max_active_clusters=None,
            w4a16_tile_config=(64, 256, 64, 256),
            w4a16_block_size_m=block_size_m,
            w4a16_pipeline_stages=stages,
            w4a16_fc1_pipeline_stages=fc1_stages,
        )
        caps = TPMoEScratchCaps(
            max_tokens=16,
            num_topk=2,
            device=torch.device("cpu"),
            weight_plan=plan._impl,
            quant_mode="w4a16",
            decode_config=cfg,
            w4a16_block_size_m=block_size_m,
        )
        materialize_tp_moe_arena_workspaces(pool, caps=caps)

    run_mat(block_size_m=32, stages=3, fc1_stages=2)
    assert len(prewarm_calls) == 1
    assert prewarm_calls[-1]["block_size_m"] == 32
    assert prewarm_calls[-1]["pipeline_stages"] == 3
    assert prewarm_calls[-1]["fc1_pipeline_stages"] == 2

    # Same config reuses the pool entry without re-materializing.
    run_mat(block_size_m=32, stages=3, fc1_stages=2)
    assert len(prewarm_calls) == 1

    # Different block_size_m with the same tile must invalidate reuse and re-materialize.
    run_mat(block_size_m=64, stages=3, fc1_stages=2)
    assert len(prewarm_calls) == 2
    assert prewarm_calls[-1]["block_size_m"] == 64

    # Different pipeline depths with the same tile and block_size_m must re-materialize and forward.
    run_mat(block_size_m=64, stages=4, fc1_stages=3)
    assert len(prewarm_calls) == 3
    assert prewarm_calls[-1]["pipeline_stages"] == 4
    assert prewarm_calls[-1]["fc1_pipeline_stages"] == 3


def test_exl3_mcg_round2_blockers_and_should_fixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from b12x.moe._shared.kernels import exl3_mcg_mxfp8 as mxfp8_mod
    from b12x.moe._shared.kernels.exl3_mcg_mxfp8 import Exl3McgMxfp8Launches
    from b12x.moe.fused_moe import _impl as impl_mod
    from b12x.moe.fused_moe._impl import (
        TPMoEScratchCaps,
        plan_b12x_fp4_moe_weights,
        plan_tp_moe_scratch,
        prepare_b12x_fp4_moe_weights,
        prepare_b12x_trellis_v2_weights,
    )
    from b12x.moe.fused_moe._preparation import FrozenMapping, _query

    # Blocker 1a: uniform EXL3 manifest (bits=3) vs asymmetric plan (fc1=3, fc2=4) fails at prep.
    asym_exl3_plan = plan_b12x_fp4_moe_weights(
        num_experts=4,
        hidden_size=256,
        intermediate_size=256,
        activation="situ",
        source_format="exl3",
        quant_modes=("w4a16",),
        params_dtype=torch.bfloat16,
        trellis_bits=3,
        fc2_trellis_bits=4,
        trellis_codebook="mcg",
        trellis_rate_granularity="uniform",
        trellis_tile_config=(64, 256, 64, 256),
    )
    from b12x.moe.checkpoints.exl3 import Exl3Layer

    fake_extent = object.__new__(Exl3Layer)
    object.__setattr__(
        fake_extent,
        "manifest",
        SimpleNamespace(
            codebook="mcg",
            rates=SimpleNamespace(bits=3, structure="uniform", pair_kinds=None),
            hadamard=SimpleNamespace(intermediate_hadamard=False),
            geometry=SimpleNamespace(num_experts=4, hidden_size=256),
        ),
    )
    with pytest.raises(ValueError, match="fc2_trellis_bits=4"):
        prepare_b12x_fp4_moe_weights(
            plan=asym_exl3_plan,
            params_dtype=torch.bfloat16,
            exl3_layer=fake_extent,
            exl3_device=torch.device("cuda", 0),
        )

    # Blocker 1b: run_exl3_mcg_mxfp8_prefill rejects mismatched physical w2 payload size before launch.
    E, H, I, top_k, M = 4, 256, 256, 2, 256
    nbytes = exl3_mcg_mxfp8_scratch_nbytes(
        max_tokens=M, num_experts=E, hidden_size=H, intermediate_size=I, top_k=top_k
    )
    scratch = torch.empty(nbytes, dtype=torch.uint8)
    bufs = carve_exl3_mcg_mxfp8_buffers(
        scratch,
        ones=torch.ones(E, dtype=torch.float32),
        max_tokens=M,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        top_k=top_k,
    )
    called = False

    def _never_called(*_a, **_kw):
        nonlocal called
        called = True

    launches_3_4 = Exl3McgMxfp8Launches(
        input_rot=_never_called,
        dynamic_moe=_never_called,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        top_k=top_k,
        fc1_bits=3,
        fc2_bits=4,
        activation="situ",
        broadcast_svh=True,
        ids_dtype=torch.int32,
        fast_math=True,
    )
    w13_3b = torch.zeros(E * 2 * (H // 16) * (I // 16) * 8 * 3, dtype=torch.int32)
    w2_3b = torch.zeros(E * (I // 16) * (H // 16) * 8 * 3, dtype=torch.int32)  # 3-bit, not 4-bit!
    with pytest.raises(ValueError, match="fc2_bits=4"):
        run_exl3_mcg_mxfp8_prefill(
            launches_3_4,
            bufs,
            x=torch.zeros((M, H), dtype=torch.bfloat16),
            w13_flat=w13_3b,
            w2_flat=w2_3b,
            gate_suh=torch.zeros(H, dtype=torch.float16),
            intermediate_rotations=torch.zeros(16, dtype=torch.float16),
            down_svh=torch.zeros(H, dtype=torch.float16),
            topk_ids=torch.zeros(M * top_k, dtype=torch.int32),
            topk_weights=torch.ones(M * top_k, dtype=torch.float32),
            output=torch.zeros((M, H), dtype=torch.bfloat16),
        )
    assert not called

    # Blocker 2: _query works on PreparedProjectionTrellisWeights-like owner (no gate_suh) with cap off & on.
    proj_cfg = TrellisConfig(
        version=2,
        codebook=TrellisCodebook.MCG,
        rate=TrellisRateConfig(granularity=RateGranularity.PER_EXPERT_PROJECTION),
        transform=TrellisTransformConfig(
            projection=TrellisProjectionTransform(kind="scaled_hadamard", block_size=128),
            expert=TrellisExpertTransform(kind="none"),
        ),
        scale=TrellisScaleConfig(
            input_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE
            ),
            intermediate_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE
            ),
            output_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE
            ),
        ),
    )
    proj_public_plan = moe.plan_weights(
        source=moe.TrellisSource(config=proj_cfg),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="situ", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
    )
    proj_mixed_plan = proj_public_plan._impl
    proj_rep = SimpleNamespace(rotations=object())  # deliberately has NO gate_suh / up_suh
    proj_experts = SimpleNamespace(
        plan=proj_public_plan,
        _impl=SimpleNamespace(
            representation_for=lambda _mode: proj_rep,
            can_share_input=lambda **_kw: False,
        ),
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        device=torch.device("cpu"),
    )
    for cap_flag in (False, True):
        q = _query(
            proj_experts,  # type: ignore[arg-type]
            ExecutionCapacity(max_tokens=2048, top_k=top_k),
            2048,
            RoutingSpec(),
            FrozenMapping({"exl3_mcg_mxfp8_cap_w4a16": cap_flag}),
            FrozenMapping({}),
        )
        assert q.controls["exl3_mcg_mxfp8_cap_w4a16"] is False
        assert q.controls["trellis_programs"][4] == "per_expert_projection"
        assert q.controls["exl3_mcg_mxfp8_active"] is False
        dev = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
        eligible = TUNING.eligible_plan(q, dev)
        assert len(eligible.candidates) >= 1
        assert all(
            cfg.w4a16_tile_config is None and cfg.w4a16_pipeline_stages is None
            for _params, cfg in eligible.candidates
        )
        with pytest.raises(ValueError, match="projection-mixed"):
            TUNING.materialize(
                q,
                dev,
                {
                    **eligible.candidates[0][0].to_dict(),
                    "w4a16_tile_config": (64, 256, 64, 256),
                    "w4a16_block_size_m": 64,
                    "w4a16_pipeline_stages": 3,
                },
            )

    # Round-3 Should-Fix: skip W4A16 tile/block/stage search at M >= 256 when exl3_mcg_mxfp8
    # owns prefill execution, while preserving search at M < 256, when disabled, or with
    # per-expert gate_suh.
    dev_gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    shared_suh = torch.ones(H, dtype=torch.float16)
    per_expert_suh = torch.ones((E, H), dtype=torch.float16)
    uni_plan = moe.plan_weights(
        source=moe.TrellisSource(config=_make_mcg_config(), uniform_bits=2, fc2_uniform_bits=3),
        activation=moe.ActivationSpec(mode="a16", nonlinearity="situ", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
    )

    def _make_uni_experts(gate_suh_tensor, up_suh_tensor):
        rep = SimpleNamespace(
            gate_suh=gate_suh_tensor,
            up_suh=up_suh_tensor,
            trellis=SimpleNamespace(shared_gate_up_suh=gate_suh_tensor.numel() == H),
        )
        return SimpleNamespace(
            plan=uni_plan,
            _impl=SimpleNamespace(
                representation_for=lambda _mode: rep,
                can_share_input=lambda **_kw: False,
            ),
            num_experts=E,
            hidden_size=H,
            intermediate_size=I,
            device=torch.device("cpu"),
        )

    uni_shared = _make_uni_experts(shared_suh, shared_suh)
    uni_per_expert = _make_uni_experts(per_expert_suh, per_expert_suh)

    q_m256_on = _query(
        uni_shared,  # type: ignore[arg-type]
        ExecutionCapacity(max_tokens=2048, top_k=top_k),
        256,
        RoutingSpec(),
        FrozenMapping({"exl3_mcg_mxfp8_prefill": True}),
        FrozenMapping({}),
    )
    assert q_m256_on.controls["exl3_mcg_mxfp8_active"] is True
    assert all(
        cfg.w4a16_tile_config is None and cfg.w4a16_pipeline_stages is None
        for _params, cfg in TUNING.eligible_plan(q_m256_on, dev_gb10).candidates
    )

    for label, exp_obj, tok, ctrl in (
        ("m255", uni_shared, 255, {"exl3_mcg_mxfp8_prefill": True}),
        ("disabled", uni_shared, 256, {"exl3_mcg_mxfp8_prefill": False}),
        ("per_expert_suh", uni_per_expert, 256, {"exl3_mcg_mxfp8_prefill": True}),
    ):
        q_w4a16 = _query(
            exp_obj,  # type: ignore[arg-type]
            ExecutionCapacity(max_tokens=2048, top_k=top_k),
            tok,
            RoutingSpec(),
            FrozenMapping(ctrl),
            FrozenMapping({}),
        )
        assert q_w4a16.controls["exl3_mcg_mxfp8_active"] is False, label
        assert any(
            cfg.w4a16_tile_config is not None
            for _params, cfg in TUNING.eligible_plan(q_w4a16, dev_gb10).candidates
        ), label

    # Round-4 Blocker 1: H % 256 == 128 (H=384, I=384) falls back to W4A16 tuning cleanly.
    h384_plan = moe.plan_weights(
        source=moe.TrellisSource(config=_make_mcg_config(), uniform_bits=2, fc2_uniform_bits=3),
        activation=moe.ActivationSpec(mode="a16", nonlinearity="situ", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=384, intermediate_size=384),
    )
    suh_384 = torch.ones(384, dtype=torch.float16)
    rep_384 = SimpleNamespace(
        gate_suh=suh_384,
        up_suh=suh_384,
        trellis=SimpleNamespace(shared_gate_up_suh=True),
    )
    exp_384 = SimpleNamespace(
        plan=h384_plan,
        _impl=SimpleNamespace(
            representation_for=lambda _mode: rep_384,
            can_share_input=lambda **_kw: False,
        ),
        num_experts=E,
        hidden_size=384,
        intermediate_size=384,
        device=torch.device("cpu"),
    )
    q_h384 = _query(
        exp_384,  # type: ignore[arg-type]
        ExecutionCapacity(max_tokens=512, top_k=top_k),
        512,
        RoutingSpec(),
        FrozenMapping({"exl3_mcg_mxfp8_prefill": True}),
        FrozenMapping({}),
    )
    assert q_h384.controls["exl3_mcg_mxfp8_active"] is False
    assert any(
        cfg.w4a16_tile_config is not None
        for _params, cfg in TUNING.eligible_plan(q_h384, dev_gb10).candidates
    )

    # Round-4 Should-Fix 1: PER_EXPERT input scales never mark _exl3_mcg_mxfp8_plan_eligible True.
    per_exp_cfg = _make_mcg_config()
    per_exp_cfg = replace(
        per_exp_cfg,
        scale=TrellisScaleConfig(
            input_scales=TrellisScaleFactorsConfig(
                vectors=ScaleGranularity.PER_EXPERT, gains=ScaleGranularity.NONE
            ),
            intermediate_scales=per_exp_cfg.scale.intermediate_scales,
            output_scales=per_exp_cfg.scale.output_scales,
        ),
    )
    per_exp_plan = moe.plan_weights(
        source=moe.TrellisSource(config=per_exp_cfg, uniform_bits=2, fc2_uniform_bits=3),
        activation=moe.ActivationSpec(mode="a16", nonlinearity="situ", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
    )
    assert per_exp_plan._impl.trellis_shared_input_scales is False
    fake_core_plan = SimpleNamespace(
        device=torch.device("cuda", 0),
        weight_E=E,
        full_rotation=True,
        trellis_codebook="mcg",
        intermediate_hadamard=False,
        projection_mixed_trellis=False,
        trellis_pair_kinds=None,
        trellis_bits=2,
        fc2_trellis_bits=3,
        k=H,
        n=I,
        deterministic_output=False,
        dtype=torch.bfloat16,
    )
    per_exp_caps = TPMoEScratchCaps(
        max_tokens=512,
        num_topk=top_k,
        device=torch.device("cuda", 0),
        weight_plan=per_exp_plan._impl,
        quant_mode="w4a16",
        decode_config=MoeDecodeConfig(
            backend="w4a16", route_planner="packed", max_active_clusters=None
        ),
        exl3_mcg_mxfp8_prefill=True,
    )
    assert (
        impl_mod._exl3_mcg_mxfp8_plan_eligible(
            per_exp_caps, fake_core_plan, activation="situ", full_capacity_tokens=512
        )
        is False
    )
    shared_caps = replace(per_exp_caps, weight_plan=uni_plan._impl)
    assert (
        impl_mod._exl3_mcg_mxfp8_plan_eligible(
            shared_caps, fake_core_plan, activation="situ", full_capacity_tokens=512
        )
        is True
    )

    # Round-3 Nit: direct run_exl3_mcg_mxfp8_prefill validates gate_suh, down_svh,
    # and intermediate_rotations element counts before make_ptr.
    valid_w13 = torch.zeros(E * 2 * (H // 16) * (I // 16) * 8 * 3, dtype=torch.int32)
    valid_w2 = torch.zeros(E * (I // 16) * (H // 16) * 8 * 4, dtype=torch.int32)
    valid_inter = torch.zeros((E, 3 * I), dtype=torch.float16)
    valid_svh = torch.zeros(H, dtype=torch.float16)
    with pytest.raises(ValueError, match="gate_suh"):
        mxfp8_mod.run_exl3_mcg_mxfp8_prefill(
            launches_3_4,
            bufs,
            x=torch.zeros((M, H), dtype=torch.bfloat16),
            w13_flat=valid_w13,
            w2_flat=valid_w2,
            gate_suh=torch.zeros(H // 2, dtype=torch.float16),
            intermediate_rotations=valid_inter,
            down_svh=valid_svh,
            topk_ids=torch.zeros(M * top_k, dtype=torch.int32),
            topk_weights=torch.ones(M * top_k, dtype=torch.float32),
            output=torch.zeros((M, H), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="down_svh"):
        mxfp8_mod.run_exl3_mcg_mxfp8_prefill(
            launches_3_4,
            bufs,
            x=torch.zeros((M, H), dtype=torch.bfloat16),
            w13_flat=valid_w13,
            w2_flat=valid_w2,
            gate_suh=shared_suh,
            intermediate_rotations=valid_inter,
            down_svh=torch.zeros(H // 2, dtype=torch.float16),
            topk_ids=torch.zeros(M * top_k, dtype=torch.int32),
            topk_weights=torch.ones(M * top_k, dtype=torch.float32),
            output=torch.zeros((M, H), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="intermediate_rotations"):
        mxfp8_mod.run_exl3_mcg_mxfp8_prefill(
            launches_3_4,
            bufs,
            x=torch.zeros((M, H), dtype=torch.bfloat16),
            w13_flat=valid_w13,
            w2_flat=valid_w2,
            gate_suh=shared_suh,
            intermediate_rotations=torch.zeros((E, I), dtype=torch.float16),
            down_svh=valid_svh,
            topk_ids=torch.zeros(M * top_k, dtype=torch.int32),
            topk_weights=torch.ones(M * top_k, dtype=torch.float32),
            output=torch.zeros((M, H), dtype=torch.bfloat16),
        )

    # Blocker 3: _resolve_stream resolves implicit stream on target device & rejects cross-device explicit stream.
    seen_stream_devices: list[torch.device] = []

    class _FakeTorchStream:
        def __init__(self, dev: torch.device, handle: int):
            self.device = dev
            self.cuda_stream = handle

    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: (
            seen_stream_devices.append(dev),
            _FakeTorchStream(dev, 0xCAFE if dev == torch.device("cuda", 1) else 0xBEEF),
        )[1],
    )
    cu_st, t_st = mxfp8_mod._resolve_stream(None, torch.device("cuda", 1))
    assert int(cu_st) == 0xCAFE
    assert t_st is not None and t_st.device == torch.device("cuda", 1)
    assert seen_stream_devices == [torch.device("cuda", 1)]

    monkeypatch.setattr(mxfp8_mod.torch.cuda, "Stream", _FakeTorchStream)
    with pytest.raises(ValueError, match="explicit stream device"):
        mxfp8_mod._resolve_stream(
            _FakeTorchStream(torch.device("cuda", 0), 0x1111),
            torch.device("cuda", 1),
        )

    # Blocker 4: generic W4A8 Trellis planning rejects asymmetric fc1 != fc2 LUT-E4M3 declarations.
    with pytest.raises(ValueError, match="equal fc1 and fc2"):
        plan_b12x_fp4_moe_weights(
            num_experts=4,
            hidden_size=256,
            intermediate_size=256,
            activation="silu",
            source_format="exl3",
            quant_modes=("w4a8_mx",),
            params_dtype=torch.bfloat16,
            trellis_bits=3,
            fc2_trellis_bits=4,
            trellis_codebook="lut_e4m3",
            trellis_rate_granularity="uniform",
        )

    # Should-Fix 1: capped plan rejects M>=256 with output=None or FP32 output explicitly.
    plan_2_3 = moe.plan_weights(
        source=moe.TrellisSource(
            config=_make_mcg_config(), uniform_bits=2, fc2_uniform_bits=3
        ),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="situ", io_dtype=torch.bfloat16, rotation_dtype=torch.float16
        ),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
    )
    caps_capped = TPMoEScratchCaps(
        max_tokens=256,
        num_topk=top_k,
        device=torch.device("cpu"),
        weight_plan=plan_2_3._impl,
        quant_mode="w4a16",
        decode_config=MoeDecodeConfig(backend="w4a16", route_planner="packed", max_active_clusters=None),
        exl3_mcg_mxfp8_prefill=True,
        exl3_mcg_mxfp8_cap_w4a16=True,
        w4a16_fast_math=False,
    )
    sp_capped = plan_tp_moe_scratch(caps_capped, prewarm_launches=False)
    object.__setattr__(sp_capped, "_exl3_mcg_mxfp8_launches", ((torch.int32, True, launches_3_4),))
    a_256 = torch.zeros((256, H), dtype=torch.bfloat16)
    tw_256 = torch.ones((256, top_k), dtype=torch.float32)
    ti_256 = torch.zeros((256, top_k), dtype=torch.int32)
    dummy_experts = object.__new__(impl_mod.B12XFP4ExpertWeights)
    object.__setattr__(dummy_experts, "plan", plan_2_3._impl)
    dummy_scratch = {"tp_moe.scratch": torch.empty(sp_capped._scratch_specs[0].nbytes, dtype=torch.uint8)}
    with pytest.raises(ValueError, match="exl3_mcg_mxfp8_cap_w4a16=True"):
        sp_capped.bind(
            a=a_256, experts=dummy_experts, topk_weights=tw_256, topk_ids=ti_256, scratch=dummy_scratch, output=None
        )
    with pytest.raises(ValueError, match="exl3_mcg_mxfp8_cap_w4a16=True"):
        sp_capped.bind(
            a=a_256,
            experts=dummy_experts,
            topk_weights=tw_256,
            topk_ids=ti_256,
            scratch=dummy_scratch,
            output=torch.zeros((256, H), dtype=torch.float32),
        )

    # Should-Fix 2 & 3: NativeTrellisWeights resolves fp16 when rotation_dtype is omitted, and rejects projection-mixed plans.
    native_stub = moe.NativeTrellisWeights(
        w13=torch.zeros((2, E, H // 16, I // 16, 32), dtype=torch.int16),
        w2=torch.zeros((E, I // 16, H // 16, 48), dtype=torch.int16),
        gate_suh=torch.ones((1, H), dtype=torch.float16),
        up_suh=torch.ones((1, H), dtype=torch.float16),
        intermediate_rotations=torch.ones((E, 3 * I), dtype=torch.float16),
        down_svh=torch.ones((1, H), dtype=torch.float16),
    )
    with pytest.raises(ValueError, match="uniform-rate trellis plan"):
        prepare_b12x_trellis_v2_weights(
            plan=proj_mixed_plan,
            source=moe.TrellisSource(config=_make_mcg_config(), uniform_bits=2, fc2_uniform_bits=3),
            weights=native_stub,
            device=torch.device("cpu"),
        )
    recorded_prep_dtype: list[torch.dtype] = []
    from b12x.moe._shared.kernels.w4a16 import prepare as w4a16_prep_mod

    def fake_prepare_t256(**kwargs):
        recorded_prep_dtype.append(kwargs["params_dtype"])
        raise RuntimeError("stop-after-dtype-check")

    monkeypatch.setattr(w4a16_prep_mod, "prepare_trellis256_moe_weights", fake_prepare_t256)
    with pytest.raises(RuntimeError, match="stop-after-dtype-check"):
        prepare_b12x_trellis_v2_weights(
            plan=plan_2_3._impl,
            source=moe.TrellisSource(config=_make_mcg_config(), uniform_bits=2, fc2_uniform_bits=3),
            weights=native_stub,
            device=torch.device("cpu"),
            rotation_dtype=None,  # omitted!
        )
    assert recorded_prep_dtype == [torch.float16]

    # Should-Fix 5: ctrl_zero_region excludes write-before-read token_map and token_weights.
    bufs.barrier_count.fill_(7)
    bufs.token_map.fill_(12345)
    bufs.token_weights.fill_(2.5)
    bufs.ctrl_zero_region.zero_()
    assert int(bufs.barrier_count.item()) == 0
    assert torch.all(bufs.token_map == 12345)
    assert torch.all(bufs.token_weights == 2.5)

    # Should-Fix 4: fast_math is threaded through compile_exl3_mcg_mxfp8_prefill into
    # MoEDynamicKernelBackend, KernelCompileSpec, and Exl3McgMxfp8Launches.
    seen_dyn_fast_math: list[bool] = []
    seen_spec_fast_math: list[tuple[bool, object]] = []

    class _FakeDynBackend:
        def __init__(self, *args, **kwargs):
            seen_dyn_fast_math.append(bool(kwargs.get("fast_math")))

    class _FakeDynLaunch:
        def __init__(self, kernel, **kwargs):
            self.kernel = kernel

    def _fake_b12x_compile(launcher, *args, compile_spec=None, **kwargs):
        if compile_spec is not None and "dynamic_moe" in str(compile_spec):
            seen_spec_fast_math.append((seen_dyn_fast_math[-1], compile_spec))
        return lambda *a: None

    monkeypatch.setattr(mxfp8_mod, "MoEDynamicKernelBackend", _FakeDynBackend)
    monkeypatch.setattr(impl_mod, "_DynamicMoEW4A8Launch", _FakeDynLaunch)
    monkeypatch.setattr(mxfp8_mod, "b12x_compile", _fake_b12x_compile)
    monkeypatch.setattr(mxfp8_mod, "effective_cooperative_sms", lambda *a, **kw: 48)
    monkeypatch.setattr(mxfp8_mod, "current_cuda_stream", lambda: 0)
    l_false = mxfp8_mod.compile_exl3_mcg_mxfp8_prefill(
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        top_k=top_k,
        fc1_bits=2,
        fc2_bits=3,
        activation="situ",
        broadcast_svh=True,
        ids_dtype=torch.int32,
        device=torch.device("cpu"),
        fast_math=False,
    )
    l_true = mxfp8_mod.compile_exl3_mcg_mxfp8_prefill(
        num_experts=E,
        hidden_size=H,
        intermediate_size=I,
        top_k=top_k,
        fc1_bits=2,
        fc2_bits=3,
        activation="situ",
        broadcast_svh=True,
        ids_dtype=torch.int32,
        device=torch.device("cpu"),
        fast_math=True,
    )
    assert l_false.fast_math is False
    assert l_true.fast_math is True
    assert seen_dyn_fast_math == [False, True]
    assert len(seen_spec_fast_math) == 2
    assert seen_spec_fast_math[0][1] != seen_spec_fast_math[1][1]


def test_prewarm_w4a16_planned_launches_forwards_codebook_and_stages_to_mapped_direct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from b12x.moe.fused_moe import _impl as tp_moe_impl
    import b12x.moe._shared.kernels.w4a16.kernel.buffers as w4a16_buffers
    from b12x.moe._shared.kernels.w4a16.kernel.config import _W4A16_SMALL_M_DIRECT_MAX_M
    import b12x.moe._shared.kernels.w4a16.kernel.fused_launch as w4a16_fused_launch
    import b12x.moe._shared.kernels.w4a16.kernel.sum_launch as w4a16_sum_launch

    workspace = SimpleNamespace(
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        full_rotation=True,
        route_block_size_m=64,
        num_topk=8,
        route_E=160,
        weight_E=160,
        k=6144,
        n=2048,
        activation="silu",
        trellis_bits=3,
        fc2_trellis_bits=4,
        trellis_codebook="mcg",
        trellis_pair_kinds=None,
        trellis_tile_config=(64, 256, 64, 256),
        intermediate_hadamard=False,
    )
    fused_calls: list[dict[str, object]] = []
    monkeypatch.setattr(tp_moe_impl.torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(
        tp_moe_impl.torch.cuda,
        "is_current_stream_capturing",
        lambda: True,
    )
    monkeypatch.setattr(
        tp_moe_impl.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(
            multi_processor_count=188,
            shared_memory_per_block_optin=227 * 1024,
        ),
    )
    monkeypatch.setattr(tp_moe_impl, "get_active_sm_count", lambda _device: 188)
    monkeypatch.setattr(
        tp_moe_impl,
        "effective_cooperative_sms",
        lambda _device, reserve_sms=0, available_sms=None: (available_sms or 188) - reserve_sms,
    )
    monkeypatch.setattr(w4a16_buffers, "_rot_scales_dummy", lambda _device: None)
    monkeypatch.setattr(
        w4a16_fused_launch,
        "compile_w4a16_fused_moe",
        lambda **kwargs: fused_calls.append(kwargs) or object(),
    )
    monkeypatch.setattr(
        w4a16_sum_launch,
        "compile_w4a16_topk_sum",
        lambda **_kwargs: object(),
    )

    tp_moe_impl._prewarm_w4a16_planned_launches(
        workspace,
        token_counts=(256,),
        apply_router_weight_on_input=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=1.0,
        swiglu_clamp_after_silu=False,
        scale_format="e4m3_k32",
        weight_layout="trellis_t256",
        w13_layout="trellis_t256_proj",
        collect_activation_amax=False,
        pipeline_stages=4,
        fc1_pipeline_stages=3,
    )

    main_calls = [c for c in fused_calls if not c.get("direct_topk_routes", False)]
    direct_calls = [c for c in fused_calls if c.get("direct_topk_routes", False)]
    assert len(main_calls) == 2
    assert len(direct_calls) == 2 * _W4A16_SMALL_M_DIRECT_MAX_M
    for call in main_calls + direct_calls:
        assert call["trellis_codebook"] == "mcg"
        assert call["fc2_trellis_bits"] == 4
        assert call["pipeline_stages"] == 4
        assert call["fc1_pipeline_stages"] == 3

