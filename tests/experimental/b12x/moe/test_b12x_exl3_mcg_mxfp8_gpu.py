"""SM12x GPU end-to-end tests for asymmetric EXL3 MCG W4A16 and MXFP8 prefill.

Prepares and binds an asymmetric (fc1=2, fc2=3) EXL3 MCG routed MoE layer,
exercises execution across the M=255 (W4A16) / M=256 (MXFP8) dispatch boundary,
verifies MXFP8 prefill outputs against the W4A16 reference within stated
tolerances, checks shared-scratch replay determinism, and tests explicit
non-default CUDA stream execution.
"""

from __future__ import annotations

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe._shared.kernels.exl3_mcg_mxfp8 import run_exl3_mcg_mxfp8_prefill
from b12x.moe.fused_moe._impl import TPMoEScratchCaps, plan_tp_moe_scratch
from b12x.moe.fused_moe._tuning import MoeDecodeConfig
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
from b12x.moe.fused_moe.source import TrellisSource
from b12x.moe.fused_moe.weights import NativeTrellisWeights
from b12x.testing.reference.helpers import require_b12x


def _build_asymmetric_mcg_layer(
    *,
    num_experts: int = 16,
    hidden_size: int = 512,
    intermediate_size: int = 256,
    fc1_bits: int = 2,
    fc2_bits: int = 3,
    broadcast_svh: bool = True,
    device: torch.device,
):
    gen = torch.Generator(device="cpu").manual_seed(1337)
    k_tiles = hidden_size // 16
    n_tiles = intermediate_size // 16
    w13 = torch.randint(
        -32768,
        32768,
        (2, num_experts, k_tiles, n_tiles, 16 * fc1_bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    w2 = torch.randint(
        -32768,
        32768,
        (num_experts, n_tiles, k_tiles, 16 * fc2_bits),
        generator=gen,
        dtype=torch.int16,
    ).to(device)
    gate_suh = (
        torch.empty((1, hidden_size), dtype=torch.float32)
        .uniform_(0.5, 1.5, generator=gen)
        .to(device=device, dtype=torch.float16)
    )
    intermediate_rotations = (
        torch.empty((num_experts, 3 * intermediate_size), dtype=torch.float32)
        .uniform_(0.5, 1.5, generator=gen)
        .to(device=device, dtype=torch.float16)
    )
    down_svh_shape = (1, hidden_size) if broadcast_svh else (num_experts, hidden_size)
    down_svh = (
        torch.empty(down_svh_shape, dtype=torch.float32)
        .uniform_(0.5, 1.5, generator=gen)
        .to(device=device, dtype=torch.float16)
    )

    cfg = TrellisConfig(
        version=2,
        codebook=TrellisCodebook.MCG,
        rate=TrellisRateConfig(granularity=RateGranularity.UNIFORM),
        transform=TrellisTransformConfig(
            projection=TrellisProjectionTransform(kind="scaled_hadamard", block_size=128),
            expert=TrellisExpertTransform(kind="none"),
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
                vectors=(
                    ScaleGranularity.PER_LAYER
                    if broadcast_svh
                    else ScaleGranularity.PER_EXPERT
                ),
                gains=ScaleGranularity.NONE,
            ),
        ),
    )
    plan = moe.plan_weights(
        source=TrellisSource(
            config=cfg, uniform_bits=fc1_bits, fc2_uniform_bits=fc2_bits
        ),
        activation=moe.ActivationSpec(
            mode="a16",
            nonlinearity="situ",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    weights = NativeTrellisWeights(
        w13=w13,
        w2=w2,
        gate_suh=gate_suh,
        up_suh=gate_suh,
        intermediate_rotations=intermediate_rotations,
        down_svh=down_svh,
    )
    experts = moe.prepare_weights(plan=plan, weights=weights, device=device)
    return plan, experts


@pytest.mark.parametrize("broadcast_svh", [True, False])
def test_exl3_mcg_mxfp8_e2e_boundary_parity_shared_scratch_and_stream(
    broadcast_svh: bool,
) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    num_experts, hidden_size, intermediate_size, top_k = 16, 512, 256, 4

    plan, experts = _build_asymmetric_mcg_layer(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        fc1_bits=2,
        fc2_bits=3,
        broadcast_svh=broadcast_svh,
        device=device,
    )

    # Plan with MXFP8 prefill enabled (default) and W4A16-only reference.
    decode_cfg = MoeDecodeConfig(
        backend="w4a16", route_planner="packed", max_active_clusters=None
    )
    caps_mxfp8 = TPMoEScratchCaps(
        max_tokens=256,
        num_topk=top_k,
        device=device,
        weight_plan=plan._impl,
        quant_mode="w4a16",
        decode_config=decode_cfg,
        exl3_mcg_mxfp8_prefill=True,
    )
    caps_ref = TPMoEScratchCaps(
        max_tokens=256,
        num_topk=top_k,
        device=device,
        weight_plan=plan._impl,
        quant_mode="w4a16",
        decode_config=decode_cfg,
        exl3_mcg_mxfp8_prefill=False,
    )
    scratch_plan = plan_tp_moe_scratch(caps_mxfp8, prewarm_launches=True)
    ref_plan = plan_tp_moe_scratch(caps_ref, prewarm_launches=True)

    shared_buf = torch.empty(
        max(
            scratch_plan._scratch_specs[0].nbytes,
            ref_plan._scratch_specs[0].nbytes,
        ),
        dtype=torch.uint8,
        device=device,
    )
    scratch = {"tp_moe.scratch": shared_buf[: scratch_plan._scratch_specs[0].nbytes]}
    ref_scratch = {"tp_moe.scratch": shared_buf[: ref_plan._scratch_specs[0].nbytes]}

    gen = torch.Generator(device="cpu").manual_seed(2026)
    a256 = (
        torch.randn((256, hidden_size), generator=gen, dtype=torch.float32) * 0.25
    ).to(device=device, dtype=torch.bfloat16)
    scores = torch.randn((256, num_experts), generator=gen, dtype=torch.float32)
    topk_vals, topk_ids_cpu = torch.topk(scores, k=top_k, dim=-1)
    topk_weights256 = torch.softmax(topk_vals, dim=-1).to(
        device=device, dtype=torch.float32
    )
    topk_ids256 = topk_ids_cpu.to(device=device, dtype=torch.int32)

    # 1. M=255 selects W4A16, M=256 selects MXFP8.
    out_255 = torch.full((255, hidden_size), float("nan"), dtype=torch.bfloat16, device=device)
    b_255 = scratch_plan.bind(
        a=a256[:255],
        experts=experts._impl,
        topk_weights=topk_weights256[:255],
        topk_ids=topk_ids256[:255],
        scratch=scratch,
        output=out_255,
    )
    assert b_255.implementation == "w4a16"
    y_255 = b_255.run()
    assert torch.isfinite(y_255).all()

    out_256 = torch.full((256, hidden_size), float("nan"), dtype=torch.bfloat16, device=device)
    b_256 = scratch_plan.bind(
        a=a256,
        experts=experts._impl,
        topk_weights=topk_weights256,
        topk_ids=topk_ids256,
        scratch=scratch,
        output=out_256,
    )
    assert b_256.implementation == "exl3_mcg_mxfp8"
    y_256 = b_256.run().clone()
    assert torch.isfinite(y_256).all()

    # 2. Shared-scratch replay after W4A16 dirties the same arena (M=255 -> M=256).
    b_255_again = scratch_plan.bind(
        a=a256[:255],
        experts=experts._impl,
        topk_weights=topk_weights256[:255],
        topk_ids=topk_ids256[:255],
        scratch=scratch,
        output=torch.empty((255, hidden_size), dtype=torch.bfloat16, device=device),
    )
    y_255_again = b_255_again.run()
    assert torch.isfinite(y_255_again).all()

    b_256_replay = scratch_plan.bind(
        a=a256,
        experts=experts._impl,
        topk_weights=topk_weights256,
        topk_ids=topk_ids256,
        scratch=scratch,
        output=torch.full((256, hidden_size), float("nan"), dtype=torch.bfloat16, device=device),
    )
    y_256_replay = b_256_replay.run().clone()
    assert torch.isfinite(y_256_replay).all()

    # 3. Compare MXFP8 prefill against W4A16 reference at M=256 (E4M3 activation quantization
    #    tolerance: cosine similarity >= 0.99 and relative L2 error <= 0.12).
    out_ref = torch.empty((256, hidden_size), dtype=torch.bfloat16, device=device)
    b_ref = ref_plan.bind(
        a=a256,
        experts=experts._impl,
        topk_weights=topk_weights256,
        topk_ids=topk_ids256,
        scratch=ref_scratch,
        output=out_ref,
    )
    assert b_ref.implementation == "w4a16"
    y_ref = b_ref.run().float()
    assert torch.isfinite(y_ref).all()

    for label, y in (("first", y_256.float()), ("replay", y_256_replay.float())):
        cos = torch.nn.functional.cosine_similarity(
            y.reshape(-1), y_ref.reshape(-1), dim=0
        ).item()
        rel_l2 = (torch.linalg.norm(y - y_ref) / torch.linalg.norm(y_ref)).item()
        assert cos >= 0.99, f"{label} MXFP8 vs W4A16 cosine {cos:.5f} < 0.99"
        assert rel_l2 <= 0.12, f"{label} MXFP8 vs W4A16 rel_l2 {rel_l2:.5f} > 0.12"

    # 4. Explicit non-default CUDA stream execution (Should-Fix 4).
    if broadcast_svh:
        aux_stream = torch.cuda.Stream(device=device)
        aux_out = torch.full(
            (256, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
        )
        _prep = experts._impl.representation_for("w4a16")
        torch.cuda.synchronize(device)
        run_exl3_mcg_mxfp8_prefill(
            b_256.exl3_mcg_mxfp8_launches,
            b_256.exl3_mcg_mxfp8_buffers,
            x=a256,
            w13_flat=_prep.w13.view(torch.int32).reshape(-1),
            w2_flat=_prep.w2.view(torch.int32).reshape(-1),
            gate_suh=_prep.gate_suh.reshape(-1),
            intermediate_rotations=_prep.intermediate_rotations.reshape(-1),
            down_svh=_prep.down_svh.reshape(-1),
            topk_ids=topk_ids256.reshape(-1),
            topk_weights=topk_weights256.reshape(-1),
            output=aux_out,
            stream=aux_stream,
        )
        aux_stream.synchronize()
        assert torch.isfinite(aux_out).all()
        cos_stream = torch.nn.functional.cosine_similarity(
            aux_out.float().reshape(-1), y_ref.reshape(-1), dim=0
        ).item()
        assert cos_stream >= 0.99, f"explicit-stream cosine {cos_stream:.5f} < 0.99"


def test_exl3_mcg_mxfp8_capped_w4a16_arena_m255_and_m512() -> None:
    """Exercise opt-in exl3_mcg_mxfp8_cap_w4a16=True with max_tokens=512 across M=255 and M=512."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    num_experts = 8
    hidden_size = 512
    intermediate_size = 256
    top_k = 2
    fc1_bits = 2
    fc2_bits = 3

    torch.manual_seed(20261209)
    plan, experts = _build_asymmetric_mcg_layer(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        fc1_bits=fc1_bits,
        fc2_bits=fc2_bits,
        broadcast_svh=True,
        device=device,
    )
    decode_cfg = MoeDecodeConfig(
        backend="w4a16",
        route_planner="packed",
        max_active_clusters=None,
    )
    capped_plan = plan_tp_moe_scratch(
        TPMoEScratchCaps(
            max_tokens=512,
            num_topk=top_k,
            device=device,
            weight_plan=plan._impl,
            quant_mode="w4a16",
            decode_config=decode_cfg,
            exl3_mcg_mxfp8_prefill=True,
            exl3_mcg_mxfp8_cap_w4a16=True,
        ),
        prewarm_launches=True,
    )
    ref_plan = plan_tp_moe_scratch(
        TPMoEScratchCaps(
            max_tokens=512,
            num_topk=top_k,
            device=device,
            weight_plan=plan._impl,
            quant_mode="w4a16",
            decode_config=decode_cfg,
            exl3_mcg_mxfp8_prefill=False,
        ),
        prewarm_launches=True,
    )
    capped_nbytes = capped_plan.scratch_specs()[0].nbytes
    ref_nbytes = ref_plan.scratch_specs()[0].nbytes
    assert capped_nbytes <= ref_nbytes

    capped_scratch = {"tp_moe.scratch": torch.empty(capped_nbytes, dtype=torch.uint8, device=device)}
    ref_scratch = {"tp_moe.scratch": torch.empty(ref_nbytes, dtype=torch.uint8, device=device)}

    a512 = torch.randn((512, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    logits512 = torch.randn((512, num_experts), dtype=torch.float32, device=device)
    topk_vals, topk_idx = torch.topk(logits512, k=top_k, dim=-1)
    topk_weights512 = torch.softmax(topk_vals, dim=-1).to(torch.float32).contiguous()
    topk_ids512 = topk_idx.to(torch.int32).contiguous()

    b_255 = capped_plan.bind(
        a=a512[:255],
        experts=experts._impl,
        topk_weights=topk_weights512[:255],
        topk_ids=topk_ids512[:255],
        scratch=capped_scratch,
        output=torch.empty((255, hidden_size), dtype=torch.bfloat16, device=device),
    )
    assert b_255.implementation == "w4a16"
    y_255 = b_255.run()
    assert torch.isfinite(y_255).all()

    b_512 = capped_plan.bind(
        a=a512,
        experts=experts._impl,
        topk_weights=topk_weights512,
        topk_ids=topk_ids512,
        scratch=capped_scratch,
        output=torch.full((512, hidden_size), float("nan"), dtype=torch.bfloat16, device=device),
    )
    assert b_512.implementation == "exl3_mcg_mxfp8"
    y_512 = b_512.run().float()
    assert torch.isfinite(y_512).all()

    b_ref = ref_plan.bind(
        a=a512,
        experts=experts._impl,
        topk_weights=topk_weights512,
        topk_ids=topk_ids512,
        scratch=ref_scratch,
        output=torch.empty((512, hidden_size), dtype=torch.bfloat16, device=device),
    )
    assert b_ref.implementation == "w4a16"
    y_ref = b_ref.run().float()
    cos = torch.nn.functional.cosine_similarity(
        y_512.reshape(-1), y_ref.reshape(-1), dim=0
    ).item()
    rel_l2 = (torch.linalg.norm(y_512 - y_ref) / torch.linalg.norm(y_ref)).item()
    assert cos >= 0.99, f"capped M=512 MXFP8 vs W4A16 cosine {cos:.5f} < 0.99"
    assert rel_l2 <= 0.12, f"capped M=512 MXFP8 vs W4A16 rel_l2 {rel_l2:.5f} > 0.12"
