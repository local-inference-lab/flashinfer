"""Unit and GPU tests for lossless TP4-to-TP2 pair merging of P8 TrellisMX sidecars."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
from b12x.moe._shared.p8.rates import (
    PAIR_MIX_INCREMENT,
    PAIR_MIX_MULTIPLIER,
    PER_EXPERT_SCHEMA_V2,
    RATE_CODE,
    RATE_TILE_U32,
)
from b12x.moe._shared.p8.tp2_merge import merge_tp4_pair_to_tp2, open_tp2_pair
from b12x.moe.fused_moe.trellismx import (
    TrellisMxMetadata,
    TrellisMxPerExpertWeights,
    build_trellismx_weights,
)

from ._trellismx_data import GLM_RELEASE as _GLM_RELEASE

_REAL_SIDECAR_DIR = Path(_GLM_RELEASE) / "sidecars"


def _synthetic_per_expert_tp4_rank(
    *,
    rank: int,
    layer: int = 3,
    experts: int = 8,
    hidden: int = 256,
    local: int = 128,
    seed: int = 17,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    shared_gen = torch.Generator().manual_seed(100 + layer)
    rank_gen = torch.Generator().manual_seed(seed + rank * 97)
    rates_order = ("k2", "p25", "k3", "k4")
    counts = {"k2": 3, "p25": 2, "k3": 2, "k4": 1}
    expert_rate = torch.tensor([0, 1, 2, 0, 3, 1, 2, 0], dtype=torch.uint8)
    expert_slot = torch.tensor([0, 0, 0, 1, 0, 1, 1, 2], dtype=torch.uint16)

    tensors: dict[str, torch.Tensor] = {
        "gate_up_suh_fp16": torch.randn((hidden,), generator=shared_gen)
        .abs()
        .add_(0.5)
        .to(torch.float16),
        "down_svh_fp16": torch.randn((hidden,), generator=shared_gen)
        .abs()
        .add_(0.5)
        .to(torch.float16),
        "intermediate_scales_fp16": torch.randn((experts, 3 * local), generator=rank_gen)
        .abs()
        .add_(0.5)
        .to(torch.float16),
        "coupled_sign_draw_u8": torch.zeros((experts,), dtype=torch.uint8),
        "expert_rate_u8": expert_rate,
        "expert_slot_u16": expert_slot,
        "w13_scale_ue8m0": torch.randint(
            120, 134, (experts, 2 * local, hidden // 32), generator=rank_gen, dtype=torch.uint8
        ),
        "w2_scale_ue8m0": torch.randint(
            120, 134, (experts, hidden, local // 32), generator=rank_gen, dtype=torch.uint8
        ),
    }
    for rate in rates_order:
        count = counts[rate]
        words = 2 * RATE_TILE_U32[rate]
        tensors[f"w13_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (2, count, hidden // 16, local // 16, words),
            generator=rank_gen,
            dtype=torch.int16,
        )
        tensors[f"w2_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (count, local // 16, hidden // 16, words),
            generator=rank_gen,
            dtype=torch.int16,
        )

    meta: dict[str, str] = {
        "schema": PER_EXPERT_SCHEMA_V2,
        "layer": str(layer),
        "rank": str(rank),
        "tp_size": "4",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(local),
        "law": "procedural-npk",
        "alphabet": "e4m3",
        "scale": "ue8m0-k32",
        "compander_scale": "2.0",
        "pair_mix_multiplier": str(PAIR_MIX_MULTIPLIER),
        "pair_mix_increment": str(PAIR_MIX_INCREMENT),
        "rate_set": "k2,p25,k3,k4",
        "rate_assignment_sha256": "a" * 64,
        "scale_storage": "ue8m0",
        "weight_payload_bits": "123456",
        **{f"experts_{rate}": str(counts[rate]) for rate in rates_order},
    }
    for name, tensor in tensors.items():
        meta[f"sha256_{name}"] = tensor_sha256(tensor)
    return tensors, meta


def test_synthetic_tp4_pair_merge_layout_and_metadata() -> None:
    ta, ma = _synthetic_per_expert_tp4_rank(rank=0)
    tb, mb = _synthetic_per_expert_tp4_rank(rank=1)
    merged, meta = merge_tp4_pair_to_tp2(ta, ma, tb, mb, layer=3, tp2_rank=0)

    assert meta["tp_size"] == "2"
    assert meta["world_size"] == "2"
    assert meta["rank"] == "0"
    assert meta["local_intermediate_size"] == "256"
    assert meta["scale_storage"] == "ue8m0"
    assert meta["weight_payload_bits"] == str(123456 * 2)

    # intermediate_scales: [gate_a, gate_b, up_a, up_b, down_a, down_b]
    inter_m = merged["intermediate_scales_fp16"].reshape(8, 3, 256)
    inter_a = ta["intermediate_scales_fp16"].reshape(8, 3, 128)
    inter_b = tb["intermediate_scales_fp16"].reshape(8, 3, 128)
    assert torch.equal(inter_m[:, :, :128], inter_a)
    assert torch.equal(inter_m[:, :, 128:], inter_b)

    # w13_scale: [E, 2, 256, H//32]
    w13s_m = merged["w13_scale_ue8m0"].reshape(8, 2, 256, 8)
    assert torch.equal(w13s_m[:, :, :128, :], ta["w13_scale_ue8m0"].reshape(8, 2, 128, 8))
    assert torch.equal(w13s_m[:, :, 128:, :], tb["w13_scale_ue8m0"].reshape(8, 2, 128, 8))

    # w2_scale: [E, H, 256//32]
    assert torch.equal(merged["w2_scale_ue8m0"][:, :, :4], ta["w2_scale_ue8m0"])
    assert torch.equal(merged["w2_scale_ue8m0"][:, :, 4:], tb["w2_scale_ue8m0"])

    # Trellis banks concatenated along intermediate tile axis
    for rate in ("k2", "p25", "k3", "k4"):
        assert torch.equal(merged[f"w13_trellis_{rate}"][:, :, :, :8, :], ta[f"w13_trellis_{rate}"])
        assert torch.equal(merged[f"w13_trellis_{rate}"][:, :, :, 8:, :], tb[f"w13_trellis_{rate}"])
        assert torch.equal(merged[f"w2_trellis_{rate}"][:, :8, :, :], ta[f"w2_trellis_{rate}"])
        assert torch.equal(merged[f"w2_trellis_{rate}"][:, 8:, :, :], tb[f"w2_trellis_{rate}"])

    # Validates through TrellisMxMetadata + build_trellismx_weights with SHA-256 verification
    parsed = TrellisMxMetadata.from_sidecar(
        meta,
        num_experts=8,
        hidden_size=256,
        intermediate_size=256,
        top_k=2,
        global_intermediate_size=512,
    )
    weights = build_trellismx_weights(merged, parsed, verify_sha256=True, metadata=meta)
    assert isinstance(weights, TrellisMxPerExpertWeights)


def test_synthetic_tp4_pair_merge_rejects_mismatches() -> None:
    ta, ma = _synthetic_per_expert_tp4_rank(rank=0)
    tb, mb = _synthetic_per_expert_tp4_rank(rank=1)

    bad_tb = dict(tb)
    bad_tb["gate_up_suh_fp16"] = tb["gate_up_suh_fp16"].clone()
    bad_tb["gate_up_suh_fp16"][0] += 1.0
    with pytest.raises(RuntimeError, match="byte-identical"):
        merge_tp4_pair_to_tp2(ta, ma, bad_tb, mb, layer=3, tp2_rank=0)

    bad_mb = dict(mb)
    bad_mb["rate_assignment_sha256"] = "b" * 64
    with pytest.raises(RuntimeError, match="rate_assignment_sha256"):
        merge_tp4_pair_to_tp2(ta, ma, tb, bad_mb, layer=3, tp2_rank=0)

    with pytest.raises(RuntimeError, match="rank mismatch"):
        merge_tp4_pair_to_tp2(ta, ma, tb, mb, layer=3, tp2_rank=1)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not (_REAL_SIDECAR_DIR / "p8-layer-003-tp4-rank-0.safetensors").is_file(),
    reason="requires CUDA and real GLM-5.3 2.375bpw QEC sidecars",
)
def test_real_layer3_tp4_to_tp2_losslessness_gpu() -> None:
    from b12x.moe.fused_moe.trellismx_p8_runtime import (
        GLM53_PER_EXPERT_SERVING_OPTIONS,
        P8NativeTPMoE,
        compile_p8_programs,
    )

    device = torch.device("cuda")
    paths = [_REAL_SIDECAR_DIR / f"p8-layer-003-tp4-rank-{r}.safetensors" for r in range(4)]
    debug_opts = dataclasses.replace(GLM53_PER_EXPERT_SERVING_OPTIONS, debug_capture=True)

    gen = torch.Generator(device=device).manual_seed(20261125)
    m = 8
    x = torch.randn((m, 4096), device=device, dtype=torch.bfloat16, generator=gen) * 0.5
    logits = torch.randn((m, 288), device=device, dtype=torch.float32, generator=gen)
    tv, ti = torch.topk(logits, k=8, dim=-1)
    tw = F.softmax(tv, dim=-1).to(torch.float32).contiguous()
    ti = ti.to(torch.int32).contiguous()

    tp4_route = torch.zeros((m * 8, 4096), device=device, dtype=torch.float64)
    tp4_progs = None
    tp4_scratch = None
    for r in range(4):
        rt = P8NativeTPMoE(
            paths[r],
            device=device,
            tp_rank=r,
            layer=3,
            intermediate=512,
            world_size=4,
            options=debug_opts,
        )
        if tp4_progs is None:
            tp4_progs = compile_p8_programs(rt.program_spec, m, 0)
            (sp,) = rt.scratch_specs(device, m)
            tp4_scratch = torch.empty(sp.nbytes, dtype=torch.uint8, device=device)
        rt.install_compiled_programs(tp4_progs, m)
        out = torch.empty((m, 4096), device=device, dtype=torch.bfloat16)
        rt(x, tw, ti, out, scratch=tp4_scratch)
        torch.cuda.synchronize()
        tp4_route += rt.debug_tensors["route_output"].double()

    tp2_route = torch.zeros((m * 8, 4096), device=device, dtype=torch.float64)
    tp2_progs = None
    tp2_scratch = None
    for tp2_rank, pair in enumerate(((paths[0], paths[1]), (paths[2], paths[3]))):
        rt = P8NativeTPMoE(
            pair,
            device=device,
            tp_rank=tp2_rank,
            layer=3,
            intermediate=1024,
            world_size=2,
            options=debug_opts,
        )
        if tp2_progs is None:
            tp2_progs = compile_p8_programs(rt.program_spec, m, 0)
            (sp,) = rt.scratch_specs(device, m)
            tp2_scratch = torch.empty(sp.nbytes, dtype=torch.uint8, device=device)
        rt.install_compiled_programs(tp2_progs, m)
        out = torch.empty((m, 4096), device=device, dtype=torch.bfloat16)
        rt(x, tw, ti, out, scratch=tp2_scratch)
        torch.cuda.synchronize()
        tp2_route += rt.debug_tensors["route_output"].double()

    cos = F.cosine_similarity(
        tp2_route.reshape(1, -1), tp4_route.reshape(1, -1), dim=-1
    ).item()
    assert cos >= 0.999999, f"FP32 route cosine {cos} below 0.999999"
    # Verify open_tp2_pair exposes expected TP2 schema and shapes
    with open_tp2_pair((paths[0], paths[1]), layer=3, rank=0) as src:
        assert src.metadata()["tp_size"] == "2"
        assert src.metadata()["local_intermediate_size"] == "1024"
