"""SM120/SM121 CUDA parity and graph-replay tests for Ergo raw_routes EXL3 MUL1 MoE."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from b12x.moe import fused_moe
from b12x.moe._shared.trellis_codebooks import (
    trellis_half_bits,
    trellis_tile_i16,
    trellis_uniform_rate_byte,
)
from b12x.moe.fused_moe import (
    ActivationMode,
    ActivationSpec,
    ExecutionCapacity,
    MoEGeometry,
    ScaleFactors,
    TrellisConfig,
    TrellisExtent,
    TrellisSource,
    TrellisWeights,
)
from b12x.preparation import PreparationSession, PreparedCall

from .test_w4a16_ungated_mixed_mul1 import (
    _dequantize_mul1_matrix,
    _hadamard_128,
    _mul1_config,
    _mul1_lut_fp16,
    _sm12x_available,
)


def _build_ergo_synthetic_layer(
    *,
    num_experts: int,
    hidden: int,
    inter: int,
    tier_bits: tuple[int | float, ...],
    seed: int,
    uniform: bool,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    slots = inter // 32
    h_tiles = hidden // 16
    raw_up, raw_dn = [], []
    up_bits_list, dn_bits_list = [], []
    for e in range(num_experts):
        if uniform:
            ub = db = tier_bits[0]
        else:
            ub = tier_bits[e % len(tier_bits)]
            # Exercise asymmetric up != down widths.
            db = tier_bits[(e + 1) % len(tier_bits)]
        up_bits_list.append(ub)
        dn_bits_list.append(db)
        raw_up.append(
            torch.randint(
                -32768, 32767, (h_tiles, inter // 16, trellis_tile_i16(ub)),
                generator=gen, dtype=torch.int16,
            )
        )
        raw_dn.append(
            torch.randint(
                -32768, 32767, (inter // 16, h_tiles, trellis_tile_i16(db)),
                generator=gen, dtype=torch.int16,
            )
        )

    def _section_bytes(bits: int | float) -> int:
        return h_tiles * 32 * trellis_half_bits(bits)

    row_bytes = sum(
        _section_bytes(up_bits_list[e]) + _section_bytes(dn_bits_list[e])
        for e in range(num_experts)
    )
    codes = torch.empty((slots, row_bytes), dtype=torch.uint8)
    cursor = 0
    for e in range(num_experts):
        u_sec = _section_bytes(up_bits_list[e])
        d_sec = _section_bytes(dn_bits_list[e])
        u_t = (
            raw_up[e]
            .reshape(h_tiles, slots, 2, trellis_tile_i16(up_bits_list[e]))
            .permute(1, 2, 0, 3)
            .contiguous()
            .view(torch.uint8)
            .reshape(slots, u_sec)
        )
        d_t = (
            raw_dn[e]
            .reshape(slots, 2, h_tiles, trellis_tile_i16(dn_bits_list[e]))
            .contiguous()
            .view(torch.uint8)
            .reshape(slots, d_sec)
        )
        codes[:, cursor : cursor + u_sec].copy_(u_t)
        cursor += u_sec
        codes[:, cursor : cursor + d_sec].copy_(d_t)
        cursor += d_sec
    assert cursor == row_bytes

    if uniform:
        rate = torch.tensor([trellis_uniform_rate_byte(tier_bits[0])], dtype=torch.uint8)
    else:
        rate = torch.tensor(
            [
                [trellis_uniform_rate_byte(up_bits_list[e]), trellis_uniform_rate_byte(dn_bits_list[e])]
                for e in range(num_experts)
            ],
            dtype=torch.uint8,
        )
    in_sc = (torch.randn((num_experts, hidden), generator=gen) * 0.08 + 1.0).half()
    inter_sc = (torch.randn((num_experts, 2, inter), generator=gen) * 0.08 + 1.0).half()
    out_sc = (torch.randn((num_experts, hidden), generator=gen) * 0.08 + 1.0).half()
    return codes, rate, in_sc, inter_sc, out_sc, raw_up, raw_dn, up_bits_list, dn_bits_list


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
@pytest.mark.parametrize(
    "tier_bits,uniform,num_experts,hidden,inter,top_k,m",
    [
        ((3,), True, 16, 256, 256, 4, 5),
        ((4,), True, 16, 256, 256, 4, 16),
        ((2, 3), False, 16, 256, 256, 4, 5),
        ((3, 4), False, 16, 256, 256, 4, 16),
        ((2, 3, 4), False, 16, 256, 256, 4, 5),
        ((3, 4), False, 256, 8192, 1024, 8, 1),
        ((2, 3, 4), False, 256, 8192, 1024, 8, 16),
    ],
)
def test_gpu_ergo_raw_routes_relu2_mul1_parity_and_cudagraph(
    tier_bits: tuple[int | float, ...],
    uniform: bool,
    num_experts: int,
    hidden: int,
    inter: int,
    top_k: int,
    m: int,
) -> None:
    device = torch.device("cuda")
    codes, rate, in_sc, inter_sc, out_sc, raw_up, raw_dn, up_bits_list, dn_bits_list = (
        _build_ergo_synthetic_layer(
            num_experts=num_experts,
            hidden=hidden,
            inter=inter,
            tier_bits=tier_bits,
            seed=2026 + num_experts + hidden + m + len(tier_bits),
            uniform=uniform,
        )
    )
    cfg = _mul1_config("uniform" if uniform else "per_expert_projection")
    src = TrellisSource(
        config=cfg,
        uniform_bits=tier_bits[0] if uniform else None,
        tier_bits=None if uniform else tier_bits,
        extent=TrellisExtent(
            global_intermediate_size=inter * 4,
            first_slot=0,
            slot_count=inter // 32,
        ),
    )
    wp = fused_moe.plan_weights(
        source=src,
        activation=ActivationSpec(
            mode=ActivationMode.A16,
            nonlinearity="relu2",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    pe = fused_moe.prepare_weights(
        plan=wp,
        weights=TrellisWeights(
            codes=codes,
            rate=rate,
            input_scales=ScaleFactors(vectors=in_sc),
            intermediate_scales=ScaleFactors(vectors=inter_sc),
            output_scales=ScaleFactors(vectors=out_sc),
        ),
        device=device,
    )
    assert fused_moe.supports_route_output(pe)

    ep = fused_moe.plan_execution(
        experts=pe,
        capacity=ExecutionCapacity(max_tokens=m, top_k=top_k, output_layout="routes"),
    )

    gen = torch.Generator(device="cpu").manual_seed(42 + m)
    x = (torch.randn((m, hidden), generator=gen) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.stack(
        [
            torch.randperm(num_experts, generator=gen, dtype=torch.int32)[:top_k]
            for _ in range(m)
        ]
    ).to(device=device)
    # Mark an inactive route to verify zeroing.
    ids[0, -1] = -1
    w = torch.ones((m, top_k), dtype=torch.float32, device=device)
    out = torch.full((m, top_k, hidden), float("nan"), dtype=torch.bfloat16, device=device)

    def _alloc(specs):
        return {
            s.name: torch.empty(s.nbytes, dtype=torch.uint8, device=device)
            for s in specs
        }

    def _make_call(state):
        scr = _alloc(state.scratch.scratch_specs())
        bnd = state.bind(
            a=x, experts=pe, topk_weights=w, topk_ids=ids, output=out, scratch=scr
        )
        return PreparedCall(run=lambda: state.run(binding=bnd), produce=lambda: None)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (ep.request(name=f"ergo_routes_{uniform}_{num_experts}_{m}", prepare_call=_make_call),)
        )
        scratch = _alloc(ep.scratch_specs())
        bnd = fused_moe.bind(
            a=x, experts=pe, topk_weights=w, topk_ids=ids, output=out, scratch=scratch, plan=ep
        )
        for buf in scratch.values():
            buf.fill_(0xFF)
        fused_moe.run(binding=bnd)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        assert torch.equal(out[0, -1], torch.zeros_like(out[0, -1]))
        out_eager = out.clone()

        graph = torch.cuda.CUDAGraph()
        out.fill_(float("nan"))
        with torch.cuda.graph(graph):
            fused_moe.run(binding=bnd)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(out, out_eager)

    # Independent PyTorch reference parity on sampled active routes.
    lut = _mul1_lut_fp16(device)
    h128 = _hadamard_128(device)
    in_sc_d, inter_sc_d, out_sc_d = in_sc.to(device), inter_sc.to(device), out_sc.to(device)
    checked = 0
    for t in range(min(m, 2)):
        for r in range(min(top_k, 3)):
            e = int(ids[t, r].item())
            if e < 0:
                continue
            w_up = _dequantize_mul1_matrix(
                raw_up[e], up_bits_list[e], in_sc_d[e], inter_sc_d[e, 0], lut, h128
            )
            w_dn = _dequantize_mul1_matrix(
                raw_dn[e], dn_bits_list[e], inter_sc_d[e, 1], out_sc_d[e], lut, h128
            )
            z = F.relu(x[t].float() @ w_up.transpose(0, 1))
            y_ref = (z * z) @ w_dn.transpose(0, 1)
            y_got = out[t, r].float()
            rel = (y_got - y_ref).norm() / y_ref.norm().clamp_min(1e-6)
            assert float(rel) < 2e-2, f"t={t} r={r} e={e} rel_err={float(rel)}"
            checked += 1
    assert checked > 0
