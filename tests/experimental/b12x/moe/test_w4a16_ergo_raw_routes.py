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
                -32768,
                32767,
                (h_tiles, inter // 16, trellis_tile_i16(ub)),
                generator=gen,
                dtype=torch.int16,
            )
        )
        raw_dn.append(
            torch.randint(
                -32768,
                32767,
                (inter // 16, h_tiles, trellis_tile_i16(db)),
                generator=gen,
                dtype=torch.int16,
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
        rate = torch.tensor(
            [trellis_uniform_rate_byte(tier_bits[0])], dtype=torch.uint8
        )
    else:
        rate = torch.tensor(
            [
                [
                    trellis_uniform_rate_byte(up_bits_list[e]),
                    trellis_uniform_rate_byte(dn_bits_list[e]),
                ]
                for e in range(num_experts)
            ],
            dtype=torch.uint8,
        )
    in_sc = (torch.randn((num_experts, hidden), generator=gen) * 0.08 + 1.0).half()
    inter_sc = (torch.randn((num_experts, 2, inter), generator=gen) * 0.08 + 1.0).half()
    out_sc = (torch.randn((num_experts, hidden), generator=gen) * 0.08 + 1.0).half()
    return (
        codes,
        rate,
        in_sc,
        inter_sc,
        out_sc,
        raw_up,
        raw_dn,
        up_bits_list,
        dn_bits_list,
    )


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
    out = torch.full(
        (m, top_k, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )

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
            (
                ep.request(
                    name=f"ergo_routes_{uniform}_{num_experts}_{m}",
                    prepare_call=_make_call,
                ),
            )
        )
        scratch = _alloc(ep.scratch_specs())
        bnd = fused_moe.bind(
            a=x,
            experts=pe,
            topk_weights=w,
            topk_ids=ids,
            output=out,
            scratch=scratch,
            plan=ep,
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
    in_sc_d, inter_sc_d, out_sc_d = (
        in_sc.to(device),
        inter_sc.to(device),
        out_sc.to(device),
    )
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


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
def test_gpu_ergo_raw_routes_pool_arena_materialize_and_bind() -> None:
    """The W4A16 arena pool key/materialization/prewarm path binds routes outputs."""
    from b12x.moe.fused_moe._impl import (
        allocate_tp_moe_workspace_pool,
        b12x_moe_fp4,
        build_tp_moe_fp4_binding,
        materialize_tp_moe_arena_workspaces,
        TPMoEScratchCaps,
    )
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig

    device = torch.device("cuda")
    tier_bits, uniform = (3,), True
    num_experts, hidden, inter, top_k, m = 16, 256, 256, 4, 5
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
    src = TrellisSource(
        config=_mul1_config("uniform"),
        uniform_bits=tier_bits[0],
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

    gen = torch.Generator(device="cpu").manual_seed(4242)
    x = (torch.randn((m, hidden), generator=gen) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.stack(
        [
            torch.randperm(num_experts, generator=gen, dtype=torch.int32)[:top_k]
            for _ in range(m)
        ]
    ).to(device=device)
    ids[0, -1] = -1
    w = torch.ones((m, top_k), dtype=torch.float32, device=device)
    out = torch.full(
        (m, top_k, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    decode_config = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
    )
    caps = TPMoEScratchCaps(
        weight_plan=wp._impl,
        max_tokens=m,
        num_topk=top_k,
        device=device,
        decode_config=decode_config,
        quant_mode="w4a16",
        output_layout="routes",
        core_token_counts=(m,),
    )
    pool = allocate_tp_moe_workspace_pool()
    materialize_tp_moe_arena_workspaces(pool, caps=caps)
    workspace = next(iter(pool.workspaces.values()))
    assert workspace.raw_routes is True
    assert workspace.full_rotation_output is None
    binding = build_tp_moe_fp4_binding(
        scratch=pool,
        a=x,
        experts=pe._impl,
        topk_weights=w,
        topk_ids=ids,
        output=out,
        input_scales_static=True,
        quant_mode="w4a16",
        decode_config=decode_config,
    )
    assert binding.output_layout == "routes"
    assert binding.output.shape == (m, top_k, hidden)
    b12x_moe_fp4(binding=binding)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out).all()
    assert torch.equal(out[0, -1], torch.zeros_like(out[0, -1]))
    out_eager = out.clone()

    graph = torch.cuda.CUDAGraph()
    out.fill_(float("nan"))
    with torch.cuda.graph(graph):
        b12x_moe_fp4(binding=binding)
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(out, out_eager)

    lut = _mul1_lut_fp16(device)
    h128 = _hadamard_128(device)
    in_sc_d, inter_sc_d, out_sc_d = (
        in_sc.to(device),
        inter_sc.to(device),
        out_sc.to(device),
    )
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


@pytest.mark.skipif(not _sm12x_available(), reason="requires SM120/SM121 CUDA device")
@pytest.mark.parametrize(
    "tier_bits,uniform",
    [
        ((3,), True),
        ((2, 3, 4), False),
    ],
)
def test_gpu_ergo_raw_routes_fc2_gemm_bf16_overflow_parity_and_cudagraph(
    tier_bits: tuple[int | float, ...],
    uniform: bool,
) -> None:
    """Regression for L5.e206: relu2 > 100k and fc2_gemm > 120k must not overflow FP16."""
    device = torch.device("cuda")
    num_experts, hidden, inter, top_k, m = 16, 256, 256, 2, 4
    codes, rate, in_sc, inter_sc, out_sc, raw_up, raw_dn, up_bits_list, dn_bits_list = (
        _build_ergo_synthetic_layer(
            num_experts=num_experts,
            hidden=hidden,
            inter=inter,
            tier_bits=tier_bits,
            seed=5555 + len(tier_bits),
            uniform=uniform,
        )
    )
    lut = _mul1_lut_fp16(device)
    h128 = _hadamard_128(device)
    # Build scales so for expert 0:
    # - fc1_gemm stays safely < 1,000 in FP16
    # - relu2 reaches ~130,000 in BF16 (via inter_sc[0, 0])
    # - fc2_rot = had128(relu2 * inter_sc[0, 1]) stays safely < 15,000 in FP16
    # - fc2_gemm = fc2_rot @ Q_dn_rot^T exceeds 120,000 (> 65,504 FP16 max!)
    # - out = had128(fc2_gemm) * out_sc[0] stays finite in BF16 and > 65,504.
    in_sc.fill_(1.0)
    inter_sc.fill_(0.0)
    out_sc.fill_(1.0)
    w_up_base = _dequantize_mul1_matrix(
        raw_up[0],
        up_bits_list[0],
        in_sc[0],
        torch.ones(inter, dtype=torch.float16),
        lut,
        h128,
    )
    w_dn_base = _dequantize_mul1_matrix(
        raw_dn[0],
        dn_bits_list[0],
        torch.ones(inter, dtype=torch.float16),
        out_sc[0],
        lut,
        h128,
    )
    w_dn_svh = (
        w_dn_base.transpose(0, 1).reshape(inter, hidden // 128, 128) @ h128
    ).reshape(inter, hidden)
    # Align x with w_up row 0 (positive) and choose up_svh positive at channel c0 so only
    # channels aligned with w_dn_svh[:, 0] fire cleanly in relu2.
    x0 = torch.sign(w_up_base[0]).to(device=device, dtype=torch.float32)
    x0 = torch.where(x0 == 0, torch.ones_like(x0), x0) * 10.0
    x = x0.unsqueeze(0).expand(m, hidden).contiguous().to(torch.bfloat16)
    y_up_unit = x0 @ w_up_base.transpose(0, 1)
    # Only enable channels with positive y_up_unit so relu2 matches sign(w_dn_svh[:, 0]).
    pos_mask = (y_up_unit > 0.5) & (w_dn_svh[:, 0] > 0.0)
    assert int(pos_mask.sum()) >= 8
    target_act = 10_000.0
    up_svh_0 = torch.zeros(inter, dtype=torch.float32, device=device)
    up_svh_0[pos_mask] = (target_act**0.5) / y_up_unit[pos_mask].clamp_min(1e-3)
    # Clamp so fc1_gemm stays safely inside FP16 while relu2 hits ~10,000 per active channel;
    # scale up_svh and dn_suh carefully:
    # We want relu2 ~ 130,000 on at least one channel, and total fc2_gemm[:, 0] > 120,000.
    relu2_unit = (torch.relu(y_up_unit) * up_svh_0) ** 2
    # Scale top positive channel(s) to hit > 120k relu2 while keeping fc1_gemm < 1000.
    top_ch = torch.nonzero(pos_mask, as_tuple=False).flatten()[:16]
    # Keep fc1_gemm modest by setting a small gain on 16 channels where relu2 ~ 15,000..130,000.
    up_svh_0.zero_()
    up_svh_0[top_ch] = (140_000.0**0.5) / y_up_unit[top_ch].clamp_min(1e-3)
    # Use small dn_suh on the spike channels so fc2_rot < 50k while summing >120k in fc2_gemm.
    dn_suh_0 = torch.zeros(inter, dtype=torch.float32, device=device)
    dn_suh_0[top_ch] = 0.2
    # Check reference magnitudes.
    y_up_0 = y_up_unit * up_svh_0
    act_0 = (torch.relu(y_up_0) ** 2).to(torch.bfloat16).float()
    fc2_rot_0 = ((act_0 * dn_suh_0).reshape(inter // 128, 128) @ h128).reshape(inter)
    fc2_gemm_0 = act_0 @ (dn_suh_0.unsqueeze(1) * w_dn_svh)
    if float(fc2_gemm_0.abs().max()) < 120_000.0:
        gain = 140_000.0 / float(fc2_gemm_0.abs().max()).clamp_min(1e-6)
        dn_suh_0[top_ch] *= gain
        fc2_rot_0 = ((act_0 * dn_suh_0).reshape(inter // 128, 128) @ h128).reshape(
            inter
        )
        fc2_gemm_0 = act_0 @ (dn_suh_0.unsqueeze(1) * w_dn_svh)
    assert float(act_0.max()) > 100_000.0, f"act_0 max={float(act_0.max())}"
    assert float(fc2_rot_0.abs().max()) < 60_000.0, (
        f"fc2_rot max={float(fc2_rot_0.abs().max())}"
    )
    assert float(fc2_gemm_0.abs().max()) > 120_000.0, (
        f"fc2_gemm max={float(fc2_gemm_0.abs().max())}"
    )

    inter_sc[0, 0] = up_svh_0.cpu().half()
    inter_sc[0, 1] = dn_suh_0.cpu().half()
    # Set expert 0 output scale to 1.0 (and other experts stay zeroed).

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
    ep = fused_moe.plan_execution(
        experts=pe,
        capacity=ExecutionCapacity(max_tokens=m, top_k=top_k, output_layout="routes"),
    )
    ids = torch.tensor([[0, 1]] * m, dtype=torch.int32, device=device)
    w = torch.ones((m, top_k), dtype=torch.float32, device=device)
    out = torch.full(
        (m, top_k, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )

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
            (ep.request(name=f"ergo_fc2_overflow_{uniform}", prepare_call=_make_call),)
        )
        scratch = _alloc(ep.scratch_specs())
        bnd = fused_moe.bind(
            a=x,
            experts=pe,
            topk_weights=w,
            topk_ids=ids,
            output=out,
            scratch=scratch,
            plan=ep,
        )
        fused_moe.run(binding=bnd)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        out_eager = out.clone()

        graph = torch.cuda.CUDAGraph()
        out.fill_(float("nan"))
        with torch.cuda.graph(graph):
            fused_moe.run(binding=bnd)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        assert torch.equal(out, out_eager)

    in_sc_d, inter_sc_d, out_sc_d = (
        in_sc.to(device),
        inter_sc.to(device),
        out_sc.to(device),
    )
    w_up = _dequantize_mul1_matrix(
        raw_up[0], up_bits_list[0], in_sc_d[0], inter_sc_d[0, 0], lut, h128
    )
    w_dn = _dequantize_mul1_matrix(
        raw_dn[0], dn_bits_list[0], inter_sc_d[0, 1], out_sc_d[0], lut, h128
    )
    z = F.relu(x[0].float() @ w_up.transpose(0, 1))
    y_ref = (z * z) @ w_dn.transpose(0, 1)
    y_got = out[0, 0].float()
    assert float(y_got.abs().max()) > 65_504.0, f"got max={float(y_got.abs().max())}"
    rel = (y_got - y_ref).norm() / y_ref.norm().clamp_min(1e-6)
    assert float(rel) < 2e-2, f"rel_err={float(rel)}"


def test_materialize_tp_moe_arena_workspaces_rejects_projection_mixed_trellis() -> None:
    from b12x.moe.fused_moe._impl import (
        TPMoEScratchCaps,
        allocate_tp_moe_workspace_pool,
        materialize_tp_moe_arena_workspaces,
    )
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig

    wp = fused_moe.plan_weights(
        source=TrellisSource(
            config=_mul1_config("per_expert_projection"),
            tier_bits=(2, 3, 4),
            extent=TrellisExtent(
                global_intermediate_size=1024,
                first_slot=0,
                slot_count=8,
            ),
        ),
        activation=ActivationSpec(
            mode=ActivationMode.A16,
            nonlinearity="relu2",
            io_dtype=torch.bfloat16,
            rotation_dtype=torch.float16,
        ),
        geometry=MoEGeometry(num_experts=8, hidden_size=256, intermediate_size=256),
    )
    caps = TPMoEScratchCaps(
        weight_plan=wp._impl,
        max_tokens=16,
        num_topk=2,
        device=torch.device("cpu"),
        decode_config=MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_route_mode="packed",
        ),
        quant_mode="w4a16",
        output_layout="routes",
        core_token_counts=(16,),
    )
    pool = allocate_tp_moe_workspace_pool()
    with pytest.raises(
        ValueError, match="does not support projection-mixed Trellis workspaces"
    ):
        materialize_tp_moe_arena_workspaces(pool, caps=caps)
