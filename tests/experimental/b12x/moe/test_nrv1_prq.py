"""PRQ1 (NRV1 dual32 G128), PRQ2 W2-s per-expert A4 rescaling, and PRQ2 G16/G32 checks."""

from __future__ import annotations

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe._shared.kernels.w4a16.nrv2 import pack_nrv1_matrix


_E2M1_TABLE = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def decode_nrv1_dual32(seeds: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact PRQ1 dual32 G128 reference decode (§6.1)."""
    s = seeds.long()
    w_lo = (s * 1664525 + 1013904223) & 0xFFFFFFFF
    w_hi = (s * 1103515245 + 12345) & 0xFFFFFFFF
    shifts = torch.arange(8, device=seeds.device) * 4
    nib_lo = (w_lo[..., None] >> shifts) & 0xF
    nib_hi = (w_hi[..., None] >> shifts) & 0xF
    nibbles = torch.cat((nib_lo, nib_hi), dim=-1).flatten(-2)
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=seeds.device)
    return lut[nibbles] * scales.float().repeat_interleave(128, dim=-1)


def decode_nrv2(seeds: torch.Tensor, scales: torch.Tensor, group: int) -> torch.Tensor:
    """Exact PRQ2 reference decode (§6.1)."""
    words = (seeds.long() * 1664525 + 1013904223) & 0xFFFFFFFF
    shifts = torch.arange(8, device=seeds.device) * 4
    indices = ((words[..., None] >> shifts) & 0xF).flatten(-2)
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=seeds.device)
    return lut[indices] * scales.float().repeat_interleave(group, dim=-1)


def rescale_e4m3_w2s_reference(
    scale_mag: torch.Tensor, prefill_global: torch.Tensor
) -> torch.Tensor:
    """Reference PRQ2 W2-s (§6.3) scale-magnitude table T_{G_wt}[b_mag]."""
    mag = scale_mag & 0x7F
    val = mag.view(torch.float8_e4m3fn).float()
    g = prefill_global.float()
    while g.ndim < val.ndim:
        g = g.unsqueeze(-1)
    num = val * 6.0
    denom = g * 6.0
    scaled = torch.clamp(num / denom, max=448.0)
    rescaled = scaled.to(torch.float8_e4m3fn).view(torch.uint8) & 0x7F
    return torch.where(mag == 0, torch.zeros_like(rescaled), rescaled)


def expand_nrv2_projection_w2s(
    seeds: torch.Tensor,
    scales: torch.Tensor,
    prefill_global: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand PRQ2 G128 weights to equivalent ModelOpt NVFP4 under W2-s (§6.3)."""
    e, n, k8 = seeds.shape
    k = k8 * 8
    words = (seeds.long() * 1664525 + 1013904223) & 0xFFFFFFFF
    scale_bytes = scales.view(torch.uint8)
    signs = (scale_bytes.long() >> 7).repeat_interleave(16, dim=-1)
    words = words ^ (signs * 0x88888888)
    shifts = torch.arange(4, device=seeds.device) * 8
    payload = ((words[..., None] >> shifts) & 0xFF).to(torch.uint8).flatten(-2)
    rescaled_mag = rescale_e4m3_w2s_reference(scale_bytes, prefill_global)
    magnitude = rescaled_mag.repeat_interleave(8, dim=-1)
    swizzled = (
        magnitude.reshape(e, n // 128, 4, 32, k // 64, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, -1)
    )
    return payload, swizzled


def _make_nrv1_raw(e: int, n: int, k: int, *, seed: int = 101):
    gen = torch.Generator().manual_seed(seed)
    seeds = torch.randint(0, 65536, (e, n, k // 16), generator=gen).to(torch.uint16)
    values = torch.tensor(
        [0.0, -0.0, 2**-9, -(2**-9), 0.03125, -0.03125, 0.0625, -0.0625]
    )
    indices = torch.randint(len(values), (e, n, k // 128), generator=gen)
    scales = values[indices].to(torch.float8_e4m3fn)
    return seeds, scales


def _make_nrv2_raw(e: int, n: int, k: int, group: int, *, seed: int = 202):
    gen = torch.Generator().manual_seed(seed)
    seeds = torch.randint(0, 65536, (e, n, k // 8), generator=gen).to(torch.uint16)
    values = torch.tensor(
        [
            0.0,
            -0.0,
            2**-9,
            -(2**-9),
            0.00390625,
            -0.00390625,
            0.0078125,
            -0.0078125,
            0.015625,
            -0.015625,
        ]
    )
    indices = torch.randint(len(values), (e, n, k // group), generator=gen)
    scales = values[indices].to(torch.float8_e4m3fn)
    return seeds, scales


def _run_planned_moe(
    experts,
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    deterministic_output: bool = True,
    override=None,
    fast_math: bool = False,
):
    from b12x.preparation import PreparationSession, PreparedCall

    tokens, topk = ids.shape
    plan = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
        routing=moe.RoutingSpec(deterministic_output=deterministic_output),
        invocation={"fast_math": fast_math},
        override=override,
    )

    def prepare_for(n_tok):
        def prepare_call(state):
            scratch = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=x.device)
                for spec in state.scratch.scratch_specs()
            )
            out = torch.empty_like(x[:n_tok])
            binding = state.bind(
                a=x[:n_tok],
                topk_ids=ids[:n_tok],
                topk_weights=weights[:n_tok],
                output=out,
                scratch=scratch,
            )
            return PreparedCall(
                run=lambda: state.run(binding), output=out, owners=(scratch, binding)
            )

        return prepare_call

    with PreparationSession(
        device=x.device, autotune=False, compile_workers=0
    ) as session:
        if hasattr(plan, "variants"):
            request = plan.request(
                name="prq-test",
                prepare_calls={n: prepare_for(n) for n in plan.token_counts},
            )
        else:
            request = plan.request(
                name="prq-test",
                prepare_call=prepare_for(tokens),
            )
        session.prepare((request,))
        output = torch.empty_like(x)
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=x.device)
            for spec in plan.scratch_specs()
        )
        binding = moe.bind(
            plan,
            a=x,
            topk_ids=ids,
            topk_weights=weights,
            output=output,
            scratch=scratch,
        )
        moe.run(binding=binding)
        torch.cuda.synchronize()
        return plan, binding, scratch, output.clone()


def _relu2_reference(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
) -> torch.Tensor:
    """Exact BF16-rounded per-route FP32 reference for non-gated ReLU2 MoE."""
    tokens, hidden = x.shape
    topk = ids.shape[1]
    out = torch.zeros(tokens, hidden, dtype=torch.float32, device=x.device)
    for t in range(tokens):
        xt = x[t].float()
        for r in range(topk):
            e = int(ids[t, r])
            h = (xt @ up_w[e].T).bfloat16().float()
            h = h.relu().square().bfloat16().float()
            out[t] += (h @ down_w[e].T).bfloat16().float() * weights[t, r].float()
    return out


# ---------------------------------------------------------------------------
# CPU / Normative Unit Tests
# ---------------------------------------------------------------------------


def test_prq1_dual32_normative_vectors():
    """Verify PRQ1 §7.1 normative dual32 seed expansion vectors."""
    vectors = (
        (0x0000, 0x3C6EF35F, 0x00003039, 0x000030393C6EF35F),
        (0x1234, 0x0AC49803, 0x4DCBC85D, 0x4DCBC85D0AC49803),
    )
    for seed, expected_lo, expected_hi, expected_u64 in vectors:
        w_lo = (1664525 * seed + 1013904223) & 0xFFFFFFFF
        w_hi = (1103515245 * seed + 12345) & 0xFFFFFFFF
        assert w_lo == expected_lo
        assert w_hi == expected_hi
        assert ((w_hi << 32) | w_lo) == expected_u64

    # Verify decode_nrv1_dual32 produces the exact E2M1 nibbles for s=0x0000 and s=0x1234.
    seeds = torch.tensor([[[0x0000, 0x1234]]], dtype=torch.uint16)
    scales = torch.ones((1, 1, 1), dtype=torch.float8_e4m3fn)
    decoded = decode_nrv1_dual32(
        torch.cat([seeds, torch.zeros((1, 1, 6), dtype=torch.uint16)], dim=-1),
        scales,
    )[0, 0, :32]
    expected_0 = [_E2M1_TABLE[(0x000030393C6EF35F >> (4 * i)) & 0xF] for i in range(16)]
    expected_1 = [_E2M1_TABLE[(0x4DCBC85D0AC49803 >> (4 * i)) & 0xF] for i in range(16)]
    assert torch.equal(
        decoded, torch.tensor(expected_0 + expected_1, dtype=torch.float32)
    )


def test_prq1_public_api_and_compact_packing():
    """Verify PackedSource(format='nrv1'), NRV1Weights export, and pack_nrv1_matrix."""
    src = moe.PackedSource(format="nrv1")
    assert src.format is moe.PackedSourceFormat.NRV1
    assert src.nrv2_group_size == 128
    assert src.nrv1_codebook == "dual32"

    src2 = moe.PackedSource(format="nrv1", nrv2_group_size=128, nrv1_codebook="dual32")
    assert src == src2

    with pytest.raises(ValueError, match="scale group"):
        moe.PackedSource(format="nrv1", nrv2_group_size=64)
    with pytest.raises(ValueError, match="codebook"):
        moe.PackedSource(format="nrv1", nrv1_codebook="other")
    with pytest.raises(ValueError, match="nrv1_codebook"):
        moe.PackedSource(format="nrv2", nrv1_codebook="dual32")

    e, n, k = 3, 128, 256
    seeds, scales = _make_nrv1_raw(e, n, k)
    packed, metadata = pack_nrv1_matrix(seeds, scales, group_size=128)
    assert packed.numel() * 4 + metadata.numel() == seeds.numel() * 2 + scales.numel()
    # Unpack and verify bit-exact preservation of seeds and signed scales.
    restored = (
        packed.view(torch.uint16)
        .reshape(e, k // 16, n // 16, 8, 2)
        .transpose(-2, -1)
        .reshape(e, k // 16, n)
        .permute(0, 2, 1)
    )
    restored_scales = (
        metadata.reshape(e, k // 128, n // 16, 8, 2)
        .transpose(-2, -1)
        .reshape(e, k // 128, n)
        .permute(0, 2, 1)
    )
    assert torch.equal(restored, seeds)
    assert torch.equal(restored_scales, scales.view(torch.uint8))

    # Reject NaN E4M3 scale bytes 0x7F and 0xFF.
    for nan_byte in (0x7F, 0xFF):
        bad = scales.view(torch.uint8).clone()
        bad[0, 0, 0] = nan_byte
        with pytest.raises(ValueError, match="finite"):
            pack_nrv1_matrix(seeds, bad.view(torch.float8_e4m3fn), group_size=128)


def test_w2s_unit_global_is_bitwise_identity():
    """Verify T_{1.0}[b_mag] == b_mag for all 127 non-NaN unsigned E4M3 codes."""
    all_mag = torch.arange(0, 127, dtype=torch.uint8)
    unit = torch.tensor(1.0, dtype=torch.float32)
    rescaled = rescale_e4m3_w2s_reference(all_mag, unit)
    assert torch.equal(rescaled, all_mag)


# ---------------------------------------------------------------------------
# GPU Tests: PRQ1 (NRV1 dual32 G128) on w4a16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("intermediate", [1280, 1536, 2048])
@pytest.mark.parametrize("tokens", [1, 8, 128])
def test_nrv1_w4a16_bolt_parity_and_graph_capture(tokens, intermediate, monkeypatch):
    """Verify PRQ1 dual32 G128 numerical parity, C=8 split schedule, and graph replay."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)

    e, h, topk = 256, 1024, 22
    up_seeds, up_scales = [
        t.to(device) for t in _make_nrv1_raw(e, intermediate, h, seed=31)
    ]
    down_seeds, down_scales = [
        t.to(device) for t in _make_nrv1_raw(e, h, intermediate, seed=37)
    ]

    weight_plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv1", nrv1_codebook="dual32"),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(
            num_experts=e, hidden_size=h, intermediate_size=intermediate
        ),
    )
    experts = moe.prepare_weights(
        plan=weight_plan,
        weights=moe.NRV1Weights(
            w13_seeds=up_seeds,
            w13_scales=up_scales,
            w2_seeds=down_seeds,
            w2_scales=down_scales,
        ),
    )

    gen = torch.Generator().manual_seed(1000 + tokens * 17 + intermediate)
    x = (torch.randn(tokens, h, generator=gen) * 0.25).bfloat16().to(device)
    ids = torch.stack(
        [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    route_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), dim=-1).to(
        device
    )

    override = None
    if tokens == 8:
        override = moe.MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_route_mode="packed",
            w4a16_packed_schedule="split",
            w4a16_block_size_m=8,
            w4a16_tile_config=(128, 128, 128, 128),
            w4a16_pipeline_stages=2,
        )

    plan, binding, scratch, actual = _run_planned_moe(
        experts,
        x,
        ids,
        route_weights,
        deterministic_output=True,
        override=override,
        fast_math=False,
    )

    # Decode only the active experts for the reference to keep runtime fast.
    active = sorted(ids.unique().tolist())
    up_ref = {
        idx: decode_nrv1_dual32(up_seeds[idx : idx + 1], up_scales[idx : idx + 1])[0]
        for idx in active
    }
    down_ref = {
        idx: decode_nrv1_dual32(down_seeds[idx : idx + 1], down_scales[idx : idx + 1])[
            0
        ]
        for idx in active
    }
    expected = torch.zeros(tokens, h, dtype=torch.float32, device=device)
    for t in range(tokens):
        xt = x[t].float()
        for r in range(topk):
            ex = int(ids[t, r])
            mid = (
                (xt @ up_ref[ex].T)
                .bfloat16()
                .float()
                .relu()
                .square()
                .bfloat16()
                .float()
            )
            expected[t] += (mid @ down_ref[ex].T).bfloat16().float() * route_weights[
                t, r
            ].float()

    actual_f = actual.float()
    assert torch.isfinite(actual_f).all()
    rel_l2 = (actual_f - expected).norm() / expected.norm().clamp_min(1e-10)
    assert rel_l2 < 0.015, f"tokens={tokens} I={intermediate} rel_l2={rel_l2.item()}"

    # Verify CUDA graph capture + replay + zero allocation under frozen resolution.
    if intermediate == 2048:
        out_buf = torch.empty_like(x)
        graph_binding = moe.bind(
            plan,
            a=x,
            topk_ids=ids,
            topk_weights=route_weights,
            output=out_buf,
            scratch=scratch,
        )
        # Warm once, then capture and replay under kernel_resolution_guard.
        with kernel_resolution_guard():
            moe.run(binding=graph_binding)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                moe.run(binding=graph_binding)
            torch.cuda.synchronize()
            out_buf.zero_()
            mem_before = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize()
            mem_after = torch.cuda.memory_allocated(device)
            assert mem_after == mem_before
            assert torch.equal(out_buf.view(torch.int16), actual.view(torch.int16))


# ---------------------------------------------------------------------------
# GPU Tests: PRQ2 W2-s (§6.3) Hybrid A16 Decode + A4 Prefill + Micro
# ---------------------------------------------------------------------------


def test_prq2_w2s_hybrid_a16_decode_and_a4_prefill(monkeypatch):
    """Verify PRQ2 W2-s per-expert prefill_global & input_scale on hybrid A16/A4."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.moe.nrv2_validation import check_a4_equivalence

    device = require_b12x()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)

    e, h, inter, topk = 256, 1024, 2048, 22
    up_seeds, up_scales = [
        t.to(device) for t in _make_nrv2_raw(e, inter, h, 128, seed=41)
    ]
    down_seeds, down_scales = [
        t.to(device) for t in _make_nrv2_raw(e, h, inter, 128, seed=43)
    ]

    gen = torch.Generator().manual_seed(777)
    # Realistic per-expert prefill_global (~3.5e-5..1.7e-4) and input_scale (~5e-4..2.2e-2).
    w13_pg = (3.5e-5 + torch.rand(e, generator=gen) * (1.7e-4 - 3.5e-5)).to(
        device=device, dtype=torch.float32
    )
    w2_pg = (3.5e-5 + torch.rand(e, generator=gen) * (1.7e-4 - 3.5e-5)).to(
        device=device, dtype=torch.float32
    )
    up_input_scale = (5e-4 + torch.rand(e, generator=gen) * (2.2e-2 - 5e-4)).to(
        device=device, dtype=torch.float32
    )
    down_input_scale = (5e-4 + torch.rand(e, generator=gen) * (2.2e-2 - 5e-4)).to(
        device=device, dtype=torch.float32
    )
    a1_gscale = (1.0 / up_input_scale).contiguous()
    a2_gscale = (1.0 / down_input_scale).contiguous()

    nrv2_w2s_weights = moe.NRV2Weights(
        w13_seeds=up_seeds,
        w13_scales=up_scales,
        w2_seeds=down_seeds,
        w2_scales=down_scales,
        w13_prefill_global=w13_pg,
        w2_prefill_global=w2_pg,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
    )
    nrv2_unit_weights = moe.NRV2Weights(
        w13_seeds=up_seeds,
        w13_scales=up_scales,
        w2_seeds=down_seeds,
        w2_scales=down_scales,
    )

    geometry = moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=inter)
    hybrid_plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv2", nrv2_group_size=128),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16, a16_max_tokens=64
        ),
        geometry=geometry,
    )
    a4_plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv2", nrv2_group_size=128),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=geometry,
    )
    a16_plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv2", nrv2_group_size=128),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=geometry,
    )

    hybrid_w2s = moe.prepare_weights(plan=hybrid_plan, weights=nrv2_w2s_weights)
    a4_w2s = moe.prepare_weights(plan=a4_plan, weights=nrv2_w2s_weights)
    a16_unit = moe.prepare_weights(plan=a16_plan, weights=nrv2_unit_weights)

    # Zero duplicate weight/scale storage: A4/hybrid planes alias source tensors.
    assert hybrid_w2s.w1_fp4.data_ptr() == up_seeds.data_ptr()
    assert hybrid_w2s.w2_fp4.data_ptr() == down_seeds.data_ptr()
    assert hybrid_w2s.w1_blockscale.data_ptr() == up_scales.data_ptr()
    assert hybrid_w2s.w2_blockscale.data_ptr() == down_scales.data_ptr()

    # Build expanded ModelOpt NVFP4 W2-s (§6.3) reference experts.
    exp_w1, exp_w1s = expand_nrv2_projection_w2s(up_seeds, up_scales, w13_pg)
    exp_w2, exp_w2s = expand_nrv2_projection_w2s(down_seeds, down_scales, w2_pg)
    nvfp4_plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=geometry,
    )
    nvfp4_ref = moe.prepare_weights(
        plan=nvfp4_plan,
        weights=moe.PackedWeights(
            w13=exp_w1,
            w2=exp_w2,
            w13_block_scales=exp_w1s,
            w2_block_scales=exp_w2s,
            w13_global_scales=w13_pg,
            w2_global_scales=w2_pg,
            input_scale=a1_gscale,
            intermediate_scale=a2_gscale,
            immutable_input_scales=True,
        ),
    )

    # 1) A16 decode (M=1, 8): MUST ignore prefill_global/input_scale and match §6.1!
    for tokens in (1, 8):
        x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
        ids = torch.stack(
            [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
        ).to(device=device, dtype=torch.int32)
        rw = torch.softmax(torch.randn(tokens, topk, generator=gen), dim=-1).to(device)

        _, _, _, actual = _run_planned_moe(
            hybrid_w2s, x, ids, rw, deterministic_output=True
        )
        _, _, _, expected_a16 = _run_planned_moe(
            a16_unit, x, ids, rw, deterministic_output=True
        )
        assert torch.equal(actual.view(torch.int16), expected_a16.view(torch.int16))

    # 2) A4 prefill (M=128, 256): hybrid default, staged ReLU2, and monolithic dynamic MUST match W2-s reference!
    for tokens in (128, 256):
        x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
        ids = torch.stack(
            [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
        ).to(device=device, dtype=torch.int32)
        rw = torch.softmax(torch.randn(tokens, topk, generator=gen), dim=-1).to(device)

        # Hybrid default path at prefill tokens > a16_max_tokens (no override).
        _, _, _, actual_hybrid = _run_planned_moe(
            hybrid_w2s, x, ids, rw, deterministic_output=True
        )
        _, _, _, ref_default = _run_planned_moe(
            nvfp4_ref, x, ids, rw, deterministic_output=True
        )
        check_a4_equivalence(
            actual_hybrid,
            ref_default,
            absolute_bound=max(1e-3, float(ref_default.float().abs().max()) * 0.02),
        )

        # Staged ReLU2 (deterministic_output=True, materialize_intermediate=True)
        staged_override = moe.MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
            nvfp4_share_input=False,
            nvfp4_materialize_intermediate=True,
        )
        plan, _, scratch, actual_staged = _run_planned_moe(
            a4_w2s,
            x,
            ids,
            rw,
            deterministic_output=True,
            override=staged_override,
        )
        _, _, _, ref_staged = _run_planned_moe(
            nvfp4_ref,
            x,
            ids,
            rw,
            deterministic_output=True,
            override=staged_override,
        )
        assert torch.equal(
            actual_staged.view(torch.int16), ref_staged.view(torch.int16)
        ), f"Staged ReLU2 W2-s M={tokens} must match expanded NVFP4 bitwise"

        # Monolithic dynamic (deterministic_output=True, materialize_intermediate=False)
        mono_override = moe.MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
            nvfp4_share_input=False,
            nvfp4_materialize_intermediate=False,
        )
        _, _, _, actual_mono = _run_planned_moe(
            a4_w2s,
            x,
            ids,
            rw,
            deterministic_output=True,
            override=mono_override,
        )
        _, _, _, ref_mono = _run_planned_moe(
            nvfp4_ref,
            x,
            ids,
            rw,
            deterministic_output=True,
            override=mono_override,
        )
        check_a4_equivalence(
            actual_mono,
            ref_mono,
            absolute_bound=max(1e-3, float(ref_mono.float().abs().max()) * 0.02),
        )

        # CUDA graph capture + replay check on staged M=128.
        if tokens == 128:
            out_buf = torch.empty_like(x)
            graph_binding = moe.bind(
                plan,
                a=x,
                topk_ids=ids,
                topk_weights=rw,
                output=out_buf,
                scratch=scratch,
            )
            with kernel_resolution_guard():
                moe.run(binding=graph_binding)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    moe.run(binding=graph_binding)
                torch.cuda.synchronize()
                out_buf.zero_()
                mem_before = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated(device) == mem_before
                assert torch.equal(
                    out_buf.view(torch.int16), actual_staged.view(torch.int16)
                )


def test_prq2_w2s_micro_kernel_matches_expanded_nvfp4():
    """Verify micro kernel W2-s (§6.3) per-expert rescaling at M=1 and M=4."""
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.moe.nrv2_validation import check_a4_equivalence

    device = require_b12x()
    e, h, inter, topk = 16, 1024, 256, 4
    up_seeds, up_scales = [
        t.to(device) for t in _make_nrv2_raw(e, inter, h, 128, seed=51)
    ]
    down_seeds, down_scales = [
        t.to(device) for t in _make_nrv2_raw(e, h, inter, 128, seed=53)
    ]

    gen = torch.Generator().manual_seed(888)
    w13_pg = (4e-5 + torch.rand(e, generator=gen) * 1.2e-4).to(
        device=device, dtype=torch.float32
    )
    w2_pg = (4e-5 + torch.rand(e, generator=gen) * 1.2e-4).to(
        device=device, dtype=torch.float32
    )
    a1_gscale = (1.0 / (1e-3 + torch.rand(e, generator=gen) * 1.5e-2)).to(
        device=device, dtype=torch.float32
    )
    a2_gscale = (1.0 / (1e-3 + torch.rand(e, generator=gen) * 1.5e-2)).to(
        device=device, dtype=torch.float32
    )

    geometry = moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=inter)
    a4_plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv2", nrv2_group_size=128),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=geometry,
    )
    compact = moe.prepare_weights(
        plan=a4_plan,
        weights=moe.NRV2Weights(
            w13_seeds=up_seeds,
            w13_scales=up_scales,
            w2_seeds=down_seeds,
            w2_scales=down_scales,
            w13_prefill_global=w13_pg,
            w2_prefill_global=w2_pg,
            a1_gscale=a1_gscale,
            a2_gscale=a2_gscale,
        ),
    )

    exp_w1, exp_w1s = expand_nrv2_projection_w2s(up_seeds, up_scales, w13_pg)
    exp_w2, exp_w2s = expand_nrv2_projection_w2s(down_seeds, down_scales, w2_pg)
    nvfp4_plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=geometry,
    )
    expanded = moe.prepare_weights(
        plan=nvfp4_plan,
        weights=moe.PackedWeights(
            w13=exp_w1,
            w2=exp_w2,
            w13_block_scales=exp_w1s,
            w2_block_scales=exp_w2s,
            w13_global_scales=w13_pg,
            w2_global_scales=w2_pg,
            input_scale=a1_gscale,
            intermediate_scale=a2_gscale,
            immutable_input_scales=True,
        ),
    )

    micro_override = moe.MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
    )
    for tokens in (1, 4):
        x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
        ids = torch.stack(
            [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
        ).to(device=device, dtype=torch.int32)
        rw = torch.softmax(torch.randn(tokens, topk, generator=gen), dim=-1).to(device)
        _, _, _, actual = _run_planned_moe(
            compact, x, ids, rw, deterministic_output=False, override=micro_override
        )
        _, _, _, ref = _run_planned_moe(
            expanded, x, ids, rw, deterministic_output=False, override=micro_override
        )
        check_a4_equivalence(
            actual,
            ref,
            absolute_bound=max(1e-3, float(ref.float().abs().max()) * 0.02),
        )


# ---------------------------------------------------------------------------
# GPU Tests: PRQ2 G16 and G32 on w4a16 for wide top_k=22 shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group", [16, 32])
@pytest.mark.parametrize(
    "experts_inter,tokens",
    [
        ((256, 2048), 1),
        ((256, 2048), 8),
        ((256, 2048), 128),
        ((256, 2048), 512),
        ((320, 2048), 8),
        ((384, 2304), 128),
        ((448, 2048), 8),
        ((512, 2304), 1),
        ((512, 2304), 8),
        ((512, 2304), 128),
        ((512, 2304), 512),
    ],
)
def test_prq2_g16_g32_w4a16_topk22_parity(group, experts_inter, tokens, monkeypatch):
    """Verify PRQ2 G16 and G32 on w4a16 for wide top_k=22 shapes."""
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)

    e, inter = experts_inter
    h, topk = 1024, 22
    up_seeds, up_scales = [
        t.to(device) for t in _make_nrv2_raw(e, inter, h, group, seed=61 + group)
    ]
    down_seeds, down_scales = [
        t.to(device) for t in _make_nrv2_raw(e, h, inter, group, seed=71 + group)
    ]

    weight_plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv2", nrv2_group_size=group),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=inter),
    )
    experts = moe.prepare_weights(
        plan=weight_plan,
        weights=moe.NRV2Weights(
            w13_seeds=up_seeds,
            w13_scales=up_scales,
            w2_seeds=down_seeds,
            w2_scales=down_scales,
        ),
    )

    gen = torch.Generator().manual_seed(2000 + group * 13 + tokens)
    x = (torch.randn(tokens, h, generator=gen) * 0.25).bfloat16().to(device)
    ids = torch.stack(
        [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    rw = torch.softmax(torch.randn(tokens, topk, generator=gen), dim=-1).to(device)

    _, _, _, actual = _run_planned_moe(
        experts, x, ids, rw, deterministic_output=True, fast_math=False
    )

    # Check a deterministic sample of tokens against the exact §6.1 reference.
    check_tokens = list(range(min(tokens, 8)))
    sample_ids = ids[check_tokens]
    active = sorted(sample_ids.unique().tolist())
    up_ref = {
        idx: decode_nrv2(up_seeds[idx : idx + 1], up_scales[idx : idx + 1], group)[0]
        for idx in active
    }
    down_ref = {
        idx: decode_nrv2(down_seeds[idx : idx + 1], down_scales[idx : idx + 1], group)[
            0
        ]
        for idx in active
    }
    expected = torch.zeros(len(check_tokens), h, dtype=torch.float32, device=device)
    for row_i, t in enumerate(check_tokens):
        xt = x[t].float()
        for r in range(topk):
            ex = int(ids[t, r])
            mid = (
                (xt @ up_ref[ex].T)
                .bfloat16()
                .float()
                .relu()
                .square()
                .bfloat16()
                .float()
            )
            expected[row_i] += (mid @ down_ref[ex].T).bfloat16().float() * rw[
                t, r
            ].float()

    actual_f = actual[check_tokens].float()
    assert torch.isfinite(actual.float()).all()
    rel_l2 = (actual_f - expected).norm() / expected.norm().clamp_min(1e-10)
    assert rel_l2 < 0.015, f"G{group} E={e} I={inter} M={tokens} rel_l2={rel_l2.item()}"


def test_nrv1_split_schedule_respects_cuda_grid_y_limit():
    """Verify split packed schedule is excluded when routed_rows exceeds grid.y limit."""
    from types import SimpleNamespace

    from b12x.moe.fused_moe._tuning import (
        MoeDecodeQuery,
        _split_packed_projections_supported,
        _tuning_parameters,
    )
    from b12x.preparation import FrozenMapping

    def _query(num_tokens: int) -> MoeDecodeQuery:
        top_k = 22
        return MoeDecodeQuery(
            source_format="nrv1",
            quant_mode="w4a16",
            quant_modes=("w4a16",),
            activation="relu2",
            io_dtype="bfloat16",
            num_experts=512,
            hidden_size=1024,
            intermediate_size=2048,
            top_k=top_k,
            num_tokens=num_tokens,
            routed_rows=num_tokens * top_k,
            route_num_experts=512,
            route_logits_dtype=None,
            apply_router_weight_on_input=False,
            collect_activation_amax=False,
            deterministic_output=True,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            w13_layout="ungated",
            weight_layouts=("nrv1",),
            w4a16_weight_layout="nrv1",
            w4a16_scale_format="nrv1_g128",
            w4a16_block_size_m=None,
            fast_math=False,
            numerical_recipe=None,
            controls=FrozenMapping(),
        )

    device = SimpleNamespace(sm_count=48, compute_capability=(12, 1))
    decode_query = _query(8)
    assert _split_packed_projections_supported(decode_query)
    decode_space = _tuning_parameters(decode_query, device)
    decode_knob = next(
        k for k in decode_space.knobs if k.name == "w4a16_packed_schedule"
    )
    assert "split" in decode_knob.values

    prefill_query = _query(4096)
    assert prefill_query.routed_rows == 4096 * 22 > 65535
    assert not _split_packed_projections_supported(prefill_query)
    prefill_space = _tuning_parameters(prefill_query, device)
    prefill_knob = next(
        k for k in prefill_space.knobs if k.name == "w4a16_packed_schedule"
    )
    assert prefill_knob.values == ("fused",)


def _make_normalized_e4m3_scales(
    e: int, n: int, k: int, group_size: int, *, seed: int
) -> torch.Tensor:
    """Signed E4M3 scales spanning [-448, 448] for testing per-expert weight_scale_2."""
    gen = torch.Generator().manual_seed(seed)
    return (
        (torch.randn(e, n, k // group_size, generator=gen) * 180.0)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )


def test_nrv_global_scale_weight_validation():
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    e, h, inter = 4, 128, 128
    s1 = torch.zeros((e, inter, h // 16), dtype=torch.uint16, device=device)
    sc1 = torch.ones((e, inter, h // 128), dtype=torch.float8_e4m3fn, device=device)
    s2 = torch.zeros((e, h, inter // 16), dtype=torch.uint16, device=device)
    sc2 = torch.ones((e, h, inter // 128), dtype=torch.float8_e4m3fn, device=device)

    with pytest.raises(TypeError, match="float32"):
        moe.NRV1Weights(
            w13_seeds=s1,
            w13_scales=sc1,
            w2_seeds=s2,
            w2_scales=sc2,
            w13_global_scale=torch.ones(e, dtype=torch.bfloat16, device=device),
        )
    with pytest.raises(ValueError, match="0-D or 1-D"):
        moe.NRV1Weights(
            w13_seeds=s1,
            w13_scales=sc1,
            w2_seeds=s2,
            w2_scales=sc2,
            w2_global_scale=torch.ones((e, 1), dtype=torch.float32, device=device),
        )

    plan1 = moe.plan_weights(
        source=moe.PackedSource(format="nrv1", nrv2_group_size=128),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=inter),
    )
    for bad in (
        torch.zeros(e, dtype=torch.float32, device=device),
        torch.full((e,), -1e-4, dtype=torch.float32, device=device),
        torch.full((e,), float("nan"), dtype=torch.float32, device=device),
        torch.ones(e + 1, dtype=torch.float32, device=device),
    ):
        with pytest.raises(ValueError):
            moe.prepare_weights(
                plan=plan1,
                weights=moe.NRV1Weights(
                    w13_seeds=s1,
                    w13_scales=sc1,
                    w2_seeds=s2,
                    w2_scales=sc2,
                    w13_global_scale=bad,
                ),
            )

    scalar = torch.tensor(1.25e-4, dtype=torch.float32, device=device)
    prepared = moe.prepare_weights(
        plan=plan1,
        weights=moe.NRV1Weights(
            w13_seeds=s1,
            w13_scales=sc1,
            w2_seeds=s2,
            w2_scales=sc2,
            w13_global_scale=scalar,
            w2_global_scale=scalar.reshape(1),
        ),
    )
    assert torch.allclose(prepared.w1_alphas, torch.full((e,), 1.25e-4, device=device))
    assert torch.allclose(prepared.w2_alphas, torch.full((e,), 1.25e-4, device=device))


@pytest.mark.parametrize("tokens", [1, 8, 22, 128])
def test_nrv1_g128_per_expert_global_scale_parity(tokens, monkeypatch):
    """Verify PRQ1 (NRV1 G128) MoE with per-expert weight_scale_2 (~5e-5..2e-4)."""
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)

    e, h, inter, topk = 32, 1024, 1280, 8
    gen = torch.Generator().manual_seed(9100 + tokens)
    up_seeds = (
        torch.randint(0, 65536, (e, inter, h // 16), generator=gen)
        .to(torch.uint16)
        .to(device)
    )
    up_scales = _make_normalized_e4m3_scales(e, inter, h, 128, seed=9111).to(device)
    down_seeds = (
        torch.randint(0, 65536, (e, h, inter // 16), generator=gen)
        .to(torch.uint16)
        .to(device)
    )
    down_scales = _make_normalized_e4m3_scales(e, h, inter, 128, seed=9113).to(device)
    w13_gs = (5e-5 + torch.rand(e, generator=gen) * 1.5e-4).to(
        device=device, dtype=torch.float32
    )
    w2_gs = (5e-5 + torch.rand(e, generator=gen) * 1.5e-4).to(
        device=device, dtype=torch.float32
    )

    plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv1", nrv2_group_size=128),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=inter),
    )
    experts = moe.prepare_weights(
        plan=plan,
        weights=moe.NRV1Weights(
            w13_seeds=up_seeds,
            w13_scales=up_scales,
            w2_seeds=down_seeds,
            w2_scales=down_scales,
            w13_global_scale=w13_gs,
            w2_global_scale=w2_gs,
        ),
    )

    x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
    ids = torch.stack(
        [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    rw = torch.softmax(torch.randn(tokens, topk, generator=gen), dim=-1).to(device)

    _, _, _, actual = _run_planned_moe(
        experts, x, ids, rw, deterministic_output=True, fast_math=False
    )

    check_tokens = list(range(min(tokens, 8)))
    active = sorted(ids[check_tokens].unique().tolist())
    up_ref = {
        idx: decode_nrv1_dual32(up_seeds[idx : idx + 1], up_scales[idx : idx + 1])[0]
        * w13_gs[idx]
        for idx in active
    }
    down_ref = {
        idx: decode_nrv1_dual32(down_seeds[idx : idx + 1], down_scales[idx : idx + 1])[
            0
        ]
        * w2_gs[idx]
        for idx in active
    }
    expected = torch.zeros(len(check_tokens), h, dtype=torch.float32, device=device)
    for row_i, t in enumerate(check_tokens):
        xt = x[t].float()
        for r in range(topk):
            ex = int(ids[t, r])
            mid = (
                (xt @ up_ref[ex].T)
                .bfloat16()
                .float()
                .relu()
                .square()
                .bfloat16()
                .float()
            )
            expected[row_i] += (mid @ down_ref[ex].T).bfloat16().float() * rw[
                t, r
            ].float()

    actual_f = actual[check_tokens].float()
    assert torch.isfinite(actual.float()).all()
    rel_l2 = (actual_f - expected).norm() / expected.norm().clamp_min(1e-10)
    assert rel_l2 < 0.015, f"NRV1 G128 ws2 M={tokens} rel_l2={rel_l2.item()}"


@pytest.mark.parametrize(
    "group,inter",
    [(16, 2048), (32, 2304), (128, 2048)],
)
@pytest.mark.parametrize("tokens", [1, 8, 22, 128])
def test_nrv2_a16_per_expert_global_scale_parity(group, inter, tokens, monkeypatch):
    """Verify PRQ2 (NRV2 G16/G32/G128) W2A16 MoE with per-expert weight_scale_2."""
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)

    e, h, topk = 32, 1024, 8
    gen = torch.Generator().manual_seed(9200 + group * 17 + tokens)
    up_seeds = (
        torch.randint(0, 65536, (e, inter, h // 8), generator=gen)
        .to(torch.uint16)
        .to(device)
    )
    up_scales = _make_normalized_e4m3_scales(e, inter, h, group, seed=9211 + group).to(
        device
    )
    down_seeds = (
        torch.randint(0, 65536, (e, h, inter // 8), generator=gen)
        .to(torch.uint16)
        .to(device)
    )
    down_scales = _make_normalized_e4m3_scales(
        e, h, inter, group, seed=9213 + group
    ).to(device)
    w13_gs = (5e-5 + torch.rand(e, generator=gen) * 1.5e-4).to(
        device=device, dtype=torch.float32
    )
    w2_gs = (5e-5 + torch.rand(e, generator=gen) * 1.5e-4).to(
        device=device, dtype=torch.float32
    )

    plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv2", nrv2_group_size=group),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=inter),
    )
    experts = moe.prepare_weights(
        plan=plan,
        weights=moe.NRV2Weights(
            w13_seeds=up_seeds,
            w13_scales=up_scales,
            w2_seeds=down_seeds,
            w2_scales=down_scales,
            w13_global_scale=w13_gs,
            w2_global_scale=w2_gs,
        ),
    )

    x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
    ids = torch.stack(
        [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    rw = torch.softmax(torch.randn(tokens, topk, generator=gen), dim=-1).to(device)

    _, _, _, actual = _run_planned_moe(
        experts, x, ids, rw, deterministic_output=True, fast_math=False
    )

    check_tokens = list(range(min(tokens, 8)))
    active = sorted(ids[check_tokens].unique().tolist())
    up_ref = {
        idx: decode_nrv2(up_seeds[idx : idx + 1], up_scales[idx : idx + 1], group)[0]
        * w13_gs[idx]
        for idx in active
    }
    down_ref = {
        idx: decode_nrv2(down_seeds[idx : idx + 1], down_scales[idx : idx + 1], group)[
            0
        ]
        * w2_gs[idx]
        for idx in active
    }
    expected = torch.zeros(len(check_tokens), h, dtype=torch.float32, device=device)
    for row_i, t in enumerate(check_tokens):
        xt = x[t].float()
        for r in range(topk):
            ex = int(ids[t, r])
            mid = (
                (xt @ up_ref[ex].T)
                .bfloat16()
                .float()
                .relu()
                .square()
                .bfloat16()
                .float()
            )
            expected[row_i] += (mid @ down_ref[ex].T).bfloat16().float() * rw[
                t, r
            ].float()

    actual_f = actual[check_tokens].float()
    assert torch.isfinite(actual.float()).all()
    rel_l2 = (actual_f - expected).norm() / expected.norm().clamp_min(1e-10)
    assert rel_l2 < 0.015, f"NRV2 G{group} ws2 M={tokens} rel_l2={rel_l2.item()}"


def test_nrv2_g128_hybrid_a4_global_scale_without_prefill_global(monkeypatch):
    """Verify PRQ2 G128 hybrid A16/A4 with per-expert global_scale and input_scale without prefill_global."""
    from b12x.testing.reference.helpers import require_b12x
    from tests.experimental.b12x.moe.nrv2_validation import check_a4_equivalence

    device = require_b12x()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)

    e, h, inter, topk = 256, 1024, 2048, 22
    gen = torch.Generator().manual_seed(9300)
    up_seeds = (
        torch.randint(0, 65536, (e, inter, h // 8), generator=gen)
        .to(torch.uint16)
        .to(device)
    )
    up_scales = _make_normalized_e4m3_scales(e, inter, h, 128, seed=9311).to(device)
    down_seeds = (
        torch.randint(0, 65536, (e, h, inter // 8), generator=gen)
        .to(torch.uint16)
        .to(device)
    )
    down_scales = _make_normalized_e4m3_scales(e, h, inter, 128, seed=9313).to(device)

    w13_gs = (4.5e-5 + torch.rand(e, generator=gen) * 1.5e-4).to(
        device=device, dtype=torch.float32
    )
    w2_gs = (4.5e-5 + torch.rand(e, generator=gen) * 1.5e-4).to(
        device=device, dtype=torch.float32
    )
    a1_gscale = (1.0 / (4e-3 + torch.rand(e, generator=gen) * 1.2e-2)).to(
        device=device, dtype=torch.float32
    )
    a2_gscale = (1.0 / (2e-2 + torch.rand(e, generator=gen) * 4e-2)).to(
        device=device, dtype=torch.float32
    )

    weights = moe.NRV2Weights(
        w13_seeds=up_seeds,
        w13_scales=up_scales,
        w2_seeds=down_seeds,
        w2_scales=down_scales,
        w13_global_scale=w13_gs,
        w2_global_scale=w2_gs,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
    )
    geometry = moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=inter)
    hybrid_plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv2", nrv2_group_size=128),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16, a16_max_tokens=64
        ),
        geometry=geometry,
    )
    a16_plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv2", nrv2_group_size=128),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=geometry,
    )
    a4_plan = moe.plan_weights(
        source=moe.PackedSource(format="nrv2", nrv2_group_size=128),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=geometry,
    )
    hybrid_experts = moe.prepare_weights(plan=hybrid_plan, weights=weights)
    a16_experts = moe.prepare_weights(plan=a16_plan, weights=weights)
    a4_experts = moe.prepare_weights(plan=a4_plan, weights=weights)

    assert hybrid_experts._impl.w1_prefill_global is None
    assert hybrid_experts._impl.w2_prefill_global is None
    assert torch.allclose(hybrid_experts.w1_alphas, w13_gs / a1_gscale)
    assert torch.allclose(hybrid_experts.w2_alphas, w2_gs / a2_gscale)

    # Expanded ModelOpt NVFP4 reference without E4M3 rescaling (scales already in [-448, 448]).
    def _expand_unrescaled(seeds_e, scales_e):
        ne, rows, seed_k = seeds_e.shape
        k_dim = seed_k * 8
        raw = scales_e.view(torch.uint8).to(torch.int64)
        sign = (raw >> 7).repeat_interleave(16, dim=2)
        words = (seeds_e.to(torch.int64) * 1664525 + 1013904223) & 0xFFFFFFFF
        words ^= sign * 0x88888888
        packed = (
            (words[..., None] >> (8 * torch.arange(4, device=seeds_e.device))) & 255
        ).to(torch.uint8)
        packed = packed.reshape(ne, rows, k_dim // 2).contiguous()
        mag = (raw & 0x7F).to(torch.uint8).repeat_interleave(8, dim=2)
        swizzled = (
            mag.reshape(ne, rows // 128, 4, 32, k_dim // 64, 4)
            .permute(0, 1, 4, 3, 2, 5)
            .contiguous()
            .reshape(ne, -1)
        )
        return packed, swizzled

    exp_w1, exp_w1s = _expand_unrescaled(up_seeds, up_scales)
    exp_w2, exp_w2s = _expand_unrescaled(down_seeds, down_scales)
    nvfp4_plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=geometry,
    )
    nvfp4_ref = moe.prepare_weights(
        plan=nvfp4_plan,
        weights=moe.PackedWeights(
            w13=exp_w1,
            w2=exp_w2,
            w13_block_scales=exp_w1s,
            w2_block_scales=exp_w2s,
            w13_global_scales=w13_gs,
            w2_global_scales=w2_gs,
            input_scale=a1_gscale,
            intermediate_scale=a2_gscale,
            immutable_input_scales=True,
        ),
    )

    # 1) A16 decode (M=1, 8, 22): hybrid must match paired A16 bitwise AND match FP32 ref.
    for tokens in (1, 8, 22):
        x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
        ids = torch.stack(
            [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
        ).to(device=device, dtype=torch.int32)
        rw = torch.softmax(torch.randn(tokens, topk, generator=gen), dim=-1).to(device)
        _, _, _, actual = _run_planned_moe(
            hybrid_experts, x, ids, rw, deterministic_output=True
        )
        _, _, _, expected_a16 = _run_planned_moe(
            a16_experts, x, ids, rw, deterministic_output=True
        )
        assert torch.equal(actual.view(torch.int16), expected_a16.view(torch.int16))

        # Check token 0 against FP32 dequant oracle.
        expected_t0 = torch.zeros(h, dtype=torch.float32, device=device)
        xt = x[0].float()
        for r in range(topk):
            ex = int(ids[0, r])
            u = (
                decode_nrv2(up_seeds[ex : ex + 1], up_scales[ex : ex + 1], 128)[0]
                * w13_gs[ex]
            )
            d = (
                decode_nrv2(down_seeds[ex : ex + 1], down_scales[ex : ex + 1], 128)[0]
                * w2_gs[ex]
            )
            mid = (xt @ u.T).bfloat16().float().relu().square().bfloat16().float()
            expected_t0 += (mid @ d.T).bfloat16().float() * rw[0, r].float()
        rel_l2 = (
            actual[0].float() - expected_t0
        ).norm() / expected_t0.norm().clamp_min(1e-10)
        assert rel_l2 < 0.015, f"Hybrid A16 M={tokens} rel_l2={rel_l2.item()}"

    # 2) A4 prefill (M=128): hybrid default and staged ReLU2 match expanded NVFP4 and agree with A16.
    tokens = 128
    x = (torch.randn(tokens, h, generator=gen) * 0.5).bfloat16().to(device)
    ids = torch.stack(
        [torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    rw = torch.softmax(torch.randn(tokens, topk, generator=gen), dim=-1).to(device)

    _, _, _, actual_hybrid = _run_planned_moe(
        hybrid_experts, x, ids, rw, deterministic_output=True
    )
    _, _, _, ref_nvfp4 = _run_planned_moe(
        nvfp4_ref, x, ids, rw, deterministic_output=True
    )
    check_a4_equivalence(
        actual_hybrid,
        ref_nvfp4,
        absolute_bound=max(1e-3, float(ref_nvfp4.float().abs().max()) * 0.02),
    )

    staged_override = moe.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        nvfp4_share_input=False,
        nvfp4_materialize_intermediate=True,
    )
    _, _, _, actual_staged = _run_planned_moe(
        a4_experts, x, ids, rw, deterministic_output=True, override=staged_override
    )
    _, _, _, ref_staged = _run_planned_moe(
        nvfp4_ref, x, ids, rw, deterministic_output=True, override=staged_override
    )
    assert torch.equal(actual_staged.view(torch.int16), ref_staged.view(torch.int16))

    # Verify A4 prefill output agrees with A16 decode within FP4 activation quantization tolerance.
    _, _, _, ref_a16 = _run_planned_moe(
        a16_experts, x, ids, rw, deterministic_output=True
    )
    rel_a4_vs_a16 = (
        actual_hybrid.float() - ref_a16.float()
    ).norm() / ref_a16.float().norm().clamp_min(1e-10)
    assert rel_a4_vs_a16 < 0.15, f"Hybrid A4 vs A16 M=128 rel_l2={rel_a4_vs_a16.item()}"

    # 3) A4 micro path (M=1) with weight_scale_2 + a1/a2_gscale and no prefill_global.
    micro_override = moe.MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
    )
    xm = x[:1].contiguous()
    idsm = ids[:1].contiguous()
    rwm = rw[:1].contiguous()
    _, _, _, actual_micro = _run_planned_moe(
        a4_experts, xm, idsm, rwm, deterministic_output=True, override=micro_override
    )
    _, _, _, ref_micro = _run_planned_moe(
        nvfp4_ref, xm, idsm, rwm, deterministic_output=True, override=micro_override
    )
    check_a4_equivalence(
        actual_micro,
        ref_micro,
        absolute_bound=max(1e-3, float(ref_micro.float().abs().max()) * 0.02),
    )
