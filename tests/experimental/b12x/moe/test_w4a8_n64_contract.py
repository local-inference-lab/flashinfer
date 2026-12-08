"""Contracts for compact N64 repacked W4A8 MoE dynamic tile selection."""

from __future__ import annotations

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend, PROCEDURAL_NPK
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    _csf_default_config,
    _default_config,
    validate_moe_decode_config,
)
from b12x.preparation import DeviceIdentity, FrozenMapping, PreparationSession, PreparedCall
from ..conftest import require_b12x


def _n64_query(
    *,
    activation: str = "situ",
    num_tokens: int = 128,
    prequantized_input: bool = False,
    csf_inline_scales: bool = False,
    deterministic_output: bool = True,
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation=activation,
        io_dtype="bfloat16",
        num_experts=8,
        hidden_size=512,
        intermediate_size=192,
        top_k=2,
        num_tokens=num_tokens,
        routed_rows=num_tokens * 2,
        route_num_experts=8,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=deterministic_output,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w31",
        weight_layouts=("qmma_repacked",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=False,
        numerical_recipe=None,
        controls=FrozenMapping(),
        prequantized_input=prequantized_input,
        csf_inline_scales=csf_inline_scales,
    )


@pytest.mark.parametrize("activation", ["silu", "situ"])
@pytest.mark.parametrize("deterministic_output", [False, True])
def test_compact_n64_dynamic_rejects_m32_and_direct_routing(
    activation: str,
    deterministic_output: bool,
) -> None:
    query = _n64_query(
        activation=activation,
        deterministic_output=deterministic_output,
    )
    for bad in (
        MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=32,
            dynamic_route_mode="grouped",
        ),
        MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=16,
            dynamic_route_mode="direct",
        ),
    ):
        with pytest.raises(ValueError, match="compact N64 W4A8 dynamic execution"):
            validate_moe_decode_config(query, bad, None)

    for tile_m in (16, 64, 128):
        validate_moe_decode_config(
            query,
            MoeDecodeConfig(
                backend="dynamic",
                route_planner="internal",
                max_active_clusters=None,
                dynamic_tile_m=tile_m,
                dynamic_route_mode="grouped",
            ),
            None,
        )


@pytest.mark.parametrize("deterministic_output", [False, True])
def test_compact_n64_situ_prequant_accepts_m16_and_rejects_m32(
    deterministic_output: bool,
) -> None:
    query = _n64_query(
        activation="situ",
        num_tokens=128,
        prequantized_input=True,
        deterministic_output=deterministic_output,
    )
    planners = ("internal",) if deterministic_output else ("internal", "triton")
    for route_planner in planners:
        validate_moe_decode_config(
            query,
            MoeDecodeConfig(
                backend="dynamic",
                route_planner=route_planner,
                max_active_clusters=None,
                dynamic_tile_m=16,
                dynamic_route_mode="grouped",
            ),
            None,
        )
        with pytest.raises(ValueError, match="compact N64 W4A8 dynamic execution"):
            validate_moe_decode_config(
                query,
                MoeDecodeConfig(
                    backend="dynamic",
                    route_planner=route_planner,
                    max_active_clusters=None,
                    dynamic_tile_m=32,
                    dynamic_route_mode="grouped",
                ),
                None,
            )


@pytest.mark.parametrize(
    "device",
    [
        DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 0),
            sm_count=188,
            product_name="RTX PRO 6000",
        ),
        DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 1),
            sm_count=48,
            product_name="GB10",
        ),
        DeviceIdentity(
            vendor="nvidia",
            compute_capability=(10, 3),
            sm_count=160,
            product_name="B300",
        ),
        None,
    ],
)
@pytest.mark.parametrize("deterministic_output", [False, True])
def test_compact_n64_default_config_never_selects_m32(
    device: DeviceIdentity | None,
    deterministic_output: bool,
) -> None:
    for activation in ("silu", "situ"):
        for prequant in (False, True):
            for num_tokens in (1, 128, 257, 513):
                for csf_inline in (False, True):
                    query = _n64_query(
                        activation=activation,
                        num_tokens=num_tokens,
                        prequantized_input=prequant,
                        csf_inline_scales=csf_inline,
                        deterministic_output=deterministic_output,
                    )
                    configured = TUNING.configure(query, device=device, search=device is not None)
                    cfg = configured.default
                    assert cfg == _default_config(query, device)
                    if cfg.backend == "dynamic":
                        assert cfg.dynamic_tile_m in {16, 64, 128}
                        assert cfg.dynamic_route_mode == "grouped"
                    if (
                        activation == "situ"
                        and prequant
                        and not deterministic_output
                        and num_tokens <= 128
                    ):
                        assert cfg.backend == "dynamic"
                        assert cfg.route_planner == "triton"
                        assert cfg.dynamic_tile_m == 16
                    validate_moe_decode_config(query, cfg, device)

    sm120 = DeviceIdentity(
        vendor="nvidia", compute_capability=(12, 0), sm_count=188, product_name="SM120"
    )
    silu_csf = _n64_query(
        activation="silu",
        num_tokens=128,
        csf_inline_scales=True,
        deterministic_output=deterministic_output,
    )
    base = MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=16,
        dynamic_route_mode="grouped",
    )
    promoted = _csf_default_config(silu_csf, base, sm120)
    assert promoted.dynamic_tile_m == 16
    validate_moe_decode_config(silu_csf, promoted, sm120)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(quant_recipe="w4a8_mx", mma_tiler_mn=(32, 128), direct_routing=False),
        dict(quant_recipe="w4a8_mx", mma_tiler_mn=(16, 128), direct_routing=True),
        dict(
            mma_tiler_mn=(32, 128),
            direct_routing=False,
            quant_recipe="w4a8_trellis",
            trellis_bits=4,
            trellis_codebook=PROCEDURAL_NPK,
            trellis_scaled=True,
            p8_scale_sandwich=True,
            p8_full_coupled=True,
        ),
    ],
)
def test_dynamic_kernel_rejects_w4a8_n64_repacked_without_split_grouped(
    kwargs: dict,
) -> None:
    with pytest.raises(ValueError, match="w4a8_n64_repacked requires grouped"):
        MoEDynamicKernelBackend(
            sf_vec_size=32,
            activation="situ",
            w4a8_repacked=True,
            w4a8_n64_repacked=True,
            w4a8_n64_tail=True,
            materialize_intermediate=True,
            deterministic_output=True,
            share_input_across_experts=True,
            num_topk=2,
            **kwargs,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_compact_n64_situ_128_tokens_matches_oracle_and_is_deterministic_on_cuda() -> None:
    from b12x.moe._shared.kernels.reference import moe_reference_w4a8_mx

    device = require_b12x()
    torch.manual_seed(0)
    e, h, n, tokens, topk = 8, 512, 192, 128, 2
    w13 = torch.randint(0, 256, (e, 2 * n, h // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e, h, n // 2), dtype=torch.uint8, device=device)
    s13 = torch.randint(120, 128, (e, 2 * n, h // 32), dtype=torch.uint8, device=device)
    s2 = torch.randint(120, 128, (e, h, n // 32), dtype=torch.uint8, device=device)
    one = torch.ones(e, device=device)

    w13_ref = w13.clone()
    w2_ref = w2.clone()
    s13_ref = s13.clone()
    s2_ref = s2.clone()

    wp = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode="a8", nonlinearity="situ", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=n),
    )
    experts = moe.prepare_weights(
        plan=wp,
        weights=moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=one,
            w2_global_scales=one,
        ),
    )
    source = torch.randn(tokens, h, dtype=torch.bfloat16, device=device) * 0.1
    ids = torch.stack(
        [torch.randperm(e, device=device)[:topk] for _ in range(tokens)]
    ).to(torch.int32)
    probs = torch.softmax(torch.randn(tokens, topk, device=device), -1)
    ref = moe_reference_w4a8_mx(
        source.float(),
        w13_ref,
        s13_ref,
        None,
        one,
        w2_ref,
        s2_ref,
        None,
        one,
        ids,
        probs,
        e,
        h,
        n,
        activation="situ",
        w13_layout="w31",
    )
    ep = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
        invocation={"fast_math": False},
        routing=moe.RoutingSpec(deterministic_output=True),
    )

    def prep(state):
        out = torch.empty_like(source)
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in state.scratch.scratch_specs()
        )
        b = state.bind(
            a=source,
            topk_ids=ids,
            topk_weights=probs,
            output=out,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(b), output=out, owners=(sc, b))

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        sess.prepare((ep.request(name="situ-n64-128", prepare_call=prep),))
        assert ep.prepared.state.config.dynamic_tile_m == 16
        out = torch.empty_like(source)
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in ep.scratch_specs()
        )
        b = moe.bind(
            ep,
            a=source,
            topk_ids=ids,
            topk_weights=probs,
            output=out,
            scratch=sc,
            input_scales_static=True,
        )
        out.zero_()
        moe.run(binding=b)
        torch.cuda.synchronize()
        first = out.clone()
        out.zero_()
        moe.run(binding=b)
        torch.cuda.synchronize()
        assert torch.isfinite(first).all() and torch.count_nonzero(first)
        cos = torch.nn.functional.cosine_similarity(
            first.float().flatten(),
            ref.float().flatten(),
            dim=0,
        ).item()
        assert cos > 0.998, cos
        torch.testing.assert_close(out, first, rtol=0, atol=0)
