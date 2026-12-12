"""CPU planning and SM12x numerical/graph tests for MXFP4/MXFP8 ReLU² MoE.

Covers ``nonlinearity="relu2"`` paired with ``output_layout="routes"`` and
``output_layout="token"`` for both:

* ``w4a8_mx`` (``PackedSourceFormat.MXFP4_E8M0_K32`` + ``ActivationMode.A8``)
* ``w8a8_mx`` (``PackedSourceFormat.MXFP8_E8M0_K32`` + ``ActivationMode.A8``)

CPU tests run without a CUDA device and verify weight planning, CPU weight
preparation, decode tuning candidate generation and validation, route-output
scratch sizing, and dynamic kernel construction.  GPU tests require an
SM120/SM121 device (via ``require_b12x()``) and check numerical parity against
a pure-PyTorch dequantized ReLU² reference plus frozen CUDA-graph replay.
"""

from __future__ import annotations

import pytest
import torch

from b12x.preparation import DeviceIdentity, FrozenMapping

from ..conftest import require_b12x

_MIN_COS = 0.995
_MAX_NORMALIZED_RMSE = 0.08
_SF_BLOCK = 32


def _devices() -> tuple[DeviceIdentity, DeviceIdentity]:
    return (
        DeviceIdentity(
            vendor="nvidia",
            product_name="RTX PRO 6000",
            compute_capability=(12, 0),
            sm_count=170,
        ),
        DeviceIdentity(
            vendor="nvidia",
            product_name="GB10",
            compute_capability=(12, 1),
            sm_count=48,
        ),
    )


def _decode_query(
    *,
    quant_mode: str,
    source_format: str,
    weight_layout: str,
    output_layout: str,
    intermediate_size: int,
    num_tokens: int,
    activation: str = "relu2",
    num_experts: int = 256,
    hidden_size: int = 8192,
    top_k: int = 8,
):
    from b12x.moe.fused_moe._tuning import MoeDecodeQuery

    return MoeDecodeQuery(
        quant_mode=quant_mode,
        quant_modes=(quant_mode,),
        source_format=source_format,
        activation=activation,
        io_dtype="bfloat16",
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w13",
        weight_layouts=(weight_layout,),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=False,
        numerical_recipe=None,
        controls=FrozenMapping(),
        output_layout=output_layout,
    )


# ---------------------------------------------------------------------------
# CPU: weight planning, preparation, tuning validation, workspace sizing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source_format", "expected_mode"),
    [
        ("fp4_e8m0_k32", "w4a8_mx"),
        ("mxfp8_e8m0_k32", "w8a8_mx"),
    ],
)
@pytest.mark.parametrize("intermediate_size", [512, 1024, 2048, 4096])
def test_plan_weights_accepts_relu2_for_mxfp4_and_mxfp8_a8(
    source_format: str,
    expected_mode: str,
    intermediate_size: int,
) -> None:
    """Both MXFP4 A8 and MXFP8 A8 plan weights with ungated ReLU²."""
    from b12x.moe import fused_moe as fm

    plan = fm.plan_weights(
        source=fm.PackedSource(
            format=fm.PackedSourceFormat(source_format),
            w13_layout=fm.W13Layout.W13,
        ),
        activation=fm.ActivationSpec(
            mode=fm.ActivationMode.A8,
            nonlinearity="relu2",
            io_dtype=torch.bfloat16,
        ),
        geometry=fm.MoEGeometry(
            num_experts=256,
            hidden_size=8192,
            intermediate_size=intermediate_size,
        ),
    )
    assert plan._impl.quant_modes == frozenset({expected_mode})
    assert plan._impl.activation == "relu2"


def test_plan_weights_preserves_gated_rules_and_trellis_restriction() -> None:
    """SiLU/SiTU support stays intact and W4A8 trellis stays gated-only."""
    from b12x.moe import fused_moe as fm
    from b12x.moe._shared.execution import make_moe_spec, plan_moe_weight_preparation

    for act in ("silu", "situ"):
        plan = fm.plan_weights(
            source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP4_E8M0_K32),
            activation=fm.ActivationSpec(
                mode=fm.ActivationMode.A8,
                nonlinearity=act,
                io_dtype=torch.bfloat16,
            ),
            geometry=fm.MoEGeometry(
                num_experts=16, hidden_size=512, intermediate_size=256
            ),
        )
        assert plan._impl.quant_modes == frozenset({"w4a8_mx"})

    plan_w8_silu = fm.plan_weights(
        source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP8_E8M0_K32),
        activation=fm.ActivationSpec(
            mode=fm.ActivationMode.A8,
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
        ),
        geometry=fm.MoEGeometry(num_experts=16, hidden_size=512, intermediate_size=256),
    )
    assert plan_w8_silu._impl.quant_modes == frozenset({"w8a8_mx"})

    with pytest.raises(ValueError, match="silu or relu2"):
        fm.plan_weights(
            source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP8_E8M0_K32),
            activation=fm.ActivationSpec(
                mode=fm.ActivationMode.A8,
                nonlinearity="situ",
                io_dtype=torch.bfloat16,
            ),
            geometry=fm.MoEGeometry(
                num_experts=4, hidden_size=256, intermediate_size=128
            ),
        )

    trellis_spec = make_moe_spec(
        quant_mode="w4a8_mx",
        source_format="exl3",
        activation="relu2",
        io_dtype="bfloat16",
        w13_layout="w13",
    )
    with pytest.raises(ValueError, match="trellis"):
        plan_moe_weight_preparation(
            trellis_spec, num_experts=4, hidden_size=256, intermediate_size=128
        )


def test_prepare_weights_cpu_w4a8_and_w8a8_relu2() -> None:
    """CPU weight preparation handles single-matrix ungated FC1 shapes."""
    from b12x.moe import fused_moe as fm

    experts, hidden, inter = 2, 256, 256
    plan_w4 = fm.plan_weights(
        source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP4_E8M0_K32),
        activation=fm.ActivationSpec(
            mode=fm.ActivationMode.A8,
            nonlinearity="relu2",
            io_dtype=torch.bfloat16,
        ),
        geometry=fm.MoEGeometry(
            num_experts=experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    prepared_w4 = fm.prepare_weights(
        plan=plan_w4,
        weights=fm.PackedWeights(
            w13=torch.zeros((experts, inter, hidden // 2), dtype=torch.uint8),
            w2=torch.zeros((experts, hidden, inter // 2), dtype=torch.uint8),
            w13_block_scales=torch.full(
                (experts, inter, hidden // _SF_BLOCK), 127, dtype=torch.uint8
            ),
            w2_block_scales=torch.full(
                (experts, hidden, inter // _SF_BLOCK), 127, dtype=torch.uint8
            ),
            w13_global_scales=torch.ones((experts,), dtype=torch.float32),
            w2_global_scales=torch.ones((experts,), dtype=torch.float32),
        ),
    )
    rep_w4 = prepared_w4._impl.representation.value
    assert rep_w4.w13_rp.shape[0] == experts
    assert not rep_w4.n64_repack

    # Non-128-multiple ungated MXFP8 must keep a single non-split scale tensor.
    for inter_w8 in (256, 96):
        plan_w8 = fm.plan_weights(
            source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP8_E8M0_K32),
            activation=fm.ActivationSpec(
                mode=fm.ActivationMode.A8,
                nonlinearity="relu2",
                io_dtype=torch.bfloat16,
            ),
            geometry=fm.MoEGeometry(
                num_experts=experts, hidden_size=hidden, intermediate_size=inter_w8
            ),
        )
        w13 = torch.arange(experts * inter_w8 * hidden, dtype=torch.int32)
        w13 = (w13 % 120).to(torch.uint8).reshape(experts, inter_w8, hidden)
        w2 = torch.zeros((experts, hidden, inter_w8), dtype=torch.uint8)
        prepared_w8 = fm.prepare_weights(
            plan=plan_w8,
            weights=fm.PackedWeights(
                w13=w13,
                w2=w2,
                w13_block_scales=torch.full(
                    (experts, inter_w8, hidden // _SF_BLOCK), 127, dtype=torch.uint8
                ),
                w2_block_scales=torch.full(
                    (experts, hidden, inter_w8 // _SF_BLOCK), 127, dtype=torch.uint8
                ),
                w13_global_scales=torch.ones((experts,), dtype=torch.float32),
                w2_global_scales=torch.ones((experts,), dtype=torch.float32),
            ),
        )
        rep_w8 = prepared_w8._impl.representation.value
        assert torch.equal(rep_w8.w13_values, w13)
        assert rep_w8.w13_sf_swizzled.dim() == 3
        assert rep_w8.launch_views.w13_gate_sf is None


@pytest.mark.parametrize(
    ("quant_mode", "source_format", "weight_layout", "expected_tiles"),
    [
        ("w4a8_mx", "fp4_e8m0_k32", "qmma_repacked", {16, 32, 64, 128}),
        ("w8a8_mx", "mxfp8_e8m0_k32", "source_native", {128}),
    ],
)
@pytest.mark.parametrize("output_layout", ["routes", "token"])
@pytest.mark.parametrize("intermediate_size", [512, 1024, 2048, 4096])
@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16, 64, 512, 4096])
def test_tuning_and_workspace_cover_relu2_routes_and_token_layouts(
    quant_mode: str,
    source_format: str,
    weight_layout: str,
    expected_tiles: set[int],
    output_layout: str,
    intermediate_size: int,
    num_tokens: int,
) -> None:
    """Monolithic dynamic candidates and route-output scratch validate on CPU."""
    from b12x.moe.fused_moe._impl import _plan_core_workspace
    from b12x.moe.fused_moe._tuning import TUNING, validate_moe_decode_config

    for device in _devices():
        query = _decode_query(
            quant_mode=quant_mode,
            source_format=source_format,
            weight_layout=weight_layout,
            output_layout=output_layout,
            intermediate_size=intermediate_size,
            num_tokens=num_tokens,
        )
        TUNING.validate_query(query, device)
        default_cfg = TUNING.default_config(query, device)
        validate_moe_decode_config(query, default_cfg, device)
        assert default_cfg.backend == "dynamic"
        direct_eligible = quant_mode == "w4a8_mx" and num_tokens * 8 <= 32
        assert default_cfg.dynamic_route_mode in (
            {"direct", "grouped"} if direct_eligible else {"grouped"}
        )
        assert default_cfg.route_planner == "internal"
        assert not default_cfg.nvfp4_materialize_intermediate
        assert default_cfg.dynamic_tile_m in expected_tiles

        candidates = [cfg for _choice, cfg in TUNING.choices(query, device)]
        assert candidates
        assert {cfg.dynamic_tile_m for cfg in candidates} == expected_tiles
        for cfg in candidates:
            assert cfg.backend == "dynamic"
            if direct_eligible and cfg.dynamic_tile_m == 16:
                assert cfg.dynamic_route_mode in {"direct", "grouped"}
            else:
                assert cfg.dynamic_route_mode == "grouped"
            assert not cfg.nvfp4_materialize_intermediate

        ws_plan = _plan_core_workspace(
            "dynamic",
            quant_mode=quant_mode,
            source_format=source_format,
            activation="relu2",
            state_E=256,
            weight_E=256,
            k=8192,
            n=intermediate_size,
            num_topk=8,
            routed_rows=num_tokens * 8,
            max_rows=num_tokens * 8,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            dynamic_tile_m=default_cfg.dynamic_tile_m,
            dynamic_route_mode=default_cfg.dynamic_route_mode,
            raw_routes=(output_layout == "routes"),
        )
        route_spec = next(
            spec for spec in ws_plan.tensor_specs if spec.name == "route_output"
        )
        if output_layout == "routes":
            assert route_spec.dtype == torch.float32
            if quant_mode == "w4a8_mx" and (
                default_cfg.dynamic_tile_m in {64, 128} or num_tokens == 1
            ):
                assert route_spec.shape == (1, 8192)
            else:
                slices = (intermediate_size + 127) // 128
                assert route_spec.shape == (slices * num_tokens * 8, 8192)
        else:
            assert route_spec.dtype == torch.bfloat16
            assert route_spec.shape == (1, 8192)


@pytest.mark.parametrize("tile_m", [16, 32, 64, 128])
@pytest.mark.parametrize("raw_routes", [False, True])
def test_dynamic_relu2_kernel_ctor_accepts_w4a8_repacked_and_w8a8(
    tile_m: int,
    raw_routes: bool,
) -> None:
    """MoEDynamicKernelRelu2 constructs cleanly for w4a8_mx and w8a8_mx."""
    from b12x.moe._shared.kernels.relu2 import MoEDynamicKernelRelu2

    k4 = MoEDynamicKernelRelu2(
        sf_vec_size=16,
        mma_tiler_mn=(tile_m, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        w4a8_n64_tail=False,
        raw_routes=raw_routes,
        num_topk=8,
    )
    assert not k4.is_gated
    assert k4.is_w4a8 and k4.w4a8_repacked
    assert not k4.materialize_intermediate
    assert k4.raw_routes is raw_routes

    if tile_m == 128:
        k8 = MoEDynamicKernelRelu2(
            sf_vec_size=32,
            mma_tiler_mn=(128, 128),
            quant_recipe="w8a8_mx",
            raw_routes=raw_routes,
            num_topk=8,
        )
        assert not k8.is_gated
        assert k8.is_w8a8 and k8.is_mxf8
        assert k8.raw_routes is raw_routes


def test_plan_execution_routes_gating_for_w4a8_and_w8a8() -> None:
    """plan_execution admits routes for MXFP4/MXFP8 A8 and rejects invalid options."""
    from b12x.moe import fused_moe as fm

    experts, hidden, inter = 2, 256, 256
    for fmt, w13_shape, w2_shape in (
        (
            fm.PackedSourceFormat.MXFP4_E8M0_K32,
            (experts, inter, hidden // 2),
            (experts, hidden, inter // 2),
        ),
        (
            fm.PackedSourceFormat.MXFP8_E8M0_K32,
            (experts, inter, hidden),
            (experts, hidden, inter),
        ),
    ):
        wp = fm.plan_weights(
            source=fm.PackedSource(format=fmt),
            activation=fm.ActivationSpec(
                mode=fm.ActivationMode.A8,
                nonlinearity="relu2",
                io_dtype=torch.bfloat16,
            ),
            geometry=fm.MoEGeometry(
                num_experts=experts, hidden_size=hidden, intermediate_size=inter
            ),
        )
        prepared = fm.prepare_weights(
            plan=wp,
            weights=fm.PackedWeights(
                w13=torch.zeros(w13_shape, dtype=torch.uint8),
                w2=torch.zeros(w2_shape, dtype=torch.uint8),
                w13_block_scales=torch.full(
                    (experts, inter, hidden // _SF_BLOCK), 127, dtype=torch.uint8
                ),
                w2_block_scales=torch.full(
                    (experts, hidden, inter // _SF_BLOCK), 127, dtype=torch.uint8
                ),
                w13_global_scales=torch.ones((experts,), dtype=torch.float32),
                w2_global_scales=torch.ones((experts,), dtype=torch.float32),
            ),
        )
        with pytest.raises(ValueError, match="apply router weights"):
            fm.plan_execution(
                experts=prepared,
                capacity=fm.ExecutionCapacity(
                    max_tokens=4, top_k=1, output_layout="routes"
                ),
                routing=fm.RoutingSpec(apply_router_weight_on_input=True),
            )


# ---------------------------------------------------------------------------
# GPU (SM120/SM121): numerical parity and frozen CUDA-graph replay
# ---------------------------------------------------------------------------


def _dequant_ue8m0_scale(scale_u8: torch.Tensor) -> torch.Tensor:
    return torch.exp2(scale_u8.to(torch.float32) - 127.0)


def _quantize_mxfp4_matrix(
    x_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [rows, cols] BF16 into logical MXFP4 uint8, UE8M0 scales, and f32 dequant."""
    from b12x._lib.intrinsics.constants import FLOAT4_E2M1_MAX
    from b12x._lib.intrinsics.reference import fp4_quantize_values_torch

    rows, cols = x_bf16.shape
    blocks = x_bf16.float().reshape(rows, cols // _SF_BLOCK, _SF_BLOCK)
    amax = blocks.abs().amax(dim=-1)
    ratio = (amax / FLOAT4_E2M1_MAX).clamp(min=2.0**-126)
    exp = torch.ceil(torch.log2(ratio)).clamp(-127.0, 120.0)
    scale_u8 = (exp + 127.0).to(torch.uint8)
    scale_f32 = _dequant_ue8m0_scale(scale_u8)
    q = fp4_quantize_values_torch(
        (blocks / scale_f32.unsqueeze(-1)).clamp(-FLOAT4_E2M1_MAX, FLOAT4_E2M1_MAX)
    )
    dequant = (q * scale_f32.unsqueeze(-1)).reshape(rows, cols)
    # Pack two signed E2M1 codes per uint8 byte in standard low/high nibble order.
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=x_bf16.device,
    )
    q_flat = q.reshape(rows, cols)
    sign = (q_flat < 0).to(torch.uint8) << 3
    mag = (q_flat.abs().unsqueeze(-1) - e2m1_lut).abs().argmin(dim=-1).to(torch.uint8)
    codes = sign | mag
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, scale_u8.contiguous(), dequant


def _quantize_mxfp8_matrix(
    x_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [rows, cols] BF16 into logical MXFP8 uint8, UE8M0 scales, and f32 dequant."""
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch

    rows, cols = x_bf16.shape
    padded_cols = -(-cols // 128) * 128
    padded = torch.nn.functional.pad(x_bf16, (0, padded_cols - cols))
    quantized = quantize_mxfp8_rows_torch(padded)
    codes = quantized.values.view(torch.uint8)[:, :cols].contiguous()
    scales = (
        quantized.scale_rows.reshape(rows, padded_cols // _SF_BLOCK)
        .view(torch.uint8)[:, : cols // _SF_BLOCK]
        .contiguous()
    )
    dequant = (
        codes.view(torch.float8_e4m3fn)
        .to(torch.float32)
        .reshape(rows, cols // _SF_BLOCK, _SF_BLOCK)
        * _dequant_ue8m0_scale(scales).unsqueeze(-1)
    ).reshape(rows, cols)
    return codes, scales, dequant


def _relu2_reference(
    a_bf16: torch.Tensor,
    w1_deq: torch.Tensor,
    w2_deq: torch.Tensor,
    w1_scale_2: torch.Tensor,
    w2_scale_2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    output_layout: str,
) -> torch.Tensor:
    """Pure-PyTorch ReLU² MoE reference producing routes [M, K, H] or token [M, H]."""
    m, top_k = topk_ids.shape
    num_experts, hidden, _ = w2_deq.shape
    x = a_bf16.float()
    routes = torch.zeros((m, top_k, hidden), dtype=torch.float32, device=a_bf16.device)
    for tok in range(m):
        for slot in range(top_k):
            e = int(topk_ids[tok, slot].item())
            if 0 <= e < num_experts:
                h = (x[tok] @ w1_deq[e].T) * w1_scale_2[e]
                act = torch.relu(h).square()
                routes[tok, slot] = (act @ w2_deq[e].T) * w2_scale_2[e]
    if output_layout == "routes":
        return routes
    return (routes * topk_weights.float().unsqueeze(-1)).sum(dim=1)


def _run_prepared_case(
    *,
    experts,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output_layout: str,
    tile_m: int,
    capture_graph: bool = False,
) -> torch.Tensor:
    from b12x.moe import fused_moe as fm
    from b12x.preparation import PreparationSession, PreparedCall

    m, hidden = a.shape
    top_k = topk_ids.shape[1]
    device = a.device
    config = fm.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=tile_m,
        dynamic_route_mode="grouped",
    )
    plan = fm.plan_execution(
        experts=experts,
        capacity=fm.ExecutionCapacity(
            max_tokens=m,
            top_k=top_k,
            output_layout=output_layout,
        ),
        invocation={"fast_math": False},
        override=config,
    )
    out_shape = (m, top_k, hidden) if output_layout == "routes" else (m, hidden)
    output = torch.empty(out_shape, dtype=a.dtype, device=device)

    def primer(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        binding = state.bind(
            a=a,
            experts=experts,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            scratch=scratch,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((plan.request(name="relu2-test", prepare_call=primer),))
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        )
        session.freeze()
        binding = fm.bind(
            plan,
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            scratch=scratch,
            input_scales_static=True,
        )
        if capture_graph:
            fm.run(binding=binding)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fm.run(binding=binding)
            output.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
        else:
            fm.run(binding=binding)
            torch.cuda.synchronize()
    return output


@pytest.mark.parametrize("tile_m", [16, 32, 64, 128])
@pytest.mark.parametrize("output_layout", ["routes", "token"])
@pytest.mark.parametrize("num_tokens", [1, 8, 64])
def test_w4a8_mx_relu2_numerical_parity(
    tile_m: int,
    output_layout: str,
    num_tokens: int,
) -> None:
    """W4A8 MXFP4 ReLU² matches the dequantized oracle across all tile M variants."""
    device = require_b12x()
    from b12x.moe import fused_moe as fm
    from b12x.moe._shared.kernels.reference import compare_to_reference

    num_experts, hidden, inter, top_k = 8, 512, 512, 4
    gen = torch.Generator(device="cpu").manual_seed(101)
    w1_packed, w1_scales, w1_deq = [], [], []
    w2_packed, w2_scales, w2_deq = [], [], []
    for _ in range(num_experts):
        w1 = (
            (torch.randn(inter, hidden, generator=gen) * 0.25)
            .to(torch.bfloat16)
            .to(device)
        )
        w2 = (
            (torch.randn(hidden, inter, generator=gen) * 0.25)
            .to(torch.bfloat16)
            .to(device)
        )
        p1, s1, d1 = _quantize_mxfp4_matrix(w1)
        p2, s2, d2 = _quantize_mxfp4_matrix(w2)
        w1_packed.append(p1)
        w1_scales.append(s1)
        w1_deq.append(d1)
        w2_packed.append(p2)
        w2_scales.append(s2)
        w2_deq.append(d2)

    w1_deq_t = torch.stack(w1_deq)
    w2_deq_t = torch.stack(w2_deq)
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)

    plan = fm.plan_weights(
        source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP4_E8M0_K32),
        activation=fm.ActivationSpec(
            mode=fm.ActivationMode.A8,
            nonlinearity="relu2",
            io_dtype=torch.bfloat16,
        ),
        geometry=fm.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    experts = fm.prepare_weights(
        plan=plan,
        weights=fm.PackedWeights(
            w13=torch.stack(w1_packed),
            w2=torch.stack(w2_packed),
            w13_block_scales=torch.stack(w1_scales),
            w2_block_scales=torch.stack(w2_scales),
            w13_global_scales=ones.clone(),
            w2_global_scales=ones.clone(),
        ),
    )

    a = (
        (torch.randn(num_tokens, hidden, generator=gen) * 0.3)
        .to(torch.bfloat16)
        .to(device)
    )
    topk_ids = torch.stack(
        [
            (torch.arange(num_tokens, device=device) + s) % num_experts
            for s in range(top_k)
        ],
        dim=1,
    ).to(torch.int32)
    if num_tokens >= 2:
        topk_ids[0, -1] = -1  # exercise inactive route masking
    topk_weights = torch.full(
        (num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device
    )

    actual = _run_prepared_case(
        experts=experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        output_layout=output_layout,
        tile_m=tile_m,
    )
    reference = _relu2_reference(
        a,
        w1_deq_t,
        w2_deq_t,
        ones,
        ones,
        topk_ids,
        topk_weights,
        output_layout=output_layout,
    )
    assert bool(torch.isfinite(actual.float()).all().item())
    if output_layout == "routes" and num_tokens >= 2:
        assert bool((actual[0, -1] == 0).all().item())
    metrics = compare_to_reference(actual.float(), reference)
    assert metrics.cos >= _MIN_COS, metrics
    rms = float(reference.square().mean().sqrt().item())
    assert rms > 0.0
    assert metrics.rmse / rms <= _MAX_NORMALIZED_RMSE, metrics


@pytest.mark.parametrize("output_layout", ["routes", "token"])
@pytest.mark.parametrize("num_tokens", [1, 8, 64])
def test_w8a8_mx_relu2_numerical_parity(
    output_layout: str,
    num_tokens: int,
) -> None:
    """W8A8 MXFP8 ReLU² matches the dequantized oracle with non-unit expert scales."""
    device = require_b12x()
    from b12x.moe import fused_moe as fm
    from b12x.moe._shared.kernels.reference import compare_to_reference

    num_experts, hidden, inter, top_k = 8, 512, 512, 4
    gen = torch.Generator(device="cpu").manual_seed(202)
    w1_codes, w1_scales, w1_deq = [], [], []
    w2_codes, w2_scales, w2_deq = [], [], []
    for _ in range(num_experts):
        w1 = (
            (torch.randn(inter, hidden, generator=gen) * 0.2)
            .to(torch.bfloat16)
            .to(device)
        )
        w2 = (
            (torch.randn(hidden, inter, generator=gen) * 0.2)
            .to(torch.bfloat16)
            .to(device)
        )
        c1, s1, d1 = _quantize_mxfp8_matrix(w1)
        c2, s2, d2 = _quantize_mxfp8_matrix(w2)
        w1_codes.append(c1)
        w1_scales.append(s1)
        w1_deq.append(d1)
        w2_codes.append(c2)
        w2_scales.append(s2)
        w2_deq.append(d2)

    w1_deq_t = torch.stack(w1_deq)
    w2_deq_t = torch.stack(w2_deq)
    w1_s2 = torch.linspace(0.5, 1.5, num_experts, dtype=torch.float32, device=device)
    w2_s2 = torch.linspace(0.75, 1.75, num_experts, dtype=torch.float32, device=device)
    a1_gs = torch.linspace(0.5, 2.0, num_experts, dtype=torch.float32, device=device)
    a2_gs = torch.linspace(1.0, 3.0, num_experts, dtype=torch.float32, device=device)

    plan = fm.plan_weights(
        source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP8_E8M0_K32),
        activation=fm.ActivationSpec(
            mode=fm.ActivationMode.A8,
            nonlinearity="relu2",
            io_dtype=torch.bfloat16,
        ),
        geometry=fm.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    experts = fm.prepare_weights(
        plan=plan,
        weights=fm.PackedWeights(
            w13=torch.stack(w1_codes),
            w2=torch.stack(w2_codes),
            w13_block_scales=torch.stack(w1_scales),
            w2_block_scales=torch.stack(w2_scales),
            w13_global_scales=w1_s2,
            w2_global_scales=w2_s2,
            input_scale=a1_gs,
            intermediate_scale=a2_gs,
            immutable_input_scales=True,
        ),
    )

    a = (
        (torch.randn(num_tokens, hidden, generator=gen) * 0.3)
        .to(torch.bfloat16)
        .to(device)
    )
    topk_ids = torch.stack(
        [
            (torch.arange(num_tokens, device=device) + s) % num_experts
            for s in range(top_k)
        ],
        dim=1,
    ).to(torch.int32)
    if num_tokens >= 2:
        topk_ids[0, -1] = -1
    topk_weights = torch.full(
        (num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device
    )

    actual = _run_prepared_case(
        experts=experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        output_layout=output_layout,
        tile_m=128,
    )
    reference = _relu2_reference(
        a,
        w1_deq_t,
        w2_deq_t,
        w1_s2,
        w2_s2,
        topk_ids,
        topk_weights,
        output_layout=output_layout,
    )
    assert bool(torch.isfinite(actual.float()).all().item())
    if output_layout == "routes" and num_tokens >= 2:
        assert bool((actual[0, -1] == 0).all().item())
    metrics = compare_to_reference(actual.float(), reference)
    assert metrics.cos >= _MIN_COS, metrics
    rms = float(reference.square().mean().sqrt().item())
    assert rms > 0.0
    assert metrics.rmse / rms <= _MAX_NORMALIZED_RMSE, metrics


@pytest.mark.parametrize(
    ("source_format", "tile_m"),
    [
        ("fp4_e8m0_k32", 16),
        ("fp4_e8m0_k32", 64),
        ("mxfp8_e8m0_k32", 128),
    ],
)
def test_mx_relu2_routes_cuda_graph_replay(source_format: str, tile_m: int) -> None:
    """Frozen CUDA-graph capture and replay matches eager output for raw routes."""
    device = require_b12x()
    from b12x.moe import fused_moe as fm

    num_experts, hidden, inter, num_tokens, top_k = 8, 512, 512, 8, 4
    gen = torch.Generator(device="cpu").manual_seed(303)
    quant_fn = (
        _quantize_mxfp4_matrix
        if source_format == "fp4_e8m0_k32"
        else _quantize_mxfp8_matrix
    )
    w1_q, w1_s, w2_q, w2_s = [], [], [], []
    for _ in range(num_experts):
        w1 = (
            (torch.randn(inter, hidden, generator=gen) * 0.2)
            .to(torch.bfloat16)
            .to(device)
        )
        w2 = (
            (torch.randn(hidden, inter, generator=gen) * 0.2)
            .to(torch.bfloat16)
            .to(device)
        )
        p1, s1, _ = quant_fn(w1)
        p2, s2, _ = quant_fn(w2)
        w1_q.append(p1)
        w1_s.append(s1)
        w2_q.append(p2)
        w2_s.append(s2)

    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    plan = fm.plan_weights(
        source=fm.PackedSource(format=fm.PackedSourceFormat(source_format)),
        activation=fm.ActivationSpec(
            mode=fm.ActivationMode.A8,
            nonlinearity="relu2",
            io_dtype=torch.bfloat16,
        ),
        geometry=fm.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    experts = fm.prepare_weights(
        plan=plan,
        weights=fm.PackedWeights(
            w13=torch.stack(w1_q),
            w2=torch.stack(w2_q),
            w13_block_scales=torch.stack(w1_s),
            w2_block_scales=torch.stack(w2_s),
            w13_global_scales=ones.clone(),
            w2_global_scales=ones.clone(),
        ),
    )
    a = (
        (torch.randn(num_tokens, hidden, generator=gen) * 0.3)
        .to(torch.bfloat16)
        .to(device)
    )
    topk_ids = torch.stack(
        [
            (torch.arange(num_tokens, device=device) + s) % num_experts
            for s in range(top_k)
        ],
        dim=1,
    ).to(torch.int32)
    topk_weights = torch.full(
        (num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device
    )

    eager = _run_prepared_case(
        experts=experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        output_layout="routes",
        tile_m=tile_m,
        capture_graph=False,
    )
    replayed = _run_prepared_case(
        experts=experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        output_layout="routes",
        tile_m=tile_m,
        capture_graph=True,
    )
    torch.testing.assert_close(replayed, eager, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("num_tokens", "tile_m", "route_mode", "csf_inline"),
    [
        (1, 16, "direct", False),
        (1, 16, "direct", True),
        (8, 16, "grouped", False),
        (8, 16, "grouped", True),
        (8, 32, "grouped", True),
        (8, 64, "grouped", False),
        (8, 128, "grouped", False),
    ],
)
def test_w4a8_mx_csf_relu2_routes_exact_parity_and_graph_replay(
    num_tokens: int, tile_m: int, route_mode: str, csf_inline: bool
) -> None:
    """MXFP4 CSF lossless scale compression matches native ungated ReLU² routes bit-for-bit."""
    device = require_b12x()
    from b12x.moe import fused_moe as fm
    from b12x.preparation import PreparationSession, PreparedCall

    num_experts, hidden, inter, top_k = 8, 512, 512, 4
    gen = torch.Generator(device="cpu").manual_seed(404)
    w1_q, w1_s, w2_q, w2_s = [], [], [], []
    for _ in range(num_experts):
        w1 = (
            (torch.randn(inter, hidden, generator=gen) * 0.25)
            .to(torch.bfloat16)
            .to(device)
        )
        w2 = (
            (torch.randn(hidden, inter, generator=gen) * 0.25)
            .to(torch.bfloat16)
            .to(device)
        )
        p1, s1, _ = _quantize_mxfp4_matrix(w1)
        p2, s2, _ = _quantize_mxfp4_matrix(w2)
        w1_q.append(p1)
        w1_s.append(s1)
        w2_q.append(p2)
        w2_s.append(s2)

    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    packed = fm.PackedWeights(
        w13=torch.stack(w1_q),
        w2=torch.stack(w2_q),
        w13_block_scales=torch.stack(w1_s),
        w2_block_scales=torch.stack(w2_s),
        w13_global_scales=ones.clone(),
        w2_global_scales=ones.clone(),
    )
    geom = fm.MoEGeometry(
        num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
    )
    act = fm.ActivationSpec(
        mode=fm.ActivationMode.A8, nonlinearity="relu2", io_dtype=torch.bfloat16
    )
    src = fm.PackedSource(format=fm.PackedSourceFormat.MXFP4_E8M0_K32)

    packed_csf = fm.PackedWeights(
        w13=packed.w13.clone(),
        w2=packed.w2.clone(),
        w13_block_scales=packed.w13_block_scales.clone(),
        w2_block_scales=packed.w2_block_scales.clone(),
        w13_global_scales=packed.w13_global_scales.clone(),
        w2_global_scales=packed.w2_global_scales.clone(),
    )
    native_plan = fm.plan_weights(source=src, activation=act, geometry=geom)
    native_experts = fm.prepare_weights(plan=native_plan, weights=packed)

    csf_plan = fm.plan_weights(
        source=src,
        activation=act,
        geometry=geom,
        constraints=fm.WeightPlanConstraints(scale_compression="csf"),
    )
    scale_scratch = (
        torch.full((num_experts, inter, hidden // 32), 0xFF, dtype=torch.uint8, device=device),
        torch.full((num_experts, hidden, inter // 32), 0xFF, dtype=torch.uint8, device=device),
    )
    csf_experts = fm.prepare_weights(
        plan=csf_plan, weights=packed_csf, scale_scratch=scale_scratch
    )
    assert csf_experts.plan.scale_compression == "csf"
    assert csf_experts._impl.nvfp4_csf is not None

    a = (
        (torch.randn(num_tokens, hidden, generator=gen) * 0.3)
        .to(torch.bfloat16)
        .to(device)
    )
    topk_ids = torch.stack(
        [
            (torch.arange(num_tokens, device=device) + s) % num_experts
            for s in range(top_k)
        ],
        dim=1,
    ).to(torch.int32)
    topk_ids[0, -1] = -1
    topk_weights = torch.full(
        (num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device
    )

    native_out = _run_prepared_case(
        experts=native_experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        output_layout="routes",
        tile_m=tile_m,
        capture_graph=False,
    )

    cfg = fm.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=tile_m,
        dynamic_route_mode=route_mode,
        csf_inline_scales=csf_inline,
    )
    exec_plan = fm.plan_execution(
        experts=csf_experts,
        capacity=fm.ExecutionCapacity(
            max_tokens=num_tokens, top_k=top_k, output_layout="routes"
        ),
        invocation={"fast_math": False},
        override=cfg,
    )
    csf_out = torch.empty((num_tokens, top_k, hidden), dtype=a.dtype, device=device)

    def primer(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        binding = state.bind(
            a=a,
            experts=csf_experts,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=csf_out,
            scratch=scratch,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((exec_plan.request(name="relu2-csf-test", prepare_call=primer),))
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in exec_plan.scratch_specs()
        )
        session.freeze()
        binding = fm.bind(
            exec_plan,
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=csf_out,
            scratch=scratch,
            input_scales_static=True,
        )
        scale_scratch[0].fill_(0xFF)
        scale_scratch[1].fill_(0xFF)
        fm.run(binding=binding)
        torch.cuda.synchronize()
        eager_csf = csf_out.clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fm.run(binding=binding)
        csf_out.fill_(float("nan"))
        scale_scratch[0].fill_(0xFF)
        scale_scratch[1].fill_(0xFF)
        graph.replay()
        torch.cuda.synchronize()

    torch.testing.assert_close(eager_csf, native_out, rtol=0, atol=0)
    torch.testing.assert_close(csf_out, native_out, rtol=0, atol=0)


def test_relu2_csf_rejects_non_multiple_of_128_intermediate():
    from b12x.moe import fused_moe as fm

    with pytest.raises(ValueError, match="CSF scale compression"):
        fm.plan_weights(
            source=fm.PackedSource(
                format=fm.PackedSourceFormat.MXFP4_E8M0_K32,
                w13_layout="w13",
            ),
            activation=fm.ActivationSpec(
                mode=fm.ActivationMode.A8,
                nonlinearity="relu2",
                io_dtype=torch.bfloat16,
            ),
            geometry=fm.MoEGeometry(
                num_experts=8,
                hidden_size=512,
                intermediate_size=192,
            ),
            constraints=fm.WeightPlanConstraints(scale_compression="csf"),
        )


def test_gated_raw_routes_disables_w4a8_materialized_and_relu2_boundary():
    from b12x.moe.fused_moe import _impl

    # Gated W4A8 MXFP4 with raw_routes=True must never select materialized execution.
    for n in (192, 512):
        assert not _impl._w4a8_dynamic_materialized_enabled(
            quant_mode="w4a8_mx",
            activation="silu",
            num_tokens=64,
            routed_rows=512,
            num_experts=32,
            k=8192,
            n=n,
            w4a8_repacked=True,
            share_input_across_experts=True,
            deterministic_output=False,
            planned_tile_m=128,
            raw_routes=True,
        )

    # ReLU2 DSpark verify boundary (top_k=8): 120 stays M16 decode, 128 crosses to M128 materialized.
    assert _impl._select_dynamic_tile_mn(
        120, 512, "w4a8_mx", num_experts=256, activation="relu2", compute_capability=(12, 0)
    ) == (16, 128)
    assert _impl._select_dynamic_tile_mn(
        127, 512, "w4a8_mx", num_experts=256, activation="relu2", compute_capability=(12, 0)
    ) == (16, 128)
    assert _impl._select_dynamic_tile_mn(
        128, 512, "w4a8_mx", num_experts=256, activation="relu2", compute_capability=(12, 0)
    ) == (128, 128)
    assert _impl._w4a8_dynamic_materialized_enabled(
        quant_mode="w4a8_mx",
        activation="relu2",
        num_tokens=16,
        routed_rows=128,
        num_experts=256,
        k=8192,
        n=512,
        w4a8_repacked=True,
        share_input_across_experts=True,
        deterministic_output=False,
        planned_tile_m=128,
        raw_routes=True,
    )
    assert not _impl._w4a8_dynamic_materialized_enabled(
        quant_mode="w4a8_mx",
        activation="relu2",
        num_tokens=15,
        routed_rows=120,
        num_experts=256,
        k=8192,
        n=512,
        w4a8_repacked=True,
        share_input_across_experts=True,
        deterministic_output=False,
        planned_tile_m=16,
        raw_routes=True,
    )


def test_w4a8_relu2_materialized_resolver_deterministic_and_n192_continuity(monkeypatch):
    from b12x.moe.fused_moe import _impl

    # (a) output_layout="routes" + deterministic_output=True agrees across planning & launch
    # and does not allocate full FP32 route_output when materialized phase 2 writes directly.
    assert _impl._resolve_w4a8_materialized(
        quant_mode="w4a8_mx",
        activation="relu2",
        num_tokens=16,
        routed_rows=128,
        num_experts=32,
        k=512,
        n=512,
        w4a8_repacked=True,
        share_input_across_experts=True,
        deterministic_output=True,
        planned_tile_m=128,
        raw_routes=True,
    )
    ws_plan = _impl._plan_core_workspace(
        implementation="dynamic",
        quant_mode="w4a8_mx",
        state_E=32,
        weight_E=32,
        k=512,
        n=512,
        num_topk=8,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        routed_rows=128,
        max_rows=128,
        activation="relu2",
        deterministic_output=True,
        raw_routes=True,
        dynamic_tile_m=128,
    )
    route_spec = next(spec for spec in ws_plan.tensor_specs if spec.name == "route_output")
    assert route_spec.shape == (1, 512)

    # (b) n=192 (n % 128 != 0) under B12X_DYNAMIC_W4A8_SHARE_INPUT=1 agrees between logical
    # n=192 (planner/launch) and padded kernel_n=256 (_launch_dynamic_flat/_get_dynamic_kernel).
    monkeypatch.setenv("B12X_DYNAMIC_W4A8_SHARE_INPUT", "1")
    logical_mat = _impl._resolve_w4a8_materialized(
        quant_mode="w4a8_mx",
        activation="relu2",
        num_tokens=16,
        routed_rows=128,
        num_experts=32,
        k=512,
        n=192,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        share_input_across_experts=None,
        deterministic_output=False,
        planned_tile_m=128,
        raw_routes=True,
    )
    padded_mat = _impl._resolve_w4a8_materialized(
        quant_mode="w4a8_mx",
        activation="relu2",
        num_tokens=16,
        routed_rows=128,
        num_experts=32,
        k=512,
        n=256,
        w4a8_repacked=True,
        w4a8_n64_repacked=False,
        share_input_across_experts=True,
        deterministic_output=False,
        planned_tile_m=128,
        raw_routes=True,
    )
    assert logical_mat is True and padded_mat is True
    ws_n192 = _impl._plan_core_workspace(
        implementation="dynamic",
        quant_mode="w4a8_mx",
        state_E=32,
        weight_E=32,
        k=512,
        n=192,
        num_topk=8,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        routed_rows=128,
        max_rows=128,
        activation="relu2",
        deterministic_output=False,
        raw_routes=True,
        dynamic_tile_m=128,
    )
    route_spec_192 = next(spec for spec in ws_n192.tensor_specs if spec.name == "route_output")
    assert route_spec_192.shape == (1, 512)

    # (c) Continuous decode/dense coverage across routed_rows 1..256 for top_k=4 and top_k=8
    # (no gap at 121..127).
    for top_k in (4, 8):
        for routed_rows in range(top_k, 257, top_k):
            tile_m = _impl._select_dynamic_tile_mn(
                routed_rows, 512, "w4a8_mx", num_experts=256, activation="relu2", compute_capability=(12, 0)
            )[0]
            decode = _impl._w4a8_dynamic_decode_candidate(
                quant_mode="w4a8_mx",
                activation="relu2",
                routed_rows=routed_rows,
                num_experts=256,
                n=512,
                deterministic_output=False,
                planned_tile_m=tile_m,
            )
            dense = _impl._w4a8_dynamic_dense_candidate(
                quant_mode="w4a8_mx",
                activation="relu2",
                routed_rows=routed_rows,
                num_experts=256,
                k=8192,
                n=512,
                deterministic_output=False,
                planned_tile_m=tile_m,
            )
            assert decode or dense, f"selection gap at top_k={top_k}, routed_rows={routed_rows}, tile_m={tile_m}"
