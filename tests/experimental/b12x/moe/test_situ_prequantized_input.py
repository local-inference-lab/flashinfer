"""Regression tests for prequantized MXFP8 inputs on dynamic W4A8 SiTU MoE."""

from __future__ import annotations

import pytest
import torch

from b12x.moe import fused_moe
from b12x.moe._shared.kernels.reference import moe_reference_w4a8_mx
from b12x.moe._shared.kernels.situ import MoEDynamicKernelSitu
from b12x.moe.fused_moe._impl import _ACTIVATION_KERNEL_SPECS
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import mxfp8
from ..conftest import require_b12x


@pytest.mark.parametrize("prequantized_input", [False, True])
def test_situ_dynamic_kernel_forwards_prequantized_input(
    prequantized_input: bool,
) -> None:
    kernel = MoEDynamicKernelSitu(
        sf_vec_size=32,
        mma_tiler_mn=(32, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        share_input_across_experts=True,
        prequantized_input=prequantized_input,
        materialize_intermediate=True,
        deterministic_output=True,
        num_topk=2,
    )
    assert kernel.prequantized_input is prequantized_input

    via_spec = _ACTIVATION_KERNEL_SPECS["situ"].make_dynamic_kernel(
        sf_vec_size=32,
        mma_tiler_mn=(32, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        share_input_across_experts=True,
        prequantized_input=prequantized_input,
        materialize_intermediate=True,
        deterministic_output=True,
        num_topk=2,
    )
    assert via_spec.prequantized_input is prequantized_input


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("deterministic_output", [True, False])
def test_situ_w4a8_mx_prequantized_matches_bf16_and_oracle_on_cuda(
    deterministic_output: bool,
) -> None:
    device = require_b12x()
    gen = torch.Generator(device="cpu").manual_seed(2026)
    e, k, n, m, top_k = 8, 512, 128, 64, 2

    w13 = torch.randint(0, 256, (e, 2 * n, k // 2), generator=gen, dtype=torch.uint8).to(device)
    s13 = torch.randint(120, 128, (e, 2 * n, k // 32), generator=gen, dtype=torch.uint8).to(device)
    w2 = torch.randint(0, 256, (e, k, n // 2), generator=gen, dtype=torch.uint8).to(device)
    s2 = torch.randint(120, 128, (e, k, n // 32), generator=gen, dtype=torch.uint8).to(device)
    ones = torch.ones(e, dtype=torch.float32, device=device)
    w13_ref, s13_ref, w2_ref, s2_ref = w13.clone(), s13.clone(), w2.clone(), s2.clone()

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="situ", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=e, hidden_size=k, intermediate_size=n
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=ones,
            w2_global_scales=ones.clone(),
        ),
    )

    x_bf16 = (torch.randn((m, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    live = m - 8
    x_bf16[live:].zero_()
    topk_ids = torch.stack(
        [torch.randperm(e, generator=gen)[:top_k] for _ in range(m)]
    ).to(device=device, dtype=torch.int32)
    topk_ids[live:] = -1
    topk_weights = torch.softmax(torch.randn((m, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    topk_weights[live:] = 0.0

    shapes = mxfp8.dense_rows_storage_shapes(m, k)
    vals = torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device)
    srows = torch.empty(shapes[1], dtype=torch.uint8, device=device)
    smma = torch.empty(shapes[2], dtype=torch.uint8, device=device)
    enc = mxfp8.dense_rows_from_bases(vals, srows, smma)
    q_plan = mxfp8.plan(
        mxfp8.query_from_call(
            x_bf16, enc.values, enc.scale_rows, enc.scale_mma, min_amax=0.0
        )
    )
    with PreparationSession(compile_workers=0, autotune=False) as q_sess:
        q_sess.prepare(
            (
                q_plan.request(
                    name="quant_mxfp8",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            x_bf16, enc.values, enc.scale_rows, enc.scale_mma
                        )
                    ),
                ),
            )
        )
        mxfp8.quantize_dense_rows(x_bf16, vals, srows, smma, plan=q_plan)

    routing = fused_moe.RoutingSpec(deterministic_output=deterministic_output)
    plan_bf16 = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=m, top_k=top_k, input_format="bf16"
        ),
        routing=routing,
    )
    plan_mx = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=m, top_k=top_k, input_format="mxfp8"
        ),
        routing=routing,
    )

    out_bf16 = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    out_mx = torch.zeros((m, k), dtype=torch.bfloat16, device=device)

    def make_prep(a, a_scales, out):
        def prep(state):
            sc = [
                torch.zeros(sp.nbytes, dtype=sp.dtype, device=device)
                for sp in state.scratch.scratch_specs()
            ]
            kw = dict(
                a=a,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            if a_scales is not None:
                kw["a_scales"] = a_scales
            binding = state.bind(**kw)
            return PreparedCall(run=lambda: state.run(binding), output=out, owners=(sc, binding))

        return prep

    with PreparationSession(compile_workers=0, autotune=False) as sess:
        sess.prepare(
            (
                plan_bf16.request(name="situ_bf16", prepare_call=make_prep(x_bf16, None, out_bf16)),
                plan_mx.request(name="situ_mx", prepare_call=make_prep(vals, srows, out_mx)),
            )
        )
        expected_planner = "internal" if deterministic_output else "triton"
        assert plan_mx.prepared.state.config.route_planner == expected_planner
        sc_bf16 = [
            torch.zeros(sp.nbytes, dtype=sp.dtype, device=device)
            for sp in plan_bf16.scratch_specs()
        ]
        sc_mx = [
            torch.zeros(sp.nbytes, dtype=sp.dtype, device=device)
            for sp in plan_mx.scratch_specs()
        ]
        b_bf16 = fused_moe.bind(
            plan_bf16,
            a=x_bf16,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out_bf16,
            scratch=sc_bf16,
            input_scales_static=True,
        )
        b_mx = fused_moe.bind(
            plan_mx,
            a=vals,
            a_scales=srows,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out_mx,
            scratch=sc_mx,
            input_scales_static=True,
        )
        out_bf16.zero_()
        out_mx.zero_()
        fused_moe.run(binding=b_bf16)
        fused_moe.run(binding=b_mx)
        torch.cuda.synchronize()

    ref = moe_reference_w4a8_mx(
        x_bf16[:live].float(),
        w13_ref,
        s13_ref,
        None,
        ones,
        w2_ref,
        s2_ref,
        None,
        ones,
        topk_ids[:live],
        topk_weights[:live],
        e,
        k,
        n,
        activation="situ",
        w13_layout="w13",
    )
    assert torch.all(out_mx[live:] == 0)
    cos_bf16 = torch.nn.functional.cosine_similarity(
        out_bf16[:live].float().flatten(),
        out_mx[:live].float().flatten(),
        dim=0,
    ).item()
    cos_ref = torch.nn.functional.cosine_similarity(
        out_mx[:live].float().flatten(),
        ref.float().flatten(),
        dim=0,
    ).item()
    assert cos_bf16 > 0.999, cos_bf16
    assert cos_ref > 0.998, cos_ref
