"""NRV2 hybrid: A4 prefill and A16 M1 decode on one stored W2A4 weight set."""

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe._shared.execution import PreparedWeightLayout


def _plan(a16_max_tokens, *, mode="a4", group=128, geometry=(2, 128, 256)):
    e, h, i = geometry
    return moe.plan_weights(
        source=moe.PackedSource(format="nrv2", nrv2_group_size=group),
        activation=moe.ActivationSpec(
            mode=mode,
            nonlinearity="relu2",
            io_dtype=torch.bfloat16,
            a16_max_tokens=a16_max_tokens,
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=i),
    )


def test_m1_cutoff_selects_nrv2_r128_on_the_a4_layout():
    plain, hybrid = _plan(0)._impl, _plan(1)._impl
    assert plain.quant_modes == frozenset({"nvfp4"})
    assert hybrid.quant_modes == frozenset({"nvfp4", "w4a16"})
    assert hybrid.w4a16_scale_format == "nrv2_r128"
    # One prepared layout serves both modes, so no W2A16 copy is planned.
    layout = hybrid.required_weight_layout("nvfp4")
    assert layout is PreparedWeightLayout.NRV2_COMPACT
    assert hybrid.required_weight_layout("w4a16") is layout
    # Plain W2A16 keeps its own paired G128 format.
    assert _plan(0, mode="a16")._impl.w4a16_scale_format == "nrv2_g128"


@pytest.mark.parametrize("cutoff", [1, 8, 12, 32])
def test_decode_cutoffs_select_shared_nrv2_r128_layout(cutoff):
    hybrid = _plan(cutoff)._impl
    assert hybrid.quant_modes == frozenset({"nvfp4", "w4a16"})
    assert hybrid.w4a16_scale_format == "nrv2_r128"
    assert hybrid.required_weight_layout("nvfp4") is PreparedWeightLayout.NRV2_COMPACT
    assert hybrid.required_weight_layout("w4a16") is PreparedWeightLayout.NRV2_COMPACT


@pytest.mark.parametrize(
    "cutoff,mode,group,match",
    [
        (1, "a4", 64, "G128"),
        (8, "a4", 64, "G128"),
        (1, "a16", 128, "A16 token cutoff"),
    ],
)
def test_unsupported_cutoffs_are_rejected(cutoff, mode, group, match):
    with pytest.raises(ValueError, match=match):
        _plan(cutoff, mode=mode, group=group)


# GPU check: the M1 output on the A4 planes equals the paired W2A16 kernel bitwise.
H, TOPK, E, I = 1024, 9, 240, 1536


def _run(experts, x, ids, weights):
    from b12x.preparation import PreparationSession, PreparedCall

    plan = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=x.shape[0], top_k=TOPK),
        invocation={"fast_math": False},
        routing=moe.RoutingSpec(deterministic_output=True),
    )
    owned = {}

    def prepare_for(tokens):
        def prepare_call(state):
            scratch = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=x.device)
                for spec in state.scratch.scratch_specs()
            )
            if tokens == x.shape[0]:
                owned["scratch"] = scratch
            out = torch.empty_like(x[:tokens])
            binding = state.bind(
                a=x[:tokens],
                topk_ids=ids[:tokens],
                topk_weights=weights[:tokens],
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
            calls = {n: prepare_for(n) for n in plan.token_counts}
            request = plan.request(name="nrv2-hybrid", prepare_calls=calls)
        else:
            request = plan.request(name="nrv2-hybrid", prepare_call=prepare_for(len(x)))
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
        return plan, output.clone()


def test_hybrid_m1_matches_paired_w2a16_and_prefill_matches_w2a4():
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("The NRV2 hybrid is validated on SM121 (GB10)")
    gen = torch.Generator().manual_seed(1234)
    weights = moe.NRV2Weights(
        w13_seeds=torch.randint(0, 65536, (E, I, H // 8), generator=gen)
        .to(torch.uint16)
        .to(device),
        w13_scales=(torch.randn(E, I, H // 128, generator=gen) * 0.02)
        .to(torch.float8_e4m3fn)
        .to(device),
        w2_seeds=torch.randint(0, 65536, (E, H, I // 8), generator=gen)
        .to(torch.uint16)
        .to(device),
        w2_scales=(torch.randn(E, H, I // 128, generator=gen) * 0.02)
        .to(torch.float8_e4m3fn)
        .to(device),
    )
    geometry = (E, H, I)
    paired = moe.prepare_weights(
        plan=_plan(0, mode="a16", geometry=geometry), weights=weights
    )
    plain = moe.prepare_weights(plan=_plan(0, geometry=geometry), weights=weights)
    hybrid = moe.prepare_weights(plan=_plan(1, geometry=geometry), weights=weights)
    for name, source in (
        ("w1_fp4", weights.w13_seeds),
        ("w2_fp4", weights.w2_seeds),
        ("w1_blockscale", weights.w13_scales),
        ("w2_blockscale", weights.w2_scales),
    ):
        assert getattr(hybrid._impl, name).data_ptr() == source.data_ptr()
        assert getattr(plain._impl, name).data_ptr() == source.data_ptr()
    for tokens in (1, 2):
        x = torch.randn(tokens, H, generator=gen).bfloat16().to(device)
        ids = torch.stack(
            [torch.randperm(E, generator=gen)[:TOPK] for _ in range(tokens)]
        ).to(device=device, dtype=torch.int32)
        route_weights = torch.softmax(torch.randn(tokens, TOPK, generator=gen), -1)
        route_weights = route_weights.to(device)
        plan, actual = _run(hybrid, x, ids, route_weights)
        reference = paired if tokens == 1 else plain
        _, expected = _run(reference, x, ids, route_weights)
        if tokens == 1:
            query = plan.variants[1].query if hasattr(plan, "variants") else plan.query
            assert query.quant_mode == "w4a16"
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
