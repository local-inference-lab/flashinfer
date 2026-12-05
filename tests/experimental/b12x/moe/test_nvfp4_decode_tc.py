"""Accuracy, chunking, autotune, graph-replay, and direct-pool tests for NVFP4 decode TC MoE."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from b12x._lib.compiler import compile_cache_info
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.nvfp4_decode_tc import (
    compile_nvfp4_decode_tc,
    nvfp4_decode_tc_scratch_nbytes,
    nvfp4_decode_tc_supported,
)
from b12x.moe.fused_moe import MoeDecodeConfig
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared
from b12x.testing.reference.helpers import prepare_tp_moe_fp4_experts
from ..conftest import require_b12x


@contextmanager
def _prepare_nvfp4_binding(
    *,
    a: torch.Tensor,
    experts: object,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    decode_config: MoeDecodeConfig | None = None,
    autotune: bool = False,
):
    declaration = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=int(a.shape[0]),
            top_k=int(topk_ids.shape[1]),
        ),
        routing=fused_moe.RoutingSpec(
            apply_router_weight_on_input=False,
            deterministic_output=None,
        ),
        invocation=FrozenMapping({"fast_math": True}),
    )

    def prepare_call(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        binding = state.bind(
            scratch=scratch,
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            fast_math=True,
        )
        return PreparedCall(
            run=lambda: state.run(binding),
            produce=lambda: None,
            owners=scratch,
        )

    request = declaration.request(
        name="nvfp4-tc-test",
        prepare_call=prepare_call,
        benchmark_call=prepare_call if autotune else None,
    )
    selected = None
    if decode_config is not None:
        scalar_plans = getattr(declaration, "children", None) or (declaration,)
        selected = {p: decode_config for p in scalar_plans}
    session = PreparationSession(device=a.device, autotune=autotune, compile_workers=2)
    result = session.prepare((request,), selected_configs=selected)
    prepared_state = require_prepared(request.plan, "moe.decode")
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in prepared_state.scratch.scratch_specs()
    )
    try:
        yield (
            fused_moe.bind(
                request.plan,
                scratch=scratch,
                a=a,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=output,
                fast_math=True,
            ),
            prepared_state,
        )
    finally:
        torch.cuda.synchronize(a.device)
        result.close()
        session.close()


def _make_nvfp4_weights(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
    *,
    seed: int = 17,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    w1_fp4 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2_fp4 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w1_s = swizzle_block_scale(
        (
            torch.empty(
                (num_experts, 2 * intermediate_size, hidden_size // 16),
                dtype=torch.float32,
                device=device,
            ).uniform_(0.25, 1.5, generator=gen)
        ).to(torch.float8_e4m3fn)
    )
    w2_s = swizzle_block_scale(
        (
            torch.empty(
                (num_experts, hidden_size, intermediate_size // 16),
                dtype=torch.float32,
                device=device,
            ).uniform_(0.25, 1.5, generator=gen)
        ).to(torch.float8_e4m3fn)
    )
    a1_gs = torch.full((num_experts,), 1.0, dtype=torch.float32, device=device)
    a2_gs = torch.full((num_experts,), 1.0, dtype=torch.float32, device=device)
    w1_alpha = torch.full((num_experts,), 0.125, dtype=torch.float32, device=device)
    w2_alpha = torch.full((num_experts,), 0.125, dtype=torch.float32, device=device)
    return w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


@pytest.mark.parametrize("m", [1, 2, 6, 12, 24])
@pytest.mark.parametrize("w13_layout", ["w13", "w31"])
def test_fused_moe_nvfp4_decode_tc_parity_and_inactive_rows(
    m: int, w13_layout: str
) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 32, 2560, 640, 10
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
        w13_layout=w13_layout,
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=101 + m
    )
    torch.manual_seed(202 + m)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
        w13_layout=w13_layout,
    )

    if m >= 12:
        topk_ids = (
            torch.arange(top_k, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(m, top_k)
            .contiguous()
        )
    else:
        topk_ids = torch.randint(
            0, num_experts, (m, top_k), dtype=torch.int32, device=device
        )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    live_m = m - 1 if m > 1 else m
    if live_m < m:
        topk_ids[live_m:] = -1
        topk_weights[live_m:] = 0.0

    out_ref = torch.full((m, hidden_size), 7.0, dtype=torch.bfloat16, device=device)
    out_tc = torch.full((m, hidden_size), 7.0, dtype=torch.bfloat16, device=device)

    with (
        _prepare_nvfp4_binding(
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_ref,
            decode_config=None,
        ) as (b_ref, ref_state),
        _prepare_nvfp4_binding(
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_tc,
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                nvfp4_decode_tc=True,
            ),
        ) as (b_tc, tc_state),
    ):
        assert ref_state.config.nvfp4_decode_tc is False
        assert tc_state.config.nvfp4_decode_tc is True
        fused_moe.run(binding=b_ref)
        fused_moe.run(binding=b_tc)
        torch.cuda.synchronize()

        assert _cos(out_tc[:live_m], out_ref[:live_m]) >= 0.9999
        if live_m < m:
            assert float(out_tc[live_m:].abs().max().item()) == 0.0

        # Verify CUDA graph replay with frozen kernel resolution.
        misses_before = compile_cache_info()["compile_misses"]
        with kernel_resolution_guard("nvfp4_decode_tc graph replay"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = fused_moe.run(binding=b_tc)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
        assert compile_cache_info()["compile_misses"] == misses_before
        assert _cos(captured[:live_m], out_ref[:live_m]) >= 0.9999
        del graph


def test_nvfp4_decode_tc_direct_pool_and_zero_active_experts() -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k, m = 24, 2560, 640, 10, 6
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=303
    )
    torch.manual_seed(404)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )

    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    b_w1s = w1_s[0].nbytes
    b_w2s = w2_s[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    pool_slots = num_experts + 4
    pool = torch.zeros((pool_slots, slab_bytes), dtype=torch.uint8, device=device)
    perm = torch.randperm(pool_slots, device=device)[:num_experts].to(torch.int32)
    off_w1 = 0
    off_w2 = b_w1
    off_w1s = off_w2 + b_w2
    off_w2s = off_w1s + b_w1s
    for e in range(num_experts):
        s = int(perm[e].item())
        pool[s, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        pool[s, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))
        pool[s, off_w1s : off_w1s + b_w1s].copy_(
            w1_s[e].contiguous().view(torch.uint8).view(-1)
        )
        pool[s, off_w2s : off_w2s + b_w2s].copy_(
            w2_s[e].contiguous().view(torch.uint8).view(-1)
        )

    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)

    with _prepare_nvfp4_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_ref,
        decode_config=MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
            nvfp4_decode_tc=True,
        ),
    ) as (b_ref, _):
        fused_moe.run(binding=b_ref)

    compile_nvfp4_decode_tc(
        m=m,
        k=hidden_size,
        inter=intermediate_size,
        top_k=top_k,
        num_experts=num_experts,
        fast_math=True,
        use_slot_map=True,
        device_ordinal=0,
    )
    scratch_bytes = nvfp4_decode_tc_scratch_nbytes(
        m, hidden_size, intermediate_size, top_k
    )
    scratch = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
    out_pool = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
    active_global = torch.arange(num_experts, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_decode_tc_direct_pool(
        x,
        topk_ids,
        topk_weights,
        pool,
        active_count,
        active_global,
        perm,
        a1_gs,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_pool,
        num_experts,
        intermediate_size,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        1.0e38,
        False,
    )
    torch.cuda.synchronize()
    assert _cos(out_pool, out_ref) >= 0.99998

    # Dry-run with active_count == 0 and negative sentinel slots (capture safety).
    out_zero = torch.full((m, hidden_size), 3.0, dtype=torch.bfloat16, device=device)
    zero_count = torch.tensor([0], dtype=torch.int32, device=device)
    bad_slots = torch.full((num_experts,), -999, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_decode_tc_direct_pool(
        x,
        torch.zeros_like(topk_ids),
        torch.zeros_like(topk_weights),
        pool,
        zero_count,
        bad_slots,
        bad_slots,
        a1_gs,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_zero,
        num_experts,
        intermediate_size,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        1.0e38,
        False,
    )
    torch.cuda.synchronize()
    assert float(out_zero.abs().max().item()) == 0.0


@pytest.mark.parametrize("m", [1, 6])
def test_nvfp4_decode_tc_selected_by_autotune(m: int) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 64, 2560, 640, 10
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=505 + m
    )
    torch.manual_seed(606 + m)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    out = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    with _prepare_nvfp4_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out,
        autotune=True,
    ) as (binding, state):
        assert state.config.nvfp4_decode_tc is True
        fused_moe.run(binding=binding)
        torch.cuda.synchronize()
        assert int(torch.count_nonzero(out).item()) > 0
