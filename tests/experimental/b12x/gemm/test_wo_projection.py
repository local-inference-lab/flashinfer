"""Prepared WO projection numerical behavior."""

from __future__ import annotations

from contextlib import ExitStack
from itertools import permutations

import pytest
import torch

from b12x.gemm import wo_projection as wo
from b12x.gemm._shared.wo_mxfp8 import (
    dequantize_mxfp8_rows_torch,
    quantize_wo_projection_weights_mxfp8_torch,
)
from b12x.preparation import PreparedCall, PreparationSession
from ..conftest import require_b12x


@pytest.mark.parametrize("tokens", [1, 6, 8, 129])
def test_caller_scratch_views_do_not_initialize_scale_padding(tokens):
    from b12x.gemm._shared.wo_mxfp8 import _materialize_wo_projection_scratch

    caps = wo.Caps(
        device="cpu", max_tokens=129, groups=4, group_width=512, rank=128, hidden=256
    )
    state = _materialize_wo_projection_scratch(caps, config=wo.WoProjectionConfig())
    scratch = tuple(
        torch.full(spec.shape, 255, dtype=spec.dtype, device=spec.device)
        for spec in state.scratch_specs()
    )
    before = tuple(tensor.clone() for tensor in scratch)
    views = state._views_from_scratch(scratch=scratch, tokens=tokens)
    assert views.x_q.values.shape[0] == tokens
    assert views.output.shape == (tokens, 256, 1)
    for actual, expected in zip(scratch, before, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [1, 6, 8])
def test_decode_lowering_retains_declared_packed_weight_contract(rows):
    from types import SimpleNamespace
    from b12x.preparation import DeviceIdentity

    device = SimpleNamespace(
        ordinal=0,
        identity=DeviceIdentity(
            "nvidia",
            (12, 0),
            188,
            "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        ),
    )
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=rows,
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=4096,
    )
    plan = wo.plan(
        caps,
        invocation={"sfb_k_replicated": True, "wo_a_tiled": True, "wo_b_tiled": True},
    )
    config = plan.contract.default_config(plan.query, device.identity)
    plan.contract.validate_query(plan.query, device.identity)
    jobs = plan._compile_jobs(config, device)
    ordinary_a = jobs[0].args[0]
    assert ordinary_a["b_tile_major"] and ordinary_a["sfb_k_reuse"]
    assert tuple(ordinary_a["mma_tiler_mn"]) == (16, 64)
    (fused,) = (
        job.args[0]
        for job in jobs
        if job.factory.endswith(":_compile_dense_fused_quant_lowering")
    )
    assert fused["b_tile_major"] and fused["sfb_k_replicated"]
    assert tuple(fused["mma_tiler_mn"]) in ((16, 64), (16, 128))
    assert fused["m"] == rows and fused["source_shape"] == (rows, 1024, 4)


@pytest.mark.parametrize(
    "rows,width,expected",
    [
        (1, 4096, (16, 64)),
        (6, 4096, (16, 64)),
        (8, 4096, (16, 64)),
        (9, 4096, (64, 64)),
        (15, 4096, (64, 64)),
        (16, 4096, (32, 64)),
        (9, 512, (32, 64)),
        (15, 512, (32, 64)),
        (17, 512, (64, 64)),
    ],
)
def test_first_projection_preserves_declared_row_tile(rows, width, expected):
    from types import SimpleNamespace
    from b12x.preparation import DeviceIdentity

    device = SimpleNamespace(
        ordinal=0,
        identity=DeviceIdentity(
            "nvidia",
            (12, 0),
            188,
            "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        ),
    )
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=rows,
        groups=4,
        group_width=width,
        rank=1024,
        hidden=4096,
    )
    plan = wo.plan(caps)
    config = plan.contract.default_config(plan.query, device.identity)
    a = plan._compile_jobs(config, device)[0].args[0]
    assert tuple(a["mma_tiler_mn"]) == expected
    assert not a["b_tile_major"]


def test_declared_weight_contract_rejects_incompatible_binding():
    from types import SimpleNamespace
    from b12x.gemm.wo_projection._preparation import _PreparedWO

    caps = wo.Caps(
        device="cpu", max_tokens=6, groups=4, group_width=512, rank=1024, hidden=4096
    )
    query = wo.plan(
        caps, invocation={"sfb_k_replicated": True, "wo_b_tiled": True}
    ).query
    state = _PreparedWO(None, query, None, None, None, None)
    with pytest.raises(ValueError, match="replicated block scales"):
        state._check_weights(SimpleNamespace(sfb_k_replicated=False))
    with pytest.raises(ValueError, match="tiled WO-B"):
        state._check_weights(
            SimpleNamespace(
                sfb_k_replicated=True, wo_b=SimpleNamespace(values_tiled=None)
            )
        )
    caps = wo.Caps(
        device="cpu", max_tokens=6, groups=4, group_width=4096, rank=1024, hidden=4096
    )
    state = _PreparedWO(
        None,
        wo.plan(caps, invocation={"wo_a_tiled": True}).query,
        None,
        None,
        None,
        None,
    )
    with pytest.raises(ValueError, match="tiled WO-A"):
        state._check_weights(SimpleNamespace(wo_a=SimpleNamespace(values_tiled=None)))


def _prepared(caps, source, weights, *, invocation=None):
    resources = ExitStack()
    specs = ()
    declaration = wo.plan(caps, invocation=invocation or {})

    def prepare(state):
        nonlocal specs
        specs = state._scratch_state.scratch_specs()
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=caps.device)
            for spec in specs
        )
        binding = state.bind(scratch=scratch, source_tgd=source, weights=weights)
        return PreparedCall(run=lambda: state.run(binding))

    session = resources.enter_context(
        PreparationSession(device=caps.device, autotune=False, compile_workers=2)
    )
    resources.enter_context(
        session.prepare(
            (
                declaration.request(
                    name="wo",
                    prepare_call=prepare,
                ),
            )
        )
    )
    plan = declaration
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=caps.device) for spec in specs
    )
    return (
        resources,
        plan,
        wo.bind(plan, scratch=scratch, source_tgd=source, weights=weights),
    )


def test_plan_bind_run_singleton_group_matches_quantized_reference() -> None:
    require_b12x()
    torch.manual_seed(31005)
    tokens, groups, group_width, rank, hidden = 3, 1, 512, 128, 128
    source = (
        torch.randn((tokens, groups, group_width), device="cuda", dtype=torch.bfloat16)
        / 4
    )
    wo_a = (
        torch.randn((groups, rank, group_width), device="cuda", dtype=torch.bfloat16)
        / group_width**0.5
    )
    wo_b = (
        torch.randn((hidden, groups * rank), device="cuda", dtype=torch.bfloat16)
        / (groups * rank) ** 0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(wo_a, wo_b)
    caps = wo.Caps(
        device=source.device,
        max_tokens=tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    resources, plan, binding = _prepared(caps, source, weights)
    with resources:
        actual = wo.run(binding=binding, plan=plan)
        x = wo.quantize_input(source, plan=plan)
        tmp = (
            (
                dequantize_mxfp8_rows_torch(x.values, x.scale_rows)
                @ dequantize_mxfp8_rows_torch(
                    weights.wo_a.values, weights.wo_a.scale_rows
                ).T
            )
            .to(torch.bfloat16)
            .unsqueeze(-1)
        )
        tmp_q = wo.quantize_input_b(tmp, plan=plan)
        expected = (
            dequantize_mxfp8_rows_torch(tmp_q.values, tmp_q.scale_rows)
            @ dequantize_mxfp8_rows_torch(
                weights.wo_b.values, weights.wo_b.scale_rows
            ).T
        )
        torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=0, atol=0)


def test_inverse_rope_prepared_execution_rejects_mismatched_runtime_pointer_dtype() -> (
    None
):
    require_b12x()
    tokens, groups, heads_per_group, nope_dim, rope_dim, rank, hidden = (
        1,
        1,
        1,
        96,
        32,
        128,
        128,
    )
    o = torch.randn(
        (tokens, groups * heads_per_group, nope_dim + rope_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    positions = torch.zeros((tokens,), device="cuda", dtype=torch.int64)
    cos_sin_cache = torch.randn((4, rope_dim), device="cuda", dtype=torch.bfloat16)
    weights = quantize_wo_projection_weights_mxfp8_torch(
        torch.randn(
            (groups, rank, heads_per_group * (nope_dim + rope_dim)),
            device="cuda",
            dtype=torch.bfloat16,
        ),
        torch.randn((hidden, groups * rank), device="cuda", dtype=torch.bfloat16),
    )
    caps = wo.Caps(
        device=o.device,
        max_tokens=tokens,
        groups=groups,
        group_width=heads_per_group * (nope_dim + rope_dim),
        rank=rank,
        hidden=hidden,
    )
    declaration = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": heads_per_group,
            "nope_dim": nope_dim,
            "rope_dim": rope_dim,
        },
    )
    resources = ExitStack()
    specs = ()

    def prepare(state):
        nonlocal specs
        specs = state._scratch_state.scratch_specs()
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=o.device) for spec in specs
        )
        binding = state.bind_inv_rope(
            scratch=scratch,
            o=o,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
        )
        return PreparedCall(run=lambda: state.run_inv_rope(binding))

    session = resources.enter_context(
        PreparationSession(device=o.device, autotune=False, compile_workers=2)
    )
    resources.enter_context(
        session.prepare(
            (
                declaration.request(
                    name="wo-inv",
                    prepare_call=prepare,
                ),
            )
        )
    )
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=o.device) for spec in specs
    )
    with resources:
        plan = declaration
        with pytest.raises(ValueError, match="dtypes differ"):
            wo.bind_inv_rope(
                plan,
                scratch=scratch,
                o=o,
                positions=positions.to(torch.int32),
                cos_sin_cache=cos_sin_cache,
                weights=weights,
                heads_per_group=heads_per_group,
                nope_dim=nope_dim,
                rope_dim=rope_dim,
            )


@torch.no_grad()
def test_prefill_chunk_remainders_reuse_launchers_and_replay():
    require_b12x()
    from dataclasses import replace
    from b12x.preparation._measurement import no_compilation

    device = torch.device("cuda", torch.cuda.current_device())
    capacity, groups, width, rank, hidden = 4096, 2, 4096, 1024, 5120
    counts = (1, 129, 3575, 3582, capacity)
    source = torch.randn(capacity, 16, 512, dtype=torch.bfloat16, device=device) / 8
    positions = torch.arange(capacity, device=device).remainder_(64)
    angles = torch.randn(64, 32, device=device)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(
        torch.randn(groups, rank, width, device=device, dtype=torch.bfloat16)
        / width**0.5,
        torch.randn(hidden, groups * rank, device=device, dtype=torch.bfloat16)
        / (groups * rank) ** 0.5,
    )
    caps = wo.Caps(
        device=device,
        max_tokens=capacity,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
    )
    invocation = dict(
        operation="inv_rope", heads_per_group=8, nope_dim=448, rope_dim=64
    )
    prefill = wo.plan(caps, invocation={**invocation, "dynamic_tokens": True})
    exact = {
        rows: wo.plan(replace(caps, max_tokens=rows), invocation=invocation)
        for rows in counts
    }

    def bind(state, scratch, rows):
        return state.bind_inv_rope(
            scratch=scratch,
            o=source[:rows],
            positions=positions[:rows],
            cos_sin_cache=table,
            weights=weights,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
        )

    def prepare(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in state._scratch_state.scratch_specs()
        )
        binding = bind(state, scratch, state.query.max_tokens)
        return PreparedCall(run=lambda: state.run_inv_rope(binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            tuple(
                plan.request(name=f"wo.{index}", prepare_call=prepare)
                for index, plan in enumerate((prefill, *exact.values()))
            )
        )
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in prefill.scratch_specs()
        )
        reference_scratch = tuple(torch.empty_like(tensor) for tensor in scratch)
        state = prefill.prepared.state
        launchers = (
            state.ordinary_a.gemm,
            state.ordinary_b.gemm,
            state.quantizers.inv_rope,
            state.quantizers.group_major,
        )
        session.freeze()
        for rows in counts:
            reference_state = exact[rows].prepared.state
            reference = bind(reference_state, reference_scratch, rows)
            binding = bind(state, scratch, rows)
            for tensor in scratch:
                tensor.fill_(255)
            with no_compilation():
                expected = reference_state.run_inv_rope(reference).clone()
                actual = state.run_inv_rope(binding)
            torch.cuda.synchronize(device)
            assert actual.shape == (rows, hidden)
            assert torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
            from b12x.gemm._shared.wo_mxfp8 import materialize_mxfp8_scale_rows

            torch.testing.assert_close(
                binding.x_q.values.view(torch.uint8),
                reference.x_q.values.view(torch.uint8),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                materialize_mxfp8_scale_rows(binding.x_q).view(torch.uint8),
                materialize_mxfp8_scale_rows(reference.x_q).view(torch.uint8),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)
            assert (
                torch.nn.functional.cosine_similarity(
                    actual.float().flatten(), expected.float().flatten(), dim=0
                )
                > 0.99999
            )
            assert launchers == (
                state.ordinary_a.gemm,
                state.ordinary_b.gemm,
                state.quantizers.inv_rope,
                state.quantizers.group_major,
            )
            if rows != 3575:
                continue
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    replayed = state.run_inv_rope(binding)
                source[:rows].neg_()
                positions[:rows].add_(1).remainder_(table.shape[0])
                for tensor in scratch:
                    tensor.fill_(255)
                replayed.fill_(float("nan"))
                pointers = tuple(tensor.data_ptr() for tensor in (*scratch, replayed))
                allocated = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert (
                    tuple(tensor.data_ptr() for tensor in (*scratch, replayed))
                    == pointers
                )
                with no_compilation():
                    expected = reference_state.run_inv_rope(reference)
                torch.testing.assert_close(replayed, expected, rtol=0.01, atol=0.002)
                assert (
                    torch.isfinite(replayed).all() and torch.count_nonzero(replayed) > 0
                )
            finally:
                graph.reset()
        with pytest.raises(ValueError, match="exact prepared token count"):
            bind(exact[capacity].prepared.state, reference_scratch, 3575)
        with pytest.raises(ValueError, match="planned token capacity"):
            state._check_tokens(capacity + 1)


@pytest.mark.parametrize(
    "groups,width,rank,hidden", [(4, 4096, 1024, 4096), (2, 4096, 1024, 5120)]
)
@torch.no_grad()
def test_decode_projection_replays_with_poisoned_caller_scratch(
    groups, width, rank, hidden
):
    """Prepared decode must not depend on padding from an earlier invocation."""
    require_b12x()
    from b12x.preparation._measurement import no_compilation

    device = torch.device("cuda", torch.cuda.current_device())
    counts = (1, 6, 8)
    source = torch.randn(8, groups, width, dtype=torch.bfloat16, device=device) / 8
    weights = quantize_wo_projection_weights_mxfp8_torch(
        torch.randn(groups, rank, width, device=device, dtype=torch.bfloat16)
        / width**0.5,
        torch.randn(hidden, groups * rank, device=device, dtype=torch.bfloat16)
        / (groups * rank) ** 0.5,
    )
    for rows in counts:
        caps = wo.Caps(
            device=device,
            max_tokens=rows,
            groups=groups,
            group_width=width,
            rank=rank,
            hidden=hidden,
        )
        resources, plan, binding = _prepared(caps, source[:rows], weights)
        with resources:
            expected = wo.run(binding=binding, plan=plan).clone()
            graph = torch.cuda.CUDAGraph()
            try:
                with no_compilation(), torch.cuda.graph(graph):
                    replayed = wo.run(binding=binding, plan=plan)
                for operand in (binding.x_q, binding.tmp_q):
                    operand.scale_mma.view(torch.uint8).fill_(255)
                    operand.values.view(torch.uint8).fill_(255)
                binding.tmp.fill_(float("nan"))
                replayed.fill_(float("nan"))
                pointers = tuple(
                    tensor.data_ptr()
                    for tensor in (replayed, binding.tmp, binding.x_q.values)
                )
                allocated = torch.cuda.memory_allocated(device)
                with no_compilation():
                    graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert pointers == tuple(
                    tensor.data_ptr()
                    for tensor in (replayed, binding.tmp, binding.x_q.values)
                )
                assert (
                    torch.isfinite(replayed).all() and torch.count_nonzero(replayed) > 0
                )
                torch.testing.assert_close(replayed, expected, rtol=0.01, atol=0.002)
            finally:
                graph.reset()


def _assert_wo_b_quantized_reduction(actual, binding, state):
    """Accept only the declared split-K arithmetic, including BF16 atomics.

    Four atomic partials can arrive in any order. Comparing two native runs
    as if they promised a fixed order rejects valid results near cancellation.
    Enumerate all orders of the independently calculated quantized partials
    and retain the same pointwise tolerance for the nearest valid result.
    """
    from b12x.gemm._shared.wo_mxfp8 import materialize_mxfp8_scale_rows

    state.quantizers.quantize_b(
        binding.tmp,
        binding.tmp_q,
        write_scale_rows=binding.tmp_q.scale_rows is not None,
    )
    left = dequantize_mxfp8_rows_torch(
        binding.tmp_q.values, materialize_mxfp8_scale_rows(binding.tmp_q)
    )
    right = dequantize_mxfp8_rows_torch(
        binding.weights.wo_b.values, binding.weights.wo_b.scale_rows
    )
    policy = state.fused_b.lowering.policy
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if policy.split_k_slices == 1 or not policy.split_k_atomic_bf16:
            reference = (left @ right.T).to(actual.dtype)
        else:
            slices = policy.split_k_slices
            assert slices in (2, 4) and left.shape[1] % slices == 0
            width = left.shape[1] // slices
            partials = [
                (
                    left[:, index * width : (index + 1) * width]
                    @ right[:, index * width : (index + 1) * width].T
                ).bfloat16()
                for index in range(slices)
            ]
            reference = torch.zeros_like(actual)
            distance = torch.full_like(actual.float(), float("inf"))
            for order in permutations(range(slices)):
                candidate = torch.zeros_like(actual)
                for index in order:
                    candidate = (candidate.float() + partials[index].float()).bfloat16()
                error = (actual.float() - candidate.float()).abs()
                reference = torch.where(error < distance, candidate, reference)
                distance = torch.minimum(distance, error)
        torch.testing.assert_close(actual, reference, rtol=0.01, atol=0.002)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32


@pytest.mark.parametrize("seed", [20260919, 31005, 0])
@pytest.mark.parametrize("rows", [1, 6, 8])
@torch.no_grad()
def test_packed_decode_layout_matches_generic_projection(rows, seed):
    """Packed checkpoint metadata must change storage access, not quantization."""
    require_b12x()
    from b12x.preparation._measurement import no_compilation

    torch.manual_seed(seed)
    device = torch.device("cuda", torch.cuda.current_device())
    groups, width, rank, hidden = 4, 4096, 1024, 4096
    source = torch.randn(rows, groups, width, device=device, dtype=torch.bfloat16) / 8
    # Block scales vary across N and K; uniform scales would hide a bad index.
    scales_a = torch.exp2(
        torch.randint(
            -2, 3, (groups * rank // 128, width // 128), device=device
        ).float()
    )
    scales_b = torch.exp2(
        torch.randint(
            -2, 3, (hidden // 128, groups * rank // 128), device=device
        ).float()
    )
    weights = wo.pack_weights(
        (torch.randn(groups * rank, width, device=device) / width**0.5).to(
            torch.float8_e4m3fn
        ),
        scales_a,
        (torch.randn(hidden, groups * rank, device=device) / (groups * rank) ** 0.5).to(
            torch.float8_e4m3fn
        ),
        scales_b,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
    )
    assert (
        weights.wo_a.values_tiled is not None and weights.wo_b.values_tiled is not None
    )
    assert weights.sfb_k_replicated
    caps = wo.Caps(
        device=device,
        max_tokens=rows,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
    )
    with ExitStack() as resources:
        plans, bindings = {}, {}
        for arm, invocation in (
            ("generic", {}),
            (
                "packed",
                {"sfb_k_replicated": True, "wo_a_tiled": True, "wo_b_tiled": True},
            ),
        ):
            owned, plans[arm], bindings[arm] = _prepared(
                caps, source, weights, invocation=invocation
            )
            resources.enter_context(owned)
        generic = plans["generic"].prepared.state.fused_b.lowering
        packed = plans["packed"].prepared.state.fused_b.lowering
        assert packed.b_tile_major and packed.sfb_k_replicated
        first = plans["packed"].prepared.state.ordinary_a.lowering
        assert (
            first.mma_tiler_mn == (16, 64) and first.b_tile_major and first.sfb_k_reuse
        )
        graph = torch.cuda.CUDAGraph()
        try:
            with no_compilation(), torch.cuda.graph(graph):
                actual = wo.run(binding=bindings["packed"], plan=plans["packed"])
            for sign in (1, -1):
                source.mul_(sign)
                actual.fill_(float("nan"))
                bindings["packed"].x_q.scale_mma.view(torch.uint8).fill_(255)
                pointer, allocated = (
                    actual.data_ptr(),
                    torch.cuda.memory_allocated(device),
                )
                with no_compilation():
                    graph.replay()
                    expected = wo.run(
                        binding=bindings["generic"], plan=plans["generic"]
                    )
                torch.cuda.synchronize(device)
                assert (
                    torch.cuda.memory_allocated(device) == allocated
                    and actual.data_ptr() == pointer
                )
                assert torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
                from b12x.gemm._shared.wo_mxfp8 import materialize_mxfp8_scale_rows

                # Layout/provenance flags must preserve input quantization and
                # WO-A exactly, independently of WO-B atomic arrival order.
                torch.testing.assert_close(
                    bindings["packed"].x_q.values.view(torch.uint8),
                    bindings["generic"].x_q.values.view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
                packed_scale_rows = materialize_mxfp8_scale_rows(bindings["packed"].x_q)
                generic_scale_rows = materialize_mxfp8_scale_rows(
                    bindings["generic"].x_q
                )
                torch.testing.assert_close(
                    packed_scale_rows.view(torch.uint8),
                    generic_scale_rows.view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    bindings["packed"].tmp, bindings["generic"].tmp, rtol=0, atol=0
                )
                left = dequantize_mxfp8_rows_torch(
                    bindings["packed"].x_q.values,
                    packed_scale_rows,
                )
                right = dequantize_mxfp8_rows_torch(
                    weights.wo_a.values, weights.wo_a.scale_rows
                )
                previous_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    first_reference = torch.einsum(
                        "mkg,nkg->mng", left, right
                    ).bfloat16()
                    torch.testing.assert_close(
                        bindings["packed"].tmp, first_reference, rtol=0.01, atol=0.002
                    )
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = previous_tf32
                if (
                    max(packed.policy.split_k_slices, generic.policy.split_k_slices)
                    <= 2
                ):
                    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)
                for name, output in (("packed", actual), ("generic", expected)):
                    _assert_wo_b_quantized_reduction(
                        output, bindings[name], plans[name].prepared.state
                    )
                assert (
                    torch.nn.functional.cosine_similarity(
                        actual.float().flatten(), expected.float().flatten(), dim=0
                    )
                    > 0.99999
                )
        finally:
            graph.reset()


def test_wo_projection_run_prequantized_matches_inv_rope_and_cuda_graph() -> None:
    """Fused MLA -> MXFP8 -> wo.run_prequantized matches unfused inv-RoPE bit-for-bit."""
    require_b12x()
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )
    from b12x.attention._shared.mla.prefill import run_unified_prefill
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    device = torch.device("cuda")
    m_rows = 128
    groups = 8
    heads_per_group = 8
    heads = groups * heads_per_group
    group_width = heads_per_group * 512
    rank = 128
    hidden = 512
    page_size = 64

    gen = torch.Generator(device=device).manual_seed(2026)
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    swa_kv = (torch.randn((128, 512), device=device, generator=gen) * 0.25).bfloat16()
    idx_kv = (torch.randn((128, 512), device=device, generator=gen) * 0.25).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    idx_cache = pack_deepseek_v41_cache_reference(
        idx_kv, page_size=page_size, cache_kind="indexed"
    )
    swa_indices = (
        torch.arange(64, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(m_rows, -1)
        .contiguous()
    )
    idx_indices = (
        torch.arange(128, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(m_rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((m_rows,), 64, device=device, dtype=torch.int32)
    idx_lengths = torch.full((m_rows,), 128, device=device, dtype=torch.int32)
    q = (
        torch.randn((m_rows, heads, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    sink = torch.zeros((heads,), device=device, dtype=torch.float32)
    positions = torch.arange(m_rows, device=device, dtype=torch.int64)
    cos_sin = torch.randn(
        (m_rows, 64), device=device, dtype=torch.float32, generator=gen
    )

    wo_a = (
        torch.randn((groups, rank, group_width), device=device, dtype=torch.bfloat16)
        / group_width**0.5
    )
    wo_b = (
        torch.randn((hidden, groups * rank), device=device, dtype=torch.bfloat16)
        / (groups * rank) ** 0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(wo_a, wo_b)
    mla_bf16 = torch.empty((m_rows, heads, 512), dtype=torch.bfloat16, device=device)
    lse_buf = torch.empty((m_rows, heads), dtype=torch.float32, device=device)
    caps = wo.Caps(
        device=device,
        max_tokens=m_rows,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    declaration = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": heads_per_group,
            "nope_dim": 448,
            "rope_dim": 64,
            "positions_dtype": "int64",
            "cos_sin_dtype": "float32",
        },
    )
    resources = ExitStack()
    specs = ()

    def prepare(state):
        nonlocal specs
        specs = state._scratch_state.scratch_specs()
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device) for spec in specs
        )
        binding = state.bind_inv_rope(
            scratch=scratch,
            o=mla_bf16,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=448,
            rope_dim=64,
        )
        return PreparedCall(run=lambda: state.run_inv_rope(binding))

    session = resources.enter_context(
        PreparationSession(device=device, autotune=False, compile_workers=2)
    )
    resources.enter_context(
        session.prepare((declaration.request(name="wo", prepare_call=prepare),))
    )

    with resources:
        plan = declaration
        scratch_ref = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device) for spec in specs
        )
        scratch_preq = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device) for spec in specs
        )
        binding_ref = wo.bind_inv_rope(
            plan,
            o=mla_bf16,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=448,
            rope_dim=64,
            scratch=scratch_ref,
        )
        binding_skip = wo.bind_inv_rope(
            plan,
            o=mla_bf16,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=448,
            rope_dim=64,
            scratch=scratch_preq,
        )
        from b12x.gemm._shared.wo_mxfp8 import (
            MXFP8Rows,
            materialize_mxfp8_scale_rows,
        )

        out_preq = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
        fused_scale_rows = torch.empty(
            (groups, m_rows, group_width // 32),
            dtype=torch.float8_e8m0fnu,
            device=device,
        )
        x_q_fused = MXFP8Rows(
            values=binding_skip.x_q.values,
            scale_rows=(
                binding_skip.x_q.scale_rows
                if binding_skip.x_q.scale_rows is not None
                else fused_scale_rows
            ),
            scale_mma=binding_skip.x_q.scale_mma,
        )

        def _run_unfused() -> torch.Tensor:
            run_unified_prefill(
                q=q,
                kv_cache=swa_cache,
                topk_indices=swa_indices,
                sm_scale=512**-0.5,
                page_block_size=page_size,
                topk_length=swa_lengths,
                attn_sink=sink,
                output=mla_bf16,
                lse_out=lse_buf,
                extra_kv_cache=idx_cache,
                extra_indices=idx_indices,
                extra_topk_length=idx_lengths,
                extra_page_block_size=page_size,
                traits_override=traits,
                mg_enabled=True,
            )
            return wo.run_inv_rope(binding=binding_ref, plan=plan)

        def _run_fused_prequantized() -> torch.Tensor:
            run_unified_prefill(
                q=q,
                kv_cache=swa_cache,
                topk_indices=swa_indices,
                sm_scale=512**-0.5,
                page_block_size=page_size,
                topk_length=swa_lengths,
                attn_sink=sink,
                lse_out=lse_buf,
                extra_kv_cache=idx_cache,
                extra_indices=idx_indices,
                extra_topk_length=idx_lengths,
                extra_page_block_size=page_size,
                traits_override=traits,
                mg_enabled=True,
                mxfp8_wo_out=x_q_fused,
                positions=positions,
                cos_sin_cache=cos_sin,
                mxfp8_heads_per_group=heads_per_group,
            )
            return wo.run_prequantized(
                x_q=binding_skip.x_q,
                weights=weights,
                scratch=scratch_preq,
                plan=plan,
                out=out_preq,
            )

        expected = _run_unfused().clone()
        actual_preq = _run_fused_prequantized().clone()
        actual_skip = wo.run_inv_rope(
            binding=binding_skip, plan=plan, skip_quantize_a=True
        ).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(actual_preq).all()
        assert torch.equal(
            binding_skip.x_q.values.view(torch.uint8),
            binding_ref.x_q.values.view(torch.uint8),
        )
        assert torch.equal(
            x_q_fused.scale_rows.view(torch.uint8),
            materialize_mxfp8_scale_rows(binding_ref.x_q).view(torch.uint8),
        )
        assert torch.equal(actual_preq, expected)
        assert torch.equal(actual_skip, expected)

        # Verify CUDA graph capture + replay with zero extra allocations.
        graph = torch.cuda.CUDAGraph()
        try:
            out_preq.zero_()
            allocated = torch.cuda.memory_allocated(device)
            with torch.cuda.graph(graph):
                graphed_out = _run_fused_prequantized()
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated
            assert torch.equal(graphed_out, expected)
        finally:
            graph.reset()

        # Verify upfront shape and weight-geometry validation on run_prequantized.
        from types import SimpleNamespace

        wrong_factor_xq = SimpleNamespace(
            values=binding_skip.x_q.values.reshape(
                m_rows, group_width // 2, groups * 2
            ),
            scale_rows=binding_skip.x_q.scale_rows,
            scale_mma=binding_skip.x_q.scale_mma,
        )
        with pytest.raises(ValueError, match="x_q.values shape"):
            wo.run_prequantized(
                x_q=wrong_factor_xq,
                weights=weights,
                scratch=scratch_preq,
                plan=plan,
                out=out_preq,
            )
        wrong_weights = quantize_wo_projection_weights_mxfp8_torch(
            wo_a[:, : rank // 2, :].contiguous(),
            wo_b[:, : groups * (rank // 2)].contiguous(),
        )
        with pytest.raises(ValueError, match="scratch caps"):
            wo.run_prequantized(
                x_q=binding_skip.x_q,
                weights=wrong_weights,
                scratch=scratch_preq,
                plan=plan,
                out=out_preq,
            )


def test_wo_projection_prequantized_operation_omits_x_q_and_skips_a16() -> None:
    """operation='prequantized' omits x_q scratch and stays on backend='mxfp8' even for M<=32."""
    from types import SimpleNamespace
    from b12x.preparation import DeviceIdentity

    device = SimpleNamespace(
        ordinal=0,
        identity=DeviceIdentity(
            "nvidia",
            (12, 0),
            188,
            "Synthetic SM120",
        ),
    )
    for tokens in (1, 16, 128, 4096):
        caps = wo.Caps(
            device="cuda:0",
            max_tokens=tokens,
            groups=8,
            group_width=4096,
            rank=1024,
            hidden=5120,
        )
        inv_rope_plan = wo.plan(
            caps,
            invocation={
                "operation": "inv_rope",
                "heads_per_group": 8,
                "nope_dim": 448,
                "rope_dim": 64,
                "positions_dtype": "int64",
                "cos_sin_dtype": "float32",
            },
        )
        preq_plan = wo.plan(caps, invocation={"operation": "prequantized"})
        config = preq_plan.contract.default_config(preq_plan.query, device.identity)
        assert config.backend == "mxfp8"
        preq_plan.contract.validate_query(preq_plan.query, device.identity)
        preq_plan.contract.validate_config(preq_plan.query, config, device.identity)
        space = preq_plan.contract.parameter_space(preq_plan.query, device.identity)
        assert all(choice["backend"] == "mxfp8" for choice in space.configurations())

        mxfp8_cfg = wo.WoProjectionConfig(backend="mxfp8")
        inv_bytes = inv_rope_plan._memory_requirements(mxfp8_cfg, device).scratch_nbytes
        preq_bytes = preq_plan._memory_requirements(mxfp8_cfg, device).scratch_nbytes
        assert inv_bytes - preq_bytes >= tokens * 8 * 4096
        if tokens == 1:
            factories = {
                job.factory for job in preq_plan._compile_jobs(mxfp8_cfg, device)
            }
            assert "b12x.gemm._shared.wo_mxfp8:compile_wo_quantizers" not in factories


@pytest.mark.parametrize("use_bases", [False, True])
@pytest.mark.parametrize("m_rows", [64, 128])
def test_wo_projection_run_prequantized_out_compiled_and_cuda_graph(
    m_rows: int, use_bases: bool
) -> None:
    """wo.run_prequantized_out traces through torch.compile and matches inv_rope bit-for-bit."""
    require_b12x()
    device = torch.device("cuda")
    groups, heads_per_group, rank, hidden = 2, 8, 128, 256
    heads = groups * heads_per_group
    group_width = heads_per_group * 512

    gen = torch.Generator(device=device).manual_seed(2027 + m_rows)
    o = (
        torch.randn((m_rows, heads, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    positions = torch.arange(m_rows, device=device, dtype=torch.int64)
    angles = torch.randn((m_rows, 32), device=device, generator=gen)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).float().contiguous()
    wo_a = (
        torch.randn((groups, rank, group_width), device=device, dtype=torch.bfloat16)
        / group_width**0.5
    )
    wo_b = (
        torch.randn((hidden, groups * rank), device=device, dtype=torch.bfloat16)
        / (groups * rank) ** 0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(wo_a, wo_b)

    caps = wo.Caps(
        device=device,
        max_tokens=m_rows,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    inv_plan = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": heads_per_group,
            "nope_dim": 448,
            "rope_dim": 64,
            "positions_dtype": "int64",
            "cos_sin_dtype": "float32",
        },
    )
    preq_plan = wo.plan(caps, invocation={"operation": "prequantized"})

    val_shape, sr_shape, sm_shape = wo.input_storage_shapes(m_rows, groups, group_width)
    x_bases = (
        torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device),
        torch.empty(sr_shape, dtype=torch.uint8, device=device),
        torch.empty(sm_shape, dtype=torch.uint8, device=device),
    )
    x_rows = wo.input_rows_from_bases(*x_bases, groups=groups)

    def prepare_inv(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in state.scratch_specs()
        )
        binding = state.bind_inv_rope(
            scratch=scratch,
            o=o,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=448,
            rope_dim=64,
        )
        return PreparedCall(run=lambda: state.run_inv_rope(binding))

    def prepare_preq(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in state.scratch_specs()
        )
        out_buf = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
        return PreparedCall(
            run=lambda: state.run_prequantized(
                x_q=x_rows, weights=weights, scratch=scratch, out=out_buf
            )
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (
                inv_plan.request(name="wo_inv", prepare_call=prepare_inv),
                preq_plan.request(name="wo_preq", prepare_call=prepare_preq),
            )
        )
        (inv_spec,) = inv_plan.scratch_specs()
        (preq_spec,) = preq_plan.scratch_specs()
        assert preq_spec.nbytes < inv_spec.nbytes
        inv_scratch = torch.empty(inv_spec.shape, dtype=inv_spec.dtype, device=device)
        preq_scratch = torch.empty(
            preq_spec.shape, dtype=preq_spec.dtype, device=device
        )
        out_ref = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
        out_actual = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)

        # Quantize reference into x_rows (populating x_bases) and run inv_rope_out.
        wo.quantize_input_inv_rope(
            o,
            positions,
            cos_sin,
            groups=groups,
            heads_per_group=heads_per_group,
            nope_dim=448,
            rope_dim=64,
            plan=inv_plan,
            out=x_rows,
        )
        wo.run_inv_rope_out(
            o,
            positions,
            cos_sin,
            weights,
            out=out_ref,
            scratch=inv_scratch,
            plan=inv_plan,
        )

        # Poison preq_scratch and verify compiled custom op + CUDA graph replay.
        preq_scratch.fill_(255)

        def forward(v, sr, sm):
            operand = (
                (v, sr, sm)
                if use_bases
                else wo.input_rows_from_bases(v, sr, sm, groups=groups)
            )
            return wo.run_prequantized_out(
                operand, weights, out=out_actual, scratch=preq_scratch, plan=preq_plan
            )

        compiled = torch.compile(forward, fullgraph=True, dynamic=use_bases)
        out_actual.fill_(float("nan"))
        compiled(*x_bases)
        torch.cuda.synchronize(device)
        assert torch.equal(out_actual, out_ref)

        graph = torch.cuda.CUDAGraph()
        try:
            out_actual.fill_(float("nan"))
            preq_scratch.fill_(255)
            allocated = torch.cuda.memory_allocated(device)
            with torch.cuda.graph(graph):
                compiled(*x_bases)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated
            assert torch.equal(out_actual, out_ref)
        finally:
            graph.reset()

        # Verify prequantized plan rejects raw bind / quantize_input.
        with pytest.raises(ValueError, match="run_prequantized"):
            wo.bind(
                preq_plan,
                scratch=preq_scratch,
                source_tgd=o.view(m_rows, groups, group_width),
                weights=weights,
            )
        with pytest.raises(ValueError, match="quantize_a"):
            wo.quantize_input(o.view(m_rows, groups, group_width), plan=preq_plan)
