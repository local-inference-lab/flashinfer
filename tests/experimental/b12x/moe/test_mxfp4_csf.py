"""MXFP4-CSF preserves native W4A8 expert math and serialized scale scratch."""

import b12x.moe._shared.kernels.w4a16.kernel.fused_launch as w4a16_fused_launch


from dataclasses import replace

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.preparation import PreparationSession, PreparedCall, detect_device
from ..conftest import require_b12x
from ..quantization.test_mxfp4_csf import fixture


def _pin_expansion(plans, device):
    """Compare identical compute geometries while exercising expanded scale scratch."""
    native = plans[0]
    config = native.contract.default_config(
        native.query, detect_device(device).identity
    )
    config = replace(config, csf_inline_scales=False)
    return [replace(plan, override=config) for plan in plans]


@pytest.mark.parametrize("tokens", [1, 17, 33, 128])
@pytest.mark.parametrize("h,n", [(512, 192), (5120, 576), (512, 256)])
@pytest.mark.parametrize("raw", ["blocks"])
@pytest.mark.parametrize("nonlinearity", ["silu", "situ"])
def test_native_expert_output_and_shared_scratch_poisoned_replay(
    tokens, h, n, raw, nonlinearity, activation_mode="a8"
):
    device = require_b12x()
    e, topk = 8, 2
    first, s13 = fixture(2 * n, h // 32, finite_scales=True)
    second, s2 = fixture(h, n // 32, finite_scales=True)
    from b12x.loader._csf_blocks import export_csf_blocks

    def cpu_planes(batch):
        offsets = batch.exception_offsets.cpu().tolist()
        records = batch.exceptions.cpu()
        return moe.CsfBlockPlanes(
            tuple(
                export_csf_blocks(
                    f.cpu(),
                    records[a:b],
                    rows=batch.rows,
                    columns=batch.columns,
                    quantization="mxfp4",
                )
                for f, a, b in zip(batch.fixed, offsets[:-1], offsets[1:], strict=True)
            )
        )

    first, second = cpu_planes(first), cpu_planes(second)
    w13 = torch.randint(0, 256, (e, 2 * n, h // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e, h, n // 2), dtype=torch.uint8, device=device)
    one = torch.ones(e, device=device)
    weight_plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode=activation_mode, nonlinearity=nonlinearity, io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=n),
    )
    packed = moe.PackedWeights(
        w13=w13.clone(),
        w2=w2.clone(),
        w13_block_scales=s13,
        w2_block_scales=s2,
        w13_global_scales=one,
        w2_global_scales=one,
    )
    ordinary = moe.prepare_weights(plan=weight_plan, weights=packed)
    buffers = tuple(
        torch.empty_like(scale).view(torch.uint8)
        for scale in (ordinary._impl.w1_blockscale, ordinary._impl.w2_blockscale)
    )
    compressed = moe.Mxfp4CsfWeights(
        w13=w13,
        w2=w2,
        w13_scales=first,
        w2_scales=second,
        w13_scale_scratch=buffers[0],
        w2_scale_scratch=buffers[1],
    )
    experts = [ordinary, moe.prepare_weights(plan=weight_plan, weights=compressed)]
    impl = experts[1]._impl
    assert impl.w1_blockscale.data_ptr() == buffers[0].data_ptr()
    assert impl.w2_blockscale.data_ptr() == buffers[1].data_ptr()
    native = impl.representation.value
    assert (
        getattr(
            native, "w13_scale" if activation_mode == "a16" else "w13_sfb"
        ).data_ptr()
        == buffers[0].data_ptr()
    )
    assert (
        getattr(native, "w2_scale" if activation_mode == "a16" else "w2_sfb").data_ptr()
        == buffers[1].data_ptr()
    )
    for attr in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale"):
        assert torch.equal(
            getattr(experts[0]._impl, attr), getattr(experts[1]._impl, attr)
        )
    plans = [
        moe.plan_execution(
            experts=owner,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
            invocation={"fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=True),
        )
        for owner in experts
    ]
    plans = _pin_expansion(plans, device)
    source = torch.randn(tokens, h, dtype=torch.bfloat16, device=device) * 0.1
    ids = torch.stack(
        [torch.randperm(e, device=device)[:topk] for _ in range(tokens)]
    ).to(torch.int32)
    probabilities = torch.softmax(torch.randn(tokens, topk, device=device), -1)

    def prepare(state):
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in state.scratch.scratch_specs()
        )
        output = torch.empty_like(source)
        binding = state.bind(
            a=source,
            topk_ids=ids,
            topk_weights=probabilities,
            output=output,
            scratch=scratch,
            input_scales_static=True,
        )
        return PreparedCall(
            run=lambda: state.run(binding), output=output, owners=(scratch, binding)
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            tuple(
                p.request(name=f"mxfp4-scale-storage-{i}", prepare_call=prepare)
                for i, p in enumerate(plans)
            )
        )
        owners, outputs, bindings, graphs = [], [], [], []
        for plan in plans:
            scratch = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in plan.scratch_specs()
            )
            output = torch.empty_like(source)
            binding = moe.bind(
                plan,
                a=source,
                topk_ids=ids,
                topk_weights=probabilities,
                output=output,
                scratch=scratch,
                input_scales_static=True,
            )
            owners.append(scratch)
            outputs.append(output)
            bindings.append(binding)
        session.freeze()
        for binding in bindings:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                moe.run(binding=binding)
            graphs.append(graph)
        for _ in range(3):
            source.neg_()
            ids.add_(1).remainder_(e)
            for buffer in buffers:
                buffer.view(torch.uint8).fill_(0x7F)
            for output in outputs:
                output.fill_(float("nan"))
            for binding in bindings:
                if binding.barrier_count is not None:
                    binding.barrier_count.fill_(123)
                    binding.barrier_epoch.fill_(-42)
            allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            for graph in graphs:
                graph.replay()
            torch.cuda.synchronize()
            assert (
                torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
            )
            active = ids.unique()
            for name in ("w1_blockscale", "w2_blockscale"):
                torch.testing.assert_close(
                    getattr(experts[1]._impl, name).view(torch.uint8)[active],
                    getattr(experts[0]._impl, name).view(torch.uint8)[active],
                    rtol=0,
                    atol=0,
                    msg=name,
                )
            assert torch.isfinite(outputs[0]).all() and torch.count_nonzero(outputs[0])
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
        for graph in graphs:
            graph.reset()


def _csf_planes(rows, columns, *, experts, seed):
    """Scale blocks with sparse exceptions and densely overridden rows."""
    import numpy as np

    from b12x.loader._csf_blocks import export_csf_blocks

    device = require_b12x()
    rng = np.random.default_rng(seed + rows + columns)
    fixed, exceptions, grids = [], [], []
    for _ in range(experts):
        bases = rng.integers(120, 126, rows).astype(np.uint8)
        grid = bases[:, None] + rng.integers(0, 2, (rows, columns)).astype(np.uint8)
        grid.reshape(-1)[::97] = rng.integers(116, 130, grid.reshape(-1)[::97].shape)
        for row in rng.choice(rows - 4, 3, replace=False):
            grid[row : row + 4] = rng.integers(114, 132, (4, columns))
        selected = grid == bases[:, None] + 1
        outside = (grid != bases[:, None]) & ~selected
        selectors = np.packbits(selected, axis=1, bitorder="little")
        fixed.append(
            torch.from_numpy(
                np.concatenate(
                    (bases.reshape(-1, 16), selectors.reshape(rows // 16, -1)), 1
                )
            )
        )
        position = np.flatnonzero(outside).astype(np.uint32)
        exceptions.append(
            torch.from_numpy(
                position | (grid.reshape(-1)[position].astype(np.uint32) << 24)
            )
        )
        grids.append(grid)
    batch = moe.CsfBlockPlanes(
        tuple(
            export_csf_blocks(f, x, rows=rows, columns=columns, quantization="mxfp4")
            for f, x in zip(fixed, exceptions, strict=True)
        )
    )
    return batch, torch.from_numpy(np.stack(grids)).to(device)


def _prepare_arms(
    h, n, layout, monkeypatch, *, experts=8, seed=0, activation_mode="a8", packing=None
):
    """Native and compressed experts sharing the same MXFP4 arithmetic."""
    device = require_b12x()
    first, s13 = _csf_planes(2 * n, h // 32, experts=experts, seed=seed)
    second, s2 = _csf_planes(h, n // 32, experts=experts, seed=seed + 1)
    w13 = torch.randint(
        0, 256, (experts, 2 * n, h // 2), dtype=torch.uint8, device=device
    )
    w2 = torch.randint(0, 256, (experts, h, n // 2), dtype=torch.uint8, device=device)
    one = torch.ones(experts, device=device)
    weight_plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout=layout),
        activation=moe.ActivationSpec(
            mode=activation_mode, nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        constraints=moe.WeightPlanConstraints(required_packing=packing),
        geometry=moe.MoEGeometry(
            num_experts=experts, hidden_size=h, intermediate_size=n
        ),
    )
    native = moe.prepare_weights(
        plan=weight_plan,
        weights=moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=one,
            w2_global_scales=one,
        ),
    )
    arms, scratch = [native], []
    for _ in range(1):
        buffers = (torch.empty_like(s13), torch.empty_like(s2))
        arms.append(
            moe.prepare_weights(
                plan=weight_plan,
                weights=moe.Mxfp4CsfWeights(
                    w13=w13.clone(),
                    w2=w2.clone(),
                    w13_scales=first,
                    w2_scales=second,
                    w13_scale_scratch=buffers[0],
                    w2_scale_scratch=buffers[1],
                ),
            )
        )
        scratch.append(buffers)
    return arms, scratch


def _assert_bitwise(expected, actual):
    assert torch.isfinite(expected).all() and torch.count_nonzero(expected)
    assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("layout", ["w13", "w31"])
@pytest.mark.parametrize(
    "h,n,tokens",
    [
        (h, n, tokens)
        for h, n in ((5120, 576), (1024, 320), (512, 256))
        for tokens in (1, 8, 17, 64, 512)
    ],
)
def test_expanded_scales_match_native_under_poisoned_replay(
    h,
    n,
    tokens,
    layout,
    ids_dtype,
    monkeypatch,
    after_plan=None,
    inline=False,
    execution_override=None,
    activation_mode="a8",
    deterministic=True,
    packing=None,
    inactive=False,
    zero_tiny=False,
    compiled_packed_expansion=False,
):
    """Poisoned scale scratch is restored before native kernels execute."""
    device = require_b12x()
    e, topk = 8, 2
    (native, expanded), scratch = _prepare_arms(
        h, n, layout, monkeypatch, activation_mode=activation_mode, packing=packing
    )
    if packing == "source_native":
        assert native.plan._impl.w4a16_weight_layout == "modelopt"
        assert native._impl.representation.value.micro_w13_scale is not None
    assert expanded._impl.nvfp4_csf is not None
    assert expanded._impl.w1_blockscale.data_ptr() == scratch[0][0].data_ptr()
    arms = (native, expanded)
    plans = [
        moe.plan_execution(
            experts=owner,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
            invocation={"fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=deterministic),
            override=replace(execution_override, csf_inline_scales=(inline and i == 1))
            if execution_override is not None
            else None,
        )
        for i, owner in enumerate(arms)
    ]
    if execution_override is None:
        plans = _pin_expansion(plans, device)
    if after_plan is not None:
        after_plan()
    source = torch.randn(tokens, h, dtype=torch.bfloat16, device=device) * 0.1
    if zero_tiny:
        source[0].zero_()
        source[1].mul_(1e-10)
    ids = torch.stack(
        [torch.randperm(e, device=device)[:topk] for _ in range(tokens)]
    ).to(ids_dtype)
    probabilities = torch.softmax(torch.randn(tokens, topk, device=device), -1)

    def prepare(state):
        buffers = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in state.scratch.scratch_specs()
        )
        output = torch.empty_like(source)
        binding = state.bind(
            a=source,
            topk_ids=ids,
            topk_weights=probabilities,
            output=output,
            scratch=buffers,
            input_scales_static=True,
        )
        return PreparedCall(
            run=lambda: state.run(binding), output=output, owners=(buffers, binding)
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            tuple(
                p.request(name=f"mxfp4-csf-expansion-{i}", prepare_call=prepare)
                for i, p in enumerate(plans)
            )
        )
        owners, outputs, graphs = [], [], []
        for plan in plans:
            buffers = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in plan.scratch_specs()
            )
            output = torch.empty_like(source)
            binding = moe.bind(
                plan,
                a=source,
                topk_ids=ids,
                topk_weights=probabilities,
                output=output,
                scratch=buffers,
                input_scales_static=True,
            )
            owners.append((buffers, binding))
            outputs.append(output)
        if compiled_packed_expansion:
            assert owners[1][1].csf_route_pack
        session.freeze()
        for _, binding in owners:

            def run(binding=binding):
                return moe.run(binding=binding)

            forward = (
                torch.compile(run, fullgraph=True) if compiled_packed_expansion else run
            )
            forward()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                forward()
            graphs.append(graph)
        for _ in range(3):
            source.neg_()
            ids.add_(1).remainder_(e)
            if inactive:
                ids[0, 0] = -1
                if tokens > 1:
                    ids[-1, -1] = 2**32 if ids_dtype == torch.int64 else e
            for buffer in scratch[0]:
                buffer.view(torch.uint8).fill_(0xFF)
            for output in outputs:
                output.fill_(float("nan"))
            if compiled_packed_expansion:
                for _, binding in owners:
                    for buffer in (
                        binding.packed_route_indices,
                        binding.block_expert_ids,
                        binding.packed_route_count,
                    ):
                        buffer.fill_(-42)
            allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            for graph in graphs:
                graph.replay()
            torch.cuda.synchronize()
            assert (
                torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
            )
            _assert_bitwise(outputs[0], outputs[1])
            assert all(
                bool((buffer.view(torch.uint8) == 0xFF).all()) == inline
                for buffer in scratch[0]
            )
        for graph in graphs:
            graph.reset()


@pytest.mark.parametrize("capacity", [8, 512])
def test_expansion_capacity_plan_reuses_its_launches_for_live_counts(
    capacity, monkeypatch
):
    """One planned capacity serves smaller live counts under frozen resolution."""
    device = require_b12x()
    e, h, n, topk = 8, 5120, 576, 6
    (native, expanded), scratch = _prepare_arms(h, n, "w31", monkeypatch, seed=3)
    plans = [
        moe.plan_execution(
            experts=owner,
            capacity=moe.ExecutionCapacity(max_tokens=capacity, top_k=topk),
            invocation={"fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=True),
        )
        for owner in (native, expanded)
    ]
    plans = _pin_expansion(plans, device)
    source = torch.randn(capacity, h, dtype=torch.bfloat16, device=device) * 0.1
    ids = torch.stack(
        [torch.randperm(e, device=device)[:topk] for _ in range(capacity)]
    ).to(torch.int32)
    probabilities = torch.softmax(torch.randn(capacity, topk, device=device), -1)

    def bind(plan, rows):
        buffers = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        )
        output = torch.empty_like(source[:rows])
        binding = moe.bind(
            plan,
            a=source[:rows],
            topk_ids=ids[:rows],
            topk_weights=probabilities[:rows],
            output=output,
            scratch=buffers,
            input_scales_static=True,
        )
        return binding, output, buffers

    def prepare(state):
        buffers = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in state.scratch.scratch_specs()
        )
        output = torch.empty_like(source)
        binding = state.bind(
            a=source,
            topk_ids=ids,
            topk_weights=probabilities,
            output=output,
            scratch=buffers,
            input_scales_static=True,
        )
        return PreparedCall(
            run=lambda: state.run(binding), output=output, owners=(buffers, binding)
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            tuple(
                p.request(name=f"csf-expansion-live-{i}", prepare_call=prepare)
                for i, p in enumerate(plans)
            )
        )
        session.freeze()
        for rows in sorted({1, 3, capacity // 2 + 1, capacity}):
            (reference, expected, _), (binding, actual, _) = (
                bind(plan, rows) for plan in plans
            )
            for buffer in scratch[0]:
                buffer.view(torch.uint8).fill_(0xFF)
            moe.run(binding=reference)
            moe.run(binding=binding)
            torch.cuda.synchronize()
            _assert_bitwise(expected, actual)


@pytest.mark.parametrize("tokens", [17, 512])
def test_prefill_expands_all_scales(tokens, monkeypatch):
    """Prefill restores native scales for every expert before graph replay."""
    device = require_b12x()
    e, h, n, topk = 8, 5120, 576, 6
    (native, expanded), scratch = _prepare_arms(h, n, "w31", monkeypatch, seed=5)
    plans = [
        moe.plan_execution(
            experts=owner,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
            invocation={"fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=True),
        )
        for owner in (native, expanded)
    ]
    plans = _pin_expansion(plans, device)
    source = torch.randn(tokens, h, dtype=torch.bfloat16, device=device) * 0.1
    ids = torch.stack(
        [torch.randperm(e, device=device)[:topk] for _ in range(tokens)]
    ).to(torch.int32)
    probabilities = torch.softmax(torch.randn(tokens, topk, device=device), -1)

    def bind(plan):
        buffers = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        )
        output = torch.empty_like(source)
        binding = moe.bind(
            plan,
            a=source,
            topk_ids=ids,
            topk_weights=probabilities,
            output=output,
            scratch=buffers,
            input_scales_static=True,
        )
        return PreparedCall(
            run=lambda: moe.run(binding=binding),
            output=output,
            owners=(buffers, binding),
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            tuple(
                p.request(
                    name=f"csf-expansion-large-{i}",
                    prepare_call=lambda state, p=p: bind(p),
                )
                for i, p in enumerate(plans)
            )
        )
        calls = [bind(plan) for plan in plans]
        session.freeze()
        graphs = []
        for call in calls:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                call.run()
            graphs.append(graph)
        for _ in range(2):
            source.neg_()
            ids.add_(1).remainder_(e)
            for buffer in scratch[0]:
                buffer.view(torch.uint8).fill_(0xFF)
            for call in calls:
                call.output.fill_(float("nan"))
            for graph in graphs:
                graph.replay()
            torch.cuda.synchronize()
            _assert_bitwise(calls[0].output, calls[1].output)
            reference = native._impl.representation.value
            for buffer, expected in zip(
                scratch[0], (reference.w13_sfb, reference.w2_sfb), strict=True
            ):
                assert torch.equal(
                    buffer.view(torch.uint8).view(-1),
                    expected.view(torch.uint8).view(-1),
                )
        for graph in graphs:
            graph.reset()


@pytest.mark.parametrize("tokens", [1, 33, 128])
@pytest.mark.parametrize("mode", ["a8", "a16"])
@pytest.mark.parametrize("h,n", [(5120, 576), (512, 256), (5120, 288), (256, 96)])
def test_block_scales_use_native_expert_math_and_shared_scratch(tokens, mode, h, n):
    test_native_expert_output_and_shared_scratch_poisoned_replay(
        tokens=tokens,
        h=h,
        n=n,
        raw="blocks",
        nonlinearity="silu",
        activation_mode=mode,
    )


@pytest.mark.parametrize(
    "h,n,tokens,backend,tile_m",
    [
        (512, 256, 8, "dynamic", 16),
        (512, 256, 32, "dynamic", 32),
        (512, 384, 33, "dynamic", 32),
        (512, 192, 8, "dynamic", 16),
        (5120, 576, 128, "dynamic", 16),
        (512, 256, 4, "w4a16", None),
        (512, 192, 32, "w4a16", None),
    ],
)
@pytest.mark.parametrize("layout", ["w13", "w31"])
def test_inline_poisoned_graph(h, n, tokens, backend, tile_m, layout, monkeypatch):
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig

    config = MoeDecodeConfig(
        backend=backend,
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=tile_m,
        dynamic_route_mode="grouped" if tile_m else None,
        w4a16_route_mode="packed" if backend == "w4a16" else None,
    )
    test_expanded_scales_match_native_under_poisoned_replay(
        h,
        n,
        tokens,
        layout,
        torch.int32,
        monkeypatch,
        inline=True,
        execution_override=config,
        activation_mode="a16" if backend == "w4a16" else "a8",
        packing="mma_packed" if backend == "w4a16" else None,
    )


@pytest.mark.parametrize(
    "h,n,tokens,fc1_tile_n,fuse_input_quantization",
    [
        (h, n, tokens, tile, False)
        for h, n, tokens in (
            (256, 192, 8),
            (512, 192, 1),
            (512, 192, 8),
            (512, 192, 16),
            (5120, 576, 8),
            (5120, 576, 16),
        )
        for tile in (64, 128)
    ]
    + [(h, n, 8, 128, True) for h, n in ((256, 192), (512, 192), (5120, 576))],
)
@pytest.mark.parametrize("layout", ["w13", "w31"])
@pytest.mark.parametrize("max_active_clusters", (None, 1))
@pytest.mark.parametrize(
    "copy_groups,pipeline_stages",
    (
        pytest.param(1, 1, id="single-slot"),
        pytest.param(1, 2, id="double-slot-one-group"),
        pytest.param(2, 2, id="double-slot-two-groups"),
    ),
)
@pytest.mark.parametrize("inline_scales", (False, True))
def test_compact_micro_inline_poisoned_graph(
    h,
    n,
    tokens,
    layout,
    fc1_tile_n,
    max_active_clusters,
    copy_groups,
    pipeline_stages,
    fuse_input_quantization,
    inline_scales,
    monkeypatch,
):
    config = moe.MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=max_active_clusters,
        micro_fc1_tile_n=fc1_tile_n,
        micro_fc1_max_copy_groups=copy_groups,
        micro_fc1_pipeline_stages=pipeline_stages,
        compact_fuse_input_quantization=fuse_input_quantization,
    )
    test_expanded_scales_match_native_under_poisoned_replay(
        h,
        n,
        tokens,
        layout,
        torch.int32,
        monkeypatch,
        inline=inline_scales,
        execution_override=config,
        inactive=True,
    )


@pytest.mark.parametrize("tokens", (4, 6, 8, 16))
@pytest.mark.parametrize("fc1_tile_n", (64, 128))
def test_compact_inline_task_metadata_follows_full_width_routes(
    tokens, fc1_tile_n, monkeypatch
):
    """A bounded grid reloads metadata for changing experts and N64 halves."""
    test_expanded_scales_match_native_under_poisoned_replay(
        5120,
        576,
        tokens,
        "w31",
        torch.int64,
        monkeypatch,
        inline=True,
        execution_override=moe.MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=1,
            micro_fc1_tile_n=fc1_tile_n,
        ),
        inactive=True,
        zero_tiny=True,
    )


def test_w4a16_wide_inline_poisoned_graph(monkeypatch):
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig

    compile_moe = w4a16_fused_launch.compile_w4a16_fused_moe

    def compile_wide(*args, **kwargs):
        kwargs["force_tile_config"] = (64, 256, 64, 256)
        return compile_moe(*args, **kwargs)

    monkeypatch.setattr(w4a16_fused_launch, "compile_w4a16_fused_moe", compile_wide)
    test_expanded_scales_match_native_under_poisoned_replay(
        512,
        256,
        32,
        "w31",
        torch.int32,
        monkeypatch,
        inline=True,
        execution_override=MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_route_mode="packed",
        ),
        activation_mode="a16",
        packing="mma_packed",
    )


@pytest.mark.parametrize("tokens", [4, 8])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_compiled_csf_packed_routes_restore_poisoned_scratch(
    tokens, ids_dtype, monkeypatch
):
    test_expanded_scales_match_native_under_poisoned_replay(
        512,
        192,
        tokens,
        "w31",
        ids_dtype,
        monkeypatch,
        activation_mode="a16",
        packing="source_native",
        inactive=True,
        compiled_packed_expansion=True,
        execution_override=moe.MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=None,
            w4a16_route_mode="packed",
            w4a16_block_size_m=16,
            w4a16_tile_config=(128, 64, 64, 128),
            w4a16_pipeline_stages=3,
            csf_inline_scales=False,
        ),
    )


@pytest.mark.parametrize(
    "h,n,e,topk,tokens,backend,param",
    [
        (2048, 320, 8, 5, 1, "micro", 64),
        (2048, 320, 8, 5, 1, "micro", 128),
        (2048, 320, 8, 5, 4, "micro", 64),
        (2048, 320, 8, 5, 32, "dynamic", 16),
        (2048, 320, 8, 5, 256, "dynamic", 128),
        (2048, 576, 8, 3, 17, "dynamic", 16),
    ],
)
def test_w4a8_inline_compact_1bit_exception_overflow_parity(
    h, n, e, topk, tokens, backend, param
):
    """Bitwise parity for inline compact 1-bit CSF when groups overflow >32 exceptions,
    combined with n64_tail (nr=64 / nc=2), odd topk (fused_groups=2 padding), and
    poisoned expanded scale scratch."""
    from b12x.moe.fused_moe._csf_preparation import prepare_online_csf_weights

    device = require_b12x()
    g = torch.Generator(device=device).manual_seed(17)

    def make_overflow_scales(shape):
        base = torch.randint(
            118, 125, shape[:-1] + (1,), generator=g, device=device, dtype=torch.int32
        )
        off = torch.randint(0, 2, shape, generator=g, device=device, dtype=torch.int32)
        scales = (base + off).to(torch.uint8)
        mask = torch.rand(shape, generator=g, device=device) < 0.14
        wild = torch.randint(
            105, 114, shape, generator=g, device=device, dtype=torch.uint8
        )
        scales = torch.where(mask, wild, scales)
        scales[0, :64, :3] = 108
        scales[0, 64 : min(128, shape[1]), :2] = 132
        return scales

    w13 = torch.randint(
        0, 256, (e, 2 * n, h // 2), generator=g, device=device, dtype=torch.uint8
    )
    w2 = torch.randint(
        0, 256, (e, h, n // 2), generator=g, device=device, dtype=torch.uint8
    )
    w13_s = make_overflow_scales((e, 2 * n, h // 32))
    w2_s = make_overflow_scales((e, h, n // 32))
    one = torch.ones(e, device=device, dtype=torch.float32)

    weight_plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=7.0
        ),
        geometry=moe.MoEGeometry(num_experts=e, hidden_size=h, intermediate_size=n),
    )
    nat = moe.prepare_weights(
        plan=weight_plan,
        weights=moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=w13_s.clone(),
            w2_block_scales=w2_s.clone(),
            w13_global_scales=one.clone(),
            w2_global_scales=one.clone(),
        ),
    )
    scratch_scales = (
        torch.empty_like(nat._impl.w1_blockscale).view(torch.uint8),
        torch.empty_like(nat._impl.w2_blockscale).view(torch.uint8),
    )
    csf = prepare_online_csf_weights(
        weight_plan,
        moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=w13_s.clone(),
            w2_block_scales=w2_s.clone(),
            w13_global_scales=one.clone(),
            w2_global_scales=one.clone(),
        ),
        scratch_scales,
    )
    # Confirm overflow (>32 exceptions in a single group) actually occurred in both planes.
    for plane in (csf._impl.nvfp4_csf.first, csf._impl.nvfp4_csf.second):
        st = plane.scales.storage.cpu()
        geom = plane.scales.geometry
        off = (
            st[geom.offsets : geom.offsets + geom.experts * geom.prefixes * 2]
            .view(torch.uint16)
            .to(torch.int32)
            .reshape(geom.experts, geom.prefixes)
        )
        max_cnt = max(
            int(off[ex, grp + grp // 32 + 1]) - int(off[ex, grp + grp // 32])
            for ex in range(geom.experts)
            for grp in range(geom.groups)
        )
        assert max_cnt > 32

    x = torch.randn((tokens, h), generator=g, dtype=torch.bfloat16, device=device) * 0.1
    logits = torch.randn((tokens, e), generator=g, dtype=torch.float32, device=device)
    logits[:, 0] += 5.0
    vals, ids = torch.topk(logits, topk, dim=-1)
    weights = torch.softmax(vals, dim=-1).to(torch.float32)
    ids = ids.to(torch.int32)

    dev_id = detect_device(device).identity
    outputs = {}
    for kind, owner, inline in (("native", nat, False), ("csf_inl", csf, True)):
        plan = moe.plan_execution(
            experts=owner,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
            invocation={"fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=True),
        )
        base_cfg = plan.contract.default_config(plan.query, dev_id)
        if backend == "micro":
            cfg = replace(
                base_cfg,
                backend="micro",
                micro_fc1_tile_n=param,
                dynamic_tile_m=None,
                dynamic_route_mode=None,
                csf_inline_scales=inline,
            )
        else:
            cfg = replace(
                base_cfg,
                backend="dynamic",
                dynamic_tile_m=param,
                dynamic_route_mode="grouped",
                csf_inline_scales=inline,
            )
        plan = replace(plan, override=cfg)

        def prepare_call(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch.scratch_specs()
            )
            out = torch.empty_like(x)
            binding = state.bind(
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            return PreparedCall(
                run=lambda: state.run(binding), output=out, owners=(sc, binding)
            )

        with PreparationSession(device=device, autotune=False, compile_workers=8) as sess:
            sess.prepare(
                (plan.request(name=f"ovf-{kind}-{tokens}-{backend}-{param}", prepare_call=prepare_call),)
            )
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in plan.scratch_specs()
            )
            out = torch.empty_like(x)
            binding = moe.bind(
                plan,
                a=x,
                topk_ids=ids,
                topk_weights=weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            if inline:
                for buf in scratch_scales:
                    buf.fill_(0x7F)
            moe.run(binding=binding)
            torch.cuda.synchronize()
            outputs[kind] = out.clone()

    assert torch.equal(outputs["csf_inl"], outputs["native"])
