"""Compressed scale declarations release storage and bind invocation-local planes."""

from copy import copy
from dataclasses import dataclass
import gc
from types import MappingProxyType, SimpleNamespace
import weakref

import pytest
import torch

from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
from b12x.moe.fused_moe import _binding_ops as ops, _impl
from b12x.moe.fused_moe import _token_outer
from b12x.moe.fused_moe._preparation import _FusedMoeCapacityState, _FusedMoeState
from b12x.moe.fused_moe._token_outer import State


@dataclass(frozen=True)
class Scales:
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    micro_w13_scale: torch.Tensor
    micro_w2_scale: torch.Tensor


@dataclass(frozen=True)
class Representation:
    value: Scales


@dataclass(frozen=True)
class Experts:
    _impl: object
    device: torch.device = torch.device("cpu")


def test_release_declaration_scales_preserves_runtime_aliases(monkeypatch):
    first, second = torch.empty(32), torch.empty(16)
    active = torch.empty(8, dtype=torch.int32)
    references = [weakref.ref(tensor) for tensor in (first, second, active)]
    impl = SimpleNamespace(
        w1_fp4=torch.empty(16, dtype=torch.uint8),
        w2_fp4=torch.empty(16, dtype=torch.uint8),
        w1_blockscale=first,
        w2_blockscale=second,
        nvfp4_csf=Nvfp4CsfDecoder(None, None, (), (), active),
        representation=Representation(Scales(first, second, first[4:12], second[2:6])),
    )
    layouts = ops.scale_templates(impl)
    execution = copy(impl)
    experts = SimpleNamespace(_impl=impl)
    state = _FusedMoeState(
        experts, None, None, None, None, None, execution_experts=execution
    )
    capacity = _FusedMoeCapacityState(MappingProxyType({1: state, 2: state}))
    monkeypatch.setattr(ops, "require_prepared", lambda *args: capacity)
    key = (impl.w1_fp4.data_ptr(), 0, impl.w2_fp4.data_ptr(), 0)
    monkeypatch.setattr(_impl, "_WEIGHT_CACHE", {key: (first, second)})
    monkeypatch.setattr(_impl, "_LAST_WEIGHTS", (key, (first, second)))
    del first, second, active
    ops.release_scale_templates(experts, object())
    ops.release_scale_templates(experts, object())
    gc.collect()
    assert all(reference() is None for reference in references)
    assert not _impl._WEIGHT_CACHE and _impl._LAST_WEIGHTS == (None, None)
    assert impl.w1_blockscale.is_meta and execution.w2_blockscale.is_meta
    buffers = [
        torch.empty_strided(
            layout.shape, layout.stride, dtype=layout.dtype, device=layout.device
        ).view(torch.uint8)
        for layout in layouts.planes
    ]
    buffers.append(torch.empty(layouts.active.shape, dtype=layouts.active.dtype))
    runtime = ops._scale_view(impl, buffers)
    assert runtime.w1_blockscale.data_ptr() == buffers[0].data_ptr()
    assert (
        runtime.representation.value.micro_w13_scale.data_ptr()
        == buffers[0].data_ptr() + 16
    )
    assert (
        runtime.representation.value.micro_w2_scale.data_ptr()
        == buffers[1].data_ptr() + 8
    )
    with pytest.raises(ValueError, match="preserve prepared tensor metadata"):
        ops._scale_view(impl, [buffers[0][:-4], *buffers[1:]])


def test_token_outer_releases_separate_routing_storage(monkeypatch):
    first, second = torch.empty(32), torch.empty(16)
    active, token_active = (
        torch.empty(8, dtype=torch.int32),
        torch.empty(8, dtype=torch.int32),
    )
    references = [
        weakref.ref(tensor) for tensor in (first, second, active, token_active)
    ]
    impl = SimpleNamespace(
        w1_fp4=torch.empty(16, dtype=torch.uint8),
        w2_fp4=torch.empty(16, dtype=torch.uint8),
        w1_blockscale=first,
        w2_blockscale=second,
        representation=None,
        nvfp4_csf=Nvfp4CsfDecoder(None, None, (), (), active),
    )
    experts = SimpleNamespace(_impl=impl)
    state = State(
        experts,
        None,
        None,
        None,
        scale_decoder=Nvfp4CsfDecoder(None, None, (), (), token_active),
    )
    monkeypatch.setattr(ops, "require_prepared", lambda *args: state)
    del first, second, active, token_active
    ops.release_scale_templates(experts, object())
    ops.release_scale_templates(experts, object())
    gc.collect()
    assert all(reference() is None for reference in references)
    assert state.scale_decoder.active.is_meta


def test_token_outer_binds_live_scale_planes_after_declaration_release(monkeypatch):
    first, second = torch.empty(32), torch.empty(16)
    active = torch.empty(8, dtype=torch.int32)
    impl = SimpleNamespace(
        w1_fp4=torch.empty(16, dtype=torch.uint8),
        w2_fp4=torch.empty(16, dtype=torch.uint8),
        w1_blockscale=first,
        w2_blockscale=second,
        representation=None,
        nvfp4_csf=Nvfp4CsfDecoder(None, None, (), (), active),
    )
    experts = Experts(impl)
    query = SimpleNamespace(
        hidden=8,
        tokens=2,
        top_k=3,
        dtype="bfloat16",
        output_layout="token",
        route_experts=0,
    )
    state = State(experts, query, None, None, scale_decoder=impl.nvfp4_csf)
    monkeypatch.setattr(ops, "require_prepared", lambda *args: state)
    ops.release_scale_templates(experts, object())
    monkeypatch.setattr(State, "scratch_specs", lambda self: ())
    monkeypatch.setattr(
        _token_outer, "scratch_tensor", lambda *args, **kwargs: torch.empty(0)
    )
    monkeypatch.setattr(_token_outer, "_layout", lambda *args: ((), 0))
    buffers = [
        torch.empty_like(first).view(torch.uint8),
        torch.empty_like(second).view(torch.uint8),
        torch.zeros_like(active),
    ]
    binding = state.bind(
        a=torch.empty((2, 8), dtype=torch.bfloat16),
        topk_ids=torch.zeros((2, 3), dtype=torch.int32),
        topk_weights=torch.ones((2, 3)),
        output=torch.empty((2, 8), dtype=torch.bfloat16),
        scratch=torch.empty(0),
        _scale_buffers=buffers,
    )
    assert binding.state is not state and state.experts._impl.w1_blockscale.is_meta
    assert binding.state.experts._impl.w1_blockscale.data_ptr() == buffers[0].data_ptr()
    assert binding.state.scale_decoder.active is buffers[2]


def test_reusable_experts_rematerialize_and_release_declaration_planes(monkeypatch):
    first, second = torch.empty(32), torch.empty(16)
    impl = SimpleNamespace(
        w1_fp4=torch.empty(16, dtype=torch.uint8),
        w2_fp4=torch.empty(16, dtype=torch.uint8),
        w1_blockscale=first,
        w2_blockscale=second,
        representation=Representation(Scales(first, second, first[4:12], second[2:6])),
        nvfp4_csf=Nvfp4CsfDecoder(
            None, None, (), (), torch.empty(8, dtype=torch.int32)
        ),
    )
    experts = Experts(impl)
    state = _FusedMoeState(experts, None, None, None, None, None)
    monkeypatch.setattr(ops, "require_prepared", lambda *args: state)
    del first, second
    for _ in range(2):
        ops.release_scale_templates(experts, object())
        assert impl.w1_blockscale.is_meta
        ops.materialize_scale_templates(experts)
        assert not impl.w1_blockscale.is_meta and not impl.w2_blockscale.is_meta
        assert impl.nvfp4_csf.active.eq(0).all()
        payload = impl.representation.value
        assert payload.micro_w13_scale.data_ptr() == impl.w1_blockscale.data_ptr() + 16
        assert payload.micro_w2_scale.data_ptr() == impl.w2_blockscale.data_ptr() + 8
        references = [
            weakref.ref(tensor)
            for tensor in (
                impl.w1_blockscale,
                impl.w2_blockscale,
                impl.nvfp4_csf.active,
            )
        ]
        del payload
        ops.release_scale_templates(experts, object())
        gc.collect()
        assert all(reference() is None for reference in references)


def test_weight_views_cache_reused_for_immutable_scales_and_cleared_on_release():
    impl = SimpleNamespace(
        w1_fp4=torch.empty(16, dtype=torch.uint8),
        w2_fp4=torch.empty(16, dtype=torch.uint8),
        w1_blockscale=torch.empty(32, dtype=torch.uint8),
        w2_blockscale=torch.empty(16, dtype=torch.uint8),
        nvfp4_csf=None,
        representation=None,
    )
    experts = Experts(impl)
    state = _FusedMoeState(experts, None, None, None, None, None)
    capacity = _FusedMoeCapacityState(MappingProxyType({1: state, 4: state}))

    cache_single = ops._weight_views_cache(state, [])
    cache_capacity = ops._weight_views_cache(capacity, [])
    assert cache_single is cache_capacity
    cached_tensor = torch.empty(16, dtype=torch.uint8)
    ref = weakref.ref(cached_tensor)
    cache_single["sentinel"] = cached_tensor
    del cached_tensor

    # Ephemeral scale buffers must never share or populate the persistent cache.
    ephemeral_a = ops._weight_views_cache(capacity, [torch.empty(4, dtype=torch.uint8)])
    ephemeral_b = ops._weight_views_cache(capacity, [torch.empty(4, dtype=torch.uint8)])
    assert ephemeral_a is not cache_single
    assert ephemeral_b is not ephemeral_a
    assert not ephemeral_a

    # Releasing weight views clears the per-experts cache without global leakage.
    ops.release_weight_views(impl)
    gc.collect()
    assert not cache_single
    assert ref() is None


def test_dynamic_nvfp4_tail_views_reject_materialization_during_capture(monkeypatch):
    views = _impl._WeightViews(
        w13=torch.empty(1),
        down=torch.empty(1),
        w13_sf=torch.empty(1),
        down_sf=torch.empty(1),
        w1_alpha=torch.empty(1),
        w2_alpha=torch.empty(1),
        w1_storage=torch.empty(1),
        w1_scale_storage=torch.empty(1),
        w2_storage=torch.empty(1),
        w2_scale_storage=torch.empty(1),
    )
    spec = SimpleNamespace(is_gated=True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    # 32-aligned widths run swapped FC1 on the joint scale plane and need no tail views.
    _impl._ensure_dynamic_nvfp4_tail_views(
        views, 320, 2560, activation_spec=spec, immutable_scales=True
    )
    assert views.w13_up_sf is None
    assert views.w13_gate_sf is None
    assert views.dynamic_down_fp4 is None
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        _impl._ensure_dynamic_nvfp4_tail_views(
            views, 336, 2560, activation_spec=spec, immutable_scales=True
        )
    # Once materialized eagerly before capture, capture succeeds without work.
    views.w13_up_sf = torch.empty(1)
    views.w13_gate_sf = torch.empty(1)
    views.dynamic_down_fp4 = torch.empty(1)
    views.dynamic_down_sf = torch.empty(1)
    _impl._ensure_dynamic_nvfp4_tail_views(
        views, 336, 2560, activation_spec=spec, immutable_scales=True
    )


def test_prepared_moe_out_reuses_nvfp4_tail_views_under_cuda_graph(monkeypatch):
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    E, K, N, M, top_k = 8, 512, 336, 64, 2
    gen = torch.Generator(device="cpu").manual_seed(20261130)

    w13 = torch.randint(
        0, 256, (E, 2 * N, K // 2), generator=gen, dtype=torch.uint8
    ).to(device)
    s13_plain = torch.ones(
        (E, 2 * N, K // 16), dtype=torch.float8_e4m3fn, device=device
    )
    s13 = swizzle_block_scale(s13_plain).view(torch.uint8)
    w2 = torch.randint(0, 256, (E, K, N // 2), generator=gen, dtype=torch.uint8).to(
        device
    )
    s2_plain = torch.ones((E, K, N // 16), dtype=torch.float8_e4m3fn, device=device)
    s2 = swizzle_block_scale(s2_plain).view(torch.uint8)
    ones = torch.ones(E, dtype=torch.float32, device=device)
    w_scale = torch.full((E,), 0.02, dtype=torch.float32, device=device)

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=E, hidden_size=K, intermediate_size=N
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=w_scale,
            w2_global_scales=w_scale.clone(),
            input_scale=ones.clone(),
            intermediate_scale=ones.clone(),
            immutable_input_scales=True,
        ),
    )

    a = (torch.randn((M, K), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.stack(
        [torch.randperm(E, generator=gen)[:top_k] for _ in range(M)]
    ).to(device=device, dtype=torch.int32)
    topk_weights = torch.softmax(torch.randn((M, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=M, top_k=top_k, input_format="bf16"
        ),
    )
    out_probe = torch.zeros((M, K), dtype=torch.bfloat16, device=device)

    def prep(state):
        sc = [
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        ]
        binding = state.bind(
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out_probe,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(binding))

    PreparationSession(compile_workers=0, autotune=False).prepare(
        (plan.request(name="moe_n336", prepare_call=prep),)
    )
    # Match Ignition's post-finalization view release before compiled warmup.
    experts.release_weight_views()

    scratch = torch.zeros(
        plan.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
    )
    eager_out = torch.zeros((M, K), dtype=torch.bfloat16, device=device)
    captured_out = torch.zeros((M, K), dtype=torch.bfloat16, device=device)

    split_calls = 0
    orig_split = _impl._split_gated_nvfp4_scale_views

    def counted_split(*args, **kwargs):
        nonlocal split_calls
        split_calls += 1
        return orig_split(*args, **kwargs)

    monkeypatch.setattr(_impl, "_split_gated_nvfp4_scale_views", counted_split)

    def invoke(dst):
        ops.prepared_moe_out(
            a,
            topk_weights,
            topk_ids,
            dst,
            scratch,
            [],
            [],
            plan.handle,
            True,
            None,
            None,
            None,
            None,
            None,
            False,
            None,
        )

    # Eager warmup populates experts._impl._weight_views_cache once.
    invoke(eager_out)
    torch.cuda.synchronize()
    assert split_calls == 1
    assert not _impl._WEIGHT_CACHE
    cache = getattr(experts._impl, "_weight_views_cache", None)
    assert cache and len(cache) == 1
    views = next(iter(cache.values()))
    up_ref = weakref.ref(views.w13_up_sf)
    gate_ref = weakref.ref(views.w13_gate_sf)
    del views

    # CUDA graph capture must hit the per-experts cache with zero scale re-splitting.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke(captured_out)
    assert split_calls == 1
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(captured_out).all() and captured_out.abs().max().item() > 0
    torch.testing.assert_close(captured_out, eager_out, rtol=2e-2, atol=2e-2)

    del graph
    experts.release_weight_views()
    gc.collect()
    assert up_ref() is None and gate_ref() is None
