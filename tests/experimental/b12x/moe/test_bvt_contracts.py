"""Pure-CPU contract tests for BVT L2 persistence, clamped_relu2, decode planning, and determinism."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.p8.bvt import runtime as bvt_runtime


def _make_fake_cuda(
    *,
    l2_total: int,
    max_persist: int,
    max_window: int,
    capturing: bool = False,
    stream_busy: bool = False,
    initial_limit: int = 0,
    set_attr_fail: bool = False,
):
    calls: dict[str, list[object]] = {
        "set_limit": [],
        "set_attr": [],
    }
    state = {"limit": int(initial_limit)}

    class _CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_INVALID_VALUE = 1
        CUDA_ERROR_NOT_READY = 600

    class _CUlimit:
        CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 7

    class _CUdevice_attribute:
        CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38
        CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108
        CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109

    class _CUaccessProperty:
        CU_ACCESS_PROPERTY_NORMAL = 0
        CU_ACCESS_PROPERTY_PERSISTING = 1
        CU_ACCESS_PROPERTY_STREAMING = 2

    class _CUstreamAttrID:
        CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
        CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1

    class _CUstreamCaptureStatus:
        CU_STREAM_CAPTURE_STATUS_NONE = 0
        CU_STREAM_CAPTURE_STATUS_ACTIVE = 1

    class _Window:
        base_ptr = 0
        num_bytes = 0
        hitRatio = 0.0
        hitProp = 0
        missProp = 0

    class _CUstreamAttrValue:
        def __init__(self) -> None:
            self.accessPolicyWindow = _Window()

    def cuDeviceGet(ordinal: int):
        return (_CUresult.CUDA_SUCCESS, int(ordinal))

    def cuDeviceGetAttribute(attr: int, _dev: int):
        mapping = {
            _CUdevice_attribute.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: l2_total,
            _CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: max_persist,
            _CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: max_window,
        }
        return (_CUresult.CUDA_SUCCESS, mapping[attr])

    def cuStreamIsCapturing(_stream):
        status = (
            _CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
            if capturing
            else _CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
        )
        return (_CUresult.CUDA_SUCCESS, status)

    def cuStreamQuery(_stream):
        return (
            _CUresult.CUDA_ERROR_NOT_READY if stream_busy else _CUresult.CUDA_SUCCESS,
        )

    def cuCtxGetLimit(_limit_kind: int):
        return (_CUresult.CUDA_SUCCESS, state["limit"])

    def cuCtxSetLimit(limit_kind: int, value: int):
        calls["set_limit"].append((limit_kind, int(value)))
        state["limit"] = int(value)
        return (_CUresult.CUDA_SUCCESS,)

    def cuStreamSetAttribute(_stream, attr_id: int, attr_val):
        win = attr_val.accessPolicyWindow
        calls["set_attr"].append(
            (
                attr_id,
                int(win.base_ptr),
                int(win.num_bytes),
                float(win.hitRatio),
                win.hitProp,
                win.missProp,
            )
        )
        if set_attr_fail:
            return (_CUresult.CUDA_ERROR_INVALID_VALUE,)
        return (_CUresult.CUDA_SUCCESS,)

    fake = SimpleNamespace(
        CUresult=_CUresult,
        CUlimit=_CUlimit,
        CUdevice_attribute=_CUdevice_attribute,
        CUaccessProperty=_CUaccessProperty,
        CUstreamAttrID=_CUstreamAttrID,
        CUstreamCaptureStatus=_CUstreamCaptureStatus,
        CUstreamAttrValue=_CUstreamAttrValue,
        cuDeviceGet=cuDeviceGet,
        cuDeviceGetAttribute=cuDeviceGetAttribute,
        cuStreamIsCapturing=cuStreamIsCapturing,
        cuStreamQuery=cuStreamQuery,
        cuCtxGetLimit=cuCtxGetLimit,
        cuCtxSetLimit=cuCtxSetLimit,
        cuStreamSetAttribute=cuStreamSetAttribute,
    )
    return fake, calls


def test_bvt_l2_persist_skips_compact_gb10_and_pins_resets_gb202(monkeypatch) -> None:
    mib = 1024 * 1024
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bvt_runtime, "_L2_PERSIST_CAPS", {})
    monkeypatch.setattr(bvt_runtime, "_L2_PERSIST_LIMIT_SET", {})

    # 1. GB10 (SM121): 24 MiB total L2, 18 MiB max persisting -> headroom < 32 MiB, must skip.
    fake_gb10, calls_gb10 = _make_fake_cuda(
        l2_total=24 * mib,
        max_persist=18 * mib,
        max_window=128 * mib,
    )
    monkeypatch.setattr(bvt_runtime, "cuda", fake_gb10)
    dev0 = torch.device("cuda", 0)
    assert not bvt_runtime._pin_ws_f32_accum_l2(0x10000, 18 * mib, dev0, object())
    assert not bvt_runtime._pin_ws_f32_accum_l2(0x10000, 1 * mib, dev0, object())
    assert calls_gb10["set_limit"] == []
    assert calls_gb10["set_attr"] == []
    assert bvt_runtime._L2_PERSIST_LIMIT_SET == {}

    # 2. GB202 (SM120): 96 MiB total L2, 64 MiB max persisting, 128 MiB max window.
    bvt_runtime._L2_PERSIST_CAPS.clear()
    bvt_runtime._L2_PERSIST_LIMIT_SET.clear()
    fake_gb202, calls_gb202 = _make_fake_cuda(
        l2_total=96 * mib,
        max_persist=64 * mib,
        max_window=128 * mib,
    )
    monkeypatch.setattr(bvt_runtime, "cuda", fake_gb202)
    stream = object()
    # 40 MiB accum -> 56 MiB headroom >= 32 MiB -> pins full 40 MiB.
    assert bvt_runtime._pin_ws_f32_accum_l2(0x20000, 40 * mib, dev0, stream)
    assert calls_gb202["set_limit"] == [(7, 40 * mib)]
    assert calls_gb202["set_attr"][-1][1:3] == (0x20000, 40 * mib)
    assert bvt_runtime._L2_PERSIST_LIMIT_SET[0] == 40 * mib

    # Async stream-ordered reset clears accessPolicyWindow WITHOUT calling cuCtxSetLimit(0)
    # (which would race async ws_fc2, wipe configure_l2_persistence(), and deadlock gated tuning).
    bvt_runtime._reset_ws_f32_accum_l2(stream, dev0)
    assert calls_gb202["set_attr"][-1][1:3] == (0, 0)
    assert calls_gb202["set_limit"] == [(7, 40 * mib)]
    assert bvt_runtime._L2_PERSIST_LIMIT_SET[0] == 40 * mib

    # Exact 32 MiB headroom boundary (64 MiB on 96 MiB L2) raises limit once when idle.
    assert bvt_runtime._pin_ws_f32_accum_l2(0x30000, 64 * mib, dev0, stream)
    assert calls_gb202["set_limit"] == [(7, 40 * mib), (7, 64 * mib)]
    bvt_runtime._reset_ws_f32_accum_l2(stream, dev0)
    assert bvt_runtime._L2_PERSIST_LIMIT_SET[0] == 64 * mib

    # Exceeding headroom or max_persist is skipped without touching cuCtxSetLimit.
    set_limit_before = len(calls_gb202["set_limit"])
    assert not bvt_runtime._pin_ws_f32_accum_l2(0x40000, 65 * mib, dev0, stream)
    assert len(calls_gb202["set_limit"]) == set_limit_before


def test_bvt_l2_persist_avoids_ctx_limit_deadlock_on_busy_or_capturing_streams(
    monkeypatch,
) -> None:
    mib = 1024 * 1024
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bvt_runtime, "_L2_PERSIST_CAPS", {})
    monkeypatch.setattr(bvt_runtime, "_L2_PERSIST_LIMIT_SET", {})
    dev0 = torch.device("cuda", 0)
    stream = object()

    # Busy/gated stream (e.g. b12x _StreamGate cuStreamWaitValue32) with limit=0 must NEVER
    # call cuCtxSetLimit (which would ABBA-deadlock against the stream gate).
    fake_busy, calls_busy = _make_fake_cuda(
        l2_total=96 * mib,
        max_persist=64 * mib,
        max_window=128 * mib,
        stream_busy=True,
    )
    monkeypatch.setattr(bvt_runtime, "cuda", fake_busy)
    assert not bvt_runtime._pin_ws_f32_accum_l2(0x50000, 28 * mib, dev0, stream)
    assert calls_busy["set_limit"] == []

    # When context limit was ALREADY configured (e.g. at install_compiled_programs or via
    # configure_l2_persistence()), busy/gated streams and CUDA graph capture pin cleanly via
    # async cuStreamSetAttribute with ZERO cuCtxSetLimit calls.
    bvt_runtime._L2_PERSIST_CAPS.clear()
    bvt_runtime._L2_PERSIST_LIMIT_SET.clear()
    fake_pre, calls_pre = _make_fake_cuda(
        l2_total=96 * mib,
        max_persist=64 * mib,
        max_window=128 * mib,
        capturing=True,
        stream_busy=True,
        initial_limit=40 * mib,
    )
    monkeypatch.setattr(bvt_runtime, "cuda", fake_pre)
    assert bvt_runtime._pin_ws_f32_accum_l2(0x50000, 28 * mib, dev0, stream)
    assert calls_pre["set_limit"] == []
    assert calls_pre["set_attr"][-1][1:3] == (0x50000, 28 * mib)
    bvt_runtime._reset_ws_f32_accum_l2(stream, dev0)
    assert calls_pre["set_limit"] == []
    assert calls_pre["set_attr"][-1][1:3] == (0, 0)

    # During CUDA graph capture with limit < req, cuCtxSetLimit must never be called.
    bvt_runtime._L2_PERSIST_CAPS.clear()
    bvt_runtime._L2_PERSIST_LIMIT_SET.clear()
    fake_cap, calls_cap = _make_fake_cuda(
        l2_total=96 * mib,
        max_persist=64 * mib,
        max_window=128 * mib,
        capturing=True,
    )
    monkeypatch.setattr(bvt_runtime, "cuda", fake_cap)
    assert not bvt_runtime._pin_ws_f32_accum_l2(0x50000, 40 * mib, dev0, stream)
    assert calls_cap["set_limit"] == []

    # Failed cuStreamSetAttribute returns False cleanly without breaking context limit.
    bvt_runtime._L2_PERSIST_CAPS.clear()
    bvt_runtime._L2_PERSIST_LIMIT_SET.clear()
    fake_err, calls_err = _make_fake_cuda(
        l2_total=96 * mib,
        max_persist=64 * mib,
        max_window=128 * mib,
        capturing=False,
        set_attr_fail=True,
    )
    monkeypatch.setattr(bvt_runtime, "cuda", fake_err)
    assert not bvt_runtime._pin_ws_f32_accum_l2(0x60000, 40 * mib, dev0, stream)
    assert calls_err["set_limit"] == [(7, 40 * mib)]


def _make_cpu_bvt_runtime(
    *,
    experts: int = 6,
    hidden: int = 512,
    inter: int = 256,
    topk: int = 2,
    activation: str = "silu",
    swiglu_limit: float = 10.0,
    tile_layout: str = "n16k128",
    sign_xor_mode: str = "pair_msb",
    deterministic_prefill: bool = False,
):
    from b12x.moe._shared.p8.bvt.lut import (
        CODEC_CONTRACT_PAIR_E4M3_V1,
        build_canonical_pair8k_u16,
    )
    from b12x.moe._shared.p8.bvt.runtime import BvtNativeTPMoE

    gated = activation != "clamped_relu2"
    w1_rows = 2 * inter if gated else inter
    # Use rate 3 (2.5 bpw -> 640 B / 2048 elems superblock) across all experts.
    rate_id = 3
    sb_bytes = 640
    nb1 = (w1_rows * hidden // 2048) * sb_bytes
    nb2 = (hidden * inter // 2048) * sb_bytes
    w1_offs = [i * nb1 for i in range(experts)]
    w2_offs = [i * nb2 for i in range(experts)]
    tensors = {
        "w1_codes": torch.zeros((experts * nb1,), dtype=torch.uint8),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.full((experts,), rate_id, dtype=torch.uint8),
        "w1_row_scales": torch.ones((experts, w1_rows), dtype=torch.float16) * 0.05,
        "w2_codes": torch.zeros((experts * nb2,), dtype=torch.uint8),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.full((experts,), rate_id, dtype=torch.uint8),
        "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16) * 0.05,
        "codebook_lut_u16": build_canonical_pair8k_u16(),
    }
    meta = {
        "schema": "bvt-pair8k-e4m3-tp2.v1",
        "codec_contract": CODEC_CONTRACT_PAIR_E4M3_V1,
        "activation": activation,
        "gated": "1" if gated else "0",
        "tile_layout": tile_layout,
        "sign_xor_mode": sign_xor_mode,
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = BvtNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=torch.device("cpu"),
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=gated,
        activation=activation,
        swiglu_limit=swiglu_limit,
        tile_layout=tile_layout,
        sign_xor_mode=sign_xor_mode,
        use_pdl=False,
        deterministic_prefill=deterministic_prefill,
    )
    return rt, meta


def test_clamped_relu2_p8_attach_reattach_bind_and_mismatch_validation(
    tmp_path, monkeypatch
) -> None:
    from dataclasses import replace
    import pickle

    from b12x.moe import fused_moe
    from b12x.moe.fused_moe._impl import _validate_trellismx_binding
    from b12x.moe.fused_moe.trellismx_p8 import (
        TrellisMxP8IncompatibleError,
        _P8Scratch,
        _TrellisMxP8State,
        _scratch_specs,
        attach_trellismx_p8_runtime,
        prepare_trellismx_bvt32_experts,
    )
    from b12x.moe._shared.p8.bvt.tuning import BvtLaunchConfig

    cpu = torch.device("cpu")
    rt, meta = _make_cpu_bvt_runtime(
        activation="clamped_relu2",
        swiglu_limit=16.0,
    )
    bundle = prepare_trellismx_bvt32_experts(rt, meta, top_k=2)
    assert bundle.plan.activation.nonlinearity == "clamped_relu2"
    assert bundle.plan.activation.swiglu_limit is None
    assert bundle.plan.activation.relu2_clamp_scale == 16.0

    # Deserializing (yielding an inert P8 descriptor) and invoking attach_trellismx_p8_runtime
    # must evaluate activation clamp validation via relu2_clamp_scale without TypeError: float(None).
    deserialized = pickle.loads(pickle.dumps(bundle))
    rt_bad_lim, _ = _make_cpu_bvt_runtime(
        activation="clamped_relu2",
        swiglu_limit=8.0,
    )
    with pytest.raises(TrellisMxP8IncompatibleError, match="clamp limit"):
        attach_trellismx_p8_runtime(deserialized, rt_bad_lim)

    # Verify attach_trellismx_p8_runtime succeeds end-to-end on a clamped_relu2 bundle
    # with a matching bvt_pair_e4m3_v1 runtime (no TypeError: float(None)).
    import hashlib
    import importlib.util
    import sys

    from b12x.moe.fused_moe.trellismx_p8 import TrellisMxP8Backend
    from tests.experimental.b12x.moe import test_trellismx_p8_attachment as att_mod

    package = tmp_path / "b12x_fake_root"
    p8_dir = package / "moe" / "_shared" / "p8"
    p8_dir.mkdir(parents=True)
    runtime_file = p8_dir / "runtime.py"
    runtime_file.write_text(att_mod._RUNTIME_SOURCE)
    mod_spec = importlib.util.spec_from_file_location(
        "_test_fake_p8_runtime", runtime_file
    )
    assert mod_spec is not None and mod_spec.loader is not None
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["_test_fake_p8_runtime"] = mod
    mod_spec.loader.exec_module(mod)
    monkeypatch.setattr(TrellisMxP8Backend, "root", lambda self: package)
    fake_backend = TrellisMxP8Backend(
        package="b12x",
        files={
            "moe/_shared/p8/runtime.py": hashlib.sha256(
                runtime_file.read_bytes()
            ).hexdigest()
        },
        upstream="test double",
    )
    try:
        t_att, m_att = att_mod._sidecar()
        base_bundle = att_mod._prepare(t_att, m_att)
        clamped_act = replace(
            base_bundle.plan.activation,
            nonlinearity="clamped_relu2",
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            relu2_clamp_scale=16.0,
        )
        clamped_impl_plan = replace(
            base_bundle.plan._impl,
            specs=tuple(
                replace(s, activation="clamped_relu2")
                for s in base_bundle.plan._impl.specs
            ),
        )
        clamped_bundle = replace(
            base_bundle,
            plan=replace(
                base_bundle.plan, activation=clamped_act, _impl=clamped_impl_plan
            ),
            _impl=replace(base_bundle._impl, plan=clamped_impl_plan),
        )
        fake_rt = mod.FakeP8Runtime(
            t_att,
            att_mod._record(clamped_bundle),
            top_k=att_mod._TOP_K,
            codec_contract="bvt_pair_e4m3_v1",
            activation="clamped_relu2",
            swiglu_limit=16.0,
        )
        attached_fake = attach_trellismx_p8_runtime(
            clamped_bundle, fake_rt, backend=fake_backend
        )
    finally:
        sys.modules.pop("_test_fake_p8_runtime", None)
    assert attached_fake.plan.activation.nonlinearity == "clamped_relu2"
    assert attached_fake.plan.activation.swiglu_limit is None
    assert attached_fake.plan.activation.relu2_clamp_scale == 16.0

    # plan_execution + _TrellisMxP8State.bind() produce a valid clamped_relu2 binding.
    plan = fused_moe.plan_execution(
        experts=bundle,
        capacity=fused_moe.ExecutionCapacity(max_tokens=4, top_k=2),
    )
    assert plan.query.activation == "clamped_relu2"
    assert plan.query.clamp_scale == 16.0

    cfg = BvtLaunchConfig(arm="dec_n16")
    specs = _scratch_specs(cpu, rt.program_spec, 4, cfg)
    state = _TrellisMxP8State(
        experts=bundle,
        max_tokens=4,
        config=cfg,
        scratch=_P8Scratch(specs),
    )
    arena = torch.zeros(specs[0].nbytes, dtype=torch.uint8)
    binding = state.bind(
        a=torch.zeros((4, 512), dtype=torch.bfloat16),
        topk_ids=torch.zeros((4, 2), dtype=torch.int32),
        topk_weights=torch.full((4, 2), 0.5, dtype=torch.float32),
        scratch=(arena,),
    )
    assert binding.swiglu_limit is None
    assert binding.relu2_clamp_scale == 16.0

    # Mismatched or missing relu2_clamp_scale or non-None swiglu_limit must fail closed.
    with pytest.raises(ValueError, match="clamped_relu2"):
        _validate_trellismx_binding(replace(binding, relu2_clamp_scale=8.0), top_k=2)
    with pytest.raises(ValueError, match="clamped_relu2"):
        _validate_trellismx_binding(replace(binding, relu2_clamp_scale=None), top_k=2)
    with pytest.raises(ValueError, match="clamped_relu2"):
        _validate_trellismx_binding(replace(binding, swiglu_limit=16.0), top_k=2)


def test_planned_trellismx_bvt32_h128_wires_v9_direct_fp16(monkeypatch) -> None:
    from b12x.decode import (
        DecodeLayerConfig,
        _preparation as decode_prep,
        plan_decode_layer,
    )
    from b12x.preparation import DeviceIdentity

    plan = plan_decode_layer(
        backend="trellismx_p8",
        hidden_size=5120,
        experts=384,
        top_k=6,
        world_size=2,
        rank=0,
        max_tokens=16,
        p8_input_mode="bvt32_h128",
        fp16_route_output=True,
    )
    cfg = DecodeLayerConfig(transport="oneshot", use_pdl=True)
    dev = DeviceIdentity(
        vendor="nvidia",
        product_name="RTX PRO 6000",
        compute_capability=(12, 0),
        sm_count=188,
    )
    jobs = plan._compile_jobs(cfg, dev)
    post_jobs = [j for j in jobs if "compile_trellismx_decode_post_ffn" in j.factory]
    assert len(post_jobs) == 1
    assert dict(post_jobs[0].kwargs)["v9_direct_fp16"] is True
    assert dict(post_jobs[0].kwargs)["fp16_route_output"] is True

    # Non-bvt32_h128 modes keep v9_direct_fp16=False.
    plan_1p = plan_decode_layer(
        backend="trellismx_p8",
        hidden_size=5120,
        experts=384,
        top_k=6,
        world_size=2,
        rank=0,
        max_tokens=16,
        p8_input_mode="1plane",
        fp16_route_output=True,
    )
    post_jobs_1p = [
        j
        for j in plan_1p._compile_jobs(cfg, dev)
        if "compile_trellismx_decode_post_ffn" in j.factory
    ]
    assert len(post_jobs_1p) == 1
    assert dict(post_jobs_1p[0].kwargs)["v9_direct_fp16"] is False

    # p8_input_mode="bvt32_h128" with fp16_route_output=False must fail closed.
    with pytest.raises(ValueError, match="fp16_route_output=True"):
        plan_decode_layer(
            backend="trellismx_p8",
            hidden_size=5120,
            experts=384,
            top_k=6,
            world_size=2,
            rank=0,
            max_tokens=16,
            p8_input_mode="bvt32_h128",
            fp16_route_output=False,
        )

    # Verify _materialize also forwards v9_direct_fp16=True to compile_trellismx_decode_post_ffn.
    seen_post: dict[str, object] = {}
    from contextlib import nullcontext

    monkeypatch.setattr(decode_prep, "cuda_device_context", lambda _ord: nullcontext())
    monkeypatch.setattr(decode_prep, "load_programs", lambda _p: None)
    monkeypatch.setattr(
        decode_prep,
        "compile_trellismx_decode_pre_ffn",
        lambda _ord, **kw: SimpleNamespace(**kw),
    )

    def _fake_post(_ord, **kw):
        seen_post.update(kw)
        return SimpleNamespace(**kw)

    monkeypatch.setattr(decode_prep, "compile_trellismx_decode_post_ffn", _fake_post)
    sel = SimpleNamespace(config=cfg)
    state = plan._materialize(sel, SimpleNamespace(ordinal=0))
    assert seen_post["v9_direct_fp16"] is True
    assert state.post_runner.v9_direct_fp16 is True


def test_bvt_plan_p8_execution_propagates_routing_deterministic_output() -> None:
    from b12x.moe import fused_moe
    from b12x.moe._shared.p8.bvt.tuning import BVT_TUNING, BvtLaunchConfig
    from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_bvt32_experts
    from b12x.preparation import DeviceIdentity

    rt, meta = _make_cpu_bvt_runtime(
        activation="silu",
        swiglu_limit=10.0,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        deterministic_prefill=False,
    )
    bundle = prepare_trellismx_bvt32_experts(rt, meta, top_k=2)
    sm120 = DeviceIdentity(
        vendor="nvidia",
        product_name="RTX PRO 6000",
        compute_capability=(12, 0),
        sm_count=188,
    )

    # Without deterministic_output=True, prefill can race ws_f32 and defaults to ws_f32 on SM120.
    plan_default = fused_moe.plan_execution(
        experts=bundle,
        capacity=fused_moe.ExecutionCapacity(max_tokens=2048, top_k=2),
        routing=fused_moe.RoutingSpec(deterministic_output=False),
    )
    assert plan_default.query.deterministic_prefill is False
    assert BVT_TUNING.default_config(plan_default.query, sm120).arm == "ws_f32"

    # With routing.deterministic_output=True, ws_f32 is disallowed and ws_fp16 is chosen.
    plan_det = fused_moe.plan_execution(
        experts=bundle,
        capacity=fused_moe.ExecutionCapacity(max_tokens=2048, top_k=2),
        routing=fused_moe.RoutingSpec(deterministic_output=True),
    )
    assert plan_det.query.deterministic_prefill is True
    det_arms = {cfg.arm for _, cfg in BVT_TUNING.choices(plan_det.query, sm120)}
    assert "ws_f32" not in det_arms
    assert "ws_fp16" in det_arms
    assert BVT_TUNING.default_config(plan_det.query, sm120).arm == "ws_fp16"
    plan_det_4k = fused_moe.plan_execution(
        experts=bundle,
        capacity=fused_moe.ExecutionCapacity(max_tokens=4096, top_k=2),
        routing=fused_moe.RoutingSpec(deterministic_output=True),
    )
    assert {cfg.arm for _, cfg in BVT_TUNING.choices(plan_det_4k.query, sm120)} == {
        "ws_fp16"
    }

    with pytest.raises(ValueError, match="ws_f32"):
        BVT_TUNING.validate_config(plan_det.query, BvtLaunchConfig(arm="ws_f32"), sm120)

    with pytest.raises(ValueError, match="deterministic_output"):
        fused_moe.plan_execution(
            experts=bundle,
            capacity=fused_moe.ExecutionCapacity(max_tokens=2048, top_k=2),
            routing=fused_moe.RoutingSpec(deterministic_output=True),
            override=BvtLaunchConfig(arm="auto"),
        )


@pytest.mark.parametrize("tile_layout", ["hyb_4x32", "hyb_n32k64"])
def test_bvt_run_chunk_refuses_dec_n8_on_hybrid_layouts(
    monkeypatch, tile_layout: str
) -> None:
    from contextlib import nullcontext

    from b12x.moe._shared.p8.bvt.runtime import BvtCompiledPrograms
    from b12x.moe._shared.p8.bvt.tuning import BvtLaunchConfig

    rt, _ = _make_cpu_bvt_runtime(
        tile_layout=tile_layout,
        sign_xor_mode="hash_msb_d2",
    )
    noop = lambda *a, **kw: None
    fake_progs = BvtCompiledPrograms(
        **{
            fname: (None if fname == "dec_w1_n8" else noop)
            for fname in BvtCompiledPrograms.__dataclass_fields__
        }
    )
    monkeypatch.setattr(rt, "_require_programs", lambda *a, **kw: fake_progs)
    monkeypatch.setattr(bvt_runtime, "current_cuda_stream", lambda: object())
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())

    x = torch.zeros((2, 512), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    wts = torch.full((2, 2), 0.5, dtype=torch.float32)
    scratch = torch.zeros(
        (rt.scratch_specs(rt.device, 2)[0].nbytes,), dtype=torch.uint8
    )
    out = torch.empty((2, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="dec_n8"):
        rt._run_chunk(
            x,
            ids,
            wts,
            out,
            scratch=scratch,
            prepacked_input=False,
            per_route_out=False,
            config=BvtLaunchConfig(arm="dec_n8"),
        )


def test_bvt_ws_f32_omits_unused_route_output_scratch() -> None:
    from b12x.moe._shared.p8.bvt.runtime import (
        BvtProgramSpec,
        _bvt_scratch_layout,
        bvt_capacity_scratch_nbytes,
    )
    from b12x.moe._shared.p8.bvt.tuning import (
        BVT_BACKEND,
        BVT_TUNING,
        BvtLaunchConfig,
        BvtQuery,
        bvt_launch_spec,
    )
    from b12x.preparation import DeviceIdentity

    # Large-(H*topk) geometry: E=896, H=6144, I=256, top_k=12.
    # Explicit arm="ws_f32" never writes route_output, so scratch stays <= 75 MiB
    # at M=1024/2048 instead of reserving an unused 144 MiB FP16 route buffer.
    offs_ws, req_ws = _bvt_scratch_layout(
        896, 6144, 256, 12, 2048, regime1_max_m=1024, arm="ws_f32"
    )
    assert offs_ws["route_output"][1] == 0
    assert offs_ws["d_accum_f32"][1] == 2048 * 6144 * 4
    assert req_ws < 80 * 1024 * 1024

    spec_base = BvtProgramSpec(
        experts=896,
        hidden=6144,
        intermediate=256,
        topk=12,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        activation="silu",
    )
    spec_ws = bvt_launch_spec(spec_base, BvtLaunchConfig(arm="ws_f32"))
    assert bvt_capacity_scratch_nbytes(spec_ws, 1024) < 40 * 1024 * 1024
    assert bvt_capacity_scratch_nbytes(spec_ws, 2048) < 80 * 1024 * 1024

    # Default arm="auto" preserves legacy route_output sizing for remainder chunks.
    offs_auto, _ = _bvt_scratch_layout(
        896, 6144, 256, 12, 2048, regime1_max_m=1024, arm="auto"
    )
    assert offs_auto["route_output"][1] == 1024 * 12 * 6144 * 2

    sm120 = DeviceIdentity(
        vendor="nvidia",
        product_name="RTX PRO 6000",
        compute_capability=(12, 0),
        sm_count=188,
    )
    q_large_1024 = BvtQuery(
        backend=BVT_BACKEND,
        package="bvt_pair8k",
        options="",
        num_experts=896,
        hidden_size=6144,
        intermediate_size=256,
        top_k=12,
        num_tokens=1024,
        tile_layout="hyb_n32k64",
        activation="silu",
    )
    assert BVT_TUNING.default_config(q_large_1024, sm120).arm == "ws_f32"

    # DS-4.1 (H=5120, top_k=8 -> 80 MiB <= 96 MiB L2) keeps m16_4w default at M=1024.
    q_ds41_1024 = BvtQuery(
        backend=BVT_BACKEND,
        package="bvt_pair8k",
        options="",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1024,
        top_k=8,
        num_tokens=1024,
        tile_layout="hyb_n32k64",
        activation="clamped_relu2",
    )
    assert BVT_TUNING.default_config(q_ds41_1024, sm120).arm == "m16_4w"


def test_bvt_default_rate_sbits_packed_matches_ops() -> None:
    from b12x.moe._shared.p8.bvt.ops import N32K64_DEFAULT_SBITS_PACKED
    from b12x.moe._shared.p8.bvt.runtime import BvtProgramSpec
    from b12x.moe._shared.p8.bvt.tuning import (
        BVT_BACKEND,
        BvtQuery,
        _N32K64_DEFAULT_SBITS_PACKED,
    )

    assert _N32K64_DEFAULT_SBITS_PACKED == N32K64_DEFAULT_SBITS_PACKED == 0x89ABBB
    spec = BvtProgramSpec(experts=384, hidden=5120, intermediate=1152, topk=6)
    q = BvtQuery(
        backend=BVT_BACKEND,
        package="b12x.bvt",
        options="default",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=16,
    )
    assert q.rate_s_bits_packed == spec.rate_s_bits_packed == 0x89ABBB


def test_non_bvt_pair_attach_rejects_unclamped_zero_swiglu_limit(
    tmp_path, monkeypatch
) -> None:
    from dataclasses import replace
    import hashlib
    import importlib.util
    import sys

    from b12x.moe.fused_moe.trellismx_p8 import (
        TrellisMxP8Backend,
        TrellisMxP8IncompatibleError,
        attach_trellismx_p8_runtime,
    )
    from tests.experimental.b12x.moe import test_trellismx_p8_attachment as att_mod

    package = tmp_path / "b12x_fake_root_zero"
    p8_dir = package / "moe" / "_shared" / "p8"
    p8_dir.mkdir(parents=True)
    runtime_file = p8_dir / "runtime.py"
    runtime_file.write_text(att_mod._RUNTIME_SOURCE)
    mod_spec = importlib.util.spec_from_file_location(
        "_test_fake_p8_runtime", runtime_file
    )
    assert mod_spec is not None and mod_spec.loader is not None
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["_test_fake_p8_runtime"] = mod
    mod_spec.loader.exec_module(mod)
    monkeypatch.setattr(TrellisMxP8Backend, "root", lambda self: package)
    fake_backend = TrellisMxP8Backend(
        package="b12x",
        files={
            "moe/_shared/p8/runtime.py": hashlib.sha256(
                runtime_file.read_bytes()
            ).hexdigest()
        },
        upstream="test double",
    )
    try:
        t_att, m_att = att_mod._sidecar()
        base_bundle = att_mod._prepare(t_att, m_att)
        zero_act = replace(base_bundle.plan.activation, swiglu_limit=0.0)
        zero_bundle = replace(
            base_bundle, plan=replace(base_bundle.plan, activation=zero_act)
        )
        legacy_rt = mod.FakeP8Runtime(
            t_att,
            att_mod._record(zero_bundle),
            top_k=att_mod._TOP_K,
            swiglu_limit=0.0,
        )
        with pytest.raises(TrellisMxP8IncompatibleError, match="silu-cap10"):
            attach_trellismx_p8_runtime(zero_bundle, legacy_rt, backend=fake_backend)

        # bvt_pair_e4m3_v1 continues to allow unclamped swiglu_limit=0.0.
        bvt_rt = mod.FakeP8Runtime(
            t_att,
            att_mod._record(zero_bundle),
            top_k=att_mod._TOP_K,
            codec_contract="bvt_pair_e4m3_v1",
            activation="silu",
            swiglu_limit=0.0,
        )
        attached = attach_trellismx_p8_runtime(
            zero_bundle, bvt_rt, backend=fake_backend
        )
        assert attached.plan.activation.swiglu_limit == 0.0
    finally:
        sys.modules.pop("_test_fake_p8_runtime", None)


def test_w4a8_mx_trellis_alignment_scopes_mod64_to_trellismx_only() -> None:
    from b12x.moe._shared.execution import make_moe_spec, plan_moe_weight_preparation

    # trellismx allows intermediate_size % 64 == 0 (e.g. TP=4 tail-64 I_local=576)
    # and still rejects non-multiple-of-64 widths.
    tmx_spec = make_moe_spec(
        quant_mode="w4a8_mx",
        source_format="trellismx",
        activation="silu",
        io_dtype="bfloat16",
        w13_layout="w13",
    )
    plan_tmx = plan_moe_weight_preparation(
        tmx_spec,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=576,
        trellis_codebook="procedural_npk",
    )
    assert plan_tmx is not None
    with pytest.raises(ValueError, match="intermediate_size % 64 == 0"):
        plan_moe_weight_preparation(
            tmx_spec,
            num_experts=384,
            hidden_size=5120,
            intermediate_size=544,
            trellis_codebook="procedural_npk",
        )

    # exl3 remains fail-closed at intermediate_size % 128 == 0 (passes at 512, fails at 576).
    exl3_spec = make_moe_spec(
        quant_mode="w4a8_mx",
        source_format="exl3",
        activation="silu",
        io_dtype="bfloat16",
        w13_layout="w13",
    )
    assert (
        plan_moe_weight_preparation(
            exl3_spec,
            num_experts=32,
            hidden_size=5120,
            intermediate_size=512,
            trellis_codebook="lut_e4m3",
        )
        is not None
    )
    with pytest.raises(ValueError, match="intermediate_size % 128 == 0"):
        plan_moe_weight_preparation(
            exl3_spec,
            num_experts=32,
            hidden_size=5120,
            intermediate_size=576,
            trellis_codebook="lut_e4m3",
        )


def test_bvt_decode_layer_run_validates_tensors_and_live_bpsm_capture(
    monkeypatch,
) -> None:
    from contextlib import nullcontext
    import inspect

    from b12x.decode import _bvt_layer as bvt_dec
    from b12x.decode._mhc_norm import (
        EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
        EPILOGUE_FUSED_NEXT_PRE_ATTN,
    )

    # Dead constructor attributes must no longer exist on BvtDecodeLayerKernel.
    sig = inspect.signature(bvt_dec.BvtDecodeLayerKernel.__init__)
    assert "device_slot_selection" not in sig.parameters
    assert "slot_bias" not in sig.parameters

    def _make_runner(**kernel_kwargs):
        kernel = bvt_dec.BvtDecodeLayerKernel(
            hidden_size=5120,
            inter_local=1152,
            experts=384,
            top_k=6,
            local_groups=4,
            rank_dim=1024,
            group_width=4096,
            world_size=1,
            rank=0,
            max_tokens=16,
            **kernel_kwargs,
        )
        bundle = bvt_dec._CompiledBvtDecodeBundle(
            compiled=SimpleNamespace(),
            kernel=kernel,
            layout=kernel.scratch_layout(),
            measured_bpsm=None,
        )
        monkeypatch.setattr(
            bvt_dec, "_compile_bvt_decode_cubin", lambda *a, **kw: bundle
        )
        monkeypatch.setattr(bvt_dec, "attach_programs", lambda fn, *_p: fn)
        runner = bvt_dec.compile_bvt_decode_layer.__wrapped__(
            0,
            hidden_size=5120,
            inter_local=1152,
            experts=384,
            top_k=6,
            local_groups=4,
            rank_dim=1024,
            group_width=4096,
            world_size=1,
            rank=0,
            max_tokens=16,
            **kernel_kwargs,
        )
        return runner, bundle

    t_dummy = torch.zeros((4,), dtype=torch.uint8)
    resid = torch.zeros((2, 4, 5120), dtype=torch.bfloat16)
    lut_ok = torch.zeros((4096,), dtype=torch.uint16)

    def _aligned_scratch(nbytes: int) -> torch.Tensor:
        raw = torch.zeros((nbytes + 256,), dtype=torch.uint8)
        off = (-raw.data_ptr()) % 256
        return raw[off : off + nbytes]

    def _full_kwargs(layout):
        return {
            "attn_out": t_dummy,
            "resid_in": resid,
            "resid_out": resid,
            "w1_codes": t_dummy,
            "w1_offsets": t_dummy,
            "w1_rates": t_dummy,
            "w1_scales": t_dummy,
            "w2_codes": t_dummy,
            "w2_offsets": t_dummy,
            "w2_rates": t_dummy,
            "w2_scales": t_dummy,
            "lut_u16": lut_ok,
            "router_w": t_dummy,
            "scratch": _aligned_scratch(layout.total_bytes),
            "positions": t_dummy,
            "cos_sin": t_dummy,
            "wo_a_w": t_dummy,
            "wo_a_s": t_dummy,
            "wo_b_w": t_dummy,
            "wo_b_s": t_dummy,
            "attn_fn": t_dummy,
            "attn_scale": t_dummy,
            "attn_bias": t_dummy,
            "ffn_norm_w": t_dummy,
            "ffn_fn": t_dummy,
            "ffn_scale": t_dummy,
            "ffn_bias": t_dummy,
            "next_norm_w": t_dummy,
            "correction_bias": t_dummy,
            "next_y_norm": t_dummy,
            "next_y_fp8": t_dummy,
            "next_y_sf_rows": t_dummy,
            "next_y_sf_mma": t_dummy,
        }

    # 1. Missing required feature-gated tensors fail closed instead of aliasing live scratch.
    runner, bundle = _make_runner(
        shared_inter=256,
        has_image_bias=True,
        has_valid_tokens=True,
        has_token_scale=True,
        write_stream_mean=True,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        emit_next_mxfp8=True,
    )
    kw = _full_kwargs(bundle.layout)
    with pytest.raises(
        ValueError,
        match="token_scale.*image_bias.*image_mask.*num_valid_tokens.*sh_gu_w.*stream_mean",
    ):
        runner(**kw)

    # Also check head_hidden and non-fn branches.
    runner_head, bundle_head = _make_runner(
        has_attn_fn=False,
        run_ffn_fn=False,
        epilogue_mode=EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
        emit_next_mxfp8=False,
    )
    kw_head = _full_kwargs(bundle_head.layout)
    with pytest.raises(
        ValueError,
        match="attn_post_in.*ffn_post_in.*head_hidden",
    ):
        runner_head(**kw_head)

    # 2. Undersized lut_u16 fails closed.
    runner_base, bundle_base = _make_runner()
    kw_lut = _full_kwargs(bundle_base.layout)
    kw_lut["lut_u16"] = torch.zeros((2048,), dtype=torch.uint16)
    with pytest.raises(ValueError, match="lut_u16 too small"):
        runner_base(**kw_lut)

    # 3. Live _refresh_measured_bpsm() updates bundle.measured_bpsm and is observed by run().
    launched_args: list[tuple] = []
    query_calls: list[dict[str, object]] = []
    query_return = {"value": 3}

    def _fake_query(_compiled, **qkw):
        query_calls.append(qkw)
        return query_return["value"]

    monkeypatch.setattr(bvt_dec, "query_persistent_blocks_per_sm", _fake_query)
    monkeypatch.setattr(bvt_dec, "get_active_sm_count", lambda *_a, **_kw: 188)
    monkeypatch.setattr(bvt_dec, "require_min_compute_sms", lambda *_a, **_kw: None)
    monkeypatch.setattr(bvt_dec, "cuda_device_context", lambda _d: nullcontext())
    monkeypatch.setattr(
        bvt_dec, "cuda_stream_from_int_or_current", lambda s, _d: s or 0
    )
    monkeypatch.setattr(
        bvt_dec, "run_compiled", lambda _c, args: launched_args.append(args)
    )
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: 0)

    assert runner_base._refresh_measured_bpsm() == 3
    assert bundle_base.measured_bpsm == 3
    assert runner_base.measured_blocks_per_sm == 3
    query_calls.clear()
    runner_base(**_full_kwargs(bundle_base.layout))
    # run() must observe the refreshed bundle.measured_bpsm without re-querying!
    assert query_calls == []
    assert int(launched_args[-1][-2]) == 188 * min(
        bundle_base.kernel.target_ctas_per_sm, 3
    )

    # 4. measured_bpsm == 0 refuses persistent launch.
    bundle_base.measured_bpsm = 0
    with pytest.raises(RuntimeError, match="0 active blocks/SM"):
        runner_base(**_full_kwargs(bundle_base.layout))

    # 5. Unmeasured occupancy with an explicit capturing raw-int stream must refuse
    #    with allow_load=False (never triggering cuLibraryLoad inside capture).
    bundle_base.measured_bpsm = None
    query_return["value"] = None
    query_calls.clear()
    fake_cap_cuda = SimpleNamespace(
        CUresult=SimpleNamespace(CUDA_SUCCESS=0),
        CUstreamCaptureStatus=SimpleNamespace(
            CU_STREAM_CAPTURE_STATUS_NONE=0,
            CU_STREAM_CAPTURE_STATUS_ACTIVE=1,
        ),
        CUstream=lambda s: int(s),
        cuStreamIsCapturing=lambda _s: (0, 1),
    )
    monkeypatch.setattr(bvt_dec, "cuda", fake_cap_cuda)
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        runner_base(**_full_kwargs(bundle_base.layout), stream=0x1234)
    assert len(query_calls) == 1
    assert query_calls[0]["allow_load"] is False
    assert query_calls[0]["stream"] == 0x1234


def test_gated_relu2_is_bvt_scoped_and_non_bvt_moe_fails_closed() -> None:
    """Non-BVT MoE paths must reject 'gated_relu2' fail-closed instead of silently running SiLU."""
    from b12x.moe import fused_moe
    from b12x.moe._shared.kernels.activations import (
        GATED_MOE_ACTIVATIONS,
        SUPPORTED_MOE_ACTIVATIONS,
        is_gated_moe_activation,
        moe_activation_w1_rows,
        normalize_moe_activation,
    )
    from b12x.moe._shared.kernels.w4a16.host import (
        validate_activation as w4a16_validate_activation,
    )
    from b12x.moe._shared.p8.bvt.lut import GATED_RELU2, SUPPORTED_ACTIVATIONS
    from b12x.moe.fused_moe._impl import plan_b12x_fp4_moe_weights
    from b12x.moe.fused_moe.trellismx_p8 import (
        prepare_trellismx_bvt32_experts,
        trellismx_p8_attachment,
    )

    assert GATED_RELU2 == "gated_relu2"
    assert GATED_RELU2 in SUPPORTED_ACTIVATIONS
    assert GATED_RELU2 not in SUPPORTED_MOE_ACTIVATIONS
    assert GATED_RELU2 not in GATED_MOE_ACTIVATIONS

    with pytest.raises(ValueError, match="unsupported activation"):
        normalize_moe_activation(GATED_RELU2)
    with pytest.raises(ValueError, match="unsupported activation"):
        is_gated_moe_activation(GATED_RELU2)
    with pytest.raises(ValueError, match="unsupported activation"):
        moe_activation_w1_rows(GATED_RELU2, 128)
    with pytest.raises(ValueError, match="unsupported activation"):
        w4a16_validate_activation(GATED_RELU2)

    for quant_mode, source_format in (
        ("nvfp4", "modelopt_nvfp4"),
        ("w4a8_nvfp4", "modelopt_nvfp4"),
        ("w4a16", "fp4_e8m0_k32"),
        ("w4a8_mx", "fp4_e8m0_k32"),
    ):
        with pytest.raises(ValueError, match="unsupported activation"):
            plan_b12x_fp4_moe_weights(
                quant_modes=(quant_mode,),
                source_format=source_format,
                activation=GATED_RELU2,
                params_dtype=torch.bfloat16,
                num_experts=8,
                hidden_size=512,
                intermediate_size=256,
            )

    # BVT path accepts gated_relu2 cleanly on CPU.
    rt, meta = _make_cpu_bvt_runtime(
        experts=8,
        hidden=512,
        inter=256,
        topk=2,
        activation=GATED_RELU2,
        swiglu_limit=16.0,
    )
    bundle = prepare_trellismx_bvt32_experts(rt, meta, top_k=2)
    att = trellismx_p8_attachment(bundle)
    assert att is not None
    assert att.contract.activation == GATED_RELU2
    assert att.contract.swiglu_limit == 16.0
    plan = fused_moe.plan_execution(
        experts=bundle,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=4, top_k=2, route_num_experts=0, warmup_token_counts=()
        ),
    )
    assert plan is not None


def test_decode_layer_query_validates_bvt_fields_and_p8_input_mode() -> None:
    """TUNING.validate_query must fail closed on invalid BVT fields and non-trellismx p8_input_mode."""
    from b12x.decode._tuning import DecodeLayerQuery, TUNING

    # Valid baseline queries pass (including dual-plane per-matrix sign_xor_mode).
    for backend in ("bvt", "bvt_ffn"):
        TUNING.validate_query(
            DecodeLayerQuery(
                backend=backend,
                hidden_size=5120,
                inter_local=1152,
                experts=384,
                top_k=6,
                world_size=2,
                rank=0,
                max_tokens=16,
            )
        )
        TUNING.validate_query(
            DecodeLayerQuery(
                backend=backend,
                hidden_size=5120,
                inter_local=1152,
                experts=384,
                top_k=6,
                world_size=2,
                rank=0,
                max_tokens=16,
                w1_sign_xor_mode="hash_msb_d2",
                w2_sign_xor_mode="pair_msb_swap",
                allow_dual2_w2=True,
                allow_dual2_hi_w2=True,
            )
        )

    # Invalid BVT-specific fields fail at plan time.
    for match, overrides in (
        ("tile_layout", {"tile_layout": "n16k128"}),
        ("sign_xor_mode", {"sign_xor_mode": "pair_msb"}),
        ("w1_sign_xor_mode", {"w1_sign_xor_mode": "pair_msb"}),
        ("w2_sign_xor_mode", {"w2_sign_xor_mode": "pair_msb"}),
        ("allow_dual2_w1", {"allow_dual2_w1": True, "w1_sign_xor_mode": "hash_msb_d2"}),
        ("allow_dual2_w2", {"allow_dual2_w2": True, "w2_sign_xor_mode": "hash_msb_d2"}),
        ("lut_entries", {"lut_entries": 2048}),
        ("rate_k_step", {"rate_k_step": (3, 4, 5, 6, 7, 9)}),
        ("rate_s_bits", {"rate_s_bits": (11, 11, 11, 10, 9)}),
        ("rate_s_bits", {"rate_s_bits": (0, 11, 11, 10, 9, 8)}),
        ("max L=18", {"rate_s_bits": (11, 11, 11, 10, 9, 11)}),
    ):
        for backend in ("bvt", "bvt_ffn"):
            with pytest.raises(ValueError, match=match):
                TUNING.validate_query(
                    DecodeLayerQuery(
                        backend=backend,
                        hidden_size=5120,
                        inter_local=1152,
                        experts=384,
                        top_k=6,
                        world_size=2,
                        rank=0,
                        max_tokens=16,
                        **overrides,
                    )
                )

    # Non-trellismx_p8 backends must reject p8_input_mode != "1plane".
    for backend in ("bvt", "bvt_ffn", "w4a8", "w4a8_ffn"):
        for mode in ("bvt32_h128", "rp2"):
            with pytest.raises(ValueError, match="p8_input_mode"):
                TUNING.validate_query(
                    DecodeLayerQuery(
                        backend=backend,
                        hidden_size=5120,
                        inter_local=1152,
                        experts=384,
                        top_k=6,
                        world_size=2,
                        rank=0,
                        max_tokens=16,
                        p8_input_mode=mode,
                        rp2_stride=16,
                        fp16_route_output=True,
                    )
                )
