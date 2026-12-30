"""CPU contract, compile-job dedup, and CUDA parity tests for runtime P8 rp2_stride."""

from __future__ import annotations

import json
from dataclasses import replace

import cutlass
import pytest
import torch

from b12x.moe._shared.p8 import p8_native_kernel
from b12x.moe._shared.p8.launch import (
    COMPILE_AXES,
    P8_MAX_DIRECT_TOKENS,
    RUNTIME_AXES,
    P8LaunchConfig,
)
from b12x.moe._shared.p8.options import P8RuntimeOptions
from b12x.moe._shared.p8.plan import (
    P8ProgramSpec,
    arm_key,
    compile_launch_spec,
    launch_spec,
    p8_capacity_scratch_nbytes,
    p8_scratch_layout_for,
    select_arm,
)
from b12x.moe.fused_moe.trellismx_p8 import P8_TUNING, TrellisMxP8Query
from b12x.preparation import DeviceIdentity, ParameterBinding


def _make_spec(*, topk: int = 8, rp2_direct_max_tokens: int = 16) -> P8ProgramSpec:
    return P8ProgramSpec.from_options(
        P8RuntimeOptions(
            compact_scale_storage=True,
            compact_input_storage=True,
            csf_inline_scales=True,
            rp2_direct_max_tokens=rp2_direct_max_tokens,
        ),
        rate_set=("k2", "k3", "k4"),
        alphabet="e2m1",
        experts=384,
        hidden=5120,
        intermediate=1152,
        topk=topk,
    )


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _ = torch.cuda.get_device_capability()
    if major != 12:
        pytest.skip(f"SM12x required; got SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def test_rp2_stride_knob_is_runtime_and_compile_identity_invariant() -> None:
    knobs_by_name = {k.name: k for k in P8_TUNING.knobs}
    assert knobs_by_name["rp2_stride"].binding == ParameterBinding.RUNTIME
    assert "rp2_stride" in RUNTIME_AXES
    assert "rp2_stride" not in COMPILE_AXES

    base_id = P8LaunchConfig(rp2_stride=192).compile_identity()
    for stride in (128, 192, 256, 320, 1536):
        assert P8LaunchConfig(rp2_stride=stride).compile_identity() == base_id
        assert (
            P8LaunchConfig(arm="direct", rp2_stride=stride).compile_identity()
            == P8LaunchConfig(arm="direct", rp2_stride=192).compile_identity()
        )


def test_arm_key_and_compile_launch_spec_deduplicate_while_preserving_scratch() -> None:
    spec = _make_spec(topk=6)
    keys = set()
    compile_specs = set()
    scratch_sizes = []
    for stride in (128, 192, 256, 320):
        cfg = P8LaunchConfig(rp2_stride=stride)
        live = launch_spec(spec, cfg)
        comp = compile_launch_spec(spec, cfg)
        keys.add(arm_key(live, True, True, 1))
        compile_specs.add(comp)
        layout = p8_scratch_layout_for(live, 1)
        scratch_sizes.append(layout.nbytes)
        assert p8_capacity_scratch_nbytes(live, 1) == layout.nbytes

    # Identical arm key (slot 3 == 0) and compile spec across all rp2_stride values.
    assert len(keys) == 1
    assert next(iter(keys))[3] == 0
    assert len(compile_specs) == 1
    # Scratch arena still scales strictly with live rp2_stride.
    assert scratch_sizes == sorted(scratch_sizes)
    assert scratch_sizes[0] < scratch_sizes[-1]

    # Direct-arm compile_launch_spec remains legal for select_arm up to P8_MAX_DIRECT_TOKENS.
    direct_comp_128 = compile_launch_spec(
        spec, P8LaunchConfig(arm="direct", rp2_stride=128)
    )
    direct_comp_256 = compile_launch_spec(
        spec, P8LaunchConfig(arm="direct", rp2_stride=256)
    )
    assert direct_comp_128 == direct_comp_256
    for rows in (1, 16, 24, 32, P8_MAX_DIRECT_TOKENS):
        assert select_arm(direct_comp_128, rows) == (True, True)

    # Non-RP2 modes also canonicalize rp2_stride so CompileJobs deduplicate.
    non_rp2 = replace(spec, alphabet="e4m3", p8_input_rowpack=False)
    assert compile_launch_spec(
        non_rp2, P8LaunchConfig(rp2_stride=128)
    ) == compile_launch_spec(non_rp2, P8LaunchConfig(rp2_stride=192))


def test_direct_rp2_stride_race_halves_unique_compile_specs() -> None:
    dev = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    spec = _make_spec(topk=6, rp2_direct_max_tokens=16)
    query = TrellisMxP8Query(
        backend="trellismx_p8",
        package="test",
        options="test",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=16,
        bits=3,
        rate_set=("k2", "k3", "k4"),
        direct_tokens=16,
        mac_pin=0,
        grouped_tile_pin=0,
        csf_inline_scales=True,
        alphabet="e2m1",
        autotune_effort="default",
    )
    choices = [cfg for _, cfg in P8_TUNING.choices(query, dev)]
    strides = {cfg.rp2_stride for cfg in choices}
    assert strides == {128, 192}

    raw_launch_specs = {launch_spec(spec, cfg) for cfg in choices}
    dedup_compile_specs = {compile_launch_spec(spec, cfg) for cfg in choices}
    # 2 stages x 2 warps x 2 strides = 8 raw specs -> 4 deduplicated compile specs.
    assert len(raw_launch_specs) == 8
    assert len(dedup_compile_specs) == 4


def test_build_arm_emits_stride_invariant_compile_spec_and_runtime_arg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[object, object]] = []

    def fake_compile(_launch, *args, compile_spec=None, **kwargs):
        captured.append((compile_spec, kwargs.get("rp2_stride")))

        def _dummy(*_a, **_k):
            return None

        return _dummy

    monkeypatch.setattr(p8_native_kernel, "b12x_compile", fake_compile)
    monkeypatch.setattr(p8_native_kernel, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(p8_native_kernel, "attach_programs", lambda obj, *_p: obj)
    monkeypatch.setattr(
        p8_native_kernel, "attach_dynamic_cooperative_meta", lambda *_a, **_k: None
    )

    spec = _make_spec(topk=6)
    for stride in (128, 192):
        live = replace(spec, rp2_stride=stride)
        key = arm_key(live, True, True, 1)
        p8_native_kernel._build_arm(live, key)

    assert len(captured) == 2
    spec_128, arg_128 = captured[0]
    spec_192, arg_192 = captured[1]
    assert spec_128.version == p8_native_kernel.P8_NATIVE_COMPILE_VERSION == 52
    assert spec_128.json_key == spec_192.json_key
    payload = json.loads(spec_128.json_key)
    field_map = (
        dict(payload["facts"])
        if isinstance(payload["facts"], list)
        else payload["facts"]
    )
    assert field_map["rp2_input_row_stride"] == 0
    assert isinstance(arg_128, cutlass.Int32)
    assert isinstance(arg_192, cutlass.Int32)
    assert int(arg_128) == 192
    assert int(arg_192) == 192


def test_p8_runtime_rp2_stride_single_cubin_parity_and_cuda_graph_cuda() -> None:
    """One compiled direct RP2 cubin serves rp2_stride in {128, 192, 256} identically,
    including M=32 direct (192 routed rows -> requires stride=256) and CUDAGraph replay.
    """
    dev = _require_sm12x()
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from tests.experimental.b12x.moe.test_sm121_trellismx_p8_defaults import (
        _build_per_expert_csf_sidecar,
    )

    experts, hidden, intermediate, topk = 64, 2048, 512, 6
    rates = ("k2", "p25", "k3", "k4")
    tensors, metadata = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        rates_order=rates,
        alphabet="e2m1",
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
        rp2_direct_max_tokens=16,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )

    # Compile ONCE via canonical compile_launch_spec and install for M=16.
    cfg_192 = P8LaunchConfig(rp2_stride=192)
    progs = compile_p8_programs(
        compile_launch_spec(rt.program_spec, cfg_192),
        16,
        torch.cuda.current_device(),
    )
    rt.install_compiled_programs(progs, 16, cfg_192)
    assert len(rt._compiled) == 1
    direct_key = next(iter(rt._compiled))
    assert direct_key[3] == 0
    compiled_cubin = rt._compiled[direct_key].compiled

    # 1. M=1 and M=16: rp2_stride in {128, 192, 256} reuse the exact single cubin
    #    with strictly smaller 128-stride scratch and produce bitwise-identical output.
    for tokens in (1, 16):
        torch.manual_seed(4100 + tokens)
        x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
        ids = (
            torch.stack(
                [torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)]
            )
            .to(torch.int32)
            .contiguous()
        )
        w = torch.softmax(
            torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
        ).contiguous()

        outputs = {}
        scratch_bytes = {}
        for stride in (128, 192, 256):
            cfg = P8LaunchConfig(rp2_stride=stride)
            (sp,) = rt.scratch_specs(dev, tokens, cfg)
            scratch_bytes[stride] = sp.nbytes
            out = torch.full((tokens, hidden), float("nan"), dtype=x.dtype, device=dev)
            rt(
                x,
                w,
                ids,
                out=out,
                scratch=torch.full((sp.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
                config=cfg,
            )
            torch.cuda.synchronize()
            assert torch.isfinite(out).all(), f"non-finite output at stride={stride}"
            outputs[stride] = out

        if tokens == 1:
            # At M=1 (rows = 6 * 16 = 96 < 129 < 193 < 257), arena bytes grow strictly
            # with rp2_stride; running stride=128 inside its smaller arena proves the
            # cubin honors the runtime stride instead of a baked 192 stride.
            assert scratch_bytes[128] < scratch_bytes[192] < scratch_bytes[256]
        else:
            assert scratch_bytes[128] <= scratch_bytes[192] <= scratch_bytes[256]
        assert len(rt._compiled) == 1
        assert rt._compiled[direct_key].compiled is compiled_cubin
        rms = float(outputs[192].float().pow(2).mean().sqrt().item())
        assert rms > 0.05
        for stride in (128, 256):
            assert torch.equal(
                outputs[stride].view(torch.int16), outputs[192].view(torch.int16)
            ), f"M={tokens} stride={stride} diverged from stride=192"

    # 2. M=32 with arm="direct" (32 * 6 = 192 routed rows -> stride=256 required;
    #    a hardcoded 192 stride would overlap high and residual carriers and corrupt
    #    output). Verify it reuses the EXACT same single cubin and matches auto.
    tokens_32 = 32
    torch.manual_seed(4232)
    x32 = torch.randn(tokens_32, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids32 = (
        torch.stack(
            [torch.randperm(experts, device=dev)[:topk] for _ in range(tokens_32)]
        )
        .to(torch.int32)
        .contiguous()
    )
    w32 = torch.softmax(
        torch.randn(tokens_32, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()

    cfg_direct_256 = P8LaunchConfig(arm="direct", rp2_stride=256)
    cfg_direct_320 = P8LaunchConfig(arm="direct", rp2_stride=320)
    (sp_d256,) = rt.scratch_specs(dev, tokens_32, cfg_direct_256)
    (sp_d320,) = rt.scratch_specs(dev, tokens_32, cfg_direct_320)
    out_d256 = torch.full(
        (tokens_32, hidden), float("nan"), dtype=x32.dtype, device=dev
    )
    out_d320 = torch.full(
        (tokens_32, hidden), float("nan"), dtype=x32.dtype, device=dev
    )
    rt(
        x32,
        w32,
        ids32,
        out=out_d256,
        scratch=torch.full((sp_d256.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=cfg_direct_256,
    )
    rt(
        x32,
        w32,
        ids32,
        out=out_d320,
        scratch=torch.full((sp_d320.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=cfg_direct_320,
    )
    torch.cuda.synchronize()
    assert len(rt._compiled) == 1
    assert rt._compiled[direct_key].compiled is compiled_cubin
    assert torch.isfinite(out_d256).all()
    assert torch.isfinite(out_d320).all()
    assert torch.equal(out_d256.view(torch.int16), out_d320.view(torch.int16)), (
        "M=32 direct stride=256 vs stride=320 diverged"
    )

    # Compare M=32 direct(stride=256, 2-plane RP2) against auto grouped arm (1-plane).
    cfg_auto_32 = P8LaunchConfig(arm="auto", rp2_stride=192)
    rt.install_compiled_programs(
        compile_p8_programs(
            compile_launch_spec(rt.program_spec, cfg_auto_32),
            tokens_32,
            torch.cuda.current_device(),
        ),
        tokens_32,
        cfg_auto_32,
    )
    (sp_auto32,) = rt.scratch_specs(dev, tokens_32, cfg_auto_32)
    out_auto32 = torch.full(
        (tokens_32, hidden), float("nan"), dtype=x32.dtype, device=dev
    )
    rt(
        x32,
        w32,
        ids32,
        out=out_auto32,
        scratch=torch.full((sp_auto32.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=cfg_auto_32,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_auto32).all()
    cos_32 = float(
        torch.nn.functional.cosine_similarity(
            out_d256.float().flatten(), out_auto32.float().flatten(), dim=0
        ).item()
    )
    assert cos_32 >= 0.9985, f"M=32 direct(256) vs auto cosine={cos_32:.6f}"

    # 3. CUDAGraph capture & replay with NaN-poisoned outputs for stride=128 and 256
    #    sharing the identical compiled cubin.
    tokens_cg = 16
    torch.manual_seed(4316)
    x_cg = torch.randn(tokens_cg, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids_cg = (
        torch.stack(
            [torch.randperm(experts, device=dev)[:topk] for _ in range(tokens_cg)]
        )
        .to(torch.int32)
        .contiguous()
    )
    w_cg = torch.softmax(
        torch.randn(tokens_cg, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()

    cg_outputs = {}
    for stride in (128, 256):
        cfg = P8LaunchConfig(rp2_stride=stride)
        (sp,) = rt.scratch_specs(dev, tokens_cg, cfg)
        scr = torch.full((sp.nbytes,), 0x5A, dtype=torch.uint8, device=dev)
        out = torch.empty((tokens_cg, hidden), dtype=x_cg.dtype, device=dev)
        # Warmup before capture
        rt(x_cg, w_cg, ids_cg, out=out, scratch=scr, config=cfg)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            rt(x_cg, w_cg, ids_cg, out=out, scratch=scr, config=cfg)
        out.fill_(float("nan"))
        scr.fill_(0x5A)
        g.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        cg_outputs[stride] = out.clone()

    assert rt._compiled[direct_key].compiled is compiled_cubin
    assert torch.equal(
        cg_outputs[128].view(torch.int16), cg_outputs[256].view(torch.int16)
    )


def test_p8_runtime_rp2_stride_direct_tile_m32_parent_call_parity_cuda() -> None:
    """Non-grouped direct_tile_m=32 (_parent_call path) shares one cubin across rp2_stride."""
    dev = _require_sm12x()
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from tests.experimental.b12x.moe.test_sm121_trellismx_p8_defaults import (
        _build_per_expert_csf_sidecar,
    )

    experts, hidden, intermediate, topk, tokens = 32, 2048, 512, 6, 8
    tensors, metadata = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        rates_order=("k2", "p25", "k3", "k4"),
        alphabet="e4m3",
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=False,
        rp2_direct_max_tokens=16,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )

    cfg_192 = P8LaunchConfig(direct_tile_m=32, rp2_stride=192)
    progs = compile_p8_programs(
        compile_launch_spec(rt.program_spec, cfg_192),
        tokens,
        torch.cuda.current_device(),
    )
    rt.install_compiled_programs(progs, tokens, cfg_192)
    assert len(rt._compiled) == 1
    key = next(iter(rt._compiled))
    assert key[2] == 32 and key[3] == 0
    cubin = rt._compiled[key].compiled

    torch.manual_seed(4408)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids = (
        torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)])
        .to(torch.int32)
        .contiguous()
    )
    w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()

    outs = {}
    for stride in (128, 192, 256):
        cfg = P8LaunchConfig(direct_tile_m=32, rp2_stride=stride)
        (sp,) = rt.scratch_specs(dev, tokens, cfg)
        out = torch.full((tokens, hidden), float("nan"), dtype=x.dtype, device=dev)
        rt(
            x,
            w,
            ids,
            out=out,
            scratch=torch.full((sp.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
            config=cfg,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        outs[stride] = out

    assert len(rt._compiled) == 1
    assert rt._compiled[key].compiled is cubin
    assert torch.equal(outs[128].view(torch.int16), outs[192].view(torch.int16))
    assert torch.equal(outs[256].view(torch.int16), outs[192].view(torch.int16))
