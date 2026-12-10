"""Compact W4A8 backend and inline-scale choices are raced, not pruned."""

from dataclasses import replace

import pytest

from b12x.moe.fused_moe._tuning import TUNING
from b12x.preparation import DeviceIdentity, FrozenMapping
from tests.experimental.b12x.preparation.test_precision_choices import _nvfp4_query

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
RTX = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")


def _query(tokens, effort="default", **changes):
    arguments = dict(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=384,
        route_num_experts=384,
        hidden_size=5120,
        intermediate_size=576,
        top_k=6,
        num_tokens=tokens,
        routed_rows=tokens * 6,
        csf_inline_scales=True,
        shared_input_scales=False,
        swiglu_limit=10.0,
        autotune_effort=effort,
        controls=FrozenMapping(),
    )
    arguments.update(changes)
    return replace(_nvfp4_query(), **arguments)


def _choices(device, tokens, effort="default"):
    """The production candidate set: every entry has been materialized."""
    plan = TUNING.eligible_plan(_query(tokens, effort), device)
    return {(config.backend, config.csf_inline_scales) for _, config in plan.candidates}


@pytest.mark.parametrize("device", [GB10, RTX])
@pytest.mark.parametrize("effort", ["default", "audit"])
@pytest.mark.parametrize("tokens", [4, 8, 16, 64, 1024, 2048, 4096])
def test_inline_and_expansion_are_both_candidates(device, effort, tokens):
    plan = TUNING.eligible_plan(_query(tokens, effort), device)
    configs = [config for _, config in plan.candidates]
    if device == RTX and tokens >= 3072:
        # Wide-M SM120 W4A8 prefill uses asymmetric Phase-2 inline CSF
        # (csf_inline_scales=False, csf_inline_phase2=True) to keep Phase-1 at reg=232.
        assert any(cfg.csf_inline_phase2 for cfg in configs)
        assert all(not cfg.csf_inline_scales for cfg in configs)
    else:
        assert any(cfg.csf_inline_scales for cfg in configs)
        assert any(not cfg.csf_inline_scales for cfg in configs)


@pytest.mark.parametrize("tokens", [4, 8, 16, 64, 1024])
def test_micro_and_dynamic_race_through_1024_tokens(tokens):
    assert {"micro", "dynamic"} <= {backend for backend, _ in _choices(GB10, tokens)}


@pytest.mark.parametrize("device", [GB10, RTX])
@pytest.mark.parametrize("effort", ["default", "audit"])
@pytest.mark.parametrize("tokens", [2048, 4096])
def test_capped_micro_survives_past_the_uncapped_grid_limit(device, effort, tokens):
    # Direct compact FC2 uses grid.z = tokens * ceil(hidden / 128). Only the
    # uncapped assignment exceeds CUDA's 65535 limit here; a cluster cap
    # grid-strides the launch and keeps micro legal.
    configs = [
        config
        for _, config in TUNING.eligible_plan(_query(tokens, effort), device).candidates
    ]
    micro = [config for config in configs if config.backend == "micro"]
    assert micro
    assert all(config.max_active_clusters is not None for config in micro)


def test_off_effort_keeps_expansion():
    # `effort=off` runs no race; high-density prefill stays expansion.
    config = TUNING.configure(_query(2048, "off"), device=GB10, search=False).default
    assert not config.csf_inline_scales


def test_gb10_launch_ladder_includes_quarter_sm_clusters():
    configs = [
        config
        for _, config in TUNING.eligible_plan(_query(16), GB10).candidates
        if config.backend == "micro"
    ]
    assert 12 in {config.max_active_clusters for config in configs}


@pytest.mark.parametrize("tokens", [3072, 4096, 6144])
@pytest.mark.parametrize("prequant", [False, True])
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_sm120_prefill_lockouts_preserve_default_and_candidates(
    tokens, prequant, effort
):
    """SM120 wide-M prefill lockouts never exclude default_config or empty the space."""
    q = _query(
        tokens,
        effort=effort,
        prequantized_input=prequant,
        weight_layouts=("qmma_repacked",),
    )
    for dev in (RTX, GB10):
        default_cfg = TUNING.default_config(q, dev)
        plan = TUNING.eligible_plan(q, dev)
        assert plan.candidates, (
            f"empty candidate space for tokens={tokens}, prequant={prequant}, dev={dev}"
        )
        configured = TUNING.configure(q, device=dev, search=False)
        assert configured.default == default_cfg
    if prequant and tokens >= 4096:
        rtx_default = TUNING.default_config(q, RTX)
        assert rtx_default.route_planner == "triton"
        assert rtx_default.csf_inline_phase2 is True
        assert rtx_default.dynamic_tile_m == 128


@pytest.mark.parametrize(
    "tokens,changes",
    [
        (
            3072,
            {"prequantized_input": True, "num_experts": 512, "route_num_experts": 512},
        ),
        (
            4096,
            {"prequantized_input": True, "num_experts": 640, "route_num_experts": 640},
        ),
        (4096, {"prequantized_input": True, "deterministic_output": True}),
        (22000, {"prequantized_input": True}),  # routed_rows=132000 > 131072
        (
            4096,
            {
                "prequantized_input": True,
                "controls": FrozenMapping({"dynamic_work_source": "ready_queue"}),
            },
        ),
        (
            4096,
            {
                "prequantized_input": True,
                "controls": FrozenMapping({"dynamic_tile_mn": (128, 64)}),
            },
        ),
        (
            4096,
            {
                "prequantized_input": True,
                "controls": FrozenMapping({"dynamic_w4a8_materialized": False}),
            },
        ),
        (
            4096,
            {
                "prequantized_input": True,
                "controls": FrozenMapping({"dynamic_w4a8_repacked": False}),
            },
        ),
        (
            4096,
            {
                "prequantized_input": True,
                "intermediate_size": 768,
                "weight_layouts": ("fused",),
            },
        ),
        (
            4096,
            {
                "prequantized_input": True,
                "intermediate_size": 768,
                "source_format": "trellismx",
            },
        ),
    ],
)
@pytest.mark.parametrize("effort", ["off", "audit"])
def test_sm120_prefill_lockouts_ineligible_controls_stay_valid(tokens, changes, effort):
    """Ineligible controls/geometries at M>=3072 never raise or produce empty spaces."""
    base_changes = dict(
        weight_layouts=("qmma_repacked",),
        routed_rows=tokens * 6,
    )
    base_changes.update(changes)
    q = _query(tokens, effort=effort, **base_changes)
    default_cfg = TUNING.default_config(q, RTX)
    plan = TUNING.eligible_plan(q, RTX)
    assert plan.candidates
    configured = TUNING.configure(q, device=RTX, search=False)
    assert configured.default == default_cfg


def test_w4a8_control_enabled_respects_recorded_none(monkeypatch):
    """Recorded None in query.controls must return default instead of re-reading ambient env."""
    from b12x.moe.fused_moe._tuning import _w4a8_control_enabled

    q = _query(
        4096,
        controls=FrozenMapping(
            {
                "dynamic_w4a8_repacked": None,
                "dynamic_w4a8_share_input": None,
                "dynamic_w4a8_materialized": None,
            }
        ),
    )
    monkeypatch.setenv("B12X_DYNAMIC_W4A8_REPACKED", "0")
    monkeypatch.setenv("B12X_DYNAMIC_W4A8_SHARE_INPUT", "0")
    monkeypatch.setenv("B12X_DYNAMIC_W4A8_MATERIALIZED", "0")
    assert (
        _w4a8_control_enabled(
            q, "dynamic_w4a8_repacked", "B12X_DYNAMIC_W4A8_REPACKED", default=True
        )
        is True
    )
    assert (
        _w4a8_control_enabled(
            q, "dynamic_w4a8_share_input", "B12X_DYNAMIC_W4A8_SHARE_INPUT", default=True
        )
        is True
    )
    assert (
        _w4a8_control_enabled(
            q,
            "dynamic_w4a8_materialized",
            "B12X_DYNAMIC_W4A8_MATERIALIZED",
            default=True,
        )
        is True
    )


def test_pre_phase2_event_registry_and_token_outer_proxy_guards(monkeypatch):
    """Verify _PRE_PHASE2_EVENTS cleanup APIs and TokenOuterBinding/compile guards in api.run."""
    from types import SimpleNamespace
    import torch
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe import _binding_ops, api
    from b12x.moe.fused_moe._token_outer import TokenOuterBinding

    _binding_ops.clear_pre_phase2_events()
    ev = object()
    with pytest.raises(ValueError, match="non-zero"):
        fused_moe.register_pre_phase2_event(0, ev)
    assert fused_moe.pop_pre_phase2_event(0) is None
    assert fused_moe.unregister_pre_phase2_event(0) is None

    fused_moe.register_pre_phase2_event(7, ev)
    assert fused_moe.unregister_pre_phase2_event(7) is ev
    assert fused_moe.pop_pre_phase2_event(7) is None

    with fused_moe.pre_phase2_event_scope(9, ev) as slot:
        assert slot == 9
        assert 9 in _binding_ops._PRE_PHASE2_EVENTS
    assert 9 not in _binding_ops._PRE_PHASE2_EVENTS

    fused_moe.register_pre_phase2_event(11, ev)
    fused_moe.clear_pre_phase2_events()
    assert not _binding_ops._PRE_PHASE2_EVENTS

    # Under torch.compile/proxy mode, TokenOuterBinding must not raise AttributeError
    # on missing skip_zero_scatter/pre_phase2_stream/skip_w1_csf_decode, and
    # pre_phase2_event must raise ValueError instead of being dropped silently.
    captured = {}

    def _fake_prepared_moe_out(*args):
        captured["args"] = args

    fake_plan = SimpleNamespace(_handle=123)
    tok_binding = TokenOuterBinding(
        state=SimpleNamespace(),
        a=torch.zeros((2, 16)),
        topk_weights=torch.zeros((2, 2)),
        topk_ids=torch.zeros((2, 2), dtype=torch.int32),
        output=torch.zeros((2, 16)),
        views={},
        plan=fake_plan,
        compiler_scratch=torch.zeros((16,), dtype=torch.uint8),
    )
    monkeypatch.setattr(api, "require_prepared", lambda *a, **k: None)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(_binding_ops, "scale_buffers", lambda _b: ([], []))
    monkeypatch.setattr(_binding_ops, "prepared_moe_out", _fake_prepared_moe_out)

    with pytest.raises(ValueError, match="pre_phase2_event"):
        api.run(binding=tok_binding, pre_phase2_event=ev)

    out = api.run(binding=tok_binding)
    assert out is tok_binding.output
    assert captured["args"][-4:] == (False, 0, 0, False)
