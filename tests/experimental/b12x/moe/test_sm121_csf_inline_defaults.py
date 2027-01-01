"""CPU contract and GB10 CUDA parity/CUDAGraph tests for SM121 CSF inline defaults."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from b12x.loader._csf_blocks import export_csf_blocks
from b12x.moe import fused_moe as moe
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    _default_config,
    validate_moe_decode_config,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    detect_device,
)
from ..conftest import require_b12x

SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")


def _make_query(
    *,
    quant_mode: str = "nvfp4",
    quant_modes: tuple[str, ...] | None = None,
    source_format: str = "modelopt_nvfp4",
    activation: str = "silu",
    num_experts: int = 256,
    hidden_size: int = 2048,
    intermediate_size: int = 512,
    top_k: int = 8,
    num_tokens: int = 64,
    csf_inline_scales: bool = True,
    csf_inline_scales_versioned: bool = True,
    a4_prefill: bool | None = None,
    w4a16_weight_layout: str | None = None,
    w4a16_scale_format: str | None = None,
    w4a16_block_size_m: int | None = None,
    weight_layouts: tuple[str, ...] = ("native",),
    shared_input_scales: bool = True,
    output_layout: str = "token",
    deterministic_output: bool | None = False,
    prequantized_input: bool = False,
    autotune_effort: str = "default",
    controls: dict[str, object] | None = None,
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode=quant_mode,
        quant_modes=quant_modes or (quant_mode,),
        source_format=source_format,
        activation=activation,
        io_dtype="bfloat16",
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=num_experts,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=deterministic_output,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w13",
        weight_layouts=weight_layouts,
        w4a16_weight_layout=w4a16_weight_layout,
        w4a16_scale_format=w4a16_scale_format,
        w4a16_block_size_m=w4a16_block_size_m,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping(controls or {}),
        output_layout=output_layout,
        shared_input_scales=shared_input_scales,
        csf_inline_scales=csf_inline_scales,
        csf_inline_scales_versioned=csf_inline_scales_versioned,
        a4_prefill=a4_prefill,
        autotune_effort=autotune_effort,
        prequantized_input=prequantized_input,
    )


def _assert_contract_fast(
    query: MoeDecodeQuery, device: DeviceIdentity | None
) -> MoeDecodeConfig:
    cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, cfg, device)
    validate_moe_decode_config(query, cfg, device)
    if device is not None:
        space = TUNING.parameter_space(query, device)
        payload = FrozenMapping(cfg.to_dict())
        space.validate(payload)
        assert TUNING.lower(query, device, payload) == cfg
    return cfg


def _assert_reachable_and_off_singleton(
    query: MoeDecodeQuery, device: DeviceIdentity
) -> MoeDecodeConfig:
    cfg = _assert_contract_fast(query, device)
    off_q = replace(query, autotune_effort="off")
    off_choices = [c for _, c in TUNING.choices(off_q, device)]
    assert off_choices == [cfg]
    default_choices = [
        c for _, c in TUNING.choices(replace(query, autotune_effort="default"), device)
    ]
    assert cfg in default_choices
    return cfg


def test_sm121_nvfp4_decode_tc_csf_boundaries() -> None:
    # Wide experts with H >= 7168, I >= 1024 (DeepSeek-V4.1, Kimi) keep expanded
    # scales while the routed scale planes fit in L2 and inline once they spill.
    for h, inter, e in ((7168, 2048, 256), (7168, 1024, 384)):
        for m, inline in ((1, False), (4, True)):
            q = _make_query(
                quant_mode="nvfp4",
                num_experts=e,
                hidden_size=h,
                intermediate_size=inter,
                top_k=8,
                num_tokens=m,
            )
            cfg = _assert_reachable_and_off_singleton(q, SM121)
            assert cfg.backend == "micro"
            assert cfg.nvfp4_decode_tc is True
            assert cfg.csf_inline_scales is inline
            # The other scale mode remains reachable (zero pruning).
            default_choices = [c for _, c in TUNING.choices(q, SM121)]
            assert replace(cfg, csf_inline_scales=not inline) in default_choices

    # GLM-5.3 (H=6144, I=1024) stays expanded below M=8.
    for m in (1, 4, 7):
        q = _make_query(
            quant_mode="nvfp4",
            num_experts=256,
            hidden_size=6144,
            intermediate_size=1024,
            top_k=8,
            num_tokens=m,
        )
        cfg = _assert_contract_fast(q, SM121)
        assert cfg.nvfp4_decode_tc is True
        assert cfg.csf_inline_scales is False

    # Smaller experts stay on expanded scales where active scales fit in L2.
    for e, h, inter, k, m in (
        (256, 2048, 512, 8, 16),
        (512, 2560, 512, 10, 16),
        (128, 2048, 1024, 8, 15),
        (40, 1536, 1024, 8, 32),
    ):
        q = _make_query(
            quant_mode="nvfp4",
            num_experts=e,
            hidden_size=h,
            intermediate_size=inter,
            top_k=k,
            num_tokens=m,
        )
        cfg = _assert_contract_fast(q, SM121)
        assert cfg.nvfp4_decode_tc is True
        assert cfg.csf_inline_scales is False

    # Unversioned CSF storage keeps expanded scales.
    q_unver = _make_query(
        quant_mode="nvfp4",
        num_experts=256,
        hidden_size=7168,
        intermediate_size=2048,
        top_k=8,
        num_tokens=16,
        csf_inline_scales_versioned=False,
    )
    assert _assert_contract_fast(q_unver, SM121).csf_inline_scales is False


def test_nvfp4_routed_scale_bytes_accounts_for_activation() -> None:
    from b12x.moe.fused_moe._impl import _nvfp4_routed_scale_bytes

    q = _make_query(num_tokens=8, top_k=6, hidden_size=6144, intermediate_size=1024)
    for activation, planes in (("silu", 3), ("clamped_relu2", 2)):
        per_expert = planes * 6144 * 1024 // 16
        assert _nvfp4_routed_scale_bytes(replace(q, activation=activation)) == (
            48 * per_expert,
            256 * per_expert,
        )


def test_sm121_nvfp4_csf_decode_micro_boundary() -> None:
    # All four cases exceed twice L2, including 54 MiB for k=6.
    for k, inter in ((5, 2048), (6, 1024), (7, 1024), (8, 1024)):
        q = _make_query(
            num_tokens=8, top_k=k, hidden_size=6144, intermediate_size=inter
        )
        cfg = _assert_reachable_and_off_singleton(q, SM121)
        assert cfg.backend == ("micro" if k < 8 else "dynamic")
        assert cfg.nvfp4_decode_tc == (k < 8)
        assert cfg.csf_inline_scales is True


def test_sm121_nvfp4_csf_decode_defaults_to_inline_dynamic_past_l2() -> None:
    # Routed scale planes at or above twice the 24 MiB L2 select inline dynamic.
    for e, h, inter, k, m in (
        (256, 7168, 2048, 8, 8),
        (256, 7168, 1024, 4, 16),
        (288, 4096, 1024, 8, 8),
        (256, 6144, 1024, 8, 8),
        (256, 6144, 1024, 8, 32),
        (128, 4096, 768, 8, 12),
        (128, 2048, 1024, 8, 16),
        (256, 2560, 512, 8, 32),
    ):
        q = _make_query(
            quant_mode="nvfp4",
            num_experts=e,
            hidden_size=h,
            intermediate_size=inter,
            top_k=k,
            num_tokens=m,
        )
        cfg = _assert_reachable_and_off_singleton(q, SM121)
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == 16
        assert cfg.nvfp4_decode_tc is False
        assert cfg.csf_inline_scales is True
        # Tuning on correlated routes can recover the previous default,
        # including its scale layout, without changing the untuned path.
        previous = MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
            nvfp4_decode_tc=True,
            csf_inline_scales=h >= 6144,
        )
        assert previous in [c for _, c in TUNING.choices(q, SM121)]
        # Checkpoints without CSF scales keep nvfp4_decode_tc.
        native = replace(q, csf_inline_scales=False, csf_inline_scales_versioned=False)
        assert _assert_contract_fast(native, SM121).nvfp4_decode_tc is True


def test_sm121_nvfp4_csf_decode_route_planner() -> None:
    q = _make_query(
        num_experts=128, hidden_size=2048, intermediate_size=768, num_tokens=24
    )
    cfg = _assert_reachable_and_off_singleton(q, SM121)
    assert cfg.route_planner == "triton"
    assert replace(cfg, route_planner="internal") in [
        c for _, c in TUNING.choices(q, SM121)
    ]

    for other in (
        replace(q, controls=FrozenMapping({"dynamic_work_source": "ready_queue"})),
        replace(q, controls=FrozenMapping({"dynamic_tile_mn": (16, 128)})),
        replace(q, deterministic_output=True),
        replace(q, num_tokens=33, routed_rows=264),
        replace(q, csf_inline_scales_versioned=False),
    ):
        assert _assert_contract_fast(other, SM121).route_planner == "internal"


def test_sm121_nvfp4_csf_decode_wide_planner_boundary() -> None:
    for h, inter, k, m, planner in (
        (7168, 2048, 8, 8, "internal"),
        (7168, 2048, 8, 16, "internal"),
        (7168, 2048, 8, 32, "internal"),
        (7168, 2048, 2, 32, "triton"),
        (7168, 1024, 4, 16, "internal"),
        (7168, 1024, 4, 24, "triton"),
        (7168, 1024, 4, 25, "internal"),
        (7168, 1024, 8, 32, "triton"),
    ):
        q = _make_query(hidden_size=h, intermediate_size=inter, top_k=k, num_tokens=m)
        cfg = _assert_reachable_and_off_singleton(q, SM121)
        assert cfg.backend == "dynamic"
        assert cfg.csf_inline_scales is True
        assert cfg.route_planner == planner


def test_sm121_nvfp4_csf_decode_small_top_k_keeps_decode_tc() -> None:
    # Up to 32 routed rows dynamic would route directly, without grouping rows by
    # expert, so nvfp4_decode_tc stays the default even past twice the L2.
    for h, inter, k, m, inline in (
        (7168, 2048, 1, 32, True),
        (7168, 2048, 2, 10, True),
        (7168, 2048, 2, 16, True),
        (7168, 2048, 4, 8, True),
        # Routed scale planes that fit in L2 stay expanded.
        (7168, 2048, 1, 8, False),
        (6144, 1024, 2, 8, False),
    ):
        q = _make_query(
            quant_mode="nvfp4",
            num_experts=256,
            hidden_size=h,
            intermediate_size=inter,
            top_k=k,
            num_tokens=m,
        )
        cfg = _assert_reachable_and_off_singleton(q, SM121)
        assert cfg.nvfp4_decode_tc is True
        assert cfg.csf_inline_scales is inline

    # One more routed token group switches to grouped inline dynamic.
    q = _make_query(
        quant_mode="nvfp4",
        num_experts=256,
        hidden_size=7168,
        intermediate_size=2048,
        top_k=4,
        num_tokens=9,
    )
    cfg = _assert_reachable_and_off_singleton(q, SM121)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_route_mode == "grouped"
    assert cfg.csf_inline_scales is True


def test_sm121_nvfp4_dynamic_csf_and_m32_promotion_boundaries() -> None:
    # Non-decode-tc shape (I=320 % 128 != 0): dynamic M16 inlines from M >= 8.
    q_m7 = _make_query(
        quant_mode="nvfp4",
        num_experts=512,
        hidden_size=2560,
        intermediate_size=320,
        top_k=10,
        num_tokens=7,
    )
    assert _assert_contract_fast(q_m7, SM121).csf_inline_scales is False

    q_m8 = replace(q_m7, num_tokens=8, routed_rows=80)
    cfg_m8 = _assert_reachable_and_off_singleton(q_m8, SM121)
    assert cfg_m8.backend == "dynamic"
    assert cfg_m8.dynamic_tile_m == 16
    assert cfg_m8.csf_inline_scales is True

    # Below 8 rows/expert: keeps M16 and enables inline CSF.
    q_r2 = _make_query(
        quant_mode="nvfp4",
        num_experts=256,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        num_tokens=64,
    )
    cfg_r2 = _assert_reachable_and_off_singleton(q_r2, SM121)
    assert cfg_r2.backend == "dynamic"
    assert cfg_r2.dynamic_tile_m == 16
    assert cfg_r2.csf_inline_scales is True

    # 8..32 rows/expert: promotes M16 -> M32 (internal planner) and enables inline CSF.
    for e, h, inter, k, m in (
        (64, 2048, 512, 8, 64),  # r/e = 8
        (256, 2048, 512, 8, 256),  # r/e = 8
        (512, 2560, 512, 10, 512),  # r/e = 10
        (256, 6144, 1024, 8, 256),  # r/e = 8
        (256, 2048, 512, 8, 1024),  # r/e = 32
    ):
        q = _make_query(
            quant_mode="nvfp4",
            num_experts=e,
            hidden_size=h,
            intermediate_size=inter,
            top_k=k,
            num_tokens=m,
        )
        cfg = _assert_contract_fast(q, SM121)
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == 32
        assert cfg.route_planner == "internal"
        assert cfg.max_active_clusters is None
        assert cfg.csf_inline_scales is True

    # Verify both expanded and inline candidates stay reachable without pruning.
    q_r8 = _make_query(
        quant_mode="nvfp4",
        num_experts=256,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        num_tokens=256,
    )
    cfg_r8 = _assert_reachable_and_off_singleton(q_r8, SM121)
    choices_r8 = [c for _, c in TUNING.choices(q_r8, SM121)]
    assert replace(cfg_r8, csf_inline_scales=False) in choices_r8
    assert any(c.dynamic_tile_m == 16 and c.csf_inline_scales for c in choices_r8)

    # Above 32 rows/expert (M64/M128) stays expanded.
    q_r64 = _make_query(
        quant_mode="nvfp4",
        num_experts=256,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        num_tokens=2048,
    )
    cfg_r64 = _assert_contract_fast(q_r64, SM121)
    assert cfg_r64.dynamic_tile_m == 64
    assert cfg_r64.csf_inline_scales is False

    # Explicit dynamic_tile_mn control disables M16->M32 promotion while preserving inline on M16.
    q_pin16 = replace(q_r8, controls=FrozenMapping({"dynamic_tile_mn": (16, 128)}))
    cfg_pin16 = _assert_contract_fast(q_pin16, SM121)
    assert cfg_pin16.dynamic_tile_m == 16
    assert cfg_pin16.csf_inline_scales is True

    # Non-token output_layout or deterministic_output disables M16->M32 promotion.
    q_routes = replace(q_r8, output_layout="routes")
    cfg_routes = _assert_contract_fast(q_routes, SM121)
    assert cfg_routes.dynamic_tile_m == 16
    assert cfg_routes.csf_inline_scales is True

    q_det = replace(q_r8, deterministic_output=True)
    cfg_det = _assert_contract_fast(q_det, SM121)
    assert cfg_det.dynamic_tile_m == 16
    assert cfg_det.csf_inline_scales is True


def test_sm121_noncompact_w4a8_mx_csf_boundaries() -> None:
    def w4a8_q(
        e: int, h: int, inter: int, k: int, m: int, **kw: object
    ) -> MoeDecodeQuery:
        return _make_query(
            quant_mode="w4a8_mx",
            source_format="fp4_e8m0_k32",
            num_experts=e,
            hidden_size=h,
            intermediate_size=inter,
            top_k=k,
            num_tokens=m,
            weight_layouts=("qmma_repacked",),
            shared_input_scales=False,
            **kw,
        )

    # Dynamic M16 and M32 inline for 8 <= M < 1024 through dynamic_tile_m rows/expert;
    # at M >= 1024, SM121 W4A8-MX promotes eligible prefill to M128 with full inline CSF
    # through 128 rows/expert, and enables phase-2 inline CSF at M >= 3072 above one tile/expert.
    for e, h, inter, k, m, expected_tile in (
        (64, 2048, 512, 8, 8, 16),
        (64, 2048, 512, 8, 256, 32),
        (256, 2048, 512, 8, 16, 16),
        (512, 2560, 640, 10, 64, 16),
        (256, 6144, 1024, 8, 8, 16),
        (256, 6144, 1024, 8, 512, 32),
        (512, 2048, 512, 1, 3072, 16),
        (256, 7168, 1024, 2, 3072, 32),
    ):
        q = w4a8_q(e, h, inter, k, m)
        cfg = _assert_contract_fast(q, SM121)
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_tile_m == expected_tile
        assert cfg.csf_inline_scales is True
        assert cfg.csf_inline_phase2 is False

    # Singleton off + unpruned default search on representative M16, M32, and M128 boundaries.
    for m in (16, 512, 1024):
        q = w4a8_q(256, 2048, 512, 8, m)
        cfg = _assert_reachable_and_off_singleton(q, SM121)
        choices = [c for _, c in TUNING.choices(q, SM121)]
        assert replace(cfg, csf_inline_scales=False) in choices

    # M >= 1024 non-compact M128 enables full inline CSF through 128 rows/expert
    # across BF16 and prequantized MXFP8 inputs.
    for prequant in (False, True):
        for m in (1024, 2048, 4096):
            cfg_m128 = _assert_reachable_and_off_singleton(
                w4a8_q(256, 2048, 512, 8, m, prequantized_input=prequant), SM121
            )
            assert cfg_m128.dynamic_tile_m == 128
            assert cfg_m128.csf_inline_scales is True
            assert cfg_m128.csf_inline_phase2 is False

    # Above 128 rows/expert: M < 3072 stays expanded; M >= 3072 enables phase-2 inline CSF.
    cfg_over_m2048 = _assert_contract_fast(w4a8_q(64, 4096, 512, 8, 2048), SM121)
    assert cfg_over_m2048.dynamic_tile_m == 128
    assert cfg_over_m2048.csf_inline_scales is False
    assert cfg_over_m2048.csf_inline_phase2 is False

    cfg_over_m3072 = _assert_reachable_and_off_singleton(
        w4a8_q(64, 4096, 512, 8, 3072), SM121
    )
    assert cfg_over_m3072.dynamic_tile_m == 128
    assert cfg_over_m3072.csf_inline_scales is False
    assert cfg_over_m3072.csf_inline_phase2 is True

    # Excluded boundaries stay expanded: M < 8, prequantized M16/M32, relu2.
    assert (
        _assert_contract_fast(w4a8_q(256, 6144, 1024, 8, 4), SM121).csf_inline_scales
        is False
    )
    assert (
        _assert_contract_fast(
            w4a8_q(256, 2048, 512, 8, 64, prequantized_input=True), SM121
        ).csf_inline_scales
        is False
    )
    assert (
        _assert_contract_fast(
            w4a8_q(256, 2048, 512, 8, 64, activation="relu2"), SM121
        ).csf_inline_scales
        is False
    )


def test_sm121_w4a16_a4_prefill_and_standard_csf_boundaries() -> None:
    def w4a16_q(
        *,
        source_format: str = "modelopt_nvfp4",
        scale_format: str = "e4m3_k16",
        e: int = 256,
        h: int = 2048,
        inter: int = 512,
        k: int = 8,
        m: int = 64,
        a4_prefill: bool | None = False,
        block_m: int | None = None,
        controls: dict[str, object] | None = None,
    ) -> MoeDecodeQuery:
        return _make_query(
            quant_mode="w4a16",
            source_format=source_format,
            num_experts=e,
            hidden_size=h,
            intermediate_size=inter,
            top_k=k,
            num_tokens=m,
            a4_prefill=a4_prefill,
            w4a16_weight_layout="packed",
            w4a16_scale_format=scale_format,
            w4a16_block_size_m=block_m,
            weight_layouts=("mma_packed",),
            shared_input_scales=False,
            controls=controls,
        )

    # Explicit A4 prefill (a4_prefill=True): M >= 16 and r/e <= 128 inlines
    # across both block_m=64 and block_m=128 regimes; M < 16 or r/e > 128 stays expanded.
    a4_controls = {"w4a16_a4_prefill_enabled": True}
    for e, h, inter, k, m, expected in (
        (512, 2560, 320, 10, 15, False),
        (512, 2560, 320, 10, 16, True),
        (512, 2560, 320, 10, 64, True),
        (512, 2560, 320, 10, 2048, True),  # r/e = 40 (block_m=64)
        (512, 2560, 320, 10, 4096, True),  # r/e = 80 (block_m=128)
        (512, 2560, 320, 10, 6553, True),  # r/e = 127.99
        (512, 2560, 320, 10, 6554, False),  # r/e = 128.01
        (256, 2048, 512, 8, 4096, True),  # r/e = 128 exact
        (256, 2048, 512, 8, 4097, False),  # r/e > 128
    ):
        q = w4a16_q(
            e=e, h=h, inter=inter, k=k, m=m, a4_prefill=True, controls=a4_controls
        )
        cfg = _assert_contract_fast(q, SM121)
        assert cfg.backend == "w4a16"
        assert cfg.csf_inline_scales is expected

    # Hybrid A4-prefill plans (a4_prefill=None with w4a16_a4_prefill_enabled=True):
    # M <= 32 stays expanded so W4A16 m8 decode at occ=1 is not forced inline;
    # M >= 33 through r/e <= 128 inlines.
    for m, expected in (
        (16, False),
        (32, False),
        (33, True),
        (64, True),
        (4096, True),  # r/e = 128 exact (E=256, k=8)
        (4097, False),  # r/e > 128
    ):
        q_hybrid = w4a16_q(m=m, a4_prefill=None, controls=a4_controls)
        cfg_hybrid = _assert_contract_fast(q_hybrid, SM121)
        assert cfg_hybrid.backend == "w4a16"
        assert cfg_hybrid.csf_inline_scales is expected

    # Standard packed NVFP4 W4A16 (a4_prefill=False): M > 32 and r/e <= 32 inlines.
    for m, expected in ((33, True), (64, True), (1024, True), (1025, False)):
        q = w4a16_q(m=m, a4_prefill=False)
        cfg = _assert_contract_fast(q, SM121)
        assert cfg.csf_inline_scales is expected

    # Explicit occ=1 pin inside M <= 32 stays expanded on SM121.
    q_m32_pin1 = w4a16_q(
        m=32,
        a4_prefill=False,
        controls={"w4a16_small_m_occupancy": 1, "w4a16_small_m_occupancy_pinned": True},
    )
    cfg_m32_pin1 = _assert_contract_fast(q_m32_pin1, SM121)
    assert cfg_m32_pin1.w4a16_small_m_occupancy == 1
    assert cfg_m32_pin1.csf_inline_scales is False

    # Standard packed MXFP4 W4A16: M >= 16 and r/e <= 32 inlines.
    for m, expected in (
        (1, False),
        (8, False),
        (15, False),
        (16, True),
        (64, True),
        (1024, True),
        (1025, False),
    ):
        q = w4a16_q(
            source_format="fp4_e8m0_k32",
            scale_format="e8m0_k32",
            m=m,
            a4_prefill=False,
        )
        cfg = _assert_contract_fast(q, SM121)
        assert cfg.csf_inline_scales is expected

    # Verify effort=off singleton and unpruned choices for A4 prefill and MXFP4 W4A16.
    for q in (
        w4a16_q(
            e=512,
            h=2560,
            inter=320,
            k=10,
            m=512,
            a4_prefill=True,
            controls=a4_controls,
        ),
        w4a16_q(
            e=512,
            h=2560,
            inter=320,
            k=10,
            m=4096,
            a4_prefill=True,
            controls=a4_controls,
        ),
        w4a16_q(
            source_format="fp4_e8m0_k32",
            scale_format="e8m0_k32",
            m=64,
            a4_prefill=False,
        ),
    ):
        cfg = _assert_reachable_and_off_singleton(q, SM121)
        assert replace(cfg, csf_inline_scales=False) in [
            c for _, c in TUNING.choices(q, SM121)
        ]


@pytest.mark.parametrize("device", [SM120, SM103, None])
def test_non_sm121_and_deviceless_csf_defaults_invariant(
    device: DeviceIdentity | None,
) -> None:
    # Verify SM120, SM103, and device=None defaults follow their existing rules unchanged.
    q_tc = _make_query(
        quant_mode="nvfp4",
        num_experts=256,
        hidden_size=7168,
        intermediate_size=2048,
        top_k=8,
        num_tokens=16,
    )
    cfg_tc = _assert_contract_fast(q_tc, device)
    assert cfg_tc.csf_inline_scales is (device == SM120)

    q_a4 = _make_query(
        quant_mode="w4a16",
        source_format="modelopt_nvfp4",
        num_experts=512,
        hidden_size=2560,
        intermediate_size=320,
        top_k=10,
        num_tokens=4096,
        a4_prefill=True,
        w4a16_weight_layout="packed",
        w4a16_scale_format="e4m3_k16",
        weight_layouts=("mma_packed",),
        shared_input_scales=False,
        controls={"w4a16_a4_prefill_enabled": True},
    )
    cfg_a4 = _assert_contract_fast(q_a4, device)
    assert cfg_a4.csf_inline_scales is (device == SM120)

    q_w4a8 = _make_query(
        quant_mode="w4a8_mx",
        source_format="fp4_e8m0_k32",
        num_experts=256,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        num_tokens=64,
        weight_layouts=("qmma_repacked",),
        shared_input_scales=False,
    )
    cfg_w4a8 = _assert_contract_fast(q_w4a8, device)
    assert cfg_w4a8.csf_inline_scales is (device == SM120)

    q_nv_r8 = _make_query(
        quant_mode="nvfp4",
        num_experts=256,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        num_tokens=256,
    )
    cfg_nv_r8 = _assert_contract_fast(q_nv_r8, device)
    assert cfg_nv_r8.dynamic_tile_m == 16
    assert cfg_nv_r8.csf_inline_scales is (device == SM120)


def test_sm121_csf_contract_matrix_and_multi_mode_validation() -> None:
    # Fast ParameterSpace.validate sweep across modes, geometries, and multi-recipe plans.
    queries = []
    for m in (1, 4, 8, 16, 32, 33, 64, 256, 512, 1024, 2048, 4096):
        queries.append(
            _make_query(
                quant_mode="nvfp4",
                num_experts=256,
                hidden_size=2048,
                intermediate_size=512,
                top_k=8,
                num_tokens=m,
            )
        )
        queries.append(
            _make_query(
                quant_mode="w4a8_mx",
                source_format="fp4_e8m0_k32",
                num_experts=256,
                hidden_size=2048,
                intermediate_size=512,
                top_k=8,
                num_tokens=m,
                weight_layouts=("qmma_repacked",),
                shared_input_scales=False,
            )
        )
        queries.append(
            _make_query(
                quant_mode="multi",
                quant_modes=("nvfp4", "w4a16"),
                source_format="modelopt_nvfp4",
                num_experts=256,
                hidden_size=2048,
                intermediate_size=512,
                top_k=8,
                num_tokens=m,
                w4a16_weight_layout="packed",
                w4a16_scale_format="e4m3_k16",
                weight_layouts=("native", "mma_packed"),
            )
        )
    for q in queries:
        for dev in (SM121, SM120, SM103, None):
            _assert_contract_fast(q, dev)


# ---------------------------------------------------------------------------
# GB10 (SM121) GPU Parity & CUDAGraph Replay Tests
# ---------------------------------------------------------------------------


def _make_nvfp4_csf_planes(
    e: int, rows: int, cols: int, *, seed: int, exc_rate: float = 0.03
) -> moe.CsfBlockPlanes:
    rng = np.random.default_rng(seed)
    base = rng.integers(0x28, 0x3C, size=(e, rows, 1))
    logical = (base + rng.integers(0, 12, size=(e, rows, cols))).astype(np.uint8)
    mask = rng.random(logical.shape) < exc_rate
    logical[mask] = rng.integers(0x4C, 0x56, size=int(mask.sum()), dtype=np.uint8)
    planes = []
    for source in logical:
        row_base = np.minimum(source.min(axis=1), 240).astype(np.uint8)
        offsets = source.astype(np.int16) - row_base[:, None]
        outside = offsets > 15
        offsets[outside] = 0
        offsets = offsets.astype(np.uint8)
        packed = offsets[:, ::2] | (offsets[:, 1::2] << 4)
        fixed = np.concatenate(
            (row_base.reshape(-1, 16), packed.reshape(rows // 16, -1)), 1
        )
        pos = np.flatnonzero(outside).astype(np.uint32)
        exc = pos | (source.ravel()[pos].astype(np.uint32) << 24)
        planes.append(
            export_csf_blocks(fixed, exc, rows=rows, columns=cols, quantization="nvfp4")
        )
    return moe.CsfBlockPlanes(tuple(planes))


def _make_mxfp4_csf_planes(
    e: int, rows: int, cols: int, *, seed: int, exc_rate: float = 0.03
) -> moe.CsfBlockPlanes:
    rng = np.random.default_rng(seed)
    planes = []
    for _ in range(e):
        bases = rng.integers(120, 125, rows, dtype=np.uint8)
        bits = rng.integers(0, 2, (rows, cols), dtype=np.uint8)
        selectors = np.packbits(bits, axis=1, bitorder="little")
        fixed = np.concatenate(
            (bases.reshape(-1, 16), selectors.reshape(rows // 16, -1)), 1
        )
        n_exc = max(1, int(rows * cols * exc_rate))
        pos = np.sort(rng.choice(rows * cols, size=n_exc, replace=False)).astype(
            np.uint32
        )
        vals = rng.integers(119, 126, size=n_exc, dtype=np.uint32)
        exc = pos | (vals << 24)
        planes.append(
            export_csf_blocks(fixed, exc, rows=rows, columns=cols, quantization="mxfp4")
        )
    return moe.CsfBlockPlanes(tuple(planes))


def _run_sm121_default_vs_expanded_graph_parity(
    *,
    device: torch.device,
    experts,
    buf13: torch.Tensor,
    buf2: torch.Tensor,
    e: int,
    h: int,
    m: int,
    topk: int,
    invocation: dict[str, object] | None = None,
    expected_tile_m: int | None = None,
    expected_decode_tc: bool = False,
    expect_triton: bool = False,
    expected_inline: bool = True,
    expected_phase2: bool = False,
    expect_a4_prefill: bool = False,
    expected_a4_block_m: int | None = None,
    atol: float = 1e-2,
    rtol: float = 2e-2,
) -> None:
    cap = moe.ExecutionCapacity(max_tokens=m, top_k=topk)
    exp = moe.plan_scale_expansion(experts, routes=m * topk)
    inv = FrozenMapping(invocation or {})

    # Leave SM121 default path completely unmocked (override=None).
    p_def = moe.plan_execution(
        experts=experts, capacity=cap, invocation=inv, scale_expansion=exp
    )
    dev_id = detect_device(device).identity
    def_cfg = _default_config(p_def.query, dev_id)
    assert def_cfg.csf_inline_scales is expected_inline
    assert def_cfg.csf_inline_phase2 is expected_phase2
    if expected_tile_m is not None:
        assert def_cfg.dynamic_tile_m == expected_tile_m
    if expect_triton:
        assert def_cfg.route_planner == "triton"
    if expected_decode_tc:
        assert def_cfg.nvfp4_decode_tc is True

    # Reference arm: identical geometry with explicit expanded CSF scales.
    p_ref = moe.plan_execution(
        experts=experts,
        capacity=cap,
        invocation=inv,
        override=replace(
            def_cfg,
            csf_inline_scales=False,
            csf_inline_phase2=False,
            route_planner="internal" if expect_triton else def_cfg.route_planner,
        ),
        scale_expansion=exp,
    )

    gen = torch.Generator(device=device).manual_seed(101 + m)
    x = torch.randn((m, h), device=device, dtype=torch.bfloat16) * 0.15
    ids = torch.stack(
        [torch.randperm(e, generator=gen, device=device)[:topk] for _ in range(m)]
    ).to(torch.int32)
    wts = torch.softmax(
        torch.randn((m, topk), device=device, generator=gen), dim=-1
    ).to(torch.float32)

    def prep_exp(state):
        act = torch.empty(e, dtype=torch.int32, device=device)
        bd = state.bind(ids=ids, out13=buf13, out2=buf2, scratch=act)
        return PreparedCall(run=bd.run, owners=(act, bd))

    def prep_moe(state):
        sc = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in state.scratch.scratch_specs()
        )
        out = torch.empty_like(x)
        bd = state.bind(
            a=x,
            topk_ids=ids,
            topk_weights=wts,
            output=out,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(bd), output=out, owners=(sc, bd))

    with PreparationSession(device=device, autotune=False, compile_workers=4) as sess:
        sess.prepare(
            (
                exp.request(name="exp", prepare_call=prep_exp),
                p_def.request(name="def", prepare_call=prep_moe, dependencies=("exp",)),
                p_ref.request(name="ref", prepare_call=prep_moe, dependencies=("exp",)),
            )
        )
        sess.freeze()
        assert p_def.prepared.selection.config.csf_inline_scales is expected_inline
        assert p_def.prepared.selection.config.csf_inline_phase2 is expected_phase2
        assert p_ref.prepared.selection.config.csf_inline_scales is False
        assert p_ref.prepared.selection.config.csf_inline_phase2 is False

        sc_def = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in p_def.scratch_specs()
        )
        sc_ref = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in p_ref.scratch_specs()
        )
        out_def = torch.full_like(x, float("nan"))
        out_ref = torch.full_like(x, float("nan"))
        bd_def = moe.bind(
            p_def,
            a=x,
            topk_ids=ids,
            topk_weights=wts,
            output=out_def,
            scratch=sc_def,
            input_scales_static=True,
        )
        bd_ref = moe.bind(
            p_ref,
            a=x,
            topk_ids=ids,
            topk_weights=wts,
            output=out_ref,
            scratch=sc_ref,
            input_scales_static=True,
        )
        if expect_a4_prefill:
            a4_def = getattr(bd_def, "_impl", bd_def).a4_prefill_launches
            a4_ref = getattr(bd_ref, "_impl", bd_ref).a4_prefill_launches
            assert a4_def is not None and a4_def.csf_inline_scales is True
            assert a4_ref is not None and a4_ref.csf_inline_scales is False
            if expected_a4_block_m is not None:
                assert a4_def.block_m == expected_a4_block_m
                assert a4_ref.block_m == expected_a4_block_m
        moe.run(binding=bd_def)
        moe.run(binding=bd_ref)
        torch.cuda.synchronize(device)

        g_def, g_ref = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_def):
            moe.run(binding=bd_def)
        with torch.cuda.graph(g_ref):
            moe.run(binding=bd_ref)

        # Replay across full uniform routing and partial-live (sentinel -1) routing
        # with NaN outputs and 0x5A-poisoned scratch / scale buffers.
        live_cases = [m, max(1, m // 4)]
        for live in live_cases:
            new_ids = torch.stack(
                [
                    torch.randperm(e, generator=gen, device=device)[:topk]
                    for _ in range(m)
                ]
            ).to(torch.int32)
            if live < m:
                new_ids[live:, :] = -1
            ids.copy_(new_ids)

            for sc in sc_def + sc_ref:
                sc.view(torch.uint8).fill_(0x5A)
            buf13.view(torch.uint8).fill_(0x5A)
            buf2.view(torch.uint8).fill_(0x5A)
            out_def.fill_(float("nan"))
            out_ref.fill_(float("nan"))

            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            g_def.replay()
            torch.cuda.synchronize(device)
            assert (
                torch.cuda.memory_stats(device)["allocation.all.allocated"]
                == alloc_before
            )
            # Re-poison scale buffers before expanded replay so reference must expand cleanly.
            buf13.view(torch.uint8).fill_(0x5A)
            buf2.view(torch.uint8).fill_(0x5A)
            g_ref.replay()
            torch.cuda.synchronize(device)

            live_def = out_def[:live]
            live_ref = out_ref[:live]
            assert torch.isfinite(live_def).all()
            assert torch.count_nonzero(live_def) > 0
            torch.testing.assert_close(live_def, live_ref, rtol=rtol, atol=atol)

        g_def.reset()
        g_ref.reset()


@pytest.mark.parametrize(
    "case",
    [
        "nvfp4_decode_tc",
        "nvfp4_dynamic_m16_triton",
        "nvfp4_dynamic_m32_promoted",
        "w4a8_mx_noncompact",
        "w4a8_mx_compact_n64_m128_inline",
        "w4a8_mx_noncompact_m128_inline",
        "w4a8_mx_noncompact_m128_phase2",
        "w4a16_a4_prefill",
        "w4a16_a4_prefill_bm128",
        "w4a16_nvfp4_standard",
        "w4a16_mxfp4_standard",
    ],
)
def test_sm121_csf_inline_defaults_cuda_graph_parity(case: str) -> None:
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path verification requires an SM121 GPU")

    gen = torch.Generator(device=device).manual_seed(42)
    expected_inline, expected_phase2 = True, False

    if case == "nvfp4_decode_tc":
        e, h, inter, topk, m = 16, 6144, 1024, 4, 8
        mode, fmt, act, inv = "a4", "modelopt_nvfp4", "silu", {}
        expected_tile_m, expected_decode_tc = None, True
    elif case == "nvfp4_dynamic_m16_triton":
        e, h, inter, topk, m = 128, 2048, 768, 8, 24
        mode, fmt, act, inv = "a4", "modelopt_nvfp4", "silu", {}
        expected_tile_m, expected_decode_tc = 16, False
    elif case == "nvfp4_dynamic_m32_promoted":
        e, h, inter, topk, m = 16, 1024, 256, 4, 33  # r/e = 8.25 -> M16->M32 + inline
        mode, fmt, act, inv = "a4", "modelopt_nvfp4", "silu", {}
        expected_tile_m, expected_decode_tc = 32, False
    elif case == "w4a8_mx_noncompact":
        e, h, inter, topk, m = 16, 1024, 256, 4, 32  # r/e = 8 -> M16 + inline
        mode, fmt, act, inv = "a8", "fp4_e8m0_k32", "silu", {}
        expected_tile_m, expected_decode_tc = 16, False
    elif case == "w4a8_mx_compact_n64_m128_inline":
        e, h, inter, topk, m = 16, 1024, 320, 2, 1024  # r/e = 128 -> M128 + inline
        mode, fmt, act, inv = "a8", "fp4_e8m0_k32", "silu", {}
        expected_tile_m, expected_decode_tc = 128, False
    elif case == "w4a8_mx_noncompact_m128_inline":
        e, h, inter, topk, m = 16, 1024, 256, 2, 1024  # r/e = 128 -> M128 + inline
        mode, fmt, act, inv = "a8", "fp4_e8m0_k32", "silu", {}
        expected_tile_m, expected_decode_tc = 128, False
    elif case == "w4a8_mx_noncompact_m128_phase2":
        e, h, inter, topk, m = (
            16,
            1024,
            256,
            4,
            3072,
        )  # r/e = 768 > 128 -> M128 + phase2
        mode, fmt, act, inv = "a8", "fp4_e8m0_k32", "silu", {}
        expected_tile_m, expected_decode_tc = 128, False
        expected_inline, expected_phase2 = False, True
    elif case == "w4a16_a4_prefill":
        e, h, inter, topk, m = (
            16,
            1024,
            256,
            4,
            64,
        )  # r/e = 16 <= 64 -> block_m=64 inline
        mode, fmt, act, inv = "a16", "modelopt_nvfp4", "silu", {"a4_prefill": True}
        expected_tile_m, expected_decode_tc = None, False
    elif case == "w4a16_a4_prefill_bm128":
        e, h, inter, topk, m = (
            16,
            1024,
            256,
            4,
            320,
        )  # r/e = 80 <= 128 -> block_m=128 inline
        mode, fmt, act, inv = "a16", "modelopt_nvfp4", "silu", {"a4_prefill": True}
        expected_tile_m, expected_decode_tc = None, False
    elif case == "w4a16_nvfp4_standard":
        e, h, inter, topk, m = 16, 1024, 256, 4, 64  # M > 32, r/e = 16 <= 32 -> inline
        mode, fmt, act, inv = "a16", "modelopt_nvfp4", "silu", {"a4_prefill": False}
        expected_tile_m, expected_decode_tc = None, False
    elif case == "w4a16_mxfp4_standard":
        e, h, inter, topk, m = 16, 1024, 256, 4, 32  # M >= 16, r/e = 8 <= 32 -> inline
        mode, fmt, act, inv = "a16", "fp4_e8m0_k32", "silu", {"a4_prefill": False}
        expected_tile_m, expected_decode_tc = None, False
    else:
        raise ValueError(case)

    w13 = torch.randint(
        0, 256, (e, 2 * inter, h // 2), dtype=torch.uint8, device=device, generator=gen
    )
    w2 = torch.randint(
        0, 256, (e, h, inter // 2), dtype=torch.uint8, device=device, generator=gen
    )

    if fmt == "modelopt_nvfp4":
        buf13 = torch.empty(
            (e, 2 * inter, h // 16), dtype=torch.float8_e4m3fn, device=device
        )
        buf2 = torch.empty(
            (e, h, inter // 16), dtype=torch.float8_e4m3fn, device=device
        )
        g13 = torch.full((e,), 0.005, device=device, dtype=torch.float32)
        g2 = torch.full((e,), 0.005, device=device, dtype=torch.float32)
        a1g = torch.full((e,), 0.5, device=device, dtype=torch.float32)
        a2g = torch.full((e,), 0.5, device=device, dtype=torch.float32)
        c13 = _make_nvfp4_csf_planes(e, 2 * inter, h // 16, seed=11)
        c2 = _make_nvfp4_csf_planes(e, h, inter // 16, seed=12)
        expect_a4 = case.startswith("w4a16_a4_prefill")
        wplan = moe.plan_weights(
            source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            activation=moe.ActivationSpec(
                mode=mode,
                nonlinearity=act,
                io_dtype=torch.bfloat16,
                a4_prefill=True if expect_a4 else None,
            ),
            geometry=moe.MoEGeometry(
                num_experts=e, hidden_size=h, intermediate_size=inter
            ),
        )
        experts = moe.prepare_weights(
            plan=wplan,
            weights=moe.Nvfp4CsfWeights(
                packed=moe.PackedWeights(
                    w13=w13,
                    w2=w2,
                    w13_block_scales=buf13,
                    w2_block_scales=buf2,
                    w13_global_scales=g13,
                    w2_global_scales=g2,
                    input_scale=a1g,
                    intermediate_scale=a2g,
                    immutable_input_scales=True,
                ),
                w13_scales=c13,
                w2_scales=c2,
            ),
        )
        if expect_a4:
            assert experts._impl.a4_prefill_scales is True
        atol, rtol = 2e-2, 2e-2
    else:
        buf13 = torch.empty((e, 2 * inter, h // 32), dtype=torch.uint8, device=device)
        buf2 = torch.empty((e, h, inter // 32), dtype=torch.uint8, device=device)
        c13 = _make_mxfp4_csf_planes(e, 2 * inter, h // 32, seed=21)
        c2 = _make_mxfp4_csf_planes(e, h, inter // 32, seed=22)
        wplan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
            activation=moe.ActivationSpec(
                mode=mode, nonlinearity=act, io_dtype=torch.bfloat16
            ),
            geometry=moe.MoEGeometry(
                num_experts=e, hidden_size=h, intermediate_size=inter
            ),
        )
        experts = moe.prepare_weights(
            plan=wplan,
            weights=moe.Mxfp4CsfWeights(
                w13=w13,
                w2=w2,
                w13_scales=c13,
                w2_scales=c2,
                w13_scale_scratch=buf13,
                w2_scale_scratch=buf2,
            ),
        )
        # MXFP4 outputs scale by ~O(10) without NVFP4 global scale factor; allow BF16 atomic ULP.
        atol, rtol = 2.5e-1, 2e-2

    expected_a4_block_m = (
        64
        if case == "w4a16_a4_prefill"
        else (128 if case == "w4a16_a4_prefill_bm128" else None)
    )
    _run_sm121_default_vs_expanded_graph_parity(
        device=device,
        experts=experts,
        buf13=buf13,
        buf2=buf2,
        e=e,
        h=h,
        m=m,
        topk=topk,
        invocation=inv,
        expected_tile_m=expected_tile_m,
        expected_decode_tc=expected_decode_tc,
        expect_triton=case == "nvfp4_dynamic_m16_triton",
        expected_inline=expected_inline,
        expected_phase2=expected_phase2,
        expect_a4_prefill=case.startswith("w4a16_a4_prefill"),
        expected_a4_block_m=expected_a4_block_m,
        atol=atol,
        rtol=rtol,
    )


def test_w4a16_a4_prefill_inline_csf_respects_smem_limit() -> None:
    """Wide A4 prefill geometries exceeding 101,376 B SMEM keep expanded scales."""
    from b12x.moe._shared.kernels.w4a16.prefill_a4_config import (
        a4_prefill_csf_inline_fits_smem,
        a4_prefill_shared_bytes,
    )

    # FC1 overflow repro: H=73728, I=192 (half-slab -> 3 CSF row groups), terms=2 -> 103,936 B.
    fc1_bytes = a4_prefill_shared_bytes(
        "fc1",
        hidden_size=73728,
        intermediate_size=192,
        block_m=128,
        terms=2,
        csf_inline_scales=True,
    )
    assert fc1_bytes == 103_936
    assert not a4_prefill_csf_inline_fits_smem(
        tokens=384,
        topk=2,
        num_experts=8,
        hidden_size=73728,
        intermediate_size=192,
        terms=2,
    )

    # FC2 overflow: huge intermediate_size pushes FC2 CSF bounds past 101,376 B.
    assert not a4_prefill_csf_inline_fits_smem(
        tokens=384,
        topk=2,
        num_experts=8,
        hidden_size=4096,
        intermediate_size=131072,
        terms=2,
    )

    for hidden, inter in ((73728, 192), (4096, 131072)):
        q = _make_query(
            quant_mode="w4a16",
            source_format="modelopt_nvfp4",
            activation="silu",
            w4a16_weight_layout="packed",
            w4a16_scale_format="e4m3_k16",
            num_experts=8,
            hidden_size=hidden,
            intermediate_size=inter,
            top_k=2,
            num_tokens=384,
            a4_prefill=True,
            csf_inline_scales=True,
            controls={"w4a16_a4_prefill_enabled": True, "w4a16_a4_prefill_terms": 2},
        )
        cfg = _assert_contract_fast(q, SM121)
        assert cfg.csf_inline_scales is False
        with pytest.raises(ValueError, match="Inline scales"):
            validate_moe_decode_config(q, replace(cfg, csf_inline_scales=True), SM121)
        for choice in TUNING.choices(q, SM121):
            cand = choice[0] if isinstance(choice[0], MoeDecodeConfig) else choice[1]
            assert cand.csf_inline_scales is False


def test_w4a16_a4_prefill_inline_csf_uses_bucketed_token_capacity() -> None:
    """Non-power-of-two token counts crossing block_m 64->128 after W4A16 bucketing reject inline CSF."""
    from b12x.moe._shared.kernels.w4a16.prefill_a4_config import (
        a4_prefill_block_m,
        a4_prefill_csf_inline_fits_smem,
        a4_prefill_shared_bytes,
    )

    # Raw 384 * 2 <= 64 * 12 selects block_m=64 (85,248 B <= 101,376 B),
    # while W4A16 power-of-two bucketing rounds 384 -> 512 (block_m=128, 103,936 B > 101,376 B).
    assert a4_prefill_block_m(384, 2, 12) == 64
    assert a4_prefill_block_m(512, 2, 12) == 128
    assert (
        a4_prefill_shared_bytes(
            "fc1",
            hidden_size=73728,
            intermediate_size=192,
            block_m=64,
            terms=2,
            csf_inline_scales=True,
        )
        == 85_248
    )
    assert a4_prefill_csf_inline_fits_smem(
        tokens=384,
        topk=2,
        num_experts=12,
        hidden_size=73728,
        intermediate_size=192,
        terms=2,
    )
    assert not a4_prefill_csf_inline_fits_smem(
        tokens=512,
        topk=2,
        num_experts=12,
        hidden_size=73728,
        intermediate_size=192,
        terms=2,
    )

    for dev in (SM121, SM120):
        for effort in ("off", "default", "audit"):
            q = _make_query(
                quant_mode="w4a16",
                source_format="modelopt_nvfp4",
                activation="silu",
                w4a16_weight_layout="packed",
                w4a16_scale_format="e4m3_k16",
                num_experts=12,
                hidden_size=73728,
                intermediate_size=192,
                top_k=2,
                num_tokens=384,
                a4_prefill=True,
                csf_inline_scales=True,
                autotune_effort=effort,
                controls={
                    "w4a16_a4_prefill_enabled": True,
                    "w4a16_a4_prefill_terms": 2,
                },
            )
            cfg = _assert_contract_fast(q, dev)
            assert cfg.csf_inline_scales is False
            with pytest.raises(ValueError, match="Inline scales"):
                validate_moe_decode_config(q, replace(cfg, csf_inline_scales=True), dev)
            for choice in TUNING.choices(q, dev):
                cand = (
                    choice[0] if isinstance(choice[0], MoeDecodeConfig) else choice[1]
                )
                assert cand.csf_inline_scales is False


def test_prefill_a4_config_is_cutlass_free_and_matches_kernel_smem() -> None:
    """prefill_a4_config stays cutlass-free on CPU and matches A4PackedPrefillGemm.shared_bytes."""
    import ast
    from pathlib import Path

    from b12x.moe._shared.kernels.w4a16 import prefill_a4_config

    tree = ast.parse(Path(prefill_a4_config.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not any(
        mod.startswith(("cutlass", "cuda", "b12x.moe._shared.kernels.w4a16.kernel"))
        for mod in imported
    )

    try:
        from b12x.moe._shared.kernels.w4a16.prefill_a4 import A4PackedPrefillGemm
    except ImportError:
        return

    for phase in ("fc1", "fc2"):
        for hidden_size, intermediate_size in ((4096, 192), (4096, 256), (73728, 192)):
            for block_m in (64, 128):
                for terms in (1, 2):
                    for csf_inline in (False, True):
                        for fused_sum in (False, True):
                            if phase == "fc1" and fused_sum:
                                continue
                            kernel = A4PackedPrefillGemm(
                                phase=phase,
                                hidden_size=hidden_size,
                                intermediate_size=intermediate_size,
                                top_k=2,
                                terms=terms,
                                block_m=block_m,
                                csf_inline_scales=csf_inline,
                                num_experts=8 if csf_inline else 0,
                                fused_topk_sum=fused_sum,
                            )
                            assert kernel.shared_bytes == (
                                prefill_a4_config.a4_prefill_shared_bytes(
                                    phase,
                                    hidden_size=hidden_size,
                                    intermediate_size=intermediate_size,
                                    block_m=block_m,
                                    terms=terms,
                                    csf_inline_scales=csf_inline,
                                    fused_topk_sum=fused_sum,
                                )
                            )
