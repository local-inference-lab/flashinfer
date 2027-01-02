# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests and CUDA live tuning/parity tests for BVT v3.3 PAIR8K."""

from __future__ import annotations

import os
import pytest
import torch

from b12x.moe import fused_moe
from b12x.moe._shared.p8.bvt33.tuning import (
    BVT33_BACKEND,
    BVT33_TUNING,
    Bvt33LaunchConfig,
    Bvt33Query,
    _bvt33_equivalence_key,
    bvt33_launch_spec,
)
from b12x.moe.fused_moe.trellismx_p8 import (
    P8LaunchConfig,
    prepare_trellismx_bvt32_experts,
)
from b12x.preparation import (
    AutotuneEffort,
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
    limit_active_sm_count,
)
from b12x.tools.tuning_ledger import load_records as load_ledger_records


_SM121_40 = DeviceIdentity(
    vendor="nvidia", compute_capability=(12, 1), sm_count=40, product_name="gb10-40"
)
_SM121_48 = DeviceIdentity(
    vendor="nvidia", compute_capability=(12, 1), sm_count=48, product_name="gb10-48"
)
_SM120_170 = DeviceIdentity(
    vendor="nvidia", compute_capability=(12, 0), sm_count=170, product_name="rtx5090"
)
_SM120_188 = DeviceIdentity(
    vendor="nvidia", compute_capability=(12, 0), sm_count=188, product_name="gb202"
)


def _query(
    tokens: int,
    *,
    effort: str = AutotuneEffort.DEFAULT.value,
    top_k: int = 6,
    deterministic_prefill: bool = False,
    **kwargs,
) -> Bvt33Query:
    return Bvt33Query(
        backend=BVT33_BACKEND,
        package="b12x.bvt33",
        options="default",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=top_k,
        num_tokens=tokens,
        rate_set=("r200", "r250", "r300", "r350", "r400"),
        deterministic_prefill=deterministic_prefill,
        autotune_effort=effort,
        **kwargs,
    )


def test_bvt33_tuning_contract_schema_and_defaults() -> None:
    assert BVT33_TUNING.component_id == "moe.decode"
    assert BVT33_TUNING.config_fields == frozenset(
        {"backend", "arm", "use_noalloc", "m16_w2_schedule"}
    )

    for dev in (_SM121_40, _SM121_48, _SM120_170, _SM120_188):
        for tokens in (1, 2, 4, 8, 16, 32, 128, 512, 1024, 2048, 4096):
            q = _query(tokens)
            BVT33_TUNING.validate_query(q, dev)
            default_cfg = BVT33_TUNING.default_config(q, dev)
            BVT33_TUNING.validate_config(q, default_cfg, dev)
            round_trip = Bvt33LaunchConfig.from_config(default_cfg.to_dict())
            assert round_trip == default_cfg

            choices = [cfg for _, cfg in BVT33_TUNING.choices(q, dev)]
            assert len(choices) >= 2
            assert default_cfg in choices
            for cfg in choices:
                BVT33_TUNING.validate_config(q, cfg, dev)

    assert BVT33_TUNING.default_config(_query(4096), _SM121_40).arm == "ws_fp16"
    assert BVT33_TUNING.default_config(_query(4096), _SM121_48).arm == "ws_fp16"
    assert BVT33_TUNING.default_config(_query(4096), _SM120_188).arm == "ws_f32"

    for dev in (_SM121_40, _SM121_48, _SM120_170, _SM120_188):
        c4096 = {cfg for _, cfg in BVT33_TUNING.choices(_query(4096), dev)}
        assert c4096 == {
            Bvt33LaunchConfig(arm="ws_fp16", use_noalloc=False),
            Bvt33LaunchConfig(arm="ws_fp16", use_noalloc=True),
            Bvt33LaunchConfig(arm="ws_f32", use_noalloc=False),
            Bvt33LaunchConfig(arm="ws_f32", use_noalloc=True),
        }

    c16_def = [
        cfg
        for _, cfg in BVT33_TUNING.choices(
            _query(16, effort=AutotuneEffort.DEFAULT.value), _SM121_48
        )
    ]
    c16_aud = [
        cfg
        for _, cfg in BVT33_TUNING.choices(
            _query(16, effort=AutotuneEffort.AUDIT.value), _SM121_48
        )
    ]
    assert all(not c.use_noalloc for c in c16_def)
    assert any(c.use_noalloc for c in c16_aud)
    assert len(c16_aud) == 2 * len(c16_def)


@pytest.mark.parametrize(
    ("tile_layout", "sign_xor_mode", "allowed"),
    [
        ("n16k128", "pair_msb", True),
        ("hyb_4x32", "hash_msb_d2", False),
        ("hyb_n32k64", "hash_msb_d2", False),
    ],
)
def test_bvt33_dec_n8_is_only_offered_for_n16k128(
    tile_layout: str, sign_xor_mode: str, allowed: bool
) -> None:
    for dev in (_SM121_48, _SM120_188):
        for effort in (AutotuneEffort.DEFAULT.value, AutotuneEffort.AUDIT.value):
            for tokens in (1, 2, 4, 16):
                q = _query(
                    tokens,
                    effort=effort,
                    tile_layout=tile_layout,
                    sign_xor_mode=sign_xor_mode,
                )
                arms = {cfg.arm for _, cfg in BVT33_TUNING.choices(q, dev)}
                assert "dec_n16" in arms
                assert ("dec_n8" in arms) is allowed
                assert BVT33_TUNING.default_config(q, dev).arm in arms
                config = Bvt33LaunchConfig(arm="dec_n8")
                if allowed:
                    BVT33_TUNING.validate_config(q, config, dev)
                else:
                    with pytest.raises(ValueError, match="dec_n8"):
                        BVT33_TUNING.validate_config(q, config, dev)


def test_bvt33_tuning_validation_rejects_illegal_configs() -> None:
    with pytest.raises(ValueError, match="routed"):
        BVT33_TUNING.validate_config(
            _query(64), Bvt33LaunchConfig(arm="dec_n8"), _SM121_48
        )
    with pytest.raises(ValueError, match="m16_w2_schedule"):
        Bvt33LaunchConfig(arm="ws_fp16", m16_w2_schedule="5c96r")
    with pytest.raises(ValueError, match="unsupported BVT33 backend"):
        Bvt33LaunchConfig(backend="wrong")
    with pytest.raises(TypeError, match="use_noalloc"):
        Bvt33LaunchConfig.from_config({"use_noalloc": "false"})
    with pytest.raises(ValueError, match="deterministic_prefill"):
        BVT33_TUNING.validate_config(
            _query(4096, deterministic_prefill=True),
            Bvt33LaunchConfig(arm="ws_f32"),
            _SM120_188,
        )


def test_bvt33_launch_spec_accepts_legacy_p8_config_gracefully() -> None:
    from b12x.moe._shared.p8.bvt33.runtime import Bvt33ProgramSpec

    base = Bvt33ProgramSpec(experts=384, hidden=5120, intermediate=1152, topk=6)
    assert bvt33_launch_spec(base, None) is base
    assert bvt33_launch_spec(base, P8LaunchConfig()) is base
    with pytest.raises(TypeError, match="BVT33 config"):
        bvt33_launch_spec(base, {"arm": "ws_fp16"})
    with pytest.raises(TypeError, match="BVT33 config"):
        bvt33_launch_spec(base, "ws_fp16")
    tuned = bvt33_launch_spec(base, Bvt33LaunchConfig(arm="ws_fp16", use_noalloc=True))
    assert tuned.arm == "ws_fp16"
    assert tuned.route_out_fp16 is True
    assert tuned.use_noalloc is True
    tuned_m16 = bvt33_launch_spec(
        base, Bvt33LaunchConfig(arm="m16_4w", m16_w2_schedule="4c96r")
    )
    assert tuned_m16.m16_w2_ctas_per_sm == 4
    assert tuned_m16.m16_w2_max_regs == 96


def _make_synthetic_bvt33_runtime(
    device: torch.device,
    *,
    E: int = 32,
    H: int = 1024,
    I: int = 512,
    K: int = 6,
    **kwargs,
):
    from b12x.moe._shared.p8.bvt33.lut import build_canonical_pair8k_u16
    from b12x.moe._shared.p8.bvt33.runtime import Bvt33Pair8kNativeTPMoE

    torch.manual_seed(123)
    r_pool = torch.tensor([1, 3, 5, 6, 7], dtype=torch.int32)
    w1_rates = r_pool[torch.arange(E) % len(r_pool)]
    w2_rates = r_pool[(torch.arange(E) + 2) % len(r_pool)]

    def build_w(rows: int, cols: int, rates: torch.Tensor):
        offs = [0]
        for r in rates.tolist():
            bpg = {1: 4, 3: 5, 5: 6, 6: 7, 7: 8}[r]
            offs.append(offs[-1] + rows * (cols // 16) * bpg)
        codes = torch.randint(0, 256, (offs[-1],), dtype=torch.uint8, device=device)
        scales = torch.randn((E, rows), dtype=torch.float16, device=device) * 0.05
        return (
            codes,
            torch.tensor(offs[:-1], dtype=torch.int64, device=device),
            rates.to(device),
            scales,
        )

    w1c, w1o, w1r, w1s = build_w(2 * I, H, w1_rates)
    w2c, w2o, w2r, w2s = build_w(H, I, w2_rates)
    tensors = {
        "w1_codes": w1c,
        "w1_expert_offsets": w1o,
        "w1_expert_rates": w1r,
        "w1_row_scales": w1s,
        "w2_codes": w2c,
        "w2_expert_offsets": w2o,
        "w2_expert_rates": w2r,
        "w2_row_scales": w2s,
        "pair8k_lut_u16": torch.from_numpy(build_canonical_pair8k_u16().copy()).to(
            device
        ),
    }
    meta = {"num_experts": str(E), "apply_h128_in": "1", "apply_h128_mid": "1"}
    return Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=1,
        device=device,
        topk=K,
        hidden=H,
        intermediate=I,
        **kwargs,
    )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU",
)
@pytest.mark.parametrize("sm_limit", [None, 40])
def test_bvt33_wsfc2_swizzle_and_arms_parity_cuda(sm_limit: int | None) -> None:
    """Verify bit-exact WsFc2 epilogue swizzle and cross-arm parity across 40 & 48 SMs."""
    ctx = limit_active_sm_count(sm_limit) if sm_limit is not None else None
    if ctx is not None:
        ctx.__enter__()
    try:
        dev = torch.device("cuda:0")
        E, H, I, K = 32, 1024, 512, 6
        rt = _make_synthetic_bvt33_runtime(dev, E=E, H=H, I=I, K=K)

        M = 2048
        torch.manual_seed(7)
        x = torch.randn((M, H), dtype=torch.bfloat16, device=dev) * 0.2
        ids = torch.randint(0, E, (M, K), dtype=torch.int32, device=dev)
        ids[:400, 0] = 0
        ids[400:800, 0] = 1
        ids[1500:, :] = -1
        wts = torch.rand((M, K), dtype=torch.float32, device=dev)
        wts = wts / wts.sum(dim=-1, keepdim=True)

        cfg_m16 = Bvt33LaunchConfig(arm="m16_4w", m16_w2_schedule="4c96r")
        cfg_ws_fp16 = Bvt33LaunchConfig(arm="ws_fp16", use_noalloc=False)
        cfg_ws_fp16_na = Bvt33LaunchConfig(arm="ws_fp16", use_noalloc=True)
        cfg_ws_f32 = Bvt33LaunchConfig(arm="ws_f32", use_noalloc=False)

        max_nb = max(
            rt.scratch_specs(dev, M, config=c)[0].nbytes
            for c in (cfg_m16, cfg_ws_fp16, cfg_ws_fp16_na, cfg_ws_f32)
        )
        scratch = torch.empty((max_nb,), dtype=torch.uint8, device=dev)

        def run_poisoned(cfg: Bvt33LaunchConfig) -> torch.Tensor:
            scratch.view(torch.uint16).fill_(0x7FFF)
            out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
            rt(x, wts, ids, out, scratch=scratch, config=cfg)
            torch.cuda.synchronize()
            return out

        out_m16 = run_poisoned(cfg_m16)
        out_ws_fp16 = run_poisoned(cfg_ws_fp16)
        out_ws_fp16_na = run_poisoned(cfg_ws_fp16_na)
        out_ws_f32 = run_poisoned(cfg_ws_f32)

        assert torch.isfinite(out_ws_fp16).all()
        assert torch.isfinite(out_ws_f32).all()
        assert (out_ws_fp16[1500:] == 0).all()
        assert (out_ws_f32[1500:] == 0).all()
        assert torch.equal(out_m16, out_ws_fp16)
        assert torch.equal(out_ws_fp16, out_ws_fp16_na)
        rel_l2 = float(
            (out_ws_f32.float() - out_ws_fp16.float()).norm()
            / out_ws_fp16.float().norm().clamp(min=1e-6)
        )
        assert rel_l2 < 2e-3, f"ws_f32 vs ws_fp16 rel_l2 too high: {rel_l2}"
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU",
)
def test_bvt33_plan_p8_execution_live_tuning_cuda(tmp_path) -> None:
    """Exercise PreparationSession live tuning race on BVT33 across decode and prefill."""
    dev = torch.device("cuda:0")
    E, H, I, K = 32, 1024, 512, 6
    rt = _make_synthetic_bvt33_runtime(dev, E=E, H=H, I=I, K=K)
    experts = prepare_trellismx_bvt32_experts(
        rt,
        metadata={"num_experts": E, "hidden_size": H, "intermediate_size": I},
        top_k=K,
    )

    for M in (16, 2048):
        plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(
                max_tokens=M, top_k=K, route_num_experts=0, warmup_token_counts=()
            ),
        )
        assert plan.contract is BVT33_TUNING
        torch.manual_seed(M)
        x = torch.randn((M, H), dtype=torch.bfloat16, device=dev) * 0.2
        ids = torch.randint(0, E, (M, K), dtype=torch.int32, device=dev)
        wts = torch.full((M, K), 1.0 / K, dtype=torch.float32, device=dev)

        def make_call(state, _x=x, _ids=ids, _wts=wts, _M=M):
            scratch = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=dev)
                for spec in state.scratch.scratch_specs()
            )
            out = torch.full((_M, H), float("nan"), dtype=torch.bfloat16, device=dev)
            binding = state.bind(
                a=_x,
                topk_ids=_ids,
                topk_weights=_wts,
                output=out,
                scratch=scratch,
                input_scales_static=True,
            )
            return PreparedCall(
                run=binding.run,
                output=binding.output,
                produce=lambda: None,
                benchmark_producers=(),
            )

        cache_dir = tmp_path / f"bvt33_race_{M}"
        with PreparationSession(
            device=dev, autotune=True, compile_workers=0, cache_dir=cache_dir
        ) as session:
            result = session.prepare(
                (
                    plan.request(
                        name=f"bvt33-race-{M}",
                        prepare_call=make_call,
                        benchmark_call=make_call,
                    ),
                )
            )
            assert result.cache_hits == 0
            assert result.benchmarked_candidates >= 4
            assert isinstance(plan.selection.config, Bvt33LaunchConfig)

            (record,) = [
                item
                for item in load_ledger_records(cache_dir)
                if item["request"] == f"bvt33-race-{M}"
            ]
            assert record["rejected"] == []
            assert record["coverage"]["measured_count"] == result.benchmarked_candidates

            # Execute winning prepared plan through public fused_moe.bind/run and verify parity
            win_scratch = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=dev)
                for spec in plan.scratch_specs()
            )
            win_out = torch.full((M, H), float("nan"), dtype=torch.bfloat16, device=dev)
            binding = fused_moe.bind(
                plan,
                a=x,
                topk_ids=ids,
                topk_weights=wts,
                output=win_out,
                scratch=win_scratch,
                input_scales_static=True,
            )
            fused_moe.run(binding=binding)
            torch.cuda.synchronize()
            assert torch.isfinite(win_out).all()

            ref_nb = rt.scratch_specs(dev, M, config=Bvt33LaunchConfig(arm="m16_4w"))[
                0
            ].nbytes
            ref_scratch = torch.empty((ref_nb,), dtype=torch.uint8, device=dev)
            ref = torch.empty_like(win_out)
            rt(
                x,
                wts,
                ids,
                ref,
                scratch=ref_scratch,
                config=Bvt33LaunchConfig(arm="m16_4w"),
            )
            torch.cuda.synchronize()
            rel_l2 = float(
                (win_out.float() - ref.float()).norm()
                / ref.float().norm().clamp(min=1e-6)
            )
            win_arm = plan.selection.config.arm
            if win_arm in ("dec_n8", "dec_n16"):
                # Regime 0 retains FP16 intermediates while m16_4w quantizes to E4M3 (~2.7% rel_l2, cos > 0.999)
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        win_out.float().flatten(), ref.float().flatten(), dim=0
                    )
                )
                assert rel_l2 < 5e-2 and cos > 0.998, (
                    f"M={M} winner={plan.selection.config} rel_l2={rel_l2} cos={cos}"
                )
            elif win_arm == "m16_8w":
                assert rel_l2 < 1e-2, (
                    f"M={M} winner={plan.selection.config} rel_l2={rel_l2}"
                )
            else:
                assert rel_l2 < 2e-3, (
                    f"M={M} winner={plan.selection.config} rel_l2={rel_l2}"
                )


def test_bvt33_tuning_default_in_choices_across_topk_and_efforts() -> None:
    for tile_layout in ("n16k128", "hyb_4x32", "hyb_n32k64"):
        for dev in (None, _SM121_40, _SM121_48, _SM120_170, _SM120_188):
            for top_k in (1, 2, 4, 6, 8, 16, 20, 32, 64):
                for deterministic_prefill in (False, True):
                    for effort in (
                        AutotuneEffort.OFF.value,
                        AutotuneEffort.DEFAULT.value,
                        AutotuneEffort.AUDIT.value,
                    ):
                        for tokens in (
                            1,
                            2,
                            3,
                            4,
                            8,
                            16,
                            17,
                            24,
                            32,
                            64,
                            256,
                            512,
                            1024,
                            2048,
                            4096,
                        ):
                            q = _query(
                                tokens,
                                effort=effort,
                                top_k=top_k,
                                deterministic_prefill=deterministic_prefill,
                                tile_layout=tile_layout,
                            )
                            default_cfg = BVT33_TUNING.default_config(q, dev)
                            BVT33_TUNING.validate_config(q, default_cfg, dev)
                            choices = [cfg for _, cfg in BVT33_TUNING.choices(q, dev)]
                            assert default_cfg in choices, (
                                tile_layout,
                                dev,
                                top_k,
                                deterministic_prefill,
                                effort,
                                tokens,
                                default_cfg,
                                choices,
                            )
                            if deterministic_prefill:
                                assert all(c.arm != "ws_f32" for c in choices)

    # Explicitly verify compact/SM121 hyb_n32k64 at tokens <= 2, 24 < routed <= 32
    # resolves under AutotuneEffort.OFF without ValueError and exposes both m16_4w and dec_n16.
    for dev in (_SM121_40, _SM121_48):
        for tokens, top_k in ((1, 32), (2, 16)):
            q_off = _query(
                tokens,
                effort=AutotuneEffort.OFF.value,
                top_k=top_k,
                tile_layout="hyb_n32k64",
                sign_xor_mode="hash_msb_d2",
            )
            default_cfg = BVT33_TUNING.default_config(q_off, dev)
            assert default_cfg.arm == "m16_4w"
            choices_off = [cfg for _, cfg in BVT33_TUNING.choices(q_off, dev)]
            assert choices_off == [default_cfg]
            q_def = _query(
                tokens,
                effort=AutotuneEffort.DEFAULT.value,
                top_k=top_k,
                tile_layout="hyb_n32k64",
                sign_xor_mode="hash_msb_d2",
            )
            arms_def = {cfg.arm for _, cfg in BVT33_TUNING.choices(q_def, dev)}
            assert {"dec_n16", "m16_4w"} <= arms_def


def test_bvt33_query_distinguishes_all_compile_and_dispatch_spec_fields() -> None:
    base = _query(2048)
    base_enc = BVT33_TUNING.encode_query(base)
    for field_name, alt_value in (
        ("dec_w1_pre_expand_x", True),
        ("regime0_max_r", 32),
        ("regime1_max_m", 512),
        ("m16_w1_4w_min_m", 16),
        ("route_out_fp16", True),
        ("deterministic_prefill", True),
        ("tile_layout", "hyb_n32k64"),
        ("sign_xor_mode", "hash_msb_d2"),
        ("lut_entries", 2048),
        ("per_rate_lut", True),
        ("rate_s_bits_packed", 0x89AABB),
        ("gated", False),
        ("clamp_scale", 0.0),
        ("external_stream_pool", True),
        ("num_atoms", 2),
        ("dual_atom_max_m", 8),
    ):
        alt = Bvt33Query(**{**base_enc, field_name: alt_value})
        assert BVT33_TUNING.encode_query(alt) != base_enc

    # Validate new multi-atom/external-pool query fields.
    BVT33_TUNING.validate_query(
        _query(4, tile_layout="hyb_n32k64", num_atoms=2, external_stream_pool=True),
        _SM120_188,
    )
    with pytest.raises(ValueError, match="num_atoms"):
        BVT33_TUNING.validate_query(_query(4, num_atoms=0), _SM120_188)
    with pytest.raises(ValueError, match="divisible"):
        BVT33_TUNING.validate_query(
            Bvt33Query(**{**base_enc, "intermediate_size": 1153, "num_atoms": 2}),
            _SM120_188,
        )
    with pytest.raises(ValueError, match="dual_atom_max_m"):
        BVT33_TUNING.validate_query(_query(4, dual_atom_max_m=0), _SM120_188)
    with pytest.raises(ValueError, match="dual_atom_max_m"):
        BVT33_TUNING.validate_query(_query(4, dual_atom_max_m=129), _SM120_188)
    with pytest.raises(TypeError, match="external_stream_pool"):
        BVT33_TUNING.validate_query(
            _query(4, external_stream_pool="yes"),  # type: ignore[arg-type]
            _SM120_188,
        )

    # Dual-atom hyb_n32k64 at 1 <= M <= dual_atom_max_m resolves auto -> dec_n16
    # and keeps dec_n16 in choices even when dual_atom_max_m > 16.
    q_dual = _query(
        4,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        num_atoms=2,
        external_stream_pool=True,
        dual_atom_max_m=4,
    )
    for dev in (_SM121_48, _SM120_188):
        cfg_d = BVT33_TUNING.default_config(q_dual, dev)
        assert cfg_d.arm == "dec_n16"
        assert (
            _bvt33_equivalence_key(q_dual, dev, Bvt33LaunchConfig(arm="auto"))["arm"]
            == "dec_n16"
        )
        assert cfg_d in [c for _, c in BVT33_TUNING.choices(q_dual, dev)]

    # Verify _bvt33_runtime_auto_arms_for_compact uses inter_local (intermediate_size // num_atoms)
    # when crossing the 128 MiB L2 weight budget threshold in bvt33_chunk_tokens.
    from b12x.moe._shared.p8.bvt33.tuning import _bvt33_runtime_auto_arms_for_compact

    # E=64, H=4096, inter_local=512, gated=True -> est_atom = 120 MiB (<=128 MiB -> chunk=2048);
    # total_inter=1024 -> est_total = 240 MiB (>128 MiB -> chunk=8192).
    # At num_tokens=2050, chunk=2048 produces remainder 2 (dec_n16), whereas chunk=8192 does not.
    q_l2_multi = Bvt33Query(
        backend=BVT33_BACKEND,
        package="b12x.bvt33",
        options="default",
        num_experts=64,
        hidden_size=4096,
        intermediate_size=1024,
        top_k=6,
        num_tokens=2050,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        num_atoms=2,
    )
    assert _bvt33_runtime_auto_arms_for_compact(q_l2_multi, compact_sm=False) == (
        "ws_f32",
        "dec_n16",
    )

    # Multi-chunk batches delegate to per-atom __call__, so remainder chunks must NOT be
    # classified as dual-atom dec_n16 when rem * top_k > compact eff_regime0_max_r (24).
    q_l2_rem_m16 = Bvt33Query(
        backend=BVT33_BACKEND,
        package="b12x.bvt33",
        options="default",
        num_experts=64,
        hidden_size=4096,
        intermediate_size=1024,
        top_k=8,
        num_tokens=2052,  # 2048 + rem=4 (4*8=32 > 24 on SM121)
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        num_atoms=2,
        dual_atom_max_m=4,
    )
    assert _bvt33_runtime_auto_arms_for_compact(q_l2_rem_m16, compact_sm=True) == (
        "ws_f32",
        "m16_4w",
    )

    # Verify hyb_n32k64 defaults: use_noalloc=True and m16_w1_4w_min_m=48 (valid & in DEFAULT choices)
    q_hyb = _query(32, tile_layout="hyb_n32k64", sign_xor_mode="hash_msb_d2")
    assert q_hyb.m16_w1_4w_min_m == 48
    for dev in (_SM121_48, _SM120_188):
        cfg_hyb = BVT33_TUNING.default_config(q_hyb, dev)
        assert cfg_hyb.use_noalloc is True
        assert cfg_hyb.arm == "m16_8w"
        hyb_choices = [cfg for _, cfg in BVT33_TUNING.choices(q_hyb, dev)]
        assert cfg_hyb in hyb_choices


def test_bvt33_compile_programs_gates_need_prefill_without_cross_spec_bleed(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from b12x.moe._shared.p8.bvt33 import runtime as bvt33_rt

    recorded: list[tuple[str, bool]] = []

    def fake_compile_bundle(*args, need_prefill: bool, **kwargs):
        del args, kwargs
        recorded.append(("bundle", bool(need_prefill)))
        return SimpleNamespace(ws_fc1=(object() if need_prefill else None))

    monkeypatch.setattr(bvt33_rt, "_compile_bvt33_bundle", fake_compile_bundle)

    base = bvt33_rt.Bvt33ProgramSpec(
        experts=384, hidden=5120, intermediate=1152, topk=6
    )
    # Explicit Regime-1 arm at M=2048 must NOT compile Regime-2 prefill kernels.
    bvt33_rt.compile_bvt33_programs(
        bvt33_launch_spec(base, Bvt33LaunchConfig(arm="m16_4w")), 2048
    )
    assert recorded[-1] == ("bundle", False)
    # arm="auto" at M=2048 MUST still compile Regime-2 prefill kernels.
    bvt33_rt.compile_bvt33_programs(base, 2048)
    assert recorded[-1] == ("bundle", True)

    # _require_programs must not bleed a prior prefill compile into a later decode-only miss.
    rt = object.__new__(bvt33_rt.Bvt33Pair8kNativeTPMoE)
    rt.experts = 384
    rt.hidden = 5120
    rt.intermediate = 1152
    rt.topk = 6
    rt.n_sms = 48
    rt.apply_h128_in = True
    rt.apply_h128_mid = True
    rt.gated = True
    rt.activation = "silu"
    rt.clamp_scale = 10.0
    rt.lut_entries = 4096
    rt.per_rate_lut = False
    rt.sign_xor_mode = "pair_msb"
    rt.tile_layout = "n16k128"
    rt.rate_s_bits_packed = 0x89ABBB
    rt.use_pdl = True
    rt.use_noalloc = False
    rt.dec_w1_pre_expand_x = False
    rt.m16_w2_ctas_per_sm = 6
    rt.m16_w2_max_regs = 80
    rt.regime0_max_r = 48
    rt.regime1_max_m = 1024
    rt.m16_w1_4w_min_m = 32
    rt.route_out_fp16 = False
    rt.deterministic_prefill = False
    rt.device = torch.device("cpu")
    rt._compiled_by_spec = {}

    rt._require_programs(
        4096, spec=bvt33_launch_spec(base, Bvt33LaunchConfig(arm="ws_fp16"))
    )
    assert recorded[-1] == ("bundle", True)
    rt._require_programs(
        16,
        spec=bvt33_launch_spec(base, Bvt33LaunchConfig(arm="dec_n8", use_noalloc=True)),
    )
    assert recorded[-1] == ("bundle", False)


def test_bvt33_tuning_query_validation_bounds(monkeypatch) -> None:
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt

    # Valid boundary thresholds matching Bvt33Pair8kNativeTPMoE runtime semantics.
    for kwargs in (
        {"regime0_max_r": 0},
        {"regime0_max_r": 128},
        {"regime1_max_m": 128},
        {"m16_w1_4w_min_m": 0},
        {"regime0_max_r": 0, "regime1_max_m": 128, "m16_w1_4w_min_m": 0},
    ):
        BVT33_TUNING.validate_query(_query(16, **kwargs), _SM121_48)

    # Out-of-range thresholds are rejected with clear messages.
    for match, kwargs in (
        ("regime0_max_r", {"regime0_max_r": -1}),
        ("regime0_max_r", {"regime0_max_r": 129}),
        ("regime1_max_m", {"regime1_max_m": 0}),
        ("regime1_max_m", {"regime1_max_m": 127}),
        ("m16_w1_4w_min_m", {"m16_w1_4w_min_m": -1}),
    ):
        with pytest.raises(ValueError, match=match):
            BVT33_TUNING.validate_query(_query(16, **kwargs), _SM121_48)

    # Runtime constructor accepts the same inclusive lower boundaries and rejects < 128.
    monkeypatch.setattr(bvt33_rt, "get_visible_sm_count", lambda _dev: 48)
    cpu = torch.device("cpu")
    rt_edge = _make_synthetic_bvt33_runtime(
        cpu, regime0_max_r=0, regime1_max_m=128, m16_w1_4w_min_m=0
    )
    assert rt_edge.regime0_max_r == 0
    assert rt_edge.regime1_max_m == 128
    assert rt_edge.m16_w1_4w_min_m == 0
    with pytest.raises(ValueError, match="regime1_max_m"):
        _make_synthetic_bvt33_runtime(cpu, regime1_max_m=127)


def test_bvt33_equivalence_key_matches_runtime_auto_dispatch(monkeypatch) -> None:
    import contextlib
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt
    from b12x.moe._shared.p8.bvt33.runtime import Bvt33CompiledPrograms

    # Reproduced compact SM121 R=36 (M=6, K=6) case: runtime launches dec_w1_n16, not m16_8w.
    q6 = _query(6, top_k=6)
    for dev in (_SM121_40, _SM121_48):
        assert _bvt33_equivalence_key(
            q6, dev, Bvt33LaunchConfig(arm="auto")
        ) == _bvt33_equivalence_key(q6, dev, Bvt33LaunchConfig(arm="dec_n16"))
        assert _bvt33_equivalence_key(
            q6, dev, Bvt33LaunchConfig(arm="auto")
        ) != _bvt33_equivalence_key(q6, dev, Bvt33LaunchConfig(arm="m16_8w"))
        assert _bvt33_equivalence_key(
            q6, dev, Bvt33LaunchConfig(arm="auto", m16_w2_schedule="4c96r")
        ) == _bvt33_equivalence_key(q6, dev, Bvt33LaunchConfig(arm="dec_n16"))

    # Dispatch-affecting query fields control arm='auto' equivalence.
    q6_r32 = _query(6, top_k=6, regime0_max_r=32)
    assert _bvt33_equivalence_key(
        q6_r32, _SM121_48, Bvt33LaunchConfig(arm="auto", m16_w2_schedule="4c96r")
    ) == _bvt33_equivalence_key(
        q6_r32, _SM121_48, Bvt33LaunchConfig(arm="m16_8w", m16_w2_schedule="4c96r")
    )
    assert _bvt33_equivalence_key(
        _query(6, top_k=6, regime0_max_r=0, m16_w1_4w_min_m=0),
        _SM121_48,
        Bvt33LaunchConfig(arm="auto"),
    ) == _bvt33_equivalence_key(
        _query(6, top_k=6, regime0_max_r=0, m16_w1_4w_min_m=0),
        _SM121_48,
        Bvt33LaunchConfig(arm="m16_4w"),
    )
    assert _bvt33_equivalence_key(
        _query(20, top_k=6, regime0_max_r=128),
        _SM121_48,
        Bvt33LaunchConfig(arm="auto"),
    ) == _bvt33_equivalence_key(
        _query(20, top_k=6, regime0_max_r=128),
        _SM121_48,
        Bvt33LaunchConfig(arm="dec_n16"),
    )
    assert _bvt33_equivalence_key(
        _query(600, top_k=6, regime1_max_m=512, route_out_fp16=True),
        _SM120_188,
        Bvt33LaunchConfig(arm="auto"),
    ) == _bvt33_equivalence_key(
        _query(600, top_k=6, regime1_max_m=512, route_out_fp16=True),
        _SM120_188,
        Bvt33LaunchConfig(arm="ws_fp16"),
    )
    assert _bvt33_equivalence_key(
        _query(600, top_k=6, regime1_max_m=512, route_out_fp16=False),
        _SM121_48,
        Bvt33LaunchConfig(arm="auto"),
    ) == _bvt33_equivalence_key(
        _query(600, top_k=6, regime1_max_m=512, route_out_fp16=False),
        _SM121_48,
        Bvt33LaunchConfig(arm="ws_f32"),
    )
    assert _bvt33_equivalence_key(
        _query(2048, top_k=6, deterministic_prefill=True, route_out_fp16=False),
        _SM120_188,
        Bvt33LaunchConfig(arm="auto"),
    ) == _bvt33_equivalence_key(
        _query(2048, top_k=6, deterministic_prefill=True, route_out_fp16=False),
        _SM120_188,
        Bvt33LaunchConfig(arm="m16_4w"),
    )
    assert _bvt33_equivalence_key(
        _query(2048, top_k=6, deterministic_prefill=True, route_out_fp16=True),
        _SM121_48,
        Bvt33LaunchConfig(arm="auto"),
    ) == _bvt33_equivalence_key(
        _query(2048, top_k=6, deterministic_prefill=True, route_out_fp16=True),
        _SM121_48,
        Bvt33LaunchConfig(arm="ws_fp16"),
    )

    # Mixed-chunk executions stay distinct from uniform single-arm configs.
    q_mix_ws_dec = _query(8196, top_k=6, route_out_fp16=True)
    ek_ws_dec = _bvt33_equivalence_key(
        q_mix_ws_dec, _SM121_48, Bvt33LaunchConfig(arm="auto", m16_w2_schedule="4c96r")
    )
    assert ek_ws_dec["arm"] == "auto"
    assert ek_ws_dec["m16_w2_schedule"] == "6c80r"
    assert ek_ws_dec != _bvt33_equivalence_key(
        q_mix_ws_dec, _SM121_48, Bvt33LaunchConfig(arm="ws_fp16")
    )

    q_mix_ws_m16 = _query(8224, top_k=6, route_out_fp16=True)
    ek_ws_m16_4c = _bvt33_equivalence_key(
        q_mix_ws_m16, _SM121_48, Bvt33LaunchConfig(arm="auto", m16_w2_schedule="4c96r")
    )
    ek_ws_m16_6c = _bvt33_equivalence_key(
        q_mix_ws_m16, _SM121_48, Bvt33LaunchConfig(arm="auto", m16_w2_schedule="6c80r")
    )
    assert ek_ws_m16_4c["arm"] == "auto"
    assert ek_ws_m16_4c["m16_w2_schedule"] == "4c96r"
    assert ek_ws_m16_4c != ek_ws_m16_6c

    q_mix_det = _query(1028, top_k=6, deterministic_prefill=True, route_out_fp16=False)
    ek_det_4c = _bvt33_equivalence_key(
        q_mix_det, _SM121_48, Bvt33LaunchConfig(arm="auto", m16_w2_schedule="4c96r")
    )
    ek_det_6c = _bvt33_equivalence_key(
        q_mix_det, _SM121_48, Bvt33LaunchConfig(arm="auto", m16_w2_schedule="6c80r")
    )
    assert ek_det_4c["arm"] == "auto"
    assert ek_det_4c["m16_w2_schedule"] == "4c96r"
    assert ek_det_4c != ek_det_6c
    assert ek_det_6c != _bvt33_equivalence_key(
        q_mix_det, _SM121_48, Bvt33LaunchConfig(arm="m16_4w")
    )

    # Uniform multi-chunk executions still resolve to their concrete arm.
    assert (
        _bvt33_equivalence_key(
            _query(16384, top_k=6, route_out_fp16=True),
            _SM121_48,
            Bvt33LaunchConfig(arm="auto"),
        )["arm"]
        == "ws_fp16"
    )
    assert (
        _bvt33_equivalence_key(
            _query(10000, top_k=6, route_out_fp16=False),
            _SM120_188,
            Bvt33LaunchConfig(arm="auto"),
        )["arm"]
        == "ws_f32"
    )

    # Large (>128 MiB weights) DS-4.1 geometry uses 8192-token chunks for ws_f32,
    # so M=3000 runs as a single ws_f32 chunk (uses_m16=False), whereas a small
    # (<=128 MiB) model chunks at 2048 -> 2048 (ws_f32) + 952 (m16_4w) -> arm="auto".
    q_ds41_3000 = _query(
        3000,
        top_k=6,
        route_out_fp16=False,
        regime1_max_m=1024,
    )
    ek_ds41_3000 = _bvt33_equivalence_key(
        q_ds41_3000, _SM120_188, Bvt33LaunchConfig(arm="auto", m16_w2_schedule="4c96r")
    )
    assert ek_ds41_3000["arm"] == "ws_f32"
    assert ek_ds41_3000["m16_w2_schedule"] == "6c80r"
    assert ek_ds41_3000 == _bvt33_equivalence_key(
        q_ds41_3000, _SM120_188, Bvt33LaunchConfig(arm="ws_f32")
    )

    q_small_3000 = Bvt33Query(
        backend=BVT33_BACKEND,
        package="b12x.bvt33",
        options="default",
        num_experts=32,
        hidden_size=1024,
        intermediate_size=512,
        top_k=6,
        num_tokens=3000,
        regime1_max_m=1024,
        route_out_fp16=False,
    )
    ek_small_3000_4c = _bvt33_equivalence_key(
        q_small_3000, _SM120_188, Bvt33LaunchConfig(arm="auto", m16_w2_schedule="4c96r")
    )
    ek_small_3000_6c = _bvt33_equivalence_key(
        q_small_3000, _SM120_188, Bvt33LaunchConfig(arm="auto", m16_w2_schedule="6c80r")
    )
    assert ek_small_3000_4c["arm"] == "auto"
    assert ek_small_3000_4c["m16_w2_schedule"] == "4c96r"
    assert ek_small_3000_4c != ek_small_3000_6c

    # Unknown device stays conservative only when SM-count threshold affects dispatch.
    assert (
        _bvt33_equivalence_key(_query(4, top_k=6), None, Bvt33LaunchConfig(arm="auto"))[
            "arm"
        ]
        == "auto"
    )
    assert (
        _bvt33_equivalence_key(_query(6, top_k=6), None, Bvt33LaunchConfig(arm="auto"))[
            "arm"
        ]
        == "dec_n16"
    )

    # Cross-check actual runtime __call__(..., arm="auto") launches against _bvt33_equivalence_key.
    monkeypatch.setattr(bvt33_rt, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(bvt33_rt, "_ptr", lambda t: t.data_ptr())
    monkeypatch.setattr(bvt33_rt, "Int32", int)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    cpu = torch.device("cpu")
    cases = (
        (_SM121_48, 4, 6, {}),
        (_SM121_48, 6, 6, {}),
        (_SM121_48, 6, 6, {"regime0_max_r": 32}),
        (_SM121_48, 6, 6, {"regime0_max_r": 0, "m16_w1_4w_min_m": 0}),
        (_SM121_48, 12, 6, {}),
        (_SM120_188, 4, 6, {}),
        (_SM120_188, 12, 6, {}),
        (_SM120_188, 16, 6, {}),
        (_SM121_48, 600, 6, {"regime1_max_m": 512, "route_out_fp16": True}),
        (_SM121_48, 2048, 6, {"route_out_fp16": True}),
        (
            _SM120_188,
            2048,
            6,
            {"route_out_fp16": False, "deterministic_prefill": False},
        ),
        (
            _SM120_188,
            2048,
            6,
            {"route_out_fp16": False, "deterministic_prefill": True},
        ),
        (
            _SM121_48,
            1028,
            6,
            {"route_out_fp16": False, "deterministic_prefill": True},
        ),
    )
    for dev, M, K, rt_kwargs in cases:
        monkeypatch.setattr(
            bvt33_rt, "get_visible_sm_count", lambda _dev, _s=dev.sm_count: _s
        )
        rt = _make_synthetic_bvt33_runtime(cpu, E=32, H=1024, I=512, K=K, **rt_kwargs)
        calls: dict[str, int] = {}

        def make_counter(name: str):
            calls[name] = 0

            def _fn(*_a, **_kw):
                calls[name] += 1

            return _fn

        progs = Bvt33CompiledPrograms(
            **{
                fname: make_counter(fname)
                for fname in Bvt33CompiledPrograms.__dataclass_fields__
            }
        )
        rt.install_compiled_programs(
            progs, tokens=M, config=Bvt33LaunchConfig(arm="auto")
        )
        x = torch.zeros((M, 1024), dtype=torch.bfloat16)
        ids = torch.zeros((M, K), dtype=torch.int32)
        wts = torch.full((M, K), 1.0 / K, dtype=torch.float32)
        out = torch.empty((M, 1024), dtype=torch.bfloat16)
        nb = rt.scratch_specs(cpu, M, config=Bvt33LaunchConfig(arm="auto"))[0].nbytes
        scratch = torch.empty((nb,), dtype=torch.uint8)
        rt(x, wts, ids, out, scratch=scratch, config=Bvt33LaunchConfig(arm="auto"))

        q = Bvt33Query(
            backend=BVT33_BACKEND,
            package="b12x.bvt33",
            options="default",
            num_experts=32,
            hidden_size=1024,
            intermediate_size=512,
            top_k=K,
            num_tokens=M,
            dec_w1_pre_expand_x=rt.dec_w1_pre_expand_x,
            regime0_max_r=rt.regime0_max_r,
            regime1_max_m=rt.regime1_max_m,
            m16_w1_4w_min_m=rt.m16_w1_4w_min_m,
            route_out_fp16=rt.route_out_fp16,
            deterministic_prefill=rt.deterministic_prefill,
        )
        expected_arm = _bvt33_equivalence_key(q, dev, Bvt33LaunchConfig(arm="auto"))[
            "arm"
        ]
        if expected_arm == "dec_n8":
            assert calls["dec_w1_n8"] > 0 and calls["dec_w1_n16"] == 0
        elif expected_arm == "dec_n16":
            assert calls["dec_w1_n16"] > 0 and calls["dec_w1_n8"] == 0
        elif expected_arm == "m16_8w":
            assert calls["m16_w1_8w"] > 0 and calls["m16_w1_4w"] == 0
        elif expected_arm == "m16_4w":
            assert calls["m16_w1_4w"] > 0 and calls["m16_w1_8w"] == 0
        elif expected_arm == "ws_fp16":
            assert calls["ws_fc2"] > 0 and calls["zero_f32"] == 0
        elif expected_arm == "ws_f32":
            assert calls["ws_fc2"] > 0 and calls["zero_f32"] > 0
        elif expected_arm == "auto":
            # Mixed-chunk deterministic execution (1024 m16_4w + 4 dec_n8).
            assert calls["m16_w1_4w"] == 1 and calls["dec_w1_n8"] == 1
        else:
            raise AssertionError(f"unexpected arm {expected_arm!r} for {(dev, M, K)}")


def test_bvt33_deterministic_prefill_ws_f32_fails_closed_cpu(monkeypatch) -> None:
    import contextlib
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt
    from b12x.moe._shared.p8.bvt33.runtime import Bvt33CompiledPrograms

    monkeypatch.setattr(bvt33_rt, "get_visible_sm_count", lambda _dev: 48)
    monkeypatch.setattr(bvt33_rt, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(bvt33_rt, "_ptr", lambda t: t.data_ptr())
    monkeypatch.setattr(bvt33_rt, "Int32", int)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    cpu = torch.device("cpu")

    rt = _make_synthetic_bvt33_runtime(
        cpu,
        E=32,
        H=1024,
        I=512,
        K=6,
        deterministic_prefill=True,
        route_out_fp16=False,
    )
    calls: dict[str, int] = {}

    def make_counter(name: str):
        calls[name] = 0

        def _fn(*_a, **_kw):
            calls[name] += 1

        return _fn

    progs = Bvt33CompiledPrograms(
        **{
            fname: make_counter(fname)
            for fname in Bvt33CompiledPrograms.__dataclass_fields__
        }
    )
    M = 2048
    x = torch.zeros((M, 1024), dtype=torch.bfloat16)
    ids = torch.zeros((M, 6), dtype=torch.int32)
    wts = torch.full((M, 6), 1.0 / 6.0, dtype=torch.float32)
    out = torch.empty((M, 1024), dtype=torch.bfloat16)

    cfg_f32 = Bvt33LaunchConfig(arm="ws_f32")
    rt.install_compiled_programs(progs, tokens=M, config=cfg_f32)
    scratch_f32 = torch.empty(
        (rt.scratch_specs(cpu, M, config=cfg_f32)[0].nbytes,), dtype=torch.uint8
    )
    with pytest.raises(ValueError, match="deterministic_prefill"):
        rt(x, wts, ids, out, scratch=scratch_f32, config=cfg_f32)
    assert calls["zero_f32"] == 0 and calls["ws_fc1"] == 0 and calls["ws_fc2"] == 0

    # arm="auto" remains deterministic via 2x1024 Regime-1 chunks without zero_f32.
    cfg_auto = Bvt33LaunchConfig(arm="auto")
    rt.install_compiled_programs(progs, tokens=M, config=cfg_auto)
    scratch_auto = torch.empty(
        (rt.scratch_specs(cpu, M, config=cfg_auto)[0].nbytes,), dtype=torch.uint8
    )
    rt(x, wts, ids, out, scratch=scratch_auto, config=cfg_auto)
    assert (
        calls["zero_f32"] == 0 and calls["m16_w1_4w"] == 2 and calls["reduce_topk"] == 2
    )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU",
)
def test_bvt33_auto_equiv_and_deterministic_ws_f32_fail_closed_cuda() -> None:
    """Verify R=36 auto equiv, runtime boundary thresholds, and fail-closed deterministic ws_f32 on GPU."""
    dev = torch.device("cuda:0")
    rt6 = _make_synthetic_bvt33_runtime(dev)
    props = torch.cuda.get_device_properties(dev)
    dev_id = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(props.major, props.minor),
        sm_count=rt6.n_sms,
        product_name=props.name,
    )
    q6 = Bvt33Query(
        backend=BVT33_BACKEND,
        package="b12x.bvt33",
        options="default",
        num_experts=32,
        hidden_size=1024,
        intermediate_size=512,
        top_k=6,
        num_tokens=6,
        dec_w1_pre_expand_x=rt6.dec_w1_pre_expand_x,
        regime0_max_r=rt6.regime0_max_r,
        regime1_max_m=rt6.regime1_max_m,
        m16_w1_4w_min_m=rt6.m16_w1_4w_min_m,
        route_out_fp16=rt6.route_out_fp16,
        deterministic_prefill=rt6.deterministic_prefill,
    )
    BVT33_TUNING.validate_query(q6, dev_id)
    assert (
        _bvt33_equivalence_key(q6, dev_id, Bvt33LaunchConfig(arm="auto"))["arm"]
        == "dec_n16"
    )

    progs_auto = rt6._require_programs(
        6, spec=rt6.launch_spec(Bvt33LaunchConfig(arm="auto"))
    )
    calls = {"dec_w1_n16": 0, "dec_w1_n8": 0, "m16_w1_8w": 0}
    originals = {k: getattr(progs_auto, k) for k in calls}
    for k, fn in originals.items():

        def make_wrap(name, orig_fn):
            def w(*a, **kw):
                calls[name] += 1
                return orig_fn(*a, **kw)

            return w

        object.__setattr__(progs_auto, k, make_wrap(k, fn))
    torch.manual_seed(7)
    x6 = torch.randn((6, 1024), dtype=torch.bfloat16, device=dev) * 0.2
    ids6 = torch.randint(0, 32, (6, 6), dtype=torch.int32, device=dev)
    wts6 = torch.full((6, 6), 1.0 / 6.0, dtype=torch.float32, device=dev)
    out6_auto = torch.empty((6, 1024), dtype=torch.bfloat16, device=dev)
    s6 = torch.empty(
        (rt6.scratch_specs(dev, 6, config=Bvt33LaunchConfig(arm="auto"))[0].nbytes,),
        dtype=torch.uint8,
        device=dev,
    )
    try:
        rt6(x6, wts6, ids6, out6_auto, scratch=s6, config=Bvt33LaunchConfig(arm="auto"))
        torch.cuda.synchronize()
    finally:
        for k, fn in originals.items():
            object.__setattr__(progs_auto, k, fn)
    assert calls == {"dec_w1_n16": 1, "dec_w1_n8": 0, "m16_w1_8w": 0}

    out6_n16 = torch.empty_like(out6_auto)
    rt6(x6, wts6, ids6, out6_n16, scratch=s6, config=Bvt33LaunchConfig(arm="dec_n16"))
    torch.cuda.synchronize()
    assert torch.equal(out6_auto, out6_n16)

    # Boundary query thresholds (regime0_max_r=0, regime1_max_m=128, m16_w1_4w_min_m=0) run cleanly.
    rt_edge = _make_synthetic_bvt33_runtime(
        dev, regime0_max_r=0, regime1_max_m=128, m16_w1_4w_min_m=0
    )
    q_edge = Bvt33Query(
        backend=BVT33_BACKEND,
        package="b12x.bvt33",
        options="default",
        num_experts=32,
        hidden_size=1024,
        intermediate_size=512,
        top_k=6,
        num_tokens=6,
        regime0_max_r=0,
        regime1_max_m=128,
        m16_w1_4w_min_m=0,
        route_out_fp16=rt_edge.route_out_fp16,
    )
    BVT33_TUNING.validate_query(q_edge, dev_id)
    assert (
        _bvt33_equivalence_key(q_edge, dev_id, Bvt33LaunchConfig(arm="auto"))["arm"]
        == "m16_4w"
    )
    s_edge = torch.empty(
        (
            rt_edge.scratch_specs(dev, 6, config=Bvt33LaunchConfig(arm="auto"))[
                0
            ].nbytes,
        ),
        dtype=torch.uint8,
        device=dev,
    )
    out_edge_auto = torch.empty((6, 1024), dtype=torch.bfloat16, device=dev)
    out_edge_m16 = torch.empty_like(out_edge_auto)
    rt_edge(
        x6,
        wts6,
        ids6,
        out_edge_auto,
        scratch=s_edge,
        config=Bvt33LaunchConfig(arm="auto"),
    )
    rt_edge(
        x6,
        wts6,
        ids6,
        out_edge_m16,
        scratch=s_edge,
        config=Bvt33LaunchConfig(arm="m16_4w"),
    )
    torch.cuda.synchronize()
    assert torch.equal(out_edge_auto, out_edge_m16)

    # Fail-closed deterministic_prefill=True + arm="ws_f32", while arm="auto" runs 2x1024 m16_4w.
    rt_det = _make_synthetic_bvt33_runtime(
        dev, deterministic_prefill=True, route_out_fp16=False
    )
    M = 2048
    x = torch.randn((M, 1024), dtype=torch.bfloat16, device=dev) * 0.2
    ids = torch.randint(0, 32, (M, 6), dtype=torch.int32, device=dev)
    wts = torch.full((M, 6), 1.0 / 6.0, dtype=torch.float32, device=dev)
    cfg_f32 = Bvt33LaunchConfig(arm="ws_f32")
    cfg_auto = Bvt33LaunchConfig(arm="auto")
    cfg_m16 = Bvt33LaunchConfig(arm="m16_4w")
    scratch_f32 = torch.empty(
        (rt_det.scratch_specs(dev, M, config=cfg_f32)[0].nbytes,),
        dtype=torch.uint8,
        device=dev,
    )
    out_f32 = torch.empty((M, 1024), dtype=torch.bfloat16, device=dev)
    with pytest.raises(ValueError, match="deterministic_prefill"):
        rt_det(x, wts, ids, out_f32, scratch=scratch_f32, config=cfg_f32)

    scratch_auto = torch.empty(
        (rt_det.scratch_specs(dev, M, config=cfg_auto)[0].nbytes,),
        dtype=torch.uint8,
        device=dev,
    )
    scratch_m16 = torch.empty(
        (rt_det.scratch_specs(dev, M, config=cfg_m16)[0].nbytes,),
        dtype=torch.uint8,
        device=dev,
    )
    out_auto = torch.empty((M, 1024), dtype=torch.bfloat16, device=dev)
    out_m16 = torch.empty((M, 1024), dtype=torch.bfloat16, device=dev)
    progs_det = rt_det._require_programs(1024, spec=rt_det.launch_spec(cfg_auto))
    assert progs_det.zero_f32 is None
    m16_calls = [0]
    orig_m16 = progs_det.m16_w1_4w

    def wrapped_m16(*a, **kw):
        m16_calls[0] += 1
        return orig_m16(*a, **kw)

    object.__setattr__(progs_det, "m16_w1_4w", wrapped_m16)
    try:
        rt_det(x, wts, ids, out_auto, scratch=scratch_auto, config=cfg_auto)
        torch.cuda.synchronize()
    finally:
        object.__setattr__(progs_det, "m16_w1_4w", orig_m16)
    rt_det(x, wts, ids, out_m16, scratch=scratch_m16, config=cfg_m16)
    torch.cuda.synchronize()
    assert m16_calls[0] == 2
    assert torch.equal(out_auto, out_m16)


def test_bvt33_tuning_imports_without_cutlass() -> None:
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['cutlass'] = None; "
        "from b12x.moe._shared.p8.bvt33.tuning import BVT33_TUNING, Bvt33LaunchConfig; "
        "assert BVT33_TUNING.component_id == 'moe.decode'; "
        "assert Bvt33LaunchConfig().arm == 'auto'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_bvt33_sm121_hyb_n32k64_caps_regime0_max_r_at_24_in_lockstep(
    monkeypatch,
) -> None:
    """SM121 hyb_n32k64 caps effective regime0_max_r <= 24 across tuning and runtime arm='auto'."""
    import contextlib
    import b12x.moe._shared.p8.bvt33.runtime as bvt33_rt
    from b12x.moe._shared.p8.bvt33.runtime import Bvt33CompiledPrograms

    for dev in (_SM121_40, _SM121_48):
        # B=1 (R=6) and B=4 (R=24) stay on dec_n16.
        for tokens in (1, 4):
            q = _query(
                tokens,
                top_k=6,
                tile_layout="hyb_n32k64",
                sign_xor_mode="hash_msb_d2",
            )
            assert BVT33_TUNING.default_config(q, dev).arm == "dec_n16"
            assert (
                _bvt33_equivalence_key(q, dev, Bvt33LaunchConfig(arm="auto"))["arm"]
                == "dec_n16"
            )
        # B=8 (R=48) switches to m16_8w on SM121 (eliminating the B=8 cliff).
        q8 = _query(
            8,
            top_k=6,
            tile_layout="hyb_n32k64",
            sign_xor_mode="hash_msb_d2",
        )
        assert BVT33_TUNING.default_config(q8, dev).arm == "m16_8w"
        assert (
            _bvt33_equivalence_key(q8, dev, Bvt33LaunchConfig(arm="auto"))["arm"]
            == "m16_8w"
        )

    # SM120 keeps regime0_max_r=48 (B=8 stays dec_n16), and unknown device stays conservative "auto".
    q8_hyb = _query(
        8,
        top_k=6,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
    )
    assert BVT33_TUNING.default_config(q8_hyb, _SM120_188).arm == "dec_n16"
    assert (
        _bvt33_equivalence_key(q8_hyb, _SM120_188, Bvt33LaunchConfig(arm="auto"))["arm"]
        == "dec_n16"
    )
    assert (
        _bvt33_equivalence_key(q8_hyb, None, Bvt33LaunchConfig(arm="auto"))["arm"]
        == "auto"
    )

    # Runtime _run_chunk(arm="auto") must match BVT33_TUNING in lockstep for B=4 vs B=8 on SM121 vs SM120.
    monkeypatch.setattr(bvt33_rt, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(bvt33_rt, "_ptr", lambda t: t.data_ptr())
    monkeypatch.setattr(bvt33_rt, "Int32", int)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    cpu = torch.device("cpu")

    for dev, tokens, expected_arm in (
        (_SM121_48, 4, "dec_n16"),
        (_SM121_48, 8, "m16_8w"),
        (_SM120_188, 8, "dec_n16"),
    ):
        monkeypatch.setattr(
            bvt33_rt, "get_visible_sm_count", lambda _dev, _s=dev.sm_count: _s
        )
        rt = _make_synthetic_bvt33_runtime(
            cpu,
            E=32,
            H=1024,
            I=512,
            K=6,
            tile_layout="hyb_n32k64",
            sign_xor_mode="hash_msb_d2",
        )
        rt._device_cc = dev.compute_capability
        calls: dict[str, int] = {}

        def make_counter(name: str):
            calls[name] = 0

            def _fn(*_a, **_kw):
                calls[name] += 1

            return _fn

        progs = Bvt33CompiledPrograms(
            **{
                fname: make_counter(fname)
                for fname in Bvt33CompiledPrograms.__dataclass_fields__
            }
        )
        rt.install_compiled_programs(
            progs, tokens=tokens, config=Bvt33LaunchConfig(arm="auto")
        )
        x = torch.zeros((tokens, 1024), dtype=torch.bfloat16)
        ids = torch.zeros((tokens, 6), dtype=torch.int32)
        wts = torch.full((tokens, 6), 1.0 / 6.0, dtype=torch.float32)
        out = torch.empty((tokens, 1024), dtype=torch.bfloat16)
        nb = rt.scratch_specs(cpu, tokens, config=Bvt33LaunchConfig(arm="auto"))[
            0
        ].nbytes
        scratch = torch.empty((nb,), dtype=torch.uint8)
        rt(x, wts, ids, out, scratch=scratch, config=Bvt33LaunchConfig(arm="auto"))
        if expected_arm == "dec_n16":
            assert calls["dec_w1_n16"] > 0 and calls["m16_w1_8w"] == 0
        else:
            assert calls["m16_w1_8w"] > 0 and calls["dec_w1_n16"] == 0
