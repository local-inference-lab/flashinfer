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
    tokens: int, *, effort: str = AutotuneEffort.DEFAULT.value, top_k: int = 6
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
        autotune_effort=effort,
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


def test_bvt33_tuning_validation_rejects_illegal_configs() -> None:
    with pytest.raises(ValueError, match="routed"):
        BVT33_TUNING.validate_config(
            _query(64), Bvt33LaunchConfig(arm="dec_n8"), _SM121_48
        )
    with pytest.raises(ValueError, match="m16_w2_schedule"):
        BVT33_TUNING.validate_config(
            _query(4096),
            Bvt33LaunchConfig(arm="ws_fp16", m16_w2_schedule="5c96r"),
            _SM121_48,
        )
    with pytest.raises(ValueError, match="unsupported BVT33 backend"):
        Bvt33LaunchConfig(backend="wrong")


def test_bvt33_launch_spec_accepts_legacy_p8_config_gracefully() -> None:
    from b12x.moe._shared.p8.bvt33.runtime import Bvt33ProgramSpec

    base = Bvt33ProgramSpec(
        experts=384, hidden=5120, intermediate=1152, topk=6, n_sms=48
    )
    assert bvt33_launch_spec(base, None) is base
    assert bvt33_launch_spec(base, P8LaunchConfig()) is base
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
    device: torch.device, *, E: int = 32, H: int = 1024, I: int = 512, K: int = 6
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
            assert rel_l2 < 2e-3, (
                f"M={M} winner={plan.selection.config} rel_l2={rel_l2}"
            )


def test_bvt33_tuning_default_in_choices_across_topk_and_efforts() -> None:
    for dev in (_SM121_40, _SM121_48, _SM120_170, _SM120_188):
        for top_k in (1, 2, 4, 6, 8, 16):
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
                    q = _query(tokens, effort=effort, top_k=top_k)
                    default_cfg = BVT33_TUNING.default_config(q, dev)
                    BVT33_TUNING.validate_config(q, default_cfg, dev)
                    choices = [cfg for _, cfg in BVT33_TUNING.choices(q, dev)]
                    assert default_cfg in choices, (
                        dev,
                        top_k,
                        effort,
                        tokens,
                        default_cfg,
                        choices,
                    )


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
