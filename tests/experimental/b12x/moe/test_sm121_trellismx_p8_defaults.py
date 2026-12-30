"""CPU contract and CUDA parity tests for SM121 TrellisMX P8_TUNING defaults."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.p8.launch import P8LaunchConfig, default_rp2_stride
from b12x.moe.fused_moe.trellismx_p8 import (
    P8_BACKEND,
    P8_TUNING,
    TrellisMxP8Query,
)
from b12x.preparation import DeviceIdentity

_SM121 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=188,
    product_name="NVIDIA RTX PRO 6000",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="NVIDIA B300",
)
_SM89 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(8, 9),
    sm_count=128,
    product_name="NVIDIA L40S",
)


def _make_query(**overrides) -> TrellisMxP8Query:
    defaults = dict(
        backend=P8_BACKEND,
        package="b12x.moe._shared.p8",
        options="dsv41",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=8,
        bits=3,
        rate_set=("k2", "k3", "k4"),
        direct_tokens=16,
        mac_pin=0,
        csf_inline_scales=True,
        alphabet="e2m1",
        autotune_effort="default",
    )
    defaults.update(overrides)
    return TrellisMxP8Query(**defaults)


@pytest.mark.parametrize(
    "query_kwargs, expected_stride",
    [
        # DeepSeek-V4.1 inline CSF e2m1 across M=1..24
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=1152,
                top_k=6,
                num_tokens=1,
                direct_tokens=16,
            ),
            192,
        ),
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=1152,
                top_k=6,
                num_tokens=16,
                direct_tokens=16,
            ),
            192,
        ),
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=1152,
                top_k=6,
                num_tokens=24,
                direct_tokens=24,
            ),
            192,
        ),
        # DeepSeek-V4.1 inline CSF e4m3 and high-rate k3/k4
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=1152,
                top_k=6,
                num_tokens=8,
                alphabet="e4m3",
            ),
            192,
        ),
        (
            dict(
                num_experts=384,
                hidden_size=5120,
                intermediate_size=1152,
                top_k=6,
                num_tokens=8,
                rate_set=("k3", "k4"),
                bits=4,
            ),
            192,
        ),
        # DeepSeek-V3/V4 TP=2 and TP=1 inline CSF
        (
            dict(
                num_experts=256,
                hidden_size=7168,
                intermediate_size=1024,
                top_k=8,
                num_tokens=16,
            ),
            192,
        ),
        (
            dict(
                num_experts=256,
                hidden_size=7168,
                intermediate_size=2048,
                top_k=8,
                num_tokens=8,
            ),
            192,
        ),
        # GLM-5.3 4-rate K=8 and K=10 (M=24, K=10 -> routed=240 -> stride=256)
        (
            dict(
                num_experts=256,
                hidden_size=4096,
                intermediate_size=512,
                top_k=8,
                num_tokens=4,
                rate_set=("k2", "p25", "k3", "k4"),
            ),
            192,
        ),
        (
            dict(
                num_experts=256,
                hidden_size=4096,
                intermediate_size=512,
                top_k=10,
                num_tokens=24,
                direct_tokens=24,
                rate_set=("k2", "p25", "k3", "k4"),
            ),
            256,
        ),
        # Lower measured hidden/intermediate corner + mac_pin guard
        (
            dict(
                num_experts=256,
                hidden_size=2048,
                intermediate_size=512,
                top_k=8,
                num_tokens=1,
                mac_pin=32,
            ),
            192,
        ),
    ],
)
def test_sm121_direct_csf_promotes_8_warps(
    query_kwargs: dict, expected_stride: int
) -> None:
    query = _make_query(**query_kwargs)
    expected = P8LaunchConfig(fc1_warps=8, rp2_stride=expected_stride)
    cfg = P8_TUNING.default_config(query, _SM121)
    assert cfg == expected
    P8_TUNING.validate_config(query, cfg, _SM121)
    assert cfg in [choice for _, choice in P8_TUNING.choices(query, _SM121)]


@pytest.mark.parametrize(
    "query_kwargs",
    [
        # Dense scales (non-CSF) remain at serving 4-warp default.
        dict(csf_inline_scales=False, alphabet="e4m3"),
        dict(csf_inline_scales=False, alphabet="e2m1"),
        # Uniform rate_set (<= 1 rate) does not use grouped_rp2 decode.
        dict(rate_set=(), bits=4, alphabet="e4m3"),
        dict(rate_set=("k4",), bits=4, alphabet="e4m3"),
        # Token-count boundaries.
        dict(num_tokens=0),
        dict(num_tokens=17, direct_tokens=16),
        dict(num_tokens=25, direct_tokens=32),
        dict(num_tokens=4, direct_tokens=0),
        # Geometry bounds outside the measured SM121 region.
        dict(num_experts=255),
        dict(num_experts=128),
        dict(num_experts=385),
        dict(hidden_size=1024),
        dict(hidden_size=8192),
        dict(intermediate_size=256),
        dict(intermediate_size=3072),
    ],
)
def test_sm121_direct_csf_boundaries_stay_at_4_warps(query_kwargs: dict) -> None:
    query = _make_query(**query_kwargs)
    routed = min(int(query.num_tokens), int(query.direct_tokens)) * int(query.top_k)
    expected = P8LaunchConfig(rp2_stride=default_rp2_stride(routed))
    assert P8_TUNING.default_config(query, _SM121) == expected


@pytest.mark.parametrize(
    "query_kwargs",
    [
        # Per-expert CSF and dense at E=64, M=160..256 (M*K/E = 20..32)
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=256,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=1024,
            top_k=8,
            num_tokens=192,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=7168,
            intermediate_size=2048,
            top_k=8,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=7168,
            intermediate_size=2048,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        # Per-expert CSF and dense at E=128, K=10, M=256 (M*K/E = 20)
        dict(
            num_experts=128,
            hidden_size=4096,
            intermediate_size=768,
            top_k=10,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=128,
            hidden_size=4096,
            intermediate_size=768,
            top_k=10,
            num_tokens=256,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        dict(
            num_experts=128,
            hidden_size=7168,
            intermediate_size=2048,
            top_k=10,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        # Uniform dense K4/K3 (grouped M32 supported when not CSF and alphabet == e4m3)
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            rate_set=(),
            bits=4,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=1024,
            top_k=8,
            num_tokens=256,
            rate_set=(),
            bits=3,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        dict(
            num_experts=128,
            hidden_size=4096,
            intermediate_size=768,
            top_k=10,
            num_tokens=256,
            rate_set=(),
            bits=4,
            csf_inline_scales=False,
            alphabet="e4m3",
            mac_pin=32,
        ),
    ],
)
def test_sm121_grouped_high_density_promotes_tile_m64(query_kwargs: dict) -> None:
    query = _make_query(**query_kwargs)
    routed = min(int(query.num_tokens), int(query.direct_tokens)) * int(query.top_k)
    expected = P8LaunchConfig(grouped_tile_m=64, rp2_stride=default_rp2_stride(routed))
    cfg = P8_TUNING.default_config(query, _SM121)
    assert cfg == expected
    P8_TUNING.validate_config(query, cfg, _SM121)
    assert cfg in [choice for _, choice in P8_TUNING.choices(query, _SM121)]


@pytest.mark.parametrize(
    "query_kwargs",
    [
        # Below routes-per-expert threshold (M*K/E < 20)
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=159,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=128,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=128,
            hidden_size=4096,
            intermediate_size=768,
            top_k=8,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=256,
            hidden_size=5120,
            intermediate_size=1024,
            top_k=8,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        # Outside token range (direct arm or M > 256 where policy already picks 64)
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=16,
            direct_tokens=16,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=257,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        # Outside measured geometry bounds
        dict(
            num_experts=32,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=256,
            hidden_size=4096,
            intermediate_size=512,
            top_k=20,
            num_tokens=256,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=2048,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=8192,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=256,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=3072,
            top_k=8,
            num_tokens=160,
            csf_inline_scales=True,
            alphabet="e2m1",
        ),
        # Uniform inline CSF / non-e4m3: grouped M32 is unsupported so choices only allow grouped_tile_m=0.
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            rate_set=(),
            bits=4,
            csf_inline_scales=True,
            alphabet="e4m3",
        ),
        dict(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            rate_set=(),
            bits=4,
            csf_inline_scales=False,
            alphabet="e2m1",
        ),
    ],
)
def test_sm121_grouped_boundaries_stay_at_policy_tile(query_kwargs: dict) -> None:
    query = _make_query(**query_kwargs)
    routed = min(int(query.num_tokens), int(query.direct_tokens)) * int(query.top_k)
    expected = P8LaunchConfig(rp2_stride=default_rp2_stride(routed))
    cfg = P8_TUNING.default_config(query, _SM121)
    assert cfg == expected
    P8_TUNING.validate_config(query, cfg, _SM121)
    assert cfg in [choice for _, choice in P8_TUNING.choices(query, _SM121)]


@pytest.mark.parametrize(
    "device",
    [
        None,
        _SM120,
        _SM103,
        _SM89,
        SimpleNamespace(compute_capability=(12, 0), sm_count=188),
        SimpleNamespace(),
    ],
)
def test_non_sm121_and_none_devices_are_unchanged(device) -> None:
    direct_q = _make_query(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=8,
        csf_inline_scales=True,
        alphabet="e2m1",
    )
    grouped_q = _make_query(
        num_experts=64,
        hidden_size=4096,
        intermediate_size=1024,
        top_k=8,
        num_tokens=256,
        csf_inline_scales=True,
        alphabet="e2m1",
    )
    for query in (direct_q, grouped_q):
        routed = min(int(query.num_tokens), int(query.direct_tokens)) * int(query.top_k)
        expected = P8LaunchConfig(rp2_stride=default_rp2_stride(routed))
        assert P8_TUNING.default_config(query, device) == expected


def test_default_config_contract_invariants_across_efforts_and_devices() -> None:
    fp = P8_TUNING.source_fingerprint
    assert len(fp) == 64
    assert all(ch in "0123456789abcdef" for ch in fp)
    assert replace(P8_TUNING).source_fingerprint == fp

    devices = (None, _SM121, _SM120, _SM103, _SM89)
    queries = (
        _make_query(
            num_experts=384,
            hidden_size=5120,
            intermediate_size=1152,
            top_k=6,
            num_tokens=1,
        ),
        _make_query(
            num_experts=256,
            hidden_size=4096,
            intermediate_size=512,
            top_k=10,
            num_tokens=24,
            direct_tokens=24,
        ),
        _make_query(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
        ),
        _make_query(
            num_experts=64,
            hidden_size=4096,
            intermediate_size=512,
            top_k=8,
            num_tokens=160,
            rate_set=(),
            bits=4,
            csf_inline_scales=True,
            alphabet="e4m3",
        ),
        _make_query(
            num_experts=128,
            hidden_size=4096,
            intermediate_size=768,
            top_k=10,
            num_tokens=256,
            csf_inline_scales=False,
            alphabet="e4m3",
        ),
        _make_query(
            num_experts=384,
            hidden_size=5120,
            intermediate_size=1152,
            top_k=6,
            num_tokens=512,
        ),
    )
    for base_q in queries:
        for effort in ("off", "default", "audit"):
            for mac_pin in (0, 32):
                query = replace(base_q, autotune_effort=effort, mac_pin=mac_pin)
                for dev in devices:
                    cfg = P8_TUNING.default_config(query, dev)
                    P8_TUNING.validate_config(query, cfg, dev)
                    choices = [choice for _, choice in P8_TUNING.choices(query, dev)]
                    assert cfg in choices, (query, dev, cfg)
                    configured = P8_TUNING.configure(query, device=dev, search=False)
                    assert configured.default == cfg
                    assert configured.pinned is None
                    assert configured.space is None


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM12x GPU required")
    return torch.device("cuda")


def _build_per_expert_csf_sidecar(
    *,
    experts: int,
    hidden: int,
    intermediate: int,
    rates_order: tuple[str, ...],
    alphabet: str,
    exc_rate: float = 0.05,
):
    from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
    from b12x.moe._shared.p8.rates import (
        CSF_ROW_BASE_ENCODING,
        PAIR_MIX_INCREMENT,
        PAIR_MIX_MULTIPLIER,
        PER_EXPERT_SCHEMA_V2,
        RATE_CODE,
        RATE_TILE_U32,
    )
    from tests.experimental.b12x.moe.test_trellismx_p8_dsv41_csf_e2m1 import (
        _encode_row_base_csf,
    )

    gen = torch.Generator(device="cpu").manual_seed(137)
    counts = {r: 0 for r in ("k2", "p25", "k3", "k4")}
    expert_rate = torch.empty(experts, dtype=torch.uint8)
    expert_slot = torch.empty(experts, dtype=torch.uint16)
    for e in range(experts):
        r = rates_order[e % len(rates_order)]
        expert_rate[e] = RATE_CODE[r]
        expert_slot[e] = counts[r]
        counts[r] += 1

    def _scales(shape: tuple[int, ...]) -> torch.Tensor:
        base = torch.full(shape, 121, dtype=torch.uint8)
        delta = torch.randint(0, 2, shape, generator=gen, dtype=torch.int32).to(
            torch.uint8
        )
        plane = base + delta
        mask = torch.rand(shape, generator=gen) < exc_rate
        exc_vals = torch.randint(123, 129, shape, generator=gen, dtype=torch.int32).to(
            torch.uint8
        )
        return torch.where(mask, exc_vals, plane)

    w13_scale = _scales((experts, 2 * intermediate, hidden // 32))
    w2_scale = _scales((experts, hidden, intermediate // 32))
    w13_rb, w13_bp, w13_ex, w13_ei = _encode_row_base_csf(w13_scale)
    w2_rb, w2_bp, w2_ex, w2_ei = _encode_row_base_csf(w2_scale)

    tensors: dict[str, torch.Tensor] = {
        "expert_rate_u8": expert_rate,
        "expert_slot_u16": expert_slot,
        "w13_scale_csf_base": w13_rb,
        "w13_scale_csf_bitplane": w13_bp,
        "w13_scale_csf_exceptions": w13_ex,
        "w13_scale_csf_exc_index": w13_ei,
        "w2_scale_csf_base": w2_rb,
        "w2_scale_csf_bitplane": w2_bp,
        "w2_scale_csf_exceptions": w2_ex,
        "w2_scale_csf_exc_index": w2_ei,
        "gate_up_suh_fp16": torch.ones(hidden, dtype=torch.float16),
        "intermediate_scales_fp16": torch.ones(
            (experts, 3 * intermediate), dtype=torch.float16
        ),
        "down_svh_fp16": torch.ones(hidden, dtype=torch.float16),
        "coupled_sign_draw_u8": torch.zeros(experts, dtype=torch.uint8),
    }
    for rate in rates_order:
        cnt = counts[rate]
        if cnt == 0:
            continue
        words = 2 * RATE_TILE_U32[rate]
        tensors[f"w13_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (2, cnt, hidden // 16, intermediate // 16, words),
            generator=gen,
            dtype=torch.int16,
        )
        tensors[f"w2_trellis_{rate}"] = torch.randint(
            -32768,
            32767,
            (cnt, intermediate // 16, hidden // 16, words),
            generator=gen,
            dtype=torch.int16,
        )
    metadata: dict[str, str] = {
        "schema": PER_EXPERT_SCHEMA_V2,
        "layer": "0",
        "rank": "0",
        "tp_size": "2",
        "world_size": "2",
        "law": "procedural-npk",
        "alphabet": alphabet,
        "compander_scale": "1.4" if alphabet == "e2m1" else "2.0",
        "scale": "ue8m0-k32",
        "pair_mix_multiplier": str(PAIR_MIX_MULTIPLIER),
        "pair_mix_increment": str(PAIR_MIX_INCREMENT),
        "rate_set": ",".join(rates_order),
        "rate_assignment_sha256": "b" * 64,
        "csf_encoding": CSF_ROW_BASE_ENCODING,
        "sha256_w13_scale_ue8m0": tensor_sha256(w13_scale),
        "sha256_w2_scale_ue8m0": tensor_sha256(w2_scale),
        **{f"experts_{rate}": str(count) for rate, count in counts.items()},
    }
    for name in ("gate_up_suh_fp16", "intermediate_scales_fp16", "down_svh_fp16"):
        metadata[f"sha256_{name}"] = tensor_sha256(tensors[name])
    return tensors, metadata


def test_sm121_direct_csf_default_nan_init_parity_cuda() -> None:
    """SM121 direct inline-CSF default (fc1_warps=8) matches serving 4-warp output on NaN-initialized buffers."""
    dev = _require_sm12x()
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from b12x.preparation import detect_device

    experts, hidden, intermediate, topk, tokens = 256, 2048, 512, 8, 4
    rates = ("k2", "k3", "k4")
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
    query = _make_query(
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        top_k=topk,
        num_tokens=tokens,
        rate_set=rates,
        csf_inline_scales=True,
        alphabet="e2m1",
    )
    base_cfg = P8_TUNING.default_config(query, None)
    dev_id = detect_device(dev).identity
    sm121_id = dev_id if dev_id.compute_capability == (12, 1) else _SM121
    sm121_cfg = P8_TUNING.default_config(query, sm121_id)
    assert base_cfg.fc1_warps == 4
    assert sm121_cfg.fc1_warps == 8

    for cfg in (base_cfg, sm121_cfg):
        rt.install_compiled_programs(
            compile_p8_programs(
                rt.launch_spec(cfg), tokens, torch.cuda.current_device()
            ),
            tokens,
            cfg,
        )
    torch.manual_seed(2026)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids = (
        torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)])
        .to(torch.int32)
        .contiguous()
    )
    w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()

    (sp_base,) = rt.scratch_specs(dev, tokens, base_cfg)
    (sp_sm121,) = rt.scratch_specs(dev, tokens, sm121_cfg)
    out_base = torch.full_like(x, float("nan"))
    out_sm121 = torch.full_like(x, float("nan"))
    rt(
        x,
        w,
        ids,
        out=out_base,
        scratch=torch.full((sp_base.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=base_cfg,
    )
    rt(
        x,
        w,
        ids,
        out=out_sm121,
        scratch=torch.full((sp_sm121.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=sm121_cfg,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out_base).all()
    assert torch.isfinite(out_sm121).all()
    rms = float(out_base.float().pow(2).mean().sqrt().item())
    assert rms > 0.05
    assert float((out_base.float() - out_sm121.float()).abs().max().item()) == 0.0


def test_sm121_grouped_m64_default_nan_init_parity_cuda() -> None:
    """SM121 grouped M <= 256 default (grouped_tile_m=64) matches policy M32 output on NaN-initialized buffers."""
    dev = _require_sm12x()
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from b12x.preparation import detect_device

    experts, hidden, intermediate, topk, tokens = 64, 4096, 512, 8, 160
    rates = ("k2", "k3", "k4")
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
    query = _make_query(
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        top_k=topk,
        num_tokens=tokens,
        rate_set=rates,
        csf_inline_scales=True,
        alphabet="e2m1",
    )
    base_cfg = P8_TUNING.default_config(query, None)
    dev_id = detect_device(dev).identity
    sm121_id = dev_id if dev_id.compute_capability == (12, 1) else _SM121
    sm121_cfg = P8_TUNING.default_config(query, sm121_id)
    assert base_cfg.grouped_tile_m == 0
    assert sm121_cfg.grouped_tile_m == 64

    for cfg in (base_cfg, sm121_cfg):
        rt.install_compiled_programs(
            compile_p8_programs(
                rt.launch_spec(cfg), tokens, torch.cuda.current_device()
            ),
            tokens,
            cfg,
        )
    torch.manual_seed(2027)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids = (
        torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)])
        .to(torch.int32)
        .contiguous()
    )
    w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()

    (sp_base,) = rt.scratch_specs(dev, tokens, base_cfg)
    (sp_sm121,) = rt.scratch_specs(dev, tokens, sm121_cfg)
    out_base = torch.full_like(x, float("nan"))
    out_sm121 = torch.full_like(x, float("nan"))
    rt(
        x,
        w,
        ids,
        out=out_base,
        scratch=torch.full((sp_base.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=base_cfg,
    )
    rt(
        x,
        w,
        ids,
        out=out_sm121,
        scratch=torch.full((sp_sm121.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=sm121_cfg,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out_base).all()
    assert torch.isfinite(out_sm121).all()
    rms = float(out_base.float().pow(2).mean().sqrt().item())
    assert rms > 0.05
    assert float((out_base.float() - out_sm121.float()).abs().max().item()) == 0.0


def test_plan_p8_execution_none_config_fallback_uses_device_identity() -> None:
    """plan_p8_execution resolves None-config fallbacks from the callback's device."""
    from types import SimpleNamespace

    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.p8.plan import P8ProgramSpec, compile_launch_spec
    from b12x.moe.fused_moe.trellismx_p8 import (
        TrellisMxP8Backend,
        TrellisMxP8Contract,
        TrellisMxP8Descriptor,
        TrellisMxP8Options,
        plan_p8_execution,
    )
    from b12x.preparation import DetectedDevice
    from b12x.preparation.types import plan_compile_jobs, plan_memory_requirements

    backend = TrellisMxP8Backend(
        package="b12x",
        files=(("moe/_shared/p8/p8_native_kernel.py", "0" * 64),),
        upstream=None,
    )
    options = TrellisMxP8Options(values=())

    def _make_descriptor_bundle(
        *,
        experts: int,
        hidden: int,
        intermediate: int,
        top_k: int,
        rates: tuple[str, ...],
        csf: bool,
        alphabet: str,
    ):
        contract = TrellisMxP8Contract(
            device=torch.device("cpu"),
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            top_k=top_k,
            bits=3,
            rate_set=rates,
            io_dtype="bfloat16",
            activation="silu",
            swiglu_limit=10.0,
            swiglu_clamp_after_silu=False,
            codebook="trellis",
            alphabet=alphabet,
            scale_format="ue8m0-k32",
        )
        spec = P8ProgramSpec(
            rate_set=rates,
            trellis_bits=3,
            alphabet=alphabet,
            experts=experts,
            hidden=hidden,
            intermediate=intermediate,
            topk=top_k,
            swiglu_limit=10.0,
            full_coupled=True,
            scale_sandwich=False,
            mac_override=None,
            deterministic_output=True,
            small_m_scheduler=True,
            force_materialized=None,
            rp2_direct_max_tokens=16,
            rp2_skip_input_clear=True,
            prefill_chunk_tokens=0,
            compact_input_storage=True,
            csf_inline_scales=csf,
            p8_down_remainder=False,
            dx2_phases="both",
            p8_dx2_rowpack=True,
            p8_input_rowpack=True,
            p8_epi_par=True,
            fc1_tile_n=128,
            rp2_direct_tile_m=0,
            grouped_tile_m=0,
            rp2_stride=192,
            fc1_warps=4,
            fc1_pipeline_stages=2,
            fc1_broadcast_a=True,
        )
        desc = TrellisMxP8Descriptor(
            backend=backend,
            contract=contract,
            options=options,
            _geometry=(),
            _fields=(),
            resident_nbytes=1024,
            token="tok-test",
            programs=("b12x.moe._shared.p8.p8_native_kernel:compile_p8_programs", spec),
        )
        activation = SimpleNamespace(
            nonlinearity="silu",
            swiglu_limit=10.0,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            io_dtype="bfloat16",
        )
        bundle = SimpleNamespace(
            device=torch.device("cpu"),
            representation=SimpleNamespace(value=SimpleNamespace(p8=desc)),
            plan=SimpleNamespace(activation=activation),
        )
        return bundle, spec

    sm121_dev = DetectedDevice(0, _SM121)
    sm120_dev = DetectedDevice(0, _SM120)
    bare_dev = SimpleNamespace(ordinal=0)

    # 1. Direct inline-CSF arm: SM121 resolves fc1_warps=8; SM120 / bare / None keep fc1_warps=4.
    direct_bundle, direct_spec = _make_descriptor_bundle(
        experts=384,
        hidden=5120,
        intermediate=1152,
        top_k=6,
        rates=("k2", "k3", "k4"),
        csf=True,
        alphabet="e2m1",
    )
    direct_plan = plan_p8_execution(
        experts=direct_bundle,
        capacity=moe.ExecutionCapacity(max_tokens=8, top_k=6),
        routing=None,
        invocation={},
        override=None,
        scale_expansion=None,
    )
    (job_sm121,) = plan_compile_jobs(direct_plan, None, sm121_dev)
    (job_sm120,) = plan_compile_jobs(direct_plan, None, sm120_dev)
    (job_bare,) = plan_compile_jobs(direct_plan, None, bare_dev)
    (job_none,) = plan_compile_jobs(direct_plan, None, None)

    expected_sm121_cfg = P8_TUNING.default_config(direct_plan.query, _SM121)
    expected_base_cfg = P8_TUNING.default_config(direct_plan.query, None)
    assert expected_sm121_cfg.fc1_warps == 8
    assert expected_base_cfg.fc1_warps == 4
    assert job_sm121.args[0] == compile_launch_spec(direct_spec, expected_sm121_cfg)
    assert job_sm120.args[0] == compile_launch_spec(direct_spec, expected_base_cfg)
    assert job_bare == job_none
    assert job_none.args[0] == compile_launch_spec(direct_spec, expected_base_cfg)

    # 2. Grouped M<=256 high-density arm: SM121 resolves grouped_tile_m=64 and sizes scratch accordingly.
    grouped_bundle, grouped_spec = _make_descriptor_bundle(
        experts=64,
        hidden=7168,
        intermediate=2048,
        top_k=8,
        rates=("k2", "k3", "k4"),
        csf=True,
        alphabet="e2m1",
    )
    grouped_plan = plan_p8_execution(
        experts=grouped_bundle,
        capacity=moe.ExecutionCapacity(max_tokens=256, top_k=8),
        routing=None,
        invocation={},
        override=None,
        scale_expansion=None,
    )
    (gjob_sm121,) = plan_compile_jobs(grouped_plan, None, sm121_dev)
    (gjob_sm120,) = plan_compile_jobs(grouped_plan, None, sm120_dev)
    gmem_sm121 = plan_memory_requirements(grouped_plan, None, sm121_dev)
    gmem_sm120 = plan_memory_requirements(grouped_plan, None, sm120_dev)
    gmem_bare = plan_memory_requirements(grouped_plan, None, bare_dev)
    gmem_none = plan_memory_requirements(grouped_plan, None, None)

    g_expected_sm121 = P8_TUNING.default_config(grouped_plan.query, _SM121)
    g_expected_base = P8_TUNING.default_config(grouped_plan.query, None)
    assert g_expected_sm121.grouped_tile_m == 64
    assert g_expected_base.grouped_tile_m == 0
    assert gjob_sm121.args[0] == compile_launch_spec(grouped_spec, g_expected_sm121)
    assert gjob_sm120.args[0] == compile_launch_spec(grouped_spec, g_expected_base)
    assert (
        gmem_sm121.scratch
        == plan_memory_requirements(grouped_plan, g_expected_sm121, sm121_dev).scratch
    )
    assert (
        gmem_sm120.scratch
        == plan_memory_requirements(grouped_plan, g_expected_base, sm120_dev).scratch
    )
    assert gmem_bare.scratch == gmem_none.scratch == gmem_sm120.scratch
    assert gmem_sm121.scratch_nbytes > gmem_sm120.scratch_nbytes


def test_sm121_grouped_tile_pin_takes_precedence_over_default_and_race() -> None:
    """An explicit nonzero grouped_tile_m runtime pin is preserved on SM121 and keeps choices consistent."""
    from types import SimpleNamespace

    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.plan import (
        P8ProgramSpec,
        arm_key,
        launch_spec,
        p8_capacity_scratch_nbytes,
    )
    from b12x.moe.fused_moe.trellismx_p8 import (
        TrellisMxP8Backend,
        TrellisMxP8Contract,
        TrellisMxP8Descriptor,
        TrellisMxP8Options,
        plan_p8_execution,
    )
    from b12x.preparation import DetectedDevice
    from b12x.preparation.types import plan_compile_jobs, plan_memory_requirements

    experts, hidden, intermediate, top_k, tokens = 64, 4096, 512, 8, 160
    rates = ("k2", "k3", "k4")

    def _make_bundle(grouped_tile_m: int):
        opts = P8RuntimeOptions(
            compact_scale_storage=True,
            compact_input_storage=True,
            csf_inline_scales=True,
            rp2_direct_max_tokens=16,
            grouped_tile_m=grouped_tile_m,
        )
        spec = P8ProgramSpec.from_options(
            opts,
            rate_set=rates,
            alphabet="e2m1",
            experts=experts,
            hidden=hidden,
            intermediate=intermediate,
            topk=top_k,
            full_coupled=True,
        )
        backend = TrellisMxP8Backend(
            package="b12x",
            files=(("moe/_shared/p8/p8_native_kernel.py", "0" * 64),),
            upstream=None,
        )
        contract = TrellisMxP8Contract(
            device=torch.device("cpu"),
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=intermediate,
            top_k=top_k,
            bits=3,
            rate_set=rates,
            io_dtype="bfloat16",
            activation="silu",
            swiglu_limit=10.0,
            swiglu_clamp_after_silu=False,
            codebook="trellis",
            alphabet="e2m1",
            scale_format="ue8m0-k32",
        )
        options = TrellisMxP8Options(values=())
        desc = TrellisMxP8Descriptor(
            backend=backend,
            contract=contract,
            options=options,
            _geometry=(),
            _fields=(),
            resident_nbytes=1024,
            token=f"tok-pin-{grouped_tile_m}",
            programs=("b12x.moe._shared.p8.p8_native_kernel:compile_p8_programs", spec),
        )
        activation = SimpleNamespace(
            nonlinearity="silu",
            swiglu_limit=10.0,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            io_dtype="bfloat16",
        )
        bundle = SimpleNamespace(
            device=torch.device("cpu"),
            representation=SimpleNamespace(value=SimpleNamespace(p8=desc)),
            plan=SimpleNamespace(activation=activation),
        )
        return bundle, spec

    sm121_dev = DetectedDevice(0, _SM121)

    # 1. Explicit grouped_tile_m=32 pin stays at 32 on SM121 at M=160.
    pinned_bundle, pinned_spec = _make_bundle(grouped_tile_m=32)
    pinned_plan = plan_p8_execution(
        experts=pinned_bundle,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        routing=None,
        invocation={},
        override=None,
        scale_expansion=None,
    )
    assert pinned_plan.query.grouped_tile_pin == 32
    pinned_default = P8_TUNING.default_config(pinned_plan.query, _SM121)
    assert pinned_default.grouped_tile_m == 0
    P8_TUNING.validate_config(pinned_plan.query, pinned_default, _SM121)

    for effort in ("off", "default", "audit"):
        q_eff = replace(pinned_plan.query, autotune_effort=effort)
        choices = [cfg for _, cfg in P8_TUNING.choices(q_eff, _SM121)]
        assert pinned_default in choices
        assert {cfg.grouped_tile_m for cfg in choices} == {0}

    with pytest.raises(ValueError, match="pins its grouped tile M to 32"):
        P8_TUNING.validate_config(
            pinned_plan.query, P8LaunchConfig(grouped_tile_m=64), _SM121
        )
    with pytest.raises(ValueError, match="pins its grouped tile M to 32"):
        P8_TUNING.validate_config(
            pinned_plan.query, P8LaunchConfig(grouped_tile_m=32), _SM121
        )

    (pinned_job,) = plan_compile_jobs(pinned_plan, None, sm121_dev)
    assert pinned_job.args[0].grouped_tile_m == 32
    assert arm_key(pinned_job.args[0], True, False, tokens)[2] == 32
    pinned_mem = plan_memory_requirements(pinned_plan, None, sm121_dev)
    assert pinned_mem.scratch[0].nbytes == p8_capacity_scratch_nbytes(
        pinned_spec, tokens
    )

    # Even direct launch_spec with an explicit grouped_tile_m=64 config preserves spec pin=32.
    assert (
        launch_spec(pinned_spec, P8LaunchConfig(grouped_tile_m=64)).grouped_tile_m == 32
    )

    # 2. Unpinned grouped_tile_m=0 still promotes to 64 on SM121 at M=160.
    unpinned_bundle, _ = _make_bundle(grouped_tile_m=0)
    unpinned_plan = plan_p8_execution(
        experts=unpinned_bundle,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        routing=None,
        invocation={},
        override=None,
        scale_expansion=None,
    )
    assert unpinned_plan.query.grouped_tile_pin == 0
    unpinned_default = P8_TUNING.default_config(unpinned_plan.query, _SM121)
    assert unpinned_default.grouped_tile_m == 64
    (unpinned_job,) = plan_compile_jobs(unpinned_plan, None, sm121_dev)
    assert unpinned_job.args[0].grouped_tile_m == 64
    assert arm_key(unpinned_job.args[0], True, False, tokens)[2] == 64

    # 3. Direct arm with grouped_tile_pin=32 still promotes fc1_warps=8 and keeps grouped_tile_m=0.
    q_direct_pinned = _make_query(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=16,
        direct_tokens=16,
        rate_set=rates,
        csf_inline_scales=True,
        alphabet="e2m1",
        grouped_tile_pin=32,
    )
    direct_pinned_cfg = P8_TUNING.default_config(q_direct_pinned, _SM121)
    assert direct_pinned_cfg.fc1_warps == 8
    assert direct_pinned_cfg.grouped_tile_m == 0
    P8_TUNING.validate_config(q_direct_pinned, direct_pinned_cfg, _SM121)

    # 4. Invalid grouped_tile_pin is rejected by query validation.
    with pytest.raises(ValueError, match="grouped_tile_pin must be one of"):
        P8_TUNING.validate_query(
            replace(pinned_plan.query, grouped_tile_pin=16), _SM121
        )


def test_sm121_grouped_tile_pin_m32_preserved_cuda() -> None:
    """On SM121 at M=160, an explicit grouped_tile_m=32 pin executes tile M=32 and matches unpinned M=64."""
    dev = _require_sm12x()
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.p8_native_kernel import (
        P8NativeTPMoE,
        P8TensorSource,
        compile_p8_programs,
    )
    from b12x.moe._shared.p8.plan import arm_key
    from b12x.preparation import detect_device

    experts, hidden, intermediate, topk, tokens = 64, 4096, 512, 8, 160
    rates = ("k2", "k3", "k4")
    tensors, metadata = _build_per_expert_csf_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        rates_order=rates,
        alphabet="e2m1",
    )
    opts_pinned = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
        rp2_direct_max_tokens=16,
        grouped_tile_m=32,
    )
    opts_unpinned = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
        rp2_direct_max_tokens=16,
        grouped_tile_m=0,
    )
    rt_pinned = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts_pinned,
    )
    rt_unpinned = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=dev,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts_unpinned,
    )

    dev_id = detect_device(dev).identity
    sm121_id = dev_id if dev_id.compute_capability == (12, 1) else _SM121
    q_pinned = _make_query(
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        top_k=topk,
        num_tokens=tokens,
        direct_tokens=16,
        rate_set=rates,
        csf_inline_scales=True,
        alphabet="e2m1",
        grouped_tile_pin=32,
    )
    q_unpinned = replace(q_pinned, grouped_tile_pin=0)

    cfg_pinned = P8_TUNING.default_config(q_pinned, sm121_id)
    cfg_unpinned = P8_TUNING.default_config(q_unpinned, sm121_id)
    assert cfg_pinned.grouped_tile_m == 0
    assert cfg_unpinned.grouped_tile_m == 64

    spec_pinned = rt_pinned.launch_spec(cfg_pinned)
    spec_unpinned = rt_unpinned.launch_spec(cfg_unpinned)
    assert spec_pinned.grouped_tile_m == 32
    assert spec_unpinned.grouped_tile_m == 64
    assert arm_key(spec_pinned, True, False, tokens)[2] == 32
    assert arm_key(spec_unpinned, True, False, tokens)[2] == 64
    assert rt_pinned.launch_spec(cfg_unpinned).grouped_tile_m == 32

    rt_pinned.install_compiled_programs(
        compile_p8_programs(spec_pinned, tokens, torch.cuda.current_device()),
        tokens,
        cfg_pinned,
    )
    rt_unpinned.install_compiled_programs(
        compile_p8_programs(spec_unpinned, tokens, torch.cuda.current_device()),
        tokens,
        cfg_unpinned,
    )

    torch.manual_seed(2028)
    x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.25
    ids = (
        torch.stack([torch.randperm(experts, device=dev)[:topk] for _ in range(tokens)])
        .to(torch.int32)
        .contiguous()
    )
    w = torch.softmax(
        torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
    ).contiguous()
    (sp_pinned,) = rt_pinned.scratch_specs(dev, tokens, cfg_pinned)
    (sp_unpinned,) = rt_unpinned.scratch_specs(dev, tokens, cfg_unpinned)
    out_pinned = torch.full_like(x, float("nan"))
    out_unpinned = torch.full_like(x, float("nan"))

    rt_pinned(
        x,
        w,
        ids,
        out=out_pinned,
        scratch=torch.full((sp_pinned.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=cfg_pinned,
    )
    rt_unpinned(
        x,
        w,
        ids,
        out=out_unpinned,
        scratch=torch.full((sp_unpinned.nbytes,), 0x5A, dtype=torch.uint8, device=dev),
        config=cfg_unpinned,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_pinned).all()
    assert torch.isfinite(out_unpinned).all()
    rms = float(out_pinned.float().pow(2).mean().sqrt().item())
    assert rms > 0.05
    assert float((out_pinned.float() - out_unpinned.float()).abs().max().item()) == 0.0
