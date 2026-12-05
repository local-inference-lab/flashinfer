"""CPU contract tests for 64-bit external VRAM pool addressing and TP1/2/3/4/6 support."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.p8 import p8_native_kernel
from b12x.moe._shared.p8.options import P8RuntimeOptions
from b12x.moe._shared.p8.plan import P8ProgramSpec
from b12x.moe._shared.p8.rates import (
    RATE_CODE,
    RATE_TILE_U32,
    pack_per_expert_streams_cpu,
)
from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_p8_external_experts


def test_pack_per_expert_streams_cpu_emits_int64_bases() -> None:
    """Per-expert stream packing returns 64-bit u32 offsets compatible with external VRAM pools."""
    experts = 4
    hidden = 64
    inter = 64
    rate_u8 = torch.tensor(
        [RATE_CODE["k2"], RATE_CODE["p25"], RATE_CODE["k3"], RATE_CODE["k4"]],
        dtype=torch.uint8,
    )
    w13_banks = {}
    w2_banks = {}
    for rate in ("k2", "p25", "k3", "k4"):
        tu = RATE_TILE_U32[rate]
        w13_banks[rate] = torch.zeros(
            (1, 2, hidden // 16, inter // 16, 2 * tu), dtype=torch.int16
        )
        w2_banks[rate] = torch.zeros(
            (1, inter // 16, hidden // 16, 2 * tu), dtype=torch.int16
        )

    slot_u16 = torch.zeros((experts,), dtype=torch.uint16)
    w13_stream, w2_stream, rates_out, w13_base, w2_base = pack_per_expert_streams_cpu(
        w13_banks,
        w2_banks,
        rate_u8,
        slot_u16,
        rate_set=("k2", "p25", "k3", "k4"),
        hidden=hidden,
        intermediate=inter,
    )
    assert w13_stream.dtype == torch.int32
    assert w2_stream.dtype == torch.int32
    assert rates_out.dtype == torch.int32
    assert w13_base.dtype == torch.int64
    assert w2_base.dtype == torch.int64
    assert w13_base.shape == (2, experts)
    assert w2_base.shape == (experts,)


def test_p8_compile_spec_records_64bit_expert_rate_table_abi(monkeypatch) -> None:
    """64-bit expert base pointer ABI invalidates 32-bit compile cache keys via expert_rate_tables=4."""
    captured = []

    monkeypatch.setattr(
        p8_native_kernel,
        "b12x_compile",
        lambda *_a, compile_spec=None, **_kw: captured.append(compile_spec) or object(),
    )
    monkeypatch.setattr(p8_native_kernel, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(p8_native_kernel, "attach_programs", lambda obj, *_a: obj)

    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    spec = P8ProgramSpec.from_options(
        opts,
        rate_set=("k2", "p25", "k3", "k4"),
        alphabet="hybrid",
        experts=384,
        hidden=5120,
        intermediate=768,
        topk=6,
    )
    p8_native_kernel._build_arm(spec, (True, True, 16, 192, False, False))
    assert len(captured) == 1
    payload = json.loads(captured[0].json_key)
    facts = (
        dict(payload["facts"])
        if isinstance(payload["facts"], list)
        else payload["facts"]
    )
    assert facts["expert_rate_tables"] == 4


@pytest.mark.parametrize("world_size", [1, 2, 3, 4, 6])
def test_p8_native_accepts_tp_1_2_3_4_6_and_validates_rank(world_size: int) -> None:
    """P8NativeTPMoE accepts TP1/2/3/4/6 (failing later on missing sidecar, not TP gate) and rejects bad ranks."""
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    with pytest.raises(FileNotFoundError):
        p8_native_kernel.P8NativeTPMoE(
            "/nonexistent/ds41-sidecar.safetensors",
            layer=0,
            tp_rank=world_size - 1,
            world_size=world_size,
            device=torch.device("cpu"),
            topk=6,
            hidden=5120,
            intermediate=2304 // world_size if world_size != 4 else 512,
            options=opts,
        )
    with pytest.raises(
        ValueError, match="P8 native supports TP1, TP2, TP3, TP4, and TP6 only"
    ):
        p8_native_kernel.P8NativeTPMoE(
            "/nonexistent/ds41-sidecar.safetensors",
            layer=0,
            tp_rank=world_size,
            world_size=world_size,
            device=torch.device("cpu"),
            topk=6,
            hidden=5120,
            intermediate=1152,
            options=opts,
        )


@pytest.mark.parametrize("bad_world_size", [0, 5, 8])
def test_p8_native_rejects_unsupported_world_sizes(bad_world_size: int) -> None:
    """Unsupported world sizes fail closed at construction."""
    with pytest.raises(
        ValueError, match="P8 native supports TP1, TP2, TP3, TP4, and TP6 only"
    ):
        p8_native_kernel.P8NativeTPMoE(
            "/nonexistent/ds41-sidecar.safetensors",
            layer=0,
            tp_rank=0,
            world_size=bad_world_size,
            device=torch.device("cpu"),
            topk=6,
            hidden=5120,
            intermediate=1152,
        )


def test_prepare_trellismx_p8_external_experts_rejects_non_external_runtime() -> None:
    """prepare_trellismx_p8_external_experts rejects runtimes without external_stream_pool=True."""
    fake_rt = SimpleNamespace(external_stream_pool=False)
    with pytest.raises(ValueError, match="external_stream_pool=True"):
        prepare_trellismx_p8_external_experts(fake_rt, {}, top_k=6)
