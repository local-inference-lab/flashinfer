"""Contract and SM120 tests for 64-bit external VRAM pool addressing and TP1/2/3/4/6 support."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.p8 import p8_native_kernel
from b12x.moe._shared.p8.launch import P8LaunchConfig
from b12x.moe._shared.p8.options import P8RuntimeOptions
from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
from b12x.moe._shared.p8.p8_native_kernel import (
    P8NativeTPMoE,
    P8TensorSource,
    compile_p8_programs,
)
from b12x.moe._shared.p8.plan import P8ProgramSpec
from b12x.moe._shared.p8.rates import (
    CSF_ROW_BASE_ENCODING,
    PAIR_MIX_INCREMENT,
    PAIR_MIX_MULTIPLIER,
    PER_EXPERT_SCHEMA_V2,
    RATE_CODE,
    RATE_TILE_U32,
    pack_per_expert_streams_cpu,
)
from b12x.moe.fused_moe.trellismx_p8 import (
    TrellisMxP8IncompatibleError,
    prepare_trellismx_p8_external_experts,
    verify_trellismx_p8_attachment,
)


def _require_sm120() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if torch.cuda.get_device_capability() < (12, 0):
        pytest.skip("requires SM120+")


def _encode_row_base_csf(
    scale_u8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode dense ``[E, rows, cols]`` uint8 UE8M0 scales into row-base CSF."""
    experts, rows, cols = scale_u8.shape
    flat = scale_u8.reshape(experts * rows, cols).to(torch.int32)
    row_base = flat.min(dim=1).values.clamp(max=247)
    delta = flat - row_base.unsqueeze(1)
    is_exc = (delta < 0) | (delta > 1)
    bit_vals = (delta == 1).to(torch.uint8)
    packed_cols = (cols + 7) // 8
    padded = torch.zeros(
        (experts * rows, packed_cols * 8), dtype=torch.uint8, device=scale_u8.device
    )
    padded[:, :cols] = bit_vals
    shifts = torch.arange(8, dtype=torch.uint8, device=scale_u8.device)
    bitplane = (
        (padded.view(experts * rows, packed_cols, 8) << shifts)
        .sum(dim=-1)
        .to(torch.uint8)
    )
    exc_mask_flat = is_exc.reshape(-1)
    exc_index = torch.nonzero(exc_mask_flat, as_tuple=False).reshape(-1).to(torch.int32)
    exceptions = flat.reshape(-1)[exc_mask_flat].to(torch.uint8)
    return (
        row_base.to(torch.uint8).contiguous(),
        bitplane.contiguous(),
        exceptions.contiguous(),
        exc_index.contiguous(),
    )


def _synthetic_per_expert_v2_sidecar(
    *,
    experts: int = 4,
    hidden: int = 512,
    intermediate: int = 128,
    world_size: int = 1,
    rank: int = 0,
    layer: int = 0,
    alphabet: str = "e4m3",
    compander_scale: float = 2.0,
    seed: int = 228,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Build a synthetic per-expert v2 sidecar with non-trivial boundary vectors and CSF scales."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rates_order = ("k2", "k4")
    k2_cnt = experts // 2
    k4_cnt = experts - k2_cnt
    counts = {"k2": k2_cnt, "p25": 0, "k3": 0, "k4": k4_cnt}
    rate_codes = [RATE_CODE["k2"]] * k2_cnt + [RATE_CODE["k4"]] * k4_cnt
    slots = list(range(k2_cnt)) + list(range(k4_cnt))

    w13_scale = torch.randint(
        118,
        132,
        (experts, 2 * intermediate, hidden // 32),
        generator=gen,
        dtype=torch.int32,
    ).to(torch.uint8)
    w2_scale = torch.randint(
        118,
        132,
        (experts, hidden, intermediate // 32),
        generator=gen,
        dtype=torch.int32,
    ).to(torch.uint8)
    w13_rb, w13_bp, w13_ex, w13_ei = _encode_row_base_csf(w13_scale)
    w2_rb, w2_bp, w2_ex, w2_ei = _encode_row_base_csf(w2_scale)

    gate_up_suh = (
        0.5 + 0.5 * torch.rand(hidden, generator=gen, dtype=torch.float32)
    ).to(torch.float16)
    inter_scales = (
        0.5
        + 0.5
        * torch.rand((experts, 3 * intermediate), generator=gen, dtype=torch.float32)
    ).to(torch.float16)
    down_svh = (0.5 + 0.5 * torch.rand(hidden, generator=gen, dtype=torch.float32)).to(
        torch.float16
    )

    tensors: dict[str, torch.Tensor] = {
        "expert_rate_u8": torch.tensor(rate_codes, dtype=torch.uint8),
        "expert_slot_u16": torch.tensor(slots, dtype=torch.uint16),
        "w13_scale_csf_base": w13_rb,
        "w13_scale_csf_bitplane": w13_bp,
        "w13_scale_csf_exceptions": w13_ex,
        "w13_scale_csf_exc_index": w13_ei,
        "w2_scale_csf_base": w2_rb,
        "w2_scale_csf_bitplane": w2_bp,
        "w2_scale_csf_exceptions": w2_ex,
        "w2_scale_csf_exc_index": w2_ei,
        "gate_up_suh_fp16": gate_up_suh,
        "intermediate_scales_fp16": inter_scales,
        "down_svh_fp16": down_svh,
        "coupled_sign_draw_u8": torch.zeros(experts, dtype=torch.uint8),
    }
    for rate in rates_order:
        cnt = counts[rate]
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
        "layer": str(layer),
        "rank": str(rank),
        "tp_size": str(world_size),
        "world_size": str(world_size),
        "law": "procedural-npk",
        "alphabet": alphabet,
        "compander_scale": str(compander_scale),
        "scale": "ue8m0-k32",
        "activation": "silu-cap10",
        "pair_mix_multiplier": str(PAIR_MIX_MULTIPLIER),
        "pair_mix_increment": str(PAIR_MIX_INCREMENT),
        "rate_set": ",".join(rates_order),
        "rate_assignment_sha256": "e" * 64,
        "csf_encoding": CSF_ROW_BASE_ENCODING,
        "sha256_w13_scale_ue8m0": tensor_sha256(w13_scale),
        "sha256_w2_scale_ue8m0": tensor_sha256(w2_scale),
        **{f"experts_{rate}": str(count) for rate, count in counts.items()},
    }
    for name in ("gate_up_suh_fp16", "intermediate_scales_fp16", "down_svh_fp16"):
        metadata[f"sha256_{name}"] = tensor_sha256(tensors[name])
    return tensors, metadata


class _RecordingTensorSource(P8TensorSource):
    """P8TensorSource that records every accessed tensor key."""

    def __init__(self, tensors, metadata, *, forbidden_prefixes: tuple[str, ...] = ()):
        super().__init__(tensors, metadata)
        self.accessed: list[str] = []
        self._forbidden = forbidden_prefixes

    def get_tensor(self, name: str):
        self.accessed.append(name)
        for prefix in self._forbidden:
            if name.startswith(prefix):
                raise AssertionError(f"unexpected eager tensor read: {name}")
        return super().get_tensor(name)


def _min_external_pool_bytes(*, experts: int, hidden: int, intermediate: int) -> int:
    return max(experts * 2 * intermediate * 16, experts * hidden * 16)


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


@pytest.mark.parametrize("world_size", [1, 2, 3, 6])
def test_p8_native_non_tp4_rejects_non_coupled_schema(world_size: int) -> None:
    """All non-TP4 world sizes enforce the full-coupled schema consistently."""
    meta = {
        "schema": "glm53-p8-identity-mcg-tp4-rank.v1",
        "boundary": "identity",
        "layer": "0",
        "rank": "0",
        "world_size": str(world_size),
        "bits": "4",
        "alphabet": "e4m3",
        "scale": "ue8m0-k32",
        "law": "procedural-mcg-alpha2",
        "ldlq": "false",
    }
    with pytest.raises(
        RuntimeError, match=f"TP{world_size} port only supports the full-coupled schema"
    ):
        P8NativeTPMoE(
            P8TensorSource({}, meta),
            layer=0,
            tp_rank=0,
            world_size=world_size,
            device=torch.device("cpu"),
            topk=2,
            hidden=512,
            intermediate=128,
            options=P8RuntimeOptions(small_m_scheduler=False),
        )


def test_prepare_trellismx_p8_external_experts_rejects_non_external_runtime() -> None:
    """prepare_trellismx_p8_external_experts rejects runtimes without external_stream_pool=True."""
    fake_rt = SimpleNamespace(external_stream_pool=False)
    with pytest.raises(ValueError, match="external_stream_pool=True"):
        prepare_trellismx_p8_external_experts(fake_rt, {}, top_k=6)


def test_p8_external_stream_pool_skips_trellis_reads_and_aliases_base_views() -> None:
    """External-pool init skips disk trellis reads, resident reads once, and w13 base views alias."""
    experts, hidden, intermediate = 4, 512, 128
    tensors, metadata = _synthetic_per_expert_v2_sidecar(
        experts=experts, hidden=hidden, intermediate=intermediate, world_size=1
    )
    min_bytes = _min_external_pool_bytes(
        experts=experts, hidden=hidden, intermediate=intermediate
    )
    pool = torch.zeros(min_bytes, dtype=torch.uint8)
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )

    ext_src = _RecordingTensorSource(
        tensors, metadata, forbidden_prefixes=("w13_trellis_", "w2_trellis_")
    )
    ext_rt = P8NativeTPMoE(
        ext_src,
        layer=0,
        tp_rank=0,
        world_size=1,
        device=torch.device("cpu"),
        topk=2,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
        external_stream_pool=pool,
    )
    assert ext_rt.external_stream_pool is True
    assert ext_rt.w13_stream.data_ptr() == pool.data_ptr()
    assert ext_rt.w2_stream.data_ptr() == pool.data_ptr()
    assert ext_rt.w13_expert_base_upload.dtype == torch.int64
    assert ext_rt.w2_expert_base.dtype == torch.int64
    assert ext_rt.w13_expert_base.shape == (2, experts)
    assert ext_rt.w13_expert_base_upload.shape == (2 * experts,)
    # w13_expert_base aliases w13_expert_base_upload so writes through either view stay coherent.
    assert (
        ext_rt.w13_expert_base.untyped_storage().data_ptr()
        == ext_rt.w13_expert_base_upload.untyped_storage().data_ptr()
    )
    big_gate = (1 << 33) + 64
    big_up = (1 << 33) + 128
    ext_rt.w13_expert_base[0, 2] = big_gate
    ext_rt.w13_expert_base[1, 2] = big_up
    assert int(ext_rt.w13_expert_base_upload[4].item()) == big_gate
    assert int(ext_rt.w13_expert_base_upload[5].item()) == big_up

    # Resident mode reads each trellis bank exactly once (no duplicate disk load).
    res_src = _RecordingTensorSource(tensors, metadata)
    P8NativeTPMoE(
        res_src,
        layer=0,
        tp_rank=0,
        world_size=1,
        device=torch.device("cpu"),
        topk=2,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )
    for key in ("w13_trellis_k2", "w13_trellis_k4", "w2_trellis_k2", "w2_trellis_k4"):
        assert res_src.accessed.count(key) == 1


def test_p8_external_stream_pool_validation_and_atomic_rebind() -> None:
    """Constructor and bind_external_stream_pool validate alignment/size/mode atomically."""
    experts, hidden, intermediate = 4, 512, 128
    tensors, metadata = _synthetic_per_expert_v2_sidecar(
        experts=experts, hidden=hidden, intermediate=intermediate, world_size=1
    )
    min_bytes = _min_external_pool_bytes(
        experts=experts, hidden=hidden, intermediate=intermediate
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )

    # Non-per-expert uniform sidecar fails closed before reading trellis payloads.
    uni_meta = {
        "schema": "glm53-p8-identity-mcg-tp4-rank.v1",
        "boundary": "identity",
        "layer": "0",
        "rank": "0",
        "world_size": "4",
        "bits": "4",
        "alphabet": "e4m3",
        "scale": "ue8m0-k32",
        "law": "procedural-mcg-alpha2",
        "ldlq": "false",
    }
    uni_src = _RecordingTensorSource(
        {}, uni_meta, forbidden_prefixes=("w13_trellis", "w2_trellis")
    )
    with pytest.raises(RuntimeError, match="requires per-expert rate sidecar"):
        P8NativeTPMoE(
            uni_src,
            layer=0,
            tp_rank=0,
            world_size=4,
            device=torch.device("cpu"),
            topk=2,
            hidden=hidden,
            intermediate=intermediate,
            options=P8RuntimeOptions(small_m_scheduler=False),
            external_stream_pool=torch.zeros(min_bytes, dtype=torch.uint8),
        )

    # Build a valid pool plus invalid pools for constructor and rebind checks.
    raw = torch.zeros(min_bytes + 64, dtype=torch.uint8)
    align_off = (16 - (raw.data_ptr() % 16)) % 16
    pool_a = raw[align_off : align_off + min_bytes]
    assert pool_a.is_contiguous() and pool_a.data_ptr() % 16 == 0
    misaligned = raw[align_off + 4 : align_off + 4 + min_bytes]
    assert misaligned.data_ptr() % 16 != 0
    non_contig = torch.zeros(min_bytes * 2, dtype=torch.uint8)[::2]
    assert not non_contig.is_contiguous()
    undersized = raw[align_off : align_off + min_bytes - 16]

    bad_pools: list[tuple[object, str]] = [
        ("not-a-tensor", "contiguous 16-byte-aligned"),
        (non_contig, "contiguous 16-byte-aligned"),
        (misaligned, "contiguous 16-byte-aligned"),
        (raw[align_off : align_off + min_bytes + 1], "byte size divisible by 16"),
        (raw[align_off : align_off + min_bytes + 4], "byte size divisible by 16"),
        (raw[align_off : align_off + min_bytes + 8], "byte size divisible by 16"),
        (raw[align_off : align_off + min_bytes + 12], "byte size divisible by 16"),
        (undersized, "too small for a single max-rate expert slab"),
    ]
    for bad_pool, pattern in bad_pools:
        with pytest.raises(ValueError, match=pattern):
            P8NativeTPMoE(
                P8TensorSource(tensors, metadata),
                layer=0,
                tp_rank=0,
                world_size=1,
                device=torch.device("cpu"),
                topk=2,
                hidden=hidden,
                intermediate=intermediate,
                options=opts,
                external_stream_pool=bad_pool,  # type: ignore[arg-type]
            )

    # Resident runtime rejects bind_external_stream_pool.
    res_rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        layer=0,
        tp_rank=0,
        world_size=1,
        device=torch.device("cpu"),
        topk=2,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )
    with pytest.raises(RuntimeError, match="requires an external_stream_pool"):
        res_rt.bind_external_stream_pool(pool_a)

    # Construct valid external runtime and test atomic rejection + valid rebind.
    ext_rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        layer=0,
        tp_rank=0,
        world_size=1,
        device=torch.device("cpu"),
        topk=2,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
        external_stream_pool=pool_a,
    )
    orig_w13_stream = ext_rt.w13_stream
    orig_w2_stream = ext_rt.w2_stream
    orig_w13_dummy = ext_rt.w13_dummy
    orig_w2_dummy = ext_rt.w2_dummy
    orig_w13_base_upload = ext_rt.w13_expert_base_upload
    orig_w2_base = ext_rt.w2_expert_base

    # Populate non-zero offsets before testing rejected rebinds: failed rebinds
    # must leave both pool handles AND base tables untouched.
    ext_rt.w13_expert_base_upload.fill_(4096)
    ext_rt.w2_expert_base.fill_(8192)

    for bad_pool, pattern in bad_pools:
        with pytest.raises(ValueError, match=pattern):
            ext_rt.bind_external_stream_pool(bad_pool)  # type: ignore[arg-type]
        # Atomicity: none of the stream/descriptor/base attributes moved on error.
        assert ext_rt.w13_stream is orig_w13_stream
        assert ext_rt.w2_stream is orig_w2_stream
        assert ext_rt.w13_dummy is orig_w13_dummy
        assert ext_rt.w2_dummy is orig_w2_dummy
        assert int(ext_rt.w13_expert_base_upload[0].item()) == 4096
        assert int(ext_rt.w2_expert_base[0].item()) == 8192

    # Valid rebind atomically moves stream + dummy descriptors to pool_b and
    # resets base tables in-place to zero while keeping handles & alias intact.
    if torch.cuda.is_available():
        wrong_dev_pool = torch.zeros(min_bytes, dtype=torch.uint8, device="cuda")
        with pytest.raises(ValueError, match="contiguous 16-byte-aligned"):
            ext_rt.bind_external_stream_pool(wrong_dev_pool)
        assert ext_rt.w13_stream is orig_w13_stream
        assert ext_rt.w2_stream is orig_w2_stream
        assert ext_rt.w13_dummy is orig_w13_dummy
        assert ext_rt.w2_dummy is orig_w2_dummy
    raw_b = torch.zeros(min_bytes + 64, dtype=torch.uint8)
    align_b = (16 - (raw_b.data_ptr() % 16)) % 16
    pool_b = raw_b[align_b : align_b + min_bytes + 16]
    ext_rt.bind_external_stream_pool(pool_b)
    assert ext_rt.w13_stream.data_ptr() == pool_b.data_ptr()
    assert ext_rt.w2_stream.data_ptr() == pool_b.data_ptr()
    assert ext_rt.w13_dummy.data_ptr() == pool_b.data_ptr()
    assert ext_rt.w2_dummy.data_ptr() == pool_b.data_ptr()
    assert ext_rt.w13_expert_base_upload is orig_w13_base_upload
    assert ext_rt.w2_expert_base is orig_w2_base
    assert torch.equal(
        ext_rt.w13_expert_base_upload, torch.zeros_like(ext_rt.w13_expert_base_upload)
    )
    assert torch.equal(ext_rt.w13_expert_base, torch.zeros_like(ext_rt.w13_expert_base))
    assert torch.equal(ext_rt.w2_expert_base, torch.zeros_like(ext_rt.w2_expert_base))


@pytest.mark.parametrize(
    ("experts", "hidden", "intermediate", "expected_pattern"),
    [
        # Dummy floor = 16 KiB < 32 KiB k4 expert slab -> slab floor rejects 16 KiB pool.
        (2, 512, 128, "single max-rate expert slab"),
        # Dummy floor = 32 KiB < 64 KiB k4 expert slab -> slab floor rejects 32 KiB pool.
        (4, 512, 256, "single max-rate expert slab"),
        # Dummy floor = 64 KiB > 32 KiB k4 expert slab -> dummy floor rejects 32 KiB pool.
        (8, 512, 128, "too small for dummy descriptors"),
    ],
)
def test_p8_external_stream_pool_enforces_single_expert_slab_and_dummy_floors(
    experts: int, hidden: int, intermediate: int, expected_pattern: str
) -> None:
    """External-pool init and rebind enforce both the single max-rate expert slab and dummy-descriptor floors."""
    tensors, metadata = _synthetic_per_expert_v2_sidecar(
        experts=experts, hidden=hidden, intermediate=intermediate, world_size=1
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )
    dummy_floor = max(experts * 2 * intermediate * 16, experts * hidden * 16)
    slab_floor = (hidden // 16) * (intermediate // 16) * RATE_TILE_U32["k4"] * 4
    too_small_bytes = min(dummy_floor, slab_floor)
    valid_bytes = max(dummy_floor, slab_floor)
    assert too_small_bytes < valid_bytes

    too_small_pool = torch.zeros(too_small_bytes, dtype=torch.uint8)
    valid_pool = torch.zeros(valid_bytes, dtype=torch.uint8)
    assert too_small_pool.data_ptr() % 16 == 0 and valid_pool.data_ptr() % 16 == 0

    with pytest.raises(ValueError, match=expected_pattern):
        P8NativeTPMoE(
            P8TensorSource(tensors, metadata),
            layer=0,
            tp_rank=0,
            world_size=1,
            device=torch.device("cpu"),
            topk=2,
            hidden=hidden,
            intermediate=intermediate,
            options=opts,
            external_stream_pool=too_small_pool,
        )

    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        layer=0,
        tp_rank=0,
        world_size=1,
        device=torch.device("cpu"),
        topk=2,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
        external_stream_pool=valid_pool,
    )
    rt.w13_expert_base_upload.fill_(1024)
    rt.w2_expert_base.fill_(2048)
    orig_stream = rt.w13_stream
    with pytest.raises(ValueError, match=expected_pattern):
        rt.bind_external_stream_pool(too_small_pool)
    assert rt.w13_stream is orig_stream
    assert int(rt.w13_expert_base_upload[0].item()) == 1024
    assert int(rt.w2_expert_base[0].item()) == 2048


def test_prepare_trellismx_p8_external_experts_gating_boundary_and_dynamic_verify() -> (
    None
):
    """prepare_trellismx_p8_external_experts gates non-compact/topk, slices boundary, and supports dynamic verify."""
    experts, hidden, intermediate, topk = 4, 512, 128, 2
    tensors, metadata = _synthetic_per_expert_v2_sidecar(
        experts=experts, hidden=hidden, intermediate=intermediate, world_size=1
    )
    min_bytes = _min_external_pool_bytes(
        experts=experts, hidden=hidden, intermediate=intermediate
    )
    pool = torch.zeros(min_bytes + 1024, dtype=torch.uint8)
    assert pool.data_ptr() % 16 == 0

    # Non-compact, non-CSF runtime is rejected cleanly up front.
    non_compact_rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        layer=0,
        tp_rank=0,
        world_size=1,
        device=torch.device("cpu"),
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=P8RuntimeOptions(
            compact_scale_storage=False,
            csf_inline_scales=False,
        ),
        external_stream_pool=pool,
    )
    with pytest.raises(ValueError, match="csf_inline_scales=True or .*compact_scale"):
        prepare_trellismx_p8_external_experts(non_compact_rt, metadata, top_k=topk)

    # Compact / CSF runtime validates top_k, slices boundary, and tolerates dynamic offset updates.
    for csf_inline in (False, True):
        opts = P8RuntimeOptions(
            compact_scale_storage=True,
            compact_input_storage=True,
            csf_inline_scales=csf_inline,
        )
        rt = P8NativeTPMoE(
            P8TensorSource(tensors, metadata),
            layer=0,
            tp_rank=0,
            world_size=1,
            device=torch.device("cpu"),
            topk=topk,
            hidden=hidden,
            intermediate=intermediate,
            options=opts,
            external_stream_pool=pool,
        )
        with pytest.raises(
            ValueError, match="top_k=6 does not match P8 runtime topk=2"
        ):
            prepare_trellismx_p8_external_experts(rt, metadata, top_k=6)

        attached = prepare_trellismx_p8_external_experts(rt, metadata, top_k=topk)
        rec = attached._impl.representation.value
        assert torch.equal(rec.boundary.gate_up_suh, tensors["gate_up_suh_fp16"])
        assert torch.equal(rec.boundary.down_svh, tensors["down_svh_fp16"])
        verify_trellismx_p8_attachment(attached)

        # Dynamic in-place 64-bit offset updates must pass verify_trellismx_p8_attachment().
        rt.w13_expert_base[0].copy_(
            torch.tensor(
                [(1 << 32) + 16 * i for i in range(experts)], dtype=torch.int64
            )
        )
        rt.w13_expert_base[1].copy_(
            torch.tensor(
                [(1 << 32) + 256 + 16 * i for i in range(experts)], dtype=torch.int64
            )
        )
        rt.w2_expert_base.copy_(
            torch.tensor(
                [(1 << 33) + 32 * i for i in range(experts)], dtype=torch.int64
            )
        )
        verify_trellismx_p8_attachment(attached)

        # Misaligned non-negative offsets (not multiples of 4 uint32 words) fail verify.
        for bad_rem in (1, 2, 3):
            saved_w13 = int(rt.w13_expert_base_upload[0].item())
            rt.w13_expert_base_upload[0] = (1 << 32) + bad_rem
            with pytest.raises(
                TrellisMxP8IncompatibleError, match="multiples of 4 uint32 words"
            ):
                verify_trellismx_p8_attachment(attached)
            rt.w13_expert_base_upload[0] = saved_w13

            saved_w2 = int(rt.w2_expert_base[0].item())
            rt.w2_expert_base[0] = (1 << 33) + bad_rem
            with pytest.raises(
                TrellisMxP8IncompatibleError, match="multiples of 4 uint32 words"
            ):
                verify_trellismx_p8_attachment(attached)
            rt.w2_expert_base[0] = saved_w2
        verify_trellismx_p8_attachment(attached)

        # Mutating the immutable expert_rate table in-place must fail verification.
        orig_rate0 = int(rt.expert_rate[0].item())
        rt.expert_rate[0] = (orig_rate0 + 1) % 4
        with pytest.raises(
            TrellisMxP8IncompatibleError,
            match="external-vs-resident bundle mismatch",
        ):
            verify_trellismx_p8_attachment(attached)
        rt.expert_rate[0] = orig_rate0
        verify_trellismx_p8_attachment(attached)

        # Rebinding the external pool resets stale offsets to 0 and invalidates
        # the pinned stream handle on the existing attachment.
        new_pool = torch.zeros(min_bytes + 2048, dtype=torch.uint8)
        rt.bind_external_stream_pool(new_pool)
        assert torch.equal(
            rt.w13_expert_base_upload, torch.zeros_like(rt.w13_expert_base_upload)
        )
        assert torch.equal(rt.w2_expert_base, torch.zeros_like(rt.w2_expert_base))
        with pytest.raises(TrellisMxP8IncompatibleError):
            verify_trellismx_p8_attachment(attached)


@pytest.mark.parametrize(
    ("case_name", "csf_inline", "down_remainder", "launch_cfg", "token_counts"),
    [
        ("direct_m32_dense", False, "rp2", P8LaunchConfig(direct_tile_m=32), (1, 4)),
        ("dx2_dense", False, "dx2", None, (1, 17)),
        ("serving_csf_inline", True, "rp2", None, (1, 17)),
    ],
)
def test_p8_external_pool_offsets_beyond_single_layer_fc2_paths(
    case_name: str,
    csf_inline: bool,
    down_remainder: str,
    launch_cfg: P8LaunchConfig | None,
    token_counts: tuple[int, ...],
) -> None:
    """External-pool offsets strictly past single-layer w13/w2 extents match resident bit-exact on all FC2 paths."""
    _require_sm120()
    dev = torch.device("cuda")
    experts, hidden, intermediate, topk = 4, 512, 128, 2
    tensors, metadata = _synthetic_per_expert_v2_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        world_size=1,
        alphabet="e4m3",
        compander_scale=2.0,
        seed=505,
    )
    opts = P8RuntimeOptions(
        down_remainder=down_remainder,
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=csf_inline,
    )

    res_rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        layer=0,
        tp_rank=0,
        world_size=1,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )

    # Compute the exact static single-layer descriptor extents from _impl.py:12968-12977
    # and place both W13 and W2 payloads STRICTLY BEYOND those bounds in an external pool.
    tr_bits = int(res_rt.trellis_bits)
    single_layer_w13_u32 = (
        experts * 2 * (hidden // 16) * (intermediate // 16) * 8 * tr_bits
    )
    single_layer_w2_u32 = experts * (intermediate // 16) * (hidden // 16) * 8 * tr_bits
    w13_offset_u32 = ((single_layer_w13_u32 + 64) + 3) & ~3
    w2_offset_u32 = (
        (w13_offset_u32 + res_rt.w13_stream.numel() + single_layer_w2_u32 + 64) + 3
    ) & ~3
    total_u32 = ((w2_offset_u32 + res_rt.w2_stream.numel() + 64) + 3) & ~3

    # Poison the leading single-layer region so skipped cp.async or offset-0 reads fail loudly.
    pool_u32 = torch.full((total_u32,), 0x5A5A5A5A, dtype=torch.int32, device=dev)
    pool_u32[w13_offset_u32 : w13_offset_u32 + res_rt.w13_stream.numel()].copy_(
        res_rt.w13_stream
    )
    pool_u32[w2_offset_u32 : w2_offset_u32 + res_rt.w2_stream.numel()].copy_(
        res_rt.w2_stream
    )
    pool_bytes = pool_u32.view(torch.uint8)
    assert pool_bytes.data_ptr() % 16 == 0 and pool_bytes.nbytes % 16 == 0

    ext_src = _RecordingTensorSource(
        tensors, metadata, forbidden_prefixes=("w13_trellis_", "w2_trellis_")
    )
    ext_rt = P8NativeTPMoE(
        ext_src,
        layer=0,
        tp_rank=0,
        world_size=1,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
        external_stream_pool=pool_bytes,
    )
    attached = prepare_trellismx_p8_external_experts(ext_rt, metadata, top_k=topk)
    ext_rt.w13_expert_base_upload.copy_(res_rt.w13_expert_base_upload + w13_offset_u32)
    ext_rt.w2_expert_base.copy_(res_rt.w2_expert_base + w2_offset_u32)
    assert int(ext_rt.w2_expert_base.min().item()) > single_layer_w2_u32
    assert int(ext_rt.w13_expert_base_upload.min().item()) > single_layer_w13_u32
    verify_trellismx_p8_attachment(attached)

    max_tokens = max(token_counts)
    res_spec = res_rt.launch_spec(launch_cfg)
    ext_spec = ext_rt.launch_spec(launch_cfg)
    res_rt.install_compiled_programs(
        compile_p8_programs(res_spec, max_tokens, 0), max_tokens, launch_cfg
    )
    ext_rt.install_compiled_programs(
        compile_p8_programs(ext_spec, max_tokens, 0), max_tokens, launch_cfg
    )
    (res_scratch_spec,) = res_rt.scratch_specs(dev, max_tokens, launch_cfg)
    (ext_scratch_spec,) = ext_rt.scratch_specs(dev, max_tokens, launch_cfg)
    res_scratch = torch.full(
        (res_scratch_spec.nbytes,), 0x5A, dtype=torch.uint8, device=dev
    )
    ext_scratch = torch.full(
        (ext_scratch_spec.nbytes,), 0x5A, dtype=torch.uint8, device=dev
    )

    for tokens in token_counts:
        torch.manual_seed(600 + tokens)
        x = (
            torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.01
        ).contiguous()
        ids = torch.randint(0, experts, (tokens, topk), device=dev, dtype=torch.int32)
        for row in range(tokens):
            if ids[row, 0] == ids[row, 1]:
                ids[row, 1] = (ids[row, 0] + 1) % experts
        w = torch.softmax(
            torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
        )

        out_res = torch.empty_like(x)
        out_ext = torch.empty_like(x)
        res_rt(x, w, ids, out=out_res, scratch=res_scratch, config=launch_cfg)
        ext_rt(x, w, ids, out=out_ext, scratch=ext_scratch, config=launch_cfg)
        torch.cuda.synchronize()
        assert torch.isfinite(out_res).all()
        assert torch.isfinite(out_ext).all()
        assert float(out_res.float().pow(2).mean().sqrt().item()) > 1.0
        assert torch.equal(out_ext, out_res), (
            f"{case_name} tokens={tokens} max_abs="
            f"{float((out_ext.float() - out_res.float()).abs().max().item())}"
        )


def test_p8_external_pool_64bit_offset_past_int32_word_boundary() -> None:
    """True 64-bit uint32-word offsets > INT32_MAX (>8 GiB bytes) match resident bit-exact on SM120."""
    _require_sm120()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 12 * (1 << 30):
        pytest.skip(
            f"requires >= 12 GiB free VRAM; got {free_bytes / (1 << 30):.1f} GiB"
        )

    dev = torch.device("cuda")
    experts, hidden, intermediate, topk = 4, 512, 128, 2
    tensors, metadata = _synthetic_per_expert_v2_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        world_size=1,
        alphabet="e4m3",
        compander_scale=2.0,
        seed=707,
    )

    # Strictly above signed 32-bit INT32_MAX in uint32 words (> 8 GiB byte offset!).
    w13_offset_u32 = (1 << 31) + 4096
    res_csf = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        layer=0,
        tp_rank=0,
        world_size=1,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=P8RuntimeOptions(
            compact_scale_storage=True,
            compact_input_storage=True,
            csf_inline_scales=True,
        ),
    )
    w2_offset_u32 = ((w13_offset_u32 + res_csf.w13_stream.numel() + 4096) + 3) & ~3
    total_u32 = ((w2_offset_u32 + res_csf.w2_stream.numel() + 64) + 3) & ~3

    pool_u32 = torch.empty((total_u32,), dtype=torch.int32, device=dev)
    pool_u32[:1024].fill_(0x5A5A5A5A)
    pool_u32[w13_offset_u32 : w13_offset_u32 + res_csf.w13_stream.numel()].copy_(
        res_csf.w13_stream
    )
    pool_u32[w2_offset_u32 : w2_offset_u32 + res_csf.w2_stream.numel()].copy_(
        res_csf.w2_stream
    )
    pool_bytes = pool_u32.view(torch.uint8)

    try:
        for csf_inline, launch_cfg, tokens in (
            (True, None, 1),
            (True, None, 17),
            (False, P8LaunchConfig(direct_tile_m=32), 1),
        ):
            opts = P8RuntimeOptions(
                compact_scale_storage=True,
                compact_input_storage=True,
                csf_inline_scales=csf_inline,
            )
            res_rt = (
                res_csf
                if csf_inline
                else P8NativeTPMoE(
                    P8TensorSource(tensors, metadata),
                    layer=0,
                    tp_rank=0,
                    world_size=1,
                    device=dev,
                    topk=topk,
                    hidden=hidden,
                    intermediate=intermediate,
                    options=opts,
                )
            )
            ext_rt = P8NativeTPMoE(
                P8TensorSource(tensors, metadata),
                layer=0,
                tp_rank=0,
                world_size=1,
                device=dev,
                topk=topk,
                hidden=hidden,
                intermediate=intermediate,
                options=opts,
                external_stream_pool=pool_bytes,
            )
            ext_rt.w13_expert_base_upload.copy_(
                res_rt.w13_expert_base_upload + w13_offset_u32
            )
            ext_rt.w2_expert_base.copy_(res_rt.w2_expert_base + w2_offset_u32)
            assert int(ext_rt.w13_expert_base_upload.min().item()) > (1 << 31)
            assert int(ext_rt.w2_expert_base.min().item()) > (1 << 31)

            res_rt.install_compiled_programs(
                compile_p8_programs(res_rt.launch_spec(launch_cfg), tokens, 0),
                tokens,
                launch_cfg,
            )
            ext_rt.install_compiled_programs(
                compile_p8_programs(ext_rt.launch_spec(launch_cfg), tokens, 0),
                tokens,
                launch_cfg,
            )
            (scratch_spec,) = ext_rt.scratch_specs(dev, tokens, launch_cfg)
            scratch = torch.zeros(scratch_spec.nbytes, dtype=torch.uint8, device=dev)

            torch.manual_seed(800 + tokens)
            x = (
                torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.01
            ).contiguous()
            ids = torch.randint(
                0, experts, (tokens, topk), device=dev, dtype=torch.int32
            )
            for row in range(tokens):
                if ids[row, 0] == ids[row, 1]:
                    ids[row, 1] = (ids[row, 0] + 1) % experts
            w = torch.softmax(
                torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
            )

            out_res = torch.empty_like(x)
            out_ext = torch.empty_like(x)
            res_rt(x, w, ids, out=out_res, scratch=scratch, config=launch_cfg)
            ext_rt(x, w, ids, out=out_ext, scratch=scratch, config=launch_cfg)
            torch.cuda.synchronize()
            assert torch.isfinite(out_ext).all()
            assert float(out_ext.float().pow(2).mean().sqrt().item()) > 1.0
            assert torch.equal(out_ext, out_res)
    finally:
        del pool_bytes, pool_u32
        torch.cuda.empty_cache()


def test_p8_external_pool_rebind_to_smaller_pool_resets_offsets_and_launches_safely() -> (
    None
):
    """Rebinding from a large pool with huge offsets to a minimal single-slab pool resets offsets and launches safely."""
    _require_sm120()
    dev = torch.device("cuda")
    experts, hidden, intermediate, topk = 4, 512, 256, 2
    tensors, metadata = _synthetic_per_expert_v2_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        world_size=1,
        alphabet="e4m3",
        compander_scale=2.0,
        seed=909,
    )
    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=True,
    )

    slab_bytes = (hidden // 16) * (intermediate // 16) * RATE_TILE_U32["k4"] * 4
    dummy_floor = max(experts * 2 * intermediate * 16, experts * hidden * 16)
    small_pool_bytes = max(slab_bytes, dummy_floor)
    assert slab_bytes == 65536 and dummy_floor == 32768 and small_pool_bytes == 65536

    # Initial large pool (~32 MiB) with offsets far past small_pool_bytes.
    large_pool = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device=dev)
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        layer=0,
        tp_rank=0,
        world_size=1,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
        external_stream_pool=large_pool,
    )
    orig_w13_base_upload = rt.w13_expert_base_upload
    orig_w2_base = rt.w2_expert_base
    # Populate large 4-word-aligned offsets that would OOB small_pool by >100x if left stale.
    rt.w13_expert_base_upload.fill_(4 * 1024 * 1024)
    rt.w2_expert_base.fill_(6 * 1024 * 1024)

    # Rebind to a minimal single-slab pool: stale offsets must reset to 0 in-place.
    small_pool = torch.zeros(small_pool_bytes, dtype=torch.uint8, device=dev)
    rt.bind_external_stream_pool(small_pool)
    assert rt.w13_expert_base_upload is orig_w13_base_upload
    assert rt.w2_expert_base is orig_w2_base
    assert torch.equal(
        rt.w13_expert_base_upload, torch.zeros_like(rt.w13_expert_base_upload)
    )
    assert torch.equal(rt.w13_expert_base, torch.zeros_like(rt.w13_expert_base))
    assert torch.equal(rt.w2_expert_base, torch.zeros_like(rt.w2_expert_base))

    # Immediate zero-init warmup launch on small_pool (both m=1 direct and m=17 grouped)
    # must execute without OOB faults and produce finite outputs.
    for tokens in (1, 17):
        rt.install_compiled_programs(
            compile_p8_programs(rt.program_spec, tokens, 0), tokens
        )
        (scratch_spec,) = rt.scratch_specs(dev, tokens)
        scratch = torch.zeros(scratch_spec.nbytes, dtype=torch.uint8, device=dev)
        torch.manual_seed(910 + tokens)
        x = (
            torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.01
        ).contiguous()
        ids = torch.randint(0, experts, (tokens, topk), device=dev, dtype=torch.int32)
        for row in range(tokens):
            if ids[row, 0] == ids[row, 1]:
                ids[row, 1] = (ids[row, 0] + 1) % experts
        w = torch.softmax(
            torch.randn(tokens, topk, device=dev, dtype=torch.float32), dim=-1
        )
        out = torch.empty_like(x)
        rt(x, w, ids, out=out, scratch=scratch)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()


def test_p8_cooperative_launch_clamps_to_green_context_and_replays_in_cuda_graph() -> None:
    """Cooperative P8 frontend clamps launch_mac to visible SMs under Green Contexts and graphs."""
    _require_sm120()
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    dev = torch.device("cuda", 0)
    experts, hidden, intermediate, topk = 4, 512, 128, 2
    tensors, metadata = _synthetic_per_expert_v2_sidecar(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        world_size=1,
        alphabet="e4m3",
        compander_scale=2.0,
        seed=505,
    )
    opts = P8RuntimeOptions(
        down_remainder="rp2",
        compact_scale_storage=True,
        compact_input_storage=True,
        csf_inline_scales=False,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        layer=0,
        tp_rank=0,
        world_size=1,
        device=dev,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        options=opts,
    )
    launch_cfg = P8LaunchConfig(direct_tile_m=32)
    rt.install_compiled_programs(
        compile_p8_programs(rt.launch_spec(launch_cfg), 4, 0), 4, launch_cfg
    )
    (scratch_spec,) = rt.scratch_specs(dev, 4, launch_cfg)
    scratch = torch.zeros(scratch_spec.nbytes, dtype=torch.uint8, device=dev)

    torch.manual_seed(601)
    x = (torch.randn(4, hidden, device=dev, dtype=torch.bfloat16) * 0.01).contiguous()
    ids = torch.randint(0, experts, (4, topk), device=dev, dtype=torch.int32)
    for row in range(4):
        if ids[row, 0] == ids[row, 1]:
            ids[row, 1] = (ids[row, 0] + 1) % experts
    w = torch.softmax(torch.randn(4, topk, device=dev, dtype=torch.float32), dim=-1)

    out_eager = torch.empty_like(x)
    rt(x, w, ids, out=out_eager, scratch=scratch, config=launch_cfg)
    torch.cuda.synchronize()
    assert torch.isfinite(out_eager).all()
    assert float(out_eager.float().pow(2).mean().sqrt().item()) > 1.0

    streams, resources = split_device_green_ctx_by_sm_count(dev, [16])
    assert 8 <= int(resources[0].sm.smCount) < 188
    out_green = torch.empty_like(x)
    with torch.cuda.stream(streams[0]):
        rt(x, w, ids, out=out_green, scratch=scratch, config=launch_cfg)
    streams[0].synchronize()
    assert torch.equal(out_green, out_eager)

    out_graph = torch.empty_like(x)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(streams[0]):
            with torch.cuda.graph(graph, stream=streams[0]):
                rt(x, w, ids, out=out_graph, scratch=scratch, config=launch_cfg)
            graph.replay()
        streams[0].synchronize()
        assert torch.equal(out_graph, out_eager)
    finally:
        graph.reset()
