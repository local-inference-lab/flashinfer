"""NRV2 G128 storage and dense A16/A4 execution through the packed API."""

import importlib.util
from pathlib import Path
import sys

import pytest
import torch


def test_nrv2_storage_contract_does_not_change_generic_codecs():
    path = (
        Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/_lib/quant/block_codec.py"
    )
    spec = importlib.util.spec_from_file_location("nrv2_test_block_codec", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        nrv2 = module.dense_block_codec("nrv2")
        xxs = module.block_codec("iq2_xxs")
        with pytest.raises(ValueError, match="unsupported"):
            module.block_codec("nrv2")
        assert "nrv2" not in module.BLOCK_CODECS
        assert "nrv2" in module.DENSE_BLOCK_CODECS
        assert (
            nrv2.block_weights,
            nrv2.payload_bytes,
            nrv2.metadata_bytes,
            nrv2.pack_factor,
        ) == (
            xxs.block_weights,
            xxs.payload_bytes,
            xxs.metadata_bytes,
            xxs.pack_factor,
        )
        assert nrv2.lut_bytes() == 0
    finally:
        sys.modules.pop(spec.name, None)


def _device():
    from ..conftest import require_b12x

    return require_b12x()


def _weights(n, k, *, all_scales=False):
    # The arithmetic oracle stays independent of the production packing/decoder.
    seeds = torch.arange(n * (k // 8), dtype=torch.int64).reshape(n, k // 8)
    seeds = (seeds % 65536).to(torch.uint16)
    index = torch.arange(n * (k // 128)).reshape(n, k // 128)
    if all_scales:
        raw = ((index % 127) | (((index // 127) % 2) << 7)).to(torch.uint8)
        scales = raw.view(torch.float8_e4m3fn)
    else:
        scales = torch.where(index % 2 == 0, 0.03125, -0.0625).to(torch.float8_e4m3fn)
    words = (seeds.to(torch.int64) * 1664525 + 1013904223) & 0xFFFFFFFF
    codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(n, k)
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    )
    reference = (
        values[codes] * scales.float().repeat_interleave(128, dim=1)
    ).bfloat16()
    return seeds, scales, reference


def _assert_close(actual, expected):
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).norm()
    assert (error / expected.float().norm().clamp_min(1e-12)).item() < 0.004
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=0.015, atol=0.03125
    )


@pytest.mark.parametrize(
    "tile_m,tile_n,tile_k", [(16, 128, 256), (8, 64, 128), (1, 4, 256)]
)
def test_nrv2_storage_and_every_seed_matches_oracle(tile_m, tile_n, tile_k):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    # These dimensions cover all 65536 seeds and both scale bytes per block.
    n, k = 1024, 512
    seeds, scales, reference = _weights(n, k, all_scales=True)
    weight = blockscaled.pack_weight(seeds.to(device), scales.to(device), recipe="nrv2")
    restored = (
        weight.values.cpu()
        .view(n // 128, k // 256, 128, 64)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(torch.uint16)
        .reshape_as(seeds)
    )
    assert torch.equal(restored, seeds)
    restored_scales = weight.metadata.cpu().permute(1, 0, 2).contiguous()
    assert torch.equal(restored_scales.reshape(n, k // 128), scales.view(torch.uint8))
    assert weight.values.numel() + weight.metadata.numel() == (
        seeds.numel() * seeds.element_size() + scales.numel()
    )
    source = torch.eye(k, dtype=torch.bfloat16, device=device)
    with prepared(
        source,
        weight,
        activation_mode="a16",
        override=blockscaled.BlockscaledConfig(
            mode="a16", tile_m=tile_m, tile_n=tile_n, tile_k=tile_k, split_k=1
        ),
    ) as plan:
        actual = blockscaled.mm(source, weight, plan=plan)
    torch.testing.assert_close(actual, reference.T.to(device), rtol=0, atol=0)


@pytest.mark.parametrize(
    "recipe,m,n,k,expected",
    [
        ("nrv2", 1, 5376, 4096, (1, 4, 256, 1)),
        ("nrv2", 1, 264, 256, (1, 4, 256, 1)),
        ("nrv2", 1, 4096, 5376, (16, 64, 128, 1)),
        ("nrv2", 1, 136, 768, (16, 64, 128, 1)),
        ("nrv2", 2, 5376, 4096, (16, 64, 128, 1)),
        ("nrv2", 8, 5376, 4096, (16, 64, 128, 1)),
        ("nrv2", 4096, 5376, 4096, (16, 128, 256, 1)),
        ("iq2_xxs", 1, 5376, 4096, (16, 64, 256, 1)),
    ],
)
def test_nrv2_gemv_default_dispatch(recipe, m, n, k, expected):
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        _a16_default_config,
        _validate_config,
    )
    from b12x.preparation import DeviceIdentity

    device = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    query = BlockscaledQuery(
        recipe=recipe,
        num_tokens=m,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        activation_mode="a16",
        codegen={},
    )
    config = _a16_default_config(query, device)
    bm, bn, bk, split = expected
    assert config == BlockscaledConfig(
        mode="a16", tile_m=bm, tile_n=bn, tile_k=bk, split_k=split
    )
    _validate_config(query, config, device)


@pytest.mark.parametrize("m", [1, 2, 8])
def test_nrv2_gemv_search_is_m1_only(m, monkeypatch):
    from b12x.gemm.blockscaled._tuning import (
        TUNING,
        BlockscaledConfig,
        BlockscaledQuery,
        _validate_config,
    )
    from b12x.preparation import DeviceIdentity

    device = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    query = BlockscaledQuery(
        recipe="nrv2",
        num_tokens=m,
        in_features=768,
        padded_in_features=768,
        out_features=136,
        activation_mode="a16",
        codegen={},
    )
    monkeypatch.setattr(
        "b12x.gemm.blockscaled._tuning._codegen_snapshot", lambda: query.codegen
    )
    assert any(config.tile_n == 4 for _, config in TUNING.choices(query, device)) == (
        m == 1
    )
    # Explicit plans retain the kernel's dynamic-row support.
    _validate_config(
        query,
        BlockscaledConfig(mode="a16", tile_m=1, tile_n=4, tile_k=256, split_k=1),
        device,
    )


@pytest.mark.parametrize("n,k", [(5376, 4096), (264, 256), (136, 768)])
def test_nrv2_gemv_output_ownership_and_graph_replay(n, k):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    seeds, scales, reference = _weights(n, k)
    scales.view(torch.uint8)[::7] = 0
    reference[::7] = 0
    weight = blockscaled.pack_weight(seeds.to(device), scales.to(device), recipe="nrv2")
    reference = reference.to(device)
    initial = torch.randn(1, k, device=device, dtype=torch.bfloat16)
    source = initial.clone()
    override = (
        blockscaled.BlockscaledConfig(
            mode="a16", tile_m=1, tile_n=4, tile_k=256, split_k=1
        )
        if n < k
        else None
    )
    with prepared(source, weight, activation_mode="a16", override=override) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        assert state.config.tile_n == 4
        program = state.programs["gemm"]
        retained = blockscaled.mm(source, weight, plan=plan)
        saved = retained.clone()
        _assert_close(retained, (initial.float() @ reference.float().T).bfloat16())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = blockscaled.mm(source, weight, plan=plan)
        assert captured.data_ptr() != retained.data_ptr()
        try:
            for changed in (
                -initial,
                torch.zeros_like(initial),
                torch.randn_like(initial),
            ):
                source.copy_(changed)
                graph.replay()
                expected = (changed.float() @ reference.float().T).bfloat16()
                _assert_close(captured, expected)
                torch.testing.assert_close(retained, saved, rtol=0, atol=0)
                assert state.programs["gemm"] is program
        finally:
            graph.reset()


@pytest.mark.parametrize(
    "n,capacity,config",
    [
        (256, 4096, (16, 128, 256, 1)),
        (136, 65, (16, 128, 128, 4)),
        (256, 8, (8, 64, 128, 1)),
    ],
)
def test_nrv2_capacity_reuses_program_and_preserves_outputs(n, capacity, config):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    k = 768
    seeds, scales, reference = _weights(n, k)
    weight = blockscaled.pack_weight(seeds.to(device), scales.to(device), recipe="nrv2")
    reference = reference.to(device)
    torch.manual_seed(42)
    source = torch.randn(capacity, k, dtype=torch.bfloat16, device=device)
    bm, bn, bk, split = config
    with prepared(
        source,
        weight,
        activation_mode="a16",
        override=blockscaled.BlockscaledConfig(
            mode="a16", tile_m=bm, tile_n=bn, tile_k=bk, split_k=split
        ),
    ) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        program = state.programs["gemm"]
        retained = []
        for m in (1, 8, capacity, 1):
            x = source[:m]
            output = blockscaled.mm(x, weight, plan=plan)
            expected = (x.float() @ reference.float().T).bfloat16()
            _assert_close(output, expected)
            retained.append((output, output.clone()))
            changed = blockscaled.mm(-x, weight, plan=plan)
            _assert_close(changed, -expected)
            assert output.data_ptr() != changed.data_ptr()
            assert state.programs["gemm"] is program
        for output, saved in retained:
            torch.testing.assert_close(output, saved, rtol=0, atol=0)


def test_nrv2_rejects_nonfinite_scale_and_unsupported_geometry():
    device = _device()
    from b12x.gemm import blockscaled

    seeds, scales, _ = _weights(128, 256)
    seeds, scales = seeds.to(device), scales.to(device)
    invalid = scales.float()
    invalid[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        blockscaled.pack_weight(seeds, invalid.to(scales.dtype), recipe="nrv2")
    with pytest.raises(ValueError, match="G128"):
        blockscaled.pack_weight(seeds, scales[:, :1].contiguous(), recipe="nrv2")
    with pytest.raises(ValueError, match="K256"):
        blockscaled.pack_weight(seeds[:, :16].contiguous(), scales, recipe="nrv2")


@pytest.mark.parametrize(
    "recipe,mode,scaled,valid",
    [
        ("nrv2", "quantized", True, True),
        ("nrv2", "quantized", False, False),
        ("nrv2", "a16", False, True),
        ("nrv2", "a16", True, False),
        ("iq2_xxs", "quantized", True, False),
    ],
)
def test_nrv2_w2a4_precision_contract(recipe, mode, scaled, valid, monkeypatch):
    from b12x.gemm.blockscaled._tuning import (
        TUNING,
        BlockscaledQuery,
        _default_config,
        _validate_config,
        _validate_query,
    )
    from b12x.preparation import DeviceIdentity

    query = BlockscaledQuery(
        recipe=recipe,
        num_tokens=1,
        in_features=256,
        padded_in_features=256,
        out_features=128,
        activation_mode=mode,
        activation_scale_available=scaled,
        global_scale_kind="none",
        codegen={},
    )
    monkeypatch.setattr(
        "b12x.gemm.blockscaled._tuning._codegen_snapshot", lambda: query.codegen
    )
    device = DeviceIdentity("nvidia", (12, 1), 48, "GB10")

    def validate():
        _validate_query(query, device)
        selected = _default_config(query, device)
        _validate_config(query, selected, device)
        return selected

    if valid:
        assert validate().mode == mode
        assert {config.mode for _, config in TUNING.choices(query, device)} == {mode}
    else:
        with pytest.raises(ValueError):
            validate()


def _fp4_scale_offsets(rows, k, device):
    row = torch.arange(rows, device=device)[:, None]
    group = torch.arange(k // 16, device=device)[None, :]
    return (
        (row // 128 * ((k // 16 + 3) // 4) + group // 4) * 512
        + row % 32 * 16
        + row // 32 % 4 * 4
        + group % 4
    )


def _expanded_nrv2_fp4(seeds, scales):
    """Build a full FP4 comparison operand only inside the numerical test."""
    n, seed_k = seeds.shape
    k = seed_k * 8
    raw = scales.view(torch.uint8).to(torch.int64)
    sign = (raw >> 7).repeat_interleave(16, dim=1)
    words = (seeds.to(torch.int64) * 1664525 + 1013904223) & 0xFFFFFFFF
    words ^= sign * 0x88888888
    packed = ((words[..., None] >> (8 * torch.arange(4))) & 255).to(torch.uint8)
    packed = packed.reshape(n, k // 2)
    metadata = torch.zeros(
        ((n + 127) // 128) * ((k // 16 + 3) // 4) * 512, dtype=torch.uint8
    )
    metadata[_fp4_scale_offsets(n, k, "cpu")] = (
        (raw & 127).to(torch.uint8).repeat_interleave(8, dim=1)
    )
    return packed, metadata


def _quantized_activation_reference(state, source, activation_scale, weight_reference):
    m, k = source.shape
    values = state.workspace[: m * k // 2].view(m, k // 2).to(torch.int64)
    codes = torch.stack((values & 15, values >> 4), dim=-1).reshape(m, k)
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=source.device,
    )
    sf_start = state.offsets[0]
    scale_bytes = state.workspace[sf_start + _fp4_scale_offsets(m, k, source.device)]
    scales = scale_bytes.contiguous().view(torch.float8_e4m3fn).float()
    decoded = lut[codes] * scales.repeat_interleave(16, dim=1) / activation_scale
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return (decoded @ weight_reference.float().T).bfloat16()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.mark.parametrize(
    "m,n,k,gain",
    [
        (1, 128, 256, 1.0),
        (1, 136, 768, 2.0),
        (128, 128, 512, 1.0),
        (4096, 128, 256, 1.0),
    ],
)
def test_nrv2_w2a4_matches_quantized_reference_and_nvfp4(m, n, k, gain):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    seeds, scales, reference = _weights(n, k)
    payload, expanded_scales = _expanded_nrv2_fp4(seeds, scales)
    unit = torch.ones(1, device=device, dtype=torch.float32)
    activation_scale = torch.full_like(unit, gain)
    compact = blockscaled.pack_weight(
        seeds.to(device), scales.to(device), recipe="nrv2"
    )
    expanded = blockscaled.pack_weight(
        payload.to(device),
        expanded_scales.to(device),
        global_scale=unit,
        recipe="nvfp4",
    )
    generator = torch.Generator(device=device).manual_seed(317 + m)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    options = dict(
        activation_mode="quantized", activation_global_scale=activation_scale
    )
    with prepared(source, expanded, **options) as nvfp4_plan:
        control = blockscaled.mm(
            source, expanded, plan=nvfp4_plan, activation_global_scale=activation_scale
        )
    with prepared(source, compact, **options) as plan:
        assert plan.selection.config.mode == "quantized"
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        assert state.dense.lowering.weight_codec == "nrv2"
        actual = blockscaled.mm(
            source, compact, plan=plan, activation_global_scale=activation_scale
        )
        expected = _quantized_activation_reference(
            state, source, activation_scale, reference.to(device)
        )
        _assert_close(actual, expected)
        _assert_close(actual, control)
        before = actual.clone()
        if m == 1:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = blockscaled.mm(
                    source, compact, plan=plan, activation_global_scale=activation_scale
                )
            source.mul_(1.25)
            graph.replay()
            expected = _quantized_activation_reference(
                state, source, activation_scale, reference.to(device)
            )
            _assert_close(captured, expected)
            assert actual.data_ptr() != captured.data_ptr()
            assert torch.equal(actual, before)


def test_nrv2_w2a4_every_seed_and_signed_scale_matches_exact_oracle():
    """Exercise every seed and finite signed scale without activation quantization loss."""
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = 1024, 512
    seeds, scales, reference = _weights(n, k, all_scales=True)
    weight = blockscaled.pack_weight(seeds.to(device), scales.to(device), recipe="nrv2")
    # Six quantizes exactly to E2M1 with an exact unit SF16 scale.
    source = torch.eye(k, dtype=torch.bfloat16, device=device) * 6
    unit = torch.ones(1, dtype=torch.float32, device=device)
    with prepared(
        source,
        weight,
        activation_mode="quantized",
        activation_global_scale=unit,
    ) as plan:
        assert plan.selection.config.mode == "quantized"
        actual = blockscaled.mm(source, weight, plan=plan, activation_global_scale=unit)
    expected = (reference.T.to(device).float() * 6).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
