"""PRQ2 (NRV2) and PRQ3 (NRV3) G16/G32/G64/G128 dense storage, TC-GEMV, and A16 GEMM tests."""

from __future__ import annotations

import pytest
import torch

_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _device():
    from ..conftest import require_b12x

    return require_b12x()


def _pack_prq3_seeds(
    seeds_12bit: torch.Tensor, *, dtype: torch.dtype = torch.int32
) -> torch.Tensor:
    """Pack [..., 8] 12-bit seeds into [..., 3] little-endian 32-bit words."""
    assert seeds_12bit.shape[-1] % 8 == 0
    s = seeds_12bit.to(torch.int64).reshape(*seeds_12bit.shape[:-1], -1, 8)
    s0, s1, s2, s3, s4, s5, s6, s7 = [s[..., i] & 0xFFF for i in range(8)]
    w0 = s0 | (s1 << 12) | ((s2 & 0xFF) << 24)
    w1 = (s2 >> 8) | (s3 << 4) | (s4 << 16) | ((s5 & 0xF) << 28)
    w2 = (s5 >> 4) | (s6 << 8) | (s7 << 20)
    words = torch.stack((w0, w1, w2), dim=-1).reshape(*seeds_12bit.shape[:-1], -1)
    if dtype == torch.uint32:
        return words.to(torch.uint32)
    return (words & 0xFFFFFFFF).to(torch.uint32).view(torch.int32)


def _unpack_prq3_seeds(words: torch.Tensor) -> torch.Tensor:
    """Unpack [..., 3*M] little-endian 32-bit words into [..., 8*M] 12-bit seeds."""
    w = words.view(torch.uint32).to(torch.int64).reshape(*words.shape[:-1], -1, 3)
    w0, w1, w2 = w[..., 0], w[..., 1], w[..., 2]
    s0 = w0 & 0xFFF
    s1 = (w0 >> 12) & 0xFFF
    s2 = ((w0 >> 24) | ((w1 & 0xF) << 8)) & 0xFFF
    s3 = (w1 >> 4) & 0xFFF
    s4 = (w1 >> 16) & 0xFFF
    s5 = ((w1 >> 28) | ((w2 & 0xFF) << 4)) & 0xFFF
    s6 = (w2 >> 8) & 0xFFF
    s7 = (w2 >> 20) & 0xFFF
    return torch.stack((s0, s1, s2, s3, s4, s5, s6, s7), dim=-1).reshape(
        *words.shape[:-1], -1
    )


def _make_scales(
    n: int, k: int, group_size: int, *, all_scales: bool = False
) -> torch.Tensor:
    cols = k // group_size
    idx = torch.arange(n * cols, dtype=torch.int64).reshape(n, cols)
    if all_scales:
        # Cycle through all 254 finite signed E4M3 bytes (excluding 0x7F and 0xFF NaN).
        raw = ((idx % 127) | (((idx // 127) % 2) << 7)).to(torch.uint8)
        return raw.view(torch.float8_e4m3fn)
    # Mix positive/negative finite scales with bounded magnitude for matmul parity.
    vals = torch.tensor(
        [0.03125, -0.0625, 0.046875, -0.03125, 0.0625, -0.046875, 0.0, -0.0],
        dtype=torch.float32,
    )
    return vals[idx % len(vals)].to(torch.float8_e4m3fn)


def _prq2_weights(n: int, k: int, group_size: int, *, all_scales: bool = False):
    seeds = (
        torch.arange(n * (k // 8), dtype=torch.int64).reshape(n, k // 8) % 65536
    ).to(torch.uint16)
    scales = _make_scales(n, k, group_size, all_scales=all_scales)
    words = (seeds.to(torch.int64) * 1664525 + 1013904223) & 0xFFFFFFFF
    codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(n, k)
    reference = (
        _E2M1_LUT[codes] * scales.float().repeat_interleave(group_size, dim=1)
    ).bfloat16()
    return seeds, scales, reference


def _prq3_weights(
    n: int,
    k: int,
    group_size: int,
    *,
    all_scales: bool = False,
    seed_dtype: torch.dtype = torch.int32,
):
    raw_seeds = torch.arange(n * (k // 4), dtype=torch.int64).reshape(n, k // 4) % 4096
    packed = _pack_prq3_seeds(raw_seeds, dtype=seed_dtype)
    scales = _make_scales(n, k, group_size, all_scales=all_scales)
    words = (raw_seeds * 1664525 + 1013904223) & 0xFFFF
    codes = ((words[..., None] >> (4 * torch.arange(4))) & 15).reshape(n, k)
    reference = (
        _E2M1_LUT[codes] * scales.float().repeat_interleave(group_size, dim=1)
    ).bfloat16()
    return packed, scales, reference


def _assert_close(actual: torch.Tensor, expected: torch.Tensor):
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected.float()).norm()
    assert (error / expected.float().norm().clamp_min(1e-12)).item() < 0.004
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=0.015, atol=0.03125
    )


def _reference_mm(source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return (source.float() @ reference.float().T).bfloat16()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def test_prq_normative_vectors_cpu():
    """Verify PRQ2 (section 7.1) and PRQ3 (section 7.2) normative vectors."""
    # PRQ2 expansion: W(s) = (1664525 * s + 1013904223) mod 2^32.
    prq2_vectors = {
        0x0000: 0x3C6EF35F,
        0x0001: 0x3C88596C,
        0x1234: 0x0AC49803,
        0xFFFF: 0xA2628D52,
    }
    for seed, expected in prq2_vectors.items():
        actual = (1664525 * seed + 1013904223) & 0xFFFFFFFF
        assert actual == expected

    # PRQ3 packing: 8 x 12-bit seeds -> 3 x little-endian uint32 words.
    vec_seeds = torch.tensor(
        [[0x001, 0x002, 0x003, 0x004, 0x005, 0x006, 0x007, 0xFFF]], dtype=torch.int64
    )
    packed = _pack_prq3_seeds(vec_seeds, dtype=torch.uint32)
    assert packed[0].tolist() == [0x03002001, 0x60050040, 0xFFF00700]
    assert torch.equal(_unpack_prq3_seeds(packed), vec_seeds)

    # PRQ3 expansion: W(s) = (1664525 * s + 1013904223) mod 2^16.
    prq3_vectors = {
        0x000: 0xF35F,
        0x001: 0x596C,
        0xABC: 0x66EB,
        0xFFF: 0x5D52,
    }
    for seed, expected in prq3_vectors.items():
        actual = (1664525 * seed + 1013904223) & 0xFFFF
        assert actual == expected


def test_prq_pack_weight_api_contract():
    device = _device()
    from b12x.gemm import blockscaled

    n, k = 128, 256
    # PRQ2 recipe aliases and explicit strings.
    for group_size, expected_codec in (
        (None, "nrv2"),
        (128, "nrv2"),
        (64, "nrv2_g64"),
        (32, "nrv2_g32"),
        (16, "nrv2_g16"),
    ):
        g = 128 if group_size is None else group_size
        seeds, scales, _ = _prq2_weights(n, k, g)
        seeds_d, scales_d = seeds.to(device), scales.to(device)
        for alias in ("nrv2", "prq2"):
            w = blockscaled.pack_weight(
                seeds_d, scales_d, recipe=alias, group_size=group_size
            )
            assert w.codec == expected_codec
            assert w.values.shape == (n, k // 4)
            assert w.metadata.shape == (k // 256, n, 256 // g)
        if group_size is not None:
            explicit = f"nrv2_g{g}"
            w = blockscaled.pack_weight(seeds_d, scales_d, recipe=explicit)
            assert w.codec == expected_codec

    # PRQ3 recipe aliases, explicit strings, and int32/uint32 seed dtypes.
    for group_size in (None, 128, 64, 32, 16):
        g = 128 if group_size is None else group_size
        expected_codec = f"nrv3_g{g}"
        for seed_dtype in (torch.int32, torch.uint32):
            seeds, scales, _ = _prq3_weights(n, k, g, seed_dtype=seed_dtype)
            seeds_d, scales_d = seeds.to(device), scales.to(device)
            for alias in ("nrv3", "prq3"):
                w = blockscaled.pack_weight(
                    seeds_d, scales_d, recipe=alias, group_size=group_size
                )
                assert w.codec == expected_codec
                assert w.values.shape == (n, (3 * k) // 8)
                assert w.metadata.shape == (k // 256, n, 256 // g)
            w_exp = blockscaled.pack_weight(seeds_d, scales_d, recipe=expected_codec)
            assert w_exp.codec == expected_codec

    # Reject NaN scale bytes 0x7F and 0xFF for both PRQ2 and PRQ3.
    s2, sc2, _ = _prq2_weights(n, k, 16)
    s3, sc3, _ = _prq3_weights(n, k, 16)
    for nan_byte in (0x7F, 0xFF):
        bad2 = sc2.clone()
        bad2.view(torch.uint8)[0, 0] = nan_byte
        with pytest.raises(ValueError, match="finite"):
            blockscaled.pack_weight(
                s2.to(device), bad2.to(device), recipe="nrv2", group_size=16
            )
        bad3 = sc3.clone()
        bad3.view(torch.uint8)[0, 0] = nan_byte
        with pytest.raises(ValueError, match="finite"):
            blockscaled.pack_weight(
                s3.to(device), bad3.to(device), recipe="nrv3", group_size=16
            )

    # Reject conflicting explicit recipe and group_size, and unsupported group sizes.
    with pytest.raises(ValueError, match="conflicts"):
        blockscaled.pack_weight(
            s2.to(device), sc2.to(device), recipe="nrv2_g16", group_size=32
        )
    with pytest.raises(ValueError, match="conflicts"):
        blockscaled.pack_weight(
            s3.to(device), sc3.to(device), recipe="nrv3_g16", group_size=64
        )
    with pytest.raises(ValueError, match="group_size"):
        blockscaled.pack_weight(
            s2.to(device), sc2.to(device), recipe="nrv2", group_size=8
        )


def test_prq_normative_vectors_on_gpu_tc_gemv_and_dense():
    """Verify exact GPU decoding of normative PRQ2/PRQ3 vectors on both paths."""
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    # PRQ2 normative vectors in row 0, first 4 seeds (32 weights).
    n, k = 16, 256
    seeds2 = torch.zeros((n, k // 8), dtype=torch.uint16)
    norm_s2 = [0x0000, 0x0001, 0x1234, 0xFFFF]
    norm_w2 = [0x3C6EF35F, 0x3C88596C, 0x0AC49803, 0xA2628D52]
    for idx, val in enumerate(norm_s2):
        seeds2[0, idx] = val
    scales2 = torch.ones((n, k // 16), dtype=torch.float8_e4m3fn)
    scales2[0, 1] = torch.tensor(-1.0, dtype=torch.float8_e4m3fn)
    w2 = blockscaled.pack_weight(
        seeds2.to(device), scales2.to(device), recipe="nrv2_g16"
    )
    expected_row0 = torch.zeros(32, dtype=torch.float32)
    for idx, word in enumerate(norm_w2):
        scale = -1.0 if (idx * 8) >= 16 else 1.0
        for nib in range(8):
            expected_row0[idx * 8 + nib] = _E2M1_LUT[(word >> (4 * nib)) & 0xF] * scale

    eye32 = torch.eye(k, dtype=torch.bfloat16, device=device)[:32].contiguous()
    with prepared(eye32, w2, activation_mode="a16") as plan_tc:
        assert plan_tc.selection.config.a16_backend == "tc_gemv"
        out_tc = blockscaled.mm(eye32, w2, plan=plan_tc)
    torch.testing.assert_close(
        out_tc[:, 0].cpu(), expected_row0.bfloat16(), rtol=0, atol=0
    )

    eye_full = torch.eye(k, dtype=torch.bfloat16, device=device)
    with prepared(
        eye_full,
        w2,
        activation_mode="a16",
        override=blockscaled.BlockscaledConfig(
            mode="a16", tile_m=16, tile_n=64, tile_k=256, split_k=1
        ),
    ) as plan_dense:
        out_dense = blockscaled.mm(eye_full, w2, plan=plan_dense)
    torch.testing.assert_close(
        out_dense[:32, 0].cpu(), expected_row0.bfloat16(), rtol=0, atol=0
    )

    # PRQ3 normative packing vector + normative expansion vectors in row 0.
    raw_s3 = torch.zeros((n, k // 4), dtype=torch.int64)
    pack_vec = [0x001, 0x002, 0x003, 0x004, 0x005, 0x006, 0x007, 0xFFF]
    exp_vec = [0x000, 0x001, 0xABC, 0xFFF, 0x000, 0x001, 0xABC, 0xFFF]
    raw_s3[0, 0:8] = torch.tensor(pack_vec, dtype=torch.int64)
    raw_s3[0, 8:16] = torch.tensor(exp_vec, dtype=torch.int64)
    packed3 = _pack_prq3_seeds(raw_s3, dtype=torch.int32)
    assert packed3[0, 0:3].view(torch.uint32).tolist() == [
        0x03002001,
        0x60050040,
        0xFFF00700,
    ]
    scales3 = torch.ones((n, k // 16), dtype=torch.float8_e4m3fn)
    scales3[0, 1] = torch.tensor(-1.0, dtype=torch.float8_e4m3fn)
    w3 = blockscaled.pack_weight(
        packed3.to(device), scales3.to(device), recipe="nrv3_g16"
    )
    expected3 = torch.zeros(64, dtype=torch.float32)
    for idx, s_val in enumerate(pack_vec + exp_vec):
        word = (1664525 * s_val + 1013904223) & 0xFFFF
        scale = -1.0 if 16 <= idx * 4 < 32 else 1.0
        for nib in range(4):
            expected3[idx * 4 + nib] = _E2M1_LUT[(word >> (4 * nib)) & 0xF] * scale

    eye64 = torch.eye(k, dtype=torch.bfloat16, device=device)
    # Check both 32-row halves through TC-GEMV.
    for start in (0, 32):
        sl = eye64[start : start + 32].contiguous()
        with prepared(sl, w3, activation_mode="a16") as plan_tc3:
            assert plan_tc3.selection.config.a16_backend == "tc_gemv"
            out_tc3 = blockscaled.mm(sl, w3, plan=plan_tc3)
        torch.testing.assert_close(
            out_tc3[:, 0].cpu(),
            expected3[start : start + 32].bfloat16(),
            rtol=0,
            atol=0,
        )

    # Check all 64 weights through dense A16 GEMM (both tile_k=128 and tile_k=256).
    for tk in (128, 256):
        with prepared(
            eye64,
            w3,
            activation_mode="a16",
            override=blockscaled.BlockscaledConfig(
                mode="a16", tile_m=16, tile_n=64, tile_k=tk, split_k=1
            ),
        ) as plan_d3:
            out_d3 = blockscaled.mm(eye64, w3, plan=plan_d3)
        torch.testing.assert_close(
            out_d3[:64, 0].cpu(), expected3.bfloat16(), rtol=0, atol=0
        )


@pytest.mark.parametrize("group_size", [16, 32, 64, 128])
def test_prq2_all_seeds_and_finite_scales_exact_tc_gemv_and_dense(group_size):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    # 1024 * (512 / 8) = 65536 seeds -> covers every uint16 seed and all 254 signed E4M3 scales.
    n, k = 1024, 512
    seeds, scales, reference = _prq2_weights(n, k, group_size, all_scales=True)
    weight = blockscaled.pack_weight(
        seeds.to(device), scales.to(device), recipe="nrv2", group_size=group_size
    )
    eye = torch.eye(k, dtype=torch.bfloat16, device=device)

    # Dense A16 GEMM covers full K=512 in one call.
    for bm, bn, bk in ((16, 128, 256), (8, 64, 128)):
        with prepared(
            eye,
            weight,
            activation_mode="a16",
            override=blockscaled.BlockscaledConfig(
                mode="a16", tile_m=bm, tile_n=bn, tile_k=bk, split_k=1
            ),
        ) as plan:
            actual = blockscaled.mm(eye, weight, plan=plan)
        torch.testing.assert_close(actual, reference.T.to(device), rtol=0, atol=0)

    # TC-GEMV (M=32) covers a 32-row slice across every group_size and split_k.
    sl = eye[:32].contiguous()
    for split_k in (1, 2):
        with prepared(
            sl,
            weight,
            activation_mode="a16",
            override=blockscaled.BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=32,
                tile_k=256,
                split_k=split_k,
                mma_warps=2 if split_k == 1 else 1,
                a16_backend="tc_gemv",
            ),
        ) as plan:
            actual = blockscaled.mm(sl, weight, plan=plan)
        torch.testing.assert_close(actual, reference.T[:32].to(device), rtol=0, atol=0)


@pytest.mark.parametrize("group_size", [16, 32, 64, 128])
def test_prq3_all_seeds_and_finite_scales_exact_tc_gemv_and_dense(group_size):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    # 128 * (512 / 4) = 16384 seeds -> covers all 4096 12-bit seeds across all 8 bit slots
    # and all 254 finite signed E4M3 scale values.
    n, k = 128, 512
    packed, scales, reference = _prq3_weights(
        n, k, group_size, all_scales=True, seed_dtype=torch.uint32
    )
    weight = blockscaled.pack_weight(
        packed.to(device), scales.to(device), recipe="nrv3", group_size=group_size
    )
    eye = torch.eye(k, dtype=torch.bfloat16, device=device)

    for bm, bn, bk in ((16, 128, 256), (16, 64, 128), (8, 64, 128)):
        with prepared(
            eye,
            weight,
            activation_mode="a16",
            override=blockscaled.BlockscaledConfig(
                mode="a16", tile_m=bm, tile_n=bn, tile_k=bk, split_k=1
            ),
        ) as plan:
            actual = blockscaled.mm(eye, weight, plan=plan)
        torch.testing.assert_close(actual, reference.T.to(device), rtol=0, atol=0)

    # TC-GEMV across both split_k=1 and split_k=2.
    sl = eye[:32].contiguous()
    for split_k in (1, 2):
        with prepared(
            sl,
            weight,
            activation_mode="a16",
            override=blockscaled.BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=16,
                tile_k=256,
                split_k=split_k,
                mma_warps=2 if split_k == 1 else 1,
                a16_backend="tc_gemv",
            ),
        ) as plan:
            actual = blockscaled.mm(sl, weight, plan=plan)
        torch.testing.assert_close(actual, reference.T[:32].to(device), rtol=0, atol=0)


@pytest.mark.parametrize(
    "recipe,n,k",
    [
        ("nrv2_g16", 8192, 4096),  # Mamba z_proj
        ("nrv2_g16", 5376, 4096),  # shared_experts.up_proj
        ("nrv3_g16", 5376, 4096),  # shared_experts.up_proj
        ("nrv3_g128", 5376, 4096),  # shared_experts.up_proj
        ("nrv2_g16", 4096, 5376),  # shared_experts.down_proj (K = 21 * 256)
        ("nrv3_g16", 4096, 5376),  # shared_experts.down_proj (K = 21 * 256)
        ("nrv3_g32", 4096, 5376),  # shared_experts.down_proj (K = 21 * 256)
        ("nrv2_g16", 136, 768),  # N8-aligned (non-128) tail
        ("nrv3_g16", 136, 768),  # N8-aligned (non-128) tail
    ],
)
@pytest.mark.parametrize("m", [1, 8, 128, 512])
def test_prq_production_shapes_default_dispatch_and_parity(recipe, n, k, m):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    group_size = int(recipe.split("_g")[1])
    if recipe.startswith("nrv2"):
        seeds, scales, reference = _prq2_weights(n, k, group_size)
    else:
        seeds, scales, reference = _prq3_weights(n, k, group_size)

    weight = blockscaled.pack_weight(seeds.to(device), scales.to(device), recipe=recipe)
    assert weight.codec == recipe
    gen = torch.Generator(device=device).manual_seed(1000 + m + n + k)
    source = torch.randn(m, k, dtype=torch.bfloat16, device=device, generator=gen)
    with prepared(source, weight, activation_mode="a16") as plan:
        cfg = plan.selection.config
        assert cfg.mode == "a16"
        if m <= 32:
            assert cfg.a16_backend == "tc_gemv"
        else:
            assert cfg.a16_backend == "auto"
        actual = blockscaled.mm(source, weight, plan=plan)
    expected = _reference_mm(source, reference.to(device))
    _assert_close(actual, expected)


@pytest.mark.parametrize(
    "recipe,n,k",
    [
        ("nrv2_g16", 8192, 4096),  # Mamba z_proj
        ("nrv3_g16", 5376, 4096),  # shared_experts.up_proj
        ("nrv3_g128", 5376, 4096),  # shared_experts.up_proj
        ("nrv2_g16", 4096, 5376),  # shared_experts.down_proj (K = 21 * 256)
        ("nrv3_g16", 4096, 5376),  # shared_experts.down_proj (K = 21 * 256)
        ("nrv3_g32", 4096, 5376),  # shared_experts.down_proj (K = 21 * 256)
    ],
)
def test_prq_prefill_m4096_parity(recipe, n, k):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    m = 4096
    group_size = int(recipe.split("_g")[1])
    if recipe.startswith("nrv2"):
        seeds, scales, reference = _prq2_weights(n, k, group_size)
    else:
        seeds, scales, reference = _prq3_weights(n, k, group_size)
    weight = blockscaled.pack_weight(seeds.to(device), scales.to(device), recipe=recipe)
    gen = torch.Generator(device=device).manual_seed(77 + n + k)
    source = torch.randn(m, k, dtype=torch.bfloat16, device=device, generator=gen)
    with prepared(source, weight, activation_mode="a16") as plan:
        assert plan.selection.config.mode == "a16"
        assert plan.selection.config.a16_backend == "auto"
        actual = blockscaled.mm(source, weight, plan=plan)
    expected = _reference_mm(source, reference.to(device))
    _assert_close(actual, expected)


@pytest.mark.parametrize("recipe", ["nrv2_g16", "nrv3_g16"])
@pytest.mark.parametrize("m", [32, 33])
def test_prq_tc_gemv_to_dense_boundary(recipe, m):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = 512, 768
    group_size = 16
    if recipe.startswith("nrv2"):
        seeds, scales, reference = _prq2_weights(n, k, group_size)
    else:
        seeds, scales, reference = _prq3_weights(n, k, group_size)
    weight = blockscaled.pack_weight(seeds.to(device), scales.to(device), recipe=recipe)
    gen = torch.Generator(device=device).manual_seed(303 + m)
    source = torch.randn(m, k, dtype=torch.bfloat16, device=device, generator=gen)
    with prepared(source, weight, activation_mode="a16") as plan:
        expected_backend = "tc_gemv" if m <= 32 else "auto"
        assert plan.selection.config.a16_backend == expected_backend
        actual = blockscaled.mm(source, weight, plan=plan)
    _assert_close(actual, _reference_mm(source, reference.to(device)))


@pytest.mark.parametrize("recipe", ["nrv2_g16", "nrv3_g16"])
def test_prq_tc_gemv_strided_source(recipe):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    m, n, k = 8, 512, 768
    group_size = 16
    if recipe.startswith("nrv2"):
        seeds, scales, reference = _prq2_weights(n, k, group_size)
    else:
        seeds, scales, reference = _prq3_weights(n, k, group_size)
    weight = blockscaled.pack_weight(seeds.to(device), scales.to(device), recipe=recipe)
    gen = torch.Generator(device=device).manual_seed(808)
    # Stride(0) = k + 8 (8-element aligned, non-contiguous, non-32B-aligned stride).
    backing = torch.randn(m, k + 8, dtype=torch.bfloat16, device=device, generator=gen)
    source = backing[:, :k]
    assert not source.is_contiguous()
    with prepared(source, weight, activation_mode="a16") as plan:
        assert plan.selection.config.a16_backend == "tc_gemv"
        actual = blockscaled.mm(source, weight, plan=plan)
    _assert_close(actual, _reference_mm(source.contiguous(), reference.to(device)))


@pytest.mark.parametrize(
    "recipe,m,split_k",
    [
        ("nrv2_g16", 1, 1),
        ("nrv2_g16", 8, 4),
        ("nrv3_g16", 1, 1),
        ("nrv3_g16", 8, 4),
        ("nrv3_g32", 128, 2),
    ],
)
def test_prq_cuda_graph_capture_and_poisoned_scratch(recipe, m, split_k):
    device = _device()
    from b12x.gemm import blockscaled
    from b12x.preparation.types import require_prepared
    from ._blockscaled import prepared

    n, k = 512, 1024
    group_size = int(recipe.split("_g")[1])
    if recipe.startswith("nrv2"):
        seeds, scales, reference = _prq2_weights(n, k, group_size)
    else:
        seeds, scales, reference = _prq3_weights(n, k, group_size)
    weight = blockscaled.pack_weight(seeds.to(device), scales.to(device), recipe=recipe)
    reference_d = reference.to(device)

    gen = torch.Generator(device=device).manual_seed(555 + m)
    initial = torch.randn(m, k, dtype=torch.bfloat16, device=device, generator=gen)
    source = initial.clone()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    workspace = torch.full((32 << 20,), 0xA5, dtype=torch.uint8, device=device)

    if m <= 32:
        override = blockscaled.BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=256,
            split_k=split_k,
            mma_warps=1 if split_k == 4 else 4,
            a16_backend="tc_gemv",
        )
    else:
        override = blockscaled.BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=128,
            tile_k=256,
            split_k=split_k,
        )

    with prepared(
        source,
        weight,
        out=out,
        workspace=workspace,
        activation_mode="a16",
        override=override,
    ) as plan:
        state = require_prepared(plan, "gemm.blockscaled_precision", source.device)
        # Warmup with poisoned workspace.
        workspace.fill_(0xFF)
        blockscaled.mm(source, weight, out=out, workspace=workspace, plan=plan)
        _assert_close(out, _reference_mm(initial, reference_d))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            blockscaled.mm(source, weight, out=out, workspace=workspace, plan=plan)
        try:
            for changed in (-initial, torch.randn_like(initial)):
                source.copy_(changed)
                workspace.fill_(0x5A)
                out.fill_(float("nan"))
                graph.replay()
                _assert_close(out, _reference_mm(changed, reference_d))
        finally:
            graph.reset()
        assert state.workspace is None


def _make_normalized_scales(n: int, k: int, group_size: int) -> torch.Tensor:
    """Signed E4M3 scales spanning [-448, 448] paired with small FP32 global_scale."""
    cols = k // group_size
    idx = torch.arange(n * cols, dtype=torch.int64).reshape(n, cols)
    vals = torch.tensor(
        [112.0, -224.0, 320.0, -448.0, 192.0, -160.0, 256.0, -96.0],
        dtype=torch.float32,
    )
    return vals[idx % len(vals)].to(torch.float8_e4m3fn)


def _prq2_scaled_weights(n: int, k: int, group_size: int, global_scale_val: float):
    seeds = (
        torch.arange(n * (k // 8), dtype=torch.int64).reshape(n, k // 8) % 65536
    ).to(torch.uint16)
    scales = _make_normalized_scales(n, k, group_size)
    words = (seeds.to(torch.int64) * 1664525 + 1013904223) & 0xFFFFFFFF
    codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(n, k)
    reference_f32 = (
        _E2M1_LUT[codes] * scales.float().repeat_interleave(group_size, dim=1)
    ) * float(global_scale_val)
    return seeds, scales, reference_f32


def _prq3_scaled_weights(n: int, k: int, group_size: int, global_scale_val: float):
    raw_seeds = torch.arange(n * (k // 4), dtype=torch.int64).reshape(n, k // 4) % 4096
    packed = _pack_prq3_seeds(raw_seeds, dtype=torch.int32)
    scales = _make_normalized_scales(n, k, group_size)
    words = (raw_seeds * 1664525 + 1013904223) & 0xFFFF
    codes = ((words[..., None] >> (4 * torch.arange(4))) & 15).reshape(n, k)
    reference_f32 = (
        _E2M1_LUT[codes] * scales.float().repeat_interleave(group_size, dim=1)
    ) * float(global_scale_val)
    return packed, scales, reference_f32


def test_prq_global_scale_pack_contract():
    device = _device()
    from b12x.gemm import blockscaled

    n, k = 128, 256
    s2, sc2, _ = _prq2_weights(n, k, 16)
    s3, sc3, _ = _prq3_weights(n, k, 128)
    s2_d, sc2_d = s2.to(device), sc2.to(device)
    s3_d, sc3_d = s3.to(device), sc3.to(device)

    gs0 = torch.tensor(1.5e-4, dtype=torch.float32, device=device)
    gs1 = torch.tensor([2.5e-3], dtype=torch.float32, device=device)
    for recipe, seeds_d, scales_d in (
        ("nrv2_g16", s2_d, sc2_d),
        ("nrv3_g128", s3_d, sc3_d),
    ):
        w_none = blockscaled.pack_weight(seeds_d, scales_d, recipe=recipe)
        assert w_none.global_scale is None
        for gs in (gs0, gs1):
            allocated = []

            def alloc(shape, *, dtype, device):
                buf = torch.empty(shape, dtype=dtype, device=device)
                allocated.append(buf)
                return buf

            w = blockscaled.pack_weight(
                seeds_d, scales_d, recipe=recipe, global_scale=gs, allocate=alloc
            )
            assert w.global_scale is not None
            assert w.global_scale.shape == (1,)
            assert w.global_scale.dtype == torch.float32
            assert torch.equal(w.global_scale, gs.reshape(1))
            assert any(buf.data_ptr() == w.global_scale.data_ptr() for buf in allocated)

        for bad in (
            torch.tensor(0.0, dtype=torch.float32, device=device),
            torch.tensor(-1e-4, dtype=torch.float32, device=device),
            torch.tensor(float("nan"), dtype=torch.float32, device=device),
            torch.tensor(float("inf"), dtype=torch.float32, device=device),
            torch.tensor([1e-4, 2e-4], dtype=torch.float32, device=device),
            torch.tensor(1e-4, dtype=torch.bfloat16, device=device),
            torch.tensor(1e-4, dtype=torch.float32, device="cpu"),
        ):
            with pytest.raises(ValueError):
                blockscaled.pack_weight(
                    seeds_d, scales_d, recipe=recipe, global_scale=bad
                )
        with pytest.raises(ValueError, match="multiplier"):
            blockscaled.pack_weight(
                seeds_d,
                scales_d,
                recipe=recipe,
                global_scale=gs0,
                global_scale_kind="reciprocal",
            )


@pytest.mark.parametrize(
    "recipe,group_size,gs_val",
    [
        ("nrv2_g16", 16, 1.337e-4),
        ("nrv2_g32", 32, 2.75e-4),
        ("nrv2", 128, 1.664e-4),
        ("nrv3_g16", 16, 1.85e-4),
        ("nrv3_g32", 32, 9.2e-5),
        ("nrv3_g128", 128, 2.4e-3),
    ],
)
@pytest.mark.parametrize("m", [1, 8, 22, 64, 256])
def test_prq_dense_global_scale_a16_decode_and_prefill(recipe, group_size, gs_val, m):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = 512, 1024
    if recipe.startswith("nrv2"):
        seeds, scales, ref_f32 = _prq2_scaled_weights(n, k, group_size, gs_val)
    else:
        seeds, scales, ref_f32 = _prq3_scaled_weights(n, k, group_size, gs_val)
    gs = torch.tensor(gs_val, dtype=torch.float32, device=device)
    weight = blockscaled.pack_weight(
        seeds.to(device), scales.to(device), recipe=recipe, global_scale=gs
    )
    gen = torch.Generator(device=device).manual_seed(4100 + m + group_size)
    source = torch.randn(m, k, dtype=torch.bfloat16, device=device, generator=gen)
    with prepared(source, weight, activation_mode="a16") as plan:
        expected_backend = "tc_gemv" if m <= 32 else "auto"
        assert plan.selection.config.a16_backend == expected_backend
        actual = blockscaled.mm(source, weight, plan=plan)
    expected = _reference_mm(source, ref_f32.to(device))
    _assert_close(actual, expected)


@pytest.mark.parametrize("recipe,group_size", [("nrv2_g16", 16), ("nrv3_g16", 16)])
@pytest.mark.parametrize("m,split_k", [(8, 1), (8, 4), (64, 1), (64, 4)])
def test_prq_dense_global_scale_split_k_and_cuda_graph(recipe, group_size, m, split_k):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = 512, 1024
    gs_val = 2.15e-4
    if recipe.startswith("nrv2"):
        seeds, scales, ref_f32 = _prq2_scaled_weights(n, k, group_size, gs_val)
    else:
        seeds, scales, ref_f32 = _prq3_scaled_weights(n, k, group_size, gs_val)
    gs = torch.tensor(gs_val, dtype=torch.float32, device=device)
    weight = blockscaled.pack_weight(
        seeds.to(device), scales.to(device), recipe=recipe, global_scale=gs
    )
    ref_d = ref_f32.to(device)
    gen = torch.Generator(device=device).manual_seed(5100 + m + split_k)
    initial = torch.randn(m, k, dtype=torch.bfloat16, device=device, generator=gen)
    source = initial.clone()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    workspace = torch.full((32 << 20,), 0xA5, dtype=torch.uint8, device=device)

    if m <= 32:
        override = blockscaled.BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=256,
            split_k=split_k,
            mma_warps=1 if split_k == 4 else 4,
            a16_backend="tc_gemv",
        )
    else:
        override = blockscaled.BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=128,
            tile_k=256,
            split_k=split_k,
        )

    with prepared(
        source,
        weight,
        out=out,
        workspace=workspace,
        activation_mode="a16",
        override=override,
    ) as plan:
        blockscaled.mm(source, weight, out=out, workspace=workspace, plan=plan)
        _assert_close(out, _reference_mm(initial, ref_d))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            blockscaled.mm(source, weight, out=out, workspace=workspace, plan=plan)
        try:
            changed = -initial
            source.copy_(changed)
            workspace.fill_(0x5A)
            out.fill_(float("nan"))
            graph.replay()
            _assert_close(out, _reference_mm(changed, ref_d))
        finally:
            graph.reset()


def test_prq2_simt_gemv_global_scale():
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared

    n, k = 256, 512
    gs_val = 1.75e-4
    seeds, scales, ref_f32 = _prq2_scaled_weights(n, k, 128, gs_val)
    gs = torch.tensor(gs_val, dtype=torch.float32, device=device)
    weight = blockscaled.pack_weight(
        seeds.to(device), scales.to(device), recipe="nrv2", global_scale=gs
    )
    gen = torch.Generator(device=device).manual_seed(6100)
    source = torch.randn(1, k, dtype=torch.bfloat16, device=device, generator=gen)
    override = blockscaled.BlockscaledConfig(
        mode="a16", tile_m=1, tile_n=4, tile_k=256, split_k=1
    )
    with prepared(source, weight, activation_mode="a16", override=override) as plan:
        actual = blockscaled.mm(source, weight, plan=plan)
    _assert_close(actual, _reference_mm(source, ref_f32.to(device)))


@pytest.mark.parametrize("m", [1, 64, 256])
def test_prq2_w2a4_global_scale(m):
    device = _device()
    from b12x.gemm import blockscaled
    from ._blockscaled import prepared
    from .test_nrv2 import _expanded_nrv2_fp4

    n, k = 512, 1024
    gs_val = 1.5e-4
    seeds, scales, ref_f32 = _prq2_scaled_weights(n, k, 128, gs_val)
    gs = torch.tensor(gs_val, dtype=torch.float32, device=device)
    weight = blockscaled.pack_weight(
        seeds.to(device), scales.to(device), recipe="nrv2", global_scale=gs
    )
    payload, expanded_scales = _expanded_nrv2_fp4(seeds, scales)
    expanded = blockscaled.pack_weight(
        payload.to(device),
        expanded_scales.to(device),
        global_scale=gs,
        recipe="nvfp4",
    )
    gen = torch.Generator(device=device).manual_seed(7100 + m)
    source = torch.randn(m, k, dtype=torch.bfloat16, device=device, generator=gen)
    act_scale = torch.tensor([16.0], dtype=torch.float32, device=device)
    options = dict(activation_mode="quantized", activation_global_scale=act_scale)
    with prepared(source, expanded, **options) as nvfp4_plan:
        control = blockscaled.mm(
            source, expanded, plan=nvfp4_plan, activation_global_scale=act_scale
        )
    with prepared(source, weight, **options) as plan:
        assert plan.selection.config.mode == "quantized"
        actual = blockscaled.mm(
            source, weight, plan=plan, activation_global_scale=act_scale
        )
    _assert_close(actual, control)
    expected = _reference_mm(source, ref_f32.to(device))
    assert torch.isfinite(actual).all()
    rel_l2 = (
        actual.float() - expected.float()
    ).norm() / expected.float().norm().clamp_min(1e-12)
    assert rel_l2.item() < 0.12, f"W2A4 M={m} rel_l2={rel_l2.item()}"
