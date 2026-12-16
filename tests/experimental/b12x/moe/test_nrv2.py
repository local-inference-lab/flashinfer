"""NRV2 compact storage and fused MoE checks against an independent oracle."""

from __future__ import annotations

import pytest
import torch

from b12x.moe._shared.kernels.w4a16.nrv2 import pack_nrv2_matrix


def raw_weights(e, n, k, group):
    generator = torch.Generator().manual_seed(151)
    seeds = torch.randint(65536, (e, n, k // 8), generator=generator).to(torch.uint16)
    # Include signed zero, subnormal scales, and both signs of normal scales.
    values = torch.tensor(
        [0.0, -0.0, 2**-9, -(2**-9), 0.03125, -0.03125, 0.0625, -0.0625]
    )
    indices = torch.randint(len(values), (e, n, k // group), generator=generator)
    scales = values[indices].to(torch.float8_e4m3fn)
    return seeds, scales


def decode(seeds, scales, group):
    words = (seeds.long() * 1664525 + 1013904223) & 0xFFFFFFFF
    shifts = torch.arange(8, device=seeds.device) * 4
    indices = ((words[..., None] >> shifts) & 15).flatten(-2)
    values = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=seeds.device,
    )
    return values[indices] * scales.float().repeat_interleave(group, dim=-1)


@pytest.mark.parametrize("group", [16, 32, 64, 128])
def test_compact_storage_preserves_seeds_and_signed_scales(group):
    e, n, k = 3, 128, 256
    seeds, scales = raw_weights(e, n, k, group)
    packed, metadata = pack_nrv2_matrix(seeds, scales, group_size=group)
    restored = (
        packed.reshape(e, k // 16, n // 16, 8, 2)
        .transpose(-2, -1)
        .reshape(e, k // 16, n)
        .permute(0, 2, 1)
        .contiguous()
        .view(torch.uint16)
    )
    restored_scales = (
        metadata.reshape(e, k // group, n // 16, 8, 2)
        .transpose(-2, -1)
        .reshape(e, k // group, n)
        .permute(0, 2, 1)
    )
    assert torch.equal(restored, seeds)
    assert torch.equal(restored_scales, scales.view(torch.uint8))
    assert packed.numel() * 4 + metadata.numel() == seeds.numel() * 2 + scales.numel()
    assert (
        packed.untyped_storage().nbytes() + metadata.untyped_storage().nbytes()
        == seeds.numel() * 2 + scales.numel()
    )
    # A zero seed is a valid, nonzero codeword, never padding.
    assert (
        decode(
            torch.zeros((1, 1, 16), dtype=torch.uint16),
            torch.ones((1, 1, 1), dtype=torch.float8_e4m3fn),
            128,
        )
        .abs()
        .sum()
        > 0
    )


def test_invalid_layout_and_scales_fail_before_execution():
    seeds, scales = raw_weights(2, 128, 256, 128)
    with pytest.raises(ValueError, match="scale group"):
        pack_nrv2_matrix(seeds, scales, group_size=24)
    with pytest.raises(ValueError, match="divisible"):
        pack_nrv2_matrix(seeds[:, :127], scales[:, :127], group_size=128)
    invalid = scales.view(torch.uint8).clone()
    invalid[0, 0, 0] = 127
    with pytest.raises(ValueError, match="finite"):
        pack_nrv2_matrix(seeds, invalid.view(torch.float8_e4m3fn), group_size=128)


@pytest.mark.parametrize("group", [16, 32, 64, 128])
@pytest.mark.parametrize("tokens", [1, 4, 17])
def test_fused_nrv2_relu2_routes(group, tokens, monkeypatch):
    from b12x.testing.reference.helpers import require_b12x
    from b12x.moe._shared.kernels.w4a16.nrv2 import prepare_nrv2_moe_weights
    from b12x.moe._shared.kernels.w4a16.host import make_w4a16_packed_buffers
    from b12x.moe._shared.kernels.w4a16.kernel.execution import run_w4a16_moe

    device = require_b12x()
    e, h, i, topk = 4, 256, 384, 2
    up_seed, up_scale = [x.to(device) for x in raw_weights(e, i, h, group)]
    down_seed, down_scale = [x.to(device) for x in raw_weights(e, h, i, group)]
    prepared = prepare_nrv2_moe_weights(
        up_seed,
        up_scale,
        down_seed,
        down_scale,
        hidden_size=h,
        intermediate_size=i,
        num_experts=e,
        activation="relu2",
        group_size=group,
    )
    buffers = make_w4a16_packed_buffers(
        prepared, m=tokens, topk=topk, dtype=torch.bfloat16, device=device
    )
    up = decode(up_seed, up_scale, group)
    down = decode(down_seed, down_scale, group)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    x = (torch.randn(tokens, h, device=device) * 0.125).bfloat16()
    ids = torch.randint(e, (tokens, topk), device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn(tokens, topk, device=device), -1)

    def run():
        return run_w4a16_moe(
            x,
            prepared,
            weights,
            ids,
            activation="relu2",
            intermediate_cache13=buffers.intermediate_cache13,
            intermediate_cache2=buffers.intermediate_cache2,
            output=buffers.output,
            prefill_sum_accum=buffers.prefill_sum_accum,
            fc1_c_tmp=buffers.fc1_c_tmp,
            fc2_c_tmp=buffers.fc2_c_tmp,
            packed_route_indices=buffers.packed_route_indices,
            block_expert_ids=buffers.block_expert_ids,
            packed_route_count=buffers.packed_route_count,
            expert_offsets=buffers.expert_offsets,
            expert_counts=buffers.expert_counts,
            fast_math=False,
        )

    def check():
        expected = torch.zeros(tokens, h, device=device)
        for token in range(tokens):
            for route in range(topk):
                expert = int(ids[token, route])
                hidden = (x[token].float() @ up[expert].T).bfloat16().float()
                hidden = hidden.relu().square().bfloat16().float()
                expected[token] += (hidden @ down[expert].T) * weights[token, route]
        actual = run().float()
        delta = (actual - expected).norm() / expected.norm().clamp_min(1e-10)
        assert torch.isfinite(actual).all()
        assert delta < 0.015, f"relative L2={delta.item()}"
        torch.testing.assert_close(
            actual, expected, rtol=0.03, atol=float(expected.abs().max()) * 0.01
        )

    check()
    ids.copy_((ids + 1) % e)
    weights.copy_(weights.flip(-1))
    x.mul_(0.5)
    check()
