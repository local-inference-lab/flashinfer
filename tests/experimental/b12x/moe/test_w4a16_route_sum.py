import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
    _w4a16_topk_sum_launch_flat,
    compile_w4a16_topk_sum,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_route_sum_ignores_unwritten_routes(ids_dtype, mapped, weighted):
    torch.manual_seed(911)
    rows, topk, hidden, experts = 64, 9, 256, 8
    ids = torch.randint(experts, (rows, topk), device="cuda", dtype=ids_dtype)
    values = torch.empty((rows, topk, hidden), device="cuda", dtype=torch.bfloat16)
    weights = torch.randint(1, 5, (rows, topk), device="cuda").float() / 4
    output = torch.empty((rows, hidden), device="cuda", dtype=torch.bfloat16)
    expert_map = (
        torch.tensor([3, 2, -1, 1, 0, -1, 4, 5], device="cuda", dtype=torch.int32)
        if mapped
        else None
    )
    launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        route_ids_dtype=ids_dtype,
        num_experts=experts if mapped else 0,
        route_num_experts=experts if mapped else 0,
        use_expert_map=mapped,
        apply_topk_weights=weighted,
    )

    def run():
        _w4a16_topk_sum_launch_flat(
            values,
            output,
            rows,
            topk,
            hidden,
            "bf16",
            torch.cuda.current_stream().cuda_stream,
            num_experts=experts,
            route_expert_ids=ids,
            expert_map=expert_map,
            topk_weights=weights if weighted else None,
            launcher=launcher,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard(), torch.cuda.graph(graph):
        run()
    for live in (64, 40, 8, 0, 56, 64):
        ids.random_(0, experts)
        ids[live:] = -1
        ids[0, 0] = experts
        ids[0, 1] = -7
        valid = (ids >= 0) & (ids < experts)
        if mapped:
            valid &= expert_map[ids.clamp(0, experts - 1).long()] >= 0
        values.normal_()
        values[~valid] = float("nan")
        expected_values = values.float().masked_fill(~valid[..., None], 0)
        if weighted:
            expected_values *= weights[..., None]
        expected = expected_values.sum(dim=1).bfloat16()
        output.fill_(float("nan"))
        allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("weighted", [False, True])
def test_route_sum_4byte_aligned_output(weighted):
    """vec8_fast_path falls back to 4B stores for non-16B 4B-aligned output views."""
    torch.manual_seed(912 + int(weighted))
    rows, topk, hidden, experts = 32, 6, 512, 8
    ids = torch.randint(experts, (rows, topk), device="cuda", dtype=torch.int32)
    ids[-4:] = -1
    values = torch.randn((rows, topk, hidden), device="cuda", dtype=torch.bfloat16)
    weights = torch.randint(1, 5, (rows, topk), device="cuda").float() / 4
    launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        route_ids_dtype=torch.int32,
        num_experts=experts,
        route_num_experts=experts,
        use_expert_map=False,
        apply_topk_weights=weighted,
    )

    ref_out = torch.full(
        (rows, hidden), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    _w4a16_topk_sum_launch_flat(
        values,
        ref_out,
        rows,
        topk,
        hidden,
        "bf16",
        torch.cuda.current_stream().cuda_stream,
        num_experts=experts,
        route_expert_ids=ids,
        topk_weights=weights if weighted else None,
        launcher=launcher,
    )
    torch.cuda.synchronize()

    backing = torch.full(
        (rows * hidden + 16,), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    for elem_offset in (2, 4, 6):
        out4 = backing[elem_offset : elem_offset + rows * hidden].view(rows, hidden)
        assert out4.is_contiguous()
        assert out4.data_ptr() % 16 == elem_offset * 2
        out4.fill_(float("nan"))
        _w4a16_topk_sum_launch_flat(
            values,
            out4,
            rows,
            topk,
            hidden,
            "bf16",
            torch.cuda.current_stream().cuda_stream,
            num_experts=experts,
            route_expert_ids=ids,
            topk_weights=weights if weighted else None,
            launcher=launcher,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(out4, ref_out, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_route_sum_prefill_vec8_tiles_h2_matches_reference(mapped, weighted):
    """Prefill-scale m>=128 and hidden>=2048 uses vec8_tiles_h=2 (256 threads) bit-exactly."""
    from b12x.moe._shared.kernels.w4a16.kernel.sum import W4A16TopKSumKernel

    # Verify tile-width guard boundaries.
    wide = W4A16TopKSumKernel(topk=8, hidden_size=4096, vec8_tiles_h=2)
    assert wide.vec8_tiles_h == 2
    assert wide.vec8_threads == 256
    default = W4A16TopKSumKernel(topk=8, hidden_size=4096)
    assert default.vec8_tiles_h == 14

    torch.manual_seed(913 + 2 * int(mapped) + int(weighted))
    rows, topk, hidden, experts = 256, 8, 4096, 16
    ids = torch.randint(experts, (rows, topk), device="cuda", dtype=torch.int32)
    values = torch.empty((rows, topk, hidden), device="cuda", dtype=torch.bfloat16)
    weights = torch.randint(1, 5, (rows, topk), device="cuda").float() / 4
    output = torch.empty((rows, hidden), device="cuda", dtype=torch.bfloat16)
    expert_map = (
        torch.tensor(
            [0, -1, 1, 2, -1, 3, 4, 5, 6, -1, 7, 8, 9, 10, -1, 11],
            device="cuda",
            dtype=torch.int32,
        )
        if mapped
        else None
    )
    launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        route_ids_dtype=torch.int32,
        num_experts=experts if mapped else 0,
        route_num_experts=experts if mapped else 0,
        use_expert_map=mapped,
        apply_topk_weights=weighted,
    )

    def run():
        _w4a16_topk_sum_launch_flat(
            values,
            output,
            rows,
            topk,
            hidden,
            "bf16",
            torch.cuda.current_stream().cuda_stream,
            num_experts=experts,
            route_expert_ids=ids,
            expert_map=expert_map,
            topk_weights=weights if weighted else None,
            launcher=launcher,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard(), torch.cuda.graph(graph):
        run()

    for live in (256, 192, 17, 0):
        ids.random_(0, experts)
        ids[live:] = -1
        valid = (ids >= 0) & (ids < experts)
        if mapped:
            valid &= expert_map[ids.clamp(0, experts - 1).long()] >= 0
        values.normal_()
        values[~valid] = float("nan")
        expected_values = values.float().masked_fill(~valid[..., None], 0)
        if weighted:
            expected_values *= weights[..., None]
        expected = expected_values.sum(dim=1).bfloat16()
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    # Also check 4-byte aligned output view with vec8_tiles_h=2.
    if not mapped:
        backing = torch.full(
            (rows * hidden + 16,), float("nan"), device="cuda", dtype=torch.bfloat16
        )
        out4 = backing[2 : 2 + rows * hidden].view(rows, hidden)
        assert out4.data_ptr() % 16 == 4
        ids.random_(0, experts)
        values.normal_()
        expected_values = values.float()
        if weighted:
            expected_values *= weights[..., None]
        expected = expected_values.sum(dim=1).bfloat16()
        _w4a16_topk_sum_launch_flat(
            values,
            out4,
            rows,
            topk,
            hidden,
            "bf16",
            torch.cuda.current_stream().cuda_stream,
            num_experts=experts,
            route_expert_ids=ids,
            topk_weights=weights if weighted else None,
            launcher=launcher,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(out4, expected, rtol=0, atol=0)
