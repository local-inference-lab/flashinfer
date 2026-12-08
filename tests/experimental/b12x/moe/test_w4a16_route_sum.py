import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
    _w4a16_topk_sum_launch_flat,
    compile_w4a16_topk_sum,
)


@pytest.mark.cpu_only
def test_route_sum_vec8_tiles_h_selection_and_validation(monkeypatch):
    """Selection boundaries, cache-key sharing, and vec8_tiles_h constructor validation."""
    from b12x.moe._shared.kernels.w4a16.kernel import sum_launch
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _TOPK_SUM_PREFILL_MIN_M,
        _TOPK_SUM_PREFILL_VEC8_TILES_H,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.sum import (
        W4A16TopKSumKernel,
        _select_w4a16_topk_sum_vec8_tiles_h,
    )

    assert _TOPK_SUM_PREFILL_MIN_M == 128
    assert _TOPK_SUM_PREFILL_VEC8_TILES_H == 2

    # m and hidden_size boundaries.
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=127, topk=8, hidden_size=4096) is None
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=128, topk=8, hidden_size=4096) == 2
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=256, topk=8, hidden_size=2040) is None
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=256, topk=8, hidden_size=2052) is None
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=128, topk=8, hidden_size=2048) == 2
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=128, topk=8, hidden_size=2056) == 2
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=128, topk=32, hidden_size=2048) == 2

    # Negative arms where vec8_fast_path is disabled.
    assert (
        _select_w4a16_topk_sum_vec8_tiles_h(
            m=256, topk=8, hidden_size=4096, full_rotation=True
        )
        is None
    )
    assert (
        _select_w4a16_topk_sum_vec8_tiles_h(
            m=256, topk=8, hidden_size=4096, float32_output=True
        )
        is None
    )
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=256, topk=33, hidden_size=4096) is None
    assert _select_w4a16_topk_sum_vec8_tiles_h(m=256, topk=64, hidden_size=4096) is None

    # Thread counts under vec8_tiles_h=2: hidden=2048 uses 128 threads (1 pack/thread);
    # 256 threads begins at hidden=2056 (packs=257, packs_per_tile=129).
    k2048 = W4A16TopKSumKernel(topk=8, hidden_size=2048, vec8_tiles_h=2)
    assert k2048.vec8_tiles_h == 2
    assert k2048.vec8_packs_per_tile == 128
    assert k2048.vec8_threads == 128

    k2056 = W4A16TopKSumKernel(topk=8, hidden_size=2056, vec8_tiles_h=2)
    assert k2056.vec8_tiles_h == 2
    assert k2056.vec8_packs_per_tile == 129
    assert k2056.vec8_threads == 256

    k4096 = W4A16TopKSumKernel(topk=8, hidden_size=4096, vec8_tiles_h=2)
    assert k4096.vec8_tiles_h == 2
    assert k4096.vec8_packs_per_tile == 256
    assert k4096.vec8_threads == 256

    # Constructor validation for vec8_tiles_h.
    for bad in (0, -1, False, True):
        with pytest.raises(ValueError, match="vec8_tiles_h"):
            W4A16TopKSumKernel(topk=8, hidden_size=4096, vec8_tiles_h=bad)
        with pytest.raises(ValueError, match="vec8_tiles_h"):
            W4A16TopKSumKernel(
                topk=8, hidden_size=4096, float32_output=True, vec8_tiles_h=bad
            )
    with pytest.raises(ValueError, match="vec8_tiles_h"):
        W4A16TopKSumKernel(topk=8, hidden_size=4096, vec8_tiles_h=513)
    k_exact = W4A16TopKSumKernel(topk=8, hidden_size=4096, vec8_tiles_h=512)
    assert k_exact.vec8_tiles_h == 512
    assert k_exact.vec8_packs_per_tile == 1

    # Verify compile_w4a16_topk_sum cache-key boundaries without GPU compilation.
    compiled_calls: list[tuple[W4A16TopKSumKernel, object]] = []
    monkeypatch.setattr(sum_launch, "_SUM_CACHE", {})
    monkeypatch.setattr(sum_launch, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(sum_launch, "attach_programs", lambda result, *_args: result)

    def _fake_compile(kernel, *_args, compile_spec, **_kwargs):
        compiled_calls.append((kernel, compile_spec))
        return object()

    monkeypatch.setattr(sum_launch, "b12x_compile", _fake_compile)

    r127 = compile_w4a16_topk_sum(m=127, topk=8, hidden_size=4096)
    r128 = compile_w4a16_topk_sum(m=128, topk=8, hidden_size=4096)
    r256 = compile_w4a16_topk_sum(m=256, topk=8, hidden_size=4096)
    assert r127.vec8_tiles_h is None
    assert r128.vec8_tiles_h == 2
    assert r256.vec8_tiles_h == 2
    assert len(compiled_calls) == 2
    assert compiled_calls[1][0].vec8_tiles_h == 2
    assert compiled_calls[0][1] != compiled_calls[1][1]

    # Negative arms and narrower hidden sizes must not split caches across m=1 vs 256.
    negative_cases = [
        dict(topk=8, hidden_size=2040),
        dict(topk=8, hidden_size=2052),
        dict(topk=64, hidden_size=4096),
        dict(topk=8, hidden_size=4096, float32_output=True),
        dict(
            topk=8,
            hidden_size=4096,
            element_dtype="fp16",
            full_rotation=True,
            num_experts=8,
        ),
    ]
    for kwargs in negative_cases:
        before = len(compiled_calls)
        low = compile_w4a16_topk_sum(m=1, **kwargs)
        high = compile_w4a16_topk_sum(m=256, **kwargs)
        assert low.vec8_tiles_h is None
        assert high.vec8_tiles_h is None
        assert len(compiled_calls) == before + 1


@pytest.mark.cpu_only
def test_w4a16_capacity_launch_dispatches_decode_topk_sum_for_small_live_m():
    """Prefill-capacity W4A16 plans dispatch live m < 128 to the decode topk_sum launcher."""
    from types import SimpleNamespace

    from b12x.moe._shared.kernels.w4a16.kernel.config import _TOPK_SUM_PREFILL_MIN_M
    from b12x.moe.fused_moe import _impl
    from b12x.moe.fused_moe._preparation import _W4A16PrimaryLaunches

    route_pack = SimpleNamespace(carriers=lambda: ("route_pack_carrier",))
    launches = _W4A16PrimaryLaunches(
        tokens=256,
        route_mode="auto",
        packed="packed",
        packed_mapped="packed_mapped",
        direct=None,
        direct_mapped=None,
        topk_sum={torch.int32: "prefill_i32", torch.int64: "prefill_i64"},
        mapped_topk_sum={
            torch.int32: "prefill_mapped_i32",
            torch.int64: "prefill_mapped_i64",
        },
        route_pack=route_pack,
        decode_topk_sum={torch.int32: "decode_i32", torch.int64: "decode_i64"},
        decode_mapped_topk_sum={
            torch.int32: "decode_mapped_i32",
            torch.int64: "decode_mapped_i64",
        },
        topk_sum_prefill_min_m=_TOPK_SUM_PREFILL_MIN_M,
    )
    for live_m in (1, 16, 127):
        assert launches.select(
            tokens=live_m,
            route_ids_dtype=torch.int32,
            has_route_map=False,
            activation_amax=None,
        ) == ("packed", "decode_i32", route_pack)
        assert launches.select(
            tokens=live_m,
            route_ids_dtype=torch.int64,
            has_route_map=True,
            activation_amax=None,
        ) == ("packed_mapped", "decode_mapped_i64", route_pack)
    for live_m in (128, 256):
        assert launches.select(
            tokens=live_m,
            route_ids_dtype=torch.int32,
            has_route_map=False,
            activation_amax=None,
        ) == ("packed", "prefill_i32", route_pack)
        assert launches.select(
            tokens=live_m,
            route_ids_dtype=torch.int64,
            has_route_map=True,
            activation_amax=None,
        ) == ("packed_mapped", "prefill_mapped_i64", route_pack)

    carriers = set(launches.carriers())
    assert {
        "prefill_i32",
        "prefill_i64",
        "prefill_mapped_i32",
        "prefill_mapped_i64",
        "decode_i32",
        "decode_i64",
        "decode_mapped_i32",
        "decode_mapped_i64",
        "route_pack_carrier",
    }.issubset(carriers)

    # Workspace preplanned lookup also dispatches live m < 128 to decode (0, ...).
    workspace = SimpleNamespace(
        planned_token_counts=(256,),
        planned_mapped_direct_launches={},
        planned_tc_decode_launches={},
        planned_direct_topk_launches={},
        planned_fused_moe_launches={
            ("packed", "e4m3_k16", 256, False): SimpleNamespace(
                tc_decode_fused_sum=False, prefill_fused_sum_fp32=False
            )
        },
        planned_topk_sum_launches={
            (256, torch.int32, False): "ws_prefill_i32",
            (0, torch.int32, False): "ws_decode_i32",
        },
        num_topk=8,
        weight_E=16,
        activation="silu",
        device=torch.device("cpu"),
    )
    assert (
        _impl._w4a16_preplanned_launches(
            workspace, token_count=16, weight_layout="packed", route_mode="packed"
        )[1]
        == "ws_decode_i32"
    )
    assert (
        _impl._w4a16_preplanned_launches(
            workspace, token_count=127, weight_layout="packed", route_mode="packed"
        )[1]
        == "ws_decode_i32"
    )
    assert (
        _impl._w4a16_preplanned_launches(
            workspace, token_count=128, weight_layout="packed", route_mode="packed"
        )[1]
        == "ws_prefill_i32"
    )
    # Fallback when decode entry is absent (e.g., narrow hidden or full_rotation).
    del workspace.planned_topk_sum_launches[(0, torch.int32, False)]
    assert (
        _impl._w4a16_preplanned_launches(
            workspace, token_count=16, weight_layout="packed", route_mode="packed"
        )[1]
        == "ws_prefill_i32"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("rows", "topk", "hidden", "live_counts", "expected_vec8_tiles_h"),
    [
        (64, 9, 256, (64, 40, 8, 0, 56, 64), None),
        (256, 8, 2056, (256, 192, 17, 0), 2),
        (256, 8, 4096, (256, 192, 17, 0), 2),
    ],
)
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_route_sum_ignores_unwritten_routes(
    rows, topk, hidden, live_counts, expected_vec8_tiles_h, ids_dtype, mapped, weighted
):
    torch.manual_seed(911 + rows + hidden)
    experts = 8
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
    assert launcher.vec8_tiles_h == expected_vec8_tiles_h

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
    for live in live_counts:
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
@pytest.mark.parametrize(
    ("rows", "topk", "hidden", "expected_vec8_tiles_h"),
    [
        (32, 6, 512, None),
        (256, 8, 2056, 2),
        (256, 8, 4096, 2),
    ],
)
@pytest.mark.parametrize("weighted", [False, True])
def test_route_sum_4byte_aligned_output(
    rows, topk, hidden, expected_vec8_tiles_h, weighted
):
    """vec8_fast_path falls back to 4B stores for non-16B 4B-aligned output views."""
    torch.manual_seed(912 + rows + hidden + int(weighted))
    experts = 8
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
    assert launcher.vec8_tiles_h == expected_vec8_tiles_h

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
