# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AST lint and runtime SM-portability tests for b12x cooperative launches."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.utils import device as b12x_device
from b12x._lib.utils.device import (
    capture_kernel_sm_scope,
    require_min_compute_sms,
    track_capture_min_compute_sms,
)

_B12X_ROOT = (
    Path(__file__).resolve().parents[3] / "flashinfer" / "experimental" / "b12x"
)

_GUARD_NAMES = frozenset(
    {
        "require_min_compute_sms",
        "capture_kernel_sm_scope",
        "require_streamk_min_compute_sms",
        "streamk_launch_sm_scope",
        "require_dynamic_min_compute_sms",
    }
)

# Maps kernel definition modules whose cooperative=True .launch() is invoked by
# a sibling launcher module to the launcher module(s) that own the host guard.
_SIBLING_LAUNCHER_GUARDS: dict[str, tuple[str, ...]] = {
    "moe/_shared/kernels/w4a16/kernel/fused.py": (
        "moe/_shared/kernels/w4a16/kernel/fused_launch.py",
    ),
    "_lib/dense_gemm/_prefill_128x256.py": (
        "_lib/dense_gemm/_prefill_128x256.py",
        "_lib/dense_gemm/compile.py",
    ),
    "moe/fused_moe/_impl.py": ("moe/_shared/kernels/micro/kernel.py",),
}


def _find_cooperative_true_launch_lines(tree: ast.AST) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if (
                kw.arg == "cooperative"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
            ):
                lines.append(node.lineno)
    return sorted(lines)


def _file_calls_any_guard(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = (
            func.id
            if isinstance(func, ast.Name)
            else func.attr
            if isinstance(func, ast.Attribute)
            else None
        )
        if name in _GUARD_NAMES:
            return True
    return False


def test_b12x_all_cooperative_true_launches_have_sm_guards() -> None:
    """Every cooperative=True launch in b12x must be guarded by a SM co-residency check."""
    unprotected: list[str] = []
    discovered = 0
    for py_path in sorted(_B12X_ROOT.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        coop_lines = _find_cooperative_true_launch_lines(tree)
        if not coop_lines:
            continue
        discovered += len(coop_lines)
        rel = py_path.relative_to(_B12X_ROOT).as_posix()
        guard_targets = (
            [_B12X_ROOT / target for target in _SIBLING_LAUNCHER_GUARDS[rel]]
            if rel in _SIBLING_LAUNCHER_GUARDS
            else [py_path]
        )
        if not all(_file_calls_any_guard(target) for target in guard_targets):
            unprotected.append(f"{rel}:{coop_lines}")
    assert discovered >= 6, (
        f"expected >= 6 cooperative=True sites in b12x, found {discovered}"
    )
    assert not unprotected, f"unprotected cooperative=True launch sites: {unprotected}"


def test_capture_kernel_sm_scope_enforces_reserve_sms_and_attributes_nodes(
    monkeypatch,
) -> None:
    """capture_kernel_sm_scope enforces live active_sms and attributes per-CUgraphNode bindings."""
    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(b12x_device, "get_active_sm_count", lambda *a, **kw: 48)
    monkeypatch.setattr(
        b12x_device, "_capture_stream_frontier_nodes", lambda _s: (0x100,)
    )
    monkeypatch.setattr(
        b12x_device,
        "_capture_new_kernel_nodes",
        lambda _s, _pre, *, cooperative_only=False: [0x200],
    )

    with track_capture_min_compute_sms() as box:
        with capture_kernel_sm_scope(
            44,
            device=torch.device("cuda", 0),
            stream=1234,
            owner="W4A16FusedMoeKernel",
            reserve_sms=4,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        ):
            pass

    # Clampable floor is reserve_sms + max(1, min_compute_sms) = 5, NOT 44 or 48.
    assert box["min_compute_sms"] == 5
    assert box["kernel_launches"] == [
        {
            "node": 0x200,
            "policy": "clamp_largest_axis",
            "reserve_sms": 4,
            "min_compute_sms": 1,
        }
    ]

    # Live active_sms too small for required + reserve_sms fails closed before launch.
    with pytest.raises(ValueError, match="requires 49 co-resident SMs"):
        require_min_compute_sms(
            45,
            device=torch.device("cuda", 0),
            stream=1234,
            owner="W4A16FusedMoeKernel",
            reserve_sms=4,
            cooperative_grid_policy="clamp_largest_axis",
            min_compute_sms=1,
        )


def test_w4a16_mixed_trellis_and_fused_launch_guard_cooperative_sms(
    monkeypatch,
) -> None:
    """W4A16MixedTrellisKernel/3 and W4A16FusedMoeKernel enforce SM guards before compiled launch."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt

    recorded_calls: list[dict[str, object]] = []
    launched: list[int] = []

    from contextlib import contextmanager

    @contextmanager
    def _spy_scope(required_sms, **kwargs):
        recorded_calls.append({"required_sms": required_sms, **kwargs})
        with capture_kernel_sm_scope(required_sms, **kwargs) as req:
            yield req

    monkeypatch.setattr(mt, "capture_kernel_sm_scope", _spy_scope)
    monkeypatch.setattr(mt, "current_cuda_stream", lambda: 777)
    monkeypatch.setattr(mt, "get_active_sm_count", lambda _dev, stream=None: 40)
    monkeypatch.setattr(mt, "make_ptr", lambda _dt, ptr, *_a, **_kw: ptr)
    monkeypatch.setattr(
        mt,
        "pack_topk_routes_by_expert",
        lambda *_a, **_kw: (
            torch.zeros(8, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(b12x_device, "get_active_sm_count", lambda *a, **kw: 40)

    launch = SimpleNamespace(
        compiled=lambda *args, **kwargs: launched.append(int(args[-2])),
        rotation_input_dtype="bf16",
        route_ids_dtype=torch.int32,
        size_m=4,
        moe_block_size=8,
        top_k=2,
        max_m_blocks=16,
        blocks_per_sm=2,
        sms=188,
        reserve_sms=4,
        trellis_lut=torch.zeros(16, dtype=torch.uint8),
        tier0_num_experts=4,
        tier1_num_experts=4,
        topk_sum=SimpleNamespace(
            compiled=lambda *a, **kw: None,
            num_experts=8,
            route_num_experts=8,
        ),
        hidden_size=128,
        output_dtype="bf16",
    )
    binding = SimpleNamespace(
        launch=launch,
        device=torch.device("cpu"),
        route_num_experts=8,
        global_to_combined=None,
        global_to_combined_ptr=0,
        down_svh_ptr=0,
        tier_pointers=((0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0)),
        descriptor_map_ptr=0,
        intermediate_rotations_ptr=0,
        gate_suh_ptr=0,
        up_suh_ptr=0,
        fc2_counts=(4, 4),
        gate_counts=(4, 4),
        up_counts=(4, 4),
    )
    buffers = SimpleNamespace(
        rotation_gate=torch.zeros(16, dtype=torch.bfloat16),
        rotation_up=torch.zeros(16, dtype=torch.bfloat16),
        fc1=torch.zeros(16, dtype=torch.bfloat16),
        activated=torch.zeros(16, dtype=torch.bfloat16),
        fc2=torch.zeros(16, dtype=torch.bfloat16),
        packed_route_indices=torch.zeros(64, dtype=torch.int32),
        block_expert_ids=torch.zeros(16, dtype=torch.int32),
        packed_route_count=torch.ones(1, dtype=torch.int32),
        expert_offsets=torch.zeros(9, dtype=torch.int32),
        expert_counts=torch.zeros(8, dtype=torch.int32),
        fc1_scratch=torch.zeros(16, dtype=torch.float32),
        fc2_scratch=torch.zeros(16, dtype=torch.float32),
        workspace=torch.zeros(1024, dtype=torch.int32),
        output=torch.zeros((1, 128), dtype=torch.bfloat16),
    )
    x = torch.zeros((1, 128), dtype=torch.bfloat16)
    topk_ids = torch.zeros((1, 2), dtype=torch.int32)
    topk_weights = torch.ones((1, 2), dtype=torch.float32)

    with track_capture_min_compute_sms() as box:
        mt.run_bound_mixed_trellis(x, topk_weights, topk_ids, binding, buffers)

    assert len(recorded_calls) == 1
    assert recorded_calls[0]["required_sms"] == 36
    assert recorded_calls[0]["reserve_sms"] == 4
    assert recorded_calls[0]["cooperative_grid_policy"] == "clamp_largest_axis"
    assert recorded_calls[0]["min_compute_sms"] == 1
    assert launched == [72]
    assert box["min_compute_sms"] == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_prefill_128x256_streamk_clamped_grid_and_green_ctx_dp_fallback() -> None:
    """Prefill128x256 Stream-K captures clampable cooperative node, replays bit-exact at reduced grids, and falls back to DP on narrower Green Contexts."""
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")

    import cuda.bindings.driver as cuda
    from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes
    from b12x._lib.dense_gemm.compile import _get_compiled_prefill_128x256_swiglu_quant
    from b12x._lib.utils.device import get_active_sm_count
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    device = torch.device("cuda", 0)
    full_sms = get_active_sm_count(device)
    if full_sms < 64:
        pytest.skip(
            f"requires >= 64 SMs to test Green Context DP fallback, got {full_sms}"
        )

    m, n_half, k = 256, 512, 1024
    torch.manual_seed(0)
    a = torch.randint(0, 64, (m, k), dtype=torch.uint8, device=device)
    b = torch.randint(0, 64, (2 * n_half, k), dtype=torch.uint8, device=device)
    sfa = torch.full((m * (k // 32),), 127, dtype=torch.uint8, device=device)
    sfb = torch.full((2 * n_half * (k // 32),), 127, dtype=torch.uint8, device=device)
    qv_dp = torch.empty((m, n_half), dtype=torch.uint8, device=device)
    qsm_dp = torch.empty((m * (n_half // 32),), dtype=torch.uint8, device=device)
    ws_bytes = streamk_required_bytes(m, n_half, 1, k, full_sms, tile_n=128)
    assert ws_bytes > 0
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)

    api = _get_compiled_prefill_128x256_swiglu_quant(
        n_half=n_half, k=k, sm_count=full_sms, use_streamk=True
    )
    api(a, b, sfa, sfb, qv_dp, qsm_dp, streamk_workspace_gpu=None)
    torch.cuda.synchronize()

    qv_sk = torch.empty_like(qv_dp)
    qsm_sk = torch.empty_like(qsm_dp)
    api(a, b, sfa, sfb, qv_sk, qsm_sk, streamk_workspace_gpu=ws)
    torch.cuda.synchronize()

    cap_stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with track_capture_min_compute_sms() as box:
        with torch.cuda.graph(graph, stream=cap_stream):
            api(a, b, sfa, sfb, qv_sk, qsm_sk, streamk_workspace_gpu=ws)
    torch.cuda.synchronize()

    assert box["min_compute_sms"] == 1
    assert len(box["kernel_launches"]) == 1
    launch_rec = box["kernel_launches"][0]
    assert launch_rec["policy"] == "clamp_largest_axis"
    assert launch_rec["min_compute_sms"] == 1
    assert launch_rec["reserve_sms"] == 0

    coop_node = cuda.CUgraphNode(launch_rec["node"])
    err, attr = cuda.cuGraphKernelNodeGetAttribute(
        coop_node, cuda.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
    )
    assert err == cuda.CUresult.CUDA_SUCCESS and int(attr.cooperative) == 1
    err, params = cuda.cuGraphKernelNodeGetParams(coop_node)
    assert err == cuda.CUresult.CUDA_SUCCESS and int(params.gridDimX) == full_sms

    raw_graph = cuda.CUgraph(int(graph.raw_cuda_graph()))
    for target_grid in tuple(g for g in (170, 110, 48, 40, 1) if g < full_sms):
        params.gridDimX = target_grid
        (err,) = cuda.cuGraphKernelNodeSetParams(coop_node, params)
        assert err == cuda.CUresult.CUDA_SUCCESS
        err, graph_exec = cuda.cuGraphInstantiate(raw_graph, 0)
        assert err == cuda.CUresult.CUDA_SUCCESS
        qv_sk.fill_(0xFF)
        qsm_sk.fill_(0xFF)
        (err,) = cuda.cuGraphLaunch(graph_exec, cuda.CUstream(cap_stream.cuda_stream))
        assert err == cuda.CUresult.CUDA_SUCCESS
        torch.cuda.synchronize()
        (err,) = cuda.cuGraphExecDestroy(graph_exec)
        assert err == cuda.CUresult.CUDA_SUCCESS
        assert (qv_sk.int() - qv_dp.int()).abs().max().item() <= 1
        assert (qsm_sk.int() - qsm_dp.int()).abs().max().item() == 0

    streams, _resources = split_device_green_ctx_by_sm_count(device, [40])
    gc_stream = streams[0]
    qv_gc = torch.empty_like(qv_dp)
    qsm_gc = torch.empty_like(qsm_dp)
    with track_capture_min_compute_sms() as gc_box:
        api(
            a,
            b,
            sfa,
            sfb,
            qv_gc,
            qsm_gc,
            streamk_workspace_gpu=ws,
            stream_int=gc_stream.cuda_stream,
        )
    torch.cuda.synchronize()
    assert gc_box["min_compute_sms"] == 0
    assert torch.equal(qv_gc, qv_dp) and torch.equal(qsm_gc, qsm_dp)
