"""SM121 (GB10) blockscaled TC-GEMV default-path CUDA-graph GPU parity tests."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import blockscaled
from b12x.testing.reference.helpers import require_b12x

from .test_blockscaled_a16 import (
    assert_close,
    make_weight,
    make_workspace,
    prepared_execution,
)


@pytest.mark.parametrize(
    "recipe,m,n,k,expected_sk",
    [
        ("mxfp8", 17, 512, 4096, 2),
        ("mxfp8", 24, 1024, 4096, 1),
        ("mxfp8", 28, 2560, 5120, 1),
        ("nvfp4", 1, 5120, 5120, 1),
        ("nvfp4", 4, 4096, 4096, 1),
        ("nvfp4", 8, 6144, 4096, 1),
    ],
)
def test_sm121_blockscaled_tc_gemv_default_cuda_graph_parity(
    recipe, m, n, k, expected_sk
):
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path GPU parity test")
    torch.manual_seed(7100 + m * 17 + n + k)
    weight, decoded, _ = make_weight(recipe, n, k)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    activation_mode = "auto" if recipe == "mxfp8" else "a16"
    ws = make_workspace(source, weight, activation_mode=activation_mode, out=out)
    if ws.numel():
        ws.fill_(255)
    with prepared_execution(
        source,
        weight,
        activation_mode=activation_mode,
        out=out,
        workspace=ws,
    ) as (_, plan):
        cfg = plan.selection.config
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        assert cfg.tile_n == 16
        assert cfg.split_k == expected_sk

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("sm121 blockscaled tc_gemv capture"):
            with torch.cuda.graph(graph):
                blockscaled.mm(source, weight, out=out, workspace=ws, plan=plan)
            try:
                for step in range(3):
                    source.normal_(std=0.25)
                    out.fill_(float("nan"))
                    if ws.numel():
                        ws.fill_(255)
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all()
                    ref = source.float() @ decoded.T
                    assert_close(out, ref)
            finally:
                graph.reset()
