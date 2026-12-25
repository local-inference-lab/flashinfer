"""CPU contract tests for SM120 PDL-chained kv_b_v BMM and L2 preload CuTe-DSL kernels."""

from __future__ import annotations

import pytest
import torch

from b12x.gemm.pdl_bmm_cute import (
    PdlKvBv64N32Fp32Kernel,
    PdlKvBvBmmKernel,
    PdlL2FillKernel,
    PdlTmaPrefetchKernel,
    _resolve_prefetch_arg,
)


def test_pdl_bmm_kernel_constructors_and_prefetch_arg_resolution() -> None:
    k_bf16 = PdlKvBvBmmKernel(
        heads=8,
        real_heads=7,
        n=256,
        k=512,
        max_rows=16,
        use_pdl=True,
        launch_dependents=True,
        output_fp32=False,
    )
    assert k_bf16.heads == 8
    assert k_bf16.real_heads == 7
    assert k_bf16.n_tiles == 16
    assert k_bf16.max_m_tiles == 2
    assert k_bf16.use_pdl is True

    with pytest.raises(ValueError, match="K=512"):
        PdlKvBvBmmKernel(k=256)
    with pytest.raises(ValueError, match="max_rows"):
        PdlKvBvBmmKernel(max_rows=0)

    k_fp32 = PdlKvBv64N32Fp32Kernel(
        heads=64,
        n=256,
        k=512,
        use_pdl=False,
        launch_dependents=False,
    )
    assert k_fp32.heads == 64
    assert k_fp32.n_tiles == 8
    assert k_fp32.use_pdl is False

    with pytest.raises(ValueError, match="N%32==0"):
        PdlKvBv64N32Fp32Kernel(n=240)

    k_tma = PdlTmaPrefetchKernel(
        ctas=128, chunk_bytes=16384, use_pdl=True, wait_pdl=True
    )
    assert k_tma.ctas == 128
    assert k_tma.wait_pdl is True
    with pytest.raises(ValueError, match="ctas=128"):
        PdlTmaPrefetchKernel(ctas=16)

    k_l2 = PdlL2FillKernel(
        ctas=96, threads=256, use_pdl=True, wait_pdl=True, launch_dependents=False
    )
    assert k_l2.ctas == 96
    assert k_l2.threads == 256
    assert k_l2.wait_pdl is True
    assert k_l2.launch_dependents is False

    assert _resolve_prefetch_arg(None) == (0, 0)
    t = torch.empty((128, 64), dtype=torch.bfloat16)
    ptr, nbytes = _resolve_prefetch_arg(t)
    assert ptr == t.data_ptr()
    assert nbytes == t.numel() * t.element_size()
    ptr_cap, nbytes_cap = _resolve_prefetch_arg(t, max_bytes=4096)
    assert ptr_cap == t.data_ptr()
    assert nbytes_cap == 4096
