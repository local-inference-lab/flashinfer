"""Wave 32.3 GPU verification for CuTe DSL FusedMlaNormMxfp8Kernel vs Triton oracle."""

from __future__ import annotations

import pytest
import torch

from b12x.quantization.mla_norm_mxfp8._kernels import (
    mla_norm_mxfp8_fused_grid,
    mla_norm_mxfp8_kernel,
)
from b12x.testing.reference.helpers import require_b12x

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@cuda_required
@pytest.mark.parametrize("rows", [1, 16, 129])
@pytest.mark.parametrize("kv_rope_dim", [0, 64])
@pytest.mark.parametrize("quantize_swa_kv", [False, True])
def test_mla_norm_mxfp8_fused_grid_matches_triton(
    rows: int, kv_rope_dim: int, quantize_swa_kv: bool
):
    """Verify FusedMlaNormMxfp8Kernel matches Triton mla_norm_mxfp8_kernel."""
    require_b12x()
    if kv_rope_dim > 0 and quantize_swa_kv:
        # Triton path separates kv_rope_dim > 0 and quantize_swa_kv; test both modes independently.
        pytest.skip(
            "kv_rope_dim > 0 and quantize_swa_kv are mutually exclusive in Triton ref"
        )

    torch.manual_seed(32321 + rows + kv_rope_dim)
    q_features, kv_features = 1536, 512
    eps, min_amax = 1e-6, 1e-12
    x = torch.randn(rows, q_features + kv_features, device="cuda", dtype=torch.bfloat16)
    qw = torch.ones(
        q_features, device="cuda", dtype=torch.bfloat16
    ) + 0.1 * torch.randn(q_features, device="cuda", dtype=torch.bfloat16)
    kw = torch.ones(
        kv_features, device="cuda", dtype=torch.bfloat16
    ) + 0.1 * torch.randn(kv_features, device="cuda", dtype=torch.bfloat16)
    cos = (
        torch.randn(rows, kv_rope_dim // 2, device="cuda", dtype=torch.float32)
        if kv_rope_dim > 0
        else None
    )
    sin = (
        torch.randn(rows, kv_rope_dim // 2, device="cuda", dtype=torch.float32)
        if kv_rope_dim > 0
        else None
    )

    m_tiles = (rows + 127) // 128
    k_tiles = (q_features + 127) // 128
    mma_bytes = m_tiles * k_tiles * 512

    def _alloc():
        return (
            torch.empty(rows, q_features, device="cuda", dtype=torch.bfloat16),
            torch.empty(rows, kv_features, device="cuda", dtype=torch.bfloat16),
            torch.empty(rows, q_features, device="cuda", dtype=torch.float8_e4m3fn),
            torch.empty(rows, q_features // 32, device="cuda", dtype=torch.uint8),
            torch.zeros(mma_bytes, device="cuda", dtype=torch.uint8),
            torch.zeros(rows, 528, device="cuda", dtype=torch.uint8)
            if quantize_swa_kv
            else None,
        )

    q_ref, kv_ref, q8_ref, sr_ref, sm_ref, swa_ref = _alloc()
    q_out, kv_out, q8_out, sr_out, sm_out, swa_out = _alloc()

    mla_norm_mxfp8_kernel[(rows, 2)](
        x,
        qw,
        kw,
        q_ref,
        kv_ref,
        q8_ref,
        sr_ref,
        sm_ref,
        Q_FEATURES=q_features,
        KV_FEATURES=kv_features,
        EPSILON=eps,
        MIN_AMAX=min_amax,
        INCOMING_PDL=False,
        RELEASE_DEPENDENTS=False,
        COS=cos,
        SIN=sin,
        COS_STRIDE=cos.stride(0) if cos is not None else 0,
        SIN_STRIDE=sin.stride(0) if sin is not None else 0,
        KV_ROPE_DIM=kv_rope_dim,
        KV_SWA_OUT=swa_ref,
        QUANTIZE_SWA_KV=quantize_swa_kv,
        WRITE_KV_BF16=True,
    )

    mla_norm_mxfp8_fused_grid(
        x,
        qw,
        kw,
        q_out,
        kv_out,
        q8_out,
        sr_out,
        sm_out,
        q_features=q_features,
        kv_features=kv_features,
        epsilon=eps,
        min_amax=min_amax,
        cos=cos,
        sin=sin,
        kv_rope_dim=kv_rope_dim,
        kv_swa_out=swa_out,
        quantize_swa_kv=quantize_swa_kv,
        write_kv_bf16=True,
    )

    torch.testing.assert_close(q_out, q_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(kv_out, kv_ref, rtol=1e-2, atol=2e-2)
    # MXFP8 scales should match tightly (allow rare 1-ULP tie flips)
    assert (sr_out == sr_ref).float().mean().item() >= 0.999
    assert (sm_out == sm_ref).float().mean().item() >= 0.999
    if quantize_swa_kv:
        assert (swa_out[:, 512:] == swa_ref[:, 512:]).float().mean().item() >= 0.999


def test_fused_mla_norm_mxfp8_swa_guard_and_pdl_contract():
    """Verify SWA kv_features == 512 guard and incoming_pdl-only launch flag."""
    from b12x.quantization.mla_norm_mxfp8._kernels import FusedMlaNormMxfp8Kernel

    with pytest.raises(ValueError, match="kv_features=512"):
        FusedMlaNormMxfp8Kernel(
            q_features=1536,
            kv_features=256,
            epsilon=1e-6,
            min_amax=1e-12,
            quantize_swa_kv=True,
        )

    k = FusedMlaNormMxfp8Kernel(
        q_features=1536,
        kv_features=512,
        epsilon=1e-6,
        min_amax=1e-12,
        incoming_pdl=False,
        release_dependents=True,
    )
    assert k.incoming_pdl is False and k.release_dependents is True
