"""CUDA tests for exact E2M1 midpoint rounding via quotient_fixup_f32 and quant_dequant_2."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import numpy as np
import pytest
import torch
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Float32, Int32

from b12x._lib.intrinsics.conversion import (
    cvt_fp32x2_to_e2m1x2,
    f16x2_to_f32x2,
    fp4_decode_2,
    quant_dequant_2,
    quotient_fixup_f32,
)
from b12x.testing.reference.helpers import require_b12x

# Exact E2M1 representable magnitudes and midpoints between adjacent values.
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# Round-to-nearest-even targets at each positive E2M1 midpoint.
# E2M1 magnitude encodings (exp:2, mant:1): 0.0=000, 0.5=001, 1.0=010,
# 1.5=011, 2.0=100, 3.0=101, 4.0=110 (even LSB), 6.0=111 (odd LSB).
_E2M1_TIE_EVEN = {
    0.25: 0.0,
    0.75: 1.0,
    1.25: 1.0,
    1.75: 2.0,
    2.5: 2.0,
    3.5: 4.0,
    5.0: 4.0,
}


class _E2M1RoundingHarness:
    """Launch quant_dequant_2, naive reciprocal roundtrip, and quotient_fixup_f32."""

    @cute.jit
    def __call__(
        self,
        v0_t: cute.Tensor,
        v1_t: cute.Tensor,
        sf_t: cute.Tensor,
        scale_t: cute.Tensor,
        out_fixed0: cute.Tensor,
        out_fixed1: cute.Tensor,
        out_naive0: cute.Tensor,
        out_naive1: cute.Tensor,
        out_quot0: cute.Tensor,
        n: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (n + Int32(127)) // Int32(128)
        self.kernel(
            v0_t,
            v1_t,
            sf_t,
            scale_t,
            out_fixed0,
            out_fixed1,
            out_naive0,
            out_naive1,
            out_quot0,
            n,
        ).launch(grid=(grid_x, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        v0_t: cute.Tensor,
        v1_t: cute.Tensor,
        sf_t: cute.Tensor,
        scale_t: cute.Tensor,
        out_fixed0: cute.Tensor,
        out_fixed1: cute.Tensor,
        out_naive0: cute.Tensor,
        out_naive1: cute.Tensor,
        out_quot0: cute.Tensor,
        n: Int32,
    ):
        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        idx = bidx * Int32(128) + tidx
        if idx < n:
            v0 = Float32(v0_t[idx])
            v1 = Float32(v1_t[idx])
            sf = Float32(sf_t[idx])
            eff_scale = Float32(scale_t[idx])

            f0, f1 = quant_dequant_2(v0, v1, sf, eff_scale)
            out_fixed0[idx] = f0
            out_fixed1[idx] = f1

            inv_scale = Float32(1.0) / eff_scale
            naive_byte = cvt_fp32x2_to_e2m1x2(v0 * inv_scale, v1 * inv_scale)
            n0, n1 = f16x2_to_f32x2(fp4_decode_2(naive_byte))
            out_naive0[idx] = n0 * sf
            out_naive1[idx] = n1 * sf

            out_quot0[idx] = quotient_fixup_f32(v0, eff_scale, inv_scale)


def _run_harness(
    v0: torch.Tensor,
    v1: torch.Tensor,
    sf: torch.Tensor,
    eff_scale: torch.Tensor,
):
    n = v0.numel()
    out_fixed0 = torch.empty_like(v0)
    out_fixed1 = torch.empty_like(v1)
    out_naive0 = torch.empty_like(v0)
    out_naive1 = torch.empty_like(v1)
    out_quot0 = torch.empty_like(v0)
    stream = cuda.CUstream(torch.cuda.current_stream(v0.device).cuda_stream)
    compiled = cute.compile(
        _E2M1RoundingHarness(),
        from_dlpack(v0, assumed_align=16),
        from_dlpack(v1, assumed_align=16),
        from_dlpack(sf, assumed_align=16),
        from_dlpack(eff_scale, assumed_align=16),
        from_dlpack(out_fixed0, assumed_align=16),
        from_dlpack(out_fixed1, assumed_align=16),
        from_dlpack(out_naive0, assumed_align=16),
        from_dlpack(out_naive1, assumed_align=16),
        from_dlpack(out_quot0, assumed_align=16),
        Int32(n),
        stream,
    )
    compiled(
        from_dlpack(v0, assumed_align=16),
        from_dlpack(v1, assumed_align=16),
        from_dlpack(sf, assumed_align=16),
        from_dlpack(eff_scale, assumed_align=16),
        from_dlpack(out_fixed0, assumed_align=16),
        from_dlpack(out_fixed1, assumed_align=16),
        from_dlpack(out_naive0, assumed_align=16),
        from_dlpack(out_naive1, assumed_align=16),
        from_dlpack(out_quot0, assumed_align=16),
        Int32(n),
        stream,
    )
    torch.cuda.synchronize(v0.device)
    return out_fixed0, out_fixed1, out_naive0, out_naive1, out_quot0


def _collect_exact_midpoint_cases():
    """Construct exact float32 (v, eff_scale, expected_e2m1, mid) midpoint ties.

    Includes verified scales across all six non-power-of-two E2M1 midpoints
    where ``v / eff_scale == mid`` exactly in real arithmetic, while naive
    ``v * float32(1 / eff_scale)`` drifts by 1 ULP onto the wrong side of the
    round-to-nearest-even tie.
    """
    # Exact float32 scale bit patterns where naive reciprocal multiply misses
    # each non-power-of-two midpoint, plus power-of-two / simple scales.
    scale_bits_list = [
        0x3FAAB6FC,  # ~1.3337092 (misses 0.75)
        0x3FCCD840,  # ~1.6003494 (misses 1.25, 2.5, 5.0)
        0x3F929A20,  # ~1.1453285 (misses 1.75, 3.5)
        0x3E99999A,  # float32(0.3)
        0x3F333333,  # float32(0.7)
        0x3F8CCCCC,  # float32(1.1)
    ]
    cases = []
    for base_bits in scale_bits_list:
        for exp_shift in (-2, 0, 2):
            scale_f32 = np.uint32(base_bits + (exp_shift << 23)).view(np.float32)
            for mid in _E2M1_MIDPOINTS:
                exact_v = np.float64(mid) * np.float64(scale_f32)
                v_f32 = np.float32(exact_v)
                if np.float64(v_f32) != exact_v:
                    continue
                expected = _E2M1_TIE_EVEN[mid]
                cases.append((float(v_f32), float(scale_f32), expected, mid))
                cases.append((-float(v_f32), float(scale_f32), -expected, -mid))
    return cases


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_quant_dequant_2_exact_e2m1_midpoint_ties():
    """quotient_fixup_f32 resolves exact E2M1 midpoint ties missed by v * (1 / d)."""
    device = require_b12x()
    cases = _collect_exact_midpoint_cases()
    covered_midpoints = {abs(mid) for _, _, _, mid in cases}
    assert covered_midpoints == set(_E2M1_MIDPOINTS)

    v0 = torch.tensor([c[0] for c in cases], device=device, dtype=torch.float32)
    v1 = -v0
    eff_scale = torch.tensor([c[1] for c in cases], device=device, dtype=torch.float32)
    sf = torch.ones_like(v0)
    expected0 = torch.tensor([c[2] for c in cases], device=device, dtype=torch.float32)
    expected1 = -expected0
    expected_quot0 = torch.tensor(
        [c[3] for c in cases], device=device, dtype=torch.float32
    )

    out_fixed0, out_fixed1, out_naive0, out_naive1, out_quot0 = _run_harness(
        v0, v1, sf, eff_scale
    )

    # Confirm the test corpus triggers naive reciprocal-multiply errors on all
    # six non-power-of-two E2M1 midpoints (0.75, 1.25, 1.75, 2.5, 3.5, 5.0).
    failed_midpoints = {
        abs(cases[i][3])
        for i in range(len(cases))
        if out_naive0[i].item() != expected0[i].item()
    }
    assert failed_midpoints == {0.75, 1.25, 1.75, 2.5, 3.5, 5.0}, failed_midpoints

    # Fixed path must land on exact midpoints and round-to-nearest-even bit-for-bit.
    assert torch.equal(out_quot0, expected_quot0)
    assert torch.equal(out_fixed0, expected0)
    assert torch.equal(out_fixed1, expected1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_quotient_fixup_f32_handles_saturation_and_non_finite_inputs():
    """Overflowing products and +-inf inputs saturate to +-6.0 instead of NaN."""
    device = require_b12x()
    v0 = torch.tensor(
        [0.0, -0.0, float("inf"), float("-inf"), 1.0e38, -1.0e38, 100.0, -100.0],
        device=device,
        dtype=torch.float32,
    )
    v1 = torch.tensor(
        [-0.0, 0.0, float("-inf"), float("inf"), -1.0e38, 1.0e38, -100.0, 100.0],
        device=device,
        dtype=torch.float32,
    )
    eff_scale = torch.tensor(
        [0.3, 0.3, 0.3, 0.3, 1.0e-10, 1.0e-10, 0.3, 0.3],
        device=device,
        dtype=torch.float32,
    )
    sf = torch.full_like(v0, 2.0)

    out_fixed0, out_fixed1, _, _, out_quot0 = _run_harness(v0, v1, sf, eff_scale)

    assert not torch.isnan(out_quot0).any()
    assert not torch.isnan(out_fixed0).any()
    assert not torch.isnan(out_fixed1).any()
    expected0 = torch.tensor(
        [0.0, 0.0, 12.0, -12.0, 12.0, -12.0, 12.0, -12.0],
        device=device,
        dtype=torch.float32,
    )
    expected1 = -expected0
    assert torch.equal(out_fixed0, expected0)
    assert torch.equal(out_fixed1, expected1)
    assert torch.isposinf(out_quot0[2]) and torch.isneginf(out_quot0[3])
    assert torch.isposinf(out_quot0[4]) and torch.isneginf(out_quot0[5])
