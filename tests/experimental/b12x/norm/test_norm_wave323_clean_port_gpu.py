"""Wave 32.3 GPU verification for clean-ported b12x norm improvements (T320 + k_splits=15)."""

from __future__ import annotations

import pytest
import torch

from b12x.norm import mhc
from b12x.norm.hyperconnection import _cute as hc_cute
from b12x.norm.mhc import _fused_tf32 as mhc_tf32
from b12x.norm.mhc._tuning import MhcQuery, TUNING as MHC_TUNING, _fused_config
from b12x.preparation import FrozenMapping, PreparationSession
from b12x.preparation.device import DeviceIdentity
from b12x.testing.mhc import make_inputs, pre_reference
from b12x.testing.reference.helpers import require_b12x
from ._mhc import bind, prepare

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@cuda_required
@pytest.mark.parametrize("rows", [512, 1024])
def test_hyperconnection_fused_post_engram_t320_cs_parity(rows: int):
    """Verify T320 + .cs store path on fused_post_engram_mix_blocks4 matches T256."""
    require_b12x()
    torch.manual_seed(32311 + rows)
    hidden = 5120
    # 4 * block_out == (streams + 1) * hidden = 5 * 5120 -> block_out = 6400
    block_out = (5 * hidden) // 4
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    prev_res = torch.randn(rows, 4, hidden, device="cuda", dtype=torch.bfloat16)
    prev_post = torch.randn(rows, 4, device="cuda", dtype=torch.float32) * 0.25
    prev_comb = torch.randn(rows, 4, 4, device="cuda", dtype=torch.float32) * 0.25
    blocks = [
        torch.randn(rows, block_out, device="cuda", dtype=torch.bfloat16)
        for _ in range(4)
    ]
    norm_w = torch.ones(
        4, hidden, device="cuda", dtype=torch.float32
    ) + 0.1 * torch.randn(4, hidden, device="cuda", dtype=torch.float32)
    mask = torch.rand(rows, device="cuda") > 0.2
    out_auto = torch.empty_like(prev_res)
    out_ref = torch.empty_like(prev_res)

    # Auto selects T320 + cs_store=True for rows >= 512 and hidden=5120.
    hc_cute.fused_post_engram_mix_blocks4(
        x, prev_res, prev_post, prev_comb, *blocks, norm_w, mask, out_auto, eps=1e-6
    )
    # Explicit T256 + cs_store=False reference.
    hc_cute.fused_post_engram_mix_blocks4(
        x,
        prev_res,
        prev_post,
        prev_comb,
        *blocks,
        norm_w,
        mask,
        out_ref,
        eps=1e-6,
        threads=256,
        cs_store=False,
    )
    # T320 reduces RMS across 320 threads vs 256 threads -> allow 1 BF16 ULP FP32 reduction order diff.
    torch.testing.assert_close(out_auto, out_ref, rtol=1e-2, atol=1e-2)
    assert (out_auto == out_ref).float().mean().item() >= 0.9999


@cuda_required
def test_mhc_ksplits15_dbuf_b_cs_store_and_finalize_optional_packed_out():
    """Verify mHC k_splits=15 + dbuf_b + res_cs_store tuning & end-to-end GPU parity."""
    require_b12x()
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    q = MhcQuery(
        dtype="bfloat16",
        max_tokens=1024,
        hidden_size=5120,
        split_k=80,
        operation="post_pre",
        has_norm_weight=True,
        norm_weight_dtype="bfloat16",
        has_fn_bf16=False,
        collapse_weighted=False,
        lagged_mix=False,
        expanded_residual=False,
        bf16x2_eligible=True,
        output_mode="provided",
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-20,
        block_k=256,
        block_h=512,
        smem_limit=101376,
    )
    choices = [c for _, c in MHC_TUNING.choices(q, sm120)]
    ks15 = [
        c for c in choices if c.backend == "tf32_fused" and c.projection_k_splits == 15
    ]
    assert ks15, (
        f"Expected tf32_fused projection_k_splits=15 in choices, got {choices[:5]}"
    )

    # Run end-to-end prepared post_pre with k_splits=15 (auto dbuf_b + safe_aligned_cs + res_cs_store)
    # vs k_splits=8 baseline on GPU.
    rows, hidden = 1024, 5120
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=32312, device="cuda"
    )
    norm_w = torch.linspace(0.5, 1.5, hidden, device="cuda").bfloat16()
    incoming = (
        torch.tensor([0.75, -0.5, 0.25, 0.125], device="cuda", dtype=torch.float32)
        .expand(rows, -1)
        .contiguous()
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        x,
        residual,
        prev_post.contiguous(),
        prev_comb.contiguous(),
        fn,
        scale,
        bias,
    )
    options = dict(
        pre_mix=incoming,
        norm_weight=norm_w,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    invocation = FrozenMapping(
        dict(
            operation="post_pre",
            output_mode="provided",
            expanded_residual=False,
            lagged_mix=True,
            has_norm_weight=True,
            norm_weight_dtype="bfloat16",
            has_fn_bf16=False,
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-20,
        )
    )
    caps = mhc.Caps(device=residual.device, max_tokens=rows, hidden_size=hidden)
    base_plan = mhc.plan(caps, invocation=invocation)
    plan15 = mhc.plan(
        caps,
        invocation=invocation,
        override=_fused_config(base_plan.query, 32, 15),
    )
    plan8 = mhc.plan(
        caps,
        invocation=invocation,
        override=_fused_config(base_plan.query, 32, 8),
    )

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as sess:
        prepare(sess, "post_pre", args, options, plan=plan15)
        prepare(sess, "post_pre", args, options, plan=plan8)
        sess.freeze()
        pre15 = torch.empty_like(incoming)
        pre8 = torch.empty_like(incoming)
        b15 = bind(plan15, pre_out=pre15)
        b8 = bind(plan8, pre_out=pre8)
        out15 = mhc.run_post_pre(*args, binding=b15, **options)
        out8 = mhc.run_post_pre(*args, binding=b8, **options)

    # run_post_pre returns (next_residual, post, comb, y)
    torch.testing.assert_close(out15[0], out8[0], rtol=0, atol=0)
    torch.testing.assert_close(out15[1], out8[1], rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(out15[2], out8[2], rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(out15[3], out8[3], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(pre15, pre8, rtol=2e-3, atol=2e-3)

    # Verify prepare_finalize_mxfp8 + finalize_mxfp8 accepts packed_out=None cleanly!
    post_mxfp8 = torch.empty(rows, 4, device="cuda", dtype=torch.float32)
    comb_mxfp8 = torch.empty(rows, 4, 4, device="cuda", dtype=torch.float32)
    y_mxfp8 = torch.empty(rows, hidden, device="cuda", dtype=torch.bfloat16)
    qv = torch.empty(rows, hidden, device="cuda", dtype=torch.float8_e4m3fn)
    m_tiles = (rows + 127) // 128
    k_tiles = (hidden + 127) // 128
    qsm = torch.empty((m_tiles, k_tiles, 32, 4, 4), device="cuda", dtype=torch.uint8)
    prepared_fin = mhc_tf32.prepare_finalize_mxfp8(
        ordinal=0,
        hidden=hidden,
        norm_dtype=torch.bfloat16,
        rms_eps=1e-20,
        hc_eps=1e-6,
        norm_eps=1e-20,
        sinkhorn_iters=20,
        k_splits=15,
        write_bf16=False,
        packed_row_stride=0,
    )
    mhc_tf32.finalize_mxfp8(
        residual=out15[0],
        partials=b15.partials,
        scale=scale,
        bias=bias,
        y=y_mxfp8,
        post=post_mxfp8,
        comb=comb_mxfp8,
        norm_weight=norm_w,
        fp8_values=qv,
        fp8_scale_mma=qsm,
        packed_out=None,
        pre_out=pre15,
        rms_eps=1e-20,
        hc_eps=1e-6,
        norm_eps=1e-20,
        sinkhorn_iters=20,
        k_splits=15,
        _prepared=prepared_fin,
    )
    torch.testing.assert_close(post_mxfp8, out15[1], rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(comb_mxfp8, out15[2], rtol=2e-3, atol=2e-3)


def test_pr343_validation_and_contract_regressions(monkeypatch):
    """CPU regression checks for cluster_size, wave-align device gating, and fused-engram guards."""
    from b12x.norm.hyperconnection import (
        supports_engram_mix_blocks4,
        supports_fused_post_engram_mix_blocks4,
    )
    from b12x.norm.mhc import _split_lagged
    from b12x.norm.mhc._tuning import mhc_wave_align_enabled

    # 1. Invalid cluster sizes (not in (1, 2, 4, 8)) must be rejected at init.
    with pytest.raises(ValueError, match="cluster_size must be in"):
        _split_lagged.ClusterMhcPostYNorm(5120, False, 1e-6, True, cluster_size=5)

    # 2. _readonly_fn_cache_context_key tracks _available_sm_count when grids are auto-selected.
    monkeypatch.setattr(_split_lagged, "_available_sm_count", lambda ordinal: 188)
    k188 = _split_lagged._readonly_fn_cache_context_key(0, 5120, 1e-20, 1e-6, 20)
    monkeypatch.setattr(_split_lagged, "_available_sm_count", lambda ordinal: 48)
    k48 = _split_lagged._readonly_fn_cache_context_key(0, 5120, 1e-20, 1e-6, 20)
    assert k188 != k48

    # 3. mhc_wave_align_enabled respects SM count (>=128 for SM120, False on 48-SM SM121).
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    q_large = MhcQuery(
        dtype="bfloat16",
        max_tokens=1024,
        hidden_size=5120,
        split_k=80,
        operation="post_pre",
        has_norm_weight=True,
        norm_weight_dtype="bfloat16",
        has_fn_bf16=False,
        collapse_weighted=False,
        lagged_mix=True,
        expanded_residual=False,
        bf16x2_eligible=True,
        output_mode="provided",
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-20,
        block_k=256,
        block_h=512,
        smem_limit=101376,
    )
    assert mhc_wave_align_enabled(q_large, sm120) is True
    assert mhc_wave_align_enabled(q_large, sm121) is False

    # 4. Capability predicates check real shape/dtype constraints.
    assert (
        supports_engram_mix_blocks4(streams=4, hidden_size=5120, dtype=torch.bfloat16)
        is True
    )
    assert (
        supports_engram_mix_blocks4(streams=2, hidden_size=5120, dtype=torch.bfloat16)
        is False
    )
    assert (
        supports_engram_mix_blocks4(streams=4, hidden_size=5120, dtype=torch.float32)
        is False
    )
    assert supports_fused_post_engram_mix_blocks4(streams=4, hidden_size=5121) is False

    # 5. _fused_post_engram_launch_params aligns prepared and eager selection + enforces pack divisibility.
    assert hc_cute._fused_post_engram_launch_params(
        5120, 6400, vectorized=True, max_tokens=64
    ) == (
        True,
        256,
        False,
    )
    assert hc_cute._fused_post_engram_launch_params(
        5120, 6400, vectorized=True, max_tokens=512
    ) == (
        True,
        320,
        True,
    )
    assert hc_cute._fused_post_engram_launch_params(
        5124, 6405, vectorized=True, max_tokens=512
    ) == (
        False,
        256,
        False,
    )


@cuda_required
def test_compile_readonly_fn_sinkhorn_need_fused_m18_false_and_prepared_engram_validation():
    """Verify compile_readonly_fn_sinkhorn with need_fused_m18=False and prepared engram guards."""
    from b12x.norm.hyperconnection import prepare_fused_post_engram_mix_blocks4
    from b12x.norm.mhc import _split_lagged

    require_b12x()
    # Explicit m8_grid_ctas=48 (not dividing 5120//32=160) with max_tokens=16 (need_fused_m18=False)
    # previously crashed with TypeError: int(None).
    compiled = _split_lagged.compile_readonly_fn_sinkhorn(
        0,
        5120,
        1e-20,
        1e-6,
        20,
        max_tokens=16,
        m8_grid_ctas=48,
        wide_grid_ctas=40,
    )
    assert compiled is not None

    # Prepared vectorized fused_post_engram_mix_blocks4 rejects misaligned or non-contiguous tensors.
    hidden = 5120
    block_out = (5 * hidden) // 4
    rows = 16
    invoke = prepare_fused_post_engram_mix_blocks4(
        hidden_size=hidden,
        has_mask=False,
        device=torch.device("cuda", 0),
        eps=1e-6,
        max_tokens=rows,
    )
    x_buf = torch.randn(rows * hidden + 1, device="cuda", dtype=torch.bfloat16)
    x_unaligned = x_buf[1:].view(
        rows, hidden
    )  # 2-byte offset -> misaligned for 16B v4 loads
    assert (x_unaligned.data_ptr() & 15) != 0
    prev_res = torch.randn(rows, 4, hidden, device="cuda", dtype=torch.bfloat16)
    prev_post = torch.randn(rows, 4, device="cuda", dtype=torch.float32)
    prev_comb = torch.randn(rows, 4, 4, device="cuda", dtype=torch.float32)
    blocks = [
        torch.randn(rows, block_out, device="cuda", dtype=torch.bfloat16)
        for _ in range(4)
    ]
    norm_w = torch.ones(4, hidden, device="cuda", dtype=torch.float32)
    out = torch.empty_like(prev_res)
    with pytest.raises(ValueError, match="16-byte aligned"):
        invoke(x_unaligned, prev_res, prev_post, prev_comb, *blocks, norm_w, None, out)
