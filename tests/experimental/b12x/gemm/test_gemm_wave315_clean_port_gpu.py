"""Single-GPU SM120 verification for Wave 31.5 clean-port GEMM features."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.dense_gemm.compile import _get_compiled_dense_gemm
from b12x._lib.dense_gemm.execution import dense_gemm
from b12x._lib.dense_gemm.reductions import (
    _reduce_split_k5_bf16,
    _reduce_split_k8_bf16,
)
from b12x._lib.intrinsics.reference import as_grouped_scale_view_mx
from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
from b12x.gemm import bf16_gemv, blockscaled, wo_projection as wo
from b12x.gemm._shared.wo_mxfp8 import (
    empty_mxfp8_rows_for_dense_gemm,
    quantize_wo_projection_weights_mxfp8_torch,
)
from b12x.gemm.blockscaled import _epilogues as epilogues
from b12x.gemm.blockscaled._nvfp4_tc_gemv import NVFP4_TC_GEMV_MAX_ROWS
from b12x.gemm.blockscaled._linear import pack_mxfp8_linear_weight
from b12x.gemm.blockscaled._tuning import BlockscaledConfig
from b12x.preparation import PreparationSession, PreparedCall
from b12x.testing.reference.helpers import require_b12x
from .test_blockscaled_a16 import make_weight, prepared_execution


def _pack_mxfp8_ref_pair(rows: int, cols: int, k: int, device: torch.device, seed: int):
    from b12x.gemm._shared.wo_mxfp8 import dequantize_mxfp8_rows_torch

    gen = torch.Generator(device=device).manual_seed(seed)
    a_bf16 = (torch.randn((rows, k), generator=gen, device=device) * 0.25).to(
        torch.bfloat16
    )
    b_bf16 = (torch.randn((cols, k), generator=gen, device=device) * 0.25).to(
        torch.bfloat16
    )
    a_q = empty_mxfp8_rows_for_dense_gemm(rows, k, device=device)
    quantize_mxfp8_rows_cute(a_bf16, a_q.values, a_q.scale_rows, a_q.scale_mma)
    b_q = empty_mxfp8_rows_for_dense_gemm(cols, k, device=device)
    quantize_mxfp8_rows_cute(b_bf16, b_q.values, b_q.scale_rows, b_q.scale_mma)
    a_deq = dequantize_mxfp8_rows_torch(a_q.values, a_q.scale_rows)
    b_deq = dequantize_mxfp8_rows_torch(b_q.values, b_q.scale_rows)
    ref = (a_deq.float() @ b_deq.float().T).to(torch.bfloat16)
    return a_bf16, b_bf16, a_q, b_q, ref


def test_prefill_128x256_v1_v2_streamk_quantize_c_and_splitk5_k8():
    require_b12x()
    device = torch.device("cuda")

    # 1. Split-K=5 and Split-K=8 reduction kernels (dense GEMM partial layout [m, n, k_splits] stride (n, 1, m*n)).
    m_sk, n_sk = 64, 512
    p5_buf = torch.randn((5, m_sk, n_sk), device=device, dtype=torch.bfloat16) * 0.2
    p5 = p5_buf.permute(1, 2, 0)
    out5 = torch.empty((m_sk, n_sk, 1), device=device, dtype=torch.bfloat16)
    _reduce_split_k5_bf16(p5, out5, m=m_sk, n=n_sk)
    torch.testing.assert_close(
        out5.squeeze(-1),
        p5_buf.float().sum(dim=0).to(torch.bfloat16),
        atol=2e-2,
        rtol=2e-2,
    )

    p8_buf = torch.randn((8, m_sk, n_sk), device=device, dtype=torch.bfloat16) * 0.2
    p8 = p8_buf.permute(1, 2, 0)
    out8 = torch.empty((m_sk, n_sk, 1), device=device, dtype=torch.bfloat16)
    _reduce_split_k8_bf16(p8, out8, m=m_sk, n=n_sk)
    torch.testing.assert_close(
        out8.squeeze(-1),
        p8_buf.float().sum(dim=0).to(torch.bfloat16),
        atol=2e-2,
        rtol=2e-2,
    )

    # 2. MXFP8 128x256x64 BF16 + preserve_raster + fused quantize_c (quantize_c_write_scale_rows=False).
    import cutlass
    from b12x._lib.dense_gemm.config import _DenseGemmPolicy
    from b12x._lib.utils.device import get_num_sm

    rows, cols, k = 256, 512, 1024
    _, _, a_q, b_q, ref = _pack_mxfp8_ref_pair(rows, cols, k, device, seed=11)
    alpha = torch.ones((1,), device=device, dtype=torch.float32)
    sm_count = get_num_sm(device)

    for preserve_raster in (False, True):
        c_out = torch.empty((rows, cols, 1), device=device, dtype=torch.bfloat16)
        policy = _DenseGemmPolicy(
            single_work_tile_per_cta=False,
            direct_one_m_tile_scheduler=False,
            use_m1_non_tma=False,
            split_k_slices=1,
            split_k_atomic_bf16=True,
            large_m_unroll=True,
            preserve_raster=preserve_raster,
        )
        runner = _get_compiled_dense_gemm(
            n=cols,
            k=k,
            l=1,
            c_l=1,
            a_major="k",
            b_major="k",
            c_major="n",
            ab_dtype=cutlass.Float8E4M3FN,
            sf_dtype=cutlass.Float8E8M0FNU,
            c_dtype=cutlass.BFloat16,
            alpha_dtype=cutlass.Float32,
            sf_vec_size=32,
            mma_k=64,
            tile_k=64,
            mma_tiler_mn=(128, 256),
            cluster_shape_mn=(1, 1),
            policy=policy,
            sm_count=sm_count,
            sm_version="120",
            load_path="tma",
            swap_ab=False,
            sfb_k_reuse=False,
            b_tile_major=False,
            alpha_is_one=True,
            device_ordinal=device.index or 0,
        )
        runner(
            a_tensor_gpu=a_q.values.view(rows, k, 1),
            b_tensor_gpu=b_q.values.view(cols, k, 1),
            sfa_tensor_gpu=a_q.scale_mma,
            sfb_tensor_gpu=b_q.scale_mma,
            c_tensor_gpu=c_out,
            alpha_tensor_gpu=alpha,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(c_out.squeeze(-1), ref, atol=8e-2, rtol=8e-2)

    # 3. Fused quantize_c with quantize_c_write_scale_rows=False on 128x256x64.
    c_out_qc = torch.empty((rows, cols, 1), device=device, dtype=torch.bfloat16)
    c_q = empty_mxfp8_rows_for_dense_gemm(rows, cols, device=device)
    sentinel_scale_rows = torch.full_like(c_q.scale_rows.view(torch.uint8), 0xA5)
    c_q.scale_rows.view(torch.uint8).copy_(sentinel_scale_rows)
    policy_qc = _DenseGemmPolicy(
        single_work_tile_per_cta=False,
        direct_one_m_tile_scheduler=False,
        use_m1_non_tma=False,
        split_k_slices=1,
        split_k_atomic_bf16=True,
        large_m_unroll=True,
        preserve_raster=False,
    )
    runner_qc = _get_compiled_dense_gemm(
        n=cols,
        k=k,
        l=1,
        c_l=1,
        a_major="k",
        b_major="k",
        c_major="n",
        ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16,
        alpha_dtype=cutlass.Float32,
        sf_vec_size=32,
        mma_k=64,
        tile_k=64,
        mma_tiler_mn=(128, 256),
        cluster_shape_mn=(1, 1),
        policy=policy_qc,
        sm_count=sm_count,
        sm_version="120",
        load_path="tma",
        swap_ab=False,
        sfb_k_reuse=False,
        b_tile_major=False,
        quantize_c=True,
        quantize_c_write_scale_rows=False,
        alpha_is_one=True,
        device_ordinal=device.index or 0,
    )
    runner_qc(
        a_tensor_gpu=a_q.values.view(rows, k, 1),
        b_tensor_gpu=b_q.values.view(cols, k, 1),
        sfa_tensor_gpu=a_q.scale_mma,
        sfb_tensor_gpu=b_q.scale_mma,
        c_tensor_gpu=c_out_qc,
        alpha_tensor_gpu=alpha,
        quant_c_values_gpu=c_q.values,
        quant_c_scale_rows_gpu=c_q.scale_rows,
        quant_c_scale_mma_gpu=c_q.scale_mma,
    )
    torch.cuda.synchronize(device)
    ref_q = empty_mxfp8_rows_for_dense_gemm(rows, cols, device=device)
    quantize_mxfp8_rows_cute(ref, ref_q.values, ref_q.scale_rows, ref_q.scale_mma)
    torch.testing.assert_close(
        c_q.values.float(), ref_q.values.float(), atol=1.5, rtol=0.15
    )
    # scale_rows must remain untouched when quantize_c_write_scale_rows=False.
    assert torch.equal(c_q.scale_rows.view(torch.uint8), sentinel_scale_rows)
    # scale_mma must match reference UE8M0 exponents (allow +/-1 ULP rounding at boundaries).
    diff_exp = (
        c_q.scale_mma.view(torch.uint8).to(torch.int16)
        - ref_q.scale_mma.view(torch.uint8).to(torch.int16)
    ).abs()
    assert int(diff_exp.max().item()) <= 1


def test_wo_projection_split_a_b_and_inv_rope_no_scale_rows():
    require_b12x()
    device = torch.device("cuda")
    tokens, groups, group_width, rank, hidden = 32, 4, 256, 128, 512
    gen = torch.Generator(device=device).manual_seed(23)
    wo_a_bf16 = (
        torch.randn((groups, rank, group_width), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)
    wo_b_bf16 = (
        torch.randn((hidden, groups * rank), generator=gen, device=device) * 0.1
    ).to(torch.bfloat16)
    weights = quantize_wo_projection_weights_mxfp8_torch(wo_a_bf16, wo_b_bf16)
    source = (
        torch.randn((tokens, groups, group_width), generator=gen, device=device) * 0.25
    ).to(torch.bfloat16)
    caps = wo.Caps(
        device=device,
        max_tokens=tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    plan = wo.plan(
        caps,
        invocation={
            "sfb_k_replicated": False,
            "wo_a_tiled": False,
            "wo_b_tiled": False,
        },
    )
    out_full = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    out_split = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    scratch_holder: list[torch.Tensor] = []

    def _prep_wo(st):
        specs = st.scratch_specs()
        buf = torch.empty(specs[0].shape, dtype=specs[0].dtype, device=device)
        scratch_holder.append(buf)
        binding = st.bind(
            source_tgd=source,
            weights=weights,
            out=out_full,
            scratch=buf,
            return_3d=False,
        )
        return PreparedCall(run=lambda: st.run(binding), output=out_full)

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare((plan.request(name="wo-split", prepare_call=_prep_wo),))
        scratch = scratch_holder[-1]
        binding = wo.bind(
            plan,
            source_tgd=source,
            weights=weights,
            out=out_full,
            scratch=scratch,
            return_3d=False,
        )
        wo.run(binding=binding, plan=plan)

        # Split prequantized WO-A -> WO-B path matches combined WO projection.
        x_q = wo.quantize_input(source, plan=plan)
        dep = wo.run_prequantized_wo_a(
            x_q.values, x_q.scale_mma, weights.wo_a, scratch=scratch, plan=plan
        )
        wo.run_prequantized_wo_b(
            dep, weights.wo_b, out=out_split, scratch=scratch, plan=plan
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_split, out_full, atol=2e-2, rtol=2e-2)


def test_nvfp4_tc_gemv_m64_m80_and_n128_ck128_pipeline():
    from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
        compile_nvfp4_tc_gemv,
        nvfp4_tc_gemv_n128_enabled,
    )

    require_b12x()
    device = torch.device("cuda")
    assert NVFP4_TC_GEMV_MAX_ROWS == 80
    assert nvfp4_tc_gemv_n128_enabled() is True

    # 1. Prepared blockscaled.mm at M=64 and M=80 (auto-upgrades tile_n=64 -> n_per_cta=128 at wide N=16384!).
    for m, n, k, warps in (
        (64, 16384, 1024, 8),
        (80, 16384, 1024, 8),
        (80, 2048, 1024, 4),
    ):
        torch.manual_seed(100 + m + n + warps)
        weight, decoded, _ = make_weight("nvfp4", n, k)
        source = (torch.randn((m, k), device=device) * 0.25).to(torch.bfloat16)
        fp32_ref = source.float() @ decoded.T

        tc_cfg = BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=64,
            tile_k=64,
            split_k=1,
            mma_warps=warps,
            a16_backend="tc_gemv",
        )
        with prepared_execution(
            source, weight, activation_mode="a16", expected_m=m, config=tc_cfg
        ) as (_, tc_plan):
            out = blockscaled.mm(source, weight, plan=tc_plan)
            torch.cuda.synchronize(device)
            assert out.shape == (m, n)
            assert out.dtype == torch.bfloat16
            rel_err = torch.linalg.vector_norm(
                out.float() - fp32_ref
            ) / torch.linalg.vector_norm(fp32_ref).clamp_min(1e-12)
            assert float(rel_err) < 5e-3

    # 2. Direct N=128 ck=128 2-stage cp.async L2 256B pipeline_x=True kernel at M=80.
    m, n, k = 80, 2048, 1024
    torch.manual_seed(999)
    weight, decoded, _ = make_weight("nvfp4", n, k)
    source = (torch.randn((m, k), device=device) * 0.25).to(torch.bfloat16)
    fp32_ref = source.float() @ decoded.T
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    runner = compile_nvfp4_tc_gemv(
        device.index or 0,
        n,
        k,
        k,
        m,
        1,
        8,
        128,
        alpha_reciprocal=(weight.global_scale_kind == "reciprocal"),
        evict_ck128=True,
        pipeline_x=True,
    )
    runner(
        source,
        weight.values,
        weight.scale_mma,
        weight.global_scale,
        out,
        None,
        None,
        None,
    )
    torch.cuda.synchronize(device)
    rel_err = torch.linalg.vector_norm(
        out.float() - fp32_ref
    ) / torch.linalg.vector_norm(fp32_ref).clamp_min(1e-12)
    assert float(rel_err) < 5e-3


def test_bf16_gemv_m48_m64_bind_alpha_and_small_k16_preserved():
    from b12x.gemm.bf16_gemv import _tensor_core as bf16_tc

    require_b12x()
    device = torch.device("cuda")
    assert bf16_tc.TC_MAX_ROWS == 64
    assert hasattr(bf16_tc, "SmallK16GemmKernel")

    # 1. TC-GEMV at M=48 and M=64 with persistent self-resetting split-K flags via bind() and alpha != 1.0.
    for m in (48, 64):
        n, k = 256, 2048
        gen = torch.Generator(device=device).manual_seed(500 + m)
        x = (torch.randn((m, k), generator=gen, device=device) * 0.25).to(
            torch.bfloat16
        )
        w = (torch.randn((n, k), generator=gen, device=device) * 0.25).to(
            torch.bfloat16
        )
        out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        alpha = 0.5
        q = bf16_gemv.query_from_call(x, w, out=out, alpha=alpha)
        plan = bf16_gemv.plan(
            q,
            override=bf16_gemv.GemvConfig(
                backend="tc",
                split_k=4,
            ),
        )
        with PreparationSession(device=device, autotune=False) as session:
            session.prepare(
                (
                    plan.request(
                        name=f"tc-m{m}",
                        prepare_call=lambda st: PreparedCall(
                            run=lambda: st.run(x, w, out=out, alpha=alpha),
                            output=out,
                        ),
                    ),
                )
            )
            binding = bf16_gemv.bind(plan, x, w, out=out, alpha=alpha)
            # Replay 4 times to verify self-resetting persistent flags across replays.
            ref = (alpha * (x.float() @ w.float().T)).to(torch.bfloat16)
            for _ in range(4):
                out.zero_()
                binding.run()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)

    # 2. Preserved SmallK16GemmKernel (K=16, N=64, M=32).
    x16 = (torch.randn((32, 16), device=device) * 0.25).to(torch.bfloat16)
    w16 = (torch.randn((64, 16), device=device) * 0.25).to(torch.bfloat16)
    out16 = torch.empty((32, 64), dtype=torch.bfloat16, device=device)
    q16 = bf16_gemv.query_from_call(x16, w16, out=out16)
    plan16 = bf16_gemv.plan(q16)
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan16.request(
                    name="small-k16",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x16, w16, out=out16),
                        output=out16,
                    ),
                ),
            )
        )
        bf16_gemv.mm(x16, w16, out=out16, plan=plan16)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(
            out16,
            (x16.float() @ w16.float().T).to(torch.bfloat16),
            atol=2e-2,
            rtol=2e-2,
        )


def test_blockscaled_epilogue_contracts_and_dense_residual_runner():
    require_b12x()
    device = torch.device("cuda")
    assert epilogues.SUPPORTS_DENSE_RESIDUAL_EPILOGUE is True
    assert epilogues.SUPPORTS_DENSE_ROPE_EPILOGUE is True
    assert epilogues.SUPPORTS_K_ALIGNMENT_64 is True
    assert epilogues.SUPPORTS_SWIGLU_QUANTIZE_ROWS is True
    assert epilogues.should_fuse_dense_rope(64, head_dim=128, rope_dim=64) is True
    assert epilogues.should_pack_unpadded_k64(192, device) is True
    assert epilogues.should_pack_unpadded_k64(256, device) is False

    # Test DenseResidualRunner (fused MXFP8 DenseGemm + BF16 residual epilogue).
    m, n, k = 128, 256, 512
    torch.manual_seed(77)
    weight, decoded_w, _ = make_weight("mxfp8", n, k)
    x = (torch.randn((m, k), device=device) * 0.25).to(torch.bfloat16)
    res = (torch.randn((m, n), device=device) * 0.25).to(torch.bfloat16)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    with prepared_execution(
        x,
        weight,
        activation_mode="quantized",
        out=out,
        expected_m=m,
    ) as (_, plan):
        out_plain = torch.empty_like(out)
        blockscaled.mm(x, weight, out=out_plain, plan=plan)
        runner = epilogues.prepare_dense_residual(plan)
        assert runner is not None
        ws_bytes = max(plan.prepared.state.required_workspace, 1 << 20)
        ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)
        ok = epilogues.run_quantized_dense_residual(
            runner,
            plan,
            x,
            weight.weight.values,
            weight.weight.scale_mma,
            out,
            res,
            ws,
        )
        assert ok is True
        torch.cuda.synchronize(device)
        ref = (out_plain.float() + res.float()).to(torch.bfloat16)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
