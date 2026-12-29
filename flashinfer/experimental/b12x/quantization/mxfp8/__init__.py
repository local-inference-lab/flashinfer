"""Prepared BF16/FP16 row quantization into dense-GEMM MXFP8 storage.

``query_from_call`` records the source and output-scale layouts, then
``plan`` declares the fixed CuTe specialization.  A ``PreparationSession``
compiles and primes it; ``quantize_rows(..., plan=plan)`` writes the
caller-owned values and scale buffers without selection or JIT at run time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="mxfp8",
    group="quantization",
    api_style="planned",
    entry_points=(
        "Mxfp8Config",
        "Mxfp8Query",
        "MXFP8Rows",
        "dense_rows_storage_shapes",
        "dense_rows_from_bases",
        "dense_scale_storage",
        "dense_scale_view_from_storage",
        "dequantize_mxfp8_rows_torch",
        "materialize_mxfp8_scale_rows",
        "plan",
        "query_from_call",
        "quantize_mxfp8_rows_cute",
        "quantize_mxfp8_rows_torch",
        "quantize_rows",
        "quantize_dense_rows",
        "swiglu_quantize_rows",
        "FusedActCaps",
        "FusedActMxfp8Kernel",
        "FusedActMxfp8Query",
        "SUPPORTS_FUSED_ACT_MXFP8",
        "plan_fused_act",
        "run_fused_act",
        "compile_fused_act_mxfp8",
        "launch_fused_act_mxfp8",
        "fused_act_mxfp8_scale_shape",
        "fused_act_mxfp8_input_width",
        "fused_act_mxfp8_supported",
        "clear_fused_act_mxfp8_cache",
        "FusedRmsNormCaps",
        "FusedRmsNormMxfp8Kernel",
        "FusedRmsNormMxfp8Outputs",
        "FusedRmsNormMxfp8Query",
        "PreparedFusedRmsNormMxfp8",
        "SUPPORTS_FUSED_RMSNORM_MXFP8",
        "plan_fused_rmsnorm",
        "run_fused_rmsnorm",
        "compile_fused_rmsnorm_mxfp8",
        "fused_rmsnorm_mxfp8",
        "allocate_fused_rmsnorm_mxfp8_outputs",
        "mxfp8_scale_shape",
        "clear_fused_rmsnorm_mxfp8_cache",
        "clear_caches",
        "is_supported",
    ),
    dtypes=("bf16", "fp16"),
    recipes=("mxfp8",),
    provenance=Provenance(
        repo="https://github.com/lukealonso/b12x",
        commit="6627d342",
        paths=("b12x/gemm/mxfp8_quant_cute.py",),
    ),
    test_path="tests/experimental/b12x/quantization/test_mxfp8.py",
    since="0.7.0",
)

if TYPE_CHECKING:  # static analysis only; runtime resolution is lazy
    from .api import (  # noqa: F401
        SUPPORTS_FUSED_ACT_MXFP8,
        SUPPORTS_FUSED_RMSNORM_MXFP8,
        FusedActCaps,
        FusedActMxfp8Kernel,
        FusedActMxfp8Query,
        FusedRmsNormCaps,
        FusedRmsNormMxfp8Kernel,
        FusedRmsNormMxfp8Outputs,
        FusedRmsNormMxfp8Query,
        Mxfp8Config,
        Mxfp8Query,
        MXFP8Rows,
        PreparedFusedRmsNormMxfp8,
        allocate_fused_rmsnorm_mxfp8_outputs,
        clear_caches,
        clear_fused_act_mxfp8_cache,
        clear_fused_rmsnorm_mxfp8_cache,
        compile_fused_act_mxfp8,
        compile_fused_rmsnorm_mxfp8,
        dense_rows_from_bases,
        dense_rows_storage_shapes,
        dense_scale_storage,
        dense_scale_view_from_storage,
        fused_act_mxfp8_input_width,
        fused_act_mxfp8_scale_shape,
        fused_act_mxfp8_supported,
        fused_rmsnorm_mxfp8,
        is_supported,
        launch_fused_act_mxfp8,
        mxfp8_scale_shape,
        plan,
        plan_fused_act,
        plan_fused_rmsnorm,
        quantize_dense_rows,
        quantize_rows,
        query_from_call,
        run_fused_act,
        run_fused_rmsnorm,
        swiglu_quantize_rows,
    )

install_lazy_api(globals(), META)
