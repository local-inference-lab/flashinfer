"""Prepared split query/KV RMS normalization with MXFP8 query encoding.

The input contains 1280 query features followed by 512 latent-KV features.
Each part uses FP32 RMS statistics and its checkpoint affine vector, then
writes BF16. Query encoding consumes that rounded BF16 result, using E4M3
values and per-32 UE8M0 scales with min_amax=1e-4. Caller-owned output bases
use ``mxfp8.dense_rows_storage_shapes(M, 1280)``; their canonical
``MXFP8Rows`` views are built with ``mxfp8.dense_rows_from_bases``. The
producer writes every logical value and scale on each replay. Incoming affine
prefetch and outgoing dependent-launch release are separate declarations.
Also provides fused KV RoPE, block-32 SWA MXFP8 quantization (528 B/row),
and fused split-K 4/5/8 ``qkv_a`` partial reduction + SWA window cache writer.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="mla_norm_mxfp8",
    group="quantization",
    api_style="planned",
    entry_points=(
        "Query",
        "Config",
        "plan",
        "run",
        "run_swa_quant",
        "SUPPORTED_SPLIT_K_SLICES",
        "supports_reduce_norm",
        "prepare_reduce_norm",
        "reduce_norm_partials",
        "run_reduce_norm",
        "run_reduce_norm_with_swa",
        "is_supported",
    ),
    dtypes=("bf16", "fp32"),
    recipes=("mxfp8",),
    provenance=Provenance(
        repo="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017",
        commit="1bae0e1088993b9b82de08f59de5be5a34e42170",
        paths=("inference/model.py", "inference/kernel.py"),
    ),
    test_path="tests/experimental/b12x/quantization/test_mla_norm_mxfp8.py",
    since="0.7.1",
    notes=(
        "Triton split RMSNorm, BF16-seam MXFP8 query encoding, fused KV RoPE, "
        "block-32 SWA MXFP8 quantization, and split-K 4/5/8 reduce-norm + SWA cache writer."
    ),
)
if TYPE_CHECKING:
    from .api import (
        Config,
        Query,
        SUPPORTED_SPLIT_K_SLICES,
        is_supported,
        plan,
        prepare_reduce_norm,
        reduce_norm_partials,
        run,
        run_reduce_norm,
        run_reduce_norm_with_swa,
        run_swa_quant,
        supports_reduce_norm,
    )
install_lazy_api(globals(), META)
