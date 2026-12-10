"""Prepared compressed sparse MLA for DeepSeek V4/V4.1 on SM12x.

``plan(Caps(...), invocation=invocation_from_descriptors(...))`` declares an
immutable compressed-cache ABI. A preparation session materializes it; only the
prepared ``Plan`` can be bound and run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="compressed_sparse_mla",
    group="attention",
    api_style="prepared",
    entry_points=(
        "Caps",
        "Plan",
        "Binding",
        "Scratch",
        "H24_HEADS",
        "H24DecodeKernel",
        "H24PrefillKernel",
        "H24PrefillLaunch",
        "H24PrefillMxfp8Kernel",
        "H24PrefillSplitKernel",
        "MLA_PREFILL_MG_SUPPORTS_DSV41_BLK320",
        "MLA_PREFILL_MG_SUPPORTS_MXFP8_INV_ROPE_OUT",
        "MLA_PREFILL_MG_SUPPORTS_Q_ANGLES",
        "MLA_PREFILL_MG_SUPPORTS_SWA32_PIPE",
        "SparseMlaConfig",
        "SparseMlaQuery",
        "CacheWriterQuery",
        "invocation_from_tensors",
        "invocation_from_descriptors",
        "plan_cache_writer",
        "write_cache",
        "page_nbytes",
        "plan",
        "bind",
        "run",
        "run_h24_decode",
        "run_h24_prefill",
        "compute_h24_balanced_split_ranges",
        "split_chunks_for_contract",
        "is_supported",
        "clear_caches",
    ),
    dtypes=("bf16", "fp8_e4m3"),
    recipes=("dsv4", "dsv41"),
    requires=("triton",),
    provenance=Provenance(
        repo="https://github.com/lukealonso/b12x",
        commit="6627d342",
        paths=(
            "b12x/attention/mla/compressed_api.py",
            "b12x/integration/compressed_scratch.py",
        ),
    ),
    test_path="tests/experimental/b12x/attention/test_compressed_sparse_mla.py",
    since="0.7.0",
)

if TYPE_CHECKING:  # static analysis only; runtime resolution is lazy
    from .api import (  # noqa: F401
        Binding,
        Caps,
        H24_HEADS,
        H24DecodeKernel,
        H24PrefillKernel,
        H24PrefillLaunch,
        H24PrefillMxfp8Kernel,
        H24PrefillSplitKernel,
        MLA_PREFILL_MG_SUPPORTS_DSV41_BLK320,
        MLA_PREFILL_MG_SUPPORTS_MXFP8_INV_ROPE_OUT,
        MLA_PREFILL_MG_SUPPORTS_Q_ANGLES,
        MLA_PREFILL_MG_SUPPORTS_SWA32_PIPE,
        Plan,
        Scratch,
        SparseMlaConfig,
        SparseMlaQuery,
        CacheWriterQuery,
        bind,
        compute_h24_balanced_split_ranges,
        invocation_from_descriptors,
        clear_caches,
        invocation_from_tensors,
        is_supported,
        plan,
        run,
        run_h24_decode,
        run_h24_prefill,
        page_nbytes,
        plan_cache_writer,
        write_cache,
        split_chunks_for_contract,
    )

install_lazy_api(globals(), META)
