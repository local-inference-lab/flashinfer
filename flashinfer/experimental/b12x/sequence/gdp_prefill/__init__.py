"""Chunked WY Gated DeltaProduct (GDP) prefill over a paged recurrent-state pool.

Consumes projected and convolved BF16 ``q [T, heads, 128]``,
``k [T, heads, H, 128]``, ``v [T, heads, H, 64]`` and either raw decay/beta
logits ``(a, b, A_log, dt_bias)`` (when ``Caps.fused_gate=True``) or
precomputed FP32 ``(g, beta)`` (when ``Caps.fused_gate=False``). Projection,
convolution, output RMSNorm, and output gating are external.

For each real token, the FP32 recurrent state ``[slot, heads, 64, 128]`` decays
once by ``exp(g)``, applies ``H`` sequential Householder delta-rule updates
with strictly FP32 post-sigmoid ``beta``, and produces BF16 readout
``scale * S @ l2norm(q)``. Within each 16-token chunk, the ``16 * H``
Householder updates are evaluated via exact FP32 block-16 triangular inversion
of ``(I + L)`` and tensor-core WY updates with FP32 state accumulation.

Requests occupy ``cu_seqlens[r]:cu_seqlens[r+1]``. Device scalars ``num_seqs``
and ``num_tokens`` select live work within fixed planned capacity. Negative
state indices and ``Caps.null_state_index`` represent null slots: a null
initial slot supplies zero state, and null final or checkpoint slots suppress
writes. Zero-length sequences copy initial state to final state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="gdp_prefill",
    group="sequence",
    api_style="planned",
    entry_points=(
        "Binding",
        "Caps",
        "GdpPrefillConfig",
        "GdpPrefillQuery",
        "Plan",
        "bind",
        "clear_caches",
        "gdp_prefill_out",
        "invocation_from_tensors",
        "is_supported",
        "plan",
        "reference",
        "run",
    ),
    dtypes=("bf16", "fp32", "int32", "int64"),
    recipes=("gated_delta_product",),
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/flashinfer",
        commit="5a4d39eda",
        paths=(
            "flashinfer/experimental/b12x/sequence/_shared/delta_prefill/_cute_kernels.py",
        ),
    ),
    test_path="tests/experimental/b12x/test_gdp_prefill.py",
    since="1.4.0",
    notes=(
        "SM120-verified CuTe-DSL chunked WY Gated DeltaProduct prefill "
        "(K=128, V=64, H=1..4, 16-token chunks, FP32 state and beta); "
        "SM121 uses a 16 MiB window budget and is not yet hardware-verified."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        Binding,
        Caps,
        GdpPrefillConfig,
        GdpPrefillQuery,
        Plan,
        bind,
        clear_caches,
        gdp_prefill_out,
        invocation_from_tensors,
        is_supported,
        plan,
        reference,
        run,
    )

install_lazy_api(globals(), META)
