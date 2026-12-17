"""Stateful packed Gated DeltaProduct (GDP) decode and speculative recovery.

Consumes projected and convolved BF16 ``q [T, heads, 128]``,
``k [T, heads, H, 128]``, ``v [T, heads, H, 64]`` and either raw decay/beta
logits ``(a, b, A_log, dt_bias)`` (when ``Caps.fused_gate=True``) or
precomputed FP32 ``(g, beta)`` (when ``Caps.fused_gate=False``).

For each real token, the FP32 recurrent state ``[slot, heads, 64, 128]`` decays
once by ``exp(g)``, applies ``H`` sequential Householder delta-rule updates
with strictly FP32 post-sigmoid ``beta``, and reads out ``scale * S @ l2norm(q)``
as BF16. Any negative state index or ``Caps.null_state_index`` marks a padding
slot whose output rows are zeroed without touching recurrent state.

With ``Caps.recover_speculative_state=False``, decode updates destination slots
in place. With ``Caps.recover_speculative_state=True``, verification leaves
committed states untouched and records FP32 per-token ``delta_cache``,
normalized ``k_cache``, and ``decay_cache``; ``bind_commit`` / ``run_commit``
(single-layer) and ``bind_multi_layer_commit`` / ``run_multi_layer_commit``
(all layers in one launch) replay the accepted prefix bitwise identically to
running only ``accepted_len`` single-token decodes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="gdp_decode",
    group="sequence",
    api_style="planned",
    entry_points=(
        "Binding",
        "Caps",
        "CommitBinding",
        "GdpDecodeConfig",
        "GdpDecodeQuery",
        "MultiLayerCommitBinding",
        "Plan",
        "bind",
        "bind_commit",
        "bind_multi_layer_commit",
        "clear_caches",
        "gdp_decode_commit_out",
        "gdp_decode_multi_layer_commit_out",
        "gdp_decode_out",
        "gdp_verify_out",
        "invocation_from_tensors",
        "is_supported",
        "plan",
        "reference",
        "run",
        "run_commit",
        "run_multi_layer_commit",
    ),
    dtypes=("bf16", "fp32", "int32", "int64"),
    recipes=("gated_delta_product",),
    provenance=Provenance(
        repo="https://github.com/local-inference-lab/flashinfer",
        commit="5a4d39eda",
        paths=("flashinfer/experimental/b12x/sequence/gdn_decode/_cute_kernels.py",),
    ),
    test_path="tests/experimental/b12x/test_gdp_decode.py",
    since="1.4.0",
    notes=(
        "SM120-verified CuTe-DSL Gated DeltaProduct decode and speculative "
        "record-and-commit recovery (K=128, V=64, H=1..4, FP32 state and beta); "
        "SM121 is not yet hardware-verified."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        Binding,
        Caps,
        CommitBinding,
        GdpDecodeConfig,
        GdpDecodeQuery,
        MultiLayerCommitBinding,
        Plan,
        bind,
        bind_commit,
        bind_multi_layer_commit,
        clear_caches,
        gdp_decode_commit_out,
        gdp_decode_multi_layer_commit_out,
        gdp_decode_out,
        gdp_verify_out,
        invocation_from_tensors,
        is_supported,
        plan,
        reference,
        run,
        run_commit,
        run_multi_layer_commit,
    )

install_lazy_api(globals(), META)
