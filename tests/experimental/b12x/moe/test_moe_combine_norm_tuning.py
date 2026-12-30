"""Tuning contract, validation, compile-key distinctness, and CUDA parity for moe.combine_norm."""

from __future__ import annotations

from dataclasses import replace
import gc
import subprocess
import sys

import pytest
import torch

from b12x.moe import combine_norm
from b12x.moe._fused_moe_combine_norm import (
    FusedMoeCombineResidualNormKernel,
    VALID_NUM_WARPS,
)
from b12x.moe.combine_norm import _preparation as prep
from b12x.moe.combine_norm._tuning import (
    COMBINE_NORM_WARP_CHOICES,
    FusedMoeCombineNormConfig,
    FusedMoeCombineNormQuery,
    TUNING,
)
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.catalog import TUNING_COMPONENTS
from b12x.preparation.session import _declaration_key
from b12x.preparation.types import DeviceIdentity

_SM121 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA GB10",
    compute_capability=(12, 1),
    sm_count=48,
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    compute_capability=(12, 0),
    sm_count=188,
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA B300",
    compute_capability=(10, 3),
    sm_count=148,
)
_SM89 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA L40S",
    compute_capability=(8, 9),
    sm_count=142,
)


def _make_query(
    *,
    hidden_size: int = 4096,
    top_k: int = 8,
    max_rows: int | None = None,
    has_shared_expert: bool = True,
    has_residual: bool = True,
    norm_dtype: str | None = "fp32",
    norm_weight_dtype: str = "bfloat16",
    use_pdl: bool = True,
    fast_math: bool = False,
    autotune_effort: str = "default",
) -> FusedMoeCombineNormQuery:
    return FusedMoeCombineNormQuery(
        hidden_size=hidden_size,
        top_k=top_k,
        max_rows=max_rows,
        has_shared_expert=has_shared_expert,
        has_residual=has_residual,
        norm_dtype=norm_dtype,
        norm_weight_dtype=norm_weight_dtype,
        use_pdl=use_pdl,
        fast_math=fast_math,
        autotune_effort=autotune_effort,
    )


def test_combine_norm_registered_in_catalog_and_fingerprint_stable() -> None:
    matches = [r for r in TUNING_COMPONENTS if r.op_qualname == "moe.combine_norm"]
    assert len(matches) == 1
    assert matches[0].load() is TUNING
    assert len(TUNING.source_fingerprint) == 64
    assert TUNING.query_schema_version == 23
    assert TUNING.config_schema_version == 23
    assert TUNING.candidate_contract_version == 1


def test_tuning_module_imports_without_cutlass() -> None:
    code = (
        "import sys; sys.modules['cutlass'] = None; "
        "from b12x.moe.combine_norm._tuning import TUNING, FusedMoeCombineNormConfig; "
        "assert TUNING.component_id == 'moe.combine_norm'; "
        "assert FusedMoeCombineNormConfig().num_warps == 8"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("device", (_SM121, _SM120, _SM103, None))
@pytest.mark.parametrize("hidden_size", (128, 256, 512, 1024, 2048, 4096, 5120, 7168))
@pytest.mark.parametrize("use_pdl", (True, False))
def test_combine_norm_defaults_and_effort_hierarchy(
    device: DeviceIdentity | None, hidden_size: int, use_pdl: bool
) -> None:
    q_def = _make_query(
        hidden_size=hidden_size, use_pdl=use_pdl, autotune_effort="default"
    )
    default_cfg = TUNING.default_config(q_def, device)
    assert default_cfg == FusedMoeCombineNormConfig(num_warps=8, use_pdl=use_pdl)
    TUNING.validate_config(q_def, default_cfg, device)

    off_set = {
        c for _, c in TUNING.choices(replace(q_def, autotune_effort="off"), device)
    }
    def_set = {c for _, c in TUNING.choices(q_def, device)}
    aud_set = {
        c for _, c in TUNING.choices(replace(q_def, autotune_effort="audit"), device)
    }
    assert off_set == {default_cfg}
    assert default_cfg in def_set
    assert off_set <= def_set <= aud_set
    # Default effort keeps use_pdl locked to query.use_pdl.
    assert {c.use_pdl for c in def_set} == {use_pdl}
    if hidden_size >= 1024:
        assert {8, 16, 32} <= {c.num_warps for c in def_set}
    if use_pdl:
        assert {c.use_pdl for c in aud_set} == {False, True}
    else:
        assert {c.use_pdl for c in aud_set} == {False}
    assert {c.num_warps for c in aud_set} == set(COMBINE_NORM_WARP_CHOICES)


def test_combine_norm_pdl_and_validation_guards() -> None:
    q_pdl = _make_query(use_pdl=True)
    # Below SM90: default drops PDL to False and use_pdl=True is rejected.
    assert TUNING.default_config(q_pdl, _SM89) == FusedMoeCombineNormConfig(
        num_warps=8, use_pdl=False
    )
    with pytest.raises(ValueError, match="compute capability >= 9.0"):
        TUNING.validate_config(
            q_pdl, FusedMoeCombineNormConfig(num_warps=8, use_pdl=True), _SM89
        )

    # Caller query.use_pdl=False forbids use_pdl=True config on all devices.
    q_no_pdl = _make_query(use_pdl=False)
    with pytest.raises(ValueError, match="conflicts with query.use_pdl=False"):
        TUNING.validate_config(
            q_no_pdl, FusedMoeCombineNormConfig(num_warps=8, use_pdl=True), _SM121
        )

    # Invalid num_warps and unhashable autotune_effort rejected cleanly.
    for bad_w in (0, 2, 6, 64, True):
        with pytest.raises(ValueError, match="num_warps"):
            FusedMoeCombineNormConfig(num_warps=bad_w)
        with pytest.raises(ValueError, match="num_warps"):
            FusedMoeCombineResidualNormKernel(4096, 8, num_warps=bad_w)
    with pytest.raises(ValueError, match="autotune_effort"):
        _make_query(autotune_effort=[])  # type: ignore[arg-type]


def test_combine_norm_kernel_keys_distinct_across_num_warps_and_pdl() -> None:
    assert VALID_NUM_WARPS == COMBINE_NORM_WARP_CHOICES
    q = _make_query(hidden_size=4096, top_k=8, use_pdl=True)
    keys = {
        prep._kernel_key(q, FusedMoeCombineNormConfig(num_warps=w, use_pdl=pdl))
        for w in VALID_NUM_WARPS
        for pdl in (False, True)
    }
    assert len(keys) == len(VALID_NUM_WARPS) * 2


def test_combine_norm_max_rows_separates_selection_keys_and_shares_compile_jobs() -> (
    None
):
    for bad_rows in (0, -4, True, 1.5):
        with pytest.raises(ValueError, match="max_rows"):
            _make_query(max_rows=bad_rows)  # type: ignore[arg-type]

    p1 = combine_norm.plan(
        combine_norm.Caps(
            device="cuda:0", hidden_size=4096, top_k=8, max_rows=1, use_pdl=True
        )
    )
    p64 = combine_norm.plan(
        combine_norm.Caps(
            device="cuda:0", hidden_size=4096, top_k=8, max_rows=64, use_pdl=True
        )
    )
    p_none = combine_norm.plan(
        combine_norm.Caps(device="cuda:0", hidden_size=4096, top_k=8, use_pdl=True)
    )
    assert TUNING.encode_query(p1.query) != TUNING.encode_query(p64.query)
    assert TUNING.encode_query(p1.query) != TUNING.encode_query(p_none.query)
    assert _declaration_key(p1) != _declaration_key(p64)
    assert _declaration_key(p1) != _declaration_key(p_none)
    assert "max_rows" in TUNING.query_fields

    cfg = FusedMoeCombineNormConfig(num_warps=16, use_pdl=True)
    j1 = p1._compile_jobs(cfg, None)
    j64 = p64._compile_jobs(cfg, None)
    j_none = p_none._compile_jobs(cfg, None)
    assert j1 == j64 == j_none
    assert j1[0].args[0]["max_rows"] is None
    assert j1[0].args[0]["autotune_effort"] == "default"
    assert j1[0].args[1] == {"num_warps": 16, "use_pdl": True}


def test_combine_norm_query_fields_and_compile_job_pass_config() -> None:
    q_off = _make_query(autotune_effort="off")
    q_def = _make_query(autotune_effort="default")
    assert TUNING.encode_query(q_off) != TUNING.encode_query(q_def)
    assert "autotune_effort" in TUNING.query_fields

    p = combine_norm.plan(
        combine_norm.Caps(device="cuda:0", hidden_size=4096, top_k=8, use_pdl=True),
        override=FusedMoeCombineNormConfig(num_warps=16, use_pdl=True),
    )
    jobs = p._compile_jobs(
        FusedMoeCombineNormConfig(num_warps=16, use_pdl=True),
        None,
    )
    assert len(jobs) == 1
    assert jobs[0].args[1] == {"num_warps": 16, "use_pdl": True}


@pytest.mark.parametrize("hidden_size", (2048, 4096, 5120, 7168))
@pytest.mark.parametrize("norm_dtype", ("fp32", "fp64", None))
@pytest.mark.parametrize("num_warps", (4, 8, 16, 32))
def test_combine_norm_num_warps_parity_and_cudagraph_cuda(
    hidden_size: int, norm_dtype: str | None, num_warps: int
) -> None:
    if not combine_norm.is_supported():
        pytest.skip("SM120/SM121 and CuTe DSL required")
    device = torch.device("cuda", 0)
    torch.manual_seed(1234)
    rows, top_k = 8, 8
    expert_outputs = (
        torch.randn((rows * top_k, hidden_size), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    indices = torch.randperm(rows * top_k, dtype=torch.int32, device=device).reshape(
        rows, top_k
    )
    weights = torch.softmax(
        torch.randn((rows, top_k), dtype=torch.float32, device=device), dim=-1
    )
    shared = torch.randn((rows, hidden_size), dtype=torch.bfloat16, device=device) * 0.2
    residual = (
        torch.randn((rows, hidden_size), dtype=torch.bfloat16, device=device) * 0.2
    )
    norm_weight = (
        None
        if norm_dtype is None
        else torch.randn((hidden_size,), dtype=torch.bfloat16, device=device) * 0.5
        + 1.0
    )

    ref_out = torch.full(
        (rows, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
    )
    combine_norm.fused_moe_combine_residual_norm(
        expert_outputs,
        indices,
        weights,
        ref_out,
        shared_expert=shared,
        residual=residual,
        norm_weight=norm_weight,
        norm_dtype=norm_dtype,
        num_warps=8,
    )

    cfg = FusedMoeCombineNormConfig(num_warps=num_warps, use_pdl=True)
    p = combine_norm.plan(
        combine_norm.Caps(
            device=device,
            hidden_size=hidden_size,
            top_k=top_k,
            has_shared_expert=True,
            has_residual=True,
            norm_dtype=norm_dtype,
            norm_weight_dtype=torch.bfloat16,
            use_pdl=True,
        ),
        override=cfg,
    )
    out = torch.full(
        (rows, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        with session.prepare(
            (
                p.request(
                    name=f"cn_w{num_warps}",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            expert_outputs,
                            indices,
                            weights,
                            out,
                            shared_expert=shared,
                            residual=residual,
                            norm_weight=norm_weight,
                        )
                    ),
                ),
            )
        ):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    combine_norm.run(
                        p,
                        expert_outputs,
                        indices,
                        weights,
                        out,
                        shared_expert=shared,
                        residual=residual,
                        norm_weight=norm_weight,
                    )
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                # Reduction order across warps can differ by at most 1 BF16 ULP for RMSNorm,
                # and is bit-exact when norm_dtype is None.
                if norm_dtype is None:
                    assert torch.equal(out, ref_out)
                else:
                    torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=2e-2)
            finally:
                graph.reset()


def test_combine_norm_autotune_selects_and_replays_cuda(tmp_path) -> None:
    if not combine_norm.is_supported():
        pytest.skip("SM120/SM121 and CuTe DSL required")
    device = torch.device("cuda", 0)
    torch.manual_seed(5678)
    rows, hidden_size, top_k = 16, 4096, 8
    expert_outputs = (
        torch.randn((rows * top_k, hidden_size), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    indices = torch.randperm(rows * top_k, dtype=torch.int32, device=device).reshape(
        rows, top_k
    )
    weights = torch.softmax(
        torch.randn((rows, top_k), dtype=torch.float32, device=device), dim=-1
    )
    shared = torch.randn((rows, hidden_size), dtype=torch.bfloat16, device=device) * 0.2
    residual = (
        torch.randn((rows, hidden_size), dtype=torch.bfloat16, device=device) * 0.2
    )
    norm_weight = (
        torch.randn((hidden_size,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    )
    ref_out = torch.full(
        (rows, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
    )
    combine_norm.fused_moe_combine_residual_norm(
        expert_outputs,
        indices,
        weights,
        ref_out,
        shared_expert=shared,
        residual=residual,
        norm_weight=norm_weight,
        norm_dtype="fp32",
        num_warps=8,
    )
    out = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=device)

    # Omit explicit benchmark_call to verify Plan._benchmark_call works out of the box.
    p = combine_norm.plan(
        combine_norm.Caps(
            device=device,
            hidden_size=hidden_size,
            top_k=top_k,
            max_rows=rows,
            has_shared_expert=True,
            has_residual=True,
            norm_dtype="fp32",
            norm_weight_dtype=torch.bfloat16,
            use_pdl=True,
        )
    )
    with PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        cache_dir=str(tmp_path),
    ) as session:
        with session.prepare(
            (
                p.request(
                    name="cn_autotune",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            expert_outputs,
                            indices,
                            weights,
                            out,
                            shared_expert=shared,
                            residual=residual,
                            norm_weight=norm_weight,
                        )
                    ),
                ),
            )
        ):
            session.freeze()
            assert p.selection.source == "tuned"
            assert p.selection.config.num_warps in COMBINE_NORM_WARP_CHOICES
            gc.collect()
            assert len(prep._BENCHMARK_FIXTURES) == 0
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    combine_norm.run(
                        p,
                        expert_outputs,
                        indices,
                        weights,
                        out,
                        shared_expert=shared,
                        residual=residual,
                        norm_weight=norm_weight,
                    )
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=2e-2)
            finally:
                graph.reset()
