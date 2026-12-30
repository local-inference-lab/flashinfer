# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests verifying runtime-only tuning knobs deduplicate CompileJobs and @program_cache."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import pickle
from types import SimpleNamespace

import pytest
import torch

from b12x._lib import compiler
from b12x._lib.quant import csf_blocks_tuning
from b12x._lib.quant.csf_blocks import CsfBlockPayload, Nvfp4CompactBlockPlane
from b12x.attention import paged_decode
from b12x.attention.paged_decode import _preparation as pd_prep, _tuning as pd_tuning
from b12x.moe import fused_moe
from b12x.moe.fused_moe import (
    ExecutionCapacity,
    _preparation as moe_prep,
    _token_outer,
    _tuning as moe_tuning,
)
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
)

from ..conftest import require_b12x
from .test_moe_csf_undeclared_programs import _fake_prepared_experts

_SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000")


class _CpuCsfBlockPayload(CsfBlockPayload):
    def validate(self):
        return None


class _CpuCsfPlane(Nvfp4CompactBlockPlane):
    @property
    def fixed(self):
        return SimpleNamespace(device=torch.device("cuda", 0))


def _make_cpu_csf_plane(
    *, num_experts: int = 128, rows: int = 256, columns: int = 64
) -> _CpuCsfPlane:
    scales = _CpuCsfBlockPayload(
        storage=torch.empty(1, dtype=torch.uint8),
        rows=rows,
        columns=columns,
        num_experts=num_experts,
        quantization="nvfp4",
        native_codes=True,
        group_record_bytes=3,
        destination=0,
        sections=1,
    )
    return _CpuCsfPlane(
        scales=scales,
        layout=0,
        groups_per_task=8,
        shared_exceptions=False,
    )


def test_paged_decode_compile_jobs_and_materialize_dedup_runtime_knobs_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """paged_decode strips max_splits, max_batch, and sm_count from CompileJobs and materialize."""
    detected_48 = DetectedDevice(0, _SM121_48)
    detected_188 = DetectedDevice(0, _SM120_188)

    caps_b1 = paged_decode.Caps(
        device="cpu",
        num_q_heads=32,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=64,
        max_batch=1,
        max_q_per_req=1,
        kv_dtype=torch.float8_e4m3fn,
    )
    caps_b8 = replace(caps_b1, max_batch=8)

    monkeypatch.setattr(pd_prep, "get_active_sm_count", lambda _dev: 48)
    plan_b1_48 = paged_decode.plan(caps_b1)
    monkeypatch.setattr(pd_prep, "get_active_sm_count", lambda _dev: 188)
    plan_b8_188 = paged_decode.plan(caps_b8)

    base = pd_tuning.PagedDecodeConfig(
        split_kv=True,
        max_splits=2,
        head_splits=1,
        stage_rows=16,
        num_stages=16,
        min_tiles_per_split=4,
    )
    jobs_b1 = {
        pickle.dumps(
            plan_b1_48._compile_jobs(replace(base, max_splits=ms), detected_48)
        )
        for ms in (2, 4, 8, 16, 32)
    }
    jobs_b8 = {
        pickle.dumps(
            plan_b8_188._compile_jobs(replace(base, max_splits=ms), detected_188)
        )
        for ms in (2, 6, 12, 24)
    }
    assert len(jobs_b1) == 1
    assert jobs_b1 == jobs_b8

    # Compile-bound knobs must still produce distinct CompileJobs.
    distinct_jobs = {
        pickle.dumps(plan_b1_48._compile_jobs(cfg, detected_48))
        for cfg in (
            base,
            replace(base, split_kv=False, max_splits=1),
            replace(base, head_splits=2),
            replace(base, stage_rows=32, num_stages=8),
            replace(base, num_stages=8),
        )
    }
    assert len(distinct_jobs) == 5

    # materialize passes the exact canonicalized compile payload while keeping
    # the selected runtime max_splits on PreparedPagedDecode.config.
    seen_calls: list[tuple[dict[str, object], dict[str, object], int]] = []

    def fake_compile(query_payload, config_payload, ordinal):
        seen_calls.append((dict(query_payload), dict(config_payload), ordinal))
        return {}

    monkeypatch.setattr(pd_prep, "compile_paged_decode", fake_compile)
    monkeypatch.setattr(pd_prep, "load_programs", lambda _p: None)
    monkeypatch.setattr(pd_prep, "make_dummy_part", lambda *_a, **_k: None)
    monkeypatch.setattr(
        pd_prep,
        "allocate_constant",
        lambda shape, *, dtype, device: torch.empty(shape, dtype=dtype),
    )

    states = [
        plan_b1_48._materialize(
            SimpleNamespace(config=replace(base, max_splits=ms)),
            detected_48,
        )
        for ms in (4, 16)
    ]
    assert [s.config.max_splits for s in states] == [4, 16]
    assert len(seen_calls) == 2
    assert seen_calls[0] == seen_calls[1]
    assert seen_calls[0][0]["max_batch"] == 1
    assert seen_calls[0][0]["sm_count"] == 1
    assert seen_calls[0][1]["max_splits"] == 2
    (expected_job,) = plan_b1_48._compile_jobs(base, detected_48)
    assert seen_calls[0][0] == expected_job.args[0]
    assert seen_calls[0][1] == expected_job.args[1]


def test_fused_moe_compile_jobs_and_materialize_dedup_max_active_clusters_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """moe.fused_moe strips runtime max_active_clusters from CompileJobs and materialize."""
    experts, _ = _fake_prepared_experts(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=576,
        source_format="fp4_e8m0_k32",
        quant_mode="w4a8_mx",
        w13_layout="w31",
        bits=1,
        destination=3,
    )
    scale_plan = fused_moe.plan_scale_expansion(
        experts, routes=16 * 6, ids_dtype=torch.int32
    )
    plan = replace(
        fused_moe.plan_execution(
            experts=experts,
            capacity=ExecutionCapacity(
                max_tokens=16, top_k=6, input_format="bf16", skip_zero_scatter=True
            ),
            scale_expansion=scale_plan,
        ),
        _device=torch.device("cuda", 0),
    )
    detected = DetectedDevice(0, _SM121_48)
    base_cfg = replace(
        moe_tuning.TUNING.default_config(plan.query, _SM121_48),
        backend="dynamic",
        dynamic_tile_m=128,
        max_active_clusters=None,
    )
    # Force split-phase emission as well so both compile_fused_moe and
    # compile_fused_moe_split_phases are checked.
    monkeypatch.setattr(
        moe_prep, "_plan_uses_split_materialized_dynamic", lambda *_a, **_k: True
    )
    monkeypatch.setattr(
        moe_prep,
        "plan_tp_moe_scratch",
        lambda caps, prewarm_launches=False: SimpleNamespace(
            launch_plan=SimpleNamespace(
                implementation="dynamic",
                routed_rows=96,
                num_topk=6,
                w4a8_n64_repacked=False,
                dynamic_route_mode="grouped",
                dynamic_tile_m=128,
                decode_config=caps.decode_config,
            ),
            full_rotation=False,
        ),
    )
    monkeypatch.setattr(moe_prep, "_dynamic_route_plan_payloads", lambda *_a, **_k: ())

    jobs_by_mac = {
        mac: plan._compile_jobs(replace(base_cfg, max_active_clusters=mac), detected)
        for mac in (None, 16, 24, 32, 48)
    }
    unique_job_tuples = {pickle.dumps(v) for v in jobs_by_mac.values()}
    assert len(unique_job_tuples) == 1
    job_tuple = jobs_by_mac[None]
    moe_jobs = [j for j in job_tuple if j.factory.endswith(":compile_fused_moe")]
    split_jobs = [
        j for j in job_tuple if j.factory.endswith(":compile_fused_moe_split_phases")
    ]
    assert len(moe_jobs) == 1
    assert moe_jobs[0].args[1]["max_active_clusters"] is None
    assert len(split_jobs) == 1
    assert split_jobs[0].args[1]["max_active_clusters"] is None

    # Verify compile_config payload helper directly preserves all compile-bound
    # fields while zeroing only max_active_clusters.
    cfg_24 = replace(base_cfg, max_active_clusters=24)
    cfg_48 = replace(base_cfg, max_active_clusters=48)
    assert moe_prep._compile_config_payload(cfg_24) == moe_prep._compile_config_payload(
        cfg_48
    )
    assert moe_prep._compile_config_payload(cfg_24)["max_active_clusters"] is None
    assert moe_prep._compile_config_payload(cfg_24) != moe_prep._compile_config_payload(
        replace(cfg_24, dynamic_tile_m=64)
    )


def test_csf_expansion_compile_jobs_and_materialize_dedup_direct_routes_and_routes_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """csf_blocks_tuning strips direct_routes, routes, and ids_dtype from CompileJobs and materialize."""
    first = _make_cpu_csf_plane(num_experts=128)
    second = _make_cpu_csf_plane(num_experts=128)
    detected = DetectedDevice(0, _SM121_48)

    plan_r64_i32 = csf_blocks_tuning.plan_csf_block_expansion(
        first, second, routes=64, ids_dtype=torch.int32
    )
    plan_r128_i64 = csf_blocks_tuning.plan_csf_block_expansion(
        first, second, routes=128, ids_dtype=torch.int64
    )

    cfg_direct_off = csf_blocks_tuning.CsfExpansionConfig(
        groups_per_task=8,
        shared_exceptions=True,
        bitmap_routes=False,
        direct_routes=False,
    )
    cfg_direct_on = replace(cfg_direct_off, direct_routes=True)
    cfg_bitmap = replace(cfg_direct_off, bitmap_routes=True)

    job_r64_off = plan_r64_i32._compile_jobs(cfg_direct_off, detected)
    job_r64_on = plan_r64_i32._compile_jobs(cfg_direct_on, detected)
    job_r128_on = plan_r128_i64._compile_jobs(cfg_direct_on, detected)
    assert job_r64_off == job_r64_on == job_r128_on
    assert job_r64_on[0].args[1]["direct_routes"] is False
    assert job_r64_on[0].args[0]["routes"] == 1
    assert job_r64_on[0].args[0]["ids_dtype"] == "int32"

    # Compile-bound knobs must remain distinct.
    assert plan_r64_i32._compile_jobs(cfg_bitmap, detected) != job_r64_off
    assert (
        plan_r64_i32._compile_jobs(
            replace(cfg_direct_off, groups_per_task=16), detected
        )
        != job_r64_off
    )
    assert (
        plan_r64_i32._compile_jobs(
            replace(cfg_direct_off, shared_exceptions=False), detected
        )
        != job_r64_off
    )

    # materialize calls compile_expansion with canonical payload and preserves direct_routes.
    seen_calls: list[tuple[dict[str, object], dict[str, object], int]] = []

    def fake_compile_expansion(q_payload, c_payload, ordinal):
        seen_calls.append((dict(q_payload), dict(c_payload), ordinal))
        return ((), (), (), (), ())

    monkeypatch.setattr(csf_blocks_tuning, "compile_expansion", fake_compile_expansion)
    monkeypatch.setattr(csf_blocks_tuning, "load_programs", lambda _p: None)

    st_off = plan_r64_i32._materialize(
        SimpleNamespace(config=cfg_direct_off),
        detected,
    )
    st_on = plan_r64_i32._materialize(
        SimpleNamespace(config=cfg_direct_on),
        detected,
    )
    assert st_off.direct_routes is False
    assert st_on.direct_routes is True
    assert seen_calls[0] == seen_calls[1]
    assert seen_calls[0][1]["direct_routes"] is False


def test_token_outer_compile_jobs_and_materialize_dedup_fuse_tasks_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """moe._token_outer strips runtime fuse_tasks from CompileJobs and materialize."""
    cfg_off = _token_outer.Config(
        block_m=32,
        block_n=64,
        block_k=128,
        warps=4,
        fuse_routing=False,
        fuse_tasks=False,
    )
    cfg_on = replace(cfg_off, fuse_tasks=True)
    assert _token_outer._compile_config_payload(
        cfg_off
    ) == _token_outer._compile_config_payload(cfg_on)
    assert _token_outer._compile_config_payload(cfg_on)["fuse_tasks"] is False
    assert _token_outer._compile_config_payload(
        cfg_off
    ) != _token_outer._compile_config_payload(replace(cfg_off, block_n=128))
    assert _token_outer._compile_config_payload(
        cfg_off
    ) != _token_outer._compile_config_payload(replace(cfg_off, fuse_routing=True))


@torch.inference_mode()
def test_paged_decode_preparation_session_dedup_and_cuda_graph_gpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """On GPU, PreparationSession compiles paged_decode once across max_splits and batch buckets."""
    device = require_b12x()
    cache_dir = tmp_path / "compile_cache"
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    compiler.clear_compile_cache()
    orig_compile = pd_prep.compile_paged_decode._function
    compile_calls: list[tuple[dict[str, object], dict[str, object]]] = []

    def counting_compile(query_payload, config_payload, ordinal):
        compile_calls.append((dict(query_payload), dict(config_payload)))
        return orig_compile(query_payload, config_payload, ordinal)

    monkeypatch.setattr(pd_prep.compile_paged_decode, "_function", counting_compile)
    pd_prep.compile_paged_decode.cache_clear()
    try:
        caps_b1 = paged_decode.Caps(
            device=device,
            num_q_heads=32,
            num_kv_heads=4,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=64,
            max_batch=1,
            max_q_per_req=1,
            kv_dtype=torch.float8_e4m3fn,
        )
        caps_b4 = replace(caps_b1, max_batch=4)
        decl_b1 = paged_decode.plan(caps_b1)
        decl_b4 = paged_decode.plan(caps_b4)

        def make_calls(decl, batch: int):
            q = torch.randn((batch, 32, 128), dtype=torch.bfloat16, device=device) * 0.2
            k_cache = (
                torch.randn(
                    (batch * 4, 64, 4, 128), dtype=torch.bfloat16, device=device
                )
                * 0.2
            ).to(torch.float8_e4m3fn)
            v_cache = (
                torch.randn(
                    (batch * 4, 64, 4, 128), dtype=torch.bfloat16, device=device
                )
                * 0.2
            ).to(torch.float8_e4m3fn)
            page_table = torch.arange(batch * 4, dtype=torch.int32, device=device).view(
                batch, 4
            )
            seqlens = torch.full((batch,), 256, dtype=torch.int32, device=device)
            cu_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
            k_descale = torch.ones((1,), dtype=torch.float32, device=device)
            v_descale = torch.ones((1,), dtype=torch.float32, device=device)
            out = torch.empty((batch, 32, 128), dtype=torch.bfloat16, device=device)

            def make_call(st, *, keep_owners: bool):
                specs = pd_prep.scratch_specs(decl.query, st.config, device)
                scratch = [
                    torch.empty(s.shape, dtype=s.dtype, device=device) for s in specs
                ]
                rt = st.bind(
                    plan=decl,
                    scratch=scratch,
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    page_table=page_table,
                    cache_seqlens=seqlens,
                    cu_seqlens_q=cu_q,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    output=out,
                )
                return PreparedCall(
                    run=lambda: st.run(rt),
                    output=out,
                    produce=lambda: None,
                    owners=(scratch, rt) if keep_owners else (),
                )

            return (
                lambda st: make_call(st, keep_owners=False),
                lambda st: make_call(st, keep_owners=True),
                out,
            )

        prep_b1, bench_b1, out_b1 = make_calls(decl_b1, 1)
        prep_b4, bench_b4, out_b4 = make_calls(decl_b4, 4)

        with PreparationSession(
            device=device,
            autotune=True,
            compile_workers=0,
            cache_dir=tmp_path / "prep_cache",
            rounds=2,
        ) as session:
            result = session.prepare(
                (
                    decl_b1.request(
                        name="pd_b1",
                        prepare_call=prep_b1,
                        benchmark_call=bench_b1,
                        retain_benchmark_call=True,
                    ),
                    decl_b4.request(
                        name="pd_b4",
                        prepare_call=prep_b4,
                        benchmark_call=bench_b4,
                        retain_benchmark_call=True,
                    ),
                )
            )
            try:
                # Every compile_paged_decode call must carry canonicalized runtime fields.
                assert compile_calls
                for q_pay, c_pay in compile_calls:
                    assert q_pay["max_batch"] == 1
                    assert q_pay["sm_count"] == 1
                    assert c_pay["max_splits"] == (2 if c_pay["split_kv"] else 1)

                # Distinct (split_kv, head_splits, stage_rows, num_stages) compile keys
                # must equal the deduplicated CompileJob count across both batch buckets
                # (pd_b1 has 14 candidates and pd_b4 has 13, sharing 8 compile keys).
                unique_keys = {
                    (
                        c["split_kv"],
                        c["head_splits"],
                        c["stage_rows"],
                        c["num_stages"],
                    )
                    for _, c in compile_calls
                }
                from b12x._lib.program_cache import PreparationProgramCache
                from b12x.preparation.device import detect_device

                detected = detect_device(device)
                raw_jobs = 0
                unique_jobs = set()
                for decl in (decl_b1, decl_b4):
                    for _, cfg in decl.contract.choices(decl.query, detected.identity):
                        jobs = decl._compile_jobs(cfg, detected)
                        raw_jobs += len(jobs)
                        for job in jobs:
                            unique_jobs.add(pickle.dumps(job))
                assert raw_jobs > len(unique_jobs)
                assert len(unique_jobs) == len(unique_keys)

                # Within one PreparationProgramCache scope, materializing every candidate
                # across both batch buckets hits compile_paged_decode._function once per
                # unique compile key (zero runtime-knob cache misses).
                compile_calls.clear()
                prog_cache = PreparationProgramCache()
                with prog_cache.activate():
                    for decl in (decl_b1, decl_b4):
                        q_pay = pd_prep._compile_query_payload(decl.query)
                        for _, cfg in decl.contract.choices(
                            decl.query, detected.identity
                        ):
                            pd_prep.compile_paged_decode(
                                q_pay,
                                pd_prep._compile_config_payload(cfg),
                                detected.ordinal,
                            )
                assert len(compile_calls) == len(unique_keys)

                # Verify CUDAGraph capture & replay parity for both batch buckets.
                for req_name, out_buf in (("pd_b1", out_b1), ("pd_b4", out_b4)):
                    bench = result.benchmark_calls[req_name]
                    out_buf.fill_(float("nan"))
                    bench.invoke()
                    ref_t = out_buf.clone()
                    torch.cuda.synchronize(device)
                    out_buf.fill_(float("nan"))
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        bench.invoke()
                    g.replay()
                    torch.cuda.synchronize(device)
                    assert torch.isfinite(out_buf.float()).all()
                    torch.testing.assert_close(
                        out_buf.float(), ref_t.float(), atol=1e-2, rtol=1e-2
                    )
            finally:
                result.close()
    finally:
        pd_prep.compile_paged_decode.cache_clear()
        compiler.clear_compile_cache()
