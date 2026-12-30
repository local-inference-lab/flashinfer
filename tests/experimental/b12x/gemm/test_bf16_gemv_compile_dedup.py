"""Compile-job deduplication and canonicalization contracts for BF16 projections."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm.bf16_gemv._preparation import (
    _canonical_prefill_max_rows,
    _compile_query_payload,
    plan,
)
from b12x.gemm.bf16_gemv._tuning import (
    _PREFILL_TK128_TILES,
    GemvConfig,
    GemvQuery,
    TUNING,
)
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall

from ..conftest import require_b12x

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "synthetic SM121")
_BUCKETS = (1, 2, 4, 8, 16, 32, 48, 64, 128, 256, 512, 2048)


def _unique_jobs(jobs):
    return list({pickle.dumps(job): job for job in jobs}.values())


def _query(**overrides) -> GemvQuery:
    base = dict(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=64,
        in_features=4096,
        out_features=4096,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=None,
        alpha=1.0,
        autotune_effort="default",
    )
    base.update(overrides)
    return GemvQuery(**base)


def test_canonical_prefill_max_rows_matches_select_tile_m():
    from b12x.gemm.bf16_gemv._prefill import _select_tile_m

    for out_features in (128, 4096, 8191, 8192, 32768, 151936):
        for rows in (1, 16, 32, 33, 40, 48, 49, 64, 256, 511, 512, 1024, 2048):
            canonical = _canonical_prefill_max_rows(rows, out_features)
            assert _select_tile_m(canonical, out_features) == _select_tile_m(
                rows, out_features
            )


def test_compile_query_payload_fuzz_passes_validation():
    """Every canonicalized compile query remains valid under GemvQuery and TUNING."""
    cases = [
        (_query(max_rows=m, in_features=4096, out_features=4096, alpha=a), cfg)
        for m in (1, 8, 33, 48, 64, 512, 2048)
        for a in (1.0, 0.25, -2.5)
        for cfg in (
            GemvConfig(backend="simt", rows_per_tile=8, block_threads=128),
            GemvConfig(backend="simt", rows_per_tile=4, block_threads=256),
            GemvConfig(backend="mma"),
            GemvConfig(backend="prefill", prefill_tile=None, prefill_evict_b=False),
            GemvConfig(
                backend="prefill",
                prefill_tile=_PREFILL_TK128_TILES[0],
                prefill_evict_b=True,
            ),
            GemvConfig(
                backend="prefill",
                prefill_tile=_PREFILL_TK128_TILES[2],
                prefill_evict_b=False,
            ),
        )
    ]
    cases.extend(
        [
            (
                _query(
                    max_rows=m,
                    weight_dtype="float32",
                    output_dtype="float32",
                    bias_dtype="float32",
                    alpha=a,
                ),
                GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=256),
            )
            for m in (1, 4, 32, 256)
            for a in (1.0, 0.5)
        ]
    )
    cases.extend(
        [
            (
                _query(
                    max_rows=m,
                    in_features=4096,
                    out_features=4096,
                    output_dtype=od,
                    bias_dtype=bd,
                    output_aligned=oa,
                    alpha=a,
                ),
                GemvConfig(backend="tc", split_k=sk),
            )
            for m in (1, 8, 16, 64)
            for od in ("bfloat16", "float32")
            for bd in (None, "bfloat16", "float32")
            for oa in (True, False)
            for a in (1.0, 0.75)
            for sk in (1, 2)
        ]
    )
    cases.append(
        (
            _query(
                max_rows=8,
                in_features=16,
                out_features=128,
                output_aligned=False,
            ),
            GemvConfig(backend="tc", split_k=1),
        )
    )
    cases.append(
        (
            _query(
                max_rows=32,
                source_contiguous=False,
                source_aligned=False,
                weight_contiguous=False,
                weight_aligned=False,
                output_contiguous=False,
                output_aligned=False,
            ),
            GemvConfig(backend="simt", rows_per_tile=8, block_threads=128),
        )
    )

    for q, cfg in cases:
        TUNING.validate_query(q, None)
        TUNING.validate_config(q, cfg, None)
        payload = _compile_query_payload(q, cfg)
        decoded = GemvQuery(**payload)
        TUNING.validate_query(decoded, None)
        TUNING.validate_config(decoded, cfg, None)
        assert decoded.autotune_effort == "default"
        assert (decoded.alpha != 1.0) == (q.alpha != 1.0)


@pytest.mark.parametrize(
    "config",
    [
        GemvConfig(backend="simt", rows_per_tile=8, block_threads=128),
        GemvConfig(backend="simt", rows_per_tile=4, block_threads=256),
        GemvConfig(backend="mma"),
        GemvConfig(
            backend="prefill",
            prefill_tile=_PREFILL_TK128_TILES[1],
            prefill_evict_b=True,
        ),
    ],
)
def test_row_invariant_backends_collapse_to_one_compile_job(config):
    device = SimpleNamespace(ordinal=0, identity=_SM121)
    jobs = _unique_jobs(
        job
        for rows in _BUCKETS
        for job in plan(_query(max_rows=rows))._compile_jobs(config, device)
    )
    assert len(jobs) == 1
    (job,) = jobs
    assert job.args[0]["max_rows"] == 1
    assert job.args[0]["autotune_effort"] == "default"


def test_mixed_vector_collapses_across_rows_and_alignment_and_alpha():
    device = SimpleNamespace(ordinal=0, identity=_SM121)
    cfg = GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=256)
    jobs = _unique_jobs(
        job
        for rows in _BUCKETS
        for aligned in (True, False)
        for job in plan(
            _query(
                max_rows=rows,
                weight_dtype="float32",
                source_aligned=aligned,
                output_aligned=aligned,
                alpha=0.25 if rows % 2 else 0.75,
            )
        )._compile_jobs(cfg, device)
    )
    assert len(jobs) == 1
    (job,) = jobs
    assert job.args[0]["max_rows"] == 1
    assert job.args[0]["alpha"] == 2.0


def test_default_tile_prefill_preserves_select_tile_m_buckets():
    device = SimpleNamespace(ordinal=0, identity=_SM121)
    cfg = GemvConfig(backend="prefill", prefill_tile=None, prefill_evict_b=True)
    # N < 8192 has 2 tile_m regimes: {1..511} -> 32 (rep 1), {>=512} -> 64 (rep 512).
    jobs_4096 = _unique_jobs(
        job
        for rows in _BUCKETS
        for job in plan(_query(max_rows=rows, out_features=4096))._compile_jobs(
            cfg, device
        )
    )
    assert len(jobs_4096) == 2
    assert {job.args[0]["max_rows"] for job in jobs_4096} == {1, 512}

    # N >= 8192 adds the 33..48 -> tile_m=48 regime (rep 48).
    jobs_wide = _unique_jobs(
        job
        for rows in (1, 16, 32, 33, 40, 48, 49, 64, 256, 512, 2048)
        for job in plan(_query(max_rows=rows, out_features=16384))._compile_jobs(
            cfg, device
        )
    )
    assert len(jobs_wide) == 3
    assert {job.args[0]["max_rows"] for job in jobs_wide} == {1, 48, 512}


def test_tc_backend_preserves_exact_max_rows():
    device = SimpleNamespace(ordinal=0, identity=_SM121)
    cfg = GemvConfig(backend="tc", split_k=1)
    rows_set = (1, 4, 8, 16, 64)
    jobs = _unique_jobs(
        job
        for rows in rows_set
        for job in plan(_query(max_rows=rows))._compile_jobs(cfg, device)
    )
    assert len(jobs) == len(rows_set)
    assert {job.args[0]["max_rows"] for job in jobs} == set(rows_set)


def test_multi_bucket_sm121_candidate_compile_job_reduction():
    """Across 12 buckets on 4096x4096, default-effort unique CompileJobs drop >5x."""
    device = SimpleNamespace(ordinal=0, identity=_SM121)
    all_jobs = []
    total_non_torch_candidates = 0
    for rows in _BUCKETS:
        q = _query(max_rows=rows, in_features=4096, out_features=4096)
        p = plan(q)
        for _, cfg in TUNING.choices(q, _SM121):
            if cfg.backend == "torch":
                continue
            total_non_torch_candidates += 1
            all_jobs.extend(p._compile_jobs(cfg, device))
    unique_jobs = _unique_jobs(all_jobs)
    assert total_non_torch_candidates >= 150
    assert len(unique_jobs) <= 35


def test_alpha_equivalence_and_distinction():
    device = SimpleNamespace(ordinal=0, identity=_SM121)
    cfg = GemvConfig(backend="simt", rows_per_tile=8, block_threads=128)
    j1 = plan(_query(alpha=1.0))._compile_jobs(cfg, device)
    j2 = plan(_query(alpha=0.25))._compile_jobs(cfg, device)
    j3 = plan(_query(alpha=0.75))._compile_jobs(cfg, device)
    assert j1 != j2
    assert j2 == j3


@pytest.mark.parametrize(
    "config",
    [
        GemvConfig(backend="simt", rows_per_tile=8, block_threads=128),
        GemvConfig(backend="mma"),
        GemvConfig(backend="prefill", prefill_tile=None, prefill_evict_b=False),
        GemvConfig(
            backend="prefill",
            prefill_tile=_PREFILL_TK128_TILES[0],
            prefill_evict_b=False,
        ),
    ],
)
def test_cuda_shared_launcher_parity_and_capacity_enforcement(config):
    device = require_b12x()
    k, n = 512, 512
    weight = torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.05
    x_full = torch.randn((64, k), device=device, dtype=torch.bfloat16) * 0.1

    plans = {
        rows: plan(
            _query(max_rows=rows, in_features=k, out_features=n),
            override=config,
        )
        for rows in (4, 16, 64)
    }
    requests = tuple(
        p.request(
            name=f"rows_{rows}",
            prepare_call=lambda st, r=rows: PreparedCall(
                run=lambda: st.run(x_full[:r], weight)
            ),
        )
        for rows, p in plans.items()
    )
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(requests)
        states = {rows: p.prepared.state for rows, p in plans.items()}
        assert states[4].launcher is states[16].launcher
        assert states[16].launcher is states[64].launcher
        # Each prepared state retains its own declared max_rows guard.
        with pytest.raises(ValueError, match="exceeds its declared geometry"):
            states[4].run(x_full[:5], weight)
        out_from_4 = states[4].run(x_full[:4], weight)
        out_from_64 = states[64].run(x_full[:4], weight)
        assert torch.equal(out_from_4, out_from_64)
        ref = (x_full[:4].float() @ weight.float().T).to(torch.bfloat16)
        torch.testing.assert_close(out_from_4, ref, rtol=2e-2, atol=2e-2)


def test_cuda_shared_launcher_preserves_distinct_runtime_alpha():
    device = require_b12x()
    k, n = 256, 256
    weight = torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.1
    x = torch.randn((8, k), device=device, dtype=torch.bfloat16) * 0.1
    cfg = GemvConfig(backend="simt", rows_per_tile=8, block_threads=128)
    p_half = plan(
        _query(max_rows=8, in_features=k, out_features=n, alpha=0.5), override=cfg
    )
    p_quarter = plan(
        _query(max_rows=32, in_features=k, out_features=n, alpha=0.25), override=cfg
    )
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                p_half.request(
                    name="half",
                    prepare_call=lambda st: PreparedCall(run=lambda: st.run(x, weight)),
                ),
                p_quarter.request(
                    name="quarter",
                    prepare_call=lambda st: PreparedCall(run=lambda: st.run(x, weight)),
                ),
            )
        )
        assert p_half.prepared.state.launcher is p_quarter.prepared.state.launcher
        out_half = p_half.prepared.state.run(x, weight)
        out_quarter = p_quarter.prepared.state.run(x, weight)
        torch.testing.assert_close(
            out_half.float(), out_quarter.float() * 2.0, rtol=2e-2, atol=2e-2
        )
