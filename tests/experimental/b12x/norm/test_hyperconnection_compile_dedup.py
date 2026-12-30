"""Compile-job deduplication and canonicalization contracts for HyperConnection."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import pytest
import torch

from b12x.norm import hyperconnection as hc
from b12x.norm.hyperconnection import _impl, _preparation, _tuning
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

from ..conftest import require_b12x

_BUCKETS = (1, 2, 4, 8, 16, 32, 48, 63, 64, 128, 256, 2048)


def _unique_jobs(jobs):
    return list({pickle.dumps(job): job for job in jobs}.values())


def _query(operation: str, **overrides) -> _tuning.HyperConnectionQuery:
    base = dict(
        dtype="bfloat16",
        max_tokens=64,
        hidden_size=2560,
        streams=4,
        lowrank=320,
        operation=operation,
        output_mode="functional"
        if operation in ("combine", "combine_norm")
        else "provided",
        autotune_effort="default",
    )
    base.update(overrides)
    return _tuning.HyperConnectionQuery(**base)


def test_program_query_payload_fuzz_passes_validation():
    """Canonicalized program payloads remain valid across all 12 operations."""
    queries = [
        _query("grouped_rmsnorm", max_tokens=m, eps=eps, lowrank=lr, zero_centered=zc)
        for m in (1, 32, 2048)
        for eps in (1e-6, 1e-5, 1e-4)
        for lr in (64, 320)
        for zc in (False, True)
    ]
    queries.extend(
        [
            _query(
                "grouped_rmsnorm",
                max_tokens=m,
                streams=1,
                indexed_rows=idx,
                index_dtype=idtype,
                eps=1e-5,
            )
            for m in (1, 64, 512)
            for idx in (0, 8, 128)
            for idtype in ("int32", "int64")
        ]
    )
    queries.extend(
        [
            _query(
                "combine_norm",
                max_tokens=m,
                hidden_size=h,
                streams=s,
                output_mode=om,
                eps=eps,
                lowrank=lr,
            )
            for m in (1, 63, 64, 256)
            for h in (2560, 2559)
            for s in (1, 4)
            for om in ("provided", "functional")
            for eps in (1e-6, 1e-5)
            for lr in (32, 320)
        ]
    )
    queries.extend(
        [
            _query("combine", max_tokens=m, output_mode=om, lowrank=lr)
            for m in (1, 64, 1024)
            for om in ("provided", "functional")
            for lr in (32, 320)
        ]
    )
    queries.extend(
        [
            _query("gate_mean", max_tokens=m, lowrank=lr)
            for m in (1, 64, 1024)
            for lr in (32, 320)
        ]
    )
    queries.extend(
        [
            _query("scaled_silu", max_tokens=m, lowrank=lr)
            for m in (1, 64, 1024)
            for lr in (64, 320)
        ]
    )
    queries.extend(
        [
            _query(op, max_tokens=m, token_mask=tm, eps=eps)
            for op in ("engram_mix", "engram_mix_blocks4")
            for m in (1, 64, 512)
            for tm in (False, True)
            for eps in (1e-6, 1e-5)
        ]
    )
    queries.extend(
        [
            _query("swiglu", max_tokens=m, limit=lim, round_silu=rs)
            for m in (1, 64, 512)
            for lim in (float("inf"), 7.0)
            for rs in (False, True)
        ]
    )
    queries.extend(
        [
            _query(op, max_tokens=m)
            for op in ("relu2", "add", "sigmoid")
            for m in (1, 64, 512)
        ]
    )
    queries.append(_query("head_gate", max_tokens=256, streams=8, gate_stride=16))

    for q in queries:
        _tuning.TUNING.validate_query(q, None)
        cfg = _tuning.TUNING.default_config(q, None)
        _tuning.TUNING.validate_config(q, cfg, None)
        payload = _preparation._program_query_payload(_tuning.TUNING.encode_query(q))
        assert "autotune_effort" not in payload
        decoded = _preparation._decode_query(payload)
        _tuning.TUNING.validate_query(decoded, None)
        _tuning.TUNING.validate_config(decoded, cfg, None)


@pytest.mark.parametrize(
    "operation,invocation",
    [
        ("grouped_rmsnorm", {"zero_centered": False}),
        ("grouped_rmsnorm", {"zero_centered": True}),
        ("gate_mean", {}),
        ("scaled_silu", {}),
        ("combine", {}),
        ("engram_mix", {"token_mask": False}),
        ("engram_mix_blocks4", {"token_mask": True}),
        ("swiglu", {}),
        ("relu2", {}),
        ("add", {}),
        ("sigmoid", {}),
        ("head_gate", {"gate_stride": 4}),
    ],
)
def test_eleven_operations_collapse_across_max_tokens_buckets(operation, invocation):
    device = SimpleNamespace(ordinal=0)
    raw_jobs = []
    for rows in _BUCKETS:
        caps = hc.Caps(
            device="cpu", max_tokens=rows, hidden_size=2560, streams=4, lowrank=320
        )
        p = hc.plan(
            caps,
            invocation=FrozenMapping({"operation": operation, **invocation}),
        )
        cfg = _tuning.TUNING.default_config(p.query, None)
        raw_jobs.extend(p._compile_jobs(cfg, device))
    jobs = _unique_jobs(raw_jobs)
    assert len(jobs) == 1
    (job,) = jobs
    assert job.args[0]["max_tokens"] == 1


def test_combine_norm_preserves_fused4_threshold_and_collapses_within_regime():
    device = SimpleNamespace(ordinal=0)
    # Packed 4-stream combine_norm splits into exactly 2 regimes: <64 (rep 1) and >=64 (rep 64).
    raw_packed4 = []
    for rows in _BUCKETS:
        caps = hc.Caps(device="cpu", max_tokens=rows, hidden_size=2560, streams=4)
        p = hc.plan(caps, invocation=FrozenMapping({"operation": "combine_norm"}))
        cfg = _tuning.TUNING.default_config(p.query, None)
        raw_packed4.extend(p._compile_jobs(cfg, device))
    jobs_packed4 = _unique_jobs(raw_packed4)
    assert len(jobs_packed4) == 2
    assert {job.args[0]["max_tokens"] for job in jobs_packed4} == {1, 64}

    # Non-packed or non-4-stream combine_norm never uses fused4 -> single rep 1.
    for hidden, streams in ((2559, 4), (2560, 2), (2560, 1)):
        raw = []
        for rows in _BUCKETS:
            caps = hc.Caps(
                device="cpu", max_tokens=rows, hidden_size=hidden, streams=streams
            )
            p = hc.plan(caps, invocation=FrozenMapping({"operation": "combine_norm"}))
            cfg = _tuning.TUNING.default_config(p.query, None)
            raw.extend(p._compile_jobs(cfg, device))
        jobs = _unique_jobs(raw)
        assert len(jobs) == 1
        assert {job.args[0]["max_tokens"] for job in jobs} == {1}


def test_eps_output_mode_lowrank_and_indexed_rows_canonicalization():
    # eps and output_mode collapse; lowrank collapses for non-scaled_silu and is kept for scaled_silu.
    p_a = _preparation._program_query_payload(
        _tuning.TUNING.encode_query(
            _query(
                "combine_norm",
                max_tokens=16,
                eps=1e-6,
                output_mode="provided",
                lowrank=64,
            )
        )
    )
    p_b = _preparation._program_query_payload(
        _tuning.TUNING.encode_query(
            _query(
                "combine_norm",
                max_tokens=32,
                eps=1e-5,
                output_mode="functional",
                lowrank=320,
            )
        )
    )
    assert p_a == p_b

    silu_a = _preparation._program_query_payload(
        _tuning.TUNING.encode_query(_query("scaled_silu", max_tokens=8, lowrank=64))
    )
    silu_b = _preparation._program_query_payload(
        _tuning.TUNING.encode_query(_query("scaled_silu", max_tokens=64, lowrank=320))
    )
    assert silu_a != silu_b
    assert silu_a["lowrank"] == 64 and silu_b["lowrank"] == 320

    idx_zero_a = _preparation._program_query_payload(
        _tuning.TUNING.encode_query(
            _query("grouped_rmsnorm", streams=1, indexed_rows=0, index_dtype="int32")
        )
    )
    idx_zero_b = _preparation._program_query_payload(
        _tuning.TUNING.encode_query(
            _query("grouped_rmsnorm", streams=1, indexed_rows=0, index_dtype="int64")
        )
    )
    assert idx_zero_a == idx_zero_b

    idx_pos_a = _preparation._program_query_payload(
        _tuning.TUNING.encode_query(
            _query("grouped_rmsnorm", streams=1, indexed_rows=8, index_dtype="int32")
        )
    )
    idx_pos_b = _preparation._program_query_payload(
        _tuning.TUNING.encode_query(
            _query("grouped_rmsnorm", streams=1, indexed_rows=128, index_dtype="int32")
        )
    )
    idx_pos_i64 = _preparation._program_query_payload(
        _tuning.TUNING.encode_query(
            _query("grouped_rmsnorm", streams=1, indexed_rows=128, index_dtype="int64")
        )
    )
    assert idx_pos_a == idx_pos_b
    assert idx_pos_a != idx_zero_a
    assert idx_pos_a != idx_pos_i64


def test_six_op_twelve_bucket_compile_job_reduction():
    """6-op HyperConnection slice across 12 buckets drops from >200 to <=25 CompileJobs."""
    device = SimpleNamespace(ordinal=0)
    ops = (
        ("grouped_rmsnorm", {"zero_centered": False}),
        ("grouped_rmsnorm", {"zero_centered": True}),
        ("gate_mean", {}),
        ("combine", {}),
        ("combine_norm", {}),
        ("scaled_silu", {}),
    )
    all_jobs = []
    total_candidates = 0
    for rows in _BUCKETS:
        caps = hc.Caps(
            device="cpu", max_tokens=rows, hidden_size=2560, streams=4, lowrank=320
        )
        for op, extra in ops:
            p = hc.plan(caps, invocation=FrozenMapping({"operation": op, **extra}))
            for _, cfg in _tuning.TUNING.choices(p.query, None):
                total_candidates += 1
                all_jobs.extend(p._compile_jobs(cfg, device))
    unique_jobs = _unique_jobs(all_jobs)
    assert total_candidates >= 240
    assert len(unique_jobs) <= 25


def test_cuda_shared_program_parity_and_runtime_eps_preservation():
    device = require_b12x()
    hidden, streams = 2048, 4
    width = streams * hidden
    state = torch.randn((64, width), device=device, dtype=torch.bfloat16)
    weight = torch.randn((width,), device=device, dtype=torch.bfloat16) * 0.1
    block_out = torch.randn((64, hidden), device=device, dtype=torch.bfloat16)
    logits = torch.randn((64, streams), device=device, dtype=torch.bfloat16)
    gate_logits = torch.randn((64, width), device=device, dtype=torch.bfloat16)

    plans = {
        ("norm_cute", 4, 1e-6): hc.plan(
            hc.Caps(device=device, max_tokens=4, hidden_size=hidden, streams=streams),
            invocation=FrozenMapping(
                {"operation": "grouped_rmsnorm", "zero_centered": False, "eps": 1e-6}
            ),
        ),
        ("norm_cute", 64, 1e-1): hc.plan(
            hc.Caps(device=device, max_tokens=64, hidden_size=hidden, streams=streams),
            invocation=FrozenMapping(
                {"operation": "grouped_rmsnorm", "zero_centered": False, "eps": 1e-1}
            ),
        ),
        ("norm_triton", 4, 1e-6): hc.plan(
            hc.Caps(device=device, max_tokens=4, hidden_size=hidden, streams=streams),
            invocation=FrozenMapping(
                {"operation": "grouped_rmsnorm", "zero_centered": True, "eps": 1e-6}
            ),
        ),
        ("norm_triton", 64, 1e-1): hc.plan(
            hc.Caps(device=device, max_tokens=64, hidden_size=hidden, streams=streams),
            invocation=FrozenMapping(
                {"operation": "grouped_rmsnorm", "zero_centered": True, "eps": 1e-1}
            ),
        ),
        ("gate_mean", 4, 1e-6): hc.plan(
            hc.Caps(device=device, max_tokens=4, hidden_size=hidden, streams=streams),
            invocation=FrozenMapping({"operation": "gate_mean"}),
        ),
        ("gate_mean", 64, 1e-6): hc.plan(
            hc.Caps(device=device, max_tokens=64, hidden_size=hidden, streams=streams),
            invocation=FrozenMapping({"operation": "gate_mean"}),
        ),
        ("combine_norm", 4, 1e-6): hc.plan(
            hc.Caps(device=device, max_tokens=4, hidden_size=hidden, streams=streams),
            invocation=FrozenMapping({"operation": "combine_norm", "eps": 1e-6}),
        ),
        ("combine_norm", 63, 1e-6): hc.plan(
            hc.Caps(device=device, max_tokens=63, hidden_size=hidden, streams=streams),
            invocation=FrozenMapping({"operation": "combine_norm", "eps": 1e-6}),
        ),
        ("combine_norm", 64, 1e-6): hc.plan(
            hc.Caps(device=device, max_tokens=64, hidden_size=hidden, streams=streams),
            invocation=FrozenMapping({"operation": "combine_norm", "eps": 1e-6}),
        ),
    }

    def _make_req(key, p):
        kind, rows, eps = key
        if kind in ("norm_cute", "norm_triton"):
            out = torch.empty((rows, width), device=device, dtype=torch.bfloat16)
            return p.request(
                name=f"{kind}_{rows}_{eps}",
                prepare_call=lambda st,
                r=rows,
                o=out,
                e=eps,
                zc=(kind == "norm_triton"): PreparedCall(
                    run=lambda: _impl.run_grouped_rmsnorm_impl(
                        state[:r], weight, eps=e, plan=st, out=o, zero_centered=zc
                    )
                ),
            )
        if kind == "gate_mean":
            out = torch.empty((rows, hidden), device=device, dtype=torch.bfloat16)
            return p.request(
                name=f"{kind}_{rows}",
                prepare_call=lambda st, r=rows, o=out: PreparedCall(
                    run=lambda: _impl.run_gate_mean_impl(
                        state[:r], gate_logits[:r], plan=st, out=o
                    )
                ),
            )
        return p.request(
            name=f"{kind}_{rows}",
            prepare_call=lambda st, r=rows, e=eps: PreparedCall(
                run=lambda: _impl.run_combine_norm_impl(
                    state[:r], block_out[:r], logits[:r], weight, eps=e, plan=st
                )
            ),
        )

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(tuple(_make_req(k, p) for k, p in plans.items()))

        # Shared compiled program across buckets and distinct eps values.
        assert (
            plans[("norm_cute", 4, 1e-6)].prepared.programs
            == plans[("norm_cute", 64, 1e-1)].prepared.programs
        )
        assert (
            plans[("norm_triton", 4, 1e-6)].prepared.programs
            == plans[("norm_triton", 64, 1e-1)].prepared.programs
        )
        assert (
            plans[("gate_mean", 4, 1e-6)].prepared.programs
            == plans[("gate_mean", 64, 1e-6)].prepared.programs
        )
        # combine_norm shares <64 and switches to fused4 at >=64.
        assert (
            plans[("combine_norm", 4, 1e-6)].prepared.programs
            == plans[("combine_norm", 63, 1e-6)].prepared.programs
        )
        assert (
            plans[("combine_norm", 63, 1e-6)].prepared.programs
            != plans[("combine_norm", 64, 1e-6)].prepared.programs
        )

        # Runtime eps must still use each plan's original eps despite shared program!
        for kind, zc in (("norm_cute", False), ("norm_triton", True)):
            out_small_eps = torch.empty((4, width), device=device, dtype=torch.bfloat16)
            out_large_eps = torch.empty((4, width), device=device, dtype=torch.bfloat16)
            _impl.run_grouped_rmsnorm_impl(
                state[:4],
                weight,
                eps=1e-6,
                plan=plans[(kind, 4, 1e-6)].prepared.state,
                out=out_small_eps,
                zero_centered=zc,
            )
            _impl.run_grouped_rmsnorm_impl(
                state[:4],
                weight,
                eps=1e-1,
                plan=plans[(kind, 64, 1e-1)].prepared.state,
                out=out_large_eps,
                zero_centered=zc,
            )
            assert not torch.equal(out_small_eps, out_large_eps)
            # Capacity check still enforces original max_tokens=4.
            out_5 = torch.empty((5, width), device=device, dtype=torch.bfloat16)
            with pytest.raises(ValueError):
                _impl.run_grouped_rmsnorm_impl(
                    state[:5],
                    weight,
                    eps=1e-6,
                    plan=plans[(kind, 4, 1e-6)].prepared.state,
                    out=out_5,
                    zero_centered=zc,
                )

        # Bit-exact parity across shared gate_mean buckets.
        gm_a = torch.empty((4, hidden), device=device, dtype=torch.bfloat16)
        gm_b = torch.empty((4, hidden), device=device, dtype=torch.bfloat16)
        _impl.run_gate_mean_impl(
            state[:4],
            gate_logits[:4],
            plan=plans[("gate_mean", 4, 1e-6)].prepared.state,
            out=gm_a,
        )
        _impl.run_gate_mean_impl(
            state[:4],
            gate_logits[:4],
            plan=plans[("gate_mean", 64, 1e-6)].prepared.state,
            out=gm_b,
        )
        assert torch.equal(gm_a, gm_b)
