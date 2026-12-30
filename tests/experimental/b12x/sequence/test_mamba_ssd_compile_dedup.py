"""CPU contract, worker program-key dedup, and SM12x CUDA parity tests for Mamba SSD."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import DetectedDevice, DeviceIdentity, FrozenMapping
from b12x.sequence import mamba_ssd
from b12x.sequence.mamba_ssd import _preparation as mamba_prep
from b12x.sequence.mamba_ssd._tuning import (
    CHUNK_TOKENS,
    MambaConfig,
    MambaQuery,
    TUNING,
    canonical_compile_payload,
    required_workspace_bytes,
)


def _query(
    *,
    heads: int = 16,
    groups: int = 4,
    head_dim: int = 64,
    dstate: int = 128,
    max_tokens: int = 16,
    max_seqs: int = 4,
    max_slots: int = 16,
    x_pad: int = 0,
    b_pad: int = 0,
    c_pad: int = 0,
    dt_pad: int = 0,
    state_pad: int = 0,
    state_dtype: str = "bfloat16",
    dt_dtype: str = "float32",
    d_dtype: str = "float32",
    bias_dtype: str = "float32",
    index_dtype: str = "int32",
    dt_softplus: bool = True,
) -> MambaQuery:
    return MambaQuery(
        heads=heads,
        groups=groups,
        head_dim=head_dim,
        dstate=dstate,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_slots=max_slots,
        x_stride=heads * head_dim + x_pad,
        b_stride=groups * dstate + b_pad,
        c_stride=groups * dstate + c_pad,
        dt_stride=heads + dt_pad,
        state_stride=heads * head_dim * dstate + state_pad,
        state_dtype=state_dtype,
        dt_dtype=dt_dtype,
        d_dtype=d_dtype,
        bias_dtype=bias_dtype,
        index_dtype=index_dtype,
        dt_softplus=dt_softplus,
        autotune_effort="default",
    )


def test_compile_jobs_deduplicate_across_runtime_capacities_and_strides() -> None:
    device = torch.device("cuda", 0)
    detected = SimpleNamespace(ordinal=0)

    # Scan regime (max_tokens < 128): every capacity, slot count, and padded stride
    # maps to one identical CompileJob.
    scan_cfg = MambaConfig(4, 1, 16)
    scan_queries = [
        _query(max_tokens=1, max_seqs=1, max_slots=8),
        _query(max_tokens=4, max_seqs=4, max_slots=64),
        _query(max_tokens=16, max_seqs=8, max_slots=2048, x_pad=128, dt_pad=16),
        _query(
            max_tokens=64,
            max_seqs=16,
            max_slots=32768,
            b_pad=64,
            c_pad=128,
            state_pad=256,
        ),
        _query(max_tokens=127, max_seqs=32, max_slots=65536),
    ]
    scan_jobs = {
        mamba_ssd.plan(q, device=device)._compile_jobs(scan_cfg, detected)
        for q in scan_queries
    }
    assert len(scan_jobs) == 1

    # Chunked regime (max_tokens >= 128): every capacity, slot count, and padded stride
    # maps to one identical CompileJob for a fixed tuning config.
    chunked_cfg = MambaConfig(16, 8, 128)
    chunked_queries = [
        _query(max_tokens=128, max_seqs=1, max_slots=8),
        _query(max_tokens=256, max_seqs=4, max_slots=64, x_pad=256),
        _query(max_tokens=1024, max_seqs=8, max_slots=4096, b_pad=64, state_pad=512),
        _query(max_tokens=4096, max_seqs=16, max_slots=32768, c_pad=64, dt_pad=32),
        _query(max_tokens=8192, max_seqs=32, max_slots=65536),
    ]
    chunked_jobs = {
        mamba_ssd.plan(q, device=device)._compile_jobs(chunked_cfg, detected)
        for q in chunked_queries
    }
    assert len(chunked_jobs) == 1

    # Scan and chunked remain distinct, and static geometry/dtype changes remain distinct.
    assert scan_jobs != chunked_jobs
    alt_dtype_job = mamba_ssd.plan(
        _query(max_tokens=16, state_dtype="float32"), device=device
    )._compile_jobs(scan_cfg, detected)
    assert alt_dtype_job not in scan_jobs
    alt_softplus_job = mamba_ssd.plan(
        _query(max_tokens=16, dt_softplus=False), device=device
    )._compile_jobs(scan_cfg, detected)
    assert alt_softplus_job not in scan_jobs
    alt_heads_job = mamba_ssd.plan(
        _query(max_tokens=16, heads=32), device=device
    )._compile_jobs(scan_cfg, detected)
    assert alt_heads_job not in scan_jobs


def test_materialize_preserves_live_query_and_workspace_on_shared_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two plans differing in capacities/strides share one compiled program while
    each materialized _State enforces its own live query and required_workspace.
    """
    from contextlib import contextmanager

    @contextmanager
    def _fake_device(_ordinal):
        yield

    compile_calls: list[tuple] = []
    fake_prog = SimpleNamespace(raw=("cubin",))

    def fake_compile_chunked(geometry, config_payload, ordinal):
        compile_calls.append((geometry, config_payload, ordinal))
        return fake_prog

    import b12x.sequence.mamba_ssd._chunked as chunked_mod
    from b12x._lib.program_cache import PreparationProgramCache

    monkeypatch.setattr(mamba_prep.torch.cuda, "device", _fake_device)
    monkeypatch.setattr(mamba_prep, "load_programs", lambda _state: None)
    monkeypatch.setattr(mamba_prep, "sm120_consumer_pdl_enabled", lambda *a, **k: False)
    monkeypatch.setattr(chunked_mod, "compile_chunked", fake_compile_chunked)

    q1 = _query(max_tokens=128, max_seqs=2, max_slots=16)
    q2 = _query(max_tokens=2048, max_seqs=16, max_slots=4096, x_pad=128, state_pad=256)
    cfg = MambaConfig(16, 8, 64)
    sel = SimpleNamespace(config=cfg)
    detected = DetectedDevice(0, DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"))

    with PreparationProgramCache().activate():
        st1 = mamba_ssd.plan(q1, device="cuda:0")._materialize(sel, detected)
        st2 = mamba_ssd.plan(q2, device="cuda:0")._materialize(sel, detected)

    # compile_chunked ran exactly ONCE (second materialize hit compile_pipeline cache).
    assert len(compile_calls) == 1
    assert st1.program is st2.program is fake_prog
    # Each materialized _State keeps its own live query and live required_workspace.
    assert st1.query == q1
    assert st2.query == q2
    assert st1.required_workspace == required_workspace_bytes(
        q1.heads, q1.groups, q1.head_dim, q1.dstate, q1.max_tokens, q1.max_seqs
    )
    assert st2.required_workspace == required_workspace_bytes(
        q2.heads, q2.groups, q2.head_dim, q2.dstate, q2.max_tokens, q2.max_seqs
    )
    assert st2.required_workspace > st1.required_workspace
    assert (
        canonical_compile_payload(TUNING.encode_query(q1))["max_tokens"] == CHUNK_TOKENS
    )


_WORKER_CHILD = """
import json, multiprocessing, sys
from types import SimpleNamespace
from b12x._lib import compile_pool
compile_pool._initialize_worker(
    0, (12, 1), "48d28d14-08f3-f3d1-cb99-20c3fa5eca41", "NVIDIA GB10",
    48, 101376, 101376, multiprocessing.get_context("spawn").Array("q", (0, 0)),
)
import torch
from b12x._lib.compile_pool import describe_compilation
from b12x.preparation import FrozenMapping
from b12x.sequence import mamba_ssd
from b12x.sequence.mamba_ssd._tuning import MambaQuery

results = []
for query_dict, config_dict in json.load(sys.stdin):
    q = MambaQuery(**query_dict)
    plan = mamba_ssd.plan(q, device=torch.device("cuda", 0))
    cfg = plan.contract.decode_config(FrozenMapping(config_dict))
    programs = set()
    for job in plan._compile_jobs(cfg, SimpleNamespace(ordinal=0)):
        programs.update(
            (program.dialect, program.key, program.name)
            for program in describe_compilation(job).programs
        )
    results.append(sorted(programs))
json.dump(results, sys.stdout)
"""


def test_worker_describe_compilation_keys_invariant_across_capacities_and_strides() -> (
    None
):
    """Offline compile-worker description produces identical program keys across
    capacities, slot pool sizes, and padded strides in both scan and chunked modes.
    """
    scan_cfg = dict(TUNING.encode_config(MambaConfig(4, 1, 16)))
    chunked_cfg = dict(TUNING.encode_config(MambaConfig(16, 8, 128)))
    requests = [
        (
            dict(TUNING.encode_query(_query(max_tokens=1, max_seqs=1, max_slots=8))),
            scan_cfg,
        ),
        (
            dict(
                TUNING.encode_query(
                    _query(
                        max_tokens=64,
                        max_seqs=16,
                        max_slots=16384,
                        x_pad=128,
                        b_pad=64,
                        state_pad=256,
                    )
                )
            ),
            scan_cfg,
        ),
        (
            dict(TUNING.encode_query(_query(max_tokens=128, max_seqs=2, max_slots=8))),
            chunked_cfg,
        ),
        (
            dict(
                TUNING.encode_query(
                    _query(
                        max_tokens=2048,
                        max_seqs=16,
                        max_slots=16384,
                        x_pad=128,
                        c_pad=64,
                        dt_pad=16,
                        state_pad=512,
                    )
                )
            ),
            chunked_cfg,
        ),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    completed = subprocess.run(
        [sys.executable, "-c", _WORKER_CHILD],
        input=json.dumps(requests),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    key_sets = [set(map(tuple, progs)) for progs in json.loads(completed.stdout)]
    assert len(key_sets[0]) == 1
    assert key_sets[0] == key_sets[1]
    assert len(key_sets[2]) == 1
    assert key_sets[2] == key_sets[3]
    assert key_sets[0] != key_sets[2]


def _require_sm12x_gpu() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required; got SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def test_mamba_ssd_single_cubin_parity_across_capacities_strides_and_cuda_graph_cuda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One compiled _Scan cubin serves all scan capacities/strides and one compiled
    _Chunked cubin serves all chunked capacities/strides with exact FP32 parity and
    CUDAGraph replay.
    """
    dev = _require_sm12x_gpu()
    import b12x._lib.compiler as b12x_comp
    from b12x._lib.program_cache import PreparationProgramCache
    from b12x.preparation import detect_device
    from tests.experimental.b12x.sequence.test_mamba_ssd import (
        assert_numerics,
        inputs,
        reference,
    )

    cache_dir = tmp_path / "mamba_dedup_cache"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()
    mamba_ssd.clear_caches()

    detected = detect_device(dev)
    try:
        with PreparationProgramCache().activate():
            # 1. Scan regime: 3 distinct (lengths, max_slots, padded strides) -> 1 cubin (.o)
            scan_cases = [
                ((4,), 0),
                ((3, 5, 7, 11), 64),
                ((16, 20, 12, 16), 128),
            ]
            scan_raws = []
            for lengths, pad in scan_cases:
                args, out = inputs(
                    lengths,
                    heads=8,
                    groups=2,
                    dim=64,
                    dstate=128,
                    state_dtype=torch.bfloat16,
                    padding=pad,
                )
                expected, expected_states = reference(args, out)
                query = mamba_ssd.query_from_call(*args, out=out)
                cfg = TUNING.default_config(query, dev)
                state = mamba_ssd.plan(query, device=dev)._materialize(
                    SimpleNamespace(config=cfg), detected
                )
                scan_raws.append(state.program.raw)
                out.fill_(float("nan"))
                state.run(*args, out=out)
                torch.cuda.synchronize()
                assert_numerics(out, expected)
                assert_numerics(args[7], expected_states)

            assert len({id(r) for r in scan_raws}) == 1
            scan_objs = list(cache_dir.rglob("*.o"))
            assert len(scan_objs) == 1

            # 2. Chunked regime: 3 distinct (lengths, max_slots, padded strides) -> 1 cubin (.o)
            chunked_cfg = MambaConfig(16, 8, 64)
            chunked_cases = [
                ((128,), 0),
                ((130, 145), 64),
                ((256, 300, 128), 128),
            ]
            chunked_raws = []
            for idx, (lengths, pad) in enumerate(chunked_cases):
                args, out = inputs(
                    lengths,
                    heads=8,
                    groups=2,
                    dim=64,
                    dstate=128,
                    state_dtype=torch.bfloat16,
                    padding=pad,
                )
                init_state = args[7].clone()
                expected, expected_states = reference(args, out)
                query = mamba_ssd.query_from_call(*args, out=out)
                state = mamba_ssd.plan(query, device=dev)._materialize(
                    SimpleNamespace(config=chunked_cfg), detected
                )
                chunked_raws.append(state.program.raw)
                ws = torch.empty(
                    state.required_workspace, dtype=torch.uint8, device=dev
                )
                out.fill_(float("nan"))
                state.run(*args, out=out, workspace=ws)
                torch.cuda.synchronize()
                assert_numerics(out, expected)
                assert_numerics(args[7], expected_states)

                # Verify CUDAGraph capture & replay with NaN-poisoned output on the largest case.
                if idx == len(chunked_cases) - 1:
                    args[7].copy_(init_state)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        state.run(*args, out=out, workspace=ws)
                    args[7].copy_(init_state)
                    out.fill_(float("nan"))
                    ws.fill_(0x5A)
                    g.replay()
                    torch.cuda.synchronize()
                    assert_numerics(out, expected)
                    assert_numerics(args[7], expected_states)

            assert len({id(r) for r in chunked_raws}) == 1
            # Total on-disk .o files across all 6 distinct capacities/strides: exactly 2 (1 scan + 1 chunked).
            total_objs = list(cache_dir.rglob("*.o"))
            assert len(total_objs) == 2
    finally:
        b12x_comp.clear_compile_cache()
        mamba_ssd.clear_caches()
