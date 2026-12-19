"""Regression tests for the b12x race harness and its compile-cache isolation."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ..conftest import require_b12x


def _require_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda")


def test_finiteness_change_stays_infinite_at_large_scale():
    """A changed finiteness pattern must stay +inf even at scale 2**127."""
    import torch

    from .replay import ReplayCheck

    device = _require_cuda()
    scale = float(2**127)
    out = torch.empty((4,), dtype=torch.float32, device=device)
    # Keep a small replay-varying step via a GPU tensor captured in the graph.
    src = torch.tensor([scale, 0.0, float("inf"), float("nan")], device=device)

    def forward():
        out.copy_(src)

    check = ReplayCheck(forward, {"out": out}, quiet_replays=4, margin=8.0, floor=0.01)
    # Simulate an accepted quiet spread of 0.25 -> limit 2.0 (where finfo.max / 2**127 < 2.0).
    check.limits["out"] = 2.0

    # Finite -> NaN must report +inf and fail.
    src[0] = float("nan")
    report = check.run(replays=1)
    assert report.bad == 1, report
    assert math.isinf(report.worst["out"])

    # +inf -> -inf must also report +inf and fail.
    src[0] = scale
    src[2] = float("-inf")
    report = check.run(replays=1)
    assert report.bad == 1, report
    assert math.isinf(report.worst["out"])


def test_replay_stream_waits_for_caller_stream(monkeypatch):
    """ReplayCheck orders its capture stream after the caller's stream before reset."""
    import torch

    from .replay import ReplayCheck

    device = _require_cuda()
    caller = torch.cuda.Stream(device=device)
    waited_on: list[int] = []
    real_wait_stream = torch.cuda.Stream.wait_stream

    def tracked_wait_stream(self, stream):
        waited_on.append(stream.cuda_stream)
        return real_wait_stream(self, stream)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", tracked_wait_stream)

    out = torch.ones((4,), dtype=torch.float32, device=device)
    with torch.cuda.stream(caller):
        src = torch.full((4,), 2.0, dtype=torch.float32, device=device)
        check = ReplayCheck(
            lambda: out.copy_(src),
            {"out": out},
            reset=lambda: out.fill_(float("nan")),
            quiet_replays=2,
        )
    assert caller.cuda_stream in waited_on
    report = check.run(replays=2)
    assert report.bad == 0


def test_frozen_session_closes_guard_on_construction_failure():
    """A factory error after freeze must release the process-wide freeze guard."""
    from b12x._lib.runtime_control import kernel_resolution_frozen

    from .scenarios._base import _frozen_session

    device = require_b12x()
    assert not kernel_resolution_frozen()

    with pytest.raises(RuntimeError, match="post-freeze allocation failed"):
        with _frozen_session(device) as (_session, _release):
            assert kernel_resolution_frozen()
            raise RuntimeError("post-freeze allocation failed")

    assert not kernel_resolution_frozen()

    with _frozen_session(device) as (_session, release):
        assert kernel_resolution_frozen()
        close = release()
    assert kernel_resolution_frozen()
    close()
    assert not kernel_resolution_frozen()


def test_prefill_reset_catches_skipped_output_and_state_writes():
    """Prefill reset restores pre-priming buffers so a skipped write mismatches."""
    import torch

    from .replay import ReplayCheck
    from .scenarios.sequence import seq_gdn_prefill

    device = require_b12x()
    case = {"lengths": (32, 16), "key_heads": 2, "checkpoint": True}
    scenario = seq_gdn_prefill(device, case)
    try:
        # After preparation, destinations must hold their pre-priming state.
        assert torch.isnan(scenario.outputs["output"]).all()
        pre_state = scenario.outputs["state"].clone()

        # Run once to observe the real computed output and final/checkpoint states.
        scenario.reset()
        scenario.forward()
        torch.cuda.synchronize(device)
        assert torch.isfinite(scenario.outputs["output"]).all()
        assert not torch.equal(scenario.outputs["state"], pre_state)

        # Verify skipping one output row write on replay causes a mismatch.
        skip_output = torch.zeros((), dtype=torch.bool, device=device)
        saved_row = torch.empty_like(scenario.outputs["output"][:1])

        def forward_maybe_skip_output():
            saved_row.copy_(scenario.outputs["output"][:1])
            scenario.forward()
            scenario.outputs["output"][:1].copy_(
                torch.where(skip_output, saved_row, scenario.outputs["output"][:1])
            )

        check_out = ReplayCheck(
            forward_maybe_skip_output,
            scenario.outputs,
            reset=scenario.reset,
            quiet_replays=2,
        )
        skip_output.fill_(True)
        report_out = check_out.run(replays=1)
        assert report_out.bad == 1, report_out
        assert math.isinf(report_out.worst["output"])

        # Verify skipping one final-state tile write on replay causes a mismatch.
        skip_state = torch.zeros((), dtype=torch.bool, device=device)
        saved_tile = torch.empty_like(scenario.outputs["state"][:1, :1, :16, :16])

        def forward_maybe_skip_state():
            saved_tile.copy_(scenario.outputs["state"][:1, :1, :16, :16])
            scenario.forward()
            scenario.outputs["state"][:1, :1, :16, :16].copy_(
                torch.where(
                    skip_state, saved_tile, scenario.outputs["state"][:1, :1, :16, :16]
                )
            )

        check_state = ReplayCheck(
            forward_maybe_skip_state,
            scenario.outputs,
            reset=scenario.reset,
            quiet_replays=2,
        )
        skip_state.fill_(True)
        report_state = check_state.run(replays=1)
        assert report_state.bad == 1, report_state
        assert report_state.worst["state"] > check_state.limits["state"]
    finally:
        scenario.close()


_BF16_PREFILL_CACHE_PROBE = r"""
import json
import torch
from b12x._lib.compiler import compile_cache_info
from b12x.gemm.bf16_gemv._prefill import compile_prefill

run = compile_prefill(0, max_rows=64, n=256, k=256, output_dtype="bfloat16")
x = torch.randn((16, 256), device="cuda", dtype=torch.bfloat16)
w = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
out = torch.empty((16, 256), device="cuda", dtype=torch.bfloat16)
run(x, w, out)
torch.cuda.synchronize()
print(json.dumps(compile_cache_info()))
"""


def _sass_has_race_fuzz_delay(obj: Path, tmp_path: Path) -> bool:
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not Path(cuobjdump).is_file():
        pytest.skip("cuobjdump required to inspect generated SASS")
    data = obj.read_bytes()
    cubin_offset = data.find(b"\x7fELF", 4)
    assert cubin_offset != -1, f"no embedded cubin ELF found in {obj}"
    cubin = tmp_path / f"{obj.stem}.cubin"
    cubin.write_bytes(data[cubin_offset:])
    out = subprocess.run(
        [cuobjdump, "--dump-sass", str(cubin)],
        capture_output=True,
        text=True,
        check=True,
    )
    sass = out.stdout.lower()
    return "nanosleep" in sass and "9e3779b1" in sass and "sr_globaltimer" in sass


@pytest.mark.parametrize("delay_first", [False, True])
def test_race_fuzz_delay_isolates_compile_cache_both_orders(tmp_path, delay_first):
    """Normal and B12X_RACE_FUZZ_DELAY runs never share disk-cache objects."""
    require_b12x()
    root = Path(__file__).resolve().parents[4]
    base_env = dict(os.environ)
    base_env.pop("B12X_RACE_FUZZ_DELAY", None)
    base_env.update(
        PYTHONPATH=os.pathsep.join(
            (str(root), str(root / "flashinfer/experimental/b12x/_compat"))
        ),
        B12X_COMPILE_CACHE_DIR=str(tmp_path),
        B12X_COMPILE_DISK_CACHE="1",
        B12X_COMPILE_MEMORY_CACHE="1",
    )

    def run_probe(delay: str | None) -> tuple[dict, set[Path]]:
        env = dict(base_env)
        if delay is not None:
            env["B12X_RACE_FUZZ_DELAY"] = delay
        res = subprocess.run(
            [sys.executable, "-c", _BF16_PREFILL_CACHE_PROBE],
            env=env,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        info = json.loads(res.stdout.splitlines()[-1])
        objs = set(tmp_path.rglob("*.o"))
        return info, objs

    first_delay = "1" if delay_first else None
    second_delay = None if delay_first else "1"
    third_delay = "4096" if delay_first else None

    info1, objs1 = run_probe(first_delay)
    assert info1["compile_misses"] == 1
    assert info1["disk_cache_hits"] == 0
    assert len(objs1) == 1

    info2, objs2 = run_probe(second_delay)
    assert info2["compile_misses"] == 1
    assert info2["disk_cache_hits"] == 0
    new_objs = objs2 - objs1
    assert len(new_objs) == 1

    # A warm repeat with the same resolved delay hits the disk cache (1 -> 4096).
    info3, objs3 = run_probe(third_delay)
    assert info3["compile_misses"] == 0
    assert info3["disk_cache_hits"] == 1
    assert objs3 == objs2

    first_obj = next(iter(objs1))
    second_obj = next(iter(new_objs))
    delayed_obj = first_obj if delay_first else second_obj
    normal_obj = second_obj if delay_first else first_obj
    assert _sass_has_race_fuzz_delay(delayed_obj, tmp_path), (
        f"expected race_fuzz NANOSLEEP delay in {delayed_obj}"
    )
    assert not _sass_has_race_fuzz_delay(normal_obj, tmp_path), (
        f"unexpected race_fuzz NANOSLEEP delay in {normal_obj}"
    )


_MID_PROCESS_DELAY_PROBE = r"""
import json
import os
import torch
from b12x._lib import race_fuzz
from b12x._lib.compiler import compile_cache_info
from b12x.gemm.bf16_gemv._prefill import compile_prefill

run1 = compile_prefill(0, max_rows=64, n=256, k=256, output_dtype="bfloat16")
x1 = torch.randn((16, 256), device="cuda", dtype=torch.bfloat16)
w1 = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
out1 = torch.empty((16, 256), device="cuda", dtype=torch.bfloat16)
run1(x1, w1, out1)

os.environ["B12X_RACE_FUZZ_DELAY"] = "1"
run2 = compile_prefill(0, max_rows=64, n=256, k=512, output_dtype="bfloat16")
x2 = torch.randn((16, 512), device="cuda", dtype=torch.bfloat16)
w2 = torch.randn((256, 512), device="cuda", dtype=torch.bfloat16)
out2 = torch.empty((16, 256), device="cuda", dtype=torch.bfloat16)
run2(x2, w2, out2)
torch.cuda.synchronize()
print(
    json.dumps(
        {
            "active_delay_ns": race_fuzz.active_delay_ns(),
            "cache_info": compile_cache_info(),
        }
    )
)
"""


def test_race_fuzz_delay_set_mid_process_does_not_poison_normal_cache(tmp_path):
    """Setting B12X_RACE_FUZZ_DELAY after an initial compile does not instrument cached objects."""
    require_b12x()
    root = Path(__file__).resolve().parents[4]
    env = dict(os.environ)
    env.pop("B12X_RACE_FUZZ_DELAY", None)
    env.update(
        PYTHONPATH=os.pathsep.join(
            (str(root), str(root / "flashinfer/experimental/b12x/_compat"))
        ),
        B12X_COMPILE_CACHE_DIR=str(tmp_path),
        B12X_COMPILE_DISK_CACHE="1",
        B12X_COMPILE_MEMORY_CACHE="1",
    )
    res = subprocess.run(
        [sys.executable, "-c", _MID_PROCESS_DELAY_PROBE],
        env=env,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    payload = json.loads(res.stdout.splitlines()[-1])
    assert payload["active_delay_ns"] is None
    assert payload["cache_info"]["compile_misses"] == 2
    objs = sorted(tmp_path.rglob("*.o"))
    assert len(objs) == 2
    for obj in objs:
        assert not _sass_has_race_fuzz_delay(obj, tmp_path), (
            f"mid-process B12X_RACE_FUZZ_DELAY poisoned normal disk cache object {obj}"
        )


def test_mutations_targets_resolve_and_patch():
    """Every registered mutation target resolves to a source file with unique matches."""
    from . import mutations

    for name, spec in mutations.MUTATIONS.items():
        edits = mutations._mutation_edits(spec)
        assert edits, f"mutation {name} has no edits"
        for module_name, replacements in edits:
            found = importlib.util.find_spec(module_name)
            assert found is not None and found.origin is not None, (
                f"mutation {name}: cannot find {module_name}"
            )
            source = Path(found.origin).read_text()
            for old, new in replacements:
                mutated = mutations._replace_block(
                    source, old, new, f"mutation {name} in {found.origin}"
                )
                assert mutated != source
                source = mutated


def test_mutations_distinguishes_calibration_divergence_from_child_error(
    monkeypatch, capsys
):
    """Mutation-only calibration failures count as detections; baseline/setup errors fail."""
    from . import mutations

    fake_spec = {
        "module": "b12x._lib.dense_gemm.kernel",
        "replace": [("a", "b")],
        "family": "dense_blockscaled_mxfp8",
        "cases": [{"rows": 64}],
        "delay": False,
    }
    monkeypatch.setattr(mutations, "MUTATIONS", {"fake_mut": fake_spec})

    # 1. Mutation fails calibration, unmodified baseline calibrates -> caught (rc=0).
    calls = []

    def fake_run_caught(cmd, **_kwargs):
        calls.append(cmd)
        if "--child" in cmd:
            payload = {
                "mutation": "fake_mut",
                "device": "TestGPU",
                "results": [
                    {
                        "case": {"rows": 64},
                        "description": "fake case",
                        "phase": "calibration",
                        "replays": 0,
                        "bad": 1,
                        "worst": {"out": 0.9},
                        "error": "output out: quiet replays already differ by 0.9",
                    }
                ],
            }
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(payload) + "\n",
                stderr="mutation fake_mut applied to x in pid 1\n",
            )
        assert "--calibrate-baseline" in cmd
        baseline = {
            "family": "dense_blockscaled_mxfp8",
            "device": "TestGPU",
            "results": [
                {
                    "case": {"rows": 64},
                    "description": "fake case",
                    "ok": True,
                    "worst": {"out": 0.0},
                }
            ],
        }
        return SimpleNamespace(
            returncode=0, stdout=json.dumps(baseline) + "\n", stderr=""
        )

    monkeypatch.setattr(mutations.subprocess, "run", fake_run_caught)
    assert mutations.main(["fake_mut"]) == 0
    out = capsys.readouterr().out
    assert "diverged in calibration" in out
    assert "fake_mut: caught" in out

    # 2. Unmodified baseline also fails calibration -> error, NOT a detection (rc=1).
    def fake_run_noisy_baseline(cmd, **_kwargs):
        if "--child" in cmd:
            return fake_run_caught(cmd)
        baseline = {
            "family": "dense_blockscaled_mxfp8",
            "device": "TestGPU",
            "results": [
                {
                    "case": {"rows": 64},
                    "description": "fake case",
                    "ok": False,
                    "worst": {"out": 0.8},
                    "error": "baseline noisy",
                }
            ],
        }
        return SimpleNamespace(
            returncode=0, stdout=json.dumps(baseline) + "\n", stderr=""
        )

    monkeypatch.setattr(mutations.subprocess, "run", fake_run_noisy_baseline)
    assert mutations.main(["fake_mut"]) == 1
    out = capsys.readouterr().out
    assert "unmodified baseline failed calibration" in out

    # 3. Child crashes in setup/compile -> child failed (rc=1).
    def fake_run_crash(cmd, **_kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="RuntimeError: boom\n")

    monkeypatch.setattr(mutations.subprocess, "run", fake_run_crash)
    assert mutations.main(["fake_mut"]) == 1
    out = capsys.readouterr().out
    assert "fake_mut: child failed" in out
