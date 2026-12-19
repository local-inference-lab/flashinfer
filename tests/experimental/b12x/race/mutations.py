"""Check that the race tests detect known classes of b12x races.

Each mutation removes, from a b12x module's installed source, the lines that
prevent one known race (a fence, a barrier release, a CTA-wide sync), then runs
the scenarios that cover that kernel in a fresh interpreter. A mutation the
harness does not catch marks a class of bug that the perturbation or the
scenario coverage cannot detect.

    python -m tests.experimental.b12x.race.mutations              # all
    python -m tests.experimental.b12x.race.mutations dense_gemm_stage_fence

The mutated module is loaded before anything imports b12x, here and in b12x's
spawned compile workers (which re-import this module as their main module).
``B12X_RACE_MUTATION`` names the active mutation, and each mutated child runs
with an isolated temporary ``B12X_COMPILE_CACHE_DIR`` so mutated kernels never
reuse or pollute normal cache entries. Mutations listed with ``delay`` also
run with ``B12X_RACE_FUZZ_DELAY``.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ENV = "B12X_RACE_MUTATION"

from .scenarios import MUTATIONS  # noqa: E402  (family modules must not import b12x at module level)


def _replace_block(source: str, old: str, new: str, where: str) -> str:
    """Replace the one run of lines matching ``old`` (compared without indentation)
    with ``new``, re-indented like the first matched line."""
    want = [line.strip() for line in old.strip("\n").splitlines()]
    lines = source.splitlines(keepends=True)
    hits = [
        i
        for i in range(len(lines) - len(want) + 1)
        if [line.strip() for line in lines[i : i + len(want)]] == want
    ]
    if len(hits) != 1:
        raise RuntimeError(f"{where}: expected one match for {want}, found {len(hits)}")
    i = hits[0]
    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    body = [indent + line.strip() + "\n" for line in new.strip("\n").splitlines()]
    return "".join(lines[:i] + body + lines[i + len(want) :])


def _mutation_edits(spec: dict) -> list[tuple[str, list[tuple[str, str]]]]:
    if "edits" in spec:
        return list(spec["edits"])
    return [(spec["module"], spec["replace"])]


def _mutate(name: str) -> None:
    spec = MUTATIONS[name]
    applied_modules = []
    for module_name, replacements in _mutation_edits(spec):
        if module_name in sys.modules:
            raise RuntimeError(f"{module_name} imported before mutation {name}")
        found = importlib.util.find_spec(module_name)
        if found is None or found.origin is None:
            raise RuntimeError(f"mutation {name}: could not locate {module_name}")
        source = Path(found.origin).read_text()
        for old, new in replacements:
            source = _replace_block(
                source, old, new, f"mutation {name} in {found.origin}"
            )
        # CuTe DSL re-reads kernel functions with inspect.getsource, so the mutated
        # module must come from a file of its own, not from text exec'd under the
        # original path.
        digest = hashlib.sha256(source.encode()).hexdigest()[:12]
        safe_mod = module_name.replace(".", "_")
        path = (
            Path(tempfile.gettempdir())
            / f"b12x-race-mutation-{name}-{safe_mod}-{digest}.py"
        )
        if not path.exists():
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(source)
            os.replace(tmp, path)
        parent, leaf = module_name.rsplit(".", 1)
        package = importlib.import_module(parent)
        module = importlib.util.module_from_spec(
            importlib.util.spec_from_file_location(module_name, path)
        )
        sys.modules[module_name] = module
        module.__spec__.loader.exec_module(module)
        setattr(package, leaf, module)
        applied_modules.append(module_name)
    print(
        f"mutation {name} applied to {', '.join(applied_modules)} in pid {os.getpid()}",
        file=sys.stderr,
        flush=True,
    )


if os.environ.get(ENV):
    _mutate(os.environ[ENV])


def _child(name: str, replays: int) -> dict:
    import torch

    from ..conftest import require_b12x
    from . import scenarios
    from .noise import SMContention
    from .replay import NoisyScenario, ReplayCheck

    device = require_b12x()
    spec = MUTATIONS[name]
    contention = SMContention(device)
    results = []
    for case in spec["cases"]:
        scenario = scenarios.FAMILIES[spec["family"]](device, case)
        try:
            try:
                check = ReplayCheck(
                    scenario.forward, scenario.outputs, reset=scenario.reset
                )
            except NoisyScenario as exc:
                results.append(
                    {
                        "case": case,
                        "description": scenario.description,
                        "phase": "calibration",
                        "replays": 0,
                        "bad": 1,
                        "worst": exc.worst,
                        "error": str(exc),
                    }
                )
                continue
            with contention:
                report = check.run(replays=replays, contention=contention)
        finally:
            scenario.close()
        results.append(
            {
                "case": case,
                "description": scenario.description,
                "phase": "contention",
                "replays": report.replays,
                "bad": report.bad,
                "worst": report.worst,
            }
        )
    return {
        "mutation": name,
        "device": torch.cuda.get_device_name(device),
        "results": results,
    }


def _baseline_calibrate(family: str, cases: list[dict]) -> dict:
    import torch

    from ..conftest import require_b12x
    from . import scenarios
    from .replay import NoisyScenario, ReplayCheck

    device = require_b12x()
    results = []
    for case in cases:
        scenario = scenarios.FAMILIES[family](device, case)
        try:
            try:
                check = ReplayCheck(
                    scenario.forward, scenario.outputs, reset=scenario.reset
                )
            except NoisyScenario as exc:
                results.append(
                    {
                        "case": case,
                        "description": scenario.description,
                        "ok": False,
                        "worst": exc.worst,
                        "error": str(exc),
                    }
                )
                continue
        finally:
            scenario.close()
        results.append(
            {
                "case": case,
                "description": scenario.description,
                "ok": True,
                "worst": check.quiet_spread,
            }
        )
    return {
        "family": family,
        "device": torch.cuda.get_device_name(device),
        "results": results,
    }


def _verify_baseline_calibration(
    family: str, cases: list[dict], *, delay: bool
) -> tuple[bool, str]:
    env = dict(os.environ)
    env.pop(ENV, None)
    if delay:
        env.setdefault("B12X_RACE_FUZZ_DELAY", "1")
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            __spec__.name,
            "--calibrate-baseline",
            family,
            json.dumps(cases),
        ],
        env=env,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[4],
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("{")]
    if out.returncode or not lines:
        return False, f"baseline calibration child failed\n{out.stderr[-3000:]}"
    payload = json.loads(lines[-1])
    failures = [r for r in payload["results"] if not r["ok"]]
    if failures:
        detail = "; ".join(
            f"{r['description']}: {r['error']} (worst {r['worst']})" for r in failures
        )
        return False, f"unmodified baseline failed calibration: {detail}"
    return True, ""


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--child":
        print(json.dumps(_child(argv[1], int(argv[2]))))
        return 0
    if argv and argv[0] == "--calibrate-baseline":
        print(json.dumps(_baseline_calibrate(argv[1], json.loads(argv[2]))))
        return 0
    names = [a for a in argv if not a.startswith("-")] or list(MUTATIONS)
    replays = int(os.environ.get("FLASHINFER_B12X_RACE_REPLAYS", "2000"))
    missed = []
    for name in names:
        spec = MUTATIONS[name]
        with tempfile.TemporaryDirectory(
            prefix=f"b12x-race-mutation-cache-{name}-"
        ) as cache_dir:
            env = dict(os.environ, **{ENV: name, "B12X_COMPILE_CACHE_DIR": cache_dir})
            if spec["delay"]:
                env.setdefault("B12X_RACE_FUZZ_DELAY", "1")
            out = subprocess.run(
                [sys.executable, "-m", __spec__.name, "--child", name, str(replays)],
                env=env,
                capture_output=True,
                text=True,
                cwd=Path(__file__).resolve().parents[4],
            )
        lines = [line for line in out.stdout.splitlines() if line.startswith("{")]
        applied = sum("applied to" in line for line in out.stderr.splitlines())
        print(f"{name}: mutation applied in {applied} processes")
        if out.returncode or not lines:
            print(f"{name}: child failed\n{out.stderr[-3000:]}")
            missed.append(name)
            continue
        result = json.loads(lines[-1])
        cal_hits = [r for r in result["results"] if r.get("phase") == "calibration"]
        if cal_hits:
            ok, msg = _verify_baseline_calibration(
                spec["family"], [r["case"] for r in cal_hits], delay=spec["delay"]
            )
            if not ok:
                print(f"{name}: {msg}")
                missed.append(name)
                continue
        caught = any(r["bad"] for r in result["results"])
        for r in result["results"]:
            if r.get("phase") == "calibration":
                print(
                    f"{name} on {result['device']}: {r['description']}: "
                    f"diverged in calibration (baseline clean; {r['error']}; worst {r['worst']})"
                )
            else:
                print(
                    f"{name} on {result['device']}: {r['description']}: "
                    f"{r['bad']} of {r['replays']} replays out of tolerance"
                )
        print(f"{name}: {'caught' if caught else 'MISSED'}")
        if not caught:
            missed.append(name)
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
