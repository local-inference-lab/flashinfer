"""Compact scale programs retain both route ABIs through frozen preparation."""

from contextlib import nullcontext
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib import compiler, program_cache as program_cache_module
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    ProgramKey,
    compiled_program_available,
    load_programs,
    program_keys,
)
from b12x._lib.compile_pool import (
    CompilationPlan,
    CompileJob,
    compile_in_process,
    describe_compilation,
)
from b12x._lib.quant.csf_blocks_tuning import (
    CsfExpansionConfig,
    CsfExpansionQuery,
    compile_expansion,
)
from b12x.preparation import DetectedDevice, DeviceIdentity, PreparedCall
from b12x.preparation import _measurement, session as session_module
from .test_defaults import Query, contract
from .test_session import request, session


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA compilation")
@pytest.mark.parametrize("bits,destination", [(4, 0), (4, 1), (1, 1), (1, 2), (1, 3)])
def test_scale_factory_declares_and_retains_all_route_abis(bits, destination):
    ordinal = torch.cuda.current_device()
    geometry = (256, 4, bits, 9, 256, 4, 8, destination, 1)
    query = asdict(CsfExpansionQuery(geometry, geometry, 5, "int32"))
    config = asdict(CsfExpansionConfig(groups_per_task=2))
    job = CompileJob.create(
        "b12x._lib.quant.csf_blocks_tuning:compile_expansion", query, config, ordinal
    )
    description = describe_compilation(job)
    assert len(description.programs) == 10
    compile_in_process((description,))
    assert all(compiled_program_available(key) for key in description.programs)
    programs = compile_expansion(query, config, ordinal)
    assert len(programs[2]) == 2
    assert set(program_keys(programs)) == set(description.programs)
    load_programs(programs)


def _device_with_identity():
    return DetectedDevice(
        0,
        DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 1),
            sm_count=48,
            product_name="NVIDIA GB10",
        ),
    )


def _setup_speculative_dependency_plans(
    monkeypatch,
    *,
    dep_resident_on_dependent: bool = True,
):
    """Build a dependency + dependent Plan pair with a speculative packed-route job."""
    dep_key = ProgramKey("cute", "1" * 64, "quant.csf_expand")
    base_key = ProgramKey("cute", "2" * 64, "moe.w4a16_base")
    spec_key = ProgramKey("cute", "3" * 64, "quant.nvfp4_csf_pair")

    dep_job = CompileJob.create("test.csf:expand", 1)
    base_job = CompileJob.create("test.moe:base", 1)
    spec_job = CompileJob.create("test.moe:speculative_packed", 2)

    job_to_programs = {
        dep_job: (dep_key,),
        base_job: (base_key,),
        spec_job: (spec_key,),
    }
    dep_exec = CompiledCuTeProgram(lambda x=0: x, dep_key)
    base_exec = CompiledCuTeProgram(lambda x=0: x, base_key)

    monkeypatch.setattr(
        compiler,
        "_memory_cache_get",
        lambda key: (
            dep_exec
            if key == ("synthetic", "dep")
            else base_exec
            if key == ("synthetic", "base")
            else None
        ),
    )

    class FakePool:
        def describe(self, jobs):
            return tuple(jobs)

        def descriptions(self, jobs):
            return tuple(CompilationPlan(job, job_to_programs[job]) for job in jobs)

        def compile(self, plans):
            return tuple(plans)

        def compiled(self, keys):
            return ()

    monkeypatch.setattr(
        session_module,
        "describe_compilation",
        lambda job: CompilationPlan(job, job_to_programs[job]),
    )
    monkeypatch.setattr(session_module, "compile_in_process", lambda plans: None)
    monkeypatch.setattr(session_module, "compiled_program_available", lambda key: True)
    monkeypatch.setattr(program_cache_module, "stack_limit_bytes", lambda: None)
    monkeypatch.setattr(_measurement, "_l2_flush_fn", lambda *a, **k: (lambda: None))

    def _fake_race_steps(calls, **_kwargs):
        yield
        return SimpleNamespace(
            count=len(calls),
            close=lambda: None,
            calls=calls,
            completed_rounds=1,
            planned_rounds=1,
            latest_round_us=10.0,
            active_count=len(calls),
        )

    def _fake_measure_steps(prepared, **_kwargs):
        yield "gpu"
        return _measurement.RaceMeasurements(
            latencies_us=tuple(10.0 + float(i) for i in range(prepared.count)),
            overlapped_samples=0,
        )

    monkeypatch.setattr(_measurement, "prepare_race_steps", _fake_race_steps)
    monkeypatch.setattr(_measurement, "measure_race_steps", _fake_measure_steps)

    def make_plans():
        dep_req_base = request(name="moe/scales", tuning=contract())

        def dep_materialize(selection, device):
            del selection, device
            carrier = DeferredCuTeKernel(dep_key, ("synthetic", "dep"))
            return SimpleNamespace(
                direct_routes=False, __b12x_dependencies__=(carrier,)
            )

        dep_plan = replace(
            dep_req_base.plan,
            query=Query(1),
            _compile_jobs=lambda config, device: (dep_job,),
            _materialize=dep_materialize,
        )

        moe_req_base = request(name="moe", tuning=contract())

        def moe_compile_jobs(config, device):
            del config, device
            # Declaration-only: always includes speculative job regardless of dep_plan.prepared.
            return (base_job, spec_job)

        def moe_active_compile_jobs(config, device):
            del config, device
            if (
                dep_plan.prepared is not None
                and not dep_plan.prepared.state.direct_routes
            ):
                return (base_job,)
            return (base_job, spec_job)

        def moe_materialize(selection, device):
            del selection, device
            base_carrier = DeferredCuTeKernel(base_key, ("synthetic", "base"))
            carriers = [base_carrier]
            if dep_resident_on_dependent:
                dep_carrier = DeferredCuTeKernel(dep_key, ("synthetic", "dep"))
                carriers.append(dep_carrier)
            else:
                from b12x._lib import compile_plan as cp

                cp._RESIDENT_PROGRAMS.pop(dep_key, None)
                for scope in tuple(cp._LIVE_RETAINED_PROGRAMS):
                    for oid, owner in list(scope.owners.items()):
                        if dep_key in cp.program_keys(owner):
                            scope.owners.pop(oid, None)
            return SimpleNamespace(ok=True, __b12x_dependencies__=tuple(carriers))

        moe_plan = replace(
            moe_req_base.plan,
            query=Query(2),
            _compile_jobs=moe_compile_jobs,
            _active_compile_jobs=moe_active_compile_jobs,
            _materialize=moe_materialize,
        )

        dep_req = dep_plan.request(
            name="moe/scales",
            prepare_call=lambda state: PreparedCall(run=lambda: None, owners=(state,)),
            benchmark_call=lambda state: PreparedCall(
                run=lambda: None, produce=lambda: None, owners=(state,)
            ),
        )
        moe_req = moe_plan.request(
            name="moe",
            dependencies=("moe/scales",),
            prepare_call=lambda state: PreparedCall(run=lambda: None, owners=(state,)),
            benchmark_call=lambda state: PreparedCall(
                run=lambda: None, produce=lambda: None, owners=(state,)
            ),
            retain_benchmark_call=True,
        )
        return dep_plan, moe_plan, dep_req, moe_req

    return FakePool, make_plans, dep_key, base_key, spec_key


def test_pool_and_cached_discovery_narrow_speculative_programs_and_preserve_cache_only(
    tmp_path, monkeypatch
):
    """Pool discovery, discovery-cache restore, cache_only=True, and FROZEN retain_benchmark_call."""
    FakePool, make_plans, dep_key, base_key, spec_key = (
        _setup_speculative_dependency_plans(monkeypatch)
    )

    # Pass 1: autotune=True with compile_workers=2 (pool discovery path) + require_resident=True.
    dep_plan_1, moe_plan_1, dep_req_1, moe_req_1 = make_plans()
    with session(tmp_path, autotune=True, compile_workers=2) as eng1:
        eng1.device = _device_with_identity()
        monkeypatch.setattr(eng1, "_compiler", lambda: FakePool())
        monkeypatch.setattr(eng1, "_synchronize", lambda: None)
        monkeypatch.setattr(eng1, "_gpu_scope", nullcontext)
        with eng1.prepare((dep_req_1, moe_req_1)):
            assert moe_plan_1.prepared is not None
            assert moe_plan_1.prepared.programs == frozenset({base_key, dep_key})
            assert spec_key not in moe_plan_1.prepared.programs
            eng1.freeze()
            # FROZEN retain_benchmark_call=True re-runs _instantiate against published programs.
            with eng1.prepare((dep_req_1, moe_req_1)):
                pass

    # Pass 2: fresh session hitting disk discovery cache + SelectionCache with cache_only=True.
    dep_plan_2, moe_plan_2, dep_req_2, moe_req_2 = make_plans()
    with session(tmp_path, autotune=False, cache_only=True, compile_workers=2) as eng2:
        eng2.device = _device_with_identity()
        monkeypatch.setattr(eng2, "_compiler", lambda: FakePool())
        monkeypatch.setattr(eng2, "_synchronize", lambda: None)
        monkeypatch.setattr(eng2, "_gpu_scope", nullcontext)
        with eng2.prepare((dep_req_2, moe_req_2)):
            assert moe_plan_2.prepared is not None
            assert moe_plan_2.prepared.programs == frozenset({base_key, dep_key})
            assert spec_key not in moe_plan_2.prepared.programs


def test_narrowed_programs_still_reject_unloaded_dependency_program(
    tmp_path, monkeypatch
):
    """Narrowing speculative own jobs must not drop residency checks on dependency programs."""
    FakePool, make_plans, _dep_key, _base_key, _spec_key = (
        _setup_speculative_dependency_plans(
            monkeypatch, dep_resident_on_dependent=False
        )
    )
    _dep_plan, _moe_plan, dep_req, moe_req = make_plans()
    with session(tmp_path, autotune=True, compile_workers=2) as eng:
        eng.device = _device_with_identity()
        monkeypatch.setattr(eng, "_compiler", lambda: FakePool())
        monkeypatch.setattr(eng, "_synchronize", lambda: None)
        monkeypatch.setattr(eng, "_gpu_scope", nullcontext)
        with pytest.raises(
            RuntimeError, match=r"preparation left unloaded programs.*quant\.csf_expand"
        ):
            with eng.prepare((dep_req, moe_req)):
                pass
