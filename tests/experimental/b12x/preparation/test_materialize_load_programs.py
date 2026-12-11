"""Structural materialization program-loading contracts (CPU + SM12x CUDA).

Verifies that:
1. ``PreparationSession._instantiate`` structurally invokes
   ``load_materialized_programs(...)`` after ``Plan._materialize(...)`` and
   after ``prepare_call(state)``, loading deferred CuTe/Triton carriers and
   initializing Triton ``CompiledKernel`` CUDA handles before
   ``session.freeze()`` even when ``prime=False`` and a backend omits
   ``load_programs(...)`` inside ``materialize()``.
2. Hidden unloaded Triton kernels in ``retained.owners`` that are unreachable
   from the materialized state fail loudly during preparation.
3. Every registered op in ``b12x._OPS`` satisfies the materialization loading
   contract, and live Triton/CuTe backends capture and replay CUDA graphs under
   ``session.freeze()`` with ``prime=False`` and ``compile_workers=1`` while
   matching their PyTorch references.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import importlib
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from b12x._lib import compile_plan, compiler
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    DeferredTritonKernel,
    ProgramBundle,
    ProgramKey,
    attach_programs,
    load_materialized_programs,
    load_programs,
)
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.preparation import (
    DetectedDevice,
    FrozenMapping,
    MemoryRequirements,
    Plan,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation._cache import SelectionCache

from ..conftest import require_b12x
from .test_defaults import Config, Query, contract


def _cpu_session(tmp_path, **kwargs):
    engine = PreparationSession(device=DetectedDevice(None, None), **kwargs)
    engine._cache = SelectionCache(
        tmp_path, {"schema_version": 23, "tuning_cache_version": 1}
    )
    return engine


def _synthetic_plan(*, materialize, compile_jobs=lambda _c, _d: ()):
    return Plan(
        contract=contract(),
        query=Query(4),
        _compile_jobs=compile_jobs,
        _memory_requirements=lambda _c, _d: MemoryRequirements(),
        _materialize=materialize,
    )


def _cuda_device() -> torch.device:
    require_b12x()
    return torch.device("cuda", torch.cuda.current_device())


def _make_fake_triton_kernel(program: ProgramKey):
    from triton.compiler.compiler import CompiledKernel

    class FakeCompiledKernel(CompiledKernel):
        def __init__(self, key: ProgramKey):
            self.hash = key.key
            self.name = key.name
            self.module = None
            self.function = None
            self.metadata_group = {}
            self.init_calls = 0
            self.__b12x_programs__ = (key,)

        def __del__(self):
            pass

        def _init_handles(self):
            from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen

            if self.module is None:
                raise_if_kernel_resolution_frozen(
                    "Triton compiled module load", cache_key=self.hash
                )
                self.init_calls += 1
                self.module = object()

        def __getitem__(self, grid):
            self._init_handles()
            return lambda *args, **kwargs: (grid, args, kwargs)

    return FakeCompiledKernel(program)


def test_preparation_session_structurally_loads_deferred_and_triton_carriers(
    tmp_path, monkeypatch
):
    """PreparationSession loads deferred CuTe/Triton and CompiledKernel carriers even without materialize calling load_programs."""
    cute_key = ProgramKey("cute", "a" * 64, "synthetic_cute")
    triton_key = ProgramKey("triton", "b" * 64, "synthetic_triton")
    lazy_triton_key = ProgramKey("triton", "c" * 64, "synthetic_lazy_triton")

    cute_exec = CompiledCuTeProgram(lambda x: x + 10, cute_key)
    triton_kernel = _make_fake_triton_kernel(triton_key)
    lazy_triton_kernel = _make_fake_triton_kernel(lazy_triton_key)

    deferred_cute = DeferredCuTeKernel(cute_key, ("synthetic", "cute"))
    deferred_triton = DeferredTritonKernel(
        triton_key, SimpleNamespace(name=triton_key.name)
    )

    monkeypatch.setattr(
        compiler,
        "_memory_cache_get",
        lambda key: cute_exec if key == ("synthetic", "cute") else None,
    )
    monkeypatch.setattr(
        deferred_triton,
        "_load",
        lambda: (
            setattr(deferred_triton, "_resolved", triton_kernel),
            compile_plan.record_program(triton_key, triton_kernel),
            triton_kernel,
        )[-1],
    )

    @dataclass
    class UnannotatedState:
        # Deliberately omits __b12x_dependencies__ to exercise structural dataclass walk.
        programs: dict[str, object]
        lazy: object | None = None
        tensor: torch.Tensor = torch.zeros(1)

        def prime(self):
            self.lazy = lazy_triton_kernel

    @dataclass(frozen=True)
    class ExplicitCarrierState:
        cute_prog: object
        unrelated_runtime: object

        @property
        def __b12x_dependencies__(self):
            return (self.cute_prog,)

    # 1. Dataclass state without __b12x_dependencies__ + lazy bind-time kernel.
    plan_a = _synthetic_plan(
        materialize=lambda _sel, _dev: UnannotatedState(
            programs={"cute": deferred_cute, "triton": deferred_triton}
        )
    )
    # 2. Explicit __b12x_dependencies__ state whose unrelated runtime holds an
    #    unloaded kernel that must NOT be walked.
    untouched = _make_fake_triton_kernel(ProgramKey("triton", "d" * 64, "untouched"))
    plan_b = _synthetic_plan(
        materialize=lambda _sel, _dev: ExplicitCarrierState(
            cute_prog=deferred_cute,
            unrelated_runtime=SimpleNamespace(other=untouched),
        )
    )

    def prepare_a(state):
        state.prime()
        return PreparedCall(run=lambda: None)

    with _cpu_session(
        tmp_path, autotune=False, prime=False, compile_workers=0
    ) as engine:
        engine.prepare(
            (
                plan_a.request(name="unannotated", prepare_call=prepare_a),
                plan_b.request(
                    name="explicit",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        assert deferred_cute._resolved is cute_exec
        assert triton_kernel.module is not None and triton_kernel.init_calls == 1
        assert (
            lazy_triton_kernel.module is not None and lazy_triton_kernel.init_calls == 1
        )
        assert untouched.module is None

        # Frozen execution must never consult the loader or initialize handles.
        monkeypatch.setattr(
            compiler,
            "_memory_cache_get",
            lambda _key: (_ for _ in ()).throw(
                AssertionError("frozen execution consulted compiler memory cache")
            ),
        )
        engine.freeze()
        assert deferred_cute(32) == 42
        assert triton_kernel[(1,)](1) == ((1,), (1,), {})
        assert lazy_triton_kernel[(2,)](2) == ((2,), (2,), {})


def test_preparation_session_rejects_unloaded_triton_kernel_hidden_in_closure(
    tmp_path,
):
    """Unreachable unloaded Triton kernels recorded in retained fail loudly before freeze."""
    hidden_key = ProgramKey("triton", "e" * 64, "hidden_closure_kernel")
    hidden_kernel = _make_fake_triton_kernel(hidden_key)

    def materialize(_sel, _dev):
        # Simulate Triton JIT warmup recording the CompiledKernel into retained
        # without loading handles and hiding it inside an unannotated closure.
        compile_plan.record_program(hidden_key, hidden_kernel)
        return lambda: hidden_kernel[(1,)]()

    plan = _synthetic_plan(materialize=materialize)
    with _cpu_session(
        tmp_path, autotune=False, prime=False, compile_workers=0
    ) as engine:
        with pytest.raises(RuntimeError, match="preparation left unloaded programs"):
            engine.prepare(
                (
                    plan.request(
                        name="hidden",
                        prepare_call=lambda _s: PreparedCall(run=lambda: None),
                    ),
                )
            )


def test_load_materialized_programs_skips_metadata_tensors_and_cycles():
    key = ProgramKey("cute", "1" * 64, "resident")
    prog = CompiledCuTeProgram(lambda: 7, key)
    triton_key = ProgramKey("triton", "2" * 64, "triton_k")
    tk = _make_fake_triton_kernel(triton_key)

    @dataclass
    class CyclicState:
        prog: object
        triton_k: object
        bundle: ProgramBundle
        meta: FrozenMapping
        tensor: torch.Tensor
        dtype: torch.dtype
        other_plan: Plan
        self_ref: object = None

    unrelated_plan = _synthetic_plan(materialize=lambda _s, _d: None)
    state = CyclicState(
        prog=attach_programs(lambda: None, prog),
        triton_k=tk,
        bundle=ProgramBundle((ProgramKey("cute", "f" * 64, "meta_only"),)),
        meta=FrozenMapping({"x": 1}),
        tensor=torch.empty((2,), dtype=torch.float32),
        dtype=torch.bfloat16,
        other_plan=unrelated_plan,
    )
    state.self_ref = state

    with compile_plan.retain_compiled_programs() as retained:
        assert load_materialized_programs(state) is state
        assert tk.module is not None and tk.init_calls == 1
        assert id(prog) in retained.owners
        assert id(tk) in retained.owners

    # Direct load_programs must keep its strict rejection of metadata-only ProgramBundle.
    with pytest.raises(TypeError, match="no explicit dependencies"):
        load_programs(ProgramBundle((ProgramKey("cute", "f" * 64, "meta_only"),)))


def test_load_materialized_programs_honors_dependencies_ahead_of_module_skip_lists():
    """Explicit __b12x_dependencies__ takes precedence over skipped module prefixes/suffixes."""
    cute_key = ProgramKey("cute", "6" * 64, "prep_module_carrier")
    triton_key = ProgramKey("triton", "7" * 64, "torch_module_carrier")
    cute_prog = CompiledCuTeProgram(lambda: 1, cute_key)
    triton_kernel = _make_fake_triton_kernel(triton_key)

    class PrepModuleCarrier:
        __module__ = "b12x.preparation.types"

        @property
        def __b12x_dependencies__(self):
            return (cute_prog,)

    class TorchModuleCarrier:
        __module__ = "torch.custom_carrier"

        @property
        def __b12x_dependencies__(self):
            return (triton_kernel,)

    with compile_plan.retain_compiled_programs() as retained:
        load_materialized_programs((PrepModuleCarrier(), TorchModuleCarrier()))
        assert id(cute_prog) in retained.owners
        assert id(triton_kernel) in retained.owners
        assert triton_kernel.module is not None and triton_kernel.init_calls == 1


def test_planning_artifacts_checks_b12x_dependencies_ahead_of_container_walk():
    """_planning_artifacts follows __b12x_dependencies__ before tuple/list iteration."""
    from typing import NamedTuple

    inner_key = ProgramKey("cute", "8" * 64, "inner_deferred")
    ignored_key = ProgramKey("cute", "9" * 64, "ignored_tuple_slot")
    inner_deferred = DeferredCuTeKernel(inner_key, ("inner",))
    ignored_deferred = DeferredCuTeKernel(ignored_key, ("ignored",))

    class CustomTupleCarrier(NamedTuple):
        primary: object
        secondary: object

        @property
        def __b12x_dependencies__(self):
            return (self.primary,)

    carrier = CustomTupleCarrier(inner_deferred, ignored_deferred)
    assert list(compile_plan._planning_artifacts(carrier)) == [inner_key]


def test_preparation_session_rejects_cached_deferred_cute_and_in_process_triton_hits(
    tmp_path, monkeypatch
):
    """Cached DeferredCuTeKernel and compile_in_process Triton hits hidden in closures fail loudly."""
    from b12x._lib.compile_pool import CompilationPlan, CompileJob
    from b12x._lib.program_cache import program_cache
    from b12x.preparation import session as session_module

    # 1. Process-scoped @program_cache hit populated during describe_compilation
    #    returning an unresolved DeferredCuTeKernel hidden inside a closure.
    cute_key = ProgramKey("cute", "a1" * 32, "cached_deferred_cute")
    deferred_cute = DeferredCuTeKernel(cute_key, ("cached", "deferred"))

    @program_cache
    def cached_cute_factory(tag):
        return deferred_cute

    # Populate process cache (simulating describe_compilation under compile_workers >= 1).
    assert cached_cute_factory("k") is deferred_cute

    plan_cute = _synthetic_plan(
        materialize=lambda _sel, _dev: (lambda fn=cached_cute_factory("k"): fn()),
    )
    with _cpu_session(
        tmp_path / "cute", autotune=False, prime=False, compile_workers=0
    ) as engine:
        with pytest.raises(RuntimeError, match="preparation left unloaded programs"):
            engine.prepare(
                (
                    plan_cute.request(
                        name="cached-deferred-cute",
                        prepare_call=lambda _s: PreparedCall(run=lambda: None),
                    ),
                )
            )

    # 2. PreparationProgramCache hit populated by compile_in_process (compile_workers=0)
    #    returning a Triton CompiledKernel(module=None) hidden inside a closure.
    triton_key = ProgramKey("triton", "b2" * 32, "cached_in_process_triton")
    unloaded_triton = _make_fake_triton_kernel(triton_key)

    @program_cache(scope="preparation")
    def cached_triton_factory(tag):
        return unloaded_triton

    job = CompileJob.create("synthetic.triton:compile", "k")
    monkeypatch.setattr(
        session_module,
        "describe_compilation",
        lambda _job: CompilationPlan(_job, (triton_key,)),
    )
    available = set()
    monkeypatch.setattr(
        session_module,
        "compiled_program_available",
        lambda program: program in available,
    )

    def fake_compile_in_process(plans):
        # Runs inside session._program_cache.activate() outside retain_compiled_programs().
        cached_triton_factory("k")
        for item in plans:
            available.update(item.programs)

    monkeypatch.setattr(session_module, "compile_in_process", fake_compile_in_process)

    plan_triton = _synthetic_plan(
        compile_jobs=lambda _c, _d: (job,),
        materialize=lambda _sel, _dev: (lambda k=cached_triton_factory("k"): k[(1,)]()),
    )
    with _cpu_session(
        tmp_path / "triton", autotune=True, prime=False, compile_workers=0
    ) as engine:
        with pytest.raises(RuntimeError, match="preparation left unloaded programs"):
            engine.prepare(
                (
                    plan_triton.request(
                        name="cached-triton",
                        prepare_call=lambda _s: PreparedCall(run=lambda: None),
                        benchmark_call=lambda _s: PreparedCall(run=lambda: None),
                    ),
                )
            )

    # 3. Plain dict hit (outside @program_cache) returning a live DeferredCuTeKernel
    #    whose ProgramKey is in expected.
    plain_key = ProgramKey("cute", "c3" * 32, "plain_dict_deferred_cute")
    plain_deferred = DeferredCuTeKernel(plain_key, ("plain", "dict"))
    plain_dict = {"k": plain_deferred}
    plain_job = CompileJob.create("synthetic.plain:compile", "k")
    monkeypatch.setattr(
        session_module,
        "describe_compilation",
        lambda _job: CompilationPlan(_job, (plain_key,)),
    )
    monkeypatch.setattr(
        session_module,
        "compiled_program_available",
        lambda program: program == plain_key,
    )
    plan_plain = _synthetic_plan(
        compile_jobs=lambda _c, _d: (plain_job,),
        materialize=lambda _sel, _dev: (lambda fn=plain_dict["k"]: fn()),
    )
    with _cpu_session(
        tmp_path / "plain", autotune=True, prime=False, compile_workers=0
    ) as engine:
        with pytest.raises(RuntimeError, match="preparation left unloaded programs"):
            engine.prepare(
                (
                    plan_plain.request(
                        name="plain-dict-deferred",
                        prepare_call=lambda _s: PreparedCall(run=lambda: None),
                        benchmark_call=lambda _s: PreparedCall(run=lambda: None),
                    ),
                )
            )


def test_ep_moe_direct_topk_routes_gates_unsupported_weight_layouts():
    """ep_moe disables direct_topk_routes for modelopt/trellis_t256 at num_tokens <= 8."""
    from b12x.moe.ep_moe import _preparation as ep_prep

    assert ep_prep._direct_topk_routes(4, "int32", "packed") is True
    assert ep_prep._direct_topk_routes(8, "int64", "packed") is True
    assert ep_prep._direct_topk_routes(8, "int32", "iq2_xs") is True
    assert ep_prep._direct_topk_routes(8, "int32", "iq2_xxs") is True
    assert ep_prep._direct_topk_routes(8, "int32", "q8_0") is True
    assert ep_prep._direct_topk_routes(9, "int32", "packed") is False
    assert ep_prep._direct_topk_routes(4, "int32", "modelopt") is False
    assert ep_prep._direct_topk_routes(4, "int64", "modelopt") is False
    assert ep_prep._direct_topk_routes(4, "int32", "trellis_t256") is False


def test_ep_moe_materialize_layout_pads_modelopt_cache2_for_small_m_under_larger_capacity(
    monkeypatch,
):
    """Single-plan modelopt EP scratch covers 256-aligned cache2 when binding m <= 8 under max_tokens > 8."""
    from b12x.moe.ep_moe import _impl as ep_impl
    from b12x.moe.fused_moe._impl import plan_b12x_fp4_moe_weights
    from b12x.moe._shared.kernels.w4a16.host import plan_w4a16_buffers

    monkeypatch.setattr(ep_impl, "get_active_sm_count", lambda _device: 120)
    modelopt_plan = plan_b12x_fp4_moe_weights(
        quant_modes=("nvfp4", "w4a16"),
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=3,
        hidden_size=128,
        intermediate_size=128,
        w13_layout="w13",
    )
    assert modelopt_plan.w4a16_weight_layout == "modelopt"

    packed_plan = plan_b12x_fp4_moe_weights(
        quant_modes="w4a16",
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=3,
        hidden_size=128,
        intermediate_size=128,
        w13_layout="w13",
    )
    assert packed_plan.w4a16_weight_layout == "packed"

    def _cache2_elements(weight_plan, max_tokens: int, num_topk: int = 2) -> int:
        layout = ep_impl._materialize_layout(
            ep_impl.EPMoEScratchCaps(
                max_tokens=max_tokens,
                num_topk=num_topk,
                global_num_experts=7,
                device="cpu",
                weight_plan=weight_plan,
            )
        )
        return {spec.name: spec.elements for spec in layout._layout}[
            "intermediate_cache2"
        ]

    # max_tokens=12, intermediate_size=128: unaligned 12*2*128=3072 < small-M 8*2*256=4096.
    elems_12 = _cache2_elements(modelopt_plan, max_tokens=12)
    assert elems_12 == 8 * 2 * 256
    fake_prepared = SimpleNamespace(
        num_experts=3,
        intermediate_size=128,
        hidden_size=128,
        is_gated=True,
        weight_layout="modelopt",
    )
    for runtime_m in (1, 4, 8, 12):
        buf_plan = plan_w4a16_buffers(
            fake_prepared,
            m=runtime_m,
            topk=2,
            route_num_experts=7,
            sms=120,
            dtype=torch.bfloat16,
            weight_layout="modelopt",
        )
        assert elems_12 >= buf_plan.intermediate_cache2_elements

    # max_tokens <= 8 pads to max_tokens * topk * 256; max_tokens=24 needs no extra pad.
    assert _cache2_elements(modelopt_plan, max_tokens=4) == 4 * 2 * 256
    assert _cache2_elements(modelopt_plan, max_tokens=24) == 24 * 2 * 128
    assert _cache2_elements(packed_plan, max_tokens=12) == 12 * 2 * 128


def test_resident_program_overwrite_and_gc_preserves_live_owner_residency(
    monkeypatch,
):
    """Overwriting and GC'ing a duplicate executable does not break require_resident=True."""
    cute_key = ProgramKey("cute", "d1" * 32, "resident_cute_dup")
    triton_key = ProgramKey("triton", "d2" * 32, "resident_triton_dup")

    # 1. CompiledCuTeProgram alive in a producer's retained scope survives a
    #    transient duplicate overwriting _RESIDENT_PROGRAMS[cute_key] and GC'ing.
    prog_live = CompiledCuTeProgram(lambda x: x + 1, cute_key)
    with compile_plan.retain_compiled_programs() as producer_retained:
        compile_plan.record_program(cute_key, prog_live)

        def _overwrite_and_drop_cute():
            transient = CompiledCuTeProgram(lambda x: x + 2, cute_key)
            assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is transient

        _overwrite_and_drop_cute()
        gc.collect()
        assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is None

        # Dependency consumer scope (empty owners) sees the live producer owner.
        consumer_retained = compile_plan._RetainedPrograms()
        assert (
            compile_plan.unloaded_retained_programs(
                consumer_retained,
                programs=(cute_key,),
                require_resident=True,
            )
            == ()
        )
        assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is prog_live

        # Same when prog_live is only in the current retained scope.
        _overwrite_and_drop_cute()
        gc.collect()
        assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is None
        assert (
            compile_plan.unloaded_retained_programs(
                producer_retained,
                programs=(cute_key,),
                require_resident=True,
            )
            == ()
        )
        assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is prog_live

        # load_programs(CompiledCuTeProgram) also re-registers _RESIDENT_PROGRAMS.
        _overwrite_and_drop_cute()
        gc.collect()
        assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is None
        load_programs(prog_live)
        assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is prog_live

        # DeferredCuTeKernel._load() memory-cache hit restores _RESIDENT_PROGRAMS.
        _overwrite_and_drop_cute()
        gc.collect()
        assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is None
        mem_key = ("resident", "restore", cute_key.key)
        deferred = DeferredCuTeKernel(cute_key, mem_key)
        monkeypatch.setattr(
            compiler,
            "_memory_cache_get",
            lambda key: prog_live if key == mem_key else None,
        )
        assert deferred._load() is prog_live
        assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is prog_live

        # compiler.compile() memory-cache hit also restores _RESIDENT_PROGRAMS.
        _overwrite_and_drop_cute()
        gc.collect()
        assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is None
        monkeypatch.setattr(
            compiler,
            "_compile_memory_cache_key",
            lambda *_args, **_kwargs: mem_key,
        )
        assert compiler.compile(lambda: None) is prog_live
        assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is prog_live

    # Once no retained scope holds prog_live and _RESIDENT_PROGRAMS is empty,
    # require_resident=True still rejects the missing program.
    del producer_retained
    _transient_prog = CompiledCuTeProgram(lambda x: x + 3, cute_key)
    del _transient_prog
    gc.collect()
    assert compile_plan._RESIDENT_PROGRAMS.get(cute_key) is None
    missing_cute = compile_plan.unloaded_retained_programs(
        compile_plan._RetainedPrograms(),
        programs=(cute_key,),
        require_resident=True,
    )
    assert missing_cute == (f"cute:{cute_key.name} (not resident)",)

    # 2. Loaded Triton CompiledKernel alive in a retained scope similarly
    #    survives a duplicate overwriting _RESIDENT_PROGRAMS[triton_key] and GC'ing.
    triton_live = _make_fake_triton_kernel(triton_key)
    with compile_plan.retain_compiled_programs() as triton_retained:
        load_programs(triton_live)
        assert triton_live.module is not None
        assert compile_plan._RESIDENT_PROGRAMS.get(triton_key) is triton_live

        def _overwrite_and_drop_triton():
            transient = _make_fake_triton_kernel(triton_key)
            transient._init_handles()
            compile_plan._RESIDENT_PROGRAMS[triton_key] = transient

        _overwrite_and_drop_triton()
        gc.collect()
        assert compile_plan._RESIDENT_PROGRAMS.get(triton_key) is None
        assert (
            compile_plan.unloaded_retained_programs(
                compile_plan._RetainedPrograms(),
                programs=(triton_key,),
                require_resident=True,
            )
            == ()
        )
        assert compile_plan._RESIDENT_PROGRAMS.get(triton_key) is triton_live
        del triton_retained


def test_retain_program_carriers_walks_dataclass_without_dependencies_and_cleans_live_index(
    tmp_path,
):
    """Dataclass @program_cache values without __b12x_dependencies__ are retained, and live indices prune on load/GC."""
    from b12x._lib.program_cache import program_cache

    @dataclass(frozen=True)
    class DataclassCarrierWithoutDeps:
        kernel: object
        tag: str

        @property
        def __b12x_programs__(self):
            return self.kernel.__b12x_programs__

    dc_key = ProgramKey("cute", "e1" * 32, "dataclass_cached_deferred")
    dc_deferred = DeferredCuTeKernel(dc_key, ("dc", "deferred"))
    assert dc_key in compile_plan._LIVE_DEFERRED_KERNELS

    @program_cache
    def cached_dataclass_factory(tag):
        return DataclassCarrierWithoutDeps(kernel=dc_deferred, tag=tag)

    try:
        # Populate process cache outside retain_compiled_programs().
        assert cached_dataclass_factory("v1").kernel is dc_deferred

        plan_dc = _synthetic_plan(
            materialize=lambda _sel, _dev: (
                lambda holder=cached_dataclass_factory("v1"): holder.kernel()
            )
        )
        with _cpu_session(
            tmp_path / "dc", autotune=False, prime=False, compile_workers=0
        ) as engine:
            with pytest.raises(
                RuntimeError, match="preparation left unloaded programs"
            ):
                engine.prepare(
                    (
                        plan_dc.request(
                            name="cached-dataclass-deferred",
                            prepare_call=lambda _s: PreparedCall(run=lambda: None),
                        ),
                    )
                )
    finally:
        cached_dataclass_factory.cache_clear()

    # Verify _LIVE_DEFERRED_KERNELS and _LIVE_TRITON_KERNELS prune empty buckets on GC/load.
    gc_key = ProgramKey("cute", "e2" * 32, "gc_pruned_deferred")

    def _create_and_drop_deferred():
        d = DeferredCuTeKernel(gc_key, ("gc", "pruned"))
        assert gc_key in compile_plan._LIVE_DEFERRED_KERNELS
        return id(d)

    _create_and_drop_deferred()
    gc.collect()
    assert gc_key not in compile_plan._LIVE_DEFERRED_KERNELS

    tk_key = ProgramKey("triton", "e3" * 32, "load_pruned_triton")
    tk = _make_fake_triton_kernel(tk_key)
    compile_plan._track_live_kernel(compile_plan._LIVE_TRITON_KERNELS, tk_key, tk)
    assert tk_key in compile_plan._LIVE_TRITON_KERNELS
    load_programs(tk)
    assert tk_key not in compile_plan._LIVE_TRITON_KERNELS


def test_all_registered_b12x_ops_and_comm_owners_expose_load_programs_carriers(
    monkeypatch,
):
    """Verify every registered b12x._OPS package plus comm.pcie/_owner & comm.roce carriers on CPU."""
    import b12x
    from b12x._api import _OPS, _OP_MODULE_OVERRIDES

    seen = set()
    for qualname in _OPS:
        if qualname in seen:
            continue
        seen.add(qualname)
        mod_path = _OP_MODULE_OVERRIDES.get(qualname, qualname)
        mod = importlib.import_module(f"b12x.{mod_path}")
        assert mod.META.qualname == qualname

    # Verify comm.pcie/_owner_preparation and comm.roce/_preparation materialize()
    # invoke load_programs(...) and expose __b12x_dependencies__ on their states.
    from b12x.comm.pcie import _owner_preparation as owner_prep
    from b12x.comm.roce import _preparation as roce_prep

    pcie_key = ProgramKey("cute", "3" * 64, "pcie_owner")
    pcie_prog = CompiledCuTeProgram(lambda: None, pcie_key)
    pcie_launcher = attach_programs(lambda: None, pcie_prog)
    owner_state = owner_prep._OwnerState(
        query=SimpleNamespace(),
        runtime=SimpleNamespace(unrelated=object()),
        launchers=(pcie_launcher, None),
    )
    with compile_plan.retain_compiled_programs() as retained:
        load_materialized_programs(owner_state)
        assert id(pcie_prog) in retained.owners

    roce_key = ProgramKey("cute", "4" * 64, "roce_gather")
    roce_prog = CompiledCuTeProgram(lambda: None, roce_key)
    roce_launcher = attach_programs(lambda: None, roce_prog)
    roce_state = roce_prep._PreparedRoce(
        runtime=SimpleNamespace(unrelated=object()),
        reduce_launchers={torch.bfloat16: roce_launcher},
        gather_launcher=roce_launcher,
        twoshot_launchers={},
    )
    with compile_plan.retain_compiled_programs() as retained:
        load_materialized_programs(roce_state)
        assert id(roce_prog) in retained.owners

    # Also verify _W4A16FC2DirectLaunch NamedTuple loads cleanly despite torch.dtype field.
    from b12x.moe._shared.kernels.w4a16.kernel.types import _W4A16FC2DirectLaunch

    fc2_key = ProgramKey("cute", "5" * 64, "fc2_direct")
    fc2_prog = CompiledCuTeProgram(lambda: None, fc2_key)
    fc2_launch = _W4A16FC2DirectLaunch(
        compiled=fc2_prog,
        grid_x=1,
        hidden_size=128,
        intermediate_size=128,
        num_experts=8,
        topk_ids_dtype=torch.int32,
    )
    with compile_plan.retain_compiled_programs() as retained:
        load_programs(fc2_launch)
        assert id(fc2_prog) in retained.owners


def test_paged_decode_graph_frozen_capture_without_prime(tmp_path):
    """attention.paged (Triton graph_replay.py + CuTe forward/merge) captures under session.freeze() with prime=False."""
    device = _cuda_device()
    from b12x.attention import paged
    from b12x.attention.paged.reference import paged_attention_reference
    from b12x.testing.reference.paged_attention_helpers import make_paged_inputs

    torch.manual_seed(20261220)
    batch = 2
    num_q_heads, num_kv_heads, head_dim, page_size = 16, 4, 128, 64
    q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q = make_paged_inputs(
        q_seqlens=[1] * batch,
        cache_seqlens=[256, 384],
        page_size=page_size,
        q_heads=num_q_heads,
        kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        dtype=torch.bfloat16,
        seed=20261220,
    )
    output = torch.full(
        (q.shape[0], q.shape[1], v_cache.shape[3]),
        float("nan"),
        dtype=q.dtype,
        device=device,
    )
    caps = paged.Caps(
        device=device,
        mode="decode",
        dtype=q.dtype,
        kv_dtype=k_cache.dtype,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_total_q=q.shape[0],
        max_batch=batch,
        max_page_table_width=page_table.shape[1],
        max_work_items=2048,
        max_partial_rows=2048,
        num_cache_pages=k_cache.shape[0],
        use_cuda_graph=True,
    )
    declaration = paged.plan(
        caps,
        invocation=paged.invocation_from_tensors(
            caps,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            output=output,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        ),
    )

    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:

        def prepare_call(state):
            (spec,) = state.scratch_plan.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            bound = state.bind(
                scratch=scratch,
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                output=output,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                active_total_q=int(q.shape[0]),
            )
            return PreparedCall(
                run=lambda: state.run(bound), output=output, owners=(scratch, bound)
            )

        with session.prepare(
            (declaration.request(name="paged-decode-graph", prepare_call=prepare_call),)
        ):
            session.freeze()
            (spec,) = declaration.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = paged.bind(
                declaration,
                scratch=scratch,
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                output=output,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                active_total_q=int(q.shape[0]),
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    paged.run(binding=binding)
                output.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    ref, _ = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        causal=True,
    )
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, ref, rtol=2e-2, atol=2e-2)


def test_mxfp6_dense_frozen_capture_without_prime(tmp_path):
    """quantization.mxfp6 captures under session.freeze() with prime=False."""
    device = _cuda_device()
    import b12x.quantization.mxfp6.fp6_dense_op  # noqa: F401
    from b12x.quantization.mxfp6 import Mxfp6DenseQuery, plan as mxfp6_plan
    from b12x.quantization.mxfp6.fp6_dense_weights import (
        _DENSE_PER_ROW_GS,
        dense_fp6_linear,
        quantize_dense_weight_to_fp6,
    )

    torch.manual_seed(20261221)
    m, n, k = 32, 256, 256
    w = quantize_dense_weight_to_fp6(
        torch.randn(n, k, dtype=torch.bfloat16, device=device)
    )
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    ref = dense_fp6_linear(x, w)

    declaration = mxfp6_plan(
        Mxfp6DenseQuery(
            max_tokens=m,
            in_features=w.in_features,
            out_features=w.out_features,
            weight_format=w.fmt,
            activation_format=w.act_fmt,
            weight_storage="expanded",
            global_scale_kind="multiplier",
            output_mode="functional",
            per_row_global_scale=_DENSE_PER_ROW_GS,
        )
    )
    expanded_w = w.expanded_weight()
    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:
        with session.prepare(
            (
                declaration.request(
                    name="mxfp6-dense",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            x, expanded_w, w.scale_storage, w.global_scale
                        )
                    ),
                ),
            )
        ):
            session.freeze()
            out_holder: list[torch.Tensor] = []
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    out = torch.ops.b12x.fp6_dense_linear(
                        x,
                        expanded_w,
                        w.scale_storage,
                        w.global_scale,
                        w.fmt,
                        w.out_features,
                        w.in_features,
                        declaration.handle,
                        w.act_fmt,
                    )
                    out_holder.append(out)
                out_holder[0].fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    got = out_holder[0]
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)


def test_mhc_post_pre_frozen_capture_without_prime(tmp_path):
    """norm.mhc captures under session.freeze() with prime=False."""
    device = _cuda_device()
    from b12x.norm import mhc
    from b12x.norm.mhc import _impl as mhc_impl
    from b12x.testing.mhc import make_inputs, post_reference, pre_reference

    tokens, hidden = 4, 4096
    residual, x, fn, scale, bias = make_inputs(
        tokens=tokens, hidden_size=hidden, seed=20261222, device=device
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
    )
    prev_post = prev_post.contiguous()
    prev_comb = prev_comb.contiguous()
    ref_out = post_reference(x, residual, prev_post, prev_comb)
    ref_y, ref_post, ref_comb = pre_reference(
        ref_out, fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
    )

    declaration = mhc.plan(
        mhc.Caps(
            device=device,
            max_tokens=tokens,
            hidden_size=hidden,
            split_k=hidden // 64,
        ),
        invocation=FrozenMapping(
            {
                "operation": "post_pre",
                "output_mode": "provided",
                "has_norm_weight": False,
                "rms_eps": 1e-6,
                "hc_eps": 1e-6,
                "sinkhorn_iters": 20,
                "norm_eps": 0.0,
            }
        ),
    )
    out = torch.full(
        (tokens, 4, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    post = torch.full((tokens, 4), float("nan"), dtype=torch.float32, device=device)
    comb = torch.full((tokens, 4, 4), float("nan"), dtype=torch.float32, device=device)
    y = torch.full((tokens, hidden), float("nan"), dtype=torch.bfloat16, device=device)

    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:

        def prepare_call(state):
            (spec,) = state.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            bound = state.bind(
                scratch=scratch, tokens=tokens, out=out, post=post, comb=comb, y=y
            )
            return PreparedCall(
                run=lambda: mhc_impl._b12x_mhc_post_pre_impl(
                    x,
                    residual,
                    prev_post,
                    prev_comb,
                    fn,
                    scale,
                    bias,
                    rms_eps=1e-6,
                    hc_eps=1e-6,
                    sinkhorn_iters=20,
                    _state=state,
                    binding=bound,
                ),
                owners=(scratch, bound),
            )

        with session.prepare(
            (declaration.request(name="mhc-post-pre", prepare_call=prepare_call),)
        ):
            session.freeze()
            (spec,) = declaration.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = mhc.bind(
                declaration,
                scratch=scratch,
                tokens=tokens,
                out=out,
                post=post,
                comb=comb,
                y=y,
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    mhc.run_post_pre(
                        x,
                        residual,
                        prev_post,
                        prev_comb,
                        fn,
                        scale,
                        bias,
                        rms_eps=1e-6,
                        hc_eps=1e-6,
                        sinkhorn_iters=20,
                        binding=binding,
                    )
                for tensor in (out, post, comb, y):
                    tensor.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    assert torch.isfinite(out).all() and torch.isfinite(y).all()
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(y, ref_y, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(post, ref_post, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(comb, ref_comb, rtol=2e-2, atol=2e-2)


def test_sparse_mla_decode_lse_frozen_capture_without_prime(tmp_path):
    """attention.sparse_mla decode with return_lse=True (Triton _split_decode_final_lse_kernel + CuTe) captures under session.freeze() with prime=False."""
    device = _cuda_device()
    from b12x.attention import sparse_mla
    from b12x.attention._shared.mla.reference import (
        pack_mla_kv_cache_reference,
        sparse_mla_reference,
    )

    torch.manual_seed(20261223)
    rows, heads, cache_tokens, width = 2, 16, 1024, 512
    nope_dim, rope_dim = 512, 64
    head_dim = nope_dim + rope_dim
    sm_scale = head_dim**-0.5
    k_nope = (
        torch.randn(cache_tokens, nope_dim, device=device, dtype=torch.bfloat16) / 4
    )
    k_rope = (
        torch.randn(cache_tokens, rope_dim, device=device, dtype=torch.bfloat16) / 4
    )
    kv_cache = pack_mla_kv_cache_reference(k_nope, k_rope)
    q_all = torch.randn(rows, heads, head_dim, device=device, dtype=torch.bfloat16) / 4
    selected = torch.stack(
        [
            torch.randperm(cache_tokens, device=device)[:width].sort().values
            for _ in range(rows)
        ]
    ).to(torch.int32)
    cache_seqlens = torch.full((rows,), cache_tokens, dtype=torch.int32, device=device)
    active = torch.full((rows,), width, dtype=torch.int32, device=device)

    declaration = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=sm_scale,
            kv_dtype=torch.uint8,
            return_lse=True,
        )
    )
    prepared_holder: list[object] = []
    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:

        def prepare_call(state):
            (spec,) = state.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            bound = state.bind(
                scratch=scratch,
                q=q_all,
                kv_cache=kv_cache,
                selected_indices=selected,
                cache_seqlens_int32=cache_seqlens,
                nsa_cache_seqlens_int32=active,
            )
            state.prime(bound, kv_cache=kv_cache)
            prepared_holder.append(state.prepared)
            return PreparedCall(
                run=lambda: state.run(bound, kv_cache=kv_cache),
                owners=(scratch, bound),
            )

        with session.prepare(
            (declaration.request(name="sparse-mla-lse", prepare_call=prepare_call),)
        ):
            # Confirm the live Triton split-LSE kernel was resolved and loaded before freeze.
            assert prepared_holder and prepared_holder[0].lse_program is not None
            assert prepared_holder[0].lse_program.module is not None
            session.freeze()
            (spec,) = declaration.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = sparse_mla.bind(
                declaration,
                scratch=scratch,
                q=q_all,
                kv_cache=kv_cache,
                selected_indices=selected,
                cache_lengths=cache_seqlens,
                selected_lengths=active,
            )
            out_holder: list[object] = []
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    out_holder.append(sparse_mla.run(binding))
                out, lse = out_holder[0]
                out.fill_(float("nan"))
                lse.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    out, lse = out_holder[0]
    ref = sparse_mla_reference(
        q_all=q_all,
        kv_cache=kv_cache,
        page_table_1=selected,
        active_token_counts=active,
        sm_scale=sm_scale,
        v_head_dim=nope_dim,
    )
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    torch.testing.assert_close(
        out.float(), ref.to(out.dtype).float(), rtol=5e-2, atol=5e-2
    )


def test_dense_mla_frozen_capture_without_prime(tmp_path):
    """attention.dense_mla captures under session.freeze() with prime=False."""
    device = _cuda_device()
    from b12x.attention import dense_mla

    torch.manual_seed(20261224)
    batch, heads, page_size, pages = 2, 8, 16, 12
    qk_dim, value_dim = 576, 512
    q = (torch.randn(batch, heads, qk_dim, device=device) * 0.1).to(torch.bfloat16)
    kv_cache = (torch.randn(pages, page_size, qk_dim, device=device) * 0.1).to(
        torch.bfloat16
    )
    page_table = torch.tensor(
        [[0, 2, 4, 6], [1, 3, 5, 7]], dtype=torch.int32, device=device
    )
    cache_seqlens = torch.tensor([32, 48], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
    output = torch.full(
        (batch, heads, value_dim), float("nan"), dtype=torch.bfloat16, device=device
    )
    caps = dense_mla.Caps(
        device=device,
        mode="decode",
        kv_dtype=torch.bfloat16,
        num_q_heads=heads,
        page_size=page_size,
        max_total_q=batch,
        max_batch=batch,
        max_cache_tokens=64,
        max_page_table_width=page_table.shape[1],
        num_cache_pages=pages,
    )
    declaration = dense_mla.plan(caps)

    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:

        def prepare_call(state):
            (spec,) = state.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            bound = state.bind(
                scratch=scratch,
                q=q,
                kv_cache=kv_cache,
                output=output,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )
            state.prime(bound)
            return PreparedCall(
                run=lambda: state.run(bound), output=output, owners=(scratch, bound)
            )

        with session.prepare(
            (declaration.request(name="dense-mla", prepare_call=prepare_call),)
        ):
            session.freeze()
            (spec,) = declaration.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = dense_mla.bind(
                declaration,
                scratch=scratch,
                q=q,
                kv_cache=kv_cache,
                output=output,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    dense_mla.run(binding=binding)
                output.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    ref, _ = dense_mla.reference(
        q,
        kv_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
    )
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.float(), ref.float(), rtol=2e-2, atol=2e-2)


def test_kda_segment_and_gdn_prefill_frozen_capture_without_prime(tmp_path):
    """sequence.kda_prefill.segment and sequence.gdn_prefill capture under session.freeze() with prime=False."""
    device = _cuda_device()
    from b12x.sequence import gdn_prefill, kda_prefill

    torch.manual_seed(20261225)
    tokens, heads, gdn_key_heads, head_dim = 128, 4, 2, 128

    q = (
        torch.randn((tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    k = (
        torch.randn((tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    v = (
        torch.randn((tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    q_gdn = (
        torch.randn(
            (tokens, gdn_key_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.25
    )
    k_gdn = (
        torch.randn(
            (tokens, gdn_key_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.25
    )
    raw_g_kda = (
        torch.randn((tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    raw_g_gdn = torch.randn((tokens, heads), dtype=torch.bfloat16, device=device) * 0.25
    raw_beta = torch.randn((tokens, heads), dtype=torch.bfloat16, device=device) * 0.25
    A_log = torch.randn((heads,), dtype=torch.float32, device=device) * 0.2 - 1.0
    dt_bias_kda = (
        torch.randn((heads, head_dim), dtype=torch.float32, device=device) * 0.1
    )
    dt_bias_gdn = torch.randn((heads,), dtype=torch.float32, device=device) * 0.1
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    idx_init = torch.tensor([0], dtype=torch.int64, device=device)
    idx_final = torch.tensor([1], dtype=torch.int64, device=device)
    idx_zero = torch.tensor([0], dtype=torch.int64, device=device)
    off_zero = torch.tensor([0], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([1], dtype=torch.int32, device=device)
    num_toks = torch.tensor([tokens], dtype=torch.int32, device=device)

    seg_caps = kda_prefill.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=1,
        max_state_slots=6,
        heads=heads,
        null_state_index=0,
        checkpoint_export=False,
    )
    seg_plan = kda_prefill.segment_plan(
        seg_caps,
        invocation=kda_prefill.invocation_from_tensors(
            A_log=A_log, dt_bias=dt_bias_kda, initial_state_indices=idx_init
        ),
    )

    gdn_caps = gdn_prefill.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=1,
        max_state_slots=2,
        key_heads=gdn_key_heads,
        value_heads=heads,
        null_state_index=0,
        checkpoint_export=False,
    )
    gdn_plan = gdn_prefill.plan(
        gdn_caps,
        invocation=gdn_prefill.invocation_from_tensors(
            A_log=A_log, dt_bias=dt_bias_gdn, initial_state_indices=idx_init
        ),
    )

    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:
        noop = lambda _state: PreparedCall(run=lambda: None)
        with session.prepare(
            (
                seg_plan.request(name="kda-segment", prepare_call=noop),
                gdn_plan.request(name="gdn-prefill", prepare_call=noop),
            )
        ):
            session.freeze()

            # 1. KDA segment summarize + finalize (all 5 kernels under freeze).
            seg_scratch = torch.empty(
                seg_plan.scratch_specs()[0].shape,
                dtype=seg_plan.scratch_specs()[0].dtype,
                device=device,
            )
            pool = torch.zeros(
                (6, heads, head_dim, head_dim), dtype=torch.float32, device=device
            )
            pool[1].copy_(
                torch.eye(head_dim, dtype=torch.float32, device=device)
                .unsqueeze(0)
                .expand(heads, -1, -1)
            )
            seg_out = torch.full(
                (tokens, heads, head_dim),
                float("nan"),
                dtype=torch.bfloat16,
                device=device,
            )
            seg_inputs = dict(
                q=q,
                k=k,
                v=v,
                raw_g=raw_g_kda,
                raw_beta=raw_beta,
                A_log=A_log,
                dt_bias=dt_bias_kda,
                cu_seqlens=cu,
                checkpoint_state_indices=idx_zero,
                checkpoint_offsets=off_zero,
                num_seqs=num_seqs,
                num_tokens=num_toks,
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    kda_prefill.segment_summarize(
                        seg_plan,
                        scratch=seg_scratch,
                        pool=pool,
                        output=seg_out,
                        lower_bound=-5.0,
                        eps=1e-6,
                        **seg_inputs,
                    )
                    kda_prefill.segment_finalize(
                        seg_plan,
                        scratch=seg_scratch,
                        pool=pool,
                        output=seg_out,
                        **seg_inputs,
                    )
                seg_out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()
            assert torch.isfinite(seg_out).all()
            assert int(torch.count_nonzero(seg_out).item()) > 0

            # 2. GDN prefill under freeze.
            gdn_scratch = torch.empty(
                gdn_plan.scratch_specs()[0].shape,
                dtype=gdn_plan.scratch_specs()[0].dtype,
                device=device,
            )
            gdn_state = torch.zeros(
                (2, heads, head_dim, head_dim), dtype=torch.float32, device=device
            )
            gdn_out = torch.full(
                (tokens, heads, head_dim),
                float("nan"),
                dtype=torch.bfloat16,
                device=device,
            )
            gdn_binding = gdn_prefill.bind(
                gdn_plan,
                scratch=gdn_scratch,
                q=q_gdn,
                k=k_gdn,
                v=v,
                a=raw_g_gdn,
                b=raw_beta,
                A_log=A_log,
                dt_bias=dt_bias_gdn,
                recurrent_state=gdn_state,
                cu_seqlens=cu,
                initial_state_indices=idx_init,
                final_state_indices=idx_final,
                checkpoint_state_indices=idx_zero,
                checkpoint_offsets=off_zero,
                num_seqs=num_seqs,
                num_tokens=num_toks,
                output=gdn_out,
            )
            graph_gdn = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph_gdn):
                    gdn_prefill.run(gdn_binding, eps=1e-6)
                gdn_state.zero_()
                gdn_out.fill_(float("nan"))
                graph_gdn.replay()
                torch.cuda.synchronize(device)
            finally:
                graph_gdn.reset()
            assert torch.isfinite(gdn_out).all()
            assert int(torch.count_nonzero(gdn_out).item()) > 0


def test_mxfp8_and_nvfp4_quantizers_frozen_capture_without_prime(tmp_path):
    """quantization.mxfp8 and quantization.nvfp4 capture under session.freeze() with prime=False."""
    device = _cuda_device()
    from b12x._lib.intrinsics.reference import quantize_grouped_nvfp4_torch
    from b12x.quantization import mxfp8, nvfp4

    torch.manual_seed(20261226)

    # MXFP8 rows
    rows, cols = 8, 1280
    src_mx = torch.randn((rows, cols), dtype=torch.bfloat16, device=device) * 0.25
    shapes = mxfp8.dense_rows_storage_shapes(rows, cols)
    bases = (
        torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device),
        torch.empty(shapes[1], dtype=torch.uint8, device=device),
        torch.empty(shapes[2], dtype=torch.uint8, device=device),
    )
    mx_out = mxfp8.dense_rows_from_bases(*bases)
    mx_plan = mxfp8.plan(
        mxfp8.query_from_call(
            src_mx, mx_out.values, mx_out.scale_rows, mx_out.scale_mma
        )
    )

    # NVFP4 TMA
    m, k = 128, 512
    src_fp4 = (
        torch.randn((m, k), device=device, dtype=torch.bfloat16) / 4
    ).contiguous()
    tensor_amax = src_fp4.abs().max().to(torch.float32)
    global_scale = (torch.finfo(torch.float8_e4m3fn).max * 6.0 / tensor_amax).reshape(1)
    row_counts = torch.full((1,), m, dtype=torch.int32, device=device)
    ref_packed, ref_scale_view = quantize_grouped_nvfp4_torch(
        src_fp4.unsqueeze(0), row_counts, global_scale
    )
    ref_scales = ref_scale_view.permute(5, 2, 4, 0, 1, 3).contiguous().view(torch.uint8)
    fp4_plan = nvfp4.plan(m, k)
    fp4_out = nvfp4.allocate_outputs(fp4_plan)

    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:
        noop = lambda _s: PreparedCall(run=lambda: None)
        with session.prepare(
            (
                mx_plan.request(name="mxfp8-rows", prepare_call=noop),
                fp4_plan.request(name="nvfp4-tma", prepare_call=noop),
            )
        ):
            session.freeze()
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    mxfp8.quantize_rows(
                        src_mx,
                        mx_out.values,
                        mx_out.scale_rows,
                        mx_out.scale_mma,
                        plan=mx_plan,
                    )
                    nvfp4.run(
                        plan=fp4_plan,
                        x=src_fp4,
                        global_scale=global_scale,
                        outputs=fp4_out,
                    )
                bases[0].zero_()
                fp4_out.packed_a_storage.zero_()
                fp4_out.scale_flat.zero_()
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    assert int(torch.count_nonzero(bases[0].view(torch.uint8)).item()) > 0
    assert torch.equal(
        fp4_out.packed_a_storage.view(-1),
        ref_packed.contiguous().view(torch.uint8).view(-1),
    )
    assert torch.equal(fp4_out.scale_flat, ref_scales.view(-1))


def test_route_topk_and_ep_moe_frozen_capture_without_prime(tmp_path):
    """moe.fused_moe.plan_route_topk (Triton) and moe.ep_moe capture under session.freeze() with prime=False."""
    device = _cuda_device()
    from b12x.moe import ep_moe, fused_moe
    from ..moe.test_fused_moe import make_modelopt_weights, prepare_experts

    torch.manual_seed(20261227)

    # 1. route_topk (live Triton _route_topk_kernel)
    tokens, num_experts, top_k = 16, 64, 4
    logits = torch.randn((tokens, num_experts), device=device, dtype=torch.float32) * 2
    selected = torch.full((tokens, top_k), float("nan"), device=device)
    ids = torch.full((tokens, top_k), -1, device=device, dtype=torch.int32)
    weights_out = torch.full((tokens, top_k), float("nan"), device=device)
    route_plan = fused_moe.plan_route_topk(
        fused_moe.RouteTopKInvocation(
            num_tokens=tokens,
            num_experts=num_experts,
            top_k=top_k,
            logits_dtype="float32",
            score_func="sigmoid",
            renormalize=True,
        )
    )

    # 2. ep_moe (direct-topk small-M W4A16 EP)
    ep_m, global_e, hidden_size, intermediate_size, ep_topk = 4, 8, 128, 128, 2
    a = (torch.randn(ep_m, hidden_size, device=device) * 0.25).to(torch.bfloat16)
    raw_weights = make_modelopt_weights(
        experts=global_e, hidden_size=hidden_size, intermediate_size=intermediate_size
    )
    local_experts = prepare_experts(a, raw_weights, torch.arange(global_e))._impl
    expert_map_tensor = torch.arange(global_e, dtype=torch.int32, device=device)
    prepared_map = ep_moe.prepare_expert_map(
        expert_map_tensor,
        local_num_experts=local_experts.plan.num_experts,
        global_num_experts=global_e,
        device=device,
    )
    topk_ids = torch.randint(
        0, global_e, (ep_m, ep_topk), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(torch.randn(ep_m, ep_topk, device=device), dim=-1)
    ep_out = torch.full_like(a, float("nan"))
    ep_caps = ep_moe.Caps(
        max_tokens=ep_m,
        num_topk=ep_topk,
        global_num_experts=global_e,
        device=device,
        weight_plan=local_experts.plan,
    )
    ep_plan = ep_moe.plan(
        ep_caps,
        expert_map=prepared_map,
        invocation=ep_moe.invocation_from_tensors(
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=ep_out,
            expert_map=prepared_map,
        ),
    )

    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:
        noop = lambda _s: PreparedCall(run=lambda: None)
        with session.prepare(
            (
                route_plan.request(name="route-topk", prepare_call=noop),
                ep_plan.request(name="ep-moe", prepare_call=noop),
            )
        ):
            session.freeze()
            (ep_spec,) = ep_plan.scratch_specs()
            ep_scratch = torch.empty(ep_spec.shape, dtype=ep_spec.dtype, device=device)
            ep_binding = ep_moe.bind(
                ep_plan,
                scratch=ep_scratch,
                a=a,
                experts=local_experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=ep_out,
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    fused_moe.route_topk(route_plan, logits, selected, ids, weights_out)
                    ep_moe.run(binding=ep_binding)
                selected.fill_(float("nan"))
                ids.fill_(-1)
                weights_out.fill_(float("nan"))
                ep_out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    ref_scores = logits.sigmoid()
    ref_vals, ref_ids = torch.topk(ref_scores, top_k, dim=-1)
    ref_weights = ref_vals / ref_vals.sum(dim=-1, keepdim=True)
    assert torch.equal(ids, ref_ids.to(torch.int32))
    torch.testing.assert_close(weights_out, ref_weights, rtol=1e-4, atol=1e-4)
    assert torch.isfinite(ep_out).all()
    assert int(torch.count_nonzero(ep_out).item()) > 0


def test_varlen_rmsnorm_and_vision_frozen_capture_without_prime(tmp_path):
    """attention.varlen, norm.torch_rmsnorm, and norm.vision capture under session.freeze() with prime=False."""
    device = _cuda_device()
    from b12x.attention import varlen
    from b12x.norm import torch_rmsnorm, vision

    torch.manual_seed(20261228)

    # 1. varlen attention
    q = torch.randn((32, 4, 128), device=device, dtype=torch.bfloat16) * 0.25
    k = torch.randn((32, 4, 128), device=device, dtype=torch.bfloat16) * 0.25
    v = torch.randn((32, 4, 128), device=device, dtype=torch.bfloat16) * 0.25
    cu = torch.tensor([0, 32], device=device, dtype=torch.int32)
    varlen_out = torch.full_like(q, float("nan"))
    varlen_plan = varlen.plan(
        q, k, v, cu, cu, max_seqlen_q=32, max_seqlen_k=32, causal=True
    )

    # 2. torch_rmsnorm
    src = torch.randn((16, 1024), device=device, dtype=torch.bfloat16)
    weight = torch.randn((1024,), device=device, dtype=torch.bfloat16)
    norm_out = torch.full_like(src, float("nan"))
    eps = 1e-5
    norm_plan = torch_rmsnorm.plan(
        torch_rmsnorm.query_from_call(src, weight, out=norm_out, eps=eps),
        device=device,
    )

    # 3. norm.vision GELU
    vis_src = torch.randn((16, 1024), device=device, dtype=torch.bfloat16)
    vis_out = torch.full_like(vis_src, float("nan"))
    vis_plan = vision.plan(
        vision.VisionQuery(operation="gelu", channels=1024, heads=1, ratio=1),
        device=device,
    )

    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path),
    ) as session:
        noop = lambda _s: PreparedCall(run=lambda: None)
        with session.prepare(
            (
                varlen_plan.request(name="varlen", prepare_call=noop),
                norm_plan.request(name="torch-rmsnorm", prepare_call=noop),
                vis_plan.request(name="vision-gelu", prepare_call=noop),
            )
        ):
            session.freeze()
            (v_spec,) = varlen_plan.scratch_specs()
            v_scratch = torch.empty(v_spec.shape, dtype=v_spec.dtype, device=device)
            v_binding = varlen.bind(
                varlen_plan,
                scratch=v_scratch,
                out=varlen_out,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    varlen.run(v_binding)
                    torch_rmsnorm.run(
                        src, weight, out=norm_out, eps=eps, plan=norm_plan
                    )
                    vision.run_gelu(vis_src, out=vis_out, plan=vis_plan)
                varlen_out.fill_(float("nan"))
                norm_out.fill_(float("nan"))
                vis_out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    ref_attn = (
        torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            is_causal=True,
        )
        .squeeze(0)
        .transpose(0, 1)
    )
    assert torch.isfinite(varlen_out).all()
    torch.testing.assert_close(varlen_out, ref_attn, rtol=2e-2, atol=2e-2)

    ref_norm = torch.nn.functional.rms_norm(src, (1024,), weight, eps)
    assert torch.isfinite(norm_out).all()
    torch.testing.assert_close(norm_out, ref_norm, rtol=1e-2, atol=1e-2)

    ref_vis = torch.nn.functional.gelu(vis_src.float()).bfloat16()
    assert torch.isfinite(vis_out).all()
    torch.testing.assert_close(vis_out, ref_vis, rtol=1e-2, atol=1e-2)


def test_ep_moe_packed_and_modelopt_small_m_frozen_capture_without_prime(tmp_path):
    """moe.ep_moe packed-route (m > 8) and small-M modelopt layout capture under session.freeze() with prime=False."""
    device = _cuda_device()
    from b12x.moe import ep_moe
    from b12x.testing.reference.helpers import (
        prepare_tp_moe_fp4_experts,
        run_tp_moe_fp4,
    )
    from ..moe.test_fused_moe import make_modelopt_weights, prepare_experts

    torch.manual_seed(20261229)

    # 1. Two-rank packed-route EP (m = 24 > 8) partials sum to full W4A16 fused MoE.
    global_e, hidden_size, intermediate_size = 7, 128, 128
    m_packed, topk = 24, 3
    a_packed = (torch.randn(m_packed, hidden_size, device=device) * 0.25).to(
        torch.bfloat16
    )
    weights = make_modelopt_weights(
        experts=global_e, hidden_size=hidden_size, intermediate_size=intermediate_size
    )
    topk_ids = torch.randint(
        0, global_e, (m_packed, topk), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(torch.randn(m_packed, topk, device=device), dim=-1)
    global_experts = prepare_experts(a_packed, weights, torch.arange(global_e))
    expected_packed = run_tp_moe_fp4(
        a=a_packed,
        experts=global_experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=torch.empty_like(a_packed),
        quant_mode="w4a16",
    )

    partials = []
    for rank in range(2):
        global_ids = torch.arange(rank, global_e, 2)
        local_experts = prepare_experts(a_packed, weights, global_ids)._impl
        expert_map_t = torch.full((global_e,), -1, dtype=torch.int32, device=device)
        expert_map_t[global_ids.to(device=device)] = torch.arange(
            global_ids.numel(), dtype=torch.int32, device=device
        )
        prepared_map = ep_moe.prepare_expert_map(
            expert_map_t,
            local_num_experts=local_experts.plan.num_experts,
            global_num_experts=global_e,
            device=device,
        )
        ep_out = torch.full_like(a_packed, float("nan"))
        ep_caps = ep_moe.Caps(
            max_tokens=m_packed,
            num_topk=topk,
            global_num_experts=global_e,
            device=device,
            weight_plan=local_experts.plan,
        )
        ep_plan = ep_moe.plan(
            ep_caps,
            expert_map=prepared_map,
            invocation=ep_moe.invocation_from_tensors(
                a=a_packed,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=ep_out,
                expert_map=prepared_map,
            ),
        )
        with PreparationSession(
            device=device,
            autotune=False,
            prime=False,
            compile_workers=1,
            cache_dir=str(tmp_path / f"rank{rank}"),
        ) as session:
            with session.prepare(
                (
                    ep_plan.request(
                        name=f"ep-packed-{rank}",
                        prepare_call=lambda _s: PreparedCall(run=lambda: None),
                    ),
                )
            ):
                session.freeze()
                (ep_spec,) = ep_plan.scratch_specs()
                ep_scratch = torch.empty(
                    ep_spec.shape, dtype=ep_spec.dtype, device=device
                )
                ep_binding = ep_moe.bind(
                    ep_plan,
                    scratch=ep_scratch,
                    a=a_packed,
                    experts=local_experts,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    output=ep_out,
                )
                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph):
                        ep_moe.run(binding=ep_binding)
                    ep_out.fill_(float("nan"))
                    graph.replay()
                    torch.cuda.synchronize(device)
                finally:
                    graph.reset()
                partials.append(ep_out.clone())

    actual_packed = partials[0] + partials[1]
    assert torch.isfinite(actual_packed).all()
    torch.testing.assert_close(actual_packed, expected_packed, rtol=0.03, atol=0.03)

    # 2. Small-M (m = 4 <= 8) shared ("nvfp4", "w4a16") modelopt weight layout
    #    must disable direct_topk_routes and capture/replay cleanly under freeze().
    m_small, topk_small = 4, 2
    a_small = (torch.randn(m_small, hidden_size, device=device) * 0.25).to(
        torch.bfloat16
    )
    w13, w13_scale, w13_alpha, w2, w2_scale, w2_alpha = weights
    unit = torch.ones(global_e, dtype=torch.float32, device=device)
    modelopt_experts = prepare_tp_moe_fp4_experts(
        a=a_small,
        a1_gscale=unit,
        w1_fp4=w13.clone(),
        w1_blockscale=w13_scale.clone(),
        w1_alphas=w13_alpha.clone(),
        a2_gscale=unit,
        w2_fp4=w2.clone(),
        w2_blockscale=w2_scale.clone(),
        w2_alphas=w2_alpha.clone(),
        activation="silu",
        quant_mode="nvfp4",
        a16_max_tokens=m_small,
    )
    assert modelopt_experts._impl.plan.w4a16_weight_layout == "modelopt"
    small_ids = torch.randint(
        0, global_e, (m_small, topk_small), dtype=torch.int64, device=device
    )
    small_weights = torch.softmax(
        torch.randn(m_small, topk_small, device=device), dim=-1
    )
    expected_small = run_tp_moe_fp4(
        a=a_small,
        experts=global_experts,
        topk_weights=small_weights,
        topk_ids=small_ids,
        output=torch.empty_like(a_small),
        quant_mode="w4a16",
    )
    full_map = ep_moe.prepare_expert_map(
        torch.arange(global_e, dtype=torch.int32, device=device),
        local_num_experts=global_e,
        global_num_experts=global_e,
        device=device,
    )
    small_out = torch.full_like(a_small, float("nan"))
    small_caps = ep_moe.Caps(
        max_tokens=m_small,
        num_topk=topk_small,
        global_num_experts=global_e,
        device=device,
        weight_plan=modelopt_experts._impl.plan,
    )
    small_plan = ep_moe.plan(
        small_caps,
        expert_map=full_map,
        invocation=ep_moe.invocation_from_tensors(
            a=a_small,
            topk_ids=small_ids,
            topk_weights=small_weights,
            output=small_out,
            expert_map=full_map,
        ),
    )
    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path / "modelopt"),
    ) as session:
        with session.prepare(
            (
                small_plan.request(
                    name="ep-modelopt-small-m",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        ):
            session.freeze()
            (small_spec,) = small_plan.scratch_specs()
            small_scratch = torch.empty(
                small_spec.shape, dtype=small_spec.dtype, device=device
            )
            small_binding = ep_moe.bind(
                small_plan,
                scratch=small_scratch,
                a=a_small,
                experts=modelopt_experts._impl,
                topk_weights=small_weights,
                topk_ids=small_ids,
                output=small_out,
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    ep_moe.run(binding=small_binding)
                small_out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    assert torch.isfinite(small_out).all()
    torch.testing.assert_close(small_out, expected_small, rtol=0.03, atol=0.03)

    # 3. Single-plan modelopt EP with max_tokens=12 (> 8) and intermediate_size=128
    #    bound at m=8 (<= 8) exercises the 256-aligned small-M intermediate_cache2
    #    requirement under a larger single-plan capacity.
    m_bound = 8
    a_bound = (torch.randn(m_bound, hidden_size, device=device) * 0.25).to(
        torch.bfloat16
    )
    bound_ids = torch.randint(
        0, global_e, (m_bound, topk_small), dtype=torch.int32, device=device
    )
    bound_weights = torch.softmax(
        torch.randn(m_bound, topk_small, device=device), dim=-1
    )
    expected_bound = run_tp_moe_fp4(
        a=a_bound,
        experts=global_experts,
        topk_weights=bound_weights,
        topk_ids=bound_ids,
        output=torch.empty_like(a_bound),
        quant_mode="w4a16",
    )
    bound_out = torch.full_like(a_bound, float("nan"))
    cap12_caps = ep_moe.Caps(
        max_tokens=12,
        num_topk=topk_small,
        global_num_experts=global_e,
        device=device,
        weight_plan=modelopt_experts._impl.plan,
    )
    cap12_plan = ep_moe.plan(
        cap12_caps,
        expert_map=full_map,
        invocation=ep_moe.invocation_from_tensors(
            a=a_bound,
            topk_ids=bound_ids,
            topk_weights=bound_weights,
            output=bound_out,
            expert_map=full_map,
        ),
    )
    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path / "modelopt-cap12-m8"),
    ) as session:
        with session.prepare(
            (
                cap12_plan.request(
                    name="ep-modelopt-cap12-m8",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        ):
            session.freeze()
            (cap12_spec,) = cap12_plan.scratch_specs()
            cap12_scratch = torch.empty(
                cap12_spec.shape, dtype=cap12_spec.dtype, device=device
            )
            cap12_binding = ep_moe.bind(
                cap12_plan,
                scratch=cap12_scratch,
                a=a_bound,
                experts=modelopt_experts._impl,
                topk_weights=bound_weights,
                topk_ids=bound_ids,
                output=bound_out,
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    ep_moe.run(binding=cap12_binding)
                bound_out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

    assert torch.isfinite(bound_out).all()
    torch.testing.assert_close(bound_out, expected_bound, rtol=0.03, atol=0.03)


def test_fused_moe_state_dependencies_skip_undeclared_csf_active_experts(monkeypatch):
    """_FusedMoeState.__b12x_dependencies__ loads declared launchers without walking experts._impl.nvfp4_csf."""
    from b12x.moe.fused_moe import _preparation

    declared_keys = {
        "launcher": ProgramKey("cute", "11" * 32, "moe.dynamic"),
        "route": ProgramKey("cute", "22" * 32, "moe.route_topk"),
        "w4a16": ProgramKey("cute", "33" * 32, "moe.w4a16"),
        "compact": ProgramKey("cute", "44" * 32, "moe.compact"),
        "nvfp4_tc": ProgramKey("cute", "55" * 32, "moe.nvfp4_tc"),
        "trellismx": ProgramKey("cute", "66" * 32, "moe.trellismx"),
    }
    declared_execs = {
        name: CompiledCuTeProgram(lambda _n=name: _n, key)
        for name, key in declared_keys.items()
    }
    declared_deferred = {
        name: DeferredCuTeKernel(key, ("fused_moe_dep_test", name))
        for name, key in declared_keys.items()
    }

    # 4 undeclared quant.csf_active_experts(bitmap_routes=True) kernels sitting on
    # experts._impl.nvfp4_csf (the default PreparedExperts decoder).
    undeclared_deferred = tuple(
        DeferredCuTeKernel(
            ProgramKey("cute", f"{70 + i:02d}" * 32, "quant.csf_active_experts"),
            ("fused_moe_dep_test", f"undeclared_{i}"),
        )
        for i in range(4)
    )

    def fake_memory_cache_get(mem_key):
        tag, name = mem_key
        assert tag == "fused_moe_dep_test"
        if name.startswith("undeclared_"):
            raise AssertionError(
                f"load_materialized_programs walked undeclared CSF kernel {name}"
            )
        return declared_execs[name]

    monkeypatch.setattr(compiler, "_memory_cache_get", fake_memory_cache_get)

    @dataclass(frozen=True)
    class FakeDecoder:
        routing_programs: tuple
        mapped_routing_programs: tuple

    @dataclass(frozen=True)
    class FakeImpl:
        nvfp4_csf: FakeDecoder

    @dataclass(frozen=True)
    class FakeExperts:
        _impl: FakeImpl

    leaked_decoder = FakeDecoder(
        routing_programs=undeclared_deferred[:2],
        mapped_routing_programs=undeclared_deferred[2:],
    )
    fake_impl = FakeImpl(nvfp4_csf=leaked_decoder)
    fake_experts = FakeExperts(_impl=fake_impl)

    w4a16 = _preparation._W4A16PrimaryLaunches(
        tokens=16,
        route_mode="packed",
        packed=declared_deferred["w4a16"],
        packed_mapped=None,
        direct=None,
        direct_mapped=None,
        topk_sum=None,
        mapped_topk_sum=None,
        route_pack=None,
    )
    compact = attach_programs(
        _preparation._CompactLaunches(kernels={}, quantize=None),
        declared_deferred["compact"],
    )
    nvfp4_tc = attach_programs(
        _preparation._Nvfp4DecodeTcLaunches(kernels={}),
        declared_deferred["nvfp4_tc"],
    )
    state = _preparation._FusedMoeState(
        experts=fake_experts,
        scratch=SimpleNamespace(),
        config=SimpleNamespace(),
        route_query=None,
        launchers=(declared_deferred["launcher"],),
        route_launcher=declared_deferred["route"],
        w4a16_launches=w4a16,
        compact_launches=compact,
        nvfp4_decode_tc_launches=nvfp4_tc,
        execution_experts=fake_impl,
        trellismx_programs=(declared_deferred["trellismx"],),
    )
    cap_state = _preparation._FusedMoeCapacityState(MappingProxyType({16: state}))

    with (
        compile_plan.retain_compiled_programs() as retained,
        compile_plan.observe_programs() as used,
    ):
        load_materialized_programs(cap_state)

    assert used == set(declared_keys.values())
    for name, deferred in declared_deferred.items():
        assert deferred._resolved is declared_execs[name]
    for leaked in undeclared_deferred:
        assert leaked._resolved is None
        assert leaked.__b12x_programs__[0] not in used
    assert (
        compile_plan.unloaded_retained_programs(
            retained, programs=used, require_resident=True
        )
        == ()
    )


def test_csf_inline_phase2_compile_jobs_narrows_to_prepared_expansion_and_defers_pipeline(
    tmp_path, monkeypatch
):
    """With csf_inline_phase2=True and a scale_expansion dependency, expected == materialized (8 split-plane programs, not 48)."""
    from b12x._lib.compile_pool import CompilationPlan, CompileJob
    from b12x._lib.quant import csf_blocks_tuning
    from b12x.moe.fused_moe import _preparation, _tuning
    from b12x.moe.fused_moe.execution import ExecutionCapacity
    from b12x.preparation import session as session_module
    from b12x.preparation.device import DeviceIdentity
    from b12x.preparation.types import Selection, _Prepared

    dev_id = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000")
    detected = DetectedDevice(0, dev_id)
    num_experts = 384
    num_tokens = 4096
    top_k = 6

    @dataclass(frozen=True)
    class FakePlane:
        groups_per_task: int = 8
        shared_exceptions: bool = False
        num_experts: int = 384

        @property
        def geometry(self):
            return (
                128,
                32,
                1,
                8,
                128,
                128,
                self.num_experts,
                int(self.groups_per_task),
                int(self.shared_exceptions),
                0,
                0,
            )

    first_plane = FakePlane(groups_per_task=8, shared_exceptions=False)
    second_plane = FakePlane(groups_per_task=8, shared_exceptions=False)
    lsc = SimpleNamespace(
        first=first_plane,
        second=second_plane,
        indexed_scales=None,
        indexed_programs=None,
        bitmap_routes=False,
        active=None,
    )

    exp_query = csf_blocks_tuning.CsfExpansionQuery(
        first=first_plane.geometry[:7] + first_plane.geometry[9:],
        second=second_plane.geometry[:7] + second_plane.geometry[9:],
        routes=num_tokens * top_k,
        ids_dtype="int32",
    )
    # Confirm there are 6 distinct (groups_per_task, shared_exceptions) candidates ->
    # 6 * 8 = 48 split-plane programs if compile_jobs expands all candidates.
    eligible_pairs = {
        (c.groups_per_task, c.shared_exceptions)
        for _, c in csf_blocks_tuning.TUNING.eligible_plan(exp_query, dev_id).candidates
    }
    assert len(eligible_pairs) == 6

    expansion_plan = Plan(
        contract=csf_blocks_tuning.TUNING,
        query=exp_query,
        _compile_jobs=lambda _c, _d: (),
        _memory_requirements=lambda _c, _d: MemoryRequirements(),
        _materialize=lambda _s, _d: None,
    )

    fake_weight_plan = SimpleNamespace(
        num_experts=num_experts,
        hidden_size=4096,
        intermediate_size=1536,
        params_dtype=torch.bfloat16,
        io_dtype=torch.bfloat16,
        activation="silu",
        quant_mode="w4a8_mx",
        source_format="fp4_e8m0_k32",
        w13_layout="w13",
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a8_weight_layout="qmma_repacked",
        csf_inline_scales=True,
        trellis_bits=None,
        trellis_codebook=None,
        intermediate_hadamard=False,
        a4_prefill_scales=False,
        supports_w4a16=False,
        supports_a4_prefill=False,
    )
    fake_impl = SimpleNamespace(
        plan=fake_weight_plan,
        nvfp4_csf=lsc,
        a1_gscale=torch.ones(1),
        a2_gscale=torch.ones(1),
        w1_blockscale=torch.empty(16, dtype=torch.uint8),
        w2_blockscale=torch.empty(16, dtype=torch.uint8),
        num_experts=num_experts,
        hidden_size=4096,
        intermediate_size=1536,
        source_format="fp4_e8m0_k32",
        w1_fp4=SimpleNamespace(device=torch.device("cuda", 0)),
        device=torch.device("cuda", 0),
    )
    fake_experts = object.__new__(_preparation.PreparedExperts)
    object.__setattr__(fake_experts, "_impl", fake_impl)
    object.__setattr__(
        fake_experts,
        "plan",
        SimpleNamespace(
            _impl=fake_weight_plan,
            activation=SimpleNamespace(
                a4_prefill=False, outer_scale="block", a16_max_tokens=0
            ),
        ),
    )

    monkeypatch.setattr(
        _preparation, "_weight_payload", lambda _e: FrozenMapping({"stub": True})
    )
    monkeypatch.setattr(
        _preparation,
        "_query",
        lambda *_a, **_kw: _tuning.MoeDecodeQuery(
            quant_mode="w4a8_mx",
            quant_modes=("w4a8_mx",),
            source_format="fp4_e8m0_k32",
            activation="silu",
            io_dtype="bfloat16",
            num_experts=num_experts,
            hidden_size=4096,
            intermediate_size=1536,
            top_k=top_k,
            num_tokens=num_tokens,
            routed_rows=num_tokens * top_k,
            route_num_experts=None,
            route_logits_dtype=None,
            apply_router_weight_on_input=False,
            collect_activation_amax=False,
            deterministic_output=False,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            w13_layout="w13",
            weight_layouts=("qmma_repacked",),
            w4a16_weight_layout=None,
            w4a16_scale_format=None,
            w4a16_block_size_m=None,
            fast_math=False,
            numerical_recipe=None,
            controls=FrozenMapping(),
            csf_inline_scales=True,
            prequantized_input=True,
        ),
    )
    monkeypatch.setattr(
        _preparation,
        "_lower_caps",
        lambda _q, cfg, _wp, _dev: SimpleNamespace(
            weight_plan=fake_weight_plan,
            skip_zero_scatter=False,
            output_layout="token",
            prequantized_input=True,
            max_tokens=num_tokens,
            route_num_experts=0,
        ),
    )
    monkeypatch.setattr(
        _preparation,
        "plan_tp_moe_scratch",
        lambda caps, prewarm_launches=False: SimpleNamespace(
            launch_plan=SimpleNamespace(
                implementation="dynamic",
                quant_mode="w4a8_mx",
                activation="silu",
                routed_rows=num_tokens * top_k,
                num_topk=top_k,
                n=1536,
                k=4096,
                deterministic_output=False,
                decode_config=SimpleNamespace(
                    csf_inline_scales=False,
                    csf_inline_phase2=True,
                    dynamic_tile_m=128,
                    dynamic_route_mode="grouped",
                    route_planner="triton",
                    dynamic_mma_warps=None,
                    materialized_fc1_cta_budget=None,
                ),
            ),
            caps=caps,
            full_rotation=False,
        ),
    )
    monkeypatch.setattr(_preparation, "_plan_shares_csf_sfb", lambda _lp, _c: False)
    monkeypatch.setattr(
        _preparation, "_plan_uses_asym_csf_phase2", lambda _lp, _c: True
    )
    monkeypatch.setattr(
        _preparation, "_plan_uses_split_materialized_dynamic", lambda _lp, _c: False
    )
    monkeypatch.setattr(
        _preparation, "_dynamic_route_plan_payloads", lambda _lp, _c: ()
    )

    moe_plan = _preparation.plan(
        experts=fake_experts,
        capacity=ExecutionCapacity(
            max_tokens=num_tokens, top_k=top_k, input_format="mxfp8"
        ),
        scale_expansion=expansion_plan,
    )
    cfg = _tuning.MoeDecodeConfig(
        backend="dynamic",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        route_planner="triton",
        csf_inline_scales=False,
        csf_inline_phase2=True,
    )

    # Before expansion is prepared, compile_jobs covers all 6 candidate geometries.
    jobs_before = moe_plan._compile_jobs(cfg, detected)
    split_jobs_before = [
        j for j in jobs_before if j.factory.endswith(":compile_csf_split_planes")
    ]
    assert len(split_jobs_before) == 6

    # Once expansion is prepared with ONE winning config (e.g. gpt=16, shared_exc=False),
    # compile_jobs narrows to that exact 1 geometry (8 nvfp4_csf_pair programs, matching materialize).
    chosen_cfg = csf_blocks_tuning.CsfExpansionConfig(
        groups_per_task=16, shared_exceptions=False
    )
    chosen_first = FakePlane(groups_per_task=16, shared_exceptions=False)
    chosen_second = FakePlane(groups_per_task=16, shared_exceptions=False)
    object.__setattr__(
        expansion_plan,
        "_prepared",
        _Prepared(
            state=SimpleNamespace(first=chosen_first, second=chosen_second),
            selection=Selection(
                component_id="quantization.csf_block_expansion",
                query=FrozenMapping(),
                config=chosen_cfg,
                source="tuned",
            ),
            programs=frozenset(),
            retained=None,
            owners=(),
            closers=(),
            device=detected,
        ),
    )
    jobs_after = moe_plan._compile_jobs(cfg, detected)
    split_jobs_after = [
        j for j in jobs_after if j.factory.endswith(":compile_csf_split_planes")
    ]
    assert len(split_jobs_after) == 1
    assert split_jobs_after[0].args == (
        chosen_first.geometry,
        chosen_second.geometry,
        CompileJob.DEVICE_ORDINAL,
    )

    # Also verify PreparationSession._pump_pipeline defers discovery of dependent
    # obligations until their dependency is prepared so expected == materialized
    # even when autotune=True and compile_workers >= 1.
    dep_prepared_seen = []
    dep_key = ProgramKey("cute", "aa" * 32, "quant.nvfp4_csf_pair_dep")
    split_keys = tuple(
        ProgramKey("cute", f"{80 + i:02d}" * 32, "quant.nvfp4_csf_pair")
        for i in range(8)
    )
    extra_unloaded_keys = tuple(
        ProgramKey("cute", f"{90 + i:02d}" * 32, "quant.nvfp4_csf_pair")
        for i in range(40)
    )
    dep_exec = CompiledCuTeProgram(lambda: "dep", dep_key)
    split_execs = tuple(
        CompiledCuTeProgram(lambda _i=i: _i, key) for i, key in enumerate(split_keys)
    )

    dep_plan = _synthetic_plan(
        compile_jobs=lambda _c, _d: (CompileJob.create("test:dep", 1),),
        materialize=lambda _s, _d: attach_programs(SimpleNamespace(), dep_exec),
    )

    def consumer_jobs(_c, _d):
        dep_prepared_seen.append(dep_plan.prepared is not None)
        if dep_plan.prepared is not None:
            return (CompileJob.create("test:split_selected", 1),)
        return (CompileJob.create("test:split_all_48", 1),)

    consumer_plan = _synthetic_plan(
        compile_jobs=consumer_jobs,
        materialize=lambda _s, _d: attach_programs(SimpleNamespace(), *split_execs),
    )

    def fake_describe(job):
        if job.factory == "test:dep":
            return CompilationPlan(job, (dep_key,))
        if job.factory == "test:split_selected":
            return CompilationPlan(job, split_keys)
        return CompilationPlan(job, split_keys + extra_unloaded_keys)

    monkeypatch.setattr(session_module, "describe_compilation", fake_describe)
    monkeypatch.setattr(session_module, "compiled_program_available", lambda _p: True)
    from .test_session import _deterministic_timer

    _deterministic_timer(monkeypatch)

    with _cpu_session(
        tmp_path / "dep-pipeline",
        autotune=True,
        prime=False,
        compile_workers=1,
    ) as engine:
        job = engine.begin(
            (
                dep_plan.request(
                    name="scales",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                    benchmark_call=lambda _s: PreparedCall(
                        run=lambda: None, output=1, produce=lambda: None
                    ),
                ),
                consumer_plan.request(
                    name="moe",
                    dependencies=("scales",),
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                    benchmark_call=lambda _s: PreparedCall(
                        run=lambda: None, output=1, produce=lambda: None
                    ),
                ),
            )
        )
        while not job.advance().done:
            pass
        job.result()
        assert dep_prepared_seen and all(dep_prepared_seen)
        assert consumer_plan.prepared.programs == frozenset(split_keys) | {dep_key}
        assert (
            compile_plan.unloaded_retained_programs(
                consumer_plan.prepared.retained,
                programs=consumer_plan.prepared.programs,
                require_resident=True,
            )
            == ()
        )
