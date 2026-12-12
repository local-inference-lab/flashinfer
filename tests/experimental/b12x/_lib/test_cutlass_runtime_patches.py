"""CUTLASS DSL runtime patches: applied by default, disabled by kill switch.

Runs in subprocesses because the patches mutate the process-global cutlass
runtime.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import weakref
from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass")

PROBE = """
import json, os
{env_setup}
from b12x._lib import runtime_patches as rp
rp.apply_cutlass_runtime_patches()
rp.apply_cutlass_runtime_patches()  # second call must be a guarded no-op
has_restricted_unpickler = False
try:
    from cutlass.cute.export import export as cute_export
    has_restricted_unpickler = hasattr(cute_export, "_RestrictedSignatureUnpickler")
except Exception:
    pass
print(json.dumps({{
    "warning_patched": rp._WARNING_PATCHED,
    "frameinfo_patched": rp._DIRECT_FRAMEINFO_PATCHED,
    "executor_lifetime_patched": rp._EXECUTOR_LIFETIME_PATCHED,
    "aot_signature_union_patched": rp._AOT_SIGNATURE_UNION_PATCHED,
    "has_restricted_unpickler": has_restricted_unpickler,
}}))
"""


def _run(env_setup: str) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", PROBE.format(env_setup=env_setup)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, (
        f"subprocess failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_patches_apply_by_default():
    data = _run('os.environ.pop("B12X_DISABLE_CUTLASS_RUNTIME_PATCHES", None)')
    assert data["warning_patched"] is True
    assert data["frameinfo_patched"] is True
    assert data["executor_lifetime_patched"] is True
    assert data["aot_signature_union_patched"] is data["has_restricted_unpickler"]


def test_kill_switch_disables_all_patches():
    data = _run('os.environ["B12X_DISABLE_CUTLASS_RUNTIME_PATCHES"] = "1"')
    assert data["warning_patched"] is False
    assert data["frameinfo_patched"] is False
    assert data["executor_lifetime_patched"] is False
    assert data["aot_signature_union_patched"] is False


@pytest.fixture
def no_cyclic_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _executor(profiling, calls, with_context=False):
    from cutlass.base_dsl.jit_executor import JitExecuteContext, JitExecutor, JitModule
    from b12x._lib.runtime_patches import apply_cutlass_runtime_patches

    apply_cutlass_runtime_patches()

    def launch(args):
        calls.append(list(args))

    launch.restype = None
    arguments = SimpleNamespace(
        generate_execution_args=lambda args, kwargs: (list(args), [])
    )
    module = JitModule(None, launch, arguments, [])
    context = JitExecuteContext(module) if with_context else None
    return JitExecutor(module, context, profiling)


@pytest.mark.parametrize("profiling", [False, True])
@pytest.mark.parametrize("with_context", [False, True])
def test_executor_and_module_release_without_cyclic_gc(
    no_cyclic_gc, profiling, with_context
):
    calls = []
    executor = _executor(profiling, calls, with_context)
    executor_ref, module_ref = weakref.ref(executor), weakref.ref(executor.jit_module)
    owner = executor
    del executor
    assert executor_ref() is owner and module_ref() is owner.jit_module
    owner(123, None, 456)
    owner.run_compiled_program([789, None, 987])
    assert calls == [[123, None, 456], [789, None, 987]]
    del owner
    assert executor_ref() is None and module_ref() is None


@pytest.mark.parametrize("profiling", [False, True])
def test_retained_program_owns_executor_until_final_release(no_cyclic_gc, profiling):
    from b12x._lib import compile_plan, program_cache

    calls = []
    key = compile_plan.ProgramKey("cute", "executor-lifetime")

    @program_cache.program_cache(scope="preparation")
    def factory():
        return compile_plan.CompiledCuTeProgram(_executor(profiling, calls), key)

    scope = program_cache.PreparationProgramCache()
    with scope.activate():
        with compile_plan.retain_compiled_programs() as first:
            program = compile_plan.load_programs(factory())
        with compile_plan.retain_compiled_programs() as second:
            assert compile_plan.load_programs(factory()) is program
    program_ref = weakref.ref(program)
    executor_ref = weakref.ref(program._executable)
    module_ref = weakref.ref(program._executable.jit_module)
    del program
    scope.clear()
    first.owners.clear()
    program_ref()(321)
    assert calls == [[321]]
    second.owners.clear()
    assert program_ref() is None and executor_ref() is None and module_ref() is None


def test_aot_signature_union_patch_with_real_restricted_unpickler():
    import functools
    import inspect
    import io
    import operator
    import os
    import pickle

    from cutlass import cute
    from cutlass.cute.export import export as cute_export
    from b12x._lib.runtime_patches import apply_cutlass_runtime_patches

    unpickler_cls = getattr(cute_export, "_RestrictedSignatureUnpickler", None)
    if unpickler_cls is None:
        pytest.skip("_RestrictedSignatureUnpickler requires CUTLASS DSL >= 4.9.0")

    class _ReducePayload:
        def __init__(self, func, args):
            self._func = func
            self._args = args

        def __reduce__(self):
            return (self._func, self._args)

    apply_cutlass_runtime_patches()

    tensor_opt = cute.Tensor | None
    ptr_opt = cute.Pointer | None
    sig = inspect.Signature(
        parameters=[
            inspect.Parameter(
                "x",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=cute.Tensor,
            ),
            inspect.Parameter(
                "opt_tensor",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=None,
                annotation=tensor_opt,
            ),
            inspect.Parameter(
                "opt_ptr",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=None,
                annotation=ptr_opt,
            ),
        ],
        return_annotation=None,
    )
    if sys.version_info < (3, 14):
        payload = pickle.dumps(sig)
    else:
        payload = pickle.dumps(
            inspect.Signature(
                parameters=[
                    inspect.Parameter(
                        "opt_tensor",
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        default=None,
                        annotation=_ReducePayload(
                            functools.reduce,
                            (operator.or_, (cute.Tensor, type(None))),
                        ),
                    ),
                    inspect.Parameter(
                        "opt_ptr",
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        default=None,
                        annotation=_ReducePayload(
                            functools.reduce,
                            (operator.or_, (cute.Pointer, type(None))),
                        ),
                    ),
                ],
                return_annotation=None,
            )
        )

    loaded = unpickler_cls(io.BytesIO(payload)).load()
    assert loaded.parameters["opt_tensor"].annotation == tensor_opt
    assert loaded.parameters["opt_ptr"].annotation == ptr_opt

    for forbidden_payload in (
        pickle.dumps(_ReducePayload(os.system, ("true",))),
        pickle.dumps(_ReducePayload(operator.or_, (1, 2))),
        pickle.dumps(_ReducePayload(operator.or_, (cute.Tensor, type(None)))),
    ):
        with pytest.raises(pickle.UnpicklingError):
            unpickler_cls(io.BytesIO(forbidden_payload)).load()
