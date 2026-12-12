"""Unit tests for ``_apply_executor_lifetime_patch`` across CUTLASS DSL <4.9.0 and >=4.9.0."""

from __future__ import annotations

import gc
import sys
import weakref
from functools import partial, wraps
from types import ModuleType

import pytest

from b12x._lib import runtime_patches as rp


@pytest.fixture
def no_cyclic_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _install_fake_cutlass(monkeypatch: pytest.MonkeyPatch, executor_cls: type) -> None:
    cutlass_mod = ModuleType("cutlass")
    base_dsl_mod = ModuleType("cutlass.base_dsl")
    jit_executor_mod = ModuleType("cutlass.base_dsl.jit_executor")
    jit_executor_mod.JitExecutor = executor_cls
    base_dsl_mod.jit_executor = jit_executor_mod
    cutlass_mod.base_dsl = base_dsl_mod

    monkeypatch.setitem(sys.modules, "cutlass", cutlass_mod)
    monkeypatch.setitem(sys.modules, "cutlass.base_dsl", base_dsl_mod)
    monkeypatch.setitem(sys.modules, "cutlass.base_dsl.jit_executor", jit_executor_mod)
    monkeypatch.setattr(rp, "_EXECUTOR_LIFETIME_PATCHED", False)


def _make_profiler(mode: str, hits: list[int]):
    if mode == "none":
        return None
    if mode == "wraps":

        def profiler(fn):
            @wraps(fn)
            def wrapper(*args, **kwargs):
                hits.append(1)
                return fn(*args, **kwargs)

            return wrapper

        return profiler
    if mode == "closure":

        def profiler(fn):
            def wrapper(*args, **kwargs):
                hits.append(1)
                return fn(*args, **kwargs)

            return wrapper

        return profiler
    if mode == "nested_closure":

        def profiler(fn):
            def inner(*args, **kwargs):
                return fn(*args, **kwargs)

            def outer(*args, **kwargs):
                hits.append(1)
                return inner(*args, **kwargs)

            return outer

        return profiler
    if mode == "partial":

        def profiler(fn):
            def call_and_count(target, *args, **kwargs):
                hits.append(1)
                return target(*args, **kwargs)

            return partial(call_and_count, fn)

        return profiler
    raise ValueError(f"unknown profiler mode: {mode}")


@pytest.mark.parametrize(
    "profiler_mode", ["none", "wraps", "closure", "nested_closure", "partial"]
)
def test_executor_lifetime_patch_breaks_cycle_for_cutlass_pre_490(
    monkeypatch: pytest.MonkeyPatch, no_cyclic_gc, profiler_mode: str
) -> None:
    """CUTLASS DSL <4.9.0 caches a bound method on self; patch rebinds via weakref.proxy."""
    calls: list[tuple[int, list[int]]] = []
    profiler_hits: list[int] = []

    class LegacyJitExecutor:
        def __init__(self, profiler=None) -> None:
            self.tag = 48
            self.profiler = profiler
            pack = self._get_invoke_packed_args
            self._get_invoke_packed_args_func = (
                self.profiler(pack) if self.profiler is not None else pack
            )

        def _get_invoke_packed_args(self, exe_args):
            calls.append((self.tag, list(exe_args)))
            return tuple(exe_args)

        def run_compiled_program(self, exe_args):
            return self._get_invoke_packed_args_func(exe_args)

    _install_fake_cutlass(monkeypatch, LegacyJitExecutor)
    rp._apply_executor_lifetime_patch()
    # Second call must be an idempotent no-op.
    patched_init = LegacyJitExecutor.__init__
    rp._apply_executor_lifetime_patch()
    assert LegacyJitExecutor.__init__ is patched_init

    executor = LegacyJitExecutor(profiler=_make_profiler(profiler_mode, profiler_hits))
    ref = weakref.ref(executor)
    assert executor.run_compiled_program([1, 2, 3]) == (1, 2, 3)
    assert calls == [(48, [1, 2, 3])]
    assert len(profiler_hits) == (0 if profiler_mode == "none" else 1)

    del executor
    assert ref() is None


@pytest.mark.parametrize(
    "profiler_mode", ["none", "wraps", "closure", "nested_closure", "partial"]
)
def test_executor_lifetime_patch_preserves_unbound_func_for_cutlass_490_plus(
    monkeypatch: pytest.MonkeyPatch, no_cyclic_gc, profiler_mode: str
) -> None:
    """CUTLASS DSL >=4.9.0 stores an unbound function called with (self, exe_args)."""
    calls: list[tuple[int, list[int]]] = []
    profiler_hits: list[int] = []

    class ModernJitExecutor:
        def __init__(self, profiler=None) -> None:
            self.tag = 49
            self.profiler = profiler
            pack = type(self)._get_invoke_packed_args
            self._get_invoke_packed_args_func = (
                self.profiler(pack) if self.profiler is not None else pack
            )

        def _get_invoke_packed_args(self, exe_args):
            calls.append((self.tag, list(exe_args)))
            return tuple(exe_args)

        def run_compiled_program(self, exe_args):
            return self._get_invoke_packed_args_func(self, exe_args)

    _install_fake_cutlass(monkeypatch, ModernJitExecutor)
    rp._apply_executor_lifetime_patch()

    executor = ModernJitExecutor(profiler=_make_profiler(profiler_mode, profiler_hits))
    ref = weakref.ref(executor)
    assert executor.run_compiled_program([4, 5, 6]) == (4, 5, 6)
    assert calls == [(49, [4, 5, 6])]
    assert len(profiler_hits) == (0 if profiler_mode == "none" else 1)

    del executor
    assert ref() is None


def test_executor_lifetime_patch_ignores_missing_pack_func(
    monkeypatch: pytest.MonkeyPatch, no_cyclic_gc
) -> None:
    """Patch is a safe no-op if a future CUTLASS DSL omits _get_invoke_packed_args_func."""

    class MinimalJitExecutor:
        def __init__(self) -> None:
            self.profiler = None

        def _get_invoke_packed_args(self, exe_args):
            return tuple(exe_args)

    _install_fake_cutlass(monkeypatch, MinimalJitExecutor)
    rp._apply_executor_lifetime_patch()

    executor = MinimalJitExecutor()
    ref = weakref.ref(executor)
    assert not hasattr(executor, "_get_invoke_packed_args_func")
    del executor
    assert ref() is None


def test_executor_lifetime_patch_handles_missing_profiler_attr(
    monkeypatch: pytest.MonkeyPatch, no_cyclic_gc
) -> None:
    """Rebinding succeeds even if a legacy executor instance has no ``profiler`` attribute."""

    class NoProfilerLegacyJitExecutor:
        def __init__(self) -> None:
            self._get_invoke_packed_args_func = self._get_invoke_packed_args

        def _get_invoke_packed_args(self, exe_args):
            return tuple(exe_args)

    _install_fake_cutlass(monkeypatch, NoProfilerLegacyJitExecutor)
    rp._apply_executor_lifetime_patch()

    executor = NoProfilerLegacyJitExecutor()
    ref = weakref.ref(executor)
    assert executor._get_invoke_packed_args_func([7, 8]) == (7, 8)
    del executor
    assert ref() is None
