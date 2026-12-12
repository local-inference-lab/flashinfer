from __future__ import annotations

import inspect
import linecache
import operator
import os
import pickle
import weakref
from functools import partial, wraps
from types import GenericAlias, MethodType, UnionType
from typing import Any, Union, get_origin

_COMPILE_ONLY_CACHE_WARNING = "Cache is disabled as user wants to compile only."
_WARNING_PATCHED = False
_MEMORY_DEBUG_PATCHED = False
_DIRECT_FRAMEINFO_PATCHED = False
_EXECUTOR_LIFETIME_PATCHED = False
_AOT_SIGNATURE_UNION_PATCHED = False
_MEMORY_DEBUG_SNAPSHOT = {
    "free": None,
    "total": None,
    "used": None,
    "torch_allocated": None,
    "torch_reserved": None,
    "external": None,
    "device": None,
}


def apply_cutlass_runtime_patches() -> None:
    if _env_flag("B12X_DISABLE_CUTLASS_RUNTIME_PATCHES", default=False):
        return
    _apply_compile_only_warning_patch()
    _apply_memory_debug_patch()
    _apply_direct_frameinfo_patch()
    _apply_executor_lifetime_patch()
    _apply_aot_signature_union_patch()


def cutlass_runtime_patch_status() -> tuple[tuple[str, bool], ...]:
    """Return compilation-affecting patch state for compile manifests."""
    return (
        ("compile_only_warning", _WARNING_PATCHED),
        ("memory_debug", _MEMORY_DEBUG_PATCHED),
        ("direct_frameinfo", _DIRECT_FRAMEINFO_PATCHED),
    )


def _env_flag(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"", "0", "false", "no", "off"}


def _bound_self_pack_method(func: Any, owner: Any) -> MethodType | None:
    """Return ``owner``'s bound ``_get_invoke_packed_args`` method if ``func`` holds it."""
    if func is None:
        return None
    expected = getattr(type(owner), "_get_invoke_packed_args", None)

    def _matches(obj: Any) -> bool:
        return (
            isinstance(obj, MethodType)
            and obj.__self__ is owner
            and (expected is None or obj.__func__ is expected)
        )

    stack: list[Any] = [func]
    visited: set[int] = set()
    while stack:
        current = stack.pop()
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))

        if _matches(current):
            return current

        try:
            unwrapped = inspect.unwrap(current)
        except ValueError:
            unwrapped = current
        if unwrapped is not current:
            stack.append(unwrapped)

        if isinstance(current, partial):
            stack.append(current.func)
            stack.extend(current.args)
            if current.keywords:
                stack.extend(current.keywords.values())

        for cell in getattr(current, "__closure__", None) or ():
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if value is not None:
                stack.append(value)

    return None


def _apply_executor_lifetime_patch() -> None:
    global _EXECUTOR_LIFETIME_PATCHED
    if _EXECUTOR_LIFETIME_PATCHED:
        return

    try:
        from cutlass.base_dsl.jit_executor import JitExecutor
    except ImportError:
        return

    original_init = JitExecutor.__init__

    @wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        bound = _bound_self_pack_method(
            getattr(self, "_get_invoke_packed_args_func", None), self
        )
        if bound is None:
            # CUTLASS DSL >= 4.9.0 stores an unbound function invoked as
            # _get_invoke_packed_args_func(self, exe_args) and has no self-cycle.
            return
        # The cached bound method must not keep its owning executor alive.
        pack = MethodType(bound.__func__, weakref.proxy(self))
        profiler = getattr(self, "profiler", None)
        self._get_invoke_packed_args_func = (
            profiler(pack) if profiler is not None else pack
        )

    JitExecutor.__init__ = initialize
    _EXECUTOR_LIFETIME_PATCHED = True


class _UnionOrSentinel:
    """Private sentinel returned for ``_operator.or_`` in AOT signature unpickling."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise pickle.UnpicklingError(
            "Direct operator.or_ invocation is forbidden in AOT signatures"
        )


_UNION_OR_SENTINEL = _UnionOrSentinel()


def _is_union_type_arg(obj: Any) -> bool:
    if isinstance(obj, type):
        return type(obj).__or__ is type.__or__ and type(obj).__ror__ is type.__ror__
    return (
        type(obj) is GenericAlias
        or type(obj) is UnionType
        or getattr(type(obj), "__module__", None) == "typing"
    )


def _safe_union_reduce(*args: Any) -> Any:
    """Strictly reconstruct PEP 604 ``T1 | T2`` unions during AOT signature unpickling."""
    if len(args) != 2:
        raise pickle.UnpicklingError(
            "AOT signature union reduce requires exactly two arguments"
        )
    func, iterable = args
    if func is not _UNION_OR_SENTINEL:
        raise pickle.UnpicklingError(
            "AOT signature reduce only supports PEP 604 union operator.or_"
        )
    try:
        items = tuple(iterable)
    except TypeError as exc:
        raise pickle.UnpicklingError(
            "AOT signature union reduce operands must be iterable"
        ) from exc
    if len(items) < 2:
        raise pickle.UnpicklingError(
            "AOT signature union reduce requires at least two type arguments"
        )
    if not all(_is_union_type_arg(item) for item in items):
        raise pickle.UnpicklingError(
            "AOT signature union reduce only accepts type annotation operands"
        )
    acc = items[0]
    try:
        for elem in items[1:]:
            acc = operator.or_(acc, elem)
    except TypeError as exc:
        raise pickle.UnpicklingError(
            "AOT signature union reduce failed to combine union operands"
        ) from exc
    if not isinstance(acc, UnionType) and get_origin(acc) is not Union:
        raise pickle.UnpicklingError("AOT signature reduce must produce a union type")
    return acc


def _apply_aot_signature_union_patch() -> None:
    """Allow PEP 604 ``T | None`` union annotations in CUTLASS DSL >= 4.9 AOT signatures."""
    global _AOT_SIGNATURE_UNION_PATCHED
    if _AOT_SIGNATURE_UNION_PATCHED:
        return

    try:
        from cutlass.cute.export import export as cute_export
    except Exception:
        return

    unpickler_cls = getattr(cute_export, "_RestrictedSignatureUnpickler", None)
    if unpickler_cls is None:
        return

    original_find_class = unpickler_cls.find_class
    if getattr(original_find_class, "_b12x_aot_signature_union_patched", False):
        _AOT_SIGNATURE_UNION_PATCHED = True
        return

    @wraps(original_find_class)
    def find_class(self, module: str, name: str):
        if module in {"_functools", "functools"} and name == "reduce":
            return _safe_union_reduce
        if module in {"_operator", "operator"} and name == "or_":
            return _UNION_OR_SENTINEL
        return original_find_class(self, module, name)

    find_class._b12x_aot_signature_union_patched = True
    unpickler_cls.find_class = find_class
    _AOT_SIGNATURE_UNION_PATCHED = True


def _apply_compile_only_warning_patch() -> None:
    global _WARNING_PATCHED
    if _WARNING_PATCHED:
        return

    try:
        from cutlass.base_dsl.dsl import BaseDSL
    except Exception:
        return

    original_print_warning = BaseDSL.print_warning
    original_print_warning_once = BaseDSL.print_warning_once

    @wraps(original_print_warning)
    def patched_print_warning(self, message):
        if message == _COMPILE_ONLY_CACHE_WARNING:
            return None
        return original_print_warning(self, message)

    @wraps(original_print_warning_once)
    def patched_print_warning_once(self, message):
        if message == _COMPILE_ONLY_CACHE_WARNING:
            return None
        return original_print_warning_once(self, message)

    BaseDSL.print_warning = patched_print_warning
    BaseDSL.print_warning_once = patched_print_warning_once
    _WARNING_PATCHED = True


def _apply_memory_debug_patch() -> None:
    global _MEMORY_DEBUG_PATCHED
    if _MEMORY_DEBUG_PATCHED:
        return
    if _env_flag("CUTLASS_DSL_CUDA_MEMORY_DEBUG", default=False):
        return

    try:
        from cutlass.base_dsl.runtime import cuda as cuda_helpers
    except Exception:
        return
    if not hasattr(cuda_helpers, "_memory_debug_snapshot") or not hasattr(
        cuda_helpers, "_memory_debug_log"
    ):
        _MEMORY_DEBUG_PATCHED = True
        return
    if getattr(cuda_helpers, "_b12x_memory_debug_patched", False):
        _MEMORY_DEBUG_PATCHED = True
        return

    if not hasattr(cuda_helpers, "_b12x_original_memory_debug_snapshot"):
        cuda_helpers._b12x_original_memory_debug_snapshot = (
            cuda_helpers._memory_debug_snapshot
        )
    if not hasattr(cuda_helpers, "_b12x_original_memory_debug_log"):
        cuda_helpers._b12x_original_memory_debug_log = cuda_helpers._memory_debug_log

    def _empty_memory_debug_snapshot() -> dict[str, int | None]:
        return dict(_MEMORY_DEBUG_SNAPSHOT)

    def _empty_memory_debug_log(
        label: str, before: dict[str, int | None] | None = None
    ) -> None:
        return None

    cuda_helpers._memory_debug_snapshot = _empty_memory_debug_snapshot
    cuda_helpers._memory_debug_log = _empty_memory_debug_log
    cuda_helpers._b12x_memory_debug_patched = True
    _MEMORY_DEBUG_PATCHED = True


class _DirectFrameInfoInspectProxy:
    """Preserve CUTLASS source locations without ``inspect.findsource``.

    CUTLASS asks for frame information once per emitted DSL operation.  The
    standard ``inspect.getframeinfo(..., context=1)`` implementation first
    scans backwards from the current line to rediscover the enclosing Python
    function.  That is quadratic for large monolithic kernels: dynamic W4A8
    emits roughly 41k operations from a function spanning about 4k lines.

    The code position already identifies the exact source line.  Fetching its
    context directly from ``linecache`` preserves CUTLASS's filename, line,
    column, function, and source-text location while avoiding the backwards
    regular-expression scan.
    """

    _b12x_direct_frameinfo = True

    def __init__(self, inspect_module: Any) -> None:
        self._inspect = inspect_module

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inspect, name)

    def getframeinfo(self, frame: Any, context: int = 1) -> Any:
        frame_info = self._inspect.getframeinfo(frame, context=0)
        if context <= 0:
            return frame_info

        lines = linecache.getlines(frame_info.filename)
        if not lines:
            code_context = None
            index = None
        else:
            start = frame_info.lineno - 1 - context // 2
            start = max(0, min(start, len(lines) - context))
            code_context = lines[start : start + context]
            index = frame_info.lineno - 1 - start

        trace_args = (
            frame_info.filename,
            frame_info.lineno,
            frame_info.function,
            code_context,
            index,
        )
        if hasattr(frame_info, "positions"):
            return inspect.Traceback(
                *trace_args,
                positions=frame_info.positions,
            )
        # Python 3.10 predates PEP 657's ``positions`` field; CUTLASS already
        # handles that legacy Traceback shape by using lineno and column zero.
        return inspect.Traceback(*trace_args)


def _apply_direct_frameinfo_patch() -> None:
    global _DIRECT_FRAMEINFO_PATCHED
    if _DIRECT_FRAMEINFO_PATCHED:
        return

    try:
        # CUTLASS DSL 4.6 promotes the MLIR helpers to the top-level package.
        from cutlass._mlir_helpers import op as op_helpers
    except Exception:
        return

    current_inspect = op_helpers.inspect
    if getattr(current_inspect, "_b12x_direct_frameinfo", False):
        _DIRECT_FRAMEINFO_PATCHED = True
        return

    op_helpers.inspect = _DirectFrameInfoInspectProxy(current_inspect)
    _DIRECT_FRAMEINFO_PATCHED = True
