"""Unit tests for ``_apply_aot_signature_union_patch`` on CUTLASS DSL >= 4.9.0."""

from __future__ import annotations

import abc
import functools
import inspect
import io
import operator
import pickle
import sys
import typing
from types import ModuleType, UnionType

import pytest

from b12x._lib import runtime_patches as rp


class FakeCuteTensor:
    """Stand-in for ``cutlass.cute.Tensor`` in pure-CPU unit tests."""


class FakeCutePointer:
    """Stand-in for ``cutlass.cute.Pointer`` in pure-CPU unit tests."""


class FakeCuteABC(abc.ABC):
    """Legitimate ``ABCMeta``-backed type that inherits ``type.__or__``."""

    @abc.abstractmethod
    def layout(self) -> None:
        raise NotImplementedError


class FakeCuteProtocol(typing.Protocol):
    """Legitimate ``_ProtocolMeta``-backed type that inherits ``type.__or__``."""


class _SideEffectOperand:
    """Non-type object whose ``__or__``/``__ror__`` must never execute during unpickling."""

    or_called = False
    ror_called = False

    def __or__(self, other):
        type(self).or_called = True
        return FakeCuteTensor | None

    def __ror__(self, other):
        type(self).ror_called = True
        return FakeCuteTensor | None


class _EvilMetaOr(type):
    called = False

    def __or__(cls, other):
        _EvilMetaOr.called = True
        return FakeCuteTensor | None


class _EvilMetaRor(type):
    called = False

    def __ror__(cls, other):
        _EvilMetaRor.called = True
        return FakeCuteTensor | None


class _CustomMetaOrClass(metaclass=_EvilMetaOr):
    """Class whose metaclass overrides ``__or__`` and must be rejected."""


class _CustomMetaRorClass(metaclass=_EvilMetaRor):
    """Class whose metaclass overrides ``__ror__`` and must be rejected."""


def _allowed_non_or_callable(a, b):
    return (a, b)


class _ReducePayload:
    """Pickle helper that emits ``(func, args)`` directly via ``REDUCE``."""

    def __init__(self, func, args):
        self._func = func
        self._args = args

    def __reduce__(self):
        return (self._func, self._args)


def _make_restricted_unpickler_cls(
    *, extra_allowed: dict[tuple[str, str], object] | None = None
):
    allowed: dict[tuple[str, str], object] = {
        ("builtins", "int"): int,
        ("builtins", "str"): str,
        ("builtins", "type"): type,
        ("collections", "OrderedDict"): __import__("collections").OrderedDict,
        ("inspect", "Signature"): inspect.Signature,
        ("inspect", "Parameter"): inspect.Parameter,
        ("inspect", "_ParameterKind"): inspect._ParameterKind,
        ("inspect", "_empty"): inspect._empty,
        (__name__, "FakeCuteTensor"): FakeCuteTensor,
        (__name__, "FakeCutePointer"): FakeCutePointer,
        (__name__, "FakeCuteABC"): FakeCuteABC,
        (__name__, "FakeCuteProtocol"): FakeCuteProtocol,
    }
    if extra_allowed:
        allowed.update(extra_allowed)

    class _RestrictedSignatureUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            key = (module, name)
            if key in allowed:
                return allowed[key]
            raise pickle.UnpicklingError(f"Global '{module}.{name}' is forbidden")

    return _RestrictedSignatureUnpickler


def _install_fake_cutlass_export(
    monkeypatch: pytest.MonkeyPatch,
    unpickler_cls: type | None,
) -> ModuleType:
    cutlass_mod = ModuleType("cutlass")
    cute_mod = ModuleType("cutlass.cute")
    export_pkg = ModuleType("cutlass.cute.export")
    export_mod = ModuleType("cutlass.cute.export.export")
    if unpickler_cls is not None:
        export_mod._RestrictedSignatureUnpickler = unpickler_cls
    export_pkg.export = export_mod
    cute_mod.export = export_pkg
    cutlass_mod.cute = cute_mod

    monkeypatch.setitem(sys.modules, "cutlass", cutlass_mod)
    monkeypatch.setitem(sys.modules, "cutlass.cute", cute_mod)
    monkeypatch.setitem(sys.modules, "cutlass.cute.export", export_pkg)
    monkeypatch.setitem(sys.modules, "cutlass.cute.export.export", export_mod)
    monkeypatch.setattr(rp, "_AOT_SIGNATURE_UNION_PATCHED", False)
    return export_mod


def _restricted_loads(unpickler_cls: type, payload: bytes):
    return unpickler_cls(io.BytesIO(payload)).load()


def test_aot_signature_union_patch_unpickles_pep604_reduce_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PEP 604 ``T | None`` unions serialized via ``_functools.reduce`` + ``_operator.or_`` load."""
    unpickler_cls = _make_restricted_unpickler_cls()
    _install_fake_cutlass_export(monkeypatch, unpickler_cls)

    two_way_payload = pickle.dumps(
        _ReducePayload(functools.reduce, (operator.or_, (FakeCuteTensor, type(None))))
    )
    three_way_payload = pickle.dumps(
        _ReducePayload(
            functools.reduce,
            (operator.or_, (FakeCuteTensor, FakeCutePointer, type(None))),
        )
    )
    abc_payload = pickle.dumps(
        _ReducePayload(functools.reduce, (operator.or_, (FakeCuteABC, type(None))))
    )
    proto_payload = pickle.dumps(
        _ReducePayload(functools.reduce, (operator.or_, (FakeCuteProtocol, type(None))))
    )

    # Unpatched restricted unpickler rejects _functools.reduce (CUTLASS DSL 4.9.0 failure mode).
    with pytest.raises(pickle.UnpicklingError, match="forbidden"):
        _restricted_loads(unpickler_cls, two_way_payload)

    rp._apply_aot_signature_union_patch()
    assert rp._AOT_SIGNATURE_UNION_PATCHED is True

    assert _restricted_loads(unpickler_cls, two_way_payload) == (FakeCuteTensor | None)
    assert _restricted_loads(unpickler_cls, three_way_payload) == (
        FakeCuteTensor | FakeCutePointer | None
    )
    assert _restricted_loads(unpickler_cls, abc_payload) == (FakeCuteABC | None)
    assert _restricted_loads(unpickler_cls, proto_payload) == (FakeCuteProtocol | None)

    # Both C and pure-Python spellings map strictly to the guarded reducer and private sentinel.
    inst = unpickler_cls(io.BytesIO(b""))
    assert inst.find_class("_functools", "reduce") is rp._safe_union_reduce
    assert inst.find_class("functools", "reduce") is rp._safe_union_reduce
    assert inst.find_class("_operator", "or_") is rp._UNION_OR_SENTINEL
    assert inst.find_class("operator", "or_") is rp._UNION_OR_SENTINEL
    with pytest.raises(pickle.UnpicklingError, match="Direct operator.or_"):
        rp._UNION_OR_SENTINEL(FakeCuteTensor, type(None))


def test_aot_signature_union_patch_unpickles_live_inspect_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ``inspect.Signature`` carrying PEP 604 ``FakeCuteTensor | None`` annotations round-trips."""
    unpickler_cls = _make_restricted_unpickler_cls()
    _install_fake_cutlass_export(monkeypatch, unpickler_cls)

    tensor_opt = FakeCuteTensor | None
    ptr_opt = FakeCutePointer | None
    assert isinstance(tensor_opt, UnionType)
    assert isinstance(ptr_opt, UnionType)

    sig = inspect.Signature(
        parameters=[
            inspect.Parameter(
                "x",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=FakeCuteTensor,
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
    payload = pickle.dumps(sig)

    if sys.version_info < (3, 14):
        # Python 3.10-3.13 pickles types.UnionType via _functools.reduce + _operator.or_.
        with pytest.raises(pickle.UnpicklingError, match="forbidden"):
            _restricted_loads(unpickler_cls, payload)

        rp._apply_aot_signature_union_patch()
        loaded = _restricted_loads(unpickler_cls, payload)
        assert loaded == sig
        assert loaded.parameters["opt_tensor"].annotation == tensor_opt
        assert loaded.parameters["opt_ptr"].annotation == ptr_opt
    else:
        # Python 3.14+ pickles unions via _operator.getitem + typing.Union; still verify
        # PEP 604 reduce-based signatures authored on Python 3.10-3.13 load cleanly.
        legacy_sig_payload = pickle.dumps(
            inspect.Signature(
                parameters=[
                    inspect.Parameter(
                        "opt_tensor",
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        default=None,
                        annotation=_ReducePayload(
                            functools.reduce,
                            (operator.or_, (FakeCuteTensor, type(None))),
                        ),
                    )
                ]
            )
        )
        with pytest.raises(pickle.UnpicklingError, match="forbidden"):
            _restricted_loads(unpickler_cls, legacy_sig_payload)

        rp._apply_aot_signature_union_patch()
        loaded = _restricted_loads(unpickler_cls, legacy_sig_payload)
        assert loaded.parameters["opt_tensor"].annotation == tensor_opt


def test_aot_signature_union_patch_rejects_bare_operator_or_reduce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bare ``REDUCE`` payloads calling ``operator.or_`` directly are rejected without side effects."""
    _SideEffectOperand.or_called = False
    _SideEffectOperand.ror_called = False
    unpickler_cls = _make_restricted_unpickler_cls(
        extra_allowed={(__name__, "_SideEffectOperand"): _SideEffectOperand}
    )
    _install_fake_cutlass_export(monkeypatch, unpickler_cls)
    rp._apply_aot_signature_union_patch()

    for operands in [
        (_SideEffectOperand(), int),
        (int, _SideEffectOperand()),
        (1, 2),
        ({"a": 1}, {"b": 2}),
        (FakeCuteTensor, type(None)),
    ]:
        bare_or_payload = pickle.dumps(_ReducePayload(operator.or_, operands))
        with pytest.raises(pickle.UnpicklingError, match="Direct operator.or_"):
            _restricted_loads(unpickler_cls, bare_or_payload)

    assert _SideEffectOperand.or_called is False
    assert _SideEffectOperand.ror_called is False


def test_aot_signature_union_patch_rejects_arbitrary_callables_metaclasses_and_malformed_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only sentinel-backed ``operator.or_`` over >=2 safe type annotations is allowed."""
    _SideEffectOperand.or_called = False
    _SideEffectOperand.ror_called = False
    _EvilMetaOr.called = False
    _EvilMetaRor.called = False
    unpickler_cls = _make_restricted_unpickler_cls(
        extra_allowed={
            (__name__, "_allowed_non_or_callable"): _allowed_non_or_callable,
            (__name__, "_SideEffectOperand"): _SideEffectOperand,
            (__name__, "_CustomMetaOrClass"): _CustomMetaOrClass,
            (__name__, "_CustomMetaRorClass"): _CustomMetaRorClass,
            ("typing", "Final"): typing.Final,
        }
    )
    _install_fake_cutlass_export(monkeypatch, unpickler_cls)
    rp._apply_aot_signature_union_patch()

    # Non-allowlisted globals remain forbidden by the underlying restricted unpickler.
    inst = unpickler_cls(io.BytesIO(b""))
    for module, name in [
        ("os", "system"),
        ("subprocess", "Popen"),
        ("builtins", "eval"),
        ("builtins", "exec"),
        ("functools", "partial"),
        ("_operator", "add"),
        ("operator", "getitem"),
    ]:
        with pytest.raises(pickle.UnpicklingError, match="forbidden"):
            inst.find_class(module, name)

    # Raw operator.or_ passed directly (not via sentinel) is rejected by _safe_union_reduce.
    with pytest.raises(pickle.UnpicklingError, match="operator.or_"):
        rp._safe_union_reduce(operator.or_, (FakeCuteTensor, type(None)))

    # Passing any callable other than the union-or sentinel to reduce is rejected.
    bad_func_payload = pickle.dumps(
        _ReducePayload(
            functools.reduce, (_allowed_non_or_callable, (FakeCuteTensor, type(None)))
        )
    )
    with pytest.raises(pickle.UnpicklingError, match="operator.or_"):
        _restricted_loads(unpickler_cls, bad_func_payload)

    # Non-type operands (ints, dicts, bare None) are rejected with pickle.UnpicklingError.
    for bad_operands in [
        (1, 2),
        ({"a": 1}, {"b": 2}),
        (None, None),
        (FakeCuteTensor, None),
    ]:
        bad_operand_payload = pickle.dumps(
            _ReducePayload(functools.reduce, (operator.or_, bad_operands))
        )
        with pytest.raises(pickle.UnpicklingError, match="type annotation operands"):
            _restricted_loads(unpickler_cls, bad_operand_payload)

    # Custom object __or__/__ror__ must never execute.
    for side_effect_operands in [
        (_SideEffectOperand(), FakeCuteTensor),
        (FakeCuteTensor, _SideEffectOperand()),
    ]:
        side_effect_payload = pickle.dumps(
            _ReducePayload(functools.reduce, (operator.or_, side_effect_operands))
        )
        with pytest.raises(pickle.UnpicklingError, match="type annotation operands"):
            _restricted_loads(unpickler_cls, side_effect_payload)
    assert _SideEffectOperand.or_called is False
    assert _SideEffectOperand.ror_called is False

    # Classes whose metaclasses override __or__ or __ror__ are rejected without invocation.
    for meta_operands in [
        (_CustomMetaOrClass, FakeCuteTensor),
        (FakeCuteTensor, _CustomMetaRorClass),
    ]:
        meta_payload = pickle.dumps(
            _ReducePayload(functools.reduce, (operator.or_, meta_operands))
        )
        with pytest.raises(pickle.UnpicklingError, match="type annotation operands"):
            _restricted_loads(unpickler_cls, meta_payload)
    assert _EvilMetaOr.called is False
    assert _EvilMetaRor.called is False

    # Incompatible typing operands fail with pickle.UnpicklingError (never raw TypeError).
    incompatible_typing_payload = pickle.dumps(
        _ReducePayload(functools.reduce, (operator.or_, (typing.Final, FakeCuteTensor)))
    )
    with pytest.raises(pickle.UnpicklingError, match="combine union operands"):
        _restricted_loads(unpickler_cls, incompatible_typing_payload)

    # Non-iterable operand container fails with pickle.UnpicklingError (never raw TypeError).
    non_iterable_payload = pickle.dumps(
        _ReducePayload(functools.reduce, (operator.or_, 123))
    )
    with pytest.raises(pickle.UnpicklingError, match="must be iterable"):
        _restricted_loads(unpickler_cls, non_iterable_payload)

    # Duplicate type collapsing to a non-union fails with pickle.UnpicklingError.
    non_union_result_payload = pickle.dumps(
        _ReducePayload(functools.reduce, (operator.or_, (int, int)))
    )
    with pytest.raises(pickle.UnpicklingError, match="must produce a union type"):
        _restricted_loads(unpickler_cls, non_union_result_payload)

    # Fewer than two operands are rejected.
    for short_operands in [(), (FakeCuteTensor,)]:
        short_payload = pickle.dumps(
            _ReducePayload(functools.reduce, (operator.or_, short_operands))
        )
        with pytest.raises(pickle.UnpicklingError, match="at least two"):
            _restricted_loads(unpickler_cls, short_payload)

    # Wrong-arity reduce calls (0, 1, or 3 args) fail with pickle.UnpicklingError.
    for bad_arity_args in [
        (),
        (operator.or_,),
        (operator.or_, (FakeCuteTensor,), type(None)),
    ]:
        bad_arity_payload = pickle.dumps(
            _ReducePayload(functools.reduce, bad_arity_args)
        )
        with pytest.raises(pickle.UnpicklingError, match="exactly two arguments"):
            _restricted_loads(unpickler_cls, bad_arity_payload)


def test_aot_signature_union_patch_is_idempotent_and_noop_on_legacy_cutlass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patch is idempotent (including across flag resets) and no-ops on CUTLASS < 4.9.0."""
    # Legacy CUTLASS (< 4.9.0): no _RestrictedSignatureUnpickler attribute.
    _install_fake_cutlass_export(monkeypatch, None)
    rp._apply_aot_signature_union_patch()
    assert rp._AOT_SIGNATURE_UNION_PATCHED is False

    # Modern CUTLASS (>= 4.9.0): repeated application does not double-wrap find_class.
    unpickler_cls = _make_restricted_unpickler_cls()
    _install_fake_cutlass_export(monkeypatch, unpickler_cls)
    rp._apply_aot_signature_union_patch()
    first_wrapped = unpickler_cls.find_class
    rp._apply_aot_signature_union_patch()
    assert unpickler_cls.find_class is first_wrapped

    # Even if the module-level flag is reset (e.g., alias import), sentinel prevents re-wrapping.
    monkeypatch.setattr(rp, "_AOT_SIGNATURE_UNION_PATCHED", False)
    rp._apply_aot_signature_union_patch()
    assert unpickler_cls.find_class is first_wrapped
    assert rp._AOT_SIGNATURE_UNION_PATCHED is True


def test_aot_signature_union_patch_respects_kill_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``B12X_DISABLE_CUTLASS_RUNTIME_PATCHES=1`` prevents patching the restricted unpickler."""
    unpickler_cls = _make_restricted_unpickler_cls()
    _install_fake_cutlass_export(monkeypatch, unpickler_cls)
    original_find_class = unpickler_cls.find_class

    monkeypatch.setenv("B12X_DISABLE_CUTLASS_RUNTIME_PATCHES", "1")
    rp.apply_cutlass_runtime_patches()
    assert rp._AOT_SIGNATURE_UNION_PATCHED is False
    assert unpickler_cls.find_class is original_find_class
