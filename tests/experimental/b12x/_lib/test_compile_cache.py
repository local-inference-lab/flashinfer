"""Compile-cache rooting: the highest-risk mechanical edit of the restructure.

Wrong fingerprint root ⇒ silent stale disk-cache hits (running old kernels),
so these assertions are load-bearing.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

compiler = importlib.import_module("b12x._lib.compiler")


def test_package_root_is_the_b12x_package():
    root = compiler._PACKAGE_ROOT
    assert root.name == "b12x", root
    assert (root / "_lib" / "compiler.py").is_file()


def test_clear_compile_cache_resets_source_discovery(monkeypatch):
    from b12x._lib import source_dependencies

    compiler.clear_compile_cache()
    discover = source_dependencies._discover_callable_sources
    calls = []

    def tracked(*args):
        calls.append(args)
        return discover(*args)

    monkeypatch.setattr(source_dependencies, "_discover_callable_sources", tracked)
    before = compiler._target_source_fingerprint(compiler.compile)
    assert compiler._target_source_fingerprint(compiler.compile) == before
    assert len(calls) == 1
    compiler.clear_compile_cache()
    assert compiler._target_source_fingerprint(compiler.compile) == before
    assert len(calls) == 2


def test_cache_dir_resolution_order(monkeypatch):
    for name in ("B12X_COMPILE_CACHE_DIR", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)

    assert compiler._cute_compile_cache_dir() == (
        Path.home() / ".cache" / "b12x" / "compile"
    )

    monkeypatch.setenv("XDG_CACHE_HOME", "/xdg")
    assert compiler._cute_compile_cache_dir() == Path("/xdg/b12x/compile")

    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", "/explicit")
    assert compiler._cute_compile_cache_dir() == Path("/explicit")


def test_disk_cache_key_includes_device_arch_and_forwards_ordinal(monkeypatch):
    compile_callable = object()
    seen = {"calls": 0}

    def _fake_device_arch_key(ordinal):
        seen["calls"] += 1
        seen["ordinal"] = ordinal
        return ("cuda", (12, 1), 48)

    monkeypatch.setattr(compiler, "_current_device_ordinal", lambda: 3)
    monkeypatch.setattr(compiler, "_device_arch_key", _fake_device_arch_key)
    monkeypatch.setattr(
        compiler,
        "_static_compile_cache_context",
        lambda _callable: (
            "toolchain",
            (),
        ),
    )

    payload = compiler._compile_disk_cache_payload(
        compile_callable,
        test_disk_cache_key_includes_device_arch_and_forwards_ordinal,
        (),
        {},
    )
    repeated_payload = compiler._compile_disk_cache_payload(
        compile_callable,
        test_disk_cache_key_includes_device_arch_and_forwards_ordinal,
        (),
        {},
    )

    assert payload[0] == "b12x_cute_compile_cache_v5"
    assert payload[4] == ("cuda", (12, 1), 48)
    assert repeated_payload == payload
    assert seen["ordinal"] == 3
    assert seen["calls"] == 1


def _disable_live_green_ctx_probe(monkeypatch) -> None:
    import sys

    for name in (
        "b12x._lib.utils.device",
        "flashinfer.experimental.b12x._lib.utils.device",
    ):
        dev_mod = sys.modules.get(name)
        if dev_mod is not None:
            monkeypatch.setattr(
                dev_mod, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
            )
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        monkeypatch.setattr(torch_mod.cuda, "is_initialized", lambda: False)


def test_device_arch_key_retries_after_unavailable(monkeypatch):
    torch = pytest.importorskip("torch")
    _disable_live_green_ctx_probe(monkeypatch)
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert compiler._device_arch_key() is None
    assert compiler._DEVICE_ARCH_KEYS == {}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(major=12, minor=1, multi_processor_count=48),
    )
    expected = ("cuda", (12, 1), 48)
    assert compiler._device_arch_key() == expected
    assert {0: expected} == compiler._DEVICE_ARCH_KEYS


def test_device_arch_key_is_memoized_per_ordinal(monkeypatch):
    torch = pytest.importorskip("torch")
    _disable_live_green_ctx_probe(monkeypatch)
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    boards = {0: (12, 0, 170), 1: (12, 1, 48)}
    probes = {0: 0, 1: 0}
    current = {"index": 0}
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current["index"])

    def _properties(device):
        probes[device] += 1
        return SimpleNamespace(
            major=boards[device][0],
            minor=boards[device][1],
            multi_processor_count=boards[device][2],
        )

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        _properties,
    )

    assert compiler._device_arch_key() == ("cuda", (12, 0), 170)
    current["index"] = 1
    assert compiler._device_arch_key() == ("cuda", (12, 1), 48)
    assert compiler._device_arch_key(0) == ("cuda", (12, 0), 170)
    assert compiler._DEVICE_ARCH_KEYS == {
        0: ("cuda", (12, 0), 170),
        1: ("cuda", (12, 1), 48),
    }
    assert probes == {0: 1, 1: 1}
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: (_ for _ in ()).throw(
            AssertionError("cached architecture was re-probed")
        ),
    )
    assert compiler._device_arch_key(0) == ("cuda", (12, 0), 170)


def test_disk_payload_retries_architecture_probe_failure(monkeypatch):
    torch = pytest.importorskip("torch")
    _disable_live_green_ctx_probe(monkeypatch)
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        compiler,
        "_static_compile_cache_context",
        lambda _callable: ("toolchain", ()),
    )
    attempts = {"count": 0}

    def _properties(_device):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("transient CUDA probe failure")
        return SimpleNamespace(major=12, minor=0, multi_processor_count=170)

    monkeypatch.setattr(torch.cuda, "get_device_properties", _properties)
    compile_callable = object()

    first = compiler._compile_disk_cache_payload(
        compile_callable,
        test_disk_payload_retries_architecture_probe_failure,
        (),
        {},
    )
    second = compiler._compile_disk_cache_payload(
        compile_callable,
        test_disk_payload_retries_architecture_probe_failure,
        (),
        {},
    )
    third = compiler._compile_disk_cache_payload(
        compile_callable,
        test_disk_payload_retries_architecture_probe_failure,
        (),
        {},
    )

    assert first[4] is None
    assert second[4] == ("cuda", (12, 0), 170)
    assert third == second
    assert attempts["count"] == 2


def test_explicit_cache_payload_includes_device_arch(monkeypatch):
    compile_callable = object()
    device_arch = ("cuda", (12, 1), 48)
    compile_options = ("--opt-level=2",)
    monkeypatch.setattr(compiler, "_current_device_ordinal", lambda: 7)
    monkeypatch.setattr(
        compiler,
        "_device_arch_key",
        lambda ordinal: device_arch if ordinal == 7 else None,
    )
    monkeypatch.setattr(
        compiler,
        "_static_compile_cache_context",
        lambda _callable: (
            (("python", "cpython", (3, 12, 0)),),
            compile_options,
        ),
    )
    compile_spec = compiler.KernelCompileSpec.from_facts(
        "test.arch.cache",
        1,
        ("rows", 8),
    )
    kwargs = {"mode": "test"}
    kwargs_json, kwargs_hash = compiler._compile_kwargs_json_key(kwargs)

    payload = compiler._compile_disk_cache_payload(
        compile_callable,
        test_explicit_cache_payload_includes_device_arch,
        (),
        kwargs,
        compile_spec,
    )

    assert len(payload) == 10
    assert payload[0] == "b12x_cute_compile_cache_v8_explicit_spec"
    assert payload[4] == device_arch
    assert payload[5:10] == (
        compile_spec.hash_key,
        compile_spec.json_key,
        kwargs_hash,
        kwargs_json,
        compile_options,
    )


def test_architecture_unavailable_disables_disk_cache(monkeypatch):
    monkeypatch.setenv("B12X_COMPILE_DISK_CACHE", "1")
    payload = (
        "b12x_cute_compile_cache_v5",
        ("function", "test", "kernel"),
        "package",
        "toolchain",
        None,
        (),
        (),
        (),
        (),
    )

    assert not compiler._cute_compile_disk_cache_enabled_for_payload(payload)


def test_explicit_memory_cache_hit_skips_freeze_and_disk_payload(monkeypatch):
    cute = pytest.importorskip("cutlass.cute")
    compile_callable = object()
    compiled = object()
    compile_spec = compiler.KernelCompileSpec.from_facts(
        "test.arch.hot_path",
        1,
        ("rows", 8),
    )
    monkeypatch.setattr(cute, "compile", compile_callable)
    monkeypatch.setattr(
        compiler,
        "_device_arch_key",
        lambda _ordinal: (_ for _ in ()).throw(
            AssertionError("memory hit probed the device architecture")
        ),
    )
    monkeypatch.setattr(compiler, "_memory_cache_get", lambda key: compiled)
    monkeypatch.setattr(
        compiler,
        "_compile_disk_cache_payload",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("memory hit rebuilt the disk payload")
        ),
    )
    runtime_control = importlib.import_module("b12x._lib.runtime_control")

    with runtime_control.kernel_resolution_guard("cached compile remains launchable"):
        assert (
            compiler.compile(
                test_explicit_memory_cache_hit_skips_freeze_and_disk_payload,
                compile_spec=compile_spec,
            )
            is compiled
        )


def test_frozen_memory_miss_rejects_before_disk_cache_load(monkeypatch):
    cute = pytest.importorskip("cutlass.cute")
    runtime_control = importlib.import_module("b12x._lib.runtime_control")
    compile_spec = compiler.KernelCompileSpec.from_facts(
        "test.freeze.disk_hit",
        1,
        ("rows", 8),
    )
    monkeypatch.setattr(cute, "compile", object())
    monkeypatch.setattr(compiler, "_memory_cache_get", lambda _key: None)
    monkeypatch.setattr(
        compiler,
        "_compile_disk_cache_payload",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("frozen miss built a persistent-cache payload")
        ),
    )
    monkeypatch.setattr(
        compiler,
        "_load_cute_compile_from_disk",
        lambda _key: (_ for _ in ()).throw(
            AssertionError("frozen miss loaded a persistent module")
        ),
    )

    with runtime_control.kernel_resolution_guard("disk hits must not bypass freeze"):
        with pytest.raises(runtime_control.KernelResolutionFrozenError):
            compiler.compile(
                test_frozen_memory_miss_rejects_before_disk_cache_load,
                compile_spec=compile_spec,
            )


@pytest.mark.parametrize("explicit", [False, True])
def test_matching_silicon_shares_disk_artifacts_but_not_loaded_handles(
    monkeypatch,
    explicit,
):
    torch = pytest.importorskip("torch")
    _disable_live_green_ctx_probe(monkeypatch)
    current = {"ordinal": 0}
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
    monkeypatch.setattr(compiler, "_current_device_ordinal", lambda: current["ordinal"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    boards = {
        0: SimpleNamespace(
            major=12,
            minor=1,
            multi_processor_count=48,
            uuid="first",
            name="A",
            total_memory=1,
        ),
        1: SimpleNamespace(
            major=12,
            minor=1,
            multi_processor_count=48,
            uuid="second",
            name="B",
            total_memory=2,
        ),
        2: SimpleNamespace(major=12, minor=0, multi_processor_count=48),
        3: SimpleNamespace(major=12, minor=1, multi_processor_count=40),
    }
    monkeypatch.setattr(torch.cuda, "get_device_properties", boards.__getitem__)
    callable_ = object()
    spec = (
        compiler.KernelCompileSpec.from_facts("test.portable", 1, ("rows", 8))
        if explicit
        else None
    )
    disk, memory = [], []
    for ordinal in boards:
        current["ordinal"] = ordinal
        args = (
            callable_,
            test_matching_silicon_shares_disk_artifacts_but_not_loaded_handles,
            (),
            {},
            spec,
        )
        disk.append(compiler._build_compile_disk_cache_key(*args))
        memory.append(compiler._compile_memory_cache_key(*args))
    assert disk[0] == disk[1]
    assert len(set(disk)) == 3
    assert len(set(memory)) == 4


def test_offline_compile_identity_matches_parent_without_cuda_probing(monkeypatch):
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
    compiler._configure_offline_compile_target(7, (12, 1), 48)
    assert compiler._device_arch_key(7) == ("cuda", (12, 1), 48)
    with pytest.raises(RuntimeError, match="cannot change"):
        compiler._configure_offline_compile_target(7, (12, 0), 48)


@pytest.mark.parametrize("explicit", [False, True])
def test_device_arch_and_cache_keys_respect_limit_active_sm_count(
    monkeypatch,
    explicit,
):
    torch = pytest.importorskip("torch")
    from b12x._lib.utils import device as device_utils

    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_current_device_ordinal", lambda: 0)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    probes = {"count": 0}

    def _props(_device):
        probes["count"] += 1
        return SimpleNamespace(major=12, minor=1, multi_processor_count=48)

    monkeypatch.setattr(torch.cuda, "get_device_properties", _props)

    callable_ = object()
    spec = (
        compiler.KernelCompileSpec.from_facts("test.sm_budget", 1, ("rows", 8))
        if explicit
        else None
    )
    args = (
        callable_,
        test_device_arch_and_cache_keys_respect_limit_active_sm_count,
        (),
        {},
        spec,
    )

    uncapped_arch = compiler._device_arch_key(0)
    uncapped_disk = compiler._build_compile_disk_cache_key(*args)
    uncapped_mem = compiler._compile_memory_cache_key(*args)
    assert uncapped_arch == ("cuda", (12, 1), 48)
    assert compiler._DEVICE_ARCH_KEYS == {0: ("cuda", (12, 1), 48)}
    assert probes["count"] == 1

    with device_utils.limit_active_sm_count(46, device=0):
        capped_arch = compiler._device_arch_key(0)
        capped_disk = compiler._build_compile_disk_cache_key(*args)
        capped_mem = compiler._compile_memory_cache_key(*args)
        assert capped_arch == ("cuda", (12, 1), 46)
        # Physical memo table stays unmutated while effective key clamps to 46.
        assert compiler._DEVICE_ARCH_KEYS == {0: ("cuda", (12, 1), 48)}
        assert capped_disk != uncapped_disk
        assert capped_mem != uncapped_mem

    # Exiting restores the 48-SM keys without re-probing get_device_properties.
    assert compiler._device_arch_key(0) == ("cuda", (12, 1), 48)
    assert compiler._build_compile_disk_cache_key(*args) == uncapped_disk
    assert compiler._compile_memory_cache_key(*args) == uncapped_mem
    assert probes["count"] == 1

    # Offline worker configured for 46 SMs computes the exact same disk cache key.
    with monkeypatch.context() as worker_mp:
        worker_mp.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
        worker_mp.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
        worker_mp.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
        worker_mp.setattr(compiler, "_OFFLINE_CUTE_NO_JIT", False)
        compiler._configure_offline_compile_target(0, (12, 1), 46)
        assert compiler._device_arch_key(0) == ("cuda", (12, 1), 46)
        assert compiler._build_compile_disk_cache_key(*args) == capped_disk


def test_memory_cache_key_normalizes_primary_ctx_and_matches_across_phases(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    from b12x._lib import compile_plan, runtime_control
    from b12x._lib.utils import device as device_utils
    from b12x.preparation._measurement import no_compilation

    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_current_device_ordinal", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(major=12, minor=1, multi_processor_count=48),
    )

    green_sms = {"value": 48}
    monkeypatch.setattr(
        device_utils,
        "_active_green_ctx_sm_count",
        lambda *_a, **_kw: green_sms["value"],
    )

    callable_ = object()
    spec = compiler.KernelCompileSpec.from_facts("test.sm_cap.parity", 1, ("rows", 8))
    args = (
        callable_,
        test_memory_cache_key_normalizes_primary_ctx_and_matches_across_phases,
        (),
        {},
        spec,
    )

    def _keys_across_phases():
        eager = compiler._compile_memory_cache_key(*args)
        with compile_plan.plan_compilations():
            planned = compiler._compile_memory_cache_key(*args)
        with no_compilation():
            no_comp = compiler._compile_memory_cache_key(*args)
        with runtime_control.kernel_resolution_guard("frozen"):
            frozen = compiler._compile_memory_cache_key(*args)
        return eager, planned, no_comp, frozen

    # (a) Primary context returning physical_sms (48) normalizes to None everywhere.
    assert compiler._effective_sm_cap(0) is None
    eager_48, planned_48, no_comp_48, frozen_48 = _keys_across_phases()
    assert eager_48 == planned_48 == no_comp_48 == frozen_48
    assert all(
        not (isinstance(part, tuple) and part and part[0] == "sm_cap")
        for part in eager_48
    )

    # Redundant limit_active_sm_count(48) also normalizes to None.
    with device_utils.limit_active_sm_count(48, device=0):
        assert compiler._effective_sm_cap(0) is None
        assert compiler._compile_memory_cache_key(*args) == eager_48

    # (b) Partitioned cap via limit_active_sm_count(46) matches live 46-SM Green Context.
    with device_utils.limit_active_sm_count(46, device=0):
        assert compiler._effective_sm_cap(0) == 46
        lim_keys = _keys_across_phases()
        lim_disk = compiler._build_compile_disk_cache_key(*args)
    assert len(set(lim_keys)) == 1
    assert ("sm_cap", 46) in lim_keys[0]
    assert lim_keys[0] != eager_48

    green_sms["value"] = 46
    assert compiler._effective_sm_cap(0) == 46
    gc_keys = _keys_across_phases()
    gc_disk = compiler._build_compile_disk_cache_key(*args)
    assert len(set(gc_keys)) == 1
    assert gc_keys[0] == lim_keys[0]
    assert gc_disk == lim_disk


def test_compile_sm_cap_parity_planning_in_process_no_compilation_and_freeze(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    cute = pytest.importorskip("cutlass.cute")
    from collections import OrderedDict
    from b12x._lib import compile_pool, runtime_control
    from b12x._lib.utils import device as device_utils
    from b12x.preparation._measurement import no_compilation

    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_MEMORY_CACHE", OrderedDict())
    monkeypatch.setattr(compiler, "_current_device_ordinal", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(major=12, minor=1, multi_processor_count=48),
    )

    green_sms = {"value": 48}
    monkeypatch.setattr(
        device_utils,
        "_active_green_ctx_sm_count",
        lambda *_a, **_kw: green_sms["value"],
    )

    disk_store: dict[str, object] = {}
    disk_loads = {"count": 0}
    compile_calls = {"count": 0}

    def _fake_load_from_disk(cache_key: str):
        disk_loads["count"] += 1
        return disk_store.get(cache_key)

    def _fake_call_cute_compile(compile_callable, func, args, call_kwargs, **_kw):
        del compile_callable, func, args, call_kwargs
        compile_calls["count"] += 1
        sms = device_utils.clamp_sm_count(0, 48)
        obj = SimpleNamespace(tag=f"compiled_{sms}_{compile_calls['count']}", sms=sms)
        return obj

    def _fake_save_to_disk(cache_key: str, compiled, *_a, **_kw):
        disk_store[cache_key] = compiled

    monkeypatch.setattr(cute, "compile", object())
    monkeypatch.setattr(compiler, "_load_cute_compile_from_disk", _fake_load_from_disk)
    monkeypatch.setattr(compiler, "_store_cute_compile_to_disk", _fake_save_to_disk)
    monkeypatch.setattr(compiler, "_call_cute_compile", _fake_call_cute_compile)

    spec = compiler.KernelCompileSpec.from_facts("test.sm_cap.e2e", 1, ("rows", 16))

    def _factory():
        return compiler.compile(_factory, compile_spec=spec)

    job = SimpleNamespace(factory="test:_factory", invoke=_factory)

    # 1. Unpartitioned primary context (green_sms == 48):
    #    plan -> compile_in_process -> no_compilation -> frozen compile all share one entry.
    plan_48 = compile_pool.describe_compilation(job)
    compile_pool.compile_in_process((plan_48,))
    assert compile_calls["count"] == 1
    loads_before_48 = disk_loads["count"]
    with no_compilation():
        loaded_48 = _factory()
    assert disk_loads["count"] == loads_before_48
    assert loaded_48.sms == 48
    with runtime_control.kernel_resolution_guard("frozen unpartitioned"):
        assert _factory() is loaded_48

    # 2. Prepare under limit_active_sm_count(46) with primary ctx green_sms == 48,
    #    then exit scope and serve frozen on a live 46-SM Green Context stream.
    with device_utils.limit_active_sm_count(46, device=0):
        plan_46 = compile_pool.describe_compilation(job)
        assert plan_46.programs != plan_48.programs
        compile_pool.compile_in_process((plan_46,))
        assert compile_calls["count"] == 2
        loads_before_46 = disk_loads["count"]
        with no_compilation():
            loaded_46 = _factory()
        assert disk_loads["count"] == loads_before_46
        assert loaded_46.sms == 46
        assert loaded_46 is not loaded_48

    green_sms["value"] = 46
    with runtime_control.kernel_resolution_guard("frozen green ctx"):
        assert _factory() is loaded_46

    # 3. Live 46-SM Green Context compile_in_process() without limit_active_sm_count
    #    must not alias the cached 48-SM entry and must not poison the 48-SM slot.
    mem_key_46 = compiler._compile_memory_cache_key(
        cute.compile, _factory, (), {}, spec
    )
    compiler._MEMORY_CACHE.pop(mem_key_46, None)
    disk_store.pop(plan_46.programs[0].key, None)
    plan_46_live = compile_pool.describe_compilation(job)
    assert plan_46_live.programs == plan_46.programs
    compile_pool.compile_in_process((plan_46_live,))
    assert compile_calls["count"] == 3
    with no_compilation():
        loaded_46_live = _factory()
    assert loaded_46_live.sms == 46
    assert loaded_46_live is not loaded_48

    green_sms["value"] = 48
    with runtime_control.kernel_resolution_guard("primary stream unpoisoned"):
        assert _factory() is loaded_48


@pytest.mark.parametrize("explicit", [False, True])
def test_compile_probes_green_ctx_once_per_call_and_skips_uninitialized_cuda(
    monkeypatch,
    explicit,
):
    torch = pytest.importorskip("torch")
    cute = pytest.importorskip("cutlass.cute")
    import sys
    from collections import OrderedDict
    from b12x._lib import compile_plan
    from b12x._lib.utils import device as device_utils

    # Part A: before CUDA init and without utils.device loaded, _effective_sm_cap
    # returns None without calling torch.cuda.is_available() or importing utils.device.
    with monkeypatch.context() as cold_mp:
        cold_mp.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
        cold_mp.delitem(sys.modules, "b12x._lib.utils.device", raising=False)
        cold_mp.delitem(
            sys.modules,
            "flashinfer.experimental.b12x._lib.utils.device",
            raising=False,
        )
        cold_mp.setattr(torch.cuda, "is_initialized", lambda: False)
        cold_mp.setattr(
            torch.cuda,
            "is_available",
            lambda: (_ for _ in ()).throw(
                AssertionError("_effective_sm_cap called torch.cuda.is_available()")
            ),
        )
        assert compiler._effective_sm_cap(0) is None
        assert "b12x._lib.utils.device" not in sys.modules

    # Part B: compile() probes _active_green_ctx_sm_count at most once per call.
    monkeypatch.setattr(compiler, "_DEVICE_ARCH_KEYS", {})
    monkeypatch.setattr(compiler, "_DEVICE_COMPILE_CACHE_CONTEXTS", {})
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setattr(compiler, "_MEMORY_CACHE", OrderedDict())
    monkeypatch.setattr(compiler, "_current_device_ordinal", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(major=12, minor=1, multi_processor_count=48),
    )

    probes = {"count": 0}

    def _counting_green_ctx(*_a, **_kw):
        probes["count"] += 1
        return 46

    monkeypatch.setattr(device_utils, "_active_green_ctx_sm_count", _counting_green_ctx)
    monkeypatch.setattr(cute, "compile", object())
    monkeypatch.setattr(compiler, "_load_cute_compile_from_disk", lambda _k: None)
    monkeypatch.setattr(
        compiler, "_store_cute_compile_to_disk", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        compiler, "_call_cute_compile", lambda *_a, **_kw: SimpleNamespace(ok=True)
    )

    spec = (
        compiler.KernelCompileSpec.from_facts("test.single_probe", 1, ("rows", 8))
        if explicit
        else None
    )

    def _target():
        return None

    with compile_plan.plan_compilations():
        compiler.compile(_target, compile_spec=spec)
    assert probes["count"] == 1

    probes["count"] = 0
    compiled = compiler.compile(_target, compile_spec=spec)
    assert probes["count"] == 1

    probes["count"] = 0
    assert compiler.compile(_target, compile_spec=spec) is compiled
    assert probes["count"] == 1
