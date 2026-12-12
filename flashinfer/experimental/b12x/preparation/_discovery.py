"""Persistent program discovery from metadata factories and their source closure."""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib.util
import inspect
import json
import os
import pickle
import sys
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from b12x._lib.compile_plan import ProgramKey
from b12x._lib.compile_pool import CompilationPlan
from b12x._lib.source_dependencies import (
    _Imports,
    callable_source,
    canonical_module,
    source_dependencies,
)
from ._cache import digest
from .types import FrozenMapping


def _external_package_root(top_package: str) -> Path | None:
    if not top_package or top_package == "__main__":
        return None
    try:
        spec = importlib.util.find_spec(top_package)
    except (ImportError, ModuleNotFoundError, ValueError, AttributeError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    locations = list(spec.submodule_search_locations)
    if not locations:
        return None
    root = Path(locations[0]).resolve()
    return root if root.is_dir() else None


def _external_module_path(module: str, top_package: str, root: Path) -> Path | None:
    if module == top_package:
        init = root / "__init__.py"
        return init if init.is_file() else None
    if not module.startswith(top_package + "."):
        return None
    path = root.joinpath(*module.split(".")[1:])
    if path.with_suffix(".py").is_file():
        return path.with_suffix(".py")
    if (path / "__init__.py").is_file():
        return path / "__init__.py"
    return None


def _external_closure(
    external_modules: tuple[str, ...], b12x_deps
) -> tuple[tuple[tuple[str, bytes], ...], set[tuple[str, Path]]] | None:
    """Hash external-package AST closures and discover their b12x dependencies."""
    package_roots: dict[str, Path] = {}
    pending: list[tuple[str, str, Path]] = []
    for mod in external_modules:
        top_pkg = mod.partition(".")[0]
        root = package_roots.get(top_pkg)
        if root is None:
            root = _external_package_root(top_pkg)
            if root is None:
                return None
            package_roots[top_pkg] = root
        mod_path = _external_module_path(mod, top_pkg, root)
        if mod_path is None:
            return None
        pending.append((mod, top_pkg, mod_path))

    visited: set[str] = set()
    ext_files: dict[str, bytes] = {}
    b12x_roots: set[tuple[str, Path]] = set()
    lazy_init_without_declared: set[str] = set()
    unresolved_from_bases: set[str] = set()
    while pending:
        name, top_pkg, source = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        try:
            data = source.read_bytes()
            tree = ast.parse(data, filename=str(source))
        except (OSError, SyntaxError):
            return None
        imports = _Imports()
        imports.visit(tree)
        declared = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__b12x_source_dependencies__"
                for t in node.targets
            ):
                try:
                    declared = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    return None
                if not isinstance(declared, (tuple, list)) or not all(
                    isinstance(v, str) for v in declared
                ):
                    return None
        ext_files[name] = hashlib.sha256(data).digest()
        root = package_roots[top_pkg]
        package = (
            name
            if source.name == "__init__.py" or name == top_pkg
            else name.rpartition(".")[0]
        )
        for i in range(1, len(name.split("."))):
            parent = ".".join(name.split(".")[:i])
            parent_path = _external_module_path(parent, top_pkg, root)
            if parent_path is not None and parent not in visited:
                pending.append((parent, top_pkg, parent_path))

        def _bound_external_module(mod_name: str, attr_name: str) -> str:
            loaded = sys.modules.get(mod_name)
            value = vars(loaded).get(attr_name) if loaded is not None else None
            if isinstance(value, ModuleType):
                return canonical_module(value.__name__)
            return canonical_module(getattr(value, "__module__", ""))

        def _has_bound_attr(mod_name: str, attr_name: str) -> bool:
            loaded = sys.modules.get(mod_name)
            return loaded is not None and attr_name in vars(loaded)

        def _add_target(target_name: str, *, required: bool = False) -> bool:
            canon = canonical_module(target_name)
            if canon == "b12x" or canon.startswith("b12x."):
                b_path = b12x_deps.module_path(canon)
                if b_path is not None:
                    b12x_roots.add((canon, b_path))
                    return True
                return not required
            t_pkg = target_name.partition(".")[0]
            if t_pkg in package_roots:
                t_path = _external_module_path(target_name, t_pkg, package_roots[t_pkg])
                if t_path is not None:
                    if target_name not in visited:
                        pending.append((target_name, t_pkg, t_path))
                    return True
                return not required
            return not required

        for node in imports.imports:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    _add_target(alias.name)
                continue
            base = "." * node.level + (node.module or "")
            if node.level:
                try:
                    base = importlib.util.resolve_name(base, package)
                except ValueError:
                    return None
            canon_base = canonical_module(base)
            _add_target(base)
            is_b12x_base = canon_base == "b12x" or canon_base.startswith("b12x.")
            b_base_path = b12x_deps.module_path(canon_base) if is_b12x_base else None
            for alias in node.names:
                sub_name = base + "." + alias.name
                if is_b12x_base:
                    sub_canon = canonical_module(sub_name)
                    sub_path = b12x_deps.module_path(sub_canon)
                    if sub_path is not None:
                        b12x_roots.add((sub_canon, sub_path))
                    bound = b12x_deps._bound_module(canon_base, alias.name)
                    if bound:
                        _add_target(bound, required=False)
                    bound_local = _bound_external_module(
                        name, alias.asname or alias.name
                    )
                    if bound_local and (
                        bound_local == "b12x" or bound_local.startswith("b12x.")
                    ):
                        _add_target(bound_local, required=False)
                    if (
                        b_base_path is not None
                        and b_base_path.name == "__init__.py"
                        and sub_path is None
                    ):
                        # Follow lazy install_lazy_api re-exports from .api even
                        # before the entry point has been accessed in this process.
                        api_mod = canon_base + ".api"
                        api_path = b12x_deps.module_path(api_mod)
                        if api_path is not None:
                            b12x_roots.add((api_mod, api_path))
                else:
                    sub_resolved = _add_target(sub_name, required=True)
                    bound_base = _bound_external_module(base, alias.name)
                    if bound_base:
                        _add_target(bound_base, required=False)
                    bound_local = _bound_external_module(
                        name, alias.asname or alias.name
                    )
                    if bound_local:
                        _add_target(bound_local, required=False)
                    if (
                        not sub_resolved
                        and not bound_base
                        and not bound_local
                        and base.partition(".")[0] in package_roots
                        and (
                            alias.name == "*"
                            or (
                                not _has_bound_attr(base, alias.name)
                                and not _has_bound_attr(
                                    name, alias.asname or alias.name
                                )
                            )
                        )
                    ):
                        unresolved_from_bases.add(base)
        for dep in declared or ():
            if dep.startswith("."):
                try:
                    dep = importlib.util.resolve_name(dep, package)
                except ValueError:
                    return None
            if not _add_target(dep, required=True):
                return None
        for node, lazy_export in imports.dynamic:
            if lazy_export and (source.name == "__init__.py" or name == top_pkg):
                if declared is None:
                    lazy_init_without_declared.add(name)
                continue
            if (
                node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                dependency = node.args[0].value
                if dependency.startswith("."):
                    pkg_arg = (
                        node.args[1]
                        if len(node.args) >= 2
                        else next(
                            (kw.value for kw in node.keywords if kw.arg == "package"),
                            None,
                        )
                    )
                    if not isinstance(pkg_arg, ast.Constant) or not isinstance(
                        pkg_arg.value, str
                    ):
                        if declared is None:
                            return None
                        continue
                    try:
                        dependency = importlib.util.resolve_name(
                            dependency, pkg_arg.value
                        )
                    except ValueError:
                        return None
                _add_target(dependency)
            elif declared is None:
                return None
    if unresolved_from_bases & lazy_init_without_declared:
        return None
    return tuple(sorted(ext_files.items())), b12x_roots


def _compute_modules_source_fingerprint(modules: tuple[str, ...]) -> str | None:
    dependencies = source_dependencies(Path(__file__).resolve().parents[1])
    b12x_roots = []
    external_modules = []
    for module in modules:
        path = dependencies.module_path(module)
        if path is not None:
            b12x_roots.append((module, path))
        else:
            external_modules.append(module)
    if not external_modules:
        return dependencies.fingerprint(tuple(b12x_roots))
    ext = _external_closure(tuple(external_modules), dependencies)
    if ext is None:
        return None
    ext_files, extra_b12x_roots = ext
    all_b12x_roots = tuple(sorted(set(b12x_roots) | extra_b12x_roots))
    b12x_fp = dependencies.fingerprint(all_b12x_roots)
    hasher = hashlib.sha256()
    hasher.update(b"external_v1\0")
    hasher.update(b12x_fp.encode())
    for name, file_digest in ext_files:
        hasher.update(b"\0")
        hasher.update(name.encode())
        hasher.update(b"\0")
        hasher.update(file_digest)
    return hasher.hexdigest()


@lru_cache(maxsize=None)
def _modules_source_fingerprint(modules: tuple[str, ...]) -> str | None:
    return _compute_modules_source_fingerprint(modules)


@lru_cache(maxsize=None)
def _factory_sources(factories):
    modules = tuple(
        sorted(
            {
                *(canonical_module(factory.partition(":")[0]) for factory in factories),
                "b12x.preparation._discovery",
                "b12x._lib.compile_pool",
                "b12x._lib.compile_plan",
                "b12x._lib.compiler",
            }
        )
    )
    return _compute_modules_source_fingerprint(modules)


@lru_cache(maxsize=1024)
def _code_source_info(
    code, mod_name: str, qualname: str
) -> tuple[str, int | None] | None:
    path = getattr(code, "co_filename", None)
    if not path or not Path(path).is_file():
        return None
    return canonical_module(mod_name), int(code.co_firstlineno)


def _callable_source_fingerprint(target) -> str | None:
    """Return a source-closure fingerprint for a callable and its nested callables."""
    pending = [target]
    seen: set[int] = set()
    modules: set[str] = set()
    identities: set[tuple[str, str, int | None]] = set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, functools.partial):
            pending.append(value.func)
            pending.extend(v for v in value.args if callable(v))
            if value.keywords:
                pending.extend(v for v in value.keywords.values() if callable(v))
            continue
        if inspect.ismethod(value):
            owner = (
                value.__self__
                if inspect.isclass(value.__self__)
                else type(value.__self__)
            )
            pending.extend((value.__func__, owner))
            continue
        if not inspect.isfunction(value) and not inspect.isclass(value):
            if callable(value):
                pending.append(type(value))
                continue
            return None
        code = getattr(value, "__code__", None)
        qualname = getattr(value, "__qualname__", getattr(value, "__name__", ""))
        if code is not None and inspect.isfunction(value):
            info = _code_source_info(code, value.__module__, qualname)
            if info is None:
                return None
            canon_mod, lineno = info
        else:
            try:
                mod, _ = callable_source(value)
            except ValueError:
                return None
            canon_mod = canonical_module(mod)
            lineno = None if code is None else int(code.co_firstlineno)
        modules.add(canon_mod)
        identities.add((canon_mod, qualname, lineno))
        if inspect.isclass(value):
            for base in value.__bases__:
                if base is not object:
                    try:
                        callable_source(base)
                    except ValueError:
                        continue
                    pending.append(base)
            for member in vars(value).values():
                if isinstance(member, (staticmethod, classmethod)):
                    pending.append(member.__func__)
                elif inspect.isfunction(member):
                    pending.append(member)
        else:
            wrapped = getattr(value, "__wrapped__", None)
            if wrapped is not None:
                pending.append(wrapped)
            for item in value.__defaults__ or ():
                if callable(item):
                    pending.append(item)
            for item in (value.__kwdefaults__ or {}).values():
                if callable(item):
                    pending.append(item)
            for cell in value.__closure__ or ():
                try:
                    cell_val = cell.cell_contents
                except ValueError:
                    continue
                if callable(cell_val):
                    pending.append(cell_val)
    if not modules:
        return None
    sources = _modules_source_fingerprint(tuple(sorted(modules)))
    if sources is None:
        return None
    return digest(
        {
            "sources": sources,
            "callables": sorted(
                identities,
                key=lambda item: (item[0], item[1], -1 if item[2] is None else item[2]),
            ),
        }
    )


@lru_cache(maxsize=None)
def _static_triton_backend(compute_capability):
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend
    from triton.runtime.cache import triton_key

    major, minor = compute_capability
    backend = make_backend(GPUTarget("cuda", major * 10 + minor, 32))
    return triton_key(), backend, backend.hash()


@lru_cache(maxsize=None)
def _static_compiler_context(compute_capability):
    from cutlass import cute
    from b12x._lib.compiler import _static_compile_cache_context
    from b12x._lib.compile_options import resolve_compile_options

    triton_version_key, backend, backend_hash = _static_triton_backend(
        compute_capability
    )
    return (
        _static_compile_cache_context(resolve_compile_options(cute.compile)),
        triton_version_key,
        backend_hash,
        backend.parse_options({}).hash(),
    )


def _active_triton_libdevice() -> tuple[str | None, str | None]:
    from triton import knobs

    nvidia_knobs = getattr(knobs, "nvidia", None)
    knob_path = getattr(nvidia_knobs, "libdevice_path", None)
    return (
        None if knob_path is None else str(knob_path),
        os.environ.get("TRITON_LIBDEVICE_PATH"),
    )


_NON_CODEGEN_B12X_ENV_EXACT = frozenset(
    {
        "B12X_AUTOTUNE",
        "B12X_AUTOTUNE_EFFORT",
        "B12X_BENCH_SPONGE",
        "B12X_CACHE_DIR",
        "B12X_COLLECTIVE_BARRIER_TIMEOUT",
        "B12X_COMPILE_CACHE_DIR",
        "B12X_COMPILE_DISK_CACHE",
        "B12X_COMPILE_MEMORY_CACHE",
        "B12X_COMPILE_MEMORY_CACHE_SIZE",
        "B12X_COMPILE_SPEC_MEMO",
        "B12X_COMPILE_WORKERS",
        "B12X_DYNAMIC_REUSE_COMPILED",
        "B12X_ENGINE_STARTED",
        "B12X_GDS_STATS",
        "B12X_LEVEL10_REUSE_COMPILED",
        "B12X_OFFLINE_COMPILE_DEVICE_ORDINAL",
        "B12X_PREPARATION_TRACE_DIR",
        "B12X_PRINT_COMPILE_PROGRESS",
        "B12X_RACE_FUZZ_DELAY",
        "B12X_ROCE_CACHE_DIR",
        "B12X_RUN_COLLECTIVE_TUNING_TEST",
        "B12X_TIMING",
        "B12X_TIMING_THRESHOLD_MS",
        "B12X_TUNING_CACHE_DIR",
    }
)
_NON_CODEGEN_B12X_ENV_PREFIXES = (
    "B12X_LOG",
    "B12X_PRINT_",
    "B12X_PROBE_",
)
_NON_CODEGEN_B12X_ENV_SUFFIXES = (
    "_CACHE_DIR",
    "_TRACE_DIR",
)


def _active_b12x_codegen_env() -> tuple[tuple[str, str], ...]:
    """Canonical sorted snapshot of active B12X_* codegen/tuning env switches.

    Conservatively folds every ``B12X_*`` environment variable not listed in the
    non-codegen blocklist into discovery (schema 4) and warm-declaration keys;
    runtime/transport toggles outside the blocklist therefore trigger cold
    rediscovery rather than risking stale cached discovery.
    """
    return tuple(
        sorted(
            (key, value)
            for key, value in os.environ.items()
            if key.startswith("B12X_")
            and key not in _NON_CODEGEN_B12X_ENV_EXACT
            and not key.startswith(_NON_CODEGEN_B12X_ENV_PREFIXES)
            and not key.endswith(_NON_CODEGEN_B12X_ENV_SUFFIXES)
        )
    )


def _compiler_context(compute_capability):
    from triton import knobs
    from triton.compiler.compiler import get_cache_invalidating_env_vars

    static_ctx = _static_compiler_context(compute_capability)
    hook = knobs.runtime.add_stages_inspection_hook
    return (
        *static_ctx,
        tuple(sorted(get_cache_invalidating_env_vars().items())),
        None if hook is None else hook()[0],
        _active_triton_libdevice(),
    )


@lru_cache(maxsize=256)
def _discovery_header(target, compiler, sources, b12x_env=()):
    return digest(
        {
            "schema": 4,
            "target": target,
            "compiler": compiler,
            "sources": sources,
            "b12x_env": b12x_env,
        }
    )


def discovery_key(candidates, device):
    """Identify an ordered candidate set without invoking any kernel factory.

    Source and toolchain fingerprints share the compiler's process-local memos.
    Factories whose source closures cannot be resolved use uncached discovery.
    """
    if device.identity is None:
        return None
    factories = tuple(
        sorted({job.factory for _, _, jobs in candidates for job in jobs})
    )
    sources = _factory_sources(factories)
    if sources is None:
        return None
    identity = device.identity
    target = (
        identity.vendor,
        identity.compute_capability,
        identity.sm_count,
        device.max_shared_memory_per_block,
        device.max_shared_memory_per_multiprocessor,
    )
    header = _discovery_header(
        target,
        _compiler_context(identity.compute_capability),
        sources,
        _active_b12x_codegen_env(),
    )
    # Candidates are metadata trees; their pickles are deterministic for one
    # source and toolchain, which the header already identifies.
    checksum = hashlib.sha256(header.encode())
    for candidate in candidates:
        checksum.update(pickle.dumps(candidate, protocol=5))
    return checksum.hexdigest()


def discovery_record(candidates, compiled, identity):
    return {
        "identity": identity,
        "programs": [
            [
                [(p.dialect, p.key, p.name) for p in item.programs]
                for item in compiled[payload]
            ]
            for _, payload, _ in candidates
        ],
    }


def restore_discovery(candidates, record):
    compiled, programs = {}, {}
    for (_, payload, jobs), descriptions in zip(
        candidates, record["programs"], strict=True
    ):
        compiled[payload] = tuple(
            CompilationPlan(job, tuple(ProgramKey(*p) for p in keys))
            for job, keys in zip(jobs, descriptions, strict=True)
        )
        programs[payload] = frozenset(
            p for item in compiled[payload] for p in item.programs
        )
    return record["identity"], compiled, programs
