"""Persistent program discovery from metadata factories and their source closure."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import pickle
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from b12x._lib.compile_plan import ProgramKey
from b12x._lib.compile_pool import CompilationPlan
from b12x._lib.source_dependencies import (
    _Imports,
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

        def _add_target(target_name: str, *, required: bool = False) -> bool:
            canon = canonical_module(target_name)
            if canon == "b12x" or canon.startswith("b12x."):
                b_path = b12x_deps.module_path(canon)
                if b_path is not None:
                    b12x_roots.add((canon, b_path))
                return True
            t_pkg = target_name.partition(".")[0]
            if t_pkg in package_roots:
                t_path = _external_module_path(target_name, t_pkg, package_roots[t_pkg])
                if t_path is not None:
                    if target_name not in visited:
                        pending.append((target_name, t_pkg, t_path))
                    return True
                return not required
            return True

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
            _add_target(base)
            for alias in node.names:
                _add_target(base + "." + alias.name, required=False)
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
    return tuple(sorted(ext_files.items())), b12x_roots


@lru_cache(maxsize=None)
def _factory_sources(factories):
    dependencies = source_dependencies(Path(__file__).resolve().parents[1])
    modules = sorted(
        {
            *(canonical_module(factory.partition(":")[0]) for factory in factories),
            "b12x.preparation._discovery",
            "b12x._lib.compile_pool",
            "b12x._lib.compile_plan",
            "b12x._lib.compiler",
        }
    )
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
    """Canonical sorted snapshot of active B12X_* codegen/tuning env switches."""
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
