# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for external module fingerprinting stability across JIT rewrites."""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

from b12x._lib.compiler import (
    _function_fingerprint,
    _target_source_fingerprint,
    clear_compile_cache,
)


def test_external_module_fingerprint_stable_across_code_rewrite(tmp_path):
    mod_path = tmp_path / "ext_cute_mod.py"
    mod_path.write_text("def kernel_fn(x):\n    return x + 1\n", encoding="utf-8")

    mod_name = "external_test_cute_mod"
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        before_fn = _function_fingerprint(mod.kernel_fn)
        before_src = _target_source_fingerprint(mod.kernel_fn)

        # Simulate @cute.jit replacing __code__ with a synthetic code object.
        rewritten = compile("def kernel_fn(x):\n    return x + 2\n", "<cute-jit>", "exec")
        ns: dict[str, object] = {}
        exec(rewritten, ns)
        mod.kernel_fn.__code__ = ns["kernel_fn"].__code__

        clear_compile_cache()
        after_fn = _function_fingerprint(mod.kernel_fn)
        after_src = _target_source_fingerprint(mod.kernel_fn)
        assert after_fn == before_fn
        assert after_src == before_src
        assert after_fn[0] == mod_name
        assert after_fn[1] == "kernel_fn"

        # Editing the file on disk (even same byte length) must change the digest
        # after clear_compile_cache().
        mod_path.write_text("def kernel_fn(x):\n    return x + 9\n", encoding="utf-8")
        clear_compile_cache()
        edited_fn = _function_fingerprint(mod.kernel_fn)
        edited_src = _target_source_fingerprint(mod.kernel_fn)
        assert edited_fn != before_fn
        assert edited_src != before_src
    finally:
        sys.modules.pop(mod_name, None)
        clear_compile_cache()


def test_synthetic_module_without_file_falls_back_cleanly():
    mod_name = "synthetic_no_file_mod"
    mod = ModuleType(mod_name)
    mod.__file__ = None
    sys.modules[mod_name] = mod
    try:
        ns: dict[str, object] = {}
        exec(compile("def synth_fn(x):\n    return x\n", "<synthetic>", "exec"), ns)
        fn = ns["synth_fn"]
        fn.__module__ = mod_name
        fp = _function_fingerprint(fn)
        assert fp[0] == mod_name
        assert fp[1] == "synth_fn"
        assert len(fp[2]) == 64
    finally:
        sys.modules.pop(mod_name, None)
