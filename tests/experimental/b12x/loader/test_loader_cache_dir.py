"""CPU tests for XDG_CACHE_HOME fallback across b12x.loader native build caches."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from b12x.loader import _gds_native, _native, _native_windows


def _setup_xdg_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> tuple[Path, Path]:
    cwd = tmp_path / "cwd"
    home = tmp_path / "home"
    cwd.mkdir()
    home.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    if mode is None:
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        expected_root = home / ".cache"
    elif mode == "":
        monkeypatch.setenv("XDG_CACHE_HOME", "")
        expected_root = home / ".cache"
    else:
        custom = tmp_path / "custom_xdg"
        monkeypatch.setenv("XDG_CACHE_HOME", str(custom))
        expected_root = custom
    return cwd, expected_root


@pytest.mark.parametrize("mode", ["", None, "custom"])
def test_configure_cufile_cache_dir_falls_back_when_xdg_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> None:
    cwd, expected_root = _setup_xdg_env(tmp_path, monkeypatch, mode)
    source = tmp_path / "cufile.json"
    source.write_text('{"properties": {}}\n', encoding="utf-8")
    monkeypatch.setenv("CUFILE_ENV_PATH_JSON", str(source))

    _gds_native._configure_cufile()

    written = Path(os.environ["CUFILE_ENV_PATH_JSON"])
    assert written.is_file()
    assert written.parent == expected_root / "b12x" / "gds"
    assert not (cwd / "b12x").exists()


@pytest.mark.parametrize("mode", ["", None, "custom"])
def test_gds_native_load_cache_dir_falls_back_when_xdg_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> None:
    cwd, expected_root = _setup_xdg_env(tmp_path, monkeypatch, mode)
    cuda = tmp_path / "cuda"
    inc = cuda / "include"
    inc.mkdir(parents=True)
    (inc / "cufile.h").write_text(
        "int cuFileSetParameterBool(void);\n", encoding="utf-8"
    )
    for name in ("cuda.h", "cuda_runtime_api.h", "driver_types.h"):
        (inc / name).write_text("", encoding="utf-8")
    monkeypatch.setenv("CUDA_HOME", str(cuda))
    monkeypatch.setenv("CC", "cc")
    monkeypatch.setattr(_gds_native.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
    monkeypatch.setattr(
        _gds_native.subprocess, "check_output", lambda *a, **kw: "fake-cc 1.0\n"
    )

    def _fake_run(cmd, **kw):
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"fake-so")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(_gds_native.subprocess, "run", _fake_run)

    loaded_targets: list[Path] = []
    sentinel = SimpleNamespace(name="fake_gds_module")

    def _fake_spec(name, location):
        loaded_targets.append(Path(location))
        return SimpleNamespace(loader=SimpleNamespace(exec_module=lambda mod: None))

    monkeypatch.setattr(
        _gds_native.importlib.util, "spec_from_file_location", _fake_spec
    )
    monkeypatch.setattr(
        _gds_native.importlib.util, "module_from_spec", lambda spec: sentinel
    )

    module = _gds_native._load()

    assert module is sentinel
    assert len(loaded_targets) == 1
    assert loaded_targets[0].parent.parent == expected_root / "b12x" / "gds"
    assert not (cwd / "b12x").exists()


@pytest.mark.parametrize("mode", ["", None, "custom"])
def test_native_build_cache_dir_falls_back_when_xdg_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> None:
    if os.name == "nt":
        pytest.skip("_native._build delegates to _native_windows.build on Windows")
    cwd, expected_root = _setup_xdg_env(tmp_path, monkeypatch, mode)
    cuda = tmp_path / "cuda"
    py_inc = tmp_path / "py_include"
    (cuda / "include").mkdir(parents=True)
    py_inc.mkdir(parents=True)
    (py_inc / "Python.h").write_text("", encoding="utf-8")
    (cuda / "include" / "cuda_runtime_api.h").write_text("", encoding="utf-8")
    (cuda / "include" / "driver_types.h").write_text("", encoding="utf-8")

    import flashinfer.jit.cpp_ext as cpp_ext

    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: str(cuda))
    monkeypatch.setattr(_native.sysconfig, "get_path", lambda name: str(py_inc))
    monkeypatch.setenv("CC", "cc")
    monkeypatch.setattr(
        _native.shutil,
        "which",
        lambda cmd: None if cmd == "pkg-config" else f"/usr/bin/{cmd}",
    )
    monkeypatch.setattr(
        _native.subprocess, "check_output", lambda *a, **kw: "fake-cc 1.0\n"
    )

    def _fake_run(cmd, **kw):
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"fake-so")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(_native.subprocess, "run", _fake_run)

    target = _native._build()

    assert target.is_file()
    assert target.parent.parent == expected_root / "b12x" / "loader"
    assert not (cwd / "b12x").exists()


@pytest.mark.parametrize("mode", ["", None, "custom"])
def test_native_windows_build_cache_dir_falls_back_when_xdg_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> None:
    cwd, expected_root = _setup_xdg_env(tmp_path, monkeypatch, mode)
    cuda = tmp_path / "cuda"
    cuda.mkdir(parents=True)

    import flashinfer.jit.cpp_ext as cpp_ext

    monkeypatch.setattr(cpp_ext, "get_cuda_path", lambda: str(cuda))
    monkeypatch.setattr(_native_windows.shutil, "which", lambda cmd: "C:/fake/cl.exe")

    def _fake_run(cmd, **kw):
        for arg in cmd:
            if isinstance(arg, str) and arg.startswith("/Fe:"):
                Path(arg[4:]).write_bytes(b"fake-pyd")
        return subprocess.CompletedProcess(cmd, 0, "MSVC 19\n", "")

    monkeypatch.setattr(_native_windows.subprocess, "run", _fake_run)

    target = _native_windows.build()

    assert target.is_file()
    assert target.parent.parent == expected_root / "b12x" / "loader"
    assert not (cwd / "b12x").exists()
