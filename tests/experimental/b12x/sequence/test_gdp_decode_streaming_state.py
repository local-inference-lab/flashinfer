"""Contract, SASS, and GPU parity tests for coherent cache-streaming (ld.cs/st.cs)
recurrent-state reads and writes in b12x.sequence.gdp_decode.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

import pytest

_KERNEL_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdp_decode"
    / "_cute_kernels.py"
)


def _find_func(
    tree: ast.AST, name: str, *, class_name: str | None = None
) -> ast.FunctionDef:
    container: ast.AST = tree
    if class_name is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                container = node
                break
        else:
            raise AssertionError(f"Class {class_name!r} not found")
    for node in getattr(container, "body", ()):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {class_name or _KERNEL_PATH}")


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                names.add(sub.func.attr)
    return names


def test_gdp_decode_streaming_state_source_contract() -> None:
    """Pure-CPU AST check (collectible without cutlass/triton/cuda)."""
    src = _KERNEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_KERNEL_PATH))

    ld_cs_src = (
        ast.get_source_segment(src, _find_func(tree, "_ld_global_cs_v4_f32")) or ""
    )
    st_cs_src = (
        ast.get_source_segment(src, _find_func(tree, "_st_global_cs_v4_f32")) or ""
    )
    assert "ld.global.cs.v4.f32" in ld_cs_src
    assert ".nc" not in ld_cs_src
    assert "has_side_effects=True" in ld_cs_src
    assert "st.global.cs.v4.f32" in st_cs_src
    assert "has_side_effects=True" in st_cs_src

    ld_helper_calls = _called_names(_find_func(tree, "_load_state_row_v4"))
    st_helper_calls = _called_names(_find_func(tree, "_store_state_row_v4"))
    assert "_ld_global_cs_v4_f32" in ld_helper_calls
    assert "ld_global_v4_f32" not in ld_helper_calls
    assert "_st_global_cs_v4_f32" in st_helper_calls
    assert "st_global_v4_f32" not in st_helper_calls

    for cls_name in (
        "_GdpDecodeKernel",
        "_GdpCommitKernel",
        "_GdpMultiLayerCommitKernel",
    ):
        kernel_calls = _called_names(_find_func(tree, "kernel", class_name=cls_name))
        assert "_load_state_row_v4" in kernel_calls
        assert "_store_state_row_v4" in kernel_calls

    # Speculative k_cache store in _GdpDecodeKernel stays default-cached.
    dec_kernel = _find_func(tree, "kernel", class_name="_GdpDecodeKernel")
    assert "st_global_v4_f32" in _called_names(dec_kernel)


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


def _count_pdl_sass(sass: str) -> int:
    """Count SM12x PDL SASS instructions (excluding warp-reduce WARPSYNC)."""
    return sum(
        1
        for line in sass.splitlines()
        if any(
            tok in line
            for tok in ("ACQBULK", "ENDCOLLECTIVE", "GRIDDEPCONTROL", "CGAERRBAR")
        )
    )


@pytest.mark.parametrize(
    "recover_speculative_state", [False, True], ids=["decode_only", "decode_and_commit"]
)
def test_gdp_decode_and_commit_sass_and_zero_spill(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    recover_speculative_state: bool,
) -> None:
    """Verify compiled decode and commit cubins emit LDG.E.EF.128 / STG.E.EF.128 + PDL with STACK:0."""
    torch = _require_sm12x_gpu()
    import b12x._lib.compiler as b12x_comp
    from b12x.sequence import gdp_decode
    from b12x.sequence.gdp_decode import _cute_kernels as ck
    from b12x.sequence.gdp_decode._tuning import GdpDecodeConfig
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    device = torch.device("cuda", torch.cuda.current_device())
    caps = gdp_decode.Caps(
        device=device,
        heads=12,
        num_householder=3,
        max_seqs=8,
        max_tokens=32 if recover_speculative_state else 8,
        max_width=4 if recover_speculative_state else 1,
        max_state_slots=12,
        qk_l2norm=True,
        fused_gate=True,
        recover_speculative_state=recover_speculative_state,
        null_state_index=-1,
    )
    decl = gdp_decode.plan(caps)
    cfg_pdl = GdpDecodeConfig(block_v=32, rows_per_thread=1, use_pdl=True)
    cfg_nopdl = GdpDecodeConfig(block_v=32, rows_per_thread=1, use_pdl=False)

    cache_pdl = tmp_path / f"cache_pdl_{int(recover_speculative_state)}"
    cache_nopdl = tmp_path / f"cache_nopdl_{int(recover_speculative_state)}"
    cache_pdl.mkdir()
    cache_nopdl.mkdir()
    try:
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_nopdl))
        b12x_comp.clear_compile_cache()
        ck.clear_caches()
        ck.compile_decode_kernels(decl.query, cfg_nopdl, torch.cuda.current_device())
        nopdl_sass = []
        for obj in sorted(cache_nopdl.rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
                cp = tmp_path / f"nopdl_{obj.stem}_{idx}.cubin"
                cp.write_bytes(cubin)
                nopdl_sass.append(
                    subprocess.check_output(
                        [cuobjdump, "--dump-sass", str(cp)], text=True
                    )
                )

        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_pdl))
        b12x_comp.clear_compile_cache()
        ck.clear_caches()
        ck.compile_decode_kernels(decl.query, cfg_pdl, torch.cuda.current_device())
        objs = sorted(cache_pdl.rglob("*.o"))
        expected_objs = 3 if recover_speculative_state else 1
        assert len(objs) == expected_objs
        stg_ef_cubins = 0
        pdl_sass_list = []
        for obj in objs:
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
                cubin_path = tmp_path / f"{obj.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
                assert "STACK:0" in res, f"Unexpected stack spill in {obj.name}:\n{res}"
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                pdl_sass_list.append(sass)
                assert "LDG.E.EF.128" in sass
                if "STG.E.EF.128" in sass:
                    stg_ef_cubins += 1
        # Decode writes state when recover_speculative_state=False (1 cubin);
        # commit + multi-layer commit write state when True (2 cubins).
        assert stg_ef_cubins == (2 if recover_speculative_state else 1)
        # Verify use_pdl=True actually emits extra PDL SASS instructions vs use_pdl=False.
        assert sum(_count_pdl_sass(s) for s in pdl_sass_list) > sum(
            _count_pdl_sass(s) for s in nopdl_sass
        )
    finally:
        ck.clear_caches()
        b12x_comp.clear_compile_cache()
