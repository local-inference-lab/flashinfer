# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isoindex)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression and SASS tests for streaming (.cs) global loads in IsoIndex."""

from __future__ import annotations

import ast
import gc
import os
from pathlib import Path
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_ISOINDEX_DIR = (
    _REPO_ROOT / "flashinfer" / "experimental" / "b12x" / "attention" / "isoindex"
)
_QSA_KERNELS_PATH = _ISOINDEX_DIR / "_kernels_qsa.py"
_DSA_KERNELS_PATH = _ISOINDEX_DIR / "_kernels_dsa.py"
_PREPARATION_PATH = _ISOINDEX_DIR / "_preparation.py"


def _cuda_enabled() -> bool:
    return (
        os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 12
    )


def _find_class_method(
    tree: ast.AST, class_name: str, method_name: str
) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"{class_name}.{method_name} not found")


def _called_names(node: ast.AST) -> list[str]:
    return [
        n.func.id
        for n in ast.walk(node)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]


def test_isoindex_cs_streaming_ast_and_compile_version():
    """Verify the three streaming load sites and bumped _COMPILE_VERSION."""
    qsa_tree = ast.parse(_QSA_KERNELS_PATH.read_text())
    dsa_tree = ast.parse(_DSA_KERNELS_PATH.read_text())
    prep_tree = ast.parse(_PREPARATION_PATH.read_text())

    quad_calls = _called_names(
        _find_class_method(qsa_tree, "IsoIndexPass1QuadKernel", "kernel")
    )
    assert quad_calls.count("ld_global_cs_u32") == 4
    assert "ld_global_nc_u32" not in quad_calls

    qsa_flt_calls = _called_names(
        _find_class_method(qsa_tree, "IsoIndexFilterKernel", "kernel")
    )
    assert qsa_flt_calls.count("ld_global_cs_v4_u32") == 1
    assert "ld_global_v4_u32" not in qsa_flt_calls

    dsa_flt_calls = _called_names(
        _find_class_method(dsa_tree, "DSAFilterKernel", "kernel")
    )
    assert dsa_flt_calls.count("ld_global_cs_v4_u32") == 1
    assert "ld_global_v4_u32" not in dsa_flt_calls

    versions = [
        n.value.value
        for n in ast.walk(prep_tree)
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "_COMPILE_VERSION"
        and isinstance(n.value, ast.Constant)
    ]
    assert len(versions) == 1 and versions[0] >= 4


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
@pytest.mark.parametrize("same_req_per_quad", [False, True])
def test_isoindex_qsa_quad_and_vec4_filter_cuda_parity_and_graph(
    monkeypatch, tmp_path, same_req_per_quad: bool
):
    """Verify QSA pass1_quad=True + filter_vec4=True eager/CUDAGraph parity and recall."""
    from b12x.attention import isoindex
    from b12x.attention.isoindex._tuning import D_IDX, PAGE_SIZE_GROUPS, IsoIndexConfig
    from b12x.attention.isoindex.reference import (
        exact_relu_index_scores,
        fit_centered_bures_gauge,
    )
    from b12x.preparation import PreparationSession
    from tests.experimental.b12x.conftest import require_b12x

    require_b12x()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path / "compile"))
    torch.manual_seed(123 + int(same_req_per_quad))
    dev = torch.device("cuda:0")
    batch = 4
    n_groups = 2048
    n_pages = n_groups // PAGE_SIZE_GROUPS

    caps = isoindex.Caps(
        device=dev,
        variant="qsa",
        num_index_heads=4,
        group_size=4,
        budget_groups=512,
        lsb_bits=4,
        max_batch=batch,
        max_groups=n_groups,
    )
    override = IsoIndexConfig(
        p1_wave_mult=6,
        flt_wave_mult=6,
        ref_wave_mult=8,
        pass1_quad=True,
        filter_vec4=True,
        refine_cache_nc=False,
    )
    p = isoindex.plan(caps, override=override)
    with PreparationSession(
        device=dev,
        autotune=False,
        compile_workers=0,
        cache_dir=str(tmp_path / "prep"),
    ) as session:
        p = session.prepare(
            (p.request(name="qsa_quad_vec4", prepare_call=p._benchmark_call),)
        ).plans["qsa_quad_vec4"]

    k_comp = torch.randn((n_groups, D_IDX), device=dev, dtype=torch.bfloat16)
    iq = torch.randn((batch, 4, D_IDX), device=dev, dtype=torch.bfloat16)
    for b in range(batch):
        for idx in range(64):
            k_comp[b * 64 + idx] = iq[b].mean(dim=0) * 3.0

    gauge = fit_centered_bures_gauge(iq.reshape(-1, D_IDX), k_comp)
    pool = isoindex.IsoIndexPagedPool.allocate(n_pages, 4, dev)
    slots = torch.arange(n_groups, device=dev, dtype=torch.int32)
    isoindex.pack_groups(
        p, pool=pool, gauge=gauge, k_in=k_comp, slot_mapping=slots, from_raw=False
    )

    num_reqs = 1 if same_req_per_quad else batch
    bt = (
        torch.arange(n_pages, device=dev, dtype=torch.int32)
        .unsqueeze(0)
        .expand(num_reqs, -1)
        .contiguous()
    )
    req_ids = (
        torch.zeros((batch,), device=dev, dtype=torch.int64)
        if same_req_per_quad
        else torch.arange(batch, device=dev, dtype=torch.int64)
    )
    seqlen = n_groups * 4
    qpos = torch.full((batch,), seqlen - 1, device=dev, dtype=torch.int64)
    seqlens = torch.full((num_reqs,), seqlen, device=dev, dtype=torch.int32)
    out_eager = torch.full((batch, 512 * 4 + 3), -999, device=dev, dtype=torch.int32)
    out_graph = torch.full((batch, 512 * 4 + 3), -999, device=dev, dtype=torch.int32)
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in p.prepared.state.scratch_specs()
    )

    b_eager = isoindex.bind(
        p,
        scratch=scratch,
        pool=pool,
        gauge=gauge,
        index_query=iq,
        comp_block_table=bt,
        request_ids=req_ids,
        query_positions=qpos,
        sequence_lengths=seqlens,
        selected_positions=out_eager,
    )
    isoindex.run(b_eager)
    torch.cuda.synchronize(dev)

    b_graph = isoindex.bind(
        p,
        scratch=scratch,
        pool=pool,
        gauge=gauge,
        index_query=iq,
        comp_block_table=bt,
        request_ids=req_ids,
        query_positions=qpos,
        sequence_lengths=seqlens,
        selected_positions=out_graph,
    )
    g_obj = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_obj):
        isoindex.run(b_graph)
    out_graph.fill_(-999)
    g_obj.replay()
    torch.cuda.synchronize(dev)

    assert torch.equal(
        torch.sort(out_graph, dim=-1).values,
        torch.sort(out_eager, dim=-1).values,
    )
    ref_scores = exact_relu_index_scores(iq, k_comp)
    for b in range(batch):
        ref_top = set(torch.topk(ref_scores[b], 512).indices.tolist())
        got_groups = {int(pos) // 4 for pos in out_graph[b].tolist() if int(pos) >= 0}
        recall = len(ref_top & got_groups) / 512.0
        assert recall >= 0.90, f"QSA quad+vec4 Rec@512={recall:.3f} < 0.90"


@pytest.mark.skipif(
    not _cuda_enabled(),
    reason="Requires SM120/SM121 CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_isoindex_cs_streaming_sass_and_zero_stack(monkeypatch, tmp_path):
    """Verify compiled SASS emits LDG.E.EF / LDG.E.EF.128 with STACK:0 on all 3 kernels."""
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib import program_cache as b12x_prog_cache
    from b12x.attention import isoindex
    from b12x.attention.isoindex._tuning import IsoIndexConfig
    from b12x.preparation import PreparationSession
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    require_b12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    dev = torch.device("cuda:0")
    compile_dir = tmp_path / "compile"
    compile_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(compile_dir))

    gc.collect()
    b12x_compiler.clear_compile_cache()
    b12x_prog_cache.evict_unretained(frozenset())
    try:
        qsa_caps = isoindex.Caps(
            device=dev,
            variant="qsa",
            num_index_heads=4,
            group_size=4,
            budget_groups=512,
            lsb_bits=4,
            max_batch=4,
            max_groups=4096,
            include_pack=False,
        )
        qsa_override = IsoIndexConfig(
            p1_wave_mult=6,
            flt_wave_mult=6,
            ref_wave_mult=8,
            pass1_quad=True,
            filter_vec4=True,
            refine_cache_nc=False,
        )
        dsa_caps = isoindex.Caps(
            device=dev,
            variant="dsa",
            num_index_heads=64,
            group_size=1,
            budget_groups=2048,
            lsb_bits=4,
            max_batch=2,
            max_groups=4096,
            signed_weights=True,
            include_pack=False,
        )
        p_qsa = isoindex.plan(qsa_caps, override=qsa_override)
        p_dsa = isoindex.plan(dsa_caps)
        with PreparationSession(
            device=dev,
            autotune=False,
            compile_workers=0,
            cache_dir=str(tmp_path / "prep"),
        ) as session:
            session.prepare(
                (
                    p_qsa.request(name="qsa", prepare_call=p_qsa._benchmark_call),
                    p_dsa.request(name="dsa", prepare_call=p_dsa._benchmark_call),
                )
            )

        checked: dict[str, int] = {
            "IsoIndexPass1QuadKernel": 0,
            "IsoIndexFilterKernel": 0,
            "DSAFilterKernel": 0,
        }
        for obj_path in sorted(compile_dir.rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                cubin_path = tmp_path / f"{obj_path.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                matched = [k for k in checked if k in sass]
                if not matched:
                    continue
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
                assert "STACK:0" in res, f"{matched}: expected STACK:0, got:\n{res}"
                for kname in matched:
                    checked[kname] += 1
                    if kname == "IsoIndexPass1QuadKernel":
                        ef_count = sass.count("LDG.E.EF")
                        assert ef_count >= 4, (
                            f"{kname}: expected >=4 LDG.E.EF loads, got {ef_count}"
                        )
                    else:
                        assert "LDG.E.EF.128" in sass, (
                            f"{kname}: missing LDG.E.EF.128 in compiled SASS"
                        )
        for kname, count in checked.items():
            assert count >= 1, f"Expected >=1 compiled cubin for {kname}, found {count}"
    finally:
        gc.collect()
        b12x_compiler.clear_compile_cache()
        b12x_prog_cache.evict_unretained(frozenset())
