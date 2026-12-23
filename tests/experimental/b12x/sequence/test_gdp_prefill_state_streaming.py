"""Contract, SASS, and GPU parity tests for coherent ld.global.cs.v2.f32 /
st.global.cs.v2.f32 recurrent-state streaming in sequence/gdp_prefill/_cute_kernels.py.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess

import pytest

_GDP_PREFILL_PATH = (
    pathlib.Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "sequence"
    / "gdp_prefill"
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
    raise AssertionError(f"Function {name!r} not found in {class_name or tree}")


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                names.add(sub.func.attr)
    return names


def test_gdp_prefill_state_streaming_source_contract() -> None:
    """Pure-CPU AST check (collectible without torch/cutlass/triton/cuda)."""
    src = _GDP_PREFILL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_GDP_PREFILL_PATH))

    ld_seg = ast.get_source_segment(src, _find_func(tree, "_ld_global_cs_v2_f32")) or ""
    assert '"ld.global.cs.v2.f32 {$0, $1}, [$2];"' in ld_seg
    assert '"=f,=f,l"' in ld_seg
    assert "has_side_effects=True" in ld_seg

    st_seg = ast.get_source_segment(src, _find_func(tree, "_st_global_cs_v2_f32")) or ""
    assert '"st.global.cs.v2.f32 [$0], {$1, $2};"' in st_seg
    assert '"l,f,f"' in st_seg
    assert "None," in st_seg
    assert "has_side_effects=True" in st_seg

    load_calls = _called_names(
        _find_func(tree, "_load_state", class_name="_RecurrenceKernel")
    )
    assert "_ld_global_cs_v2_f32" in load_calls

    store_calls = _called_names(
        _find_func(tree, "_store_state", class_name="_RecurrenceKernel")
    )
    assert "_st_global_cs_v2_f32" in store_calls

    assert '"sequence.gdp_prefill.recurrence", 3, rec_key' in src


def _require_sm12x_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _minor = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM12x required, got SM{major}")
    return torch


def test_gdp_prefill_state_streaming_sass_zero_spill_and_graph(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify eager vs CUDA-graph bit-exact parity, STACK:0, and LDG.E.64.EF /
    STG.E.64.EF emission in _RecurrenceKernel.
    """
    torch = _require_sm12x_gpu()

    import b12x._lib.compiler as b12x_comp
    from b12x.sequence import gdp_prefill
    from b12x.sequence.gdp_prefill import _cute_kernels as gdp_kernels
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_comp.clear_compile_cache()
    gdp_kernels._PROLOGUE_CACHE.clear()
    gdp_kernels._PREPARE_CACHE.clear()
    gdp_kernels._RECURRENCE_CACHE.clear()

    try:
        B, L, H = 4, 64, 8
        T_tok = B * L
        slots = 3 * B + 2
        torch.manual_seed(61)
        q = (
            torch.randn((T_tok, H, 128), dtype=torch.bfloat16, device=device) * 0.2
        ).contiguous()
        k = (
            torch.randn((T_tok, H, 3, 128), dtype=torch.bfloat16, device=device) * 0.2
        ).contiguous()
        v = (
            torch.randn((T_tok, H, 3, 64), dtype=torch.bfloat16, device=device) * 0.2
        ).contiguous()
        a = (
            torch.randn((T_tok, H), dtype=torch.bfloat16, device=device) * 0.2
        ).contiguous()
        b = (
            torch.randn((T_tok, H, 3), dtype=torch.bfloat16, device=device) * 0.2
        ).contiguous()
        a_log = torch.randn((H,), dtype=torch.float32, device=device) * 0.1
        dt_bias = torch.randn((H,), dtype=torch.float32, device=device) * 0.1
        cu = torch.arange(0, T_tok + 1, L, dtype=torch.int32, device=device)
        init_idx = torch.arange(1, B + 1, dtype=torch.int32, device=device)
        fin_idx = init_idx + B
        num_seqs = torch.tensor([B], dtype=torch.int32, device=device)
        num_tokens = torch.tensor([T_tok], dtype=torch.int32, device=device)
        state_init = (
            torch.randn((slots, H, 64, 128), dtype=torch.float32, device=device) * 0.1
        )
        state = state_init.clone()
        out = torch.full(
            (T_tok, H, 64), float("nan"), dtype=torch.bfloat16, device=device
        )

        caps = gdp_prefill.Caps(
            device=device,
            max_tokens=T_tok,
            max_seqs=B,
            max_state_slots=slots,
            heads=H,
            null_state_index=0,
        )
        plan = gdp_prefill.plan(caps)
        scratch = {
            s.name: torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        }
        binding = gdp_prefill.bind(
            plan,
            scratch=scratch,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=a_log,
            dt_bias=dt_bias,
            recurrent_state=state,
            cu_seqlens=cu,
            initial_state_indices=init_idx,
            final_state_indices=fin_idx,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            output=out,
        )
        pro_fn, prep_fn, rec_fn = gdp_kernels.compile_prefill_kernels(
            binding._state, plan.query, device.index or 0
        )

        pro_fn(binding)
        prep_fn(binding, window=0, scale=128**-0.5, eps=1e-6, decay_lower_bound=None)
        rec_fn(binding, window=0)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all() and out.abs().sum().item() > 0
        assert torch.isfinite(state).all()
        assert not torch.equal(state[fin_idx], state_init[fin_idx])
        eager_out = out.clone()
        eager_state = state.clone()

        graph = torch.cuda.CUDAGraph()
        state.copy_(state_init)
        out.fill_(float("nan"))
        with torch.cuda.graph(graph):
            pro_fn(binding)
            prep_fn(
                binding, window=0, scale=128**-0.5, eps=1e-6, decay_lower_bound=None
            )
            rec_fn(binding, window=0)
        state.copy_(state_init)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager_out)
        assert torch.equal(state, eager_state)

        found_rec = False
        for obj in sorted(cache_dir.rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj)):
                cubin_path = tmp_path / f"{obj.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
                if "_RecurrenceKernel" not in res:
                    continue
                assert "STACK:0" in res, f"Unexpected stack spill in {obj.name}:\n{res}"
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                assert "LDG.E" in sass and ".EF" in sass, (
                    f"Missing LDG.E*.EF in {obj.name}"
                )
                assert any("LDG.E" in l and ".EF" in l for l in sass.splitlines())
                assert any("STG.E" in l and ".EF" in l for l in sass.splitlines())
                found_rec = True
        assert found_rec, "Did not find compiled _RecurrenceKernel cubin"
    finally:
        gdp_kernels._PROLOGUE_CACHE.clear()
        gdp_kernels._PREPARE_CACHE.clear()
        gdp_kernels._RECURRENCE_CACHE.clear()
        b12x_comp.clear_compile_cache()
