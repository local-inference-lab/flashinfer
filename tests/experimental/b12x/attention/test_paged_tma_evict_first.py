"""Contract, SASS, parity, and CUDA-graph tests for dynamic TMA L2::cache_hint
streaming in b12x paged attention."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PAGED_DIR = _REPO_ROOT / "flashinfer" / "experimental" / "b12x" / "attention" / "paged"
_FORWARD_PAGED_PATH = _PAGED_DIR / "forward_paged.py"
_FORWARD_EXTEND_GENERIC_PATH = _PAGED_DIR / "forward_extend_generic.py"
_FORWARD_DISPATCH_PATH = _PAGED_DIR / "_forward.py"


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def _tma_get_copy_calls(tree: ast.AST) -> list[ast.Call]:
    calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "tma_get_copy_fn"
        ):
            calls.append(node)
    return calls


def test_paged_tma_evict_first_helper_call_sites_and_compile_version() -> None:
    fp_tree = ast.parse(_FORWARD_PAGED_PATH.read_text())

    selp_fn = _find_function(fp_tree, "_selp_l2_policy")
    selp_calls = [
        n
        for n in ast.walk(selp_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "inline_asm"
    ]
    assert len(selp_calls) == 1
    assert "selp.u64" in str(selp_calls[0].args[2].value)
    side_effects = {
        kw.arg: kw.value
        for kw in selp_calls[0].keywords
        if kw.arg == "has_side_effects"
    }
    assert isinstance(side_effects["has_side_effects"], ast.Constant)
    assert side_effects["has_side_effects"].value is False

    policy_fn = _find_function(fp_tree, "_paged_kv_l2_policy")
    called = {
        n.func.id
        for n in ast.walk(policy_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert {
        "_selp_l2_policy",
        "create_l2_evict_first_policy",
        "create_l2_evict_normal_policy",
    } <= called

    # Every TMA KV copy registration across all paged forward kernels must pass
    # the dynamic cache_policy descriptor.
    fp_tma_calls = _tma_get_copy_calls(fp_tree)
    assert len(fp_tma_calls) == 24
    assert all(
        any(kw.arg == "cache_policy" for kw in call.keywords) for call in fp_tma_calls
    )

    ext_tree = ast.parse(_FORWARD_EXTEND_GENERIC_PATH.read_text())
    ext_tma_calls = _tma_get_copy_calls(ext_tree)
    assert len(ext_tma_calls) == 8
    assert all(
        any(kw.arg == "cache_policy" for kw in call.keywords) for call in ext_tma_calls
    )

    # Compile spec version must be bumped past 34 to invalidate pre-hint cache entries.
    dispatch_tree = ast.parse(_FORWARD_DISPATCH_PATH.read_text())
    versions = [
        node.args[1].value
        for node in ast.walk(dispatch_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_key"
        and len(node.args) >= 2
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "attention.paged.forward"
        and isinstance(node.args[1], ast.Constant)
    ]
    assert len(versions) == 1 and versions[0] >= 35


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_paged_tma_evict_first_gpu_parity_cudagraph_and_sass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from b12x._lib import compiler as b12x_compiler
    from b12x.attention import paged
    from b12x.attention.paged.reference import paged_attention_reference
    from b12x.preparation import PreparationSession, PreparedCall
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    require_b12x()
    cuobjdump = _find_cuobjdump()
    device = torch.device("cuda:0")

    def _audit_case_dir(case_dir: Path, *, expect_tma: bool) -> int:
        if cuobjdump is None:
            return 0
        checked = 0
        total_cubins = 0
        for obj_path in sorted(case_dir.rglob("*.o")):
            for idx, cubin in enumerate(_extract_em_cuda_cubins(obj_path)):
                cubin_path = case_dir / f"{obj_path.stem}_{idx}.cubin"
                cubin_path.write_bytes(cubin)
                total_cubins += 1
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", str(cubin_path)], text=True
                )
                utma = [line for line in sass.splitlines() if "UTMALDG" in line]
                if not utma:
                    continue
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
                )
                assert "STACK:0" in res, res
                n_urz = sum("desc[URZ]" in line for line in utma)
                n_dyn = sum(bool(re.search(r"desc\[UR\d+\]", line)) for line in utma)
                assert n_dyn > 0 and n_urz == 0, (obj_path.name, n_dyn, n_urz)
                checked += 1
        assert total_cubins >= 1, f"Expected >= 1 cubin in {case_dir}"
        if expect_tma:
            assert checked >= 1, f"Expected >= 1 TMA forward cubin in {case_dir}"
        return checked

    def _run_case(
        *,
        tag: str,
        mode: str,
        batch: int,
        q_len: int,
        seq_len: int,
        hq: int,
        hkv: int,
        dim: int,
        page_size: int,
        kv_dtype: torch.dtype,
        check_graph: bool,
        cache_dir: Path,
        clear_before: bool = True,
    ) -> None:
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
        if clear_before:
            b12x_compiler.clear_compile_cache()
            paged.clear_caches()

        total_q = batch * q_len
        pages_per_req = (seq_len + page_size - 1) // page_size
        num_pages = batch * pages_per_req + 2
        q = (
            torch.randn((total_q, hq, dim), dtype=torch.bfloat16, device=device) * 0.25
        ).contiguous()
        if kv_dtype == torch.float8_e4m3fn:
            k_cache = (
                torch.randn(
                    (num_pages, page_size, hkv, dim),
                    dtype=torch.float32,
                    device=device,
                )
                * 0.25
            ).to(kv_dtype)
            v_cache = (
                torch.randn(
                    (num_pages, page_size, hkv, dim),
                    dtype=torch.float32,
                    device=device,
                )
                * 0.25
            ).to(kv_dtype)
            k_descale = torch.ones((batch, hkv), dtype=torch.float32, device=device)
            v_descale = torch.ones((batch, hkv), dtype=torch.float32, device=device)
            atol, rtol = 5e-2, 5e-2
        else:
            k_cache = (
                torch.randn(
                    (num_pages, page_size, hkv, dim),
                    dtype=kv_dtype,
                    device=device,
                )
                * 0.25
            ).contiguous()
            v_cache = (
                torch.randn(
                    (num_pages, page_size, hkv, dim),
                    dtype=kv_dtype,
                    device=device,
                )
                * 0.25
            ).contiguous()
            k_descale = None
            v_descale = None
            atol, rtol = 2e-2, 2e-2

        output = torch.full_like(q, float("nan"))
        page_table = torch.arange(
            batch * pages_per_req, dtype=torch.int32, device=device
        ).view(batch, pages_per_req)
        cache_seqlens = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
        cu_seqlens_q = torch.arange(
            0, total_q + 1, q_len, dtype=torch.int32, device=device
        )

        caps = paged.Caps(
            device=device,
            mode=mode,
            dtype=torch.bfloat16,
            kv_dtype=kv_dtype,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_qk=dim,
            head_dim_vo=dim,
            page_size=page_size,
            max_total_q=total_q,
            max_batch=batch,
            max_page_table_width=pages_per_req,
            max_work_items=0 if mode != "extend" else 256,
            max_partial_rows=0 if mode != "extend" else 1024,
            num_cache_pages=num_pages,
            use_cuda_graph=check_graph,
        )
        inv_kwargs: dict[str, object] = dict(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            output=output,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        if k_descale is not None:
            inv_kwargs["k_descale"] = k_descale
            inv_kwargs["v_descale"] = v_descale

        invocation = paged.invocation_from_tensors(caps, **inv_kwargs)
        declaration = paged.plan(caps, invocation=invocation)
        session = PreparationSession(device=device, autotune=False)
        state_box: dict[str, object] = {}
        try:

            def prepare_call(state):
                specs = state.scratch_plan.scratch_specs()
                scratch = tuple(
                    torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                    for sp in specs
                )
                bind_kwargs: dict[str, object] = dict(
                    scratch=scratch,
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    output=output,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_seqlens_q,
                    active_total_q=total_q,
                )
                if k_descale is not None:
                    bind_kwargs["k_descale"] = k_descale
                    bind_kwargs["v_descale"] = v_descale
                binding = state.bind(**bind_kwargs)
                state_box["state"] = state
                state_box["binding"] = binding
                state_box["scratch"] = scratch
                return PreparedCall(
                    run=lambda: state.run(binding),
                    output=output,
                    owners=(scratch, binding),
                )

            res = session.prepare(
                (declaration.request(name=tag, prepare_call=prepare_call),)
            )
            try:
                state = state_box["state"]
                binding = state_box["binding"]
                state.run(binding)
                torch.cuda.synchronize()
                eager_out = output.clone()

                ref_out, _ = paged_attention_reference(
                    q,
                    k_cache,
                    v_cache,
                    page_table,
                    cache_seqlens,
                    cu_seqlens_q,
                    k_descale=k_descale,
                    v_descale=v_descale,
                )
                torch.testing.assert_close(
                    eager_out.float(), ref_out.float(), atol=atol, rtol=rtol
                )

                if check_graph:
                    output.fill_(float("nan"))
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        state.run(binding)
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(output, eager_out)
            finally:
                res.close()
        finally:
            session.close()

    try:
        torch.manual_seed(20261229)
        cases = (
            # (tag, mode, B, q_len, S, Hq, Hkv, D, P, kv_dtype, check_graph, expect_tma)
            # Single-Q-tile decode -> evict_first
            (
                "dec_bf16_d128",
                "decode",
                2,
                1,
                512,
                32,
                8,
                128,
                64,
                torch.bfloat16,
                True,
                True,
            ),
            (
                "dec_fp8_d128",
                "decode",
                2,
                1,
                512,
                32,
                8,
                128,
                64,
                torch.float8_e4m3fn,
                True,
                True,
            ),
            (
                "dec_bf16_d256",
                "decode",
                1,
                1,
                512,
                16,
                2,
                256,
                64,
                torch.bfloat16,
                True,
                True,
            ),
            # High-GQA multi-Q-tile decode (group_size=32 > cta_tile_q=16) -> evict_normal
            (
                "dec_bf16_gqa32",
                "decode",
                1,
                1,
                512,
                32,
                1,
                128,
                64,
                torch.bfloat16,
                True,
                True,
            ),
            # Single-Q-tile verify (packed_qo_len=16 <= cta_tile_q) -> evict_first
            (
                "ver_bf16_q4",
                "verify",
                1,
                4,
                512,
                32,
                8,
                128,
                64,
                torch.bfloat16,
                True,
                True,
            ),
            (
                "ver_fp8_q4",
                "verify",
                1,
                4,
                512,
                32,
                8,
                128,
                64,
                torch.float8_e4m3fn,
                True,
                True,
            ),
            # Short BF16 D=256 extend exercises forward_extend_generic.py TMA path
            (
                "ext_bf16_d256_q2",
                "extend",
                1,
                2,
                512,
                16,
                2,
                256,
                64,
                torch.bfloat16,
                False,
                True,
            ),
            # Multi-Q-tile D=128 extend (non-TMA cp.async path): parity + STACK:0
            (
                "ext_bf16_q128",
                "extend",
                1,
                128,
                512,
                32,
                8,
                128,
                64,
                torch.bfloat16,
                False,
                False,
            ),
            (
                "ext_fp8_q128",
                "extend",
                1,
                128,
                512,
                32,
                8,
                128,
                64,
                torch.float8_e4m3fn,
                False,
                False,
            ),
        )
        for (
            tag,
            mode,
            B,
            q_len,
            S,
            Hq,
            Hkv,
            D,
            P,
            kv_dtype,
            check_graph,
            expect_tma,
        ) in cases:
            case_dir = tmp_path / tag
            case_dir.mkdir()
            _run_case(
                tag=tag,
                mode=mode,
                batch=B,
                q_len=q_len,
                seq_len=S,
                hq=Hq,
                hkv=Hkv,
                dim=D,
                page_size=P,
                kv_dtype=kv_dtype,
                check_graph=check_graph,
                cache_dir=case_dir,
                clear_before=True,
            )
            _audit_case_dir(case_dir, expect_tma=expect_tma)

        # Single-Q-tile (packed_qo_len=8 <= 16 -> evict_first) and multi-Q-tile
        # (packed_qo_len=32 > 16 -> evict_normal) executions under one prepared
        # verify plan share the exact same compiled TMA forward cubin (0 extra .o).
        dedup_dir = tmp_path / "verify_dedup"
        dedup_dir.mkdir()
        monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(dedup_dir))
        b12x_compiler.clear_compile_cache()
        paged.clear_caches()
        B, max_q, S, Hq, Hkv, D, P = 1, 8, 512, 32, 8, 128, 64
        pages_per_req = (S + P - 1) // P
        num_pages = B * pages_per_req + 2
        q_full = (
            torch.randn((max_q, Hq, D), dtype=torch.bfloat16, device=device) * 0.25
        ).contiguous()
        k_cache = (
            torch.randn((num_pages, P, Hkv, D), dtype=torch.bfloat16, device=device)
            * 0.25
        ).contiguous()
        v_cache = (
            torch.randn((num_pages, P, Hkv, D), dtype=torch.bfloat16, device=device)
            * 0.25
        ).contiguous()
        out_full = torch.full_like(q_full, float("nan"))
        pt = torch.arange(pages_per_req, dtype=torch.int32, device=device).view(
            B, pages_per_req
        )
        seqlens = torch.full((B,), S, dtype=torch.int32, device=device)
        cu_q_max = torch.tensor([0, max_q], dtype=torch.int32, device=device)
        caps_dedup = paged.Caps(
            device=device,
            mode="verify",
            dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            num_q_heads=Hq,
            num_kv_heads=Hkv,
            head_dim_qk=D,
            head_dim_vo=D,
            page_size=P,
            max_total_q=max_q,
            max_batch=B,
            max_page_table_width=pages_per_req,
            max_work_items=0,
            max_partial_rows=0,
            num_cache_pages=num_pages,
            use_cuda_graph=False,
        )
        inv_dedup = paged.invocation_from_tensors(
            caps_dedup,
            q=q_full,
            k_cache=k_cache,
            v_cache=v_cache,
            output=out_full,
            page_table=pt,
            cache_seqlens=seqlens,
            cu_seqlens_q=cu_q_max,
        )
        decl_dedup = paged.plan(caps_dedup, invocation=inv_dedup)
        sess_dedup = PreparationSession(device=device, autotune=False)
        dedup_state_box: dict[str, object] = {}
        try:

            def _prep_dedup(state):
                specs = state.scratch_plan.scratch_specs()
                scratch = tuple(
                    torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                    for sp in specs
                )
                binding = state.bind(
                    scratch=scratch,
                    q=q_full,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    output=out_full,
                    page_table=pt,
                    cache_seqlens=seqlens,
                    cu_seqlens_q=cu_q_max,
                    active_total_q=max_q,
                )
                dedup_state_box["state"] = state
                dedup_state_box["scratch"] = scratch
                return PreparedCall(
                    run=lambda: state.run(binding),
                    output=out_full,
                    owners=(scratch, binding),
                )

            res_dedup = sess_dedup.prepare(
                (decl_dedup.request(name="ver_dedup", prepare_call=_prep_dedup),)
            )
            try:
                state_d = dedup_state_box["state"]
                scratch_d = dedup_state_box["scratch"]
                objs_after_first = None
                for live_q in (2, 8):
                    q_live = q_full[:live_q]
                    out_live = out_full[:live_q]
                    out_live.fill_(float("nan"))
                    cu_q_live = torch.tensor(
                        [0, live_q], dtype=torch.int32, device=device
                    )
                    binding_live = state_d.bind(
                        scratch=scratch_d,
                        q=q_live,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        output=out_live,
                        page_table=pt,
                        cache_seqlens=seqlens,
                        cu_seqlens_q=cu_q_live,
                        active_total_q=live_q,
                    )
                    state_d.run(binding_live)
                    torch.cuda.synchronize()
                    ref_live, _ = paged_attention_reference(
                        q_live, k_cache, v_cache, pt, seqlens, cu_q_live
                    )
                    torch.testing.assert_close(
                        out_live.float(), ref_live.float(), atol=2e-2, rtol=2e-2
                    )
                    objs_now = set(dedup_dir.rglob("*.o"))
                    if objs_after_first is None:
                        assert len(objs_now) >= 1
                        objs_after_first = objs_now
                    else:
                        assert objs_now == objs_after_first
            finally:
                res_dedup.close()
        finally:
            sess_dedup.close()
        _audit_case_dir(dedup_dir, expect_tma=True)
    finally:
        b12x_compiler.clear_compile_cache()
        paged.clear_caches()
