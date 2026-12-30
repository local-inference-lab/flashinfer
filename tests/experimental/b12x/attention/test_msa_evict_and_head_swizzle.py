"""PTX, parity, and cubin-audit tests for MSA H=1 L2 streaming and H>1 head swizzle."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.attention.dsa_indexer import MSACaps, plan_msa, run_msa
from b12x.attention.dsa_indexer.msa import Config, _score
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.testing.reference.helpers import require_b12x

from .test_msa_compile_dedup import _reference_msa

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _compile_score_ptx_sm120(*, heads: int, num_warps: int = 4) -> str:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    sig = {
        "Q": "*fp8e4nv",
        "K": "*fp8e4nv",
        "Pages": "*i32",
        "Lengths": "*i32",
        "Cu": "*i32",
        "Positions": "*i32",
        "Scores": "*fp32",
        "ROWS": "i32",
        "BLOCK_SLOTS": "i32",
    }
    consts = {
        "HEADS": heads,
        "BLOCKS": 256,
        "PAGE_SIZE": 128,
        "TABLE_WIDTH": 256,
        "K_PAGE": 128 * 128,
        "K_TOKEN": 128,
        "Q_ROW": heads * 128,
        "Q_HEAD": 128,
        "BQ": 16,
    }
    compiled = triton.compiler.compile(
        ASTSource(fn=_score, signature=sig, constexprs=consts),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": num_warps},
    )
    return compiled.asm["ptx"]


def test_msa_score_ptx_evict_first_h1_and_head_swizzle_multi_head() -> None:
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX inspection requires Triton compiler backend")

    ptx_h1 = _compile_score_ptx_sm120(heads=1)
    assert "createpolicy.fractional.L2::evict_first.b64" in ptx_h1
    assert "L2::cache_hint" in ptx_h1
    assert "div.s32" not in ptx_h1
    assert "rem.s32" not in ptx_h1

    ptx_h4 = _compile_score_ptx_sm120(heads=4)
    assert "L2::evict_first" not in ptx_h4
    assert "L2::cache_hint" not in ptx_h4
    # Constant HEADS=4 swizzle folds hb // HEADS and hb % HEADS to shift/mask
    # with no runtime integer division/remainder by BLOCK_SLOTS.
    assert "div.s32" not in ptx_h4
    assert "rem.s32" not in ptx_h4
    assert re.search(
        r"mov\.u32\s+%r(\d+),\s+%ctaid\.z;[\s\S]*?and\.b32\s+%r\d+,\s+%r\1,\s+3;",
        ptx_h4,
    )
    assert re.search(
        r"mov\.u32\s+%r(\d+),\s+%ctaid\.z;[\s\S]*?shr\.u32\s+%r\d+,\s+%r\1,\s+2;",
        ptx_h4,
    )

    ptx_h3 = _compile_score_ptx_sm120(heads=3)
    assert "L2::evict_first" not in ptx_h3
    assert "L2::cache_hint" not in ptx_h3
    assert "div.s32" not in ptx_h3
    assert "rem.s32" not in ptx_h3


@pytest.mark.parametrize("heads", [1, 3, 4])
def test_msa_compile_jobs_dedup_across_capacity_buckets(heads: int) -> None:
    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    pages, page_size = 64, 128
    cache = torch.empty((pages, page_size, 128), dtype=torch.float8_e4m3fn)

    jobs_w4 = set()
    for rows, batch, max_q_per_req in ((1, 1, 1), (8, 2, 4), (64, 1, 64)):
        caps = MSACaps(
            device="cpu",
            max_q_rows=rows,
            max_batch=batch,
            max_page_table_width=pages,
            num_index_heads=heads,
            page_size=page_size,
            max_q_per_request=max_q_per_req,
        )
        plan = plan_msa(
            caps,
            query=torch.empty((rows, heads, 128), dtype=torch.float8_e4m3fn),
            cache=cache,
            page_table=torch.empty((batch, pages), dtype=torch.int32),
            cache_lengths=torch.empty((batch,), dtype=torch.int32),
            cu_seqlens_q=torch.empty((batch + 1,), dtype=torch.int32),
            positions=torch.empty((rows,), dtype=torch.int32),
        )
        jobs_w4.add(plan._compile_jobs(Config(warps=4, block_slots=None), detected))
    assert len(jobs_w4) == 1


@pytest.mark.parametrize(
    ("heads", "batch", "q_per_req", "seqlen", "block_slots"),
    [
        (1, 4, 1, 4096, None),
        (1, 2, 64, 4096, 8),
        (3, 2, 5, 2048, 7),
        (4, 2, 17, 4096, None),
        (8, 2, 4, 4096, 6),
    ],
)
def test_msa_h1_and_multi_head_cuda_graph_parity(
    heads: int,
    batch: int,
    q_per_req: int,
    seqlen: int,
    block_slots: int | None,
) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261229 + heads * 31 + q_per_req)
    page_size = 128
    pages_per_req = (seqlen + page_size - 1) // page_size
    num_pages = batch * pages_per_req + 2
    rows = batch * q_per_req + 1  # trailing inactive padded row

    query = (torch.randn((rows, heads, 128), device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    cache = (torch.randn((num_pages, page_size, 128), device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    page_table = (
        torch.randperm(batch * pages_per_req, device=device, dtype=torch.int32)
        .view(batch, pages_per_req)
        .contiguous()
    )
    cache_lengths = torch.tensor(
        [seqlen - req * 137 for req in range(batch)],
        dtype=torch.int32,
        device=device,
    )
    cu_seqlens_q = torch.arange(
        0, batch * q_per_req + 1, q_per_req, dtype=torch.int32, device=device
    )
    pos_parts = [
        torch.arange(
            int(cache_lengths[req]) - q_per_req,
            int(cache_lengths[req]),
            dtype=torch.int32,
            device=device,
        )
        for req in range(batch)
    ]
    pos_parts.append(torch.tensor([-1], dtype=torch.int32, device=device))
    positions = torch.cat(pos_parts)
    output = torch.full((heads, rows, 16), -999, dtype=torch.int32, device=device)

    caps = MSACaps(
        device=device,
        max_q_rows=rows,
        max_batch=batch,
        max_page_table_width=pages_per_req,
        num_index_heads=heads,
        page_size=page_size,
        max_q_per_request=q_per_req,
    )
    plan = plan_msa(
        caps,
        query=query,
        cache=cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        cu_seqlens_q=cu_seqlens_q,
        positions=positions,
    )
    if block_slots is not None:
        plan = replace(plan, override=Config(warps=4, block_slots=block_slots))

    scratch_box: dict[str, torch.Tensor] = {}
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def prepare(state):
            (spec,) = plan.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            scratch_box["scratch"] = scratch
            return PreparedCall(
                run=lambda: state.run(
                    query,
                    cache,
                    page_table,
                    cache_lengths,
                    cu_seqlens_q,
                    positions,
                    output,
                    scratch,
                ),
                owners=(scratch,),
            )

        session.prepare((plan.request(name="msa", prepare_call=prepare),))
        scratch = scratch_box["scratch"]
        run_msa(
            plan,
            query=query,
            cache=cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            cu_seqlens_q=cu_seqlens_q,
            positions=positions,
            output=output,
            scratch=scratch,
        )

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_msa(
                plan,
                query=query,
                cache=cache,
                page_table=page_table,
                cache_lengths=cache_lengths,
                cu_seqlens_q=cu_seqlens_q,
                positions=positions,
                output=output,
                scratch=scratch,
            )

        output.fill_(-999)
        scratch.fill_(255)
        graph.replay()
        torch.cuda.synchronize(device)

    expected = _reference_msa(
        query, cache, page_table, cache_lengths, cu_seqlens_q, positions
    )
    assert torch.equal(output, expected)


def test_msa_score_cubin_sass_h1_vs_multi_head(
    tmp_path: Path,
) -> None:
    from tests.experimental.b12x.test_sm120_decode_pdl import _find_cuobjdump

    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    def compile_and_inspect(heads: int) -> tuple[int, int, int, int]:
        pages = 32
        query = torch.zeros((4, heads, 128), dtype=torch.float8_e4m3fn, device=device)
        cache = torch.zeros((pages, 128, 128), dtype=torch.float8_e4m3fn, device=device)
        page_table = torch.arange(pages, dtype=torch.int32, device=device).view(
            1, pages
        )
        cache_lengths = torch.tensor([pages * 128], dtype=torch.int32, device=device)
        cu_seqlens_q = torch.tensor([0, 4], dtype=torch.int32, device=device)
        positions = torch.arange(
            pages * 128 - 4, pages * 128, dtype=torch.int32, device=device
        )
        output = torch.empty((heads, 4, 16), dtype=torch.int32, device=device)

        caps = MSACaps(
            device=device,
            max_q_rows=4,
            max_batch=1,
            max_page_table_width=pages,
            num_index_heads=heads,
            page_size=128,
            max_q_per_request=4,
        )
        plan = plan_msa(
            caps,
            query=query,
            cache=cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            cu_seqlens_q=cu_seqlens_q,
            positions=positions,
        )
        captured: dict[str, object] = {}
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:

            def prepare(state):
                captured["programs"] = state.programs
                (spec,) = plan.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
                return PreparedCall(
                    run=lambda: state.run(
                        query,
                        cache,
                        page_table,
                        cache_lengths,
                        cu_seqlens_q,
                        positions,
                        output,
                        scratch,
                    ),
                    owners=(scratch,),
                )

            session.prepare((plan.request(name=f"msa_h{heads}", prepare_call=prepare),))

        programs = captured["programs"]
        score_prog = programs[0]
        cubin_path = tmp_path / f"score_h{heads}.cubin"
        cubin_path.write_bytes(score_prog.asm["cubin"])
        res = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
        )
        sass = subprocess.check_output(
            [cuobjdump, "--dump-sass", str(cubin_path)], text=True
        )
        reg = int(re.search(r"REG:(\d+)", res).group(1))
        stack = int(re.search(r"STACK:(\d+)", res).group(1))
        ldg_ef = sum("LDG.E" in line and ".EF" in line for line in sass.splitlines())
        return len(programs), reg, stack, ldg_ef

    n_h1, reg_h1, stack_h1, ef_h1 = compile_and_inspect(1)
    n_h4, reg_h4, stack_h4, ef_h4 = compile_and_inspect(4)

    assert n_h1 == 2  # 1 _score + 1 _select
    assert n_h4 == 2
    assert stack_h1 == 0
    assert stack_h4 == 0
    assert abs(reg_h1 - reg_h4) <= 8
    assert ef_h1 > 0
    assert ef_h4 == 0
