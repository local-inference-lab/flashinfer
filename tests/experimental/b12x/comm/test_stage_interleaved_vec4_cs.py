"""Offline SM120 PTX, CUDA parity, fallback, CUDA-graph, and SASS tests for prefix-mode _stage_interleaved."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile

import pytest
import torch
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from b12x.comm import peer_record_gather
from b12x.comm.peer_record_gather import _kernel as gather_kernel
from b12x.comm.peer_record_gather import _stage as stage_mod
from b12x.preparation import PreparationSession, PreparedCall


def _compile_stage_offline(words: int, block: int):
    sig = {
        "Peers": "*i64",
        "Table": "*i32",
        "End": "*i64",
        "Tokens": "*i32",
        "Slots": "*i32",
        "Counts": "*i32",
        "Out": "*i32",
        "first": "i32",
        "rows": "i32",
        "capacity": "i32",
    }
    consts = {
        "TOPK": 2048,
        "WORLD": 8,
        "PAGE": 64,
        "COLUMNS": 128,
        "PEER_PAGES": 128,
        "WORDS": words,
        "TILE": 8,
        "BLOCK": block,
    }
    return triton_compile(
        ASTSource(
            fn=gather_kernel._stage_interleaved, signature=sig, constexprs=consts
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4},
    )


def test_stage_interleaved_prefix_vec4_cs_offline_ptx_and_no_div16() -> None:
    """Offline SM120 PTX emits 128-bit .cs loads + write-back stores for 16B-multiple records only."""
    c_576 = _compile_stage_offline(words=144, block=256)
    ptx_576 = c_576.asm["ptx"]
    ttir_576 = c_576.asm["ttir"]
    func_sig = [line for line in ttir_576.splitlines() if "tt.func public" in line]
    assert func_sig and "tt.divisibility = 16" not in func_sig[0]
    assert c_576.metadata.shared == 0
    assert len(re.findall(r"\bld\.global\.cs\.v4\.b32\b", ptx_576)) >= 1
    assert len(re.findall(r"\bst\.global\.v4\.b32\b", ptx_576)) >= 1
    assert len(re.findall(r"\bst\.global\.[^\n]*(?:\.cs\.|evict_first)", ptx_576)) == 0

    # Non-16B-multiple record width (36 B = 9 words) must elide the vec4 path at compile time.
    c_36 = _compile_stage_offline(words=9, block=16)
    ptx_36 = c_36.asm["ptx"]
    assert len(re.findall(r"\bld\.global\.cs\.v4\.b32\b", ptx_36)) == 0
    assert len(re.findall(r"\bst\.global\.v4\.b32\b", ptx_36)) == 0


def _audit_cubin_sass(cuobjdump: str, compiled) -> dict[str, int]:
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as fh:
        fh.write(compiled.asm["cubin"])
        path = fh.name
    try:
        res = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", path], text=True
        )
        sass = subprocess.check_output([cuobjdump, "--dump-sass", path], text=True)
    finally:
        os.unlink(path)
    reg = max((int(m) for m in re.findall(r"REG:(\d+)", res)), default=0)
    stack = max((int(m) for m in re.findall(r"STACK:(\d+)", res)), default=0)
    ops = re.findall(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", sass)
    return {
        "reg": reg,
        "stack": stack,
        "ldg128_ef": sum(
            1 for op in ops if op.startswith("LDG.E") and ".128" in op and ".EF" in op
        ),
        "stg128": sum(1 for op in ops if op.startswith("STG.E") and ".128" in op),
        "stg_ef": sum(1 for op in ops if op.startswith("STG.E") and ".EF" in op),
    }


def _reference_prefix_stage(
    storage_cpu: torch.Tensor,
    peer_valid: list[bool],
    table_cpu: torch.Tensor,
    end_val: int,
    world: int,
    page: int,
    peer_pages: int,
    capacity: int,
    record_bytes: int,
) -> torch.Tensor:
    out = torch.zeros((capacity, record_bytes), dtype=torch.uint8)
    for tok in range(end_val):
        peer = tok % world
        local_idx = tok // world
        col = local_idx // page
        if not peer_valid[peer] or col >= table_cpu.numel():
            continue
        pg = int(table_cpu[col].item())
        slot = pg * page + (local_idx % page)
        if 0 <= slot < peer_pages * page:
            out[tok].copy_(storage_cpu[peer, slot])
    return out


def test_stage_interleaved_prefix_vec4_cs_parity_fallbacks_graph_and_sass_cuda() -> (
    None
):
    """Verify live SASS, aligned-16 prefix parity, 4B-aligned fallbacks, selection parity, and CUDA graph."""
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import _find_cuobjdump

    require_b12x()
    device_idx = torch.cuda.current_device()
    device = torch.device("cuda", device_idx)

    world = 3
    page = 8
    peer_pages = 6
    table_cols = 8
    rows = 4
    topk = 16
    capacity = 140
    record_bytes = 576
    q = peer_record_gather.InterleavedStageQuery(
        rows=rows,
        topk=topk,
        world_size=world,
        page_size=page,
        table_columns=table_cols,
        peer_pages=peer_pages,
        capacity=capacity,
        record_bytes=record_bytes,
    )

    # 1) Live SASS check on compiled cubin.
    compiled = stage_mod.compile_stage_program(
        stage_mod._compile_stage_program_payload(q), 8, device_idx
    )
    func_sig = [
        line for line in compiled.asm["ttir"].splitlines() if "tt.func public" in line
    ]
    assert func_sig and "tt.divisibility = 16" not in func_sig[0]
    cuobjdump = _find_cuobjdump()
    if cuobjdump is not None:
        sass = _audit_cubin_sass(cuobjdump, compiled)
        assert sass["stack"] == 0, sass
        assert sass["ldg128_ef"] >= 2, sass
        assert sass["stg128"] >= 2, sass
        assert sass["stg_ef"] == 0, sass

    gen = torch.Generator(device=device).manual_seed(2026)
    storage = torch.randint(
        0,
        256,
        (world, peer_pages * page, record_bytes),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    # Include a null peer base (peer 2 = 0), invalid page (-1), and OOB page (peer_pages).
    peers = torch.tensor(
        [storage[0].data_ptr(), storage[1].data_ptr(), 0],
        dtype=torch.int64,
        device=device,
    )
    table = torch.tensor(
        [0, 3, -1, 5, peer_pages, 1, 2, 4], dtype=torch.int32, device=device
    )
    end_val = 125  # non-multiple of TILE * WORLD
    end_t = torch.tensor([end_val], dtype=torch.int64, device=device)
    tokens = torch.zeros((rows, topk), dtype=torch.int32, device=device)
    slots = torch.zeros((rows, topk), dtype=torch.int32, device=device)
    counts = torch.full((rows,), topk, dtype=torch.int32, device=device)
    out = torch.full((capacity, record_bytes), 0xEE, dtype=torch.uint8, device=device)

    expected = _reference_prefix_stage(
        storage.cpu(),
        [True, True, False],
        table.cpu(),
        end_val,
        world,
        page,
        peer_pages,
        capacity,
        record_bytes,
    )

    p = peer_record_gather.plan_interleaved_stage(q, device=device)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                p.request(
                    name="stage_vec4_cs",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            peers, table, end_t, tokens, slots, counts, out, True
                        ),
                        owners=(
                            storage,
                            peers,
                            table,
                            end_t,
                            tokens,
                            slots,
                            counts,
                            out,
                        ),
                    ),
                ),
            )
        )

        # 2) Aligned-16 prefix=True fast path.
        peer_record_gather.stage_interleaved_records(
            p, peers, table, end_t, tokens, slots, counts, out, first=True
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out[:end_val].cpu(), expected[:end_val])
        # Tail rows >= end_val remain untouched.
        assert torch.equal(
            out[end_val:].cpu(),
            torch.full((capacity - end_val, record_bytes), 0xEE, dtype=torch.uint8),
        )

        # first=False in prefix mode is a no-op (reuses staged bytes).
        storage.bitwise_xor_(0xFF)
        peer_record_gather.stage_interleaved_records(
            p, peers, table, end_t, tokens, slots, counts, out, first=False
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out[:end_val].cpu(), expected[:end_val])
        storage.bitwise_xor_(0xFF)

        # 3) 4-byte-aligned (non-16B) Out fallback.
        raw_out = torch.full(
            (capacity * record_bytes + 16,), 0xDD, dtype=torch.uint8, device=device
        )
        out_off4 = raw_out[4 : 4 + capacity * record_bytes].view(capacity, record_bytes)
        assert out_off4.data_ptr() % 16 == 4
        peer_record_gather.stage_interleaved_records(
            p, peers, table, end_t, tokens, slots, counts, out_off4, first=True
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out_off4[:end_val].cpu(), expected[:end_val])

        # 4) 4-byte-aligned (non-16B) peer base fallback.
        raw_peer0 = torch.empty(
            (peer_pages * page * record_bytes + 16,), dtype=torch.uint8, device=device
        )
        peer0_off4 = raw_peer0[4 : 4 + peer_pages * page * record_bytes].view(
            peer_pages * page, record_bytes
        )
        peer0_off4.copy_(storage[0])
        assert peer0_off4.data_ptr() % 16 == 4
        peers_off4 = torch.tensor(
            [peer0_off4.data_ptr(), storage[1].data_ptr(), 0],
            dtype=torch.int64,
            device=device,
        )
        out.fill_(0xCC)
        peer_record_gather.stage_interleaved_records(
            p, peers_off4, table, end_t, tokens, slots, counts, out, first=True
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out[:end_val].cpu(), expected[:end_val])

        # 5) Selection mode (prefix=False, end > capacity) with shared tokens across rows.
        end_sel = torch.tensor([capacity + 20], dtype=torch.int64, device=device)
        sel_tokens = torch.arange(topk, dtype=torch.int32, device=device).repeat(
            rows, 1
        )
        sel_slots = (sel_tokens // world) % (peer_pages * page)
        sel_counts = torch.tensor([topk, 5, 0, 11], dtype=torch.int32, device=device)
        out.fill_(0xBB)
        peer_record_gather.stage_interleaved_records(
            p, peers, table, end_sel, sel_tokens, sel_slots, sel_counts, out, first=True
        )
        torch.cuda.synchronize(device)
        exp_sel = torch.zeros((rows * topk, record_bytes), dtype=torch.uint8)
        for r in range(rows):
            for k in range(int(sel_counts[r].item())):
                tk = int(sel_tokens[r, k].item())
                pr = tk % world
                sl = int(sel_slots[r, k].item())
                if pr < 2:
                    exp_sel[r * topk + k].copy_(storage[pr, sl].cpu())
        assert torch.equal(out[: rows * topk].cpu(), exp_sel)

        # 6) Stream-synchronized CUDA Graph replay on aligned prefix=True path.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            peer_record_gather.stage_interleaved_records(
                p, peers, table, end_t, tokens, slots, counts, out, first=True
            )
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph, stream=stream):
            peer_record_gather.stage_interleaved_records(
                p, peers, table, end_t, tokens, slots, counts, out, first=True
            )
        session.freeze()
        try:
            with torch.cuda.stream(stream):
                out.fill_(0xAA)
                graph.replay()
            stream.synchronize()
            assert torch.equal(out[:end_val].cpu(), expected[:end_val])
            assert torch.equal(
                out[end_val:].cpu(),
                torch.full((capacity - end_val, record_bytes), 0xAA, dtype=torch.uint8),
            )
        finally:
            graph.reset()
