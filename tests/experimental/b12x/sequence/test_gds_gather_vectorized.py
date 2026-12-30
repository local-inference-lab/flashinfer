"""Offline SM120 PTX, GPU parity, CUDA-graph, and SASS tests for vectorized GDS row gather."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from b12x.sequence._shared._gds import _gather, compile_gather


def _compile_offline_ptx() -> object:
    src = ASTSource(
        fn=_gather,
        signature={
            "arena": "*u8",
            "descriptors": "*i64",
            "weights": "*u8",
            "scales": "*u8",
        },
        constexprs={"BLOCK": 256},
        attrs={
            (0,): [["tt.divisibility", 16]],
            (1,): [["tt.divisibility", 16]],
            (2,): [["tt.divisibility", 16]],
            (3,): [["tt.divisibility", 16]],
        },
    )
    return triton.compile(
        src, target=GPUTarget("cuda", 120, 32), options={"num_warps": 4}
    )


def _audit_ptx(ptx: str) -> dict[str, int]:
    return {
        "ld_v4": len(re.findall(r"\bld\.global\b[^\n]*\.v4\.", ptx)),
        "st_v4": len(re.findall(r"\bst\.global\b[^\n]*\.v4\.", ptx)),
        "evict_first": len(re.findall(r"L2::evict_first", ptx)),
        "ld_evict_hint": len(
            re.findall(r"\bld\.global\b[^\n]*(?:evict_first|L2::cache_hint)", ptx)
        ),
        "st_evict_hint": len(
            re.findall(r"\bst\.global\b[^\n]*(?:evict_first|L2::cache_hint)", ptx)
        ),
        "params": len(re.findall(r"\.param\s+\.[a-z0-9_]+\s+\S+", ptx)),
    }


def test_sequence_gds_gather_emits_vectorized_evict_first_ptx_and_clean_abi() -> None:
    """Offline SM120 PTX must vectorize aligned-16 fragments with zero scratch/smem and 6-param ABI."""
    prog = _compile_offline_ptx()
    m = prog.metadata
    assert m.global_scratch_size == 0
    assert m.profile_scratch_size == 0
    assert m.shared == 0
    assert m.num_ctas == 1
    assert m.num_warps == 4

    stats = _audit_ptx(prog.asm["ptx"])
    assert stats["params"] == 6
    assert stats["ld_v4"] >= 2
    assert stats["st_v4"] >= 2
    assert stats["evict_first"] >= 1
    assert stats["ld_evict_hint"] >= 2
    assert stats["st_evict_hint"] == 0


@pytest.mark.parametrize(
    "bad_ptr",
    ["arena", "descriptors", "weight", "scale"],
)
def test_gds_rows_rejects_unaligned_base_pointers_and_rolls_back(
    bad_ptr: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GdsRows.__init__ rejects non-16-byte-aligned arena/descriptor/plane pointers."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from b12x.loader import _gds_native
    from b12x.sequence._shared import _gds, disk_table

    closed: list[object] = []
    arena_ptr = 16392 if bad_ptr == "arena" else 16384
    desc_ptr = 32776 if bad_ptr == "descriptors" else 32768
    weight_ptr = 4104 if bad_ptr == "weight" else 4096
    scale_ptr = 8200 if bad_ptr == "scale" else 8192

    class _FakeNative:
        def create(self, *args):
            return "reader"

        def info(self, reader):
            return (arena_ptr, desc_ptr, 1024, 16, 2)

        def configure_gather(self, *args):
            raise AssertionError("configure_gather must not run on unaligned buffers")

        def close(self, reader):
            closed.append(reader)

    fake_program = SimpleNamespace(
        _init_handles=lambda: None,
        function=12345,
        metadata=SimpleNamespace(
            global_scratch_size=0,
            profile_scratch_size=0,
            num_ctas=1,
            launch_cooperative_grid=False,
            launch_pdl=False,
            num_warps=4,
            warp_size=32,
            shared=0,
        ),
    )

    alloc_ptrs = iter((weight_ptr, scale_ptr))

    monkeypatch.setattr(_gds_native, "load", lambda: _FakeNative())
    monkeypatch.setattr(_gds, "compile_gather", lambda ordinal: fake_program)
    monkeypatch.setattr(
        disk_table, "_tensor_from_pointer", lambda ptr, **kw: SimpleNamespace(ptr=ptr)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace())
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, **kw: SimpleNamespace(data_ptr=lambda p=next(alloc_ptrs): p),
    )

    cache = SimpleNamespace(
        device=torch.device("cuda", 0),
        shard_rows=4,
        table_rows=4,
        shard_start=0,
        shard_end=4,
        weight_row_bytes=64,
        scale_row_bytes=16,
        max_lookups=4,
    )
    with pytest.raises(ValueError, match="16-byte aligned"):
        _gds.GdsRows(cache, queue_depth=1)
    assert closed == ["reader"]


def _audit_cubin_sass(cuobjdump: str, prog) -> dict[str, int]:
    cubin = prog.asm["cubin"]
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as fh:
        fh.write(cubin)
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
            1 for op in ops if op.startswith("LDG.") and ".128" in op and ".EF" in op
        ),
        "stg128": sum(1 for op in ops if op.startswith("STG.") and ".128" in op),
        "stg_ef": sum(1 for op in ops if op.startswith("STG.") and ".EF" in op),
    }


def _reference_gather(
    arena: torch.Tensor,
    descriptors: torch.Tensor,
    weights_init: torch.Tensor,
    scales_init: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    w = weights_init.clone()
    s = scales_init.clone()
    for src, dst, length, plane in descriptors.tolist():
        if length <= 0:
            continue
        target = s if plane != 0 else w
        target[dst : dst + length].copy_(arena[src : src + length])
    return w, s


def test_compile_gather_aligned_unaligned_parity_cudagraph_and_sass_cuda() -> None:
    """compile_gather satisfies _gds_reader.c invariants, SASS, mixed-alignment parity, and CUDA graphs."""
    from tests.experimental.b12x.conftest import require_b12x
    from tests.experimental.b12x.test_sm120_decode_pdl import _find_cuobjdump

    require_b12x()
    device_idx = torch.cuda.current_device()
    device = torch.device("cuda", device_idx)

    prog = compile_gather(device_idx)
    prog._init_handles()
    m = prog.metadata
    assert m.global_scratch_size == 0
    assert m.profile_scratch_size == 0
    assert m.shared == 0
    assert m.num_ctas == 1
    assert m.num_warps * m.warp_size == 128

    cuobjdump = _find_cuobjdump()
    if cuobjdump is not None:
        sass = _audit_cubin_sass(cuobjdump, prog)
        assert sass["stack"] == 0, sass
        assert sass["ldg128_ef"] >= 2, sass
        assert sass["stg128"] >= 2, sass
        assert sass["stg_ef"] == 0, sass

    gen = torch.Generator(device=device).manual_seed(1234)
    arena = torch.randint(
        0, 256, (65536,), dtype=torch.uint8, device=device, generator=gen
    )
    weights_init = torch.full((32768,), 0xA5, dtype=torch.uint8, device=device)
    scales_init = torch.full((8192,), 0x5A, dtype=torch.uint8, device=device)

    # Mix aligned-16 multi-iteration fragments, small aligned-16 fragments,
    # unaligned source/dest/length fragments, zero-length fragments, and both planes
    # separated by untouched sentinel guard bytes.
    descriptors = torch.tensor(
        [
            [0, 16, 4096, 0],  # aligned-16 max PLE_BLOCK (4096 B), plane 0
            [4112, 4128, 320, 0],  # Qwen3.8 PLE BF16 weight row (320 B), plane 0
            [4448, 4464, 256, 0],  # Engram FP8 weight row (256 B), plane 0
            [4720, 4736, 160, 0],  # Qwen3.8 PLE FP8 weight row (160 B), plane 0
            [4896, 4912, 80, 0],  # Qwen3.8 PLE NVFP4 weight row (80 B), plane 0
            [8208, 8224, 4112, 0],  # aligned-16 partial second iteration, plane 0
            [12433, 12448, 256, 0],  # unaligned source offset, plane 0
            [12704, 12707, 128, 0],  # unaligned dest offset, plane 0
            [12848, 12864, 73, 0],  # unaligned length, plane 0
            [12944, 12960, 0, 0],  # zero-length no-op, plane 0
            [16384, 32, 2048, 1],  # aligned-16 multi-vector, plane 1 (scales)
            [18432, 2112, 16, 1],  # aligned-16 minimal 16 B, plane 1
            [18456, 2144, 8, 1],  # Engram 8 B scale row (byte fallback), plane 1
            [18480, 2160, 10, 1],  # Qwen3.8 PLE 10 B scale row (byte fallback), plane 1
            [18512, 2177, 19, 1],  # unaligned dest & length fallback, plane 1
            [18544, 2208, 0, 1],  # zero-length no-op, plane 1
        ],
        dtype=torch.int64,
        device=device,
    )

    ref_w, ref_s = _reference_gather(
        arena.cpu(), descriptors.cpu(), weights_init.cpu(), scales_init.cpu()
    )

    weights = weights_init.clone()
    scales = scales_init.clone()
    prog[(descriptors.shape[0], 1, 1)](arena, descriptors, weights, scales)
    torch.cuda.synchronize(device)
    assert torch.equal(weights.cpu(), ref_w)
    assert torch.equal(scales.cpu(), ref_s)

    # CUDA Graph capture + replay on a non-blocking stream with explicit stream sync.
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        prog[(descriptors.shape[0], 1, 1)](arena, descriptors, weights, scales)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        prog[(descriptors.shape[0], 1, 1)](arena, descriptors, weights, scales)

    with torch.cuda.stream(stream):
        weights.copy_(weights_init)
        scales.copy_(scales_init)
        graph.replay()
    stream.synchronize()
    assert torch.equal(weights.cpu(), ref_w)
    assert torch.equal(scales.cpu(), ref_s)
