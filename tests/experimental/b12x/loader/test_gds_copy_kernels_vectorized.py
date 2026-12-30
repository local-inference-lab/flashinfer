"""Offline SM120 PTX and GPU parity/SASS tests for vectorized GDS checkpoint copies."""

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

from b12x.loader._gds_kernels import _copy_rows, _copy_rows_aligned16, compile_copies


def _compile_offline_ptx(
    fn,
    *,
    src_ty: str,
    dst_ty: str,
    expand: bool,
    attrs: dict[tuple[int, ...], list[list[object]]],
) -> object:
    src = ASTSource(
        fn=fn,
        signature={
            "source": src_ty,
            "destination": dst_ty,
            "row_bytes": "i64",
            "rows": "i64",
            "source_stride": "i64",
            "destination_stride": "i64",
        },
        constexprs={"EXPAND": expand, "BLOCK": 1024},
        attrs=attrs,
    )
    return triton.compile(
        src, target=GPUTarget("cuda", 120, 32), options={"num_warps": 4}
    )


def _audit_ptx(ptx: str) -> dict[str, int]:
    return {
        "ld_b8": len(re.findall(r"\bld\.global\b[^\n]*\.[bu]8\b", ptx)),
        "st_b8": len(re.findall(r"\bst\.global\b[^\n]*\.[bu]8\b", ptx)),
        "ld_v2": len(re.findall(r"\bld\.global\b[^\n]*\.v2\.", ptx)),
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


def test_aligned16_gds_copy_kernels_emit_vectorized_evict_first_ptx_and_clean_abi() -> (
    None
):
    """Offline SM120 PTX must vectorize aligned copy/expand with zero scratch/smem."""
    copy_prog = _compile_offline_ptx(
        _copy_rows_aligned16,
        src_ty="*u32",
        dst_ty="*u32",
        expand=False,
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    expand_prog = _compile_offline_ptx(
        _copy_rows_aligned16,
        src_ty="*u16",
        dst_ty="*u32",
        expand=True,
        attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )

    for prog in (copy_prog, expand_prog):
        m = prog.metadata
        assert m.global_scratch_size == 0
        assert m.profile_scratch_size == 0
        assert m.shared == 0
        assert m.num_ctas == 1
        assert m.num_warps == 4

    copy_stats = _audit_ptx(copy_prog.asm["ptx"])
    assert copy_stats["params"] == 8
    assert copy_stats["ld_b8"] == 0
    assert copy_stats["st_b8"] == 0
    assert copy_stats["ld_v4"] >= 2
    assert copy_stats["st_v4"] >= 2
    assert copy_stats["evict_first"] >= 1
    assert copy_stats["ld_evict_hint"] >= 2
    assert copy_stats["st_evict_hint"] == 0

    expand_stats = _audit_ptx(expand_prog.asm["ptx"])
    assert expand_stats["params"] == 8
    assert expand_stats["ld_b8"] == 0
    assert expand_stats["st_b8"] == 0
    assert expand_stats["ld_v2"] >= 2
    assert expand_stats["st_v4"] >= 2
    assert expand_stats["evict_first"] >= 1
    assert expand_stats["ld_evict_hint"] >= 2
    assert expand_stats["st_evict_hint"] == 0


def test_unaligned_gds_copy_fallback_keeps_clean_abi() -> None:
    """Byte-granularity fallback must remain scratch-free with matching 8-parameter ABI."""
    for expand in (False, True):
        prog = _compile_offline_ptx(
            _copy_rows,
            src_ty="*u8",
            dst_ty="*u8",
            expand=expand,
            attrs={},
        )
        m = prog.metadata
        assert m.global_scratch_size == 0
        assert m.shared == 0
        assert m.num_warps == 4
        assert _audit_ptx(prog.asm["ptx"])["params"] == 8


def _audit_cubin_sass(prog) -> dict[str, int]:
    cubin = prog.asm["cubin"]
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as fh:
        fh.write(cubin)
        path = fh.name
    try:
        res = subprocess.check_output(
            ["cuobjdump", "--dump-resource-usage", path], text=True
        )
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", path], text=True)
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
        "ldg64_ef": sum(
            1 for op in ops if op.startswith("LDG.") and ".64" in op and ".EF" in op
        ),
        "stg128": sum(1 for op in ops if op.startswith("STG.") and ".128" in op),
        "stg_ef": sum(1 for op in ops if op.startswith("STG.") and ".EF" in op),
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compile_copies_aligned16_parity_guard_bands_and_sass() -> None:
    """compile_copies returns 4 valid programs; aligned16 matches _copy_rows bit-for-bit."""
    programs = compile_copies(0)
    assert len(programs) == 4
    copy_u8, expand_u8, copy_v16, expand_v16 = programs

    copy_sass = _audit_cubin_sass(copy_v16)
    assert copy_sass["stack"] == 0
    assert copy_sass["ldg128_ef"] >= 1
    assert copy_sass["stg128"] >= 1
    assert copy_sass["stg_ef"] == 0

    expand_sass = _audit_cubin_sass(expand_v16)
    assert expand_sass["stack"] == 0
    assert expand_sass["ldg64_ef"] >= 1
    assert expand_sass["stg128"] >= 1
    assert expand_sass["stg_ef"] == 0

    # 1. Strided 2D copy with non-trivial guard bands before/after each row.
    rows, row_bytes, src_stride, dst_stride = 137, 144, 208, 176
    src = torch.randint(0, 256, (rows * src_stride,), dtype=torch.uint8, device="cuda")
    dst_ref = torch.full((rows * dst_stride,), 0xA5, dtype=torch.uint8, device="cuda")
    dst_opt = dst_ref.clone()

    copy_u8[((rows * row_bytes + 1023) // 1024, 1, 1)](
        src, dst_ref, row_bytes, rows, src_stride, dst_stride
    )
    copy_v16[((rows * (row_bytes >> 2) + 1023) // 1024, 1, 1)](
        src.view(torch.uint32),
        dst_opt.view(torch.uint32),
        row_bytes,
        rows,
        src_stride,
        dst_stride,
    )
    assert torch.equal(dst_opt, dst_ref)

    # 2. BF16 -> FP32 expansion with 16-byte-aligned src/dst and 8-mod-16 row_bytes/src_stride.
    e_rows, e_row_bytes, e_src_stride, e_dst_stride = 97, 72, 88, 160
    e_src = torch.randint(
        0,
        256,
        (e_rows * e_src_stride,),
        dtype=torch.uint8,
        device="cuda",
    )
    assert e_src.data_ptr() % 16 == 0
    e_dst_ref = torch.full(
        (e_rows * e_dst_stride,), 0x5A, dtype=torch.uint8, device="cuda"
    )
    e_dst_opt = e_dst_ref.clone()

    expand_u8[((e_rows * (e_row_bytes // 2) + 1023) // 1024, 1, 1)](
        e_src, e_dst_ref, e_row_bytes, e_rows, e_src_stride, e_dst_stride
    )
    expand_v16[((e_rows * (e_row_bytes // 2) + 1023) // 1024, 1, 1)](
        e_src.view(torch.uint16),
        e_dst_opt.view(torch.uint32),
        e_row_bytes,
        e_rows,
        e_src_stride,
        e_dst_stride,
    )
    assert torch.equal(e_dst_opt, e_dst_ref)
