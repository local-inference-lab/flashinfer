"""Unit-stride compilation, PTX/SASS L2 eviction, and CUDA parity tests for write_fp8_block128_kv."""

from __future__ import annotations

import ast
import os
import pathlib
import re
import subprocess
import sys

import pytest
import torch

from b12x.attention.qsa import _fp8_block128_kv as kv_mod
from b12x.attention.qsa import write_fp8_block128_kv

from ..conftest import require_b12x

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
_KV_PATH = (
    _REPO_ROOT
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "attention"
    / "qsa"
    / "_fp8_block128_kv.py"
)


def _reference_quantize_fp8_block128(
    x: torch.Tensor, *, scale_floor: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, kv_heads, head_dim = x.shape
    groups = head_dim // 128
    xf = x.to(torch.float32).reshape(tokens, kv_heads, groups, 128)
    amax = xf.abs().amax(dim=-1)
    amax_floor = torch.full_like(amax, 448.0 * float(scale_floor))
    amax = torch.maximum(amax, amax_floor)
    scale = amax / 448.0
    scale_bits = scale.view(torch.int32)
    rounded = ((scale_bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    scale = torch.where(torch.isnan(scale), scale, rounded)
    inv_scale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    quant = (xf * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return quant.reshape(tokens, kv_heads, head_dim), scale


def test_write_fp8_block128_kv_kernel_evict_first_and_scale_stride_contract() -> None:
    """Scale strides stay unspecialized while data loads/stores use evict_first."""
    kernel = kv_mod._write_fp8_block128_kv_kernel
    params = {p.name: p for p in kernel.params}
    for name in (
        "k_scale_page_stride",
        "k_scale_tok_stride",
        "k_scale_head_stride",
        "v_scale_page_stride",
        "v_scale_tok_stride",
        "v_scale_head_stride",
        "page_size",
        "total_slots",
        "amax_floor",
    ):
        assert params[name].do_not_specialize, f"{name} must be in do_not_specialize"

    # Data strides stay eligible for divisibility=16 vectorization.
    for name in (
        "key_tok_stride",
        "key_head_stride",
        "value_tok_stride",
        "value_head_stride",
        "k_cache_page_stride",
        "k_cache_tok_stride",
        "k_cache_head_stride",
        "v_cache_page_stride",
        "v_cache_tok_stride",
        "v_cache_head_stride",
    ):
        assert not params[name].do_not_specialize, (
            f"{name} should retain Triton divisibility specialization"
        )

    src = _KV_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_KV_PATH))
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_write_fp8_block128_kv_kernel"
    )
    evict_loads = 0
    evict_stores = 0
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            has_evict = any(
                kw.arg == "eviction_policy"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value == "evict_first"
                for kw in node.keywords
            )
            if node.func.attr == "load" and has_evict:
                evict_loads += 1
            elif node.func.attr == "store" and has_evict:
                evict_stores += 1
    assert evict_loads == 2
    assert evict_stores == 2


@pytest.mark.parametrize("head_dim", (128, 256))
def test_write_fp8_block128_kv_offline_ptx_evict_first_cpu(head_dim: int) -> None:
    """Offline Triton SM120 compilation emits L2::evict_first PTX and handles head_dim=128."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("offline PTX compilation skipped under TRITON_INTERPRET=1")
    import triton.compiler as tc
    from triton.backends.compiler import GPUTarget

    signature = {
        "key_ptr": "*bf16",
        "value_ptr": "*bf16",
        "key_cache_u8_ptr": "*u8",
        "value_cache_u8_ptr": "*u8",
        "key_scales_ptr": "*fp32",
        "value_scales_ptr": "*fp32",
        "slots_ptr": "*i64",
        "key_tok_stride": "i32",
        "key_head_stride": "i32",
        "value_tok_stride": "i32",
        "value_head_stride": "i32",
        "k_cache_page_stride": "i32",
        "k_cache_tok_stride": "i32",
        "k_cache_head_stride": "i32",
        "v_cache_page_stride": "i32",
        "v_cache_tok_stride": "i32",
        "v_cache_head_stride": "i32",
        "k_scale_page_stride": "i32",
        "k_scale_tok_stride": "i32",
        "k_scale_head_stride": "i32",
        "v_scale_page_stride": "i32",
        "v_scale_tok_stride": "i32",
        "v_scale_head_stride": "i32",
        "page_size": "i32",
        "total_slots": "i32",
        "amax_floor": "fp32",
    }
    attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(0, 17)}
    compiled = tc.compile(
        tc.ASTSource(
            fn=kv_mod._write_fp8_block128_kv_kernel,
            signature=signature,
            constexprs={"HEAD_DIM": head_dim, "GROUP": 128},
            attrs=attrs,
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 1},
    )
    ptx = compiled.asm["ptx"]
    expected_groups = head_dim // 128
    assert "L2::evict_first" in ptx, (
        f"Expected L2::evict_first policy in PTX (D={head_dim})"
    )
    ld_evict = len(re.findall(r"ld\.global[^\n]*evict_first", ptx))
    st_evict = len(re.findall(r"st\.global[^\n]*evict_first", ptx))
    assert ld_evict == 2 * expected_groups, (
        f"Expected {2 * expected_groups} evict_first ld.global ops in PTX (D={head_dim}), got {ld_evict}"
    )
    assert st_evict == 2 * expected_groups, (
        f"Expected {2 * expected_groups} evict_first st.global ops in PTX (D={head_dim}), got {st_evict}"
    )


@torch.inference_mode()
@pytest.mark.parametrize(
    ("head_dim", "kv_heads", "page_size", "dtype"),
    [
        (128, 4, 64, torch.bfloat16),
        (128, 1, 64, torch.float16),
        (128, 1, 1, torch.bfloat16),
        (256, 8, 64, torch.bfloat16),
    ],
)
def test_write_fp8_block128_kv_unit_strides_bit_exact_and_cudagraph(
    head_dim: int,
    kv_heads: int,
    page_size: int,
    dtype: torch.dtype,
) -> None:
    """head_dim=128, kv_heads=1, page_size=1, and D=256 compile and match bit-for-bit."""
    device = require_b12x()
    torch.manual_seed(1200 + head_dim + kv_heads * 7 + page_size)
    tokens = 19
    pages = max((tokens + page_size - 1) // page_size + 4, 24)

    key = torch.randn((tokens, kv_heads, head_dim), dtype=dtype, device=device) * 2.0
    value = torch.randn((tokens, kv_heads, head_dim), dtype=dtype, device=device) * 2.0
    key[0, 0, :128] = 0.0
    value[1, 0, :128] = 448.0 * 4.0

    k_cache = torch.full(
        (pages, page_size, kv_heads, head_dim), 0x5A, dtype=torch.uint8, device=device
    ).view(torch.float8_e4m3fn)
    v_cache = torch.full(
        (pages, page_size, kv_heads, head_dim), 0xA5, dtype=torch.uint8, device=device
    ).view(torch.float8_e4m3fn)
    k_scales = torch.full(
        (pages, page_size, kv_heads, head_dim // 128),
        -7.0,
        dtype=torch.float32,
        device=device,
    )
    v_scales = torch.full_like(k_scales, -9.0)

    slots = torch.randperm(pages * page_size, device=device)[:tokens].to(torch.int64)
    slots[3] = -1
    slots[4] = pages * page_size + 5

    # Confirm the unit-stride conditions that crashed prior Triton specialization.
    if head_dim == 128:
        assert k_scales.stride(2) == 1
        if kv_heads == 1:
            assert k_scales.stride(1) == 1
            if page_size == 1:
                assert k_scales.stride(0) == 1

    write_fp8_block128_kv(
        key, value, k_cache, v_cache, k_scales, v_scales, slots, scale_floor=1e-6
    )
    torch.cuda.synchronize(device)

    ref_kq, ref_ks = _reference_quantize_fp8_block128(key, scale_floor=1e-6)
    ref_vq, ref_vs = _reference_quantize_fp8_block128(value, scale_floor=1e-6)
    written: set[int] = set()
    for t in range(tokens):
        s = int(slots[t].item())
        if s < 0 or s >= pages * page_size:
            continue
        written.add(s)
        p, off = divmod(s, page_size)
        assert torch.equal(
            k_cache[p, off].view(torch.uint8), ref_kq[t].view(torch.uint8)
        )
        assert torch.equal(
            v_cache[p, off].view(torch.uint8), ref_vq[t].view(torch.uint8)
        )
        assert torch.equal(
            k_scales[p, off].view(torch.int32), ref_ks[t].view(torch.int32)
        )
        assert torch.equal(
            v_scales[p, off].view(torch.int32), ref_vs[t].view(torch.int32)
        )

    # Verify CUDAGraph capture & replay.
    k_eager = k_cache.view(torch.uint8).clone()
    v_eager = v_cache.view(torch.uint8).clone()
    ks_eager = k_scales.clone()
    vs_eager = v_scales.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write_fp8_block128_kv(
            key, value, k_cache, v_cache, k_scales, v_scales, slots, scale_floor=1e-6
        )
    k_cache.view(torch.uint8).fill_(0x5A)
    v_cache.view(torch.uint8).fill_(0xA5)
    k_scales.fill_(-7.0)
    v_scales.fill_(-9.0)
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(k_cache.view(torch.uint8), k_eager)
    assert torch.equal(v_cache.view(torch.uint8), v_eager)
    assert torch.equal(k_scales, ks_eager)
    assert torch.equal(v_scales, vs_eager)
    graph.reset()


@torch.inference_mode()
def test_write_fp8_block128_kv_sass_evict_first_and_scale_stride_dedup(
    tmp_path: pathlib.Path,
) -> None:
    """Verify LDG/STG.E*.EF SASS, STACK:0, and single cubin across unit/non-unit scale strides."""
    device = require_b12x()
    from tests.experimental.b12x.test_sm120_decode_pdl import _find_cuobjdump

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    cache_dir = tmp_path / "triton_kv_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    # Run in an isolated subprocess with a fresh TRITON_CACHE_DIR so prior tests
    # in the same pytest process cannot mask compilation and Triton 3.x internal
    # cache attributes do not need to be mutated.
    script = f"""
import torch
from b12x.attention.qsa import write_fp8_block128_kv
device = torch.device("cuda", {dev_idx})
torch.cuda.set_device(device)
for kv_heads, page_size, pages in ((1, 1, 16), (4, 64, 4)):
    tokens = 8
    key = torch.randn((tokens, kv_heads, 128), dtype=torch.bfloat16, device=device)
    value = torch.randn((tokens, kv_heads, 128), dtype=torch.bfloat16, device=device)
    kc = torch.zeros((pages, page_size, kv_heads, 128), dtype=torch.float8_e4m3fn, device=device)
    vc = torch.zeros_like(kc)
    ks = torch.zeros((pages, page_size, kv_heads, 1), dtype=torch.float32, device=device)
    vs = torch.zeros_like(ks)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    write_fp8_block128_kv(key, value, kc, vc, ks, vs, slots)
torch.cuda.synchronize(device)
"""
    env = dict(os.environ)
    env["TRITON_CACHE_DIR"] = str(cache_dir)
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(_REPO_ROOT / "flashinfer" / "experimental"),
            str(_REPO_ROOT),
            env.get("PYTHONPATH", ""),
        ]
    ).strip(os.pathsep)
    subprocess.run([sys.executable, "-c", script], env=env, check=True)

    cubins = sorted(cache_dir.rglob("*.cubin"))
    assert len(cubins) == 1, f"Expected 1 deduped cubin, got {len(cubins)}"

    res = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", str(cubins[0])], text=True
    )
    assert "STACK:0" in res, f"Unexpected stack usage:\n{res}"
    sass = subprocess.check_output(
        [cuobjdump, "--dump-sass", str(cubins[0])], text=True
    )
    ldg_ef = len(re.findall(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
    stg_ef = len(re.findall(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.EF\b", sass))
    assert ldg_ef > 0, "Expected LDG.E*.EF in SASS"
    assert stg_ef > 0, "Expected STG.E*.EF in SASS"
