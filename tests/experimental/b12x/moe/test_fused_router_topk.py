"""SM120 single-launch fused Router GEMV + Top-K with PDL weight prefetch tests."""

from __future__ import annotations

import glob
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import cuda.bindings.driver as cu
import pytest
import torch

from b12x._lib import compiler as _b12x_compiler
from b12x._lib.compile_plan import load_programs, program_keys
from b12x.moe import fused_moe
from b12x.moe._shared.routing import route_topk

from ..conftest import require_b12x


def _reference_linear_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.mm(x.float(), weight.float().t())


def _run_reference_route(
    logits: torch.Tensor,
    top_k: int,
    *,
    score_func: str = "sigmoid",
    renormalize: bool = True,
    correction_bias: torch.Tensor | None = None,
    image_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = logits.shape[0]
    dev = logits.device
    tl = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
    rw = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    route_topk(
        logits,
        tl,
        ids,
        rw,
        renormalize=renormalize,
        score_func=score_func,
        correction_bias=correction_bias,
        image_correction_bias=image_correction_bias,
        image_mask=image_mask,
        routed_scaling_factor=routed_scaling_factor,
        num_valid_tokens=num_valid_tokens,
    )
    return tl, ids, rw


@pytest.mark.parametrize("rows", [1, 2, 4, 7, 8, 16])
@pytest.mark.parametrize("score_func", ["sigmoid", "sqrtsoftplus", "softmax"])
def test_fused_router_topk_ds41_parity(rows: int, score_func: str) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    if not fused_moe.supports_fused_router_topk(device, 16, 5120, 384, 6):
        pytest.skip("SM120 required for fused router top-k")

    gen = torch.Generator(device=device).manual_seed(1234 + rows)
    h, e, k = 5120, 384, 6
    x = (torch.randn((rows, h), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((e, h), device=device, generator=gen) * 0.05).bfloat16()
    cb = torch.randn((e,), device=device, generator=gen, dtype=torch.float32) * 0.1

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        h,
        e,
        k,
        max_rows=16,
        score_func=score_func,
        renormalize=True,
        has_correction_bias=True,
        bias_dtype=torch.float32,
        use_pdl=True,
    )
    load_programs(runner)

    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(16, e, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(e),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((rows, e), dtype=torch.float32, device=device)
    tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    rw = torch.empty((rows, k), dtype=torch.float32, device=device)

    runner(
        x,
        w,
        partials,
        counter,
        tl,
        ids,
        rw,
        router_logits=logits,
        correction_bias=cb,
        routed_scaling_factor=2.5,
    )
    torch.cuda.synchronize()

    ref_logits = _reference_linear_fp32(x, w)
    ref_tl, ref_ids, ref_rw = _run_reference_route(
        ref_logits,
        k,
        score_func=score_func,
        renormalize=True,
        correction_bias=cb,
        routed_scaling_factor=2.5,
    )

    assert torch.all(counter == 0), f"arrive_counter leaked: {counter}"
    assert (logits - ref_logits).abs().max().item() < 1e-4
    assert torch.equal(ids, ref_ids), f"ID mismatch:\n{ids}\nvs\n{ref_ids}"
    assert (tl - ref_tl).abs().max().item() < 1e-4
    assert (rw - ref_rw).abs().max().item() < 1e-5


@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("experts,split_k", [(384, None), (250, 1)])
def test_fused_router_topk_image_bias_and_valid_tokens(
    bias_dtype: torch.dtype, experts: int, split_k: int | None
) -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    h, rows, k = 1024, 6, 4
    if not fused_moe.supports_fused_router_topk(device, 8, h, experts, k):
        pytest.skip("SM120 required for fused router top-k")

    gen = torch.Generator(device=device).manual_seed(42)
    x = (torch.randn((rows, h), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((experts, h), device=device, generator=gen) * 0.05).bfloat16()
    cb = (torch.randn((experts,), device=device, generator=gen) * 0.2).to(bias_dtype)
    ib = (torch.randn((experts,), device=device, generator=gen) * 0.2).to(bias_dtype)
    imask = torch.tensor(
        [False, True, False, True, True, False], dtype=torch.bool, device=device
    )
    n_valid = torch.tensor([4], dtype=torch.int32, device=device)

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        h,
        experts,
        k,
        max_rows=8,
        split_k=split_k,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=True,
        has_valid_tokens=True,
        bias_dtype=bias_dtype,
        use_pdl=True,
    )
    load_programs(runner)

    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(8, experts, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(experts),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((rows, experts), dtype=torch.float32, device=device)
    tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    rw = torch.empty((rows, k), dtype=torch.float32, device=device)

    runner(
        x,
        w,
        partials,
        counter,
        tl,
        ids,
        rw,
        router_logits=logits,
        correction_bias=cb,
        image_correction_bias=ib,
        image_mask=imask,
        num_valid_tokens=n_valid,
        routed_scaling_factor=1.5,
    )
    torch.cuda.synchronize()

    ref_logits = _reference_linear_fp32(x, w)
    ref_tl, ref_ids, ref_rw = _run_reference_route(
        ref_logits,
        k,
        score_func="sigmoid",
        renormalize=True,
        correction_bias=cb.float(),
        image_correction_bias=ib.float(),
        image_mask=imask,
        num_valid_tokens=n_valid,
        routed_scaling_factor=1.5,
    )
    assert torch.all(counter == 0)
    assert torch.equal(ids, ref_ids)
    assert (rw - ref_rw).abs().max().item() < 1e-5
    assert torch.all(ids[4:] == -1)
    assert torch.all(rw[4:] == 0.0)


def test_fused_router_topk_ties_and_nan_handling() -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    h, e, k, rows = 256, 64, 6, 3
    if not fused_moe.supports_fused_router_topk(device, 8, h, e, k):
        pytest.skip("SM120 required for fused router top-k")

    x = torch.ones((rows, h), dtype=torch.bfloat16, device=device) * 0.1
    x[2].fill_(float("nan"))
    # Duplicate weight rows force exact ties -> descending expert ID tie-break.
    w = torch.zeros((e, h), dtype=torch.bfloat16, device=device)
    w[0:16].fill_(0.05)
    w[16:32].fill_(0.05)
    w[32:48].fill_(-0.02)
    w[48:64].fill_(0.05)

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        h,
        e,
        k,
        max_rows=8,
        split_k=1,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=False,
        use_pdl=True,
    )
    load_programs(runner)

    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(8, e, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(e),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((rows, e), dtype=torch.float32, device=device)
    tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    rw = torch.empty((rows, k), dtype=torch.float32, device=device)

    runner(x, w, partials, counter, tl, ids, rw, router_logits=logits)
    torch.cuda.synchronize()

    ref_logits = _reference_linear_fp32(x, w)
    _, ref_ids, ref_rw = _run_reference_route(
        ref_logits, k, score_func="sigmoid", renormalize=True
    )
    assert torch.all(counter == 0)
    assert torch.equal(ids, ref_ids)
    # Row 0 & 1 highest tied experts are 63, 62, 61, 60, 59, 58.
    assert ids[0].tolist() == [63, 62, 61, 60, 59, 58]
    # Row 2 all NaN -> -1 ids and 0 weights.
    assert torch.all(ids[2] == -1)
    assert torch.all(rw[2] == 0.0)
    assert (rw[:2] - ref_rw[:2]).abs().max().item() < 1e-5


def test_fused_router_topk_cuda_graph_100x_replay() -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    h, e, k, rows = 5120, 384, 6, 8
    if not fused_moe.supports_fused_router_topk(device, 8, h, e, k):
        pytest.skip("SM120 required for fused router top-k")

    gen = torch.Generator(device=device).manual_seed(99)
    x = (torch.randn((rows, h), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((e, h), device=device, generator=gen) * 0.05).bfloat16()
    cb = torch.randn((e,), device=device, generator=gen, dtype=torch.float32) * 0.1

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        h,
        e,
        k,
        max_rows=8,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        bias_dtype=torch.float32,
        use_pdl=True,
    )
    load_programs(runner)

    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(8, e, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(e),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((rows, e), dtype=torch.float32, device=device)
    tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    rw = torch.empty((rows, k), dtype=torch.float32, device=device)

    # Warmup outside graph.
    runner(
        x,
        w,
        partials,
        counter,
        tl,
        ids,
        rw,
        router_logits=logits,
        correction_bias=cb,
        routed_scaling_factor=2.5,
    )
    torch.cuda.synchronize()
    expected_ids = ids.clone()
    expected_rw = rw.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner(
            x,
            w,
            partials,
            counter,
            tl,
            ids,
            rw,
            router_logits=logits,
            correction_bias=cb,
            routed_scaling_factor=2.5,
        )

    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    for _ in range(100):
        ids.fill_(-1)
        rw.zero_()
        graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before
    assert torch.all(counter == 0)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(rw, expected_rw)


def test_fused_router_topk_sass_prefetch_before_acqbulk_and_zero_spill() -> None:
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    if not fused_moe.supports_fused_router_topk(device, 16, 5120, 384, 6):
        pytest.skip("SM120 required for fused router top-k")

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        5120,
        384,
        6,
        max_rows=16,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        bias_dtype=torch.float32,
        use_pdl=True,
    )
    load_programs(runner)
    pks = program_keys(runner)
    assert len(pks) == 1

    cache_dir = (
        str(_b12x_compiler._disk_cache_root())
        if hasattr(_b12x_compiler, "_disk_cache_root")
        else os.path.expanduser("~/.cache/b12x")
    )
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    inspected = 0
    for pk in pks:
        for obj_path in glob.glob(
            os.path.join(cache_dir, "**", f"*{pk.key}*.o"), recursive=True
        ):
            data = Path(obj_path).read_bytes()
            pos = data.find(b"\x50\xed\x55\xba")
            if pos < 0:
                continue
            _, _, header_sz, fat_sz = struct.unpack_from("<IHHQ", data, pos)
            fatbin = data[pos : pos + header_sz + fat_sz]
            err, mod = cu.cuModuleLoadData(fatbin)
            assert err == cu.CUresult.CUDA_SUCCESS
            try:
                for nm in sorted(
                    set(re.findall(rb"[A-Za-z_][A-Za-z0-9_$]{6,200}", data))
                ):
                    e2, fn = cu.cuModuleGetFunction(mod, nm)
                    if e2 == cu.CUresult.CUDA_SUCCESS:
                        _, lmem = cu.cuFuncGetAttribute(
                            cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                            fn,
                        )
                        assert lmem == 0, f"Unexpected local memory spill: {lmem} bytes"
                        inspected += 1
            finally:
                cu.cuModuleUnload(mod)

            if Path(cuobjdump).exists():
                with tempfile.NamedTemporaryFile(suffix=".fatbin") as fb_file:
                    fb_file.write(fatbin)
                    fb_file.flush()
                    sass_out = subprocess.check_output(
                        [cuobjdump, "--dump-sass", fb_file.name], text=True
                    )
                ldg_before_acq = 0
                saw_acqbulk = False
                for line in sass_out.splitlines():
                    if "ACQBULK" in line:
                        saw_acqbulk = True
                        break
                    if "LDG.E.NA" in line:
                        ldg_before_acq += 1
                assert saw_acqbulk, "Expected ACQBULK (griddepcontrol.wait) in SASS"
                assert ldg_before_acq >= 8, (
                    f"Expected >=8 prefetched weight LDGs before ACQBULK, got {ldg_before_acq}"
                )
                assert "MEMBAR" in sass_out, (
                    "Expected GPU-scope memory fence (MEMBAR) in SASS for cross-CTA arrival barriers"
                )
    assert inspected >= 1, (
        "Expected at least one compiled kernel function in disk cache"
    )


def test_fused_router_topk_run_validates_optional_tensors_dtypes_and_alignment() -> (
    None
):
    """FusedRouterTopK.run() rejects omitted compiled-in tensors, bad dtypes, and misaligned pointers."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    if not fused_moe.supports_fused_router_topk(device, 4, 5120, 384, 6):
        pytest.skip("SM120 required for fused router top-k")

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        5120,
        384,
        6,
        max_rows=4,
        score_func="softmax",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=True,
        has_valid_tokens=True,
        bias_dtype=torch.float32,
        use_pdl=False,
    )
    rows = 4
    x = torch.randn((rows, 5120), dtype=torch.bfloat16, device=device)
    w = torch.randn((384, 5120), dtype=torch.bfloat16, device=device)
    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(rows, 384, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(384),
        dtype=torch.int32,
        device=device,
    )
    rl = torch.empty((rows, 384), dtype=torch.float32, device=device)
    tl = torch.empty((rows, 6), dtype=torch.float32, device=device)
    ti = torch.empty((rows, 6), dtype=torch.int32, device=device)
    tw = torch.empty((rows, 6), dtype=torch.float32, device=device)
    cb = torch.zeros((384,), dtype=torch.float32, device=device)
    ib = torch.zeros((384,), dtype=torch.float32, device=device)
    im = torch.zeros((rows,), dtype=torch.uint8, device=device)
    vt = torch.tensor([rows], dtype=torch.int32, device=device)

    common = dict(
        router_logits=rl,
        correction_bias=cb,
        image_correction_bias=ib,
        image_mask=im,
        num_valid_tokens=vt,
    )
    for missing in (
        "correction_bias",
        "image_correction_bias",
        "image_mask",
        "num_valid_tokens",
    ):
        kw = dict(common)
        kw[missing] = None
        with pytest.raises(ValueError, match=missing):
            runner(x, w, partials, counter, tl, ti, tw, **kw)

    # Wrong bias dtype
    with pytest.raises(ValueError, match="correction_bias"):
        runner(
            x,
            w,
            partials,
            counter,
            tl,
            ti,
            tw,
            **{**common, "correction_bias": cb.bfloat16()},
        )

    # Unaligned x (not 16-byte aligned)
    x_buf = torch.empty((rows * 5120 + 1,), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="16-byte alignment"):
        runner(x_buf[1:].view(rows, 5120), w, partials, counter, tl, ti, tw, **common)

    # 4B-aligned but non-16B-aligned router_logits must be rejected when vec4_e is active (E=384)
    rl_buf = torch.empty((rows * 384 + 1,), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="16-byte alignment"):
        runner(
            x,
            w,
            partials,
            counter,
            tl,
            ti,
            tw,
            **{**common, "router_logits": rl_buf[1:].view(rows, 384)},
        )

    # Valid run with all-0 valid_tokens (all rows invalid/empty -> softmax guard yields no NaN)
    vt_zero = torch.tensor([0], dtype=torch.int32, device=device)
    runner(
        x, w, partials, counter, tl, ti, tw, **{**common, "num_valid_tokens": vt_zero}
    )
    torch.cuda.synchronize(device)
    assert not torch.isnan(tw).any()

    # split_k=1 never accesses partials_gmem, so an empty 16B-aligned partials tensor is accepted.
    runner_sk1 = fused_moe.compile_fused_router_topk(
        device.index,
        5120,
        384,
        6,
        max_rows=4,
        split_k=1,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=False,
        has_image_bias=False,
        has_valid_tokens=False,
        use_pdl=False,
    )
    empty_partials = torch.empty((0,), dtype=torch.float32, device=device)
    runner_sk1(x, w, empty_partials, counter, tl, ti, tw, router_logits=rl)
    torch.cuda.synchronize(device)
    assert torch.isfinite(rl).all() and torch.isfinite(tw).all()


@pytest.mark.parametrize("score_func", ["sigmoid", "sqrtsoftplus", "softmax"])
def test_fused_router_topk_e192_4b_bias_align_and_exact_score_parity(
    score_func: str,
) -> None:
    """E=192 (experts_per_lane=6 -> vec4_e=False) allows 4B-aligned FP32 bias and matches route_topk."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    if not fused_moe.supports_fused_router_topk(device, 8, 5120, 192, 6):
        pytest.skip("SM120 required for fused router top-k")

    rows, h, e, k = 8, 5120, 192, 6
    gen = torch.Generator(device=device).manual_seed(3463)
    x = (torch.randn((rows, h), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((e, h), device=device, generator=gen) * 0.05).bfloat16()
    # Force 4B-aligned (non-16B-aligned) FP32 correction_bias slice for E=192 (vec4_e=False).
    cb_raw = (
        torch.randn((e + 1,), device=device, generator=gen, dtype=torch.float32) * 0.1
    )
    cb_4b = cb_raw[1:]
    assert cb_4b.data_ptr() % 4 == 0 and cb_4b.data_ptr() % 16 != 0

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        h,
        e,
        k,
        max_rows=8,
        score_func=score_func,
        renormalize=True,
        has_correction_bias=True,
        bias_dtype=torch.float32,
        use_pdl=True,
    )
    load_programs(runner)

    partials = torch.empty(
        fused_moe.fused_router_topk_partials_shape(8, e, runner.split_k),
        dtype=torch.float32,
        device=device,
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(e),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((rows, e), dtype=torch.float32, device=device)
    tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    rw = torch.empty((rows, k), dtype=torch.float32, device=device)

    runner(
        x,
        w,
        partials,
        counter,
        tl,
        ids,
        rw,
        router_logits=logits,
        correction_bias=cb_4b,
        routed_scaling_factor=1.5,
    )
    torch.cuda.synchronize(device)

    # Compare Top-K computed from the exact same router_logits produced by the kernel.
    ref_tl, ref_ids, ref_rw = _run_reference_route(
        logits,
        k,
        score_func=score_func,
        renormalize=True,
        correction_bias=cb_4b,
        routed_scaling_factor=1.5,
    )
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(tl, ref_tl, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rw, ref_rw, atol=1e-6, rtol=1e-6)
