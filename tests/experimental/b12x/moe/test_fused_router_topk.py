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
    imask = torch.tensor([False, True, False, True, True, False], dtype=torch.bool, device=device)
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
    assert inspected >= 1, "Expected at least one compiled kernel function in disk cache"


class _HostCudaTensor(torch.Tensor):
    """Host-only torch.Tensor subclass reporting CUDA device and aligned pointer."""

    _fake_device = torch.device("cuda", 0)
    _fake_ptr = 256

    @staticmethod
    def __new__(cls, data: torch.Tensor, *, device=None, ptr: int | None = None):
        obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
        if device is not None:
            obj._fake_device = torch.device(device)
        if ptr is not None:
            obj._fake_ptr = int(ptr)
        return obj

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        return self._fake_device

    def data_ptr(self) -> int:
        return self._fake_ptr


def test_fused_router_topk_host_validation_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host-only tests for fail-closed missing kwargs and tensor contract validation."""
    from contextlib import nullcontext
    from b12x.moe import _fused_router_topk as frt

    launch_calls: list[tuple] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(frt, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(frt, "cuda_stream_from_int_or_current", lambda _s: None)
    monkeypatch.setattr(frt, "b12x_compile", lambda *_a, **_k: object())
    monkeypatch.setattr(frt, "attach_programs", lambda fn, *_p: fn)
    monkeypatch.setattr(
        frt, "run_compiled", lambda raw, args: launch_calls.append((raw, args))
    )
    monkeypatch.setattr(frt, "get_active_sm_count", lambda _ord: 188)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)

    h, e, k, rows = 256, 64, 6, 4

    def _cuda_stub(shape, dtype, *, ptr=256, contiguous=True, device="cuda:0"):
        if contiguous:
            base = torch.zeros(shape, dtype=dtype)
        else:
            # Build a non-contiguous view with the exact target shape.
            wide = (shape[0], shape[1] * 2) if len(shape) == 2 else (shape[0] * 2,)
            base = torch.zeros(wide, dtype=dtype)[..., ::2]
            assert tuple(base.shape) == shape and not base.is_contiguous()
        return _HostCudaTensor(base, device=device, ptr=ptr)

    def _valid_args(split_k: int):
        return dict(
            x=_cuda_stub((rows, h), torch.bfloat16),
            weight=_cuda_stub((e, h), torch.bfloat16),
            partials=_cuda_stub(
                frt.fused_router_topk_partials_shape(8, e, split_k), torch.float32
            ),
            arrive_counter=_cuda_stub(
                frt.fused_router_topk_counter_shape(e), torch.int32
            ),
            topk_logits=_cuda_stub((rows, k), torch.float32),
            topk_ids=_cuda_stub((rows, k), torch.int32),
            topk_weights=_cuda_stub((rows, k), torch.float32),
            router_logits=_cuda_stub((rows, e), torch.float32),
            correction_bias=_cuda_stub((e,), torch.float32),
            image_correction_bias=_cuda_stub((e,), torch.float32),
            image_mask=_cuda_stub((rows,), torch.bool),
            num_valid_tokens=_cuda_stub((1,), torch.int32),
        )

    runner = frt.compile_fused_router_topk.__wrapped__(
        0,
        h,
        e,
        k,
        max_rows=8,
        split_k=1,
        has_correction_bias=True,
        has_image_bias=True,
        has_valid_tokens=True,
        bias_dtype=torch.float32,
        use_pdl=True,
    )

    # Valid call reaches run_compiled cleanly.
    runner(**_valid_args(1))
    assert len(launch_calls) == 1

    # Omitting ANY compile-time enabled tensor must raise ValueError (never silently alias).
    for kw in (
        "router_logits",
        "correction_bias",
        "image_correction_bias",
        "image_mask",
        "num_valid_tokens",
    ):
        bad = _valid_args(1)
        bad[kw] = None
        with pytest.raises(ValueError, match=kw):
            runner(**bad)

    # Non-CUDA tensor rejected.
    bad_cpu = _valid_args(1)
    bad_cpu["x"] = torch.zeros((rows, h), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        runner(**bad_cpu)

    # Wrong device ordinal rejected.
    bad_dev = _valid_args(1)
    bad_dev["x"] = _cuda_stub((rows, h), torch.bfloat16, device="cuda:1")
    with pytest.raises(ValueError, match="cuda:0"):
        runner(**bad_dev)

    # Wrong dtype rejected.
    for name, bad_dt in (
        ("x", torch.float32),
        ("weight", torch.float16),
        ("partials", torch.float16),
        ("arrive_counter", torch.int64),
        ("router_logits", torch.bfloat16),
        ("topk_ids", torch.int64),
        ("correction_bias", torch.bfloat16),
        ("image_mask", torch.int32),
        ("num_valid_tokens", torch.int64),
    ):
        bad = _valid_args(1)
        bad[name] = _cuda_stub(tuple(bad[name].shape), bad_dt)
        with pytest.raises(ValueError, match=name):
            runner(**bad)

    # Wrong shape rejected.
    for name, bad_shape in (
        ("x", (rows, h + 64)),
        ("weight", (e + 16, h)),
        ("router_logits", (rows, e + 16)),
        ("topk_ids", (rows, k + 1)),
        ("correction_bias", (e + 1,)),
        ("image_mask", (rows + 1,)),
    ):
        bad = _valid_args(1)
        bad[name] = _cuda_stub(bad_shape, bad[name].dtype)
        with pytest.raises(ValueError, match=name):
            runner(**bad)

    # Non-contiguous and misaligned tensors rejected.
    bad_nc = _valid_args(1)
    bad_nc["x"] = _cuda_stub((rows, h), torch.bfloat16, contiguous=False)
    with pytest.raises(ValueError, match="contiguous"):
        runner(**bad_nc)

    bad_align = _valid_args(1)
    bad_align["weight"] = _cuda_stub((e, h), torch.bfloat16, ptr=258)
    with pytest.raises(ValueError, match="16-byte aligned"):
        runner(**bad_align)

    # Undersized partials / arrive_counter / empty num_valid_tokens rejected.
    bad_p = _valid_args(1)
    bad_p["partials"] = _cuda_stub((1,), torch.float32)
    with pytest.raises(ValueError, match="partials"):
        runner(**bad_p)

    bad_c = _valid_args(1)
    bad_c["arrive_counter"] = _cuda_stub((1,), torch.int32)
    with pytest.raises(ValueError, match="arrive_counter"):
        runner(**bad_c)

    bad_vt = _valid_args(1)
    bad_vt["num_valid_tokens"] = _cuda_stub((0,), torch.int32)
    with pytest.raises(ValueError, match="num_valid_tokens"):
        runner(**bad_vt)

    assert len(launch_calls) == 1


def test_fused_router_topk_cache_context_key_and_reserve_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host-only test for Green Context SM-count cache isolation, PDL toggle, and reserve_sms."""
    from contextlib import nullcontext
    from b12x.moe import _fused_router_topk as frt

    assert frt.fused_router_topk_split_k(5120, 384, 188) == 5
    assert frt.fused_router_topk_split_k(5120, 384, 188, reserve_sms=100) == 2
    assert frt.fused_router_topk_split_k(5120, 384, 48) == 1
    with pytest.raises(ValueError, match="reserve_sms"):
        frt.fused_router_topk_split_k(5120, 384, 48, reserve_sms=-1)
    with pytest.raises(ValueError, match="reserve_sms"):
        frt.fused_router_topk_split_k(5120, 384, 48, reserve_sms=48)
    with pytest.raises(ValueError, match="reserve_sms"):
        frt.fused_router_topk_split_k(5120, 384, 48, reserve_sms=True)  # type: ignore[arg-type]

    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(frt, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(frt, "attach_programs", lambda fn, *_p: fn)
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)

    specs: list[object] = []
    monkeypatch.setattr(
        frt,
        "b12x_compile",
        lambda *_a, **kw: (specs.append(kw["compile_spec"]) or object()),
    )

    frt.compile_fused_router_topk.cache_clear()
    try:
        sm_state = {"sms": 188}
        monkeypatch.setattr(frt, "get_active_sm_count", lambda _ord: sm_state["sms"])

        r_188 = frt.compile_fused_router_topk(0, 5120, 384, 6, max_rows=16)
        assert r_188.split_k == 5
        assert r_188.use_pdl is True

        # Simulating a smaller Green Context SM partition must NOT serve stale 188-SM runner.
        sm_state["sms"] = 64
        r_64 = frt.compile_fused_router_topk(0, 5120, 384, 6, max_rows=16)
        assert r_64 is not r_188
        assert r_64.split_k == 2

        # Toggling B12X_SM120_CONSUMER_PDL=0 must produce a distinct non-PDL runner.
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
        r_64_nopdl = frt.compile_fused_router_topk(0, 5120, 384, 6, max_rows=16)
        assert r_64_nopdl is not r_64
        assert r_64_nopdl.use_pdl is False
        assert specs[-1].hash_key != specs[-2].hash_key
    finally:
        frt.compile_fused_router_topk.cache_clear()
