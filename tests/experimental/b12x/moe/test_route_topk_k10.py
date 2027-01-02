"""CPU contract, GPU parity/CUDA-graph, and cubin spill tests for CuTeDSL top_k=10 route_topk."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared import routing


def _make_aligned_cpu_tensor(shape: tuple[int, ...], dtype: torch.dtype):
    return torch.zeros(shape, dtype=dtype)


@pytest.mark.parametrize("num_experts", [128, 256, 384, 512, 896])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_can_use_cute_route_topk_k10_positive(num_experts: int, dtype: torch.dtype):
    min_m = 1024 if num_experts == 128 else 256
    logits = _make_aligned_cpu_tensor((min_m, num_experts), dtype)
    bias = _make_aligned_cpu_tensor((num_experts,), torch.float32)
    img_bias = _make_aligned_cpu_tensor((num_experts,), torch.float32)
    img_mask = torch.zeros((min_m,), dtype=torch.bool)
    assert routing._can_use_cute_route_topk_k10(
        logits,
        num_tokens=min_m,
        num_experts=num_experts,
        top_k=10,
        correction_bias=bias,
        image_correction_bias=img_bias,
        image_mask=img_mask,
    )
    assert not routing._can_use_cute_route_topk(
        logits,
        num_tokens=min_m,
        num_experts=num_experts,
        top_k=10,
        correction_bias=bias,
        image_correction_bias=img_bias,
        image_mask=img_mask,
    )
    assert not routing._can_use_cute_route_topk_k16(
        logits,
        num_tokens=min_m,
        num_experts=num_experts,
        top_k=10,
        correction_bias=bias,
        image_correction_bias=img_bias,
        image_mask=img_mask,
    )


@pytest.mark.parametrize(
    "num_tokens,num_experts,top_k,dtype",
    [
        (255, 256, 10, torch.float32),
        (1, 128, 10, torch.float32),
        (256, 128, 10, torch.float32),
        (512, 128, 10, torch.float32),
        (1023, 128, 10, torch.float32),
        (256, 64, 10, torch.float32),
        (256, 160, 10, torch.float32),
        (256, 288, 10, torch.float32),
        (256, 640, 10, torch.float32),
        (256, 1024, 10, torch.float32),
        (256, 384, 6, torch.float32),
        (256, 256, 8, torch.float32),
        (256, 384, 8, torch.float32),
        (256, 256, 9, torch.float32),
        (256, 256, 12, torch.float32),
        (256, 256, 16, torch.float32),
        (256, 256, 10, torch.float16),
    ],
)
def test_can_use_cute_route_topk_k10_negative(
    num_tokens: int, num_experts: int, top_k: int, dtype: torch.dtype
):
    logits = _make_aligned_cpu_tensor((num_tokens, num_experts), dtype)
    assert not routing._can_use_cute_route_topk_k10(
        logits,
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        correction_bias=None,
        image_correction_bias=None,
        image_mask=None,
    )


def test_warp_route_topk_multi_kernel_geometry_and_validation():
    k10_128 = routing._WarpRouteTopKMultiKernel(
        num_experts=128,
        top_k=10,
        is_bf16=False,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=False,
        has_image_bias=False,
        has_valid_tokens=False,
    )
    assert (k10_128.chunks, k10_128.n_local, k10_128.topk_reduce_stages) == (1, 4, 4)

    k10_256 = routing._WarpRouteTopKMultiKernel(
        num_experts=256,
        top_k=10,
        is_bf16=True,
        score_func="softmax",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=True,
    )
    assert (k10_256.chunks, k10_256.n_local, k10_256.topk_reduce_stages) == (2, 8, 4)

    k16 = routing._WarpRouteTopKK16Kernel(
        num_experts=896,
        is_bf16=False,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=False,
        has_image_bias=False,
        has_valid_tokens=False,
    )
    assert (k16.top_k, k16.chunks, k16.n_local, k16.topk_reduce_stages) == (
        16,
        7,
        28,
        4,
    )

    with pytest.raises(ValueError, match="unsupported top_k"):
        routing._WarpRouteTopKMultiKernel(
            num_experts=256,
            top_k=8,
            is_bf16=False,
            score_func="softmax",
            renormalize=True,
            has_correction_bias=False,
            has_image_bias=False,
            has_valid_tokens=False,
        )
    with pytest.raises(ValueError, match="unsupported num_experts"):
        routing._WarpRouteTopKMultiKernel(
            num_experts=128,
            top_k=16,
            is_bf16=False,
            score_func="softmax",
            renormalize=True,
            has_correction_bias=False,
            has_image_bias=False,
            has_valid_tokens=False,
        )


def test_can_use_cute_route_topk_k10_alignment_guards():
    full = torch.zeros((256, 258), dtype=torch.float32)
    unaligned_stride = full[:, :256]
    assert not routing._can_use_cute_route_topk_k10(
        unaligned_stride,
        num_tokens=256,
        num_experts=256,
        top_k=10,
        correction_bias=None,
        image_correction_bias=None,
        image_mask=None,
    )
    logits = torch.zeros((1024, 128), dtype=torch.float32)
    strided_bias = torch.zeros((256,), dtype=torch.float32)[::2]
    assert not routing._can_use_cute_route_topk_k10(
        logits,
        num_tokens=1024,
        num_experts=128,
        top_k=10,
        correction_bias=strided_bias,
        image_correction_bias=None,
        image_mask=None,
    )


@pytest.mark.parametrize("num_experts", [128, 256, 384, 512, 896])
def test_warmup_dispatches_k10_without_hist(monkeypatch, num_experts: int):
    compiled_calls = []

    def _fake_compile_k10(ordinal, **kw):
        compiled_calls.append((ordinal, kw))
        return ("compiled_k10", kw["num_experts"])

    def _forbid_hist(*args, **kwargs):
        raise AssertionError("k10 warmup must not compile top_k=6 histogram kernel")

    class _FakeTriton:
        def __init__(self):
            self.calls = []

        def warmup(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return "triton_launcher"

    fake_triton = _FakeTriton()
    dispatch = routing._RouteTopKKernelDispatch(fake_triton)
    monkeypatch.setattr(routing, "_compile_cute_route_topk_k10", _fake_compile_k10)
    monkeypatch.setattr(routing, "_compile_cute_route_topk_hist", _forbid_hist)
    monkeypatch.setattr(routing.torch.cuda, "current_device", lambda: 0)

    dummy_args = [None] * 17
    dummy_args[0] = torch.bfloat16
    dummy_args[7] = num_experts
    dummy_args[11] = 1
    dummy_args[12] = 0
    dummy_args[15] = num_experts

    min_m = 1024 if num_experts == 128 else 256
    launcher = dispatch.warmup(
        *dummy_args,
        grid=(min_m, 1, 1),
        TOP_K=10,
        SCORE_FUNC="sigmoid",
        RENORMALIZE=True,
        HAS_CORRECTION_BIAS=True,
        HAS_IMAGE_BIAS=False,
        HAS_VALID_TOKENS=True,
    )
    assert isinstance(launcher, routing._CuteRouteTopKLauncher)
    assert launcher.compiled_hist is None
    assert launcher.num_experts == num_experts
    assert launcher.top_k == 10
    assert launcher.device_index == 0
    assert launcher.score_func == "sigmoid"
    assert launcher.renormalize is True
    assert launcher.has_correction_bias is True
    assert launcher.has_image_bias is False
    assert launcher.has_valid_tokens is True
    assert launcher.is_bf16 is True
    assert len(compiled_calls) == 1
    assert compiled_calls[0][1]["num_experts"] == num_experts
    assert not fake_triton.calls

    # Below per-E min_tokens (256/512 for E=128, 128 for E>=256) and top_k=8 fall back to Triton warmup.
    fallback_cases = (
        ((256, 10), (512, 10), (1024, 8))
        if num_experts == 128
        else ((128, 10), (256, 8))
    )
    for grid_m, tk in fallback_cases:
        fallback = dispatch.warmup(
            *dummy_args,
            grid=(grid_m, 1, 1),
            TOP_K=tk,
            SCORE_FUNC="sigmoid",
            RENORMALIZE=True,
            HAS_CORRECTION_BIAS=True,
            HAS_IMAGE_BIAS=False,
            HAS_VALID_TOKENS=True,
        )
        assert fallback == "triton_launcher"
    assert len(fake_triton.calls) == len(fallback_cases)


def test_cute_route_topk_k10_scopes_stream_and_rejects_mismatched_ordinal(monkeypatch):
    from contextlib import contextmanager

    active_device = [0]
    events: list[tuple[str, object]] = []

    @contextmanager
    def _fake_cuda_device(ordinal):
        prev = active_device[0]
        active_device[0] = int(ordinal)
        events.append(("enter", int(ordinal)))
        try:
            yield
        finally:
            active_device[0] = prev
            events.append(("exit", int(ordinal)))

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, ordinal):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = torch.device(f"cuda:{ordinal}")
            self.is_cuda = True

        def stride(self, dim):
            if dim in (-1, self.ndim - 1):
                return 1
            return self.shape[-1]

        def data_ptr(self):
            return 0x1000

    monkeypatch.setattr(routing.torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(routing, "get_sm_version", lambda _dev: 121)
    monkeypatch.setattr(
        routing,
        "_cute_route_runtime_args",
        lambda *a, **k: (events.append(("args", active_device[0])), ("args",))[1],
    )
    monkeypatch.setattr(
        routing,
        "run_compiled",
        lambda compiled, args: events.append(("run", compiled, active_device[0])),
    )
    monkeypatch.setattr(
        routing,
        "_compile_cute_route_topk_k10",
        lambda ordinal, **kw: f"compiled_k10_dev{ordinal}",
    )
    monkeypatch.setattr(routing, "_can_use_cute_route_topk_k10", lambda *a, **k: True)

    logits = _FakeCudaTensor((256, 256), torch.float32, 1)
    out_l = _FakeCudaTensor((256, 10), torch.float32, 1)
    out_i = _FakeCudaTensor((256, 10), torch.int32, 1)
    out_w = _FakeCudaTensor((256, 10), torch.float32, 1)

    launcher_dev1 = routing._CuteRouteTopKLauncher(
        "prepared_dev1", is_bf16=False, num_experts=256, top_k=10, device_index=1
    )
    routing.route_topk(
        logits, out_l, out_i, out_w, renormalize=True, _launcher=launcher_dev1
    )
    assert events == [
        ("enter", 1),
        ("args", 1),
        ("run", "prepared_dev1", 1),
        ("exit", 1),
    ]
    assert active_device[0] == 0

    events.clear()
    launcher_dev0 = routing._CuteRouteTopKLauncher(
        "prepared_dev0", is_bf16=False, num_experts=256, top_k=10, device_index=0
    )
    routing.route_topk(
        logits, out_l, out_i, out_w, renormalize=True, _launcher=launcher_dev0
    )
    assert events == [
        ("enter", 1),
        ("args", 1),
        ("run", "compiled_k10_dev1", 1),
        ("exit", 1),
    ]
    assert active_device[0] == 0


def test_cute_route_topk_k10_frozen_cold_miss_raises(monkeypatch):
    """Cold eager k10 cache miss under kernel_resolution_guard must raise
    KernelResolutionFrozenError rather than falling through to Triton."""
    from b12x._lib.runtime_control import KernelResolutionFrozenError

    class _FakeCudaTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = torch.device("cuda:0")
            self.is_cuda = True

        def stride(self, dim):
            if dim in (-1, self.ndim - 1):
                return 1
            return self.shape[-1]

        def data_ptr(self):
            return 0x1000

    triton_called = []

    class _ForbidTriton:
        def __getitem__(self, _grid):
            def _launch(*_a, **_k):
                triton_called.append(True)

            return _launch

    monkeypatch.setattr(routing, "_CUTE_ROUTE_K10_CACHE", {})
    monkeypatch.setattr(routing, "get_sm_version", lambda _dev: 121)
    monkeypatch.setattr(routing, "_can_use_cute_route_topk_k10", lambda *a, **k: True)
    monkeypatch.setattr(routing, "_route_topk_kernel", _ForbidTriton())

    logits = _FakeCudaTensor((256, 256), torch.float32)
    out_l = _FakeCudaTensor((256, 10), torch.float32)
    out_i = _FakeCudaTensor((256, 10), torch.int32)
    out_w = _FakeCudaTensor((256, 10), torch.float32)

    with kernel_resolution_guard("test frozen k10"):
        with pytest.raises(KernelResolutionFrozenError):
            routing.route_topk(logits, out_l, out_i, out_w, renormalize=True)
    assert not triton_called


@pytest.mark.parametrize(
    "mismatch_field",
    [
        "top_k",
        "score_func",
        "renormalize",
        "has_correction_bias",
        "has_image_bias",
        "has_valid_tokens",
    ],
)
def test_cute_route_topk_k10_launcher_rejects_mismatched_variant_flags(
    monkeypatch, mismatch_field: str
):
    from contextlib import contextmanager

    @contextmanager
    def _fake_cuda_device(_ordinal):
        yield

    class _FakeCudaTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = torch.device("cuda:0")
            self.is_cuda = True

        def stride(self, dim):
            if dim in (-1, self.ndim - 1):
                return 1
            return self.shape[-1]

        def data_ptr(self):
            return 0x1000

    dispatched: list[str] = []
    monkeypatch.setattr(routing.torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(routing, "get_sm_version", lambda _dev: 121)
    monkeypatch.setattr(routing, "_cute_route_runtime_args", lambda *a, **k: ("args",))
    monkeypatch.setattr(
        routing, "run_compiled", lambda compiled, _args: dispatched.append(compiled)
    )
    monkeypatch.setattr(
        routing, "_compile_cute_route_topk_k10", lambda *_a, **_k: "fallback_compiled"
    )
    monkeypatch.setattr(routing, "_can_use_cute_route_topk_k10", lambda *a, **k: True)

    logits = _FakeCudaTensor((256, 256), torch.float32)
    out_l = _FakeCudaTensor((256, 10), torch.float32)
    out_i = _FakeCudaTensor((256, 10), torch.int32)
    out_w = _FakeCudaTensor((256, 10), torch.float32)
    corr = _FakeCudaTensor((256,), torch.float32)
    img_bias = _FakeCudaTensor((256,), torch.float32)
    img_mask = _FakeCudaTensor((256,), torch.bool)
    valid = _FakeCudaTensor((1,), torch.int32)

    launcher = routing._CuteRouteTopKLauncher(
        "mismatched_prepared",
        is_bf16=False,
        num_experts=256,
        top_k=16 if mismatch_field == "top_k" else 10,
        device_index=0,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=True,
    )
    call_kwargs = dict(
        score_func="sigmoid",
        renormalize=True,
        correction_bias=corr,
        image_correction_bias=None,
        image_mask=None,
        num_valid_tokens=valid,
        _launcher=launcher,
    )
    if mismatch_field == "score_func":
        call_kwargs["score_func"] = "softmax"
    elif mismatch_field == "renormalize":
        call_kwargs["renormalize"] = False
    elif mismatch_field == "has_correction_bias":
        call_kwargs["correction_bias"] = None
    elif mismatch_field == "has_image_bias":
        call_kwargs["image_correction_bias"] = img_bias
        call_kwargs["image_mask"] = img_mask
    elif mismatch_field == "has_valid_tokens":
        call_kwargs["num_valid_tokens"] = None

    routing.route_topk(logits, out_l, out_i, out_w, **call_kwargs)
    assert dispatched == ["fallback_compiled"]


def test_out_cta_counts_still_rejects_k10():
    class _FakeCudaTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = torch.device("cuda:0")
            self.is_cuda = True

        def stride(self, dim):
            if dim in (-1, self.ndim - 1):
                return 1
            return self.shape[-1]

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return 0x1000

    logits = _FakeCudaTensor((256, 384), torch.bfloat16)
    out_l = _FakeCudaTensor((256, 10), torch.float32)
    out_i = _FakeCudaTensor((256, 10), torch.int32)
    out_w = _FakeCudaTensor((256, 10), torch.float32)
    cta_counts = _FakeCudaTensor((32, 384), torch.int32)
    with pytest.raises(ValueError, match="out_cta_counts requires"):
        routing.route_topk(
            logits,
            out_l,
            out_i,
            out_w,
            renormalize=True,
            out_cta_counts=cta_counts,
        )


def _triton_route_reference(
    logits: torch.Tensor,
    *,
    score_func: str,
    renormalize: bool,
    correction_bias: torch.Tensor | None,
    image_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    routed_scaling_factor: float,
    monkeypatch,
):
    m = logits.shape[0]
    out_l = torch.empty((m, 10), device=logits.device, dtype=torch.float32)
    out_i = torch.empty((m, 10), device=logits.device, dtype=torch.int32)
    out_w = torch.empty((m, 10), device=logits.device, dtype=torch.float32)
    with monkeypatch.context() as mp:
        mp.setattr(routing, "_can_use_cute_route_topk_k10", lambda *a, **k: False)
        routing.route_topk(
            logits,
            out_l,
            out_i,
            out_w,
            score_func=score_func,
            renormalize=renormalize,
            correction_bias=correction_bias,
            image_correction_bias=image_correction_bias,
            image_mask=image_mask,
            num_valid_tokens=num_valid_tokens,
            routed_scaling_factor=routed_scaling_factor,
        )
    return out_l, out_i, out_w


def _assert_k10_parity(
    logits: torch.Tensor,
    out_l: torch.Tensor,
    out_i: torch.Tensor,
    out_w: torch.Tensor,
    ref_l: torch.Tensor,
    ref_i: torch.Tensor,
    ref_w: torch.Tensor,
    *,
    score_func: str,
    correction_bias: torch.Tensor | None,
    image_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
):
    """Verify exact parity against Triton, permitting 1-ULP ex2.approx near-tie
    swaps in Triton tl.sigmoid / tl.exp when FP32 scores are within 2e-7."""
    if torch.equal(out_i, ref_i):
        torch.testing.assert_close(out_l, ref_l, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(out_w, ref_w, rtol=2e-5, atol=2e-6, equal_nan=True)
        return

    lf = logits.float()
    if score_func == "sigmoid":
        scores = lf.sigmoid()
    elif score_func == "sqrtsoftplus":
        scores = (
            torch.maximum(lf, torch.zeros_like(lf)) + torch.log1p(torch.exp(-lf.abs()))
        ).sqrt()
    elif correction_bias is not None or (
        image_correction_bias is not None and image_mask is not None
    ):
        scores = torch.softmax(lf, dim=-1)
    else:
        scores = lf
    sel = scores
    if correction_bias is not None:
        sel = sel + correction_bias.float()
    if image_correction_bias is not None and image_mask is not None:
        sel = torch.where(
            image_mask.unsqueeze(-1), scores + image_correction_bias.float(), sel
        )
    diff_rows = (out_i != ref_i).any(dim=-1).nonzero(as_tuple=False).flatten().tolist()
    for r in diff_rows:
        oi, ri = out_i[r], ref_i[r]
        assert ((oi >= 0) == (ri >= 0)).all(), f"unfilled mask mismatch on row {r}"
        valid_cols = oi >= 0
        s_out = sel[r, oi[valid_cols].long()]
        s_ref = sel[r, ri[valid_cols].long()]
        torch.testing.assert_close(s_out, s_ref, rtol=0, atol=2e-7)
        torch.testing.assert_close(
            out_w[r].sort().values, ref_w[r].sort().values, rtol=2e-5, atol=2e-6
        )
    same_rows = (out_i == ref_i).all(dim=-1)
    if same_rows.any():
        torch.testing.assert_close(
            out_l[same_rows], ref_l[same_rows], rtol=0, atol=0, equal_nan=True
        )
        torch.testing.assert_close(
            out_w[same_rows], ref_w[same_rows], rtol=2e-5, atol=2e-6, equal_nan=True
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_experts", [128, 256, 384, 512, 896])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("score_func", ["sigmoid", "sqrtsoftplus", "softmax"])
@pytest.mark.parametrize("renormalize", [True, False])
def test_cute_route_topk_k10_parity_vs_triton(
    monkeypatch,
    num_experts: int,
    dtype: torch.dtype,
    score_func: str,
    renormalize: bool,
):
    device = torch.device("cuda")
    torch.manual_seed(10000 + num_experts)
    m = 1024 if num_experts == 128 else 300
    logits = (
        torch.randn((m, num_experts), device=device, dtype=dtype) * 2.5
    ).contiguous()
    logits[3, 6:] = float("nan")
    logits[4, :] = float("nan")
    logits[5, :] = float("-inf")
    bias = torch.linspace(-0.25, 0.25, num_experts, device=device, dtype=torch.float32)
    valid = torch.tensor([m - 23], device=device, dtype=torch.int32)

    ref_l, ref_i, ref_w = _triton_route_reference(
        logits,
        score_func=score_func,
        renormalize=renormalize,
        correction_bias=bias,
        image_correction_bias=None,
        image_mask=None,
        num_valid_tokens=valid,
        routed_scaling_factor=2.5,
        monkeypatch=monkeypatch,
    )

    out_l = torch.full_like(ref_l, float("nan"))
    out_i = torch.full_like(ref_i, -99)
    out_w = torch.full_like(ref_w, float("nan"))
    assert routing._can_use_cute_route_topk_k10(
        logits,
        num_tokens=m,
        num_experts=num_experts,
        top_k=10,
        correction_bias=bias,
        image_correction_bias=None,
        image_mask=None,
    )
    routing.route_topk(
        logits,
        out_l,
        out_i,
        out_w,
        score_func=score_func,
        renormalize=renormalize,
        correction_bias=bias,
        num_valid_tokens=valid,
        routed_scaling_factor=2.5,
    )
    torch.cuda.synchronize(device)

    _assert_k10_parity(
        logits,
        out_l,
        out_i,
        out_w,
        ref_l,
        ref_i,
        ref_w,
        score_func=score_func,
        correction_bias=bias,
        image_correction_bias=None,
        image_mask=None,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_experts", [128, 256, 896])
def test_cute_route_topk_k10_exact_ties_and_partial_nan(monkeypatch, num_experts: int):
    """Equal-score rows verify larger-ID tie-breaking, +/-0.0 normalization,
    partial NaN (< 10 finite), all-NaN, all -inf, and inactive reduction lanes
    10..15 inside the 4-stage SHFL.BFLY tree."""
    device = torch.device("cuda")
    m = 1024 if num_experts == 128 else 256
    logits = torch.full((m, num_experts), -10.0, device=device, dtype=torch.float32)
    # Row 0: 32 equal top logits -> larger-ID tie-break selects [31, 30, ..., 22].
    logits[0, :32] = 1.5
    # Row 1: 40 +/-0.0 logits -> treated as equal 0.0 -> [39, 38, ..., 30].
    logits[1, :20] = -0.0
    logits[1, 20:40] = 0.0
    # Row 2: partial NaN with only 5 finite experts -> 5 valid + 5 unfilled (-1).
    logits[2, :5] = torch.linspace(0.1, 1.0, 5, device=device)
    logits[2, 5:] = float("nan")
    # Row 3: all NaN -> all 10 slots unfilled (-1, nan logit, 0.0 weight).
    logits[3, :] = float("nan")
    # Row 4: all -inf -> finite 0.0 weights under softmax renormalize.
    logits[4, :] = float("-inf")

    for score_func in ("sigmoid", "softmax"):
        ref_l, ref_i, ref_w = _triton_route_reference(
            logits,
            score_func=score_func,
            renormalize=True,
            correction_bias=None,
            image_correction_bias=None,
            image_mask=None,
            num_valid_tokens=None,
            routed_scaling_factor=1.0,
            monkeypatch=monkeypatch,
        )
        out_l = torch.full_like(ref_l, float("nan"))
        out_i = torch.full_like(ref_i, -99)
        out_w = torch.full_like(ref_w, float("nan"))
        routing.route_topk(
            logits,
            out_l,
            out_i,
            out_w,
            score_func=score_func,
            renormalize=True,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_i, ref_i, rtol=0, atol=0)
        torch.testing.assert_close(out_l, ref_l, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(out_w, ref_w, rtol=2e-5, atol=2e-6, equal_nan=True)
        assert out_i[0].tolist() == list(range(31, 21, -1))
        assert out_i[1].tolist() == list(range(39, 29, -1))
        assert (out_i[2, :5] >= 0).all() and (out_i[2, 5:] == -1).all()
        assert torch.isnan(out_l[2, 5:]).all() and (out_w[2, 5:] == 0.0).all()
        assert (out_i[3] == -1).all() and (out_w[3] == 0.0).all()
        assert torch.isfinite(out_w[4]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "has_corr,has_img", [(False, False), (False, True), (True, True)]
)
def test_cute_route_topk_k10_bias_modes_and_strides(
    monkeypatch, has_corr: bool, has_img: bool
):
    device = torch.device("cuda")
    torch.manual_seed(787)
    m, num_experts = 260, 512
    raw = torch.randn((m, num_experts + 8), device=device, dtype=torch.float32) * 2.0
    logits = raw[:, :num_experts]
    corr = (
        torch.linspace(-0.2, 0.2, num_experts, device=device, dtype=torch.float32)
        if has_corr
        else None
    )
    img_bias = (
        torch.linspace(0.3, -0.3, num_experts, device=device, dtype=torch.float32)
        if has_img
        else None
    )
    img_mask = (
        (torch.arange(m, device=device) % 3 == 0).to(torch.bool) if has_img else None
    )

    ref_l, ref_i, ref_w = _triton_route_reference(
        logits,
        score_func="sigmoid",
        renormalize=True,
        correction_bias=corr,
        image_correction_bias=img_bias,
        image_mask=img_mask,
        num_valid_tokens=None,
        routed_scaling_factor=1.5,
        monkeypatch=monkeypatch,
    )
    out_l = torch.full((m, 16), float("nan"), device=device, dtype=torch.float32)[
        :, :10
    ]
    out_i = torch.full((m, 16), -99, device=device, dtype=torch.int32)[:, :10]
    out_w = torch.full((m, 16), float("nan"), device=device, dtype=torch.float32)[
        :, :10
    ]
    routing.route_topk(
        logits,
        out_l,
        out_i,
        out_w,
        score_func="sigmoid",
        renormalize=True,
        correction_bias=corr,
        image_correction_bias=img_bias,
        image_mask=img_mask,
        routed_scaling_factor=1.5,
    )
    torch.cuda.synchronize(device)
    _assert_k10_parity(
        logits,
        out_l,
        out_i,
        out_w,
        ref_l,
        ref_i,
        ref_w,
        score_func="sigmoid",
        correction_bias=corr,
        image_correction_bias=img_bias,
        image_mask=img_mask,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "num_experts,score_func",
    [
        (128, "sigmoid"),
        (256, "softmax"),
        (384, "sigmoid"),
        (512, "sigmoid"),
    ],
)
def test_cute_route_topk_k10_prepared_cuda_graph_replay(
    num_experts: int, score_func: str
):
    from b12x.moe import fused_moe
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda")
    torch.manual_seed(10100 + num_experts)
    m = 1024 if num_experts == 128 else 512
    logits = torch.randn((m, num_experts), device=device, dtype=torch.float32) * 2.0
    bias = torch.linspace(-0.2, 0.2, num_experts, device=device, dtype=torch.float32)
    selected = torch.full((m, 10), float("nan"), device=device, dtype=torch.float32)
    ids = torch.full((m, 10), -99, device=device, dtype=torch.int32)
    weights = torch.full((m, 10), float("nan"), device=device, dtype=torch.float32)
    count = torch.tensor([m], device=device, dtype=torch.int32)

    plan = fused_moe.plan_route_topk(
        fused_moe.RouteTopKInvocation(
            num_tokens=m,
            num_experts=num_experts,
            top_k=10,
            logits_dtype="float32",
            score_func=score_func,
            renormalize=True,
            has_correction_bias=True,
            has_valid_tokens=True,
            routed_scaling_factor=1.5,
        )
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan.request(
                    name=f"route_k10_e{num_experts}",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            logits,
                            selected,
                            ids,
                            weights,
                            correction_bias=bias,
                            num_valid_tokens=count,
                        )
                    ),
                ),
            )
        )
        assert isinstance(plan.prepared.state.launcher, routing._CuteRouteTopKLauncher)
        assert plan.prepared.state.launcher.top_k == 10
        assert plan.prepared.state.launcher.num_experts == num_experts
        session.freeze()

        graph = torch.cuda.CUDAGraph()
        try:
            with kernel_resolution_guard("cute route_topk k10 capture"):
                with torch.cuda.graph(graph):
                    fused_moe.route_topk(
                        plan,
                        logits,
                        selected,
                        ids,
                        weights,
                        correction_bias=bias,
                        num_valid_tokens=count,
                    )
            for live in (m, 257, 0, 512):
                count.fill_(live)
                logits.neg_()
                selected.fill_(float("nan"))
                ids.fill_(-99)
                weights.fill_(float("nan"))
                alloc_before = torch.cuda.memory_allocated(device)
                with kernel_resolution_guard("cute route_topk k10 replay"):
                    graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == alloc_before
                scores = (
                    logits.sigmoid()
                    if score_func == "sigmoid"
                    else logits.softmax(dim=-1)
                )
                choice = scores + bias
                expected_ids = (num_experts - 1) - choice.flip(-1).argsort(
                    dim=-1, descending=True, stable=True
                )[:, :10]
                expected_logits = logits.gather(1, expected_ids)
                if score_func == "sigmoid":
                    expected_weights = scores.gather(1, expected_ids)
                    expected_weights /= expected_weights.sum(-1, keepdim=True) + 1e-20
                else:
                    expected_weights = expected_logits.softmax(dim=-1)
                expected_weights *= 1.5
                expected_ids[live:] = -1
                expected_weights[live:] = 0
                expected_logits[live:] = 0
                torch.testing.assert_close(
                    ids, expected_ids.to(torch.int32), rtol=0, atol=0
                )
                torch.testing.assert_close(selected, expected_logits, rtol=0, atol=0)
                torch.testing.assert_close(
                    weights, expected_weights, rtol=2e-6, atol=1e-7
                )
        finally:
            graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cute_route_topk_k10_cubin_zero_spills_and_zero_smem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify via cuobjdump that compiled k10 cubins across E=128..896 use 0 SMEM and 0 spills."""
    from b12x._lib.compiler import clear_compile_cache
    from tests.experimental.b12x.test_sm120_decode_pdl import (
        _extract_em_cuda_cubins,
        _find_cuobjdump,
    )

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump not available")

    cache_dir = tmp_path / "route_k10_cubins"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(routing, "_CUTE_ROUTE_K10_CACHE", {})
    clear_compile_cache()

    ordinal = torch.cuda.current_device()
    try:
        for num_experts in (128, 256, 384, 512, 896):
            for score_func in ("sigmoid", "softmax"):
                routing._compile_cute_route_topk_k10(
                    ordinal,
                    num_experts=num_experts,
                    is_bf16=False,
                    score_func=score_func,
                    renormalize=True,
                    has_correction_bias=True,
                    has_image_bias=False,
                    has_valid_tokens=True,
                )
    finally:
        clear_compile_cache()

    objs = sorted(cache_dir.rglob("*.o"))
    assert len(objs) == 10, f"expected 10 compiled k10 cubin objects, got {len(objs)}"
    spill_re = re.compile(r"\b(LDL|STL)\b")
    smem_re = re.compile(r"\b(LDS|STS)\b")
    for obj in objs:
        cubins = _extract_em_cuda_cubins(obj)
        assert cubins, f"no embedded EM_CUDA cubin in {obj}"
        for cubin in cubins:
            with tempfile.NamedTemporaryFile(suffix=".cubin") as tf:
                tf.write(cubin)
                tf.flush()
                res = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", tf.name], text=True
                )
                sass = subprocess.check_output(
                    [cuobjdump, "--dump-sass", tf.name], text=True
                )
            m_loc = re.search(r"LOCAL:(\d+)", res)
            assert m_loc is not None and int(m_loc.group(1)) == 0, res
            m_stk = re.search(r"STACK:(\d+)", res)
            assert m_stk is not None and int(m_stk.group(1)) == 0, res
            m_sh = re.search(r"SHARED:(\d+)", res)
            if m_sh is not None:
                assert int(m_sh.group(1)) == 0, res
            assert not spill_re.search(sass), f"unexpected LDL/STL spill in {obj}"
            assert not smem_re.search(sass), (
                f"unexpected LDS/STS shared access in {obj}"
            )
