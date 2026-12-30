# SPDX-License-Identifier: Apache-2.0
"""CPU-simulated multi-GPU device/stream scoping tests for PCIe island/TP8, BF16 prefill, and fused MLA norm."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x._lib.utils import device as b12x_device


class _MultiGpuHarness:
    """Simulated two-GPU environment (ambient GPU 0, per-device streams) on CPU torch."""

    STREAMS = {0: 0xAAA0, 1: 0xBBB1}

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.active = 0
        self.sm_queries: list[tuple[int, object, int]] = []

        @contextmanager
        def _fake_device(dev):
            prev = self.active
            if isinstance(dev, torch.device):
                target = 0 if dev.index is None else int(dev.index)
            else:
                target = int(dev)
            self.active = target
            try:
                yield
            finally:
                self.active = prev

        def _fake_current_stream(dev=None):
            if dev is None:
                ordinal = self.active
            elif isinstance(dev, torch.device):
                ordinal = self.active if dev.index is None else int(dev.index)
            elif isinstance(dev, str):
                parsed = torch.device(dev)
                ordinal = self.active if parsed.index is None else int(parsed.index)
            else:
                ordinal = int(dev)
            return SimpleNamespace(cuda_stream=self.STREAMS[ordinal])

        def _fake_active_sm_count(dev=None, *, stream=None, available_sms=None):
            self.sm_queries.append((self.active, dev, int(stream)))
            return int(available_sms) if available_sms is not None else 188

        monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)
        monkeypatch.setattr(torch.cuda, "current_stream", _fake_current_stream)
        monkeypatch.setattr(b12x_device, "get_active_sm_count", _fake_active_sm_count)


_SLABS16 = tuple(256 * (i + 1) for i in range(16))


def _pcie_launcher_specs():
    from b12x.comm.pcie import (
        _island_rs_cute,
        _island_v4_mix,
        _island_v4_wide,
        _tp8_ro_fused_cute,
    )

    return [
        (
            "island_rs",
            _island_rs_cute,
            _island_rs_cute.get_island_rs_launcher,
            lambda dev: _island_rs_cute.get_island_rs_launcher(16, 0, dev),
            lambda fn, stream=None: fn(
                _SLABS16, 16, 32, 256, 512, 768, 1024, 7168, 32, stream=stream
            ),
        ),
        (
            "island_norm3584",
            _island_rs_cute,
            _island_rs_cute.get_island_norm3584_launcher,
            lambda dev: _island_rs_cute.get_island_norm3584_launcher(
                0, 8, dev, blocks=24
            ),
            lambda fn, stream=None: fn(
                _SLABS16, 16, 32, 48, 64, 256, 512, 768, 1024, 1e-6, 24, stream=stream
            ),
        ),
        (
            "island_resnorm7168",
            _island_rs_cute,
            _island_rs_cute.get_island_resnorm7168_launcher,
            lambda dev: _island_rs_cute.get_island_resnorm7168_launcher(
                0, 8, dev, blocks=28
            ),
            lambda fn, stream=None: fn(
                _SLABS16,
                16,
                32,
                48,
                64,
                80,
                256,
                512,
                768,
                1024,
                7168,
                7168,
                7168,
                1e-6,
                28,
                stream=stream,
            ),
        ),
        (
            "island_mix7168",
            _island_v4_mix,
            _island_v4_mix.get_island_mix7168_launcher,
            lambda dev: _island_v4_mix.get_island_mix7168_launcher(
                0, 8, 2, 0, 1, False, False, dev, blocks=40
            ),
            lambda fn, stream=None: fn(
                _SLABS16,
                16,
                32,
                48,
                64,
                80,
                96,
                112,
                128,
                256,
                512,
                768,
                1024,
                7168,
                7168,
                7168,
                7168,
                7168,
                1e-6,
                1e-6,
                40,
                stream=stream,
            ),
        ),
        (
            "island_resnorm7168_wide",
            _island_v4_wide,
            _island_v4_wide.get_island_resnorm7168_wide_launcher,
            lambda dev: _island_v4_wide.get_island_resnorm7168_wide_launcher(
                0, 48, dev, blocks=64
            ),
            lambda fn, stream=None: fn(
                _SLABS16,
                16,
                32,
                48,
                64,
                80,
                256,
                512,
                768,
                1024,
                7168,
                7168,
                7168,
                1e-6,
                64,
                stream=stream,
            ),
        ),
        (
            "island_norm3584_wide",
            _island_v4_wide,
            _island_v4_wide.get_island_norm3584_wide_launcher,
            lambda dev: _island_v4_wide.get_island_norm3584_wide_launcher(
                0, 40, dev, blocks=48
            ),
            lambda fn, stream=None: fn(
                _SLABS16, 16, 32, 48, 64, 256, 512, 768, 1024, 1e-6, 48, stream=stream
            ),
        ),
        (
            "island_mix7168_wide",
            _island_v4_wide,
            _island_v4_wide.get_island_mix7168_wide_launcher,
            lambda dev: _island_v4_wide.get_island_mix7168_wide_launcher(
                0, 48, 2, 0, 1, False, False, dev, blocks=60
            ),
            lambda fn, stream=None: fn(
                _SLABS16,
                16,
                32,
                48,
                64,
                80,
                96,
                112,
                128,
                256,
                512,
                768,
                1024,
                7168,
                7168,
                7168,
                7168,
                7168,
                1e-6,
                1e-6,
                60,
                stream=stream,
            ),
        ),
        (
            "tp8_ro_mix7168",
            _tp8_ro_fused_cute,
            _tp8_ro_fused_cute.get_tp8_ro_mix7168_launcher,
            lambda dev: _tp8_ro_fused_cute.get_tp8_ro_mix7168_launcher(
                0, 8, 8, 128, "plain", False, 0, 2, 0, 1, False, False, dev
            ),
            lambda fn, stream=None: fn(
                16,
                32,
                48,
                64,
                80,
                96,
                112,
                128,
                144,
                160,
                176,
                1,
                1,
                7168,
                7168,
                7168,
                7168,
                7168,
                1e-6,
                1e-6,
                0,
                stream=stream,
            ),
        ),
        (
            "tp8_ro_norm3584",
            _tp8_ro_fused_cute,
            _tp8_ro_fused_cute.get_tp8_ro_norm3584_launcher,
            lambda dev: _tp8_ro_fused_cute.get_tp8_ro_norm3584_launcher(
                0, 8, 8, 128, "plain", False, 0, dev
            ),
            lambda fn, stream=None: fn(
                16, 32, 48, 64, 80, 96, 112, 1, 1, 1e-6, 0, stream=stream
            ),
        ),
        (
            "tp8_ro_resnorm7168",
            _tp8_ro_fused_cute,
            _tp8_ro_fused_cute.get_tp8_ro_resnorm7168_launcher,
            lambda dev: _tp8_ro_fused_cute.get_tp8_ro_resnorm7168_launcher(
                0, 8, 8, 128, "plain", False, 0, dev
            ),
            lambda fn, stream=None: fn(
                16,
                32,
                48,
                64,
                80,
                96,
                112,
                128,
                1,
                1,
                7168,
                7168,
                7168,
                1e-6,
                0,
                stream=stream,
            ),
        ),
    ]


@pytest.mark.parametrize(
    "case_idx",
    range(10),
    ids=[
        "island_rs",
        "island_norm3584",
        "island_resnorm7168",
        "island_mix7168",
        "island_resnorm7168_wide",
        "island_norm3584_wide",
        "island_mix7168_wide",
        "tp8_ro_mix7168",
        "tp8_ro_norm3584",
        "tp8_ro_resnorm7168",
    ],
)
def test_pcie_island_and_tp8_launchers_scope_compile_and_run_to_device_index(
    case_idx: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _MultiGpuHarness(monkeypatch)
    _name, mod, factory, build_launcher, call_launcher = _pcie_launcher_specs()[
        case_idx
    ]
    compile_events: list[tuple[int, int]] = []
    launch_events: list[tuple[int, int]] = []

    def _fake_compile(*args, **_kwargs):
        compile_events.append((harness.active, int(args[-1])))

        def _raw(*call_args):
            launch_events.append((harness.active, int(call_args[-1])))

        return _raw

    monkeypatch.setattr(mod, "b12x_compile", _fake_compile)
    factory.cache_clear()
    try:
        launcher = build_launcher(1)
        assert harness.active == 0
        assert compile_events == [(1, harness.STREAMS[1])]

        call_launcher(launcher)
        assert harness.active == 0
        assert harness.sm_queries == [(1, torch.device("cuda", 1), harness.STREAMS[1])]
        assert launch_events == [(1, harness.STREAMS[1])]

        call_launcher(launcher, stream=0xCCC9)
        assert harness.active == 0
        assert harness.sm_queries[-1] == (1, torch.device("cuda", 1), 0xCCC9)
        assert launch_events[-1] == (1, 0xCCC9)
    finally:
        factory.cache_clear()


@pytest.mark.parametrize("bad_device_index", [-1, True, False, 0.0, 1.0, 1.5, "1"])
def test_pcie_island_and_tp8_launchers_reject_invalid_device_index(
    bad_device_index: object,
) -> None:
    for _name, _mod, factory, build_launcher, _call_launcher in _pcie_launcher_specs():
        factory.cache_clear()
        try:
            with pytest.raises(ValueError, match="device_index"):
                build_launcher(bad_device_index)
        finally:
            factory.cache_clear()


@pytest.mark.parametrize(
    "case_idx",
    range(10),
    ids=[
        "island_rs",
        "island_norm3584",
        "island_resnorm7168",
        "island_mix7168",
        "island_resnorm7168_wide",
        "island_norm3584_wide",
        "island_mix7168_wide",
        "tp8_ro_mix7168",
        "tp8_ro_norm3584",
        "tp8_ro_resnorm7168",
    ],
)
def test_pcie_island_and_tp8_launchers_reject_bool_and_float_on_warm_cache(
    case_idx: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm @program_cache entries for 0/1 must not let False/True/0.0/1.0 bypass validation."""
    _MultiGpuHarness(monkeypatch)
    _name, mod, factory, build_launcher, _call_launcher = _pcie_launcher_specs()[
        case_idx
    ]
    monkeypatch.setattr(mod, "b12x_compile", lambda *args, **_kwargs: (lambda *_: None))
    factory.cache_clear()
    try:
        # Populate warm cache entries for ordinals 0 and 1.
        build_launcher(0)
        build_launcher(1)
        assert factory.cache_info().currsize == 2

        # Do NOT clear the cache: bool and float equivalents of 0/1 must still raise.
        for bad_device_index in (False, True, 0.0, 1.0):
            with pytest.raises(ValueError, match="device_index"):
                build_launcher(bad_device_index)
    finally:
        factory.cache_clear()


def test_pcie_island_launcher_rejects_keyword_bool_and_float_on_warm_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import _island_rs_cute

    _MultiGpuHarness(monkeypatch)
    monkeypatch.setattr(
        _island_rs_cute, "b12x_compile", lambda *args, **_kwargs: (lambda *_: None)
    )
    factory = _island_rs_cute.get_island_rs_launcher
    factory.cache_clear()
    try:
        factory(16, 0, device_index=0)
        factory(16, 0, device_index=1)
        for bad_device_index in (False, True, 0.0, 1.0, -1):
            with pytest.raises(ValueError, match="device_index"):
                factory(16, 0, device_index=bad_device_index)
    finally:
        factory.cache_clear()


def test_bf16_prefill_mm_scopes_stream_and_launch_to_operand_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.gemm.bf16_gemv import _prefill

    harness = _MultiGpuHarness(monkeypatch)
    launch_events: list[tuple[int, int]] = []

    def _fake_launch(_kernel, *, compile_spec, compile_args, runtime_args):
        del compile_spec, compile_args
        launch_events.append((harness.active, int(runtime_args[-1])))

    monkeypatch.setattr(_prefill, "launch", _fake_launch)

    with FakeTensorMode():
        x = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda:1")
        weight = torch.empty((16, 64), dtype=torch.bfloat16, device="cuda:1")
        out = torch.empty((4, 16), dtype=torch.bfloat16, device="cuda:1")

        _prefill.prefill_mm(x, weight, out)

        assert harness.active == 0
        assert launch_events == [(1, harness.STREAMS[1])]

        x_gpu0 = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda:0")
        with pytest.raises(ValueError, match="CUDA device"):
            _prefill.prefill_mm(x_gpu0, weight, out)

        x_cpu = torch.empty((4, 64), dtype=torch.bfloat16, device="cpu")
        with pytest.raises(ValueError, match="CUDA device"):
            _prefill.prefill_mm(x_cpu, weight, out)


def _make_fused_mla_norm_tensors(device: str, rows: int = 4):
    return (
        torch.empty((rows, 2048), dtype=torch.bfloat16, device=device),
        torch.empty((1536,), dtype=torch.bfloat16, device=device),
        torch.empty((512,), dtype=torch.bfloat16, device=device),
        torch.empty((rows, 1536), dtype=torch.bfloat16, device=device),
        torch.empty((rows, 512), dtype=torch.bfloat16, device=device),
        torch.empty((rows, 1536), dtype=torch.uint8, device=device),
        torch.empty((rows, 48), dtype=torch.uint8, device=device),
        torch.empty((rows, 48), dtype=torch.uint8, device=device),
    )


@pytest.mark.parametrize("device_arg", [1, torch.device("cuda", 1), "cuda:1"])
def test_compile_fused_mla_norm_mxfp8_scopes_to_device(
    device_arg: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.quantization.mla_norm_mxfp8 import _kernels

    harness = _MultiGpuHarness(monkeypatch)
    compile_events: list[tuple[int, int]] = []

    def _fake_compile(_kernel, *args, compile_spec):
        del compile_spec
        compile_events.append((harness.active, int(args[-1])))
        return "compiled-fused-mla-norm"

    monkeypatch.setattr(_kernels, "compile_cute", _fake_compile)

    result = _kernels.compile_fused_mla_norm_mxfp8(
        q_features=1536,
        kv_features=512,
        epsilon=1e-6,
        min_amax=1e-12,
        qw_is_bf16=True,
        kw_is_bf16=True,
        device=device_arg,
    )
    assert result == "compiled-fused-mla-norm"
    assert harness.active == 0
    assert compile_events == [(1, harness.STREAMS[1])]


@pytest.mark.parametrize(
    "bad_device",
    [-1, True, False, 1.5, "cpu", torch.device("cpu"), "meta", torch.device("meta")],
)
def test_compile_fused_mla_norm_mxfp8_rejects_invalid_device(
    bad_device: object,
) -> None:
    from b12x.quantization.mla_norm_mxfp8 import _kernels

    with pytest.raises(ValueError, match="device"):
        _kernels.compile_fused_mla_norm_mxfp8(
            q_features=1536,
            kv_features=512,
            epsilon=1e-6,
            min_amax=1e-12,
            qw_is_bf16=True,
            kw_is_bf16=True,
            device=bad_device,
        )


def test_compile_norm_forwards_ordinal_to_compile_fused_mla_norm_mxfp8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.quantization.mla_norm_mxfp8 import _kernels, _preparation
    from b12x.quantization.mla_norm_mxfp8._tuning import TUNING, Query

    _MultiGpuHarness(monkeypatch)
    captured: list[dict[str, object]] = []
    monkeypatch.setattr(
        _kernels,
        "compile_fused_mla_norm_mxfp8",
        lambda **kwargs: captured.append(kwargs) or "compiled",
    )
    q = Query(
        rows=4,
        query_features=1536,
        kv_features=512,
        query_weight_dtype="bfloat16",
        kv_weight_dtype="bfloat16",
        epsilon=1e-6,
        min_amax=1e-12,
        release_dependents=False,
        fuse_kv_rope=False,
        split_angles=False,
        write_qbf=True,
        write_scale_rows=True,
        kv_rope_dim=0,
        quantize_swa_kv=False,
        write_kv_bf16=True,
        affine_prefetch_ready=False,
    )
    _preparation.compile_norm.cache_clear()
    try:
        assert _preparation.compile_norm(TUNING.encode_query(q), False, 1) == "compiled"
        assert len(captured) == 1
        assert captured[0]["device"] == 1
    finally:
        _preparation.compile_norm.cache_clear()


def test_launch_and_grid_fused_mla_norm_scope_device_and_reject_mismatched_operands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.quantization.mla_norm_mxfp8 import _kernels

    harness = _MultiGpuHarness(monkeypatch)
    compile_events: list[tuple[int, int]] = []
    run_events: list[tuple[int, int, object]] = []

    def _fake_compile(_kernel, *args, compile_spec):
        del compile_spec
        compile_events.append((harness.active, int(args[-1])))
        return f"compiled-gpu-{harness.active}"

    def _fake_run_compiled(compiled, args):
        run_events.append((harness.active, int(args[-1]), compiled))

    monkeypatch.setattr(_kernels, "compile_cute", _fake_compile)
    monkeypatch.setattr(_kernels, "run_compiled", _fake_run_compiled)
    monkeypatch.setattr(_kernels, "_FUSED_MLA_NORM_CACHE", {})

    with FakeTensorMode():
        gpu1_tensors = _make_fused_mla_norm_tensors("cuda:1", rows=4)
        gpu0_tensors = _make_fused_mla_norm_tensors("cuda:0", rows=4)
        cpu_tensors = _make_fused_mla_norm_tensors("cpu", rows=4)
        swa_gpu0 = torch.empty((4, 528), dtype=torch.uint8, device="cuda:0")
        swa_gpu1 = torch.empty((4, 528), dtype=torch.uint8, device="cuda:1")

        # launch_fused_mla_norm_mxfp8 scopes to projected.device (GPU 1)
        _kernels.launch_fused_mla_norm_mxfp8("precompiled", *gpu1_tensors)
        assert harness.active == 0
        assert run_events == [(1, harness.STREAMS[1], "precompiled")]

        # mla_norm_mxfp8_fused_grid compiles and runs on GPU 1, caching per device
        grid_kwargs = dict(
            q_features=1536,
            kv_features=512,
            epsilon=1e-6,
            min_amax=1e-12,
        )
        _kernels.mla_norm_mxfp8_fused_grid(*gpu1_tensors, **grid_kwargs)
        assert harness.active == 0
        assert compile_events == [(1, harness.STREAMS[1])]
        assert run_events[-1] == (1, harness.STREAMS[1], "compiled-gpu-1")

        # Second call on GPU 0 compiles a separate cache entry instead of reusing GPU 1's
        _kernels.mla_norm_mxfp8_fused_grid(*gpu0_tensors, **grid_kwargs)
        assert harness.active == 0
        assert compile_events == [(1, harness.STREAMS[1]), (0, harness.STREAMS[0])]
        assert run_events[-1] == (0, harness.STREAMS[0], "compiled-gpu-0")

        # Non-CUDA (CPU and meta) operands are rejected fail-closed (including rows == 0)
        meta_tensors = _make_fused_mla_norm_tensors("meta", rows=4)
        empty_cpu = _make_fused_mla_norm_tensors("cpu", rows=0)
        empty_meta = _make_fused_mla_norm_tensors("meta", rows=0)
        for non_cuda_tensors in (cpu_tensors, meta_tensors, empty_cpu, empty_meta):
            with pytest.raises(ValueError, match="CUDA operands"):
                _kernels.launch_fused_mla_norm_mxfp8("precompiled", *non_cuda_tensors)
            with pytest.raises(ValueError, match="CUDA operands"):
                _kernels.mla_norm_mxfp8_fused_grid(*non_cuda_tensors, **grid_kwargs)
        assert len(_kernels._FUSED_MLA_NORM_CACHE) == 2
        assert {key[0] for key in _kernels._FUSED_MLA_NORM_CACHE} == {0, 1}

        # Symmetric mixed-device rejection for both entry points (including optional kv_swa_out & rows=0)
        mixed_cases = [
            (
                gpu1_tensors[0],
                gpu0_tensors[1],
                *gpu1_tensors[2:],
                None,
                "share one CUDA device",
            ),
            (
                gpu1_tensors[0],
                cpu_tensors[1],
                *gpu1_tensors[2:],
                None,
                "share one CUDA device",
            ),
            (cpu_tensors[0], gpu1_tensors[1], *cpu_tensors[2:], None, "CUDA operands"),
            (*gpu1_tensors, swa_gpu0, "share one CUDA device"),
            (*cpu_tensors, swa_gpu1, "CUDA operands"),
        ]
        for *args, swa, pattern in mixed_cases:
            with pytest.raises(ValueError, match=pattern):
                _kernels.launch_fused_mla_norm_mxfp8(
                    "precompiled", *args, kv_swa_out=swa
                )
            with pytest.raises(ValueError, match=pattern):
                _kernels.mla_norm_mxfp8_fused_grid(*args, kv_swa_out=swa, **grid_kwargs)

        # Even when rows == 0, mixed-device operands are rejected
        empty_gpu1 = _make_fused_mla_norm_tensors("cuda:1", rows=0)
        empty_gpu0 = _make_fused_mla_norm_tensors("cuda:0", rows=0)
        with pytest.raises(ValueError, match="share one CUDA device"):
            _kernels.launch_fused_mla_norm_mxfp8(
                "precompiled", empty_gpu1[0], empty_gpu0[1], *empty_gpu1[2:]
            )
        with pytest.raises(ValueError, match="share one CUDA device"):
            _kernels.mla_norm_mxfp8_fused_grid(
                empty_gpu1[0], empty_gpu0[1], *empty_gpu1[2:], **grid_kwargs
            )
