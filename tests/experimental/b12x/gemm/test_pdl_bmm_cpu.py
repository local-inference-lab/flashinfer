"""Host-only unit tests for SM120 PDL-chained kv_b_v BMM and L2 fill CuTe-DSL kernels."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compile_plan import DeferredCuTeKernel, plan_compilations
from b12x._lib.program_cache import evict_unretained, program_cache_snapshot
from b12x.gemm import pdl_bmm_cute
from b12x.gemm.pdl_bmm_cute import (
    PdlKvBv64N32Fp32Kernel,
    PdlKvBvBmmKernel,
    PdlL2FillKernel,
    _COMPILED_CACHE,
    _compile_pdl_kv_b_v,
    _compile_pdl_kv_b_v_n32_fp32,
    _compile_pdl_l2_fill,
    _resolve_prefetch_arg,
    run_pdl_kv_b_v,
    run_pdl_l2_fill,
)


class _FakeCudaTensor:
    """Minimal CUDA-like tensor double for host-only validation and dispatch tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.bfloat16,
        stride: tuple[int, ...] | None = None,
        device_index: int = 0,
        contiguous: bool = True,
        ptr: int = 0x10000,
        storage_nbytes: int | None = None,
    ) -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        if stride is None:
            s = []
            acc = 1
            for dim in reversed(self.shape):
                s.append(acc)
                acc *= max(dim, 1)
            self._stride = tuple(reversed(s))
        else:
            self._stride = tuple(stride)
        self.device = torch.device("cuda", device_index)
        self.is_cuda = True
        self._contiguous = contiguous
        self._ptr = ptr
        self._elem_size = torch.tensor([], dtype=dtype).element_size()
        numel = 1
        for dim in self.shape:
            numel *= dim
        self._numel = numel
        self._storage_nbytes = (
            numel * self._elem_size if storage_nbytes is None else storage_nbytes
        )

    def stride(self, dim: int | None = None):
        return self._stride if dim is None else self._stride[dim]

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._elem_size

    def storage_offset(self) -> int:
        return 0

    def untyped_storage(self):
        return SimpleNamespace(nbytes=lambda: self._storage_nbytes)

    def is_contiguous(self) -> bool:
        return self._contiguous


def test_pdl_bmm_kernel_constructors_and_bounds() -> None:
    k_bmm = PdlKvBvBmmKernel(heads=8, real_heads=7, n=256, k=512, max_rows=16)
    assert k_bmm.n_tiles == 16
    assert k_bmm.max_m_tiles == 2
    assert k_bmm.heads == 8
    assert k_bmm.real_heads == 7

    k_n32 = PdlKvBv64N32Fp32Kernel(heads=64, n=256, k=512)
    assert k_n32.n_tiles == 8

    k_fill = PdlL2FillKernel(ctas=96, threads=256, use_pdl=True, wait_pdl=True)
    assert k_fill.ctas == 96 and k_fill.threads == 256

    with pytest.raises(ValueError, match="K=512"):
        PdlKvBvBmmKernel(k=256)
    with pytest.raises(ValueError, match="N>0"):
        PdlKvBvBmmKernel(n=0)
    with pytest.raises(ValueError, match="heads > 0"):
        PdlKvBvBmmKernel(heads=0)
    with pytest.raises(ValueError, match="real_heads"):
        PdlKvBvBmmKernel(heads=8, real_heads=9)
    with pytest.raises(ValueError, match="max_rows"):
        PdlKvBvBmmKernel(max_rows=256)

    with pytest.raises(ValueError, match="N>0"):
        PdlKvBv64N32Fp32Kernel(n=0)
    with pytest.raises(ValueError, match="N%32==0"):
        PdlKvBv64N32Fp32Kernel(n=240)
    with pytest.raises(ValueError, match="heads > 0"):
        PdlKvBv64N32Fp32Kernel(heads=0)

    with pytest.raises(ValueError, match="ctas > 0"):
        PdlL2FillKernel(ctas=0)
    with pytest.raises(ValueError, match="threads"):
        PdlL2FillKernel(threads=48)
    with pytest.raises(ValueError, match="threads"):
        PdlL2FillKernel(threads=2048)
    with pytest.raises(ValueError, match="launch_dependents"):
        PdlL2FillKernel(use_pdl=True, wait_pdl=False, launch_dependents=True)


def test_resolve_prefetch_arg_alignment_contiguity_and_caps() -> None:
    assert _resolve_prefetch_arg(None, 1024) == (0, 0)

    t = torch.empty(4096, dtype=torch.bfloat16)
    ptr, nbytes = _resolve_prefetch_arg(t, 4096)
    assert ptr % 32 == 0
    assert nbytes % 32 == 0
    assert 0 < nbytes <= 4096

    # Non-contiguous / zero-stride expanded views are rejected fail-closed.
    expanded = torch.empty((1, 512), dtype=torch.bfloat16).expand(1024, 512)
    with pytest.raises(ValueError, match="contiguous"):
        _resolve_prefetch_arg(expanded, 4096)
    strided = torch.empty((8, 64), dtype=torch.bfloat16)[:, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        _resolve_prefetch_arg(strided, 1024)

    # Negative max_bytes is rejected.
    with pytest.raises(ValueError, match="non-negative"):
        _resolve_prefetch_arg(t, -1)

    # Sizes >= 2 GiB cap safely within signed Int32 32-byte alignment.
    huge = _FakeCudaTensor((1 << 30,), dtype=torch.float32)  # 4 GiB
    h_ptr, h_bytes = _resolve_prefetch_arg(huge, 0)
    assert h_ptr % 32 == 0
    assert h_bytes == pdl_bmm_cute._MAX_PREFETCH_INT32_BYTES


def test_run_pdl_kv_b_v_validation_rows_zero_and_dispatch(monkeypatch) -> None:
    launches: list[tuple[str, tuple]] = []

    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(pdl_bmm_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        pdl_bmm_cute,
        "_compile_pdl_kv_b_v",
        lambda **kw: ("bmm", kw),
    )
    monkeypatch.setattr(
        pdl_bmm_cute,
        "_compile_pdl_kv_b_v_n32_fp32",
        lambda **kw: ("n32", kw),
    )
    monkeypatch.setattr(
        pdl_bmm_cute,
        "run_compiled",
        lambda compiled, args: launches.append((compiled[0], (compiled[1], args))),
    )

    # rows == 0 returns immediately without launching any kernel.
    att0 = _FakeCudaTensor((0, 8, 512), dtype=torch.bfloat16)
    w0 = _FakeCudaTensor((8, 256, 512), dtype=torch.bfloat16)
    out0 = _FakeCudaTensor((0, 8, 256), dtype=torch.bfloat16)
    assert run_pdl_kv_b_v(att0, w0, out0) is out0
    assert launches == []

    # High-M 64H FP32 with no prefetch (including all-None prefetch_extra) dispatches to N32.
    att64 = _FakeCudaTensor((16, 64, 512), dtype=torch.bfloat16, device_index=3)
    w64 = _FakeCudaTensor((64, 256, 512), dtype=torch.bfloat16, device_index=3)
    out64 = _FakeCudaTensor((16, 64, 256), dtype=torch.float32, device_index=3)
    run_pdl_kv_b_v(att64, w64, out64, prefetch_extra=(None,))
    assert len(launches) == 1 and launches[-1][0] == "n32"
    assert launches[-1][1][0]["device_ordinal"] == 3

    # Padded real_heads < heads with w_heads == real_heads dispatches to PdlKvBvBmmKernel.
    att_pad = _FakeCudaTensor((4, 8, 512), dtype=torch.bfloat16, device_index=2)
    w_pad = _FakeCudaTensor((7, 256, 512), dtype=torch.bfloat16, device_index=2)
    out_pad = _FakeCudaTensor((4, 8, 256), dtype=torch.bfloat16, device_index=2)
    run_pdl_kv_b_v(att_pad, w_pad, out_pad, real_heads=7)
    assert len(launches) == 2 and launches[-1][0] == "bmm"
    assert launches[-1][1][0]["real_heads"] == 7
    assert launches[-1][1][0]["device_ordinal"] == 2

    # Negative validation cases fail closed.
    with pytest.raises(ValueError, match="bfloat16"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((4, 8, 512), dtype=torch.float16),
            w0,
            _FakeCudaTensor((4, 8, 256)),
        )
    with pytest.raises(ValueError, match="same CUDA device"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((4, 8, 512), device_index=0),
            _FakeCudaTensor((8, 256, 512), device_index=1),
            _FakeCudaTensor((4, 8, 256), device_index=0),
        )
    with pytest.raises(ValueError, match="CUDA tensors"):
        run_pdl_kv_b_v(
            torch.empty((4, 8, 512), dtype=torch.bfloat16),
            torch.empty((8, 256, 512), dtype=torch.bfloat16),
            torch.empty((4, 8, 256), dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="out shape"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((4, 8, 512)),
            _FakeCudaTensor((8, 256, 512)),
            _FakeCudaTensor((4, 4, 256)),
        )
    with pytest.raises(ValueError, match="real_heads"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((4, 8, 512)),
            _FakeCudaTensor((6, 256, 512)),
            _FakeCudaTensor((4, 8, 256)),
            real_heads=7,
        )
    with pytest.raises(ValueError, match="attended outer strides"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((4, 8, 512), stride=(8 * 516, 516, 1)),
            _FakeCudaTensor((8, 256, 512)),
            _FakeCudaTensor((4, 8, 256)),
        )
    with pytest.raises(ValueError, match="expand_weights outer strides"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((4, 8, 512)),
            _FakeCudaTensor((8, 256, 512), stride=(256 * 520, 520, 1)),
            _FakeCudaTensor((4, 8, 256)),
        )
    with pytest.raises(ValueError, match="FP32 N32 path requires out outer strides"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((16, 64, 512)),
            _FakeCudaTensor((64, 256, 512)),
            _FakeCudaTensor(
                (16, 64, 256), dtype=torch.float32, stride=(64 * 258, 258, 1)
            ),
        )
    with pytest.raises(ValueError, match="16-byte aligned attended data_ptr"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((4, 8, 512), ptr=0x10002),
            _FakeCudaTensor((8, 256, 512)),
            _FakeCudaTensor((4, 8, 256)),
        )
    with pytest.raises(ValueError, match="32-byte aligned expand_weights data_ptr"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((4, 8, 512)),
            _FakeCudaTensor((8, 256, 512), ptr=0x10010),
            _FakeCudaTensor((4, 8, 256)),
        )
    with pytest.raises(ValueError, match="16-byte aligned out data_ptr"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((4, 8, 512)),
            _FakeCudaTensor((8, 256, 512)),
            _FakeCudaTensor((4, 8, 256), ptr=0x10004),
        )
    with pytest.raises(ValueError, match="at most 3 prefetch_extra"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((4, 8, 512)),
            _FakeCudaTensor((8, 256, 512)),
            _FakeCudaTensor((4, 8, 256)),
            prefetch_extra=(None, None, None, None),
        )
    with pytest.raises(ValueError, match="at most 128 rows"):
        run_pdl_kv_b_v(
            _FakeCudaTensor((136, 8, 512)),
            _FakeCudaTensor((8, 256, 512)),
            _FakeCudaTensor((136, 8, 256)),
        )

    # run_pdl_l2_fill rejects CPU, >3 tensors, and cross-device tensors, and no-ops on empty slots.
    run_pdl_l2_fill((None, None, None))
    with pytest.raises(ValueError, match="at most 3 tensors"):
        run_pdl_l2_fill((None, None, None, None))
    with pytest.raises(ValueError, match="CUDA tensors"):
        run_pdl_l2_fill((torch.empty(64, dtype=torch.bfloat16),))
    with pytest.raises(ValueError, match="one CUDA device"):
        run_pdl_l2_fill(
            (
                _FakeCudaTensor((64,), device_index=0),
                _FakeCudaTensor((64,), device_index=1),
            )
        )
    assert all(not name.startswith("_") for name in pdl_bmm_cute.__all__)


def test_program_cache_registration_and_plan_compilations_isolation(
    monkeypatch,
) -> None:
    from b12x._lib.compile_plan import ProgramKey

    _COMPILED_CACHE.clear()
    compile_calls: list[str] = []

    def fake_compile(kernel, *args, **kwargs):
        name = type(kernel).__name__
        compile_calls.append(name)
        key = ProgramKey("cute", name)
        if pdl_bmm_cute.planning():
            return DeferredCuTeKernel(key, "mem")
        return SimpleNamespace(name=name, __b12x_programs__=(key,))

    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(pdl_bmm_cute, "b12x_compile", fake_compile)

    # Cold planning() must not poison _COMPILED_CACHE with DeferredCuTeKernel.
    with plan_compilations():
        d1 = _compile_pdl_kv_b_v(
            heads=8,
            real_heads=8,
            n=256,
            k=512,
            max_rows=8,
            use_pdl=True,
            launch_dependents=True,
            device_ordinal=0,
        )
        d2 = _compile_pdl_kv_b_v_n32_fp32(
            heads=64,
            n=256,
            k=512,
            use_pdl=False,
            launch_dependents=False,
            device_ordinal=0,
        )
        d3 = _compile_pdl_l2_fill(ctas=64, threads=256, device_ordinal=0)
        assert isinstance(d1, DeferredCuTeKernel)
        assert isinstance(d2, DeferredCuTeKernel)
        assert isinstance(d3, DeferredCuTeKernel)
    assert len(_COMPILED_CACHE) == 0

    # Live compilation populates _COMPILED_CACHE and is tracked by program_cache.
    live = _compile_pdl_kv_b_v(
        heads=8,
        real_heads=8,
        n=256,
        k=512,
        max_rows=8,
        use_pdl=True,
        launch_dependents=True,
        device_ordinal=0,
    )
    assert live.name == "PdlKvBvBmmKernel"
    assert len(_COMPILED_CACHE) == 1
    assert id(_COMPILED_CACHE) in program_cache_snapshot()

    # Warm planning() must bypass _COMPILED_CACHE so b12x_compile records the program.
    before = len(compile_calls)
    with plan_compilations():
        planned = _compile_pdl_kv_b_v(
            heads=8,
            real_heads=8,
            n=256,
            k=512,
            max_rows=8,
            use_pdl=True,
            launch_dependents=True,
            device_ordinal=0,
        )
        assert isinstance(planned, DeferredCuTeKernel)
    assert len(compile_calls) == before + 1

    # Registered program cache reclaims unretained entries cleanly.
    _compile_pdl_l2_fill(ctas=64, threads=256, device_ordinal=0)
    assert len(_COMPILED_CACHE) == 2
    evict_unretained(frozenset())
    assert len(_COMPILED_CACHE) == 0
