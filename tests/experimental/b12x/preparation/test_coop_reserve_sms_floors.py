"""Regression tests for reserve_sms propagation through cooperative SM residency gates."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x._lib.utils import device as b12x_device
from b12x._lib.utils.device import track_capture_min_compute_sms
from b12x.attention.dsa_indexer import fused_indexer as fused_indexer_mod
from b12x.attention.dsa_indexer import mxfp4 as mxfp4_mod
from b12x.attention.dsa_indexer import _mxfp4_preparation as mxfp4_prep_mod
from b12x.moe._shared.kernels.micro import kernel as micro_kernel_mod
from b12x.moe._shared.kernels.w4a16.kernel import direct_launch as w4a16_direct_mod
from b12x.moe._shared.kernels.w4a16.kernel.types import _W4A16SmallMDirectLaunch


class _FakeCudaTensor:
    """Minimal CUDA-like tensor stub for CPU-only CI (no CUDA PyTorch required)."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype = torch.float32):
        self._tensor = torch.zeros(shape, dtype=dtype)
        self.device = torch.device("cuda", 0)
        self.shape = self._tensor.shape
        self.dtype = self._tensor.dtype
        self.ndim = self._tensor.ndim
        self.is_meta = False

    def stride(self, dim: int | None = None):
        return self._tensor.stride(dim) if dim is not None else self._tensor.stride()

    def data_ptr(self) -> int:
        return 0x1000

    def storage_offset(self) -> int:
        return 0

    def element_size(self) -> int:
        return self._tensor.element_size()

    def numel(self) -> int:
        return self._tensor.numel()

    def narrow(self, dim: int, start: int, length: int):
        out = _FakeCudaTensor(self._tensor.narrow(dim, start, length).shape, self.dtype)
        out._tensor = self._tensor.narrow(dim, start, length)
        return out

    def view(self, dtype: torch.dtype):
        return _FakeCudaTensor(self.shape, dtype)

    def zero_(self):
        return self


def _patch_active_sms(monkeypatch: pytest.MonkeyPatch, active_sms: int) -> None:
    monkeypatch.setattr(b12x_device, "_compile_only_launches_active", lambda: False)
    monkeypatch.setattr(b12x_device, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(b12x_device.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(b12x_device, "get_active_sm_count", lambda *a, **kw: active_sms)
    monkeypatch.setattr(
        b12x_device,
        "_query_capture_stream_state",
        lambda _s, *, device=None: (False, (), frozenset()),
    )


def test_fused_indexer_min_compute_sms_honors_reserve_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_active_sms(monkeypatch, active_sms=48)
    dev = torch.device("cuda", 0)

    # 40 CTAs + 4 reserve SMs fits in 48 active SMs and records floor 44.
    with track_capture_min_compute_sms() as box:
        req = fused_indexer_mod.require_fused_indexer_min_compute_sms(
            rows=4,
            ctas_per_group=10,
            coop_resident_blocks=1,
            device=dev,
            stream=1234,
            reserve_sms=4,
        )
    assert req == 40
    assert box["min_compute_sms"] == 44

    # 44 CTAs + 6 reserve SMs = 50 > 48 active SMs must fail closed.
    with pytest.raises(ValueError, match="requires 50 co-resident SMs"):
        fused_indexer_mod.require_fused_indexer_min_compute_sms(
            rows=4,
            ctas_per_group=11,
            coop_resident_blocks=1,
            device=dev,
            stream=1234,
            reserve_sms=6,
        )


def test_run_fused_paged_indexer_forwards_reserve_sms_on_prepared_and_eager_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_active_sms(monkeypatch, active_sms=48)
    monkeypatch.setattr(fused_indexer_mod, "current_cuda_stream", lambda: 1234)
    monkeypatch.setattr(fused_indexer_mod, "_to_kernel_tensor", lambda t, *_a, **_kw: t)
    monkeypatch.setattr(fused_indexer_mod, "_launch_fused", lambda *_a, **_kw: None)

    q = _FakeCudaTensor((4, 32, 128), torch.uint8)
    w = _FakeCudaTensor((4, 32), torch.float32)
    kq = _FakeCudaTensor((16, 64, 128), torch.uint8)
    ks = _FakeCudaTensor((16, 64), torch.float32)
    pt = _FakeCudaTensor((4, 16), torch.int32)
    sl = _FakeCudaTensor((4,), torch.int32)
    out_i = _FakeCudaTensor((4, 512), torch.int32)
    out_v = _FakeCudaTensor((4, 512), torch.float32)
    pv = _FakeCudaTensor((4 * 10 * 512 * 2,), torch.float32)
    pi = _FakeCudaTensor((4 * 10 * 512 * 2,), torch.int32)
    st = _FakeCudaTensor((4 * fused_indexer_mod._COOP_STATE_WORDS,), torch.int32)

    # Prepared replay path (launcher is not None): 4 * 10 = 40 + 4 reserve = 44.
    with track_capture_min_compute_sms() as box:
        fused_indexer_mod.run_fused_paged_indexer(
            q_bytes=q,
            weights=w,
            k_quant_bytes=kq,
            k_scales=ks,
            real_page_table=pt,
            seqlens=sl,
            num_heads=32,
            topk=512,
            out_indices=out_i,
            out_values=out_v,
            ctas_per_group=10,
            merge_threshold=0,
            pack_values=pv,
            pack_indices=pi,
            merge_state=st,
            merge_state_preinitialized=True,
            reserve_sms=4,
            launcher=object(),
        )
    assert box["min_compute_sms"] == 44

    # Prepared replay path fails closed when 4 * 11 + 6 = 50 > 48 active SMs.
    with pytest.raises(ValueError, match="requires 50 co-resident SMs"):
        fused_indexer_mod.run_fused_paged_indexer(
            q_bytes=q,
            weights=w,
            k_quant_bytes=kq,
            k_scales=ks,
            real_page_table=pt,
            seqlens=sl,
            num_heads=32,
            topk=512,
            out_indices=out_i,
            out_values=out_v,
            ctas_per_group=11,
            merge_threshold=0,
            pack_values=pv,
            pack_indices=pi,
            merge_state=st,
            merge_state_preinitialized=True,
            reserve_sms=6,
            launcher=object(),
        )

    # Eager path (launcher is None): forwards reserve_sms too.
    monkeypatch.setattr(
        fused_indexer_mod,
        "effective_cooperative_sms",
        lambda _dev, reserve_sms, available_sms=None: 48 - int(reserve_sms),
    )
    monkeypatch.setattr(
        fused_indexer_mod,
        "_build_fused_indexer_kernel",
        lambda *_a, **_kw: SimpleNamespace(
            coop_merge_possible=True, coop_resident_blocks=1
        ),
    )
    with track_capture_min_compute_sms() as box_eager:
        fused_indexer_mod.run_fused_paged_indexer(
            q_bytes=q,
            weights=w,
            k_quant_bytes=kq,
            k_scales=ks,
            real_page_table=pt,
            seqlens=sl,
            num_heads=32,
            topk=512,
            out_indices=out_i,
            out_values=out_v,
            ctas_per_group=10,
            merge_threshold=0,
            pack_values=pv,
            pack_indices=pi,
            merge_state=st,
            merge_state_preinitialized=True,
            reserve_sms=4,
            launcher=None,
        )
    assert box_eager["min_compute_sms"] == 44


def test_mxfp4_runners_honor_reserve_sms(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_active_sms(monkeypatch, active_sms=48)
    monkeypatch.setattr(mxfp4_mod, "current_cuda_stream", lambda: 1234)
    monkeypatch.setattr(mxfp4_prep_mod, "current_cuda_stream", lambda: 1234)
    monkeypatch.setattr("b12x._lib.compiler.run_compiled", lambda *_a, **_kw: None)
    monkeypatch.setattr(mxfp4_prep_mod, "run_compiled", lambda *_a, **_kw: None)

    class _NoopDeviceCtx:
        def __init__(self, _dev):
            pass

        def __enter__(self):
            return None

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(torch.cuda, "device", _NoopDeviceCtx)

    # 1. _PreparedFusedMXFP4 direct runner (mxfp4.py).
    scratch_stub = SimpleNamespace(device=torch.device("cuda", 0))
    runner = mxfp4_mod._PreparedFusedMXFP4(
        launcher=object(),
        args=tuple(range(15)),
        scratch=(scratch_stub,),
        owners=(),
        rows=4,
        reset_launcher=None,
        reset_args=(),
        coop_required_sms=40,
        reserve_sms=4,
    )
    with track_capture_min_compute_sms() as box:
        runner()
    assert box["min_compute_sms"] == 44

    runner_over = mxfp4_mod._PreparedFusedMXFP4(
        launcher=object(),
        args=tuple(range(15)),
        scratch=(scratch_stub,),
        owners=(),
        rows=4,
        reset_launcher=None,
        reset_args=(),
        coop_required_sms=44,
        reserve_sms=6,
    )
    with pytest.raises(ValueError, match="requires 50 co-resident SMs"):
        runner_over()

    # 2. MXFP4PreparedState.run (_mxfp4_preparation.py).
    state = object.__new__(mxfp4_prep_mod.MXFP4PreparedState)
    state.caps = SimpleNamespace(
        device=torch.device("cuda", 0),
        max_q_rows=4,
        reserve_sms=4,
        candidate_topk_blocks=0,
    )
    state.hierarchical = None
    state.multiquery_dense = None
    state._fused_coop_ctas_per_group = 10
    state._fused_coop_resident_blocks = 1
    state.programs = SimpleNamespace(reset=None, fused=object(), sort=None)
    binding = SimpleNamespace(
        state=state, rows=4, args=tuple(range(15)), output_indices=None
    )

    with track_capture_min_compute_sms() as box_prep:
        state.run(binding)
    assert box_prep["min_compute_sms"] == 44

    state.caps = SimpleNamespace(
        device=torch.device("cuda", 0),
        max_q_rows=4,
        reserve_sms=10,
        candidate_topk_blocks=0,
    )
    with pytest.raises(ValueError, match="requires 50 co-resident SMs"):
        state.run(binding)


def test_w4a16_small_m_direct_and_micro_launch_honor_reserve_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_active_sms(monkeypatch, active_sms=48)
    monkeypatch.setattr(w4a16_direct_mod, "make_ptr", lambda *_a, **_kw: 0)
    monkeypatch.setattr(micro_kernel_mod, "make_ptr", lambda *_a, **_kw: 0)
    monkeypatch.setattr(micro_kernel_mod, "current_cuda_stream", lambda: 1234)
    monkeypatch.setattr(w4a16_direct_mod.cuda, "CUstream", lambda s: s)

    called = []
    stub_t = _FakeCudaTensor((1, 16), torch.bfloat16)
    stub_u8 = _FakeCudaTensor((1, 16), torch.uint8)
    stub_f32 = _FakeCudaTensor((1,), torch.float32)
    stub_i32 = _FakeCudaTensor((1,), torch.int32)

    launch_ok = _W4A16SmallMDirectLaunch(
        compiled=lambda *args: called.append(len(args)),
        grid_x=40,
        m=1,
        hidden_size=256,
        intermediate_size=256,
        num_experts=8,
        topk=2,
        activation="silu",
        fast_math=False,
        topk_ids_dtype=torch.int32,
        compile_time_phase=0,
        reserve_sms=4,
    )
    common_args = dict(
        a_input=stub_t,
        w13_u8=stub_u8,
        w13_scale_u8=stub_u8,
        w13_global_scale=stub_f32,
        w2_global_scale=stub_f32,
        inter_u32=stub_i32,
        w2_u8=stub_u8,
        w2_scale_u8=stub_u8,
        topk_ids=stub_i32,
        topk_weights=stub_f32,
        output=stub_t,
        barrier_count=stub_i32,
        barrier_epoch=stub_i32,
        m=1,
        hidden_size=256,
        intermediate_size=256,
        num_experts=8,
        topk=2,
        activation="silu",
        fast_math=False,
        scale_format="e4m3_k16",
        has_swiglu_limit=False,
        swiglu_limit_value=0.0,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w13",
        stream_int=1234,
    )
    with track_capture_min_compute_sms() as box:
        w4a16_direct_mod._w4a16_small_m_direct_launch_flat(
            **common_args, launcher=launch_ok
        )
    assert box["min_compute_sms"] == 44
    assert len(called) == 1

    launch_over = launch_ok._replace(grid_x=44, reserve_sms=6)
    with pytest.raises(ValueError, match="requires 50 co-resident SMs"):
        w4a16_direct_mod._w4a16_small_m_direct_launch_flat(
            **common_args, launcher=launch_over
        )

    # Non-cooperative split phase (compile_time_phase != 0) skips residency check.
    launch_split = launch_ok._replace(grid_x=64, reserve_sms=8, compile_time_phase=1)
    with track_capture_min_compute_sms() as box_split:
        w4a16_direct_mod._w4a16_small_m_direct_launch_flat(
            **common_args, launcher=launch_split
        )
    assert box_split["min_compute_sms"] == 0

    # MoEMicroKernelBackend.launch also honors reserve_sms.
    micro_called = []
    with track_capture_min_compute_sms() as box_micro:
        micro_kernel_mod.MoEMicroKernelBackend.launch(
            lambda *args: micro_called.append(len(args)),
            x=stub_t,
            w1_fp4=stub_u8,
            w1_blockscale=stub_u8,
            w1_alphas=stub_f32,
            a1_gscale=stub_f32,
            a2_gscale=stub_f32,
            inter_fp32=stub_f32,
            w2_fp4=stub_u8,
            w2_blockscale=stub_u8,
            w2_alphas=stub_f32,
            topk_ids=stub_i32,
            topk_weights=stub_f32,
            out=stub_t,
            barrier_count=stub_i32,
            barrier_epoch=stub_i32,
            m=1,
            grid_x=40,
            cooperative=True,
            reserve_sms=4,
        )
    assert box_micro["min_compute_sms"] == 44
    assert len(micro_called) == 1

    with pytest.raises(ValueError, match="requires 50 co-resident SMs"):
        micro_kernel_mod.MoEMicroKernelBackend.launch(
            lambda *args: None,
            x=stub_t,
            w1_fp4=stub_u8,
            w1_blockscale=stub_u8,
            w1_alphas=stub_f32,
            a1_gscale=stub_f32,
            a2_gscale=stub_f32,
            inter_fp32=stub_f32,
            w2_fp4=stub_u8,
            w2_blockscale=stub_u8,
            w2_alphas=stub_f32,
            topk_ids=stub_i32,
            topk_weights=stub_f32,
            out=stub_t,
            barrier_count=stub_i32,
            barrier_epoch=stub_i32,
            m=1,
            grid_x=44,
            cooperative=True,
            reserve_sms=6,
        )


def test_w4a16_small_m_direct_cache_reuses_entry_with_distinct_reserve_sms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equal eff_sms with distinct reserve_sms reuses the cached cubin via _replace."""
    compile_calls = []

    class _FakeKernel:
        def __init__(self, **_kwargs):
            self.grid_x = 0

        def configure(self, *_args, max_active_ctas: int, **_kwargs):
            self.grid_x = int(max_active_ctas)

    monkeypatch.setattr(
        w4a16_direct_mod, "MoEMicroKernelW4A16SmallMDirect", _FakeKernel
    )
    monkeypatch.setattr(w4a16_direct_mod, "make_ptr", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(
        w4a16_direct_mod.cute.runtime,
        "make_fake_compact_tensor",
        lambda *_args, **_kwargs: 0,
    )
    monkeypatch.setattr(w4a16_direct_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        w4a16_direct_mod,
        "b12x_compile",
        lambda *_args, **_kwargs: compile_calls.append(1) or object(),
    )
    monkeypatch.setattr(
        w4a16_direct_mod, "effective_cooperative_sms", lambda _dev, _res: 44
    )
    saved_cache = dict(w4a16_direct_mod._SMALL_M_DIRECT_CACHE)
    w4a16_direct_mod._SMALL_M_DIRECT_CACHE.clear()
    try:
        common = dict(
            m=1,
            hidden_size=256,
            intermediate_size=256,
            num_experts=8,
            topk=2,
            activation="silu",
            fast_math=False,
            topk_ids_dtype=torch.int32,
            device=None,
        )
        first = w4a16_direct_mod._compile_w4a16_small_m_direct(**common, reserve_sms=0)
        second = w4a16_direct_mod._compile_w4a16_small_m_direct(**common, reserve_sms=4)
        assert len(compile_calls) == 1
        assert first.compiled is second.compiled
        assert first.grid_x == 44 and second.grid_x == 44
        assert first.reserve_sms == 0
        assert second.reserve_sms == 4
    finally:
        w4a16_direct_mod._SMALL_M_DIRECT_CACHE.clear()
        w4a16_direct_mod._SMALL_M_DIRECT_CACHE.update(saved_cache)
