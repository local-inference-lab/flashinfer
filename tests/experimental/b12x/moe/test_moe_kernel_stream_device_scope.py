"""Multi-ordinal CUDA device and stream scoping tests for MoE kernel wrappers."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from tests.experimental.b12x.conftest import require_b12x


class _FakeStream:
    def __init__(self, handle: int) -> None:
        self.cuda_stream = handle

    def __int__(self) -> int:
        return self.cuda_stream

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _FakeStream):
            return self.cuda_stream == other.cuda_stream
        if isinstance(other, int):
            return self.cuda_stream == other
        return NotImplemented

    def __repr__(self) -> str:
        return f"_FakeStream({self.cuda_stream:#x})"


class _FakeStorage:
    def __init__(self, ptr: int, nbytes: int) -> None:
        self._ptr = ptr
        self._nbytes = nbytes

    def data_ptr(self) -> int:
        return self._ptr

    def nbytes(self) -> int:
        return self._nbytes


_DTYPE_BYTES = {
    torch.uint8: 1,
    torch.int8: 1,
    torch.int16: 2,
    torch.uint16: 2,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.int32: 4,
    torch.uint32: 4,
    torch.float32: 4,
    torch.int64: 8,
    torch.float64: 8,
}


class _FakeCudaTensor:
    """CPU-only stand-in for a CUDA tensor on an arbitrary ordinal."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        device: str | torch.device = "cuda:1",
        ptr: int = 0x10000,
    ) -> None:
        self.shape = tuple(int(dim) for dim in shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self._ptr = int(ptr)
        self._nbytes = self.numel() * self.element_size()
        self._storage = _FakeStorage(self._ptr, self._nbytes)
        self.zero_called_on_device: list[int] = []

    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def element_size(self) -> int:
        return _DTYPE_BYTES[self.dtype]

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def is_contiguous(self) -> bool:
        return True

    def contiguous(self) -> "_FakeCudaTensor":
        return self

    def data_ptr(self) -> int:
        return self._ptr

    def untyped_storage(self) -> _FakeStorage:
        return self._storage

    def stride(self) -> tuple[int, ...]:
        out: list[int] = []
        running = 1
        for dim in reversed(self.shape):
            out.append(running)
            running *= dim
        return tuple(reversed(out))

    def view(self, *args) -> "_FakeCudaTensor":
        if len(args) == 1 and isinstance(args[0], torch.dtype):
            new_dtype = args[0]
            new_es = torch.empty((), dtype=new_dtype).element_size()
            assert self._nbytes % new_es == 0
            return _FakeCudaTensor(
                (self._nbytes // new_es,), new_dtype, device=self.device, ptr=self._ptr
            )
        dims = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        if dims == (-1,):
            new_shape = (self.numel(),)
        else:
            known = 1
            neg_idx = None
            for idx, dim in enumerate(dims):
                if dim == -1:
                    neg_idx = idx
                else:
                    known *= int(dim)
            if neg_idx is not None:
                dims = tuple(
                    self.numel() // known if idx == neg_idx else int(dim)
                    for idx, dim in enumerate(dims)
                )
            new_shape = tuple(int(dim) for dim in dims)
        return _FakeCudaTensor(new_shape, self.dtype, device=self.device, ptr=self._ptr)

    def reshape(self, *args) -> "_FakeCudaTensor":
        return self.view(*args)

    def narrow(self, dim: int, start: int, length: int) -> "_FakeCudaTensor":
        assert dim == 0
        stride0 = self.stride()[0] if self.shape else 1
        new_shape = (int(length),) + self.shape[1:]
        return _FakeCudaTensor(
            new_shape,
            self.dtype,
            device=self.device,
            ptr=self._ptr + int(start) * stride0 * self.element_size(),
        )

    def __getitem__(self, item) -> "_FakeCudaTensor":
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            assert step == 1
            return self.narrow(0, start, max(stop - start, 0))
        raise TypeError(f"Unsupported slice {item!r}")

    def zero_(self) -> "_FakeCudaTensor":
        return self


class _CudaDeviceTracker:
    """Tracks ambient CUDA device, per-device streams, and capture state."""

    def __init__(
        self,
        *,
        initial_device: int = 0,
        streams: dict[int, int] | None = None,
        capturing: dict[int, bool] | None = None,
    ) -> None:
        self.active_device = initial_device
        self.streams = {0: 0x1000, 1: 0x2000} if streams is None else dict(streams)
        self.capturing = {0: False, 1: False} if capturing is None else dict(capturing)
        self.device_enters: list[int] = []
        self.stream_queries: list[tuple[int, object]] = []
        self.capture_queries: list[int] = []

    def _resolve(self, device) -> int:
        if device is None:
            return self.active_device
        if isinstance(device, int):
            return int(device)
        dev = torch.device(device)
        return self.active_device if dev.index is None else int(dev.index)

    @contextmanager
    def device_ctx(self, device):
        prev = self.active_device
        target = self._resolve(device)
        self.active_device = target
        self.device_enters.append(target)
        try:
            yield
        finally:
            self.active_device = prev

    def current_stream(self, device=None) -> _FakeStream:
        target = self._resolve(device)
        self.stream_queries.append((self.active_device, device))
        return _FakeStream(self.streams[target])

    def current_cuda_stream(self, device=None) -> _FakeStream:
        return self.current_stream(device)

    def is_capturing(self) -> bool:
        self.capture_queries.append(self.active_device)
        return bool(self.capturing[self.active_device])


def _install_tracker(monkeypatch: pytest.MonkeyPatch, **kwargs) -> _CudaDeviceTracker:
    import b12x._lib.utils.device as device_utils

    tracker = _CudaDeviceTracker(**kwargs)
    monkeypatch.setattr(torch.cuda, "device", tracker.device_ctx)
    monkeypatch.setattr(torch.cuda, "current_stream", tracker.current_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", tracker.is_capturing)
    monkeypatch.setattr(
        device_utils, "current_cuda_stream", tracker.current_cuda_stream
    )
    return tracker


def test_w4a16_prefill_a4_compile_and_run_scope_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x._lib.compiler as compiler_mod
    import b12x.moe._shared.kernels.w4a16.kernel.sum_launch as sum_launch_mod
    import b12x.moe._shared.kernels.w4a16.prefill_a4 as prefill_a4_mod
    import b12x.moe._shared.kernels.w4a16.route_pack as route_pack_mod

    tracker = _install_tracker(monkeypatch)

    compile_events: list[tuple[int, int]] = []

    def _fake_compile(_kernel, *args, **_kwargs):
        compile_events.append((tracker.active_device, int(args[-1])))
        return object()

    monkeypatch.setattr(compiler_mod, "compile", _fake_compile)
    monkeypatch.setattr(prefill_a4_mod, "_fake", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        prefill_a4_mod,
        "A4PackedQuantize",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(
        prefill_a4_mod,
        "A4PackedPrefillGemm",
        lambda **kwargs: SimpleNamespace(**kwargs),
    )

    prefill_a4_mod._compile_a4_kernels(
        hidden_size=256,
        intermediate_size=256,
        topk=2,
        fast_math=True,
        terms=1,
        warps=(4, 4),
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        block_m=16,
        ordinal=1,
    )
    assert tracker.active_device == 0
    assert compile_events == [(1, 0x2000), (1, 0x2000), (1, 0x2000)]

    launch_events: list[tuple[str, int, int]] = []

    def _make_launcher(name: str):
        def _launch(*args):
            launch_events.append((name, tracker.active_device, int(args[-1])))

        return _launch

    monkeypatch.setattr(
        prefill_a4_mod, "tensors_overlap", lambda *_args, **_kwargs: False
    )
    monkeypatch.setattr(
        prefill_a4_mod, "validate_prequant_a4_inputs", lambda **_kwargs: False
    )
    monkeypatch.setattr(
        route_pack_mod,
        "pack_topk_routes_by_expert",
        lambda *_args, **_kwargs: launch_events.append(
            (
                "route_pack",
                tracker.active_device,
                tracker.streams[tracker.active_device],
            )
        ),
    )
    monkeypatch.setattr(
        sum_launch_mod,
        "_w4a16_topk_sum_launch_flat",
        lambda *_args, **_kwargs: launch_events.append(
            ("topk_sum", tracker.active_device, int(_args[6]))
        ),
    )

    hidden = 256
    tokens = 2
    topk = 2
    dev = "cuda:1"
    a = _FakeCudaTensor((tokens, hidden), torch.bfloat16, device=dev, ptr=0x10000)
    x_q = _FakeCudaTensor((tokens, hidden // 8), torch.int32, device=dev, ptr=0x20000)
    x_sf = _FakeCudaTensor((tokens, hidden // 64), torch.int32, device=dev, ptr=0x30000)
    a1 = _FakeCudaTensor((1,), torch.float32, device=dev, ptr=0x40000)
    a2 = _FakeCudaTensor((1,), torch.float32, device=dev, ptr=0x50000)
    topk_weights = _FakeCudaTensor(
        (tokens, topk), torch.float32, device=dev, ptr=0x60000
    )
    topk_ids = _FakeCudaTensor((tokens, topk), torch.int32, device=dev, ptr=0x70000)
    output = _FakeCudaTensor((tokens, hidden), torch.bfloat16, device=dev, ptr=0x80000)
    cache13 = _FakeCudaTensor(
        (tokens * topk * hidden,), torch.bfloat16, device=dev, ptr=0x90000
    )

    launches = SimpleNamespace(
        hidden_size=hidden,
        intermediate_size=256,
        num_experts=4,
        topk=topk,
        block_m=16,
        terms=1,
        grid=8,
        fused_topk_sum=False,
        route_pack=SimpleNamespace(max_packed_routes=64, max_route_blocks=4),
        quant=_make_launcher("quant"),
        fc1=_make_launcher("fc1"),
        fc2=_make_launcher("fc2"),
        topk_sum={torch.int32: object()},
    )
    _, scratch_bytes = prefill_a4_mod._carve_layout(launches, tokens)
    cache2 = _FakeCudaTensor((scratch_bytes,), torch.uint8, device=dev, ptr=0x100000)
    prepared = SimpleNamespace(
        w13=_FakeCudaTensor((1024,), torch.int32, device=dev, ptr=0x200000),
        w2=_FakeCudaTensor((1024,), torch.int32, device=dev, ptr=0x210000),
        w13_scale=_FakeCudaTensor((1024,), torch.uint8, device=dev, ptr=0x220000),
        w2_scale=_FakeCudaTensor((1024,), torch.uint8, device=dev, ptr=0x230000),
        w13_global_scale=_FakeCudaTensor((4,), torch.float32, device=dev, ptr=0x240000),
        w2_global_scale=_FakeCudaTensor((4,), torch.float32, device=dev, ptr=0x250000),
    )

    prefill_a4_mod.run_w4a16_a4_quant(
        a, a1_gscale=a1, x_q=x_q, x_sf=x_sf, launches=launches
    )
    assert tracker.active_device == 0
    assert launch_events == [("quant", 1, 0x2000)]

    launch_events.clear()
    prefill_a4_mod.run_w4a16_a4_prefill(
        a,
        prepared,
        topk_weights,
        topk_ids,
        a1_gscale=a1,
        a2_gscale=a2,
        intermediate_cache13=cache13,
        intermediate_cache2=cache2,
        output=output,
        launches=launches,
    )
    assert tracker.active_device == 0
    assert launch_events == [
        ("route_pack", 1, 0x2000),
        ("quant", 1, 0x2000),
        ("fc1", 1, 0x2000),
        ("fc2", 1, 0x2000),
        ("topk_sum", 1, 0x2000),
    ]

    launch_events.clear()
    launches.fused_topk_sum = True
    prefill_a4_mod.run_w4a16_a4_prefill(
        a,
        prepared,
        topk_weights,
        topk_ids,
        a1_gscale=a1,
        a2_gscale=a2,
        intermediate_cache13=cache13,
        intermediate_cache2=cache2,
        output=output,
        launches=launches,
    )
    assert tracker.active_device == 0
    assert launch_events == [
        ("route_pack", 1, 0x2000),
        ("quant", 1, 0x2000),
        ("fc1", 1, 0x2000),
        ("fc2", 1, 0x2000),
    ]


def test_exl3_roofline_capture_check_and_run_scope_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.moe._shared.kernels.exl3_roofline_launch as exl3_mod

    tracker = _install_tracker(monkeypatch, capturing={0: False, 1: True})
    monkeypatch.setattr(exl3_mod, "current_cuda_stream", tracker.current_cuda_stream)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    monkeypatch.setattr(exl3_mod, "get_active_sm_count", lambda _dev, **_kw: 48)

    with pytest.raises(RuntimeError, match="cannot run during capture"):
        exl3_mod.compile_exl3_roofline_launches(
            hidden_size=512,
            intermediate_size=512,
            num_experts=4,
            top_k=2,
            capacity_tokens=4,
            trellis_bits=2,
            prefill_mode="a16",
            device=torch.device("cuda:1"),
        )
    assert tracker.capture_queries == [1]
    assert tracker.active_device == 0

    tracker.capturing = {0: True, 1: False}
    launch_events: list[tuple[str, int, int]] = []

    def _make_kernel(name: str):
        def _call(*args):
            launch_events.append((name, tracker.active_device, int(args[-1])))

        return _call

    dev = "cuda:1"
    a = _FakeCudaTensor((1, 512), torch.bfloat16, device=dev, ptr=0x10000)
    topk_weights = _FakeCudaTensor((1, 2), torch.float32, device=dev, ptr=0x20000)
    topk_ids = _FakeCudaTensor((1, 2), torch.int32, device=dev, ptr=0x30000)
    output = _FakeCudaTensor((1, 512), torch.bfloat16, device=dev, ptr=0x40000)
    launches = SimpleNamespace(
        hidden_size=512,
        intermediate_size=512,
        num_experts=4,
        top_k=2,
        sms=48,
        c_out_bf16=_make_kernel("c_out_bf16"),
        c_out_f32=_make_kernel("c_out_f32"),
        c_in_fp16=_make_kernel("c_in_fp16"),
        c_dec_fc1_m1=_make_kernel("c_dec_fc1_m1"),
        c_dec_act=_make_kernel("c_dec_act"),
        c_dec_fc2_m1=_make_kernel("c_dec_fc2_m1"),
        c_out_f32_bf16=_make_kernel("c_out_f32_bf16"),
        c_out_f32_f32=_make_kernel("c_out_f32_f32"),
    )
    buffers = SimpleNamespace(
        y_rot_bf16=_FakeCudaTensor((4, 512), torch.bfloat16, device=dev, ptr=0x50000),
        x_rot_f16=_FakeCudaTensor((4, 512), torch.float16, device=dev, ptr=0x60000),
        gate_suh=_FakeCudaTensor((512,), torch.float16, device=dev, ptr=0x70000),
        down_svh=_FakeCudaTensor((512,), torch.float16, device=dev, ptr=0x80000),
        a_scales=_FakeCudaTensor((4, 16), torch.float32, device=dev, ptr=0x90000),
        fc1_accum_f32=_FakeCudaTensor(
            (8 * 1024,), torch.float32, device=dev, ptr=0xA0000
        ),
        w13_u32=_FakeCudaTensor((1024,), torch.int32, device=dev, ptr=0xB0000),
        w2_u32=_FakeCudaTensor((1024,), torch.int32, device=dev, ptr=0xC0000),
        intermediate_u32=_FakeCudaTensor((1024,), torch.int32, device=dev, ptr=0xD0000),
        block_expert_ids=_FakeCudaTensor((8,), torch.int32, device=dev, ptr=0xE0000),
        packed_route_count=_FakeCudaTensor((1,), torch.int32, device=dev, ptr=0xF0000),
        direct_lut=_FakeCudaTensor((256,), torch.uint8, device=dev, ptr=0x100000),
        rot_f16=_FakeCudaTensor((512,), torch.float16, device=dev, ptr=0x110000),
        rot_u16=_FakeCudaTensor((512,), torch.uint16, device=dev, ptr=0x120000),
        sign_patterns=_FakeCudaTensor((64,), torch.uint32, device=dev, ptr=0x130000),
        sign_table=_FakeCudaTensor((64,), torch.uint32, device=dev, ptr=0x140000),
        packed_rot=_FakeCudaTensor((64,), torch.uint32, device=dev, ptr=0x150000),
    )

    exl3_mod.run_exl3_roofline_moe(
        a=a,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=output,
        launches=launches,
        buffers=buffers,
    )
    assert tracker.active_device == 0
    assert launch_events == [
        ("c_in_fp16", 1, 0x2000),
        ("c_dec_fc1_m1", 1, 0x2000),
        ("c_dec_act", 1, 0x2000),
        ("c_dec_fc2_m1", 1, 0x2000),
        ("c_out_f32_bf16", 1, 0x2000),
    ]


def test_nvfp4_prefill_direct_pool_prepare_and_wave_scope_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.moe._shared.kernels.nvfp4_prefill_direct_pool as pool_mod

    tracker = _install_tracker(monkeypatch)
    monkeypatch.setattr(pool_mod, "current_cuda_stream", tracker.current_cuda_stream)

    launch_events: list[tuple[str, int, int]] = []
    monkeypatch.setattr(
        pool_mod,
        "run_compiled",
        lambda kernel, args: launch_events.append(
            (str(kernel), tracker.active_device, int(args[-1]))
        ),
    )

    m, k, inter, top_k, num_experts, source_tile_m = 4, 256, 256, 2, 4, 64
    _, req_bytes, _, _ = pool_mod.nvfp4_prefill_direct_pool_scratch_layout(
        m, k, inter, top_k, num_experts, source_tile_m
    )
    dev = "cuda:1"
    a = _FakeCudaTensor((m, k), torch.bfloat16, device=dev, ptr=0x10000)
    topk_ids = _FakeCudaTensor((m, top_k), torch.int32, device=dev, ptr=0x20000)
    topk_weights = _FakeCudaTensor((m, top_k), torch.float32, device=dev, ptr=0x30000)
    a1_gscale = _FakeCudaTensor((1,), torch.float32, device=dev, ptr=0x40000)
    scratch = _FakeCudaTensor((req_bytes,), torch.uint8, device=dev, ptr=0x100000)
    expert_tile_base = _FakeCudaTensor(
        (num_experts + 1,), torch.int32, device=dev, ptr=0x200000
    )
    output = _FakeCudaTensor((m, k), torch.bfloat16, device=dev, ptr=0x300000)

    prepare_bundle = pool_mod._Nvfp4PrefillDirectPoolPrepareBundle(
        ("k_zero", "k_cnt", "k_pfx", "k_tasks", "k_pack"),
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        source_tile_m=source_tile_m,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        share_a1_gscale=True,
        fast_math=True,
        has_valid_tokens=False,
        device_ordinal=1,
    )
    pool_mod.launch_nvfp4_prefill_direct_pool_prepare(
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        a1_gscale=a1_gscale,
        scratch=scratch,
        expert_tile_base=expert_tile_base,
        output=output,
        num_experts=num_experts,
        inter=inter,
        source_tile_m=source_tile_m,
        share_a1_gscale=True,
        fast_math=True,
        compiled=prepare_bundle,
    )
    assert tracker.active_device == 0
    assert launch_events == [
        ("k_zero", 1, 0x2000),
        ("k_cnt", 1, 0x2000),
        ("k_pfx", 1, 0x2000),
        ("k_tasks", 1, 0x2000),
        ("k_pack", 1, 0x2000),
    ]

    launch_events.clear()
    device_pool = _FakeCudaTensor((4096,), torch.uint8, device=dev, ptr=0x400000)
    slot_map = _FakeCudaTensor((num_experts,), torch.int32, device=dev, ptr=0x500000)
    active_flag = _FakeCudaTensor((1,), torch.int32, device=dev, ptr=0x510000)
    w1_alphas = _FakeCudaTensor((num_experts,), torch.float32, device=dev, ptr=0x520000)
    a2_gscale = _FakeCudaTensor((1,), torch.float32, device=dev, ptr=0x530000)
    w2_alphas = _FakeCudaTensor((num_experts,), torch.float32, device=dev, ptr=0x540000)
    wave_bundle = pool_mod._Nvfp4PrefillDirectPoolWaveBundle(
        ("k_p1", "k_p2"),
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        w13_layout="gate_up",
        source_tile_m=source_tile_m,
        per_expert_a2=False,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        fast_math=True,
        csf_inline_scales=False,
        device_ordinal=1,
    )
    pool_mod.launch_nvfp4_prefill_direct_pool_wave(
        device_pool=device_pool,
        expert_tile_base=expert_tile_base,
        slot_map=slot_map,
        active_flag=active_flag,
        w1_alphas=w1_alphas,
        a2_gscale=a2_gscale,
        w2_alphas=w2_alphas,
        scratch=scratch,
        output=output,
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        slab_bytes=1024,
        off_w1=0,
        off_w1s=256,
        off_w2=512,
        off_w2s=768,
        w13_layout="gate_up",
        source_tile_m=source_tile_m,
        fast_math=True,
        max_active_clusters=8,
        compiled=wave_bundle,
    )
    assert tracker.active_device == 0
    assert launch_events == [
        ("k_p1", 1, 0x2000),
        ("k_p2", 1, 0x2000),
    ]


def test_trellis_materialize_compile_and_launch_scope_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.moe._shared.kernels.trellis_materialize as mat_mod

    tracker = _install_tracker(monkeypatch)
    monkeypatch.setattr(mat_mod, "current_cuda_stream", tracker.current_cuda_stream)
    monkeypatch.setattr(mat_mod, "_cute_tensor", lambda tensor, _dtype: tensor)
    monkeypatch.setattr(
        mat_mod,
        "lut_e4m3_value_table",
        lambda device: _FakeCudaTensor((256,), torch.uint8, device=device, ptr=0x90000),
    )

    events: list[tuple[str, int, int]] = []
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, dtype=torch.float32, device="cpu": _FakeCudaTensor(
            shape, dtype, device=device
        ),
    )
    monkeypatch.setattr(
        torch,
        "empty_like",
        lambda tensor: _FakeCudaTensor(
            tensor.shape, tensor.dtype, device=tensor.device
        ),
    )
    monkeypatch.setattr(
        mat_mod,
        "b12x_compile",
        lambda _mat, *args, **_kwargs: events.append(
            ("compile", tracker.active_device, int(args[-1]))
        ),
    )
    fake_materializer = SimpleNamespace(
        experts=2,
        source_matrices=2,
        k16=8,
        source_n16=8,
        logical_n=128,
        k=128,
        bits=4,
        scale_k_banks=1,
        __cache_key__=(2, 128, 128, 4, "k", False),
    )
    mat_mod._compile_materializer(fake_materializer, device=torch.device("cuda:1"))
    assert tracker.active_device == 0
    assert events == [("compile", 1, 0x2000)]

    events.clear()
    dev = "cuda:1"
    packed = _FakeCudaTensor((2, 128, 32), torch.int16, device=dev, ptr=0x10000)
    suh = _FakeCudaTensor((1, 2, 128), torch.float16, device=dev, ptr=0x20000)
    svh = _FakeCudaTensor((2, 128), torch.float16, device=dev, ptr=0x30000)
    signs_k = _FakeCudaTensor((1, 2, 128), torch.float16, device=dev, ptr=0x40000)
    signs_n = _FakeCudaTensor((2, 128), torch.float16, device=dev, ptr=0x50000)
    output = _FakeCudaTensor((256, 128), torch.bfloat16, device=dev, ptr=0x60000)

    def _compiled(*args):
        events.append(("launch", tracker.active_device, int(args[-1])))

    mat_mod.materialize_intermediate_hadamard_uniform(
        _compiled,
        packed=packed,
        suh=suh,
        svh=svh,
        signs_k=signs_k,
        signs_n=signs_n,
        output=output,
    )
    assert tracker.active_device == 0
    assert events == [("launch", 1, 0x2000)]


def test_trellismx_boundary_and_smallm_scope_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cutlass.cute.runtime as cute_runtime

    import b12x.moe._shared.kernels.trellismx_boundary_fused as fused_mod
    import b12x.moe._shared.kernels.trellismx_smallm as smallm_mod

    tracker = _install_tracker(monkeypatch)
    events: list[tuple[str, int, int]] = []

    def _make_compiled(name: str):
        def _call(*args):
            events.append((name, tracker.active_device, int(args[-1])))

        return _call

    monkeypatch.setattr(
        fused_mod,
        "_compile_input",
        lambda _h, mode, _m, _dev: _make_compiled(f"in_{mode}"),
    )
    monkeypatch.setattr(
        fused_mod,
        "_compile_output",
        lambda _h, _m, _dev, _dt, **_kw: _make_compiled("out"),
    )

    dev = "cuda:1"
    hidden = 512
    m = 2
    x_bf16 = _FakeCudaTensor((m, hidden), torch.bfloat16, device=dev, ptr=0x10000)
    suh = _FakeCudaTensor((hidden,), torch.float16, device=dev, ptr=0x20000)
    out_payload = _FakeCudaTensor((m, hidden), torch.uint8, device=dev, ptr=0x30000)
    out_scales = _FakeCudaTensor(
        (m, hidden // 32), torch.uint8, device=dev, ptr=0x40000
    )
    out_fp16 = _FakeCudaTensor((m, hidden), torch.float16, device=dev, ptr=0x50000)
    out_bf16 = _FakeCudaTensor((m, hidden), torch.bfloat16, device=dev, ptr=0x60000)

    fused_mod.fused_input_boundary_quantized(
        x_bf16,
        suh,
        hidden_size=hidden,
        out_payload=out_payload,
        out_scales=out_scales,
    )
    assert tracker.active_device == 0

    fused_mod.fused_input_boundary_fp16(x_bf16, suh, hidden_size=hidden, out=out_fp16)
    assert tracker.active_device == 0

    fused_mod.fused_output_stage(x_bf16, suh, hidden_size=hidden, out=out_bf16)
    assert tracker.active_device == 0

    monkeypatch.setattr(
        cute_runtime, "from_dlpack", lambda tensor, assumed_align=16: tensor
    )
    plan = SimpleNamespace(
        hidden_size=hidden,
        gate_up_suh=suh,
        boundary_compiled={m: _make_compiled("smallm_boundary")},
    )
    scratch = SimpleNamespace(
        boundary_payload=out_payload,
        boundary_scales=out_scales,
        x_fp16=out_fp16,
    )
    smallm_mod._run_input_boundary(plan, scratch, x_bf16, m)
    assert tracker.active_device == 0
    assert events == [
        ("in_e4m3", 1, 0x2000),
        ("in_fp16", 1, 0x2000),
        ("out", 1, 0x2000),
        ("smallm_boundary", 1, 0x2000),
    ]


def test_w4a16_route_pack_workspace_slice_checks_capture_on_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.moe._shared.kernels.w4a16.route_pack as route_pack_mod

    tracker = _install_tracker(monkeypatch, capturing={0: True, 1: False})
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, dtype=torch.int32, device="cpu": _FakeCudaTensor(
            shape, dtype, device=device
        ),
    )

    buf = route_pack_mod._workspace_slice(
        None,
        name="expert_counts",
        elements=8,
        dtype=torch.int32,
        device=torch.device("cuda:1"),
    )
    assert buf.device == torch.device("cuda:1")
    assert tracker.capture_queries == [1]
    assert tracker.active_device == 0

    tracker.capturing = {0: False, 1: True}
    with pytest.raises(RuntimeError, match="not initialized for CUDA graph capture"):
        route_pack_mod._workspace_slice(
            None,
            name="expert_counts",
            elements=8,
            dtype=torch.int32,
            device=torch.device("cuda:1"),
        )
    assert tracker.capture_queries == [1, 1]
    assert tracker.active_device == 0

    tracker.capture_queries.clear()
    cpu_buf = route_pack_mod._workspace_slice(
        None,
        name="expert_counts",
        elements=8,
        dtype=torch.int32,
        device=torch.device("cpu"),
    )
    assert cpu_buf.device == torch.device("cpu")
    assert tracker.capture_queries == []


def test_trellismx_fused_boundary_non_default_stream_cuda_smoke() -> None:
    device = require_b12x()
    from b12x.moe._shared.kernels.trellismx_boundary import (
        h128_normalized,
        h512_normalized,
        input_boundary,
    )
    from b12x.moe._shared.kernels.trellismx_boundary_fused import (
        fused_input_boundary_fp16,
        fused_output_stage,
    )

    torch.manual_seed(0)
    hidden = 512
    m = 4
    x = torch.randn((m, hidden), dtype=torch.bfloat16, device=device)
    suh = torch.where(torch.randint(0, 2, (hidden,), device=device) == 0, 1.0, -1.0).to(
        torch.float16
    )
    svh = torch.where(torch.randint(0, 2, (hidden,), device=device) == 0, 1.0, -1.0).to(
        torch.float16
    )
    out_in = torch.empty((m, hidden), dtype=torch.float16, device=device)
    out_stage = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        fused_input_boundary_fp16(x, suh, hidden_size=hidden, out=out_in)
        fused_output_stage(x, svh, hidden_size=hidden, out=out_stage)
    stream.synchronize()

    ref_in = input_boundary(x.cpu(), suh.cpu(), hidden_size=hidden).to(torch.float16)
    ref_stage = h512_normalized(
        h128_normalized(x.cpu().to(torch.float32)) * svh.cpu().to(torch.float32)
    ).to(torch.bfloat16)
    torch.testing.assert_close(out_in.cpu(), ref_in, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_stage.cpu(), ref_stage, atol=3e-2, rtol=3e-2)
