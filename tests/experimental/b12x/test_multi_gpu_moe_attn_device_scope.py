"""Multi-GPU CUDA device, stream, and capture scoping tests for MoE, attention, and interleaved top-K wrappers."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed torch.Tensor subclass reporting an explicit CUDA device."""

    _fake_device: torch.device

    @staticmethod
    def from_cpu(tensor: torch.Tensor, device: torch.device) -> "_FakeCudaTensor":
        sub = torch.Tensor._make_subclass(_FakeCudaTensor, tensor)
        sub._fake_device = torch.device(device)
        return sub

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        return self._fake_device

    @property
    def is_cuda(self) -> bool:
        return self._fake_device.type == "cuda"

    def view(self, *args, **kwargs):  # type: ignore[override]
        out = torch.Tensor.as_subclass(self, torch.Tensor).view(*args, **kwargs)
        return _FakeCudaTensor.from_cpu(out, self._fake_device)

    def as_strided(self, *args, **kwargs):  # type: ignore[override]
        out = torch.Tensor.as_subclass(self, torch.Tensor).as_strided(*args, **kwargs)
        return _FakeCudaTensor.from_cpu(out, self._fake_device)

    def contiguous(self, *args, **kwargs):  # type: ignore[override]
        out = torch.Tensor.as_subclass(self, torch.Tensor).contiguous(*args, **kwargs)
        return _FakeCudaTensor.from_cpu(out, self._fake_device)

    @property
    def T(self):  # type: ignore[override]
        out = torch.Tensor.as_subclass(self, torch.Tensor).T
        return _FakeCudaTensor.from_cpu(out, self._fake_device)


def _aligned_fake(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> _FakeCudaTensor:
    numel = 1
    for dim in shape:
        numel *= dim
    nbytes = max(numel * dtype.itemsize, 16)
    raw = torch.zeros(nbytes + 32, dtype=torch.uint8)
    off = (-raw.data_ptr()) % 16
    buf = raw[off : off + nbytes].view(dtype)[:numel].reshape(shape)
    return _FakeCudaTensor.from_cpu(buf, device)


def _install_two_ordinal_env(
    monkeypatch: pytest.MonkeyPatch,
    *modules,
    capturing_by_ordinal: dict[int, bool] | None = None,
):
    """Simulate two CUDA ordinals (ambient GPU 0 vs target GPU 1)."""
    active = [0]
    capturing = dict(capturing_by_ordinal or {0: False, 1: False})
    streams = {0: 0xAAA0, 1: 0xBBB1}
    capture_queries: list[int] = []

    @contextmanager
    def fake_device(dev):
        prev = active[0]
        if isinstance(dev, int):
            active[0] = dev
        else:
            d = torch.device(dev)
            active[0] = active[0] if d.index is None else int(d.index)
        try:
            yield
        finally:
            active[0] = prev

    def fake_is_capturing() -> bool:
        capture_queries.append(active[0])
        return bool(capturing[active[0]])

    def fake_current_cuda_stream():
        return streams[active[0]]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active[0])
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake_is_capturing)
    for mod in modules:
        if hasattr(mod, "current_cuda_stream"):
            monkeypatch.setattr(mod, "current_cuda_stream", fake_current_cuda_stream)
    return active, capturing, streams, capture_queries


def test_fused_moe_combine_norm_scopes_capture_compile_and_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe import _fused_moe_combine_norm as mod

    active, capturing, streams, capture_queries = _install_two_ordinal_env(
        monkeypatch, mod, capturing_by_ordinal={0: True, 1: False}
    )
    compile_events: list[tuple[int, int]] = []
    launch_events: list[tuple[int, int]] = []

    def fake_compile(_entry, *args, **_kwargs):
        compile_events.append((active[0], int(args[-1])))
        return SimpleNamespace(__b12x_programs__=())

    def fake_run_compiled(_compiled, args):
        launch_events.append((active[0], int(args[-1])))

    monkeypatch.setattr(mod, "is_supported", lambda _dev=None: True)
    monkeypatch.setattr(mod, "compile_cute", fake_compile)
    monkeypatch.setattr(mod, "run_compiled", fake_run_compiled)

    dev1 = torch.device("cuda", 1)
    kernel = mod.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
    key = (False, False, 8, 2, None, str(torch.bfloat16), True, False, 8)
    cache_key = (1, key)

    with mod._LOCK:
        mod._CACHE.pop(cache_key, None)
        mod._WARMED.pop(cache_key, None)

    try:
        experts = _aligned_fake((4, 8), torch.bfloat16, dev1)
        indices = _aligned_fake((2, 2), torch.int32, dev1)
        weights = _aligned_fake((2, 2), torch.float32, dev1)
        out = _aligned_fake((2, 8), torch.bfloat16, dev1)

        # Ambient GPU 0 is capturing, target GPU 1 is NOT capturing -> compiles & launches on GPU 1.
        kernel.run(experts, indices, weights, out)
        assert active[0] == 0
        assert capture_queries == [1]
        assert compile_events == [(1, streams[1])]
        assert launch_events == [(1, streams[1])]

        # Ambient GPU 0 is NOT capturing, target GPU 1 IS capturing (cold cache) -> raises.
        with mod._LOCK:
            mod._CACHE.pop(cache_key, None)
            mod._WARMED.pop(cache_key, None)
        capturing[0] = False
        capturing[1] = True
        capture_queries.clear()
        with pytest.raises(RuntimeError, match="before graph capture"):
            kernel.run(experts, indices, weights, out)
        assert capture_queries == [1]
        assert active[0] == 0
    finally:
        with mod._LOCK:
            mod._CACHE.pop(cache_key, None)
            mod._WARMED.pop(cache_key, None)


def test_w4a16_get_c_tmp_scopes_capture_check_and_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe._shared.kernels.w4a16.kernel import buffers

    active, capturing, _streams, capture_queries = _install_two_ordinal_env(
        monkeypatch, capturing_by_ordinal={0: True, 1: False}
    )
    alloc_events: list[tuple[int, torch.device, tuple[int, ...]]] = []

    def fake_empty(shape, *, dtype, device):
        alloc_events.append((active[0], torch.device(device), tuple(shape)))
        return _FakeCudaTensor.from_cpu(torch.zeros(shape, dtype=dtype), device)

    monkeypatch.setattr(torch, "empty", fake_empty)
    dev1 = torch.device("cuda", 1)

    # Ambient GPU 0 is capturing, target GPU 1 is NOT capturing -> allocates under GPU 1 context.
    buf = buffers._get_c_tmp(16, device=dev1)
    assert buf.device == dev1
    assert capture_queries == [1]
    assert alloc_events == [(1, dev1, (16,))]
    assert active[0] == 0

    # Ambient GPU 0 is NOT capturing, target GPU 1 IS capturing -> raises.
    capturing[0] = False
    capturing[1] = True
    capture_queries.clear()
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        buffers._get_c_tmp(16, device=dev1)
    assert capture_queries == [1]
    assert active[0] == 0

    # Sibling _rot_scales_dummy also scopes get_device_constant capture checks to device.
    from b12x._lib.device_constants import clear_device_constants

    sync_events: list[tuple[int, torch.device]] = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: SimpleNamespace(
            synchronize=lambda: sync_events.append(
                (active[0], torch.device(dev) if dev is not None else dev1)
            )
        ),
    )

    clear_device_constants(name=buffers._ROT_SCALES_DUMMY_CONSTANT)
    try:
        capturing[0] = True
        capturing[1] = False
        capture_queries.clear()
        rot_dummy = buffers._rot_scales_dummy(dev1)
        assert rot_dummy.device == dev1
        assert capture_queries and all(q == 1 for q in capture_queries)
        assert sync_events == [(1, dev1)]
        assert active[0] == 0

        clear_device_constants(name=buffers._ROT_SCALES_DUMMY_CONSTANT)
        capturing[0] = False
        capturing[1] = True
        capture_queries.clear()
        with pytest.raises(
            RuntimeError, match="not initialized for CUDA graph capture"
        ):
            buffers._rot_scales_dummy(dev1)
        assert capture_queries == [1]
        assert active[0] == 0
    finally:
        clear_device_constants(name=buffers._ROT_SCALES_DUMMY_CONSTANT)


def test_isoindex_gauge_scopes_capture_check_and_stays_cutlass_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.attention.isoindex import reference

    active, capturing, _streams, capture_queries = _install_two_ordinal_env(
        monkeypatch, capturing_by_ordinal={0: True, 1: False}
    )
    dev1 = torch.device("cuda", 1)

    def _make_tensors(asymmetric: bool):
        mat = torch.eye(64, dtype=torch.float32)
        if asymmetric:
            mat[0, 1] = 1.0
        raw = torch.zeros(64 * 64 * 4 + 32, dtype=torch.uint8)
        off = (-raw.data_ptr()) % 16
        aligned = raw[off : off + 64 * 64 * 4].view(torch.float32).reshape(64, 64)
        aligned.copy_(mat)
        return dict(
            mu_k_nope=_aligned_fake((64,), torch.float32, dev1),
            gq_rope=_aligned_fake((64,), torch.float32, dev1),
            gk_rope=_aligned_fake((64,), torch.float32, dev1),
            GQ_nope=_FakeCudaTensor.from_cpu(aligned, dev1),
            GK_nope=_FakeCudaTensor.from_cpu(aligned.clone(), dev1),
            rad128=_aligned_fake((128,), torch.float32, dev1),
        )

    # Ambient GPU 0 is capturing, target GPU 1 is NOT capturing -> symmetry check MUST run on GPU 1.
    with pytest.raises(ValueError, match="bitwise symmetric"):
        reference.IsoIndexGauge(**_make_tensors(asymmetric=True))
    assert capture_queries == [1]
    assert active[0] == 0

    # Ambient GPU 0 is NOT capturing, target GPU 1 IS capturing -> symmetry check is skipped (no host sync).
    capturing[0] = False
    capturing[1] = True
    capture_queries.clear()
    gauge = reference.IsoIndexGauge(**_make_tensors(asymmetric=True))
    assert gauge.GQ_nope.device == dev1
    assert capture_queries == [1]
    assert active[0] == 0

    # Verify isoindex/reference.py remains pure-PyTorch (CUTLASS- and Triton-free).
    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{repo_root}:{repo_root / 'flashinfer/experimental/b12x/_compat'}"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.modules['cutlass'] = None; "
                "sys.modules['triton'] = None; "
                "import b12x.attention.isoindex.reference as r; "
                "assert hasattr(r, 'IsoIndexGauge')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_window_contract_scopes_attention_and_stage_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.attention.paged import _window_contract as mod

    active, _capturing, streams, _capture_queries = _install_two_ordinal_env(
        monkeypatch, mod
    )
    launch_events: list[tuple[object, int, int]] = []

    def fake_run_compiled(program, args):
        launch_events.append((program, active[0], int(args[-1])))

    monkeypatch.setattr(mod, "run_compiled", fake_run_compiled)

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    q1 = _aligned_fake((2, 4, 64), torch.bfloat16, dev1)
    k1 = _aligned_fake((2, 2, 64), torch.bfloat16, dev1)
    v1 = _aligned_fake((2, 2, 64), torch.bfloat16, dev1)
    hk1 = _aligned_fake((4, 8, 2, 64), torch.bfloat16, dev1)
    hv1 = _aligned_fake((4, 8, 2, 64), torch.bfloat16, dev1)
    req1 = _aligned_fake((2,), torch.int64, dev1)
    pos1 = _aligned_fake((2,), torch.int64, dev1)
    starts1 = _aligned_fake((2,), torch.int64, dev1)
    begins1 = _aligned_fake((2,), torch.int32, dev1)
    states1 = _aligned_fake((2,), torch.int64, dev1)
    out1 = _aligned_fake((2, 4, 64), torch.bfloat16, dev1)
    desc1 = _aligned_fake((1,), torch.float32, dev1)
    scratch1 = _aligned_fake((2 * 2 * 4 * 64 + 16,), torch.float32, dev1).view(
        torch.uint8
    )

    mod.run_window_attention(
        {"attention": "attn_prog", "merge": "merge_prog"},
        splits=2,
        query=q1,
        key=k1,
        value=v1,
        history_key=hk1,
        history_value=hv1,
        requests=req1,
        positions=pos1,
        starts=starts1,
        begins=begins1,
        states=states1,
        output=out1,
        output_gate=None,
        descale=desc1,
        scratch=scratch1,
    )
    assert launch_events == [
        ("attn_prog", 1, streams[1]),
        ("merge_prog", 1, streams[1]),
    ]
    assert active[0] == 0

    # Reject cross-device operand.
    bad_out = _aligned_fake((2, 4, 64), torch.bfloat16, dev0)
    with pytest.raises(ValueError, match="output must be on cuda:1"):
        mod.run_window_attention(
            {"attention": "attn_prog"},
            splits=1,
            query=q1,
            key=k1,
            value=v1,
            history_key=hk1,
            history_value=hv1,
            requests=req1,
            positions=pos1,
            starts=starts1,
            begins=begins1,
            states=states1,
            output=bad_out,
            output_gate=None,
            descale=desc1,
            scratch=scratch1,
        )

    # Reject mixed CPU anchor + CUDA operand symmetrically.
    cpu_q = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="key must be on cpu"):
        mod.run_window_attention(
            {"attention": "attn_prog"},
            splits=1,
            query=cpu_q,
            key=k1,
            value=v1,
            history_key=hk1,
            history_value=hv1,
            requests=req1,
            positions=pos1,
            starts=starts1,
            begins=begins1,
            states=states1,
            output=out1,
            output_gate=None,
            descale=desc1,
            scratch=scratch1,
        )

    # run_window_stage scopes to arguments[0].device and rejects cross-device arguments.
    import cutlass.cute.runtime as cute_runtime

    class _FakeDlpack:
        element_type = None

        def mark_layout_dynamic(self, leading_dim=0):
            return self

    monkeypatch.setattr(
        cute_runtime, "from_dlpack", lambda _t, assumed_align=4: _FakeDlpack()
    )
    stage_args = (
        hk1,
        hv1,
        k1,
        v1,
        _aligned_fake((4, 8, 2, 64), torch.uint8, dev1),
        _aligned_fake((4, 8, 2, 64), torch.uint8, dev1),
        req1,
        pos1,
        begins1,
        begins1,
        begins1,
    )
    launch_events.clear()
    mod.run_window_stage("stage_prog", stage_args, history_dtype="bfloat16")
    assert launch_events == [("stage_prog", 1, streams[1])]
    assert active[0] == 0

    bad_stage_args = (*stage_args[:-1], _aligned_fake((2,), torch.int32, dev0))
    with pytest.raises(ValueError, match="argument\\[10\\] must be on cuda:1"):
        mod.run_window_stage("stage_prog", bad_stage_args, history_dtype="bfloat16")

    cpu_anchor_stage_args = (
        torch.zeros((4, 8, 2, 64), dtype=torch.bfloat16),
        *stage_args[1:],
    )
    with pytest.raises(ValueError, match="argument\\[1\\] must be on cpu"):
        mod.run_window_stage(
            "stage_prog", cpu_anchor_stage_args, history_dtype="bfloat16"
        )


def test_contiguous_attention_scopes_compile_and_forward_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib.device_constants import clear_device_constants
    from b12x.attention._shared.contiguous import api

    active, capturing, streams, capture_queries = _install_two_ordinal_env(
        monkeypatch, api, capturing_by_ordinal={0: True, 1: False}
    )
    compile_events: list[tuple[int, int]] = []
    launch_events: list[tuple[int, int]] = []
    sync_events: list[tuple[int, torch.device]] = []

    def fake_compile(_launch, *args, **_kwargs):
        compile_events.append((active[0], int(args[-1])))

        def raw(*call_args):
            launch_events.append((active[0], int(call_args[-1])))

        return raw

    def fake_empty(shape, *, dtype=torch.float32, device=None):
        if device is not None and torch.device(device).type == "cuda":
            return _FakeCudaTensor.from_cpu(
                torch.zeros(shape, dtype=dtype), torch.device(device)
            )
        return torch.zeros(shape, dtype=dtype)

    monkeypatch.setattr(api, "b12x_compile", fake_compile)
    monkeypatch.setattr(api, "get_l2_cache_size", lambda _dev=None: 24 << 20)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: SimpleNamespace(
            synchronize=lambda: sync_events.append(
                (
                    active[0],
                    torch.device(dev)
                    if dev is not None
                    else torch.device("cuda", active[0]),
                )
            )
        ),
    )

    dev1 = torch.device("cuda", 1)

    api.clear_attention_caches()
    clear_device_constants(name=api._ATTENTION_SINK_PLACEHOLDER_NAME)
    try:
        with pytest.raises(ValueError, match="non-negative integer device_index"):
            api._compile_attention(
                (1, 16, 4, 64),
                (1, 16, 4, 64),
                (1, 16, 4, 64),
                torch.bfloat16,
                False,
                -1,
                -1,
                False,
                128,
                128,
                device_index=1.5,  # type: ignore[arg-type]
            )
        # 1. Contiguous forward: _get_attention_plan compiles on GPU 1, forward materializes
        # real _attention_sink_placeholder(1) and launches on GPU 1 while ambient GPU 0 is capturing.
        plan0 = api._get_attention_plan(
            (1, 16, 4, 64),
            (1, 16, 4, 64),
            (1, 16, 4, 64),
            0,
            torch.bfloat16,
            False,
            -1,
            -1,
            False,
            128,
            128,
        )
        plan1 = api._get_attention_plan(
            (1, 16, 4, 64),
            (1, 16, 4, 64),
            (1, 16, 4, 64),
            1,
            torch.bfloat16,
            False,
            -1,
            -1,
            False,
            128,
            128,
        )
        assert plan0.compiled is not plan1.compiled
        assert compile_events == [(0, streams[0]), (1, streams[1])]
        assert active[0] == 0

        # Direct _compile_attention calls without explicit device_index (used by
        # attention/varlen/_preparation.py) also key by active CUDA ordinal.
        compile_events.clear()
        with torch.cuda.device(0):
            direct0 = api._compile_attention(
                (1, 32, 4, 64),
                (1, 32, 4, 64),
                (1, 32, 4, 64),
                torch.bfloat16,
                False,
                -1,
                -1,
                False,
                128,
                128,
            )
        with torch.cuda.device(1):
            direct1 = api._compile_attention(
                (1, 32, 4, 64),
                (1, 32, 4, 64),
                (1, 32, 4, 64),
                torch.bfloat16,
                False,
                -1,
                -1,
                False,
                128,
                128,
            )
        assert direct0 is not direct1
        assert compile_events == [(0, streams[0]), (1, streams[1])]
        assert active[0] == 0

        q1 = _aligned_fake((1, 16, 4, 64), torch.bfloat16, dev1)
        k1 = _aligned_fake((1, 16, 4, 64), torch.bfloat16, dev1)
        v1 = _aligned_fake((1, 16, 4, 64), torch.bfloat16, dev1)
        out1 = _aligned_fake((1, 16, 4, 64), torch.bfloat16, dev1)
        lse1 = _aligned_fake((1, 4, 16), torch.float32, dev1)
        binding = api.AttentionBinding(
            q=q1,
            k=k1,
            v=v1,
            output=out1,
            lse=lse1,
            plan=plan1,
            softmax_scale=0.125,
            attention_sink_bias=None,
        )
        capture_queries.clear()
        api.b12x_attention_forward(binding=binding)
        assert launch_events == [(1, streams[1])]
        assert capture_queries and all(q == 1 for q in capture_queries)
        assert sync_events == [(1, dev1)]
        assert active[0] == 0

        # Opposite capture polarity: ambient GPU 0 idle, target GPU 1 capturing -> cold sink raises.
        clear_device_constants(name=api._ATTENTION_SINK_PLACEHOLDER_NAME)
        capturing[0] = False
        capturing[1] = True
        capture_queries.clear()
        with pytest.raises(
            RuntimeError, match="not initialized for CUDA graph capture"
        ):
            api.b12x_attention_forward(binding=binding)
        assert capture_queries == [1]
        assert active[0] == 0

        # Restore ambient-capturing / GPU-1-idle for varlen forward test.
        capturing[0] = True
        capturing[1] = False
        clear_device_constants(name=api._ATTENTION_SINK_PLACEHOLDER_NAME)
        sync_events.clear()

        # 2. Varlen forward: _get_varlen_attention_plan compiles on GPU 1, forward runs on GPU 1.
        compile_events.clear()
        launch_events.clear()
        vplan1 = api._get_varlen_attention_plan(
            (16, 4, 64),
            (16, 4, 64),
            (16, 4, 64),
            (2,),
            (2,),
            1,
            torch.bfloat16,
            False,
            -1,
            -1,
            False,
            16,
            16,
            128,
            128,
        )
        assert compile_events == [(1, streams[1])]
        assert active[0] == 0

        vq1 = _aligned_fake((16, 4, 64), torch.bfloat16, dev1)
        vk1 = _aligned_fake((16, 4, 64), torch.bfloat16, dev1)
        vv1 = _aligned_fake((16, 4, 64), torch.bfloat16, dev1)
        vout1 = _aligned_fake((16, 4, 64), torch.bfloat16, dev1)
        vlse1 = _aligned_fake((4, 16), torch.float32, dev1)
        cuq1 = _aligned_fake((2,), torch.int32, dev1)
        cuk1 = _aligned_fake((2,), torch.int32, dev1)
        vbinding = api.VarlenAttentionBinding(
            q=vq1,
            k=vk1,
            v=vv1,
            cu_seqlens_q=cuq1,
            cu_seqlens_k=cuk1,
            output=vout1,
            lse=vlse1,
            plan=vplan1,
            softmax_scale=0.125,
            attention_sink_bias=None,
        )
        api.b12x_varlen_attention_forward(binding=vbinding)
        assert launch_events == [(1, streams[1])]
        assert sync_events == [(1, dev1)]
        assert active[0] == 0
    finally:
        api.clear_attention_caches()
        clear_device_constants(name=api._ATTENTION_SINK_PLACEHOLDER_NAME)


def test_compressed_sparse_mla_map_indexed_pages_scopes_device_and_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x._lib import compiler as compiler_mod
    from b12x.attention.compressed_sparse_mla import _metadata

    active, _capturing, streams, _capture_queries = _install_two_ordinal_env(
        monkeypatch, _metadata
    )
    launch_events: list[tuple[int, int]] = []

    class _FakeDlpack:
        def mark_layout_dynamic(self, leading_dim=0):
            return self

    monkeypatch.setattr(
        _metadata, "from_dlpack", lambda _t, assumed_align=4: _FakeDlpack()
    )
    monkeypatch.setattr(
        compiler_mod,
        "run_compiled",
        lambda _launcher, args: launch_events.append((active[0], int(args[-1]))),
    )

    dev1 = torch.device("cuda", 1)
    indices = _aligned_fake((4, 4), torch.int32, dev1)
    lengths = _aligned_fake((4,), torch.int32, dev1)
    page_table = _aligned_fake((4, 8), torch.int32, dev1)
    storage = _aligned_fake((16,), torch.int32, dev1)

    _metadata.map_indexed_pages(
        indices,
        lengths,
        page_table,
        storage,
        page_size=64,
        num_pages=64,
        launcher="fake_launcher",
    )
    assert launch_events == [(1, streams[1])]
    assert active[0] == 0

    direct_events: list[tuple[int, int, int]] = []
    monkeypatch.setattr(
        _metadata,
        "launch",
        lambda _kernel,
        *,
        compile_args,
        runtime_args,
        compile_spec: direct_events.append(
            (active[0], int(compile_args[-1]), int(runtime_args[-1]))
        ),
    )
    _metadata.map_indexed_pages(
        indices,
        lengths,
        page_table,
        storage,
        page_size=64,
        num_pages=64,
        launcher=None,
    )
    assert direct_events == [(1, streams[1], streams[1])]
    assert active[0] == 0

    bad_lengths = _aligned_fake((4,), torch.int32, torch.device("cuda", 0))
    with pytest.raises(ValueError, match="lengths must be on the same device"):
        _metadata.map_indexed_pages(
            indices,
            bad_lengths,
            page_table,
            storage,
            page_size=64,
            num_pages=64,
            launcher="fake_launcher",
        )


def test_interleaved_topk_slots_scopes_compile_and_run_to_device_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.interleaved_topk import _cute

    active, _capturing, streams, _capture_queries = _install_two_ordinal_env(
        monkeypatch, _cute
    )
    compile_events: list[tuple[int, int]] = []
    launch_events: list[tuple[int, int]] = []
    require_events: list[tuple[int, object, int]] = []

    def fake_compile(_launch, *args, **_kwargs):
        compile_events.append((active[0], int(args[-1])))

        def raw(*call_args):
            launch_events.append((active[0], int(call_args[-1])))

        return raw

    def fake_require(n, *, device=None, stream=None, owner=""):
        require_events.append((active[0], device, int(stream)))
        return int(n)

    monkeypatch.setattr(_cute, "b12x_compile", fake_compile)
    monkeypatch.setattr(_cute, "require_min_compute_sms", fake_require)

    _cute.compile_interleaved_topk_slots.cache_clear()
    try:
        with pytest.raises(ValueError, match="non-negative integer device_ordinal"):
            _cute.compile_interleaved_topk_slots(4, -1)
        with pytest.raises(ValueError, match="non-negative integer device_ordinal"):
            _cute.compile_interleaved_topk_slots(4, True)
        with pytest.raises(ValueError, match="non-negative integer device_ordinal"):
            _cute.compile_interleaved_topk_slots(4, 1.5)  # type: ignore[arg-type]

        run_gpu1 = _cute.compile_interleaved_topk_slots(4, 1)
        assert compile_events == [(1, streams[1])]
        assert active[0] == 0

        dev0 = torch.device("cuda", 0)
        dev1 = torch.device("cuda", 1)
        t1 = _aligned_fake((4, 4), torch.int32, dev1)
        p1 = _aligned_fake((4, 4), torch.int64, dev1)
        slabs = (16, 32, 48, 64)
        run_gpu1(t1, t1, p1, t1, t1, t1, t1, slabs, slabs, 256, 0, 4)
        assert require_events == [(1, dev1, streams[1])]
        assert launch_events == [(1, streams[1])]
        assert active[0] == 0

        t0 = _aligned_fake((4, 4), torch.int32, dev0)
        with pytest.raises(ValueError, match="ids must be on cuda:1"):
            run_gpu1(t0, t1, p1, t1, t1, t1, t1, slabs, slabs, 256, 0, 4)
    finally:
        _cute.compile_interleaved_topk_slots.cache_clear()
