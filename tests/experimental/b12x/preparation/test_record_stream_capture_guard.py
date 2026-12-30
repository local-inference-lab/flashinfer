"""Regression tests for capture-safe record_stream guards across b12x."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import pytest
import torch

from b12x._lib.utils import device as device_mod
from b12x.gemm import block_fp8_linear as bfl
from b12x.gemm._shared import mxfp8_bmm as mxfp8_bmm_mod
from b12x.gemm._shared import wo_mxfp8
from b12x.gemm.block_fp8_linear import _preparation as block_fp8_prep_mod
from b12x.gemm.mla_query_projection import _bf16 as mla_bf16_mod
from b12x.moe._shared.kernels.w4a16.kernel import config as w4a16_config_mod
from tests.experimental.b12x.conftest import require_b12x


class _FakeStream:
    def __init__(self, handle: int, device: torch.device | None = None) -> None:
        self.cuda_stream = int(handle)
        self.device = device or torch.device("cuda", 0)


class _RecordingTensor:
    def __init__(
        self,
        *,
        device: torch.device | None = None,
        storage_ptr: int = 0x1000,
    ) -> None:
        self.device = device or torch.device("cuda", 0)
        self.is_cuda = True
        self._storage_ptr = storage_ptr
        self.recorded: list[object] = []

    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: self._storage_ptr)

    def record_stream(self, stream) -> None:
        handle = getattr(stream, "cuda_stream", None)
        self.recorded.append(int(handle) if handle is not None else stream)


class _NoopLauncher:
    def __getitem__(self, _grid):
        return lambda *_args: None


def _patch_cuda_stream_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    current_handles: dict[int, int],
    capturing_handles: set[int],
    active_device: int = 0,
    implicit_capture_stream0: bool = False,
) -> dict[str, object]:
    state: dict[str, object] = {
        "device": int(active_device),
        "current": {int(k): int(v) for k, v in current_handles.items()},
        "entered_devices": [],
        "entered_streams": [],
        "external_calls": [],
        "driver_queries": [],
    }

    @contextmanager
    def _fake_device_ctx(dev):
        prev = state["device"]
        idx = dev.index if isinstance(dev, torch.device) else int(dev)
        state["device"] = 0 if idx is None else int(idx)
        state["entered_devices"].append(state["device"])
        try:
            yield
        finally:
            state["device"] = prev

    @contextmanager
    def _fake_stream_ctx(stream):
        stream_dev = getattr(stream, "device", None)
        idx = (
            int(state["device"])
            if stream_dev is None or stream_dev.index is None
            else int(stream_dev.index)
        )
        prev_dev = state["device"]
        prev_handle = state["current"].get(idx, 0)
        state["device"] = idx
        state["current"][idx] = int(stream.cuda_stream)
        state["entered_streams"].append((idx, int(stream.cuda_stream)))
        try:
            yield
        finally:
            state["current"][idx] = prev_handle
            state["device"] = prev_dev

    def _fake_external(handle: int, device=None):
        state["external_calls"].append((int(handle), device))
        return _FakeStream(int(handle), device)

    def _fake_cu_stream_is_capturing(cu_stream):
        handle = int(cu_stream)
        state["driver_queries"].append(handle)
        if handle == 0 and implicit_capture_stream0:
            return cuda.CUresult.CUDA_ERROR_STREAM_CAPTURE_IMPLICIT, 0
        if handle in capturing_handles:
            return cuda.CUresult.CUDA_SUCCESS, 1
        return cuda.CUresult.CUDA_SUCCESS, 0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _fake_device_ctx)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: _FakeStream(
            state["current"].get(
                int(state["device"])
                if dev is None
                else (
                    0
                    if torch.device(dev).index is None
                    else int(torch.device(dev).index)
                ),
                0,
            ),
            torch.device("cuda", int(state["device"]))
            if dev is None
            else torch.device(dev),
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "default_stream",
        lambda dev=None: _FakeStream(
            0,
            torch.device("cuda", int(state["device"]))
            if dev is None
            else torch.device(dev),
        ),
    )
    monkeypatch.setattr(torch.cuda, "ExternalStream", _fake_external)
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: state["current"].get(int(state["device"]), 0) in capturing_handles,
    )
    monkeypatch.setattr(
        cuda,
        "cuCtxGetCurrent",
        lambda: (cuda.CUresult.CUDA_SUCCESS, 0x10000),
    )
    monkeypatch.setattr(cuda, "cuStreamIsCapturing", _fake_cu_stream_is_capturing)
    return state


def test_is_cuda_stream_capturing_scopes_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Active device cuda:0 is capturing, while target device cuda:1 is not.
    state = _patch_cuda_stream_env(
        monkeypatch,
        current_handles={0: 0x20000, 1: 0x30000},
        capturing_handles={0x20000},
        active_device=0,
    )
    assert device_mod.is_cuda_stream_capturing(torch.device("cuda", 1)) is False
    assert state["entered_devices"] == [1]
    assert (
        w4a16_config_mod._w4a16_stream_int_is_capturing(
            0x30000, device=torch.device("cuda", 1)
        )
        is False
    )

    # Reverse: active device cuda:0 is not capturing, while target cuda:1 is.
    state = _patch_cuda_stream_env(
        monkeypatch,
        current_handles={0: 0x20000, 1: 0x30000},
        capturing_handles={0x30000},
        active_device=0,
    )
    assert device_mod.is_cuda_stream_capturing(torch.device("cuda", 1)) is True
    assert state["entered_devices"] == [1]
    assert (
        w4a16_config_mod._w4a16_stream_int_is_capturing(
            0x30000, device=torch.device("cuda", 1)
        )
        is True
    )


@pytest.mark.parametrize(
    ("current_handle", "target_handle", "capturing_handles", "should_record"),
    [
        (0x20000, 0x20000, set(), True),  # eager same stream -> still records
        (0x20000, 0x30000, set(), True),  # eager cross stream -> records
        (0x20000, 0x30000, {0x20000}, False),  # caller stream capturing -> skip
        (0x20000, 0x30000, {0x30000}, False),  # target stream capturing -> skip
    ],
)
def test_mxfp8_bmm_record_stream_guard(
    monkeypatch: pytest.MonkeyPatch,
    current_handle: int,
    target_handle: int,
    capturing_handles: set[int],
    should_record: bool,
) -> None:
    state = _patch_cuda_stream_env(
        monkeypatch,
        current_handles={0: current_handle},
        capturing_handles=capturing_handles,
    )
    t0 = _RecordingTensor(storage_ptr=0x1000)
    t1 = _RecordingTensor(storage_ptr=0x2000)

    mxfp8_bmm_mod._record_stream_if_needed(
        (t0, t1, None), torch.device("cuda", 0), target_handle
    )
    expected = [target_handle] if should_record else []
    assert t0.recorded == expected
    assert t1.recorded == expected
    # Never enters torch.cuda.stream and never allocates ExternalStream when skipped.
    assert state["entered_streams"] == []
    if should_record:
        assert state["external_calls"] == [(target_handle, torch.device("cuda", 0))]
    else:
        assert state["external_calls"] == []


@pytest.mark.parametrize(
    ("current_handle", "target_handle", "capturing_handles", "should_record"),
    [
        (0x20000, 0x20000, set(), True),
        (0x20000, 0x30000, set(), True),
        (0x20000, 0x30000, {0x20000}, False),
        (0x20000, 0x30000, {0x30000}, False),
    ],
)
def test_mla_bf16_record_stream_guard(
    monkeypatch: pytest.MonkeyPatch,
    current_handle: int,
    target_handle: int,
    capturing_handles: set[int],
    should_record: bool,
) -> None:
    dev = torch.device("cuda", 1)
    state = _patch_cuda_stream_env(
        monkeypatch,
        current_handles={0: 0x10000, 1: current_handle},
        capturing_handles=capturing_handles,
        active_device=0,
    )
    t0 = _RecordingTensor(device=dev, storage_ptr=0x1000)
    t1 = _RecordingTensor(device=dev, storage_ptr=0x2000)
    t2 = _RecordingTensor(device=dev, storage_ptr=0x3000)
    out = _RecordingTensor(device=dev, storage_ptr=0x4000)
    for tensor in (t0, t1, t2, out):
        tensor.stride = lambda _dim: 16  # type: ignore[attr-defined]
    monkeypatch.setattr(mla_bf16_mod, "_validate", lambda *_args: (8, 1, False))
    monkeypatch.setattr(
        mla_bf16_mod,
        "_torch_stream",
        lambda stream, device: _FakeStream(int(stream), device),
    )

    mla_bf16_mod._run_prepared(
        t0,  # type: ignore[arg-type]
        t1,  # type: ignore[arg-type]
        t2,  # type: ignore[arg-type]
        None,
        out,  # type: ignore[arg-type]
        launcher=_NoopLauncher(),
        block_m=16,
        output_fp8=False,
        stream=target_handle,
    )
    # Caller capture query was scoped to cuda:1 before switching streams.
    assert state["entered_devices"][0] == 1
    expected = [target_handle] if should_record else []
    assert t0.recorded == expected
    assert out.recorded == expected


@pytest.mark.parametrize(
    ("current_handle", "target_handle", "capturing_handles", "should_record"),
    [
        (0x20000, 0x20000, set(), True),
        (0x20000, 0x30000, set(), True),
        (0x20000, 0x30000, {0x20000}, False),
        (0x20000, 0x30000, {0x30000}, False),
    ],
)
def test_w4a16_record_cuda_launch_stream_guard(
    monkeypatch: pytest.MonkeyPatch,
    current_handle: int,
    target_handle: int,
    capturing_handles: set[int],
    should_record: bool,
) -> None:
    # Exercise real _record_cuda_launch_stream without stubbing _w4a16_stream_int_is_capturing.
    state = _patch_cuda_stream_env(
        monkeypatch,
        current_handles={0: current_handle},
        capturing_handles=capturing_handles,
    )
    t0 = _RecordingTensor(storage_ptr=0x1000)
    w4a16_config_mod._record_cuda_launch_stream(t0, target_handle)  # type: ignore[arg-type]
    assert t0.recorded == ([target_handle] if should_record else [])
    if not should_record:
        assert state["external_calls"] == []


def test_w4a16_record_cuda_launch_stream_duck_typed_stub_skips_driver_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression for test_half_bit_storage_specialization_and_payload_boundaries on GPU hosts:
    # synthetic handle 777 must never be passed to cuStreamIsCapturing when CUDA is initialized.
    state = _patch_cuda_stream_env(
        monkeypatch,
        current_handles={0: 0},
        capturing_handles=set(),
    )

    def _forbid_synthetic_driver_probe(cu_stream):
        handle = int(cu_stream)
        if handle == 777:
            raise AssertionError(
                "cuStreamIsCapturing must not receive synthetic handle 777"
            )
        state["driver_queries"].append(handle)
        return cuda.CUresult.CUDA_SUCCESS, 0

    monkeypatch.setattr(cuda, "cuStreamIsCapturing", _forbid_synthetic_driver_probe)
    monkeypatch.setattr(
        torch.cuda,
        "ExternalStream",
        lambda handle, *, device=None: ("ext", int(handle), device),
    )
    monkeypatch.setattr(
        torch.cuda,
        "default_stream",
        lambda device=None: ("def", device),
    )

    t0 = _RecordingTensor(storage_ptr=0x1000)
    w4a16_config_mod._record_cuda_launch_stream(t0, 777)  # type: ignore[arg-type]
    w4a16_config_mod._record_cuda_launch_stream(t0, 0)  # type: ignore[arg-type]
    assert t0.recorded == [
        ("ext", 777, torch.device("cuda", 0)),
        ("def", torch.device("cuda", 0)),
    ]
    assert state["driver_queries"] == [0]


def test_record_stream_tensors_skips_implicit_capture_on_default_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_stream_env(
        monkeypatch,
        current_handles={0: 0x20000},
        capturing_handles=set(),
        implicit_capture_stream0=True,
    )
    t0 = _RecordingTensor(storage_ptr=0x1000)
    device_mod.record_stream_tensors((t0,), 0, device=torch.device("cuda", 0))
    assert t0.recorded == []


@pytest.mark.parametrize(
    ("current_handle", "target_handle", "capturing_handles", "should_record"),
    [
        (0x20000, 0x20000, set(), True),
        (0x20000, 0x30000, set(), True),
        (0x20000, 0x30000, {0x20000}, False),
        (0x20000, 0x30000, {0x30000}, False),
    ],
)
def test_block_fp8_execution_context_record_stream_guard(
    monkeypatch: pytest.MonkeyPatch,
    current_handle: int,
    target_handle: int,
    capturing_handles: set[int],
    should_record: bool,
) -> None:
    dev = torch.device("cuda", 1)
    state = _patch_cuda_stream_env(
        monkeypatch,
        current_handles={0: 0x10000, 1: current_handle},
        capturing_handles=capturing_handles,
        active_device=0,
    )
    monkeypatch.setattr(
        block_fp8_prep_mod,
        "_validate_raw_cuda_stream_device",
        lambda _raw, _dev: None,
    )
    t0 = _RecordingTensor(device=dev, storage_ptr=0x1000)
    t0_alias = _RecordingTensor(device=dev, storage_ptr=0x1000)
    caller_capturing = device_mod.is_cuda_stream_capturing(dev)
    assert state["entered_devices"][0] == 1
    with block_fp8_prep_mod._execution_context(dev, target_handle) as torch_stream:
        block_fp8_prep_mod._record_stream_tensors(
            None if caller_capturing else torch_stream, (t0, t0_alias)
        )
    assert t0.recorded == ([target_handle] if should_record else [])
    assert t0_alias.recorded == []


def test_cuda_record_stream_guards_during_graph_capture_and_side_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_b12x()
    device = torch.device("cuda", 0)
    # Allocate all tensors on the default stream so side-stream launches exercise
    # the cross-allocation-stream invariant (alloc_stream != current == target).
    t = torch.empty((16,), dtype=torch.float32, device=device)
    q_nope = torch.empty((8, 1, 192), dtype=torch.bfloat16, device=device)
    weight = torch.empty((8, 192, 512), dtype=torch.bfloat16, device=device)
    q_pe = torch.empty((1, 8, 64), dtype=torch.bfloat16, device=device)
    mla_out = torch.empty((1, 8, 576), dtype=torch.bfloat16, device=device)
    bfp8_source = torch.empty((4, 256), dtype=torch.bfloat16, device=device)
    bfp8_out = wo_mxfp8.empty_mxfp8_rows_for_dense_gemm(4, 256, device=device)
    bfp8_caps = bfl.Caps(device=device, max_tokens=4, in_features=256, out_features=256)
    bfp8_state = block_fp8_prep_mod._BlockFP8ExecutionState(
        bfl.plan(bfp8_caps).query,
        None,
        device,
        None,
        lambda *_args: None,
        None,
    )
    bfp8_expected_records = len(
        {
            tensor.untyped_storage().data_ptr()
            for tensor in (
                bfp8_source,
                bfp8_out.values,
                bfp8_out.scale_rows,
                bfp8_out.scale_mma,
            )
        }
    )

    side = torch.cuda.Stream(device=device)
    side_handle = int(side.cuda_stream)

    orig_record_stream = torch.Tensor.record_stream
    recorded: list[tuple[int, int]] = []

    def _spy_record_stream(self: torch.Tensor, stream) -> None:
        recorded.append((int(self.data_ptr()), int(stream.cuda_stream)))
        orig_record_stream(self, stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", _spy_record_stream)

    # 1. Eager cross-stream launches from default stream -> side stream must record.
    mxfp8_bmm_mod._record_stream_if_needed((t,), device, side_handle)
    assert len(recorded) == 1 and recorded[-1][1] == side_handle

    recorded.clear()
    w4a16_config_mod._record_cuda_launch_stream(t, side_handle)
    assert len(recorded) == 1 and recorded[-1][1] == side_handle

    recorded.clear()
    mla_bf16_mod._run_prepared(
        q_nope,
        weight,
        q_pe,
        None,
        mla_out,
        launcher=_NoopLauncher(),
        block_m=16,
        output_fp8=False,
        stream=side,
    )
    assert len(recorded) == 4 and all(h == side_handle for _, h in recorded)

    recorded.clear()
    bfp8_state.quantize_input(bfp8_source, out=bfp8_out, stream=side)
    assert len(recorded) == bfp8_expected_records and all(
        h == side_handle for _, h in recorded
    )

    # 2. Eager same-stream launches inside `with torch.cuda.stream(side):` must STILL
    #    record because the tensors were allocated on the default stream.
    with torch.cuda.stream(side):
        recorded.clear()
        mxfp8_bmm_mod._record_stream_if_needed((t,), device, side_handle)
        assert len(recorded) == 1 and recorded[-1][1] == side_handle

        recorded.clear()
        w4a16_config_mod._record_cuda_launch_stream(t, side_handle)
        assert len(recorded) == 1 and recorded[-1][1] == side_handle

        recorded.clear()
        mla_bf16_mod._run_prepared(
            q_nope,
            weight,
            q_pe,
            None,
            mla_out,
            launcher=_NoopLauncher(),
            block_m=16,
            output_fp8=False,
            stream=side,
        )
        assert len(recorded) == 4 and all(h == side_handle for _, h in recorded)

        recorded.clear()
        bfp8_state.quantize_input(bfp8_source, out=bfp8_out, stream=side)
        assert len(recorded) == bfp8_expected_records and all(
            h == side_handle for _, h in recorded
        )

    # 3. During CUDA graph capture, all four guards must record zero tensors on
    #    both the capture stream and an explicit side stream, as well as when a
    #    non-capturing caller stream targets the capturing stream.
    recorded.clear()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            cap_stream = torch.cuda.current_stream(device)
            cap_handle = int(cap_stream.cuda_stream)

            mxfp8_bmm_mod._record_stream_if_needed((t,), device, cap_handle)
            mxfp8_bmm_mod._record_stream_if_needed((t,), device, side_handle)
            w4a16_config_mod._record_cuda_launch_stream(t, cap_handle)
            w4a16_config_mod._record_cuda_launch_stream(t, side_handle)
            mla_bf16_mod._run_prepared(
                q_nope,
                weight,
                q_pe,
                None,
                mla_out,
                launcher=_NoopLauncher(),
                block_m=16,
                output_fp8=False,
                stream=cap_stream,
            )
            mla_bf16_mod._run_prepared(
                q_nope,
                weight,
                q_pe,
                None,
                mla_out,
                launcher=_NoopLauncher(),
                block_m=16,
                output_fp8=False,
                stream=side,
            )
            bfp8_state.quantize_input(bfp8_source, out=bfp8_out, stream=cap_stream)
            bfp8_state.quantize_input(bfp8_source, out=bfp8_out, stream=side)
            block_fp8_prep_mod._record_stream_tensors(cap_stream, (t,))

            # Non-capturing caller stream targeting the actively capturing stream.
            with torch.cuda.stream(side):
                mxfp8_bmm_mod._record_stream_if_needed((t,), device, cap_handle)
                w4a16_config_mod._record_cuda_launch_stream(t, cap_handle)
    finally:
        graph.reset()

    assert recorded == []
    torch.cuda.synchronize(device)
