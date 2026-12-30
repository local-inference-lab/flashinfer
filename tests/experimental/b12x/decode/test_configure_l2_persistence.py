"""Tests for ``b12x.decode.configure_l2_persistence``."""

from __future__ import annotations

import os
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x.decode import _w4a8_layer as layer_mod
from b12x.decode import configure_l2_persistence


def _require_cuda_device() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1")
    return torch.device("cuda", 0)


class _FakeArena:
    def __init__(
        self,
        nbytes: int,
        *,
        ptr: int = 0x100000,
        is_cuda: bool = True,
        ordinal: int = 0,
    ):
        self._nbytes = nbytes
        self._ptr = ptr
        self.is_cuda = is_cuda
        self.device = torch.device("cuda", ordinal) if is_cuda else torch.device("cpu")

    def numel(self) -> int:
        return self._nbytes

    def element_size(self) -> int:
        return 1

    def data_ptr(self) -> int:
        return self._ptr


def _make_fake_cuda(
    *,
    l2_bytes: int,
    max_persist: int,
    max_window: int,
    cur_limit: int = 0,
    has_legacy_stream_attr: bool = False,
    context_bound: bool = True,
    fail_push: bool = False,
    expected_ordinal: int = 0,
):
    calls: dict[str, list[object]] = {"set_limit": [], "set_attr": [], "ctx_ops": []}
    ctx_limit = [cur_limit]
    bound = [context_bound]

    class _CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_INVALID_VALUE = 1
        CUDA_ERROR_INVALID_CONTEXT = 201

    class _CUlimit:
        CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 7

    class _CUdevice_attribute:
        CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38
        CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108
        CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109

    class _CUaccessProperty:
        CU_ACCESS_PROPERTY_PERSISTING = 1
        CU_ACCESS_PROPERTY_STREAMING = 2

    class _CUstreamAttrID:
        CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW = 202

    if has_legacy_stream_attr:
        _CUstreamAttrID.CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 101  # type: ignore[attr-defined]

    class _Window:
        base_ptr = 0
        num_bytes = 0
        hitRatio = 0.0
        hitProp = None
        missProp = None

    class _CUstreamAttrValue:
        def __init__(self) -> None:
            self.accessPolicyWindow = _Window()

    def cuCtxGetDevice():
        if not bound[0]:
            return (_CUresult.CUDA_ERROR_INVALID_CONTEXT, -1)
        return (_CUresult.CUDA_SUCCESS, expected_ordinal)

    def cuDeviceGet(ordinal):
        calls["ctx_ops"].append(("device_get", ordinal))
        return (_CUresult.CUDA_SUCCESS, ordinal)

    def cuDevicePrimaryCtxRetain(cu_dev):
        calls["ctx_ops"].append(("retain", cu_dev))
        return (_CUresult.CUDA_SUCCESS, 0xC700 + int(cu_dev))

    def cuCtxPushCurrent(ctx):
        calls["ctx_ops"].append(("push", ctx))
        if fail_push:
            return (_CUresult.CUDA_ERROR_INVALID_CONTEXT,)
        bound[0] = True
        return (_CUresult.CUDA_SUCCESS,)

    def cuCtxPopCurrent():
        calls["ctx_ops"].append(("pop",))
        bound[0] = False
        return (_CUresult.CUDA_SUCCESS, 0)

    def cuDevicePrimaryCtxRelease(cu_dev):
        calls["ctx_ops"].append(("release", cu_dev))
        return (_CUresult.CUDA_SUCCESS,)

    def cuDeviceGetAttribute(attr, dev):
        assert dev == expected_ordinal
        if attr == _CUdevice_attribute.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE:
            return (_CUresult.CUDA_SUCCESS, l2_bytes)
        if attr == _CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE:
            return (_CUresult.CUDA_SUCCESS, max_persist)
        if (
            attr
            == _CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE
        ):
            return (_CUresult.CUDA_SUCCESS, max_window)
        return (_CUresult.CUDA_ERROR_INVALID_VALUE, 0)

    def cuCtxGetLimit(limit):
        assert limit == _CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE
        if not bound[0]:
            return (_CUresult.CUDA_ERROR_INVALID_CONTEXT, 0)
        return (_CUresult.CUDA_SUCCESS, ctx_limit[0])

    def cuCtxSetLimit(limit, value):
        assert limit == _CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE
        if not bound[0]:
            return (_CUresult.CUDA_ERROR_INVALID_CONTEXT,)
        if value > max_persist:
            return (_CUresult.CUDA_ERROR_INVALID_VALUE,)
        ctx_limit[0] = int(value)
        calls["set_limit"].append(int(value))
        return (_CUresult.CUDA_SUCCESS,)

    def cuStreamSetAttribute(stream, attr_id, attr_val):
        if not bound[0]:
            return (_CUresult.CUDA_ERROR_INVALID_CONTEXT,)
        win = attr_val.accessPolicyWindow
        if win.num_bytes > max_window:
            return (_CUresult.CUDA_ERROR_INVALID_VALUE,)
        calls["set_attr"].append(
            (
                stream,
                attr_id,
                win.base_ptr,
                win.num_bytes,
                win.hitRatio,
                win.hitProp,
                win.missProp,
            )
        )
        return (_CUresult.CUDA_SUCCESS,)

    fake_cuda = SimpleNamespace(
        CUresult=_CUresult,
        CUlimit=_CUlimit,
        CUdevice_attribute=_CUdevice_attribute,
        CUaccessProperty=_CUaccessProperty,
        CUstreamAttrID=_CUstreamAttrID,
        CUstreamAttrValue=_CUstreamAttrValue,
        cuCtxGetDevice=cuCtxGetDevice,
        cuDeviceGet=cuDeviceGet,
        cuDevicePrimaryCtxRetain=cuDevicePrimaryCtxRetain,
        cuCtxPushCurrent=cuCtxPushCurrent,
        cuCtxPopCurrent=cuCtxPopCurrent,
        cuDevicePrimaryCtxRelease=cuDevicePrimaryCtxRelease,
        cuDeviceGetAttribute=cuDeviceGetAttribute,
        cuCtxGetLimit=cuCtxGetLimit,
        cuCtxSetLimit=cuCtxSetLimit,
        cuStreamSetAttribute=cuStreamSetAttribute,
    )
    return fake_cuda, calls


@pytest.mark.parametrize(
    (
        "l2_mib",
        "max_persist_mib",
        "max_window_mib",
        "arena_mib",
        "explicit_mib",
        "expected_mib",
    ),
    [
        # GB10 (24 MiB L2, 18 MiB max persist, 128 MiB window): default uses 25% = 6 MiB.
        (24, 18, 128, 48, None, 6),
        # GB10 explicit 32 MiB request clamps cleanly to 18 MiB hardware cap.
        (24, 18, 128, 48, 32, 18),
        # GB202 (128 MiB L2, 96 MiB max persist): default uses min(32, 128//4) = 32 MiB.
        (128, 96, 128, 64, None, 32),
        # RTX 5090 (96 MiB L2): default uses 24 MiB.
        (96, 72, 128, 64, None, 24),
        # Small arena clamps to arena size.
        (24, 18, 128, 2, None, 2),
        # Small accessPolicyWindow hardware limit also clamps nbytes.
        (128, 96, 8, 64, 32, 8),
    ],
)
def test_configure_l2_persistence_clamps_budget_and_uses_launch_attr_cpu(
    monkeypatch: pytest.MonkeyPatch,
    l2_mib: int,
    max_persist_mib: int,
    max_window_mib: int,
    arena_mib: int,
    explicit_mib: int | None,
    expected_mib: int,
) -> None:
    fake_cuda, calls = _make_fake_cuda(
        l2_bytes=l2_mib << 20,
        max_persist=max_persist_mib << 20,
        max_window=max_window_mib << 20,
        has_legacy_stream_attr=False,
    )
    monkeypatch.setattr(layer_mod, "cuda", fake_cuda)
    monkeypatch.setattr(layer_mod.torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(
        layer_mod, "cuda_stream_from_int_or_current", lambda _s, _d=None: 99
    )

    arena = _FakeArena(arena_mib << 20, ptr=0xBEEF00)
    kwargs = {} if explicit_mib is None else {"max_persist_bytes": explicit_mib << 20}
    assert configure_l2_persistence(arena, **kwargs) is True  # type: ignore[arg-type]

    expected_bytes = expected_mib << 20
    assert calls["set_limit"] == [expected_bytes]
    assert calls["ctx_ops"] == []
    assert len(calls["set_attr"]) == 1
    stream, attr_id, base_ptr, num_bytes, hit_ratio, hit_prop, miss_prop = calls[
        "set_attr"
    ][0]
    assert stream == 99
    assert attr_id == 202
    assert base_ptr == 0xBEEF00
    assert num_bytes == expected_bytes
    assert hit_ratio == 1.0
    assert hit_prop == fake_cuda.CUaccessProperty.CU_ACCESS_PROPERTY_PERSISTING
    assert miss_prop == fake_cuda.CUaccessProperty.CU_ACCESS_PROPERTY_STREAMING


def test_configure_l2_persistence_prefers_legacy_stream_attr_when_present_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_cuda, calls = _make_fake_cuda(
        l2_bytes=24 << 20,
        max_persist=18 << 20,
        max_window=128 << 20,
        has_legacy_stream_attr=True,
    )
    monkeypatch.setattr(layer_mod, "cuda", fake_cuda)
    monkeypatch.setattr(layer_mod.torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(
        layer_mod, "cuda_stream_from_int_or_current", lambda _s, _d=None: 5
    )

    assert configure_l2_persistence(_FakeArena(12 << 20)) is True  # type: ignore[arg-type]
    assert calls["set_attr"][0][1] == 101


@pytest.mark.parametrize("fail_push", [False, True])
def test_configure_l2_persistence_binds_and_releases_primary_ctx_on_unbound_thread_cpu(
    monkeypatch: pytest.MonkeyPatch, fail_push: bool
) -> None:
    fake_cuda, calls = _make_fake_cuda(
        l2_bytes=24 << 20,
        max_persist=18 << 20,
        max_window=128 << 20,
        context_bound=False,
        fail_push=fail_push,
        expected_ordinal=2,
    )
    monkeypatch.setattr(layer_mod, "cuda", fake_cuda)
    monkeypatch.setattr(layer_mod.torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(
        layer_mod, "cuda_stream_from_int_or_current", lambda _s, _d=None: 77
    )

    arena = _FakeArena(48 << 20, ordinal=2)
    result = configure_l2_persistence(arena, stream=12345)  # type: ignore[arg-type]
    if fail_push:
        assert result is False
        assert calls["ctx_ops"] == [
            ("device_get", 2),
            ("retain", 2),
            ("push", 0xC702),
            ("release", 2),
        ]
        assert calls["set_limit"] == []
        assert calls["set_attr"] == []
    else:
        assert result is True
        assert calls["ctx_ops"] == [
            ("device_get", 2),
            ("retain", 2),
            ("push", 0xC702),
            ("pop",),
            ("release", 2),
        ]
        assert calls["set_limit"] == [6 << 20]
        assert calls["set_attr"][0][0] == 77
        assert calls["set_attr"][0][3] == 6 << 20


def test_configure_l2_persistence_preserves_higher_context_limit_and_handles_unsupported_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Existing higher context limit (16 MiB) must not be shrunk by a 4 MiB arena.
    fake_cuda, calls = _make_fake_cuda(
        l2_bytes=24 << 20,
        max_persist=18 << 20,
        max_window=128 << 20,
        cur_limit=16 << 20,
    )
    monkeypatch.setattr(layer_mod, "cuda", fake_cuda)
    monkeypatch.setattr(layer_mod.torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(
        layer_mod, "cuda_stream_from_int_or_current", lambda _s, _d=None: 7
    )

    assert configure_l2_persistence(_FakeArena(4 << 20)) is True  # type: ignore[arg-type]
    assert calls["set_limit"] == []
    assert calls["set_attr"][0][3] == 4 << 20

    # Cross-device stream must fail before mutating arena.device's context limit.
    other_stream = SimpleNamespace(device=torch.device("cuda", 1), cuda_stream=88)
    assert (
        configure_l2_persistence(_FakeArena(4 << 20, ordinal=0), stream=other_stream)  # type: ignore[arg-type]
        is False
    )
    assert calls["set_limit"] == []

    # Unsupported hardware (max_persist == 0) returns False without calling cuCtxSetLimit.
    fake_no_hw, calls_no_hw = _make_fake_cuda(
        l2_bytes=24 << 20, max_persist=0, max_window=128 << 20
    )
    monkeypatch.setattr(layer_mod, "cuda", fake_no_hw)
    assert configure_l2_persistence(_FakeArena(4 << 20)) is False  # type: ignore[arg-type]
    assert calls_no_hw["set_limit"] == []
    assert calls_no_hw["set_attr"] == []

    # Non-CUDA or zero/negative budgets return False immediately.
    assert configure_l2_persistence(_FakeArena(4 << 20, is_cuda=False)) is False  # type: ignore[arg-type]
    assert configure_l2_persistence(_FakeArena(4 << 20), max_persist_bytes=0) is False  # type: ignore[arg-type]


def test_configure_l2_persistence_live_cuda_readback_gpu() -> None:
    """Verify live driver limit, stream readback, and fresh-thread primary-context bind."""
    device = _require_cuda_device()
    import cuda.bindings.driver as cuda

    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device)
        arena = torch.empty(48 << 20, dtype=torch.uint8, device=device)

        st_dev, cu_dev = cuda.cuCtxGetDevice()
        assert st_dev == cuda.CUresult.CUDA_SUCCESS
        st_l2, l2_bytes = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, cu_dev
        )
        st_p, max_persist = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
            cu_dev,
        )
        st_w, max_window = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
            cu_dev,
        )
        assert st_l2 == cuda.CUresult.CUDA_SUCCESS
        assert st_p == cuda.CUresult.CUDA_SUCCESS
        assert st_w == cuda.CUresult.CUDA_SUCCESS
        if max_persist <= 0 or max_window <= 0:
            pytest.skip("GPU reports no persisting L2 cache support")

        st_orig, orig_limit = cuda.cuCtxGetLimit(
            cuda.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE
        )
        assert st_orig == cuda.CUresult.CUDA_SUCCESS
        try:
            # Default call: pins min(arena, 32 MiB, l2 // 4, max_persist, max_window).
            assert configure_l2_persistence(arena, stream=stream) is True
            expected_default = min(
                arena.numel(),
                layer_mod._L2_PERSIST_DEFAULT_BYTES,
                l2_bytes // 4,
                max_persist,
                max_window,
            )
            st_lim, cur_limit = cuda.cuCtxGetLimit(
                cuda.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE
            )
            assert st_lim == cuda.CUresult.CUDA_SUCCESS
            assert int(cur_limit) >= expected_default
            st_attr, attr_val = cuda.cuStreamGetAttribute(
                cuda.CUstream(stream.cuda_stream),
                layer_mod._access_policy_window_attr_id(),
            )
            assert st_attr == cuda.CUresult.CUDA_SUCCESS
            win = attr_val.accessPolicyWindow
            assert int(win.base_ptr) == int(arena.data_ptr())
            assert int(win.num_bytes) == expected_default
            assert win.hitProp == cuda.CUaccessProperty.CU_ACCESS_PROPERTY_PERSISTING
            assert win.missProp == cuda.CUaccessProperty.CU_ACCESS_PROPERTY_STREAMING

            # Fresh OS thread with unbound CUDA primary context + raw stream handle.
            thread_stream = torch.cuda.Stream(device=device)
            thread_result: dict[str, object] = {}

            def worker() -> None:
                st_before, ctx_before = cuda.cuCtxGetCurrent()
                ok_raw = configure_l2_persistence(
                    arena, stream=thread_stream.cuda_stream
                )
                ok_default = configure_l2_persistence(arena)
                st_after, ctx_after = cuda.cuCtxGetCurrent()
                thread_result["st_before"] = st_before
                thread_result["ctx_before"] = int(ctx_before)
                thread_result["ok_raw"] = ok_raw
                thread_result["ok_default"] = ok_default
                thread_result["st_after"] = st_after
                thread_result["ctx_after"] = int(ctx_after)

            t = threading.Thread(target=worker)
            t.start()
            t.join(timeout=10)
            assert not t.is_alive()
            assert thread_result["st_before"] == cuda.CUresult.CUDA_SUCCESS
            assert thread_result["ctx_before"] == 0
            assert thread_result["ok_raw"] is True
            assert thread_result["ok_default"] is True
            assert thread_result["st_after"] == cuda.CUresult.CUDA_SUCCESS
            assert thread_result["ctx_after"] == 0
            st_tattr, tattr_val = cuda.cuStreamGetAttribute(
                cuda.CUstream(thread_stream.cuda_stream),
                layer_mod._access_policy_window_attr_id(),
            )
            assert st_tattr == cuda.CUresult.CUDA_SUCCESS
            assert int(tattr_val.accessPolicyWindow.base_ptr) == int(arena.data_ptr())
            assert int(tattr_val.accessPolicyWindow.num_bytes) == expected_default

            # Explicit 32 MiB call also succeeds on GPUs with max_persist < 32 MiB (e.g. GB10 18 MiB).
            assert (
                configure_l2_persistence(
                    arena, max_persist_bytes=32 << 20, stream=stream
                )
                is True
            )
            expected_explicit = min(arena.numel(), 32 << 20, max_persist, max_window)
            st_attr2, attr_val2 = cuda.cuStreamGetAttribute(
                cuda.CUstream(stream.cuda_stream),
                layer_mod._access_policy_window_attr_id(),
            )
            assert st_attr2 == cuda.CUresult.CUDA_SUCCESS
            assert int(attr_val2.accessPolicyWindow.num_bytes) == expected_explicit
        finally:
            cuda.cuCtxSetLimit(
                cuda.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE, int(orig_limit)
            )
