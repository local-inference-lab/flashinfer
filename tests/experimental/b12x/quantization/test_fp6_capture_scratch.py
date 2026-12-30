"""Decode quantization workspace tests for CUDA-graph capture."""

from __future__ import annotations

import pytest
import torch

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _clear_registries(fdw):
    fdw._QUANT_SCRATCH.clear()
    fdw._CAPTURE_ASSIGNED.clear()
    fdw._CAPTURE_CLAIMED.clear()


@pytest.fixture(autouse=True)
def _isolate_scratch_registries():
    """Restore the process-wide scratch registries after each test.

    These tests clear buckets other tests (and any warm serving path in the
    same interpreter) rely on, so the clears must not outlive the module.
    """
    import b12x.quantization.mxfp6.fp6_dense_weights as fdw

    saved = (
        dict(fdw._QUANT_SCRATCH),
        dict(fdw._CAPTURE_ASSIGNED),
        {key: list(value) for key, value in fdw._CAPTURE_CLAIMED.items()},
    )
    # Registry-size assertions require an empty isolated state.
    _clear_registries(fdw)
    try:
        yield
    finally:
        for registry, snapshot in zip(
            (fdw._QUANT_SCRATCH, fdw._CAPTURE_ASSIGNED, fdw._CAPTURE_CLAIMED),
            saved,
            strict=True,
        ):
            registry.clear()
            registry.update(snapshot)


@cuda_required
def test_capture_claims_eager_bucket_per_stream(monkeypatch):
    """Fake-capture unit test of the claim logic (no real graph needed)."""
    import b12x.quantization.mxfp6.fp6_dense_weights as fdw

    device = torch.device("cuda")
    _clear_registries(fdw)
    m_pad, k = 128, 512

    # Prewarm one bucket on each stream that will participate in capture.
    eager_entry = fdw._small_m_quant_scratch(m_pad, k, device)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        side_entry = fdw._small_m_quant_scratch(m_pad, k, device)
    assert len(fdw._QUANT_SCRATCH) == 2

    # "Capture" on the same stream: must claim the eager bucket, not allocate.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        fdw, "_active_capture_id", lambda s: 1002 if s == side.cuda_stream else 1001
    )
    claimed = fdw._small_m_quant_scratch(m_pad, k, device)
    assert claimed is eager_entry
    assert len(fdw._QUANT_SCRATCH) == 2
    # Repeated capture calls on one stream use the same stable address.
    assert fdw._small_m_quant_scratch(m_pad, k, device) is eager_entry

    # The second capture stream claims its own prewarmed bucket.
    with torch.cuda.stream(side):
        other = fdw._small_m_quant_scratch(m_pad, k, device)
        assert other is side_entry
        assert other is not eager_entry
        assert fdw._small_m_quant_scratch(m_pad, k, device) is other

    # Claimed graph storage is reserved. Later eager work gets a replacement
    # instead of racing a replay that retains the old pointer.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    eager_replacement = fdw._small_m_quant_scratch(m_pad, k, device)
    assert eager_replacement is not eager_entry
    assert fdw._CAPTURE_ASSIGNED
    torch.cuda.synchronize()


@cuda_required
def test_capture_refuses_unplanned_quant_scratch(monkeypatch):
    import b12x.quantization.mxfp6.fp6_dense_weights as fdw

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(fdw, "_active_capture_id", lambda _s: 1001)
    with pytest.raises(RuntimeError, match="prewarmed scratch bucket"):
        fdw._small_m_quant_scratch(128, 512, torch.device("cuda"))


@cuda_required
def test_decode_graph_replay_reuses_bucket_and_is_bit_exact():
    """Real capture: no zero-fills recorded for the quant scratch, bit-exact replay."""
    import b12x.quantization.mxfp6.fp6_dense_weights as fdw

    torch.manual_seed(0)
    _clear_registries(fdw)
    n, k = 6144, 512
    w = fdw.quantize_dense_weight_to_fp6(
        (torch.randn(n, k, device="cuda") * 0.1).to(torch.bfloat16)
    )
    x_static = (torch.randn(1, k, device="cuda") * 0.1).to(torch.bfloat16)

    # Eager warm passes (compiles kernels, creates buckets) — one on the
    # default stream, one on the capture-warmup side stream, mirroring the
    # serving flow (load-time warm + pre-capture eager runs).
    y_ref = fdw.dense_fp6_linear(x_static, w)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fdw.dense_fp6_linear(x_static, w)
    torch.cuda.current_stream().wait_stream(side)
    buckets_before = len(fdw._QUANT_SCRATCH)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_static = fdw.dense_fp6_linear(x_static, w)

    # Capture claimed an existing eager bucket: assignment recorded, and the
    # assigned buffers alias one of the retained eager entries.
    assert fdw._CAPTURE_ASSIGNED, "capture did not claim a bucket"
    assert len(fdw._QUANT_SCRATCH) == buckets_before
    assigned = next(iter(fdw._CAPTURE_ASSIGNED.values()))
    eager_ptrs = {e[0].packed_a_storage.data_ptr() for e in fdw._QUANT_SCRATCH.values()}
    assert assigned[0].packed_a_storage.data_ptr() in eager_ptrs

    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y_static, y_ref, rtol=0.0, atol=0.0)

    # Replay tracks new contents in the static input. The eager comparison uses
    # separate scratch because graph-claimed storage remains reserved.
    x_static.copy_((torch.randn(1, k, device="cuda") * 0.2).to(torch.bfloat16))
    graph.replay()
    torch.cuda.synchronize()
    y_replay = y_static.clone()
    y_eager = fdw.dense_fp6_linear(x_static, w)
    torch.testing.assert_close(y_replay, y_eager, rtol=0.0, atol=0.0)


def test_small_m_quant_scratch_resolves_device_ordinal_and_scopes_capture_check(
    monkeypatch,
):
    """Unindexed 'cuda' resolves current_device() and scopes capture checks to target device."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    import b12x.quantization.mxfp6 as mxfp6_pkg
    import b12x.quantization.mxfp6.fp6_dense_weights as fdw

    _clear_registries(fdw)
    active_device = [1]
    capturing_by_device = {0: True, 1: False}
    streams_by_device = {0: 0x1000, 1: 0x2000}
    alloc_devices: list[torch.device] = []
    capture_checks_on_device: list[int] = []

    @contextmanager
    def fake_device(dev):
        prev = active_device[0]
        active_device[0] = dev if isinstance(dev, int) else dev.index
        try:
            yield
        finally:
            active_device[0] = prev

    def fake_is_capturing():
        capture_checks_on_device.append(active_device[0])
        return capturing_by_device[active_device[0]]

    def fake_alloc(m_pad, k, *, device, emit="bytes"):
        alloc_devices.append(torch.device(device))
        return SimpleNamespace(tag=("out", m_pad, k, torch.device(device)))

    orig_zeros = torch.zeros
    orig_ones = torch.ones
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active_device[0])
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake_is_capturing)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda dev=None: SimpleNamespace(
            cuda_stream=streams_by_device[
                active_device[0] if dev is None else torch.device(dev).index
            ]
        ),
    )

    def fake_zeros(*a, device=None, **kw):
        alloc_devices.append(torch.device(device))
        return orig_zeros(*a, **kw)

    def fake_ones(*a, device=None, **kw):
        alloc_devices.append(torch.device(device))
        return orig_ones(*a, **kw)

    monkeypatch.setattr(mxfp6_pkg, "allocate_bf16_to_fp6_tma_outputs", fake_alloc)
    monkeypatch.setattr(torch, "zeros", fake_zeros)
    monkeypatch.setattr(torch, "ones", fake_ones)

    # Ambient device is 1 (not capturing), while device 0 IS capturing.
    # Passing unindexed torch.device("cuda") must resolve to ordinal 1, NOT 0.
    e1 = fdw._small_m_quant_scratch(128, 512, torch.device("cuda"))
    assert capture_checks_on_device == [1]
    assert alloc_devices == [torch.device("cuda", 1)] * 3
    assert ("cuda", 1, 0x2000, 128, 512) in fdw._QUANT_SCRATCH
    assert all(key[1] == 1 for key in fdw._QUANT_SCRATCH)

    # Ambient device is 0 (capturing), but explicit target cuda:1 is NOT capturing.
    active_device[0] = 0
    e1_again = fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 1))
    assert capture_checks_on_device == [1, 1]
    assert e1_again is e1

    # Ambient device is 0 (not capturing), while explicit target cuda:1 IS capturing.
    capturing_by_device[0] = False
    capturing_by_device[1] = True
    monkeypatch.setattr(fdw, "_active_capture_id", lambda _s: 777)
    claimed = fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 1))
    assert capture_checks_on_device == [1, 1, 1]
    assert claimed is e1
    assert ("cuda", 1, 0x2000, 777, 128, 512) in fdw._CAPTURE_ASSIGNED


def test_small_m_quant_scratch_capture_id_prevents_stream_handle_aba(monkeypatch):
    """Distinct capture IDs on a reused stream handle never alias claimed scratch."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    import b12x.quantization.mxfp6 as mxfp6_pkg
    import b12x.quantization.mxfp6.fp6_dense_weights as fdw

    _clear_registries(fdw)
    capturing = [False]
    stream_handle = [0xA000]
    capture_id = [0]

    @contextmanager
    def fake_device(_dev):
        yield

    orig_zeros = torch.zeros
    orig_ones = torch.ones
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _dev=None: SimpleNamespace(cuda_stream=stream_handle[0]),
    )
    monkeypatch.setattr(fdw, "_active_capture_id", lambda _s: capture_id[0])
    monkeypatch.setattr(
        mxfp6_pkg,
        "allocate_bf16_to_fp6_tma_outputs",
        lambda m_pad, k, *, device, emit="bytes": SimpleNamespace(id=object()),
    )
    monkeypatch.setattr(
        torch, "zeros", lambda *a, device=None, **kw: orig_zeros(*a, **kw)
    )
    monkeypatch.setattr(
        torch, "ones", lambda *a, device=None, **kw: orig_ones(*a, **kw)
    )

    # Prewarm two eager buckets on two distinct streams.
    stream_handle[0] = 0xA001
    b1 = fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 0))
    stream_handle[0] = 0xA002
    b2 = fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 0))
    assert b1 is not b2

    # Capture 101 on reused raw handle 0xBEEF claims one bucket and reuses it within capture 101.
    capturing[0] = True
    stream_handle[0] = 0xBEEF
    capture_id[0] = 101
    c1 = fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 0))
    assert fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 0)) is c1

    # Capture 202 on the EXACT SAME raw handle 0xBEEF must claim the second bucket, not alias c1.
    capture_id[0] = 202
    c2 = fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 0))
    assert c2 is not c1
    assert {id(c1), id(c2)} == {id(b1), id(b2)}
    assert fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 0)) is c2

    # Capture 303 on 0xBEEF with no unclaimed buckets left fails closed instead of aliasing.
    capture_id[0] = 303
    with pytest.raises(RuntimeError, match="prewarmed scratch bucket"):
        fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 0))


def test_small_m_quant_scratch_fails_closed_when_capture_id_unavailable(monkeypatch):
    """Unavailable or zero driver capture IDs fail closed without consuming prewarmed buckets."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    import b12x.quantization.mxfp6 as mxfp6_pkg
    import b12x.quantization.mxfp6.fp6_dense_weights as fdw

    # Synthetic small stream handles must never dereference libcuda.so.
    for synthetic in (0, 1, 0x1000, 0xBEEF):
        assert fdw._active_capture_id(synthetic) is None

    _clear_registries(fdw)
    capturing = [False]
    capture_id: list[int | None] = [None]

    @contextmanager
    def fake_device(_dev):
        yield

    orig_zeros = torch.zeros
    orig_ones = torch.ones
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _dev=None: SimpleNamespace(cuda_stream=0x20000),
    )
    monkeypatch.setattr(fdw, "_active_capture_id", lambda _s: capture_id[0])
    monkeypatch.setattr(
        mxfp6_pkg,
        "allocate_bf16_to_fp6_tma_outputs",
        lambda m_pad, k, *, device, emit="bytes": SimpleNamespace(id=object()),
    )
    monkeypatch.setattr(
        torch, "zeros", lambda *a, device=None, **kw: orig_zeros(*a, **kw)
    )
    monkeypatch.setattr(
        torch, "ones", lambda *a, device=None, **kw: orig_ones(*a, **kw)
    )

    prewarmed = fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 0))
    capturing[0] = True
    for bad_id in (None, 0):
        capture_id[0] = bad_id
        with pytest.raises(RuntimeError, match="valid active capture ID"):
            fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 0))
    # Failed capture queries must not assign or consume any prewarmed bucket.
    assert not fdw._CAPTURE_ASSIGNED
    assert not fdw._CAPTURE_CLAIMED
    capturing[0] = False
    assert fdw._small_m_quant_scratch(128, 512, torch.device("cuda", 0)) is prewarmed


@cuda_required
def test_two_sequential_graph_captures_on_same_stream_claim_distinct_buckets():
    """Two real CUDA graphs captured on the same stream get distinct capture IDs and buffers."""
    import b12x.quantization.mxfp6.fp6_dense_weights as fdw

    torch.manual_seed(1)
    _clear_registries(fdw)
    n, k = 6144, 512
    w = fdw.quantize_dense_weight_to_fp6(
        (torch.randn(n, k, device="cuda") * 0.1).to(torch.bfloat16)
    )
    x1 = (torch.randn(1, k, device="cuda") * 0.1).to(torch.bfloat16)
    x2 = (torch.randn(1, k, device="cuda") * 0.2).to(torch.bfloat16)

    # Prewarm two eager buckets on two distinct streams.
    y1_ref = fdw.dense_fp6_linear(x1, w)
    s_warm = torch.cuda.Stream()
    s_warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_warm):
        y2_ref = fdw.dense_fp6_linear(x2, w)
    torch.cuda.current_stream().wait_stream(s_warm)
    assert len(fdw._QUANT_SCRATCH) == 2

    # Capture two independent graphs sequentially on the EXACT same capture stream.
    cap_stream = torch.cuda.Stream()
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=cap_stream):
        y1_static = fdw.dense_fp6_linear(x1, w)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2, stream=cap_stream):
        y2_static = fdw.dense_fp6_linear(x2, w)

    assert len(fdw._CAPTURE_ASSIGNED) == 2
    keys = list(fdw._CAPTURE_ASSIGNED.keys())
    entries = list(fdw._CAPTURE_ASSIGNED.values())
    # Distinct non-zero driver capture IDs on the same stream handle.
    assert keys[0][2] == keys[1][2] == cap_stream.cuda_stream
    assert keys[0][3] != 0 and keys[1][3] != 0 and keys[0][3] != keys[1][3]
    assert (
        entries[0][0].packed_a_storage.data_ptr()
        != entries[1][0].packed_a_storage.data_ptr()
    )

    g1.replay()
    g2.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y1_static, y1_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(y2_static, y2_ref, rtol=0.0, atol=0.0)
