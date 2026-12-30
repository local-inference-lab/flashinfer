"""CPU-simulated multi-GPU device scoping and warm-cache validation tests for _island_ro_cute."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from b12x.comm.pcie import _island_ro_cute as ro_cute


class _MultiGpuHarness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.active = 0
        self.compile_events: list[tuple[str, int]] = []
        self.stream_events: list[tuple[object, object, int]] = []
        self.sms_events: list[tuple[int, object, object, int]] = []
        self.launch_events: list[tuple[str, int, object]] = []

        @contextmanager
        def _fake_device(dev):
            prev = self.active
            target = (
                (0 if dev.index is None else int(dev.index))
                if isinstance(dev, torch.device)
                else int(dev)
            )
            self.active = target
            try:
                yield
            finally:
                self.active = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)

        def _fake_current_stream():
            self.compile_events.append(("current_cuda_stream", self.active))
            return 0x1000 + self.active

        def _fake_stream_from_int(stream_int, *, device=None):
            self.stream_events.append((stream_int, device, self.active))
            return 0x2000 + self.active if stream_int is None else int(stream_int)

        def _fake_require_min_sms(min_sms, *, device=None, stream=None, owner=""):
            del owner
            self.sms_events.append((int(min_sms), device, stream, self.active))

        def _fake_compile(launch, *args, compile_spec=None, **_kwargs):
            del launch, args
            name = compile_spec.kernel_id if compile_spec is not None else "unknown"
            self.compile_events.append((name, self.active))

            def _raw(*call_args):
                self.launch_events.append((name, self.active, call_args[-1]))

            return _raw

        monkeypatch.setattr(ro_cute, "current_cuda_stream", _fake_current_stream)
        monkeypatch.setattr(
            ro_cute, "cuda_stream_from_int_or_current", _fake_stream_from_int
        )
        monkeypatch.setattr(ro_cute, "require_min_compute_sms", _fake_require_min_sms)
        monkeypatch.setattr(ro_cute, "b12x_compile", _fake_compile)
        monkeypatch.setattr(ro_cute, "make_ptr", lambda _ty, addr, *_a, **_kw: addr)
        monkeypatch.setattr(ro_cute, "attach_programs", lambda fn, _raw: fn)


_SLABS = tuple(256 * (i + 1) for i in range(16))


def test_all_four_island_ro_launchers_scope_compile_and_runtime_to_device_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _MultiGpuHarness(monkeypatch)
    for factory in (
        ro_cute.get_island_ro_allreduce_launcher,
        ro_cute.get_island_ro_norm3584_launcher,
        ro_cute.get_island_ro_resnorm7168_launcher,
        ro_cute.get_island_ro_mix7168_launcher,
    ):
        factory.cache_clear()

    ar = ro_cute.get_island_ro_allreduce_launcher(0, 8, 1)
    ar(_SLABS, 1024, 2048, 0, 1 << 20, 64, stream=None)
    ar(_SLABS, 1024, 2048, 0, 1 << 20, 64, stream=0x9990)

    n3584 = ro_cute.get_island_ro_norm3584_launcher(0, 4, 1)
    n3584(_SLABS, 1024, 2048, 4096, 8192, 0, 1 << 20, 1e-6, stream=None)

    rn7168 = ro_cute.get_island_ro_resnorm7168_launcher(0, 4, 1)
    rn7168(_SLABS, 1024, 2048, 4096, 8192, 12288, 0, 1 << 20, 7168, 7168, 7168, 1e-6)

    mix7168 = ro_cute.get_island_ro_mix7168_launcher(0, 4, 2, 1, 1, False, False, 1)
    mix7168(
        _SLABS,
        1024,
        2048,
        4096,
        8192,
        12288,
        16384,
        20480,
        24576,
        0,
        1 << 20,
        7168,
        7168,
        7168,
        7168,
        7168,
        1e-6,
        1e-6,
    )

    assert harness.active == 0
    assert len(harness.compile_events) == 8
    assert all(dev == 1 for _, dev in harness.compile_events)
    assert len(harness.stream_events) == 5
    assert all(dev == 1 and active == 1 for _, dev, active in harness.stream_events)
    assert len(harness.sms_events) == 5
    assert all(dev == 1 and active == 1 for _, dev, _, active in harness.sms_events)
    assert len(harness.launch_events) == 5
    assert all(active == 1 for _, active, _ in harness.launch_events)
    assert harness.launch_events[0][2] == 0x2001
    assert harness.launch_events[1][2] == 0x9990


@pytest.mark.parametrize("bad_device", [True, False, 0.0, 1.0, -1, "cuda:0"])
def test_island_ro_launchers_reject_invalid_device_index_even_on_warm_cache(
    monkeypatch: pytest.MonkeyPatch,
    bad_device: object,
) -> None:
    _MultiGpuHarness(monkeypatch)
    # Warm every cache with valid integer ordinals 0 and 1 first (NO cache_clear before bad calls!).
    for ord_idx in (0, 1):
        ro_cute.get_island_ro_allreduce_launcher(0, 8, ord_idx)
        ro_cute.get_island_ro_norm3584_launcher(0, 4, ord_idx)
        ro_cute.get_island_ro_resnorm7168_launcher(0, 4, ord_idx)
        ro_cute.get_island_ro_mix7168_launcher(0, 4, 2, 1, 1, False, False, ord_idx)

    # Both positional and keyword invalid device_index must fail on warm caches.
    with pytest.raises(ValueError, match="non-negative integer"):
        ro_cute.get_island_ro_allreduce_launcher(0, 8, bad_device)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        ro_cute.get_island_ro_allreduce_launcher(0, 8, device_index=bad_device)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-negative integer"):
        ro_cute.get_island_ro_norm3584_launcher(0, 4, bad_device)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        ro_cute.get_island_ro_norm3584_launcher(0, 4, device_index=bad_device)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-negative integer"):
        ro_cute.get_island_ro_resnorm7168_launcher(0, 4, bad_device)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        ro_cute.get_island_ro_resnorm7168_launcher(0, 4, device_index=bad_device)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-negative integer"):
        ro_cute.get_island_ro_mix7168_launcher(0, 4, 2, 1, 1, False, False, bad_device)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        ro_cute.get_island_ro_mix7168_launcher(
            0,
            4,
            2,
            1,
            1,
            False,
            False,
            device_index=bad_device,  # type: ignore[arg-type]
        )
