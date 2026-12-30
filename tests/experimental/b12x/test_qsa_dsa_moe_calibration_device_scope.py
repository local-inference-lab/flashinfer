"""CPU-simulated multi-GPU device scoping tests for QSA KV write, DSA schedule, and MoE calibration."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.attention.dsa_indexer import schedule_metadata as dsa_sched
from b12x.attention.qsa import _fp8_block128_kv as qsa_kv
from b12x.moe import calibration as moe_cal


class _MultiGpuHarness:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.active = 0
        self.entered: list[int] = []

        @contextmanager
        def _fake_device(dev):
            prev = self.active
            target = (
                (0 if dev.index is None else int(dev.index))
                if isinstance(dev, torch.device)
                else int(dev)
            )
            self.active = target
            self.entered.append(target)
            try:
                yield
            finally:
                self.active = prev

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: self.active)
        monkeypatch.setattr(torch.cuda, "device", _fake_device)


class _RecordingTritonKernel:
    def __init__(
        self,
        harness: _MultiGpuHarness,
        events: list[tuple[str, int]],
        name: str,
        *,
        fail: bool = False,
    ) -> None:
        self._harness = harness
        self._events = events
        self._name = name
        self._fail = fail

    def __getitem__(self, _grid):
        def _launch(*_args, **_kwargs):
            self._events.append((self._name, self._harness.active))
            if self._fail:
                raise RuntimeError(f"{self._name} boom")

        return _launch


def _qsa_operands(device: str):
    key = torch.empty((2, 2, 128), dtype=torch.bfloat16, device=device)
    value = torch.empty((2, 2, 128), dtype=torch.bfloat16, device=device)
    key_cache = torch.empty((2, 4, 2, 128), dtype=torch.float8_e4m3fn, device=device)
    value_cache = torch.empty((2, 4, 2, 128), dtype=torch.float8_e4m3fn, device=device)
    key_scales = torch.empty((2, 4, 2, 1), dtype=torch.float32, device=device)
    value_scales = torch.empty((2, 4, 2, 1), dtype=torch.float32, device=device)
    slots = torch.empty((2,), dtype=torch.int64, device=device)
    return key, value, key_cache, value_cache, key_scales, value_scales, slots


def test_qsa_write_fp8_block128_kv_scopes_eager_and_compile_only_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _MultiGpuHarness(monkeypatch)
    events: list[tuple[str, int]] = []
    monkeypatch.setattr(
        qsa_kv,
        "_write_fp8_block128_kv_kernel",
        _RecordingTritonKernel(harness, events, "qsa_kv"),
    )

    with FakeTensorMode():
        gpu1 = _qsa_operands("cuda:1")
        gpu0 = _qsa_operands("cuda:0")
        cpu = _qsa_operands("cpu")

        # Direct custom_op eager implementation scopes to cuda:1 and restores ambient 0.
        qsa_kv._write_fp8_block128_kv_op._init_fn(*gpu1, 0.0)
        assert harness.active == 0
        assert events == [("qsa_kv", 1)]

        # Direct custom_op rejects non-CUDA and mixed-device tensors symmetrically.
        with pytest.raises(ValueError, match="CUDA tensors"):
            qsa_kv._write_fp8_block128_kv_op._init_fn(*cpu, 0.0)
        for idx in range(7):
            mixed = list(gpu1)
            mixed[idx] = gpu0[idx]
            with pytest.raises(ValueError, match="share one device"):
                qsa_kv._write_fp8_block128_kv_op._init_fn(*mixed, 0.0)
            with pytest.raises(ValueError, match="share one device"):
                qsa_kv._write_fp8_block128_kv_op(*mixed, 0.0)

        # Compile-only launch_triton path also scopes to cuda:1.
        events.clear()
        monkeypatch.setattr(qsa_kv, "compile_only_launches_enabled", lambda: True)
        monkeypatch.setattr(
            qsa_kv,
            "launch_triton",
            lambda *_a, **_kw: events.append(("compile_only", harness.active)),
        )
        qsa_kv.write_fp8_block128_kv(*gpu1)
        assert harness.active == 0
        assert events == [("compile_only", 1)]


def test_dsa_schedule_metadata_triton_scopes_device_and_rejects_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _MultiGpuHarness(monkeypatch)
    events: list[tuple[str, int]] = []
    monkeypatch.setattr(
        dsa_sched,
        "_build_paged_mqa_schedule_triton",
        _RecordingTritonKernel(harness, events, "dsa_sched"),
    )

    with FakeTensorMode():
        ctx1 = torch.empty((4,), dtype=torch.int32, device="cuda:1")
        out1 = torch.empty((49, 2), dtype=torch.int32, device="cuda:1")
        out0 = torch.empty((49, 2), dtype=torch.int32, device="cuda:0")
        ctx_cpu = torch.empty((4,), dtype=torch.int32, device="cpu")

    dsa_sched.build_paged_mqa_schedule_metadata_triton(
        ctx1, block_kv=64, num_sms=48, pages_per_split=1, out=out1
    )
    assert harness.active == 0
    assert events == [("dsa_sched", 1)]

    with pytest.raises(ValueError, match="share one device"):
        dsa_sched.build_paged_mqa_schedule_metadata_triton(
            ctx1, block_kv=64, num_sms=48, pages_per_split=1, out=out0
        )
    with pytest.raises(ValueError, match="share one device"):
        dsa_sched.build_paged_mqa_schedule_metadata_triton(
            ctx_cpu, block_kv=64, num_sms=48, pages_per_split=1, out=out1
        )


class _RecordingSlotTensor:
    """Minimal sliceable CUDA-device tensor stub so `.fill_(-1)` runs on CPU-only torch."""

    def __init__(
        self,
        device: str,
        size: int,
        harness: _MultiGpuHarness,
        events: list[tuple[str, int]],
    ) -> None:
        self.device = torch.device(device)
        self._size = size
        self._harness = harness
        self._events = events

    def numel(self) -> int:
        return self._size

    def __getitem__(self, _idx) -> _RecordingSlotTensor:
        return self

    def fill_(self, _val: int) -> _RecordingSlotTensor:
        self._events.append(("fill_slots", self._harness.active))
        return self


def _route_buffers(
    device: str, harness: _MultiGpuHarness, events: list[tuple[str, int]]
) -> moe_cal.RouteInputBuffers:
    return moe_cal.RouteInputBuffers(
        enabled=torch.empty((1,), dtype=torch.int32, device=device),
        epoch_counter=torch.empty((1,), dtype=torch.int64, device=device),
        epoch=torch.empty((1,), dtype=torch.int64, device=device),
        tokens_routed=torch.empty((4,), dtype=torch.int64, device=device),
        gate_sum=torch.empty((4,), dtype=torch.float64, device=device),
        gate_sq_sum=torch.empty((4,), dtype=torch.float64, device=device),
        input_sq_sum=torch.empty((2, 8), dtype=torch.float32, device=device),
        input_weight_sum=torch.empty((2,), dtype=torch.float64, device=device),
        input_count=torch.empty((2,), dtype=torch.int64, device=device),
        sample_cursor=torch.empty((1,), dtype=torch.int64, device=device),
        sample_dropped=torch.empty((1,), dtype=torch.int64, device=device),
        sample_slots=_RecordingSlotTensor(device, 3, harness, events),  # type: ignore[arg-type]
        sample_values=torch.empty((4, 8), dtype=torch.bfloat16, device=device),
        sample_weight=torch.empty((4,), dtype=torch.float32, device=device),
        sample_observation=torch.empty((4,), dtype=torch.int64, device=device),
        sample_experts=torch.empty((4, 2), dtype=torch.int32, device=device),
        sample_gates=torch.empty((4, 2), dtype=torch.float32, device=device),
        sample_split=torch.empty((4,), dtype=torch.int8, device=device),
    )


def _mid_buffers(
    device: str, harness: _MultiGpuHarness, events: list[tuple[str, int]]
) -> moe_cal.MidBuffers:
    return moe_cal.MidBuffers(
        enabled=torch.empty((1,), dtype=torch.int32, device=device),
        epoch=torch.empty((1,), dtype=torch.int64, device=device),
        mid_sq_sum=torch.empty((4, 8), dtype=torch.float32, device=device),
        mid_weight_sum=torch.empty((4,), dtype=torch.float64, device=device),
        mid_count=torch.empty((4,), dtype=torch.int64, device=device),
        sample_cursor=torch.empty((1,), dtype=torch.int64, device=device),
        sample_dropped=torch.empty((1,), dtype=torch.int64, device=device),
        sample_slots=_RecordingSlotTensor(device, 6, harness, events),  # type: ignore[arg-type]
        sample_values=torch.empty((4, 8), dtype=torch.bfloat16, device=device),
        sample_weight=torch.empty((4,), dtype=torch.float32, device=device),
        sample_observation=torch.empty((4,), dtype=torch.int64, device=device),
        sample_expert=torch.empty((4,), dtype=torch.int32, device=device),
        sample_split=torch.empty((4,), dtype=torch.int8, device=device),
    )


def test_moe_calibration_scopes_all_four_entrypoints_and_validates_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _MultiGpuHarness(monkeypatch)
    events: list[tuple[str, int]] = []
    for kernel_name in (
        "_advance_epoch_kernel",
        "_route_stats_kernel",
        "_input_moment_kernel",
        "_input_sample_meta_kernel",
        "_sample_values_kernel",
        "_paired_sample_values_kernel",
        "_unscale_route_rows_kernel",
        "_mid_moment_kernel",
        "_mid_sample_meta_kernel",
    ):
        monkeypatch.setattr(
            moe_cal,
            kernel_name,
            _RecordingTritonKernel(harness, events, kernel_name),
        )

    with FakeTensorMode():
        x = torch.empty((3, 8), dtype=torch.bfloat16, device="cuda:1")
        topk_w = torch.empty((3, 2), dtype=torch.float32, device="cuda:1")
        topk_i = torch.empty((3, 2), dtype=torch.int32, device="cuda:1")
        is_pad = torch.empty((3,), dtype=torch.bool, device="cuda:1")
        rb1 = _route_buffers("cuda:1", harness, events)
        rb0 = _route_buffers("cuda:0", harness, events)
        rb_cpu = _route_buffers("cpu", harness, events)
        mb1 = _mid_buffers("cuda:1", harness, events)
        mb0 = _mid_buffers("cuda:0", harness, events)

        # 1. collect_route_input
        moe_cal.collect_route_input(
            x,
            topk_w,
            topk_i,
            is_pad,
            rb1,
            num_experts=4,
            expert_begin=0,
            expert_end=2,
            moment_sample_rate=1,
            hessian_sample_rate=1,
            validation_modulus=2,
            collect_routing=True,
        )
        assert harness.active == 0
        assert events == [
            ("_advance_epoch_kernel", 1),
            ("_route_stats_kernel", 1),
            ("_input_moment_kernel", 1),
            ("fill_slots", 1),
            ("_input_sample_meta_kernel", 1),
            ("_sample_values_kernel", 1),
        ]

        # Mismatched buffer device & non-CUDA rejected before any launch.
        events.clear()
        with pytest.raises(ValueError, match="share one CUDA device"):
            moe_cal.collect_route_input(
                x,
                topk_w,
                topk_i,
                is_pad,
                replace(rb1, sample_split=rb0.sample_split),
                num_experts=4,
                expert_begin=0,
                expert_end=2,
                moment_sample_rate=1,
                hessian_sample_rate=1,
                validation_modulus=2,
                collect_routing=True,
            )
        with pytest.raises(ValueError, match="requires CUDA tensors"):
            moe_cal.collect_route_input(
                torch.empty((3, 8), dtype=torch.bfloat16, device="cpu"),
                torch.empty((3, 2), dtype=torch.float32, device="cpu"),
                torch.empty((3, 2), dtype=torch.int32, device="cpu"),
                torch.empty((3,), dtype=torch.bool, device="cpu"),
                rb_cpu,
                num_experts=4,
                expert_begin=0,
                expert_end=2,
                moment_sample_rate=1,
                hessian_sample_rate=1,
                validation_modulus=2,
                collect_routing=True,
            )
        assert events == []

        # 2. collect_paired_token_rows
        paired_out = torch.empty((4, 8), dtype=torch.bfloat16, device="cuda:1")
        paired_ready = torch.empty((4,), dtype=torch.int8, device="cuda:1")
        moe_cal.collect_paired_token_rows(x, rb1.sample_slots, paired_out, paired_ready)
        assert harness.active == 0
        assert events == [("_paired_sample_values_kernel", 1)]
        with pytest.raises(ValueError, match="share one CUDA device"):
            moe_cal.collect_paired_token_rows(
                x, rb0.sample_slots, paired_out, paired_ready
            )

        # 3. unscale_route_rows_
        events.clear()
        vals = torch.empty((6, 8), dtype=torch.bfloat16, device="cuda:1")
        emap = torch.empty((4,), dtype=torch.int32, device="cuda:1")
        scales = torch.empty((4 * 8,), dtype=torch.float32, device="cuda:1")
        moe_cal.unscale_route_rows_(
            vals, topk_i, emap, scales, num_experts=4, scale_stride=8
        )
        assert harness.active == 0
        assert events == [("_unscale_route_rows_kernel", 1)]
        with pytest.raises(ValueError, match="share one CUDA device"):
            moe_cal.unscale_route_rows_(
                vals,
                topk_i,
                emap,
                torch.empty((4 * 8,), dtype=torch.float32, device="cuda:0"),
                num_experts=4,
                scale_stride=8,
            )

        # 4. collect_mid
        events.clear()
        moe_cal.collect_mid(
            vals,
            topk_w,
            topk_i,
            emap,
            is_pad,
            mb1,
            num_experts=4,
            width=8,
            source_stride=8,
            moment_sample_rate=1,
            hessian_sample_rate=1,
            validation_modulus=2,
        )
        assert harness.active == 0
        assert events == [
            ("_mid_moment_kernel", 1),
            ("fill_slots", 1),
            ("_mid_sample_meta_kernel", 1),
            ("_sample_values_kernel", 1),
        ]
        with pytest.raises(ValueError, match="share one CUDA device"):
            moe_cal.collect_mid(
                vals,
                topk_w,
                topk_i,
                emap,
                is_pad,
                replace(mb1, mid_count=mb0.mid_count),
                num_experts=4,
                width=8,
                source_stride=8,
                moment_sample_rate=1,
                hessian_sample_rate=1,
                validation_modulus=2,
            )
