"""CPU contract tests for RoCE fused addend all-reduce and barrier-free gated all-gather."""

from __future__ import annotations

import contextlib
import threading
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.roce._allgather_cute import _RoceAllGatherLaunch
from b12x.comm.roce._oneshot_cute import _RoceOneshotLaunch
from b12x.comm.roce._preparation import _PreparedRoce
from b12x.comm.roce._scatter_gather_cute import _RoceScatterGatherLaunch
from b12x.comm.roce._twoshot_cute import _RoceTwoshotLaunch
from b12x.comm.roce.roce_oneshot import RoceOneshotAllReduce


class _FakeCudaTensor:
    """Minimal tensor double simulating CUDA placement and pointer alignment on CPU."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        ptr: int,
        *,
        device: torch.device | None = None,
        is_cuda: bool = True,
        contiguous: bool = True,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self._ptr = int(ptr)
        self.device = torch.device("cuda", 0) if device is None else device
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self._elem_size = torch.empty((), dtype=dtype).element_size()

    def dim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        total = 1
        for size in self.shape:
            total *= size
        return total

    def element_size(self) -> int:
        return self._elem_size

    def data_ptr(self) -> int:
        return self._ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def is_complex(self) -> bool:
        return self.dtype.is_complex

    @property
    def is_sparse(self) -> bool:
        return False


def _make_runtime(
    *, pipe_bytes: int = 1 << 20, pipe_threshold: int = 1 << 16
) -> RoceOneshotAllReduce:
    rt = object.__new__(RoceOneshotAllReduce)
    rt.device = torch.device("cuda", 0)
    rt.rank = 1
    rt.world_size = 4
    rt._closed = False
    rt._lock = threading.Lock()
    rt._proxy = object()
    rt._align_buffers = None
    rt._gather_buffers = None
    rt.max_size = 1 << 16
    rt.max_gather_bytes = 1 << 20
    rt.pipe_bytes = pipe_bytes
    rt.pipe_threshold = pipe_threshold
    rt._pipe_blocks = 4
    rt._pipe_chunk_packs = 8192
    rt._threads = 512
    rt._blocks = 8
    rt._counter_classes = 4
    rt.rail_count = 2
    rt.ring = False
    rt.ring_open = False
    rt.spin_limit = 1000
    rt._region = _FakeCudaTensor((1024,), torch.uint8, 0x10000000)
    rt._layout = SimpleNamespace(
        slots=2,
        flag_stride=16,
        max_chunks=32,
        pipe_send_off=0x1000,
        pipe_recv_off=0x2000,
        pipe_flag_off=0x3000,
        shard_cap=0x4000,
    )
    rt._recv_base = 0x20000000
    rt._flag_base = 0x30000000
    rt._send_base = 0x40000000
    rt._ctrl_base = 0x50000000
    rt._slot_bytes = 4096
    rt._epoch_address = 0x60000000
    rt._pipe_counter_address = 0x70000000
    rt._poison_address = 0x80000000
    rt.check_health = lambda: None
    rt._order_stream = lambda capturing: None
    rt._mark_stream = lambda capturing: None
    return rt


@pytest.fixture
def fake_cuda_ctx(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def test_roce_launcher_classes_and_scatter_gather_inheritance():
    oneshot = _RoceOneshotLaunch("bfloat16", 4, 1, 512, 2, 16, 2)
    twoshot = _RoceTwoshotLaunch("bfloat16", 4, 1, 512, 16, 2, 32)
    sg_rs = _RoceScatterGatherLaunch("reduce_scatter", "bfloat16", 4, 1, 512, 16, 2, 32)
    sg_gs = _RoceScatterGatherLaunch("gather_shards", "bfloat16", 4, 1, 512, 16, 2, 32)
    ag = _RoceAllGatherLaunch(4, 1, 512, 2, 16, 2)
    assert hasattr(oneshot, "_load_effective_words")
    assert hasattr(twoshot, "_load_effective_words")
    assert hasattr(sg_rs, "_shard_start")
    assert hasattr(sg_gs, "_gather_dst_offset")
    assert ag._world_size == 4


def test_roce_runtime_capabilities():
    from b12x.comm.roce.roce_oneshot import default_pipe_threshold

    rt = _make_runtime()
    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={},
        gather_launcher=lambda *args, **kwargs: None,
        twoshot_launchers={},
    )
    assert rt.supports_all_peer_auxiliary is True
    assert rt.supports_gated_all_gather is True
    assert prepared.supports_gated_all_gather is True
    assert default_pipe_threshold(2) == 2 << 20
    assert default_pipe_threshold(3) == 1 << 20
    assert default_pipe_threshold(4) == 256 << 10
    assert default_pipe_threshold(8) == 1 << 20


def test_roce_all_reduce_fused_addend_aligned_and_twoshot(fake_cuda_ctx):
    rt = _make_runtime()
    oneshot_calls = []
    twoshot_calls = []
    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={
            torch.bfloat16: lambda *args, **kwargs: oneshot_calls.append((args, kwargs))
        },
        gather_launcher=lambda *args, **kwargs: None,
        twoshot_launchers={
            torch.bfloat16: lambda *args, **kwargs: twoshot_calls.append((args, kwargs))
        },
    )

    # Oneshot aligned addend passes addend_address directly with zero extra kernels.
    inp = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10000100)
    addend = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10002100)
    out = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10004100)
    res = prepared.all_reduce(inp, out=out, addend=addend)
    assert res is out
    assert len(oneshot_calls) == 1
    assert oneshot_calls[0][1] == {"addend_address": 0x10002100}

    # Twoshot aligned addend forwards addend_address to twoshot launcher.
    big_inp = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10010000)
    big_add = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10030000)
    big_out = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10050000)
    res_big = prepared.all_reduce(big_inp, out=big_out, addend=big_add)
    assert res_big is big_out
    assert len(twoshot_calls) == 1
    assert twoshot_calls[0][1] == {"addend_address": 0x10030000}


def test_roce_all_reduce_addend_alignment_and_validation(fake_cuda_ctx, monkeypatch):
    rt = _make_runtime()
    oneshot_calls = []
    scratch_adds = []
    scratch = torch.zeros(512, dtype=torch.bfloat16)

    class _ScratchTensor(_FakeCudaTensor):
        pass

    scratch_stub = _ScratchTensor((8, 64), torch.bfloat16, 0x10008000)
    rt._aligned_scratch = lambda which, like: scratch_stub
    monkeypatch.setattr(
        torch, "add", lambda a, b, *, out: scratch_adds.append((a, b, out)) or out
    )

    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={
            torch.bfloat16: lambda *args, **kwargs: oneshot_calls.append((args, kwargs))
        },
        gather_launcher=lambda *args, **kwargs: None,
        twoshot_launchers={torch.bfloat16: lambda *args, **kwargs: None},
    )

    # Unaligned addend on oneshot falls back cleanly to scratch add + addend_address=0.
    inp = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10000100)
    bad_addend = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10002102)
    out = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10004100)
    prepared.all_reduce(inp, out=out, addend=bad_addend)
    assert len(scratch_adds) == 1
    assert scratch_adds[0][2] is scratch_stub
    assert oneshot_calls[-1][0][0] == scratch_stub.data_ptr()
    assert oneshot_calls[-1][1] == {"addend_address": 0}

    # Mismatched addend shape/dtype/device/contiguity raises ValueError.
    for bad in (
        _FakeCudaTensor((8, 32), torch.bfloat16, 0x10002100),
        _FakeCudaTensor((8, 64), torch.float16, 0x10002100),
        _FakeCudaTensor(
            (8, 64), torch.bfloat16, 0x10002100, device=torch.device("cuda", 1)
        ),
        _FakeCudaTensor((8, 64), torch.bfloat16, 0x10002100, contiguous=False),
    ):
        with pytest.raises(ValueError, match="addend must be"):
            prepared.all_reduce(inp, out=out, addend=bad)

    # Unaligned addend on two-shot rejects explicitly.
    big_inp = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10010000)
    big_bad_add = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10030002)
    big_out = _FakeCudaTensor((64, 1024), torch.bfloat16, 0x10050000)
    with pytest.raises(ValueError, match="16-byte aligned"):
        prepared.all_reduce(big_inp, out=big_out, addend=big_bad_add)
    del scratch


def test_roce_all_gather_gated_validation_and_forwarding(fake_cuda_ctx):
    rt = _make_runtime()
    gather_calls = []
    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={},
        gather_launcher=lambda *args, **kwargs: gather_calls.append((args, kwargs)),
        twoshot_launchers={},
    )

    inp = _FakeCudaTensor((1, 2048), torch.bfloat16, 0x10000100)
    out = _FakeCudaTensor((1, 8192), torch.bfloat16, 0x10004100)
    gate = _FakeCudaTensor((1,), torch.int32, 0x10009004)

    res = rt._run_prepared_all_gather(
        inp, prepared=prepared, dim=-1, out=out, gate=gate
    )
    assert res is out
    assert len(gather_calls) == 1
    assert gather_calls[0][0][-1] == 0x10009004

    res_pub = rt.run_prepared_all_gather(
        inp, prepared=prepared, dim=-1, out=out, gate=gate
    )
    assert res_pub is out
    assert len(gather_calls) == 2
    assert gather_calls[1][0][-1] == 0x10009004

    rt._run_prepared_all_gather(inp, prepared=prepared, dim=-1, out=out, gate=None)
    assert gather_calls[2][0][-1] == 0

    # Invalid gates raise ValueError.
    for bad_gate in (
        _FakeCudaTensor((1,), torch.int32, 0x10009004, is_cuda=False),
        _FakeCudaTensor((1,), torch.int32, 0x10009004, device=torch.device("cuda", 1)),
        _FakeCudaTensor((1,), torch.int64, 0x10009004),
        _FakeCudaTensor((2,), torch.int32, 0x10009004),
        _FakeCudaTensor((1,), torch.int32, 0x10009004, contiguous=False),
        _FakeCudaTensor((1,), torch.int32, 0x10009002),
    ):
        with pytest.raises(ValueError, match="gated RoCE all-gather"):
            rt._run_prepared_all_gather(
                inp, prepared=prepared, dim=-1, out=out, gate=bad_gate
            )

    # Non-direct layout with gate (e.g. unaligned out or non-16B-aligned last dim) raises ValueError.
    bad_out = _FakeCudaTensor((1, 8192), torch.bfloat16, 0x10004102)
    with pytest.raises(ValueError, match="direct layout"):
        rt._run_prepared_all_gather(
            inp, prepared=prepared, dim=-1, out=bad_out, gate=gate
        )

    odd_inp = _FakeCudaTensor((2, 4), torch.bfloat16, 0x10000100)
    odd_out = _FakeCudaTensor((2, 16), torch.bfloat16, 0x10004100)
    with pytest.raises(ValueError, match="direct layout"):
        rt._run_prepared_all_gather(
            odd_inp, prepared=prepared, dim=-1, out=odd_out, gate=gate
        )


def test_roce_ring2_fused_addend_forwarding(fake_cuda_ctx):
    rt = _make_runtime()
    rt.ring = True
    rt.ring_open = False
    rt._ring2_step1_ready_address = 0x90000000
    rt._ring2_step2_ready_address = 0x90001000
    rt._ring2_stage2_counter_address = lambda _blocks: 0x90002000

    ring2_calls = []
    prepared = _PreparedRoce(
        runtime=rt,
        reduce_launchers={torch.bfloat16: lambda *args, **kwargs: None},
        gather_launcher=lambda *args, **kwargs: None,
        twoshot_launchers={torch.bfloat16: lambda *args, **kwargs: None},
        ring2_launchers={
            torch.bfloat16: lambda *args, **kwargs: ring2_calls.append((args, kwargs))
        },
    )

    inp = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10000100)
    addend = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10002100)
    out = _FakeCudaTensor((8, 64), torch.bfloat16, 0x10004100)
    res = prepared.all_reduce(inp, out=out, addend=addend)
    assert res is out
    assert len(ring2_calls) == 1
    assert ring2_calls[0][0][0] == 0x10000100
    assert ring2_calls[0][0][1] == 0x10002100
    assert ring2_calls[0][0][2] == 0x10004100
    assert ring2_calls[0][0][3] == 1
