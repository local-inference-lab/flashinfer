"""Multi-GPU CUDA device, stream, and capture scoping tests for b12x."""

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
    """CPU-backed torch.Tensor subclass reporting a chosen CUDA device ordinal."""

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

    def detach(self):  # type: ignore[override]
        return self

    def cpu(self, *args, **kwargs):  # type: ignore[override]
        return torch.Tensor.as_subclass(self, torch.Tensor).cpu(*args, **kwargs)


def _install_two_ordinal_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    capturing_by_ordinal: dict[int, bool] | None = None,
):
    """Simulate two CUDA ordinals (ambient GPU 0 vs target GPU 1)."""
    active = [0]
    capturing = dict(capturing_by_ordinal or {0: False, 1: False})
    streams = {
        0: SimpleNamespace(
            cuda_stream=0xAAA0,
            device=torch.device("cuda", 0),
            wait_event=lambda _ev: None,
        ),
        1: SimpleNamespace(
            cuda_stream=0xBBB1,
            device=torch.device("cuda", 1),
            wait_event=lambda _ev: None,
        ),
    }
    capture_queries: list[int] = []
    stream_queries: list[tuple[object, int]] = []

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

    def fake_current_stream(dev=None):
        if dev is None:
            ordinal = active[0]
        elif isinstance(dev, int):
            ordinal = dev
        else:
            d = torch.device(dev)
            ordinal = active[0] if d.index is None else int(d.index)
        stream_queries.append((dev, ordinal))
        return streams[ordinal]

    def fake_is_capturing() -> bool:
        capture_queries.append(active[0])
        return bool(capturing[active[0]])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active[0])
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "current_stream", fake_current_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake_is_capturing)
    return active, capturing, streams, capture_queries, stream_queries


def test_island_copy_scopes_current_stream_device_and_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import _island_copy, _island_ws_cute

    active, _capturing, streams, _capture_queries, stream_queries = (
        _install_two_ordinal_env(monkeypatch)
    )
    compile_ordinals: list[int] = []
    launch_events: list[tuple[int, int]] = []
    require_events: list[tuple[int, object, object, str]] = []
    ipc_events: list[tuple[int, int]] = []

    def fake_compile(_name, _key, _obj, *_args):
        compile_ordinals.append(active[0])

        def raw(*call_args):
            launch_events.append((active[0], int(call_args[-1])))

        return raw

    def fake_require(required_sms, *, device=None, stream=None, owner=""):
        require_events.append((active[0], device, int(stream), owner))
        return int(required_sms)

    monkeypatch.setattr(_island_copy, "_compile", fake_compile)
    monkeypatch.setattr(_island_copy, "require_min_compute_sms", fake_require)

    class _FakeEvent:
        def record(self, _stream) -> None:
            pass

    class _FakeStream:
        def __init__(self, handle: int, dev: torch.device) -> None:
            self.cuda_stream = handle
            self.device = dev

        def wait_event(self, _ev) -> None:
            pass

    class _FakeIPC:
        def cudaMemcpyAsync(self, _dst, _src, _nbytes, stream) -> None:
            ipc_events.append((active[0], int(stream)))

    dev1 = torch.device("cuda", 1)
    transport = _FakeStream(0xCCC1, dev1)
    link = SimpleNamespace(
        stream=transport,
        started=_FakeEvent(),
        finished=_FakeEvent(),
        ipc=_FakeIPC(),
    )
    slabs16 = tuple(256 * (i + 1) for i in range(16))

    _island_copy.get_packet_programs.cache_clear()
    _island_copy.get_reduce_scatter_programs.cache_clear()
    _island_copy.get_all_gather_programs.cache_clear()
    _island_copy.get_row_to_col_all_to_all_programs.cache_clear()
    try:
        # 1. get_packet_programs compile + run(..., stream=None)
        pkt = _island_copy.get_packet_programs(0, 256, 1)
        assert compile_ordinals and set(compile_ordinals) == {1}
        assert active[0] == 0

        pkt.run(link, slabs16, 16, 32, 0, 4096, 8192, 256, 128, 8, stream=None)
        assert active[0] == 0
        assert stream_queries[-1] == (dev1, 1)
        assert require_events[-1] == (
            1,
            dev1,
            streams[1].cuda_stream,
            "PCIe island copy rendezvous",
        )
        assert launch_events and all(ord_ == 1 for ord_, _ in launch_events)
        assert streams[1].cuda_stream in {s for _, s in launch_events}
        assert streams[0].cuda_stream not in {s for _, s in launch_events}
        assert ipc_events and all(ord_ == 1 for ord_, _ in ipc_events)

        # 2. Direct _setup_packet_context(..., stream=None)
        require_events.clear()
        stream_queries.clear()
        ctx = _island_copy._setup_packet_context(
            0,
            link,
            slabs16,
            8192,
            256,
            8,
            8,
            None,
            0,
            lambda *_a: None,
            lambda *_a: None,
        )
        assert active[0] == 0
        assert ctx[0] is streams[1]
        assert int(ctx[1]) == streams[1].cuda_stream
        assert stream_queries == [(dev1, 1)]
        assert require_events == [
            (1, dev1, streams[1].cuda_stream, "PCIe island copy rendezvous")
        ]

        # 3. ws_ro reduce_scatter and all_gather run_ws(..., stream=None)
        ws_rs_events: list[tuple[int, int]] = []
        ws_ag_events: list[tuple[int, int]] = []

        def fake_ws_rs(*args):
            ws_rs_events.append((active[0], int(args[-1])))

        def fake_ws_ag(*args):
            ws_ag_events.append((active[0], int(args[-1])))

        monkeypatch.setattr(
            _island_ws_cute, "get_ws_rs_kernel", lambda _r, _d: fake_ws_rs
        )
        monkeypatch.setattr(
            _island_ws_cute, "get_ws_ag_kernel", lambda _r, _d: fake_ws_ag
        )

        require_events.clear()
        rs_prog = _island_copy.get_reduce_scatter_programs(0, 256, 1, transport="ws_ro")
        ws_slot = _island_ws_cute.WS_FLAG_RESERVE_BYTES + 65536
        rs_prog.run(
            link,
            slabs16,
            16,
            32,
            0,
            4096,
            8192,
            65536,
            256,
            8,
            stream=None,
            ws_offset=4096,
            ws_slot_bytes=ws_slot,
        )
        assert active[0] == 0
        assert ws_rs_events == [(1, streams[1].cuda_stream)]
        assert require_events[-1] == (
            1,
            dev1,
            streams[1].cuda_stream,
            "PCIe island ws_ro RS",
        )

        require_events.clear()
        ag_prog = _island_copy.get_all_gather_programs(0, 256, 1, transport="ws_ro")
        ag_prog.run(
            link,
            slabs16,
            16,
            32,
            0,
            4096,
            8192,
            65536,
            16,
            8,
            stream=None,
            ws_offset=4096,
            ws_slot_bytes=ws_slot,
        )
        assert active[0] == 0
        assert ws_ag_events == [(1, streams[1].cuda_stream)]
        assert require_events[-1] == (
            1,
            dev1,
            streams[1].cuda_stream,
            "PCIe island ws_ro AG",
        )

        # 4. row_to_col_all_to_all (a2a_bulk=True)
        require_events.clear()
        launch_events.clear()
        a2a_prog = _island_copy.get_row_to_col_all_to_all_programs(
            0, 256, 1, a2a_bulk=True
        )
        a2a_prog.run(
            link,
            slabs16,
            16,
            32,
            0,
            4096,
            8192,
            65536,
            1,
            8,
            8,
            stream=None,
            a2a_off=4096,
        )
        assert active[0] == 0
        assert require_events[-1] == (
            1,
            dev1,
            streams[1].cuda_stream,
            "PCIe island A2A4x4Bulk",
        )
        assert launch_events == [(1, streams[1].cuda_stream)]

        # 5. sm_local reduce_scatter and all_gather run(..., stream=None)
        require_events.clear()
        launch_events.clear()
        ipc_events.clear()
        rs_sm = _island_copy.get_reduce_scatter_programs(
            0, 256, 1, transport="sm_local"
        )
        rs_sm.run(link, slabs16, 16, 32, 0, 4096, 8192, 256, 128, 8, stream=None)
        assert active[0] == 0
        assert require_events[-1] == (
            1,
            dev1,
            streams[1].cuda_stream,
            "PCIe island copy rendezvous",
        )
        assert launch_events and all(ord_ == 1 for ord_, _ in launch_events)
        assert ipc_events and all(ord_ == 1 for ord_, _ in ipc_events)

        require_events.clear()
        launch_events.clear()
        ipc_events.clear()
        ag_sm = _island_copy.get_all_gather_programs(0, 256, 1, transport="sm_local")
        ag_sm.run(link, slabs16, 16, 32, 0, 4096, 8192, 256, 16, 8, stream=None)
        assert active[0] == 0
        assert require_events[-1] == (
            1,
            dev1,
            streams[1].cuda_stream,
            "PCIe island copy rendezvous",
        )
        assert launch_events and all(ord_ == 1 for ord_, _ in launch_events)
        assert ipc_events and all(ord_ == 1 for ord_, _ in ipc_events)
    finally:
        _island_copy.get_packet_programs.cache_clear()
        _island_copy.get_reduce_scatter_programs.cache_clear()
        _island_copy.get_all_gather_programs.cache_clear()
        _island_copy.get_row_to_col_all_to_all_programs.cache_clear()


def test_tp8_ro_row_reduction_resolve_slot_scopes_capture_to_owner_device_and_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cuda.bindings.driver as cuda
    from b12x.comm.pcie import island_row

    active, capturing, _streams, capture_queries, _stream_queries = (
        _install_two_ordinal_env(monkeypatch, capturing_by_ordinal={0: True, 1: False})
    )
    monkeypatch.setattr(island_row, "require_min_compute_sms", lambda n, **_kw: int(n))

    def _make_row():
        state = SimpleNamespace(
            device_slot_selection=False,
            slot_bias=0,
            eager_slot=0,
            eager_tables=(64,),
            signal_table_address=128,
        )
        owner = SimpleNamespace(
            device=torch.device("cuda", 1),
            _ptr=0,
            _ext=SimpleNamespace(_state=lambda _p: state),
        )
        row = island_row.TP8RoRowReduction(
            owner=owner,
            width=7168,
            rows=4,
            transport="remote_push_full",
            plain_region_packs=64,
            plain_capacity_packs=128,
            ar_blocks=16,
            ar_threads=256,
        )
        return row, state

    # Ambient GPU 0 is capturing, owner GPU 1 is NOT capturing -> eager slot path.
    row, state = _make_row()
    res = row.resolve_slot()
    assert res == (False, 0, 0, 64, 128)
    assert state.device_slot_selection is False
    assert state.eager_slot == 1
    assert capture_queries == [1]
    assert active[0] == 0

    # Ambient GPU 0 is NOT capturing, owner GPU 1 IS capturing -> device slot selection.
    capturing[0] = False
    capturing[1] = True
    capture_queries.clear()
    row2, state2 = _make_row()
    res2 = row2.resolve_slot()
    assert res2 == (True, 0, 0, 64, 128)
    assert state2.device_slot_selection is True
    assert capture_queries == [1]
    assert active[0] == 0

    # Owner GPU 1 current stream is NOT capturing, but explicit stream IS capturing.
    capturing[1] = False
    capture_queries.clear()
    driver_queries: list[tuple[int, int]] = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        cuda, "cuCtxGetCurrent", lambda: (cuda.CUresult.CUDA_SUCCESS, 1)
    )

    def fake_stream_capturing(cu_stream):
        driver_queries.append((active[0], int(cu_stream)))
        return cuda.CUresult.CUDA_SUCCESS, 1

    monkeypatch.setattr(cuda, "cuStreamIsCapturing", fake_stream_capturing)
    row3, state3 = _make_row()
    res3 = row3.resolve_slot(stream=0x20000)
    assert res3 == (True, 0, 0, 64, 128)
    assert state3.device_slot_selection is True
    assert driver_queries == [(1, 0x20000)]
    assert active[0] == 0


def test_prepare_ep_expert_map_scopes_capture_check_to_tensor_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe.ep_moe._impl import prepare_ep_expert_map

    active, capturing, _streams, capture_queries, _stream_queries = (
        _install_two_ordinal_env(monkeypatch, capturing_by_ordinal={0: True, 1: False})
    )
    dev1 = torch.device("cuda", 1)
    expert_map = _FakeCudaTensor.from_cpu(
        torch.tensor([0, -1, 1, -1], dtype=torch.int32), dev1
    )

    # Ambient GPU 0 is capturing, expert_map's GPU 1 is NOT capturing -> succeeds.
    prepared = prepare_ep_expert_map(expert_map, local_num_experts=2, device=dev1)
    assert prepared.device == dev1
    assert prepared.local_num_experts == 2
    assert prepared.global_num_experts == 4
    assert capture_queries == [1]
    assert active[0] == 0

    # Ambient GPU 0 is NOT capturing, expert_map's GPU 1 IS capturing -> raises.
    capturing[0] = False
    capturing[1] = True
    capture_queries.clear()
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        prepare_ep_expert_map(expert_map, local_num_experts=2, device=dev1)
    assert capture_queries == [1]
    assert active[0] == 0


def test_situ_moe_scales_scope_capture_checks_and_stay_cutlass_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe.situ_moe import _scales

    active, capturing, _streams, capture_queries, _stream_queries = (
        _install_two_ordinal_env(monkeypatch, capturing_by_ordinal={0: True, 1: False})
    )
    dev1 = torch.device("cuda", 1)

    empty_exc = _FakeCudaTensor.from_cpu(torch.empty((0,), dtype=torch.uint32), dev1)
    good_slab_offs = _FakeCudaTensor.from_cpu(
        torch.tensor([0, 0], dtype=torch.int32), dev1
    )
    bad_starts = _FakeCudaTensor.from_cpu(torch.tensor([1, 0], dtype=torch.int64), dev1)
    good_grid = _FakeCudaTensor.from_cpu(
        torch.full((1, 16, 1), 127, dtype=torch.uint8), dev1
    )

    # Ambient GPU 0 is capturing, tensor's GPU 1 is NOT capturing -> none falsely reject.
    _scales._validate_csf_slab_ranges(
        empty_exc, good_slab_offs, 1, 16, 16, name="test_csf"
    )
    assert capture_queries == [1]
    assert active[0] == 0

    capture_queries.clear()
    with pytest.raises(ValueError, match="monotonic"):
        _scales.partition_csf_slab_offsets(empty_exc, bad_starts, 1, 16, 16)
    assert capture_queries == [1]
    assert active[0] == 0

    capture_queries.clear()
    validated = _scales._validate_e8m0_grid(
        good_grid, name="test_e8m0", num_experts=1, rows=16, k=32
    )
    assert validated.shape == (1, 16, 1)
    assert capture_queries == [1]
    assert active[0] == 0

    # Ambient GPU 0 is NOT capturing, tensor's GPU 1 IS capturing -> all 3 reject.
    capturing[0] = False
    capturing[1] = True
    capture_queries.clear()
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        _scales._validate_csf_slab_ranges(
            empty_exc, good_slab_offs, 1, 16, 16, name="test_csf"
        )
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        _scales.partition_csf_slab_offsets(empty_exc, bad_starts, 1, 16, 16)
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        _scales._validate_e8m0_grid(
            good_grid, name="test_e8m0", num_experts=1, rows=16, k=32
        )
    assert capture_queries == [1, 1, 1]
    assert active[0] == 0

    # Verify situ_moe/_scales.py stays CUTLASS- and Triton-free in a fresh process.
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
                "import b12x.moe.situ_moe._scales as s; "
                "assert hasattr(s, 'partition_csf_slab_offsets')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_blockscaled_triton_launch_scopes_device_and_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.gemm.blockscaled import _quantize

    saved_cache = dict(_quantize._COMPILED)
    _quantize._COMPILED.clear()
    try:
        active, capturing, _streams, capture_queries, _stream_queries = (
            _install_two_ordinal_env(
                monkeypatch, capturing_by_ordinal={0: True, 1: False}
            )
        )
        cold_ordinals: list[int] = []
        hot_ordinals: list[int] = []

        class _FakeCompiled:
            metadata = SimpleNamespace(global_scratch_size=0, profile_scratch_size=0)

            def __getitem__(self, _grid):
                def _run(*_args):
                    hot_ordinals.append(active[0])

                return _run

        class _FakeKernel:
            __name__ = "_fake_blockscaled_kernel"

            def __getitem__(self, _grid):
                def _compile_and_run(*_args, **_kwargs):
                    cold_ordinals.append(active[0])
                    return _FakeCompiled()

                return _compile_and_run

        kernel = _FakeKernel()
        dev0 = torch.device("cuda", 0)
        dev1 = torch.device("cuda", 1)
        x_gpu1 = _FakeCudaTensor.from_cpu(torch.zeros((4,), dtype=torch.bfloat16), dev1)
        x_gpu0 = _FakeCudaTensor.from_cpu(torch.zeros((4,), dtype=torch.bfloat16), dev0)

        # Reject invalid devices and mismatched tensor devices.
        with pytest.raises(ValueError, match="CUDA device required"):
            _quantize.launch(kernel, (x_gpu1,), {"K": 64}, (1,), device="cpu")
        with pytest.raises(ValueError, match="CUDA device required"):
            _quantize.launch(kernel, (x_gpu1,), {"K": 64}, (1,), device=-1)
        with pytest.raises(ValueError, match="CUDA device required"):
            _quantize.launch(kernel, (x_gpu1,), {"K": 64}, (1,), device=None)
        with pytest.raises(ValueError, match="CUDA device required"):
            _quantize.launch(kernel, (x_gpu1,), {"K": 64}, (1,), device=True)
        with pytest.raises(ValueError, match="must be on cuda:1"):
            _quantize.launch(kernel, (x_gpu0,), {"K": 64}, (1,), device=dev1)

        # Ambient GPU 0 is capturing, target GPU 1 is NOT capturing -> cold compile + hot launch run on GPU 1.
        _quantize.launch(kernel, (x_gpu1, 4), {"K": 64}, (1,), device="cuda:1")
        _quantize.launch(kernel, (x_gpu1, 4), {"K": 64}, (1,), device=1)
        assert capture_queries == [1]
        assert cold_ordinals == [1]
        assert hot_ordinals == [1]
        assert active[0] == 0

        # Ambient GPU 0 is NOT capturing, target GPU 1 IS capturing -> cold compile raises.
        capturing[0] = False
        capturing[1] = True
        capture_queries.clear()
        with pytest.raises(RuntimeError, match="before CUDA graph capture"):
            _quantize.launch(kernel, (x_gpu1, 4), {"K": 128}, (1,), device=dev1)
        assert capture_queries == [1]
        assert active[0] == 0

        # Bare torch.device("cuda") (index=None) resolves to concrete current ordinal 0.
        capturing[0] = False
        _quantize.launch(
            kernel, (x_gpu0, 4), {"K": 64}, (1,), device=torch.device("cuda")
        )
        assert cold_ordinals == [1, 0]
        assert (
            kernel.__name__,
            0,
            (torch.bfloat16, int),
            (("K", 64),),
            4,
            3,
        ) in _quantize._COMPILED
    finally:
        _quantize._COMPILED.clear()
        _quantize._COMPILED.update(saved_cache)


def test_blockscaled_quantize_cute_scopes_capture_compile_and_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.gemm.blockscaled import _quantize_cute

    active, capturing, streams, capture_queries, _stream_queries = (
        _install_two_ordinal_env(monkeypatch, capturing_by_ordinal={0: True, 1: False})
    )
    compile_events: list[tuple[int, int]] = []
    launch_events: list[tuple[int, int]] = []

    def fake_make_ptr(_dtype, ptr, _addr_space, assumed_align=1):
        return (int(ptr), int(assumed_align))

    def fake_compile(_launch_obj, *args, **_kwargs):
        compile_events.append((active[0], int(args[-1])))

        def _raw(*run_args):
            launch_events.append((active[0], int(run_args[-1])))

        return _raw

    monkeypatch.setattr(_quantize_cute, "make_ptr", fake_make_ptr)
    monkeypatch.setattr(_quantize_cute, "b12x_compile", fake_compile)
    monkeypatch.setattr(
        _quantize_cute, "current_cuda_stream", lambda: streams[active[0]].cuda_stream
    )
    monkeypatch.setattr(_quantize_cute, "attach_programs", lambda fn, *_a: fn)

    with pytest.raises(ValueError, match="non-negative integer device_ordinal"):
        _quantize_cute.compile_blockscaled_quantize._function(
            64, 64, True, False, 16, False, True, True, False, -1
        )
    with pytest.raises(ValueError, match="non-negative integer device_ordinal"):
        _quantize_cute.compile_blockscaled_quantize._function(
            64, 64, True, False, 16, False, True, True, False, True
        )

    # Ambient GPU 0 is capturing, target GPU 1 is NOT capturing -> compiles & launches on GPU 1.
    run_gpu1 = _quantize_cute.compile_blockscaled_quantize._function(
        64, 64, True, False, 16, False, True, True, False, 1
    )
    assert capture_queries == [1]
    assert compile_events == [(1, streams[1].cuda_stream)]
    assert active[0] == 0

    def _aligned_fake(nbytes: int, dev: torch.device) -> _FakeCudaTensor:
        raw = torch.zeros(nbytes + 32, dtype=torch.uint8)
        off = (-raw.data_ptr()) % 16
        return _FakeCudaTensor.from_cpu(raw[off : off + nbytes], dev)

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    src1 = _aligned_fake(256, dev1)
    q1 = _aligned_fake(256, dev1)
    s1 = _aligned_fake(512, dev1)
    g1 = _aligned_fake(64, dev1)
    run_gpu1(src1, q1, s1, g1, g1, g1, 2)
    assert launch_events == [(1, streams[1].cuda_stream)]
    assert active[0] == 0

    # Rejects mismatched CUDA tensor on GPU 0.
    src0 = _aligned_fake(256, dev0)
    with pytest.raises(ValueError, match="source must be on cuda:1"):
        run_gpu1(src0, q1, s1, g1, g1, g1, 2)

    # Ambient GPU 0 is NOT capturing, target GPU 1 IS capturing -> compile raises.
    capturing[0] = False
    capturing[1] = True
    capture_queries.clear()
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        _quantize_cute.compile_blockscaled_quantize._function(
            64, 64, True, False, 16, False, True, True, False, 1
        )
    assert capture_queries == [1]
    assert active[0] == 0


def test_warp_hist_topk_dsa_scopes_preallocation_capture_checks_to_scores_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.attention import warp_hist_topk_dsa as mod

    active, capturing, _streams, capture_queries, _stream_queries = (
        _install_two_ordinal_env(monkeypatch, capturing_by_ordinal={0: True, 1: False})
    )
    dev1 = torch.device("cuda", 1)

    scores = _FakeCudaTensor.from_cpu(
        torch.zeros((2, 65536), dtype=torch.float32), dev1
    )
    seq_lens = _FakeCudaTensor.from_cpu(torch.zeros((2,), dtype=torch.int32), dev1)
    outs = mod.WarpHistTopkOutputs(
        q2k_indices=_FakeCudaTensor.from_cpu(
            torch.zeros((2, 128), dtype=torch.int32), dev1
        ),
        selected_counts=_FakeCudaTensor.from_cpu(
            torch.zeros((2,), dtype=torch.int32), dev1
        ),
    )
    ws = mod.WarpHistTopkWorkspace(
        hist=_FakeCudaTensor.from_cpu(torch.zeros((2, 2048), dtype=torch.int32), dev1),
        gt_idx=_FakeCudaTensor.from_cpu(torch.zeros((2, 128), dtype=torch.int32), dev1),
        eq_idx=_FakeCudaTensor.from_cpu(
            torch.zeros((2, 16384), dtype=torch.int32), dev1
        ),
        eq_key=_FakeCudaTensor.from_cpu(
            torch.zeros((2, 16384), dtype=torch.int32), dev1
        ),
        counters=_FakeCudaTensor.from_cpu(torch.zeros((2, 4), dtype=torch.int32), dev1),
    )

    alloc_out_devices: list[torch.device] = []
    alloc_ws_devices: list[torch.device] = []
    single_calls: list[int] = []
    split_calls: list[str] = []

    def fake_alloc_out(_b, _k, *, device, emit_logical=True, emit_scores=False):
        alloc_out_devices.append(torch.device(device))
        return outs

    def fake_alloc_ws(_b, _k, *, device):
        alloc_ws_devices.append(torch.device(device))
        return ws

    monkeypatch.setattr(mod, "allocate_warp_hist_topk_outputs", fake_alloc_out)
    monkeypatch.setattr(mod, "allocate_warp_hist_topk_workspace", fake_alloc_ws)

    prep_single = mod.PreparedWarpHistTopk(
        ordinal=1,
        topk=128,
        score_dtype="float32",
        has_page_table=False,
        has_request_ids=False,
        emit_logical=False,
        emit_scores=False,
        split_mode=False,
        use_pdl=False,
        _compiled=lambda *_a, **_kw: single_calls.append(1),
    )
    prep_split = mod.PreparedWarpHistTopk(
        ordinal=1,
        topk=128,
        score_dtype="float32",
        has_page_table=False,
        has_request_ids=False,
        emit_logical=False,
        emit_scores=False,
        split_mode=True,
        use_pdl=False,
        _compiled=(
            lambda *_a, **_kw: split_calls.append("p1"),
            lambda *_a, **_kw: split_calls.append("p2"),
        ),
    )

    # Ambient GPU 0 is capturing, scores' GPU 1 is NOT capturing -> eager alloc succeeds.
    prep_single.run(scores, seq_lens, outputs=None)
    assert capture_queries == [1]
    assert alloc_out_devices == [dev1]
    assert single_calls == [1]
    assert active[0] == 0

    capture_queries.clear()
    prep_split.run(scores, seq_lens, outputs=outs, workspace=None)
    assert capture_queries == [1]
    assert alloc_ws_devices == [dev1]
    assert split_calls == ["p1", "p2"]
    assert active[0] == 0

    # Ambient GPU 0 is NOT capturing, scores' GPU 1 IS capturing -> both reject.
    capturing[0] = False
    capturing[1] = True
    capture_queries.clear()
    with pytest.raises(RuntimeError, match="outputs must be preallocated"):
        prep_single.run(scores, seq_lens, outputs=None)
    with pytest.raises(RuntimeError, match="workspace must be preallocated"):
        prep_split.run(scores, seq_lens, outputs=outs, workspace=None)
    assert capture_queries == [1, 1]
    assert active[0] == 0
