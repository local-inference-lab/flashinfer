"""CPU and multi-GPU SM120 regressions for b12x.decode SM-floor and device guards.

Verifies:
1. ``query_persistent_blocks_per_sm`` scopes ``cuOccupancyMaxActiveBlocksPerMultiprocessor``
   and deferred program loading under ``torch.cuda.device(device)``, and all three
   decode cubin compilers call it inside ``torch.cuda.device(ordinal)``.
2. All four spin-barrier / Lamport decode launchers
   (``W4A8DecodeLayerKernel``, ``TrellisMXPreFfnKernel``, ``TrellisMXPostFfnKernel``,
   and ``TileAllReduceKernel``) enforce ``require_min_compute_sms(...)``, record their
   SM floor under ``track_capture_min_compute_sms()``, fail closed before launch under
   ``scale_min_compute_sms(...)``, clamp ``TileAllReduceKernel`` ``eff_grid <= active_sms``,
   and scope ``run_compiled(...)`` + default stream lookup to ``target_dev``.
3. ``plan_decode_layer._materialize`` scopes compilation, loading, and occupancy refresh
   to ``torch.cuda.device(ordinal)``.
4. Live non-current-device execution on ``cuda:1`` while ``torch.cuda.current_device() == 0``.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import pytest
import torch

from b12x._lib.compile_plan import DeferredCuTeKernel
from b12x._lib.utils import device as device_utils
from b12x._lib.utils.device import (
    limit_active_sm_count,
    scale_min_compute_sms,
    track_capture_min_compute_sms,
)
from b12x.decode import _preparation as decode_prep
from b12x.decode import _tile_ar as tile_ar_mod
from b12x.decode import _trellismx_layer as trellis_mod
from b12x.decode import _w4a8_layer as w4a8_mod


def _install_device_tracker(
    monkeypatch: pytest.MonkeyPatch, *, active_sms: int = 110, ambient_dev: int = 0
):
    """Mock CUDA device context stack and active SM partition without needing GPUs."""
    state = {
        "current": ambient_dev,
        "stack": [ambient_dev],
        "entered": [],
        "stream_devices": [],
        "active_sms": active_sms,
    }

    @contextmanager
    def _fake_device(dev):
        idx = int(dev.index) if isinstance(dev, torch.device) else int(dev)
        prev = state["current"]
        state["entered"].append(idx)
        state["current"] = idx
        state["stack"].append(idx)
        try:
            yield
        finally:
            state["stack"].pop()
            state["current"] = prev

    def _fake_current_stream(dev=None):
        idx = (
            state["current"]
            if dev is None
            else (int(dev.index) if isinstance(dev, torch.device) else int(dev))
        )
        state["stream_devices"].append(idx)
        return SimpleNamespace(cuda_stream=0x1000 + idx)

    monkeypatch.setattr(device_utils, "_offline_compile_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current"])
    monkeypatch.setattr(torch.cuda, "current_stream", _fake_current_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        device_utils,
        "_normalize_cuda_device",
        lambda dev=None: (
            torch.device(
                "cuda",
                state["current"]
                if dev is None
                else (int(dev.index) if isinstance(dev, torch.device) else int(dev)),
            ),
            state["current"]
            if dev is None
            else (int(dev.index) if isinstance(dev, torch.device) else int(dev)),
        ),
    )
    monkeypatch.setattr(
        device_utils,
        "_active_green_ctx_sm_count",
        lambda _ordinal, *, stream=None: state["active_sms"],
    )
    return state


def _fake_cuda_tensor(shape: tuple[int, ...], dtype: torch.dtype, ordinal: int = 1):
    """Return a CPU-backed tensor stub reporting a target CUDA device without allocating GPU memory."""
    base = torch.zeros(shape, dtype=dtype)
    return SimpleNamespace(
        shape=base.shape,
        ndim=base.ndim,
        dtype=base.dtype,
        device=torch.device("cuda", ordinal),
        is_cuda=True,
        _base=base,
        data_ptr=lambda: 0x100000,
        numel=base.numel,
        element_size=base.element_size,
        is_contiguous=lambda: True,
        stride=base.stride,
        storage_offset=lambda: 0,
        untyped_storage=lambda: SimpleNamespace(
            nbytes=lambda: base.numel() * base.element_size(),
            data_ptr=lambda: 0x100000,
        ),
        view=base.view,
    )


def test_query_persistent_blocks_per_sm_scopes_target_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_device_tracker(monkeypatch, active_sms=110, ambient_dev=0)
    occupancy_devs: list[int] = []
    load_devs: list[int] = []

    fake_exec = SimpleNamespace(library=42, kernel_info={"k0": object()})
    fake_resolved = SimpleNamespace(_executable=fake_exec)

    deferred = object.__new__(DeferredCuTeKernel)
    deferred._resolved = None

    def _fake_load():
        load_devs.append(state["current"])
        deferred._resolved = fake_resolved
        return fake_resolved

    deferred._load = _fake_load

    monkeypatch.setattr(
        cuda,
        "cuLibraryGetKernel",
        lambda _lib, _name: (cuda.CUresult.CUDA_SUCCESS, 7),
    )
    monkeypatch.setattr(
        cuda,
        "cuKernelGetFunction",
        lambda _kh: (cuda.CUresult.CUDA_SUCCESS, 9),
    )

    def _fake_occ(_func, _threads, _smem):
        occupancy_devs.append(state["current"])
        return (cuda.CUresult.CUDA_SUCCESS, 2)

    monkeypatch.setattr(cuda, "cuOccupancyMaxActiveBlocksPerMultiprocessor", _fake_occ)

    bpsm = w4a8_mod.query_persistent_blocks_per_sm(
        deferred, threads=128, dynamic_smem_bytes=0, allow_load=True, device=1
    )
    assert bpsm == 2
    assert load_devs == [1]
    assert occupancy_devs == [1]
    assert state["current"] == 0

    # Non-CUDA string devices fall back cleanly without switching CUDA device.
    for non_cuda_dev in ("cpu", "meta", torch.device("cpu")):
        occupancy_devs.clear()
        bpsm_non_cuda = w4a8_mod.query_persistent_blocks_per_sm(
            fake_resolved, threads=128, dynamic_smem_bytes=0, device=non_cuda_dev
        )
        assert bpsm_non_cuda == 2
        assert occupancy_devs == [0]
        assert state["current"] == 0

    occupancy_devs.clear()
    bpsm_str_cuda = w4a8_mod.query_persistent_blocks_per_sm(
        fake_resolved, threads=128, dynamic_smem_bytes=0, device="cuda:1"
    )
    assert bpsm_str_cuda == 2
    assert occupancy_devs == [1]
    assert state["current"] == 0


def test_decode_cubin_compilers_query_occupancy_inside_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_device_tracker(monkeypatch, active_sms=110, ambient_dev=0)
    seen_compile_devs: list[int] = []
    seen_query_calls: list[tuple[int, object]] = []

    def _fake_compile(*_args, **_kwargs):
        seen_compile_devs.append(state["current"])
        return SimpleNamespace(__b12x_programs__=())

    def _fake_query(
        _compiled,
        *,
        threads,
        dynamic_smem_bytes=0,
        allow_load=False,
        device=None,
        stream=None,
    ):
        del threads, dynamic_smem_bytes, allow_load, stream
        seen_query_calls.append((state["current"], device))
        return 2

    monkeypatch.setattr(w4a8_mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(w4a8_mod, "query_persistent_blocks_per_sm", _fake_query)
    monkeypatch.setattr(trellis_mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(trellis_mod, "query_persistent_blocks_per_sm", _fake_query)

    w4a8_mod._compile_w4a8_decode_cubin.__wrapped__(
        1,
        hidden_size=5120,
        inter_local=576,
        experts=8,
        top_k=2,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=0,
        world_size=1,
        max_tokens=4,
        transport="bypass",
        mlp_transport="bypass",
        ffn_only=True,
        epilogue_mode=w4a8_mod.EPILOGUE_POST_ONLY,
        emit_next_mxfp8=False,
    )
    trellis_mod._compile_trellismx_decode_pre_ffn_cubin.__wrapped__(
        1,
        hidden_size=5120,
        experts=8,
        top_k=2,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=0,
        world_size=1,
        max_tokens=4,
        transport="bypass",
    )
    trellis_mod._compile_trellismx_decode_post_ffn_cubin.__wrapped__(
        1,
        hidden_size=5120,
        experts=8,
        top_k=2,
        local_groups=2,
        rank_dim=1024,
        shared_inter=0,
        world_size=1,
        max_tokens=4,
        transport="bypass",
        epilogue_mode=trellis_mod.EPILOGUE_POST_ONLY,
        emit_next_mxfp8=False,
    )

    assert seen_compile_devs == [1, 1, 1]
    assert seen_query_calls == [(1, 1), (1, 1), (1, 1)]
    assert state["current"] == 0


def test_all_four_decode_launchers_enforce_min_compute_sms_and_device_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_device_tracker(monkeypatch, active_sms=110, ambient_dev=0)
    launches: list[tuple[str, int, tuple[object, ...]]] = []

    def _make_recorder(name: str):
        def _record(_compiled, args):
            launches.append((name, state["current"], args))

        return _record

    monkeypatch.setattr(
        w4a8_mod,
        "b12x_compile",
        lambda *_a, **_kw: SimpleNamespace(__b12x_programs__=()),
    )
    monkeypatch.setattr(
        w4a8_mod,
        "query_persistent_blocks_per_sm",
        lambda *_a, **_kw: 2,
    )
    monkeypatch.setattr(w4a8_mod, "run_compiled", _make_recorder("w4a8"))

    monkeypatch.setattr(
        trellis_mod,
        "b12x_compile",
        lambda *_a, **_kw: SimpleNamespace(__b12x_programs__=()),
    )
    monkeypatch.setattr(
        trellis_mod,
        "query_persistent_blocks_per_sm",
        lambda *_a, **_kw: 2,
    )
    monkeypatch.setattr(trellis_mod, "run_compiled", _make_recorder("trellis"))

    monkeypatch.setattr(
        tile_ar_mod,
        "b12x_compile",
        lambda *_a, **_kw: SimpleNamespace(__b12x_programs__=()),
    )
    monkeypatch.setattr(tile_ar_mod, "run_compiled", _make_recorder("tile_ar"))

    def _clear_decode_caches() -> None:
        for fn in (
            w4a8_mod._compile_w4a8_decode_cubin,
            w4a8_mod.compile_w4a8_decode_layer,
            trellis_mod._compile_trellismx_decode_pre_ffn_cubin,
            trellis_mod.compile_trellismx_decode_pre_ffn,
            trellis_mod._compile_trellismx_decode_post_ffn_cubin,
            trellis_mod.compile_trellismx_decode_post_ffn,
            tile_ar_mod.compile_tile_allreduce,
        ):
            if hasattr(fn, "cache_clear"):
                fn.cache_clear()

    _clear_decode_caches()
    try:
        _run_all_four_decode_launcher_checks(state, launches)
    finally:
        _clear_decode_caches()


def _run_all_four_decode_launcher_checks(
    state: dict[str, object],
    launches: list[tuple[str, int, tuple[object, ...]]],
) -> None:
    # 1. W4A8DecodeFfnKernel / W4A8DecodeLayerKernel
    w4_runner = w4a8_mod.compile_w4a8_decode_layer.__wrapped__(
        1,
        hidden_size=5120,
        inter_local=576,
        experts=8,
        top_k=2,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=4,
        transport="bypass",
        mlp_transport="bypass",
        ffn_only=True,
        run_ffn_fn=False,
        has_correction_bias=False,
        epilogue_mode=w4a8_mod.EPILOGUE_POST_ONLY,
        emit_next_mxfp8=False,
    )
    t_bf16 = _fake_cuda_tensor((2, 5120), torch.bfloat16, ordinal=1)
    t_u8 = _fake_cuda_tensor(
        (max(1 << 24, w4_runner.layout.total_bytes),), torch.uint8, ordinal=1
    )
    w4_kwargs = dict(
        attn_out=t_bf16,
        resid_in=t_bf16,
        resid_out=t_bf16,
        w13_rp=t_u8,
        w13_sfb=t_u8,
        alpha13=t_bf16,
        w2_rp=t_u8,
        w2_sfb=t_u8,
        alpha2=t_bf16,
        router_w=t_bf16,
        scratch=t_u8,
        ffn_post_in=t_bf16,
        ffn_comb_in=t_bf16,
    )
    launches.clear()
    with track_capture_min_compute_sms() as tracker:
        w4_runner(**w4_kwargs)
    assert tracker["min_compute_sms"] == 110
    assert len(launches) == 1
    assert launches[0][0] == "w4a8"
    assert launches[0][1] == 1
    assert int(launches[0][2][-1]) == 0x1001  # cuda:1 stream

    launches.clear()
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError, match="W4A8DecodeFfnKernel requires 220 co-resident SMs"
        ):
            with scale_min_compute_sms(2):
                w4_runner(**w4_kwargs)
    assert tracker["min_compute_sms"] == 0
    assert launches == []

    # 2. TrellisMXPreFfnKernel
    pre_runner = trellis_mod.compile_trellismx_decode_pre_ffn.__wrapped__(
        1,
        hidden_size=5120,
        experts=8,
        top_k=2,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=4,
        transport="bypass",
        fuse_inv_rope=False,
        has_correction_bias=False,
    )
    t_pre_scratch = _fake_cuda_tensor(
        (pre_runner.layout.total_bytes,), torch.uint8, ordinal=1
    )
    t_p8_a = _fake_cuda_tensor((2, 5120), torch.uint8, ordinal=1)
    t_p8_s = _fake_cuda_tensor((2, 5120 // 32), torch.uint8, ordinal=1)
    pre_kwargs = dict(
        attn_out=t_bf16,
        resid_in=t_bf16,
        wo_a_w=t_u8,
        wo_a_s=t_u8,
        wo_b_w=t_u8,
        wo_b_s=t_u8,
        attn_fn=t_bf16,
        attn_scale=t_bf16,
        attn_bias=t_bf16,
        ffn_norm_w=t_bf16,
        router_w=t_bf16,
        gate_up_suh=t_bf16,
        p8_packed_a=t_p8_a,
        p8_scale_flat=t_p8_s,
        scratch=t_pre_scratch,
    )
    launches.clear()
    with track_capture_min_compute_sms() as tracker:
        pre_runner(**pre_kwargs)
    assert tracker["min_compute_sms"] == 110
    assert len(launches) == 1
    assert launches[0][0] == "trellis"
    assert launches[0][1] == 1
    assert int(launches[0][2][-1]) == 0x1001

    launches.clear()
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError, match="TrellisMXPreFfnKernel requires 220 co-resident SMs"
        ):
            with scale_min_compute_sms(2):
                pre_runner(**pre_kwargs)
    assert tracker["min_compute_sms"] == 0
    assert launches == []

    # 3. TrellisMXPostFfnKernel
    post_runner = trellis_mod.compile_trellismx_decode_post_ffn.__wrapped__(
        1,
        hidden_size=5120,
        experts=8,
        top_k=2,
        local_groups=2,
        rank_dim=1024,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=4,
        transport="bypass",
        run_ffn_fn=False,
        epilogue_mode=trellis_mod.EPILOGUE_POST_ONLY,
        emit_next_mxfp8=False,
    )
    t_post_scratch = _fake_cuda_tensor(
        (post_runner.layout.total_bytes,), torch.uint8, ordinal=1
    )
    t_route_out = _fake_cuda_tensor((2, 2, 5120), torch.float32, ordinal=1)
    post_kwargs = dict(
        route_output=t_route_out,
        down_svh=t_bf16,
        resid_out=t_bf16,
        scratch=t_post_scratch,
        rows=2,
        ffn_post_in=t_bf16,
        ffn_comb_in=t_bf16,
    )
    launches.clear()
    with track_capture_min_compute_sms() as tracker:
        post_runner(**post_kwargs)
    assert tracker["min_compute_sms"] == 110
    assert len(launches) == 1
    assert launches[0][0] == "trellis"
    assert launches[0][1] == 1
    assert int(launches[0][2][-1]) == 0x1001

    launches.clear()
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError, match="TrellisMXPostFfnKernel requires 220 co-resident SMs"
        ):
            with scale_min_compute_sms(2):
                post_runner(**post_kwargs)
    assert tracker["min_compute_sms"] == 0
    assert launches == []

    # 4. TileAllReduceKernel (world_size=2 oneshot + clamping grid_x <= active_sms)
    ar_runner = tile_ar_mod.compile_tile_allreduce.__wrapped__(
        1,
        5120,
        world_size=2,
        rank=1,
        transport="oneshot",
        wire_mode="bf16",
        num_banks=1,
    )
    t_ar_in = _fake_cuda_tensor((4, 5120), torch.bfloat16, ordinal=1)
    t_ar_out = _fake_cuda_tensor((4, 5120), torch.bfloat16, ordinal=1)
    ar_ipc = dict(
        peer_table_address=0x1000,
        signal_table_address=0x2000,
        shard_packs=4096,
        region_packs=4096,
    )
    # Explicit grid_x > active_sms is clamped to active_sms (110) and recorded.
    launches.clear()
    with track_capture_min_compute_sms() as tracker:
        ar_runner(t_ar_in, t_ar_out, grid_x=256, **ar_ipc)
    assert tracker["min_compute_sms"] == 110
    assert len(launches) == 1
    assert launches[0][0] == "tile_ar"
    assert launches[0][1] == 1
    assert int(launches[0][2][-2]) == 110  # clamped eff_grid
    assert int(launches[0][2][-1]) == 0x1001

    # Small M default grid (4*20/4 = 20 CTAs) records 20 CTAs, not 110.
    launches.clear()
    with track_capture_min_compute_sms() as tracker:
        ar_runner(t_ar_in, t_ar_out, **ar_ipc)
    assert tracker["min_compute_sms"] == 20
    assert int(launches[0][2][-2]) == 20

    # Concurrent multi-channel scaling exceeding active SMs fails closed before launch.
    launches.clear()
    with track_capture_min_compute_sms() as tracker:
        with pytest.raises(
            ValueError, match="TileAllReduceKernel requires 220 co-resident SMs"
        ):
            with scale_min_compute_sms(2):
                ar_runner(t_ar_in, t_ar_out, grid_x=110, **ar_ipc)
    assert tracker["min_compute_sms"] == 0
    assert launches == []

    # Invalid grid_x rejected cleanly before launch.
    for bad_grid in (0, -1, True):
        with pytest.raises(ValueError, match="grid_x"):
            ar_runner(t_ar_in, t_ar_out, grid_x=bad_grid, **ar_ipc)

    # TP=1 bypass copy skips min_compute_sms recording while still scoping target device.
    ar_bypass = tile_ar_mod.compile_tile_allreduce.__wrapped__(
        1, 5120, world_size=1, rank=0, transport="bypass", wire_mode="bf16"
    )
    launches.clear()
    with track_capture_min_compute_sms() as tracker:
        ar_bypass(t_ar_in, t_ar_out)
    assert tracker["min_compute_sms"] == 0
    assert len(launches) == 1
    assert launches[0][1] == 1
    assert state["current"] == 0


def test_decode_plan_materialize_scopes_target_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_device_tracker(monkeypatch, active_sms=110, ambient_dev=0)
    seen: list[tuple[str, int]] = []

    def _fake_w4a8_compile(ordinal, **_kwargs):
        seen.append(("compile", state["current"]))
        fn = SimpleNamespace()
        fn._refresh_measured_bpsm = lambda: seen.append(("refresh", state["current"]))
        return fn

    monkeypatch.setattr(decode_prep, "compile_w4a8_decode_layer", _fake_w4a8_compile)
    monkeypatch.setattr(
        decode_prep, "load_programs", lambda _p: seen.append(("load", state["current"]))
    )

    plan = decode_prep.plan_decode_layer(
        backend="w4a8_ffn",
        hidden_size=5120,
        inter_local=576,
        experts=8,
        top_k=2,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=4,
    )
    cfg = decode_prep.DecodeLayerConfig(transport="bypass", use_pdl=False)
    plan._materialize(SimpleNamespace(config=cfg), SimpleNamespace(ordinal=1))
    assert seen == [("compile", 1), ("load", 1), ("refresh", 1)]
    assert state["current"] == 0


def test_decode_non_current_device_compile_occupancy_and_launch_cuda() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() < 2
        or torch.cuda.get_device_capability(0)[0] != 12
        or torch.cuda.get_device_capability(1)[0] != 12
    ):
        pytest.skip("requires >= 2 SM120/SM121 CUDA GPUs")

    torch.cuda.set_device(0)
    dev1 = torch.device("cuda", 1)
    stream1 = torch.cuda.Stream(device=dev1)

    # 1. TileAllReduceKernel TP1 bypass launched on non-current cuda:1 stream.
    ar_runner = tile_ar_mod.compile_tile_allreduce(
        1, 5120, world_size=1, rank=0, transport="bypass", wire_mode="bf16"
    )
    assert torch.cuda.current_device() == 0
    inp = torch.randn((4, 5120), dtype=torch.bfloat16, device=dev1)
    inp[0, :32] = 0.0
    out = torch.empty_like(inp)
    with torch.cuda.stream(stream1):
        ar_runner(inp, out, stream=stream1)
    stream1.synchronize()
    assert torch.cuda.current_device() == 0
    assert torch.equal(out.view(torch.uint16), inp.view(torch.uint16))

    # 2. W4A8DecodeFfnKernel compiled & occupancy-queried on non-current cuda:1 while ambient is cuda:0,
    #    and tracks SM floor accurately under limit_active_sm_count(48, device=dev1).
    runner = w4a8_mod.compile_w4a8_decode_layer(
        1,
        hidden_size=5120,
        inter_local=576,
        experts=8,
        top_k=2,
        local_groups=2,
        rank_dim=1024,
        group_width=4096,
        shared_inter=0,
        world_size=1,
        rank=0,
        max_tokens=4,
        transport="bypass",
        mlp_transport="bypass",
        ffn_only=True,
        run_ffn_fn=False,
        has_correction_bias=False,
        epilogue_mode=w4a8_mod.EPILOGUE_POST_ONLY,
        emit_next_mxfp8=False,
    )
    assert torch.cuda.current_device() == 0
    assert runner.measured_blocks_per_sm is not None
    assert runner.measured_blocks_per_sm >= 1

    # Execute a real SM-capped launch on cuda:1 while ambient device stays cuda:0.
    m = 2
    attn_out = torch.zeros((m, 5120), dtype=torch.bfloat16, device=dev1)
    resid_in = torch.zeros((m, 4, 5120), dtype=torch.bfloat16, device=dev1)
    resid_out = torch.empty_like(resid_in)
    ffn_post = torch.zeros((m, 4), dtype=torch.float32, device=dev1)
    ffn_comb = torch.zeros((m, 4, 4), dtype=torch.float32, device=dev1)
    router_w = torch.zeros((8, 5120), dtype=torch.bfloat16, device=dev1)
    w13_rp = torch.zeros((8, 2 * 576, 5120 // 2), dtype=torch.uint8, device=dev1)
    w13_sfb = torch.zeros((8, 2 * 576, 5120 // 32), dtype=torch.uint8, device=dev1)
    alpha13 = torch.ones((8,), dtype=torch.float32, device=dev1)
    w2_rp = torch.zeros((8, 5120, 576 // 2), dtype=torch.uint8, device=dev1)
    w2_sfb = torch.zeros((8, 5120, 576 // 32), dtype=torch.uint8, device=dev1)
    alpha2 = torch.ones((8,), dtype=torch.float32, device=dev1)
    scratch = torch.zeros((runner.layout.total_bytes,), dtype=torch.uint8, device=dev1)

    with limit_active_sm_count(48, device=dev1):
        with track_capture_min_compute_sms() as tracker:
            runner(
                attn_out=attn_out,
                resid_in=resid_in,
                resid_out=resid_out,
                w13_rp=w13_rp,
                w13_sfb=w13_sfb,
                alpha13=alpha13,
                w2_rp=w2_rp,
                w2_sfb=w2_sfb,
                alpha2=alpha2,
                router_w=router_w,
                scratch=scratch,
                ffn_post_in=ffn_post,
                ffn_comb_in=ffn_comb,
                stream=stream1,
            )
    stream1.synchronize()
    assert tracker["min_compute_sms"] == 48
    assert torch.cuda.current_device() == 0
    assert torch.isfinite(resid_out).all()
