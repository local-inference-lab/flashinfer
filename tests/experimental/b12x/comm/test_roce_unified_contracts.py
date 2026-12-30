"""CPU contract tests for unified b12x.comm.roce proxy adapter, intrinsics, and oneshot sync."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
from types import SimpleNamespace

import pytest
import torch


def test_public_intrinsics_surface_and_sleep_ns_validation():
    pytest.importorskip("cutlass")
    from b12x.comm.roce import (
        GPU_WAKE_SLEEP_NS,
        HOST_POLL_SLEEP_NS,
        PACK_BYTES,
        intrinsics,
    )
    from b12x.comm.roce import _cute_intrinsics, _oneshot_cute

    assert PACK_BYTES == 16
    assert HOST_POLL_SLEEP_NS == 128
    assert GPU_WAKE_SLEEP_NS == 64
    assert intrinsics.PACK_BYTES == PACK_BYTES
    assert intrinsics.HOST_POLL_SLEEP_NS == HOST_POLL_SLEEP_NS
    assert intrinsics.GPU_WAKE_SLEEP_NS == GPU_WAKE_SLEEP_NS

    for name in (
        "atomic_add_relaxed_gpu_u32",
        "fence_sc_gpu",
        "fence_sc_sys",
        "ld_global_v4_u32",
        "ld_relaxed_gpu_u64",
        "ld_relaxed_sys_u64",
        "ld_relaxed_sys_v4_u32",
        "spin_until_eq_acquire_gpu_u64",
        "spin_until_eq_acquire_sys_u64",
        "st_global_v4_u32",
        "st_release_gpu_u64",
        "st_relaxed_sys_u32",
        "st_relaxed_sys_u64",
        "u32_as_f32",
    ):
        assert getattr(intrinsics, name) is getattr(_cute_intrinsics, name)

    assert _cute_intrinsics._validate_sleep_ns(0) == 0
    assert _cute_intrinsics._validate_sleep_ns(HOST_POLL_SLEEP_NS) == 128
    assert _cute_intrinsics._validate_sleep_ns(0xFFFFFFFF) == 0xFFFFFFFF
    with pytest.raises(TypeError):
        _cute_intrinsics._validate_sleep_ns(True)
    with pytest.raises(ValueError):
        _cute_intrinsics._validate_sleep_ns(-1)
    with pytest.raises(ValueError):
        _cute_intrinsics._validate_sleep_ns(1 << 32)

    assert _oneshot_cute._process_key(torch.bfloat16, 4, 0, 512, 2, 128, 2, 0) == (
        "bfloat16",
        4,
        0,
        512,
        2,
        128,
        2,
        0,
    )
    assert (
        "ready_ptr"
        in inspect.signature(_oneshot_cute._RoceOneshotLaunch.kernel).parameters
    )


def test_oneshot_launcher_rejects_zero_ready_address_on_multiblock(monkeypatch):
    pytest.importorskip("cutlass")
    from b12x.comm.roce import _oneshot_cute

    monkeypatch.setattr(_oneshot_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        _oneshot_cute, "b12x_compile", lambda *a, **kw: lambda *args: None
    )
    monkeypatch.setattr(_oneshot_cute, "require_min_compute_sms", lambda *a, **kw: None)
    _oneshot_cute.get_launcher.cache_clear()
    try:
        launcher = _oneshot_cute.get_launcher("bfloat16", 4, 0, 512, 2, 128, 2, 0)
        with pytest.raises(ValueError, match="non-zero ready_address"):
            launcher(
                16, 32, 64, 1024, 64, 128, 192, 256, 4096, 16, 32, 48, 0, 64, 1000, 4
            )
        # Single-block launch skips GPU-L2 ready wake and allows ready_address=0.
        launcher(16, 32, 64, 1024, 64, 128, 192, 256, 4096, 16, 32, 48, 0, 64, 1000, 1)
    finally:
        _oneshot_cute.get_launcher.cache_clear()


def test_proxy_backend_protocol_explicit_config_and_use_env_false(monkeypatch):
    from b12x.comm.roce import ProxyBackend, _proxy, roce_oneshot

    assert isinstance(_proxy, ProxyBackend)
    assert _proxy._validate_traffic_class(0) == 0
    assert _proxy._validate_traffic_class(106) == 106
    with pytest.raises(ValueError, match="traffic_class"):
        _proxy._validate_traffic_class(256)
    with pytest.raises(ValueError, match="traffic_class"):
        _proxy._validate_traffic_class(True)

    for var in (
        "B12X_ROCE_TRAFFIC_CLASS",
        "NCCL_IB_TC",
        "B12X_ROCE_GID_INDEX",
        "NCCL_IB_GID_INDEX",
        "B12X_ROCE_HCA",
        "NCCL_IB_HCA",
        "B12X_ROCE_SPIN_LIMIT",
        "B12X_ROCE_LANES",
        "B12X_ROCE_RELAY",
    ):
        monkeypatch.setenv(var, "not-valid-999")

    hcas, gids = roce_oneshot._resolve_hcas_and_gids(
        hca_names=("mlx5_0", "mlx5_1"),
        gid_indices=(3, 5),
        use_env=False,
    )
    assert hcas == ("mlx5_0", "mlx5_1")
    assert gids == (3, 5)
    monkeypatch.setattr(
        roce_oneshot, "_discover_hcas_with_gids", lambda **kw: (("mlx5_2", 7),)
    )
    assert roce_oneshot.default_gid_index(use_env=False) == 7
    assert roce_oneshot.discover_hcas(use_env=False) == ("mlx5_2",)


def test_preparation_plan_resource_scope_wraps_prepare_resources(monkeypatch):
    from b12x.comm.roce import _preparation as roce_prep, roce_oneshot
    from b12x.preparation import FrozenMapping

    events = []

    class FakeRuntime(roce_oneshot.RoceOneshotAllReduce):
        def __init__(self, *, resource_scope=None):
            self.world_size = 2
            self.rank = 0
            self.hca_names = ("mlx5_0",)
            self.device = torch.device("cpu")
            self._resource_scope = resource_scope

        def _prepare_resources(self, dtypes, *, padded_gather=False):
            events.append(("prepare_resources", tuple(dtypes), padded_gather))

    @contextmanager
    def scope():
        events.append(("enter_scope",))
        try:
            yield
        finally:
            events.append(("exit_scope",))

    monkeypatch.setattr(
        roce_prep,
        "compile_roce",
        lambda payload, ordinal: {torch.bfloat16: object(), "gather": object()},
    )
    monkeypatch.setattr(roce_prep, "load_programs", lambda programs: None)
    query = roce_prep.RoceQuery(
        surface="AllReduce.all_reduce",
        world_size=2,
        rank=0,
        hca_names=("mlx5_0",),
        peer_hosts=("h0", "h1"),
        topology="roce_rdma",
        setup=FrozenMapping(
            {"threads": 512, "slots": 2, "flag_stride": 128, "hca_count": 1}
        ),
        call=FrozenMapping({"dtypes": ("bfloat16",)}),
    )

    rt = FakeRuntime()
    plan = roce_prep.plan(query, runtime=rt, resource_scope=scope)
    plan._materialize(None, SimpleNamespace(ordinal=0))
    assert events == [
        ("enter_scope",),
        ("prepare_resources", (torch.bfloat16,), True),
        ("exit_scope",),
    ]

    events.clear()
    rt_bound = FakeRuntime(resource_scope=scope)
    plan_bound = roce_prep.plan(query, runtime=rt_bound)
    plan_bound._materialize(None, SimpleNamespace(ordinal=0))
    assert events == [
        ("enter_scope",),
        ("prepare_resources", (torch.bfloat16,), True),
        ("exit_scope",),
    ]


def test_roce_oneshot_init_and_device_pointer_scope_cuda_device(monkeypatch):
    import sys
    import types

    from b12x.comm.roce import roce_oneshot

    active_device = [0]
    observed_devices = []

    @contextmanager
    def fake_cuda_device(device):
        previous = active_device[0]
        target = torch.device(device)
        active_device[0] = target.index if target.index is not None else 0
        try:
            yield
        finally:
            active_device[0] = previous

    class _FakeCudaError:
        cudaSuccess = 0

    fake_cudart = types.ModuleType("cuda.bindings.runtime")
    fake_cudart.cudaError_t = _FakeCudaError

    def fake_host_get_device_pointer(host_ptr, flags):
        assert flags == 0
        observed_devices.append((host_ptr, active_device[0]))
        return (_FakeCudaError.cudaSuccess, host_ptr)

    fake_cudart.cudaHostGetDevicePointer = fake_host_get_device_pointer
    fake_bindings = types.ModuleType("cuda.bindings")
    fake_bindings.runtime = fake_cudart
    fake_cuda = types.ModuleType("cuda")
    fake_cuda.bindings = fake_bindings

    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.runtime", fake_cudart)
    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())

    # Direct _device_pointer(ptr, device=...) binds the target device and restores active device.
    assert (
        roce_oneshot.RoceOneshotAllReduce._device_pointer(
            0x4000, device=torch.device("cuda:3")
        )
        == 0x4000
    )
    assert observed_devices == [(0x4000, 3)]
    assert active_device[0] == 0

    # RoceOneshotAllReduce.__init__ invokes _device_pointer while torch.cuda.device(self.device)
    # is still active, not after exiting the context manager.
    observed_devices.clear()
    orig_zeros = torch.zeros

    def cpu_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        if kwargs.get("device") is not None:
            kwargs["device"] = torch.device("cpu")
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", cpu_zeros)
    monkeypatch.setattr(roce_oneshot.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(roce_oneshot.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        roce_oneshot,
        "_resolve_hcas_and_gids",
        lambda **kw: (("mlx5_0",), (3,)),
    )
    monkeypatch.setattr(
        roce_oneshot,
        "_exchange",
        lambda item, group: [item, item],
    )
    monkeypatch.setattr(
        roce_oneshot,
        "local_endpoints",
        lambda hcas, gids, root=None: [(("mlx5_0", 0), ("fe80::1",))],
    )
    monkeypatch.setattr(
        roce_oneshot,
        "plan_routes",
        lambda *args, **kw: [[], [(0, 0)]],
    )

    class _FakeProxy:
        traffic_class = 0

        def __init__(self, **kw):
            pass

        def local_blob(self):
            return b"blob"

        def connect(self, blobs, routes):
            pass

        def start(self):
            pass

        def close(self):
            pass

    class _FakeLayout:
        def __init__(self, *_args, **_kw):
            self.total_bytes = 16384
            self.recv_off = 0
            self.flag_off = 4096
            self.send_off = 8192
            self.ctrl_off = 12288
            self.slots = 2
            self.flag_stride = 128
            self.pipe_bytes = 0
            self.max_chunks = 1
            self.varlen_bytes = 0
            self.varlen_max_chunks = 1

    fake_backend = SimpleNamespace(
        Proxy=_FakeProxy,
        Layout=_FakeLayout,
        load=lambda: SimpleNamespace(roce_abi_version=lambda: 15),
    )

    rt = roce_oneshot.RoceOneshotAllReduce(
        exchange_group=object(),
        device=torch.device("cuda:2"),
        max_size=4096,
        max_gather_bytes=4096,
        pipe_bytes=0,
        max_varlen_bytes=0,
        use_env=False,
        proxy_backend=fake_backend,
    )
    assert len(observed_devices) == 1
    assert observed_devices[0] == (rt._region.data_ptr(), 2)
    assert active_device[0] == 0
    rt.close()
