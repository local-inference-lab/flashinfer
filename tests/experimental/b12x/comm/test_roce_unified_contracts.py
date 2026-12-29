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
