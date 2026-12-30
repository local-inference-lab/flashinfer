"""Prepared paged resources follow the selected kernel's address dependencies."""

import gc
from types import SimpleNamespace

import pytest
import torch

from b12x.attention.paged import _preparation
from b12x.attention.paged._forward import _PagedLaunchers
from b12x.preparation import FrozenMapping


class ScratchPlan:
    _q2k_indices_data_ptr = None

    def __init__(self, **options):
        self.options = dict(k_descale=None, v_descale=None, attention_sink_bias=None)
        self.options.update(options)

    def bind(self, *, metadata_launchers, k_cache, v_cache):
        return SimpleNamespace(
            k_cache=k_cache,
            v_cache=v_cache,
            scratch=SimpleNamespace(plan=SimpleNamespace(num_kv_heads=2)),
            **self.options,
        )


@pytest.mark.parametrize(
    "resource_kind",
    [
        None,
        "use_paged_kv_tma_raw_desc_issue",
        "use_paged_kv_tma_fp8_raw_issue",
        "k_descale",
        "v_descale",
        "sink_dtype",
        "sink_stride",
    ],
)
def test_capture_rebinds_only_constant_resources(monkeypatch, resource_kind):
    address_field = (
        resource_kind
        if resource_kind and resource_kind.startswith("use_paged")
        else None
    )
    kernel = SimpleNamespace(**({address_field: True} if address_field else {}))
    options = {}
    if resource_kind in ("k_descale", "v_descale"):
        options[resource_kind] = torch.ones(4, 2)[:, :1]
    elif resource_kind == "sink_dtype":
        options["attention_sink_bias"] = torch.ones(4, dtype=torch.bfloat16)
    elif resource_kind == "sink_stride":
        options["attention_sink_bias"] = torch.ones(8)[::2]
    launchers = _PagedLaunchers(controls={}, forward_kernel=kernel)
    state = _preparation._PagedState(
        scratch_plan=ScratchPlan(**options),
        config=None,
        programs={"route": launchers},
        metadata={},
        controls=FrozenMapping({}),
    )
    monkeypatch.setattr(_preparation, "variant_key", lambda binding: "route")
    if address_field:
        monkeypatch.setattr(
            _preparation,
            "materialize_paged_resources",
            lambda **kwargs: {
                "plane_tma_descs": (
                    torch.empty(2, 16),
                    torch.empty(2, 16),
                    torch.zeros(2),
                    torch.zeros(2),
                ),
                "optional_buffers": {},
            },
        )
    first_key, first_value, second_key, second_value = (
        torch.empty((2, 128, 2, 64), dtype=torch.bfloat16) for _ in range(4)
    )
    first = state.bind(k_cache=first_key, v_cache=first_value)
    resources = first.scratch._prepared_plane_tma_descs
    monkeypatch.setattr(_preparation, "_capturing", lambda *_args: True)
    monkeypatch.setattr(
        _preparation,
        "materialize_paged_resources",
        lambda **kwargs: pytest.fail("capture must not materialize paged resources"),
    )
    repeated = state.bind(_preparing=False, k_cache=first_key, v_cache=first_value)
    assert repeated.scratch._prepared_plane_tma_descs is resources
    if resource_kind is not None:
        with pytest.raises(ValueError, match="resources cannot be created during CUDA"):
            state.bind(_preparing=False, k_cache=second_key, v_cache=second_value)
    else:
        rebound = state.bind(_preparing=False, k_cache=second_key, v_cache=second_value)
        assert rebound.k_cache is second_key and rebound.v_cache is second_value
        assert rebound.scratch._prepared_plane_tma_descs is resources
        assert torch.count_nonzero(resources[2]) == 0
    assert len(state.resources) == 1


def test_constant_resource_layout_does_not_hide_sink_conversion(monkeypatch):
    scratch = ScratchPlan(attention_sink_bias=torch.ones(4))
    state = _preparation._PagedState(
        scratch_plan=scratch,
        config=None,
        programs={
            "route": _PagedLaunchers(controls={}, forward_kernel=SimpleNamespace())
        },
        metadata={},
        controls=FrozenMapping({}),
    )
    monkeypatch.setattr(_preparation, "variant_key", lambda binding: "route")
    key, value = (torch.empty((2, 128, 2, 64), dtype=torch.bfloat16) for _ in range(2))
    state.bind(k_cache=key, v_cache=value)
    scratch.options["attention_sink_bias"] = torch.ones(4, dtype=torch.bfloat16)
    monkeypatch.setattr(_preparation, "_capturing", lambda *_args: True)
    with pytest.raises(ValueError, match="resources cannot be created during CUDA"):
        state.bind(_preparing=False, k_cache=key.clone(), v_cache=value.clone())


def test_storage_key_tracks_optional_layouts_and_kv_geometry(monkeypatch):
    """TMA resource cache keys must distinguish optional layouts and KV shape/stride."""
    scratch = ScratchPlan()
    kernel = SimpleNamespace(use_paged_kv_tma_raw_desc_issue=True)
    state = _preparation._PagedState(
        scratch_plan=scratch,
        config=None,
        programs={"route": _PagedLaunchers(controls={}, forward_kernel=kernel)},
        metadata={},
        controls=FrozenMapping({}),
    )
    monkeypatch.setattr(_preparation, "variant_key", lambda binding: "route")
    calls = []

    def fake_materialize(**kwargs):
        calls.append(kwargs)
        sink = kwargs["attention_sink_bias"]
        k_descale = kwargs["k_descale"]
        optional = {}
        if (
            k_descale is not None
            and k_descale.ndim == 2
            and k_descale.shape[1] == 1
            and not k_descale[:, 0].is_contiguous()
        ):
            optional["k_descale"] = torch.empty(
                (k_descale.shape[0],), dtype=k_descale.dtype
            )
        if sink is None:
            optional["attention_sink_bias"] = torch.empty((0,), dtype=torch.float32)
        elif sink.dtype != torch.float32 or not sink.is_contiguous():
            optional["attention_sink_bias"] = torch.empty(
                tuple(sink.shape), dtype=torch.float32
            )
        return {
            "plane_tma_descs": (
                torch.empty(2, 16),
                torch.empty(2, 16),
                torch.zeros(2),
                torch.zeros(2),
            ),
            "optional_buffers": optional,
        }

    monkeypatch.setattr(_preparation, "materialize_paged_resources", fake_materialize)

    backing_k = torch.empty((4, 128, 2, 64), dtype=torch.bfloat16)
    backing_v = torch.empty((4, 128, 2, 64), dtype=torch.bfloat16)

    # 1. Initial bind without sink caches empty optional_buffers.
    b1 = state.bind(k_cache=backing_k, v_cache=backing_v)
    assert len(calls) == 1
    assert b1.scratch._prepared_optional_buffers["attention_sink_bias"].numel() == 0

    # 2. Rebinding the exact same KV pool with BF16 sink must NOT hit stale empty optional_buffers.
    scratch.options["attention_sink_bias"] = torch.ones(4, dtype=torch.bfloat16)
    b2 = state.bind(k_cache=backing_k, v_cache=backing_v)
    assert len(calls) == 2
    assert b2.scratch._prepared_optional_buffers["attention_sink_bias"].shape == (4,)

    # 3. Rebinding the exact same KV pool with strided k_descale must rematerialize.
    scratch.options["k_descale"] = torch.ones(4, 2)[:, :1]
    b3 = state.bind(k_cache=backing_k, v_cache=backing_v)
    assert len(calls) == 3
    assert "k_descale" in b3.scratch._prepared_optional_buffers

    # 4. Different-shaped slice at the exact same base data_ptr() must NOT reuse TMA descriptors.
    k_narrow = backing_k[:2]
    v_narrow = backing_v[:2]
    assert k_narrow.data_ptr() == backing_k.data_ptr()
    assert v_narrow.data_ptr() == backing_v.data_ptr()
    b4 = state.bind(k_cache=k_narrow, v_cache=v_narrow)
    assert len(calls) == 4
    assert (
        b4.scratch._prepared_plane_tma_descs is not b3.scratch._prepared_plane_tma_descs
    )

    # 5. Fresh identical-geometry view over the same live storage hits cache cleanly in capture.
    monkeypatch.setattr(_preparation, "_capturing", lambda *_args: True)
    b5 = state.bind(_preparing=False, k_cache=backing_k[:2], v_cache=backing_v[:2])
    assert len(calls) == 4
    assert b5.scratch._prepared_plane_tma_descs is b4.scratch._prepared_plane_tma_descs


def test_storage_key_reuses_cache_across_dynamic_nonconverting_optional_shapes(
    monkeypatch,
):
    """Dynamic contiguous descale [B] and FP32 sink [T, Hq] must hit without rematerializing."""
    scratch = ScratchPlan(
        k_descale=torch.ones(2, dtype=torch.float32),
        v_descale=torch.ones(2, dtype=torch.float32),
        attention_sink_bias=torch.ones((2, 4), dtype=torch.float32),
    )
    kernel = SimpleNamespace(use_paged_kv_tma_raw_desc_issue=True)
    state = _preparation._PagedState(
        scratch_plan=scratch,
        config=None,
        programs={"route": _PagedLaunchers(controls={}, forward_kernel=kernel)},
        metadata={},
        controls=FrozenMapping({}),
    )
    monkeypatch.setattr(_preparation, "variant_key", lambda binding: "route")
    calls = 0

    def fake_materialize(**kwargs):
        nonlocal calls
        calls += 1
        return {
            "plane_tma_descs": (
                torch.empty(2, 16),
                torch.empty(2, 16),
                torch.zeros(2),
                torch.zeros(2),
            ),
            "optional_buffers": {},
        }

    monkeypatch.setattr(_preparation, "materialize_paged_resources", fake_materialize)

    k_cache = torch.empty((4, 128, 2, 64), dtype=torch.bfloat16)
    v_cache = torch.empty((4, 128, 2, 64), dtype=torch.bfloat16)
    first = state.bind(k_cache=k_cache, v_cache=v_cache)
    assert calls == 1
    assert len(state.resources) == 1

    # Varying B (contiguous 1D descales) and T (contiguous FP32 sink) allocate no
    # conversion buffers and must hit the cached storage entry even during capture.
    scratch.options["k_descale"] = torch.ones(8, dtype=torch.float32)
    scratch.options["v_descale"] = torch.ones(8, dtype=torch.float32)
    scratch.options["attention_sink_bias"] = torch.ones((6, 4), dtype=torch.float32)
    monkeypatch.setattr(_preparation, "_capturing", lambda *_args: True)
    second = state.bind(_preparing=False, k_cache=k_cache, v_cache=v_cache)
    assert calls == 1
    assert len(state.resources) == 1
    assert (
        second.scratch._prepared_plane_tma_descs
        is first.scratch._prepared_plane_tma_descs
    )


def test_memory_snapshot_tolerates_gc_eviction_during_accounting(monkeypatch):
    """GC eviction firing while _memory() runs must neither crash nor double-count pool_nbytes."""
    from b12x.attention.paged._scratch import B12XPagedAttentionScratchCaps
    from b12x.attention.paged._tuning import GqaConfig
    from b12x.preparation import DetectedDevice, DeviceIdentity

    scratch_owner = SimpleNamespace(
        _plan_q=torch.empty((1,), dtype=torch.bfloat16),
        _plan_output=torch.empty((1,), dtype=torch.bfloat16),
        _plan_k_cache=torch.empty((1,), dtype=torch.bfloat16),
        _plan_v_cache=torch.empty((1,), dtype=torch.bfloat16),
        _decode_graph_chunk_pages_lut=torch.empty((1,), dtype=torch.int32),
        _plan_metadata_cache=None,
    )
    scratch_plan = ScratchPlan()
    state = _preparation._PagedState(
        scratch_plan=scratch_owner,
        config=None,
        programs={
            "route": _PagedLaunchers(controls={}, forward_kernel=SimpleNamespace())
        },
        metadata={},
        controls=FrozenMapping({}),
    )

    # Create two unreachable cycles holding bound KV pool tensors so gc.collect()
    # triggers _evict_paged_resource both mid-loop (during optional_buffers.values())
    # and during _owned_tensor_nbytes().
    class _GcTriggeringDict(dict):
        def values(self):
            gc.collect()
            return super().values()

    k_tmp1 = torch.empty((2, 64, 2, 64), dtype=torch.bfloat16)
    v_tmp1 = torch.empty((2, 64, 2, 64), dtype=torch.bfloat16)
    k_tmp2 = torch.empty((2, 64, 2, 64), dtype=torch.bfloat16)
    v_tmp2 = torch.empty((2, 64, 2, 64), dtype=torch.bfloat16)
    entry_key1 = ("route", "k1", "v1", (None, None, None))
    entry_key2 = ("route", "k2", "v2", (None, None, None))
    tma_tensor = torch.empty((2, 16), dtype=torch.int64)
    resources1 = {
        "plane_tma_descs": (tma_tensor, tma_tensor, torch.zeros(2), torch.zeros(2)),
        "optional_buffers": _GcTriggeringDict(),
    }
    resources2 = {
        "plane_tma_descs": (tma_tensor, tma_tensor, torch.zeros(2), torch.zeros(2)),
        "optional_buffers": {},
    }
    state.resources[entry_key1] = resources1
    state.resources[entry_key2] = resources2
    _preparation._attach_storage_eviction(state, entry_key1, resources1, k_tmp1, v_tmp1)
    _preparation._attach_storage_eviction(state, entry_key2, resources2, k_tmp2, v_tmp2)
    cycle1: list[object] = [k_tmp1, v_tmp1]
    cycle1.append(cycle1)
    cycle2: list[object] = [k_tmp2, v_tmp2]
    cycle2.append(cycle2)
    del k_tmp1, v_tmp1, k_tmp2, v_tmp2, cycle1, cycle2, scratch_plan

    caps = B12XPagedAttentionScratchCaps(
        mode="decode",
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim_qk=64,
        head_dim_vo=64,
        page_size=16,
        num_cache_pages=4,
        max_batch=2,
        max_total_q=2,
        max_page_table_width=4,
        max_work_items=8,
        max_partial_rows=2,
        use_cuda_graph=False,
        device=torch.device("cpu"),
    )
    config = GqaConfig(
        graph_ctas_per_sm=1,
        cta_tile_q=16,
        query_tiles_per_request=1,
        architecture_max_chunks_per_request=4,
        max_chunks_per_request=4,
        max_work_items=8,
        max_partial_rows=2,
        max_effective_kv_pages=4,
        worst_page_count=4,
        base_chunk_pages_runs=((4, 1),),
    )
    device = DetectedDevice(
        0,
        DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 1),
            sm_count=48,
            product_name="GB10",
        ),
    )

    orig_owned_nbytes = _preparation._owned_tensor_nbytes
    eviction_fired = [False]

    def _evicting_owned_nbytes(tensors):
        gc.collect()
        eviction_fired[0] = len(state.resources) == 0
        return orig_owned_nbytes(tensors)

    monkeypatch.setattr(_preparation, "current_plan", lambda: object())
    monkeypatch.setattr(_preparation, "current_prepared_state", lambda: state)
    monkeypatch.setattr(_preparation, "_owned_tensor_nbytes", _evicting_owned_nbytes)

    reqs = _preparation._memory(caps, config, device)
    assert eviction_fired[0] is True
    # Snapshot had the live entry before eviction, so persistent must equal resident
    # without double-counting pool_nbytes on top of resident.
    assert reqs.persistent[0].required_nbytes == reqs.persistent[0].resident_nbytes


def test_storage_eviction_prevents_aba_on_pool_reallocation(monkeypatch):
    """Freeing KV pool storage evicts TMA resources and prevents data_ptr ABA reuse."""
    scratch = ScratchPlan()
    kernel = SimpleNamespace(use_paged_kv_tma_raw_desc_issue=True)
    state = _preparation._PagedState(
        scratch_plan=scratch,
        config=None,
        programs={"route": _PagedLaunchers(controls={}, forward_kernel=kernel)},
        metadata={},
        controls=FrozenMapping({}),
    )
    monkeypatch.setattr(_preparation, "variant_key", lambda binding: "route")
    calls = 0

    def fake_materialize(**kwargs):
        nonlocal calls
        calls += 1
        return {
            "plane_tma_descs": (
                torch.full((2, 16), calls),
                torch.full((2, 16), calls),
                torch.zeros(2),
                torch.zeros(2),
            ),
            "optional_buffers": {},
        }

    monkeypatch.setattr(_preparation, "materialize_paged_resources", fake_materialize)

    # Temporary pool evicted as soon as its storage is released.
    k_tmp = torch.empty((2, 128, 2, 64), dtype=torch.bfloat16)
    v_tmp = torch.empty((2, 128, 2, 64), dtype=torch.bfloat16)
    state.bind(k_cache=k_tmp, v_cache=v_tmp)
    assert len(state.resources) == 1
    assert calls == 1
    del k_tmp, v_tmp
    gc.collect()
    assert len(state.resources) == 0

    # Shared-storage packed KV views: dropping view tensors while backing pool lives
    # keeps the cached resources alive; dropping the backing pool evicts them.
    packed = torch.empty((2, 128, 2, 128), dtype=torch.bfloat16)
    k_view = packed[..., :64]
    v_view = packed[..., 64:]
    first = state.bind(k_cache=k_view, v_cache=v_view)
    first_descs = first.scratch._prepared_plane_tma_descs
    assert len(state.resources) == 1
    del k_view, v_view, first
    gc.collect()
    assert len(state.resources) == 1
    rebound = state.bind(k_cache=packed[..., :64], v_cache=packed[..., 64:])
    assert rebound.scratch._prepared_plane_tma_descs is first_descs
    assert calls == 2
    del rebound, packed
    gc.collect()
    assert len(state.resources) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_storage_eviction_and_rebind_layout_isolation(monkeypatch):
    """CUDA KV pools evict cached TMA resources on release and isolate optional layouts."""
    device = torch.device("cuda")
    scratch = ScratchPlan()
    kernel = SimpleNamespace(use_paged_kv_tma_raw_desc_issue=True)
    state = _preparation._PagedState(
        scratch_plan=scratch,
        config=None,
        programs={"route": _PagedLaunchers(controls={}, forward_kernel=kernel)},
        metadata={},
        controls=FrozenMapping({}),
    )
    monkeypatch.setattr(_preparation, "variant_key", lambda binding: "route")
    calls = 0

    def fake_materialize(**kwargs):
        nonlocal calls
        calls += 1
        sink = kwargs["attention_sink_bias"]
        optional = {}
        if sink is None:
            optional["attention_sink_bias"] = torch.empty(
                (0,), dtype=torch.float32, device=device
            )
        elif sink.dtype != torch.float32 or not sink.is_contiguous():
            optional["attention_sink_bias"] = torch.empty(
                tuple(sink.shape), dtype=torch.float32, device=device
            )
        return {
            "plane_tma_descs": (
                torch.full((2, 16), calls, dtype=torch.int64, device=device),
                torch.full((2, 16), calls, dtype=torch.int64, device=device),
                torch.zeros(2, dtype=torch.int64, device=device),
                torch.zeros(2, dtype=torch.int64, device=device),
            ),
            "optional_buffers": optional,
        }

    monkeypatch.setattr(_preparation, "materialize_paged_resources", fake_materialize)

    # Allocate a pool, bind, free it, and allocate a differently-shaped pool likely to
    # reuse the same CUDACachingAllocator address.
    k1 = torch.empty((4, 64, 2, 128), dtype=torch.bfloat16, device=device)
    v1 = torch.empty((4, 64, 2, 128), dtype=torch.bfloat16, device=device)
    b1 = state.bind(k_cache=k1, v_cache=v1)
    assert calls == 1
    assert b1.scratch._prepared_optional_buffers["attention_sink_bias"].numel() == 0

    scratch.options["attention_sink_bias"] = torch.ones(
        4, dtype=torch.bfloat16, device=device
    )
    b2 = state.bind(k_cache=k1, v_cache=v1)
    assert calls == 2
    assert b2.scratch._prepared_optional_buffers["attention_sink_bias"].shape == (4,)

    del b1, b2, k1, v1
    gc.collect()
    assert len(state.resources) == 0

    k2 = torch.empty((2, 64, 2, 128), dtype=torch.bfloat16, device=device)
    v2 = torch.empty((2, 64, 2, 128), dtype=torch.bfloat16, device=device)
    b3 = state.bind(k_cache=k2, v_cache=v2)
    assert calls == 3
    assert len(state.resources) == 1
    assert b3.scratch._prepared_plane_tma_descs[0][0, 0].item() == 3
    del b3, k2, v2
    gc.collect()
    assert len(state.resources) == 0
