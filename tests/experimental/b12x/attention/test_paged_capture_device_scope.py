"""Multi-GPU CUDA stream-capture scoping regressions for paged attention."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from b12x.attention.paged import _preparation
from b12x.attention.paged import _scratch as scratch_mod
from b12x.attention.paged._forward import _PagedLaunchers
from b12x.attention.paged._scratch import (
    B12XPagedAttentionScratch,
    B12XPagedAttentionScratchCaps,
    plan_paged_attention_scratch,
)
from b12x.attention.paged.workspace import PagedAttentionWorkspace
from b12x.preparation import FrozenMapping


class _TwoDeviceCaptureTracker:
    """Simulate a two-GPU host where ambient current device starts at cuda:0."""

    STREAM_HANDLES = {0: 0x2000, 1: 0x2001}

    def __init__(self, *, cuda0_capturing: bool, cuda1_capturing: bool) -> None:
        self.active_ordinal = 0
        self.capturing = {0: cuda0_capturing, 1: cuda1_capturing}
        self.entered: list[int] = []
        self.queried_ordinals: list[int] = []
        self.stream_queries: list[int] = []

    def current_stream_handle(self) -> int:
        return self.STREAM_HANDLES[self.active_ordinal]

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        tracker = self

        @contextmanager
        def fake_device(dev):
            parsed = (
                torch.device(dev)
                if not isinstance(dev, int)
                else torch.device("cuda", dev)
            )
            if parsed.type != "cuda":
                yield
                return
            ordinal = (
                tracker.active_ordinal if parsed.index is None else int(parsed.index)
            )
            previous = tracker.active_ordinal
            tracker.active_ordinal = ordinal
            tracker.entered.append(ordinal)
            try:
                yield
            finally:
                tracker.active_ordinal = previous

        def fake_is_capturing() -> bool:
            tracker.queried_ordinals.append(tracker.active_ordinal)
            return tracker.capturing[tracker.active_ordinal]

        def fake_current_stream(device=None):
            if device is None:
                ordinal = tracker.active_ordinal
            elif isinstance(device, int):
                ordinal = device
            else:
                parsed = torch.device(device)
                ordinal = (
                    tracker.active_ordinal
                    if parsed.index is None
                    else int(parsed.index)
                )
            tracker.stream_queries.append(ordinal)
            return SimpleNamespace(cuda_stream=tracker.STREAM_HANDLES[ordinal])

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device", fake_device)
        monkeypatch.setattr(
            torch.cuda, "is_current_stream_capturing", fake_is_capturing
        )
        monkeypatch.setattr(torch.cuda, "current_stream", fake_current_stream)


def _scratch_caps(
    *, mode: str = "decode", use_cuda_graph: bool = True
) -> B12XPagedAttentionScratchCaps:
    return B12XPagedAttentionScratchCaps(
        device=torch.device("cpu"),
        mode=mode,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        num_q_heads=8,
        num_kv_heads=1,
        head_dim_qk=64,
        head_dim_vo=64,
        page_size=64,
        max_total_q=2,
        max_batch=2,
        max_page_table_width=4,
        max_work_items=8,
        max_partial_rows=4,
        num_cache_pages=8,
        use_cuda_graph=use_cuda_graph,
    )


def _make_scratch(
    *, mode: str = "decode", use_cuda_graph: bool = True
) -> B12XPagedAttentionScratch:
    plan = plan_paged_attention_scratch(
        _scratch_caps(mode=mode, use_cuda_graph=use_cuda_graph)
    )
    arena = torch.empty((plan.layout.nbytes,), dtype=torch.uint8)
    scratch = scratch_mod._materialize_paged_attention_scratch(
        plan.caps,
        arena,
        plan.layout,
        plan=None,
        plan_q=plan._plan_q,
        plan_output=plan._plan_output,
        plan_k_cache=plan._plan_k_cache,
        plan_v_cache=plan._plan_v_cache,
        planner_budget=plan._planner_budget,
        plan_metadata_cache=None,
        decode_graph_chunk_pages_lut=None,
        decode_graph_max_chunks_per_req=None,
        use_regular_decode_graph_replay=False,
        owner_scratch_plan=None,
    )
    scratch.device = torch.device("cuda", 1)
    return scratch


def _make_workspace(
    *, mode: str = "decode", use_cuda_graph: bool = True
) -> PagedAttentionWorkspace:
    ws = PagedAttentionWorkspace.for_fixed_capacity(
        mode=mode,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        num_q_heads=8,
        num_kv_heads=1,
        head_dim_qk=64,
        head_dim_vo=64,
        page_size=64,
        max_total_q=2,
        max_batch=2,
        max_page_table_width=4,
        max_work_items=8,
        max_partial_rows=4,
        num_cache_pages=8,
        use_cuda_graph=use_cuda_graph,
    )
    ws.device = torch.device("cuda", 1)
    return ws


class _DeviceLabelledTensor:
    """Lightweight tensor proxy carrying a cuda:1 device label on CPU-only hosts."""

    def __init__(self, backing: torch.Tensor, device: torch.device) -> None:
        self._backing = backing
        self.device = device
        self.shape = backing.shape
        self.dtype = backing.dtype
        self.ndim = backing.ndim

    def stride(self, *args):
        return self._backing.stride(*args)

    def numel(self) -> int:
        return int(self._backing.numel())

    def element_size(self) -> int:
        return int(self._backing.element_size())

    def is_contiguous(self) -> bool:
        return bool(self._backing.is_contiguous())

    def narrow(self, dim: int, start: int, length: int) -> "_DeviceLabelledTensor":
        return _DeviceLabelledTensor(
            self._backing.narrow(dim, start, length), self.device
        )

    def transpose(self, dim0: int, dim1: int) -> "_DeviceLabelledTensor":
        return _DeviceLabelledTensor(self._backing.transpose(dim0, dim1), self.device)

    def data_ptr(self) -> int:
        return int(self._backing.data_ptr())

    def storage_offset(self) -> int:
        return int(self._backing.storage_offset())

    def untyped_storage(self):
        return self._backing.untyped_storage()


def test_scratch_prepare_graph_capture_scopes_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page_table = torch.zeros((2, 4), dtype=torch.int32)
    cache_seqlens = torch.ones((2,), dtype=torch.int32)
    cu_seqlens_q = torch.arange(3, dtype=torch.int32)

    # Target cuda:1 is capturing while ambient cuda:0 is idle -> takes capture fast-path.
    tracker = _TwoDeviceCaptureTracker(cuda0_capturing=False, cuda1_capturing=True)
    tracker.install(monkeypatch)
    scratch = _make_scratch(use_cuda_graph=True)
    with pytest.raises(
        RuntimeError, match="graph-mode paged scratch must be prepared before"
    ):
        scratch.prepare(page_table, cache_seqlens, cu_seqlens_q, active_total_q=2)
    assert tracker.queried_ordinals == [1]
    assert tracker.active_ordinal == 0

    # Ambient cuda:0 is capturing while target cuda:1 is idle -> skips capture fast-path.
    tracker2 = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker2.install(monkeypatch)
    scratch2 = _make_scratch(use_cuda_graph=True)
    sentinel = RuntimeError("reached non-capture plan path")
    monkeypatch.setattr(
        scratch_mod,
        "create_paged_plan",
        lambda *a, **kw: (_ for _ in ()).throw(sentinel),
    )
    with pytest.raises(RuntimeError, match="reached non-capture plan path"):
        scratch2.prepare(page_table, cache_seqlens, cu_seqlens_q, active_total_q=2)
    assert tracker2.queried_ordinals == [1]
    assert tracker2.active_ordinal == 0


def test_scratch_prepare_missing_active_total_q_scopes_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page_table = torch.zeros((2, 4), dtype=torch.int32)
    cache_seqlens = torch.ones((2,), dtype=torch.int32)
    cu_seqlens_q = torch.arange(3, dtype=torch.int32)

    tracker = _TwoDeviceCaptureTracker(cuda0_capturing=False, cuda1_capturing=True)
    tracker.install(monkeypatch)
    scratch = _make_scratch(use_cuda_graph=False)
    with pytest.raises(
        RuntimeError,
        match="requires active_total_q to be supplied before CUDA graph capture",
    ):
        scratch.prepare(page_table, cache_seqlens, cu_seqlens_q, active_total_q=None)
    assert tracker.queried_ordinals == [1]
    assert tracker.active_ordinal == 0

    tracker2 = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker2.install(monkeypatch)
    scratch2 = _make_scratch(use_cuda_graph=False)
    sentinel = RuntimeError("reached non-capture infer_paged_mode")
    monkeypatch.setattr(
        scratch_mod,
        "infer_paged_mode",
        lambda *a, **kw: (_ for _ in ()).throw(sentinel),
    )
    with pytest.raises(RuntimeError, match="reached non-capture infer_paged_mode"):
        scratch2.prepare(page_table, cache_seqlens, cu_seqlens_q, active_total_q=None)
    assert tracker2.queried_ordinals == [1]
    assert tracker2.active_ordinal == 0


def test_scratch_update_decode_metadata_host_write_scopes_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.attention.paged import graph_replay

    monkeypatch.setattr(
        graph_replay,
        "update_regular_decode_graph_chunk_metadata_from_lut",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        graph_replay,
        "update_decode_graph_chunk_metadata",
        lambda **kwargs: None,
    )

    def _prepared_scratch() -> B12XPagedAttentionScratch:
        scratch = _make_scratch(mode="decode", use_cuda_graph=True)
        scratch._plan = SimpleNamespace(
            total_q=2,
            window_left=-1,
            gqa_group_size=8,
            cta_tile_q=8,
            msa_block_sparse=False,
            split_kv=True,
            kv_chunk_size=64,
        )
        scratch._use_regular_decode_graph_replay = True
        scratch._decode_graph_chunk_pages_lut = torch.ones((4,), dtype=torch.int32)
        scratch.cache_seqlens = torch.ones((2,), dtype=torch.int32)
        scratch.cu_seqlens_q = torch.arange(3, dtype=torch.int32)
        scratch.total_num_rows_ptr[0] = -77
        return scratch

    # Target cuda:1 capturing while ambient cuda:0 idle -> must NOT write total_num_rows_ptr[0].
    tracker = _TwoDeviceCaptureTracker(cuda0_capturing=False, cuda1_capturing=True)
    tracker.install(monkeypatch)
    scratch = _prepared_scratch()
    scratch.update_decode_graph_replay_metadata_from_runtime_cache_seqlens()
    assert int(scratch.total_num_rows_ptr[0]) == -77
    assert tracker.queried_ordinals == [1]
    assert tracker.active_ordinal == 0

    # Ambient cuda:0 capturing while target cuda:1 idle -> updates total_num_rows_ptr[0].
    tracker2 = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker2.install(monkeypatch)
    scratch2 = _prepared_scratch()
    scratch2.update_decode_graph_replay_metadata_from_runtime_cache_seqlens()
    assert int(scratch2.total_num_rows_ptr[0]) == int(scratch2._plan.total_q)
    assert tracker2.queried_ordinals == [1]
    assert tracker2.active_ordinal == 0


def test_scratch_plan_replay_state_prep_and_bind_scope_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page_table = torch.zeros((2, 4), dtype=torch.int32)
    cache_seqlens = torch.ones((2,), dtype=torch.int32)
    cu_seqlens_q = torch.arange(3, dtype=torch.int32)

    # 1. prepare_graph_replay_state (extend)
    extend_plan = plan_paged_attention_scratch(
        _scratch_caps(mode="extend", use_cuda_graph=True)
    )
    object.__setattr__(extend_plan.caps, "device", torch.device("cuda", 1))

    tracker = _TwoDeviceCaptureTracker(cuda0_capturing=False, cuda1_capturing=True)
    tracker.install(monkeypatch)
    with pytest.raises(
        RuntimeError,
        match="prepare_graph_replay_state must be called before CUDA graph capture",
    ):
        extend_plan.prepare_graph_replay_state(
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            active_total_q=2,
        )
    assert tracker.queried_ordinals == [1]
    assert tracker.active_ordinal == 0

    tracker2 = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker2.install(monkeypatch)
    with pytest.raises(ValueError, match="window_left must be -1"):
        extend_plan.prepare_graph_replay_state(
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            active_total_q=2,
            window_left=-2,
        )
    assert tracker2.queried_ordinals == [1]
    assert tracker2.active_ordinal == 0

    # 2. prepare_decode_graph_replay_state
    decode_plan = plan_paged_attention_scratch(
        _scratch_caps(mode="decode", use_cuda_graph=True)
    )
    object.__setattr__(decode_plan.caps, "device", torch.device("cuda", 1))

    tracker3 = _TwoDeviceCaptureTracker(cuda0_capturing=False, cuda1_capturing=True)
    tracker3.install(monkeypatch)
    with pytest.raises(
        RuntimeError, match="prepare_decode_graph_replay_state must be called before"
    ):
        decode_plan.prepare_decode_graph_replay_state(
            batch=2,
            total_q_capacity=2,
            max_page_table_width=4,
            max_cache_page_count=4,
        )
    assert tracker3.queried_ordinals == [1]
    assert tracker3.active_ordinal == 0

    tracker4 = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker4.install(monkeypatch)
    with pytest.raises(ValueError, match="batch must be positive"):
        decode_plan.prepare_decode_graph_replay_state(
            batch=0,
            total_q_capacity=2,
            max_page_table_width=4,
            max_cache_page_count=4,
        )
    assert tracker4.queried_ordinals == [1]
    assert tracker4.active_ordinal == 0

    # 3. B12XPagedAttentionScratchPlan.bind marks decode capture state per target device
    monkeypatch.setattr(
        scratch_mod,
        "build_paged_attention_binding",
        lambda **kwargs: SimpleNamespace(scratch=kwargs["scratch"]),
    )

    def _make_bound_plan():
        plan = plan_paged_attention_scratch(
            _scratch_caps(mode="decode", use_cuda_graph=True)
        )
        arena = torch.empty((plan.layout.nbytes,), dtype=torch.uint8)
        plan._plan = SimpleNamespace(
            page_table_shape=(2, 4),
            total_q=2,
            window_left=-1,
            enable_cuda_graph=True,
            msa_block_sparse=False,
            split_kv=False,
        )
        plan._plan_metadata_cache = SimpleNamespace(
            request_indices=torch.zeros((8,), dtype=torch.int32),
            qo_tile_indices=torch.zeros((8,), dtype=torch.int32),
            kv_tile_indices=torch.zeros((8,), dtype=torch.int32),
            merge_indptr=torch.zeros((3,), dtype=torch.int32),
            o_indptr=torch.zeros((3,), dtype=torch.int32),
            block_valid_mask=torch.zeros((8,), dtype=torch.int32),
            kv_chunk_size_ptr=torch.zeros((1,), dtype=torch.int32),
            total_num_rows_ptr=torch.zeros((1,), dtype=torch.int32),
            kv_window_start_tokens=torch.zeros((2,), dtype=torch.int32),
        )
        plan._decode_graph_chunk_pages_lut = torch.ones((4,), dtype=torch.int32)
        object.__setattr__(plan.caps, "device", torch.device("cuda", 1))
        return plan, arena

    q = torch.empty((2, 8, 64), dtype=torch.bfloat16)
    kv = torch.empty((8, 64, 1, 64), dtype=torch.bfloat16)
    out = torch.empty_like(q)

    plan_cap, arena_cap = _make_bound_plan()
    tracker5 = _TwoDeviceCaptureTracker(cuda0_capturing=False, cuda1_capturing=True)
    tracker5.install(monkeypatch)
    plan_cap.bind(
        scratch=arena_cap,
        q=q,
        k_cache=kv,
        v_cache=kv,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
    )
    assert plan_cap._decode_graph_replay_state_captured is True
    assert tracker5.queried_ordinals == [1]
    assert tracker5.active_ordinal == 0

    plan_idle, arena_idle = _make_bound_plan()
    tracker6 = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker6.install(monkeypatch)
    plan_idle.bind(
        scratch=arena_idle,
        q=q,
        k_cache=kv,
        v_cache=kv,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
    )
    assert plan_idle._decode_graph_replay_state_captured is False
    assert tracker6.queried_ordinals == [1]
    assert tracker6.active_ordinal == 0


def test_workspace_prepare_replay_and_run_scope_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.attention.paged._forward as forward_mod
    import b12x.attention.paged.workspace as ws_mod

    page_table = torch.zeros((2, 4), dtype=torch.int32)
    cache_seqlens = torch.ones((2,), dtype=torch.int32)
    cu_seqlens_q = torch.arange(3, dtype=torch.int32)

    # 1. workspace.prepare (use_cuda_graph=True)
    tracker = _TwoDeviceCaptureTracker(cuda0_capturing=False, cuda1_capturing=True)
    tracker.install(monkeypatch)
    ws = _make_workspace(use_cuda_graph=True)
    with pytest.raises(
        RuntimeError, match="graph-mode paged workspace must be prepared before"
    ):
        ws.prepare(page_table, cache_seqlens, cu_seqlens_q, active_total_q=2)
    assert tracker.queried_ordinals == [1]
    assert tracker.active_ordinal == 0

    tracker2 = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker2.install(monkeypatch)
    ws2 = _make_workspace(use_cuda_graph=True)
    sentinel = RuntimeError("reached non-capture workspace plan")
    monkeypatch.setattr(
        ws_mod, "create_paged_plan", lambda *a, **kw: (_ for _ in ()).throw(sentinel)
    )
    with pytest.raises(RuntimeError, match="reached non-capture workspace plan"):
        ws2.prepare(page_table, cache_seqlens, cu_seqlens_q, active_total_q=2)
    assert tracker2.queried_ordinals == [1]
    assert tracker2.active_ordinal == 0

    # 2. workspace.prepare (use_cuda_graph=False, active_total_q=None)
    tracker3 = _TwoDeviceCaptureTracker(cuda0_capturing=False, cuda1_capturing=True)
    tracker3.install(monkeypatch)
    ws3 = _make_workspace(use_cuda_graph=False)
    with pytest.raises(
        RuntimeError,
        match="requires active_total_q to be supplied before CUDA graph capture",
    ):
        ws3.prepare(page_table, cache_seqlens, cu_seqlens_q, active_total_q=None)
    assert tracker3.queried_ordinals == [1]
    assert tracker3.active_ordinal == 0

    tracker4 = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker4.install(monkeypatch)
    ws4 = _make_workspace(use_cuda_graph=False)
    sentinel2 = RuntimeError("reached non-capture workspace infer")
    monkeypatch.setattr(
        ws_mod, "infer_paged_mode", lambda *a, **kw: (_ for _ in ()).throw(sentinel2)
    )
    with pytest.raises(RuntimeError, match="reached non-capture workspace infer"):
        ws4.prepare(page_table, cache_seqlens, cu_seqlens_q, active_total_q=None)
    assert tracker4.queried_ordinals == [1]
    assert tracker4.active_ordinal == 0

    # 3. workspace.prepare_decode_graph_replay_state
    tracker5 = _TwoDeviceCaptureTracker(cuda0_capturing=False, cuda1_capturing=True)
    tracker5.install(monkeypatch)
    ws5 = _make_workspace(use_cuda_graph=True)
    with pytest.raises(
        RuntimeError, match="prepare_decode_graph_replay_state must be called before"
    ):
        ws5.prepare_decode_graph_replay_state(
            batch=2,
            max_page_table_width=4,
            max_cache_page_count=4,
        )
    assert tracker5.queried_ordinals == [1]
    assert tracker5.active_ordinal == 0

    tracker6 = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker6.install(monkeypatch)
    ws6 = _make_workspace(use_cuda_graph=True)
    with pytest.raises(ValueError, match="batch must exactly match"):
        ws6.prepare_decode_graph_replay_state(
            batch=1,
            max_page_table_width=4,
            max_cache_page_count=4,
        )
    assert tracker6.queried_ordinals == [1]
    assert tracker6.active_ordinal == 0

    # 4. workspace.run(prepare_decode_graph_metadata=True)
    q = torch.empty((2, 8, 64), dtype=torch.bfloat16)
    kv = torch.empty((8, 64, 1, 64), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    monkeypatch.setattr(
        forward_mod, "paged_attention_forward", lambda **kwargs: (out, None)
    )

    def _run_workspace(
        cuda0_cap: bool, cuda1_cap: bool
    ) -> tuple[list[tuple[int, int]], _TwoDeviceCaptureTracker]:
        t = _TwoDeviceCaptureTracker(
            cuda0_capturing=cuda0_cap, cuda1_capturing=cuda1_cap
        )
        t.install(monkeypatch)
        w = _make_workspace(use_cuda_graph=True)
        w._plan = object()
        w._decode_graph_chunk_pages_lut = object()
        update_events: list[tuple[int, int]] = []

        def _update():
            update_events.append((t.active_ordinal, t.current_stream_handle()))

        monkeypatch.setattr(
            w, "update_decode_graph_replay_metadata_from_runtime_cache_seqlens", _update
        )
        monkeypatch.setattr(
            w, "bind_paged_attention", lambda **kwargs: SimpleNamespace()
        )
        w.run(q, kv, kv, output=out, prepare_decode_graph_metadata=True)
        return update_events, t

    updates_cap, t_cap = _run_workspace(cuda0_cap=False, cuda1_cap=True)
    assert updates_cap == []
    assert t_cap.queried_ordinals == [1]
    assert t_cap.active_ordinal == 0

    updates_idle, t_idle = _run_workspace(cuda0_cap=True, cuda1_cap=False)
    assert updates_idle == [(1, 0x2001)]
    assert t_idle.queried_ordinals == [1]
    assert t_idle.active_ordinal == 0


def test_preparation_capturing_and_bind_scope_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Direct _capturing(device)
    tracker = _TwoDeviceCaptureTracker(cuda0_capturing=False, cuda1_capturing=True)
    tracker.install(monkeypatch)
    assert _preparation._capturing(torch.device("cuda", 1)) is True
    assert _preparation._capturing(torch.device("cuda", 0)) is False
    assert tracker.queried_ordinals == [1, 0]
    assert tracker.active_ordinal == 0

    # 2. _PagedState.bind scopes _capturing() to binding.k_cache.device
    class _StubScratchPlan:
        _q2k_indices_data_ptr = None

        def bind(self, *, metadata_launchers, k_cache, v_cache):
            return SimpleNamespace(
                k_cache=k_cache,
                v_cache=v_cache,
                k_descale=None,
                v_descale=None,
                attention_sink_bias=None,
                scratch=SimpleNamespace(plan=SimpleNamespace(num_kv_heads=1)),
            )

    def _make_state():
        return _preparation._PagedState(
            scratch_plan=_StubScratchPlan(),
            config=None,
            programs={
                "route": _PagedLaunchers(controls={}, forward_kernel=SimpleNamespace())
            },
            metadata={},
            controls=FrozenMapping({}),
        )

    monkeypatch.setattr(_preparation, "variant_key", lambda binding: "route")
    k_raw = torch.empty((2, 64, 1, 64), dtype=torch.bfloat16)
    v_raw = torch.empty((2, 64, 1, 64), dtype=torch.bfloat16)
    k_dev1 = _DeviceLabelledTensor(k_raw, torch.device("cuda", 1))
    v_dev1 = _DeviceLabelledTensor(v_raw, torch.device("cuda", 1))

    # Target cuda:1 capturing while ambient cuda:0 idle -> rejects resource creation.
    tracker_bind_cap = _TwoDeviceCaptureTracker(
        cuda0_capturing=False, cuda1_capturing=True
    )
    tracker_bind_cap.install(monkeypatch)
    monkeypatch.setattr(
        _preparation,
        "materialize_paged_resources",
        lambda **kwargs: pytest.fail(
            "capture on cuda:1 must not materialize resources"
        ),
    )
    with pytest.raises(ValueError, match="resources cannot be created during CUDA"):
        _make_state().bind(_preparing=False, k_cache=k_dev1, v_cache=v_dev1)
    assert tracker_bind_cap.queried_ordinals == [1]
    assert tracker_bind_cap.active_ordinal == 0

    # Ambient cuda:0 capturing while target cuda:1 idle -> materializes resources cleanly.
    tracker_bind_idle = _TwoDeviceCaptureTracker(
        cuda0_capturing=True, cuda1_capturing=False
    )
    tracker_bind_idle.install(monkeypatch)
    materialized = 0

    def _fake_materialize(**kwargs):
        nonlocal materialized
        materialized += 1
        return {
            "plane_tma_descs": (None, None, torch.zeros(2), torch.zeros(2)),
            "optional_buffers": {},
        }

    monkeypatch.setattr(_preparation, "materialize_paged_resources", _fake_materialize)
    _make_state().bind(_preparing=False, k_cache=k_dev1, v_cache=v_dev1)
    assert materialized == 1
    assert tracker_bind_idle.queried_ordinals == [1]
    assert tracker_bind_idle.active_ordinal == 0

    # Broken CUDA device context in _capturing / bind degrades safely to False.
    @contextmanager
    def _failing_device(_dev):
        raise RuntimeError("broken CUDA context")
        yield

    monkeypatch.setattr(torch.cuda, "device", _failing_device)
    assert _preparation._capturing(torch.device("cuda", 1)) is False
    materialized = 0
    _make_state().bind(_preparing=False, k_cache=k_dev1, v_cache=v_dev1)
    assert materialized == 1


def test_forward_capture_decode_metadata_scopes_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.attention.paged._forward import (
        _capture_decode_graph_replay_metadata_if_needed,
    )

    def _make_stub_scratch(tracker: _TwoDeviceCaptureTracker):
        events: list[tuple[int, int]] = []

        class _Scratch:
            device = torch.device("cuda", 1)
            use_cuda_graph = True
            mode = "decode"
            _decode_graph_chunk_pages_lut = object()
            _plan = object()
            _owner_scratch_plan = None
            _decode_graph_metadata_captured_in_graph = False

            def update_decode_graph_replay_metadata_from_runtime_cache_seqlens(
                self,
            ) -> None:
                events.append((tracker.active_ordinal, tracker.current_stream_handle()))

        return _Scratch(), events

    # Target cuda:1 capturing while ambient cuda:0 idle -> inserts decode updater node on cuda:1.
    tracker = _TwoDeviceCaptureTracker(cuda0_capturing=False, cuda1_capturing=True)
    tracker.install(monkeypatch)
    scratch_cap, events_cap = _make_stub_scratch(tracker)
    _capture_decode_graph_replay_metadata_if_needed(scratch_cap)
    assert events_cap == [(1, 0x2001)]
    assert scratch_cap._decode_graph_metadata_captured_in_graph is True
    assert tracker.queried_ordinals == [1]
    assert tracker.active_ordinal == 0

    # Ambient cuda:0 capturing while target cuda:1 idle -> does NOT insert updater node.
    tracker2 = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker2.install(monkeypatch)
    scratch_idle, events_idle = _make_stub_scratch(tracker2)
    _capture_decode_graph_replay_metadata_if_needed(scratch_idle)
    assert events_idle == []
    assert scratch_idle._decode_graph_metadata_captured_in_graph is False
    assert tracker2.queried_ordinals == [1]
    assert tracker2.active_ordinal == 0


def test_graph_replay_triton_launches_scope_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.attention.paged import graph_replay

    dev1 = torch.device("cuda", 1)
    tracker = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker.install(monkeypatch)

    seen_launches: list[tuple[str, int, int]] = []

    def _record_launch_triton(kernel, grid, *args, **constexprs):
        seen_launches.append(
            ("eager", tracker.active_ordinal, tracker.current_stream_handle())
        )
        return ("compiled", kernel)

    class _FakeCompiledKernel:
        def __getitem__(self, _grid):
            def _run(*_args):
                seen_launches.append(
                    (
                        "prepared",
                        tracker.active_ordinal,
                        tracker.current_stream_handle(),
                    )
                )

            return _run

    monkeypatch.setattr(graph_replay, "launch_triton", _record_launch_triton)

    t1 = _DeviceLabelledTensor(torch.zeros((2,), dtype=torch.int32), dev1)
    graph_replay._metadata_launch(
        object(), "decode_fused", None, (1,), (t1,), {"BLOCK_BATCH": 32}
    )
    graph_replay._metadata_launch(
        object(),
        "decode_fused",
        {"decode_fused": _FakeCompiledKernel()},
        (1,),
        (t1,),
        {},
    )
    assert seen_launches == [
        ("eager", 1, 0x2001),
        ("prepared", 1, 0x2001),
    ]
    assert tracker.active_ordinal == 0

    # Verify all direct Triton launches in graph_replay.py and workspace.py.
    direct_launches: list[tuple[str, int, int]] = []

    def _make_direct_kernel(label: str):
        class _FakeDirectKernel:
            def __getitem__(self, _grid):
                def _run(*_args, **_kwargs):
                    direct_launches.append(
                        (
                            label,
                            tracker.active_ordinal,
                            tracker.current_stream_handle(),
                        )
                    )

                return _run

        return _FakeDirectKernel()

    monkeypatch.setattr(
        graph_replay,
        "stage_decode_cuda_graph_metadata_triton",
        _make_direct_kernel("stage"),
    )
    monkeypatch.setattr(
        graph_replay,
        "patch_decode_cuda_graph_current_pages_triton",
        _make_direct_kernel("patch"),
    )
    monkeypatch.setattr(
        graph_replay,
        "build_decode_graph_page_table_full_triton",
        _make_direct_kernel("page_table"),
    )
    monkeypatch.setattr(
        graph_replay,
        "update_decode_graph_chunk_metadata_fused",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        graph_replay,
        "update_msa_decode_graph_chunk_metadata",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        graph_replay,
        "update_regular_decode_graph_chunk_metadata_from_lut",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        graph_replay,
        "update_regular_decode_graph_chunk_metadata",
        lambda **kwargs: None,
    )

    req_to_token = _DeviceLabelledTensor(torch.zeros((4, 128), dtype=torch.int32), dev1)
    req_pool_indices = _DeviceLabelledTensor(torch.zeros((2,), dtype=torch.int32), dev1)
    seq_lens = _DeviceLabelledTensor(torch.ones((2,), dtype=torch.int32), dev1)
    cache_seqlens = _DeviceLabelledTensor(torch.ones((2,), dtype=torch.int32), dev1)
    cu_seqlens_q = _DeviceLabelledTensor(torch.arange(3, dtype=torch.int32), dev1)
    page_table = _DeviceLabelledTensor(torch.zeros((2, 4), dtype=torch.int32), dev1)
    out_cache_loc = _DeviceLabelledTensor(torch.zeros((2,), dtype=torch.int32), dev1)
    vec8 = _DeviceLabelledTensor(torch.zeros((8,), dtype=torch.int32), dev1)
    vec3 = _DeviceLabelledTensor(torch.zeros((3,), dtype=torch.int32), dev1)
    vec2 = _DeviceLabelledTensor(torch.zeros((2,), dtype=torch.int32), dev1)
    vec1 = _DeviceLabelledTensor(torch.zeros((1,), dtype=torch.int32), dev1)
    lut = _DeviceLabelledTensor(torch.ones((4,), dtype=torch.int32), dev1)

    graph_replay.stage_decode_cuda_graph_metadata(
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        page_table=page_table,
        page_size=64,
    )
    graph_replay.patch_decode_cuda_graph_current_pages(
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        out_cache_loc=out_cache_loc,
        page_size=64,
    )
    graph_replay.update_decode_graph_replay_metadata(
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        request_indices=vec8,
        qo_tile_indices=vec8,
        kv_tile_indices=vec8,
        merge_indptr=vec3,
        o_indptr=vec3,
        block_valid_mask=vec8,
        kv_chunk_size_ptr=vec1,
        kv_window_start_tokens=vec2,
        decode_chunk_pages_lut=lut,
        page_size=64,
    )
    graph_replay.update_msa_decode_graph_replay_metadata(
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        request_indices=vec8,
        qo_tile_indices=vec8,
        kv_tile_indices=vec8,
        merge_indptr=vec3,
        o_indptr=vec3,
        block_valid_mask=vec8,
        kv_chunk_size_ptr=vec1,
        kv_window_start_tokens=vec2,
        kv_chunk_size=64,
        page_size=64,
    )
    graph_replay.update_regular_decode_graph_replay_metadata(
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        merge_indptr=vec3,
        o_indptr=vec3,
        kv_chunk_size_ptr=vec1,
        kv_window_start_tokens=vec2,
        decode_chunk_pages_lut=lut,
        page_size=64,
    )

    ws = _make_workspace(mode="decode", use_cuda_graph=True)
    ws._plan = SimpleNamespace(
        split_kv=False,
        kv_chunk_size=64,
        window_left=-1,
        gqa_group_size=8,
        cta_tile_q=8,
        page_table_shape=(2, 4),
    )
    ws._decode_graph_chunk_pages_lut = lut
    ws._decode_graph_max_chunks_per_req = 1
    ws._decode_graph_max_q_tiles_per_req = 1
    ws.page_table = page_table
    ws.cache_seqlens = cache_seqlens
    ws.update_decode_graph_replay_metadata(
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
    )

    assert direct_launches == [
        ("stage", 1, 0x2001),
        ("patch", 1, 0x2001),
        ("page_table", 1, 0x2001),
        ("page_table", 1, 0x2001),
        ("page_table", 1, 0x2001),
        ("page_table", 1, 0x2001),
    ]
    assert tracker.active_ordinal == 0

    # compile_graph_replay warm() scopes launch_triton to target device too.
    warm_launches: list[tuple[int, int]] = []
    monkeypatch.setattr(
        graph_replay,
        "launch_triton",
        lambda kernel, grid, *args, **constexprs: (
            warm_launches.append(
                (tracker.active_ordinal, tracker.current_stream_handle())
            ),
            kernel,
        )[1],
    )
    warm_scratch = SimpleNamespace(
        plan=SimpleNamespace(
            page_table_shape=(2, 4),
            split_kv=False,
            window_left=64,
            msa_union_tile=False,
        ),
        use_cuda_graph=True,
        mode="decode",
        page_size=64,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        request_indices=vec8,
        qo_tile_indices=vec8,
        kv_tile_indices=vec8,
        merge_indptr=vec3,
        o_indptr=vec3,
        block_valid_mask=vec8,
        kv_chunk_size_ptr=vec1,
        kv_window_start_tokens=vec2,
        total_num_rows_ptr=vec1,
    )
    progs = graph_replay.compile_graph_replay(SimpleNamespace(scratch=warm_scratch))
    assert "decode_window_start" in progs
    assert warm_launches == [(1, 0x2001)]
    assert tracker.active_ordinal == 0


def test_idle_cuda1_prepare_launches_metadata_updater_on_cuda1_not_capturing_cuda0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ambient cuda:0 is capturing and cuda:1 is idle, metadata launches stay on cuda:1."""
    from b12x.attention.paged import graph_replay

    dev1 = torch.device("cuda", 1)
    tracker = _TwoDeviceCaptureTracker(cuda0_capturing=True, cuda1_capturing=False)
    tracker.install(monkeypatch)

    launched_on: list[tuple[int, int]] = []

    def _record_launch_triton(kernel, grid, *args, **constexprs):
        launched_on.append((tracker.active_ordinal, tracker.current_stream_handle()))
        return object()

    monkeypatch.setattr(graph_replay, "launch_triton", _record_launch_triton)

    page_table = _DeviceLabelledTensor(torch.zeros((2, 4), dtype=torch.int32), dev1)
    cache_seqlens = _DeviceLabelledTensor(torch.ones((2,), dtype=torch.int32), dev1)
    cu_seqlens_q = _DeviceLabelledTensor(torch.arange(3, dtype=torch.int32), dev1)
    lut = _DeviceLabelledTensor(torch.ones((4,), dtype=torch.int32), dev1)

    # 1. scratch.prepare() -> update_decode_graph_replay_metadata_from_runtime_cache_seqlens()
    scratch = _make_scratch(mode="decode", use_cuda_graph=True)
    scratch._plan = SimpleNamespace(
        total_q=2,
        window_left=-1,
        gqa_group_size=8,
        cta_tile_q=8,
        msa_block_sparse=False,
        split_kv=True,
        kv_chunk_size=64,
        page_table_shape=(2, 4),
    )
    scratch._use_regular_decode_graph_replay = True
    scratch._decode_graph_chunk_pages_lut = lut
    scratch._plan_metadata_cache = SimpleNamespace()
    monkeypatch.setattr(scratch, "_bind_runtime_metadata", lambda *_a, **_kw: None)
    monkeypatch.setattr(scratch, "_copy_cached_plan_metadata", lambda *_a, **_kw: None)
    scratch.cache_seqlens = cache_seqlens
    scratch.merge_indptr = _DeviceLabelledTensor(
        torch.zeros((3,), dtype=torch.int32), dev1
    )
    scratch.o_indptr = _DeviceLabelledTensor(torch.zeros((3,), dtype=torch.int32), dev1)
    scratch.kv_chunk_size_ptr = _DeviceLabelledTensor(
        torch.zeros((1,), dtype=torch.int32), dev1
    )
    scratch.kv_window_start_tokens = _DeviceLabelledTensor(
        torch.zeros((2,), dtype=torch.int32), dev1
    )
    scratch.prepare(page_table, cache_seqlens, cu_seqlens_q, active_total_q=2)

    # 2. workspace.prepare() -> update_decode_graph_replay_metadata_from_runtime_cache_seqlens()
    ws = _make_workspace(mode="decode", use_cuda_graph=True)
    ws._plan = SimpleNamespace(
        total_q=2,
        window_left=-1,
        gqa_group_size=8,
        cta_tile_q=8,
        msa_block_sparse=False,
        split_kv=True,
        kv_chunk_size=64,
        page_table_shape=(2, 4),
    )
    ws._use_regular_decode_graph_replay = True
    ws._decode_graph_chunk_pages_lut = lut
    ws._decode_graph_max_chunks_per_req = 1
    ws._decode_graph_max_q_tiles_per_req = 1
    monkeypatch.setattr(
        ws, "_validate_decode_graph_runtime_contract", lambda **_kw: None
    )
    monkeypatch.setattr(ws, "_copy_runtime_metadata", lambda *_a, **_kw: None)
    ws.cache_seqlens = cache_seqlens
    ws.merge_indptr = _DeviceLabelledTensor(torch.zeros((3,), dtype=torch.int32), dev1)
    ws.o_indptr = _DeviceLabelledTensor(torch.zeros((3,), dtype=torch.int32), dev1)
    ws.kv_chunk_size_ptr = _DeviceLabelledTensor(
        torch.zeros((1,), dtype=torch.int32), dev1
    )
    ws.kv_window_start_tokens = _DeviceLabelledTensor(
        torch.zeros((2,), dtype=torch.int32), dev1
    )
    ws.prepare(page_table, cache_seqlens, cu_seqlens_q, active_total_q=2)

    assert launched_on == [(1, 0x2001), (1, 0x2001)]
    assert tracker.active_ordinal == 0


@pytest.mark.parametrize(
    ("cuda0_capturing", "cuda1_capturing"),
    [(False, True), (True, False)],
)
def test_paged_attention_forward_scopes_metadata_stream_and_launches_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    cuda0_capturing: bool,
    cuda1_capturing: bool,
) -> None:
    """paged_attention_forward must execute metadata, stream lookup, forward, and merge on q.device."""
    import b12x.attention.paged._forward as forward_mod

    dev1 = torch.device("cuda", 1)
    tracker = _TwoDeviceCaptureTracker(
        cuda0_capturing=cuda0_capturing, cuda1_capturing=cuda1_capturing
    )
    tracker.install(monkeypatch)

    metadata_events: list[tuple[int, int]] = []
    launch_events: list[tuple[str, int, int]] = []

    monkeypatch.setattr(forward_mod, "_to_kernel_tensor", lambda t, *_a, **_kw: t)
    monkeypatch.setattr(forward_mod, "_as_int32_tensor", lambda t: t)
    monkeypatch.setattr(forward_mod, "_tensor_meta_key", lambda *_a, **_kw: ())
    monkeypatch.setattr(forward_mod, "_paged_kv_cache_meta_key", lambda *_a, **_kw: ())
    monkeypatch.setattr(
        forward_mod,
        "run_compiled",
        lambda prog, args: launch_events.append(
            (str(prog), tracker.active_ordinal, int(args[-1]))
        ),
    )

    q = _DeviceLabelledTensor(torch.empty((2, 8, 64), dtype=torch.bfloat16), dev1)
    kv = _DeviceLabelledTensor(torch.empty((8, 64, 1, 64), dtype=torch.bfloat16), dev1)
    out = _DeviceLabelledTensor(torch.empty((2, 8, 64), dtype=torch.bfloat16), dev1)
    tmp_out = _DeviceLabelledTensor(torch.empty((4, 8, 64), dtype=torch.bfloat16), dev1)
    tmp_lse = _DeviceLabelledTensor(torch.empty((4, 8), dtype=torch.float32), dev1)
    lse = _DeviceLabelledTensor(torch.empty((8, 2), dtype=torch.float32), dev1)
    page_table = _DeviceLabelledTensor(torch.zeros((2, 4), dtype=torch.int32), dev1)
    cache_seqlens = _DeviceLabelledTensor(torch.ones((2,), dtype=torch.int32), dev1)
    cu_seqlens_q = _DeviceLabelledTensor(torch.arange(3, dtype=torch.int32), dev1)
    vec8 = _DeviceLabelledTensor(torch.zeros((8,), dtype=torch.int32), dev1)
    vec3 = _DeviceLabelledTensor(torch.zeros((3,), dtype=torch.int32), dev1)
    vec2 = _DeviceLabelledTensor(torch.zeros((2,), dtype=torch.int32), dev1)
    vec1 = _DeviceLabelledTensor(torch.zeros((1,), dtype=torch.int32), dev1)
    sink = _DeviceLabelledTensor(torch.empty((0,), dtype=torch.float32), dev1)
    desc_ptrs = _DeviceLabelledTensor(torch.zeros((1,), dtype=torch.int64), dev1)

    plan = SimpleNamespace(
        mode="decode",
        split_kv=True,
        enable_cuda_graph=True,
        total_q=2,
        num_q_heads=8,
        num_kv_heads=1,
        gqa_group_size=8,
        head_dim_qk=64,
        head_dim_vo=64,
        page_size=64,
        window_left=-1,
        msa_block_sparse=False,
        msa_union_tile=False,
        page_table_shape=(2, 4),
        total_num_partial_rows=4,
    )

    class _StubWorkspace:
        device = dev1
        mode = "decode"
        use_cuda_graph = True
        fixed_capacity = False
        _plan = plan
        _decode_graph_chunk_pages_lut = object()
        _owner_scratch_plan = None
        _decode_graph_metadata_captured_in_graph = False
        _prepared_optional_buffers = {"attention_sink_bias": sink}
        _prepared_plane_tma_descs = (None, None, desc_ptrs, desc_ptrs)

        def __init__(self) -> None:
            self.plan = plan
            self.page_table = page_table
            self.cache_seqlens = cache_seqlens
            self.cu_seqlens_q = cu_seqlens_q
            self.tmp_output = tmp_out
            self.tmp_lse = tmp_lse
            self.lse = lse
            self.request_indices = vec8
            self.qo_tile_indices = vec8
            self.kv_tile_indices = vec8
            self.o_indptr = vec3
            self.merge_indptr = vec3
            self.kv_chunk_size_ptr = vec1
            self.kv_window_start_tokens = vec2
            self.block_valid_mask = vec8
            self.total_num_rows_ptr = vec1

        def update_decode_graph_replay_metadata_from_runtime_cache_seqlens(
            self,
        ) -> None:
            metadata_events.append(
                (tracker.active_ordinal, tracker.current_stream_handle())
            )

    ws = _StubWorkspace()
    binding = SimpleNamespace(
        q=q,
        k_cache=kv,
        v_cache=kv,
        scratch=ws,
        output=out,
        q2k_indices=None,
        k_descale=None,
        v_descale=None,
        attention_sink_bias=None,
        relative_attention_bias=None,
        relative_bias_factors=None,
        relative_bias_projection=None,
    )
    launchers = _PagedLaunchers(
        controls={},
        traits=SimpleNamespace(
            cta_tile_q=8,
            cta_tile_kv=64,
            num_ctas_per_sm=1,
            k_head_dim=64,
            v_head_dim=64,
        ),
        route=(
            False,  # use_native_fp8_qk
            False,  # use_native_fp8_pv
            False,  # decode_native_fp8_runtime_chunk_guard
            1,  # page_tiles_per_entry
            False,  # single_request_decode_graph
            False,  # single_qtile_decode_graph
            False,  # regularized_decode_graph
            False,  # use_laguna_verify_kernel
            False,  # use_laguna_decode_analytic_kernel
            False,  # laguna_verify_use_tma
            False,  # laguna_verify_two_wave_b1
            0,  # laguna_verify_max_chunks
        ),
        forward_kernel=SimpleNamespace(),
        merge_kernel=SimpleNamespace(vector_output=False),
        forward="forward_prog",
        merge="merge_prog",
        merge_regular_decode_graph=False,
    )
    monkeypatch.setattr(forward_mod, "_traits_compile_key", lambda _traits: ())

    forward_mod.paged_attention_forward(binding=binding, _launchers=launchers)

    if cuda1_capturing:
        assert metadata_events == [(1, 0x2001)]
        assert ws._decode_graph_metadata_captured_in_graph is True
    else:
        assert metadata_events == []
        assert ws._decode_graph_metadata_captured_in_graph is False

    assert launch_events == [
        ("forward_prog", 1, 0x2001),
        ("merge_prog", 1, 0x2001),
    ]
    assert tracker.queried_ordinals == [1]
    assert tracker.stream_queries == [1]
    assert tracker.active_ordinal == 0
