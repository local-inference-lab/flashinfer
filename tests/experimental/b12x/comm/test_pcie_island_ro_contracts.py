"""CPU and SM120 GPU contract tests for TP16 IslandRO, WS, slab layout, and RO=1 primitives."""

from contextlib import nullcontext
from dataclasses import replace
import inspect
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.pcie import (
    _cute_intrinsics,
    _dcp_a2a_cute,
    _dcp_preparation,
    _gather_preparation,
    _island_copy,
    _island_ro_cute,
    _island_slab_layout,
    _island_ws_cute,
    _kimi_route_cute,
    _owner_preparation,
    _preparation,
    _row_reductions,
    _tuning,
    _vocab_argmax_cute,
    island_row,
    pcie_island_rs,
)
from b12x.comm.pcie._tuning import PcieQuery
from b12x.preparation import FrozenMapping


@pytest.mark.parametrize(
    "max_elements",
    [2, 1024, 64 * 7168, 1024 * 7168, 7 * 1024 * 1024],
)
def test_unified_island_slab_layout_regions_are_disjoint(max_elements: int) -> None:
    """Prove every TP16 island slab region is ordered, aligned, and disjoint.

    Specifically verifies `island_row` cross-island staging `xo` stays strictly
    past `COPY_FLAG_BYTES` (4096) so it never overlaps `_A2A4x4Bulk` persistent
    epoch and per-CTA flags `[256, 3584)` or its 2-bank staging at `a2a_off`.
    """
    layout = _island_slab_layout.island_slab_layout_for_max_elements(max_elements)
    from_qcap = _island_slab_layout.island_slab_layout(layout.quarter_capacity)
    assert from_qcap == layout

    from_final = _island_slab_layout.island_slab_layout_from_final(
        layout.final_offset, layout.quarter_capacity
    )
    assert from_final.copy_base == layout.copy_base
    assert from_final.flag_bytes == layout.flag_bytes == 4096
    assert from_final.copy_scratch_size == layout.copy_scratch_size
    assert from_final.a2a_off_in_copy == layout.a2a_off_in_copy
    assert from_final.ro_offset == layout.ro_offset
    assert from_final.ro_slot_bytes == layout.ro_slot_bytes
    assert from_final.ws_offset == layout.ws_offset
    assert from_final.ws_slot_bytes == layout.ws_slot_bytes
    assert from_final.slab_bytes == layout.slab_bytes
    assert _island_slab_layout.ws_region_from_final(
        layout.final_offset, layout.quarter_capacity
    ) == (layout.ws_offset, layout.ws_slot_bytes)
    assert (
        _island_slab_layout.a2a_off_for_quarter_capacity(layout.quarter_capacity)
        == layout.a2a_off_in_copy
    )

    align = _island_slab_layout.ISLAND_SLAB_ALIGNMENT
    for off in (
        layout.stage_offset,
        layout.part_offset,
        layout.final_offset,
        layout.copy_base,
        layout.a2a_off_in_copy,
        layout.ro_offset,
        layout.ws_offset,
    ):
        assert off % align == 0

    assert _island_slab_layout.HEADER_BYTES <= layout.stage_offset
    assert layout.stage_offset + 2 * layout.vector_bytes <= layout.part_offset
    assert layout.part_offset + 2 * layout.quarter_bytes <= layout.final_offset
    assert layout.final_offset + 2 * layout.vector_bytes <= layout.copy_base

    # Persistent _A2A4x4Bulk epoch + hop1/hop2 flags reside in [256, 3584) < 4096.
    a2a_flag_start = _island_slab_layout.A2A_EPOCH_OFF
    a2a_flag_end = (
        _island_slab_layout.A2A_HOP2_FLAGS_OFF + 2 * _island_slab_layout.MAX_BLOCKS * 12
    )
    assert a2a_flag_start == 256
    assert a2a_flag_end == 3584
    assert a2a_flag_end <= layout.flag_bytes == _island_slab_layout.COPY_FLAG_BYTES

    # island_row cross-island staging `xo` for both parities must never overlap
    # [copy_base, copy_base + 4096) or [copy_base + a2a_off, copy_base + a2a_off + 2*qbytes).
    a2a_data_start = layout.copy_base + layout.a2a_off_in_copy
    a2a_data_end = a2a_data_start + 2 * layout.quarter_bytes
    copy_end = layout.copy_base + layout.copy_scratch_size
    assert a2a_data_end <= copy_end

    for parity in (0, 1):
        xo_start = layout.row_cross_offset(parity)
        xo_end = xo_start + 3 * layout.quarter_bytes
        assert xo_start >= layout.copy_base + layout.flag_bytes
        assert xo_start >= layout.copy_base + a2a_flag_end
        assert xo_end <= a2a_data_start
        assert xo_end <= copy_end

    assert copy_end <= layout.ro_offset
    assert layout.ro_offset + layout.ro_bytes <= layout.ws_offset
    assert layout.ws_offset + layout.ws_bytes == layout.slab_bytes


def test_island_row_uses_shared_copy_flag_bytes_and_drops_dead_ro_param() -> None:
    row_src = inspect.getsource(island_row.reduce_rows.fn)
    assert "copy_base + 256" not in row_src
    assert row_src.count("_copy_cross_offset(final, capacity, parity)") == 3

    helper_src = inspect.getsource(island_row._copy_cross_offset.fn)
    assert "COPY_FLAG_BYTES" in helper_src
    assert (
        int(island_row.COPY_FLAG_BYTES) == _island_slab_layout.COPY_FLAG_BYTES == 4096
    )

    assert (
        len(inspect.signature(_island_ro_cute.ro_slot_bytes_for_capacity).parameters)
        == 0
    )
    assert len(inspect.signature(_island_ro_cute.ro_region_bytes).parameters) == 0


def _make_fake_island_owner(
    *,
    ro_allreduce_enabled: bool = False,
    ro_fused_enabled: bool = False,
    a2a_bulk_enabled: bool = False,
    default_sm_budget: int | None = 64,
):
    owner = object.__new__(pcie_island_rs.PCIeIslandRSAllReduce)
    owner.rank = 0
    owner.world_size = 16
    owner.device = torch.device("cpu")
    owner.blocks = 64
    owner.blocks_override = False
    owner.threads = 256
    owner.threads_override = False
    owner.wait_nanosleep_cycles = 24
    owner.max_elements = 64 * 7168
    owner.ro_allreduce_enabled = ro_allreduce_enabled
    owner.ro_fused_enabled = ro_fused_enabled
    owner.a2a_bulk_enabled = a2a_bulk_enabled
    if default_sm_budget is not None:
        owner.default_sm_budget = default_sm_budget
    layout = _island_slab_layout.island_slab_layout_for_max_elements(owner.max_elements)
    owner.quarter_capacity = layout.quarter_capacity
    owner.stage_offset = layout.stage_offset
    owner.part_offset = layout.part_offset
    owner.final_offset = layout.final_offset
    owner.copy_base = layout.copy_base
    owner.a2a_off_in_copy = layout.a2a_off_in_copy
    owner.ro_offset = layout.ro_offset
    owner.ro_slot_bytes = layout.ro_slot_bytes
    owner.ws_offset = layout.ws_offset
    owner.ws_slot_bytes = layout.ws_slot_bytes
    owner.slab_bytes = layout.slab_bytes
    owner._slab_ptrs = tuple(256 * (i + 1) for i in range(16))
    owner._mapped_peers = (1, 2, 3, 4, 8, 12)
    owner._closed = False
    owner._group_timing_records = None
    return owner


def test_island_ro_allreduce_runtime_16b_alignment_and_timing_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 4B-aligned operands and group timing fall back from IslandRO to IslandRS."""
    owner = _make_fake_island_owner(ro_allreduce_enabled=True)
    ro_calls: list[tuple[int, int]] = []
    rs_calls: list[tuple[int, int, int]] = []

    def fake_ro_launcher(
        slab_ptrs, inp_addr, out_addr, ro_off, ro_slot_bytes, num_elems, **kwargs
    ):
        del slab_ptrs, ro_off, ro_slot_bytes, num_elems, kwargs
        ro_calls.append((int(inp_addr), int(out_addr)))

    def fake_rs_launcher(
        slab_ptrs,
        inp_addr,
        out_addr,
        stage_offset,
        part_offset,
        final_offset,
        quarter_capacity,
        num_elems,
        blocks,
        stream,
        **kwargs,
    ):
        del (
            slab_ptrs,
            stage_offset,
            part_offset,
            final_offset,
            quarter_capacity,
            num_elems,
            blocks,
            stream,
        )
        rs_calls.append((int(inp_addr), int(out_addr), int(kwargs["timing_address"])))

    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(
        _island_ro_cute,
        "get_island_ro_allreduce_launcher",
        lambda *_args, **_kwargs: fake_ro_launcher,
    )
    from b12x.comm.pcie import _island_rs_cute

    monkeypatch.setattr(
        _island_rs_cute,
        "get_island_rs_launcher",
        lambda *_args, **_kwargs: fake_rs_launcher,
    )

    # Create a 16B-aligned storage buffer and both 16B-aligned and 4B-aligned views.
    storage = torch.empty(128 + 16, dtype=torch.bfloat16)
    base_off = (16 - (storage.data_ptr() % 16)) % 16 // 2
    aligned_inp = storage[base_off : base_off + 64]
    aligned_out = storage[base_off + 64 : base_off + 128]
    unaligned_out = storage[base_off + 64 + 2 : base_off + 128 + 2]
    unaligned_inp = storage[base_off + 2 : base_off + 64 + 2]
    assert aligned_inp.data_ptr() % 16 == 0
    assert aligned_out.data_ptr() % 16 == 0
    assert unaligned_out.data_ptr() % 16 == 4
    assert unaligned_inp.data_ptr() % 16 == 4

    base_query = _owner_preparation.query_from_runtime(
        owner,
        surface="PCIeIslandRSAllReduce.all_reduce",
        call={"inp": aligned_inp},
    )
    ro_query = replace(
        base_query,
        call=FrozenMapping(
            {
                **base_query.call,
                "local_push": True,
                "cross_island_push": True,
                "cross_island_rsag": False,
                "threads": 256,
            }
        ),
    )

    _owner_preparation.compile_owner_surface.cache_clear()
    try:
        launcher = _owner_preparation.compile_owner_surface(
            _tuning.TUNING.encode_query(ro_query), 0
        )
        assert getattr(launcher, "_is_island_ro_allreduce", False) is True

        # 16B-aligned input & output -> IslandRO fast path.
        owner._run_prepared(
            launcher, aligned_inp, aligned_out, 64, None, active_blocks=8
        )
        assert len(ro_calls) == 1
        assert len(rs_calls) == 0

        # 4B-aligned output -> falls back to IslandRS without invoking IslandRO.
        owner._run_prepared(
            launcher, aligned_inp, unaligned_out, 64, None, active_blocks=8
        )
        assert len(ro_calls) == 1
        assert len(rs_calls) == 1
        assert rs_calls[-1] == (aligned_inp.data_ptr(), unaligned_out.data_ptr(), 0)

        # 4B-aligned input -> falls back to IslandRS without invoking IslandRO.
        owner._run_prepared(
            launcher, unaligned_inp, aligned_out, 64, None, active_blocks=8
        )
        assert len(ro_calls) == 1
        assert len(rs_calls) == 2

        # Group timing attached -> rejects loudly rather than silently switching wire protocol per rank.
        records = torch.zeros((2, 64, 4, 1, 16), dtype=torch.int64)
        owner.bind_group_timing(records)
        with pytest.raises(ValueError, match="bind_group_timing"):
            owner._run_prepared(
                launcher, aligned_inp, aligned_out, 64, None, active_blocks=8
            )
        assert len(ro_calls) == 1
        assert len(rs_calls) == 2
    finally:
        _owner_preparation.compile_owner_surface.cache_clear()


def test_ws_ro_rejects_timing_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """ws_ro reduce_scatter and all_gather reject timing_calls > 0 (matching _setup_packet_context)."""
    from b12x._lib.compile_plan import attach_programs

    dummy_kernel = attach_programs(lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_island_ws_cute, "get_ws_rs_kernel", lambda *_a: dummy_kernel)
    monkeypatch.setattr(_island_ws_cute, "get_ws_ag_kernel", lambda *_a: dummy_kernel)
    monkeypatch.setattr(_island_copy, "_compile", lambda *_a, **_kw: dummy_kernel)

    _island_copy.get_reduce_scatter_programs.cache_clear()
    _island_copy.get_all_gather_programs.cache_clear()
    try:
        rs_prog = _island_copy.get_reduce_scatter_programs(
            0, 1024, 0, transport="ws_ro"
        )
        ag_prog = _island_copy.get_all_gather_programs(0, 1024, 0, transport="ws_ro")
        slabs = tuple(256 * (i + 1) for i in range(16))
        with pytest.raises(ValueError, match="no CTA timing records"):
            rs_prog.run(None, slabs, 256, 512, 0, 0, 0, 256, 128, 64, timing_calls=1)
        with pytest.raises(ValueError, match="no CTA timing records"):
            ag_prog.run(None, slabs, 256, 512, 0, 0, 0, 256, 128, 64, timing_calls=1)
    finally:
        _island_copy.get_reduce_scatter_programs.cache_clear()
        _island_copy.get_all_gather_programs.cache_clear()


def test_get_island_ro_allreduce_launcher_rejects_4b_aligned_pointers_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_calls: list[object] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(_island_ro_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        _island_ro_cute,
        "b12x_compile",
        lambda *_args, **_kwargs: lambda *a: raw_calls.append(a),
    )
    _island_ro_cute.get_island_ro_allreduce_launcher.cache_clear()
    try:
        run = _island_ro_cute.get_island_ro_allreduce_launcher(0, 8, 0, threads=256)
        slabs = tuple(256 * (i + 1) for i in range(16))
        slot_bytes = _island_ro_cute.ro_slot_bytes_for_capacity()
        with pytest.raises(ValueError, match="16-byte aligned"):
            run(slabs, 256, 260, 4096, slot_bytes, 64)
        with pytest.raises(ValueError, match="16-byte aligned"):
            run(slabs, 260, 256, 4096, slot_bytes, 64)
        assert not raw_calls
    finally:
        _island_ro_cute.get_island_ro_allreduce_launcher.cache_clear()


def test_island_ro_and_a2a_env_flags_participate_in_query_and_compile_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify env-selected transports flow through PcieQuery and never leak into @program_cache."""
    # Source-level invariant checks: zero raw env reads inside compile_owner_surface
    # or hot-path row_reductions / a2a_bulk launch helpers.
    compile_src = inspect.getsource(_owner_preparation.compile_owner_surface)
    assert "os.environ" not in compile_src
    assert "os.getenv" not in compile_src

    a2a_src = inspect.getsource(_island_copy.get_row_to_col_all_to_all_programs)
    assert "os.environ" not in a2a_src
    assert "os.getenv" not in a2a_src

    fused_src = inspect.getsource(_row_reductions._use_island_ro_fused)
    assert "os.environ" not in fused_src
    assert "os.getenv" not in fused_src
    assert "import " not in fused_src

    # Verify _owner_preparation has zero env-var reads and island_env_flag defaults to False.
    owner_prep_src = inspect.getsource(_owner_preparation)
    assert "os.environ" not in owner_prep_src
    assert "os.getenv" not in owner_prep_src
    assert "island_env_flag" not in owner_prep_src

    monkeypatch.delenv("B12X_PCIE_ISLAND_RO_ALLREDUCE", raising=False)
    monkeypatch.delenv("B12X_PCIE_ISLAND_RO_FUSED", raising=False)
    monkeypatch.delenv("B12X_PCIE_ISLAND_A2A_BULK", raising=False)
    assert _island_slab_layout.island_env_flag("B12X_PCIE_ISLAND_RO_ALLREDUCE") is False
    assert _island_slab_layout.island_env_flag("B12X_PCIE_ISLAND_RO_FUSED") is False
    assert _island_slab_layout.island_env_flag("B12X_PCIE_ISLAND_A2A_BULK") is False

    storage = torch.empty(128, dtype=torch.bfloat16)
    base_off = (16 - (storage.data_ptr() % 16)) % 16 // 2
    inp = storage[base_off : base_off + 64]

    # query_from_runtime reads owner attributes directly (defaulting to False when absent)
    # without consulting os.environ.
    owner_default = _make_fake_island_owner()
    owner_ro_on = _make_fake_island_owner(ro_allreduce_enabled=True)
    q_off = _owner_preparation.query_from_runtime(
        owner_default, surface="PCIeIslandRSAllReduce.all_reduce", call={"inp": inp}
    )
    q_on = _owner_preparation.query_from_runtime(
        owner_ro_on, surface="PCIeIslandRSAllReduce.all_reduce", call={"inp": inp}
    )
    assert q_off.call["island_ro_allreduce"] is False
    assert q_on.call["island_ro_allreduce"] is True
    assert _tuning.TUNING.encode_query(q_on) != _tuning.TUNING.encode_query(q_off)

    # Partial mock owner without resolved attributes defaults to False even if env is set.
    bare_owner = _make_fake_island_owner()
    del bare_owner.ro_allreduce_enabled
    del bare_owner.a2a_bulk_enabled
    monkeypatch.setenv("B12X_PCIE_ISLAND_RO_ALLREDUCE", "1")
    monkeypatch.setenv("B12X_PCIE_ISLAND_A2A_BULK", "1")
    assert (
        _owner_preparation.query_from_runtime(
            bare_owner, surface="PCIeIslandRSAllReduce.all_reduce", call={"inp": inp}
        ).call["island_ro_allreduce"]
        is False
    )
    assert (
        _owner_preparation.query_from_runtime(
            owner_default, surface="PCIeIslandRSAllReduce.all_reduce", call={"inp": inp}
        ).call["island_ro_allreduce"]
        is False
    )
    monkeypatch.delenv("B12X_PCIE_ISLAND_RO_ALLREDUCE", raising=False)
    monkeypatch.delenv("B12X_PCIE_ISLAND_A2A_BULK", raising=False)

    # Confirm compile_owner_surface produces distinct cached results for q_on vs q_off.
    q_on_push = replace(
        q_on,
        call=FrozenMapping(
            {
                **q_on.call,
                "local_push": True,
                "cross_island_push": True,
                "cross_island_rsag": False,
                "threads": 256,
            }
        ),
    )
    q_off_push = replace(
        q_off,
        call=FrozenMapping(
            {
                **q_off.call,
                "local_push": True,
                "cross_island_push": True,
                "cross_island_rsag": False,
                "threads": 256,
            }
        ),
    )

    def ro_sentinel(*_args, **_kwargs):
        return None

    def rs_sentinel(*_args, **_kwargs):
        return None

    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(
        _island_ro_cute,
        "get_island_ro_allreduce_launcher",
        lambda *_args, **_kwargs: ro_sentinel,
    )
    from b12x.comm.pcie import _island_rs_cute

    monkeypatch.setattr(
        _island_rs_cute,
        "get_island_rs_launcher",
        lambda *_args, **_kwargs: rs_sentinel,
    )

    _owner_preparation.compile_owner_surface.cache_clear()
    try:
        l_on = _owner_preparation.compile_owner_surface(
            _tuning.TUNING.encode_query(q_on_push), 0
        )
        l_off = _owner_preparation.compile_owner_surface(
            _tuning.TUNING.encode_query(q_off_push), 0
        )
        assert getattr(l_on, "_is_island_ro_allreduce", False) is True
        assert getattr(l_on, "_island_rs_fallback", None) is rs_sentinel
        assert l_off is rs_sentinel
    finally:
        _owner_preparation.compile_owner_surface.cache_clear()

    # Check B12X_PCIE_ISLAND_A2A_BULK participates in query_from_runtime & compile_owner_surface.
    a2a_inp = torch.empty((4, 32), dtype=torch.bfloat16)
    owner_a2a_on = _make_fake_island_owner(a2a_bulk_enabled=True)
    qa_off = _owner_preparation.query_from_runtime(
        owner_default,
        surface="PCIeIslandRSAllReduce.row_to_col_all_to_all",
        call={"inp": a2a_inp},
    )
    qa_on = _owner_preparation.query_from_runtime(
        owner_a2a_on,
        surface="PCIeIslandRSAllReduce.row_to_col_all_to_all",
        call={"inp": a2a_inp},
    )
    assert qa_off.call["a2a_bulk"] is False
    assert qa_on.call["a2a_bulk"] is True
    assert _tuning.TUNING.encode_query(qa_on) != _tuning.TUNING.encode_query(qa_off)

    seen_a2a_flags: list[bool] = []
    monkeypatch.setattr(
        _island_copy,
        "get_row_to_col_all_to_all_programs",
        lambda _r, _t, _o, *, a2a_bulk=False: seen_a2a_flags.append(bool(a2a_bulk))
        or a2a_bulk,
    )
    _owner_preparation.compile_owner_surface.cache_clear()
    try:
        assert (
            _owner_preparation.compile_owner_surface(
                _tuning.TUNING.encode_query(qa_on), 0
            )
            is True
        )
        assert (
            _owner_preparation.compile_owner_surface(
                _tuning.TUNING.encode_query(qa_off), 0
            )
            is False
        )
        assert seen_a2a_flags == [True, False]
    finally:
        _owner_preparation.compile_owner_surface.cache_clear()

    # Check _use_island_ro_fused defaults to False and respects owner.ro_fused_enabled.
    owner_off = _make_fake_island_owner(ro_fused_enabled=False, default_sm_budget=16)
    assert (
        _row_reductions._use_island_ro_fused(owner_off, 0, max_rows=32, rows=4) is None
    )
    owner_on = _make_fake_island_owner(ro_fused_enabled=True, default_sm_budget=16)
    assert _row_reductions._use_island_ro_fused(owner_on, 0, max_rows=32, rows=4) == 16


def test_ws_kernel_getters_bind_target_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered: list[int] = []

    class _DeviceCtx:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        def __enter__(self) -> None:
            entered.append(self._idx)

        def __exit__(self, *_exc) -> None:
            return None

    monkeypatch.setattr(torch.cuda, "device", lambda idx: _DeviceCtx(int(idx)))
    monkeypatch.setattr(_island_ws_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        _island_ws_cute,
        "b12x_compile",
        lambda *_args, **_kwargs: SimpleNamespace(device_seen=entered[-1]),
    )
    _island_ws_cute.get_ws_rs_kernel.cache_clear()
    _island_ws_cute.get_ws_ag_kernel.cache_clear()
    try:
        rs = _island_ws_cute.get_ws_rs_kernel(0, 3)
        ag = _island_ws_cute.get_ws_ag_kernel(0, 5)
        assert rs.device_seen == 3
        assert ag.device_seen == 5
        assert entered == [3, 5]
    finally:
        _island_ws_cute.get_ws_rs_kernel.cache_clear()
        _island_ws_cute.get_ws_ag_kernel.cache_clear()


def test_flush_and_store_release_ptx_and_vocab_argmax_clobber() -> None:
    flush_src = inspect.getsource(_cute_intrinsics.flush_and_store_release_sys_u32)
    assert "setp.eq.u32 p, tmp, $2;" in flush_src
    assert "selp.u32 val, tmp, $2, p;" in flush_src
    assert "0x7fffffff" not in flush_src

    vocab_src = inspect.getsource(_vocab_argmax_cute._load_acquire_sys_u32)
    assert '"=r,l,~{memory}"' in vocab_src


def test_compile_single_row_route_rejects_batch_ne_1_and_checks_diagonal_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unused pre-LL2+2 barrier helpers must stay removed from GatherRouterTopK.
    for dead_helper in ("_pair_barrier", "_sw4_barrier", "_group3_barrier"):
        assert not hasattr(_kimi_route_cute.GatherRouterTopK, dead_helper)

    for rank in range(16):
        kernel = _kimi_route_cute.GatherRouterTopK(16, rank, 512, False, rows=1)
        peers = kernel._xs_peers + kernel._sw_peers
        assert len(set(peers)) == 6
        assert rank not in peers

    dispatched: list[tuple[object, ...]] = []
    monkeypatch.setattr(_kimi_route_cute, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        _kimi_route_cute,
        "require_min_compute_sms",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        _kimi_route_cute,
        "compile_kernel",
        lambda *_args, **_kwargs: lambda *call_args: dispatched.append(call_args),
    )

    run = _kimi_route_cute.compile_single_row_route(0, False)
    ptrs16 = tuple(256 * (i + 1) for i in range(16))
    for bad_batch in (0, 2, 4):
        with pytest.raises(ValueError, match="batch == 1"):
            run(16, 16, 16, 16, 16, 16, ptrs16, ptrs16, bad_batch, 28, 14, 0)
    with pytest.raises(ValueError, match="first_packs == 28"):
        run(16, 16, 16, 16, 16, 16, ptrs16, ptrs16, 1, 16, 14, 0)
    with pytest.raises(ValueError, match="second_packs == 14"):
        run(16, 16, 16, 16, 16, 16, ptrs16, ptrs16, 1, 28, 7, 0)
    assert not dispatched

    run(16, 16, 16, 16, 16, 16, ptrs16, ptrs16, 1, 28, 14, 0)
    assert len(dispatched) == 1


def test_run_island_mix7168_mode0_falls_back_to_standard_launcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mode=0 (KEEP) must never dispatch to _IslandROMix7168Launch (which supports only modes 1,2)."""
    ro_modes: list[int] = []
    std_modes: list[int] = []

    def fake_ro_getter(
        _rank, _rows, _sources, _write, mode, _has_mix, _has_add, _dev, *, sm_budget
    ):
        del sm_budget
        ro_modes.append(int(mode))
        return lambda *_args, **_kwargs: None

    def fake_std_getter(
        _rank, _rows, _sources, _write, mode, _has_mix, _has_add, _dev, *, blocks
    ):
        del blocks
        std_modes.append(int(mode))
        return lambda *_args, **_kwargs: None

    monkeypatch.setattr(
        _row_reductions, "get_island_ro_mix7168_launcher", fake_ro_getter
    )
    monkeypatch.setattr(_row_reductions, "get_island_mix7168_launcher", fake_std_getter)

    owner_on = _make_fake_island_owner(ro_fused_enabled=True, default_sm_budget=64)
    t_2d = torch.empty((8, 7168), dtype=torch.bfloat16)
    t_3d = torch.empty((8, 4, 7168), dtype=torch.bfloat16)
    t_1d = torch.empty((7168,), dtype=torch.bfloat16)
    common = dict(
        rows=8,
        sources=4,
        write=0,
        has_mixture=True,
        has_addend=False,
        eps=1e-6,
        output_eps=1e-6,
    )

    _row_reductions.run_island_mix7168(
        owner_on, t_2d, t_2d, t_2d, t_3d, t_1d, t_1d, t_2d, t_2d, mode=0, **common
    )
    assert ro_modes == []
    assert std_modes == [0]

    _row_reductions.run_island_mix7168(
        owner_on, t_2d, t_2d, t_2d, t_3d, t_1d, t_1d, t_2d, t_2d, mode=1, **common
    )
    _row_reductions.run_island_mix7168(
        owner_on, t_2d, t_2d, t_2d, t_3d, t_1d, t_1d, t_2d, t_2d, mode=2, **common
    )
    assert ro_modes == [1, 2]
    assert std_modes == [0]

    # Default owner (ro_fused_enabled=False) keeps mode=1 on standard launcher too.
    owner_off = _make_fake_island_owner(ro_fused_enabled=False, default_sm_budget=64)
    _row_reductions.run_island_mix7168(
        owner_off, t_2d, t_2d, t_2d, t_3d, t_1d, t_1d, t_2d, t_2d, mode=1, **common
    )
    assert ro_modes == [1, 2]
    assert std_modes == [0, 1]


def test_use_island_ro_fused_caches_sm_budget_without_per_call_driver_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _use_island_ro_fused fast-paths default stream 0 while honoring limits & green-ctx streams."""
    probes: list[tuple[int, object]] = []
    live_sm = {"value": 24}

    def spy_visible_sms(device_index, *, stream=None):
        probes.append((int(device_index), stream))
        return live_sm["value"]

    monkeypatch.setattr(_row_reductions, "get_visible_sm_count", spy_visible_sms)
    monkeypatch.setattr(_row_reductions, "active_sm_count_limit", lambda _d: None)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _d=None: SimpleNamespace(cuda_stream=0)
    )

    owner = _make_fake_island_owner(ro_fused_enabled=True, default_sm_budget=48)
    # Default stream 0 with no active_sm_count_limit uses cached owner.default_sm_budget (0 probes).
    for _ in range(5):
        assert _row_reductions._use_island_ro_fused(owner, 0, max_rows=32, rows=4) == 48
    assert probes == []

    # Active process-wide active_sm_count_limit bypasses default_sm_budget fast-path and clamps.
    monkeypatch.setattr(_row_reductions, "active_sm_count_limit", lambda _d: 12)
    live_sm["value"] = 48
    assert _row_reductions._use_island_ro_fused(owner, 0, max_rows=32, rows=4) == 12
    assert len(probes) == 1

    # Non-default active current_stream with stream=None (e.g., green context) bypasses fast-path.
    monkeypatch.setattr(_row_reductions, "active_sm_count_limit", lambda _d: None)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _d=None: SimpleNamespace(cuda_stream=0x1111),
    )
    live_sm["value"] = 20
    assert _row_reductions._use_island_ro_fused(owner, 0, max_rows=32, rows=4) == 20
    assert len(probes) == 2

    # Recycled non-default stream handle reflects updated live SM count (no stale permanent cache).
    s1 = SimpleNamespace(cuda_stream=0x2222)
    live_sm["value"] = 28
    assert (
        _row_reductions._use_island_ro_fused(owner, 0, max_rows=32, rows=4, stream=s1)
        == 28
    )
    live_sm["value"] = 14
    assert (
        _row_reductions._use_island_ro_fused(owner, 0, max_rows=32, rows=4, stream=s1)
        == 14
    )
    assert len(probes) == 4


def test_island_row_shard_transport_validation_in_tuning_validate_query() -> None:
    """Verify PcieQuery validation rejects unsupported row-shard transports at plan time."""
    for surface in (
        "PCIeIslandRSAllReduce.reduce_scatter",
        "PCIeIslandRSAllReduce.all_gather",
    ):
        for good_transport in ("sm_local", "ce_local", "ws_ro"):
            q = PcieQuery(
                surface=surface,
                world_size=16,
                rank=0,
                topology="pcie_ipc",
                call=FrozenMapping(
                    dict(
                        threads=1024,
                        blocks=64,
                        active_blocks=16,
                        transport=good_transport,
                    )
                ),
                setup=FrozenMapping(dict(slab_bytes=4096)),
            )
            _tuning.TUNING.validate_query(q, None)

        bad_q = PcieQuery(
            surface=surface,
            world_size=16,
            rank=0,
            topology="pcie_ipc",
            call=FrozenMapping(
                dict(
                    threads=1024, blocks=64, active_blocks=16, transport="invalid_mode"
                )
            ),
            setup=FrozenMapping(dict(slab_bytes=4096)),
        )
        with pytest.raises(ValueError, match="unsupported island row-shard transport"):
            _tuning.TUNING.validate_query(bad_q, None)

    # row_to_col_all_to_all permits only sm_local.
    good_a2a = PcieQuery(
        surface="PCIeIslandRSAllReduce.row_to_col_all_to_all",
        world_size=16,
        rank=0,
        topology="pcie_ipc",
        call=FrozenMapping(
            dict(
                threads=1024,
                blocks=64,
                active_blocks=16,
                transport="sm_local",
                a2a_bulk=False,
            )
        ),
        setup=FrozenMapping(dict(slab_bytes=4096)),
    )
    _tuning.TUNING.validate_query(good_a2a, None)
    for bad_a2a_transport in ("ce_local", "ws_ro"):
        bad_a2a = replace(
            good_a2a,
            call=FrozenMapping(dict(good_a2a.call, transport=bad_a2a_transport)),
        )
        with pytest.raises(ValueError, match="not supported for row_to_col_all_to_all"):
            _tuning.TUNING.validate_query(bad_a2a, None)


def test_island_owner_forwards_cached_ws_region_and_a2a_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PCIeIslandRSAllReduce forwards cached ws_offset/ws_slot_bytes and a2a_off."""
    owner = _make_fake_island_owner()
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    ws_seen: list[tuple[int, int]] = []
    a2a_seen: list[int] = []

    from b12x._lib.compile_plan import attach_programs

    def raw_ws(_link, *_args, ws_offset=None, ws_slot_bytes=None, **_kwargs):
        ws_seen.append((int(ws_offset), int(ws_slot_bytes)))

    raw_ws._accepts_ws_region = True
    bound_ws = attach_programs(_island_copy.PacketPrograms(raw_ws)).bind(object())
    assert getattr(bound_ws, "_accepts_ws_region", False) is True

    inp = torch.empty(128, dtype=torch.bfloat16)
    out = torch.empty(128, dtype=torch.bfloat16)
    owner._run_prepared(bound_ws, inp, out, 64, None, active_blocks=32)
    assert ws_seen == [(owner.ws_offset, owner.ws_slot_bytes)]

    def raw_a2a(_link, *_args, a2a_off=None, **_kwargs):
        a2a_seen.append(int(a2a_off))

    raw_a2a._accepts_a2a_off = True
    bound_a2a = attach_programs(_island_copy.PacketPrograms(raw_a2a)).bind(object())
    assert getattr(bound_a2a, "_accepts_a2a_off", False) is True

    a2a_in = torch.empty((4, 32), dtype=torch.bfloat16)
    a2a_out = torch.empty((64, 2), dtype=torch.bfloat16)
    owner._run_prepared_a2a(
        bound_a2a, a2a_in, a2a_out, 4, 2, 64, None, active_blocks=16
    )
    assert a2a_seen == [owner.a2a_off_in_copy]


def test_all_gather_heads_twohop_is_opt_in_and_topology_guarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 2-hop AllGatherHeads defaults to False and validates opt-in topology guards."""
    monkeypatch.delenv("B12X_PCIE_A2A_TWOHOP_GATHER", raising=False)
    assert _dcp_a2a_cute._gather_twohop_enabled(8) is False
    assert _dcp_a2a_cute._gather_twohop_enabled(16) is False
    assert _dcp_a2a_cute._gather_twohop_enabled(4) is False

    monkeypatch.setenv("B12X_PCIE_A2A_TWOHOP_GATHER", "1")
    assert _dcp_a2a_cute._gather_twohop_enabled(8) is True
    assert _dcp_a2a_cute._gather_twohop_enabled(16) is True
    assert _dcp_a2a_cute._gather_twohop_enabled(4) is False
    monkeypatch.delenv("B12X_PCIE_A2A_TWOHOP_GATHER", raising=False)

    def _make_dcp_owner(
        world_size: int, *, twohop: bool | None = False, exchange_chunks: int = 0
    ):
        owner = SimpleNamespace(
            device=torch.device("cpu"),
            world_size=world_size,
            rank=0,
            max_batch_size=8,
            total_heads=world_size * 2,
            heads_per_rank=2,
            head_dim=128,
            query_head_dim=128,
            _slot_bytes=65536,
            _exchange_chunks=exchange_chunks,
            _exchange_offset=0,
            _exchange_counter_offset=131072 if exchange_chunks else 0,
            _signal_ptrs=(0,) * world_size,
            _threads_override=0,
            _block_limit_override=0,
            _resolve_launch_config=lambda *,
            threads,
            block_limit,
            max_threads=512,
            explicit_block_limit=False,
            check_block_limit=True: (threads, block_limit),
        )
        if twohop is not None:
            owner._gather_twohop_enabled = twohop
        return owner

    tp8 = _make_dcp_owner(8, twohop=False)
    inp8 = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    out8 = torch.zeros((4, 16, 128), dtype=torch.bfloat16)

    # Default TP8 query keeps gather_twohop disabled (omitted / False).
    q_default = _dcp_preparation.query_from_runtime(
        tp8,
        surface="DcpAllToAll.all_gather_heads",
        call={"local_input": inp8, "out": out8, "threads": 256},
    )
    assert not q_default.call.get("gather_twohop", False)

    # Opt-in via owner or explicit call sets gather_twohop=True and alters encoded query.
    tp8_optin = _make_dcp_owner(8, twohop=True)
    q_optin = _dcp_preparation.query_from_runtime(
        tp8_optin,
        surface="DcpAllToAll.all_gather_heads",
        call={"local_input": inp8, "out": out8, "threads": 256},
    )
    assert q_optin.call["gather_twohop"] is True
    assert _tuning.TUNING.encode_query(q_optin) != _tuning.TUNING.encode_query(
        q_default
    )
    _tuning.TUNING.validate_query(q_optin, None)

    # compile_dcp_surface forwards gather_twohop explicitly to _get_compiled_all_gather_heads.
    seen_twohop: list[bool] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(
        _dcp_a2a_cute,
        "_get_compiled_all_gather_heads",
        lambda *_a, gather_twohop=None, **_kw: seen_twohop.append(bool(gather_twohop))
        or (lambda *_: None),
    )
    _dcp_preparation.compile_dcp_surface.cache_clear()
    try:
        _dcp_preparation.compile_dcp_surface(_tuning.TUNING.encode_query(q_default), 0)
        _dcp_preparation.compile_dcp_surface(_tuning.TUNING.encode_query(q_optin), 0)
        assert seen_twohop == [False, False, True, True]
    finally:
        _dcp_preparation.compile_dcp_surface.cache_clear()

    # Non-4-GPU-island world sizes, non-barrier transports, and gather_pull=True are rejected.
    tp4 = _make_dcp_owner(4, twohop=False)
    inp4 = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    out4 = torch.zeros((4, 8, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="world_size in \\(8, 16\\)"):
        _dcp_preparation.query_from_runtime(
            tp4,
            surface="DcpAllToAll.all_gather_heads",
            call={
                "local_input": inp4,
                "out": out4,
                "threads": 256,
                "gather_twohop": True,
            },
        )
    with pytest.raises(ValueError, match="gather_pull"):
        _dcp_preparation.query_from_runtime(
            tp8,
            surface="DcpAllToAll.all_gather_heads",
            call={
                "local_input": inp8,
                "out": out8,
                "threads": 256,
                "gather_pull": True,
                "gather_twohop": True,
            },
        )
    with pytest.raises(ValueError, match="barrier transport"):
        _dcp_preparation.query_from_runtime(
            tp8,
            surface="DcpAllToAll.all_gather_heads",
            call={
                "local_input": inp8,
                "out": out8,
                "threads": 256,
                "gather_transport": "word_exchange",
                "gather_twohop": True,
            },
        )
    bad_world_q = replace(q_optin, world_size=4)
    with pytest.raises(ValueError, match="world_size in \\(8, 16\\)"):
        _tuning.TUNING.validate_query(bad_world_q, None)

    # Canonical b12x.comm.pcie._preparation.plan() must succeed cleanly on TP8 and TP16
    # with gather_twohop=True and B12X_PCIE_A2A_TWOHOP_GATHER=1 (without leaking into
    # selected_* or dcp_word alternatives).
    for ws, ex_chunks in ((8, 64), (16, 0)):
        inp_ws = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
        out_ws = torch.zeros((4, ws * 2, 128), dtype=torch.bfloat16)
        # Explicit gather_twohop=True with out provided and out=None.
        owner_ws = _make_dcp_owner(ws, twohop=True, exchange_chunks=ex_chunks)
        for out_arg in (out_ws, None):
            q_ws = _dcp_preparation.query_from_runtime(
                owner_ws,
                surface="DcpAllToAll.all_gather_heads",
                call={"local_input": inp_ws, "out": out_arg, "threads": 256},
            )
            planned = _preparation.plan(q_ws, runtime=owner_ws)
            assert set(planned.query.alternatives.keys()) == {"dcp"}
            assert planned.query.alternatives["dcp"]["call"]["gather_twohop"] is True

        # Env-driven B12X_PCIE_A2A_TWOHOP_GATHER=1 through _preparation.plan().
        monkeypatch.setenv("B12X_PCIE_A2A_TWOHOP_GATHER", "1")
        try:
            bare_ws = _make_dcp_owner(ws, twohop=None, exchange_chunks=ex_chunks)
            q_env = _dcp_preparation.query_from_runtime(
                bare_ws,
                surface="DcpAllToAll.all_gather_heads",
                call={"local_input": inp_ws, "out": out_ws, "threads": 256},
            )
            planned_env = _preparation.plan(q_env, runtime=bare_ws)
            assert set(planned_env.query.alternatives.keys()) == {"dcp"}
            assert (
                planned_env.query.alternatives["dcp"]["call"]["gather_twohop"] is True
            )
        finally:
            monkeypatch.delenv("B12X_PCIE_A2A_TWOHOP_GATHER", raising=False)

    # _gather_preparation.validate_query also rejects gather_twohop=True directly.
    bad_selected = replace(
        q_optin,
        call=FrozenMapping(
            dict(
                q_optin.call,
                gather_transport="selected_ring",
                block_limit=8,
                submode="barrier",
                active_blocks=8,
                threads=128,
            )
        ),
    )
    with pytest.raises(
        ValueError, match="selected gather does not support gather_twohop"
    ):
        _gather_preparation.validate_query(bad_selected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_flush_and_store_release_preserves_0x7fffffff_wraparound() -> None:
    """Execute flush_and_store_release_sys_u32 on GPU across 0x7fffffff -> 0x80000000."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int64, Uint32

    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr

    @cute.kernel
    def _probe_kernel(buf: cute.Pointer, val: Uint32):
        addr = Int64(buf.toint())
        _cute_intrinsics.flush_and_store_release_sys_u32(addr, addr, val)

    @cute.jit
    def _launch(buf: cute.Pointer, val: Uint32, stream: cuda.CUstream):
        _probe_kernel(buf, val).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)

    device = torch.device("cuda", 0)
    word = torch.empty((1,), dtype=torch.int32, device=device)
    ptr = make_ptr(
        cutlass.Uint32, word.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
    )
    compiled = cute.compile(_launch, ptr, Uint32(0), current_cuda_stream())

    transitions = (
        (0x7FFFFFFF, 0x80000000),
        (0x80000000, 0x80000001),
        (0x7FFFFFFF, 0x00000000),
        (0xFFFFFFFF, 0x00000000),
        (0x00000000, 0x7FFFFFFF),
    )
    for initial, published in transitions:
        word.fill_(
            int(torch.tensor(initial, dtype=torch.uint32).view(torch.int32).item())
        )
        compiled(ptr, Uint32(published), current_cuda_stream())
        torch.cuda.synchronize(device)
        observed = int(word.view(torch.uint32).item())
        assert observed == published, (
            f"flush_and_store_release_sys_u32 corrupted {initial:#x} -> {published:#x} "
            f"to {observed:#x}"
        )
